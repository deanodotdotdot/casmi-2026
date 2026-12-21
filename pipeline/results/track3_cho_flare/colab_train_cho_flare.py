"""Colab GPU launcher for Track 3 Item 4 (Hard-CHO-isomer FLARE v2 fine-tune).

Operational safety & budget guards (AGENTS.md + COLAB_OPERATIONS.md):
  - Isolated per-session `--config build/track3_cho_flare/colab/sessions_<name>.json` placed BEFORE
    every subcommand, and explicit `-s cho-flare-1`.
  - Exact `colab` CLI subcommands: `new`, `upload`, `exec -f <script.py> --timeout <sec>`, `download`, `stop`, `usage`, `sessions`.
  - Prefers `L4` (`--gpu L4 --fallback-gpu T4,A100`), hard remote `timeout 2700` (45 min max) +
    graceful `--max-train-seconds 2000` (~33 min) epoch-boundary stop so best EMA ckpt + `.record.json`
    always finish and download cleanly.
  - Enforces `--max-cu-budget` (default 35.0 CU) across primary and fallback GPUs BEFORE allocating any VM.
  - 4-way parallel 24 MB chunked upload/download with SHA-256 verification and 3-attempt `_exec_python` retry.
  - Detached remote execution via Python kernel script with GPU heartbeats and stall timeout (`600 s`).
  - Unconditional `colab --config <cfg> stop -s <name>` inside `finally:`.
  - Post-download SHA-256 verification, `FlareMaxSimModel.load(..., strict=True)`, and `.record.json` health check.

Subcommands:
  plan   0-CU local dry run verifying pack, base checkpoint, sizes, SHA-256s, and budget (NEVER calls colab!).
  train  Allocate Colab VM (coordinator ONLY after pre-run independent review PASS!), train, download, stop VM.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.paths import INPUTS, OUT  # noqa: E402

COLAB_BIN = Path.home() / ".local" / "bin" / "colab"
DEFAULT_PACK = OUT / "track3_cho_flare" / "train_pack"
DEFAULT_BASE_CKPT = INPUTS / "flare" / "flare_v2_ema.pt"
DEFAULT_OUT = OUT / "track3_cho_flare" / "colab_run"
DEFAULT_COLAB_DIR = OUT / "track3_cho_flare" / "colab"

APPROX_CU_PER_HR: dict[str, float] = {"L4": 2.33, "A100": 6.80, "T4": 1.18, "H100": 11.80}
REMOTE_ROOT = "/content/cho_flare"

BUNDLE_REL_FILES: tuple[str, ...] = (
    "clean/__init__.py",
    "clean/adducts.py",
    "clean/instruments.py",
    "pipeline/__init__.py",
    "pipeline/paths.py",
    "pipeline/flare/__init__.py",
    "pipeline/flare/_dreams.py",
    "pipeline/flare/graph_data.py",
    "pipeline/flare/model.py",
    "pipeline/glacier/__init__.py",
    "pipeline/glacier/_chem.py",
    "pipeline/glacier/_decoder.py",
    "pipeline/glacier/_features.py",
    "pipeline/glacier/_graphormer.py",
    "pipeline/glacier/_model.py",
    "pipeline/glacier/_nn.py",
    "pipeline/glacier/timstof.py",
    "pipeline/isomer_rank/__init__.py",
    "pipeline/isomer_rank/contrastive.py",
    "pipeline/isomer_rank/featurise.py",
    "pipeline/isomer_rank/weights.py",
    "pipeline/isomer_rank/weight_sets/_stage.json",
    "pipeline/results/track3_cho_flare/train_cho_flare.py",
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def split_file_chunks(src: Path, chunk_dir: Path, chunk_bytes: int = 24 * 1024 * 1024) -> tuple[list[Path], str]:
    """Split `src` into <= `chunk_bytes` parts in `chunk_dir`; return `(chunk_paths, full_sha256)`."""
    if chunk_bytes <= 0:
        raise ValueError(f"chunk_bytes must be positive, got {chunk_bytes}")
    chunk_dir.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    parts: list[Path] = []
    idx = 0
    with open(src, "rb") as fin:
        while True:
            rem = chunk_bytes
            part_path = chunk_dir / f"{src.name}.part{idx:04d}"
            written = 0
            with open(part_path, "wb") as fout:
                while rem > 0:
                    buf = fin.read(min(1 << 20, rem))
                    if not buf:
                        break
                    h.update(buf)
                    fout.write(buf)
                    written += len(buf)
                    rem -= len(buf)
            if written == 0:
                part_path.unlink(missing_ok=True)
                break
            parts.append(part_path)
            idx += 1
    return parts, h.hexdigest()


def reassemble_chunks(chunk_paths: list[Path], dst: Path, expected_sha256: str) -> str:
    """Concatenate `chunk_paths` in order into `dst`, verify SHA-256, and remove chunks."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    h = hashlib.sha256()
    try:
        with open(tmp, "wb") as fout:
            for p in chunk_paths:
                with open(p, "rb") as fin:
                    for blk in iter(lambda: fin.read(1 << 20), b""):
                        h.update(blk)
                        fout.write(blk)
        got = h.hexdigest()
        if got != expected_sha256:
            raise RuntimeError(f"Chunk reassembly SHA-256 mismatch for {dst.name}: got {got}, expected {expected_sha256}")
        tmp.replace(dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    for p in chunk_paths:
        p.unlink(missing_ok=True)
    return got


def session_config_path(session: str, colab_dir: Path = DEFAULT_COLAB_DIR) -> Path:
    colab_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in session)
    return colab_dir / f"sessions_{safe}.json"


def estimate_cu(gpu: str, max_seconds: int) -> float:
    rate = APPROX_CU_PER_HR.get(gpu.upper(), 6.80)
    hrs = max(int(max_seconds), 60) / 3600.0
    return round(rate * hrs, 2)


def build_colab_cmd(subargs: list[str], *, config: Path | None = None) -> list[str]:
    cmd = [str(COLAB_BIN)]
    if config is not None:
        cmd.extend(["--config", str(config)])
    cmd.extend(subargs)
    return cmd


def build_new_cmd(session: str, gpu: str, config: Path) -> list[str]:
    return build_colab_cmd(["new", "-s", session, "--gpu", gpu], config=config)


def build_upload_cmd(session: str, local_path: Path | str, remote_path: str, config: Path) -> list[str]:
    return build_colab_cmd(["upload", "-s", session, str(local_path), remote_path], config=config)


def build_exec_file_cmd(session: str, script_path: Path | str, config: Path, *, remote_timeout: int = 90) -> list[str]:
    return build_colab_cmd(
        ["exec", "-s", session, "-f", str(script_path), "--timeout", str(int(remote_timeout))],
        config=config,
    )


def build_download_cmd(session: str, remote_path: str, local_path: Path | str, config: Path) -> list[str]:
    return build_colab_cmd(["download", "-s", session, remote_path, str(local_path)], config=config)


def build_stop_cmd(session: str, config: Path) -> list[str]:
    return build_colab_cmd(["stop", "-s", session], config=config)


def build_code_bundle(bundle_path: Path) -> Path:
    """Create a self-contained tar.gz containing ONLY the code needed for remote FLARE training."""
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, "w:gz") as tf:
        for rel in BUNDLE_REL_FILES:
            p = ROOT / rel
            if not p.is_file():
                raise FileNotFoundError(f"Missing required code file for Colab bundle: {p}")
            tf.add(p, arcname=rel)
    return bundle_path


def build_remote_train_cmd(args: argparse.Namespace) -> str:
    """Construct the exact remote training command wrapped in hard `timeout` (<= 2700s)."""
    timeout_s = min(int(args.timeout_seconds), 2700)
    max_train_s = min(int(args.max_train_seconds), max(300, timeout_s - 400))
    py_cmd = [
        "python3",
        "-u",
        f"{REMOTE_ROOT}/code/pipeline/results/track3_cho_flare/train_cho_flare.py",
        "--pack",
        f"{REMOTE_ROOT}/train_pack",
        "--base-ckpt",
        f"{REMOTE_ROOT}/flare_v2_ema.pt",
        "--out",
        f"{REMOTE_ROOT}/out",
        "--device",
        "cuda",
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--grad-accum",
        str(args.grad_accum),
        "--k-neg",
        str(args.k_neg),
        "--replay-frac",
        str(args.replay_frac),
        "--lr-spec-backbone",
        str(args.lr_spec_backbone),
        "--lr-spec-cond",
        str(args.lr_spec_cond),
        "--lr-mol-graphormer",
        str(args.lr_mol_graphormer),
        "--lr-heads",
        str(args.lr_heads),
        "--lr-scorer",
        str(args.lr_scorer),
        "--ema-decay",
        str(args.ema_decay),
        "--init-scale",
        str(args.init_scale),
        "--max-scale",
        str(args.max_scale),
        "--max-steps-per-epoch",
        str(args.max_steps_per_epoch),
        "--val-max-mols",
        str(args.val_max_mols),
        "--max-train-seconds",
        str(max_train_s),
        "--seed",
        str(args.seed),
    ]
    inner = " ".join(shlex.quote(x) for x in py_cmd)
    return f"PYTHONPATH={REMOTE_ROOT}/code timeout -k 30 {timeout_s} {inner}"


def _run_cmd(cmd: list[str], *, timeout: int = 300, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"colab command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _exec_python(
    session: str,
    code: str,
    config: Path,
    *,
    remote_timeout: int = 90,
    local_timeout: int = 120,
    retries: int = 3,
    backoff_s: float = 10.0,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Execute Python code on the remote Colab kernel via `colab exec -s <session> -f <tmp.py>` with 3-attempt retry."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", prefix="cho_flare_colab_", delete=False) as tf:
        tf.write(code)
        tmp_path = Path(tf.name)
    try:
        last_err: Exception | None = None
        for attempt in range(1, max(1, int(retries)) + 1):
            try:
                return _run_cmd(
                    build_exec_file_cmd(session, tmp_path, config, remote_timeout=remote_timeout),
                    timeout=local_timeout,
                    check=check,
                )
            except (RuntimeError, subprocess.TimeoutExpired) as e:
                last_err = e
                if attempt < retries:
                    log(f"  exec retry {attempt}/{retries} after error: {str(e)[-250:]}")
                    time.sleep(backoff_s * attempt)
        if not check:
            return subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr=str(last_err))
        raise RuntimeError(f"colab exec failed after {retries} attempts: {last_err}")
    finally:
        tmp_path.unlink(missing_ok=True)


def _run_cmd_retry(cmd: list[str], *, timeout: int = 300, retries: int = 3) -> subprocess.CompletedProcess[str]:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return _run_cmd(cmd, timeout=timeout, check=True)
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            last_err = e
            if attempt < retries:
                log(f"  retry {attempt}/{retries} after error: {str(e)[-250:]}")
                time.sleep(4 * attempt)
    raise RuntimeError(f"Command failed after {retries} attempts: {last_err}")


def upload_file_chunked(
    session: str,
    local_path: Path,
    remote_path: str,
    config: Path,
    *,
    chunk_mb: int = 24,
    retries: int = 3,
    workers: int = 4,
) -> None:
    """Upload `local_path` to `remote_path` using <= `chunk_mb` MB 4-way parallel chunks + remote SHA-256 verification."""
    chunk_bytes = int(chunk_mb) * 1024 * 1024
    sz = local_path.stat().st_size
    if sz <= chunk_bytes:
        _run_cmd_retry(build_upload_cmd(session, local_path, remote_path, config), timeout=300, retries=retries)
        return

    tmp_dir = Path(tempfile.mkdtemp(prefix="cho_fl_up_"))
    try:
        parts, full_sha = split_file_chunks(local_path, tmp_dir, chunk_bytes=chunk_bytes)
        n_workers = max(1, min(int(workers), len(parts)))
        log(f"  Chunked upload {local_path.name} ({sz / (1024*1024):.1f} MB -> {len(parts)} x {chunk_mb} MB chunks, {n_workers} workers)...")
        remote_parts = [f"{remote_path}.part{i:04d}" for i in range(len(parts))]

        def _upload_one(idx: int) -> None:
            w_cfg = tmp_dir / f"sessions_w{idx}.json"
            shutil.copy2(config, w_cfg)
            try:
                _run_cmd_retry(build_upload_cmd(session, parts[idx], remote_parts[idx], w_cfg), timeout=300, retries=retries)
            finally:
                w_cfg.unlink(missing_ok=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_upload_one, i) for i in range(len(parts))]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

        reasm_py = (
            "import hashlib, os\n"
            f"parts = {remote_parts!r}\n"
            f"dst = {remote_path!r}\n"
            f"exp = {full_sha!r}\n"
            "h = hashlib.sha256()\n"
            "with open(dst, 'wb') as fout:\n"
            "    for p in parts:\n"
            "        with open(p, 'rb') as fin:\n"
            "            for blk in iter(lambda: fin.read(1 << 20), b''):\n"
            "                h.update(blk)\n"
            "                fout.write(blk)\n"
            "        os.remove(p)\n"
            "got = h.hexdigest()\n"
            "assert got == exp, f'Remote SHA mismatch: {got} != {exp}'\n"
            "print('UPLOAD_REASM_OK', got[:12])\n"
        )
        res = _exec_python(session, reasm_py, config, remote_timeout=180, local_timeout=240)
        log(f"  {res.stdout.strip()}")
    finally:
        for p in tmp_dir.glob("*"):
            p.unlink(missing_ok=True)
        tmp_dir.rmdir()


def download_file_chunked(
    session: str,
    remote_path: str,
    local_path: Path,
    config: Path,
    *,
    chunk_mb: int = 24,
    retries: int = 3,
    workers: int = 4,
) -> None:
    """Download `remote_path` to `local_path` using <= `chunk_mb` MB 4-way parallel chunks + local SHA-256 verification."""
    chunk_bytes = int(chunk_mb) * 1024 * 1024
    prep_py = (
        "import hashlib, json, os\n"
        f"src = {remote_path!r}\n"
        f"cbytes = {chunk_bytes!r}\n"
        "sz = os.path.getsize(src)\n"
        "h = hashlib.sha256()\n"
        "parts = []\n"
        "if sz <= cbytes:\n"
        "    with open(src, 'rb') as f:\n"
        "        for blk in iter(lambda: f.read(1 << 20), b''):\n"
        "            h.update(blk)\n"
        "else:\n"
        "    idx = 0\n"
        "    with open(src, 'rb') as fin:\n"
        "        while True:\n"
        "            rem = cbytes\n"
        "            p = f'{src}.dlpart{idx:04d}'\n"
        "            written = 0\n"
        "            with open(p, 'wb') as fout:\n"
        "                while rem > 0:\n"
        "                    buf = fin.read(min(1 << 20, rem))\n"
        "                    if not buf:\n"
        "                        break\n"
        "                    h.update(buf)\n"
        "                    fout.write(buf)\n"
        "                    written += len(buf)\n"
        "                    rem -= len(buf)\n"
        "            if written == 0:\n"
        "                os.remove(p)\n"
        "                break\n"
        "            parts.append(p)\n"
        "            idx += 1\n"
        "print(json.dumps({'size': sz, 'sha256': h.hexdigest(), 'parts': parts}))\n"
    )
    meta_raw = _exec_python(session, prep_py, config, remote_timeout=180, local_timeout=240).stdout.strip().splitlines()[-1]
    meta = json.loads(meta_raw)
    exp_sha = str(meta["sha256"])
    remote_parts = list(meta["parts"])

    if not remote_parts:
        _run_cmd_retry(build_download_cmd(session, remote_path, local_path, config), timeout=300, retries=retries)
        got = sha256_file(local_path)
        if got != exp_sha:
            raise RuntimeError(f"Download SHA-256 mismatch for {local_path.name}: {got} != {exp_sha}")
        return

    tmp_dir = Path(tempfile.mkdtemp(prefix="cho_fl_dl_"))
    try:
        n_workers = max(1, min(int(workers), len(remote_parts)))
        log(f"  Chunked download {local_path.name} ({meta['size'] / (1024*1024):.1f} MB -> {len(remote_parts)} x {chunk_mb} MB chunks, {n_workers} workers)...")
        local_parts = [tmp_dir / f"{local_path.name}.dlpart{i:04d}" for i in range(len(remote_parts))]

        def _download_one(idx: int) -> None:
            w_cfg = tmp_dir / f"sessions_dl_w{idx}.json"
            shutil.copy2(config, w_cfg)
            try:
                _run_cmd_retry(build_download_cmd(session, remote_parts[idx], local_parts[idx], w_cfg), timeout=300, retries=retries)
            finally:
                w_cfg.unlink(missing_ok=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_download_one, i) for i in range(len(remote_parts))]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

        reassemble_chunks(local_parts, local_path, exp_sha)
        log(f"  DOWNLOAD_REASM_OK {local_path.name} {exp_sha[:12]}")
    finally:
        for p in tmp_dir.glob("*"):
            p.unlink(missing_ok=True)
        tmp_dir.rmdir()
        _exec_python(
            session,
            f"import os\nfor p in {remote_parts!r}:\n    if os.path.exists(p): os.remove(p)\n",
            config,
            remote_timeout=60,
            local_timeout=90,
            check=False,
        )


def cmd_plan(args: argparse.Namespace) -> dict[str, Any]:
    """0-CU local pre-flight check (NEVER invokes `colab`)."""
    pack_dir = Path(args.pack)
    audit_path = pack_dir / "leakage_audit.json"
    if not audit_path.is_file():
        raise FileNotFoundError(f"Training pack audit missing: {audit_path}")
    audit = json.loads(audit_path.read_text())

    base_ckpt = Path(args.base_ckpt)
    if not base_ckpt.is_file():
        raise FileNotFoundError(f"Base checkpoint missing: {base_ckpt}")

    timeout_s = min(int(args.timeout_seconds), 2700)
    candidate_gpus = [args.gpu] + [g.strip() for g in str(args.fallback_gpu).split(",") if g.strip()]
    cu_by_gpu = {g: estimate_cu(g, timeout_s) for g in candidate_gpus}
    for g, est_cu in cu_by_gpu.items():
        if est_cu > float(args.max_cu_budget):
            raise RuntimeError(f"Estimated CU for {g} ({est_cu}) exceeds --max-cu-budget ({args.max_cu_budget})")

    plan = {
        "session": args.session,
        "config_path": str(session_config_path(args.session)),
        "gpu": args.gpu,
        "fallback_gpu": args.fallback_gpu,
        "timeout_seconds": timeout_s,
        "max_train_seconds": min(int(args.max_train_seconds), max(300, timeout_s - 400)),
        "max_cu_budget": float(args.max_cu_budget),
        "worst_case_cu_at_timeout": cu_by_gpu[args.gpu],
        "worst_case_cu_by_gpu": cu_by_gpu,
        "pack_dir": str(pack_dir),
        "pack_mb": audit.get("total_pack_mb"),
        "base_ckpt_mb": round(base_ckpt.stat().st_size / (1024 * 1024), 2),
        "base_ckpt_sha256": sha256_file(base_ckpt),
        "zero_leakage": audit.get("zero_leakage_assertions"),
        "remote_cmd": build_remote_train_cmd(args),
    }
    print(json.dumps(plan, indent=2))
    return plan


def cmd_train(args: argparse.Namespace) -> dict[str, Any]:
    """Allocate Colab VM, upload compact pack + code + base ckpt, train with hard timeout, download, stop VM."""
    plan = cmd_plan(args)
    cfg_path = Path(plan["config_path"])
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = build_code_bundle(DEFAULT_COLAB_DIR / "cho_flare_code_bundle.tar.gz")

    usage_before = _run_cmd(build_colab_cmd(["usage"], config=cfg_path), timeout=60, check=False).stdout
    log(f"Colab usage before:\n{usage_before.strip()}")
    sess_before = _run_cmd(build_colab_cmd(["sessions"], config=cfg_path), timeout=60, check=False).stdout
    if sess_before.strip():
        log(f"Colab sessions before:\n{sess_before.strip()}")

    gpus = [args.gpu] + [g.strip() for g in str(args.fallback_gpu).split(",") if g.strip()]
    allocated_gpu = None
    for g in gpus:
        log(f"Allocating Colab session -s {args.session} on {g} (config={cfg_path}) ...")
        res = _run_cmd(build_new_cmd(args.session, g, cfg_path), timeout=360, check=False)
        if res.returncode == 0:
            allocated_gpu = g
            break
        log(f"  {g} allocation failed: {(res.stderr or res.stdout).strip()[-400:]}")
    if allocated_gpu is None:
        raise RuntimeError(f"Could not allocate any requested GPU in {gpus}")

    try:
        log(f"Allocated {allocated_gpu}; preparing remote dirs, ensuring rdkit, and uploading assets...")
        _exec_python(
            args.session,
            (
                "import os, subprocess, sys\n"
                f"for d in ({REMOTE_ROOT!r}+'/code', {REMOTE_ROOT!r}+'/train_pack', {REMOTE_ROOT!r}+'/out'):\n"
                "    os.makedirs(d, exist_ok=True)\n"
                "try:\n"
                "    import rdkit\n"
                "except ImportError:\n"
                "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'rdkit'])\n"
                "print('DIRS_AND_DEPS_OK')\n"
            ),
            cfg_path,
            remote_timeout=180,
            local_timeout=240,
        )

        upload_file_chunked(args.session, bundle, f"{REMOTE_ROOT}/code_bundle.tar.gz", cfg_path)
        _exec_python(
            args.session,
            (
                "import tarfile\n"
                f"with tarfile.open({REMOTE_ROOT!r}+'/code_bundle.tar.gz', 'r:gz') as tf:\n"
                f"    tf.extractall({REMOTE_ROOT!r}+'/code')\n"
                "print('EXTRACT_OK')\n"
            ),
            cfg_path,
        )
        upload_file_chunked(args.session, Path(args.base_ckpt), f"{REMOTE_ROOT}/flare_v2_ema.pt", cfg_path)
        for p in sorted(Path(args.pack).iterdir()):
            if p.is_file():
                upload_file_chunked(args.session, p, f"{REMOTE_ROOT}/train_pack/{p.name}", cfg_path)

        remote_cmd = build_remote_train_cmd(args)
        launch_py = (
            "import subprocess, os\n"
            f"cmd = {remote_cmd!r} + f' > {REMOTE_ROOT}/train.log 2>&1; echo $? > {REMOTE_ROOT}/train.rc'\n"
            "p = subprocess.Popen(['bash', '-lc', cmd], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)\n"
            f"open({REMOTE_ROOT!r}+'/train.pid', 'w').write(str(p.pid))\n"
            "print('LAUNCHED_PID', p.pid)\n"
        )
        log("Launching detached remote training job...")
        launch_res = _exec_python(args.session, launch_py, cfg_path)
        log(launch_res.stdout.strip())

        poll_py = (
            "import os\n"
            f"rc_p = {REMOTE_ROOT!r} + '/train.rc'\n"
            f"log_p = {REMOTE_ROOT!r} + '/train.log'\n"
            "status = ('DONE:' + open(rc_p).read().strip()) if os.path.isfile(rc_p) else 'RUNNING'\n"
            "lines = open(log_p).read().splitlines() if os.path.isfile(log_p) else []\n"
            "print(status)\n"
            "print(len(lines))\n"
            "for ln in lines[-5:]:\n"
            "    print(ln)\n"
        )
        smi_py = (
            "import subprocess\n"
            "r = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader'], capture_output=True, text=True)\n"
            "print(r.stdout.strip())\n"
        )
        tail_py = (
            "import os\n"
            f"log_p = {REMOTE_ROOT!r} + '/train.log'\n"
            "lines = open(log_p).read().splitlines() if os.path.isfile(log_p) else []\n"
            "print('\\n'.join(lines[-60:]))\n"
        )

        t_start = time.time()
        last_lines = 0
        last_activity = time.time()
        hard_deadline = t_start + min(int(args.timeout_seconds), 2700) + 180
        while True:
            time.sleep(30)
            st = _exec_python(args.session, poll_py, cfg_path, remote_timeout=60, local_timeout=90, check=False)
            out_lines = st.stdout.splitlines()
            status_line = out_lines[0].strip() if out_lines else "RUNNING"
            try:
                cur_lines = int(out_lines[1].strip())
            except Exception:
                cur_lines = last_lines
            if cur_lines > last_lines:
                last_lines = cur_lines
                last_activity = time.time()
                for ln in out_lines[2:]:
                    log(f"[remote] {ln}")
            elif time.time() - last_activity > 90:
                smi = _exec_python(args.session, smi_py, cfg_path, remote_timeout=45, local_timeout=60, check=False).stdout.strip()
                log(f"[heartbeat] {smi}")
            if status_line.startswith("DONE:"):
                rc = int(status_line.split(":", 1)[1].strip())
                if rc != 0:
                    full_log = _exec_python(args.session, tail_py, cfg_path, remote_timeout=60, local_timeout=90, check=False).stdout
                    raise RuntimeError(f"Remote training failed with rc={rc}:\n{full_log}")
                break
            if time.time() > hard_deadline:
                raise RuntimeError("Remote training exceeded hard wall-clock deadline!")
            if time.time() - last_activity > 600:
                raise RuntimeError("Remote training stalled (> 600s without log progress)")

        log("Downloading trained FLARE checkpoint, health record, and log...")
        for fname in ("cho_flare_best_ema.pt", "cho_flare_best_ema.record.json", "train_log.json"):
            download_file_chunked(args.session, f"{REMOTE_ROOT}/out/{fname}", out_dir / fname, cfg_path)

        ckpt_local = out_dir / "cho_flare_best_ema.pt"
        rec_local = json.loads((out_dir / "cho_flare_best_ema.record.json").read_text())
        got_sha = sha256_file(ckpt_local)
        if got_sha != rec_local["checkpoint_sha256"]:
            raise RuntimeError(f"SHA-256 mismatch on downloaded checkpoint: {got_sha} != {rec_local['checkpoint_sha256']}")

        from pipeline.flare.model import FlareMaxSimModel

        FlareMaxSimModel.load(ckpt_local, device="cpu")
        if not rec_local.get("health", {}).get("passed", False):
            raise RuntimeError(f"Downloaded checkpoint failed health gates: {rec_local.get('health')}")
        log(f"Verified checkpoint {ckpt_local} (sha256={got_sha[:12]}..., health=PASS)")
        return rec_local
    finally:
        log(f"Stopping Colab session -s {args.session} ...")
        _run_cmd(build_stop_cmd(args.session, cfg_path), timeout=180, check=False)
        usage_after = _run_cmd(build_colab_cmd(["usage"], config=cfg_path), timeout=60, check=False).stdout
        log(f"Colab usage after:\n{usage_after.strip()}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Colab launcher for Track 3 CHO hard-isomer FLARE v2 fine-tune.")
    ap.add_argument("subcmd", choices=("plan", "train"))
    ap.add_argument("--session", default="cho-flare-1")
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--fallback-gpu", default="T4,A100")
    ap.add_argument("--timeout-seconds", type=int, default=2700, help="Hard remote timeout (max 2700s = 45 min)")
    ap.add_argument("--max-train-seconds", type=int, default=2000, help="Graceful epoch-boundary stop (~33 min)")
    ap.add_argument("--max-cu-budget", type=float, default=35.0)
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--base-ckpt", type=Path, default=DEFAULT_BASE_CKPT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--k-neg", type=int, default=12)
    ap.add_argument("--replay-frac", type=float, default=0.28)
    ap.add_argument("--lr-spec-backbone", type=float, default=1.5e-5)
    ap.add_argument("--lr-spec-cond", type=float, default=5e-5)
    ap.add_argument("--lr-mol-graphormer", type=float, default=3.0e-5)
    ap.add_argument("--lr-heads", type=float, default=1.2e-4)
    ap.add_argument("--lr-scorer", type=float, default=1e-4)
    ap.add_argument("--ema-decay", type=float, default=0.990)
    ap.add_argument("--init-scale", type=float, default=90.0)
    ap.add_argument("--max-scale", type=float, default=150.0)
    ap.add_argument("--max-steps-per-epoch", type=int, default=300)
    ap.add_argument("--val-max-mols", type=int, default=600)
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args(argv)

    if args.subcmd == "plan":
        cmd_plan(args)
    else:
        cmd_train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
