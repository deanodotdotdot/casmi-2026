"""High-Power Google Colab GPU Orchestrator for Wave B (ICEBERG 2.1 timsTOF Multi-Adduct).

Enforces EVERY operational safety rule in AGENTS.md and `colab skill`:
  - `plan` subcommand is 100% read-only (`0 CU`): NEVER invokes `colab new`, NEVER allocates a GPU.
  - Default GPU preference: `--gpu H100 --fallback-gpu G4,A100,L4` (high-power GPUs first!).
  - Isolated per-session `--config build/iceberg_timstof/colab/sessions_<session>.json`.
  - Explicit non-private session name (`-s iceberg-timstof-v1`).
  - Checks `colab usage` and `colab sessions` BEFORE allocating AND AFTER stopping.
  - Enforces a persistent CU ledger (`build/iceberg_timstof/colab/cu_ledger.json`) with a hard
    `--max-cu` cap and `--min-balance` floor.
  - Parallel chunked upload (`upload_chunked_parallel`) with SHA-256 verification.
  - Detached remote training (`run_remote_bg`) with live `nvidia-smi` heartbeats, idle timeouts,
    hard wall-clock limits, and atomic periodic checkpoint sync.
  - UNCONDITIONALLY releases the VM via `colab stop -s <session>` inside `try/finally:` after an
    emergency rescue download so no GPU is ever leaked.
  - STRICT CASMI LOCK: builds ONLY dev folds 0-4 unseen top-100 bundle (`NEVER` touches CASMI!).
  - Deletes temporary local tarballs immediately in `finally:` to keep worktree `build/` < 2.5 GB.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import shutil
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))

import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import colab_ops  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

ICEBERG_BUILD = OUT / "iceberg_timstof"
DATA_DIR = ICEBERG_BUILD / "data"
COLAB_DIR = ICEBERG_BUILD / "colab"
CKPT_DIR = ICEBERG_BUILD / "checkpoints"
DEV_SCORES_DIR = ICEBERG_BUILD / "dev_scores"
INIT_CKPT_DEFAULT = OUT / "iceberg" / "pretrained_msg_all" / "iceberg_msg_all_timstof_init.pt"

SETRANK_DEV_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")
T2_CROSS_PACKS = Path("/home/dean/mass-spec-exp-pos-energy/build/pos_energy/packs/t2_cross")
CAPTURES_DIR = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")

SESSION_DEFAULT = "iceberg-timstof-v1"
DEV_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)

TRAIN_LOG_FILENAME = "log.jsonl"

# Conservative CU/hour rates (for upfront budget estimates & live inter-stage CU enforcement)
GPU_CU_PER_HOUR: dict[str, float] = {
    "H100": 14.5,
    "G4": 9.5,
    "A100": 11.8,
    "L4": 4.8,
    "T4": 1.9,
}

CODE_INCLUDE_DIRS = (
    "clean",
    "pipeline/iceberg",
    "pipeline/results/iceberg_timstof/scripts",
)
CODE_INCLUDE_FILES = (
    "pipeline/__init__.py",
    "pipeline/paths.py",
    "pipeline/isomer_rank/__init__.py",
    "pipeline/isomer_rank/cosine.py",
    "pipeline/isomer_rank/simulated.py",
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def parse_cu_balance(stdout: str) -> float | None:
    for line in stdout.splitlines():
        if "Current balance:" in line:
            try:
                return float(line.split("Current balance:")[1].strip().split()[0])
            except Exception:
                return None
    return None


def session_cfg(session: str) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in session)
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    return COLAB_DIR / f"sessions_{safe}.json"


def ledger_path() -> Path:
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    return COLAB_DIR / "cu_ledger.json"


def load_cu_ledger() -> dict[str, Any]:
    lp = ledger_path()
    if lp.is_file():
        return json.loads(lp.read_text())
    return {"total_cu_spent": 0.0, "entries": []}


def record_cu_ledger(entry: dict[str, Any]) -> None:
    led = load_cu_ledger()
    led["entries"].append(entry)
    spent = [float(e["cu_spent"]) for e in led["entries"] if e.get("cu_spent") is not None]
    led["total_cu_spent"] = round(sum(spent), 3)
    ledger_path().write_text(json.dumps(led, indent=2) + "\n")


def build_code_tarball(out_path: Path) -> Path:
    """Package minimal code tree needed on Colab (ZERO build/, data/, legacy-pipeline/)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        for rel in CODE_INCLUDE_FILES:
            p = ROOT / rel
            if not p.is_file():
                raise FileNotFoundError(f"missing code file: {p}")
            tf.add(p, arcname=rel)
        for rel_d in CODE_INCLUDE_DIRS:
            d = ROOT / rel_d
            if not d.is_dir():
                raise FileNotFoundError(f"missing code dir: {d}")
            for p in sorted(d.rglob("*")):
                if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo", ".tmp") or p.is_dir():
                    continue
                tf.add(p, arcname=str(p.relative_to(ROOT)))
    tmp.replace(out_path)
    return out_path


def build_dev_infer_bundle(out_dir: Path) -> tuple[Path, Path]:
    """Build compact dev folds 0-4 unseen top-100 candidate & query spectra bundle (STRICTLY NO CASMI!)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cand_out = out_dir / "dev_unseen_candidates.parquet"
    spec_out = out_dir / "dev_unseen_spectra.parquet"
    if cand_out.is_file() and spec_out.is_file():
        log(f"Reusing dev inference bundle: {cand_out.stat().st_size / 1e6:.1f} MB + {spec_out.stat().st_size / 1e6:.1f} MB")
        return cand_out, spec_out

    cand_parts = []
    spec_parts = []
    for ds in DEV_DATASETS:
        if "casmi" in ds.lower():
            raise RuntimeError("STRICT CASMI LOCK violated")
        sr = pq.read_table(SETRANK_DEV_CACHE / f"{ds}.parquet", columns=["molecule_id", "key", "orig_row", "in_shortlist"]).to_pandas()
        pk = pq.read_table(T2_CROSS_PACKS / f"{ds}.parquet", columns=["molecule_id", "key", "orig_row", "smiles"]).to_pandas()
        assert len(sr) == len(pk) and (sr["orig_row"].to_numpy() == pk["orig_row"].to_numpy()).all(), f"pack mismatch on {ds}"
        pk["dataset"] = ds
        pk["in_shortlist"] = sr["in_shortlist"].to_numpy(bool)
        cand_parts.append(pk[["dataset", "molecule_id", "key", "orig_row", "in_shortlist", "smiles"]])

        target_mols = set(pk["molecule_id"].unique().tolist())
        cap = json.loads((CAPTURES_DIR / ds / "capture.json").read_text())
        sp_path = Path(cap["inputs"]["spectra"])
        schema_names = pq.read_schema(sp_path).names
        cols = ["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
        if "collision_energy_ev" in schema_names:
            cols.append("collision_energy_ev")
        if "instrument_type" in schema_names:
            cols.append("instrument_type")
        sp_df = pq.read_table(sp_path, columns=cols).to_pandas()
        sp_df = sp_df[sp_df["molecule_id"].isin(target_mols)].copy()
        sp_df["dataset"] = ds
        if "collision_energy_ev" not in sp_df.columns:
            sp_df["collision_energy_ev"] = [None] * len(sp_df)
        if "instrument_type" not in sp_df.columns:
            sp_df["instrument_type"] = "timsTOF"
        spec_parts.append(sp_df[[
            "dataset", "molecule_id", "adduct", "precursor_mz",
            "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev", "instrument_type",
        ]])

    cand_all = pd.concat(cand_parts, ignore_index=True)
    spec_all = pd.concat(spec_parts, ignore_index=True)
    pq.write_table(pa.Table.from_pandas(cand_all, preserve_index=False), cand_out, compression="zstd")
    pq.write_table(pa.Table.from_pandas(spec_all, preserve_index=False), spec_out, compression="zstd")
    log(
        f"Built dev-only unseen bundle: {len(cand_all):,} rows ({int(cand_all['in_shortlist'].sum()):,} shortlisted, "
        f"{cand_out.stat().st_size / 1e6:.1f} MB), {len(spec_all):,} spectra ({spec_out.stat().st_size / 1e6:.1f} MB)"
    )
    return cand_out, spec_out


def upload_chunked_parallel(
    session: str,
    local_path: Path,
    remote_path: str,
    *,
    chunk_mb: int = 35,
    max_workers: int = 6,
    retries: int = 3,
    config: Path,
) -> None:
    """Parallel chunked upload with per-worker config isolation and SHA-256 verification on Colab."""
    colab_ops.C.COLAB_DIR = COLAB_DIR
    local_path = Path(local_path)
    size = local_path.stat().st_size
    limit = chunk_mb * 1024 * 1024
    if size <= limit or max_workers <= 1:
        colab_ops.upload_chunked(session, local_path, remote_path, chunk_mb=chunk_mb, retries=retries, config=config)
        return

    expected_sha = sha256_file(local_path)
    n_chunks = (size + limit - 1) // limit
    t0 = time.monotonic()
    log(f"Parallel upload ({max_workers}x) {local_path.name} ({size / 1e6:.1f} MB) -> {remote_path} in {n_chunks} chunks...")

    worker_cfgs = []
    for wi in range(max_workers):
        wc = COLAB_DIR / f"_upcfg_{session}_{wi}.json"
        shutil.copy2(config, wc)
        worker_cfgs.append(wc)

    def _upload_part(idx: int) -> str:
        tmp_local = COLAB_DIR / f"_pup_{session}_{local_path.stem}_{idx:03d}.part"
        tmp_remote = f"{remote_path}.part{idx:03d}"
        w_cfg = worker_cfgs[idx % max_workers]
        with open(local_path, "rb") as f:
            f.seek(idx * limit)
            data = f.read(limit)
        tmp_local.write_bytes(data)
        try:
            last_err = None
            for attempt in range(1, retries + 1):
                try:
                    colab_ops.run_colab("upload", "-s", session, str(tmp_local), tmp_remote, timeout=300.0, config=w_cfg)
                    return tmp_remote
                except Exception as exc:
                    last_err = exc
                    time.sleep(2 * attempt)
            raise RuntimeError(f"part {idx} upload failed for {remote_path}: {last_err}")
        finally:
            tmp_local.unlink(missing_ok=True)

    remote_parts = [""] * n_chunks
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(_upload_part, i): i for i in range(n_chunks)}
            for fut in concurrent.futures.as_completed(futs):
                i = futs[fut]
                remote_parts[i] = fut.result()
    finally:
        for wc in worker_cfgs:
            wc.unlink(missing_ok=True)

    reassemble_py = f"""
import hashlib, os
parts = {remote_parts!r}
dst = {remote_path!r}
expected = {expected_sha!r}
os.makedirs(os.path.dirname(dst) or '/content', exist_ok=True)
h = hashlib.sha256()
tmp = dst + '.joining'
with open(tmp, 'wb') as out:
    for p in parts:
        with open(p, 'rb') as inp:
            for buf in iter(lambda: inp.read(1 << 22), b''):
                out.write(buf)
                h.update(buf)
got = h.hexdigest()
assert got == expected, f'SHA-256 mismatch for {{dst}}: {{got}} != {{expected}}'
os.replace(tmp, dst)
for p in parts:
    if os.path.exists(p):
        os.remove(p)
print(f'Verified {{dst}} ({{os.path.getsize(dst):,}} bytes, sha256={{got[:12]}}...)', flush=True)
"""
    sf = COLAB_DIR / f"_pjoin_{session}.py"
    sf.write_text(reassemble_py)
    try:
        colab_ops.exec_with_retry(
            session, sf, remote_timeout=180, local_timeout=210.0, retries=3,
            sentinel=f"Verified {remote_path}", restart_on_fail=True, config=config,
        )
    finally:
        sf.unlink(missing_ok=True)
    dt = time.monotonic() - t0
    log(f"  Upload complete: {local_path.name} ({size / 1e6:.1f} MB) in {dt:.1f}s")


def _setup_remote_vm(session: str, cfg: Path, code_tar: Path) -> str:
    colab_ops.C.COLAB_DIR = COLAB_DIR
    colab_ops.upload_chunked(session, code_tar, "/content/code.tar.gz", chunk_mb=25, config=cfg)
    setup_py = """
import os, subprocess, sys, tarfile, importlib
os.makedirs('/content/work', exist_ok=True)
for d in ('/content/vol/data', '/content/vol/out/gen', '/content/vol/out/inten', '/content/vol/out/contr', '/content/vol/dev_infer', '/content/vol/dev_out'):
    os.makedirs(d, exist_ok=True)
with tarfile.open('/content/code.tar.gz', 'r:gz') as tf:
    tf.extractall('/content/work')
for pkg, mod in (('rdkit', 'rdkit'), ('pyarrow', 'pyarrow'), ('scipy', 'scipy')):
    try:
        importlib.import_module(mod)
    except ImportError:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])
import torch, rdkit
gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], text=True).strip()
mem = subprocess.check_output(['free', '-h'], text=True).splitlines()[1].strip()
print(f'VM_READY gpu={gpu} | torch={torch.__version__} | rdkit={rdkit.__version__} | ram={mem}', flush=True)
"""
    sf = COLAB_DIR / f"_setup_{session}.py"
    sf.write_text(setup_py)
    try:
        res = colab_ops.exec_with_retry(
            session, sf, remote_timeout=240, local_timeout=270.0, retries=3,
            sentinel="VM_READY", config=cfg,
        )
        for ln in res.stdout.splitlines():
            if "VM_READY" in ln:
                return ln.strip()
        return "VM_READY"
    finally:
        sf.unlink(missing_ok=True)


def run_bg_with_sync(
    session: str,
    cfg: Path,
    job_name: str,
    cmd_list: list[str],
    driver_log: Path,
    *,
    poll_sec: int = 45,
    max_seconds: float = 14400.0,
    max_idle_seconds: float = 1200.0,
    sync_pairs: list[tuple[str, Path]] | None = None,
    sync_every_sec: float = 900.0,
) -> None:
    """Detached remote runner with live nvidia-smi heartbeats and periodic checkpoint sync."""
    colab_ops.C.COLAB_DIR = COLAB_DIR
    log_path = f"/content/_bg_{job_name}.log"
    rc_path = f"/content/_bg_{job_name}.rc"
    pid_path = f"/content/_bg_{job_name}.pid"
    runner_path = f"/content/_bg_{job_name}.py"

    start_py = f"""
import os, subprocess, sys
for p in ({log_path!r}, {rc_path!r}, {pid_path!r}):
    if os.path.exists(p):
        os.remove(p)
cmd = {cmd_list!r}
cmd[0] = sys.executable
runner = '''import os, subprocess, sys
cmd = ''' + repr(cmd) + '''
with open({log_path!r}, 'wb') as out:
    env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONPATH='/content/work')
    p = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=env)
    with open({pid_path!r}, 'w') as pf:
        pf.write(str(p.pid))
    rc = p.wait()
with open({rc_path!r}, 'w') as rf:
    rf.write(str(rc))
'''
with open({runner_path!r}, 'w') as f:
    f.write(runner)
subprocess.Popen([sys.executable, {runner_path!r}], start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print('BG_STARTED', flush=True)
"""
    sf = COLAB_DIR / f"_bgstart_{session}_{job_name}.py"
    sf.write_text(start_py)
    try:
        colab_ops.exec_with_retry(
            session, sf, remote_timeout=120, local_timeout=150.0, retries=3,
            sentinel="BG_STARTED", restart_on_fail=False, config=cfg,
        )
    finally:
        sf.unlink(missing_ok=True)

    driver_log.parent.mkdir(parents=True, exist_ok=True)
    driver_log.write_text("")
    t0 = time.monotonic()
    t_progress = t0
    t_sync = t0
    offset = 0
    poll_errs = 0

    while True:
        time.sleep(poll_sec)
        now = time.monotonic()
        if now - t0 > max_seconds:
            raise RuntimeError(f"[{job_name}] exceeded max_seconds={max_seconds}")
        if now - t_progress > max_idle_seconds:
            raise RuntimeError(f"[{job_name}] no output for {max_idle_seconds}s")

        poll_py = f"""
import json, os, subprocess
log_p, rc_p, pid_p = {log_path!r}, {rc_path!r}, {pid_path!r}
off = {offset}
chunk, new_off = '', off
if os.path.exists(log_p):
    sz = os.path.getsize(log_p)
    if sz > off:
        with open(log_p, 'rb') as f:
            f.seek(off)
            raw = f.read(min(sz - off, 512 * 1024))
        new_off = off + len(raw)
        chunk = raw.decode('utf-8', errors='replace')
done = os.path.exists(rc_p)
rc = int(open(rc_p).read().strip()) if done else None
alive = True
if not done and os.path.exists(pid_p):
    try:
        os.kill(int(open(pid_p).read().strip()), 0)
    except Exception:
        import time as _t
        _t.sleep(1.0)
        done = os.path.exists(rc_p)
        rc = int(open(rc_p).read().strip()) if done else None
        alive = done
gpu_stat = ''
if not done:
    try:
        gpu_stat = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader'],
            text=True, timeout=5
        ).strip()
    except Exception:
        gpu_stat = ''
if chunk:
    print('CHUNK_BEGIN', flush=True)
    print(chunk, end='', flush=True)
    print('\\nCHUNK_END', flush=True)
print('BG_POLL:' + json.dumps({{'done': done, 'rc': rc, 'alive': alive, 'offset': new_off, 'gpu': gpu_stat}}), flush=True)
"""
        pf = COLAB_DIR / f"_bgpoll_{session}_{job_name}.py"
        pf.write_text(poll_py)
        try:
            res = colab_ops.exec_with_retry(
                session, pf, remote_timeout=60, local_timeout=90.0, retries=3,
                sentinel="BG_POLL:", restart_on_fail=False, config=cfg,
            )
            poll_errs = 0
        except Exception as exc:
            poll_errs += 1
            log(f"[{job_name}] poll warning ({poll_errs}/6): {exc}")
            if poll_errs >= 6:
                raise RuntimeError(f"[{job_name}] lost contact after 6 consecutive poll failures: {exc}")
            continue
        finally:
            pf.unlink(missing_ok=True)

        meta = None
        in_chunk = False
        chunk_lines: list[str] = []
        for ln in res.stdout.splitlines():
            if ln == "CHUNK_BEGIN":
                in_chunk = True
                continue
            if ln == "CHUNK_END":
                in_chunk = False
                continue
            if ln.startswith("BG_POLL:"):
                meta = json.loads(ln[len("BG_POLL:"):])
                continue
            if in_chunk:
                chunk_lines.append(ln)

        if chunk_lines:
            with open(driver_log, "a") as df:
                df.write("\n".join(chunk_lines) + "\n")
            for ln in chunk_lines:
                log(f"[{job_name}] {ln}")

        if meta is None:
            continue
        if meta["offset"] > offset:
            offset = int(meta["offset"])
            t_progress = time.monotonic()
        elif meta.get("gpu"):
            log(f"[{job_name}] heartbeat: alive={meta['alive']}, idle={int(time.monotonic() - t_progress)}s, gpu=({meta['gpu']})")

        if sync_pairs and not meta["done"] and (time.monotonic() - t_sync) >= sync_every_sec:
            t_sync = time.monotonic()
            for rem, loc in sync_pairs:
                try:
                    colab_ops.download_chunked(session, rem, loc, chunk_mb=35, config=cfg)
                    log(f"  [sync] pulled {loc.name} ({loc.stat().st_size / 1e6:.2f} MB)")
                except Exception:
                    pass

        if meta["done"]:
            if meta["rc"] != 0:
                tail = "\n".join(driver_log.read_text().splitlines()[-40:]) if driver_log.is_file() else ""
                raise RuntimeError(f"[{job_name}] exited with rc={meta['rc']}\n--- tail ---\n{tail}")
            return
        if not meta["alive"]:
            raise RuntimeError(f"[{job_name}] process died without writing rc")


def cmd_plan(args: argparse.Namespace) -> None:
    """100% read-only dry-run (0 CU): validates local artifacts, estimates uploads & GPU budget, NEVER touches Colab."""
    init_p = Path(args.init_ckpt)
    data_dir = Path(args.data_dir)
    train_p = data_dir / "train_spectra.parquet"
    decoy_p = data_dir / "isomer_decoys.parquet"
    man_p = data_dir / "manifest.json"

    code_tar = build_code_tarball(COLAB_DIR / "_plan_code.tar.gz")
    try:
        code_mb = round(code_tar.stat().st_size / 1e6, 3)
    finally:
        code_tar.unlink(missing_ok=True)

    if args.build_dev_bundle:
        dev_cand_p, dev_spec_p = build_dev_infer_bundle(COLAB_DIR / "dev_infer_bundle")
    else:
        dev_cand_p = COLAB_DIR / "dev_infer_bundle" / "dev_unseen_candidates.parquet"
        dev_spec_p = COLAB_DIR / "dev_infer_bundle" / "dev_unseen_spectra.parquet"

    files = {
        "init_ckpt": init_p,
        "train_spectra": train_p,
        "isomer_decoys": decoy_p,
        "manifest": man_p,
        "dev_unseen_candidates": dev_cand_p,
        "dev_unseen_spectra": dev_spec_p,
    }
    sizes_mb: dict[str, float | None] = {"code_tar_gz": code_mb}
    missing = []
    for k, p in files.items():
        if p.is_file():
            sizes_mb[k] = round(p.stat().st_size / 1e6, 2)
        else:
            sizes_mb[k] = None
            missing.append(str(p))

    total_upload_mb = round(sum(v for v in sizes_mb.values() if v is not None), 2)
    est_hours = {
        "H100": round((args.gen_max_wall + args.inten_max_wall + args.contr_max_wall + 1800) / 3600.0, 2),
        "G4": round((args.gen_max_wall + args.inten_max_wall + args.contr_max_wall + 2400) / 3600.0, 2),
        "A100": round((args.gen_max_wall + args.inten_max_wall + args.contr_max_wall + 2400) / 3600.0, 2),
    }
    est_cu = {g: round(h * GPU_CU_PER_HOUR[g], 1) for g, h in est_hours.items()}

    plan_doc = {
        "mode": "DRY_RUN_0_CU",
        "colab_called": False,
        "session": args.session,
        "isolated_config": str(session_cfg(args.session)),
        "gpu_order": [args.gpu] + [g.strip() for g in args.fallback_gpu.split(",") if g.strip()],
        "max_cu_cap": args.max_cu,
        "upload_sizes_mb": sizes_mb,
        "total_upload_mb": total_upload_mb,
        "missing_files": missing,
        "stages": {
            "gen": {"steps": args.gen_steps, "batch_size": args.gen_batch_size, "max_wall_s": args.gen_max_wall},
            "inten": {"steps": args.inten_steps, "batch_size": args.inten_batch_size, "max_wall_s": args.inten_max_wall},
            "contr": {"steps": args.contr_steps, "batch_size": args.contr_batch_size, "max_wall_s": args.contr_max_wall},
        },
        "worst_case_wall_hours_cap": est_hours,
        "worst_case_cu_cap": est_cu,
        "phase3_launch_cmd": (
            f".venv/bin/python -I pipeline/results/iceberg_timstof/scripts/colab_iceberg.py train "
            f"--session {args.session} --gpu {args.gpu} --fallback-gpu {args.fallback_gpu} "
            f"--max-cu {args.max_cu}"
        ),
    }
    print(json.dumps(plan_doc, indent=2), flush=True)


def build_stage_train_cmds(
    args: argparse.Namespace,
    *,
    gen_wall: int | None = None,
    inten_wall: int | None = None,
    contr_wall: int | None = None,
) -> dict[str, list[str]]:
    """Build exact `train_iceberg.py` CLI commands for stages gen -> inten -> contr (unit-tested against parse_args!)."""
    gw = int(args.gen_max_wall if gen_wall is None else gen_wall)
    iw = int(args.inten_max_wall if inten_wall is None else inten_wall)
    cw = int(args.contr_max_wall if contr_wall is None else contr_wall)
    gen_cmd = [
        "python3", "-I", "/content/work/pipeline/results/iceberg_timstof/scripts/train_iceberg.py",
        "--stage", "gen",
        "--init", "/content/vol/init_ckpt.pt",
        "--data", "/content/vol/data/train_spectra.parquet",
        "--banned-keys", "/content/vol/data/banned_keys_iceberg.txt",
        "--out", "/content/vol/out/gen",
        "--steps", str(args.gen_steps),
        "--batch", str(args.gen_batch_size),
        "--lr", str(args.gen_lr),
        "--max-nodes", str(args.max_nodes),
        "--eval-every", str(args.val_every),
        "--workers", str(getattr(args, "gen_workers", 8)),
        "--max-wall-seconds", str(gw),
        "--device", "cuda",
        "--seed", str(args.seed),
    ]
    inten_cmd = [
        "python3", "-I", "/content/work/pipeline/results/iceberg_timstof/scripts/train_iceberg.py",
        "--stage", "inten",
        "--init", "/content/vol/out/gen/best.pt",
        "--data", "/content/vol/data/train_spectra.parquet",
        "--banned-keys", "/content/vol/data/banned_keys_iceberg.txt",
        "--out", "/content/vol/out/inten",
        "--steps", str(args.inten_steps),
        "--batch", str(args.inten_batch_size),
        "--lr", str(args.inten_lr),
        "--max-nodes", str(args.max_nodes),
        "--eval-every", str(args.val_every),
        "--max-wall-seconds", str(iw),
        "--device", "cuda",
        "--seed", str(args.seed + 1),
    ]
    contr_cmd = [
        "python3", "-I", "/content/work/pipeline/results/iceberg_timstof/scripts/train_iceberg.py",
        "--stage", "contr",
        "--init", "/content/vol/out/inten/best.pt",
        "--data", "/content/vol/data/train_spectra.parquet",
        "--banned-keys", "/content/vol/data/banned_keys_iceberg.txt",
        "--decoys", "/content/vol/data/isomer_decoys.parquet",
        "--out", "/content/vol/out/contr",
        "--steps", str(args.contr_steps),
        "--batch", str(args.contr_batch_size),
        "--lr", str(args.contr_lr),
        "--max-nodes", str(args.max_nodes),
        "--eval-every", str(args.val_every),
        "--max-wall-seconds", str(cw),
        "--device", "cuda",
        "--seed", str(args.seed + 2),
    ]
    return {"gen": gen_cmd, "inten": inten_cmd, "contr": contr_cmd}


def build_stage4_infer_cmd(
    args: argparse.Namespace,
    *,
    ran_contr: bool,
    max_wall_seconds: int = 0,
) -> list[str]:
    """Build Stage-4 `infer_dev.py` CLI command ordered highest-priority checkpoint first."""
    ckpt_specs = (
        [
            ("contr_best", "/content/vol/out/contr/best.pt"),
            ("inten_best", "/content/vol/out/inten/best.pt"),
            ("init", "/content/vol/init_ckpt.pt"),
            ("contr_last", "/content/vol/out/contr/last.pt"),
            ("gen_best", "/content/vol/out/gen/best.pt"),
        ]
        if ran_contr
        else [
            ("inten_best", "/content/vol/out/inten/best.pt"),
            ("init", "/content/vol/init_ckpt.pt"),
            ("gen_best", "/content/vol/out/gen/best.pt"),
        ]
    )
    cmd = [
        "python3", "-I", "/content/work/pipeline/results/iceberg_timstof/scripts/infer_dev.py",
        "--candidates", "/content/vol/dev_infer/dev_unseen_candidates.parquet",
        "--spectra", "/content/vol/dev_infer/dev_unseen_spectra.parquet",
    ]
    for tag, path in ckpt_specs:
        cmd += ["--ckpt", f"{tag}={path}"]
    cmd += [
        "--out-dir", "/content/vol/dev_out",
        "--instrument", "timsTOF",
        "--energy-match",
        "--null-energy", "merge204060",
        "--max-nodes", str(args.max_nodes),
        "--device", "cuda",
        "--batch-size", str(args.infer_batch_size),
        "--max-wall-seconds", str(max(0, int(max_wall_seconds))),
    ]
    return cmd


def _stage_pull_spec(run_dir: Path, dev_out_dir: Path) -> list[tuple[str, Path]]:
    return [
        ("/content/vol/out/gen/best.pt", run_dir / "gen_best.pt"),
        ("/content/vol/out/gen/last.pt", run_dir / "gen_last.pt"),
        ("/content/vol/out/gen/summary.json", run_dir / "gen_summary.json"),
        (f"/content/vol/out/gen/{TRAIN_LOG_FILENAME}", run_dir / f"gen_{TRAIN_LOG_FILENAME}"),
        ("/content/vol/out/inten/best.pt", run_dir / "inten_best.pt"),
        ("/content/vol/out/inten/last.pt", run_dir / "inten_last.pt"),
        ("/content/vol/out/inten/summary.json", run_dir / "inten_summary.json"),
        (f"/content/vol/out/inten/{TRAIN_LOG_FILENAME}", run_dir / f"inten_{TRAIN_LOG_FILENAME}"),
        ("/content/vol/out/contr/best.pt", run_dir / "contr_best.pt"),
        ("/content/vol/out/contr/last.pt", run_dir / "contr_last.pt"),
        ("/content/vol/out/contr/summary.json", run_dir / "contr_summary.json"),
        (f"/content/vol/out/contr/{TRAIN_LOG_FILENAME}", run_dir / f"contr_{TRAIN_LOG_FILENAME}"),
        ("/content/vol/dev_out/dev_unseen_iceberg_init.parquet", dev_out_dir / "dev_unseen_iceberg_init.parquet"),
        ("/content/vol/dev_out/dev_unseen_iceberg_gen_best.parquet", dev_out_dir / "dev_unseen_iceberg_gen_best.parquet"),
        ("/content/vol/dev_out/dev_unseen_iceberg_inten_best.parquet", dev_out_dir / "dev_unseen_iceberg_inten_best.parquet"),
        ("/content/vol/dev_out/dev_unseen_iceberg_contr_best.parquet", dev_out_dir / "dev_unseen_iceberg_contr_best.parquet"),
        ("/content/vol/dev_out/dev_unseen_iceberg_contr_last.parquet", dev_out_dir / "dev_unseen_iceberg_contr_last.parquet"),
        ("/content/vol/dev_out/gpu_parity_sample.parquet", dev_out_dir / "gpu_parity_sample.parquet"),
        ("/content/vol/dev_out/timing_benchmark.json", dev_out_dir / "timing_benchmark.json"),
    ]


def _remaining_wall_seconds(
    t_vm0: float,
    gpu: str,
    max_cu: float,
    prior_ledger_cu: float,
    cu_before: float | None,
    cfg: Path,
    reserve_seconds: float = 900.0,
) -> float:
    """Compute remaining wall-clock seconds allowed under `--max-cu` using conservative max(live, rate-based) spend."""
    rate = float(GPU_CU_PER_HOUR.get(gpu, 14.5))
    elapsed_s = max(0.0, time.monotonic() - t_vm0)
    est_session_cu = (elapsed_s / 3600.0) * rate
    live_session_cu = 0.0
    if cu_before is not None:
        try:
            u = colab_ops.run_colab("usage", timeout=45.0, check=False, config=cfg)
            cur = parse_cu_balance(u.stdout)
            if cur is not None:
                live_session_cu = max(0.0, cu_before - cur)
        except Exception:
            pass
    spent_total_cu = prior_ledger_cu + max(est_session_cu, live_session_cu)
    rem_cu = float(max_cu) - spent_total_cu
    rem_s = (rem_cu / max(rate, 1e-6)) * 3600.0 - float(reserve_seconds)
    log(
        f"  [CU guard] gpu={gpu} rate={rate:.1f} CU/h | spent~{spent_total_cu:.2f}/{max_cu:.2f} CU "
        f"| remaining_for_train={max(0.0, rem_s):.0f}s (after {reserve_seconds:.0f}s infer/pull reserve)"
    )
    return max(0.0, rem_s)


def cmd_train(args: argparse.Namespace) -> None:
    """Phase-3 GPU Training + Dev Folds 0-4 Inference with guaranteed `colab stop` and live `--max-cu` enforcement."""
    colab_ops.C.COLAB_DIR = COLAB_DIR
    session = args.session
    cfg = session_cfg(session)
    run_dir = CKPT_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    dev_out_dir = DEV_SCORES_DIR / args.run_name
    dev_out_dir.mkdir(parents=True, exist_ok=True)

    init_p = Path(args.init_ckpt)
    data_dir = Path(args.data_dir)
    train_p = data_dir / "train_spectra.parquet"
    decoy_p = data_dir / "isomer_decoys.parquet"
    ban_p = data_dir / "banned_keys_iceberg.txt"
    for req in (init_p, train_p, decoy_p, ban_p):
        if not req.is_file():
            raise FileNotFoundError(f"Required Phase-1 artifact missing: {req}")

    dev_cand_p, dev_spec_p = build_dev_infer_bundle(COLAB_DIR / "dev_infer_bundle")

    code_tar: Path | None = None
    alloc_attempted = False
    allocated_gpu: str | None = None
    cu_before: float | None = None
    t_vm0 = time.monotonic()
    done_ok = False

    def _pull_outputs() -> None:
        for rem, loc in _stage_pull_spec(run_dir, dev_out_dir):
            try:
                colab_ops.download_chunked(session, rem, loc, chunk_mb=35, config=cfg)
                log(f"  Downloaded {loc.name} ({loc.stat().st_size / 1e6:.2f} MB)")
            except Exception as exc:
                log(f"  Pull skip/warn {rem}: {exc}")
        for fn in ("gen_best.pt", "inten_best.pt", "contr_best.pt", "contr_last.pt"):
            p = run_dir / fn
            if p.is_file():
                (run_dir / f"{fn}.sha256").write_text(sha256_file(p) + "\n")

    try:
        code_tar = build_code_tarball(COLAB_DIR / f"iceberg_code_{session}.tar.gz")

        log("=== Checking Colab usage & active sessions BEFORE allocating ===")
        u0 = colab_ops.run_colab("usage", timeout=60.0, config=cfg)
        cu_before = parse_cu_balance(u0.stdout)
        colab_ops.run_colab("sessions", timeout=60.0, config=cfg)
        if cu_before is not None and cu_before < args.min_balance:
            raise RuntimeError(f"Refusing to allocate GPU: balance {cu_before:.2f} CU < min_balance {args.min_balance:.2f} CU")

        led = load_cu_ledger()
        prior_cu = float(led["total_cu_spent"])
        if prior_cu >= args.max_cu:
            raise RuntimeError(f"CU ledger cap reached: spent {prior_cu:.2f} >= max_cu {args.max_cu:.2f}")

        t_vm0 = time.monotonic()
        alloc_attempted = True
        allocated_gpu = colab_ops.allocate_session(
            session,
            gpu=args.gpu,
            high_mem=args.high_mem,
            fallback_gpu=args.fallback_gpu,
            retries=2,
            config=cfg,
        )
        log(f"Allocated session={session} gpu={allocated_gpu} (config={cfg})")

        vm_info = _setup_remote_vm(session, cfg, code_tar)
        log(vm_info)

        for src, dst in (
            (init_p, "/content/vol/init_ckpt.pt"),
            (train_p, "/content/vol/data/train_spectra.parquet"),
            (decoy_p, "/content/vol/data/isomer_decoys.parquet"),
            (ban_p, "/content/vol/data/banned_keys_iceberg.txt"),
            (dev_cand_p, "/content/vol/dev_infer/dev_unseen_candidates.parquet"),
            (dev_spec_p, "/content/vol/dev_infer/dev_unseen_spectra.parquet"),
        ):
            upload_chunked_parallel(session, src, dst, chunk_mb=35, max_workers=6, config=cfg)

        stage4_reserve = 1800.0 if allocated_gpu == "H100" else 2400.0

        # Stage 1: Fragment-DAG Generator (`gen`) with live --max-cu wall cap
        rem1 = _remaining_wall_seconds(t_vm0, allocated_gpu, args.max_cu, prior_cu, cu_before, cfg, reserve_seconds=stage4_reserve)
        if rem1 < 180.0:
            raise RuntimeError(f"CU budget exhausted before Stage 1 (rem={rem1:.0f}s)")
        gen_wall = int(min(float(args.gen_max_wall), rem1))
        stage_cmds = build_stage_train_cmds(args, gen_wall=gen_wall)
        run_bg_with_sync(
            session, cfg, "iceberg_gen", stage_cmds["gen"], run_dir / "driver_gen.log",
            poll_sec=30, max_seconds=float(gen_wall) + 600.0,
            sync_pairs=[("/content/vol/out/gen/best.pt", run_dir / "gen_best.pt")],
        )

        # Stage 2: Multi-Adduct timsTOF Intensity Head (`inten`) with live --max-cu wall cap
        rem2 = _remaining_wall_seconds(t_vm0, allocated_gpu, args.max_cu, prior_cu, cu_before, cfg, reserve_seconds=stage4_reserve)
        if rem2 < 180.0:
            raise RuntimeError(f"CU budget exhausted before Stage 2 (rem={rem2:.0f}s)")
        inten_wall = int(min(float(args.inten_max_wall), rem2))
        stage_cmds = build_stage_train_cmds(args, gen_wall=gen_wall, inten_wall=inten_wall)
        run_bg_with_sync(
            session, cfg, "iceberg_inten", stage_cmds["inten"], run_dir / "driver_inten.log",
            poll_sec=30, max_seconds=float(inten_wall) + 600.0,
            sync_pairs=[("/content/vol/out/inten/best.pt", run_dir / "inten_best.pt")],
        )

        # Stage 3: Contrastive Exact-Formula Isomer Reranking Fine-Tune (`contr`) — skip gracefully if CU cap reached
        rem3 = _remaining_wall_seconds(t_vm0, allocated_gpu, args.max_cu, prior_cu, cu_before, cfg, reserve_seconds=stage4_reserve)
        ran_contr = False
        if rem3 >= 180.0:
            contr_wall = int(min(float(args.contr_max_wall), rem3))
            stage_cmds = build_stage_train_cmds(args, gen_wall=gen_wall, inten_wall=inten_wall, contr_wall=contr_wall)
            run_bg_with_sync(
                session, cfg, "iceberg_contr", stage_cmds["contr"], run_dir / "driver_contr.log",
                poll_sec=30, max_seconds=float(contr_wall) + 600.0,
                sync_pairs=[("/content/vol/out/contr/best.pt", run_dir / "contr_best.pt")],
            )
            ran_contr = True
        else:
            log(f"Skipping Stage 3 (contr) to honor --max-cu {args.max_cu:.1f} (remaining train wall={rem3:.0f}s); proceeding to dev inference.")

        # Stage 4: Fast GPU Dev Folds 0-4 Unseen Top-100 Inference (ZERO CASMI!)
        rem4 = _remaining_wall_seconds(t_vm0, allocated_gpu, args.max_cu, prior_cu, cu_before, cfg, reserve_seconds=180.0)
        if rem4 >= 60.0:
            infer_cmd = build_stage4_infer_cmd(args, ran_contr=ran_contr, max_wall_seconds=int(rem4))
            run_bg_with_sync(
                session, cfg, "iceberg_infer_dev", infer_cmd, dev_out_dir / "driver_infer.log",
                poll_sec=20, max_seconds=min(4200.0, rem4 + 300.0), max_idle_seconds=600.0,
            )
        else:
            log(f"Skipping Stage 4 (infer_dev) to honor --max-cu {args.max_cu:.1f} (remaining wall={rem4:.0f}s).")

        _pull_outputs()
        done_ok = (run_dir / "contr_best.pt").is_file() or (run_dir / "inten_best.pt").is_file()
        if not done_ok:
            raise RuntimeError("Missing trained checkpoints after download")
    finally:
        if code_tar is not None:
            code_tar.unlink(missing_ok=True)
        if alloc_attempted:
            if allocated_gpu is not None and not done_ok:
                log("Emergency rescue download before stopping VM...")
                _pull_outputs()
            colab_ops.run_colab("stop", "-s", session, timeout=120.0, check=False, config=cfg)
            vm_s = round(time.monotonic() - t_vm0, 1)
            log(f"UNCONDITIONALLY stopped session={session} after {vm_s:.1f}s ({vm_s / 3600:.2f}h)")
            if allocated_gpu is not None:
                u1 = colab_ops.run_colab("usage", timeout=60.0, check=False, config=cfg)
                cu_after = parse_cu_balance(u1.stdout)
                colab_ops.run_colab("sessions", timeout=60.0, check=False, config=cfg)
                cu_spent = round(cu_before - cu_after, 3) if (cu_before is not None and cu_after is not None) else None
                record_cu_ledger({
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "cmd": "train",
                    "session": session,
                    "run_name": args.run_name,
                    "gpu": allocated_gpu,
                    "vm_seconds": vm_s,
                    "cu_before": cu_before,
                    "cu_after": cu_after,
                    "cu_spent": cu_spent,
                    "ok": done_ok,
                })
                log(f"CU ledger updated: spent={cu_spent} CU (before={cu_before}, after={cu_after})")
            else:
                log("Allocation failed before acquiring VM (gpu=None); skipped rescue download and CU ledger entry.")


def cmd_infer_dev(args: argparse.Namespace) -> None:
    """Standalone GPU dev-folds-0-4 inference for one or more local ICEBERG checkpoints (ZERO CASMI)."""
    colab_ops.C.COLAB_DIR = COLAB_DIR
    session = args.session
    cfg = session_cfg(session)
    ckpt_specs: list[tuple[str, Path]] = [(args.tag, Path(args.checkpoint))]
    for raw in getattr(args, "extra_ckpt", None) or []:
        if "=" in raw:
            et, ep = raw.split("=", 1)
            ckpt_specs.append((et.strip(), Path(ep.strip())))
        else:
            p = Path(raw.strip())
            ckpt_specs.append((p.stem, p))
    for _t, cp in ckpt_specs:
        if not cp.is_file():
            raise FileNotFoundError(f"Checkpoint missing: {cp}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev_cand_p, dev_spec_p = build_dev_infer_bundle(COLAB_DIR / "dev_infer_bundle")
    code_tar: Path | None = None
    alloc_attempted = False
    allocated_gpu: str | None = None
    cu_before: float | None = None
    t_vm0 = time.monotonic()
    ok = False
    tag = args.tag
    max_seconds = float(getattr(args, "max_seconds", 6000.0))

    def _pull_infer_outputs() -> None:
        pairs = [
            (f"/content/vol/dev_out/dev_unseen_iceberg_{t}.parquet", out_dir / f"dev_unseen_iceberg_{t}.parquet")
            for t, _ in ckpt_specs
        ] + [
            ("/content/vol/dev_out/gpu_parity_sample.parquet", out_dir / "gpu_parity_sample.parquet"),
            ("/content/vol/dev_out/timing_benchmark.json", out_dir / "timing_benchmark.json"),
        ]
        for rem, loc in pairs:
            try:
                colab_ops.download_chunked(session, rem, loc, chunk_mb=35, config=cfg)
                log(f"  Downloaded {loc.name} ({loc.stat().st_size / 1e6:.2f} MB)")
            except Exception as exc:
                log(f"  Pull skip/warn {rem}: {exc}")

    try:
        code_tar = build_code_tarball(COLAB_DIR / f"iceberg_code_{session}.tar.gz")
        u0 = colab_ops.run_colab("usage", timeout=60.0, config=cfg)
        cu_before = parse_cu_balance(u0.stdout)
        colab_ops.run_colab("sessions", timeout=60.0, config=cfg)
        if cu_before is not None and cu_before < args.min_balance:
            raise RuntimeError(f"Balance {cu_before:.2f} CU < min_balance {args.min_balance:.2f} CU")

        t_vm0 = time.monotonic()
        alloc_attempted = True
        allocated_gpu = colab_ops.allocate_session(
            session, gpu=args.gpu, high_mem=args.high_mem, fallback_gpu=args.fallback_gpu, retries=2, config=cfg,
        )
        log(_setup_remote_vm(session, cfg, code_tar))
        uploads: list[tuple[Path, str]] = [
            (cp, f"/content/vol/ckpt_{t}.pt") for t, cp in ckpt_specs
        ] + [
            (dev_cand_p, "/content/vol/dev_infer/dev_unseen_candidates.parquet"),
            (dev_spec_p, "/content/vol/dev_infer/dev_unseen_spectra.parquet"),
        ]
        for src, dst in uploads:
            upload_chunked_parallel(session, src, dst, chunk_mb=35, max_workers=6, config=cfg)
        cmd = [
            "python3", "-I", "/content/work/pipeline/results/iceberg_timstof/scripts/infer_dev.py",
            "--candidates", "/content/vol/dev_infer/dev_unseen_candidates.parquet",
            "--spectra", "/content/vol/dev_infer/dev_unseen_spectra.parquet",
        ]
        for t, _ in ckpt_specs:
            cmd += ["--ckpt", f"{t}=/content/vol/ckpt_{t}.pt"]
        cmd += [
            "--out-dir", "/content/vol/dev_out",
            "--instrument", args.instrument,
            "--energy-match",
            "--null-energy", "merge204060",
            "--max-nodes", str(args.max_nodes),
            "--device", "cuda",
            "--batch-size", str(args.infer_batch_size),
            "--max-wall-seconds", str(int(max(600.0, max_seconds - 300.0))),
        ]
        run_bg_with_sync(
            session, cfg, f"iceberg_infer_{tag}", cmd, out_dir / f"driver_infer_{tag}.log",
            poll_sec=20, max_seconds=max_seconds, max_idle_seconds=600.0,
        )
        _pull_infer_outputs()
        ok = True
    finally:
        if code_tar is not None:
            code_tar.unlink(missing_ok=True)
        if alloc_attempted:
            if allocated_gpu is not None and not ok:
                log("Emergency rescue download before stopping VM...")
                _pull_infer_outputs()
            colab_ops.run_colab("stop", "-s", session, timeout=120.0, check=False, config=cfg)
            vm_s = round(time.monotonic() - t_vm0, 1)
            if allocated_gpu is not None:
                u1 = colab_ops.run_colab("usage", timeout=60.0, check=False, config=cfg)
                cu_after = parse_cu_balance(u1.stdout)
                colab_ops.run_colab("sessions", timeout=60.0, check=False, config=cfg)
                cu_spent = round(cu_before - cu_after, 3) if (cu_before is not None and cu_after is not None) else None
                record_cu_ledger({
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "cmd": "infer-dev",
                    "session": session,
                    "gpu": allocated_gpu,
                    "vm_seconds": vm_s,
                    "cu_before": cu_before,
                    "cu_after": cu_after,
                    "cu_spent": cu_spent,
                    "ok": ok,
                })


def main() -> None:
    ap = argparse.ArgumentParser(description="High-Power Colab GPU Orchestrator for Wave B (ICEBERG 2.1 timsTOF)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--session", default=SESSION_DEFAULT)
        p.add_argument("--gpu", default="H100")
        p.add_argument("--fallback-gpu", default="G4,A100,L4")
        p.add_argument("--high-mem", action="store_true", default=False)
        p.add_argument("--init-ckpt", default=str(INIT_CKPT_DEFAULT))
        p.add_argument("--data-dir", default=str(DATA_DIR))
        p.add_argument("--max-cu", type=float, default=60.0)
        p.add_argument("--min-balance", type=float, default=20.0)
        p.add_argument("--max-nodes", type=int, default=100)
        p.add_argument("--gen-steps", type=int, default=6000)
        p.add_argument("--gen-batch-size", type=int, default=64)
        p.add_argument("--gen-lr", type=float, default=2e-4)
        p.add_argument("--gen-workers", type=int, default=8)
        p.add_argument("--gen-max-wall", type=int, default=2100)
        p.add_argument("--inten-steps", type=int, default=16000)
        p.add_argument("--inten-batch-size", type=int, default=32)
        p.add_argument("--inten-lr", type=float, default=2e-4)
        p.add_argument("--inten-max-wall", type=int, default=4200)
        p.add_argument("--contr-steps", type=int, default=6000)
        p.add_argument("--contr-batch-size", type=int, default=16)
        p.add_argument("--contr-lr", type=float, default=8e-5)
        p.add_argument("--contr-max-wall", type=int, default=2400)
        p.add_argument("--val-every", type=int, default=500)
        p.add_argument("--infer-batch-size", type=int, default=64)

    pp = sub.add_parser("plan", help="0-CU read-only dry-run: verify local artifacts and print Phase-3 plan")
    _add_common(pp)
    pp.add_argument("--build-dev-bundle", action="store_true", default=False)

    pt = sub.add_parser("train", help="Phase-3 GPU training (gen -> inten -> contr) + dev unseen inference")
    _add_common(pt)
    pt.add_argument("--run-name", default="iceberg_timstof_v1")
    pt.add_argument("--seed", type=int, default=0)

    pi = sub.add_parser("infer-dev", help="Standalone GPU dev folds 0-4 inference for one or more checkpoints")
    pi.add_argument("--session", default=f"{SESSION_DEFAULT}-infer")
    pi.add_argument("--gpu", default="H100")
    pi.add_argument("--fallback-gpu", default="G4,A100,L4")
    pi.add_argument("--high-mem", action="store_true", default=False)
    pi.add_argument("--checkpoint", required=True)
    pi.add_argument("--tag", default="eval")
    pi.add_argument("--extra-ckpt", action="append", default=[], help="Additional tag=/path/to/ckpt.pt sharing mol_cache")
    pi.add_argument("--out-dir", default=str(DEV_SCORES_DIR / "standalone"))
    pi.add_argument("--instrument", default="timsTOF")
    pi.add_argument("--max-nodes", type=int, default=100)
    pi.add_argument("--infer-batch-size", type=int, default=64)
    pi.add_argument("--max-seconds", type=float, default=6000.0)
    pi.add_argument("--min-balance", type=float, default=5.0)

    a = ap.parse_args()
    if a.cmd == "plan":
        cmd_plan(a)
    elif a.cmd == "train":
        cmd_train(a)
    elif a.cmd == "infer-dev":
        cmd_infer_dev(a)


if __name__ == "__main__":
    main()
