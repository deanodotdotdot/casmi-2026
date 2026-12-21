"""Parallel 2×L4 Google Colab orchestrator for Experiment 2 (`Ranker-v2`).

Trains both multi-polarity arms simultaneously on strictly 2× NVIDIA L4 VMs (`--gpu L4 --fallback-gpu ""`, NO Modal,
NO fallback GPU):
  - Arm A (`ranker_v2_mp50_35_15`, session `e2v2-a-*`): all 3 Exp 2a adducts (`pos_mh:50,neg_mh:35,neg_formate:15`)
  - Arm B (`ranker_v2_mp60_40`, session `e2v2-b-*`): clean 2-adduct `[M+H]+` + `[M-H]-` (`[M+H]+:60,[M-H]-:40`;
    does not upload the 565 MB formate parquet).

Operational safety rules enforced:
  - Strictly `--gpu L4 --fallback-gpu ""`, distinct isolated `--config` files per session.
  - Builds ONE shared temporary slim `combined.parquet` (~700 MB) and downloads ONE shared `ssl_model.ckpt` (1.39 GB
    from Zenodo, SHA-256 verified) locally BEFORE allocating any VM (0 CU spent!), uploads both to both VMs in
    parallel, and deletes both local temporary files IMMEDIATELY after uploads complete.
  - Detached remote training (`run_remote_bg`, `max_seconds=36000`, `poll_sec=60`) so Colab WebSocket rotations
    never kill training.
  - Each arm stops its own L4 VM IMMEDIATELY upon downloading `best.pt`, `last.pt`, `<run>.json`, `train.log`
    (with emergency rescue inside `finally:`), and prints `colab usage` + `colab sessions` BEFORE and AFTER.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))

import colab_ops  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

MAIN = INPUTS.parent
RV2_BUILD = OUT / "ranker_v2"
COLAB_DIR = RV2_BUILD / "colab"
colab_ops.C.COLAB_DIR = COLAB_DIR

DREAMS_URL = "https://zenodo.org/records/10997887/files/ssl_model.ckpt?download=1"
DREAMS_SHA256 = "4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef"

SIM_FACTORY_DIR = Path("/home/dean/mass-spec-exp-sim-factory/build/sim_factory")
R2B_NEG_DIR = Path("/home/dean/mass-spec-exp-ranker-2b/build/ranker_2b/negatives")
TRACK2_FP_DIR = Path("/home/dean/mass-spec-exp-timstof-downstream/build/timstof_downstream/track2/fingerprints")

DEFAULT_MANIFEST = SIM_FACTORY_DIR / "factory_manifest.json"
DEFAULT_SIM_MOLS = SIM_FACTORY_DIR / "simulated_molecules.parquet"
DEFAULT_POS_MH = SIM_FACTORY_DIR / "simulated_s3_arm3_pos_mh.parquet"
DEFAULT_NEG_MH = SIM_FACTORY_DIR / "simulated_s2_neg_mh.parquet"
DEFAULT_NEG_FORMATE = SIM_FACTORY_DIR / "simulated_s2_neg_formate.parquet"
DEFAULT_EXACT_NEG = R2B_NEG_DIR / "exact_formula_negatives.parquet"
DEFAULT_TMF = R2B_NEG_DIR / "train_molecule_formulas.parquet"
DEFAULT_FP_LIB = TRACK2_FP_DIR / "library.parquet"
DEFAULT_FP_SIM = TRACK2_FP_DIR / "simulated.parquet"
DEFAULT_FP_POOL = MAIN / "build" / "ranker" / "fingerprints" / "pool_A.parquet"
DEFAULT_POOL_A = MAIN / "build" / "ranker" / "pool_A.parquet"
DEFAULT_LIB_KEYS = MAIN / "build" / "ranker" / "library_keys.parquet"

_LOG_LOCK = threading.Lock()


def log(msg: str) -> None:
    with _LOG_LOCK:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def sess_cfg(session: str) -> Path:
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in session)
    return COLAB_DIR / f"sessions_{safe}.json"


def parse_cu_balance(stdout: str) -> float | None:
    for line in stdout.splitlines():
        if "Current balance:" in line:
            try:
                return float(line.split("Current balance:")[1].strip().split()[0])
            except Exception:
                return None
    return None


def build_ranker_v2_tarball(out_path: Path) -> Path:
    """Package `pipeline/results/ranker_v2/ranker/` as `ranker/`, `clean/`, and frozen exclusion files."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tar.gz.tmp")
    ranker_src = ROOT / "pipeline" / "results" / "ranker_v2" / "ranker"
    if not (ranker_src / "train.py").is_file():
        raise FileNotFoundError(f"missing ranker_v2 trainer: {ranker_src}")
    ex_dir = MAIN / "legacy-pipeline" / "benchmark" / "frozen"
    with tarfile.open(tmp, "w:gz") as tf:
        for src_root, arc_prefix in ((ranker_src, "ranker"), (ROOT / "clean", "clean")):
            for p in sorted(src_root.rglob("*")):
                if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo", ".tmp"):
                    continue
                tf.add(p, arcname=f"{arc_prefix}/{p.relative_to(src_root)}")
        for fname in ("exclude_keys.txt", "exclude_alias_keys.txt"):
            fp = ex_dir / fname
            if not fp.is_file():
                raise FileNotFoundError(f"missing exclusion file: {fp}")
            tf.add(fp, arcname=f"benchmark/frozen/{fname}")
    tmp.replace(out_path)
    return out_path


def build_slim_library(dst: Path) -> Path:
    """Write a temporary slim 8-column copy of combined.parquet (~700 MB vs 1.4 GB)."""
    import pyarrow.parquet as pq

    cols = [
        "molecule_key", "normalized_smiles", "adduct", "instrument_class",
        "collision_energy_ev", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
    ]
    src = MAIN / "build" / "clean" / "combined.parquet"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 100_000_000:
        log(f"Reusing existing temporary slim library: {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
        return dst
    tmp = dst.with_suffix(".parquet.tmp")
    log(f"Building temporary slim library parquet (8 ranker columns) from {src}...")
    pf = pq.ParquetFile(src)
    writer = None
    for g in range(pf.metadata.num_row_groups):
        tbl = pf.read_row_group(g, columns=cols)
        if writer is None:
            writer = pq.ParquetWriter(tmp, tbl.schema, compression="zstd")
        writer.write_table(tbl)
    assert writer is not None
    writer.close()
    tmp.replace(dst)
    log(f"Temporary slim library ready: {dst} ({dst.stat().st_size / 1e6:.1f} MB vs {src.stat().st_size / 1e6:.1f} MB)")
    return dst


def prepare_local_dreams(dst: Path) -> Path:
    """Download verified DreaMS ssl_model.ckpt from Zenodo BEFORE allocating any Colab VM (0 CU spent; NO Modal!)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and sha256_file(dst) == DREAMS_SHA256:
        log(f"Verified existing local {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)")
        return dst
    tmp = dst.with_suffix(".ckpt.tmp")
    log(f"Downloading verified DreaMS ssl_model.ckpt from Zenodo locally (0 CU spent) -> {dst}...")
    t0 = time.time()
    try:
        subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(tmp), DREAMS_URL], check=True)
        got = sha256_file(tmp)
        if got != DREAMS_SHA256:
            raise RuntimeError(f"Local ssl_model.ckpt SHA-256 mismatch: {got} != {DREAMS_SHA256}")
        os.replace(tmp, dst)
        log(f"Verified local {dst.name} in {time.time() - t0:.1f} s ({dst.stat().st_size / 1e6:.1f} MB, sha256={DREAMS_SHA256[:12]}...)")
        return dst
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def pull_ranker_outputs(
    session: str,
    cfg: Path,
    run_name: str,
    out_dir: Path,
    extra_ckpts: bool = False,
    expect_ema: bool = False,
) -> bool:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = [
        (f"/content/vol/checkpoints/{run_name}/best.pt", out_dir / "best.pt"),
        (f"/content/vol/checkpoints/{run_name}/last.pt", out_dir / "last.pt"),
        (f"/content/vol/results/{run_name}.json", out_dir / f"{run_name}.json"),
        (f"/content/vol/checkpoints/{run_name}/train.log", out_dir / "train.log"),
        (f"/content/vol/checkpoints/{run_name}/metrics.jsonl", out_dir / "metrics.jsonl"),
    ]
    if expect_ema:
        files.append((f"/content/vol/checkpoints/{run_name}/ema.pt", out_dir / "ema.pt"))
    for remote, local in files:
        try:
            colab_ops.download_chunked(session, remote, local, chunk_mb=30, config=cfg)
            log(f"[{run_name}] downloaded {local.name} ({local.stat().st_size / 1e6:.2f} MB)")
        except Exception as e:
            log(f"[{run_name}] warning downloading {remote}: {e}")
    if extra_ckpts and (out_dir / f"{run_name}.json").is_file():
        try:
            rec = json.loads((out_dir / f"{run_name}.json").read_text())
            for remote_ep in (rec.get("checkpoints") or {}).get("epochs") or []:
                ep_name = Path(remote_ep).name
                local_ep = out_dir / ep_name
                try:
                    colab_ops.download_chunked(session, remote_ep, local_ep, chunk_mb=30, config=cfg)
                    log(f"[{run_name}] downloaded {ep_name} ({local_ep.stat().st_size / 1e6:.2f} MB)")
                except Exception as e:
                    log(f"[{run_name}] warning downloading {remote_ep}: {e}")
        except Exception as e:
            log(f"[{run_name}] warning listing extra epoch checkpoints: {e}")
    for fn, sha_fn in (("best.pt", "best.sha256"), ("last.pt", "last.sha256"), ("ema.pt", "ema.sha256")):
        p = out_dir / fn
        if p.is_file():
            (out_dir / sha_fn).write_text(sha256_file(p) + "\n")
    ok = (out_dir / "last.pt").is_file() and (out_dir / "best.pt").is_file() and (out_dir / f"{run_name}.json").is_file()
    if expect_ema:
        ok = ok and (out_dir / "ema.pt").is_file()
    return ok


def build_train_cmd(arm: str, args: argparse.Namespace) -> tuple[str, list[str]]:
    if arm == "A":
        run_name = args.arm_a_name
        sim_arg = "simulated=/content/vol/simulated/factory_manifest.json"
        mol_arg = "simulated_molecules=/content/vol/simulated/simulated_molecules.parquet"
        wt_arg = "simulated_adduct_weights=pos_mh:50,neg_mh:35,neg_formate:15"
    elif arm == "B":
        run_name = args.arm_b_name
        sim_arg = "simulated=/content/vol/simulated/simulated_s3_arm3_pos_mh.parquet,/content/vol/simulated/simulated_s2_neg_mh.parquet"
        mol_arg = "simulated_molecules=/content/vol/simulated/simulated_molecules.parquet"
        wt_arg = "simulated_adduct_weights=[M+H]+:60,[M-H]-:40"
    else:
        raise ValueError(arm)

    set_items = [
        f"patience={args.patience}",
        f"seed={args.seed}",
        f"simulated_cap={args.simulated_cap}",
        sim_arg,
        mol_arg,
        wt_arg,
        "intensity_transform=linear",
        f"curriculum_final_share={args.curriculum_final_share}",
        f"k_negatives={args.k_negatives}",
        f"curriculum_lr_restart={args.curriculum_lr_restart}",
        f"negative_library_share={args.negative_library_share}",
        f"exact_pubchem_share={args.exact_pubchem_share}",
        f"lr_pretrained={args.lr_pretrained}",
        f"lr_new={args.lr_new}",
        f"lr_fourier_ext={args.lr_fourier_ext}",
        f"weight_decay={args.weight_decay}",
        f"temperature={args.temperature}",
        f"learn_temperature={'true' if args.learn_temperature else 'false'}",
        f"condition_dropout={args.condition_dropout}",
        f"lr_warmup_epochs={args.lr_warmup_epochs}",
        f"lr_warmup_steps={'none' if args.warmup_steps is None else args.warmup_steps}",
        f"unfreeze_warmup_epochs={args.unfreeze_warmup_epochs}",
        f"unfreeze_warmup_steps={'none' if args.unfreeze_warmup_steps is None else args.unfreeze_warmup_steps}",
        f"val_mode={args.val_mode}",
        f"ema_decay={args.ema_decay}",
        f"save_curriculum_epochs={'true' if args.save_curriculum_epochs else 'false'}",
        f"keep_last_k={args.keep_last_k}",
        "exact_formula_negatives=/content/vol/exact_formula_negatives.parquet",
        "train_molecule_formulas=/content/vol/train_molecule_formulas.parquet",
        "fast_path=true",
        "dreams_checkpoint=/content/vol/ssl_model.ckpt",
        "library=/content/vol/combined.parquet",
        "pool=/content/vol/pool.parquet",
        "pool_cache_dir=/content/vol",
        "exclude_keys=/content/work/benchmark/frozen/exclude_keys.txt",
        "fingerprints_dir=/content/vol/fingerprints",
        "checkpoints_dir=/content/vol/checkpoints",
        "results_dir=/content/vol/results",
        f"processes={args.processes}",
    ]
    if getattr(args, "val_exact_formula_panel", ""):
        set_items.append("val_exact_formula_panel=/content/vol/val_exact_formula_panel.parquet")

    cmd = [
        "python3", "-I", "/content/work/ranker/train.py",
        "--preset", "E2",
        "--run-name", run_name,
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--device", "cuda",
        "--set",
        *set_items,
    ]
    return run_name, cmd


def _arm_uploads(arm: str, dreams_tmp: Path, slim_tmp: Path, val_panel: str = "") -> list[tuple[Path, str]]:
    ups = [
        (dreams_tmp, "/content/vol/ssl_model.ckpt"),
        (slim_tmp, "/content/vol/combined.parquet"),
        (DEFAULT_POOL_A, "/content/vol/pool_A.parquet"),
        (DEFAULT_LIB_KEYS, "/content/vol/library_keys.parquet"),
        (DEFAULT_FP_POOL, "/content/vol/fingerprints/pool_A.parquet"),
        (DEFAULT_FP_LIB, "/content/vol/fingerprints/library.parquet"),
        (DEFAULT_FP_SIM, "/content/vol/fingerprints/simulated.parquet"),
        (DEFAULT_EXACT_NEG, "/content/vol/exact_formula_negatives.parquet"),
        (DEFAULT_TMF, "/content/vol/train_molecule_formulas.parquet"),
        (DEFAULT_SIM_MOLS, "/content/vol/simulated/simulated_molecules.parquet"),
        (DEFAULT_POS_MH, "/content/vol/simulated/simulated_s3_arm3_pos_mh.parquet"),
        (DEFAULT_NEG_MH, "/content/vol/simulated/simulated_s2_neg_mh.parquet"),
    ]
    if arm == "A":
        ups.extend([
            (DEFAULT_MANIFEST, "/content/vol/simulated/factory_manifest.json"),
            (DEFAULT_NEG_FORMATE, "/content/vol/simulated/simulated_s2_neg_formate.parquet"),
        ])
    if val_panel:
        ups.append((Path(val_panel), "/content/vol/val_exact_formula_panel.parquet"))
    return ups


def _run_bg_to_file(
    session: str,
    cfg: Path,
    job_name: str,
    cmd_list: list[str],
    driver_log: Path,
    poll_sec: int = 60,
    max_seconds: float = 36000.0,
    max_idle_seconds: float = 1200.0,
) -> None:
    """Detached remote runner writing live remote stdout to `driver_log` while logging concise milestones to console."""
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
    env = dict(os.environ, PYTHONUNBUFFERED='1')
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
            session, sf, remote_timeout=180, local_timeout=210.0, retries=3,
            sentinel="BG_STARTED", restart_on_fail=False, config=cfg,
        )
    finally:
        sf.unlink(missing_ok=True)

    driver_log.parent.mkdir(parents=True, exist_ok=True)
    driver_log.write_text("")

    t0 = time.monotonic()
    t_progress = t0
    offset = 0
    consecutive_poll_errs = 0

    while True:
        time.sleep(poll_sec)
        now = time.monotonic()
        if now - t0 > max_seconds:
            raise RuntimeError(f"[{session}/{job_name}] exceeded max_seconds={max_seconds}")
        if now - t_progress > max_idle_seconds:
            raise RuntimeError(f"[{session}/{job_name}] produced no log output for {max_idle_seconds}s")

        poll_py = f"""
import json, os, subprocess
log_p, rc_p, pid_p = {log_path!r}, {rc_path!r}, {pid_path!r}
off = {offset}
chunk = ''
new_off = off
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
        pid = int(open(pid_p).read().strip())
        os.kill(pid, 0)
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
            consecutive_poll_errs = 0
        except Exception as e:
            consecutive_poll_errs += 1
            log(f"[{session}/{job_name}] poll warning ({consecutive_poll_errs}/6): {e}")
            if consecutive_poll_errs >= 6:
                raise RuntimeError(f"[{session}/{job_name}] lost contact after 6 poll failures: {e}")
            continue
        finally:
            pf.unlink(missing_ok=True)

        meta = None
        in_chunk = False
        chunk_lines: list[str] = []
        for line in res.stdout.splitlines():
            if line == "CHUNK_BEGIN":
                in_chunk = True
                continue
            if line == "CHUNK_END":
                in_chunk = False
                continue
            if line.startswith("BG_POLL:"):
                meta = json.loads(line[len("BG_POLL:"):])
                continue
            if in_chunk:
                chunk_lines.append(line)

        if chunk_lines:
            with open(driver_log, "a") as df:
                df.write("\n".join(chunk_lines) + "\n")
            # Print concise milestone lines to stdout (epoch summaries, startup stages, every 200 steps, errors)
            for ln in chunk_lines:
                if any(
                    tok in ln
                    for tok in (
                        "run ", "fast_path", "molecules:", "spectra loaded", "simulated spectra",
                        "simulated weighted", "exact-formula", "steps per epoch", "warm-up over",
                        "obs:", "val MRR@25", "val slices:", "the curriculum has run", "WARNING:",
                        "done:", "Traceback", "Error",
                        "step 20/", "step 200/", "step 400/", "step 600/", "step 800/",
                        "step 1000/", "step 1200/", "step 1400/",
                    )
                ):
                    log(f"[{job_name}] {ln}")

        if meta is None:
            continue
        if meta["offset"] > offset:
            offset = int(meta["offset"])
            t_progress = time.monotonic()
        elif meta.get("gpu") and (time.monotonic() - t_progress) >= 90.0:
            log(f"[{job_name}] heartbeat: alive={meta['alive']}, idle={int(time.monotonic() - t_progress)}s, gpu=({meta['gpu']})")
        if meta["done"]:
            if meta["rc"] != 0:
                tail = "\n".join(driver_log.read_text().splitlines()[-30:]) if driver_log.is_file() else ""
                raise RuntimeError(f"[{job_name}] exited with code {meta['rc']}\n--- tail ---\n{tail}")
            return
        if not meta["alive"]:
            raise RuntimeError(f"[{job_name}] process died without writing rc")


def run_one_arm(
    arm: str,
    session: str,
    code_tar: Path,
    dreams_tmp: Path,
    slim_tmp: Path,
    temp_release_cb,
    args: argparse.Namespace,
) -> dict:
    run_name, cmd = build_train_cmd(arm, args)
    out_dir = RV2_BUILD / "rankers" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = sess_cfg(session)

    started = False
    done_ok = False
    t_vm_start = None
    t_vm_end = None
    temp_released = False

    def _release_once():
        nonlocal temp_released
        if not temp_released:
            temp_released = True
            temp_release_cb()

    try:
        # Strictly L4, NO fallback GPU!
        gpu_got = colab_ops.allocate_session(session, "L4", high_mem=False, fallback_gpu="", retries=2, config=cfg)
        started = True
        t_vm_start = time.monotonic()
        log(f"[{run_name}] allocated strictly {gpu_got} on session {session} (cfg={cfg})")

        # 1. Code + deps + dirs + VM RAM/GPU check
        colab_ops.upload_chunked(session, code_tar, "/content/code.tar.gz", chunk_mb=25, config=cfg)
        colab_ops.ensure_remote_env(session, cfg)
        prep_py = (
            "import os, subprocess, torch\n"
            "for d in ('/content/vol/fingerprints','/content/vol/simulated','/content/vol/checkpoints','/content/vol/results'):\n"
            "    os.makedirs(d, exist_ok=True)\n"
            "mem = subprocess.check_output(['free', '-h'], text=True).strip()\n"
            "gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], text=True).strip()\n"
            "print('VM_READY', gpu, '| torch', torch.__version__, flush=True)\n"
            "print(mem, flush=True)\n"
        )
        sf = COLAB_DIR / f"_prep_{session}.py"
        sf.write_text(prep_py)
        try:
            colab_ops.exec_with_retry(session, sf, remote_timeout=60, local_timeout=90.0, retries=3, sentinel="VM_READY", config=cfg)
        finally:
            sf.unlink(missing_ok=True)

        # 2. Upload temporary shared files first (ssl_model.ckpt & combined.parquet), then release local temp lock!
        ups = _arm_uploads(arm, dreams_tmp, slim_tmp, val_panel=getattr(args, "val_exact_formula_panel", ""))
        for src_p, rem_p in ups[:2]:
            colab_ops.upload_chunked(session, src_p, rem_p, chunk_mb=30, config=cfg)
        _release_once()

        # 3. Upload remaining read-only static inputs
        for src_p, rem_p in ups[2:]:
            colab_ops.upload_chunked(session, src_p, rem_p, chunk_mb=30, config=cfg)

        log(f"[{run_name}] all static inputs uploaded -> launching {args.epochs}-epoch fast_path training on {session}...")
        _run_bg_to_file(
            session, cfg, run_name, cmd, out_dir / "driver.log",
            poll_sec=60, max_seconds=float(args.max_seconds), max_idle_seconds=1200.0,
        )

        extra_ckpts = bool(getattr(args, "save_curriculum_epochs", False) or getattr(args, "keep_last_k", 0) > 0)
        expect_ema = bool(getattr(args, "ema_decay", 0.0) > 0.0)
        done_ok = pull_ranker_outputs(session, cfg, run_name, out_dir, extra_ckpts=extra_ckpts, expect_ema=expect_ema)
        if not done_ok:
            raise RuntimeError(f"[{run_name}] finished but required files missing after download")
        rec = json.loads((out_dir / f"{run_name}.json").read_text())
        log(
            f"[{run_name}] COMPLETE! epochs={len(rec.get('epochs', []))}, best={rec.get('best')}, "
            f"last_val_mrr25={rec['epochs'][-1]['val']['mrr@25']:.4f}, elapsed_s={rec.get('elapsed_s')}"
        )
        return {
            "arm": arm,
            "run_name": run_name,
            "session": session,
            "ok": True,
            "best": rec.get("best"),
            "epochs": len(rec.get("epochs", [])),
            "elapsed_s": rec.get("elapsed_s"),
        }
    finally:
        _release_once()
        if started:
            if not done_ok:
                log(f"[{run_name}] emergency rescue attempt before stopping {session}...")
                extra_ckpts = bool(getattr(args, "save_curriculum_epochs", False) or getattr(args, "keep_last_k", 0) > 0)
                expect_ema = bool(getattr(args, "ema_decay", 0.0) > 0.0)
                pull_ranker_outputs(session, cfg, run_name, out_dir, extra_ckpts=extra_ckpts, expect_ema=expect_ema)
            colab_ops.run_colab("stop", "-s", session, timeout=120.0, check=False, config=cfg)
            t_vm_end = time.monotonic()
            vm_s = round(t_vm_end - t_vm_start, 1) if t_vm_start else 0.0
            log(f"[{run_name}] stopped {session} cleanly after {vm_s:.1f} s (~{vm_s / 3600 * 2.33:.2f} CU @ 2.33 CU/hr)")


def cmd_plan(args: argparse.Namespace) -> None:
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    code_tar = build_ranker_v2_tarball(COLAB_DIR / "ranker_v2_code_plan.tar.gz")
    log(f"Code tarball: {code_tar} ({code_tar.stat().st_size / 1e3:.1f} KB)")
    code_tar.unlink(missing_ok=True)
    for label, p in (
        ("combined.parquet (raw -> slim ~700MB)", MAIN / "build" / "clean" / "combined.parquet"),
        ("pool_A.parquet", DEFAULT_POOL_A),
        ("library_keys.parquet", DEFAULT_LIB_KEYS),
        ("fingerprints/pool_A.parquet", DEFAULT_FP_POOL),
        ("fingerprints/library.parquet", DEFAULT_FP_LIB),
        ("fingerprints/simulated.parquet", DEFAULT_FP_SIM),
        ("exact_formula_negatives.parquet", DEFAULT_EXACT_NEG),
        ("train_molecule_formulas.parquet", DEFAULT_TMF),
        ("factory_manifest.json (Arm A)", DEFAULT_MANIFEST),
        ("simulated_molecules.parquet", DEFAULT_SIM_MOLS),
        ("simulated_s3_arm3_pos_mh.parquet", DEFAULT_POS_MH),
        ("simulated_s2_neg_mh.parquet", DEFAULT_NEG_MH),
        ("simulated_s2_neg_formate.parquet (Arm A only)", DEFAULT_NEG_FORMATE),
    ):
        status = f"{p.stat().st_size / 1e6:8.1f} MB" if p.is_file() else f"MISSING ({p})"
        log(f"  {label:48s}: {status}")
    colab_ops.check_status(sess_cfg("status"))


def cmd_train_parallel(args: argparse.Namespace) -> None:
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    arms = [a.strip().upper() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ("A", "B"):
            raise ValueError(f"unknown arm {a!r}")

    req_files = [
        DEFAULT_POOL_A, DEFAULT_LIB_KEYS, DEFAULT_FP_POOL, DEFAULT_FP_LIB, DEFAULT_FP_SIM,
        DEFAULT_EXACT_NEG, DEFAULT_TMF, DEFAULT_SIM_MOLS, DEFAULT_POS_MH, DEFAULT_NEG_MH,
    ]
    if "A" in arms:
        req_files.extend([DEFAULT_MANIFEST, DEFAULT_NEG_FORMATE])
    if getattr(args, "val_exact_formula_panel", ""):
        req_files.append(Path(args.val_exact_formula_panel))
    for p in req_files:
        if not p.is_file():
            raise FileNotFoundError(f"missing required input: {p}")

    ts = int(time.time()) % 100000
    code_tar = build_ranker_v2_tarball(COLAB_DIR / f"ranker_v2_code_{ts}.tar.gz")
    dreams_tmp = COLAB_DIR / f"_tmp_ssl_model_{ts}.ckpt"
    slim_tmp = COLAB_DIR / f"_tmp_combined_slim_{ts}.parquet"

    cu_before = None
    cu_after = None
    status_cfg = sess_cfg("status")

    # Refcount cleanup so temp local files (2.1 GB) vanish the instant all arms finish uploading them!
    rem_lock = threading.Lock()
    rem_arms = {"n": len(arms)}

    def release_temps():
        with rem_lock:
            rem_arms["n"] -= 1
            if rem_arms["n"] <= 0:
                for tp in (dreams_tmp, slim_tmp):
                    if tp.exists():
                        tp.unlink(missing_ok=True)
                        log(f"Deleted temporary local {tp.name} immediately after parallel uploads finished.")

    try:
        # Prepare temp files BEFORE allocating any Colab VM (0 CU spent!)
        prepare_local_dreams(dreams_tmp)
        build_slim_library(slim_tmp)

        log("=== Colab usage & sessions BEFORE starting ===")
        u0 = colab_ops.run_colab("usage", timeout=60.0, config=status_cfg)
        cu_before = parse_cu_balance(u0.stdout)
        colab_ops.run_colab("sessions", timeout=60.0, config=status_cfg)

        sessions = {
            "A": f"e2v2-a-{ts}",
            "B": f"e2v2-b-{ts}",
        }
        results = {}
        errors = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(arms)) as ex:
            futs = {
                ex.submit(run_one_arm, a, sessions[a], code_tar, dreams_tmp, slim_tmp, release_temps, args): a
                for a in arms
            }
            for fut in concurrent.futures.as_completed(futs):
                a = futs[fut]
                try:
                    results[a] = fut.result()
                except Exception as e:
                    errors[a] = f"{type(e).__name__}: {e}"
                    log(f"[Arm {a}] FAILED: {errors[a]}")

        summary_path = RV2_BUILD / "train_parallel_summary.json"
        summary = {"results": results, "errors": errors, "ts": ts}
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        if errors:
            raise RuntimeError(f"One or more arms failed: {errors}")
    finally:
        for tp in (dreams_tmp, slim_tmp, code_tar):
            tp.unlink(missing_ok=True)
        log("=== Colab usage & sessions AFTER stopping ===")
        u1 = colab_ops.run_colab("usage", timeout=60.0, check=False, config=status_cfg)
        cu_after = parse_cu_balance(u1.stdout)
        colab_ops.run_colab("sessions", timeout=60.0, check=False, config=status_cfg)
        if cu_before is not None and cu_after is not None:
            cu_spent = round(cu_before - cu_after, 3)
            log(f"Exact Colab CU: before={cu_before:.2f}, after={cu_after:.2f}, spent={cu_spent:.3f} CU")
            sp = RV2_BUILD / "train_parallel_summary.json"
            if sp.is_file():
                d = json.loads(sp.read_text())
                d["colab_cu"] = {"before": cu_before, "after": cu_after, "spent": cu_spent}
                sp.write_text(json.dumps(d, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--arms", default="A,B", help="comma-separated arms to run in parallel: A,B (default)")
        p.add_argument("--arm-a-name", default="ranker_v2_mp50_35_15")
        p.add_argument("--arm-b-name", default="ranker_v2_mp60_40")
        p.add_argument("--epochs", type=int, default=30)
        p.add_argument("--batch-size", type=int, default=256)
        p.add_argument("--patience", type=int, default=1000)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--simulated-cap", type=float, default=0.6666667)
        p.add_argument("--curriculum-final-share", type=float, default=0.25)
        p.add_argument("--k-negatives", type=int, default=16)
        p.add_argument("--curriculum-lr-restart", type=float, default=0.3)
        p.add_argument("--negative-library-share", type=float, default=0.5)
        p.add_argument("--exact-pubchem-share", type=float, default=0.5)
        p.add_argument("--lr-pretrained", type=float, default=1e-5)
        p.add_argument("--lr-new", type=float, default=1e-3)
        p.add_argument("--lr-fourier-ext", type=float, default=1e-4)
        p.add_argument("--weight-decay", type=float, default=0.01)
        p.add_argument("--temperature", type=float, default=0.05)
        p.add_argument("--learn-temperature", action=argparse.BooleanOptionalAction, default=False)
        p.add_argument("--condition-dropout", type=float, default=0.0)
        p.add_argument("--warmup-steps", "--lr-warmup-steps", dest="warmup_steps", type=int, default=None)
        p.add_argument("--lr-warmup-epochs", type=float, default=0.5)
        p.add_argument("--unfreeze-warmup-steps", type=int, default=None)
        p.add_argument("--unfreeze-warmup-epochs", type=float, default=1.0)
        p.add_argument("--val-mode", default="deterministic_pooled", choices=("deterministic_pooled", "legacy_single"))
        p.add_argument("--val-exact-formula-panel", default="")
        p.add_argument("--ema-decay", type=float, default=0.0)
        p.add_argument("--save-curriculum-epochs", action=argparse.BooleanOptionalAction, default=False)
        p.add_argument("--keep-last-k", type=int, default=0)
        p.add_argument("--processes", type=int, default=12)
        p.add_argument("--max-seconds", type=float, default=36000.0)

    pp = sub.add_parser("plan")
    _add_common(pp)

    pt = sub.add_parser("train-parallel")
    _add_common(pt)

    args = ap.parse_args()
    if args.cmd == "plan":
        cmd_plan(args)
    elif args.cmd == "train-parallel":
        cmd_train_parallel(args)


if __name__ == "__main__":
    main()
