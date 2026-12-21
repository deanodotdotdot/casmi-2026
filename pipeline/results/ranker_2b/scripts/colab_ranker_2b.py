"""Single-VM sequential Google Colab orchestrator for Experiment 2b (`exp-ranker-2b`).

Strictly enforces every Experiment 2b operational rule:
  - AT MOST 1 Colab VM at a time (`--gpu A100 --fallback-gpu L4`), zero contention with Exp 2a (`L4 + T4`).
  - Session prefix `e2b-*`, isolated `--config build/ranker_2b/colab/sessions_<session>.json`.
  - Uploads static training data (`combined.parquet` slim 8-col, `simulated_timstof_s2_arm3.parquet`, `pool_A`,
    precomputed fingerprints, `exact_formula_negatives.parquet`, `train_molecule_formulas.parquet`, `ssl_model.ckpt`)
    ONCE and reuses the exact same VM to train Arm 1 (`e2b_iso`) and Arm 2 (`e2b_sqrt_iso`) sequentially — AND reuses
    the VM-cached `/content/vol/fingerprints/exact_formula.parquet` computed during Arm 1 for Arm 2!
  - Always runs training detached (`run_remote_bg`), syncs checkpoints (`best.pt`, `last.pt`, record JSON, `train.log`)
    atomically with SHA-256 verification, cleans up temporary local upload caches immediately, and ALWAYS calls
    `colab stop -s <session>` inside `finally:`.
  - Prints `colab usage` and `colab sessions` before AND after so exact CU spend is recorded.

Subcommands:
  plan        Dry run: build code tarball, print upload sizes and `colab usage`/`sessions` without allocating a VM.
  train-both  Allocate ONE VM, upload static inputs once, run Arm 1 (`e2b_iso`) then Arm 2 (`e2b_sqrt_iso`),
              download both checkpoints & logs, and stop the VM cleanly.
  attach      Reattach to a live `e2b-*` session (e.g. if local process disconnected), rescue/complete Arm 1 & Arm 2,
              and stop the VM cleanly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))

import colab_ops  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

MAIN = INPUTS.parent
R2B_BUILD = OUT / "ranker_2b"
COLAB_DIR = R2B_BUILD / "colab"
colab_ops.C.COLAB_DIR = COLAB_DIR

DREAMS_URL = "https://zenodo.org/records/10997887/files/ssl_model.ckpt?download=1"
DREAMS_SHA256 = "4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef"

TRACK2_DIR = Path("/home/dean/mass-spec-exp-timstof-downstream/build/timstof_downstream/track2")
DEFAULT_SIM = TRACK2_DIR / "simulated_timstof_s2_arm3.parquet"
DEFAULT_SIM_MOLS = TRACK2_DIR / "simulated_timstof_s2_arm3_molecules.parquet"
DEFAULT_FP_LIB = TRACK2_DIR / "fingerprints" / "library.parquet"
DEFAULT_FP_SIM = TRACK2_DIR / "fingerprints" / "simulated.parquet"
DEFAULT_EXACT_NEG = R2B_BUILD / "negatives" / "exact_formula_negatives.parquet"
DEFAULT_TMF = R2B_BUILD / "negatives" / "train_molecule_formulas.parquet"


def log(msg: str) -> None:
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


def build_ranker_2b_tarball(out_path: Path) -> Path:
    """Package worktree-local `pipeline/results/ranker_2b/ranker/` as `ranker/`, `clean/`, and frozen exclude files."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tar.gz.tmp")
    ranker_src = ROOT / "pipeline" / "results" / "ranker_2b" / "ranker"
    if not (ranker_src / "train.py").is_file():
        raise FileNotFoundError(f"missing worktree-local trainer: {ranker_src}")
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
    """Write a temporary slim 8-column copy of combined.parquet (bit-identical values, ~half upload size)."""
    import pyarrow.parquet as pq

    cols = [
        "molecule_key", "normalized_smiles", "adduct", "instrument_class",
        "collision_energy_ev", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
    ]
    src = MAIN / "build" / "clean" / "combined.parquet"
    dst.parent.mkdir(parents=True, exist_ok=True)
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
    """Download DreaMS ssl_model.ckpt locally BEFORE allocating Colab VM (0 CU spent) and verify SHA-256."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and sha256_file(dst) == DREAMS_SHA256:
        log(f"Verified existing local {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)")
        return dst
    tmp = dst.with_suffix(".ckpt.tmp")
    log(f"Downloading verified DreaMS ssl_model.ckpt locally (before VM allocation) -> {dst}...")
    try:
        # Try Modal read-only volume first if available (fast), else Zenodo direct curl
        got_modal = False
        modal_bin = Path(sys.executable).with_name("modal")
        if modal_bin.is_file():
            r = subprocess.run(
                [str(modal_bin), "volume", "get", "--force", "mass-spec-ranker-data", "ssl_model.ckpt", str(tmp)],
                capture_output=True, text=True, timeout=300,
            )
            if r.returncode == 0 and tmp.is_file() and sha256_file(tmp) == DREAMS_SHA256:
                got_modal = True
                log("Pulled verified ssl_model.ckpt from read-only Modal volume mass-spec-ranker-data.")
            else:
                tmp.unlink(missing_ok=True)
        if not got_modal:
            subprocess.run(["curl", "-fSL", "--retry", "3", "-o", str(tmp), DREAMS_URL], check=True)
            got = sha256_file(tmp)
            if got != DREAMS_SHA256:
                raise RuntimeError(f"Local ssl_model.ckpt SHA-256 mismatch: {got} != {DREAMS_SHA256}")
        os.replace(tmp, dst)
        log(f"Verified local {dst.name} ({dst.stat().st_size / 1e6:.1f} MB, sha256={DREAMS_SHA256[:12]}...)")
        return dst
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def pull_ranker_outputs(session: str, cfg: Path, run_name: str, out_dir: Path) -> bool:
    out_dir.mkdir(parents=True, exist_ok=True)
    for remote, local in (
        (f"/content/vol/checkpoints/{run_name}/best.pt", out_dir / "best.pt"),
        (f"/content/vol/checkpoints/{run_name}/last.pt", out_dir / "last.pt"),
        (f"/content/vol/results/{run_name}.json", out_dir / f"{run_name}.json"),
        (f"/content/vol/checkpoints/{run_name}/train.log", out_dir / "train.log"),
    ):
        try:
            colab_ops.download_chunked(session, remote, local, chunk_mb=30, config=cfg)
            log(f"[{run_name}] downloaded {local.name} ({local.stat().st_size / 1e6:.2f} MB)")
        except Exception as e:
            log(f"[{run_name}] warning downloading {remote}: {e}")
    for fn, sha_fn in (("best.pt", "best.sha256"), ("last.pt", "last.sha256")):
        p = out_dir / fn
        if p.is_file():
            (out_dir / sha_fn).write_text(sha256_file(p) + "\n")
    return (out_dir / "last.pt").is_file() and (out_dir / "best.pt").is_file() and (out_dir / f"{run_name}.json").is_file()


def train_cmd(
    run_name: str,
    intensity_transform: str,
    args: argparse.Namespace,
    sim_name: str,
) -> list[str]:
    return [
        "python3", "-I", "/content/work/ranker/train.py",
        "--preset", "E2",
        "--run-name", run_name,
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--device", "cuda",
        "--set",
        f"patience={args.patience}",
        f"seed={args.seed}",
        f"simulated_cap={args.simulated_cap}",
        f"simulated=/content/vol/simulated/{sim_name}",
        f"curriculum_final_share={args.curriculum_final_share}",
        f"k_negatives={args.k_negatives}",
        f"curriculum_lr_restart={args.curriculum_lr_restart}",
        f"negative_library_share={args.negative_library_share}",
        f"exact_pubchem_share={args.exact_pubchem_share}",
        f"intensity_transform={intensity_transform}",
        "exact_formula_negatives=/content/vol/exact_formula_negatives.parquet",
        "train_molecule_formulas=/content/vol/train_molecule_formulas.parquet",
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


def cmd_plan(args: argparse.Namespace) -> None:
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    code_tar = build_ranker_2b_tarball(COLAB_DIR / "ranker_2b_code.tar.gz")
    log(f"Code tarball: {code_tar} ({code_tar.stat().st_size / 1e3:.1f} KB)")
    items = [
        ("pool_A.parquet", MAIN / "build" / "ranker" / "pool_A.parquet"),
        ("library_keys.parquet", MAIN / "build" / "ranker" / "library_keys.parquet"),
        ("fingerprints/pool_A.parquet", MAIN / "build" / "ranker" / "fingerprints" / "pool_A.parquet"),
        ("fingerprints/library.parquet", DEFAULT_FP_LIB),
        ("fingerprints/simulated.parquet", DEFAULT_FP_SIM),
        ("simulated_timstof_s2_arm3_molecules.parquet", Path(args.sim_mols)),
        ("simulated_timstof_s2_arm3.parquet", Path(args.simulated)),
        ("exact_formula_negatives.parquet", Path(args.exact_neg)),
        ("train_molecule_formulas.parquet", Path(args.tmf)),
        ("combined.parquet (raw -> slim ~700MB)", MAIN / "build" / "clean" / "combined.parquet"),
    ]
    tot = 0
    for label, p in items:
        if p.is_file():
            sz = p.stat().st_size
            tot += sz
            log(f"  [OK]      {label:46s}: {sz / 1e6:8.1f} MB")
        else:
            log(f"  [MISSING] {label:46s}: {p}")
    log(f"Total raw static input size (before slimming combined.parquet): {tot / 1e6:.1f} MB")
    colab_ops.check_status(sess_cfg("status"))


def cmd_train_both(args: argparse.Namespace) -> None:
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    arm1_out = R2B_BUILD / "rankers" / args.arm1_name
    arm2_out = R2B_BUILD / "rankers" / args.arm2_name
    arm1_out.mkdir(parents=True, exist_ok=True)
    arm2_out.mkdir(parents=True, exist_ok=True)

    sim_path = Path(args.simulated).resolve()
    sim_mol_path = Path(args.sim_mols).resolve()
    exact_neg_path = Path(args.exact_neg).resolve()
    tmf_path = Path(args.tmf).resolve()
    for p in (sim_path, sim_mol_path, exact_neg_path, tmf_path, DEFAULT_FP_LIB, DEFAULT_FP_SIM):
        if not p.is_file():
            raise FileNotFoundError(f"missing required input: {p}")

    session = f"{args.session_prefix}-{int(time.time()) % 100000}"
    cfg = sess_cfg(session)
    code_tar = build_ranker_2b_tarball(COLAB_DIR / f"ranker_2b_code_{session}.tar.gz")
    started = False
    arm1_started = False
    arm1_done = False
    arm2_started = False
    arm2_done = False
    dreams_tmp = COLAB_DIR / f"_tmp_ssl_model_{session}.ckpt"
    slim_tmp = COLAB_DIR / f"_tmp_combined_slim_{session}.parquet"

    try:
        # Prepare temp upload caches locally BEFORE allocating Colab VM (0 CU spent!)
        prepare_local_dreams(dreams_tmp)
        build_slim_library(slim_tmp)

        log("=== Colab usage BEFORE starting ===")
        colab_ops.check_status(cfg)

        gpu_got = colab_ops.allocate_session(
            session, args.gpu, high_mem=args.high_mem, fallback_gpu=args.fallback_gpu, retries=1, config=cfg
        )
        started = True
        log(f"[e2b] allocated {gpu_got} on session {session} (cfg={cfg})")

        # 1. Code + deps + dirs
        colab_ops.upload_chunked(session, code_tar, "/content/code.tar.gz", chunk_mb=25, config=cfg)
        colab_ops.ensure_remote_env(session, cfg)
        mk_py = (
            "import os\n"
            "for d in ('/content/vol/fingerprints','/content/vol/simulated','/content/vol/checkpoints','/content/vol/results'):\n"
            "    os.makedirs(d, exist_ok=True)\n"
            "print('DIRS_OK', flush=True)\n"
        )
        sf = COLAB_DIR / f"_dirs_{session}.py"
        sf.write_text(mk_py)
        try:
            colab_ops.exec_with_retry(session, sf, remote_timeout=60, local_timeout=90.0, retries=3, sentinel="DIRS_OK", config=cfg)
        finally:
            sf.unlink(missing_ok=True)

        # 2. Upload DreaMS checkpoint & slim library, then IMMEDIATELY delete local temp files!
        colab_ops.upload_chunked(session, dreams_tmp, "/content/vol/ssl_model.ckpt", chunk_mb=30, config=cfg)
        dreams_tmp.unlink(missing_ok=True)
        log(f"Deleted temporary local {dreams_tmp.name} immediately after upload.")

        colab_ops.upload_chunked(session, slim_tmp, "/content/vol/combined.parquet", chunk_mb=30, config=cfg)
        slim_tmp.unlink(missing_ok=True)
        log(f"Deleted temporary local {slim_tmp.name} immediately after upload.")

        # 3. Upload static inputs ONCE
        uploads = [
            (MAIN / "build" / "ranker" / "pool_A.parquet", "/content/vol/pool_A.parquet"),
            (MAIN / "build" / "ranker" / "library_keys.parquet", "/content/vol/library_keys.parquet"),
            (MAIN / "build" / "ranker" / "fingerprints" / "pool_A.parquet", "/content/vol/fingerprints/pool_A.parquet"),
            (DEFAULT_FP_LIB, "/content/vol/fingerprints/library.parquet"),
            (DEFAULT_FP_SIM, "/content/vol/fingerprints/simulated.parquet"),
            (sim_mol_path, f"/content/vol/simulated/{sim_mol_path.name}"),
            (sim_path, f"/content/vol/simulated/{sim_path.name}"),
            (exact_neg_path, "/content/vol/exact_formula_negatives.parquet"),
            (tmf_path, "/content/vol/train_molecule_formulas.parquet"),
        ]
        for src_p, rem_p in uploads:
            colab_ops.upload_chunked(session, src_p, rem_p, chunk_mb=30, config=cfg)

        # 4. Arm 1: exact-formula hard negatives + linear peak intensities
        if not args.skip_arm1:
            log(f"=== Launching Arm 1 ({args.arm1_name}: exact-formula negatives, linear intensity) on {session} ===")
            cmd1 = train_cmd(args.arm1_name, "linear", args, sim_path.name)
            arm1_started = True
            colab_ops.run_remote_bg(
                session,
                f"train_{args.arm1_name}",
                cmd1,
                poll_sec=60,
                max_seconds=float(args.max_seconds),
                max_idle_seconds=1200.0,
                config=cfg,
            )
            arm1_done = pull_ranker_outputs(session, cfg, args.arm1_name, arm1_out)
            if not arm1_done:
                raise RuntimeError(f"Arm 1 ({args.arm1_name}) completed but required files missing after download")
            rec1 = json.loads((arm1_out / f"{args.arm1_name}.json").read_text())
            log(
                f"[{args.arm1_name}] DONE! epochs={len(rec1.get('epochs', []))}, best={rec1.get('best')}, "
                f"last_val_mrr25={rec1['epochs'][-1]['val']['mrr@25']:.4f}"
            )
            # Free Arm 1 checkpoints on VM before Arm 2 (keep /content/vol/fingerprints/exact_formula.parquet!)
            clean_py = f"import shutil; shutil.rmtree('/content/vol/checkpoints/{args.arm1_name}', ignore_errors=True); print('CLEAN_OK', flush=True)\n"
            cf = COLAB_DIR / f"_clean_{session}.py"
            cf.write_text(clean_py)
            try:
                colab_ops.exec_with_retry(session, cf, remote_timeout=60, local_timeout=90.0, retries=3, sentinel="CLEAN_OK", config=cfg)
            finally:
                cf.unlink(missing_ok=True)
            log("=== Colab usage BETWEEN Arm 1 and Arm 2 ===")
            colab_ops.run_colab("usage", timeout=60.0, check=False, config=cfg)
        else:
            arm1_done = True

        # 5. Arm 2: identical + sqrt peak intensities (ZERO re-upload AND zero re-fingerprinting!)
        log(f"=== Launching Arm 2 ({args.arm2_name}: exact-formula negatives + sqrt intensity) on REUSED VM {session} ===")
        cmd2 = train_cmd(args.arm2_name, "sqrt", args, sim_path.name)
        arm2_started = True
        colab_ops.run_remote_bg(
            session,
            f"train_{args.arm2_name}",
            cmd2,
            poll_sec=60,
            max_seconds=float(args.max_seconds),
            max_idle_seconds=1200.0,
            config=cfg,
        )
        arm2_done = pull_ranker_outputs(session, cfg, args.arm2_name, arm2_out)
        if not arm2_done:
            raise RuntimeError(f"Arm 2 ({args.arm2_name}) completed but required files missing after download")
        rec2 = json.loads((arm2_out / f"{args.arm2_name}.json").read_text())
        log(
            f"[{args.arm2_name}] DONE! epochs={len(rec2.get('epochs', []))}, best={rec2.get('best')}, "
            f"last_val_mrr25={rec2['epochs'][-1]['val']['mrr@25']:.4f}"
        )
    finally:
        dreams_tmp.unlink(missing_ok=True)
        slim_tmp.unlink(missing_ok=True)
        if started:
            if arm1_started and not arm1_done:
                log(f"Emergency rescue attempt for {args.arm1_name} before stopping {session}...")
                pull_ranker_outputs(session, cfg, args.arm1_name, arm1_out)
            elif arm2_started and not arm2_done:
                log(f"Emergency rescue attempt for {args.arm2_name} before stopping {session}...")
                pull_ranker_outputs(session, cfg, args.arm2_name, arm2_out)
            colab_ops.run_colab("stop", "-s", session, timeout=120.0, check=False, config=cfg)
        code_tar.unlink(missing_ok=True)
        log("=== Colab usage AFTER stopping ===")
        colab_ops.check_status(cfg)


def _poll_existing_bg(
    session: str,
    cfg: Path,
    job_name: str,
    poll_sec: int = 60,
    max_seconds: float = 46800.0,
    max_idle_seconds: float = 1200.0,
) -> None:
    log_path = f"/content/_bg_{job_name}.log"
    rc_path = f"/content/_bg_{job_name}.rc"
    pid_path = f"/content/_bg_{job_name}.pid"
    t0 = time.monotonic()
    t_progress = t0
    offset = -1
    consecutive_errs = 0

    while True:
        now = time.monotonic()
        if now - t0 > max_seconds:
            raise RuntimeError(f"attached remote job {job_name} exceeded max_seconds={max_seconds}")
        if now - t_progress > max_idle_seconds:
            raise RuntimeError(f"attached remote job {job_name} produced no log output for {max_idle_seconds}s")

        poll_py = f"""
import json, os, subprocess
log_p, rc_p, pid_p = {log_path!r}, {rc_path!r}, {pid_path!r}
off = {offset}
chunk = ''
new_off = off
if os.path.exists(log_p):
    sz = os.path.getsize(log_p)
    if off < 0:
        off = max(0, sz - 4096)
    if sz > off:
        with open(log_p, 'rb') as f:
            f.seek(off)
            raw = f.read(min(sz - off, 512 * 1024))
        new_off = off + len(raw)
        chunk = raw.decode('utf-8', errors='replace')
    else:
        new_off = sz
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
if not done and not chunk:
    try:
        gpu_stat = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader'],
            text=True, timeout=5
        ).strip()
    except Exception:
        gpu_stat = ''
if chunk:
    print(chunk, end='', flush=True)
print('\\nBG_POLL:' + json.dumps({{'done': done, 'rc': rc, 'alive': alive, 'offset': new_off, 'gpu': gpu_stat}}), flush=True)
"""
        pf = COLAB_DIR / f"_bgattach_{session}_{job_name}.py"
        pf.write_text(poll_py)
        try:
            res = colab_ops.exec_with_retry(
                session, pf, remote_timeout=60, local_timeout=90.0, retries=3,
                sentinel="BG_POLL:", restart_on_fail=False, config=cfg,
            )
            consecutive_errs = 0
        except Exception as e:
            consecutive_errs += 1
            log(f"  attach poll warning ({consecutive_errs}/5) for {job_name}: {e}")
            if consecutive_errs >= 5:
                raise RuntimeError(f"lost contact with attached job {job_name}: {e}")
            time.sleep(poll_sec)
            continue
        finally:
            pf.unlink(missing_ok=True)

        meta = None
        for line in res.stdout.splitlines():
            if line.startswith("BG_POLL:"):
                meta = json.loads(line[len("BG_POLL:"):])
        if meta is not None:
            if meta["offset"] > offset:
                offset = int(meta["offset"])
                t_progress = time.monotonic()
            elif meta.get("gpu") and (time.monotonic() - t_progress) >= 90.0:
                log(f"  [{session}/{job_name}] heartbeat: alive={meta['alive']}, gpu=({meta['gpu']})")
            if meta["done"]:
                if meta["rc"] != 0:
                    raise RuntimeError(f"attached remote job {job_name} exited with code {meta['rc']}")
                return
            if not meta["alive"]:
                raise RuntimeError(f"attached remote job {job_name} died without writing rc")
        time.sleep(poll_sec)


def cmd_attach_and_chain(args: argparse.Namespace) -> None:
    """Attach to a running Arm 1 job on a live Colab VM, download Arm 1 outputs, then chain Arm 2 on the exact same VM."""
    session = args.session
    cfg = Path(args.config).resolve()
    sim_name = Path(args.simulated).name
    arm1_out = R2B_BUILD / "rankers" / args.arm1_name
    arm2_out = R2B_BUILD / "rankers" / args.arm2_name
    arm1_done = False
    arm2_started = False
    arm2_done = False

    try:
        log(f"[attach-and-chain] attaching to train_{args.arm1_name} on {session} (max_seconds={args.max_seconds})...")
        _poll_existing_bg(
            session, cfg, f"train_{args.arm1_name}",
            poll_sec=60, max_seconds=float(args.max_seconds), max_idle_seconds=1200.0,
        )
        log(f"[{args.arm1_name}] remote training complete! Downloading best.pt, last.pt, JSON, train.log...")
        arm1_done = pull_ranker_outputs(session, cfg, args.arm1_name, arm1_out)
        if not arm1_done:
            raise RuntimeError(f"Arm 1 ({args.arm1_name}) finished but required outputs missing")
        rec1 = json.loads((arm1_out / f"{args.arm1_name}.json").read_text())
        log(
            f"[{args.arm1_name}] DONE! epochs={len(rec1.get('epochs', []))}, best={rec1.get('best')}, "
            f"last_val_mrr25={rec1['epochs'][-1]['val']['mrr@25']:.4f}"
        )

        if args.arm1_only:
            log(f"[attach-and-chain] --arm1-only set: skipping Arm 2 on {session} and stopping VM cleanly.")
            return

        # Free Arm 1 checkpoints on VM before Arm 2 (keep cached exact_formula.parquet fingerprints!)
        clean_py = f"import shutil; shutil.rmtree('/content/vol/checkpoints/{args.arm1_name}', ignore_errors=True); print('CLEAN_OK', flush=True)\n"
        cf = COLAB_DIR / f"_clean_{session}.py"
        cf.write_text(clean_py)
        try:
            colab_ops.exec_with_retry(session, cf, remote_timeout=60, local_timeout=90.0, retries=3, sentinel="CLEAN_OK", config=cfg)
        finally:
            cf.unlink(missing_ok=True)
        log("=== Colab usage BETWEEN Arm 1 and Arm 2 ===")
        colab_ops.run_colab("usage", timeout=60.0, check=False, config=cfg)

        log(f"=== Launching Arm 2 ({args.arm2_name}: exact-formula negatives + sqrt intensity) on REUSED VM {session} ===")
        cmd2 = train_cmd(args.arm2_name, "sqrt", args, sim_name)
        arm2_started = True
        colab_ops.run_remote_bg(
            session,
            f"train_{args.arm2_name}",
            cmd2,
            poll_sec=60,
            max_seconds=float(args.max_seconds),
            max_idle_seconds=1200.0,
            config=cfg,
        )
        arm2_done = pull_ranker_outputs(session, cfg, args.arm2_name, arm2_out)
        if not arm2_done:
            raise RuntimeError(f"Arm 2 ({args.arm2_name}) completed but required outputs missing")
        rec2 = json.loads((arm2_out / f"{args.arm2_name}.json").read_text())
        log(
            f"[{args.arm2_name}] DONE! epochs={len(rec2.get('epochs', []))}, best={rec2.get('best')}, "
            f"last_val_mrr25={rec2['epochs'][-1]['val']['mrr@25']:.4f}"
        )
    finally:
        if not arm1_done:
            log(f"Emergency rescue attempt for {args.arm1_name} before stopping {session}...")
            pull_ranker_outputs(session, cfg, args.arm1_name, arm1_out)
        elif arm2_started and not arm2_done:
            log(f"Emergency rescue attempt for {args.arm2_name} before stopping {session}...")
            pull_ranker_outputs(session, cfg, args.arm2_name, arm2_out)
        colab_ops.run_colab("stop", "-s", session, timeout=120.0, check=False, config=cfg)
        log("=== Colab usage AFTER stopping ===")
        colab_ops.check_status(cfg)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--simulated", default=str(DEFAULT_SIM))
        p.add_argument("--sim-mols", default=str(DEFAULT_SIM_MOLS))
        p.add_argument("--exact-neg", default=str(DEFAULT_EXACT_NEG))
        p.add_argument("--tmf", default=str(DEFAULT_TMF))
        p.add_argument("--arm1-name", default="e2b_iso")
        p.add_argument("--arm2-name", default="e2b_sqrt_iso")
        p.add_argument("--gpu", default="A100")
        p.add_argument("--fallback-gpu", default="L4")
        p.add_argument("--high-mem", action="store_true")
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
        p.add_argument("--processes", type=int, default=12)
        p.add_argument("--max-seconds", type=float, default=46800.0)
        p.add_argument("--session-prefix", default="e2b-ab")
        p.add_argument("--skip-arm1", action="store_true")
        p.add_argument("--arm1-only", action="store_true")

    pp = sub.add_parser("plan")
    _add_common(pp)

    pt = sub.add_parser("train-both")
    _add_common(pt)

    pa_cmd = sub.add_parser("attach-and-chain")
    _add_common(pa_cmd)
    pa_cmd.add_argument("--session", required=True)
    pa_cmd.add_argument("--config", required=True)

    args = ap.parse_args()
    if args.cmd == "plan":
        cmd_plan(args)
    elif args.cmd == "train-both":
        cmd_train_both(args)
    elif args.cmd == "attach-and-chain":
        cmd_attach_and_chain(args)


if __name__ == "__main__":
    main()
