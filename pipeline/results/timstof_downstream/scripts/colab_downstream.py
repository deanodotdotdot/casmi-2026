"""Safe, parallel Google Colab orchestrator for Track 1 (GLACIER simulations/v1 stores) and Track 2
(s2_arm3 ranker training table + contrastive ranker training).

Reuses the battle-tested non-interactive Colab primitives in
`pipeline/results/simulator_timstof/scripts/colab_ops.py`:
  - Isolated per-session `--config build/timstof_downstream/colab/sessions_<session>.json`
  - Detached remote jobs (`run_remote_bg`) immune to ~60-min WebSocket drops
  - Chunked SHA-256-verified uploads & downloads
  - Explicit `colab stop -s <session>` guaranteed inside `finally:`
  - Resumable shard downloads + automatic shard cleanup after verified local merge

Subcommands:
  sim-track2     Simulate all ~815k neutral annotated structures at 20/40/60 eV (`timsTOF`) across N parallel GPUs
                 and merge into `simulated_timstof_s2_arm3.parquet` + `_molecules.parquet`.
  sim-track1     Simulate all ~1.17M Track 1 evaluation shortlist jobs (`timsTOF` + `Orbitrap` at 35 eV) across
                 N parallel GPUs and merge into `simulations/v1` stores per instrument.
  train-ranker   Train a contrastive ranker (`sim67_timstof` or `sim50_timstof`) on Colab (`A100` preferred,
                 fallback `L4`) using the exact `ranker/train.py` recipe from `/home/dean/mass-spec-trainer-topup/ranker`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))

import colab_ops  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402

MAIN = INPUTS.parent

DOWNSTREAM_BUILD = ROOT / "build" / "timstof_downstream"
COLAB_DIR = DOWNSTREAM_BUILD / "colab"
# Redirect colab_ops temp scratch files into our downstream worktree build dir
colab_ops.C.COLAB_DIR = COLAB_DIR

DREAMS_URL = "https://zenodo.org/records/10997887/files/ssl_model.ckpt?download=1"
DREAMS_SHA256 = "4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef"
TRAINER_REPO = Path("/home/dean/mass-spec-trainer-topup")

SIM_CODE_INCLUDE = (
    "clean",
    "pipeline/__init__.py",
    "pipeline/paths.py",
    "pipeline/glacier",
    "pipeline/isomer_rank/__init__.py",
    "pipeline/isomer_rank/simulated.py",
    "pipeline/results/timstof_downstream/scripts/simulate_downstream.py",
)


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


def build_sim_code_tarball(out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        for rel in SIM_CODE_INCLUDE:
            src = ROOT / rel
            if not src.exists():
                raise FileNotFoundError(f"missing code path for sim bundle: {src}")
            if src.is_file():
                tf.add(src, arcname=rel)
            else:
                for p in sorted(src.rglob("*")):
                    if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo", ".tmp"):
                        continue
                    tf.add(p, arcname=str(p.relative_to(ROOT)))
    tmp.replace(out_path)
    return out_path


def build_ranker_code_tarball(out_path: Path) -> Path:
    """Package ranker/ (exact 2879d1e3+patch trainer), clean/, and frozen exclude key files."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tar.gz.tmp")
    ranker_src = TRAINER_REPO / "ranker"
    if not (ranker_src / "train.py").is_file():
        raise FileNotFoundError(f"missing trainer repo: {ranker_src}")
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


# ------------------------------------------------------------------------------------------------ Track 2 simulation


def _run_track2_shard(
    shard_idx: int,
    num_shards: int,
    args: argparse.Namespace,
    code_tar: Path,
    ckpt_path: Path,
    ckpt_sha: str,
    structures_path: Path,
    shards_dir: Path,
) -> Path:
    shard_out = shards_dir / f"shard_{shard_idx}"
    shard_out.mkdir(parents=True, exist_ok=True)
    rec_path = shard_out / "shard_record.json"
    spec_local = shard_out / f"simulated_shard_{shard_idx}.parquet"
    mol_local = shard_out / f"molecules_shard_{shard_idx}.parquet"
    if rec_path.exists() and spec_local.exists() and mol_local.exists():
        try:
            old = json.loads(rec_path.read_text())
            if (
                old.get("checkpoint_sha256") == ckpt_sha
                and old.get("shard_idx") == shard_idx
                and old.get("num_shards") == num_shards
            ):
                log(f"[t2sim shard {shard_idx}] already complete locally ({spec_local.stat().st_size / 1e6:.1f} MB), reusing")
                return shard_out
        except Exception:
            pass

    if args.stagger_sec > 0 and shard_idx > 0:
        time.sleep(args.stagger_sec * (shard_idx % max(1, args.max_parallel)))

    session = f"t2sim-s{shard_idx}-{int(time.time()) % 10000}"
    cfg = sess_cfg(session)
    started = False
    try:
        gpu_got = colab_ops.allocate_session(
            session, args.gpu, high_mem=args.high_mem, fallback_gpu=args.fallback_gpu, retries=2, config=cfg
        )
        started = True
        log(f"[t2sim shard {shard_idx}/{num_shards}] allocated {gpu_got} on session {session}")

        colab_ops.upload_chunked(session, code_tar, "/content/code.tar.gz", chunk_mb=25, config=cfg)
        colab_ops.ensure_remote_env(session, cfg)
        colab_ops.upload_chunked(session, ckpt_path, "/content/ckpt.pt", chunk_mb=25, config=cfg)
        colab_ops.upload_chunked(session, structures_path, "/content/structures.parquet", chunk_mb=25, config=cfg)

        cmd = [
            "python3", "-I", "/content/work/pipeline/results/timstof_downstream/scripts/simulate_downstream.py",
            "track2-table",
            "--structures", "/content/structures.parquet",
            "--ckpt", "/content/ckpt.pt",
            "--out", "/content/out",
            "--shard-idx", str(shard_idx),
            "--num-shards", str(num_shards),
            "--device", "cuda",
            "--batch", str(args.batch),
            "--workers", str(args.workers),
            "--gpu-procs", str(args.gpu_procs),
            "--clean-workers", str(args.clean_workers),
        ]
        colab_ops.run_remote_bg(
            session,
            f"t2sim_s{shard_idx}",
            cmd,
            pre_python="import os; os.makedirs('/content/out', exist_ok=True)",
            poll_sec=30,
            max_seconds=7200.0,
            max_idle_seconds=600.0,
            config=cfg,
        )

        colab_ops.download_chunked(session, "/content/out/shard_record.json", rec_path, chunk_mb=25, config=cfg)
        colab_ops.download_chunked(
            session, f"/content/out/simulated_shard_{shard_idx}.parquet", spec_local, chunk_mb=25, config=cfg
        )
        colab_ops.download_chunked(
            session, f"/content/out/molecules_shard_{shard_idx}.parquet", mol_local, chunk_mb=25, config=cfg
        )
        log(f"[t2sim shard {shard_idx}/{num_shards}] downloaded verified shard ({spec_local.stat().st_size / 1e6:.1f} MB)")
        return shard_out
    finally:
        if started:
            colab_ops.run_colab("stop", "-s", session, timeout=120.0, check=False, config=cfg)


def cmd_sim_track2(args: argparse.Namespace) -> None:
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.ckpt).resolve()
    ckpt_sha = sha256_file(ckpt_path)
    structures_path = Path(args.structures).resolve()
    code_tar = build_sim_code_tarball(COLAB_DIR / "code_sim.tar.gz")

    log(f"Track 2 simulation: {args.num_shards} shards (max_parallel={args.max_parallel}), gpu={args.gpu} (fallback={args.fallback_gpu})")
    colab_ops.check_status(sess_cfg("status"))

    shard_indices = [args.only_shard] if args.only_shard is not None else list(range(args.num_shards))
    shard_outs: dict[int, Path] = {}
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=args.max_parallel) as ex:
        futs = {
            ex.submit(_run_track2_shard, i, args.num_shards, args, code_tar, ckpt_path, ckpt_sha, structures_path, shards_dir): i
            for i in shard_indices
        }
        for fut in as_completed(futs):
            si = futs[fut]
            try:
                shard_outs[si] = fut.result()
            except Exception as e:
                log(f"[t2sim shard {si}] FAILED: {e}")
                errors.append(f"shard {si}: {e}")
    if errors:
        raise RuntimeError(f"Track 2 simulation failed on {len(errors)} shard(s): {'; '.join(errors)}")
    if args.only_shard is not None:
        log(f"Single shard {args.only_shard} complete -> {shard_outs[args.only_shard]} (skipping merge)")
        return

    ordered = [str(shard_outs[i]) for i in range(args.num_shards)]
    cmd = [
        sys.executable, "-I", str(ROOT / "pipeline/results/timstof_downstream/scripts/simulate_downstream.py"),
        "merge-track2", "--shards", *ordered, "--out", str(out_dir), "--name", args.name,
    ]
    log(f"Merging {args.num_shards} Track 2 shards into {out_dir}/{args.name}.parquet...")
    subprocess.run(cmd, check=True)

    if not args.keep_shards:
        for i in range(args.num_shards):
            for fname in (f"simulated_shard_{i}.parquet", f"molecules_shard_{i}.parquet"):
                p = shard_outs[i] / fname
                if p.exists():
                    p.unlink()
        log("Cleaned up Track 2 shard parquet files after verified merge.")
    colab_ops.check_status(sess_cfg("status"))


# ------------------------------------------------------------------------------------------------ Track 1 simulation


def _run_track1_shard(
    shard_idx: int,
    num_shards: int,
    args: argparse.Namespace,
    code_tar: Path,
    ckpt_path: Path,
    ckpt_sha: str,
    manifest_path: Path,
    shards_dir: Path,
) -> Path:
    shard_out = shards_dir / f"shard_{shard_idx}"
    shard_out.mkdir(parents=True, exist_ok=True)
    rec_path = shard_out / "shard_record.json"
    if rec_path.exists():
        try:
            old = json.loads(rec_path.read_text())
            if (
                old.get("checkpoint_sha256") == ckpt_sha
                and old.get("shard_idx") == shard_idx
                and old.get("num_shards") == num_shards
                and all((shard_out / inst / info["part"]).exists() for inst, info in old.get("instruments", {}).items())
            ):
                log(f"[t1sim {args.label} shard {shard_idx}] already complete locally, reusing")
                return shard_out
        except Exception:
            pass

    if args.stagger_sec > 0 and shard_idx > 0:
        time.sleep(args.stagger_sec * (shard_idx % max(1, args.max_parallel)))

    session = f"t1-{args.label}-s{shard_idx}-{int(time.time()) % 10000}"
    cfg = sess_cfg(session)
    started = False
    try:
        gpu_got = colab_ops.allocate_session(
            session, args.gpu, high_mem=args.high_mem, fallback_gpu=args.fallback_gpu, retries=2, config=cfg
        )
        started = True
        log(f"[t1sim {args.label} shard {shard_idx}/{num_shards}] allocated {gpu_got} on session {session}")

        colab_ops.upload_chunked(session, code_tar, "/content/code.tar.gz", chunk_mb=25, config=cfg)
        colab_ops.ensure_remote_env(session, cfg)
        colab_ops.upload_chunked(session, ckpt_path, "/content/ckpt.pt", chunk_mb=25, config=cfg)
        colab_ops.upload_chunked(session, manifest_path, "/content/manifest.parquet", chunk_mb=25, config=cfg)

        cmd = [
            "python3", "-I", "/content/work/pipeline/results/timstof_downstream/scripts/simulate_downstream.py",
            "track1-store",
            "--manifest", "/content/manifest.parquet",
            "--ckpt", "/content/ckpt.pt",
            "--out", "/content/out",
            "--shard-idx", str(shard_idx),
            "--num-shards", str(num_shards),
            "--device", "cuda",
            "--batch", str(args.batch),
            "--workers", str(args.workers),
            "--gpu-procs", str(args.gpu_procs),
        ]
        colab_ops.run_remote_bg(
            session,
            f"t1sim_{args.label}_s{shard_idx}",
            cmd,
            pre_python="import os; os.makedirs('/content/out', exist_ok=True)",
            poll_sec=30,
            max_seconds=7200.0,
            max_idle_seconds=600.0,
            config=cfg,
        )

        colab_ops.download_chunked(session, "/content/out/shard_record.json", rec_path, chunk_mb=25, config=cfg)
        rec = json.loads(rec_path.read_text())
        for inst, info in rec["instruments"].items():
            part = info["part"]
            colab_ops.download_chunked(
                session, f"/content/out/{inst}/{part}", shard_out / inst / part, chunk_mb=25, config=cfg
            )
        log(f"[t1sim {args.label} shard {shard_idx}/{num_shards}] downloaded all instruments cleanly")
        return shard_out
    finally:
        if started:
            colab_ops.run_colab("stop", "-s", session, timeout=120.0, check=False, config=cfg)


def cmd_sim_track1(args: argparse.Namespace) -> None:
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out) / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.ckpt).resolve()
    ckpt_sha = sha256_file(ckpt_path)
    manifest_path = Path(args.manifest).resolve()
    code_tar = build_sim_code_tarball(COLAB_DIR / "code_sim.tar.gz")

    log(f"Track 1 simulation ({args.label}): {args.num_shards} shards (max_parallel={args.max_parallel}), gpu={args.gpu} (fallback={args.fallback_gpu})")
    colab_ops.check_status(sess_cfg("status"))

    shard_outs: dict[int, Path] = {}
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=args.max_parallel) as ex:
        futs = {
            ex.submit(_run_track1_shard, i, args.num_shards, args, code_tar, ckpt_path, ckpt_sha, manifest_path, shards_dir): i
            for i in range(args.num_shards)
        }
        for fut in as_completed(futs):
            si = futs[fut]
            try:
                shard_outs[si] = fut.result()
            except Exception as e:
                log(f"[t1sim {args.label} shard {si}] FAILED: {e}")
                errors.append(f"shard {si}: {e}")
    if errors:
        raise RuntimeError(f"Track 1 ({args.label}) failed on {len(errors)} shard(s): {'; '.join(errors)}")

    ordered = [str(shard_outs[i]) for i in range(args.num_shards)]
    cmd = [
        sys.executable, "-I", str(ROOT / "pipeline/results/timstof_downstream/scripts/simulate_downstream.py"),
        "merge-track1", "--shards", *ordered, "--out", str(out_dir),
    ]
    log(f"Merging {args.num_shards} Track 1 shards into {out_dir}...")
    subprocess.run(cmd, check=True)

    if not args.keep_shards:
        shutil.rmtree(shards_dir, ignore_errors=True)
        log(f"Cleaned up Track 1 shard dir {shards_dir} after verified merge.")
    colab_ops.check_status(sess_cfg("status"))


# ------------------------------------------------------------------------------------------------ Track 2 ranker train


def _ensure_slim_library(dst: Path) -> Path:
    """Write a slim copy of combined.parquet keeping ONLY the 8 columns ranker/train.py reads (~half upload size,
    bit-identical values)."""
    if dst.exists():
        return dst
    import pyarrow.parquet as pq

    cols = [
        "molecule_key", "normalized_smiles", "adduct", "instrument_class",
        "collision_energy_ev", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
    ]
    src = MAIN / "build" / "clean" / "combined.parquet"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".parquet.tmp")
    log(f"Building slim library parquet (8 ranker columns) from {src}...")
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
    log(f"Slim library written: {dst} ({dst.stat().st_size / 1e6:.1f} MB vs {src.stat().st_size / 1e6:.1f} MB)")
    return dst


def cmd_train_ranker(args: argparse.Namespace) -> None:
    COLAB_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    sim_path = Path(args.simulated).resolve()
    sim_mol_path = sim_path.with_name(sim_path.stem + "_molecules.parquet")
    if not sim_path.is_file() or not sim_mol_path.is_file():
        raise FileNotFoundError(f"missing simulated training table or molecules file: {sim_path} / {sim_mol_path}")

    code_tar = build_ranker_code_tarball(COLAB_DIR / "ranker_code.tar.gz")
    lib_path = MAIN / "build" / "clean" / "combined.parquet"
    pool_a = MAIN / "build" / "ranker" / "pool_A.parquet"
    lib_keys = MAIN / "build" / "ranker" / "library_keys.parquet"
    fp_pool_a = MAIN / "build" / "ranker" / "fingerprints" / "pool_A.parquet"
    fp_dir_local = DOWNSTREAM_BUILD / "track2" / "fingerprints"
    fp_lib = fp_dir_local / "library.parquet"
    fp_sim = fp_dir_local / "simulated.parquet"

    session = f"trk2-{args.run_name[:12]}-{int(time.time()) % 10000}"
    cfg = sess_cfg(session)
    started = False
    downloaded = False

    def _pull_outputs() -> None:
        nonlocal downloaded
        for remote, local in (
            (f"/content/vol/checkpoints/{args.run_name}/best.pt", out_dir / "best.pt"),
            (f"/content/vol/checkpoints/{args.run_name}/last.pt", out_dir / "last.pt"),
            (f"/content/vol/results/{args.run_name}.json", out_dir / f"{args.run_name}.json"),
            (f"/content/vol/checkpoints/{args.run_name}/train.log", out_dir / "train.log"),
        ):
            try:
                colab_ops.download_chunked(session, remote, local, chunk_mb=25, config=cfg)
                log(f"[{args.run_name}] downloaded {local.name} ({local.stat().st_size / 1e6:.2f} MB)")
            except Exception as e:
                log(f"[{args.run_name}] warning downloading {remote}: {e}")
        if (out_dir / "best.pt").is_file() and (out_dir / f"{args.run_name}.json").is_file():
            downloaded = True

    try:
        colab_ops.check_status(cfg)
        gpu_got = colab_ops.allocate_session(
            session, args.gpu, high_mem=args.high_mem, fallback_gpu=args.fallback_gpu, retries=2, config=cfg
        )
        started = True
        log(f"[{args.run_name}] allocated {gpu_got} on session {session}")

        # 1. Code + deps + DreaMS checkpoint (uploaded from local verified cache to avoid Zenodo GCP 403s)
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

        dreams_local = DOWNSTREAM_BUILD / "track2" / "ssl_model.ckpt"
        if not dreams_local.is_file():
            raise FileNotFoundError(f"missing local verified DreaMS checkpoint: {dreams_local}")

        # 2. Upload static ranker data + DreaMS backbone + simulated timsTOF table
        uploads = [
            (pool_a, "/content/vol/pool_A.parquet"),
            (lib_keys, "/content/vol/library_keys.parquet"),
            (fp_pool_a, "/content/vol/fingerprints/pool_A.parquet"),
            (sim_mol_path, f"/content/vol/simulated/{sim_mol_path.name}"),
            (sim_path, f"/content/vol/simulated/{sim_path.name}"),
            (dreams_local, "/content/vol/ssl_model.ckpt"),
            (lib_path, "/content/vol/combined.parquet"),
        ]
        if fp_lib.is_file():
            uploads.append((fp_lib, "/content/vol/fingerprints/library.parquet"))
        if fp_sim.is_file():
            uploads.append((fp_sim, "/content/vol/fingerprints/simulated.parquet"))
        for src_p, rem_p in uploads:
            colab_ops.upload_chunked(session, src_p, rem_p, chunk_mb=30, config=cfg)

        # 3. Launch ranker/train.py detached
        cmd = [
            "python3", "-I", "/content/work/ranker/train.py",
            "--preset", "E2",
            "--run-name", args.run_name,
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--device", "cuda",
            "--set",
            f"patience={args.patience}",
            f"seed={args.seed}",
            f"simulated_cap={args.simulated_cap}",
            f"simulated=/content/vol/simulated/{sim_path.name}",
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
        colab_ops.run_remote_bg(
            session,
            f"train_{args.run_name}",
            cmd,
            poll_sec=60,
            max_seconds=28800.0,
            max_idle_seconds=900.0,
            config=cfg,
        )
        _pull_outputs()
        if not downloaded:
            raise RuntimeError(f"Training completed on {session} but best.pt or record JSON missing after download")
        rec = json.loads((out_dir / f"{args.run_name}.json").read_text())
        best_sha = sha256_file(out_dir / "best.pt")
        (out_dir / "best.sha256").write_text(best_sha + "\n")
        log(
            f"[{args.run_name}] DONE! epochs={len(rec.get('epochs', []))}, "
            f"best={rec.get('best')}, best.pt sha256={best_sha[:12]}..."
        )
    finally:
        if started and not downloaded:
            log(f"[{args.run_name}] attempting emergency artifact rescue before stopping {session}...")
            _pull_outputs()
        if started:
            colab_ops.run_colab("stop", "-s", session, timeout=120.0, check=False, config=cfg)
        colab_ops.check_status(cfg)


def _pull_ranker_outputs(session: str, cfg: Path, run_name: str, out_dir: Path) -> bool:
    out_dir.mkdir(parents=True, exist_ok=True)
    for remote, local in (
        (f"/content/vol/checkpoints/{run_name}/best.pt", out_dir / "best.pt"),
        (f"/content/vol/checkpoints/{run_name}/last.pt", out_dir / "last.pt"),
        (f"/content/vol/results/{run_name}.json", out_dir / f"{run_name}.json"),
        (f"/content/vol/checkpoints/{run_name}/train.log", out_dir / "train.log"),
    ):
        try:
            colab_ops.download_chunked(session, remote, local, chunk_mb=25, config=cfg)
            log(f"[{run_name}] downloaded {local.name} ({local.stat().st_size / 1e6:.2f} MB)")
        except Exception as e:
            log(f"[{run_name}] warning downloading {remote}: {e}")
    for fn, sha_fn in (("best.pt", "best.sha256"), ("last.pt", "last.sha256")):
        p = out_dir / fn
        if p.is_file():
            (out_dir / sha_fn).write_text(sha256_file(p) + "\n")
    return (out_dir / "best.pt").is_file() and (out_dir / f"{run_name}.json").is_file()


def _poll_existing_bg(
    session: str,
    cfg: Path,
    job_name: str,
    poll_sec: int = 60,
    max_seconds: float = 14400.0,
    max_idle_seconds: float = 900.0,
) -> None:
    log_path = f"/content/_bg_{job_name}.log"
    rc_path = f"/content/_bg_{job_name}.rc"
    pid_path = f"/content/_bg_{job_name}.pid"
    t0 = time.monotonic()
    t_progress = t0
    offset = -1  # start from tail on first poll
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
    """Attach to a running ranker job on an existing A100 Colab VM, pull its best.pt + last.pt + record, then
    immediately train a second ranker on the exact same VM (zero re-upload) and stop the VM cleanly."""
    session = args.session
    cfg = Path(args.config).resolve()
    first_out = Path(args.first_out)
    next_out = Path(args.next_out)
    sim_name = Path(args.simulated).name
    first_done = False
    next_done = False

    try:
        log(f"[attach-and-chain] attaching to train_{args.first_run} on session {session} (cfg={cfg})...")
        _poll_existing_bg(session, cfg, f"train_{args.first_run}", poll_sec=60, max_seconds=14400.0, max_idle_seconds=900.0)
        log(f"[{args.first_run}] remote training complete! Downloading best.pt, last.pt, JSON, train.log...")
        first_done = _pull_ranker_outputs(session, cfg, args.first_run, first_out)
        if not first_done:
            raise RuntimeError(f"failed to download outputs for {args.first_run}")
        rec1 = json.loads((first_out / f"{args.first_run}.json").read_text())
        log(f"[{args.first_run}] DONE! epochs={len(rec1.get('epochs', []))}, best={rec1.get('best')}, last.pt exists={(first_out / 'last.pt').is_file()}")

        # Free first run's remote checkpoints to keep VM disk clean before launching second run
        clean_py = f"import shutil; shutil.rmtree('/content/vol/checkpoints/{args.first_run}', ignore_errors=True); print('CLEAN_OK', flush=True)\n"
        cf = COLAB_DIR / f"_clean_{session}.py"
        cf.write_text(clean_py)
        try:
            colab_ops.exec_with_retry(session, cf, remote_timeout=60, local_timeout=90.0, retries=3, sentinel="CLEAN_OK", config=cfg)
        finally:
            cf.unlink(missing_ok=True)

        log(f"[{args.next_run}] launching on reused A100 session {session} (simulated_cap={args.next_simulated_cap}, zero upload!)...")
        cmd = [
            "python3", "-I", "/content/work/ranker/train.py",
            "--preset", "E2",
            "--run-name", args.next_run,
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--device", "cuda",
            "--set",
            f"patience={args.patience}",
            f"seed={args.seed}",
            f"simulated_cap={args.next_simulated_cap}",
            f"simulated=/content/vol/simulated/{sim_name}",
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
        colab_ops.run_remote_bg(
            session,
            f"train_{args.next_run}",
            cmd,
            poll_sec=60,
            max_seconds=28800.0,
            max_idle_seconds=900.0,
            config=cfg,
        )
        next_done = _pull_ranker_outputs(session, cfg, args.next_run, next_out)
        if not next_done:
            raise RuntimeError(f"failed to download outputs for {args.next_run}")
        rec2 = json.loads((next_out / f"{args.next_run}.json").read_text())
        log(f"[{args.next_run}] DONE! epochs={len(rec2.get('epochs', []))}, best={rec2.get('best')}, last.pt exists={(next_out / 'last.pt').is_file()}")
    finally:
        if not first_done:
            log(f"[{args.first_run}] attempting emergency rescue before stopping {session}...")
            _pull_ranker_outputs(session, cfg, args.first_run, first_out)
        elif not next_done:
            log(f"[{args.next_run}] attempting emergency rescue before stopping {session}...")
            _pull_ranker_outputs(session, cfg, args.next_run, next_out)
        colab_ops.run_colab("stop", "-s", session, timeout=120.0, check=False, config=cfg)
        colab_ops.check_status(cfg)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p2 = sub.add_parser("sim-track2")
    p2.add_argument("--structures", default=str(DOWNSTREAM_BUILD / "track2" / "structures_neutral.parquet"))
    p2.add_argument("--ckpt", required=True)
    p2.add_argument("--out", default=str(DOWNSTREAM_BUILD / "track2"))
    p2.add_argument("--name", default="simulated_timstof_s2_arm3")
    p2.add_argument("--num-shards", type=int, default=3)
    p2.add_argument("--max-parallel", type=int, default=3)
    p2.add_argument("--gpu", default="L4")
    p2.add_argument("--fallback-gpu", default="A100,T4")
    p2.add_argument("--high-mem", action="store_true")
    p2.add_argument("--batch", type=int, default=64)
    p2.add_argument("--workers", type=int, default=4)
    p2.add_argument("--gpu-procs", type=int, default=2)
    p2.add_argument("--clean-workers", type=int, default=8)
    p2.add_argument("--stagger-sec", type=float, default=8.0)
    p2.add_argument("--only-shard", type=int, default=None)
    p2.add_argument("--keep-shards", action="store_true")

    p1 = sub.add_parser("sim-track1")
    p1.add_argument("--manifest", default=str(DOWNSTREAM_BUILD / "track1" / "manifest.parquet"))
    p1.add_argument("--ckpt", required=True)
    p1.add_argument("--label", required=True)
    p1.add_argument("--out", default=str(DOWNSTREAM_BUILD / "track1" / "stores"))
    p1.add_argument("--num-shards", type=int, default=2)
    p1.add_argument("--max-parallel", type=int, default=2)
    p1.add_argument("--gpu", default="L4")
    p1.add_argument("--fallback-gpu", default="A100,T4")
    p1.add_argument("--high-mem", action="store_true")
    p1.add_argument("--batch", type=int, default=64)
    p1.add_argument("--workers", type=int, default=4)
    p1.add_argument("--gpu-procs", type=int, default=2)
    p1.add_argument("--stagger-sec", type=float, default=8.0)
    p1.add_argument("--keep-shards", action="store_true")

    pt = sub.add_parser("train-ranker")
    pt.add_argument("--run-name", required=True)
    pt.add_argument("--simulated-cap", type=float, required=True)
    pt.add_argument("--simulated", default=str(DOWNSTREAM_BUILD / "track2" / "simulated_timstof_s2_arm3.parquet"))
    pt.add_argument("--out", required=True)
    pt.add_argument("--gpu", default="A100")
    pt.add_argument("--fallback-gpu", default="L4")
    pt.add_argument("--high-mem", action="store_true")
    pt.add_argument("--epochs", type=int, default=30)
    pt.add_argument("--patience", type=int, default=1000)
    pt.add_argument("--batch-size", type=int, default=256)
    pt.add_argument("--seed", type=int, default=0)
    pt.add_argument("--processes", type=int, default=12)

    pa = sub.add_parser("attach-and-chain")
    pa.add_argument("--session", required=True)
    pa.add_argument("--config", required=True)
    pa.add_argument("--first-run", required=True)
    pa.add_argument("--first-out", required=True)
    pa.add_argument("--next-run", required=True)
    pa.add_argument("--next-simulated-cap", type=float, required=True)
    pa.add_argument("--next-out", required=True)
    pa.add_argument("--simulated", default=str(DOWNSTREAM_BUILD / "track2" / "simulated_timstof_s2_arm3.parquet"))
    pa.add_argument("--epochs", type=int, default=30)
    pa.add_argument("--patience", type=int, default=1000)
    pa.add_argument("--batch-size", type=int, default=256)
    pa.add_argument("--seed", type=int, default=0)
    pa.add_argument("--processes", type=int, default=12)

    args = ap.parse_args()
    if args.cmd == "sim-track2":
        cmd_sim_track2(args)
    elif args.cmd == "sim-track1":
        cmd_sim_track1(args)
    elif args.cmd == "train-ranker":
        cmd_train_ranker(args)
    elif args.cmd == "attach-and-chain":
        cmd_attach_and_chain(args)


if __name__ == "__main__":
    main()
