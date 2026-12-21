"""Dynamic Persistent-Worker Multi-GPU Google Colab Orchestrator for `exp-sim-factory`.

Architecture:
  - Allocates `--max-parallel` persistent Colab GPU VMs ONCE (`e2a-w0..e2a-w{N-1}`, `--gpu L4 --fallback-gpu T4`),
    each with its own isolated `--config build/sim_factory/colab/sessions_<session>.json`.
  - Uploads code bundle + both champion checkpoints (`s3_arm3`, `s2_neg`) + cleaned `structures_factory.parquet`
    ONCE per VM, eliminating repeated VM startup/pip/upload overhead across all 48 micro-shards.
  - Feeds a shared queue of `num_shards * 3` fine-grained micro-shards (`pos_mh`, `neg_mh`, `neg_formate`),
    so faster L4 workers (~480 sims/s) naturally execute ~3x as many shards as T4 workers (~150 sims/s).
  - Anti-straggler tail guard: if a T4 worker sees `remaining_queue <= active_fast_workers`, it exits early
    and releases its VM so L4s finish the tail cleanly without a 15-min T4 straggler.
  - Immediately merges, integrity-checks, and deletes each dataset's shard directory the moment its last shard
    downloads, keeping peak disk usage well under 4.5 GB and final `build/` under 3.0 GB.
  - Strictly enforces `colab stop -s <session>` inside `finally:` for every allocated VM and records exact CU spent.
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import json
import queue
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import colab_ops  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import simulate_factory as SF  # noqa: E402
from pipeline.paths import INPUTS, lock  # noqa: E402


def _default_input(shared_rel: tuple[str, ...], sibling_worktree: str, sibling_rel: tuple[str, ...]) -> Path:
    shared = INPUTS.joinpath(*shared_rel)
    if shared.exists():
        return shared
    sibling = ROOT.parent.joinpath(sibling_worktree, "build", *sibling_rel)
    if sibling.exists():
        return sibling
    return shared


FACTORY_BUILD = ROOT / "build" / "sim_factory"
DEFAULT_STRUCTURES_SRC = _default_input(
    ("timstof_downstream", "track2", "structures_neutral.parquet"),
    "mass-spec-exp-timstof-downstream",
    ("timstof_downstream", "track2", "structures_neutral.parquet"),
)
DEFAULT_POS_CKPT = _default_input(
    ("glacier_stage3", "s3_arm3", "best.pt"),
    "mass-spec-exp-glacier-stage3",
    ("glacier_stage3", "s3_arm3", "best.pt"),
)
DEFAULT_NEG_CKPT = _default_input(
    ("glacier_neg", "stage2", "s2_neg", "best.pt"),
    "mass-spec-exp-glacier-neg",
    ("glacier_neg", "stage2", "s2_neg", "best.pt"),
)
EXPECTED_POS_SHA = "ea88dc25c1d5c08dc8a814e16e979a7efea9cdc13cb46e58171b48c48aef3481"
EXPECTED_NEG_SHA = "5f999cb4b020cb103d52f49b8f500f6e4af9543c386bf2dd26588091ca02daad"

CODE_INCLUDE = (
    "clean",
    "pipeline/__init__.py",
    "pipeline/paths.py",
    "pipeline/glacier",
    "pipeline/isomer_rank/__init__.py",
    "pipeline/isomer_rank/simulated.py",
    "pipeline/results/sim_factory/scripts/simulate_factory.py",
)


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    name: str
    adduct: str
    remote_ckpt: str
    local_ckpt: Path
    ckpt_sha: str
    require_h: bool


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def sess_cfg(session: str, colab_dir: Path) -> Path:
    colab_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in session)
    return colab_dir / f"sessions_{safe}.json"


def build_code_tarball(out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        for rel in CODE_INCLUDE:
            src = ROOT / rel
            if not src.exists():
                raise FileNotFoundError(f"missing code path for factory bundle: {src}")
            if src.is_file():
                tf.add(src, arcname=rel)
            else:
                for p in sorted(src.rglob("*")):
                    if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo", ".tmp"):
                        continue
                    tf.add(p, arcname=str(p.relative_to(ROOT)))
    tmp.replace(out_path)
    return out_path


def query_colab_usage(config: Path) -> dict:
    """Read `colab usage` and `colab sessions`, returning parsed balance & active sessions."""
    res_u = colab_ops.run_colab("usage", timeout=60.0, check=False, config=config)
    res_s = colab_ops.run_colab("sessions", timeout=60.0, check=False, config=config)
    bal = None
    rate = None
    active = None
    m = re.search(r"Current balance:\s*([0-9.]+)", res_u.stdout)
    if m:
        bal = float(m.group(1))
    m = re.search(r"Usage rate:\s*([0-9.]+)", res_u.stdout)
    if m:
        rate = float(m.group(1))
    m = re.search(r"Active assignments:\s*(\d+)", res_u.stdout)
    if m:
        active = int(m.group(1))
    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "balance_cu": bal,
        "rate_cu_per_hr": rate,
        "active_assignments": active,
        "sessions_stdout": res_s.stdout.strip(),
    }


def allocate_gpu_smart(
    session: str,
    primary_gpu: str,
    fallback_gpu: str,
    config: Path,
) -> str:
    """Allocate primary GPU with immediate fallback on hard concurrency refusal (`Allocation refused` / `precondition`)."""
    extra = [g.strip() for g in (fallback_gpu or "").split(",") if g.strip()]
    gpu_order = [primary_gpu] + [g for g in extra if g != primary_gpu]
    last_err: Exception | None = None
    for g in gpu_order:
        for attempt in range(1, 3):
            try:
                res = colab_ops.run_colab("new", "-s", session, "--gpu", g, timeout=300.0, check=False, config=config)
                if res.returncode == 0:
                    return g
                combined = (res.stdout or "") + "\n" + (res.stderr or "")
                last_err = RuntimeError(f"colab new --gpu {g} exited {res.returncode}: {combined.strip()[-300:]}")
                if "Allocation refused" in combined or "precondition" in combined.lower():
                    log(f"  [{session}] {g} pool full (Allocation refused) -> falling back immediately")
                    break
                log(f"  [{session}] allocation attempt {attempt}/2 for {g} failed: {combined.strip()[-160:]}")
                if attempt < 2:
                    time.sleep(15 * attempt)
            except (RuntimeError, subprocess.TimeoutExpired) as e:
                last_err = e
                log(f"  [{session}] allocation attempt {attempt}/2 for {g} exception: {e}")
                if attempt < 2:
                    time.sleep(15 * attempt)
    raise RuntimeError(f"failed to allocate Colab session {session} on {gpu_order}: {last_err}")


def shard_is_valid_local(shard_dir: Path, shard_idx: int, num_shards: int, ds: DatasetSpec) -> bool:
    rec_p = shard_dir / "shard_record.json"
    sp = shard_dir / f"simulated_shard_{shard_idx}.parquet"
    mp_p = shard_dir / f"molecules_shard_{shard_idx}.parquet"
    if not (rec_p.is_file() and sp.is_file() and mp_p.is_file()):
        return False
    try:
        rec = json.loads(rec_p.read_text())
        if (
            rec.get("checkpoint_sha256") != ds.ckpt_sha
            or rec.get("adduct") != ds.adduct
            or int(rec.get("shard_idx", -1)) != shard_idx
            or int(rec.get("num_shards", -1)) != num_shards
        ):
            return False
        pf_s = pq.ParquetFile(sp)
        pf_m = pq.ParquetFile(mp_p)
        if pf_s.metadata.num_rows != int(rec["counts"]["spectra_rows"]):
            return False
        if pf_m.metadata.num_rows != int(rec["counts"]["kept"]):
            return False
        if pf_s.metadata.num_rows != 4 * pf_m.metadata.num_rows:
            return False
        rec_files = rec.get("files") or {}
        for fp in (sp, mp_p):
            exp_sha = rec_files.get(fp.name, {}).get("sha256")
            if exp_sha and sha256_file(fp) != exp_sha:
                return False
        return True
    except Exception:
        return False


def dataset_is_merged_local(out_dir: Path, ds: DatasetSpec) -> bool:
    rec_p = out_dir / f"{ds.name}_record.json"
    sp = out_dir / f"{ds.name}.parquet"
    if not (rec_p.is_file() and sp.is_file()):
        return False
    try:
        rec = json.loads(rec_p.read_text())
        if rec.get("checkpoint_sha256") != ds.ckpt_sha or rec.get("adduct") != ds.adduct:
            return False
        pf = pq.ParquetFile(sp)
        return pf.metadata.num_rows == int(rec["counts"]["spectra_rows"]) and pf.metadata.num_rows > 0
    except Exception:
        return False


def _cleanup_remote_dir(session: str, remote_dir: str, cfg: Path, colab_dir: Path) -> None:
    py = f"import shutil; shutil.rmtree({remote_dir!r}, ignore_errors=True); print('RM_OK', flush=True)\n"
    sf = colab_dir / f"_rm_{session}.py"
    sf.write_text(py)
    try:
        colab_ops.exec_with_retry(
            session, sf, remote_timeout=60, local_timeout=90.0, retries=2, sentinel="RM_OK", config=cfg
        )
    finally:
        sf.unlink(missing_ok=True)


def _stop_session_with_retry(session: str, cfg: Path, wid: int, attempts: int = 3) -> None:
    for i in range(1, attempts + 1):
        res = colab_ops.run_colab("stop", "-s", session, timeout=120.0, check=False, config=cfg)
        if res.returncode == 0:
            return
        msg = ((res.stdout or "") + " " + (res.stderr or "")).strip()
        if "not found" in msg.lower() or "no active" in msg.lower():
            return
        log(f"[worker {wid}] WARNING: colab stop -s {session} attempt {i}/{attempts} exited {res.returncode}: {msg[-200:]}")
        if i < attempts:
            time.sleep(5 * i)


def run_factory(args: argparse.Namespace) -> None:
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    colab_dir = out_dir / "colab"
    colab_dir.mkdir(parents=True, exist_ok=True)
    colab_ops.C.COLAB_DIR = colab_dir

    with lock(out_dir):
        _run_factory_locked(args, out_dir, colab_dir)


def _run_factory_locked(args: argparse.Namespace, out_dir: Path, colab_dir: Path) -> None:

    # 1. Verify input checkpoints and SHA-256s BEFORE touching Colab
    pos_ckpt = Path(args.pos_ckpt).resolve()
    neg_ckpt = Path(args.neg_ckpt).resolve()
    pos_sha = sha256_file(pos_ckpt)
    neg_sha = sha256_file(neg_ckpt)
    if args.verify_expected_sha:
        if pos_sha != EXPECTED_POS_SHA:
            raise ValueError(f"s3_arm3 SHA-256 mismatch: {pos_sha} != {EXPECTED_POS_SHA}")
        if neg_sha != EXPECTED_NEG_SHA:
            raise ValueError(f"s2_neg SHA-256 mismatch: {neg_sha} != {EXPECTED_NEG_SHA}")
    log(f"Verified s3_arm3 ({pos_ckpt.stat().st_size / 1e6:.1f} MB, sha256={pos_sha[:12]}...)")
    log(f"Verified s2_neg  ({neg_ckpt.stat().st_size / 1e6:.1f} MB, sha256={neg_sha[:12]}...)")

    # 2. Prepare leak-free, CUDA-safe structures_factory.parquet locally (resumable)
    struct_clean = out_dir / "structures_factory.parquet"
    prep_rec_path = out_dir / "prepare_record.json"
    if struct_clean.is_file() and prep_rec_path.is_file() and not args.reprepare:
        prep_rec = json.loads(prep_rec_path.read_text())
        log(f"Reusing prepared {struct_clean.name}: {prep_rec['counts']['kept_total']:,} structures (zero_leakage={prep_rec.get('zero_leakage_verified')})")
    else:
        prep_rec = SF.prepare_factory_structures(
            Path(args.structures_src).resolve(), struct_clean, processes=args.prepare_workers, acquire_lock=False
        )

    datasets = [
        DatasetSpec(
            key="pos_mh",
            name="simulated_s3_arm3_pos_mh",
            adduct="[M+H]+",
            remote_ckpt="/content/ckpt_pos.pt",
            local_ckpt=pos_ckpt,
            ckpt_sha=pos_sha,
            require_h=False,
        ),
        DatasetSpec(
            key="neg_mh",
            name="simulated_s2_neg_mh",
            adduct="[M-H]-",
            remote_ckpt="/content/ckpt_neg.pt",
            local_ckpt=neg_ckpt,
            ckpt_sha=neg_sha,
            require_h=True,
        ),
        DatasetSpec(
            key="neg_formate",
            name="simulated_s2_neg_formate",
            adduct="[M+CH2O2-H]-",
            remote_ckpt="/content/ckpt_neg.pt",
            local_ckpt=neg_ckpt,
            ckpt_sha=neg_sha,
            require_h=True,
        ),
    ]
    ds_by_key = {d.key: d for d in datasets}
    code_tar = build_code_tarball(colab_dir / "code_factory.tar.gz")
    log(f"Built code bundle: {code_tar} ({code_tar.stat().st_size / 1e3:.1f} KB)")

    # 3. Build work queue of unfinished micro-shards (in sequential dataset order for minimal peak disk!)
    work_q: queue.Queue[tuple[str, int, int]] = queue.Queue()
    completed_by_ds: dict[str, set[int]] = {}
    already_merged: set[str] = set()
    need_ckpts: set[str] = set()

    for ds in datasets:
        if dataset_is_merged_local(out_dir, ds):
            log(f"[{ds.key}] already merged locally ({ds.name}.parquet), skipping all shards")
            already_merged.add(ds.key)
            completed_by_ds[ds.key] = set(range(args.num_shards))
            continue
        completed_by_ds[ds.key] = set()
        for si in range(args.num_shards):
            sd = out_dir / "shards" / ds.key / f"shard_{si}"
            if shard_is_valid_local(sd, si, args.num_shards, ds):
                completed_by_ds[ds.key].add(si)
            else:
                work_q.put((ds.key, si, 0))
                need_ckpts.add(ds.remote_ckpt)
        log(
            f"[{ds.key}] {len(completed_by_ds[ds.key])}/{args.num_shards} shards already local; "
            f"{args.num_shards - len(completed_by_ds[ds.key])} queued"
        )

    usage_start = query_colab_usage(sess_cfg("status_start", colab_dir))
    log(
        f"Colab start status: balance={usage_start['balance_cu']} CU, "
        f"rate={usage_start['rate_cu_per_hr']}/hr, active={usage_start['active_assignments']}"
    )

    if args.dry_run:
        log(f"[DRY RUN] Total queued shards: {work_q.qsize()} across {len(datasets) - len(already_merged)} datasets. Exiting without allocating GPUs.")
        return

    # 4. Shared state for immediate per-dataset merging + anti-straggler tracking
    state_lock = threading.Lock()
    merge_executor = ThreadPoolExecutor(max_workers=1)
    merge_futures: dict[str, Future] = {}
    worker_gpu_types: dict[int, str] = {}
    fatal_errors: list[str] = []
    worker_stats: list[dict] = []

    def _trigger_merge_if_ready(ds_key: str) -> None:
        ds = ds_by_key[ds_key]
        if ds_key in already_merged or ds_key in merge_futures:
            return
        if len(completed_by_ds[ds_key]) == args.num_shards:
            shard_dirs = [out_dir / "shards" / ds_key / f"shard_{i}" for i in range(args.num_shards)]
            log(f"[{ds_key}] All {args.num_shards} shards verified locally! Triggering immediate merge + shard cleanup...")
            merge_futures[ds_key] = merge_executor.submit(
                SF.merge_dataset,
                shard_dirs,
                out_dir,
                ds.name,
                ds.ckpt_sha,
                not args.keep_shards,
                False,
            )

    # Trigger merge immediately for any dataset that already had all shards downloaded locally
    with state_lock:
        for ds in datasets:
            _trigger_merge_if_ready(ds.key)

    def _active_fast_workers() -> int:
        return sum(1 for g in worker_gpu_types.values() if g in ("L4", "A100", "V100"))

    def worker_loop(wid: int) -> None:
        if args.stagger_sec > 0 and wid > 0:
            time.sleep(args.stagger_sec * wid)

        vm_reboots = 0
        shards_done = 0
        t_w0 = time.time()

        try:
            while True:
                # Check if any work remains before allocating a VM
                with state_lock:
                    if fatal_errors or work_q.empty():
                        break

                session = f"e2a-w{wid}-r{vm_reboots}-{int(time.time()) % 10000}"
                cfg = sess_cfg(session, colab_dir)
                alloc_attempted = False
                gpu_got = ""
                try:
                    alloc_attempted = True
                    gpu_got = allocate_gpu_smart(session, args.gpu, args.fallback_gpu, cfg)
                    with state_lock:
                        worker_gpu_types[wid] = gpu_got
                    log(f"[worker {wid}] allocated {gpu_got} on persistent session {session}")

                    # One-time setup & uploads for this persistent VM
                    colab_ops.upload_chunked(session, code_tar, "/content/code.tar.gz", chunk_mb=25, config=cfg)
                    colab_ops.ensure_remote_env(session, cfg)
                    colab_ops.upload_chunked(session, struct_clean, "/content/structures.parquet", chunk_mb=25, config=cfg)
                    if "/content/ckpt_pos.pt" in need_ckpts:
                        colab_ops.upload_chunked(session, pos_ckpt, "/content/ckpt_pos.pt", chunk_mb=25, config=cfg)
                    if "/content/ckpt_neg.pt" in need_ckpts:
                        colab_ops.upload_chunked(session, neg_ckpt, "/content/ckpt_neg.pt", chunk_mb=25, config=cfg)
                    log(f"[worker {wid} ({gpu_got})] VM ready! Pulling micro-shards from dynamic queue...")

                    while True:
                        with state_lock:
                            if fatal_errors:
                                return
                            qsize = work_q.qsize()
                            fast_n = _active_fast_workers()
                            if gpu_got == "T4" and qsize <= fast_n and fast_n > 0:
                                log(
                                    f"[worker {wid} (T4)] only {qsize} shard(s) left with {fast_n} active fast GPU(s) -> "
                                    f"releasing T4 early to avoid tail straggler!"
                                )
                                return
                        try:
                            ds_key, shard_idx, attempt = work_q.get_nowait()
                        except queue.Empty:
                            return

                        ds = ds_by_key[ds_key]
                        shard_out = out_dir / "shards" / ds_key / f"shard_{shard_idx}"
                        shard_out.mkdir(parents=True, exist_ok=True)
                        if shard_is_valid_local(shard_out, shard_idx, args.num_shards, ds):
                            with state_lock:
                                completed_by_ds[ds_key].add(shard_idx)
                                _trigger_merge_if_ready(ds_key)
                            continue

                        t_sh0 = time.time()
                        remote_out = f"/content/out_{ds_key}_s{shard_idx}"
                        job_name = f"e2a_{ds_key}_s{shard_idx}"
                        cmd = [
                            "python3", "-I", "/content/work/pipeline/results/sim_factory/scripts/simulate_factory.py",
                            "shard",
                            "--structures", "/content/structures.parquet",
                            "--ckpt", ds.remote_ckpt,
                            "--adduct", ds.adduct,
                            "--out", remote_out,
                            "--shard-idx", str(shard_idx),
                            "--num-shards", str(args.num_shards),
                            "--device", "cuda",
                            "--batch", str(args.batch),
                            "--workers", str(args.workers),
                            "--gpu-procs", str(args.gpu_procs),
                            "--clean-workers", str(args.clean_workers),
                            "--require-h" if ds.require_h else "--no-require-h",
                        ]
                        try:
                            log(f"[worker {wid} ({gpu_got})] starting {ds_key} shard {shard_idx}/{args.num_shards} (attempt {attempt + 1}, queue~{work_q.qsize()})")
                            colab_ops.run_remote_bg(
                                session,
                                job_name,
                                cmd,
                                pre_python=f"import os; os.makedirs({remote_out!r}, exist_ok=True)",
                                poll_sec=25,
                                max_seconds=3600.0,
                                max_idle_seconds=480.0,
                                config=cfg,
                            )
                            rec_p = shard_out / "shard_record.json"
                            sp_p = shard_out / f"simulated_shard_{shard_idx}.parquet"
                            mp_p = shard_out / f"molecules_shard_{shard_idx}.parquet"
                            colab_ops.download_chunked(session, f"{remote_out}/shard_record.json", rec_p, chunk_mb=25, config=cfg)
                            colab_ops.download_chunked(session, f"{remote_out}/simulated_shard_{shard_idx}.parquet", sp_p, chunk_mb=25, config=cfg)
                            colab_ops.download_chunked(session, f"{remote_out}/molecules_shard_{shard_idx}.parquet", mp_p, chunk_mb=25, config=cfg)

                            if not shard_is_valid_local(shard_out, shard_idx, args.num_shards, ds):
                                raise RuntimeError(f"downloaded shard failed local parquet validation: {ds_key} s{shard_idx}")

                            try:
                                _cleanup_remote_dir(session, remote_out, cfg, colab_dir)
                            except Exception as clean_err:
                                log(f"[worker {wid} ({gpu_got})] non-fatal remote cleanup warning for {remote_out}: {clean_err}")
                            shards_done += 1
                            el_sh = time.time() - t_sh0
                            log(
                                f"[worker {wid} ({gpu_got})] DONE {ds_key} s{shard_idx} "
                                f"({sp_p.stat().st_size / 1e6:.1f} MB) in {el_sh:.1f}s [worker total={shards_done}]"
                            )
                            with state_lock:
                                completed_by_ds[ds_key].add(shard_idx)
                                _trigger_merge_if_ready(ds_key)
                        except Exception as e:
                            log(f"[worker {wid} ({gpu_got})] FAILED {ds_key} s{shard_idx} (attempt {attempt + 1}): {e}")
                            if attempt + 1 < args.max_shard_retries:
                                work_q.put((ds_key, shard_idx, attempt + 1))
                            else:
                                with state_lock:
                                    fatal_errors.append(f"{ds_key} shard {shard_idx} failed after {attempt + 1} attempts: {e}")
                            # Break out to reboot broken VM cleanly
                            raise
                except Exception as e:
                    vm_reboots += 1
                    log(f"[worker {wid}] VM session {session} ended with error (reboot {vm_reboots}/{args.max_vm_reboots}): {e}")
                    if vm_reboots > args.max_vm_reboots:
                        with state_lock:
                            if not work_q.empty():
                                log(f"[worker {wid}] reached max_vm_reboots, letting surviving workers finish remaining {work_q.qsize()} shards")
                        return
                    time.sleep(10)
                finally:
                    with state_lock:
                        worker_gpu_types.pop(wid, None)
                    if alloc_attempted:
                        log(f"[worker {wid}] stopping Colab session {session}...")
                        _stop_session_with_retry(session, cfg, wid)
        finally:
            with state_lock:
                worker_stats.append(
                    {"worker_id": wid, "shards_done": shards_done, "vm_reboots": vm_reboots, "wall_seconds": round(time.time() - t_w0, 1)}
                )

    t_pool0 = time.time()
    n_workers = min(int(args.max_parallel), max(1, work_q.qsize())) if not work_q.empty() else 0
    if n_workers > 0:
        log(f"Launching {n_workers} persistent Colab GPU worker(s) ({args.gpu} -> fallback {args.fallback_gpu}) for {work_q.qsize()} micro-shards...")
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(worker_loop, wid) for wid in range(n_workers)]
            for fut in futs:
                fut.result()
    pool_wall = round(time.time() - t_pool0, 1)

    # Wait for all triggered merges to complete
    merge_errors = []
    for ds_key, mfut in merge_futures.items():
        try:
            mfut.result()
        except Exception as e:
            merge_errors.append(f"merge {ds_key}: {e}")
    merge_executor.shutdown(wait=True)

    usage_end = query_colab_usage(sess_cfg("status_end", colab_dir))
    cu_spent = None
    if usage_start["balance_cu"] is not None and usage_end["balance_cu"] is not None:
        cu_spent = round(usage_start["balance_cu"] - usage_end["balance_cu"], 2)
    log(
        f"Colab end status: balance={usage_end['balance_cu']} CU (spent={cu_spent} CU), "
        f"active={usage_end['active_assignments']}, pool_wall={pool_wall}s"
    )

    if fatal_errors or merge_errors or not work_q.empty():
        raise RuntimeError(
            f"Factory incomplete: fatal={fatal_errors}, merge_errors={merge_errors}, remaining_q={work_q.qsize()}"
        )

    # Verify all 3 datasets are merged
    for ds in datasets:
        if not dataset_is_merged_local(out_dir, ds):
            raise RuntimeError(f"Expected merged dataset missing: {out_dir / ds.name}.parquet")

    # Clean up temporary structures_factory.parquet & code tarball? Keep compact prepare_record.json, remove heavy temp structures_factory.parquet if requested
    cu_info = {
        "start": usage_start,
        "end": usage_end,
        "cu_spent_approx": cu_spent,
        "pool_wall_seconds": pool_wall,
        "worker_stats": worker_stats,
    }
    manifest = SF.finalize_factory(
        out_dir,
        {d.key: d.name for d in datasets},
        cu_info=cu_info,
        cleanup_per_dataset_molecules=not args.keep_shards,
        acquire_lock=False,
    )
    if not args.keep_shards:
        shards_root = out_dir / "shards"
        if shards_root.exists():
            shutil.rmtree(shards_root, ignore_errors=True)
        if struct_clean.exists():
            struct_clean.unlink()
        if code_tar.exists():
            code_tar.unlink()
        log("Cleaned up temporary shard root, structures_factory.parquet, and code tarball.")
    log(
        f"EXP-SIM-FACTORY COMPLETE! {manifest['totals']['unique_molecules']:,} molecules, "
        f"{manifest['totals']['total_spectra_rows']:,} spectra, "
        f"{manifest['totals']['total_parquet_gb']:.3f} GiB, CU spent ~ {cu_spent}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--structures-src", default=str(DEFAULT_STRUCTURES_SRC))
    ap.add_argument("--pos-ckpt", default=str(DEFAULT_POS_CKPT))
    ap.add_argument("--neg-ckpt", default=str(DEFAULT_NEG_CKPT))
    ap.add_argument("--out", default=str(FACTORY_BUILD))
    ap.add_argument("--num-shards", type=int, default=16)
    ap.add_argument("--max-parallel", type=int, default=4)
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--fallback-gpu", default="T4")
    ap.add_argument("--batch", type=int, default=72)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gpu-procs", type=int, default=2)
    ap.add_argument("--clean-workers", type=int, default=8)
    ap.add_argument("--prepare-workers", type=int, default=12)
    ap.add_argument("--stagger-sec", type=float, default=8.0)
    ap.add_argument("--max-shard-retries", type=int, default=3)
    ap.add_argument("--max-vm-reboots", type=int, default=2)
    ap.add_argument("--reprepare", action="store_true")
    ap.add_argument("--keep-shards", action="store_true")
    ap.add_argument("--no-verify-expected-sha", dest="verify_expected_sha", action="store_false", default=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    run_factory(args)


if __name__ == "__main__":
    main()
