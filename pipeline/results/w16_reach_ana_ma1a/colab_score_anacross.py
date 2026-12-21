"""W16-1A Part A (AnaCross), GPU stage: score packed Reach-pool bundles with the 2 installed F7-AnaCross checkpoints.

Never allocate a GPU without the coordinator's approval and the reviewer's pre-GPU PASS. `--dry-run` costs 0 CU.

Remote (`--remote`, on the Colab VM; also used on the CPU by `score_reach_anacross.py local`):
  - every bundle is identity-checked (`scoring.bundle_identity`: its stored SHA-256 digest must match its arrays);
  - jobs are scored in contiguous shards of `--shard-jobs`: per shard, its units (query spectrum, candidate row) are
    encoded once and its slates scored (`scoring.score_bundle`, bf16/fp16 autocast on CUDA, float32 on the CPU);
  - one file per (bundle, checkpoint, shard) `<digest16>_ck<i>_<shard>.npz` holding z, the job range and the bundle
    digest; an existing shard file with the right digest is skipped (resume);
  - after every shard, a progress tarball of all shard files is rewritten atomically (`/content/ana_progress.tar`),
    synced to this machine during the poll, so an interrupted run resumes with `--resume-tar`;
  - P3 purity check: the first `--blind-jobs` jobs of each bundle are scored again with every query peak removed; the
    blind-twin difference must be exactly 0 (`blind_max_abs` in meta.json).
  - The VM reads only the uploaded bundles (numeric arrays: query and reference peaks, masses, identity hashes,
    Tanimotos, slate layout; no answer label, no evaluation file) and the 2 checkpoints.

Local launcher (default):
  - hard cumulative cap `--max-cu-budget` (default and maximum 3.0 CU) over every segment and resume, read from the
    shared ledger `<out-dir>/colab_cu_ledger.jsonl` (run_colab_job records each session's allocation-to-stop time);
  - one `run_colab_job` call per GPU type, fastest first (H100, A100, L4, T4); each gets the poll timeout its rate
    allows under the remaining CU (cap - ledger - 0.5 CU startup buffer) minus an I/O margin for uploads and
    downloads (240 s + upload bytes / 4 MB/s); a GPU left with < `--min-remote-seconds` (600) of remote time is skipped; run_colab_job
    itself refuses any call whose worst case breaks the per-call or the cumulative cap;
  - up to 4 rounds over the GPU list, 90 s apart, on transient allocation errors only (a job never runs twice);
  - live guard before each attempt (`orth_anacross.colab_launch.live_guard`: balance - 800 CU >= budget, < 6 sessions);
  - uploads by SHA-256-verified `upload_file_chunked`; the remote command checks every SHA-256 again;
  - `python -u` under a remote `timeout` 90 s shorter than the poll timeout; SIGTERM unwinds into `run_colab_job`,
    which downloads and always stops the VM; `launch_colab.sh` adds an outer `timeout` and an EXIT trap `colab stop`.

    .venv/bin/python -I pipeline/results/w16_reach_ana_ma1a/colab_score_anacross.py -s w16-ana --tag main --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

GPUS: tuple[str, ...] = ("H100", "A100", "L4", "T4")
ALLOC_ROUNDS = 4
ROUND_PAUSE_S = 90.0
# uploads go to flat files directly under /content: run_colab_job creates no directory before `upload_files`, and an
# upload into a missing directory fails with a bare connection error (7 Dec 22:17-22:41, five attempts)
REMOTE_DIR = "/content"
REMOTE_OUT = "/content/w16ana_out"
REMOTE_PROGRESS = "/content/ana_progress.tar"
REMOTE_FINAL = "/content/ana_final.tar"
REMOTE_RESUME = "/content/w16ana_resume.tar"
SCRIPT_REL = "pipeline/results/w16_reach_ana_ma1a/colab_score_anacross.py"
SHARD_JOBS = 100_000
BLIND_JOBS = 2_000
SYNC_INTERVAL_S = 600


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def shard_name(digest: str, ck: int, shard: int) -> str:
    return f"{digest[:16]}_ck{ck}_{shard:04d}.npz"


def _write_progress(out: Path, dest: Path) -> None:
    tmp = dest.with_name(dest.name + ".tmp")
    with tarfile.open(tmp, "w") as tf:
        for f in sorted(out.glob("*.npz")):
            tf.add(f, arcname=f.name)
        if (out / "meta.json").is_file():
            tf.add(out / "meta.json", arcname="meta.json")
    os.replace(tmp, dest)


MIN_BATCH_UNITS = 64


def _score_adaptive(SC, model, st, uq, uc, jl, device, batch_units: int, workers: int, *, no_peaks: bool):
    """`SC.score_bundle`; on CUDA out-of-memory, free the cache, halve `batch_units` and score the same shard again
    (7 Dec 22:45: 2048 units per batch ran out of the T4's 14.6 GB). Returns (z, the batch size that worked)."""
    import torch

    bu = int(batch_units)
    while True:
        try:
            return SC.score_bundle(model, st, uq, uc, jl, device, no_peaks=no_peaks, batch_units=bu, workers=workers,
                                   log=lambda *_: None), bu
        except torch.OutOfMemoryError:
            if bu <= MIN_BATCH_UNITS:
                raise
            torch.cuda.empty_cache()
            bu = max(MIN_BATCH_UNITS, bu // 2)
            log(f"[remote] CUDA out of memory: batch_units -> {bu}")


def remote_main(bundles: Sequence[Path], ckpts: Sequence[Path], out: Path, *, batch_units: int, workers: int,
                shard_jobs: int = SHARD_JOBS, blind_jobs: int = BLIND_JOBS, threads: int = 0,
                progress: Path | None = None, resume_tar: Path | None = None) -> int:
    import torch

    from pipeline.orth_anacross import scoring as SC

    if threads:
        torch.set_num_threads(int(threads))
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    if resume_tar is not None and resume_tar.is_file():
        with tarfile.open(resume_tar) as tf:
            for m in tf.getmembers():
                if m.isfile() and "/" not in m.name and m.name.endswith(".npz"):
                    tf.extract(m, out)
        log(f"[remote] resumed {len(list(out.glob('*.npz')))} shard files from {resume_tar}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta: dict[str, Any] = {"device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                            "bundles": [], "shard_jobs": int(shard_jobs), "blind_jobs": int(blind_jobs)}
    models = [SC.load_model(c, device) for c in ckpts]
    loaded = []  # every bundle identity-checked and loaded once
    for bpath in bundles:
        ident = SC.bundle_identity(bpath)
        st, uq, uc, ju, _ = SC.load_bundle(bpath)
        bm: dict[str, Any] = {"bundle": str(bpath), "digest": ident["bundle_digest"], "n_jobs": int(len(ju)),
                              "n_units": int(len(uq)), "shards": [], "blind_max_abs": [], "seconds": 0.0}
        meta["bundles"].append(bm)
        loaded.append((bpath, ident["bundle_digest"], st, uq, uc, ju, bm))
    # checkpoint-outer: seed 1 over every bundle first, so a timeout still leaves every molecule scored by >= 1 seed
    for i, model in enumerate(models):
        for bpath, dig, st, uq, uc, ju, bm in loaded:
            tb = time.time()
            n = len(ju)
            n_sh = max(1, -(-n // int(shard_jobs)))
            for s in range(n_sh):
                f = out / shard_name(dig, i, s)
                if f.is_file():
                    with np.load(f, allow_pickle=False) as d:
                        if str(d["bundle_digest"][0]) == dig:
                            continue
                lo, hi = s * int(shard_jobs), min(n, (s + 1) * int(shard_jobs))
                js = ju[lo:hi]
                used = np.unique(js[js >= 0])
                remap = np.full(len(uq), -1, np.int64)
                remap[used] = np.arange(len(used))
                jl = np.where(js >= 0, remap[np.maximum(js, 0)], -1)
                k = int((jl >= 0).sum(1).max()) if len(jl) else 1
                ts = time.time()
                z, batch_units = _score_adaptive(SC, model, st, uq[used], uc[used], jl[:, :k], device, batch_units,
                                                 workers, no_peaks=False)
                tmp = f.with_name(f.name + ".tmp.npz")
                np.savez_compressed(tmp, z=z.astype(np.float32), job_lo=np.array([lo]), job_hi=np.array([hi]),
                                    bundle_digest=np.array([dig]), ckpt_index=np.array([i]))
                os.replace(tmp, f)
                sec = time.time() - ts
                bm["shards"].append({"ckpt": i, "shard": s, "jobs": int(hi - lo), "units": int(len(used)),
                                     "seconds": round(sec, 1)})
                log(f"[remote] {bpath.name} ck{i} shard {s + 1}/{n_sh}: {hi - lo:,} jobs, {len(used):,} units, "
                    f"{sec:.1f} s ({(hi - lo) / max(sec, 1e-9):.0f} jobs/s, elapsed {time.time() - t0:.0f} s)")
                if progress is not None:
                    _write_progress(out, progress)
            nb = min(int(blind_jobs), n)
            if nb:
                js = ju[:nb]
                used = np.unique(js[js >= 0])
                remap = np.full(len(uq), -1, np.int64)
                remap[used] = np.arange(len(used))
                jl = np.where(js >= 0, remap[np.maximum(js, 0)], -1)
                zb, batch_units = _score_adaptive(SC, model, st, uq[used], uc[used], jl, device, batch_units, workers,
                                                  no_peaks=True)
                vb = zb[np.isfinite(zb)]
                bm["blind_max_abs"].append(float(np.max(np.abs(vb))) if len(vb) else 0.0)
            bm["seconds"] = round(bm["seconds"] + time.time() - tb, 1)
            (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
            if progress is not None:
                _write_progress(out, progress)
    meta["seconds"] = round(time.time() - t0, 1)
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    log(f"[remote] DONE in {meta['seconds']} s")
    return 0


# ----------------------------------------------------------------------------- local launcher

HARD_CAP_CU = 3.0           # approved: allocation-to-stop, all segments and resumes together (shared ledger)
# Ledger caps above 3.0 CU approved by the coordinator (the ledger books account-wide balance drift, so it overstates
# this job's spend): #104 = one T4 seed-2 resume at 4.0 (needs --resume-tar); #111 = one clean segment at 5.0, real
# spend <= 2.5 CU (enforced per GPU with --max-real-cu: poll timeout <= max_real_cu / rate - I/O margin).
APPROVED_CAPS = {"104": (4.0, True), "111": (5.0, False)}
IO_FIXED_S = 240            # allocation, code tarball upload + unpack, final tar, download, stop
UPLOAD_BPS = 2_000_000      # conservative chunked-upload rate for the data files
REMOTE_TAIL_S = 90          # the remote `timeout` ends this much before the poll timeout, so the tar is written
MIN_REMOTE_S = 600          # default: a GPU with less remote time under the remaining budget is skipped (a short
                            # partial session would spend most of the cap and leave too little to resume)


def build_remote_cmd(bundles: Sequence[tuple[str, str]], ckpts: Sequence[tuple[str, str]], *, timeout_s: int,
                     batch_units: int, workers: int, shard_jobs: int, resume: bool) -> str:
    """(remote path, sha256) pairs are checked first; then score under `timeout`; always tar the outputs."""
    checks = "; ".join(f"echo {shlex.quote(sha + '  ' + rp)} | sha256sum -c - || exit 91" for rp, sha in [*bundles, *ckpts])
    bl = " ".join(shlex.quote(rp) for rp, _ in bundles)
    cl = " ".join(shlex.quote(rp) for rp, _ in ckpts)
    res = f"--resume-tar {REMOTE_RESUME} " if resume else ""
    return (
        f"( cd /content/code || exit 90; {checks}; "
        "python -c 'import numpy, torch' || exit 93; "
        f"PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True timeout --signal=TERM --kill-after=30 {int(timeout_s)} "
        f"python -u -I {SCRIPT_REL} --remote "
        f"--bundles {bl} --ckpts {cl} --out {REMOTE_OUT} --progress {REMOTE_PROGRESS} {res}"
        f"--batch-units {int(batch_units)} --workers {int(workers)} --shard-jobs {int(shard_jobs)}; rc=$?; "
        f"tar cf {REMOTE_FINAL} -C {REMOTE_OUT} .; exit $rc )"
    )


UPLOAD_TRANSIENT = ("Upload failed", "Connection reset", "Connection aborted", "upload -s")


def is_transient(exc: BaseException) -> bool:
    """Allocation errors (503, no capacity) and transport errors while uploading to a just-allocated VM; the session
    is already stopped by run_colab_job, so the next attempt allocates a fresh one under the same ledger cap."""
    from pipeline.orth_anacross.colab_launch import is_transient_alloc_error

    msg = str(exc)
    return is_transient_alloc_error(exc) or ("Command failed after" in msg and any(t in msg for t in UPLOAD_TRANSIENT))


def gpu_plan(gpu: str, *, prior_cu: float, cap_cu: float, startup_buffer_cu: float, io_margin_s: int,
             max_remote_s: int, min_remote_s: int = MIN_REMOTE_S, max_real_cu: float | None = None) -> dict[str, Any]:
    """Session budget of one GPU type: the CU left under the hard cap (after the ledger's prior spend and the startup
    buffer), as seconds at that GPU's rate; the poll timeout is that minus the I/O margin. `run_colab_job` then checks
    timeout x rate <= remaining and prior + timeout x rate + buffer <= cap itself (fail closed)."""
    from pipeline.colab_client import APPROX_CU_PER_HR

    rate = float(APPROX_CU_PER_HR[gpu])
    remaining = round(cap_cu - prior_cu - startup_buffer_cu, 4)
    session_s = int(max(0.0, remaining) / rate * 3600.0)
    timeout_s = min(int(max_remote_s), session_s - int(io_margin_s))
    if max_real_cu is not None:  # this segment's own allocation-to-stop time at this GPU's rate
        timeout_s = min(timeout_s, int(float(max_real_cu) / rate * 3600.0) - int(io_margin_s))
    ok = remaining > 0.0 and timeout_s >= int(min_remote_s)
    return {"gpu": gpu, "cu_per_hr": rate, "prior_cu": prior_cu, "remaining_cu": remaining, "session_s": session_s,
            "io_margin_s": int(io_margin_s), "poll_timeout_s": int(timeout_s), "remote_timeout_s": int(timeout_s) - REMOTE_TAIL_S,
            "worst_case_cu": round(max(timeout_s, 0) * rate / 3600.0, 4), "usable": bool(ok),
            "skip_reason": None if ok else f"remote time {timeout_s} s < {int(min_remote_s)} s under the remaining {remaining} CU"}


def launch(args: argparse.Namespace, *, job_fn: Callable[..., dict[str, Any]] | None = None,
           sleep_fn: Callable[[float], None] = time.sleep, run_cmd=None) -> dict[str, Any]:
    from pipeline.colab_client import sha256_file
    from pipeline.colab_job import DEFAULT_STARTUP_BUFFER_CU, read_cumulative_cu, run_colab_job
    from pipeline.orth_anacross.colab_launch import live_guard
    from pipeline.paths import INPUTS, OUT

    job_fn = job_fn or run_colab_job
    order = tuple(getattr(args, "gpus", None) or GPUS)
    if any(g not in GPUS for g in order):
        raise ValueError(f"--gpus {order} not in {GPUS}")
    cap = float(args.max_cu_budget)
    appr = APPROVED_CAPS.get(str(getattr(args, "resume_cap_approved", None)))
    limit = appr[0] if (appr and (args.resume_tar is not None or not appr[1])) else HARD_CAP_CU
    if cap > limit:
        raise ValueError(f"--max-cu-budget {cap} exceeds the approved cap {limit} CU (above 3.0 only with an approval "
                         f"in {sorted(APPROVED_CAPS)}; #104 also needs --resume-tar)")
    if cap > HARD_CAP_CU and getattr(args, "max_real_cu", None) is None:
        raise ValueError("a ledger cap above 3.0 CU needs --max-real-cu (the real-spend bound of the approval)")
    pack_dir = OUT / "w16_reach_ana_ma1a" / "ana_packs"
    bundles = []
    for tag in args.tag:
        bundles += sorted((pack_dir / tag).glob("*_bundle.npz"))
    if not bundles:
        raise FileNotFoundError(f"no bundles under {pack_dir} for tags {args.tag}")
    ckpts = [INPUTS / "orth_anacross" / "anacross_seed1.pt", INPUTS / "orth_anacross" / "anacross_seed2.pt"]
    ups: list[tuple[Path, str]] = []
    b_pairs, c_pairs = [], []
    for b in bundles:
        rp = f"{REMOTE_DIR}/w16ana__{b.parent.name}__{b.name}"
        ups.append((b, rp))
        b_pairs.append((rp, sha256_file(b)))
    for i, c in enumerate(ckpts):
        rp = f"{REMOTE_DIR}/w16ana_ckpt_{i}.pt"
        ups.append((c, rp))
        c_pairs.append((rp, sha256_file(c)))
    resume = args.resume_tar is not None
    if resume:
        ups.append((Path(args.resume_tar), REMOTE_RESUME))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger = out_dir / "colab_cu_ledger.jsonl"  # the ledger run_colab_job writes; shared by every segment and resume
    upload_bytes = int(sum(Path(p).stat().st_size for p, _ in ups))
    io_margin = IO_FIXED_S + int(upload_bytes / UPLOAD_BPS)
    buf = float(DEFAULT_STARTUP_BUFFER_CU)

    def plans() -> list[dict[str, Any]]:
        prior = read_cumulative_cu(ledger)
        return [gpu_plan(g, prior_cu=prior, cap_cu=cap, startup_buffer_cu=buf, io_margin_s=io_margin,
                         max_remote_s=args.max_remote_seconds, min_remote_s=args.min_remote_seconds,
                         max_real_cu=getattr(args, "max_real_cu", None)) for g in order]

    def common(p: Mapping[str, Any]) -> dict[str, Any]:
        remote_cmd = build_remote_cmd(b_pairs, c_pairs, timeout_s=p["remote_timeout_s"], batch_units=args.batch_units,
                                      workers=args.workers, shard_jobs=args.shard_jobs, resume=resume)
        return dict(
            session=args.session, remote_cmd=remote_cmd, out_dir=out_dir, gpu=p["gpu"], fallback_gpu=None,
            timeout_seconds=int(p["poll_timeout_s"]), stall_timeout_seconds=900, max_cu_budget=float(p["remaining_cu"]),
            hard_cumulative_cu_cap=cap, startup_buffer_cu=buf, max_active_sessions=6,
            extra_include_files=(SCRIPT_REL,), extra_include_dirs=("pipeline/orth_anacross",), upload_files=ups,
            download_artifacts=[(REMOTE_FINAL, out_dir / "ana_final.tar"), (REMOTE_PROGRESS, out_dir / "ana_progress.tar")],
            sync_checkpoints_during_poll=True, checkpoint_sync_paths=[(REMOTE_PROGRESS, out_dir / "sync" / "ana_progress.tar")],
            checkpoint_sync_interval_seconds=SYNC_INTERVAL_S, job_prefix="/content/job/w16ana", root=ROOT,
        )

    plan0 = {"bundles": [(str(b), sha) for b, (_, sha) in zip(bundles, b_pairs)], "ckpts": c_pairs, "gpus": list(order),
             "alloc_rounds": ALLOC_ROUNDS, "round_pause_s": ROUND_PAUSE_S, "upload_bytes": upload_bytes,
             "hard_cap_cu": cap, "startup_buffer_cu": buf, "ledger": str(ledger), "per_gpu": plans()}
    usable = [p for p in plan0["per_gpu"] if p["usable"]]
    if not usable:
        raise RuntimeError(f"no GPU fits the remaining budget: {plan0['per_gpu']}")
    if args.dry_run:  # every usable GPU's call goes through run_colab_job's own guards (0 CU)
        plan0["dry_runs"] = {p["gpu"]: {k: v for k, v in job_fn(**common(p), dry_run=True).items()
                                        if k in ("status", "timeout_seconds", "max_cu_budget", "budget_check", "cumulative_cu_check")}
                             for p in usable}
        return {"status": "dry_run", "launcher_plan": plan0}
    meta_dir = out_dir / "colab_meta"
    # upload part size and parallelism are options (this process only; pipeline/colab_client.py is unchanged)
    import pipeline.colab_client as CC

    orig_up = CC.ColabSession.upload_file_chunked
    n_up = int(getattr(args, "upload_workers", 2) or 2)
    up_mb = int(getattr(args, "upload_chunk_mb", 24) or 24)

    def _upload_serial(self, local_path, remote_path, **kw):
        kw["workers"] = n_up
        kw["chunk_mb"] = up_mb
        kw["retries"] = max(int(kw.get("retries", 3)), 5)
        return orig_up(self, local_path, remote_path, **kw)

    CC.ColabSession.upload_file_chunked = _upload_serial
    try:
        return _attempts(args, order, plans, common, plan0, job_fn, sleep_fn, run_cmd, meta_dir)
    finally:
        CC.ColabSession.upload_file_chunked = orig_up


def _attempts(args, order, plans, common, plan0, job_fn, sleep_fn, run_cmd, meta_dir) -> dict[str, Any]:
    from pipeline.orth_anacross.colab_launch import live_guard

    last: BaseException | None = None
    for rnd in range(1, ALLOC_ROUNDS + 1):
        for gname in order:  # re-read the ledger before EVERY attempt (a failed allocation also books CU)
            p = next(x for x in plans() if x["gpu"] == gname)
            if not p["usable"]:
                log(f"round {rnd}: skip {p['gpu']}: {p['skip_reason']}")
                continue
            g = live_guard(args.session, meta_dir, float(p["remaining_cu"]), run_cmd=run_cmd)
            log(f"round {rnd}: try {p['gpu']} (poll timeout {p['poll_timeout_s']} s, remaining {p['remaining_cu']} CU, "
                f"balance {g['balance_cu']}, active {g['active_assignments']})")
            try:
                res = job_fn(**common(p), dry_run=False)
                res["launcher_plan"] = {**plan0, "chosen": p}
                res["alloc_round"] = rnd
                return res
            except RuntimeError as exc:
                if not is_transient(exc):
                    raise
                last = exc
                log(f"no {p['gpu']} in round {rnd}: {exc}")
        if rnd < ALLOC_ROUNDS:
            sleep_fn(ROUND_PAUSE_S)
    raise RuntimeError(f"no GPU after {ALLOC_ROUNDS} rounds: {last}")


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--remote" in argv:
        ap = argparse.ArgumentParser()
        ap.add_argument("--remote", action="store_true")
        ap.add_argument("--bundles", type=Path, nargs="+", required=True)
        ap.add_argument("--ckpts", type=Path, nargs="+", required=True)
        ap.add_argument("--out", type=Path, required=True)
        ap.add_argument("--progress", type=Path, default=None)
        ap.add_argument("--resume-tar", type=Path, default=None)
        ap.add_argument("--batch-units", type=int, default=2048)
        ap.add_argument("--workers", type=int, default=4)
        ap.add_argument("--shard-jobs", type=int, default=SHARD_JOBS)
        ap.add_argument("--blind-jobs", type=int, default=BLIND_JOBS)
        a = ap.parse_args(argv)
        return remote_main(a.bundles, a.ckpts, a.out, batch_units=a.batch_units, workers=a.workers,
                           shard_jobs=a.shard_jobs, blind_jobs=a.blind_jobs, progress=a.progress, resume_tar=a.resume_tar)
    from pipeline.paths import OUT

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-s", "--session", default="w16-ana")
    ap.add_argument("--tag", nargs="+", default=["main"], help="pack tags, scored in this order")
    ap.add_argument("--out-dir", type=Path, default=OUT / "w16_reach_ana_ma1a" / "colab_run")
    ap.add_argument("--max-cu-budget", type=float, default=HARD_CAP_CU, help=f"cumulative hard cap (<= {HARD_CAP_CU})")
    ap.add_argument("--max-remote-seconds", type=int, default=7200, help="upper bound on any one GPU session's poll timeout")
    ap.add_argument("--upload-workers", type=int, default=2, help="parallel parts per chunked upload")
    ap.add_argument("--upload-chunk-mb", type=int, default=24, help="part size of chunked uploads")
    ap.add_argument("--gpus", nargs="+", default=list(GPUS), help="GPU types in the order to try")
    ap.add_argument("--min-remote-seconds", type=int, default=MIN_REMOTE_S, help="skip a GPU with less remote time")
    ap.add_argument("--batch-units", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--shard-jobs", type=int, default=SHARD_JOBS)
    ap.add_argument("--resume-tar", type=Path, default=None)
    ap.add_argument("--resume-cap-approved", default=None, help=f"board post approving a cap above 3.0 {sorted(APPROVED_CAPS)}")
    ap.add_argument("--max-real-cu", type=float, default=None, help="this segment's real-spend bound (timeout x rate)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    res = launch(args)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.out_dir) / ("launch_dry_run.json" if args.dry_run else "launch_result.json")).write_text(
        json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps({"status": res.get("status"), "alloc_round": res.get("alloc_round"),
                      "per_gpu": [(p["gpu"], p["poll_timeout_s"], p["usable"]) for p in res["launcher_plan"]["per_gpu"]]},
                     default=str))
    return 0 if res.get("status") in ("ok", "dry_run") else 1


if __name__ == "__main__":
    sys.exit(main())
