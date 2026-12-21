"""Colab launcher for FLARE-Cross-Stoich (`exp-w5-flare-cross-stoich`) on `pipeline/colab_client.py`.

Only the swarm coordinator runs `--mode train`, after the reviewer's pre-run PASS. `--mode plan` never calls
`colab`: it checks the inputs, the leakage audit and the budget, and prints the exact remote commands.

Safety and budget (the worst case is bounded in this code, not by a wrapper):
  * One explicit session name (`-s`, default `fcs-w5`) with its own `--config` file (`colab_client.session_config_path`
    unless `--config` is given), the colab_client guards (balance > 1,000 CU, at most two active sessions in the
    swarm) and `colab stop -s <name>` in `ColabSession.__exit__`, whatever happens.
  * GPU: L4 only (2.33 CU/h, colab_client's conservative rate). No fallback: an A100 would cost about five times as
    much per hour and a T4 has 12.7 GB of host RAM and two vCPUs, too little for the DataLoader.
  * The overall deadline. `--max-cu-budget` (default 14, never above the hard cap of 15) is turned into wall-clock
    time at the L4 rate, counted from before the session is entered. The launcher's hard deadline is that time less
    the release reserve (`colab stop`, 180 s, and the two audits after it, 60 s each). A watchdog thread sends
    SIGINT to this process at the hard deadline, so whatever it is waiting on (an upload, a poll, a download) stops
    and the session is released: the total time, release included, cannot pass the budget. Before each job the
    launcher also checks that the job's own worst case (its timeout, colab_client's 180 s poll grace, one poll call
    that overruns, and its downloads) fits before the hard deadline with the scoring job still to come; a training
    segment is shortened to fit, or not started when less than `MIN_SEGMENT_SECONDS` would be left.
  * SIGTERM is turned into the same clean stop as SIGINT (KeyboardInterrupt: the session is released). During the
    release itself both signals are logged and ignored, so a second signal cannot cut `colab stop` short.
  * Uploads run in daemon threads, part by part (24 MB parts, remote SHA-256 check of each part and of the
    reassembled file). On an interrupt the parts not yet started are dropped and the launcher goes straight to the
    release; it never waits for the queued parts.
  * Every remote command runs under `timeout -k 30 <s>` with s <= 3300 (colab_client's cap), and is polled with the
    same deadline.
  * After the first segment the launcher projects, from the measured step rate, how many steps the budget allows.
    When that is less than 60% of one epoch (`MIN_EPOCH_FRACTION`), it stops: it downloads what exists, does not
    score, releases the VM and reports `stopped_reason`.

Stages (one VM):
  1. Set up (pip install rdkit==2026.3.3, the local version, when the VM has another one, and numba when missing),
     upload the code bundle, the trainer, both frozen checkpoints, the training pack and the dev04 pack.
  2. Up to `--segments` training segments; the trainer stops itself after `--max-segment-seconds` and resumes from
     `train_state.pt`. The first segment starts fresh (no `--resume`; the trainer refuses an output directory that
     already holds a state), every later one passes `--resume` (the trainer refuses it without `train_state.pt` and
     `head_init.pt`). After EACH segment: download (chunked, SHA-256 verified) `status.json`, `train_log.jsonl`,
     `train_state.pt`, `head_init.pt` and, once written, the best EMA checkpoint and its `.record.json`. Stop when
     `status.json` says finished.
  3. Score the dev04 pack with the best EMA checkpoint; download `dev04_fcs_scores.parquet` and its summary. Then,
     if the deadline allows, score it again with the head reading stereo-free molecules (`--head-strip-stereo`).
  4. Release the VM (ColabSession), load the checkpoint locally (strict, backbone SHA-256 checked), print its health
     record, and compare `fcs_anchor` with the dev04 cube's `flare_v2_score_fe` on every row (`anchor_parity.json`).

`--resume-local` uploads a local `train_state.pt` + `head_init.pt` first (both must exist), to continue on a new VM
after a VM loss; every segment then passes `--resume`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shlex
import shutil
import signal
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import colab_client as cc  # noqa: E402
from pipeline.paths import DEV04_CUBE, INPUTS, OUT  # noqa: E402

EXP = "track3_flare_cross_stoich"
DEFAULT_PACK = OUT / EXP / "train_pack"
DEFAULT_DEV04_PACK = OUT / EXP / "dev04_eval_pack"
DEFAULT_FLARE_V2 = INPUTS / "flare" / "flare_v2_ema.pt"
DEFAULT_GLACIER_V2 = INPUTS / "glacier" / "s3_arm3_v2.pt"
DEFAULT_OUT = OUT / EXP / "colab_run"
CUBE_FLARE_CHANNEL = DEV04_CUBE / "channels" / "flare_v1_v2.parquet"
TRAIN_SCRIPT = ROOT / "pipeline" / "results" / EXP / "train_flare_cross_stoich.py"
REMOTE_ROOT = "/content/fcs"
HARD_CAP_CU = 15.0
DEFAULT_MAX_CU = 14.0
GPU = "L4"
RDKIT_PIN = "2026.3.3"  # the local version (rdkit.__version__ "2026.03.3"): the featurization must match
# time allowances (seconds) behind the deadline arithmetic
TRAINER_STOP_MARGIN_SECONDS = 300  # the trainer stops this long before `timeout` (closing work 240 s + writes 60 s)
RELEASE_RESERVE_SECONDS = 300  # ColabSession._cleanup: colab stop (timeout 180) + usage (60) + sessions (60)
KILL_GRACE_SECONDS = 30  # `timeout -k 30`
POLL_GRACE_SECONDS = 180  # colab_client.poll_remote_job's deadline_grace_seconds
POLL_OVERRUN_SECONDS = 300  # one poll call (exec_python: up to 3 tries of 90 s + back-off) may end past the deadline
SEGMENT_TRANSFER_SECONDS = 420  # existence checks + downloads after a segment (state, log, best checkpoint, record)
SCORE_TRANSFER_SECONDS = 300
MIN_SEGMENT_SECONDS = 900
MIN_EPOCH_FRACTION = 0.6
SETUP_ESTIMATE_SECONDS = 1500  # allocation, installs, ~1.9 GB of uploads (an estimate for `expected_cu` only)
ANCHOR_PARITY_TOL = 1e-4
UPLOAD_PART_BYTES = 24 * 1024 * 1024
UPLOAD_WORKERS = 4
PACK_FILES = ("molecules.parquet", "spectra_meta.parquet", "peaks_mz.npy", "peaks_int.npy", "structures.parquet",
              "isomer_pools.parquet", "val_panel.parquet", "leakage_audit.json")
DEV04_FILES = ("shortlist.parquet", "spectra.parquet", "manifest.json")
SEGMENT_DOWNLOADS = ("status.json", "train_log.jsonl", "train_state.pt", "head_init.pt")
BEST_DOWNLOADS = ("flare_cross_stoich_best_ema.pt", "flare_cross_stoich_best_ema.record.json")
FINAL_DOWNLOADS = ("flare_cross_stoich_last_ema.pt", "flare_cross_stoich_last_ema.record.json")
SCORE_DOWNLOADS = ("dev04_fcs_scores.parquet", "dev04_fcs_summary.json")
NOSTEREO_DOWNLOADS = ("dev04_fcs_scores_head_nostereo.parquet", "dev04_fcs_summary_head_nostereo.json")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _tar(src_dir: Path, names: tuple[str, ...], dst: Path) -> Path:
    """An uncompressed tar of the named files (the float arrays do not compress)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dst, "w") as tf:
        for n in names:
            tf.add(src_dir / n, arcname=n)
    return dst


def train_args(args: argparse.Namespace) -> list[str]:
    return [
        "--batch-size", str(args.batch_size), "--k-cands", str(args.k_cands), "--epochs", str(args.epochs),
        "--lr", str(args.lr), "--warmup-steps", str(args.warmup_steps), "--ema-decay", str(args.ema_decay),
        "--aux-weight", str(args.aux_weight), "--workers", str(args.workers), "--val-every", str(args.val_every),
        "--real-repeats", str(args.real_repeats), "--real-cho-repeats", str(args.real_cho_repeats),
        "--p-unknown-adduct", str(args.p_unknown), "--p-unknown-instrument", str(args.p_unknown),
        "--p-unknown-energy", str(args.p_unknown), "--seed", str(args.seed), "--max-steps", str(args.max_steps),
        "--max-bf16-anchor-gap", str(args.max_bf16_anchor_gap), "--max-bf16-anchor-mean-gap", str(args.max_bf16_anchor_mean_gap),
    ]


def build_remote_train_cmd(args: argparse.Namespace, *, resume: bool, timeout_seconds: int | None = None) -> str:
    """The trainer's own clock (`--max-segment-seconds`, counted from process start) stops it at least 300 s before
    `timeout` would, leaving time for the closing validation, the checkpoints and `train_state.pt`. `resume` is False
    for the first segment of a fresh run and True for every later one."""
    t = cc.validate_timeout_seconds(int(timeout_seconds if timeout_seconds is not None else args.segment_timeout_seconds))
    seg_s = min(int(args.max_segment_seconds), t - TRAINER_STOP_MARGIN_SECONDS)
    if seg_s <= 0:
        raise ValueError(f"segment timeout {t} s leaves no training time")
    py = [
        "python3", "-u", f"{REMOTE_ROOT}/train_flare_cross_stoich.py",
        "--pack", f"{REMOTE_ROOT}/train_pack", "--out", f"{REMOTE_ROOT}/out",
        "--flare-v2-ckpt", f"{REMOTE_ROOT}/flare_v2_ema.pt", "--glacier-v2-ckpt", f"{REMOTE_ROOT}/s3_arm3_v2.pt",
        "--device", "cuda", *(["--resume"] if resume else []), "--max-segment-seconds", str(seg_s), *train_args(args),
    ]
    return (f"cd {REMOTE_ROOT} && PYTHONPATH={REMOTE_ROOT}/code FCS_CODE_ROOT={REMOTE_ROOT}/code "
            f"timeout -k {KILL_GRACE_SECONDS} {t} " + " ".join(shlex.quote(x) for x in py))


def build_remote_score_cmd(args: argparse.Namespace, *, head_strip_stereo: bool = False) -> str:
    t = cc.validate_timeout_seconds(int(args.score_timeout_seconds))
    py = [
        "python3", "-u", f"{REMOTE_ROOT}/train_flare_cross_stoich.py",
        "--score-dev04", f"{REMOTE_ROOT}/dev04_eval_pack", "--ckpt", f"{REMOTE_ROOT}/out/{BEST_DOWNLOADS[0]}",
        "--out", f"{REMOTE_ROOT}/out", "--flare-v2-ckpt", f"{REMOTE_ROOT}/flare_v2_ema.pt",
        "--glacier-v2-ckpt", f"{REMOTE_ROOT}/s3_arm3_v2.pt", "--device", "cuda", "--workers", str(args.workers),
        *(["--head-strip-stereo"] if head_strip_stereo else []),
    ]
    return (f"cd {REMOTE_ROOT} && PYTHONPATH={REMOTE_ROOT}/code FCS_CODE_ROOT={REMOTE_ROOT}/code "
            f"timeout -k {KILL_GRACE_SECONDS} {t} " + " ".join(shlex.quote(x) for x in py))


def job_wall_seconds(timeout_seconds: int, transfer_seconds: int) -> int:
    """The longest a polled remote job can hold the launcher: its timeout, the poll's grace past it, one poll call
    that overruns the poll's own deadline, and the downloads after it (on success or on failure)."""
    return int(timeout_seconds) + POLL_GRACE_SECONDS + POLL_OVERRUN_SECONDS + int(transfer_seconds)


def project_segments(status: dict[str, Any], max_segment_seconds: int, segments_left: int) -> dict[str, Any]:
    """From a finished segment's status: the step rate, and whether the segments left can finish the planned steps."""
    steps = int(status.get("step", 0))
    secs = float(status.get("train_seconds") or status.get("elapsed_s") or 0.0)
    total = int(status.get("total_steps", 0))
    rate = steps / secs if secs > 0 else 0.0
    needed = (total - steps) / (rate * max(max_segment_seconds - 240, 1)) if rate > 0 else float("inf")
    return {"steps": steps, "total_steps": total, "steps_per_s": round(rate, 3), "segments_needed": round(needed, 2),
            "segments_left": int(segments_left), "enough": bool(needed <= segments_left)}


def project_epoch_fraction(status: dict[str, Any], segment_wall_seconds: float, seconds_left_for_training: float) -> dict[str, Any]:
    """After a segment: the steps the time left can still give, at the step rate measured over the segment's whole
    wall time (its loading, validation and downloads included), as a fraction of min(one epoch, the planned steps)."""
    steps = int(status.get("step", 0))
    target = int(min(int(status.get("steps_per_epoch") or status.get("total_steps") or 0), int(status.get("total_steps") or 0)))
    rate_wall = steps / float(segment_wall_seconds) if segment_wall_seconds > 0 else 0.0
    projected = steps + rate_wall * max(0.0, float(seconds_left_for_training))
    frac = projected / target if target > 0 else 0.0
    return {"steps": steps, "target_steps": target, "steps_per_wall_s": round(rate_wall, 4),
            "seconds_left_for_training": round(float(seconds_left_for_training), 1),
            "projected_steps": int(projected), "projected_fraction": round(frac, 4),
            "min_fraction": MIN_EPOCH_FRACTION, "enough": bool(frac >= MIN_EPOCH_FRACTION)}


def budget(args: argparse.Namespace) -> dict[str, Any]:
    """The deadline arithmetic. The hard bound is `budget_seconds` (from `--max-cu-budget` at the L4 rate): the
    watchdog stops the work at `budget_seconds - RELEASE_RESERVE_SECONDS`, and the release fits in the reserve. The
    job-by-job worst case (every job running to its timeout, its poll grace and an overrun) is reported to show how
    many segments the deadline lets start; the launcher shortens or skips jobs that do not fit."""
    cap = float(args.max_cu_budget)
    if cap > HARD_CAP_CU:
        raise RuntimeError(f"--max-cu-budget {cap} exceeds the hard cap of {HARD_CAP_CU} CU for this experiment")
    if cap <= 0:
        raise RuntimeError("--max-cu-budget must be positive")
    rate = cc.APPROX_CU_PER_HR[GPU]
    seg_t = cc.validate_timeout_seconds(int(args.segment_timeout_seconds))
    score_t = cc.validate_timeout_seconds(int(args.score_timeout_seconds))
    budget_s = cap / rate * 3600.0
    work_s = budget_s - RELEASE_RESERVE_SECONDS
    seg_wall = job_wall_seconds(seg_t, SEGMENT_TRANSFER_SECONDS)
    score_wall = job_wall_seconds(score_t, SCORE_TRANSFER_SECONDS)
    # the setup's worst case is not bounded job by job (uploads retry); the watchdog bounds it with everything else
    full_segments = max(0, int((work_s - SETUP_ESTIMATE_SECONDS - score_wall) // seg_wall))
    exp_train_s = float(args.expected_train_hours) * 3600.0
    expected_s = exp_train_s + float(args.expected_score_minutes) * 60.0 + SETUP_ESTIMATE_SECONDS + RELEASE_RESERVE_SECONDS
    out = {
        "gpu": GPU, "fallback_gpus": [], "approx_cu_per_hr": rate, "max_cu_budget": cap, "hard_cap_cu": HARD_CAP_CU,
        "budget_seconds": round(budget_s, 1),
        "hard_deadline_seconds_after_start": round(work_s, 1),
        "release_reserve_seconds": RELEASE_RESERVE_SECONDS,
        "worst_case_seconds": round(budget_s, 1),
        "worst_case_cu": round(budget_s / 3600.0 * rate, 3),
        "worst_case_rule": ("a watchdog interrupts the work at the hard deadline wherever it is; the release (colab stop "
                            "<= 180 s, usage and sessions audits <= 60 s each) fits in the reserve"),
        "segments_requested": int(args.segments),
        "segment_timeout_s": seg_t, "segment_job_worst_s": seg_wall,
        "score_timeout_s": score_t, "score_job_worst_s": score_wall,
        "full_segments_that_fit_after_setup_estimate": full_segments,
        "allowances_s": {"kill_grace": KILL_GRACE_SECONDS, "poll_grace": POLL_GRACE_SECONDS,
                         "poll_overrun": POLL_OVERRUN_SECONDS, "segment_transfer": SEGMENT_TRANSFER_SECONDS,
                         "score_transfer": SCORE_TRANSFER_SECONDS, "setup_estimate": SETUP_ESTIMATE_SECONDS},
        "expected_cu": round(expected_s / 3600.0 * rate, 2),
        "expected_train_hours": float(args.expected_train_hours),
        "min_epoch_fraction_after_segment_1": MIN_EPOCH_FRACTION,
        "per_command_check": cc.compute_cu_budget_check(GPU, None, seg_t, cap),
        "within_budget": True,
    }
    if work_s < SETUP_ESTIMATE_SECONDS + score_wall + MIN_SEGMENT_SECONDS:
        raise RuntimeError(f"--max-cu-budget {cap} CU leaves no time for one segment and the scoring")
    return out


class Deadline:
    """The hard deadline, counted from construction, and a one-shot watchdog that sends SIGINT to this process when
    it passes (armed with `arm`, disarmed with `disarm`; after `disarm` returns it can no longer fire)."""

    def __init__(self, work_seconds: float, *, clock=time.monotonic, kill=None):
        self.clock = clock
        self.t0 = clock()
        self.at = self.t0 + float(work_seconds)
        self._kill = kill or (lambda: os.kill(os.getpid(), signal.SIGINT))
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None
        self._disarmed = False
        self.fired = False

    def left(self) -> float:
        return self.at - self.clock()

    def _fire(self) -> None:
        with self._lock:
            if self._disarmed:
                return
            self.fired = True
        log("DEADLINE: the hard deadline passed; interrupting the work to release the VM")
        self._kill()

    def arm(self) -> "Deadline":
        self._timer = threading.Timer(max(0.0, self.left()), self._fire)
        self._timer.daemon = True
        self._timer.start()
        return self

    def disarm(self) -> None:
        with self._lock:
            self._disarmed = True
        if self._timer is not None:
            self._timer.cancel()


class SignalGuard:
    """SIGTERM -> KeyboardInterrupt (the same clean stop as SIGINT) while the work runs; `shield()` makes both
    signals log-and-ignore for the release; `restore()` puts the original handlers back. Main thread only."""

    def __init__(self) -> None:
        self.saved: dict[int, Any] = {}

    def __enter__(self) -> "SignalGuard":
        if threading.current_thread() is not threading.main_thread():
            return self
        for sig in (signal.SIGINT, signal.SIGTERM):
            self.saved[sig] = signal.getsignal(sig)
        signal.signal(signal.SIGTERM, self._interrupt)
        return self

    @staticmethod
    def _interrupt(signum, frame) -> None:
        raise KeyboardInterrupt(f"signal {signum}")

    @staticmethod
    def _ignore(signum, frame) -> None:
        log(f"signal {signum} received during the release of the VM: ignored until the release ends")

    def shield(self) -> None:
        if self.saved:
            for sig in self.saved:
                signal.signal(sig, self._ignore)

    def __exit__(self, *exc: Any) -> None:
        for sig, h in self.saved.items():
            signal.signal(sig, h)


def upload_bounded(sess: Any, local: Path, remote: str, *, part_bytes: int = UPLOAD_PART_BYTES,
                   workers: int = UPLOAD_WORKERS) -> str:
    """Upload one file: whole when it fits in one part, else in parts by daemon threads (each part through the
    session's own `upload_file_chunked`, a SHA-256-checked single upload, with a copy of the session's config per
    worker), then reassembled on the VM with a SHA-256 check. An interrupt in the main thread drops the parts not yet
    started and returns at once: the release never waits for queued parts."""
    local = Path(local)
    size = local.stat().st_size
    if size <= part_bytes:
        return sess.upload_file_chunked(local, remote)
    tmp = Path(tempfile.mkdtemp(prefix="fcs_up_"))
    stop = threading.Event()
    try:
        parts, full_sha = cc.split_file_chunks(local, tmp, chunk_bytes=int(part_bytes))
        remote_parts = [f"{remote}.part{i:04d}" for i in range(len(parts))]
        queue = list(range(len(parts)))
        q_lock = threading.Lock()
        errors: list[BaseException] = []
        done = [False] * len(parts)
        n_workers = max(1, min(int(workers), len(parts)))
        log(f"upload {local.name}: {size / 2**20:.1f} MB in {len(parts)} parts, {n_workers} workers")

        def worker(w: int) -> None:
            ws = copy.copy(sess)
            cfg = Path(getattr(sess, "config_path", ""))
            if cfg.is_file():
                ws.config_path = tmp / f"cfg_w{w}.json"
                shutil.copy2(cfg, ws.config_path)
            while not stop.is_set():
                with q_lock:
                    if not queue:
                        return
                    i = queue.pop(0)
                try:
                    ws.upload_file_chunked(parts[i], remote_parts[i])
                    done[i] = True
                except BaseException as e:  # noqa: BLE001 - reported to the main thread
                    errors.append(e)
                    stop.set()
                    return

        threads = [threading.Thread(target=worker, args=(w,), daemon=True) for w in range(n_workers)]
        for t in threads:
            t.start()
        while any(t.is_alive() for t in threads):
            time.sleep(0.2)
        if errors:
            raise errors[0]
        if not all(done):
            raise RuntimeError(f"upload of {local.name} stopped with {done.count(False)} parts missing")
        reasm = (
            "import hashlib, os\n"
            f"parts = {remote_parts!r}\n"
            f"dst = {remote!r}\n"
            f"exp = {full_sha!r}\n"
            "tmp = dst + '.joining'\n"
            "h = hashlib.sha256()\n"
            "with open(tmp, 'wb') as fout:\n"
            "    for p in parts:\n"
            "        with open(p, 'rb') as fin:\n"
            "            for blk in iter(lambda: fin.read(1 << 20), b''):\n"
            "                h.update(blk)\n"
            "                fout.write(blk)\n"
            "got = h.hexdigest()\n"
            "if got != exp:\n"
            "    os.remove(tmp)\n"
            "    raise RuntimeError(f'Remote SHA mismatch for {dst}: {got} != {exp}')\n"
            "os.replace(tmp, dst)\n"
            "for p in parts:\n"
            "    if os.path.exists(p): os.remove(p)\n"
            "print('UPLOAD_REASM_OK', got[:12])\n"
        )
        sess.exec_python(reasm, remote_timeout=300, local_timeout=360)
        return full_sha
    except BaseException:
        stop.set()  # queued parts are dropped; parts in flight end with their own subprocess timeouts, off this path
        raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def anchor_parity(scores_path: Path, cube_channel: Path = CUBE_FLARE_CHANNEL, tol: float = ANCHOR_PARITY_TOL) -> dict[str, Any]:
    """`fcs_anchor` of the GPU scoring against the dev04 cube's `flare_v2_score_fe`, row by row (read-only)."""
    import numpy as np
    import pandas as pd

    keys = ["dataset", "molecule_id", "key", "orig_row"]
    sc = pd.read_parquet(scores_path, columns=[*keys, "fcs_anchor", "fcs_simulable"])
    ref = pd.read_parquet(cube_channel, columns=[*keys, "flare_v2_score_fe"])
    m = sc.merge(ref, on=keys, how="left", validate="one_to_one", indicator=True)
    a = m["fcs_anchor"].to_numpy(dtype=np.float64)
    b = m["flare_v2_score_fe"].to_numpy(dtype=np.float64)
    both = np.isfinite(a) & np.isfinite(b)
    gap = np.abs(a[both] - b[both])
    out = {
        "rows": int(len(m)),
        "rows_not_in_cube": int((m["_merge"] != "both").sum()),
        "rows_compared": int(both.sum()),
        "rows_only_fcs_finite": int((np.isfinite(a) & ~np.isfinite(b)).sum()),
        "rows_only_cube_finite": int((~np.isfinite(a) & np.isfinite(b)).sum()),
        "max_abs_gap": float(gap.max()) if len(gap) else None,
        "mean_abs_gap": float(gap.mean()) if len(gap) else None,
        "rows_over_tol": int((gap > tol).sum()),
        "tol": float(tol),
        "cube_channel": str(cube_channel),
    }
    out["passed"] = bool(len(gap) and out["max_abs_gap"] <= tol and out["rows_not_in_cube"] == 0
                         and out["rows_only_cube_finite"] == 0 and out["rows_only_fcs_finite"] == 0)
    return out


def run_plan(args: argparse.Namespace) -> dict[str, Any]:
    """0-CU dry run: never calls `colab`."""
    for p in [*(args.pack / n for n in PACK_FILES), *(args.dev04_pack / n for n in DEV04_FILES),
              args.flare_v2_ckpt, args.glacier_v2_ckpt, TRAIN_SCRIPT]:
        if not Path(p).is_file():
            raise FileNotFoundError(f"missing input for the Colab run: {p}")
    audit = json.loads((args.pack / "leakage_audit.json").read_text())
    hits = audit.get("leakage_hits", {})
    if any(int(v) != 0 for v in hits.values()) or int(audit.get("casmi_files_read", -1)) != 0:
        raise RuntimeError(f"refusing: leakage hits {hits} or CASMI files read in {args.pack / 'leakage_audit.json'}")
    manifest = json.loads((args.dev04_pack / "manifest.json").read_text())
    if any("casmi" in str(d).lower() for d in manifest.get("datasets", [])):
        raise RuntimeError("refusing: the dev04 pack names a CASMI dataset")
    if args.resume_local:
        missing = [n for n in ("train_state.pt", "head_init.pt") if not (Path(args.out) / n).is_file()]
        if missing:
            raise FileNotFoundError(f"--resume-local needs {missing} in {args.out}")
    b = budget(args)
    mb = lambda p: round(Path(p).stat().st_size / 2**20, 1)  # noqa: E731
    cfg = Path(args.config) if args.config is not None else Path(args.out) / "colab" / f"sessions_{args.session}.json"
    plan = {
        "mode": "plan",
        "session": args.session,
        "config_path": str(cfg),
        "budget": b,
        "uploads_mb": {
            "train_pack": round(sum(mb(args.pack / n) for n in PACK_FILES), 1),
            "dev04_pack": round(sum(mb(args.dev04_pack / n) for n in DEV04_FILES), 1),
            "flare_v2_ema.pt": mb(args.flare_v2_ckpt),
            "s3_arm3_v2.pt": mb(args.glacier_v2_ckpt),
        },
        "frozen_checkpoints": {
            "flare_v2": {"path": str(args.flare_v2_ckpt), "sha256": cc.sha256_file(args.flare_v2_ckpt)},
            "glacier_v2": {"path": str(args.glacier_v2_ckpt), "sha256": cc.sha256_file(args.glacier_v2_ckpt)},
        },
        "pack_counts": audit.get("counts", {}),
        "leakage_hits": hits,
        "evaluation_scope": audit.get("evaluation_scope"),
        "rdkit_pin": RDKIT_PIN,
        "remote_train_cmd_first_segment": build_remote_train_cmd(args, resume=bool(args.resume_local)),
        "remote_train_cmd_later_segments": build_remote_train_cmd(args, resume=True),
        "remote_score_cmd": build_remote_score_cmd(args),
        "remote_score_cmd_head_nostereo": build_remote_score_cmd(args, head_strip_stereo=True) if not args.skip_nostereo else None,
        "downloads_after_each_segment": list(SEGMENT_DOWNLOADS) + list(BEST_DOWNLOADS),
        "downloads_after_training": list(FINAL_DOWNLOADS),
        "downloads_after_scoring": list(SCORE_DOWNLOADS) + ([] if args.skip_nostereo else list(NOSTEREO_DOWNLOADS)),
        "local_out": str(args.out),
    }
    print(json.dumps(plan, indent=2))
    return plan


def _remote_exists(sess: cc.ColabSession, path: str) -> bool:
    res = sess.exec_python(f"import os\nprint('EXISTS' if os.path.isfile({path!r}) else 'MISSING')\n", remote_timeout=60,
                           local_timeout=90)
    return "EXISTS" in (res.stdout or "")


DOWNLOAD_SINGLE_PART_MB = 256  # every file fetched here is smaller: one `colab download` in the main thread


def _fetch(sess: Any, out_dir: Path, names: tuple[str, ...] | list[str], remote_dir: str = f"{REMOTE_ROOT}/out") -> list[str]:
    """Download (SHA-256 verified by colab_client) each named file that exists on the VM. One part per file, run in
    the main thread, so that an interrupt stops the download at once (no worker threads to wait for)."""
    got = []
    for n in names:
        if _remote_exists(sess, f"{remote_dir}/{n}"):
            sess.download_file_chunked(f"{remote_dir}/{n}", out_dir / n, chunk_mb=DOWNLOAD_SINGLE_PART_MB)
            got.append(n)
    return got


def _setup_code() -> str:
    return (
        "import os, subprocess, sys\n"
        f"for d in ({REMOTE_ROOT!r}, '{REMOTE_ROOT}/code', '{REMOTE_ROOT}/train_pack', '{REMOTE_ROOT}/dev04_eval_pack', '{REMOTE_ROOT}/out'):\n"
        "    os.makedirs(d, exist_ok=True)\n"
        "import importlib.metadata as md\n"
        "def ver(p):\n"
        "    try:\n"
        "        return md.version(p)\n"
        "    except md.PackageNotFoundError:\n"
        "        return None\n"
        "need = []\n"
        f"if ver('rdkit') != {RDKIT_PIN!r}:\n"
        f"    need.append('rdkit=={RDKIT_PIN}')\n"
        "if ver('numba') is None:\n"
        "    need.append('numba')\n"
        "if need:\n"
        "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *need])\n"
        f"assert ver('rdkit') == {RDKIT_PIN!r}, ('rdkit', ver('rdkit'))\n"
        "import torch, pyarrow, rdkit, numba\n"
        "print('ENV_OK', torch.__version__, 'rdkit', rdkit.__version__, 'numba', numba.__version__, torch.cuda.get_device_name(0), os.cpu_count())\n"
    )


def run_train(args: argparse.Namespace, session_cls=None, *, clock=time.monotonic, kill=None) -> dict[str, Any]:
    plan = run_plan(args)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    session_cls = session_cls or cc.ColabSession
    summary: dict[str, Any] = {"plan": plan, "segments": [], "score": None, "score_head_nostereo": None,
                               "stopped_reason": None}
    b = plan["budget"]
    score_wall = b["score_job_worst_s"]
    nostereo_wall = job_wall_seconds(cc.validate_timeout_seconds(int(args.score_timeout_seconds)), SCORE_TRANSFER_SECONDS)
    with tempfile.TemporaryDirectory(prefix="fcs_stage_") as tmp_s, SignalGuard() as guard:
        tmp = Path(tmp_s)
        code_tar = cc.build_code_tarball(tmp / "code.tar.gz", root=ROOT)
        pack_tar = _tar(args.pack, PACK_FILES, tmp / "train_pack.tar")
        dev_tar = _tar(args.dev04_pack, DEV04_FILES, tmp / "dev04_eval_pack.tar")
        dl = Deadline(b["hard_deadline_seconds_after_start"], clock=clock, kill=kill)
        summary["deadline_seconds"] = b["hard_deadline_seconds_after_start"]
        sess = session_cls(args.session, out_dir, gpus=(GPU,), ledger_path=out_dir / "cu_ledger.jsonl",
                           ledger_extra={"experiment": "exp-w5-flare-cross-stoich"})
        if args.config is not None:
            sess.config_path = Path(args.config)
            sess.config_path.parent.mkdir(parents=True, exist_ok=True)
        dl.arm()
        try:
            with sess:
                try:
                    _run_on_vm(args, sess, dl, summary, out_dir, code_tar, pack_tar, dev_tar, score_wall, nostereo_wall)
                finally:
                    dl.disarm()
                    guard.shield()  # the release (sess.__exit__) is not cut short by a signal
        finally:
            dl.disarm()
            summary["deadline_fired"] = dl.fired
            summary["wall_seconds"] = round(clock() - dl.t0, 1)
    summary["spent_cu"] = getattr(sess, "spent_cu", None)
    _after_release(args, out_dir, summary)
    return summary


def _run_on_vm(args, sess, dl: Deadline, summary: dict[str, Any], out_dir: Path, code_tar: Path, pack_tar: Path,
               dev_tar: Path, score_wall: int, nostereo_wall: int) -> None:
    log(f"allocated -s {args.session} on {sess.allocated_gpu}; {dl.left():.0f} s to the hard deadline")
    log(sess.exec_python(_setup_code(), remote_timeout=420, local_timeout=480).stdout.strip())
    uploads = [(code_tar, f"{REMOTE_ROOT}/code.tar.gz"), (TRAIN_SCRIPT, f"{REMOTE_ROOT}/train_flare_cross_stoich.py"),
               (args.flare_v2_ckpt, f"{REMOTE_ROOT}/flare_v2_ema.pt"), (args.glacier_v2_ckpt, f"{REMOTE_ROOT}/s3_arm3_v2.pt"),
               (pack_tar, f"{REMOTE_ROOT}/train_pack.tar"), (dev_tar, f"{REMOTE_ROOT}/dev04_eval_pack.tar")]
    if args.resume_local:
        uploads += [(out_dir / n, f"{REMOTE_ROOT}/out/{n}") for n in ("train_state.pt", "head_init.pt")]
    for local, remote in uploads:
        upload_bounded(sess, Path(local), remote)
    unpack = (
        "import tarfile\n"
        f"for src, dst, mode in (('code.tar.gz', 'code', 'r:gz'), ('train_pack.tar', 'train_pack', 'r:'), ('dev04_eval_pack.tar', 'dev04_eval_pack', 'r:')):\n"
        f"    with tarfile.open('{REMOTE_ROOT}/' + src, mode) as tf:\n"
        "        try:\n"
        f"            tf.extractall('{REMOTE_ROOT}/' + dst, filter='data')\n"
        "        except TypeError:\n"
        f"            tf.extractall('{REMOTE_ROOT}/' + dst)\n"
        "print('UNPACK_OK')\n"
    )
    log(sess.exec_python(unpack, remote_timeout=600, local_timeout=660).stdout.strip())
    log(f"set-up done; {dl.left():.0f} s to the hard deadline")

    finished = False
    resume = bool(args.resume_local)
    seg_wall_total = 0.0
    for seg in range(int(args.segments)):
        # the segment must end, downloads included, with the scoring job still fitting before the hard deadline
        room = dl.left() - score_wall - (POLL_GRACE_SECONDS + POLL_OVERRUN_SECONDS + SEGMENT_TRANSFER_SECONDS)
        seg_timeout = int(min(int(args.segment_timeout_seconds), room))
        if seg_timeout < MIN_SEGMENT_SECONDS:
            summary["stopped_reason"] = summary["stopped_reason"] or f"deadline: {room:.0f} s left for segment {seg + 1}"
            log(f"not starting segment {seg + 1}: only {room:.0f} s fit before the hard deadline")
            break
        cmd = build_remote_train_cmd(args, resume=resume, timeout_seconds=seg_timeout)
        log(f"segment {seg + 1}/{args.segments} (timeout {seg_timeout} s): {cmd}")
        t_seg = dl.clock()
        sess.launch_detached(cmd, job_prefix=f"{REMOTE_ROOT}/train_seg{seg}")
        resume = True  # every later segment continues this run's state
        try:
            poll = sess.poll_remote_job(job_prefix=f"{REMOTE_ROOT}/train_seg{seg}", timeout_seconds=seg_timeout,
                                        stall_timeout_seconds=900, poll_interval_seconds=30,
                                        deadline_grace_seconds=POLL_GRACE_SECONDS)
        except KeyboardInterrupt:
            raise  # SIGINT, SIGTERM or the deadline: straight to the release
        except BaseException:
            # keep whatever the failed segment left (log, last state, best checkpoint) before the VM goes
            try:
                if dl.left() > SEGMENT_TRANSFER_SECONDS:
                    _fetch(sess, out_dir, list(SEGMENT_DOWNLOADS) + list(BEST_DOWNLOADS))
                    _fetch(sess, out_dir, [f"train_seg{seg}.log"], remote_dir=REMOTE_ROOT)
            finally:
                raise
        _fetch(sess, out_dir, list(SEGMENT_DOWNLOADS) + list(BEST_DOWNLOADS))
        _fetch(sess, out_dir, [f"train_seg{seg}.log"], remote_dir=REMOTE_ROOT)
        if not (out_dir / "status.json").is_file():
            raise RuntimeError(f"segment {seg} ended with rc 0 but wrote no status.json")
        status = json.loads((out_dir / "status.json").read_text())
        seg_wall = dl.clock() - t_seg
        seg_wall_total += seg_wall
        summary["segments"].append({"segment": seg, "poll": poll, "status": status, "wall_s": round(seg_wall, 1)})
        log(f"segment {seg + 1} status: {status}")
        if status.get("finished"):
            finished = True
            break
        proj = project_segments(status, int(args.max_segment_seconds), int(args.segments) - seg - 1)
        frac = project_epoch_fraction(status, seg_wall_total, dl.left() - score_wall)
        summary["segments"][-1]["projection"] = proj
        summary["segments"][-1]["epoch_projection"] = frac
        log(f"projection: {proj}; within the deadline: {frac}")
        if not frac["enough"]:
            summary["stopped_reason"] = (f"projected {frac['projected_fraction']:.0%} of one epoch within the budget "
                                         f"(< {MIN_EPOCH_FRACTION:.0%}): stopped after segment {seg + 1}, not scored")
            log(f"STOP: {summary['stopped_reason']}")
            summary["finished"], summary["partial"] = False, True
            return
    if finished:
        _fetch(sess, out_dir, FINAL_DOWNLOADS)
    else:
        log("WARNING: training did not finish; the best EMA checkpoint so far is scored (a partial run: report it as such)")
    summary["finished"], summary["partial"] = finished, not finished
    has_best = finished or (out_dir / BEST_DOWNLOADS[0]).is_file()
    if not has_best or args.skip_score:
        return
    for strip, names, key, wall in ((False, SCORE_DOWNLOADS, "score", score_wall),
                                    (True, NOSTEREO_DOWNLOADS, "score_head_nostereo", nostereo_wall)):
        if strip and args.skip_nostereo:
            continue
        if dl.left() < wall:
            log(f"not starting {key}: {dl.left():.0f} s left, its worst case is {wall} s")
            summary[key] = {"skipped": f"deadline ({dl.left():.0f} s left < {wall} s)"}
            continue
        cmd = build_remote_score_cmd(args, head_strip_stereo=strip)
        prefix = f"{REMOTE_ROOT}/score_job" + ("_nostereo" if strip else "")
        log(f"{key}: {cmd}")
        sess.launch_detached(cmd, job_prefix=prefix)
        poll = sess.poll_remote_job(job_prefix=prefix, timeout_seconds=int(args.score_timeout_seconds),
                                    stall_timeout_seconds=900, poll_interval_seconds=30,
                                    deadline_grace_seconds=POLL_GRACE_SECONDS)
        _fetch(sess, out_dir, names)
        _fetch(sess, out_dir, [Path(prefix).name + ".log"], remote_dir=REMOTE_ROOT)
        summary[key] = {"poll": poll}


def _after_release(args: argparse.Namespace, out_dir: Path, summary: dict[str, Any]) -> None:
    """After the VM is gone: load the best checkpoint locally, compare the anchor with the cube, write the summary.
    An error here is recorded in `colab_summary.json` first and raised after it is written."""
    errors: list[BaseException] = []
    best = out_dir / BEST_DOWNLOADS[0]
    if best.is_file() and (out_dir / BEST_DOWNLOADS[1]).is_file():
        try:
            from pipeline.isomer_rank.flare_cross_stoich import FlareCrossStoichModel, sha256_file

            FlareCrossStoichModel.load(best, flare_v2_ckpt=args.flare_v2_ckpt, glacier_v2_ckpt=args.glacier_v2_ckpt, device="cpu")
            rec = json.loads((out_dir / BEST_DOWNLOADS[1]).read_text())
            summary["best"] = {"path": str(best), "sha256": sha256_file(best), "bytes": best.stat().st_size,
                               "health_passed": rec.get("health", {}).get("passed"),
                               "failures": rec.get("health", {}).get("failures")}
        except Exception as e:  # noqa: BLE001
            summary["best"] = {"path": str(best), "error": repr(e)}
            errors.append(e)
    scores = out_dir / SCORE_DOWNLOADS[0]
    if scores.is_file() and Path(args.cube_channel).is_file():
        try:
            par = anchor_parity(scores, Path(args.cube_channel))
            (out_dir / "anchor_parity.json").write_text(json.dumps(par, indent=2) + "\n")
            summary["anchor_parity"] = par
            log(f"anchor parity against the cube's flare_v2_score_fe: {par}")
        except Exception as e:  # noqa: BLE001
            summary["anchor_parity"] = {"error": repr(e)}
            errors.append(e)
    (out_dir / "colab_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    log(f"done: finished={summary.get('finished')} stopped={summary.get('stopped_reason')} "
        f"spent_cu={summary.get('spent_cu')} best={summary.get('best')}")
    if errors:
        raise errors[0]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Colab launcher for FLARE-Cross-Stoich (plan: 0 CU; train: coordinator only).")
    ap.add_argument("--mode", choices=("plan", "train"), default="plan")
    ap.add_argument("-s", "--session", default="fcs-w5")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--max-cu-budget", type=float, default=DEFAULT_MAX_CU,
                    help=f"the whole run's budget, release included (hard cap {HARD_CAP_CU})")
    ap.add_argument("--segments", type=int, default=6)
    ap.add_argument("--segment-timeout-seconds", type=int, default=3000)
    ap.add_argument("--max-segment-seconds", type=int, default=2640)
    ap.add_argument("--score-timeout-seconds", type=int, default=1800)
    ap.add_argument("--expected-train-hours", type=float, default=2.7)
    ap.add_argument("--expected-score-minutes", type=float, default=15.0)
    ap.add_argument("--skip-score", action="store_true")
    ap.add_argument("--skip-nostereo", action="store_true", help="do not run the stereo-free head scoring")
    ap.add_argument("--resume-local", action="store_true")
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--dev04-pack", type=Path, default=DEFAULT_DEV04_PACK)
    ap.add_argument("--flare-v2-ckpt", type=Path, default=DEFAULT_FLARE_V2)
    ap.add_argument("--glacier-v2-ckpt", type=Path, default=DEFAULT_GLACIER_V2)
    ap.add_argument("--cube-channel", type=Path, default=CUBE_FLARE_CHANNEL)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    # trainer settings passed through
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--k-cands", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0, help="cap on training steps (0: the whole of --epochs)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--aux-weight", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--real-repeats", type=int, default=3)
    ap.add_argument("--real-cho-repeats", type=int, default=4)
    ap.add_argument("--p-unknown", type=float, default=0.15)
    ap.add_argument("--max-bf16-anchor-gap", type=float, default=0.01)
    ap.add_argument("--max-bf16-anchor-mean-gap", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=20261202)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "plan":
        run_plan(args)
    else:
        run_train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
