"""Colab launcher of PrePool-MultiSpec (exp-w5-prepool-multispec), on pipeline/colab_client.py.

Only the swarm's coordinator runs `--mode train`, after the reviewer's pre-run PASS. `--mode plan` never calls `colab`:
it checks the inputs and the leakage audit, prints the budget and the exact remote commands.

One session, one VM:
  * explicit session name (`-s`, default `ppms-w5`) with its own config file (colab_client.session_config_path, or
    `--config`); colab_client's guards (balance above 1,000 CU, at most two active sessions); L4, with T4 as the only
    fallback (`gpus=("L4", "T4")`);
  * a hard session limit (`--max-session-hours`, default 2.0; at most HARD_CAP_HOURS). A watchdog thread sends SIGINT to
    this process at the limit less the release reserve, wherever the work is (an upload, a poll, a download); SIGTERM
    is turned into the same clean stop; during the release both signals are logged and ignored. ColabSession's exit
    runs `colab stop -s <name>` on success, failure, SIGINT and SIGTERM;
  * every remote command runs under `timeout -k 30 <s>` with s <= 3,300 (colab_client's cap) and is polled with the same
    deadline; transfers are chunked and SHA-256 checked (colab_client);
  * the speed check: the trainer times its first 100 steps and prints SPEED_PROJECTION; the launcher reads it from the
    VM's status.json, prints the projected end of the session and its compute units at 2.73 CU per hour on an L4
    (COST_CU_PER_HOUR, the brief's rate; colab_client's own table says 2.33), and stops the run (kills the job, keeps
    the logs, releases the VM) when the projected session passes the limit. The trainer itself shortens the run to the
    steps that fit its `--max-train-seconds` or stops when fewer than 60% of the planned steps fit.

Stages on the VM: set up (no installs: torch, numpy, pandas and pyarrow are Colab's; RDKit is not needed, the pack holds
the fingerprints); upload the code bundle (production pipeline/ and clean/), the trainer, ranker B's checkpoint and the
pack; `cache` (B's frozen towers over the pack, once); `train`; download status.json, the logs, the best and the last
EMA checkpoints with their records (each file SHA-256 checked); release. After the release the checkpoint is loaded locally (strict, B's SHA-256
checked) and colab_summary.json is written. The cube is read afterwards on the CPU (eval_prepool_cube.py).
"""
from __future__ import annotations

import argparse
import copy
import json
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
from pipeline.paths import INPUTS, OUT  # noqa: E402

EXP = "track3_prepool_multispec"
HERE = Path(__file__).resolve().parent
TRAIN_SCRIPT = HERE / "train_prepool_multispec.py"
DEFAULT_PACK = OUT / EXP / "train_pack"
DEFAULT_BASE = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best_ema.pt"
BASE_SHA256 = "6aa0d7ef2b46"
DEFAULT_OUT = OUT / EXP / "colab_run"
REMOTE_ROOT = "/content/ppms"
GPUS = ("L4", "T4")
COST_CU_PER_HOUR = {"L4": 2.73, "T4": 2.73}  # the brief's rate for the plan; a T4 costs less, so this is an upper bound
HARD_CAP_HOURS = 2.0
PACK_FILES = ("groups.parquet", "spectra.parquet", "peaks_mz.npy", "peaks_int.npy", "structures.parquet", "fp_off.npy",
              "fp_idx.npy", "fp_cnt.npy", "pools.parquet", "manifest.json")
# time allowances (seconds)
RELEASE_RESERVE = 300  # colab stop (<= 180) + usage and sessions audits (<= 60 each)
KILL_GRACE = 30
POLL_GRACE = 180
POLL_OVERRUN = 300
TRAINER_STOP_MARGIN = 300  # the trainer's own clock stops it this long before `timeout`: closing validation and saves
DOWNLOAD_RESERVE = 900  # the best and the last EMA checkpoints (about 0.39 GB each, float32) and the records; the sibling
# run measured 1.2 to 2.1 MB/s for its transfers
CACHE_TIMEOUT = 1500
CACHE_EXPECTED = 600
MIN_TRAIN_SECONDS = 1200
SETUP_ESTIMATE = 1200  # allocation, uploads (B 0.4 GB + the pack), unpacking, at the sibling's measured rate: expected cost only
SPEED_WAIT_SECONDS = 1200  # how long the launcher waits for the trainer's speed projection after the job starts
UPLOAD_PART_BYTES = 24 * 1024 * 1024
UPLOAD_WORKERS = 4
DOWNLOADS = ("status.json", "train_log.jsonl", "cache_meta.json", "prepool_best_ema.pt", "prepool_best_ema.record.json",
             "prepool_last_ema.pt", "prepool_last_ema.record.json")
# the resume state (train_state.pt: model, optimiser, EMA and initial weights, about 1.6 GB) stays on the VM: one session,
# no segments, so a resume would need a new session and the same upload again
JOB_LOGS = ("cache_job.log", "train_job.log")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _tar(src_dir: Path, names: tuple[str, ...], dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dst, "w:gz", compresslevel=1) as tf:  # fast gzip: the fingerprint arrays compress well
        for n in names:
            tf.add(src_dir / n, arcname=n)
    return dst


def train_args(args: argparse.Namespace) -> list[str]:
    return ["--steps", str(args.steps), "--batch", str(args.batch), "--n-cand", str(args.n_cand), "--lr-enc", str(args.lr_enc),
            "--lr-new", str(args.lr_new), "--lr-gate", str(args.lr_gate), "--warmup", str(args.warmup), "--ema", str(args.ema),
            "--p-sim", str(args.p_sim), "--val-every", str(args.val_every), "--seed", str(args.seed), "--speed-steps", "100",
            "--speed-skip", "20", "--min-step-fraction", "0.6"]


def build_remote_cache_cmd() -> str:
    t = cc.validate_timeout_seconds(CACHE_TIMEOUT)
    py = ["python3", "-u", f"{REMOTE_ROOT}/train_prepool_multispec.py", "cache", "--pack", f"{REMOTE_ROOT}/train_pack",
          "--base", f"{REMOTE_ROOT}/base.pt", "--out", f"{REMOTE_ROOT}/out", "--device", "cuda"]
    return (f"cd {REMOTE_ROOT} && PYTHONPATH={REMOTE_ROOT}/code PREPOOL_CODE_ROOT={REMOTE_ROOT}/code "
            f"timeout -k {KILL_GRACE} {t} " + " ".join(shlex.quote(x) for x in py))


def build_remote_train_cmd(args: argparse.Namespace, timeout_seconds: int, workers: int) -> str:
    t = cc.validate_timeout_seconds(int(timeout_seconds))
    max_train = t - TRAINER_STOP_MARGIN
    if max_train < MIN_TRAIN_SECONDS:
        raise ValueError(f"a train timeout of {t} s leaves {max_train} s of training (< {MIN_TRAIN_SECONDS})")
    py = ["python3", "-u", f"{REMOTE_ROOT}/train_prepool_multispec.py", "train", "--pack", f"{REMOTE_ROOT}/train_pack",
          "--base", f"{REMOTE_ROOT}/base.pt", "--cache", f"{REMOTE_ROOT}/out/frozen_cache.pt", "--out", f"{REMOTE_ROOT}/out",
          "--device", "cuda", "--workers", str(workers), "--max-train-seconds", str(max_train), *train_args(args)]
    return (f"cd {REMOTE_ROOT} && PYTHONPATH={REMOTE_ROOT}/code PREPOOL_CODE_ROOT={REMOTE_ROOT}/code "
            f"timeout -k {KILL_GRACE} {t} " + " ".join(shlex.quote(x) for x in py))


def budget(args: argparse.Namespace) -> dict[str, Any]:
    hours = float(args.max_session_hours)
    if hours > HARD_CAP_HOURS or hours <= 0:
        raise RuntimeError(f"--max-session-hours must be in (0, {HARD_CAP_HOURS}]")
    rate = COST_CU_PER_HOUR["L4"]
    limit_s = hours * 3600.0
    work_s = limit_s - RELEASE_RESERVE
    # the training job's timeout is set on the VM from the time left (_run_on_vm); here: with the set-up and the cache
    # as expected, and in the worst case of the cache job
    train_room = work_s - SETUP_ESTIMATE - CACHE_EXPECTED - DOWNLOAD_RESERVE - POLL_GRACE - POLL_OVERRUN
    train_timeout = int(min(cc.MAX_TIMEOUT_SECONDS, train_room))
    worst_room = work_s - SETUP_ESTIMATE - (CACHE_TIMEOUT + POLL_GRACE + POLL_OVERRUN) - DOWNLOAD_RESERVE - POLL_GRACE - POLL_OVERRUN
    train_timeout_worst = int(min(cc.MAX_TIMEOUT_SECONDS, worst_room))
    expected_s = SETUP_ESTIMATE + CACHE_EXPECTED + float(args.expected_train_minutes) * 60 + 300 + DOWNLOAD_RESERVE * 0.8 + RELEASE_RESERVE / 2
    out = {"gpu": "L4", "fallback_gpus": ["T4"], "cu_per_hour": rate, "rate_source": "the brief (2.73 CU per hour on an L4)",
           "session_limit_hours": hours, "session_limit_cu": round(hours * rate, 2), "hard_deadline_after_start_s": round(work_s, 1),
           "release_reserve_s": RELEASE_RESERVE, "cache_timeout_s": CACHE_TIMEOUT, "train_timeout_planned_s": train_timeout,
           "trainer_max_train_seconds_planned": train_timeout - TRAINER_STOP_MARGIN,
           "trainer_max_train_seconds_if_the_cache_takes_its_whole_timeout": train_timeout_worst - TRAINER_STOP_MARGIN,
           "expected_session_minutes": round(expected_s / 60, 1), "expected_cu": round(expected_s / 3600 * rate, 2),
           "worst_case_cu": round(limit_s / 3600 * rate, 2),
           "worst_case_rule": "the watchdog interrupts the work at the limit less the release reserve; the release fits in the reserve"}
    if train_timeout_worst - TRAINER_STOP_MARGIN < MIN_TRAIN_SECONDS:
        raise RuntimeError(f"--max-session-hours {hours} leaves no room for training")
    return out


def session_projection(t0: float, now: float, speed: dict[str, Any], limit_s: float) -> dict[str, Any]:
    """From the trainer's SPEED_PROJECTION: the projected end of the session (training left + downloads + release)."""
    left_train = max(0.0, float(speed["projected_train_s"]) - float(speed["elapsed_s"]))
    if str(speed.get("action", "")).startswith("shortened"):
        left_train = max(0.0, float(speed["max_train_seconds"]) - float(speed["elapsed_s"]))
    total = (now - t0) + left_train + DOWNLOAD_RESERVE + RELEASE_RESERVE
    return {"projected_session_s": round(total, 1), "projected_session_cu_at_2_73": round(total / 3600 * COST_CU_PER_HOUR["L4"], 2),
            "projected_end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + total - (now - t0))),
            "limit_s": limit_s, "over_limit": bool(total > limit_s)}


class Deadline:
    """The hard deadline from construction and a one-shot watchdog that sends SIGINT to this process when it passes."""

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
        log("DEADLINE: the session limit is near; interrupting the work to release the VM")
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
    """SIGTERM -> KeyboardInterrupt while the work runs; `shield()` makes SIGINT and SIGTERM log-and-ignore during the
    release; the original handlers come back on exit. Main thread only."""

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
        log(f"signal {signum} during the release of the VM: ignored until the release ends")

    def shield(self) -> None:
        for sig in self.saved:
            signal.signal(sig, self._ignore)

    def __exit__(self, *exc: Any) -> None:
        for sig, h in self.saved.items():
            signal.signal(sig, h)


def upload_bounded(sess: Any, local: Path, remote: str, *, part_bytes: int = UPLOAD_PART_BYTES, workers: int = UPLOAD_WORKERS) -> str:
    """One file: whole when it fits in one part, else in parts by daemon threads (each a SHA-256-checked upload with its
    own copy of the session's config), reassembled on the VM with a SHA-256 check. An interrupt drops the parts not
    yet started."""
    local = Path(local)
    if local.stat().st_size <= part_bytes:
        return sess.upload_file_chunked(local, remote)
    tmp = Path(tempfile.mkdtemp(prefix="ppms_up_"))
    stop = threading.Event()
    try:
        parts, full_sha = cc.split_file_chunks(local, tmp, chunk_bytes=int(part_bytes))
        remote_parts = [f"{remote}.part{i:04d}" for i in range(len(parts))]
        queue = list(range(len(parts)))
        q_lock = threading.Lock()
        errors: list[BaseException] = []
        done = [False] * len(parts)
        n_workers = max(1, min(int(workers), len(parts)))
        log(f"upload {local.name}: {local.stat().st_size / 2**20:.1f} MB in {len(parts)} parts, {n_workers} workers")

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
                except BaseException as e:  # noqa: BLE001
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
        stop.set()
        raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_plan(args: argparse.Namespace) -> dict[str, Any]:
    """0-CU dry run: never calls `colab`."""
    pack = Path(args.pack)
    for p in [*(pack / n for n in PACK_FILES), Path(args.base), TRAIN_SCRIPT]:
        if not Path(p).is_file():
            raise FileNotFoundError(f"missing input for the Colab run: {p}")
    base_sha = cc.sha256_file(args.base)
    if not base_sha.startswith(BASE_SHA256):
        raise RuntimeError(f"{args.base}: SHA-256 {base_sha[:12]}..., not ranker B's {BASE_SHA256}...")
    audit_p = HERE / "leakage_audit.json"
    audit = json.loads(audit_p.read_text())
    if not audit.get("ok") or any(int(v) != 0 for v in audit.get("checks", {}).values()):
        raise RuntimeError(f"refusing: the leakage audit {audit_p} does not pass: {audit.get('checks')}")
    manifest = json.loads((pack / "manifest.json").read_text())
    for n, rec in manifest.get("files", {}).items():
        if cc.sha256_file(pack / n) != rec["sha256"]:
            raise RuntimeError(f"refusing: {pack / n} does not match the pack's manifest")
    b = budget(args)
    mb = lambda p: round(Path(p).stat().st_size / 2**20, 1)  # noqa: E731
    cfg = Path(args.config) if args.config is not None else cc.session_config_path(args.session, Path(args.out))
    plan = {"mode": "plan", "session": args.session, "config_path": str(cfg), "gpus": list(GPUS), "budget": b,
            "uploads_mb": {"train_pack": round(sum(mb(pack / n) for n in PACK_FILES), 1), "base.pt": mb(args.base)},
            "base": {"path": str(args.base), "sha256": base_sha}, "pack_manifest": {k: manifest.get(k) for k in ("schema", "stats", "seed")},
            "leakage_checks": audit.get("checks"),
            "remote_cache_cmd": build_remote_cache_cmd(),
            "remote_train_cmd_planned": build_remote_train_cmd(args, b["train_timeout_planned_s"], args.workers),
            "downloads": list(DOWNLOADS) + list(JOB_LOGS), "local_out": str(args.out)}
    print(json.dumps(plan, indent=2, default=str))
    return plan


def _remote_text(sess: Any, path: str) -> str | None:
    res = sess.exec_python(f"import os\np={path!r}\nprint('@@' + (open(p).read() if os.path.isfile(p) else 'MISSING@@'))\n",
                           remote_timeout=60, local_timeout=90, check=False)
    txt = (res.stdout or "")
    if "@@" not in txt or "MISSING@@" in txt:
        return None
    return txt.split("@@", 1)[1]


def _fetch(sess: Any, out_dir: Path, names, remote_dir: str = f"{REMOTE_ROOT}/out") -> list[str]:
    got = []
    for n in names:
        res = sess.exec_python(f"import os\nprint('EXISTS' if os.path.isfile({remote_dir + '/' + n!r}) else 'MISSING')\n",
                               remote_timeout=60, local_timeout=90, check=False)
        if "EXISTS" in (res.stdout or ""):
            sess.download_file_chunked(f"{remote_dir}/{n}", out_dir / n)
            got.append(n)
    return got


def _setup_code() -> str:
    return (
        "import os\n"
        f"for d in ({REMOTE_ROOT!r}, '{REMOTE_ROOT}/code', '{REMOTE_ROOT}/train_pack', '{REMOTE_ROOT}/out'):\n"
        "    os.makedirs(d, exist_ok=True)\n"
        "import torch, numpy, pandas, pyarrow\n"
        "print('ENV_OK', torch.__version__, torch.cuda.get_device_name(0), 'bf16', torch.cuda.is_bf16_supported(), 'cpus', os.cpu_count())\n"
    )


def run_train(args: argparse.Namespace, session_cls=None, *, clock=time.monotonic, kill=None) -> dict[str, Any]:
    plan = run_plan(args)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "prepool_best_ema.pt").exists():
        raise SystemExit(f"{out_dir} already holds a checkpoint: choose another --out")
    session_cls = session_cls or cc.ColabSession
    summary: dict[str, Any] = {"plan": plan, "stopped_reason": None}
    b = plan["budget"]
    sess = None
    error: BaseException | None = None
    try:
        with tempfile.TemporaryDirectory(prefix="ppms_stage_") as tmp_s, SignalGuard() as guard:
            tmp = Path(tmp_s)
            code_tar = cc.build_code_tarball(tmp / "code.tar.gz", root=ROOT)
            pack_tar = _tar(Path(args.pack), PACK_FILES, tmp / "train_pack.tar.gz")
            dl = Deadline(b["hard_deadline_after_start_s"], clock=clock, kill=kill)
            sess = session_cls(args.session, out_dir, gpus=GPUS, ledger_path=out_dir / "cu_ledger.jsonl", ledger_extra={"experiment": "exp-w5-prepool-multispec"})
            if args.config is not None:
                sess.config_path = Path(args.config)
                sess.config_path.parent.mkdir(parents=True, exist_ok=True)
            dl.arm()
            try:
                with sess:  # ColabSession.__exit__ runs `colab stop -s <name>` on every path
                    try:
                        _run_on_vm(args, sess, dl, summary, out_dir, code_tar, pack_tar)
                    finally:
                        dl.disarm()
                        guard.shield()  # the release is not cut short by a signal
            finally:
                dl.disarm()
                summary["deadline_fired"] = dl.fired
                summary["wall_seconds"] = round(clock() - dl.t0, 1)
    except BaseException as e:  # noqa: BLE001 - recorded, then raised after the summary is written
        summary["error"] = repr(e)
        error = e
    summary["spent_cu"] = getattr(sess, "spent_cu", None)
    summary["allocated_gpu"] = getattr(sess, "allocated_gpu", None)
    _after_release(args, out_dir, summary)
    if error is not None:
        raise error
    return summary


def _run_on_vm(args, sess, dl: Deadline, summary: dict[str, Any], out_dir: Path, code_tar: Path, pack_tar: Path) -> None:
    gpu = getattr(sess, "allocated_gpu", "L4")
    workers = 6 if gpu == "L4" else 2
    log(f"allocated -s {args.session} on {gpu}; {dl.left():.0f} s to the hard deadline")
    log(sess.exec_python(_setup_code(), remote_timeout=300, local_timeout=360).stdout.strip())
    for local, remote in ((code_tar, f"{REMOTE_ROOT}/code.tar.gz"), (TRAIN_SCRIPT, f"{REMOTE_ROOT}/train_prepool_multispec.py"),
                          (Path(args.base), f"{REMOTE_ROOT}/base.pt"), (pack_tar, f"{REMOTE_ROOT}/train_pack.tar.gz")):
        upload_bounded(sess, Path(local), remote)
    unpack = (
        "import tarfile\n"
        f"for src, dst, mode in (('code.tar.gz', 'code', 'r:gz'), ('train_pack.tar.gz', 'train_pack', 'r:gz')):\n"
        f"    with tarfile.open('{REMOTE_ROOT}/' + src, mode) as tf:\n"
        "        try:\n"
        f"            tf.extractall('{REMOTE_ROOT}/' + dst, filter='data')\n"
        "        except TypeError:\n"
        f"            tf.extractall('{REMOTE_ROOT}/' + dst)\n"
        "print('UNPACK_OK')\n"
    )
    log(sess.exec_python(unpack, remote_timeout=600, local_timeout=660).stdout.strip())
    log(f"set-up done; {dl.left():.0f} s to the hard deadline")
    # 1. the frozen cache
    cmd = build_remote_cache_cmd()
    log(f"cache: {cmd}")
    sess.launch_detached(cmd, job_prefix=f"{REMOTE_ROOT}/cache_job")
    summary["cache_poll"] = sess.poll_remote_job(job_prefix=f"{REMOTE_ROOT}/cache_job", timeout_seconds=CACHE_TIMEOUT,
                                                 stall_timeout_seconds=600, poll_interval_seconds=30, deadline_grace_seconds=POLL_GRACE)
    _fetch(sess, out_dir, ["cache_meta.json"])
    # 2. training, its timeout cut to what is left before the deadline
    room = dl.left() - DOWNLOAD_RESERVE - POLL_GRACE - POLL_OVERRUN
    t_train = int(min(cc.MAX_TIMEOUT_SECONDS, room))
    if t_train - TRAINER_STOP_MARGIN < MIN_TRAIN_SECONDS:
        summary["stopped_reason"] = f"deadline: {room:.0f} s left for training"
        log(f"STOP: {summary['stopped_reason']}")
        return
    cmd = build_remote_train_cmd(args, t_train, workers)
    log(f"train (timeout {t_train} s): {cmd}")
    t_job = time.monotonic()
    sess.launch_detached(cmd, job_prefix=f"{REMOTE_ROOT}/train_job")
    # the speed check: wait for the trainer's projection in status.json, then project the session
    speed = None
    t_wait = time.monotonic()
    while time.monotonic() - t_wait < SPEED_WAIT_SECONDS:
        time.sleep(30)
        txt = _remote_text(sess, f"{REMOTE_ROOT}/out/status.json")
        st = json.loads(txt) if txt else {}
        if st.get("speed"):
            speed = st["speed"]
            break
        if st.get("status") not in (None, "running"):
            break
    if speed is not None:
        b_limit = float(args.max_session_hours) * 3600.0
        proj = session_projection(dl.t0, dl.clock(), speed, b_limit)
        summary["speed"] = {"trainer": speed, "session": proj}
        log(f"SPEED: {speed['seconds_per_step']} s per step; trainer action: {speed.get('action')}; projected session "
            f"{proj['projected_session_s'] / 60:.1f} min, {proj['projected_session_cu_at_2_73']} CU at 2.73 CU/h, end {proj['projected_end_utc']} "
            f"(limit {b_limit / 60:.0f} min)")
        if proj["over_limit"] or speed.get("action") == "stop":
            summary["stopped_reason"] = f"speed projection: {proj}"
            log("STOP: the projected session passes the limit; killing the job")
            sess.exec_python("import subprocess\nsubprocess.run(['pkill', '-f', 'train_prepool_multispec.py'])\nprint('KILLED')\n",
                             remote_timeout=60, local_timeout=90, check=False)
            _fetch(sess, out_dir, ["status.json", "train_log.jsonl"])
            _fetch(sess, out_dir, list(JOB_LOGS), remote_dir=REMOTE_ROOT)
            return
    else:
        log("WARNING: no speed projection from the trainer within the wait; the job's own time limit still applies")
    left = max(60, int(t_train - (time.monotonic() - t_job)))
    try:
        summary["train_poll"] = sess.poll_remote_job(job_prefix=f"{REMOTE_ROOT}/train_job", timeout_seconds=min(left, cc.MAX_TIMEOUT_SECONDS),
                                                     stall_timeout_seconds=900, poll_interval_seconds=30, deadline_grace_seconds=POLL_GRACE)
    except KeyboardInterrupt:
        raise
    except BaseException as e:  # keep what the failed job left before the VM goes
        summary["train_error"] = repr(e)
        if dl.left() > DOWNLOAD_RESERVE:
            _fetch(sess, out_dir, DOWNLOADS)
            _fetch(sess, out_dir, list(JOB_LOGS), remote_dir=REMOTE_ROOT)
        raise
    _fetch(sess, out_dir, DOWNLOADS)
    _fetch(sess, out_dir, list(JOB_LOGS), remote_dir=REMOTE_ROOT)


def _after_release(args: argparse.Namespace, out_dir: Path, summary: dict[str, Any]) -> None:
    best = out_dir / "prepool_best_ema.pt"
    if best.is_file():
        try:
            from pipeline.isomer_rank import prepool_multispec as P
            from pipeline.isomer_rank.model import PairModel
            base, _ = PairModel.load(args.base, "cpu")
            _, meta = P.load_checkpoint(best, base, base_sha256=cc.sha256_file(args.base))
            rec = json.loads((out_dir / "prepool_best_ema.record.json").read_text())
            summary["best"] = {"path": str(best), "sha256": cc.sha256_file(best), "bytes": best.stat().st_size, "step": meta["meta"].get("step"),
                               "gate_1_no_silent_noop": rec.get("gate_1_no_silent_noop"), "gate_2_no_dead_tables": rec.get("gate_2_no_dead_tables"),
                               "modules_below_1pct": rec.get("modules_below_1pct"), "validation_gain": (rec.get("validation") or {}).get("gain")}
        except Exception as e:  # noqa: BLE001
            summary["best"] = {"path": str(best), "error": repr(e)}
    (out_dir / "colab_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    log(f"done: stopped={summary.get('stopped_reason')} spent_cu={summary.get('spent_cu')} best={summary.get('best')}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Colab launcher of PrePool-MultiSpec (plan: 0 CU; train: the coordinator only).")
    ap.add_argument("--mode", choices=("plan", "train"), default="plan")
    ap.add_argument("-s", "--session", default="ppms-w5")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--max-session-hours", type=float, default=HARD_CAP_HOURS)
    ap.add_argument("--expected-train-minutes", type=float, default=45.0)
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--steps", type=int, default=9000)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--n-cand", type=int, default=32)
    ap.add_argument("--lr-enc", type=float, default=1e-5)
    ap.add_argument("--lr-new", type=float, default=1e-4)
    ap.add_argument("--lr-gate", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--p-sim", type=float, default=0.3)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=17)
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
