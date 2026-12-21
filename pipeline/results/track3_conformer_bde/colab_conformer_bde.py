"""Colab launcher of the conformer residual on ranker B (exp-w5-conformer-bde), on pipeline/colab_client.py.

Only the swarm's coordinator runs `--mode train`, after the reviewer's pre-run PASS. `--mode plan` never calls `colab`:
it checks the inputs and the leakage audit, and prints the budget and the exact remote command.

Run it with its output to a file, never into a pipe (a pipe that closes would stop the launcher's own logging):

  nice -n 10 .venv/bin/python -I pipeline/results/track3_conformer_bde/colab_conformer_bde.py --mode train \\
      -s conf-bde-w5 > build/track3_conformer_bde/logs/colab_train.log 2>&1

It also writes every line of its log to <out>/launcher.log.

One session, one VM, one job:
  * explicit session name (`-s`, default `conf-bde-w5`) with its own config file (colab_client.session_config_path, or
    `--config`); colab_client's guards (balance above 1,000 CU, at most two active sessions); L4 only (GPUS: no T4
    fallback, as the coordinator asked; nothing here was measured on a T4);
  * a hard session limit (`--max-session-hours`, default 2.0, at most HARD_CAP_HOURS). Signals: SIGINT, SIGTERM and
    SIGHUP each get a handler that raises KeyboardInterrupt in the main thread, so a launcher started with SIGINT
    ignored (`nohup`, a background job) still stops cleanly; the watchdog thread sends SIGTERM to this process at the
    limit less the release reserve, wherever the work is (an upload, a poll, the speed wait, a download); during the
    release all three are logged and ignored. ColabSession's exit runs `colab stop -s <name>` on every path;
  * every remote command runs under `timeout -k 30 <s>` with s <= 3,300 (colab_client's cap); the job is polled with the
    same limit; transfers are chunked and SHA-256 checked; each download is attempted only while DOWNLOAD_MIN_LEFT
    seconds remain before the deadline (the files are small: two 3.5 MB checkpoints and their records);
  * the speed check: the trainer projects the job's end after its first cache batches and again after 100 training
    steps, and writes it to status.json (`speed_cache`, `speed`); the launcher reads it, prints the projected end of the
    session and its compute units at 2.73 CU per hour on an L4, and stops the run (kills the job, fetches the logs,
    releases the VM) when the projection passes the limit. The wait notices a job that ended without a projection (the
    job's return-code file or a dead pid): it stops waiting and reports the trainer's status and return code at once.

On the VM: no installs (torch, numpy, pandas and pyarrow are Colab's; RDKit is not needed: the pack holds the
fingerprints and the 3D features). Uploads: the code bundle (production pipeline/ and clean/; it holds
pipeline/isomer_rank/conformer_bde.py), the trainer, ranker B's checkpoint and the pack. One job:
`train_conformer_bde.py run` (cache, then training). Downloads: status.json, the logs, conf_best_ema.pt and
conf_last_ema.pt with their records. After the release the primary checkpoint is loaded locally (strict, B's SHA-256
and structure digest checked) and colab_summary.json is written; a run whose trainer status is not `finished` makes this
launcher exit non-zero. The cube is read afterwards on the CPU (eval_conformer_cube.py).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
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

EXP = "track3_conformer_bde"
HERE = Path(__file__).resolve().parent
TRAIN_SCRIPT = HERE / "train_conformer_bde.py"
DEFAULT_PACK = OUT / EXP / "train_pack"
DEFAULT_BASE = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best_ema.pt"
BASE_SHA256 = "6aa0d7ef2b46c331ca2c885bf6542fd12270fa9ca16d32dc8de7fd90e1bd4030"
DEFAULT_OUT = OUT / EXP / "colab_run"
REMOTE_ROOT = "/content/confbde"
GPUS = ("L4",)
COST_CU_PER_HOUR = {"L4": 2.73}  # the brief's rate; colab_client's own table says 2.33
HARD_CAP_HOURS = 2.0
PACK_FILES = ("manifest.json", "items.parquet", "groups.parquet", "structures.parquet", "spectra.parquet", "peaks_mz.npy",
              "peaks_int.npy", "fp_off.npy", "fp_idx.npy", "fp_cnt.npy", "x3d.npy", "x3d_status.npy")
RELEASE_RESERVE = 300  # colab stop (<= 180) + the usage and sessions audits (<= 60 each)
KILL_GRACE = 30
POLL_GRACE = 120
TRAINER_STOP_MARGIN = 240  # the trainer's own clock (--max-seconds) ends this long before `timeout`
DOWNLOAD_RESERVE = 300
DOWNLOAD_MIN_LEFT = 120
SETUP_ESTIMATE = 1200  # allocation, uploads (B 0.4 GB + the pack), unpacking: the expected cost only
MIN_JOB_SECONDS = 1200
SPEED_WAIT_SECONDS = 1500  # the cache's projection comes after SPEED_CACHE_BATCHES batches, the training's after 100 steps
UPLOAD_PART_BYTES = 24 * 1024 * 1024
DOWNLOADS = ("status.json", "train_log.jsonl", "cache_meta.json", "conf_best_ema.pt", "conf_best_ema.record.json",
             "conf_last_ema.pt", "conf_last_ema.record.json")
JOB_LOG = "train_job.log"
JOB_PREFIX = f"{REMOTE_ROOT}/train_job"

_LOG_FILE: list[Any] = []


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    for f in _LOG_FILE:
        try:
            f.write(line + "\n")
            f.flush()
        except OSError:
            pass
    try:
        print(line, flush=True)
    except (BrokenPipeError, OSError):  # a closed stdout never stops the launcher; the file keeps the log
        pass


def _tar(src_dir: Path, names: tuple[str, ...], dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dst, "w:gz", compresslevel=1) as tf:
        for n in names:
            tf.add(src_dir / n, arcname=n)
    return dst


def train_args(args: argparse.Namespace) -> list[str]:
    return ["--steps", str(args.steps), "--batch", str(args.batch), "--lr", str(args.lr), "--weight-decay", str(args.weight_decay),
            "--warmup", str(args.warmup), "--ema", str(args.ema), "--val-every", str(args.val_every), "--seed", str(args.seed),
            "--spec-batch", str(args.spec_batch), "--expected-step-s", str(args.expected_step_s)]


def build_remote_cmd(args: argparse.Namespace, timeout_seconds: int) -> str:
    t = cc.validate_timeout_seconds(int(timeout_seconds))
    max_s = t - TRAINER_STOP_MARGIN
    if max_s < MIN_JOB_SECONDS:
        raise ValueError(f"a job timeout of {t} s leaves {max_s} s for the trainer (< {MIN_JOB_SECONDS})")
    py = ["python3", "-u", f"{REMOTE_ROOT}/train_conformer_bde.py", "run", "--pack", f"{REMOTE_ROOT}/train_pack",
          "--base", f"{REMOTE_ROOT}/base.pt", "--out", f"{REMOTE_ROOT}/out", "--device", "cuda", "--no-verify",
          "--expect-base-sha256", BASE_SHA256, "--max-seconds", str(max_s), *train_args(args)]
    return (f"cd {REMOTE_ROOT} && PYTHONPATH={REMOTE_ROOT}/code OMP_NUM_THREADS=4 "
            f"timeout -k {KILL_GRACE} {t} " + " ".join(shlex.quote(x) for x in py))


def budget(args: argparse.Namespace) -> dict[str, Any]:
    hours = float(args.max_session_hours)
    if hours > HARD_CAP_HOURS or hours <= 0:
        raise RuntimeError(f"--max-session-hours must be in (0, {HARD_CAP_HOURS}]")
    rate = COST_CU_PER_HOUR["L4"]
    limit_s = hours * 3600.0
    work_s = limit_s - RELEASE_RESERVE
    room = work_s - SETUP_ESTIMATE - DOWNLOAD_RESERVE - POLL_GRACE
    job_timeout = int(min(cc.MAX_TIMEOUT_SECONDS, room))
    expected_s = SETUP_ESTIMATE + float(args.expected_job_minutes) * 60 + DOWNLOAD_RESERVE / 2 + RELEASE_RESERVE / 2
    out = {"gpu": "L4", "fallback_gpus": [], "cu_per_hour": rate, "rate_source": "the brief (2.73 CU per hour on an L4)",
           "session_limit_hours": hours, "session_limit_cu": round(hours * rate, 2), "hard_deadline_after_start_s": round(work_s, 1),
           "release_reserve_s": RELEASE_RESERVE, "job_timeout_planned_s": job_timeout, "trainer_max_seconds_planned": job_timeout - TRAINER_STOP_MARGIN,
           "expected_job_minutes": float(args.expected_job_minutes), "expected_session_minutes": round(expected_s / 60, 1),
           "expected_cu": round(expected_s / 3600 * rate, 2),
           "worst_case_session_minutes": round((SETUP_ESTIMATE * 1.5 + job_timeout + POLL_GRACE + DOWNLOAD_RESERVE + RELEASE_RESERVE) / 60, 1),
           "worst_case_cu": round(limit_s / 3600 * rate, 2),
           "worst_case_rule": "the watchdog interrupts the work at the limit less the release reserve; the release fits in the reserve"}
    if job_timeout - TRAINER_STOP_MARGIN < MIN_JOB_SECONDS:
        raise RuntimeError(f"--max-session-hours {hours} leaves no room for the job")
    return out


def session_projection(t0: float, now: float, speed: dict[str, Any], limit_s: float) -> dict[str, Any]:
    """From the trainer's projection of its own job: the projected end of the session (the job left + downloads +
    release). `speed` is status.json's `speed` (training) or `speed_cache` (the cache)."""
    left_job = max(0.0, float(speed["projected_job_s"]) - float(speed["elapsed_s"]))
    if str(speed.get("action", "")).startswith("shortened"):
        left_job = max(0.0, float(speed["max_seconds"]) - float(speed["elapsed_s"]))
    total = (now - t0) + left_job + DOWNLOAD_RESERVE + RELEASE_RESERVE
    return {"projected_session_s": round(total, 1), "projected_session_cu_at_2_73": round(total / 3600 * COST_CU_PER_HOUR["L4"], 2),
            "projected_end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + total - (now - t0))),
            "limit_s": limit_s, "over_limit": bool(total > limit_s)}


class Deadline:
    """The hard deadline from construction, and a one-shot watchdog that sends SIGTERM to this process when it passes
    (SIGTERM, not SIGINT: a process started with SIGINT ignored would never see SIGINT; SignalGuard handles SIGTERM)."""

    def __init__(self, work_seconds: float, *, clock=time.monotonic, kill=None):
        self.clock = clock
        self.t0 = clock()
        self.at = self.t0 + float(work_seconds)
        self._kill = kill or (lambda: os.kill(os.getpid(), signal.SIGTERM))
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
    """SIGINT, SIGTERM and SIGHUP -> KeyboardInterrupt while the work runs (each gets an explicit handler, so an
    inherited SIG_IGN does not matter); `shield()` turns all three into log-and-ignore during the release; the original
    handlers come back on exit. Main thread only."""

    SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)

    def __init__(self) -> None:
        self.saved: dict[int, Any] = {}
        self.received: list[int] = []

    def __enter__(self) -> "SignalGuard":
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("SignalGuard needs the main thread")
        for sig in self.SIGNALS:
            self.saved[sig] = signal.getsignal(sig)
            signal.signal(sig, self._interrupt)
        return self

    def _interrupt(self, signum, frame) -> None:
        self.received.append(int(signum))
        raise KeyboardInterrupt(f"signal {signum}")

    def _ignore(self, signum, frame) -> None:
        self.received.append(int(signum))
        log(f"signal {signum} during the release of the VM: ignored until the release ends")

    def shield(self) -> None:
        for sig in self.saved:
            signal.signal(sig, self._ignore)

    def __exit__(self, *exc: Any) -> None:
        for sig, h in self.saved.items():
            signal.signal(sig, h)


def upload(sess: Any, local: Path, remote: str, *, part_bytes: int = UPLOAD_PART_BYTES) -> str:
    """One file, SHA-256 checked: whole when it fits in one part, else in parts reassembled on the VM with a check. The
    parts go one after another in this thread, so the watchdog's signal stops the upload between two commands."""
    local = Path(local)
    if local.stat().st_size <= part_bytes:
        return sess.upload_file_chunked(local, remote)
    tmp = Path(tempfile.mkdtemp(prefix="confbde_up_"))
    try:
        parts, full_sha = cc.split_file_chunks(local, tmp, chunk_bytes=int(part_bytes))
        remote_parts = [f"{remote}.part{i:04d}" for i in range(len(parts))]
        log(f"upload {local.name}: {local.stat().st_size / 2**20:.1f} MB in {len(parts)} parts")
        for p, r in zip(parts, remote_parts):
            sess.upload_file_chunked(p, r)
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
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def check_inputs(args: argparse.Namespace) -> dict[str, Any]:
    pack = Path(args.pack)
    for p in [*(pack / n for n in PACK_FILES), Path(args.base), TRAIN_SCRIPT]:
        if not Path(p).is_file():
            raise FileNotFoundError(f"missing input for the Colab run: {p}")
    base_sha = cc.sha256_file(args.base)
    if base_sha != BASE_SHA256:
        raise RuntimeError(f"{args.base}: SHA-256 {base_sha[:12]}..., not ranker B's {BASE_SHA256[:12]}...")
    audit_p = Path(args.audit)
    audit = json.loads(audit_p.read_text())
    if not audit.get("ok") or any(int(v) != 0 for v in audit.get("checks", {}).values()):
        raise RuntimeError(f"refusing: the leakage audit {audit_p} does not pass: {audit.get('checks')}")
    manifest_sha = cc.sha256_file(pack / "manifest.json")
    if audit.get("pack_manifest_sha256") != manifest_sha:
        raise RuntimeError(f"refusing: the leakage audit {audit_p} is of another pack (manifest {manifest_sha[:12]}...)")
    manifest = json.loads((pack / "manifest.json").read_text())
    for n, rec in manifest.get("files", {}).items():
        if cc.sha256_file(pack / n) != rec["sha256"]:
            raise RuntimeError(f"refusing: {pack / n} does not match the pack's manifest")
    if not manifest.get("leakage", {}).get("ok"):
        raise RuntimeError("refusing: the pack's own leakage record does not pass")
    return {"base_sha256": base_sha, "pack_manifest_sha256": manifest_sha, "counts": manifest.get("counts"), "leakage_checks": audit.get("checks")}


def run_plan(args: argparse.Namespace) -> dict[str, Any]:
    """0-CU dry run: never calls `colab`."""
    inputs = check_inputs(args)
    b = budget(args)
    mb = lambda p: round(Path(p).stat().st_size / 2**20, 1)  # noqa: E731
    cfg = Path(args.config) if args.config is not None else cc.session_config_path(args.session, Path(args.out))
    plan = {"mode": "plan", "session": args.session, "config_path": str(cfg), "gpus": list(GPUS), "budget": b, "inputs": inputs,
            "uploads_mb": {"train_pack": round(sum(mb(Path(args.pack) / n) for n in PACK_FILES), 1), "base.pt": mb(args.base)},
            "remote_cmd_planned": build_remote_cmd(args, b["job_timeout_planned_s"]),
            "downloads": list(DOWNLOADS) + [JOB_LOG], "local_out": str(args.out)}
    log(json.dumps(plan, indent=2, default=str))
    return plan


def _remote_state(sess: Any) -> dict[str, Any]:
    """status.json, the job's return code (None while it runs) and whether its pid is alive, in one command."""
    code = (
        "import json, os\n"
        f"st = {REMOTE_ROOT + '/out/status.json'!r}\n"
        f"rc = {JOB_PREFIX + '.rc'!r}\n"
        f"pid = {JOB_PREFIX + '.pid'!r}\n"
        "o = {'status': None, 'rc': None, 'alive': False}\n"
        "try:\n"
        "    o['status'] = json.load(open(st)) if os.path.isfile(st) else None\n"
        "except Exception as e:\n"
        "    o['status_error'] = repr(e)\n"
        "if os.path.isfile(rc):\n"
        "    t = open(rc).read().strip()\n"
        "    o['rc'] = int(t) if t.lstrip('-').isdigit() else t\n"
        "try:\n"
        "    os.kill(int(open(pid).read().strip()), 0)\n"
        "    o['alive'] = True\n"
        "except Exception:\n"
        "    o['alive'] = False\n"
        "print('@@STATE' + json.dumps(o))\n"
    )
    res = sess.exec_python(code, remote_timeout=60, local_timeout=90, check=False)
    txt = res.stdout or ""
    if "@@STATE" not in txt:
        return {"status": None, "rc": None, "alive": None, "error": (res.stderr or txt)[-300:]}
    return json.loads(txt.split("@@STATE", 1)[1].strip().splitlines()[0])


def _fetch(sess: Any, out_dir: Path, names, dl: Deadline, remote_dir: str = f"{REMOTE_ROOT}/out") -> list[str]:
    got = []
    for n in names:
        if dl.left() < DOWNLOAD_MIN_LEFT:
            log(f"download of {n} skipped: {dl.left():.0f} s to the deadline")
            continue
        res = sess.exec_python(f"import os\nprint('EXISTS' if os.path.isfile({remote_dir + '/' + n!r}) else 'MISSING')\n",
                               remote_timeout=60, local_timeout=90, check=False)
        if "EXISTS" in (res.stdout or ""):
            sess.download_file_chunked(f"{remote_dir}/{n}", out_dir / n)
            got.append(n)
    return got


def _setup_code() -> str:
    return (
        "import os\n"
        f"for d in ({REMOTE_ROOT!r}, '{REMOTE_ROOT}/code', '{REMOTE_ROOT}/train_pack'):\n"
        "    os.makedirs(d, exist_ok=True)\n"
        "import torch, numpy, pandas, pyarrow\n"
        "bf16 = torch.cuda.is_bf16_supported(including_emulation=False) if 'including_emulation' in torch.cuda.is_bf16_supported.__code__.co_varnames else torch.cuda.is_bf16_supported()\n"
        "print('ENV_OK', torch.__version__, torch.cuda.get_device_name(0), 'native_bf16', bf16, 'cpus', os.cpu_count(),\n"
        "      'gpu_mem_gb', round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))\n"
    )


def _kill_job(sess: Any) -> None:
    sess.exec_python("import subprocess\nsubprocess.run(['pkill', '-TERM', '-f', 'train_conformer_bde.py'])\nprint('KILLED')\n",
                     remote_timeout=60, local_timeout=90, check=False)


def run_train(args: argparse.Namespace, session_cls=None, *, clock=time.monotonic, kill=None) -> dict[str, Any]:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if any((out_dir / n).exists() for n in ("conf_best_ema.pt", "status.json", "colab_summary.json")):
        raise SystemExit(f"{out_dir} already holds a run: choose another --out")
    _LOG_FILE.append(open(out_dir / "launcher.log", "a"))
    plan = run_plan(args)
    session_cls = session_cls or cc.ColabSession
    summary: dict[str, Any] = {"plan": plan, "stopped_reason": None, "trainer_status": None}
    b = plan["budget"]
    sess = None
    error: BaseException | None = None
    try:
        with tempfile.TemporaryDirectory(prefix="confbde_stage_") as tmp_s, SignalGuard() as guard:
            tmp = Path(tmp_s)
            dl = Deadline(b["hard_deadline_after_start_s"], clock=clock, kill=kill)
            dl.arm()  # armed before anything slow: the tarballs, the allocation and every upload are bounded too
            try:
                code_tar = cc.build_code_tarball(tmp / "code.tar.gz", root=ROOT)
                pack_tar = _tar(Path(args.pack), PACK_FILES, tmp / "train_pack.tar.gz")
                sess = session_cls(args.session, out_dir, gpus=GPUS, ledger_path=out_dir / "cu_ledger.jsonl",
                                   ledger_extra={"experiment": "exp-w5-conformer-bde"}, log=log)
                if args.config is not None:
                    sess.config_path = Path(args.config)
                    sess.config_path.parent.mkdir(parents=True, exist_ok=True)
                with sess:  # ColabSession.__exit__ runs `colab stop -s <name>` on every path
                    try:
                        _run_on_vm(args, sess, dl, summary, out_dir, code_tar, pack_tar)
                    finally:
                        dl.disarm()
                        guard.shield()  # the release is not cut short by a signal
            finally:
                dl.disarm()
                guard.shield()
                summary["deadline_fired"] = dl.fired
                summary["signals_received"] = list(guard.received)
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
    if gpu != "L4":
        raise RuntimeError(f"allocated {gpu}, not an L4")
    log(f"allocated -s {args.session} on {gpu}; {dl.left():.0f} s to the hard deadline")
    log(sess.exec_python(_setup_code(), remote_timeout=300, local_timeout=360).stdout.strip())
    for local, remote in ((code_tar, f"{REMOTE_ROOT}/code.tar.gz"), (TRAIN_SCRIPT, f"{REMOTE_ROOT}/train_conformer_bde.py"),
                          (Path(args.base), f"{REMOTE_ROOT}/base.pt"), (pack_tar, f"{REMOTE_ROOT}/train_pack.tar.gz")):
        upload(sess, Path(local), remote)
    unpack = (
        "import tarfile\n"
        "for src, dst in (('code.tar.gz', 'code'), ('train_pack.tar.gz', 'train_pack')):\n"
        f"    with tarfile.open('{REMOTE_ROOT}/' + src, 'r:gz') as tf:\n"
        "        try:\n"
        f"            tf.extractall('{REMOTE_ROOT}/' + dst, filter='data')\n"
        "        except TypeError:\n"
        f"            tf.extractall('{REMOTE_ROOT}/' + dst)\n"
        "import os\n"
        f"assert os.path.isfile('{REMOTE_ROOT}/code/pipeline/isomer_rank/conformer_bde.py')\n"
        "print('UNPACK_OK')\n"
    )
    log(sess.exec_python(unpack, remote_timeout=600, local_timeout=660).stdout.strip())
    log(f"set-up done; {dl.left():.0f} s to the hard deadline")
    room = dl.left() - DOWNLOAD_RESERVE - POLL_GRACE
    t_job = int(min(cc.MAX_TIMEOUT_SECONDS, room))
    if t_job - TRAINER_STOP_MARGIN < MIN_JOB_SECONDS:
        summary["stopped_reason"] = f"deadline: {room:.0f} s left for the job"
        log(f"STOP: {summary['stopped_reason']}")
        return
    cmd = build_remote_cmd(args, t_job)
    summary["remote_cmd"] = cmd
    log(f"job (timeout {t_job} s): {cmd}")
    t_start = time.monotonic()
    sess.launch_detached(cmd, job_prefix=JOB_PREFIX)
    # the speed check: the trainer's projections in status.json; a job that ends first is noticed at once
    seen: set[str] = set()
    t_wait = time.monotonic()
    ended = None
    while time.monotonic() - t_wait < SPEED_WAIT_SECONDS and "speed" not in seen:
        time.sleep(20)
        stt = _remote_state(sess)
        st = stt.get("status") or {}
        if stt.get("rc") is not None or stt.get("alive") is False:
            ended = stt
            log(f"the job ended during the speed wait: rc={stt.get('rc')} alive={stt.get('alive')} trainer status={st.get('status')} reason={st.get('reason')}")
            break
        for key in ("speed_cache", "speed"):
            if key in st and key not in seen:
                seen.add(key)
                proj = session_projection(dl.t0, dl.clock(), st[key], float(args.max_session_hours) * 3600.0)
                summary[key] = {"trainer": st[key], "session": proj}
                log(f"SPEED ({key}): trainer {json.dumps(st[key])}; projected session {proj['projected_session_s'] / 60:.1f} min, "
                    f"{proj['projected_session_cu_at_2_73']} CU at 2.73 CU/h, end {proj['projected_end_utc']} (limit {proj['limit_s'] / 60:.0f} min)")
                if proj["over_limit"] or st[key].get("action") == "stop":
                    summary["stopped_reason"] = f"speed projection ({key}): {proj}"
                    log("STOP: the projected session passes the limit; stopping the job")
                    _kill_job(sess)
                    time.sleep(10)
                    _fetch(sess, out_dir, DOWNLOADS, dl)
                    _fetch(sess, out_dir, [JOB_LOG], dl, remote_dir=REMOTE_ROOT)
                    return
    if ended is None and "speed" not in seen:
        log("WARNING: no training speed projection within the wait; the job's own time limit still applies")
    if ended is None:
        left = max(60, int(t_job - (time.monotonic() - t_start)))
        try:
            summary["poll"] = sess.poll_remote_job(job_prefix=JOB_PREFIX, timeout_seconds=min(left, cc.MAX_TIMEOUT_SECONDS),
                                                   stall_timeout_seconds=900, poll_interval_seconds=30, deadline_grace_seconds=POLL_GRACE)
        except KeyboardInterrupt:
            raise
        except BaseException as e:  # noqa: BLE001 - keep what the failed job left before the VM goes
            summary["poll_error"] = repr(e)
    end = _remote_state(sess)
    summary["job_rc"] = end.get("rc")
    summary["trainer_status"] = (end.get("status") or {}).get("status")
    summary["trainer_reason"] = (end.get("status") or {}).get("reason")
    log(f"job ended: rc={end.get('rc')} trainer status={summary['trainer_status']} reason={summary['trainer_reason']}")
    if end.get("rc") is None and end.get("alive"):
        _kill_job(sess)
    _fetch(sess, out_dir, DOWNLOADS, dl)
    _fetch(sess, out_dir, [JOB_LOG], dl, remote_dir=REMOTE_ROOT)


def _after_release(args: argparse.Namespace, out_dir: Path, summary: dict[str, Any]) -> None:
    best = out_dir / "conf_best_ema.pt"
    local_status = out_dir / "status.json"
    if local_status.is_file():
        st = json.loads(local_status.read_text())
        summary["trainer_status"] = st.get("status")
        summary["trainer_reason"] = st.get("reason")
        summary["trainer_best"] = st.get("best")
    if best.is_file():
        try:
            from pipeline.isomer_rank import conformer_bde as C
            from pipeline.isomer_rank.model import PairModel
            base, _ = PairModel.load(args.base, "cpu")
            branch, meta = C.load_checkpoint(best, base_sha256=cc.sha256_file(args.base), base_structure_digest=C.structure_digest(base.structure_encoder))
            rec = json.loads((out_dir / "conf_best_ema.record.json").read_text())
            summary["best"] = {"path": str(best), "sha256": cc.sha256_file(best), "bytes": best.stat().st_size, "step": rec.get("step"),
                               "record_sha256_matches": rec.get("sha256") == cc.sha256_file(best), "health_ok": rec["health"]["ok"],
                               "below_threshold": rec["health"]["below_threshold"], "validation_gain": rec["validation"]["gain"],
                               "std_ratio": rec["validation"]["std_ratio"]}
        except Exception as e:  # noqa: BLE001
            summary["best"] = {"path": str(best), "error": repr(e)}
    ok = summary.get("trainer_status") == "finished" and isinstance(summary.get("best"), dict) and summary["best"].get("health_ok") is True \
        and summary["best"].get("record_sha256_matches") is True and summary.get("error") is None and summary.get("stopped_reason") is None
    summary["run_ok"] = bool(ok)
    (out_dir / "colab_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    log(f"done: run_ok={ok} trainer_status={summary.get('trainer_status')} stopped={summary.get('stopped_reason')} "
        f"spent_cu={summary.get('spent_cu')} best={summary.get('best')}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Colab launcher of the conformer residual (plan: 0 CU; train: the coordinator only).")
    ap.add_argument("--mode", choices=("plan", "train"), default="plan")
    ap.add_argument("-s", "--session", default="conf-bde-w5")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--max-session-hours", type=float, default=HARD_CAP_HOURS)
    ap.add_argument("--expected-job-minutes", type=float, default=25.0)
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--audit", type=Path, default=HERE / "leakage_audit.json")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=28)
    ap.add_argument("--spec-batch", type=int, default=256)
    ap.add_argument("--expected-step-s", type=float, default=0.03)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "plan":
        run_plan(args)
        return 0
    s = run_train(args)
    return 0 if s.get("run_ok") else 3


if __name__ == "__main__":
    raise SystemExit(main())
