"""Colab launcher of #14a (exp-w5-timstof-ssl), on pipeline/colab_client.py. One stage per session.

Only the swarm's coordinator runs `--mode train`, after the reviewer's pre-run PASS. `--mode plan` never calls `colab`:
it checks the inputs (SHA-256 against the packs' manifests and the leakage audit), prints the budget, the uploads and
the exact remote command.

Sessions (each under 2 hours; L4 only, see "GPU" below):
  --stage a              Stage A: ranker B + DreaMS's SSL heads + pack A        -> stage_a_best_ema.pt (and last)
  --stage b --arm b0     Stage B on ranker B itself (the control)  + pack B     -> stage_b_b0_best_ema.pt (and last)
  --stage b --arm ssl    Stage B on Stage A's best EMA             + pack B     -> stage_b_ssl_best_ema.pt (and last)
Stage A and the b0 arm do not depend on each other (two sessions at once, the swarm's cap); the ssl arm needs Stage A's
checkpoint. Both stages do not fit one session under 2 hours (uploads about 0.7 + 1.4 GB at 1.2 to 2.1 MB/s, two
training jobs of up to 55 minutes each, the downloads): see the README's GPU plan.

Safety (the coordinator's list of 3 December 2026, after the reviewer blocked exp-w5-prepool-multispec):
  * the deadline: a watchdog thread sends SIGTERM to this process at the session limit less the release reserve; the
    launcher installs its own handlers for SIGINT, SIGTERM and SIGHUP (so a launcher started with SIGINT ignored, as a
    background job of a non-interactive shell is, still stops), each raising `Interrupted`; ColabSession's exit runs
    `colab stop -s <name>` on every path; during the release the three signals are logged and ignored;
  * every transfer is bounded by the deadline: an upload or a download starts only when its worst-case time at the
    slowest measured rate (1.2 MB/s, with a margin) fits before the deadline; downloads go best checkpoint first, then
    the records and logs, then the last checkpoint;
  * the speed check: the launcher waits for the trainer's SPEED_PROJECTION in status.json, and while it waits it also
    reads the job's return-code file and whether its process is alive, so a crashed trainer ends the wait at once; it
    prints the projected end of the session and its compute units at 2.73 CU per hour, and kills the job and releases
    the VM when the projection passes the limit;
  * remote commands run under `timeout -k 30 <s>` with s <= 3,300; the trainer's own clock stops 300 s earlier;
  * no resume state is written (the trainer saves only the best and the last EMA and their records);
  * a failed health gate is a non-zero exit of the trainer with status `failed_health` and its files kept; the
    launcher downloads what exists and exits non-zero;
  * the launcher's own log goes to `<out>/launcher.log` as well as standard output: start it with its output sent to a
    file, never to a pipe (README, "Exact commands").

GPU: L4 only (`GPUS`); the trainer refuses a GPU without native bfloat16 (`torch.cuda.is_bf16_supported(
including_emulation=False)`). A T4 is not a fallback here: it has no native bfloat16, and a float16 path with a
gradient scaler is not built or tested for this 96M-parameter encoder; at a T4's speed the planned steps would not fit
the job's timeout either.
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

EXP = "track3_timstof_ssl"
HERE = Path(__file__).resolve().parent
TRAIN_SCRIPT = HERE / "train_timstof_ssl.py"
DEFAULT_BASE = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best_ema.pt"
BASE_SHA256 = "6aa0d7ef2b46"
DEFAULT_HEADS = OUT / EXP / "dreams" / "dreams_ssl_heads.pt"
DEFAULT_PACK = {"a": OUT / EXP / "pack_a", "b": OUT / EXP / "pack_b"}
REMOTE_ROOT = "/content/tssl"
GPUS = ("L4",)
COST_CU_PER_HOUR = 2.73  # the brief's rate (colab_client's own table says 2.33 for an L4)
HARD_CAP_HOURS = 2.0
SLOW_MB_PER_S = 1.2  # the slowest transfer rate measured by the sibling runs
TRANSFER_MARGIN = 1.3
RELEASE_RESERVE = 300  # colab stop (<= 180) + the usage and sessions audits (<= 60 each)
KILL_GRACE = 30
POLL_GRACE = 180
TRAINER_STOP_MARGIN = 300
MIN_TRAIN_SECONDS = 1200
SPEED_WAIT_SECONDS = 1500  # featurising and the structure cache come before the first steps
FILES = {"a": ("unl_meta.parquet", "unl_mz.npy", "unl_int.npy", "rep_meta.parquet", "rep_mz.npy", "rep_int.npy", "manifest.json"),
         "b": ("items.parquet", "peaks_mz.npy", "peaks_int.npy", "pools.npy", "val_spectra.parquet", "val_mz.npy", "val_int.npy",
               "val_cands.npy", "fp_off.npy", "fp_idx.npy", "fp_cnt.npy", "manifest.json")}
LOGS = ("status.json", "train_log.jsonl")
JOB = "train_job"


class Interrupted(Exception):
    """A signal (the deadline's SIGTERM, or SIGINT / SIGHUP from outside) asked for a clean stop."""


_LOG_FILE: Path | None = None


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if _LOG_FILE is not None:
        with open(_LOG_FILE, "a") as f:
            f.write(line + "\n")


def stage_name(args) -> str:
    return "stage_a" if args.stage == "a" else f"stage_b_{args.arm}"


def downloads(args) -> list[str]:
    s = stage_name(args)
    return [f"{s}_best_ema.pt", f"{s}_best_ema.record.json", *LOGS, f"{s}_last_ema.record.json", f"{s}_last_ema.pt"]


def transfer_seconds(n_bytes: int) -> float:
    return n_bytes / (SLOW_MB_PER_S * 1e6) * TRANSFER_MARGIN + 30.0


def train_cmd(args, timeout_s: int) -> str:
    t = cc.validate_timeout_seconds(int(timeout_s))
    max_train = t - TRAINER_STOP_MARGIN
    if max_train < MIN_TRAIN_SECONDS:
        raise ValueError(f"a job timeout of {t} s leaves {max_train} s of training (< {MIN_TRAIN_SECONDS})")
    py = ["python3", "-u", f"{REMOTE_ROOT}/train_timstof_ssl.py", "stage_a" if args.stage == "a" else "stage_b",
          "--pack", f"{REMOTE_ROOT}/pack", "--out", f"{REMOTE_ROOT}/out", "--device", "cuda", "--max-train-seconds", str(max_train),
          "--steps", str(args.steps), "--batch", str(args.batch), "--lr-enc", str(args.lr_enc), "--lr-tables", str(args.lr_tables),
          "--warmup", str(args.warmup), "--val-every", str(args.val_every), "--seed", str(args.seed), "--small-mult", str(args.small_mult)]
    if args.stage == "a":
        py += ["--base", f"{REMOTE_ROOT}/base.pt", "--dreams", f"{REMOTE_ROOT}/dreams_ssl_heads.pt", "--lr-heads", str(args.lr_heads)]
    else:
        py += ["--arm", args.arm, "--start", f"{REMOTE_ROOT}/start.pt"]
        if args.arm == "b0":  # the start is ranker B itself: also its reference reading and the movement from it
            py += ["--base", f"{REMOTE_ROOT}/start.pt"]
    return (f"cd {REMOTE_ROOT} && PYTHONPATH={REMOTE_ROOT}/code TSSL_CODE_ROOT={REMOTE_ROOT}/code "
            f"timeout -k {KILL_GRACE} {t} " + " ".join(shlex.quote(x) for x in py))


def uploads(args) -> list[tuple[Path, str]]:
    up: list[tuple[Path, str]] = [(TRAIN_SCRIPT, f"{REMOTE_ROOT}/train_timstof_ssl.py")]
    if args.stage == "a":
        up += [(Path(args.base), f"{REMOTE_ROOT}/base.pt"), (Path(args.heads), f"{REMOTE_ROOT}/dreams_ssl_heads.pt")]
    else:
        up += [(Path(args.start if args.arm == "ssl" else args.base), f"{REMOTE_ROOT}/start.pt")]
    return up


def budget(args, upload_bytes: int, download_bytes: int) -> dict[str, Any]:
    hours = float(args.max_session_hours)
    if not 0 < hours <= HARD_CAP_HOURS:
        raise RuntimeError(f"--max-session-hours must be in (0, {HARD_CAP_HOURS}]")
    limit_s = hours * 3600.0
    work_s = limit_s - RELEASE_RESERVE
    up_worst = transfer_seconds(upload_bytes)
    dl_worst = transfer_seconds(download_bytes)
    alloc = 360.0
    room = work_s - alloc - up_worst - 120 - dl_worst - POLL_GRACE
    job_timeout = int(min(cc.MAX_TIMEOUT_SECONDS, room))
    up_exp = upload_bytes / 1.6e6
    dl_exp = download_bytes / 1.6e6
    expected = 180 + up_exp + 120 + float(args.expected_job_minutes) * 60 + dl_exp + RELEASE_RESERVE / 2
    if job_timeout - TRAINER_STOP_MARGIN < MIN_TRAIN_SECONDS:
        raise RuntimeError(f"--max-session-hours {hours} leaves no room for training ({job_timeout} s job)")
    return {"gpu": "L4", "fallback_gpus": [], "cu_per_hour": COST_CU_PER_HOUR, "session_limit_hours": hours,
            "session_limit_cu": round(hours * COST_CU_PER_HOUR, 2), "hard_deadline_after_start_s": round(work_s, 1),
            "upload_mb": round(upload_bytes / 1e6, 1), "download_mb": round(download_bytes / 1e6, 1),
            "upload_worst_s": round(up_worst), "download_worst_s": round(dl_worst), "job_timeout_s_planned": job_timeout,
            "trainer_max_train_seconds_planned": job_timeout - TRAINER_STOP_MARGIN,
            "expected_session_minutes": round(expected / 60, 1), "expected_cu": round(expected / 3600 * COST_CU_PER_HOUR, 2),
            "worst_case_cu": round(hours * COST_CU_PER_HOUR, 2),
            "worst_case_rule": "the watchdog stops the work at the limit less the release reserve; the release fits in the reserve"}


def check_inputs(args) -> dict[str, Any]:
    pack = Path(args.pack or DEFAULT_PACK[args.stage])
    man = json.loads((pack / "manifest.json").read_text())
    for n in FILES[args.stage]:
        if n == "manifest.json":
            continue
        rec = man["files"][n]
        if cc.sha256_file(pack / n) != rec["sha256"]:
            raise RuntimeError(f"refusing: {pack / n} does not match its manifest")
    audit = json.loads((HERE / "leakage_audit.json").read_text())
    if not audit.get("ok") or any(int(v) != 0 for v in audit.get("checks", {}).values()):
        raise RuntimeError(f"refusing: the leakage audit does not pass: {audit.get('checks')}")
    if audit.get("pack_manifests", {}).get(pack.name) != cc.sha256_file(pack / "manifest.json"):
        raise RuntimeError(f"refusing: {pack}/manifest.json is not the one the leakage audit checked")
    base_sha = cc.sha256_file(args.base)
    if not base_sha.startswith(BASE_SHA256):
        raise RuntimeError(f"{args.base}: not ranker B ({base_sha[:12]}...)")
    out = {"pack": str(pack), "pack_manifest_sha256": cc.sha256_file(pack / "manifest.json"), "pack_stats": man.get("stats"),
           "base_sha256": base_sha}
    if args.stage == "a":
        out["heads_sha256"] = cc.sha256_file(args.heads)
    if args.stage == "b" and args.arm == "ssl":
        import torch
        ck = torch.load(args.start, map_location="cpu", weights_only=True)
        ex = ck.get("extra") or {}
        if ex.get("stage") != "stage_a" or not (ex.get("health") or {}).get("ok") or (ex.get("provenance") or {}).get("base_sha256") != base_sha:
            raise RuntimeError(f"refusing: {args.start} is not a healthy Stage A checkpoint of ranker B")
        out["start_sha256"] = cc.sha256_file(args.start)
    return out


def run_plan(args) -> dict[str, Any]:
    """0 CU: never calls `colab`."""
    inp = check_inputs(args)
    pack = Path(inp["pack"])
    up_bytes = sum((pack / n).stat().st_size for n in FILES[args.stage]) + sum(p.stat().st_size for p, _ in uploads(args)) + 15_000_000
    dl_bytes = 2 * 420_000_000 + 5_000_000
    b = budget(args, up_bytes, dl_bytes)
    plan = {"mode": "plan", "stage": stage_name(args), "session": args.session, "config": str(args.config), "gpus": list(GPUS), "budget": b,
            "inputs": inp, "uploads": [str(p) for p, _ in uploads(args)] + [str(pack / n) for n in FILES[args.stage]],
            "remote_train_cmd_planned": train_cmd(args, b["job_timeout_s_planned"]), "downloads": downloads(args), "local_out": str(args.out)}
    print(json.dumps(plan, indent=2, default=str))
    return plan


class Deadline:
    """The session's hard deadline and a one-shot watchdog thread that sends SIGTERM to this process when it passes."""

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
        log("DEADLINE: the session limit is near; stopping the work to release the VM")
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
    """SIGINT, SIGTERM and SIGHUP raise `Interrupted` while the work runs (installed explicitly, whatever the inherited
    dispositions); `shield()` makes them log-and-ignore during the release; the previous handlers come back on exit."""

    SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)

    def __init__(self) -> None:
        self.saved: dict[int, Any] = {}
        self.received: list[int] = []

    def __enter__(self) -> "SignalGuard":
        for sig in self.SIGNALS:
            self.saved[sig] = signal.getsignal(sig)
            signal.signal(sig, self._interrupt)
        return self

    def _interrupt(self, signum, frame) -> None:
        self.received.append(int(signum))
        raise Interrupted(f"signal {signum}")

    def _ignore(self, signum, frame) -> None:
        self.received.append(int(signum))
        log(f"signal {signum} during the release of the VM: ignored until the release ends")

    def shield(self) -> None:
        for sig in self.SIGNALS:
            signal.signal(sig, self._ignore)

    def __exit__(self, *exc: Any) -> None:
        for sig, h in self.saved.items():
            signal.signal(sig, h if h is not None else signal.SIG_DFL)


def _tar(src_dir: Path, names, dst: Path) -> Path:
    with tarfile.open(dst, "w") as tf:  # npy and parquet barely compress
        for n in names:
            tf.add(src_dir / n, arcname=n)
    return dst


def _remote_text(sess, path: str) -> str | None:
    res = sess.exec_python(f"import os\np={path!r}\nprint('@@' + (open(p).read() if os.path.isfile(p) else 'MISSING@@'))\n",
                           remote_timeout=60, local_timeout=90, check=False)
    txt = res.stdout or ""
    if "@@" not in txt or "MISSING@@" in txt:
        return None
    return txt.split("@@", 1)[1]


def job_state(sess) -> dict[str, Any]:
    """The detached job's return code (None while it runs) and whether its process is alive."""
    code = (f"import os\nrc_p = {REMOTE_ROOT + '/' + JOB + '.rc'!r}\npid_p = {REMOTE_ROOT + '/' + JOB + '.pid'!r}\n"
            "rc = open(rc_p).read().strip() if os.path.isfile(rc_p) else ''\nalive = False\n"
            "try:\n    os.kill(int(open(pid_p).read().strip()), 0)\n    alive = True\nexcept Exception:\n    alive = False\n"
            "print('JOBSTATE', rc or 'none', int(alive))\n")
    res = sess.exec_python(code, remote_timeout=60, local_timeout=90, check=False)
    for ln in (res.stdout or "").splitlines():
        if ln.startswith("JOBSTATE"):
            _, rc, alive = ln.split()
            return {"rc": None if rc == "none" else int(rc), "alive": alive == "1"}
    return {"rc": None, "alive": None}


def wait_for_speed(sess, *, clock=None, sleep=None, wait_s: float = SPEED_WAIT_SECONDS, poll_s: float = 30.0) -> tuple[dict | None, dict]:
    """Waits for the trainer's projection; returns at once when the job ended (its rc written) or its process died."""
    clock = clock or time.monotonic
    sleep = sleep or time.sleep
    t0 = clock()
    st: dict[str, Any] = {}
    while clock() - t0 < wait_s:
        sleep(poll_s)
        txt = _remote_text(sess, f"{REMOTE_ROOT}/out/status.json")
        st = json.loads(txt) if txt else {}
        if st.get("speed"):
            return st["speed"], {"status": st.get("status")}
        js = job_state(sess)
        if js["rc"] is not None or js["alive"] is False:
            return None, {"job_ended": js, "status": st.get("status")}
    return None, {"timeout": True, "status": st.get("status")}


def session_projection(t0: float, now: float, speed: dict[str, Any], limit_s: float, download_bytes: int) -> dict[str, Any]:
    steps = float(speed["steps"])
    left_train = max(0.0, (steps - float(speed["timed_steps"]) - 20) * float(speed["seconds_per_step"]))
    total = (now - t0) + left_train + transfer_seconds(download_bytes) * 0.8 + RELEASE_RESERVE
    return {"projected_session_s": round(total, 1), "projected_session_cu": round(total / 3600 * COST_CU_PER_HOUR, 2),
            "projected_end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + total - (now - t0))),
            "limit_s": limit_s, "over_limit": bool(total > limit_s)}


def fetch_bounded(sess, dl: Deadline, out_dir: Path, names: list[str], remote_dir: str) -> dict[str, Any]:
    """Each file in order, when it exists and its worst-case time fits before the deadline."""
    got, skipped = [], {}
    for n in names:
        res = sess.exec_python(f"import os\np = {remote_dir + '/' + n!r}\nprint('SIZE', os.path.getsize(p) if os.path.isfile(p) else -1)\n",
                               remote_timeout=60, local_timeout=90, check=False)
        size = next((int(ln.split()[1]) for ln in (res.stdout or "").splitlines() if ln.startswith("SIZE")), -1)
        if size < 0:
            skipped[n] = "missing"
            continue
        if transfer_seconds(size) > dl.left():
            skipped[n] = f"would not fit before the deadline ({size / 1e6:.0f} MB, {dl.left():.0f} s left)"
            log(f"skip {n}: {skipped[n]}")
            continue
        sess.download_file_chunked(f"{remote_dir}/{n}", out_dir / n)
        got.append(n)
    return {"downloaded": got, "skipped": skipped}


def run_train(args, session_cls=None, *, clock=time.monotonic, kill=None) -> dict[str, Any]:
    global _LOG_FILE
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    _LOG_FILE = out_dir / "launcher.log"
    plan = run_plan(args)
    if any((out_dir / n).exists() for n in downloads(args) if n.endswith(".pt")):
        raise SystemExit(f"{out_dir} already holds a checkpoint: choose another --out")
    session_cls = session_cls or cc.ColabSession
    summary: dict[str, Any] = {"plan": plan, "stopped_reason": None, "trainer_status": None}
    b = plan["budget"]
    sess = None
    error: BaseException | None = None
    try:
        with tempfile.TemporaryDirectory(prefix="tssl_stage_") as tmp_s, SignalGuard() as guard:
            tmp = Path(tmp_s)
            code_tar = cc.build_code_tarball(tmp / "code.tar.gz", root=ROOT)
            pack = Path(plan["inputs"]["pack"])
            pack_tar = _tar(pack, FILES[args.stage], tmp / "pack.tar")
            dl = Deadline(b["hard_deadline_after_start_s"], clock=clock, kill=kill)
            sess = session_cls(args.session, out_dir, gpus=GPUS, ledger_path=out_dir / "cu_ledger.jsonl",
                               ledger_extra={"experiment": "exp-w5-timstof-ssl", "stage": stage_name(args)})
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
                        guard.shield()
            finally:
                dl.disarm()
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
    if summary.get("trainer_status") not in ("done",):
        raise SystemExit(f"the run did not finish cleanly: trainer status {summary.get('trainer_status')}, stop {summary.get('stopped_reason')}")
    return summary


def _upload(sess, dl: Deadline, local: Path, remote: str) -> None:
    need = transfer_seconds(local.stat().st_size)
    if need > dl.left():
        raise Interrupted(f"upload of {local.name} ({local.stat().st_size / 1e6:.0f} MB) would not fit before the deadline")
    sess.upload_file_chunked(local, remote)


def _run_on_vm(args, sess, dl: Deadline, summary: dict[str, Any], out_dir: Path, code_tar: Path, pack_tar: Path) -> None:
    log(f"allocated -s {args.session} on {getattr(sess, 'allocated_gpu', '?')}; {dl.left():.0f} s to the hard deadline")
    setup = ("import os\n" f"for d in ({REMOTE_ROOT!r}, '{REMOTE_ROOT}/code', '{REMOTE_ROOT}/pack', '{REMOTE_ROOT}/out'):\n"
             "    os.makedirs(d, exist_ok=True)\nimport torch, numpy, pandas, pyarrow\n"
             "print('ENV_OK', torch.__version__, torch.cuda.get_device_name(0), 'bf16_native', torch.cuda.is_bf16_supported(including_emulation=False))\n")
    env = sess.exec_python(setup, remote_timeout=300, local_timeout=360).stdout.strip()
    log(env)
    summary["vm_env"] = env
    if "bf16_native True" not in env:
        summary["stopped_reason"] = "the VM's GPU has no native bfloat16"
        return
    for local, remote in [(code_tar, f"{REMOTE_ROOT}/code.tar.gz"), *uploads(args), (pack_tar, f"{REMOTE_ROOT}/pack.tar")]:
        _upload(sess, dl, Path(local), remote)
    unpack = ("import tarfile\n"
              f"for src, dst in (('code.tar.gz', 'code'), ('pack.tar', 'pack')):\n"
              f"    with tarfile.open('{REMOTE_ROOT}/' + src) as tf:\n"
              f"        tf.extractall('{REMOTE_ROOT}/' + dst, filter='data')\n"
              "print('UNPACK_OK')\n")
    log(sess.exec_python(unpack, remote_timeout=600, local_timeout=660).stdout.strip())
    room = dl.left() - transfer_seconds(2 * 420_000_000) - POLL_GRACE
    t_job = int(min(cc.MAX_TIMEOUT_SECONDS, room))
    if t_job - TRAINER_STOP_MARGIN < MIN_TRAIN_SECONDS:
        summary["stopped_reason"] = f"deadline: {room:.0f} s left for the job"
        log(f"STOP: {summary['stopped_reason']}")
        return
    cmd = train_cmd(args, t_job)
    summary["remote_train_cmd"] = cmd
    log(f"train (timeout {t_job} s): {cmd}")
    sess.launch_detached(cmd, job_prefix=f"{REMOTE_ROOT}/{JOB}")
    t_launch = time.monotonic()
    speed, why = wait_for_speed(sess)
    if speed is not None:
        limit = float(args.max_session_hours) * 3600.0
        proj = session_projection(dl.t0, dl.clock(), speed, limit, 2 * 420_000_000)
        summary["speed"] = {"trainer": speed, "session": proj}
        log(f"SPEED: {speed['seconds_per_step']} s per step; trainer action: {speed.get('action')}; projected session "
            f"{proj['projected_session_s'] / 60:.1f} min, {proj['projected_session_cu']} CU at {COST_CU_PER_HOUR} CU/h, end {proj['projected_end_utc']}")
        if proj["over_limit"] or speed.get("action") == "stop":
            summary["stopped_reason"] = f"speed projection: {proj}"
            log("STOP: the projected session passes the limit; killing the job")
            sess.exec_python("import subprocess\nsubprocess.run(['pkill', '-f', 'train_timstof_ssl.py'])\nprint('KILLED')\n",
                             remote_timeout=60, local_timeout=90, check=False)
            summary["fetch"] = fetch_bounded(sess, dl, out_dir, list(LOGS), f"{REMOTE_ROOT}/out")
            return
    else:
        summary["speed_wait"] = why
        log(f"no speed projection: {why}")
        if why.get("job_ended"):
            summary["stopped_reason"] = f"the trainer ended before its speed check: {why}"
            summary["fetch"] = fetch_bounded(sess, dl, out_dir, list(LOGS), f"{REMOTE_ROOT}/out")
            summary["fetch_job_log"] = fetch_bounded(sess, dl, out_dir, [f"{JOB}.log"], REMOTE_ROOT)
            return
    left = max(60, int(t_job - (time.monotonic() - t_launch)))
    try:
        summary["train_poll"] = sess.poll_remote_job(job_prefix=f"{REMOTE_ROOT}/{JOB}", timeout_seconds=min(left, cc.MAX_TIMEOUT_SECONDS),
                                                     stall_timeout_seconds=900, poll_interval_seconds=30, deadline_grace_seconds=POLL_GRACE)
    except Interrupted:
        raise
    except Exception as e:  # noqa: BLE001 - a failed job: keep what it left
        summary["train_error"] = repr(e)[-2000:]
    summary["fetch"] = fetch_bounded(sess, dl, out_dir, downloads(args), f"{REMOTE_ROOT}/out")
    summary["fetch_job_log"] = fetch_bounded(sess, dl, out_dir, [f"{JOB}.log"], REMOTE_ROOT)


def _after_release(args, out_dir: Path, summary: dict[str, Any]) -> None:
    st_p = out_dir / "status.json"
    if st_p.is_file():
        st = json.loads(st_p.read_text())
        summary["trainer_status"] = st.get("status")
        summary["trainer_best"] = st.get("best")
    best = out_dir / f"{stage_name(args)}_best_ema.pt"
    if best.is_file():
        try:
            from pipeline.isomer_rank import timstof_ssl as T
            model, meta = T.load_ranker(best)
            rec = json.loads(best.with_suffix(".record.json").read_text())
            summary["best"] = {"path": str(best), "sha256": cc.sha256_file(best), "bytes": best.stat().st_size,
                               "attention_mask_mode": model.attention_mask_mode, "health_ok": rec.get("ok"),
                               "modules_below_1pct": rec.get("modules_below_1pct"), "step": rec.get("step"), "validation": rec.get("validation")}
        except Exception as e:  # noqa: BLE001
            summary["best"] = {"path": str(best), "error": repr(e)}
    (out_dir / "colab_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    log(f"done: trainer {summary.get('trainer_status')}; stop {summary.get('stopped_reason')}; spent {summary.get('spent_cu')} CU; best {summary.get('best')}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Colab launcher of #14a (plan: 0 CU; train: the coordinator only).")
    ap.add_argument("--mode", choices=("plan", "train"), default="plan")
    ap.add_argument("--stage", choices=("a", "b"), required=True)
    ap.add_argument("--arm", choices=("ssl", "b0"), default=None)
    ap.add_argument("-s", "--session", default=None)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--max-session-hours", type=float, default=HARD_CAP_HOURS)
    ap.add_argument("--expected-job-minutes", type=float, default=50.0)
    ap.add_argument("--pack", type=Path, default=None)
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--heads", type=Path, default=DEFAULT_HEADS)
    ap.add_argument("--start", type=Path, default=OUT / EXP / "colab_a" / "stage_a_best_ema.pt")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr-enc", type=float, default=None)
    ap.add_argument("--lr-tables", type=float, default=1e-4)
    ap.add_argument("--lr-heads", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--small-mult", type=float, default=None, help="the peak MLP's and the final norm's rate over lr_enc (Stage A 10, Stage B 30)")
    ap.add_argument("--val-every", type=int, default=900)
    ap.add_argument("--seed", type=int, default=1403)
    return ap


DEFAULTS = {"a": {"steps": 4500, "lr_enc": 3e-5, "warmup": 500, "small_mult": 10.0, "session": "tssl-a", "out": "colab_a"},
            "b": {"steps": 4500, "lr_enc": 1.41421e-5, "warmup": 300, "small_mult": 30.0, "session": "tssl-b", "out": "colab_b"}}


def resolve(args) -> argparse.Namespace:
    d = DEFAULTS[args.stage]
    if args.stage == "b" and args.arm is None:
        raise SystemExit("--stage b needs --arm ssl or --arm b0")
    if args.stage == "a" and args.arm is not None:
        raise SystemExit("--arm belongs to --stage b")
    suffix = "" if args.stage == "a" else f"_{args.arm}"
    args.steps = args.steps or d["steps"]
    args.lr_enc = args.lr_enc or d["lr_enc"]
    args.warmup = args.warmup if args.warmup is not None else d["warmup"]
    args.small_mult = args.small_mult if args.small_mult is not None else d["small_mult"]
    args.session = args.session or (d["session"] + suffix.replace("_", "-"))
    args.out = Path(args.out) if args.out else OUT / EXP / (d["out"] + suffix)
    args.pack = Path(args.pack) if args.pack else DEFAULT_PACK[args.stage]
    if args.config is None:
        args.config = cc.session_config_path(args.session, args.out)
    return args


def main(argv: list[str] | None = None) -> int:
    args = resolve(build_parser().parse_args(argv))
    if args.mode == "plan":
        run_plan(args)
    else:
        run_train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
