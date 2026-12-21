"""Hardened 1x L4 Colab launcher for Wave 15 MA-1A-Probe (VRAM/throughput) and MA-1A-Lite (2,400-step training).

NOT TO BE RUN WITHOUT the pre-GPU reviewer PASS: a real run needs BOTH `--confirm-gpu-spend` and
`--reviewer-pass-record <existing file>`; otherwise only `--dry-run` (0 CU: validates guards, builds the code tarball,
prints the plan) is allowed.

Invariants (tested in `pipeline/tests/test_w15_ma1a_lite.py`):
  - `gpu="L4"` and NO fallback GPU (`plan["gpus"] == ["L4"]`; never the default `("L4", "A100", "T4")`).
  - Named sessions `w15-ma1a-probe` / `w15-ma1a-lite`; `colab stop -s <name>` always runs in `finally`
    (`pipeline.colab_job.run_colab_job` -> `force_stop_session`).
  - Static packs `mass-spec-w13-unified-timstof-pack` + `mass-spec-w14-t25-iceberg-alkali-pack` are private Kaggle
    datasets and a stock Colab VM has no Kaggle credentials, so by default no pull is tried (`--try-kaggle-pull` tries
    it first): every file listed in the local `INSTALLED.json` is chunk-uploaded from the installed pack and SHA-256
    checked. `--real-only` sends only the W13 pack.
  - `remote_setup_script`: unpack, pip-install missing rdkit / numba / pyarrow, assert the tokenizer's numba JIT.
  - Allocation-to-stop bound (`segment_budget`): seconds left = (cap - ledger CU - 0.002) / 2.73 CU/h. They cover the
    startup (allocation, uploads, setup, until `launch_detached`), the job timeout, the poll's 180 s grace and 120 s
    of downloads and stop. A `StartupDeadline` wrapped around the session's `colab` commands cuts each command's
    timeout to the startup time left and raises `StartupDeadlineExceeded` once it is gone: no training starts, the
    VM is stopped, the launcher exits 7 (stop and report; never a new session folder to get round a cap).
  - `--checkpoint-sync-interval-seconds 1800`; Lite segment timeout `14,400 s` (4 h), trainer wall stop 600 s
    earlier; Probe timeout `600 s` (trainer stops at 540 s).
  - Probe (cap 1.5 CU): 25 steps, forced `V=4`, `K=8`, 64 peaks/view, drawn from the 256 heaviest allowed molecules
    that really have 4 views; exit 4 if peak VRAM >= 20 GB; exit 0 only when all 25 steps ran (else exit 5).
  - Every real launch needs the local 0-CU `data_check.json` written by `train_multiview --check-data-only` for the
    SAME sampler configuration (`train_multiview.data_check_config` of the exact remote arguments), simulable mask and
    banned file, and a JSON reviewer pass record naming the full current HEAD SHA with PASS from Fable and Astra.
  - Lite (cap 12.0 CU cumulative): 2,400 steps, optional `--real-only`. Recovery: `--resume-from <resume_state.pt>`
    uploads the last synced resume state and passes `--resume`; the segment timeout shrinks so the ledger's prior CU +
    this segment's whole allocation-to-stop time stays <= 12.0. After the job, `train_summary.json` must say
    `completed` (2,400 of 2,400 steps); otherwise the launcher exits 5 and prints the resume command. A completed run
    whose raw OR EMA record fails `model_health` exits 6.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.colab_job import read_cumulative_cu, run_colab_job  # noqa: E402
from pipeline import colab_client as CC  # noqa: E402
from pipeline.colab_client import APPROX_CU_PER_HR  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

KAGGLE_OWNER = "deanodotdotdot"
SYNC_INTERVAL_SECONDS = 1800
GPUS: tuple[str, ...] = ("L4",)
MODES: dict[str, dict[str, Any]] = {
    # Probe: 25 worst-case steps (G=16, V=4, K=8, 70-100 heavy atoms) inside a 540 s trainer wall; one CU check at step
    # 20. Cap 1.5 CU from allocation to stop; with the 0.0513 CU of the failed first launch in the ledger the startup
    # deadline is about 1,007 s (see `segment_budget`).
    "probe": {"session": "w15-ma1a-probe", "total_steps": 25, "cu_hard_cap": 1.5, "timeout_seconds": 600,
              "stall_timeout_seconds": 600, "max_cu_budget": 1.5,
              "extra": ["--probe", "--k-ramp-step", "0", "--probe-top-n", "256", "--vram-limit-gb", "20",
                        "--val-size", "0", "--log-every", "5", "--cu-check-step", "20", "--cu-ramp-check-offset", "20"]},
    # Lite: 14,400 s segments; a fresh 12.0 CU cap leaves about 1,121 s of startup
    "lite": {"session": "w15-ma1a-lite", "total_steps": 2400, "cu_hard_cap": 12.0, "timeout_seconds": 14400,
             "stall_timeout_seconds": 1800, "max_cu_budget": 12.0,
             "extra": ["--k-ramp-step", "1200", "--ckpt-every", "500", "--val-every", "500"]},
}
WALL_MARGIN_SECONDS = 600  # the trainer saves and stops this long before the Colab timeout
MIN_SEGMENT_SECONDS = 1800
ROUNDING_MARGIN_CU = 0.002
POLL_GRACE_SECONDS = 180  # `poll_remote_job`'s deadline_grace_seconds default; run_colab_job passes no other value
TEARDOWN_SECONDS = 120  # log and artifact downloads and `colab stop` after the poll ends
MIN_STARTUP_SECONDS = 600
EXIT_PROBE_VRAM = 4
EXIT_INCOMPLETE = 5
EXIT_HEALTH = 6
EXIT_STARTUP_DEADLINE = 7
DEADLINE_EXEMPT = frozenset({"stop", "usage", "sessions"})  # the stop and the CU accounting must always run
REMOTE = {"w13": "/content/pack/w13", "t25": "/content/pack/t25", "warm": "/content/warm/w13c1_subformula_v2_last.pt",
          "resume": "/content/resume/resume_state.pt",
          "mask": "/content/pack/simulable_mask.npy", "banned": "/content/pack/banned_ik14.txt", "out": "/content/out"}
# Only files the mode always writes (a missing requested file marks the whole job `download_error`)
OUT_FILES: dict[str, tuple[str, ...]] = {
    "probe": ("train_summary.json", "probe_report.json", "data_check.json"),
    "lite": ("last.pt", "last_ema.pt", "resume_state.pt", "last.record.json", "last_ema.record.json", "train_summary.json",
             "data_check.json"),
}
REQUIRED_REVIEWERS = ("fable", "astra")


def _installed_sha(pack_dir: Path) -> dict[str, str]:
    data = json.loads((pack_dir / "INSTALLED.json").read_text(encoding="utf-8"))
    files = data.get("files")
    if isinstance(files, list):
        sha = {Path(f["path"]).name: str(f["sha256"]) for f in files}
    else:
        sha = {str(k): str(v["sha256"]) for k, v in (files or {}).items()}
    if not sha:  # the upload fallback would otherwise send the folder unchecked
        raise ValueError(f"{pack_dir / 'INSTALLED.json'} lists no files")
    return sha


KAGGLE_PACKS = {"w13": f"{KAGGLE_OWNER}/mass-spec-w13-unified-timstof-pack",
                "t25": f"{KAGGLE_OWNER}/mass-spec-w14-t25-iceberg-alkali-pack"}


def static_packs(w13_dir: Path, t25_dir: Path, real_only: bool = False, try_kaggle_pull: bool = False) -> list[dict[str, Any]]:
    """Both Kaggle packs are private and a stock Colab VM has no Kaggle credentials, so by default no pull is tried
    (`kaggle_dataset=None`): `colab_client.pull_static_pack_remote` goes straight to the documented fallback, which
    chunk-uploads every file listed in the local `INSTALLED.json` and checks its SHA-256
    (`w14_colab_static_packs/README.md`). `try_kaggle_pull` tries the pull first. The T25 pack is not sent for a
    `--real-only` run, which does not read it. `documented_kaggle_dataset` is a record only."""
    dirs = {"w13": w13_dir, "t25": t25_dir}
    return [{"remote_dir": REMOTE[k], "kaggle_dataset": KAGGLE_PACKS[k] if try_kaggle_pull else None,
             "documented_kaggle_dataset": KAGGLE_PACKS[k], "expected_sha256": _installed_sha(Path(dirs[k])),
             "local_pack_dir": str(dirs[k]), "fallback_to_upload": True}
            for k in (("w13",) if real_only else ("w13", "t25"))]


class StartupDeadlineExceeded(Exception):
    """Not a RuntimeError: colab_client's retry loops (RuntimeError, TimeoutExpired) never retry it."""


def _colab_subcommand(cmd: Any) -> str | None:
    parts = [str(c) for c in cmd] if isinstance(cmd, (list, tuple)) else str(cmd).split()
    i = parts.index("--config") + 2 if "--config" in parts else 1
    return parts[i] if i < len(parts) else None


class StartupDeadline:
    """Bounds the time from session entry to `launch_detached` (allocation, code / pack / weight uploads, setup).

    While active, every `colab` command except `stop` / `usage` / `sessions` has its local timeout cut to the time
    left; once no time is left, that call and EVERY later one raises `StartupDeadlineExceeded` on entry (the pack pull
    swallows any exception from its own attempt, and the chunk upload runs 4 threads). Thread-safe."""

    def __init__(self, seconds: float, monotonic: Callable[[], float] = time.monotonic) -> None:
        self.seconds = float(seconds)
        self._monotonic = monotonic
        self._lock = threading.Lock()
        self._t0: float | None = None
        self._active = False
        self._expired = False

    def start(self) -> None:
        with self._lock:
            self._t0, self._active = self._monotonic(), True

    def stop(self) -> None:
        with self._lock:
            self._active = False

    @property
    def active(self) -> bool:
        return self._active

    @property
    def expired(self) -> bool:
        return self._expired

    def remaining(self) -> float | None:
        """Seconds of startup left (None when the deadline does not apply); raises once they are gone."""
        with self._lock:
            if not self._active or self._t0 is None:
                return None
            left = self.seconds - (self._monotonic() - self._t0)
            if self._expired or left <= 0:
                self._expired = True
                raise StartupDeadlineExceeded(f"startup (allocation, uploads, setup) passed its {self.seconds:.0f} s "
                                              "deadline before training was launched")
            return left

    def wrap_run_cmd(self, base: Callable[..., Any]) -> Callable[..., Any]:
        def run_cmd(cmd: Any, *args: Any, **kw: Any) -> Any:
            if _colab_subcommand(cmd) not in DEADLINE_EXEMPT:
                left = self.remaining()
                if left is not None:
                    kw["timeout"] = min(float(kw.get("timeout", 300)), left)
            return base(cmd, *args, **kw)
        return run_cmd

    def wrap_exec_fn(self, base: Callable[..., Any]) -> Callable[..., Any]:
        def exec_fn(*args: Any, **kw: Any) -> Any:
            self.remaining()
            return base(*args, **kw)
        return exec_fn


class _DeadlineSession:
    """The real session with its startup deadline: started on entry, ended after `launch_detached` and on exit."""

    def __init__(self, inner: Any, deadline: StartupDeadline) -> None:
        self._inner, self._deadline = inner, deadline

    def __enter__(self) -> "_DeadlineSession":
        self._deadline.start()
        try:
            self._inner.__enter__()
        except BaseException:
            self._deadline.stop()
            raise
        return self

    def __exit__(self, *exc: Any) -> Any:
        self._deadline.stop()
        return self._inner.__exit__(*exc)

    def launch_detached(self, *args: Any, **kw: Any) -> Any:
        self._deadline.remaining()
        out = self._inner.launch_detached(*args, **kw)
        self._deadline.stop()
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def deadline_session_factory(deadline: StartupDeadline, base_factory: Callable[..., Any] | None = None) -> Callable[..., Any]:
    def factory(session: str, meta_dir: Any, **kw: Any) -> _DeadlineSession:
        kw["run_cmd"] = deadline.wrap_run_cmd(kw.get("run_cmd") or CC._run_cmd)
        if kw.get("exec_fn") is not None:
            kw["exec_fn"] = deadline.wrap_exec_fn(kw["exec_fn"])
        return _DeadlineSession((base_factory or CC.ColabSession)(session, meta_dir, **kw), deadline)
    return factory


def build_remote_setup_script(remote_tarball: str = "/content/job_code.tar.gz") -> str:
    """Remote setup (the proven W13-C1 recipe, `track3_w13c_subformula_ranker/colab_train_w13c1.py`): make the
    folders, unpack the code, pip-install whichever of rdkit / numba / pyarrow is missing (stock Colab has no rdkit),
    and require the numba JIT of the subformula tokenizer."""
    dirs = ("/content/code", "/content/pack/w13", "/content/pack/t25", "/content/warm", "/content/resume", "/content/out",
            "/content/job")
    return (
        "import importlib, pathlib, subprocess, sys, tarfile\n"
        f"for d in {dirs!r}:\n"
        "    pathlib.Path(d).mkdir(parents=True, exist_ok=True)\n"
        f"with tarfile.open({remote_tarball!r}, 'r:gz') as tf:\n"
        "    tf.extractall('/content/code')\n"
        "assert pathlib.Path('/content/code/pipeline/subformula_ranker/train_multiview.py').is_file()\n"
        "assert pathlib.Path('/content/code/pipeline/model_health.py').is_file()\n"
        "pkgs = []\n"
        "for mod, pip_name in (('rdkit', 'rdkit'), ('numba', 'numba'), ('pyarrow', 'pyarrow')):\n"
        "    try:\n"
        "        importlib.import_module(mod)\n"
        "    except ImportError:\n"
        "        pkgs.append(pip_name)\n"
        "if pkgs:\n"
        "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *pkgs], check=True)\n"
        "sys.path.insert(0, '/content/code')\n"
        "import rdkit, numba, pyarrow\n"
        "from pipeline.subformula_ranker import tokenizer as _tok\n"
        "assert _tok._HAS_NUMBA is True, 'Numba JIT must be active for the W13-C1 subformula tokenizer'\n"
        "print('CODE_AND_DEPS_OK', rdkit.__version__, numba.__version__, pyarrow.__version__, flush=True)\n"
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def segment_budget(mode: str, ledger_path: Path) -> dict[str, Any]:
    """Split the cap's remaining time: startup deadline + job timeout + poll grace + teardown <= seconds left.

    The job timeout is the mode's segment, shortened so the startup keeps at least MIN_STARTUP_SECONDS; the startup
    deadline takes the rest. `startup_buffer_cu` (passed to colab_job's cap check) is the startup + grace + teardown
    time in CU, rounded down, so prior + worst case + buffer <= cap - 0.001 after colab_client's rounding."""
    m = MODES[mode]
    rate = float(APPROX_CU_PER_HR[GPUS[0]])
    prior = read_cumulative_cu(ledger_path, default_gpu=GPUS[0])
    seconds_left = (float(m["cu_hard_cap"]) - prior - ROUNDING_MARGIN_CU) / rate * 3600.0
    usable = seconds_left - POLL_GRACE_SECONDS - TEARDOWN_SECONDS
    t = int(min(int(m["timeout_seconds"]), usable - MIN_STARTUP_SECONDS))
    if t < (MIN_SEGMENT_SECONDS if mode == "lite" else 300):
        raise RuntimeError(f"cumulative CU budget exhausted: prior {prior:.3f} CU leaves a {max(t, 0)} s segment under the "
                           f"{m['cu_hard_cap']} CU cap")
    startup = int(usable - t)
    buffer_cu = math.floor((startup + POLL_GRACE_SECONDS + TEARDOWN_SECONDS) * rate / 3600.0 * 1000.0) / 1000.0
    return {"timeout_seconds": t, "startup_deadline_seconds": startup, "startup_buffer_cu": buffer_cu, "prior_cu": prior,
            "seconds_left": round(seconds_left, 1), "poll_grace_seconds": POLL_GRACE_SECONDS,
            "teardown_seconds": TEARDOWN_SECONDS, "cu_hard_cap": float(m["cu_hard_cap"])}


def data_check_dir(mode: str, real_only: bool) -> Path:
    return OUT / "w15_ma1a_lite" / f"data_check_{mode}{'_realonly' if real_only else ''}"


def require_data_check(record: Path, mode: str, real_only: bool, mask: Path, banned: Path, g: int = 16,
                       expected_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """No VM starts unless a local 0-CU `train_multiview --check-data-only` run of THIS configuration, on the same
    simulable mask and banned file, loaded the real packs and found every active source bucket >= G molecules."""
    if not record.is_file():
        raise RuntimeError(f"missing {record}: run train_multiview --check-data-only locally first (0 CU)")
    rec = json.loads(record.read_text(encoding="utf-8"))
    if rec.get("mode") != mode or bool(rec.get("real_only")) != bool(real_only) or bool(rec.get("t25")) == bool(real_only):
        raise RuntimeError(f"data check {record} is for another configuration: {rec.get('mode')}, real_only={rec.get('real_only')}")
    if expected_config is not None and rec.get("config") != expected_config:
        raise RuntimeError(f"data check {record} sampler configuration {rec.get('config')} != launch {expected_config}")
    for src, frac in (rec.get("fractions") or {}).items():
        if float(frac) > 0 and int(rec["bucket_sizes"].get(src, 0)) < g:
            raise RuntimeError(f"source {src} has fraction {frac} but only {rec['bucket_sizes'].get(src)} molecules (< G={g})")
    if mode == "probe":
        pool = rec.get("probe_pool") or {}
        if int(pool.get("pool_size", 0)) < g or int(pool.get("views_required", 0)) != 4:
            raise RuntimeError(f"probe pool too small or wrong view count: {pool}")
    want = {"simulable_mask": sha256_file(mask), "banned_ik14_file": sha256_file(banned)}
    if rec.get("inputs_sha256") != want:
        raise RuntimeError(f"data check ran on other inputs: {rec.get('inputs_sha256')} != {want}")
    return rec


def git_head() -> str:
    return subprocess.run(["git", "--no-optional-locks", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def require_reviewer_pass(record: Path | None, head: str | None = None) -> dict[str, Any]:
    """The pass record is JSON naming the reviewed commit (the full 40-character current HEAD) and a PASS from BOTH
    reviewers: {"reviewed_sha": "<40-char sha>", "verdicts": {"rev-fable-...": "PASS", "rev-astra-...": "PASS"}}."""
    if record is None or not Path(record).is_file():
        raise PermissionError("real Colab launch needs an existing --reviewer-pass-record")
    try:
        rec = json.loads(Path(record).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PermissionError(f"reviewer pass record is not JSON: {exc}") from exc
    head = head or git_head()
    sha = str(rec.get("reviewed_sha", ""))
    if len(sha) != 40 or sha != head:
        raise PermissionError(f"reviewer pass record covers {sha!r}, not the current HEAD {head}")
    verdicts = {str(k).lower(): str(v).strip().upper() for k, v in (rec.get("verdicts") or {}).items()}
    for who in REQUIRED_REVIEWERS:
        if not any(who in k and v == "PASS" for k, v in verdicts.items()):
            raise PermissionError(f"reviewer pass record lacks a PASS from rev-{who}")
    return rec


def resolve_resume(resume_from: Path | None) -> Path | None:
    if resume_from is None:
        return None
    p = Path(resume_from)
    p = p / "resume_state.pt" if p.is_dir() else p
    if not p.is_file():
        raise FileNotFoundError(f"--resume-from {resume_from}: no resume_state.pt")
    return p


def post_run_checks(mode: str, local_out: Path, since: float | None = None) -> dict[str, Any]:
    """Completion and health from the downloaded files. `ok` is True only for a completed run (probe: all 25 steps and
    peak VRAM under the limit; lite: 2,400 of 2,400 steps and BOTH raw and EMA records passing `model_health`)."""
    from pipeline import model_health

    def fresh(f: Path) -> bool:  # a file left by an earlier segment never counts for this one
        return f.is_file() and (since is None or f.stat().st_mtime >= since)

    out: dict[str, Any] = {}
    summ = local_out / "train_summary.json"
    s = json.loads(summ.read_text(encoding="utf-8")) if fresh(summ) else {}
    out["train_status"] = s.get("status", "missing")
    out["global_step"], out["total_steps"] = s.get("global_step"), s.get("total_steps")
    out["completed"] = (out["train_status"] == "completed" and bool(s.get("completed"))
                        and s.get("global_step") is not None and s.get("global_step") == s.get("total_steps"))
    if mode == "lite":
        fails: list[str] = []
        for name in ("last.record.json", "last_ema.record.json"):
            rp = local_out / name
            res = model_health.check_record(json.loads(rp.read_text(encoding="utf-8"))) if fresh(rp) else ["missing"]
            out[f"health_{name}"] = res
            fails += [f"{name}: {r}" for r in res]
        out["health_ok"] = not fails
        out["ok"] = bool(out["completed"] and out["health_ok"])
        out["exit_code"] = 0 if out["ok"] else (EXIT_INCOMPLETE if not out["completed"] else EXIT_HEALTH)
    else:
        pr = local_out / "probe_report.json"
        rep = json.loads(pr.read_text(encoding="utf-8")) if fresh(pr) else {}
        out["probe_report"] = rep or None
        out["completed"] = bool(out["completed"] and rep.get("completed") and rep.get("steps") == MODES["probe"]["total_steps"])
        out["vram_ok"] = bool(rep.get("vram_ok"))
        out["ok"] = bool(out["completed"] and out["vram_ok"])
        out["exit_code"] = 0 if out["ok"] else (EXIT_INCOMPLETE if not out["completed"] else EXIT_PROBE_VRAM)
    return out


def remote_command(mode: str, *, real_only: bool, timeout_seconds: int | None = None, resume: bool = False) -> str:
    return " ".join(shlex.quote(a) for a in remote_args(mode, real_only=real_only, timeout_seconds=timeout_seconds,
                                                         resume=resume))


def expected_data_check_config(mode: str, real_only: bool) -> dict[str, Any]:
    """The sampler configuration the remote trainer will use, parsed with the trainer's own argument parser."""
    from pipeline.subformula_ranker import train_multiview as TMV

    argv = remote_args(mode, real_only=real_only)[3:]  # drop `python3 -I <script>`
    return TMV.data_check_config(TMV.build_argparser().parse_args(argv))


def remote_args(mode: str, *, real_only: bool, timeout_seconds: int | None = None, resume: bool = False) -> list[str]:
    m = MODES[mode]
    wall = int(timeout_seconds or m["timeout_seconds"]) - (60 if mode == "probe" else WALL_MARGIN_SECONDS)
    args = ["python3", "-I", "/content/code/pipeline/subformula_ranker/train_multiview.py",
            "--pack-dir", REMOTE["w13"], "--simulable-mask", REMOTE["mask"], "--banned-ik14-file", REMOTE["banned"],
            "--warm-start-ckpt", REMOTE["warm"], "--out-dir", REMOTE["out"], "--grad-checkpointing",
            "--total-steps", str(m["total_steps"]), "--cu-hard-cap", str(m["cu_hard_cap"]), "--gpu-name", GPUS[0],
            "--g", "16", "--grad-accum", "8", "--memory-bank-size", "256", "--num-workers", "6", *m["extra"],
            "--max-wall-seconds", str(wall)]
    if resume:
        args += ["--resume", REMOTE["resume"]]
    if real_only:
        args.append("--real-only")
    else:
        args += ["--t25-pack-dir", REMOTE["t25"]]
    return args


def launch(
    mode: str, *, out_dir: Path, dry_run: bool, real_only: bool = False, warm_start: Path | None = None,
    simulable_mask: Path | None = None, banned_file: Path | None = None, w13_dir: Path | None = None,
    t25_dir: Path | None = None, confirm_gpu_spend: bool = False, reviewer_pass_record: Path | None = None,
    resume_from: Path | None = None, data_check_record: Path | None = None, head_sha: str | None = None,
    session_factory: Callable[..., Any] | None = None, run_cmd: Callable[..., Any] | None = None,
    try_kaggle_pull: bool = False, monotonic_fn: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}")
    if resume_from is not None and mode != "lite":
        raise ValueError("--resume-from is for the lite run only")
    m = MODES[mode]
    w13 = Path(w13_dir or INPUTS / "w13_unified_timstof_pack")
    t25 = Path(t25_dir or INPUTS / "w14_t25_iceberg_alkali_pack")
    warm = Path(warm_start or INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt")
    mask = Path(simulable_mask or OUT / "w15_ma1a_lite" / "simulable_mask.npy")
    banned = Path(banned_file or OUT / "w15_ma1a_lite" / "banned_ik14.txt")
    session = m["session"] + ("-realonly" if real_only else "")
    local_out = Path(out_dir) / session
    resume = resolve_resume(resume_from)
    gates: dict[str, Any] = {}
    if not dry_run:
        if not confirm_gpu_spend:
            raise PermissionError("real Colab launch needs --confirm-gpu-spend")
        gates["reviewer_pass"] = require_reviewer_pass(reviewer_pass_record, head=head_sha)
        for f in (warm, mask, banned):
            if not f.is_file():
                raise FileNotFoundError(f"{f} missing (build the mask and banned file before the 0-CU data check)")
        rec = Path(data_check_record or data_check_dir(mode, real_only) / "data_check.json")
        gates["data_check"] = {k: v for k, v in require_data_check(
            rec, mode, real_only, mask, banned, expected_config=expected_data_check_config(mode, real_only)).items()
            if k != "dataset_stats"}
    budget = segment_budget(mode, local_out / "colab_cu_ledger.jsonl")
    timeout_s, prior_cu = budget["timeout_seconds"], budget["prior_cu"]
    deadline = StartupDeadline(budget["startup_deadline_seconds"], monotonic=monotonic_fn)
    uploads = [(warm, REMOTE["warm"]), (mask, REMOTE["mask"]), (banned, REMOTE["banned"])]
    if resume is not None:
        uploads.append((resume, REMOTE["resume"]))
    kw: dict[str, Any] = {"session_factory": deadline_session_factory(deadline, session_factory)}
    if run_cmd is not None:
        kw["run_cmd"] = run_cmd
    t_launch = time.time()
    remote_error: Exception | None = None
    startup_abort: StartupDeadlineExceeded | None = None
    packs = static_packs(w13, t25, real_only, try_kaggle_pull=try_kaggle_pull)
    try:
        plan = run_colab_job(
            session=session, remote_cmd=remote_command(mode, real_only=real_only, timeout_seconds=timeout_s, resume=resume is not None),
            out_dir=local_out, gpu=GPUS[0], fallback_gpu=None, timeout_seconds=int(timeout_s),
            stall_timeout_seconds=int(m["stall_timeout_seconds"]), max_cu_budget=float(m["max_cu_budget"]),
            hard_cumulative_cu_cap=float(m["cu_hard_cap"]), startup_buffer_cu=float(budget["startup_buffer_cu"]),
            extra_include_files=("pipeline/model_health.py",), extra_include_dirs=("pipeline/subformula_ranker",),
            static_packs=packs, upload_files=uploads,
            remote_setup_script=build_remote_setup_script(),
            download_artifacts=[(f"{REMOTE['out']}/{f}", local_out / f) for f in OUT_FILES[mode]],
            sync_checkpoints_during_poll=(mode == "lite"),
            checkpoint_sync_paths=[(f"{REMOTE['out']}/{f}", local_out / f) for f in ("resume_state.pt", "last.record.json", "train_summary.json")],
            checkpoint_sync_interval_seconds=SYNC_INTERVAL_SECONDS, dry_run=bool(dry_run), **kw,
        )
    except StartupDeadlineExceeded as exc:
        if dry_run:
            raise
        startup_abort = exc  # the VM was stopped in colab_job's `finally`; no training was launched
        plan = {"gpus": list(GPUS), "remote_error": f"{type(exc).__name__}: {exc}"}
    except Exception as exc:  # noqa: BLE001
        # colab_job downloads the artifacts and stops the VM, then re-raises a non-zero remote exit (CU abort 3, probe
        # VRAM 4, incomplete 5). Read what came back; with no fresh train summary nothing ran, so re-raise.
        if dry_run or not (local_out / "train_summary.json").is_file() or \
                (local_out / "train_summary.json").stat().st_mtime < t_launch:
            raise
        remote_error = exc
        plan = {"gpus": list(GPUS), "remote_error": f"{type(exc).__name__}: {exc}"}
    if list(plan.get("gpus", [])) != list(GPUS):
        raise RuntimeError(f"GPU list {plan.get('gpus')} != {list(GPUS)}")
    plan.update({"mode": mode, "session": session, "checkpoint_sync_interval_seconds": SYNC_INTERVAL_SECONDS,
                 "real_only": bool(real_only), "static_pack_datasets": [p["documented_kaggle_dataset"] for p in packs],
                 "kaggle_pull_tried": bool(try_kaggle_pull), "segment_budget": budget,
                 "segment_timeout_seconds": int(timeout_s), "prior_cumulative_cu": prior_cu,
                 "resume_from": str(resume) if resume else None, "download_files": list(OUT_FILES[mode]), "gates": gates})
    if startup_abort is not None:
        plan["post_run"] = {"train_status": "startup_deadline", "completed": False, "ok": False,
                            "exit_code": EXIT_STARTUP_DEADLINE}
        plan["next_step"] = ("startup deadline reached before training: stop and report to the coordinator (never "
                             "relaunch in a new session folder to get round the cap)")
    elif not dry_run:
        plan["post_run"] = post_run_checks(mode, local_out, since=t_launch)
        if remote_error is not None and plan["post_run"]["exit_code"] == 0:
            plan["post_run"].update(ok=False, exit_code=EXIT_INCOMPLETE)  # a failed remote job never reports success
        if mode == "lite" and not plan["post_run"]["completed"]:
            plan["next_step"] = (f"incomplete ({plan['post_run']['train_status']}): relaunch with --resume-from "
                                 f"{local_out / 'resume_state.pt'} (cumulative cap {m['cu_hard_cap']} CU)")
    return plan


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=sorted(MODES), required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--real-only", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=OUT / "w15_ma1a_lite")
    ap.add_argument("--warm-start-ckpt", type=Path, default=None)
    ap.add_argument("--simulable-mask", type=Path, default=None)
    ap.add_argument("--banned-ik14-file", type=Path, default=None)
    ap.add_argument("--confirm-gpu-spend", action="store_true")
    ap.add_argument("--reviewer-pass-record", type=Path, default=None)
    ap.add_argument("--resume-from", type=Path, default=None, help="lite only: a resume_state.pt (or its folder) to continue")
    ap.add_argument("--data-check-record", type=Path, default=None)
    ap.add_argument("--try-kaggle-pull", action="store_true",
                    help="try the private Kaggle pull before the SHA-checked upload (needs Kaggle credentials on the VM)")
    args = ap.parse_args(argv)
    plan = launch(args.mode, out_dir=args.out_dir, dry_run=args.dry_run, real_only=args.real_only,
                  warm_start=args.warm_start_ckpt, simulable_mask=args.simulable_mask, banned_file=args.banned_ik14_file,
                  confirm_gpu_spend=args.confirm_gpu_spend, reviewer_pass_record=args.reviewer_pass_record,
                  resume_from=args.resume_from, data_check_record=args.data_check_record,
                  try_kaggle_pull=args.try_kaggle_pull)
    print(json.dumps({k: v for k, v in plan.items() if k not in ("static_pack_results",)}, indent=2, default=str))
    if args.dry_run:
        return 0
    return int(plan["post_run"]["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
