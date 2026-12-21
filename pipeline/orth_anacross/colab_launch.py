"""Colab launcher for F7-AnaCross training (never run without the coordinator's GPU approval; `--dry-run` costs 0 CU).

Policy:
  - fastest available GPU first: H100, then A100, then L4 (one `run_colab_job` call with fallbacks);
  - up to 4 allocation rounds with a 90 s pause between rounds, only when no GPU could be allocated (transient 503s);
    a failure after allocation is never retried, so a job never runs twice;
  - live guards before any allocation: `colab usage` balance - 800 CU >= this run's CU budget, and fewer than 6 active
    sessions (ColabSession enforces both again on entry);
  - the pack goes up by SHA-256-verified `upload_file_chunked` (no unauthenticated pull) and is verified again remotely;
  - SIGTERM raises KeyboardInterrupt before `run_colab_job` starts, so an outer `timeout` still unwinds the session
    (download, then `colab stop` with the isolated `--config`);
  - `last.pt`, `init_snapshot.pt`, `last.pt.record.json` and `val_log.jsonl` are synced during the run and downloaded
    directly at cleanup (`<out-dir>/final/`), so an interrupted run resumes with `--resume-from <out-dir>/final`;
  - the trainer runs with `python -u`, checkpoints are synced every 1800 s, and the run's outputs are downloaded
    inside the session even on failure; the VM is always stopped;
  - training needs neither RDKit nor numba (the pack holds the relatives, their spectra and the pair Tanimotos);
    the remote command only checks that numpy and torch import;
  - `--dry-run` validates the guards, the pack and the code tarball at 0 CU without calling `colab`.

    .venv/bin/python -I pipeline/orth_anacross/colab_launch.py -s orth-anacross-p1 --dry-run
"""
from __future__ import annotations

import argparse
import json
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.colab_client import (  # noqa: E402
    MIN_CU_BALANCE_GUARD,
    build_usage_cmd,
    parse_colab_usage,
    session_config_path,
    sha256_file,
)
from pipeline.colab_job import run_colab_job  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

GPUS: tuple[str, ...] = ("H100", "A100", "L4")
ALLOC_ROUNDS = 4
ROUND_PAUSE_S = 90.0
SYNC_INTERVAL_S = 1800
MAX_ACTIVE_SESSIONS = 6
PACK_NAME = "pack_anacross"
REMOTE_PACK_TAR = f"/content/{PACK_NAME}.tar.gz"
REMOTE_OUT = "/content/out"
REMOTE_OUT_TAR = "/content/anacross_out.tar.gz"
# everything a resume needs; synced during the run AND downloaded directly at cleanup (the output tarball exists
# only after the trainer returns, so an interrupted run would otherwise lose init_snapshot.pt)
RESUME_FILES = ("last.pt", "init_snapshot.pt", "last.pt.record.json", "val_log.jsonl")
REMOTE_RESUME = {"last.pt": "/content/resume_last.pt", "init_snapshot.pt": "/content/resume_init_snapshot.pt"}
DEFAULT_PACK_TAR = OUT / "orth_anacross" / f"{PACK_NAME}.tar.gz"
DEFAULT_MANIFEST = OUT / "orth_anacross" / "pack_manifest.json"
TRANSIENT_MARKERS = ("could not allocate", "503", "unavailable", "no gpu", "resource exhausted", "quota")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_remote_cmd(pack_sha256: str, train_args: Sequence[str], *, resume: bool = False) -> str:
    """One subshell: verify the pack SHA-256, unpack, check numpy and torch, (resume: put the uploaded `last.pt` and its
    `init_snapshot.pt` into the output directory, so the trainer's `--resume auto` continues and health is still
    measured against the original initialization), train with -u, always tar the outputs, keep the trainer's rc."""
    targs = " ".join(shlex.quote(a) for a in train_args)
    restore = ""
    if resume:
        restore = (f"mkdir -p {REMOTE_OUT} && cp {REMOTE_RESUME['last.pt']} {REMOTE_OUT}/last.pt && "
                   f"cp {REMOTE_RESUME['init_snapshot.pt']} {REMOTE_OUT}/init_snapshot.pt || exit 94; ")
    return (
        "( cd /content/code || exit 90; "
        f"echo {shlex.quote(pack_sha256 + '  ' + REMOTE_PACK_TAR)} | sha256sum -c - || exit 91; "
        f"mkdir -p /content/pack && tar xzf {REMOTE_PACK_TAR} -C /content/pack || exit 92; "
        "python -c 'import numpy, torch' || exit 93; "
        f"{restore}"
        f"python -u pipeline/orth_anacross/train.py --pack /content/pack/{PACK_NAME} --out {REMOTE_OUT} {targs}; "
        "rc=$?; "
        f"tar czf {REMOTE_OUT_TAR} -C /content --exclude='ckpt_step*.pt' out; "
        "exit $rc )"
    )


def live_guard(session: str, meta_dir: Path, run_budget: float, *,
               run_cmd: Callable[..., subprocess.CompletedProcess[str]] | None = None) -> dict[str, Any]:
    """Refuse unless balance - 800 >= run_budget and active sessions < 6 (read-only `colab usage`)."""
    cfg = session_config_path(session, meta_dir)
    cmd = build_usage_cmd(cfg)
    if run_cmd is not None:
        res = run_cmd(cmd, timeout=60, check=False)
    else:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL, check=False)
    info = parse_colab_usage(res.stdout)
    bal, active = info.get("balance_cu"), info.get("active_assignments")
    if bal is None or active is None:
        raise RuntimeError(f"cannot read `colab usage` (balance={bal}, active={active}); refusing to allocate")
    if float(bal) - MIN_CU_BALANCE_GUARD < float(run_budget):
        raise RuntimeError(f"balance {bal} CU - {MIN_CU_BALANCE_GUARD} < run budget {run_budget} CU; refusing")
    if int(active) >= MAX_ACTIVE_SESSIONS:
        raise RuntimeError(f"{active} active Colab sessions >= {MAX_ACTIVE_SESSIONS}; refusing")
    return info


def is_transient_alloc_error(exc: BaseException) -> bool:
    s = str(exc).lower()
    return any(m in s for m in TRANSIENT_MARKERS) and "refusing" not in s


def launch(args: argparse.Namespace, *, job_fn: Callable[..., dict[str, Any]] = run_colab_job,
           sleep_fn: Callable[[float], None] = time.sleep,
           run_cmd: Callable[..., subprocess.CompletedProcess[str]] | None = None) -> dict[str, Any]:
    pack_tar = Path(args.pack_tar)
    man = json.loads(Path(args.manifest).read_text())
    expect = man["tarball"]["sha256"]
    if not pack_tar.is_file():
        raise FileNotFoundError(f"pack tarball missing: {pack_tar}")
    got = sha256_file(pack_tar)
    if got != expect:
        raise RuntimeError(f"pack SHA-256 {got} != manifest {expect}")
    out_dir = Path(args.out_dir)
    train_args = ["--max-steps", str(args.max_steps), "--ckpt-every", str(args.ckpt_every), "--seed", str(args.seed),
                  "--max-cu-budget", str(args.max_cu_budget),
                  "--max-wall-seconds", str(max(300, int(args.timeout_seconds) - args.teardown_reserve_s))]
    train_args += list(args.train_arg or [])
    uploads: list[tuple[Path, str]] = [(pack_tar, REMOTE_PACK_TAR)]
    resume_from = Path(args.resume_from) if args.resume_from else None
    if resume_from is not None:
        for name, remote in REMOTE_RESUME.items():
            local = resume_from / name
            if not local.is_file():
                raise FileNotFoundError(f"--resume-from needs {name}: {local} is missing")
            uploads.append((local, remote))
    remote_cmd = build_remote_cmd(expect, train_args, resume=resume_from is not None)
    common = dict(
        session=args.session, remote_cmd=remote_cmd, out_dir=out_dir, gpu=GPUS[0], fallback_gpu=list(GPUS[1:]),
        timeout_seconds=int(args.timeout_seconds), max_cu_budget=float(args.max_cu_budget),
        max_active_sessions=MAX_ACTIVE_SESSIONS, extra_include_dirs=("pipeline/orth_anacross",),
        upload_files=uploads,
        download_artifacts=[(REMOTE_OUT_TAR, out_dir / "anacross_out.tar.gz")]
        + [(f"{REMOTE_OUT}/{f}", out_dir / "final" / f) for f in RESUME_FILES],
        sync_checkpoints_during_poll=True,
        checkpoint_sync_paths=[(f"{REMOTE_OUT}/{f}", out_dir / "sync" / f) for f in RESUME_FILES],
        checkpoint_sync_interval_seconds=SYNC_INTERVAL_S,
    )
    plan = {"resume_from": str(resume_from) if resume_from else None, "pack_tar": str(pack_tar), "pack_sha256": expect, "pack_bytes": pack_tar.stat().st_size, "gpus": list(GPUS),
            "alloc_rounds": ALLOC_ROUNDS, "round_pause_s": ROUND_PAUSE_S, "remote_cmd": remote_cmd}
    if args.dry_run:
        res = job_fn(**common, dry_run=True)
        res["launcher_plan"] = plan
        res["live_guard"] = "skipped in dry run (no colab call)"
        return res
    meta_dir = out_dir / "colab_meta"
    last_err: BaseException | None = None
    for rnd in range(1, ALLOC_ROUNDS + 1):
        guard = live_guard(args.session, meta_dir, float(args.max_cu_budget), run_cmd=run_cmd)
        _log(f"round {rnd}/{ALLOC_ROUNDS}: balance={guard['balance_cu']} active={guard['active_assignments']}")
        try:
            res = job_fn(**common, dry_run=False)
            res["launcher_plan"] = plan
            res["alloc_round"] = rnd
            return res
        except RuntimeError as exc:
            if not is_transient_alloc_error(exc):
                raise
            last_err = exc
            _log(f"no GPU in round {rnd}: {exc}")
            if rnd < ALLOC_ROUNDS:
                sleep_fn(ROUND_PAUSE_S)
    raise RuntimeError(f"no GPU after {ALLOC_ROUNDS} rounds: {last_err}")


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-s", "--session", required=True)
    ap.add_argument("--pack-tar", type=Path, default=DEFAULT_PACK_TAR)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out-dir", type=Path, default=OUT / "orth_anacross" / "colab_run")
    ap.add_argument("--max-steps", type=int, default=8000)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-cu-budget", type=float, default=20.0)
    ap.add_argument("--timeout-seconds", type=int, default=3900, help="worst case H100 3900 s = about 19.5 CU")
    ap.add_argument("--teardown-reserve-s", type=int, default=420)
    ap.add_argument("--train-arg", action="append", help="extra trainer argument (repeatable, e.g. --train-arg=--d=256)")
    ap.add_argument("--resume-from", type=Path, default=None,
                    help="directory holding last.pt and init_snapshot.pt of an interrupted run (e.g. <out-dir>/final or "
                         "<out-dir>/sync); both are uploaded and training continues from last.pt")
    ap.add_argument("--dry-run", action="store_true")
    return ap


def install_sigterm_unwind() -> None:
    """Turn SIGTERM (an outer shell `timeout`, a killed pane) into KeyboardInterrupt, so the `ColabSession` context
    managers inside `run_colab_job` unwind: outputs are downloaded and the VM is stopped with the session's own
    isolated `--config` (this launcher writes no shell trap of its own)."""
    signal.signal(signal.SIGTERM, signal.default_int_handler)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    install_sigterm_unwind()
    res = launch(args)
    print(json.dumps(res, indent=1, sort_keys=True, default=str))
    return 0 if res.get("status") == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
