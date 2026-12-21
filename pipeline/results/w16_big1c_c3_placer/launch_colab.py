"""Colab launcher of the placer's batch scorer (GPU order H100 -> A100 -> L4, min CU balance 150).

    .venv/bin/python -I pipeline/results/w16_big1c_c3_placer/launch_colab.py --episodes full --dry-run
    .venv/bin/python -I pipeline/results/w16_big1c_c3_placer/launch_colab.py --episodes full \
        --session w16-c3-placer-score --max-cu-budget 40 --hard-cumulative-cu-cap 80     # needs the coordinator's GPU budget

Guards: every upload goes through `ColabSession.upload_file_chunked` (remote SHA-256 check), and the remote entry point
checks every model file again against the plan's SHA-256 before it imports a scorer. The remote job has a watchdog
(`--budget-seconds`: stop starting new chunks) under the client's hard timeout and stall timeout; the output directory
is tarred every 5 minutes and synced back, so a lost VM resumes from its finished chunks (`--resume-from`). The VM is
always stopped (`run_colab_job` -> `force_stop_session` in `finally`). The launcher refuses to finish a run whose
parity check fails.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import signal
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from pipeline import colab_job as CJ  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_DIR = OUT / "w16_big1c_c3_placer"
GPUS = ("H100", "A100", "L4")
MIN_CU = 150.0
REMOTE = "/content/c3"
CODE_DIRS = ("pipeline/c3_placer", "pipeline/subformula_ranker", "pipeline/orth_anacross")


def remote_command(stages: str, budget_seconds: int, resume: bool) -> str:
    """The detached remote job: an unbuffered scorer, a 5-minute partial-output sync loop that the EXIT trap kills
    before the final tarball is written, and the scorer's exit status preserved."""
    py = (f"cd /content/code && python -u -m pipeline.c3_placer.gpu_score --pack {REMOTE}/pack --inputs {REMOTE}/inputs "
          f"--out {REMOTE}/out --stages {shlex.quote(stages)} --budget-seconds {int(budget_seconds)}")
    body = (
        "set -u\n"
        f"mkdir -p {REMOTE}/out\n"
        + (f"tar xzf {REMOTE}/resume.tgz -C {REMOTE} || exit 3\n" if resume else "")
        # The sync loop polls a stop file every 5 s and exits on its own: killing it would orphan its `sleep`, which
        # keeps the job's output open (found by test_remote_shell_body_runs_and_stops_its_sync_loop).
        + f"rm -f {REMOTE}/.stop_sync\n"
        + f"( n=0; while [ ! -e {REMOTE}/.stop_sync ]; do sleep 5; n=$((n+5)); if [ $n -ge 300 ]; then n=0; "
          f"tar czf {REMOTE}/out_partial.tgz.tmp -C {REMOTE} out && mv {REMOTE}/out_partial.tgz.tmp "
          f"{REMOTE}/out_partial.tgz; fi; done ) &\n"
        "SYNC=$!\n"
        f"finish() {{ rc=$?; touch {REMOTE}/.stop_sync; wait $SYNC 2>/dev/null; tar czf {REMOTE}/out.tgz -C {REMOTE} out; exit $rc; }}\n"
        "trap finish EXIT\n"
        + py + "\n"
    )
    return "bash -c " + shlex.quote(body.replace("\\n", "\n"))


def remote_setup_script(upload_dests: list[str], remote_tarball: str = "/content/job_code.tar.gz") -> str:
    """Unpack the code, create every upload folder (uploads do not create parents), install whichever of rdkit /
    numba / pyarrow is missing (stock Colab has no rdkit), and require the subformula tokenizer's numba JIT."""
    dirs = sorted({"/content/code", "/content/job", f"{REMOTE}/out"} | {str(Path(d).parent) for d in upload_dests})
    return (
        "import importlib, pathlib, subprocess, sys, tarfile\n"
        f"for d in {dirs!r}:\n"
        "    pathlib.Path(d).mkdir(parents=True, exist_ok=True)\n"
        f"with tarfile.open({remote_tarball!r}, 'r:gz') as tf:\n"
        "    tf.extractall('/content/code')\n"
        "for rel in ('pipeline/c3_placer/gpu_score.py', 'pipeline/subformula_ranker/scorer.py',\n"
        "            'pipeline/orth_anacross/scoring.py', 'pipeline/isomer_rank/virtual_np_stage.py'):\n"
        "    assert pathlib.Path('/content/code', rel).is_file(), rel\n"
        "pkgs = []\n"
        "for mod, pip_name in (('rdkit', 'rdkit'), ('numba', 'numba'), ('pyarrow', 'pyarrow')):\n"
        "    try:\n"
        "        importlib.import_module(mod)\n"
        "    except ImportError:\n"
        "        pkgs.append(pip_name)\n"
        "if pkgs:\n"
        "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *pkgs], check=True)\n"
        "sys.path.insert(0, '/content/code')\n"
        "import rdkit, numba, pyarrow, torch\n"
        "from pipeline.subformula_ranker import tokenizer as _tok\n"
        "assert _tok._HAS_NUMBA is True, 'numba JIT must be active for the W13-C1 subformula tokenizer'\n"
        "assert torch.cuda.is_available(), 'no CUDA device'\n"
        "print('CODE_AND_DEPS_OK', rdkit.__version__, numba.__version__, pyarrow.__version__, torch.cuda.get_device_name(0), flush=True)\n"
    )


def _sigterm(*_):
    raise KeyboardInterrupt("SIGTERM")  # unwinds through run_colab_job's finally: force_stop_session


def build_plan(a) -> dict:
    up_path = OUT_DIR / f"gpu_uploads_{a.episodes}.json"
    if not up_path.is_file():
        raise SystemExit(f"{up_path} missing: run prepare_gpu_pack.py --episodes {a.episodes} first")
    uploads = json.loads(up_path.read_text())
    missing = [u["local"] for u in uploads if not Path(u["local"]).is_file() or u["bytes"] is None]
    if missing:
        raise SystemExit(f"upload files missing: {missing}")
    stale = [u["local"] for u in uploads if Path(u["local"]).stat().st_size != u["bytes"]]
    if stale:
        raise SystemExit(f"upload files changed since the pack was prepared: {stale}")
    files = [(u["local"], f"{REMOTE}/{u['dest']}") for u in uploads]
    resume = None
    if a.resume_from:
        resume = OUT_DIR / f"resume_{a.episodes}.tgz"
        with tarfile.open(resume, "w:gz") as tf:
            tf.add(a.resume_from, arcname="out")
        files.append((str(resume), f"{REMOTE}/resume.tgz"))
    out = Path(a.out_dir or OUT_DIR / f"colab_{a.session}")
    return {"uploads": uploads, "files": files, "resume": resume, "out": out,
            "upload_bytes": int(sum(u["bytes"] for u in uploads))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="full")
    ap.add_argument("--session", default="w16-c3-placer-score")
    ap.add_argument("--stages", default=None, help="default: the pack's own stages (plan.json)")
    ap.add_argument("--timeout-seconds", type=int, default=7200)
    ap.add_argument("--stall-timeout-seconds", type=int, default=1200)
    ap.add_argument("--max-cu-budget", type=float, default=40.0)
    ap.add_argument("--hard-cumulative-cu-cap", type=float, default=80.0)
    ap.add_argument("--resume-from", type=Path, default=None, help="local out dir of an interrupted run")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--record-out", type=Path, default=None, help="where the launch record goes (default: results dir)")
    a = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, _sigterm)
    if not a.session.strip():
        raise SystemExit("--session must name the Colab session")
    p = build_plan(a)
    budget_s = max(600, a.timeout_seconds - 900)  # the remote watchdog stops 15 min before the client's hard timeout
    plan = json.loads((OUT_DIR / f"gpu_pack_{a.episodes}" / "plan.json").read_text())
    stages = a.stages or ",".join(plan["stages"])
    cmd = remote_command(stages, budget_s, p["resume"] is not None)
    res = CJ.run_colab_job(
        session=a.session, remote_cmd=cmd, out_dir=p["out"], gpu=GPUS[0], fallback_gpu=list(GPUS[1:]),
        timeout_seconds=a.timeout_seconds, stall_timeout_seconds=a.stall_timeout_seconds,
        max_cu_budget=a.max_cu_budget, hard_cumulative_cu_cap=a.hard_cumulative_cu_cap, min_cu=MIN_CU,
        upload_files=p["files"], download_artifacts=[(f"{REMOTE}/out.tgz", p["out"] / "out.tgz")],
        sync_checkpoints_during_poll=True,
        checkpoint_sync_paths=[(f"{REMOTE}/out_partial.tgz", p["out"] / "out_partial.tgz")],
        job_prefix="/content/job/c3_placer", extra_include_dirs=CODE_DIRS,
        remote_setup_script=remote_setup_script([d for _, d in p["files"]]), dry_run=a.dry_run)
    res["upload_bytes"] = p["upload_bytes"]
    res["n_uploads"] = len(p["files"])
    res["gpus"] = list(GPUS)
    res["min_cu"] = MIN_CU
    res["stages"] = stages
    rec = a.record_out or HERE / f"colab_{'dryrun' if a.dry_run else 'run'}_{a.episodes}.json"
    keep = {k: v for k, v in res.items() if k not in ("tarball_path", "ledger_path")}
    if a.dry_run:
        rec.write_text(json.dumps(keep, indent=2, default=str) + "\n")
        print(json.dumps({k: keep[k] for k in ("status", "gpus", "max_cu_budget", "n_uploads", "upload_bytes", "stages")}))
        return 0 if res.get("status") == "ok" else 1
    tgz = p["out"] / "out.tgz"
    if not tgz.is_file():
        rec.write_text(json.dumps(keep, indent=2, default=str) + "\n")
        raise SystemExit(f"no output tarball; resume with --resume-from on {p['out']}/out_partial.tgz contents")
    with tarfile.open(tgz) as tf:
        tf.extractall(p["out"], filter="data")
    st = json.loads((p["out"] / "out" / "status.json").read_text())
    keep["remote_status"] = st
    rec.write_text(json.dumps(keep, indent=2, default=str) + "\n")
    if not st.get("complete"):
        raise SystemExit("watchdog stopped the run before every chunk finished; resume with --resume-from")
    if not st.get("parity", {}).get("passed"):
        raise SystemExit(f"parity FAILED: {json.dumps(st.get('parity'))}")
    print(json.dumps({"parity": st["parity"], "stages": st["stages"], "seconds": st["seconds"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
