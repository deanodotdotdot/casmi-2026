"""Deliverable 4b: Audited-style Colab GPU launcher for `w16-haystack-recog` (STOPPED at 0.0 CU in prep).

    .venv/bin/python -I pipeline/haystack_recog/launch_colab_haystack.py --dry-run
    .venv/bin/python -I pipeline/haystack_recog/launch_colab_haystack.py \
        --confirm-gpu-spend --reviewer-pass-record <file with "VERDICT: PASS" and audited commit>

Safety gates (modeled on Track Z7's audited `launch_colab_verifier.py`):
  1. Mandatory `--confirm-gpu-spend` + `--reviewer-pass-record` commit-SHA gate (`VERDICT: PASS`, clean tree).
  2. Strict session isolation: ONLY `w16-haystack-recog` (or `w16-haystack-recog-<suffix>`), isolated `--config`
     under `<out-dir>/colab_meta/` (matching `colab_job.py`), never touching peer sessions.
  3. Zero-answer-label pack check (`contains_answers: false`, zero label columns) + SHA-256 upload verification.
  4. Hard cumulative CU cap (`--cu-cap`, default 25.0 CU, max 28.0 CU), `MIN_CU_BALANCE_GUARD = 150.0`,
     `MAX_ACTIVE_SESSIONS = 6`, GPU ladder (`A100 -> L4`, looping `--max-rounds` on transient allocation misses).
  5. Remote `--budget-seconds` stop margin + detached shell watchdog (`setsid`) + `EXIT` trap `colab stop`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import tarfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.haystack_recog import common as C  # noqa: E402

SESSION = "w16-haystack-recog"
PEER_SESSIONS = (
    "w16b-z7-verifier",
    "w16-big1d-dn3-div",
    "w16-big1d-dn3",
    "w16-big1d-dn2",
    "w16-big1d-dn",
    "w16-c3-placer-p4",
    "w16-c3-placer-p3",
    "w16-c3-placer-p2",
    "w16-c3-placer-score",
    "w16b-z1-divdec",
    "w16b-z5-brics",
    "w16b-z6-formulas",
    "w16-c3-sub1-live",
)
GPUS = ("A100", "L4")
CU_CAP_DEFAULT = 25.0
CU_CAP_MAX = 28.0
MAX_ROUNDS_DEFAULT = 30
MAX_ROUNDS_LIMIT = 60
RETRY_PAUSE_DEFAULT = 60
MIN_CU_BALANCE_GUARD = 150.0
MAX_ACTIVE_SESSIONS = 6
TIMEOUT_MARGIN = 1.3
REMOTE_STOP_MARGIN_S = 600
REMOTE = "/content/haystack"
JOB_PREFIX = "/content/job/w16_haystack_recog"
CODE_DIRS = ("pipeline/c3_placer", "pipeline/subformula_ranker", "pipeline/orth_anacross")
GATED_PATHS = (
    "pipeline/haystack_recog",
    "pipeline/c3_placer",
    "pipeline/subformula_ranker",
    "pipeline/orth_anacross",
    "pipeline/isomer_rank/virtual_np_stage.py",
    "pipeline/colab_job.py",
    "pipeline/colab_client.py",
)
PACK_DEFAULT = C.WORK / "haystack_gpu_pack"
UPLOADS_DEFAULT = C.WORK / "haystack_uploads.json"
FORBIDDEN_LABEL_COLS = frozenset(
    {"is_truth", "is_answer", "answer", "truth", "answer_ckey", "truth_smiles", "is_adversarial_regio", "tanimoto_to_truth"}
)

# Measured rates of `pipeline.c3_placer.gpu_score` from Big 1C P2/P3/P4 runs (same audited source as Track Z7).
RATES = {
    "A100": {"spectral_s_per_row": 0.029, "w13c1_s_per_row": 0.0052, "anacross_jobs_per_s": 5500.0},
    "L4": {"spectral_s_per_row": 0.037, "w13c1_s_per_row": 0.0061, "anacross_jobs_per_s": 2077.0},
    "T4": {"spectral_s_per_row": 0.053, "w13c1_s_per_row": 0.0059, "anacross_jobs_per_s": 828.0},
}
OVERHEAD_S = 1945.0
RATE_SOURCES = {
    "A100": "w16-c3-placer-p2 (ledger 1,659 s, poll 978 s)",
    "T4": "w16-c3-placer-p3 (2,660 s, 1,803 s)",
    "L4": "w16-c3-placer-p4 (2,938 s, 993 s)",
}
VERDICT_LINE = r"^(?:\s*(?:@[\w.-]+|\[[\w -]+\]|[^\w\s@\[]+))*\s*VERDICT:\s*{}\b"


def check_session(name: str) -> str:
    s = str(name).strip()
    if s in PEER_SESSIONS:
        raise SystemExit(f"refusing a peer Colab session name: {s}")
    if not (s == SESSION or re.fullmatch(re.escape(SESSION) + r"-[a-z0-9]{1,12}", s)):
        raise SystemExit(f"refusing session {s!r}: must be {SESSION!r} or {SESSION}-<suffix>")
    return s


def check_review(path: Path | None, *, root: Path = ROOT) -> dict[str, Any]:
    if path is None or not Path(path).is_file():
        raise SystemExit("a GPU run needs --reviewer-pass-record <file> (pre-GPU reviewer record)")
    text = Path(path).read_text(errors="replace")
    if not re.search(VERDICT_LINE.format("PASS"), text, flags=re.M):
        raise SystemExit(f"{path}: no 'VERDICT: PASS' line")
    if re.search(VERDICT_LINE.format("BLOCKED"), text, flags=re.M):
        raise SystemExit(f"{path}: the record also says BLOCKED")
    git = ["git", "--no-optional-locks", "-C", str(root)]
    for sha in dict.fromkeys(re.findall(r"\b[0-9a-f]{8,40}\b", text)):
        r = subprocess.run([*git, "rev-parse", "--verify", "--quiet", f"{sha}^{{commit}}"], capture_output=True, text=True)
        if r.returncode != 0:
            continue
        full = r.stdout.strip()
        d = subprocess.run([*git, "diff", "--quiet", full, "HEAD", "--", *GATED_PATHS])
        dirty = subprocess.run([*git, "diff", "--quiet", "HEAD", "--", *GATED_PATHS])
        if d.returncode == 0 and dirty.returncode == 0:
            return {"record": str(path), "commit": full, "sha256": C.sha256_file(Path(path))}
    raise SystemExit(f"{path}: no audited commit whose gated paths match clean HEAD")


def check_pack(pack: Path, uploads_path: Path, *, rehash: bool = True) -> dict[str, Any]:
    import pyarrow.parquet as pq

    from pipeline.c3_placer.gpu_score import sha256_file

    plan = json.loads((pack / "plan.json").read_text())
    if plan.get("contains_answers") is not False:
        raise SystemExit("plan.json must say contains_answers: false")
    cols = set(pq.read_schema(pack / "manifest.parquet").names)
    leaked = cols & FORBIDDEN_LABEL_COLS
    if leaked:
        raise SystemExit(f"manifest carries forbidden label columns: {sorted(leaked)}")
    uploads = json.loads(Path(uploads_path).read_text())
    bad = []
    for u in uploads:
        p = Path(u["local"])
        if not p.is_file():
            bad.append(f"missing {p}")
        elif p.stat().st_size != u["bytes"]:
            bad.append(f"size changed {p}")
        elif rehash and sha256_file(p) != u["sha256"]:
            bad.append(f"sha256 changed {p}")
    if bad:
        raise SystemExit("upload check failed: " + "; ".join(bad[:5]))
    return {
        "plan": plan,
        "uploads": uploads,
        "upload_bytes": int(sum(u["bytes"] for u in uploads)),
        "rehashed": bool(rehash),
    }


def projection(plan: dict[str, Any], gpu: str) -> dict[str, Any]:
    from pipeline.colab_client import APPROX_CU_PER_HR

    r = RATES[gpu]
    ana = plan.get("anacross") or {}
    jobs = int(ana.get("jobs") or 0) if plan.get("anacross_bundles") else 0
    s_spec = plan["need_spectral"] * r["spectral_s_per_row"]
    s_w13 = plan["need_w13c1"] * r["w13c1_s_per_row"]
    s_ana = 2 * jobs / r["anacross_jobs_per_s"]
    job = s_spec + s_w13 + s_ana + 60.0
    rate = float(APPROX_CU_PER_HR[gpu])
    total = job + OVERHEAD_S
    return {
        "gpu": gpu,
        "spectral_s": round(s_spec, 1),
        "w13c1_s": round(s_w13, 1),
        "anacross_s": round(s_ana, 1),
        "job_s": round(job, 1),
        "overhead_s": OVERHEAD_S,
        "total_s": round(total, 1),
        "cu_per_hr": rate,
        "projected_cu": round(total / 3600.0 * rate, 3),
        "rate_source": RATE_SOURCES[gpu],
    }


def ladder(plan: dict[str, Any], gpus: list[str], cap: float, prior_cu: float = 0.0) -> list[dict[str, Any]]:
    from pipeline.colab_client import APPROX_CU_PER_HR, MAX_LONG_TIMEOUT_SECONDS

    out = []
    for g in gpus:
        rate = float(APPROX_CU_PER_HR[g])
        left = cap - prior_cu - 0.01
        session_s = int(max(0.0, left) / rate * 3600.0)
        timeout = int(min(session_s - OVERHEAD_S, MAX_LONG_TIMEOUT_SECONDS))
        p = projection(plan, g)
        budget = max(0, timeout - REMOTE_STOP_MARGIN_S)
        need = p["job_s"] * TIMEOUT_MARGIN
        ok = budget >= need and budget >= 900
        out.append(
            {
                **p,
                "session_s": session_s,
                "timeout_s": max(timeout, 0),
                "budget_s": budget,
                "needed_s": round(need, 1),
                "budget_margin": round(budget / max(p["job_s"], 1.0), 3),
                "overhead_cu": round(OVERHEAD_S / 3600.0 * rate, 4),
                "poll_budget_cu": round(max(timeout, 0) / 3600.0 * rate + 0.001, 4),
                "try": bool(ok),
                "reason": "fits"
                if ok
                else f"remote budget {budget}s < {round(need)}s needed ({TIMEOUT_MARGIN}x projected {p['job_s']}s job)",
            }
        )
    return out


def remote_command(stages: str, budget_seconds: int, resume: bool, *, remote: str = REMOTE) -> str:
    cmd = (
        f"cd /content/code && python -u -m pipeline.c3_placer.gpu_score --pack {remote}/pack "
        f"--inputs {remote}/inputs --out {remote}/out --stages {shlex.quote(stages)} "
        f"--budget-seconds {int(budget_seconds)}"
    )
    py = f"{{ {cmd}; }} 2>&1 | tee -a {remote}/out/haystack_live.log"
    body = (
        "set -u -o pipefail\n"
        f"mkdir -p {remote}/out\n"
        + (f"tar xzf {remote}/resume.tgz -C {remote} || exit 3\n" if resume else "")
        + f"rm -f {remote}/.stop_sync\n"
        + f"( n=0; while [ ! -e {remote}/.stop_sync ]; do sleep 5; n=$((n+5)); if [ $n -ge 300 ]; then n=0; "
        f"tar czf {remote}/out_partial.tgz.tmp -C {remote} --exclude='*.tmp' out && mv {remote}/out_partial.tgz.tmp "
        f"{remote}/out_partial.tgz; fi; done ) &\n"
        "SYNC=$!\n"
        f"finish() {{ rc=$?; touch {remote}/.stop_sync; wait $SYNC 2>/dev/null; "
        f"tar czf {remote}/out.tgz -C {remote} --exclude='*.tmp' out; exit $rc; }}\n"
        "trap finish EXIT\n"
        + py
        + "\n"
    )
    return "bash -c " + shlex.quote(body)


def remote_setup_script(upload_dests: list[str], remote_tarball: str = "/content/job_code.tar.gz") -> str:
    dirs = sorted({"/content/code", "/content/job", f"{REMOTE}/out"} | {str(Path(d).parent) for d in upload_dests})
    return (
        "import importlib, pathlib, subprocess, sys, tarfile\n"
        f"for d in {dirs!r}:\n"
        "    pathlib.Path(d).mkdir(parents=True, exist_ok=True)\n"
        f"with tarfile.open({remote_tarball!r}, 'r:gz') as tf:\n"
        "    tf.extractall('/content/code')\n"
        "for rel in ('pipeline/c3_placer/gpu_score.py', 'pipeline/c3_placer/anacross_pack.py',\n"
        "            'pipeline/subformula_ranker/scorer.py', 'pipeline/orth_anacross/scoring.py',\n"
        "            'pipeline/isomer_rank/virtual_np_stage.py'):\n"
        "    assert pathlib.Path('/content/code', rel).is_file(), rel\n"
        "pkgs = []\n"
        "for mod, pip_name in (('rdkit', 'rdkit'), ('numba', 'numba'), ('pyarrow', 'pyarrow')):\n"
        "    try:\n"
        "        importlib.import_module(mod)\n"
        "    except ImportError:\n"
        "        pkgs.append(pip_name)\n"
        "if pkgs:\n"
        "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *pkgs], check=True, timeout=600)\n"
        "sys.path.insert(0, '/content/code')\n"
        "import rdkit, numba, pyarrow, torch\n"
        "from pipeline.subformula_ranker import tokenizer as _tok\n"
        "assert _tok._HAS_NUMBA is True, 'numba JIT must be active for W13-C1'\n"
        "assert torch.cuda.is_available(), 'no CUDA device'\n"
        "print('CODE_AND_DEPS_OK', rdkit.__version__, numba.__version__, pyarrow.__version__, "
        "torch.cuda.get_device_name(0), flush=True)\n"
    )


def start_watchdog(session: str, config: Path, seconds: int, log_path: Path) -> subprocess.Popen:
    from pipeline.colab_client import build_stop_cmd

    stop = " ".join(shlex.quote(x) for x in build_stop_cmd(session, config))
    script = f'sleep {int(seconds)}; echo "$(date -u +%FT%TZ) watchdog stop"; timeout 60 {stop}'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log_path, "ab")
    return subprocess.Popen(
        ["bash", "-c", script], stdin=subprocess.DEVNULL, stdout=fh, stderr=fh, start_new_session=True
    )


def cancel_watchdog(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass


def _sigterm(*_):
    raise KeyboardInterrupt("SIGTERM")


_POST_ALLOC_ERROR_TOKENS = (
    "remote job failed",
    "remote job exceeded",
    "remote job stalled",
    "upload",
    "download",
    "colab exec failed",
    "remote input verification failed",
)
_PRE_ALLOC_TRANSIENT_TOKENS = (
    "could not allocate colab session",
    "active colab assignment",
    "503 service unavailable",
    "service unavailable",
)


def _is_transient_alloc_error(exc: Exception) -> bool:
    """Return True ONLY for genuine pre-allocation Colab capacity/availability errors.
    Fails closed on any post-allocation error token anywhere in `str(exc)` and inspects
    only the first line for pre-allocation tokens."""
    full = str(exc).lower()
    if any(tok in full for tok in _POST_ALLOC_ERROR_TOKENS):
        return False
    first_line = full.splitlines()[0] if full else ""
    return any(tok in first_line for tok in _PRE_ALLOC_TRANSIENT_TOKENS)


def main(argv: list[str] | None = None) -> int:
    from pipeline import colab_job as CJ
    from pipeline.colab_client import session_config_path

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", default=SESSION)
    ap.add_argument("--gpus", default=",".join(GPUS))
    ap.add_argument("--cu-cap", type=float, default=CU_CAP_DEFAULT)
    ap.add_argument("--max-rounds", type=int, default=MAX_ROUNDS_DEFAULT)
    ap.add_argument("--retry-pause-seconds", type=int, default=RETRY_PAUSE_DEFAULT)
    ap.add_argument("--pack", type=Path, default=PACK_DEFAULT)
    ap.add_argument("--uploads", type=Path, default=UPLOADS_DEFAULT)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--resume-from", type=Path, default=None)
    ap.add_argument("--stall-timeout-seconds", type=int, default=1200)
    ap.add_argument("--confirm-gpu-spend", action="store_true")
    ap.add_argument("--reviewer-pass-record", type=Path, default=None)
    ap.add_argument("--no-rehash", action="store_true", help="dry run only: skip re-hashing uploads")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--record-out", type=Path, default=None)
    a = ap.parse_args(argv)

    session = check_session(a.session)
    if a.cu_cap <= 0 or a.cu_cap > CU_CAP_MAX:
        raise SystemExit(f"--cu-cap must be in (0, {CU_CAP_MAX}]")
    if a.max_rounds < 1 or a.max_rounds > MAX_ROUNDS_LIMIT:
        raise SystemExit(f"--max-rounds must be in [1, {MAX_ROUNDS_LIMIT}]")
    if a.retry_pause_seconds < 0:
        raise SystemExit("--retry-pause-seconds must be >= 0")
    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
    if not gpus or set(gpus) - set(RATES):
        raise SystemExit(f"--gpus must be a subset of {','.join(RATES)}")

    gate = None
    if not a.dry_run:
        if not a.confirm_gpu_spend:
            raise SystemExit("a GPU run needs --confirm-gpu-spend (and coordinator approval)")
        if a.no_rehash:
            raise SystemExit("--no-rehash is for dry runs only")
        gate = check_review(a.reviewer_pass_record)

    pk = check_pack(a.pack, a.uploads, rehash=not a.no_rehash)
    plan = pk["plan"]
    out = Path(a.out_dir or (C.WORK / f"colab_{session}"))
    meta_dir = out / "colab_meta"
    ledger = out / "colab_cu_ledger.jsonl"
    files = [(u["local"], f"{REMOTE}/{u['dest']}") for u in pk["uploads"]]
    if a.resume_from:
        resume = out / "resume.tgz"
        out.mkdir(parents=True, exist_ok=True)
        with tarfile.open(resume, "w:gz") as tf:
            tf.add(a.resume_from, arcname="out")
        files.append((str(resume), f"{REMOTE}/resume.tgz"))

    stages = ",".join(plan["stages"])
    rec: dict[str, Any] = {
        "schema": "w16_haystack_recog_colab_launch/v1",
        "session": session,
        "gpus": gpus,
        "cu_cap": a.cu_cap,
        "max_rounds": a.max_rounds,
        "retry_pause_seconds": a.retry_pause_seconds,
        "min_cu_balance_guard": MIN_CU_BALANCE_GUARD,
        "max_active_sessions": MAX_ACTIVE_SESSIONS,
        "stages": stages,
        "n_uploads": len(files),
        "upload_bytes": pk["upload_bytes"],
        "uploads_rehashed": pk["rehashed"],
        "contains_answers": plan["contains_answers"],
        "review_gate": gate,
        "dry_run": bool(a.dry_run),
        "pack": {
            k: plan.get(k)
            for k in ("n_queries", "pool_rows", "blind_rows", "manifest_rows", "need_w13c1", "need_spectral", "parity_rows")
        },
        "config_path": str(session_config_path(session, meta_dir)),
        "attempts": [],
    }
    rec_path = a.record_out or (C.RESULTS / f"colab_{'dryrun' if a.dry_run else 'run'}_haystack.json")
    signal.signal(signal.SIGTERM, _sigterm)
    prior_cu = float(CJ.read_cumulative_cu(ledger))
    lad = ladder(plan, gpus, a.cu_cap, prior_cu)
    rec["ladder"] = lad
    if not any(x["try"] for x in lad):
        C.dump_json(rec_path, rec)
        raise SystemExit("no GPU of the ladder fits the CU cap; nothing was allocated")

    if a.dry_run:
        for x in lad:
            if not x["try"]:
                continue
            res = CJ.run_colab_job(
                session=session,
                remote_cmd=remote_command(stages, x["budget_s"], bool(a.resume_from)),
                out_dir=out / "dry_run",
                gpu=x["gpu"],
                fallback_gpu=None,
                timeout_seconds=x["timeout_s"],
                stall_timeout_seconds=a.stall_timeout_seconds,
                max_cu_budget=x["poll_budget_cu"],
                hard_cumulative_cu_cap=a.cu_cap,
                startup_buffer_cu=x["overhead_cu"],
                min_cu=MIN_CU_BALANCE_GUARD,
                max_active_sessions=MAX_ACTIVE_SESSIONS,
                upload_files=files,
                download_artifacts=[(f"{REMOTE}/out.tgz", out / "out.tgz")],
                sync_checkpoints_during_poll=True,
                checkpoint_sync_paths=[(f"{REMOTE}/out_partial.tgz", out / "out_partial.tgz")],
                job_prefix=JOB_PREFIX,
                extra_include_dirs=CODE_DIRS,
                remote_setup_script=remote_setup_script([d for _, d in files]),
                dry_run=True,
            )
            rec["attempts"].append({k: v for k, v in res.items() if k not in ("tarball_path", "ledger_path")})
        rec["status"] = "dry_run_ok" if all(t.get("status") == "ok" for t in rec["attempts"]) else "dry_run_failed"
        C.dump_json(rec_path, rec)
        C.log(json.dumps({k: rec[k] for k in ("status", "session", "gpus", "cu_cap", "max_rounds", "retry_pause_seconds", "n_uploads", "upload_bytes", "stages")}))
        return 0 if rec["status"] == "dry_run_ok" else 1

    result = None
    try:
        for round_idx in range(1, a.max_rounds + 1):
            round_had_alloc_retry = False
            any_fitted = False
            for g in gpus:
                x = next(y for y in ladder(plan, [g], a.cu_cap, float(CJ.read_cumulative_cu(ledger))))
                if not x["try"]:
                    rec["attempts"].append({"round": round_idx, "gpu": g, "skipped": x["reason"]})
                    continue
                any_fitted = True
                cfg = session_config_path(session, meta_dir)
                wd = start_watchdog(session, cfg, x["session_s"], out / "watchdog.log")
                try:
                    res = CJ.run_colab_job(
                        session=session,
                        remote_cmd=remote_command(stages, x["budget_s"], bool(a.resume_from)),
                        out_dir=out,
                        gpu=g,
                        fallback_gpu=None,
                        timeout_seconds=x["timeout_s"],
                        stall_timeout_seconds=a.stall_timeout_seconds,
                        max_cu_budget=x["poll_budget_cu"],
                        hard_cumulative_cu_cap=a.cu_cap,
                        startup_buffer_cu=x["overhead_cu"],
                        min_cu=MIN_CU_BALANCE_GUARD,
                        max_active_sessions=MAX_ACTIVE_SESSIONS,
                        upload_files=files,
                        download_artifacts=[(f"{REMOTE}/out.tgz", out / "out.tgz")],
                        sync_checkpoints_during_poll=True,
                        checkpoint_sync_paths=[(f"{REMOTE}/out_partial.tgz", out / "out_partial.tgz")],
                        job_prefix=JOB_PREFIX,
                        extra_include_dirs=CODE_DIRS,
                        remote_setup_script=remote_setup_script([d for _, d in files]),
                        dry_run=False,
                    )
                    rec["attempts"].append(
                        {"round": round_idx, **{k: v for k, v in res.items() if k not in ("tarball_path", "ledger_path")}}
                    )
                    result = res
                    break
                except RuntimeError as exc:
                    rec["attempts"].append({"round": round_idx, "gpu": g, "error": str(exc)[-600:]})
                    if not _is_transient_alloc_error(exc):
                        raise
                    round_had_alloc_retry = True
                    CJ.force_stop_session(session, meta_dir)
                finally:
                    cancel_watchdog(wd)
            if result is not None or not any_fitted:
                break
            if round_had_alloc_retry and round_idx < a.max_rounds and a.retry_pause_seconds > 0:
                C.log(f"Round {round_idx}/{a.max_rounds}: transient allocation miss; pausing {a.retry_pause_seconds}s before retry...")
                time.sleep(a.retry_pause_seconds)
    finally:
        CJ.force_stop_session(session, meta_dir)
        rec["ledger_cu"] = float(CJ.read_cumulative_cu(ledger))
        C.dump_json(rec_path, rec)

    if result is None:
        raise SystemExit("no GPU allocated")
    tgz = out / "out.tgz"
    if not tgz.is_file():
        raise SystemExit(f"no output tarball; resume from {out}/out_partial.tgz")
    with tarfile.open(tgz) as tf:
        tf.extractall(out, filter="data")
    st = json.loads((out / "out" / "status.json").read_text())
    rec["remote_status"] = st
    C.dump_json(rec_path, rec)
    if not st.get("complete") or not st.get("parity", {}).get("passed"):
        raise SystemExit(f"remote run incomplete or parity failed: {st}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
