"""Colab GPU launcher for `w16-haystack-10k` (STOPPED at 0.0 CU until pre-GPU audit PASS).

    .venv/bin/python -I pipeline/haystack_10k/launch_colab_10k.py --dry-run
    .venv/bin/python -I pipeline/haystack_10k/launch_colab_10k.py \
        --confirm-gpu-spend --reviewer-pass-record <file with "VERDICT: PASS" and audited commit>

Safety gates:
  1. Mandatory `--confirm-gpu-spend` + `--reviewer-pass-record` commit-SHA gate (`VERDICT: PASS`, clean tree).
  2. Strict session isolation: ONLY `w16-haystack-10k` (or `w16-haystack-10k-<suffix>`), never touching peer sessions.
  3. Zero-answer-label pack check (`contains_answers: false`, zero forbidden label columns) + SHA-256 upload verification.
  4. Hard cumulative CU cap (`--cu-cap`, default 15.0 CU, max 20.0 CU), `MIN_CU_BALANCE_GUARD = 150.0`,
     `MAX_ACTIVE_SESSIONS = 6`, GPU ladder (`L4,A100`).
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
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.haystack_10k import FORBIDDEN_LABEL_COLS, RESULTS, WORK  # noqa: E402
from pipeline.haystack_recog import common as C  # noqa: E402
from pipeline.haystack_recog import launch_colab_haystack as L1K  # noqa: E402

SESSION = "w16-haystack-10k"
PEER_SESSIONS = L1K.PEER_SESSIONS + ("w16-haystack-recog", "w16-w1a-rerank", "w16-w1a-v2-search")
GPUS = ("L4", "A100")
CU_CAP_DEFAULT = 15.0
CU_CAP_MAX = 20.0
MAX_ROUNDS_DEFAULT = 30
MAX_ROUNDS_LIMIT = 60
RETRY_PAUSE_DEFAULT = 60
MIN_CU_BALANCE_GUARD = 150.0
MAX_ACTIVE_SESSIONS = 6
TIMEOUT_MARGIN = 1.3
REMOTE_STOP_MARGIN_S = 600
REMOTE = "/content/haystack10k"
JOB_PREFIX = "/content/job/w16_haystack_10k"
CODE_FILES = (
    "pipeline/gpu_accel.py",
    "pipeline/amp_utils.py",
    "pipeline/multi_gpu.py",
    "pipeline/evaluation/orthogonal_scorecard.py",
    "pipeline/results/combiner_v2/combiner_v2.json",
)
CODE_DIRS = (
    "pipeline/haystack_10k",
    "pipeline/tier1_fast",
    "pipeline/fast_chem",
    "pipeline/c3_placer",
    "pipeline/subformula_ranker",
    "pipeline/orth_anacross",
)
GATED_PATHS = (
    "pipeline/haystack_10k",
    "pipeline/tier1_fast",
    "pipeline/fast_chem",
    "pipeline/c3_placer",
    "pipeline/subformula_ranker",
    "pipeline/orth_anacross",
    "pipeline/gpu_accel.py",
    "pipeline/amp_utils.py",
    "pipeline/multi_gpu.py",
    "pipeline/evaluation/orthogonal_scorecard.py",
    "pipeline/colab_job.py",
    "pipeline/colab_client.py",
)
PACK_DEFAULT = WORK / "haystack_10k_gpu_pack"
UPLOADS_DEFAULT = WORK / "haystack_10k_uploads.json"

# Accelerated L4/A100 rates from merged w16-perf-tier1-cpp & w16-perf-verifiers-gpu benchmarks.
RATES_10K = {
    "L4": {
        "ens4_mols_per_s": 80_000.0,
        "w13c1_mols_per_s": 10_000.0,
        "flare_mols_per_s": 9_000.0,
        "glacier_mols_per_s": 300.0,
        "anacross_mols_per_s": 1_200.0,
    },
    "A100": {
        "ens4_mols_per_s": 140_000.0,
        "w13c1_mols_per_s": 16_000.0,
        "flare_mols_per_s": 15_000.0,
        "glacier_mols_per_s": 450.0,
        "anacross_mols_per_s": 2_000.0,
    },
}
OVERHEAD_S = 1200.0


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
    if not re.search(L1K.VERDICT_LINE.format("PASS"), text, flags=re.M):
        raise SystemExit(f"{path}: no 'VERDICT: PASS' line")
    if re.search(L1K.VERDICT_LINE.format("BLOCKED"), text, flags=re.M):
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

    r = RATES_10K[gpu]
    n_p1 = int(plan["manifest_rows"])
    n_p2 = int(plan.get("est_phase2_rows") or min(n_p1, 450_000))
    s_ens4 = n_p1 / r["ens4_mols_per_s"]
    s_w13 = n_p1 / r["w13c1_mols_per_s"]
    s_fl2 = n_p1 / r["flare_mols_per_s"]
    s_gl = n_p2 / r["glacier_mols_per_s"]
    s_fl1 = n_p2 / r["flare_mols_per_s"]
    s_ana = n_p2 / r["anacross_mols_per_s"]
    job = s_ens4 + s_w13 + s_fl2 + s_gl + s_fl1 + s_ana + 120.0
    rate = float(APPROX_CU_PER_HR[gpu])
    total = job + OVERHEAD_S
    return {
        "gpu": gpu,
        "phase1_s": round(s_ens4 + s_w13 + s_fl2, 1),
        "phase2_s": round(s_gl + s_fl1 + s_ana, 1),
        "job_s": round(job, 1),
        "overhead_s": OVERHEAD_S,
        "total_s": round(total, 1),
        "cu_per_hr": rate,
        "projected_cu": round(total / 3600.0 * rate, 3),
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


def remote_command(
    budget_seconds: int,
    resume: bool,
    *,
    resume_prior_fingerprint: str = "",
    remote: str = REMOTE,
) -> str:
    extra_fp = (
        f" --resume-prior-fingerprint {shlex.quote(resume_prior_fingerprint.strip())}"
        if str(resume_prior_fingerprint).strip()
        else ""
    )
    cmd = (
        f"cd /content/code && python -u -m pipeline.haystack_10k.remote_10k "
        f"--pack {remote}/pack --inputs {remote}/inputs --out {remote}/out "
        f"--processes 10 --budget-seconds {int(budget_seconds)}{extra_fp}"
    )
    py = f"{{ {cmd}; }} 2>&1 | tee -a {remote}/out/haystack10k_live.log"
    body = (
        "set -u -o pipefail\n"
        f"mkdir -p {remote}/out\n"
        + (f"tar xzf {remote}/resume.tgz -C {remote} || exit 3\n" if resume else "")
        + f"rm -f {remote}/.stop_sync\n"
        + f"( n=0; while [ ! -e {remote}/.stop_sync ]; do sleep 5; n=$((n+5)); if [ $n -ge 300 ]; then n=0; "
        f"flock -n {remote}/.out_partial.lock bash -c '"
        f"tmp=\"{remote}/out_partial.$$.$(date +%s%N).tgz.tmp\"; "
        f"tar --warning=no-file-changed -czf \"$tmp\" -C {remote} "
        f"--exclude=\"*.tmp\" --exclude=\"out/glacier_chunks/_glacier_cache\" out && "
        f"mv \"$tmp\" {remote}/out_partial.tgz || rm -f \"$tmp\"'; fi; done ) &\n"
        "SYNC=$!\n"
        f"finish() {{ rc=$?; touch {remote}/.stop_sync; wait $SYNC 2>/dev/null; "
        f"tar --warning=no-file-changed -czf {remote}/out.tgz -C {remote} "
        f"--exclude='*.tmp' --exclude='out/glacier_chunks/_glacier_cache' out && "
        f"sha256sum {remote}/out.tgz | awk '{{print $1}}' > {remote}/out.tgz.sha256; exit $rc; }}\n"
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
        "for rel in ('pipeline/haystack_10k/remote_10k.py', 'pipeline/tier1_fast/scorer.py',\n"
        "            'pipeline/gpu_accel.py', 'pipeline/amp_utils.py', 'pipeline/multi_gpu.py',\n"
        "            'pipeline/evaluation/orthogonal_scorecard.py',\n"
        "            'pipeline/results/combiner_v2/combiner_v2.json',\n"
        "            'pipeline/subformula_ranker/scorer.py', 'pipeline/orth_anacross/prod_scorer.py'):\n"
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


def main(argv: Sequence[str] | None = None) -> int:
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
    ap.add_argument("--resume-prior-fingerprint", default="")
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
    if not gpus or set(gpus) - set(RATES_10K):
        raise SystemExit(f"--gpus must be a subset of {','.join(RATES_10K)}")

    gate = None
    if not a.dry_run:
        if not a.confirm_gpu_spend:
            raise SystemExit("a GPU run needs --confirm-gpu-spend (and coordinator approval)")
        if a.no_rehash:
            raise SystemExit("--no-rehash is for dry runs only")
        gate = check_review(a.reviewer_pass_record)

    pk = check_pack(a.pack, a.uploads, rehash=not a.no_rehash)
    plan = pk["plan"]
    out = Path(a.out_dir or (WORK / f"colab_{session}"))
    meta_dir = out / "colab_meta"
    ledger = out / "colab_cu_ledger.jsonl"
    files = [(u["local"], f"{REMOTE}/{u['dest']}") for u in pk["uploads"]]
    if a.resume_from:
        resume = out / "resume.tgz"
        out.mkdir(parents=True, exist_ok=True)
        with tarfile.open(resume, "w:gz") as tf:
            tf.add(a.resume_from, arcname="out")
        files.append((str(resume), f"{REMOTE}/resume.tgz"))

    rec: dict[str, Any] = {
        "schema": "w16_haystack_10k_colab_launch/v1",
        "session": session,
        "gpus": gpus,
        "cu_cap": a.cu_cap,
        "max_rounds": a.max_rounds,
        "retry_pause_seconds": a.retry_pause_seconds,
        "min_cu_balance_guard": MIN_CU_BALANCE_GUARD,
        "max_active_sessions": MAX_ACTIVE_SESSIONS,
        "n_uploads": len(files),
        "upload_bytes": pk["upload_bytes"],
        "uploads_rehashed": pk["rehashed"],
        "contains_answers": plan["contains_answers"],
        "review_gate": gate,
        "dry_run": bool(a.dry_run),
        "pack": {
            k: plan.get(k)
            for k in (
                "n_queries",
                "n_calib_queries",
                "calib_rows",
                "pool_rows",
                "blind_rows",
                "manifest_rows",
                "est_phase2_rows",
                "parity_rows",
            )
        },
        "config_path": str(session_config_path(session, meta_dir)),
        "attempts": [],
    }
    rec_path = a.record_out or (RESULTS / f"colab_{'dryrun' if a.dry_run else 'run'}_10k.json")
    signal.signal(signal.SIGTERM, L1K._sigterm)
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
                remote_cmd=remote_command(
                    x["budget_s"], bool(a.resume_from), resume_prior_fingerprint=a.resume_prior_fingerprint
                ),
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
                download_artifacts=[
                    (f"{REMOTE}/out.tgz", out / "out.tgz"),
                    (f"{REMOTE}/out.tgz.sha256", out / "out.tgz.sha256"),
                ],
                sync_checkpoints_during_poll=True,
                checkpoint_sync_paths=[(f"{REMOTE}/out_partial.tgz", out / "out_partial.tgz")],
                job_prefix=JOB_PREFIX,
                extra_include_files=CODE_FILES,
                extra_include_dirs=CODE_DIRS,
                remote_setup_script=remote_setup_script([d for _, d in files]),
                dry_run=True,
            )
            rec["attempts"].append({k: v for k, v in res.items() if k not in ("tarball_path", "ledger_path")})
        rec["status"] = "dry_run_ok" if all(t.get("status") == "ok" for t in rec["attempts"]) else "dry_run_failed"
        C.dump_json(rec_path, rec)
        C.log(json.dumps({k: rec[k] for k in ("status", "session", "gpus", "cu_cap", "n_uploads", "upload_bytes")}))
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
                wd = L1K.start_watchdog(session, cfg, x["session_s"], out / "watchdog.log")
                try:
                    res = CJ.run_colab_job(
                        session=session,
                        remote_cmd=remote_command(
                            x["budget_s"], bool(a.resume_from), resume_prior_fingerprint=a.resume_prior_fingerprint
                        ),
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
                        download_artifacts=[
                            (f"{REMOTE}/out.tgz", out / "out.tgz"),
                            (f"{REMOTE}/out.tgz.sha256", out / "out.tgz.sha256"),
                        ],
                        sync_checkpoints_during_poll=True,
                        checkpoint_sync_paths=[(f"{REMOTE}/out_partial.tgz", out / "out_partial.tgz")],
                        job_prefix=JOB_PREFIX,
                        extra_include_files=CODE_FILES,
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
                    if not L1K._is_transient_alloc_error(exc):
                        raise
                    round_had_alloc_retry = True
                    CJ.force_stop_session(session, meta_dir)
                finally:
                    L1K.cancel_watchdog(wd)
            if result is not None or not any_fitted:
                break
            if round_had_alloc_retry and round_idx < a.max_rounds and a.retry_pause_seconds > 0:
                C.log(f"Round {round_idx}/{a.max_rounds}: transient allocation miss; pausing {a.retry_pause_seconds}s...")
                time.sleep(a.retry_pause_seconds)
    finally:
        stop_ok = False
        try:
            stop_res = CJ.force_stop_session(session, meta_dir)
            stop_ok = bool(stop_res.get("ok")) if isinstance(stop_res, dict) else bool(stop_res)
        except Exception as stop_exc:
            stop_ok = False
            rec["stop_error"] = str(stop_exc)
        rec["stop_ok"] = stop_ok
        rec["ledger_cu"] = float(CJ.read_cumulative_cu(ledger))
        C.dump_json(rec_path, rec)

    if not stop_ok:
        raise SystemExit(f"VM stop failed for session {session}; refusing to return 0")
    if result is None:
        raise SystemExit("no GPU allocated")
    if result.get("status") != "ok":
        raise SystemExit(f"remote job status was not ok: {result.get('status')!r}")
    tgz = out / "out.tgz"
    sha_file = out / "out.tgz.sha256"
    if not tgz.is_file() or not sha_file.is_file():
        raise SystemExit(f"missing output tarball or sha256 receipt; resume from {out}/out_partial.tgz")
    want_sha = sha_file.read_text().strip().split()[0]
    got_sha = C.sha256_file(tgz)
    if got_sha != want_sha:
        raise SystemExit(f"downloaded out.tgz SHA-256 mismatch: got {got_sha}, remote {want_sha}")
    rec["out_tgz_sha256"] = got_sha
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
