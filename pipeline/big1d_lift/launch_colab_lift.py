"""Audited Colab GPU launcher for Track O6 (`w16-o6-big1d-lift`, pure neural sampling, 0 RDKit on GPU).

    .venv/bin/python -I pipeline/big1d_lift/launch_colab_lift.py --dry-run --out-json ...
    .venv/bin/python -I pipeline/big1d_lift/launch_colab_lift.py \\
        --confirm-gpu-spend --reviewer-pass-record <file with final "VERDICT: PASS" and HEAD SHA>

Safety gates (all 7 pre-GPU audit findings enforced):
  1. Non-sealed eval pack (`1,175` queries, `0` `cluster_is_sealed` clusters, `contains_answers: false`).
  2. Exact `colab_client` API calls (`exec_python(..., remote_timeout=..., local_timeout=...)`,
     `poll_remote_job(..., timeout_seconds=...)`).
  3. Cumulative ledger `--cu-cap` enforcement BEFORE allocation + total allocation-to-stop wall-clock deadline
     covering setup, uploads, sampling, tar, and downloads.
  4. Fail-closed manifest & SHA-256 verification: missing `inputs_manifest_nonsealed.json` or `manifest.json`
     or any missing/unverified hash aborts both `--dry-run` and live launch.
  5. Strict reviewer gate: requires clean `pipeline/big1d_lift` tree, unambiguous >=12-char/full HEAD commit SHA,
     and final-line `VERDICT: PASS` (rejecting earlier PASS overridden by BLOCKED/FAIL).
  6. Strict session isolation (`w16-o6-big1d-lift`), isolated `--config`, `RemoteReadGuard`, and `finally:` VM stop.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import argparse
import json
import os
from pathlib import Path
import py_compile
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Callable

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pipeline import colab_client as CC  # noqa: E402
from pipeline.big1d_lift import common as C  # noqa: E402
from pipeline.colab_job import DEFAULT_STARTUP_BUFFER_CU  # noqa: E402

SCHEMA = "w16_o6_colab_lift_launcher/v2"
SESSION = "w16-o6-big1d-lift"
PEER_SESSIONS = (
    "w16-w1a-glacier-search",
    "w16-haystack-recog",
    "w16-w1b-core-3piece",
    "w16-big1d-dn3-div",
    "w16-big1d-dn3",
    "w16-big1d-dn2",
    "w16-big1d-dn",
    "w16b-z1-divdec",
    "w16-c3-placer-p4",
)
GPUS_DEFAULT = ("L4", "A100")
CU_CAP_DEFAULT = 8.0
CU_CAP_MAX = 10.0
MIN_CU_BALANCE_GUARD = 150.0
MAX_ACTIVE_SESSIONS = 6
ROWS_PER_GROUP = {"L4": 4, "A100": 8}
QUERIES_PER_CHUNK = 8
N_DRAWS = 512
N_FORMULAS = 3
N_QUERIES_TOTAL = 1175  # non-sealed queries (67 sealed removed)
N_PRIORITY = 599        # non-sealed priority queries
N_QUERY_ARM_PAIRS = N_PRIORITY * 2 + (N_QUERIES_TOTAL - N_PRIORITY)  # 1,774

# Pure neural sampling (no RDKit on GPU): measured Z1/v3 L4 rate at N=512 is ~1.05 s/(query,arm), A100 ~0.42 s/(query,arm)
SEC_PER_QUERY_ARM = {"L4": 1.05, "A100": 0.42}
SETUP_TEARDOWN_S = {"L4": 420.0, "A100": 420.0}
SAFETY_MARGIN = 1.25
DOWNLOAD_RESERVE_S = 240.0
MIN_STEP_BUDGET_S = 60.0
REMOTE_DIR = "/content/w16_o6"
CODE_FILES = (
    "pipeline/__init__.py",
    "pipeline/paths.py",
)
CODE_DIRS = (
    "pipeline/big1d_lift",
)
REVIEWED_COMMIT_LINE_RE = re.compile(r"^\s*REVIEWED_COMMIT:\s*([0-9a-f]{40})\s*$", re.IGNORECASE)
AUDITED_HEADER_RE = re.compile(r"^\s*Audited\s+(?:commit\s+)?`?([0-9a-f]{40})`?\b", re.IGNORECASE)


def check_session(name: str) -> str:
    s = str(name).strip()
    if s in PEER_SESSIONS:
        raise SystemExit(f"Refusing peer Colab session name: {s}")
    if not (s == SESSION or re.fullmatch(re.escape(SESSION) + r"-[a-z0-9]{1,12}", s)):
        raise SystemExit(f"Invalid session name {s!r}; expected {SESSION!r} or '{SESSION}-<suffix>'")
    return s


def verify_reviewer_pass_record(record_path: Path, root: Path = _ROOT) -> dict[str, Any]:
    """Fail-closed reviewer gate enforcing ONE strict plain-text approval format:
    - Clean `pipeline/big1d_lift` working tree.
    - FINAL non-blank line MUST be EXACTLY `VERDICT: PASS`.
    - Explicit full 40-char `HEAD` reviewed-commit binding (`REVIEWED_COMMIT: <40-char HEAD>` line OR
      first non-blank line `Audited [commit ]<40-char HEAD>`).
    - Rejects JSON objects, trailing text after `VERDICT: PASS`, short/mismatched SHAs, or unreviewed HEAD mentions.
    """
    if not record_path.is_file():
        raise SystemExit(f"Missing --reviewer-pass-record: {record_path}")
    text = record_path.read_text(encoding="utf-8")
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip().lower()
    status = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain", "--", "pipeline/big1d_lift"],
        text=True,
    ).strip()
    if status:
        raise SystemExit(f"Refusing GPU launch with dirty pipeline/big1d_lift tree:\n{status}")

    nonblank = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not nonblank or nonblank[-1] != "VERDICT: PASS":
        raise SystemExit(f"Reviewer record {record_path} final non-blank line must be exactly 'VERDICT: PASS'")

    matched_commit = ""
    explicit_commits = [m.group(1).lower() for ln in nonblank if (m := REVIEWED_COMMIT_LINE_RE.match(ln))]
    if explicit_commits:
        matched_commit = explicit_commits[-1]
    else:
        m_hdr = AUDITED_HEADER_RE.match(nonblank[0])
        if m_hdr:
            matched_commit = m_hdr.group(1).lower()

    if len(matched_commit) != 40 or matched_commit != head:
        raise SystemExit(
            f"Reviewer record {record_path} missing explicit reviewed-commit binding matching full HEAD {head}"
        )
    return {"record_path": str(record_path), "head": head, "matched_commit": matched_commit, "verdict": "PASS"}


def read_cumulative_ledger_cu(ledger_path: Path) -> float:
    """Sum prior CU spend from `<out-dir>/colab_cu_ledger.jsonl` (matching colab_job.py conservative formula)."""
    p = Path(ledger_path)
    if not p.is_file():
        return 0.0
    total = 0.0
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        entry = json.loads(line)
        spent = entry.get("spent_cu")
        spent_f = float(spent) if spent is not None else 0.0
        elapsed = entry.get("elapsed_s")
        elapsed_f = float(elapsed) if elapsed is not None else 0.0
        gpu = str(entry.get("allocated_gpu") or entry.get("gpu") or "").upper()
        rate = float(CC.APPROX_CU_PER_HR.get(gpu, 0.0))
        est_f = elapsed_f * rate / 3600.0 if (elapsed_f > 0 and rate > 0) else 0.0
        total += max(0.0, spent_f, est_f)
    return round(total, 4)


def collect_and_verify_uploads(
    *,
    ckpt_path: Path,
    eval_pack_dir: Path,
    priority_path: Path,
    stages_path: Path,
    inputs_manifest_path: Path = C.INPUTS_MANIFEST_DEFAULT,
) -> tuple[list[dict[str, Any]], C.RemoteReadGuard]:
    """Fail-closed upload verification: requires manifests, non-empty hashes, 0 sealed clusters, 0 CASMI."""
    from pipeline.evaluation.boardsim_ac_data import cluster_is_sealed
    import pandas as pd

    guard = C.RemoteReadGuard()
    pack_man_path = Path(eval_pack_dir) / "manifest.json"
    if not pack_man_path.is_file():
        raise FileNotFoundError(f"Missing eval pack manifest: {pack_man_path}")
    if not Path(inputs_manifest_path).is_file():
        raise FileNotFoundError(f"Missing inputs integrity manifest: {inputs_manifest_path}")

    man = json.loads(pack_man_path.read_text(encoding="utf-8"))
    if man.get("contains_answers") is not False:
        raise PermissionError("Eval pack manifest does not declare contains_answers: false")
    if int(man.get("casmi_files_read", -1)) != 0 or int(man.get("sealed_1_3_rows_selected", -1)) != 0:
        raise PermissionError("Eval pack manifest failed zero CASMI/sealed_1_3 check")

    # Verify zero sealed clusters in queries.parquet
    qdf = pd.read_parquet(Path(eval_pack_dir) / "queries.parquet")
    n_sealed = int(qdf["cluster_id"].astype(str).map(cluster_is_sealed).sum())
    if n_sealed > 0:
        raise PermissionError(f"Eval pack {eval_pack_dir} contains {n_sealed} sealed clusters; refusing upload")

    iman = json.loads(Path(inputs_manifest_path).read_text(encoding="utf-8"))
    expected_ckpt_sha = iman.get("ckpts", {}).get("best_val_lift", {}).get("slim_ckpt", {}).get("sha256")
    expected_prio_sha = iman.get("priority", {}).get("sha256")
    expected_stages_sha = iman.get("stages", {}).get("sha256")
    expected_pack_files = (
        iman.get("packs", {}).get("nonsealed_shipped_top3", {}).get("files")
        or iman.get("packs", {}).get("shipped_top3", {}).get("files")
        or {}
    )

    specs = [
        ("ckpt", ckpt_path, f"{REMOTE_DIR}/ckpt_best_val_lift.pt", expected_ckpt_sha),
        ("priority", priority_path, f"{REMOTE_DIR}/priority.json", expected_prio_sha),
        ("stages", stages_path, f"{REMOTE_DIR}/stages.json", expected_stages_sha),
    ]
    for fn in C.EVAL_UPLOAD_FILES:
        exp = man.get("files", {}).get(fn, {}).get("sha256") if fn != "manifest.json" else expected_pack_files.get("manifest.json")
        specs.append((f"eval_pack/{fn}", Path(eval_pack_dir) / fn, f"{REMOTE_DIR}/eval_pack/{fn}", exp))

    uploads: list[dict[str, Any]] = []
    for label, local_p, remote_p, exp_sha in specs:
        lp = guard.check(local_p)
        if not lp.is_file():
            raise FileNotFoundError(f"Missing upload input ({label}): {lp}")
        if not exp_sha or not isinstance(exp_sha, str) or len(exp_sha) != 64:
            raise ValueError(f"Missing or invalid expected SHA-256 in integrity manifest for {label}")
        sha = C.sha256_file(lp)
        if sha != exp_sha:
            raise ValueError(f"SHA-256 mismatch for {label} ({lp}): got {sha}, expected {exp_sha}")
        uploads.append(
            {
                "label": label,
                "local_path": str(lp),
                "remote_path": remote_p,
                "bytes": lp.stat().st_size,
                "sha256": sha,
                "manifest_verified": True,
            }
        )
    return uploads, guard


def build_and_smoke_test_code_tarball(bundle_path: Path) -> dict[str, Any]:
    """Build job_code.tar.gz, extract into a temp dir, py_compile every .py, and import generate_lift."""
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, "w:gz") as tf:
        for rel in CODE_FILES:
            p = _ROOT / rel
            if p.is_file():
                tf.add(p, arcname=rel)
        for drel in CODE_DIRS:
            d = _ROOT / drel
            for p in sorted(d.rglob("*.py")):
                if "__pycache__" in p.parts:
                    continue
                tf.add(p, arcname=str(p.relative_to(_ROOT)))

    compiled: list[str] = []
    with tempfile.TemporaryDirectory(prefix="w16_o6_tar_smoke_") as td:
        td_p = Path(td)
        with tarfile.open(bundle_path, "r:gz") as tf:
            tf.extractall(td_p, filter="data")
        for pyf in sorted(td_p.rglob("*.py")):
            py_compile.compile(str(pyf), doraise=True)
            compiled.append(str(pyf.relative_to(td_p)))
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                f"import sys; sys.path.insert(0, {str(td_p)!r}); "
                "import pipeline.big1d_lift.generate_lift as G; "
                "assert hasattr(G, 'run') and hasattr(G, 'build_argparser')",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"job_code.tar.gz import smoke failed:\n{proc.stderr}")

    return {
        "bundle_path": str(bundle_path),
        "bytes": bundle_path.stat().st_size,
        "sha256": C.sha256_file(bundle_path),
        "n_py_compiled": len(compiled),
        "compiled_files": compiled,
        "import_smoke_pass": True,
    }


def plan_gpu_budgets(gpus: list[str], cu_cap: float, *, prior_cu: float = 0.0) -> dict[str, dict[str, Any]]:
    remaining_cu = max(0.0, float(cu_cap) - float(prior_cu))
    plans: dict[str, dict[str, Any]] = {}
    for g in gpus:
        rate = float(CC.APPROX_CU_PER_HR[g])
        gen_s = N_QUERY_ARM_PAIRS * SEC_PER_QUERY_ARM[g]
        slot_s = gen_s * SAFETY_MARGIN
        total_s = slot_s + SETUP_TEARDOWN_S[g]
        est_cu = (gen_s + SETUP_TEARDOWN_S[g]) * rate / 3600.0
        worst_cu = total_s * rate / 3600.0 + DEFAULT_STARTUP_BUFFER_CU
        plans[g] = {
            "gpu": g,
            "cu_per_hr": rate,
            "rows_per_group": ROWS_PER_GROUP[g],
            "projected_gen_seconds": round(gen_s, 1),
            "slot_timeout_seconds": int(round(slot_s)),
            "total_wall_deadline_seconds": int(round(total_s)),
            "projected_cu": round(est_cu, 3),
            "worst_case_cu_incl_startup": round(worst_cu, 3),
            "prior_ledger_cu": round(float(prior_cu), 4),
            "remaining_cu_cap": round(remaining_cu, 4),
            "fits_cu_cap": (float(prior_cu) + worst_cu) <= float(cu_cap),
        }
    return plans


def build_remote_command(gpu: str, time_budget_s: int) -> str:
    rpg = ROWS_PER_GROUP[gpu]
    return (
        f"cd {shlex.quote(REMOTE_DIR)} && "
        f"python3 -u pipeline/big1d_lift/generate_lift.py "
        f"--ckpt {REMOTE_DIR}/ckpt_best_val_lift.pt "
        f"--eval-pack {REMOTE_DIR}/eval_pack "
        f"--priority-file {REMOTE_DIR}/priority.json "
        f"--stages {REMOTE_DIR}/stages.json "
        f"--out {REMOTE_DIR}/out "
        f"--n {N_DRAWS} --formulas {N_FORMULAS} "
        f"--rows-per-group {rpg} --queries-per-chunk {QUERIES_PER_CHUNK} "
        f"--seed {C.DEFAULT_SEED} --order-seed {C.ORDER_SEED} "
        f"--time-budget-s {int(time_budget_s)} --device cuda"
    )


def run_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    session = check_session(args.session)
    gpus = [g.strip().upper() for g in args.gpus.split(",") if g.strip()]
    for g in gpus:
        if g not in SEC_PER_QUERY_ARM:
            raise SystemExit(f"Unsupported GPU {g!r}; allowed: {sorted(SEC_PER_QUERY_ARM)}")
    cu_cap = float(args.cu_cap)
    if not (0.5 <= cu_cap <= CU_CAP_MAX):
        raise SystemExit(f"--cu-cap {cu_cap} out of range [0.5, {CU_CAP_MAX}]")

    uploads, guard = collect_and_verify_uploads(
        ckpt_path=args.ckpt,
        eval_pack_dir=args.eval_pack,
        priority_path=args.priority_file,
        stages_path=args.stages,
        inputs_manifest_path=args.inputs_manifest,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "colab_cu_ledger.jsonl"
    prior_cu = read_cumulative_ledger_cu(ledger_path)
    bundle_info = build_and_smoke_test_code_tarball(out_dir / "job_code.tar.gz")
    plans = plan_gpu_budgets(gpus, cu_cap, prior_cu=prior_cu)
    cfg_path = CC.session_config_path(session, out_dir / "colab_meta")
    all_verified = all(bool(u.get("manifest_verified")) for u in uploads)

    report = {
        "schema_version": SCHEMA,
        "mode": "dry_run",
        "cu_spent": 0.0,
        "prior_ledger_cu": prior_cu,
        "ledger_path": str(ledger_path),
        "session": session,
        "isolated_config_path": str(cfg_path),
        "gpus": gpus,
        "cu_cap": cu_cap,
        "min_cu_balance_guard": MIN_CU_BALANCE_GUARD,
        "max_active_sessions": MAX_ACTIVE_SESSIONS,
        "rdkit_on_gpu": False,
        "amp_autocast": "bfloat16 on sm>=80 (L4/A100), float16 fallback",
        "uploads": uploads,
        "all_uploads_manifest_verified": all_verified,
        "total_upload_mb": round(sum(u["bytes"] for u in uploads) / (1024 * 1024), 2),
        "code_tarball": bundle_info,
        "gpu_plans": plans,
        "remote_commands": {g: build_remote_command(g, max(600, plans[g]["slot_timeout_seconds"] - 180)) for g in gpus},
        "read_guard": guard.summary(),
        "casmi_files_read": guard.casmi_files_read,
        "sealed_1_3_read": guard.sealed_1_3_read,
        "pass": bool(
            guard.casmi_files_read == 0
            and guard.sealed_1_3_read == 0
            and all_verified
            and bundle_info["import_smoke_pass"]
            and all(p["fits_cu_cap"] for p in plans.values())
        ),
    }
    if args.out_json:
        C.dump_json(args.out_json, report)
    print(
        f"DRY_RUN PASS={report['pass']} session={session} uploads={len(uploads)} "
        f"({report['total_upload_mb']} MB) verified={all_verified} prior_cu={prior_cu} "
        f"py_compiled={bundle_info['n_py_compiled']} casmi_reads={report['casmi_files_read']}",
        flush=True,
    )
    return report


def _remaining_wall_seconds(
    deadline_mono: float,
    monotonic_fn: Callable[[], float],
    step_name: str,
    *,
    min_required_s: float = MIN_STEP_BUDGET_S,
) -> float:
    rem = float(deadline_mono) - float(monotonic_fn())
    if rem <= min_required_s:
        raise TimeoutError(
            f"Total allocation-to-stop wall-clock deadline exceeded at {step_name} ({rem:.1f}s remaining)"
        )
    return rem


def _call_with_deadline(
    fn: Callable[[], Any],
    deadline_mono: float,
    monotonic_fn: Callable[[], float],
    step_name: str,
    *,
    min_before_s: float = 1.0,
) -> Any:
    """Execute a blocking remote step bounded by `deadline_mono`, checking both real timeout and monotonic clock."""
    rem_before = _remaining_wall_seconds(deadline_mono, monotonic_fn, f"before:{step_name}", min_required_s=min_before_s)
    pool = ThreadPoolExecutor(max_workers=1)
    fut = pool.submit(fn)
    try:
        res = fut.result(timeout=max(0.05, rem_before))
    except FuturesTimeoutError as exc:
        pool.shutdown(wait=False, cancel_futures=True)
        raise TimeoutError(
            f"Total allocation-to-stop wall-clock deadline exceeded during {step_name} (timeout={rem_before:.1f}s)"
        ) from exc
    else:
        pool.shutdown(wait=True)
    rem_after = float(deadline_mono) - float(monotonic_fn())
    if rem_after <= 0.0:
        raise TimeoutError(
            f"Total allocation-to-stop wall-clock deadline exceeded after {step_name} ({rem_after:.1f}s remaining)"
        )
    return res


def run_live(
    args: argparse.Namespace,
    *,
    monotonic_fn: Callable[[], float] = time.monotonic,
    session_cls: Any = CC.ColabSession,
    stop_runner: Callable[..., Any] = subprocess.run,
    base_run_cmd: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    base_exec_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    if not args.confirm_gpu_spend:
        raise SystemExit("Refusing GPU allocation without --confirm-gpu-spend")
    if not args.reviewer_pass_record:
        raise SystemExit("Refusing GPU allocation without --reviewer-pass-record")
    rev = verify_reviewer_pass_record(args.reviewer_pass_record)
    dry = run_dry_run(args)
    if not dry["pass"]:
        raise SystemExit("Dry-run preflight failed (check manifests, uploads, or cumulative CU cap); refusing GPU allocation")

    session = dry["session"]
    out_dir = Path(args.out_dir)
    meta_dir = out_dir / "colab_meta"
    cfg_path = CC.session_config_path(session, meta_dir)
    ledger_path = out_dir / "colab_cu_ledger.jsonl"
    gpus = dry["gpus"]
    plans = dry["gpu_plans"]
    cu_cap = float(dry["cu_cap"])

    # Enforce cumulative ledger CU cap BEFORE allocation
    prior_cu = read_cumulative_ledger_cu(ledger_path)
    eligible_gpus = [g for g in gpus if (prior_cu + plans[g]["worst_case_cu_incl_startup"]) <= cu_cap]
    if not eligible_gpus:
        raise SystemExit(
            f"Cumulative CU ledger ({prior_cu:.3f} CU) + worst-case run exceeds --cu-cap {cu_cap:.2f} CU for all GPUs {gpus}"
        )

    job_prefix = "/content/job/w16_o6_big1d_lift"
    t_wall0 = monotonic_fn()
    deadline_box: list[float | None] = [None]
    cleanup_mode: list[bool] = [False]
    alloc_info: dict[str, Any] = {"t_alloc": None, "gpu": eligible_gpus[0]}
    stop_state: dict[str, Any] = {"primary_err": None, "confirmed": False}
    ledger_lines_before = (
        len([ln for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()])
        if ledger_path.is_file()
        else 0
    )
    underlying_run_cmd = base_run_cmd if base_run_cmd is not None else CC._run_cmd

    def _deadline_run_cmd(cmd: list[str], *, timeout: int = 300, check: bool = True) -> subprocess.CompletedProcess[str]:
        # Audit commands (`usage`, `sessions`) never abort cleanup/ledger recording when cleanup_mode is active.
        # `stop` records failure so cleanup still writes the CU ledger, then outer finally re-raises if unconfirmed.
        is_stop = "stop" in cmd
        is_audit = any(sub in cmd for sub in ("usage", "sessions"))
        if is_stop:
            try:
                proc = underlying_run_cmd(cmd, timeout=max(1, min(int(timeout), 60)), check=check)
                if getattr(proc, "returncode", 1) == 0:
                    stop_state["confirmed"] = True
                else:
                    stop_state["primary_err"] = RuntimeError(f"colab stop exited with rc={getattr(proc, 'returncode', 1)}")
                return proc
            except Exception as exc:
                stop_state["primary_err"] = exc
                if cleanup_mode[0]:
                    return subprocess.CompletedProcess(cmd, 1, "", f"stop command failed: {exc}")
                raise
        if is_audit or cleanup_mode[0]:
            try:
                return underlying_run_cmd(cmd, timeout=max(1, min(int(timeout), 60)), check=check)
            except Exception as exc:
                if cleanup_mode[0]:
                    return subprocess.CompletedProcess(cmd, 1, "", f"cleanup audit command failed: {exc}")
                raise
        dl = deadline_box[0]
        if dl is not None:
            rem_s = float(dl) - float(monotonic_fn())
            if rem_s <= 1.0:
                raise TimeoutError(f"Deadline exceeded before colab subprocess ({rem_s:.1f}s remaining)")
            timeout = max(1, min(int(timeout), int(rem_s)))
        return underlying_run_cmd(cmd, timeout=timeout, check=check)

    sess_kwargs: dict[str, Any] = {
        "session": session,
        "out_dir": meta_dir,
        "gpus": eligible_gpus,
        "min_cu": MIN_CU_BALANCE_GUARD,
        "max_active_sessions": MAX_ACTIVE_SESSIONS,
        "max_cu_budget": max(0.1, cu_cap - prior_cu),
        "ledger_path": ledger_path,
        "monotonic_fn": monotonic_fn,
    }
    if session_cls is CC.ColabSession or base_run_cmd is not None:
        sess_kwargs["run_cmd"] = _deadline_run_cmd
    if base_exec_fn is not None:
        sess_kwargs["exec_fn"] = base_exec_fn

    try:
        with session_cls(**sess_kwargs) as sess:
            try:
                t_alloc = monotonic_fn()
                gpu = str(sess.allocated_gpu or eligible_gpus[0]).upper()
                alloc_info["t_alloc"] = t_alloc
                alloc_info["gpu"] = gpu
                plan = plans.get(gpu, plans[eligible_gpus[0]])
                total_deadline = t_alloc + float(plan["total_wall_deadline_seconds"])
                deadline_box[0] = total_deadline
                slot_s = int(plan["slot_timeout_seconds"])
                remote_cmd = dry["remote_commands"].get(gpu, dry["remote_commands"][eligible_gpus[0]])

                rem = _remaining_wall_seconds(total_deadline, monotonic_fn, "mkdir")
                _call_with_deadline(
                    lambda: sess.exec_python(
                        f"import pathlib; pathlib.Path('{REMOTE_DIR}/eval_pack').mkdir(parents=True, exist_ok=True); "
                        f"pathlib.Path('{REMOTE_DIR}/out').mkdir(parents=True, exist_ok=True)",
                        remote_timeout=max(1, min(60, int(rem))),
                        local_timeout=max(1, min(90, int(rem))),
                        retries=1 if rem < 180 else 2,
                    ),
                    total_deadline,
                    monotonic_fn,
                    "mkdir",
                )

                rem = _remaining_wall_seconds(total_deadline, monotonic_fn, "upload_code")
                _call_with_deadline(
                    lambda: sess.upload_file_chunked(
                        Path(dry["code_tarball"]["bundle_path"]),
                        f"{REMOTE_DIR}/job_code.tar.gz",
                        retries=1 if rem < 180 else 2,
                        reassembly_remote_timeout=max(1, min(120, int(rem))),
                        reassembly_local_timeout=max(1, min(150, int(rem))),
                    ),
                    total_deadline,
                    monotonic_fn,
                    "upload_code",
                )

                rem = _remaining_wall_seconds(total_deadline, monotonic_fn, "extract_code")
                _call_with_deadline(
                    lambda: sess.exec_python(
                        f"import tarfile; tarfile.open('{REMOTE_DIR}/job_code.tar.gz', 'r:gz').extractall('{REMOTE_DIR}')",
                        remote_timeout=max(1, min(120, int(rem))),
                        local_timeout=max(1, min(150, int(rem))),
                        retries=1 if rem < 180 else 2,
                    ),
                    total_deadline,
                    monotonic_fn,
                    "extract_code",
                )

                for u in dry["uploads"]:
                    rem = _remaining_wall_seconds(total_deadline, monotonic_fn, f"upload:{u['label']}")
                    lp, rp = Path(u["local_path"]), u["remote_path"]
                    _call_with_deadline(
                        lambda lp=lp, rp=rp, rem=rem: sess.upload_file_chunked(
                            lp,
                            rp,
                            retries=1 if rem < 180 else 2,
                            reassembly_remote_timeout=max(1, min(120, int(rem))),
                            reassembly_local_timeout=max(1, min(150, int(rem))),
                        ),
                        total_deadline,
                        monotonic_fn,
                        f"upload:{u['label']}",
                    )

                rem = _remaining_wall_seconds(total_deadline, monotonic_fn, "launch_detached")
                eff_slot_s = max(60, min(slot_s, int(rem - DOWNLOAD_RESERVE_S)))
                wrapped = f"set -o pipefail; timeout {eff_slot_s} bash -lc {shlex.quote(remote_cmd)} 2>&1 | tee {REMOTE_DIR}/gen.log"
                _call_with_deadline(
                    lambda: sess.launch_detached(wrapped, job_prefix=job_prefix),
                    total_deadline,
                    monotonic_fn,
                    "launch_detached",
                )

                rem = _remaining_wall_seconds(total_deadline, monotonic_fn, "poll_remote_job")
                poll_timeout = max(60, min(eff_slot_s + 120, int(rem - DOWNLOAD_RESERVE_S + 60)))
                _call_with_deadline(
                    lambda: sess.poll_remote_job(
                        job_prefix=job_prefix,
                        timeout_seconds=poll_timeout,
                        stall_timeout_seconds=min(900, poll_timeout),
                    ),
                    total_deadline,
                    monotonic_fn,
                    "poll_remote_job",
                )

                rem = _remaining_wall_seconds(total_deadline, monotonic_fn, "tar_out", min_required_s=10.0)
                _call_with_deadline(
                    lambda: sess.exec_python(
                        f"import tarfile; tf=tarfile.open('{REMOTE_DIR}/out.tar','w'); tf.add('{REMOTE_DIR}/out', arcname='.'); tf.close()",
                        remote_timeout=max(1, min(300, int(rem))),
                        local_timeout=max(1, min(360, int(rem))),
                        retries=1 if rem < 180 else 2,
                    ),
                    total_deadline,
                    monotonic_fn,
                    "tar_out",
                    min_before_s=10.0,
                )

                rem = _remaining_wall_seconds(total_deadline, monotonic_fn, "download_out_tar", min_required_s=10.0)
                _call_with_deadline(
                    lambda: sess.download_file_chunked(
                        f"{REMOTE_DIR}/out.tar",
                        out_dir / "out.tar",
                        retries=1 if rem < 180 else 2,
                        prep_remote_timeout=max(1, min(120, int(rem))),
                        prep_local_timeout=max(1, min(150, int(rem))),
                    ),
                    total_deadline,
                    monotonic_fn,
                    "download_out_tar",
                    min_before_s=10.0,
                )

                rem = _remaining_wall_seconds(total_deadline, monotonic_fn, "download_gen_log", min_required_s=5.0)
                _call_with_deadline(
                    lambda: sess.download_file_chunked(
                        f"{REMOTE_DIR}/gen.log",
                        out_dir / "gen.log",
                        retries=1 if rem < 180 else 2,
                        prep_remote_timeout=max(1, min(60, int(rem))),
                        prep_local_timeout=max(1, min(90, int(rem))),
                    ),
                    total_deadline,
                    monotonic_fn,
                    "download_gen_log",
                    min_before_s=5.0,
                )

                # Final deadline check before declaring success
                _remaining_wall_seconds(total_deadline, monotonic_fn, "final_completion", min_required_s=0.0)

                res = {
                    "schema_version": SCHEMA,
                    "mode": "live",
                    "session": session,
                    "gpu": gpu,
                    "reviewer_pass": rev,
                    "prior_ledger_cu": prior_cu,
                    "elapsed_s": round(monotonic_fn() - t_wall0, 2),
                    "total_wall_deadline_seconds": int(plan["total_wall_deadline_seconds"]),
                    "out_tar": str(out_dir / "out.tar"),
                    "out_tar_sha256": C.sha256_file(out_dir / "out.tar"),
                    "casmi_files_read": 0,
                }
                if args.out_json:
                    C.dump_json(args.out_json, res)
                return res
            finally:
                cleanup_mode[0] = True
    finally:
        cleanup_mode[0] = True
        fallback_err: Exception | None = None
        try:
            fb_proc = stop_runner(CC.build_stop_cmd(session, cfg_path), timeout=30, check=False)
            if fb_proc is None or getattr(fb_proc, "returncode", 0) == 0:
                stop_state["confirmed"] = True
            else:
                fallback_err = RuntimeError(f"fallback stop exited with rc={getattr(fb_proc, 'returncode', 1)}")
        except Exception as exc:
            fallback_err = exc
        # Belt-and-suspenders: if allocation succeeded and no ledger entry was written by ColabSession._cleanup(),
        # append a conservative elapsed-time entry so spend is NEVER lost.
        if alloc_info["t_alloc"] is not None:
            ledger_lines_after = (
                len([ln for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()])
                if ledger_path.is_file()
                else 0
            )
            if ledger_lines_after <= ledger_lines_before:
                elapsed_s = max(1.0, round(float(monotonic_fn()) - float(alloc_info["t_alloc"]), 2))
                ledger_path.parent.mkdir(parents=True, exist_ok=True)
                with open(ledger_path, "a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                "session": session,
                                "allocated_gpu": str(alloc_info["gpu"]),
                                "elapsed_s": elapsed_s,
                                "spent_cu": None,
                                "status": "cleanup_fallback",
                            }
                        )
                        + "\n"
                    )
        # Never return success when shutdown is unconfirmed after both stop attempts failed/timed out.
        if (
            alloc_info["t_alloc"] is not None
            and not stop_state["confirmed"]
            and (stop_state["primary_err"] is not None or fallback_err is not None)
        ):
            cause = fallback_err or stop_state["primary_err"]
            raise RuntimeError(
                f"Colab session {session} shutdown unconfirmed: primary_stop={stop_state['primary_err']!r}, "
                f"fallback_stop={fallback_err!r}"
            ) from cause


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Audited Colab GPU launcher for Track O6 (best_val_lift).")
    ap.add_argument("--dry-run", action="store_true", help="Verify uploads, tarball, budgets (0.0 CU, no allocation).")
    ap.add_argument("--confirm-gpu-spend", action="store_true", help="Required for any live Colab GPU allocation.")
    ap.add_argument("--reviewer-pass-record", type=Path, default=None, help="Fresh reviewer PASS record naming HEAD.")
    ap.add_argument("--session", type=str, default=SESSION)
    ap.add_argument("--gpus", type=str, default=",".join(GPUS_DEFAULT))
    ap.add_argument("--cu-cap", type=float, default=CU_CAP_DEFAULT)
    ap.add_argument("--ckpt", type=Path, default=C.CKPT_SLIM_DEFAULT)
    ap.add_argument("--eval-pack", type=Path, default=C.EVAL_PACK_DEFAULT)
    ap.add_argument("--priority-file", type=Path, default=C.PRIORITY_DEFAULT)
    ap.add_argument("--stages", type=Path, default=C.STAGES_DEFAULT)
    ap.add_argument("--inputs-manifest", type=Path, default=C.INPUTS_MANIFEST_DEFAULT)
    ap.add_argument("--out-dir", type=Path, default=C.WORK / "colab_run")
    ap.add_argument("--out-json", type=Path, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    if args.dry_run or not args.confirm_gpu_spend:
        if not args.dry_run:
            raise SystemExit("Pass --dry-run (0.0 CU) or --confirm-gpu-spend + --reviewer-pass-record")
        run_dry_run(args)
        return 0
    run_live(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
