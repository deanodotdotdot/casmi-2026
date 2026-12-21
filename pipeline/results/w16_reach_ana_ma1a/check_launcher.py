"""Offline launcher checks (0 CU; fake Colab calls, no session is created).

1. Fresh ledger: H100/A100 are skipped under the 3.0 CU cap; L4 gets a transient allocation error that books 0.23 CU
   in the ledger (as on 7 Dec 22:21) and the loop moves on to T4 in the same round with a plan recomputed from the
   ledger (remaining 2.27 CU), so prior + worst case + buffer <= 3.0 CU.
2. With 1.2 CU already in the ledger (a resume), every GPU's poll timeout shrinks so that prior + worst case + buffer
   <= 3.0 CU, checked by run_colab_job's own dry-run guards.
3. A non-transient error is raised at once (no retry); --max-cu-budget above 3.0 is refused.

    .venv/bin/python -I pipeline/results/w16_reach_ana_ma1a/check_launcher.py
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.colab_client import APPROX_CU_PER_HR  # noqa: E402
from pipeline.colab_job import run_colab_job  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w16_reach_ana_ma1a import colab_score_anacross as CS  # noqa: E402

OUTD = OUT / "w16_reach_ana_ma1a" / "launcher_check"


def _args(**kw) -> argparse.Namespace:
    a = dict(session="w16-ana-check", tag=["bench2"], out_dir=OUTD, max_cu_budget=3.0, max_remote_seconds=7200,
             min_remote_seconds=CS.MIN_REMOTE_S, gpus=list(CS.GPUS), upload_workers=2, upload_chunk_mb=24, resume_cap_approved=None, max_real_cu=None, batch_units=2048, workers=4, shard_jobs=CS.SHARD_JOBS, resume_tar=None,
             dry_run=False)
    a.update(kw)
    return argparse.Namespace(**a)


def _usage(cmd, timeout=60, check=False):
    return subprocess.CompletedProcess(cmd, 0, stdout="Current balance: 5000.0\nActive assignments: 0\n", stderr="")


def main() -> int:
    shutil.rmtree(OUTD, ignore_errors=True)
    OUTD.mkdir(parents=True)
    out: dict = {}
    calls: list[dict] = []

    def fake(**kw):
        import pipeline.colab_client as CC

        calls.append({"gpu": kw["gpu"], "timeout": kw["timeout_seconds"], "max_cu": kw["max_cu_budget"],
                      "serial_upload_patch": CC.ColabSession.upload_file_chunked.__name__ == "_upload_serial",
                      "worst": round(kw["timeout_seconds"] * APPROX_CU_PER_HR[kw["gpu"]] / 3600, 4)})
        if kw["gpu"] == "L4":  # a failed allocation books CU in the ledger, as run_colab_job does
            with open(OUTD / "colab_cu_ledger.jsonl", "a") as fh:
                fh.write(json.dumps({"spent_cu": 0.23, "elapsed_s": 197.3, "allocated_gpu": None, "status": "error"}) + "\n")
            raise RuntimeError("no L4 available: 503 Service Unavailable (resource exhausted)")
        return {"status": "ok"}

    res = CS.launch(_args(), job_fn=fake, sleep_fn=lambda s: None, run_cmd=_usage)
    out["fresh"] = {"calls": calls, "chosen": res["launcher_plan"]["chosen"]["gpu"], "round": res["alloc_round"],
                    "all_within_remaining": all(c["worst"] <= c["max_cu"] for c in calls),
                    "t4_sees_failed_l4_spend": bool(calls and calls[-1]["gpu"] == "T4" and abs(calls[-1]["max_cu"] - (3.0 - 0.23 - 0.5)) < 1e-6),
                    "t4_within_cap": bool(calls and 0.23 + calls[-1]["worst"] + 0.5 <= 3.0),
                    "skipped": [p["gpu"] for p in res["launcher_plan"]["per_gpu"] if not p["usable"]]}
    (OUTD / "colab_cu_ledger.jsonl").unlink()
    # 2. resume with 1.2 CU already spent (ledger entry in run_colab_job's own schema)
    (OUTD / "colab_cu_ledger.jsonl").write_text(json.dumps({"spent_cu": 1.2, "elapsed_s": 1500, "allocated_gpu": "L4"}) + "\n")
    dr = CS.launch(_args(dry_run=True), job_fn=run_colab_job, run_cmd=_usage)
    out["resume_1p2"] = {"per_gpu": [(p["gpu"], p["poll_timeout_s"], p["usable"], p["worst_case_cu"]) for p in dr["launcher_plan"]["per_gpu"]],
                         "guards": {g: d["cumulative_cu_check"] for g, d in dr["launcher_plan"]["dry_runs"].items()}}
    out["resume_projected_le_cap"] = all(d["projected_cumulative_cu"] <= 3.0 for d in out["resume_1p2"]["guards"].values())
    # 3. non-transient error and an over-cap budget
    (OUTD / "colab_cu_ledger.jsonl").unlink()
    try:
        CS.launch(_args(), job_fn=lambda **kw: (_ for _ in ()).throw(RuntimeError("upload sha mismatch")), sleep_fn=lambda s: None, run_cmd=_usage)
        out["non_transient_raised"] = False
    except RuntimeError as exc:
        out["non_transient_raised"] = "sha mismatch" in str(exc)
    try:
        CS.launch(_args(max_cu_budget=3.5), job_fn=fake, run_cmd=_usage)
        out["over_cap_refused"] = False
    except ValueError:
        out["over_cap_refused"] = True
    up = RuntimeError("Command failed after 3 attempts: colab command failed (rc=1): colab upload -s w16-ana x y "
                      "[colab] Upload failed: ('Connection aborted.', ConnectionResetError(104, 'Connection reset by peer'))")
    out["upload_reset_transient"] = CS.is_transient(up)
    out["sha_mismatch_not_transient"] = not CS.is_transient(RuntimeError("upload sha mismatch"))
    calls.clear()
    CS.launch(_args(gpus=["T4", "L4"]), job_fn=fake, sleep_fn=lambda s: None, run_cmd=_usage)
    out["t4_first_order"] = [c["gpu"] for c in calls] == ["T4"]
    (OUTD / "colab_cu_ledger.jsonl").unlink(missing_ok=True)
    try:  # 4.0 without the resume + approval pair is refused
        CS.launch(_args(max_cu_budget=4.0, resume_cap_approved="104"), job_fn=fake, run_cmd=_usage)
        out["cap4_without_resume_refused"] = False
    except ValueError:
        out["cap4_without_resume_refused"] = True
    calls.clear()  # #111: 5.0 ledger cap with a 1.65 CU real bound and 1.89 CU already booked
    (OUTD / "colab_cu_ledger.jsonl").write_text(json.dumps({"spent_cu": 1.89, "elapsed_s": 973.8, "allocated_gpu": "T4"}) + "\n")
    dr5 = CS.launch(_args(max_cu_budget=5.0, resume_cap_approved="111", max_real_cu=1.65, gpus=["L4", "T4"], dry_run=True),
                    job_fn=run_colab_job, run_cmd=_usage)
    out["cap5_real_bound"] = {p["gpu"]: {"poll_timeout_s": p["poll_timeout_s"], "real_worst_cu": p["worst_case_cu"]}
                              for p in dr5["launcher_plan"]["per_gpu"]}
    out["cap5_real_le_1p65"] = all(v["real_worst_cu"] <= 1.65 for v in out["cap5_real_bound"].values())
    out["cap5_guards_ok"] = all(d["status"] == "ok" for d in dr5["launcher_plan"]["dry_runs"].values())
    (OUTD / "colab_cu_ledger.jsonl").unlink()
    try:
        CS.launch(_args(max_cu_budget=5.0, resume_cap_approved="111"), job_fn=fake, run_cmd=_usage)
        out["cap5_without_real_bound_refused"] = False
    except ValueError:
        out["cap5_without_real_bound_refused"] = True
    import pipeline.colab_client as CC

    out["serial_upload_patched_during_calls"] = all(c["serial_upload_patch"] for c in calls)
    out["serial_upload_restored_after"] = CC.ColabSession.upload_file_chunked.__name__ == "upload_file_chunked"
    out["all_pass"] = bool(out["cap5_real_le_1p65"] and out["cap5_guards_ok"] and out["cap5_without_real_bound_refused"]
                           and out["cap4_without_resume_refused"] and out["serial_upload_patched_during_calls"] and out["serial_upload_restored_after"] and out["upload_reset_transient"] and out["sha_mismatch_not_transient"] and out["t4_first_order"] and out["fresh"]["chosen"] == "T4" and out["fresh"]["all_within_remaining"]
                           and out["fresh"]["t4_sees_failed_l4_spend"] and out["fresh"]["t4_within_cap"]
                           and out["fresh"]["skipped"] == ["H100", "A100"] and out["resume_projected_le_cap"]
                           and out["non_transient_raised"] and out["over_cap_refused"])
    (Path(__file__).resolve().parent / "launcher_check.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
    print(json.dumps(out, indent=2, default=str))
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
