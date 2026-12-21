"""Run the two preregistered CPU treatments sequentially, with fresh interpreters."""
from __future__ import annotations

import json
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[3]
RES = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true", help="reuse completed fixed arms after verifying their saved artifacts")
    args = ap.parse_args()
    receipt_path = RES / "fixed_arm_execution.json"
    receipt = json.loads(receipt_path.read_text()) if args.resume and receipt_path.is_file() else {
        "started": datetime.now(timezone.utc).isoformat(), "arms": {}}
    if args.resume:
        receipt["resumed_at"] = datetime.now(timezone.utc).isoformat()
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    for arm in ("same", "cross"):
        if args.resume and receipt["arms"].get(arm, {}).get("exit_code") == 0:
            report = json.loads((RES / f"nested_oof_report_{arm}.json").read_text())
            artifact = json.loads((RES / f"parent_feature_record_{arm}.json").read_text())["parent_features"]
            assert not report["smoke"] and not report["external_check_read"]
            with Path(artifact["path"]).open("rb") as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == artifact["sha256"]
            print(f"Reusing completed fixed {arm} arm; report and feature SHA verified", flush=True)
            continue
        log_path = Path(f"/tmp/ma0d-{arm}-guarded.log")
        cmd = ["nice", "-n", "10", sys.executable, "-I", str(RES / "run_experiment.py"),
               "--arm", arm, "--threads", "12"]
        print(f"Starting fixed {arm} arm; log {log_path}", flush=True)
        with log_path.open("w") as stream:
            run = subprocess.run(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
        receipt["arms"][arm] = {"exit_code": run.returncode, "log": str(log_path)}
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
        print(f"Fixed {arm} arm exited {run.returncode}", flush=True)
        if run.returncode:
            return run.returncode
    return subprocess.run([sys.executable, "-I", str(RES / "combine_arms.py")], cwd=ROOT, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
