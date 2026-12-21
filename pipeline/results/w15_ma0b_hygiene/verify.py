"""Run the three required checks and save their real exit codes and log digests."""
from __future__ import annotations

from datetime import datetime,timezone
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from pipeline.results.w15_ma0b_hygiene.common import RES,WORK,sha256,write_json


def run():
    env=dict(os.environ)
    env.update({k:"1" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS","PIPELINE_TEST_THREADS","PIPELINE_TEST_WORKERS")})
    py=str(ROOT/".venv/bin/python")
    commands=[("focused",["nice","-n","10",py,"-m","pytest","-q","pipeline/tests/test_repo_invariants.py","pipeline/tests/test_w15_ma0b_hygiene.py"]),
              ("fast",[str(ROOT/"scripts/run_tests.sh"),"fast"]),
              ("preflight",["nice","-n","10",py,"-I","scripts/preflight_branch.py","--base","main","--result-dir","pipeline/results/w15_ma0b_hygiene"])]
    records=[]
    for name,args in commands:
        print("Starting",name,flush=True)
        t0=time.monotonic()
        p=subprocess.run(args,cwd=ROOT,env=env,capture_output=True,text=True)
        log=WORK/(name+"_final.log")
        log.write_text(p.stdout+p.stderr)
        records.append({"name":name,"argv":args,"exit_code":p.returncode,"elapsed_seconds":time.monotonic()-t0,
                        "log_path":str(log),"log_sha256":sha256(log),"output_tail":(p.stdout+p.stderr).splitlines()[-12:]})
        print(name,"exit",p.returncode,flush=True)
        report={"schema_version":"ma0b_verification/v1","checked_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                "date_utc":datetime.now(timezone.utc).isoformat(),"checks":records,"passed":len(records)==3 and all(x["exit_code"]==0 for x in records)}
        # Keep progress outside the result directory: preflight rejects new untracked
        # result files, including its own not-yet-completed verification receipt.
        write_json(WORK/"verification_in_progress.json",report)
        if p.returncode:
            write_json(RES/"verification.json",report)
            raise SystemExit(p.returncode)
    write_json(RES/"verification.json",report)

if __name__=="__main__":
    run()
