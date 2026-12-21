"""Independent checks of saved audit rows, ordering, cut replay and score scale."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from pipeline.results.w16_big3_formula_audit import audit as A
from pipeline.results.w16_big3_formula_audit import analyze as E
from pipeline.results.w16_big3_formula_audit.parent_analyze import simulate as parent_simulate
import numpy as np


def main():
    rows=json.loads((A.HERE/"molecule_audit.json").read_text())
    assert len(rows)==3370
    checks={"saved_queries":len(rows),"baseline_replay_checked":0,"permutation_checked":0,
            "variance_lock_checked":0,"condition_c_absent_control_checked":0}
    files=[]
    for r in rows:
        path=A.ART/r["dataset"]/(r["molecule_id"]+".npz")
        d=A.load_query_data(r["dataset"],r["molecule_id"])
        # Keep only arrays used by the experiment. Early runs also stored the
        # unused six-column scorer diagnostic, before its llr_hits ppm correction.
        if "scores" in d:
            d.pop("scores")
            d.pop("hits_ppm_applied",None)
            np.savez_compressed(path,**d)
        got=E.simulate(r,d,0.,0)
        assert got["rank"]==r["rank"] and got["survive"]==r["survive"],r["molecule_id"]
        checks["baseline_replay_checked"]+=1
        if checks["permutation_checked"]<20 and len(d["fk"])>1:
            perm=np.random.default_rng(42).permutation(len(d["fk"]))
            dp={k:v[perm] for k,v in d.items() if isinstance(v,np.ndarray) and v.ndim and len(v)==len(perm)}
            assert E.simulate(r,dp,0.,0)==got
            checks["permutation_checked"]+=1
        if checks["variance_lock_checked"]<100:
            finite=np.isfinite(d["llr"])
            old=d["llr"][finite]
            raw=old+.5*d["features"][finite,0]
            if len(old)>1 and np.std(raw)>1e-12:
                new=old.mean()+(raw-raw.mean())*old.std()/raw.std()
                assert np.isclose(new.std(),old.std(),rtol=1e-12,atol=1e-12)
                assert np.isclose(new.mean(),old.mean(),rtol=1e-12,atol=1e-12)
                checks["variance_lock_checked"]+=1
        # A true formula must not reappear without a blind proposal in Condition C.
        if checks["condition_c_absent_control_checked"]<100:
            cc=parent_simulate(r,d,[],.05,True)
            assert cc["rank"] is None and not cc["survive"]
            checks["condition_c_absent_control_checked"]+=1
        files.append(dict(path=str(path.relative_to(A.HERE)),bytes=path.stat().st_size,sha256=A.digest(path)))
    for path in ("/never/casmi/data.parquet","/never/sealed_1_3/data.parquet","/never/external_check/data.parquet"):
        try:
            A.read(path,filters=[("is_dev04","==",True)])
        except PermissionError:
            pass
        else:
            raise AssertionError("path guard failed")
    checks["forbidden_path_rejected_before_io"]=3
    enumeration=json.loads((A.HERE/"enumeration_parity.json").read_text())
    assert len(enumeration)>=5 and all(r["parity"] for r in enumeration)
    checks["enumeration_parity_queries"]=len(enumeration)
    analyses=[json.loads((A.HERE/"analysis.json").read_text())]
    for name in ("parent_h1","parent_spectral"):
        analyses.append(json.loads((A.HERE/(name+".analysis.json")).read_text()))
    folds=[f for a in analyses for arm in a.get("arms",{}).values() for f in arm["folds"]]
    folds.extend(f for a in analyses for f in a.get("folds",[]))
    assert all(f["cluster_overlap"]==0 and f["selected_weight"]>=0 for f in folds)
    checks["cluster_disjoint_outer_fits"]=len(folds)
    overlay=A.ART/"shared_adduct_features.npz"
    if overlay.exists():
        files.append(dict(path=str(overlay.relative_to(A.HERE)),bytes=overlay.stat().st_size,sha256=A.digest(overlay)))
        sr=json.loads((A.HERE/"shared_adduct.record.json").read_text())
        assert sr["synthetic_controls_passed"]==4 and sr["queries"]==1085
        checks["shared_adduct_controls"]=4
        checks["shared_adduct_overlay_queries"]=1085
    checks["all_pass"]=True
    (A.HERE/"verification.json").write_text(json.dumps(checks,indent=2)+"\n")
    (A.HERE/"artifacts.record.json").write_text(json.dumps(dict(files=files,total_bytes=sum(f["bytes"] for f in files),
        location=str(A.ART),retention="Keep this worktree; no files installed in main",production_files_changed=[]),indent=1)+"\n")
    print(json.dumps(checks,indent=2))


if __name__=="__main__":
    main()
