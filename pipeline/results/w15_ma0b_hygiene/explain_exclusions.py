"""Locate ban provenance using only permitted helpers and predicate-filtered dev rows."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import json
from pipeline.evaluation import identity
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
from pipeline.results.w15_ma0b_hygiene.common import DATASETS,RES,dev_answers,dev_molecules,dev_base,write_json


def run():
    raw=json.loads((RES/"leakage_3key_manifest.json").read_text())
    keys=set().union(*[set(v) for v in raw["sources"]["all_w13_molecules"]["overlap_keys"].values()])
    frozen,_=collect_banned_keys(ROOT,include_dev04=False)
    protected=set(identity.load_protected(ROOT/"legacy-pipeline/benchmark/frozen")["keys"])
    provenance={k:{"protected":k in protected,"frozen_helper":k in frozen,"dev_evidence":[]} for k in sorted(keys)}
    for ds in DATASETS:
        ans=dev_answers(ds)
        for r in ans.itertuples():
            for field in ("metric_key","plain_ik14"):
                k=str(getattr(r,field))
                if k in provenance:
                    provenance[k]["dev_evidence"].append({"dataset":ds,"case_id":str(r.case_id),"field":field})
    base=dev_base(dev_molecules(),columns=["dataset","molecule_id","key","is_answer"])
    for r in base.loc[base.is_answer.fillna(False)&base.key.isin(keys)].itertuples():
        provenance[str(r.key)]["dev_evidence"].append({"dataset":str(r.dataset),"case_id":str(r.molecule_id),"field":"cube_is_answer_key"})
    write_json(RES/"ban_provenance.json",{"schema_version":"ma0b_ban_provenance/v1","keys":provenance})
    print({k:len(v["dev_evidence"]) for k,v in provenance.items()},flush=True)

if __name__=="__main__":
    from pipeline.results.w15_ma0b_hygiene.read_guard import ReadGuard
    with ReadGuard("explain_exclusions"):
        run()
