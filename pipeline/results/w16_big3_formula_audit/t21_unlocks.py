"""Join T21's saved dev_2_3 misses to new blind formula predictions.

Formula unlocks and T21 true-formula-oracle generation are diagnostics. They
are not structure-MRR gains: no new structure generation or placement is run.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from pipeline.results.w16_big3_formula_audit import audit as A
from pipeline.evaluation import boardsim_ac_data as BAD


def main():
    historical=json.loads((ROOT/"pipeline/results/w14_t21_offline_vnp_index/phase1_killtest_report.json").read_text())
    old=historical["per_molecule_enveda_tb"]
    base={(r["dataset"],r["molecule_id"]):r for r in json.loads((A.HERE/"molecule_audit.json").read_text())}
    manifest=A.read(A.INPUTS/"eval_boardsim_ac/timstof_np_expanded.parquet",
        filters=[("is_dev04","==",True),("fold","in",A.FOLDS)])
    current=BAD.filter_manifest_by_split(manifest,split="dev_2_3")
    valid_board=set(zip(current.dataset,current.molecule_id))
    arms={"baseline":base}
    for arm in ("m2_tic","multi_view_consensus","parent_h1","parent_spectral"):
        pred={(r["dataset"],r["molecule_id"]):r for r in json.loads((A.HERE/(arm+".oof.json")).read_text())}
        arms[arm]={q:pred.get(q,r) for q,r in base.items()}
    records=[]
    excluded=[]
    for r in old:
        q=(r["dataset"],r["molecule_id"])
        if q not in valid_board:
            excluded.append(dict(dataset=q[0],molecule_id=q[1],reason="not in current dev_2_3 manifest"))
            continue
        assert base[q]["is_dev04"] and str(base[q]["fold"]) in A.FOLDS
        for tier in ("tier3a","tier3b"):
            if not r["miss_3a" if tier=="tier3a" else "miss_3b"]:
                continue
            old1=r["blind_top1_"+tier]["true_formula_covered"]
            old3=r["blind_top3_"+tier]["true_formula_covered"]
            oracle=r["oracle_"+tier]
            rec=dict(dataset=q[0],molecule_id=q[1],tier=tier,historical_top1_formula_covered=old1,
                historical_top3_formula_covered=old3,oracle_true_formula_generated=oracle["generated"],
                oracle_h1_top20=oracle.get("rank_bce") is not None and oracle.get("rank_bce",999999)<=20,predictions={})
            for name,pred in arms.items():
                p=pred[q];rank=p["rank"] or 999999
                rec["predictions"][name]=dict(rank=p["rank"],survive=p["survive"],
                    rank1_formula_unlocked_vs_historical=not old1 and rank==1 and p["survive"],
                    top3_formula_unlocked_vs_historical=not old3 and rank<=3 and p["survive"],
                    rank1_incremental_unlock=not (base[q]["rank"]==1 and base[q]["survive"]) and rank==1 and p["survive"],
                    top3_incremental_unlock=not ((base[q]["rank"] or 999999)<=3 and base[q]["survive"]) and rank<=3 and p["survive"])
            records.append(rec)
    summary={}
    for tier in ("tier3a","tier3b"):
        rr=[r for r in records if r["tier"]==tier]
        summary[tier]={name:dict(n=len(rr),historical_top1_formula_covered=sum(r["historical_top1_formula_covered"] for r in rr),
            new_top1_formula_covered=sum(r["predictions"][name]["rank"]==1 and r["predictions"][name]["survive"] for r in rr),
            **{metric:sum(r["predictions"][name][metric] for r in rr) for metric in ("rank1_formula_unlocked_vs_historical","top3_formula_unlocked_vs_historical","rank1_incremental_unlock","top3_incremental_unlock")}) for name in arms}
    out=dict(summary=summary,per_molecule=records,excluded=excluded,reads=A.READS,
        gnps_historical_cohort="Only aggregate statistics for the 100 GNPS misses were saved by T21. No exact per-query unlock count claimed for that historical sample.",
        scope="saved T21 Enveda natural products + TIMS Bench plant standards dev_2_3 misses; formula-unlock diagnostic, not structure MRR")
    (A.HERE/"t21_unlocks.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
