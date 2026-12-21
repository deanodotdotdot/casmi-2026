"""Nested OOF evaluation of all-mass parent+delta formula evidence and Condition C."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from pipeline.results.w16_big3_formula_audit import audit as A
from pipeline.results.w16_big3_formula_audit import analyze as E
import numpy as np


def simulate(r,d,proposals,w,condition_c=False,enabled=None):
    fk=d["fk"].tolist()
    llr=d["llr"].tolist()
    en=d["n_entries"].tolist()
    evidence=[0.]*len(fk)
    true=set(r["truth_formula_keys"])
    lookup={int(f):i for i,f in enumerate(fk)}
    if condition_c:
        for i,f in enumerate(fk):
            if f in true:
                llr[i]=float("nan")
                en[i]=0
    enabled=bool(w) if enabled is None else bool(enabled)
    if enabled:
        for p in proposals:
            if p["llr"] is None:
                continue
            f=int(p["formula_key"])
            i=lookup.get(f)
            if i is None:
                i=len(fk)
                lookup[f]=i
                fk.append(f)
                llr.append(p["llr"])
                en.append(p["n_entries"])
                evidence.append(0.)
            elif condition_c and f in true:
                # Restore ONLY if a blind parent+delta proposal discovered it.
                llr[i]=p["llr"]
            evidence[i]=p["parent_score"]
            if condition_c and f in true:
                en[i]=0
    fk=np.asarray(fk,np.uint64)
    old=np.asarray(llr,float)
    en=np.asarray(en,int)
    s=old+w*np.asarray(evidence)
    anchor=np.arange(len(fk))<len(d["fk"])
    anchor&=np.isfinite(old)&(en>0)
    if w and anchor.sum()>1:
        std=float(np.std(s[anchor]))
        if std>1e-12:
            s=float(np.mean(old[anchor]))+(s-float(np.mean(s[anchor])))*(float(np.std(old[anchor]))/std)
    order=np.lexsort((fk,np.where(np.isfinite(s),-s,np.inf)))
    order=order[np.isfinite(s[order])]
    truth=np.isin(fk,list(true))
    pos=np.flatnonzero(truth[order])
    rank=int(pos[0]+1) if len(pos) else None
    known=order[en[order]>0]
    survive=False
    if len(known):
        mass=A.rules.mass_of(A.rules.unpack_keys(fk[known[:1]]))[0]
        cut=A.CUT.cut(np.zeros(len(known),np.int64),en[known],s[known],250 if mass>=500 else 100,
                      rule="share",min_share=1.4e-5)["taken"]
        survive=bool((truth[known]&cut).any())
    best_known=float(s[known[0]]) if len(known) else -np.inf
    novel=order[en[order]==0]
    admitted=novel[:2][s[novel[:2]]>best_known] if enabled else np.array([],int)
    survive|=bool(truth[admitted].any())
    return dict(rank=rank,survive=survive,top_fk=int(fk[order[0]]) if len(order) else None,
                rr=1/rank if rank is not None and rank<=25 else 0.,
                llr_error=float(s[order[pos[0]]]-s[order[0]]) if len(pos) else None,
                novel_admitted=int(len(admitted)),truth_proposed=any(p["formula_key"] in true for p in proposals))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--tag",choices=("h1","spectral"),required=True)
    args=ap.parse_args()
    all_rows=json.loads((A.HERE/"molecule_audit.json").read_text())
    clusters={(r["dataset"],r["molecule_id"]):r for r in json.loads((A.HERE/"cluster_assignments.json").read_text())}
    proposal_rows=json.loads((A.HERE/f"parent_{args.tag}_proposals.json").read_text())
    props={(r["dataset"],r["molecule_id"]):r["proposals"] for r in proposal_rows}
    props_c={(r["dataset"],r["molecule_id"]):r["condition_c_proposals"] for r in proposal_rows}
    rows=[{**r,**clusters[(r["dataset"],r["molecule_id"])]} for r in all_rows if (r["dataset"],r["molecule_id"]) in props]
    cache=[]
    cc_cache=[]
    proposal_only=[]
    proposal_c=[]
    for r in rows:
        key=(r["dataset"],r["molecule_id"])
        d=dict(np.load(A.ART/r["dataset"]/(r["molecule_id"]+".npz"),allow_pickle=False))
        cache.append([simulate(r,d,props[key],w) for w in E.WEIGHTS])
        cc_cache.append([simulate(r,d,props_c[key],w if args.tag=="spectral" else 0.,True) for w in E.WEIGHTS])
        proposal_only.append({**r,**simulate(r,d,props[key],0.,enabled=True),"n_adduct_inferred":0})
        proposal_c.append({**r,**simulate(r,d,props_c[key],0.,True,enabled=True),"n_adduct_inferred":0})
    chosen=np.zeros(len(rows),int)
    folds=[]
    for outer in range(5):
        tr=[i for i,r in enumerate(rows) if r["outer_fold"]!=outer and r["fit_allowed"]]
        te=[i for i,r in enumerate(rows) if r["outer_fold"]==outer]
        assert not ({rows[i]["cluster_id"] for i in tr}&{rows[i]["cluster_id"] for i in te})
        evals=[]
        for j,w in enumerate(E.WEIGHTS):
            inner_obj=[]
            loss=0
            for f in range(5):
                ii=[i for i in tr if int.from_bytes(hashlib.sha256(("big3-inner:"+rows[i]["cluster_id"]).encode()).digest()[:8],"big")%5==f]
                for ds in A.DATASETS:
                    sub=[i for i in ii if rows[i]["dataset"]==ds]
                    if sub:
                        inner_obj.append(E.mean((cache[i][j]["rank"]==1)+.1*((cache[i][j]["rank"] or np.inf)<=3) for i in sub))
                loss+=sum(rows[i]["rank"]==1 and cache[i][j]["rank"]!=1 for i in ii)
            evals.append(dict(weight=w,inner_objective=E.mean(inner_obj),inner_rank1_losses=loss))
        allowed=[j for j,e in enumerate(evals) if e["inner_rank1_losses"]==0]
        best=max(allowed,key=lambda j:(evals[j]["inner_objective"],-E.WEIGHTS[j]))
        chosen[te]=best
        folds.append(dict(outer_fold=outer,train_n=len(tr),test_n=len(te),selected_weight=E.WEIGHTS[best],cluster_overlap=0,grid=evals))
    predicted=[{**r,**cache[i][chosen[i]],"n_adduct_inferred":0} for i,r in enumerate(rows)]
    condition_c=[{**r,**cc_cache[i][chosen[i]],"n_adduct_inferred":0} for i,r in enumerate(rows)]
    # Fixed positive-weight diagnostic is not selected on its outcome. This
    # distinguishes proposal headroom from a gate that chose to stay disabled.
    raw_c=[{**r,**cc_cache[i][1],"n_adduct_inferred":0} for i,r in enumerate(rows)]
    diffs={}
    for scope in ("all",*A.DATASETS,"np_0_4"):
        ii=[i for i,r in enumerate(rows) if scope=="all" or r["dataset"]==scope or scope=="np_0_4" and r["dataset"]!=A.DATASETS[-1]]
        diffs[scope]={}
        for metric in ("rank1","top3","top5","survive","formula_mrr25"):
            def value(r):
                rank=r["rank"] or np.inf
                return r["survive"] if metric=="survive" else 1/rank if metric=="formula_mrr25" and rank<=25 else 0 if metric=="formula_mrr25" else rank <= {"rank1":1,"top3":3,"top5":5}[metric]
            diffs[scope][metric]=E.paired([value(rows[i]) for i in ii],[value(predicted[i]) for i in ii],[rows[i]["cluster_id"] for i in ii])
    board=json.loads((A.HERE/"board_membership.json").read_text())
    lookup={(r["dataset"],r["molecule_id"]):r for r in predicted}
    bs={}
    for s in sorted({b["board_stratum"] for b in board}):
        rr=[lookup[(b["dataset"],b["molecule_id"])] for b in board if b["board_stratum"]==s and (b["dataset"],b["molecule_id"]) in lookup]
        bs[s]=E.metrics(rr)
    out=dict(tag=args.tag,folds=folds,baseline=E.stratify(rows),oof=E.stratify(predicted),paired=diffs,
             proposal_only=E.stratify(proposal_only),proposal_only_condition_c=E.stratify(proposal_c) if args.tag=="spectral" else None,
             proposal_only_rank1_wins=sum(r["rank"]!=1 and p["rank"]==1 for r,p in zip(rows,proposal_only)),
             proposal_only_rank1_losses=sum(r["rank"]==1 and p["rank"]!=1 for r,p in zip(rows,proposal_only)),
             proposal_only_rule="fixed unweighted novel-proposal LLR gate; known formula scores unchanged; no fitted parameters",
             condition_c_oof=E.stratify(condition_c) if args.tag=="spectral" else None,
             condition_c_fixed_weight_005_diagnostic=E.stratify(raw_c) if args.tag=="spectral" else None,
             condition_c_valid=args.tag=="spectral",
             condition_c_note="same-formula parents removed from a fixed top25 list; no refill" if args.tag=="spectral" else "not evaluated: H1 retrieval was conditioned on pre-mask blind Rank1 formula",
             condition_c_baseline_formula_recall=0.,boardsim_pre_perturbation=bs,
             novel_admission_rule="top2 novel formulas with score > best known formula; no mass or n_known trigger",
             global_protected_excluded=True,strict_tier3b_parent_exclusion=True,prior_scale_locked=True)
    (A.HERE/f"parent_{args.tag}.analysis.json").write_text(json.dumps(out,indent=2)+"\n")
    (A.HERE/f"parent_{args.tag}.oof.json").write_text(json.dumps([dict(dataset=r["dataset"],molecule_id=r["molecule_id"],cluster_id=r["cluster_id"],
        outer_fold=r["outer_fold"],weight=E.WEIGHTS[chosen[i]],baseline_rank=r["rank"],baseline_survive=r["survive"],
        **cache[i][chosen[i]],condition_c=cc_cache[i][chosen[i]],
        proposal_only={k:proposal_only[i][k] for k in ("rank","survive","top_fk","llr_error")},
        proposal_only_condition_c={k:proposal_c[i][k] for k in ("rank","survive","top_fk","llr_error")}) for i,r in enumerate(rows)],indent=1)+"\n")
    A.log(f"parent {args.tag} OOF complete")


if __name__=="__main__":
    main()
