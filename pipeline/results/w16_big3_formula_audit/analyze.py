"""Summarize exact formula audit and nested cluster-disjoint nonnegative rerankers.

No formula prior/structure prior is fitted. The only parameter is a nonnegative
weight on positive spectral evidence. Its grid is fixed before scoring.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pipeline.results.w16_big3_formula_audit import audit as A
import numpy as np
import pandas as pd
from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD

HERE = A.HERE
WEIGHTS = (0., .05, .1, .25, .5, 1., 2.)
SEED = 20261207


def mean(v):
    a = np.asarray(list(v), float)
    return float(np.mean(a)) if len(a) else None


def metrics(rows):
    n = len(rows)
    if not n:
        return {"n": 0}
    ranks = np.array([r.get("rank") or np.inf for r in rows])
    err = [r["llr_error"] for r in rows if r.get("llr_error") is not None]
    den = sum(r.get("n_adduct_inferred", 0) for r in rows)
    return dict(n=n, rank1=int((ranks<=1).sum()), top3=int((ranks<=3).sum()), top5=int((ranks<=5).sum()),
                rank1_recall=mean(ranks<=1), top3_recall=mean(ranks<=3), top5_recall=mean(ranks<=5),
                surviving_cut=sum(r["survive"] for r in rows), surviving_cut_recall=mean(r["survive"] for r in rows),
                dropped_before_generation=sum(not r["survive"] for r in rows),
                survives_rank2plus=sum(r["survive"] and r.get("rank")!=1 for r in rows),
                llr_error_mean=mean(err), llr_error_median=float(np.median(err)) if err else None,
                llr_error_scored_n=len(err), formula_mrr25=mean(np.where(ranks<=25,1/ranks,0)),
                top1_formula_implied_adduct_label_agreement=sum(r.get("n_top1_adduct_agree",0) for r in rows)/den if den else None,
                truth_formula_implied_adduct_label_agreement=sum(r.get("n_truth_adduct_agree",0) for r in rows)/den if den else None,
                adduct_spectra_n=den)


def mass_band(r):
    m = r["neutral_mass"]
    return "<=250" if m<=250 else "250-350" if m<=350 else "350-500" if m<=500 else ">500"


def stratify(rows):
    groups = {"all": rows}
    for ds in A.DATASETS:
        groups[ds] = [r for r in rows if r["dataset"]==ds]
    groups["np_0_4"] = [r for r in rows if r["dataset"]!=A.DATASETS[-1]]
    groups["dev_pubchem_only"] = [r for r in rows if r.get("pubchem_only",False)]
    for scope in ["all", *A.DATASETS]:
        src = groups[scope]
        for band in ("<=250","250-350","350-500",">500"):
            groups[f"{scope}/mass/{band}"] = [r for r in src if mass_band(r)==band]
        for adduct in ("[M+H]+","[M-H]-","[M+Na]+","[M+CH2O2-H]-"):
            groups[f"{scope}/adduct/{adduct}"] = [r for r in src if adduct in r.get("adducts",[])]
        for label in ("multi_adduct", "dual_polarity", "in_db_formula"):
            groups[f"{scope}/{label}"] = [r for r in src if r.get(label,False)]
        groups[f"{scope}/naturally_novel_formula"] = [r for r in src if r.get("in_db_formula") is False and r.get("truth_formula_keys")]
        groups[f"{scope}/truth_formula_unavailable"] = [r for r in src if not r.get("truth_formula_keys")]
    return {k:metrics(v) for k,v in groups.items()}


def paired(before, after, cluster_ids, n_boot=2000):
    d = np.asarray(after,float)-np.asarray(before,float)
    groups = np.unique(cluster_ids)
    if not len(d):
        return dict(n=0)
    if np.all(d==0):
        return dict(n=len(d),clusters=len(groups),baseline=float(np.mean(before)),candidate=float(np.mean(after)),
                    delta=0.,ci95=[0.,0.],wins=0,losses=0)
    codes = {g:i for i,g in enumerate(groups)}
    cc = np.array([codes[c] for c in cluster_ids])
    sums = np.bincount(cc, weights=d)
    ns = np.bincount(cc)
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(n_boot):
        ii = rng.integers(0,len(groups),len(groups))
        boots.append(float(sums[ii].sum()/ns[ii].sum()))
    return dict(n=len(d), clusters=len(groups), baseline=float(np.mean(before)), candidate=float(np.mean(after)),
                delta=float(d.mean()), ci95=np.quantile(boots,[.025,.975]).tolist(),
                wins=int((d>1e-12).sum()), losses=int((d < -1e-12).sum()))


def assign_clusters(rows):
    df = pd.DataFrame(rows)
    # Cluster formation uses only identities and fingerprints, never spectra/outcomes.
    cl = BAD.assign_congener_clusters(df[["dataset","molecule_id","primary_key","primary_smiles"]],tau_cluster=.72)
    ids = cl.cluster_id.astype(str).tolist()
    folds = [int.from_bytes(hashlib.sha256(("big3-outer:"+c).encode()).digest()[:8],"big") % 5 for c in ids]
    for r,c,f in zip(rows,ids,folds):
        r.update(cluster_id=c, outer_fold=int(f))
    return rows


def boards(rows):
    manifest = A.read(A.INPUTS/"eval_boardsim_ac/timstof_np_expanded.parquet",
                      filters=[("is_dev04","==",True),("fold","in",A.FOLDS)])
    # The manifest has no stored split column. Standard identity-only assignment
    # is necessary to derive dev_2_3 membership, before any board score is read.
    selected = BAD.filter_manifest_by_split(manifest, split="dev_2_3")
    prim = selected[selected.in_primary_pool].copy()
    all_primary = set(zip(manifest.loc[manifest.in_primary_pool,"dataset"],manifest.loc[manifest.in_primary_pool,"molecule_id"]))
    keep = set(zip(prim.dataset,prim.molecule_id))
    excluded = all_primary-keep
    blocked_clusters = {r["cluster_id"] for r in rows if (r["dataset"],r["molecule_id"]) in excluded}
    for r in rows:
        r["fit_allowed"] = r["cluster_id"] not in blocked_clusters and r["dataset"]!="timsbench_plant_standards"
    sampled = BAC.sample_virtual_boards(selected,n_boards=20)
    out = []
    for df in sampled:
        for r in df.to_dict("records"):
            assert r["is_dev04"] and str(r["fold"]) in A.FOLDS
            out.append({**{k:r[k] for k in ("dataset","molecule_id","board_id")}, "board_stratum":r["stratum"]})
    (HERE/"board_membership.json").write_text(json.dumps(out,indent=1)+"\n")
    return out, dict(primary_dev23=len(prim), sampled_boards=20, episodes=len(out),
                     fit_excluded_clusters=len(blocked_clusters), timsbench_training=False)


def simulate(r, data, weight, col, *, c_mask=False):
    fk, old, en = data["fk"], data["llr"], data["n_entries"].copy()
    truth = data["truth"].copy()
    s = old + weight*data["features"][:,col]
    # Freeze the evidence scale relative to the unchanged database priors.
    finite_b = np.isfinite(old)
    if weight and finite_b.sum()>1:
        sb, sn = float(np.std(old[finite_b])), float(np.std(s[finite_b]))
        if sn>1e-12:
            s[finite_b] = float(np.mean(old[finite_b]))+(s[finite_b]-float(np.mean(s[finite_b])))*(sb/sn)
    if c_mask:
        en[truth] = 0
        s[truth] = np.nan
    order = np.lexsort((fk,np.where(np.isfinite(s),-s,np.inf)))
    finite = np.isfinite(s[order])
    known = en[order]>0
    order = order[finite & known]
    hits = np.flatnonzero(truth[order])
    rank = int(hits[0]+1) if len(hits) else None
    survive = False
    if len(order):
        masses = A.rules.mass_of(A.rules.unpack_keys(fk[order[:1]]))
        cap = 250 if masses[0]>=500 else 100
        cut = A.CUT.cut(np.zeros(len(order),np.int64),en[order],s[order],cap,rule="share",min_share=1.4e-5)["taken"]
        survive = bool((truth[order]&cut).any())
    return dict(rank=rank, survive=survive, top_fk=int(fk[order[0]]) if len(order) else None,
                rr=1/rank if rank is not None and rank<=25 else 0.,
                llr_error=float(s[order[hits[0]]]-s[order[0]]) if len(hits) else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial",action="store_true")
    args = ap.parse_args()
    rows = json.loads((HERE/"molecule_audit.json").read_text())
    for r in rows:
        r["formula_truth_available"]=bool(r["truth_formula_keys"])
        if not r["formula_truth_available"]:
            r["in_db_formula"]=None
            r["failure_reason"]="truth_formula_unavailable"
    (HERE/"molecule_audit.json").write_text(json.dumps(rows,indent=1)+"\n")
    if not args.partial:
        assert len(rows)==3370
    rows = assign_clusters(rows)
    board_rows, board_info = boards(rows)
    data = {(r["dataset"],r["molecule_id"]): A.load_query_data(r["dataset"],r["molecule_id"]) for r in rows}
    results = {"schema":"big3_formula_audit/v1", "baseline":stratify(rows),"boardsim_info":board_info}
    lookup = {(r["dataset"],r["molecule_id"]):r for r in rows}
    bsr = []
    for b in board_rows:
        key = (b["dataset"],b["molecule_id"])
        if key in lookup:
            bsr.append({**lookup[key], **b})
    results["baseline_boardsim_pre_perturbation"] = {s:stratify([r for r in bsr if r["board_stratum"]==s]) for s in sorted({r["board_stratum"] for r in bsr})}
    arms = {}
    for name,col in (("m2_tic",0),("multi_view_consensus",1)):
        cache = []
        for r in rows:
            d = data[(r["dataset"],r["molecule_id"])]
            cache.append([simulate(r,d,w,col) for w in WEIGHTS])
        selected = np.zeros(len(rows),int)
        fold_records = []
        for outer in range(5):
            tr = [i for i,r in enumerate(rows) if r["outer_fold"]!=outer and r["fit_allowed"]]
            te = [i for i,r in enumerate(rows) if r["outer_fold"]==outer]
            assert not ({rows[i]["cluster_id"] for i in tr}&{rows[i]["cluster_id"] for i in te})
            inner = {i:int.from_bytes(hashlib.sha256(("big3-inner:"+rows[i]["cluster_id"]).encode()).digest()[:8],"big")%5 for i in tr}
            evaluations=[]
            for wi,w in enumerate(WEIGHTS):
                scores=[]
                harmed=0
                for inf in range(5):
                    # There is no fitted feature model. The scalar is evaluated
                    # on each inner holdout; no query label constructs features.
                    val=[i for i in tr if inner[i]==inf]
                    if not val:
                        continue
                    byds=[]
                    for ds in A.DATASETS:
                        ii=[i for i in val if rows[i]["dataset"]==ds]
                        if ii:
                            byds.append(mean((cache[i][wi]["rank"]==1)+.1*((cache[i][wi]["rank"] or np.inf)<=3) for i in ii))
                    scores.extend(byds)
                    harmed+=sum(rows[i]["rank"]==1 and cache[i][wi]["rank"]!=1 for i in val)
                evaluations.append(dict(weight=w,inner_objective=mean(scores),inner_rank1_losses=harmed))
            admissible=[i for i,e in enumerate(evaluations) if e["inner_rank1_losses"]==0]
            best=max(admissible,key=lambda j:(evaluations[j]["inner_objective"],-WEIGHTS[j]))
            selected[te]=best
            fold_records.append(dict(outer_fold=outer,train_n=len(tr),test_n=len(te),selected_weight=WEIGHTS[best],
                                     train_clusters=len({rows[i]["cluster_id"] for i in tr}),test_clusters=len({rows[i]["cluster_id"] for i in te}),
                                     cluster_overlap=0,grid=evaluations))
        changed=[]
        per=[]
        for i,r in enumerate(rows):
            rr=cache[i][selected[i]]
            changed.append({**r,**rr,"n_adduct_inferred":0})
            per.append(dict(dataset=r["dataset"],molecule_id=r["molecule_id"],cluster_id=r["cluster_id"],outer_fold=r["outer_fold"],
                            weight=WEIGHTS[selected[i]],baseline_rank=r["rank"],baseline_survive=r["survive"],**rr))
        diffs={}
        for scope in ("all",*A.DATASETS,"np_0_4"):
            ii=[i for i,r in enumerate(rows) if scope=="all" or r["dataset"]==scope or scope=="np_0_4" and r["dataset"]!=A.DATASETS[-1]]
            diffs[scope]={}
            for metric in ("rank1","top3","top5","survive","formula_mrr25"):
                def value(r):
                    rank=r["rank"] or np.inf
                    return r["survive"] if metric=="survive" else 1/rank if metric=="formula_mrr25" and rank<=25 else 0 if metric=="formula_mrr25" else rank <= {"rank1":1,"top3":3,"top5":5}[metric]
                diffs[scope][metric]=paired([value(rows[i]) for i in ii],[value(changed[i]) for i in ii],[rows[i]["cluster_id"] for i in ii])
        discr=[]
        for r in rows:
            d=data[(r["dataset"],r["molecule_id"])]
            good=d["measured"]&d["truth"]
            bad=d["measured"]&~d["truth"]
            if good.any() and bad.any():
                x=float(d["features"][good,col].max()); y=d["features"][bad,col]
                discr.append(dict(dataset=r["dataset"],molecule_id=r["molecule_id"],true_feature=x,
                                  wrong_mean=float(y.mean()),pair_auc=float(np.mean((x>y)+.5*(x==y))),n_wrong=len(y)))
        b_lookup={(r["dataset"],r["molecule_id"]):r for r in changed}
        arms[name]=dict(folds=fold_records,paired=diffs,summary=stratify(changed),
                        boardsim_pre_perturbation={s:metrics([b_lookup[(r["dataset"],r["molecule_id"])] for r in bsr if r["board_stratum"]==s]) for s in sorted({r["board_stratum"] for r in bsr})},
                        discriminability=dict(n=len(discr),mean_pair_auc=mean(r["pair_auc"] for r in discr),
                                              per_dataset={ds:dict(n=sum(r["dataset"]==ds for r in discr),mean_pair_auc=mean(r["pair_auc"] for r in discr if r["dataset"]==ds)) for ds in A.DATASETS}))
        (HERE/f"{name}.oof.json").write_text(json.dumps(per,indent=1)+"\n")
        (HERE/f"{name}.discriminability.json").write_text(json.dumps(discr,indent=1)+"\n")
    results["arms"]=arms
    results["feature_support"]=dict(candidate_cap=30,truth_in_measured_slate=sum(r["truth_feature_measured"] for r in rows),
                                     queries=len(rows),unmeasured_candidates_unchanged=True)
    results["interpretation"]={"formula_mrr_is_not_structure_mrr":True,"board_formula_scores_precede_structure_perturbations":True,
                               "independent_adduct_ground_truth_available":False,"adduct_label_agreement_is_proxy":True}
    (HERE/"analysis.json").write_text(json.dumps(results,indent=2)+"\n")
    (HERE/"cluster_assignments.json").write_text(json.dumps([{k:r[k] for k in ("dataset","molecule_id","cluster_id","outer_fold","fit_allowed")} for r in rows],indent=1)+"\n")
    (HERE/"analysis.reads.json").write_text(json.dumps(A.READS,indent=2)+"\n")
    A.log("analysis complete")


if __name__=="__main__":
    main()
