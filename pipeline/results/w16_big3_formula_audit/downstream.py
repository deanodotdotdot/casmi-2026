"""Conditional structure-MRR replay on the frozen known-candidate cube.

This is NOT a full live-pipeline measurement: new formulas have no cached
structures/scores, and Reach must be regenerated to measure new Class 3 hits.
Database priors and spectral channels remain fixed. No board forecast is made.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from pipeline.results.w16_big3_formula_audit import audit as A
from pipeline.results.w16_big3_formula_audit import analyze as E
from pipeline.results.w15_ma0c_reach_w13c1 import strict_io
strict_io.install_read_guards()
import numpy as np
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.isomer_rank import score as RS


def load_score_maps(rows):
    arms={"baseline":{}}
    meta={(r["dataset"],r["molecule_id"]):r for r in rows}
    raw={q:A.load_query_data(*q) for q in meta}
    for arm,col in (("baseline",None),("m2_tic",0),("multi_view_consensus",1),("parent_h1",None),("parent_spectral",None)):
        if arm!="baseline":
            path=A.HERE/(arm+".oof.json")
            if not path.exists():
                continue
            weights={(r["dataset"],r["molecule_id"]):r["weight"] for r in json.loads(path.read_text())}
        else:
            weights={}
        props={}
        if arm.startswith("parent_"):
            props={(r["dataset"],r["molecule_id"]):r["proposals"] for r in json.loads((A.HERE/(arm+"_proposals.json")).read_text())}
        maps={}
        for q,d in raw.items():
            w=weights.get(q,0.)
            s=d["llr"].copy()
            if col is not None:
                s+=w*d["features"][:,col]
            elif arm.startswith("parent_"):
                pp={p["formula_key"]:p["parent_score"] for p in props.get(q,[])}
                s+=w*np.array([pp.get(int(f),0.) for f in d["fk"]])
            finite=np.isfinite(d["llr"])
            if w and finite.sum()>1:
                sn=float(np.std(s[finite]));sb=float(np.std(d["llr"][finite]))
                if sn>1e-12:
                    s[finite]=float(np.mean(d["llr"][finite]))+(s[finite]-float(np.mean(s[finite])))*sb/sn
            oo=np.lexsort((d["fk"],np.where(np.isfinite(s),-s,np.inf)))
            oo=oo[np.isfinite(s[oo])]
            taken=set()
            if len(oo):
                mass=A.rules.mass_of(A.rules.unpack_keys(d["fk"][oo[:1]]))[0]
                cut=A.CUT.cut(np.zeros(len(oo),np.int64),d["n_entries"][oo],s[oo],250 if mass>=500 else 100,
                              rule="share",min_share=1.4e-5)["taken"]
                taken=set(d["fk"][oo[cut]].tolist())
            rank={int(d["fk"][i]):j+1 for j,i in enumerate(oo)}
            maps[q]={int(f):(float(v),rank.get(int(f),999999),int(f) in taken) for f,v in zip(d["fk"],s) if np.isfinite(v)}
        arms[arm]=maps
    return arms


def main():
    rows=json.loads((A.HERE/"molecule_audit.json").read_text())
    clusters={(r["dataset"],r["molecule_id"]):r["cluster_id"] for r in json.loads((A.HERE/"cluster_assignments.json").read_text())}
    arms=load_score_maps(rows)
    manifest,mols,base,chans=DC.load_cube(channels=["ranker_ens4","glacier_v2","iceberg_backfill","flare_v1_v2","lib_t1a"])
    spec=J.preset_arrangement("wave_d_s4")
    preds={}
    coverage={}
    identity_reused=[]
    for name,maps in arms.items():
        if name!="baseline" and maps==arms["baseline"]:
            preds[name]=preds["baseline"]
            coverage[name]=coverage["baseline"]
            identity_reused.append(name)
            continue
        bb=base.copy()
        values=[];ranks=[];keeps=[];covered=0
        for r in bb[["dataset","molecule_id","formula_key","formula_llr_fix3","formula_rank"]].itertuples(index=False):
            v=maps.get((str(r.dataset),str(r.molecule_id)),{}).get(int(r.formula_key))
            if v is None:
                v=(float(r.formula_llr_fix3),int(r.formula_rank),False)
            else:
                covered+=1
            values.append(v[0]);ranks.append(v[1]);keeps.append(v[2])
        bb["formula_llr_fix3"]=values
        bb["formula_rank"]=ranks
        bb["formula_keep"]=keeps
        bb["is_answer"]=bb.is_answer&bb.formula_keep
        def hook(ds,ctx):
            keep=ctx["candidates"]["formula_keep"].to_numpy(bool)
            tot=ctx["tot"].copy();tot[~keep]=-1e9
            lib=ctx["lib_sim"]
            if lib is not None:
                lib=lib.copy();lib[~keep]=np.nan
            return tot,lib,ctx["lib_cut"]
        preds[name]=J.score_arrangement_on_cube(mols,bb,chans,spec,hook=hook).set_index("molecule_id")
        coverage[name]=dict(cached_candidate_rows=len(bb),mapped_formula_rows=covered)
        A.log(f"conditional dev04 replay {name}")
    output=dict(baseline="wave_d_s4 cached known candidates with exact shipped formula replay",scope="conditional frozen known pool, fixed neural shortlist; incremental, not full-stack vs 0.492",coverage=coverage,dev04={},exact_identity_arms=identity_reused)
    for arm,pred in preds.items():
        output["dev04"][arm]={}
        for ds in (*A.DATASETS,"np_0_4","all"):
            ii=[i for i,r in enumerate(rows) if ds=="all" or r["dataset"]==ds or ds=="np_0_4" and r["dataset"]!=A.DATASETS[-1]]
            mids=[rows[i]["molecule_id"] for i in ii]
            output["dev04"][arm][ds]={mode:E.paired(preds["baseline"].loc[mids,"rr_"+mode].fillna(0).to_numpy(),pred.loc[mids,"rr_"+mode].fillna(0).to_numpy(),
                [clusters[(rows[i]["dataset"],rows[i]["molecule_id"])] for i in ii]) for mode in ("noref","twins","nolib")}
    # Standard Class 2B annotation masking and strict Class 3 candidate deletion,
    # with no generated pool in this conditional replay.
    mf=A.read(A.INPUTS/"eval_boardsim_ac/timstof_np_expanded.parquet",filters=[("is_dev04","==",True),("fold","in",A.FOLDS)])
    mf=BAD.filter_manifest_by_split(mf,split="dev_2_3")
    bctx=BAC.BoardSimContext(mf,cache_dir=A.ART/"downstream_cache",load_reach=False,load_bdn=False,log=A.log)
    episodes=json.loads((A.HERE/"board_membership.json").read_text())
    bs_spec=BAC.ProfileSpec(name="conditional_wave_d_s4",library_channel="t1a",library_cutoff=.75)
    arm_results={}
    for arm,maps in arms.items():
        if arm in identity_reused:
            arm_results[arm]=arm_results["baseline"]
            continue
        cache={};recs=[]
        for ep in episodes:
            ds,mid,stratum=ep["dataset"],ep["molecule_id"],ep["board_stratum"]
            ck=(ds,mid,stratum)
            if ck not in cache:
                q=(ds,mid)
                original=bctx.mol_cands[q]
                dd=original.copy()
                vals=[maps[q].get(int(f),(float(l),int(fr),False)) for f,l,fr in zip(dd.formula_key,dd.formula_llr,dd.formula_rank)]
                dd=dd[[v[2] for v in vals]].copy()
                vals=[v for v in vals if v[2]]
                if len(dd):
                    old=dd["formula"].to_numpy(float)
                    dd["formula_llr"]=[v[0] for v in vals]
                    dd["formula_rank"]=[v[1] for v in vals]
                    dd["formula"]=float(bctx.weight_cfg.weights["formula"])*dd["formula_llr"].to_numpy(float)
                    delta=dd["formula"].to_numpy(float)-old
                    dd["tot_base"]=dd["tot_base"].to_numpy(float)+delta
                    dd["sp_plus_f"]=dd["sp_plus_f"].to_numpy(float)+delta
                bctx.mol_cands[q]=dd
                try:
                    prepared,_=BAC._prepare_molecule_stage1_stage2(bctx,ds,mid,stratum,bs_spec)
                finally:
                    bctx.mol_cands[q]=original
                truth=bctx.mol_info[q]["truth_keys"]
                if prepared.empty:
                    rr=0.
                else:
                    lib,cut=BAC._library_scores_and_cutoff(prepared,bs_spec,is_twins=stratum=="Class1_twins",is_light_le348=bctx.mol_info[q]["is_light_le348"])
                    order,_=RS.order(np.zeros(len(prepared),np.int64),prepared.tot_base.to_numpy(float),prepared.formula_rank.to_numpy(np.int64),lib,cut)
                    kk=prepared["key"].astype(str).to_numpy()[order]
                    rr=BAC._mrr_at_k(kk,truth,25)
                cache[ck]=rr
            recs.append({**ep,"rr":cache[ck],"cluster_id":clusters[(ds,mid)]})
        arm_results[arm]=recs
        A.log(f"conditional boardsim replay {arm}")
    output["boardsim"]={}
    for arm,rs in arm_results.items():
        output["boardsim"][arm]={}
        for st in ["overall",*sorted({r["board_stratum"] for r in rs})]:
            ii=[i for i,r in enumerate(rs) if st=="overall" or r["board_stratum"]==st]
            output["boardsim"][arm][st]=E.paired([arm_results["baseline"][i]["rr"] for i in ii],[rs[i]["rr"] for i in ii],[rs[i]["cluster_id"] for i in ii])
    output["limits"]=["No newly admitted formula has structures/neural scores in this frozen pool.","Class 3 structure MRR is zero after answer deletion in a known-only pool; it is not a measurement of new generation.","Full clean 0.492 live/Reach rerun is required before a production GO."]
    (A.HERE/"downstream.json").write_text(json.dumps(output,indent=2)+"\n")
    (A.HERE/"downstream.read_guard.json").write_text(json.dumps(strict_io.lock_receipt(),indent=2)+"\n")


if __name__=="__main__":
    main()
