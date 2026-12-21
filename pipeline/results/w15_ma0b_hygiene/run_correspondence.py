"""Locked dev-only null controls and candidate-dependent paired discrimination.

100 wrong-molecule resampling replicates (eligibility-constrained donor draws,
not a global bijection). 10,000 molecule-paired bootstrap replicates, seed fixed.
All exclusions, missing donors, spectra and simulations remain visible in counts.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from pipeline.evaluation import identity
from pipeline.results.w15_ma0b_hygiene.common import (
    INPUTS,RES,WORK,dev_molecules,dev_answers,dev_spectra,write_json,sha256,
)
from pipeline.results.w15_ma0b_hygiene.chemistry import (
    T,CARRIERS,FEATURES,STRATA,View,pair_rates,pair_statistics,candidate_explanation,kernel,relation_strengths,stratum_mask,tolerance,
)


def boot(values,seed=20261206):
    x=np.asarray(values,np.float64)
    if not len(x):
        return {"n":0,"mean":None,"ci95":None}
    rng=np.random.default_rng(seed)
    means=np.concatenate([x[rng.integers(0,len(x),size=(min(250,10000-i),len(x)))].mean(axis=1)
                          for i in range(0,10000,250)])
    return {"n":len(x),"mean":float(x.mean()),"ci95":np.quantile(means,[.025,.975]).tolist(),"bootstrap_replicates":10000}


METRICS=("unweighted","salience_weighted","factorized_unweighted","factorized_salience_weighted",
         "incremental_unweighted","incremental_salience_weighted","single_view_pos","single_view_neg",
         "single_view_pos_intensity","single_view_neg_intensity")
PAIR_METRICS=("binary_event_rate","matched_peak_fraction","intensity_coverage")


def evidence_status(stat):
    if stat["n"]<10 or stat["ci95"] is None:
        return "INSUFFICIENT"
    if stat["ci95"][0]>0:
        return "SUPPORTED"
    if stat["ci95"][1]<=0:
        return "CONTRADICTED"
    return "INSUFFICIENT"


def formula_cluster_boot(values,labels,seed=20261206):
    x=np.asarray(values,np.float64)
    unique=sorted(set(labels))
    sums=np.stack([x[np.array(labels)==k].sum(axis=0) for k in unique])
    counts=np.array([labels.count(k) for k in unique],np.float64)
    rng=np.random.default_rng(seed)
    draws=[]
    for i in range(0,10000,250):
        idx=rng.integers(0,len(unique),size=(min(250,10000-i),len(unique)))
        den=counts[idx].sum(axis=1)
        draws.append(sums[idx].sum(axis=1)/den.reshape((-1,)+(1,)*(x.ndim-1)))
    dist=np.concatenate(draws)
    return x.mean(axis=0),np.quantile(dist,[.025,.975],axis=0),len(unique)


def summarize_null(observed,replicates):
    obs=np.asarray(observed).mean(axis=0)
    null=np.asarray(replicates)
    out={}
    for si,s in enumerate(STRATA):
        out[s]={}
        for fi,f in enumerate(FEATURES):
            v=null[:,si,fi]
            avg=float(v.mean())
            out[s][f]={"observed_rate":float(obs[si,fi]),"null_mean":avg,
                "null_sd":float(v.std(ddof=1)),"null_mc_95_interval":np.quantile(v,[.025,.975]).tolist(),
                "lift_difference":float(obs[si,fi]-avg),
                "lift_ratio":float(obs[si,fi]/avg) if avg else None,
                "lift_difference_mc_95_interval":[float(obs[si,fi]-np.quantile(v,.975)),float(obs[si,fi]-np.quantile(v,.025))]}
    return out


def load_views():
    meta=dev_molecules()
    result={}
    for ds in ("enveda_natural_products","public_natural_products"):
        mids=set(meta.loc[meta.dataset==ds,"molecule_id"].astype(str))
        ans=dev_answers(ds)
        ans=ans[ans.case_id.isin(mids)].copy()
        by_mid={}
        for mid,grp in ans.groupby("case_id",sort=True):
            row=grp.sort_values("metric_key").iloc[0]
            aliases=set(grp.metric_key)|set(grp.plain_ik14)
            resolved=identity.resolve_one(str(row.answer_smiles))
            if resolved:
                aliases.update([resolved["plain_ik14"],resolved["metric_key"]])
            by_mid[str(mid)]={"formula":str(row.formula),"mass":float(row.exact_mass),
                              "keys":aliases,"truth_key":str(row.metric_key),"smiles":str(row.answer_smiles),"views":{}}
        sp=dev_spectra(ds,mids)
        excluded=Counter()
        for r in sp.itertuples():
            mid=str(r.molecule_id)
            if mid not in by_mid:
                excluded["missing_truth"]+=1; continue
            info=by_mid[mid]
            adduct=str(r.adduct or "")
            if adduct not in CARRIERS:
                adduct=T.infer_adduct_from_precursor(float(r.precursor_mz),info["formula"],polarity=r.ionization_mode)
            if adduct not in CARRIERS:
                excluded["unknown_adduct"]+=1; continue
            v=View.make(str(r.spectrum_id),r.ms2_mzs,r.ms2_normalized_intensities,adduct,info["formula"],info["mass"],float(r.precursor_mz))
            old=info["views"].get(adduct)
            # Fixed, truth-independent acquisition choice: greatest retained peak count, then id.
            if old is None or (-len(v.mz),v.uid)<(-len(old.mz),old.uid):
                info["views"][adduct]=v
        result[ds]=(by_mid,dict(excluded))
        print(ds,"molecules/views",len(by_mid),sum(len(x["views"]) for x in by_mid.values()),flush=True)
    return result


def null_controls(data):
    rng=np.random.default_rng(20261206)
    output={}
    for ds,(mols,excluded) in data.items():
        all_pairs=defaultdict(list)
        precision_diff=0.0
        flip_cells=cell_count=0
        edge_flips=edge_cells=0
        flip_margins=[]
        for mid,info in mols.items():
            for aa,bb in combinations(sorted(info["views"]),2):
                a,b=info["views"][aa],info["views"][bb]
                vals=pair_rates(a,b)
                vals32=pair_rates(a,b,dtype=np.float32)
                diff=np.abs(vals-vals32)
                precision_diff=max(precision_diff,float(diff.max()))
                flip_cells+=int(np.count_nonzero(diff))
                cell_count+=diff.size
                strengths=relation_strengths(a,b)
                strengths32=relation_strengths(a,b,np.float32)
                for f in FEATURES:
                    flips=(strengths[f]>=np.exp(-.5))!=(strengths32[f]>=np.exp(-.5))
                    edge_flips+=int(flips.sum())
                    edge_cells+=flips.size
                    if flips.any():
                        margin=np.abs(np.sqrt(-2*np.log(np.clip(strengths[f][flips],1e-300,1)))-1)
                        sig=tolerance(a.mz[:,None],b.mz[None,:])[flips]
                        flip_margins.append({"molecule_id":mid,"adducts":[aa,bb],"feature":f,
                            "flipped_edges":int(flips.sum()),"max_abs_sigma_margin":float(margin.max()),
                            "max_abs_mass_margin_Da":float((margin*sig).max())})
                all_pairs[aa+" / "+bb].append(vals)
        descriptive={k:{"n":len(v),"rates":{s:dict(zip(FEATURES,map(float,np.mean(v,axis=0)[si])))
                                                 for si,s in enumerate(STRATA)}} for k,v in all_pairs.items()}
        controls={}
        for target in ("[M-H]-","[M+Na]+"):
            pairs=[mid for mid,x in mols.items() if "[M+H]+" in x["views"] and target in x["views"]]
            for kind in ("same_formula","mass_matched_1Da"):
                donors={}
                for mid in pairs:
                    q=mols[mid]
                    eligible=[other for other,d in mols.items() if other!=mid and target in d["views"]
                              and q["keys"].isdisjoint(d["keys"])
                              and ((q["formula"]==d["formula"]) if kind=="same_formula" else abs(q["mass"]-d["mass"])<=1.0)]
                    if eligible:
                        donors[mid]=sorted(eligible)
                key=target+" / "+kind
                cell={"true_pair_molecules":len(pairs),"eligible_queries":len(donors),
                      "missing_wrong_molecule_donor":len(pairs)-len(donors),"monte_carlo_replicates":100,
                      "same_dataset_donors":True,"self_and_identity_alias_pairs_excluded":True,
                      "eligible_query_ids":sorted(donors),"unique_donors":len(set(x for d in donors.values() for x in d))}
                if not donors:
                    cell.update({"statistics":None,"evidence_status":"INSUFFICIENT"})
                    controls[key]=cell; continue
                true=[]
                scores={}
                for mid,opts in donors.items():
                    a=mols[mid]["views"]["[M+H]+"]
                    true.append(pair_statistics(a,mols[mid]["views"][target]))
                    scores[mid]=np.stack([pair_statistics(a,mols[d]["views"][target]) for d in opts])
                true=np.array(true)
                reps=[]
                for _ in range(100):
                    reps.append(np.mean([scores[mid][int(rng.integers(0,len(scores[mid])))] for mid in donors],axis=0))
                reps=np.array(reps)
                cell["statistics"]=summarize_null(true[:,0],reps[:,0])
                differences=true-np.stack([scores[mid].mean(axis=0) for mid in donors])
                mean,ci,nclusters=formula_cluster_boot(differences,[mols[mid]["formula"] for mid in donors])
                cell["formula_clusters"]=nclusters
                cell["paired_lift"]={}
                for mi,metric in enumerate(PAIR_METRICS):
                    cell["paired_lift"][metric]={}
                    for si,stratum in enumerate(STRATA):
                        cell["paired_lift"][metric][stratum]={}
                        for fi,feature in enumerate(FEATURES):
                            stat={"n":len(donors),"mean":float(mean[mi,si,fi]),"ci95":ci[:,mi,si,fi].tolist(),
                                  "observed_mean":float(true[:,mi,si,fi].mean()),
                                  "full_donor_mean":float(np.mean([scores[mid][:,mi,si,fi].mean() for mid in donors])),
                                  "bootstrap_replicates":10000,"cluster_unit":"molecular_formula"}
                            stat["evidence_status"]=evidence_status({**stat,"n":nclusters})
                            cell["paired_lift"][metric][stratum][feature]=stat
                primary=[cell["paired_lift"]["matched_peak_fraction"]["all"][f]["evidence_status"] for f in (FEATURES[0],FEATURES[2])]
                cell["evidence_status"]=("SUPPORTED" if "SUPPORTED" in primary else
                                         "CONTRADICTED" if all(x=="CONTRADICTED" for x in primary) else "INSUFFICIENT")
                cell["donor_counts"]={mid:len(d) for mid,d in donors.items()}
                cell["per_query"]=[{"molecule_id":mid,"formula":mols[mid]["formula"],
                                    "true":true[i].tolist(),"donor_mean":scores[mid].mean(axis=0).tolist()}
                                   for i,mid in enumerate(donors)]
                controls[key]=cell
                print(ds,key,"eligible",len(donors),flush=True)
        output[ds]={"molecules":len(mols),"excluded_spectra":excluded,"all_adduct_pairs":descriptive,
                    "float32_vs_float64_max_pair_rate_difference":precision_diff,
                    "numerical_precision":{"flipped_binary_cells":flip_cells,"binary_cells":cell_count,
                        "flipped_binary_cell_share":flip_cells/max(1,cell_count),"flipped_edges":edge_flips,
                        "tested_edges":edge_cells,"flipped_edge_share":edge_flips/max(1,edge_cells),"flip_margins":flip_margins},
                    "controls":controls}
    return output


def load_simulations(needed,data_by_key):
    """Use production's exact SMILES/setting/SHA reader; never simulate missing rows.

    Search all energies and native negative adducts with a fixed, label-free
    preference: MH first, then formate/Cl; 35 eV first, then nearest available CE.
    Raw/canonical/isomeric input SMILES aliases are matched, preserving stereo.
    """
    from pipeline.isomer_rank import simulated
    sims={}
    sources=[]
    aliases={}
    for key in sorted(needed):
        smi=data_by_key[key]["smiles"]
        variants={smi}
        mol=Chem.MolFromSmiles(smi)
        if mol is not None:
            variants.add(Chem.MolToSmiles(mol,canonical=True,isomericSmiles=True))
        aliases[key]=variants
    for pol,root,ckpt in [("pos",INPUTS/"glacier_v2/simulations_pos",INPUTS/"glacier/s3_arm3_v2.pt"),
                           ("neg",INPUTS/"glacier_v2/simulations_neg",INPUTS/"glacier/s3_neg_v2.pt")]:
        expected=sha256(ckpt)
        dirs={}
        for p in sorted(root.rglob("part-*.parquet")):
            setting=simulated.shard_setting(pq.read_schema(p))
            if setting and setting["checkpoint_sha256"]==expected:
                ad=setting["adduct"]
                if (pol=="pos") != ad.endswith('+'):
                    continue
                if ad not in CARRIERS:
                    continue
                dirs[p.parent]=(ad,float(setting["energy_ev"]),setting["instrument"])
        pref=lambda item: (0 if item[1][0] in ("[M+H]+","[M-H]-") else 1,
                           abs(item[1][1]-35),item[1][0],str(item[0]))
        for directory,(adduct,energy,instrument) in sorted(dirs.items(),key=pref):
            remaining={k for k in needed if (k,pol) not in sims}
            if not remaining:
                break
            want=set(x for k in remaining for x in aliases[k])
            held=simulated.store_lookup([directory],want,glacier_sha256=expected,
                 adduct=adduct,energy=energy,instrument=instrument,require_sha256=True)
            nused=0
            for key in sorted(remaining):
                match=next((x for x in sorted(aliases[key]) if x in held),None)
                if match is None:
                    continue
                mz,intensity=held[match]
                if not len(mz):
                    continue
                info=data_by_key[key]
                sims[key,pol]=View.make(key+pol,mz,intensity,adduct,info["formula"],info["mass"],
                                       info["mass"]+T.ADDUCT_MASS_SHIFTS[adduct])
                nused+=1
            # The key-based fallback covers equivalent input spellings of the
            # exact recorded identity when production's exact SMILES lookup misses.
            remaining={k for k in needed if (k,pol) not in sims}
            for p in sorted(directory.glob("part-*.parquet")):
                setting=simulated.shard_setting(pq.read_schema(p))
                if not setting or setting["checkpoint_sha256"]!=expected or setting["adduct"]!=adduct or float(setting["energy_ev"])!=energy:
                    continue
                tab=pq.read_table(p,columns=["molecule_key","smiles","mz","intensity","error"],
                    filters=[("molecule_key","in",sorted(remaining))],use_threads=False).to_pandas()
                for r in tab.itertuples():
                    key=str(r.molecule_key)
                    if (key,pol) in sims or (isinstance(r.error,str) and r.error) or not len(r.mz):
                        continue
                    resolved=identity.resolve_one(str(r.smiles))
                    if not resolved or key not in (resolved["plain_ik14"],resolved["metric_key"]):
                        continue
                    info=data_by_key[key]
                    sims[key,pol]=View.make(key+pol,r.mz,r.intensity,adduct,info["formula"],info["mass"],
                                           info["mass"]+T.ADDUCT_MASS_SHIFTS[adduct])
                    nused+=1
            if nused:
                sources.append({"directory":str(directory),"polarity":pol,"adduct":adduct,"energy":energy,
                    "checkpoint_sha256":expected,"candidate_polarities_loaded":nused,
                    "reader":"pipeline.isomer_rank.simulated.store_lookup(require_sha256=True), then identity-verified key fallback",
                    "files":[{"path":str(p),"sha256":sha256(p)} for p in sorted(directory.glob("part-*.parquet"))]})
    return sims,sources


def candidate_controls(data):
    baseline=pq.read_table(WORK/"cond_a_baseline_ranked.parquet",use_threads=False).to_pandas()
    examples=[]
    counts={}
    needed=set()
    info_by_key={}
    for ds,(mols,_) in data.items():
        cc=Counter()
        ranks=baseline[baseline.dataset==ds]
        for mid,g in ranks.groupby("molecule_id",sort=True):
            q=mols.get(str(mid))
            if q is None:
                continue
            cc["baseline_molecules"]+=1
            g=g.sort_values("rank")
            error=str(g.iloc[0].key) not in q["keys"]
            cc["noref_errors" if error else "top1_correct"]+=1
            observed=[(a,b) for a,b in combinations(q["views"].values(),2)
                      if a.adduct.endswith('+')!=b.adduct.endswith('+')]
            prefix="errors" if error else "correct"
            if not observed:
                cc[prefix+"_without_opposite_polarity_pair"]+=1; continue
            wrong=None
            for r in g.itertuples():
                if str(r.key) in q["keys"]:
                    continue
                m=Chem.MolFromSmiles(str(r.smiles))
                if m is not None and rdMolDescriptors.CalcMolFormula(m)==q["formula"]:
                    wrong=r; break
            if wrong is None:
                cc[prefix+"_without_same_formula_wrong_rival"]+=1; continue
            true_rows=g[g.key.astype(str).isin(q["keys"])]
            if len(true_rows):
                tr=true_rows.iloc[0]
                truekey=str(tr.key)
                trueinfo={**q,"smiles":str(tr.smiles)}
                true_route="own_ranked_cube_row"
            else:
                truekey=q["truth_key"]
                trueinfo=q
                true_route="official_truth_no_answer_cube_row"
            rivalkey=str(wrong.key)
            info_by_key[truekey]=trueinfo
            info_by_key[rivalkey]={"formula":q["formula"],"mass":q["mass"],"smiles":str(wrong.smiles)}
            needed.update([truekey,rivalkey])
            examples.append((ds,str(mid),q,observed,truekey,rivalkey,int(wrong.rank),error,true_route))
            cc["eligible_"+prefix]+=1
        counts[ds]=dict(cc)
    sims,sources=load_simulations(needed,info_by_key)
    per_mol=[]
    for ds,mid,q,pairs,tk,rk,rank,error,true_route in examples:
        missing=[(k,pol) for k in (tk,rk) for pol in ("pos","neg") if (k,pol) not in sims]
        row={"dataset":ds,"molecule_id":mid,"truth_key":tk,"rival_key":rk,"rival_rank":rank,
             "formula":q["formula"],"baseline_error":error,"true_lookup_route":true_route,
             "missing_simulations":[list(x) for x in missing],
             "missing_reasons":[{"key":k,"polarity":pol,"reason":"no_nonempty_SHA_matching_simulation_in_permitted_shared_stores"} for k,pol in missing]}
        if missing:
            per_mol.append(row); continue
        scores={}
        for name,key in [("true",tk),("rival",rk)]:
            cells=[]
            for a,b in pairs:
                if a.adduct.endswith('-'):
                    a,b=b,a
                cells.append(candidate_explanation(a,b,sims[key,"pos"],sims[key,"neg"]))
            scores[name]={metric:float(np.mean([c[metric] for c in cells])) for metric in METRICS}
        row.update({"scores":scores,"observed_edge_counts":[c["observed_edges"] for c in cells],"opposite_polarity_pairs":len(pairs)})
        per_mol.append(row)
    output={}
    for ds in data:
        cohorts={}
        for cohort in ("baseline_errors_primary","all_eligible_secondary"):
            allrows=[r for r in per_mol if r["dataset"]==ds and (cohort=="all_eligible_secondary" or r["baseline_error"])]
            rows=[r for r in allrows if "scores" in r]
            metrics={}
            for metric in METRICS:
                t=[r["scores"]["true"][metric] for r in rows]
                w=[r["scores"]["rival"][metric] for r in rows]
                delta=np.array(t)-np.array(w)
                stat=boot(delta)
                metrics[metric]={"true_mean":float(np.mean(t)) if t else None,"rival_mean":float(np.mean(w)) if w else None,
                    "paired_difference":stat,"evidence_status":evidence_status(stat),
                    "wins":int((delta>1e-12).sum()),"losses":int((delta < -1e-12).sum()),"ties":int((np.abs(delta)<=1e-12).sum()),
                    "tie_half_accuracy":boot((delta>1e-12).astype(float)+.5*(np.abs(delta)<=1e-12))}
            cohorts[cohort]={"eligible_molecules":len(allrows),"complete_simulation_pairs":len(rows),
                "missing_simulation_pairs":len(allrows)-len(rows),"metrics":metrics}
        output[ds]={"counts":counts[ds],"cohorts":cohorts}
    return output,per_mol,sources


def run():
    t0=time.time()
    data=load_views()
    null=null_controls(data)
    # Persist nulls before candidate processing so long runs remain inspectable.
    write_json(WORK/"null_controls_checkpoint.json",{"null_controls":null})
    candidate,per_mol,sim_sources=candidate_controls(data)
    checks={}
    for ds in data:
        for metric in ("unweighted","salience_weighted","incremental_unweighted","incremental_salience_weighted"):
            checks[ds+" / "+metric]=candidate[ds]["cohorts"]["baseline_errors_primary"]["metrics"][metric]["evidence_status"]
    null_checks={ds+" / "+key:cell["evidence_status"] for ds,info in null.items() for key,cell in info["controls"].items()}
    primary_supported=all(x=="SUPPORTED" for x in checks.values())
    contradiction=any(x=="CONTRADICTED" for x in [*checks.values(),*null_checks.values()])
    verdict="PASS" if primary_supported and not contradiction else "FAIL"
    status="SUPPORTED" if verdict=="PASS" else "CONTRADICTED" if contradiction else "INSUFFICIENT"
    write_json(RES/"correspondence_controls.json",{"schema_version":"ma0b_correspondence/v1",
        "MA1A_RXN_CHEMISTRY_GATE":verdict,"CHEMISTRY_EVIDENCE_STATUS":status, "gate_checks":checks,"null_evidence_checks":null_checks,
        "gate_rule":"Preregistered in README before revised run: primary baseline-error raw and beyond-factorized single-view residual mean differences must have lower paired CI >0 (n>=10) on each dataset, both weightings; no powered contradictory null. SUPPORTED/CONTRADICTED/INSUFFICIENT distinguish evidence from binary training eligibility.",
        "mass_arithmetic":["float64","float32"],"sigma":"max(0.003 Da, 15e-6 * max(m_i,m_j))",
        "complement_target":"true neutral molecular mass + fragment_carrier_i + fragment_carrier_j; opposite polarity only; dehydrated views masked",
        "adduct_carriers":{k:list(v) for k,v in CARRIERS.items()},"exact_precursor_shifts":T.ADDUCT_MASS_SHIFTS,
        "exact_exchange_shifts":{"Na_minus_H":T.NA_ION-T.PROTON,"K_minus_H":T.K_ION-T.PROTON,
            "NH4_minus_H":T.NH4_ION-T.PROTON,"HCOO_plus_H":T.HCOO_ION+T.PROTON,"Cl_plus_H":T.CL_ION+T.PROTON,"water":T.M_H2O},
        "neutral_assignment":"top-4 integer neutral formulas from tokenizer enumerator, ranked mode then exact mass error; explicit fragment-carrier hypotheses",
        "peak_selection":"finite positive; below precursor-1.5 Da; >=1% base peak; top64; greatest retained peak-count acquisition per adduct, then spectrum_id",
        "null_unit":"molecule pair; event is >=1 matching peak pair; same-cohort true rates; 100 constrained independent donor resamplings",
        "null_interval":"MC percentiles are descriptive only. Primary lift uncertainty is 10,000 formula-cluster bootstrap replicates of per-query true minus its full donor-mean, preserving query weights.",
        "baseline":"Cond-A T07/T08/T27 noref, no Reach; controls are not full-stack gain estimates",
        "candidate_score":"Observed shared/H-rearrangement/complement edges explained by candidate simulated pos+neg peaks whose edge belongs to the union of those three relation types; the particular relation type need not agree. Mean over view pairs then molecule. Weighted score uses sqrt observed intensity product and maximum simulated intensity support. Factorized single-view comparator uses independent endpoint support on the same edges; incremental scores subtract it.",
        "limitations":["All shared GLACIER v2 store energies/native negative adducts searched with fixed settings preference; missing store coverage and up-to-3 acquisition view cap limit evidence.",
            "Same-formula wrong-donor support is sparse and explicitly counted.",
            "These dev diagnostic intervals do not establish incremental ranking gain or a board forecast.",
            "A same-formula null is formula-controlled; isotope-free heavy-atom assignments can coincide across regioisomers."],
        "graveyard_context":{"85":"Discrete RDA/loss LLRs added no OOF lift after the neural stack absorbed those cues.",
                             "87":"Connected-subformula feasibility lost to the rank-1 neural rival; formula-level correspondence does not prove discrimination."},
        "null_controls":null,"candidate_discrimination":candidate,"per_molecule":per_mol,
        "baseline_sha256":sha256(WORK/"cond_a_baseline_ranked.parquet"),"simulation_sources":sim_sources,
        "elapsed_seconds":time.time()-t0})
    print("chemistry gate",verdict,status,checks,flush=True)

if __name__=="__main__":
    from pipeline.results.w15_ma0b_hygiene.read_guard import ReadGuard
    with ReadGuard("run_correspondence"):
        run()
