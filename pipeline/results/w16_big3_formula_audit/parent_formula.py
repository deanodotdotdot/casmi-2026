"""All-mass, all-query F_parent+delta prototype on shared unfiltered retrieval.

No formula label selects a parent, delta, proposal, or inference feature. Truth
is used only to verify the mandatory T<0.72 parent exclusion and to count hits.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from pipeline.results.w16_big3_formula_audit import audit as A
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer import glyco_recomb as GR
from pipeline.evaluation.identity import load_protected
RDLogger.DisableLog("rdApp.*")

DEFAULT=Path("/home/dean/mass-spec-4-045659-w16-big1-unfilt-2hop/pipeline/results/w16_big1_unfilt_2hop/parent_top25.jsonl.gz")


def load_parents(path, allowed):
    parents=defaultdict(list)
    protected=set(load_protected(ROOT/"legacy-pipeline/benchmark/frozen")["keys"])
    if path.suffix==".parquet":
        raw=A.read(path,filters=[("is_dev04","==",True),("fold","in",A.FOLDS),("regime","==","tier3b"),("molecule_id","in",[x[1] for x in allowed])])
        for r in raw.to_dict("records"):
            key=(r["dataset"],r["molecule_id"])
            if key not in allowed:
                continue
            r["parent_key"]=r["parent_ik14"]
            if r["parent_key"] in protected:
                continue
            r["parent_rank"]=r["rank"]
            r["parent_formula_key"]=int(r["parent_formula_key"])
            r["score_fp_cosine"]=float(r["score_modcos"])
            parents[key].append(r)
        return parents
    with gzip.open(path,"rt") as f:
        for line in f:
            r=json.loads(line)
            key=(r["dataset"],r["molecule_id"])
            if key not in allowed:
                continue
            assert r["is_dev04"] is True and str(r["fold"]) in A.FOLDS
            assert r["tanimoto_eval_only"] < .72
            if r["parent_key"] in protected:
                continue
            parents[key].append(r)
    return parents


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--parents",type=Path,default=DEFAULT)
    ap.add_argument("--tag",default="h1",choices=("h1","spectral"))
    args=ap.parse_args()
    meta,spectra=A.load_metadata()
    md={(r["dataset"],r["molecule_id"]):r for r in meta.to_dict("records")}
    ps=load_parents(args.parents,md)
    if args.tag=="spectral" and args.parents.resolve().parent==A.ART/"retrieval_full":
        # A query with no eligible parent is a miss, never a dropped denominator.
        for key in md:ps.setdefault(key,[])
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    delta=np.asarray(list(dict.fromkeys([tuple([0]*10),*VNG.UNIQUE_DELTAS,*[r.delta for r in GR.CONJUGATE_REACTIONS]])),np.int64)
    A.init_worker()
    keys,_,_,entries,_,_=A._INDEX
    k_to_n={int(k):int(n) for k,n in zip(keys,entries)}
    out=[]
    t0=time.perf_counter()
    violations=[]
    for ni,(qkey,parents) in enumerate(ps.items()):
        r=md[qkey]
        query_fp=gen.GetFingerprint(Chem.MolFromSmiles(r["primary_smiles"]))
        w=A.windows(spectra[qkey])
        proposed={}
        proposed_c={}
        for p in parents:
            parent_fp=gen.GetFingerprint(Chem.MolFromSmiles(p["parent_smiles"]))
            tan=float(DataStructs.TanimotoSimilarity(query_fp,parent_fp))
            assert tan<.72 and p["parent_key"] not in r["truth_keys"], (qkey,p["parent_key"],tan)
            c=A.rules.unpack_keys([int(p["parent_formula_key"])])[0]+delta
            valid=(c>=0).all(axis=1)&(c<=A.rules.KEY_MAX).all(axis=1)
            c=c[valid]
            c=c[A.rules.valid(c)]
            mass=A.rules.mass_of(c)
            win=np.zeros(len(c),bool)
            for lo,hi in zip(w.starts,w.ends):
                win|=(mass>=lo)&(mass<hi)
            for fk,cc,mm in zip(A.rules.pack_keys(c[win]),c[win],mass[win]):
                fk=int(fk)
                destinations=[proposed]
                # Strict Leave-Formula-Out removes same-formula PARENTS as
                # well as the true formula's known candidates.
                if args.tag=="spectral" and int(p["parent_formula_key"]) not in r["truth_formula_keys"]:
                    destinations.append(proposed_c)
                for destination in destinations:
                    prev=destination.get(fk)
                    if prev is None or float(p["score_fp_cosine"])>prev["parent_score"]:
                        destination[fk]=dict(formula_key=fk,counts=cc,mass=float(mm),parent_score=float(p["score_fp_cosine"]),
                            parent_key=p["parent_key"],parent_formula_key=int(p["parent_formula_key"]),
                            parent_rank=int(p["parent_rank"]),n_parents=1 if prev is None else prev["n_parents"]+1)
                    else:
                        prev["n_parents"]+=1
        pp=list(proposed.values())
        pc=list(proposed_c.values())
        for records in (pp,pc):
            if records:
                scores=A.score_formulas(np.stack([p["counts"] for p in records]),np.asarray([p["mass"] for p in records]),w,spectra[qkey])
                for p,s in zip(records,scores):
                    p.pop("counts")
                    p.update(llr=float(s[2]) if np.isfinite(s[2]) else None,n_entries=k_to_n.get(p["formula_key"],0))
        pp=sorted(pp,key=lambda p:(-(p["llr"] if p["llr"] is not None else -1e9),p["formula_key"]))
        record=dict(dataset=qkey[0],molecule_id=qkey[1],fold=r["fold"],is_dev04=True,
                    n_parents=len(parents),truth_formula_keys=r["truth_formula_keys"],
                    proposals=pp,truth_proposed=any(p["formula_key"] in r["truth_formula_keys"] for p in pp),
                    condition_c_proposals=pc,condition_c_valid=args.tag=="spectral")
        out.append(record)
        if ni%100==0:
            A.log(f"parent formulas {ni+1}/{len(ps)}, {time.perf_counter()-t0:.1f}s")
    (A.HERE/f"parent_{args.tag}_proposals.json").write_text(json.dumps(out,indent=1)+"\n")
    (A.HERE/f"parent_{args.tag}_proposals.record.json").write_text(json.dumps(dict(parent_path=str(args.parents),parent_sha256=A.digest(args.parents),
        query_n=len(out),delta_n=len(delta),no_mass_gate=args.tag=="h1",mass_window_da=None if args.tag=="h1" else 200,
        all_known_formula_cases=True,minimum_mass=0,
        method="H1 FP cosine; blind Rank1 formula conditioning; top25" if args.tag=="h1" else "binned fragment/NL cosine -> modcos hybrid top25; |dMW|<=200",
        condition_c_valid=args.tag=="spectral",condition_c_same_formula_parents_removed=True,
        condition_c_pool_note="fixed top25 subset after formula masking, no refill; conservative truncation",
        exclusions_reverified=True,tau_cluster=.72,violations=violations,reads=A.READS,
        elapsed=time.perf_counter()-t0,gpu_cu=0.),indent=2)+"\n")
    A.log(f"parent formulas complete, {sum(r['truth_proposed'] for r in out)}/{len(out)} truth proposed")


if __name__=="__main__":
    main()
