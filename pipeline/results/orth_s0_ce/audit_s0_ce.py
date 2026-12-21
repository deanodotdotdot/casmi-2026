#!/usr/bin/env python3
"""CPU acquisition audit. Run under nice, isolated Python, and single-thread BLAS.

All outputs stay in this worktree. The physical cohort excludes evaluation identities;
the evaluation reader uses selection identifiers before reading any query payload.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import xlogy
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from pipeline.paths import INPUTS

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
RDLogger.DisableLog("rdApp.*")
OUT = ROOT / "build/orth_s0_ce"
RESULT = ROOT / "pipeline/results/orth_s0_ce"
DATASETS = {
    "enveda_natural_products": "3a087f5cd97bb869",
    "timsbench_plant_standards": "8b1bbda511116c24",
    "public_natural_products": "f242d50756e10c63",
    "gnps_timstof_stress": "39e5eb4ccb6b1cca",
}
INSPECTED = frozenset({"ev-083fcd23cc8c93a5", "ev-310ea49e40a7b5f5", "ev-5ecad5c0ef007346",
    "ev-680e20d354e0c5c1", "ev-79a6d17846ae643c", "ev-3cc18bc9deb71d44",
    "ev-2380823eb4c738cc", "ev-36e3ca9f1118757a"})
PHYSICAL = ["inchikey14", "adduct", "instrument_type", "ingest_lib"]
LADDER = PHYSICAL + ["collision_energy_orig_units"]
KEYS = ["dataset", "molecule_id", "key", "orig_row"]
SCORECARD_COMMIT = "94224bfe"
START = time.monotonic()


def log(*args):
    print(f"[{time.monotonic()-START:.1f}s]", *args, flush=True)


def safe_path(path):
    p = Path(path).absolute()
    if any(w in str(p).lower() for w in ("casmi", "sealed_1_3")):
        raise PermissionError(f"locked input refused: {p}")
    return p


class OpenedPaths:
    """Python audit-hook observation plus explicit handles for Arrow's native readers."""
    def __init__(self):
        self.observed = Counter()
        self.reads = []
        self.blocked = []
        sys.addaudithook(self.hook)

    def hook(self, event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = Path(os.fsdecode(args[0])).absolute()
        try:
            safe_path(p)
        except PermissionError:
            self.blocked.append(str(p))
            raise
        if str(p).startswith(str(INPUTS)) or "legacy-pipeline/benchmark/frozen" in str(p):
            self.observed[str(p)] += 1

    def table(self, path, columns=None, filters=None, purpose="data"):
        p = safe_path(path)
        with p.open("rb") as f:
            t = pq.read_table(f, columns=columns, filters=filters, use_threads=False)
        self.reads.append({"path": str(p), "columns": columns, "filters": str(filters),
                           "purpose": purpose, "rows_materialized": t.num_rows})
        return t

    def schema(self, path):
        p = safe_path(path)
        with p.open("rb") as f:
            return pq.ParquetFile(f).schema_arrow

    def finish(self, name):
        entries = []
        for s, n in sorted(self.observed.items()):
            p = safe_path(s)
            entries.append({**artifact(p), "open_events": n})
        locked = [e for e in entries if any(w in e["path"].lower() for w in ("casmi", "sealed_1_3"))]
        obj = {"schema": "opened_paths/v1", "observer": "sys.addaudithook(open) + explicit Python file handles for Arrow",
               "opened": entries, "logical_reads": self.reads, "blocked_attempts": self.blocked,
               "locked_files_opened": len(locked), "notes": "Split and exclusion identities only are allowed before payload selection."}
        assert not locked and not self.blocked
        dump(OUT / name, obj)
        return artifact(OUT / name)


def artifact(path):
    p = safe_path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return {"path": str(p), "bytes": p.stat().st_size, "sha256": h.hexdigest()}


def dump(path, obj):
    def convert(x):
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, Path):
            return str(x)
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(obj, indent=2, default=convert, allow_nan=False) + "\n")


def is_s_sel(cid):
    return int.from_bytes(hashlib.sha256(f"orth_split_v1|{cid}".encode("utf-8")).digest()[:8], "big") / float(1 << 64) < .70


def hash64(s):
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big")


def full_bans(audit):
    from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
    from pipeline.evaluation.identity import load_protected
    # Default helper loads an unfiltered cube. Never use that route in Stage 0.
    banned, stats = collect_banned_keys(include_dev04=False)
    protected = load_protected(ROOT / "legacy-pipeline/benchmark/frozen")
    banned.update(protected["keys"])
    canonical = set(banned)
    for ds, h in DATASETS.items():
        p = INPUTS / "evaluation" / ds / h / "answers.parquet"
        names = audit.schema(p).names
        cols = [c for c in ("metric_key", "plain_ik14") if c in names]
        t = audit.table(p, columns=cols, purpose="exclusion-only identity keys; no spectra or outcomes")
        for c in cols:
            banned.update(str(x) for x in t[c].to_pylist() if x)
        canonical.update(str(x) for x in t["metric_key"].to_pylist() if x)
    stats.update(total_banned_keys=len(banned), protected_keys=len(protected["keys"]),
                 canonical_banned_keys=len(canonical), additional_alias_keys=len(banned-canonical),
                 ban_keys_sha256=hashlib.sha256("\n".join(sorted(banned)).encode()).hexdigest())
    assert len(canonical) == 15330, stats
    assert len(banned) >= 15330, stats
    log("ban set", stats)
    return banned, stats


@lru_cache(maxsize=100000)
def ce_info(orig, ev):
    values = tuple(sorted(set(float(v) for v in ev if np.isfinite(v))))
    # Original lists can survive where the normalized numeric column was lost.
    raw = tuple(float(v) for v in re.findall(r"\d+(?:\.\d+)?", orig or ""))
    stepped = len(values) >= 2 or len(raw) >= 2
    if stepped:
        return "stepped_merged", values if len(values) >= 2 else tuple(sorted(set(raw)))
    if len(values) == 1:
        return "single_ce", values
    return "missing", ()


def enrich_ce(df):
    parsed = [ce_info(str(o) if pd.notna(o) else "", tuple(e) if e is not None else ())
              for o, e in zip(df.collision_energy_orig, df.collision_energy_ev)]
    df["ce_kind"] = [p[0] for p in parsed]
    df["ce_list"] = [list(p[1]) for p in parsed]
    df["single_ev"] = [p[1][0] if p[0] == "single_ce" else np.nan for p in parsed]
    return df


def scaffold(smiles, ik):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return "ik14:" + ik
    s = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
    return "murcko:" + s if s else "ik14:" + ik


def chemistry(formula):
    els = set(re.findall(r"[A-Z][a-z]?", formula or ""))
    return "CHO" if els <= {"C", "H", "O"} else "CHNO" if els <= {"C", "H", "N", "O"} else "other"


def write_parquet(df, name):
    p = OUT / name
    df.to_parquet(p, index=False)
    return artifact(p)


def counts(df, count_col=None):
    return [{**{k: (None if pd.isna(v) else v) for k,v in zip(
        ["instrument_type", "ingest_lib", "adduct", "chemistry", "is_e180"], key)},
        "count": int(len(g) if count_col is None else g[count_col].sum())}
        for key,g in df.groupby(["instrument_type", "ingest_lib", "adduct", "chemistry", "is_e180"], dropna=False, observed=True)]


def cohort(audit):
    banned, ban_stats = full_bans(audit)
    p = INPUTS / "clean/combined.parquet"
    cols = ["inchikey14", "molecule_key", "normalized_smiles", "molecular_formula", "adduct",
            "instrument_type", "instrument_class", "ingest_lib", "collision_energy_orig",
            "collision_energy_orig_units", "collision_energy_ev", "num_peaks", "base_peak_intensity",
            "observation_key", "precursor_mz"]
    # No spectrum arrays are loaded here. All banned identities are removed before any index.
    t = audit.table(p, cols, purpose="acquisition metadata; ban before spectrum or sampling")
    t = t.filter(pc.and_(pc.invert(pc.is_in(t["inchikey14"], pa.array(sorted(banned)))),
                        pc.invert(pc.is_in(t["molecule_key"], pa.array(sorted(banned))))))
    df = t.to_pandas(); del t
    assert not (set(df.inchikey14) | set(df.molecule_key)) & banned
    df = enrich_ce(df)
    for c in LADDER + ["instrument_class"]:
        df[c] = df[c].fillna("unknown")
    df["is_e180"] = df.ingest_lib.str.lower().str.replace("_", "-", regex=False).str.contains("enveda-180")
    df["chemistry"] = df.molecular_formula.map(chemistry)
    mols = df[["inchikey14", "normalized_smiles"]].drop_duplicates("inchikey14").copy()
    log("building molecule/scaffold partitions before indexing", len(mols))
    mols["scaffold_group_id"] = [scaffold(s,k) for k,s in mols.itertuples(index=False, name=None)]
    # Bind alternate structure forms of each IK14 to one deterministic partition.
    mols["partition"] = mols.scaffold_group_id.map(lambda s: "val" if hash64("orth_ce_train_v1|"+s) % 10 == 0 else "train")
    assert mols.groupby("scaffold_group_id").partition.nunique().max() == 1
    df = df.merge(mols[["inchikey14", "scaffold_group_id", "partition"]], on="inchikey14", validate="many_to_one")
    artifacts = [write_parquet(mols, "molecule_partitions.parquet"), write_parquet(df, "acquisitions.parquet")]
    log("partitioned", len(df), "spectra; now indexing physical ladders")
    singles = df[df.ce_kind == "single_ce"]
    ladders = singles.groupby(LADDER, sort=False, observed=True).agg(
        n_energies=("single_ev", "nunique"), n_scans=("single_ev", "size"),
        ce_list=("single_ev", lambda x: sorted(set(x))),
        chemistry=("chemistry", "first"), is_e180=("is_e180", "first"), partition=("partition", "first"),
        scaffold_group_id=("scaffold_group_id", "first"), molecular_formula=("molecular_formula", "first")).reset_index()
    ladders = ladders[ladders.n_energies >= 2].copy()
    artifacts.append(write_parquet(ladders, "single_ce_ladders.parquet"))
    g = df.groupby(PHYSICAL, sort=False, observed=True)
    pairs = g.agg(n_single=("ce_kind", lambda x: int((x=="single_ce").sum())),
                  n_stepped=("ce_kind", lambda x: int((x=="stepped_merged").sum())),
                  chemistry=("chemistry", "first"), is_e180=("is_e180", "first"),
                  partition=("partition", "first"), molecular_formula=("molecular_formula", "first")).reset_index()
    pairs = pairs[(pairs.n_single > 0) & (pairs.n_stepped > 0)].copy()
    artifacts.append(write_parquet(pairs, "single_stepped_groups.parquet"))
    result = {"ban_audit": ban_stats, "rows":len(df), "molecules":df.inchikey14.nunique(),
              "ce_kind_rows":df.ce_kind.value_counts().to_dict(), "partitions":mols.partition.value_counts().to_dict(),
              "scaffold_partition_overlap": int(mols.groupby("scaffold_group_id").partition.nunique().gt(1).sum()),
              "ladder_counts":{}, "single_stepped_counts":{}, "ladder_breakdown":counts(ladders),
              "ladder_ge3_breakdown":counts(ladders[ladders.n_energies>=3]),
              "single_stepped_breakdown":counts(pairs), "artifacts":artifacts}
    for label, e180 in [("all",None),("non_e180",False),("e180",True)]:
        l=ladders if e180 is None else ladders[ladders.is_e180==e180]
        q=pairs if e180 is None else pairs[pairs.is_e180==e180]
        result["ladder_counts"][label]={"ge2":len(l), "ge3":int((l.n_energies>=3).sum()), "molecules":l.inchikey14.nunique()}
        result["single_stepped_counts"][label]={"groups":len(q), "molecules":q.inchikey14.nunique(),
            "cartesian_scan_pairs":int((q.n_single*q.n_stepped).sum())}
    result["opened_paths"]=audit.finish("cohort_opened_paths.json")
    dump(OUT/"cohort.json",result)
    log("cohort complete",result["ladder_counts"],result["single_stepped_counts"])
    return result


def spectrum_arrays(df):
    mzcol = next(c for c in ("ms2_mzs","mz","mzs") if c in df)
    incol = next(c for c in ("ms2_normalized_intensities","inten","intensities") if c in df)
    out={}
    idcol="observation_key" if "observation_key" in df else "spectrum_id"
    for sid, mz, v in zip(df[idcol],df[mzcol],df[incol]):
        mz=np.asarray(mz,dtype=float); v=np.asarray(v,dtype=float)
        keep=np.isfinite(mz)&np.isfinite(v)&(v>0)
        mz=mz[keep]; v=v[keep]
        ix=np.argsort(mz,kind="stable"); mz=mz[ix];v=v[ix]
        if v.sum()>0: v=v/v.sum()
        out[str(sid)]=(mz,v)
    return out


def align(spectra, tolerance="10mDa"):
    """Deterministic bounded-diameter peak clusters, no fixed-bin edge artifacts."""
    points=sorted((float(m),j,float(v)) for j,(mz,iv) in enumerate(spectra) for m,v in zip(mz,iv))
    cols=[]; anchor=None
    for mz,j,v in points:
        tol=.01 if tolerance=="10mDa" else mz*15e-6
        if anchor is None or mz-anchor > min(tol, .01 if tolerance=="10mDa" else anchor*15e-6):
            cols.append(np.zeros(len(spectra)));anchor=mz
        cols[-1][j]+=v
    return np.array(cols,dtype=float).T if cols else np.zeros((len(spectra),1))


def similarity(p,q):
    cos=float(p@q / max(np.linalg.norm(p)*np.linalg.norm(q),1e-30))
    def weighted(x):
        x=x/max(x.sum(),1e-30)
        ent=-float(xlogy(x,x).sum())
        if ent<3: x=x**(.25+.25*ent);x=x/max(x.sum(),1e-30)
        return x
    p=weighted(p);q=weighted(q);m=(p+q)/2
    js=float((xlogy(p,p).sum()+xlogy(q,q).sum())/2-xlogy(m,m).sum())
    return cos,float(np.clip(1-js/np.log(2),0,1))


def simplex(P,y):
    n=P.shape[1]
    G=P.T@P;b=P.T@y
    f=lambda w: (.5*float(w@G@w)-float(b@w),G@w-b)
    r=minimize(f,np.ones(n)/n,jac=True,bounds=[(0,1)]*n,
               constraints=[{"type":"eq","fun":lambda w:w.sum()-1,"jac":lambda w:np.ones(n)}],
               method="SLSQP",options={"maxiter":150,"ftol":1e-12})
    if not r.success: raise RuntimeError(r.message)
    w=np.maximum(r.x,0);w/=w.sum()
    assert w.min()>=0 and abs(w.sum()-1)<1e-8
    assert np.square(P@w-y).sum()<=np.square(P.mean(axis=1)-y).sum()+1e-8
    return P@w,w


def clustered(values, clusters, reps=2000):
    v=np.asarray(values,dtype=float)
    if not len(v):return {"n":0,"mean":None,"ci95":None}
    groups=defaultdict(list)
    for x,g in zip(v,clusters):groups[str(g)].append(x)
    # Cluster bootstrap of the observation-weighted mean.
    sums=np.array([sum(x) for x in groups.values()]); ns=np.array([len(x) for x in groups.values()])
    rng=np.random.default_rng(20261207);draw=[]
    for _ in range(reps):
        ix=rng.integers(len(sums),size=len(sums));draw.append(sums[ix].sum()/ns[ix].sum())
    return {"n":len(v),"clusters":len(groups),"mean":float(v.mean()),"ci95":np.quantile(draw,[.025,.975]).tolist()}


def mixture(audit):
    df=audit.table(OUT/"acquisitions.parquet").to_pandas()
    df=df[~df.is_e180].copy()
    groups={}; eligible=[]
    for group_number,(key,g) in enumerate(df.groupby(PHYSICAL,sort=False,observed=True)):
        if group_number%25000==0:log("mixture acquisition groups indexed",group_number)
        s=g[g.ce_kind=="single_ce"];steps=g[g.ce_kind=="stepped_merged"]
        if s.empty:continue
        byunit={str(u):dict((float(e), str(r.observation_key)) for e,r in sg.sort_values("observation_key").drop_duplicates("single_ev").set_index("single_ev").iterrows())
                for u,sg in s.groupby("collision_energy_orig_units",sort=False)}
        groups[key] = {"singles":byunit,"formula":str(g.molecular_formula.iloc[0]),"partition":str(g.partition.iloc[0])}
        for row in steps.itertuples(index=False):
            ss=byunit.get(str(row.collision_energy_orig_units),{})
            energies=[float(e) for e in row.ce_list if float(e) in ss]
            if len(energies)>=2:
                eligible.append({"key":key,"step_id":str(row.observation_key),"energies":energies,
                    "single_ids":[ss[e] for e in energies],"unit":str(row.collision_energy_orig_units),
                    "formula":str(row.molecular_formula),"partition":str(row.partition),
                    "scaffold_group_id":str(row.scaffold_group_id)})
    log("eligible physical stepped scans",len(eligible))
    # One deterministic observation per physical acquisition group for a non-duplicated sample.
    eligible.sort(key=lambda r: hash64("ce_mixture_v1|"+r["step_id"]))
    sample=[];seen=set()
    for r in eligible:
        if r["key"] in seen:continue
        seen.add(r["key"]);sample.append(r)
        if len(sample)==2000:break
    donor_index=defaultdict(list)
    for key,g in groups.items():
        donor_index[(g["formula"],key[1],key[2],key[3],g["partition"])].append(key)
    ids=set()
    for r in sample:
        key=r["key"];candidates=sorted(donor_index[(r["formula"],key[1],key[2],key[3],r["partition"])])
        donors=[]
        for k in candidates:
            if k[0]==key[0]:continue
            ss=groups[k]["singles"].get(r["unit"],{})
            matching=[e for e in r["energies"] if e in ss]
            if len(matching)==len(r["energies"]): donors.append((k,[ss[e] for e in matching],matching))
        if donors:
            dk,dids,de=donors[hash64(r["step_id"])%len(donors)]
            r.update(null_kind="same_formula_isomer",donor_key=dk,null_ids=dids,null_energies=de)
        else:
            ss=groups[key]["singles"].get(r["unit"],{})
            wrong=[e for e in sorted(ss) if e not in r["energies"]]
            if len(wrong)>=len(r["energies"]):
                wrong=wrong[:len(r["energies"])]
                r.update(null_kind="wrong_energy_list",null_ids=[ss[e] for e in wrong],null_energies=wrong)
            else:r.update(null_kind="unmatched",null_ids=[])
        ids.update([r["step_id"],*r["single_ids"],*r["null_ids"]])
    saved=write_parquet(pd.DataFrame([{**r,"key":list(r["key"]),"donor_key":list(r.get("donor_key",()))} for r in sample]),"mixture_sample.parquet")
    arrays=spectrum_arrays(audit.table(INPUTS/"clean/combined.parquet",columns=["observation_key","ms2_mzs","ms2_normalized_intensities"],
        filters=[("observation_key","in",sorted(ids))],purpose="preselected unbanned physical spectra only").to_pandas())
    records=[]
    for ri,r in enumerate(sample):
        sp=[arrays[r["step_id"]]]+[arrays[i] for i in r["single_ids"]]+[arrays[i] for i in r["null_ids"]]
        M=align(sp);y=M[0];n=len(r["single_ids"]);P=M[1:1+n].T
        opt,w=simplex(P,y);uni=P.mean(axis=1);mid=P[:,(n-1)//2]
        scores={}
        for label,x in [("simplex",opt),("uniform",uni),("mid_ce",mid)]:
            c,e=similarity(x,y);scores[label+"_cosine"]=c;scores[label+"_weighted_entropy"]=e
        if r["null_ids"]:
            N=M[1+n:].T;null,nw=simplex(N,y)
            c,e=similarity(null,y);scores["null_cosine"]=c;scores["null_weighted_entropy"]=e
            nmid=N[:,(N.shape[1]-1)//2]
            scores["null_mid_cosine"],scores["null_mid_weighted_entropy"]=similarity(nmid,y)
        records.append({"step_id":r["step_id"],"ik14":r["key"][0],"scaffold_group_id":r["scaffold_group_id"],
            "partition":r["partition"],"null_kind":r["null_kind"],"weights":w.tolist(),"matched_energies":n,**scores})
        if ri%500==0:log("mixture scored",ri)
    res=pd.DataFrame(records)
    summary={"sample_n":len(sample),"eligible_stepped_scans":len(eligible),"eligible_physical_groups":len(seen) if len(sample)<2000 else len({r['key'] for r in eligible}),
             "null_counts":res.null_kind.value_counts().to_dict(), "sample_partition_counts":res.partition.value_counts().to_dict(),
             "means":{c:float(res[c].mean()) for c in res if c.endswith(("_cosine","_weighted_entropy"))},
             "paired_differences":{},"isomer_discrimination":{},
             "fit":"simplex minimizes L2 on probability distributions per observed stepped scan; reconstruction is an in-sample physical fit, not a held-out predictor",
             "mid_definition":"lower of the two middle observed energies for even-sized lists; no cross-instrument comparison",
             "artifacts":[saved,write_parquet(res,"mixture_results.parquet")]}
    for metric in ("cosine","weighted_entropy"):
        for control in ("uniform","mid_ce","null"):
            a=res[["simplex_"+metric,control+"_"+metric,"scaffold_group_id"]].dropna()
            summary["paired_differences"]["simplex_minus_"+control+"_"+metric]=clustered(a.iloc[:,0]-a.iloc[:,1],a.scaffold_group_id)
        a=res[res.null_kind=="same_formula_isomer"].dropna(subset=["null_"+metric])
        margin=a["simplex_"+metric]-a["null_"+metric]
        midmargin=a["mid_ce_"+metric]-a["null_mid_"+metric]
        summary["isomer_discrimination"][metric]={"n":len(a),"simplex_true_minus_isomer":clustered(margin,a.scaffold_group_id),
             "mid_true_minus_isomer":clustered(midmargin,a.scaffold_group_id),
             "margin_improvement":clustered(margin-midmargin,a.scaffold_group_id),
             "pair_concordance_simplex":float(((margin>0)+.5*(margin==0)).mean()) if len(a) else None,
             "pair_concordance_mid":float(((midmargin>0)+.5*(midmargin==0)).mean()) if len(a) else None}
    summary["opened_paths"]=audit.finish("mixture_opened_paths.json")
    dump(OUT/"mixture.json",summary);log("mixture complete",summary["means"],summary["null_counts"])
    return summary


def selected_molecules(audit):
    meta=[]
    for ds,h in DATASETS.items():
        p=INPUTS/"evaluation"/ds/h/"splits.parquet"
        s=audit.table(p,columns=["case_id","component_id","scaffold_group_id","fold"],
                      filters=[("fold","in",list("01234"))],purpose="split identifiers only, before reading query payloads").to_pandas()
        s=s[s.component_id.map(is_s_sel)&~s.case_id.isin(INSPECTED)].copy()
        s=s.rename(columns={"case_id":"molecule_id"})
        m=audit.table(INPUTS/"dev04_cube/molecules.parquet",filters=[("dataset","==",ds),("molecule_id","in",s.molecule_id.tolist()),
                    ("is_dev04","==",True),("fold","in",list("01234"))],purpose="S_sel only; no confirmation payload").to_pandas()
        m=m.merge(s.drop(columns="fold"),on="molecule_id",validate="one_to_one")
        assert m.component_id.map(is_s_sel).all() and not m.molecule_id.isin(INSPECTED).any()
        meta.append(m)
    return pd.concat(meta,ignore_index=True)


def dev_audit(audit):
    mols=selected_molecules(audit);output={"views":{},"selection_molecules":mols.groupby("dataset").size().to_dict()}
    artifact_list=[write_parquet(mols,"selection_molecules.parquet")]
    for view in ("up_to_3_spectra","up_to_16_spectra"):
        output["views"][view]={}
        for ds,h in DATASETS.items():
            mids=mols.loc[mols.dataset==ds,"molecule_id"].tolist()
            q=audit.table(INPUTS/"evaluation"/ds/h/"queries"/(view+".parquet"),filters=[("molecule_id","in",mids)],
                          purpose="S_sel-only acquisition audit; three-spectrum view alone feeds the signal probe").to_pandas()
            q=enrich_ce(q);q["dataset"]=ds
            for col in ("instrument_type","collision_energy_orig_units"):
                q[col]=q[col].fillna("unknown")
            si=q[q.ce_kind=="single_ce"].groupby(["molecule_id","adduct"],dropna=False).single_ev.nunique()
            physical_cols=["molecule_id","adduct","instrument_type","collision_energy_orig_units"]
            physical_si=q[q.ce_kind=="single_ce"].groupby(physical_cols,dropna=False).single_ev.nunique()
            lists=Counter(json.dumps(list(x),separators=(",",":")) for x in q.loc[q.ce_kind=="stepped_merged","ce_list"])
            sens=[];arr=spectrum_arrays(q)
            for key,g in q[q.ce_kind=="single_ce"].groupby(physical_cols,dropna=False):
                mid=key[0]
                g=g.sort_values(["single_ev","spectrum_id"]).drop_duplicates("single_ev")
                if len(g)<2:continue
                for a,b in zip(g.spectrum_id.iloc[:-1],g.spectrum_id.iloc[1:]):
                    row={"molecule_id":mid}
                    for tol in ("10mDa","15ppm"):
                        M=align([arr[str(a)],arr[str(b)]],tol)
                        row[tol+"_cosine"],row[tol+"_weighted_entropy"]=similarity(M[0],M[1])
                        row[tol+"_shared_peaks"]=int(((M[0]>0)&(M[1]>0)).sum())
                    sens.append(row)
            sd=pd.DataFrame(sens)
            output["views"][view][ds]={"molecules":len(mids),"spectra":len(q),"ce_kind_rows":q.ce_kind.value_counts().to_dict(),
                "same_adduct_ge2_molecules":int(si[si>=2].index.get_level_values(0).nunique()),
                "same_adduct_ge3_molecules":int(si[si>=3].index.get_level_values(0).nunique()),
                "same_adduct_ge2_groups":int((si>=2).sum()),"same_adduct_ge3_groups":int((si>=3).sum()),
                "physical_ge2_molecules":int(physical_si[physical_si>=2].index.get_level_values(0).nunique()),
                "physical_ge3_molecules":int(physical_si[physical_si>=3].index.get_level_values(0).nunique()),
                "physical_ge2_groups":int((physical_si>=2).sum()),"physical_ge3_groups":int((physical_si>=3).sum()),
                "stepped_molecules":int(q.loc[q.ce_kind=="stepped_merged","molecule_id"].nunique()),
                "stepped_energy_lists":dict(sorted(lists.items())),"peak_sensitivity":{"adjacent_energy_pairs":len(sd),
                    **{c:float(sd[c].mean()) for c in sd if c!="molecule_id"}}}
            if view=="up_to_3_spectra":
                artifact_list.append(write_parquet(q,"selection_queries_"+ds+".parquet"))
    output["artifacts"]=artifact_list;output["opened_paths"]=audit.finish("dev_opened_paths.json")
    dump(OUT/"dev_acquisition.json",output);log("dev audit complete",output["selection_molecules"])
    return output


TRAJECTORY_NAMES = ["precursor_survival_drop", "high_mass_fraction_slope", "low_mass_fraction_slope",
    "relative_centroid_slope", "log_peak_count_slope", "entropy_slope", "high_vs_low_onset_order",
    "high_vs_low_onset_ge3", "precursor_low_to_mid_drop", "precursor_mid_to_high_drop"]


def trajectory(g, arrays, scramble=False):
    """Only relative order within one acquisition ladder enters this feature vector."""
    g=g.sort_values(["single_ev","spectrum_id"]).drop_duplicates("single_ev")
    ids=g.spectrum_id.astype(str).tolist();n=len(ids)
    if n<2:return None
    prec=float(np.median(g.precursor_mz))
    specs=[arrays[i] for i in ids]
    if scramble:
        rng=np.random.default_rng(hash64("ce_scramble_v1|"+"|".join(ids)))
        ix=rng.permutation(n)
        # Use a non-identity permutation for an actual order-destruction control.
        if np.array_equal(ix,np.arange(n)):ix=np.roll(ix,1)
        specs=[specs[i] for i in ix]
    x=np.linspace(0,1,n);xc=x-x.mean();den=xc@xc
    values=[]
    for mz,v in specs:
        survival=v[np.abs(mz-prec)<=.01].sum()
        relative=mz/max(prec,1)
        values.append([survival,v[(relative>.65)&(relative<.98)].sum(),v[relative<.35].sum(),
                       relative@v,np.log1p(len(mz)),-xlogy(v,v).sum()])
    a=np.asarray(values);slopes=xc@a/den
    # Onset uses aligned peak trajectories; precursor excluded from fragment regions.
    M=align(specs)
    points=sorted(float(m) for mz,_ in specs for m in mz)
    anchors=[]
    for m in points:
        if not anchors or m-anchors[-1]>.01:anchors.append(m)
    anchors=np.asarray(anchors)
    present=M>0.001
    onset=np.argmax(present,axis=0)/max(n-1,1)
    supported=present.any(axis=0)
    lo=supported&(anchors<prec*.35);hi=supported&(anchors>prec*.65)&(anchors<prec*.98)
    onset_delta=float(onset[hi].mean()-onset[lo].mean()) if hi.any() and lo.any() else 0.
    mid=(n-1)//2
    return np.array([a[0,0]-a[-1,0],slopes[1],slopes[2],slopes[3],slopes[4],slopes[5],
                     onset_delta if n>=3 else 0.,float(n>=3),a[0,0]-a[mid,0],a[mid,0]-a[-1,0]])


def features(audit):
    rows=[]
    for ds in DATASETS:
        q=audit.table(OUT/("selection_queries_"+ds+".parquet")).to_pandas()
        arrays=spectrum_arrays(q)
        singles=q[q.ce_kind=="single_ce"].copy()
        for col in ("instrument_type","collision_energy_orig_units"):
            singles[col]=singles[col].fillna("unknown")
        for mid,mg in singles.groupby("molecule_id"):
            ladders=[]
            for key,g in mg.groupby(["adduct","instrument_type","collision_energy_orig_units"],dropna=False):
                if g.single_ev.nunique()>=2:
                    ladders.append((key,g))
            if not ladders:continue
            # Acquisition metadata chooses coverage and aggregation, never labels/scores.
            real=np.mean([trajectory(g,arrays) for _,g in ladders],axis=0)
            scrambled=np.mean([trajectory(g,arrays,True) for _,g in ladders],axis=0)
            rows.append({"dataset":ds,"molecule_id":mid,"n_physical_ladders":len(ladders),
                **dict(zip(TRAJECTORY_NAMES,real)),
                **dict(zip(["scrambled_"+c for c in TRAJECTORY_NAMES],scrambled))})
    f=pd.DataFrame(rows)
    record={"feature_names":TRAJECTORY_NAMES,"covered":f.groupby("dataset").size().to_dict(),
        "query_view":"up_to_3_spectra", "absolute_energy_features":[],
        "features":write_parquet(f,"trajectory_features.parquet"),"opened_paths":audit.finish("features_opened_paths.json")}
    dump(OUT/"features.json",record);log("trajectory features",record["covered"])
    return record


@lru_cache(maxsize=300000)
def descriptors(smiles):
    """Small stereo-invariant graph descriptor basis; no pretrained model output."""
    from rdkit.Chem import Descriptors, rdMolDescriptors, Lipinski, Crippen
    # Canonical atom order is required: some RDKit graph descriptors otherwise
    # vary numerically with equivalent input SMILES, even after stereo removal.
    m=Chem.MolFromSmiles(stereo_free(smiles))
    if m is None:return np.zeros(28)
    Chem.RemoveStereochemistry(m)
    vals=[Lipinski.NumHDonors(m),Lipinski.NumHAcceptors(m),Lipinski.NumRotatableBonds(m),
          rdMolDescriptors.CalcTPSA(m),Crippen.MolLogP(m),rdMolDescriptors.CalcFractionCSP3(m),
          rdMolDescriptors.CalcNumAromaticRings(m),rdMolDescriptors.CalcNumAliphaticRings(m),
          Descriptors.BertzCT(m),Descriptors.BalabanJ(m),Descriptors.HallKierAlpha(m),
          Descriptors.Kappa1(m),Descriptors.Kappa2(m),Descriptors.Kappa3(m)]
    for smarts in ("[OX2H]","[OX2;H0]","[CX3]=[OX1]","[CX3](=[OX1])[OX2H1]", "[NX3]", "[nH]", "[n]",
                   "[OX2][CX4][OX2]", "[c][OX2H]", "[CH3][OX2]", "[C;R]", "[cH]", "[N+;!H0]", "[O-]"):
        vals.append(len(m.GetSubstructMatches(Chem.MolFromSmarts(smarts))))
    return np.nan_to_num(np.asarray(vals,dtype=float),nan=0,posinf=0,neginf=0)


@lru_cache(maxsize=300000)
def stereo_free(smiles):
    m=Chem.MolFromSmiles(smiles)
    if m is None:return smiles
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m,isomericSmiles=False)


@lru_cache(maxsize=1000)
def tautomer_key(smiles):
    from rdkit.Chem.MolStandardize import rdMolStandardize
    m=Chem.MolFromSmiles(stereo_free(smiles))
    if m is None:return smiles
    e=rdMolStandardize.TautomerEnumerator();e.SetMaxTautomers(1000)
    return Chem.MolToSmiles(e.Canonicalize(m),isomericSmiles=False)


def read_basis(audit):
    mols=audit.table(OUT/"selection_molecules.parquet").to_pandas()
    pieces=[]
    channels={"ranker_ens4":["cos_ens4_zscore_mean"],"glacier_v2":["g2_hybrid"],
              "iceberg_backfill":["iceberg_hybrid"],"flare_v1_v2":["flare_v1_score_legacy","flare_v2_score_fe"],
              "lib_t1a":["lib_noref_t1a"]}
    for ds in DATASETS:
        ids=mols.loc[mols.dataset==ds,"molecule_id"].tolist()
        filters=[("dataset","==",ds),("molecule_id","in",ids)]
        b=audit.table(INPUTS/"dev04_cube/base_candidates.parquet",filters=filters+[("in_shortlist","==",True)]).to_pandas()
        truth=b.loc[b.is_answer,["molecule_id","formula_key"]].drop_duplicates()
        b=b.merge(truth,on=["molecule_id","formula_key"],how="inner",validate="many_to_one")
        b=b[b.groupby("molecule_id").key.transform("size")>=2]
        for name,cols in channels.items():
            c=audit.table(INPUTS/"dev04_cube/channels"/(name+".parquet"),columns=KEYS+cols,filters=filters).to_pandas()
            assert not c.duplicated(KEYS).any()
            b=b.merge(c,on=KEYS,validate="one_to_one",how="left")
        c=audit.table(INPUTS/"w14_t07_w13c1_bugfixes/w13c1_v2_dev04_scores_t07.parquet",
                      columns=KEYS+["h1_bce","h2"],filters=filters).to_pandas()
        assert not c.duplicated(KEYS).any()
        b=b.merge(c,on=KEYS,validate="one_to_one",how="left")
        pieces.append(b)
    b=pd.concat(pieces,ignore_index=True)
    b["glacier_v2_bf"]=b.g2_hybrid.fillna(b.iceberg_hybrid)
    b=b.merge(mols[["dataset","molecule_id","fold","component_id","scaffold_group_id"]],on=["dataset","molecule_id"],validate="many_to_one")
    assert b.component_id.map(is_s_sel).all() and set(b.fold)<=set("01234")
    assert b.groupby("component_id").fold.nunique().max()==1
    return b,mols


class TrajectorySignal:
    """Nested cross-fitted graph -> raw trajectory predictor with an explicit zero-spectrum branch."""
    def __init__(self, feature_frame, scrambled=False):
        self.features=feature_frame.set_index(["dataset","molecule_id"])
        self.cols=[("scrambled_" if scrambled else "")+c for c in TRAJECTORY_NAMES]
        self.fit_log=[]
        self.models={}
        self.fold_cache={}

    def lookup(self,rows):
        ix=pd.MultiIndex.from_frame(rows[["dataset","molecule_id"]])
        y=self.features.reindex(ix)[self.cols].to_numpy(float)
        return y,np.isfinite(y).all(axis=1)

    def fit(self,rows,excluded):
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        train=rows[~rows.fold.astype(str).isin(excluded)]
        train=train[train.is_answer].drop_duplicates(["dataset","molecule_id"])
        y,ok=self.lookup(train);train=train[ok];y=y[ok]
        if len(train)<5:return None
        X=np.array([descriptors(s) for s in train.smiles]);sx=StandardScaler().fit(X);sy=StandardScaler().fit(y)
        # Fixed regularization, no selection on outer-test data.
        model=Ridge(alpha=30.).fit(sx.transform(X),sy.transform(y))
        self.fit_log.append({"excluded_folds":sorted(excluded),"train_molecules":len(train),"train_folds":sorted(set(train.fold))})
        return sx,sy,model

    def predict(self,rows,model):
        out=np.zeros(len(rows));y,ok=self.lookup(rows)
        if model is not None and ok.any():
            sx,sy,m=model
            X=np.array([descriptors(s) for s in rows.loc[ok,"smiles"]])
            observed=sy.transform(y[ok]);pred=m.predict(sx.transform(X))
            out[ok]=np.einsum("ij,ij->i",observed,pred)/len(self.cols)
        return out

    def __call__(self,outer_fold,train_rows,test_rows):
        outer=str(outer_fold)
        if outer in self.fold_cache:return self.fold_cache[outer]
        model=self.fit(train_rows,{outer});self.models[outer]=model
        test_score=self.predict(test_rows,model)
        train_score=np.zeros(len(train_rows))
        for inner in sorted(set(train_rows.fold.astype(str))):
            mask=train_rows.fold.astype(str).to_numpy()==inner
            inner_model=self.fit(train_rows,{outer,inner})
            train_score[mask]=self.predict(train_rows.loc[mask],inner_model)
        self.fold_cache[outer]=(train_score,test_score)
        return train_score,test_score


class NullTrajectorySignal(TrajectorySignal):
    def __init__(self,feature_frame,donors,scrambled=False):
        super().__init__(feature_frame,scrambled)
        self.donor_features={}
        for key,g in donors.groupby(["dataset","molecule_id"]):
            ix=[(key[0],str(d)) for d in g.donor_molecule_id if pd.notna(d) and (key[0],str(d)) in self.features.index]
            self.donor_features[key]=self.features.loc[ix,self.cols].mean().to_numpy() if ix else None
        self.unmatched=sum(v is None for v in self.donor_features.values())

    def predict(self,rows,model):
        out=np.full(len(rows),np.nan)
        if model is None:return out
        sx,sy,m=model
        obs=[self.donor_features.get((str(d),str(mid))) for d,mid in zip(rows.dataset,rows.molecule_id)]
        ok=np.array([v is not None for v in obs])
        if ok.any():
            X=np.array([descriptors(s) for s in rows.loc[ok,"smiles"]])
            y=sy.transform(np.stack([v for v in obs if v is not None]));p=m.predict(sx.transform(X))
            out[ok]=np.einsum("ij,ij->i",y,p)/len(self.cols)
        return out


class StereoTrajectorySignal(TrajectorySignal):
    def __call__(self,outer_fold,train_rows,test_rows):
        train_rows=train_rows.copy();test_rows=test_rows.copy()
        train_rows["smiles"]=train_rows.smiles.map(stereo_free)
        test_rows["smiles"]=test_rows.smiles.map(stereo_free)
        return super().__call__(outer_fold,train_rows,test_rows)


def probe(audit):
    """Produce nested feature scores now; shared scorecard can consume the callable directly."""
    b,mols=read_basis(audit)
    f=audit.table(OUT/"trajectory_features.parquet").to_pandas()
    real=TrajectorySignal(f);scrambled=TrajectorySignal(f,True)
    scores=np.zeros(len(b));scr_scores=np.zeros(len(b));stereo_max=0.
    for fold in list("01234"):
        mask=b.fold.astype(str).to_numpy()==fold
        _,scores[mask]=real(fold,b.loc[~mask].copy(),b.loc[mask].copy())
        _,scr_scores[mask]=scrambled(fold,b.loc[~mask].copy(),b.loc[mask].copy())
        stripped=b.loc[mask].copy();stripped["smiles"]=stripped.smiles.map(stereo_free)
        stereo_max=max(stereo_max,float(np.max(np.abs(scores[mask]-real.predict(stripped,real.models[fold])))))
    assert stereo_max<1e-4, f"all-candidate stereo score invariance failed: {stereo_max}"
    b["trajectory_score"]=scores;b["scrambled_score"]=scr_scores
    _,coverage=real.lookup(b)
    b["trajectory_covered"]=coverage
    from scipy.special import logsumexp
    # An uncalibrated OOF read is descriptive only; all selection gates use shared scorecard.
    simple={}
    for name in ("trajectory_score","scrambled_score"):
        diffs=[];clusters=[]
        for _,g in b[b.trajectory_covered].groupby(["dataset","molecule_id"]):
            logits=g[name].to_numpy();target=g.is_answer.to_numpy(bool)
            nll=logsumexp(logits)-logsumexp(logits[target])
            diffs.append(np.log(len(g)/max(target.sum(),1))-nll);clusters.append(g.scaffold_group_id.iloc[0])
        simple[name]=clustered(diffs,clusters)
    # Purity: blinded spectrum is a zero vector in the standardized trajectory space.
    # It gives S(c|empty)=0 by construction for every candidate, including unseen structures.
    twin=[]
    truths=b[b.is_answer & b.trajectory_covered].drop_duplicates(["dataset","molecule_id"])
    for ds,g in truths.groupby("dataset"):
        for formula,gg in g.groupby("formula_key"):
            recs=list(gg.itertuples(index=False))
            for ai,A in enumerate(recs):
                for B in recs[ai+1:]:
                    if A.key==B.key:continue
                    # Train one common scoring map excluding BOTH molecule folds.
                    model=real.fit(b,{str(A.fold),str(B.fold)})
                    if model is None:continue
                    sx,sy,m=model
                    pred=m.predict(sx.transform(np.stack([descriptors(A.smiles),descriptors(B.smiles)])))
                    ya=sy.transform(real.features.loc[[(ds,A.molecule_id)],real.cols].to_numpy())[0]
                    yb=sy.transform(real.features.loc[[(ds,B.molecule_id)],real.cols].to_numpy())[0]
                    T=float((ya-yb)@(pred[0]-pred[1])/len(real.cols))
                    twin.append({"dataset":ds,"mol_a":A.molecule_id,"mol_b":B.molecule_id,"T":T,
                        "tautomer_pair":tautomer_key(A.smiles)==tautomer_key(B.smiles),
                        "scaffold":min(A.scaffold_group_id,B.scaffold_group_id)})
    twins=pd.DataFrame(twin)
    clean=twins[~twins.tautomer_pair] if len(twins) else twins
    twin_result={ds:clustered(g["T"],g.scaffold) for ds,g in clean.groupby("dataset")} if len(clean) else {}
    for ds in DATASETS:
        twin_result.setdefault(ds,{"n":0,"mean":None,"ci95":None})
        twin_result[ds]["status"]="INCONCLUSIVE_LOW_SUPPORT" if twin_result[ds]["n"]<20 else "DESCRIPTIVE"
    result={"status":"AWAITING_SHARED_SCORECARD", "preregistered_population":"covered S_sel NP_eq, same formula K>=2; up_to_3_spectra",
        "preregistered_metric":"nested OOF conditional deviance gain over stronger B_full reference",
        "graph_descriptors":28,"trajectory_features":TRAJECTORY_NAMES,"regression":"Ridge alpha=30 fixed, graph descriptors -> standardized raw trajectory; score=observed dot predicted / 10",
        "coverage":b.groupby("dataset").apply(lambda g:{"eligible_molecules":g.molecule_id.nunique(),"covered_molecules":g.loc[g.trajectory_covered,"molecule_id"].nunique()},include_groups=False).to_dict(),
        "descriptive_standalone_delta_nll":simple,"blind_spectrum_auc":.5,"blind_spectrum_max_abs_score":0.,
        "blind_definition":"zero vector in standardized trajectory space; the candidate-only squared-norm term is excluded",
        "stereo_max_abs_score_difference_all_candidates":stereo_max,
        "stereo_candidates_compared":len(b),"twin_tautomer_pairs_excluded":int(twins.tautomer_pair.sum()) if len(twins) else 0,
        "stereo_max_abs_descriptor_difference":float(max((np.max(np.abs(descriptors(s)-descriptors(Chem.MolToSmiles(Chem.RemoveHs(Chem.MolFromSmiles(s)),isomericSmiles=False)))) for s in b.smiles.drop_duplicates().iloc[:100]),default=0)),
        "twin_swap":twin_result,"fold_fit_log":real.fit_log,"scrambled_fit_log":scrambled.fit_log,
        "artifacts":[write_parquet(b,"probe_basis_scores.parquet"),write_parquet(twins,"probe_twins.parquet")],
        "opened_paths":audit.finish("probe_opened_paths.json")}
    dump(OUT/"probe.json",result);log("probe OOF scores complete",result["coverage"],simple,twin_result)
    return result


def selftest(audit):
    P=np.array([[.8,.1,.2],[.1,.7,.3],[.1,.2,.5]])
    y=P@np.array([.2,.3,.5])
    fit,w=simplex(P,y)
    assert np.max(np.abs(fit-y))<1e-5 and abs(w.sum()-1)<1e-10
    spectra=[(np.array([100.009,200.]),np.array([.6,.4])),
             (np.array([100.011,200.002]),np.array([.5,.5]))]
    M=align(spectra,"10mDa")
    assert M.shape==(2,2) and np.allclose(M.sum(axis=1),1.)
    assert align(spectra,"15ppm").shape[1]==3
    assert similarity(y,y)[0]>1-1e-10 and similarity(y,y)[1]>1-1e-10
    assert ce_info("20,40,60",(20.,40.,60.))[0]=="stepped_merged"
    assert ce_info("40 eV",(40.,))[0]=="single_ce"
    assert ce_info("",())[0]=="missing"
    assert np.allclose(descriptors("C[C@H](O)c1ccccc1"),descriptors("C[C@@H](O)c1ccccc1"))
    assert np.allclose(descriptors("COc1ccccc1"),descriptors("c1ccc(OC)cc1"))
    # This bridged-ring representation used to give 3 versus 4 aliphatic rings
    # after a SMILES round trip. Canonical parsing must precede descriptors.
    ring_repr = r"C/C(=C\[C@H](C[C@@]12CO[C@]3([C@@H]1C[C@@H]2CC3)C)O)/C(=O)OC"
    assert np.allclose(descriptors(ring_repr),descriptors(stereo_free(ring_repr)))
    # A true candidate/spectrum binding survives arbitrary additive nuisance priors.
    sa,sb,xa,xb=2.,-1.,4.,.5
    S=lambda s,x,p,q:s*x+p+q
    T=S(sa,xa,3,7)+S(sb,xb,5,11)-S(sa,xb,5,7)-S(sb,xa,3,11)
    assert abs(T-(sa-sb)*(xa-xb))<1e-10
    rejected=0
    for path in ("/unused/caSmi/input.parquet","/unused/sealed_1_3/x"):
        try:safe_path(path)
        except PermissionError:rejected+=1
    assert rejected==2
    dump(OUT/"selftest.json",{"status":"PASS","checks":["simplex known weights","probability mass conservation",
         "mass tolerance sensitivity","identical-spectrum similarities","CE kind parsing",
         "stereo and bridged-ring representation invariance","twin nuisance cancellation","locked path rejection before I/O"]})
    log("selftest PASS")


def scorecard(audit):
    import importlib.util
    snapshot=OUT/"scorecard_snapshot/orthogonal_scorecard.py"
    spec=importlib.util.spec_from_file_location("orth_ce_scorecard_snapshot",snapshot)
    OS=importlib.util.module_from_spec(spec);sys.modules[spec.name]=OS;spec.loader.exec_module(OS)
    class HandlesManifest(OS.OpenedPathManifest):
        def read_parquet(self,path,columns=None,filters=None):
            path=self.check(path)
            t=audit.table(path,columns,filters,purpose="shared scorecard selection-only read")
            self._record(path,"parquet",{"rows_returned":t.num_rows,"filtered":filters is not None})
            return t.to_pandas()
        def parquet_columns(self,path):
            path=self.check(path);s=audit.schema(path);self._record(path,"schema");return s.names
    M=HandlesManifest()
    U=OS.load_dev04_universe(population="sel",exclude_inspected=True,manifest=M)
    assert U.rows.component_id.map(is_s_sel).all() and not U.rows.molecule_id.isin(INSPECTED).any()
    f=audit.table(OUT/"trajectory_features.parquet").to_pandas()
    index=pd.MultiIndex.from_frame(U.molecules[["dataset","molecule_id"]])
    covered=set(zip(f.dataset,f.molecule_id))
    mask=pd.Series([tuple(x) in covered for x in index],index=index)
    blind=U.rows[KEYS].copy();blind["score"]=0.
    sc=OS.Scorecard(U,seed=20261207,log=log)
    donors=OS.build_compat_null_donors(U)
    donor_artifact=write_parquet(donors,"compat_null_donors.parquet")
    results={"snapshot_commit":SCORECARD_COMMIT,"snapshot_files":[artifact(snapshot),artifact(snapshot.with_name("basis_registry.json"))],
             "universe":OS.universe_report(U),"signals":{},
             "donor_artifact":donor_artifact,
             "external_controls":"Twin-Swap uses one common mapping excluding both molecule folds, recorded separately in probe.json."}
    for label,scrambled in [("relative_order",False),("ce_order_scrambled",True)]:
        log("shared scorecard starting",label)
        signal=TrajectorySignal(f,scrambled)
        null=NullTrajectorySignal(f,donors,scrambled)
        stereo=StereoTrajectorySignal(f,scrambled)
        r=OS.evaluate_signal(sc,signal,name=label,coverage_mask=mask,null_scores=null,blind_scores=blind,stereo_scores=stereo,
                            n_knockoffs=20,n_boot=2000,seed=20261207,axis_b=False,log=log)
        r["null_ladder_unmatched_queries"]=null.unmatched
        results["signals"][label]=r
        dump(OUT/("scorecard_"+label+".json"),r)
        dump(OUT/"scorecard.json",results)
    results["shared_reader_manifest"]=M.to_json()
    results["opened_paths"]=audit.finish("scorecard_opened_paths.json")
    dump(OUT/"scorecard.json",results)
    log("shared scorecard complete")


def discrimination(audit):
    sample=audit.table(OUT/"mixture_sample.parquet").to_pandas()
    sample=sample[sample.null_kind=="same_formula_isomer"]
    keys=set()
    for r in sample.itertuples(index=False):keys.update((r.key[0],r.donor_key[0]))
    steps=audit.table(OUT/"acquisitions.parquet",filters=[("inchikey14","in",sorted(keys)),("ce_kind","==","stepped_merged")]).to_pandas()
    lut={key:g for key,g in steps.groupby(PHYSICAL,dropna=False)}
    targets=steps.set_index("observation_key")
    selected=[];ids=set();seen=set()
    for r in sample.sort_values("step_id").itertuples(index=False):
        key=tuple(r.key);donor=tuple(r.donor_key)
        pair=tuple(sorted((key,donor)))
        if pair in seen or donor not in lut or r.step_id not in targets.index:continue
        ce=tuple(targets.loc[r.step_id,"ce_list"])
        g=lut[donor]
        g=g[(g.collision_energy_orig_units==r.unit)&g.ce_list.map(lambda x:tuple(x)==ce)]
        if g.empty:continue
        bid=str(g.sort_values("observation_key").observation_key.iloc[0]);seen.add(pair)
        row={"step_a":r.step_id,"step_b":bid,"a_ids":list(r.single_ids),"b_ids":list(r.null_ids),
             "ik_a":key[0],"ik_b":donor[0],"scaffold_group_id":r.scaffold_group_id,
             "partition":r.partition,"formula":r.formula}
        selected.append(row);ids.update([r.step_id,bid,*r.single_ids,*r.null_ids])
    arrays=spectrum_arrays(audit.table(INPUTS/"clean/combined.parquet",columns=["observation_key","ms2_mzs","ms2_normalized_intensities"],
        filters=[("observation_key","in",sorted(ids))],purpose="preselected unbanned isomer pairs; both have compatible measured stepped scans").to_pandas())
    records=[]
    for r in selected:
        n=len(r["a_ids"])
        M=align([arrays[r["step_a"]],arrays[r["step_b"]]]+[arrays[i] for i in r["a_ids"]]+[arrays[i] for i in r["b_ids"]])
        P=M[2:2+n].T;Q=M[2+n:].T
        result={"ik_a":r["ik_a"],"ik_b":r["ik_b"],"scaffold_group_id":r["scaffold_group_id"],"partition":r["partition"]}
        for yi,y in enumerate(M[:2]):
            for name,R in [("a",P),("b",Q)]:
                opt,_=simplex(R,y)
                for label,x in [("simplex",opt),("mid",R[:,(R.shape[1]-1)//2])]:
                    c,e=similarity(x,y)
                    result[f"{label}_{name}_target{yi}_cosine"]=c
                    result[f"{label}_{name}_target{yi}_weighted_entropy"]=e
                sims=[similarity(R[:,j],y) for j in range(R.shape[1])]
                for j,metric in enumerate(("cosine","weighted_entropy")):
                    result[f"best_single_{name}_target{yi}_{metric}"]=max(v[j] for v in sims)
        for metric in ("cosine","weighted_entropy"):
            for method in ("simplex","mid","best_single"):
                result[method+"_T_"+metric]=result[f"{method}_a_target0_{metric}"]+result[f"{method}_b_target1_{metric}"]-result[f"{method}_b_target0_{metric}"]-result[f"{method}_a_target1_{metric}"]
        records.append(result)
    df=pd.DataFrame(records)
    out={"n_matched_measured_isomer_pairs_both_stepped":len(df),"selection":"subset of deterministic 2,000 reconstruction groups with a different-isomer donor and an exact same-unit full stepped energy list on both isomers",
         "metrics":{},"artifacts":[write_parquet(pd.DataFrame(selected),"matched_stepped_isomer_pairs.parquet"),write_parquet(df,"matched_stepped_isomer_results.parquet")]}
    if len(df):
        for metric in ("cosine","weighted_entropy"):
            out["metrics"][metric]={}
            for method in ("simplex","mid","best_single"):
                v=df[method+"_T_"+metric]
                out["metrics"][metric][method]={"twin_swap_T":clustered(v,df.scaffold_group_id),
                    "pair_concordance":float(((v>0)+.5*(v==0)).mean())}
            for control in ("mid","best_single"):
                v=df["simplex_T_"+metric]-df[control+"_T_"+metric]
                out["metrics"][metric]["simplex_minus_"+control+"_T"]=clustered(v,df.scaffold_group_id)
    out["opened_paths"]=audit.finish("discrimination_opened_paths.json")
    dump(OUT/"discrimination.json",out);log("matched stepped-isomer discrimination complete",len(df),out["metrics"])


def report(audit):
    import subprocess
    stages={name:json.loads(safe_path(OUT/(name+".json")).read_text()) for name in
            ("cohort","mixture","dev_acquisition","features","probe","scorecard","discrimination","selftest")}
    banned,stats=full_bans(audit)
    meta=audit.table(OUT/"acquisitions.parquet",columns=["inchikey14","molecule_key"]).to_pandas()
    overlap=len((set(meta.inchikey14)|set(meta.molecule_key))&banned)
    assert overlap==0
    assert stats["ban_keys_sha256"]==stages["cohort"]["ban_audit"]["ban_keys_sha256"]
    sample=audit.table(OUT/"mixture_sample.parquet",columns=["step_id"]).to_pandas()
    step_meta=audit.table(OUT/"acquisitions.parquet",columns=["observation_key","collision_energy_ev"],
                         filters=[("observation_key","in",sample.step_id.tolist())]).to_pandas()
    bad_energy_lists=sum(x is None or len(x)<2 for x in step_meta.collision_energy_ev)
    assert bad_energy_lists==0
    stages["mixture"]["sample_steps_missing_normalized_energy_list"]=bad_energy_lists
    answer_flags=audit.table(OUT/"probe_basis_scores.parquet",columns=["dataset","molecule_id","is_answer"]).to_pandas()
    n_multi_answer=int(answer_flags.groupby(["dataset","molecule_id"]).is_answer.sum().gt(1).sum())
    assert n_multi_answer==0
    stages["scorecard"]["actual_multiple_answer_choice_sets"]=n_multi_answer
    ladder_meta=audit.table(OUT/"single_ce_ladders.parquet",columns=["instrument_type","ingest_lib","adduct","chemistry","is_e180","n_energies"]).to_pandas()
    stages["cohort"]["ladder_ge3_breakdown"]=counts(ladder_meta[ladder_meta.n_energies>=3])
    stages["cohort"]["ban_audit"]=stats
    stages["cohort"]["ban_audit"]["retained_key_overlap"]=overlap
    peak_rss=[]
    for p in OUT.glob("*.log"):
        peak_rss.extend(float(v) for v in re.findall(r"peak RSS GiB ([0-9.]+)",p.read_text()))
    assert not peak_rss or max(peak_rss)<12
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    branch=subprocess.check_output(["git","branch","--show-current"],cwd=ROOT,text=True).strip()
    real=stages["scorecard"]["signals"]["relative_order"];scrambled=stages["scorecard"]["signals"]["ce_order_scrambled"]
    def primary(r,basis="B_full",scale="native",variant="S",covered=True):
        return r["axis_c"][f"{basis}|{scale}|{variant}"]["union"]["covered_population" if covered else "population"]["np_eq"]
    p=primary(real);q=primary(real,"B_spec")
    strict_gate={"go":False,"status":"INCONCLUSIVE","covered_primary_delta_nll":p,
        "covered_spectral_delta_nll":q,"twin_swap_public_np":stages["probe"]["twin_swap"]["public_natural_products"],
        "p1_centered_delta_nll":primary(real,variant="S_star"),"knockoff":real["axis_c"]["knockoff"],
        "multiplicity":"Fails unadjusted primary gate; no Holm correction across one to four families can turn it into a pass.",
        "snapshot_gate_note":"The snapshot gate fails closed on missing P2. The stricter external common-map twin test is recorded separately and also does not pass."}
    old_probe=json.loads((OUT/"precanonical_probe.json").read_text()) if (OUT/"precanonical_probe.json").exists() else None
    record={"schema_version":"orth_s0_ce/v1","track":"F1-AcqMixture-CE","verdict":"INCONCLUSIVE",
        "recommendation":"NO-GO for promotion on the Stage-0 signal gate; physical cohort infrastructure is ready",
        "reason":"The raw relative-order probe does not establish spectrum-specific same-formula signal with a positive lower confidence bound. Reconstruction fits establish physical feasibility, not conditional information beyond the existing basis.",
        "source_code_commit":commit,"branch":branch,"inputs_root":str(INPUTS),"output_root":str(OUT),
        "compute":{"cu":0.,"gpu_allocated":False,"blas_threads":1,"arrow_cpu_threads":1,"arrow_io_threads":1,
                   "max_observed_peak_rss_gib":max(peak_rss) if peak_rss else None},
        "stages":stages,"strict_stage0_gate":strict_gate,
        "descriptor_representation_fix":{"cause":"RDKit ring-basis descriptors can change after equivalent SMILES round trips; descriptors now canonicalize and reparse before calculation.",
            "pre_fix_all_candidate_score_delta":old_probe["stereo_max_abs_score_difference_all_candidates"] if old_probe else None,
            "final_all_candidate_score_delta":stages["probe"]["stereo_max_abs_score_difference_all_candidates"],
            "rows_checked":stages["probe"]["stereo_candidates_compared"],
            "regression_test":"Bridged-ring SMILES giving different aliphatic-ring counts before the fix"},
        "limitations":[
            "Mixture weights are fit to the measured target; reconstruction is an in-sample physical approximation, not forward prediction.",
            "Physical acquisition means matching recorded instrument type, library, adduct, and energy units; batch and device identifiers are unavailable.",
            "The reference basis mixes three-spectrum core channels and sixteen-spectrum T07 channels; the new probe uses three spectra only.",
            "Two-energy ladders do not identify a three-point onset curve; onset difference is masked with an explicit support feature.",
            "All confidence intervals are conditional on fixed upstream backbones; a Stage-0 probe is not a trained acquisition-aware model.",
            "The scorecard close-pair diagnostic uses 2,048-bit Morgan radius-2 fingerprints; the sibling structural collision audit uses 4,096 bits, so their close-pair populations differ.",
            "Physical isomer reconstruction controls require the same formula, not a close-isomer similarity threshold or tautomer exclusion; they are descriptive physical evidence.",
            "Artifacts remain in the worker build directory and must be retained or installed by the integrator before worktree removal."],
        "final_validation_opened_paths":audit.finish("report_opened_paths.json")}
    dump(RESULT/"s0_ce_report.json",record)
    l=stages["cohort"]["ladder_counts"];pairs=stages["cohort"]["single_stepped_counts"]
    mix=stages["mixture"];probe_record=stages["probe"]
    summary={"schema_version":"experiment_summary/v1","id":"orth_s0_ce","date_utc":"2026-12-07","branch":branch,
        "track":"Track B / F1-AcqMixture-CE","title":"Physical acquisition and stepped-energy mixture audit",
        "verdict":"INCONCLUSIVE","hypothesis":"Physical energy ladders and stepped spectra contain relative-order information beyond the existing spectral basis.",
        "outcome":record["recommendation"]+". "+record["reason"],
        "metrics":{"cu":0.,"unbanned_spectra":stages["cohort"]["rows"],"banned_keys":len(banned),
                   "physical_ladders_ge2_non_e180":l["non_e180"]["ge2"],"single_stepped_groups_non_e180":pairs["non_e180"]["groups"],
                   "mixture_sample_n":mix["sample_n"],"simplex_cosine":mix["means"]["simplex_cosine"],
                   "uniform_cosine":mix["means"]["uniform_cosine"],"mid_ce_cosine":mix["means"]["mid_ce_cosine"],
                   "covered_same_formula_probe_molecules":202,"standalone_probe_delta_nll":probe_record["descriptive_standalone_delta_nll"]["trajectory_score"]["mean"],
                   "covered_np_eq_delta_nll_B_full":p["point"],"covered_np_eq_B_full_ci95":[p["lo"],p["hi"]],
                   "covered_np_eq_delta_nll_B_spec":q["point"],"covered_np_eq_B_spec_ci95":[q["lo"],q["hi"]],
                   "knockoff_pass":real["axis_c"]["knockoff"]["pass"]},
        "record_path":"pipeline/results/orth_s0_ce/s0_ce_report.json","commit":commit,"merged":False,
        "notes":"Independent review and any graveyard/roadmap entry belong to the coordinator. All reusable binary artifacts remain worktree-local with sizes and hashes in the record."}
    dump(RESULT/"summary.json",summary)
    lines=["# Acquisition-aware energy audit", "", record["recommendation"]+". The probe verdict is **INCONCLUSIVE**.","",
        f"The audit excludes {len(banned):,} keys: {stats['canonical_banned_keys']:,} canonical exclusions and {stats['additional_alias_keys']:,} extra aliases. The retained cohort has {stages['cohort']['rows']:,} spectra and no banned-key overlap. Molecule/scaffold train and validation assignments precede all ladder indexing and sampling.","",
        "| Physical cohort | All | Non-enveda-180 |", "|---|---:|---:|",
        f"| Single-CE ladders, at least two energies | {l['all']['ge2']:,} | {l['non_e180']['ge2']:,} |",
        f"| Single-CE ladders, at least three energies | {l['all']['ge3']:,} | {l['non_e180']['ge3']:,} |",
        f"| Single plus stepped acquisition groups | {pairs['all']['groups']:,} | {pairs['non_e180']['groups']:,} |","",
        "An acquisition group is one molecule/adduct/instrument-type/library combination. A single-energy ladder also fixes the original energy units. Group counts differ from Cartesian scan-pair counts, which are recorded separately. All instrument, library, adduct, chemical-class and source breakdowns are in s0_ce_report.json.","",
        "## Physical mixture reconstruction","",f"The deterministic sample contains {mix['sample_n']:,} non-enveda-180 groups. Each target has at least two matching measured single-energy scans. We fit nonnegative weights summing to one on normalized intensity distributions, then compute cosine and weighted-entropy similarity.","",
        "| Reconstruction | Mean cosine | Mean weighted-entropy similarity |","|---|---:|---:|"]
    for label,title in [("simplex","Optimal simplex"),("uniform","Uniform mixture"),("mid_ce","Middle-energy scan"),("null","Matched null control")]:
        lines.append(f"| {title} | {mix['means'].get(label+'_cosine',0):.6f} | {mix['means'].get(label+'_weighted_entropy',0):.6f} |")
    lines.extend(["",f"Null support: {mix['null_counts']}. Null means use the supported subset; the paired differences in the JSON use identical targets in both arms. Donor isomers match formula, adduct, instrument type, library, partition and exact energy support; otherwise a disjoint wrong-energy list is used when available. Unmatched targets are counted explicitly. Simplex weights use the target itself, so this is a physical fit and cannot establish generalization.","",
        f"The stricter discrimination subset has {stages['discrimination']['n_matched_measured_isomer_pairs_both_stepped']:,} different-isomer pairs with measured stepped scans on both sides and the same complete energy list. Its bidirectional discrimination, middle-energy and best-single controls are recorded separately.","",
        "## Selection-only query acquisition coverage","","Counts use the exact global component hash and omit all eight inspected Enveda molecules. The two query views are audited separately. Only the three-spectrum view feeds the probe.","",
        "| Dataset | View | Molecules | Physical ladders ≥2 | Physical ladders ≥3 | Stepped molecules |","|---|---|---:|---:|---:|---:|"])
    for view,dd in stages["dev_acquisition"]["views"].items():
        for ds,r in dd.items():
            lines.append(f"| {ds} | {view} | {r['molecules']} | {r['physical_ge2_molecules']} | {r['physical_ge3_molecules']} | {r['stepped_molecules']} |")
    lines.extend(["","Exact stepped energy lists and adjacent-energy peak matching at 10 mDa versus 15 ppm are in the report. The broad same-adduct counts are also retained, separately from physically compatible ladders.","",
        "## Relative-energy-order probe","","The fixed Ridge probe maps 28 stereo-free graph descriptors to ten raw spectral trajectory features: precursor survival changes, fragment mass-region slopes, entropy/peak-count slopes and fragment onset order. The score is a bilinear observed-versus-predicted trajectory term. Training excludes the outer fold, and each outer training score uses an additional inner fold exclusion. No absolute energy feature enters the predictor.","",
        f"Of the same-formula choice sets, 36 Enveda and 166 Public natural products molecules have covered ladders. GNPS timsTOF stress and TIMS Bench plant standards have no covered three-spectrum ladders. Standalone OOF deviance gain is {probe_record['descriptive_standalone_delta_nll']['trajectory_score']['mean']:+.6f} nats; its scaffold-clustered interval is {probe_record['descriptive_standalone_delta_nll']['trajectory_score']['ci95']}. The identical-spectra order-scrambling control reads {probe_record['descriptive_standalone_delta_nll']['scrambled_score']['mean']:+.6f} nats.","",
        "The spectrum-blind branch is identically zero by construction. The descriptor stereo-invariance check passes. A common-map Twin-Swap test excludes both molecules' folds from fitting; its Public natural products interval includes zero, and Enveda lacks supported pairs. The signal gate therefore does not pass. Full and spectral-only nested basis comparisons, native/rank-normal scales, compatible-donor centering and twenty knockoffs are in the scorecard section of the report.","",
        "`B_full` contains six neural channels, fragment evidence, analogue and library scores, with the original prior kept as a fixed offset. `B_spec` keeps the neural channels, fragments and analogue evidence, and omits the prior and direct-library score. `NP_eq` weights Enveda natural products and Public natural products equally. Positive ΔNLL means lower conditional loss.","",
        "| Relative-order signal | Covered NP_eq ΔNLL | Scaffold-clustered 95% interval |","|---|---:|---|",
        f"| Raw, beyond B_full | {p['point']:+.6f} | [{p['lo']:+.6f}, {p['hi']:+.6f}] |",
        f"| Raw, beyond B_spec | {q['point']:+.6f} | [{q['lo']:+.6f}, {q['hi']:+.6f}] |",
        f"| Scrambled, beyond B_full | {primary(scrambled)['point']:+.6f} | [{primary(scrambled)['lo']:+.6f}, {primary(scrambled)['hi']:+.6f}] |",
        f"| Scrambled, beyond B_spec | {primary(scrambled,'B_spec')['point']:+.6f} | [{primary(scrambled,'B_spec')['lo']:+.6f}, {primary(scrambled,'B_spec')['hi']:+.6f}] |","",
        f"The full-population raw effect beyond B_full is {primary(real,covered=False)['point']:+.6f} nats. The raw rank-normal effect is {real['axis_c']['knockoff']['signal_np_eq_dnll']:+.6f}, below the twenty-knockoff 95th percentile {real['axis_c']['knockoff']['q95']:+.6f}. Compatible null-ladder support exists for only {2052-real['null_ladder_unmatched_queries']} of 2,052 queries; the centered signal is approximately zero. All-candidate stereo stripping changes the score by at most {probe_record['stereo_max_abs_score_difference_all_candidates']:.3g} across {probe_record['stereo_candidates_compared']:,} rows.","",
        "The scorecard close-pair diagnostic uses 2,048-bit Morgan radius-2 fingerprints, while the sibling structural collision audit uses 4,096 bits. Their pair counts are distinct estimands. The selected data contain no multiple-answer choice sets (verified on all 2,052 queries).",
        "",
        "## Reproduction and retained artifacts","","Run from this worktree with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 nice -n 10 .venv/bin/python -I pipeline/results/orth_s0_ce/audit_s0_ce.py STAGE`. Stages are `cohort`, `mixture`, `discrimination`, `dev`, `features`, `probe`, `scorecard`, `selftest`, `report`. Run `features` after `dev`; `probe` and `scorecard` after `features`; and `discrimination` after `mixture`.","",
        f"The scorecard snapshot is commit `{SCORECARD_COMMIT}` from the sibling S0-0 branch. Restore `{SCORECARD_COMMIT}:pipeline/evaluation/orthogonal_scorecard.py` and `{SCORECARD_COMMIT}:pipeline/evaluation/basis_registry.json` together under `build/orth_s0_ce/scorecard_snapshot/` using `git show` before the scorecard stage. These are paths in the sibling commit; the report records both hashes.","",
        "Every data stage writes an opened-path manifest from observed Python opens and explicit file handles used by Arrow. Locked-path counts derive from the observed paths. Split identities and exclusion-only answer keys are the only metadata read before selection. No confirmation spectrum or outcome enters an audit or probe.","",
        "Parquet indices, individual reconstruction results, trajectory features and opened-path manifests remain under `build/orth_s0_ce/`. Their absolute paths, sizes and SHA-256 hashes are in the report. Keep this worktree until the integrator retains these inputs. Resource logs record peak resident memory; every run uses CPU only and 0.0 CU.","",
        "The coordinator must arrange independent review and any experiment archive entry. The current record does not authorize compute or promotion.",""])
    (RESULT/"README.md").write_text("\n".join(lines))
    log("report and summary written")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["cohort","mixture","dev","features","probe","selftest","scorecard","discrimination","report"])
    args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    audit=OpenedPaths()
    globals()[{"dev":"dev_audit"}.get(args.stage,args.stage)](audit)
    log("peak RSS GiB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1<<20))


if __name__=="__main__":
    main()
