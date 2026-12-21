"""Exact shared-neutral-subformula TIC across distinct adduct views.

Uses tokenizer Top-4 M2 assignments, removes each possible channel carrier,
and requires an identical neutral fragment formula in another adduct family.
No formula truth or structural similarity is used to construct this feature.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from pipeline.results.w16_big3_formula_audit import audit as A
import numpy as np


def carriers(adduct):
    z=np.zeros(10,np.int64)
    def c(**kw):
        v=z.copy()
        for el,n in kw.items():v[A.rules.ELEMENTS.index(el)]=n
        return v
    pos=(c(H=1),A.TK.PROTON);neg=(c(H=-1),-A.TK.PROTON)
    if adduct=="[M+Na]+":return [(z,A.TK.NA_ION),pos]
    if adduct=="[M+K]+":return [(z,A.TK.K_ION),pos]
    if adduct=="[M+NH4]+":return [(c(N=1,H=4),A.TK.NH4_ION),pos]
    if adduct=="[M+CH2O2-H]-":return [(c(C=1,H=1,O=2),A.TK.HCOO_ION),neg]
    if adduct=="[M+Cl]-":return [(c(Cl=1),A.TK.CL_ION),neg]
    return [pos if adduct.endswith("+") else neg]


def shared_tic(fk,specs):
    views=[];by={}
    reorder=[A.TK.SUBFORMULA_ELEMENT_ORDER.index(el) for el in A.rules.ELEMENTS]
    for r in specs:
        a=A.norm_adduct(r["adduct"])
        if a not in A.TK.ADDUCT_LIST:continue
        mz=np.asarray(r["ms2_mzs"],float);it=np.asarray(r["ms2_normalized_intensities"],float)
        keep=mz<=r["precursor_mz"]-1.5
        tok=A.TK.tokenize_spectrum(mz[keep],it[keep],r["precursor_mz"],A.key_formula(fk),a)
        valid=tok["cand_valid"].reshape(-1)
        cc=tok["cand_counts"].reshape(-1,10)[:,reorder].astype(np.int64)
        peaks=np.repeat(np.arange(len(tok["peak_rel_inten"])),4)
        all_keys=[];all_peaks=[]
        for carrier,shift in carriers(a):
            neutral=cc-carrier
            ok=valid&(neutral>=0).all(axis=1)&(neutral<=A.rules.KEY_MAX).all(axis=1)
            pi=peaks[ok]
            pm=tok["peak_mz"][pi].astype(float)
            exact=A.rules.mass_of(neutral[ok])+shift
            mass_ok=abs(exact-pm)<=np.maximum(15.e-6*pm,.002)
            keys=A.rules.pack_keys(neutral[ok][mass_ok])
            all_keys.append(keys);all_peaks.append(pi[mass_ok])
        keys=np.concatenate(all_keys);pi=np.concatenate(all_peaks)
        views.append((a,keys,pi,tok["peak_rel_inten"]))
        by.setdefault(a,[]).append(keys)
    by={a:np.unique(np.concatenate(parts)) for a,parts in by.items()}
    labels=list(by)
    shared=[]
    for i,a in enumerate(labels):
        for b in labels[i+1:]:shared.append(np.intersect1d(by[a],by[b],assume_unique=True))
    if not shared:return 0.
    common=np.unique(np.concatenate(shared))
    values=[]
    for a,keys,pi,it in views:
        explained=np.zeros(len(it),bool)
        if len(common) and len(keys):explained[pi[A.member(common,keys)]]=True
        values.append(float(np.dot(it,explained)/it.sum()) if it.sum() else 0.)
    return float(np.mean(values)) if values else 0.


def main():
    fk=int(A.rules.pack_keys(A.rules.parse_formula("C6H12O6"))[0])
    mass=float(A.rules.mass_of(A.rules.parse_formula("C6H12O6"))[0])
    fragment=float(A.rules.mass_of(A.rules.parse_formula("CH2O"))[0])
    def view(adduct,fragment_mass):
        shift=A.TK.ADDUCT_MASS_SHIFTS[adduct]
        return dict(adduct=adduct,precursor_mz=mass+shift,ms2_mzs=[fragment_mass+shift],ms2_normalized_intensities=[1.])
    positive=view("[M+H]+",fragment)
    sodium=view("[M+Na]+",fragment)
    negative=view("[M-H]-",fragment)
    assert shared_tic(fk,[positive,sodium])==1.
    assert shared_tic(fk,[positive,negative])==1.
    assert shared_tic(fk,[positive,positive])==0.
    other=float(A.rules.mass_of(A.rules.parse_formula("C2H4O"))[0])
    assert shared_tic(fk,[positive,view("[M+Na]+",other)])==0.
    meta,spectra=A.load_metadata()
    output={};count=0
    for r in meta.to_dict("records"):
        q=(r["dataset"],r["molecule_id"])
        specs=spectra[q]
        labels={A.norm_adduct(s["adduct"]) for s in specs}-{None}
        if len(labels)<2:continue
        d=dict(np.load(A.ART/q[0]/(q[1]+".npz"),allow_pickle=False))
        value=np.zeros(len(d["fk"]),float)
        for j in np.flatnonzero(d["measured"]):
            value[j]=shared_tic(int(d["fk"][j]),specs)+float(d["features"][j,2])
        # Preserve uint64 identities bit-exactly alongside float64 features.
        output[q[0]+"__"+q[1]]=np.column_stack((d["fk"].view(np.float64),value))
        count+=1
        if count%100==0:A.log(f"shared adduct {count}/1085")
    path=A.ART/"shared_adduct_features.npz"
    temp=A.ART/"shared_adduct_features.tmp.npz"
    np.savez_compressed(temp,**output)
    temp.replace(path)
    (A.HERE/"shared_adduct.record.json").write_text(json.dumps(dict(queries=count,candidate_cap=30,
        feature="shared-neutral-M2-subformula linear TIC + MS1 label support; distinct adduct families; Top4 M2 assignments",
        no_truth_feature=True,synthetic_controls_passed=4,reads=A.READS,path=str(path),sha256=A.digest(path),bytes=path.stat().st_size),indent=2)+"\n")


if __name__=="__main__":
    main()
