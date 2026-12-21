"""Joint neutral-mass adduct-hypothesis audit, independent of formula labels.

Every view considers all competition adducts of its measured polarity. A new
formula must fit at least two views and strictly improve on the provided-label
mass consistency. This is a fixed physical proposal rule, with no fitted knob.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from pipeline.results.w16_big3_formula_audit import audit as A
import numpy as np


def main():
    meta,spectra=A.load_metadata()
    A.init_worker()
    keys,counts,masses,entries,valid,order=A._INDEX
    sm=masses[order]
    rows=[]
    label_rows=[]
    for ni,r in enumerate(meta.to_dict("records")):
        q=(r["dataset"],r["molecule_id"])
        specs=spectra[q]
        d=np.load(A.ART/q[0]/(q[1]+".npz"),allow_pickle=False)
        first=np.flatnonzero(np.isfinite(d["llr"]))
        top_formula=A.key_formula(int(d["fk"][first[0]])) if len(first) else ""
        for si,s in enumerate(specs):
            a=A.norm_adduct(s["adduct"])
            # polarity=None disables tokenizer's proton/deproton fallback;
            # this counts actual mass matches rather than fallback agreement.
            pred=A.TK.infer_adduct_from_precursor(s["precursor_mz"],top_formula)
            tr=[A.TK.infer_adduct_from_precursor(s["precursor_mz"],A.key_formula(f)) for f in r["truth_formula_keys"]]
            label_rows.append(dict(dataset=q[0],molecule_id=q[1],view=si,provided_adduct=a,
                supported=a in A.TK.ADDUCT_LIST,top1_formula_mass_inferred=pred,
                top1_agrees=pred==a and a is not None,truth_agrees=a in tr and a is not None))
        labels={A.norm_adduct(s["adduct"]) for s in specs}-{None}
        multiple=len(labels)>1
        unknown=any(A.norm_adduct(s["adduct"]) not in A.TK.ADDUCT_LIST for s in specs)
        if not multiple and not unknown:
            continue
        parts=[]
        wins=[]
        for si,s in enumerate(specs):
            provided=A.norm_adduct(s["adduct"])
            pol=str(s.get("ionization_mode", "")).lower()
            if provided:
                positive=provided.endswith("+")
            elif pol in ("positive","pos","+"):
                positive=True
            elif pol in ("negative","neg","-"):
                positive=False
            else:
                continue
            raw=float(s["precursor_mz"])
            mz=raw/(1+1.45e-6) if "timstof" in str(s.get("instrument_type","")).lower() else raw
            for a in A.TK.ADDUCT_LIST:
                if a.endswith("+")!=positive:
                    continue
                if not A.FS.in_range(mz,a,15.,decimals=A.FS.decimals_of(raw)):
                    continue
                mass=A.FS.neutral_mass(mz,a)
                half=A.FS.half_width(mz,a,15.,decimals=A.FS.decimals_of(raw))
                lo,hi=mass-half,mass+half
                ii=order[np.searchsorted(sm,lo):np.searchsorted(sm,hi)]
                parts.append(ii[valid[ii]])
                wins.append((si,a,mass,half))
        ii=np.unique(np.concatenate(parts)) if parts else np.array([],int)
        matched=np.zeros((len(ii),len(specs)),bool)
        given=np.zeros_like(matched)
        for si,a,m,h in wins:
            mask=abs(masses[ii]-m)<=h
            matched[:,si]|=mask
            if a==A.norm_adduct(specs[si]["adduct"]):
                given[:,si]|=mask
        support=matched.sum(axis=1)
        provided_support=given.sum(axis=1)
        new=ii[(support>=2)&(support>provided_support)]
        truth=set(r["truth_formula_keys"])
        rows.append(dict(dataset=q[0],molecule_id=q[1],multi_adduct=multiple,unknown_adduct=unknown,
                         n_views=len(specs),n_proposed=int(len(new)),
                         truth_proposed=bool(np.isin(list(truth),keys[new]).any()),
                         proposals=[dict(formula_key=int(keys[j]),support_views=int(support[np.searchsorted(ii,j)]),
                                         provided_support_views=int(provided_support[np.searchsorted(ii,j)])) for j in new]))
        if ni%300==0:
            A.log(f"joint mass hypotheses {ni}/{len(meta)}")
    (A.HERE/"adduct_hypotheses.json").write_text(json.dumps(rows,indent=1)+"\n")
    (A.HERE/"adduct_labels.json").write_text(json.dumps(label_rows,indent=1)+"\n")
    (A.HERE/"adduct_hypotheses.record.json").write_text(json.dumps(dict(queries=len(rows),proposed_queries=sum(r["n_proposed"]>0 for r in rows),
        truth_proposed_queries=sum(r["truth_proposed"] for r in rows),rule="same-polarity all-adduct mass windows; >=2 supporting views; support strictly exceeds provided-label support",
        independent_ground_truth=False,reads=A.READS,
        label_audit={ds:dict(n=sum(r["dataset"]==ds for r in label_rows),
            unsupported=sum(r["dataset"]==ds and not r["supported"] for r in label_rows),
            top1_strict_agree=sum(r["dataset"]==ds and r["top1_agrees"] for r in label_rows),
            truth_strict_agree=sum(r["dataset"]==ds and r["truth_agrees"] for r in label_rows)) for ds in A.DATASETS}),indent=2)+"\n")


if __name__=="__main__":
    main()
