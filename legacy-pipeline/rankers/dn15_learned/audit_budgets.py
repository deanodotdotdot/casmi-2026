"""Disclose provisional raw-budget accounting and verify actual numerical caps."""
from __future__ import annotations
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import pandas as pd
from rankers.dn15_learned.run import RESULTS,ARMS
from rankers.dn15_learned.train import dump
from predict.paths import file_hash


def main():
    out={'source_sha256':file_hash(Path(__file__)),'scope':'All actual generated jobs; no proposals, settings or old evidence changed.',
         'note':'The raw stop uses accumulated plus provisional per-parent counts before merging duplicate SMILES. Early stops below4800 distinct SMILES are reported, not treated as full distinct-budget saturation. Raw-threshold counts exclude simultaneous attempt-limit stops.',
         'arms':{}}
    for arm in ARMS:
        d=pd.read_csv(RESULTS/f'{arm}_per_molecule.csv')
        assert len(d)==4901
        assert d.raw_smiles.le(4800).all() and d.attempts.le(20000).all()
        assert d.added.le(1200).all() and d.n_candidates.le(1500).all()
        groups={}
        for condition in ('class1','exact','r0.7'):
            for group in ('all','would-be A','would-be B','would-be 3'):
                t=d[d.condition.eq(condition)]
                if group!='all':t=t[t.group.eq(group)]
                if not len(t):continue
                raw_stop=t.search_saturated.eq(1)&t.attempt_saturated.eq(0)
                early=raw_stop&t.raw_smiles.lt(4800)
                groups[condition+' / '+group]={'n':len(t),'raw_threshold_stop':int(raw_stop.sum()),
                    'raw_threshold_below_4800_distinct':int(early.sum()),
                    'early_raw_stop_and_new_key_cap_underfilled':int((early&t.added.lt(1200)).sum()),
                    'raw_smiles_min_on_early_stop':int(t.loc[early,'raw_smiles'].min()) if early.any() else None,
                    'raw_smiles_max':int(t.raw_smiles.max()),'new_key_max':int(t.added.max()),
                    'attempt_limit_stops':int(t.attempt_saturated.sum()),'new_key_cap_saturated':int(t.cap_saturated.sum())}
        out['arms'][arm]=groups
    dump(RESULTS/'budget_accounting.json',out)
    print(json.dumps(out,indent=2))


if __name__=='__main__':main()
