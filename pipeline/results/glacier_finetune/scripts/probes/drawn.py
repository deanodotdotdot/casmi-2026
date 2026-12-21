"""Read-only: how many of the diagnostic's sampled spectra (and their molecules) run A had drawn by step 1,000."""
import sys, argparse
sys.path.insert(0, '/home/dean/mass-spec-exp-glacier-finetune'); sys.path.insert(0, '/home/dean/mass-spec-exp-glacier-finetune/pipeline/results/glacier_finetune/scripts')
import numpy as np, pandas as pd, json
import train as T
cfg = json.load(open(T.RUNS / 'a_intensity' / 'config.json'))
args = argparse.Namespace(**cfg)
t = pd.read_parquet(T.TABLE / 'spectra.parquet'); t['row'] = np.arange(len(t))
sub = t[t.adduct.astype(str).isin(args.adducts) & (t.heavy_atoms <= args.max_heavy_atoms)].reset_index(drop=True)
plan = sub.row.to_numpy()[T.plan_rows(args, sub)][:1000]
drawn_rows = set(plan.ravel().tolist()); drawn_keys = set(t.molecule_key.to_numpy()[plan.ravel()])
d = t[(t.adduct.astype(str) == '[M+H]+') & (t.heavy_atoms <= 60)]
rng = np.random.default_rng(5); lib = d.ingest_lib.astype(str)
groups = {'timsTOF library': d[lib == 'enveda-180'], 'C,H,O only, other libraries': d[d.cho_only & (lib != 'enveda-180')], 'other elements, other libraries': d[~d.cho_only & (lib != 'enveda-180')]}
for name, g in groups.items():
    g = g.drop_duplicates('molecule_key'); g = g.iloc[rng.permutation(len(g))[:150]]
    print(name, '| spectra drawn in training by step 1,000:', int(g.row.isin(drawn_rows).sum()), 'of', len(g), '| molecule drawn (any spectrum):', int(g.molecule_key.isin(drawn_keys).sum()), '| instruments:', g.instrument.astype(str).value_counts().to_dict())
