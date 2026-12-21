"""Probe only: how much of a measured [M+H]+ spectrum lies at masses GLACIER's fragment stage proposes at all, against
how much its predicted intensities reach. Never-seen answers of the development folds. Writes nothing."""
import json, sys
sys.path.insert(0, '/home/dean/mass-spec')
import numpy as np, pandas as pd, torch
from pipeline import glacier as G

torch.set_num_threads(8)
net = G.load('/home/dean/mass-spec/build/glacier/glacier_msg.ckpt', threads=8)
CAP = '/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture/'
cls = pd.read_parquet('/home/dean/mass-spec-study-isomer-chemistry/build/isomer_chemistry/answers_classed.parquet')
cls = cls[~cls.trained_on.astype(bool) & cls.dev.astype(bool) & cls.source_dataset.isin(['enveda_natural_products', 'public_natural_products', 'timsbench_plant_standards'])]
rows = []
rng = np.random.default_rng(3)
for ds, g in cls.groupby('source_dataset'):
    c = pd.read_parquet(CAP + ds + '/candidates.parquet', columns=['molecule_id', 'is_answer', 'smiles', 'rank'])
    c = c[c.is_answer].sort_values('rank').drop_duplicates('molecule_id')
    cap = json.load(open(CAP + ds + '/capture.json'))
    s = pd.read_parquet(cap['inputs']['spectra'], columns=['molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev'])
    s = s[(s.adduct == '[M+H]+') & s.molecule_id.isin(set(g.molecule_id))].merge(c[['molecule_id', 'smiles']], on='molecule_id').merge(g[['molecule_id', 'elements', 'klass']], on='molecule_id')
    s['source_dataset'] = ds
    rows.append(s)
s = pd.concat(rows, ignore_index=True)
s['ev'] = [float(np.nanmean(np.atleast_1d(np.asarray(x, float)))) if x is not None and np.size(x) and np.isfinite(np.nanmean(np.atleast_1d(np.asarray(x, float)))) else 35.0 for x in s.collision_energy_ev]
s = s[s.precursor_mz < 900].groupby('molecule_id').head(2)
keep = pd.concat([g.iloc[rng.permutation(len(g))[:500]] for _, g in s.groupby(s.elements.astype(str))])
print('spectra:', len(keep), '| molecules:', keep.molecule_id.nunique(), '|', keep.elements.astype(str).value_counts().to_dict(), flush=True)
out = []
for i in range(0, len(keep), 16):
    b = keep.iloc[i:i + 16]
    try:
        pred = net.predict_mol(b.smiles.tolist(), b.ev.tolist(), ['[M+H]+'] * len(b), 'cpu', instrument=['QTOF'] * len(b))
    except Exception as e:
        continue
    for spec, r in zip(pred['spec'], b.itertuples()):
        pm, pi = spec[:, 0].numpy(), spec[:, 1].numpy()
        mz, it = np.asarray(r.ms2_mzs, float), np.asarray(r.ms2_normalized_intensities, float)
        k = mz < r.precursor_mz - 1.5
        mz, it = mz[k], it[k]
        if len(mz) < 3 or it.sum() <= 0:
            continue
        cand = np.sort(pm[pm > 0])
        strong = np.sort(pm[(pm > 0) & (pi >= 0.01 * pi.max())]) if pi.max() > 0 else np.array([])
        def near(a):
            if not len(a):
                return np.zeros(len(mz), bool)
            j = np.clip(np.searchsorted(a, mz), 1, len(a) - 1)
            d = np.minimum(np.abs(a[j] - mz), np.abs(a[j - 1] - mz))
            return d <= np.maximum(0.01, 15e-6 * mz)
        w = np.sort(np.concatenate([cand, cand - 18.010565, cand - 36.02113])); d = np.sort(np.concatenate([cand, cand - 17.4321, cand - 35.3177]))
        out.append({'elements': str(r.elements), 'klass': r.klass, 'source_dataset': r.source_dataset, 'water': it[near(w)].sum() / it.sum(), 'decoy': it[near(d)].sum() / it.sum(), 'any': it[near(cand)].sum() / it.sum(), 'strong': it[near(strong)].sum() / it.sum(), 'n_cand': len(np.unique(np.round(cand, 3)))})
t = pd.DataFrame(out)
pd.set_option('display.width', 200)
print(t.groupby('elements').agg(spectra=('any', 'size'), proposed_at_all=('any', 'median'), with_water_losses=('water', 'median'), with_decoy_shifts=('decoy', 'median'), predicted_at_1pct=('strong', 'median')).round(2).to_string())
print(t.groupby('klass').agg(spectra=('any', 'size'), proposed_at_all=('any', 'median'), with_water_losses=('water', 'median'), with_decoy_shifts=('decoy', 'median'), predicted_at_1pct=('strong', 'median')).round(2).to_string())
