"""Probe only: which neutral losses from GLACIER's proposed fragments would cover measured intensity that its positions miss.
Never-seen answers of the development folds, [M+H]+ spectra. Writes nothing."""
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
    cap = json.load(open(CAP + ds + '/capture.json'))
    s = pd.read_parquet(cap['inputs']['spectra'], columns=['molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    s = s[(s.adduct == '[M+H]+') & s.molecule_id.isin(set(g.molecule_id))].merge(g[['molecule_id', 'smiles', 'elements', 'klass']], on='molecule_id')
    s['source_dataset'] = ds
    rows.append(s)
s = pd.concat(rows, ignore_index=True)
s = s[s.precursor_mz < 900].groupby('molecule_id').head(2)
keep = pd.concat([g.iloc[rng.permutation(len(g))[:500]] for _, g in s.groupby(s.elements.astype(str))])
LOSSES = {'H2O': 18.010565, '2 H2O': 36.02113, '3 H2O': 54.031695, 'CO': 27.994915, 'CO2': 43.989829, 'CH2O': 30.010565, 'C2H2O': 42.010565,
          'CH3': 15.023475, 'CH4O': 32.026215, 'H2O+CO': 46.005479, 'C2H4': 28.0313, 'NH3': 17.026549, 'C3H6': 42.04695, 'C2H4O2': 60.021129}
out = []
for i in range(0, len(keep), 16):
    b = keep.iloc[i:i + 16]
    try:
        pred = net.predict_mol(b.smiles.tolist(), [35.0] * len(b), ['[M+H]+'] * len(b), 'cpu', instrument=['QTOF'] * len(b))
    except Exception:
        continue
    for spec, r in zip(pred['spec'], b.itertuples()):
        pm = spec[:, 0].numpy()
        mz, it = np.asarray(r.ms2_mzs, float), np.asarray(r.ms2_normalized_intensities, float)
        k = mz < r.precursor_mz - 1.5
        mz, it = mz[k], it[k]
        if len(mz) < 3 or it.sum() <= 0:
            continue
        cand = np.unique(np.round(pm[pm > 0], 4))
        def cov(a):
            a = np.sort(a)
            j = np.clip(np.searchsorted(a, mz), 1, len(a) - 1)
            d = np.minimum(np.abs(a[j] - mz), np.abs(a[j - 1] - mz))
            return it[d <= np.maximum(0.01, 15e-6 * mz)].sum() / it.sum()
        row = {'elements': str(r.elements), 'klass': r.klass, 'base': cov(cand)}
        for name, m in LOSSES.items():
            row[name] = cov(np.concatenate([cand, cand - m])) - row['base']
            row[name + ' decoy'] = cov(np.concatenate([cand, cand - m + 0.4173])) - row['base']
        row['water set'] = cov(np.concatenate([cand, cand - 18.010565, cand - 36.02113]))
        row['all'] = cov(np.concatenate([cand] + [cand - m for m in LOSSES.values()]))
        row['all decoy'] = cov(np.concatenate([cand] + [cand - m + 0.4173 for m in LOSSES.values()]))
        out.append(row)
t = pd.DataFrame(out)
pd.set_option('display.width', 250)
print('spectra', len(t), t.elements.value_counts().to_dict())
for grp in ['elements', 'klass']:
    m = t.groupby(grp).mean(numeric_only=True)
    print('\nMEAN share of measured intensity; base = at a proposed mass; each loss = the gain over base (and its decoy)')
    print(m[['base', 'water set', 'all', 'all decoy']].round(3).to_string())
    print(m[[c for c in m.columns if c in LOSSES]].round(3).to_string())
    print(m[[c for c in m.columns if c.endswith(' decoy') and c != 'all decoy']].round(3).to_string())
