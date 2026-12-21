# Stacked test: frag2, glacier (frag2_glacier)

Code 80c593f-dirty; molecules {'tier2': 699, 'tier1': 1875, 'regrouped': 315}; restricted to build/rankers/glacier/clean_ids.txt; 100.5 s.

Tier 2 out of fold (20/40/40 mix): base 0.4227, stacked 0.4396; stacked - base {'n': 699, 'difference': 0.0169, 'ci95': [0.0087, 0.0246], 'share_positive': 1.0}

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 |
|---|---|---|---|---|
| stacked | 0.6429 | 0.6422 | 0.6335 | 0.382 |
| base | 0.5806 | 0.5796 | 0.5578 | 0.3392 |
| S5 shipped | 0.5825 | 0.58 | 0.5618 | 0.3412 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0623 [+0.0527, +0.0723] | +0.0757 [+0.0663, +0.0856] | +0.0427 [+0.0373, +0.0484] |
| stacked - S5 shipped | +0.0604 [+0.0507, +0.0701] | +0.0717 [+0.0615, +0.0815] | +0.0407 [+0.0350, +0.0463] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 538 | 0.5069 | 0.4795 | 0.0273 [0.0186, 0.0366] | 0.8407 | 0.7922 |
| would-be B | 327 | 0.4771 | 0.4344 | 0.0427 [0.029, 0.0568] | 0.7841 | 0.6977 |
| np slice | 14 | 0.4595 | 0.4429 | 0.0167 [-0.0381, 0.0764] | 0.7857 | 0.7738 |

Regrouped would-be-B (class2, n = 315): stacked 0.2723, base 0.1717, S5 shipped 0.1738; stacked - S5 shipped 0.0985 [0.0777, 0.121].

Exported predict/rerank_model_frag2_glacier.json (JSON vs XGBoost max |margin difference| 0.00e+00); registered merge_rerank_frag2_glacier.
