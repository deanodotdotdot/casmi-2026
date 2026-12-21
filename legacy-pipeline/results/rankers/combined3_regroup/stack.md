# Stacked test: frag2, glacier, analogue (combined3_regroup)

Code dce3b2d; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 129.0 s.

Tier 2 out of fold (20/40/40 mix): base 0.4215, stacked 0.4543; stacked - base {'n': 699, 'difference': 0.0328, 'ci95': [0.022, 0.0429], 'share_positive': 1.0}

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 |
|---|---|---|---|---|
| stacked | 0.6346 | 0.6255 | 0.6072 | 0.3698 |
| base | 0.535 | 0.5309 | 0.5144 | 0.3128 |
| S5 shipped | 0.5495 | 0.5466 | 0.5317 | 0.3226 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0996 [+0.0853, +0.1144] | +0.0928 [+0.0787, +0.1085] | +0.0570 [+0.0492, +0.0658] |
| stacked - S5 shipped | +0.0851 [+0.0704, +0.1010] | +0.0756 [+0.0610, +0.0912] | +0.0473 [+0.0389, +0.0562] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.5074 | 0.4835 | 0.0238 [0.0114, 0.0373] | 0.829 | 0.7966 |
| would-be B | 230 | 0.4682 | 0.4315 | 0.0368 [0.0155, 0.0582] | 0.7595 | 0.6949 |
| np slice | 14 | 0.4219 | 0.4429 | -0.021 [-0.0831, 0.05] | 0.7143 | 0.7738 |

Regrouped would-be-B (class2, n = 220): stacked 0.5359, base 0.3017, S5 shipped 0.1846; stacked - S5 shipped 0.3513 [0.3058, 0.3992].

Exported predict/rerank_model_combined3_regroup.json (JSON vs XGBoost max |margin difference| 0.00e+00); registered merge_rerank_combined3_regroup.

Tier 2 regrouped lists (resample, trained on at weight share 0.2 (query weight 0.5)) out of fold, class2 (n = 682): stacked 0.3182 [0.2899, 0.3472], base 0.126; stacked - base 0.1921 [0.1696, 0.2161].
