# Stacked test: frag2, analogue (frag2_analogue_regroup)

Code 3d1a86b; molecules {'tier2': 3172, 'tier1': 2146, 'regrouped': 232}; restricted to build/rankers/regroup/dev_all.txt; 457.6 s.

Tier 2 out of fold (20/40/40 mix): base 0.4599, stacked 0.4827; stacked - base {'n': 3172, 'difference': 0.0227, 'ci95': [0.019, 0.0265], 'share_positive': 1.0}

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 |
|---|---|---|---|---|
| stacked | 0.6822 | 0.6616 | 0.6556 | 0.3987 |
| base | 0.6208 | 0.6078 | 0.6086 | 0.3676 |
| S5 shipped | 0.6232 | 0.6126 | 0.6147 | 0.3705 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0614 [+0.0510, +0.0715] | +0.0471 [+0.0379, +0.0566] | +0.0311 [+0.0259, +0.0364] |
| stacked - S5 shipped | +0.0590 [+0.0490, +0.0687] | +0.0409 [+0.0316, +0.0504] | +0.0282 [+0.0230, +0.0336] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 894 | 0.5205 | 0.5037 | 0.0168 [0.0109, 0.0227] | 0.8622 | 0.8403 |
| would-be B | 242 | 0.4711 | 0.4343 | 0.0369 [0.0188, 0.0558] | 0.7624 | 0.6983 |
| np slice | 171 | 0.5453 | 0.5389 | 0.0064 [-0.0052, 0.0184] | 0.9153 | 0.9231 |

Regrouped would-be-B (class2, n = 232): stacked 0.4862, base 0.3, S5 shipped 0.187; stacked - S5 shipped 0.2991 [0.2544, 0.344].

Exported predict/rerank_model_frag2_analogue_regroup.json (JSON vs XGBoost max |margin difference| 0.00e+00); registered merge_rerank_frag2_analogue_regroup.

Tier 2 regrouped lists (resample, trained on at weight share 0.2 (query weight 0.5)) out of fold, class2 (n = 3077): stacked 0.3341 [0.3218, 0.3464], base 0.1666; stacked - base 0.1675 [0.1582, 0.1768].
