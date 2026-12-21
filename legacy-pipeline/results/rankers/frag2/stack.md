# Stacked test: frag2 (frag2)

Code dc1ec6d; molecules {'tier2': 3172, 'tier1': 2634, 'regrouped': 334}; all molecules; 411.7 s.

Tier 2 out of fold (20/40/40 mix): base 0.4608, stacked 0.4674; stacked - base {'n': 3172, 'difference': 0.0066, 'ci95': [0.0042, 0.0093], 'share_positive': 1.0}

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 |
|---|---|---|---|---|
| stacked | 0.6682 | 0.6587 | 0.6652 | 0.3997 |
| base | 0.6589 | 0.6444 | 0.6479 | 0.3909 |
| S5 shipped | 0.6589 | 0.6444 | 0.6479 | 0.3909 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0094 [+0.0050, +0.0144] | +0.0173 [+0.0127, +0.0225] | +0.0088 [+0.0064, +0.0115] |
| stacked - S5 shipped | +0.0094 [+0.0050, +0.0144] | +0.0173 [+0.0127, +0.0225] | +0.0088 [+0.0064, +0.0115] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 1278 | 0.507 | 0.5 | 0.007 [0.0035, 0.0107] | 0.8483 | 0.8336 |
| would-be B | 346 | 0.4546 | 0.4363 | 0.0182 [0.0097, 0.0269] | 0.7399 | 0.7002 |
| np slice | 245 | 0.5371 | 0.54 | -0.0029 [-0.0095, 0.0035] | 0.9208 | 0.9298 |

Regrouped would-be-B (class2, n = 334): stacked 0.2529, base 0.1773, S5 shipped 0.1773; stacked - S5 shipped 0.0756 [0.0588, 0.0929].

Exported predict/rerank_model_frag2.json (JSON vs XGBoost max |margin difference| 0.00e+00); registered merge_rerank_frag2.
