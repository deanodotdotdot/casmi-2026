# Stacked test: analogue (analogue)

Code 8612457; molecules {'tier2': 3172, 'tier1': 2634, 'regrouped': 334}; all molecules; 379.4 s.

Tier 2 out of fold (20/40/40 mix): base 0.4608, stacked 0.4836; stacked - base {'n': 3172, 'difference': 0.0228, 'ci95': [0.0196, 0.0263], 'share_positive': 1.0}

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 |
|---|---|---|---|---|
| stacked | 0.7153 | 0.6968 | 0.6927 | 0.4201 |
| base | 0.6589 | 0.6444 | 0.6479 | 0.3909 |
| S5 shipped | 0.6589 | 0.6444 | 0.6479 | 0.3909 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0564 [+0.0484, +0.0646] | +0.0448 [+0.0379, +0.0520] | +0.0292 [+0.0253, +0.0333] |
| stacked - S5 shipped | +0.0564 [+0.0484, +0.0646] | +0.0448 [+0.0379, +0.0520] | +0.0292 [+0.0253, +0.0333] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 1278 | 0.5159 | 0.5 | 0.0158 [0.0114, 0.0207] | 0.8573 | 0.8336 |
| would-be B | 346 | 0.4694 | 0.4363 | 0.0331 [0.0209, 0.0458] | 0.7534 | 0.7002 |
| np slice | 245 | 0.5425 | 0.54 | 0.0025 [-0.0072, 0.0118] | 0.9198 | 0.9298 |

Regrouped would-be-B (class2, n = 334): stacked 0.2546, base 0.1773, S5 shipped 0.1773; stacked - S5 shipped 0.0773 [0.0577, 0.1005].

Exported predict/rerank_model_analogue.json (JSON vs XGBoost max |margin difference| 0.00e+00); registered merge_rerank_analogue.
