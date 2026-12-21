# Stacked test: example (example)

Code 96562c0-dirty; molecules {'tier2': 3172, 'tier1': 2634, 'regrouped': 334}; all molecules; 333.6 s.

Tier 2 out of fold (20/40/40 mix): base 0.4608, stacked 0.4611; stacked - base {'n': 3172, 'difference': 0.0004, 'ci95': [-0.0008, 0.0016], 'share_positive': 0.745}

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 |
|---|---|---|---|---|
| stacked | 0.6576 | 0.6439 | 0.6508 | 0.3918 |
| base | 0.6589 | 0.6444 | 0.6479 | 0.3909 |
| S5 shipped | 0.6589 | 0.6444 | 0.6479 | 0.3909 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | -0.0012 [-0.0042, +0.0016] | +0.0029 [+0.0009, +0.0049] | +0.0009 [-0.0003, +0.0021] |
| stacked - S5 shipped | -0.0012 [-0.0042, +0.0016] | +0.0029 [+0.0009, +0.0049] | +0.0009 [-0.0003, +0.0021] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 1278 | 0.4997 | 0.5 | -0.0003 [-0.0019, 0.0015] | 0.835 | 0.8336 |
| would-be B | 346 | 0.439 | 0.4363 | 0.0027 [0.0003, 0.0059] | 0.7082 | 0.7002 |
| np slice | 245 | 0.539 | 0.54 | -0.001 [-0.0042, 0.0024] | 0.9301 | 0.9298 |

Regrouped would-be-B (class2, n = 334): stacked 0.1826, base 0.1773, S5 shipped 0.1773; stacked - S5 shipped 0.0053 [0.0012, 0.0105].

Exported predict/rerank_model_example.json (JSON vs XGBoost max |margin difference| 0.00e+00); registered merge_rerank_example.
