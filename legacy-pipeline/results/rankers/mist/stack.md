# Stacked test: mist (mist)

Code bcd7d92; molecules {'tier2': 622, 'tier1': 1477, 'regrouped': 212}; restricted to build/rankers/mist/clean_ids.txt; 98.6 s.

Tier 2 out of fold (20/40/40 mix): base 0.4406, stacked 0.4369; stacked - base {'n': 622, 'difference': -0.0038, 'ci95': [-0.0094, 0.0016], 'share_positive': 0.088}

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 |
|---|---|---|---|---|
| stacked | 0.5263 | 0.5196 | 0.512 | 0.31 |
| base | 0.5169 | 0.5123 | 0.5035 | 0.3048 |
| S5 shipped | 0.5154 | 0.5101 | 0.5017 | 0.3038 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0094 [+0.0039, +0.0146] | +0.0085 [+0.0028, +0.0147] | +0.0053 [+0.0022, +0.0086] |
| stacked - S5 shipped | +0.0109 [+0.0053, +0.0167] | +0.0103 [+0.0041, +0.0165] | +0.0063 [+0.0028, +0.0097] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 253 | 0.4652 | 0.4624 | 0.0028 [-0.0042, 0.01] | 0.7653 | 0.7647 |
| would-be B | 223 | 0.4326 | 0.4229 | 0.0096 [-0.0016, 0.0209] | 0.7024 | 0.6837 |
| np slice | 18 | 0.4528 | 0.4602 | -0.0074 [-0.037, 0.0167] | 0.7639 | 0.787 |

Regrouped would-be-B (class2, n = 212): stacked 0.191, base 0.1686, S5 shipped 0.1653; stacked - S5 shipped 0.0257 [0.0125, 0.0395].

Exported predict/rerank_model_mist.json (JSON vs XGBoost max |margin difference| 0.00e+00); registered merge_rerank_mist.
