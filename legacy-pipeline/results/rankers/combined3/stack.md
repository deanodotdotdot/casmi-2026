# Stacked test: frag2, glacier, analogue (combined3)

Code b0a7f49-dirty; molecules {'tier2': 699, 'tier1': 1875, 'regrouped': 315}; restricted to build/rankers/glacier/clean_ids.txt; 107.5 s.

Tier 2 out of fold (20/40/40 mix): base 0.4227, stacked 0.4561; stacked - base {'n': 699, 'difference': 0.0334, 'ci95': [0.0238, 0.0426], 'share_positive': 1.0}

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 |
|---|---|---|---|---|
| stacked | 0.6801 | 0.6724 | 0.6614 | 0.4006 |
| base | 0.5806 | 0.5796 | 0.5578 | 0.3392 |
| S5 shipped | 0.5825 | 0.58 | 0.5618 | 0.3412 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0995 [+0.0863, +0.1115] | +0.1036 [+0.0916, +0.1157] | +0.0614 [+0.0543, +0.0683] |
| stacked - S5 shipped | +0.0976 [+0.0852, +0.1099] | +0.0996 [+0.0872, +0.1113] | +0.0594 [+0.0523, +0.0663] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 538 | 0.5115 | 0.4795 | 0.032 [0.0219, 0.0415] | 0.845 | 0.7922 |
| would-be B | 327 | 0.4943 | 0.4344 | 0.0599 [0.0436, 0.0767] | 0.8086 | 0.6977 |
| np slice | 14 | 0.4512 | 0.4429 | 0.0083 [-0.0583, 0.0821] | 0.7857 | 0.7738 |

Regrouped would-be-B (class2, n = 315): stacked 0.3615, base 0.1717, S5 shipped 0.1738; stacked - S5 shipped 0.1877 [0.1588, 0.2166].

Exported predict/rerank_model_combined3.json (JSON vs XGBoost max |margin difference| 0.00e+00); registered merge_rerank_combined3.
