# Stacked test: frag2, glacier, analogue, mist (combined4)

Code b0a7f49; molecules {'tier2': 486, 'tier1': 1428, 'regrouped': 212}; restricted to build/rankers/combined/clean_mist_glacier.txt; 84.5 s.

Tier 2 out of fold (20/40/40 mix): base 0.4134, stacked 0.4508; stacked - base {'n': 486, 'difference': 0.0374, 'ci95': [0.024, 0.0488], 'share_positive': 1.0}

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 |
|---|---|---|---|---|
| stacked | 0.6046 | 0.603 | 0.5912 | 0.3574 |
| base | 0.4983 | 0.4934 | 0.4786 | 0.2911 |
| S5 shipped | 0.5018 | 0.4973 | 0.4871 | 0.2952 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.1064 [+0.0913, +0.1214] | +0.1126 [+0.0977, +0.1275] | +0.0663 [+0.0574, +0.0749] |
| stacked - S5 shipped | +0.1028 [+0.0887, +0.1178] | +0.1041 [+0.0887, +0.1198] | +0.0622 [+0.0536, +0.0708] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 204 | 0.4662 | 0.4407 | 0.0254 [0.0082, 0.0435] | 0.7654 | 0.7262 |
| would-be B | 223 | 0.4867 | 0.4229 | 0.0638 [0.0431, 0.0866] | 0.7998 | 0.6837 |
| np slice | 9 | 0.3926 | 0.3722 | 0.0204 [-0.0426, 0.0833] | 0.6667 | 0.6481 |

Regrouped would-be-B (class2, n = 212): stacked 0.3452, base 0.1611, S5 shipped 0.1653; stacked - S5 shipped 0.18 [0.1467, 0.2185].

Exported predict/rerank_model_combined4.json (JSON vs XGBoost max |margin difference| 0.00e+00); registered merge_rerank_combined4.
