# Stacked test: frag2, glacier, analogue (combined3_plain_dev)

Code dce3b2d; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 104.1 s.

Tier 2 out of fold (20/40/40 mix): base 0.4227, stacked 0.4561; stacked - base {'n': 699, 'difference': 0.0334, 'ci95': [0.0238, 0.0426], 'share_positive': 1.0}

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 |
|---|---|---|---|---|
| stacked | 0.6551 | 0.6471 | 0.6374 | 0.386 |
| base | 0.5473 | 0.5463 | 0.5272 | 0.3203 |
| S5 shipped | 0.5495 | 0.5466 | 0.5317 | 0.3226 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.1077 [+0.0936, +0.1211] | +0.1102 [+0.0970, +0.1243] | +0.0656 [+0.0580, +0.0738] |
| stacked - S5 shipped | +0.1056 [+0.0921, +0.1192] | +0.1057 [+0.0923, +0.1202] | +0.0634 [+0.0557, +0.0717] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.5172 | 0.4835 | 0.0337 [0.0221, 0.0466] | 0.8529 | 0.7966 |
| would-be B | 230 | 0.4981 | 0.4315 | 0.0667 [0.0477, 0.0876] | 0.8152 | 0.6949 |
| np slice | 14 | 0.4512 | 0.4429 | 0.0083 [-0.0583, 0.0821] | 0.7857 | 0.7738 |

Regrouped would-be-B (class2, n = 220): stacked 0.3743, base 0.1763, S5 shipped 0.1846; stacked - S5 shipped 0.1897 [0.1574, 0.2259].

Exported predict/rerank_model_combined3_plain_dev.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (resample, read only, not trained on) out of fold, class2 (n = 682): stacked 0.144 [0.1238, 0.1617], base 0.0659; stacked - base 0.0781 [0.065, 0.0909].
