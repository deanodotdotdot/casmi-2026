# Stacked test: frag2, glacier, analogue (combined3_top300_b75)

Code e6f9e64-dirty; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 359.1 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 1619 molecules (1010 of them would-be 3), regrouped 220.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B; counts kept, and counts resampled from a tier-B candidate); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9218 [0.9002, 0.9399] | 0.8822 [0.8565, 0.9046] | 0.8655 [0.8380, 0.8876] |
| class2, would-be A | 379 | 0.8547 [0.8215, 0.8827] | 0.7775 [0.7423, 0.8098] | 0.7953 [0.7615, 0.8269] |
| class2, would-be B | 230 | 0.8070 [0.7600, 0.8490] | 0.6605 [0.6100, 0.7088] | 0.6833 [0.6322, 0.7317] |
| class2, regrouped, counts kept | 220 | 0.4332 [0.3830, 0.4826] | 0.1754 [0.1430, 0.2076] | 0.1828 [0.1492, 0.2162] |
| class2, regrouped, counts resampled | 220 | 0.3923 [0.3426, 0.4427] | 0.1429 [0.1149, 0.1712] | 0.1493 [0.1201, 0.1794] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped, counts kept | class2, regrouped, counts resampled |
|---|---|---|---|---|---|
| stacked - base | +0.0396 [+0.0219, +0.0586] | +0.0772 [+0.0518, +0.1043] | +0.1465 [+0.1111, +0.1821] | +0.2578 [+0.2217, +0.2980] | +0.2494 [+0.2105, +0.2880] |
| stacked - S5 shipped | +0.0563 [+0.0381, +0.0771] | +0.0594 [+0.0334, +0.0843] | +0.1237 [+0.0881, +0.1625] | +0.2504 [+0.2138, +0.2910] | +0.2431 [+0.2057, +0.2825] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped, counts kept (n) | class2, regrouped, counts resampled (n) |
|---|---|---|---|---|---|
| stacked - base | 0.0367 (485) | 0.0525 (379) | 0.0710 (230) | 0.0763 (220) | 0.0775 (220) |
| stacked - S5 shipped | 0.0390 (485) | 0.0509 (379) | 0.0744 (230) | 0.0772 (220) | 0.0768 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]; the regrouped term is the mean of the two regrouped tables (the headline), then each table alone:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base (mean of the two) | +0.0291 [+0.0209, +0.0376] | +0.0545 [+0.0452, +0.0635] | +0.0799 [+0.0686, +0.0908] | +0.1052 [+0.0916, +0.1188] |
| stacked - S5 shipped (mean of the two) | +0.0273 [+0.0193, +0.0357] | +0.0520 [+0.0429, +0.0608] | +0.0767 [+0.0656, +0.0872] | +0.1013 [+0.0875, +0.1154] |
| stacked - base (counts kept) | +0.0291 [+0.0209, +0.0376] | +0.0549 [+0.0454, +0.0635] | +0.0807 [+0.0689, +0.0916] | +0.1065 [+0.0917, +0.1202] |
| stacked - S5 shipped (counts kept) | +0.0273 [+0.0193, +0.0357] | +0.0524 [+0.0433, +0.0611] | +0.0774 [+0.0659, +0.0881] | +0.1024 [+0.0881, +0.1159] |
| stacked - base (counts resampled) | +0.0291 [+0.0209, +0.0376] | +0.0541 [+0.0450, +0.0628] | +0.0790 [+0.0681, +0.0900] | +0.1040 [+0.0901, +0.1178] |
| stacked - S5 shipped (counts resampled) | +0.0273 [+0.0193, +0.0357] | +0.0516 [+0.0422, +0.0607] | +0.0759 [+0.0644, +0.0868] | +0.1002 [+0.0859, +0.1142] |

Tier 2 out of fold (20/40/40 mix): base 0.4155, stacked 0.4596; stacked - base {'n': 699, 'difference': 0.0441, 'ci95': [0.034, 0.055], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.6499 | 0.6446 | 0.6325 | 0.383 |
| base | 0.5425 | 0.5398 | 0.5144 | 0.3142 |
| S5 shipped | 0.5393 | 0.5375 | 0.5201 | 0.3159 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.1075 [+0.0924, +0.1217] | +0.1182 [+0.1043, +0.1332] | +0.0688 [+0.0608, +0.0771] |
| stacked - S5 shipped | +0.1107 [+0.0970, +0.1248] | +0.1125 [+0.0978, +0.1265] | +0.0671 [+0.0591, +0.0753] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.5176 | 0.4837 | 0.0339 [0.0213, 0.0467] | 0.8547 | 0.7953 |
| would-be B | 230 | 0.4913 | 0.4248 | 0.0665 [0.0477, 0.0878] | 0.807 | 0.6833 |
| np slice | 14 | 0.4481 | 0.4504 | -0.0023 [-0.056, 0.0539] | 0.7262 | 0.7905 |

Regrouped would-be-B, counts kept (class2, n = 220): stacked 0.4332, base 0.1754, S5 shipped 0.1828; stacked - S5 shipped 0.2504 [0.2138, 0.291].

Regrouped would-be-B, counts resampled (class2, n = 220): stacked 0.3923, base 0.1429, S5 shipped 0.1493; stacked - S5 shipped 0.2431 [0.2057, 0.2825].

Exported predict/rerank_model_combined3_top300_b75.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (resample, read only, not trained on) out of fold, class2 (n = 682): stacked 0.1638 [0.1429, 0.1834], base 0.0739; stacked - base 0.0899 [0.0757, 0.104].
