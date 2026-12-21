# Stacked test: frag2, glacier, analogue (combined3_regroup_top300_b75)

Code e6f9e64-dirty; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 392.5 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 1619 molecules (1010 of them would-be 3), regrouped 220.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B; counts kept, and counts resampled from a tier-B candidate); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9201 [0.8997, 0.9383] | 0.8809 [0.8533, 0.9035] | 0.8655 [0.8380, 0.8876] |
| class2, would-be A | 379 | 0.8215 [0.7848, 0.8532] | 0.7792 [0.7432, 0.8115] | 0.7953 [0.7615, 0.8269] |
| class2, would-be B | 230 | 0.7691 [0.7204, 0.8131] | 0.6360 [0.5838, 0.6907] | 0.6833 [0.6322, 0.7317] |
| class2, regrouped, counts kept | 220 | 0.6163 [0.5631, 0.6636] | 0.3185 [0.2713, 0.3667] | 0.1828 [0.1492, 0.2162] |
| class2, regrouped, counts resampled | 220 | 0.5874 [0.5317, 0.6358] | 0.2726 [0.2290, 0.3145] | 0.1493 [0.1201, 0.1794] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped, counts kept | class2, regrouped, counts resampled |
|---|---|---|---|---|---|
| stacked - base | +0.0393 [+0.0205, +0.0613] | +0.0423 [+0.0166, +0.0703] | +0.1331 [+0.0875, +0.1780] | +0.2978 [+0.2527, +0.3448] | +0.3148 [+0.2705, +0.3623] |
| stacked - S5 shipped | +0.0546 [+0.0346, +0.0779] | +0.0262 [-0.0011, +0.0545] | +0.0857 [+0.0436, +0.1284] | +0.4335 [+0.3838, +0.4805] | +0.4381 [+0.3897, +0.4832] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped, counts kept (n) | class2, regrouped, counts resampled (n) |
|---|---|---|---|---|---|
| stacked - base | 0.0408 (485) | 0.0537 (379) | 0.0905 (230) | 0.0921 (220) | 0.0918 (220) |
| stacked - S5 shipped | 0.0433 (485) | 0.0556 (379) | 0.0848 (230) | 0.0967 (220) | 0.0935 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]; the regrouped term is the mean of the two regrouped tables (the headline), then each table alone:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base (mean of the two) | +0.0193 [+0.0106, +0.0286] | +0.0499 [+0.0409, +0.0602] | +0.0806 [+0.0688, +0.0935] | +0.1112 [+0.0963, +0.1273] |
| stacked - S5 shipped (mean of the two) | +0.0177 [+0.0086, +0.0268] | +0.0613 [+0.0511, +0.0714] | +0.1049 [+0.0911, +0.1180] | +0.1484 [+0.1308, +0.1652] |
| stacked - base (counts kept) | +0.0193 [+0.0106, +0.0286] | +0.0491 [+0.0401, +0.0597] | +0.0789 [+0.0671, +0.0921] | +0.1086 [+0.0928, +0.1255] |
| stacked - S5 shipped (counts kept) | +0.0177 [+0.0086, +0.0268] | +0.0611 [+0.0506, +0.0714] | +0.1044 [+0.0908, +0.1177] | +0.1478 [+0.1305, +0.1648] |
| stacked - base (counts resampled) | +0.0193 [+0.0106, +0.0286] | +0.0508 [+0.0415, +0.0610] | +0.0823 [+0.0701, +0.0948] | +0.1137 [+0.0984, +0.1293] |
| stacked - S5 shipped (counts resampled) | +0.0177 [+0.0086, +0.0268] | +0.0615 [+0.0515, +0.0713] | +0.1053 [+0.0915, +0.1179] | +0.1491 [+0.1312, +0.1654] |

Tier 2 out of fold (20/40/40 mix): base 0.4143, stacked 0.4536; stacked - base {'n': 699, 'difference': 0.0392, 'ci95': [0.0276, 0.0507], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.6304 | 0.6205 | 0.6032 | 0.3673 |
| base | 0.533 | 0.5281 | 0.5027 | 0.3077 |
| S5 shipped | 0.5393 | 0.5375 | 0.5201 | 0.3159 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0974 [+0.0821, +0.1131] | +0.1004 [+0.0860, +0.1161] | +0.0596 [+0.0513, +0.0687] |
| stacked - S5 shipped | +0.0911 [+0.0754, +0.1058] | +0.0831 [+0.0684, +0.0988] | +0.0515 [+0.0432, +0.0603] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.5042 | 0.4837 | 0.0205 [0.0069, 0.036] | 0.8215 | 0.7953 |
| would-be B | 230 | 0.472 | 0.4248 | 0.0472 [0.0246, 0.0714] | 0.7691 | 0.6833 |
| np slice | 14 | 0.4524 | 0.4504 | 0.002 [-0.0702, 0.0782] | 0.7321 | 0.7905 |

Regrouped would-be-B, counts kept (class2, n = 220): stacked 0.6163, base 0.3185, S5 shipped 0.1828; stacked - S5 shipped 0.4335 [0.3838, 0.4805].

Regrouped would-be-B, counts resampled (class2, n = 220): stacked 0.5874, base 0.2726, S5 shipped 0.1493; stacked - S5 shipped 0.4381 [0.3897, 0.4832].

Exported predict/rerank_model_combined3_regroup_top300_b75.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (resample, trained on at weight share 0.2 (query weight 0.5)) out of fold, class2 (n = 682): stacked 0.3551 [0.3274, 0.386], base 0.1761; stacked - base 0.1789 [0.1572, 0.2022].
