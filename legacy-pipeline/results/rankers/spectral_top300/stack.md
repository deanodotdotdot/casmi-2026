# Stacked test: frag2, glacier, analogue, poolstruct (spectral_top300)

Code a83368d; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 338.9 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 1619 molecules (1010 of them would-be 3), regrouped 220.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B; counts kept, and counts resampled from a tier-B candidate); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.8772 [0.8516, 0.9011] | 0.8699 [0.8415, 0.8962] | 0.8736 [0.8484, 0.8956] |
| class2, would-be A | 379 | 0.5531 [0.5134, 0.5921] | 0.2960 [0.2600, 0.3306] | 0.7969 [0.7640, 0.8281] |
| class2, would-be B | 230 | 0.6586 [0.6060, 0.7077] | 0.3103 [0.2630, 0.3547] | 0.6953 [0.6437, 0.7432] |
| class2, regrouped, counts kept | 220 | 0.6011 [0.5404, 0.6550] | 0.1937 [0.1543, 0.2346] | 0.1840 [0.1509, 0.2179] |
| class2, regrouped, counts resampled | 220 | 0.5906 [0.5312, 0.6436] | 0.1758 [0.1413, 0.2155] | 0.1473 [0.1182, 0.1778] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped, counts kept | class2, regrouped, counts resampled |
|---|---|---|---|---|---|
| stacked - base | +0.0073 [-0.0141, +0.0289] | +0.2571 [+0.2076, +0.3026] | +0.3483 [+0.2845, +0.4085] | +0.4074 [+0.3511, +0.4616] | +0.4147 [+0.3616, +0.4680] |
| stacked - S5 shipped | +0.0036 [-0.0202, +0.0281] | -0.2438 [-0.2865, -0.2055] | -0.0367 [-0.0914, +0.0165] | +0.4171 [+0.3644, +0.4662] | +0.4433 [+0.3934, +0.4933] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped, counts kept (n) | class2, regrouped, counts resampled (n) |
|---|---|---|---|---|---|
| stacked - base | 0.0430 (485) | 0.0950 (379) | 0.1240 (230) | 0.1105 (220) | 0.1064 (220) |
| stacked - S5 shipped | 0.0483 (485) | 0.0810 (379) | 0.1079 (230) | 0.1018 (220) | 0.0999 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]; the regrouped term is the mean of the two regrouped tables (the headline), then each table alone:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base (mean of the two) | +0.0734 [+0.0593, +0.0881] | +0.1145 [+0.0982, +0.1303] | +0.1556 [+0.1364, +0.1744] | +0.1967 [+0.1737, +0.2192] |
| stacked - S5 shipped (mean of the two) | -0.0676 [-0.0809, -0.0538] | -0.0246 [-0.0390, -0.0100] | +0.0184 [+0.0015, +0.0363] | +0.0615 [+0.0406, +0.0820] |
| stacked - base (counts kept) | +0.0734 [+0.0593, +0.0881] | +0.1141 [+0.0978, +0.1297] | +0.1548 [+0.1351, +0.1734] | +0.1956 [+0.1719, +0.2184] |
| stacked - S5 shipped (counts kept) | -0.0676 [-0.0809, -0.0538] | -0.0259 [-0.0404, -0.0108] | +0.0158 [-0.0014, +0.0337] | +0.0575 [+0.0365, +0.0785] |
| stacked - base (counts resampled) | +0.0734 [+0.0593, +0.0881] | +0.1148 [+0.0985, +0.1306] | +0.1563 [+0.1367, +0.1751] | +0.1978 [+0.1743, +0.2205] |
| stacked - S5 shipped (counts resampled) | -0.0676 [-0.0809, -0.0538] | -0.0233 [-0.0384, -0.0090] | +0.0211 [+0.0039, +0.0379] | +0.0654 [+0.0448, +0.0854] |

Tier 2 out of fold (20/40/40 mix): base 0.2816, stacked 0.3603; stacked - base {'n': 699, 'difference': 0.0787, 'ci95': [0.0651, 0.0929], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.5991 | 0.5785 | 0.5158 | 0.3262 |
| base | 0.4371 | 0.4028 | 0.2685 | 0.1948 |
| S5 shipped | 0.5494 | 0.5465 | 0.5316 | 0.3225 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.1620 [+0.1439, +0.1789] | +0.2473 [+0.2267, +0.2673] | +0.1313 [+0.1204, +0.1423] |
| stacked - S5 shipped | +0.0497 [+0.0329, +0.0681] | -0.0158 [-0.0372, +0.0055] | +0.0036 [-0.0076, +0.0154] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.3825 | 0.4837 | -0.1012 [-0.1223, -0.0815] | 0.5531 | 0.7969 |
| would-be B | 230 | 0.4205 | 0.4316 | -0.0111 [-0.0403, 0.0177] | 0.6586 | 0.6953 |
| np slice | 14 | 0.3102 | 0.4452 | -0.1349 [-0.2275, -0.0452] | 0.3976 | 0.7778 |

Regrouped would-be-B, counts kept (class2, n = 220): stacked 0.6011, base 0.1937, S5 shipped 0.184; stacked - S5 shipped 0.4171 [0.3644, 0.4662].

Regrouped would-be-B, counts resampled (class2, n = 220): stacked 0.5906, base 0.1758, S5 shipped 0.1473; stacked - S5 shipped 0.4433 [0.3934, 0.4933].

Exported predict/rerank_model_spectral_top300.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (resample, read only, not trained on) out of fold, class2 (n = 682): stacked 0.4427 [0.4136, 0.4755], base 0.1488; stacked - base 0.2939 [0.267, 0.3225].
