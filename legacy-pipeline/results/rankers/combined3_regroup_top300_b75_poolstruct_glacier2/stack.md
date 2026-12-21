# Stacked test: frag2, glacier, glacier2, analogue, poolstruct (combined3_regroup_top300_b75_poolstruct_glacier2)

Code 097997a-dirty; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 461.0 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 1619 molecules (1010 of them would-be 3), regrouped 220.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B; counts kept, and counts resampled from a tier-B candidate); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9292 [0.9094, 0.9471] | 0.8809 [0.8533, 0.9035] | 0.8655 [0.8380, 0.8876] |
| class2, would-be A | 379 | 0.8441 [0.8104, 0.8731] | 0.7792 [0.7432, 0.8115] | 0.7953 [0.7615, 0.8269] |
| class2, would-be B | 230 | 0.7793 [0.7308, 0.8226] | 0.6360 [0.5838, 0.6907] | 0.6833 [0.6322, 0.7317] |
| class2, regrouped, counts kept | 220 | 0.5951 [0.5400, 0.6437] | 0.3185 [0.2713, 0.3667] | 0.1828 [0.1492, 0.2162] |
| class2, regrouped, counts resampled | 220 | 0.5581 [0.5014, 0.6077] | 0.2726 [0.2290, 0.3145] | 0.1493 [0.1201, 0.1794] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped, counts kept | class2, regrouped, counts resampled |
|---|---|---|---|---|---|
| stacked - base | +0.0484 [+0.0292, +0.0710] | +0.0649 [+0.0394, +0.0914] | +0.1433 [+0.0997, +0.1856] | +0.2766 [+0.2314, +0.3221] | +0.2855 [+0.2425, +0.3317] |
| stacked - S5 shipped | +0.0637 [+0.0439, +0.0869] | +0.0488 [+0.0224, +0.0744] | +0.0959 [+0.0545, +0.1359] | +0.4123 [+0.3650, +0.4587] | +0.4089 [+0.3609, +0.4546] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped, counts kept (n) | class2, regrouped, counts resampled (n) |
|---|---|---|---|---|---|
| stacked - base | 0.0418 (485) | 0.0520 (379) | 0.0859 (230) | 0.0907 (220) | 0.0892 (220) |
| stacked - S5 shipped | 0.0430 (485) | 0.0520 (379) | 0.0814 (230) | 0.0937 (220) | 0.0937 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]; the regrouped term is the mean of the two regrouped tables (the headline), then each table alone:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base (mean of the two) | +0.0274 [+0.0196, +0.0363] | +0.0555 [+0.0465, +0.0654] | +0.0836 [+0.0718, +0.0959] | +0.1117 [+0.0960, +0.1274] |
| stacked - S5 shipped (mean of the two) | +0.0258 [+0.0170, +0.0346] | +0.0668 [+0.0568, +0.0761] | +0.1079 [+0.0949, +0.1200] | +0.1489 [+0.1325, +0.1647] |
| stacked - base (counts kept) | +0.0274 [+0.0196, +0.0363] | +0.0550 [+0.0460, +0.0648] | +0.0827 [+0.0711, +0.0953] | +0.1103 [+0.0954, +0.1269] |
| stacked - S5 shipped (counts kept) | +0.0258 [+0.0170, +0.0346] | +0.0670 [+0.0571, +0.0767] | +0.1082 [+0.0956, +0.1207] | +0.1495 [+0.1332, +0.1658] |
| stacked - base (counts resampled) | +0.0274 [+0.0196, +0.0363] | +0.0559 [+0.0469, +0.0659] | +0.0845 [+0.0726, +0.0967] | +0.1130 [+0.0978, +0.1282] |
| stacked - S5 shipped (counts resampled) | +0.0258 [+0.0170, +0.0346] | +0.0666 [+0.0564, +0.0759] | +0.1075 [+0.0941, +0.1198] | +0.1484 [+0.1318, +0.1644] |

Tier 2 out of fold (20/40/40 mix): base 0.4143, stacked 0.4561; stacked - base {'n': 699, 'difference': 0.0418, 'ci95': [0.0298, 0.0542], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.6388 | 0.6332 | 0.6139 | 0.3733 |
| base | 0.533 | 0.5281 | 0.5027 | 0.3077 |
| S5 shipped | 0.5393 | 0.5375 | 0.5201 | 0.3159 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.1058 [+0.0916, +0.1213] | +0.1112 [+0.0968, +0.1256] | +0.0656 [+0.0579, +0.0740] |
| stacked - S5 shipped | +0.0996 [+0.0850, +0.1142] | +0.0938 [+0.0792, +0.1086] | +0.0575 [+0.0495, +0.0658] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.5155 | 0.4837 | 0.0318 [0.0186, 0.0449] | 0.8441 | 0.7953 |
| would-be B | 230 | 0.4788 | 0.4248 | 0.054 [0.0325, 0.077] | 0.7793 | 0.6833 |
| np slice | 14 | 0.4667 | 0.4504 | 0.0162 [-0.0469, 0.0868] | 0.7738 | 0.7905 |

Regrouped would-be-B, counts kept (class2, n = 220): stacked 0.5951, base 0.3185, S5 shipped 0.1828; stacked - S5 shipped 0.4123 [0.365, 0.4587].

Regrouped would-be-B, counts resampled (class2, n = 220): stacked 0.5581, base 0.2726, S5 shipped 0.1493; stacked - S5 shipped 0.4089 [0.3609, 0.4546].

Exported predict/rerank_model_combined3_regroup_top300_b75_poolstruct_glacier2.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (resample, trained on at weight share 0.2 (query weight 0.5)) out of fold, class2 (n = 682): stacked 0.3719 [0.344, 0.404], base 0.1761; stacked - base 0.1957 [0.1726, 0.2214].
