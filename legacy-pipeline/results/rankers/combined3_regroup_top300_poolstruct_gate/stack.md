# Stacked test: frag2, glacier, analogue, poolstruct, gate (combined3_regroup_top300_poolstruct_gate)

Code 298dfe1; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 345.0 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 1619 molecules (1010 of them would-be 3), regrouped 220.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B; counts kept, and counts resampled from a tier-B candidate); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9218 [0.8999, 0.9395] | 0.8920 [0.8667, 0.9131] | 0.8736 [0.8484, 0.8956] |
| class2, would-be A | 379 | 0.8354 [0.8025, 0.8649] | 0.7826 [0.7480, 0.8157] | 0.7969 [0.7640, 0.8281] |
| class2, would-be B | 230 | 0.7786 [0.7288, 0.8205] | 0.6749 [0.6258, 0.7236] | 0.6953 [0.6437, 0.7432] |
| class2, regrouped, counts kept | 220 | 0.5916 [0.5384, 0.6414] | 0.2965 [0.2502, 0.3435] | 0.1840 [0.1509, 0.2179] |
| class2, regrouped, counts resampled | 220 | 0.5510 [0.4974, 0.6019] | 0.2596 [0.2185, 0.3011] | 0.1473 [0.1182, 0.1778] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped, counts kept | class2, regrouped, counts resampled |
|---|---|---|---|---|---|
| stacked - base | +0.0298 [+0.0128, +0.0495] | +0.0528 [+0.0287, +0.0793] | +0.1037 [+0.0646, +0.1461] | +0.2951 [+0.2523, +0.3431] | +0.2914 [+0.2463, +0.3406] |
| stacked - S5 shipped | +0.0482 [+0.0285, +0.0674] | +0.0385 [+0.0145, +0.0625] | +0.0833 [+0.0416, +0.1266] | +0.4076 [+0.3642, +0.4569] | +0.4038 [+0.3608, +0.4524] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped, counts kept (n) | class2, regrouped, counts resampled (n) |
|---|---|---|---|---|---|
| stacked - base | 0.0367 (485) | 0.0506 (379) | 0.0815 (230) | 0.0908 (220) | 0.0943 (220) |
| stacked - S5 shipped | 0.0389 (485) | 0.0480 (379) | 0.0850 (230) | 0.0927 (220) | 0.0916 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]; the regrouped term is the mean of the two regrouped tables (the headline), then each table alone:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base (mean of the two) | +0.0204 [+0.0122, +0.0295] | +0.0498 [+0.0405, +0.0601] | +0.0791 [+0.0676, +0.0922] | +0.1084 [+0.0933, +0.1252] |
| stacked - S5 shipped (mean of the two) | +0.0199 [+0.0113, +0.0288] | +0.0605 [+0.0505, +0.0703] | +0.1011 [+0.0878, +0.1134] | +0.1416 [+0.1249, +0.1584] |
| stacked - base (counts kept) | +0.0204 [+0.0122, +0.0295] | +0.0500 [+0.0405, +0.0603] | +0.0795 [+0.0671, +0.0931] | +0.1090 [+0.0929, +0.1263] |
| stacked - S5 shipped (counts kept) | +0.0199 [+0.0113, +0.0288] | +0.0607 [+0.0506, +0.0707] | +0.1014 [+0.0877, +0.1144] | +0.1422 [+0.1247, +0.1594] |
| stacked - base (counts resampled) | +0.0204 [+0.0122, +0.0295] | +0.0496 [+0.0403, +0.0599] | +0.0787 [+0.0669, +0.0917] | +0.1079 [+0.0923, +0.1246] |
| stacked - S5 shipped (counts resampled) | +0.0199 [+0.0113, +0.0288] | +0.0603 [+0.0503, +0.0701] | +0.1007 [+0.0879, +0.1135] | +0.1411 [+0.1245, +0.1579] |

Tier 2 out of fold (20/40/40 mix): base 0.4178, stacked 0.4523; stacked - base {'n': 699, 'difference': 0.0345, 'ci95': [0.0225, 0.0454], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.6385 | 0.6308 | 0.614 | 0.3733 |
| base | 0.5398 | 0.5357 | 0.5127 | 0.313 |
| S5 shipped | 0.5494 | 0.5465 | 0.5316 | 0.3225 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0987 [+0.0849, +0.1137] | +0.1013 [+0.0872, +0.1164] | +0.0603 [+0.0524, +0.0689] |
| stacked - S5 shipped | +0.0891 [+0.0750, +0.1040] | +0.0824 [+0.0676, +0.0983] | +0.0508 [+0.0426, +0.0598] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.5109 | 0.4837 | 0.0272 [0.0149, 0.04] | 0.8354 | 0.7969 |
| would-be B | 230 | 0.4787 | 0.4316 | 0.047 [0.0244, 0.0708] | 0.7786 | 0.6953 |
| np slice | 14 | 0.4464 | 0.4452 | 0.0013 [-0.0726, 0.0871] | 0.7202 | 0.7778 |

Regrouped would-be-B, counts kept (class2, n = 220): stacked 0.5916, base 0.2965, S5 shipped 0.184; stacked - S5 shipped 0.4076 [0.3642, 0.4569].

Regrouped would-be-B, counts resampled (class2, n = 220): stacked 0.551, base 0.2596, S5 shipped 0.1473; stacked - S5 shipped 0.4038 [0.3608, 0.4524].

Exported predict/rerank_model_combined3_regroup_top300_poolstruct_gate.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (resample, trained on at weight share 0.2 (query weight 0.5)) out of fold, class2 (n = 682): stacked 0.3871 [0.3584, 0.4178], base 0.1432; stacked - base 0.2439 [0.2194, 0.2701].
