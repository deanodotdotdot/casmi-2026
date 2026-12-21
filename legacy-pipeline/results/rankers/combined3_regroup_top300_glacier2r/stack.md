# Stacked test: frag2, glacier2, analogue (combined3_regroup_top300_glacier2r)

Code 896e144-dirty; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 583.8 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 1619 molecules (1010 of them would-be 3), regrouped 220.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B; counts kept, and counts resampled from a tier-B candidate); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9258 [0.9043, 0.9443] | 0.8920 [0.8667, 0.9131] | 0.8736 [0.8484, 0.8956] |
| class2, would-be A | 379 | 0.8345 [0.7999, 0.8648] | 0.7826 [0.7480, 0.8157] | 0.7969 [0.7640, 0.8281] |
| class2, would-be B | 230 | 0.7859 [0.7371, 0.8277] | 0.6749 [0.6258, 0.7236] | 0.6953 [0.6437, 0.7432] |
| class2, regrouped, counts kept | 220 | 0.5838 [0.5305, 0.6357] | 0.2965 [0.2502, 0.3435] | 0.1840 [0.1509, 0.2179] |
| class2, regrouped, counts resampled | 220 | 0.5429 [0.4880, 0.5946] | 0.2596 [0.2185, 0.3011] | 0.1473 [0.1182, 0.1778] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped, counts kept | class2, regrouped, counts resampled |
|---|---|---|---|---|---|
| stacked - base | +0.0338 [+0.0160, +0.0541] | +0.0519 [+0.0252, +0.0795] | +0.1110 [+0.0715, +0.1554] | +0.2873 [+0.2456, +0.3324] | +0.2833 [+0.2409, +0.3289] |
| stacked - S5 shipped | +0.0522 [+0.0324, +0.0723] | +0.0376 [+0.0122, +0.0654] | +0.0906 [+0.0470, +0.1348] | +0.3998 [+0.3549, +0.4454] | +0.3956 [+0.3496, +0.4401] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped, counts kept (n) | class2, regrouped, counts resampled (n) |
|---|---|---|---|---|---|
| stacked - base | 0.0381 (485) | 0.0543 (379) | 0.0839 (230) | 0.0868 (220) | 0.0880 (220) |
| stacked - S5 shipped | 0.0399 (485) | 0.0532 (379) | 0.0878 (230) | 0.0905 (220) | 0.0905 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]; the regrouped term is the mean of the two regrouped tables (the headline), then each table alone:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base (mean of the two) | +0.0210 [+0.0127, +0.0304] | +0.0495 [+0.0399, +0.0597] | +0.0780 [+0.0660, +0.0906] | +0.1065 [+0.0909, +0.1229] |
| stacked - S5 shipped (mean of the two) | +0.0204 [+0.0116, +0.0295] | +0.0602 [+0.0501, +0.0705] | +0.1000 [+0.0865, +0.1124] | +0.1398 [+0.1229, +0.1558] |
| stacked - base (counts kept) | +0.0210 [+0.0127, +0.0304] | +0.0497 [+0.0402, +0.0604] | +0.0784 [+0.0664, +0.0913] | +0.1072 [+0.0913, +0.1238] |
| stacked - S5 shipped (counts kept) | +0.0204 [+0.0116, +0.0295] | +0.0604 [+0.0499, +0.0710] | +0.1004 [+0.0864, +0.1129] | +0.1404 [+0.1227, +0.1563] |
| stacked - base (counts resampled) | +0.0210 [+0.0127, +0.0304] | +0.0493 [+0.0398, +0.0596] | +0.0776 [+0.0652, +0.0908] | +0.1059 [+0.0899, +0.1226] |
| stacked - S5 shipped (counts resampled) | +0.0204 [+0.0116, +0.0295] | +0.0600 [+0.0498, +0.0701] | +0.0996 [+0.0865, +0.1122] | +0.1391 [+0.1228, +0.1553] |

Tier 2 out of fold (20/40/40 mix): base 0.4178, stacked 0.4536; stacked - base {'n': 699, 'difference': 0.0358, 'ci95': [0.0241, 0.0461], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.638 | 0.6333 | 0.6183 | 0.3749 |
| base | 0.5398 | 0.5357 | 0.5127 | 0.313 |
| S5 shipped | 0.5494 | 0.5465 | 0.5316 | 0.3225 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0982 [+0.0844, +0.1133] | +0.1056 [+0.0905, +0.1213] | +0.0619 [+0.0535, +0.0709] |
| stacked - S5 shipped | +0.0887 [+0.0743, +0.1037] | +0.0867 [+0.0709, +0.1021] | +0.0524 [+0.0434, +0.0610] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.51 | 0.4837 | 0.0263 [0.0135, 0.0398] | 0.8345 | 0.7969 |
| would-be B | 230 | 0.4808 | 0.4316 | 0.0492 [0.0247, 0.0731] | 0.7859 | 0.6953 |
| np slice | 14 | 0.4652 | 0.4452 | 0.0201 [-0.0407, 0.083] | 0.7643 | 0.7778 |

Regrouped would-be-B, counts kept (class2, n = 220): stacked 0.5838, base 0.2965, S5 shipped 0.184; stacked - S5 shipped 0.3998 [0.3549, 0.4454].

Regrouped would-be-B, counts resampled (class2, n = 220): stacked 0.5429, base 0.2596, S5 shipped 0.1473; stacked - S5 shipped 0.3956 [0.3496, 0.4401].

Exported predict/rerank_model_combined3_regroup_top300_glacier2r.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (resample, trained on at weight share 0.2 (query weight 0.5)) out of fold, class2 (n = 682): stacked 0.3649 [0.3373, 0.3958], base 0.1432; stacked - base 0.2218 [0.1973, 0.2466].
