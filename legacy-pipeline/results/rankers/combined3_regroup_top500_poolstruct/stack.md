# Stacked test: frag2, glacier, analogue, poolstruct (combined3_regroup_top500_poolstruct)

Code 9c52c77; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 685.4 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 1619 molecules (1010 of them would-be 3), regrouped 220.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B; counts kept, and counts resampled from a tier-B candidate); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9129 [0.8885, 0.9332] | 0.8910 [0.8653, 0.9143] | 0.8736 [0.8484, 0.8956] |
| class2, would-be A | 379 | 0.8417 [0.8087, 0.8731] | 0.7783 [0.7442, 0.8122] | 0.7968 [0.7640, 0.8279] |
| class2, would-be B | 230 | 0.7525 [0.7050, 0.7964] | 0.6673 [0.6161, 0.7177] | 0.6952 [0.6435, 0.7431] |
| class2, regrouped, counts kept | 220 | 0.6079 [0.5545, 0.6584] | 0.2952 [0.2492, 0.3409] | 0.1825 [0.1493, 0.2164] |
| class2, regrouped, counts resampled | 220 | 0.5831 [0.5292, 0.6330] | 0.2514 [0.2120, 0.2907] | 0.1463 [0.1174, 0.1763] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped, counts kept | class2, regrouped, counts resampled |
|---|---|---|---|---|---|
| stacked - base | +0.0219 [+0.0015, +0.0425] | +0.0634 [+0.0363, +0.0914] | +0.0853 [+0.0417, +0.1315] | +0.3127 [+0.2652, +0.3622] | +0.3317 [+0.2860, +0.3794] |
| stacked - S5 shipped | +0.0393 [+0.0186, +0.0611] | +0.0450 [+0.0183, +0.0722] | +0.0573 [+0.0145, +0.1034] | +0.4254 [+0.3768, +0.4727] | +0.4368 [+0.3917, +0.4835] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped, counts kept (n) | class2, regrouped, counts resampled (n) |
|---|---|---|---|---|---|
| stacked - base | 0.0410 (485) | 0.0551 (379) | 0.0898 (230) | 0.0970 (220) | 0.0934 (220) |
| stacked - S5 shipped | 0.0425 (485) | 0.0539 (379) | 0.0889 (230) | 0.0959 (220) | 0.0918 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]; the regrouped term is the mean of the two regrouped tables (the headline), then each table alone:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base (mean of the two) | +0.0219 [+0.0127, +0.0313] | +0.0541 [+0.0440, +0.0654] | +0.0864 [+0.0730, +0.1003] | +0.1186 [+0.1020, +0.1362] |
| stacked - S5 shipped (mean of the two) | +0.0200 [+0.0105, +0.0292] | +0.0632 [+0.0519, +0.0740] | +0.1063 [+0.0920, +0.1203] | +0.1494 [+0.1310, +0.1663] |
| stacked - base (counts kept) | +0.0219 [+0.0127, +0.0313] | +0.0532 [+0.0431, +0.0646] | +0.0845 [+0.0710, +0.0987] | +0.1157 [+0.0986, +0.1339] |
| stacked - S5 shipped (counts kept) | +0.0200 [+0.0105, +0.0292] | +0.0626 [+0.0512, +0.0735] | +0.1051 [+0.0906, +0.1193] | +0.1477 [+0.1295, +0.1646] |
| stacked - base (counts resampled) | +0.0219 [+0.0127, +0.0313] | +0.0551 [+0.0449, +0.0660] | +0.0883 [+0.0744, +0.1023] | +0.1214 [+0.1039, +0.1390] |
| stacked - S5 shipped (counts resampled) | +0.0200 [+0.0105, +0.0292] | +0.0637 [+0.0526, +0.0745] | +0.1074 [+0.0929, +0.1215] | +0.1511 [+0.1323, +0.1684] |

Tier 2 out of fold (20/40/40 mix): base 0.4206, stacked 0.4574; stacked - base {'n': 699, 'difference': 0.0368, 'ci95': [0.0264, 0.0467], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.6292 | 0.6218 | 0.607 | 0.3686 |
| base | 0.5364 | 0.5326 | 0.508 | 0.3105 |
| S5 shipped | 0.5493 | 0.5464 | 0.5315 | 0.3225 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0929 [+0.0785, +0.1079] | +0.0990 [+0.0827, +0.1151] | +0.0582 [+0.0492, +0.0674] |
| stacked - S5 shipped | +0.0799 [+0.0653, +0.0948] | +0.0755 [+0.0598, +0.0909] | +0.0462 [+0.0374, +0.0553] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.5121 | 0.4836 | 0.0285 [0.0148, 0.0427] | 0.8417 | 0.7968 |
| would-be B | 230 | 0.464 | 0.4316 | 0.0324 [0.0087, 0.0568] | 0.7525 | 0.6952 |
| np slice | 14 | 0.4481 | 0.4452 | 0.0029 [-0.0738, 0.0863] | 0.7321 | 0.7778 |

Regrouped would-be-B, counts kept (class2, n = 220): stacked 0.6079, base 0.2952, S5 shipped 0.1825; stacked - S5 shipped 0.4254 [0.3768, 0.4727].

Regrouped would-be-B, counts resampled (class2, n = 220): stacked 0.5831, base 0.2514, S5 shipped 0.1463; stacked - S5 shipped 0.4368 [0.3917, 0.4835].

Exported predict/rerank_model_combined3_regroup_top500_poolstruct.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (resample, trained on at weight share 0.2 (query weight 0.5)) out of fold, class2 (n = 682): stacked 0.3642 [0.3363, 0.3948], base 0.1449; stacked - base 0.2193 [0.1961, 0.245].
