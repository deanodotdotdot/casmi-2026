# Stacked test: frag2, glacier, analogue, frag3a (combined3_regroup_top300_frag3a)

Code 385dc89; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 543.6 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 1619 molecules (1010 of them would-be 3), regrouped 220.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B; counts kept, and counts resampled from a tier-B candidate); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9109 [0.8891, 0.9306] | 0.8920 [0.8667, 0.9131] | 0.8736 [0.8484, 0.8956] |
| class2, would-be A | 379 | 0.8188 [0.7821, 0.8505] | 0.7826 [0.7480, 0.8157] | 0.7969 [0.7640, 0.8281] |
| class2, would-be B | 230 | 0.7730 [0.7257, 0.8180] | 0.6749 [0.6258, 0.7236] | 0.6953 [0.6437, 0.7432] |
| class2, regrouped, counts kept | 220 | 0.5790 [0.5257, 0.6327] | 0.2965 [0.2502, 0.3435] | 0.1840 [0.1509, 0.2179] |
| class2, regrouped, counts resampled | 220 | 0.5655 [0.5102, 0.6183] | 0.2596 [0.2185, 0.3011] | 0.1473 [0.1182, 0.1778] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped, counts kept | class2, regrouped, counts resampled |
|---|---|---|---|---|---|
| stacked - base | +0.0189 [-0.0002, +0.0390] | +0.0362 [+0.0086, +0.0648] | +0.0980 [+0.0603, +0.1393] | +0.2825 [+0.2364, +0.3298] | +0.3059 [+0.2608, +0.3519] |
| stacked - S5 shipped | +0.0373 [+0.0156, +0.0589] | +0.0219 [-0.0061, +0.0510] | +0.0777 [+0.0381, +0.1202] | +0.3950 [+0.3472, +0.4422] | +0.4183 [+0.3719, +0.4643] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped, counts kept (n) | class2, regrouped, counts resampled (n) |
|---|---|---|---|---|---|
| stacked - base | 0.0392 (485) | 0.0562 (379) | 0.0790 (230) | 0.0934 (220) | 0.0911 (220) |
| stacked - S5 shipped | 0.0433 (485) | 0.0571 (379) | 0.0821 (230) | 0.0950 (220) | 0.0924 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]; the regrouped term is the mean of the two regrouped tables (the headline), then each table alone:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base (mean of the two) | +0.0137 [+0.0047, +0.0239] | +0.0431 [+0.0334, +0.0548] | +0.0726 [+0.0602, +0.0866] | +0.1020 [+0.0859, +0.1196] |
| stacked - S5 shipped (mean of the two) | +0.0132 [+0.0041, +0.0224] | +0.0539 [+0.0430, +0.0647] | +0.0945 [+0.0808, +0.1084] | +0.1352 [+0.1184, +0.1526] |
| stacked - base (counts kept) | +0.0137 [+0.0047, +0.0239] | +0.0420 [+0.0319, +0.0537] | +0.0702 [+0.0578, +0.0846] | +0.0985 [+0.0817, +0.1167] |
| stacked - S5 shipped (counts kept) | +0.0132 [+0.0041, +0.0224] | +0.0527 [+0.0417, +0.0636] | +0.0922 [+0.0784, +0.1067] | +0.1317 [+0.1151, +0.1497] |
| stacked - base (counts resampled) | +0.0137 [+0.0047, +0.0239] | +0.0443 [+0.0344, +0.0559] | +0.0749 [+0.0623, +0.0894] | +0.1055 [+0.0895, +0.1234] |
| stacked - S5 shipped (counts resampled) | +0.0132 [+0.0041, +0.0224] | +0.0550 [+0.0441, +0.0657] | +0.0969 [+0.0828, +0.1107] | +0.1387 [+0.1212, +0.1561] |

Tier 2 out of fold (20/40/40 mix): base 0.4178, stacked 0.4545; stacked - base {'n': 699, 'difference': 0.0367, 'ci95': [0.0253, 0.0469], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.6239 | 0.6188 | 0.6043 | 0.3665 |
| base | 0.5398 | 0.5357 | 0.5127 | 0.313 |
| S5 shipped | 0.5494 | 0.5465 | 0.5316 | 0.3225 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0842 [+0.0705, +0.0982] | +0.0916 [+0.0773, +0.1067] | +0.0535 [+0.0454, +0.0622] |
| stacked - S5 shipped | +0.0746 [+0.0592, +0.0900] | +0.0727 [+0.0573, +0.0879] | +0.0440 [+0.0355, +0.0527] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.5005 | 0.4837 | 0.0168 [0.003, 0.031] | 0.8188 | 0.7969 |
| would-be B | 230 | 0.4719 | 0.4316 | 0.0403 [0.0176, 0.0629] | 0.773 | 0.6953 |
| np slice | 14 | 0.4595 | 0.4452 | 0.0144 [-0.0571, 0.0953] | 0.7679 | 0.7778 |

Regrouped would-be-B, counts kept (class2, n = 220): stacked 0.579, base 0.2965, S5 shipped 0.184; stacked - S5 shipped 0.395 [0.3472, 0.4422].

Regrouped would-be-B, counts resampled (class2, n = 220): stacked 0.5655, base 0.2596, S5 shipped 0.1473; stacked - S5 shipped 0.4183 [0.3719, 0.4643].

Exported predict/rerank_model_combined3_regroup_top300_frag3a.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (resample, trained on at weight share 0.2 (query weight 0.5)) out of fold, class2 (n = 682): stacked 0.3545 [0.3277, 0.3845], base 0.1432; stacked - base 0.2113 [0.1872, 0.2357].
