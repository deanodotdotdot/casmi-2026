# Stacked test: frag2, glacier, analogue, poolprior (combined3_regroup_top300_poolprior)

Code fdcbe5e-dirty; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 409.5 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 1619 molecules (1010 of them would-be 3), regrouped 220.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B; counts kept, and counts resampled from a tier-B candidate); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.8023 [0.7730, 0.8305] | 0.8920 [0.8667, 0.9131] | 0.8736 [0.8484, 0.8956] |
| class2, would-be A | 379 | 0.7365 [0.6980, 0.7728] | 0.7826 [0.7480, 0.8157] | 0.7969 [0.7640, 0.8281] |
| class2, would-be B | 230 | 0.5758 [0.5278, 0.6262] | 0.6749 [0.6258, 0.7236] | 0.6953 [0.6437, 0.7432] |
| class2, regrouped, counts kept | 220 | 0.6128 [0.5596, 0.6642] | 0.2965 [0.2502, 0.3435] | 0.1840 [0.1509, 0.2179] |
| class2, regrouped, counts resampled | 220 | 0.5973 [0.5439, 0.6484] | 0.2596 [0.2185, 0.3011] | 0.1473 [0.1182, 0.1778] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped, counts kept | class2, regrouped, counts resampled |
|---|---|---|---|---|---|
| stacked - base | -0.0897 [-0.1186, -0.0597] | -0.0461 [-0.0853, -0.0070] | -0.0991 [-0.1524, -0.0429] | +0.3163 [+0.2716, +0.3638] | +0.3377 [+0.2936, +0.3850] |
| stacked - S5 shipped | -0.0713 [-0.0988, -0.0425] | -0.0604 [-0.0969, -0.0228] | -0.1195 [-0.1707, -0.0645] | +0.4289 [+0.3809, +0.4813] | +0.4501 [+0.4036, +0.4995] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped, counts kept (n) | class2, regrouped, counts resampled (n) |
|---|---|---|---|---|---|
| stacked - base | 0.0589 (485) | 0.0783 (379) | 0.1095 (230) | 0.0922 (220) | 0.0914 (220) |
| stacked - S5 shipped | 0.0563 (485) | 0.0741 (379) | 0.1062 (230) | 0.1004 (220) | 0.0959 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]; the regrouped term is the mean of the two regrouped tables (the headline), then each table alone:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base (mean of the two) | -0.0299 [-0.0451, -0.0155] | +0.0028 [-0.0125, +0.0182] | +0.0355 [+0.0179, +0.0531] | +0.0682 [+0.0481, +0.0888] |
| stacked - S5 shipped (mean of the two) | -0.0305 [-0.0451, -0.0169] | +0.0135 [-0.0015, +0.0281] | +0.0574 [+0.0407, +0.0746] | +0.1014 [+0.0814, +0.1219] |
| stacked - base (counts kept) | -0.0299 [-0.0451, -0.0155] | +0.0017 [-0.0140, +0.0173] | +0.0333 [+0.0159, +0.0512] | +0.0650 [+0.0451, +0.0863] |
| stacked - S5 shipped (counts kept) | -0.0305 [-0.0451, -0.0169] | +0.0124 [-0.0025, +0.0273] | +0.0553 [+0.0383, +0.0733] | +0.0982 [+0.0778, +0.1192] |
| stacked - base (counts resampled) | -0.0299 [-0.0451, -0.0155] | +0.0038 [-0.0114, +0.0193] | +0.0376 [+0.0202, +0.0550] | +0.0714 [+0.0507, +0.0923] |
| stacked - S5 shipped (counts resampled) | -0.0305 [-0.0451, -0.0169] | +0.0145 [-0.0001, +0.0290] | +0.0596 [+0.0419, +0.0768] | +0.1046 [+0.0838, +0.1245] |

Tier 2 out of fold (20/40/40 mix): base 0.4178, stacked 0.465; stacked - base {'n': 699, 'difference': 0.0472, 'ci95': [0.0357, 0.0577], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.5334 | 0.5158 | 0.4962 | 0.3052 |
| base | 0.5398 | 0.5357 | 0.5127 | 0.313 |
| S5 shipped | 0.5494 | 0.5465 | 0.5316 | 0.3225 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | -0.0064 [-0.0238, +0.0112] | -0.0165 [-0.0349, +0.0029] | -0.0079 [-0.0181, +0.0031] |
| stacked - S5 shipped | -0.0160 [-0.0336, +0.0024] | -0.0354 [-0.0529, -0.0165] | -0.0173 [-0.0274, -0.0066] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.4534 | 0.4837 | -0.0303 [-0.0497, -0.0108] | 0.7365 | 0.7969 |
| would-be B | 230 | 0.3593 | 0.4316 | -0.0723 [-0.1015, -0.0417] | 0.5758 | 0.6953 |
| np slice | 14 | 0.4738 | 0.4452 | 0.0287 [-0.0441, 0.1122] | 0.7857 | 0.7778 |

Regrouped would-be-B, counts kept (class2, n = 220): stacked 0.6128, base 0.2965, S5 shipped 0.184; stacked - S5 shipped 0.4289 [0.3809, 0.4813].

Regrouped would-be-B, counts resampled (class2, n = 220): stacked 0.5973, base 0.2596, S5 shipped 0.1473; stacked - S5 shipped 0.4501 [0.4036, 0.4995].

Exported predict/rerank_model_combined3_regroup_top300_poolprior.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (resample, trained on at weight share 0.2 (query weight 0.5)) out of fold, class2 (n = 682): stacked 0.3834 [0.3558, 0.4144], base 0.1432; stacked - base 0.2403 [0.2145, 0.2661].
