# Stacked test: frag2, glacier, analogue, poolevid (combined3_regroup_top300_poolevid)

Code 7b2c674; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 471.0 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 1619 molecules (1010 of them would-be 3), regrouped 220.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B; counts kept, and counts resampled from a tier-B candidate); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.7838 [0.7531, 0.8130] | 0.8920 [0.8667, 0.9131] | 0.8736 [0.8484, 0.8956] |
| class2, would-be A | 379 | 0.7021 [0.6628, 0.7414] | 0.7826 [0.7480, 0.8157] | 0.7969 [0.7640, 0.8281] |
| class2, would-be B | 230 | 0.5604 [0.5091, 0.6126] | 0.6749 [0.6258, 0.7236] | 0.6953 [0.6437, 0.7432] |
| class2, regrouped, counts kept | 220 | 0.6065 [0.5520, 0.6584] | 0.2965 [0.2502, 0.3435] | 0.1840 [0.1509, 0.2179] |
| class2, regrouped, counts resampled | 220 | 0.5989 [0.5428, 0.6507] | 0.2596 [0.2185, 0.3011] | 0.1473 [0.1182, 0.1778] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped, counts kept | class2, regrouped, counts resampled |
|---|---|---|---|---|---|
| stacked - base | -0.1082 [-0.1380, -0.0780] | -0.0804 [-0.1226, -0.0425] | -0.1145 [-0.1655, -0.0609] | +0.3100 [+0.2650, +0.3583] | +0.3393 [+0.2951, +0.3875] |
| stacked - S5 shipped | -0.0898 [-0.1177, -0.0612] | -0.0948 [-0.1311, -0.0586] | -0.1349 [-0.1871, -0.0785] | +0.4225 [+0.3727, +0.4733] | +0.4516 [+0.4034, +0.5013] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped, counts kept (n) | class2, regrouped, counts resampled (n) |
|---|---|---|---|---|---|
| stacked - base | 0.0600 (485) | 0.0801 (379) | 0.1046 (230) | 0.0933 (220) | 0.0924 (220) |
| stacked - S5 shipped | 0.0565 (485) | 0.0725 (379) | 0.1086 (230) | 0.1006 (220) | 0.0979 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]; the regrouped term is the mean of the two regrouped tables (the headline), then each table alone:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base (mean of the two) | -0.0431 [-0.0576, -0.0287] | -0.0106 [-0.0256, +0.0054] | +0.0218 [+0.0044, +0.0398] | +0.0543 [+0.0340, +0.0756] |
| stacked - S5 shipped (mean of the two) | -0.0436 [-0.0584, -0.0299] | +0.0001 [-0.0158, +0.0158] | +0.0438 [+0.0258, +0.0617] | +0.0875 [+0.0662, +0.1087] |
| stacked - base (counts kept) | -0.0431 [-0.0576, -0.0287] | -0.0121 [-0.0275, +0.0040] | +0.0189 [+0.0008, +0.0377] | +0.0499 [+0.0292, +0.0720] |
| stacked - S5 shipped (counts kept) | -0.0436 [-0.0584, -0.0299] | -0.0013 [-0.0176, +0.0143] | +0.0409 [+0.0221, +0.0592] | +0.0832 [+0.0613, +0.1048] |
| stacked - base (counts resampled) | -0.0431 [-0.0576, -0.0287] | -0.0092 [-0.0240, +0.0065] | +0.0248 [+0.0080, +0.0425] | +0.0587 [+0.0382, +0.0795] |
| stacked - S5 shipped (counts resampled) | -0.0436 [-0.0584, -0.0299] | +0.0016 [-0.0140, +0.0169] | +0.0467 [+0.0291, +0.0643] | +0.0919 [+0.0714, +0.1125] |

Tier 2 out of fold (20/40/40 mix): base 0.4178, stacked 0.4657; stacked - base {'n': 699, 'difference': 0.0479, 'ci95': [0.0361, 0.0586], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.52 | 0.5067 | 0.4835 | 0.2974 |
| base | 0.5398 | 0.5357 | 0.5127 | 0.313 |
| S5 shipped | 0.5494 | 0.5465 | 0.5316 | 0.3225 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | -0.0197 [-0.0370, -0.0020] | -0.0292 [-0.0471, -0.0117] | -0.0156 [-0.0260, -0.0051] |
| stacked - S5 shipped | -0.0293 [-0.0475, -0.0117] | -0.0481 [-0.0666, -0.0301] | -0.0251 [-0.0355, -0.0145] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.4344 | 0.4837 | -0.0493 [-0.0678, -0.0297] | 0.7021 | 0.7969 |
| would-be B | 230 | 0.3496 | 0.4316 | -0.082 [-0.1116, -0.052] | 0.5604 | 0.6953 |
| np slice | 14 | 0.4581 | 0.4452 | 0.0129 [-0.0286, 0.0638] | 0.7464 | 0.7778 |

Regrouped would-be-B, counts kept (class2, n = 220): stacked 0.6065, base 0.2965, S5 shipped 0.184; stacked - S5 shipped 0.4225 [0.3727, 0.4733].

Regrouped would-be-B, counts resampled (class2, n = 220): stacked 0.5989, base 0.2596, S5 shipped 0.1473; stacked - S5 shipped 0.4516 [0.4034, 0.5013].

Exported predict/rerank_model_combined3_regroup_top300_poolevid.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (resample, trained on at weight share 0.2 (query weight 0.5)) out of fold, class2 (n = 682): stacked 0.3763 [0.347, 0.4075], base 0.1432; stacked - base 0.2331 [0.2086, 0.2582].
