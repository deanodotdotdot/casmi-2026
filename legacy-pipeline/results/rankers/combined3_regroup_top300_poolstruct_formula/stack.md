# Stacked test: frag2, glacier, analogue, poolstruct, formula (combined3_regroup_top300_poolstruct_formula)

Code 77b81d6-dirty; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 434.1 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 1619 molecules (1010 of them would-be 3), regrouped 220.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B; counts kept, and counts resampled from a tier-B candidate); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9064 [0.8827, 0.9265] | 0.8920 [0.8667, 0.9131] | 0.8736 [0.8484, 0.8956] |
| class2, would-be A | 379 | 0.8406 [0.8076, 0.8718] | 0.7826 [0.7480, 0.8157] | 0.7969 [0.7640, 0.8281] |
| class2, would-be B | 230 | 0.7506 [0.7029, 0.7963] | 0.6749 [0.6258, 0.7236] | 0.6953 [0.6437, 0.7432] |
| class2, regrouped, counts kept | 220 | 0.6107 [0.5574, 0.6628] | 0.2965 [0.2502, 0.3435] | 0.1840 [0.1509, 0.2179] |
| class2, regrouped, counts resampled | 220 | 0.5938 [0.5393, 0.6455] | 0.2596 [0.2185, 0.3011] | 0.1473 [0.1182, 0.1778] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped, counts kept | class2, regrouped, counts resampled |
|---|---|---|---|---|---|
| stacked - base | +0.0144 [-0.0050, +0.0359] | +0.0580 [+0.0300, +0.0850] | +0.0757 [+0.0320, +0.1228] | +0.3142 [+0.2705, +0.3603] | +0.3342 [+0.2886, +0.3815] |
| stacked - S5 shipped | +0.0328 [+0.0133, +0.0541] | +0.0436 [+0.0174, +0.0684] | +0.0553 [+0.0121, +0.1009] | +0.4267 [+0.3800, +0.4775] | +0.4466 [+0.4013, +0.4954] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped, counts kept (n) | class2, regrouped, counts resampled (n) |
|---|---|---|---|---|---|
| stacked - base | 0.0409 (485) | 0.0550 (379) | 0.0908 (230) | 0.0898 (220) | 0.0929 (220) |
| stacked - S5 shipped | 0.0408 (485) | 0.0510 (379) | 0.0888 (230) | 0.0975 (220) | 0.0941 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]; the regrouped term is the mean of the two regrouped tables (the headline), then each table alone:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base (mean of the two) | +0.0190 [+0.0107, +0.0280] | +0.0514 [+0.0412, +0.0618] | +0.0838 [+0.0713, +0.0973] | +0.1162 [+0.1006, +0.1338] |
| stacked - S5 shipped (mean of the two) | +0.0185 [+0.0091, +0.0274] | +0.0621 [+0.0509, +0.0722] | +0.1058 [+0.0917, +0.1192] | +0.1494 [+0.1317, +0.1665] |
| stacked - base (counts kept) | +0.0190 [+0.0107, +0.0280] | +0.0504 [+0.0402, +0.0609] | +0.0818 [+0.0690, +0.0960] | +0.1132 [+0.0968, +0.1313] |
| stacked - S5 shipped (counts kept) | +0.0185 [+0.0091, +0.0274] | +0.0611 [+0.0502, +0.0715] | +0.1038 [+0.0894, +0.1169] | +0.1465 [+0.1280, +0.1635] |
| stacked - base (counts resampled) | +0.0190 [+0.0107, +0.0280] | +0.0524 [+0.0420, +0.0626] | +0.0858 [+0.0729, +0.0992] | +0.1192 [+0.1028, +0.1363] |
| stacked - S5 shipped (counts resampled) | +0.0185 [+0.0091, +0.0274] | +0.0631 [+0.0518, +0.0733] | +0.1078 [+0.0940, +0.1209] | +0.1524 [+0.1348, +0.1693] |

Tier 2 out of fold (20/40/40 mix): base 0.4178, stacked 0.4551; stacked - base {'n': 699, 'difference': 0.0373, 'ci95': [0.0251, 0.0478], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.6248 | 0.62 | 0.6052 | 0.367 |
| base | 0.5398 | 0.5357 | 0.5127 | 0.313 |
| S5 shipped | 0.5494 | 0.5465 | 0.5316 | 0.3225 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0850 [+0.0710, +0.0994] | +0.0925 [+0.0779, +0.1074] | +0.0540 [+0.0460, +0.0626] |
| stacked - S5 shipped | +0.0754 [+0.0613, +0.0902] | +0.0736 [+0.0590, +0.0890] | +0.0445 [+0.0365, +0.0533] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.5102 | 0.4837 | 0.0265 [0.0135, 0.0395] | 0.8406 | 0.7969 |
| would-be B | 230 | 0.4612 | 0.4316 | 0.0296 [0.0051, 0.0556] | 0.7506 | 0.6953 |
| np slice | 14 | 0.4562 | 0.4452 | 0.011 [-0.0543, 0.0814] | 0.7643 | 0.7778 |

Regrouped would-be-B, counts kept (class2, n = 220): stacked 0.6107, base 0.2965, S5 shipped 0.184; stacked - S5 shipped 0.4267 [0.38, 0.4775].

Regrouped would-be-B, counts resampled (class2, n = 220): stacked 0.5938, base 0.2596, S5 shipped 0.1473; stacked - S5 shipped 0.4466 [0.4013, 0.4954].

Exported predict/rerank_model_combined3_regroup_top300_poolstruct_formula.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (resample, trained on at weight share 0.2 (query weight 0.5)) out of fold, class2 (n = 682): stacked 0.3748 [0.3462, 0.4039], base 0.1432; stacked - base 0.2316 [0.2072, 0.2564].
