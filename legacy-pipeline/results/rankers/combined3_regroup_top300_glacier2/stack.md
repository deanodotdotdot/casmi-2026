# Stacked test: frag2, glacier, analogue, glacier2 (combined3_regroup_top300_glacier2)

Code 896e144-dirty; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 560.4 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 1619 molecules (1010 of them would-be 3), regrouped 220.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B; counts kept, and counts resampled from a tier-B candidate); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9290 [0.9087, 0.9469] | 0.8920 [0.8667, 0.9131] | 0.8736 [0.8484, 0.8956] |
| class2, would-be A | 379 | 0.8388 [0.8055, 0.8691] | 0.7826 [0.7480, 0.8157] | 0.7969 [0.7640, 0.8281] |
| class2, would-be B | 230 | 0.7810 [0.7334, 0.8231] | 0.6749 [0.6258, 0.7236] | 0.6953 [0.6437, 0.7432] |
| class2, regrouped, counts kept | 220 | 0.5919 [0.5391, 0.6438] | 0.2965 [0.2502, 0.3435] | 0.1840 [0.1509, 0.2179] |
| class2, regrouped, counts resampled | 220 | 0.5420 [0.4863, 0.5931] | 0.2596 [0.2185, 0.3011] | 0.1473 [0.1182, 0.1778] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped, counts kept | class2, regrouped, counts resampled |
|---|---|---|---|---|---|
| stacked - base | +0.0370 [+0.0183, +0.0573] | +0.0562 [+0.0306, +0.0835] | +0.1060 [+0.0670, +0.1490] | +0.2954 [+0.2506, +0.3417] | +0.2824 [+0.2382, +0.3266] |
| stacked - S5 shipped | +0.0554 [+0.0364, +0.0758] | +0.0419 [+0.0159, +0.0675] | +0.0857 [+0.0431, +0.1295] | +0.4079 [+0.3633, +0.4566] | +0.3948 [+0.3492, +0.4402] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped, counts kept (n) | class2, regrouped, counts resampled (n) |
|---|---|---|---|---|---|
| stacked - base | 0.0390 (485) | 0.0529 (379) | 0.0820 (230) | 0.0911 (220) | 0.0884 (220) |
| stacked - S5 shipped | 0.0394 (485) | 0.0516 (379) | 0.0864 (230) | 0.0933 (220) | 0.0910 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]; the regrouped term is the mean of the two regrouped tables (the headline), then each table alone:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base (mean of the two) | +0.0228 [+0.0147, +0.0320] | +0.0517 [+0.0422, +0.0617] | +0.0806 [+0.0685, +0.0934] | +0.1095 [+0.0932, +0.1257] |
| stacked - S5 shipped (mean of the two) | +0.0223 [+0.0136, +0.0316] | +0.0624 [+0.0520, +0.0732] | +0.1025 [+0.0892, +0.1156] | +0.1427 [+0.1254, +0.1589] |
| stacked - base (counts kept) | +0.0228 [+0.0147, +0.0320] | +0.0523 [+0.0428, +0.0624] | +0.0819 [+0.0696, +0.0947] | +0.1114 [+0.0952, +0.1283] |
| stacked - S5 shipped (counts kept) | +0.0223 [+0.0136, +0.0316] | +0.0631 [+0.0527, +0.0738] | +0.1038 [+0.0901, +0.1175] | +0.1446 [+0.1272, +0.1620] |
| stacked - base (counts resampled) | +0.0228 [+0.0147, +0.0320] | +0.0510 [+0.0412, +0.0611] | +0.0793 [+0.0667, +0.0921] | +0.1075 [+0.0910, +0.1241] |
| stacked - S5 shipped (counts resampled) | +0.0223 [+0.0136, +0.0316] | +0.0617 [+0.0515, +0.0721] | +0.1012 [+0.0879, +0.1141] | +0.1407 [+0.1236, +0.1570] |

Tier 2 out of fold (20/40/40 mix): base 0.4178, stacked 0.4519; stacked - base {'n': 699, 'difference': 0.0341, 'ci95': [0.0225, 0.0447], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.6382 | 0.63 | 0.6134 | 0.373 |
| base | 0.5398 | 0.5357 | 0.5127 | 0.313 |
| S5 shipped | 0.5494 | 0.5465 | 0.5316 | 0.3225 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0984 [+0.0840, +0.1135] | +0.1007 [+0.0869, +0.1159] | +0.0600 [+0.0519, +0.0686] |
| stacked - S5 shipped | +0.0888 [+0.0743, +0.1042] | +0.0818 [+0.0673, +0.0972] | +0.0505 [+0.0423, +0.0590] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.5129 | 0.4837 | 0.0292 [0.0166, 0.0426] | 0.8388 | 0.7969 |
| would-be B | 230 | 0.4798 | 0.4316 | 0.0482 [0.0246, 0.0715] | 0.781 | 0.6953 |
| np slice | 14 | 0.45 | 0.4452 | 0.0048 [-0.0535, 0.0667] | 0.7262 | 0.7778 |

Regrouped would-be-B, counts kept (class2, n = 220): stacked 0.5919, base 0.2965, S5 shipped 0.184; stacked - S5 shipped 0.4079 [0.3633, 0.4566].

Regrouped would-be-B, counts resampled (class2, n = 220): stacked 0.542, base 0.2596, S5 shipped 0.1473; stacked - S5 shipped 0.3948 [0.3492, 0.4402].

Exported predict/rerank_model_combined3_regroup_top300_glacier2.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (resample, trained on at weight share 0.2 (query weight 0.5)) out of fold, class2 (n = 682): stacked 0.3553 [0.3267, 0.3871], base 0.1432; stacked - base 0.2121 [0.1884, 0.2378].
