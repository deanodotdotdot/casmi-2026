# Stacked test: frag2, glacier, analogue, iceberg (combined3_regroup_top300_iceberg)

Code eca14ff-dirty; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 669.0 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 1619 molecules (1010 of them would-be 3), regrouped 220.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B; counts kept, and counts resampled from a tier-B candidate); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9147 [0.8924, 0.9334] | 0.8920 [0.8667, 0.9131] | 0.8736 [0.8484, 0.8956] |
| class2, would-be A | 379 | 0.8221 [0.7855, 0.8541] | 0.7826 [0.7480, 0.8157] | 0.7969 [0.7640, 0.8281] |
| class2, would-be B | 230 | 0.7674 [0.7199, 0.8143] | 0.6749 [0.6258, 0.7236] | 0.6953 [0.6437, 0.7432] |
| class2, regrouped, counts kept | 220 | 0.5914 [0.5356, 0.6417] | 0.2965 [0.2502, 0.3435] | 0.1840 [0.1509, 0.2179] |
| class2, regrouped, counts resampled | 220 | 0.5676 [0.5107, 0.6200] | 0.2596 [0.2185, 0.3011] | 0.1473 [0.1182, 0.1778] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped, counts kept | class2, regrouped, counts resampled |
|---|---|---|---|---|---|
| stacked - base | +0.0227 [+0.0057, +0.0428] | +0.0395 [+0.0138, +0.0656] | +0.0925 [+0.0539, +0.1371] | +0.2949 [+0.2486, +0.3418] | +0.3080 [+0.2588, +0.3576] |
| stacked - S5 shipped | +0.0411 [+0.0220, +0.0624] | +0.0252 [-0.0006, +0.0522] | +0.0721 [+0.0303, +0.1164] | +0.4075 [+0.3603, +0.4589] | +0.4204 [+0.3694, +0.4701] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped, counts kept (n) | class2, regrouped, counts resampled (n) |
|---|---|---|---|---|---|
| stacked - base | 0.0371 (485) | 0.0518 (379) | 0.0832 (230) | 0.0932 (220) | 0.0988 (220) |
| stacked - S5 shipped | 0.0404 (485) | 0.0528 (379) | 0.0861 (230) | 0.0986 (220) | 0.1007 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]; the regrouped term is the mean of the two regrouped tables (the headline), then each table alone:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base (mean of the two) | +0.0154 [+0.0065, +0.0252] | +0.0455 [+0.0356, +0.0562] | +0.0757 [+0.0630, +0.0890] | +0.1058 [+0.0891, +0.1232] |
| stacked - S5 shipped (mean of the two) | +0.0149 [+0.0057, +0.0236] | +0.0563 [+0.0460, +0.0667] | +0.0976 [+0.0847, +0.1110] | +0.1390 [+0.1217, +0.1566] |
| stacked - base (counts kept) | +0.0154 [+0.0065, +0.0252] | +0.0449 [+0.0347, +0.0555] | +0.0744 [+0.0614, +0.0884] | +0.1039 [+0.0866, +0.1219] |
| stacked - S5 shipped (counts kept) | +0.0149 [+0.0057, +0.0236] | +0.0556 [+0.0452, +0.0663] | +0.0964 [+0.0830, +0.1099] | +0.1371 [+0.1195, +0.1546] |
| stacked - base (counts resampled) | +0.0154 [+0.0065, +0.0252] | +0.0462 [+0.0365, +0.0567] | +0.0770 [+0.0643, +0.0909] | +0.1078 [+0.0917, +0.1250] |
| stacked - S5 shipped (counts resampled) | +0.0149 [+0.0057, +0.0236] | +0.0569 [+0.0469, +0.0672] | +0.0989 [+0.0857, +0.1124] | +0.1410 [+0.1241, +0.1586] |

Tier 2 out of fold (20/40/40 mix): base 0.4178, stacked 0.4539; stacked - base {'n': 699, 'difference': 0.0361, 'ci95': [0.0243, 0.0464], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.6318 | 0.6264 | 0.6092 | 0.37 |
| base | 0.5398 | 0.5357 | 0.5127 | 0.313 |
| S5 shipped | 0.5494 | 0.5465 | 0.5316 | 0.3225 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0920 [+0.0776, +0.1069] | +0.0965 [+0.0820, +0.1118] | +0.0570 [+0.0488, +0.0656] |
| stacked - S5 shipped | +0.0824 [+0.0676, +0.0977] | +0.0776 [+0.0616, +0.0938] | +0.0475 [+0.0387, +0.0565] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.5031 | 0.4837 | 0.0194 [0.0064, 0.0331] | 0.8221 | 0.7969 |
| would-be B | 230 | 0.4705 | 0.4316 | 0.0389 [0.0155, 0.064] | 0.7674 | 0.6953 |
| np slice | 14 | 0.4652 | 0.4452 | 0.0201 [-0.048, 0.0974] | 0.7643 | 0.7778 |

Regrouped would-be-B, counts kept (class2, n = 220): stacked 0.5914, base 0.2965, S5 shipped 0.184; stacked - S5 shipped 0.4075 [0.3603, 0.4589].

Regrouped would-be-B, counts resampled (class2, n = 220): stacked 0.5676, base 0.2596, S5 shipped 0.1473; stacked - S5 shipped 0.4204 [0.3694, 0.4701].

Exported predict/rerank_model_combined3_regroup_top300_iceberg.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (resample, trained on at weight share 0.2 (query weight 0.5)) out of fold, class2 (n = 682): stacked 0.3674 [0.3385, 0.3983], base 0.1432; stacked - base 0.2243 [0.1998, 0.2497].
