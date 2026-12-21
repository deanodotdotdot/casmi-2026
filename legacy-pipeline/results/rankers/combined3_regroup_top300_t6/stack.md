# Stacked test: frag2, glacier, analogue (combined3_regroup_top300_t6)

Code 9b025ff-dirty; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 609.3 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 1619 molecules (1010 of them would-be 3), regrouped 220.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B; counts kept, and counts resampled from a tier-B candidate); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9195 [0.8976, 0.9387] | 0.8920 [0.8667, 0.9131] | 0.8736 [0.8484, 0.8956] |
| class2, would-be A | 379 | 0.8373 [0.8039, 0.8674] | 0.7826 [0.7480, 0.8157] | 0.7969 [0.7640, 0.8281] |
| class2, would-be B | 230 | 0.7792 [0.7299, 0.8225] | 0.6749 [0.6258, 0.7236] | 0.6953 [0.6437, 0.7432] |
| class2, regrouped, counts kept | 220 | 0.5767 [0.5240, 0.6259] | 0.2965 [0.2502, 0.3435] | 0.1840 [0.1509, 0.2179] |
| class2, regrouped, counts resampled | 220 | 0.5400 [0.4851, 0.5900] | 0.2596 [0.2185, 0.3011] | 0.1473 [0.1182, 0.1778] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped, counts kept | class2, regrouped, counts resampled |
|---|---|---|---|---|---|
| stacked - base | +0.0275 [+0.0106, +0.0462] | +0.0547 [+0.0290, +0.0821] | +0.1042 [+0.0674, +0.1458] | +0.2803 [+0.2367, +0.3262] | +0.2804 [+0.2385, +0.3245] |
| stacked - S5 shipped | +0.0459 [+0.0273, +0.0659] | +0.0403 [+0.0139, +0.0659] | +0.0839 [+0.0449, +0.1248] | +0.3928 [+0.3491, +0.4388] | +0.3927 [+0.3489, +0.4369] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped, counts kept (n) | class2, regrouped, counts resampled (n) |
|---|---|---|---|---|---|
| stacked - base | 0.0356 (485) | 0.0531 (379) | 0.0784 (230) | 0.0895 (220) | 0.0860 (220) |
| stacked - S5 shipped | 0.0386 (485) | 0.0520 (379) | 0.0799 (230) | 0.0897 (220) | 0.0880 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]; the regrouped term is the mean of the two regrouped tables (the headline), then each table alone:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base (mean of the two) | +0.0205 [+0.0121, +0.0292] | +0.0486 [+0.0391, +0.0588] | +0.0766 [+0.0648, +0.0889] | +0.1046 [+0.0895, +0.1206] |
| stacked - S5 shipped (mean of the two) | +0.0200 [+0.0113, +0.0291] | +0.0593 [+0.0488, +0.0695] | +0.0986 [+0.0852, +0.1114] | +0.1378 [+0.1206, +0.1537] |
| stacked - base (counts kept) | +0.0205 [+0.0121, +0.0292] | +0.0486 [+0.0388, +0.0589] | +0.0766 [+0.0645, +0.0898] | +0.1046 [+0.0890, +0.1208] |
| stacked - S5 shipped (counts kept) | +0.0200 [+0.0113, +0.0291] | +0.0593 [+0.0489, +0.0697] | +0.0986 [+0.0846, +0.1119] | +0.1378 [+0.1204, +0.1544] |
| stacked - base (counts resampled) | +0.0205 [+0.0121, +0.0292] | +0.0486 [+0.0390, +0.0587] | +0.0766 [+0.0645, +0.0890] | +0.1047 [+0.0888, +0.1206] |
| stacked - S5 shipped (counts resampled) | +0.0200 [+0.0113, +0.0291] | +0.0593 [+0.0491, +0.0692] | +0.0986 [+0.0852, +0.1111] | +0.1378 [+0.1210, +0.1537] |

Tier 2 out of fold (20/40/40 mix): base 0.4178, stacked 0.4565; stacked - base {'n': 699, 'difference': 0.0387, 'ci95': [0.0266, 0.049], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.6355 | 0.6301 | 0.6152 | 0.3732 |
| base | 0.5398 | 0.5357 | 0.5127 | 0.313 |
| S5 shipped | 0.5494 | 0.5465 | 0.5316 | 0.3225 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0957 [+0.0820, +0.1097] | +0.1025 [+0.0880, +0.1180] | +0.0601 [+0.0520, +0.0688] |
| stacked - S5 shipped | +0.0862 [+0.0721, +0.1010] | +0.0836 [+0.0690, +0.0989] | +0.0507 [+0.0427, +0.0594] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.5111 | 0.4837 | 0.0273 [0.0143, 0.0408] | 0.8373 | 0.7969 |
| would-be B | 230 | 0.4764 | 0.4316 | 0.0448 [0.0225, 0.0675] | 0.7792 | 0.6953 |
| np slice | 14 | 0.451 | 0.4452 | 0.0058 [-0.0691, 0.0864] | 0.7286 | 0.7778 |

Regrouped would-be-B, counts kept (class2, n = 220): stacked 0.5767, base 0.2965, S5 shipped 0.184; stacked - S5 shipped 0.3928 [0.3491, 0.4388].

Regrouped would-be-B, counts resampled (class2, n = 220): stacked 0.54, base 0.2596, S5 shipped 0.1473; stacked - S5 shipped 0.3927 [0.3489, 0.4369].

Exported predict/rerank_model_combined3_regroup_top300_t6.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (resample, trained on at weight share 0.2 (query weight 0.5)) out of fold, class2 (n = 682): stacked 0.3509 [0.3238, 0.3815], base 0.1432; stacked - base 0.2077 [0.1855, 0.2328].
