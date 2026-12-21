# Stacked test: frag2, glacier, analogue, poolstruct (combined3_regroup_top300_poolstruct)

Code 7b2c674; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 455.0 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 1619 molecules (1010 of them would-be 3), regrouped 220.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B; counts kept, and counts resampled from a tier-B candidate); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9148 [0.8917, 0.9341] | 0.8920 [0.8667, 0.9131] | 0.8736 [0.8484, 0.8956] |
| class2, would-be A | 379 | 0.8470 [0.8154, 0.8770] | 0.7826 [0.7480, 0.8157] | 0.7969 [0.7640, 0.8281] |
| class2, would-be B | 230 | 0.7589 [0.7111, 0.8043] | 0.6749 [0.6258, 0.7236] | 0.6953 [0.6437, 0.7432] |
| class2, regrouped, counts kept | 220 | 0.6052 [0.5517, 0.6567] | 0.2965 [0.2502, 0.3435] | 0.1840 [0.1509, 0.2179] |
| class2, regrouped, counts resampled | 220 | 0.5817 [0.5269, 0.6353] | 0.2596 [0.2185, 0.3011] | 0.1473 [0.1182, 0.1778] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped, counts kept | class2, regrouped, counts resampled |
|---|---|---|---|---|---|
| stacked - base | +0.0229 [+0.0052, +0.0434] | +0.0644 [+0.0373, +0.0913] | +0.0840 [+0.0421, +0.1325] | +0.3087 [+0.2638, +0.3559] | +0.3221 [+0.2756, +0.3694] |
| stacked - S5 shipped | +0.0413 [+0.0217, +0.0617] | +0.0500 [+0.0242, +0.0760] | +0.0636 [+0.0209, +0.1092] | +0.4212 [+0.3733, +0.4691] | +0.4344 [+0.3885, +0.4800] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped, counts kept (n) | class2, regrouped, counts resampled (n) |
|---|---|---|---|---|---|
| stacked - base | 0.0382 (485) | 0.0540 (379) | 0.0904 (230) | 0.0921 (220) | 0.0938 (220) |
| stacked - S5 shipped | 0.0400 (485) | 0.0518 (379) | 0.0883 (230) | 0.0958 (220) | 0.0915 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]; the regrouped term is the mean of the two regrouped tables (the headline), then each table alone:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base (mean of the two) | +0.0224 [+0.0134, +0.0318] | +0.0539 [+0.0438, +0.0645] | +0.0855 [+0.0728, +0.0986] | +0.1170 [+0.1010, +0.1339] |
| stacked - S5 shipped (mean of the two) | +0.0218 [+0.0128, +0.0310] | +0.0646 [+0.0539, +0.0750] | +0.1074 [+0.0939, +0.1204] | +0.1502 [+0.1336, +0.1669] |
| stacked - base (counts kept) | +0.0224 [+0.0134, +0.0318] | +0.0532 [+0.0429, +0.0642] | +0.0841 [+0.0716, +0.0975] | +0.1150 [+0.0982, +0.1324] |
| stacked - S5 shipped (counts kept) | +0.0218 [+0.0128, +0.0310] | +0.0640 [+0.0532, +0.0743] | +0.1061 [+0.0923, +0.1195] | +0.1482 [+0.1304, +0.1656] |
| stacked - base (counts resampled) | +0.0224 [+0.0134, +0.0318] | +0.0546 [+0.0445, +0.0649] | +0.0868 [+0.0741, +0.1000] | +0.1190 [+0.1024, +0.1360] |
| stacked - S5 shipped (counts resampled) | +0.0218 [+0.0128, +0.0310] | +0.0653 [+0.0546, +0.0755] | +0.1087 [+0.0948, +0.1218] | +0.1522 [+0.1354, +0.1693] |

Tier 2 out of fold (20/40/40 mix): base 0.4178, stacked 0.454; stacked - base {'n': 699, 'difference': 0.0362, 'ci95': [0.0243, 0.0463], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.6263 | 0.6209 | 0.6073 | 0.3682 |
| base | 0.5398 | 0.5357 | 0.5127 | 0.313 |
| S5 shipped | 0.5494 | 0.5465 | 0.5316 | 0.3225 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0865 [+0.0723, +0.1006] | +0.0946 [+0.0799, +0.1100] | +0.0552 [+0.0469, +0.0635] |
| stacked - S5 shipped | +0.0769 [+0.0630, +0.0913] | +0.0757 [+0.0609, +0.0910] | +0.0457 [+0.0374, +0.0542] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.5149 | 0.4837 | 0.0312 [0.0185, 0.0446] | 0.847 | 0.7969 |
| would-be B | 230 | 0.4661 | 0.4316 | 0.0345 [0.0107, 0.0591] | 0.7589 | 0.6953 |
| np slice | 14 | 0.4498 | 0.4452 | 0.0046 [-0.0703, 0.0854] | 0.7286 | 0.7778 |

Regrouped would-be-B, counts kept (class2, n = 220): stacked 0.6052, base 0.2965, S5 shipped 0.184; stacked - S5 shipped 0.4212 [0.3733, 0.4691].

Regrouped would-be-B, counts resampled (class2, n = 220): stacked 0.5817, base 0.2596, S5 shipped 0.1473; stacked - S5 shipped 0.4344 [0.3885, 0.48].

Exported predict/rerank_model_combined3_regroup_top300_poolstruct.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (resample, trained on at weight share 0.2 (query weight 0.5)) out of fold, class2 (n = 682): stacked 0.379 [0.3508, 0.4102], base 0.1432; stacked - base 0.2358 [0.2112, 0.2616].
