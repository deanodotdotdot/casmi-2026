# Stacked test: frag2, glacier, analogue, poolstruct, isdb (combined3_regroup_top300_poolstruct_isdb)

Code df2baf0; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 526.6 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 1619 molecules (1010 of them would-be 3), regrouped 220.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B; counts kept, and counts resampled from a tier-B candidate); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9120 [0.8894, 0.9316] | 0.8920 [0.8667, 0.9131] | 0.8736 [0.8484, 0.8956] |
| class2, would-be A | 379 | 0.8523 [0.8179, 0.8815] | 0.7826 [0.7480, 0.8157] | 0.7969 [0.7640, 0.8281] |
| class2, would-be B | 230 | 0.7539 [0.7043, 0.7991] | 0.6749 [0.6258, 0.7236] | 0.6953 [0.6437, 0.7432] |
| class2, regrouped, counts kept | 220 | 0.6107 [0.5564, 0.6657] | 0.2965 [0.2502, 0.3435] | 0.1840 [0.1509, 0.2179] |
| class2, regrouped, counts resampled | 220 | 0.5882 [0.5320, 0.6418] | 0.2596 [0.2185, 0.3011] | 0.1473 [0.1182, 0.1778] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped, counts kept | class2, regrouped, counts resampled |
|---|---|---|---|---|---|
| stacked - base | +0.0200 [+0.0024, +0.0391] | +0.0697 [+0.0412, +0.0972] | +0.0790 [+0.0384, +0.1254] | +0.3142 [+0.2692, +0.3628] | +0.3286 [+0.2857, +0.3779] |
| stacked - S5 shipped | +0.0384 [+0.0186, +0.0584] | +0.0553 [+0.0287, +0.0809] | +0.0586 [+0.0176, +0.1018] | +0.4267 [+0.3812, +0.4772] | +0.4410 [+0.3963, +0.4920] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped, counts kept (n) | class2, regrouped, counts resampled (n) |
|---|---|---|---|---|---|
| stacked - base | 0.0367 (485) | 0.0560 (379) | 0.0870 (230) | 0.0936 (220) | 0.0922 (220) |
| stacked - S5 shipped | 0.0398 (485) | 0.0522 (379) | 0.0842 (230) | 0.0960 (220) | 0.0957 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]; the regrouped term is the mean of the two regrouped tables (the headline), then each table alone:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base (mean of the two) | +0.0233 [+0.0139, +0.0336] | +0.0555 [+0.0453, +0.0665] | +0.0876 [+0.0748, +0.1014] | +0.1197 [+0.1037, +0.1368] |
| stacked - S5 shipped (mean of the two) | +0.0228 [+0.0136, +0.0319] | +0.0662 [+0.0553, +0.0763] | +0.1096 [+0.0956, +0.1225] | +0.1529 [+0.1362, +0.1694] |
| stacked - base (counts kept) | +0.0233 [+0.0139, +0.0336] | +0.0547 [+0.0446, +0.0658] | +0.0861 [+0.0733, +0.1003] | +0.1176 [+0.1008, +0.1352] |
| stacked - S5 shipped (counts kept) | +0.0228 [+0.0136, +0.0319] | +0.0655 [+0.0547, +0.0760] | +0.1081 [+0.0940, +0.1216] | +0.1508 [+0.1328, +0.1677] |
| stacked - base (counts resampled) | +0.0233 [+0.0139, +0.0336] | +0.0562 [+0.0459, +0.0671] | +0.0890 [+0.0759, +0.1031] | +0.1219 [+0.1057, +0.1394] |
| stacked - S5 shipped (counts resampled) | +0.0228 [+0.0136, +0.0319] | +0.0669 [+0.0562, +0.0769] | +0.1110 [+0.0973, +0.1242] | +0.1551 [+0.1381, +0.1720] |

Tier 2 out of fold (20/40/40 mix): base 0.4178, stacked 0.4544; stacked - base {'n': 699, 'difference': 0.0366, 'ci95': [0.0246, 0.047], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.6278 | 0.6214 | 0.6081 | 0.3688 |
| base | 0.5398 | 0.5357 | 0.5127 | 0.313 |
| S5 shipped | 0.5494 | 0.5465 | 0.5316 | 0.3225 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0880 [+0.0743, +0.1027] | +0.0954 [+0.0809, +0.1107] | +0.0558 [+0.0481, +0.0643] |
| stacked - S5 shipped | +0.0784 [+0.0648, +0.0933] | +0.0765 [+0.0616, +0.0913] | +0.0463 [+0.0380, +0.0549] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.5162 | 0.4837 | 0.0325 [0.0186, 0.0464] | 0.8523 | 0.7969 |
| would-be B | 230 | 0.4644 | 0.4316 | 0.0328 [0.0107, 0.0559] | 0.7539 | 0.6953 |
| np slice | 14 | 0.4476 | 0.4452 | 0.0025 [-0.0535, 0.056] | 0.756 | 0.7778 |

Regrouped would-be-B, counts kept (class2, n = 220): stacked 0.6107, base 0.2965, S5 shipped 0.184; stacked - S5 shipped 0.4267 [0.3812, 0.4772].

Regrouped would-be-B, counts resampled (class2, n = 220): stacked 0.5882, base 0.2596, S5 shipped 0.1473; stacked - S5 shipped 0.441 [0.3963, 0.492].

Exported predict/rerank_model_combined3_regroup_top300_poolstruct_isdb.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (resample, trained on at weight share 0.2 (query weight 0.5)) out of fold, class2 (n = 682): stacked 0.3753 [0.3477, 0.4081], base 0.1432; stacked - base 0.2321 [0.2084, 0.2588].
