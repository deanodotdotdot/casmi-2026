# Stacked test: frag2, glacier, analogue, poolstruct (combined3_regroup_top300_poolstruct_grid)

Code b1d8682-dirty; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 867.4 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 1619 molecules (1010 of them would-be 3), regrouped 220.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B; counts kept, and counts resampled from a tier-B candidate); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9215 [0.8999, 0.9397] | 0.8872 [0.8609, 0.9087] | 0.8736 [0.8484, 0.8956] |
| class2, would-be A | 379 | 0.8417 [0.8092, 0.8718] | 0.7772 [0.7415, 0.8111] | 0.7969 [0.7640, 0.8281] |
| class2, would-be B | 230 | 0.7703 [0.7230, 0.8120] | 0.6710 [0.6186, 0.7198] | 0.6953 [0.6437, 0.7432] |
| class2, regrouped, counts kept | 220 | 0.6084 [0.5551, 0.6612] | 0.3096 [0.2601, 0.3565] | 0.1840 [0.1509, 0.2179] |
| class2, regrouped, counts resampled | 220 | 0.5607 [0.5068, 0.6142] | 0.2644 [0.2216, 0.3061] | 0.1473 [0.1182, 0.1778] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped, counts kept | class2, regrouped, counts resampled |
|---|---|---|---|---|---|
| stacked - base | +0.0342 [+0.0154, +0.0542] | +0.0645 [+0.0391, +0.0916] | +0.0993 [+0.0595, +0.1416] | +0.2988 [+0.2536, +0.3473] | +0.2963 [+0.2507, +0.3441] |
| stacked - S5 shipped | +0.0479 [+0.0284, +0.0681] | +0.0448 [+0.0205, +0.0692] | +0.0750 [+0.0309, +0.1201] | +0.4244 [+0.3781, +0.4715] | +0.4134 [+0.3666, +0.4612] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped, counts kept (n) | class2, regrouped, counts resampled (n) |
|---|---|---|---|---|---|
| stacked - base | 0.0388 (485) | 0.0525 (379) | 0.0821 (230) | 0.0937 (220) | 0.0934 (220) |
| stacked - S5 shipped | 0.0397 (485) | 0.0487 (379) | 0.0892 (230) | 0.0934 (220) | 0.0946 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]; the regrouped term is the mean of the two regrouped tables (the headline), then each table alone:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base (mean of the two) | +0.0246 [+0.0164, +0.0334] | +0.0543 [+0.0448, +0.0644] | +0.0841 [+0.0715, +0.0970] | +0.1138 [+0.0973, +0.1303] |
| stacked - S5 shipped (mean of the two) | +0.0216 [+0.0126, +0.0300] | +0.0635 [+0.0532, +0.0734] | +0.1054 [+0.0922, +0.1187] | +0.1473 [+0.1304, +0.1639] |
| stacked - base (counts kept) | +0.0246 [+0.0164, +0.0334] | +0.0544 [+0.0448, +0.0651] | +0.0843 [+0.0716, +0.0977] | +0.1142 [+0.0977, +0.1317] |
| stacked - S5 shipped (counts kept) | +0.0216 [+0.0126, +0.0300] | +0.0641 [+0.0536, +0.0742] | +0.1065 [+0.0931, +0.1201] | +0.1490 [+0.1310, +0.1663] |
| stacked - base (counts resampled) | +0.0246 [+0.0164, +0.0334] | +0.0542 [+0.0448, +0.0639] | +0.0838 [+0.0714, +0.0965] | +0.1135 [+0.0975, +0.1302] |
| stacked - S5 shipped (counts resampled) | +0.0216 [+0.0126, +0.0300] | +0.0630 [+0.0527, +0.0724] | +0.1043 [+0.0914, +0.1169] | +0.1457 [+0.1295, +0.1620] |

Tier 2 out of fold (20/40/40 mix): base 0.419, stacked 0.4581; stacked - base {'n': 699, 'difference': 0.0391, 'ci95': [0.0278, 0.05], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.635 | 0.6275 | 0.6115 | 0.3716 |
| base | 0.5369 | 0.5339 | 0.5095 | 0.3112 |
| S5 shipped | 0.5494 | 0.5465 | 0.5316 | 0.3225 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0981 [+0.0838, +0.1135] | +0.1020 [+0.0881, +0.1175] | +0.0604 [+0.0525, +0.0694] |
| stacked - S5 shipped | +0.0857 [+0.0720, +0.1005] | +0.0799 [+0.0658, +0.0957] | +0.0491 [+0.0412, +0.0579] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.5131 | 0.4837 | 0.0294 [0.0172, 0.0418] | 0.8417 | 0.7969 |
| would-be B | 230 | 0.4743 | 0.4316 | 0.0427 [0.0192, 0.0674] | 0.7703 | 0.6953 |
| np slice | 14 | 0.4667 | 0.4452 | 0.0215 [-0.0476, 0.1002] | 0.7679 | 0.7778 |

Regrouped would-be-B, counts kept (class2, n = 220): stacked 0.6084, base 0.3096, S5 shipped 0.184; stacked - S5 shipped 0.4244 [0.3781, 0.4715].

Regrouped would-be-B, counts resampled (class2, n = 220): stacked 0.5607, base 0.2644, S5 shipped 0.1473; stacked - S5 shipped 0.4134 [0.3666, 0.4612].

Exported predict/rerank_model_combined3_regroup_top300_poolstruct_grid.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (resample, trained on at weight share 0.2 (query weight 0.5)) out of fold, class2 (n = 682): stacked 0.3737 [0.3452, 0.4064], base 0.1488; stacked - base 0.2249 [0.2005, 0.2501].
