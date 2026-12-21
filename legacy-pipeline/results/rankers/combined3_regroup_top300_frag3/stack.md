# Stacked test: frag2, glacier, analogue, frag3 (combined3_regroup_top300_frag3)

Code 9b025ff-dirty; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 615.8 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 1619 molecules (1010 of them would-be 3), regrouped 220.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B; counts kept, and counts resampled from a tier-B candidate); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9117 [0.8892, 0.9311] | 0.8920 [0.8667, 0.9131] | 0.8736 [0.8484, 0.8956] |
| class2, would-be A | 379 | 0.8264 [0.7917, 0.8577] | 0.7826 [0.7480, 0.8157] | 0.7969 [0.7640, 0.8281] |
| class2, would-be B | 230 | 0.7694 [0.7215, 0.8142] | 0.6749 [0.6258, 0.7236] | 0.6953 [0.6437, 0.7432] |
| class2, regrouped, counts kept | 220 | 0.5904 [0.5363, 0.6408] | 0.2965 [0.2502, 0.3435] | 0.1840 [0.1509, 0.2179] |
| class2, regrouped, counts resampled | 220 | 0.5629 [0.5077, 0.6164] | 0.2596 [0.2185, 0.3011] | 0.1473 [0.1182, 0.1778] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped, counts kept | class2, regrouped, counts resampled |
|---|---|---|---|---|---|
| stacked - base | +0.0197 [+0.0005, +0.0397] | +0.0438 [+0.0161, +0.0728] | +0.0944 [+0.0581, +0.1375] | +0.2940 [+0.2515, +0.3398] | +0.3033 [+0.2599, +0.3503] |
| stacked - S5 shipped | +0.0381 [+0.0187, +0.0592] | +0.0294 [+0.0017, +0.0582] | +0.0741 [+0.0370, +0.1152] | +0.4065 [+0.3603, +0.4544] | +0.4156 [+0.3692, +0.4641] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped, counts kept (n) | class2, regrouped, counts resampled (n) |
|---|---|---|---|---|---|
| stacked - base | 0.0392 (485) | 0.0567 (379) | 0.0794 (230) | 0.0883 (220) | 0.0904 (220) |
| stacked - S5 shipped | 0.0405 (485) | 0.0565 (379) | 0.0782 (230) | 0.0941 (220) | 0.0949 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]; the regrouped term is the mean of the two regrouped tables (the headline), then each table alone:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base (mean of the two) | +0.0160 [+0.0072, +0.0260] | +0.0459 [+0.0362, +0.0570] | +0.0757 [+0.0637, +0.0899] | +0.1056 [+0.0901, +0.1236] |
| stacked - S5 shipped (mean of the two) | +0.0155 [+0.0067, +0.0254] | +0.0566 [+0.0464, +0.0674] | +0.0977 [+0.0847, +0.1112] | +0.1388 [+0.1223, +0.1553] |
| stacked - base (counts kept) | +0.0160 [+0.0072, +0.0260] | +0.0454 [+0.0360, +0.0564] | +0.0748 [+0.0630, +0.0890] | +0.1042 [+0.0882, +0.1220] |
| stacked - S5 shipped (counts kept) | +0.0155 [+0.0067, +0.0254] | +0.0561 [+0.0460, +0.0672] | +0.0968 [+0.0840, +0.1110] | +0.1374 [+0.1208, +0.1548] |
| stacked - base (counts resampled) | +0.0160 [+0.0072, +0.0260] | +0.0463 [+0.0365, +0.0573] | +0.0767 [+0.0643, +0.0907] | +0.1070 [+0.0911, +0.1252] |
| stacked - S5 shipped (counts resampled) | +0.0155 [+0.0067, +0.0254] | +0.0570 [+0.0468, +0.0677] | +0.0986 [+0.0852, +0.1118] | +0.1402 [+0.1238, +0.1570] |

Tier 2 out of fold (20/40/40 mix): base 0.4178, stacked 0.4567; stacked - base {'n': 699, 'difference': 0.0389, 'ci95': [0.0272, 0.0496], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.6288 | 0.6252 | 0.6092 | 0.3694 |
| base | 0.5398 | 0.5357 | 0.5127 | 0.313 |
| S5 shipped | 0.5494 | 0.5465 | 0.5316 | 0.3225 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0891 [+0.0746, +0.1031] | +0.0965 [+0.0813, +0.1113] | +0.0564 [+0.0480, +0.0647] |
| stacked - S5 shipped | +0.0795 [+0.0648, +0.0946] | +0.0776 [+0.0631, +0.0929] | +0.0469 [+0.0384, +0.0555] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.5035 | 0.4837 | 0.0198 [0.0058, 0.0344] | 0.8264 | 0.7969 |
| would-be B | 230 | 0.4709 | 0.4316 | 0.0393 [0.0182, 0.0626] | 0.7694 | 0.6953 |
| np slice | 14 | 0.4581 | 0.4452 | 0.0129 [-0.0571, 0.0916] | 0.7643 | 0.7778 |

Regrouped would-be-B, counts kept (class2, n = 220): stacked 0.5904, base 0.2965, S5 shipped 0.184; stacked - S5 shipped 0.4065 [0.3603, 0.4544].

Regrouped would-be-B, counts resampled (class2, n = 220): stacked 0.5629, base 0.2596, S5 shipped 0.1473; stacked - S5 shipped 0.4156 [0.3692, 0.4641].

Exported predict/rerank_model_combined3_regroup_top300_frag3.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (resample, trained on at weight share 0.2 (query weight 0.5)) out of fold, class2 (n = 682): stacked 0.3408 [0.3135, 0.3712], base 0.1432; stacked - base 0.1976 [0.1744, 0.2221].
