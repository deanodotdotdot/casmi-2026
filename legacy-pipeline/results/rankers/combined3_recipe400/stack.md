# Stacked test: frag2, glacier, analogue (combined3_recipe400)

Code aff57f9; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 64.6 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 1619 molecules (1010 of them would-be 3), regrouped 220.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B; counts kept, and counts resampled from a tier-B candidate); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9249 [0.9047, 0.9428] | 0.8723 [0.8454, 0.8952] | 0.8736 [0.8483, 0.8957] |
| class2, would-be A | 379 | 0.8513 [0.8179, 0.8805] | 0.7897 [0.7556, 0.8218] | 0.7966 [0.7637, 0.8279] |
| class2, would-be B | 230 | 0.8144 [0.7666, 0.8529] | 0.6596 [0.6117, 0.7096] | 0.6949 [0.6437, 0.7431] |
| class2, regrouped, counts kept | 220 | 0.3901 [0.3378, 0.4443] | 0.1637 [0.1335, 0.1960] | 0.1846 [0.1513, 0.2185] |
| class2, regrouped, counts resampled | 220 | 0.3350 [0.2857, 0.3821] | 0.1351 [0.1071, 0.1629] | 0.1495 [0.1204, 0.1793] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped, counts kept | class2, regrouped, counts resampled |
|---|---|---|---|---|---|
| stacked - base | +0.0526 [+0.0339, +0.0712] | +0.0616 [+0.0390, +0.0872] | +0.1548 [+0.1158, +0.1913] | +0.2264 [+0.1909, +0.2653] | +0.1999 [+0.1668, +0.2346] |
| stacked - S5 shipped | +0.0514 [+0.0337, +0.0712] | +0.0546 [+0.0317, +0.0793] | +0.1195 [+0.0834, +0.1566] | +0.2054 [+0.1698, +0.2437] | +0.1854 [+0.1514, +0.2188] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped, counts kept (n) | class2, regrouped, counts resampled (n) |
|---|---|---|---|---|---|
| stacked - base | 0.0373 (485) | 0.0482 (379) | 0.0755 (230) | 0.0744 (220) | 0.0678 (220) |
| stacked - S5 shipped | 0.0375 (485) | 0.0476 (379) | 0.0732 (230) | 0.0739 (220) | 0.0674 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]; the regrouped term is the mean of the two regrouped tables (the headline), then each table alone:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base (mean of the two) | +0.0272 [+0.0192, +0.0363] | +0.0485 [+0.0399, +0.0583] | +0.0698 [+0.0594, +0.0812] | +0.0912 [+0.0784, +0.1052] |
| stacked - S5 shipped (mean of the two) | +0.0251 [+0.0171, +0.0339] | +0.0446 [+0.0356, +0.0539] | +0.0641 [+0.0535, +0.0750] | +0.0837 [+0.0714, +0.0970] |
| stacked - base (counts kept) | +0.0272 [+0.0192, +0.0363] | +0.0499 [+0.0409, +0.0595] | +0.0725 [+0.0616, +0.0841] | +0.0951 [+0.0812, +0.1091] |
| stacked - S5 shipped (counts kept) | +0.0251 [+0.0171, +0.0339] | +0.0456 [+0.0366, +0.0553] | +0.0661 [+0.0554, +0.0773] | +0.0867 [+0.0740, +0.1004] |
| stacked - base (counts resampled) | +0.0272 [+0.0192, +0.0363] | +0.0472 [+0.0386, +0.0572] | +0.0672 [+0.0570, +0.0788] | +0.0872 [+0.0743, +0.1012] |
| stacked - S5 shipped (counts resampled) | +0.0251 [+0.0171, +0.0339] | +0.0436 [+0.0346, +0.0530] | +0.0621 [+0.0513, +0.0731] | +0.0807 [+0.0679, +0.0941] |

Tier 2 out of fold (20/40/40 mix): base 0.4202, stacked 0.4563; stacked - base {'n': 699, 'difference': 0.0362, 'ci95': [0.0256, 0.0453], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.6558 | 0.649 | 0.6373 | 0.3861 |
| base | 0.5451 | 0.5419 | 0.5237 | 0.3185 |
| S5 shipped | 0.5495 | 0.5466 | 0.5317 | 0.3226 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.1107 [+0.0966, +0.1246] | +0.1136 [+0.1002, +0.1282] | +0.0676 [+0.0597, +0.0761] |
| stacked - S5 shipped | +0.1063 [+0.0926, +0.1210] | +0.1056 [+0.0924, +0.1205] | +0.0635 [+0.0557, +0.0724] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.5163 | 0.4835 | 0.0328 [0.021, 0.0458] | 0.8513 | 0.7966 |
| would-be B | 230 | 0.4971 | 0.4315 | 0.0657 [0.046, 0.0867] | 0.8144 | 0.6949 |
| np slice | 14 | 0.4369 | 0.4429 | -0.006 [-0.0679, 0.062] | 0.75 | 0.7738 |

Regrouped would-be-B, counts kept (class2, n = 220): stacked 0.3901, base 0.1637, S5 shipped 0.1846; stacked - S5 shipped 0.2054 [0.1698, 0.2437].

Regrouped would-be-B, counts resampled (class2, n = 220): stacked 0.335, base 0.1351, S5 shipped 0.1495; stacked - S5 shipped 0.1854 [0.1514, 0.2188].
