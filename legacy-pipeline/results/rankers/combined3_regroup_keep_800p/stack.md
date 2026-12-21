# Stacked test: frag2, glacier, analogue (combined3_regroup_keep_800p)

Code aa00eea-dirty; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 157.2 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 1619 molecules (1010 of them would-be 3), regrouped 220.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B; counts kept, and counts resampled from a tier-B candidate); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9174 [0.8946, 0.9367] | 0.8730 [0.8477, 0.8959] | 0.8736 [0.8483, 0.8957] |
| class2, would-be A | 379 | 0.8542 [0.8207, 0.8825] | 0.8024 [0.7678, 0.8356] | 0.7966 [0.7637, 0.8279] |
| class2, would-be B | 230 | 0.7884 [0.7400, 0.8316] | 0.6499 [0.6013, 0.7019] | 0.6949 [0.6437, 0.7431] |
| class2, regrouped, counts kept | 220 | 0.5270 [0.4690, 0.5818] | 0.2868 [0.2411, 0.3343] | 0.1846 [0.1513, 0.2185] |
| class2, regrouped, counts resampled | 220 | 0.4678 [0.4114, 0.5195] | 0.2005 [0.1652, 0.2356] | 0.1495 [0.1204, 0.1793] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped, counts kept | class2, regrouped, counts resampled |
|---|---|---|---|---|---|
| stacked - base | +0.0443 [+0.0232, +0.0651] | +0.0518 [+0.0278, +0.0757] | +0.1385 [+0.0937, +0.1811] | +0.2402 [+0.2008, +0.2811] | +0.2673 [+0.2250, +0.3115] |
| stacked - S5 shipped | +0.0438 [+0.0235, +0.0651] | +0.0576 [+0.0326, +0.0817] | +0.0935 [+0.0499, +0.1358] | +0.3423 [+0.2997, +0.3892] | +0.3183 [+0.2746, +0.3639] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped, counts kept (n) | class2, regrouped, counts resampled (n) |
|---|---|---|---|---|---|
| stacked - base | 0.0419 (485) | 0.0479 (379) | 0.0874 (230) | 0.0803 (220) | 0.0865 (220) |
| stacked - S5 shipped | 0.0416 (485) | 0.0491 (379) | 0.0859 (230) | 0.0895 (220) | 0.0893 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]; the regrouped term is the mean of the two regrouped tables (the headline), then each table alone:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base (mean of the two) | +0.0229 [+0.0146, +0.0320] | +0.0483 [+0.0384, +0.0585] | +0.0737 [+0.0620, +0.0863] | +0.0991 [+0.0847, +0.1153] |
| stacked - S5 shipped (mean of the two) | +0.0244 [+0.0167, +0.0336] | +0.0575 [+0.0476, +0.0676] | +0.0905 [+0.0779, +0.1040] | +0.1235 [+0.1072, +0.1401] |
| stacked - base (counts kept) | +0.0229 [+0.0146, +0.0320] | +0.0470 [+0.0368, +0.0571] | +0.0710 [+0.0590, +0.0838] | +0.0950 [+0.0793, +0.1114] |
| stacked - S5 shipped (counts kept) | +0.0244 [+0.0167, +0.0336] | +0.0587 [+0.0488, +0.0688] | +0.0929 [+0.0800, +0.1063] | +0.1272 [+0.1098, +0.1439] |
| stacked - base (counts resampled) | +0.0229 [+0.0146, +0.0320] | +0.0497 [+0.0399, +0.0601] | +0.0764 [+0.0640, +0.0892] | +0.1031 [+0.0877, +0.1192] |
| stacked - S5 shipped (counts resampled) | +0.0244 [+0.0167, +0.0336] | +0.0563 [+0.0468, +0.0665] | +0.0881 [+0.0759, +0.1017] | +0.1199 [+0.1038, +0.1368] |

Tier 2 out of fold (20/40/40 mix): base 0.4224, stacked 0.4543; stacked - base {'n': 699, 'difference': 0.0318, 'ci95': [0.0215, 0.0417], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.6325 | 0.6263 | 0.6148 | 0.3724 |
| base | 0.5346 | 0.5312 | 0.5136 | 0.3123 |
| S5 shipped | 0.5495 | 0.5466 | 0.5317 | 0.3226 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0979 [+0.0830, +0.1128] | +0.1012 [+0.0869, +0.1173] | +0.0600 [+0.0518, +0.0689] |
| stacked - S5 shipped | +0.0829 [+0.0679, +0.0985] | +0.0831 [+0.0690, +0.0985] | +0.0498 [+0.0414, +0.0588] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.5174 | 0.4835 | 0.0338 [0.0211, 0.0462] | 0.8542 | 0.7966 |
| would-be B | 230 | 0.4816 | 0.4315 | 0.0501 [0.027, 0.0748] | 0.7884 | 0.6949 |
| np slice | 14 | 0.4298 | 0.4429 | -0.0131 [-0.0619, 0.0321] | 0.7143 | 0.7738 |

Regrouped would-be-B, counts kept (class2, n = 220): stacked 0.527, base 0.2868, S5 shipped 0.1846; stacked - S5 shipped 0.3423 [0.2997, 0.3892].

Regrouped would-be-B, counts resampled (class2, n = 220): stacked 0.4678, base 0.2005, S5 shipped 0.1495; stacked - S5 shipped 0.3183 [0.2746, 0.3639].

Exported predict/rerank_model_combined3_regroup_keep_800p.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (keep, trained on at weight share 0.2 (query weight 0.5)) out of fold, class2 (n = 682): stacked 0.6565 [0.6242, 0.6891], base 0.6313; stacked - base 0.0252 [0.0056, 0.044].
