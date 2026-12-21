# Stacked test: frag2, glacier, analogue (combined3_regroup_resample_800p)

Code aa00eea-dirty; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 184.8 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 1619 molecules (1010 of them would-be 3), regrouped 220.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B; counts kept, and counts resampled from a tier-B candidate); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9180 [0.8963, 0.9374] | 0.8766 [0.8503, 0.8989] | 0.8736 [0.8483, 0.8957] |
| class2, would-be A | 379 | 0.8375 [0.8054, 0.8675] | 0.7893 [0.7539, 0.8230] | 0.7966 [0.7637, 0.8279] |
| class2, would-be B | 230 | 0.7698 [0.7192, 0.8112] | 0.6625 [0.6133, 0.7120] | 0.6949 [0.6437, 0.7431] |
| class2, regrouped, counts kept | 220 | 0.5225 [0.4673, 0.5738] | 0.2806 [0.2333, 0.3237] | 0.1846 [0.1513, 0.2185] |
| class2, regrouped, counts resampled | 220 | 0.4856 [0.4298, 0.5374] | 0.2359 [0.1977, 0.2737] | 0.1495 [0.1204, 0.1793] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped, counts kept | class2, regrouped, counts resampled |
|---|---|---|---|---|---|
| stacked - base | +0.0414 [+0.0223, +0.0615] | +0.0483 [+0.0225, +0.0731] | +0.1072 [+0.0670, +0.1465] | +0.2419 [+0.1972, +0.2849] | +0.2497 [+0.2048, +0.2949] |
| stacked - S5 shipped | +0.0444 [+0.0260, +0.0641] | +0.0409 [+0.0170, +0.0660] | +0.0748 [+0.0360, +0.1143] | +0.3379 [+0.2943, +0.3843] | +0.3361 [+0.2908, +0.3826] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped, counts kept (n) | class2, regrouped, counts resampled (n) |
|---|---|---|---|---|---|
| stacked - base | 0.0392 (485) | 0.0506 (379) | 0.0795 (230) | 0.0877 (220) | 0.0901 (220) |
| stacked - S5 shipped | 0.0381 (485) | 0.0490 (379) | 0.0783 (230) | 0.0900 (220) | 0.0918 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]; the regrouped term is the mean of the two regrouped tables (the headline), then each table alone:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base (mean of the two) | +0.0214 [+0.0132, +0.0309] | +0.0460 [+0.0364, +0.0564] | +0.0705 [+0.0586, +0.0835] | +0.0951 [+0.0803, +0.1118] |
| stacked - S5 shipped (mean of the two) | +0.0199 [+0.0117, +0.0290] | +0.0536 [+0.0439, +0.0642] | +0.0873 [+0.0746, +0.1002] | +0.1210 [+0.1051, +0.1370] |
| stacked - base (counts kept) | +0.0214 [+0.0132, +0.0309] | +0.0456 [+0.0360, +0.0563] | +0.0698 [+0.0580, +0.0833] | +0.0940 [+0.0791, +0.1112] |
| stacked - S5 shipped (counts kept) | +0.0199 [+0.0117, +0.0290] | +0.0537 [+0.0439, +0.0642] | +0.0875 [+0.0746, +0.1010] | +0.1213 [+0.1047, +0.1379] |
| stacked - base (counts resampled) | +0.0214 [+0.0132, +0.0309] | +0.0464 [+0.0369, +0.0570] | +0.0713 [+0.0593, +0.0845] | +0.0963 [+0.0809, +0.1133] |
| stacked - S5 shipped (counts resampled) | +0.0199 [+0.0117, +0.0290] | +0.0535 [+0.0439, +0.0638] | +0.0871 [+0.0744, +0.1002] | +0.1207 [+0.1043, +0.1373] |

Tier 2 out of fold (20/40/40 mix): base 0.42, stacked 0.4505; stacked - base {'n': 699, 'difference': 0.0305, 'ci95': [0.0202, 0.0397], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.6334 | 0.6259 | 0.6087 | 0.3702 |
| base | 0.5401 | 0.5359 | 0.5168 | 0.3148 |
| S5 shipped | 0.5495 | 0.5466 | 0.5317 | 0.3226 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0933 [+0.0787, +0.1078] | +0.0919 [+0.0779, +0.1064] | +0.0554 [+0.0474, +0.0640] |
| stacked - S5 shipped | +0.0839 [+0.0697, +0.0988] | +0.0770 [+0.0625, +0.0921] | +0.0476 [+0.0396, +0.0562] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.5106 | 0.4835 | 0.027 [0.0145, 0.04] | 0.8375 | 0.7966 |
| would-be B | 230 | 0.4728 | 0.4315 | 0.0413 [0.0193, 0.0638] | 0.7698 | 0.6949 |
| np slice | 14 | 0.4571 | 0.4429 | 0.0143 [-0.0524, 0.0846] | 0.7857 | 0.7738 |

Regrouped would-be-B, counts kept (class2, n = 220): stacked 0.5225, base 0.2806, S5 shipped 0.1846; stacked - S5 shipped 0.3379 [0.2943, 0.3843].

Regrouped would-be-B, counts resampled (class2, n = 220): stacked 0.4856, base 0.2359, S5 shipped 0.1495; stacked - S5 shipped 0.3361 [0.2908, 0.3826].

Exported predict/rerank_model_combined3_regroup_resample_800p.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (resample, trained on at weight share 0.2 (query weight 0.5)) out of fold, class2 (n = 682): stacked 0.3049 [0.277, 0.3335], base 0.1202; stacked - base 0.1846 [0.1632, 0.2075].
