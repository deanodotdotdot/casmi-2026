# Stacked test: frag2, glacier, analogue (combined3_regroup_resample_800)

Code 2e527e2; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 239.3 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 1619 molecules (1010 of them would-be 3), regrouped 220.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B; counts kept, and counts resampled from a tier-B candidate); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9180 [0.8963, 0.9374] | 0.8560 [0.8288, 0.8798] | 0.8736 [0.8483, 0.8957] |
| class2, would-be A | 379 | 0.8375 [0.8054, 0.8675] | 0.7831 [0.7469, 0.8173] | 0.7966 [0.7637, 0.8279] |
| class2, would-be B | 230 | 0.7698 [0.7192, 0.8112] | 0.6621 [0.6131, 0.7139] | 0.6949 [0.6437, 0.7431] |
| class2, regrouped, counts kept | 220 | 0.5225 [0.4673, 0.5738] | 0.3100 [0.2601, 0.3566] | 0.1846 [0.1513, 0.2185] |
| class2, regrouped, counts resampled | 220 | 0.4856 [0.4298, 0.5374] | 0.2712 [0.2294, 0.3147] | 0.1495 [0.1204, 0.1793] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped, counts kept | class2, regrouped, counts resampled |
|---|---|---|---|---|---|
| stacked - base | +0.0620 [+0.0424, +0.0833] | +0.0545 [+0.0270, +0.0796] | +0.1076 [+0.0700, +0.1470] | +0.2125 [+0.1691, +0.2542] | +0.2144 [+0.1712, +0.2582] |
| stacked - S5 shipped | +0.0444 [+0.0260, +0.0641] | +0.0409 [+0.0170, +0.0660] | +0.0748 [+0.0360, +0.1143] | +0.3379 [+0.2943, +0.3843] | +0.3361 [+0.2908, +0.3826] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped, counts kept (n) | class2, regrouped, counts resampled (n) |
|---|---|---|---|---|---|
| stacked - base | 0.0409 (485) | 0.0526 (379) | 0.0770 (230) | 0.0851 (220) | 0.0870 (220) |
| stacked - S5 shipped | 0.0381 (485) | 0.0490 (379) | 0.0783 (230) | 0.0900 (220) | 0.0918 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]; the regrouped term is the mean of the two regrouped tables (the headline), then each table alone:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base (mean of the two) | +0.0270 [+0.0186, +0.0370] | +0.0484 [+0.0395, +0.0592] | +0.0697 [+0.0584, +0.0836] | +0.0911 [+0.0766, +0.1084] |
| stacked - S5 shipped (mean of the two) | +0.0199 [+0.0117, +0.0290] | +0.0536 [+0.0439, +0.0642] | +0.0873 [+0.0746, +0.1002] | +0.1210 [+0.1051, +0.1370] |
| stacked - base (counts kept) | +0.0270 [+0.0186, +0.0370] | +0.0483 [+0.0394, +0.0592] | +0.0695 [+0.0577, +0.0836] | +0.0908 [+0.0760, +0.1087] |
| stacked - S5 shipped (counts kept) | +0.0199 [+0.0117, +0.0290] | +0.0537 [+0.0439, +0.0642] | +0.0875 [+0.0746, +0.1010] | +0.1213 [+0.1047, +0.1379] |
| stacked - base (counts resampled) | +0.0270 [+0.0186, +0.0370] | +0.0485 [+0.0396, +0.0595] | +0.0699 [+0.0579, +0.0836] | +0.0913 [+0.0764, +0.1090] |
| stacked - S5 shipped (counts resampled) | +0.0199 [+0.0117, +0.0290] | +0.0535 [+0.0439, +0.0638] | +0.0871 [+0.0744, +0.1002] | +0.1207 [+0.1043, +0.1373] |

Tier 2 out of fold (20/40/40 mix): base 0.42, stacked 0.4498; stacked - base {'n': 699, 'difference': 0.0297, 'ci95': [0.0186, 0.039], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.6334 | 0.6259 | 0.6087 | 0.3702 |
| base | 0.5274 | 0.5256 | 0.5087 | 0.309 |
| S5 shipped | 0.5495 | 0.5466 | 0.5317 | 0.3226 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.1060 [+0.0911, +0.1207] | +0.1000 [+0.0857, +0.1145] | +0.0612 [+0.0532, +0.0696] |
| stacked - S5 shipped | +0.0839 [+0.0697, +0.0988] | +0.0770 [+0.0625, +0.0921] | +0.0476 [+0.0396, +0.0562] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.5106 | 0.4835 | 0.027 [0.0145, 0.04] | 0.8375 | 0.7966 |
| would-be B | 230 | 0.4728 | 0.4315 | 0.0413 [0.0193, 0.0638] | 0.7698 | 0.6949 |
| np slice | 14 | 0.4571 | 0.4429 | 0.0143 [-0.0524, 0.0846] | 0.7857 | 0.7738 |

Regrouped would-be-B, counts kept (class2, n = 220): stacked 0.5225, base 0.31, S5 shipped 0.1846; stacked - S5 shipped 0.3379 [0.2943, 0.3843].

Regrouped would-be-B, counts resampled (class2, n = 220): stacked 0.4856, base 0.2712, S5 shipped 0.1495; stacked - S5 shipped 0.3361 [0.2908, 0.3826].

Exported predict/rerank_model_combined3_regroup_resample_800.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (resample, trained on at weight share 0.2 (query weight 0.5)) out of fold, class2 (n = 682): stacked 0.3344 [0.3051, 0.3656], base 0.1427; stacked - base 0.1917 [0.169, 0.2163].
