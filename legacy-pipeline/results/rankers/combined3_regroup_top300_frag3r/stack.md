# Stacked test: glacier, analogue, frag3r (combined3_regroup_top300_frag3r)

Code b83214a-dirty; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 463.0 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 1619 molecules (1010 of them would-be 3), regrouped 220.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B; counts kept, and counts resampled from a tier-B candidate); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9196 [0.8980, 0.9380] | 0.8920 [0.8667, 0.9131] | 0.8736 [0.8484, 0.8956] |
| class2, would-be A | 379 | 0.8322 [0.7987, 0.8624] | 0.7826 [0.7480, 0.8157] | 0.7969 [0.7640, 0.8281] |
| class2, would-be B | 230 | 0.7855 [0.7371, 0.8284] | 0.6749 [0.6258, 0.7236] | 0.6953 [0.6437, 0.7432] |
| class2, regrouped, counts kept | 220 | 0.5754 [0.5221, 0.6256] | 0.2965 [0.2502, 0.3435] | 0.1840 [0.1509, 0.2179] |
| class2, regrouped, counts resampled | 220 | 0.5332 [0.4761, 0.5842] | 0.2596 [0.2185, 0.3011] | 0.1473 [0.1182, 0.1778] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped, counts kept | class2, regrouped, counts resampled |
|---|---|---|---|---|---|
| stacked - base | +0.0276 [+0.0102, +0.0480] | +0.0496 [+0.0238, +0.0784] | +0.1105 [+0.0712, +0.1541] | +0.2790 [+0.2369, +0.3239] | +0.2736 [+0.2297, +0.3194] |
| stacked - S5 shipped | +0.0460 [+0.0268, +0.0676] | +0.0353 [+0.0096, +0.0623] | +0.0902 [+0.0481, +0.1330] | +0.3915 [+0.3507, +0.4375] | +0.3859 [+0.3421, +0.4313] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped, counts kept (n) | class2, regrouped, counts resampled (n) |
|---|---|---|---|---|---|
| stacked - base | 0.0378 (485) | 0.0546 (379) | 0.0829 (230) | 0.0870 (220) | 0.0897 (220) |
| stacked - S5 shipped | 0.0408 (485) | 0.0527 (379) | 0.0849 (230) | 0.0868 (220) | 0.0892 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]; the regrouped term is the mean of the two regrouped tables (the headline), then each table alone:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base (mean of the two) | +0.0191 [+0.0114, +0.0278] | +0.0468 [+0.0378, +0.0568] | +0.0744 [+0.0633, +0.0871] | +0.1020 [+0.0872, +0.1183] |
| stacked - S5 shipped (mean of the two) | +0.0186 [+0.0104, +0.0276] | +0.0575 [+0.0480, +0.0677] | +0.0964 [+0.0835, +0.1094] | +0.1352 [+0.1182, +0.1511] |
| stacked - base (counts kept) | +0.0191 [+0.0114, +0.0278] | +0.0470 [+0.0380, +0.0571] | +0.0749 [+0.0635, +0.0877] | +0.1028 [+0.0872, +0.1187] |
| stacked - S5 shipped (counts kept) | +0.0186 [+0.0104, +0.0276] | +0.0578 [+0.0482, +0.0684] | +0.0969 [+0.0840, +0.1100] | +0.1361 [+0.1191, +0.1519] |
| stacked - base (counts resampled) | +0.0191 [+0.0114, +0.0278] | +0.0465 [+0.0376, +0.0568] | +0.0739 [+0.0624, +0.0867] | +0.1012 [+0.0858, +0.1176] |
| stacked - S5 shipped (counts resampled) | +0.0186 [+0.0104, +0.0276] | +0.0572 [+0.0475, +0.0673] | +0.0958 [+0.0833, +0.1085] | +0.1344 [+0.1174, +0.1503] |

Tier 2 out of fold (20/40/40 mix): base 0.4178, stacked 0.458; stacked - base {'n': 699, 'difference': 0.0402, 'ci95': [0.0283, 0.05], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.6353 | 0.6306 | 0.6171 | 0.3739 |
| base | 0.5398 | 0.5357 | 0.5127 | 0.313 |
| S5 shipped | 0.5494 | 0.5465 | 0.5316 | 0.3225 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0955 [+0.0818, +0.1098] | +0.1044 [+0.0893, +0.1202] | +0.0609 [+0.0526, +0.0695] |
| stacked - S5 shipped | +0.0860 [+0.0714, +0.1005] | +0.0855 [+0.0708, +0.1009] | +0.0514 [+0.0431, +0.0602] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.5087 | 0.4837 | 0.025 [0.0125, 0.0393] | 0.8322 | 0.7969 |
| would-be B | 230 | 0.4782 | 0.4316 | 0.0466 [0.0229, 0.071] | 0.7855 | 0.6953 |
| np slice | 14 | 0.4357 | 0.4452 | -0.0094 [-0.0703, 0.0515] | 0.6905 | 0.7778 |

Regrouped would-be-B, counts kept (class2, n = 220): stacked 0.5754, base 0.2965, S5 shipped 0.184; stacked - S5 shipped 0.3915 [0.3507, 0.4375].

Regrouped would-be-B, counts resampled (class2, n = 220): stacked 0.5332, base 0.2596, S5 shipped 0.1473; stacked - S5 shipped 0.3859 [0.3421, 0.4313].

Exported predict/rerank_model_combined3_regroup_top300_frag3r.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (resample, trained on at weight share 0.2 (query weight 0.5)) out of fold, class2 (n = 682): stacked 0.3431 [0.3155, 0.3721], base 0.1432; stacked - base 0.2 [0.1773, 0.2247].
