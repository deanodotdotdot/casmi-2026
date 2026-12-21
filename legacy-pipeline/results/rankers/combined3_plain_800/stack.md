# Stacked test: frag2, glacier, analogue (combined3_plain_800)

Code 2e527e2; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 308.3 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 1619 molecules (1010 of them would-be 3), regrouped 220.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B; counts kept, and counts resampled from a tier-B candidate); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9190 [0.8978, 0.9378] | 0.8623 [0.8354, 0.8863] | 0.8736 [0.8483, 0.8957] |
| class2, would-be A | 379 | 0.8602 [0.8273, 0.8879] | 0.7945 [0.7617, 0.8271] | 0.7966 [0.7637, 0.8279] |
| class2, would-be B | 230 | 0.8148 [0.7685, 0.8543] | 0.6980 [0.6498, 0.7443] | 0.6949 [0.6437, 0.7431] |
| class2, regrouped, counts kept | 220 | 0.4237 [0.3702, 0.4788] | 0.1952 [0.1598, 0.2321] | 0.1846 [0.1513, 0.2185] |
| class2, regrouped, counts resampled | 220 | 0.3731 [0.3209, 0.4244] | 0.1611 [0.1271, 0.1936] | 0.1495 [0.1204, 0.1793] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped, counts kept | class2, regrouped, counts resampled |
|---|---|---|---|---|---|
| stacked - base | +0.0566 [+0.0389, +0.0758] | +0.0657 [+0.0411, +0.0923] | +0.1168 [+0.0790, +0.1533] | +0.2285 [+0.1899, +0.2726] | +0.2121 [+0.1735, +0.2506] |
| stacked - S5 shipped | +0.0454 [+0.0289, +0.0639] | +0.0636 [+0.0395, +0.0879] | +0.1198 [+0.0843, +0.1593] | +0.2390 [+0.2015, +0.2839] | +0.2236 [+0.1834, +0.2629] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped, counts kept (n) | class2, regrouped, counts resampled (n) |
|---|---|---|---|---|---|
| stacked - base | 0.0369 (485) | 0.0512 (379) | 0.0743 (230) | 0.0827 (220) | 0.0771 (220) |
| stacked - S5 shipped | 0.0350 (485) | 0.0484 (379) | 0.0750 (230) | 0.0824 (220) | 0.0795 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]; the regrouped term is the mean of the two regrouped tables (the headline), then each table alone:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base (mean of the two) | +0.0292 [+0.0213, +0.0379] | +0.0512 [+0.0422, +0.0611] | +0.0732 [+0.0613, +0.0854] | +0.0952 [+0.0799, +0.1099] |
| stacked - S5 shipped (mean of the two) | +0.0264 [+0.0185, +0.0347] | +0.0496 [+0.0403, +0.0592] | +0.0727 [+0.0614, +0.0843] | +0.0958 [+0.0817, +0.1103] |
| stacked - base (counts kept) | +0.0292 [+0.0213, +0.0379] | +0.0520 [+0.0428, +0.0618] | +0.0749 [+0.0630, +0.0869] | +0.0977 [+0.0833, +0.1129] |
| stacked - S5 shipped (counts kept) | +0.0264 [+0.0185, +0.0347] | +0.0503 [+0.0409, +0.0597] | +0.0742 [+0.0627, +0.0861] | +0.0981 [+0.0834, +0.1133] |
| stacked - base (counts resampled) | +0.0292 [+0.0213, +0.0379] | +0.0504 [+0.0412, +0.0605] | +0.0716 [+0.0595, +0.0840] | +0.0928 [+0.0781, +0.1078] |
| stacked - S5 shipped (counts resampled) | +0.0264 [+0.0185, +0.0347] | +0.0488 [+0.0397, +0.0582] | +0.0711 [+0.0594, +0.0834] | +0.0935 [+0.0785, +0.1085] |

Tier 2 out of fold (20/40/40 mix): base 0.4205, stacked 0.4575; stacked - base {'n': 699, 'difference': 0.037, 'ci95': [0.0262, 0.0462], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.6593 | 0.6552 | 0.6442 | 0.3895 |
| base | 0.5438 | 0.5437 | 0.5296 | 0.3206 |
| S5 shipped | 0.5495 | 0.5466 | 0.5317 | 0.3226 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.1155 [+0.1012, +0.1304] | +0.1146 [+0.0997, +0.1290] | +0.0689 [+0.0605, +0.0771] |
| stacked - S5 shipped | +0.1098 [+0.0954, +0.1251] | +0.1125 [+0.0981, +0.1275] | +0.0669 [+0.0586, +0.0757] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.5191 | 0.4835 | 0.0355 [0.0238, 0.048] | 0.8602 | 0.7966 |
| would-be B | 230 | 0.4959 | 0.4315 | 0.0644 [0.0445, 0.0855] | 0.8148 | 0.6949 |
| np slice | 14 | 0.444 | 0.4429 | 0.0012 [-0.0607, 0.0714] | 0.75 | 0.7738 |

Regrouped would-be-B, counts kept (class2, n = 220): stacked 0.4237, base 0.1952, S5 shipped 0.1846; stacked - S5 shipped 0.239 [0.2015, 0.2839].

Regrouped would-be-B, counts resampled (class2, n = 220): stacked 0.3731, base 0.1611, S5 shipped 0.1495; stacked - S5 shipped 0.2236 [0.1834, 0.2629].

Exported predict/rerank_model_combined3_plain_800.json (JSON vs XGBoost max |margin difference| 0.00e+00).
