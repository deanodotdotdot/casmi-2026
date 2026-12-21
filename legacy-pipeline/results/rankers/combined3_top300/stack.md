# Stacked test: frag2, glacier, analogue (combined3_top300)

Code ff3dea9-dirty; molecules {'tier2': 699, 'tier1': 1619, 'regrouped': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt; 343.5 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 1619 molecules (1010 of them would-be 3), regrouped 220.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9216 [0.8987, 0.9409] | 0.8896 [0.8642, 0.9109] | 0.8736 [0.8484, 0.8956] |
| class2, would-be A | 379 | 0.8496 [0.8183, 0.8788] | 0.7871 [0.7518, 0.8181] | 0.7969 [0.7640, 0.8281] |
| class2, would-be B | 230 | 0.8184 [0.7719, 0.8565] | 0.6798 [0.6321, 0.7277] | 0.6953 [0.6437, 0.7432] |
| class2, regrouped would-be B | 220 | 0.4349 [0.3866, 0.4872] | 0.1693 [0.1386, 0.2014] | 0.1840 [0.1509, 0.2179] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| stacked - base | +0.0320 [+0.0149, +0.0521] | +0.0625 [+0.0364, +0.0888] | +0.1386 [+0.1023, +0.1754] | +0.2656 [+0.2258, +0.3070] |
| stacked - S5 shipped | +0.0480 [+0.0290, +0.0678] | +0.0527 [+0.0262, +0.0773] | +0.1231 [+0.0869, +0.1589] | +0.2510 [+0.2148, +0.2915] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| stacked - base | 0.0372 (485) | 0.0524 (379) | 0.0731 (230) | 0.0812 (220) |
| stacked - S5 shipped | 0.0388 (485) | 0.0511 (379) | 0.0720 (230) | 0.0767 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base | +0.0236 [+0.0163, +0.0324] | +0.0501 [+0.0415, +0.0601] | +0.0767 [+0.0650, +0.0889] | +0.1033 [+0.0886, +0.1182] |
| stacked - S5 shipped | +0.0239 [+0.0157, +0.0331] | +0.0490 [+0.0395, +0.0592] | +0.0741 [+0.0625, +0.0862] | +0.0992 [+0.0849, +0.1141] |

Tier 2 out of fold (20/40/40 mix): base 0.4168, stacked 0.4618; stacked - base {'n': 699, 'difference': 0.0451, 'ci95': [0.0338, 0.0557], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.6563 | 0.6512 | 0.6418 | 0.388 |
| base | 0.5532 | 0.5503 | 0.5274 | 0.3216 |
| S5 shipped | 0.5494 | 0.5465 | 0.5316 | 0.3225 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.1030 [+0.0884, +0.1168] | +0.1144 [+0.1002, +0.1284] | +0.0664 [+0.0581, +0.0747] |
| stacked - S5 shipped | +0.1069 [+0.0927, +0.1216] | +0.1102 [+0.0958, +0.1258] | +0.0655 [+0.0573, +0.0740] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 379 | 0.5147 | 0.4837 | 0.031 [0.0182, 0.0439] | 0.8496 | 0.7969 |
| would-be B | 230 | 0.4996 | 0.4316 | 0.068 [0.0487, 0.089] | 0.8184 | 0.6953 |
| np slice | 14 | 0.4474 | 0.4452 | 0.0022 [-0.056, 0.0638] | 0.7286 | 0.7778 |

Regrouped would-be-B (class2, n = 220): stacked 0.4349, base 0.1693, S5 shipped 0.184; stacked - S5 shipped 0.251 [0.2148, 0.2915].

Exported predict/rerank_model_combined3_top300.json (JSON vs XGBoost max |margin difference| 0.00e+00).

Tier 2 regrouped lists (resample, read only, not trained on) out of fold, class2 (n = 682): stacked 0.1576 [0.1381, 0.1768], base 0.0712; stacked - base 0.0864 [0.0736, 0.1003].
