# Stacked test: frag2 (frag2_hygiene_insample)

Code 2cf6f97-dirty; molecules {'tier2': 3172, 'tier1': 2634, 'regrouped': 334}; all molecules; 351.9 s.

Tier-1 readings over the dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 2146 molecules (1010 of them would-be 3), regrouped 232.

**Headline: the realistic readings (tier 1 from the refit on tier 2)** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | stacked | base | S5 shipped |
|---|---|---|---|---|
| class1, refs >= 1 | 1011 | 0.8620 [0.8436, 0.8786] | 0.8523 [0.8332, 0.8681] | 0.8610 [0.8428, 0.8767] |
| class2, would-be A | 894 | 0.8536 [0.8347, 0.8716] | 0.8432 [0.8249, 0.8639] | 0.8403 [0.8222, 0.8607] |
| class2, would-be B | 242 | 0.7348 [0.6906, 0.7787] | 0.7106 [0.6631, 0.7556] | 0.6983 [0.6522, 0.7414] |
| class2, regrouped would-be B | 232 | 0.2633 [0.2249, 0.3040] | 0.1922 [0.1571, 0.2298] | 0.1870 [0.1545, 0.2225] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| stacked - base | +0.0097 [+0.0021, +0.0177] | +0.0104 [+0.0027, +0.0180] | +0.0242 [+0.0055, +0.0438] | +0.0711 [+0.0512, +0.0928] |
| stacked - S5 shipped | +0.0009 [-0.0066, +0.0090] | +0.0133 [+0.0048, +0.0215] | +0.0365 [+0.0169, +0.0575] | +0.0762 [+0.0562, +0.0975] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| stacked - base | 0.0156 (1011) | 0.0153 (894) | 0.0383 (242) | 0.0416 (232) |
| stacked - S5 shipped | 0.0156 (1011) | 0.0167 (894) | 0.0406 (242) | 0.0413 (232) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| stacked - base | +0.0048 [+0.0018, +0.0078] | +0.0119 [+0.0081, +0.0158] | +0.0190 [+0.0136, +0.0246] | +0.0261 [+0.0190, +0.0335] |
| stacked - S5 shipped | +0.0039 [+0.0009, +0.0070] | +0.0115 [+0.0078, +0.0154] | +0.0192 [+0.0139, +0.0247] | +0.0268 [+0.0198, +0.0343] |

Tier 2 out of fold (20/40/40 mix): base 0.46, stacked 0.4659; stacked - base {'n': 3172, 'difference': 0.0059, 'ci95': [0.0035, 0.0082], 'share_positive': 1.0}

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| stacked | 0.634 | 0.6264 | 0.6327 | 0.3799 |
| base | 0.6212 | 0.6136 | 0.6182 | 0.3715 |
| S5 shipped | 0.6232 | 0.6126 | 0.6147 | 0.3705 |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| stacked - base | +0.0128 [+0.0073, +0.0184] | +0.0145 [+0.0092, +0.0203] | +0.0084 [+0.0053, +0.0115] |
| stacked - S5 shipped | +0.0108 [+0.0051, +0.0166] | +0.0180 [+0.0126, +0.0239] | +0.0094 [+0.0063, +0.0125] |

| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |
|---|---|---|---|---|---|---|
| would-be A | 894 | 0.5094 | 0.5037 | 0.0057 [0.0015, 0.0099] | 0.8536 | 0.8403 |
| would-be B | 242 | 0.4512 | 0.4343 | 0.0169 [0.0067, 0.0282] | 0.7348 | 0.6983 |
| np slice | 171 | 0.5356 | 0.5389 | -0.0033 [-0.0097, 0.0035] | 0.9164 | 0.9231 |

Regrouped would-be-B (class2, n = 232): stacked 0.2633, base 0.1922, S5 shipped 0.187; stacked - S5 shipped 0.0762 [0.0562, 0.0975].
