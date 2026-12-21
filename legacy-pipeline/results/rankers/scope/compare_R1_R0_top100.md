# Wider scope against TOP 100 (rankers/scope.py compare)

Code 6519714-dirty; restricted to /Users/dean/dev/mass-spec/.claude/worktrees/rankers-scope/build/rankers/regroup/dev_glacier_clean.txt; dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (final slice md5 17a8b76f9649527754297aaee448260f).

## combined3_regroup@top100 - combined3_plain_dev@top100

**combined3_regroup@top100 - combined3_plain_dev@top100** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup@top100 | combined3_plain_dev@top100 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9186 [0.8970, 0.9364] | 0.9260 [0.9046, 0.9433] |
| class2, would-be A | 379 | 0.8290 [0.7950, 0.8594] | 0.8529 [0.8185, 0.8811] |
| class2, would-be B | 230 | 0.7595 [0.7116, 0.8056] | 0.8152 [0.7675, 0.8529] |
| class2, regrouped would-be B | 220 | 0.5359 [0.4791, 0.5876] | 0.3744 [0.3254, 0.4262] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup@top100 - combined3_plain_dev@top100 | -0.0074 [-0.0169, +0.0017] | -0.0238 [-0.0397, -0.0086] | -0.0557 [-0.0795, -0.0330] | +0.1615 [+0.1292, +0.1966] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup@top100 - combined3_plain_dev@top100 | 0.0186 (485) | 0.0311 (379) | 0.0465 (230) | 0.0674 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup@top100 - combined3_plain_dev@top100 | -0.0081 [-0.0132, -0.0036] | +0.0081 [+0.0015, +0.0139] | +0.0242 [+0.0152, +0.0329] | +0.0404 [+0.0282, +0.0522] |

| first rule (record only) | difference | holds |
|---|---|---|
| regrouped class2 >= +0.03, interval above 0 | +0.1615 [0.1292, 0.1966] | yes |
| would-be A class2 >= -0.01 | -0.0238 | no |
| class 1 (refs >= 1) >= -0.01 | -0.0074 | yes |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup@top100 0.4939, combined3_plain_dev@top100 0.3244; difference +0.1695 [+0.1362, +0.2022].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | -0.0081 [-0.0132, -0.0036] | +0.0081 [+0.0015, +0.0139] | +0.0242 [+0.0152, +0.0329] | +0.0404 [+0.0282, +0.0522] |
| resampled | -0.0081 [-0.0132, -0.0036] | +0.0089 [+0.0026, +0.0145] | +0.0258 [+0.0173, +0.0344] | +0.0428 [+0.0314, +0.0542] |
| mean of kept and resampled | -0.0081 [-0.0132, -0.0036] | +0.0085 [+0.0023, +0.0143] | +0.0250 [+0.0167, +0.0331] | +0.0416 [+0.0307, +0.0524] |

| amended rule (decides) | value | holds |
|---|---|---|
| board at p2B 0.2 > 0, interval above 0 | +0.0250 [0.0167, 0.0331] (mean of kept and resampled) | yes |
| would-be A class2 >= -0.03 | -0.0238 | yes |
| class 1 (refs >= 1) >= -0.03 | -0.0074 | yes |

First rule (for the record): not met. Adopted under the amended rule: **yes**.

