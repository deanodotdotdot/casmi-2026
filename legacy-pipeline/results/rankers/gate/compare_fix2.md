# Paired readings, no rule applied (rankers/scope.py compare)

Code 331d160; restricted to build/rankers/regroup/dev_glacier_clean.txt; dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (final slice md5 17a8b76f9649527754297aaee448260f).

Command: `.venv/bin/python -I rankers/scope.py compare --pair spectral_top300_prior 300 combined3_regroup_top300_poolstruct 300 --model spectral_top300_prior=build/rankers/gate/models/rerank_model_spectral_top300_prior.json --keep-ids build/rankers/regroup/dev_glacier_clean.txt --no-rule --name compare_fix2 --out-dir results/rankers/gate`

| pair (a - b) | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B (plain rows) | regrouped, kept | regrouped, resampled | board p2B 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|---|---|
| spectral_top300_prior@top300 - combined3_regroup_top300_poolstruct@top300 | +0.0192 [+0.0051, +0.0332] | -0.0368 [-0.0579, -0.0163] | +0.0631 [+0.0352, +0.0912] | -0.1173 [-0.1495, -0.0872] | -0.1068 [-0.1391, -0.0761] | -0.0067 [-0.0135, +0.0006] | -0.0179 [-0.0259, -0.0096] | -0.0291 [-0.0387, -0.0190] | -0.0403 [-0.0522, -0.0277] |

n: class1, refs >= 1 485, class2, would-be A 379, class2, would-be B 230, class2, regrouped would-be B 220; the board's shares p1 0.19, p2A 0.28 (rankers/realistic.py).

## spectral_top300_prior@top300 - combined3_regroup_top300_poolstruct@top300

Models: spectral_top300_prior `/Users/dean/dev/mass-spec/build/rankers/gate/models/rerank_model_spectral_top300_prior.json` (md5 `2905bb3da8af7ce200c55b5b23218569`, TOP 300); combined3_regroup_top300_poolstruct `predict/rerank_model_combined3_regroup_top300_poolstruct.json` (md5 `e6096eb05176ecee6cea62aab70e0080`, TOP 300).

**spectral_top300_prior@top300 - combined3_regroup_top300_poolstruct@top300** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | spectral_top300_prior@top300 | combined3_regroup_top300_poolstruct@top300 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9341 [0.9137, 0.9519] | 0.9148 [0.8917, 0.9341] |
| class2, would-be A | 379 | 0.8101 [0.7746, 0.8440] | 0.8470 [0.8154, 0.8770] |
| class2, would-be B | 230 | 0.8220 [0.7782, 0.8585] | 0.7589 [0.7111, 0.8043] |
| class2, regrouped would-be B | 220 | 0.4879 [0.4346, 0.5390] | 0.6052 [0.5517, 0.6567] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| spectral_top300_prior@top300 - combined3_regroup_top300_poolstruct@top300 | +0.0192 [+0.0051, +0.0332] | -0.0368 [-0.0579, -0.0163] | +0.0631 [+0.0352, +0.0912] | -0.1173 [-0.1495, -0.0872] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| spectral_top300_prior@top300 - combined3_regroup_top300_poolstruct@top300 | 0.0281 (485) | 0.0416 (379) | 0.0560 (230) | 0.0623 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| spectral_top300_prior@top300 - combined3_regroup_top300_poolstruct@top300 | -0.0067 [-0.0135, +0.0006] | -0.0184 [-0.0267, -0.0099] | -0.0301 [-0.0407, -0.0200] | -0.0419 [-0.0544, -0.0286] |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): spectral_top300_prior@top300 0.4749, combined3_regroup_top300_poolstruct@top300 0.5817; difference -0.1068 [-0.1391, -0.0761].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | -0.0067 [-0.0135, +0.0006] | -0.0184 [-0.0267, -0.0099] | -0.0301 [-0.0407, -0.0200] | -0.0419 [-0.0544, -0.0286] |
| resampled | -0.0067 [-0.0135, +0.0006] | -0.0173 [-0.0254, -0.0092] | -0.0280 [-0.0375, -0.0180] | -0.0387 [-0.0502, -0.0262] |
| mean of kept and resampled | -0.0067 [-0.0135, +0.0006] | -0.0179 [-0.0259, -0.0096] | -0.0291 [-0.0387, -0.0190] | -0.0403 [-0.0522, -0.0277] |

