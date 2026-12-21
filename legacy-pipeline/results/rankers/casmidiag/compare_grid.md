# Wider scope against TOP 100 (rankers/scope.py compare)

Code f4b2ecd; restricted to /Users/dean/dev/mass-spec/.claude/worktrees/casmi-diagnostics/build/rankers/regroup/dev_glacier_clean.txt; dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (final slice md5 17a8b76f9649527754297aaee448260f).

Command: `.venv/bin/python -I rankers/scope.py compare --pair combined3_regroup_top300_poolstruct_grid 300 combined3_regroup_top300_poolstruct 300 --oof combined3_regroup_top300_poolstruct_grid=build/rankers/casmidiag/oof_combined3_regroup_top300_poolstruct_grid.parquet --oof combined3_regroup_top300_poolstruct=build/rankers/poolprior/oof_combined3_regroup_top300_poolstruct.parquet --name compare_grid --out-dir results/rankers/casmidiag`

| pair (a - b) | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B (plain rows) | regrouped, kept | regrouped, resampled | board p2B 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|---|---|
| combined3_regroup_top300_poolstruct_grid@top300 - combined3_regroup_top300_poolstruct@top300 | +0.0066 [+0.0009, +0.0128] | -0.0052 [-0.0145, +0.0040] | +0.0114 [-0.0043, +0.0279] | +0.0032 [-0.0115, +0.0176] | -0.0210 [-0.0335, -0.0094] | -0.0002 [-0.0036, +0.0030] | -0.0011 [-0.0046, +0.0021] | -0.0020 [-0.0059, +0.0017] | -0.0029 [-0.0074, +0.0015] |

n: class1, refs >= 1 485, class2, would-be A 379, class2, would-be B 230, class2, regrouped would-be B 220; the board's shares p1 0.19, p2A 0.28 (rankers/realistic.py).

## combined3_regroup_top300_poolstruct_grid@top300 - combined3_regroup_top300_poolstruct@top300

Models: combined3_regroup_top300_poolstruct_grid `predict/rerank_model_combined3_regroup_top300_poolstruct_grid.json` (md5 `909b2ca97e40bd1f4b65bd19db06c95e`, TOP 300); combined3_regroup_top300_poolstruct `predict/rerank_model_combined3_regroup_top300_poolstruct.json` (md5 `e6096eb05176ecee6cea62aab70e0080`, TOP 300).

Tier 2 out of fold, plain rows (n = 699): 20/40/40 +0.0042 [+0.0000, +0.0081], class1 -0.0026 [-0.0094, +0.0044], class2 +0.0117 [+0.0029, +0.0205].

Tier 2 out of fold, regrouped lists (n = 682): class2 -0.0052 [-0.0156, +0.0064].

**combined3_regroup_top300_poolstruct_grid@top300 - combined3_regroup_top300_poolstruct@top300** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup_top300_poolstruct_grid@top300 | combined3_regroup_top300_poolstruct@top300 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9215 [0.8999, 0.9397] | 0.9148 [0.8917, 0.9341] |
| class2, would-be A | 379 | 0.8417 [0.8092, 0.8718] | 0.8470 [0.8154, 0.8770] |
| class2, would-be B | 230 | 0.7703 [0.7230, 0.8120] | 0.7589 [0.7111, 0.8043] |
| class2, regrouped would-be B | 220 | 0.6084 [0.5551, 0.6612] | 0.6052 [0.5517, 0.6567] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup_top300_poolstruct_grid@top300 - combined3_regroup_top300_poolstruct@top300 | +0.0066 [+0.0009, +0.0128] | -0.0052 [-0.0145, +0.0040] | +0.0114 [-0.0043, +0.0279] | +0.0032 [-0.0115, +0.0176] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup_top300_poolstruct_grid@top300 - combined3_regroup_top300_poolstruct@top300 | 0.0119 (485) | 0.0185 (379) | 0.0322 (230) | 0.0291 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup_top300_poolstruct_grid@top300 - combined3_regroup_top300_poolstruct@top300 | -0.0002 [-0.0036, +0.0030] | +0.0001 [-0.0034, +0.0035] | +0.0004 [-0.0037, +0.0047] | +0.0008 [-0.0043, +0.0057] |

| first rule (record only) | difference | holds |
|---|---|---|
| regrouped class2 >= +0.03, interval above 0 | +0.0032 [-0.0115, 0.0176] | no |
| would-be A class2 >= -0.01 | -0.0052 | yes |
| class 1 (refs >= 1) >= -0.01 | +0.0066 | yes |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup_top300_poolstruct_grid@top300 0.5607, combined3_regroup_top300_poolstruct@top300 0.5817; difference -0.0210 [-0.0335, -0.0094].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | -0.0002 [-0.0036, +0.0030] | +0.0001 [-0.0034, +0.0035] | +0.0004 [-0.0037, +0.0047] | +0.0008 [-0.0043, +0.0057] |
| resampled | -0.0002 [-0.0036, +0.0030] | -0.0023 [-0.0059, +0.0010] | -0.0044 [-0.0087, -0.0006] | -0.0065 [-0.0115, -0.0022] |
| mean of kept and resampled | -0.0002 [-0.0036, +0.0030] | -0.0011 [-0.0046, +0.0021] | -0.0020 [-0.0059, +0.0017] | -0.0029 [-0.0074, +0.0015] |

| amended rule (decides) | value | holds |
|---|---|---|
| board at p2B 0.2 > 0, interval above 0 | -0.0020 [-0.0059, 0.0017] (mean of kept and resampled) | no |
| would-be A class2 >= -0.03 | -0.0052 | yes |
| class 1 (refs >= 1) >= -0.03 | +0.0066 | yes |

First rule (for the record): not met. Adopted under the amended rule: **no**.

