# Paired readings, no rule applied (rankers/scope.py compare)

Code 77b81d6-dirty; restricted to /Users/dean/dev/mass-spec/.claude/worktrees/rankers-formula/build/rankers/regroup/dev_glacier_clean.txt; dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (final slice md5 17a8b76f9649527754297aaee448260f).

Command: `.venv/bin/python -I rankers/scope.py compare --pair combined3_regroup_top300_poolstruct_formula 300 combined3_regroup_top300_poolstruct 300 --model combined3_regroup_top300_poolstruct_formula=build/rankers/formula/models/rerank_model_combined3_regroup_top300_poolstruct_formula.json --oof combined3_regroup_top300_poolstruct_formula=build/rankers/formula/oof_combined3_regroup_top300_poolstruct_formula.parquet --oof combined3_regroup_top300_poolstruct=build/rankers/poolprior/oof_combined3_regroup_top300_poolstruct.parquet --no-rule --name compare_p --out-dir results/rankers/formula`

| pair (a - b) | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B (plain rows) | regrouped, kept | regrouped, resampled | board p2B 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|---|---|
| combined3_regroup_top300_poolstruct_formula@top300 - combined3_regroup_top300_poolstruct@top300 | -0.0084 [-0.0175, -0.0007] | -0.0064 [-0.0167, +0.0027] | -0.0083 [-0.0218, +0.0051] | +0.0055 [-0.0081, +0.0198] | +0.0121 [-0.0027, +0.0286] | -0.0034 [-0.0074, +0.0002] | -0.0025 [-0.0068, +0.0013] | -0.0016 [-0.0065, +0.0028] | -0.0008 [-0.0065, +0.0047] |

n: class1, refs >= 1 485, class2, would-be A 379, class2, would-be B 230, class2, regrouped would-be B 220; the board's shares p1 0.19, p2A 0.28 (rankers/realistic.py).

## combined3_regroup_top300_poolstruct_formula@top300 - combined3_regroup_top300_poolstruct@top300

Models: combined3_regroup_top300_poolstruct_formula `/Users/dean/dev/mass-spec/build/rankers/formula/models/rerank_model_combined3_regroup_top300_poolstruct_formula.json` (md5 `b29c06bf04af9adc1dc57443da429da5`, TOP 300); combined3_regroup_top300_poolstruct `predict/rerank_model_combined3_regroup_top300_poolstruct.json` (md5 `e6096eb05176ecee6cea62aab70e0080`, TOP 300).

Tier 2 out of fold, plain rows (n = 699): 20/40/40 +0.0011 [-0.0029, +0.0052], class1 -0.0075 [-0.0150, -0.0002], class2 +0.0065 [-0.0022, +0.0152].

Tier 2 out of fold, regrouped lists (n = 682): class2 -0.0042 [-0.0151, +0.0071].

**combined3_regroup_top300_poolstruct_formula@top300 - combined3_regroup_top300_poolstruct@top300** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup_top300_poolstruct_formula@top300 | combined3_regroup_top300_poolstruct@top300 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9064 [0.8827, 0.9265] | 0.9148 [0.8917, 0.9341] |
| class2, would-be A | 379 | 0.8406 [0.8076, 0.8718] | 0.8470 [0.8154, 0.8770] |
| class2, would-be B | 230 | 0.7506 [0.7029, 0.7963] | 0.7589 [0.7111, 0.8043] |
| class2, regrouped would-be B | 220 | 0.6107 [0.5574, 0.6628] | 0.6052 [0.5517, 0.6567] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup_top300_poolstruct_formula@top300 - combined3_regroup_top300_poolstruct@top300 | -0.0084 [-0.0175, -0.0007] | -0.0064 [-0.0167, +0.0027] | -0.0083 [-0.0218, +0.0051] | +0.0055 [-0.0081, +0.0198] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup_top300_poolstruct_formula@top300 - combined3_regroup_top300_poolstruct@top300 | 0.0168 (485) | 0.0194 (379) | 0.0269 (230) | 0.0279 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup_top300_poolstruct_formula@top300 - combined3_regroup_top300_poolstruct@top300 | -0.0034 [-0.0074, +0.0002] | -0.0029 [-0.0072, +0.0010] | -0.0023 [-0.0073, +0.0023] | -0.0018 [-0.0077, +0.0038] |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup_top300_poolstruct_formula@top300 0.5938, combined3_regroup_top300_poolstruct@top300 0.5817; difference +0.0121 [-0.0027, +0.0286].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | -0.0034 [-0.0074, +0.0002] | -0.0029 [-0.0072, +0.0010] | -0.0023 [-0.0073, +0.0023] | -0.0018 [-0.0077, +0.0038] |
| resampled | -0.0034 [-0.0074, +0.0002] | -0.0022 [-0.0065, +0.0016] | -0.0010 [-0.0061, +0.0035] | +0.0002 [-0.0059, +0.0059] |
| mean of kept and resampled | -0.0034 [-0.0074, +0.0002] | -0.0025 [-0.0068, +0.0013] | -0.0016 [-0.0065, +0.0028] | -0.0008 [-0.0065, +0.0047] |

