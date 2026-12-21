# Paired readings, no rule applied (rankers/scope.py compare)

Code df2baf0-dirty; restricted to /Users/dean/dev/mass-spec/.claude/worktrees/rankers-isdb/build/rankers/regroup/dev_glacier_clean.txt; dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (final slice md5 17a8b76f9649527754297aaee448260f).

Command: `.venv/bin/python -I rankers/scope.py compare --pair combined3_regroup_top300_poolstruct_isdb 300 combined3_regroup_top300_poolstruct 300 --model combined3_regroup_top300_poolstruct_isdb=build/rankers/isdb/models/rerank_model_combined3_regroup_top300_poolstruct_isdb.json --oof combined3_regroup_top300_poolstruct_isdb=build/rankers/isdb/oof_combined3_regroup_top300_poolstruct_isdb.parquet --oof combined3_regroup_top300_poolstruct=build/rankers/poolprior/oof_combined3_regroup_top300_poolstruct.parquet --no-rule --name compare_p --out-dir results/rankers/isdb`

| pair (a - b) | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B (plain rows) | regrouped, kept | regrouped, resampled | board p2B 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|---|---|
| combined3_regroup_top300_poolstruct_isdb@top300 - combined3_regroup_top300_poolstruct@top300 | -0.0028 [-0.0116, +0.0053] | +0.0053 [-0.0054, +0.0160] | -0.0050 [-0.0213, +0.0101] | +0.0055 [-0.0105, +0.0237] | +0.0065 [-0.0084, +0.0236] | +0.0009 [-0.0030, +0.0047] | +0.0015 [-0.0026, +0.0056] | +0.0021 [-0.0024, +0.0070] | +0.0027 [-0.0027, +0.0086] |

n: class1, refs >= 1 485, class2, would-be A 379, class2, would-be B 230, class2, regrouped would-be B 220; the board's shares p1 0.19, p2A 0.28 (rankers/realistic.py).

## combined3_regroup_top300_poolstruct_isdb@top300 - combined3_regroup_top300_poolstruct@top300

Models: combined3_regroup_top300_poolstruct_isdb `/Users/dean/dev/mass-spec/build/rankers/isdb/models/rerank_model_combined3_regroup_top300_poolstruct_isdb.json` (md5 `0b68ae9256fb7c8822d1fcada4dd0ffe`, TOP 300); combined3_regroup_top300_poolstruct `predict/rerank_model_combined3_regroup_top300_poolstruct.json` (md5 `e6096eb05176ecee6cea62aab70e0080`, TOP 300).

Tier 2 out of fold, plain rows (n = 699): 20/40/40 +0.0004 [-0.0035, +0.0048], class1 -0.0053 [-0.0133, +0.0019], class2 +0.0037 [-0.0052, +0.0128].

Tier 2 out of fold, regrouped lists (n = 682): class2 -0.0037 [-0.0127, +0.0053].

**combined3_regroup_top300_poolstruct_isdb@top300 - combined3_regroup_top300_poolstruct@top300** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup_top300_poolstruct_isdb@top300 | combined3_regroup_top300_poolstruct@top300 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9120 [0.8894, 0.9316] | 0.9148 [0.8917, 0.9341] |
| class2, would-be A | 379 | 0.8523 [0.8179, 0.8815] | 0.8470 [0.8154, 0.8770] |
| class2, would-be B | 230 | 0.7539 [0.7043, 0.7991] | 0.7589 [0.7111, 0.8043] |
| class2, regrouped would-be B | 220 | 0.6107 [0.5564, 0.6657] | 0.6052 [0.5517, 0.6567] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup_top300_poolstruct_isdb@top300 - combined3_regroup_top300_poolstruct@top300 | -0.0028 [-0.0116, +0.0053] | +0.0053 [-0.0054, +0.0160] | -0.0050 [-0.0213, +0.0101] | +0.0055 [-0.0105, +0.0237] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup_top300_poolstruct_isdb@top300 - combined3_regroup_top300_poolstruct@top300 | 0.0169 (485) | 0.0214 (379) | 0.0314 (230) | 0.0342 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup_top300_poolstruct_isdb@top300 - combined3_regroup_top300_poolstruct@top300 | +0.0009 [-0.0030, +0.0047] | +0.0015 [-0.0027, +0.0056] | +0.0020 [-0.0027, +0.0070] | +0.0026 [-0.0031, +0.0086] |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup_top300_poolstruct_isdb@top300 0.5882, combined3_regroup_top300_poolstruct@top300 0.5817; difference +0.0065 [-0.0084, +0.0236].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | +0.0009 [-0.0030, +0.0047] | +0.0015 [-0.0027, +0.0056] | +0.0020 [-0.0027, +0.0070] | +0.0026 [-0.0031, +0.0086] |
| resampled | +0.0009 [-0.0030, +0.0047] | +0.0016 [-0.0025, +0.0057] | +0.0022 [-0.0024, +0.0074] | +0.0029 [-0.0026, +0.0090] |
| mean of kept and resampled | +0.0009 [-0.0030, +0.0047] | +0.0015 [-0.0026, +0.0056] | +0.0021 [-0.0024, +0.0070] | +0.0027 [-0.0027, +0.0086] |

