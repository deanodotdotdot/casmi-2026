# Paired readings, no rule applied (rankers/scope.py compare)

Code 9b025ff-dirty; restricted to /Users/dean/dev/mass-spec/.claude/worktrees/frag3/build/rankers/regroup/dev_glacier_clean.txt; dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (final slice md5 17a8b76f9649527754297aaee448260f).

Command: `.venv/bin/python -I rankers/scope.py compare --pair combined3_regroup_top300_frag3 300 combined3_regroup_top300 300 --no-rule --name compare_s1 --out-dir results/rankers/frag3`

| pair (a - b) | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B (plain rows) | regrouped, kept | regrouped, resampled | board p2B 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|---|---|
| combined3_regroup_top300_frag3@top300 - combined3_regroup_top300@top300 | -0.0078 [-0.0141, -0.0022] | -0.0109 [-0.0232, -0.0005] | -0.0098 [-0.0268, +0.0062] | +0.0137 [-0.0049, +0.0354] | +0.0229 [+0.0039, +0.0443] | -0.0045 [-0.0083, -0.0009] | -0.0027 [-0.0071, +0.0017] | -0.0009 [-0.0064, +0.0049] | +0.0010 [-0.0061, +0.0082] |

n: class1, refs >= 1 485, class2, would-be A 379, class2, would-be B 230, class2, regrouped would-be B 220; the board's shares p1 0.19, p2A 0.28 (rankers/realistic.py).

## combined3_regroup_top300_frag3@top300 - combined3_regroup_top300@top300

Models: combined3_regroup_top300_frag3 `predict/rerank_model_combined3_regroup_top300_frag3.json` (md5 `ecdc4b1f633dd03008e28d3df102e9ad`, TOP 300); combined3_regroup_top300 `predict/rerank_model_combined3_regroup_top300.json` (md5 `df7fe8ef0e253916777e1e92dc8cae2c`, TOP 300).

**combined3_regroup_top300_frag3@top300 - combined3_regroup_top300@top300** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup_top300_frag3@top300 | combined3_regroup_top300@top300 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9117 [0.8892, 0.9311] | 0.9195 [0.8976, 0.9387] |
| class2, would-be A | 379 | 0.8264 [0.7917, 0.8577] | 0.8373 [0.8039, 0.8674] |
| class2, would-be B | 230 | 0.7694 [0.7215, 0.8142] | 0.7792 [0.7299, 0.8225] |
| class2, regrouped would-be B | 220 | 0.5904 [0.5363, 0.6408] | 0.5767 [0.5240, 0.6259] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup_top300_frag3@top300 - combined3_regroup_top300@top300 | -0.0078 [-0.0141, -0.0022] | -0.0109 [-0.0232, -0.0005] | -0.0098 [-0.0268, +0.0062] | +0.0137 [-0.0049, +0.0354] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup_top300_frag3@top300 - combined3_regroup_top300@top300 | 0.0119 (485) | 0.0227 (379) | 0.0330 (230) | 0.0403 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup_top300_frag3@top300 - combined3_regroup_top300@top300 | -0.0045 [-0.0083, -0.0009] | -0.0032 [-0.0076, +0.0013] | -0.0018 [-0.0074, +0.0041] | -0.0004 [-0.0077, +0.0072] |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup_top300_frag3@top300 0.5629, combined3_regroup_top300@top300 0.54; difference +0.0229 [+0.0039, +0.0443].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | -0.0045 [-0.0083, -0.0009] | -0.0032 [-0.0076, +0.0013] | -0.0018 [-0.0074, +0.0041] | -0.0004 [-0.0077, +0.0072] |
| resampled | -0.0045 [-0.0083, -0.0009] | -0.0022 [-0.0065, +0.0022] | +0.0000 [-0.0055, +0.0059] | +0.0023 [-0.0049, +0.0098] |
| mean of kept and resampled | -0.0045 [-0.0083, -0.0009] | -0.0027 [-0.0071, +0.0017] | -0.0009 [-0.0064, +0.0049] | +0.0010 [-0.0061, +0.0082] |

