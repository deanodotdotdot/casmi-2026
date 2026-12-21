# Paired readings, no rule applied (rankers/scope.py compare)

Code 298dfe1; restricted to build/rankers/regroup/dev_glacier_clean.txt; dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (final slice md5 17a8b76f9649527754297aaee448260f).

Command: `.venv/bin/python -I rankers/scope.py compare --pair combined3_regroup_top300_poolstruct_gate 300 combined3_regroup_top300_poolstruct 300 --model combined3_regroup_top300_poolstruct_gate=build/rankers/gate/models/rerank_model_combined3_regroup_top300_poolstruct_gate.json --oof combined3_regroup_top300_poolstruct_gate=build/rankers/gate/oof_combined3_regroup_top300_poolstruct_gate.parquet --oof combined3_regroup_top300_poolstruct=build/rankers/poolprior/oof_combined3_regroup_top300_poolstruct.parquet --keep-ids build/rankers/regroup/dev_glacier_clean.txt --no-rule --name compare_fix1 --out-dir results/rankers/gate`

| pair (a - b) | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B (plain rows) | regrouped, kept | regrouped, resampled | board p2B 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|---|---|
| combined3_regroup_top300_poolstruct_gate@top300 - combined3_regroup_top300_poolstruct@top300 | +0.0069 [-0.0007, +0.0143] | -0.0116 [-0.0226, -0.0013] | +0.0197 [+0.0027, +0.0369] | -0.0136 [-0.0315, +0.0060] | -0.0307 [-0.0470, -0.0130] | -0.0019 [-0.0059, +0.0017] | -0.0041 [-0.0083, -0.0001] | -0.0064 [-0.0111, -0.0014] | -0.0086 [-0.0145, -0.0022] |

n: class1, refs >= 1 485, class2, would-be A 379, class2, would-be B 230, class2, regrouped would-be B 220; the board's shares p1 0.19, p2A 0.28 (rankers/realistic.py).

## combined3_regroup_top300_poolstruct_gate@top300 - combined3_regroup_top300_poolstruct@top300

Models: combined3_regroup_top300_poolstruct_gate `/Users/dean/dev/mass-spec/build/rankers/gate/models/rerank_model_combined3_regroup_top300_poolstruct_gate.json` (md5 `e98fc4cea227d243ff62b1758341d758`, TOP 300); combined3_regroup_top300_poolstruct `predict/rerank_model_combined3_regroup_top300_poolstruct.json` (md5 `e6096eb05176ecee6cea62aab70e0080`, TOP 300).

Tier 2 out of fold, plain rows (n = 699): 20/40/40 -0.0016 [-0.0055, +0.0021], class1 -0.0065 [-0.0140, +0.0010], class2 -0.0008 [-0.0093, +0.0072].

Tier 2 out of fold, regrouped lists (n = 682): class2 +0.0081 [-0.0028, +0.0205].

**combined3_regroup_top300_poolstruct_gate@top300 - combined3_regroup_top300_poolstruct@top300** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup_top300_poolstruct_gate@top300 | combined3_regroup_top300_poolstruct@top300 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9218 [0.8999, 0.9395] | 0.9148 [0.8917, 0.9341] |
| class2, would-be A | 379 | 0.8354 [0.8025, 0.8649] | 0.8470 [0.8154, 0.8770] |
| class2, would-be B | 230 | 0.7786 [0.7288, 0.8205] | 0.7589 [0.7111, 0.8043] |
| class2, regrouped would-be B | 220 | 0.5916 [0.5384, 0.6414] | 0.6052 [0.5517, 0.6567] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup_top300_poolstruct_gate@top300 - combined3_regroup_top300_poolstruct@top300 | +0.0069 [-0.0007, +0.0143] | -0.0116 [-0.0226, -0.0013] | +0.0197 [+0.0027, +0.0369] | -0.0136 [-0.0315, +0.0060] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup_top300_poolstruct_gate@top300 - combined3_regroup_top300_poolstruct@top300 | 0.0150 (485) | 0.0213 (379) | 0.0342 (230) | 0.0375 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup_top300_poolstruct_gate@top300 - combined3_regroup_top300_poolstruct@top300 | -0.0019 [-0.0059, +0.0017] | -0.0033 [-0.0074, +0.0008] | -0.0047 [-0.0098, +0.0004] | -0.0060 [-0.0127, +0.0006] |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup_top300_poolstruct_gate@top300 0.551, combined3_regroup_top300_poolstruct@top300 0.5817; difference -0.0307 [-0.0470, -0.0130].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | -0.0019 [-0.0059, +0.0017] | -0.0033 [-0.0074, +0.0008] | -0.0047 [-0.0098, +0.0004] | -0.0060 [-0.0127, +0.0006] |
| resampled | -0.0019 [-0.0059, +0.0017] | -0.0050 [-0.0091, -0.0008] | -0.0081 [-0.0133, -0.0028] | -0.0111 [-0.0176, -0.0045] |
| mean of kept and resampled | -0.0019 [-0.0059, +0.0017] | -0.0041 [-0.0083, -0.0001] | -0.0064 [-0.0111, -0.0014] | -0.0086 [-0.0145, -0.0022] |

