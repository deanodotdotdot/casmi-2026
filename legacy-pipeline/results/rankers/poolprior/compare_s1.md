# Paired readings, no rule applied (rankers/scope.py compare)

Code 7b2c674; restricted to /Users/dean/dev/mass-spec/.claude/worktrees/rankers-poolprior/build/rankers/regroup/dev_glacier_clean.txt; dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (final slice md5 17a8b76f9649527754297aaee448260f).

Command: `.venv/bin/python -I rankers/scope.py compare --pair combined3_regroup_top300_poolprior 300 combined3_regroup_top300 300 --pair combined3_regroup_top300_poolevid 300 combined3_regroup_top300 300 --pair combined3_regroup_top300_poolstruct 300 combined3_regroup_top300 300 --model combined3_regroup_top300_poolprior=build/rankers/poolprior/models/rerank_model_combined3_regroup_top300_poolprior.json --model combined3_regroup_top300_poolevid=build/rankers/poolprior/models/rerank_model_combined3_regroup_top300_poolevid.json --model combined3_regroup_top300_poolstruct=build/rankers/poolprior/models/rerank_model_combined3_regroup_top300_poolstruct.json --oof combined3_regroup_top300_poolprior=build/rankers/poolprior/oof_combined3_regroup_top300_poolprior.parquet --oof combined3_regroup_top300_poolevid=build/rankers/poolprior/oof_combined3_regroup_top300_poolevid.parquet --oof combined3_regroup_top300_poolstruct=build/rankers/poolprior/oof_combined3_regroup_top300_poolstruct.parquet --no-rule --name compare_s1 --out-dir results/rankers/poolprior`

| pair (a - b) | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B (plain rows) | regrouped, kept | regrouped, resampled | board p2B 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|---|---|
| combined3_regroup_top300_poolprior@top300 - combined3_regroup_top300@top300 | -0.1172 [-0.1393, -0.0952] | -0.1008 [-0.1300, -0.0738] | -0.2034 [-0.2425, -0.1660] | +0.0361 [+0.0118, +0.0629] | +0.0573 [+0.0330, +0.0834] | -0.0505 [-0.0620, -0.0399] | -0.0458 [-0.0576, -0.0343] | -0.0411 [-0.0533, -0.0289] | -0.0365 [-0.0493, -0.0229] |
| combined3_regroup_top300_poolevid@top300 - combined3_regroup_top300@top300 | -0.1357 [-0.1596, -0.1132] | -0.1351 [-0.1659, -0.1044] | -0.2188 [-0.2572, -0.1791] | +0.0298 [+0.0030, +0.0573] | +0.0589 [+0.0364, +0.0846] | -0.0636 [-0.0758, -0.0517] | -0.0592 [-0.0716, -0.0472] | -0.0548 [-0.0680, -0.0415] | -0.0503 [-0.0644, -0.0363] |
| combined3_regroup_top300_poolstruct@top300 - combined3_regroup_top300@top300 | -0.0046 [-0.0130, +0.0045] | +0.0097 [-0.0024, +0.0226] | -0.0203 [-0.0400, +0.0005] | +0.0285 [+0.0115, +0.0461] | +0.0417 [+0.0252, +0.0614] | +0.0018 [-0.0023, +0.0066] | +0.0053 [+0.0005, +0.0103] | +0.0089 [+0.0035, +0.0146] | +0.0124 [+0.0061, +0.0192] |

n: class1, refs >= 1 485, class2, would-be A 379, class2, would-be B 230, class2, regrouped would-be B 220; the board's shares p1 0.19, p2A 0.28 (rankers/realistic.py).

## combined3_regroup_top300_poolprior@top300 - combined3_regroup_top300@top300

Models: combined3_regroup_top300_poolprior `/Users/dean/dev/mass-spec/build/rankers/poolprior/models/rerank_model_combined3_regroup_top300_poolprior.json` (md5 `d444703498f3677062656a3a2f3c0b69`, TOP 300); combined3_regroup_top300 `predict/rerank_model_combined3_regroup_top300.json` (md5 `df7fe8ef0e253916777e1e92dc8cae2c`, TOP 300).

**combined3_regroup_top300_poolprior@top300 - combined3_regroup_top300@top300** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup_top300_poolprior@top300 | combined3_regroup_top300@top300 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.8023 [0.7730, 0.8305] | 0.9195 [0.8976, 0.9387] |
| class2, would-be A | 379 | 0.7365 [0.6980, 0.7728] | 0.8373 [0.8039, 0.8674] |
| class2, would-be B | 230 | 0.5758 [0.5278, 0.6262] | 0.7792 [0.7299, 0.8225] |
| class2, regrouped would-be B | 220 | 0.6128 [0.5596, 0.6642] | 0.5767 [0.5240, 0.6259] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup_top300_poolprior@top300 - combined3_regroup_top300@top300 | -0.1172 [-0.1393, -0.0952] | -0.1008 [-0.1300, -0.0738] | -0.2034 [-0.2425, -0.1660] | +0.0361 [+0.0118, +0.0629] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup_top300_poolprior@top300 - combined3_regroup_top300@top300 | 0.0441 (485) | 0.0562 (379) | 0.0765 (230) | 0.0511 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup_top300_poolprior@top300 - combined3_regroup_top300@top300 | -0.0505 [-0.0620, -0.0399] | -0.0469 [-0.0584, -0.0356] | -0.0433 [-0.0558, -0.0305] | -0.0397 [-0.0527, -0.0261] |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup_top300_poolprior@top300 0.5973, combined3_regroup_top300@top300 0.54; difference +0.0573 [+0.0330, +0.0834].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | -0.0505 [-0.0620, -0.0399] | -0.0469 [-0.0584, -0.0356] | -0.0433 [-0.0558, -0.0305] | -0.0397 [-0.0527, -0.0261] |
| resampled | -0.0505 [-0.0620, -0.0399] | -0.0447 [-0.0568, -0.0334] | -0.0390 [-0.0514, -0.0267] | -0.0333 [-0.0464, -0.0192] |
| mean of kept and resampled | -0.0505 [-0.0620, -0.0399] | -0.0458 [-0.0576, -0.0343] | -0.0411 [-0.0533, -0.0289] | -0.0365 [-0.0493, -0.0229] |

## combined3_regroup_top300_poolevid@top300 - combined3_regroup_top300@top300

Models: combined3_regroup_top300_poolevid `/Users/dean/dev/mass-spec/build/rankers/poolprior/models/rerank_model_combined3_regroup_top300_poolevid.json` (md5 `68b55daea260e4e6deb65fb9c49d62a1`, TOP 300); combined3_regroup_top300 `predict/rerank_model_combined3_regroup_top300.json` (md5 `df7fe8ef0e253916777e1e92dc8cae2c`, TOP 300).

**combined3_regroup_top300_poolevid@top300 - combined3_regroup_top300@top300** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup_top300_poolevid@top300 | combined3_regroup_top300@top300 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.7838 [0.7531, 0.8130] | 0.9195 [0.8976, 0.9387] |
| class2, would-be A | 379 | 0.7021 [0.6628, 0.7414] | 0.8373 [0.8039, 0.8674] |
| class2, would-be B | 230 | 0.5604 [0.5091, 0.6126] | 0.7792 [0.7299, 0.8225] |
| class2, regrouped would-be B | 220 | 0.6065 [0.5520, 0.6584] | 0.5767 [0.5240, 0.6259] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup_top300_poolevid@top300 - combined3_regroup_top300@top300 | -0.1357 [-0.1596, -0.1132] | -0.1351 [-0.1659, -0.1044] | -0.2188 [-0.2572, -0.1791] | +0.0298 [+0.0030, +0.0573] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup_top300_poolevid@top300 - combined3_regroup_top300@top300 | 0.0464 (485) | 0.0615 (379) | 0.0781 (230) | 0.0543 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup_top300_poolevid@top300 - combined3_regroup_top300@top300 | -0.0636 [-0.0758, -0.0517] | -0.0606 [-0.0730, -0.0482] | -0.0577 [-0.0709, -0.0441] | -0.0547 [-0.0694, -0.0398] |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup_top300_poolevid@top300 0.5989, combined3_regroup_top300@top300 0.54; difference +0.0589 [+0.0364, +0.0846].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | -0.0636 [-0.0758, -0.0517] | -0.0606 [-0.0730, -0.0482] | -0.0577 [-0.0709, -0.0441] | -0.0547 [-0.0694, -0.0398] |
| resampled | -0.0636 [-0.0758, -0.0517] | -0.0577 [-0.0703, -0.0461] | -0.0518 [-0.0651, -0.0391] | -0.0460 [-0.0603, -0.0322] |
| mean of kept and resampled | -0.0636 [-0.0758, -0.0517] | -0.0592 [-0.0716, -0.0472] | -0.0548 [-0.0680, -0.0415] | -0.0503 [-0.0644, -0.0363] |

## combined3_regroup_top300_poolstruct@top300 - combined3_regroup_top300@top300

Models: combined3_regroup_top300_poolstruct `/Users/dean/dev/mass-spec/build/rankers/poolprior/models/rerank_model_combined3_regroup_top300_poolstruct.json` (md5 `e6096eb05176ecee6cea62aab70e0080`, TOP 300); combined3_regroup_top300 `predict/rerank_model_combined3_regroup_top300.json` (md5 `df7fe8ef0e253916777e1e92dc8cae2c`, TOP 300).

**combined3_regroup_top300_poolstruct@top300 - combined3_regroup_top300@top300** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup_top300_poolstruct@top300 | combined3_regroup_top300@top300 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9148 [0.8917, 0.9341] | 0.9195 [0.8976, 0.9387] |
| class2, would-be A | 379 | 0.8470 [0.8154, 0.8770] | 0.8373 [0.8039, 0.8674] |
| class2, would-be B | 230 | 0.7589 [0.7111, 0.8043] | 0.7792 [0.7299, 0.8225] |
| class2, regrouped would-be B | 220 | 0.6052 [0.5517, 0.6567] | 0.5767 [0.5240, 0.6259] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup_top300_poolstruct@top300 - combined3_regroup_top300@top300 | -0.0046 [-0.0130, +0.0045] | +0.0097 [-0.0024, +0.0226] | -0.0203 [-0.0400, +0.0005] | +0.0285 [+0.0115, +0.0461] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup_top300_poolstruct@top300 - combined3_regroup_top300@top300 | 0.0175 (485) | 0.0250 (379) | 0.0405 (230) | 0.0346 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup_top300_poolstruct@top300 - combined3_regroup_top300@top300 | +0.0018 [-0.0023, +0.0066] | +0.0047 [-0.0001, +0.0099] | +0.0075 [+0.0020, +0.0134] | +0.0104 [+0.0034, +0.0172] |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup_top300_poolstruct@top300 0.5817, combined3_regroup_top300@top300 0.54; difference +0.0417 [+0.0252, +0.0614].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | +0.0018 [-0.0023, +0.0066] | +0.0047 [-0.0001, +0.0099] | +0.0075 [+0.0020, +0.0134] | +0.0104 [+0.0034, +0.0172] |
| resampled | +0.0018 [-0.0023, +0.0066] | +0.0060 [+0.0013, +0.0110] | +0.0102 [+0.0049, +0.0161] | +0.0143 [+0.0078, +0.0216] |
| mean of kept and resampled | +0.0018 [-0.0023, +0.0066] | +0.0053 [+0.0005, +0.0103] | +0.0089 [+0.0035, +0.0146] | +0.0124 [+0.0061, +0.0192] |

