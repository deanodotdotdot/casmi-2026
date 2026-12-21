# Paired readings, no rule applied (rankers/scope.py compare)

Code 540112f-dirty; restricted to /Users/dean/dev/mass-spec/.claude/worktrees/rankers-scope/build/rankers/regroup/dev_glacier_clean.txt; dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (final slice md5 17a8b76f9649527754297aaee448260f).

Command: `.venv/bin/python -I rankers/scope.py compare --model C2=/private/tmp/claude-501/-Users-dean-dev-mass-spec/d02bceaa-a929-4cbc-836a-65ab7011e1f8/scratchpad/main_models/rerank_model_combined3_regroup.json --pair C2 100 combined3 100 --pair combined3_top300 300 combined3 100 --pair combined3_regroup_top300 300 combined3 100 --no-rule --name candidates_vs_combined3`

| pair (a - b) | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B (plain rows) | regrouped, kept | regrouped, resampled | board p2B 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|---|---|
| C2@top100 - combined3@top100 | -0.0086 [-0.0207, +0.0024] | +0.0013 [-0.0133, +0.0149] | -0.0268 [-0.0519, -0.0006] | +0.1526 [+0.1229, +0.1841] | +0.1434 [+0.1133, +0.1734] | -0.0013 [-0.0065, +0.0037] | +0.0135 [+0.0075, +0.0194] | +0.0283 [+0.0202, +0.0363] | +0.0431 [+0.0322, +0.0539] |
| combined3_top300@top300 - combined3@top100 | -0.0044 [-0.0139, +0.0050] | -0.0032 [-0.0151, +0.0093] | +0.0032 [-0.0146, +0.0220] | +0.0606 [+0.0396, +0.0843] | +0.0773 [+0.0513, +0.1025] | -0.0017 [-0.0060, +0.0021] | +0.0052 [+0.0004, +0.0099] | +0.0120 [+0.0059, +0.0183] | +0.0189 [+0.0107, +0.0269] |
| combined3_regroup_top300@top300 - combined3@top100 | -0.0065 [-0.0166, +0.0042] | -0.0156 [-0.0309, +0.0000] | -0.0360 [-0.0593, -0.0124] | +0.2024 [+0.1693, +0.2398] | +0.2156 [+0.1806, +0.2543] | -0.0056 [-0.0109, -0.0008] | +0.0153 [+0.0083, +0.0213] | +0.0362 [+0.0266, +0.0448] | +0.0571 [+0.0443, +0.0688] |

n: class1, refs >= 1 485, class2, would-be A 379, class2, would-be B 230, class2, regrouped would-be B 220; the board's shares p1 0.19, p2A 0.28 (rankers/realistic.py).

## C2@top100 - combined3@top100

Models: C2 `/private/tmp/claude-501/-Users-dean-dev-mass-spec/d02bceaa-a929-4cbc-836a-65ab7011e1f8/scratchpad/main_models/rerank_model_combined3_regroup.json` (md5 `bca588d1fb59e5a23352271ef299ab65`, TOP 100); combined3 `predict/rerank_model_combined3.json` (md5 `e45974868973e3ae93b25f059b24fdd4`, TOP 100).

**C2@top100 - combined3@top100** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | C2@top100 | combined3@top100 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9174 [0.8946, 0.9367] | 0.9260 [0.9046, 0.9433] |
| class2, would-be A | 379 | 0.8542 [0.8207, 0.8825] | 0.8529 [0.8185, 0.8811] |
| class2, would-be B | 230 | 0.7884 [0.7400, 0.8316] | 0.8152 [0.7675, 0.8529] |
| class2, regrouped would-be B | 220 | 0.5270 [0.4690, 0.5818] | 0.3744 [0.3254, 0.4262] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| C2@top100 - combined3@top100 | -0.0086 [-0.0207, +0.0024] | +0.0013 [-0.0133, +0.0149] | -0.0268 [-0.0519, -0.0006] | +0.1526 [+0.1229, +0.1841] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| C2@top100 - combined3@top100 | 0.0231 (485) | 0.0282 (379) | 0.0513 (230) | 0.0612 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| C2@top100 - combined3@top100 | -0.0013 [-0.0065, +0.0037] | +0.0140 [+0.0081, +0.0200] | +0.0293 [+0.0207, +0.0376] | +0.0445 [+0.0329, +0.0560] |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): C2@top100 0.4678, combined3@top100 0.3244; difference +0.1434 [+0.1133, +0.1734].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | -0.0013 [-0.0065, +0.0037] | +0.0140 [+0.0081, +0.0200] | +0.0293 [+0.0207, +0.0376] | +0.0445 [+0.0329, +0.0560] |
| resampled | -0.0013 [-0.0065, +0.0037] | +0.0131 [+0.0070, +0.0190] | +0.0274 [+0.0192, +0.0354] | +0.0418 [+0.0311, +0.0533] |
| mean of kept and resampled | -0.0013 [-0.0065, +0.0037] | +0.0135 [+0.0075, +0.0194] | +0.0283 [+0.0202, +0.0363] | +0.0431 [+0.0322, +0.0539] |

## combined3_top300@top300 - combined3@top100

Models: combined3_top300 `predict/rerank_model_combined3_top300.json` (md5 `09c7d377b69544a14eba3141f6619c09`, TOP 300); combined3 `predict/rerank_model_combined3.json` (md5 `e45974868973e3ae93b25f059b24fdd4`, TOP 100).

**combined3_top300@top300 - combined3@top100** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_top300@top300 | combined3@top100 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9216 [0.8987, 0.9409] | 0.9260 [0.9046, 0.9433] |
| class2, would-be A | 379 | 0.8496 [0.8183, 0.8788] | 0.8529 [0.8185, 0.8811] |
| class2, would-be B | 230 | 0.8184 [0.7719, 0.8565] | 0.8152 [0.7675, 0.8529] |
| class2, regrouped would-be B | 220 | 0.4349 [0.3866, 0.4872] | 0.3744 [0.3254, 0.4262] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_top300@top300 - combined3@top100 | -0.0044 [-0.0139, +0.0050] | -0.0032 [-0.0151, +0.0093] | +0.0032 [-0.0146, +0.0220] | +0.0606 [+0.0396, +0.0843] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_top300@top300 - combined3@top100 | 0.0189 (485) | 0.0244 (379) | 0.0366 (230) | 0.0447 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_top300@top300 - combined3@top100 | -0.0017 [-0.0060, +0.0021] | +0.0043 [-0.0003, +0.0091] | +0.0104 [+0.0044, +0.0165] | +0.0164 [+0.0088, +0.0246] |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_top300@top300 0.4017, combined3@top100 0.3244; difference +0.0773 [+0.0513, +0.1025].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | -0.0017 [-0.0060, +0.0021] | +0.0043 [-0.0003, +0.0091] | +0.0104 [+0.0044, +0.0165] | +0.0164 [+0.0088, +0.0246] |
| resampled | -0.0017 [-0.0060, +0.0021] | +0.0060 [+0.0009, +0.0109] | +0.0137 [+0.0068, +0.0205] | +0.0215 [+0.0126, +0.0306] |
| mean of kept and resampled | -0.0017 [-0.0060, +0.0021] | +0.0052 [+0.0004, +0.0099] | +0.0120 [+0.0059, +0.0183] | +0.0189 [+0.0107, +0.0269] |

## combined3_regroup_top300@top300 - combined3@top100

Models: combined3_regroup_top300 `predict/rerank_model_combined3_regroup_top300.json` (md5 `df7fe8ef0e253916777e1e92dc8cae2c`, TOP 300); combined3 `predict/rerank_model_combined3.json` (md5 `e45974868973e3ae93b25f059b24fdd4`, TOP 100).

**combined3_regroup_top300@top300 - combined3@top100** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup_top300@top300 | combined3@top100 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9195 [0.8976, 0.9387] | 0.9260 [0.9046, 0.9433] |
| class2, would-be A | 379 | 0.8373 [0.8039, 0.8674] | 0.8529 [0.8185, 0.8811] |
| class2, would-be B | 230 | 0.7792 [0.7299, 0.8225] | 0.8152 [0.7675, 0.8529] |
| class2, regrouped would-be B | 220 | 0.5767 [0.5240, 0.6259] | 0.3744 [0.3254, 0.4262] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup_top300@top300 - combined3@top100 | -0.0065 [-0.0166, +0.0042] | -0.0156 [-0.0309, +0.0000] | -0.0360 [-0.0593, -0.0124] | +0.2024 [+0.1693, +0.2398] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup_top300@top300 - combined3@top100 | 0.0208 (485) | 0.0309 (379) | 0.0469 (230) | 0.0705 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup_top300@top300 - combined3@top100 | -0.0056 [-0.0109, -0.0008] | +0.0146 [+0.0075, +0.0206] | +0.0349 [+0.0251, +0.0436] | +0.0551 [+0.0424, +0.0679] |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup_top300@top300 0.54, combined3@top100 0.3244; difference +0.2156 [+0.1806, +0.2543].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | -0.0056 [-0.0109, -0.0008] | +0.0146 [+0.0075, +0.0206] | +0.0349 [+0.0251, +0.0436] | +0.0551 [+0.0424, +0.0679] |
| resampled | -0.0056 [-0.0109, -0.0008] | +0.0160 [+0.0091, +0.0223] | +0.0375 [+0.0280, +0.0465] | +0.0591 [+0.0463, +0.0715] |
| mean of kept and resampled | -0.0056 [-0.0109, -0.0008] | +0.0153 [+0.0083, +0.0213] | +0.0362 [+0.0266, +0.0448] | +0.0571 [+0.0443, +0.0688] |

