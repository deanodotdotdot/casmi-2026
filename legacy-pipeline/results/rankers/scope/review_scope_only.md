# Paired readings, no rule applied (rankers/scope.py compare)

Code 540112f-dirty; restricted to /Users/dean/dev/mass-spec/.claude/worktrees/rankers-scope/build/rankers/regroup/dev_glacier_clean.txt; dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (final slice md5 17a8b76f9649527754297aaee448260f).

Command: `.venv/bin/python -I rankers/scope.py compare --model C0=/private/tmp/claude-501/-Users-dean-dev-mass-spec/d02bceaa-a929-4cbc-836a-65ab7011e1f8/scratchpad/main_models/rerank_model_combined3_plain_800.json --model C1=/private/tmp/claude-501/-Users-dean-dev-mass-spec/d02bceaa-a929-4cbc-836a-65ab7011e1f8/scratchpad/main_models/rerank_model_combined3_regroup_resample_800.json --pair combined3_top300 300 C0 100 --pair combined3_regroup_top300 300 C1 100 --pair C1 100 combined3_regroup 100 --pair C0 100 combined3_plain_dev 100 --no-rule --name review_scope_only`

| pair (a - b) | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B (plain rows) | regrouped, kept | regrouped, resampled | board p2B 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|---|---|
| combined3_top300@top300 - C0@top100 | +0.0026 [-0.0065, +0.0123] | -0.0106 [-0.0227, +0.0001] | +0.0036 [-0.0132, +0.0203] | +0.0113 [-0.0100, +0.0300] | +0.0285 [+0.0053, +0.0515] | -0.0025 [-0.0063, +0.0016] | -0.0005 [-0.0048, +0.0041] | +0.0015 [-0.0038, +0.0072] | +0.0035 [-0.0031, +0.0106] |
| combined3_regroup_top300@top300 - C1@top100 | +0.0015 [-0.0066, +0.0098] | -0.0003 [-0.0111, +0.0112] | +0.0094 [-0.0064, +0.0273] | +0.0542 [+0.0309, +0.0809] | +0.0544 [+0.0307, +0.0798] | +0.0002 [-0.0037, +0.0037] | +0.0056 [+0.0010, +0.0105] | +0.0111 [+0.0050, +0.0177] | +0.0165 [+0.0081, +0.0253] |
| C1@top100 - combined3_regroup@top100 | -0.0006 [-0.0080, +0.0072] | +0.0085 [-0.0011, +0.0185] | +0.0103 [-0.0015, +0.0232] | -0.0134 [-0.0282, -0.0003] | -0.0083 [-0.0216, +0.0051] | +0.0023 [-0.0011, +0.0058] | +0.0012 [-0.0025, +0.0049] | +0.0001 [-0.0040, +0.0044] | -0.0010 [-0.0062, +0.0043] |
| C0@top100 - combined3_plain_dev@top100 | -0.0070 [-0.0167, +0.0024] | +0.0073 [-0.0023, +0.0178] | -0.0004 [-0.0134, +0.0133] | +0.0493 [+0.0306, +0.0719] | +0.0488 [+0.0282, +0.0712] | +0.0007 [-0.0026, +0.0042] | +0.0056 [+0.0017, +0.0095] | +0.0105 [+0.0055, +0.0157] | +0.0154 [+0.0089, +0.0224] |

n: class1, refs >= 1 485, class2, would-be A 379, class2, would-be B 230, class2, regrouped would-be B 220; the board's shares p1 0.19, p2A 0.28 (rankers/realistic.py).

## combined3_top300@top300 - C0@top100

Models: combined3_top300 `predict/rerank_model_combined3_top300.json` (md5 `09c7d377b69544a14eba3141f6619c09`, TOP 300); C0 `/private/tmp/claude-501/-Users-dean-dev-mass-spec/d02bceaa-a929-4cbc-836a-65ab7011e1f8/scratchpad/main_models/rerank_model_combined3_plain_800.json` (md5 `30d5d7770c1bd356eedf26acf9d4524a`, TOP 100).

**combined3_top300@top300 - C0@top100** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_top300@top300 | C0@top100 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9216 [0.8987, 0.9409] | 0.9190 [0.8978, 0.9378] |
| class2, would-be A | 379 | 0.8496 [0.8183, 0.8788] | 0.8602 [0.8273, 0.8879] |
| class2, would-be B | 230 | 0.8184 [0.7719, 0.8565] | 0.8148 [0.7685, 0.8543] |
| class2, regrouped would-be B | 220 | 0.4349 [0.3866, 0.4872] | 0.4237 [0.3702, 0.4788] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_top300@top300 - C0@top100 | +0.0026 [-0.0065, +0.0123] | -0.0106 [-0.0227, +0.0001] | +0.0036 [-0.0132, +0.0203] | +0.0113 [-0.0100, +0.0300] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_top300@top300 - C0@top100 | 0.0188 (485) | 0.0228 (379) | 0.0335 (230) | 0.0400 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_top300@top300 - C0@top100 | -0.0025 [-0.0063, +0.0016] | -0.0013 [-0.0057, +0.0031] | -0.0002 [-0.0057, +0.0054] | +0.0009 [-0.0063, +0.0083] |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_top300@top300 0.4017, C0@top100 0.3731; difference +0.0285 [+0.0053, +0.0515].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | -0.0025 [-0.0063, +0.0016] | -0.0013 [-0.0057, +0.0031] | -0.0002 [-0.0057, +0.0054] | +0.0009 [-0.0063, +0.0083] |
| resampled | -0.0025 [-0.0063, +0.0016] | +0.0004 [-0.0041, +0.0050] | +0.0033 [-0.0025, +0.0094] | +0.0061 [-0.0014, +0.0143] |
| mean of kept and resampled | -0.0025 [-0.0063, +0.0016] | -0.0005 [-0.0048, +0.0041] | +0.0015 [-0.0038, +0.0072] | +0.0035 [-0.0031, +0.0106] |

## combined3_regroup_top300@top300 - C1@top100

Models: combined3_regroup_top300 `predict/rerank_model_combined3_regroup_top300.json` (md5 `df7fe8ef0e253916777e1e92dc8cae2c`, TOP 300); C1 `/private/tmp/claude-501/-Users-dean-dev-mass-spec/d02bceaa-a929-4cbc-836a-65ab7011e1f8/scratchpad/main_models/rerank_model_combined3_regroup_resample_800.json` (md5 `540e5c35319771aa51932ea060f10daa`, TOP 100).

**combined3_regroup_top300@top300 - C1@top100** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup_top300@top300 | C1@top100 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9195 [0.8976, 0.9387] | 0.9180 [0.8963, 0.9374] |
| class2, would-be A | 379 | 0.8373 [0.8039, 0.8674] | 0.8375 [0.8054, 0.8675] |
| class2, would-be B | 230 | 0.7792 [0.7299, 0.8225] | 0.7698 [0.7192, 0.8112] |
| class2, regrouped would-be B | 220 | 0.5767 [0.5240, 0.6259] | 0.5225 [0.4673, 0.5738] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup_top300@top300 - C1@top100 | +0.0015 [-0.0066, +0.0098] | -0.0003 [-0.0111, +0.0112] | +0.0094 [-0.0064, +0.0273] | +0.0542 [+0.0309, +0.0809] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup_top300@top300 - C1@top100 | 0.0164 (485) | 0.0223 (379) | 0.0337 (230) | 0.0500 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup_top300@top300 - C1@top100 | +0.0002 [-0.0037, +0.0037] | +0.0056 [+0.0011, +0.0103] | +0.0110 [+0.0046, +0.0176] | +0.0165 [+0.0076, +0.0254] |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup_top300@top300 0.54, C1@top100 0.4856; difference +0.0544 [+0.0307, +0.0798].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | +0.0002 [-0.0037, +0.0037] | +0.0056 [+0.0011, +0.0103] | +0.0110 [+0.0046, +0.0176] | +0.0165 [+0.0076, +0.0254] |
| resampled | +0.0002 [-0.0037, +0.0037] | +0.0056 [+0.0011, +0.0107] | +0.0111 [+0.0049, +0.0182] | +0.0165 [+0.0082, +0.0259] |
| mean of kept and resampled | +0.0002 [-0.0037, +0.0037] | +0.0056 [+0.0010, +0.0105] | +0.0111 [+0.0050, +0.0177] | +0.0165 [+0.0081, +0.0253] |

## C1@top100 - combined3_regroup@top100

Models: C1 `/private/tmp/claude-501/-Users-dean-dev-mass-spec/d02bceaa-a929-4cbc-836a-65ab7011e1f8/scratchpad/main_models/rerank_model_combined3_regroup_resample_800.json` (md5 `540e5c35319771aa51932ea060f10daa`, TOP 100); combined3_regroup `predict/rerank_model_combined3_regroup.json` (md5 `8e40987f48e30ca446f21ec7972fc0d4`, TOP 100).

**C1@top100 - combined3_regroup@top100** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | C1@top100 | combined3_regroup@top100 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9180 [0.8963, 0.9374] | 0.9186 [0.8970, 0.9364] |
| class2, would-be A | 379 | 0.8375 [0.8054, 0.8675] | 0.8290 [0.7950, 0.8594] |
| class2, would-be B | 230 | 0.7698 [0.7192, 0.8112] | 0.7595 [0.7116, 0.8056] |
| class2, regrouped would-be B | 220 | 0.5225 [0.4673, 0.5738] | 0.5359 [0.4791, 0.5876] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| C1@top100 - combined3_regroup@top100 | -0.0006 [-0.0080, +0.0072] | +0.0085 [-0.0011, +0.0185] | +0.0103 [-0.0015, +0.0232] | -0.0134 [-0.0282, -0.0003] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| C1@top100 - combined3_regroup@top100 | 0.0152 (485) | 0.0196 (379) | 0.0247 (230) | 0.0279 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| C1@top100 - combined3_regroup@top100 | +0.0023 [-0.0011, +0.0058] | +0.0009 [-0.0028, +0.0048] | -0.0004 [-0.0048, +0.0041] | -0.0017 [-0.0070, +0.0036] |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): C1@top100 0.4856, combined3_regroup@top100 0.4939; difference -0.0083 [-0.0216, +0.0051].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | +0.0023 [-0.0011, +0.0058] | +0.0009 [-0.0028, +0.0048] | -0.0004 [-0.0048, +0.0041] | -0.0017 [-0.0070, +0.0036] |
| resampled | +0.0023 [-0.0011, +0.0058] | +0.0014 [-0.0021, +0.0050] | +0.0006 [-0.0037, +0.0048] | -0.0002 [-0.0056, +0.0053] |
| mean of kept and resampled | +0.0023 [-0.0011, +0.0058] | +0.0012 [-0.0025, +0.0049] | +0.0001 [-0.0040, +0.0044] | -0.0010 [-0.0062, +0.0043] |

## C0@top100 - combined3_plain_dev@top100

Models: C0 `/private/tmp/claude-501/-Users-dean-dev-mass-spec/d02bceaa-a929-4cbc-836a-65ab7011e1f8/scratchpad/main_models/rerank_model_combined3_plain_800.json` (md5 `30d5d7770c1bd356eedf26acf9d4524a`, TOP 100); combined3_plain_dev `predict/rerank_model_combined3_plain_dev.json` (md5 `8ed7904f5ca148ee2bc44e3528200046`, TOP 100).

**C0@top100 - combined3_plain_dev@top100** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | C0@top100 | combined3_plain_dev@top100 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9190 [0.8978, 0.9378] | 0.9260 [0.9046, 0.9433] |
| class2, would-be A | 379 | 0.8602 [0.8273, 0.8879] | 0.8529 [0.8185, 0.8811] |
| class2, would-be B | 230 | 0.8148 [0.7685, 0.8543] | 0.8152 [0.7675, 0.8529] |
| class2, regrouped would-be B | 220 | 0.4237 [0.3702, 0.4788] | 0.3744 [0.3254, 0.4262] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| C0@top100 - combined3_plain_dev@top100 | -0.0070 [-0.0167, +0.0024] | +0.0073 [-0.0023, +0.0178] | -0.0004 [-0.0134, +0.0133] | +0.0493 [+0.0306, +0.0719] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| C0@top100 - combined3_plain_dev@top100 | 0.0191 (485) | 0.0201 (379) | 0.0267 (230) | 0.0413 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| C0@top100 - combined3_plain_dev@top100 | +0.0007 [-0.0026, +0.0042] | +0.0056 [+0.0017, +0.0096] | +0.0106 [+0.0053, +0.0160] | +0.0155 [+0.0086, +0.0226] |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): C0@top100 0.3731, combined3_plain_dev@top100 0.3244; difference +0.0488 [+0.0282, +0.0712].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | +0.0007 [-0.0026, +0.0042] | +0.0056 [+0.0017, +0.0096] | +0.0106 [+0.0053, +0.0160] | +0.0155 [+0.0086, +0.0226] |
| resampled | +0.0007 [-0.0026, +0.0042] | +0.0056 [+0.0016, +0.0096] | +0.0105 [+0.0054, +0.0159] | +0.0153 [+0.0084, +0.0225] |
| mean of kept and resampled | +0.0007 [-0.0026, +0.0042] | +0.0056 [+0.0017, +0.0095] | +0.0105 [+0.0055, +0.0157] | +0.0154 [+0.0089, +0.0224] |

