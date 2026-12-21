# Wider scope against TOP 100 (rankers/scope.py compare)

Code 097997a-dirty; restricted to /Users/dean/dev/mass-spec/.claude/worktrees/rankers-stack3/build/rankers/regroup/dev_glacier_clean.txt; dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (final slice md5 17a8b76f9649527754297aaee448260f).

Command: `.venv/bin/python -I rankers/scope.py compare --pair combined3_regroup_top300_b75_poolstruct_glacier2 300:b75 combined3_regroup_top300_poolstruct 300 --pair combined3_regroup_top300_b75_poolstruct_glacier2 300:b75 combined3_regroup_top300 300 --pair combined3_regroup_top300_b75_poolstruct_glacier2 300:b75 combined3_regroup_top300_b75 300:b75 --oof combined3_regroup_top300_b75_poolstruct_glacier2=build/rankers/stack3/oof_combined3_regroup_top300_b75_poolstruct_glacier2.parquet --oof combined3_regroup_top300_poolstruct=build/rankers/poolprior/oof_combined3_regroup_top300_poolstruct.parquet --oof combined3_regroup_top300=build/rankers/scope/oof_combined3_regroup_top300.parquet --oof combined3_regroup_top300_b75=build/rankers/b75/oof_combined3_regroup_top300_b75.parquet --model combined3_regroup_top300_b75_poolstruct_glacier2=build/rankers/stack3/models/rerank_model_combined3_regroup_top300_b75_poolstruct_glacier2.json --model combined3_regroup_top300_b75=build/rankers/b75/models/rerank_model_combined3_regroup_top300_b75.json --name compare --out-dir results/rankers/stack3`

| pair (a - b) | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B (plain rows) | regrouped, kept | regrouped, resampled | board p2B 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|---|---|---|
| combined3_regroup_top300_b75_poolstruct_glacier2@top300:b75 - combined3_regroup_top300_poolstruct@top300 | +0.0144 [+0.0038, +0.0247] | -0.0029 [-0.0168, +0.0103] | +0.0204 [-0.0005, +0.0410] | -0.0101 [-0.0315, +0.0106] | -0.0236 [-0.0460, -0.0032] | +0.0019 [-0.0032, +0.0068] | +0.0002 [-0.0052, +0.0055] | -0.0014 [-0.0080, +0.0047] | -0.0031 [-0.0111, +0.0048] |
| combined3_regroup_top300_b75_poolstruct_glacier2@top300:b75 - combined3_regroup_top300@top300 | +0.0097 [+0.0010, +0.0201] | +0.0068 [-0.0035, +0.0173] | +0.0001 [-0.0215, +0.0210] | +0.0183 [-0.0044, +0.0417] | +0.0181 [-0.0036, +0.0414] | +0.0038 [-0.0001, +0.0074] | +0.0056 [+0.0011, +0.0099] | +0.0074 [+0.0016, +0.0131] | +0.0092 [+0.0014, +0.0165] |
| combined3_regroup_top300_b75_poolstruct_glacier2@top300:b75 - combined3_regroup_top300_b75@top300:b75 | +0.0091 [+0.0025, +0.0171] | +0.0226 [+0.0090, +0.0362] | +0.0102 [-0.0085, +0.0285] | -0.0212 [-0.0407, -0.0041] | -0.0293 [-0.0494, -0.0111] | +0.0081 [+0.0037, +0.0126] | +0.0055 [+0.0007, +0.0102] | +0.0030 [-0.0028, +0.0084] | +0.0005 [-0.0067, +0.0068] |

n: class1, refs >= 1 485, class2, would-be A 379, class2, would-be B 230, class2, regrouped would-be B 220; the board's shares p1 0.19, p2A 0.28 (rankers/realistic.py).

## combined3_regroup_top300_b75_poolstruct_glacier2@top300:b75 - combined3_regroup_top300_poolstruct@top300

Models: combined3_regroup_top300_b75_poolstruct_glacier2 `/Users/dean/dev/mass-spec/build/rankers/stack3/models/rerank_model_combined3_regroup_top300_b75_poolstruct_glacier2.json` (md5 `5be44889a83923c3dbe775b3d0f65fa2`, TOP 300, tables tagged b75); combined3_regroup_top300_poolstruct `predict/rerank_model_combined3_regroup_top300_poolstruct.json` (md5 `e6096eb05176ecee6cea62aab70e0080`, TOP 300).

Tier 2 out of fold, plain rows (n = 699): 20/40/40 +0.0021 [-0.0036, +0.0080], class1 -0.0010 [-0.0102, +0.0084], class2 +0.0059 [-0.0067, +0.0185].

Tier 2 out of fold, regrouped lists (n = 682): class2 -0.0071 [-0.0193, +0.0052].

**combined3_regroup_top300_b75_poolstruct_glacier2@top300:b75 - combined3_regroup_top300_poolstruct@top300** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup_top300_b75_poolstruct_glacier2@top300:b75 | combined3_regroup_top300_poolstruct@top300 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9292 [0.9094, 0.9471] | 0.9148 [0.8917, 0.9341] |
| class2, would-be A | 379 | 0.8441 [0.8104, 0.8731] | 0.8470 [0.8154, 0.8770] |
| class2, would-be B | 230 | 0.7793 [0.7308, 0.8226] | 0.7589 [0.7111, 0.8043] |
| class2, regrouped would-be B | 220 | 0.5951 [0.5400, 0.6437] | 0.6052 [0.5517, 0.6567] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup_top300_b75_poolstruct_glacier2@top300:b75 - combined3_regroup_top300_poolstruct@top300 | +0.0144 [+0.0038, +0.0247] | -0.0029 [-0.0168, +0.0103] | +0.0204 [-0.0005, +0.0410] | -0.0101 [-0.0315, +0.0106] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup_top300_b75_poolstruct_glacier2@top300:b75 - combined3_regroup_top300_poolstruct@top300 | 0.0209 (485) | 0.0271 (379) | 0.0415 (230) | 0.0421 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup_top300_b75_poolstruct_glacier2@top300:b75 - combined3_regroup_top300_poolstruct@top300 | +0.0019 [-0.0032, +0.0068] | +0.0009 [-0.0046, +0.0063] | -0.0001 [-0.0067, +0.0062] | -0.0011 [-0.0090, +0.0066] |

| first rule (record only) | difference | holds |
|---|---|---|
| regrouped class2 >= +0.03, interval above 0 | -0.0101 [-0.0315, 0.0106] | no |
| would-be A class2 >= -0.01 | -0.0029 | yes |
| class 1 (refs >= 1) >= -0.01 | +0.0144 | yes |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup_top300_b75_poolstruct_glacier2@top300:b75 0.5581, combined3_regroup_top300_poolstruct@top300 0.5817; difference -0.0236 [-0.0460, -0.0032].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | +0.0019 [-0.0032, +0.0068] | +0.0009 [-0.0046, +0.0063] | -0.0001 [-0.0067, +0.0062] | -0.0011 [-0.0090, +0.0066] |
| resampled | +0.0019 [-0.0032, +0.0068] | -0.0004 [-0.0061, +0.0048] | -0.0028 [-0.0095, +0.0038] | -0.0052 [-0.0137, +0.0032] |
| mean of kept and resampled | +0.0019 [-0.0032, +0.0068] | +0.0002 [-0.0052, +0.0055] | -0.0014 [-0.0080, +0.0047] | -0.0031 [-0.0111, +0.0048] |

| amended rule (decides) | value | holds |
|---|---|---|
| board at p2B 0.2 > 0, interval above 0 | -0.0014 [-0.008, 0.0047] (mean of kept and resampled) | no |
| would-be A class2 >= -0.03 | -0.0029 | yes |
| class 1 (refs >= 1) >= -0.03 | +0.0144 | yes |

First rule (for the record): not met. Adopted under the amended rule: **no**.

## combined3_regroup_top300_b75_poolstruct_glacier2@top300:b75 - combined3_regroup_top300@top300

Models: combined3_regroup_top300_b75_poolstruct_glacier2 `/Users/dean/dev/mass-spec/build/rankers/stack3/models/rerank_model_combined3_regroup_top300_b75_poolstruct_glacier2.json` (md5 `5be44889a83923c3dbe775b3d0f65fa2`, TOP 300, tables tagged b75); combined3_regroup_top300 `predict/rerank_model_combined3_regroup_top300.json` (md5 `df7fe8ef0e253916777e1e92dc8cae2c`, TOP 300).

Tier 2 out of fold, plain rows (n = 699): 20/40/40 -0.0003 [-0.0067, +0.0065], class1 +0.0012 [-0.0091, +0.0124], class2 -0.0015 [-0.0149, +0.0132].

Tier 2 out of fold, regrouped lists (n = 682): class2 +0.0210 [+0.0089, +0.0339].

**combined3_regroup_top300_b75_poolstruct_glacier2@top300:b75 - combined3_regroup_top300@top300** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup_top300_b75_poolstruct_glacier2@top300:b75 | combined3_regroup_top300@top300 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9292 [0.9094, 0.9471] | 0.9195 [0.8976, 0.9387] |
| class2, would-be A | 379 | 0.8441 [0.8104, 0.8731] | 0.8373 [0.8039, 0.8674] |
| class2, would-be B | 230 | 0.7793 [0.7308, 0.8226] | 0.7792 [0.7299, 0.8225] |
| class2, regrouped would-be B | 220 | 0.5951 [0.5400, 0.6437] | 0.5767 [0.5240, 0.6259] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup_top300_b75_poolstruct_glacier2@top300:b75 - combined3_regroup_top300@top300 | +0.0097 [+0.0010, +0.0201] | +0.0068 [-0.0035, +0.0173] | +0.0001 [-0.0215, +0.0210] | +0.0183 [-0.0044, +0.0417] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup_top300_b75_poolstruct_glacier2@top300:b75 - combined3_regroup_top300@top300 | 0.0191 (485) | 0.0208 (379) | 0.0425 (230) | 0.0461 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup_top300_b75_poolstruct_glacier2@top300:b75 - combined3_regroup_top300@top300 | +0.0038 [-0.0001, +0.0074] | +0.0056 [+0.0010, +0.0098] | +0.0074 [+0.0013, +0.0131] | +0.0093 [+0.0013, +0.0164] |

| first rule (record only) | difference | holds |
|---|---|---|
| regrouped class2 >= +0.03, interval above 0 | +0.0183 [-0.0044, 0.0417] | no |
| would-be A class2 >= -0.01 | +0.0068 | yes |
| class 1 (refs >= 1) >= -0.01 | +0.0097 | yes |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup_top300_b75_poolstruct_glacier2@top300:b75 0.5581, combined3_regroup_top300@top300 0.54; difference +0.0181 [-0.0036, +0.0414].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | +0.0038 [-0.0001, +0.0074] | +0.0056 [+0.0010, +0.0098] | +0.0074 [+0.0013, +0.0131] | +0.0093 [+0.0013, +0.0164] |
| resampled | +0.0038 [-0.0001, +0.0074] | +0.0056 [+0.0012, +0.0099] | +0.0074 [+0.0015, +0.0134] | +0.0092 [+0.0013, +0.0169] |
| mean of kept and resampled | +0.0038 [-0.0001, +0.0074] | +0.0056 [+0.0011, +0.0099] | +0.0074 [+0.0016, +0.0131] | +0.0092 [+0.0014, +0.0165] |

| amended rule (decides) | value | holds |
|---|---|---|
| board at p2B 0.2 > 0, interval above 0 | +0.0074 [0.0016, 0.0131] (mean of kept and resampled) | yes |
| would-be A class2 >= -0.03 | +0.0068 | yes |
| class 1 (refs >= 1) >= -0.03 | +0.0097 | yes |

First rule (for the record): not met. Adopted under the amended rule: **yes**.

## combined3_regroup_top300_b75_poolstruct_glacier2@top300:b75 - combined3_regroup_top300_b75@top300:b75

Models: combined3_regroup_top300_b75_poolstruct_glacier2 `/Users/dean/dev/mass-spec/build/rankers/stack3/models/rerank_model_combined3_regroup_top300_b75_poolstruct_glacier2.json` (md5 `5be44889a83923c3dbe775b3d0f65fa2`, TOP 300, tables tagged b75); combined3_regroup_top300_b75 `/Users/dean/dev/mass-spec/build/rankers/b75/models/rerank_model_combined3_regroup_top300_b75.json` (md5 `28c2ccfd460495c403504b4f15ae9ab8`, TOP 300, tables tagged b75).

Tier 2 out of fold, plain rows (n = 699): 20/40/40 +0.0026 [-0.0028, +0.0079], class1 +0.0006 [-0.0084, +0.0086], class2 +0.0061 [-0.0060, +0.0182].

Tier 2 out of fold, regrouped lists (n = 682): class2 +0.0168 [+0.0055, +0.0283].

**combined3_regroup_top300_b75_poolstruct_glacier2@top300:b75 - combined3_regroup_top300_b75@top300:b75** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | combined3_regroup_top300_b75_poolstruct_glacier2@top300:b75 | combined3_regroup_top300_b75@top300:b75 |
|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9292 [0.9094, 0.9471] | 0.9201 [0.8997, 0.9383] |
| class2, would-be A | 379 | 0.8441 [0.8104, 0.8731] | 0.8215 [0.7848, 0.8532] |
| class2, would-be B | 230 | 0.7793 [0.7308, 0.8226] | 0.7691 [0.7204, 0.8131] |
| class2, regrouped would-be B | 220 | 0.5951 [0.5400, 0.6437] | 0.6163 [0.5631, 0.6636] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| combined3_regroup_top300_b75_poolstruct_glacier2@top300:b75 - combined3_regroup_top300_b75@top300:b75 | +0.0091 [+0.0025, +0.0171] | +0.0226 [+0.0090, +0.0362] | +0.0102 [-0.0085, +0.0285] | -0.0212 [-0.0407, -0.0041] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| combined3_regroup_top300_b75_poolstruct_glacier2@top300:b75 - combined3_regroup_top300_b75@top300:b75 | 0.0146 (485) | 0.0272 (379) | 0.0370 (230) | 0.0366 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| combined3_regroup_top300_b75_poolstruct_glacier2@top300:b75 - combined3_regroup_top300_b75@top300:b75 | +0.0081 [+0.0037, +0.0126] | +0.0059 [+0.0011, +0.0105] | +0.0038 [-0.0018, +0.0091] | +0.0017 [-0.0051, +0.0080] |

| first rule (record only) | difference | holds |
|---|---|---|
| regrouped class2 >= +0.03, interval above 0 | -0.0212 [-0.0407, -0.0041] | no |
| would-be A class2 >= -0.01 | +0.0226 | yes |
| class 1 (refs >= 1) >= -0.01 | +0.0091 | yes |

Regrouped would-be B with the counts resampled (n = 220, not in the rule): combined3_regroup_top300_b75_poolstruct_glacier2@top300:b75 0.5581, combined3_regroup_top300_b75@top300:b75 0.5874; difference -0.0293 [-0.0494, -0.0111].

| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| kept | +0.0081 [+0.0037, +0.0126] | +0.0059 [+0.0011, +0.0105] | +0.0038 [-0.0018, +0.0091] | +0.0017 [-0.0051, +0.0080] |
| resampled | +0.0081 [+0.0037, +0.0126] | +0.0051 [+0.0004, +0.0098] | +0.0022 [-0.0040, +0.0076] | -0.0007 [-0.0083, +0.0058] |
| mean of kept and resampled | +0.0081 [+0.0037, +0.0126] | +0.0055 [+0.0007, +0.0102] | +0.0030 [-0.0028, +0.0084] | +0.0005 [-0.0067, +0.0068] |

| amended rule (decides) | value | holds |
|---|---|---|
| board at p2B 0.2 > 0, interval above 0 | +0.0030 [-0.0028, 0.0084] (mean of kept and resampled) | no |
| would-be A class2 >= -0.03 | +0.0226 | yes |
| class 1 (refs >= 1) >= -0.03 | +0.0091 | yes |

First rule (for the record): not met. Adopted under the amended rule: **no**.

