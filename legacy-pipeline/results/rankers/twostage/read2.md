# Two-stage re-ranker on tier 1, second iteration (GLACIER-clean dev set)

Code 14b0a17; build/rankers/regroup/dev_glacier_clean.txt: tier 1 1619 molecules, regrouped 220; dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f). Orders: two-stage: predict/rerank_model_leakfree2.json + rerank.adjust (results/rankers/twostage/adjust_fit2.json); combined3: predict/rerank_model_combined3.json (shipped); stage 1: predict/rerank_model_leakfree2.json; plain twin: predict/rerank_model_leakfree_plain.json; stage 1 (first): predict/rerank_model_leakfree.json; stage 1 (400 control): predict/rerank_model_leakfree400.json; two-stage (first): predict/rerank_model_leakfree.json + results/rankers/twostage/adjust_fit.json.

**Headline: the realistic readings** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | two-stage | combined3 | stage 1 | plain twin | stage 1 (first) | stage 1 (400 control) | two-stage (first) |
|---|---|---|---|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9081 [0.8857, 0.9272] | 0.9260 [0.9046, 0.9433] | 0.9046 [0.8828, 0.9243] | 0.9140 [0.8913, 0.9337] | 0.9054 [0.8833, 0.9252] | 0.9058 [0.8832, 0.9257] | 0.9084 [0.8862, 0.9276] |
| class2, would-be A | 379 | 0.8384 [0.8056, 0.8707] | 0.8529 [0.8185, 0.8811] | 0.8165 [0.7824, 0.8488] | 0.8326 [0.7987, 0.8634] | 0.8112 [0.7775, 0.8434] | 0.8256 [0.7919, 0.8570] | 0.8363 [0.8021, 0.8679] |
| class2, would-be B | 230 | 0.7875 [0.7392, 0.8300] | 0.8152 [0.7675, 0.8529] | 0.7573 [0.7058, 0.8044] | 0.7890 [0.7418, 0.8317] | 0.7552 [0.7041, 0.8012] | 0.7647 [0.7140, 0.8095] | 0.7891 [0.7418, 0.8308] |
| class2, regrouped would-be B | 220 | 0.5225 [0.4668, 0.5747] | 0.3744 [0.3254, 0.4262] | 0.4812 [0.4270, 0.5325] | 0.3184 [0.2745, 0.3621] | 0.4837 [0.4299, 0.5367] | 0.4752 [0.4219, 0.5260] | 0.5286 [0.4726, 0.5813] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| two-stage - combined3 | -0.0179 [-0.0308, -0.0060] | -0.0145 [-0.0312, +0.0007] | -0.0278 [-0.0500, -0.0052] | +0.1481 [+0.1118, +0.1869] |
| two-stage - stage 1 | +0.0035 [-0.0027, +0.0094] | +0.0219 [+0.0107, +0.0347] | +0.0302 [+0.0124, +0.0481] | +0.0413 [+0.0203, +0.0653] |
| stage 1 - plain twin | -0.0094 [-0.0198, -0.0002] | -0.0160 [-0.0276, -0.0047] | -0.0317 [-0.0538, -0.0114] | +0.1628 [+0.1263, +0.2022] |
| stage 1 - combined3 | -0.0214 [-0.0348, -0.0081] | -0.0364 [-0.0578, -0.0184] | -0.0579 [-0.0868, -0.0300] | +0.1068 [+0.0689, +0.1453] |
| stage 1 - stage 1 (first) | -0.0008 [-0.0041, +0.0022] | +0.0053 [+0.0009, +0.0111] | +0.0021 [-0.0065, +0.0114] | -0.0026 [-0.0104, +0.0051] |
| stage 1 (first) - stage 1 (400 control) | -0.0004 [-0.0059, +0.0057] | -0.0143 [-0.0260, -0.0030] | -0.0095 [-0.0281, +0.0095] | +0.0085 [-0.0027, +0.0215] |
| stage 1 - stage 1 (400 control) | -0.0012 [-0.0059, +0.0038] | -0.0091 [-0.0190, +0.0006] | -0.0074 [-0.0243, +0.0106] | +0.0060 [-0.0009, +0.0160] |
| two-stage - two-stage (first) | -0.0003 [-0.0020, +0.0017] | +0.0022 [-0.0067, +0.0113] | -0.0016 [-0.0100, +0.0072] | -0.0061 [-0.0179, +0.0055] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| two-stage - combined3 | 0.0248 (485) | 0.0319 (379) | 0.0448 (230) | 0.0751 (220) |
| two-stage - stage 1 | 0.0121 (485) | 0.0240 (379) | 0.0357 (230) | 0.0450 (220) |
| stage 1 - plain twin | 0.0196 (485) | 0.0229 (379) | 0.0424 (230) | 0.0759 (220) |
| stage 1 - combined3 | 0.0267 (485) | 0.0394 (379) | 0.0568 (230) | 0.0764 (220) |
| stage 1 - stage 1 (first) | 0.0063 (485) | 0.0102 (379) | 0.0179 (230) | 0.0155 (220) |
| stage 1 (first) - stage 1 (400 control) | 0.0116 (485) | 0.0230 (379) | 0.0376 (230) | 0.0242 (220) |
| stage 1 - stage 1 (400 control) | 0.0097 (485) | 0.0196 (379) | 0.0349 (230) | 0.0169 (220) |
| two-stage - two-stage (first) | 0.0037 (485) | 0.0180 (379) | 0.0172 (230) | 0.0234 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| two-stage - combined3 | -0.0075 [-0.0127, -0.0023] | +0.0074 [+0.0007, +0.0137] | +0.0222 [+0.0128, +0.0316] | +0.0370 [+0.0243, +0.0501] |
| two-stage - stage 1 | +0.0068 [+0.0032, +0.0107] | +0.0109 [+0.0068, +0.0153] | +0.0151 [+0.0093, +0.0211] | +0.0192 [+0.0116, +0.0273] |
| stage 1 - plain twin | -0.0063 [-0.0105, -0.0028] | +0.0100 [+0.0036, +0.0153] | +0.0263 [+0.0167, +0.0350] | +0.0426 [+0.0292, +0.0545] |
| stage 1 - combined3 | -0.0143 [-0.0205, -0.0082] | -0.0036 [-0.0111, +0.0037] | +0.0071 [-0.0032, +0.0170] | +0.0178 [+0.0043, +0.0305] |
| stage 1 - stage 1 (first) | +0.0013 [+0.0000, +0.0030] | +0.0011 [-0.0005, +0.0030] | +0.0008 [-0.0013, +0.0031] | +0.0005 [-0.0022, +0.0033] |
| stage 1 (first) - stage 1 (400 control) | -0.0041 [-0.0079, -0.0007] | -0.0032 [-0.0073, +0.0002] | -0.0024 [-0.0068, +0.0017] | -0.0015 [-0.0066, +0.0035] |
| stage 1 - stage 1 (400 control) | -0.0028 [-0.0059, +0.0002] | -0.0022 [-0.0055, +0.0008] | -0.0016 [-0.0055, +0.0018] | -0.0010 [-0.0052, +0.0028] |
| two-stage - two-stage (first) | +0.0005 [-0.0020, +0.0031] | -0.0001 [-0.0028, +0.0028] | -0.0007 [-0.0041, +0.0029] | -0.0013 [-0.0054, +0.0031] |

| rule (two-stage - combined3) | difference | holds |
|---|---|---|
| would-be A class2 >= -0.01 | -0.0145 [-0.0312, +0.0007] | no |
| class1 (refs >= 1) >= -0.01 | -0.0179 [-0.0308, -0.0060] | no |
| regrouped class2 >= +0.05, interval above 0 | +0.1481 [+0.1118, +0.1869] | yes |

**Candidate: no.**

Regrouped resample table (build/merge/rerank_t1_retier_resample.parquet, n = 220): two-stage 0.4957, combined3 0.3243, stage 1 0.4642, plain twin 0.2788, stage 1 (first) 0.4686, stage 1 (400 control) 0.4495, two-stage (first) 0.5035; two-stage - combined3 +0.1714 [+0.1383, +0.2069]; two-stage - stage 1 +0.0315 [+0.0100, +0.0557]; stage 1 - plain twin +0.1855 [+0.1512, +0.2224]; stage 1 - combined3 +0.1399 [+0.1063, +0.1741]; stage 1 - stage 1 (first) -0.0044 [-0.0129, +0.0032]; stage 1 (first) - stage 1 (400 control) +0.0191 [+0.0064, +0.0339]; stage 1 - stage 1 (400 control) +0.0147 [+0.0053, +0.0259]; two-stage - two-stage (first) -0.0078 [-0.0179, -0.0002].

| tier 1, all conditions (MRR@25) | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|---|---|
| two-stage | 0.6308 | 0.624 | 0.6294 | 0.6338 | 0.6108 | 0.3705 |
| combined3 | 0.6551 | 0.6471 | 0.6502 | 0.6548 | 0.6374 | 0.386 |
| stage 1 | 0.6111 | 0.5949 | 0.6027 | 0.6094 | 0.5749 | 0.3522 |
| plain twin | 0.6288 | 0.6171 | 0.6236 | 0.6273 | 0.6001 | 0.3658 |
| stage 1 (first) | 0.6112 | 0.594 | 0.6024 | 0.6072 | 0.5725 | 0.3512 |
| stage 1 (400 control) | 0.6127 | 0.5983 | 0.6048 | 0.611 | 0.5804 | 0.3547 |
| two-stage (first) | 0.6332 | 0.6283 | 0.632 | 0.6346 | 0.6145 | 0.3724 |
