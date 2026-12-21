# Two-stage re-ranker on tier 1 (GLACIER-clean dev set)

Code ce8fbda; build/rankers/regroup/dev_glacier_clean.txt: tier 1 1619 molecules, regrouped 220; dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f). Orders: two-stage: predict/rerank_model_leakfree.json + rerank.adjust (results/rankers/twostage/adjust_fit.json); combined3: predict/rerank_model_combined3.json (shipped); stage 1: predict/rerank_model_leakfree.json; plain twin: predict/rerank_model_leakfree_plain.json.

**Headline: the realistic readings** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | two-stage | combined3 | stage 1 | plain twin |
|---|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9084 [0.8862, 0.9276] | 0.9260 [0.9046, 0.9433] | 0.9054 [0.8833, 0.9252] | 0.9140 [0.8913, 0.9337] |
| class2, would-be A | 379 | 0.8363 [0.8021, 0.8679] | 0.8529 [0.8185, 0.8811] | 0.8112 [0.7775, 0.8434] | 0.8326 [0.7987, 0.8634] |
| class2, would-be B | 230 | 0.7891 [0.7418, 0.8308] | 0.8152 [0.7675, 0.8529] | 0.7552 [0.7041, 0.8012] | 0.7890 [0.7418, 0.8317] |
| class2, regrouped would-be B | 220 | 0.5286 [0.4726, 0.5813] | 0.3744 [0.3254, 0.4262] | 0.4837 [0.4299, 0.5367] | 0.3184 [0.2745, 0.3621] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| two-stage - combined3 | -0.0176 [-0.0306, -0.0055] | -0.0166 [-0.0334, -0.0013] | -0.0261 [-0.0491, -0.0032] | +0.1542 [+0.1171, +0.1937] |
| two-stage - stage 1 | +0.0030 [-0.0037, +0.0094] | +0.0250 [+0.0097, +0.0411] | +0.0339 [+0.0148, +0.0544] | +0.0448 [+0.0197, +0.0735] |
| stage 1 - plain twin | -0.0086 [-0.0195, +0.0008] | -0.0213 [-0.0327, -0.0102] | -0.0338 [-0.0551, -0.0139] | +0.1654 [+0.1284, +0.2032] |
| stage 1 - combined3 | -0.0206 [-0.0339, -0.0077] | -0.0416 [-0.0632, -0.0227] | -0.0600 [-0.0893, -0.0316] | +0.1094 [+0.0710, +0.1484] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| two-stage - combined3 | 0.0251 (485) | 0.0321 (379) | 0.0459 (230) | 0.0766 (220) |
| two-stage - stage 1 | 0.0131 (485) | 0.0314 (379) | 0.0396 (230) | 0.0538 (220) |
| stage 1 - plain twin | 0.0203 (485) | 0.0225 (379) | 0.0412 (230) | 0.0748 (220) |
| stage 1 - combined3 | 0.0262 (485) | 0.0405 (379) | 0.0577 (230) | 0.0774 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| two-stage - combined3 | -0.0080 [-0.0133, -0.0026] | +0.0074 [+0.0002, +0.0141] | +0.0228 [+0.0130, +0.0328] | +0.0383 [+0.0252, +0.0513] |
| two-stage - stage 1 | +0.0076 [+0.0031, +0.0121] | +0.0121 [+0.0069, +0.0177] | +0.0165 [+0.0095, +0.0241] | +0.0210 [+0.0115, +0.0301] |
| stage 1 - plain twin | -0.0076 [-0.0121, -0.0041] | +0.0089 [+0.0028, +0.0141] | +0.0255 [+0.0161, +0.0338] | +0.0420 [+0.0290, +0.0538] |
| stage 1 - combined3 | -0.0156 [-0.0219, -0.0094] | -0.0046 [-0.0121, +0.0027] | +0.0063 [-0.0036, +0.0163] | +0.0172 [+0.0040, +0.0305] |

| rule (two-stage - combined3) | difference | holds |
|---|---|---|
| would-be A class2 >= -0.01 | -0.0166 [-0.0334, -0.0013] | no |
| class1 (refs >= 1) >= -0.01 | -0.0176 [-0.0306, -0.0055] | no |
| regrouped class2 >= +0.05, interval above 0 | +0.1542 [+0.1171, +0.1937] | yes |

**Candidate: no.**

Regrouped resample table (build/merge/rerank_t1_retier_resample.parquet, n = 220): two-stage 0.5035, combined3 0.3243, stage 1 0.4686, plain twin 0.2788; two-stage - combined3 +0.1792 [+0.1441, +0.2168]; two-stage - stage 1 +0.0349 [+0.0093, +0.0629]; stage 1 - plain twin +0.1899 [+0.1560, +0.2265]; stage 1 - combined3 +0.1443 [+0.1113, +0.1785].

| tier 1, all conditions (MRR@25) | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|---|---|
| two-stage | 0.6332 | 0.6283 | 0.632 | 0.6346 | 0.6145 | 0.3724 |
| combined3 | 0.6551 | 0.6471 | 0.6502 | 0.6548 | 0.6374 | 0.386 |
| stage 1 | 0.6112 | 0.594 | 0.6024 | 0.6072 | 0.5725 | 0.3512 |
| plain twin | 0.6288 | 0.6171 | 0.6236 | 0.6273 | 0.6001 | 0.3658 |
