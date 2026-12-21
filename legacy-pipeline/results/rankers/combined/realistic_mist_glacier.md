# Re-rank variants side by side (merge_rerank_combined3, merge_rerank_combined4, merge_rerank_frag2_glacier, merge_rerank)

Code 27b0c14; restricted to results/rankers/combined/clean_mist_glacier.txt; dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt) (488 molecules, md5 17a8b76f9649527754297aaee448260f): tier 1 molecules 1306 (of 1428; 1001 of them would-be 3), regrouped 145 (of 212). Paired differences are against merge_rerank_combined3.

**Headline: the realistic readings** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | merge_rerank_combined3 | merge_rerank_combined4 | merge_rerank_frag2_glacier | merge_rerank |
|---|---|---|---|---|---|
| class1, refs >= 1 | 234 | 0.9014 [0.8672, 0.9317] | 0.8948 [0.8594, 0.9263] | 0.8828 [0.8478, 0.9173] | 0.8440 [0.8062, 0.8817] |
| class2, would-be A | 151 | 0.8013 [0.7439, 0.8529] | 0.7925 [0.7336, 0.8416] | 0.7864 [0.7313, 0.8392] | 0.7444 [0.6872, 0.7953] |
| class2, would-be B | 154 | 0.8092 [0.7531, 0.8586] | 0.8039 [0.7494, 0.8568] | 0.7718 [0.7157, 0.8279] | 0.6645 [0.6029, 0.7261] |
| class2, regrouped would-be B | 145 | 0.3476 [0.2927, 0.4068] | 0.3420 [0.2865, 0.4020] | 0.2462 [0.2048, 0.2926] | 0.1642 [0.1292, 0.2019] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| merge_rerank_combined4 - merge_rerank_combined3 | -0.0066 [-0.0170, +0.0026] | -0.0088 [-0.0269, +0.0089] | -0.0054 [-0.0260, +0.0139] | -0.0057 [-0.0228, +0.0130] |
| merge_rerank_frag2_glacier - merge_rerank_combined3 | -0.0186 [-0.0335, -0.0028] | -0.0149 [-0.0389, +0.0061] | -0.0374 [-0.0679, -0.0056] | -0.1015 [-0.1323, -0.0738] |
| merge_rerank - merge_rerank_combined3 | -0.0574 [-0.0850, -0.0299] | -0.0568 [-0.0962, -0.0184] | -0.1447 [-0.1908, -0.0963] | -0.1834 [-0.2226, -0.1454] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| merge_rerank_combined4 - merge_rerank_combined3 | 0.0196 (234) | 0.0358 (151) | 0.0399 (154) | 0.0358 (145) |
| merge_rerank_frag2_glacier - merge_rerank_combined3 | 0.0307 (234) | 0.0450 (151) | 0.0623 (154) | 0.0585 (145) |
| merge_rerank - merge_rerank_combined3 | 0.0551 (234) | 0.0778 (151) | 0.0945 (154) | 0.0772 (145) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| merge_rerank_combined4 - merge_rerank_combined3 | -0.0037 [-0.0098, +0.0020] | -0.0043 [-0.0106, +0.0019] | -0.0048 [-0.0121, +0.0019] | -0.0054 [-0.0138, +0.0021] |
| merge_rerank_frag2_glacier - merge_rerank_combined3 | -0.0077 [-0.0159, -0.0003] | -0.0179 [-0.0261, -0.0103] | -0.0280 [-0.0377, -0.0195] | -0.0381 [-0.0501, -0.0272] |
| merge_rerank - merge_rerank_combined3 | -0.0268 [-0.0400, -0.0135] | -0.0452 [-0.0585, -0.0312] | -0.0635 [-0.0785, -0.0484] | -0.0818 [-0.0991, -0.0651] |

## Secondary: all dev molecules

| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (includes would-be 3; not a test-like class-2 reading) |
|---|---|---|---|---|
| merge_rerank_combined3 | 0.5995 | 0.59 | 0.5841 | 0.3536 [0.3398, 0.367] |
| merge_rerank_combined4 | 0.5892 | 0.588 | 0.5767 | 0.3485 [0.3352, 0.3613] |
| merge_rerank_frag2_glacier | 0.5514 | 0.5496 | 0.5455 | 0.3285 [0.3149, 0.3417] |
| merge_rerank | 0.4794 | 0.4757 | 0.4669 | 0.2826 [0.2696, 0.2961] |

| paired, tier 1 | class1 | class2 | 20/40/40 |
|---|---|---|---|
| merge_rerank_combined4 - merge_rerank_combined3 | -0.0103 [-0.0175, -0.0036] | -0.0074 [-0.0143, -0.0006] | -0.0050 [-0.0089, -0.0012] |
| merge_rerank_frag2_glacier - merge_rerank_combined3 | -0.0481 [-0.0596, -0.0361] | -0.0387 [-0.0494, -0.0279] | -0.0251 [-0.0313, -0.0188] |
| merge_rerank - merge_rerank_combined3 | -0.1202 [-0.1344, -0.1039] | -0.1172 [-0.1328, -0.1014] | -0.0709 [-0.0799, -0.0614] |

| group (20/40/40) | n | merge_rerank_combined3 | merge_rerank_combined4 | merge_rerank_frag2_glacier | merge_rerank |
|---|---|---|---|---|---|
| would-be A | 151 | 0.4901 | 0.4848 | 0.4784 | 0.4539 |
| would-be B | 154 | 0.4923 | 0.4886 | 0.4666 | 0.4106 |
| np slice | 9 | 0.413 | 0.3926 | 0.3963 | 0.3722 |

Regrouped would-be-B (class2, n = 145): merge_rerank_combined3 0.3476, merge_rerank_combined4 0.342, merge_rerank_frag2_glacier 0.2462, merge_rerank 0.1642; merge_rerank_combined4 - merge_rerank_combined3 -0.0057 [-0.0228, +0.0130]; merge_rerank_frag2_glacier - merge_rerank_combined3 -0.1015 [-0.1323, -0.0738]; merge_rerank - merge_rerank_combined3 -0.1834 [-0.2226, -0.1454].
