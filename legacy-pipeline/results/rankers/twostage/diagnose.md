# Diagnostic readings beside the two-stage read (information only)

Code 9aa00db; build/rankers/regroup/dev_glacier_clean.txt; rounds {'stage 1': 792, 'plain twin': 739, 'combined3': 321, 'frag2_analogue_regroup': 400, 'frag2_analogue_plain_dev': 397}.

**Realistic readings** (dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and would-be B, the regrouped would-be B (answer moved to tier B); MRR@25 [95 % bootstrap interval].

| set | n | stage 1 | plain twin | combined3 | frag2_analogue_regroup | frag2_analogue_plain_dev |
|---|---|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9054 [0.8833, 0.9252] | 0.9140 [0.8913, 0.9337] | 0.9260 [0.9046, 0.9433] | 0.9107 [0.8891, 0.9303] | 0.9138 [0.8920, 0.9332] |
| class2, would-be A | 379 | 0.8112 [0.7775, 0.8434] | 0.8326 [0.7987, 0.8634] | 0.8529 [0.8185, 0.8811] | 0.8277 [0.7934, 0.8588] | 0.8326 [0.7984, 0.8634] |
| class2, would-be B | 230 | 0.7552 [0.7041, 0.8012] | 0.7890 [0.7418, 0.8317] | 0.8152 [0.7675, 0.8529] | 0.7604 [0.7098, 0.8052] | 0.7733 [0.7244, 0.8149] |
| class2, regrouped would-be B | 220 | 0.4837 [0.4299, 0.5367] | 0.3184 [0.2745, 0.3621] | 0.3744 [0.3254, 0.4262] | 0.4752 [0.4204, 0.5265] | 0.3102 [0.2660, 0.3546] |

| paired difference | class1, refs >= 1 | class2, would-be A | class2, would-be B | class2, regrouped would-be B |
|---|---|---|---|---|
| frag2_analogue_regroup - stage 1 | +0.0053 [-0.0023, +0.0122] | +0.0164 [+0.0056, +0.0275] | +0.0051 [-0.0125, +0.0213] | -0.0085 [-0.0225, +0.0037] |
| frag2_analogue_regroup - plain twin | -0.0033 [-0.0122, +0.0050] | -0.0049 [-0.0159, +0.0061] | -0.0286 [-0.0495, -0.0100] | +0.1568 [+0.1190, +0.1955] |
| frag2_analogue_regroup - combined3 | -0.0153 [-0.0274, -0.0036] | -0.0252 [-0.0459, -0.0082] | -0.0549 [-0.0807, -0.0291] | +0.1008 [+0.0612, +0.1384] |
| frag2_analogue_plain_dev - stage 1 | +0.0084 [-0.0007, +0.0189] | +0.0213 [+0.0083, +0.0334] | +0.0181 [-0.0068, +0.0446] | -0.1735 [-0.2152, -0.1358] |
| frag2_analogue_plain_dev - plain twin | -0.0002 [-0.0057, +0.0056] | +0.0000 [-0.0089, +0.0094] | -0.0157 [-0.0306, -0.0016] | -0.0081 [-0.0287, +0.0104] |
| frag2_analogue_plain_dev - combined3 | -0.0122 [-0.0229, -0.0018] | -0.0203 [-0.0394, -0.0049] | -0.0419 [-0.0655, -0.0204] | -0.0641 [-0.0922, -0.0387] |

| 95 % interval width | class1, refs >= 1 (n) | class2, would-be A (n) | class2, would-be B (n) | class2, regrouped would-be B (n) |
|---|---|---|---|---|
| frag2_analogue_regroup - stage 1 | 0.0145 (485) | 0.0219 (379) | 0.0338 (230) | 0.0262 (220) |
| frag2_analogue_regroup - plain twin | 0.0172 (485) | 0.0220 (379) | 0.0395 (230) | 0.0765 (220) |
| frag2_analogue_regroup - combined3 | 0.0238 (485) | 0.0377 (379) | 0.0516 (230) | 0.0772 (220) |
| frag2_analogue_plain_dev - stage 1 | 0.0196 (485) | 0.0251 (379) | 0.0514 (230) | 0.0794 (220) |
| frag2_analogue_plain_dev - plain twin | 0.0113 (485) | 0.0183 (379) | 0.0290 (230) | 0.0391 (220) |
| frag2_analogue_plain_dev - combined3 | 0.0211 (485) | 0.0345 (379) | 0.0451 (230) | 0.0535 (220) |

Expected board delta, p1 0.19 × class 1 (refs >= 1) + p2A 0.28 × class 2 (would-be A) + p2B × regrouped class 2, class 3 at 0 [joint bootstrap 95 % interval]:

| expected board delta | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |
|---|---|---|---|---|
| frag2_analogue_regroup - stage 1 | +0.0056 [+0.0024, +0.0093] | +0.0048 [+0.0011, +0.0087] | +0.0039 [-0.0006, +0.0082] | +0.0030 [-0.0024, +0.0083] |
| frag2_analogue_regroup - plain twin | -0.0020 [-0.0058, +0.0019] | +0.0137 [+0.0080, +0.0192] | +0.0294 [+0.0203, +0.0379] | +0.0451 [+0.0324, +0.0570] |
| frag2_analogue_regroup - combined3 | -0.0100 [-0.0158, -0.0042] | +0.0001 [-0.0069, +0.0071] | +0.0102 [+0.0008, +0.0197] | +0.0203 [+0.0074, +0.0329] |
| frag2_analogue_plain_dev - stage 1 | +0.0076 [+0.0039, +0.0117] | -0.0098 [-0.0149, -0.0036] | -0.0271 [-0.0353, -0.0179] | -0.0445 [-0.0561, -0.0318] |
| frag2_analogue_plain_dev - plain twin | -0.0000 [-0.0029, +0.0029] | -0.0009 [-0.0042, +0.0027] | -0.0017 [-0.0062, +0.0033] | -0.0025 [-0.0085, +0.0042] |
| frag2_analogue_plain_dev - combined3 | -0.0080 [-0.0134, -0.0027] | -0.0144 [-0.0203, -0.0084] | -0.0208 [-0.0284, -0.0133] | -0.0273 [-0.0370, -0.0177] |
