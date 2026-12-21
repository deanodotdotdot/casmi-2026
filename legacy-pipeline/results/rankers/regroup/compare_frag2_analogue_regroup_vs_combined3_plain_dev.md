# frag2_analogue_regroup against combined3_plain_dev

Code 3f6d90e-dirty; {'tier1': 1619, 'regrouped': 220, 'all': 1619, 'would-be A': 379, 'would-be B': 230, 'refs != 0': 485}; restricted to build/rankers/regroup/dev_glacier_clean.txt.

| tier 1, paired (frag2_analogue_regroup - combined3_plain_dev) | n | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | 20/40/40 |
|---|---|---|---|---|---|---|---|
| all | 1619 | -0.0381 [-0.0479, -0.0295] | -0.0462 [-0.0560, -0.0378] | -0.0415 [-0.0507, -0.0332] | -0.0407 [-0.0497, -0.0323] | -0.0566 [-0.0664, -0.0480] | -0.0303 [-0.0353, -0.0257] |
| would-be A | 379 | -0.0060 [-0.0219, +0.0086] | -0.0131 [-0.0293, +0.0012] | -0.0095 [-0.0246, +0.0047] | -0.0091 [-0.0231, +0.0046] | -0.0252 [-0.0459, -0.0082] | -0.0113 [-0.0211, -0.0032] |
| would-be B | 230 | -0.0360 [-0.0579, -0.0164] | -0.0317 [-0.0541, -0.0106] | -0.0297 [-0.0499, -0.0110] | -0.0290 [-0.0494, -0.0110] | -0.0549 [-0.0807, -0.0291] | -0.0291 [-0.0418, -0.0167] |
| refs != 0 | 485 | -0.0153 [-0.0274, -0.0036] | -0.0204 [-0.0344, -0.0075] | -0.0174 [-0.0301, -0.0055] | -0.0151 [-0.0266, -0.0040] | -0.0430 [-0.0621, -0.0272] | -0.0203 [-0.0289, -0.0128] |

| group | n | frag2_analogue_regroup class2 | combined3_plain_dev class2 | frag2_analogue_regroup 20/40/40 | combined3_plain_dev 20/40/40 |
|---|---|---|---|---|---|
| all | 1619 | 0.5808 | 0.6374 | 0.3557 | 0.386 |
| would-be A | 379 | 0.8277 | 0.8529 | 0.5059 | 0.5172 |
| would-be B | 230 | 0.7604 | 0.8152 | 0.469 | 0.4981 |
| refs != 0 | 485 | 0.8448 | 0.8878 | 0.52 | 0.5403 |

Regrouped would-be-B (class2, n = 220): frag2_analogue_regroup 0.4752, combined3_plain_dev 0.3743; difference +0.1009 [+0.0613, +0.1384].
Tier 2 out of fold, plain rows (n = 699, common molecules of two runs with different folds): 20/40/40 0.4554 against 0.4561, difference -0.0007 [-0.0073, +0.0054]; class2 +0.0084 [-0.0067, +0.0223].
Tier 2 out of fold, regrouped lists (n = 682): class2 0.2893 against 0.144, difference +0.1452 [+0.1258, +0.1658].

Expected board delta (frag2_analogue_regroup - combined3_plain_dev) = 0.19 d(class1, refs != 0) + 0.28 d(class2, would-be A) + p2B d(regrouped):

| p2B | delta | 95% interval |
|---|---|---|
| 0.0 | -0.0100 | [-0.0160, -0.0044] |
| 0.1 | +0.0001 | [-0.0069, +0.0068] |
| 0.2 | +0.0102 | [+0.0009, +0.0198] |
| 0.3 | +0.0203 | [+0.0083, +0.0336] |
