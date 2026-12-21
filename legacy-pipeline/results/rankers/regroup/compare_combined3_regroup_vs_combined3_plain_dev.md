# combined3_regroup against combined3_plain_dev

Code 3f6d90e-dirty; {'tier1': 1619, 'regrouped': 220, 'all': 1619, 'would-be A': 379, 'would-be B': 230, 'refs != 0': 485}; restricted to build/rankers/regroup/dev_glacier_clean.txt.

| tier 1, paired (combined3_regroup - combined3_plain_dev) | n | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | 20/40/40 |
|---|---|---|---|---|---|---|---|
| all | 1619 | -0.0205 [-0.0278, -0.0132] | -0.0216 [-0.0294, -0.0147] | -0.0215 [-0.0291, -0.0146] | -0.0210 [-0.0283, -0.0135] | -0.0301 [-0.0386, -0.0226] | -0.0161 [-0.0205, -0.0121] |
| would-be A | 379 | -0.0015 [-0.0122, +0.0096] | -0.0079 [-0.0203, +0.0039] | -0.0058 [-0.0163, +0.0044] | -0.0050 [-0.0159, +0.0064] | -0.0238 [-0.0397, -0.0086] | -0.0098 [-0.0171, -0.0027] |
| would-be B | 230 | -0.0381 [-0.0588, -0.0187] | -0.0368 [-0.0579, -0.0159] | -0.0373 [-0.0574, -0.0182] | -0.0381 [-0.0589, -0.0185] | -0.0557 [-0.0795, -0.0330] | -0.0299 [-0.0421, -0.0178] |
| refs != 0 | 485 | -0.0074 [-0.0169, +0.0017] | -0.0132 [-0.0239, -0.0021] | -0.0107 [-0.0193, -0.0020] | -0.0091 [-0.0183, -0.0004] | -0.0366 [-0.0525, -0.0227] | -0.0161 [-0.0234, -0.0099] |

| group | n | combined3_regroup class2 | combined3_plain_dev class2 | combined3_regroup 20/40/40 | combined3_plain_dev 20/40/40 |
|---|---|---|---|---|---|
| all | 1619 | 0.6072 | 0.6374 | 0.3698 | 0.386 |
| would-be A | 379 | 0.829 | 0.8529 | 0.5074 | 0.5172 |
| would-be B | 230 | 0.7595 | 0.8152 | 0.4682 | 0.4981 |
| refs != 0 | 485 | 0.8512 | 0.8878 | 0.5242 | 0.5403 |

Regrouped would-be-B (class2, n = 220): combined3_regroup 0.5359, combined3_plain_dev 0.3743; difference +0.1616 [+0.1292, +0.1966].
Tier 2 out of fold, plain rows (n = 699): 20/40/40 0.4543 against 0.4561, difference -0.0018 [-0.0067, +0.0025]; class2 -0.0044 [-0.0154, +0.0057].
Tier 2 out of fold, regrouped lists (n = 682): class2 0.3182 against 0.144, difference +0.1741 [+0.1534, +0.1947].

Expected board delta (combined3_regroup - combined3_plain_dev) = 0.19 d(class1, refs != 0) + 0.28 d(class2, would-be A) + p2B d(regrouped):

| p2B | delta | 95% interval |
|---|---|---|
| 0.0 | -0.0081 | [-0.0133, -0.0034] |
| 0.1 | +0.0081 | [+0.0021, +0.0143] |
| 0.2 | +0.0242 | [+0.0158, +0.0330] |
| 0.3 | +0.0404 | [+0.0292, +0.0524] |

Rule: {"regrouped class2 >= +0.05, interval above 0": {"difference": 0.1616, "ci95": [0.1292, 0.1966], "holds": true}, "would-be A class2 >= -0.02": {"difference": -0.0238, "holds": false}, "class1 >= -0.01": {"difference": -0.0205, "holds": false}, "tier-2 out-of-fold 20/40/40 (plain rows) >= -0.01": {"difference": -0.0018, "holds": true}, "all": false}
