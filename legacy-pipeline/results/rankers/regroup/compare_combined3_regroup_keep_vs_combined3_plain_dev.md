# combined3_regroup_keep against combined3_plain_dev

Code 3f6d90e-dirty; {'tier1': 1619, 'regrouped': 220, 'all': 1619, 'would-be A': 379, 'would-be B': 230, 'refs != 0': 485}; restricted to build/rankers/regroup/dev_glacier_clean.txt.

| tier 1, paired (combined3_regroup_keep - combined3_plain_dev) | n | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | 20/40/40 |
|---|---|---|---|---|---|---|---|
| all | 1619 | -0.0250 [-0.0313, -0.0190] | -0.0250 [-0.0311, -0.0189] | -0.0248 [-0.0314, -0.0190] | -0.0241 [-0.0306, -0.0184] | -0.0304 [-0.0373, -0.0236] | -0.0171 [-0.0208, -0.0138] |
| would-be A | 379 | +0.0070 [-0.0033, +0.0181] | +0.0045 [-0.0063, +0.0150] | +0.0048 [-0.0048, +0.0147] | +0.0074 [-0.0013, +0.0171] | -0.0010 [-0.0157, +0.0137] | +0.0010 [-0.0058, +0.0078] |
| would-be B | 230 | -0.0417 [-0.0595, -0.0246] | -0.0347 [-0.0541, -0.0168] | -0.0331 [-0.0506, -0.0165] | -0.0353 [-0.0528, -0.0200] | -0.0465 [-0.0689, -0.0258] | -0.0269 [-0.0381, -0.0169] |
| refs != 0 | 485 | -0.0065 [-0.0169, +0.0035] | -0.0076 [-0.0173, +0.0025] | -0.0072 [-0.0166, +0.0020] | -0.0051 [-0.0140, +0.0039] | -0.0203 [-0.0334, -0.0070] | -0.0094 [-0.0156, -0.0034] |

| group | n | combined3_regroup_keep class2 | combined3_plain_dev class2 | combined3_regroup_keep 20/40/40 | combined3_plain_dev 20/40/40 |
|---|---|---|---|---|---|
| all | 1619 | 0.607 | 0.6374 | 0.3688 | 0.386 |
| would-be A | 379 | 0.8519 | 0.8529 | 0.5182 | 0.5172 |
| would-be B | 230 | 0.7687 | 0.8152 | 0.4712 | 0.4981 |
| refs != 0 | 485 | 0.8674 | 0.8878 | 0.5309 | 0.5403 |

Regrouped would-be-B (class2, n = 220): combined3_regroup_keep 0.52, combined3_plain_dev 0.3743; difference +0.1457 [+0.1185, +0.1781].
Tier 2 out of fold, plain rows (n = 699): 20/40/40 0.4571 against 0.4561, difference +0.0010 [-0.0033, +0.0055]; class2 +0.0054 [-0.0045, +0.0154].
Tier 2 regrouped lists not paired: the runs read different variants ({'combined3_regroup_keep': 'keep', 'combined3_plain_dev': 'resample'}).

Expected board delta (combined3_regroup_keep - combined3_plain_dev) = 0.19 d(class1, refs != 0) + 0.28 d(class2, would-be A) + p2B d(regrouped):

| p2B | delta | 95% interval |
|---|---|---|
| 0.0 | -0.0015 | [-0.0061, +0.0029] |
| 0.1 | +0.0130 | [+0.0076, +0.0186] |
| 0.2 | +0.0276 | [+0.0204, +0.0355] |
| 0.3 | +0.0422 | [+0.0324, +0.0527] |

Rule: {"regrouped class2 >= +0.05, interval above 0": {"difference": 0.1457, "ci95": [0.1185, 0.1781], "holds": true}, "would-be A class2 >= -0.02": {"difference": -0.001, "holds": true}, "class1 >= -0.01": {"difference": -0.025, "holds": false}, "tier-2 out-of-fold 20/40/40 (plain rows) >= -0.01": {"difference": 0.001, "holds": true}, "all": false}
