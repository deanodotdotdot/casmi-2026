# frag2_analogue_regroup against frag2_analogue_plain_dev

Code 3f6d90e-dirty; {'tier1': 2146, 'regrouped': 232, 'all': 2146, 'would-be A': 894, 'would-be B': 242, 'refs != 0': 1011}; restricted to build/rankers/regroup/dev_all.txt.

| tier 1, paired (frag2_analogue_regroup - frag2_analogue_plain_dev) | n | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | 20/40/40 |
|---|---|---|---|---|---|---|---|
| all | 2146 | -0.0045 [-0.0092, +0.0002] | -0.0090 [-0.0135, -0.0045] | -0.0099 [-0.0148, -0.0052] | -0.0061 [-0.0109, -0.0013] | -0.0123 [-0.0173, -0.0076] | -0.0058 [-0.0085, -0.0033] |
| would-be A | 894 | +0.0053 [-0.0010, +0.0119] | -0.0017 [-0.0075, +0.0038] | -0.0023 [-0.0085, +0.0036] | +0.0034 [-0.0038, +0.0109] | -0.0042 [-0.0090, +0.0014] | -0.0006 [-0.0030, +0.0022] |
| would-be B | 242 | -0.0064 [-0.0238, +0.0105] | -0.0040 [-0.0204, +0.0130] | -0.0056 [-0.0239, +0.0124] | -0.0008 [-0.0185, +0.0161] | -0.0125 [-0.0295, +0.0050] | -0.0063 [-0.0153, +0.0029] |
| refs != 0 | 1011 | +0.0039 [-0.0022, +0.0104] | -0.0018 [-0.0072, +0.0042] | -0.0030 [-0.0090, +0.0029] | +0.0031 [-0.0029, +0.0098] | -0.0074 [-0.0127, -0.0020] | -0.0022 [-0.0047, +0.0006] |

| group | n | frag2_analogue_regroup class2 | frag2_analogue_plain_dev class2 | frag2_analogue_regroup 20/40/40 | frag2_analogue_plain_dev 20/40/40 |
|---|---|---|---|---|---|
| all | 2146 | 0.6556 | 0.668 | 0.3987 | 0.4045 |
| would-be A | 894 | 0.8622 | 0.8664 | 0.5205 | 0.5211 |
| would-be B | 242 | 0.7624 | 0.7749 | 0.4711 | 0.4774 |
| refs != 0 | 1011 | 0.8666 | 0.874 | 0.526 | 0.5282 |

Regrouped would-be-B (class2, n = 232): frag2_analogue_regroup 0.4862, frag2_analogue_plain_dev 0.3132; difference +0.1730 [+0.1367, +0.2116].
Tier 2 out of fold, plain rows (n = 3172): 20/40/40 0.4827 against 0.487, difference -0.0043 [-0.0061, -0.0027]; class2 -0.0078 [-0.0116, -0.0043].
Tier 2 out of fold, regrouped lists (n = 3077): class2 0.3341 against 0.1754, difference +0.1587 [+0.1502, +0.1676].

Expected board delta (frag2_analogue_regroup - frag2_analogue_plain_dev) = 0.19 d(class1, refs != 0) + 0.28 d(class2, would-be A) + p2B d(regrouped):

| p2B | delta | 95% interval |
|---|---|---|
| 0.0 | -0.0004 | [-0.0025, +0.0016] |
| 0.1 | +0.0169 | [+0.0129, +0.0214] |
| 0.2 | +0.0341 | [+0.0269, +0.0425] |
| 0.3 | +0.0514 | [+0.0406, +0.0638] |

Rule: {"regrouped class2 >= +0.05, interval above 0": {"difference": 0.173, "ci95": [0.1367, 0.2116], "holds": true}, "would-be A class2 >= -0.02": {"difference": -0.0042, "holds": true}, "class1 >= -0.01": {"difference": -0.0045, "holds": true}, "tier-2 out-of-fold 20/40/40 (plain rows) >= -0.01": {"difference": -0.0043, "holds": true}, "all": true}
