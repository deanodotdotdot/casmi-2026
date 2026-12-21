# combined3_regroup_keep_800p against combined3_plain_800

Code aa00eea-dirty; {'tier1': 1619, 'regrouped': 220, 'all': 1619, 'would-be A': 379, 'would-be B': 230, 'refs != 0': 485, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt.

| tier 1, paired (combined3_regroup_keep_800p - combined3_plain_800) | n | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | 20/40/40 |
|---|---|---|---|---|---|---|---|
| all | 1619 | -0.0269 [-0.0336, -0.0199] | -0.0289 [-0.0356, -0.0225] | -0.0266 [-0.0330, -0.0200] | -0.0256 [-0.0319, -0.0192] | -0.0294 [-0.0361, -0.0227] | -0.0171 [-0.0209, -0.0134] |
| would-be A | 379 | +0.0035 [-0.0075, +0.0149] | -0.0012 [-0.0133, +0.0100] | -0.0006 [-0.0114, +0.0105] | +0.0021 [-0.0096, +0.0136] | -0.0060 [-0.0196, +0.0062] | -0.0017 [-0.0078, +0.0047] |
| would-be B | 230 | -0.0188 [-0.0368, -0.0005] | -0.0238 [-0.0423, -0.0050] | -0.0217 [-0.0398, -0.0039] | -0.0217 [-0.0387, -0.0045] | -0.0264 [-0.0483, -0.0042] | -0.0143 [-0.0254, -0.0034] |
| refs != 0 | 485 | -0.0016 [-0.0105, +0.0072] | -0.0064 [-0.0166, +0.0033] | -0.0059 [-0.0153, +0.0028] | -0.0027 [-0.0113, +0.0063] | -0.0127 [-0.0245, -0.0010] | -0.0054 [-0.0109, -0.0002] |

| group | n | combined3_regroup_keep_800p class2 | combined3_plain_800 class2 | combined3_regroup_keep_800p 20/40/40 | combined3_plain_800 20/40/40 |
|---|---|---|---|---|---|
| all | 1619 | 0.6148 | 0.6442 | 0.3724 | 0.3895 |
| would-be A | 379 | 0.8542 | 0.8602 | 0.5174 | 0.5191 |
| would-be B | 230 | 0.7884 | 0.8148 | 0.4816 | 0.4959 |
| refs != 0 | 485 | 0.8785 | 0.8912 | 0.5349 | 0.5403 |

Regrouped would-be-B, counts kept (class2, n = 220): combined3_regroup_keep_800p 0.527, combined3_plain_800 0.4237; difference +0.1033 [+0.0780, +0.1304].
Regrouped would-be-B, counts resampled (class2, n = 220): combined3_regroup_keep_800p 0.4678, combined3_plain_800 0.3731; difference +0.0947 [+0.0687, +0.1192].
Tier 2 out of fold, plain rows (n = 699): 20/40/40 0.4543 against 0.4575, difference -0.0032 [-0.0072, +0.0008]; class2 -0.0062 [-0.0151, +0.0033].
Tier 2 regrouped lists not paired: the runs read different variants ({'combined3_regroup_keep_800p': 'keep', 'combined3_plain_800': None}).

Expected board delta (combined3_regroup_keep_800p - combined3_plain_800) = 0.19 d(class1, refs != 0) + 0.28 d(class2, would-be A) + p2B d(regrouped), the regrouped term the mean of the two tables (the headline), then each table alone:

| p2B | mean of the two | 95% interval | counts kept | 95% interval | counts resampled | 95% interval |
|---|---|---|---|---|---|---|
| 0.0 | -0.0020 | [-0.0061, +0.0022] | -0.0020 | [-0.0061, +0.0022] | -0.0020 | [-0.0061, +0.0022] |
| 0.1 | +0.0079 | [+0.0031, +0.0129] | +0.0083 | [+0.0033, +0.0134] | +0.0075 | [+0.0028, +0.0126] |
| 0.2 | +0.0178 | [+0.0117, +0.0245] | +0.0187 | [+0.0121, +0.0256] | +0.0169 | [+0.0105, +0.0241] |
| 0.3 | +0.0277 | [+0.0193, +0.0369] | +0.0290 | [+0.0205, +0.0384] | +0.0264 | [+0.0179, +0.0360] |

Rule (results/rankers/regroup2/README.md, Part A):

| criterion | difference [95 % interval] | holds |
|---|---|---|
| regrouped class2, counts kept, >= +0.05, interval above 0 | +0.1033 [+0.0780, +0.1304] | yes |
| regrouped class2, counts resampled, >= +0.05, interval above 0 | +0.0947 [+0.0687, +0.1192] | yes |
| would-be A class2 >= -0.02 | -0.0060 [-0.0196, +0.0062] | yes |
| class1 over refs >= 1, >= -0.01 | -0.0016 [-0.0105, +0.0072] | yes |
| tier-2 out-of-fold 20/40/40 (plain rows) >= -0.01 | -0.0032 [-0.0072, +0.0008] | yes |

All hold: yes. Expected board delta at p2B 0.2 (mean of the two regrouped tables): +0.0178 [+0.0117, +0.0245].
