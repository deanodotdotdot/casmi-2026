# combined3_regroup_resample_800p against combined3_plain_800

Code aa00eea-dirty; {'tier1': 1619, 'regrouped': 220, 'all': 1619, 'would-be A': 379, 'would-be B': 230, 'refs != 0': 485, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt.

| tier 1, paired (combined3_regroup_resample_800p - combined3_plain_800) | n | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | 20/40/40 |
|---|---|---|---|---|---|---|---|
| all | 1619 | -0.0259 [-0.0338, -0.0187] | -0.0293 [-0.0376, -0.0217] | -0.0256 [-0.0338, -0.0183] | -0.0245 [-0.0317, -0.0180] | -0.0355 [-0.0434, -0.0279] | -0.0194 [-0.0237, -0.0153] |
| would-be A | 379 | +0.0029 [-0.0093, +0.0153] | -0.0077 [-0.0226, +0.0071] | -0.0053 [-0.0187, +0.0100] | -0.0010 [-0.0127, +0.0118] | -0.0227 [-0.0383, -0.0078] | -0.0085 [-0.0159, -0.0010] |
| would-be B | 230 | -0.0255 [-0.0415, -0.0115] | -0.0376 [-0.0573, -0.0201] | -0.0291 [-0.0447, -0.0143] | -0.0283 [-0.0439, -0.0143] | -0.0450 [-0.0671, -0.0252] | -0.0231 [-0.0337, -0.0134] |
| refs != 0 | 485 | -0.0010 [-0.0103, +0.0086] | -0.0145 [-0.0269, -0.0022] | -0.0076 [-0.0187, +0.0028] | -0.0044 [-0.0138, +0.0053] | -0.0327 [-0.0471, -0.0190] | -0.0133 [-0.0200, -0.0070] |

| group | n | combined3_regroup_resample_800p class2 | combined3_plain_800 class2 | combined3_regroup_resample_800p 20/40/40 | combined3_plain_800 20/40/40 |
|---|---|---|---|---|---|
| all | 1619 | 0.6087 | 0.6442 | 0.3702 | 0.3895 |
| would-be A | 379 | 0.8375 | 0.8602 | 0.5106 | 0.5191 |
| would-be B | 230 | 0.7698 | 0.8148 | 0.4728 | 0.4959 |
| refs != 0 | 485 | 0.8585 | 0.8912 | 0.527 | 0.5403 |

Regrouped would-be-B, counts kept (class2, n = 220): combined3_regroup_resample_800p 0.5225, combined3_plain_800 0.4237; difference +0.0988 [+0.0708, +0.1294].
Regrouped would-be-B, counts resampled (class2, n = 220): combined3_regroup_resample_800p 0.4856, combined3_plain_800 0.3731; difference +0.1125 [+0.0827, +0.1434].
Tier 2 out of fold, plain rows (n = 699): 20/40/40 0.4505 against 0.4575, difference -0.0070 [-0.0121, -0.0021]; class2 -0.0160 [-0.0273, -0.0047].
Tier 2 regrouped lists not paired: the runs read different variants ({'combined3_regroup_resample_800p': 'resample', 'combined3_plain_800': None}).

Expected board delta (combined3_regroup_resample_800p - combined3_plain_800) = 0.19 d(class1, refs != 0) + 0.28 d(class2, would-be A) + p2B d(regrouped), the regrouped term the mean of the two tables (the headline), then each table alone:

| p2B | mean of the two | 95% interval | counts kept | 95% interval | counts resampled | 95% interval |
|---|---|---|---|---|---|---|
| 0.0 | -0.0065 | [-0.0114, -0.0015] | -0.0065 | [-0.0114, -0.0015] | -0.0065 | [-0.0114, -0.0015] |
| 0.1 | +0.0040 | [-0.0016, +0.0102] | +0.0034 | [-0.0025, +0.0095] | +0.0047 | [-0.0011, +0.0110] |
| 0.2 | +0.0146 | [+0.0072, +0.0227] | +0.0132 | [+0.0058, +0.0215] | +0.0160 | [+0.0084, +0.0242] |
| 0.3 | +0.0252 | [+0.0156, +0.0355] | +0.0231 | [+0.0132, +0.0337] | +0.0272 | [+0.0170, +0.0381] |

Rule (results/rankers/regroup2/README.md, Part A):

| criterion | difference [95 % interval] | holds |
|---|---|---|
| regrouped class2, counts kept, >= +0.05, interval above 0 | +0.0988 [+0.0708, +0.1294] | yes |
| regrouped class2, counts resampled, >= +0.05, interval above 0 | +0.1125 [+0.0827, +0.1434] | yes |
| would-be A class2 >= -0.02 | -0.0227 [-0.0383, -0.0078] | **no** |
| class1 over refs >= 1, >= -0.01 | -0.0010 [-0.0103, +0.0086] | yes |
| tier-2 out-of-fold 20/40/40 (plain rows) >= -0.01 | -0.0070 [-0.0121, -0.0021] | yes |

All hold: no. Expected board delta at p2B 0.2 (mean of the two regrouped tables): +0.0146 [+0.0072, +0.0227].
