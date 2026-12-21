# combined3_regroup_resample_800p against combined3

Code 98a0ec6; {'tier1': 1619, 'regrouped': 220, 'all': 1619, 'would-be A': 379, 'would-be B': 230, 'refs != 0': 485, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt.

| tier 1, paired (combined3_regroup_resample_800p - combined3) | n | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | 20/40/40 |
|---|---|---|---|---|---|---|---|
| all | 1619 | -0.0216 [-0.0286, -0.0150] | -0.0212 [-0.0283, -0.0150] | -0.0201 [-0.0270, -0.0140] | -0.0198 [-0.0264, -0.0132] | -0.0287 [-0.0358, -0.0221] | -0.0158 [-0.0197, -0.0122] |
| would-be A | 379 | -0.0026 [-0.0134, +0.0088] | -0.0041 [-0.0152, +0.0070] | -0.0059 [-0.0151, +0.0042] | -0.0028 [-0.0116, +0.0068] | -0.0153 [-0.0294, -0.0014] | -0.0066 [-0.0131, +0.0002] |
| would-be B | 230 | -0.0360 [-0.0539, -0.0183] | -0.0324 [-0.0531, -0.0131] | -0.0309 [-0.0503, -0.0138] | -0.0324 [-0.0508, -0.0148] | -0.0455 [-0.0672, -0.0261] | -0.0254 [-0.0369, -0.0147] |
| refs != 0 | 485 | -0.0080 [-0.0167, +0.0011] | -0.0111 [-0.0213, -0.0013] | -0.0109 [-0.0193, -0.0030] | -0.0075 [-0.0153, -0.0000] | -0.0293 [-0.0434, -0.0164] | -0.0133 [-0.0200, -0.0075] |

| group | n | combined3_regroup_resample_800p class2 | combined3 class2 | combined3_regroup_resample_800p 20/40/40 | combined3 20/40/40 |
|---|---|---|---|---|---|
| all | 1619 | 0.6087 | 0.6374 | 0.3702 | 0.386 |
| would-be A | 379 | 0.8375 | 0.8529 | 0.5106 | 0.5172 |
| would-be B | 230 | 0.7698 | 0.8152 | 0.4728 | 0.4981 |
| refs != 0 | 485 | 0.8585 | 0.8878 | 0.527 | 0.5403 |

Regrouped would-be-B, counts kept (class2, n = 220): combined3_regroup_resample_800p 0.5225, combined3 0.3744; difference +0.1482 [+0.1174, +0.1831].
Regrouped would-be-B, counts resampled (class2, n = 220): combined3_regroup_resample_800p 0.4856, combined3 0.3244; difference +0.1612 [+0.1288, +0.1956].

Expected board delta (combined3_regroup_resample_800p - combined3) = 0.19 d(class1, refs != 0) + 0.28 d(class2, would-be A) + p2B d(regrouped), the regrouped term the mean of the two tables (the headline), then each table alone:

| p2B | mean of the two | 95% interval | counts kept | 95% interval | counts resampled | 95% interval |
|---|---|---|---|---|---|---|
| 0.0 | -0.0058 | [-0.0101, -0.0012] | -0.0058 | [-0.0101, -0.0012] | -0.0058 | [-0.0101, -0.0012] |
| 0.1 | +0.0097 | [+0.0042, +0.0155] | +0.0090 | [+0.0035, +0.0149] | +0.0103 | [+0.0048, +0.0162] |
| 0.2 | +0.0251 | [+0.0172, +0.0332] | +0.0238 | [+0.0159, +0.0320] | +0.0264 | [+0.0180, +0.0349] |
| 0.3 | +0.0406 | [+0.0299, +0.0521] | +0.0386 | [+0.0281, +0.0501] | +0.0426 | [+0.0308, +0.0540] |
