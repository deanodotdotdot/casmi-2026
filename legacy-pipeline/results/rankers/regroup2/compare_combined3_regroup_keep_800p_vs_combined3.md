# combined3_regroup_keep_800p against combined3

Code 98a0ec6; {'tier1': 1619, 'regrouped': 220, 'all': 1619, 'would-be A': 379, 'would-be B': 230, 'refs != 0': 485, 'regrouped_resampled': 220}; restricted to build/rankers/regroup/dev_glacier_clean.txt.

| tier 1, paired (combined3_regroup_keep_800p - combined3) | n | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | 20/40/40 |
|---|---|---|---|---|---|---|---|
| all | 1619 | -0.0226 [-0.0298, -0.0152] | -0.0208 [-0.0279, -0.0138] | -0.0211 [-0.0282, -0.0138] | -0.0208 [-0.0278, -0.0137] | -0.0226 [-0.0300, -0.0150] | -0.0136 [-0.0176, -0.0092] |
| would-be A | 379 | -0.0020 [-0.0152, +0.0120] | +0.0024 [-0.0096, +0.0141] | -0.0012 [-0.0123, +0.0095] | +0.0003 [-0.0105, +0.0107] | +0.0013 [-0.0133, +0.0149] | +0.0001 [-0.0070, +0.0069] |
| would-be B | 230 | -0.0293 [-0.0518, -0.0076] | -0.0186 [-0.0414, +0.0039] | -0.0235 [-0.0452, -0.0013] | -0.0257 [-0.0468, -0.0051] | -0.0268 [-0.0519, -0.0006] | -0.0166 [-0.0298, -0.0028] |
| refs != 0 | 485 | -0.0086 [-0.0207, +0.0024] | -0.0030 [-0.0141, +0.0080] | -0.0092 [-0.0199, +0.0010] | -0.0058 [-0.0156, +0.0036] | -0.0093 [-0.0230, +0.0038] | -0.0054 [-0.0119, +0.0011] |

| group | n | combined3_regroup_keep_800p class2 | combined3 class2 | combined3_regroup_keep_800p 20/40/40 | combined3 20/40/40 |
|---|---|---|---|---|---|
| all | 1619 | 0.6148 | 0.6374 | 0.3724 | 0.386 |
| would-be A | 379 | 0.8542 | 0.8529 | 0.5174 | 0.5172 |
| would-be B | 230 | 0.7884 | 0.8152 | 0.4816 | 0.4981 |
| refs != 0 | 485 | 0.8785 | 0.8878 | 0.5349 | 0.5403 |

Regrouped would-be-B, counts kept (class2, n = 220): combined3_regroup_keep_800p 0.527, combined3 0.3744; difference +0.1526 [+0.1229, +0.1841].
Regrouped would-be-B, counts resampled (class2, n = 220): combined3_regroup_keep_800p 0.4678, combined3 0.3244; difference +0.1434 [+0.1133, +0.1734].

Expected board delta (combined3_regroup_keep_800p - combined3) = 0.19 d(class1, refs != 0) + 0.28 d(class2, would-be A) + p2B d(regrouped), the regrouped term the mean of the two tables (the headline), then each table alone:

| p2B | mean of the two | 95% interval | counts kept | 95% interval | counts resampled | 95% interval |
|---|---|---|---|---|---|---|
| 0.0 | -0.0013 | [-0.0060, +0.0036] | -0.0013 | [-0.0060, +0.0036] | -0.0013 | [-0.0060, +0.0036] |
| 0.1 | +0.0135 | [+0.0079, +0.0194] | +0.0140 | [+0.0081, +0.0199] | +0.0131 | [+0.0074, +0.0190] |
| 0.2 | +0.0283 | [+0.0206, +0.0368] | +0.0293 | [+0.0215, +0.0378] | +0.0274 | [+0.0200, +0.0358] |
| 0.3 | +0.0431 | [+0.0330, +0.0544] | +0.0445 | [+0.0339, +0.0560] | +0.0418 | [+0.0317, +0.0532] |
