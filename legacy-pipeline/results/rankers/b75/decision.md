# The rule of results/rankers/b75/README.md on combined3_regroup_top300_b75@top300:b75 - combined3_regroup_top300@top300

From `results/rankers/b75/compare_b75_vs_s1.json` (code 37e06ef).

| condition | value | holds |
|---|---|---|
| board at p2B 0.2 > 0, interval above 0 | +0.0044 [-0.0017, +0.0105] | no |
| would-be A class2 >= -0.03 | -0.0158 [-0.0295, -0.0037] | yes |
| class 1 (refs >= 1) >= -0.03 | +0.0006 [-0.0080, +0.0098] | yes |

**Adopted: no.**

| reading (b75 - S1) | paired difference [95 %] |
|---|---|
| class 1, refs >= 1 | +0.0006 [-0.0080, +0.0098] (n 485) |
| class 2, would-be A | -0.0158 [-0.0295, -0.0037] (n 379) |
| class 2, would-be B (plain rows) | -0.0101 [-0.0300, +0.0097] (n 230) |
| regrouped, counts kept | +0.0396 [+0.0154, +0.0624] (n 220) |
| regrouped, counts resampled | +0.0474 [+0.0246, +0.0704] (n 220) |
| tier 2 out of fold, plain rows, 20/40/40 | -0.0029 [-0.0077, +0.0023] (n 699) |
| tier 2 out of fold, plain rows, class1 | +0.0006 [-0.0074, +0.0090] (n 699) |
| tier 2 out of fold, plain rows, class2 | -0.0076 [-0.0188, +0.0049] (n 699) |
| tier 2 out of fold, regrouped lists, class2 | +0.0042 [-0.0054, +0.0140] (n 682) |

| expected board delta | p2B 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|
| mean of kept and resampled | -0.0043 [-0.0087, -0.0001] | +0.0000 [-0.0048, +0.0049] | +0.0044 [-0.0017, +0.0105] | +0.0087 [+0.0009, +0.0170] |
| kept | -0.0043 [-0.0087, -0.0001] | -0.0003 [-0.0053, +0.0047] | +0.0036 [-0.0027, +0.0097] | +0.0076 [-0.0007, +0.0161] |
| resampled | -0.0043 [-0.0087, -0.0001] | +0.0004 [-0.0044, +0.0052] | +0.0052 [-0.0008, +0.0117] | +0.0099 [+0.0023, +0.0186] |
