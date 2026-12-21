# The rule of results/rankers/stack3/rule.md on combined3_regroup_top300_b75_poolstruct_glacier2@top300:b75 - combined3_regroup_top300_poolstruct@top300

From `results/rankers/stack3/compare.json` (code 097997a-dirty).

| condition | value | holds |
|---|---|---|
| board at p2B 0.2 > 0, interval above 0 | -0.0014 [-0.0080, +0.0047] | no |
| would-be A class2 >= -0.03 | -0.0029 [-0.0168, +0.0103] | yes |
| class 1 (refs >= 1) >= -0.03 | +0.0144 [+0.0038, +0.0247] | yes |

**Adopted: no.**

| reading (C - P) | paired difference [95 %] |
|---|---|
| class 1, refs >= 1 | +0.0144 [+0.0038, +0.0247] (n 485) |
| class 2, would-be A | -0.0029 [-0.0168, +0.0103] (n 379) |
| class 2, would-be B (plain rows) | +0.0204 [-0.0005, +0.0410] (n 230) |
| regrouped, counts kept | -0.0101 [-0.0315, +0.0106] (n 220) |
| regrouped, counts resampled | -0.0236 [-0.0460, -0.0032] (n 220) |
| tier 2 out of fold, plain rows, 20/40/40 | +0.0021 [-0.0036, +0.0080] (n 699) |
| tier 2 out of fold, plain rows, class1 | -0.0010 [-0.0102, +0.0084] (n 699) |
| tier 2 out of fold, plain rows, class2 | +0.0059 [-0.0067, +0.0185] (n 699) |
| tier 2 out of fold, regrouped lists, class2 | -0.0071 [-0.0193, +0.0052] (n 682) |

| expected board delta | p2B 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|
| mean of kept and resampled | +0.0019 [-0.0032, +0.0068] | +0.0002 [-0.0052, +0.0055] | -0.0014 [-0.0080, +0.0047] | -0.0031 [-0.0111, +0.0048] |
| kept | +0.0019 [-0.0032, +0.0068] | +0.0009 [-0.0046, +0.0063] | -0.0001 [-0.0067, +0.0062] | -0.0011 [-0.0090, +0.0066] |
| resampled | +0.0019 [-0.0032, +0.0068] | -0.0004 [-0.0061, +0.0048] | -0.0028 [-0.0095, +0.0038] | -0.0052 [-0.0137, +0.0032] |
