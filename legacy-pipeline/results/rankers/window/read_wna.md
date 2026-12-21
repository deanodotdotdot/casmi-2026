# Window arm `wna`: P's trees over its tables against P over the champion's tables

| group | n | P | arm | arm − P [95 %] | better / worse | recovered / lost | answer in table P → arm |
|---|---:|---:|---:|---|---|---|---|
| class1_refs | 480 | 0.9169 | 0.9174 | +0.0006 [-0.0036, +0.0042] | 2 / 2 | 0 / 0 | 478 → 478 |
| class2_A | 379 | 0.8470 | 0.8464 | -0.0005 [-0.0046, +0.0034] | 2 / 2 | 0 / 0 | 370 → 370 |
| class2_B | 230 | 0.7567 | 0.7535 | -0.0033 [-0.0134, +0.0054] | 3 / 5 | 0 / 0 | 218 → 218 |
| class2_A_refs0 | 51 | 0.6423 | 0.6423 | +0.0000 [+0.0000, +0.0000] | 0 / 0 | | |
| class2_B_refs0 | 78 | 0.6149 | 0.6147 | -0.0002 [-0.0007, +0.0000] | 0 / 1 | | |

Expected board delta (0.19 class1 + 0.28 would-be A + p2B regrouped):

- regrouped term kept: p2B 0: {'delta': -0.0, 'ci95': [-0.0013, 0.0013]}; p2B 0.1: None; p2B 0.2: None; p2B 0.3: None
- regrouped term resampled: p2B 0: {'delta': -0.0, 'ci95': [-0.0013, 0.0013]}; p2B 0.1: None; p2B 0.2: None; p2B 0.3: None
- regrouped term mean: p2B 0: {'delta': -0.0, 'ci95': [-0.0013, 0.0013]}; p2B 0.1: None; p2B 0.2: None; p2B 0.3: None

By the consensus mass's error band (class2_A, class2_B: arm − P):

- class2_A: [0,1) n 90 P 0.912 arm 0.913 (+0.0006); [1,2) n 128 P 0.837 arm 0.831 (-0.0059); [10,1e+09) n 6 P 0.000 arm 0.000 (+0.0000); [2,3) n 91 P 0.872 arm 0.878 (+0.0055); [3,5) n 55 P 0.864 arm 0.864 (+0.0000); [5,10) n 9 P 0.542 arm 0.542 (+0.0000)
- class2_B: [0,1) n 52 P 0.807 arm 0.808 (+0.0010); [1,2) n 73 P 0.800 arm 0.790 (-0.0091); [10,1e+09) n 10 P 0.000 arm 0.000 (+0.0000); [2,3) n 56 P 0.788 arm 0.797 (+0.0089); [3,5) n 29 P 0.808 arm 0.786 (-0.0220); [5,10) n 10 P 0.617 arm 0.617 (+0.0000)
