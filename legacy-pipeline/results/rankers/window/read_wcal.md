# Window arm `wcal`: P's trees over its tables against P over the champion's tables

| group | n | P | arm | arm − P [95 %] | better / worse | recovered / lost | answer in table P → arm |
|---|---:|---:|---:|---|---|---|---|
| class1_refs | 480 | 0.9169 | 0.9179 | +0.0011 [-0.0039, +0.0065] | 7 / 12 | 0 / 0 | 478 → 478 |
| class2_A | 379 | 0.8470 | 0.8452 | -0.0017 [-0.0094, +0.0071] | 11 / 20 | 3 / 0 | 370 → 372 |
| class2_B | 230 | 0.7567 | 0.7675 | +0.0108 [-0.0076, +0.0306] | 13 / 10 | 5 / 1 | 218 → 222 |
| class2_A_refs0 | 51 | 0.6423 | 0.6529 | +0.0106 [-0.0041, +0.0331] | 4 / 3 | | |
| class2_B_refs0 | 78 | 0.6149 | 0.6530 | +0.0380 [-0.0151, +0.0908] | 9 / 4 | | |

Expected board delta (0.19 class1 + 0.28 would-be A + p2B regrouped):

- regrouped term kept: p2B 0: {'delta': -0.0003, 'ci95': [-0.0029, 0.0028]}; p2B 0.1: None; p2B 0.2: None; p2B 0.3: None
- regrouped term resampled: p2B 0: {'delta': -0.0003, 'ci95': [-0.0029, 0.0028]}; p2B 0.1: None; p2B 0.2: None; p2B 0.3: None
- regrouped term mean: p2B 0: {'delta': -0.0003, 'ci95': [-0.0029, 0.0028]}; p2B 0.1: None; p2B 0.2: None; p2B 0.3: None

By the consensus mass's error band (class2_A, class2_B: arm − P):

- class2_A: [0,1) n 90 P 0.912 arm 0.904 (-0.0078); [1,2) n 128 P 0.837 arm 0.828 (-0.0089); [10,1e+09) n 6 P 0.000 arm 0.250 (+0.2500); [2,3) n 91 P 0.872 arm 0.868 (-0.0040); [3,5) n 55 P 0.864 arm 0.865 (+0.0015); [5,10) n 9 P 0.542 arm 0.540 (-0.0026)
- class2_B: [0,1) n 52 P 0.807 arm 0.814 (+0.0065); [1,2) n 73 P 0.800 arm 0.799 (-0.0010); [10,1e+09) n 10 P 0.000 arm 0.295 (+0.2950); [2,3) n 56 P 0.788 arm 0.780 (-0.0074); [3,5) n 29 P 0.808 arm 0.808 (+0.0008); [5,10) n 10 P 0.617 arm 0.583 (-0.0333)
