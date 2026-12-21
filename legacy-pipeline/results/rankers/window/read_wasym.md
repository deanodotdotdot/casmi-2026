# Window arm `wasym`: P's trees over its tables against P over the champion's tables

| group | n | P | arm | arm − P [95 %] | better / worse | recovered / lost | answer in table P → arm |
|---|---:|---:|---:|---|---|---|---|
| class1_refs | 480 | 0.9169 | 0.9156 | -0.0012 [-0.0107, +0.0081] | 12 / 12 | 0 / 1 | 478 → 477 |
| class2_A | 379 | 0.8470 | 0.8407 | -0.0062 [-0.0194, +0.0064] | 18 / 23 | 6 / 3 | 370 → 371 |
| class2_B | 230 | 0.7567 | 0.7640 | +0.0073 [-0.0161, +0.0318] | 19 / 12 | 8 / 2 | 218 → 225 |
| class2_A_refs0 | 51 | 0.6423 | 0.6787 | +0.0364 [-0.0141, +0.0945] | 7 / 5 | | |
| class2_B_refs0 | 78 | 0.6149 | 0.6514 | +0.0365 [-0.0257, +0.1006] | 13 / 6 | | |

Expected board delta (0.19 class1 + 0.28 would-be A + p2B regrouped):

- regrouped term kept: p2B 0: {'delta': -0.002, 'ci95': [-0.0066, 0.0028]}; p2B 0.1: None; p2B 0.2: None; p2B 0.3: None
- regrouped term resampled: p2B 0: {'delta': -0.002, 'ci95': [-0.0066, 0.0028]}; p2B 0.1: None; p2B 0.2: None; p2B 0.3: None
- regrouped term mean: p2B 0: {'delta': -0.002, 'ci95': [-0.0066, 0.0028]}; p2B 0.1: None; p2B 0.2: None; p2B 0.3: None

By the consensus mass's error band (class2_A, class2_B: arm − P):

- class2_A: [0,1) n 90 P 0.912 arm 0.888 (-0.0244); [1,2) n 128 P 0.837 arm 0.832 (-0.0053); [10,1e+09) n 6 P 0.000 arm 0.486 (+0.4861); [2,3) n 91 P 0.872 arm 0.867 (-0.0055); [3,5) n 55 P 0.864 arm 0.853 (-0.0110); [5,10) n 9 P 0.542 arm 0.399 (-0.1435)
- class2_B: [0,1) n 52 P 0.807 arm 0.818 (+0.0112); [1,2) n 73 P 0.800 arm 0.787 (-0.0126); [10,1e+09) n 10 P 0.000 arm 0.454 (+0.4535); [2,3) n 56 P 0.788 arm 0.794 (+0.0061); [3,5) n 29 P 0.808 arm 0.789 (-0.0190); [5,10) n 10 P 0.617 arm 0.385 (-0.2317)
