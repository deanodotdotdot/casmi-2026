# P + C against P on the dev set (`rankers/tierc/read.py`; the rule in `README.md`)

Code aa6122f-dirty; P's export predict/rerank_model_combined3_regroup_top300_poolstruct.json (md5 e6096eb05176ecee6cea62aab70e0080); dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt).

| reading | n | P | P + C | difference [95 %] | molecules with tier C in the window | changed (gained / lost) |
|---|---|---|---|---|---|---|
| class 3, dev | 2,146 | 0.0000 | 0.1202 | +0.1202 [+0.1086, +0.1320] | 1393 | 521 (521 / 0) |
| class 3, would-be 3 | 1,010 | 0.0000 | 0.2555 | +0.2555 [+0.2352, +0.2768] | 780 | 521 (521 / 0) |
| class 3, would-be A | 894 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 475 | 0 (0 / 0) |
| class 3, would-be B | 242 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 138 | 0 (0 / 0) |
| class 1, refs >= 1 | 1,011 | 0.8880 | 0.8871 | -0.0009 [-0.0026, +0.0002] | 531 | 9 (5 / 4) |
| class 2, would-be A | 894 | 0.8579 | 0.8564 | -0.0015 [-0.0041, +0.0006] | 472 | 10 (3 / 7) |
| class 2, would-be B | 242 | 0.7607 | 0.7460 | -0.0147 [-0.0273, -0.0050] | 137 | 12 (1 / 11) |
| regrouped would-be B, kept | 232 | 0.6148 | 0.6039 | -0.0109 [-0.0204, -0.0032] |  | 17 (1 / 16) |
| regrouped would-be B, resampled | 232 | 0.5897 | 0.5789 | -0.0108 [-0.0212, -0.0027] |  | 16 (2 / 14) |

The extended board, class 3 over the dev set: 0.19 d(class 1) + 0.28 d(would-be A) + p2B d(regrouped mean) + p3 d(class 3), joint bootstrap.

| p3 \ p2B | 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|
| 0.1 | +0.0114 [+0.0099, +0.0128] | +0.0104 [+0.0085, +0.0119] | +0.0093 [+0.0067, +0.0113] | +0.0082 [+0.0047, +0.0108] |
| 0.2 | +0.0235 [+0.0209, +0.0259] | +0.0224 [+0.0196, +0.0248] | +0.0213 [+0.0179, +0.0242] | +0.0202 [+0.0160, +0.0236] |
| 0.3 | +0.0355 [+0.0318, +0.0390] | +0.0344 [+0.0306, +0.0379] | +0.0333 [+0.0290, +0.0370] | +0.0322 [+0.0273, +0.0364] |
| 0.37 | +0.0439 [+0.0394, +0.0483] | +0.0428 [+0.0382, +0.0471] | +0.0417 [+0.0367, +0.0461] | +0.0406 [+0.0352, +0.0454] |

The extended board, class 3 over the would-be 3 only: 0.19 d(class 1) + 0.28 d(would-be A) + p2B d(regrouped mean) + p3 d(class 3), joint bootstrap.

| p3 \ p2B | 0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|
| 0.1 | +0.0250 [+0.0227, +0.0273] | +0.0239 [+0.0214, +0.0265] | +0.0228 [+0.0200, +0.0257] | +0.0217 [+0.0181, +0.0251] |
| 0.2 | +0.0505 [+0.0461, +0.0554] | +0.0494 [+0.0450, +0.0543] | +0.0483 [+0.0435, +0.0535] | +0.0472 [+0.0424, +0.0527] |
| 0.3 | +0.0760 [+0.0696, +0.0833] | +0.0750 [+0.0685, +0.0823] | +0.0739 [+0.0671, +0.0815] | +0.0728 [+0.0656, +0.0806] |
| 0.37 | +0.0939 [+0.0859, +0.1030] | +0.0928 [+0.0849, +0.1018] | +0.0918 [+0.0836, +0.1010] | +0.0907 [+0.0821, +0.1002] |

The bar (each >= -0.03): class 1, refs >= 1 -0.0009; class 2, would-be A -0.0015; regrouped would-be B, kept -0.0109; regrouped would-be B, resampled -0.0108. No breach. CASMI: read separately (rankers/tierc/casmi_read.py), floor -0.01.

No-drift check (molecules whose main window holds no tier-C row: the same first 25 on both tables): class1 0 of 809 differ; class2 0 of 809 differ; regrouped kept 0 of 98 differ; regrouped resampled 0 of 98 differ; pass True.

Class 3 in detail (P + C's class-3 table):

| group | molecules | answer in the table as a tier-C row | otherwise | its median S4 position | within 25 after the trees | first |
|---|---|---|---|---|---|---|
| would-be 3 | 1010 | 563 | 0 | 5.0 | 521 | 163 |
| would-be A | 894 | 0 | 0 | None | 0 | 0 |
| would-be B | 242 | 0 | 0 | None | 0 | 0 |
