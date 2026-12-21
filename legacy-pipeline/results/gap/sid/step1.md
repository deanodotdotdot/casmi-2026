Coverage (class-2 lists of the ordinary table, 1619 lists): 98.2% of 470332 rows, 98.8% of 368352 unique keys, 39.5% of 1465 answer rows (tier-A rows 85.6%, tier-B rows 100.0%). Our `pop` is 0 for 92.6% of the rows and 70.6% of the answer rows.

| lists | n (answer in list) | answer rows the dataset covers | answer strictly top by `sid_log` | answer's percentile: `sid_log` / `pop_public` / our `pop` | MRR alone: `pop_public` / our `pop` | difference [95 %] |
|---|---|---|---|---|---|---|
| would_be_A_refs_0 | 51 (46) | 0.935 | 0.239 | 0.901 / 0.904 / 0.892 | 0.333 / 0.405 | -0.072 [-0.162, +0.008] |
| would_be_A_refs_ge_1 | 328 (324) | 0.925 | 0.302 | 0.911 / 0.911 / 0.976 | 0.517 / 0.596 | -0.078 [-0.110, -0.048] |
| regrouped_kept_refs_0 | 68 (53) | 0.982 | 0.057 | 0.736 / 0.773 / 0.640 | 0.066 / 0.059 | +0.008 [-0.029, +0.043] |
| regrouped_kept_refs_ge_1 | 152 (144) | 0.979 | 0.056 | 0.760 / 0.760 / 0.651 | 0.128 / 0.058 | +0.070 [+0.045, +0.098] |
