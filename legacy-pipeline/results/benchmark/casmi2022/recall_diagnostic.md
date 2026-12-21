# The recall diagnostic of the CASMI 2022 new molecules (392; commit 2884016)

Where each answer is lost along the pipeline (rankers/casmidiag/diagnostic.py). Counts (share of the group).

## S1 (merge_rerank_combined3_regroup_top300)

| group | n | no usable spectrum | not in pool | outside window (mass) | in range, absent from list | in list, below 300 | within 300, out of 25 | within 25 |
|---|---|---|---|---|---|---|---|---|
| new | 392 | 1 (0.003) | 8 (0.020) | 1 (0.003) | 0 (0.000) | 51 (0.130) | 60 (0.153) | 271 (0.691) |
| would-be A | 202 | 1 (0.005) | 0 (0.000) | 0 (0.000) | 0 (0.000) | 3 (0.015) | 24 (0.119) | 174 (0.861) |
| would-be B | 182 | 0 (0.000) | 0 (0.000) | 1 (0.005) | 0 (0.000) | 48 (0.264) | 36 (0.198) | 97 (0.533) |
| would-be 3 | 8 | 0 (0.000) | 8 (1.000) | 0 (0.000) | 0 (0.000) | 0 (0.000) | 0 (0.000) | 0 (0.000) |
| AnalytiCon | 363 | 1 (0.003) | 4 (0.011) | 1 (0.003) | 0 (0.000) | 51 (0.141) | 60 (0.165) | 246 (0.678) |
| eMolecules | 29 | 0 (0.000) | 4 (0.138) | 0 (0.000) | 0 (0.000) | 0 (0.000) | 0 (0.000) | 25 (0.862) |

## poolstruct (merge_rerank_combined3_regroup_top300_poolstruct)

| group | n | no usable spectrum | not in pool | outside window (mass) | in range, absent from list | in list, below 300 | within 300, out of 25 | within 25 |
|---|---|---|---|---|---|---|---|---|
| new | 392 | 1 (0.003) | 8 (0.020) | 1 (0.003) | 0 (0.000) | 51 (0.130) | 48 (0.122) | 283 (0.722) |
| would-be A | 202 | 1 (0.005) | 0 (0.000) | 0 (0.000) | 0 (0.000) | 3 (0.015) | 19 (0.094) | 179 (0.886) |
| would-be B | 182 | 0 (0.000) | 0 (0.000) | 1 (0.005) | 0 (0.000) | 48 (0.264) | 29 (0.159) | 104 (0.571) |
| would-be 3 | 8 | 0 (0.000) | 8 (1.000) | 0 (0.000) | 0 (0.000) | 0 (0.000) | 0 (0.000) | 0 (0.000) |
| AnalytiCon | 363 | 1 (0.003) | 4 (0.011) | 1 (0.003) | 0 (0.000) | 51 (0.141) | 48 (0.132) | 258 (0.711) |
| eMolecules | 29 | 0 (0.000) | 4 (0.138) | 0 (0.000) | 0 (0.000) | 0 (0.000) | 0 (0.000) | 25 (0.862) |

## Reach and positions

| group | n | in list | within 25 / 100 / 300 / 500 | median position: all in list / reachable but out of 25 (S1) / below 300 | answer ppm: median abs / p90 abs / beyond 5 / beyond 10 | window size median / p90 / max | with a library hit |
|---|---|---|---|---|---|---|---|
| new | 392 | 383 | 224 / 289 / 332 / 344 | 17.0 / 108.0 / 795.0 | 1.26 / 2.213 / 12 / 0 | 2318.0 / 7319.0 / 22329 | 310 |
| would-be A | 202 | 201 | 166 / 189 / 198 / 199 | 5.0 / 78.0 / 2931.0 | 1.265 / 2.289 / 6 / 0 | 2252.0 / 6585.0 / 11818 | 154 |
| would-be B | 182 | 181 | 58 / 100 / 133 / 144 | 77.0 / 125.5 / 788.0 | 1.239 / 2.134 / 6 / 0 | 2504.5 / 8062.8 / 22329 | 151 |
| would-be 3 | 8 | 1 | 0 / 0 / 1 / 1 | 122.0 / 122.0 / None | 1.19 / 2.258 / 0 / 0 | 8.5 / 633.7999999999996 / 2045 | 5 |
| AnalytiCon | 363 | 358 | 200 / 264 / 307 / 319 | 19.0 / 108.0 / 795.0 | 1.239 / 2.202 / 10 / 0 | 2387.5 / 7336.300000000002 / 22329 | 290 |
| eMolecules | 29 | 25 | 24 / 25 / 25 / 25 | 2.0 / None / None | 1.391 / 3.382 / 2 / 0 | 426.0 / 6310.999999999999 / 9856 | 20 |

| group | answer within 100 | in a simulated GLACIER group |
|---|---|---|
| new | 289 | 123 |
| would-be A | 189 | 78 |
| would-be B | 100 | 45 |
| would-be 3 | 0 | 0 |
| AnalytiCon | 264 | 108 |
| eMolecules | 25 | 15 |
