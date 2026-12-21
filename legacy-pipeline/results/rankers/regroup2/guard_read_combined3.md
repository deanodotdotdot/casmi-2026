# The class-1 guard: combined3_recipe400

Code 1b7d800; tier-2 out-of-fold margins build/rankers/regroup2/oof_margins_combined3_recipe400.parquet (699 molecules). Rule: results/rankers/regroup2/README.md, Part G.

| tier 2 out of fold | 20/40/40 | class1 | class1_k1 | class2 | B - A 20/40/40 | B - A class1 | forced leads | first guesses changed |
|---|---|---|---|---|---|---|---|---|
| A | 0.4563 | 0.8608 | 0.7937 | 0.7104 | | | | |
| B(0.7) | 0.4426 | 0.8635 | 0.7917 | 0.6748 | -0.0137 [-0.0184, -0.0093] | +0.0027 [-0.0073, +0.0139] | 1934 | 353 |
| B(0.8) | 0.4498 | 0.8661 | 0.7942 | 0.6914 | -0.0065 [-0.0101, -0.0029] | +0.0053 [-0.0032, +0.0151] | 1535 | 228 |
| B(0.9) | 0.4537 | 0.8628 | 0.795 | 0.7029 | -0.0026 [-0.0049, -0.0004] | +0.0020 [-0.0047, +0.0093] | 874 | 118 |
| B(0.95) | 0.4565 | 0.8648 | 0.7966 | 0.7088 | +0.0001 [-0.0014, +0.0017] | +0.0040 [-0.0011, +0.0098] | 476 | 55 |
| B(1) | 0.4563 | 0.8608 | 0.7937 | 0.7104 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | 0 | 0 |

Chosen: t* = 0.95 (the highest tier-2 out-of-fold 20/40/40 under B(t); ties at four decimals to the higher class 1, then the higher t).

Dev-set read of B(0.95) against A (dev set: tier 1 without the final slice, build/rankers/regroup/dev_glacier_clean.txt; {'tier1': 1619, 'regrouped_kept': 220, 'regrouped_resampled': 220}):

| reading | n | A | B | B - A |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.926 | 0.9267 | +0.0007 [-0.0007, +0.0031] |
| class2, would-be A | 379 | 0.8529 | 0.8529 | +0.0000 [+0.0000, +0.0000] |
| class2, would-be B | 230 | 0.8152 | 0.8152 | +0.0000 [+0.0000, +0.0000] |
| class2, regrouped, counts kept | 220 | 0.3744 | 0.3744 | +0.0000 [+0.0000, +0.0000] |
| class2, regrouped, counts resampled | 220 | 0.3244 | 0.3244 | +0.0000 [+0.0000, +0.0000] |

| criterion | difference | holds |
|---|---|---|
| class1 over refs >= 1 gains >= +0.005, interval above 0 | +0.0007 [-0.0007, +0.0031] | **no** |
| class2, would-be A >= -0.002 | +0.0000 [+0.0000, +0.0000] | yes |
| class2, would-be B >= -0.002 | +0.0000 [+0.0000, +0.0000] | yes |
| class2, regrouped, counts kept >= -0.002 | +0.0000 [+0.0000, +0.0000] | yes |
| class2, regrouped, counts resampled >= -0.002 | +0.0000 [+0.0000, +0.0000] | yes |

Adopted: no. Forced leads on the dev tier-1 rows: {'rows': 49, 'lists_whose_first_guess_changes': 19}.
