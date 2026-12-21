# The class-1 guard: combined3_regroup_keep_800

Code 1b7d800; tier-2 out-of-fold margins build/rankers/regroup2/oof_margins_combined3_regroup_keep_800.parquet (699 molecules). Rule: results/rankers/regroup2/README.md, Part G.

| tier 2 out of fold | 20/40/40 | class1 | class1_k1 | class2 | B - A 20/40/40 | B - A class1 | forced leads | first guesses changed |
|---|---|---|---|---|---|---|---|---|
| A | 0.4548 | 0.8534 | 0.7861 | 0.7103 | | | | |
| B(0.7) | 0.4386 | 0.8619 | 0.7879 | 0.6656 | -0.0162 [-0.0212, -0.0113] | +0.0085 [-0.0024, +0.0201] | 1934 | 391 |
| B(0.8) | 0.4464 | 0.8643 | 0.7904 | 0.6839 | -0.0084 [-0.0125, -0.0041] | +0.0109 [+0.0008, +0.0220] | 1535 | 264 |
| B(0.9) | 0.4518 | 0.8595 | 0.7918 | 0.6997 | -0.0030 [-0.0057, -0.0003] | +0.0061 [-0.0019, +0.0143] | 874 | 144 |
| B(0.95) | 0.4554 | 0.8614 | 0.7919 | 0.7079 | +0.0006 [-0.0011, +0.0024] | +0.0080 [+0.0021, +0.0149] | 476 | 71 |
| B(1) | 0.4548 | 0.8534 | 0.7861 | 0.7103 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | 0 | 0 |

Chosen: t* = 0.95 (the highest tier-2 out-of-fold 20/40/40 under B(t); ties at four decimals to the higher class 1, then the higher t).

Dev-set read of B(0.95) against A (dev set: tier 1 without the final slice, build/rankers/regroup/dev_glacier_clean.txt; {'tier1': 1619, 'regrouped_kept': 220, 'regrouped_resampled': 220}):

| reading | n | A | B | B - A |
|---|---|---|---|---|
| class1, refs >= 1 | 485 | 0.9174 | 0.9174 | +0.0000 [-0.0031, +0.0031] |
| class2, would-be A | 379 | 0.8542 | 0.8542 | +0.0000 [+0.0000, +0.0000] |
| class2, would-be B | 230 | 0.7884 | 0.7884 | +0.0000 [+0.0000, +0.0000] |
| class2, regrouped, counts kept | 220 | 0.527 | 0.527 | +0.0000 [+0.0000, +0.0000] |
| class2, regrouped, counts resampled | 220 | 0.4678 | 0.4678 | +0.0000 [+0.0000, +0.0000] |

| criterion | difference | holds |
|---|---|---|
| class1 over refs >= 1 gains >= +0.005, interval above 0 | +0.0000 [-0.0031, +0.0031] | **no** |
| class2, would-be A >= -0.002 | +0.0000 [+0.0000, +0.0000] | yes |
| class2, would-be B >= -0.002 | +0.0000 [+0.0000, +0.0000] | yes |
| class2, regrouped, counts kept >= -0.002 | +0.0000 [+0.0000, +0.0000] | yes |
| class2, regrouped, counts resampled >= -0.002 | +0.0000 [+0.0000, +0.0000] | yes |

Adopted: no. Forced leads on the dev tier-1 rows: {'rows': 49, 'lists_whose_first_guess_changes': 20}.
