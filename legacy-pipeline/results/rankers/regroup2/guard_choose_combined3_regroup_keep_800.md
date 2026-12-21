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
