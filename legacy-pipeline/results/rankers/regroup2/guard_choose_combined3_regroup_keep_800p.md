# The class-1 guard: combined3_regroup_keep_800p

Code 1b7d800; tier-2 out-of-fold margins build/rankers/regroup2/oof_margins_combined3_regroup_keep_800p.parquet (699 molecules). Rule: results/rankers/regroup2/README.md, Part G.

| tier 2 out of fold | 20/40/40 | class1 | class1_k1 | class2 | B - A 20/40/40 | B - A class1 | forced leads | first guesses changed |
|---|---|---|---|---|---|---|---|---|
| A | 0.4543 | 0.8582 | 0.7878 | 0.7066 | | | | |
| B(0.7) | 0.4392 | 0.8614 | 0.7886 | 0.6673 | -0.0151 [-0.0199, -0.0103] | +0.0032 [-0.0077, +0.0143] | 1934 | 363 |
| B(0.8) | 0.4471 | 0.865 | 0.7903 | 0.6853 | -0.0072 [-0.0108, -0.0034] | +0.0068 [-0.0029, +0.0170] | 1535 | 243 |
| B(0.9) | 0.4522 | 0.8617 | 0.7916 | 0.6996 | -0.0021 [-0.0042, +0.0001] | +0.0035 [-0.0038, +0.0109] | 874 | 126 |
| B(0.95) | 0.4553 | 0.865 | 0.7924 | 0.7056 | +0.0010 [-0.0004, +0.0024] | +0.0068 [+0.0014, +0.0131] | 476 | 60 |
| B(1) | 0.4543 | 0.8582 | 0.7878 | 0.7066 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | 0 | 0 |

Chosen: t* = 0.95 (the highest tier-2 out-of-fold 20/40/40 under B(t); ties at four decimals to the higher class 1, then the higher t).
