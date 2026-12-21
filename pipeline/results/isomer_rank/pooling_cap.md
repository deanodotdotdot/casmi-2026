# The cap on the ranker's pooled cosine

2026-11-14. Written by [`scripts/pooling_cap.py`](scripts/pooling_cap.py) from [`pooling_cap.json`](pooling_cap.json). The pooling: `pipeline/isomer_rank/scorers.py` (`POOLINGS`).

**Result.** **The criterion fails ((a)): the pooling stays as scored.** `ranker-glacier` with the cap against `ranker-glacier` as shipped, every weight held, on the molecules the ranker never saw: the three natural-product datasets together 0.676 → 0.675, -0.001 [-0.003, +0.000] (9 up, 3 down) (n 1029); Enveda natural products 0.821 → 0.821, +0.000 [+0.000, +0.000] (2 up, 0 down) (n 168); Public natural products 0.643 → 0.642, -0.001 [-0.003, +0.000] (7 up, 3 down) (n 844).

**What the cap is.** The ranker's cosine of a molecule is the mean of its spectra's cosines weighted by adduct ([M+H]+ and [M−H]− 1, [M+NH4]+ 0.4, formate and [M−2H2O+H]+ 0.3, [M+Na]+, [M+K]+, [M+Cl]−, [M−H2O+H]+ and [M−H2O−H]− 0.2), divided by the weights' sum. A molecule with only weak-adduct spectra is so restored to full strength. The cap divides by the larger of the sum and 1: a molecule with an [M+H]+ or [M−H]− spectrum is unchanged, one with a single [M+Na]+ spectrum keeps a fifth. No weight changes; the shortlist reads the same capped cosine.

## The criterion (fixed on 14 November 2026, before any run)

> The cap is used in every set of weights built or fitted from now on when both of these hold. The reading is board-like MRR@25 (the library rule, the query's own twins hidden), on molecules the ranker never saw, paired by molecule, with a 95 % interval from 2,000 bootstrap resamples (seed 0). The comparison is `ranker-glacier` with the cap against `ranker-glacier` as shipped. Every weight is held. Nothing is fitted.
>
> (a) Over the never-seen molecules of Enveda natural products, TIMS Bench plant standards and Public natural products together, the difference is above zero.
> (b) On Enveda natural products and on Public natural products, each alone, the lower end of the interval is above −0.02.
>
> If (a) or (b) fails, the pooling stays as scored, and the result is reported.
>
> If both hold, the cap is read once on CASMI 2022 transfer and CASMI 2017: `ranker-glacier` with the cap against `ranker-glacier` as shipped, paired, on every molecule and on the key row. This read chooses nothing. If the key row's lower end is below −0.02, the cap is not used in a set proposed for submission until the user decides.

| part | molecules the ranker never saw | `ranker-glacier` as shipped → with the cap (difference [95 % interval]) | holds |
|---|---:|---|---|
| (a) the three natural-product datasets together: the difference above zero | 1029 | 0.676 → 0.675, -0.001 [-0.003, +0.000] (9 up, 3 down) | **no** |
| (b) Enveda natural products: the lower end above −0.02 | 168 | 0.821 → 0.821, +0.000 [+0.000, +0.000] (2 up, 0 down) | yes |
| (b) Public natural products: the lower end above −0.02 | 844 | 0.643 → 0.642, -0.001 [-0.003, +0.000] (7 up, 3 down) | yes |

The molecules: folds 0 to 4 (where the development choices are made), the ranker never saw them (`trained_on` false).

## The molecules the cap touches

Those whose spectra read by the ranker (with peaks, a known adduct and a usable precursor) weigh less than 1 together. "At full strength without a weight-1 spectrum": weak spectra whose weights sum to 1 or more (five [M+Na]+ spectra, say), which the cap leaves as they are.

| dataset | molecules | touched | only [M+Na]+ or [M+K]+ | only other weak adducts | at full strength without a weight-1 spectrum |
|---|---|---:|---:|---:|---:|
| Enveda natural products | every molecule (folds 0 to 4): 168 | 14 | 0 | 14 | 4 |
| Enveda natural products | the ranker never saw (folds 0 to 4): 168 | 14 | 0 | 14 | 4 |
| TIMS Bench plant standards | every molecule (folds 0 to 4): 17 | 0 | 0 | 0 | 0 |
| TIMS Bench plant standards | the ranker never saw (folds 0 to 4): 17 | 0 | 0 | 0 | 0 |
| Public natural products | every molecule (folds 0 to 4): 3,226 | 166 | 62 | 104 | 20 |
| Public natural products | the ranker never saw (folds 0 to 4): 844 | 42 | 15 | 27 | 5 |
| GNPS timsTOF stress | every molecule (folds 0 to 4): 8,012 | 155 | 113 | 42 | 1 |
| GNPS timsTOF stress | the ranker never saw (folds 0 to 4): 2,341 | 51 | 22 | 29 | 1 |
| the public test file | every molecule: 400 | 9 | 5 | 4 | 0 |

## Beside the criterion

Board-like MRR@25, each set as shipped → the same set with the cap, paired by molecule [95 % interval]. GNPS timsTOF stress is a stress set. A molecule the cap does not touch is scored exactly as before, so every difference comes from the touched ones.

**`ranker-glacier`**

| dataset | every molecule (folds 0 to 4) | the ranker never saw (folds 0 to 4) | never seen, no reference spectrum left, reachable, annotated answer (folds 0 to 4) | the cap touches (folds 0 to 4) | touched, the ranker never saw | … only [M+Na]+ or [M+K]+ | … only other weak adducts |
|---|---|---|---|---|---|---|---|
| Enveda natural products | 0.821 → 0.821, +0.000 [+0.000, +0.000] (2 up, 0 down) (n 168) | 0.821 → 0.821, +0.000 [+0.000, +0.000] (2 up, 0 down) (n 168) | – (n 0) | 0.618 → 0.618, +0.001 [+0.000, +0.002] (2 up, 0 down) (n 14) | 0.618 → 0.618, +0.001 [+0.000, +0.002] (2 up, 0 down) (n 14) | – (n 0) | 0.618 → 0.618, +0.001 [+0.000, +0.002] (2 up, 0 down) (n 14) |
| TIMS Bench plant standards | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 17) | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 17) | – (n 0) | – (n 0) | – (n 0) | – (n 0) | – (n 0) |
| Public natural products | 0.691 → 0.690, -0.001 [-0.002, +0.000] (14 up, 20 down) (n 3226) | 0.643 → 0.642, -0.001 [-0.003, +0.000] (7 up, 3 down) (n 844) | 0.488 → 0.482, -0.006 [-0.018, +0.000] (0 up, 1 down) (n 34) | 0.565 → 0.547, -0.018 [-0.044, +0.009] (14 up, 20 down) (n 166) | 0.354 → 0.334, -0.020 [-0.066, +0.006] (7 up, 3 down) (n 42) | 0.242 → 0.245, +0.002 [+0.000, +0.006] (4 up, 0 down) (n 15) | 0.416 → 0.384, -0.032 [-0.097, +0.009] (3 up, 3 down) (n 27) |
| GNPS timsTOF stress | 0.659 → 0.658, -0.000 [-0.001, +0.000] (8 up, 22 down) (n 8012) | 0.458 → 0.458, +0.000 [-0.001, +0.001] (6 up, 7 down) (n 2341) | 0.478 → 0.478, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 32) | 0.167 → 0.152, -0.015 [-0.038, +0.004] (8 up, 22 down) (n 155) | 0.304 → 0.306, +0.002 [-0.047, +0.050] (6 up, 7 down) (n 51) | 0.160 → 0.223, +0.064 [+0.002, +0.151] (5 up, 1 down) (n 22) | 0.413 → 0.368, -0.045 [-0.116, -0.004] (1 up, 6 down) (n 29) |

**`ranker`**

| dataset | every molecule (folds 0 to 4) | the ranker never saw (folds 0 to 4) | never seen, no reference spectrum left, reachable, annotated answer (folds 0 to 4) | the cap touches (folds 0 to 4) | touched, the ranker never saw | … only [M+Na]+ or [M+K]+ | … only other weak adducts |
|---|---|---|---|---|---|---|---|
| Enveda natural products | 0.805 → 0.805, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 168) | 0.805 → 0.805, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 168) | – (n 0) | 0.625 → 0.625, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 14) | 0.625 → 0.625, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 14) | – (n 0) | 0.625 → 0.625, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 14) |
| TIMS Bench plant standards | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 17) | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 17) | – (n 0) | – (n 0) | – (n 0) | – (n 0) | – (n 0) |
| Public natural products | 0.683 → 0.683, +0.000 [-0.001, +0.001] (16 up, 4 down) (n 3226) | 0.621 → 0.622, +0.001 [+0.000, +0.002] (8 up, 0 down) (n 844) | 0.461 → 0.461, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 34) | 0.583 → 0.591, +0.009 [-0.009, +0.026] (16 up, 4 down) (n 166) | 0.358 → 0.373, +0.015 [+0.001, +0.040] (8 up, 0 down) (n 42) | 0.242 → 0.245, +0.002 [+0.000, +0.006] (4 up, 0 down) (n 15) | 0.422 → 0.444, +0.022 [+0.000, +0.061] (4 up, 0 down) (n 27) |
| GNPS timsTOF stress | 0.649 → 0.649, -0.000 [-0.001, +0.000] (9 up, 22 down) (n 8012) | 0.443 → 0.443, +0.000 [-0.001, +0.001] (7 up, 7 down) (n 2341) | 0.448 → 0.448, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 32) | 0.164 → 0.147, -0.017 [-0.038, +0.003] (9 up, 22 down) (n 155) | 0.284 → 0.287, +0.004 [-0.044, +0.051] (7 up, 7 down) (n 51) | 0.160 → 0.223, +0.064 [+0.002, +0.151] (5 up, 1 down) (n 22) | 0.378 → 0.336, -0.042 [-0.109, -0.004] (2 up, 6 down) (n 29) |

**`ranker-fragments-analogues`**

| dataset | every molecule (folds 0 to 4) | the ranker never saw (folds 0 to 4) | never seen, no reference spectrum left, reachable, annotated answer (folds 0 to 4) | the cap touches (folds 0 to 4) | touched, the ranker never saw | … only [M+Na]+ or [M+K]+ | … only other weak adducts |
|---|---|---|---|---|---|---|---|
| Enveda natural products | 0.824 → 0.825, +0.000 [+0.000, +0.000] (1 up, 0 down) (n 168) | 0.824 → 0.825, +0.000 [+0.000, +0.000] (1 up, 0 down) (n 168) | – (n 0) | 0.665 → 0.667, +0.002 [+0.000, +0.005] (1 up, 0 down) (n 14) | 0.665 → 0.667, +0.002 [+0.000, +0.005] (1 up, 0 down) (n 14) | – (n 0) | 0.665 → 0.667, +0.002 [+0.000, +0.005] (1 up, 0 down) (n 14) |
| TIMS Bench plant standards | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 17) | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 17) | – (n 0) | – (n 0) | – (n 0) | – (n 0) | – (n 0) |
| Public natural products | 0.708 → 0.707, -0.000 [-0.001, +0.001] (22 up, 16 down) (n 3226) | 0.658 → 0.659, +0.001 [-0.000, +0.002] (11 up, 3 down) (n 844) | 0.482 → 0.482, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 34) | 0.597 → 0.597, -0.001 [-0.026, +0.025] (22 up, 16 down) (n 166) | 0.410 → 0.426, +0.016 [-0.006, +0.045] (11 up, 3 down) (n 42) | 0.274 → 0.284, +0.010 [-0.004, +0.029] (4 up, 1 down) (n 15) | 0.486 → 0.505, +0.019 [-0.011, +0.065] (7 up, 2 down) (n 27) |
| GNPS timsTOF stress | 0.661 → 0.660, -0.000 [-0.001, -0.000] (6 up, 24 down) (n 8012) | 0.458 → 0.458, -0.000 [-0.001, +0.001] (5 up, 7 down) (n 2341) | 0.509 → 0.509, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 32) | 0.181 → 0.161, -0.020 [-0.040, -0.001] (6 up, 24 down) (n 155) | 0.326 → 0.321, -0.006 [-0.056, +0.044] (5 up, 7 down) (n 51) | 0.184 → 0.188, +0.005 [-0.099, +0.098] (3 up, 4 down) (n 22) | 0.435 → 0.421, -0.013 [-0.065, +0.037] (2 up, 3 down) (n 29) |

**The first guesses that change** (every molecule of the primary denominator, all folds)

| dataset | set | molecules | first guess changed | between two formulas | within one formula |
|---|---|---:|---:|---:|---:|
| Enveda natural products | `ranker-glacier` | 171 | 1 | 0 | 1 |
| Enveda natural products | `ranker` | 171 | 0 | 0 | 0 |
| Enveda natural products | `ranker-fragments-analogues` | 171 | 0 | 0 | 0 |
| TIMS Bench plant standards | `ranker-glacier` | 17 | 0 | 0 | 0 |
| TIMS Bench plant standards | `ranker` | 17 | 0 | 0 | 0 |
| TIMS Bench plant standards | `ranker-fragments-analogues` | 17 | 0 | 0 | 0 |
| Public natural products | `ranker-glacier` | 3,331 | 30 | 4 | 26 |
| Public natural products | `ranker` | 3,331 | 16 | 3 | 13 |
| Public natural products | `ranker-fragments-analogues` | 3,331 | 30 | 4 | 26 |
| GNPS timsTOF stress | `ranker-glacier` | 8,020 | 64 | 33 | 31 |
| GNPS timsTOF stress | `ranker` | 8,020 | 57 | 34 | 23 |
| GNPS timsTOF stress | `ranker-fragments-analogues` | 8,020 | 80 | 36 | 44 |

## The external check (read once, only if the criterion holds)

Not read.

## The runs read

The runs with the cap are under `build/cap`; the shipped sets' runs are the refactor check's in `build/compare/new` (`isomer_rank_<run>` of each dataset's `up_to_3_spectra`). Every run: the library on, the query's own twins hidden, the cosines from the caches.

- `isomer_rank_ranker_glacier_capped`: `ranker-glacier` with the cap, against `isomer_rank_ranker_glacier_twins_run`
- `isomer_rank_ranker_capped`: `ranker` with the cap, against `isomer_rank_ranker_twins`
- `isomer_rank_ranker_fragments_analogues_capped`: `ranker-fragments-analogues` with the cap, against `isomer_rank_ranker_fragments_analogues_twins_run`

How long it took (14 November 2026): the 12 runs on the development datasets 5.5 min on the natural products and 11.4 min on GNPS timsTOF stress, two jobs of 12 processes at once (GLACIER simulated the few structures the capped shortlists brought in, and cached them); the report 1.4 min. The runs read a frozen copy of the source with the cap (build/cap/code). The public test file was cleaned by the spectra step into build/cap/test_spectra and read with the ranker's reader. The criterion failed, so the external check was not read for the cap.
