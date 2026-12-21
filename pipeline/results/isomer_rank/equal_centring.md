# The equal centring of the fragment, loss and analogue terms

2026-11-14. Written by [`scripts/equal_centring.py`](scripts/equal_centring.py) from [`equal_centring.json`](equal_centring.json). The design: [ranking-stage-decoupled.md](../../docs/ranking-stage-decoupled.md), sections 3 and 6.

**Result.** **Both parts of the criterion hold: the equal centring is adopted for every set of weights fitted from now on.** Out of fold, `ranker-fragments-analogues` with the equal centring against the probability centring reads +0.000 [+0.000, +0.000] on Enveda natural products (168 molecules the ranker never saw) and -0.000 [-0.000, +0.000] on Public natural products (844); the bar is a lower end above −0.02. The fit of f, l and an cannot tell the two centrings apart: it works inside one formula's shortlisted candidates, where a centring adds one constant per term, and gives the same weights under both (f 2.3578, l 0.2871, an 3.1566), so the readings measure the centring alone. The one external read (CASMI 2022 transfer's key row): 0.367 → 0.367, -0.000 [-0.005, +0.003] (2 up, 2 down).

## The criterion (fixed on 14 November 2026, before any run)

> Equal-weight centring is adopted for every set of weights fitted from now on when both of these hold. The reading is board-like MRR@25 (the library rule, the query's own twins hidden), on molecules the ranker never saw, paired by molecule, with a 95 % interval from 2,000 bootstrap resamples (seed 0). Each side uses its own f, l and an, fitted on the natural-product development datasets by `fit.py --fit fragments` without the molecule's fold. The set is `ranker-fragments-analogues`.
>
> (a) On Enveda natural products, the lower end of the interval of (equal centring − probability centring) is above −0.02.
> (b) On Public natural products, the lower end of the same interval is above −0.02.
>
> If (a) or (b) fails, the probability centring stays for new fits too, and the result is reported.
>
> Then the form that the criterion keeps is read once on CASMI 2022 transfer and CASMI 2017: equal centring with its weights fitted on all development folds against `ranker-fragments-analogues` as shipped, paired, on every molecule and on the key row. This read chooses nothing. If the key row's lower end is below −0.02, equal centring is not used in a set proposed for submission until the user decides.

| part | dataset | molecules the ranker never saw | probability → equal (difference [95 % interval]) | holds |
|---|---|---:|---|---|
| (a) | Enveda natural products | 168 | 0.824 → 0.824, +0.000 [+0.000, +0.000] (0 up, 0 down) | yes |
| (b) | Public natural products | 844 | 0.659 → 0.659, -0.000 [-0.000, +0.000] (2 up, 1 down) | yes |

## The fits of f, l and an

`fit.py --fit fragments` under each centring: the same procedure, data and folds as the shipped fit (the natural-product development datasets' molecules the ranker never saw, inside each answer's same-formula, same-class candidates among the ranker's first 100; GNPS timsTOF stress is not fitted on; the base run is the `ranker` set without GLACIER's term). The term tables of the equal centring were computed from the same runs of the `ranker` set as the shipped fit's.

| fit | set | f | l | an | comparison sets | mean log-probability of the answer within its set | without each fold (f, l, an) |
|---|---|---:|---:|---:|---:|---:|---|
| shipped (13 November 2026, the probability centring) | `ranker-fragments` | 2.7476 | 0.5488 |  | 955 | -2.1293 | 0: 2.9454, 0.4641; 1: 2.599, 0.4306; 2: 2.9878, 0.5352; 3: 2.4834, 0.6934; 4: 2.7524, 0.6179 |
| shipped (13 November 2026, the probability centring) | `ranker-fragments-analogues` | 2.3578 | 0.2871 | 3.1566 | 955 | -1.9047 | 0: 2.4502, 0.2279, 3.2001; 1: 2.1393, 0.1155, 3.162; 2: 2.8364, 0.2613, 3.2197; 3: 2.0631, 0.4304, 3.0968; 4: 2.3702, 0.3882, 3.1155 |
| probability, fitted again | `ranker-fragments` | 2.7476 | 0.5488 |  | 955 | -2.1293 | 0: 2.9454, 0.4641; 1: 2.599, 0.4306; 2: 2.9878, 0.5352; 3: 2.4834, 0.6934; 4: 2.7524, 0.6179 |
| probability, fitted again | `ranker-fragments-analogues` | 2.3578 | 0.2871 | 3.1566 | 955 | -1.9047 | 0: 2.4502, 0.2279, 3.2001; 1: 2.1393, 0.1155, 3.162; 2: 2.8364, 0.2613, 3.2197; 3: 2.0631, 0.4304, 3.0968; 4: 2.3702, 0.3882, 3.1155 |
| equal | `ranker-fragments` | 2.7476 | 0.5488 |  | 955 | -2.1293 | 0: 2.9454, 0.4641; 1: 2.599, 0.4306; 2: 2.9878, 0.5352; 3: 2.4834, 0.6934; 4: 2.7524, 0.6179 |
| equal | `ranker-fragments-analogues` | 2.3578 | 0.2871 | 3.1566 | 955 | -1.9047 | 0: 2.4502, 0.2279, 3.2001; 1: 2.1393, 0.1155, 3.162; 2: 2.8364, 0.2613, 3.2197; 3: 2.0631, 0.4304, 3.0968; 4: 2.3702, 0.3882, 3.1155 |

Why the fits agree: over the shortlisted candidates of one formula the equal centring and the probability centring differ by one constant per term (`pipeline/isomer_rank/shortlist.py`), and the fit's softmax runs over the shortlisted candidates of one formula and class, where a constant cancels. The centring changes only how a candidate stands against the candidates of other formulas, and against those of its own formula beyond the shortlist (whose terms are 0), which the fit does not see.

## Beside the criterion

Board-like MRR@25, probability → equal, paired by molecule [95 % interval]. Development molecules of folds 0 to 4; "out of fold": each molecule's f, l and an fitted without its fold. GNPS timsTOF stress is a stress set and is not fitted on.

**`ranker-fragments-analogues`, out of fold (the criterion's runs)**

| dataset | every molecule (folds 0 to 4) | the ranker never saw (folds 0 to 4) | never seen, no reference spectrum left, reachable, annotated answer (folds 0 to 4) |
|---|---|---|---|
| Enveda natural products | 0.824 → 0.824, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 168) | 0.824 → 0.824, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 168) | – (n 0) |
| TIMS Bench plant standards | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 17) | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 17) | – (n 0) |
| Public natural products | 0.708 → 0.708, +0.000 [+0.000, +0.001] (8 up, 2 down) (n 3226) | 0.659 → 0.659, -0.000 [-0.000, +0.000] (2 up, 1 down) (n 844) | 0.485 → 0.485, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 34) |
| GNPS timsTOF stress | 0.661 → 0.662, +0.001 [+0.000, +0.002] (43 up, 26 down) (n 8012) | 0.458 → 0.459, +0.001 [+0.000, +0.003] (13 up, 10 down) (n 2341) | 0.510 → 0.507, -0.003 [-0.008, +0.000] (0 up, 1 down) (n 32) |

**`ranker-fragments`, out of fold**

| dataset | every molecule (folds 0 to 4) | the ranker never saw (folds 0 to 4) | never seen, no reference spectrum left, reachable, annotated answer (folds 0 to 4) |
|---|---|---|---|
| Enveda natural products | 0.809 → 0.809, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 168) | 0.809 → 0.809, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 168) | – (n 0) |
| TIMS Bench plant standards | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 17) | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 17) | – (n 0) |
| Public natural products | 0.688 → 0.688, +0.000 [-0.000, +0.001] (5 up, 1 down) (n 3226) | 0.628 → 0.628, +0.000 [-0.000, +0.000] (2 up, 1 down) (n 844) | 0.474 → 0.474, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 34) |
| GNPS timsTOF stress | 0.654 → 0.654, +0.000 [-0.000, +0.001] (39 up, 28 down) (n 8012) | 0.448 → 0.447, -0.000 [-0.002, +0.001] (17 up, 12 down) (n 2341) | 0.468 → 0.449, -0.019 [-0.053, +0.000] (0 up, 2 down) (n 32) |

**the shipped f, l and an under both centrings (`ranker-fragments-analogues` as shipped against the same numbers with the equal centring)**

| dataset | every molecule (folds 0 to 4) | the ranker never saw (folds 0 to 4) | never seen, no reference spectrum left, reachable, annotated answer (folds 0 to 4) |
|---|---|---|---|
| Enveda natural products | 0.824 → 0.824, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 168) | 0.824 → 0.824, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 168) | – (n 0) |
| TIMS Bench plant standards | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 17) | 0.882 → 0.882, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 17) | – (n 0) |
| Public natural products | 0.708 → 0.708, +0.000 [+0.000, +0.001] (7 up, 3 down) (n 3226) | 0.658 → 0.658, -0.000 [-0.000, +0.000] (2 up, 2 down) (n 844) | 0.482 → 0.482, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 34) |
| GNPS timsTOF stress | 0.661 → 0.662, +0.001 [+0.000, +0.002] (38 up, 26 down) (n 8012) | 0.458 → 0.459, +0.001 [-0.000, +0.002] (12 up, 10 down) (n 2341) | 0.509 → 0.507, -0.003 [-0.008, +0.000] (0 up, 1 down) (n 32) |

**The first guesses that change** (every molecule of the dataset's primary denominator, all folds)

| dataset | comparison | molecules | first guess changed | between two formulas | within one formula |
|---|---|---:|---:|---:|---:|
| Enveda natural products | `ranker-fragments-analogues`, out of fold | 171 | 0 | 0 | 0 |
| Enveda natural products | `ranker-fragments`, out of fold | 171 | 0 | 0 | 0 |
| Enveda natural products | the shipped weights | 171 | 0 | 0 | 0 |
| TIMS Bench plant standards | `ranker-fragments-analogues`, out of fold | 17 | 0 | 0 | 0 |
| TIMS Bench plant standards | `ranker-fragments`, out of fold | 17 | 0 | 0 | 0 |
| TIMS Bench plant standards | the shipped weights | 17 | 0 | 0 | 0 |
| Public natural products | `ranker-fragments-analogues`, out of fold | 3,331 | 5 | 5 | 0 |
| Public natural products | `ranker-fragments`, out of fold | 3,331 | 4 | 4 | 0 |
| Public natural products | the shipped weights | 3,331 | 4 | 4 | 0 |
| GNPS timsTOF stress | `ranker-fragments-analogues`, out of fold | 8,020 | 110 | 110 | 0 |
| GNPS timsTOF stress | `ranker-fragments`, out of fold | 8,020 | 99 | 98 | 1 |
| GNPS timsTOF stress | the shipped weights | 8,020 | 110 | 110 | 0 |

A change within one formula is between a shortlisted candidate and one beyond the shortlist, whose terms are 0: the centring's constant moves the first and not the second (on GNPS timsTOF stress, two library hits of the same library cosine, which their scores order).

## The external check (read once)

2026-11-14. The equal centring, f, l and an fitted on every development fold, against ranker-fragments-analogues as shipped.

| dataset | every molecule | the ranker never saw | never seen, no reference spectrum left, reachable, annotated answer (the key row) |
|---|---|---|---|
| CASMI 2022 transfer | 0.395 → 0.395, +0.000 [-0.001, +0.002] (6 up, 3 down) (n 468) | 0.321 → 0.322, +0.001 [-0.002, +0.002] (6 up, 3 down) (n 396) | 0.367 → 0.367, -0.000 [-0.005, +0.003] (2 up, 2 down) (n 172) |
| CASMI 2017 | 0.702 → 0.702, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 164) | 0.563 → 0.563, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 49) | 0.336 → 0.336, +0.000 [+0.000, +0.000] (0 up, 0 down) (n 16) |

| dataset | molecules | first guess changed | between two formulas | within one formula |
|---|---:|---:|---:|---:|
| CASMI 2022 transfer | 467 | 3 | 3 | 0 |
| CASMI 2017 | 163 | 0 | 0 | 0 |

The key row's lower end is above −0.02: nothing in this read keeps the equal centring from a set proposed for submission.

## The runs read

Every run is the ranking stage of this commit with the library on and the query's own twins hidden (`hide_twins.parquet`), the analogue search without the molecule's own reference spectra (`hide_noref.parquet`), the ranker's cosines from the caches, over the candidates of `build/compare/new` (the same files as `build/evaluation_runs_sim67`, which the shipped fit read). `ranker-fragments-analogues` as shipped is `<tree>/<dataset>/up_to_3_spectra/isomer_rank_ranker_fragments_analogues_twins_run` (the refactor check's run of the current code); the others are under `build/centring`:

- `isomer_rank_fragments_analogues_equal_oof`: the equal centring, weights `equal/joint_ana`
- `isomer_rank_fragments_analogues_probability_oof`: the probability centring, weights `probability/joint_ana`
- `isomer_rank_fragments_equal_oof`: the equal centring, weights `equal/joint_frag`
- `isomer_rank_fragments_probability_oof`: the probability centring, weights `probability/joint_frag`
- `isomer_rank_fragments_analogues_equal_all`: the equal centring, weights `equal_all`

How long it took (14 November 2026): the equal tables 7.8 min; the two fits 1.9 min; the 20 runs on the development datasets 14 min on the natural products and 29 min on GNPS timsTOF stress, two jobs of 12 processes at once; the report 1.4 min; the external read 45 s. The runs read the frozen copy of this commit's source (build/centring/code), so that later edits could not reach them. The check that no shipped set moved: [refactor_check_centring.md](refactor_check_centring.md).
