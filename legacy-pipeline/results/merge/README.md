# The merge's score-combination experiments (29 October 2026)

The measurements `docs/merges/merge_experiments.md` asks for before step 3 of the merge (how the library search's scores and
the class-2 ranker's scores combine into one list) is built: the feature table, its sanity checks, the rule ladder R0
to R6 with the margin variants, chosen or fitted on tier 2 and read on tier 1 under the two calibration settings, the
R1 cutoff curve, the selection rule, and the secondary experiments S1 to S4. Everything ran on this laptop's CPU;
nothing ran on Modal, Kaggle or a devbox, and no merge method was built.
The hyperparameter sweeps of the page's section 4b are in "Sensitivity" (`benchmark/merge_sweeps.py`). The merge
method was built afterwards with the settings the user chose (`docs/merges/merge_build.md`); its end-to-end readings on the
benchmark are in "The method end to end", the documentation prior added to it (`docs/merges/merge_prior.md`) in "The
documentation prior", and the tree re-ranker over its first 100 candidates with the fragmentation feature
(`docs/merges/merge_reranker.md`) in "The tree re-ranker and the fragmentation feature", at the end of this page.

```
.venv/bin/python -I benchmark/merge_features.py                 # the tables, the counts and the sanity checks
.venv/bin/python -I benchmark/merge_experiments.py              # the ladder, the selection, S1 to S4
.venv/bin/python -I benchmark/merge_experiments.py --tables     # the tables below, from the two JSON files
```

Every number on this page comes from `results/merge/experiments.json` or `results/merge/features_counts.json`; the
tables are printed from them by `benchmark/merge_experiments.py --tables` and `benchmark/merge_sweeps.py --tables`. The feature tables themselves
are under `build/merge/` (gitignored): `features_t{1,2}.parquet` and `spectrum_scores_t{1,2}.parquet`. MRR@25 is computed from the table's `is_answer` (the
scorer's rule applied once to every candidate SMILES), intervals are `benchmark.scorer.bootstrap_ci` and paired
differences `benchmark.scorer.paired_difference` (1,000 resamples, seed 0); a mix is the per-molecule value
w1 · rr(class1) + w2 · rr(class2), class 3 counted as 0, so its interval is a bootstrap over molecules too.

## What the experiments say

- **The table is sound.** The ranker alone from the table reproduces its record (0.5262 against 0.5264 on tier 1,
  0.5334 against 0.5333 on tier 2) and the answers in the window (2,284 and 2,950). The count of molecules with a hit at
  or above 0.7 does **not** match `results/merge/estimate.json` (tier 1 class 1: 1,308 against 1,414; class 2: 363
  against 475): the estimate's count is a proxy (the `cosine_padded` and `router` submissions coincide) read from the
  base-pool submissions, and it also counts molecules whose two lists coincide without a confident hit. The table's
  count equals the anchors' own code's count on the tier-A pool in all ten tier and condition pairs, and every molecule
  the table counts is in the estimate's count. The estimate's gate numbers inherit the over-count; the table's 0.7
  cutoff still scores above them everywhere. Details under "Sanity checks".
- **The selection rule picks R1, the plain cosine cutoff, under both settings, at different cutoffs**: c 0.95 under
  20/40/40 (tier-1 mix 0.3184; the best rule there, R5d, reads 0.3251 [0.3157, 0.3342], and the ranker alone, 0.3157,
  is itself inside that interval) and c 0.90 under the even setting (0.3679; best R2 at 0.3779 [0.3674, 0.3883]). The
  two settings agree on the rule and not on its point, so by the page's rule the cutoff is not proposed: it follows
  the user's mix decision.
- **The tier-2 choice does not transfer to tier 1.** Tier 2 chooses high cutoffs because its class 2 is full of
  confident wrong analogues (1,426 of 3,172 molecules have a hit at or above 0.7 under class 2, against 363 of 2,634 on
  tier 1). On tier 1 the R1 curve peaks lower (20/40/40: 0.332 at c 0.75 and 0.80; even: 0.385 at 0.70 and 0.75), and
  the router's cutoff as a candidate-level rule, R1 at 0.7, reads 0.331 (20/40/40) and 0.385 (even) on tier 1, above
  every rule chosen on tier 2 (best 0.325 and 0.378). Carrying tier 2's cutoff to tier 1 costs more (R1 reads 0.318
  at c 0.95 against 0.332 at 0.75 under 20/40/40, and 0.368 at 0.90 against 0.385 at 0.70 under even) than any paired
  difference between the rules gains (at most +0.010 against R1): the decision that matters is where the cutoff sits,
  which is a statement about the test's analogue density, not a fit.
- **The richer rules do not pay on tier 1.** Against R1 at its chosen point, paired: R2 (the ranker's agreement) adds
  +0.010 [+0.008, +0.012] at the even mix and +0.000 at 20/40/40; R5d +0.007 [+0.004, +0.010] at 20/40/40 and +0.000 at
  even; the calibrated sorts R5 and R6 are at or below R1 at the even mix. None of these clears the 0.011 spread.
  R4 (rank fusion) loses class 2 at every grid point that helps class 1.
- **The sweeps (section 4b) leave the rule and qualify its score.** No sweep overturns R1. Scoring a library hit by its
  mean cosine over the query spectra that have a row of it, instead of the best one, moves R1's tier-1 mix by more than
  the spread under both settings (+0.0126 and +0.0143) and is preferred by tier 2 too; with the ranker's window at
  10 ppm as well, by +0.0207 and +0.0233. The class-2 weight of the calibration moves R1 as much (E) and is the user's
  decision. Details under "Sensitivity".
- **Secondary**: per-adduct weights pay (S1: +0.031 [+0.015, +0.048] on tier 1's 604 molecules with several adducts,
  +0.007 [+0.003, +0.011] over all of tier 1; the weight set is proposed); a 10 ppm window holds the answer for 177
  more tier-1 molecules (2,461 against 2,284) at a mean window of 83.7 candidates against 59.2 (S2; whether that pays
  in MRR is sweep A); formula hedging costs a little at every k (S3: −0.004 at k 3 on tier 1); the demotion's own
  class-2 gain (+0.013 on tier 1 at R5d's 20/40/40 point) costs `class1_k1` −0.055 (S4).

## The feature table

`benchmark/merge_features.py` builds, per tier, one row per (condition, molecule, candidate) over the union of the
molecule's 5 ppm tier-A window (candidates with a precomputed `final30` embedding) and its library hits (the keys with
a visible same-adduct row within 10 ppm of a query spectrum, `predict.methods.rank`'s `count` set), for `class1`,
`class1_k1`, `class1_k3`, `class1_k10` and `class2`, with the columns of the page's table; plus the per-spectrum
cosines. The ranker's part is computed once per tier through `predict/ranker.py` (`RankerScorer`, on the CPU, the
query embeddings with the tokens as given) and joined to every condition; the library's part runs per condition
exactly as `predict.methods.rank` does.

| tier | molecules | spectra | window rows | empty windows | windows of one | answer in window (key / scorer) | table rows | per-spectrum rows |
|---|---|---|---|---|---|---|---|---|
| 1 | 2,634 | 6,913 | 155,864 | 79 | 58 | 2,284 / 2,284 | 886,901 | 451,716 |
| 2 | 3,172 | 19,614 | 302,752 | 32 | 36 | 2,950 / 2,950 | 1,648,680 | 1,861,236 |

| tier, condition | rows | library hits | hits in the window | molecules with a hit | best hit at or above 0.7 | window rows with visible library spectra |
|---|---|---|---|---|---|---|
| t1 class1 | 177,470 | 55,846 | 34,240 | 2,341 | 1,308 | 38,542 |
| t1 class1_k1 | 177,356 | 55,225 | 33,733 | 2,308 | 904 | 38,542 |
| t1 class1_k3 | 177,400 | 55,633 | 34,097 | 2,330 | 1,144 | 38,542 |
| t1 class1_k10 | 177,433 | 55,792 | 34,223 | 2,335 | 1,264 | 38,542 |
| t1 class2 | 177,242 | 53,827 | 32,449 | 2,241 | 363 | 36,646 |
| t2 class1 | 329,923 | 78,981 | 51,810 | 3,132 | 2,961 | 61,430 |
| t2 class1_k1 | 329,711 | 77,686 | 50,727 | 3,089 | 2,461 | 61,430 |
| t2 class1_k3 | 329,804 | 78,582 | 51,530 | 3,122 | 2,815 | 61,430 |
| t2 class1_k10 | 329,882 | 78,894 | 51,764 | 3,131 | 2,940 | 61,430 |
| t2 class2 | 329,360 | 73,431 | 46,823 | 2,827 | 1,426 | 56,082 |

### Sanity checks

| tier | ranker alone: table / record (difference; molecules differing) | answer in window: table / expected | pass |
|---|---|---|---|
| 1 | 0.5262 / 0.5264 (-0.0002; 2) | 2,284 / 2,284 | yes |
| 2 | 0.5334 / 0.5333 (+0.0001; 6) | 2,950 / 2,950 | yes |

| tier, condition | best hit at or above 0.7: table | anchors' code | estimate | estimate only: base-pool window empty / only library hits / random order | R1 at 0.7 (table) | estimate's gate | R1 at least the gate |
|---|---|---|---|---|---|---|---|
| t1 class1 | 1,308 | 1,308 | 1,414 | 77 / 7 / 22 | 0.6580 | 0.654 | yes |
| t1 class1_k1 | 904 | 904 | 1,017 | 76 / 11 / 26 | 0.5727 | 0.562 | yes |
| t1 class1_k3 | 1,144 | 1,144 | 1,254 | 76 / 10 / 24 | 0.6042 | 0.600 | yes |
| t1 class1_k10 | 1,264 | 1,264 | 1,371 | 76 / 7 / 24 | 0.6358 | 0.633 | yes |
| t1 class2 | 363 | 363 | 475 | 74 / 4 / 34 | 0.4972 | 0.463 | yes |
| t2 class1 | 2,961 | 2,961 | 2,970 | 5 / 3 / 1 | 0.8866 | 0.885 | yes |
| t2 class1_k1 | 2,461 | 2,461 | 2,509 | 12 / 23 / 13 | 0.6745 | 0.662 | yes |
| t2 class1_k3 | 2,815 | 2,815 | 2,838 | 9 / 10 / 4 | 0.7965 | 0.795 | yes |
| t2 class1_k10 | 2,940 | 2,940 | 2,952 | 5 / 6 / 1 | 0.8590 | 0.859 | yes |
| t2 class2 | 1,426 | 1,426 | 1,461 | 18 / 3 / 14 | 0.4258 | 0.340 | yes |

- The ranker alone passes (within 0.002 of its record); 2 tier-1 and 6 tier-2 molecules change their reciprocal rank,
  because the table reads the float16 precomputed embeddings while the record embedded the windows on the fly in
  float32. The answers in the window match exactly on both tiers, by the record's rule (the answer's pool key in the
  window) and by the scorer's rule (a window candidate the scorer accepts).
- The confident count fails the page's check, and the cause is in the estimate, not in the table.
  `scripts/merge_estimate.py` reads "confident" as "the `cosine_library` list is not the fallback and the
  `cosine_padded` and `router` submissions coincide", from the unsuffixed submission files, which `benchmark/baselines.py`
  made on the base pool (the `@poolA` files exist only for `cosine_padded`, `router` and `formula_random`). Below 0.7 the
  two submissions also coincide when the formula window is empty (`router` falls back to the hits in cosine order), when
  it holds only library hits, or when the window's random order happens to put the single hit first. The columns
  "estimate only" split the estimate's extra molecules into those three causes, read on the base pool; they account
  for every extra molecule, and no molecule is counted by the table and not by the estimate. The "anchors' code"
  column is an independent count: `predict.methods.rank` returns the very `cosine_padded` list as `router` exactly when
  its best cosine reaches 0.7, so `lists["router"] is lists["cosine_padded"]`, run on the tier-A pool, counts the
  confident molecules without the proxy; it equals the table's count in every row. The estimate's
  `library_when_confident_else_ranker` numbers used the library's list on those extra molecules too; the table's R1 at
  0.7 scores above them in every row, as the third check asks.

## The ladder

The list order every rule shares (section 4): the hits a rule places first in cosine order; the window candidates in
`ranker_mean` order; a hit that is also a window candidate once, at the better of its two positions; the other hits
after the window candidates in cosine order; the cut at 25. Each grid is searched on tier 2 and its point chosen by
the 20/40/40 mix and, separately, by the even mix; R5 and R6 are fit twice, with class 2 weighted twice class 1 and
equally (the four class-1 conditions pooled, a quarter of class 1's weight each). The chosen point is read on tier 1;
tier 2's reading at the same point is in-sample.

### The 20/40/40 setting (class 2 weighted twice class 1)

| rule | chosen point | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | even | 50/30/20 | 20/40/40 | 60/40/0 | 20/40/40 interval |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R0 | - | 0.526 | 0.526 | 0.526 | 0.526 | 0.526 | 0.351 | 0.421 | 0.316 | 0.526 | [0.306, 0.326] |
| R1 | c 0.95 | 0.544 | 0.529 | 0.531 | 0.535 | 0.524 | 0.356 | 0.429 | 0.318 | 0.536 | [0.308, 0.328] |
| R2 | c 0.95, k window | 0.545 | 0.530 | 0.532 | 0.535 | 0.525 | 0.356 | 0.430 | 0.319 | 0.537 | [0.309, 0.329] |
| R2m | c 0.95, k window, m 0.0078, c2 0.6 | 0.581 | 0.544 | 0.555 | 0.567 | 0.516 | 0.366 | 0.445 | 0.323 | 0.555 | [0.313, 0.332] |
| R3 | a 0.95, b 0.9, c 0.85, variant False | 0.561 | 0.533 | 0.538 | 0.546 | 0.521 | 0.361 | 0.437 | 0.321 | 0.545 | [0.311, 0.330] |
| R4 | w 0.5, k0 1 | 0.581 | 0.548 | 0.566 | 0.575 | 0.495 | 0.359 | 0.439 | 0.314 | 0.546 | [0.305, 0.324] |
| R5 | fitted | 0.566 | 0.538 | 0.545 | 0.557 | 0.517 | 0.361 | 0.438 | 0.320 | 0.546 | [0.310, 0.329] |
| R5d | demote (0.7, 0.3) | 0.571 | 0.508 | 0.536 | 0.558 | 0.527 | 0.366 | 0.444 | 0.325 | 0.553 | [0.316, 0.334] |
| R6 | fitted | 0.554 | 0.535 | 0.541 | 0.548 | 0.524 | 0.359 | 0.434 | 0.321 | 0.542 | [0.311, 0.330] |
| R5_nomargin | fitted | 0.552 | 0.536 | 0.540 | 0.547 | 0.525 | 0.359 | 0.434 | 0.320 | 0.541 | [0.311, 0.330] |

Paired against R0 and against R1 at 0.7 on tier 1 (first minus second, 95 % interval):

| rule | class1 − R0 | class1_k1 − R0 | class2 − R0 | 20/40/40 − R0 | class1 − R1@0.7 | class2 − R1@0.7 | 20/40/40 − R1@0.7 |
|---|---|---|---|---|---|---|---|
| R1 | +0.018 [+0.013, +0.023] | +0.003 [+0.001, +0.006] | -0.002 [-0.004, -0.001] | +0.003 [+0.002, +0.004] | -0.114 [-0.125, -0.103] | +0.027 [+0.022, +0.031] | -0.012 [-0.015, -0.009] |
| R2 | +0.019 [+0.014, +0.023] | +0.004 [+0.002, +0.007] | -0.002 [-0.003, -0.001] | +0.003 [+0.002, +0.004] | -0.113 [-0.124, -0.103] | +0.028 [+0.023, +0.032] | -0.012 [-0.015, -0.009] |
| R2m | +0.055 [+0.047, +0.063] | +0.018 [+0.013, +0.025] | -0.010 [-0.013, -0.007] | +0.007 [+0.005, +0.009] | -0.077 [-0.087, -0.068] | +0.019 [+0.015, +0.023] | -0.008 [-0.011, -0.005] |
| R3 | +0.034 [+0.029, +0.040] | +0.006 [+0.004, +0.010] | -0.005 [-0.006, -0.004] | +0.005 [+0.004, +0.006] | -0.097 [-0.107, -0.088] | +0.024 [+0.020, +0.029] | -0.010 [-0.013, -0.007] |
| R4 | +0.055 [+0.049, +0.061] | +0.022 [+0.017, +0.028] | -0.031 [-0.035, -0.028] | -0.002 [-0.004, +0.001] | -0.077 [-0.086, -0.069] | -0.002 [-0.007, +0.003] | -0.016 [-0.019, -0.013] |
| R5 | +0.040 [+0.034, +0.046] | +0.012 [+0.007, +0.017] | -0.009 [-0.014, -0.005] | +0.004 [+0.001, +0.007] | -0.092 [-0.102, -0.083] | +0.019 [+0.014, +0.026] | -0.011 [-0.014, -0.007] |
| R5d | +0.045 [+0.037, +0.052] | -0.018 [-0.025, -0.011] | +0.001 [-0.004, +0.006] | +0.009 [+0.006, +0.012] | -0.087 [-0.097, -0.077] | +0.030 [+0.024, +0.036] | -0.005 [-0.009, -0.002] |
| R6 | +0.028 [+0.024, +0.032] | +0.009 [+0.007, +0.011] | -0.002 [-0.003, -0.001] | +0.005 [+0.004, +0.006] | -0.104 [-0.114, -0.095] | +0.027 [+0.023, +0.032] | -0.010 [-0.013, -0.007] |
| R5_nomargin | +0.026 [+0.023, +0.029] | +0.010 [+0.008, +0.012] | -0.001 [-0.002, -0.001] | +0.005 [+0.004, +0.005] | -0.106 [-0.116, -0.097] | +0.028 [+0.023, +0.032] | -0.010 [-0.013, -0.007] |

Slices on tier 1 (np: 245 molecules; linked: 1193):

| rule | np class1 | np class1_k1 | np class2 | np 20/40/40 | linked class1 | linked class2 | linked 20/40/40 | class2 gnps | class2 np | class2 tb |
|---|---|---|---|---|---|---|---|---|---|---|
| R0 | 0.516 | 0.516 | 0.516 | 0.310 | 0.589 | 0.589 | 0.353 | 0.528 | 0.516 | 0.409 |
| R1 | 0.584 | 0.521 | 0.512 | 0.322 | 0.627 | 0.585 | 0.359 | 0.526 | 0.512 | 0.388 |
| R2 | 0.586 | 0.523 | 0.514 | 0.323 | 0.627 | 0.585 | 0.359 | 0.527 | 0.514 | 0.388 |
| R2m | 0.685 | 0.536 | 0.478 | 0.329 | 0.691 | 0.571 | 0.366 | 0.521 | 0.478 | 0.384 |
| R3 | 0.651 | 0.528 | 0.504 | 0.332 | 0.660 | 0.580 | 0.364 | 0.524 | 0.504 | 0.377 |
| R4 | 0.680 | 0.570 | 0.461 | 0.321 | 0.709 | 0.552 | 0.362 | 0.499 | 0.461 | 0.396 |
| R5 | 0.664 | 0.537 | 0.482 | 0.325 | 0.671 | 0.577 | 0.365 | 0.521 | 0.482 | 0.407 |
| R5d | 0.674 | 0.439 | 0.498 | 0.334 | 0.674 | 0.588 | 0.370 | 0.531 | 0.498 | 0.411 |
| R6 | 0.616 | 0.536 | 0.505 | 0.325 | 0.646 | 0.585 | 0.363 | 0.528 | 0.505 | 0.404 |
| R5_nomargin | 0.596 | 0.530 | 0.507 | 0.322 | 0.640 | 0.586 | 0.362 | 0.528 | 0.507 | 0.407 |

Tier 2 at the same points (in-sample: the points were chosen there):

| rule | class1 | class1_k1 | class2 | even | 50/30/20 | 20/40/40 | 60/40/0 |
|---|---|---|---|---|---|---|---|
| R0 | 0.533 | 0.533 | 0.533 | 0.356 | 0.427 | 0.320 | 0.533 |
| R1 | 0.831 | 0.615 | 0.508 | 0.446 | 0.568 | 0.369 | 0.702 |
| R2 | 0.793 | 0.607 | 0.510 | 0.435 | 0.550 | 0.363 | 0.680 |
| R2m | 0.818 | 0.636 | 0.489 | 0.436 | 0.556 | 0.359 | 0.686 |
| R3 | 0.844 | 0.631 | 0.500 | 0.448 | 0.572 | 0.369 | 0.707 |
| R4 | 0.672 | 0.618 | 0.493 | 0.389 | 0.484 | 0.332 | 0.601 |
| R5 | 0.700 | 0.611 | 0.515 | 0.405 | 0.504 | 0.346 | 0.626 |
| R5d | 0.703 | 0.572 | 0.525 | 0.409 | 0.509 | 0.351 | 0.632 |
| R6 | 0.705 | 0.623 | 0.519 | 0.408 | 0.508 | 0.349 | 0.631 |
| R5_nomargin | 0.635 | 0.583 | 0.526 | 0.387 | 0.476 | 0.338 | 0.592 |

### The even setting

| rule | chosen point | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | even | 50/30/20 | 20/40/40 | 60/40/0 | even interval |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R0 | - | 0.526 | 0.526 | 0.526 | 0.526 | 0.526 | 0.351 | 0.421 | 0.316 | 0.526 | [0.340, 0.362] |
| R1 | c 0.9 | 0.584 | 0.534 | 0.542 | 0.559 | 0.520 | 0.368 | 0.448 | 0.325 | 0.558 | [0.357, 0.378] |
| R2 | c 0.85, k window | 0.616 | 0.550 | 0.569 | 0.591 | 0.518 | 0.378 | 0.463 | 0.330 | 0.577 | [0.367, 0.388] |
| R2m | c 0.9, k window, m 0.0078, c2 0.6 | 0.607 | 0.549 | 0.564 | 0.584 | 0.514 | 0.373 | 0.458 | 0.327 | 0.570 | [0.363, 0.384] |
| R3 | a 0.9, b 0.85, c 0.8, variant False | 0.598 | 0.540 | 0.552 | 0.573 | 0.517 | 0.372 | 0.454 | 0.326 | 0.566 | [0.361, 0.382] |
| R4 | w 1.0, k0 1 | 0.605 | 0.530 | 0.572 | 0.594 | 0.397 | 0.334 | 0.422 | 0.280 | 0.522 | [0.324, 0.344] |
| R5 | fitted | 0.579 | 0.541 | 0.551 | 0.566 | 0.514 | 0.364 | 0.444 | 0.322 | 0.553 | [0.354, 0.375] |
| R5d | demote (0.7, 0.5) | 0.585 | 0.534 | 0.551 | 0.570 | 0.520 | 0.368 | 0.448 | 0.325 | 0.559 | [0.358, 0.378] |
| R6 | fitted | 0.569 | 0.540 | 0.550 | 0.560 | 0.523 | 0.364 | 0.441 | 0.323 | 0.550 | [0.353, 0.374] |
| R5_nomargin | fitted | 0.574 | 0.541 | 0.548 | 0.562 | 0.523 | 0.365 | 0.444 | 0.324 | 0.553 | [0.355, 0.376] |

Paired against R0 and against R1 at 0.7 on tier 1 (first minus second, 95 % interval):

| rule | class1 − R0 | class1_k1 − R0 | class2 − R0 | even − R0 | class1 − R1@0.7 | class2 − R1@0.7 | even − R1@0.7 |
|---|---|---|---|---|---|---|---|
| R1 | +0.058 [+0.050, +0.066] | +0.008 [+0.004, +0.013] | -0.007 [-0.009, -0.004] | +0.017 [+0.014, +0.020] | -0.074 [-0.084, -0.065] | +0.022 [+0.019, +0.026] | -0.017 [-0.021, -0.014] |
| R2 | +0.089 [+0.081, +0.099] | +0.024 [+0.018, +0.030] | -0.008 [-0.011, -0.006] | +0.027 [+0.024, +0.030] | -0.042 [-0.050, -0.035] | +0.021 [+0.017, +0.025] | -0.007 [-0.010, -0.004] |
| R2m | +0.081 [+0.072, +0.090] | +0.023 [+0.017, +0.029] | -0.013 [-0.016, -0.009] | +0.023 [+0.020, +0.026] | -0.051 [-0.059, -0.043] | +0.017 [+0.013, +0.020] | -0.011 [-0.015, -0.008] |
| R3 | +0.072 [+0.064, +0.080] | +0.014 [+0.009, +0.019] | -0.009 [-0.012, -0.007] | +0.021 [+0.018, +0.024] | -0.060 [-0.068, -0.052] | +0.020 [+0.016, +0.024] | -0.013 [-0.016, -0.010] |
| R4 | +0.079 [+0.068, +0.090] | +0.004 [-0.006, +0.014] | -0.129 [-0.136, -0.122] | -0.017 [-0.021, -0.012] | -0.053 [-0.061, -0.045] | -0.100 [-0.107, -0.092] | -0.051 [-0.055, -0.047] |
| R5 | +0.053 [+0.046, +0.060] | +0.014 [+0.009, +0.020] | -0.012 [-0.017, -0.007] | +0.014 [+0.010, +0.017] | -0.079 [-0.089, -0.070] | +0.017 [+0.012, +0.024] | -0.021 [-0.025, -0.016] |
| R5d | +0.058 [+0.051, +0.066] | +0.008 [+0.002, +0.015] | -0.006 [-0.012, -0.001] | +0.017 [+0.014, +0.021] | -0.073 [-0.083, -0.065] | +0.023 [+0.017, +0.029] | -0.017 [-0.021, -0.013] |
| R6 | +0.042 [+0.037, +0.048] | +0.014 [+0.011, +0.017] | -0.003 [-0.005, -0.002] | +0.013 [+0.011, +0.015] | -0.089 [-0.099, -0.081] | +0.026 [+0.021, +0.030] | -0.021 [-0.025, -0.018] |
| R5_nomargin | +0.047 [+0.042, +0.052] | +0.014 [+0.011, +0.018] | -0.004 [-0.005, -0.002] | +0.015 [+0.013, +0.016] | -0.085 [-0.094, -0.076] | +0.025 [+0.021, +0.030] | -0.020 [-0.023, -0.016] |

Slices on tier 1 (np: 245 molecules; linked: 1193):

| rule | np class1 | np class1_k1 | np class2 | np even | linked class1 | linked class2 | linked even | class2 gnps | class2 np | class2 tb |
|---|---|---|---|---|---|---|---|---|---|---|
| R0 | 0.516 | 0.516 | 0.516 | 0.344 | 0.589 | 0.589 | 0.392 | 0.528 | 0.516 | 0.409 |
| R1 | 0.758 | 0.523 | 0.489 | 0.416 | 0.707 | 0.577 | 0.428 | 0.524 | 0.489 | 0.357 |
| R2 | 0.832 | 0.531 | 0.474 | 0.436 | 0.760 | 0.571 | 0.444 | 0.524 | 0.474 | 0.354 |
| R2m | 0.804 | 0.539 | 0.466 | 0.423 | 0.742 | 0.566 | 0.436 | 0.520 | 0.466 | 0.353 |
| R3 | 0.796 | 0.533 | 0.481 | 0.425 | 0.734 | 0.573 | 0.435 | 0.522 | 0.481 | 0.346 |
| R4 | 0.845 | 0.591 | 0.357 | 0.401 | 0.811 | 0.435 | 0.415 | 0.402 | 0.357 | 0.307 |
| R5 | 0.705 | 0.538 | 0.475 | 0.394 | 0.696 | 0.573 | 0.423 | 0.520 | 0.475 | 0.384 |
| R5d | 0.711 | 0.502 | 0.488 | 0.400 | 0.702 | 0.579 | 0.427 | 0.524 | 0.488 | 0.386 |
| R6 | 0.684 | 0.551 | 0.496 | 0.394 | 0.674 | 0.582 | 0.419 | 0.527 | 0.496 | 0.382 |
| R5_nomargin | 0.679 | 0.532 | 0.496 | 0.392 | 0.682 | 0.581 | 0.421 | 0.527 | 0.496 | 0.384 |

Tier 2 at the same points (in-sample: the points were chosen there):

| rule | class1 | class1_k1 | class2 | even | 50/30/20 | 20/40/40 | 60/40/0 |
|---|---|---|---|---|---|---|---|
| R0 | 0.533 | 0.533 | 0.533 | 0.356 | 0.427 | 0.320 | 0.533 |
| R1 | 0.861 | 0.638 | 0.487 | 0.449 | 0.577 | 0.367 | 0.711 |
| R2 | 0.835 | 0.644 | 0.481 | 0.439 | 0.562 | 0.359 | 0.693 |
| R2m | 0.837 | 0.648 | 0.476 | 0.438 | 0.561 | 0.358 | 0.693 |
| R3 | 0.868 | 0.649 | 0.480 | 0.449 | 0.578 | 0.365 | 0.713 |
| R4 | 0.801 | 0.672 | 0.387 | 0.396 | 0.517 | 0.315 | 0.635 |
| R5 | 0.756 | 0.639 | 0.506 | 0.421 | 0.530 | 0.353 | 0.656 |
| R5d | 0.758 | 0.624 | 0.510 | 0.423 | 0.532 | 0.356 | 0.659 |
| R6 | 0.742 | 0.643 | 0.511 | 0.417 | 0.524 | 0.353 | 0.649 |
| R5_nomargin | 0.712 | 0.614 | 0.509 | 0.407 | 0.509 | 0.346 | 0.631 |

### The references

| tier, rule | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | even | 50/30/20 | 20/40/40 | 60/40/0 | 20/40/40 − R0 | even − R0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| t1 R0 | 0.526 | 0.526 | 0.526 | 0.526 | 0.526 | 0.351 | 0.421 | 0.316 | 0.526 | - | - |
| t1 R1_0.7 | 0.658 | 0.573 | 0.604 | 0.636 | 0.497 | 0.385 | 0.478 | 0.331 | 0.594 | +0.015 [+0.012, +0.018] | +0.034 [+0.030, +0.039] |
| t2 R0 | 0.533 | 0.533 | 0.533 | 0.533 | 0.533 | 0.356 | 0.427 | 0.320 | 0.533 | - | - |
| t2 R1_0.7 | 0.887 | 0.674 | 0.796 | 0.859 | 0.426 | 0.438 | 0.571 | 0.348 | 0.702 | +0.028 [+0.022, +0.033] | +0.082 [+0.075, +0.088] |

### Tier-2 grids

| rule | points | best by 20/40/40 (value) | worst by 20/40/40 | best by even (value) | worst by even |
|---|---|---|---|---|---|
| R1 | 10 | c 0.95 (0.3693) | c 0.5 (0.3177) | c 0.9 (0.4493) | c 0.5 (0.4124) |
| R2 | 60 | c 0.95, k window (0.3629) | c 0.5, k window (0.3197) | c 0.85, k window (0.4386) | c 0.5, k 1 (0.3602) |
| R2m | 360 | c 0.95, k window, m 0.0078, c2 0.6 (0.3593) | c 0.5, k window, m 0.0215, c2 0.5 (0.3189) | c 0.9, k window, m 0.0078, c2 0.6 (0.4378) | c 0.5, k 1, m 0.0078, c2 0.5 (0.3903) |
| R3 | 240 | a 0.95, b 0.9, c 0.85, variant False (0.3690) | a 0.6, b 0.55, c 0.5, variant False (0.3316) | a 0.9, b 0.85, c 0.8, variant False (0.4492) | a 0.6, b 0.55, c 0.5, variant True (0.4098) |
| R4 | 16 | w 0.5, k0 1 (0.3318) | w 2.0, k0 60 (0.2321) | w 1.0, k0 1 (0.3960) | w 2.0, k0 60 (0.3300) |
| R5d_20/40/40 | 12 | demote (0.7, 0.3) (0.3507) | demote (0.3, 1) (0.3460) | demote (0.7, 0.3) (0.4094) | demote (0.3, 1) (0.4049) |
| R5d_even | 12 | demote (0.7, 0.3) (0.3563) | demote (0.3, 1) (0.3535) | demote (0.7, 0.5) (0.4228) | demote (0.3, 0.1) (0.4197) |

### The rules one by one

- **R0**, the ranker alone: 0.526 on every tier-1 condition (it never reads the library) and 0.533 on tier 2; the
  floor every rule is paired against.
- **R1**, the cutoff: tier 2 picks c 0.95 (20/40/40) and 0.90 (even), the top of its grid; on tier 1 that keeps class 2
  close to R0 (0.524 and 0.520 against 0.526) and adds +0.018 and +0.058 on class 1. The curve below is the whole story
  of the merge in one table.
- **R2**, the cutoff with the ranker's agreement: every chosen point is "in the window at all" (k `window`); a hit the
  ranker cannot see is never promoted. Under the even setting it takes a lower cutoff (0.85) than R1 and is the best
  rule on tier 1 (0.378), +0.010 [+0.008, +0.012] over R1 paired; under 20/40/40 it equals R1.
- **R2m**, R2 with a second cutoff for unsure windows (margin below its first tier-2 quartile, 0.0078, and cosine at
  least 0.6): it lifts class 1 (np slice 0.685 against R2's 0.586 under 20/40/40) at a class-2 cost (np 0.478 against
  0.514).
- **R3**, the insertion ladder: tier 2 picks the highest thresholds of the grid (0.95/0.90/0.85 and 0.90/0.85/0.80) and
  never the "within 25" variant; on tier 1 it sits between R1 and R2.
- **R4**, reciprocal rank fusion: the only rule that lowers the tier-1 mix under both settings (paired against R1:
  −0.004 and −0.034); the fusion cannot express "trust a hit only when it is very good", so it trades class 2 for class 1
  at every point.
- **R5**, the binned calibration: on tier 1 it gains on class 1 and loses on class 2 against R0 (+0.040 and −0.009 under
  20/40/40). Part of the class-2 loss is the margin dimension of `p_window`: in the lowest-margin bin tier 2 makes rank 2
  more likely than rank 1 (the fits' tables in `experiments.json`, `fits`), which reorders the window; without the
  margin dimension (`R5_nomargin`, an addition) class 2 reads 0.525 against R5's 0.517 under 20/40/40.
- **R5d**, R5 with the demotion: the best tier-1 mix under 20/40/40 (0.3251), from class 2 (0.527, above R0) at a
  `class1_k1` cost (0.508 against R5's 0.538): the demotion pushes down the sparse-reference answer whose one reference
  does not match the query.
- **R6**, the logistic `p_hit` and the softmax `p_window`: the fit gives the cosine a weight of about 7, the ranker's
  1/rank about 3 and the matching share a small negative weight (`fits` below); on tier 1 it lands between R0 and R1 at
  both mixes.
- **The margin rows**: on tier 1, R2m reads 0.323 against R2's 0.319 under 20/40/40 and 0.373 against 0.378 under the
  even setting; R5 reads 0.320 against R5_nomargin's 0.320, and 0.364 against 0.365. The margin does not earn a place
  in the rule.

### The R1 cutoff curve

| c | t1 class1 | t1 class1_k1 | t1 class2 | t1 20/40/40 | t1 even | t2 class1 | t2 class1_k1 | t2 class2 | t2 20/40/40 | t2 even |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.50 | 0.660 | 0.563 | 0.456 | 0.314 | 0.372 | 0.886 | 0.666 | 0.351 | 0.318 | 0.412 |
| 0.55 | 0.662 | 0.568 | 0.470 | 0.320 | 0.377 | 0.886 | 0.668 | 0.372 | 0.326 | 0.419 |
| 0.60 | 0.661 | 0.570 | 0.482 | 0.325 | 0.381 | 0.887 | 0.672 | 0.393 | 0.335 | 0.427 |
| 0.65 | 0.660 | 0.572 | 0.490 | 0.328 | 0.384 | 0.887 | 0.676 | 0.410 | 0.341 | 0.432 |
| 0.70 | 0.658 | 0.573 | 0.497 | 0.330 | 0.385 | 0.887 | 0.674 | 0.426 | 0.348 | 0.437 |
| 0.75 | 0.651 | 0.570 | 0.504 | 0.332 | 0.385 | 0.884 | 0.672 | 0.440 | 0.353 | 0.442 |
| 0.80 | 0.640 | 0.561 | 0.510 | 0.332 | 0.383 | 0.883 | 0.666 | 0.455 | 0.359 | 0.446 |
| 0.85 | 0.620 | 0.548 | 0.515 | 0.330 | 0.378 | 0.875 | 0.655 | 0.472 | 0.364 | 0.449 |
| 0.90 | 0.584 | 0.534 | 0.520 | 0.325 | 0.368 | 0.861 | 0.638 | 0.487 | 0.367 | 0.449 |
| 0.95 | 0.544 | 0.529 | 0.524 | 0.318 | 0.356 | 0.831 | 0.615 | 0.508 | 0.369 | 0.446 |

Tier 2's class 2 falls from 0.508 at c 0.95 to 0.351 at c 0.50; tier 1's from 0.524 to 0.456. Tier 1's class 1 is flat
from 0.50 to 0.70 (0.658 to 0.662) and falls fast above 0.80; tier 2's stays above 0.83 until 0.95. The mixes peak
where class 1 starts to fall on tier 1 and where class 2 stops falling on tier 2.

### The fits

- 20/40/40: R6 p_hit = σ(7.153·cosine + 3.067·1/rank + -0.635·matching share -8.680); temperature 0.0404, window coverage 0.9395; R5 margin quartiles 0.0078, 0.0215, 0.0545
- even: R6 p_hit = σ(7.106·cosine + 3.145·1/rank + -0.633·matching share -8.275); temperature 0.0404, window coverage 0.9395; R5 margin quartiles 0.0078, 0.0215, 0.0545

### The selection rule

| setting | mix | best rule (tier-1 value, interval) | rules within the interval, in ladder order | selected | its point | its value | R0 within the interval |
|---|---|---|---|---|---|---|---|
| 20/40/40 | 20/40/40 | R5d (0.3251, [0.3157, 0.3342]) | R1, R2, R2m, R3, R5, R5d, R6 | R1 | c 0.95 | 0.3184 | yes (0.3157) |
| even | even | R2 (0.3779, [0.3674, 0.3883]) | R1, R2, R2m, R3, R5d | R1 | c 0.9 | 0.3679 | no (0.3508) |

Each rule's tier-1 mix against the selected rule's, paired (first minus second, 95 % interval):

| rule | 20/40/40 mix − R1 (c 0.95) | even mix − R1 (c 0.9) |
|---|---|---|
| R0 | -0.003 [-0.004, -0.002] | -0.017 [-0.020, -0.014] |
| R1 | selected | selected |
| R2 | +0.000 [-0.000, +0.001] | +0.010 [+0.008, +0.012] |
| R2m | +0.004 [+0.003, +0.006] | +0.006 [+0.003, +0.008] |
| R3 | +0.002 [+0.002, +0.003] | +0.004 [+0.003, +0.005] |
| R4 | -0.004 [-0.006, -0.002] | -0.034 [-0.039, -0.029] |
| R5 | +0.002 [-0.001, +0.004] | -0.003 [-0.006, -0.000] |
| R5d | +0.007 [+0.004, +0.010] | +0.000 [-0.003, +0.003] |
| R6 | +0.002 [+0.001, +0.003] | -0.004 [-0.006, -0.002] |

The rule, written before the runs: the simplest rule whose tier-1 score at the mix is within the bootstrap interval
of the best rule's tier-1 score at that mix. Under both settings that is R1, the first rung of the ladder; under
20/40/40 the ranker alone is inside the interval as well. The two settings choose different cutoffs (0.95 and 0.90),
so they agree on the rule and disagree on its point; the page asks to propose nothing in that case, and the choice of
the cutoff is the user's, through the mix.

## The secondary experiments

### S1: adduct weights

| adduct | start | searched |
|---|---|---|
| [M+CH2O2-H]- | 0.8 | 0.3 |
| [M+Cl]- | 0.6 | 0.2 |
| [M+H]+ | 1 | 1 |
| [M+K]+ | 0.6 | 0.2 |
| [M+NH4]+ | 0.9 | 0.4 |
| [M+Na]+ | 0.6 | 0.2 |
| [M-2H2O+H]+ | 0.9 | 0.3 |
| [M-H2O+H]+ | 0.9 | 0.2 |
| [M-H2O-H]- | 0.9 | 0.2 |
| [M-H]- | 0.9 | 1 |

Tier 2, 1,953 molecules with several adducts: plain mean 0.5268, start 0.5350, searched 0.5434 (searched − plain +0.017 [+0.010, +0.023]).

| tier-1 subset | n | plain mean | searched weights | searched − plain | start − plain |
|---|---|---|---|---|---|
| multi_adduct | 604 | 0.6421 | 0.6729 | +0.031 [+0.015, +0.048] | +0.020 [+0.010, +0.032] |
| both_mode | 133 | 0.5373 | 0.5551 | +0.018 [-0.003, +0.040] | +0.007 [-0.002, +0.017] |
| all | 2,634 | 0.5262 | 0.5333 | +0.007 [+0.003, +0.011] | +0.005 [+0.002, +0.007] |

The search (coordinate passes over the ten adducts, weights 0.2 to 1.0 by 0.1, from the page's starting weights)
keeps [M+H]+ and [M-H]- at 1.0 and lowers every other adduct to 0.2 to 0.4. On tier 1 the paired gain on the 604
molecules with several adducts clears its interval, so the weight set is proposed; on the 133 both-mode molecules the
interval still includes 0. With uniform weights the weighted mean reproduces R0 exactly on both tiers
(`plain_mean_equals_R0`).

### S2: window coverage

| tier, slice | n | 5 ppm | 10 ppm | union of per-spectrum 5 ppm windows | window size mean / median at 5 ppm | at 10 ppm | union |
|---|---|---|---|---|---|---|---|
| t1 all | 2,634 | 2,284 | 2,461 | 2,315 | 59.2 / 31 | 83.7 / 52 | 62.4 / 35 |
| t1 gnps | 2,365 | 2,023 | 2,194 | 2,053 | 54.7 / 28 | 79.4 / 48 | 57.7 / 31 |
| t1 np | 245 | 238 | 243 | 239 | 95.2 / 73 | 117.6 / 98 | 99.7 / 85 |
| t1 tb | 24 | 23 | 24 | 23 | 129.4 / 119 | 166.0 / 169.5 | 135.6 / 125.5 |
| t2 all | 3,172 | 2,950 | 3,077 | 3,022 | 95.4 / 55 | 120.2 / 82 | 101.1 / 60 |

Widening the consensus window to 10 ppm finds the answer for 177 more tier-1 molecules (171 of them in gnps) and 127
more on tier 2; the union of the per-spectrum 5 ppm windows finds 34 more on tier 1 and loses 3, and 77 more on tier 2
and loses 5 (`gained_by_union`, `lost_by_union`). The cost in candidates is in the size columns. Whether the wider
window pays in MRR is sweep A.

### S3: formula hedging

| setting | rule | tier | k 3 | k 5 | k 10 | class2 none / k3 |
|---|---|---|---|---|---|---|
| 20/40/40 | R1 (c 0.95) | t2 | -0.004 [-0.005, -0.004] | -0.002 [-0.002, -0.001] | -0.001 [-0.001, -0.000] | 0.5079 / 0.4987 |
| 20/40/40 | R1 (c 0.95) | t1 | -0.004 [-0.004, -0.003] | -0.001 [-0.001, -0.001] | -0.000 [-0.000, -0.000] | 0.5239 / 0.5180 |
| even | R1 (c 0.9) | t2 | -0.004 [-0.004, -0.004] | -0.002 [-0.002, -0.001] | -0.000 [-0.001, -0.000] | 0.4868 / 0.4772 |
| even | R1 (c 0.9) | t1 | -0.004 [-0.004, -0.003] | -0.001 [-0.001, -0.001] | -0.000 [-0.000, -0.000] | 0.5197 / 0.5136 |

Hedging after the k-th guess of the leading composition costs a little at every k on both tiers, mostly on class 2:
the ranker's order already spreads its guesses over the window's formulas where that is warranted. Not proposed.

### S4: the demotion alone

| setting | demotion (x, f) | tier | f = 1 reproduces R0 | class2 | class1_k1 | class1_k3 | class1 |
|---|---|---|---|---|---|---|---|
| 20/40/40 | (0.7, 0.3) | t2 | yes | +0.013 [+0.011, +0.015] | -0.073 [-0.079, -0.067] | -0.023 [-0.027, -0.018] | -0.004 [-0.008, -0.001] |
| 20/40/40 | (0.7, 0.3) | t1 | yes | +0.013 [+0.011, +0.016] | -0.055 [-0.061, -0.049] | -0.021 [-0.025, -0.015] | +0.003 [-0.001, +0.006] |
| even | (0.7, 0.5) | t2 | yes | +0.001 [+0.001, +0.001] | -0.005 [-0.006, -0.004] | -0.002 [-0.002, -0.001] | -0.000 [-0.001, +0.000] |
| even | (0.7, 0.5) | t1 | yes | +0.001 [+0.001, +0.002] | -0.003 [-0.004, -0.002] | -0.002 [-0.002, -0.001] | +0.000 [-0.000, +0.001] |

At the 20/40/40 point (x 0.7, f 0.3) the demotion alone gains class 2 +0.013 on both tiers and costs `class1_k1`
−0.055 (tier 1) and −0.073 (tier 2): in a sparse-reference class-1 molecule the answer itself has visible spectra
that do not match the query well, and the demotion cannot tell it from a class-2 decoy. The even setting's point
(f 0.5) moves almost nothing. The demotion is only worth its cost at a mix with little class 1 and few sparse
references.

## Seconds per stage

| stage | seconds |
|---|---|
| table build t1: embed_queries | 50.2 |
| table build t1: ranker_windows | 1.0 |
| table build t1: library_queries | 0.3 |
| table build t1: library_class1 | 10.2 |
| table build t1: library_class1_k1 | 8.9 |
| table build t1: library_class1_k3 | 9.4 |
| table build t1: library_class1_k10 | 9.5 |
| table build t1: library_class2 | 8.5 |
| table build t1: keys_and_compositions | 3.7 |
| table build t1: write | 0.5 |
| table build t1: tier_total | 102.5 |
| table build t2: embed_queries | 142.4 |
| table build t2: ranker_windows | 1.7 |
| table build t2: library_queries | 0.7 |
| table build t2: library_class1 | 26.6 |
| table build t2: library_class1_k1 | 23.3 |
| table build t2: library_class1_k3 | 24.2 |
| table build t2: library_class1_k10 | 25.3 |
| table build t2: library_class2 | 21.3 |
| table build t2: keys_and_compositions | 5.6 |
| table build t2: write | 1.2 |
| table build t2: tier_total | 272.9 |
| table build: loading the ranker, embeddings, pool and library | 5.2 |
| sanity checks (both tiers, with the anchors' code per condition) | 185.1 |
| experiments: load | 0.6 |
| experiments: r1_curve | 4.4 |
| experiments: grid_R1 | 3.0 |
| experiments: grid_R2 | 17.9 |
| experiments: grid_R2m | 107.8 |
| experiments: grid_R3 | 77.1 |
| experiments: grid_R4 | 5.3 |
| experiments: fits_20/40/40 | 0.5 |
| experiments: fits_even | 0.2 |
| experiments: S1 | 21.0 |
| experiments: S3 | 11.9 |
| experiments: S4 | 14.7 |
| experiments: total | 300.1 |

The table build took 102.5 s (tier 1) and 272.9 s (tier 2), well under the page's 30-minute alarm; the log
timestamps are continuous (`build/merge/features_build.log`), so no sleep interrupted it.

## Sensitivity (the sweeps of section 4b)

```
.venv/bin/python -I benchmark/merge_features.py --variants 3:10 7.5:10 10:10 5:5 5:20   # sweep A's tables (from the saved query embeddings)
.venv/bin/python -I benchmark/merge_sweeps.py                                           # sweeps A to H into experiments.json, key "sweeps"
.venv/bin/python -I benchmark/merge_sweeps.py --tables                                  # the tables below
```

Each sweep varies one setting of the structure or of a fit, refits or re-chooses the rule on tier 2 with the same
objective as the ladder, and reads tier 1 at the new point, paired against the base reading of the same rule. The
targets are the selected rule of each setting (R1 under both) and the best rule of each setting (R5d under 20/40/40,
R2 under even); sweep D concerns the fitted rules R5, R5d and R6, sweep E every rung. A setting **moves** a target when
its tier-1 mix differs from the base by more than the spread, 0.011. Sweep H is an addition to the page: the settings
that moved the selected rule, combined.

What the sweeps say about the selection:

- **The rule stands; the library's score and the ranker's window move its score.** The selection (R1) is not
  overturned by any sweep: the wider grids (C) move no rule by more than +0.0060 (R1 under even, cutoff 0.875), the bootstrap refits
  (F) choose R1's cutoff 0.95 in all 20 resamples under 20/40/40 (and 0.90 or 0.85 under even, largest move 0.0104),
  and the reversed read (F: fit on tier 1, read on tier 2) puts R1 first of all rules on tier 2 under both settings,
  where the forward read had R5d (20/40/40) and R2 (even) first on tier 1: the order of the rules flips with the
  direction, so the richer rules' small lead on tier 1 is not a property of the rules.
- **The library's score as the mean over the query spectra with a row of the candidate** (sweep B, "library mean")
  moves R1 by +0.0126 [+0.0098, +0.0153] (20/40/40) and +0.0143 [+0.0105, +0.0182] (even), and tier 2 itself prefers it
  (0.3725 against 0.3693, and 0.4550 against 0.4493): it is the setting the sweep supports. With it, tier 2 chooses
  cutoffs of 0.7 and 0.6 instead of 0.95 and 0.90. The best cosine times the matching share moves R1 under even only
  (+0.0111) and tier 2 prefers the base there, so it is not supported.
- **The ranker's window at 10 ppm** adds +0.0080 and +0.0087 on its own (within the spread; tier 2 prefers it,
  0.3727 and 0.4521), and on top of the library mean the two together move R1 by +0.0207 [+0.0161, +0.0254] and
  +0.0233 [+0.0175, +0.0289] (H), again preferred by tier 2 (0.3758 and 0.4575). A 3 ppm window costs −0.042; the
  library's own tolerance (5 or 20 ppm) changes nothing beyond the even setting's +0.0103 at 5 ppm, which comes from a
  re-chosen cutoff (0.85).
- **S1's adduct weights** add +0.0039 and +0.0038 to R1 alone and, with the library mean, +0.0160 and +0.0181 (H).
- **The calibration mix (E) moves R1 by more than the spread as well, and it is the user's.** At a class-2 weight of 0.5 R1's
  cutoff drops to 0.85 and the 20/40/40 score rises by +0.0116; at a weight of 2 or more the cutoff is 0.95 and the even
  score falls by −0.0118. The weight is the mix decision; E shows every rung but R4 trading the same way: a lower
  weight buys class 1 with class 2.
- **The fitted rules' own settings do not change the order** (D): R5's and R5d's bin widths, rank bins and smoothing move
  them by at most 0.0021; R6's temperature at 0.1 is preferred by tier 2 over the fitted 0.0404 and moves R6 by +0.0061 and
  +0.0110 (the likelihood-fitted temperature is sharper than the one that ranks best), and the L2 penalty moves it down
  by up to −0.0116, probably a scale effect: the penalty is added to a mean log-loss that is small because most
  hits are negatives. At the temperature
  tier 2 prefers (0.1) R6 reads 0.3749 under even, below R2's 0.3779; the higher tier-1 readings at 0.2 to 1.0 are not
  what tier 2 would pick.
- **Finer demotion and hedging change nothing** (G): the finer demotion grid moves R5d by at most 0.0003; hedging after
  the first or second guess of the leading formula costs −0.021 to −0.024 and −0.007 to −0.008, and later hedging a
  little less than nothing.

### The summary: what moves the selected rule

Tier-1 score at the setting's mix after the sweep setting is refit or re-chosen on tier 2, its paired move against the base reading, and **moves** where the move exceeds the spread (0.011). Base: R1, 20/40/40 0.3184; R1, even 0.3679.

| sweep | setting | R1, 20/40/40 | R1, even |
|---|---|---|---|
| A | ranker 3 ppm | 0.2761 (-0.0424 [-0.0478, -0.0369]) **moves** | 0.3256 (-0.0423 [-0.0481, -0.0364]) **moves** |
| A | ranker 5 ppm | 0.3184 (+0.0000 [+0.0000, +0.0000]) | 0.3679 (+0.0000 [+0.0000, +0.0000]) |
| A | ranker 7.5 ppm | 0.3241 (+0.0057 [+0.0026, +0.0085]) | 0.3738 (+0.0059 [+0.0027, +0.0089]) |
| A | ranker 10 ppm | 0.3265 (+0.0080 [+0.0041, +0.0117]) | 0.3766 (+0.0087 [+0.0044, +0.0127]) |
| A | library 5 ppm | 0.3186 (+0.0002 [-0.0004, +0.0009]) | 0.3781 (+0.0103 [+0.0080, +0.0128]) |
| A | library 20 ppm | 0.3182 (-0.0002 [-0.0007, +0.0002]) | 0.3673 (-0.0005 [-0.0012, +0.0001]) |
| B | ranker mean | 0.3184 (+0.0000 [+0.0000, +0.0000]) | 0.3679 (+0.0000 [+0.0000, +0.0000]) |
| B | ranker max | 0.3149 (-0.0035 [-0.0071, +0.0001]) | 0.3757 (+0.0078 [+0.0040, +0.0116]) |
| B | ranker best1 | 0.3149 (-0.0035 [-0.0071, +0.0001]) | 0.3757 (+0.0078 [+0.0040, +0.0116]) |
| B | ranker best2 | 0.3162 (-0.0022 [-0.0047, +0.0002]) | 0.3767 (+0.0089 [+0.0058, +0.0118]) |
| B | ranker best3 | 0.3176 (-0.0009 [-0.0028, +0.0010]) | 0.3672 (-0.0006 [-0.0025, +0.0011]) |
| B | ranker trimmed | 0.3185 (+0.0000 [-0.0018, +0.0018]) | 0.3684 (+0.0006 [-0.0011, +0.0024]) |
| B | library best | 0.3184 (+0.0000 [+0.0000, +0.0000]) | 0.3679 (+0.0000 [+0.0000, +0.0000]) |
| B | library mean | 0.3310 (+0.0126 [+0.0098, +0.0153]) **moves** | 0.3822 (+0.0143 [+0.0105, +0.0182]) **moves** |
| B | library best_x_share | 0.3291 (+0.0107 [+0.0087, +0.0126]) | 0.3790 (+0.0111 [+0.0085, +0.0140]) **moves** |
| H | library mean | 0.3310 (+0.0126 [+0.0098, +0.0153]) **moves** | 0.3822 (+0.0143 [+0.0105, +0.0182]) **moves** |
| H | library mean + S1 adduct weights | 0.3344 (+0.0160 [+0.0128, +0.0193]) **moves** | 0.3859 (+0.0181 [+0.0140, +0.0221]) **moves** |
| H | S1 adduct weights | 0.3224 (+0.0039 [+0.0018, +0.0061]) | 0.3717 (+0.0038 [+0.0018, +0.0058]) |
| H | library mean + ranker 10 ppm | 0.3392 (+0.0207 [+0.0161, +0.0254]) **moves** | 0.3912 (+0.0233 [+0.0175, +0.0289]) **moves** |
| C | R1 wider grid | 0.3184 (+0.0000 [+0.0000, +0.0000]) | 0.3738 (+0.0060 [+0.0043, +0.0078]) |
| E | class-2 weight 0.5 | 0.3300 (+0.0116) **moves** | 0.3783 (+0.0104) |
| E | class-2 weight 1 | 0.3247 (+0.0063) | 0.3679 (+0.0000) |
| E | class-2 weight 2 | 0.3184 (+0.0000) | 0.3561 (-0.0118) **moves** |
| E | class-2 weight 4 | 0.3184 (+0.0000) | 0.3561 (-0.0118) **moves** |
| E | class-2 weight 8 | 0.3184 (+0.0000) | 0.3561 (-0.0118) **moves** |
| F | 20 bootstrap refits on tier 2 | mean 0.3184, sd 0.0000, range [0.3184, 0.3184] (largest move 0.0000) | mean 0.3705, sd 0.0046, range [0.3679, 0.3783] (largest move 0.0104) |

The best rules of the ladder (R5d, 20/40/40; R2, even) and the fitted rules of sweeps D and G: the rows that move (of 114; every row is in `experiments.json`, `sweeps.sensitivity`, and in the per-sweep tables below):

| sweep | setting | target | tier-2 mix | tier-1 mix (move [interval]) |
|---|---|---|---|---|
| A | ranker 3 ppm | R5d, 20/40/40 | 0.3463 | 0.2828 (-0.0423 [-0.0476, -0.0369]) **moves** |
| A | ranker 3 ppm | R2, even | 0.4344 | 0.3294 (-0.0485 [-0.0547, -0.0421]) **moves** |
| D | L2 0.01 | R6, even | 0.3683 | 0.3527 (-0.0112 [-0.0128, -0.0095]) **moves** |
| D | L2 0.1 | R6, even | 0.3644 | 0.3522 (-0.0116 [-0.0134, -0.0099]) **moves** |
| D | L2 1.0 | R6, even | 0.3641 | 0.3522 (-0.0116 [-0.0134, -0.0099]) **moves** |
| D | temperature 0.1 | R6, even | 0.4278 | 0.3749 (+0.0110 [+0.0090, +0.0131]) **moves** |
| D | temperature 0.2 | R6, even | 0.4212 | 0.3792 (+0.0153 [+0.0126, +0.0179]) **moves** |
| D | temperature 0.5 | R6, even | 0.413 | 0.3783 (+0.0145 [+0.0113, +0.0176]) **moves** |
| D | temperature 1.0 | R6, even | 0.4092 | 0.3762 (+0.0124 [+0.0090, +0.0156]) **moves** |
| E | class-2 weight 2 | R2, even | - | 0.3565 (-0.0214) **moves** |
| E | class-2 weight 4 | R2, even | - | 0.3565 (-0.0214) **moves** |
| E | class-2 weight 8 | R2, even | - | 0.3565 (-0.0214) **moves** |

### Per sweep: the best and the worst tier-2 setting, and the tier-1 value at each

| sweep | target | best tier-2 setting (tier-2 / tier-1) | worst tier-2 setting (tier-2 / tier-1) | base tier-1 |
|---|---|---|---|---|
| A | R1, 20/40/40 | ranker 10 ppm (0.3727 / 0.3265) | ranker 3 ppm (0.3647 / 0.2761) | 0.3184 |
| A | R5d, 20/40/40 | ranker 10 ppm (0.3547 / 0.3341) | ranker 3 ppm (0.3463 / 0.2828) | 0.3251 |
| A | R1, even | ranker 10 ppm (0.4521 / 0.3766) | ranker 3 ppm (0.4458 / 0.3256) | 0.3679 |
| A | R2, even | ranker 10 ppm (0.4468 / 0.3765) | ranker 3 ppm (0.4344 / 0.3294) | 0.3779 |
| B | R1, 20/40/40 | library mean (0.3725 / 0.3310) | ranker max (0.3597 / 0.3149) | 0.3184 |
| B | R5d, 20/40/40 | library mean (0.3653 / 0.3269) | ranker max (0.3438 / 0.3269) | 0.3251 |
| B | R1, even | library mean (0.4550 / 0.3822) | ranker max (0.4427 / 0.3757) | 0.3679 |
| B | R2, even | library mean (0.4446 / 0.3827) | ranker max (0.4322 / 0.3753) | 0.3779 |
| D | R5, 20/40/40 | cos bins 0.05 (0.3515 / 0.3182) | cos bins 0.2 (0.3398 / 0.3208) | 0.3199 |
| D | R5, even | cos bins 0.05 (0.4274 / 0.3630) | cos bins 0.2 (0.4031 / 0.3653) | 0.3645 |
| D | R6, 20/40/40 | cosine only (0.3624 / 0.3239) | L2 0.1 (0.3241 / 0.3162) | 0.3206 |
| D | R6, even | cosine only (0.4408 / 0.3700) | L2 1.0 (0.3641 / 0.3522) | 0.3638 |
| D | R5d, 20/40/40 | cos bins 0.05 (0.3560 / 0.3234) | cos bins 0.2 (0.3442 / 0.3261) | 0.3251 |
| D | R5d, even | cos bins 0.05 (0.4300 / 0.3661) | cos bins 0.2 (0.4066 / 0.3702) | 0.3682 |

### A: tolerances

| setting | answer in window t1 / t2 | R0 tier-1 class 2 | R1, 20/40/40: tier-2 / tier-1 (move) | R5d, 20/40/40: tier-2 / tier-1 (move) | R1, even: tier-2 / tier-1 (move) | R2, even: tier-2 / tier-1 (move) |
|---|---|---|---|---|---|---|
| ranker 3 ppm | 1,874 / 2,844 | 0.4452 | 0.3647 / 0.2761 (-0.0424) | 0.3463 / 0.2828 (-0.0423) | 0.4458 / 0.3256 (-0.0423) | 0.4344 / 0.3294 (-0.0485) |
| ranker 5 ppm | 2,284 / 2,950 | 0.5262 | 0.3693 / 0.3184 (+0.0000) | 0.3507 / 0.3251 (+0.0000) | 0.4493 / 0.3679 (+0.0000) | 0.4386 / 0.3779 (+0.0000) |
| ranker 7.5 ppm | 2,401 / 3,026 | 0.5372 | 0.3713 / 0.3241 (+0.0057) | 0.3531 / 0.3313 (+0.0063) | 0.4509 / 0.3738 (+0.0059) | 0.4429 / 0.3743 (-0.0035) |
| ranker 10 ppm | 2,462 / 3,077 | 0.5412 | 0.3727 / 0.3265 (+0.0080) | 0.3547 / 0.3341 (+0.0090) | 0.4521 / 0.3766 (+0.0087) | 0.4468 / 0.3765 (-0.0014) |
| library 5 ppm | 2,284 / 2,950 | 0.5262 | 0.3688 / 0.3186 (+0.0002) | 0.3510 / 0.3250 (-0.0001) | 0.4496 / 0.3781 (+0.0103) | 0.4379 / 0.3768 (-0.0011) |
| library 20 ppm | 2,284 / 2,950 | 0.5262 | 0.3670 / 0.3182 (-0.0002) | 0.3509 / 0.3249 (-0.0002) | 0.4465 / 0.3673 (-0.0005) | 0.4391 / 0.3779 (+0.0001) |

The points chosen on tier 2 at each tolerance:

| setting | R1, 20/40/40 | R5d, 20/40/40 | R1, even | R2, even |
|---|---|---|---|---|
| ranker 3 ppm | c 0.95 | demote (0.7, 0.3) | c 0.9 | c 0.85, k window |
| ranker 5 ppm | c 0.95 | demote (0.7, 0.3) | c 0.9 | c 0.85, k window |
| ranker 7.5 ppm | c 0.95 | demote (0.7, 0.3) | c 0.9 | c 0.9, k window |
| ranker 10 ppm | c 0.95 | demote (0.7, 0.3) | c 0.9 | c 0.9, k window |
| library 5 ppm | c 0.95 | demote (0.7, 0.3) | c 0.85 | c 0.85, k window |
| library 20 ppm | c 0.95 | demote (0.7, 0.3) | c 0.9 | c 0.85, k window |

### B: the combination over spectra

| setting | R0 class 2 t1 / t2 | R1, 20/40/40: tier-2 / tier-1 (move) | R5d, 20/40/40: tier-2 / tier-1 (move) | R1, even: tier-2 / tier-1 (move) | R2, even: tier-2 / tier-1 (move) |
|---|---|---|---|---|---|
| ranker mean | 0.5262 / 0.5334 | 0.3693 / 0.3184 (+0.0000) | 0.3507 / 0.3251 (+0.0000) | 0.4493 / 0.3679 (+0.0000) | 0.4386 / 0.3779 (+0.0000) |
| ranker max | 0.5198 / 0.5115 | 0.3597 / 0.3149 (-0.0035) | 0.3438 / 0.3269 (+0.0018) | 0.4427 / 0.3757 (+0.0078) | 0.4322 / 0.3753 (-0.0026) |
| ranker best1 | 0.5198 / 0.5115 | 0.3597 / 0.3149 (-0.0035) | 0.3438 / 0.3269 (+0.0018) | 0.4427 / 0.3757 (+0.0078) | 0.4322 / 0.3753 (-0.0026) |
| ranker best2 | 0.5226 / 0.5247 | 0.3658 / 0.3162 (-0.0022) | 0.3496 / 0.3266 (+0.0015) | 0.4470 / 0.3767 (+0.0089) | 0.4367 / 0.3764 (-0.0015) |
| ranker best3 | 0.5252 / 0.5298 | 0.3678 / 0.3176 (-0.0009) | 0.3515 / 0.3263 (+0.0012) | 0.4488 / 0.3672 (-0.0006) | 0.4383 / 0.3774 (-0.0004) |
| ranker trimmed | 0.5266 / 0.5305 | 0.3679 / 0.3185 (+0.0000) | 0.3507 / 0.3278 (+0.0028) | 0.4481 / 0.3684 (+0.0006) | 0.4375 / 0.3786 (+0.0007) |
| library best | - | 0.3693 / 0.3184 (+0.0000) | 0.3507 / 0.3251 (+0.0000) | 0.4493 / 0.3679 (+0.0000) | 0.4386 / 0.3779 (+0.0000) |
| library mean | - | 0.3725 / 0.3310 (+0.0126) | 0.3653 / 0.3269 (+0.0018) | 0.4550 / 0.3822 (+0.0143) | 0.4446 / 0.3827 (+0.0048) |
| library best_x_share | - | 0.3678 / 0.3291 (+0.0107) | 0.3505 / 0.3216 (-0.0034) | 0.4463 / 0.3790 (+0.0111) | 0.4364 / 0.3783 (+0.0004) |

### C: wider rule grids

| rule | points | setting | chosen point | tier-2 mix | tier-1 mix | base tier-1 | move |
|---|---|---|---|---|---|---|---|
| R1 | 28 | 20/40/40 | c 0.95 | 0.3693 | 0.3184 | 0.3184 | +0.0000 [+0.0000, +0.0000] |
| R1 | 28 | even | c 0.875 | 0.4498 | 0.3738 | 0.3679 | +0.0060 [+0.0043, +0.0078] |
| R2 | 80 | 20/40/40 | c 0.95, k window | 0.3629 | 0.3189 | 0.3189 | +0.0000 [+0.0000, +0.0000] |
| R2 | 80 | even | c 0.85, k window | 0.4386 | 0.3779 | 0.3779 | +0.0000 [+0.0000, +0.0000] |
| R2m | 480 | 20/40/40 | c 0.95, k window, m 0.0078, c2 0.6 | 0.3592 | 0.3226 | 0.3226 | +0.0000 [+0.0000, +0.0000] |
| R2m | 480 | even | c 0.9, k window, m 0.0078, c2 0.6 | 0.4378 | 0.3735 | 0.3735 | +0.0000 [+0.0000, +0.0000] |
| R3 | 3840 | 20/40/40 | a 0.95, b 0.9, c 0.85, variant False, positions (1, 2, 4), after 25 | 0.3700 | 0.3212 | 0.3206 | +0.0006 [+0.0004, +0.0008] |
| R3 | 3840 | even | a 0.9, b 0.85, c 0.8, variant False, positions (1, 2, 3), after 25 | 0.4501 | 0.3723 | 0.3716 | +0.0007 [+0.0004, +0.0010] |
| R4 | 48 | 20/40/40 | w 0.5, k0 0.5 | 0.3330 | 0.3142 | 0.3142 | +0.0000 [-0.0003, +0.0003] |
| R4 | 48 | even | w 1, k0 0.5 | 0.3990 | 0.3374 | 0.3341 | +0.0033 [+0.0024, +0.0043] |

### D: calibration settings (tier-2 mix / tier-1 mix, move against the base fit)

| setting | R5, 20/40/40 | R5, even | R6, 20/40/40 | R6, even | R5d, 20/40/40 | R5d, even |
|---|---|---|---|---|---|---|
| cos bins 0.05 | 0.3515 / 0.3182 (-0.0017) | 0.4274 / 0.3630 (-0.0015) | - | - | 0.3560 / 0.3234 (-0.0016) | 0.4300 / 0.3661 (-0.0021) |
| cos bins 0.1 (base) | 0.3460 / 0.3199 (+0.0000) | 0.4207 / 0.3645 (+0.0000) | - | - | 0.3507 / 0.3251 (+0.0000) | 0.4228 / 0.3682 (+0.0000) |
| cos bins 0.2 | 0.3398 / 0.3208 (+0.0009) | 0.4031 / 0.3653 (+0.0008) | - | - | 0.3442 / 0.3261 (+0.0010) | 0.4066 / 0.3702 (+0.0020) |
| fine rank bins | 0.3454 / 0.3195 (-0.0004) | 0.4205 / 0.3658 (+0.0013) | - | - | 0.3502 / 0.3249 (-0.0001) | 0.4225 / 0.3690 (+0.0009) |
| smoothing 1 | 0.3460 / 0.3199 (+0.0000) | 0.4207 / 0.3645 (+0.0000) | - | - | 0.3507 / 0.3251 (+0.0000) | 0.4228 / 0.3682 (+0.0000) |
| smoothing 5 | 0.3460 / 0.3199 (+0.0000) | 0.4207 / 0.3645 (+0.0000) | - | - | 0.3507 / 0.3251 (+0.0000) | 0.4228 / 0.3682 (+0.0000) |
| smoothing 20 | 0.3460 / 0.3199 (+0.0000) | 0.4208 / 0.3647 (+0.0002) | - | - | 0.3507 / 0.3251 (+0.0000) | 0.4229 / 0.3683 (+0.0001) |
| cosine only | - | - | 0.3624 / 0.3239 (+0.0033) | 0.4408 / 0.3700 (+0.0062) | - | - |
| cos + 1/rank | - | - | 0.3517 / 0.3212 (+0.0006) | 0.4228 / 0.3647 (+0.0009) | - | - |
| cos + ranker score | - | - | 0.3578 / 0.3234 (+0.0028) | 0.4334 / 0.3690 (+0.0051) | - | - |
| cos + 1/rank + matching share (base) | - | - | 0.3487 / 0.3206 (+0.0000) | 0.4174 / 0.3638 (+0.0000) | - | - |
| + margin | - | - | 0.3485 / 0.3205 (-0.0000) | 0.4173 / 0.3633 (-0.0006) | - | - |
| + margin + log window size | - | - | 0.3503 / 0.3208 (+0.0002) | 0.4224 / 0.3640 (+0.0001) | - | - |
| L2 0.01 | - | - | 0.3248 / 0.3163 (-0.0043) | 0.3683 / 0.3527 (-0.0112) **moves** | - | - |
| L2 0.1 | - | - | 0.3241 / 0.3162 (-0.0044) | 0.3644 / 0.3522 (-0.0116) **moves** | - | - |
| L2 1.0 | - | - | 0.3241 / 0.3162 (-0.0044) | 0.3641 / 0.3522 (-0.0116) **moves** | - | - |
| temperature 0.01 | - | - | 0.3327 / 0.3150 (-0.0056) | 0.3868 / 0.3548 (-0.0090) | - | - |
| temperature 0.02 | - | - | 0.3387 / 0.3184 (-0.0022) | 0.3987 / 0.3588 (-0.0051) | - | - |
| temperature 0.05 | - | - | 0.3509 / 0.3218 (+0.0012) | 0.4217 / 0.3659 (+0.0021) | - | - |
| temperature 0.1 | - | - | 0.3523 / 0.3266 (+0.0061) | 0.4278 / 0.3749 (+0.0110) **moves** | - | - |
| temperature 0.2 | - | - | 0.3445 / 0.3289 (+0.0083) | 0.4212 / 0.3792 (+0.0153) **moves** | - | - |
| temperature 0.5 | - | - | 0.3346 / 0.3272 (+0.0067) | 0.4130 / 0.3783 (+0.0145) **moves** | - | - |
| temperature 1.0 | - | - | 0.3303 / 0.3255 (+0.0049) | 0.4092 / 0.3762 (+0.0124) **moves** | - | - |
| R5 rank bins for the window | - | - | 0.3409 / 0.3177 (-0.0029) | 0.4061 / 0.3605 (-0.0033) | - | - |

### E: the calibration mix (class-2 weight against class 1 in the fit and the grid choice; read on tier 1)

| rule | weight 0.5: point; class1 / class2 | weight 1: point; class1 / class2 | weight 2: point; class1 / class2 | weight 4: point; class1 / class2 | weight 8: point; class1 / class2 |
|---|---|---|---|---|---|
| R0 | -; 0.526 / 0.526 | -; 0.526 / 0.526 | -; 0.526 / 0.526 | -; 0.526 / 0.526 | -; 0.526 / 0.526 |
| R1 | c 0.85; 0.620 / 0.515 | c 0.9; 0.584 / 0.520 | c 0.95; 0.544 / 0.524 | c 0.95; 0.544 / 0.524 | c 0.95; 0.544 / 0.524 |
| R2 | c 0.85, k window; 0.616 / 0.518 | c 0.85, k window; 0.616 / 0.518 | c 0.95, k window; 0.545 / 0.525 | c 0.95, k window; 0.545 / 0.525 | c 0.95, k window; 0.545 / 0.525 |
| R2m | c 0.9, k window, m 0.0545, c2 0.6; 0.655 / 0.498 | c 0.9, k window, m 0.0078, c2 0.6; 0.607 / 0.514 | c 0.95, k window, m 0.0078, c2 0.6; 0.581 / 0.516 | c 0.95, k window, m 0.0078, c2 0.6; 0.581 / 0.516 | c 0.95, k window, m 0.0078, c2 0.6; 0.581 / 0.516 |
| R3 | a 0.85, b 0.8, c 0.7, variant False; 0.628 / 0.511 | a 0.9, b 0.85, c 0.8, variant False; 0.598 / 0.517 | a 0.95, b 0.9, c 0.85, variant False; 0.561 / 0.521 | a 0.95, b 0.9, c 0.85, variant False; 0.561 / 0.521 | a 0.95, b 0.9, c 0.85, variant False; 0.561 / 0.521 |
| R4 | w 2, k0 1; 0.593 / 0.244 | w 1, k0 1; 0.605 / 0.397 | w 0.5, k0 1; 0.581 / 0.495 | w 0.5, k0 1; 0.581 / 0.495 | w 0.5, k0 1; 0.581 / 0.495 |
| R5 | -; 0.587 / 0.513 | -; 0.579 / 0.514 | -; 0.566 / 0.517 | -; 0.550 / 0.519 | -; 0.542 / 0.519 |
| R5d | demote (0.7, 0.5); 0.591 / 0.518 | demote (0.7, 0.5); 0.585 / 0.520 | demote (0.7, 0.3); 0.571 / 0.527 | demote (0.7, 0.1); 0.556 / 0.533 | demote (0.7, 0.1); 0.546 / 0.535 |
| R6 | -; 0.577 / 0.521 | -; 0.569 / 0.523 | -; 0.554 / 0.524 | -; 0.542 / 0.525 | -; 0.536 / 0.526 |

The same points' tier-1 mixes (20/40/40 / even):

| rule | weight 0.5 | weight 1 | weight 2 | weight 4 | weight 8 |
|---|---|---|---|---|---|
| R0 | 0.3157 / 0.3508 | 0.3157 / 0.3508 | 0.3157 / 0.3508 | 0.3157 / 0.3508 | 0.3157 / 0.3508 |
| R1 | 0.3300 / 0.3783 | 0.3247 / 0.3679 | 0.3184 / 0.3561 | 0.3184 / 0.3561 | 0.3184 / 0.3561 |
| R2 | 0.3303 / 0.3779 | 0.3303 / 0.3779 | 0.3189 / 0.3565 | 0.3189 / 0.3565 | 0.3189 / 0.3565 |
| R2m | 0.3301 / 0.3842 | 0.3269 / 0.3735 | 0.3226 / 0.3656 | 0.3226 / 0.3656 | 0.3226 / 0.3656 |
| R3 | 0.3300 / 0.3796 | 0.3264 / 0.3716 | 0.3206 / 0.3606 | 0.3206 / 0.3606 | 0.3206 / 0.3606 |
| R4 | 0.2160 / 0.2788 | 0.2799 / 0.3341 | 0.3142 / 0.3586 | 0.3142 / 0.3586 | 0.3142 / 0.3586 |
| R5 | 0.3226 / 0.3667 | 0.3216 / 0.3645 | 0.3199 / 0.3609 | 0.3175 / 0.3562 | 0.3161 / 0.3537 |
| R5d | 0.3252 / 0.3695 | 0.3249 / 0.3682 | 0.3251 / 0.3660 | 0.3243 / 0.3629 | 0.3232 / 0.3604 |
| R6 | 0.3241 / 0.3663 | 0.3229 / 0.3638 | 0.3206 / 0.3595 | 0.3185 / 0.3558 | 0.3175 / 0.3539 |

### F: fit stability (20 bootstrap resamples of tier 2's molecules, seed 0)

| rule | setting | base tier-1 mix | resampled mean | sd | min | max | points chosen (count) |
|---|---|---|---|---|---|---|---|
| R1 | 20/40/40 | 0.3184 | 0.3184 | 0.0000 | 0.3184 | 0.3184 | {"c": 0.95} ×20 |
| R1 | even | 0.3679 | 0.3705 | 0.0046 | 0.3679 | 0.3783 | {"c": 0.9} ×15; {"c": 0.85} ×5 |
| R2 | 20/40/40 | 0.3189 | 0.3192 | 0.0014 | 0.3189 | 0.3251 | {"c": 0.95, "k": "window"} ×19; {"c": 0.9, "k": "window"} ×1 |
| R2 | even | 0.3779 | 0.3759 | 0.0040 | 0.3681 | 0.3779 | {"c": 0.85, "k": "window"} ×16; {"c": 0.9, "k": "window"} ×4 |
| R2m | 20/40/40 | 0.3226 | 0.3228 | 0.0010 | 0.3226 | 0.3269 | {"c": 0.95, "c2": 0.6, "k": "window", "m": 0.007812231779098511} ×19; {"c": 0.9, "c2": 0.6, "k": "window", "m": 0.007812231779098511} ×1 |
| R2m | even | 0.3735 | 0.3779 | 0.0033 | 0.3735 | 0.3802 | {"c": 0.85, "c2": 0.6, "k": "window", "m": 0.007812231779098511} ×13; {"c": 0.9, "c2": 0.6, "k": "window", "m": 0.007812231779098511} ×7 |
| R3 | 20/40/40 | 0.3206 | 0.3207 | 0.0001 | 0.3206 | 0.3208 | {"a": 0.95, "b": 0.9, "c": 0.85, "variant": false} ×13; {"a": 0.95, "b": 0.9, "c": 0.8, "variant": false} ×7 |
| R3 | even | 0.3716 | 0.3701 | 0.0036 | 0.3610 | 0.3728 | {"a": 0.9, "b": 0.85, "c": 0.8, "variant": false} ×13; {"a": 0.9, "b": 0.8, "c": 0.75, "variant": false} ×3; {"a": 0.95, "b": 0.85, "c": 0.8, "variant": false} ×2; {"a": 0.95, "b": 0.8, "c": 0.75, "variant": false} ×1; {"a": 0.95, "b": 0.9, "c": 0.8, "variant": false} ×1 |
| R4 | 20/40/40 | 0.3142 | 0.3142 | 0.0000 | 0.3142 | 0.3142 | {"k0": 1, "w": 0.5} ×20 |
| R4 | even | 0.3341 | 0.3341 | 0.0000 | 0.3341 | 0.3341 | {"k0": 1, "w": 1.0} ×20 |
| R5 | 20/40/40 | 0.3199 | 0.3206 | 0.0012 | 0.3192 | 0.3227 | {} ×20 |
| R5 | even | 0.3645 | 0.3653 | 0.0016 | 0.3629 | 0.3694 | {} ×20 |
| R5d | 20/40/40 | 0.3251 | 0.3254 | 0.0009 | 0.3239 | 0.3276 | {"demote": [0.7, 0.3]} ×15; {"demote": [0.7, 0.1]} ×5 |
| R5d | even | 0.3682 | 0.3687 | 0.0016 | 0.3666 | 0.3726 | {"demote": [0.7, 0.5]} ×14; {"demote": [0.7, 0.3]} ×6 |
| R6 | 20/40/40 | 0.3206 | 0.3206 | 0.0003 | 0.3201 | 0.3210 | fitted |
| R6 | even | 0.3638 | 0.3638 | 0.0006 | 0.3628 | 0.3646 | fitted |

The reversed read (chosen or fit on tier 1, read on tier 2):

| setting | rule | point chosen on tier 1 | tier-1 value (in-sample) | tier-2 read |
|---|---|---|---|---|
| 20/40/40 | R0 | - | 0.3157 | 0.3201 |
| 20/40/40 | R1 | c 0.8 | 0.3321 | 0.3587 |
| 20/40/40 | R2 | c 0.75, k 25 | 0.3331 | 0.3457 |
| 20/40/40 | R2m | c 0.8, k 25, m 0.0119, c2 0.6 | 0.3325 | 0.3492 |
| 20/40/40 | R3 | a 0.75, b 0.7, c 0.65, variant True | 0.3333 | 0.3449 |
| 20/40/40 | R4 | w 0.5, k0 1 | 0.3142 | 0.3318 |
| 20/40/40 | R5 | fitted | 0.3293 | 0.3437 |
| 20/40/40 | R5d | demote (0.7, 0.1) | 0.3350 | 0.3459 |
| 20/40/40 | R6 | coef (7.75, 3.59, -1.02), intercept -8.1609, temperature 0.05153 | 0.3275 | 0.3549 |
| even | R0 | - | 0.3508 | 0.3556 |
| even | R1 | c 0.75 | 0.3852 | 0.4416 |
| even | R2 | c 0.7, k window | 0.3859 | 0.4290 |
| even | R2m | c 0.8, k 25, m 0.0329, c2 0.6 | 0.3860 | 0.4330 |
| even | R3 | a 0.75, b 0.7, c 0.65, variant False | 0.3853 | 0.4401 |
| even | R4 | w 0.5, k0 1 | 0.3586 | 0.3886 |
| even | R5 | fitted | 0.3792 | 0.4127 |
| even | R5d | demote (0.7, 0.3) | 0.3837 | 0.4136 |
| even | R6 | coef (7.78, 3.66, -1.05), intercept -7.777, temperature 0.05153 | 0.3762 | 0.4296 |

20/40/40: the rules by their tier-2 read after a tier-1 fit: R1, R6, R2m, R5d, R2, R3, R5, R4, R0; by their tier-1 read after the tier-2 fit: R5d, R2m, R3, R6, R5, R2, R1, R0, R4.

even: the rules by their tier-2 read after a tier-1 fit: R1, R3, R2m, R6, R2, R5d, R5, R4, R0; by their tier-1 read after the tier-2 fit: R2, R2m, R3, R5d, R1, R5, R6, R0, R4.

### G: finer demotion and hedging grids

| setting | R5d chosen on the finer grid | tier-2 mix | tier-1 mix (move) | S4: best tier-2 class-2 gain (x, f) | its class2 / class1_k1 / class1_k3 change, tier 2 |
|---|---|---|---|---|---|
| 20/40/40 | demote (0.8, 0.2) | 0.3510 | 0.3250 (-0.0000 [-0.0004, +0.0003]) | (0.8, 0.0) | +0.0215 / -0.2068 / -0.0823 |
| even | demote (0.8, 0.5) | 0.4229 | 0.3678 (-0.0003 [-0.0007, -0.0000]) | (0.8, 0.0) | +0.0215 / -0.2068 / -0.0823 |

Hedging, finer k (tier-1 mix against no hedging, paired):

| target | k1 | k2 | k3 | k5 | k10 | k15 |
|---|---|---|---|---|---|---|
| R1, 20/40/40 | -0.0222 [-0.0243, -0.0203] | -0.0077 [-0.0086, -0.0068] | -0.0035 [-0.0040, -0.0030] | -0.0011 [-0.0013, -0.0009] | -0.0002 [-0.0003, -0.0002] | -0.0001 [-0.0001, -0.0000] |
| R5d, 20/40/40 | -0.0236 [-0.0255, -0.0216] | -0.0076 [-0.0084, -0.0068] | -0.0032 [-0.0036, -0.0028] | -0.0011 [-0.0013, -0.0009] | -0.0002 [-0.0003, -0.0001] | -0.0001 [-0.0001, -0.0001] |
| R1, even | -0.0224 [-0.0245, -0.0204] | -0.0078 [-0.0087, -0.0069] | -0.0035 [-0.0040, -0.0030] | -0.0011 [-0.0013, -0.0009] | -0.0002 [-0.0003, -0.0002] | -0.0001 [-0.0001, -0.0000] |
| R2, even | -0.0210 [-0.0229, -0.0192] | -0.0072 [-0.0080, -0.0063] | -0.0034 [-0.0039, -0.0029] | -0.0010 [-0.0012, -0.0008] | -0.0002 [-0.0003, -0.0002] | -0.0001 [-0.0001, -0.0000] |

### H (an addition): the selected rule with the settings that moved it, together

| combination | R0 tier-1 class 2 | R1, 20/40/40: point; tier-2 / tier-1 (move [interval]) | R1, even: point; tier-2 / tier-1 (move [interval]) |
|---|---|---|---|
| library mean | 0.5262 | c 0.7; 0.3725 / 0.3310 (+0.0126 [+0.0098, +0.0153]) **moves** | c 0.6; 0.4550 / 0.3822 (+0.0143 [+0.0105, +0.0182]) **moves** |
| library mean + S1 adduct weights | 0.5333 | c 0.7; 0.3766 / 0.3344 (+0.0160 [+0.0128, +0.0193]) **moves** | c 0.65; 0.4582 / 0.3859 (+0.0181 [+0.0140, +0.0221]) **moves** |
| S1 adduct weights | 0.5333 | c 0.95; 0.3732 / 0.3224 (+0.0039 [+0.0018, +0.0061]) | c 0.9; 0.4525 / 0.3717 (+0.0038 [+0.0018, +0.0058]) |
| library mean + ranker 10 ppm | 0.5412 | c 0.7; 0.3758 / 0.3392 (+0.0207 [+0.0161, +0.0254]) **moves** | c 0.6; 0.4575 / 0.3912 (+0.0233 [+0.0175, +0.0289]) **moves** |

### Seconds per sweep

| sweep | seconds |
|---|---|
| A | 71.4 |
| base grids | 77.9 |
| B | 100.2 |
| C | 512.5 |
| D | 52.9 |
| E | 18.7 |
| F | 187.7 |
| G | 50.8 |
| H | 13.0 |
| A: building the w3_l10 tables (tier 1 / tier 2) | 49.4 / 124.1 |
| A: building the w7.5_l10 tables (tier 1 / tier 2) | 54.6 / 132.3 |
| A: building the w10_l10 tables (tier 1 / tier 2) | 55.6 / 131.3 |
| A: building the w5_l5 tables (tier 1 / tier 2) | 44.4 / 118.5 |
| A: building the w5_l20 tables (tier 1 / tier 2) | 57.0 / 135.8 |


## Choices made, and deviations

1. **Branch.** The page's section 4b (commit `5c6fcdd`) was committed by the coordinator onto `merge-experiments`
   itself (the working tree had it checked out), not onto `merge-design`, which stays at `33703f3`; so no merge or
   cherry-pick was needed, and `merge-design` was not touched.
2. **The confident-count check failed as written**; the cause is the estimate's proxy (above), confirmed by an
   independent count with the anchors' code. The experiments ran after the cause was found, as the page asks.
3. **Hits outside the tier-A pool.** One library key (`XDMOKLUPESOCSR`) has no tier-A row; a hit on it would be dropped,
   as the anchors' guesses drop it (`smiles_of`). It is never a hit in any condition (`hits_not_in_pool` 0); the confident
   count including such keys is recorded beside the table's.
4. **Extra columns**: `sum_cosine` (the sum of the per-spectrum best cosines, for sweep B's mean), `window_index` (the
   candidate's position in its window, the ranker's tie order and S1's join key), `candidate_metric_key` (the scorer's
   key of the candidate SMILES; it differs from the pool key for some candidates, which is why `is_answer` uses the
   scorer's key) and `answer_key_in_window` (the record's coverage rule) beside `answer_in_window` (the scorer's).
5. **The query embeddings** are saved under `build/merge/query_embeddings_t{tier}.npy`, so that sweep A re-windows
   without re-embedding.
6. **List order details.** R0 lists the window candidates only. Every other rule keeps the hits outside the window
   after the window candidates, so R1 at a cutoff above every hit is R0 plus that tail. Ties: by the cosine order
   (`lib_rank`, ties by key) among hits, by the ranker's rank (ties by window order) among window candidates, then by
   key.
7. **R3's positions** are read as "after the ranker's top N" with N = position − 1 (rank 2 = after the ranker's top 1),
   the hits of one threshold in cosine order, so a second inserted hit sits behind the first; "otherwise after the
   ranker's top 10" applies to every remaining hit, including those of cosine 0. The "within 25" variant is a dimension
   of R3's grid, not a separate rung.
8. **R4** counts a rank beyond 25 like a missing one (26), so that a present deep rank never scores below a missing one;
   ties by the ranker's rank, then the cosine order.
9. **R5's bins.** The "no hit" cosine bin holds the hits with cosine 0 (no library row passed the 0.05 bound); the 0.1
   bins cover the rest (1.0 in the top bin). The agreement bins add ">25" inside the window. The margin bins are the
   tier-2 class-2 quartiles plus a bin for windows of one. An empty cell takes its cosine bin's (or rank bin's) share,
   and an empty bin the overall share. The weights are normalised to a mean of 1 over the pooled hits.
10. **R5_nomargin** (rank bins only) is added to read the margin's effect, and is not a rung of the ladder.
11. **R5d** multiplies `p_window` (not `p_hit`) and then takes the larger of the two for a hit in the window.
12. **R6's `p_window`** is the softmax times the tier-2 coverage (0.9395, the share of non-empty class-2 windows holding
    the answer), so that it is a probability of the same event as `p_hit`; the temperature maximises the answer's
    softmax likelihood over the molecules whose window holds it. The matching share is `n_spectra_matching /
    n_query_spectra`.
13. **The grid objective** is the setting's mix of `benchmark.run.MIXES` with class 1 read as the `class1` condition
    (as the mixes define it) and class 3 as 0; the first best point in grid order wins ties. The fits pool the four
    class-1 conditions; the grid choice does not.
14. **The ladder's order for the selection** is R1, R2, R2m, R3, R4, R5, R5d, R6 (each variant after its base rule); R0
    and R5_nomargin are read but not selectable. The selection is reported as agreeing on the rule and not on the point.
15. **S1**: [M-2H2O+H]+ and [M-H2O-H]-, absent from the page's starting list, start at their parent adduct's 0.9; the
    grid is 0.2 to 1.0 by 0.1; the passes visit the adducts by spectrum count and stop at the first pass without a
    change; the objective is the ranker alone's tier-2 MRR@25 over the 1,953 molecules with several adducts.
16. **S3** hedges after the k-th guess of the top guess's composition, inserting the first remaining candidate of each
    other composition present among the window candidates, in list order; a candidate RDKit cannot parse has no
    composition and is never inserted.
17. **S4** uses R5's window probability by rank bins alone (the `R5_nomargin` fit) so that f = 1 reproduces R0 exactly
    (checked per condition and tier); R5's own table reorders the window even without a demotion.
18. **Class 3** is not in the table (every method scores 0 there by construction); the mixes count it as 0.
19. **The sweeps' targets** are the selected rule of each setting (R1) and the best rule of each setting (R5d under
    20/40/40, R2 under even); sweep D runs on R5, R6 and R5d whatever was selected, sweep E on every rung. Every sweep
    setting is refit or re-chosen on tier 2 with the ladder's objective and read on tier 1, paired against the base
    reading of the same rule; "moves" compares the rounded tier-1 mixes with the spread, 0.011.
20. **A**: the variant tables are rebuilt from the saved query embeddings, the ranker's 3, 7.5 and 10 ppm windows with
    the library at 10 ppm, the library's 5 and 20 ppm windows with the ranker at 5 ppm (`features_counts.json`,
    `sweep_a_variants`).
21. **B**: "best k" is the mean of a candidate's k best spectra (best 1 is the maximum); the trimmed mean drops the
    highest and the lowest spectrum when there are at least three; the library's "mean" is the mean over the query
    spectra with a visible same-adduct row of the candidate of each spectrum's best cosine to it (`sum_cosine /
    n_spectra_rows`). A replaced score also drives the cosine order, R5's cosine bins and the demotion.
22. **C**: R1 from 0.300 to 0.975 by 0.025 (below the page's range as well); R2 and R2m with k also 2 and 50 on the base
    cutoffs; R3 the four position sets times "after the ranker's top" 5, 10, 25 or never, times the base thresholds and
    the variant (3,840 points); R4 w 0.25 to 8 times k0 0.5 to 100 (48 points).
23. **D**: smoothing pulls a cell toward its parent bin's share (an m-estimate), not toward one half, which would give
    an empty cell a probability of 0.5; the fine rank bins replace both the agreement bins and the window's rank bins;
    "agreement as the ranker's score" is `ranker_mean` (0 outside the window) with an in-window indicator; the L2
    penalty is added to the mean weighted log-loss, so its scale is that of the loss; the fixed temperatures keep the
    coverage factor.
24. **E**: a class-2 weight r fits with class 2 weighted r times class 1 and chooses grid points by
    class1 + r · class2, so r = 2 is the 20/40/40 choice and r = 1 the even one; each point is read at both mixes.
25. **F**: 20 resamples of tier 2's molecules with replacement (seed 0), applied as molecule weights to every fit and
    grid choice; R6's points are continuous and not counted. The reversed read fits and chooses on tier 1 with the same
    grids and reads tier 2.
26. **G**: the finer demotion grid (49 points) is chosen on tier 2 for R5d; S4's finer grid uses the `R5_nomargin`
    window probability, as S4 does.
27. **H is an addition** to the page: the selected rule with the settings that moved it combined, each re-chosen on
    tier 2. The combination of all three (library mean, S1 weights, 10 ppm) was not run, because the per-spectrum
    cosines S1 needs exist only at 5 ppm.

The build (`docs/merges/merge_build.md`, section "The method end to end" below):

28. **The S1 check failed as written and passes once the fill is separated.** The end-to-end S1 exceeds the table's
    reading by +0.0065 to +0.0072 on tier 1 (the brief's tolerance is 0.005). The cause is step 8, the 10 ppm fill,
    which the first round's tables do not have; `benchmark/merge_build_report.py` splits the difference molecule by
    molecule (an answer found for a molecule whose table holds no accepted candidate can only come from the fill) and
    checks the rest (+0.0003) against 0.005. Tier 2 is checked the same way as an addition.
29. **Ties in the window** are broken by key, as the brief says ("stable ties by key"), where the tables used the window
    (mass) order; they differ only among candidates with identical scores (identical embeddings), 2 or 3 tier-1
    molecules per condition.
30. **merge_random's fill.** The window's permutation is drawn per molecule from `default_rng(0)` in molecule order,
    as `formula_random` draws it; the fill's candidates (the 10 ppm window minus the 5 ppm one) are permuted by a second
    generator, `default_rng(1)` (`fill_seed`), drawn for every molecule in the same order, so that the window's order is
    `formula_random`'s and the draws do not depend on the condition.
31. **Truncated windows.** Only the best 100 candidates of a window are kept per molecule (`predict.merge.KEEP`), and a
    fill window is computed only where the 5 ppm window holds fewer than 50 (`FILL_BELOW`); a list that would need more
    raises instead of guessing. No run raised.
32. **Library hits are the keys with a tier-A pool row** (`keep=scorer.smiles_of`), as the anchors' guesses and the
    tables drop the others (one library key, never a hit).
33. **The ranker reads the spectra with peaks.** A test spectrum left empty by the cleaning still counts towards the
    consensus mass and the library search (it has no rows), but not towards the ranker's mean, unless all of a
    molecule's spectra are empty. The benchmark's query sets have no empty spectrum, and the placeholder has none.
34. **Class 3 is scored as measured** in the mixes (0.002 to 0.008, from tautomers of the answers under other pool
    keys), where the first round counted it as 0; the hiding forbids the pool key, a frozen definition left unchanged.
35. **Caches reused**: the first round's query embeddings (`build/merge/query_embeddings_t{1,2}.npy`), after a fresh
    embedding of 64 spectra matched them exactly, and the tier-B evaluation's fingerprint caches.
36. **The hook in `benchmark/baselines.py`**: the merge methods run in their own pass (`run_merge_tier`), the ranker's side
    once per tier and the library hits once per condition for all methods of the invocation; `--pool-tiers` must equal
    the tiers the methods' parameters name, so the two invocations are `@poolAB` (S0, S3) and `@poolA` (S1, S2). The
    anchors' list is now `predict.methods.ANCHORS` and `METHODS` adds the four merge names; `baselines.py`'s default is
    the anchors, and `tests/test_predict.py` checks `rank`'s keys against `ANCHORS`.
37. **S0 against T4b** is read on the groups where the re-tiering does not act (tier 2 and the would-be-A molecules), and
    against S1 without the fill (the feature table's reading of S1, an addition), so that the fill does not hide the
    prior's cost.
38. **The correction note in `docs/merges/merge_design.md`** gives the per-row counts instead of a single "about 8 %": the
    over-count is 8 to 12.5 % on tier 1's class-1 conditions but 31 % on tier 1's class 2 and under 3 % on tier 2.
39. **The leaderboard expectation of S0 − S1** takes T4b's would-be-B reading of S0's order (0.148, mean over spectra)
    as the per-molecule gain where the answer is tier B, since the plain benchmark has no such molecule.

The packaging (`docs/merges/merge_build.md`, section 3; `deploy/README.md`):

40. **The dataset adds `pool_A.parquet`** (29 MB), the ranker's tier-A cache, which the brief's file table does not list:
    without it the kernel would rebuild that cache from the 2.2 GB pool through every row group (`ranker.negatives.load_pool`);
    with it the tier-A rows are the ones the benchmark used, those the precomputed embeddings belong to.
41. **`code.zip` leaves out** `ranker/modal_app.py` (it imports Modal), `ranker/compare_runs.py`, `ranker/polarity_control.py`
    and `ranker/check_backbone.py` (benchmark and DreaMS tools), and the pool's build modules; `pool/__init__.py` and
    `pool/windows.py` ship, as the brief says. The ranker's remaining modules import only torch, numpy and pyarrow (and
    `clean/`) at module level, which the dry run's fresh venv confirmed.
42. **The kernel copies the data to `/tmp/mass-spec-data`**, not to `/kaggle/working/data` as kernel version 3 did, so
    that 6.3 GB of copies are not saved with the kernel's output; when `/tmp` lacks the space it falls back to the
    working directory and deletes the copies after the run.
43. **The dry run's venv pins torch 2.11.0**, the version of Kaggle's image in v1's log, rather than the project's
    2.14.1, so that the dry run loads the checkpoint and runs the ranker with the version the kernel will use.
44. **`merge_nolib` does not load the library** in `predict.run` (it never reads it); its dry run asserts a valid row for
    every molecule and records its placeholder MRR (`results/kaggle/dry_run.json`).
45. **The manifest's dirty flag ignores untracked files** (the working tree has an untracked `.claude/`), and
    `dry-run --methods` with `results/kaggle/dry_run.json` is an addition: the kernel's own notebook stays the built
    method's.
46. **The submissions** were made in the authorised order (S0, S1, S3, S2), each once and none errored; to save time the
    next kernel was pushed while the previous submission was scored, so `submit` was given each kernel version
    explicitly (`--version 5`, `6`, `7`). `deploy.kaggle submissions` now also saves the list to
    `results/kaggle/submissions.csv`, the committed source of the four scores.

The documentation prior (`docs/merges/merge_prior.md`; "The documentation prior", below):

47. **λ is chosen on the reading of the method as built**, tier A at 10 ppm and tier B at 5 ppm on the tier-A-plus-B
    tables, not on the first round's tier-A tables alone: S4 proposes from both tiers, and the tier-B windows change
    the choice (tier A's tables choose 0.10, the tier-A-plus-B readings 0.15 or 0.20). Tier A's reading is reported
    beside it, as the brief's "feature tables" reading; the brief's expected range was 0.10 to 0.15.
48. **The fill fix is adopted** as a variant setting, `window_ppm_A` 10 for `merge_prior` (tier A's window read at the
    fill's 10 ppm inside the order, tier B's at 5 ppm), because the sweep's rule kept it (+0.0114 on tier 1's
    20/40/40 mix and +0.0075 on tier 2's at λ 0.15) and it is a parameter of the ranker's side, not a new stage. The
    10 ppm fill stays for the windows that hold fewer than 50 candidates. S0 to S3 are unchanged.
49. **z uses the sample standard deviation** (ddof 1, as the session's measurement did; pandas' default), and a
    standard deviation of at most 1e-9 counts as flat. It is computed over every candidate of the window with an
    embedding, after the tier-B factor, including keys the benchmark's class 3 forbids (the ranker's side does not
    depend on the condition; the forbidden keys are dropped from the list afterwards, as before).
50. **pop's counts**: a null or negative count counts 0, a key without a row counts 0; the counts are read from the
    pool's tiers A and B (`predict.merge.PoolCounts`, which holds only the 2,430,711 keys with a count above 0).
51. **The selection compares the unrounded tier-2 mixes**, the smaller λ on an exact tie. 0.15 and 0.20 differ by
    0.0001 on the method's reading at 20/40/40 and by less than 0.00001 at the even mix, which is why the two mixes
    name different points; the curve is flat there.
52. **Window rows never scored**: the tier-B evaluation scored only the rows that could reach a list of its
    experiments; `benchmark/merge_prior.py` scores the rows the prior brings into the first 25 with the scorer's key
    (`benchmark.scorer.keys_and_compositions`), 41,913 and 52,935 rows on tiers 1 and 2, 7 and 9 of them accepted.
53. **The brief's table recomputed** breaks ties by key (and the prior alone's by the score), where the session's
    script kept the table's row order; the ranker alone and z + 0.15 · prior reproduce its numbers to the third
    decimal, the prior alone does not (0.428 against 0.393).
54. **The window's cut follows the order score.** `MergeRanker.tier_b` returns every tier-B candidate with its score,
    and `windows()` computes z over the whole window before keeping the best 100 (`KEEP`) by z + λ · pop, so that a
    documented candidate deep in the ranker's order can still be listed. S0 to S3 keep their lists (the best 100 of the
    union is the best 100 of tier A and tier B's best 100): a rerun of `merge` on both tiers wrote byte-identical
    submissions (`results/merge/prior_runs.json`, `S0_regression`; its outputs were then removed and
    `build_runs.json` left as it was).
55. **A ranker side per variant** (`predict.merge.side_spec`: the tiers, the prior's weight, the tier-A window):
    `MergeRanker.for_variant` builds the side a variant needs, `MergeRanker.keys` refuses a variant whose side differs,
    and `benchmark/baselines.py` refuses methods of different sides in one invocation, so `merge_prior` runs alone.
56. **merge_prior's fill**: the 10 ppm window of both tiers, for the windows of fewer than 50 candidates (24 tier-1 and
    32 tier-2 molecules), ordered by its own z + λ · pop.
57. **The counts' source**: the benchmark and `predict.run` read them from the pool file's own columns when no
    `--pool-counts` is given (2.4 s); the kernel reads `pool_counts.parquet` from the code dataset. merge_prior stops
    when neither has them rather than proposing with pop 0.
58. **merge_prior's runs are recorded in `results/merge/prior_runs.json`**, so that `build_runs.json` keeps the four
    submissions' runs as they were.
59. **The packaging path is the brief's cheaper one**: a second small private dataset, `mass-spec-code` (version 1:
    `code.zip`, `merge_params.json`, `pool_counts.parquet` of 24 MB, `code_manifest.json`), uploaded in 41 s
    (`results/kaggle/code_dataset.json`) and attached to the kernel next to `mass-spec-pipeline`, which stays at
    version 3: its `pool.parquet` keeps its four columns and its `code.zip` is no longer read when the code dataset is
    attached. The pool's counts travel as their own file rather than as two more columns of the 2.2 GB pool and the
    tier-A cache, which the brief named first; `pool/windows.py` and the ranker's cache are unchanged.
60. **`merge_params.json` is in the code dataset twice**, at the top (passed as `--merge-params`) and inside `code.zip`
    as `predict/merge_params.json` (the module's default): one file, its sha256 in `code_manifest.json`.
61. **The deploy commands run as `.venv/bin/python -I deploy/kaggle.py <command>`**: under `-I` the module form
    `python -m deploy.kaggle` cannot find the package; the script puts the repository on the path itself. The dry run
    of `merge_prior` on the placeholder scored 1.0 in 77.5 s (`results/kaggle/dry_run.json`).
62. **The one submission**: kernel version 8 (`merge_prior`, both datasets attached) ran in 1,592 s on Kaggle's 4 CPUs
    and was submitted once (submission 57791784, public score 0.253; `results/kaggle/v8/`, `results/kaggle/submissions.csv`,
    the reading in `results/kaggle/README.md`). Kaggle mounted the new dataset at `/kaggle/input/mass-spec-code`, not
    under `datasets/<user>/`; the notebook's recursive search for `code_manifest.json` found it.

The tree re-ranker and the fragmentation feature (`docs/merges/merge_reranker.md`; "The tree re-ranker and the fragmentation feature", below):

63. **The fragmentation rules.** "Every single acyclic non-aromatic bond" is read as every acyclic bond of single order (RDKit
    bond type SINGLE, not aromatic); ring bonds are cut only in pairs of single non-aromatic bonds of one ring of RDKit's
    smallest set of smallest rings, and no other combination (a ring pair with an acyclic bond, a pair across rings) is
    enumerated. The uncut structure is a fragment too ("up to two" cuts includes none: it explains a precursor peak the
    cleaning kept). Every spectrum is matched as protonated or deprotonated by its adduct's polarity, sodium and
    ammonium adducts included, as the brief says. The masses are kept as float32, so that the cache and a fresh
    computation agree exactly. The rules are in `predict/fragments.py`'s docstring.
64. **The fragment cache is keyed by the pool's molecule key**, not by the scorer's metric key: the pool holds one SMILES
    per key, and the candidates are pool keys (two pool keys can share a metric key, as the tautomers of the class-3 note
    show, and their SMILES, hence their fragments, differ).
65. **The table is made by the method's own code** (`benchmark/rerank_features.py`, a sibling of the earlier builders):
    merge_prior's ranker side, the condition's library hits, S4's order read to 100 and `predict.rerank.features`, the
    function the method calls. The earlier tables could not serve: they hold the rows that can reach a first 25, not the
    first 100 of S4's order, and not the per-spectrum minimum. The tables' S4 reproduces the end-to-end merge_prior@poolAB
    on every molecule of the ten tier and condition pairs (`rerank_features.json`, `s4_check`).
66. **The re-ranker's side keeps 150 window candidates and computes a fill window below 150** (`predict.rerank.KEEP_RERANK`,
    `FILL_BELOW_RERANK`; S4 keeps 100 and fills below 50), so that S4's order exists to 100 after the promoted hits and
    the forbidden keys: with 100 and 50, a window of 50 to 99 candidates left the list short of 100 with no fill window
    (a trial raised). S4's first 25 are unchanged by it (the check above).
67. **Formula-group size by mass**: the window's candidates with the candidate's exact mass to 1e-5 Da, computed over
    the whole window without RDKit. Within a window narrower than a hydrogen, one heavy-atom composition is one formula
    and one mass; on the tables' class-2 rows 99.3 % of the compositions within a molecule's first 100 have one group
    size (`reranker.json`, `formula_group_check`, which also classes the rest: mostly one mass read against two windows
    and charged structures whose PubChem masses carry the electron; see choice 81).
68. **The features**, beyond the brief's list: `order_score` (S4's z + 0.15 pop: a sum trees find hard to rebuild), and
    the definitions the brief left open: the window's margin is the best combined score minus the second (the first
    round's margin); the mass error is absolute; the matching share is over the molecule's spectra (the first round's
    R6 `match_share`); `lib_rank` is NaN for a candidate that is not a hit; `n_taxa` enters as log1p. A library hit
    outside the kept windows (a promoted hit deep in the ranker's order) is scored from its own tier-A embedding, its z by
    the main window's mean and sd; a candidate only the fill window holds takes the fill window's z, the window S4
    ordered it in.
69. **`n_taxa` travels with the counts**: `PoolCounts` reads it when the file has the column and keeps a key when any of
    its three counts is above 0 (2,549,554 keys of tiers A and B instead of 2,430,711; pop is unchanged, so S4 is
    unchanged); the code dataset's `pool_counts.parquet` gains the column.
70. **The model is XGBoost**, by the user's change during the build (relayed by the coordinator on 30 October; `uv add
    xgboost` was refused by this session's permission system and then run by the user: xgboost 3.4.1, CPU, OpenMP, in
    `pyproject.toml` and `uv.lock`; `docs/merges/merge_reranker.md`'s "Model" paragraph says so). The scikit-learn grid was
    interrupted after four of its eight points and is not reported; its best point (2:1, max_depth 4, min_samples_leaf
    200) is refit and read as a reference line. `rank:ndcg` weights are per query (XGBoost's convention), each query
    the weight of its rows; its early stopping reads ndcg@25. `min_child_weight` is in hessian units, so the grid's 10
    and 50 are not the brief's 50 rows; both points are read. The export test (`tests/test_rerank.py`) runs XGBoost on one
    thread: in one process with torch (the ranker's tests) two OpenMP runtimes crashed it on this laptop; the model
    script never imports torch, and the method reads its trees with numpy.
71. **Early stopping** reads the whole 400-round validation curve and takes its best round (the weighted log-loss for
    binary:logistic, ndcg@25 for rank:ndcg) rather than stopping after a patience, then refits on all training rows
    with that many rounds; most folds' best rounds sit near the cap.
72. **The selection** runs over the objectives, the grid, the weightings and the two variants together by the tier-2
    out-of-fold 20/40/40 mix; the table-based readings count class 3 as 0, the end-to-end readings as measured.
73. **The re-tiered would-be-B group**: 334 of the 346 molecules have an accepted answer in their windows to move out of
    tier A; the other 12 keep their plain rows (nothing to re-tier), so the group is read on all 346.
74. **Permutation importances** are read on tier 1's class1 and class2 rows (the 20/40/40 mix's), one column shuffled
    across those rows, three seeds; the log-loss column reads the rank:ndcg margin as log-odds, so only its sign is of use.
75. **The ablation "without pop"** drops pop, its two terms and `order_score`; S4's rank, which pop also shapes, stays.
    An extra ablation drops the tier flags.
76. **The commit line** is the repository's (`README.md`, "Rules": `Co-Authored-By: Claude Fable 5.1`), as the brief asks.
77. **The skew check** compares the end-to-end S5 with the tables' reading of the exported model on both tiers (equal on
    every molecule); on tier 2 that model is in sample, so tier 2's end-to-end S5 is not the grouped-CV reading the
    expectation rule uses. The expectation rule's items 1 to 4 are read on the tables (`reranker.json`, `expectation`);
    item 1 end to end, with class 3 as measured, reads +0.019 [+0.015, +0.022].
78. **The leaderboard expectation of S5 − S4** takes the re-tiered would-be-B reading (+0.025) as the per-molecule gain
    where the answer is tier B, as the earlier expectations took T4b's reading for S0 − S1.
79. **The packaging**: `code.zip` ships `predict/rerank_model.json` and XGBoost's own `predict/rerank_model.xgb.json` (the
    fallback the brief names, unused by the method); `pool_counts.parquet` gains `n_taxa` (26 MB); the code dataset was
    built locally and not uploaded, and the kernel was not pushed, as the brief says. The Kaggle image's XGBoost version
    is not known from here: the dry run's fresh venv holds the packages the method needs (torch at the image's 2.11.0,
    the wheel's RDKit) and not XGBoost, which it reports missing; the notebook now logs the image's xgboost and sklearn
    versions for the next run. No wheel is shipped,
    since the numpy predictor needs none.
80. **The dry run's placeholder rule for merge_rerank is the brief's "at or above 0.99"** (S0 to S4 keep "above 0.99"),
    and a failed check is recorded in `results/kaggle/dry_run.json` before the dry run stops.
81. **The review: the formula-group feature's membership artifact, measured and left.** The 1e-5 Da grouping splits a
    heavy-atom composition when its candidates' pool masses differ: by electron masses for charged structures
    (PubChem's masses carry the electron, the library and COCONUT rows' RDKit masses do not), by PubChem's five-decimal
    rounding and isotope table, by a window boundary, or by a hydrogen count. Since every answer is a library row, the
    answers' compositions split about three times as often as the others' (`reranker.json`, `formula_group_check`).
    It was left as it is: `formula_group`'s permutation importance is −0.0001, and no mass tolerance merges the
    electron-mass case without merging distinct formulas. The same electron-mass offset (about 1.8 ppm at 300 Da for
    PubChem's charged rows) also moves those rows' windows and `mass_error_ppm` in S0 to S5 alike: a pool issue for a
    later build, not a re-ranker one.
82. **The review: the kernel logs xgboost and scikit-learn from their package metadata** (`importlib.metadata.version`)
    and no longer imports them. The build's notebook imported xgboost next to torch in the kernel's parent process, a
    path the dry run's venv (which has no xgboost) never ran, while two OpenMP runtimes in one process had crashed a
    test run on this laptop. The predicting process (`python -m predict.run`) never imports either package.
83. **The review: the build's results reproduced with the committed code.** Rebuilt with the committed code,
    `benchmark/rerank_features.py`'s three tables equal the build's in every column and row (the build had made them
    before `predict/merge.py`'s last edit); `rerank_features.json` keeps the build's record, since the repeat read every
    fragment from the cache. `benchmark/baselines.py --methods merge_rerank` repeated on both tiers gives byte-identical
    per-molecule files (the build's run predates the one-pass scoring); `rerank_runs.json` and `reranker.json`'s
    `end_to_end.runs` now hold the repeat's seconds, and every reading is unchanged. 8,000 random keys of the fragment
    cache equal a fresh computation. The model script's main run, repeated with its outputs redirected, gives the same
    trees (our JSON and XGBoost's own, byte for byte) and the same value for every reading of this file. With the Kaggle
    image's versions (Python 3.13, numpy 2.1.3, pandas 2.3.3, pyarrow
    23.0.1, scipy 1.16.3, RDKit 2026.03.3, in a scratch venv) the fragment tests pass and the trees' margins equal this
    laptop's on every seventh tier-1 row. These comparisons ran from the session's scratch; their results are in
    `reranker.json`, `review`.

## What this proposes for step 3

By the page's rule, step 3 is **R1, the cosine cutoff**: library hits at or above a cutoff first in cosine order, then
the ranker's window in its order, then the other hits, cut at 25. The two calibration settings agree on that rule and
not on its cutoff, so the cutoff is not proposed here; it is the user's, through the mix (sweep E shows how it moves
with the class-2 weight). The sweeps qualify the rule in three places, each supported by tier 2 as well as tier 1:

1. **Score the library hit by its mean cosine over the query spectra that have a row of it**, not by the best one
   (sweep B): R1 moves by +0.0126 [+0.0098, +0.0153] at 20/40/40 and +0.0143 [+0.0105, +0.0182] at even, and the
   cutoffs tier 2 chooses fall to 0.7 and 0.6.
2. **Read the ranker's window at 10 ppm** (sweep A, and S2's 177 more tier-1 answers in the window): with the mean
   score, R1 moves by +0.0207 [+0.0161, +0.0254] and +0.0233 [+0.0175, +0.0289] against the base (sweep H), at the same
   cutoffs, 0.7 and 0.6.
3. **Combine the ranker's spectra with S1's adduct weights** ([M+H]+ and [M-H]- at 1.0, the others 0.2 to 0.4): +0.031
   [+0.015, +0.048] for the ranker alone on tier 1's multi-adduct molecules; with the mean score, R1 moves by +0.0160 and
   +0.0181 (H, at 5 ppm). The three together were not measured: the per-spectrum cosines exist at 5 ppm only.

Not proposed: the demotion (its class-2 gain costs `class1_k1` −0.055), formula hedging (a cost at every k), the
probability sorts R5 and R6 and the margin rows (no tier-1 gain over R1 beyond the spread, and an order of the rules
that flips when the fit is reversed), and rank fusion (R4 loses class 2).

The cutoff carries the decision the benchmark cannot make. With the best-cosine score, tier 2 (a wrong hit at or above 0.7
for 1,426 of its 3,172 class-2 molecules) chooses 0.95 or 0.90, and a fit on tier 1 (363 of 2,634) would choose 0.8 or 0.75
(the reversed read); the hidden test's analogue density decides which is right, and the leaderboard read after the
first submission is the only measurement of it. With the mean score tier 2 chooses 0.7 or 0.6; no reversed read
was run for it. The next step is the merge method with these settings, scored end to end through
`benchmark/baselines.py` on every condition of both tiers, against R0 and R1 as they stand here.

## The method end to end (29 October 2026, `docs/merges/merge_build.md`)

The decided method (`predict/merge.py`, parameters `predict/merge_params.json`) run through `benchmark/baselines.py`'s
ranker hook on both tiers and the six conditions: the same code `predict.run` runs in the Kaggle notebook, with the
library restricted to the condition's visible rows and the class-3 keys forbidden. Every number below comes from
`results/merge/build.json` (written by `benchmark/merge_build_report.py` from the committed
`results/benchmark/<label>_t{tier}_{condition}.scores.json` files and their per-molecule tables) or
`results/merge/build_runs.json` (the runs' counts and seconds); the tables are printed by
`benchmark/merge_build_report.py --tables`.

```
.venv/bin/python -I benchmark/baselines.py --methods merge merge_nolib --pool build/pool/pool.parquet --pool-tiers AB --label-suffix @poolAB
.venv/bin/python -I benchmark/baselines.py --methods merge_tierA merge_random --pool build/pool/pool.parquet --pool-tiers A --label-suffix @poolA
.venv/bin/python -I benchmark/merge_build_report.py [--tables]
```

The four methods are the four authorised submissions: S0 `merge` (library hits with a mean cosine of at least 0.7
first, then the 5 ppm window of tiers A and B by the S1-weighted mean of the ranker's cosines with tier B times 0.6,
then the other hits, a 10 ppm fill), S1 `merge_tierA` (the same on tier A), S3 `merge_nolib` (S0 without the
library) and S2 `merge_random` (S1 with the window in a seeded random order). S0 and S3 ran on the tier-A-plus-B pool
(`@poolAB`), S1 and S2 on tier A (`@poolA`). The benchmark keeps the 346 tier-1 molecules that would be tier B on the
hidden test as tier-A rows (their answers are library molecules), so these readings are at a tier-B share of 0; the
tier-B evaluation's T4b is the reading with them re-tiered (below).

### Results

**Tier 1** (MRR@25 with the 95 % bootstrap interval):

| method | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | class3 |
|---|---|---|---|---|---|---|
| S0 `merge` (A+B) | 0.632 [0.616, 0.649] | 0.568 [0.552, 0.585] | 0.592 [0.576, 0.609] | 0.614 [0.598, 0.630] | 0.512 [0.496, 0.528] | 0.006 [0.004, 0.009] |
| S1 `merge_tierA` | 0.646 [0.630, 0.662] | 0.581 [0.565, 0.598] | 0.606 [0.590, 0.622] | 0.627 [0.612, 0.644] | 0.524 [0.508, 0.539] | 0.005 [0.003, 0.007] |
| S3 `merge_nolib` (A+B) | 0.529 [0.512, 0.545] | 0.529 [0.512, 0.545] | 0.529 [0.512, 0.545] | 0.529 [0.512, 0.545] | 0.529 [0.512, 0.545] | 0.006 [0.004, 0.009] |
| S2 `merge_random` | 0.481 [0.464, 0.498] | 0.325 [0.309, 0.340] | 0.398 [0.381, 0.414] | 0.450 [0.434, 0.468] | 0.145 [0.136, 0.156] | 0.002 [0.001, 0.003] |

Tier 1, the mixes (class 1 read as `class1`, interval a bootstrap over molecules):

| method | even | 50/30/20 | 20/40/40 | 60/40/0 |
|---|---|---|---|---|
| S0 `merge` (A+B) | 0.384 [0.373, 0.394] | 0.471 [0.458, 0.483] | 0.334 [0.324, 0.343] | 0.584 [0.568, 0.600] |
| S1 `merge_tierA` | 0.391 [0.381, 0.402] | 0.481 [0.469, 0.493] | 0.341 [0.331, 0.350] | 0.597 [0.582, 0.612] |
| S3 `merge_nolib` (A+B) | 0.355 [0.344, 0.365] | 0.424 [0.411, 0.437] | 0.320 [0.310, 0.330] | 0.529 [0.512, 0.545] |
| S2 `merge_random` | 0.209 [0.202, 0.217] | 0.284 [0.274, 0.294] | 0.155 [0.149, 0.161] | 0.347 [0.334, 0.359] |

**Tier 2** (MRR@25 with the 95 % bootstrap interval):

| method | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | class3 |
|---|---|---|---|---|---|---|
| S0 `merge` (A+B) | 0.858 [0.848, 0.869] | 0.656 [0.642, 0.670] | 0.716 [0.702, 0.730] | 0.779 [0.766, 0.792] | 0.510 [0.496, 0.524] | 0.007 [0.005, 0.010] |
| S1 `merge_tierA` | 0.862 [0.852, 0.873] | 0.663 [0.649, 0.677] | 0.724 [0.711, 0.738] | 0.786 [0.774, 0.799] | 0.514 [0.501, 0.528] | 0.007 [0.004, 0.009] |
| S3 `merge_nolib` (A+B) | 0.543 [0.530, 0.559] | 0.543 [0.530, 0.559] | 0.543 [0.530, 0.559] | 0.543 [0.530, 0.559] | 0.543 [0.530, 0.559] | 0.008 [0.005, 0.010] |
| S2 `merge_random` | 0.808 [0.795, 0.820] | 0.424 [0.408, 0.439] | 0.567 [0.551, 0.583] | 0.701 [0.687, 0.715] | 0.120 [0.112, 0.128] | 0.002 [0.001, 0.004] |

Tier 2, the mixes (class 1 read as `class1`, interval a bootstrap over molecules):

| method | even | 50/30/20 | 20/40/40 | 60/40/0 |
|---|---|---|---|---|
| S0 `merge` (A+B) | 0.458 [0.452, 0.465] | 0.584 [0.576, 0.592] | 0.378 [0.372, 0.386] | 0.719 [0.709, 0.729] |
| S1 `merge_tierA` | 0.461 [0.455, 0.468] | 0.587 [0.579, 0.595] | 0.381 [0.374, 0.388] | 0.723 [0.714, 0.734] |
| S3 `merge_nolib` (A+B) | 0.365 [0.356, 0.375] | 0.436 [0.426, 0.449] | 0.329 [0.321, 0.338] | 0.543 [0.530, 0.559] |
| S2 `merge_random` | 0.310 [0.305, 0.315] | 0.440 [0.433, 0.447] | 0.210 [0.207, 0.215] | 0.532 [0.524, 0.541] |

Tier 1, the np slice (245 molecules):

| method | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | class3 | 20/40/40 | even |
|---|---|---|---|---|---|---|---|---|
| S0 `merge` (A+B) | 0.809 | 0.551 | 0.606 | 0.678 | 0.481 | 0.007 | 0.357 [0.333, 0.382] | 0.432 [0.407, 0.459] |
| S1 `merge_tierA` | 0.814 | 0.554 | 0.609 | 0.683 | 0.483 | 0.002 | 0.357 [0.335, 0.382] | 0.433 [0.409, 0.459] |
| S3 `merge_nolib` (A+B) | 0.528 | 0.528 | 0.528 | 0.528 | 0.528 | 0.007 | 0.320 [0.291, 0.351] | 0.355 [0.323, 0.390] |
| S2 `merge_random` | 0.715 | 0.244 | 0.345 | 0.512 | 0.089 | 0.000 | 0.178 [0.164, 0.194] | 0.268 [0.248, 0.288] |

Tier 1, the biology-linked subset (1193 molecules):

| method | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | class3 | 20/40/40 | even |
|---|---|---|---|---|---|---|---|---|
| S0 `merge` (A+B) | 0.795 | 0.667 | 0.713 | 0.755 | 0.572 | 0.011 | 0.392 [0.379, 0.405] | 0.459 [0.447, 0.473] |
| S1 `merge_tierA` | 0.803 | 0.674 | 0.721 | 0.763 | 0.575 | 0.008 | 0.394 [0.381, 0.406] | 0.462 [0.449, 0.475] |
| S3 `merge_nolib` (A+B) | 0.597 | 0.597 | 0.597 | 0.597 | 0.597 | 0.011 | 0.363 [0.348, 0.377] | 0.402 [0.386, 0.417] |
| S2 `merge_random` | 0.704 | 0.413 | 0.538 | 0.639 | 0.126 | 0.004 | 0.193 [0.185, 0.201] | 0.278 [0.268, 0.288] |

The paired differences (first minus second, 95 % interval, 1,000 resamples):

| difference | tier | class1 | class1_k1 | class2 | class3 | even | 50/30/20 | 20/40/40 | 60/40/0 |
|---|---|---|---|---|---|---|---|---|---|
| S0 - S1 | 1 | -0.013 [-0.016, -0.011] | -0.013 [-0.016, -0.011] | -0.012 [-0.014, -0.009] | +0.001 [+0.001, +0.002] | -0.008 [-0.010, -0.006] | -0.010 [-0.012, -0.008] | -0.007 [-0.008, -0.005] | -0.013 [-0.015, -0.010] |
| S0 - S1 | 2 | -0.004 [-0.006, -0.003] | -0.007 [-0.009, -0.005] | -0.004 [-0.006, -0.003] | +0.001 [+0.000, +0.001] | -0.003 [-0.004, -0.002] | -0.003 [-0.004, -0.002] | -0.002 [-0.003, -0.002] | -0.004 [-0.006, -0.003] |
| S1 - S2 | 1 | +0.165 [+0.152, +0.177] | +0.256 [+0.241, +0.271] | +0.378 [+0.362, +0.394] | +0.003 [+0.001, +0.005] | +0.182 [+0.173, +0.191] | +0.196 [+0.187, +0.207] | +0.185 [+0.178, +0.194] | +0.250 [+0.238, +0.263] |
| S1 - S2 | 2 | +0.055 [+0.048, +0.062] | +0.239 [+0.227, +0.253] | +0.394 [+0.382, +0.408] | +0.004 [+0.002, +0.006] | +0.151 [+0.145, +0.157] | +0.146 [+0.140, +0.153] | +0.170 [+0.164, +0.177] | +0.191 [+0.183, +0.199] |
| S0 - S3 | 1 | +0.104 [+0.094, +0.114] | +0.039 [+0.031, +0.047] | -0.017 [-0.021, -0.014] | -0.000 [-0.001, +0.000] | +0.029 [+0.025, +0.033] | +0.047 [+0.041, +0.052] | +0.014 [+0.011, +0.017] | +0.056 [+0.049, +0.062] |
| S0 - S3 | 2 | +0.315 [+0.300, +0.329] | +0.112 [+0.101, +0.124] | -0.034 [-0.038, -0.030] | -0.001 [-0.001, -0.000] | +0.094 [+0.088, +0.099] | +0.147 [+0.139, +0.155] | +0.049 [+0.045, +0.053] | +0.175 [+0.166, +0.184] |

Tier 1's np slice and linked subset, paired:

| difference | np class1 | np class2 | np 20/40/40 | linked class1 | linked class2 | linked 20/40/40 |
|---|---|---|---|---|---|---|
| S0 - S1 | -0.005 [-0.015, +0.000] | -0.002 [-0.006, +0.000] | -0.000 [-0.004, +0.003] | -0.007 [-0.012, -0.004] | -0.004 [-0.005, -0.002] | -0.002 [-0.003, -0.001] |
| S1 - S2 | +0.100 [+0.067, +0.130] | +0.394 [+0.353, +0.445] | +0.178 [+0.159, +0.201] | +0.099 [+0.084, +0.115] | +0.450 [+0.426, +0.471] | +0.201 [+0.190, +0.212] |
| S0 - S3 | +0.281 [+0.229, +0.331] | -0.047 [-0.067, -0.030] | +0.037 [+0.023, +0.051] | +0.198 [+0.179, +0.218] | -0.026 [-0.032, -0.020] | +0.029 [+0.024, +0.034] |

What the tables say:

- **S0 and S1 are the same method at a tier-B share of 0.** S0 − S1 is −0.007 [−0.008, −0.005] on tier 1's 20/40/40
  mix and −0.002 [−0.003, −0.002] on tier 2's: the prior's cost, as T4b measured it (below), plus, on tier 1, the
  10 ppm fill that S1 uses and S0 does not need (a 5 ppm window of tiers A and B is never short), worth about +0.006
  to S1 on every tier-1 condition (the checks). What S0 buys is invisible here by construction: a class-2 answer that
  is a tier-B structure, which T4b scores at 0.148 for S0's order and 0 for S1's.
- **The library pays on class 1 and costs on class 2** (S0 − S3): +0.104 [+0.094, +0.114] on tier 1's class 1, +0.039
  on `class1_k1`, −0.017 [−0.021, −0.014] on class 2 (the wrong hits of a hidden molecule promoted above the window);
  +0.014 [+0.011, +0.017] on tier 1's 20/40/40 mix and +0.049 on tier 2's. On the np slice the class-1 gain is +0.281
  and the class-2 cost −0.047.
- **The ranker's gain over a random order of the same window** (S1 − S2) is +0.378 [+0.362, +0.394] on tier 1's class 2
  and +0.394 on tier 2's; on class 1 it is smaller (+0.165 and +0.055) because the library's hits come first in both.
- **Class 3 is not exactly 0** on the PubChem-keyed pools (0.002 to 0.008): the hiding forbids the answer's pool key,
  and for 61 tier-1 molecules (S0; `class3_molecules_found`) the pool holds a tautomer of the answer under another
  InChIKey first block, which the scorer's tautomer-canonical key accepts. The base pool, keyed by the scorer's key, had none. The mixes above use
  the class-3 scores as measured. (Since 2 November 2026 class 3 hides these aliases too, and S5's class 3 reads 0.000 on
  both tiers: `results/benchmark/hygiene/README.md`, F1. The numbers on this page predate it.)

### The checks of section 2

The check of S1 against the feature table (the fill's part is from the molecules whose table holds no accepted candidate; tier 2 is an addition):

| tier, condition | end to end | table (sweeps H) | table recomputed | difference | the fill's part | the rest | molecules differing (by the fill / otherwise) | the rest within 0.005 |
|---|---|---|---|---|---|---|---|---|
| t1 class1 | 0.6458 | 0.6394 | 0.6394 | +0.0065 | +0.0061 | +0.0003 | 96 (94 / 2) | yes |
| t1 class1_k1 | 0.5809 | 0.5738 | 0.5738 | +0.0071 | +0.0067 | +0.0003 | 103 (100 / 3) | yes |
| t1 class1_k10 | 0.6273 | 0.6208 | 0.6208 | +0.0065 | +0.0062 | +0.0003 | 97 (95 / 2) | yes |
| t1 class1_k3 | 0.6056 | 0.5990 | 0.5990 | +0.0066 | +0.0063 | +0.0003 | 99 (96 / 3) | yes |
| t1 class2 | 0.5235 | 0.5164 | 0.5164 | +0.0072 | +0.0069 | +0.0003 | 105 (102 / 3) | yes |
| t2 class1 | 0.8625 | - | 0.8618 | +0.0006 | +0.0000 | +0.0006 | 15 (1 / 14) | yes |
| t2 class1_k1 | 0.6628 | - | 0.6622 | +0.0006 | +0.0003 | +0.0004 | 28 (11 / 17) | yes |
| t2 class1_k10 | 0.7864 | - | 0.7857 | +0.0007 | +0.0000 | +0.0007 | 16 (1 / 15) | yes |
| t2 class1_k3 | 0.7244 | - | 0.7239 | +0.0005 | +0.0000 | +0.0005 | 15 (1 / 14) | yes |
| t2 class2 | 0.5140 | - | 0.5106 | +0.0034 | +0.0028 | +0.0006 | 92 (63 / 29) | yes |

Tier 2's table reading at the 20/40/40 mix (class 3 as 0): 0.3766, sweeps H's tier2_mix 0.3766.

The check of S2 against `formula_random@poolA` (class 2):

| tier | merge_random | formula_random@poolA | paired difference |
|---|---|---|---|
| 1 | 0.145 [0.136, 0.156] | 0.143 [0.134, 0.152] | +0.003 [-0.004, +0.009] |
| 2 | 0.120 [0.112, 0.128] | 0.123 [0.115, 0.131] | -0.003 [-0.009, +0.003] |

S0 next to the tier-B evaluation's T4b (R1_mean, 20/40/40, cutoff 0.7):

| reading | t1 class1 | t1 class1 k1 | t1 class2 would be A | t1 class2 would be B | t1 class2 all | t2 class1 | t2 class2 |
|---|---|---|---|---|---|---|---|
| S0 end to end (plain: the would-be-B answers are tier-A rows; S1 weights) | 0.6325 | 0.5678 | 0.5692 | 0.6835 | 0.5118 | 0.8582 | 0.5096 |
| T4b g 0.6 (re-tiered: the would-be-B answers are tier-B rows; plain mean) | 0.6281 | 0.5642 | 0.5604 | 0.1476 | 0.4364 | 0.8560 | 0.4994 |
| S1 end to end (plain) | 0.6458 | 0.5809 | 0.5727 | 0.6903 | 0.5235 | 0.8625 | 0.5140 |
| S1 without the fill (the feature table, plain) | 0.6394 | 0.5738 | 0.5706 | 0.6877 | 0.5164 | 0.8618 | 0.5106 |
| T4b A (re-tiered: the would-be-B answers removed) | 0.6353 | 0.5705 | 0.5620 | 0.0000 | 0.4214 | 0.8603 | 0.5010 |

| paired | t1 class1 | t1 class2 would be A | t1 class2 would be B | t2 class1 | t2 class2 |
|---|---|---|---|---|---|
| S0 − S1, end to end | -0.013 [-0.016, -0.011] | -0.004 [-0.005, -0.002] | -0.007 [-0.012, -0.003] | -0.004 [-0.006, -0.003] | -0.004 [-0.006, -0.003] |
| S0 − S1 without the fill | -0.007 [-0.009, -0.005] | -0.001 [-0.003, -0.000] | -0.004 [-0.009, -0.001] | -0.004 [-0.006, -0.002] | -0.001 [-0.002, +0.000] |
| T4b g 0.6 − A | -0.0072 [-0.0095, -0.0050] | -0.0016 [-0.0024, -0.0009] | +0.1476 [+0.1219, +0.1732] | -0.0043 [-0.0061, -0.0027] | -0.0016 [-0.0025, -0.0009] |

- **S1 against the feature table.** The end-to-end S1 is above the table's reading of the same configuration by
  +0.0065 to +0.0072 on tier 1, more than the brief's 0.005; the cause is the 10 ppm fill (step 8), which the first
  round's tables do not have: on the molecules whose table holds no accepted candidate, the answer can only come from
  the fill, and they carry +0.0061 to +0.0069 of the difference. The rest is +0.0003 on every tier-1 condition (2 or 3
  molecules: exact ties of the ranker's score, here broken by key and in the table by window order), within 0.005, so
  the check passes once the fill is separated. Tier 2 (an addition): the table's 20/40/40 mix recomputed is sweeps H's
  0.3766 exactly, and the end-to-end S1 is within +0.0007 of it on every condition.
- **S2 against `formula_random@poolA`**: 0.145 against 0.143 on tier 1's class 2 (paired +0.003 [−0.004, +0.009]) and
  0.120 against 0.123 on tier 2's: the same random order of the same tier-A window, with the library's promoted
  (wrong) hits in front.
- **S0 against T4b.** The comparable readings are tier 2 and tier 1's would-be-A molecules, where the re-tiering does
  not act: S0 reads 0.5096 and 0.5692 against T4b's 0.4994 and 0.5604 (T4b used the plain mean over spectra, S0 the
  S1 weights, which add about 0.01 to the ranker alone). Paired against S1 without the fill (the feature table), S0
  costs −0.007 on tier 1's class 1, −0.001 on the would-be-A molecules' class 2, −0.004 on tier 2's class 1 and −0.001
  on its class 2, against T4b's −0.0072, −0.0016, −0.0043 and −0.0016 for g 0.6 against tier A: the prior's cost
  reproduces. On the 346 would-be-B molecules the two readings differ in kind: the plain run keeps their answers as
  tier-A rows (S0 0.6835, S1 0.6903), T4b moves them to tier B (S0's order 0.1476, tier A's 0).

### What the leaderboard readings should show (the benchmark's expectation)

With the hidden test's shares p1 (class 1), p2A (class 2 with the answer in tier A), p2B (class 2 with the answer in
tier B only) and class 3 at 0, the per-class paired differences above give, to first order (tier 1's value, tier 2's
in brackets):

| reading | expectation | what it measures |
|---|---|---|
| S0 − S1 | −0.013 (−0.004) × p1 − 0.004 (−0.004) × p2A + 0.148 × p2B | the tier-B share: 0.148 is T4b's would-be-B reading of S0's order (g 0.6); the negative terms are the prior's cost and, on tier 1, S1's fill |
| S1 − S2 | +0.165 (+0.055) × p1 + 0.378 (+0.394) × p2A | the ranker's gain over a random order where the answer is in tier A |
| S0 − S3 | +0.104 (+0.315) × p1 − 0.017 (−0.034) × (p2A + p2B) | the library's net value: its class-1 gain against the wrong hits it promotes on class 2 |

With p1 about 0.19 from the two earlier probes (`results/kaggle/README.md`), S0 − S3 is expected at about +0.02
(tier 1's class-1 gain) to +0.06 (tier 2's) minus 0.017 to 0.034 per unit of class 2; S0 − S1 stays below the 0.03
noise floor unless p2B exceeds about 0.23; S1 − S2 is +0.01 to +0.03 from class 1 alone plus about 0.38 × p2A.

### Seconds

From `results/merge/build_runs.json` (this laptop, 16 cores; the log timestamps of the four runs are continuous):

| run | ranker load and queries | windows (tier B: read / fingerprints / encoder) | per condition: library and lists | tier total |
|---|---|---|---|---|
| t1@poolA (merge_tierA, merge_random) | 2.1 | 1.4 | 8.2 to 10.0 | 74.3 |
| t2@poolA (merge_tierA, merge_random) | 2.4 | 2.1 | 21.4 to 26.6 | 162.9 |
| t1@poolAB (merge, merge_nolib) | 2.4 | 99.1 (10.3 / 13.8 / 70.2) | 8.0 to 10.4 | 173.0 |
| t2@poolAB (merge, merge_nolib) | 2.0 | 138.9 (11.7 / 18.9 / 100.9) | 20.9 to 26.9 | 299.5 |

The query embeddings were read from the first round's cache after a fresh embedding of 64 spectra agreed exactly; the
tier-B fingerprints came from the tier-B evaluation's caches (`build/ranker/fingerprints/pool_B_t{1,2}.parquet`, which
held every window row and were left unchanged); 7,037,690 (tier 1) and 10,225,207 (tier 2) tier-B window rows were embedded on the CPU.

### S4 `merge_prior` end to end (30 October 2026, `docs/merges/merge_prior.md`)

S0 with the documentation prior (`merge_prior`, the fifth method of `predict/merge.py`): the window holds tier A within
10 ppm and tier B within 5 ppm and is ordered by z(score) + 0.15 · pop, z over the whole window; the library's hits
keep S0's rule; the 10 ppm fill remains for windows of fewer than 50 candidates. λ, the window and the readings that
chose them are in "The documentation prior", below. Run through `benchmark/baselines.py`'s ranker hook on the
tier-A-plus-B pool, both tiers and the six conditions; every number below comes from `results/merge/prior.json`
(`end_to_end`, written by `benchmark/merge_prior.py --end-to-end` from the committed
`results/benchmark/merge_prior@poolAB_t{tier}_{condition}.scores.json` files and their per-molecule tables, next to
S0's) and `results/merge/prior_runs.json` (the runs' counts and seconds, and the regression check of S0).

```
.venv/bin/python -I benchmark/baselines.py --methods merge_prior --pool build/pool/pool.parquet --pool-tiers AB --label-suffix @poolAB
.venv/bin/python -I benchmark/merge_prior.py --end-to-end      # or --tables
```

**Tier 1** (MRR@25 with the 95 % bootstrap interval; the mixes with class 3 as measured):

| method | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | class3 | even | 50/30/20 | 20/40/40 | 60/40/0 |
|---|---|---|---|---|---|---|---|---|---|---|
| S4 `merge_prior` (A 10 ppm + B 5 ppm, λ 0.15) | 0.670 [0.655, 0.686] | 0.636 [0.621, 0.651] | 0.646 [0.631, 0.662] | 0.660 [0.645, 0.676] | 0.597 [0.582, 0.613] | 0.009 [0.006, 0.012] | 0.425 [0.415, 0.435] | 0.516 [0.504, 0.528] | 0.376 [0.368, 0.385] | 0.641 [0.626, 0.656] |
| S0 `merge` (A+B) | 0.632 [0.616, 0.649] | 0.568 [0.552, 0.585] | 0.592 [0.576, 0.609] | 0.614 [0.598, 0.630] | 0.512 [0.496, 0.528] | 0.006 [0.004, 0.009] | 0.384 [0.373, 0.394] | 0.471 [0.458, 0.483] | 0.334 [0.324, 0.343] | 0.584 [0.568, 0.600] |
| S4 − S0, paired | +0.037 [+0.029, +0.044] | +0.068 [+0.058, +0.077] | +0.054 [+0.045, +0.062] | +0.046 [+0.038, +0.054] | +0.085 [+0.075, +0.095] | +0.003 [+0.001, +0.005] | +0.042 [+0.036, +0.047] | +0.045 [+0.038, +0.051] | +0.043 [+0.037, +0.048] | +0.056 [+0.048, +0.064] |

**Tier 2** (MRR@25 with the 95 % bootstrap interval; the mixes with class 3 as measured):

| method | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | class3 | even | 50/30/20 | 20/40/40 | 60/40/0 |
|---|---|---|---|---|---|---|---|---|---|---|
| S4 `merge_prior` (A 10 ppm + B 5 ppm, λ 0.15) | 0.880 [0.871, 0.890] | 0.728 [0.715, 0.743] | 0.770 [0.757, 0.782] | 0.823 [0.812, 0.835] | 0.607 [0.593, 0.622] | 0.009 [0.006, 0.012] | 0.499 [0.492, 0.506] | 0.624 [0.617, 0.632] | 0.422 [0.416, 0.430] | 0.771 [0.762, 0.781] |
| S0 `merge` (A+B) | 0.858 [0.848, 0.869] | 0.656 [0.642, 0.670] | 0.716 [0.702, 0.730] | 0.779 [0.766, 0.792] | 0.510 [0.496, 0.524] | 0.007 [0.005, 0.010] | 0.458 [0.452, 0.465] | 0.584 [0.576, 0.592] | 0.378 [0.372, 0.386] | 0.719 [0.709, 0.729] |
| S4 − S0, paired | +0.022 [+0.018, +0.026] | +0.073 [+0.065, +0.081] | +0.054 [+0.046, +0.061] | +0.044 [+0.038, +0.051] | +0.097 [+0.087, +0.106] | +0.002 [+0.001, +0.004] | +0.040 [+0.036, +0.044] | +0.041 [+0.036, +0.045] | +0.044 [+0.040, +0.048] | +0.052 [+0.046, +0.058] |

Tier 1, the np slice and the biology-linked subset:

| subset | method | class1 | class1_k1 | class2 | class3 | 20/40/40 | even |
|---|---|---|---|---|---|---|---|
| np (245) | S4 | 0.885 | 0.763 | 0.738 | 0.009 | 0.476 [0.454, 0.499] | 0.544 |
| np (245) | S0 | 0.809 | 0.551 | 0.481 | 0.007 | 0.357 [0.333, 0.382] | 0.432 |
| np | S4 − S0 | +0.076 [+0.051, +0.105] | - | +0.257 [+0.213, +0.297] | - | +0.119 [+0.099, +0.139] | - |
| linked (1193) | S4 | 0.862 | 0.800 | 0.751 | 0.016 | 0.479 [0.468, 0.490] | 0.543 |
| linked (1193) | S0 | 0.795 | 0.667 | 0.572 | 0.011 | 0.392 [0.379, 0.405] | 0.459 |
| linked | S4 − S0 | +0.066 [+0.055, +0.077] | - | +0.179 [+0.162, +0.197] | - | +0.087 [+0.079, +0.096] | - |

The end-to-end S4 against the feature tables' reading of the method (results/merge/prior.json, `method`; the mix with class 3 as 0):

| tier | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | 20/40/40 |
|---|---|---|---|---|---|---|
| 1 | 0.6696 / 0.6696 (+0.0000) | 0.6356 / 0.6356 (+0.0000) | 0.6461 / 0.6461 (+0.0000) | 0.6601 / 0.6601 (+0.0000) | 0.5970 / 0.5970 (+0.0000) | 0.3727 / 0.3727 (+0.0000) |
| 2 | 0.8802 / 0.8802 (+0.0000) | 0.7285 / 0.7285 (+0.0000) | 0.7697 / 0.7697 (+0.0000) | 0.8230 / 0.8230 (+0.0000) | 0.6069 / 0.6069 (+0.0000) | 0.4188 / 0.4188 (+0.0000) |

- **S4 − S0 is +0.043 [+0.037, +0.048] on tier 1's 20/40/40 mix and +0.044 [+0.040, +0.048] on tier 2's** (class 3
  as measured); +0.042 and +0.040 at the even mix. Class 2 carries it (+0.085 and +0.097), and every class-1 condition
  gains as well (+0.037 to +0.068 on tier 1, +0.022 to +0.073 on tier 2): a class-1 molecule whose hits stay below
  the cutoff is ordered by the window, where the documented answer now rises. Class 3 rises from 0.006 to 0.009: the
  pool's tautomers of the answers are documented structures too.
- **The np slice gains most**: class 2 from 0.481 to 0.738 (+0.257 [+0.213, +0.297]), class 1 from 0.809 to 0.885,
  the 20/40/40 mix from 0.357 to 0.476 (+0.119); the biology-linked subset's class 2 from 0.572 to 0.751.
- **The end-to-end run reproduces the feature tables' reading of the method exactly** (every condition of both tiers
  to the fourth decimal, the last table), as the tables' λ = 0 reproduced S0.
- **S0 is unchanged by the new code**: `predict/merge.py` now returns every tier-B candidate from `tier_b` and keeps
  the best 100 of the whole window in `windows()` (so that the prior's order, not the score's, decides the cut); a
  rerun of `merge` on both tiers wrote byte-identical submissions in all twelve tier and condition pairs
  (`prior_runs.json`, `S0_regression`).

What the leaderboard reading should show (the benchmark's expectation of S4 − S0): with the test's shares p1, p2A and
p2B as in "What the leaderboard readings should show" above, S4 − S0 ≈ +0.037 (+0.022) × p1 + 0.085 (0.097) × p2A +
g × p2B, tier 1's paired values first and tier 2's in brackets; g, the prior's effect where the answer is a tier-B
structure, is not measured (the plain benchmark has no tier-B answer). With p1 about 0.19 and p2A about 0.26 to 0.30
(`results/kaggle/README.md`, the readings of 29 October), that is about +0.03 on either tier's per-class values
(+0.029 to +0.033), and about +0.08 to +0.09 with the np slice's (+0.076 on class 1, +0.257 on class 2), the slice
closest to the test: a public score of about 0.27 to 0.33 from S0's 0.243. The public pipeline's own prior step was
worth +0.098 (0.358 to 0.456, `docs/merges/merge_prior.md`).

Seconds (this laptop, from `prior_runs.json`): tier 1 153.8 s in all (92.5 s for the windows: tier B read 8.9 s,
fingerprints 10.3 s, the structure encoder 65.0 s, the prior's order 3.4 s), tier 2 276.6 s (130.2 s for the windows,
the order 4.9 s); 24 and 32 molecules needed the fill window. The S0 regression run took 158.5 s and 282.9 s.

### S5 `merge_rerank` end to end (30 October 2026, `docs/merges/merge_reranker.md`)

S4's order read to its first 100 keys and re-ordered by the XGBoost trees of `predict/rerank_model.json` (`rank:ndcg`,
variant A: the full re-rank), the fragment check run on the candidates, the list cut at 25; the model and its choice are
in "The tree re-ranker and the fragmentation feature", below. Run through `benchmark/baselines.py`'s ranker hook on the
tier-A-plus-B pool, both tiers and the six conditions; every number below comes from `results/merge/reranker.json`
(`end_to_end`, written by `benchmark/merge_rerank.py --end-to-end` from the committed
`results/benchmark/merge_rerank@poolAB_t{tier}_{condition}.scores.json` files and their per-molecule tables, next to S4's
and S0's) and `results/merge/rerank_runs.json` (the runs' counts and seconds). The model was trained on tier 2, so tier
2's end-to-end S5 is in sample; the out-of-fold reading the selection and the expectation rule use is in the section
below.

```
.venv/bin/python -I benchmark/baselines.py --methods merge_rerank --pool build/pool/pool.parquet --pool-tiers AB --label-suffix @poolAB
.venv/bin/python -I benchmark/merge_rerank.py --end-to-end      # or --tables
```

**End to end, tier 1** (`benchmark/baselines.py`; MRR@25 with the 95 % interval; the mixes with class 3 as measured):

| method | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | class3 | 20/40/40 | even | 50/30/20 | 60/40/0 |
|---|---|---|---|---|---|---|---|---|---|---|
| S5 `merge_rerank` | 0.659 [0.642, 0.675] | 0.644 [0.628, 0.661] | 0.638 [0.622, 0.654] | 0.647 [0.631, 0.663] | 0.648 [0.632, 0.665] | 0.010 [0.007, 0.014] | 0.395 [0.385, 0.405] | 0.439 [0.428, 0.450] | 0.526 [0.513, 0.538] | 0.654 [0.638, 0.670] |
| S4 `merge_prior` | 0.670 [0.655, 0.686] | 0.636 [0.621, 0.651] | 0.646 [0.631, 0.662] | 0.660 [0.645, 0.676] | 0.597 [0.582, 0.613] | 0.009 [0.006, 0.012] | 0.376 [0.368, 0.385] | 0.425 [0.415, 0.435] | 0.516 [0.504, 0.528] | 0.641 [0.626, 0.656] |
| S0 `merge` | 0.632 [0.616, 0.649] | 0.568 [0.552, 0.585] | 0.592 [0.576, 0.609] | 0.614 [0.598, 0.630] | 0.512 [0.496, 0.528] | 0.006 [0.004, 0.009] | 0.334 [0.324, 0.343] | 0.384 [0.373, 0.394] | 0.471 [0.458, 0.483] | 0.584 [0.568, 0.600] |
| S5 − S4, paired | -0.011 [-0.017, -0.005] | +0.009 [+0.002, +0.016] | -0.008 [-0.015, -0.001] | -0.013 [-0.019, -0.007] | +0.051 [+0.044, +0.058] | +0.001 [+0.001, +0.003] | +0.019 [+0.015, +0.022] | +0.014 [+0.010, +0.018] | +0.010 [+0.006, +0.015] | +0.014 [+0.008, +0.019] |
| S5 − S0, paired | +0.026 [+0.018, +0.035] | +0.076 [+0.065, +0.087] | +0.046 [+0.036, +0.056] | +0.033 [+0.023, +0.042] | +0.136 [+0.124, +0.148] | +0.004 [+0.002, +0.007] | +0.061 [+0.056, +0.067] | +0.056 [+0.049, +0.062] | +0.055 [+0.048, +0.062] | +0.070 [+0.061, +0.079] |

**End to end, tier 2** (`benchmark/baselines.py`; MRR@25 with the 95 % interval; the mixes with class 3 as measured; S5 on tier 2 is in sample: its model was trained there):

| method | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | class3 | 20/40/40 | even | 50/30/20 | 60/40/0 |
|---|---|---|---|---|---|---|---|---|---|---|
| S5 `merge_rerank` | 0.890 [0.881, 0.899] | 0.767 [0.755, 0.779] | 0.800 [0.789, 0.811] | 0.848 [0.838, 0.858] | 0.746 [0.733, 0.759] | 0.012 [0.008, 0.015] | 0.481 [0.475, 0.487] | 0.549 [0.543, 0.556] | 0.671 [0.664, 0.678] | 0.832 [0.823, 0.842] |
| S4 `merge_prior` | 0.880 [0.871, 0.890] | 0.728 [0.715, 0.743] | 0.770 [0.757, 0.782] | 0.823 [0.812, 0.835] | 0.607 [0.593, 0.622] | 0.009 [0.006, 0.012] | 0.422 [0.416, 0.430] | 0.499 [0.492, 0.506] | 0.624 [0.617, 0.632] | 0.771 [0.762, 0.781] |
| S0 `merge` | 0.858 [0.848, 0.869] | 0.656 [0.642, 0.670] | 0.716 [0.702, 0.730] | 0.779 [0.766, 0.792] | 0.510 [0.496, 0.524] | 0.007 [0.005, 0.010] | 0.378 [0.372, 0.386] | 0.458 [0.452, 0.465] | 0.584 [0.576, 0.592] | 0.719 [0.709, 0.729] |
| S5 − S4, paired | +0.010 [+0.004, +0.015] | +0.038 [+0.030, +0.046] | +0.030 [+0.023, +0.038] | +0.025 [+0.018, +0.032] | +0.139 [+0.131, +0.147] | +0.002 [+0.002, +0.003] | +0.059 [+0.054, +0.062] | +0.050 [+0.046, +0.054] | +0.047 [+0.042, +0.051] | +0.061 [+0.056, +0.067] |
| S5 − S0, paired | +0.032 [+0.024, +0.038] | +0.111 [+0.100, +0.121] | +0.084 [+0.074, +0.094] | +0.070 [+0.061, +0.079] | +0.236 [+0.224, +0.247] | +0.004 [+0.003, +0.006] | +0.103 [+0.097, +0.108] | +0.091 [+0.085, +0.096] | +0.088 [+0.081, +0.093] | +0.114 [+0.106, +0.120] |

End to end, tier 1's np slice and biology-linked subset:

| subset | method | class1 | class1_k1 | class2 | class3 | 20/40/40 |
|---|---|---|---|---|---|---|
| np (245) | S5 | 0.840 | 0.804 | 0.930 | 0.010 | 0.544 [0.529, 0.559] |
| np (245) | S4 | 0.885 | 0.763 | 0.738 | 0.009 | 0.476 [0.454, 0.499] |
| np (245) | S0 | 0.809 | 0.551 | 0.481 | 0.007 | 0.357 [0.333, 0.382] |
| np | S5 − S4 | -0.045 [-0.066, -0.025] | - | +0.192 [+0.155, +0.228] | - | +0.068 [+0.052, +0.083] |
| np | S5 − S0 | +0.031 [+0.002, +0.060] | - | +0.449 [+0.399, +0.494] | - | +0.187 [+0.163, +0.208] |
| linked (1193) | S5 | 0.839 | 0.822 | 0.856 | 0.019 | 0.517 [0.507, 0.527] |
| linked (1193) | S4 | 0.862 | 0.800 | 0.751 | 0.016 | 0.479 [0.468, 0.490] |
| linked (1193) | S0 | 0.795 | 0.667 | 0.572 | 0.011 | 0.392 [0.379, 0.405] |
| linked | S5 − S4 | -0.023 [-0.033, -0.013] | - | +0.105 [+0.093, +0.118] | - | +0.039 [+0.033, +0.045] |
| linked | S5 − S0 | +0.043 [+0.030, +0.058] | - | +0.284 [+0.265, +0.304] | - | +0.126 [+0.116, +0.136] |

The train/serve skew check (the end-to-end S5 against the tables' reading of the exported model; brief: within 0.005 per condition):

| tier | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | within 0.005 |
|---|---|---|---|---|---|---|
| 1 | 0.6589 / 0.6589 (+0.0000; 0) | 0.6444 / 0.6444 (+0.0000; 0) | 0.6385 / 0.6385 (+0.0000; 0) | 0.6469 / 0.6469 (+0.0000; 0) | 0.6479 / 0.6479 (+0.0000; 0) | yes |
| 2 | 0.8900 / 0.8900 (+0.0000; 0) | 0.7669 / 0.7669 (+0.0000; 0) | 0.8001 / 0.8001 (+0.0000; 0) | 0.8481 / 0.8481 (+0.0000; 0) | 0.7458 / 0.7458 (+0.0000; 0) | yes |

- **The end-to-end run reproduces the tables' reading of the exported model exactly** on every condition of both tiers
  (0 molecules differ): the train/serve skew check passes, since the table and the method assemble the features with the
  same function and the method reads the trees with the numpy predictor the export check verified.
- **Tier 1: S5 − S4 = +0.019 [+0.015, +0.022] at 20/40/40 with class 3 as measured**
  (class 2 +0.051, class 1 −0.011, class 3 +0.001); against S0 +0.061. The np slice: +0.068 at 20/40/40, class 2 +0.192,
  class 1 −0.045 [−0.066, −0.025]; the linked subset +0.039, class 1 −0.023.
- **Tier 2 (in sample)**: +0.059 at 20/40/40 and every condition above S4 (class 1 +0.010), where the out-of-fold reading
  has class 1 at −0.008 and the mix at +0.042: the in-sample margin is about +0.017 at the mix.

What the leaderboard reading should show (the benchmark's expectation of S5 − S4): with the test's shares p1, p2A and p2B
as in "What the leaderboard readings should show" above and class 3 at 0, S5 − S4 ≈ −0.011 (−0.008) × p1 + 0.051 (0.109)
× p2A + 0.025 × p2B (tier 1's paired values first, tier 2's out-of-fold ones in brackets; the p2B term is the re-tiered
would-be-B reading). With p1 about 0.19 and p2A about 0.26 to 0.30, that is about +0.011 to +0.013 on tier 1's values and
+0.027 to +0.031 on tier 2's at p2B = 0 (plus 0.025 × p2B), below the 0.03 noise floor on tier 1's; the np slice's values (−0.045 and +0.192) give about
+0.041 to +0.049. The prior's own expectation (+0.03, the np slice +0.08 to +0.09) read +0.010 on the board.

Seconds (this laptop, `rerank_runs.json`): tier 1 248.1 s in all (92.5 s for the windows; the re-ranker
71.8 s matching the fragments and 20.8 s scoring the trees and ordering over the six conditions), tier 2 466.5 s
(134.6 s, 159.2 s and 25.0 s); every candidate's fragment masses were read from the cache (480,787 keys; the build's
first run had fragmented the class-3 lists' candidates). These are the review's repeat of the run with the committed
code: the build's run had started before the method's one-pass scoring of the trees was saved and scored them molecule
by molecule; the repeat gives every molecule the same reciprocal rank on both tiers and the six conditions (the
per-molecule files are byte-identical, and the skew check above still finds 0 molecules differing; choice 83).

The packaging and the dry run (`docs/merges/merge_reranker.md`, section 3; `reranker.json`, `dry_run`, from
`results/kaggle/dry_run.json`): the code dataset rebuilt locally by `deploy/kaggle.py build-code --method merge_rerank`
(`code.zip` 0.42 MB with `predict/fragments.py`, `predict/rerank.py`, the model JSON and the parameters;
`pool_counts.parquet` with `n_taxa`) and not uploaded; `dry-run --methods merge_rerank` wrote a valid submission for the
400 placeholder molecules in 84.5 s (78.7 s of `predict.run`: 55.9 s of windows, 4.0 s for the fragment check, of which
1.9 s fragmenting 39,408 candidates on 16 processes, 0.5 s scoring the trees) with **MRR 0.9975 on the placeholder**
(hit@1 0.995: two of the 400 library leaders at cosine 1.0 moved to second place; hit@25 1.0), at or above the brief's
0.99: item 5 of the expectation rule holds. These are the review's repeat of the dry run at commit `bbbb5f3` (after its
notebook change, choice 82; the build's own run gave the same MRR). At the build's 0.45 to 0.57 ms per
candidate per process, Kaggle's 4 CPUs fragment the 39,408 candidates in about 5 to 6 s, far inside the brief's 20
minutes. The fresh venv has no XGBoost (the notebook now logs it as missing without importing it) and the method needs
none. No kernel was pushed and nothing was submitted.

## The documentation prior (30 October 2026, `docs/merges/merge_prior.md`)

The merge's window re-ordered by a documentation prior: the window's candidates sorted by z(score) + λ · pop instead
of the ranker's score. The score is S0's (the adduct-weighted mean cosine, tier-B scores times 0.6); z standardises it
over the molecule's whole window (the sample standard deviation; z = 0 for a window of one or a flat one); pop =
log1p(pmid_count) + log1p(patent_count) of the candidate's row of `build/pool/pool.parquet` (PubChem's PubMed links and
PubChemLite's patent counts; 2,430,711 keys of tiers A and B have a count above 0, every other key counts 0). The
library's hits keep S0's rule. Every number in this section comes from `results/merge/prior.json`, written by
`benchmark/merge_prior.py` (344 s on this laptop) and printed by its `--tables`.

```
.venv/bin/python -I benchmark/merge_prior.py [--tables]
```

Three readings, each over λ in 0.05, 0.10, 0.15, 0.20, 0.25, 0.35 and 0.50 (λ = 0 is the reading without the prior;
"prior alone" sorts by pop with the score breaking its ties), each λ chosen on tier 2 by the 20/40/40 mix of `class1`
and `class2` (class 3 as 0), the even mix's choice beside it, and read on tier 1:

- **A**: the first round's tier-A tables in sweeps H's configuration "library mean + S1 adduct weights", R1 at 0.7:
  S1 without its fill.
- **AB 5 ppm**: S0's configuration on the tier-A-plus-B windows (`build/merge/windows_t{tier}_AB.parquet`, every
  candidate of the windows with its S1-weighted mean; the hits from `features_t{tier}_AB.parquet`; the pool's tiers as
  they are, as in the end-to-end run). The prior brings into the first 25 window rows the tier-B evaluation never
  scored; 41,913 (tier 1) and 52,935 (tier 2) of them were scored here with the scorer's key, 7 and 9 accepted. At
  λ = 0 this reading reproduces the end-to-end S0 within 0.0001 on every condition of both tiers (at most two
  molecules differ: ties).
- **A 10 ppm + B 5 ppm**: the same with tier A's window at 10 ppm inside the order: the brief's fill fix (S0 never
  reaches its 10 ppm tier-A fill, because a tier-A-plus-B window always fills the 25 slots).

What the sweep says:

- **The prior pays wherever it is read.** At each reading's chosen λ, paired against its λ = 0: tier 1's 20/40/40 mix
  +0.029 to +0.032 and tier 2's +0.035 to +0.039; tier 1's class 2 +0.065 to +0.070; class 1 gains too (+0.017 to
  +0.019, `class1_k1` +0.047 to +0.051), through the molecules whose hits stay below the cutoff and are ordered by the
  window. The np slice gains most: its class 2 by +0.24 on every reading (0.48 to 0.72 and more), its 20/40/40 mix by
  +0.11; the biology-linked subset's class 2 by +0.17 to +0.18.
- **λ.** Tier A's tables choose 0.10 under both mixes; the tier-A-plus-B readings choose 0.15 or 0.20. The curve is
  flat between 0.10 and 0.20: on the method's reading tier 2 reads 0.4156, 0.4188 and 0.4187 at 0.10, 0.15 and 0.20,
  tier 1 0.3709, 0.3727 and 0.3729. The prior alone is far below the ranker (tier 1's class-2 window alone 0.345
  against 0.529 on A plus B) except on the np slice (0.729 against 0.529): documentation orders a window the ranker
  has already narrowed.
- **The fill fix pays at every λ.** Paired against the plain 5 ppm window at the same λ 0.15: tier 1's 20/40/40
  +0.0114 [+0.0077, +0.0149], tier 2's +0.0075 [+0.0055, +0.0094], class 2 +0.020 and +0.017. More than the +0.006 the
  brief expected: S1's fill reached the 5 to 10 ppm tier-A candidates only when the window was short; inside the order
  they reach every molecule. It is kept (`method_choice`: the fill fix's tier-2 mix at its λ against the plain window's
  at its own).
- **The method, S4 `merge_prior`: tier A at 10 ppm and tier B at 5 ppm, λ = 0.15** (tier 2's 20/40/40 choice on the
  method's reading, 0.4188 against 0.4187 at 0.20 and the plain window's best, 0.4113 at 0.20; the even mix chooses
  0.20 at a tier-2 difference below 0.00001). Against S0 (the plain window at λ = 0), paired: tier 1's 20/40/40
  +0.0416 [+0.0363, +0.0467], tier 2's +0.0433 [+0.0388, +0.0475]; class 2 +0.085 and +0.097, class 1 +0.037 and
  +0.022. This is the feature tables' expectation of S4 − S0 at a tier-B share of 0; the end-to-end run, which reproduces
  it, is in "S4 `merge_prior` end to end", above.
- **The brief's table, recomputed** (the last table, with the session script's definition: the class-2 window alone,
  the plain mean, MRR over the molecules with a window row): the ranker alone and z + 0.15 · prior reproduce it (0.543
  and 0.623 on tier 1, 0.540 and 0.627 on tier 2, np 0.519 and 0.857, tier 1 on A plus B 0.474 and 0.555); the prior
  alone reads higher here (0.428 against 0.393 on tier 1) because its ties (most candidates have pop 0) are broken by
  the ranker's score here and by the table's row order in the session's script.

**Reading A**: tier A (the first round's tables, S1 without its fill). Tier 2 chooses λ = 0.10 at 20/40/40 and λ = 0.10 at the even mix.

| λ | t2 class1 | t2 class2 | t2 20/40/40 | t2 even | t1 class1 | t1 class1_k1 | t1 class2 | t1 class2 window alone | t1 20/40/40 | t1 even | t1 np 20/40/40 | t1 np class2 | t1 linked 20/40/40 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.00 | 0.8624 | 0.5112 | 0.3770 | 0.4579 | 0.6397 | 0.5741 | 0.5167 | 0.5337 | 0.3346 | 0.3855 | 0.3554 | 0.4814 | 0.3899 |
| 0.05 | 0.8763 | 0.5749 | 0.4052 | 0.4837 | 0.6534 | 0.6128 | 0.5707 | 0.5982 | 0.3589 | 0.4080 | 0.4466 | 0.6870 | 0.4490 |
| 0.10 (chosen) | 0.8801 | 0.5897 | 0.4119 | 0.4899 | 0.6567 | 0.6209 | 0.5817 | 0.6118 | 0.3640 | 0.4128 | 0.4660 | 0.7244 | 0.4685 |
| 0.15 | 0.8805 | 0.5861 | 0.4105 | 0.4889 | 0.6546 | 0.6183 | 0.5779 | 0.6088 | 0.3621 | 0.4108 | 0.4690 | 0.7296 | 0.4749 |
| 0.20 | 0.8796 | 0.5764 | 0.4065 | 0.4853 | 0.6506 | 0.6127 | 0.5689 | 0.5995 | 0.3577 | 0.4065 | 0.4623 | 0.7162 | 0.4763 |
| 0.25 | 0.8791 | 0.5656 | 0.4021 | 0.4816 | 0.6442 | 0.6047 | 0.5577 | 0.5879 | 0.3519 | 0.4007 | 0.4580 | 0.7079 | 0.4747 |
| 0.35 | 0.8746 | 0.5417 | 0.3916 | 0.4721 | 0.6319 | 0.5897 | 0.5357 | 0.5656 | 0.3407 | 0.3892 | 0.4556 | 0.7027 | 0.4698 |
| 0.50 | 0.8711 | 0.5155 | 0.3804 | 0.4622 | 0.6202 | 0.5739 | 0.5131 | 0.5418 | 0.3293 | 0.3778 | 0.4502 | 0.6911 | 0.4651 |
| prior alone | 0.8541 | 0.4005 | 0.3310 | 0.4182 | 0.5501 | 0.4859 | 0.3915 | 0.4151 | 0.2666 | 0.3138 | 0.4248 | 0.6361 | 0.4318 |

**Reading AB 5 ppm**: tiers A and B at 5 ppm (S0's configuration). Tier 2 chooses λ = 0.20 at 20/40/40 and λ = 0.20 at the even mix.

| λ | t2 class1 | t2 class2 | t2 20/40/40 | t2 even | t1 class1 | t1 class1_k1 | t1 class2 | t1 class2 window alone | t1 20/40/40 | t1 even | t1 np 20/40/40 | t1 np class2 | t1 linked 20/40/40 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.00 | 0.8582 | 0.5096 | 0.3755 | 0.4559 | 0.6324 | 0.5678 | 0.5117 | 0.5286 | 0.3312 | 0.3814 | 0.3543 | 0.4811 | 0.3877 |
| 0.05 | 0.8701 | 0.5643 | 0.3997 | 0.4781 | 0.6461 | 0.5998 | 0.5550 | 0.5801 | 0.3512 | 0.4004 | 0.4368 | 0.6627 | 0.4357 |
| 0.10 | 0.8753 | 0.5829 | 0.4082 | 0.4861 | 0.6512 | 0.6125 | 0.5726 | 0.5999 | 0.3593 | 0.4080 | 0.4573 | 0.7088 | 0.4561 |
| 0.15 | 0.8765 | 0.5900 | 0.4113 | 0.4888 | 0.6515 | 0.6163 | 0.5776 | 0.6073 | 0.3613 | 0.4097 | 0.4643 | 0.7222 | 0.4654 |
| 0.20 (chosen) | 0.8769 | 0.5898 | 0.4113 | 0.4889 | 0.6509 | 0.6158 | 0.5792 | 0.6101 | 0.3619 | 0.4100 | 0.4662 | 0.7249 | 0.4729 |
| 0.25 | 0.8766 | 0.5870 | 0.4101 | 0.4879 | 0.6488 | 0.6133 | 0.5756 | 0.6068 | 0.3600 | 0.4081 | 0.4669 | 0.7273 | 0.4756 |
| 0.35 | 0.8761 | 0.5780 | 0.4064 | 0.4847 | 0.6443 | 0.6084 | 0.5670 | 0.5978 | 0.3557 | 0.4038 | 0.4653 | 0.7252 | 0.4770 |
| 0.50 | 0.8725 | 0.5587 | 0.3980 | 0.4771 | 0.6329 | 0.5939 | 0.5466 | 0.5771 | 0.3452 | 0.3932 | 0.4560 | 0.7059 | 0.4731 |
| prior alone | 0.8448 | 0.3623 | 0.3139 | 0.4024 | 0.4936 | 0.4253 | 0.3224 | 0.3452 | 0.2277 | 0.2720 | 0.4195 | 0.6276 | 0.4280 |

**Reading A 10 ppm + B 5 ppm**: tier A at 10 ppm, tier B at 5 ppm (the fill fix). Tier 2 chooses λ = 0.15 at 20/40/40 and λ = 0.20 at the even mix.

| λ | t2 class1 | t2 class2 | t2 20/40/40 | t2 even | t1 class1 | t1 class1_k1 | t1 class2 | t1 class2 window alone | t1 20/40/40 | t1 even | t1 np 20/40/40 | t1 np class2 | t1 linked 20/40/40 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.00 | 0.8601 | 0.5200 | 0.3800 | 0.4601 | 0.6502 | 0.5851 | 0.5282 | 0.5464 | 0.3413 | 0.3928 | 0.3611 | 0.4940 | 0.3892 |
| 0.05 | 0.8727 | 0.5784 | 0.4059 | 0.4837 | 0.6645 | 0.6188 | 0.5736 | 0.5995 | 0.3624 | 0.4127 | 0.4447 | 0.6785 | 0.4399 |
| 0.10 | 0.8792 | 0.5993 | 0.4156 | 0.4928 | 0.6702 | 0.6327 | 0.5922 | 0.6205 | 0.3709 | 0.4208 | 0.4652 | 0.7245 | 0.4627 |
| 0.15 (chosen) | 0.8802 | 0.6069 | 0.4188 | 0.4957 | 0.6696 | 0.6356 | 0.5970 | 0.6276 | 0.3727 | 0.4222 | 0.4721 | 0.7378 | 0.4726 |
| 0.20 (even's) | 0.8807 | 0.6063 | 0.4187 | 0.4957 | 0.6690 | 0.6347 | 0.5978 | 0.6294 | 0.3729 | 0.4222 | 0.4747 | 0.7421 | 0.4814 |
| 0.25 | 0.8806 | 0.6020 | 0.4169 | 0.4942 | 0.6641 | 0.6290 | 0.5906 | 0.6225 | 0.3691 | 0.4182 | 0.4753 | 0.7442 | 0.4839 |
| 0.35 | 0.8799 | 0.5893 | 0.4117 | 0.4897 | 0.6570 | 0.6210 | 0.5769 | 0.6081 | 0.3622 | 0.4113 | 0.4724 | 0.7391 | 0.4853 |
| 0.50 | 0.8755 | 0.5649 | 0.4010 | 0.4801 | 0.6418 | 0.6014 | 0.5497 | 0.5794 | 0.3482 | 0.3972 | 0.4630 | 0.7194 | 0.4806 |
| prior alone | 0.8468 | 0.3576 | 0.3124 | 0.4015 | 0.4952 | 0.4217 | 0.3103 | 0.3318 | 0.2232 | 0.2685 | 0.4190 | 0.6258 | 0.4196 |

Tier 1 at each reading's chosen λ (by the tier-2 mix named), the k conditions, the mixes with their intervals:

| reading | choice | λ | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | 20/40/40 | even | np 20/40/40 | np class2 | linked 20/40/40 | linked class2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 20/40/40 | 0.10 | 0.6567 | 0.6209 | 0.6326 | 0.6470 | 0.5817 | 0.3640 [0.3553, 0.3736] | 0.4128 [0.4030, 0.4233] | 0.4660 | 0.7244 | 0.4685 | 0.7418 |
| A | even | 0.10 | 0.6567 | 0.6209 | 0.6326 | 0.6470 | 0.5817 | 0.3640 [0.3553, 0.3736] | 0.4128 [0.4030, 0.4233] | 0.4660 | 0.7244 | 0.4685 | 0.7418 |
| AB 5 ppm | 20/40/40 | 0.20 | 0.6509 | 0.6158 | 0.6265 | 0.6408 | 0.5792 | 0.3619 [0.3528, 0.3719] | 0.4100 [0.4000, 0.4209] | 0.4662 | 0.7249 | 0.4729 | 0.7517 |
| AB 5 ppm | even | 0.20 | 0.6509 | 0.6158 | 0.6265 | 0.6408 | 0.5792 | 0.3619 [0.3528, 0.3719] | 0.4100 [0.4000, 0.4209] | 0.4662 | 0.7249 | 0.4729 | 0.7517 |
| A 10 ppm + B 5 ppm | 20/40/40 | 0.15 | 0.6696 | 0.6356 | 0.6461 | 0.6601 | 0.5970 | 0.3727 [0.3639, 0.3818] | 0.4222 [0.4125, 0.4323] | 0.4721 | 0.7378 | 0.4726 | 0.7507 |
| A 10 ppm + B 5 ppm | even | 0.20 | 0.6690 | 0.6347 | 0.6449 | 0.6593 | 0.5978 | 0.3729 [0.3641, 0.3818] | 0.4222 [0.4125, 0.4324] | 0.4747 | 0.7421 | 0.4814 | 0.7673 |

The same points paired against λ = 0 of the same reading (tier 1; the last column tier 2):

| reading | choice | λ | class1 | class1_k1 | class2 | 20/40/40 | even | np 20/40/40 | np class2 | linked 20/40/40 | linked class2 | tier 2 20/40/40 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 20/40/40 | 0.10 | +0.0170 [+0.0113, +0.0226] | +0.0468 [+0.0387, +0.0550] | +0.0650 [+0.0558, +0.0743] | +0.0294 [+0.0248, +0.0339] | +0.0273 [+0.0229, +0.0317] | +0.1106 [+0.0911, +0.1292] | +0.2430 [+0.2020, +0.2841] | +0.0786 [+0.0710, +0.0862] | +0.1684 [+0.1527, +0.1845] | +0.0349 [+0.0311, +0.0386] |
| A | even | 0.10 | +0.0170 [+0.0113, +0.0226] | +0.0468 [+0.0387, +0.0550] | +0.0650 [+0.0558, +0.0743] | +0.0294 [+0.0248, +0.0339] | +0.0273 [+0.0229, +0.0317] | +0.1106 [+0.0911, +0.1292] | +0.2430 [+0.2020, +0.2841] | +0.0786 [+0.0710, +0.0862] | +0.1684 [+0.1527, +0.1845] | +0.0349 [+0.0311, +0.0386] |
| AB 5 ppm | 20/40/40 | 0.20 | +0.0185 [+0.0120, +0.0247] | +0.0481 [+0.0397, +0.0567] | +0.0674 [+0.0575, +0.0771] | +0.0307 [+0.0257, +0.0355] | +0.0287 [+0.0236, +0.0335] | +0.1119 [+0.0922, +0.1303] | +0.2438 [+0.2034, +0.2829] | +0.0852 [+0.0773, +0.0932] | +0.1800 [+0.1638, +0.1961] | +0.0358 [+0.0313, +0.0400] |
| AB 5 ppm | even | 0.20 | +0.0185 [+0.0120, +0.0247] | +0.0481 [+0.0397, +0.0567] | +0.0674 [+0.0575, +0.0771] | +0.0307 [+0.0257, +0.0355] | +0.0287 [+0.0236, +0.0335] | +0.1119 [+0.0922, +0.1303] | +0.2438 [+0.2034, +0.2829] | +0.0852 [+0.0773, +0.0932] | +0.1800 [+0.1638, +0.1961] | +0.0358 [+0.0313, +0.0400] |
| A 10 ppm + B 5 ppm | 20/40/40 | 0.15 | +0.0194 [+0.0134, +0.0252] | +0.0505 [+0.0423, +0.0587] | +0.0688 [+0.0598, +0.0780] | +0.0314 [+0.0269, +0.0359] | +0.0294 [+0.0248, +0.0338] | +0.1111 [+0.0921, +0.1295] | +0.2438 [+0.2037, +0.2823] | +0.0834 [+0.0760, +0.0908] | +0.1769 [+0.1616, +0.1931] | +0.0388 [+0.0347, +0.0426] |
| A 10 ppm + B 5 ppm | even | 0.20 | +0.0188 [+0.0121, +0.0253] | +0.0496 [+0.0405, +0.0586] | +0.0696 [+0.0596, +0.0797] | +0.0316 [+0.0266, +0.0366] | +0.0295 [+0.0243, +0.0345] | +0.1137 [+0.0943, +0.1331] | +0.2481 [+0.2074, +0.2871] | +0.0922 [+0.0840, +0.1003] | +0.1935 [+0.1764, +0.2101] | +0.0387 [+0.0341, +0.0429] |

**The method**: A 10 ppm + B 5 ppm at λ = 0.15 (tier 2 at 20/40/40: AB 5 ppm 0.4113 at λ 0.20, A 10 ppm + B 5 ppm 0.4188 at λ 0.15).

| paired | tier | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | 20/40/40 | even |
|---|---|---|---|---|---|---|---|---|
| the method vs S0 (plain window, λ = 0) | 1 | +0.0372 [+0.0291, +0.0444] | +0.0678 [+0.0583, +0.0771] | +0.0538 [+0.0455, +0.0623] | +0.0462 [+0.0379, +0.0545] | +0.0853 [+0.0750, +0.0954] | +0.0416 [+0.0363, +0.0467] | +0.0408 [+0.0352, +0.0461] |
| the method vs the plain window at the same λ | 1 | +0.0181 [+0.0123, +0.0236] | +0.0193 [+0.0135, +0.0251] | +0.0183 [+0.0124, +0.0239] | +0.0188 [+0.0128, +0.0242] | +0.0195 [+0.0130, +0.0256] | +0.0114 [+0.0077, +0.0149] | +0.0125 [+0.0086, +0.0163] |
| the method vs S0 (plain window, λ = 0) | 2 | +0.0220 [+0.0176, +0.0264] | +0.0729 [+0.0648, +0.0807] | +0.0538 [+0.0465, +0.0607] | +0.0444 [+0.0384, +0.0508] | +0.0973 [+0.0874, +0.1065] | +0.0433 [+0.0388, +0.0475] | +0.0397 [+0.0354, +0.0439] |
| the method vs the plain window at the same λ | 2 | +0.0036 [+0.0017, +0.0058] | +0.0117 [+0.0081, +0.0155] | +0.0105 [+0.0068, +0.0143] | +0.0104 [+0.0072, +0.0138] | +0.0169 [+0.0124, +0.0213] | +0.0075 [+0.0055, +0.0094] | +0.0069 [+0.0050, +0.0087] |

The AB reading at λ = 0 against the end-to-end S0 (`merge@poolAB`):

| tier, condition | end to end | table | difference | molecules differing |
|---|---|---|---|---|
| t1 class1 | 0.6325 | 0.6324 | +0.0001 | 1 |
| t1 class1_k1 | 0.5678 | 0.5678 | +0.0001 | 1 |
| t1 class1_k3 | 0.5923 | 0.5923 | +0.0001 | 1 |
| t1 class1_k10 | 0.6140 | 0.6139 | +0.0001 | 1 |
| t1 class2 | 0.5118 | 0.5117 | +0.0001 | 1 |
| t2 class1 | 0.8582 | 0.8582 | +0.0000 | 0 |
| t2 class1_k1 | 0.6556 | 0.6556 | +0.0000 | 0 |
| t2 class1_k3 | 0.7158 | 0.7158 | +0.0000 | 0 |
| t2 class1_k10 | 0.7786 | 0.7786 | +0.0000 | 0 |
| t2 class2 | 0.5096 | 0.5096 | +0.0000 | 2 |

docs/merges/merge_prior.md's table recomputed with its definition (class-2 window alone, plain mean, molecules with a window row):

| table | molecules | ranker alone | prior alone | z + 0.15 prior | np: ranker alone | np: prior alone | np: z + 0.15 prior |
|---|---|---|---|---|---|---|---|
| features_t1.parquet | 2,555 | 0.543 | 0.428 | 0.623 | 0.519 | 0.741 | 0.857 |
| features_t2.parquet | 3,140 | 0.540 | 0.426 | 0.627 | - | - | - |
| features_t1_AB.parquet | 2,633 | 0.474 | 0.442 | 0.555 | 0.526 | 0.785 | 0.866 |

## The tree re-ranker and the fragmentation feature (30 October 2026, `docs/merges/merge_reranker.md`)

S5 `merge_rerank`: S4's order read to its first 100 keys, re-ordered by gradient-boosted trees over a per-candidate
feature table that holds no library-membership feature, with a MetFrag-style fragmentation feature among its columns;
the list cut at 25. The fragment check is `predict/fragments.py`, the features and the method `predict/rerank.py`, the
tables `benchmark/rerank_features.py`, the model and its readings `benchmark/merge_rerank.py`. The model is XGBoost
3.4.1 (the user's change of model during the build; the brief named scikit-learn's HistGradientBoostingClassifier, read
here as one reference line). Every number in this section comes from `results/merge/reranker.json` or
`results/merge/rerank_features.json`; the tables are printed by `benchmark/merge_rerank.py --tables`.

```
.venv/bin/python -I benchmark/rerank_features.py         # the tables (build/merge/rerank_t{1,2}.parquet, rerank_t1_retier.parquet): 561 s
.venv/bin/python -I benchmark/merge_rerank.py            # the fragment check alone, the grid, the model and its readings: 1,636 s
.venv/bin/python -I benchmark/merge_rerank.py --checks   # the formula-group feature against the compositions
.venv/bin/python -I benchmark/merge_rerank.py --tables   # the tables below
```

The tables are made by the method's own code (merge_prior's ranker side with 150 kept window candidates, the
condition's library hits, S4's order read to 100, `predict.rerank.features`), one row per condition, molecule and
candidate: 1,313,002 rows on tier 1, 1,577,538 on tier 2, 33,400 for tier 1's re-tiered class 2. Their S4, the rows in
S4's order cut at 25, reproduces the end-to-end merge_prior@poolAB on every molecule of all ten tier and condition pairs
(`rerank_features.json`, `s4_check`: 0 molecules differ). The answer is among S4's first 100 for 2,382 of tier 1's 2,634
class-2 molecules (2,298 within 25) and 3,038 of tier 2's 3,172 (2,914 within 25). The formula-group feature, the window's
candidates of the candidate's exact mass to 1e-5 Da, agrees with the scorer's compositions: on the class-2 rows, 20,652
of 20,793 (tier 1) and 23,888 of 24,065 (tier 2) compositions within a molecule's first 100 have one group size, and a
mass and group size are shared by two compositions 0 and 4 times (`reranker.json`, `formula_group_check`). The 141 and
177 split compositions are, by the spread of their candidates' pool masses: one mass read against two windows (a
fill-only candidate, a hit outside the window, tier B between 5 and 10 ppm) 68 and 90; masses below 0.2 mDa apart
(PubChem's five-decimal masses against RDKit's) 6 and 11; electron masses apart (charged structures: PubChem's masses
carry the electron, the library and COCONUT rows' RDKit masses do not) 45 and 44; different formulas with one heavy-atom
composition 22 and 32. The answers' compositions split about three times as often as the others' (43 of 2,382 against
98 of 18,411 on tier 1, 58 of 3,038 against 119 of 21,027 on tier 2), since the answers are library rows and most other
candidates PubChem rows: a membership artifact, small, and one the model does not use (`formula_group`'s permutation
importance is −0.0001; the review's choice 81).

What the readings say:

- **The fragment check alone orders S4's first 100 far better than chance and far worse than the ranker.** On class 2,
  the explained intensity share (mean over spectra) reads 0.167 on tier 1 and 0.229 on tier 2 against 0.034 and 0.039 for
  a random order of the same 100 and 0.546 and 0.556 for the ranker's score alone; its max over spectra 0.187 and 0.351.
  Within a molecule the answer beats 0.749 (tier 1) and 0.765 (tier 2) of the other candidates on it. It costs 0.45 to
  0.57 ms per candidate per process. In the model it adds +0.005 [+0.003, +0.007] on tier 2's out-of-fold 20/40/40 mix
  and +0.002 [−0.000, +0.004] on tier 1 (paired, the ablation; the interval reaches zero), and it is what carries the re-tiered would-be-B gain
  (+0.025 with it, +0.005 without).
- **The grid** (tier 2, out of fold): `rank:ndcg` reads above `binary:logistic` at every point (0.4513 to 0.4608 against
  0.4446 to 0.4524), the 2:1 weighting above the even one, depth 4 above depth 3, and variant A above the leader-safe
  variant B by 0.005 to 0.011 everywhere. Chosen: `rank:ndcg`, 2:1, max_depth 4, min_child_weight 10, variant A, 0.4608
  against S4's 0.4188; refit on all of tier 2 with 349 rounds. The exported JSON read with numpy reproduces XGBoost's
  margins exactly on the 1,313,002 tier-1 rows (max difference 0).
- **Tier 1, plain: S5 − S4 = +0.018 [+0.015, +0.022] on the 20/40/40 mix** (+0.013 even, +0.014 at 60/40/0), all of it
  from class 2 (+0.051 [+0.044, +0.058]); the class-1 conditions lose a little (class1 −0.011 [−0.017, −0.005], k10
  −0.013, k3 −0.008; k1 +0.009): the model demotes some correct library leaders that S4 promotes. The np slice's mix
  rises +0.068 [+0.052, +0.083] (class 2 0.738 to 0.930, class 1 0.885 to 0.840), the linked subset's +0.037. Against S0
  +0.060 [+0.054, +0.066].
- **Tier 2, out of fold: +0.042 [+0.038, +0.045]**, class 2 +0.109 [+0.101, +0.116], class 1 −0.008.
- **Re-tiered** (tier 1, class 2): +0.097 [+0.084, +0.109] on the 1,278 would-be-A molecules and +0.025 [+0.012, +0.038]
  on the 346 would-be-B ones (S4 0.147, S5 0.171): with their answers as tier-B rows the trees do not push them further
  down than S4's prior does. Without the tier flags (an extra ablation) the would-be-B gain doubles (+0.051) at a cost of
  −0.002 on tier 2's out-of-fold mix and none on tier 1: the flags are what the training data teach against tier B, where no tier-2 answer lies.
- **What drives the model**: S4's rank (a 20/40/40 drop of 0.092 when shuffled), then the PubMed term of pop (0.010), the
  ranker's score (0.010), the hits' rank (0.005), the fragment features (0.003 each). Removing the library cosines costs
  most (−0.026 on tier 2, −0.011 on tier 1), pop next (−0.015 and −0.003, and the would-be-A gain falls from +0.097 to
  +0.068), the fragments least. `library_visible` added changes nothing beyond the spread (+0.000 and +0.001; would-be B
  +0.030).
- **The board's caution applies**: part of the gain rides on documentation (pop's terms rank second; without them the
  would-be-A gain loses a third), and the benchmark's answers are documented by construction; the prior's own +0.043 read
  +0.010 on the board. The class-1 loss is real on both tiers.
- **The scikit-learn reference** (2:1, max_depth 4, min_samples_leaf 200): 0.4516 out of fold on tier 2, +0.0147 on tier
  1, and −0.0006 [−0.0105, +0.0094] on the would-be-B group, below XGBoost's `rank:ndcg` on every reading.
- **The expectation rule** (section 4) holds on items 1 to 4 on these tables: tier 1 +0.0182 [+0.0147, +0.0217] (above
  +0.011); re-tiered +0.0972 and +0.0247 (at least −0.005 and 0); tier 2 +0.0420 [+0.0384, +0.0453] (above +0.004); the
  np slice +0.0679 (no fall). Items 5 (the dry run) and 6 (the review) are read in "S5 `merge_rerank` end to end" and by
  the reviewer.

**The fragmentation feature's cost** (benchmark/rerank_features.py, this laptop):

| tier | (molecule, candidate) pairs | unique candidates | fragmented in this build | seconds on the processes | ms per candidate per process |
|---|---|---|---|---|---|
| 1 | 262,621 | 220,397 | 205,510 | 8.3 on 14 | 0.565 |
| 2 | 315,617 | 271,454 | 253,991 | 8.1 on 14 | 0.446 |

**The fragment check alone** (class 2: S4's first 100 re-ordered by one key, ties by S4's position; MRR@25 with the 95 % interval; paired against a seeded random order of the same 100 and against the ranker's score alone):

| order | t1 class 2 | t1 − random | t1 − ranker alone | t2 class 2 | t2 − random | t2 − ranker alone |
|---|---|---|---|---|---|---|
| S4's order | 0.597 [0.582, 0.613] | +0.563 [+0.548, +0.579] | +0.051 [+0.041, +0.061] | 0.607 [0.593, 0.622] | +0.568 [+0.554, +0.584] | +0.051 [+0.040, +0.061] |
| random | 0.034 [0.030, 0.038] | +0.000 [+0.000, +0.000] | -0.512 [-0.528, -0.497] | 0.039 [0.035, 0.043] | +0.000 [+0.000, +0.000] | -0.518 [-0.533, -0.504] |
| ranker_score | 0.546 [0.530, 0.562] | +0.512 [+0.497, +0.528] | +0.000 [+0.000, +0.000] | 0.556 [0.543, 0.571] | +0.518 [+0.504, +0.533] | +0.000 [+0.000, +0.000] |
| frag_explained_mean | 0.167 [0.156, 0.177] | +0.133 [+0.122, +0.144] | -0.379 [-0.396, -0.362] | 0.229 [0.217, 0.241] | +0.190 [+0.177, +0.202] | -0.327 [-0.342, -0.312] |
| frag_explained_max | 0.187 [0.176, 0.198] | +0.153 [+0.142, +0.166] | -0.359 [-0.374, -0.341] | 0.351 [0.337, 0.365] | +0.312 [+0.299, +0.327] | -0.206 [-0.221, -0.190] |
| frag_peaks_mean | 0.142 [0.132, 0.152] | +0.109 [+0.098, +0.120] | -0.403 [-0.419, -0.387] | 0.217 [0.206, 0.229] | +0.178 [+0.166, +0.190] | -0.339 [-0.354, -0.324] |
| frag_peaks_max | 0.168 [0.157, 0.179] | +0.134 [+0.123, +0.146] | -0.378 [-0.394, -0.360] | 0.337 [0.323, 0.351] | +0.298 [+0.285, +0.313] | -0.220 [-0.236, -0.205] |

The feature's distribution on class 2 (answers against the other rows of S4's first 100; the last column: within each molecule with an answer row, the share of its other rows the answer beats, ties counting a half):

| tier | feature | answers: n, mean, quartiles | non-answers: n, mean, quartiles | answer wins within its molecule (molecules) |
|---|---|---|---|---|
| 1 | frag_explained_mean | 2,513, 0.367, 0.195 / 0.321 / 0.512 | 260,085, 0.255, 0.112 / 0.208 / 0.354 | 0.749 (2,382) |
| 1 | frag_peaks_mean | 2,513, 0.272, 0.143 / 0.230 / 0.367 | 260,085, 0.202, 0.093 / 0.166 / 0.273 | 0.701 (2,382) |
| 2 | frag_explained_mean | 3,196, 0.446, 0.242 / 0.450 / 0.641 | 312,306, 0.293, 0.126 / 0.251 / 0.423 | 0.765 (3,038) |
| 2 | frag_peaks_mean | 3,196, 0.343, 0.169 / 0.319 / 0.489 | 312,306, 0.228, 0.100 / 0.188 / 0.320 | 0.749 (3,038) |

**Tier 2, grouped cross-validation** (5-fold GroupKFold over molecules; every molecule scored by the fold that did not train on it; the mixes with class 3 as 0). S4 on the same tables: class1 0.8802, class2 0.6069, 20/40/40 0.4188, even 0.4957.

| objective | weighting | max_depth | min_child_weight | rounds by fold | A: class1 | A: class2 | A: 20/40/40 | A: even | B: class1 | B: class2 | B: 20/40/40 | B: even |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| binary:logistic | 2:1 | 3 | 10 | 395, 400, 400, 400, 400 | 0.8857 | 0.6818 | 0.4498 | 0.5225 | 0.8914 | 0.6614 | 0.4428 | 0.5176 |
| binary:logistic | 2:1 | 3 | 50 | 400, 400, 400, 400, 400 | 0.8856 | 0.6816 | 0.4497 | 0.5224 | 0.8905 | 0.6620 | 0.4429 | 0.5175 |
| binary:logistic | 2:1 | 4 | 10 | 356, 390, 397, 398, 398 | 0.8856 | 0.6881 | 0.4524 | 0.5246 | 0.8920 | 0.6663 | 0.4449 | 0.5194 |
| binary:logistic | 2:1 | 4 | 50 | 400, 379, 400, 399, 400 | 0.8840 | 0.6857 | 0.4511 | 0.5232 | 0.8914 | 0.6654 | 0.4444 | 0.5189 |
| binary:logistic | even | 3 | 10 | 400, 399, 400, 399, 395 | 0.8981 | 0.6629 | 0.4448 | 0.5203 | 0.8978 | 0.6503 | 0.4397 | 0.5160 |
| binary:logistic | even | 3 | 50 | 400, 400, 400, 398, 400 | 0.8980 | 0.6626 | 0.4446 | 0.5202 | 0.8972 | 0.6502 | 0.4395 | 0.5158 |
| binary:logistic | even | 4 | 10 | 396, 379, 400, 400, 384 | 0.8965 | 0.6686 | 0.4467 | 0.5217 | 0.8977 | 0.6548 | 0.4415 | 0.5175 |
| binary:logistic | even | 4 | 50 | 400, 381, 400, 399, 382 | 0.8983 | 0.6697 | 0.4475 | 0.5226 | 0.8991 | 0.6553 | 0.4419 | 0.5181 |
| rank:ndcg | 2:1 | 3 | 10 | 386, 400, 390, 398, 392 | 0.8721 | 0.7043 | 0.4561 | 0.5255 | 0.8882 | 0.6730 | 0.4468 | 0.5204 |
| rank:ndcg | 2:1 | 3 | 50 | 387, 400, 399, 397, 400 | 0.8723 | 0.7053 | 0.4566 | 0.5259 | 0.8888 | 0.6733 | 0.4471 | 0.5207 |
| rank:ndcg | 2:1 | 4 | 10 | 389, 386, 399, 357, 378 | 0.8723 | 0.7157 | 0.4608 (chosen) | 0.5294 | 0.8911 | 0.6801 | 0.4503 | 0.5237 |
| rank:ndcg | 2:1 | 4 | 50 | 364, 379, 347, 364, 400 | 0.8723 | 0.7133 | 0.4598 | 0.5285 | 0.8912 | 0.6785 | 0.4496 | 0.5232 |
| rank:ndcg | even | 3 | 10 | 400, 400, 400, 400, 397 | 0.8932 | 0.6828 | 0.4518 | 0.5253 | 0.8969 | 0.6627 | 0.4445 | 0.5199 |
| rank:ndcg | even | 3 | 50 | 398, 399, 400, 377, 391 | 0.8929 | 0.6818 | 0.4513 | 0.5249 | 0.8969 | 0.6617 | 0.4441 | 0.5196 |
| rank:ndcg | even | 4 | 10 | 397, 400, 398, 393, 399 | 0.8948 | 0.6964 | 0.4575 | 0.5304 | 0.9000 | 0.6714 | 0.4486 | 0.5238 |
| rank:ndcg | even | 4 | 50 | 393, 398, 361, 398, 396 | 0.8937 | 0.6955 | 0.4569 | 0.5297 | 0.9003 | 0.6706 | 0.4483 | 0.5236 |

The chosen model: XGBoost 3.4.1, rank:ndcg, weighting 2:1, max_depth 4, min_child_weight 10, variant A; refit on all of tier 2 (1,577,538 rows, 3,172 molecules) with 349 rounds (the best round on the grouped validation split); our JSON export read with numpy against XGBoost's predict on the 1,313,002 tier-1 rows: max |margin difference| 0.0e+00.

The scikit-learn reference (the brief's first model, HistGradientBoostingClassifier 1.9.1, 2:1, max_depth 4, min_samples_leaf 200, variant A): tier 2 out of fold 20/40/40 0.4516; tier 1 20/40/40 0.3874 [0.3784, 0.3967], S5 − S4 +0.0147 [+0.0118, +0.0178]; re-tiered would-be A +0.0739 [+0.0628, +0.0841], would-be B -0.0006 [-0.0105, +0.0094].

**Tier 1, plain** (MRR@25 with the 95 % interval; S5 at the chosen model and variant, S4 the tables' merge_prior, S0 the end-to-end merge):

| method | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | 20/40/40 | even | 50/30/20 | 60/40/0 |
|---|---|---|---|---|---|---|---|---|---|
| S5 | 0.659 [0.642, 0.675] | 0.644 [0.628, 0.661] | 0.638 [0.622, 0.654] | 0.647 [0.631, 0.663] | 0.648 [0.632, 0.664] | 0.391 [0.381, 0.400] | 0.436 [0.425, 0.446] | 0.524 [0.511, 0.536] | 0.654 [0.638, 0.670] |
| S4 | 0.670 [0.655, 0.686] | 0.636 [0.621, 0.651] | 0.646 [0.631, 0.662] | 0.660 [0.645, 0.676] | 0.597 [0.582, 0.613] | 0.373 [0.364, 0.382] | 0.422 [0.412, 0.432] | 0.514 [0.502, 0.526] | 0.641 [0.626, 0.656] |
| S0 | 0.632 [0.616, 0.649] | 0.568 [0.552, 0.585] | 0.592 [0.576, 0.609] | 0.614 [0.598, 0.630] | 0.512 [0.496, 0.527] | 0.331 [0.322, 0.340] | 0.381 [0.371, 0.392] | 0.470 [0.457, 0.482] | 0.584 [0.568, 0.600] |
| S5 − S4, paired | -0.011 [-0.017, -0.005] | +0.009 [+0.002, +0.016] | -0.008 [-0.015, -0.001] | -0.013 [-0.019, -0.007] | +0.051 [+0.044, +0.058] | +0.018 [+0.015, +0.022] | +0.013 [+0.010, +0.017] | +0.010 [+0.005, +0.014] | +0.014 [+0.008, +0.019] |
| S5 − S0, paired | +0.026 [+0.018, +0.035] | +0.076 [+0.065, +0.087] | +0.046 [+0.036, +0.056] | +0.033 [+0.023, +0.042] | +0.136 [+0.124, +0.148] | +0.060 [+0.054, +0.066] | +0.054 [+0.048, +0.060] | +0.054 [+0.047, +0.061] | +0.070 [+0.061, +0.079] |

**Tier 2, out of fold** (MRR@25 with the 95 % interval; S5 at the chosen model and variant, S4 the tables' merge_prior, S0 the end-to-end merge):

| method | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | 20/40/40 | even | 50/30/20 | 60/40/0 |
|---|---|---|---|---|---|---|---|---|---|
| S5 | 0.872 [0.863, 0.882] | 0.741 [0.729, 0.754] | 0.775 [0.762, 0.787] | 0.828 [0.817, 0.839] | 0.716 [0.703, 0.729] | 0.461 [0.455, 0.467] | 0.529 [0.523, 0.536] | 0.651 [0.644, 0.659] | 0.810 [0.801, 0.819] |
| S4 | 0.880 [0.871, 0.890] | 0.729 [0.715, 0.743] | 0.770 [0.757, 0.782] | 0.823 [0.812, 0.835] | 0.607 [0.593, 0.622] | 0.419 [0.412, 0.426] | 0.496 [0.489, 0.503] | 0.622 [0.615, 0.630] | 0.771 [0.762, 0.781] |
| S0 | 0.858 [0.848, 0.869] | 0.656 [0.642, 0.670] | 0.716 [0.702, 0.730] | 0.779 [0.766, 0.792] | 0.510 [0.496, 0.524] | 0.376 [0.369, 0.383] | 0.456 [0.449, 0.463] | 0.582 [0.574, 0.590] | 0.719 [0.709, 0.729] |
| S5 − S4, paired | -0.008 [-0.014, -0.002] | +0.013 [+0.005, +0.021] | +0.005 [-0.003, +0.013] | +0.005 [-0.002, +0.012] | +0.109 [+0.101, +0.116] | +0.042 [+0.038, +0.045] | +0.034 [+0.030, +0.037] | +0.029 [+0.024, +0.033] | +0.039 [+0.033, +0.044] |
| S5 − S0, paired | +0.014 [+0.006, +0.021] | +0.086 [+0.074, +0.096] | +0.059 [+0.049, +0.069] | +0.049 [+0.040, +0.058] | +0.206 [+0.194, +0.217] | +0.085 [+0.080, +0.090] | +0.073 [+0.068, +0.078] | +0.069 [+0.063, +0.075] | +0.091 [+0.083, +0.098] |

Tier 1, the np slice and the biology-linked subset:

| subset | n | S5 class1 | S4 class1 | S5 class2 | S4 class2 | S5 20/40/40 | S4 20/40/40 | S5 − S4 class2 | S5 − S4 20/40/40 | S5 − S0 20/40/40 |
|---|---|---|---|---|---|---|---|---|---|---|
| np | 245 | 0.840 | 0.885 | 0.930 | 0.738 | 0.540 [0.525, 0.554] | 0.472 [0.451, 0.494] | +0.192 [+0.155, +0.228] | +0.068 [+0.052, +0.083] | +0.186 [+0.163, +0.206] |
| linked | 1193 | 0.839 | 0.862 | 0.856 | 0.751 | 0.510 [0.501, 0.519] | 0.473 [0.462, 0.483] | +0.105 [+0.093, +0.118] | +0.037 [+0.032, +0.043] | +0.122 [+0.113, +0.132] |

Tier 1 re-tiered, class 2 (the would-be-B molecules' answers out of tier A: tier-B rows within 5 ppm, score times 0.6, as benchmark/merge_tierb.py reads them; the would-be-A molecules are unchanged):

| group | n | S5 | S4 | S5 − S4, paired | plain (answers as tier-A rows): S5 / S4 |
|---|---|---|---|---|---|
| would-be A | 1,278 | 0.8336 | 0.7364 | +0.0972 [+0.0842, +0.1092] | - |
| would-be B | 346 | 0.1712 | 0.1465 | +0.0247 [+0.0124, +0.0380] | 0.7002 / 0.6541 |

The other variant at the chosen model (no intervals): variant B: tier 1 20/40/40 0.3822, class2 0.6215; tier 2 out of fold 20/40/40 0.4503.

**Permutation importances** on tier 1 (the chosen model; one feature shuffled across the class1 and class2 rows, the drop of the 20/40/40 mix and the rise of the weighted log-loss, the mean of 3 seeds), the top ten:

| feature | 20/40/40 drop (sd) | log-loss rise |
|---|---|---|
| s4_rank | +0.0922 (0.0012) | -0.00189 |
| pop_pmid | +0.0104 (0.0006) | -0.00435 |
| ranker_score | +0.0097 (0.0005) | -0.00679 |
| lib_rank | +0.0047 (0.0006) | +0.00219 |
| frag_explained_max | +0.0030 (0.0002) | -0.00283 |
| frag_explained_mean | +0.0028 (0.0007) | -0.00220 |
| mass_error_ppm | +0.0012 (0.0001) | +0.00021 |
| tier_b | +0.0012 (0.0003) | -0.00457 |
| order_score | +0.0008 (0.0003) | -0.00287 |
| lib_matching_share | +0.0007 (0.0002) | +0.00140 |

**Ablations** (the chosen setting and variant, refit without or with the features named; tier 2 out of fold, tier 1 from the model refit on tier 2; paired against S5):

| model | t2 20/40/40 | t2 − S5 | t1 20/40/40 | t1 − S5 | t1 − S4 | t1 np 20/40/40 − S4 | re-tiered would-be A − S4 | re-tiered would-be B − S4 |
|---|---|---|---|---|---|---|---|---|
| S5 | 0.4608 | - | 0.3909 | - | +0.018 [+0.015, +0.022] | +0.068 [+0.052, +0.083] | +0.097 [+0.084, +0.109] | +0.025 [+0.012, +0.038] |
| without the fragmentation features | 0.4556 | -0.005 [-0.007, -0.003] | 0.3891 | -0.002 [-0.004, +0.000] | +0.016 [+0.013, +0.020] | +0.069 [+0.053, +0.084] | +0.098 [+0.085, +0.110] | +0.005 [-0.006, +0.016] |
| without pop | 0.4458 | -0.015 [-0.018, -0.012] | 0.3877 | -0.003 [-0.006, -0.001] | +0.015 [+0.012, +0.018] | +0.048 [+0.035, +0.061] | +0.068 [+0.057, +0.079] | +0.002 [-0.005, +0.009] |
| without the library cosines | 0.4343 | -0.026 [-0.029, -0.024] | 0.3799 | -0.011 [-0.014, -0.008] | +0.007 [+0.005, +0.010] | +0.036 [+0.026, +0.048] | +0.035 [+0.027, +0.044] | +0.008 [+0.000, +0.016] |
| with library_visible | 0.4605 | -0.000 [-0.001, +0.001] | 0.3919 | +0.001 [-0.000, +0.002] | +0.019 [+0.016, +0.023] | +0.070 [+0.053, +0.085] | +0.100 [+0.087, +0.113] | +0.030 [+0.018, +0.043] |
| without the tier flags (an addition) | 0.4593 | -0.002 [-0.003, -0.000] | 0.3906 | -0.000 [-0.001, +0.001] | +0.018 [+0.014, +0.021] | +0.072 [+0.056, +0.087] | +0.097 [+0.084, +0.110] | +0.051 [+0.037, +0.065] |

**The expectation rule** (docs/merges/merge_reranker.md, section 4; items 1 to 4 on the tables' readings; item 5 is the dry run's, item 6 the reviewer's):

| item | rule | reading | holds |
|---|---|---|---|
| 1 | tier 1, 20/40/40, paired S5 - S4 above +0.011 with the 95 % interval excluding zero | +0.0182 [+0.0147, +0.0217] | yes |
| 2 | tier 1 re-tiered class 2: S5 - S4 at least -0.005 on the would-be-A group and at least 0 on the would-be-B group | would-be A +0.0972 [+0.0842, +0.1092]; would-be B +0.0247 [+0.0124, +0.0380] | yes |
| 3 | tier 2 grouped CV, 20/40/40: S5 - S4 above +0.004 with the interval excluding zero | +0.0420 [+0.0384, +0.0453] | yes |
| 4 | the np slice's 20/40/40 reading does not fall by more than 0.056 | +0.0679 [+0.0517, +0.0830] | yes |
| 5 | the dry run passes with the placeholder MRR at or above 0.99 | MRR 0.9975 in 84.5 s | yes |

Item 6 (the review): the review's two findings of medium severity were fixed (an unsupported claim about the formula
groups, choice 81; the kernel's import of xgboost next to torch, choice 82); neither touches the features, the model or
the order, and the tables, the model, every reading and the end-to-end run reproduce exactly with the committed code
(choice 83), so items 1 to 5 hold as above.
