# The small peaks that the cleaning drops, as evidence of the isomer ranking: read, not adopted (19 November 2026)

**The answer.** No. The small peaks do not help the isomer ranking stage tell the answer from its isomers, in any of the
three forms read. Added one at a time to the default set of weights (the "vendor set",
`ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable`) with one free weight and every other
weight fixed, no form gains on Enveda natural products under cross-validation over folds 0 to 4: the fragment term on the small peaks reads -0.0055 [-0.0140, +0.0001] in board-like MRR@25 (168 molecules), GLACIER's simulation on the small peaks -0.0045 [-0.0122, +0.0006], and the ranker's cosine of the uncleaned query +0.0019 [-0.0086, +0.0120], the same as a control that only lowers the weight of the ranker's cosine (+0.0018). The
rule written before the reading asked for +0.010 or more with an interval above 0, so no form passed, step 3 was not
reached and no pipeline file changed.

Three findings stand behind that:

1. **The small peaks do not add peaks that only the answer explains.** Among the 39 Enveda answers that an isomer of
   their own formula beats, the bond-cut fragments of the answer explain 64 small peaks that the winning isomer does not
   explain, and the winner explains 75 that the answer does not (13 of the 39 answers have at least one small peak that
   only they explain; for 15 the winner has one). The kept peaks show the same picture (32 against 84). The answer and its isomers share almost all
   fragments, so the extra peaks are explained equally well by all of them.
2. **Alone, the small-peak terms place the answer better than chance, but far worse than the kept-peak terms.** Among
   the shortlisted candidates of the answer's formula (about 95 per molecule), the median place of the answer is 32.5
   by the fragment term on the small peaks and 23 by GLACIER's simulation on the small peaks, against 47.5 by chance;
   the same terms on the kept peaks give 17.75 and 11, and GLACIER's cosine gives 3. Neither small-peak term puts the
   answer first more often than chance (0.5 % and 2.3 %, chance 1.6 %). GLACIER's form does better on the strongest
   third of the spectra (median place 18) than on the weakest (34), as expected if weak spectra carry nothing.
3. **The ranker's cosine hardly moves when the query keeps its small peaks.** The query cleaned with the floor at 0
   changes each candidate's cosine by 0.005 on average (its spread across candidates is 0.13), and the answer's median
   place stays at 4. The one form with a positive point estimate in step 2, this cosine added with a negative weight,
   reads the same as lowering the weight b of the ranker's cosine from 30.4 to about 23.3 (the control below): it is
   not evidence from the small peaks, and lowering the weights of the spectral evidence is what lost 0.039 on the board on 18 November 2026.

How strong is this "no"? The reading has 168 Enveda molecules of folds 0 to 4, and the vendor set already places 77 %
of the answers first. The intervals exclude a gain larger than about +0.012 board-like for every form. A smaller gain
cannot be seen on this data. The placeholder test file has more small peaks than Enveda natural products (82 % of its
spectra have 10 or more, median 143, against 56 % and median 20); the reading on the 92 Enveda molecules with a
spectrum of 100 or more small peaks is in the step 2 table, and it says the same.

## Which data has small peaks

The small peaks of a query spectrum are the merged peaks at or below precursor + 2 Da that `clean/peaks.py` removes by
its floor (0.1 % of the base peak) or its cap (300 peaks). The evaluation datasets' query files hold the raw spectra in
the competition's form (`n_query_peaks` equals `n_peaks_raw` in each `acquisitions.parquet`; the Enveda rows are
`train.parquet` rows, `locator` `train.parquet:<row>`), so the small peaks were read from the query files of the view
`up_to_3_spectra` (TIMS Bench plant standards and CASMI 2017: the conditional-adduct files the runs read). The script
checks that its kept peaks equal `clean_peaks`' output.

| dataset | query spectra | spectra with 10 or more small peaks | molecules with such a spectrum | raw peaks (median) | kept peaks (median) | small peaks (median) | signal in the small peaks (median) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 432 | 55.6% | 76.6% | 152.5 | 70.5 | 20 | 0.36% |
| TIMS Bench plant standards | 44 | 18.2% | 41.2% | 25 | 24 | 0 | 0.00% |
| Public natural products | 8,488 | 40.3% | 41.3% | 77 | 51 | 0 | 0.00% |
| GNPS timsTOF stress | 16,255 | 21.6% | 30.1% | 47 | 37 | 0 | 0.00% |
| CASMI 2022 transfer | 1,384 | 3.4% | 7.3% | 27 | 26 | 0 | 0.00% |
| CASMI 2017 | 236 | 7.2% | 9.8% | 30 | 28 | 0 | 0.00% |
| placeholder test file (`data/competition/test.parquet`; no answers) | 1,213 | 82.0% | not read | 230 | 52 | 143 | 1.36% |

Public natural products has small peaks in its Orbitrap spectra (52 % of 6,062 have 10 or more) and rarely in its QTOF
spectra (10 % of 2,426). CASMI 2022 transfer's spectra hold almost none: its kept peaks have no peak under 1 % of the
base peak, and 3.4 % of its spectra have 10 or more peaks under 0.1 %.

**GLACIER's cache keeps the simulation's weak peaks.** Every cached simulation of 3,000 Enveda candidates holds 256
peaks (GLACIER's own cap); 79 % of them are under 1 % of the simulation's base peak and 31 % under 0.1 %, down to a
median of 0.06 %. So a presence score can compare the query's small peaks with the simulation's weak peaks.

## Step 1: each term alone

The answer's place among the shortlisted candidates of its formula by the term's value alone (ties shared), over the
molecules of folds 0 to 4 whose answer is shortlisted with at least one rival of its formula: the median place and the
share placed first. "Shortlisted" is the candidates of the vendor set's first 100 that carry GLACIER's term (95 % of
the shortlist; the shortlist itself is not written by the stage). The thirds are by the strongest base peak of the
molecule's query spectra.

The terms:

- **A, the fragment term on the small peaks**: the stage's `frag` (`fragment_term.py`, `fragments.explain`; the equal
  centring over the formula's shortlisted candidates) on a spectrum of the small peaks below the precursor minus 1.5 Da,
  each weighted by the root of its intensity. The stage's own spectrum keeps only peaks at 1 % of the base peak or more
  and the 40 strongest, which would remove every small peak, so the small-peak spectrum has no floor or cap.
- **B, the small peaks in GLACIER's simulation**: the share of the query's small peaks below the stage's cut (weighted
  by the root of their intensity) that the candidate's cached simulation at 35 eV holds at any intensity within
  GLACIER's tolerance (0.01 Da or 15 ppm), less the share a simulation of as many peaks spread evenly would hold; the
  stage's adduct families and shift; the mean over the molecule's comparable spectra.
- **C, the ranker's cosine of the uncleaned query**: the mean of the three checkpoints' cosines, the query cleaned with
  the floor at 0 (the merge and the cap of 300 kept; the featuriser reads the 100 strongest). The script's cosine of
  the query cleaned as now equals the run's spectral column divided by b within 7e-6.
- Beside each, the same form on the kept peaks, and the vendor set's whole score as a reference.

**Enveda natural products** (the strongest base peak of a molecule's query spectra: weak third 1,063 to 230,763, median 56,600;
middle third 243,168 to 1,146,538, median 499,853; strong third 1,257,382 to 149,330,765, median 4,008,707)

| term | all (166) | weak third (56) | middle third (55) | strong third (55) | 10 or more small peaks (127) | 100 or more small peaks (90) |
|---|---|---|---|---|---|---|
| chance | 47.5, 1.6% | 47.5, 1.8% | 46.5, 1.5% | 48.5, 1.5% | 48, 1.7% | 47.75, 1.6% |
| the vendor set's whole score (reference) | 1, 76.5% | 1, 76.8% | 1, 76.4% | 1, 76.4% | 1, 78.0% | 1, 76.7% |
| C kept: the ranker's cosine (mean of three), cleaned query | 4, 25.0% | 4, 27.7% | 4, 23.6% | 4, 23.6% | 4, 21.7% | 4, 20.6% |
| C: the ranker's cosine (mean of three), query cleaned with floor 0 | 4, 25.0% | 4, 27.7% | 3, 23.6% | 4, 23.6% | 4, 21.7% | 4, 20.6% |
| B kept: GLACIER's cosine (the stage's term) | 3, 26.5% | 5, 23.2% | 3, 18.2% | 2, 38.2% | 3, 26.0% | 3, 27.8% |
| B kept: presence in GLACIER's simulation, kept peaks | 11, 5.2% | 12.5, 2.5% | 10, 7.3% | 9.5, 5.9% | 9, 5.0% | 8.5, 5.8% |
| B: presence in GLACIER's simulation, small peaks | 23, 2.3% | 34, 0.1% | 23, 0.0% | 18, 6.0% | 22, 2.5% | 17.5, 3.3% |
| A kept: the fragment term (frag), kept peaks | 17.75, 3.5% | 21, 0.5% | 15.5, 5.9% | 16, 4.3% | 18.5, 3.1% | 16.75, 1.1% |
| A: the fragment term (frag), small peaks | 32.5, 0.5% | 35.5, 1.2% | 26, 0.5% | 35, 0.0% | 29, 0.2% | 27.25, 0.0% |

**TIMS Bench plant standards**

| term | all (17) |
|---|---|
| chance | 49, 1.2% |
| the vendor set's whole score (reference) | 1, 82.4% |
| C kept: the ranker's cosine (mean of three), cleaned query | 8, 17.6% |
| C: the ranker's cosine (mean of three), query cleaned with floor 0 | 8, 17.6% |
| B kept: GLACIER's cosine (the stage's term) | 4, 11.8% |
| B kept: presence in GLACIER's simulation, kept peaks | 11, 6.9% |
| B: presence in GLACIER's simulation, small peaks | 52.5, 0.0% |
| A kept: the fragment term (frag), kept peaks | 33.5, 0.0% |
| A: the fragment term (frag), small peaks | 30, 0.0% |

**Public natural products, never seen by the ranker, a query spectrum with 10 or more small peaks** (the first set's run, the vendor set's shortlist)

| term | all (350) |
|---|---|
| chance | 47, 2.1% |
| the vendor set's whole score (reference) | 1, 51.4% |
| C kept: the ranker's cosine (mean of three), cleaned query | 5, 23.4% |
| C: the ranker's cosine (mean of three), query cleaned with floor 0 | 5, 23.1% |
| B kept: GLACIER's cosine (the stage's term) | 5.5, 20.9% |
| B kept: presence in GLACIER's simulation, kept peaks | 15, 9.8% |
| B: presence in GLACIER's simulation, small peaks | 23, 5.8% |
| A kept: the fragment term (frag), kept peaks | 17, 6.3% |
| A: the fragment term (frag), small peaks | 33.5, 1.4% |

## Step 2: each term added to the vendor set

The rule, written into the script before the reading (a copy of the script as it then was is kept in this worktree's `build/small_peaks/small_peaks_before_step2.py`, not committed):

> Written before the step 2 reading (19 November 2026, 14:52 CET). A term goes to step 2 when, alone, it places the answer better than chance among the shortlisted candidates of its formula on Enveda natural products (all molecules of folds 0 to 4): its median place is lower than chance's. It is added to the vendor set's score with one free weight, every other weight fixed: score + w * t, t the term centred on the mean of the shortlisted candidates of the candidate's formula (the equal centring; 0 beyond the shortlist and where the term has no value), divided by its standard deviation over the development rows. w is chosen on the grid 0, +-1/8, +-1/4, +-1/2, +-1, +-2, +-4, +-8 by the library-off MRR@25 of the molecules of Enveda natural products and TIMS Bench plant standards in four of the folds 0 to 4 (ties to the smaller |w|), and read on the fifth; the five held-out readings together are the cross-validated places. The reading: the paired difference in MRR@25 against the vendor set on Enveda natural products (folds 0 to 4, 168 molecules), board-like (twins hidden: formula-only's library hits first, then the order) and with the library off, with a 95 % bootstrap interval over molecules (2,000 resamples). A term passes when the board-like gain is +0.010 or more with its interval above 0.

Terms read: A, B and C, the three terms of step 1, each better than chance by median place. One control was added after
the rule and read with it: the kept-peak cosine of the ranker with one free weight, which is the vendor set with b
moved. Four readings in all; no other variant was read.

| term | weight chosen on folds 1-4, 0+2-4, 0+1+3+4, 0-2+4, 0-3 | Enveda, board-like (168) | Enveda, library off (168) | Enveda, 100 or more small peaks, board-like | TIMS Bench, board-like (17) | Public natural products, library off |
|---|---|---|---|---|---|---|
| A: the fragment term on the small peaks | +1, -0.25, -0.25, -0.25, -0.25 | -0.0055 [-0.0140, +0.0001] (1 better, 2 worse) | -0.0120 [-0.0271, -0.0009] (1 better, 4 worse) | +0.0001 [+0.0000, +0.0003] (1 better, 0 worse) | +0.0000 [+0.0000, +0.0000] (0 better, 0 worse) | -0.0007 [-0.0057, +0.0042] (13 better, 7 worse) |
| B: presence of the small peaks in GLACIER's simulation | +0.5, +0.25, +0, +0.25, -0.125 | -0.0045 [-0.0122, +0.0006] (1 better, 2 worse) | -0.0086 [-0.0183, -0.0008] (1 better, 5 worse) | +0.0005 [+0.0000, +0.0016] (1 better, 0 worse) | +0.0000 [+0.0000, +0.0000] (0 better, 0 worse) | -0.0034 [-0.0104, +0.0026] (8 better, 9 worse) |
| C: the ranker's cosine, query cleaned with floor 0 | -0.5, -0.5, -0.5, -1, -0.5 | +0.0019 [-0.0086, +0.0120] (4 better, 1 worse) | +0.0089 [-0.0062, +0.0250] (9 better, 3 worse) | +0.0035 [-0.0164, +0.0216] (4 better, 1 worse) | +0.0000 [+0.0000, +0.0000] (0 better, 0 worse) | +0.0044 [-0.0063, +0.0156] (43 better, 27 worse) |
| control: the ranker's cosine of the cleaned query (b moved) | -0.5, -0.5, -0.5, -1, -0.5 | +0.0018 [-0.0088, +0.0120] (4 better, 1 worse) | +0.0118 [-0.0016, +0.0274] (9 better, 2 worse) | +0.0034 [-0.0166, +0.0215] (4 better, 1 worse) | +0.0000 [+0.0000, +0.0000] (0 better, 0 worse) | +0.0030 [-0.0073, +0.0133] (41 better, 24 worse) |

The weights are in units of the term's standard deviation. The fragment term on the small peaks gets a negative weight
in four of the five folds: a candidate whose fragments explain more small peaks is, if anything, less often the
answer. The last column is a secondary reading, library off: the 371 molecules of Public natural products that the
ranker never saw and that have a query spectrum with 10 or more small peaks (mostly Orbitrap), each fold read with the
weight chosen on the other four folds of the two timsTOF sets, the first set's order standing in for the vendor set's
(the harness gives back all 371 places of that run). TIMS Bench plant standards does not move under any form: its
spectra hold few small peaks, and the vendor set places 14 of its 17 answers first.

**The harness reproduces the vendor set**: with the weight at 0, every place of the vendor set's run is given back
(library off and board-like: 168 of 168 Enveda molecules and 17 of 17 TIMS Bench molecules; the vendor set's MRR@25 on the
168 Enveda molecules is 0.8560 board-like and 0.8375 with the library off). The reordering is of the
run's first 100 candidates, the term 0 beyond the shortlist; a shortlisted candidate beyond the first 100 would have to
rise 75 places to enter the first 25.

## What was not done

- Step 3 (the term as an option of the stage, a set of weights, the external check and the guard) was not reached,
  because no term passed. No pipeline file changed. CASMI 2022 transfer and CASMI 2017 were not read.
- The sample of `enveda-180` molecules outside the placeholder test file was not read.
- A library form (the query's small peaks against the reference spectra of the candidates) was not read: the
  reference table is cleaned with the same floor, so its spectra hold no small peaks to match, and the manager's check
  found that small peaks no fragment of the molecule explains pick the right molecule almost as often as those that
  can, which points to the shared sample of one injection rather than to structure.

## Reproduce

From the worktree's root (CPU; about 30 minutes in all, most of it the ranker's cosines):

```sh
.venv/bin/python -I pipeline/results/isomer_rank/scripts/small_peaks.py census
.venv/bin/python -I pipeline/results/isomer_rank/scripts/small_peaks.py capture --datasets enveda_natural_products timsbench_plant_standards public_natural_products
OMP_NUM_THREADS=2 .venv/bin/python -I pipeline/results/isomer_rank/scripts/small_peaks.py floor0 --datasets enveda_natural_products timsbench_plant_standards public_natural_products --processes 3
.venv/bin/python -I pipeline/results/isomer_rank/scripts/small_peaks.py step1
.venv/bin/python -I pipeline/results/isomer_rank/scripts/small_peaks.py step2
.venv/bin/python -I pipeline/results/isomer_rank/scripts/small_peaks.py tables   # the page's tables, small_peaks.json
```

It reads the main checkout's evaluation datasets and the vendor set's runs of 18 November 2026
(`/home/dean/mass-spec/build/evaluation_runs/<dataset>/up_to_3_spectra/`), the first set's run of Public natural products
on the branch `exp-combined` (the vendor set without npobt, which acts after the shortlist, so the shortlist and every
term column are the same), GLACIER's stores and the caches of this box (read only), and the three ranker checkpoints. It
writes `build/small_peaks/`. The records: [small_peaks.json](small_peaks.json).
