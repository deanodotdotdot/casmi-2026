# Each structure is the answer of at most one molecule of a run (18 November 2026)

Scripts: [`scripts/batch_assignment.py`](scripts/batch_assignment.py) (the counts, the second pass and its readings) and
[`scripts/batch_assignment_runs.py`](scripts/batch_assignment_runs.py) (the base runs). Record:
[`batch_assignment.json`](batch_assignment.json). Branch `exp-batch-assignment`, from `ship-obtainable`.

**The result.** A test set is built from distinct compounds, so one structure cannot be the answer of two query
molecules of one run. The ranking stage does not use this rule. A second pass that uses it moves nothing that
matters. At the hidden test's size (about 400 molecules), about 2 % of the molecules share their first structure with
another query. In those conflicts, the query with the larger lead holds the answer only about half of the time. On the
development folds, the best of the three forms of the pass gains +0.0001 [−0.0005, +0.0007] in runs of 400. On the
external check, read once, it moves no molecule of CASMI 2022 transfer or CASMI 2017. Nothing ships, and the pipeline
is unchanged.

## The base and the harness

The base is the vendor set (`ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable`), library
off, with each molecule's first 100 candidates and their final scores. The CASMI runs are exp-combined's. The
development runs were made here with the same stage and inputs. The board-like order puts formula-only's library hits
first (twins hidden, or every reference of the answer hidden for "no reference left"), then the library-off order, as
`pipeline_readings.py` assembles every set. A key is the first block of the InChIKey. The harness reproduces the
recorded external readings of the vendor set against the default exactly (CASMI 2022 transfer's key row 0.3784 →
0.4500, +0.0716 [+0.0387, +0.1054]; `external --check`).

## 1. The counts (board-like, twins hidden)

| dataset (one run) | molecules | share their first structure | share their first formula | conflicting pairs: one right / neither / both |
|---|---:|---:|---:|---|
| Enveda natural products | 171 | 0 (0 %) | 6 (3.5 %) | none |
| TIMS Bench plant standards | 17 | 0 | 0 | none |
| Public natural products, never-seen molecules as their own run | 843 | 41 (4.9 %) | 292 (34.6 %) | 10 / 9 / 0 (one group of 3) |
| Public natural products, all as one run | 3,331 | 475 (14.3 %); never-seen 130 of 843 (15.4 %) | 1,801 (54.1 %) | 133 / 69 / 0 (23 larger groups) |
| CASMI 2017 | 163 | 4 (2.5 %) | 33 (20.2 %) | 2 / 0 / 0 |
| CASMI 2022 transfer | 467 | 20 (4.3 %) | 106 (22.7 %) | 5 / 5 / 0 |

No dataset holds one answer under two molecule ids, so the rule holds in each of them ("both right" is 0 everywhere).
With every reference of the answer hidden, or the library off, the shares are close (Enveda 0 %; CASMI 2022 transfer
4.7 % and 5.1 %; `count.json` in the record).

The share grows with the size of the run, about in proportion. Public natural products cut into random runs (five
partitions): 0.1 % of molecules in a conflict at 17, 1.0 % at 171, 2.1 % at 400, 4.1 % at 843, 7.8 % at 1,666 and
14.3 % at 3,331.

**Who holds the answer.** In the 144 conflicting groups of Public natural products (one run) where exactly one query
holds the answer first, the query with the larger lead (its first score minus its second) is the one with the answer in
76; by the softmax posterior of the first candidate, in 77. With every reference hidden, 37 of 103. That is close to a
coin flip. When the wrong query keeps the structure, the right one loses up to 1 in reciprocal rank; when the right one
keeps it, the other gains at most 0.5. (The same count was also made on CASMI 2022 transfer and CASMI 2017 before the
external reading: 3 of 5 and 1 of 2. No number was chosen from it.)

The stop rule (fewer than 3 % in a conflict on both Enveda natural products and Public natural products' never-seen
molecules) did not apply: Enveda is at 0 %, but Public natural products' never-seen molecules are at 4.9 % as their own
run. So the pass was built.

## 2. The second pass and the development reading

Three forms, fixed before any metric, each with one number chosen out of fold on folds 0 to 4 (pooled, every
reference hidden) from a grid fixed beforehand:

- (a) greedy: where queries share a first structure, the query with the largest lead keeps it (a library hit leads
  without limit), and every other query's score of it is lowered by δ (grid 0.5, 1, 2, 4, 8, ∞), until no first
  structure is shared;
- (b) soft: each structure's score lowered by w times the posterior that another query of the run owns it
  (1 − the product of 1 − p over the others; p a softmax over each query's 100 scores), one or two rounds (w: 0.5 to 8);
- (c) an assignment by the Hungarian method over each query's first k structures (k 2, 5, 25), maximising the sum of
  the log posteriors; the assigned structure first, then the rest in order.

The choice rule, written before the reading: the simplest form (a) wins unless another beats it with an interval that
excludes zero. Paired against the vendor set, board-like MRR@25; 1,029 molecules (Enveda 168 and TIMS Bench 17 of folds
0 to 4, Public natural products' 844 never-seen molecules).

| form (number out of fold) | runs as datasets: every reference hidden | twins hidden | Public natural products in runs of 400: every reference hidden | twins hidden |
|---|---|---|---|---|
| (a) greedy (δ 0.5 in every fold) | +0.0005 [−0.0024, +0.0029] | +0.0019 [−0.0005, +0.0044] | +0.0001 [−0.0005, +0.0007] | +0.0003 [−0.0003, +0.0009] |
| (b) soft, one round (w 0.5) | −0.0016 [−0.0036, +0.0004] | +0.0007 [−0.0012, +0.0029] | −0.0002 [−0.0007, +0.0004] | +0.0000 [−0.0005, +0.0006] |
| (b) soft, two rounds (w 0.5) | −0.0016 [−0.0036, +0.0004] | +0.0007 [−0.0012, +0.0029] | −0.0002 [−0.0007, +0.0004] | +0.0000 [−0.0005, +0.0006] |
| (c) Hungarian (k 2) | −0.0049 [−0.0092, −0.0005] | +0.0000 [−0.0034, +0.0034] | −0.0008 [−0.0017, +0.0001] | −0.0004 [−0.0014, +0.0005] |

Every form loses more the harder it pushes: greedy with δ = ∞ loses 0.011 with every reference hidden (whole runs).
The out-of-fold δ is the grid's smallest value in every fold, so the best pass is close to no pass. On Enveda natural
products and TIMS Bench plant standards the greedy pass changes nothing: they have no conflict. Chosen: (a), δ = 0.5.

**The guard** (GNPS timsTOF stress, the never-seen sample of 150 PubChem-only and 147 annotated answers as one run of
297; its base is the first set's captured scores, the vendor set without npobt, since no vendor-set run of this dataset
exists): one conflicting pair, neither right; the pass changes no molecule.

## 3. The external check, read once

Greedy, δ = 0.5, each dataset one run, board-like (twins hidden). It moves no answer. On CASMI 2022 transfer it
resolves one of the 10 conflicting pairs (18 of the 20 queries stay in conflict, because their leads exceed 0.5), and
the query that lost the structure had its answer elsewhere. On CASMI 2017 both pairs stay.

| row | n | vendor set − default | pass − default | pass − vendor set |
|---|---:|---|---|---|
| CASMI 2022 transfer, key row (never seen, no reference spectrum left, annotated answer) | 172 | +0.0716 [+0.0387, +0.1054] | +0.0716 [+0.0387, +0.1054] | 0 (0 up, 0 down) |
| the same stratum, PubChem-only answers | 201 | +0.0516 [+0.0265, +0.0774] | +0.0516 [+0.0265, +0.0774] | 0 |
| the whole stratum | 373 | +0.0608 [+0.0400, +0.0825] | +0.0608 [+0.0400, +0.0825] | 0 |
| the whole dataset | 468 | +0.0512 [+0.0344, +0.0688] | +0.0512 [+0.0344, +0.0688] | 0 |
| CASMI 2017, the whole dataset | 164 | +0.0153 [−0.0071, +0.0389] | +0.0153 [−0.0071, +0.0389] | 0 |

The forecast by the repository's rule is the vendor set's own (0.428 to 0.450); the pass adds 0.000.

## 4. A run where the rule is false, and the cost

A run that holds a compound twice (the same spectra under two ids; a tenth of Enveda natural products' and TIMS Bench
plant standards' molecules entered twice): with δ = 0.5 no copy moves, because the copies' leads exceed 0.5 and a
library hit is never pushed. The hard form (δ = ∞) costs the copies 0.10 (twins hidden) to 0.22 (every reference
hidden) of reciprocal rank on average: one copy of each right pair loses its answer.

The pass takes 0.11 s over 3,331 molecules (0.01 s for 400) and needs no file. It was not wired into the stage, and
nothing ships.
