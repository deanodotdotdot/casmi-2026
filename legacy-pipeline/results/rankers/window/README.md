# The precursor mass: its one-sided error, a wider window, a calibration and the sodium weight (7 November 2026)

The experiments the user asked for on the patterns of [results/public_compare/README.md](../../public_compare/README.md).
Branch `lab/window`; the arms are tables of the champion's recipe rebuilt with one change each
(`benchmark/rerank_features.py --window-*`, `--calibration`, `--adduct-weight`, with a table tag; `rankers/window/pipeline.sh`),
read with P's trees (`predict/rerank_model_combined3_regroup_top300_poolstruct.json`, fitted on tier 2 only, so out of
sample on the dev molecules) and paired molecule by molecule with P over the champion's tables (its evaluation record;
`rankers/window/read.py`). Only the plain tier-1 table is rebuilt (classes 1 and 2 of the 609 GLACIER-clean would-be A
and B dev molecules): the regrouped tables need `build/merge/windows_t1_AB.parquet`, which the remote does not hold, so
the regrouped readings and the board delta's p2B terms are missing here; the board delta below is its p2B 0 term
(0.19 class 1 + 0.28 would-be A). Serving is unchanged: every new parameter is off by default
(`tests/test_window.py`: the default windows and masses are the ones of before).

## The diagnosis

**The consensus precursor mass reads high.** Over the 609 dev molecules, (the median neutral mass of the molecule's
spectra − the answer's exact mass) / exact mass is positive for 536, median +1.67 ppm, 95th percentile +4.7, 99th
+12.6 ([per_molecule.csv](../../public_compare/per_molecule.csv), `ppm_consensus`). 35 molecules are beyond 5 ppm and
16 beyond 10; P's class-2 MRR is 0.58 on the 19 at 5 to 10 ppm and 0 on the 16 beyond (their answers are outside the
5 ppm window and the 10 ppm fill, so never candidates). The tier-2 training molecules have no such bias (median
−0.00 ppm, 48 % positive, mixed Orbitrap and QTOF sources; `build/rankers/window/consensus_t2.csv`), so the trees'
`mass_error_ppm` was learned on data where the answer sits at 0 ppm and is read on data where it sits at +1.7.

**It is the instrument's, and the test spectra share it** (`rankers/window/calibration.py`, [calibration.json](calibration.json);
the test check: a scratch script over `data/competition/test.parquet` and the library, `build/rankers/window/test_bias.json`):

| spectra | molecules | median ppm | 5th to 95th percentile | positive | beyond 5 ppm |
|---|---:|---:|---|---:|---:|
| the library's timsTOF rows (Kaggle's training library, enveda-180), one value per molecule | 182,941 | +1.72 | −0.24 to +3.44 | 93 % | 0 |
| the competition's test spectra, against their library twins' structures (every test molecule has a twin at cosine ≥ 0.998) | 400 | +2.09 | +0.40 to +3.47 | 390 of 400 | 0 |
| the 609 dev molecules (GNPS ToF rows) | 609 | +1.67 | −1.0 to +3.8 (within 5 ppm) | 536 of 609 | 35 |
| tier 2 | 3,172 | −0.00 | −3.5 to +2.2 | 48 % | 6 % |

The margin falls with m/z (enveda-180, [M+H]+: +2.6 ppm below 250, +2.2 at 300 to 350, +1.8 at 450 to 500, +1.0 above
500) and differs by adduct ([M+H]+ +2.2, [M+NH4]+ +1.4, [M+Na]+ +1.0, [M−H]− +0.8, dimers under 0.8); the test set's
+2.09 matches the [M+H]+ curve at its masses. Two things follow. The tail beyond 5 ppm is the dev set's (its GNPS ToF
rows: 6.9 % beyond 5 ppm in the library) and absent from the test spectra, so recovering it cannot pay on the board.
The +2 ppm bias is the test set's as much as the dev set's, so a calibration of timsTOF precursors by the library's
own curve (per adduct and m/z band, `rankers/window/calibration_timstof.json`) centres both: the residual is +0.06 ppm
(5th to 95th percentile −1.5 to +1.4) on the test spectra, −0.10 on the 609 (`build/rankers/window/calibration_residuals.json`).

## Arm 1: a wider, shifted window (`wasym`; [read_wasym.md](read_wasym.md))

Every window drawn around the mass times (1 − 7.5 ppm) with a half-width of 12.5 ppm, so spanning −20 to +5 ppm of
the mass (tier A, tier B and the fill alike; `--window-shift-ppm -7.5 --window-ppm 12.5 --window-ppm-a 12.5 --fill-ppm 12.5`).
Windows grow from 3,144 to 7,920 candidates (median); 2.2 million tier-B structures fingerprinted (4.5 minutes on 24
processes); the answer enters the table for 596 of 609 class-2 molecules instead of 588. P's trees, which never saw
a candidate beyond 10 ppm, read:

| group | n | P | arm | arm − P [95 %] | recovered / lost |
|---|---:|---:|---:|---|---|
| class1_refs | 480 | 0.9169 | 0.9156 | −0.0012 [−0.0107, +0.0081] | 0 / 1 |
| class2_A | 379 | 0.8470 | 0.8407 | −0.0062 [−0.0194, +0.0064] | 6 / 3 |
| class2_B | 230 | 0.7567 | 0.7640 | +0.0073 [−0.0161, +0.0318] | 8 / 2 |
| refs "0" would-be A / B | 51 / 78 | 0.642 / 0.615 | 0.679 / 0.651 | +0.036 / +0.037, both intervals through zero | |

By the consensus error: the 16 beyond 10 ppm go from 0 to 0.49 and 0.45 (would-be A and B); the 19 at 5 to 10 ppm fall
(−0.14 and −0.23: the answer, at the window's edge before, now has the whole wider window above it); the molecules
within 5 ppm, the test's population, lose 0.005 to 0.024 per band in would-be A and move ±0.02 in B. Board delta at
p2B 0: **−0.002 [−0.007, +0.003]**. The wider window pays only on the dev set's tail, which the test spectra do not
have, and costs the rest. Not a candidate; a refit on wider tier-2 tables would teach the trees the far candidates,
but there is nothing on the test for it to find.

## Arm 2: the precursor calibration (`wcal`; [read_wcal.md](read_wcal.md))

Every timsTOF spectrum's measured precursor m/z corrected by the library curve of its adduct and m/z band
(`rankers/window/calibration_timstof.json`; `--calibration`) before the consensus mass, so the windows (5 ppm tier B,
10 ppm tier A, the 10 ppm fill, unchanged) are drawn around a mass that sits at −0.10 ppm of the answer (median over
the 609) instead of +1.67, and `mass_error_ppm` reads what it read in training. Windows barely change (median 2,823
candidates against 3,144; 7,531 new tier-B fingerprints); the answer enters the table for 594 class-2 molecules
instead of 588 (the shift reaches some of the 10 to 20 ppm tail: 8 recovered, 1 lost).

| group | n | P | arm | arm − P [95 %] | better / worse |
|---|---:|---:|---:|---|---|
| class1_refs | 480 | 0.9169 | 0.9179 | +0.0011 [−0.0039, +0.0065] | 7 / 12 |
| class2_A | 379 | 0.8470 | 0.8452 | −0.0017 [−0.0094, +0.0071] | 11 / 20 |
| class2_B | 230 | 0.7567 | 0.7675 | +0.0108 [−0.0076, +0.0306] | 13 / 10 |
| refs "0" would-be A / B | 51 / 78 | 0.642 / 0.615 | 0.653 / 0.653 | +0.011 [−0.004, +0.033] / +0.038 [−0.015, +0.091] | 4 / 3 and 9 / 4 |

By the consensus error, the molecules within 5 ppm move by under 0.01 per band in both directions (would-be A
−0.008 and −0.009 in the two bands nearest zero, where the correction overshoots the dev set's smaller bias; B +0.007
to −0.007); the gains are the 16 beyond 10 ppm (0 to 0.25 and 0.30). Board delta at p2B 0: **−0.0003 [−0.0029,
+0.0028]**: a null. P's trees do not penalise an answer at +2 ppm enough for its removal to show, and recentring a
5 ppm window by 2 ppm exchanges few candidates. The calibration is right about the instrument (the test spectra's
residual would be +0.06 ppm instead of +2.09) but has nothing to collect on dev; it costs nothing either. Not a
candidate on this evidence; it would be worth one more look only with trees refitted on calibrated tier-1 rows (the
champion's recipe) and read by cross-fit, where a signed, centred mass error could be learned.

## Arm 3: the [M+Na]+ weight (`wna`; [read_wna.md](read_wna.md))

The merge's adduct-weighted mean (step 5) with the [M+Na]+ weight 0.6 instead of 0.2 (`--adduct-weight "[M+Na]+=0.6"`),
on the pattern that the public notebook ties us on the 176 molecules with an [M+Na]+ spectrum and trails by 0.11 on
the rest. Windows unchanged (median 2,962), the answer in the table for the same molecules.

| group | n | P | arm | arm − P [95 %] | better / worse |
|---|---:|---:|---:|---|---|
| class1_refs | 480 | 0.9169 | 0.9174 | +0.0006 [−0.0036, +0.0042] | 2 / 2 |
| class2_A | 379 | 0.8470 | 0.8464 | −0.0005 [−0.0046, +0.0034] | 2 / 2 |
| class2_B | 230 | 0.7567 | 0.7535 | −0.0033 [−0.0134, +0.0054] | 3 / 5 |

Only the molecules with an [M+Na]+ spectrum can move, and they barely do: would-be A −0.002 (92 molecules, 2 better
and 2 worse), would-be B −0.009 (84; 3 and 5), class 1 +0.002 (162; 2 and 2). Board delta at p2B 0: **−0.0000
[−0.0013, +0.0013]**. The combine's weight is not what the tie on sodium-bearing molecules is about: the S4 order
hardly changes with it, and P's trees see the per-spectrum evidence through other columns (`ranker_max`, `ranker_min`,
`glacier_na_cos`). Not a candidate.

## What the three arms say

- **The precursor mass of timsTOF spectra reads high by about 2 ppm, on the test set as on dev**, and the tail beyond
  5 ppm is the dev set's alone. That is the one durable finding: a 5 ppm window around the measured mass is in fact
  a window from −7 to +3 ppm around the truth on the test set, and the trees were taught `mass_error_ppm` on tier-2
  rows whose answers sit at 0.
- **None of the three table-level changes moves P's dev reading** (board terms −0.002, −0.0003 and −0.0000, every
  interval through zero): the wider window trades the dev-only tail against the test's population; the calibration
  is right about the instrument but has nothing to collect with trees that do not penalise +2 ppm; the sodium weight
  changes nothing. No candidate for the champion's procedure comes out of this round.
- **What was not run.** The regrouped readings (the tables need `windows_t1_AB.parquet`, absent on the remote), a
  refit of the trees on calibrated rows (the only way the calibration could pay, and the one condition under which
  to revisit it), and anything on the same-formula isomer flips, which the comparison found to be the bulk of the
  difference and which no window or weight reaches.
