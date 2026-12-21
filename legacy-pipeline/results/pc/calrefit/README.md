# pc-calrefit: the precursor calibration with refitted trees, cross-fitted (7 November 2026)

The public-comparison round (brief: `build/lab/task.md`). Script `rankers/pc_calrefit/calrefit.py` (procedure check
`control.py`). Every number below is in [calrefit.json](calrefit.json); the tables are [screen.md](screen.md), the
per-molecule pairs [per_molecule.csv](per_molecule.csv), the decision recorded before the read [candidate.md](candidate.md).

## Question

The timsTOF precursor reads about +2 ppm high on dev and test; tier 2 sits near 0. The library-curve calibration
(`rerank_t1_top300_wcal`) was null when read with P's trees, which never saw calibrated rows
([window record](../../rankers/window/README.md)). With the tier-1 training rows calibrated as well, does the champion's
recipe, cross-fitted, read higher than the same recipe on uncalibrated rows (gap-crossfit2), most on would-be A?

## Method

- gap-crossfit2's recipe and folds unchanged (five folds, seed 0, `Reweighted` at the 0.2 share, 720 rounds,
  8 threads, 92 features), fitted one after another. **One change:** the tier-1 class1 and class2 rows of the 609
  molecules are the calibrated table's (joined with the four scorers' `scores_t1_top300_wcal`), for training
  (out-of-fold molecules) and for reading (each fold's molecules).
- Not calibrated (no calibrated tables exist): the tier-1 class1_k1/k3/k10 training rows (kept from the bundle so that
  the queries and weights stay the recipe's; the calibrated rows carry 2.25 of each tier-1 molecule's 3.0 plain
  weight) and the regrouped tier-1 training lists. The regrouped groups are **not read**, so the board deltas are
  partial (class 1 and would-be A terms only).
- Checks (all asserted): folds, fold reading ids and frame row counts equal crossfit2's; every fold's queries and
  query weights equal crossfit2's; no molecule is read by a model that trained on it; the reader reproduces crossfit2's
  own fold readings from its models with 0 rank mismatches on 1,094 group rows; this script's fit over crossfit2's own
  frames reproduces crossfit2's fold-0 model (720 of 720 trees identical, `procedure_check`). The arms therefore differ
  by the calibrated rows only.
- Base: crossfit2's fold readings, paired per molecule. The five would-be-3 molecules crossfit2 reads in class1_refs are
  not in the calibrated table (480 of 485 paired). Bootstrap over molecules, 2,000 resamples, seed 0.

## Readings (calrefit − crossfit2; reseed floor 0.017 per group, 0.032 per refs-0 subset)

| group | n | crossfit2 | calrefit | delta [95 %] | better / worse | answers recovered / lost |
|---|---:|---:|---:|---|---|---|
| class1_refs | 480 | 0.9375 | 0.9340 | −0.0035 [−0.0116, +0.0048] | 11 / 14 | 0 / 0 |
| class2_A | 379 | 0.8787 | 0.8755 | −0.0033 [−0.0145, +0.0088] | 15 / 22 | 2 / 0 |
| class2_B | 230 | 0.8168 | 0.8363 | +0.0195 [−0.0008, +0.0392] | 20 / 6 | 6 / 1 |
| class2_A_refs0 | 51 | 0.7155 | 0.7180 | +0.0025 [−0.0252, +0.0309] | 4 / 6 | 1 / 0 |
| class2_B_refs0 | 78 | 0.6616 | 0.6920 | +0.0305 [−0.0144, +0.0763] | 10 / 1 | 6 / 1 |

Partial board delta (0.19 class1_refs + 0.28 class2_A): −0.0016 [−0.0050, +0.0021]; with class2_A refs 0:
+0.0000 [−0.0084, +0.0080]; over the molecules within 5 ppm: −0.0028 [−0.0062, +0.0003].

**By the consensus precursor error** (`ppm_consensus`, results/public_compare/per_molecule.csv):

| group | within 2 ppm | 2 to 5 ppm | beyond 5 ppm | within 5 ppm (the test's range) |
|---|---|---|---|---|
| class1_refs | −0.0107 [−0.0231, −0.0001] (284) | +0.0071 [−0.0007, +0.0189] (190) | +0.0021 (6) | −0.0036 [−0.0121, +0.0042] (474) |
| class2_A | −0.0075 [−0.0207, +0.0053] (218) | −0.0079 [−0.0240, +0.0056] (146) | +0.1034 [+0.0002, +0.2699] (15) | −0.0077 [−0.0180, +0.0022] (364) |
| class2_B | +0.0118 [−0.0007, +0.0274] (125) | +0.0106 [−0.0151, +0.0378] (85) | +0.1052 [−0.0718, +0.2917] (20) | +0.0113 [−0.0012, +0.0248] (210) |

- **Per fold:** class2_B is positive in all five folds (+0.011 to +0.030); class1_refs and class2_A change sign
  between folds (−0.016 to +0.013).
- **The answers recovered and lost** (nine) are, all but one, molecules beyond 5 ppm, seven of them beyond 10 ppm
  (per_molecule.csv): the calibrated window reaches answers in the dev set's own tail (class2_A 2 recovered, both
  beyond 10 ppm; class2_B 6 recovered, five beyond 10 ppm and one moving from beyond 25 to rank 12 at −1.3 ppm, and
  1 lost at −9.5 ppm, all refs 0).
  P's trees over the same table recovered the same kind (218 → 222 class-2_B answers in the table; window record).
- **mass_error_ppm** is an absolute error (non-negative in every frame; the answers' median equals their absolute
  median). The answers' class-2 median is 0.131 on tier 2, 1.776 in the bundle's tier-1 rows and 0.798 calibrated.
  Its gain share is 0.0018 to 0.0022 in the calibrated folds; in crossfit2 it is below its 25th share (0.0028 to
  0.0030) in folds 0 to 3 and 0.0026 in fold 4. Split counts: 137 to 148 per fold calibrated (1.4 to 1.5 % of splits)
  against 162 to 187 in crossfit2 (1.65 to 1.89 %) and 107 in the tier-2-only base arm (1.12 %). The refit uses the
  column slightly less, not differently; the other leading columns' shares are unchanged (`gain_share_named`).

## What it means

A null on the test-like population. Within 5 ppm, the range of every test spectrum, would-be A is −0.008 and B +0.011,
both inside the reseed floor, and the partial board delta is −0.003 [−0.006, +0.000]. The hypothesis's prediction
(most gain on would-be A) is not met: A is −0.003 overall. The B gain (+0.020, at the floor, its interval touching 0)
is carried by the dev set's tail beyond 5 ppm, where the shifted window brings answers into the table; the test
spectra have no such tail. With an unsigned `mass_error_ppm`, the calibration can only shrink the answer's error,
not centre a signed one, and trees refitted on the shrunken error read no differently.

## Limits

The regrouped groups are not read (no calibrated regrouped tables), so the board delta lacks its p2B term; the
class1_k* training conditions and the regrouped training lists stay uncalibrated (75 % of the tier-1 plain weight is
calibrated); one seed; dev answers are library molecules.

## Recommendation

Drop. The precursor calibration has now been read with P's trees and with refitted cross-fitted trees, with no gain
inside 5 ppm in either. Revisit only with a signed mass-error column (computed from the calibrated precursor) or if
test spectra are found beyond 5 ppm.
