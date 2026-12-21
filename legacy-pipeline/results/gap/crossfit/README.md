# gap-crossfit: train the re-ranker on the timsTOF tier too (cross-fitted)

The gap round, 6 November 2026. Script: `rankers/gap_crossfit/crossfit.py`. Every number below is in
[crossfit.json](crossfit.json) (the table also in [screen.md](screen.md)); the brief is `build/lab/task.md`.

## Question

Does adding tier-1 dev lists (timsTOF, including the molecules with no other reference spectrum) to the trees'
training rows, cross-fitted so that no molecule is read by a model that trained on it, improve the dev groups, and
the test-like molecules (`refs == "0"`) in particular?

## Method (fixed in the brief before the run; one candidate, no tuning)

- **Molecules.** The 609 GLACIER-clean dev molecules that are would-be A (379) or would-be B (230); none is in the
  final slice. Five folds, seed 0, stratified by would-be tier and `refs == "0"` (per fold: 65 or 66 A with
  references, 10 or 11 A refs-0, 30 or 31 B with references, 15 or 16 B refs-0).
- **Fold k's model.** The quick screen's base training rows (tier 2: 996,532 plain rows of 699 molecules, 194,849
  regrouped rows of 682) plus, for the would-be A and B molecules outside fold k, all their rows of the tier-1
  ordinary table (five conditions) appended to the plain rows, and the would-be-B molecules' regrouped lists with
  resampled counts appended to the regrouped rows. The champion's 92 features, the same query weights (class 2 at 2,
  each class-1 condition at 0.25, regrouped lists at the recorded share), 720 rounds, 8 threads.
- **Reading.** Fold k's molecules through `labtools.evaluate.evaluate` (dev-v2-top300), fold k's model against the
  shared base model `build/quickscreen/base/model.json` (tier 2 only, the same rounds and threads), both on the base
  arm's tables. The five would-be-3 molecules with references (class1_refs only) are read with fold 0's model. The
  folds' per-molecule rows are concatenated and read as `rankers/quickscreen.py read` does. Intervals: paired
  bootstrap over molecules, 2,000 resamples, seed 0.
- **Checks before fitting** (`folds.checks` in the record): no tier-1 molecule id collides with a tier-2 id; no
  infinite value in the tier-1 frames; no fold-k molecule has a row in fold k's training frame (asserted per fold);
  no dev molecule shares its `molecule_key` with a tier-2 training molecule (0 of 609), and no two of the 609 share
  one; the tier-1 training values equal what the reader sees on the same rows (largest difference 0.0 over 360,948
  ordinary and 64,996 resampled rows, labels equal).

## Readings (cross-fitted minus base; dev-v2-top300, GLACIER-clean dev molecules)

| group | n | base | cross-fitted | delta [95 %] | better / worse | null control's delta |
|---|---|---|---|---|---|---|
| class1_refs | 485 | 0.9068 | 0.9359 | +0.0291 [+0.0171, +0.0409] | 45 / 6 | +0.0035 [-0.0022, +0.0101] |
| class2_A | 379 | 0.8364 | 0.8790 | +0.0426 [+0.0267, +0.0590] | 51 / 10 | +0.0050 [-0.0036, +0.0151] |
| class2_B | 230 | 0.7556 | 0.8338 | +0.0782 [+0.0549, +0.1032] | 46 / 0 | +0.0124 [-0.0035, +0.0283] |
| regrouped_kept | 230 | 0.5868 | 0.5760 | -0.0107 [-0.0348, +0.0133] | 36 / 31 | +0.0003 [-0.0118, +0.0124] |
| regrouped_resampled | 230 | 0.5602 | 0.5404 | -0.0197 [-0.0440, +0.0048] | 27 / 37 | +0.0025 [-0.0066, +0.0126] |
| class2_A_refs0 | 51 | 0.6505 | 0.7052 | +0.0546 [+0.0143, +0.1052] | 12 / 2 | +0.0040 [-0.0310, +0.0410] |
| class2_B_refs0 | 78 | 0.6157 | 0.6683 | +0.0526 [+0.0225, +0.0895] | 13 / 0 | +0.0151 [-0.0141, +0.0490] |
| regrouped_kept_refs0 | 78 | 0.4032 | 0.3673 | -0.0359 [-0.0831, +0.0066] | 12 / 15 | +0.0083 [-0.0051, +0.0275] |
| regrouped_resampled_refs0 | 78 | 0.3862 | 0.3375 | -0.0488 [-0.0918, -0.0109] | 10 / 15 | +0.0057 [-0.0006, +0.0144] |

- **Expected board delta** (regrouped term the mean of the two tables): +0.0175 [+0.0118, +0.0234] at p2B 0,
  +0.0159 [+0.0099, +0.0222] at 0.1, +0.0144 [+0.0074, +0.0219] at 0.2, +0.0129 [+0.0045, +0.0216] at 0.3.
- **Test-like board delta** (0.19 x class1_refs + 0.28 x class2_A refs-0 + 0.16 x regrouped refs-0):
  **+0.0141 [-0.0006, +0.0295]**; the null control (a random column at the same rounds,
  `build/quickscreen/null_random_r720`) reads +0.0029 [-0.0074, +0.0136] and moves a group by up to about 0.01.
- **Per fold** ([screen.md](screen.md)): class1_refs, class2_A and class2_B are positive in all five folds
  (+0.013 to +0.051, +0.027 to +0.049, +0.061 to +0.098); regrouped_resampled is negative in all five (-0.011 to
  -0.032); regrouped_kept in three of five.
- The base arm's MRRs over the concatenated folds equal the null control's base column in every group
  (`base_mrr_equals_null_controls_base`), so the reading is on the quick screen's molecules.
- **What each fold trained on** (`fits`): 1,715,902 to 1,720,347 plain rows of 1,186 or 1,187 molecules (699 tier 2
  plus 487 or 488 tier 1; 719,370 to 723,815 tier-1 rows) and 246,306 to 247,245 regrouped rows of 856 to 860
  molecules (682 tier 2 plus 174 to 178 tier 1; 51,457 to 52,396 tier-1 rows). 10 of the 230 would-be-B molecules
  have no row in the resampled table (220 do), so they give no regrouped training rows.

## What it means

The result is mixed. The gains are far outside the null's noise. The regrouped losses are smaller: only the refs-0
resampled one has an interval that excludes zero, though resampled is negative in all five folds.

- Lists whose answer is shown as a library molecule gain clearly: class 1 +0.029, class 2 would-be A +0.043 (refs-0:
  +0.055 [+0.014, +0.105], n 51). These carry the board estimate: about +0.014 at p2B 0.2.
- The regrouped would-be-B lists, the test-like form of a PubChem-only answer, fall: -0.011 (kept) and -0.020
  (resampled) over all 230, and -0.036 and -0.049 [-0.092, -0.011] on the 78 refs-0 molecules. The ordinary
  class2_B gain (+0.078, 46 better and none worse) is the flattered form of the same molecules: the ordinary table
  shows their answer as a tier-A library molecule (looked at once on the training frames, not in the record), which
  the hidden test never does. Do not count it.
- Two facts from the fit records ([supplement.json](supplement.json), nothing fitted) say why this is plausible, not
  proven. (1) The design diluted the regrouped objective: tier 2 has a regrouped list for 682 of 699 molecules, tier 1
  only for would-be-B molecules, so the regrouped lists' share of the class-2 weight fell from 0.196 (base) to 0.153
  (every fold). (2) The trees moved gain towards S4's order (`s4_rank` 0.514 to 0.580, `order_score` 0.057 to 0.083)
  and `poolstruct_np` (0.007 to 0.016), away from `analogue_rank` (0.081 to 0.056), `pop_pmid` (0.052 to 0.035) and
  `ranker_score` (0.041 to 0.028). Trusting S4's order more helps a library answer and hurts an answer regrouped
  into tier B.
- For the gap: the cross-fit estimates roughly +0.014 on the board for a final model trained on tier 2 plus all dev
  molecules, a tenth of the 0.133 to the leader, and below the board's 0.03 noise floor. It does not explain the
  gap, and as designed it moves the PubChem-only answers the wrong way.

## Limits and what was not checked

- One candidate, as the brief fixed it. Whether restoring the regrouped share removes the regrouped loss was not
  run.
- Rounds were fixed at 720, the base arm's choice for tier-2 rows only; with about 65 % more rows the best rounds
  may differ. The champion's full procedure (`labtools.stages.stack_fit`, rounds selected) was not run.
- The five fits ran at the same time on the 8 CPUs (8 threads each, `OMP_WAIT_POLICY=passive`, 355 to 357 s each);
  the base arm was fitted alone. Scheduling should not change XGBoost's arithmetic at a fixed thread count, but no
  fold was refitted alone to confirm it.
- Instrument (timsTOF) and the dev answers' own distribution are not separated: dev answers are library molecules,
  so part of the ordinary gain may be a prior that the hidden test does not share. The refs-0 groups are small
  (n 51 and 78).
- Tier-2 rows carry frag2's full-table values (the quick screen's rule); how frag2's tier-1 values relate to its
  fitting rows was not examined as a cause.
- No judge, no final slice, no serving path, no Kaggle run.

## Recommendation

**Follow up; do not adopt as designed.** One candidate: the same cross-fit with the regrouped objective kept at its
recorded share on the added rows, preferably by giving the tier-1 would-be-A molecules regrouped lists with
resampled counts as tier 2 has (the weaker form: scale the regrouped queries' weight so that they hold 0.2 of the
class-2 weight). Adopt only if regrouped_resampled is no longer negative while class1_refs and class2_A keep their
gains; the reading to beat is the test-like board delta +0.014 [-0.001, +0.030]. A final model would then train on
tier 2 plus all 609 dev molecules: it has no dev reading of its own (this cross-fit is its estimate), so it needs
the champion's full fit procedure, the serving checks, and its one final-slice read as the only independent number.

## Files

| file | what |
|---|---|
| [crossfit.json](crossfit.json) | the readings, per-fold deltas, the null control quoted, the folds' checks and the five fit records |
| [screen.md](screen.md) | the table above with the per-fold table |
| [supplement.json](supplement.json) | regrouped weight shares and gain shares, base against folds |
| [folds.json](folds.json) | the fold of each molecule, strata, row counts, checks |

Reproduce: `prep`, five `fold K` processes, `report`, `supplement` (the script's docstring), with
`MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec`; models and evaluations are in `build/gap_crossfit/` (not committed).
