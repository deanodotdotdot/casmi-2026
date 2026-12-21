# gap-transfer: does training the trees on gnps timsTOF lists transfer to the Enveda natural products?

The gap round, 6 November 2026. Script: `rankers/gap_transfer/transfer.py`. Every number below is in
[transfer.json](transfer.json) (the table also in [screen_np.md](screen_np.md)); the brief is `build/lab/task.md`.

## Question

Do trees fitted on tier 2 plus the gnps-slice tier-1 dev lists read better on the Enveda natural-product slice
(`np`, 171 dev molecules; `tb`, 17, separately) than trees fitted on tier 2 alone? A transfer test without
cross-fitting: no `np` or `tb` molecule is in either arm's training rows.

## Method (fixed in the brief before the run; one candidate, no tuning)

- **base_ng**: `rankers/quickscreen.py fit --rounds 720 --drop glacier_*` (tier 2: 996,532 plain rows of 699
  molecules, 194,849 regrouped rows of 682; the champion's other 85 columns, 8 threads).
- **gnps_ng**: the same rows plus all 948 gnps-slice dev molecules that are would-be A (706) or B (242),
  GLACIER-clean or not: their 1,408,893 rows of the tier-1 ordinary table (five conditions) appended to the plain
  rows, and the would-be-B molecules' regrouped lists with resampled counts (68,487 rows of 232 molecules; 10 have
  none) appended to the regrouped rows, as `gap-crossfit` builds them, without folds. The recipe's weights, not
  rescaled; 720 rounds, 8 threads.
- **Reading.** `rankers/quickscreen.py read` cannot read this set: `labtools.evaluate.evaluate` raises "empty
  required group" when no molecule is would-be B, and all 188 are would-be A (read from the code; the tool was not
  run on this set). So the brief's fallback: both models through `labtools.evaluate.score_frame` on the suite's
  ordinary table, as `evaluate` does for class1_refs and class2_A. Paired bootstrap over molecules, 2,000 resamples,
  seed 0.
- **Checks** (`fits`, `reader` in the record): no `np` or `tb` molecule has a row in either arm's training frame
  (asserted); none shares its `molecule_key` with a tier-2 training molecule or with an added gnps molecule (0 and
  0); no final-slice molecule is loaded; tier 2 fitted through this script gives base_ng's 720 trees exactly
  (`fit --check`), so the arms differ only in their rows; the reader reproduces the quick screen's recorded ranks of
  the champion-recipe base model on the 15 GLACIER-clean `np` and `tb` molecules in both groups.

## Readings (gnps_ng minus base_ng; MRR@25; no molecule in training)

| group, slice | n | base_ng | gnps_ng | delta [95 %] | better / worse | rank 1: base, candidate |
|---|---|---|---|---|---|---|
| class1_refs, np | 171 | 0.8775 | 0.9288 | **+0.0513 [+0.0300, +0.0777]** | 26 / 1 | 138, 151 |
| class2_A, np | 171 | 0.8781 | 0.8939 | **+0.0158 [-0.0058, +0.0380]** | 16 / 7 | 139, 142 |
| class1_refs, tb | 17 | 0.8529 | 0.9412 | +0.0882 [-0.0294, +0.2157] | 4 / 1 | 13, 15 |
| class2_A, tb | 17 | 0.8578 | 0.9314 | +0.0735 [+0.0000, +0.1716] | 3 / 0 | 13, 15 |

Beside it, on the GLACIER-clean dev set (almost all gnps; arms with GLACIER's columns):

| | n | delta [95 %] | better / worse |
|---|---|---|---|
| gap-crossfit class1_refs | 485 | +0.0291 [+0.0171, +0.0409] | 45 / 6 |
| gap-crossfit class2_A | 379 | +0.0426 [+0.0267, +0.0590] | 51 / 10 |
| null control class1_refs (a random column) | 485 | +0.0035 [-0.0022, +0.0101] | 19 / 9 |
| null control class2_A | 379 | +0.0050 [-0.0036, +0.0151] | 23 / 15 |

## Answer

**The gain transfers to the natural-product slice for class 1, and is not established for class 2 would-be A; it
does not reverse.**

- Class 1 (the answer has library spectra): +0.051 on `np`, 26 molecules better and 1 worse, larger than the
  cross-fit's +0.029 and far outside the null's noise. This part is not the gnps slice's own habits.
- Class 2 would-be A: +0.016 on `np` with an interval that includes zero (16 better, 7 worse), about a third of the
  cross-fit's +0.043 on the gnps-heavy set. That is compatible with part of the cross-fitted class-2 gain being
  specific to the gnps slice, and with a real smaller gain; this reading cannot tell the two apart.
- `tb` agrees in sign in both groups, with n 17 and intervals that reach zero.
- With the board's shares, the two terms read on `np` give 0.19 x 0.0513 + 0.28 x 0.0158 = +0.014 (arithmetic on
  the table, no interval), against the cross-fit's +0.0175 for the same two terms: again far below the 0.133 gap to
  the leader and below the board's 0.03 noise floor.
- The fit records show the same shift as gap-crossfit, larger: the regrouped lists' share of the class-2 weight
  fell from 0.196 to 0.122, and gain moved towards S4's order (`s4_rank` 0.532 to 0.631, `order_score` 0.071 to
  0.104) and `poolstruct_np` (0.008 to 0.022), away from `analogue_rank` (0.075 to 0.052), `pop_pmid` (0.045 to
  0.030) and `ranker_score` (0.024 to 0.008).

## Limits and what was not checked

- **GLACIER-free arms.** The champion has GLACIER's seven columns; the size of the gain with them was not read.
- **The natural-product examples are popular, heavily referenced molecules** (none of the 188 has `refs == "0"`;
  base class2_A reads 0.878 here against 0.64 on the refs-0 molecules), while the hidden test's class 2 has no
  public spectra. The transfer is shown for well-documented natural products only.
- **No natural-product would-be-B molecule exists**, so the cross-fit's loss on regrouped lists (-0.02 to -0.05 on
  refs-0 molecules), the test-like form of a PubChem-only answer, cannot be read for transfer; the weight and gain
  shifts above point the same way as in gap-crossfit, more strongly.
- The null control is a random column on the GLACIER-clean set (n 485 and 379), not a control for added rows or
  for n 171; one fit per arm, one seed; rounds fixed at 720 for 2.2 times the rows.
- No judge, no final slice, no serving path, no Kaggle run.

## Recommendation

**Train on the timsTOF tier in the final model only together with gap-crossfit's fix of the regrouped share;
follow up, do not adopt on this evidence alone.** This experiment removes one objection (the class-1 gain is
real on natural products that the trees never saw) and weakens the class-2 estimate (expect about a third of
the cross-fitted would-be-A gain on natural products, not yet distinguishable from zero). The decision still rests
on whether the regrouped loss disappears when tier-1 would-be-A molecules get regrouped lists, which only the
gnps-slice cross-fit can read.

## Files

| file | what |
|---|---|
| [transfer.json](transfer.json) | the readings, gap-crossfit's and the null control's rows quoted with hashes, the reader's rank check, both fit records, the fit-procedure check |
| [screen_np.md](screen_np.md) | the tables above as the script printed them |
| [fit_gnps_ng.json](fit_gnps_ng.json), [fit_base_ng.json](fit_base_ng.json) | the two fit records (rows, molecules, checks, gain shares) |

Reproduce with `MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec`: the base_ng command above, then `transfer.py fit`,
`fit --check`, `read`, `report`. Models and per-molecule rows are in `build/quickscreen/{base_ng,gnps_ng}` and
`build/gap_transfer/` (not committed). Wall-clock: fits 53 s (base_ng) and 140 s (gnps_ng), read 20 s.
`git_commit` in transfer.json is the base revision `a9fe941`: the script ran uncommitted and was committed unchanged
afterwards (`ddae1ab`).
