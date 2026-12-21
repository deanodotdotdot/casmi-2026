# gap2-npfit: are natural-product training lists worth more to natural products than gnps lists?

The second gap round, 6 November 2026. Script: `rankers/gap2_npfit/npfit.py`. Every number below is in
[npfit.json](npfit.json) (the tables also in [screen.md](screen.md)); the brief is `build/lab/task.md`.

## Question

With GLACIER-free arms, do trees fitted on tier 2 plus the gnps dev lists plus natural-product dev lists read better
on held-out natural-product molecules than trees fitted on tier 2 plus the gnps dev lists alone?

## Method (fixed in the brief before the run; one candidate, no tuning)

Every fit: the champion's 85 columns without GLACIER's seven, 720 rounds, 8 threads, seed 0, the regrouped lists at
0.2 of the class-2 weight (`rankers.gap_crossfit2.crossfit2.Reweighted`).

- **Arm G** (one fit): tier 2 (699 molecules) plus the 948 gnps-slice dev molecules that are would-be A (706) or B
  (242), the frames of gap-transfer's `gnps_ng`: 2,405,425 plain rows, 263,336 regrouped rows of 914 lists.
- **Arm N** (five fits, cross-fitted): arm G's rows plus all rows of the ordinary table (five conditions) of the
  `np` and `tb` dev molecules outside the fold (150 or 151 molecules, about 221,000 rows). Five folds over the 188
  molecules, seed 0, stratified by slice (34 or 35 `np` and 3 or 4 `tb` per fold). No `np` or `tb` molecule is
  would-be B, so arm N adds no regrouped list; the regrouped query weight rises from 0.901 to 0.983 to hold the share.
- **Reading**: each molecule's class-1 and class-2 lists by arm G's model and by its own fold's arm-N model,
  `labtools.evaluate.score_frame` on the suite's ordinary table as gap-transfer's read. Paired N minus G over
  molecules, bootstrap 2,000, seed 0.
- **Checks, all passed**: no molecule is read by a model with its rows in training (asserted in every fit and again
  at the read from the fit records); no `np` or `tb` molecule shares its `molecule_key` with a tier-2 or gnps
  training molecule or with another of the 188 (0, 0, 0); no final-slice molecule in any frame; arm G's rows at the
  recipe's weight (`G_recipe`) give gap-transfer's `gnps_ng` trees exactly (720 of 720), and its ranks and the
  tier-2-only `base_ng`'s equal gap-transfer's recorded ranks on all 188 molecules in both groups; the reader
  reproduces the quick screen's recorded ranks on the 15 GLACIER-clean `np` and `tb` molecules.

## Readings (MRR@25; no molecule read by a model that trained on it)

| group, slice | n | arm G | arm N | **N minus G [95 %]** | better / worse | rank 1: G, N | G minus tier 2 only (same weighting) | gap-transfer: gnps over tier 2 (recipe's weight) |
|---|---|---|---|---|---|---|---|---|
| class 1 with references, np | 171 | 0.9273 | 0.9387 | **+0.0114 [+0.0016, +0.0244]** | 7 / 1 | 152, 155 | +0.0499 [+0.0259, +0.0767] | +0.0513 [+0.0300, +0.0777] |
| class 2 would-be A, np | 171 | 0.8821 | 0.9041 | **+0.0220 [+0.0078, +0.0380]** | 10 / 2 | 139, 146 | +0.0040 [-0.0181, +0.0254] | +0.0158 [-0.0058, +0.0380] |
| class 1 with references, tb | 17 | 0.9412 | 0.9706 | +0.0294 [+0.0000, +0.0882] | 1 / 0 | 15, 16 | +0.0882 [-0.0294, +0.2157] | +0.0882 [-0.0294, +0.2157] |
| class 2 would-be A, tb | 17 | 0.9608 | 0.9706 | +0.0098 [+0.0000, +0.0294] | 1 / 0 | 16, 16 | +0.1029 [+0.0098, +0.2059] | +0.0735 [+0.0000, +0.1716] |

The board's two ordinary terms on `np` (0.19 x class 1 + 0.28 x class 2 would-be A, the same 171 molecules
resampled together; there is no regrouped term because no `np` molecule is would-be B):

| comparison | delta [95 %] |
|---|---|
| **N minus G** (what the in-domain lists add) | **+0.0083 [+0.0039, +0.0135]** |
| G minus tier 2 only (what the gnps lists add, same weighting) | +0.0106 [+0.0027, +0.0194] |
| N minus tier 2 only | +0.0189 [+0.0112, +0.0282] |

Per fold on `np`, N minus G is positive in all five folds in both groups (class 1 +0.005 to +0.017, class 2 +0.014
to +0.033; n 34 or 35).

**Beside the noise floor** (`results/gap/bag/README.md`: a reseed moves a dev group by up to 0.017, the expected
board delta by 0.0013, the test-like board delta by 0.003; measured on the GLACIER-clean groups, n 230 to 485, not on
these). Class 2 on `np` (+0.022) is beyond the group floor; class 1 on `np` (+0.011) is inside it; the two-term
board delta (+0.0083) is six times the board floor. The differences rest on few molecules: 8 of 171 change in
class 1 and 12 of 171 in class 2. `tb` agrees in sign with one molecule changing in each group.

## Answer

**Yes, a little: on held-out natural products, about 150 natural-product training molecules add +0.011 (class 1)
and +0.022 (class 2 would-be A) on top of 948 gnps molecules, +0.008 on the board's two ordinary terms, about as
much again as the gnps lists themselves gave at this weighting (+0.011).** Per training molecule that is roughly
five times a gnps molecule's worth, and the class-2 part is the part gnps lists barely moved.

A side reading, not the question: holding the regrouped share at 0.2 (arm G) instead of the recipe's weight
(`G_recipe`, share 0.122) costs class 2 would-be A on `np` -0.0118 [-0.0227, -0.0030] (1 better, 8 worse) and
-0.0036 [-0.0083, +0.0000] on the two terms; the reweighting was adopted for the regrouped lists, which this slice
cannot read.

## Limits and what was not checked

- **GLACIER-free arms.** The real model has GLACIER's seven columns; the gain with them was not read.
- **Popular, heavily referenced molecules.** None of the 188 has `refs == "0"`; the hidden test's class 2 has no
  public spectra. What arm N learns may be this slice's habit (a well-documented answer), which is the opposite of a
  PubChem-only answer. No natural-product would-be-B molecule exists, so the regrouped (test-like) side of the
  trade cannot be read here at all. The gain shares barely move between G and N (`gain_share` in the record).
- **188 molecules, one seed, about ten molecules carry each difference.** The noise floor was measured on other,
  larger groups; a reseed at n 171 was not measured.
- **Cross-fitting guards molecules, not families.** No structure is shared across folds, but close analogues of one
  natural-product family in different folds were not looked for.
- **How the fits ran.** The first launch (four fits at once) lost four fits to the kernel's OOM killer (the box was
  short of memory, other jobs) and two more were stopped by me; nothing they wrote was kept. `fit` was then changed to
  release the loaded tables once the matrices exist (memory only) and the fits were rerun under
  `rankers/gap2_npfit/run_fits.sh`. N3 was fitted by the script before that change, the other six after it;
  `G_recipe`, fitted after it, reproduces gap-transfer's trees exactly. `OMP_WAIT_POLICY=passive` was set for all
  fits (waiting behaviour of threads, not numerics).
- No judge, no final slice, no serving path, no Kaggle run. `git_commit` in npfit.json is the base revision: the
  script ran uncommitted and is committed with this record.

## Recommendation

**Follow up: bring the natural-product lists into the real model's training if this round's way round GLACIER's
exposure works; do not expect more than about +0.01 on the board from these 188.** The gain is small against the
0.133 gap and below the board's 0.03 noise, but it is consistent (every fold, both groups), it comes from only 150
molecules, and it is larger per molecule than anything the gnps lists gave. The direction it points to is more
in-domain lists, and above all natural-product lists whose answer is poorly documented, which this dev set does not
have.

## Files

| file | what |
|---|---|
| [npfit.json](npfit.json) | the readings of every comparison, per-fold deltas, the two-term board deltas, gap-transfer's readings quoted with hash, the reader's checks, the population and all seven fit records |
| [screen.md](screen.md) | the tables as the script printed them |

Reproduce with `MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec`: `npfit.py prep`, `run_fits.sh G N0 N1 N2 N3 N4 G_recipe`,
`npfit.py read`, `npfit.py report`. Models, folds and per-molecule rows are in `build/gap2_npfit/` (not committed).
Wall-clock: prep 46 s, a fit about 6 minutes with three or four side by side on 8 CPUs, read 46 s.
