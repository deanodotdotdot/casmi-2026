# gap-crossfit2: the cross-fit with the regrouped lists' weight share held at the recipe's 0.2

The gap round, 6 November 2026. Script: `rankers/gap_crossfit2/crossfit2.py` (it reuses
`rankers/gap_crossfit/crossfit.py`). Every number below is in [crossfit2.json](crossfit2.json); the table is
[screen.md](screen.md); the brief is `build/lab/task.md`. The first cross-fit is
[gap-crossfit](../crossfit/README.md).

## Question

gap-crossfit added the tier-1 dev lists to the trees' training rows and lost on the regrouped lists. Its regrouped
lists carried 0.153 of the class-2 weight, not the recipe's 0.2, because tier 1 has regrouped lists only for
would-be-B molecules. With the share back at 0.2, does the cross-fit keep its gains on the ordinary groups and stop
losing on the regrouped ones?

## Method (fixed in the brief; one candidate, one share)

- gap-crossfit's functions unchanged: the same 609 molecules, five folds (seed 0), frames, 92 features, 720 rounds,
  8 threads, five fits side by side, each fold read against the shared base `build/quickscreen/base`. `prep` was
  rerun here and its folds, row counts and checks equal gap-crossfit's committed `folds.json`
  (`folds_equal_gap_crossfit`).
- **The one change:** in each fold's fit a regrouped list's query weight is
  `2 * 0.2 / 0.8 * (plain class-2 lists / regrouped lists)` over that fold's training rows, instead of 0.5.
- **Checked before fitting** (all five folds, fold 0 first; the fits' own records are equal, `weights`):

| fold | plain class-2 lists | regrouped lists | weight | share of the class-2 weight | share at the recipe's 0.5 |
|---|---|---|---|---|---|
| 0 | 1,186 | 856 | 0.6928 | 0.2000 | 0.1529 |
| 1 | 1,186 | 858 | 0.6911 | 0.2000 | 0.1532 |
| 2 | 1,186 | 858 | 0.6911 | 0.2000 | 0.1532 |
| 3 | 1,186 | 860 | 0.6895 | 0.2000 | 0.1535 |
| 4 | 1,187 | 858 | 0.6917 | 0.2000 | 0.1531 |

  The share is computed from the query weights the fit receives. The base arm (tier 2 only, 682 regrouped lists
  against 699) has 0.196, so this arm's share is slightly above the base's.
- **Reading.** As gap-crossfit: dev-v2-top300, paired bootstrap over molecules, 2,000 resamples, seed 0. Added
  here: the paired difference between the two cross-fits on the same molecules
  (`crossfit2_minus_gap_crossfit`), from gap-crossfit's per-molecule rows in its worktree's build (not committed;
  their sha256 are recorded). The base arm is identical in the two experiments (largest per-molecule difference 0.0).

## Readings (GLACIER-clean dev molecules; deltas with 95 % intervals)

| group | n | crossfit2 minus base | gap-crossfit minus base | crossfit2 minus gap-crossfit | null control |
|---|---|---|---|---|---|
| class1_refs | 485 | +0.0277 [+0.0167, +0.0391] | +0.0291 [+0.0171, +0.0409] | -0.0014 [-0.0089, +0.0060] | +0.0035 [-0.0022, +0.0101] |
| class2_A | 379 | +0.0423 [+0.0264, +0.0584] | +0.0426 [+0.0267, +0.0590] | -0.0003 [-0.0093, +0.0078] | +0.0050 [-0.0036, +0.0151] |
| class2_B | 230 | +0.0612 [+0.0412, +0.0842] | +0.0782 [+0.0549, +0.1032] | -0.0170 [-0.0299, -0.0047] | +0.0124 [-0.0035, +0.0283] |
| regrouped_kept | 230 | -0.0002 [-0.0229, +0.0226] | -0.0107 [-0.0348, +0.0133] | +0.0105 [-0.0009, +0.0227] | +0.0003 [-0.0118, +0.0124] |
| regrouped_resampled | 230 | -0.0034 [-0.0273, +0.0206] | -0.0197 [-0.0440, +0.0048] | +0.0163 [+0.0062, +0.0279] | +0.0025 [-0.0066, +0.0126] |
| class2_A_refs0 | 51 | +0.0650 [+0.0183, +0.1187] | +0.0546 [+0.0143, +0.1052] | +0.0103 [-0.0056, +0.0349] | +0.0040 [-0.0310, +0.0410] |
| class2_B_refs0 | 78 | +0.0459 [+0.0175, +0.0818] | +0.0526 [+0.0225, +0.0895] | -0.0067 [-0.0321, +0.0127] | +0.0151 [-0.0141, +0.0490] |
| regrouped_kept_refs0 | 78 | -0.0109 [-0.0547, +0.0294] | -0.0359 [-0.0831, +0.0066] | +0.0250 [+0.0016, +0.0523] | +0.0083 [-0.0051, +0.0275] |
| regrouped_resampled_refs0 | 78 | -0.0203 [-0.0597, +0.0170] | -0.0488 [-0.0918, -0.0109] | +0.0285 [+0.0064, +0.0549] | +0.0057 [-0.0006, +0.0144] |
| expected board delta, p2B 0.2 | | +0.0168 [+0.0099, +0.0238] | +0.0144 [+0.0074, +0.0219] | +0.0023 [-0.0011, +0.0062] | |
| test-like board delta | | +0.0210 [+0.0059, +0.0374] | +0.0141 [-0.0006, +0.0295] | +0.0069 [+0.0003, +0.0150] | +0.0029 [-0.0074, +0.0136] |

- Base and candidate MRRs, better / worse counts, the board delta at the other p2B values and the per-fold table are
  in [screen.md](screen.md). The null control is a random column against base (`build/quickscreen/null_random_r720`),
  the screen's noise for the two "minus base" columns.
- **Per fold** (crossfit2 minus base): class1_refs, class2_A and class2_B are positive in all five folds (+0.014 to
  +0.043, +0.029 to +0.049, +0.043 to +0.096). regrouped_kept is negative in three of five (-0.011 to +0.016) and
  regrouped_resampled in four of five (-0.010 to +0.009); gap-crossfit's resampled was negative in all five (-0.011
  to -0.032).
- **Gain shares** (base, gap-crossfit's folds, these folds; `gain_share`): `s4_rank` 0.514, 0.580, 0.561;
  `analogue_rank` 0.081, 0.056, 0.066. `order_score`, `poolstruct_np`, `pop_pmid` and `ranker_score` stayed where
  gap-crossfit put them.

## What it means

- **The ordinary groups keep their gains.** class1_refs and class2_A are unchanged against gap-crossfit (paired
  -0.001 and -0.000, intervals within 0.01 of zero).
- **The regrouped loss over all 230 molecules is gone, but it did not become a gain.** regrouped_kept -0.000 and
  regrouped_resampled -0.003 against base are inside the null's noise; the paired improvement over gap-crossfit is
  +0.011 [-0.001, +0.023] and +0.016 [+0.006, +0.028].
- **On the refs-0 molecules the regrouped lists still read below base in the point estimate** (-0.011 and -0.020,
  intervals spanning zero, n 78), a third to two fifths of gap-crossfit's loss; paired +0.0250 [+0.0016, +0.0523] and
  +0.0285 [+0.0064, +0.0549]. The weight share explains part of that loss, not demonstrably all of it.
- class2_B, the flattered form of the same molecules, fell by 0.017 [-0.030, -0.005] against gap-crossfit: the
  expected trade, and not a group to count.
- For the gap: about +0.017 expected on the board at p2B 0.2 and +0.021 [+0.006, +0.037] test-like, all of it from
  lists whose answer is shown as a library molecule. Below the board's 0.03 noise floor, and it leaves the
  PubChem-only form of the answer where the base has it.

## Which cross-fit a final model should follow

This one (share held at 0.2). By the expected board delta at p2B 0.2 the two are not separated: +0.0168 against
+0.0144, paired +0.0023 [-0.0011, +0.0062]. By the refs-0 regrouped groups this one is better, +0.0250 [+0.0016,
+0.0523] (kept) and +0.0285 [+0.0064, +0.0549] (resampled), and its test-like board delta excludes zero where
gap-crossfit's did not. It costs nothing on class 1 or would-be A. The strict condition gap-crossfit set
("regrouped_resampled no longer negative") is met only within noise: -0.003 [-0.027, +0.021].

## Limits and what was not checked

- One share (0.2), as the brief fixed it. Whether a larger share, or regrouped lists for the tier-1 would-be-A
  molecules, removes the remaining refs-0 loss was not run.
- Rounds fixed at 720 (the base arm's, chosen on tier-2 rows only); the champion's full procedure
  (`labtools.stages.stack_fit`) was not run. A screen, not a promotion reading.
- The five fits ran side by side (329 to 336 s each), as gap-crossfit's did; no fold was refitted alone.
- The paired column reads gap-crossfit's uncommitted per-molecule rows; its lower limits on the refs-0 groups are
  close to zero with n 78 and nine groups read, so treat "better on refs-0" as likely, not settled.
- Instrument and the dev answers' library prior are not separated (gap-crossfit's limit, unchanged).
- No judge, no final slice, no serving path, no Kaggle run.

## Recommendation

**Follow up, with this weighting as the default for any model trained on tier 2 plus tier 1.** It is the better of
the two cross-fits and safe on every group read, but its gain is confined to library-form answers and is below the
board's noise floor. A final model (tier 2 plus all 609 dev molecules, share 0.2 by this rule) has no dev reading of
its own, so it needs the champion's full fit procedure, the serving checks and its one final-slice read.

## Files

| file | what |
|---|---|
| [crossfit2.json](crossfit2.json) | the readings, per-fold deltas and weights, gap-crossfit's readings quoted, the paired differences, the null control, the five fit records |
| [screen.md](screen.md) | the full table, the board deltas at each p2B, the per-fold table |

Reproduce: `prep`, `weights`, five `fold K` processes (`OMP_WAIT_POLICY=passive`), `report` (the script's
docstring), with `MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec`; models and evaluations are in `build/gap_crossfit2/`
(not committed).
