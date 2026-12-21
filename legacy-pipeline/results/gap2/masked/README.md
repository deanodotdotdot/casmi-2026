# gap2-masked: the non-clean dev molecules as training rows with GLACIER's columns blanked

The second gap round, 6 November 2026. Script: `rankers/gap2_masked/masked.py` (it reuses
`rankers/gap_crossfit/crossfit.py` and `rankers/gap_crossfit2/crossfit2.py` unchanged). Every number below is in
[masked.json](masked.json); the table is [screen.md](screen.md); the brief is `build/lab/task.md`. Experiment 8 is
[gap-crossfit2](../../gap/crossfit2/README.md).

## Question

Added to experiment 8's cross-fit, do the non-clean dev molecules' lists, with GLACIER's seven columns blanked, leave
the readings on the 609 GLACIER-clean molecules at least as good as experiment 8's own?

**Answer: not shown to be free, and not a help.** No group moves beyond the seed noise and every paired interval
includes zero, but the two board deltas, the readings to read first, are both lower than experiment 8's by more
than the seed moves them: expected board -0.0018 [-0.0063, +0.0027] (seed 0.0013), test-like board -0.0091
[-0.0240, +0.0035] (seed 0.003). The lean is on the would-be-A lists (class2_A -0.0089, its refs-0 subset -0.0320).

## Method (fixed in the brief; one candidate)

- **The blank** (`blank`): all seven `glacier_*` columns NaN on every row of the list. That is what the scorer
  serves when it simulates nothing for a list (`predict/scorers/glacier/_scorer.py` `score`), and the training rows
  already hold such lists: 1,160 of tier 2's 3,495 plain lists (232 molecules), 227 of its 682 regrouped lists, 20
  of the 609's 3,045 plain lists (4 molecules), none of their 220 regrouped lists. Before blanking, 45 of the added
  2,635 plain lists already had it.
- **The added rows** (`added`): 527 dev molecules that are would-be A or B and not GLACIER-clean (515 A, 12 B; gnps
  354, np 157, tb 16; one with refs 0): 783,368 plain rows (five conditions; gnps 526,028, np 233,340, tb 24,000)
  and the 12 would-be-B molecules' regrouped lists with resampled counts (3,491 rows, all gnps). Read with a filter
  on the molecule ids; the filtered reader reproduces experiment 8's tier-1 frame on the 609 exactly. They are in
  every fold's training rows and are never read.
- **Checks** (`checks`, all zero): added molecules among the 614 molecules read, in the final slice, sharing a
  `molecule_key` with a molecule read or with a tier-2 training molecule (none dropped), ids colliding with tier 2;
  read molecules in a fold's training rows (`read_molecules_in_training_rows`). The folds and frames equal
  gap-crossfit's committed `folds.json`, the reading ids equal experiment 8's files, and the base arm's per-molecule
  values are identical in the two experiments (largest difference 0.0).
- **The fits and the read:** experiment 8's functions: the same 609 molecules and five folds, 92 columns, 720
  rounds, 8 threads, each fold read against `build/quickscreen/base`. The regrouped share is 0.2 of the class-2
  weight in every fold over its rows, the added ones included: 1,713 or 1,714 plain class-2 lists against 868 to 872
  regrouped lists, so a regrouped list weighs 0.982 to 0.987 (experiment 8: 0.69).

## Readings (GLACIER-clean dev molecules; paired bootstrap over molecules, 2,000 resamples, seed 0)

| group | n | masked minus base | experiment 8 minus base | masked minus experiment 8 (paired) | better / worse | seed noise |
|---|---|---|---|---|---|---|
| class1_refs | 485 | +0.0291 [+0.0176, +0.0412] | +0.0277 [+0.0167, +0.0391] | +0.0013 [-0.0054, +0.0082] | 14 / 12 | 0.017 |
| class2_A | 379 | +0.0334 [+0.0192, +0.0481] | +0.0423 [+0.0264, +0.0584] | -0.0089 [-0.0201, +0.0021] | 15 / 20 | 0.017 |
| class2_B | 230 | +0.0562 [+0.0356, +0.0791] | +0.0612 [+0.0412, +0.0842] | -0.0050 [-0.0175, +0.0061] | 9 / 10 | 0.017 |
| regrouped_kept | 230 | +0.0065 [-0.0181, +0.0313] | -0.0002 [-0.0229, +0.0226] | +0.0067 [-0.0122, +0.0260] | 27 / 22 | 0.017 |
| regrouped_resampled | 230 | -0.0051 [-0.0264, +0.0149] | -0.0034 [-0.0273, +0.0206] | -0.0017 [-0.0189, +0.0157] | 22 / 23 | 0.017 |
| class2_A_refs0 | 51 | +0.0329 [+0.0039, +0.0701] | +0.0650 [+0.0183, +0.1187] | -0.0320 [-0.0818, +0.0063] | 6 / 6 | 0.032 |
| class2_B_refs0 | 78 | +0.0366 [+0.0063, +0.0714] | +0.0459 [+0.0175, +0.0818] | -0.0093 [-0.0380, +0.0152] | 5 / 5 | 0.032 |
| regrouped_kept_refs0 | 78 | -0.0163 [-0.0562, +0.0217] | -0.0109 [-0.0547, +0.0294] | -0.0055 [-0.0338, +0.0229] | 8 / 7 | 0.032 |
| regrouped_resampled_refs0 | 78 | -0.0200 [-0.0552, +0.0128] | -0.0203 [-0.0597, +0.0170] | +0.0002 [-0.0295, +0.0310] | 9 / 9 | 0.032 |
| expected board delta, p2B 0.2 | | +0.0150 [+0.0083, +0.0219] | +0.0168 [+0.0099, +0.0238] | -0.0018 [-0.0063, +0.0027] | | 0.0013 |
| test-like board delta | | +0.0118 [+0.0012, +0.0228] | +0.0210 [+0.0059, +0.0374] | -0.0091 [-0.0240, +0.0035] | | 0.003 |

- The seed noise is `results/gap/bag/README.md`'s (the largest of four reseeds). The board delta at the other p2B
  values (paired -0.0023 to -0.0015) and the per-fold table are in [screen.md](screen.md).
- **Per fold**, class2_A against base is below experiment 8's in four of five folds (-0.024 to -0.010; fold 3
  +0.012); class1_refs is above in three, regrouped_kept in four, regrouped_resampled in two.
- **GLACIER's seven columns in the trees** (`glacier_share`; fold means). Share of total gain over the columns each
  fit records (its 25 largest): base 0.0356 (four columns recorded), experiment 8 0.0509 (five; each of the other
  two below 0.003), masked 0.0408; masked over all seven from the full gain table 0.0418 (`glacier_cos_z` 0.0185,
  `glacier_cos_gap` 0.0111; `glacier_n` and `glacier_na_cos` together 0.0005). Share of splits, all seven, complete
  for every model: base 0.0980, experiment 8 0.1157, masked 0.1103. The added rows give back about two thirds of
  the gain share that experiment 8's rows added to GLACIER over the base, and about a third of the split share.

## What it means

- **No difference is established.** Every group's paired difference is inside the seed noise and every interval
  includes zero. class1_refs and the regrouped lists are unchanged.
- **But the direction on the lists that matter is down.** class2_A reads -0.0089 and its refs-0 subset -0.0320 (n 51,
  6 better and 6 worse, so a few molecules carry it; the figure equals the seed floor for a refs-0 subset). They put
  both board deltas below experiment 8's by more than a reseed moves them, the test-like one by three times. The
  masked arm still beats base on every ordinary group.
- **A reading consistent with it, not shown:** the trees lean less on GLACIER when 31 % of a fold's plain rows are
  blanked ones (783,368 of fold 0's 2,501,985), and would-be-A lists with same-formula isomers are where GLACIER's columns earn their gain. The
  added rows also change the mix (515 would-be A against 12 would-be B, a regrouped list at 0.98 instead of 0.69);
  this experiment does not separate the two.
- **For the gap:** blanking is not a free way to train on the test's chemistry. On the clean molecules it costs
  between nothing and about 0.009 on the test-like board, so the added natural-product lists must earn more than
  that on natural products before the trade pays.

## Limits

- **The 609 clean molecules hold 14 natural-product molecules, so this experiment cannot say whether the added
  natural-product lists help natural products; it can only say whether the mechanism is safe** (that is
  `gap2-npfit`'s question).
- One candidate, one seed, one blank; the paired intervals are molecule bootstraps and do not contain seed noise.
- The five folds were started side by side; the processes of folds 3 and 4 disappeared without a traceback (most
  likely the kernel's memory killer: 43 GB available and full swap afterwards) and were rerun, the two side by side,
  with the same command. Fold 3's killed run had written its gain table, and it equals the rerun's (`rerun`).
- The paired column reads experiment 8's uncommitted per-molecule rows (their sha256 are in `masked_minus_exp8`).
  Experiment 8's gain shares are its fit records' 25 largest only; the split shares are complete.
- Rounds fixed at 720; a screen, not the champion's full procedure. No judge, no final slice, no serving path, no
  Kaggle run.

## Recommendation

**Do not add the blanked rows to the built model on this evidence; follow up only if `gap2-npfit` shows a
natural-product gain.** The mechanism is not harmful beyond noise but leans to a small cost on would-be-A lists and
gives nothing back on the clean molecules. If `gap2-npfit` reads a natural-product gain worth more than about 0.01 on
the test-like board, the next step is this cross-fit read on the natural-product slice with a second seed, to settle
whether the -0.009 is real.

## Files

| file | what |
|---|---|
| [masked.json](masked.json) | the readings, experiment 8's quoted, the paired differences, the added rows, the blank, the checks, the weights, GLACIER's shares, the five fit records |
| [screen.md](screen.md) | the full table, the board deltas at each p2B, the per-fold table, GLACIER's shares |

Reproduce: `prep`, `weights`, five `fold K` processes (`OMP_WAIT_POLICY=passive`), `report` (the script's
docstring), with `MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec`; models and evaluations are in `build/gap2_masked/`
(not committed).
