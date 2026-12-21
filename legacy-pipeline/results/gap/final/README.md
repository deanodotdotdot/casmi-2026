# gap-final: the experiment-8 model, built (6 November 2026)

The user's instruction after the gap round ([round record](../README.md)): "build the experiment-8 model". This is
that model, a serving variant for it, and the local checks. **It has not been submitted, and the final slice has not
been read**; each needs its own decision.

## What it is

The champion's variant (`merge_rerank_combined3_regroup_top300_poolstruct`, kernel v16, public 0.404) with one thing
changed: the trees. `predict/rerank_model_combined3_regroup_top300_poolstruct_t1.json` (sha256 `b3b0619b…d5f42f`, md5
`1fcfd85f2a525cad4f9b4040838604cb`; [fit.json](fit.json)) is [gap-crossfit2](../crossfit2/README.md)'s recipe with no
fold held out:

- the champion's 92 columns and tree setting;
- training rows: tier 2 as the quick screen builds it (699 molecules, 682 with a regrouped list) plus the 609
  GLACIER-clean would-be A and B tier-1 dev molecules: their rows of the ordinary table (five conditions) and, for the
  220 would-be-B molecules that have one, their regrouped list with resampled counts; 1,898,902 plain rows of 1,308
  molecules and 259,845 regrouped rows of 902;
- the regrouped lists' query weight 0.7251, so that they carry 0.2000 of the class-2 weight (the recipe's weight of
  0.5 would have given 0.147);
- 720 rounds, 8 threads, seed 0. No final-slice molecule is among the training molecules (asserted).

**A departure from what the manager's status report said.** The report spoke of "the champion's full procedure".
The model was instead fitted exactly as experiment 8 measured it. The champion's procedure also chooses the rounds
on an inner validation split and runs a five-fold cross-validation for tier-2 out-of-fold readings. The first was
left out because the cross-fit's estimate is for 720 rounds and the round's control showed that choosing the rounds
per arm alone moves dev groups by up to 0.02; the second because it produces readings, not the model, and the
cross-fit already is this model's out-of-fold reading. What the champion's own round selection would pick on these
rows was not measured.

## Checks

| check | result | record |
|---|---|---|
| The fit code is experiment 8's | This module's fit on fold 0's training rows gives gap-crossfit2's fold-0 model tree for tree (720 trees, the same base margin). | [check_fold0.json](check_fold0.json) |
| The frames are experiment 5's | The rebuilt frames' rows, molecules, folds and checks equal gap-crossfit's committed `folds.json`. | `fit.py prep`; [fit.json](fit.json) `frames_record` |
| The export is the fitted model | The exported JSON reproduces the booster's margins on every training row (1e-5). | `fit.py fit` |
| The champion's lists are unchanged | The champion on the 40-molecule placeholder subset from this worktree, with the new variant registered: the same file byte for byte as the record of 6 November (sha256 `3f756904…e75302b`). | [subset.json](subset.json) `p_unchanged` |
| The new variant runs | 94 s; a valid submission, 25 guesses for each of the 40 molecules; placeholder MRR 1.0 over the 40 (hit@1 1.0). All 40 lists differ from the champion's below the first guess, none at the first guess. | [subset.json](subset.json) `runs.t1` |
| Tests | `tests/test_gap_final.py` (the model's columns, scope and record; the registration inserts one variant and changes no other); the full suite on the merged tree. | |

The subset is 40 of the placeholder's 400 molecules (`default_rng(0)`, the rule of `rankers/perf/serve.py subset`;
the file's sha256 equals the earlier record's). The runs used `rankers/gap_final/subset_run.sh`: `predict/run.py`,
24 processes, torch at 4 threads, `GLACIER_WORKERS=6x4`, an empty GLACIER cache per run, the settings of
`rankers/class3_ab/subset_run.sh`.

## What it is expected to do

It has **no dev reading of its own**: it trained on the dev molecules, so any dev number for it would be in-sample.
Its estimate is gap-crossfit2's cross-fit, in which each dev molecule was read by a model that had not seen it
([crossfit2.json](../crossfit2/crossfit2.json)): class 1 +0.028 [+0.017, +0.039], class 2 would-be A +0.042
[+0.026, +0.058], regrouped would-be B -0.000 and -0.003, expected board delta **+0.017 [+0.010, +0.024]** at p2B
0.2. Each cross-fit model trained on four fifths of the dev molecules; this one trained on all of them. On the
Enveda natural-product slice, with GLACIER-free arms and no natural-product molecule in training, the same kind of
training read class 1 +0.051 [+0.030, +0.078] and class 2 would-be A +0.016 [-0.006, +0.038]
([gap-transfer](../transfer/README.md)). The expected gain is under the board's 0.03 noise floor: a public score
between about 0.39 and 0.45 would be consistent with it.

## The variant, and why it is not registered on main

`rankers/gap_final/register.py` writes `merge_rerank_combined3_regroup_top300_poolstruct_t1` into
`predict/merge_params.json`: the champion's block with the model's name and its own submission string
([subset.json](subset.json) `variant`). `predict/merge_params.json` is pinned whole by `champion.json`, and a variant
that has not been adopted does not justify a champion record change, so it was registered only in the worktree
`/home/dean/mass-spec-gap-final` (the rule `rankers/class3_ab/register.py` follows). The model file and the scripts
are on `main`; a submission would be made from that worktree, after `register.py`.

**Since the submission** (6 November 2026) the variant is the champion (kernel v20, public 0.420) and is registered on `main`;
the worktree and the branch were closed on 7 November 2026, with the branch's tip kept as the tag `archive/lab-gap-final`
([the cleanup record](../../lab/worktree_cleanup_2026-11-07.md)).

## Not done

- **No Kaggle submission, no kernel push** (not authorized; the Kaggle CLI also needs a login).
- **No final-slice read.** It is this model's only clean tier-1 read against the champion, once, logged in
  `results/rankers/final_reads.log`.
- No judge run, no full placeholder run, no dry run, no Kaggle time projection (the model has 720 trees against the
  champion's 601; the trees take about 90 s of a 5,800 s kernel).
- The champion's round selection on these rows, and a second seed, were not fitted.

## Since then (6 November 2026; the sections above are the build's record and are unchanged)

- **Submitted once and scored.** On the user's authorization an agent submitted the variant from the worktree:
  kernel v20, submission 58064031, **public 0.420**, +0.016 over v16's 0.404
  ([Kaggle record](../../kaggle/README.md), "The reading of 6 November 2026"; `results/kaggle/v20/`). The cross-fit had
  expected +0.017; the difference is inside the board's 0.03 noise floor.
- **It is the champion.** The user then set the rule that the best-scoring Kaggle submission is the champion
  ([POLICY.md](../../../POLICY.md)). The variant is registered on `main` (commit `8ed679b`), `experiments/champion.json`
  names it and `champion.json` records it (commit `b38480f`).
- **What that means for dev work.** Its trees trained on the 609 GLACIER-clean would-be A and B dev molecules, so a
  dev comparison against the champion is in-sample there: compare candidates against the cross-fit of
  `results/gap/crossfit2/` or the quick screen's base arm.
- Still not done: the final-slice read; selecting the finals on Kaggle (the user's action on the website).

