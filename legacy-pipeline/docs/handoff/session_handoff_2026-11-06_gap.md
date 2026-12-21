# Session handoff, 6 November 2026: the gap rounds, the v20 champion and what is still running

> Historical session record. Current policy is [POLICY.md](../../POLICY.md); authorization in this record belonged to
> the original session (its user authorized pushes to `main`, one submission and the Kaggle replay run; a new session
> asks again). Written by the manager session of 15:30 to 21:00 CET, 6 November 2026, for the manager that follows.

## 1. Where things stand (base `7d09adc`, pushed; `origin/main` equal)

- **Champion: kernel v20**, `merge_rerank_combined3_regroup_top300_poolstruct_t1`, public **0.420** (submission
  58064031). The best public score; the leader has 0.537 and public notebooks 0.48
  ([leaderboard snapshot](../../results/gap/manager/leaderboard_2026-11-06.txt)).
- **The champion rule changed today** (the user's decision, now the policy): whatever our best submission on Kaggle
  is, is the champion; nothing else is needed. `champion.json` records v20 (`labtools.champion --kaggle-version 20
  --submission 58064031`); the dev-suite gate and the judge are evidence, not gates ([POLICY.md](../../POLICY.md),
  "Scientific integrity"). The two Kaggle finals are selected on the website: **not done**, the user's action.
- **One agent is still running:** the public-notebook replay (section 5). No lab job, no Kaggle lock, no other agent.
- **Doctor and tests:** full `lab doctor` 71 checks, no warnings; `pytest -q tests --continue-on-collection-errors`
  954 passed, 25 skipped, 2 collection errors (the raw MoNA archives this box does not hold); `labtools` tests 63.
- **Worktrees:** twenty `/home/dean/mass-spec-*` worktrees are left in place with closed assignments
  (`en-*`, `c3-submit` from earlier sessions; `gap-*` and `gap2-*` from this one). `gap-sid`'s `build/gap_sid/raw`
  holds a 2.2 GB CC0 download. Disk had 296 GB free at the end.

## 2. What this session did, in order

1. **Why we are behind** ([results/gap/README.md](../../results/gap/README.md)): read six public notebooks (never
   run); the dev benchmark overstates us by about 0.10 in level; the loss on test-like molecules is same-formula
   isomer ranking; the public pipeline's documentation prior is not the missing piece.
2. **Ten experiments, 9 to 28 minutes each**, three at a time, with a new screening tool: eight nulls or
   diagnoses, one gain. The gain: training the re-ranker's trees on the timsTOF tier too (the 609 GLACIER-clean
   would-be A and B dev molecules), cross-fitted, with the regrouped lists held at 0.2 of the class-2 weight:
   expected board **+0.017 [+0.010, +0.024]** ([gap-crossfit2](../../results/gap/crossfit2/README.md)).
3. **Built that model** ([results/gap/final/README.md](../../results/gap/final/README.md)): fitted exactly as
   measured (720 rounds, 8 threads, not the champion's round selection), reproduces the cross-fit's fold-0 trees
   tree for tree; the v16 champion's lists byte-identical on the 40-molecule subset; the new variant runs there.
4. **Submitted it once** (an Opus 5.5 agent at medium effort; [Kaggle record](../../results/kaggle/README.md),
   "The reading of 6 November 2026 (the experiment-8 model)"): kernel v20, placeholder MRR 1.0, public 0.420,
   +0.016 over v16, scored in 1.75 hours. The record is on `main`; the variant was registered on `main` only after
   the user's rule.
5. **Five more experiments** ([results/gap2/README.md](../../results/gap2/README.md)): routed experts (null),
   natural-product training lists (class 2 +0.022 on held-out natural products, GLACIER-free), GLACIER-blanked
   training rows (not free), monotone constraints (+0.004, inside noise), the natural-product slice's anatomy
   (a new class-1 loss, section 6).
6. **The champion rule and the record** (`8ed679b`, `b38480f`, `105bb5d`), after the conversation in section 4.

## 3. The findings that matter, in five lines

- Differences transfer from dev to the board; levels do not. Predicted against observed deltas, from the Kaggle
  record's readings (each a submission against the one it built on):

  | step | benchmark said | board said |
  |---|---|---|
  | re-ranker (S5 over S4) | +0.01 to +0.03 | +0.027 |
  | frag2 | +0.01 to +0.03 | +0.045 |
  | analogue | +0.022 to +0.024 | +0.040 |
  | GLACIER on top of frag2 | about +0.025 | +0.017 |
  | combined3 | +0.023 | +0.017 |
  | regrouped training, scope 300 | +0.015 to +0.036 | +0.028 |
  | poolstruct | +0.002 to +0.012 | +0.017 |
  | mist | +0.006 | +0.005 |
  | tier C | -0.003 | -0.003 |
  | timsTOF-trained trees (v20) | +0.017 [+0.010, +0.024] | +0.016 |
- The loss on test-like molecules is isomer ranking: a same-formula isomer leads in nearly every losing list, our
  spectral evidence prefers it in 60 to 83 % of them, and no added column (documentation of any kind, energy,
  physics in earlier rounds) has moved that.
- In-domain training lists are the one lever that keeps paying: timsTOF lists (+0.017 on the board), then
  natural-product lists on natural products (+0.022 in class 2, GLACIER-free). The obstacle is GLACIER, which saw
  most natural-product dev molecules in training.
- Reshaping the trees on the same rows (bagging, routing, monotone constraints, more documentation) reads as null.
- On the Enveda natural-product slice with references visible, the trees sit 0.075 below the plain library-cosine
  order (29 molecules worse, 4 better): about 0.014 of board if the test's class 1 looks like that slice.

## 4. The conversation about the champion and the local benchmark (pick this thread up)

The user asked why the champion was not changed when v20 scored 0.016 higher, and why the manager had hedged on
submitting it. What was said, and what the next manager should carry:

- **The hedge was wrong.** The manager presented the submission as a decision with the caveat "below the board's
  0.03 noise floor, so the board alone won't confirm it". The floor is a fair statement about one board reading in
  isolation (the public board is about 125 molecules; +0.016 is two molecules moving to first place). Applied to
  each step alone it made every real gain "illegible", while the steps together took the score from 0.280 to
  0.420. **The standard from now:** a predicted delta whose interval excludes zero, confirmed in sign and size by
  the board, is a result, whatever the floor says about either reading alone. Say "submit it" when the evidence
  says so; do not list it as a decision with a caveat.
- **The local benchmark did not fail;** its absolute level is unusable (dev groups say about 0.50, the board 0.42,
  because the hidden test's class 2 is harder than any dev slice and the class shares are estimates), its paired
  deltas on the right subsets have predicted the board for nine steps. Report deltas; never quote levels as
  predictions.
- **Two things were called "champion".** The user settled it: the champion is the best Kaggle submission, full stop.
  The Kaggle finals (two kept submissions) are a separate selection on the website.
- **The consequence to watch:** the champion's trees trained on the 609 GLACIER-clean would-be A and B dev
  molecules, so `lab evaluate` against the champion is in-sample there. Compare candidates against the cross-fit
  of `results/gap/crossfit2/` or the quick screen's base arm (`rankers/quickscreen.py`, whose base is still the v16
  recipe on tier 2 only). The manager offered a hard guard in `labtools.evaluate` (refuse a comparison whose
  baseline trained on the molecules read); the user has not answered. Worth doing before the next round of
  experiments, so that nobody reads an in-sample number by accident.

## 5. The public-notebook replay, still running on Kaggle (pick this thread up)

- **What:** Roman Rozen's public 0.482 notebook (`romanrozen/0-482-casmi-from-peaks-to-structures`), run on Kaggle
  (T4, internet off) on **our 609 GLACIER-clean would-be A and B dev molecules** (1,785 spectra), under our class-2
  condition: a private copy of `train.parquet` with those molecules' structures stripped, our queries as
  `test.parquet`, the competition not attached. Purpose: the notebook's real ranked lists for a per-molecule
  comparison with ours (its saved outputs on Kaggle are dummy rows; nobody's hidden-test lists are visible). The
  user authorized it in the words quoted in the agent's brief (`/home/dean/mass-spec-gap-public/build/lab/task.md`).
- **Who:** an Opus 5.5 agent at xhigh effort in tmux session `agent-gap-public`, worktree
  `/home/dean/mass-spec-gap-public` (branch `lab/gap-public`, one commit `172a8e9` so far: inputs, patch, smoke
  run). It polls the kernel in the foreground and writes `build/lab/DONE` (or `BLOCKED.md`) when finished; the
  manager session had a watcher on those files.
- **Kaggle objects (all private, the user's account):** dataset `mass-spec-public-replay` (plus the smoke run's
  files), kernels `mass-spec-public-replay-run-smoke` (12 molecules, complete, real lists, 25 minutes) and
  `mass-spec-public-replay-run` (the 609, **pushed 17:45 UTC, still RUNNING at 19:48 UTC**; the notebook's own
  time guard skips optional stages after 7.5 hours). Its run record: `build/gap_public/runs.json` in the worktree.
- **The patch** (`results/gap/public/patch_outer.diff`, `patch_frozen.diff` on the branch): the outer notebook's
  competition lookup points at our dataset, and the embedded hash-pinned 0.465 pipeline gets the same path in its
  lookup and path check, so its sha256 pin changed too.
- **When it finishes:** the agent downloads the output, scores it with the competition's scorer against
  `tier1_answers`, joins it with the v16 champion's per-molecule class-2 ranks (ordinary tables, groups `class2_A`
  and `class2_B`), writes `results/gap/public/{README.md, run.json, compare.md, compare.json, per_molecule.csv,
  submission_public.csv}`, commits, `lab finish`, DONE. **Review before merging:** did the full method run on all
  609 (log stages, nothing skipped for time), was the train really stripped, and is the leak stated (its models
  trained on Kaggle's train, which holds these molecules' spectra: its reading is optimistic and the difference is
  not an estimate of the board gap). The smoke run's 12 molecules read 0.82 against our 0.81; meaningless at that n.
- **If it has gone wrong:** `BLOCKED.md` in the worktree says what; the kernel can be inspected with
  `kaggle kernels status/output deanodotdotdot/mass-spec-public-replay-run`. The run uses no submission slot.
  Afterwards the private datasets and kernels can stay or be deleted on the website; nothing of ours depends on them.

## 6. Threads to pick up, in the manager's order

1. **Merge the replay** (section 5) and read where the public notebook beats us molecule by molecule; it is the
   first direct look at what a 0.48 pipeline does differently on molecules we understand.
2. **A library-leader rule or margin column for class 1**, read on the natural-product slice beside its class-2
   cost ([gap2-npanatomy](../../results/gap2/npanatomy/README.md)): 0.075 at stake on that slice, about 0.014 of
   board. An earlier class-1 guard was read only on the gnps-dominated clean set, where this loss does not show.
3. **Natural-product lists in the real model** without blanking GLACIER ([gap2-npfit](../../results/gap2/npfit/README.md),
   [gap2-masked](../../results/gap2/masked/README.md)): a GLACIER-free second model for those rows, or GLACIER
   refitted without them (a GPU job on Modal, the user's decision).
4. **The larger levers, each the user's decision:** retrain the contrastive ranker without the benchmark hold-out
   for the final model (its training excludes the 5,806 benchmark molecules, among them every Enveda natural-product
   example; `ranker/README.md`), which needs a GPU; isomer-level spectral evidence fitted to timsTOF; or running the
   public pipeline as a second engine and fusing the lists.
5. **The in-sample guard** for `lab evaluate` (section 4), and the final-slice read of the champion (one read,
   logged, a clean held-out confirmation; optional now that the board has read it).
6. **Housekeeping:** select the Kaggle finals (v20 and one other; website); the `gap-sid` download; the twenty
   worktrees (`git worktree remove`, after `git branch -d` of merged branches, if the user wants them gone).

## 7. Tooling and lessons for running experimenters

- **Screening:** `rankers/quickscreen.py fit|read|bag` (docstring): one fit of the v16 recipe on tier 2 in one to
  three minutes, the standard dev read in one to two; blocks of new columns, `--drop`, `--seed`,
  `--molecule-weights`, `--train-ids`, `--keep-ids/--tag` for GLACIER-free arms over all dev molecules. Base arm
  `/home/dean/mass-spec/build/quickscreen/base`. Always the base arm's 720 rounds: round selection alone moves
  groups by 0.02. Cross-fits: `rankers/gap_crossfit/crossfit.py`, `rankers/gap_crossfit2/crossfit2.py`
  (`Reweighted`), `rankers/gap_final/fit.py`; GLACIER-free reads on the natural-product slice:
  `rankers/gap_transfer/transfer.py`, `rankers/gap2_npfit/npfit.py`; loss anatomies: `rankers/gap_anatomy/`,
  `rankers/gap2_npanatomy/`.
- **Noise floor** ([gap-bag](../../results/gap/bag/README.md)): a reseed moves a dev group by up to 0.017, a refs-0
  subset by up to 0.032, the expected board delta by 0.0013, the test-like board delta by 0.003. The bootstrap
  intervals do not contain it.
- **Launching:** `lab new NAME --owner X --hypothesis ... --owns ...`, the brief to `<worktree>/build/lab/task.md`,
  then `scripts/agents.py start --agent claude --cpus 0-7 --prompt SHORT.md NAME -- --permission-mode auto
  [--model claude-opus-5-5 --effort medium|xhigh]` (options before the name; the short prompt points at the brief).
  Watch with a background `until [ -f build/lab/DONE ] || [ -f build/lab/BLOCKED.md ]` loop. The brief templates
  used today are in [briefs/](briefs/): the common brief, the quick-screen section, the submission brief and the
  replay brief.
- **An idle agent gets stuck behind settings dialogs** ("keep xhigh effort?", "teach auto mode?"); the manager
  cannot answer the second one (the harness refuses). Every brief now says: never end your turn or wait on a
  background job before DONE; poll in the foreground (`sleep 540; check`). A stray Escape sent into a session
  interrupts its command: do not type into agent sessions.
- **Memory:** two five-fold cross-fits side by side exhausted 124 GB and the kernel killed fits (both experimenters
  reran them). One cross-fit at a time, or folds in sequence.
- **`labtools.evaluate` hashes every `.py`/`.json` in the worktree** before and after a read and stops if one
  changed: experimenters must not write scripts during a read.
- **Kaggle CLI** logs itself out after a while ("Authentication required"); `kaggle auth login` is interactive and
  the user's. A push run predicts only the placeholder's 40-molecule subset (about 11 minutes); a scoring run takes
  1.6 to 3.5 hours; `submit --wait` always times out, poll `submissions` instead. The Kaggle lock is per checkout.
- **Another manager session** merged its `en-*` branches into `main` during this session's first round without
  conflict; check `git log` before assuming `main` is yours alone.

## 8. Evidence

`results/gap/README.md` (round 1, with `manager/` controls and the leaderboard snapshot), `results/gap/<name>/` per
experiment, `results/gap/final/` (the model), `results/kaggle/v20/` and the Kaggle record's last section, `results/gap2/`
(round 2), `experiments/gap-*.md` and `experiments/gap2-*.md` (notes with receipts), `champion.json` (v20), the
commits `8ed679b`, `b38480f`, `105bb5d` (the rule). The public-notebook texts the manager read are not committed
(`results/gap/manager/public_notebooks.json` lists them with hashes).
