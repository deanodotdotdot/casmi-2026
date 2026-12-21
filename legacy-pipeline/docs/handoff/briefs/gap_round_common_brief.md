# The second gap round: common brief (manager session of 6 November 2026)

You are one experimenter in a round of five short experiments. The manager reviews your branch afterwards and
decides what to merge. Your own task is in the section "Your experiment" at the end.

## Where things stand

Our best public score is 0.404; the leader has 0.537 and public notebooks openly score 0.48. This morning's round of
ten experiments is recorded in `results/gap/README.md` (read it first; ten minutes). What you need from it:

- **The loss on test-like molecules is isomer ranking.** A candidate list is S4's first 300 candidates, and about
  four fifths of them have the answer's formula. Where the champion misses, a same-formula isomer is first, and the
  ranker, GLACIER and the analogue score prefer that isomer in 60 to 83 % of those lists.
- **More columns did not help.** PubChem substance counts and COCONUT's own documentation fields added nothing or
  cost, on the gnps slice and on the natural-product slice alike. Averaging seeds added nothing.
- **Training the trees on the test's instrument did.** The champion's trees are fitted on tier 2 only (699
  Orbitrap/QTOF molecules, all with other reference spectra, all in COCONUT). Adding the 609 GLACIER-clean timsTOF
  dev molecules, cross-fitted, with the regrouped lists held at 0.2 of the class-2 weight, read class 1 +0.028,
  class 2 would-be A +0.042, expected board +0.017 [+0.010, +0.024] (`results/gap/crossfit2/`). That model is built
  (`results/gap/final/`) and its one submission is being scored now.
- **The dev set is mostly drug-like gnps uploads.** The slice that looks like the test is the Enveda
  natural-product slice (`np`, 171 dev molecules, all would-be A, popular and heavily referenced). Arms with
  GLACIER's columns can be read only on the GLACIER-clean dev molecules, which hold 14 of them; arms without
  GLACIER's seven columns can be read on all of them.

Vocabulary: "refs 0" is a dev molecule with no other public reference spectrum; "regrouped" lists are would-be-B
molecules' lists with the answer moved to tier B ("kept": its own documentation counts, "resampled": a donor's);
"expected board delta" is `0.19 x class 1 + 0.28 x class 2 would-be A + p2B x regrouped`; "test-like board delta"
is the same with the refs-0 subsets at p2B 0.16.

## Tools from the first round (all on `main`, in your worktree)

- `rankers/quickscreen.py` (read its docstring): `fit` fits the champion's recipe once (tier 2, 720 rounds by
  default, the base arm's; 8 threads; `--drop`, `--seed`, `--molecule-weights`, `--train-ids`, blocks of new columns
  with `--t2`), `read` reads candidate minus base with the standard dev reader (`--t1` blocks; `--keep-ids/--tag`
  for arms without GLACIER's columns over other molecule sets; it prints the groups per slice), `bag` averages
  fits. A fit takes one to three minutes, a read one to two. The shared base arm is
  `/home/dean/mass-spec/build/quickscreen/base` (seed 0, 720 rounds, 8 threads).
- `rankers/gap_crossfit/crossfit.py` and `rankers/gap_crossfit2/crossfit2.py`: the cross-fit over the 609
  GLACIER-clean would-be A and B dev molecules (frames, five folds, the `Reweighted` weighting that holds the
  regrouped share at 0.2, the per-fold read). `rankers/gap_transfer/transfer.py`: GLACIER-free arms trained on gnps
  dev lists and read on the natural-product slice through `labtools.evaluate.score_frame`.
  `rankers/gap_anatomy/anatomy.py`: where a model loses, list by list. `rankers/gap_final/fit.py`: a fit that
  reproduces a cross-fit fold tree for tree. Reuse them from your own module; do not edit them.
- **The noise floor** (`results/gap/bag/README.md`): changing only the seed moves a dev group by up to 0.017, a
  refs-0 subset by up to 0.032, the expected board delta by 0.0013 and the test-like board delta by 0.003. The
  molecule-bootstrap intervals do not contain that noise. Read the two board deltas first, and call a group's
  difference real only beyond that floor.

## Rules (POLICY.md governs; read it and docs/agents/independent.md, then these)

- **Time box.** Aim to finish in 30 minutes of wall-clock time. At 45 minutes stop, write up what you have, and
  finish. A clean null or a partial answer with its limits stated is a good result. Do not polish.
- **One question, one candidate.** What your experiment section fixes is the design: no tuning, no second variant
  "to see", no fallback unless that section names one.
- **Base and ownership.** Base revision `e127f52`. Your worktree, branch `lab/<name>` and owned paths are in
  `build/lab/assignment.json`. Write only your owned paths. Do not edit shared code, `predict/`, `labtools/`,
  `benchmark/`, `suites/`, `champion.json`, `POLICY.md`, `pyproject.toml` or `uv.lock`. Import shared code freely.
- **No Kaggle (no CLI calls at all), no Modal, no GPU, no git push, no merge to `main`.** Commit on your branch only.
- **Inputs are read-only** in the primary checkout `/home/dean/mass-spec` (set
  `MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec`). Write outputs under your worktree's `build/` and your owned
  `results/` directory. Never symlink a whole `build/` or `.venv`.
- **Interpreter:** `/home/dean/mass-spec/.venv/bin/python -I` for everything. The environment is frozen: install
  nothing. Use 8 XGBoost threads everywhere (a numeric: both arms must share it).
- **Other people's work is off limits.** Two agents are waiting on Kaggle runs in `/home/dean/mass-spec-gap-final`
  and `/home/dean/mass-spec-gap-public`; the other `/home/dean/mass-spec-*` worktrees belong to finished experiments
  or another manager session; another user's processes share the machine. Read what your section names, touch
  nothing, stop nothing.
- **Disk is tight (about 45 GB free).** No downloads. Delete the joined tables a read leaves behind
  (`tables*`, `base_tables*`, `evaluation*` under your fit directories) once your record is written.
- **Scientific integrity (never waived for speed).**
  - Never read the final slice's molecules (`benchmark/frozen/final_slice_t1.txt`; `rankers.realistic.dev_mask`).
    Do not use CASMI 2022. Read no answers except through the tables' `is_answer` labels for scoring.
  - Tier 2 is for fitting, tier-1 dev for reading, unless your section says cross-fit; then no molecule is read by a
    model that trained on it, and you assert that. Bootstrap over molecules, 2,000 resamples, seed 0.
  - Paired comparisons use the same molecules and the same fitting procedure in both arms.
  - Never overwrite completed evidence.
- **Do not write or edit `.py` or `.json` files in your worktree while a read is running:** `labtools.evaluate`
  hashes the working source before and after and stops if it changed.
- **Evidence, kept short.** `results/gap2/<your-dir>/README.md` (question, method in a few lines, the readings with
  intervals beside the noise floor, limits, your recommendation) with a JSON record beside it that every number
  comes from; and the experiment note `experiments/<name>.md` (hypothesis, outcome, evidence, revisit condition).
  Scripts go in your owned code directory. Every multiprocessing script needs an `if __name__ == "__main__":` guard.
- **Tests.** You add scripts only, so do not run the full test suite; the manager runs it on the integrated tree.
- **Nobody answers questions while you work.** Do not use AskUserQuestion. Decide, and record the decision with its
  reason. If you are truly blocked, write `build/lab/BLOCKED.md` saying why, and stop.
- **Never go idle before DONE.** Do not end your turn, and do not hand a job to the background and wait for its
  notification, before `build/lab/DONE` is written: an idle session can be stopped by a settings dialog that nobody
  is there to answer. Run long jobs in the foreground (a Bash call can run for up to ten minutes; split longer work
  into several calls), or wait for side-by-side jobs in the foreground with a loop on their output files.
- **Finish, in this order:** commit; `/home/dean/mass-spec/.venv/bin/python lab finish --outcome '...' --revisit '...'
  --evidence FILE` (repeat `--evidence`) and commit its receipts; then write `build/lab/DONE` containing the final
  commit hash and your report; then stop.
- **The report** (in `build/lab/DONE` and as your last message), at most 40 lines: the question; what you did; the
  readings with intervals and n, beside the noise floor; what it means for the gap; your recommendation (adopt,
  follow up with what, or drop); anything that did not work or was not checked; wall-clock minutes used.

