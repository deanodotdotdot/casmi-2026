# Submit the experiment-8 model once, and watch it until it is scored (manager's brief, 6 November 2026)

You work in the lab worktree `/home/dean/mass-spec-gap-final` (branch `lab/gap-final`). A manager session built a new
model there today and the user has now authorized its submission. Your job is the submission itself and nothing
else: package, push the kernel, check the placeholder gate, submit exactly once, wait for the public score, record
it, report. You are not asked to improve, re-fit, re-check or re-judge the model.

## The authorization, and its limits

The user's words to the manager, after reading the build's report: "cool, spawn an opus 5.5 medium agent to submit it
and babysit the submission". This authorizes:

- uploading a new version of the private code dataset `mass-spec-code`;
- pushing new versions of the private kernel `mass-spec-submit`;
- **one** competition submission of the variant `merge_rerank_combined3_regroup_top300_poolstruct_t1`.

It does not authorize: a second submission for any reason (if the submission errors on Kaggle, report and stop);
submitting any other variant; reading the final slice; changing `predict/`, `ranker/`, `pool/`, `clean/` or any model
file; `git push`; merging into `main`; changing `champion.json`; Modal or a GPU. If you are unsure whether a step is
covered, it is not: write `build/lab/BLOCKED.md` and stop.

## What you are submitting

Read `results/gap/final/README.md` first (five minutes); it is the whole story. In short: the champion's variant
(`merge_rerank_combined3_regroup_top300_poolstruct`, kernel v16, public 0.404) with one thing changed, the trees:
`predict/rerank_model_combined3_regroup_top300_poolstruct_t1.json` (sha256
`b3b0619b2c0a4af837d88c502a07923fb7c34f734e7194389f681cb738d5f42f`), fitted on tier 2 plus the 609 GLACIER-clean
would-be A and B tier-1 dev molecules. Same scorers, same Kaggle datasets as the champion (`mass-spec-pipeline`,
`mass-spec-glacier`, `mass-spec-analogue`), CPU. It has no dev reading of its own; its estimate is the cross-fit of
`results/gap/crossfit2/` (expected board +0.017 [+0.010, +0.024] over the champion at p2B 0.2). The final slice has
not been read.

State of the worktree when you start (check it with `git status`, `git log --oneline | head -3`):

- branch `lab/gap-final` at `57e7d40`; `main` (`e127f52`) holds the same code plus one documentation edit;
- one uncommitted change, `predict/merge_params.json`: the variant, written by `rankers/gap_final/register.py`
  (the variant is deliberately not registered on `main`, because `champion.json` pins that file).

## What is already done (do not repeat)

- The 40-molecule placeholder-subset checks (`results/gap/final/subset.json`): the champion's file is byte-identical
  to the record of 6 November, and the new variant ran in 94 s with valid lists (25 guesses each, placeholder MRR 1.0
  over the 40).
- The test suite on `main` at `e127f52`: 954 passed, 25 skipped, 2 collection errors (the raw MoNA archives this
  machine does not hold). In this worktree the suite gives 941 passed and 5 failures plus those 2 errors, with and
  without the registration alike: `tests/competition/test_stages.py::test_panel_raw_prediction_judge_publication_and_reuse`
  (both parameters), `tests/test_lab.py::test_complete_cli_and_report`,
  `tests/test_lab_paths.py::test_concurrent_same_scorer_different_experiments` and
  `tests/test_ranker.py::test_linked_subset_and_visible_library`. They come from the worktree (its lab assignment is
  closed, which stops `lab run`, and some `build/` files exist only in the primary checkout), not from the change.
- `kaggle competitions submissions enveda-CASMI26-molecule-id-mass-spectra` answered at 16:30 UTC, so the CLI is
  logged in.

## Read before you act

1. `POLICY.md`, section "Before a Kaggle submission": the gate. It is deliberately small; do not add to it.
2. `deploy/README.md`: the commands (`deploy/kaggle.py build-code`, `upload --code`, `push`, `submit`, `submissions`,
   `record`), what a push runs (only the placeholder's 40-molecule subset) and what to do on a 403.
3. `rankers/README.md`, "The Kaggle lock", and `rankers/kaggle_lock.py`.
4. `results/kaggle/README.md`: the table's last rows and the last section (kernel v19, submitted from a worktree of
   this machine this morning), with `results/kaggle/v19/` and `results/rankers/class3_ab/README.md`: your closest
   precedent, including two things that went wrong then (kernel v18 failed on a second `manifest.json`; `record`
   stopped because the worktree has no `build/kaggle/dataset`, and `push.json` says how that was handled).
5. `deploy/kaggle.py` itself where the README leaves a question.

Inputs live in the primary checkout: set `MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec`. The interpreter is
`/home/dean/mass-spec/.venv/bin/python -I`. Never write into `/home/dean/mass-spec` or any other worktree.

## The steps

1. **Before anything goes to Kaggle.**
   - Confirm the model file's sha256 above, and that `predict/merge_params.json` differs from `HEAD` only by the new
     variant (`git diff --stat`; the test `tests/test_gap_final.py` passes).
   - Check that nobody else is operating Kaggle: `rankers/kaggle_lock.py status` here, and look for
     `build/rankers/kaggle.lock` in `/home/dean/mass-spec` and in the other worktrees (`git worktree list`). If any
     lock is held, do not wait: report it in `build/lab/BLOCKED.md` and stop. Then acquire the lock here
     (`--owner lab/gap-final`).
   - Commit the registration on this branch as the submission commit (message: that it registers the variant for
     the authorized submission and is not for `main`). Run the test suite once on it
     (`.venv` as above, `-m pytest -q tests --continue-on-collection-errors`): the gate is met if the failures are
     exactly the five named above and the two collection errors. Anything else: stop.
   - Write the expectation into `results/kaggle/README.md` as a new section, in the form of the earlier ones ("The
     reading of 6 November 2026 (...)", "The expectation, written before the push"), and commit it **before** the
     push. Its content: what the variant is; that it has no dev reading of its own and why; the cross-fit estimate
     and the transfer reading (numbers from `results/gap/final/README.md`, cited); that the expected gain is under
     the board's 0.03 noise floor, so a public score from about 0.374 to 0.434 cannot be told from the champion's
     0.404 and the board can only fail the path (well below 0.374) or, above about 0.434, say more than the estimate;
     and that the finals stay as they are until the user decides.
2. **Package and push.** `build-code --method merge_rerank_combined3_regroup_top300_poolstruct_t1`, then
   `upload --code`, then `push --method ...` (CPU). `push` waits for the kernel, downloads its log and
   `submission.csv` and scores the placeholder subset.
3. **The gate.** Submit only if the kernel completed and its placeholder score is at least 0.99 on the 40 predicted
   molecules, with a valid row for all 400. If the kernel fails or the score is lower:
   - a packaging cause (a path, a manifest, an attachment) may be fixed and pushed again; record each attempt;
   - any cause that needs a change to prediction code, parameters or the model: stop and report, with the log.
4. **Submit once.** `submit -m "<message>"` without `--wait` (it has timed out before the score every time). The
   message in the style of `results/kaggle/submissions.csv`'s rows: the variant's name, what it is in one clause,
   "the user's authorised submission of 6 November 2026", the kernel version and the submission commit. Note the
   submission's ref and time. On 403 follow `deploy/README.md` and stop if it needs the website.
5. **Watch it.** Poll `deploy/kaggle.py submissions` about every ten minutes until this submission is COMPLETE or
   ERROR, appending each poll to a log file in `results/kaggle/` (as `tierc_attempts/poll.log` did). Earlier scoring
   runs took 2.3 to 3.5 hours. Give it up to 7 hours; if it is still pending then, report that and stop. While you
   wait, do nothing else to Kaggle.
6. **Record.** `deploy/kaggle.py record` for `results/kaggle/v<version>/` (handle the missing-manifest wrinkle as
   v19's `push.json` did, and say so there); the row in `results/kaggle/README.md`'s table; "The reading" under your
   expectation section: the score, the difference from the champion's 0.404, which of the expectation's three cases
   it is, the kernel's run time and placeholder score, that exactly one submission was made. State facts and the
   reading the expectation fixed; do not recommend adoption or a champion change. `results/kaggle/submissions.csv`
   as `submissions` writes it. Commit on this branch. Release the Kaggle lock.
7. **Finish.** Write `build/lab/DONE` with the final commit hash and your report, then stop. The manager reviews the
   branch, integrates the record and pushes.

## Rules

- **Never go idle before `build/lab/DONE` (or `BLOCKED.md`) is written.** Do not end your turn and do not hand a job
  to the background and wait for its notification: an idle session can be stopped by a settings dialog that nobody
  is there to answer. Wait in the foreground: a Bash call can run for up to ten minutes, so a poll is one call such
  as `sleep 540; <the check>`, repeated.
- Nobody answers questions while you work. Do not use AskUserQuestion. If you are blocked, or something happens that
  this brief does not cover and that touches Kaggle, write `build/lab/BLOCKED.md` (what happened, what state Kaggle
  and the lock are in, what you would do next) and stop. Release the lock only if nothing of yours is still running
  on Kaggle.
- Keep every log you produce (`upload`, `push`, `submit`, polls) under `results/kaggle/` in a folder for this
  submission, as earlier submissions did.
- Another manager session and another user share this machine. Leave their processes, worktrees and files alone.
- Report outcomes as they are. If a step failed or was skipped, say so with the output.

## The report (in `build/lab/DONE` and as your last message), at most 40 lines

The kernel version, the code dataset version, the submission ref and times; the gate's readings (tests, placeholder
score); the public score and the difference from 0.404, with the expectation's case; the commits on the branch;
anything that went wrong, every retry, and anything not done; the lock's state.
