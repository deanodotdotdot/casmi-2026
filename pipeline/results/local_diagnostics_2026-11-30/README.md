# The local diagnostics of 30 November 2026, recovered

Four experiments ran on 30 November 2026 in four worktrees. None of the worktrees committed anything, and all four
were deleted on 1 December 2026. This folder holds what was recovered of them on 1 December 2026. The
[three-track roadmap](../../docs/three_track_roadmap.md) cites these experiments, and this folder is now their record.

## What is here

| Folder | Experiment | Worktree it ran in (deleted) | What was recovered |
|---|---|---|---|
| [`cause1_detector/`](cause1_detector/summary.md) | Experiments 1 and 2: can the pipeline detect a molecule whose structure is in no database, and how close are its top guesses to the answer once the answer is deleted | `mass-spec-exp-cause1-detector` | the summary and both scripts |
| [`shortlist_k200/`](shortlist_k200/summary.md) | Experiment 3: a shortlist of 200 candidates, and an audit of the formula stage's remaining misses | `mass-spec-exp-cause3-s4-k200` | the summary and three scripts |
| [`db_audit/`](db_audit/summary.md) | Experiment 4: how many structures 20 permitted public databases hold that the index lacks | `mass-spec-exp-cause1-db-audit` | the summary and seven scripts |
| [`regio_gen/`](regio_gen/summary.md) | Prototype #1: a generator of same-formula isomers | `mass-spec-exp-regio-gen` | the summary of the development folds, four scripts, the two modules, their tests, the profile, the two evaluation scripts, and [the printed table of the one locked external check](regio_gen/locked_external_check_stdout.txt) |

## How it was recovered

The agent sessions that did the work logged every whole-file write and every partial edit they made
(`~/.gemini/antigravity-cli/brain/<session>/.system_generated/logs/transcript_full.jsonl`). Each file here is the last
whole write of that file with the later partial edits applied in time order. [`recovery_manifest.json`](recovery_manifest.json)
lists every file that was rebuilt this way, with its state and the sessions it came from. The printed table of the
locked external check is not in the manifest: it is the saved output of the command that printed it (session
`c2933be2`, step 596).

## What was not recovered

- **Every table the scripts wrote**: the JSON results (`exp1_exp2_results.json`, `exp3_results.json`,
  `exp4_results.json`, `regio_gen_results.json`, `external_casmi_locked.json`) and the per-molecule tables
  (`exp1_features_recomputed.parquet` and others). The summaries and the printed table hold their headline numbers only.
- **Prototype #1's changes to six files that already existed** (`pipeline/config.py`, `pipeline/run.py`,
  `pipeline/isomer_rank/stage.py`, `pipeline/isomer_rank/fusion.py`, `pipeline/deploy/notebook.py`,
  `pipeline/deploy/kaggle_upload.py`). The sessions changed them by partial edits to a base that is gone, so the
  prototype cannot run as it ran. The edits themselves are still in the session logs.
- **One edit of `shortlist_k200/scripts/run_part3a_shortlist.py`** did not apply (the manifest marks the file
  "partial"). The file is close to the script that ran, and it is not exact.

## How to read it

- These are records, not code of the pipeline. Nothing imports them, and no test runs them
  ([`conftest.py`](conftest.py) keeps pytest out of this folder). The summaries name paths in the deleted worktrees;
  those paths no longer exist.
- The numbers cannot be made again from this folder alone, because the tables are gone. To use a number as evidence for
  a new decision, run its experiment again. The scripts here are the place to start.
- No one has reviewed the recovered code since the recovery.
- **The sign of harm.** The printed table of the locked external check writes harm as a positive number
  (`H=+0.0242` is a loss of 0.0242 on the molecules that already had their answer). The roadmap describes the same
  number in words.
- **The locked external check was read once**, on 30 November 2026, on the policy `crt1_d4_m25`. Do not use its rows
  to tune a new policy.
