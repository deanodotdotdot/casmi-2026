# The worktree cleanup of 7 November 2026

The user asked for the experiment records to be merged and the worktrees cleaned up. Thirty-four worktrees were
removed, the merged branches deleted, and about 19 GB freed (233 GB free before, 252 GB after). Every removed
worktree's evidence is committed on `main`; what was removed was its working copy and its private `build/`.

## What was removed

The thirty-three worktrees of merged, closed assignments, their branches deleted:

- this round: `pc-anatomy`, `pc-calrefit`, `pc-evidence`, `pc-formula`, `pc-isoweights`, `pc-noorder`,
  `pc-popgroup`, `pc-swaprule`, `pc-undocweights`, `pc-votes` (records under `results/pc/`);
- the gap rounds: `gap-ablate`, `gap-anatomy`, `gap-bag`, `gap-coconut`, `gap-crossfit`, `gap-npdoc`, `gap-public`,
  `gap-sid`, `gap-transfer`, `gap-window`, `gap2-experts`, `gap2-masked`, `gap2-monotone`, `gap2-npanatomy`,
  `gap2-npfit` (`results/gap/`, `results/gap2/`);
- the class-3 and scorer rounds: `c3-novel30`, `c3-round10`, `c3-round11`, `c3-submit`, `c3-followup-base`,
  `en-adduct`, `en-bondcut`, `en-stability`;
- and `gap-final`, whose branch was not merged (below).

Branches with no worktree were deleted too where they are on `main`: `lab/c3-absent`, `lab/c3-isdbref`,
`lab/c3-radius`, `lab/c3-simfeat`, `lab/c3-temporal`, `lab/rollup`.

**`gap-final` was closed, not merged.** Its three commits hold the champion's build and the v20 submission, and
every file is already on `main`: the `results/kaggle/v20/` record and the `gap_final_attempts/` logs byte-identical,
`results/kaggle/README.md` and `submissions.csv` superseded by the later v21 and v22 rows, and the variant
`merge_rerank_combined3_regroup_top300_poolstruct_t1` registered in `predict/merge_params.json` with a newer
submission note (the branch's still reads "NOT SUBMITTED", written before the push). Merging it would conflict and
revert that note. Its assignment was already closed by `lab finish`, and its note and receipt are on `main`
(`experiments/gap-final.md`). The branch tip is kept as the tag **`archive/lab-gap-final`** (`346f6e8`, pushed).

## Closing gap-final's paper trail

Four records named the branch or the worktree as the place the champion's variant lives, or as an input path, and were
corrected to say where it is now: the v20 row and the submission's expectation in `results/kaggle/README.md`, the
frames input in `results/rollup/README.md` (removed with the worktree; rebuild with `rankers/gap_final/fit.py prep`),
the registration paragraph in `results/gap/final/README.md`, and the state line of `experiments/gap-final.md`, which
now records the assignment as closed. The `lab finish` receipt's paths were left as written: they are the preserved
evidence, and their files are the ones committed under `results/gap/final/` with the same hashes. The preserved logs
under `results/kaggle/gap_final_attempts/` and the historical briefs in `docs/handoff/` were not touched.

## What was kept, and why

| kept | why |
|---|---|
| `/home/dean/mass-spec` (primary, branch `lab/window`) | the shared read-only inputs and `build/quickscreen/base`; its branch is merged into `main` and can move to `main` when no other round is reading from it |
| `/home/dean/mass-spec-main` (branch `main`) | the integration checkout |
| `/home/dean/mass-spec-gap-crossfit2` | its five fold models and per-fold readings are the only copy, pinned as inputs by `results/c3_followups/panel.json` and by this round's `results/pc/calrefit/` |
| the seven `dn15-*` worktrees | another manager's round, running, with uncommitted work |

Nothing else in the repository points into a removed worktree for a file it needs: the records cite those paths as
provenance with the sha256 recorded, and the numbers are in the committed JSON beside them.

## Checks after the cleanup

`lab check` 10 passed; `lab doctor --code-only` 36 checks passed with one warning, that the working serving code
differs from the champion's pinned revision `8ed679b` (expected: `main` has moved on with the class-3 channel and
this round's default-off merge parameters; the champion reproduces from its pin). `lab status` reads the registry
with the removed assignments' receipts intact, `lab new` creates a worktree, and `scripts/agents.py list` shows only
live sessions. The test suite on the integrated tree: 1,062 passed, 26 skipped, the two usual collection errors for
the raw MoNA archives this box does not hold.

Still on `origin` and untouched: the merged remote branches `origin/lab/c3-novel30`, `origin/lab/c3-round10`,
`origin/lab/c3-round11`, `origin/lab/rollup`, `origin/lab/window` and the older `origin/ranker*` and design
branches. Deleting remote branches was not part of this cleanup.
