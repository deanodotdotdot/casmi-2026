# Repository policy (the legacy pipeline)

Moved here with the legacy pipeline on 10 November 2026 and kept as written: its paths are relative to this directory
(the data scripts it names are in [`../scripts/`](../scripts)). [../AGENTS.md](../AGENTS.md) says which of its sections
still apply to the whole repository.

The single source of current policy for every agent (revised 6 November 2026). The user's instructions take
precedence, and authorization the user has already given in a session stays valid. Package READMEs describe
implementations and commands; handoffs, prompts and result narratives are historical evidence, not instructions.
Change policy here and link to it elsewhere.

## Where work runs

- **All work runs on the remote Linux box** (Ubuntu 24.04, 32 cores, 124 GB RAM, no GPU, no sudo; setup and
  verification in [cloud bootstrap](docs/workflows/cloud_bootstrap.md)). Another user's jobs share it; leave their
  processes alone. The laptop is retired: do not run, edit or store project work there. Code moves only through
  GitHub (commit and push on the remote). [Pipeline stages](docs/workflows/pipeline-stages.md) lists what each stage needs.
- GPU training runs on Modal; submission inference runs on Kaggle. Never use an Ellipsis devbox.
- **Use every core.** There are no process caps, no one-heavy-job rule, no memory-triggered kills and no resource
  checks before a job; measure memory or disk only when diagnosing a failure. Every default (`--processes`, GLACIER's
  workers, torch threads in serving) uses the CPUs the process may run on, so never pass smaller counts to be safe.
  Parallel agents get disjoint CPU shares from `scripts/agents.py` (`taskset`), and the same defaults then fill
  each share. The library's arrays are memory-mapped from `~/.cache/mass-spec/library/`, so concurrent runs in any
  worktree share one copy.
- Every multiprocessing entry script, scratch scripts included, needs an `if __name__ == "__main__":` guard, and
  spawn workers must not load large inputs at import time (a missing guard once loaded the library once per worker).
- Torch and XGBoost thread counts (`--threads`, a recipe's `threads`) change numerical results, so recipes pin them;
  they are numerics, not resource limits. GLACIER's simulations are not bit-identical across machines or thread
  counts (on the remote 4 and 8 threads agree to about 1e-5; against the laptop-built cache only 28 of 152 peak
  lists matched, 5 November 2026), so compare GLACIER-dependent numbers only between runs on the same machine.
  The champion's five GLACIER tables were therefore recomputed on the remote on 5 November 2026
  ([tables](results/bootstrap/2026-11-05_glacier_tables.json), [baseline](results/bootstrap/2026-11-05_remote_baseline.json));
  the laptop-built tables are kept in `build/rankers/glacier/laptop_2026-11-03/`.
- Plan one candidate per read. Name the fallback condition and run the fallback only when the condition occurs.

## Data

- `data/` is raw and untrusted: one directory and `SOURCE.md` per source. Never execute, import or unpickle raw
  inputs; use parsers. Store fitted parameters as JSON where the format allows.
- Derived tables, caches and fitted artifacts live outside `data/`. Commit inventory and provenance, never payloads.
- New sources go through `scripts/download_raw.py` (URL, licence, provider checksum; run `--only <name>`, even after a
  manual fetch, so it verifies the bytes and writes provenance), with a row in `data/README.md`.
- Use permitted public data and models only. NIST, METLIN, mzCloud and vendor libraries are banned, including
  NIST-derived content inside otherwise usable archives. [other_data.md](../other_data.md) holds the rulings.

## Scientific integrity

These rules keep the numbers honest; they cost nothing to follow and are never waived for speed.

- One scorer for tables and serving. Scorer inputs are already cleaned; never clean again. Read no answers and no
  hidden library rows; respect `Context.visible`, query-spectrum twins, class-3 candidate aliases and the supplied
  `tier_b`. Return arrays aligned to the candidate keys, NaN for missing values (never infinity), and bump the
  scorer's version when its scores change ([scorer interface](predict/scorers/__init__.py)).
- Keep metric-key deduplication, invalid-key removal, feature order, priors, scope and leader protection identical
  between the table and serving paths.
- Exclude `benchmark/frozen/final_slice_t1.txt` from training and tuning, and `exclude_keys.txt` and
  `exclude_alias_keys.txt` from representation training and negative pools. Read the final slice once per candidate
  final, log it in `results/rankers/final_reads.log`, and never use it to choose between variants. CASMI held-out
  reads follow their recorded protocol. Re-ranker supervision uses grouped folds and fitted features exclude their
  scoring fold; compare pretrained models on the intersection of their leakage-clean subsets.
- The public board's noise floor is 0.03 ([evidence](results/kaggle/README.md)): a difference below it does not show
  that one method is better than another, and every reading and write-up says so. It does not keep a better-scoring
  submission from being the champion (the champion rule below).
- Report every class-3 reading under both the exact class-3 condition and the radius condition at t = 0.7
  (`benchmark/class3_radius/`), each with its set's `nn_lib` distribution. Panels drawn from the library outside the
  benchmark tiers are exposure-affected for the contrastive ranker
  ([class-3 evaluation](docs/evaluation/class3-evaluation.md)).
- **The champion is our best-scoring Kaggle submission** (the user's rule of 6 November 2026): whichever submission
  has the highest public score is the champion, and `champion.json` records it. A new best score changes the
  champion; nothing else does, and nothing else is needed for it. The update is its own commit, never a side effect
  of a candidate's branch: register the submitted variant on `main`, name it in `experiments/champion.json`, then
  `labtools.champion --kaggle-version N --submission REF` ([local experiments](docs/workflows/experiments.md#champion-record)).
- The champion is also the baseline for development comparisons, with one limit that follows from the rules above:
  where its own training rows hold the molecules being read, a comparison against it is in-sample. Compare then
  against a model fitted the same way without those molecules (a cross-fit, as `results/gap/crossfit2/` did) or
  against the quick screen's base arm (`rankers/quickscreen.py`).
- The suites' promotion check (`suites/dev-v2*.json`: positive paired deltas with nonnegative lower 95% limits in
  every required group) and the [raw competition judge](docs/evaluation/competition-judge.md)
  ([decisions](docs/evaluation/competition-decisions.md), [lineage](docs/evaluation/competition-lineage.md)) are
  evidence. Neither gates a push, a Kaggle submission or the champion.
- Do not overwrite completed evidence, and never make a check pass by re-blessing hashes.

## Before pushing

Pushing to `main` is routine and reversible; a submission is not. The push gate is therefore small:

| Change | Run before pushing |
|---|---|
| Documentation, results, notes, configuration text | Nothing. |
| Code | The tests of the modules you touched while iterating; `.venv/bin/python -m pytest -q tests` once before the push (about 2 minutes on the remote), plus `pytest -q labtools/*_tests` (about 1 minute) when `labtools/` changed. |
| Code that should leave predictions unchanged (`predict/`, `ranker/`, `pool/`, scorers) | As for code. The 40-molecule subset check ([rankers README](rankers/README.md#changing-the-serving-path-the-fast-exact-check-and-the-local-settings-rankersperf)) is a cheap option while iterating, not a requirement. It becomes a requirement only at the submission gate below. |
| A claimed improvement | The claim needs its evidence (a dev comparison or a judge run). That is evidence for the claim, not a push gate: unproven code may be pushed if it is labelled as unproven. |

After a rebase or merge, rerun the test suite only. `tests/test_casmi2022.py` and `tests/test_readers_convert.py`
need raw MoNA archives in `data/`; on a machine without them, run with `--continue-on-collection-errors`.
Nothing else gates a push: not the full `lab doctor`, the dry run, the skew check, the judge or the bootstrap gate.

## Before a Kaggle submission

The gate is what it takes to submit correctly, and nothing more (the user's decision of 6 November 2026). Briefs for a
submission ask for these steps only.

- The user must have authorized the submission. Submit from one checkout only: the Kaggle lock
  (`rankers/kaggle_lock.py`, held from `build-code` to `record`) is a directory in that checkout's `build/` and does
  not coordinate two machines.
- On the commit being submitted, run the test suite once (as for a push).
- The variant the submission builds on (the champion, or the base a new variant extends): when the change touches
  serving code, its lists must be byte-identical before and after the change on the 40-molecule placeholder subset
  ([rankers README](rankers/README.md#changing-the-serving-path-the-fast-exact-check-and-the-local-settings-rankersperf)).
  "Before" is the commit the change branched from, normally `main`, run on the same machine with the subset check's
  local settings.
- A new or changed variant: one 40-molecule placeholder-subset run as a crash check. It must complete and write valid
  lists; it is not a timing study.
- The kernel scores the placeholder on Kaggle: submit only if that score is at least 0.99. The run a push starts
  predicts only the placeholder's 40-molecule subset ([deploy README](deploy/README.md)); the hidden test is always
  predicted in full. A local dry run is optional. Use CPU unless the run would exceed about six hours.
- Record the submission under `results/kaggle/v<version>/`. A submission made without a dev reading says so in its
  record.
- Not required before a submission:
  - the judge;
  - a pre-registered dev reading or cost reading;
  - the full placeholder comparison;
  - the tier-1 skew check (`rankers/perf/e2e_skew.sh`);
  - the GLACIER cache check;
  - runtime projections.

  Run any of them only when a question needs its answer, for example to locate a difference the subset check found.

## Lab tooling

The `lab` commands ([AGENTS.md](AGENTS.md)) are tools, not ceremony. A single agent working on a branch, or on
`main` at the user's request, needs none of the worktree, task, claim or `lab finish` steps. Use them when several
agents run in parallel and need separate worktrees, disjoint ownership and private outputs.

- A task you claimed is closed with `lab finish` or released with `lab tasks release`; claims never expire.
- `lab check` (about 2 seconds) and `lab doctor --code-only` (under a second) are cheap sanity checks.
- The full `lab doctor` and `lab run` on the champion graph need the bundle and the champion's pinned files on the
  machine ([pipeline stages](docs/workflows/pipeline-stages.md#the-champion-graph-on-the-remote)).
- The task registry lives in each clone's `.git` and is not shared through GitHub.
- Shared inputs are read-only. Never symlink a whole `build/` or `.venv` into another checkout; lab runs write to
  private `build/lab/` namespaces and publish through the locked stores.

## Git and evidence

- Pushes, uploads and submissions need authorization covering that action; do not ask again once it is given.
- Commit code, configuration and concise evidence with provenance; never bulk data, weights or caches.
- Every number in a README cites a committed result or the script that produced it.
- Keep `experiments/<name>.md` to hypothesis, outcome, evidence and the condition for revisiting.
- [AGENTS.md](AGENTS.md) is the entry point. Procedures live in [docs/workflows/](docs/workflows/README.md), designs and
  measurement reasoning in their [topic folders](docs/README.md); none of them is a second policy.
