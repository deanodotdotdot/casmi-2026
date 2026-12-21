# Local experiments

Current requirements are centralized in [POLICY.md](../../POLICY.md). Start with the
[manager](../agents/manager.md) or [independent-agent](../agents/independent.md) guide.

For experiments spanning reusable candidate, feature, fitting and prediction stages, use
[the stage workflow](stages.md): `lab plan --experiment <pipeline.json>` shows reuse and missing dependencies,
and `lab run --experiment <pipeline.json>` executes the selected graph. The single-producer commands below keep
their original behavior. Stage artifacts have independent identities, so changing a downstream model does not
invalidate an unchanged upstream scorer stage.

## Startup and preflight

```sh
.venv/bin/python lab doctor                         # pinned environment, code and data hashes
.venv/bin/python lab doctor --code-only             # explicitly skip artifact readiness
.venv/bin/python lab doctor --run /path/to/workspace # also detect stale run dependencies
.venv/bin/python lab check                          # fast contracts and raw-input parity on fixtures
.venv/bin/python lab status                         # jobs and ownership across registered worktrees
```

Doctor and status accept `--json`; check does too. Doctor returns 1 for missing/stale prerequisites and 0 when its
requested checks pass; code-only success does not certify data readiness. Hashes are streamed, so full doctor costs
disk reads but does not load the library or score molecules. It reports candidate serving-code changes against the
champion as warnings; exact champion model, parameters, evaluation definitions and data remain pinned. Use `--input-root`
to check a shared artifact tree. Doctor never downloads, repairs or rewrites a manifest.

Check runs a small named pytest selection over synthetic inputs, including raw-to-cleaned serving parity, score
shapes, retiered evidence and model ordering. Its exit status is pytest's. It does not use real benchmark scores.

```sh
.venv/bin/python lab new my-study --owner agent-a --hypothesis 'State the testable claim.' \
  --owns predict/scorers/my_study.py --owns tests/test_my_study.py
```

New creates branch `lab/my-study` from the committed `HEAD` (override `--base`) in a sibling worktree (override `--path`).
It creates private `build/lab/assignment.json`, a staged `champion-inference` config, and a four-part experiment note.
Choose `--recipe champion-training`, `--recipe representations`, or a committed `--template` for other staged work;
`--recipe legacy` explicitly selects the old evaluator config. `--owns`, `--stage` and `--accept` are repeatable.
Input root and shared stage/molecular stores inherit the manager's assignment, otherwise use the primary checkout.
Override them with `--input-root`, `--store` and `--representation-store`; resolved paths are recorded in the assignment.
Recipes and champion are read from the committed base; the baseline bundle is pinned by path and content hash.
It does not copy uncommitted changes, install dependencies, link directories, start agents or launch experiments.
Ownership is a declared scope, not filesystem enforcement. Status flags overlapping active declarations.

Status reads only lab manifests/job records and reports the PID/host, owner, source/base/champion revisions and completed
results. Human output shows the principal fields; JSON includes all fields. A dead/reused local PID is `interrupted`;
a running marker from another host is `unknown`, not assumed alive. `--local` restricts to this checkout and
`--runs-root` inspects a custom store. Legacy jobs without records are not observable here.
Use the [task queue and experiment index](task-queue.md) to enqueue hypotheses, claim ownership and search outcomes.
Finish registry-backed assignments with `lab finish --outcome TEXT --revisit TEXT --evidence FILE`. Older assignments
without an experiment ID retain the manual note/state procedure. Status uses registry state for new assignments.

## Champion record

The champion is our best-scoring Kaggle submission ([POLICY.md](../../POLICY.md)). [`champion.json`](../../champion.json)
records it: the submitted method and model, the committed serving code, the local input content, environment, suite
and frozen definitions, and under `kaggle` the kernel version, the submission and its public score. The submission's
Kaggle manifest is evidence, while the data hashes describe the local files actually pinned now. No evaluation is
performed to create the record (`completed_result` is null).

When a submission scores above the champion, record the change in its own commits: register the submitted variant
in `predict/merge_params.json` on `main` and name it in `experiments/champion.json`, commit, then generate the
record at that commit, review the diff against the current file and commit it as `champion.json`:

```sh
.venv/bin/python -m labtools.champion --code-ref HEAD --input-root /path/to/main \
  --kaggle-version N --submission REF --output /tmp/proposed-champion.json
```

The writer reads the score from `results/kaggle/submissions.csv`, refuses a submission that is not the best recorded
there, refuses existing outputs and never runs automatically. Do not regenerate the record merely to make doctor
green.

**A champion whose trees trained on dev molecules is not a dev baseline for them.** The champion of 6 November 2026
(kernel v20) fitted its trees on tier 2 plus the 609 GLACIER-clean would-be A and B dev molecules
(`results/gap/final/README.md`), so `lab evaluate` against it reads those molecules in-sample. Compare candidates
against a model fitted the same way without the molecules read (the cross-fit of `results/gap/crossfit2/`) or
against the quick screen's base arm (`rankers/quickscreen.py`), and say which.

## Standard comparison

For staged configs created by default, `lab run --experiment experiments/my-study.json` executes the graph's evaluation
target. The standalone `lab evaluate` commands in this section accept legacy evaluator configs, not staged recipes.

`lab evaluate --experiment experiments/my-study.json` defaults to the baseline and suite named by `champion.json`
(see the limit above when the champion trained on the molecules read).
Explicit `--baseline`, `--suite` and `--suite-file` keep their existing meanings. Worktrees created by `lab new` default
to their recorded input root. Both scoring and evaluation accept `--owner`; otherwise assignment owner/current user
is recorded. A `job.json` tracks execution separately from immutable producer outputs.

`lab evaluate` is the common local reader for candidate scorers and exported stacked models. It uses the existing
`rankers.report` rank/MRR implementation, `predict.rerank.TreeModel`, `benchmark.merge_rerank.order_key` (including
metric-key deduplication and leader protection), serving adjustments and `benchmark.scorer` paired bootstrap. Old
score/stack/compare/report commands remain available; their historical reports are not the new suite's gate.

Run from this checkout with its environment:

```sh
.venv/bin/python lab evaluate --experiment experiments/example.json --baseline experiments/s5.json \
  --suite dev-v2 --output build/lab/example/evaluation
```

The example needs the example scorer's three score tables. Use the isolated `lab run --producer score`
commands below, adding `--retier` for kept and `--retier --variant resample` for resampled. A method experiment instead names a variant from `predict/merge_params.json` (see `experiments/s5.json`);
its model and registered extra scorer tables are loaded without fitting. A model experiment replaces `method` with
`model`, the path to a TreeModel JSON, and optionally supplies `scores` mapping ordinary/kept/resampled to joined
feature tables. A model export's extra scorers (`meta.scorers`) are joined from the suite's score tables, as a
method's registered `extra` scorers are, and its scope is the export's own (`meta.top`, `meta.table_tag`).
Model-only experiments use full reranking (A); registered methods also support B and adjustments.
Relative derived-data paths resolve against `--input-root` (default this checkout); `predict/` and `benchmark/frozen/` resolve against the current checkout. Absolute paths are accepted.

The versioned evaluator policy is `suites/dev-v2.json`. Candidate JSON cannot alter selection, conditions or promotion.
`suites/dev-v2-top300.json` uses scope 300 and GLACIER scope 100 for the current exported champion. Run a
candidate against it using the same retrieval scope:

```sh
.venv/bin/python lab evaluate --experiment experiments/s1.json --baseline experiments/champion.json \
  --suite dev-v2-top300 --input-root /path/to/main --output build/lab/s1-vs-champion
```

The candidate and baseline must match the suite's scope, tag and scorer options (a model export records no scorer
options, so it is read with the suite's score tables). The suite's `metric_keys` is one file or a list layered in
order; dev-v2 layers `build/rankers/regroup2/candidate_metric_keys.parquet` (the resampled table's six keys the
shared file lacks) under the shared file, as `rankers.regroup.metric_keys` does. Cross-scope comparisons and
class-3 generator methods are rejected: they need an end-to-end retrieval suite. Model metadata's `keep_ids` and
experiment `keep_ids` are intersected for both methods before any score reading, so pretrained-model overlap is
excluded consistently. Exported feature subsets, documentation priors and registered serving adjustments use their
serving implementations. Missing score rows fail; explicit NaN scores remain legitimate missing values.
A separate explicit `--suite-file` allows reviewed custom policies and small fixtures. The frozen tier-1 membership
minus the final slice defines the denominator. The reader never scores final-slice molecules. Metadata defines refs
and would-be groups; the exact files and selected IDs are recorded. Ordinary class1 with refs, class2 A, class2 B,
regrouped B kept and regrouped B resampled are all required. Missing retrieved molecules count as misses, rather than
silently shrinking the denominator. Missing individual scorer values sort last as in the legacy scorer report.

`result.json` is the single result object: MRR@25 and intervals, paired differences and intervals, retrieval recall
before reranking, slice statistics, per-molecule ranks, input hashes, code/lock identity and runtime/process peak RSS.
`report.md` renders that object. Peak RSS is the process lifetime high-water mark, not aggregate worker memory.
The five required paired deltas must be strictly positive with nonnegative lower 95% limits under dev-v2.
Evaluation completion and that predeclared local promotion gate are separate fields. Exit codes: 0 completed and
passed; 2 completed and failed the gate; 1 invalid or incomplete evaluation. Output directories must be new.

The suite binds the existing library condition mask and training exclusion files. Experiment exclusions must match
by content. This records a declaration of training hygiene; it cannot prove how an existing model was trained.
Table production remains the existing benchmark/scorer harness. Input table labels are trusted derived artifacts;
this reader is not an end-to-end retrieval run and does not estimate the exact hidden-test score. Stack training,
training selection, final-slice reads, Kaggle execution and deployment remain separate deliberate operations.

Tests run entirely on generated tiny fixtures, plus the committed shipped model:

```sh
.venv/bin/python -m pytest tests/test_lab.py -q
```

## Experiment-owned paths and publication

Never symlink an entire `build/` into a worktree. `--input-root /path/to/main` supplies shared inputs read-only to
migrated producers; models/configuration under `predict/` and frozen policy under `benchmark/frozen/` come from the
current checkout. Writable data lives under `build/lab/<experiment-name>/<content-identity>/` by default (override
with `--runs-root`). Each workspace has `manifest.json`, private `build/`, `results/`, caches, exported models and logs.
The identity includes working source content (including uncommitted source), experiment and invocation configuration,
Python/packages/platform, lock/project files and declared input content. A changed input or source gets a different
namespace. An exclusive per-workspace lock prevents simultaneous writers to the same run.

Bootstrap a worktree's environment, or explicitly reuse a matching environment without modifying it:

```sh
python3 lab bootstrap
python3 lab bootstrap --shared-env /path/to/main/.venv
```

`bootstrap` reuses the specified interpreter only when both uv.lock and pyproject.toml match; otherwise it runs
`uv sync --locked` in this checkout to create its own environment. No environment or build-directory symlinks are made.
Use the interpreter path it prints in place of `.venv/bin/python` in the commands on this page.

Use the same score implementation with private outputs:

```sh
.venv/bin/python lab run --experiment experiments/example.json --input-root /path/to/main \
  --producer score -- --scorer example --tier 1 --conditions class1 class2
```

The printed workspace contains `build/rankers/example/scores_t1.parquet` and `producer.log`. Repeat with `--retier`
and `--retier --variant resample`; each invocation has its own namespace. Point the experiment's explicit `scores`
map at those three absolute output paths for evaluation. `--top`, `--tag`, scorer scope options and `--molecules`
are forwarded to the existing producer and bound into its manifest (`--molecules` is made absolute first, so the
producer, which runs from the checkout root, reads the file that was bound). For top300 use matching producer scope for all
three tables. Evaluation itself does not automatically generate scores or launch training.

The score wrapper automatically fingerprints candidate tables, pool, queries, the library for library-dependent
scorers, and the scorer's local dataset/download files. Add any additional scorer-specific dependency with repeated
`--input /absolute/file` (for example an external loss table). Hashing large inputs is deliberately streaming and may
add startup time: each input is hashed once when the workspace is prepared and once when the run ends, and
caches inside the run take their keys from the manifest's recorded hashes. Inputs declared to a producer are
checked again on completion. The evaluator fingerprints all its
actual reads. This is provenance and isolation, not an operating-system sandbox: custom scorer code must use the
path API and declare any new external inputs.

`lab run` currently supports the score producer, without `--fold` or `--external`. Fold generation, stack training,
legacy reports and compare commands remain separate legacy workflows; they have not been advertised as isolated
training orchestration. The path API also isolates stack exports when a caller supplies a lab context, but the full
fold-artifact dependency chain has not yet been migrated. Historical commands without a lab context retain their
historical shared paths. For new training stages inspect their writers and use explicit private output paths.

Publication copies a complete evaluation or successful producer workspace into an immutable hash-named directory:

```sh
.venv/bin/python lab publish /path/to/evaluation --store /path/to/artifacts
.venv/bin/python lab publish /path/to/producer-workspace --store /path/to/artifacts
```

Publication uses an exclusive lock, staged copy, content verification, atomic directory rename and read-only file
permissions. Repeated identical publications reuse the same artifact; changed content gets another hash. Failed
promotion does not prevent preserving an evaluation. A producer workspace may include large caches: publish only
the workspace you intend to retain. Symlinks are refused. Publication is local; it does not upload, merge or deploy.

Published producer snapshots can be supplied to `lab evaluate` or a matrix score producer with repeated
`--snapshot /path/to/artifacts/<hash>`. For the three score invocations above, publish each workspace and pass all
three snapshot directories to evaluation. The experiment's ordinary/kept/resampled score paths then resolve from
those snapshots, without copying through shared build/.
Readers use its score tables when no private table exists; writers always target their own workspace. The snapshot's
content is verified against its directory name. There is no silent fallback to legacy shared score caches. Ambiguous files in multiple snapshots fail; use explicit absolute paths when comparing two versions of the same scorer.
When snapshots are supplied, missing score tables fail instead of falling back to shared mutable scores.

The incremental migration covers rankers.common output/table paths, score manifests, scope/regroup SMILES caches,
stack exports, benchmark metric-key caching, and GLACIER/ICEBERG simulation paths. The metric-key cache also serializes
read/merge/write and uses atomic replacement, so concurrent processes cannot lose each other's entries. Legacy
commands without a lab context retain their historical paths. Use the lab wrapper for isolation.

An identical rerun (same workspace identity) reuses a completed run whose recorded outputs are intact and does not
run the producer again; changed outputs are an error. Otherwise the producer marks the run as running, records output
hashes on success, and leaves a failed marker after interruption or verification errors. Publication holds that producer's run lock and verifies its
recorded products; evaluation publication verifies the result's manifest binding. The worker checks the prepared
source before reading, and every declared input (including additional `--input` files) and every read before
publishing its atomic report bundle. Python bytecode paths are passed explicitly with `-X pycache_prefix` because isolated Python
ignores the equivalent environment variable. For the same reason `PYTHONHASHSEED` cannot be applied to lab
processes: `lab run` and `lab evaluate` refuse to start while it is set, rather than record a seed that is not used.

Lab scoring requires local assets under `--input-root`; the historical Kaggle dataset fallback is disabled inside a
lab run so no unmanifested weights are consumed. ICEBERG may generate its required GLACIER simulations in its own
private cache, which can add substantial work to a cold run. Its GLACIER assets are included in dependency hashes.
Legacy ICEBERG benchmark runs retain their refusal to generate missing GLACIER simulations in shared caches.
