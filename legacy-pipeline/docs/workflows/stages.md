# Reusable experiment stages

This workflow applies [POLICY.md](../../POLICY.md). It adds explicit stage dependencies to the existing lab;
the legacy score wrapper and authoritative development evaluator remain available and unchanged.

For real experiments, start with the [champion recipe](champion-stages.md) and a verified
[baseline bundle](stage-bundles.md). [Molecular artifacts](stage-representations.md) let scorer stages reuse
fingerprints, embeddings with compatible numerical batches, and GLACIER simulations across candidate lists.
See [pipeline timings](pipeline-timings.md) for measured planning, execution and reuse costs on the local machine.

## Start with a plan

Use the interpreter selected by `lab bootstrap`. From an isolated checkout:

```sh
/path/to/main/.venv/bin/python lab plan --experiment experiments/stages-example.json \
  --input-root /path/to/main --store /path/to/stage-artifacts
/path/to/main/.venv/bin/python lab run --experiment experiments/stages-example.json \
  --input-root /path/to/main --store /path/to/stage-artifacts
```

The supplied example imports the existing ordinary development candidate table and computes the **test-only**
example scorer. It is not a submission model. Its kept/resampled branches can be selected with
`--target features_kept` or `--target features_resampled`; only the selected target's dependencies run.

`lab plan --json` returns the full plan. Planning hashes declared inputs and inspects completed artifacts; it does
not create directories, train, score, or publish. Each stage is `reuse`, `run`, or `blocked`, with a reason and an
estimated duration when that producer has prior measurements in the store. Estimates are the median of completed
producer durations, not resource reservations or guarantees. Missing inputs block execution before any stage starts.

`lab run` without `--producer` executes a stage graph. With `--producer score` it retains the original interface.
Every pipeline execution has a private `build/lab/<name>/pipeline-<id>/` record, stage logs, and caches, and is visible
to `lab status`. Outputs are published automatically to the explicitly selected **local** stage store. No upload,
submission, registration, champion change, or final-slice evaluation is implicit.

Exit codes are 0 for completion (including a passed evaluation), 2 for a completed target evaluation that fails
promotion, and 1 for an invalid or failed pipeline. Completed upstream stages remain reusable after a failure.

## Graph format

A pipeline file has `version: 1`, a `name`, a default `target`, and a `stages` object. Each stage declares a producer,
named inputs, named outputs, and optional `parameters` and `code` dependencies. For example:

```json
{
  "version": 1,
  "name": "my-scorer-study",
  "target": "features",
  "stages": {
    "candidates": {
      "producer": "snapshot",
      "inputs": {"candidates": {"file": "build/merge/rerank_t1_top300.parquet", "contract": "candidates/v1"}},
      "outputs": {"candidates": {"path": "candidates.parquet", "contract": "candidates/v1"}}
    },
    "features": {
      "producer": "score",
      "parameters": {"scorer": "example"},
      "inputs": {
        "candidates": {"stage": "candidates", "output": "candidates", "contract": "candidates/v1"},
        "queries": {"file": "build/benchmark/tier1_queries.parquet", "contract": "clean-queries/v1"},
        "structures": {"file": "build/pool/pool.parquet", "contract": "structures/v1"}
      },
      "outputs": {"features": {"path": "features.parquet", "contract": "features/v1"}}
    }
  }
}
```

Relative file inputs resolve under `--input-root`; absolute files are accepted. Stage references must name an
existing output with the exact same versioned contract. Output paths are relative and cannot overlap. Cycles,
unknown configuration fields, and incompatible contracts are rejected before execution. Stage names and experiment
names are labels, not cache dependencies. A stage may replace several earlier stages if it supplies a consumer's
contract; the graph has no mandatory fixed sequence.
The built-in adapters also enforce the candidate, feature, model and prediction contract versions they understand;
matching an upstream declaration alone does not make a new schema compatible with an existing consumer.

## Available producers and contracts

| Producer | Inputs and parameters | Outputs |
|---|---|---|
| `snapshot` | Named files; names and contracts must match outputs. | Immutable copies under the declared output paths. |
| `score` | `candidates`, `queries`, `structures`; `parameters.scorer`; optional `features_*` blocks, library visibility and explicitly mounted model assets. | `features`, contract `features/v1`. |
| `fit` | Training `candidates`, `features_*`, `train_ids`, `exclude_ids`; explicit `features`, `rounds`, `top`. | `model` (`tree-model/v1`), `oof` (`oof/v1`). |
| `predict` | `candidates`, `features_*`, `metric_keys`, `dev_ids`, `exclude_ids`; either `model` input or a `column` parameter. | `predictions`, contract `candidate-order/v1`. |
| `evaluate` | Suite files, all three candidate tables, and both methods' three prediction artifacts. | `evaluation`, contract `evaluation/v1`: the existing evaluator's report bundle. |

Candidate/feature tables are keyed by `(condition, molecule_id, candidate_key)`. Candidate tables also carry
one-based `position`. Feature joins reject duplicate keys, colliding columns and missing rows; explicit NaNs remain
valid missing features. Current candidate tables may carry base features and labels, but scorers receive only the
serving `MoleculeInput`/`Context` interface, never the answer flag. `queries` are already cleaned. `structures` has
`candidate_key` or `molecule_key`, plus `smiles`; only the requested keys are loaded from a large pool.
Feature blocks and prediction artifacts carry `lab.candidates_sha256` Parquet metadata. Consumers require an exact
match to their candidate snapshot, so overlapping keys alone cannot justify reuse after scope, order, tier or
candidate-set changes. Legacy score tables need an explicit provenance-checked import producer before use here.

For a library-dependent scorer, supply `library` and `visibility`. The latter is a Parquet table of unique
`(condition, observation_key)` pairs allowed under the frozen benchmark policy, including twin masking. Empty
visibility for a condition means no visible rows. Construct this artifact using the benchmark's existing condition
rules; the scorer adapter does not infer or relax visibility. `extra` supplies scorer options; `extra_inputs` maps
option names to explicit input aliases for file-valued options. `assets` maps canonical relative asset paths, such
as `build/rankers/glacier/kaggle_dataset/glacier_msg.ckpt`, to explicit input aliases. Assets are individually linked
into a private input tree, and missing assets fail rather than falling back to undeclared shared weights.

The fitting producer uses fixed experiment-specified rounds and settings, molecule-grouped cross-validation, then
a refit on all permitted training rows. It uses the existing XGBoost DMatrix and serving export implementations,
with export equality checked. **This is a new explicit fixed-round recipe**, not an automatic reproduction of
`rankers.stack`'s inner round selection or regrouped augmentation. Set `exclude_ids` to the complete population the
fit must not see, including the final slice, and use tier-2 `train_ids`. Defaults are five grouped folds and the
existing 2:1 class weighting (each class1 condition gets 0.25, class2 gets 2). No development data is used to fit.

Declare any label-fitted columns in `fitted_features`. For every fold k, provide `fold_features_k` covering both
training and test rows and `fold_provenance_k`, a JSON object with `training_molecule_ids` exactly matching that
fold's training population. Both sides of that fold use these values. The final refit uses the full-training
features. As elsewhere in the lab, a recorded declaration cannot prove a historical model's training hygiene.

Prediction uses the existing evaluator's serving-equivalent model, prior, deduplication and tie-ordering code.
Supply `top` and optional `table_tag` to match the exported model. Models declaring `meta.keep_ids` require an
explicit `keep_ids` input binding that population. Prediction artifacts store keyed `stage_order` values and
`lab.selection` Parquet metadata naming the complete eligible population, including molecules absent from retrieval.
They are development ordering artifacts, not Kaggle CSVs.

Evaluation inputs are `suite`, `frozen`, `exclude`, `metadata`, `would_be`, `metric_keys` (or several
`metric_keys_*` files), and `training_exclusion_0`, `training_exclusion_1`, etc. For each of `ordinary`, `kept`,
and `resampled`, supply `candidates_<variant>`, `candidate_<variant>`, and `baseline_<variant>`. The suite and these
explicit input bindings form the reviewed evaluation configuration; changes to that configuration fall under
POLICY.md's separate review of evaluation policy, rather than being candidate model parameters.
Both prediction populations are intersected before comparison; all required groups and missing-retrieval misses
retain the existing evaluator's semantics. The order of multiple metric-key files is the lexical input-name order.

An executable complete example using synthetic inputs, real scoring, grouped training, exported models and the
unchanged evaluator is in `labtools/stage_tests/test_adapters.py`. It also verifies selective reuse after a model
parameter change. Tests require no production datasets:

```sh
/path/to/main/.venv/bin/python -m pytest labtools/stage_tests -q
```

## Identity, publication and trust

A stage recipe binds its producer and local static import closure, declared additional code/assets, relevant
environment, parameters, input content identities/upstream stage identities, and output contracts. `code` is a list
of repository-relative files or directories for dynamic imports and non-Python assets. Score stages automatically
include their scorer package and shipped scorer JSON assets. Shared helpers invalidate their consumers; unrelated
stage implementations, experiment names, owners, timestamps and input locations do not define computation identity.

The store uses `objects/<recipe-hash>/` with an `artifact.json` recording actual output byte hashes and original
producer provenance. Run records separately identify the current experiment and whether each artifact was executed
or reused. This distinguishes **a recipe identity** from **the hashes of its produced bytes**. Producers must be
deterministic for their declared inputs, settings and environment; declare seeds and all meaningful settings. A
producer that depends on a filename must declare that semantic value as a parameter, not rely on its temporary path.

Each recipe has a publication lock. A successful worker is verified, copied to a staging directory, hash-checked,
made read-only and atomically renamed into the store. Concurrent consumers get one complete artifact. Existing
corruption is an error, not an excuse to overwrite evidence. Failed/incomplete attempts are never published.
External inputs and producer code are checked again before accepting new results. This is not an OS sandbox;
custom producer code must respect the declared inputs and private output destinations.

The default store comes from `build/lab/assignment.json`, otherwise the primary checkout's `build/lab/stage-store`.
`lab new` records this shared location automatically. Explicit `--store` overrides it for an invocation.
Never link a whole `build/` or `.venv`. Initial reuse is conservatively limited to the same host and environment.
Cross-machine numerical equivalence, independent model-asset distribution and artifact retention/garbage collection
are separate work. Local evidence publication does not promote a model.

## Extending the graph

For an additional stage use a repository `module:function` producer and declare its `code` dependencies. The worker
calls the function with a JSON-compatible request containing `inputs` (absolute read paths), `outputs` (private
absolute destinations), `parameters`, `workspace`, `input_root`, declared shared `stores`, and output `contracts`. Produce every declared output
or raise an exception. Do not import or execute raw downloaded inputs. New schema versions can coexist; add explicit
adapters or replace a larger graph segment rather than silently coercing incompatible artifacts.

The generic graph imports existing candidate snapshots; the linked recipes add legacy training, verified bundles
and reusable molecular computations. Candidate generation, cleaning and representation training still need their
own explicit producers. Historical fold artifacts remain subject to their recorded provenance and hygiene limits.
The evaluation adapter intentionally remains on the current table-based suite: a genuine retrieval/class-3 or
end-to-end architecture replacement needs the separately reviewed predictions-based evaluation route discussed in
the design. These are additional producers/contracts, not reasons to fix the graph to today's model architecture.

Reuse saves experiment work, not serving computation. A cached result's producer duration describes its original
run; pipeline elapsed time must not be reported as the model's cold inference runtime.
