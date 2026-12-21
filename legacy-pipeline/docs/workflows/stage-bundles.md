# Reusable champion baseline bundle

Follow [POLICY.md](../../POLICY.md) and [the stage workflow](stages.md). This bundle is a local, immutable
snapshot for experiments. It does not promote a model, score a final slice, or prove historical training hygiene.

Use the interpreter printed by `lab bootstrap`. The reviewed local pointer is
[`results/stages/bundles/published.json`](../../results/stages/bundles/published.json). `champion-baseline` resolves
that pointer, checks its manifest hash, and verifies every generated and externally referenced asset before planning.

```sh
/path/to/main/.venv/bin/python -m labtools.bundles verify champion-baseline
/path/to/main/.venv/bin/python lab plan --experiment experiments/bundle-example.json --store /path/to/local-stage-store
/path/to/main/.venv/bin/python lab run --experiment experiments/bundle-example.json --store /path/to/local-stage-store
```

The example orders the kept development candidates by their existing `poolstruct_np` feature. It demonstrates feature
reuse; it is not the champion method or a recommended model. Champion inference/training constructors consume the same
bundle through the [champion stage workflow](champion-stages.md). The bundle keeps missing-retrieval populations in
explicit ID files rather than inferring a population from candidate rows.

To change only that ordering stage, add this field to the example wrapper:

```json
"overrides": {"predict_kept": {"parameters": {"higher_better": false}}}
```

The runner reuses the candidate, feature, and policy artifacts and reruns the ordering stage. To replace an existing
feature computation, use `{"replace": {"producer": "score", "parameters": {...}, "inputs": {...}, "outputs": {...}}`
for its stage name. Replacement output names and contracts must match. Regular feature stages expose only `features`,
so the ordinary `score` producer can replace them directly. Their audit JSON has a separate `_provenance` stage.
Additional `stages` cannot silently replace a bundle stage. Unknown fields, unknown overrides, missing assets and changed
bytes are errors. Changing one stage's parameters does not change the recipes of other stages.

## Python API and artifacts

`labtools.bundles.locate(name_or_manifest, relative_to=None)` resolves the reviewed pointer or an explicit path.
`resolve(manifest, overrides=None, target=None, name=None, stages=None)` verifies the bundle and returns a normal
version-1 graph. `resolve_experiment(path, doc)` expands the compact wrapper used by `lab plan/run`.
`ref(stage, output, contract)` makes an input binding. There are no mandatory stages: consumers use only their dependency
closure, and can attach a new model or replace a whole subgraph while preserving the contracts they consume.

| Stages | Outputs |
|---|---|
| `candidates_ordinary`, `candidates_kept`, `candidates_resampled` | `candidates`, frozen tier1 minus final |
| `features_{scorer}_{variant}` | `features`, for frag2/glacier/analogue/poolstruct and the three dev variants |
| `candidates_t2_ordinary`, `candidates_t2_resampled` | `candidates`, frozen tier2 intersected with champion keep IDs |
| `features_t2_{scorer}_{variant}` | `features`, full-table values for training/refit |
| `features_t2_frag2_oof_{variant}` | `features`, `provenance`, historical source-fold test values |
| `model` | Exact pinned champion `model` JSON |
| `policy` | `suite`, `frozen`, `frozen_t2`, `exclude`, `metadata`, `would_be`, `metric_keys`, `keep_ids`, `dev_ids`, `train_ids`, `train_exclude_ids`, `exclude_keys`, `exclude_alias_keys`, `alias_keys_t1`, `alias_keys_t2`, `merge_parameters` |
| `queries_t1`, `queries_t2` | `queries` restricted to the respective permitted population |
| `visibility_t1`, `visibility_t2` | `visibility`, unique allowed condition/observation pairs |
| `folds` | Original `folds` JSON, `train_fold0`…`train_fold4`, `test_fold0`…`test_fold4`, `losses_fold0`…`losses_fold4` |
| `library`, `structures`, `twins` | `library`, `structures`, `twins` |
| `glacier_asset`, `analogue_asset`, `frag2_asset` | `checkpoint`, `structures`, `losses` respectively |

The manifest records contract, SHA256, size and storage location for every asset, plus source implementation hashes and the current publication environment,
source bindings, population counts and candidate source identities. Candidate positions, order, base values and tier
labels are preserved. Library visibility calls `benchmark.conditions.library_mask` with explicit frozen and twin inputs;
all tier query spectra and twins remain hidden. Training exclusions retain both representation key lists and all tier1
IDs. No tier2 kept top300 tables exist in the source checkout; this absence is recorded, and the bundle uses the
champion's existing resampled training variant.

## Legacy import trust and checks

The importer is `labtools.stages.import_features:run`. Inputs are `bindings`, `source_candidates`, `candidates`,
`legacy_features`, `legacy_record`, plus `derivation_source` for poolstruct and `population_ids` for historically cohort-restricted files. Parameters contain only `binding_id`.
Outputs are `features` and optionally `provenance`. The reviewed byte pairings live in
[`source-bindings.json`](../../results/stages/bundles/source-bindings.json).

Each source hash must match the reviewed inventory. Champion data/model/parameter/suite/frozen pins are also checked
when that inventory is captured. The importer checks historical table/scorer/version/columns/scope/count declarations,
unique non-null keys, exact full source-key coverage, complete target rows and finite-or-NaN values. GLACIER tier2 sidecars declare a restricted molecule file; its pinned bytes define that source scope before the complete-key check. The target must
be an unchanged whole-molecule subset of its source: reordering rows, changing tiers, truncating candidate groups,
adding columns or changing base values fails. The emitted feature metadata binds the exact target candidate bytes.
Consumers then reject reuse for a changed candidate snapshot even when keys overlap.

Older scorer sidecars lack candidate and asset hashes. Therefore the reviewed candidate/feature pairing is a
present-day baseline snapshot, not proof of its original execution. The importer cannot admit arbitrary new pairs by
matching their keys. Expanding the inventory requires an explicit reviewed provenance change; do not regenerate it to
silence a failed hash check. Tier2 pairings are newly inventoried current bytes with historical sidecars, because the
champion data pin covers dev tables. Poolstruct has stronger derivation evidence: its sidecar names a source MD5, which
must match the pinned poolprior file, and selected feature values must exactly equal the renamed source-column projection.
Held-out numerical feature values are excluded by Parquet predicates throughout import; full-file hashing and key-only
scope checks do not compute held-out scores.

Fold verification checks the historical base-table MD5, complete molecule partition, complementary train/test lists,
tier membership, and absence of all tier1 IDs. Every OOF row belongs to its declared source test fold, disjoint from
that fold's training IDs. Combined OOF values may differ from the full features only in the three frag2 loss columns.
The historical loss file's `fitted_on` declaration names the expected train list. This confirms available records and
current disjointness; it does not independently refit the loss tables or prove that a historical process obeyed them.
The provenance marks this limitation, and records source folds separately from a newly restricted stack's CV folds.

## Publish, relocate and inspect

On a compatible checkout with reviewed source bytes available:

```sh
/path/to/main/.venv/bin/python -m labtools.bundles publish --input-root /path/to/main
```

Publication verifies the committed source inventory, creates outputs under the current checkout's private
`build/lab/bundles/`, freezes source code/bindings/environment before work and checks them again after work, rechecks source data, and atomically publishes `build/lab/bundles/<id>/bundle.json` with read-only files.
An incomplete attempt stays private under `.publishing-*`; it is never a completed bundle. Existing completed bytes
are never overwritten. A mismatching source fails rather than silently refreshing provenance.

The generated baseline data is bundled; large library/pool/checkpoint inputs remain explicit, pinned, read-only source
references. A relocated bundle still needs those exact sources. They are recorded relative to the input root (bundles published
before 5 November 2026 recorded absolute paths), so copy the whole `<id>` directory to another machine's
`build/lab/bundles/<id>`, put the sources at the same paths under its checkout, and run `verify`
([pipeline stages](pipeline-stages.md#the-champion-graph-on-the-remote)). After
verification, update the local `published.json` pointer's `manifest` and `manifest_sha256` to that file. There is no
whole-build or environment symlink. Cross-machine numerical equivalence and remote distribution are outside this bundle.

Run `python -m pytest labtools/bundle_tests -q` for scope, tamper, key, derivation, visibility and resolver checks.
Committed publication and reuse evidence is in [`results/stages/bundles`](../../results/stages/bundles/).
