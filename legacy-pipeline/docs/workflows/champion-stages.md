# The real champion as reusable stages

This workflow applies [POLICY.md](../../POLICY.md). `experiments/champion-pipeline.json` is a compact executable
recipe for the current top-300 champion, using the verified local [baseline bundle](stage-bundles.md). The named
builder in `labtools/recipes/champion.py` expands it into ordinary stages: three candidate tables, four real scorer
blocks for each, the exported model, registered serving parameters, explicit populations and the unchanged dev suite.
The default imports the verified existing feature values; it does not pretend to have recomputed their historical fits.

After publishing the bundle according to its workflow (or copying its directory and sources to this machine,
[pipeline stages](pipeline-stages.md#the-champion-graph-on-the-remote)), run:

```sh
/path/to/main/.venv/bin/python lab plan --experiment experiments/champion-pipeline.json --input-root /path/to/main
/path/to/main/.venv/bin/python lab run --experiment experiments/champion-pipeline.json --input-root /path/to/main
```

The five readings remain class1 with references, class2 would-be A/B, and regrouped B with kept/resampled counts.
The final slice is excluded before prediction. The champion's GLACIER-clean population is explicit, as are missing
retrievals, metric-key deduplication, the registered prior/leader settings, the 92-feature order and top-300 scope.
GLACIER scores only its first 100 positions and uses four threads. An unchanged champion compared with itself
**completes and fails promotion**: the required improvement is strictly positive. `lab run` therefore exits 2.

To actually recompute scorer features, copy the small config and add, for example:

```json
"parameters": {"recompute_scorers": ["poolstruct"], "threads": 4}
```

Supported names are `frag2`, `glacier`, `analogue`, `poolstruct`. These are real `score` producers. Frag2 binds the
loss table; GLACIER binds its checkpoint; analogue binds its structures and benchmark visibility, including query
spectrum twins. The baseline still uses imported values. The same option can recompute all four. Stage overrides
can replace a producer while preserving its output contract; the ordinary planner reports the invalidated consumers.

## Explicit legacy training

`experiments/champion-training-pipeline.json` adds `labtools.stages.stack_fit:run` and evaluates its refit against the
pinned champion. This is potentially substantial local training; use `lab plan` first. It preserves `rankers.stack`:

- The same ordered 92 features, fixed depth 4/minimum child weight 10, rank:ndcg, seed 0 and 2:1 query weighting.
- Five outer molecule-grouped folds drawn on ordinary rows; regrouped copies stay in their molecule's fold.
- Resampled regrouped queries have weight `2 * .2 / (1 - .2) = .5`, with their own query IDs.
- A grouped 20% inner split chooses the best ndcg@25 round among 800 rounds, then refits all permitted rows.
- All validation-molecule queries participate in the inner metric, matching the champion's `plain_validation=false`.

The adapter also supports `retier_train=keep` and plain-only fitting. The existing fixed-round `fit` producer remains a
separate protocol. The published production bundle currently has ordinary/resampled tier-2 top-300 tables, so running
a kept recipe requires producing and explicitly binding its missing tier-2 kept tables first.

The legacy fitted-feature protocol is explicit: full frag2 values on training/refit rows, source-fold frag2 values on
outer test rows. Source folds may differ from the clean subset's outer folds, as in the historical stack. Artifact
hashes, complete keyed coverage, source train/test disjointness, the full tier-2 universe, and exclusion of all tier-1
molecules are checked. Historical loss-table declarations are recorded evidence, not proof that historical fitting
honored them. This adapter does not claim the stricter nested fitted-feature protocol of the fixed-round producer.

The recipe reproduces the procedure; a new full refit is not assumed byte-identical to the historical 601-tree export
without measuring it. The existing champion/model/suite hashes are unchanged. Training emits the model, keyed OOF
margins, chosen rounds, outer folds, and inner populations under the private stage store.

## Verification

Targeted numerical tests compare the adapter directly with the original legacy fit/CV functions for ordinary,
kept/resampled augmentation and plain-only validation, and test leakage/provenance rejection:

```sh
/path/to/main/.venv/bin/python -m pytest labtools/recipe_tests -q
```

`python -m labtools.recipes.verify scorers --bundle champion-baseline --output build/lab/scorer-check` recomputes all
four scorers on complete candidate groups for one clean dev A and one B molecule, including both regrouped tables.
It compares every feature value, including NaNs, to the pinned baseline blocks. These IDs were selected by stratum,
not by observed score. The script has no held-out target.

For a completed staged evaluation, `python -m labtools.recipes.verify evaluation --staged-result <result.json>
--input-root /path/to/main --output build/lab/evaluator-check` runs the authoritative existing evaluator directly and
requires exact equality of all five readings, slices, per-molecule paired values, promotion and selected population.
Private output paths and measured evidence are recorded under `results/stages/champion/`.

The bounded real-data training check is also reproducible without a full refit:

```sh
/path/to/main/.venv/bin/python -m labtools.recipes.verify_training \
  --bundle champion-baseline --output build/lab/training-check
```

It checks the first 20 permitted tier-2 molecules and all their candidate rows at a 12-round test ceiling against the
original legacy functions. This ceiling is only a wiring-test setting, not a candidate selected on development data.
`labtools.recipes.verify_ordering` independently checks every candidate rank in all three evaluator variants against
`score_frame`; the committed evidence reports 1,070,657 exact rank matches.

The baseline model and feature nodes are pinned independently before candidate overrides are applied. Replacing
`model` or a `features_*` stage changes candidate consumers only; the baseline stays fixed and unchanged bytes share
cache objects. Candidate recipes cannot override `baseline_*` stages.
