# staged-experiments

## Hypothesis

Stage-specific immutable artifacts let experiments reuse unaffected computations across worktrees without changing evaluation semantics.

## Outcome

Implemented dependency planning and execution through `lab plan` and pipeline `lab run`, with independently keyed,
immutable stage outputs, source/input verification, publication locks, resumability and registered jobs. Added snapshot,
serving-scorer, fixed-round grouped fitting, development ordering and existing-evaluator adapters. Feature and prediction
artifacts bind their candidate snapshot; prediction metadata preserves the eligible population and missing-retrieval misses.

The synthetic end-to-end loop matches the existing evaluator. Changing fitting rounds reuses training/development feature
blocks and baseline predictions. This is orchestration work, not a new scored model or champion promotion. The fitting
adapter is an explicit fixed-round recipe, distinct from legacy stack round selection. Existing candidate snapshots are
inputs; candidate generation, shared simulation caches and a general predictions-based judge remain follow-up producers.

## Evidence

- Base: `891f76220ccdb912e639a6e46c364135536ef55b`; implementation and this note are committed together.
- `labtools/stage_tests/`: 14 passing tests covering real synthetic scoring/fitting/evaluation, reuse, dependencies,
  candidate binding, population intersection, concurrency, corruption and failed-run recovery.
- Full suite: 701 passed, 27 skipped. `build/lab/verification/run_tests.py` explicitly points legacy cleaning and twin-cache
  readers at shared read-only inputs while retaining private outputs. Initial collection/missing-cache failures were setup
  dependencies; the final complete run passes.
- `lab check`: 10 passed. `lab doctor --code-only`: 38 checks passed. The shipped example plan resolves real shared inputs
  without running any producers. No new production benchmark or held-out evaluation was run.
- Local verification record: `build/lab/verification/result.json`, SHA-256 `e6b2170c34fd29b616f72608116cd8f051cebb51c0b5d97b5155cdb21f3aea19`.
- Usage and contracts: `docs/workflows/stages.md`; initial example: `experiments/stages-example.json`.

## Revisit when

Add a producer when an experiment needs a missing boundary (candidate generation, fold-feature production, representations,
or simulation reuse). Extend evaluation separately when an experiment changes retrieval or class-3 generation. Consider
portable environments and finer dependency scopes only with evidence that the broader reuse preserves results.
