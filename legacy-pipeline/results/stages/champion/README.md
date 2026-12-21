# Champion stage verification

Development only, on 5 November 2026. [POLICY.md](../../../POLICY.md) applies. No final-slice evaluation, promotion,
submission, model replacement or suite change was performed.

[Evaluation parity](evaluation.json) is exact for the five required readings, all slices, every per-molecule paired
value and the 1,619-molecule selected population. [Ordering parity](ordering.json) independently compares all candidate
ranks in the evaluator's class1/class2 conditions: 940,665 ordinary rows, 64,996 kept rows and 64,996 resampled rows,
with zero differences. The staged champion compared against itself completed with zero deltas and correctly failed
the strictly-positive promotion gate (exit 2).

| Required group | Molecules | MRR@25 |
|---|---:|---:|
| class1 with references | 485 | 0.9148494153703053 |
| class2 would-be A | 379 | 0.8469689496665316 |
| class2 would-be B | 230 | 0.7589195707673969 |
| regrouped kept | 230 | 0.578880074032248 |
| regrouped resampled | 230 | 0.5564201311618191 |

The independently invoked reference was `lab evaluate --experiment experiments/stage-champion.json --input-root
/Users/dean/dev/mass-spec --output build/lab/stage-champion/authoritative-dev`. The staged run used the completed
baseline bundle `5733054866fa057427d4ad8d0a4d522177c336af3aca6fdbcc522a325d44b6b8`; its 94 asset records are identical
to the final bundle `5cd6ae6d28a95e661adf6ff91544068c2b665ed334de1f625535cd814ab4f544` (the final manifest also binds
publisher code/environment). Exact private result/run paths and SHA256 values are in the JSON evidence.

[Real training parity](training.json) uses the first 20 permitted tier-2 molecules, all 92 features, complete ordinary
and resampled candidate groups (25,185 and 5,037 rows), and historical source-fold frag2 values. This is a bounded
12-round wiring test, not a new champion training run. The original legacy functions and the stage adapter chose
identical fold/refit rounds and produced exactly equal OOF margins. Exported-model maximum absolute error was 0.
The full 800-round champion training graph is executable/plannable, but a full historical model refit was unnecessary
for this orchestration change and was not run. Historical fitted-feature trust limitations remain explicit in the bundle.

Reproduce the ordering and training checks with `python -m labtools.recipes.verify_ordering` and
`python -m labtools.recipes.verify_training`; each module documents its arguments. Scorer recomputation evidence is
recorded separately after all actual scorer stages complete. Cached stage timing is not a serving-runtime measurement.

[Actual scorer recomputation](scorers.json) passed for all 12 scorer/variant blocks: ordinary complete candidate groups
for one clean dev A and one B molecule (3,000 rows across five conditions), plus 300 kept and 300 resampled rows.
All 63 extra features (frag2 22, analogue 12, GLACIER 7, poolstruct 22) exactly match the pinned imported values,
including NaNs. GLACIER used four threads and first-100 scope. No preexisting simulation cache was mounted.

This check exposed an orchestration performance defect: object-array `np.isin` made library visibility membership
quadratic. A process sample showed repeated object comparisons. The root's `f7f8dc3` replaces that membership check
with the benchmark's hash-set approach; actual analogue equality verifies its semantics. The identified worker was
interrupted to fix this defect, and its incomplete run remains recorded. It was not killed for memory or a process cap.
The completed run is `build/lab/stage-champion/scorer-check-fixed/runs/champion-scorer-parity/
pipeline-87fa1dd73327424ca1973b1a7f500d9e/run.json` in the champion worktree.

Final checks: `lab check` passed 10 contract/raw-input parity tests; `pytest labtools/recipe_tests labtools/stage_tests`
passed all 30 tests (47.63 s). `lab doctor --code-only` passed 37 checks with the pre-existing pinned-code drift warning.
`git diff --check` passed. These records and the exact commands are in [provenance.json](provenance.json).
