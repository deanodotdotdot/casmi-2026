# Missing fragment information: two negative development experiments

Neither feature block improved the cross-fitted champion recipe. Keep both out of the submitted pipeline.
The fixed follow-up rules triggered neither combination nor seed-1 replication ([decision.json](decision.json)).
These are adaptive development readings, not independent confirmation. The public-board noise floor is 0.03;
these smaller development deltas do not establish a public-board difference.

## What was tested

The [candidate decision](candidate.md) was committed as `7277456` before comparative readings. Starting point:
main `1bd4393`, v20's 92-feature recipe, with the existing GLACIER features retained.

- **mf-detail, 28 columns:** linear and square-root explained intensity at 5/12 mDa with a 10 ppm floor;
  top-3/5/10 peak coverage; high/low-mass explained intensity; one-cut and two-cut-only contributions;
  absolute and signed matched-fragment mass residuals; unshifted-match share. Each has a raw and
  heavy-atom-formula-group-centred column.
- **mf-losses, 60 columns:** separate agreement/conflict evidence for each of frag2's 15 diagnostic losses,
  raw and formula-group-centred. Observed strength is averaged over usable spectra. Capability uses the
  existing structure rules; there is no newly fitted loss table.

Both use the shared [fragdetail scorer](../../predict/scorers/fragdetail.py), frag2's fragment enumeration,
40-peak selection, carriers and hydrogen shifts (-1/0/1). This tests additional measurements of existing
fragment evidence. It does not reproduce the public notebook's entire fragment generator or peak budget,
or introduce another neural structure-to-spectrum model.

The underexplored distinction from prior work: frag3 changed fragment chemistry; pc-evidence added query-only
strength; pc-votes aggregated existing model ranks. Here the inputs describe each candidate's actual matches
and individual loss identities. The newer pc-calrefit null was reviewed and not repeated.

## Comparison and results

Five existing molecule folds; 609 GLACIER-clean A/B development molecules plus five class-1-only reference
molecules evaluated with fold 0. Each model trains on tier 2 plus the other four tier-1 folds, with 720 rounds,
seed 0, eight XGBoost threads and regrouped lists carrying 0.2 of class-2 weight. Each fold is compared directly
with its saved gap-crossfit2 model. No final-slice or class-3 evaluation was performed.

| Added block | Weighted dev delta, p2B=0.2 [95% CI] | Test-like weighted delta [95% CI] |
|---|---:|---:|
| Detailed matches | -0.0019 [-0.0058, +0.0014] | -0.0033 [-0.0105, +0.0020] |
| Individual losses | -0.0015 [-0.0057, +0.0021] | -0.0080 [-0.0175, -0.0007] |

Sources: [detail_seed0.json](detail_seed0.json), [losses_seed0.json](losses_seed0.json); exact paired rows in
[detail CSV](detail_seed0_per_molecule.csv) and [loss CSV](losses_seed0_per_molecule.csv).
Weighted dev = 0.19 × class1_refs + 0.28 × class2_A + 0.20 × mean(regrouped kept, resampled), with a joint
molecule bootstrap preserving group overlap. Test-like uses class2_A refs-0 (51 molecules), regrouped refs-0
(78 molecules), the same class1_refs term, and weights 0.19/0.28/0.16. Its disjoint populations are bootstrapped
independently. No class-3 gain is assumed. All intervals are nominal and unadjusted for adaptive experimentation.

| Group | n | Baseline MRR | Detail delta [95% CI] | Loss delta [95% CI] |
|---|---:|---:|---:|---:|
| Class 1, references | 485 | 0.9346 | +0.0013 [-0.0043, +0.0074] | +0.0011 [-0.0060, +0.0085] |
| Class 2 A | 379 | 0.8787 | -0.0006 [-0.0092, +0.0080] | +0.0024 [-0.0049, +0.0102] |
| Class 2 B | 230 | 0.8168 | +0.0022 [-0.0119, +0.0164] | +0.0058 [-0.0049, +0.0169] |
| Regrouped, kept | 230 | 0.5866 | -0.0056 [-0.0185, +0.0053] | -0.0118 [-0.0258, +0.0002] |
| Regrouped, resampled | 230 | 0.5568 | -0.0140 [-0.0286, -0.0007] | -0.0120 [-0.0267, +0.0014] |

Both blocks lose ground under regrouping. Loss features show small positive estimates on the original lists,
but no positive estimate on any refs-0 group. This does not support adding the features to the current recipe.

The trees used the detail block for 2.24% of training split gain and the loss block for 0.20%
([gain_usage.json](gain_usage.json)). Centred high-mass, one-cut and top-peak coverage lead the detail block;
water loss leads individual losses. Split gain describes training usage, not predictive benefit.
Some loss capabilities are sparse: phosphate-loss agreement is nonzero for 0.013% of candidate–query pairs
([audit.json](audit.json)). Agreement/conflict columns also share information, and their centred forms have
opposite signs. A null here does not reject all loss models or all fragment features.

## Verification and reproduction

- Baseline fold-0 refit and booster/export predictions match exactly: maximum absolute difference 0.
  Every candidate fold reproduces the saved baseline's per-molecule ranks and reciprocal ranks.
  See [control.json](control.json) and each arm's `fits` records.
- The build covers 381,216 candidate–query pairs across 1,313 molecules in 67.8 seconds. Sampled serving/table
  values match exactly; all 360,948 ordinary and 64,996 resampled overlapping training/reader rows match exactly.
  Source hashes, feature names and checks are in [prep.json](prep.json) and [audit.json](audit.json).
- Four scorer tests cover errors, loss capability, order invariance, missingness and the scorer interface.
  Across the broad suite and failed-test retries, all 1,133 runnable tests pass, 33 skip; two additional files
  cannot collect because MoNA raw archives are absent. `lab check`: ten passes. Full details and the inherited
  champion-pin doctor limitation are in [verification.json](verification.json).

Run from this worktree with `MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec` and
`/home/dean/mass-spec/.venv/bin/python -I rankers/missing_features/run.py`:

1. `prep`, then `audit`.
2. `fold control 0` and `batch detail losses` (eight numerical threads per fit; independent folds fill the cores).
3. `report detail`, `report losses`, then `conclude`.

Outputs are private under `build/missing_features`; shared inputs remain read-only. Completed outputs are
not overwritten. Folds and input frames come from `mass-spec-gap-crossfit2/build/gap_crossfit2`, with hashes
recorded above. Runtime for training plus export verification was 126–326 seconds per candidate fold;
the full ten-fit batch took about 12.6 minutes, with concurrent test work (individual timings in the JSON).

## Revisit conditions

For detail features, first demonstrate an assignment or intensity signal beyond the current cut-based fragment
matches, and require a benefit on regrouped refs-0 lists. Increasing the number of measurements of the same
matches has now been tested in this recipe.

For individual losses, first establish enough independent, adduct/energy-specific positive and negative examples
to fit calibrated likelihoods, with supervision excluding the scoring fold. Require improvement under regrouping
and on refs-0 before expanding the loss taxonomy. The present binary capability/strength encoding provides no gain.

No submission, champion change or push was made. See the [round reflection](../rounds/missing-features.md).

The user's subsequent novelty-curve question is analysed in [novelty_notes.md](novelty_notes.md): paired feature
deltas by the same structural-similarity bands, reference coverage and their joint cuts. The chart's class-1/2
baseline is reproduced. Neither block gains on the no-additional-reference class-2 groups; no convincing
positive novelty subgroup changes the original decision.

## Main integration and cleanup

Merged into `main` as `e501cb0`; the experiment branch and worktree were removed at the user's request.
Models, feature tables, full evaluator records and logs are preserved under
`/home/dean/mass-spec-artifacts/missing-features/`. Replace the historical
`/home/dean/mass-spec-missing-features/build` prefix with
`/home/dean/mass-spec-artifacts/missing-features/build` when locating these payloads.
Every archived regular-file hash was verified after the move; historical manifests remain unchanged.

The post-merge suite passed 1,140 tests, skipped 26, and had the two known MoNA-related collection errors.
See the [integration and cleanup receipt](main_merge.json) and [test log](main_merge_tests.log).
