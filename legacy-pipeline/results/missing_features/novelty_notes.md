# What the novelty curves say about the new features

The curves are useful diagnostic axes, but neither block has a convincing beneficial subgroup in the existing
five-fold predictions. The no-additional-reference cohort remains the important weak population, and the new
features do not repair it. This is a retrospective diagnosis, not a new experiment or a threshold-selection study.

## Comparison with the chart

The other agent's local source is
`/home/dean/mass-spec-c3x-manager/results/c3x/manager/novelty/novelty_curve.py` and its `curves.json`.
Its class-1/2 ranks are gap-crossfit2's, the same baseline used in our experiments. We matched the 609 A/B
molecules, excluding the five extra class-1 reference molecules from our original 614-molecule evaluation.
Class 1 therefore has 480 molecules here, compared with 485 in our first report.

All baseline ranks match the chart's cost file exactly. All four similarity-band counts and MRR means reproduce
the chart, within its four-decimal rounding. See [novelty.json](novelty.json), which includes source hashes,
all cuts and joint similarity × reference-count cuts; [per-molecule rows](novelty_per_molecule.csv);
[full tables](novelty_tables.md); and the [analysis plan](novelty_plan.md).

The main definition correction is **no additional reference spectra in the assembled benchmark table**, rather
than no public spectra anywhere or never measured. `benchmark/build.py::describe_molecules` counts non-query
spectra; the query spectra themselves already exist. Under class 2, `benchmark/conditions.py::library_mask`
hides all target-molecule library spectra in both reference-count groups. Thus this split can reflect differences
in data exposure, chemistry, acquisition and documentation; it is not a controlled experiment in access to
target-molecule references. It also does not certify absence from every pretrained model's training data.

The similarity axis uses the archived exact class-3 visibility diagnostic, with tier-1 answer keys and aliases
removed. It is a structural-proximity proxy, not the actual nearest visible structure under every class-1 query.
The class-3 curves use candidate-generation channels (including offset seeds), whereas these two feature trials
rerank existing candidate lists in classes 1/2. Their class-3 benefit cannot be inferred from these comparisons.

## Reference coverage separates useful-looking gains from the target failures

Per-molecule MRR changes, not the weighted board proxy from the first report:

| Class / additional references | n | Baseline MRR | Detail delta [95% CI] | Loss delta [95% CI] |
|---|---:|---:|---:|---:|
| Tier A, present | 328 | 0.9041 | +0.0002 [-0.0089, +0.0098] | +0.0053 [-0.0015, +0.0129] |
| Tier A, none | 51 | 0.7155 | -0.0053 [-0.0274, +0.0083] | -0.0161 [-0.0474, +0.0060] |
| Tier B regrouped, present | 152 | 0.6705 | -0.0083 [-0.0227, +0.0049] | -0.0062 [-0.0213, +0.0077] |
| Tier B regrouped, none | 78 | 0.3791 | -0.0127 [-0.0374, +0.0050] | -0.0229 [-0.0496, -0.0020] |

Tier B is the mean of kept/resampled reciprocal ranks **within each molecule**, so the two variants do not double
the sample size. Loss features' slight positive estimate on ordinary tier-A lists is in the reference-covered
population. Both blocks have negative estimates in each no-reference class-2 group.

The loss block's decline within the 78 no-reference B molecules has a nominal interval below zero. However,
the difference in its effect between no-reference and reference-covered B molecules is -0.0167
[-0.0466, +0.0091]. The equivalent tier-A interaction is -0.0214 [-0.0523, +0.0019]. Neither establishes that
reference coverage itself changes the feature's effectiveness. The distinction between a subgroup decline
and an interaction matters.

## Structural proximity suggests fragility, not a demonstrated rescue of close isomers

| Tier B regrouped similarity band | n | Detail delta | Loss delta |
|---|---:|---:|---:|
| <0.5 | 63 | -0.0084 | +0.0051 |
| 0.5–0.7 | 98 | -0.0055 | -0.0162 |
| 0.7–0.85 | 55 | -0.0171 | -0.0206 |
| >=0.85 | 14 | -0.0179 | -0.0238 |

The tentative direction is more damage with close relatives. The pooled near-minus-far feature effects on
regrouped B are -0.0106 [-0.0426, +0.0149] for detail and -0.0134 [-0.0449, +0.0117] for losses; neither is
resolved. On tier A's closest band the detail block declines by -0.0287 [-0.0798, -0.0011], with only 22 molecules.
These observations do not support a claim that the added detail solved look-alike competition. Library proximity
is also not a direct count or difficulty measure of the same-formula candidates in a particular list.

The possible positive pocket is loss features on distant regrouped B molecules: +0.0051 [-0.0094, +0.0194].
Of its 63 molecules, 57 have additional references; only six have none. That six-molecule cell reads +0.0139
[0.0000, +0.0417], with one improvement and no declines. It cannot support a useful routing threshold or a claim
of generalization to structurally distant, unreferenced test molecules. The full joint grid is preserved rather
than selecting this cell for another model.

## Limits and next use

Only 15 of the 78 no-reference B molecules change with either block. For losses, three molecules account for
81.2% of the total negative movement (before subtracting gains); for detail, 88.1%. Both blocks demote
`b1_800f132d` from mean RR 1 to 1/3 and `b1_a00e4a7d` from 1 to 1/2. See [case summary](novelty_cases.json).
This concentration and the single fitted seed make a broad mechanistic claim premature. The trial measures each
block through a complete ranker refit; it does not identify which individual column caused a demotion.

Keep the no-reference class-2 groups as primary targets for future feature experiments, with the joint novelty
grid as a diagnostic and explicit checks for breaking already-correct rankings. Investigate the few large
demotions before adding more columns. Any production query-level routing rule needs observable signals such as
candidate ambiguity or spectrum evidence: these diagnostic bins use the true molecule, which is unavailable at
prediction time. A candidate-specific novelty feature would be a separate hypothesis.

No new fitting or class-3/final-slice evaluation was performed. Bootstrap: 4,000 paired molecule resamples,
seed 20261108; between-group interactions use independent samples. Intervals are exploratory, conditional on
seed-0 fitted models and unadjusted across many cuts. These development observations establish no public-board
improvement; the recorded public-board noise floor is 0.03. The original decisions to exclude both blocks stand.

Reproduce with `MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python -I
rankers/missing_features/novelty.py` from this worktree. Completed evidence is protected from overwrite.
