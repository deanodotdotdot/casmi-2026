# Round: missing features (8 November 2026)

## Question and starting point

Can candidate-specific information lost by the champion's aggregate fragment scores improve isomer ranking?
The user requested experiments on missing public-notebook features and underexplored records.
Base: `1bd4393` on main; champion remains v20, `merge_rerank_combined3_regroup_top300_poolstruct_t1`.
Use its gap-crossfit2 recipe and five existing molecule folds, not its in-sample dev predictions.

Evidence reviewed: `results/rounds/pc-round.md`, `results/pc/anatomy/`, `results/rankers/frag2/`,
`results/rankers/frag3/`, `results/pc/evidence/`, `results/pc/votes/`, `results/pc/calrefit/`,
`results/gap/crossfit2/`, and the public Rozen notebook's embedded feature code (read, never executed).
The earlier comparison was made from an older checkout: main already contains a calibrated-refit null.

What changes: query-only strength and ranker agreement were null; fragment-vs-similarity disagreements remain.
These candidates add measurements of each candidate's individual fragment matches, rather than transforms of
existing ranking columns. Fragment enumeration, spectra selection, pool and cached champion features stay fixed,
so a gain can be attributed to the additional measurements. No external model or new data is needed.

## Roles and information flow

One agent, isolated worktree `/home/dean/mass-spec-missing-features`, branch `experiment/missing-features`.
Own `predict/scorers/fragdetail.py`, `rankers/missing_features/`, `tests/test_fragdetail.py`,
`results/missing_features/`, this record and `experiments/mf-*`. Shared artifacts are read-only.

1. Implement and verify a shared table/serving scorer for detailed fragment matches and individual neutral losses.
2. Run the two separately specified candidates, each against the same cross-fitted champion baseline.
3. Conditional follow-up: combine only if both candidates have positive expected-board and test-like point estimates.
   Otherwise stop combination work. If one candidate has an expected-board interval above zero, repeat that same
   candidate and the baseline with seed 1; do not tune its settings.

## Reflection after the round

Both candidates failed to improve the fixed crossfit2 recipe. Detail: weighted dev -0.0019 [-0.0058, +0.0014],
test-like -0.0033 [-0.0105, +0.0020]. Individual losses: weighted dev -0.0015 [-0.0057, +0.0021], test-like
-0.0080 [-0.0175, -0.0007]. See the [report](../missing_features/README.md), paired result JSON/CSVs and
[follow-up decision](../missing_features/decision.json). Neither conditional follow-up fired. These adaptive
development deltas are below the public-board noise floor of 0.03 and establish no public-board difference.

Observed bottleneck: both blocks lose ground on regrouped candidate lists; the loss block's small positive
estimates on original lists do not extend to any refs-0 group. The detail block receives 2.24% of training split
gain, the loss block 0.20%; some losses are very sparse. Interpretation: more measurements of the current matches
do not resolve the remaining isomer-ranking errors in this recipe. This does not establish that all fragment
signals are exhausted, or that the public notebook's different enumeration/peak budget would behave the same.

Keep the separation between independent feature hypotheses, the candidate decision before reading, and exact
baseline parity. The baseline refit matched bit-for-bit; all completed evaluator baseline ranks matched archived
ones. Table/serving samples and all overlapping train/reader feature rows matched exactly. Feature generation took
67.8 seconds; the ten-fit batch took about 12.6 minutes alongside verification, with fits/export checks taking
126–326 seconds per fold ([timings](../missing_features/gain_usage.json)).

Process correction: finish runner changes before concurrent evaluation and broad tests. Editing the runner
tripped the source-change guard once for the control and once in a synthetic test. Both passed after source was
frozen; the fitted control model was retained. The isolated worktree also needed a named read-only peak-twins
input for one test. All 1,133 runnable tests pass across the suite and retries, with 33 skips; two MoNA-dependent
files cannot collect because raw archives are absent. The inherited champion parameter pin still fails doctor.
These limitations are recorded in [verification.json](../missing_features/verification.json).

Next evidence: for detail, a fragment-assignment or intensity signal beyond the current cut-based matches with
a gain on regrouped refs-0 lists; for losses, enough independent adduct/energy-specific examples for fold-clean
calibrated likelihoods, again requiring regrouped refs-0 benefit. Do not repeat these column expansions unchanged.
No additional agent roles, submission, champion update or push were needed. Searchable scope/revisit metadata
is in `experiments/mf-detail.learning.json` and `experiments/mf-losses.learning.json`.
