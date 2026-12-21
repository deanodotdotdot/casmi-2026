# mf-losses

## Hypothesis

Individual neutral-loss identities supply useful candidate-specific evidence hidden by frag2's aggregate loss
scores. Add agreement/conflict for each of 15 losses, raw and formula-group-centred: 60 columns, no fitted table.

## Outcome

Negative in the five-fold crossfit2 recipe. Weighted dev delta -0.0015 [-0.0057, +0.0021]; test-like delta
-0.0080 [-0.0175, -0.0007]. Both regrouped variants decline by about 0.012 MRR. The new columns take 0.20% of
training split gain. Neither combination nor second-seed trigger fires. Keep out of the pipeline.
Adaptive development evidence; intervals are nominal. Public-board noise floor 0.03, so these smaller deltas
establish no board difference.

## Evidence

[Report](../results/missing_features/README.md), [paired result](../results/missing_features/losses_seed0.json),
[per-molecule rows](../results/missing_features/losses_seed0_per_molecule.csv),
[feature coverage](../results/missing_features/audit.json), [decision](../results/missing_features/candidate.md).
Code: `predict/scorers/fragdetail.py`, `rankers/missing_features/run.py`. Base `1bd4393`; candidate decision `7277456`.
The subsequent [novelty diagnosis](../results/missing_features/novelty_notes.md) finds -0.0229 [-0.0496, -0.0020]
MRR on regrouped-B molecules with no additional references. The distant-band positive estimate is unresolved
and contains only six no-reference molecules; between-reference-group effect differences remain unresolved.

## Revisit when

Independent adduct/energy-specific positive and negative examples support fold-clean calibrated loss likelihoods,
followed by a gain on regrouped refs-0 lists. Merely expanding binary capability columns is not supported by this
reading. Rare losses have little coverage; agreement/conflict encodings share information.
