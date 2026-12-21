# c3r11-exchange-backfill: Preserve shallow exchange lists

## Hypothesis

Conjugate exchange with deep mass-compatible fallback only after empty generation
retains exchange's harder-proxy gains while limiting extra costs.

## Outcome

All-DEV MRR improves over plain exchange by +0.0017 exact / +0.0013 radius, with
positive lower limits, but falls −0.0016 / −0.0012 against mass. Harder-proxy MRR
is 0.0083 / 0.0036. B/regrouped cost increases versus exchange remain significant.
The fallback restriction does not solve the cost tradeoff; do not advance it.

## Evidence

[Report](../results/c3_round11/README.md), [paired tables](../results/c3_round11/tables.md),
[exact/radius nn_lib distributions](../results/c3_round11/novelty.md), and
[fixed decisions](../results/c3_round11/DECISIONS.md). Adaptive DEV only, no Kaggle
reading. A public difference below 0.03 would not establish superiority.

## Revisit condition

A candidate-evidence or pool-confidence decision with clean fitting and explicit
cross-fitted cost comparisons, rather than another empty-generation rule.
