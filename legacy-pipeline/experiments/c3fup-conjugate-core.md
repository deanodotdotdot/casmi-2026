# c3fup-conjugate-core: Frozen ranking and clean costs

## Hypothesis

A noncore conjugation edit combined with a core edit turns the earlier reach gains
into useful ranked class-3 answers.

## Outcome

All-DEV MRR improves +0.0021 under both exact and radius-0.7 conditions, with positive
lower limits. The harder proxy gains only +0.0008 / +0.0008, with intervals including
zero. Extra costs versus the original channel include −0.0030 on class2_B and
−0.0023 on each regrouped condition. Deprioritize relative to conjugate exchange;
the additional reach alone is not enough to justify the observed cost tradeoff.

## Evidence

[Report](../results/c3_followups/README.md),
[paired tables](../results/c3_followups/tables.md),
[nn_lib distributions in exact and radius conditions](../results/c3_followups/novelty.md),
[per-molecule class-3 readings](../results/c3_followups/class3_per_molecule.csv),
and [fixed decisions](../results/c3_followups/DECISIONS.md).
Adaptive DEV evidence; no independent confirmation, final slice or Kaggle read.
A public-score difference below 0.03 would not establish superiority.

## Revisit condition

An explicit ranking or insertion hypothesis addressing the lost molecules and
class-2 costs. Fix that candidate before a separate read; keep both novelty
conditions and cross-fitted costs in the comparison.
