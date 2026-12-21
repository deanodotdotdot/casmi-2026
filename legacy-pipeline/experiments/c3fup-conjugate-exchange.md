# c3fup-conjugate-exchange: Frozen ranking and clean costs

## Hypothesis

Exchanging one noncore conjugation for another supplies useful ranked answers,
especially for harder would-be-3 molecules, without inflating harmful insertions.

## Outcome

First priority for the next serving integration. All-DEV MRR improves +0.0028 in
both exact and radius-0.7 conditions; the harder proxy improves +0.0027 / +0.0029,
with positive lower limits for both. It gains six / seven harder-proxy molecules
and loses none. All five cost groups have exactly the original channel's per-row
reciprocal ranks. This is zero incremental rank cost, not zero cost versus the
pool-only cross-fit. The additional DEV panel also has positive deltas in both
conditions. No combination with mass-compatible retrieval was evaluated.

## Evidence

[Report](../results/c3_followups/README.md),
[paired tables](../results/c3_followups/tables.md),
[nn_lib distributions for every population and both conditions](../results/c3_followups/novelty.md),
[per-molecule costs](../results/c3_followups/cost_per_molecule.csv), and
[fixed decisions](../results/c3_followups/DECISIONS.md).
Adaptive development evidence, not independent confirmation or a tested pairwise
superiority claim. No Kaggle reading; a public difference below 0.03 would not
establish an improvement.

## Revisit condition

Move the fixed conjugation exchange into the shared serving generator and demonstrate
table/serving parity plus default preservation. A submission needs its own authorized
decision and the repository's submission checks.
