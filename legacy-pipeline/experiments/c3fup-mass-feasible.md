# c3fup-mass-feasible: Expanded ranking, costs and serving

## Hypothesis

The first 20 precursor-compatible references from a deeper spectral search improve
ranked class-3 answers beyond the original screen, with manageable insertion costs.

## Outcome

Persisted as an opt-in v20-based serving candidate. On all 2,146 DEV molecules,
frozen-channel MRR improves by +0.0062 exact and +0.0052 at radius 0.7; both intervals
exclude zero. The harder would-be-3 proxy improves +0.0014 / +0.0011 with intervals
including zero. Incremental costs versus the original channel are −0.0036 on
class2_B and −0.0047 / −0.0045 on regrouped kept/resampled. Keep experimental;
conjugate exchange is now the stronger next priority for the harder proxy.

## Evidence

[Report and fixed recipe](../results/c3_followups/README.md),
[paired tables](../results/c3_followups/tables.md),
[nn_lib distributions for both conditions and every panel](../results/c3_followups/novelty.md),
[validation](../results/c3_followups/validation.json), and
[fixed decisions](../results/c3_followups/DECISIONS.md).
Adaptive DEV evidence only. Original-screen probabilities and reciprocal ranks
match exactly; default serving is unchanged and the new candidate passes its
subset check. No Kaggle reading; public differences below 0.03 do not establish
superiority.

## Revisit condition

A fixed gating or insertion proposal that preserves class-3 gains while reducing
cross-fitted B/regrouped costs. Report the harder proxy and both novelty conditions;
do not choose a threshold on this completed reading and call it confirmation.
