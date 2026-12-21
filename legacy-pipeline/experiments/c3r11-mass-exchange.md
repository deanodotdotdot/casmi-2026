# c3r11-mass-exchange: Combine retrieval and conjugation exchange

## Hypothesis

Selecting precursor-compatible references with the conjugate-exchange edit table
combines the broad mass-retrieval gains and the harder-proxy exchange gains.

## Outcome

All-DEV MRR exceeds round-10 mass by +0.0006 exact / +0.0009 radius, with both
intervals spanning zero. Harder-proxy MRR is 0.0083 / 0.0038. Cost differences
against mass are uncertain; B/regrouped costs remain greater than plain exchange.
Most promising new point estimate, without evidence to replace the mass method.

## Evidence

[Report](../results/c3_round11/README.md), [paired tables](../results/c3_round11/tables.md),
[exact/radius nn_lib distributions](../results/c3_round11/novelty.md), and
[fixed decisions](../results/c3_round11/DECISIONS.md). Adaptive DEV only; no board
projection. Public differences below 0.03 would not establish superiority.

## Revisit condition

A fixed reference-selection or ranking proposal that preserves useful mass-only
references while adding exchange coverage, with cross-fitted insertion costs.
