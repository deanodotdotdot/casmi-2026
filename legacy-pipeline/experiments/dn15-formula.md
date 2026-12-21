# dn15-formula

## Hypothesis

Three predeclared mechanisms—degree-preserving multi-bond swaps, coordinated
atom-label/bond-order reconstruction, and query-inferred-formula beam assembly—
can add missing hard class3 candidates beyond frozen round10 mass_feasible.
All retain the control and reserve 768 new metric-key slots.

## Outcome

All three full-panel trials and required ranking/cost reads completed. F1 has
one raw hard exact gain lost beyond the cap, with no retained hard gain. F2
adds one retained hard answer under both masks, but the frozen probability is
below .02 and hard MRR is unchanged. F3 adds no hard answer; its preregistered
combined generation/spectral-ranking policy reduces hard MRR by .004554/.001287
(exact/radius). All-DEV deltas are +.000466/−.001072, +.000606/+.000419 and
−.035974/−.021202 respectively. No policy is recommended for promotion. F1/F2 all-DEV score intervals include
zero; F3 overall and hard intervals are negative (descriptive, unadjusted).

F1/F2 cost point estimates improve relative to the mass control but remain below
pool-only; F3 worsens all five overlapping groups. All evidence is adaptive DEV,
with inherited encoder exposure and depth1000 radius limitations. No final,
CASMI or confirmation metrics were read.

## Evidence

[Full report](../results/dn15/formula/README.md),
[paired intervals](../results/dn15/formula/tables.md),
[integrity audit](../results/dn15/formula/verification.json),
[validation and known test exceptions](../results/dn15/formula/validation.json),
[Decisions](../results/dn15/formula/DECISIONS.md),
[interpretation](../results/dn15/formula/ASSESSMENT.md),
[F1](../results/dn15/formula/edge_swap/stage_summary.json),
[F2](../results/dn15/formula/atom_bond_reconstruction/stage_summary.json),
[F3](../results/dn15/formula/formula_beam/stage_summary.json),
[control parity](../results/dn15/formula/mass_feasible/probability_parity.json),
[exact-hash private recovery](../results/dn15/formula/historical_input_recovery.json).

## Revisit when

An independently evaluated scorer can use the new reconstruction distribution
without invalid parent semantics or benchmark/alias exposure; formula inference
and grammar improvements have their own fixed coverage tests. Do not tune the
current cap, threshold or beam against the reported answers. Any new scoring
study must retain independent class1/class2 insertion-cost measurement.

## Completion receipt

Recorded by `lab finish` at commit `e06c74d7a011fab44336026517128f3621cbcaa2` (`experiments/dn15-formula.result.json`).

- `/home/dean/mass-spec-dn15-formula/results/dn15/formula/DECISIONS.md` — SHA256 `518fe579e4e09ee8c2edf00dd3b35ea9394b06d46925b7b5bce11e16255e145c`
- `/home/dean/mass-spec-dn15-formula/results/dn15/formula/edge_swap/result.json` — SHA256 `d4705ac874385d2f593c1a77fa878d454d302cb645f70b6bd567d3c196908903`
- `/home/dean/mass-spec-dn15-formula/results/dn15/formula/atom_bond_reconstruction/result.json` — SHA256 `2413b6e9068c5baa15d40e4dce6d34ec43c581dd25910a2c34fd4748fbf0a913`
- `/home/dean/mass-spec-dn15-formula/results/dn15/formula/formula_beam/result.json` — SHA256 `f9bdb5a02e33978bc5e21148e678f2c05283229d943fd2940b687440bcabd34c`
- `/home/dean/mass-spec-dn15-formula/results/dn15/formula/verification.json` — SHA256 `bb93a03aa65c59a8889622914d6176f6cc8aeea3a9ee03144c3916a899ec3e74`
- `/home/dean/mass-spec-dn15-formula/results/dn15/formula/validation.json` — SHA256 `e1c1cee61dd51e8ca57f99f64652f169448f142fef430f57163c40f080d703c9`
- `/home/dean/mass-spec-dn15-formula/results/dn15/formula/readings.json` — SHA256 `292b6681aa1a324c3d53f58d1146d7119467885fe5e50c7def56c9e67ecfc43e`
- `/home/dean/mass-spec-dn15-formula/results/dn15/formula/tables.md` — SHA256 `ff989f4babc5b52592d196436251e06c582ed9681e8a2bc76f5b0552f273db60`
- `/home/dean/mass-spec-dn15-formula/results/dn15/formula/ASSESSMENT.md` — SHA256 `06e793df217b6e5046f7bd6a1a33ea98ede24c9537baebbb0349d0bc3d0f9458`
