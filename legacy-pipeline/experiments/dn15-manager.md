# dn15-manager

## Hypothesis

Literature-guided structural generation can recover hard de novo proxy answers beyond the fixed mass-feasible control. Test fifteen fixed candidates across fragment assembly, formula/topology reconstruction, learned completion, spectrum-supported assembly and guided graph search, with separate ranking and held-out insertion-cost evidence.

## Outcome

All fifteen trials completed their required generation, ranking and costs. All five worker branches were reviewed and merged into `lab/dn15-manager`. Context completion adds 129 exact / 121 radius hard-proxy answers after caps, but only 15 / 7 score. Single-cut assembly and matched-pair completion also improve hard-proxy MRR point estimates. All three worsen every incremental held-out insertion-cost point. None of the new hard answers scores in the three search arms, and all three regress on full/hard MRR and costs. These are adaptive DEV findings with unequal candidate budgets, not independent confirmation or an established public-board improvement.

The integrated suite reports 1,130 passed, 26 skipped and no test failures, with exactly two known collection errors from absent raw MoNA archives. The tested code remained unchanged. Original failures, nulls, private payloads and source/input pins remain preserved.

## Evidence

[Fixed decisions](../results/dn15/manager/experiment_plan.json), [immutable fifteen-row summary](../results/dn15/manager/summary.json), [numerical tables](../results/dn15/manager/tables.md), [manager report](../results/dn15/manager/README.md), [final integration review](../results/dn15/manager/integration_review.json), [integrated tests](../results/dn15/manager/integrated_tests.json), [literature audit](../results/dn15/literature/README.md), and [completed round reflection](../results/rounds/dn15.md). The summary resolves each arm to its worker result commit and evidence hashes.

## Revisit when

A new recorded candidate can test whether audited grouped training and calibrated selection retain generated hard answers while protecting each held-out insertion group. Wider grammars, changed search targets/budgets, combinations or external models require new decisions and applicable data/model provenance clearance. Search also needs query-derived targets and adequate seed-composition coverage. Independent evaluation is required before a generalization claim. No extra trial, serving promotion, submission or acquisition was part of this assignment.

## Completion receipt

Recorded by `lab finish` at commit `9dc19e3700505148ed824d861b50eca01c74648f` (`experiments/dn15-manager.result.json`).

- `/home/dean/mass-spec-dn15-manager/results/dn15/manager/README.md` — SHA256 `f4a3e28d91031de8c71fd9adde6ccc309669d5fac3bd3a5c6c953a0239677980`
- `/home/dean/mass-spec-dn15-manager/results/dn15/manager/summary.json` — SHA256 `ad826ee0d55e89227502b4c07c2825c1602678ee8cef685538058ce1aea71bc0`
- `/home/dean/mass-spec-dn15-manager/results/dn15/manager/tables.md` — SHA256 `2d24eeac8f495b67adccdc6d55dd0dc1755627a5561fec72ef063d0d05ca0d73`
- `/home/dean/mass-spec-dn15-manager/results/dn15/manager/integration_review.json` — SHA256 `10ede0d498254c616fb9815f9e01c9ea4c324552851c7451468cb878259b7caf`
- `/home/dean/mass-spec-dn15-manager/results/dn15/manager/integrated_tests.json` — SHA256 `fcd41a12180fb278d07b5f60f059ee5ecc4959635bec0cadcf75e29af513970e`
- `/home/dean/mass-spec-dn15-manager/results/dn15/manager/report_review.json` — SHA256 `f48ba775196ee3c35158fec2e97a5a572332a546ec3a7e545244ddc1326f9176`
- `/home/dean/mass-spec-dn15-manager/results/dn15/manager/experiment_plan.json` — SHA256 `a8e6afea56b0df2e0effc4688447cabcab46ff51e702c4c15e32b355cf87a928`
- `/home/dean/mass-spec-dn15-manager/results/rounds/dn15.md` — SHA256 `2b517774866316e649dd8a9f5dc404c3a8ef7ce22903b61a03868840c4cbf224`
- `/home/dean/mass-spec-dn15-manager/results/dn15/literature/README.md` — SHA256 `db849c81c0e879758f442ac2bffcce637c47f00d6ab141c6cd02ff2b2c865ae9`
- `/home/dean/mass-spec-dn15-manager/results/dn15/manager/encoder_alias_audit.json` — SHA256 `6fbe068a7ee59ea50e01677f62ae87ca87279e5bf9bff5d1b2c3ff9179e827eb`
- `/home/dean/mass-spec-dn15-manager/results/dn15/manager/recovery_all_manifest_pins.json` — SHA256 `55c9b641ac205e1941731c5fa3fc4bc31bae6f6febb451e52508465df53eda61`
