# DN15 global stochastic / inverse-fingerprint search

## Hypothesis

Three fixed global search mechanisms can reach missing structures beyond local
edit-table extensions: multiple posterior targets with annealing, likelihood-guided
population crossover, and disagreement-driven particle resampling. All seed
compositions come from mass-compatible visible structures. The baseline candidates
are retained, with 600 separate new slots and 4,096 attempts per seeded job.

## Outcome

All three completed on full 2,146-molecule DEV under exact/radius conditions, with
frozen scoring and 609-ID held-out insertion costs. New hard reach was 0/0 for
annealing, 8/11 for crossover, and 1/1 for particles. None of the new hard answers
scored. All-DEV MRR deltas were respectively −.004147/−.002936,
−.005871/−.004101, and −.005778/−.003868. Every cost group worsened.
These are adaptive DEV coverage findings, not a score gain or serving promotion.
No runtime fallback or GPU run was used.

## Evidence

[Decisions](../results/dn15/search/DECISIONS.md),
[full comparison](../results/dn15/search/README.md),
[Q1](../results/dn15/search/posterior_annealing_report.json),
[Q2](../results/dn15/search/population_crossover_report.json),
[Q3](../results/dn15/search/disagreement_particles_report.json),
[integrity](../results/dn15/search/verification.json),
[source lineage](../results/dn15/search/source_lineage.json), and
[tests](../results/dn15/search/validation.json).
All 16 owned tests pass; the full suite has the known OMP fixture failure and two
absent-MoNA collection errors. Real-data replay is one Q1 molecule in three
conditions; all three algorithms have deterministic fixture tests. Full mutation
traces were not retained. The legacy JSON is the assignment's staged recipe record;
scientific execution uses the private dn15_search runners and dated decisions,
not an in-sample evaluation of the staged champion fit.

## Revisit when

A leakage-audited spectrum-conditioned objective and independently calibrated
ranking can make new structures competitive without the observed insertion costs.
Evaluate on held-out groups before serving integration. Historical baseline encoder
exposure, missing-feature calibration, depth1000 post-filter radius approximation,
synthetic hard-proxy scope and unadjusted 15-arm intervals limit these findings.
No shared-interface change is needed to retain these private research artifacts.

## Completion receipt

Recorded by `lab finish` at commit `4acea24184a31e3085bb3f80686de8be6ab6ded8` (`experiments/dn15-search.result.json`).

- `/home/dean/mass-spec-dn15-search/results/dn15/search/posterior_annealing_report.json` — SHA256 `d30a456c8c9f3affbc157cf72f58acf4ac32930397df2d71fa8b2ca1e95b767f`
- `/home/dean/mass-spec-dn15-search/results/dn15/search/population_crossover_report.json` — SHA256 `40a3f65deab761ce06ad54448ee211cbc975d47a48fa675d6429c71e9d380fbb`
- `/home/dean/mass-spec-dn15-search/results/dn15/search/disagreement_particles_report.json` — SHA256 `d7c0aee2a9e77614521c10e474fddb91c626056ae9677f85fe4e6888f37a8903`
- `/home/dean/mass-spec-dn15-search/results/dn15/search/DECISIONS.md` — SHA256 `bbead51277017334216351443f2fbcebed71dcd03aab75ff811c876b1914b368`
- `/home/dean/mass-spec-dn15-search/results/dn15/search/verification.json` — SHA256 `45bc2924845fe0073f763f404c79f05198e335844deb218ecd7c7deaf749540e`
- `/home/dean/mass-spec-dn15-search/results/dn15/search/source_lineage.json` — SHA256 `a44469fc746a6133c6e648078a313c6d2ec2175b45099991e868d609d1b5b3c9`
- `/home/dean/mass-spec-dn15-search/results/dn15/search/validation.json` — SHA256 `68c619aa8aef5b52ba02cc2c98e88c2bf699c64ddddfdc0e8c1242916da55b66`
- `/home/dean/mass-spec-dn15-search/results/dn15/search/README.md` — SHA256 `41a8c6ed0c5484527a8efc03ea988007875d8d709cd2675593bdb67f20a3d968`
- `/home/dean/mass-spec-dn15-search/results/dn15/search/cost_decision_scope.json` — SHA256 `1d645dc3e55fe2acafc9f1a1f81d065805ce638dc57c854a9ad7fa618b0e0550`
- `/home/dean/mass-spec-dn15-search/experiments/dn15-search.learning.json` — SHA256 `ee0dc079d45f672ea328ff173d76e8547e615a6eb02c8ae77959a65e0b24f7d4`
