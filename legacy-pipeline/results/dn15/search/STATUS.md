# DN15 search — completed

Updated 2026-11-08T01:41:33.412930+00:00. Assignment and receipt state:
**completed**. Branch `lab/dn15-search`, base
`1898952418274ae2645b4098279dc83132a6f771`. All three experiments, required scoring/
costs, final integrity audit and full suite finished. No compute jobs remain.

| Trial / sealed report commit | New full exact/radius reach | New hard reach | All-DEV ΔMRR exact/radius | Hard ΔMRR exact/radius |
|---|---:|---:|---:|---:|
| Q1 posterior annealing / c34818f | 1 / 1 | 0 / 0 | −.004147251 / −.002935694 | −.000594059 / −.000495050 |
| Q2 population crossover / 0891d14 | 31 / 34 | 8 / 11 | −.005871389 / −.004100652 | −.001089109 / −.000693069 |
| Q3 disagreement particles / c74934a | 11 / 8 | 1 / 1 | −.005778192 / −.003867661 | −.000990099 / −.000594059 |

Raw and capped reach gains agree. All baseline answers remain; retained candidates
pass validity checks. None of the newly reached hard condition rows scores. Every
insertion-cost group worsens; worst incremental ΔMRR is −.018582731483. Cost rank/RR
effects agree across arms, but insertion decisions differ on 27/31 Q2/Q3 rows versus
Q1; groups overlap. No score gain or serving promotion is claimed.

Generation seconds Q1/Q2/Q3: 12130.44 / 10275.79 / 9807.59; scoring seconds:
804.00 / 624.16 / 633.52. Every seeded logical job used all 4,096 attempts; all 4,901
jobs per arm completed. Q2/Q3 each executed 3,237 physical jobs and reused 1,664
byte-identical inputs. Each preserves the baseline and reserves 600 new slots.
No runtime fallback, GPU job or GPU charge. CPUs 12–14; numerical torch pin four.

**Summary/evidence commit:** `4acea24`; [full comparison](README.md).
**Integrity commit:** `6fa188a`; [verification](verification.json),
[source lineage](source_lineage.json). All 18 original pins and report/label/alias
hashes pass. Q1/Q2/Q3 retained new rows checked: 2,447,194 / 2,303,813 / 2,445,501;
zero duplicate keys within jobs and zero baseline-key overlaps. Actual generator,
evaluator and scorer pins match current bytes and immutable Git. Original round10
input disappearance was recovered byte-identically; failures remain preserved.

**Validation:** [record](validation.json), [explanation](validation.md).
All 16 owned tests pass. Full suite: 1,071 passed, 26 skipped, one known inherited-
OMP fixture failure, two absent-MoNA collection errors. No new failures. Manager
fixture fix `f6413aa` is outside this tree; standard pytest /tmp behavior and thread
settings were preserved. Startup lab check: 10 passed; code-only doctor: 36 passed,
with pre-existing champion parameter/code drift recorded without reblessing.

**Completion receipt commit:** `8a2de72`, result/source commit `4acea24`;
[receipt](../../../experiments/dn15-search.result.json). `lab finish` links all three
reports plus decisions, verification, source lineage, validation, summary, cost
scope and learning tags. All ten receipt evidence hashes rechecked successfully.

Limits: adaptive DEV, descriptive intervals unadjusted for 15 arms; radius depth1000
post-filter approximation; synthetic hard proxy; uncalibrated missing-feature frozen
ranking; historical encoder-alias exposure. The conservative 2,125-ID subset also
worsens overall. Legacy-probability fallback scopes are preserved separately for
Q1/Q2/Q3 (477/522/486 jobs), with no previously reached or insertion-cost rows.
Real-data replay covers one Q1 molecule in three conditions; deterministic fixtures
cover all three algorithms. Full parent mutation traces were not retained.

Recommendation: retain the coverage findings for research; revisit with a clean
spectral objective and independently calibrated ranking, tested on held-out groups.
No shared-interface change is needed for these private experiments. No external
weights, new training/negative pools, new encoder calls, final-slice/CASMI/confirmation
metrics, extra agents, pushes or submissions. Ready for manager integration review.
