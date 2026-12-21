# DN15 manager status

2026-11-08T01:56:59.594164+00:00 — **ALL 15 experiments completed with required ranking and held-out costs. All five worker branches are reviewed and merged into `lab/dn15-manager`. The manager assignment is CLOSED.** No required experiment, follow-through, review or integration remains pending.

Integrated tests on `59cb749b4c61fbc6b875c135ba1602b524aaa320`: **1,130 passed, 26 skipped, zero test failures; two known missing-MoNA collection errors**. All 629 tracked Python source hashes and the tested commit stayed unchanged during execution; no Python source has changed since. `labtools/` was not changed. [Test receipt](integrated_tests.json) · [test log](integrated_tests.log).

| Family | Trials completed | Merge commit |
|---|---:|---|
| Assembly | 3 | 67f9a8b |
| Formula | 3 | 95f6121 |
| Learned completion | 3 | 5cf54a0 |
| Spectrum-supported assembly | 3 | 52656f5 |
| Global search | 3 | f63a32a |

[Manager report](README.md) · [immutable fifteen-row summary](summary.json) · [numerical tables](tables.md) · [final integration review](integration_review.json) · [report verification](report_review.json) · [round reflection](../../rounds/dn15.md) · [experiment note](../../../experiments/dn15-manager.md) · [learning metadata](../../../experiments/dn15-manager.learning.json) · [completion receipt](../../../experiments/dn15-manager.result.json) · [closure verification](closure_review.json) · [literature](../literature/README.md).

Final synthesis commit: `9dc19e3700505148ed824d861b50eca01c74648f`. Manager receipt commit: `d5036abfabf1a6f5432944cf9dd20ba5f95fef48`. The receipt seals eleven evidence files; all hashes match both current files and the recorded synthesis commit. All 804 receipt source-file hashes and the learning snapshot also match.

Context completion has the largest hard-proxy coverage gain, 129 exact / 121 radius answers, but only 15 / 7 score. Leading assembly/completion candidates worsen every incremental insertion-cost point. Search's three new-hard-answer sets receive no score credit. These are adaptive DEV findings, with no independent confirmation or board improvement established. The 2125-ID alias screen is one exposure audit, not full model clearance; the hard proxy and depth-1000 radius approximation retain their stated limits.

Missing raw MoNA archives prevent collection of two dependent test modules; the policy-permitted exception is recorded separately from test failures. Original failures, private payloads and both scheduling pauses remain preserved. All 57 historical recovery pins match their original hashes. Supervisor affinity remained CPU 30; workers kept their original three-core allocations. No push, Kaggle action, new model/data acquisition or shared-serving change occurred.
