# Learned lane final status

Updated 2026-11-07T21:57:09.969456+00:00. All THREE preregistered trials are COMPLETE through full-panel generation, coverage, frozen scoring and held-out insertion costs. Final integrity/source/budget audits passed. Final test retry is complete and accepted by manager; no jobs remain. Assignment CLOSED by lab finish at evidence commit d29ba9b; receipt committed c58462e. Branch lab/dn15-learned is ready for manager review/integration.

| Trial | New capped exact / radius | New hard exact / radius | All-DEV MRR delta exact / radius | Hard MRR delta exact / radius |
|---|---:|---:|---:|---:|
| matched_pairs | 107 / 95 | 29 / 28 | +0.010857 / +0.006198 | +0.003069 / +0.001782 |
| context_completion | 304 / 281 | 129 / 121 | +0.009832 / +0.006617 | +0.003861 / +0.001683 |
| motif_grammar | 14 / 16 | 2 / 2 | -0.002610 / -0.001025 | -0.000594 / -0.000396 |

Full DEV n2146, hard n1010, A894/B242. Raw new reach equals capped except L2:307/284 overall and132/124 hard, versus304/281 and129/121 retained. Every baseline candidate/answer retained. L1/L2 worsen all five overlapping held-out cost groups; worst incremental deltas -0.006348/-0.003006. L3 improves those groups relative to control (+0.000539 to +0.005943), but all remain below pool-only score and class3 score declines. None of L3's new hard matches scores. Costs use609 crossfit2 IDs,1549 overlapping rows, unchanged .02/slots2,5,10 rule; never sum the groups.

Results: [summary](README.md), [L1](matched_pairs_readings.json), [L2](context_completion_readings.json), [L3](motif_grammar_readings.json), and each arm's paired CSV. Completed-arm commits:1dbeacd / 6d98576 / b3de0a8; integrity/source audit commit0b82ed6. Decisions82b9e21; exact path resolver036c025; budget audit9d5c1de. Final summary/test commit:d29ba9b. Assignment receipt commit:c58462e; [receipt](../../../experiments/dn15-learned.result.json).

Control parity:4901 candidate-count/reach rows,154642 probabilities (max error0),4292 score rows and1549 costs exactly reproduce frozen round10 mass_feasible. Control exact/radius MRR0.05079217/0.03000932. Clean corpus97742 structures, zero frozen/alias/final/measured-library identity overlap. Final [verification](verification.json) checks all14703 arm-job rows, all positive labels plus fixed negatives, five cost-source pins and three deterministic regenerations per arm. [Source audit](source_verification.json) matches original immutable Git blobs and unchanged producer bytes, with report presentation changes explicitly isolated. No shared serving/interface changes.

Tests:18 targeted passed. Final ordinary-temp full suite1073passed/26skipped, one known inheritedOMP=3 fixture failure (manager fixf6413aa) and two absent-MoNA collection errors; no learned-code failures. First full suite and six-test diagnostic are preserved. Manager requested the complete retry to resolve six failures caused by the original in-repository basetemp; all six disappear without source/thread changes. See [final test ledger](full_tests_final.json). The suite is not called clean.

Resources: CPUs6,7,8/default3 workers, sequential full pools; frozen torch4 numeric pin. No GPU/Modal jobs or external compute. Fit2766.2s; control generation2700.2s; L1/L2/L3 generation1388.5/10837.3/3997.9s. L2 elapsed includes443.332s manager pause. Its raw budget stopped conservatively below4800 distinct SMILES on two rows per class3 mask, all still filling1200 fresh keys; no such stops for L1/L3. All cap/budget counts are in [budget audit](budget_accounting.json).

Limits: adaptive DEV; bootstrap intervals unadjusted for15-arm selection; radius depth1000 post-filter; frozen-encoder alias exposure with fixed2125-ID subset; synthetic hard proxy is not the unknown natural-product distribution. No final/CASMI/confirmation research score read, no public-score projection, push or submission. Pre-read failures and exact-hash private recovery after historical-worktree disappearance are preserved; champion hash drift was not reblessed.

Recommendation: pursue separately preregistered clean ranking/calibration and class1/class2 insertion protection for learned candidates, then independent evaluation. L2 establishes substantial hard coverage but is not established as the best scoring arm. Do not promote this grammar configuration for class3 scoring. Any future shared scorer/serving integration belongs to manager review; this lane requires no immediate shared source change beyond the already owned test-fixture fix.
