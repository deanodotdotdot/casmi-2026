# Formula/topology — completed

Updated 2026-11-07T22:41:58.006096+00:00. Assignment state is **completed**; `lab finish` receipt is [experiments/dn15-formula.result.json](../../../experiments/dn15-formula.result.json). All three fixed trials, required scoring/costs, integrity audit, descriptive reports and full tests are finished. No jobs remain running for this assignment.

Commits: preregistration **7b3a2f2**; reproduced control **31cb961**; F1 **d276f79**; F2 **52b22ea**; F3 **c15d03a**; full reports/audit/tests/notes **e06c74d**; completion receipt **087891e**. No push or submission.

| Trial | Hard new exact / radius reach (raw → retained) | All-DEV exact / radius MRR delta | Hard exact / radius MRR delta |
|---|---|---|---|
| F1 edge_swap | 1 → 0 / 0 → 0 | +.000465983 / −.001071761 | 0 / 0 |
| F2 atom_bond_reconstruction | 1 → 1 / 1 → 1 | +.000605778 / +.000419385 | 0 / 0 |
| F3 formula_beam | 0 → 0 / 0 → 0 | −.035973905 / −.021202237 | −.004554455 / −.001287129 |

F1's raw hard answer falls at position 929 beyond the fixed cap. F2's new hard answer is retained at position 133 but its frozen probability .0000971 is below .02; its score gains are on old-reachable A. F3 is the preregistered generation-plus-spectral-ranking policy, not an isolated generation effect; its one new A answer also scores zero. F1/F2 overall score intervals include zero. F3 overall and hard score intervals are negative. All intervals are descriptive and unadjusted for the 15-arm round.

All baseline candidates/answers are retained. F1/F2 improve every incremental cost point estimate against mass_feasible (+.000232857 to +.001449275; +.000956439 to +.001449275), but all five overlapping cost groups remain below pool-only. F3 worsens all five (−.005360922 to −.022697279). Costs use the pinned 609 held-out crossfit2 IDs, unchanged .02 cutoff and slots 2/5/10. F3's cutoff is uncalibrated evidence share.

Evidence: [report](README.md), [paired intervals](tables.md), [interpretation](ASSESSMENT.md), [full readings](readings.json), each arm's result.json/per_molecule.csv, and [full nn_lib observations](novelty.csv). The fixed 2,125-ID encoder-alias subset is included. Manager independently accepted all three per-row score/cost and positive-coverage audits.

Validation: [integrity audit](verification.json) passed all 4,901 views per arm, binding original source/input pins and candidate-file hashes, retention, stored-key validity/dedup, ordering, budgets/provenance and independent identity samples. Control reproduces all 4,901 counts/reaches and 147,180 probabilities exactly; MRR .0507921715/.0300093197. [Full suite](validation.json): 1,068 passed, 26 skipped, 13 owned cases passed; one known inherited OMP=3 fixture failure and two absent-MoNA collection errors, no new failures. Run once with input root and standard /tmp defaults. Manager-only fixture fix f6413aa was not applied here. Initial lab check 10 passed; code-only doctor 36 passed with known champion drift.

Resources: CPUs 3–5, sequential three-worker pools, torch numerical pin four. Generation wall times 13,353.1 / 3,533.3 / 2,855.6 seconds. No GPU/Modal workers or cost, new data, training, pretrained generator, pushes or submissions. F3 query-only caching preserves candidates; reports distinguish logical and executed attempts. Historical input disappearance and original failure are preserved; private recovery c5336ff matches every original hash. Champion drift remains unreblessed.

Limits and recommendation: adaptive DEV, depth1000 radius post-filter, inherited encoder exposure, bounded searches and formula uncertainty; no final/CASMI/confirmation metrics. F3's true composition is selected for 218/1,010 hard molecules; 975 receive new candidates but no new raw hard answer. Do not promote any scoring policy. F2 is a coverage lead for a future independently evaluated compatible scorer; F3 needs better observed-input formula recall and richer graph construction. No shared interface/serving changes were made or are required for this completed research. Manager integration remains separate.
