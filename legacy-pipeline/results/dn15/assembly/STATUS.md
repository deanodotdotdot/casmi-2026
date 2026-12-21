# DN15 assembly status

2026-11-07T17:49:47.326366+00:00 — COMPLETE. All three experiments, conditional score/cost readings and audits finished; validation recorded; lab assignment closed.

| Arm | New reach exact/radius | Hard new reach | All-DEV MRR delta | Hard MRR delta | Worst incremental cost |
|---|---:|---:|---:|---:|---:|
| single_cut | 156/126 | 34/27 | +0.010158/+0.006477 | +0.003564/+0.002178 | -0.014405 |
| brics_linker | 45/32 | 3/0 | +0.004939/+0.002237 | +0.001089/+0.000000 | -0.009277 |
| scaffold_graft | 8/6 | 0/0 | +0.001258/+0.000885 | +0.000000/+0.000000 | -0.000696 |

All baseline answers retained; raw/capped answer reach agrees in all three arms. All audits passed 4,901 jobs each. Full paired coverage, scores, costs, A/B/hard summaries, nn_lib distributions and unadjusted descriptive intervals are in each arm directory.

Interpretation: single-cut is the hard-coverage lead, but current insertion damage prevents an adoption recommendation. BRICS has limited exact hard evidence and no radius hard gain. The declared 1–4-exit scaffold grammar is a hard-coverage/score null, with small A/B improvements and mixed costs. Single-cut and BRICS worsen all five cost point estimates; scaffold worsens class1/A and slightly improves B/regrouped groups.

Control reproduction: all 4,901 generation rows, 154,642 probabilities exactly, 4,292 class3 reciprocal ranks and 1,549 cost rows. Baseline MRR 0.0507921715/0.0300093197. Historical round10 disappearance resolved through original-hash recovery; original manifests and producer pins unchanged.

Source/decisions 6c8d74c; isolation d9c1dc3; control verification ea32e5c; stage provenance 6cdabe2; single-cut evidence 71c4cb2. Recovery/evaluation source 8d132a9; BRICS scores 0800dc2 and final verification 646b8e2. Scaffold producer/evaluator 8d132a9. Final evidence commit f20136d; completion receipt commit 371b72d. Receipt verifies 16 immutable evidence links, including all three coverage/score/audit results.

Generation elapsed: single-cut 47.6 min, BRICS 35.1 min, scaffold 28.1 min. Feature/ranking loops: 298/113 s, 120/48 s, 18/7 s. Affinity 0,1,2; full pools sequenced; torch numerical pin4. GPU use none. See METRIC_DEFINITIONS.md for timing scope.

Validation: 27 targeted tests passed. Full suite once: 1,069 passed, 26 skipped, two expected missing-MoNA collection errors, one unchanged OMP-sensitive lab test failure. Isolated diagnostic with initial OMP unset: 1 passed; original failure preserved. Experiment threads unchanged. Startup lab check 10 passed; doctor 36 checks passed with known champion hash drift, not reblessed. See validation.json and test_environment_diagnosis.json.

Assignment closed with lab finish at evidence commit f20136d; receipt committed in 371b72d. Manager integration remains subject to review. Future shared work: explicit multi-parent serving provenance and assembly-compatible calibration; make the existing lab environment-identity test choose distinct initial OMP values. No shared code changed here.

Limits: adaptive DEV and unadjusted 15-arm selection; radius depth1000 post-filter; extrapolative missing-feature ranking; inherited encoder negative-alias exposure (2,125-ID conservative subset separately reported); synthetic hard proxy; unequal declared budgets; 1–4-exit graft scope. No final/CASMI metric read, new data/weights, pushes or submissions. Public-board noise floor 0.03; no board projection.

| Crossfit cost group | Single-cut delta | BRICS delta | Scaffold delta |
|---|---:|---:|---:|
| class1_refs | -0.004307 | -0.002946 | -0.000119 |
| class2_A | -0.006992 | -0.003345 | -0.000696 |
| class2_B | -0.007926 | -0.003584 | +0.000725 |
| regrouped_kept | -0.014405 | -0.009277 | +0.000021 |
| regrouped_resampled | -0.013629 | -0.008564 | +0.000021 |

All three private DEV query tables are byte-identical. Completed paired tables still match their immutable audit hashes; learning schema and git diff checks passed.

[Full report](README.md) · [Decisions](DECISIONS.md) · [Validation](validation.json) · [Completion receipt](../../../experiments/dn15-assembly.result.json)
