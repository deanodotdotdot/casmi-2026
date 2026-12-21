# DN15: spectrum-supported structure assembly

Three predeclared mechanisms completed on 2,146 DEV molecules under exact class3 and radius 0.7, including 1,010 harder would-be-3 molecules. Each preserves the frozen mass-feasible baseline and adds at most 1,200 new metric keys. Decisions and settings were committed before the first comparative read ([DECISIONS.md](DECISIONS.md)).

| Arm | Added reach, exact / radius | Added hard reach, exact / radius | Δ MRR, exact / radius | Hard Δ MRR, exact / radius | Worst incremental cost | Generation elapsed minutes |
|---|---:|---:|---:|---:|---:|---:|
| [complement](complement/coverage.json) | 23 / 22 | 2 / 2 | +0.001864 / +0.001631 | +0.000495 / +0.000495 | -0.001553 | 31.73 |
| [loss_paths](loss_paths/coverage.json) | 74 / 67 | 21 / 15 | +0.000839 / +0.000513 | +0.000792 / +0.000792 | -0.000258 | 133.39 |
| [consensus_core](consensus_core/coverage.json) | 22 / 20 | 2 / 1 | -0.002144 / -0.001864 | +0.000198 / +0.000000 | +0.000466 | 234.81 (89.47 excluding pause) |

Coverage is official competition metric-key **and** heavy-composition reach, before insertion. A coverage gain is not a score gain. The separate paired tables retain raw/capped reach and all baseline answers. Completed coverage-null arms do not run expensive scoring.

Neutral-loss paths produce the largest hard coverage gain among these three arms, but their full-panel and hard MRR intervals include zero and A scores regress. Complementary fragments yield smaller coverage gains and positive MRR point estimates with an insertion-cost tradeoff. Consensus cores add coverage while reducing full-panel MRR. None of these outcomes establishes a production improvement.

Frozen control exact/radius MRR is **0.050792 / 0.030009**. All 4,901 candidate counts/reach, 1,680 feature tables, 154,642 probabilities (maximum difference zero), 4,292 class3 ranks and 1,549 overlapping cost rows were reproduced. [Control evidence](control/parity.json), [probability parity](control/ranking_run.json), [selection parity](control/selection.json). [CSV numerical note](control/cost_numerical_note.json) preserves the original microscopic CSV roundoff; integer ranks and insertion counts are identical. Arm cost deltas use reciprocal values of the published integer ranks.

Costs use the 609 held-out crossfit2 molecules and threshold .02, slots 2/5/10. The five cost groups overlap and must not be added. Torch retains the four-thread numerical pin within affinity 9–11. The expanded lists recompute candidate-count and within-list rank/z/gap features for retained baseline structures. Model weights and the selection rule remain frozen, while individual baseline probabilities can change. Positive incremental cost deltas can therefore reflect fewer insertions and smaller penalties relative to mass_feasible ([S2 diagnostic](loss_paths/scoring_context_diagnostic.json), [field-label clarification](loss_paths/scoring_context_diagnostic_note.json)). No new training, weights, source ingestion, GPU job, shared serving change, push or Kaggle submission was made.

## Counts, budgets and mechanism verification

[candidate_counts.csv](candidate_counts.csv) separates raw mechanism keys before removing baseline overlaps, novel extra keys, raw/capped retained union keys, and candidate rows. Counts are summed across query jobs, not globally unique structures. `coverage.json`'s legacy field `valid_candidates` means raw mechanism metric keys **before** baseline-overlap removal. The full baseline is preserved before allocating the independent 1,200-key addition budget; new mechanisms do not fill only spare old capacity.

[verification.json](verification.json) checks source/input pins, candidate preservation, official identities, budgets and reconstructed actual assembly traces. Positive-hit audits additionally rejudge every gain and exclude whole-answer aliases from its visible donors. S2 has two raw-only A condition rows and S3 has one raw-only B radius row whose full traces were not retained because trace storage follows the output cap; their audit covers official identity/composition and visible donor/anchor provenance, while stored capped-hit traces are reconstructed. A later audit-only trace-lookup optimization reproduced the complete immutable S1 and S2 audit objects exactly; official identity/composition and donor checks remain unchanged ([source and parity receipts](audit_optimization.json)). Runtime is descriptive elapsed wall time within affinity 9–11; earlier stages sometimes shared that affinity. S3 elapsed time includes a manager-imposed scheduling pause after its concurrent launch exceeded the three-worker limit. The same processes resumed with unchanged budgets and checkpoints. In-flight worker durations also include the pause; these are not CPU-time measurements. [Pause record](scheduling_pause.json), [resume record](scheduling_resume.json).

The external round10 worktree disappeared during S2 generation. Private prepared inputs and completed control/S1 evidence survived. Subsequent stages use a separate path resolver that rejects any bytes not matching the original hashes; generation source and candidate settings remain unchanged. [Dependency-loss record](round10_dependency_disappearance.json), [recovery preflight](path_recovery_preflight.json), [complete historical input recovery](path_recovery_complete.json), and per-stage recovery manifests preserve the path substitution. The final verification lists every resolved input.

## Paired evidence and novelty

- **complement**: [paired coverage rows](complement/paired.csv), [coverage and bootstrap intervals](complement/coverage.json), [run](complement/run.json). [score rows](complement/score_paired.csv), [cost rows](complement/cost_paired.csv), [scores/intervals and alias-screened subset](complement/scores.json), [positive audit](complement/positive_audit.json).
- **loss_paths**: [paired coverage rows](loss_paths/paired.csv), [coverage and bootstrap intervals](loss_paths/coverage.json), [run](loss_paths/run.json). [score rows](loss_paths/score_paired.csv), [cost rows](loss_paths/cost_paired.csv), [scores/intervals and alias-screened subset](loss_paths/scores.json), [positive audit](loss_paths/positive_audit.json).
- **consensus_core**: [paired coverage rows](consensus_core/paired.csv), [coverage and bootstrap intervals](consensus_core/coverage.json), [run](consensus_core/run.json). [score rows](consensus_core/score_paired.csv), [cost rows](consensus_core/cost_paired.csv), [scores/intervals and alias-screened subset](consensus_core/scores.json), [positive audit](consensus_core/positive_audit.json).

| Arm / group | Raw added reach, exact / radius | Capped added reach, exact / radius | Exact Δ MRR [95% interval] | Radius Δ MRR [95% interval] |
|---|---:|---:|---:|---:|
| complement / would-be A | 19 / 18 | 19 / 18 | +0.002796 [-0.001678, +0.007383] | +0.002237 [-0.001230, +0.005705] |
| complement / would-be B | 2 / 2 | 2 / 2 | +0.004132 [+0.000000, +0.010331] | +0.004132 [+0.000000, +0.010331] |
| complement / would-be 3 | 2 / 2 | 2 / 2 | +0.000495 [+0.000000, +0.001485] | +0.000495 [+0.000000, +0.001485] |
| loss_paths / would-be A | 40 / 39 | 39 / 38 | -0.001790 [-0.008166, +0.004027] | -0.002125 [-0.007271, +0.002685] |
| loss_paths / would-be B | 14 / 14 | 14 / 14 | +0.010744 [-0.002066, +0.024793] | +0.009091 [+0.000000, +0.019421] |
| loss_paths / would-be 3 | 21 / 15 | 21 / 15 | +0.000792 [-0.000990, +0.002772] | +0.000792 [-0.000099, +0.002178] |
| consensus_core / would-be A | 16 / 15 | 16 / 15 | -0.004251 [-0.009172, +0.000224] | -0.003915 [-0.008951, +0.000559] |
| consensus_core / would-be B | 4 / 5 | 4 / 4 | -0.004132 [-0.010331, +0.000000] | -0.002066 [-0.006198, +0.000000] |
| consensus_core / would-be 3 | 2 / 1 | 2 / 1 | +0.000198 [+0.000000, +0.000594] | +0.000000 [+0.000000, +0.000000] |

| Condition / group | n | Baseline reach | nn_lib bins [0,.3), [.3,.5), [.5,.7), [.7,.85), [.85,1] | Median nn_lib |
|---|---:|---:|---|---:|
| exact / all | 2146 | 279 | 0.51% / 16.68% / 52.66% / 23.95% / 6.20% | 0.6267 |
| exact / would-be A | 894 | 242 | 1.01% / 20.81% / 38.37% / 29.64% / 10.18% | 0.6452 |
| exact / would-be B | 242 | 19 | 0.83% / 25.62% / 41.32% / 25.21% / 7.02% | 0.6325 |
| exact / would-be 3 | 1010 | 18 | 0.00% / 10.89% / 68.02% / 18.61% / 2.48% | 0.6190 |
| r0.7 / all | 2146 | 196 | 0.70% / 18.17% / 81.13% / 0.00% / 0.00% | 0.6104 |
| r0.7 / would-be A | 894 | 174 | 1.45% / 23.38% / 75.17% / 0.00% / 0.00% | 0.6061 |
| r0.7 / would-be B | 242 | 8 | 0.83% / 28.51% / 70.66% / 0.00% / 0.00% | 0.6000 |
| r0.7 / would-be 3 | 1010 | 14 | 0.00% / 11.09% / 88.91% / 0.00% / 0.00% | 0.6154 |

These same cohorts and nn_lib distributions apply to every arm. Each paired coverage CSV also carries every molecule's exact nn_lib value. Radius retrieval retains the documented **depth1000 post-filter approximation**: hiding close references can reveal eligible references that this finite retrieval did not retain. Counts of visible lists below 80 references and vocabulary/search/output truncation are reported separately.

## Validation

All-arm evidence verification passed, including 17 input pins, five crossfit sources, 12,876 condition rows, 231 added-positive rows and 300 reconstructed traces. Targeted tests: 13 passed. lab check: 10 passed. The full suite ran once: 1 failed, 1068 passed, 26 skipped, 11 warnings, 2 errors in 187.47s (0:03:07). It was not a clean full-suite pass; all observed failures match the previously documented fixture/missing-archive issues.

[Validation record](validation.json), [full-suite output](full_tests.log), [targeted output](targeted_recovery_tests.log).

- The two collection errors are absent raw MoNA archives in tests/test_casmi2022.py and tests/test_readers_convert.py. POLICY explicitly permits --continue-on-collection-errors for this absence; they are reported separately from the test failure.
- tests/test_lab_paths.py::test_prepare_is_reusable_and_thread_environment_changes_identity assumes changing OMP_NUM_THREADS to 3 changes the environment, but this launcher already inherits 3. The manager independently reproduced and fixed this pre-existing test fixture in f6413aa. This worker kept shared tests and experiment thread settings unchanged; the manager must include that fixture fix in the integrated suite.
- Startup lab doctor --code-only passed 36 checks but exited 1 for the pre-existing champion parameter hash mismatch, with a serving-revision warning. No hashes were reblessed; the experiment uses the pinned historical control.

## Limits and interpretation

All results are adaptive DEV evidence. The 4,000-replicate paired intervals are descriptive and unadjusted for the user's 15-arm round and prior adaptive work. The hard proxy includes synthetic conjugate series and is not a representative set of unknown natural products. The construction grammar is limited to neutral visible donors, acyclic single-bond cuts, the declared fragment budgets and simple ion/H-shift assignments; it does not model general rearrangements.

S3 eligibility is limited on the hard proxy: only 195 of 1,010 molecules have at least two distinct usable spectra. Supported cores occur for 122 hard queries in each mask, while only 46 exact / 48 radius jobs receive new candidates. These are full-run generation counts, not a selected subset metric or a relaxed consensus experiment.

Generation is independent of learned encoders. Frozen scoring inherits possible benchmark-alias negative exposure in the historical encoder. Scored arms report both the full panel and the predeclared conservative 2,125-ID alias-screened subset (all 1,010 hard molecules remain). That screen addresses one known exposure route, not complete training-provenance clearance. New attachment sequences use truthful anchor derivations and the frozen unknown-operation prior; their probability calibration is untested. [Model provenance](model_provenance.json), [input audit](inputs.json), [discovery and primary sources](DISCOVERY.md).

A future serving experiment would need a manager-owned adapter that passes cleaned query spectra and adduct hypotheses into candidate generation: the current shared `Channel.candidates` / `Generator.generate` APIs do not carry them. It would also need the independent new-key budget and truthful multi-piece provenance preserved through that adapter. This work changes no shared interface. Any new calibration or training must use clean grouped exclusions and separate evidence.

No final-slice, CASMI or confirmation-panel metric was read. No public-board score is projected; under repository policy a public-score difference below 0.03 does not establish superiority. Keep the research evidence separate from a production promotion decision. [Final status and commits](STATUS.md).
