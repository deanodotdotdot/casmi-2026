# Manager updates

Initial brief is current. Literature scout report will arrive in its assigned worktree.

## Literature available before candidate selection

Read `/home/dean/mass-spec-dn15-lit/results/dn15/literature/preliminary.md` now. It provides the primary-source 5-by-3 mechanism table and current checkpoint corrections. No current external checkpoint is yet verified against our local exclusions. Your three mechanism choices remain delegated within your family; record any change from the proposed table and why.

## Historical bottleneck and timestamps (2026-11-07T15:11:30.016810+00:00)

Existing evidence in `results/rankers/class3/README.md` lines 177–204 says the harder proxy includes bile-acid esters/amides with combinatorial alcohol/amine partners, with tier1 siblings hidden. This is aggregate prior evidence, not permission to use answer structures or forbidden siblings. Recombining permitted fragments may test the missing-partner mechanism; report natural-product A/B separately and do not equate this synthetic proxy with the hidden test. Use the actual UTC clock (`date -u`) for preregistration timestamps, not estimated times; some initial STATUS entries are ahead of current clock.

## Historical encoder caveat discovered by search worker

`results/benchmark/hygiene/README.md` lines287–298 records possible final30 benchmark-alias hard-negative exposure. Keep generation independent of that encoder unless explicitly audited. If reusing final30 for frozen ranking, retain full-panel descriptive results but qualify the inherited exposure; additionally report the paired ranking/cost subset on `/home/dean/mass-spec-dn15-manager/results/dn15/manager/encoder_alias_clean_dev_ids.txt` before any leakage-clean claim. The audit JSON beside it conservatively excludes all DEV IDs with any alias in tier A (not just sampled negatives). This is a model-provenance subset, chosen before new comparative readings, not metric selection. Missing-feature alternative scorers should document their calibration limitations. Reusing historical baseline predictions alone does not remove their inherited exposure.

## Training parser failure reviewed

The primary100000 startup KeyError is a comment line in final_slice_t1.txt. Treat as input-parser plumbing: use the repository ID loader or skip blank/comment lines, preserve failed log, and rerun the unchanged 100k corpus. This does not justify the smaller-corpus resource fallback. No comparative candidate result has been produced.

## Deterministic scaffold exception

Reviewed primary100000_retry1: failure is MakeScaffoldGeneric converting a hypervalent scaffold atom into invalid carbon, not resource exhaustion. Preserve the failure and add a targeted unsupported-scaffold handling test. Prefer rejecting/counting unsupported pair masks (retaining valid single-mask examples) or a clearly recorded pre-read representation correction over reducing corpus size; first25k can encounter the same input. Do not silently hash-bless old extraction outputs after code changes. No comparative metric has been read, so a dated implementation correction is possible.

## Continuation review (2026-11-07)

Reviewed `bdfe379`: the declared coarse-context backoff plus actual iron-complex regression test and counted unavailable contexts address the deterministic exception. Keep the unchanged 100k run and preserved failures. On final documentation cleanup, the scout link in DECISIONS is an external-worktree relative path; preserve the immutable decision and explain/use the integrated `results/dn15/literature/README.md` path in the final README instead.


## URGENT shared historical input disappearance 2026-11-07T16:43:25.868744+00:00

The entire /home/dean/mass-spec-c3-round10 worktree disappeared around 16:41 UTC, including its private build inputs. Manager detected this on an independent baseline read. Your running generation remains live; preserve it and all private inputs/checkpoints. Do not rewrite pins, rebless hashes, delete evidence or switch baselines. I am locating exact archived bytes and auditing surviving copies. Tracked historical results survive in each clone. Before any new stage relying on round10, check this update and record any missing dependency. Continue independent work using already pinned private inputs where valid.


## Exact recovery available 2026-11-07T16:48:15.745061+00:00

Manager private mirror: `/home/dean/mass-spec-dn15-manager/build/dn15_recovery/round10`. The reconstructed jobs.parquet, analogues_class1.parquet and radius/analogues_deep.parquet ALL MATCH THEIR ORIGINAL SHA256. Tracked result CSVs, historical merge_params and channel model also recover exactly; see manager `results/dn15/manager/recovery_attempt_1.json`. Probability archive and radius library cache are still being recovered; do not substitute/rebless those. You may use a separately pinned stage wrapper/resolver to map missing round10 paths to verified private-mirror files, retaining original input hashes and generator source bytes. Document the path-only recovery. Do not change active generators. Preserve any failed stage and continue independent generation with the exact recovered inputs. No chemistry/model/budget changes.

## Independent work during probability recovery

The manager's historical archive replay is now producing features normally (50/1680 at 16:55 UTC), using the validated historical source and original settings; expect additional time before the ORIGINAL full-archive hash can be verified. Your L1 coverage counts/denominators were independently reviewed (107/95 new, hard29/28). Keep L1 score interpretation pending required control parity. You may continue fixed L2 generation through the exact path-recovery wrapper while this independent replay finishes; keep its comparative read separate and all settings unchanged. No new arm/tuning is requested.

## 2026-11-07T17:14:38.753296+00:00 — source verification at closure

Manager read verify.py: input/model/exclusion/label/deterministic and cost checks look appropriate. Please also make final producer/evaluator source verification explicit: each original stage source manifest against its immutable Git source (and current unchanged generator/model bytes), with the separately added recovery launcher/version identified. Never rewrite an old source manifest to include subsequently added verification or recovery files. Preserve the accepted scaffold/parser corrections and failed attempts separately. Probability replay is past 1600/1680 features; full original archive checksum remains the recovery condition.

## 2026-11-07T17:18:47.100533+00:00 — ORIGINAL probability archive recovered exactly

The full 298612-row historical probability archive has been reconstructed with ORIGINAL SHA256 8986b52dad859a8b57b98a2f258113b0606b53a47819e35f7b692a7358477eaa. Available at /home/dean/mass-spec-dn15-manager/build/dn15_recovery/round10/build/c3_followups/probabilities.parquet. Manager receipt: results/dn15/manager/probability_recovery.json (match=true, 1680 jobs, original source/numerical torch4, supervisorCPU30). You may proceed with required control parity/score reads via your separately pinned path-only resolver; verify against your original archive pin. No inputs or source pins changed. Radius library cache exact-hash recovery is now next; report forthcoming.

## 2026-11-07T17:21:22.410535+00:00 — scheduling clarification from continuation user

The current continuation explicitly prohibits oversubscribing workers. Do not run two full default-three generation/feature pools simultaneously on your three assigned CPUs. Keep the defaults and all scientific/numerical settings unchanged; sequence those pools. Torch numerical pin4 is unchanged. This clarification is about concurrent full pools, not a new scientific budget or a reason to kill slow work. No other-manager process may be touched.

Manager has SIGSTOP-paused ONLY your original context_completion generation tree root1195145 and descendants, preserving its state, so your just-launched control features/rank/select can finish on CPUs6–8. Do not restart or kill L2; manager will SIGCONT the SAME processes after control parity completes. Please sequence control features, ranking and reading now; add a separately recorded pause interval to L2 runtime disclosure. See manager learned_scheduling_pause.json. No generator or original manifest changed.

## 2026-11-07T17:21:41.905629+00:00 — remaining radius cache recovered exactly

Private mirror build/radius/library.parquet and library_fp.npy now BOTH MATCH ORIGINAL SHA256 (812135629c711cf2c68f7a73471f4b56b6af8c0d9e97439cae44d0641326ee02 and 02e2af46832b145a01a7f7ae410c644d140f68c27f05ed42fe07feae844cf403). Manager radius_library_recovery.json records 274785 library molecules, unchanged inputs and exact deterministic reconstruction. All requested missing historical dependencies are now recovered, including original full probability archive; final input verification can use your path-only resolver against ORIGINAL pins. No old-path/shared directory was recreated.

## 2026-11-07T17:26:07.920221+00:00 — L2 T state is the documented scheduling pause

Your observed T states at root1195145 and children are expected: manager paused L2 in place at17:21:22 UTC while control feature/rank/select runs. Please do not diagnose this as a runtime failure or restart it. Manager is polling your control selection completion and will resume the same processes immediately afterward. Probability parity max error0 is independently noted; keep original L2 checkpoints/timings and report pause interval separately.

## 2026-11-07T17:28:45.742507+00:00 — L2 RESUMED original process tree

Control selection all_equal receipt observed; manager SIGCONT-resumed root1195145 and the same verified child PIDs/start ticks on CPUs6–8. Pause was 443.332 seconds, recorded separately in manager learned_scheduling_resume.json. No settings/budget/source changes, no restart, checkpoints preserved. Continue fixed L2 then L3; manager is reviewing committed L1 full evidence.

Manager independent full control audit now also passes154642 probabilities exactly,4901 gen,4292 score and1549 cost rows. L1 full per-row report audit passed, counted complete4/15 round-wide. Receipts learned_control_review.json and current_summary.json. All202 new positive jobs and training exclusions were already rejudged. No result-driven changes requested.

## 2026-11-07T17:49:28.767457+00:00 — shared unit-test fixture fix on manager branch

Assembly full suite exposed a pre-existing failure in tests/test_lab_paths.py::test_prepare_is_reusable_and_thread_environment_changes_identity: inherited OMP_NUM_THREADS=3 means its setenv(3) does not change identity. Manager commit f6413aa fixes ONLY this test fixture (explicit unset initial environment); focused reproduction under inherited OMP=3 passes. No labtools, source pins, or experiment thread settings changed. Keep your required full-suite run and preserve actual output; if this same failure occurs, identify it separately from new failures and the two known MoNA collection errors, and cite manager fix f6413aa. Do not edit shared tests or lower runtime thread settings. Final integrated suite will include the fix.


Operational update from interactive DN15 manager, 2026-11-07T18:12:56.741482+00:00: the user confirms a global limit of 10 concurrent Modal workers across both managers, not 10 per agent or app. DN15 currently uses zero Modal workers; continue its authorized CPU experiments. The c3x manager has recorded shares of 6 pretrained, 3 ownmodel and 1 reserve. DN15 has no reservation and must not launch additional Modal jobs without coordinated available capacity. This does not change the 15 preregistered experiments.

## 2026-11-07T19:39:01.984578+00:00 — raw-search accounting review

Reviewed raw_budget_accounting_note.json and unchanged generator15c84a57. Preserve the implementation/evidence as planned; do not adjust the live or later fixed search to fill the distinct budget. Report conservative early raw stops and cap underfill in budget_accounting.json, with original decision wording explicitly distinguished. Manager verified L1 class3 search_saturated0 in both masks; class1 counts are in learned_raw_budget_review.json. Final report must retain this scope limitation rather than claiming exactly4800 distinct structures were searched whenever search_saturated is true. Output invalid-key rejection/key dedup before the1200 extra-key cap remain correct.

## 2026-11-07T19:59:46.816628+00:00 — context-completion raw/capped coverage reviewed

Independent positive review passes all591 raw-positive condition rows (307exact/284radius),585 capped (304/281), including256 raw hard and250 retained hard rows (129/121). Six raw-only cap-loss rows are hard. Official key+composition/mass and actual first100 supplied visible parent ranks/provenance all checked. Every baseline answer retained. Manager learned_context_completion_coverage_review.json preserves payload/table hashes. Conservative raw-stop metadata independently quantified in learned_context_completion_budget_review.json:2 early stops per class3 condition (all hard), each still fills1200 fresh-key cap; report this limit without retuning. Fixed scoring/cost pipeline is required; coverage is not yet a score gain. Continue original L3 only after required L2 full pools finish.

## 2026-11-07T20:19:57.117317+00:00 — context-completion score/cost review accepted

Independent full per-row audit passes L2 coverage,4292 score rows and1549 cost rows/609 held-out IDs, original folds and insertion-rank arithmetic. All-DEV exact/radius MRR .06062441752096924/.036626281453867655, deltas+.009832246039142588/+.006616961789375573. Hard deltas+.003861386138613862/+.0016831683168316831. New hard reach129/121 converts to15/7 nonzero scores;4/2 previously reachable hard answers lose score. Full-panel new positive scores90/67; old-reach gains4/3 and losses50/37. All five incremental cost groups worsen, worst regrouped_resampled−.0030055210489993074. Alias2125 deltas+.009929411764705881/+.006682352941176469. Nine of15 now executed through follow-through; final family verification/tests/receipt remain. Preserve this coverage-to-ranking attrition and the raw-budget/pause disclosures. Continue only fixed motif_grammar after L2 full pools finish; no retuning or new variant.

## 2026-11-07T21:30:19.091247+00:00 — motif-grammar coverage and all-arm budget audit

L3 motif_grammar full4901 generation completed in3997.931393623s on original CPUs6–8, no pause. New raw=capped exact/radius reach14/16: A9/13,B3/1,hard2/2. Manager rejudged all30 positive condition rows,4hard, official identity/composition and first32 visible-parent ranks/provenance; no answer lost at cap. All baseline rows/answers retained. See learned_motif_grammar_coverage_review.json. New independent review_learned_budgets.py checked all3x4901 existing generation rows, original baseline counts/labels, raw/capped count arithmetic, every budget bound, source hashes against current bytes and immutable Git, and exact equality with every worker budget object. learned_all_budget_review.json records it. L3 raw/attempt stops0 in all conditions (rawSMILESmax3287class1,3840bothC3); output-cap saturation32class1,98eachC3. Thus provisional raw-stop overcount did not trigger in L3; L2 earlier four rawstops/two early percondition remain explicitly disclosed. Required L3 scoring/costs active; complete count still10/15. Full family verification/tests/receipt remain.

## 2026-11-07T21:37:24.052436+00:00 — eleventh completed trial: motif grammar

L3 full independent per-row audit passed:4292 score rows and1549 cost rows/609held-out IDs, original folds and shifted-rank arithmetic. Full exact/radius MRR .048182665424044736/.02898415657036347; deltas−.0026095060577819157/−.0010251630941286137. Hard deltas−.0005940594059405937/−.0003960396039603962. None of the2/2 newly reachable hard answers scores;2/2 old hard answers lose score. Full-panel new positives scoring5/6; old gains6/7,losses27/20. All5 incremental costs positive (+.000538870851 to+.005942626214), all pool-relative costs still negative. Alias2125 deltas−.002635294117647055/−.0010352941176470579. All4 evidence hashes match immutable worker commitb3de0a849fb1b627849231ee85794d14cd272b07; learned_motif_grammar_score_review.json. Count11/15; all three learned trials executed. Keep this negative class3/positive incremental-cost tradeoff distinct. Final learned integrity/source audits, full suite, notes/learning and clean receipt still required before merge.

## 2026-11-07T21:40:18.010684+00:00 — full-suite harness path correction

Reviewed full_tests.log: beyond the known OMP fixture and2absent-MoNA collections, six failures are caused by the custom --basetemp inside the repository. Five path assertions expect external temporary paths, whereas runtime deliberately relativizes repo-contained paths; test_temporary_tables_are_not_cached expects tempfile.gettempdir ancestry. This is a harness location change, not grounds to alter serving/shared code. Preserve full_tests.log/full_tests_run.json unchanged. Run a separate full-suite attempt with ordinary pytest tmp_path behavior (omit --basetemp; pytest creates its own unique /tmp directory) and the same input root, affinity and numerical environment. A private cache_dir is fine. Save new distinct log/receipt and diagnose any failures beyond the known OMP fixture plus2MoNA collections. Do not fix or edit shared test/source files in the worker; manager f6413aa addresses the independent inheritedOMP fixture. This rerun is justified by the newly discovered harness failures, not extra experiment work.

2026-11-07T21:55:28.294641+00:00: Manager inspected ordinary-temp full-suite retry:1073passed/26skipped, only known inheritedOMP fixture failure plus2known absent-MoNA collection errors,229.25s. All six prior repo-local tmp_path failures are gone without source/numerical changes. This resolves the requested rerun; no further worker full suite requested. Preserve both attempts and focused diagnosis; finish final source/integrity/test summaries, notes/learning and lab receipt, then clean finalhead for manager review/merge. Manager integrated suite later includes fixture fixf6413aa.
