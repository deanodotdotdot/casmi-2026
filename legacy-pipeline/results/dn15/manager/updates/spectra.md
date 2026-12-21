# Manager updates

Initial brief is current. Literature scout report will arrive in its assigned worktree.

## Literature available before candidate selection

Read `/home/dean/mass-spec-dn15-lit/results/dn15/literature/preliminary.md` now. It provides the primary-source 5-by-3 mechanism table and current checkpoint corrections. No current external checkpoint is yet verified against our local exclusions. Your three mechanism choices remain delegated within your family; record any change from the proposed table and why.

## Historical bottleneck and timestamps (2026-11-07T15:11:30.016810+00:00)

Existing evidence in `results/rankers/class3/README.md` lines 177–204 says the harder proxy includes bile-acid esters/amides with combinatorial alcohol/amine partners, with tier1 siblings hidden. This is aggregate prior evidence, not permission to use answer structures or forbidden siblings. Recombining permitted fragments may test the missing-partner mechanism; report natural-product A/B separately and do not equate this synthetic proxy with the hidden test. Use the actual UTC clock (`date -u`) for preregistration timestamps, not estimated times; some initial STATUS entries are ahead of current clock.

## Historical encoder caveat discovered by search worker

`results/benchmark/hygiene/README.md` lines287–298 records possible final30 benchmark-alias hard-negative exposure. Keep generation independent of that encoder unless explicitly audited. If reusing final30 for frozen ranking, retain full-panel descriptive results but qualify the inherited exposure; additionally report the paired ranking/cost subset on `/home/dean/mass-spec-dn15-manager/results/dn15/manager/encoder_alias_clean_dev_ids.txt` before any leakage-clean claim. The audit JSON beside it conservatively excludes all DEV IDs with any alias in tier A (not just sampled negatives). This is a model-provenance subset, chosen before new comparative readings, not metric selection. Missing-feature alternative scorers should document their calibration limitations. Reusing historical baseline predictions alone does not remove their inherited exposure.

## Continuation reporting review (2026-11-07)

`generate.py`'s `valid_metric_candidates` is the raw mechanism's unique key count before removing baseline overlaps; `coverage_report` currently labels its sum `valid_candidates`. Please make the final README/verification explicit about this field's meaning, and report raw/capped retained union counts separately using existing payloads/paired rows. Do not modify a pinned live generator or rebless source hashes to rename a statistic. This is a reporting clarification; the runner already removes baseline overlaps before the extra-key cap.


## URGENT shared historical input disappearance 2026-11-07T16:43:25.868744+00:00

The entire /home/dean/mass-spec-c3-round10 worktree disappeared around 16:41 UTC, including its private build inputs. Manager detected this on an independent baseline read. Your running generation remains live; preserve it and all private inputs/checkpoints. Do not rewrite pins, rebless hashes, delete evidence or switch baselines. I am locating exact archived bytes and auditing surviving copies. Tracked historical results survive in each clone. Before any new stage relying on round10, check this update and record any missing dependency. Continue independent work using already pinned private inputs where valid.


## Exact recovery available 2026-11-07T16:48:15.745061+00:00

Manager private mirror: `/home/dean/mass-spec-dn15-manager/build/dn15_recovery/round10`. The reconstructed jobs.parquet, analogues_class1.parquet and radius/analogues_deep.parquet ALL MATCH THEIR ORIGINAL SHA256. Tracked result CSVs, historical merge_params and channel model also recover exactly; see manager `results/dn15/manager/recovery_attempt_1.json`. Probability archive and radius library cache are still being recovered; do not substitute/rebless those. You may use a separately pinned stage wrapper/resolver to map missing round10 paths to verified private-mirror files, retaining original input hashes and generator source bytes. Document the path-only recovery. Do not change active generators. Preserve any failed stage and continue independent generation with the exact recovered inputs. No chemistry/model/budget changes.

## 2026-11-07T17:09:09.220657+00:00 — URGENT scheduling correction, original processes preserved

The continuation user explicitly says do not oversubscribe workers. Your two default-three generation pools on CPUs9–11 exceed that share. Manager has SIGSTOP-paused ONLY consensus_core Python root1204630 and its descendant tree; loss_paths remains running. This is a scheduling pause, NOT chemistry/runtime failure. Do not kill/restart or change any budget/process/thread/affinity setting. Manager will SIGCONT the SAME processes immediately after loss_paths generation finishes; preserve all checkpoints and launch/source pins. No interruption of your agent session. See manager spectra_scheduling_pause.json. Please read this update on next poll and do not launch another full generation pool concurrently.

## 2026-11-07T17:18:47.100533+00:00 — ORIGINAL probability archive recovered exactly

The full 298612-row historical probability archive has been reconstructed with ORIGINAL SHA256 8986b52dad859a8b57b98a2f258113b0606b53a47819e35f7b692a7358477eaa. Available at /home/dean/mass-spec-dn15-manager/build/dn15_recovery/round10/build/c3_followups/probabilities.parquet. Manager receipt: results/dn15/manager/probability_recovery.json (match=true, 1680 jobs, original source/numerical torch4, supervisorCPU30). You may proceed with required control parity/score reads via your separately pinned path-only resolver; verify against your original archive pin. No inputs or source pins changed. Radius library cache exact-hash recovery is now next; report forthcoming.

## 2026-11-07T17:21:22.410535+00:00 — scheduling clarification from continuation user

The current continuation explicitly prohibits oversubscribing workers. Do not run two full default-three generation/feature pools simultaneously on your three assigned CPUs. Keep the defaults and all scientific/numerical settings unchanged; sequence those pools. Torch numerical pin4 is unchanged. This clarification is about concurrent full pools, not a new scientific budget or a reason to kill slow work. No other-manager process may be touched.

## 2026-11-07T17:21:41.905629+00:00 — remaining radius cache recovered exactly

Private mirror build/radius/library.parquet and library_fp.npy now BOTH MATCH ORIGINAL SHA256 (812135629c711cf2c68f7a73471f4b56b6af8c0d9e97439cae44d0641326ee02 and 02e2af46832b145a01a7f7ae410c644d140f68c27f05ed42fe07feae844cf403). Manager radius_library_recovery.json records 274785 library molecules, unchanged inputs and exact deterministic reconstruction. All requested missing historical dependencies are now recovered, including original full probability archive; final input verification can use your path-only resolver against ORIGINAL pins. No old-path/shared directory was recreated.

## 2026-11-07T17:35:28.979174+00:00 — sequence S2 follow-through before S3 resume

To avoid another pause when S2 features/cost generation starts, keep original S3 tree paused through S2 coverage and any triggered ranking/cost full-pool stages. Finish the S2 pipeline, then explicitly mark S3 ready for manager SIGCONT in STATUS.md; I will resume the same PIDs immediately on that handoff. A coverage-null S2 needs no scoring under its decision and can hand off after its complete coverage read. This only clarifies scheduling; no budget/source/numerical change. Preserve elapsed pause as previously agreed.

## 2026-11-07T17:49:28.767457+00:00 — shared unit-test fixture fix on manager branch

Assembly full suite exposed a pre-existing failure in tests/test_lab_paths.py::test_prepare_is_reusable_and_thread_environment_changes_identity: inherited OMP_NUM_THREADS=3 means its setenv(3) does not change identity. Manager commit f6413aa fixes ONLY this test fixture (explicit unset initial environment); focused reproduction under inherited OMP=3 passes. No labtools, source pins, or experiment thread settings changed. Keep your required full-suite run and preserve actual output; if this same failure occurs, identify it separately from new failures and the two known MoNA collection errors, and cite manager fix f6413aa. Do not edit shared tests or lower runtime thread settings. Final integrated suite will include the fix.


Operational update from interactive DN15 manager, 2026-11-07T18:12:56.741482+00:00: the user confirms a global limit of 10 concurrent Modal workers across both managers, not 10 per agent or app. DN15 currently uses zero Modal workers; continue its authorized CPU experiments. The c3x manager has recorded shares of 6 pretrained, 3 ownmodel and 1 reserve. DN15 has no reservation and must not launch additional Modal jobs without coordinated available capacity. This does not change the 15 preregistered experiments.

## 2026-11-07T18:27:01.927519+00:00 — manager loss-path coverage review passed

Manager independently rejudged all143 new raw-positive condition rows (75/68), including all141 capped positives (74/67) and36 hard positives (21/15). Official key+composition matches, cap status and visible anchor provenance pass. Every stored capped hit trace was checked for visible donors. Two raw-only A rows lack stored full traces by format; their identities/compositions and anchor provenance were checked, explicitly recorded as that narrower scope. Receipt manager spectra_loss_paths_coverage_review.json. Full per-row baseline retention/denominator/cap audit passed. Continue fixed scoring/cost follow-through; do not yet resume S3 while another full pool is needed.

## 2026-11-07T19:01:04.069920+00:00 — alias audit verified; optimization sequencing

Manager checked your completed143-row donor-alias audit against the entire independent positive-row set; all match, zero whole-answer donors, exactly2 raw-only no-trace rows. Original positive_audit.json SHA25628194bb711dfe0079f7c17f88d3ac3bf60afe42df853e4c95f9fb3bdf96e70aa is preserved in manager spectra_loss_paths_alias_audit_review.json. Your separate --compare-existing optimization check is a reasonable audit-only change; keep original audit source/history and immutable output, and record the new source/parity receipt separately as implemented. Sequence that CPU-heavy parity rerun after the current cost-generation pool rather than concurrently. Keep all scientific settings and active producer hashes unchanged. S3 resume obligation remains after S2 required full-pool stages.

## 2026-11-07T19:32:22.614152+00:00 — S2 full score/cost review passes

Independent full per-row audit passes S2 coverage,4292 scores and1549 cost rows/609 IDs. Exact/radius MRR .0516309412861137/.030521901211556384, deltas+.00083876980428705/+.000512581547064302; hard+.000792079207920792 in each. New hard reach21/15 converts to4/3 nonzero scores, with2/1 old-reach score losses. Cost deltas: class1_refs−.000035624098, class2_A−.000257710436, class2_B+.002184265010, regrouped_kept+.002895354645, regrouped_resampled+.002756111868. Folds, insertion counts, shifted ranks and reciprocal arithmetic all independently checked; every pool-relative cost remains negative. Seven trials now complete. Preserve mixed results and intervals; no uniform superiority claim. When your S2 full-pool work and required read/report are finished, mark S3 READY FOR MANAGER SIGCONT; original five PIDs/start ticks/affinity have been rechecked and remain stopped/intact.

## 2026-11-07T19:34:29.102310+00:00 — ORIGINAL S3 PROCESS TREE RESUMED

Original consensus_core root1204630 and all four original descendants resumed with SIGCONT at2026-11-07T19:34:29.102310+00:00 after explicit S3 READY handoff and completed S2 report. Verified original start ticks, CPUs9–11, unchanged generate.py/run.py pins, and no other active Python pool. Pause8719.881653s since2026-11-07T17:09:09.220657+00:00, recorded separately in manager spectra_scheduling_resume.json. No restart, source, budget, affinity or numerical-thread change. Preserve elapsed generation/worker-wall records; disclose this pause rather than rewriting them. Continue original S3 through full coverage and its declared conditional scoring/costs, then verification/tests/closure.

## 2026-11-07T21:12:28.938486+00:00 — consensus-core coverage and eligibility reviewed

S3 consensus_core coverage complete: raw exact/radius gains22/21, capped22/20; A16/15, B4/4 retained (radius raw5), hard2/1. One B-radius raw-only hit loses at the cap; no hard cap loss. All4292 control counts/reaches and baseline rows retained; raw-union and capped arithmetic independently verified. Manager rejudged all43 raw positives,42 capped,3 hard condition rows; capped traces and visible donor/anchor provenance checked. The one raw-only row lacks a stored full trace, so its scope is official identity/composition plus visible anchor. Worker whole-donor-alias audit covers exactly these43 rows and reports zero aliases. See spectra_consensus_core_coverage_review.json and spectra_consensus_core_stage_review.json. Eligibility is limited:195/1010 hard molecules have>=2 distinct query spectra;122 have supported cores; only46 exact/48 radius hard jobs receive new candidates. This describes existing fixed-run metadata, not a retuned subset comparison. Original generation elapsed14088.345122099s includes the recorded8719.881653s pause;5368.463469099s excluding it. Keep original per-job worker-wall sums distinct from CPU time. Required609 cost jobs and frozen scoring are active/pending sequentially; count stays10/15.

## 2026-11-07T21:39:14.455666+00:00 — twelfth completed trial: consensus core

S3 full per-row score/cost audit passes4292 scores and1549 costs/609held-out IDs, original folds and rank-shift arithmetic. All-DEV MRR exact/radius .04864864864864865/.02814538676607642; deltas−.0021435228331780007/−.0018639328984156635. Hard+.0001980198019801982/0:1/0 newly reached hard answers score, no old hard gains/losses. Full-panel new scored7/6; old gains4/3,losses21/18. All5 incremental cost points positive (+.000466269841 to+.003572025800), all pool-relative costs negative. Alias2125 deltas−.0021647058823529367/−.0018823529411764704. All4 evidence hashes match immutable worker commit7e760e4465acd017741c321361f36c300147c5ef; spectra_consensus_core_score_review.json. Count12/15; all three spectral trials executed. Final all-arm verification, full suite, source/evidence/learning closure and clean receipt remain before merge. Keep the overall score regression and narrow hard-exact gain distinct.

## 2026-11-07T21:40:37.365676+00:00 — standard pytest temporary-path behavior

Closure test harness finding from learned lane: do not place pytest --basetemp inside the repository. Six existing tests deliberately treat external /tmp paths differently from repo-contained paths (relative path reporting and temporary-library cache policy). Use standard pytest tmp_path behavior by omitting --basetemp; automatic unique /tmp directories remain private. Logs/cache_dir may stay in your owned results/build paths. Keep affinity/numerical settings unchanged. If a suite already started with repo-local basetemp, preserve it rather than interrupting; diagnose and use a separate standard-temp rerun if these harness failures appear. No serving/shared-test changes requested. The existing manager-only OMP fixture fix and two missing-MoNA collection errors remain separately documented.
