# Manager updates

Initial brief is current. Literature scout report will arrive in its assigned worktree.

## Literature available before candidate selection

Read `/home/dean/mass-spec-dn15-lit/results/dn15/literature/preliminary.md` now. It provides the primary-source 5-by-3 mechanism table and current checkpoint corrections. No current external checkpoint is yet verified against our local exclusions. Your three mechanism choices remain delegated within your family; record any change from the proposed table and why.

## Historical bottleneck and timestamps (2026-11-07T15:11:30.016810+00:00)

Existing evidence in `results/rankers/class3/README.md` lines 177–204 says the harder proxy includes bile-acid esters/amides with combinatorial alcohol/amine partners, with tier1 siblings hidden. This is aggregate prior evidence, not permission to use answer structures or forbidden siblings. Recombining permitted fragments may test the missing-partner mechanism; report natural-product A/B separately and do not equate this synthetic proxy with the hidden test. Use the actual UTC clock (`date -u`) for preregistration timestamps, not estimated times; some initial STATUS entries are ahead of current clock.

## Historical encoder caveat discovered by search worker

`results/benchmark/hygiene/README.md` lines287–298 records possible final30 benchmark-alias hard-negative exposure. Keep generation independent of that encoder unless explicitly audited. If reusing final30 for frozen ranking, retain full-panel descriptive results but qualify the inherited exposure; additionally report the paired ranking/cost subset on `/home/dean/mass-spec-dn15-manager/results/dn15/manager/encoder_alias_clean_dev_ids.txt` before any leakage-clean claim. The audit JSON beside it conservatively excludes all DEV IDs with any alias in tier A (not just sampled negatives). This is a model-provenance subset, chosen before new comparative readings, not metric selection. Missing-feature alternative scorers should document their calibration limitations. Reusing historical baseline predictions alone does not remove their inherited exposure.

## Continuation verification review (2026-11-07, before first coverage read)

Reviewed pending_verification_notes.txt. Donor membership should indeed use the first N supplied-SMILES relatives with their original ranks, matching generation, rather than an original-rank cutoff. Filtering query spectra to DEV before parsing is a useful isolation correction; ID-only offsets are acceptable. Preserve the completed single_cut source pin and link its original producer commit/snapshot. Because source_hashes currently includes every package file, editing audit.py/score.py after generation still creates a historical-versus-current hash difference: handle that explicitly by verifying the old attempt against its immutable producer and the corrected evaluation against its own source pin. Never rewrite the original generation pin or imply its bytes match the new tree. No candidate chemistry/budget change is needed.


## URGENT shared historical input disappearance 2026-11-07T16:43:25.868744+00:00

The entire /home/dean/mass-spec-c3-round10 worktree disappeared around 16:41 UTC, including its private build inputs. Manager detected this on an independent baseline read. Your running generation remains live; preserve it and all private inputs/checkpoints. Do not rewrite pins, rebless hashes, delete evidence or switch baselines. I am locating exact archived bytes and auditing surviving copies. Tracked historical results survive in each clone. Before any new stage relying on round10, check this update and record any missing dependency. Continue independent work using already pinned private inputs where valid.


## Exact recovery available 2026-11-07T16:48:15.745061+00:00

Manager private mirror: `/home/dean/mass-spec-dn15-manager/build/dn15_recovery/round10`. The reconstructed jobs.parquet, analogues_class1.parquet and radius/analogues_deep.parquet ALL MATCH THEIR ORIGINAL SHA256. Tracked result CSVs, historical merge_params and channel model also recover exactly; see manager `results/dn15/manager/recovery_attempt_1.json`. Probability archive and radius library cache are still being recovered; do not substitute/rebless those. You may use a separately pinned stage wrapper/resolver to map missing round10 paths to verified private-mirror files, retaining original input hashes and generator source bytes. Document the path-only recovery. Do not change active generators. Preserve any failed stage and continue independent generation with the exact recovered inputs. No chemistry/model/budget changes.

## 2026-11-07T17:07:21.083358+00:00 — manager BRICS coverage review

Independently rejudged all 77 new exact/radius positive jobs (3 hard) from capped raw products using official key+composition, visible first-64 usable supplied donors, distinct source keys and original ranks. All passed; receipt at results/dn15/manager/assembly_brics_linker_coverage_review.json. Raw/capped full per-row table audit passed, no baseline losses. Continue declared ranking/cost follow-through and fixed scaffold_graft. Probability replay now past 950/1680 feature jobs; radius cache script prepared for exact-hash recovery afterward.

## 2026-11-07T17:18:47.100533+00:00 — ORIGINAL probability archive recovered exactly

The full 298612-row historical probability archive has been reconstructed with ORIGINAL SHA256 8986b52dad859a8b57b98a2f258113b0606b53a47819e35f7b692a7358477eaa. Available at /home/dean/mass-spec-dn15-manager/build/dn15_recovery/round10/build/c3_followups/probabilities.parquet. Manager receipt: results/dn15/manager/probability_recovery.json (match=true, 1680 jobs, original source/numerical torch4, supervisorCPU30). You may proceed with required control parity/score reads via your separately pinned path-only resolver; verify against your original archive pin. No inputs or source pins changed. Radius library cache exact-hash recovery is now next; report forthcoming.

## 2026-11-07T17:21:22.410535+00:00 — scheduling clarification from continuation user

The current continuation explicitly prohibits oversubscribing workers. Do not run two full default-three generation/feature pools simultaneously on your three assigned CPUs. Keep the defaults and all scientific/numerical settings unchanged; sequence those pools. Torch numerical pin4 is unchanged. This clarification is about concurrent full pools, not a new scientific budget or a reason to kill slow work. No other-manager process may be touched.

## 2026-11-07T17:21:41.905629+00:00 — remaining radius cache recovered exactly

Private mirror build/radius/library.parquet and library_fp.npy now BOTH MATCH ORIGINAL SHA256 (812135629c711cf2c68f7a73471f4b56b6af8c0d9e97439cae44d0641326ee02 and 02e2af46832b145a01a7f7ae410c644d140f68c27f05ed42fe07feae844cf403). Manager radius_library_recovery.json records 274785 library molecules, unchanged inputs and exact deterministic reconstruction. All requested missing historical dependencies are now recovered, including original full probability archive; final input verification can use your path-only resolver against ORIGINAL pins. No old-path/shared directory was recreated.

## 2026-11-07T17:39:51.791993+00:00 — manager scaffold coverage review passed

Independently rejudged all14 new positive exact/radius rows (8/6, hard0/0), official key+composition, cap retention and first96 supplied visible donor identities/original ranks. All pass. Receipt manager assembly_scaffold_graft_coverage_review.json; full per-row raw/capped/denominator audit also passed. Continue required scoring/costs and full closure. Preserve the hard-proxy null as scoped to this declared 1–4-exit graft mechanism.

## 2026-11-07T17:43:47.672910+00:00 — all three metric tables reviewed

Manager per-row audit passes all three completed trials; A3 ΔMRR+0.001258/+0.000885,hard0/0,worst incremental cost−0.000696. Round count now5/15. Continue final verification/tests/receipt. Small reporting clarification: coverage.json contains nn_lib bin distributions and median; please link the full empirical observations in ../../c3_followups/novelty.csv from final README (already tracked/pinned), so readers can distinguish full values from bin summaries. No metric/source-pin rewrite requested.

## 2026-11-07T17:48:37.749653+00:00 — shared test failure owned by manager

Reviewed full traceback and your unchanged-source diagnosis: test_lab_paths expects setenv(OMP_NUM_THREADS,3) to change inherited OMP=3. This is a pre-existing test fixture collision with the assigned launcher environment, not assembly code. Manager will fix tests/test_lab_paths.py to establish an explicit initial fixture environment, run the focused test, and include it in final integrated suite. Preserve full-suite failure and focused diagnostic evidence; do not modify shared tests/labtools or experiment thread counts. You can close after all owned verification/notes/receipt, stating this exact manager integration fix.

## 2026-11-07T17:49:28.767457+00:00 — shared unit-test fixture fix on manager branch

Assembly full suite exposed a pre-existing failure in tests/test_lab_paths.py::test_prepare_is_reusable_and_thread_environment_changes_identity: inherited OMP_NUM_THREADS=3 means its setenv(3) does not change identity. Manager commit f6413aa fixes ONLY this test fixture (explicit unset initial environment); focused reproduction under inherited OMP=3 passes. No labtools, source pins, or experiment thread settings changed. Keep your required full-suite run and preserve actual output; if this same failure occurs, identify it separately from new failures and the two known MoNA collection errors, and cite manager fix f6413aa. Do not edit shared tests or lower runtime thread settings. Final integrated suite will include the fix.


Operational update from interactive DN15 manager, 2026-11-07T18:12:56.741482+00:00: the user confirms a global limit of 10 concurrent Modal workers across both managers, not 10 per agent or app. DN15 currently uses zero Modal workers; continue its authorized CPU experiments. The c3x manager has recorded shares of 6 pretrained, 3 ownmodel and 1 reserve. DN15 has no reservation and must not launch additional Modal jobs without coordinated available capacity. This does not change the 15 preregistered experiments.
