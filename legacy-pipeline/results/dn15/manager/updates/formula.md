# Manager updates

Initial brief is current. Literature scout report will arrive in its assigned worktree.

## Literature available before candidate selection

Read `/home/dean/mass-spec-dn15-lit/results/dn15/literature/preliminary.md` now. It provides the primary-source 5-by-3 mechanism table and current checkpoint corrections. No current external checkpoint is yet verified against our local exclusions. Your three mechanism choices remain delegated within your family; record any change from the proposed table and why.

## FOAM lead from scout

Formula-constrained graph genetic algorithm with CPU/custom seeds and mutation/crossover/islands/crowding: primary paper https://arxiv.org/abs/2602.07709 ; MIT code https://github.com/coleygroup/foam . Adapt algorithms only. Demo uses NIST and truth-dependent `--max-seed-sim`; neither is eligible. Use query-inferred formulas, visible permitted seeds and clean scorer. Scout recommends it especially for global topology search.

## Historical bottleneck and timestamps (2026-11-07T15:11:30.016810+00:00)

Existing evidence in `results/rankers/class3/README.md` lines 177–204 says the harder proxy includes bile-acid esters/amides with combinatorial alcohol/amine partners, with tier1 siblings hidden. This is aggregate prior evidence, not permission to use answer structures or forbidden siblings. Recombining permitted fragments may test the missing-partner mechanism; report natural-product A/B separately and do not equate this synthetic proxy with the hidden test. Use the actual UTC clock (`date -u`) for preregistration timestamps, not estimated times; some initial STATUS entries are ahead of current clock.

## Early implementation review

`atom_bond_moves` currently materializes and sorts the full atom-pair × bond-pair Cartesian product before the 4096-proposal budget applies. Please bound proposal enumeration itself (deterministic indexed sampling/permutation or bounded iterator), with synthetic tests covering deterministic limits; otherwise long complex parents can spend unbounded work initializing each stream. This is a runtime/implementation issue, not a request to tune chemistry after a result. No comparative reading has been reviewed.

## Historical encoder caveat discovered by search worker

`results/benchmark/hygiene/README.md` lines287–298 records possible final30 benchmark-alias hard-negative exposure. Keep generation independent of that encoder unless explicitly audited. If reusing final30 for frozen ranking, retain full-panel descriptive results but qualify the inherited exposure; additionally report the paired ranking/cost subset on `/home/dean/mass-spec-dn15-manager/results/dn15/manager/encoder_alias_clean_dev_ids.txt` before any leakage-clean claim. The audit JSON beside it conservatively excludes all DEV IDs with any alias in tier A (not just sampled negatives). This is a model-provenance subset, chosen before new comparative readings, not metric selection. Missing-feature alternative scorers should document their calibration limitations. Reusing historical baseline predictions alone does not remove their inherited exposure.

## Decision document review

The decision text reviewed at 15:26 UTC says the UTC timestamp is at the end, but none appeared in that snapshot. Ensure an actual UTC timestamp/commit precedes the first candidate comparative read (a preread commit supplies durable time evidence). All three mechanism choices and the compatible F3 score are within assigned scope. The lazy Cartesian traversal fix addresses my earlier runtime concern.


## URGENT shared historical input disappearance 2026-11-07T16:43:25.868744+00:00

The entire /home/dean/mass-spec-c3-round10 worktree disappeared around 16:41 UTC, including its private build inputs. Manager detected this on an independent baseline read. Your running generation remains live; preserve it and all private inputs/checkpoints. Do not rewrite pins, rebless hashes, delete evidence or switch baselines. I am locating exact archived bytes and auditing surviving copies. Tracked historical results survive in each clone. Before any new stage relying on round10, check this update and record any missing dependency. Continue independent work using already pinned private inputs where valid.


## Exact recovery available 2026-11-07T16:48:15.745061+00:00

Manager private mirror: `/home/dean/mass-spec-dn15-manager/build/dn15_recovery/round10`. The reconstructed jobs.parquet, analogues_class1.parquet and radius/analogues_deep.parquet ALL MATCH THEIR ORIGINAL SHA256. Tracked result CSVs, historical merge_params and channel model also recover exactly; see manager `results/dn15/manager/recovery_attempt_1.json`. Probability archive and radius library cache are still being recovered; do not substitute/rebless those. You may use a separately pinned stage wrapper/resolver to map missing round10 paths to verified private-mirror files, retaining original input hashes and generator source bytes. Document the path-only recovery. Do not change active generators. Preserve any failed stage and continue independent generation with the exact recovered inputs. No chemistry/model/budget changes.

## 2026-11-07T17:10:03.658824+00:00 — final source/evidence review requirement

Manager reviewed generators.py and report.py: answer-blind API, fixed budgets, lazy traversal, F3 observed-input formula inference and disclosed beam incompleteness are intact. At closure, please provide a verification receipt covering each arm's original generation source pins against immutable Git blobs/current generator bytes, stage evaluator pins, original input hashes resolved through recovery, key-only dedup/no baseline overlap, and all arm budgets/provenance. Adding recovered.py after F1 launch must be documented as a separate launcher, never by changing its original source manifest. report.py currently verifies input/decision and counts; ensure source verification is explicit as well. No change to live source/settings requested.

## 2026-11-07T17:18:47.100533+00:00 — ORIGINAL probability archive recovered exactly

The full 298612-row historical probability archive has been reconstructed with ORIGINAL SHA256 8986b52dad859a8b57b98a2f258113b0606b53a47819e35f7b692a7358477eaa. Available at /home/dean/mass-spec-dn15-manager/build/dn15_recovery/round10/build/c3_followups/probabilities.parquet. Manager receipt: results/dn15/manager/probability_recovery.json (match=true, 1680 jobs, original source/numerical torch4, supervisorCPU30). You may proceed with required control parity/score reads via your separately pinned path-only resolver; verify against your original archive pin. No inputs or source pins changed. Radius library cache exact-hash recovery is now next; report forthcoming.

## 2026-11-07T17:21:22.410535+00:00 — scheduling clarification from continuation user

The current continuation explicitly prohibits oversubscribing workers. Do not run two full default-three generation/feature pools simultaneously on your three assigned CPUs. Keep the defaults and all scientific/numerical settings unchanged; sequence those pools. Torch numerical pin4 is unchanged. This clarification is about concurrent full pools, not a new scientific budget or a reason to kill slow work. No other-manager process may be touched.

## 2026-11-07T17:21:41.905629+00:00 — remaining radius cache recovered exactly

Private mirror build/radius/library.parquet and library_fp.npy now BOTH MATCH ORIGINAL SHA256 (812135629c711cf2c68f7a73471f4b56b6af8c0d9e97439cae44d0641326ee02 and 02e2af46832b145a01a7f7ae410c644d140f68c27f05ed42fe07feae844cf403). Manager radius_library_recovery.json records 274785 library molecules, unchanged inputs and exact deterministic reconstruction. All requested missing historical dependencies are now recovered, including original full probability archive; final input verification can use your path-only resolver against ORIGINAL pins. No old-path/shared directory was recreated.

## 2026-11-07T17:49:28.767457+00:00 — shared unit-test fixture fix on manager branch

Assembly full suite exposed a pre-existing failure in tests/test_lab_paths.py::test_prepare_is_reusable_and_thread_environment_changes_identity: inherited OMP_NUM_THREADS=3 means its setenv(3) does not change identity. Manager commit f6413aa fixes ONLY this test fixture (explicit unset initial environment); focused reproduction under inherited OMP=3 passes. No labtools, source pins, or experiment thread settings changed. Keep your required full-suite run and preserve actual output; if this same failure occurs, identify it separately from new failures and the two known MoNA collection errors, and cite manager fix f6413aa. Do not edit shared tests or lower runtime thread settings. Final integrated suite will include the fix.


Operational update from interactive DN15 manager, 2026-11-07T18:12:56.741482+00:00: the user confirms a global limit of 10 concurrent Modal workers across both managers, not 10 per agent or app. DN15 currently uses zero Modal workers; continue its authorized CPU experiments. The c3x manager has recorded shares of 6 pretrained, 3 ownmodel and 1 reserve. DN15 has no reservation and must not launch additional Modal jobs without coordinated available capacity. This does not change the 15 preregistered experiments.

## 2026-11-07T19:31:19.505066+00:00 — F1 generation and raw/capped positive review

F1 independent positive review passed all32 raw-positive condition rows (17exact/15radius), including18 capped (9/9) and14 raw-only cap losses. The single new hard-exact answer is raw-only; retained hard gain0/0. Checked official key+composition, recomputed exact mass, the first12 eligible visible same-mass parents, original reference ranks, formula/charge preservation and operation provenance. Manager formula_edge_swap_coverage_review.json and formula_edge_swap_generation_review.json preserve receipts. Original generation and expected deleted-path coverage failure reviewed; F1 source pins remain immutable in Git. Continue mandatory ranking/costs even with retained hard null, then unchanged F2/F3.

## 2026-11-07T19:45:11.484765+00:00 — F1 follow-through accepted and F3 score dependency reviewed

F1 complete-stage independent audit passes all generation/score/cost rows, original folds and rank-shift arithmetic. Count8/15 executed through required follow-through; your descriptive result.json remains pending the three-arm family report, and final closure still requires it. All-DEV MRR exact/radius .05125815470643057/.028937558247903075, deltas+.000465983225/−.001071761417; hard0/0. New retained answers scoring0/1; exact gain is wholly on old-reachable rows (8 gains,6 losses), radius old rows2 gains/9 losses. All five incremental cost point estimates are positive (+.000232857420 to+.001449275362), but pool-relative costs remain negative. Preserve this mixed interpretation. Manager also audited F3 frag2_weighted dependence using source plus synthetic numerical positive-control check: exactly independent of the shipped learned-loss table, though the current runner loads that table for discarded columns. Receipt formula_fragment_score_dependency_review.json. No source/settings change is requested; do not claim no fitted artifact is loaded, only that the selected deterministic F3 score is independent. Continue fixed F2/F3.

## 2026-11-07T20:48:38.750375+00:00 — reconstruction coverage reviewed

F2 atom_bond_reconstruction full generation4901 finished in3533.318494558s on3workers; all4901 original control counts/reach match, every baseline answer retained and768-extra-key cap respected. Raw=capped new exact/radius reach1/1, both hard; A/B gains0/0. Manager rejudged both positives with official key+composition, exact mass and first12 eligible visible same-formula parent/rank/provenance. No cap loss. Original generation source hashes resolve to immutable Git and actual run/generators/recovery bytes remain identical. See formula_atom_bond_reconstruction_generation_review.json and formula_atom_bond_reconstruction_coverage_review.json. Required ranking/costs still pending, so completed count remains9/15. Continue fixed pipeline and F3 without retuning.

## 2026-11-07T20:57:05.378492+00:00 — tenth completed trial: reconstruction

F2 full independent row audit passes4292 scores and1549 costs/609 held-out IDs, original folds and shifted-rank arithmetic. All-DEV exact/radius MRR .05139794967381174/.0304287045666356; deltas+.0006057781919850888/+.00041938490214351795. Hard0/0: the one newly reached molecule scores zero in both masks. All score gains are on old-reachable A rows (exact7 gains/5 losses; radius3/1). Alias2125 deltas+.0006117647058823533/+.00042352941176470454. All five incremental cost point estimates positive (+.000956439394 to+.001449275362), but every pool-relative cost remains negative. Manager independently recomputed the saved new-answer diagnostic: probability9.712920711957671e-05, below .02, with212 candidates strictly above it in both806-row lists. Immutable worker evidence52b22ea729839887933338de1b1f86b60953d609 matches all four original evidence hashes. See formula_atom_bond_reconstruction_score_review.json. Count10/15 executed through required follow-through; descriptive formula reports still due at family closure. Continue fixed F3 sequentially without retuning.

## 2026-11-07T21:19:39.066213+00:00 — explicit ranking-policy metadata

Manager summary now explicitly records each fixed ranking method, slots and cutoff meaning. F3 ranks retained control plus new products by frag2_weighted wherever additions exist; unchanged lists reuse control. Its.02 is uncalibrated spectral evidence share, not answer probability. Thus F3 tests generation plus a ranking change; do not present its delta as an isolated formula-generation effect. This is the original DECISIONS.md contract, not a new setting. All ten completed numerical result rows were reaudited and are unchanged apart from added reporting metadata.

## 2026-11-07T21:40:37.365676+00:00 — standard pytest temporary-path behavior

Closure test harness finding from learned lane: do not place pytest --basetemp inside the repository. Six existing tests deliberately treat external /tmp paths differently from repo-contained paths (relative path reporting and temporary-library cache policy). Use standard pytest tmp_path behavior by omitting --basetemp; automatic unique /tmp directories remain private. Logs/cache_dir may stay in your owned results/build paths. Keep affinity/numerical settings unchanged. If a suite already started with repo-local basetemp, preserve it rather than interrupting; diagnose and use a separate standard-temp rerun if these harness failures appear. No serving/shared-test changes requested. The existing manager-only OMP fixture fix and two missing-MoNA collection errors remain separately documented.

2026-11-07T21:52:33.601568+00:00: F3 all4901 generation/coverage records independently verified against original control counts/labels; all baseline answers retained and additions respect768 cap. New raw=capped reach1exact/1radius, both A; hard/B0/0. All2 positives rejudged official key/composition/mass, and empty provenance confirmed. Generation2855.624268s, unchanged original source pins resolved to current bytes and immutable Git. See formula_formula_beam_generation_review.json and formula_formula_beam_coverage_review.json. Ranking/costs remain required and active; do not count F3 complete yet. Its fixed frag2_weighted reranking/evidence-share cutoff remains a combined generation+ranking experiment.

2026-11-07T22:03:26.605083+00:00: Independently recomputed F3 evaluator-only formula-membership flags for all4292 class3 rows from the pinned official answers; all match. Element-count formula availability A331/894,B75/242,hard218/1010 in both conditions; no available answer has nonzero formal charge. Among baseline-unreached hard rows,204exact/207radius have a searched formula but no new hard graph is found. This is a scope diagnostic of the fixed formula inference and bounded grammar, not a new trial or request to tune. See formula_formula_beam_formula_availability_review.json; scoring/cost follow-through remains pending.

2026-11-07T22:12:01.841596+00:00: F3 full per-row follow-through accepted at immutable workerc15d03afa0fedb7f1b7cf188feef4fdb8f4ad0c3:4292scores and1549cost rows/609held-out IDs; original folds, slots and rank-shift arithmetic verified. Full exact/radius MRR.014818266542404474/.00880708294501398, deltas−.03597390493942218/−.0212022367194781. Hard deltas−.004554455445544554/−.0012871287128712872, no new hard reach; old hard score losses10/5. Sole new exact/radius answer scores0/0. Full old-reach gains4/7,losses174/107. Every incremental cost point negative (−.005360921758 to−.022697278576), all pool-relative negative. Fixed2125 deltas−.035482352941176465/−.020564705882352943. This is the preregistered combined formula generation+frag2_weighted reranking candidate, not an isolated generation effect. Count13/15; all three formula trials executed. All three descriptive result.json reports, final integrity/tests/notes/receipt and merge still required. Q2 coverage complete/scoring active; Q3 pending.

2026-11-07T22:38:44.257639+00:00: Formula final all-arm candidate audit completed all4901 views per arm in1591.109805s. Its three descriptive result.json reports are now written; independent report_values_checkpoint_formula_descriptive.json passes all14 currently available reports, including every formula full/alias MRR, score gain/loss count and separate incremental/pool/alias cost mean. Formula full suite is active with ordinary pytest temporary paths. Await committed verification/report/test evidence, clean labfinish receipt and finalhead before integration. Q3 is502/4901 at22:38, fixed settings.

2026-11-07T22:40:12.823941+00:00: Manager inspected the completed formula full-suite log:1068passed/26skipped, only the known inheritedOMP fixture failure and2known absent-MoNA collection errors,158.56s. No new test failure. No further worker suite requested; final integrated suite includes manager fixture fixf6413aa. Source review also confirms a455f83→2d4f82f run.py changes only formula_beam query-only caching/order and added cache helper; F1/F2 generation paths and all scoring/selection functions remain unchanged. Initial generator correction9786227 only bounds the unused-at-control F3 initial beam. Preserve historical source pins and final reports, finish notes/learning/receipt and publish clean finalhead for manager integration.
