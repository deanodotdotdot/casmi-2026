# W16 Big1A: parent-guided neural structure editor

**Final status: `DROP` (pilot kill-gate failed — see Section 8 below).** A100 pilot trained 26,023 steps (`14.41 CU` shared-account upper bound, `model_health.py PASS`), reached `14.3%` `dev_2_3` Class 3B blind-formula `Hit@25` (`+7.5 pp` net-new vs 1-hop Reach), and `normal − spectrum_blind = -1.4 pp [-3.0, 0.0]` (`0.0 pp` on Enveda), showing the decoder ignored `S_query`. Archive-only record merged to `main` (code remains on `origin/rex-swarm/4-045659/w16-big1-neural-editor`).

*(Original Phase 0 pre-GPU design notes follow in Sections 1–7; final GPU pilot results are in Section 8.)*

## Hypothesis

The answer for many boardsim Class 3 queries is absent from every candidate pool, but a close relative ("parent",
Morgan-2048 Tanimoto >= 0.60) with a spectrum often exists in the 513k-molecule COCONUT GLACIER + measured reference pool.
A transformer that reads the parent's SMILES, the parent and query spectra, and the exact predicted formula can edit the
parent into the answer. The pilot kill-gate: on boardsim `dev_2_3` Class 3B (answer and its T >= 0.72 congeners
removed everywhere), using only blind predicted formulas, Hit@25 >= 25%, or net-new Hit@25 >= +10 pp over the shipped
1-hop Reach pool.

## 1. Unfiltered spectral parent retrieval (done, CPU)

Pool: 513,366 non-e180 parents (COCONUT GLACIER spectra + measured reference spectra; 1,153,801 spectra), minus the
488 `identity.load_protected()` keys (removed globally). No 1-step mass-delta gate: a parent only needs a spectrum and
|dMW| <= 200 Da. For each query we exclude the answer IK14s, the query's own shortlist and, under Class 3B, every
T >= 0.72 congener of the answer. Ranking: `prefilter` (binned fragment + neutral-loss cosine over the whole pool),
`modcos` (modified cosine on the top 1,500), `hybrid` (mean of the two).

Close-parent recall: the share of queries with a parent of T >= 0.60 (T >= 0.50) to the answer in the top K, hybrid
ranking, Class 3B.

| Dataset | n | Top-1 | Top-5 | Top-10 | Top-25 | Top-50 | Pool ceiling | Median best T, top 25 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| boardsim dev_2_3 | 1,175 | 17.3% (27.3%) | 29.5% (41.9%) | 34.3% (46.8%) | **40.5% (54.3%)** | 43.1% (57.8%) | 70.6% (86.0%) | 0.54 |
| Enveda natural products, folds 0-4 | 168 | 16.7% (30.4%) | 49.4% (62.5%) | 58.3% (70.8%) | **69.0% (78.6%)** | 74.4% (83.9%) | 97.0% | 0.66 |
| TIMS Bench plant standards, folds 0-4 | 17 | 0.0% (17.6%) | 23.5% (47.1%) | 23.5% (47.1%) | **52.9% (64.7%)** | 52.9% (64.7%) | 94.1% | 0.62 |

Under Class 3A (answer IK14 removed, congeners kept) boardsim dev_2_3 top-25 is 48.9% (58.9%). Modified cosine alone
is better at top 1 (boardsim 18.4%, Enveda 28.6%); the hybrid is better from top 5 on. For comparison, the H1
fingerprint arm (`w16_big1_unfilt_2hop`) reached 8.0% top-25 at T >= 0.60 on boardsim.

Files: `retrieval_benchmark.json` (all slices, rankings and regimes); `parent_top25_spectral.parquet` (hybrid, top 25,
both regimes; SHA-256 `cfb6fe6304bf0651379af413ffe72846a94adcf39f96655ca3b746ebace31aa7`; 0 protected rows), shared with
Big1 unfilt-2hop and Big3. Full table (3 rankings x 2 regimes x top 50) in
`build/w16_big1_neural_editor/retrieval/parent_topk.parquet`. Script: `pipeline/neural_editor/parent_retrieval.py`.

## 2. 1-hop Reach baseline (done, CPU)

`baseline_reach_1hop.py` asks whether the shipped 1-hop Reach live pool contains the answer, with the W14 helper
`compute_strict_tier3b_live_filter` unchanged. boardsim dev_2_3: Class 3A 39.7% (467/1,175), Class 3B 23.2%
(272/1,175). Enveda: 80.4% / 45.2%. TIMS Bench: 76.5% / 47.1%. These are pool containment at any rank, so they are an
upper bound for a top-25 comparison. The net-new count in the kill-gate uses this per-query table.

## 3. Leak-free close-analogue pair pack (done, CPU)

Each training example is `(query spectrum, parent spectrum, parent SMILES, child formula, formula difference) -> child
SMILES`. Molecules come from the W13 unified timsTOF pack (`is_train_mol` rows) and the COCONUT GLACIER pool, made
stereo-free and canonical with a verified round trip (same SMILES and same formula after re-parsing), neutral, at most
70 heavy atoms and 160 SMILES characters.

Exclusions (all counted in `pair_pack/manifest.json`; the audit raises if any count is non-zero):
- the 15,330 `collect_banned_keys()` keys (`casmi_files_read == 0`; see section 6 on this read), the 579 `identity.load_protected()` keys and the
  1,311 `w13_ma0b_excluded_mol_idx.json` rows, as children and as parents;
- every molecule with Morgan-2048 T >= 0.72 to any of 11,225 evaluation molecules (all Enveda, TIMS Bench, Public NP
  and GNPS answers in folds 0-4 plus the boardsim dev_2_3 primaries): 35,614 removed;
- train/validation split by generic Murcko scaffold bucket (20 of 1,000 buckets are validation), then every training
  molecule within T >= 0.72 of a validation molecule is removed (60,427 molecules, 469,963 pairs), so no congener
  cluster spans the split.

Pairs: each child takes up to 8 nearest parents with T in [0.45, 0.99] and |dMW| <= 200 Da. Result: 620,794 molecules,
349,083 children (56,952 with measured spectra, 160,848 e180, 131,283 GLACIER), 2,353,445 pairs (2,308,111 train,
45,334 validation), median T 0.60, median |dMW| 27 Da, 4.9% of pairs share the formula. Audit: banned, protected,
MA-0B and eval-congener children and parents all 0; split cluster leaks 0; child == parent SMILES 0.

94 molecules (B, Si, As, Se, Sn, Au and similar) have an element outside the 10-element token set. The loader drops
the 220 pairs that touch them (212 train, 8 validation). `pairs.py` now filters them at build time for future builds.
The vocabulary has 84 tokens. Every parent SMILES in the eval pack encodes with it. Pack size for upload: 479 MB.
Built in 42 minutes on 4 cores (`pipeline/neural_editor/pairs.py`; output `build/w16_big1_neural_editor/pair_pack/`).

## 4. Model, beam search and generation

- Tokens: the parent's stereo-free SMILES (random atom order on 30% of training examples), the exact target formula as
  per-element counts (C, H, N, O, P, S, F, Cl, Br, I), the signed per-element formula difference to the parent, and
  scalar dMW, RDBE and dRDBE.
- Spectra: up to 48 peaks each for the query and the parent, each peak with Fourier m/z and intensity features and a
  flag: direct match (<= 15 ppm), match after shifting by the parent-to-target mass difference, or both. Adduct,
  polarity, collision-energy bucket and spectrum kind (measured, e180, GLACIER) embeddings, each with an "unknown" row
  trained by random masking.
- Transformer encoder-decoder, d=384, 6+6 layers, 25.5M parameters, tied output embedding, KV-cached decoding.
- Spectrum-blind control: the same model with the query spectrum hidden and the match flags zeroed (10% of training
  examples are blind, so the control is in-distribution).
- Beam search (32 per parent and formula row) is constrained: no heavy atom past the target count, `)` only inside a
  branch, end only when every heavy-atom count equals the target and no ring or branch is open. Candidates are then
  filtered by RDKit validity and an exact `CalcMolFormula` match, made stereo-free and merged across parents by IK14.
- Formulas come only from the query's cube candidates after the regime's removal (blind surviving formulas, top 1-3
  by formula rank and LLR). Every query has at least one.

### Inference cost and the Kaggle projection (estimate; the pilot measures it)

Measured on this shared CPU host (4 threads, untrained 25.5M-parameter model, one real eval query): 1.53 s per decoding
step for 320 beams (10 parents x 1 formula x 32) and 2.71 s per step for 640 beams (20 rows). Parent SMILES in the eval
pack are 41 tokens long at the median (90th percentile 63), so a typical edit decodes about 45 steps. A full CPU run
of one query did not finish inside 15 minutes, so CPU inference is not an option on Kaggle.

GPU projection for the Kaggle workload (400 molecules, top-1 formula, 10 parents, beam 32, one mode): about 9.4 GFLOP
per decoding step, so about 0.42 TFLOP per molecule and 170 TFLOP in all. At an effective 10 TFLOPS fp16 per T4 that
is under 20 s of arithmetic per GPU. The real cost is per-step latency: about 45 steps x 400 molecules x about 15 ms
(kernel launches plus the beam bookkeeping) is about 270 s, or about 2.5 minutes on two T4s. With the top 3 formulas,
about 3x that. The projection is therefore 3 to 8 minutes, inside the 15-20 minute limit, but it is an estimate.
The pilot's `timing.json` gives the measured seconds per query on the allocated GPU. If the gate passes, a short T4
timing check (under 0.3 CU) should come before any Kaggle work.

## 5. Pilot plan and launcher (run on 7 December; result in section 8)

`pipeline/neural_editor/launch_colab.py` (session `w16-big1-ed`). It refuses to allocate without `--confirm-gpu-spend`
and a reviewer PASS record naming the current commit. GPUs H100 -> A100 -> L4, 4 rounds, a 90-second pause only after
a 503. The cumulative ledger, this segment's worst case and the 0.5 CU startup buffer must stay under 22 CU. Segment
budgets per GPU (fresh ledger): H100 4,290 s (2,205 s training, 945 s generation), A100 6,435 s (3,707 s / 1,588 s),
L4 15,540 s (12,600 s / 1,800 s). A fresh run sets its step count at step 100 to fit the training time; the trainer
also projects the run's compute units at step 100 and stops with its checkpoint saved if over the cap. Generation
runs only after a clean training exit and a passing health gate (section 7). Checkpoints
every 500 steps, synced every 1,800 s; `--resume-from` continues exactly (tested, bit-identical weights). An
independent shell watchdog runs `timeout 30 colab --config <out>/colab_meta/colab/sessions_w16-big1-ed.json stop -s
w16-big1-ed` on exit. The eval pack holds no answers (`contains_answers: false`; the answers stay in
`build/w16_big1_neural_editor/eval_truth.parquet`), and scoring is local (`score_generation.py`).

After the pilot: `score_generation.py --candidates <out>/candidates.parquet --eval-pack build/.../eval_pack --truth
build/.../eval_truth.parquet --baseline build/.../baseline_reach_1hop.parquet --timing <out>/timing.json` gives Hit@K
per slice, regime and mode, net-new over 1-hop Reach, normal-minus-blind paired differences with congener-cluster
bootstrap intervals, and the kill-gate verdict. Generation runs queries in a fixed random order, so a run cut short by
its time budget scores an unbiased subset.

## 6. Checks

- `scripts/run_tests.sh fast` and `pipeline/tests/test_w16_big1_neural_editor.py`: tokenizer round trip, exact-formula
  filter, constrained beam, gradient flow into every conditioning embedding including the "unknown" rows, spectrum-blind
  mode ignoring the query spectrum, zero banned / protected / MA-0B / eval-congener molecules in the real pair pack,
  zero train-val cluster leaks, 20-step training smoke with bit-identical resume on the tiny and the real pack, model
  health record schema, launcher dry run, refusal without authorization, the watchdog's stop command, and a launch past
  the dry run with a mocked session and the real pack file names.
- `scripts/preflight_branch.py`: PASS.
- Data access, current code: every dev table is read with a read-time predicate (`is_dev04 == True`, fold 0-4, and
  the queries' `(dataset, molecule_id)`). No CASMI, `sealed_1_3` or external-check rows are selected. The paths
  `build/evaluation/casmi*` and `build/casmi_reach_v2_cache/` were never opened. Disclosure: once, early on, I ran `ls`
  on the parent directory `/home/dean/mass-spec/build/evaluation/`, which shows the CASMI directory names. Nothing
  inside them was listed or opened. No runtime read trace exists; this statement comes from the code.
- Data access, Phase-0 history (before the review fixes, commits up to 4262bd04): four reads loaded whole tables
  before selecting dev rows. These were the shipped boardsim_ac manifest builder (all board rows, including
  `sealed_1_3`), `catalog.combined()` (all folds), `collect_banned_keys()` (the whole dev04 cube and the whole answer
  tables of the four dev datasets) and `DC.load_cube()` inside the 1-hop Reach baseline (the whole cube, including
  32 rows flagged `fold == "external_check"`). Those rows were in memory but never selected; every output used only
  the 1,242 dev queries. The pair pack and the first eval pack came from these reads.
- The review fixes reproduce those outputs with filtered reads. The query set is identical (1,242 rows, every
  column). The 11,225 evaluation molecules have the same fingerprint set. The rebuilt eval pack is identical (rows,
  queries, spectra). The shortlist exclusion is identical. The 1-hop Reach per-query hits are identical for Class 3A
  and 3B (`baseline_reach_1hop.json`, `check_against`). The ban set is the one exception. The filtered rebuild covers
  the protected keys, the frozen exclude lists and every dev fold 0-4 answer (3,134 keys; 6,510 in all). The
  shipped collector also banned answers of folds outside 0-4 (15,330 in all). The pair pack was built with the larger
  set, so it excludes both; its overlap with the filtered set is 0 (tested). The pack is not rebuilt.
- `pipeline/isomer_rank/stage.py` and `pipeline/config.py`: +0 lines.

## 7. Fixes after the pre-GPU review (post #88)

1. Health gate before evaluation. The remote command runs generation only if training exits 0 AND
   `pipeline/neural_editor/health_gate.py` passes. The gate checks that `last.pt` and `last.record.json` describe the
   same step, that the record uses the editor's schema and modules, and that `model_health.check_record` passes. A
   test runs the real remote shell command with stub programs: generation happens only when both exit codes are 0.
   Health groups: the final LayerNorms are measured with their stacks (`encoder` = encoder + `enc_norm`, `decoder` =
   decoder + `dec_norm`). Their own movement is still logged as `rel_l2_diagnostic_not_gated`. On the saved real-pack
   smokes this gives encoder 2.2% / decoder 2.7% at step 20 and 6.0% / 15.2% at step 300 (`enc_norm` alone 0.28%).
2. Read-time predicates in `common.read_board_manifest`, `common.dev04_ids_by_dataset`, `common.dataset_id_filter`,
   `leakage.dev04_truth_keys`, `leakage.ban_sets`, `leakage.eval_molecules` and `baseline_reach_1hop.py` (which
   replaces the shipped helper's two whole-table reads with filtered ones for its own process only).
3. `leakage.max_tanimoto_to_set` with the default `lo_frac=0` divided by zero and returned 0.0 for identical
   molecules. It now scans every row and is exact. Every production check used the positive-threshold path
   (`congener_mask`), so the pack audit was unaffected. A positive-control test covers it (CCO vs CCO gives 1.0; it
   also matches a brute-force matrix).

## 8. Pilot result (7-8 December 2026): kill gate FAIL -> DROP

**Verdict: DROP.** On dev_2_3 Class 3B (cluster-out) with the blind surviving formulas, the editor's Hit@25 is 14.3%
(21/147; exact 95% interval 9.1% to 21.0%), below the 25% gate. Its net-new Hit@25 over 1-hop Reach is 7.5 points
(11/147; interval 3.8% to 13.0%), below the +10-point gate. The spectrum-blind control shows that the spectrum adds
nothing: normal minus spectrum-blind Hit@25 is -1.4 points (cluster bootstrap interval -3.0 to 0.0) on dev_2_3 and
exactly 0 on Enveda natural products. The model works as a parent- and formula-conditioned analogue generator.

**Run.** Session `w16-big1-ed`, commit 04537079, A100 40 GB (H100 returned "Service Unavailable"). Two earlier
launches got no GPU at all (section 5 history: no VM assigned; ledger entries `allocated_gpu: null`). Training:
26,023 steps (refitted at step 100 from 0.105 s/step), batch 192, 2,757 s. Final validation loss 0.155 with spectra and
0.165 spectrum-blind, token accuracy 94.5%. Health gate before generation: PASS (`pilot/health_gate.json`);
`model_health.py` on the downloaded record: PASS (`pilot/model_health.txt`; encoder 0.89 and decoder 0.96 relative L2,
every conditioning embedding moved). Generation: beam 32, 10 parents, top-3 blind formulas, both modes and both
regimes, 9.24 s/query (p90 10.9 s) on the A100. The 1,588 s generation budget covered **156 of 1,242 queries** in the
seeded random order, so the scored set is an unbiased random subset (147 dev_2_3, 22 Enveda, 3 TIMS Bench).

| Slice (n) | Regime | Hit@25 | Hit@50 | 1-hop Reach | Net-new@25 | Union@25 |
|---|---|---|---|---|---|---|
| dev_2_3 (147) | 3B, spectrum | 14.3% | 15.6% | 22.4% | +7.5 (11) | 29.9% |
| dev_2_3 (147) | 3B, spectrum-blind | 15.6% | 16.3% | 22.4% | +8.2 (12) | 30.6% |
| dev_2_3 (147) | 3A, spectrum | 19.0% | 21.1% | 39.5% | +4.8 (7) | 44.2% |
| Enveda (22) | 3B, spectrum | 59.1% | 63.6% | 45.5% | +27.3 (6) | 72.7% |
| Enveda (22) | 3A, spectrum | 68.2% | 72.7% | 86.4% | +13.6 (3) | 100% |
| TIMS Bench (3) | 3B, spectrum | 0% | 0% | 66.7% | 0 | 66.7% |

The Enveda result (6 of 22 Class 3B answers that 1-hop Reach does not contain) is the one positive sign. It is small
and identical with and without the spectrum, so it comes from parent retrieval plus formula-constrained editing, not
from the spectrum. A cheaper, non-neural formula-constrained edit search from the same retrieved parents may reach
the same molecules; that is the question to test before any further GPU spend on this editor.

**Inference cost.** 9.24 s/query on the A100 covers 2 modes x 2 regimes (4 x 3 formulas x 10 parents x beam 32). A
deployed run needs 1 mode and 1 regime, about 2.3 s/query on the A100. On a Kaggle T4 (no bfloat16, fp16 instead)
this is an estimate of 3-5x slower, 7-12 s/query, so about 23-40 min for 400 molecules on 2 x T4. Not measured on T4.

**Compute.** Balance 1,065.70 -> 1,051.29 CU during the A100 run (14.41 CU; an upper bound, because other workers'
sessions ran on the same account). The ledger's conservative count is 17.51 CU (5,253 s x 12 CU/h). The two launches
without a GPU spent 0 CU of our own (balance drops 0.41 and 0.69 came from other sessions). Cap 22.0 CU held. `colab
stop -s w16-big1-ed` ran at 00:03:33; `colab sessions` afterwards: "No active sessions found on server."

Files outside git (worktree `build/w16_big1_neural_editor/colab/`; not installed, nothing merges):

| File | Bytes | SHA-256 |
|---|---|---|
| last.pt | 407,338,849 | 3530ab642e9c62cf60f5e88f03139e7d192ae6ecdc4a36afd72f26cc2d9d0296 |
| candidates.parquet | 1,422,158 | 51379649d233de46292568a5cce5a31bdb54256568f23b022ec8f1e291cc9944 |

Records here: `pilot_score.json` (from `score_generation.py ... --timing`), `pilot/` (health gate, checkpoint record,
`model_health.py` output, timing, generation and run logs, training-log summary, CU ledger).

## Inputs the pilot uploads (SHA-256, checked before allocation)

| File | SHA-256 |
|---|---|
| pair_pack/pairs.parquet | f8dbc72b9be87e9f8a297004a57ff79fe1d22a6584f11de8036ef36f201a564d |
| pair_pack/molecules.parquet | 9e23c73a2ffe0fb51916e52886a3e961b018e6f3c127eca9962e25ae3c8f6bed |
| pair_pack/spectra.npz | 2b0ba9c71ddd4cbb67876c5ba96b68bbdc0c4aa9084763e70fb523c5c3991fd2 |
| pair_pack/tokens.npz | 866b8965c522f15e4c7906690daa705df7cf52d44ee5be157ab65abedaea093c |
| pair_pack/vocab.json | c4cac1230ea57afd50fc00a1e022c4c1230e0a30276a5191231ba1969ce95a6c |
| eval_pack/rows.parquet | cfd776deb42adcf8834a4df2367db29b733d8dec971816cd8d2d063fe4f80090 |
| eval_pack/queries.parquet | 39d4725aef2faf635068ea77061a407fbd89c8e849a48363147f008315375f5b |
| eval_pack/spectra.npz | 4f2076267994bc8f05bb6716c496d91aeb4997c99240afdc8e03b2c6b2f9d89f |

The answers (`eval_truth.parquet`) and the evaluation fingerprints (`eval_fp2048.npy`) are never uploaded; the
launcher refuses those names.

## Proposed for the integrator

Nothing to merge. Record the DROP (graveyard id `w16-big1a-neural-editor-08dec`). The spectral parent table
(`parent_top25_spectral.parquet`) and the leak-free pair pack remain reusable (Big1 unfilt-2hop, Big3, Big2B).
