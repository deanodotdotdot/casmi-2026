# W16 Big 1C: Class 3 rank-1..3 admission and placement model (Phase 0, Phase 1 and Phase 2)

**Status: positive offline reading, not wired into the live pipeline.** `pipeline/isomer_rank/stage.py` and
`pipeline/config.py` are unchanged (+0 lines).
- **Phase 2 (unbiased one-hop order, two-hop and de novo sources, GPU features)**, on the board simulator
  (`dev_2_3`, `m6_sub1_calibrated`):
  - The best admissible mode is `rank23_strict`, which never touches slot 1 (`H_top1 = 0`). It gains `+0.015325`
    [0.0109, 0.0196] with one-hop rows and `+0.017941` [0.0133, 0.0229] with one-hop + two-hop rows.
  - `rank13_cal` breaks its `H_top1 <= 0.002` cap out of sample.
  - De novo v1 rows do not help.
- **Forecast:** `+0.004` to `+0.010` on the hidden board, under the `0.03` noise threshold (see "Phase 2 results").
- **Phase 1:** `rank13_cal` read `+0.0246` with the biased one-hop order (sections below).

## Hypothesis

The live pipeline places a generated (not-in-database) candidate only through fixed rules. A small set model that
sees the five strongest in-database rivals **and** the generated pool together can learn when a generated row belongs
at ranks 1 to 3. It can learn this without moving an in-database answer off rank 1 (`H_top1 == 0`).

## What is here

| Part | Path | What it does |
|---|---|---|
| Episode schema | `pipeline/c3_placer/schema.py` | Candidate and query features, forbidden label/identity inputs, plug-in reader `PluginCandidate` (`log_p_editor`, `editor_beam_rank`, `editor_n_parents`, `deriv_prerank_score`; source aliases such as `w16_deriv_preranker -> deriv`) |
| Board replay | `pipeline/c3_placer/replay.py` | Per-molecule copy of `boardsim_ac.evaluate_board` (batch-delta-net off); parity test is exact |
| Episodes | `pipeline/c3_placer/episodes.py`, `build_episodes.py` | One episode per (molecule, condition): top-5 in-database rivals + one-hop Reach pool + Big 1B two-hop pool; source-symmetry guard; leakage audit |
| Model | `pipeline/c3_placer/model.py` | Set transformer, 4 layers, d=160, **1.37M parameters** (1,372,843), null slot + listwise expected-MRR head + admission head; monotone skip on positive evidence with softplus weights (>= 0) |
| Training / OOF | `pipeline/c3_placer/train.py`, `run_oof.py` | Cluster-disjoint 5-fold (hash of the T=0.72 congener cluster); policy chosen on inner OOF only |
| Placement | `pipeline/c3_placer/placement.py` | Three modes: `rank4plus` (control), `rank23_strict` (slot 1 never touched), `rank13_cal` (slot 1 needs two calibrated bars); library-promoted rows are never displaced |
| GPU scorer | `pipeline/c3_placer/gpu_score.py`, `anacross_pack.py`, `prepare_gpu_pack.py`, `launch_colab.py` | W13-C1 v2 (T07 flags), full spectral stack, 2-seed F7-AnaCross with strict cross-set exclusion; resumable chunks; SHA-256 checks; parity against cached scores |

## Data (dev_2_3 cohort, folds 0 to 4 only)

1,175 molecules (GNPS timsTOF stress 1,057; Enveda natural products 105; TIMS Bench plant standards 13) x 5
conditions = 5,875 episodes, 111,553 candidate rows. Every dev read is filtered to development `molecule_id`s through the
read guard (`build_full_read_guard.json`); no CASMI, `sealed_1_3` or external-check file is opened. Protected molecules:
none present. 90 rows carry protected keys, all as non-answer library decoys (as live).

| Condition | Stratum | Answer in the set | Base MRR |
|---|---|---|---|
| A_twins | C1 | 945 / 1,175 (known rows) | 0.7549 |
| A_noref | C2A | 932 / 1,175 | 0.7123 |
| A_unannot | C2B | 823 / 1,175 | 0.5048 |
| B_tier3a | C3A | 481 / 1,175 (461 one-hop, 20 two-hop) | 0.0713 |
| B_tier3b | C3B | 335 / 1,175 (269 one-hop, 66 two-hop) | 0.0473 |

## Leakage controls (all tested)

- **Mask-bit leak found and fixed during the build.** The first smoke build gave generated rows a W13-C1 score from
  the known-candidate T07 cache. That cache holds the deleted answer's score, so the presence of the score marked the
  answer. Generated rows now take W13-C1 only from the fresh scorer, and `leakage_audit` fails any source whose score
  is present on >= 90% of answer rows and <= 10% of other rows.
- **Source symmetry.** A generated source must appear in both the in-database and the Class 3 conditions, or the model
  could learn "this source means Class 3". Two-hop has no Cond A decoy pool yet, so the guard drops it from training.
- Tier 3B: the known set excludes every T >= 0.72 congener of the answer (boardsim rule); AnaCross relatives exclude the
  whole shortlist, every set member, every answer key and, for B_tier3b, every T >= 0.72 reference congener.

## Scorer parity (CPU run of the remote entry point, 0 CU)

| Channel | Rows | max abs difference to cache |
|---|---|---|
| W13-C1 h2 vs T07 known cache | 20 | 4.8e-7 |
| GLACIER v2 vs one-hop Stage-2 cache | 20 | 6.4e-4 |
| FLARE v1 | 20 | 1.8e-6 |
| FLARE v2 | 20 | 2.4e-6 |

AnaCross smoke (75 episodes, CPU): coverage 100% on answer and other rows alike; the answer's mean rank by potential
is 4.7 in sets of about 19.5 rows (first pack, before the audit fixes).

The full pack after the audit fixes (two-hop removed by the guard before packing): 20,335 generated rows for W13-C1
(+200 known parity rows), no spectral stage (every kept generated row has Stage-2 cache scores), 101,396 AnaCross jobs
in 7,010 contexts; 13 uploads, 296 MB; `launch_colab.py --dry-run` PASS (`colab_dryrun_full.json`). Checks on the
rebuilt pack: 100% of generated answer rows and 100% of other generated rows are in the manifest; no two-hop row is a
context node (61 node labels equal a two-hop string, all stereo-free forms of kept rows). Mean context size: 14.08
(Cond A), 13.76 (B_tier3a), 12.31 (B_tier3b, smaller after the T >= 0.72 removal).

## GPU budget (honest)

W13-C1 for 20.5k rows and 101k AnaCross jobs: on 4 CPU threads an estimated 2 to 3 hours at 0 CU; on an H100 an
estimated 20 to 30 minutes including setup and a 296 MB upload, about 6 to 10 CU (40 CU job cap, 80 CU cumulative
cap). Model training stays on CPU.

## Colab GPU scoring run (8 December 2026)

- Session `w16-c3-placer-score`. H100 answered "Service Unavailable", so the launcher fell back to an A100. The
  session lasted 2,249 s; scoring took 188 s, and most of the rest was setup and two 240 s exec retries. The VM was
  stopped by the launcher, and `colab sessions` no longer lists it.
- CU: the ledger (`colab_cu_ledger.jsonl`) shows the account balance going from 1,044.89 to 1,033.44 (11.45 CU). Other
  workers' sessions ran at the same time, so this is an upper bound. This session alone is about 7.5 CU (37.5 min at
  about 12 CU/h for an A100).
- Remote parity failed on 1 of 200 rows (`gnps_timstof_stress` `ev-76aafe345531f87d` / `LRKDYEMHDRMUKA`, difference
  `0.0553`), so the launcher refused to finish, as designed. That key is outside the W13-C1 shortlist. A CPU
  re-score of the same SMILES gives `0.8947095`, equal to the GPU's `0.8947095` (difference `6e-8`). The T07 cache
  holds `0.8394`, so the cache scored that row in some other context. `finalize_gpu.py` now checks parity in two
  parts: against the cache on the 197 shortlisted rows (max `2.6e-6`, PASS), and by a CPU re-score of every row that
  misses the tolerance (1 row, `6e-8`, PASS). Known rows outside the shortlist are 129 of 29,375 (0.4%); they keep
  their cache values, as live does.
- `cands_full_scored.parquet`: 96,670 rows. W13-C1 coverage is 100%. AnaCross coverage is 95% to 99%, the same for
  answer and other rows within each condition (generated answers `0.993`, other generated rows `0.983`). Leakage
  audit: 0 violations. Record: `finalize_full_receipt.json`, `colab_run_full.json`.

## Nested OOF readings

Nested 5-fold cluster-disjoint OOF, 1,175 `dev_2_3` molecules x 5 conditions, policy chosen per outer fold on inner
OOF predictions only. Differences are against the replayed base (`0.461568` weighted). Unrounded values are in
`readings_summary.json` (from `summarize_readings.py`); the reports are `oof_report_cpu_phase0.json` (generated rows
without W13-C1 and AnaCross) and `oof_report_gpu_phase1.json` (with them).

| features | mode | m6_sub1 | 95% interval | m6_joint | C1 | C2A | C2B | C3A | C3B | H_top1 |
|---|---|---|---|---|---|---|---|---|---|---|
| CPU | rank4plus | +0.001789 | [+0.0012, +0.0025] | +0.001794 | +0.000000 | +0.000000 | -0.000310 | +0.006574 | +0.002626 | 0 |
| CPU | rank23_strict | +0.012280 | [+0.0093, +0.0155] | +0.012323 | -0.000255 | -0.000681 | -0.002906 | +0.043007 | +0.023406 | 0 |
| CPU | rank13_cal | +0.018553 | [+0.0135, +0.0244] | +0.018615 | -0.000071 | -0.001206 | -0.004063 | +0.062376 | +0.038547 | 0.001986 |
| GPU | rank4plus | +0.002192 | [+0.0015, +0.0030] | +0.002196 | -0.000043 | -0.000083 | -0.000279 | +0.008074 | +0.003297 | 0 |
| GPU | rank23_strict | +0.012973 | [+0.0092, +0.0170] | +0.013017 | -0.000752 | -0.001056 | -0.003385 | +0.046558 | +0.024800 | 0 |
| GPU | **rank13_cal** | **+0.024589** | [+0.0178, +0.0321] | +0.024626 | -0.000496 | -0.001226 | -0.002903 | +0.081993 | +0.050313 | 0.000851 |

C1 = `A_twins`, C2A = `A_noref`, C2B = `A_unannot`, C3A = `B_tier3a`, C3B = `B_tier3b`. The spectrum-blind arm reads
exactly `0` in every mode and both runs: with every spectral score masked, the chosen policies place nothing. The
gain therefore comes from spectral evidence, not from provenance or generator structure.

Anchors (GPU features; Joint = (Cond A + Cond B) / 2; 105 Enveda and 13 TIMS Bench `dev_2_3` molecules):

| mode | dataset | Cond A | Cond B | cluster-out | Joint |
|---|---|---|---|---|---|
| rank23_strict | enveda_0_4 | +0.000000 | +0.109319 [+0.0861, +0.1332] | +0.043560 | +0.054660 [+0.0431, +0.0666] |
| rank23_strict | timsbench | +0.000000 | +0.078205 [+0.0000, +0.1628] | +0.044872 | +0.039103 [+0.0000, +0.0814] |
| rank13_cal | enveda_0_4 | -0.004762 [-0.0147, +0.0000] | +0.232335 [+0.1831, +0.2832] | +0.148322 | +0.113787 [+0.0883, +0.1396] |
| rank13_cal | timsbench | +0.000000 | +0.078205 [+0.0000, +0.1628] | +0.019231 | +0.039103 [+0.0000, +0.0814] |

`rank13_cal` costs Enveda Cond A `-0.004762` (interval reaches 0): a few in-database answers lose a place to a
generated row. `rank23_strict` costs no anchor anything.

Paired effect of the GPU features (GPU reading minus CPU reading, per molecule, `paired_gpu_vs_cpu.py`):
`rank13_cal` `+0.006036` [`+0.0033`, `+0.0094`]; Enveda Cond B `+0.044735` [`+0.0036`, `+0.0892`]. For
`rank4plus` (`+0.000403`) and `rank23_strict` (`+0.000693`) the intervals include 0, and TIMS Bench cluster-out falls
by `-0.056410` for `rank23_strict` (13 molecules, interval reaches 0).

Model health: `model_health.py` passes (exit 0) on both final models (`c3_placer_cpu_phase0.record.json`,
`c3_placer_gpu_phase1.record.json`). GPU final model: smallest module movement `null_head` 0.105, monotone weights
0.445 to 0.474 (all >= 0), conditioning norms adduct 1.285, collision energy 0.837, source 0.740. Validation loss is
best at epoch 4 (1.3126, against 1.5681 without the GPU features) and rises after it: the model overfits quickly on
5,155 episodes, and early stopping restores epoch 4.

## Hidden-board forecast (honest)

The simulator reading of `+0.0246` is an upper bound for four reasons. (1) Reach rows enter an episode in the order
of the live specialist, which is in-sample on folds 0 to 4, so the answer is in the generated set more often than it
will be on the hidden set. (2) The simulator base omits AnaCross, the #59v2 / #22 fallbacks and the batch-delta-net
stage; part of this gain may already be taken by them on the live 0.494 stack. (3) Two-hop rows are dropped, which
lowers the reading. (4) Past evaluation gains have reached the board at 0.26 to 0.57 of their size
([the forecast's record](../evaluation/board_moves/forecast.md)); 0.26 to 0.57 of `+0.0246` is `+0.006` to `+0.014`. My forecast is `+0.005` to `+0.015`
on the hidden board for `rank13_cal`, and `0` to `+0.01` for `rank23_strict`. Both are below the `0.03` board noise
threshold, so one submission could not confirm or refute them. The Enveda Joint gain (`+0.114`) is large because
Cond B starts low; with 105 molecules it is still a strong sign the direction is right.

## Pre-GPU audit #157 (BLOCKED) and the fixes

| # | Finding | Fix | Test |
|---|---|---|---|
| 1 | Launcher shipped no `c3_placer` / `subformula_ranker` / `orth_anacross` code, no setup (rdkit, upload folders); 2.67 GB of spectral checkpoints for rows the guard drops | `extra_include_dirs`, `remote_setup_script` (folders, rdkit / numba / pyarrow, numba JIT, CUDA), `python -u`, sync loop stopped by a stop file on `EXIT` (a killed loop orphaned its `sleep` and held the job open: found by the new test), SIGTERM -> KeyboardInterrupt, `complete` checked before parity, `--record-out`; spectral stage dropped when every kept generated row has Stage-2 scores | `test_colab_launcher_dry_run_passes` (tarball contents), `test_remote_shell_body_runs_and_stops_its_sync_loop`, `test_setup_script_creates_every_upload_folder` |
| 2 | Manifest de-duplicated before filtering generated rows: a Class 3 answer regenerated under its Cond A known key went unscored (reverse mask-bit oracle); audit was one-sided | filter, then de-duplicate; `attach_scores` writes fresh scores to generated rows only; audit two-sided (`abs(pt - po) >= 0.15`) on generated sources | `test_manifest_scores_class3_answer_that_is_a_cond_a_known_row`, `test_leakage_audit_flags_reverse_mask_bit_leak` |
| 3a | `n_novel` counted two-hop rows the guard later dropped (Class 3 only) | `collate` counts the rows present; `refresh_query_counts` after the guard | `test_n_novel_counts_only_rows_present` |
| 3b | AnaCross pack built before the guard (two-hop nodes in Class 3 contexts); answer structures from `base_candidates` only (empty for 92 molecules; no tautomers) | guard before manifest and pack; answers = `base_candidates[is_answer]` U `timstof_np_expanded.primary_smiles` U episode answer rows, each with its RDKit canonical tautomer; the pack fails if a B_tier3b molecule has no parsable answer | full pack rebuilt |
| 3c | `specialist_prob` fitted in-sample on folds 0 to 4 | removed from the inputs (`EXCLUDED_STORED`) | `test_in_sample_specialist_is_not_an_input` |
| 4 | Embeddings N(0, 1) drowned the numeric paths; dead `<unk>` / instrument rows; `mono_raw` barely moved; flat LR; blind arm leaked spectral query features | std 0.02 init; instrument token removed; token dropout 0.1 (adduct, CE -> `<unk>`, generated source -> `other`); `mono_raw` init -0.5; no weight decay on embeddings; warmup + cosine; spectral query features, `n_routes`, `min_parent_rank`, known spectral rank in `SPECTRAL_BLIND` | gradient test asserts the `<unk>` / `other` rows; smoke checkpoint and 30-epoch real run pass `model_health.py` |
| 5 | `rank4plus` could shift promoted rows at slots 4+; `gamma < 1` could invert two generated rows | every insertion strictly below the lowest promoted row; each later generated row strictly below the previous one | `test_rank4plus_keeps_deep_promoted_rows`, `test_low_gamma_never_inverts_generated_order` |
| - | admission head unused; anchors checked as one pool | `admit_gate` swept (0, 0.3, 0.5, 0.7); policies rejected if Enveda OR TIMS Bench regresses | `test_policy_grid_sweeps_admission_gate_and_guards_each_anchor` |

Round 2 (#168, BLOCKED on one bug): 12 of the 200 known parity rows shared (dataset, molecule_id, key) with a
generated row, in some cases a different tautomer; the score files dropped `smiles` / `parity_kind`, so parity joined
the known reference to the generated tautomer (|0.886268 - 0.888122| > 0.001: a sure `parity FAILED` after the GPU
run) and `attach_scores` could write a parity score to a generated row. Fixed: score files keep `smiles` and
`parity_kind`; parity joins on SMILES within the parity rows; `attach_scores` uses non-parity rows only; parity rows
are unique keys. The reviewer's case (`ev-f5fadcd4b847720b`, ZNNLBTZKUZBEKO), scored on CPU: parity PASS (max 5.4e-7);
the generated row receives 0.886265. Also: a generated row already in place at or below the writable slots now blocks
lower-probability rows from going above it. Tests: `test_parity_and_attach_keep_overlapping_tautomer_rows_apart`,
`test_build_manifest_parity_rows_are_unique`, `test_generated_row_already_in_place_is_not_jumped`.

The two-sided mask audit covers generated rows only. Known rows carry the live pipeline's own evidence: `lib_sim` is
present on 34% of known answer rows vs 9% of other known rows because the visible library holds the answer's spectrum
in the twin condition, which is equally true on the hidden board.

## Model health after the fixes

- Smoke checkpoint (`build/.../c3_placer_smoke.record.json`): `model_health.py` PASS.
- 30-epoch fit on all 5,875 real episodes, default settings (`health_check.py`,
  `c3_placer_health_full_e30.record.json`): PASS. Smallest relative movement 0.093 (`null_head`); `mono_raw` 0.102;
  `adduct_emb` 1.15, `ce_emb` 1.07, `source_emb` 0.38; monotone weights 0.44 to 0.47 (all > 0).
- Overfitting is fast: the cluster-disjoint validation loss is best at epoch 4 (1.568) and reaches 4.76 at epoch 30
  while the training loss falls to 0.28. Early stopping keeps the best-validation weights; regularization is a Phase 1
  question once the GPU features exist.

## Phase 2 preparation: unbiased one-hop order and two new generators (0 CU, stopped before GPU)

**What changed.**
- One-hop rows are now ordered by the raw spectral sum `sp_neural` (`build_episodes.py --reach-order sp_neural`).
  Rows already in the live base list still come first, because the live ranking holds them. The in-sample
  specialist probability is no longer read or stored.
- Two generators are new sources in all five conditions, up to 12 rows each per episode:
  - `twohop` comes from the audited Big 1B-SYM pools (Top-25 rows; SHA-256 `ff5466d2…`).
  - `denovo` comes from the Big 1D v1 pilot (normal mode; SHA-256 `e15d0766…`). The regime is tier3a for
    the in-database conditions and Class 3A, and tier3b for Class 3B. Only rows on the condition's own blind
    Top-3 formulas are kept (`episodes.blind_top3`, the Big 1B-SYM rule). Only dev_2_3 query ids are read.
- Phase 1 read its (later dropped) two-hop rows from the mixed Big 1B archive. That reader parsed every record,
  sealed-cluster anchors included, before filtering to the cohort. Those rows fed no training row, because the
  source-symmetry guard dropped them, but the read happened, and zero sealed-cluster reads is not claimed for
  the Phase 1 build. The reader is removed, and Phase 2 reads no mixed archive.

**Unbiased one-hop reading** (CPU features, nested OOF, full arm; `oof_report_cpu_p2_reach.json`,
`paired_reach_order.json`):

| Mode | Specialist order (Phase 1) | `sp_neural` order | Paired difference [95%] |
|---|---|---|---|
| rank4plus | +0.001789 | +0.001768 | -0.000020 [-0.0003, +0.0003] |
| rank23_strict | +0.012280 | +0.011765 | -0.000514 [-0.0015, +0.0006] |
| rank13_cal | +0.018553 | +0.023694 | +0.005141 [+0.0030, +0.0080] |

The in-sample order did not inflate the Phase 1 reading. The answer is in the one-hop set slightly less often
(Class 3A 447 against 461, Class 3B 268 against 269), but the placer does as well or better. `rank13_cal` on the
unbiased episodes costs Enveda Cond A `-0.011111` [`-0.0260`, 0], and its in-database rank-1 loss rate is
`0.001986` (cap 0.002). `rank23_strict` keeps H_top1 at 0. `model_health` passes.

**Episode counts** (`phase2_episode_report.json`; 5,875 episodes in each set; "answer in set" counts Class 3
episodes whose answer is among the generated rows):

| Set | Candidate rows | Generated rows per episode | Answer in set, Class 3A | Answer in set, Class 3B |
|---|---:|---:|---:|---:|
| one-hop only | 96,670 | 11.8 | 447 | 268 |
| + two-hop | 135,091 | 18.4 | 504 (+57) | 336 (+68) |
| + two-hop + de novo | 201,888 | 29.7 | 521 (+17) | 381 (+45) |

All three sources pass the source-symmetry guard. The leakage audit finds 0 violations. No generated key is
a protected key. No in-database condition has an answer among its generated rows.

**Symmetry (Cond A against Class 3, per-episode means, AUC):**
- **de novo:** 0.484 to 0.505 for `log_p_editor`, `editor_beam_rank`, `formula_llr` and the pool size, with or
  without answer rows.
- **two-hop:** 0.475 to 0.522.
- **one-hop, scores and parent similarity:** 0.43 to 0.52.
- **one-hop, pool size:** 0.354 for Class 3B. When an answer's congeners are absent from the database, one-hop
  has fewer parents, which is a property of the condition on the hidden board as well. The "without answers" value
  (0.285) is lower only because removing an answer row shrinks Class 3 pools alone.

**GPU pack (`gpu_pack_p2_full`, `gpu_pack_p2_full_plan.json`):**
- 42,956 manifest rows.
- Spectral stack: 22,105 new two-hop and de novo rows (22,748 after the #215 fix below).
- W13-C1: 24,420 generated rows. Another 18,136 are reused from the parity-checked Phase 1 run, matched
  exactly on (dataset, molecule, key, SMILES).
- AnaCross: 198,053 jobs over the whole Phase 2 candidate set (bundle digest `d1e1301c…`).
- Parity: 200 known rows against the T07 cache, and 200 one-hop rows against the Stage-2 cache.
- Uploads: 3.0 GB in 22 files, mostly the four ranker and two FLARE checkpoints.
- The local CPU smoke passed parity: W13-C1 `7.7e-7`; FLARE v1 and v2 below `4e-6`; GLACIER v2 `1.79e-3` on all 200
  rows, against a tolerance of `2e-3`, with 3 rows above `1e-3`. GLACIER's margin is thin.
- New rows' `ranker_z` and `sp_neural` are put on the live scale by `gpu_score.map_spectral_to_live_scale`. It
  uses the functions and per-molecule statistics (`BoardSimContext.known_by_ds`) that scaled the one-hop rows.
- **Pre-GPU audit #215 (BLOCKED) and the fixes**, all with regression tests:
  1. A key can be a one-hop row in one condition and a two-hop or de novo row in another. The manifest
     de-duplicated before deciding `need_spectral`, so 379 two-hop and de novo rows would have kept no spectral
     score. These included 44 of 68 Class 3B two-hop answers and 24 of 45 de novo answers, and the gap would have
     crashed the leakage audit after the GPU run. `need_spectral` is now decided over all rows of a key. The new
     `gpu_score.manifest_coverage` refuses any pack that leaves a generated row without a score source.
  2. The 200 `reach_spectral` parity rows are real generated rows. Three filters (`parity_kind == ""`) dropped
     their W13-C1 scores, which would have left 643 rows, 9 of them answers, without it. Those filters now
     exclude only `known_w13c1`.
  3. GLACIER's parity gate is now distributional: median <= 1e-4, 95th percentile <= 2e-3, max <= 1e-2. Its
     fragment proposals come from a discrete breakpoint inference, and float32 rounding flips one proposal on some
     one-spectrum molecules. FLARE and W13-C1 keep their max-abs gates. Known W13-C1 parity rows now come only
     from the shortlist.
- After the fixes (`verify_p2_pack.json`):
  - The manifest sends 22,748 rows to the spectral stage, and 18,336 W13-C1 rows are reused.
  - A simulated finalize leaves 0 of 172,513 generated rows without W13-C1 or any spectral channel.
  - Leakage audit: 0 violations. The AnaCross bundle is unchanged (`d1e1301c…`).
  - CPU parity on the new 200 `reach_spectral` rows: GLACIER median `8.1e-8`, p95 `8.7e-4`, max `4.7e-3`, which
    passes the distributional gate and would have failed the old max-abs gate. FLARE max `4.5e-6`.
- Launcher dry run: PASS (`colab_dryrun_p2_full.json`; session `w16-c3-placer-p2`; H100, A100, L4;
  `--timeout-seconds 5400`, worst case 27 CU on H100; `--max-cu-budget 30`).
- **CU estimate:** 10 to 18 CU. On an A100: 15 to 25 min for upload and setup, up to 17 min of spectral scoring
  (22,105 rows at the historical 0.045 s per row on 2x T4), about 3 min for W13-C1 and about 2 min for AnaCross.

## Phase 2 results: GPU scoring and the three-generator ladder (8 December 2026)

**Summary.**
- Two-hop rows help a little in the strict mode. De novo rows do not help.
- `rank13_cal` is not admissible: out of sample it breaks its own harm cap (`H_top1 <= 0.002`) on the one-hop and
  +two-hop readings.
- The best admissible configuration is `rank23_strict`, which never touches slot 1. It reads `+0.017941` with
  one-hop + two-hop rows and `+0.015325` with one-hop rows alone, both with `H_top1 = 0`.
- The live-wiring candidate is `rank23_strict` on one-hop rows (see "Phase 2 forecast").

**GPU run.**
- Session `w16-c3-placer-p2` ran on an A100. The H100 and A100 had returned 503 on the first attempt, and the L4
  was refused while the account held three other sessions. The second automatic retry got the A100.
- Cost: 1,659 s, about 5 CU for this session. The ledger balance difference is 8.43 CU, which includes the other
  sessions. The VM was stopped and checked (`colab_p2_cu_ledger.jsonl`).
- Remote work: 24,620 W13-C1 rows, 22,748 spectral rows, and 198,053 AnaCross jobs x 2 seeds.
- Parity: W13-C1 max `3.7e-6`. GLACIER median `5.7e-8`, p95 `9.3e-4`, max `4.5e-3`, which passes the
  distributional gate. FLARE max `2.9e-6`.
- Finalize (`finalize_p2_full_receipt.json`): 201,888 rows, 18,336 W13-C1 rows reused from Phase 1, leakage
  audit 0 violations. Every score has the same coverage on answer rows and other rows.

**Ladder tables.** `make_ladder.py` cuts `p2_reach` and `p2_twohop` out of the scored `p2_full` table and checks
them row for row against the built tables (`ladder_receipt.json`). All scores are per (dataset, molecule, key), so
they are the same in the three readings. The one exception is AnaCross: its potentials come from the full set's
contexts, which also hold the de novo rows. The one-hop and two-hop readings therefore carry a small, label-free
de novo influence through AnaCross.

**Readings.** Nested 5-fold cluster-disjoint OOF, `dev_2_3`, 1,175 molecules, GPU features, 30 epochs. Each line
gives the difference against the replayed live base, unrounded; the intervals are 95% cluster bootstrap
(`phase2_ladder.json`, from `ladder_readings.py`). The Phase-1 line used the in-sample specialist order of one-hop
rows.

| reading | mode | weighted [95% CI] | H_top1 (n) | Enveda A / B / cluster-out / joint | TIMS A / B / cluster-out / joint |
|---|---|---|---|---|---|
| phase1 (biased one-hop order) | rank4plus | +0.002192 [+0.0015, +0.0030] | 0.0000 (0) | -0.000227 / +0.016462 / +0.002290 / +0.008118 | +0.000000 / +0.020513 / +0.006410 / +0.010256 |
| phase1 (biased one-hop order) | rank23_strict | +0.012973 [+0.0092, +0.0170] | 0.0000 (0) | +0.000000 / +0.109319 / +0.043560 / +0.054660 | +0.000000 / +0.078205 / +0.044872 / +0.039103 |
| phase1 (biased one-hop order) | rank13_cal | +0.024589 [+0.0178, +0.0321] | 0.0009 (3) | -0.004762 / +0.232335 / +0.148322 / +0.113787 | +0.000000 / +0.078205 / +0.019231 / +0.039103 |
| p2_reach | rank4plus | +0.002985 [+0.0021, +0.0040] | 0.0000 (0) | -0.000227 / +0.016925 / +0.004076 / +0.008349 | +0.000000 / +0.035043 / +0.020513 / +0.017521 |
| p2_reach | rank23_strict | +0.015325 [+0.0109, +0.0196] | 0.0000 (0) | +0.000000 / +0.105814 / +0.046933 / +0.052907 | +0.000000 / +0.137607 / +0.078205 / +0.068803 |
| p2_reach | rank13_cal | +0.028825 [+0.0202, +0.0377] | 0.0026 (9) **over cap** | -0.004762 / +0.264147 / +0.165981 / +0.129693 | +0.000000 / +0.169658 / +0.116667 / +0.084829 |
| p2_twohop | rank4plus | +0.004773 [+0.0035, +0.0063] | 0.0000 (0) | -0.000544 / +0.027862 / +0.029274 / +0.013659 | +0.000000 / +0.020513 / +0.033333 / +0.010256 |
| p2_twohop | rank23_strict | +0.017941 [+0.0133, +0.0229] | 0.0000 (0) | -0.001905 / +0.128656 / +0.095147 / +0.063375 | +0.000000 / +0.078205 / +0.091026 / +0.039103 |
| p2_twohop | rank13_cal | +0.025761 [+0.0180, +0.0343] | 0.0045 (16) **over cap** | -0.004762 / +0.212415 / +0.178798 / +0.103826 | +0.000000 / +0.064103 / +0.000000 / +0.032051 |
| p2_full | rank4plus | +0.004404 [+0.0032, +0.0059] | 0.0000 (0) | -0.000544 / +0.025438 / +0.034036 / +0.012447 | +0.000000 / +0.020513 / +0.033333 / +0.010256 |
| p2_full | rank23_strict | +0.016967 [+0.0120, +0.0221] | 0.0000 (0) | -0.000317 / +0.129750 / +0.107052 / +0.064716 | +0.000000 / +0.058974 / +0.071795 / +0.029487 |
| p2_full | rank13_cal | +0.010563 [+0.0069, +0.0152] | 0.0020 (7) | -0.004762 / +0.096720 / +0.086508 / +0.045979 | +0.000000 / +0.000000 / +0.000000 / +0.000000 |

- **Spectrum-blind control** (`p2_full`): `+0` in every mode. Without spectral evidence the policy places
  nothing, as in Phase 0 and Phase 1.
- **`model_health.py`:** PASS on the three final checkpoints (`c3_placer_gpu_p2_{reach,twohop,full}.record.json`).
- **TIMS Bench (13 molecules):** no reading regresses any TIMS Bench molecule against the base. The +two-hop
  reading gains less on Cond B (`0.1835` against `0.2429` for one-hop alone), which is about one molecule.

**Paired differences** (b - a, per molecule, 95% cluster bootstrap; `paired_*.json` from `paired_gpu_vs_cpu.py`):

| paired (b - a, per molecule) | mode | m6_sub1 [95% CI] | Enveda Cond B | Enveda cluster-out | TIMS Cond B | TIMS cluster-out |
|---|---|---|---|---|---|---|
| +twohop vs reach | rank4plus | +0.001789 [+0.0009, +0.0028] | +0.010937 [-0.0012, +0.0231] | +0.025198 [+0.0101, +0.0427] | -0.014530 [-0.0397, +0.0000] | +0.012821 [-0.0192, +0.0577] |
| +twohop vs reach | rank23_strict | +0.002616 [+0.0007, +0.0047] | +0.022842 [-0.0036, +0.0485] | +0.048214 [+0.0175, +0.0839] | -0.059402 [-0.1359, +0.0000] | +0.012821 [-0.0769, +0.1154] |
| +twohop vs reach | rank13_cal | -0.003064 [-0.0071, +0.0006] | -0.051733 [-0.1044, -0.0030] | +0.012817 [-0.0512, +0.0764] | -0.105556 [-0.2684, +0.0487] | -0.116667 [-0.2577, +0.0000] |
| +twohop+denovo vs reach | rank4plus | +0.001420 [+0.0005, +0.0025] | +0.008513 [-0.0030, +0.0206] | +0.029960 [+0.0135, +0.0487] | -0.014530 [-0.0397, +0.0000] | +0.012821 [-0.0192, +0.0577] |
| +twohop+denovo vs reach | rank23_strict | +0.001642 [-0.0004, +0.0038] | +0.023936 [-0.0032, +0.0506] | +0.060119 [+0.0273, +0.0966] | -0.078632 [-0.1573, -0.0127] | -0.006410 [-0.0962, +0.0962] |
| +twohop+denovo vs reach | rank13_cal | -0.018262 [-0.0250, -0.0121] | -0.167428 [-0.2249, -0.1134] | -0.079473 [-0.1445, -0.0126] | -0.169658 [-0.3073, -0.0530] | -0.116667 [-0.2577, +0.0000] |
| +denovo vs twohop | rank4plus | -0.000369 [-0.0011, +0.0003] | -0.002424 [-0.0067, +0.0000] | +0.004762 [+0.0000, +0.0121] | +0.000000 [+0.0000, +0.0000] | +0.000000 [+0.0000, +0.0000] |
| +denovo vs twohop | rank23_strict | -0.000974 [-0.0025, +0.0006] | +0.001094 [-0.0134, +0.0157] | +0.011905 [+0.0016, +0.0257] | -0.019231 [-0.0577, +0.0000] | -0.019231 [-0.0577, +0.0000] |
| +denovo vs twohop | rank13_cal | -0.015198 [-0.0210, -0.0101] | -0.115695 [-0.1672, -0.0649] | -0.092290 [-0.1455, -0.0405] | -0.064103 [-0.1923, +0.0000] | +0.000000 [+0.0000, +0.0000] |
| p2_full vs phase1 | rank4plus | +0.002212 [+0.0014, +0.0032] | +0.008975 [-0.0014, +0.0206] | +0.031746 [+0.0157, +0.0503] | +0.000000 [+0.0000, +0.0000] | +0.026923 [-0.0128, +0.0808] |
| p2_full vs phase1 | rank23_strict | +0.003994 [+0.0020, +0.0063] | +0.020430 [-0.0012, +0.0465] | +0.063492 [+0.0304, +0.0995] | -0.019231 [-0.0577, +0.0000] | +0.026923 [-0.0769, +0.1487] |
| p2_full vs phase1 | rank13_cal | -0.014026 [-0.0191, -0.0096] | -0.135616 [-0.1892, -0.0829] | -0.061814 [-0.1233, -0.0019] | -0.078205 [-0.1628, +0.0000] | -0.019231 [-0.0577, +0.0000] |
| p2_twohop vs phase1 | rank4plus | +0.002581 [+0.0017, +0.0036] | +0.011400 [+0.0007, +0.0231] | +0.026984 [+0.0121, +0.0442] | +0.000000 [+0.0000, +0.0000] | +0.026923 [-0.0128, +0.0808] |
| p2_twohop vs phase1 | rank23_strict | +0.004968 [+0.0031, +0.0072] | +0.019336 [-0.0024, +0.0427] | +0.051587 [+0.0208, +0.0857] | +0.000000 [+0.0000, +0.0000] | +0.046154 [-0.0513, +0.1615] |
| p2_twohop vs phase1 | rank13_cal | +0.001172 [-0.0020, +0.0047] | -0.019921 [-0.0705, +0.0327] | +0.030476 [-0.0327, +0.0911] | -0.014103 [-0.1192, +0.0962] | -0.019231 [-0.0577, +0.0000] |
| reach GPU vs CPU features | rank4plus | +0.001216 [+0.0007, +0.0019] | +0.002011 [-0.0027, +0.0082] | +0.000000 [+0.0000, +0.0000] | +0.014530 [+0.0000, +0.0397] | +0.006410 [+0.0000, +0.0192] |
| reach GPU vs CPU features | rank23_strict | +0.003560 [+0.0020, +0.0057] | -0.001243 [-0.0202, +0.0191] | -0.002381 [-0.0074, +0.0000] | +0.052991 [+0.0000, +0.1292] | +0.025641 [+0.0000, +0.0769] |
| reach GPU vs CPU features | rank13_cal | +0.005131 [+0.0022, +0.0087] | +0.018810 [-0.0176, +0.0543] | -0.002381 [-0.0283, +0.0227] | +0.085043 [+0.0000, +0.1902] | +0.064103 [+0.0000, +0.1667] |

**What the ladder says.**
1. **GPU features help.** One-hop rows with GPU features beat the same rows with CPU features in every mode
   (`rank23_strict` `+0.00356` [0.0020, 0.0057]).
2. **Two-hop rows help `rank23_strict`.** The gain is `+0.002616` [0.0007, 0.0047], mostly in Class 3B
   (`+0.0117`). They do not help `rank13_cal` (`-0.003064` [-0.0071, +0.0006]).
3. **De novo v1 rows add nothing to `rank23_strict`** (`-0.000974` [-0.0025, +0.0006]). They clearly hurt
   `rank13_cal` (`-0.015198` [-0.0210, -0.0101]; Class 3A `-0.0526`). This happens although the answer is in the de
   novo pool for 17 Class 3A and 45 Class 3B episodes. A likely reason, not tested: in a joint pool the de novo
   rows crowd the slot-1 admission gate. The only gain is a small one on Enveda cluster-out (`+0.0119` [0.0016, 0.0257], `rank23_strict`).
4. **`rank13_cal` breaks its harm cap out of sample.** The cap holds on the inner folds that choose the policy, but
   on held-out molecules `H_top1` is `0.0026` (9 molecules) for one-hop and `0.0045` (16) for +two-hop, against
   `0.002`. With de novo rows it is at the cap (`0.0020`), but its gain falls to `+0.0106`. So its `+0.0288`
   one-hop reading is not a valid candidate. The Phase-1 reading (`0.00085`) was inside the cap.

### Phase 2 forecast

I read [the forecast's record](../evaluation/board_moves/forecast.md) first. It says simulator gains have reached
the board at 0.26 to 0.57 of their size. The unbiased one-hop order removes Phase 1's first reason for an upper
bound. The simulator base still omits AnaCross, the #59v2 / #22 fallbacks and the batch-delta-net stage, so part of
the gain may already be taken live.

- **`rank23_strict`, one-hop rows** (the wiring candidate):
  - simulator `+0.0153`;
  - Enveda Joint `+0.0529`, Cond A `0` (no slot-1 change);
  - TIMS Bench Joint `+0.0688`;
  - forecast `+0.004` to `+0.009` on the hidden board.
- **`rank23_strict`, + two-hop rows:**
  - simulator `+0.0179`;
  - Enveda Joint `+0.0634`, Cond A `-0.0019` (two Enveda molecules lose a rank-2 or rank-3 answer);
  - TIMS Bench Joint `+0.0391`;
  - forecast `+0.005` to `+0.010`.

  This one needs the Big 1B-SYM two-hop generator wired live. Against one-hop alone it lowers TIMS Bench Joint
  (about one molecule). By the rule "never ship a neural-model change that lowers either set", wire one-hop first.
  Add two-hop only if a TIMS Bench reading on the live stack does not fall.

Both forecasts are under the `0.03` board noise threshold. One submission cannot confirm or refute them. De novo v1
should not be wired into the placer.

## Policy-grid fix and v2 readings (#262, 8 December 2026, 0 CU)

**The bug.** The v1 grid of `rank13_cal` (`train.policy_grid`) had no policy that keeps slot 1 closed. When every
slot-1 policy broke the inner `H_top1` cap, selection fell back to `noop`, which places nothing, not even in slots 2
and 3. In `p2_full` this happened on folds 0, 1 and 3. So the v1 `rank13_cal` readings above understate the mode,
and the v1 conclusion "de novo rows hurt `rank13_cal`" was partly this artifact.

**The fix** (`pipeline/c3_placer/train.py`; the v1 grid stays available as `--policy-grid v1`, so the earlier
reports can be reproduced):
- **Grid v2 for `rank13_cal`.** theta (0.20, 0.35, 0.50), gamma (0.75, 1.0, 1.5, 2.5), theta1 (0.70 to 0.95),
  gamma1 (1.5, 3, 6, 12), kmax (1, 2), admission gate (0, 0.3, 0.5). For every `rank23_strict` policy, the grid
  also holds a twin with `theta1 = 2.0`: slot 1 closed, and it places exactly as `rank23_strict` (tested). So
  `rank13_cal` can never choose worse than `rank23_strict` on the episodes it is chosen on.
- **`rank13_safe`.** It places like `rank13_cal` but is chosen under an inner cap of `0.001` and with no mean loss
  on Cond A of Enveda natural products and of TIMS Bench plant standards, each checked separately.
- **Fast selection.** An episode whose best generated probability is below `theta`, or whose admission probability
  is below the gate, is left unchanged, so only the other episodes are re-placed. It picks the identical policy and
  gain as the old loop (tested, and checked on real predictions), and is about 6 times faster.
- **Parallel folds.** The outer folds run as 5 processes with 1 thread each.
- **Checkpoints** now carry the per-fold policies and one deployment policy per rule, chosen by the same rule on
  all outer OOF predictions. The deployment policy meets its cap on those predictions by construction. The
  held-out `H_top1` below is the honest estimate for new molecules.

**Disclosures.**
- The v2 grid values were proposed after the outer predictions had been inspected. The selection itself stays
  inner-only, but the v2 readings may be slightly optimistic.
- Retraining with 1 thread per fold instead of 4 changes the float order. `p2_reach` `rank23_strict`, whose grid did
  not change, read `+0.015325` in v1 and `+0.014089` in v2. Treat differences under about `0.002` between separate
  runs as noise.
- `p2_full_top4` keeps the 4 de novo rows with the highest `log_p_editor` per episode (`make_top4.py`,
  `top4_receipt.json`; leakage audit 0). Its AnaCross potentials come from contexts that held all de novo rows.

**Readings** (nested 5-fold cluster-disjoint OOF, GPU features, 30 epochs; difference against the replayed live
base; `phase2_ladder_v2.json`, from `ladder_v2_readings.py`):

| table | rule | m6_sub1 [95% CI] | H_top1 (n) | C3A | C3B | Enveda A / B / CO / Joint | TIMS A / B / CO / Joint |
|---|---|---|---|---|---|---|---|
| p2_reach | rank4plus | +0.002575 [+0.0018, +0.0035] | 0.0000 (0) | +0.0094 | +0.0041 | -0.000227 / +0.012759 / +0.002290 / +0.006266 | +0.000000 / +0.024359 / +0.020513 / +0.012179 |
| p2_reach | rank23_strict | +0.014089 [+0.0100, +0.0182] | 0.0000 (0) | +0.0507 | +0.0264 | +0.000000 / +0.099266 / +0.042766 / +0.049633 | +0.000000 / +0.107692 / +0.078205 / +0.053846 |
| p2_reach | rank13_cal | +0.031169 [+0.0222, +0.0405] | 0.0026 (9) over cap | +0.1086 | +0.0608 | -0.004762 / +0.275457 / +0.166576 / +0.135348 | +0.000000 / +0.146154 / +0.155128 / +0.073077 |
| p2_reach | rank13_safe | +0.009093 [+0.0061, +0.0127] | 0.0011 (4); 2 no-op folds | +0.0326 | +0.0158 | -0.004762 / +0.082917 / +0.031746 / +0.039078 | +0.000000 / +0.000000 / +0.000000 / +0.000000 |
| p2_twohop | rank4plus | +0.004651 [+0.0033, +0.0061] | 0.0000 (0) | +0.0144 | +0.0109 | -0.000544 / +0.025120 / +0.028481 / +0.012288 | +0.000000 / +0.020513 / +0.033333 / +0.010256 |
| p2_twohop | rank23_strict | +0.017819 [+0.0132, +0.0227] | 0.0000 (0) | +0.0603 | +0.0398 | -0.001905 / +0.123533 / +0.093560 / +0.060814 | +0.000000 / +0.078205 / +0.091026 / +0.039103 |
| p2_twohop | rank13_cal | +0.032962 [+0.0240, +0.0425] | 0.0040 (14) over cap | +0.1110 | +0.0747 | -0.006667 / +0.266390 / +0.212608 / +0.129862 | +0.000000 / +0.116667 / +0.091026 / +0.058333 |
| p2_twohop | rank13_safe | +0.007976 [+0.0052, +0.0112] | 0.0000 (0); 3 no-op folds | +0.0263 | +0.0156 | +0.000000 / +0.069425 / +0.053968 / +0.034713 | +0.000000 / +0.025641 / +0.000000 / +0.012821 |
| p2_full_top4 | rank4plus | +0.004310 [+0.0032, +0.0056] | 0.0000 (0) | +0.0127 | +0.0110 | -0.000544 / +0.027025 / +0.030862 / +0.013240 | +0.000000 / +0.019444 / +0.029487 / +0.009722 |
| p2_full_top4 | rank23_strict | +0.016524 [+0.0119, +0.0215] | 0.0000 (0) | +0.0550 | +0.0395 | -0.001905 / +0.132263 / +0.099909 / +0.065179 | +0.000000 / +0.083547 / +0.087179 / +0.041774 |
| p2_full_top4 | rank13_cal | +0.022035 [+0.0157, +0.0290] | 0.0017 (6) | +0.0729 | +0.0536 | -0.006667 / +0.198930 / +0.157052 / +0.096132 | +0.000000 / +0.083547 / +0.087179 / +0.041774 |
| p2_full_top4 | rank13_safe | +0.011562 [+0.0085, +0.0153] | 0.0009 (3); 1 no-op folds | +0.0368 | +0.0293 | -0.000317 / +0.101621 / +0.078481 / +0.050652 | +0.000000 / +0.058974 / +0.091026 / +0.029487 |

| paired (per molecule) | rule | m6_sub1 [95% CI] | C3A | C3B | Enveda A / B / CO | TIMS A / B / CO |
|---|---|---|---|---|---|---|
| p2_twohop - p2_reach | rank4plus | +0.002076 [+0.0012, +0.0031] | +0.005024 | +0.006844 | -0.000317 / +0.012362 / +0.026190 | +0.000000 / -0.003846 / +0.012821 |
| p2_twohop - p2_reach | rank23_strict | +0.003730 [+0.0019, +0.0059] | +0.009585 | +0.013418 | -0.001905 / +0.024266 / +0.050794 | +0.000000 / -0.029487 / +0.012821 |
| p2_twohop - p2_reach | rank13_cal | +0.001793 [-0.0013, +0.0049] | +0.002351 | +0.013844 | -0.001905 / -0.009067 / +0.046032 | +0.000000 / -0.029487 / -0.064103 |
| p2_twohop - p2_reach | rank13_safe | -0.001117 [-0.0036, +0.0011] | -0.006219 | -0.000135 | +0.004762 / -0.013492 / +0.022222 | +0.000000 / +0.025641 / +0.000000 |
| p2_full_top4 - p2_twohop | rank4plus | -0.000341 [-0.0011, +0.0003] | -0.001679 | +0.000011 | +0.000000 / +0.001905 / +0.002381 | +0.000000 / -0.001068 / -0.003846 |
| p2_full_top4 - p2_twohop | rank23_strict | -0.001295 [-0.0029, +0.0003] | -0.005282 | -0.000280 | +0.000000 / +0.008730 / +0.006349 | +0.000000 / +0.005342 / -0.003846 |
| p2_full_top4 - p2_twohop | rank13_cal | -0.010927 [-0.0150, -0.0074] | -0.038048 | -0.021131 | +0.000000 / -0.067460 / -0.055556 | +0.000000 / -0.033120 / -0.003846 |
| p2_full_top4 - p2_twohop | rank13_safe | +0.003586 [+0.0007, +0.0068] | +0.010494 | +0.013626 | -0.000317 / +0.032196 / +0.024512 | +0.000000 / +0.033333 / +0.091026 |

- `p2_reach`: `build/w16_big1c_c3_placer/c3_placer_gpu_p2_reach_v2.pt`, SHA-256 `fa206361ff82b836b5a64648a9b660f84d01385ca0898bd4eed95ed2501bd017`, model_health exit 0
- `p2_twohop`: `build/w16_big1c_c3_placer/c3_placer_gpu_p2_twohop_v2.pt`, SHA-256 `5218e474791ada6af652b71c01de455a8d5c3b372a291d3fce14adabb44689ce`, model_health exit 0
- `p2_full_top4`: `build/w16_big1c_c3_placer/c3_placer_gpu_p2_full_top4_v2.pt`, SHA-256 `e39295c7a7dbab60eed67dcca2ee7df9758b180459b6ca1e2f47a3bddfab0acb`, model_health exit 0
- spectrum-blind `p2_twohop`: rank4plus +0.000000, rank23_strict +0.000000, rank13_cal +0.000000, rank13_safe +0.000000

**What v2 says.**
1. `rank13_cal` now reads `+0.031` to `+0.033` on one-hop and two-hop rows, with no fold falling back to `noop`.
   On held-out molecules it still breaks its own cap: `0.0026` (9 episodes) with one-hop rows and `0.0040` (14)
   with two-hop rows, against `0.002`. The weighted number already counts these losses.
2. Two-hop rows help `rank23_strict` (`+0.003730` [0.0019, 0.0059]) but not `rank13_cal` (`+0.001793`
   [-0.0013, +0.0049]). In both rules they lower TIMS Bench Cond B by about `0.029`.
3. De novo v1, even capped at 4 rows, does not beat two-hop: `-0.010927` [-0.0150, -0.0074] for `rank13_cal`,
   `-0.001295` [-0.0029, +0.0003] for `rank23_strict`.
4. `rank13_safe` is too strict as specified. The Cond-A guard on TIMS Bench (about 10 molecules in an inner
   training set) rejects every slot-1 policy on 2 or 3 folds, which then place nothing.
5. The spectrum-blind control on `p2_twohop` reads `0` in every rule.

**Forecast** (from Enveda and TIMS Bench, using the 0.26–0.57 transfer factor of [the forecast's
record](../evaluation/board_moves/forecast.md)):
- `rank13_cal`: about `+0.008` to `+0.019` on the hidden board, with about 0.3–0.4% of in-database molecules
  losing their rank-1 answer.
- `rank23_strict`: about `+0.004` to `+0.010`, with none losing rank 1.

All are under the `0.03` board noise threshold.

**Recommendation.**
- For `rank13_cal`: one-hop rows (`p2_reach` v2). They give the same gain within noise as two-hop, with less harm,
  a better TIMS Bench Joint, no new Kaggle file and a faster placer.
- For `rank23_strict`: two-hop rows.
- The coordinator chose `p2_twohop` with `rank13_cal` for Submission #1 (#273). That choice and the anchor ruling
  are the coordinator's and the user's.

## Disclosures

- The board simulator does not model AnaCross or the #59v2 / #22 fallbacks, and this replay omits the batch-delta-net
  stage, so the base is not exactly the 0.494 stack.
- Sealed anchor molecules are excluded (`--include-sealed-anchors` is off); Enveda and TIMS Bench readings use the
  105 and 13 `dev_2_3` molecules only.
- Two-hop Cond A pools do not exist (a Phase-1 CPU task). Until they do, two-hop rows are dropped by the symmetry guard.
- Reach rows enter an episode in the live order (base list first, then the live specialist probability). The
  specialist is in-sample on folds 0 to 4, so "answer in the set" for Class 3 is optimistic; the model never sees the
  probability itself.
- The shipped ranker (`ranker_z`) and other live scores are read as the live pipeline produces them; the placer does
  not re-fit them per fold.
