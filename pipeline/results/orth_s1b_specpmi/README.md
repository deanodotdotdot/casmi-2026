# SpecPMI pre-GPU engineering

This standalone experiment learns stereo-free SMILES from measured spectra. It scores a candidate by subtracting its null-peak autoregressive log likelihood from its observed-spectrum log likelihood. Both passes keep the same adduct, scan polarity, collision-energy bucket, precursor mass and formula prefix. Empty spectra return exact zero. Canonical reparsing makes all four rooted views independent of input stereochemistry and atom order.

The production-size model uses six encoder and six decoder layers, width 384, six attention heads and SDPA. It uses Fourier features of peak mass and neutral loss, plus intensity and rank features. It has no instrument token and no learnable scalar clamps. This branch is infrastructure, with no claim of model effectiveness and no accelerator allocation.

The compact pack has 255,250 molecules and 1,505,614 measured spectra, with no simulated spectra. Its 334,249,096-byte archive is below the 350 MiB target. SHA-256: `924d33f5d907d8678a76347257ff30e95678e8bd677d4578c7e1b95571068f24`. The source and output files, sizes, hashes, exclusions and instrumented read manifest are in [pack_manifest.json](pack_manifest.json). Peaks use two uint16 mass components at 0.0001 Da resolution and float16 relative intensity, retaining at most 128 peaks per scan.

The strict exclusion union has 15,953 keys. It combines the frozen identity exclusions and exclusion-only answer-key projections from the four permitted datasets. Both full-key and identity-block overlap are zero. Three additional banned source molecules and three unsupported molecules were dropped. Lexical coverage is 99.9988% among unbanned measured molecules.

The split is assigned before monitor construction. There are 243,569 training molecules and 11,681 validation molecules. Molecule, identity-block and Murcko-scaffold overlaps are all zero. The internal validation benchmark has 1,058 measured, same-formula, non-tautomer pairs with Tanimoto at least 0.50. It also has 200 validation queries with 16 same-formula rivals. Structure-only supplemental rivals come from the unbanned pool, excluding training identities and scaffolds. Validation structures never become training examples.

Training uses real scan metadata, independent 10% unknown-conditioning dropout, 15% null-peak examples, and 70% random rooted SMILES. Stratified batches cap e180 at 25%. CUDA defaults to batch size 128 and four persistent spawn workers; CPU defaults to batch size 32 and zero workers. `--num-workers` overrides this choice. Spawn workers reopen the verified pack's read-only arrays, keeping peak arrays out of worker startup transfer. Batch augmentation is seeded by sample and training step, and worker batches match the serial DataLoader exactly. Checkpoints contain CPU model and optimizer tensors and CPU uint8 RNG states. Resume retains the original scheduler horizon and has a bit-exact CPU test. Movement records report every parameter-owning module separately, all conditioning row norms and the empty scalar-bound map.

The scorer loads only the selection population through the shared scorecard and the up-to-three-spectra query tier. It encodes each spectrum once, broadcasts its memory across candidate batches, caches null likelihoods by acquisition metadata and candidate view, and averages across spectra. Its complete-population path supplies donor, twin, empty-spectrum and stereo controls plus 20 knockoffs to the shared scorecard. A limited smoke run computes purity diagnostics only; its scorecard gate is not run.

The launcher dry run is local. The generated plan uses H100, A100, then L4, SHA-verified chunked uploads, checkpoints every 500 steps, 30-minute sync, unbuffered logs, a remote timeout and a local timeout supervisor with `trap cleanup EXIT`. The trap passes the exact isolated `--config` used by allocation. The worker converts SIGTERM to an exception so the session context also releases the VM on timeout. Remote setup pins `rdkit==2026.3.3`, matching the local RDKit version. Actual execution belongs to the coordinator after independent review.

The 150-step CPU smoke uses width 128, two encoder and decoder layers, batch size eight and learning rate 0.003. The health checker passes all 47 parameter-owning modules: the smallest relative movement is 1.4789%, and the smallest conditioning row norm is 0.51336. Initial smaller learning rates failed the module movement requirement; these were infrastructure checks. The final checkpoint evaluates all 1,058 internal pairs and all 200 internal slates: conditional token loss 1.65146, null token loss 1.65646, mean joint PMI gain 0.22169 nats per query, twin T mean -0.02548, positive twin fraction 0.46786, and empty-spectrum maximum absolute score exactly 0.0. These short-run values do not establish effectiveness.

The selection-population smoke was repeated after the neutral-form prefix correction. It covers 30 molecules, 2,491 candidates and 63 scans. Scores are 100% finite. Blind and stereo maximum absolute scores/differences are exactly 0.0. The opened-path manifest records zero locked paths. Spectrum encoder calls equal the scan count, 63. Candidate scoring plus independent stereo recomputation takes 33.431 seconds on one CPU thread, or 74.51 rows/second, while the pack parity test runs concurrently. Its conservative projection for 400 molecules is 445.74 seconds using this compact smoke model; the default-size model and accelerator throughput are unmeasured. The complete permitted universe is 2,052 molecules and 155,856 rows. The limited smoke does not run the effectiveness gate or its knockoffs.

The focused unit and agent-rule suite passes 45 tests with one CUDA opt-in test skipped. It checks every conditioning row through the measured-pack DataLoader, exact four-view invariance, exact null cancellation, encoder/null-cache reuse, batch composition, bit-exact checkpoint resume, and matching serial/persistent-worker batches. The corrected default inference prefix matches all 255,250 pack prefixes, including net-charged molecules. Cleanup config and SIGTERM handling have direct tests. Failed scoring purity checks retain primary scores, per-row controls and the diagnostic report before raising an error. The four-worker fast suite passes 1,540 tests with 17 skips. Its first run failed only an existing reference-overlay timing cap at 5.39 seconds versus five seconds; that test passed alone in 2.11 seconds, and the complete retry passed in 168.93 seconds. No unowned test or threshold changed. The launcher dry run, shell syntax and isolated bundle import checks pass at zero compute units.

This host reports CUDA unavailable. `--device cuda` fails clearly before transferring the model or reading the selection population when CUDA is absent. The CUDA scorer uses autocast, preferring bf16 and falling back to fp16, with float32 likelihood reductions. Actual device execution has not been run here. After pre-GPU approval, the explicit CUDA test can be enabled with `SPECPMI_TEST_CUDA=1`; it exercises batched likelihood, charged candidates, empty peaks and stereo invariance.

Reproduce the smoke with the following commands. Prefix data commands with `env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10`.

```bash
.venv/bin/python -I pipeline/orth_specpmi/pack.py --processes 4
.venv/bin/python -I pipeline/orth_specpmi/train.py --pack build/orth_specpmi/pack_real_v1 --output build/orth_specpmi/smoke --device cpu --d-model 128 --n-heads 4 --layers 2 --batch-size 8 --max-steps 150 --warmup 20 --lr 0.003 --ckpt-every 150
.venv/bin/python -I pipeline/model_health.py build/orth_specpmi/smoke/latest.pt.record.json
.venv/bin/python -I pipeline/orth_specpmi/score_s_sel.py --checkpoint build/orth_specpmi/smoke/latest.pt --max-molecules 30 --output build/orth_specpmi/s_sel_smoke_review_fix --n-boot 200
.venv/bin/python -I pipeline/orth_specpmi/colab_launch.py -s specpmi-review-dry --max-cu-budget 30 --dry-run
.venv/bin/python -I -m pytest pipeline/tests/test_orth_specpmi.py pipeline/tests/test_agent_rules.py
PIPELINE_TEST_WORKERS=4 scripts/run_tests.sh fast
.venv/bin/python -I pipeline/results/summary_registry.py validate pipeline/results/orth_s1b_specpmi/summary.json
.venv/bin/python -I scripts/preflight_branch.py
```

Review artifacts are `build/orth_specpmi/smoke/latest.pt`, its `.record.json`, `build/orth_specpmi/s_sel_smoke_review_fix/report.json`, the separate `opened_paths.json`, and `build/orth_specpmi/colab/plan.json`. The original smoke checkpoint is unchanged: 16,927,322 bytes, SHA-256 `2bbcba299eebe91228b1ae90f6a759cb5464e54bb70b4dc7398af9e445fbcf57`. Its record is 5,381 bytes, SHA-256 `24617323a6c6e61d5811b4ca1a0761248a76406a62ee715ac115505859af573e`. The pack was not rebuilt. All local artifacts stay under `build/orth_specpmi/` in this worktree. No external evaluation data is used.


## Stage 1B Pilot Result (Colab A100 6,000 steps + Full `S_sel` Scorecard)

**Verdict: `DROP` (Pilot Gate FAIL; no further GPU spend).**

- **Training (`orth-specpmi-p1`, Colab A100, `3.56 CU`, `1,078 s`):** `25.2M` parameters, `6,000` steps (`batch_size=128`, `num_workers=4`, `e180 <= 25%`). Passed `model_health.py` across all 47 modules (conditioning embedding norms `0.90–1.05`). Internal val reached `val_loss_cond = 0.5060`, `val_loss_null = 0.5137`, `val_pmi_gain_nats = +0.3416`, `val_twin_T_mean = +0.0271` (`52.5%` positive on 1,058 pairs), `val_blind_max_abs = 0.0`.
- **Full `S_sel` Zero-MRR Scorecard (`pilot_s_sel_scorecard.json`, `2,052` molecules, `155,856` same-formula rows, `1,282,402` pairs scored on Colab T4, `0` locked paths):**
  - **Standalone `S_sel`:** `+0.0023 nats` on `NP_eq` (`0.26%` of `log K` on Enveda, `-0.16%` on Public NP, tautomer-clean close-isomer pair AUC `0.4830`).
  - **Axis C (`ΔNLL_⊥`):** `B_full native NP_eq = +0.000000 [-0.000000, +0.000001]` (`p = 0.190`), `B_spec native NP_eq = +0.000000`, `knockoff FAIL` (`0.0` vs `q95 = 0.001481`).
  - **Purity Controls:** `P3 blind = 0.0` (`PASS`), `P3 stereo = 0.0` (`PASS`), `P2 Twin-Swap Public NP = +0.2320 [+0.0863, +0.4123]` (`57.3%` pos, `PASS`, GNPS `-0.002` `FAIL`), **`P1 spectrum-centered FAIL`** (`+0.000054 [-0.000363, +0.000453]`).
  - **Orthogonality:** `1 - R²_nl(B_full) = 0.9805` (mostly orthogonal noise rather than isomer-discriminating signal).
- **Proposed `graveyard.jsonl` line (for integrator):** `F8-SpecPMI (25.2M inverse autoregressive SMILES PMI, 6k A100 steps, 3.56 CU): DROP on S_sel Pilot Gate — exact blind/stereo=0 and Public NP Twin-Swap +0.232, but token-level SMILES likelihood yields 0.26%/-0.16% log K standalone, 0.483 close-isomer AUC, +0.0000 over B_full/B_spec, P1 FAIL.`
