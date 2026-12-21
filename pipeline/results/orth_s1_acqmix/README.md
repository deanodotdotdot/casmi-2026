# F1-AcqMixture-CE: pre-GPU infrastructure

This branch builds the physical acquisition pack and a standalone fragment-intensity model. It is ready for independent pre-GPU review. No Colab session was allocated, no accelerator training was run, and no selection scorecard was evaluated. Compute spending is 0.0 CU. Stage 0's relative-energy probe was inconclusive; this record makes no signal or promotion claim.

## Pre-GPU review corrections

Review #72 found that the original trainer supplied unknown polarity for every scan. The trainer now uses the pack's polarity and infers it from the adduct when the column is absent. The existing 10% unknown-token masking remains. New tests load a small physical pack through `PhysicalPack` and backpropagate through `PhysicalPack.batch`, covering every conditioning row, including all three polarities and both unknown flags.

Conditioning and relative-energy embeddings now start with standard deviation 0.05. Scalar health records use the actual reachable bounds: 0.5–3.5 for temperature and 0.2–1.8 for each spectral weight. Tests force both extremes and verify that the health gate rejects them. Graph collation now builds ragged offsets and memberships with vectorized array operations, and each acquisition group unpacks its molecular graph once. The trainer's default is 32 tasks per batch.

The requested package/agent-rule tests pass (30 tests), and the package/agent-rule/repository-invariant set passes (37 tests). A real-pack CPU smoke at width 64, three layers, batch size 32 and learning rate 0.0003 ran 100 steps. Every embedding table moved at least 14% relative L2; positive, negative and unknown polarity rows moved 26.8%, 28.3% and 15.3%, and the two unknown-flag rows moved 29.3% and 21.9%. That short run missed the full health gate only on two layer-normalization groups (0.959% and 0.944% against a 1% minimum). Its raw checkpoint and record remain under `build/orth_acqmix/cpu_fix_batch32/`.

A fresh 150-step CPU smoke with the same width, layers, batch size and learning rate passes the full model-health gate. The smallest module movement is 1.163%; embedding tables moved 23.3–40.9%. All scalar values have headroom against their true bounds, and the logged enveda-180 fraction never exceeds 0.25. Its checkpoint and bound record are `build/orth_acqmix/cpu_fix_batch32_150/latest.pt{,.record.json}`. This remains a mechanical smoke test, with no selection evaluation.

No pack rebuild was needed. `features.py` still hashes to `b398b0ed6dca901641b84171ced183009a0f46810a24d0495cac3cbff25e631f`, exactly the manifest's `feature_source_sha256`. The archive below is unchanged.

## Pack and exclusions

The self-contained archive is `build/orth_acqmix/pack_acqmix_v1.tar.gz` in this worktree. The exact byte count, SHA-256, source audit and every member's checksum are in [pack_manifest.json](pack_manifest.json). Retain this worktree until the coordinator copies and verifies the pack. Nothing was written into the main checkout's build directory.

Final archive: **305,728,171 bytes** (291.6 MiB), SHA-256 `22a37508bfb2ed14ab0b284c007deb456fe82086294e85d37f15e7634d2f8901`. Upload speed remains unmeasured because no remote session was opened.

The pack contains 93,307 molecules, 703,029 spectra and 210,735 physical acquisition tasks:

| Cohort | Non-enveda-180, all retained | Deterministically sampled enveda-180 |
|---|---:|---:|
| Single-energy ladders with at least two distinct energies | 86,431 | 28,810 |
| Single plus stepped acquisition groups | 71,621 | 23,873 |

The exclusion union is rebuilt with `collect_banned_keys(include_dev04=False)`, protected identities and exclusion-only identity columns from the four allowlisted answer tables. It contains 15,953 keys (15,330 canonical exclusions and 623 aliases). Retained identities have zero overlap. The original Stage 0 molecule/scaffold assignments precede all sampling: 84,060 retained training molecules and 9,247 validation molecules, with zero molecule or scaffold overlap.

Parquet tables retain observation identifiers, stereo-free canonical SMILES, formula, adduct, polarity, instrument type/class, source library, original energy units, energy lists, relative energy rank and partition. Numeric graph shards contain atoms, bonds, exact monoisotopic atom-subset masses, fragment membership and descriptors. Each molecule has at most 256 fragments, including its intact precursor, non-ring one-bond cuts and disconnecting two-cut ring fragments. Fragment hydrogen counts come from the parent molecule; fragments are not hydrogen-capped. Explicit isotope labels survive stereo removal. The spectrum tensor stores the strongest 64 peaks and normalized intensities. Both group sampling and expanded spectrum batches cap enveda-180 at 25%.

## Standalone implementation

`pipeline/orth_acqmix/model.py` uses a stereo-free GINE graph encoder and atom-subset pooling to predict five normalized energy-dependent fragment distributions. Learned adduct, polarity, instrument, acquisition-kind and unknown embeddings condition the predictor. Stepped scans use a masked simplex head. Isolated or missing-energy scans use a learned unknown-energy mixture. All evidence weights are nonnegative and bounded with headroom.

Energy coordinates are relative to one compatible physical acquisition. No nominal absolute energy is aligned across instruments. A ladder with more than five measured energies cannot have distinct integer positions on a five-point grid. Its strictly ordered continuous coordinates therefore interpolate adjacent predicted profiles. Training retains every ladder in the pack and uses at most five ordered scans per ladder in one batch.

The trainer uses weighted-entropy/cosine reconstruction, signed low-to-high trajectory loss, stepped-mixture reconstruction and a symmetric same-formula spectrum-to-candidate margin. Foreign candidates are reconditioned on the target spectrum's complete acquisition metadata. Compatible same-formula pairs are deliberately sampled. Conditioning-token masking teaches unknown tokens without changing physical ion masses. Activation recomputation defaults on for L4 and off for H100/A100. Checkpoints include weights, optimizer, scheduler, initial parameters, RNG states and sampler cursors. Each checkpoint has a module-level movement/scalar/embedding health record. Deterministic PyTorch execution is enabled.

Logs emit `step N/TOTAL loss=... elapsed=...s s/step=...`. At step 100 and every 250 steps, the trainer calls the shared CU projection function and saves a checkpoint before exiting if the projection exceeds 1.25 times the run budget.

The scorer loads only the centralized scorecard's selection universe, excludes inspected molecules and uses only `queries/up_to_3_spectra.parquet`. It requires all 155,856 same-formula shortlist rows to have finite scores. It implements real spectra, up to five compatible foreign donors, complete Twin-Swap rescoring, empty spectra, stereo removal, CE-order scrambling and compatible energy-list swapping. Unsupported swaps are counted explicitly. The four preregistered acquisition coverage masks and both physical controls call the scorecard with 20 knockoffs and 2,000 bootstrap replicates. Refinement of simplex weights is available; its preregistered default is off so fitted mixture weights do not erase acquisition controls. Full selection scoring remains unrun.

The launcher bundles this package with the shared Colab job code. Its local dry run validates pack size/SHA-256 and writes the exact command without contacting Colab. The executable path uses H100, A100, L4 in that order, four allocation rounds, 90-second pauses, SHA-verified chunked uploads, named sessions, 1,800-second checkpoint synchronization, an 800-CU reserve, fewer than six active sessions and the shared unconditional stop path. Only the coordinator may execute it after review.

## CPU verification and reproduction

The unit tests cover exact stereo invariance, isotope masses, simplex support/refinement, every conditioning token's gradient, model-health PASS after synthetic physical training, recomputation/backward parity, exact checkpoint continuation, clean step-100 budget abort, acquisition-control sensitivity, batch caps, split/ban guards, manifest rebuilds and a launcher dry run. Test logs and the real-pack CPU smoke runs remain under `build/orth_acqmix/`. Smoke checkpoints are mechanical checks, not eligible trained models or evaluated signals.

Current verification: 37 targeted tests pass. The earlier, pre-review fast suite passed with 1,483 passed and 16 skipped. The archive's 190 members were read back and checked against the manifest. The current synthetic health checkpoint and matching record are retained at `build/orth_acqmix/pytest_fix/test_model_health_passes_after0/synthetic.pt{,.record.json}`; `pipeline/model_health.py` reports PASS. The local launcher dry run passes. The pack build's measured parent peak memory is recorded in the manifest and stays below the 14 GB limit.

A repeated parallel fast run hit the existing `test_real_reference_metasci_overlay_under_5s` wall-clock assertion (8.54 seconds against a 5-second limit). That check passed on its immediate isolated rerun. The failure and retry logs remain in `build/orth_acqmix/fast_tests_timing_failure.log` and `timing_retry.log`; its source is unchanged.

Run data commands from this worktree with the repository interpreter and isolation flag:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/orth_acqmix/pack_builder.py --workers 4
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/orth_acqmix/colab_launch.py -s acqmix-review --max-cu-budget 12 --dry-run
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/orth_acqmix/train.py --pack build/orth_acqmix/pack --output build/orth_acqmix/cpu_fix_batch32_150 --device cpu --gpu L4 --max-steps 150 --ckpt-every 100 --batch-size 32 --hidden 64 --layers 3 --max-cu-budget 100
.venv/bin/python -I pipeline/model_health.py build/orth_acqmix/cpu_fix_batch32_150/latest.pt.record.json
.venv/bin/python -I -m pytest pipeline/tests/test_orth_acqmix.py pipeline/tests/test_agent_rules.py pipeline/tests/test_repo_invariants.py -q
PIPELINE_TEST_WORKERS=4 scripts/run_tests.sh fast
.venv/bin/python -I scripts/preflight_branch.py
```

`pipeline/isomer_rank/stage.py`, `pipeline/config.py`, `AGENTS.md`, `CURRENT.md` and `HISTORY.md` have zero changed lines. Independent pre-GPU review and all GPU work remain with the coordinator. This branch does not propose a production default.


## Pilot Outcome (DROP)

- **Compute spent:** 1.21 CU on Colab L4 (`orth-acqmix-p1`, 1,400 steps, 1,718.2 s session / 925.4 s training; zero locked paths opened; two earlier failed L4 allocation attempts incurred 0.29 + 0.45 CU concurrent account drift with `allocated_gpu: null`).
- **Model health (`pilot_model_health.record.json`):** `PASS` (`model_health.py`, all 26 module groups adapted >= 1% relative L2, every polarity/unknown/adduct/energy embedding row non-zero, `temperature = 1.739`, `entropy_weight = 1.057`, `cosine_weight = 0.942`).
- **Full `S_sel` Scorecard (`pilot_s_sel_scorecard.json`, 2,052 molecules, 155,856 same-formula rows, `up_to_3_spectra`):**
  - **Purity & Orthogonality (`all_s_sel`):** `P2` Twin-Swap `public_np_0_4` = `+0.0474 [+0.0337, +0.0627]` (`71.8%` positive, `PASS`), `P3` spectrum-blind AUC = `0.5000` (`PASS`), `P3` stereo invariance `max_abs_diff = 0.0` (`PASS`), `1 - R²_nl(B_full) = 0.9242`, `1 - R²_nl(B_neural) = 0.9608`.
  - **Axis C Pilot Gate (FAIL -> DROP across all 4 coverage masks):** Standalone `ΔNLL_sameF` = `+0.1084` (`2.62% log K` Enveda, `2.35% log K` Public NP; tautomer-clean close-isomer macro AUC `0.5579`). On `all_s_sel`, incremental `ΔNLL_⊥` on `B_full` (union, native, `NP_eq`) = **`-0.000568 [-0.001654, +0.000037]`** (Enveda `-0.000956`, Public NP `-0.000181`, GNPS `+0.000080`, TIMS Bench `+0.000031`); `B_spec` = `-0.002554 [-0.006697, +0.000476]`; `P1` spectrum-centered `S*` on `B_full` = `-0.000059 [-0.002311, +0.002031]` (`FAIL`); 20-knockoff test `FAIL` (`q95 = +0.000614`). Sub-masks `has_stepped_or_ladder`, `has_stepped`, and `has_single_ce_ladder` all failed Axis C as well.
- **Conclusion:** Cold-start 3-layer GINE over 1-bond analytical fragment cuts trained on 93,307 physical CE ladders learns a pure, highly orthogonal acquisition-aware signal (`P2` 71.8%, `1 - R²_nl = 0.92`), but 1-bond fragment cuts cap standalone explanatory power at ~2.5% `log K`, too weak to add conditional log-likelihood beyond `B_full`. Stopped at Pilot Gate (`DROP`); zero further GPU compute allocated.
