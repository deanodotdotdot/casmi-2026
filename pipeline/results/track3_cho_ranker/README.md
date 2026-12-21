# Track 3, Item 4: Hard-CHO-Isomer Contrastive Fine-Tune of `ranker_v2_v2_B`

## Hypothesis & Scientific Motivation

On `np_0_4`, CHO molecules (`717/1,029`) score `0.588` vs `0.850` for CHNO and account for **86% of lost score** (`three_track_roadmap.md`, section 4.1). In the cleaned training library (`build/clean/combined.parquet`), CHO molecules are only ~6% of all unique molecules (and `enveda-180` contains only 8 CHO molecules out of 182,938). On `dev04_cube`, `ranker_v2_v2_B_best_ema.pt` is already our strongest standalone ranker on CHO (`0.3417` MRR@25) and on Enveda (`0.3810`).

### How This Recipe Differs From the Five Earlier Failure Modes

1. **No stereo-stripping or simulated-`timsTOF` pollution (`v3.1` failure):** Warm-starts directly from `ranker_v2_v2_B_best_ema.pt` with `strip_stereo=False`, `use_instrument_token=False`, `condition_mode="additive"`, `intensity_transform="linear"`, and **100% real spectra** (no simulated spectra, no `timsTOF->QTOF` override).
2. **Direct relative same-formula isomer separation (`GLACIER` fine-tune failure):** Trains with a combined **same-formula hard-isomer InfoNCE (`0.50`) + online top-4 hard-isomer margin ranking loss (`0.25`, `margin=0.08`) + global in-batch symmetric InfoNCE (`0.25`)**, directly separating each CHO query spectrum from 32 same-formula CHO isomers (half top base-`ranker_v2_v2_B` hard confusers + half diverse annotated/COCONUT/PubChem isomers).
3. **Full dual-tower adaptation (`ranker_adapter` frozen-embedding failure):** Unfreezes BOTH the spectrum tower (`DreamsBackbone` + `ConditionTokens` + `FourierExtension`) and the molecule tower (`FingerprintEncoder`) with discriminative LRs (`4e-5` backbone, `2e-4` tokens/ext/structure, `5e-4` temperature) + AdamW + cosine schedule + EMA (`0.992`).
4. **CHNO & real-`timsTOF` replay (`v3.1` real-timsTOF regression):** Every batch mixes ~72% CHO (upweighting real `timsTOF` `3×` and balanced across 10 adducts) with ~28% non-`enveda-180` CHNO & real-`timsTOF` replay (`2,248` real-`timsTOF` train molecules), and selects checkpoints on an internal train-only CHO + real-`timsTOF` validation panel (`1,358` CHO + `200` real-`timsTOF` CHNO) strictly disjoint from dev folds `0–4` and CASMI.
5. **Exact variance preservation (`-13%` 6-way `zscore_mean` shrinkage failure):** `eval_cho_ranker_cube.py` verifies per-molecule score std vs `ens4` (`0.0667`) and applies per-molecule variance-matched `zscore_mean` (`0.0%` shrinkage) for both `replaceB_vm` (4-way) and `ens5_vm` (5-way) inside frozen `combiner_v2` and frozen priors.

## Mandatory ML/DL Health Gates

- **Gate 1 (No silent no-op):** `train_cho_ranker.py` snapshots step-0 weights and computes per-module relative L2 movement (`||W_final - W_init|| / ||W_init||`) in `<ckpt>.record.json`, failing loudly if `< 0.01` on intended-to-adapt modules.
- **Gate 2 (No clamped scalars or dead embeddings):** Initializes learnable temperature at `0.04` inside `[0.015, 0.25]` (avoiding base `ranker_v2_v2_B`'s nearly-clamped `0.0101`), verifies `>= 5%` headroom from both bounds, and verifies non-zero table & unknown-row norms on all active conditioning tables (`adduct`, `energy`).
- **Gate 3 (Explicit checkpoint flags):** Saves exact metadata (`attention_mask_mode`, `strip_stereo=False`, `use_instrument_token=False`, `condition_mode="additive"`, `intensity_transform="linear"`) via `PairModel.save`.
- **Gate 4 (Score-scale calibration):** `variance_matched_zscore_mean` matches `ens4` per-molecule mean & std (`0.0%` shrinkage).
- **Gate 5 (Sign bounds):** Frozen `combiner_v2` (all positive weights, `loss_weight_floor=0.0`).
- **Gate 6 (Pre-run & pre-merge independent review):** Phase 1 commits verified pack audit, scripts, and tests for pre-run independent review before any Colab GPU allocation.

## Files

- `prepare_cho_pack.py`: Builds compact `93.92 MB` zero-leakage pack in worktree `build/track3_cho_ranker/train_pack/` and writes `leakage_audit.json`.
- `leakage_audit.json`: Committed zero-leakage provenance audit (`0` hits vs `final_slice_t1`, `exclude_keys`, `identity_registry` CASMI/Enveda/TIMS Bench, unseen dev answers, and `dev04_cube` answers; `0` CASMI files read).
- `train_cho_ranker.py`: Hard-CHO-isomer trainer with EMA, internal val selection, and automated health-gate `.record.json`.
- `colab_train_cho.py`: Safe Colab launcher (`plan` 0-CU dry run; `train` with `--config`, `-s cho-ranker-1`, `L4` preferred, hard `timeout 2700` = 45 min, `--max-cu-budget 35.0`, auto-stop in `finally:`).
- `eval_cho_ranker_cube.py`: Scores `dev04_cube`, registers `ranker_cho` in a writable worktree cube copy, runs `judge.py cube --tier dev04`, and checks the Track 3 gate (`KEEP`, `np_cho >= +0.020` with 95% CI > 0, `np_chno >= -0.005`, zero fall on `enveda_0_4` / `timsbench`).
- `pipeline/tests/test_cho_ranker_train.py`: Unit & smoke tests (zero leakage, CPU tiny-batch overfit & gradient flow through every active conditioning embedding and both towers, health gates, variance-matched calibration).

## Estimated Colab Runtime & Budget

- **Upload:** `93.92 MB` pack + `405 MB` base checkpoint + `< 0.1 MB` code bundle.
- **Actual Colab Run (`cho-ranker-1`, 1 Dec 2026):** Allocated Colab `T4` (`0.91 CU` spent, `2,458.5 s` / `41.0 min`, stopped cleanly by `--max-train-seconds 2100` after Epoch 4).

## Phase 2 Results & Outcome (**NOT KEPT — `INCONCLUSIVE`, fails Track 3 gate**)

### Training Trajectory & Health Gates (`cho_ranker_best_ema.record.json`, `train_log.json`)

- **Checkpoint:** `cho_ranker_best_ema.pt` (best EMA at Epoch 1, SHA-256 `1bfed32949f5ab4354e4439005380f564a48a7b4f018a66a4a28d68c5ed11174`, `424,554,804` bytes).
- **Mandatory ML/DL Health Gates:** **`PASS`**
  - `spectrum_backbone` `rel_l2 = 0.01155`, `structure_encoder` `rel_l2 = 0.02161`, `spectrum_tokens_adduct` `rel_l2 = 0.01859` (`unknown_row_norm = 0.0802`), `spectrum_tokens_energy` `rel_l2 = 0.02916` (`unknown_row_norm = 0.6812`), `spectrum_fourier_ext` `rel_l2 = 0.04600`, `overall` `rel_l2 = 0.01821`.
  - Temperature: `T = 0.03779` (`logit_scale = 26.46`, bounds `[0.015, 0.25]`, lower headroom `+151.9%`, upper headroom `+84.9%`).
- **Epoch-by-epoch internal validation (`n = 1,552`: `1,352` CHO + `200` real-timsTOF CHNO):**
  - Step 0 (`ranker_v2_v2_B_best_ema.pt`): `val_cho = 0.67461` (`hit@1 = 0.56583`), `val_chno_tims = 0.92454`
  - Epoch 1 (266 steps): `train_loss = 1.0209`, `loss_iso = 1.8464`, `T = 0.03779` | `val_cho = 0.61479` (`-0.05982`), `val_chno_tims = 0.92054` (`-0.00400`)
  - Epoch 2 (532 steps): `train_loss = 0.8440`, `loss_iso = 1.5152`, `T = 0.03464` | `val_cho = 0.59977`, `val_chno_tims = 0.89923`
  - Epoch 3 (798 steps): `train_loss = 0.7298`, `loss_iso = 1.3080`, `T = 0.03205` | `val_cho = 0.59233`, `val_chno_tims = 0.88504`
  - Epoch 4 (1,064 steps): `train_loss = 0.6502`, `loss_iso = 1.1673`, `T = 0.02999` | `val_cho = 0.58596`, `val_chno_tims = 0.88504`

### Official `judge.py cube --tier dev04` Results (`judge_cube_dev04.json`, `noref` vs frozen `wave_d_s4`)

Variance-matched `zscore_mean` preserved exact `ens4` spread (`std_ref = 0.089456`, `std_replaceB_vm = 0.089456`, `std_ens5_vm = 0.089456`; `0.000%` shrinkage; `std_cho_ema_raw = 0.064062` vs `std_base_B_ema = 0.044494`).

| Variant | Verdict | `np_0_4` | `np_cho` | `np_chno` | `enveda_0_4` | `timsbench` | `dev_pubchem_only` | `np_both_polarities` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `replaceB_vm` | `INCONCLUSIVE` | `-0.0009 [-0.0038, +0.0017]` | `-0.0012 [-0.0052, +0.0026]` | `-0.0004 [-0.0020, +0.0007]` | `-0.0003 [-0.0013, +0.0004]` | `-0.0098 [-0.0294, +0.0000]` | `-0.0022 [-0.0069, +0.0025]` | `+0.0031 [+0.0001, +0.0066]` |
| `ens5_vm` | `INCONCLUSIVE` | `+0.0000 [-0.0030, +0.0029]` | `-0.0001 [-0.0045, +0.0039]` | `+0.0005 [-0.0013, +0.0023]` | `-0.0028 [-0.0089, +0.0006]` | `+0.0000 [+0.0000, +0.0000]` | `-0.0034 [-0.0085, +0.0011]` | `+0.0043 [+0.0010, +0.0085]` |

Both variants fail the Track 3 gate (`judge_keep = False`, `np_cho >= +0.020` with 95% CI > 0 = `False`, `enveda_no_fall = False`).

### Root-Cause Diagnosis

1. **4× temperature shock at warm-start:** `ranker_v2_v2_B_best_ema.pt` converged at `T = 0.0101` (`logit_scale = 98.8`). Re-initializing `T = 0.04` (`logit_scale = 25.0`, 4× softer) shocked the pre-aligned cosine geometry on Epoch 1 (driving `T` monotonically downward `0.040 -> 0.030` while compressing `cos_pos_mean` from `0.496` to `0.434` and inflating raw score std from `0.0445` to `0.0641`).
2. **High fine-tune LR on a 10× smaller dataset:** `ranker_v2_v2_B` pretrained on `~270k` real + `~800k` simulated molecules at `lr_pretrained = 1.4e-5`. Fine-tuning on `12,194` CHO molecules at `lr_backbone = 4e-5` (3× higher) + `lr_struct = 2e-4` caused rapid memorization of the 12k training molecules (`loss_iso` dropped 37% in 4 epochs while unseen `val_cho` fell monotonically from `0.6746` to `0.5860`).
3. **Static hard-negative overfitting in the 10.5M-param fingerprint MLP:** Drawing half of every molecule's 32 negatives from its static top-16 base-model confusers allowed the fingerprint MLP to memorize local fingerprint differences of the 12k training molecules without generalizing to unseen CHO isomers.
4. **Takeaway:** Do NOT ship `cho_ranker_best_ema.pt`. Any future warm-start fine-tune of a converged contrastive ranker must (a) match the base checkpoint's converged temperature/logit_scale (raising `max_scale` rather than shocking `T` by 4×), (b) use much gentler LRs (`<= 1e-5` backbone / `<= 5e-5` structure head) with larger real+simulated replay diversity, and (c) sample dynamic/diverse same-formula isomers rather than static top-16 confusers.
