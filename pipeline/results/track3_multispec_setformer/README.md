# Wave 3-C: Joint Multi-Spectrum / Cross-Polarity Set-Transformer (`exp-w3-multispec-setformer`)

**Verdict:** **`DROP` (NOT KEPT)** on `dev04_cube` vs `wave_d_s4_t1a` (`0.47 CU` Colab T4, `0` CASMI reads, ALL ML/DL health gates `PASS`).

## Hypothesis & Architecture

`Ranker` (`ens4_AB_ema`), `GLACIER v2`, and `FLARE v1+v2` encode every query spectrum independently and take a fixed adduct-weighted average, never attending jointly across a molecule's bag of `[M+H]+`, `[M-H]-`, `[M+Na]+`, `[M+CH2O2-H]-`, and multi-CE (20/40/60 eV) spectra.

`pipeline/isomer_rank/multispec_setformer.py` (`MultiSpecSetFormer`, `multispec_setformer/v1`) implements a 2-layer Pre-LN Set-Transformer (`d_emb=2048` concatenated unit-norm frozen `ranker_v2_v2_A_best_ema.pt` + `ranker_v2_v2_B_best_ema.pt`, `d_model=512`, `n_heads=8`) over `(e_spec_i, adduct_i, polarity_from_adduct_i, collision_energy_multihot_i, log1p(num_peaks_i)/5.0)` with strict permutation/padding invariance, dual pooling (PMA + learned softmax quality gate), residual spectrum & molecule anchors, and joint hard-isomer InfoNCE + in-batch InfoNCE + cross-polarity `pos <-> neg` alignment loss (`train_multispec.py`).

## Training & ML/DL Health Gates (`multispec_setformer_best_ema.record.json`, `train_log.json`)

- **Pack (`leakage_audit.json`):** `63,524` spectra (`48,524` real + `15,000` multi-CE `[20, 35, 60 eV]` simulated COCONUT), `16,934` train mols (`8,996` dual-polarity), `1,566` unseen val mols, `187,314` unique structures; `0` leaks across all checks, `casmi_files_read = 0`.
- **Colab T4 run (`w3-multispec-sf`, `23 min`, `0.47 CU`):**
  - Best EMA checkpoint: `multispec_setformer_best_ema.pt` (SHA-256 `62124929f718b2b715f0d0ad4ddc5c2ece757904875d7206d9f12f05167de815`, epoch 3, `val_composite = 0.8949` vs frozen anchor `0.8960`).
  - **All ML/DL Health Gates PASSED:** `all_scalars_ok = true` (`logit_scale = 20.32 in [5, 100]`, `res_alpha = 0.2477`, `res_beta = 0.2478 in [0.05, 4.0]`), `all_tables_nonzero = true` (including `adduct_unknown_l2 = 0.435`, `polarity_unknown_l2 = 0.437`), `all_modules_moved_ge_1pct = true` (`rel_l2 = 0.0144–0.1893`).

## Standalone Pure-Spectral Diagnostics on `dev04_cube` (`diagnostics.json`)

| Slice | N | `MultiSpecSetFormer` | `ranker_ens4` | Diff vs `ens4` | `FLARE v2` | `GLACIER v2` |
|---|---:|---:|---:|---:|---:|---:|
| `np_0_4` | 1,028 | 0.3738 | 0.4004 | -0.0266 | 0.3324 | 0.4818 |
| `np_cho` | 717 | 0.3759 | 0.3924 | -0.0165 | 0.3143 | 0.4520 |
| `np_chno` | 276 | 0.3699 | 0.4217 | -0.0518 | 0.3742 | 0.5500 |
| `enveda_0_4` | 168 | 0.4229 | 0.4593 | -0.0364 | 0.3463 | 0.5389 |
| `timsbench` | 17 | 0.4972 | 0.3918 | +0.1054 | 0.3448 | 0.2967 |
| `np_both_polarities` | 511 | 0.4220 | 0.4472 | -0.0252 | 0.3613 | 0.5166 |
| `np_single_spec` | 179 | 0.3346 | 0.3641 | -0.0295 | 0.3024 | 0.4550 |
| `gnps_0_4` | 2,330 | 0.2992 | 0.3389 | -0.0397 | 0.3561 | 0.4814 |

Within-molecule Spearman correlation on `np_0_4`: **`0.8609`** vs `ens4`, **`0.6180`** vs `FLARE v2`, **`0.4293`** vs `GLACIER v2`.

## Official `judge.py cube --tier dev04 --preset wave_d_s4_t1a` (`judge_cube_dev04.json`, `0.0%` shrinkage)

Per-molecule variance-matched blending with `ranker_ens4` (`within_mol_std = 0.089456`, exact `0.0%` shrinkage, `w >= 0`). 5-fold OOF selected `{'0': 0.2, '1': 0.2, '2': 0.3, '3': 0.2, '4': 0.2}` (`mean_oof_w = 0.22`).

| Variant | Verdict | `noref np_0_4` | `noref np_cho` | `noref np_both_pol` | `noref enveda_0_4` | `noref timsbench` | `twins np_0_4` | `nolib np_0_4` |
|---|---|---|---|---|---|---|---|---|
| `oof_vm` (`w≈0.22`) | `INCONCLUSIVE` | `-0.0016 [-0.0047,+0.0014]` | `-0.0024 [-0.0066,+0.0015]` | `+0.0009 [-0.0027,+0.0048]` | `-0.0040 [-0.0149,+0.0059]` | `+0.0000` | `-0.0011` | `-0.0015` |
| `blend15_vm` | `INCONCLUSIVE` | `-0.0010 [-0.0033,+0.0011]` | `-0.0009 [-0.0039,+0.0018]` | `+0.0006 [-0.0024,+0.0036]` | `-0.0040 [-0.0119,+0.0000]` | `+0.0000` | `-0.0006` | `-0.0013` |
| `blend30_vm` | `INCONCLUSIVE` | `-0.0009 [-0.0048,+0.0028]` | `-0.0022 [-0.0073,+0.0026]` | `+0.0020 [-0.0028,+0.0071]` | `-0.0040 [-0.0149,+0.0060]` | `+0.0000` | `-0.0010` | `-0.0008` |
| `blend50_vm` | `DROP` | `-0.0035 [-0.0082,+0.0011]` | `-0.0054 [-0.0116,+0.0006]` | `+0.0006 [-0.0053,+0.0067]` | `-0.0100 [-0.0240,+0.0027]` | `+0.0000` | `-0.0022` | `-0.0044` |
| `replace_vm` (`w=1.0`) | `DROP` | `-0.0079 [-0.0138,-0.0023]` | `-0.0116 [-0.0195,-0.0039]` | `-0.0056 [-0.0135,+0.0020]` | `-0.0155 [-0.0321,-0.0006]` | `+0.0000` | `-0.0064` | `-0.0085` |

## Why It Failed

A Set-Transformer operating on **frozen pre-extracted per-spectrum DreaMS embeddings** (`ranker_v2_v2_A/B_best_ema`) cannot recover peak-level complementary cross-polarity fragmentation that was already compressed into each spectrum's 1024-d structure-aligned embedding (`Spearman r = 0.8609` with `ens4`). On top of frozen embeddings, adduct-weighted averaging is already near-optimal (`val_composite 0.8960` anchor vs `0.8949` best EMA), and replacing or blending the 4-checkpoint `ens4` (`A_ema + B_ema + sim67 + final30B`) with a 2-checkpoint Set-Transformer loses ensemble diversity (`-0.0116 np_cho`, `-0.0155 enveda_0_4` on `replace_vm`; `-0.0024 np_cho`, `-0.0040 enveda_0_4` on 5-fold OOF).
