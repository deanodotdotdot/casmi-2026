# Wave 4-A: Unsupervised Masked-Peak & Multi-Spectrum Test-Batch Adaptation (`TTT-MSMS` Style) on `ens4_AB_ema`

**Verdict: `INCONCLUSIVE` (NOT KEPT)** — `0 CU` CPU study (`0` CASMI reads, strictly zero-label, zero-candidate, zero-simulator, strictly one dataset batch at a time).

Although Signal 2 (Masked-Peak InfoNCE TTT with L2 weight + embedding anchors on top-3 LayerNorms) cleared our Enveda + TIMS Bench standalone pilot gate (`+0.0110` on `enveda_0_4`, `+0.0484` on `timsbench` in pure standalone `ens4_AB_ema` `zscore_mean` MRR@25), full 4-dataset `dev04_cube` evaluation under official `judge.py cube --tier dev04 --baseline wave_d_s4_t1a` (`noref`, `twins`, `nolib`, `0%` shrinkage) returned **`INCONCLUSIVE` across all 4 evaluated variants** (`np_0_4` `-0.0003 [-0.0015, +0.0005]`, `enveda_0_4` `-0.0028 [-0.0089, +0.0006]`, `timsbench` `+0.0000`, `np_cho` `+0.0002 [-0.0001, +0.0008]`), far below the Track 3 `+0.010 np_cho` non-GPU gate.

## Method & Zero-Label Contract (`pipeline/isomer_rank/batch_ttt.py`)

- **Strict isolation:** Adapts lightweight spectrum-tower parameters (`LayerNorm` scales/biases across all 7 layers or top-3 layers, or rank-4 LoRA on top-3 FFN `out_proj`) on a **single evaluation batch's unlabelled query MS2 spectra** ONLY. Never pools across datasets, never reads candidate structures, labels, libraries, or simulator outputs, and never touches `CASMI 2022 transfer` or `CASMI 2017`.
- **Frozen molecule tower:** `structure_encoder` (`FingerprintEncoder`) is 100% frozen (verified by identical `structure_digest()` before and after every run across all 4 `ens4_AB_ema` checkpoints: `ranker_v2_v2_A_best_ema.pt`, `ranker_v2_v2_B_best_ema.pt`, `sim67.pt`, `final30B.pt`).
- **Exact `steps=0` parity:** Verified across all `396,292` `dev04_cube` rows (`max_abs_diff = 3.451e-07` vs `channels/ranker_ens4.parquet:cos_ens4_zscore_mean`, `judge.py cube` exact `+0.0000 [+0.0000, +0.0000]` across all slices).
- **Exact frozen-frontend precomputation:** Because `ff_fourier`, `ff_peak`, and `ConditionTokens` are frozen and process peak rows independently, masking fragment peaks to `(0, 0)` is bit-for-bit equivalent (`max_abs_diff < 1e-5`, unit-tested) to replacing masked rows in the precomputed front-end tensor with `(x_pad, sum_pad)` and setting `mask = True`.
- **Self-supervised objectives tested:**
  - **Signal 1 (`multi_infonce` / `multi_cos_anchor`):** Pulls embeddings of different spectra belonging to the SAME unknown test molecule (`20/40/60 eV`, `[M+H]+` / `[M-H]-` / `[M+HCOO]-`) closer while contrasting against different test molecules in the batch.
  - **Signal 2 (`mask_infonce` / `mask_cos_anchor`):** Randomly drops `15%–25%` of non-precursor fragment peaks (preserving row 0 precursor and `>= 2` peaks) and applies InfoNCE pulling masked views toward clean views against other test molecules.
  - **Signal 1+2 (`multi_and_mask`):** Combined Multi-Spectrum + Masked-Peak InfoNCE.
  - **Geometry anchors:** L2 weight anchor `l2_anchor * ||theta - theta_0||^2` + embedding cosine anchor `emb_anchor * E[1 - cos(z, z_0)]` to pin adapted embeddings to the frozen molecule tower's coordinate frame.

## 0-CU CPU Pilot Results (`pilot_results.json`, 16 Variants, `ens4_AB_ema` `zscore_mean` Standalone MRR@25)

Baseline (`steps=0`): `enveda_0_4` (`N=168`) = `0.4593` (`Hit@1=0.2798`, `Hit@25=0.9167`); `timsbench` (`N=17`) = `0.3918` (`Hit@1=0.2353`, `Hit@25=0.8824`).

| Variant | `Enveda MRR` | `dEnv` | `TIMS MRR` | `dTIMS` | `relL2` | `cos0` | `same0->1` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S1_multi_ln_lr1e3_s10` | 0.4565 | -0.0028 | 0.4575 | +0.0657 | 0.0063 | 0.9969 | `0.651->0.668` |
| `S1_multi_ln_lr1e3_s10__b05` | 0.4650 | +0.0057 | 0.4339 | +0.0420 | 0.0063 | 0.9969 | `0.651->0.668` |
| `S1_multi_ln_lr3e3_s15` | 0.4336 | -0.0257 | 0.4324 | +0.0406 | 0.0241 | 0.9625 | `0.651->0.723` |
| `S1_multi_cos_lntop3_lr2e3` | 0.4498 | -0.0095 | 0.4022 | +0.0104 | 0.0192 | 0.9970 | `0.651->0.670` |
| **`S2_mask15_lntop3_lr1e3`** | **0.4703** | **+0.0110** | **0.4402** | **+0.0484** | 0.0055 | 0.9998 | `0.651->0.648` |
| `S2_mask15_lntop3_lr1e3__b05` | 0.4650 | +0.0057 | 0.3916 | -0.0002 | 0.0055 | 0.9998 | `0.651->0.648` |
| **`S2_mask25_ln_lr2e3_s10`** | **0.4710** | **+0.0117** | **0.3986** | **+0.0068** | 0.0103 | 0.9950 | `0.651->0.635` |
| `S2_mask25_ln_lr2e3_s10__b05` | 0.4642 | +0.0049 | 0.4107 | +0.0189 | 0.0103 | 0.9950 | `0.651->0.635` |
| `S2_mask15_cos_lntop3_lr2e3` | 0.4529 | -0.0064 | 0.4028 | +0.0110 | 0.0108 | 0.9994 | `0.651->0.653` |
| `S12_both_ln_lr1e3_s10` | 0.4586 | -0.0007 | 0.4542 | +0.0624 | 0.0062 | 0.9970 | `0.651->0.667` |
| `S12_both_ln_lr1e3_s10__b05` | 0.4650 | +0.0057 | 0.4288 | +0.0369 | 0.0062 | 0.9970 | `0.651->0.667` |
| `S12_both_lora_lr2e3_s15` | 0.4582 | -0.0011 | 0.4322 | +0.0404 | 1.3520 | 0.9702 | `0.651->0.668` |

Key pilot observations:
1. Signal 1 (`multi_infonce`) hurt `enveda_0_4` (`-0.0028` at `lr=1e-3`, `-0.0257` at `lr=3e-3`) because collapsing cross-polarity/cross-CE embeddings (`same0->1: 0.651->0.723`) erodes adduct-specific structural cues relative to the frozen structure tower.
2. Signal 2 (`mask_infonce`) cleared the pilot gate (`+0.0110` Enveda & `+0.0484` TIMS Bench for `S2_mask15_lntop3_lr1e3`; `+0.0117` Enveda & `+0.0068` TIMS Bench for `S2_mask25_ln_lr2e3_s10`), whereas removing InfoNCE negatives (`S2_mask15_cos_lntop3_lr2e3`) dropped `-0.0064` on Enveda.

## Full 4-Dataset `dev04` Standalone & Official `judge.py cube --tier dev04 --baseline wave_d_s4_t1a` Results

Evaluated strictly one dataset batch at a time (`enveda_natural_products`, `timsbench_plant_standards`, `public_natural_products`, `gnps_timstof_stress`) with `0%` combiner shrinkage (`dev04_eval_summary.json`, `judge_cube_dev04.json`):

### Standalone `ens4_AB_ema` `zscore_mean` MRR@25 (Pure Spectral, No Priors/Library)

| Variant | `enveda_0_4` (168) | `timsbench` (17) | `public_np` (844) | `gnps_0_4` (2,341) |
|---|---:|---:|---:|---:|
| `baseline_s0` | 0.4593 | 0.3918 | 0.3883 | 0.3389 |
| `S2_mask15_lntop3_lr1e3` | 0.4703 (`+0.0110`) | 0.4402 (`+0.0484`) | 0.3876 (`-0.0007`) | 0.3388 (`-0.0001`) |
| `S2_mask15_lntop3_lr1e3__b05` | 0.4650 (`+0.0057`) | 0.3916 (`-0.0002`) | 0.3891 (`+0.0008`) | 0.3394 (`+0.0005`) |
| `S2_mask25_ln_lr2e3_s10` | 0.4710 (`+0.0117`) | 0.3986 (`+0.0068`) | 0.3786 (`-0.0097`) | 0.3304 (`-0.0085`) |
| `S2_mask25_ln_lr2e3_s10__b05` | 0.4642 (`+0.0049`) | 0.4107 (`+0.0189`) | 0.3858 (`-0.0025`) | 0.3343 (`-0.0046`) |

### Official `judge.py cube --tier dev04 --baseline wave_d_s4_t1a` (`noref` / `twins` / `nolib`)

| Variant | Mode | Verdict | `np_0_4` | `enveda_0_4` | `timsbench` | `np_cho` | `np_chno` | `gnps_0_4` | `dev_pubchem_only` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`S2_mask15_lntop3_lr1e3`** (`judge_cube_dev04.json`) | `noref` | `INCONCLUSIVE` | -0.0003 `[-0.0015,+0.0005]` | -0.0028 `[-0.0089,+0.0006]` | +0.0000 `[+0.0000,+0.0000]` | +0.0002 `[-0.0001,+0.0008]` | -0.0018 `[-0.0054,+0.0000]` | -0.0001 `[-0.0008,+0.0005]` | -0.0012 `[-0.0037,+0.0003]` |
| `S2_mask15_lntop3_lr1e3` | `twins` | `INCONCLUSIVE` | +0.0000 `[-0.0001,+0.0002]` | +0.0002 `[+0.0000,+0.0006]` | +0.0000 `[+0.0000,+0.0000]` | +0.0000 `[-0.0001,+0.0002]` | +0.0000 `[+0.0000,+0.0000]` | -0.0002 `[-0.0008,+0.0005]` | -0.0013 `[-0.0037,+0.0000]` |
| `S2_mask15_lntop3_lr1e3` | `nolib` | `INCONCLUSIVE` | -0.0003 `[-0.0015,+0.0005]` | -0.0028 `[-0.0089,+0.0006]` | +0.0000 `[+0.0000,+0.0000]` | +0.0002 `[-0.0002,+0.0008]` | -0.0018 `[-0.0054,+0.0000]` | +0.0000 `[-0.0007,+0.0009]` | -0.0012 `[-0.0037,+0.0003]` |
| `S2_mask15_lntop3_lr1e3__b05` | `noref` | `INCONCLUSIVE` | -0.0003 `[-0.0015,+0.0005]` | -0.0028 `[-0.0089,+0.0006]` | +0.0000 `[+0.0000,+0.0000]` | +0.0003 `[-0.0001,+0.0008]` | -0.0018 `[-0.0054,+0.0000]` | -0.0000 `[-0.0007,+0.0006]` | -0.0012 `[-0.0037,+0.0003]` |
| `S2_mask25_ln_lr2e3_s10` | `noref` | `INCONCLUSIVE` | -0.0004 `[-0.0037,+0.0030]` | -0.0041 `[-0.0115,+0.0002]` | +0.0000 `[+0.0000,+0.0000]` | -0.0004 `[-0.0049,+0.0038]` | -0.0002 `[-0.0055,+0.0050]` | -0.0012 `[-0.0028,+0.0003]` | -0.0003 `[-0.0045,+0.0039]` |
| `S2_mask25_ln_lr2e3_s10__b05` | `noref` | `INCONCLUSIVE` | -0.0007 `[-0.0031,+0.0015]` | -0.0028 `[-0.0089,+0.0006]` | +0.0000 `[+0.0000,+0.0000]` | -0.0004 `[-0.0035,+0.0025]` | -0.0016 `[-0.0054,+0.0005]` | -0.0010 `[-0.0021,+0.0000]` | -0.0016 `[-0.0049,+0.0009]` |

## Kaggle `2× T4` Runtime Projection & Diagnosis

- **Per-batch runtime:** On a 400-molecule (~1,000-spectrum) `test.parquet` batch, 10 steps (`batch_size=32`, top-3 LayerNorms) + 1 re-encode pass across 4 `ens4_AB_ema` checkpoints took `~238s` on 1 CPU thread (`enveda` 432 spectra) -> projected **`~15–25s` total on Kaggle `2× T4`**.
- **Why it did not transfer to `wave_d_s4_t1a`:**
  1. Small perturbations (`S2_mask15_lntop3_lr1e3`, `rel_l2 = 0.0055`, `cos0 = 0.9998`) broke a few low-margin ties in standalone `ens4_AB_ema` on Enveda/TIMS Bench (`+0.0110`/`+0.0484`), but were flat on `public_np` (`-0.0007`) and `gnps_0_4` (`-0.0001`), and disappeared inside the full 4-channel `wave_d_s4_t1a` stack (`np_0_4` `-0.0003`, `enveda_0_4` `-0.0028`, `np_cho` `+0.0002`).
  2. Stronger unsupervised adaptation (`rel_l2 >= 0.01`, `cos0 <= 0.995`) steadily degraded alignment between the adapted spectrum tower and the frozen `FingerprintEncoder` (`public_np` `-0.0097`, `gnps_0_4` `-0.0085`, `enveda_0_4` `-0.0041` noref / `-0.0061` nolib).
- **Decision:** **DO NOT KEEP (`INCONCLUSIVE`).** Do not integrate unsupervised spectrum-tower TTT into `wave_d_s4_t1a` or allocate Colab GPU compute to it.
