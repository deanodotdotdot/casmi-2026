# Wave 18 Class 2A Experiment 4 (`w18-c2a-full16-w13c1`)

**Verdict: `KEEP` (Part A `multispec_pool_mode="lse_v1"` — opt-in profile `w18_c2a_full16_lse.json`) · Part B (`W13-C1 v2` inside `combiner_v2`): `DROP`**

## Executive Summary

This experiment investigated two production Class 2A hypotheses on the `0.494` stack (`w15_0492_anacross`, folds 0–4 only, zero CASMI files read):

1. **Part A (`KEEP`) — True `up_to_16` Multi-Spectrum Pooling (`multispec_pool_mode="lse_v1"`):**
   - Previous offline cubes (`dev04_cube`) only scored `up_to_3` spectra (`6,975` scans), leaving **`45.0%` of available `up_to_16` scans (`5,709` scans across 3,370 dev molecules; `46.1%` on Enveda, `65.0%` on Public NP, `39.7%` on TIMS Bench)** unmeasured, while live Kaggle test molecules have `1–16` spectra.
   - Re-scoring all 6 shipped neural channels (`ens4`, `GLACIER v2`, `FLARE v1`, `FLARE v2`, `W13-C1 v2`, and `F7-AnaCross`) per-scan on true `up_to_16_spectra.parquet` uncovered a clean, scale-invariant physical split:
     - **Cross-spectrum neural matchers** (`ens4`, `FLARE v1`, `FLARE v2`, `W13-C1 v2`, `F7-AnaCross`) suffer score dilution under linear `1/V` averaging when noisy alkali (`[M+Na]+`/`[M+K]+`), sparse, or extreme-CE scans dilute clean `[M+H]+`/`[M-H]-` views. Switching them to `formate_equal` adduct weights (unknown-adduct default `0.5` under `lse_v1`, leaving `"linear"` bit-exact at `1.0`) plus weighted LogSumExp pooling (`tau ≈ 1.1–1.5 × channel_std`: `ens4=0.10`, `FLARE v1=0.15`, `FLARE v2=0.10`, `F7-AnaCross=1.00`; `W13-C1 v2=formate_equal` linear) delivers large, consistent gains across every matcher with exact `P3 blind == 0.0`.
     - **Energy-conditioned forward simulator** (`GLACIER v2`) already excludes alkali adducts and explicitly simulates CE-matched spectra per scan; leaving `GLACIER v2` **unchanged (linear)** outperforms LSE (`-0.0199` Enveda if LSE is applied) and outperforms peak-count reweighting on `boardsim_ac` and `TIMS Bench`.
   - On the full `0.494` stack (`w15_0492_anacross`, `0%` prior shrinkage, `w >= 0`, exact `P3 blind == 0.0`, `stdR == 1.0` locked and raw live `stage.py`):
     - **`boardsim_ac dev_2_3` vs live `up_to_16` (`B1_up16_live`):** **`m7_probes = +0.003344 [+0.0024, +0.0044]`** (`0.495306 -> 0.498650`, `> 6.5σ`), **`m7_vs_B0_up3 = +0.002748 [+0.0010, +0.0045]`**, **`Class2A_coconut = +0.00473 [+0.0006, +0.0102]`**, **`Class2B_unannot = +0.00681 [+0.0011, +0.0156]`**, `Class1_twins = +0.00230`, `Class3A_1hop = +0.00000`, `Class3B_cluster = +0.00000`.
     - **Clean nested 5-fold OOF (`OOF_physics_v2`, `P1` selected 4/5 folds):** **`m7_probes = +0.002588 [+0.0017, +0.0035]`**, **`Class2A_coconut = +0.00388 [+0.0001, +0.0093]`**, **`Class2B_unannot = +0.00462 [+0.0002, +0.0111]`**.
     - **`dev04` (`noref`, raw live `stage.py` vs `B1_up16_live`):** `Enveda (168) = +0.007728 [-0.0000, +0.0179]` (`+0.012037` vs `up_to_3`), `TIMS Bench (17, zero-shot) = +0.029412 [+0.0000, +0.0882]`, `Public NP (844) = +0.002844 [-0.0003, +0.0062]` (`nolib = +0.003476 [+0.0001, +0.0070]`, `+0.018336` vs `up_to_3`), `GNPS (2,341) = -0.000426 [-0.0020, +0.0010]`, `dev_0_4 (3,370) = +0.000950` (`+0.005875` vs `up_to_3`), `dual_pol_imbalanced (403) = +0.009239 [+0.0027, +0.0163]` (CI-positive in `noref`, `twins`, and `nolib`; `+0.029536` vs `up_to_3`).
     - **`up_to_3` non-regression (`P8_up3_P1_check` vs `B0_up3_live`, `noref`):** strictly positive on every dataset (`Enveda +0.000132`, `TIMS Bench +0.029412`, `Public NP +0.000468`, `GNPS +0.000062`, `dev_0_4 +0.000315`).
     - **Full-stack `S0-2` exposure DiD (`S_sel`):** `train_mol = -0.1024 [-0.1217, -0.0829]`, `real_non_e180 = +0.0135 [-0.0230, +0.0437]` (clean, matching `B1_up16_live` `-0.1087 / +0.0067`).
2. **Part B (`DROP`) — Unlocking `W13-C1 v2` Inside `combiner_v2` With `flare_v1` Kept Intact:**
   - The `S0-2` rival-level exposure audit (`part_b_exposure_audit.json`) revealed severe training-molecule exposure bias in shipped `W13-C1 v2` (`w13c1_subformula_v2_last.pt`): on `S_sel`, `w13_ship_h2` has `train_mol = +0.5833 z`, `real_non_e180 = +0.6084 z`, and `w13_t07_h2` (`up_to_16`) reaches **`+0.6834 / +0.7084 z`** — exceeding `MA-1A`'s `+0.647 z` that caused the `-0.010` board regression in submission `59504391`. Even `h1_bce` exhibits `+0.2122/+0.4654 z` (shipped) and `+0.2747/+0.5780 z` (T07).
   - Every exposure-safe fixed-weight insertion (`w_w13 = 0.05..0.25`) regressed `TIMS Bench` (`-0.0098` to `-0.0686`) and `m7_probes` (`-0.0000` to `-0.0014`), while OOF-fitted weights (`w_w13 = 0.311, w_fl1 = 0.120`) spiked combined `real_non_e180` DiD to `+0.2741 z` and regressed `Enveda (-0.0030)`, `TIMS Bench (-0.0098)`, and `Public NP (-0.0026)`. Even combining `w_w13 = 0.10` with Part A (`AB_P2_plus_w13c1_w10`) spiked full-stack `real_non_e180` DiD to `+0.0918 z` and lost `Class2A_coconut` CI positivity. `W13-C1 v2` must remain at its safe external `w = 0.015` blend.

---

## 1. Live Multi-Spectrum Pooling Audit & `up_to_16` Data Provenance

### Shipped Live Pooling Rules (`w15_0492_anacross`, Before This Change)
| Channel | Code Path | Live Adduct Weights | Live Scan Aggregation | Blind Spot on `1–16` Scans |
|---|---|---|---|---|
| `ens4` (4 checkpoints) | `pipeline/isomer_rank/contrastive.py` + `scorers.py` | `formate_equal` (`[M+H]+/[M-H]-/[M+CH2O2-H]-=1.0`, `[M+NH4]+=0.4`, `[M-2H2O+H]+=0.3`, `[M+Na]+=0.2`, `[M+K]+=0.2`, `[M+Cl]-/[M-H2O+H]+/[M-H2O-H]-=0.2`) | Linear weighted mean | Extreme-CE / noisy scans dilute clean scans linearly |
| `GLACIER v2` | `pipeline/glacier/score.py` | Comparable adducts only (drops `[M+Na]+`/`[M+K]+`) | Linear uniform mean over CE-matched sims | Already CE-matched & alkali-filtered -> linear is optimal |
| `FLARE v1` | `pipeline/flare/scorer.py` | `legacy` (`[M+CH2O2-H]-=0.3`, `[M+Na]+=0.2`, `[M+K]+=0.2`) | Linear weighted mean | Downweights `[M+CH2O2-H]-` and dilutes clean scans linearly |
| `FLARE v2` | `pipeline/flare/scorer.py` | `formate_equal` (`flare_v2_adduct_weights="formate_equal"` in `0.494` profile) | Linear weighted mean | Already uses `formate_equal`, but still dilutes clean scans linearly under `1/V` mean |
| `W13-C1 v2` | `pipeline/subformula_ranker/scorer.py` | **None (uniform `1/V`)** | Linear uniform `1/V` mean | Gives `[M+Na]+`/`[M+K]+` equal weight to `[M+H]+`/`[M-H]-` |
| `F7-AnaCross` | `pipeline/orth_anacross/contexts.py` + `prod_scorer.py` | **None (uniform `1/V`)** | Linear uniform `1/V` mean | Gives `[M+Na]+`/`[M+K]+` & weak scans equal weight to clean scans |

Under `multispec_pool_mode="lse_v1"`, `FLARE v1` is unified to `formate_equal`, `W13-C1 v2` adopts `formate_equal` linear weighting, and `ens4` (`tau=0.10`), `FLARE v1` (`tau=0.15`), `FLARE v2` (`tau=0.10`), and `F7-AnaCross` (`tau=1.00`) use scale-matched adduct-weighted LSE across BOTH known and generated candidates (with unknown-adduct default `0.5` under `lse_v1`, leaving `"linear"` 100% bit-exact at `1.0`). `GLACIER v2` remains unchanged (linear).

### True `up_to_16` Dev04 Dataset Inventory (`pack_up16_inputs.py`, `casmi_files_read = 0`)
| Dataset (`is_dev04 == True`, folds 0–4) | Mols | `up_to_3` Scans | `up_to_16` Scans | Extra Scans | Dual-Pol Mols | Imbalanced (`n_pos != n_neg`) |
|---|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 168 | 423 (`2.52/mol`) | 785 (`4.67/mol`, max 13) | +362 (`46.1%`) | 85 | 50 |
| TIMS Bench plant standards* | 17 | 44 (`2.59/mol`) | 73 (`4.29/mol`, max 13) | +29 (`39.7%`) | 4 | 4 |
| Public natural products | 844 | 2,148 (`2.55/mol`) | 6,138 (`7.27/mol`, max 16) | +3,990 (`65.0%`) | 487 | 349 |
| GNPS timsTOF stress | 2,341 | 4,360 (`1.86/mol`) | 5,688 (`2.43/mol`, max 16) | +1,328 (`23.3%`) | 0 | 0 |
| **Total (`dev_0_4`)** | **3,370** | **6,975** | **12,684** | **+5,709 (`45.0%`)** | **576** | **403** |

*\*TIMS Bench raw audit: raw `up_to_16_spectra.parquet` had `73/73` `unknown_adduct` (`read_spectra` drops all `73` rows -> `0` kept). Scoring used the parity file `up_to_16_spectra__conditional_adducts.parquet` (`0` dropped). Of the `403` dual-polarity imbalanced molecules (`n_pos > 0 & n_neg > 0 & n_pos != n_neg`, the exact `dual_pol_imbalanced` evaluation slice in `eval_up16_physics_v2.py`), `314` have `>= 2:1` polarity ratio.*

---

## 2. Part B (`DROP`): Exposure Audit & `combiner_v2 + W13-C1 v2` (`flare_v1` Intact)

### Exact `S0-2` Rival-Level Exposure DiD (`did_vs_flare_v2_z`, `part_b_exposure_audit.json`)
Measured with the exact `w16_anacross_audit` `S0-2` matched-stratum methodology on `S_sel` (`2,339` mols, `203,256` rivals) and `S_conf` (`1,023` mols, `86,997` rivals):

| Signal | `S_sel` `train_mol` DiD [95% CI] | `S_sel` `real_non_e180` DiD [95% CI] | `S_conf` `train_mol` | `S_conf` `real_non_e180` |
|---|---:|---:|---:|---:|
| `ranker_ens4` | `-0.4469 [-0.4929, -0.4043]` | `-0.0841 [-0.1402, -0.0339]` | `-0.4398` | `-0.0687` |
| `glacier_v2` | `-0.0249 [-0.0710, +0.0224]` | `+0.0035 [-0.0598, +0.0601]` | `+0.0207` | `+0.0253` |
| `flare_v1` | `-0.0135 [-0.0226, -0.0043]` | `-0.0027 [-0.0217, +0.0148]` | `-0.0074` | `+0.0085` |
| `flare_v2` (reference) | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `sp_0492_exact` (shipped `cv2`) | `-0.1231 [-0.1427, -0.1046]` | `-0.0170 [-0.0533, +0.0135]` | `-0.1113` | `-0.0128` |
| **`w13_ship_h2`** | **`+0.5833 [+0.5276, +0.6391]`** | **`+0.6084 [+0.5117, +0.6992]`** | **`+0.5596`** | **`+0.5498`** |
| `w13_ship_h1` | `+0.2122 [+0.1512, +0.2722]` | `+0.4654 [+0.3879, +0.5416]` | `+0.2487` | `+0.4996` |
| **`w13_t07_h2` (`up_to_16`)** | **`+0.6834 [+0.6245, +0.7426]`** | **`+0.7084 [+0.6064, +0.8052]`** | **`+0.6544`** | **`+0.6608`** |
| `w13_t07_h1` (`up_to_16`) | `+0.2747 [+0.2153, +0.3335]` | `+0.5780 [+0.4984, +0.6575]` | `+0.3071` | `+0.5709` |

### Nested 5-Fold OOF & Fixed-Weight `combiner_v2 + W13-C1` vs `0.492` (`part_b_oof_and_boardsim.json`)
| Arm (`stdR == 1.0`, `0%` prior shrink) | `S_sel` `real_non_e180` DiD | Enveda | TIMS Bench | Public NP | GNPS | `dev_0_4` | `boardsim m7_probes` [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| `5ch_t07_fl12_h2` (`w_fl1=0.120, w_w13=0.311`) | **`+0.2741`** | `-0.0030` | `-0.0098` | `-0.0026` | `+0.0097` | `+0.0059` | `+0.0042 [+0.0019, +0.0064]` (exposure-inflated!) |
| `5ch_ship_fl12_h2` | **`+0.1694`** | `-0.0030` | `-0.0098` | `-0.0042` | `+0.0065` | `+0.0033` | `+0.0024 [+0.0002, +0.0046]` (exposure-inflated!) |
| `5ch_t07_keep_w05_h2` | `+0.0210` | `+0.0003` | `-0.0098` | `-0.0012` | `+0.0027` | `+0.0015` | `-0.0000 [-0.0008, +0.0006]` |
| `5ch_t07_keep_w10_h2` | `+0.0685` | `+0.0003` | `-0.0392` | `-0.0010` | `+0.0024` | `+0.0013` | `-0.0014 [-0.0027, -0.0001]` |
| `5ch_t07_keep_w15_h2` | `+0.1168` | `-0.0005` | `-0.0392` | `+0.0006` | `+0.0048` | `+0.0033` | `-0.0006 [-0.0028, +0.0015]` |
| `5ch_t07_keep_w25_h2` | `+0.2134` | `-0.0038` | `-0.0686` | `+0.0002` | `+0.0055` | `+0.0033` | `-0.0002 [-0.0027, +0.0023]` |

**Conclusion (Part B):** Unambiguously `DROP`. Because `W13-C1 v2` carries `+0.6084` to `+0.7084 z` `real_non_e180` exposure bias, any large weight inside `combiner_v2` harms zero-shot Enveda/TIMS Bench and inflates GNPS-exposed scores, while small fixed weights hurt both `TIMS Bench` and `boardsim_ac`.

---

## 3. Part A (`KEEP`): True `up_to_16` Per-Scan Scoring & Multi-Spectrum Pooling

### Colab Per-Scan Scoring Parity & GPU Accounting (`colab_score_up16.py`)
- **Per-scan parity on `up_to_3` slice vs `dev04_cube` (`334,208` rows):**
  - `ens4`: `r = 0.996193`, `MAE = 0.004045`
  - `GLACIER v2`: `r = 0.989536`, `MAE = 0.015449` (`330,408` finite rows)
  - `FLARE v1`: `r = 0.994084`, `MAE = 0.002536`
  - `FLARE v2`: `r = 0.994067`, `MAE = 0.002235`
  - `W13-C1 v2` vs T07 `up_to_16` cache: `h2 r = 0.999985`, `h1 r = 0.999965`
  - `F7-AnaCross`: `13,272` contexts / `1,227,990` units / `584,410` jobs (`bundle_digest = bc0f4d0a...`, `recon_digest = af160055...`), both seeds exact **`P3 blind_max_abs = 0.0`**, seed spread ratio `1.0074`.
- **Actual VM-hour Colab spend (session `-s w18-c2a-full16`, stopped immediately after download):**
  - Run 1 T4 (`Stages 1–3`: `ens4`, `FLARE v1+v2`, `W13-C1 v2`): `7,070 s` ≈ `2.59 CU`
  - Run 2 L4 (`Stage 4`: `GLACIER v2`, `batch_size=128`, `mol_chunk_size=1000`): `~1.90 hr` ≈ `5.19 CU`
  - Run 3 T4 (`Stage 5`: `F7-AnaCross` 2 seeds): `~40 min` ≈ `0.88 CU`
  - **Total actual VM-hours:** `~8.66 CU` (note: raw shared-account `colab_cu_ledger.jsonl` balance delta also reflects concurrent sibling A100/L4 swarm sessions running during the same window).

### Standalone Per-Channel `up_to_16` Ablations (`part_a_up16_pooling_eval.json`, `noref` MRR)
| Channel | Live `up_to_3` | Live `up_to_16` | `lse_v1` (`P1`) | `Δ(lse_v1 vs live up_to_16)` (Env / TB / PNP / GNPS / Dev / Imb) |
|---|---:|---:|---:|---|
| `ens4` (`fe_lse010`) | `0.4594 / 0.3753 / 0.3838 / 0.3365` | `0.4542 / 0.4199 / 0.4070 / 0.3387` | **`0.4807 / 0.4677 / 0.4160 / 0.3406`** | **`+0.0265 / +0.0479 / +0.0089 / +0.0019 / +0.0051 / +0.0266`** |
| `FLARE v1` (`fe_lse015`) | `0.3101 / 0.3774 / 0.3144 / 0.3564` | `0.3294 / 0.3759 / 0.3454 / 0.3570` | **`0.3359 / 0.3837 / 0.3458 / 0.3574`** | **`+0.0065 / +0.0078 / +0.0004 / +0.0004 / +0.0007 / +0.0051`** |
| `FLARE v2` (`fe_lse010`) | `0.3267 / 0.3124 / 0.3268 / 0.3515` | `0.3496 / 0.2816 / 0.3543 / 0.3545` | **`0.3575 / 0.2816 / 0.3576 / 0.3550`** | **`+0.0079 / +0.0000 / +0.0032 / +0.0005 / +0.0015 / +0.0088`** |
| `W13-C1 v2 h2` (`fe`) | `0.3346 / 0.3074 / 0.2855 / 0.3530` | `0.3466 / 0.2456 / 0.3025 / 0.3576` | **`0.3514 / 0.2467 / 0.3107 / 0.3609`** | **`+0.0048 / +0.0012 / +0.0082 / +0.0033 / +0.0046 / +0.0210`** |
| `F7-AnaCross` (`fe_lse100`) | `0.4116 / 0.3243 / 0.3929 / 0.4167` | `0.4050 / 0.2837 / 0.4007 / 0.4190` | **`0.4178 / 0.3220 / 0.4203 / 0.4223`** | **`+0.0128 / +0.0383 / +0.0195 / +0.0033 / +0.0080 / +0.0435`** |
| `GLACIER v2` (`unif`, unchanged) | `0.5270 / 0.2970 / 0.4732 / 0.4826` | **`0.5712 / 0.2964 / 0.5150 / 0.4826`** | **`0.5712 / 0.2964 / 0.5150 / 0.4826`** | `0.0000` (already `+0.0442 / +0.0418` from `up_to_3 -> up_to_16`; `LSE010` hurts Enveda `-0.0199`) |

*Note on polarity-50/50 weighting (`up16_pol50_fe`): equalizing polarity sums hurt `ens4`, `FLARE v1/v2`, and `GLACIER v2` because a single weak `[M-H]-` scan gets upweighted `7×` against 7 clean `[M+H]+` scans. Weighted LSE solves the polarity-imbalance problem organically: a clean `[M-H]-` scan with high score contributes strongly (`imb +0.0092` full-stack, CI-positive in all 3 modes), while a noisy `[M-H]-` scan never drowns clean `[M+H]+` scans.*

### Full-Stack `0.494` (`w15_0492_anacross`) Results (`part_a_physics_v2_eval.json`)

#### Coupled `boardsim_ac dev_2_3` vs `B1_up16_live` (and `B0_up3_live`)
| Arm | `m7_probes` vs `B1` [95% CI] | `m7_probes` vs `B0_up3` [95% CI] | `m6_sub1` | `Class2A_coconut` [95% CI] | `Class2B_unannot` [95% CI] | `Class1` | `Class3A` | `Class3B` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`P1_lse_matchers_g2unif` (`lse_v1`, 4/5 OOF folds)** | **`+0.003344 [+0.0024, +0.0044]`** | **`+0.002748 [+0.0010, +0.0045]`** | **`+0.002482`** | **`+0.00473 [+0.0006, +0.0102]`** | **`+0.00681 [+0.0011, +0.0156]`** | `+0.00230` | `+0.00000` | `+0.00000` |
| `OOF_physics_v2` (nested 5-fold OOF) | **`+0.002588 [+0.0017, +0.0035]`** | **`+0.001992 [+0.0003, +0.0037]`** | `+0.001965` | **`+0.00388 [+0.0001, +0.0093]`** | **`+0.00462 [+0.0002, +0.0111]`** | `+0.00230` | `-0.00020` | `-0.00024` |
| `P2_lse_matchers_g2peak` | `+0.002386 [+0.0015, +0.0033]` | `+0.001791 [+0.0001, +0.0035]` | `+0.001734` | `+0.00396 [+0.0002, +0.0093]` | `+0.00360 [-0.0013, +0.0100]` | `+0.00228` | `-0.00039` | `-0.00065` |
| `P5_anacross_lse100_only` | `+0.000299 [+0.0000, +0.0007]` | `-0.000297 [-0.0017, +0.0010]` | `+0.000207` | `+0.00030 [-0.0003, +0.0011]` | `+0.00115 [-0.0003, +0.0022]` | `+0.00001` | `+0.00000` | `+0.00000` |
| `P6_cv2_lse_only` | `+0.003082 [+0.0021, +0.0041]` | `+0.002486 [+0.0008, +0.0042]` | `+0.002220` | `+0.00485 [+0.0007, +0.0103]` | `+0.00467 [-0.0004, +0.0125]` | `+0.00230` | `+0.00000` | `+0.00000` |
| `P7_g2peak_only` | `+0.000434 [+0.0001, +0.0008]` | `-0.000162 [-0.0015, +0.0011]` | `+0.000386` | `+0.00093 [-0.0001, +0.0025]` | `-0.00021 [-0.0043, +0.0038]` | `+0.00100` | `-0.00019` | `-0.00024` |
| `AB_P2_plus_w13c1_w10` (`DROP`, DiD `+0.0918`) | `+0.003721 [+0.0023, +0.0052]` | `+0.003125 [+0.0011, +0.0051]` | `+0.002730` | `+0.00515 [-0.0020, +0.0130]` | `+0.00898 [+0.0019, +0.0185]` | `+0.00252` | `-0.00092` | `+0.00014` |

#### `dev04` Unrounded MRR Deltas for `P1_lse_matchers_g2unif` (`cv2_raw_stdR = 0.994101`, `w13_stdR = 1.0`, `ana_stdR = 1.0`)
| Comparison / Mode | Enveda (168) [95% CI] | TIMS Bench (17) [95% CI] | Public NP (844) [95% CI] | GNPS (2,341) [95% CI] | `dev_0_4` (3,370) | `dual_pol_imb` (403) [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Raw live `stage.py` vs `B1_up16_live` (`noref`) | **`+0.007728 [-0.0000, +0.0179]`** (`0.8496 -> 0.8573`) | **`+0.029412 [+0.0000, +0.0882]`** (`0.8824 -> 0.9118`) | `+0.002844 [-0.0003, +0.0062]` (`0.7026 -> 0.7054`) | `-0.000426 [-0.0020, +0.0010]` (`0.6296 -> 0.6292`) | `+0.000950` (`0.6601 -> 0.6611`) | **`+0.009239 [+0.0027, +0.0163]`** |
| Exact `stdR == 1.0` locked vs `B1_up16_live` (`noref`) | `+0.004752 [-0.0000, +0.0125]` | **`+0.029412 [+0.0000, +0.0882]`** | `+0.002815 [-0.0003, +0.0062]` | `-0.000128 [-0.0017, +0.0014]` | `+0.001001` | **`+0.009239 [+0.0027, +0.0163]`** |
| Raw live `stage.py` vs `B1_up16_live` (`twins`) | `+0.007728 [-0.0000, +0.0179]` | `+0.000000 [+0.0000, +0.0000]` | `+0.002382 [-0.0006, +0.0057]` | `-0.000165 [-0.0016, +0.0011]` | `+0.000868` | **`+0.007986 [+0.0015, +0.0149]`** |
| Raw live `stage.py` vs `B1_up16_live` (`nolib`) | `+0.007728 [-0.0000, +0.0179]` | `+0.029412 [+0.0000, +0.0882]` | **`+0.003476 [+0.0001, +0.0070]`** | `-0.000785 [-0.0025, +0.0007]` | `+0.000859` | **`+0.010562 [+0.0037, +0.0181]`** |
| Raw live `stage.py` vs `B0_up3_live` (`noref`) | **`+0.012037 [+0.0021, +0.0258]`** | **`+0.029412 [+0.0000, +0.0882]`** | **`+0.018336 [+0.0108, +0.0265]`** | `+0.000769 [-0.0013, +0.0029]` | **`+0.005875`** | **`+0.029536 [+0.0164, +0.0440]`** |
| `up_to_3` non-regression (`P8` vs `B0_up3_live`, `noref`) | `+0.000132` | **`+0.029412`** | `+0.000468` | `+0.000062` | `+0.000315` | `+0.002894` |

Both components of `P1` combine **additively**: `P5_anacross_lse100_only` contributes `+0.000299` on `m7_probes` vs `B1_up16_live` (`-0.000297` vs `B0_up3_live`), `P6_cv2_lse_only` contributes `+0.003082` vs `B1_up16_live` (`+0.002486` vs `B0_up3_live`), and their sum (`+0.003381`) closely matches combined `P1` (`+0.003344`).

---

## 4. Production Wiring, Unit Tests & Live Smoke Verification

- **Config & Profile (Default-OFF `"linear"`, Opt-in `"lse_v1"`):**
  - Declared `multispec_pool_mode` (`choices=("linear", "lse_v1")`, default `"linear"`) once in `pipeline/config.py` (`OPTION_SPECS`, 996 lines `< 1000`) and mirrored `MULTISPEC_POOL_MODE = "linear"` in `pipeline/deploy/notebook.py`.
  - Added opt-in profile `pipeline/profiles/w18_c2a_full16_lse.json` (identical to `w15_0492_anacross.json` plus `"multispec_pool_mode": "lse_v1"`).
  - **`pipeline/isomer_rank/stage.py` is 100% untouched** (`git diff main -- pipeline/isomer_rank/stage.py == ""`).
- **Centralized Parameters & Known + Generated Candidate Parity (all opt-in, bit-exact OFF):**
  - `pipeline/isomer_rank/contrastive.py`: single source of truth `LSE_V1_TAUS` (`ens4=0.10`, `flare_v1=0.15`, `flare_v2=0.10`, `anacross=1.0`), `LSE_V1_ADDUCT_WEIGHTS="formate_equal"`, `LSE_V1_UNKNOWN_ADDUCT_WEIGHT=0.5` (matching `eval_up16_physics_v2.py`; `"linear"` keeps `DEFAULT_ADDUCT_WEIGHT=1.0` bit-exact), `lse_v1_params(mode)`, NaN-safe/overflow-proof/exact-zero-preserving `weighted_lse(sims, w, tau)`, and optional `lse_tau` / `default_adduct_weight` on `cosines` / `cosines_of_several`.
  - `pipeline/isomer_rank/scorers.py`: forwards `lse_tau` and `default_adduct_weight` (with fail-closed refusal against precomputed linear cosine caches).
  - `pipeline/flare/scorer.py`: optional `lse_tau` / `lse_taus` with `unknown_adduct_weight=0.5` under LSE (`1.0` under linear), cache-key isolation (`extra_sig["lse_tau"]` + `extra_sig["unknown_adduct_weight"]`, bit-exact OFF key), and metadata logging.
  - `pipeline/isomer_rank/fusion.py`: routes `lse_v1_params` to `ens4`, `FLARE v1/v2`, `W13-C1 v2`, and stores `s["_multispec_pool_mode"]`.
  - `pipeline/subformula_ranker/scorer.py`: optional `adduct_weights_table` + `unknown_adduct_weight` (`formate_equal` / `0.5` under `lse_v1`).
  - `pipeline/orth_anacross/contexts.py` & `prod_scorer.py`: `lse_v1_params`-driven `formate_equal` (`unknown=0.5`) + `LSE(tau=1.0)`, exact `P3 blind == 0.0`.
  - **All generated-candidate / deep-reach scoring paths wired identically to known candidates:** `pipeline/isomer_rank/virtual_np_stage.py` (`_score_virtual_candidates_runtime` multi-ckpt & single-ckpt `contrastive` + `FLARE v1/v2`, plus `score_virtual_candidates_live`), `pipeline/isomer_rank/deep_reach_stage.py` (`prefilter_regio_with_ens4`, `_apply_predicted_parent_fallback` FLARE v2, and forwarding to `deep_reach_wide`), `pipeline/isomer_rank/deep_reach_wide.py` (`score_pairs_ens4`, `score_pairs_flare2`, `prefilter_wide_stage1`), `pipeline/isomer_rank/regio_stage.py` (`_score_novel_ranker`, `_score_novel_flare`), `pipeline/isomer_rank/colab_batch_score.py`, `pipeline/seed_edit_gen/ens4.py`, and `pipeline/c3_placer/live_stage.py` (`score_w13c1_rows`).
- **Live End-to-End `stage.py` OFF-Parity & Smoke (`live_smoke_parity.json`):**
  - 2 TIMS Bench molecules (`ev-156f401aeb18ee7f`, `ev-24df19549f14a8ca`; 6 scans across `[M-H]-` (2), `[M+Na]+` (2), `[M+H]+` (2); Condition `A_noref`).
  - **OFF Parity (`main` vs branch on `w15_0492_anacross`):** **`off_parity_all_bit_exact = true`** (`max_abs_diff == 0.0` across all `200` ranked rows and all 11 columns: `rank`, `score`, `prior`, `formula`, `spectral`, `fragment`, `analogue`, `library_cosine`, `promoted`, `source`, `simulated`).
  - **Live ON (`w18_c2a_full16_lse`):** moves `spectral` (`max_abs = 1.2246`, `score max_abs = 1.0800`) with exact `0.0` diff on `prior`, `formula`, `simulated` (`GLACIER v2`), and `library_cosine`, `stdR = 1.000000` (`W13-C1`) and `1.000000` (`F7-AnaCross`), and both molecules ranked `#1` (`MRR = 1.0`, `Hit@1 = 1.0`). `deep_reach` ran end-to-end (`stage1_mode=flare_v2`): Stage-1 pre-filtered `19` -> `20` regio candidates (`27` -> `28` merged/scored, `7` admitted), with generated rows moving on `spectral` (`shared_generated_spectral_max_abs_diff = 0.6787`) while `main` OFF vs branch OFF stays 100% bit-exact (`0.0` across all `200` known + generated rows, `promoted_mismatches = 0`).
- **Unit & Invariant Tests:**
  - `pipeline/tests/test_w18_c2a_full16_pooling.py` covers `LSE_V1_TAUS`/`lse_v1_params`, LSE math invariants, unknown-adduct `0.5` vs `1.0` parity across `contrastive`/`FLARE`/`W13-C1`/`F7-AnaCross`, known-vs-generated candidate parity across `fusion`, `virtual_np_stage`, `deep_reach_stage`, `deep_reach_wide`, and `regio_stage`, fail-closed cosine-cache refusal, and default-OFF across every existing profile.

---

## 5. Proposed Integrator Updates (Not Edited Here)

Per `AGENTS.md`, `pipeline/CURRENT.md`, `pipeline/HISTORY.md`, and `pipeline/deploy/SUBMISSIONS.md` are owned by the integrator. After reviewer `PASS` and merge into `main`:
- Add an entry in `HISTORY.md` recording `w18_c2a_full16_w13c1` (`KEEP` Part A `multispec_pool_mode="lse_v1"`, `DROP` Part B `W13-C1 v2` in `combiner_v2`) and note opt-in profile `w18_c2a_full16_lse.json` (plus composability with `w16_sub2_w1a_search` / `w17_sub_*` profiles via `--set multispec_pool_mode=lse_v1`).

## 6. Artifact Index

- `run_part_b_exposure_audit.py` -> `part_b_exposure_audit.json`
- `run_part_b_oof_and_boardsim.py` -> `part_b_oof_and_boardsim.json`
- `pack_up16_inputs.py`, `colab_score_up16.py`, `launch_colab_up16.sh`
- `eval_up16_pooling.py` -> `part_a_up16_pooling_eval.json`
- `eval_up16_physics_v2.py` -> `part_a_physics_v2_eval.json`
- `render_readme.py` -> `README.md` (programmatic zero-drift generator & `--check` verifier)
- `live_smoke_parity.json`
- `summary.json`
