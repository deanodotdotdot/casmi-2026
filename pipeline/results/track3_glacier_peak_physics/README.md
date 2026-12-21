# Wave 1 Exp 3 (`t3-peak-physics`): Peak-Level Spectral Physics on GLACIER v2

- **Branch:** `exp-w1-t3-peak-physics`
- **Track:** Track 3 (0-CU non-GPU peak-level spectral evidence targeting the CHO gap on `wave_d_s4_t1a`)
- **Baseline:** Frozen `wave_d_s4_t1a` on `dev04_cube` (`np_0_4 noref = 0.7025`, `np_cho = 0.6322`, `np_chno = 0.8692`, `enveda_0_4 = 0.8353`, `timsbench = 0.9118`, `dev_pubchem_only = 0.7009`)
- **Verdict:** **NOT KEPT / `INCONCLUSIVE`** on official [`judge_cube_dev04.json`](judge_cube_dev04.json) (`noref np_cho = -0.0002 [-0.0072, +0.0066]`, `np_0_4 = +0.0006 [-0.0046, +0.0059]`, `enveda_0_4 = -0.0036 [-0.0146, +0.0066]`, `timsbench = -0.0392 [-0.1176, +0.0000]`). Even the **in-sample oracle ceiling** across all 43 peak-level features on `nolib np_cho` is only **`+0.0066`**, below the **`+0.010`** Track 3 Non-GPU Gate.

## 1. Hypothesis & Experimental Protocol

`GLACIER v2` (`s3_arm3_v2.pt` positive + `s3_neg_v2.pt` negative) simulates full `(m/z, intensity)` MS/MS spectra and collapses each candidate comparison into a single scalar `g2_hybrid = 0.5 * cos + 0.5 * ent`. We tested whether extracting 4 families of genuinely new peak-level spectral evidence directly from `GLACIER v2` simulated spectra (43 new features total in [`pipeline/isomer_rank/glacier_peak_physics.py`](../../isomer_rank/glacier_peak_physics.py)) closes the CHO isomer gap (`np_cho >= +0.010` with 95% CI > 0, `np_chno >= -0.005`, zero fall on `enveda_0_4` or `timsbench`) at zero extra GPU inference cost on Kaggle:

1. **Stein-Scott mass-weighted cosine & entropy (`m/z^p * I^q`) + high-m/z scaffold sub-spectrum** (`p in {0.5, 1.0, 1.5, 2.0}`, `q in {0.25, 0.5, 0.6, 1.0}`, `mz >= 0.40 * precursor_mz`, `mz >= 150 Da`).
2. **Cross-adduct neutral-loss / shifted-peak matching** (modified cosine & entropy with `delta_m = q_prec - sim_prec` for `[M+NH4]+` `+17.0265 Da`, `[M-H2O+H]+` `-18.0106 Da`, `[M-2H2O+H]+` `-36.0211 Da` vs `[M+H]+` simulations).
3. **Zero-parameter IDF-weighted peak similarity & Top-K same-formula Differential Peak Duel** (`pipeline/isomer_rank/diff_duel.py`) across `K=25` and `K=10` finalists (`idf_ent_logdf`, `idf_ent_invmean`, `idf_cos_invmean`, `-idf_miss_invmean`, `duel_sf_net_margin`, `duel_sf_norm_margin`, `duel_sf_win_rate`, `ss_idf_ent_invmean`).
4. **Peak-intensity log-ratio, `log1p` cosine, coverage-weighted Spearman rank correlation, top-10 major-peak hybrid, and multi-energy/multi-polarity consistency** (`hyb_min`, `hyb_geom`, `hyb_ent_weighted`, `ss_hyb_p10_geom`, `ss_hyb_p10_min`).

### Data Coverage & Parity Verification
- Note on shared stores: `INPUTS/glacier_v2/simulations_{pos,neg}` currently holds only `track2b_regio_v2` LAO regioisomer simulations (`0/171` Enveda molecules with >=90% shortlist coverage), because the original `s3_arm3_v2_from_s3v1_dev` / `s3_neg_v2_from_v1_dev` worktree stores were removed during worktree cleanup.
- We simulated all missing `np_0_4` Top-25 candidates (`16,786` positive + `14,939` negative unique SMILES, `58,899` spectrum jobs) locally on 7 CPU cores (`0 CU`, ~9 min total, cached strictly inside this worktree's `build/glacier_v2_cache/`), covering all `1,012` `np_0_4` molecules with comparable GLACIER v2 spectra (`25,279` Top-25 rows).
- **Exact parity vs `dev04_cube/channels/glacier_v2.parquet` (`25,274` rows):** Pearson `r = 0.9999931`, median `|diff| = 5.97e-08`, p95 `|diff| = 8.59e-04`.
- **Hard invariants enforced (verified in [`pipeline/tests/test_glacier_peak_physics.py`](../../tests/test_glacier_peak_physics.py)):**
  - Strict CASMI lock (`dev04_cube` only; 0 CASMI reads).
  - Strict 5-fold OOF CV on `np_0_4` only (GNPS never used for fitting).
  - Gate 5: `weight >= 0` on every positive similarity feature.
  - Exact `0.0%` spectral-to-prior variance shrinkage on every training fold (`|OOF shrinkage| <= 0.12%` on top features), with global scalar variance matching only (zero per-query z-scoring). Frozen `combiner_v2`, frozen priors, frozen `frag/loss/ana`, frozen `lib_t1a`.

## 2. Standalone CHO Discrimination & Correlation with `g2_hybrid` (`np_0_4`, `nolib` Top-25, Tie-Shuffled)

Reference: `wave_d_s4_t1a` (`nolib` Top-25) = `np_0_4 0.7596`, `np_cho 0.6985`, `enveda 0.8958`, `neg_only 0.7071`, `pos_other 0.7420`.

| Feature | Family | `r(g2_hyb)` on CHO | `np_0_4` | `np_cho` (`vs g2`) | `enveda_0_4` | `neg_only` | `pos_other` |
|---|---|---:|---:|---:|---:|---:|---:|
| `g2_hyb_recomp` (baseline) | Baseline | `+1.000` | `0.5026` | `0.4787 (+0.0000)` | `0.5460` | `0.4571` | `0.4328` |
| `duel_sf_norm_margin` (`K=25`) | Family 3 (Duel) | `+0.886` | `0.5099` | `0.4812 (+0.0025)` | `0.5466` | `0.4798` | `0.4532` |
| `g2_ent_recomp` | Baseline | `+0.976` | `0.5047` | `0.4803 (+0.0016)` | `0.5351` | `0.4825` | `0.4593` |
| `mod_hyb` | Family 2 (Cross-adduct) | `+0.998` | `0.5025` | `0.4795 (+0.0008)` | `0.5458` | `0.4571` | `0.4304` |
| `ss_ent_p05` | Family 1 (Stein-Scott) | `+0.971` | `0.5057` | `0.4791 (+0.0004)` | `0.5413` | `0.4757` | `0.4451` |
| `ss_hyb_p10` | Family 1 (Stein-Scott) | `+0.957` | `0.5066` | `0.4782 (-0.0005)` | `0.5588` | `0.4671` | `0.4046` |
| `ss_ent_p15` | Family 1 (Stein-Scott) | `+0.937` | `0.5094` | `0.4779 (-0.0008)` | `0.5559` | `0.4694` | `0.4624` |
| `ss_hyb_p10_geom` | Family 1 + 4 | `+0.946` | `0.5044` | `0.4772 (-0.0015)` | `0.5573` | `0.4677` | `0.4037` |
| `hyb_ent_weighted` | Family 4 (Consistency) | `+0.986` | `0.5001` | `0.4771 (-0.0016)` | `0.5442` | `0.4581` | `0.4153` |
| `idf_ent_invmean` (`K=25`) | Family 3 (IDF) | `+0.942` | `0.5030` | `0.4770 (-0.0017)` | `0.5326` | `0.4741` | `0.4690` |
| `ss_cos_p00_q025` | Family 1 (4th-root) | `+0.903` | `0.5036` | `0.4750 (-0.0037)` | `0.5575` | `0.4684` | `0.4306` |

## 3. Strict 5-Fold OOF Stacking onto `wave_d_s4_t1a` (`nolib` Top-25, `w >= 0`, `0%` Shrinkage)

Full sweep in [`ablation_sweep.json`](ablation_sweep.json):

| Variant | Mean `w` | `d_np_0_4` | `d_np_cho` (In-Sample Oracle) | `d_np_chno` | `d_enveda` | `d_neg_only` | OOF Shrk% |
|---|---:|---:|---|---:|---:|---:|---:|
| **`ss_hyb_p10_min`** (best OOF) | `0.270` | `+0.0035` | **`+0.0042`** (`+0.0066 @ w=0.35`) | `+0.0033` | `-0.0043` | `-0.0028` | `-0.07%` |
| `ss_cos_p00_q025` | `0.404` | `+0.0001` | `+0.0030` (`+0.0045 @ w=0.50`) | `-0.0066` | `-0.0004` | `+0.0037` | `-0.02%` |
| `ss_cos_p10_q05` | `0.150` | `+0.0030` | `+0.0028` (`+0.0029 @ w=0.15`) | `+0.0045` | `+0.0026` | `-0.0024` | `+0.00%` |
| `hyb_ent_weighted` | `0.380` | `+0.0024` | `+0.0020` (`+0.0030 @ w=0.35`) | `+0.0040` | `-0.0004` | `-0.0017` | `-0.01%` |
| `mod_hyb_gain` (cross-adduct) | `0.000` | `+0.0000` | `+0.0000` (`+0.0000 @ w=0.00`) | `+0.0000` | `+0.0000` | `+0.0000` | `+0.00%` |
| `matched_rank_corr_cov` | `0.000` | `+0.0000` | `+0.0000` (`+0.0000 @ w=0.00`) | `+0.0000` | `+0.0000` | `+0.0000` | `+0.00%` |
| `idf_miss_invmean_neg` | `0.060` | `-0.0003` | `-0.0005` (`+0.0017 @ w=0.05`) | `+0.0001` | `-0.0063` | `-0.0044` | `+0.01%` |
| `k10_duel_sf_net_margin` | `0.004` | `-0.0005` | `-0.0008` (`+0.0000 @ w=0.00`) | `+0.0000` | `+0.0000` | `-0.0024` | `+0.03%` |
| `idf_ent_invmean` | `0.026` | `-0.0008` | `-0.0011` (`+0.0003 @ w=0.02`) | `-0.0001` | `-0.0030` | `-0.0023` | `-0.01%` |
| Multi-family OOF (12 reps) | — | `-0.0044` | `-0.0037` | `-0.0056` | `-0.0044` | `-0.0083` | — |

## 4. Official `judge.py cube --tier dev04` Record (`single_oof_ss_hyb_p10_min` vs `wave_d_s4_t1a`)

From [`judge_cube_dev04.json`](judge_cube_dev04.json) (10,000-rep paired bootstrap; Verdict: **`INCONCLUSIVE`**):

| Slice | `noref` Diff (95% CI) | `twins` Diff (95% CI) | `nolib` Diff (95% CI) |
|---|---|---|---|
| `np_0_4` (1,029) | `+0.0006 [-0.0046, +0.0059]` | `+0.0002 [-0.0046, +0.0049]` | `+0.0026 [-0.0031, +0.0083]` |
| **`np_cho` (717)** | **`-0.0002 [-0.0072, +0.0066]`** | `-0.0005 [-0.0068, +0.0056]` | `+0.0029 [-0.0048, +0.0106]` |
| `np_chno` (277) | `+0.0040 [-0.0033, +0.0126]` | `+0.0026 [-0.0037, +0.0100]` | `+0.0033 [-0.0042, +0.0119]` |
| `np_cho_light_le348` (335) | `-0.0044 [-0.0160, +0.0066]` | `-0.0056 [-0.0167, +0.0047]` | `-0.0011 [-0.0137, +0.0116]` |
| `np_cho_heavy_gt348` (382) | `+0.0035 [-0.0047, +0.0124]` | `+0.0040 [-0.0027, +0.0115]` | `+0.0064 [-0.0026, +0.0160]` |
| `enveda_0_4` (168) | **`-0.0036 [-0.0146, +0.0066]`** | `-0.0013 [-0.0103, +0.0076]` | `-0.0046 [-0.0155, +0.0054]` |
| `timsbench` (17) | **`-0.0392 [-0.1176, +0.0000]`** | `-0.0392 [-0.1176, +0.0000]` | `-0.0392 [-0.1176, +0.0000]` |
| `dev_pubchem_only` (501) | `-0.0003 [-0.0010, +0.0000]` | `-0.0003 [-0.0010, +0.0000]` | `-0.0003 [-0.0010, +0.0000]` |
| `np_both_polarities` (511) | `+0.0068 [-0.0018, +0.0158]` | `+0.0044 [-0.0032, +0.0124]` | `+0.0092 [+0.0001, +0.0188]` |

## 5. Diagnosis & Takeaway

1. **Collinearity ceiling (`r_cho = 0.88–0.998`):** All 4 peak-level feature families computed on `GLACIER v2` simulated spectra are highly collinear with `g2_hybrid` within each molecule. Once `wave_d_s4_t1a` already fuses `ranker_ens4`, `g2_hybrid`, `flare_v1`, `flare_v2`, `frag_v2/loss_v2/ana`, and `formula_llr_fix3`, alternative scalar reductions of `GLACIER v2`'s predicted peaks provide at most `+0.0029` to `+0.0042` OOF (`+0.0066` in-sample oracle) on `nolib np_cho` and `-0.0002` on `noref np_cho`.
2. **Cross-adduct modified matching is a dead end on `[M+H]+` simulations:** Allowing `delta_m` shifted peak matches on `[M+NH4]+`/`[M-H2O+H]+`/`[M-2H2O+H]+` vs `[M+H]+` simulations introduces false peak collisions (`pos_other` standalone `0.4304` vs `0.4328`, OOF `w = 0.000`).
3. **Only small directional signal:** Stein-Scott mass weighting (`m/z^1.0`) combined with worst-case multi-spectrum consistency (`ss_hyb_p10_min`) shows a small positive direction on heavy CHO (`+0.0064 nolib`, `+0.0035 noref`) and multi-polarity molecules (`+0.0092 [+0.0001, +0.0188] nolib`), but falls far short of the `+0.010 np_cho` gate and regresses `enveda_0_4` and `timsbench`.
4. **Conclusion:** **NOT KEPT.** Closing the CHO isomer gap requires genuinely new neural spectral/structural representations (not alternative peak-level reductions of cached `GLACIER v2` spectra).
