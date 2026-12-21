# Experiment W1-C: `base_peak_intensity` SNR-Weighted Multi-Spectrum Pooling & Continuous Cross-Adduct Intensity-Ratio Prior (`exp-w1-bpi-snr`)

**Verdict: INCONCLUSIVE (NOT KEPT)** on `wave_d_s4_t1a` (`dev04`, `0 CU`, **0** CASMI files read).
Neither Part A (BPI SNR-weighted multi-spectrum pooling across all 4 neural spectral channels), Part B (continuous cross-polarity `log10(bpi_neg / bpi_pos)` intensity-ratio prior), nor Combined A+B improves `wave_d_s4_t1a` beyond noise on `dev04`.

- **Branch:** `exp-w1-bpi-snr`
- **Code:** [`pipeline/isomer_rank/bpi_snr.py`](../../isomer_rank/bpi_snr.py), [`pipeline/tests/test_bpi_snr.py`](../../tests/test_bpi_snr.py)
- **Scripts:** [`extract_per_spec.py`](extract_per_spec.py), [`extract_glacier_v2_top25.py`](extract_glacier_v2_top25.py), [`eval_part_a.py`](eval_part_a.py), [`eval_part_b.py`](eval_part_b.py), [`run_official_judge.py`](run_official_judge.py)
- **Records:** [`judge_part_a_dev04.json`](judge_part_a_dev04.json), [`judge_part_b_dev04.json`](judge_part_b_dev04.json), [`judge_part_ab_dev04.json`](judge_part_ab_dev04.json), [`part_a_all4_sweep.json`](part_a_all4_sweep.json), [`part_a_glacier_only_sweep.json`](part_a_glacier_only_sweep.json), [`part_b_diagnostics.json`](part_b_diagnostics.json), [`summary.json`](summary.json)
- **External CASMI sets read:** **0** (strictly `dev04` folds 0–4 only). **GPU compute:** `0 CU` (CPU-only).

## 1. `base_peak_intensity` Coverage & Distribution Audit

| Dataset | Rows | Molecules | Valid BPI (`> 0`) | Raw-Count Multi-Spec (`>=2`, BPI `> 1.01`) | Within-Mol `log10(max/min)` Med / P75 / P90 | Both-Polarity Raw BPI Mols | BPI Percentiles `[5, 25, 50, 75, 95]` |
|---|---:|---:|---:|---:|---|---:|---|
| `test.parquet` (read-only schema/col stats) | 1,213 | 400 | 1,213 (`100.0%`) | 345 (`86.2%`) | `0.85 / 1.34 / 2.31` | 97 (`24.2%`) | `4.5k / 86.9k / 474k / 2.77M / 17.6M` |
| `enveda_natural_products` (`dev04`) | 432 | 171 | 432 (`100.0%`) | 145 (`84.8%`) | `1.24 / 1.80 / 2.38` | 85 (`49.7%`) | `2.0k / 17.2k / 155k / 709k / 6.45M` |
| `timsbench_plant_standards` (`dev04`) | 44 | 17 | 44 (`100.0%`) | 15 (`88.2%`) | `2.25 / 3.02 / 3.42` | 3 (`17.6%`) | `0.36k / 2.8k / 19.6k / 117k / 7.06M` |
| `public_natural_products` (`dev04`) | 2,208 | 867 | 483 (`21.9%`) | 100 (`11.5%`) | `0.84 / 1.40 / 2.17` | 68 (`7.8%`) | `0.2 / 0.6 / 337k / 4.85M / 32.0M` |
| `gnps_timstof_stress` (`dev04`) | 4,373 | 2,347 | 4,373 (`100.0%`) | 1,158 (`49.3%`) | `0.68 / 1.57 / 2.29` | 0 (`0.0%`) | `0.13k / 1.6k / 8.8k / 29.7k / 121k` |

**Important coverage finding:** `public_natural_products` has `78.1%` missing BPI rows on `dev04`, plus `599/8,488` total rows storing normalized `[0, 1]` intensities rather than raw ion counts (15 molecules have mixed normalized + raw spectra). `bpi_snr.py` guards against this cleanly via `min_valid_bpi = 1.01`, falling back to uniform multiplier `1.0` (exact parity) whenever any spectrum of a molecule lacks valid raw-count BPI.

## 2. Exact `alpha=0` Per-Spectrum Extraction Parity

We extracted genuine per-spectrum score matrices across all 260 eligible NP multi-spectrum raw-BPI molecules (`enveda` 145, `timsbench` 15, `public_np` 100) for all 4 neural spectral channels of `wave_d_s4_t1a` (`combiner_v2` weights frozen at `0%` shrinkage):
- **Ranker `ens4`** (`A_ema`, `B_ema`, `sim67`, `final30B`, `formate_equal`, full shortlist 25,976 rows): max `|diff|` vs `dev04_cube` = `2.98e-7 – 5.36e-7`.
- **FLARE `v1` + `v2`** (`legacy` + `formate_equal`, full shortlist 25,976 rows): max `|diff|` vs `dev04_cube` = `3.34e-6 – 7.15e-6`.
- **GLACIER `v2`** (`g2_hybrid`, Top-25 candidates = 6,500 rows simulated locally on CPU `0 CU`): Pearson `r = 0.999995 – 0.999997`, median `|diff| = 6.07e-8 – 6.47e-8`; applied as exact delta `g2_orig + (g2_repool(cfg) - g2_repool(identity))`.
- **Identity (`mode="none"`) full-pipeline parity:** exact `+0.000000` MRR@25 diff on every slice (`np_0_4`, `enveda_0_4`, `timsbench`, `public_np_0_4`, `gnps_0_4`).

## 3. Part A — BPI SNR-Weighted Multi-Spectrum Pooling (69 Configs, 5-Fold OOF)

Swept 69 monotonic BPI SNR configs (`sigmoid` over `tau in {3.5, 4.0, 4.5, 5.0}`, `T in {0.5, 1.0}`, `floor in {0.1, 0.25, 0.5}`; `log_power` over `alpha in {0.25..2.0}`; `rel_power` over `alpha in {0.05..0.50}`; both `global` and `within_polarity` scopes) with strict 5-fold OOF selection on `np_0_4` (`noref`, never fit on GNPS, `0%` shrinkage):
- **All 4 channels (`ranker + flare + glacier`):** Best in-sample config (`sig_wp_t3.5_T1.0_f0.5`) was only `+0.0002` on `np_0_4` (`+0.0002` `enveda_0_4`, `+0.0000` `timsbench`). Almost every stronger BPI weighting config was negative (`timsbench -0.0294` at `relp_g_a0.1`).
- **GLACIER v2 solo ablation:** Best in-sample `+0.0001` on `np_0_4` (`-0.0001` `enveda_0_4`, `+0.0000` `timsbench`); 5-fold OOF `-0.0005 [-0.0015, +0.0000]` (`INCONCLUSIVE`).
- **Ranker + FLARE ablation:** Best in-sample `+0.0002` on `np_0_4` (`+0.0005` `enveda_0_4`, `+0.0000` `timsbench`).

## 4. Part B — Continuous Cross-Adduct Intensity-Ratio Prior (`log10(bpi_neg / bpi_pos)`)

Trained 30-feature low-DOF acid-base/physicochemical Ridge regression models (`0` Morgan bits) strictly on `70,867` zero-leakage dual-polarity molecules from `build/clean/combined.parquet` (`3,417` non-e180 + `67,450` e180; `12,497` held-out/dev04 exclusion keys, **0** overlaps, **0** CASMI files read):
- **Out-of-sample regression on Enveda NPs (`n=85`):** `non_e180` Pearson `r = 0.0804`, `e180` `r = 0.0274`, `combined` `r = 0.1124` (weak predictive power because observed pos/neg BPI ratio is heavily confounded by injection/spray variance).
- **Pairwise win-rate diagnostic (`combined`):** `53.98%` vs all same-formula rivals, `53.10%` vs `wave_d_s4_t1a` top-5 rivals, and **`43.0%`** vs Place 1 on places 2–5 near-misses (`n=50`) — below coin-flip, confirming the same regioisomer ceiling that closed Track 1B (`APRIOR v2`).
- **5-fold OOF weights (`np_0_4 noref`, `w >= 0`):** `{'0': 0.05, '1': 0.05, '2': 0.05, '3': 0.05, '4': 0.35}`.

## 5. Official `judge.py cube --tier dev04` Results vs `wave_d_s4_t1a`

All three variants return **`INCONCLUSIVE`** (within noise, not kept):

| Variant | Slice (`N`) | `noref` Diff `[95% CI]` (`+/-`) | `twins` Diff `[95% CI]` | `nolib` Diff `[95% CI]` |
|---|---|---:|---:|---:|
| **Part A (BPI SNR OOF)** | `np_0_4` (`1029`) | **`-0.0005`** `[-0.0015, +0.0001]` (`+1/-1`) | `+0.0000` `[+0.0000, +0.0001]` | `-0.0005` `[-0.0015, +0.0001]` |
| **Part A (BPI SNR OOF)** | `enveda_0_4` (`168`) | `+0.0002` `[+0.0000, +0.0006]` (`+1/-0`) | `+0.0002` `[+0.0000, +0.0006]` | `+0.0002` `[+0.0000, +0.0006]` |
| **Part A (BPI SNR OOF)** | `timsbench` (`17`) | `-0.0294` `[-0.0882, +0.0000]` (`+0/-1`) | `+0.0000` `[+0.0000, +0.0000]` | `-0.0294` `[-0.0882, +0.0000]` |
| **Part A (BPI SNR OOF)** | `np_cho` (`717`) | `+0.0000` `[+0.0000, +0.0001]` (`+1/-0`) | `+0.0000` `[+0.0000, +0.0001]` | `+0.0000` `[+0.0000, +0.0001]` |
| **Part A (BPI SNR OOF)** | `np_both_polarities` (`511`) | `+0.0000` `[+0.0000, +0.0000]` (`+0/-0`) | `+0.0000` `[+0.0000, +0.0000]` | `+0.0000` `[+0.0000, +0.0000]` |
| **Part A (BPI SNR OOF)** | `dev_pubchem_only` (`501`) | `+0.0000` `[+0.0000, +0.0000]` (`+0/-0`) | `+0.0000` `[+0.0000, +0.0000]` | `+0.0000` `[+0.0000, +0.0000]` |
| **Part B (BPI Ratio OOF)** | `np_0_4` (`1029`) | **`+0.0001`** `[-0.0002, +0.0005]` (`+1/-1`) | `-0.0001` `[-0.0002, +0.0000]` | `+0.0001` `[-0.0002, +0.0005]` |
| **Part B (BPI Ratio OOF)** | `enveda_0_4` (`168`) | `-0.0003` `[-0.0010, +0.0000]` (`+0/-1`) | `-0.0003` `[-0.0010, +0.0000]` | `-0.0003` `[-0.0010, +0.0000]` |
| **Part B (BPI Ratio OOF)** | `timsbench` (`17`) | `+0.0000` `[+0.0000, +0.0000]` (`+0/-0`) | `+0.0000` `[+0.0000, +0.0000]` | `+0.0000` `[+0.0000, +0.0000]` |
| **Part B (BPI Ratio OOF)** | `np_both_polarities` (`511`) | `+0.0003` `[+0.0000, +0.0010]` (`+1/-0`) | `+0.0000` `[+0.0000, +0.0000]` | `+0.0003` `[+0.0000, +0.0010]` |
| **Combined A+B (OOF)** | `np_0_4` (`1029`) | **`-0.0004`** `[-0.0015, +0.0004]` (`+1/-2`) | `-0.0000` `[-0.0001, +0.0000]` | `-0.0004` `[-0.0015, +0.0004]` |
| **Combined A+B (OOF)** | `enveda_0_4` (`168`) | `-0.0002` `[-0.0007, +0.0000]` (`+0/-1`) | `-0.0002` `[-0.0007, +0.0000]` | `-0.0002` `[-0.0007, +0.0000]` |
| **Combined A+B (OOF)** | `timsbench` (`17`) | `-0.0294` `[-0.0882, +0.0000]` (`+0/-1`) | `+0.0000` `[+0.0000, +0.0000]` | `-0.0294` `[-0.0882, +0.0000]` |

## 6. Scientific Diagnosis

1. **Why BPI SNR-weighted pooling (Part A) fails:** Within a single molecule, lower `base_peak_intensity` spectra are typically **higher collision energy (40–60 eV)** or **orthogonal negative-mode** spectra rather than pure noise — intact precursor survival inflates BPI at low CE (10–20 eV), whereas higher-CE spectra have 10×–100× lower BPI yet carry the richest diagnostic skeleton fragments. Down-weighting lower-BPI spectra therefore discards complementary fragmentation evidence (hurting `timsbench` by `-0.0294`). The `+14.8 pt` BPI effect in `small_peaks_learned.md` is an across-molecule signal-strength effect, not a within-molecule pooling defect.
2. **Why continuous cross-adduct BPI ratio (Part B) fails:** Observed `log10(bpi_neg / bpi_pos)` is noisy across injections (`r = 0.08–0.11` out-of-sample on Enveda NPs), and on top-5 near-misses (`places 2–5`), rival regioisomers share identical acid-base functional groups (`43.0%` win rate vs Place 1).

**Conclusion:** Experiment W1-C (`exp-w1-bpi-snr`) is cleanly closed as **INCONCLUSIVE / NOT KEPT**. Do not spend further effort on `base_peak_intensity` multi-spectrum re-weighting or continuous cross-adduct BPI intensity ratios on `wave_d_s4_t1a`.
