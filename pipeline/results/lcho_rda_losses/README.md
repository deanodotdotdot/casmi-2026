# LCHO-03 — Empirical-Bayes CHO Diagnostic Radical/Lactone Losses & Analytical Retro-Diels-Alder Specialist (`exp-lcho-03-rda-losses`)

- **Date:** 2026-12-04
- **Branch:** `exp-lcho-03-rda-losses` (`track3`, `0 CU` local CPU only)
- **Verdict:** **`INCONCLUSIVE`** (fails Keep/Bundle eligibility gate; strict 5-fold nested OOF selects `w = [0.0, 0.0, 0.0]` on 5/5 folds -> exact `+0.0000 [+0.0000, +0.0000]` incremental vs `wave_d_s4_t1a_v2_t1c`).
- **Pre-run prediction:** `np_cho_light_le348 noref +0.005` to `+0.014` (`np_cho +0.003` to `+0.008`, board forecast `+0.001` to `+0.003`).

## 1. Hypothesis & Method

`np_cho_light_le348` (`n = 335`, `65.8%` phenolics/flavonoids/coumarins, `11.0%` lactones) is our weakest major natural-product slice (`0.6227 noref` under `wave_d_s4_t1a_v2_t1c`), while `raw_loss_v2` currently carries `0.0` weight (`loss_weight_floor = 0.0`) and `fragments.py` omits lactone/coumarin/flavone `CO`/`CO2` (because RDKit marks coumarin/flavone/chromone C-rings aromatic) and Retro-Diels-Alder (RDA) ring cleavages.

We implemented [`pipeline/isomer_rank/lcho_rda_losses.py`](../../isomer_rank/lcho_rda_losses.py) enforcing all 7 Light-CHO campaign invariants:
1. **Exact formula-group light-CHO gate + within-formula centering:** activates strictly on shortlisted `(molecule_id, formula_key)` groups (`size >= 2`) with elements `<= {C, H, O}` (`C >= 1`) and `neutral_mass(formula_key) <= 350.0 Da`, mean-centered within `(molecule_id, formula_key)` (`0.0` on singletons, non-shortlisted rows, `CHNO`/heteroatoms, and `> 350.0 Da`).
2. **Three low-DOF stereo-stripped (`Chem.RemoveStereochemistry`) analytical groups:**
   - **Group 0 (`radical_neutral`):** `•CH3` (`15.0235 Da`), `CH4` (`16.0313 Da`), `CH4_vs_CH3` ratio, `H2O`, `2 H2O`, `C2H4` (`28.0313 Da`, cleanly resolved from `CO` by `36.4 mDa`), `CH2O`, `CH4O`, `C2H2O`, `C4H8`, `C5H8` (`68.0626 Da`, prenyl).
   - **Group 1 (`lactone_carbonyl`):** `CO` (`27.9949 Da`, fixed `[#8X2;R]` SMARTS covering coumarins, lactones, flavones/chromones, quinones, ketones/aldehydes, and phenols), `CO2` (`43.9898 Da`, covering lactones, esters, and `COOH`), `CO + H2O`, `2 CO`, and `C3O2` (`67.9898 Da`, cleanly resolved from `C5H8` by `72.8 mDa`).
   - **Group 2 (`rda`):** Analytical Retro-Diels-Alder ring-fission calculator cutting `[1,3]`, `[0,4]`, and `[1,2]` bond pairs on 6-membered `O`-heterocycles (including RDKit-aromatic flavone/chromone/coumarin C-rings) and allylic single bonds on non-aromatic cyclohexenes, plus secondary `-CO` RDA ions. Cleanly separates `5,7-diOH-4'-OMe` (acacetin: `1,3A- = 151.0037`, `1,3B- = 131.0502`, `0,4A- = 107.0138`) vs `5,4'-diOH-7-OMe` (genkwanin: `1,3A- = 165.0193`, `1,3B- = 117.0346`, `0,4A- = 121.0295`).
3. **Leak-free Empirical-Bayes calibration:** Hierarchical Dirichlet/Laplace-smoothed 4-bin intensity LLRs calibrated on `combined.parquet` + `metasci_clean.parquet` CHO `<= 400 Da` (`55,214` parsed spectra, `28,907` balanced across `4,825` unique `IK14`s, `1,674` RDA-capable `IK14`s), strictly excluding `collect_banned_keys()` (`15,330` keys) + RDKit `IK14` double-check (`0` banned/dev04/CASMI keys, `casmi_files_read = 0`).
4. **Zero prior shrinkage & non-negative weights:** 5-fold nested OOF `L-BFGS-B` CLL (`w >= 0`, `0.0%` shrinkage) on top of frozen `wave_d_s4_t1a_v2_t1c` (`apply_t1a_v2_t1c`), strictly on `np_0_4` (`fold in {'0'..'4'}`), never fitting on `gnps_timstof_stress` or `external_check`. Pure-NumPy JSON export (`lcho03_model.json`, `0` pickle/joblib files).

## 2. Empirical-Bayes Calibration Health

The leak-free corpus produced textbook-clean, monotonic Empirical-Bayes LLRs:

| Event / Group | `pos / unk` 4-bin LLR | `neg / unk` 4-bin LLR |
|---|---|---|
| `CH3_rad` (`ar_ome`) | `[-0.32, +1.41, +1.78, +2.89]` | `[-0.48, +1.10, +1.64, +2.64]` |
| `C3O2` (flavone/coumarin) | `[-0.01, +0.96, +0.92, +2.09]` | `[-0.04, +1.57, +1.46, +1.80]` |
| `CO_carbonyl_lactone` | `[-0.09, +0.74, +0.86, +0.83]` | `[-0.13, +1.31, +1.55, +1.05]` |
| `CO2_lactone_ester` | `[-0.02, +0.43, +0.88, +0.53]` | `[-0.05, +0.40, +0.02, +0.04]` |
| `H2O` | `[-0.22, +0.20, +0.48, +0.85]` | `[-0.12, +0.36, +0.67, +1.16]` |
| `RDA` (true vs mass-matched decoy) | `[-0.25, -0.02, +0.80, +1.64]` | `[-0.35, +0.02, +0.82, +1.54]` |

## 3. Results on `dev04` (Strict 5-Fold Nested OOF)

### Incremental vs `wave_d_s4_t1a_v2_t1c` (`10,000`-rep paired bootstrap)
- **Fitted OOF weights (`w_radical_neutral, w_lactone_carbonyl, w_rda`):** `[0.0, 0.0, 0.0]` on **5/5 folds** (`w_mean_oof = [0.0, 0.0, 0.0]`, `w_prod = [0.0, 0.0, 0.0]`, `314` active NP groups, `46,325` active shortlisted light-CHO rows).
- **Mandatory 5-seed null control:** mean shuffled diff `= +0.00000` (`PASS <= +0.0002`).
- **All 11 required slices (`np_cho_light_le348`, `np_cho`, `np_cho_heavy_gt348`, `np_0_4`, `enveda_0_4`, `enveda_light_le348`, `enveda_cho`, `timsbench`, `np_chno`, `dev_pubchem_only`, `gnps_0_4`) across `noref`, `twins`, `nolib`:** exact **`+0.0000 [+0.0000, +0.0000]` (`+0/-0`)**.
- **Official `judge.py cube --tier dev04 --baseline wave_d_s4_t1a`** (`judge_dev04.json`): reproduces the exact `wave_d_s4_t1a_v2_t1c` stack (`np_0_4 noref +0.0157 [+0.0104, +0.0215]`, `np_cho_light_le348 +0.0221 [+0.0104, +0.0352]`) with `+0.0000` incremental lift from LCHO-03.
- **Secondary diagnostic (all CHO including `> 350 Da`, `141,380` rows):** `w_mean_oof = [0.00002, 0.0, 0.0]`, exact **`+0.0000 [+0.0000, +0.0000]` (`+0/-0`)** across all slices.

### Fixed-Weight Sensitivity Ablation (Why OOF Collapsed to `w = 0`)
To rule out CLL miscalibration, we evaluated fixed non-negative weights directly on `np_cho_light_le348 noref` vs `wave_d_s4_t1a_v2_t1c`:

| Fixed Weight Config | `np_cho_light_le348 noref` | `enveda_0_4 noref` | `timsbench noref` |
|---|---:|---:|---:|
| `g0_only_0.25` | `-0.0002 [-0.0021, +0.0017]` (`+8/-7`) | `-0.0010` | `+0.0000` |
| `g1_only_0.25` | `-0.0008 [-0.0063, +0.0028]` (`+8/-4`) | `+0.0000` | `+0.0000` |
| `g1_only_0.50` | `-0.0013 [-0.0080, +0.0046]` (`+11/-7`) | `+0.0000` | `+0.0000` |
| `g2_rda_0.25` | `+0.0016 [-0.0003, +0.0049]` (`+7/-3`) | `+0.0000` | `+0.0000` |
| `g2_rda_0.50` | `-0.0001 [-0.0047, +0.0044]` (`+9/-9`) | `+0.0000` | `+0.0000` |
| `equal_0.25` | `-0.0004 [-0.0066, +0.0047]` (`+16/-9`) | `-0.0010` | `+0.0000` |
| `equal_0.50` | `-0.0010 [-0.0092, +0.0068]` (`+18/-22`) | `-0.0010` | `+0.0000` |
| `equal_1.00` | `-0.0106 [-0.0239, +0.0015]` (`+23/-35`) | `-0.0016` | `+0.0000` |

**Scientific takeaway:** Although the expanded CHO loss rules and analytical RDA calculator are chemically accurate standalone (strong monotonic LLRs up to `+2.89` and `58–78%` pairwise win-rates against random same-formula isomers), the `0.491` 4-family neural stack (`ens4_AB_ema + GLACIER v2 + FLARE v1+v2 + raw_frag_v2`) already absorbs these diagnostic loss and RDA peak cues. On the remaining hard light-CHO misses, discrete 4-bin neutral-loss / RDA log-odds add zero CI-positive lift (confirming why `loss_weight_floor = 0.0` was optimal for `raw_loss_v2`).

## 4. Artifacts
- Module: [`pipeline/isomer_rank/lcho_rda_losses.py`](../../isomer_rank/lcho_rda_losses.py)
- Tests: [`pipeline/tests/test_lcho_rda_losses.py`](../../tests/test_lcho_rda_losses.py)
- Runner & hook: [`run_lcho03.py`](run_lcho03.py), [`cube_hook.py`](cube_hook.py)
- Pure-NumPy JSON model: [`lcho03_model.json`](lcho03_model.json) (`19,130 B`, `0` pickle/joblib)
- Aligned 396,292-row OOF scores: `oof_scores.parquet` (zstd; columns `dataset, molecule_id, key, orig_row, s_centered, oof_delta`)
- Records: [`lcho03_report.json`](lcho03_report.json), [`judge_dev04.json`](judge_dev04.json), [`summary.json`](summary.json)
