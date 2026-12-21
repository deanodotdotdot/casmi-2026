# LCHO-10 — Monotone Multi-Channel Agreement, Coverage & Polarity-Split Specialist (+ Stage-2 OOF Stacker)

- **Branch / Worktree:** `exp-lcho-10-monotone-fusion`
- **Track:** Track 3 (`0-CU` local CPU-only Light-CHO Specialist Campaign, Wave LCHO-A)
- **Verdict:** **`INCONCLUSIVE`** (standalone specialist **not** bundle-eligible: nested 5-fold OOF CLL selects `w_lcho = 0.0000` on `5/5` folds across `blend50`, `hgbr`, and `logistic`; fixed `w > 0` monotonically hurts `np_cho_light_le348`, `enveda_0_4`, and `timsbench`). Reusable Stage-2 `NestedOOFConvexStacker` (`L-BFGS-B`, `w_m >= 0`, `0%` shrinkage) and pure-NumPy JSON monotone HGBR/Logistic library are implemented and unit-tested in [`pipeline/isomer_rank/lcho_monotone_fusion.py`](../../isomer_rank/lcho_monotone_fusion.py) for Wave LCHO-C bundling.

---

## 1. Pre-Run Prediction & Hypothesis

- **Pre-run prediction:** Standalone `np_cho_light_le348 noref +0.003` to `+0.008` (board forecast `+0.001` to `+0.002`).
- **Hypothesis:** Adapt the zero-prior `LocalIsomerSpecialist` architecture (`50/50` calibrated blend of `HistGradientBoostingClassifier(max_depth=3, max_leaf_nodes=10, min_samples_leaf=40, l2_regularization=10.0, monotonic_cst=+1)` + `LchoMonotoneLogistic(w >= 0)`, exported to pure-NumPy JSON) over 18 strictly positive-oriented (`monotonic_cst = +1`), within-`(dataset, molecule_id, formula_key)` centered & spread-normalized shortlist features already in `dev04_cube`:
  - `cos_A_ema`, `cos_B_ema`, `cos_sim67`, `cos_final30B`, `neg_ens4_std`
  - `g2_cos`, `g2_ent`, `g2_fwd_cov`, `neg_g2_rev_miss`, `g2_pos_cos`, `g2_neg_cos`, `g2_dual_pol_min` (`min(g2_pos_hyb, g2_neg_hyb)`, neutral `0.0` when single-polarity)
  - `flare_v1`, `flare_v2`, `raw_frag_v2`, `raw_ana`
  - `min_4_family_score` (minimum of within-formula standardized `[ens4, g2, flare, frag_ana]`) and `n_families_top3_within_formula`.
- **Target slice:** `np_cho_light_le348` (`n = 335`, `0.6227 noref` under frozen `wave_d_s4_t1a_v2_t1c`), activated strictly on shortlisted `(dataset, molecule_id, formula_key)` groups with `elements <= {C, H, O}`, `C >= 1`, `neutral_mass <= 350.0 Da`, and group size `>= 2` (`487` active groups, `46,323` rows across `dev04_cube`, `32,949` rows / `314` positive answers in `np_0_4` folds `0–4`).

---

## 2. Seven Invariants Audit

1. **Exact Formula-Group Light-CHO Gate & Within-Formula Centering:** Enforced via `pipeline.formula.rules.unpack_keys` & `mass_of`. Singletons, non-shortlisted rows, `CHNO`/heteroatom formulas, and `> 350.0 Da` formulas receive exact `0.0` (`np_chno` paired diff `== +0.0000`).
2. **Zero Prior Shrinkage & Non-Negative Weights:** `tot_base, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)` kept 100% frozen (`0.0%` shrinkage); `w_lcho >= 0` fitted strictly inside nested 5-fold OOF via convex within-formula CLL (`L-BFGS-B`).
3. **Zero Leakage & Stereo Discipline:** Zero reads of `build/evaluation/casmi*`; `fold == 'external_check'` and `gnps_timstof_stress` excluded from all fitting; shipped `ens4` and `FLARE v1/v2` (`strip_stereo = False`) untouched.
4. **Mandatory 5-Seed Shuffled-Within-Formula Null Control:** Evaluated at `0.10 * s_centered` across seeds `{101, 202, 303, 404, 505}` -> mean `np_cho_light_le348 noref = -0.003740`, mean `np_0_4 noref = -0.001220` (`<= +0.0002`, **`PASS`**).
5. **Pure-NumPy / JSON Artifacts Only:** Zero `.joblib`/pickle files; exported `production_model/{monotone_logistic.json, monotone_hgbr.json, model.record.json}` verified `max |dp| = 0.000e+00 < 1e-12` against scikit-learn (`min_monotone_weight = 0.0`, `120` trees, `monotonic_cst = [+1]*18`).
6. **Aligned `oof_scores.parquet`:** Saved 396,292-row zstd `pipeline/results/lcho_monotone_fusion/oof_scores.parquet` (`dataset, molecule_id, key, orig_row, s_centered, oof_delta`).
7. **Zero Forbidden Imports & Invariants:** Verified by `test_lcho_monotone_fusion.py` and `test_repo_invariants.py`.

---

## 3. Experimental Results (`dev04` Folds `0–4`, Incremental vs Frozen `wave_d_s4_t1a_v2_t1c`)

### 3.1 Primary Nested 5-Fold OOF (`<= 350.0 Da`, `w_lcho >= 0` via Inner-OOF CLL)

| Model Variant | Nested `w_lcho` (Folds 0..4) | `w_full` | `np_cho_light_le348` `noref` (95% CI) | `np_0_4` `noref` (95% CI) | `enveda_0_4` `noref` | `timsbench` `noref` | `np_chno` `noref` | Bundle Eligible |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`blend50` (primary)** | `[0.0, 0.0, 0.0, 0.0, 0.0]` | `0.0000` | `+0.0000 [+0.0000, +0.0000]` (`+0/-0`) | `+0.0000 [+0.0000, +0.0000]` | `+0.0000` | `+0.0000` | `+0.0000` | **No** |
| **`hgbr`-only** | `[0.0, 0.0, 0.0, 0.0, 0.0]` | `0.0000` | `+0.0000 [+0.0000, +0.0000]` (`+0/-0`) | `+0.0000 [+0.0000, +0.0000]` | `+0.0000` | `+0.0000` | `+0.0000` | **No** |
| **`logistic`-only** | `[0.0, 0.0, 0.0, 0.0, 0.0]` | `0.0000` | `+0.0000 [+0.0000, +0.0000]` (`+0/-0`) | `+0.0000 [+0.0000, +0.0000]` | `+0.0000` | `+0.0000` | `+0.0000` | **No** |

- **`metasci_clean.parquet` incremental check** (`wave_d_s4_t1a_v2_t1c + metasci` vs `+ LCHO-10`): exact `+0.0000 [+0.0000, +0.0000]` across all slices and modes (`noref`, `twins`, `nolib`).
- **Official `judge.py cube --tier dev04 --baseline wave_d_s4_t1a`** (`judge_dev04.json`): bit-exact with `wave_d_s4_t1a_v2_t1c` (`np_0_4 noref +0.0157 [+0.0104, +0.0215]`, `np_cho_light_le348 noref +0.0221 [+0.0104, +0.0352]`, `enveda_0_4 noref +0.0237 [+0.0054, +0.0438]`).

### 3.2 Diagnostic Sensitivity Sweep (Why Nested CLL Selected `w_lcho = 0.0`)

Evaluating fixed `w_lcho > 0` on the out-of-fold `blend50` `s_centered` predictions (plus direct non-negative CLL directly over all 18 features) confirms there is **zero positive additive signal** in existing `dev04_cube` sub-channels on top of `wave_d_s4_t1a_v2_t1c`:

| Diagnostic Variant (OOF) | `np_cho_light_le348` `noref` (95% CI) | `+/-` | `np_0_4` `noref` (95% CI) | `enveda_0_4` `noref` | `timsbench` `noref` |
|---|---:|---:|---:|---:|---:|
| Fixed `w = 0.10` (`blend50` OOF) | `+0.0003 [-0.0051, +0.0062]` | `+11/-16` | `+0.0001 [-0.0017, +0.0020]` | `-0.0000` | `+0.0000` |
| Fixed `w = 0.25` (`blend50` OOF) | `-0.0067 [-0.0170, +0.0029]` | `+15/-34` | `-0.0022 [-0.0055, +0.0009]` | `-0.0021` | `-0.0294` |
| Fixed `w = 0.50` (`blend50` OOF) | `-0.0155 [-0.0285, -0.0031]` | `+22/-52` | `-0.0050 [-0.0094, -0.0009]` | `-0.0055` | `-0.0539` |
| Fixed `w = 1.00` (`blend50` OOF) | `-0.0284 [-0.0453, -0.0124]` | `+20/-68` | `-0.0092 [-0.0148, -0.0039]` | `-0.0037` | `-0.0569` |
| Direct 18-feat CLL (`NestedOOFConvexStacker`) | `-0.0007 [-0.0019, +0.0000]` | `+1/-4` | `-0.0002 [-0.0006, +0.0000]` | `+0.0000` | `+0.0000` |

In the direct 18-feature non-negative CLL fit, **17 of 18 features** (including `g2_fwd_cov`, `-g2_rev_miss`, `g2_dual_pol_min`, `min_4_family_score`, and `n_families_top3_within_formula`) were clamped to exact `0.0000`, leaving only `neg_ens4_std = 0.0231` (net `-0.0007`).

### 3.3 Secondary Mass-Gate Diagnostics (Logged After Locking Primary `<= 350 Da` OOF)

| Mass-Gate Variant | Nested `w_lcho` (Folds 0..4) | `np_cho_light_le348` `noref` | `np_cho_heavy_gt348` `noref` | `np_cho` `noref` |
|---|---|---:|---:|---:|
| `all_cho_unbounded` (all CHO) | `[0.0175, 0.0024, 0.0, 0.0, 0.0]` (`w_full=0.0`) | `-0.0005 [-0.0015, +0.0000]` | `+0.0000 [0.0, 0.0]` | `-0.0002 [-0.0007, +0.0000]` |
| `taper_340_370` (smooth taper) | `[0.0, 0.0, 0.0, 0.0, 0.0]` (`w_full=0.0`) | `+0.0000 [0.0, 0.0]` | `+0.0000 [0.0, 0.0]` | `+0.0000 [0.0, 0.0]` |

---

## 4. Scientific Conclusion & Reusable Deliverables

1. **Why LCHO-10 standalone is `INCONCLUSIVE` / dead end:** Even with strict `monotonic_cst = +1`, zero database priors, exact light-CHO formula gating, and within-formula centering, recombining existing `dev04_cube` sub-channels (`cos_A..final30B`, `-ens4_std`, `g2_cos/ent/fwd_cov/-rev_miss/pos/neg/dual_min`, `flare_v1/v2`, `raw_frag_v2`, `raw_ana`, `min_4_family_score`, `n_families_top3_within_formula`) adds **zero** net additive signal beyond `wave_d_s4_t1a_v2_t1c`. Within-formula z-scoring inflates noise on low-contrast queries relative to the frozen database priors and raw spectral confidence scale, extending `regime-combiner-reweight-01dec` (#19) and `glacier-v2-peak-physics-02dec` (#21) to non-linear monotone trees and coverage/veto features.
2. **Reusable Wave LCHO-C Bundler Ready:** `pipeline/isomer_rank/lcho_monotone_fusion.py` provides `NestedOOFConvexStacker` (strict 5-fold nested OOF non-negative CLL stacker over aligned `oof_scores.parquet` channels, `w_m >= 0`, `0%` shrinkage, exact light-CHO gate & within-formula centering) ready to bundle any `LCHO-01..09` specialists that bring genuinely new physical/spectral signals and clear the CI-positive gate.

---

## 5. Artifacts

- Code: [`pipeline/isomer_rank/lcho_monotone_fusion.py`](../../isomer_rank/lcho_monotone_fusion.py)
- Tests: [`pipeline/tests/test_lcho_monotone_fusion.py`](../../tests/test_lcho_monotone_fusion.py)
- Runner & Hook: `pipeline/results/lcho_monotone_fusion/{run_lcho10.py, lcho10_cube_hook.py}`
- Evaluation records: `pipeline/results/lcho_monotone_fusion/{eval_report.json, judge_dev04.json, oof_scores.parquet, summary.json}`
- Pure-NumPy JSON model: `pipeline/results/lcho_monotone_fusion/production_model/{monotone_logistic.json, monotone_hgbr.json, model.record.json}`
