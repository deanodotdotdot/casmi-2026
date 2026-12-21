# Cause-1 Out-of-Index Detector (Exp 1) & Deleted-Answer Chemical Closeness (Exp 2)

- **Scope & CASMI lock:** Strictly unseen molecules (`trained_on == False`) on dev folds `0–4` (`enveda_natural_products`, `timsbench_plant_standards`, `public_natural_products`, `gnps_timstof_stress`). Zero reads of `CASMI 2022 transfer` or `CASMI 2017`; `fold == "external_check"` excluded.
- **Code & artifacts (isolated worktree only):**
  - Scripts: `build/cause1_local/run_exp1_exp2.py`, `build/cause1_local/augment_results.py`
  - Full JSON: `build/cause1_local/exp1_exp2_results.json`
  - Per-molecule tables: `exp1_features_{recomputed,frozen}.parquet`, `exp2_closeness_{noref,nolib}.parquet`

---

## Step 0 — Wave D + S4 (`S4`) Parity Check (Measured)

Exact reconstruction of `wave_d_s4` (`fix3_formula_llr`, `loss_weight_floor=0.0`, `fragment_rules_v2`, `ranker_combine=zscore_mean`, `combiner_v2.json` with ICEBERG backfill, `e180 high_gate` at `0.90 / min_matched=4`). Bit-exact `zscore_mean` parity (`max_abs_diff = 0.0`) and exact 4-decimal parity against recorded `ablate_stacked_dev.py` `S4` readings:

| Dataset (dev folds `0–4`) | `N` | `nolib` MRR@25 (Top-1) | `noref` MRR@25 (Top-1) | `twins` MRR@25 (Top-1) |
|---|---:|---:|---:|---:|
| **NP04** (`Enveda + TIMS Bench + Public NP`) | 1,029 | **0.7532** (682 / 66.3%) | **0.6666** (549 / 53.4%) | **0.7850** (725 / 70.5%) |
| Enveda natural products | 168 | 0.8958 (141 / 83.9%) | **0.7916** (114 / 67.9%) | 0.9296 (151 / 89.9%) |
| TIMS Bench plant standards | 17 | 0.9412 (15 / 88.2%) | 0.8382 (12 / 70.6%) | 1.0000 (17 / 100.0%) |
| Public natural products | 844 | 0.7210 (526 / 62.3%) | 0.6383 (423 / 50.1%) | 0.7519 (557 / 66.0%) |
| GNPS timsTOF stress | 2,341 | 0.6451 (1,327 / 56.7%) | 0.6119 (1,208 / 51.6%) | 0.6492 (1,343 / 57.4%) |

### Eligible Population for Experiments 1 & 2 (Unseen Dev `0–4`, True Answer in `K=100` Shortlist)

| Dataset | Eligible `N` | `<500 Da` | `>=500 Da` | Cond (B) `0` shortlist | Cond (C) `0` rem (all) | Cond (C) `>=1` rem (all) | Cond (C) `0` rem (shortlist) | Cond (C) `>=1` rem (shortlist) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Enveda natural products | **166** | 133 | 33 | 0 | 63 (38.0%) | 103 | 94 (56.6%) | 72 |
| TIMS Bench plant standards | **17** | 17 | 0 | 0 | 6 (35.3%) | 11 | 11 (64.7%) | 6 |
| Public natural products | **797** | 631 | 166 | 0 | 264 (33.1%) | 533 | 475 (59.6%) | 322 |
| **NP04 combined** | **980** | 781 | 199 | 0 | **333 (34.0%)** | **647** | **580 (59.2%)** | **400** |
| GNPS timsTOF stress | **1,972** | 1,477 | 495 | 0 | 347 (17.6%) | 1,625 | 574 (29.1%) | 1,398 |

---

## Experiment 1 — Out-of-Index Detector (Measured)

**Methodology & Leakage Guards:**
- Primary scoring under (B) and (C) **recomputes** per-molecule `zscore_mean` (`scorers.combine_checkpoint_cosines`) and `scv2.apply_combiner` on the remaining candidates (matching real inference). Frozen-score sensitivity check agrees within `0.0004` AUROC across all sets (`NP04 noref`: `0.6658` recomputed vs `0.6662` frozen; `NP04 nolib`: `0.6862` vs `0.6866`; `Enveda noref`: `0.7497` vs `0.7501`; `Enveda nolib`: `0.7738` vs `0.7745`).
- `n_candidates_shortlist` is **excluded from all classifiers** (cached shortlist is 100 in A vs 99 in B, which would be a cache-truncation leak).
- `top1_formula_rank` is **densely re-indexed (`1, 2, 3, ...`)** among remaining formulas so Condition (C) does not leak a missing rank-1 gap.
- All logistic regression models use strict 5-fold CV grouped by molecule `fold` (`0–4`), with median imputation and standardization fit inside each training fold. `top1_lib_sim` fills missing (no-match) values with `0.0`.
- `Precision @ 50% recall (38% prevalence)` is computed via Bayes' rule: `0.38 * 0.50 / (0.38 * 0.50 + 0.62 * FPR@50%rec)`.

### 1.1 Medians [Q25, Q75] Across Conditions (A) Present, (B) Cause-1 Deleted, (C) Cause-2 Formula Deleted (`C_ge1_shortlist`)

| Feature | NP04 `noref` A (`n=980`) | NP04 `noref` B (`n=980`) | NP04 `noref` C (`n=400`) | NP04 `nolib` A (`n=980`) | NP04 `nolib` B (`n=980`) | Enveda `noref` A (`n=166`) | Enveda `noref` B (`n=166`) | Enveda `noref` C (`n=72`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `top1_score` | 24.44 [19.66, 28.29] | 22.48 [17.29, 26.49] | 6.45 [4.43, 8.52] | 25.07 [20.07, 29.12] | 23.02 [17.79, 26.97] | 27.18 [24.01, 30.68] | 25.14 [22.07, 28.41] | 6.88 [4.50, 8.85] |
| `margin_1_2` | 1.257 [0.237, 3.102] | 0.805 [0.194, 1.881] | 1.108 [0.408, 2.389] | 1.370 [0.516, 2.983] | 0.873 [0.307, 1.837] | 1.506 [0.251, 4.026] | 0.928 [0.240, 1.954] | 1.486 [0.523, 2.970] |
| `margin_1_5` | 3.689 [1.764, 6.930] | 2.699 [1.427, 4.663] | 3.454 [2.306, 6.806] | 4.123 [2.257, 7.142] | 2.855 [1.695, 4.760] | 4.713 [2.144, 7.777] | 2.696 [1.641, 5.250] | 4.037 [2.612, 9.233] |
| `top1_glacier` | 0.571 [0.395, 0.701] | 0.534 [0.354, 0.683] | 0.089 [0.027, 0.190] | 0.596 [0.410, 0.720] | 0.544 [0.377, 0.692] | 0.677 [0.550, 0.779] | 0.642 [0.513, 0.753] | 0.095 [0.026, 0.211] |
| `max_glacier` | 0.619 [0.444, 0.736] | 0.584 [0.420, 0.722] | 0.140 [0.072, 0.247] | 0.619 [0.444, 0.736] | 0.584 [0.420, 0.722] | 0.711 [0.586, 0.802] | 0.702 [0.568, 0.783] | 0.163 [0.078, 0.252] |
| `top1_flare_v1` | 0.846 [0.825, 0.864] | 0.844 [0.822, 0.863] | 0.752 [0.719, 0.784] | 0.848 [0.828, 0.865] | 0.845 [0.824, 0.864] | 0.854 [0.833, 0.873] | 0.855 [0.835, 0.871] | 0.749 [0.705, 0.781] |
| `top1_flare_v2` | 0.882 [0.865, 0.897] | 0.880 [0.862, 0.897] | 0.802 [0.773, 0.828] | 0.885 [0.868, 0.899] | 0.882 [0.865, 0.898] | 0.891 [0.872, 0.905] | 0.891 [0.875, 0.903] | 0.794 [0.769, 0.825] |
| `max_flare_v2` | 0.893 [0.878, 0.905] | 0.892 [0.876, 0.904] | 0.818 [0.793, 0.841] | 0.893 [0.878, 0.905] | 0.892 [0.876, 0.904] | 0.899 [0.887, 0.911] | 0.899 [0.887, 0.910] | 0.810 [0.778, 0.838] |
| `top1_ranker_raw` | 0.577 [0.523, 0.622] | 0.567 [0.514, 0.614] | 0.378 [0.322, 0.431] | 0.584 [0.530, 0.627] | 0.572 [0.518, 0.618] | 0.597 [0.541, 0.638] | 0.595 [0.535, 0.627] | 0.370 [0.329, 0.437] |
| `max_ranker_raw` | 0.603 [0.554, 0.641] | 0.596 [0.548, 0.638] | 0.424 [0.375, 0.466] | 0.603 [0.554, 0.641] | 0.596 [0.548, 0.638] | 0.618 [0.566, 0.660] | 0.612 [0.565, 0.651] | 0.423 [0.370, 0.461] |
| `top1_frag_v2` | 0.005 [-0.075, 0.134] | 0.001 [-0.079, 0.128] | 0.000 [-0.034, 0.014] | 0.016 [-0.065, 0.137] | 0.008 [-0.068, 0.134] | -0.005 [-0.089, 0.110] | -0.004 [-0.088, 0.106] | 0.000 [-0.039, 0.000] |
| `top1_formula_llr` | -0.298 [-0.683, 0.141] | -0.299 [-0.684, 0.141] | -0.949 [-1.261, -0.699] | -0.298 [-0.683, 0.141] | -0.299 [-0.684, 0.141] | -0.138 [-0.414, 0.125] | -0.138 [-0.414, 0.125] | -0.812 [-1.040, -0.521] |
| `top1_formula_rank` | 1 [1, 1] | 1 [1, 1] | 2 [1, 5] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] | 2 [1, 4.25] |
| `top1_lib_promoted` (%) | 28.16% | 28.16% | 0.00% | 0.00% | 0.00% | 25.90% | 25.90% | 0.00% |

### 1.2 Separating (A) Answer Present vs (B) Answer Deleted (Cause 1)

#### Single-Feature AUROCs (lower value -> Cause 1, except `top1_formula_rank` / `top1_lib_sim_filled` higher)

| Feature | NP04 `noref` | Enveda `noref` | GNPS `noref` | NP04 `nolib` | Enveda `nolib` | GNPS `nolib` |
|---|---:|---:|---:|---:|---:|---:|
| `margin_1_5` | 0.5876 | 0.6273 | 0.6576 | 0.6190 | 0.6694 | 0.6721 |
| `score_margin_1_2` | 0.5977 | 0.6255 | 0.6605 | 0.5977 | 0.6255 | 0.6605 |
| `top1_score` | 0.5854 | 0.6267 | 0.6434 | 0.5963 | 0.6471 | 0.6471 |
| `margin_1_2` | 0.5679 | 0.5854 | 0.6361 | 0.5977 | 0.6255 | 0.6605 |
| `top1_glacier` | 0.5406 | 0.5370 | 0.5734 | 0.5469 | 0.5456 | 0.5759 |
| `top1_ranker_raw` | 0.5351 | 0.5359 | 0.5448 | 0.5428 | 0.5498 | 0.5459 |
| `max_glacier` | 0.5313 | 0.5248 | 0.5643 | 0.5313 | 0.5248 | 0.5643 |
| `max_ranker_raw` | 0.5233 | 0.5273 | 0.5293 | 0.5233 | 0.5273 | 0.5293 |
| `top1_flare_v2` | 0.5221 | 0.5003 | 0.5511 | 0.5262 | 0.5058 | 0.5527 |
| `top1_flare_v1` | 0.5196 | 0.4967 | 0.5521 | 0.5231 | 0.4996 | 0.5538 |
| `max_flare_v2` | 0.5159 | 0.5088 | 0.5360 | 0.5159 | 0.5088 | 0.5360 |
| `top1_frag_v2` | 0.5081 | 0.5007 | 0.5314 | 0.5077 | 0.5005 | 0.5324 |
| `top1_formula_llr` | 0.5003 | 0.5000 | 0.5033 | 0.5003 | 0.5000 | 0.5032 |

#### 5-Fold CV Logistic Regression — Full Feature Set (Stratified)

| Stratum | Mode | `n+ / n-` | AUROC [95% CI] | TPR @ 10% FPR | TPR @ 20% FPR | Prec @ 50% Rec (38% prev) |
|---|---|---:|---:|---:|---:|---:|
| **NP04 all** | `noref` | 980 / 980 | **0.6658** [0.6516, 0.6786] | 0.238 | 0.387 | 0.528 |
| Enveda | `noref` | 166 / 166 | **0.7497** [0.7135, 0.7854] | 0.368 | 0.518 | 0.680 |
| TIMS Bench | `noref` | 17 / 17 | 0.6401 [0.5294, 0.7785] | 0.235 | 0.353 | 0.625 |
| Public NP | `noref` | 797 / 797 | 0.6501 [0.6353, 0.6661] | 0.207 | 0.374 | 0.503 |
| NP04 `<500 Da` | `noref` | 781 / 781 | 0.6707 [0.6569, 0.6866] | 0.243 | 0.394 | 0.524 |
| NP04 `>=500 Da` | `noref` | 199 / 199 | 0.6474 [0.6198, 0.6770] | 0.206 | 0.347 | 0.520 |
| NP04 `top1_lib_promoted=False` | `noref` | 704 / 704 | **0.7247** [0.7065, 0.7417] | 0.304 | 0.477 | 0.592 |
| NP04 `top1_lib_promoted=True` | `noref` | 276 / 276 | **0.4962** [0.4911, 0.5000] | 0.091 | 0.192 | 0.383 |
| Enveda `top1_lib_promoted=False` | `noref` | 123 / 123 | **0.8307** [0.7923, 0.8684] | 0.553 | 0.642 | 0.792 |
| Enveda `top1_lib_promoted=True` | `noref` | 43 / 43 | **0.5046** [0.4878, 0.5235] | 0.116 | 0.186 | 0.399 |
| GNPS (5-fold CV) | `noref` | 1972 / 1972 | 0.7202 [0.7083, 0.7324] | 0.286 | 0.475 | 0.589 |
| GNPS (NP04 zero-shot transfer) | `noref` | 1972 / 1972 | 0.6976 [0.6852, 0.7098] | 0.317 | 0.462 | 0.574 |
| **NP04 all** | `nolib` | 980 / 980 | **0.6862** [0.6701, 0.7007] | 0.251 | 0.433 | 0.557 |
| Enveda | `nolib` | 166 / 166 | **0.7738** [0.7339, 0.8124] | 0.410 | 0.572 | 0.665 |
| Public NP | `nolib` | 797 / 797 | 0.6684 [0.6500, 0.6858] | 0.242 | 0.398 | 0.538 |
| NP04 `<500 Da` | `nolib` | 781 / 781 | 0.6961 [0.6797, 0.7128] | 0.263 | 0.457 | 0.575 |
| NP04 `>=500 Da` | `nolib` | 199 / 199 | 0.6495 [0.6187, 0.6822] | 0.201 | 0.327 | 0.530 |
| GNPS (5-fold CV) | `nolib` | 1972 / 1972 | 0.7285 [0.7158, 0.7416] | 0.322 | 0.489 | 0.593 |

#### Critical Forensic Decomposition: Prior vs Zero-Prior Pure-Spectral Signal (`A vs B`)

Inspecting the full-LR coefficients on `NP04 noref` revealed negative weight on `top1_score` (`-1.333`) paired with *positive* weights on `top1_glacier` (`+0.333`), `top1_flare_v2` (`+0.304`), `top1_formula_llr` (`+0.338`), and `top1_ranker_raw` (`+0.193`) — algebraically cancelling out spectral + formula terms to recover `-top1_prior`:

| Detector Variant | NP04 `noref` | Enveda `noref` | GNPS `noref` | NP04 `nolib` | Enveda `nolib` | GNPS `nolib` |
|---|---:|---:|---:|---:|---:|---:|
| **`-top1_prior` alone** (database/literature prior) | **0.6462** | **0.7234** | 0.6439 | **0.6629** | **0.7536** | 0.6460 |
| **`-top1_sp` alone** (pure spectral score, zero prior) | 0.5483 | 0.5543 | 0.5817 | 0.5563 | 0.5705 | 0.5847 |
| **`-sp_margin_1_2` alone** (pure spectral margin) | 0.5193 | 0.5713 | 0.5319 | 0.5193 | 0.5713 | 0.5319 |
| **LR: zero-prior pure spectral only** | 0.5492 | 0.5658 | 0.5818 | 0.5817 | 0.5961 | 0.5905 |
| **LR: zero-prior pure spectral + pure spectral margins** | **0.5569** | **0.5789** | **0.5953** | **0.5792** | **0.5819** | **0.5976** |
| **LR: full features (recovers `-top1_prior`)** | 0.6658 | 0.7497 | 0.7202 | 0.6862 | 0.7738 | 0.7285 |

#### False-Positive Flag Rate on Solved Place-1 Core (`place_A == 1`)

| Dataset & Detector | Solved Place-1 (`n/N`) | @ 50% Rec: Overall FPR | **@ 50% Rec: Solved-Top1 FPR** | @ 50% Rec: Unsolved (`>1`) FPR | @ 75% Rec: Overall FPR | **@ 75% Rec: Solved-Top1 FPR** |
|---|---:|---:|---:|---:|---:|---:|
| NP04 `noref` (Full LR) | 549 / 980 (56.0%) | 27.5% | **11.5%** | 47.8% | 52.1% | **35.0%** |
| Enveda `noref` (Full LR) | 114 / 166 (68.7%) | 15.7% | **7.0%** | 34.6% | 38.6% | **29.8%** |
| Public NP `noref` (Full LR) | 423 / 797 (53.1%) | 30.4% | **12.5%** | 50.5% | 54.5% | **35.0%** |
| GNPS `noref` (Full LR) | 1,208 / 1,972 (61.3%) | 21.4% | **10.0%** | 39.3% | 43.0% | **25.3%** |
| NP04 `nolib` (Full LR) | 682 / 980 (69.6%) | 24.5% | **14.4%** | 47.7% | 49.2% | **37.2%** |
| Enveda `nolib` (Full LR) | 141 / 166 (84.9%) | 15.7% | **12.1%** | 36.0% | 33.1% | **27.0%** |
| **NP04 `noref` (Zero-Prior Pure-Spectral LR)** | 549 / 980 (56.0%) | 40.6% | **34.8%** | 48.0% | 68.4% | **63.9%** |
| **NP04 `nolib` (Zero-Prior Pure-Spectral LR)** | 682 / 980 (69.6%) | 39.5% | **34.8%** | 50.3% | 65.5% | **60.7%** |

### 1.3 Separating (B) Cause 1 (Formula Intact) vs (C) Cause 2 (Formula Deleted)

Note: First, `333 / 980 (34.0%)` of NP04 molecules (`63 / 166 = 38.0%` Enveda) have **0 remaining candidates** after deleting the true formula. Among matched pairs with remaining candidates (`n=400` NP04 GLACIER-scored shortlist pairs; `n=647` NP04 all-remaining pairs using only non-GLACIER features):

| Evaluation (`noref`; `nolib` nearly identical) | NP04 AUROC [95% CI] | Enveda AUROC | GNPS AUROC |
|---|---:|---:|---:|
| **5-fold CV LR (`glacier_scored_matched`, NP04 `n=400`, Env `n=72`, GNPS `n=1398`)** | **0.9840** [0.9768, 0.9903] | **0.9971** | **0.9258** |
| **5-fold CV LR (`all_remaining_matched`, no GLACIER, NP04 `n=647`, Env `n=103`, GNPS `n=1625`)** | **0.9851** [0.9802, 0.9893] | **0.9960** | **0.9238** |
| Single feature: `top1_score` (`glacier_scored_matched`) | 0.9708 [0.9591, 0.9799] | — | — |
| Single feature: `max_flare_v2` (`glacier_scored_matched`) | **0.9539** [0.9410, 0.9664] | — | — |
| Single feature: `max_ranker_raw` (`glacier_scored_matched`) | **0.9440** [0.9316, 0.9557] | — | — |
| Single feature: `max_glacier` (`glacier_scored_matched`) | **0.8974** [0.8763, 0.9151] | — | — |
| Single feature: `top1_formula_llr` (`glacier_scored_matched`) | **0.7528** [0.7309, 0.7737] | — | — |

---

## Experiment 2 — Chemical Closeness When Answer Is Deleted (Measured)

Condition (B) Answer Deleted, recomputed `wave_d_s4` rankings, stereo-stripped RDKit mols (`Morgan ECFP4 r=2, 2048 bits`; Bemis-Murcko & generic scaffolds; `rdFMCS` `ringMatchesRingOnly=True, completeRingsOnly=True, timeout=1s` on 100% of NP04 `n=980` + 300 seeded GNPS sample).

### 2.1 `noref` Mode (Primary)

| Slice | `N` | Exact Formula Top1 / Top5 / Top25 | Tanimoto Med Top1 / Top5 / Top25 | Best-Top5 Tan `>=.6 / .7 / .8 / .9` | Murcko Scaf Top1 / Top5 | Generic Scaf Top1 / Top5 | Regioisomer Top5 (`FK+Scaf` / `FK+Tan>=.75`) | Ring-Complete MCS Diff Top5 Med [IQR] (`<=2 / <=4` atoms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Enveda** | 166 | 100.0 / 100.0 / 100.0% | 0.616 / **0.717** / 0.744 | 76.5 / **53.6** / 27.1 / 7.8% | 48.2 / **76.5%** | 56.6 / **84.9%** | **76.5%** / 39.2% | **1.0** [1.0, 3.0] (**74.1%** / **84.3%**) |
| TIMS Bench | 17 | 100.0 / 100.0 / 100.0% | 0.500 / 0.667 / 0.685 | 70.6 / 23.5 / 11.8 / 0.0% | 11.8 / 52.9% | 41.2 / 82.3% | 52.9% / 11.8% | 2.0 [1.0, 4.0] (52.9% / 76.5%) |
| Public NP | 797 | 98.9 / 99.2 / 99.8% | 0.549 / 0.667 / 0.703 | 64.0 / 43.9 / 20.3 / 6.8% | 39.4 / 58.7% | 44.9 / 66.0% | 58.7% / 31.0% | 2.0 [1.0, 9.0] (52.6% / 60.5%) |
| **NP04 all** | **980** | **99.1 / 99.4 / 99.8%** | 0.558 / **0.676** / 0.709 | 66.2 / **45.2** / 21.3 / 6.8% | 40.4 / **61.6%** | 46.8 / **69.5%** | **61.6%** / 32.0% | **2.0** [1.0, 8.0] (**56.2%** / **64.8%**) |
| NP04 `<500 Da` | 781 | 99.9 / 99.9 / 100.0% | 0.535 / 0.650 / 0.688 | 62.6 / 37.5 / 14.6 / 4.2% | 43.0 / 64.5% | 50.1 / 73.5% | 64.5% / 24.3% | 2.0 [1.0, 6.0] (60.0% / 69.4%) |
| NP04 `>=500 Da` | 199 | 96.0 / 97.5 / 99.0% | 0.719 / **0.791** / 0.807 | 80.4 / **75.4** / 47.7 / 17.1% | 30.1 / 50.2% | 34.2 / 53.8% | 50.2% / **62.3%** | 7.0 [1.0, 12.0] (41.2% / 46.7%) |
| GNPS all | 1,972 | 93.4 / 96.8 / 98.7% | 0.553 / 0.649 / 0.675 | 58.8 / 37.3 / 12.2 / 1.7% | 43.1 / 59.1% | 49.4 / 65.8% | 59.0% / 26.0% | 3.0 [1.0, 10.0] (47.7% / 58.0%) |
| GNPS `<500 Da` | 1,477 | 95.5 / 98.3 / 99.5% | 0.542 / 0.638 / 0.673 | 58.4 / 35.4 / 10.5 / 1.5% | 44.1 / 61.8% | 51.1 / 68.9% | 61.8% / 23.1% | 3.0 [1.0, 8.0] (49.5% / 61.3%) |
| GNPS `>=500 Da` | 495 | 87.3 / 92.1 / 96.4% | 0.610 / 0.671 / 0.680 | 59.8 / 42.8 / 17.2 / 2.4% | 40.2 / 51.3% | 44.4 / 56.6% | 50.9% / 34.5% | 6.0 [1.0, 15.0] (42.3% / 48.7%) |

- **`nolib` mode:** Nearly identical (NP04 Top-1 Tanimoto `0.571` vs `0.558`; Best-Top5 Tanimoto `0.679` vs `0.676`; Enveda Best-Top5 `0.721` vs `0.717`; NP04 Best-Top5 Murcko `61.6%`, ring-complete MCS med `2.0` heavy atoms).
- **Cyclic-only Murcko scaffold match (`noref`):** NP04 `59.5%` Top-5 (`37.9%` Top-1, `919/980` cyclic); Enveda `75.6%` Top-5 (`46.3%` Top-1, `160/166` cyclic).
- **1-step biochemical edit rate (`±CH2`, `±O`, `±H2`, `±H2O`, `±CO`, `±C2H2O`, `±C6H10O5`, `±C6H8O6`, `±SO3`, `±HPO3`, `±NH`, `±CH2O`) with Tanimoto `>= 0.60`:** **0.0%** across every dataset and mode (and **0.0%** even without the Tanimoto filter). Max `|Δmass|` across all Top-25 candidates is `0.036 Da` (strictly exact-mass `±15 ppm` isobaric formula candidates; only `4.4%` of NP04 and `1.2%` of Enveda have any different-formula candidate in Top-5, and `0.0%` of those have Tanimoto `>= 0.60`).
- **Unconstrained default `rdFMCS` (`completeRingsOnly=False`) note:** Under-reports edit distance (`NP04` Top-5 med `1.0`, `74.8% <= 2`) because it cuts rings open into acyclic chains; ring-preserving `rdFMCS` (`completeRingsOnly=True`) reported above is chemically faithful (`NP04` med `2.0`, `56.2% <= 2`; `Enveda` med `1.0`, `74.1% <= 2`; timeout rate `20.1%` overall, `11.7%` `<500 Da`, `53.3%` `>=500 Da`).

### 2.2 Ten Concrete Examples from `Enveda unseen` (`noref` Deleted)

| # | Molecule ID | Mass / Formula | Same FK / Scaf | Tan1 / Tan5 | rcMCS Diff1 / 5 | LibProm B | GLACIER `A->B` | FLARE v2 `A->B` | Deleted True SMILES -> Remaining Top-1 SMILES |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `ev-b0f5d46910a59904` | 314.1 / `C17H14O4S` | Y / Y | 1.000 / 1.000 | 1 / 1 | N | 0.512 -> 0.514 | 0.893 -> 0.891 | `CS(=O)(=O)c1ccc(C2=C(c3ccccc3)C(=O)OC2)cc1` -> `CS(=O)(=O)C1=CC=C(C=C1)C2=C(COC2=O)C3=CC=CC=C3` |
| 2 | `ev-8f950b5f70ae0b2a` | 358.1 / `C20H22O6` | Y / Y | 0.905 / 0.905 | 1 / 1 | N | 0.839 -> 0.854 | 0.906 -> 0.906 | `COc1cc(CC2COC(=O)C2Cc2ccc(O)c(OC)c2)ccc1O` -> `COc1ccc(CC2COC(=O)C2Cc2ccc(O)c(OC)c2)cc1O` |
| 3 | `ev-b261856a0ef0c738` | 424.2 / `C24H24O7` | Y / Y | 0.862 / 0.862 | 6 / 1 | N | 0.612 -> 0.597 | 0.910 -> 0.909 | `COC(=O)C1(Cc2ccc(O)c(CC=C(C)C)c2)OC(=O)C(O)=C1c1ccc(O)cc1` -> `COC(=O)C1(Cc2ccc(CC=C(C)C)c(O)c2)OC(=O)C(O)=C1c1ccc(O)cc1` |
| 4 | `ev-553133c960abcdee` | 868.5 / `C45H72O16` | Y / N | 0.976 / 0.976 | 10 / 0* | N | 0.691 -> 0.700 | 0.907 -> 0.905 | Steroidal triglycoside (rhamnose attachment isomer on glucose O-2 vs O-4) |
| 5 | `ev-2fbe21c90b124d4c` | 1108.6 / `C54H92O23` | Y / N | 0.899 / 0.975 | 11 / 1 | N | 0.531 -> 0.509 | 0.878 -> 0.878 | Ginsenoside tetraglycoside (glucose linkage O-6 vs O-2) |
| 6 | `ev-ef54c11f2f06a0c6` | 504.4 / `C30H48O6` | Y / Y | 0.647 / 0.746 | 22 / 1 | N | 0.657 -> 0.610 | 0.854 -> 0.864 | Pentacyclic triterpenoid acid (hydroxyl/methyl positional isomer) |
| 7 | `ev-9929a8ba4a625a7a` | 280.2 / `C16H24O4` | Y / Y | 0.646 / 0.646 | 1 / 1 | N | 0.272 -> 0.291 | 0.851 -> 0.845 | `CC1CCCC=CC2CC(O)CC2C(O)C=CC(=O)O1` -> `CC1CCCC=CC2C(O)CCC2C(O)C=CC(=O)O1` |
| 8 | `ev-6d9c1e40b1f17c76` | 1078.6 / `C53H90O22` | Y / N | 0.917 / 0.964 | 8 / 0* | Y | 0.573 -> 0.573 | 0.867 -> 0.867 | Ginsenoside (wrong isomer promoted by `noref` library hit; pyranose vs furanose pentose) |
| 9 | `ev-b72668f097fc8f4d` | 394.1 / `C23H22O6` | Y / N | 0.128 / 0.189 | 18 / 18 | N | 0.410 -> 0.410 | 0.858 -> 0.858 | `C=C(C)C1Cc2c(ccc3c2OC2COc4cc(OC)c(OC)cc4C2C3=O)O1` -> `CC1Oc2cc3oc4c(O)c5c(cc4c(=O)c3c(O)c2C1(C)C)C=CC(C)(C)O5` |
| 10 | `ev-4316c4acc44a58b0` | 430.1 / `C22H22O9` | Y / N | 0.925 / 0.925 | 12 / 12 | N | 0.817 -> 0.772 | 0.895 -> 0.903 | `COc1ccc(-c2coc3cc(OC4OC(CO)C(O)C(O)C4O)ccc3c2=O)cc1` -> `COc1ccc2c(=O)c(-c3ccc(OC4OC(CO)C(O)C(O)C4O)cc3)coc2c1` |

*(Full SMILES for all 10 examples are stored in `exp1_exp2_results.json`; `0*` in Top-5 indicates a stereoisomer/anomer with identical 2D connectivity present in Top-5.)*

---

## Interpretations (Strictly Separated From Measured Numbers Above)

1. **Why pure-spectral Cause-1 detection is hard (`AUROC ~0.55–0.60`), whereas Cause-1 vs Cause-2 separation is near-perfect (`AUROC 0.984`):**
   - Experiment 2 directly explains Experiment 1: when the true molecule is missing from the index but its molecular formula is intact (Cause 1), `wave_d_s4` almost always retrieves the **exact true formula (`99.1–100%`)** and very close **constitutional/regioisomers** (`61.6%` NP04 / `76.5%` Enveda share the exact Bemis-Murcko scaffold in Top-5; median ring-complete heavy-atom edit distance is just `1–2` heavy atoms). Because a 1-atom substituent shift on the same scaffold produces nearly indistinguishable MS2 predictions, GLACIER, FLARE, and the contrastive ranker barely drop (`top1_glacier` `0.571 -> 0.534`, single-feature AUROC `0.54`).
   - By contrast, when the true formula is absent (Cause 2), every remaining candidate has a wrong elemental formula (`CN4 <-> H4O4`, etc.) and its simulated/predicted MS2 collapses (`top1_glacier` `0.534 -> 0.089`, `max_flare_v2` AUROC `0.954`, combined LR AUROC `0.984` on NP04 / `0.997` on Enveda, plus `34%` have zero remaining candidates).
2. **Critical OOD warning on the full-LR `0.666 / 0.750` Cause-1 AUROC:**
   - Almost all of the gain of the full 16-feature LR (`0.666` NP04 / `0.750` Enveda) over zero-prior pure-spectral LR (`0.557` NP04 / `0.579` Enveda) comes from algebraically isolating `-top1_prior` (literature/database popularity of rank-1, AUROC `0.646` NP04 / `0.723` Enveda alone). On dev sets, true answers are well-documented library standards with high `prior`, whereas deleted-answer runner-ups are less popular isomers. On a hidden test set containing novel/rare natural products (low `prior` even when in-index), a prior-driven Cause-1 detector risks misclassifying rare real natural products as out-of-index.
3. **Strong implication for generative / local-edit Cause-1 rescue:**
   - Even without a reliable zero-prior gate to suppress retrieval on `place_A == 1` queries, the remaining Top-5 guesses under Cause 1 are **extraordinarily close starting points** for **same-formula constitutional/regioisomer generation** (moving 1–2 substituents on the exact scaffold for `<500 Da` molecules, or re-attaching a monosaccharide/glycoside linkage for `>=500 Da` natural products where Top-5 Tanimoto hits median `0.791`, `75.4% >= 0.70`).
   - Conversely, **mass-shifted 1-step biochemical edits (`±CH2`, `±O`, `±H2O`, etc.) never appear in Top-5 (`0.0%`)** because `wave_d_s4` strictly filters candidates to `±15 ppm` exact-mass formulas; any rescue strategy relying on `±CH2`/`±O` analogues would need to query an **analogue library search** (mass-shifted spectral matching), not the Top-5 exact-mass shortlist.
   - Because pure-spectral Cause-1 detection cannot cleanly separate A from B without risking `34.8%` FP on the solved Place-1 core (at 50% recall), any generated candidate should **compete inside the top-K ranking (e.g. slots 2–25 or scored cleanly by GLACIER/FLARE/Ranker)** rather than hard-replacing Rank #1 via a noisy detector gate.
