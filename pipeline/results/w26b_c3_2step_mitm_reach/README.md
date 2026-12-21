# Wave 26B (`w26b-c3-2step-mitm-reach`) — Exact-Mass 2-Step MITM v2 + Calibrated timsTOF PPM + Dedicated 2-Step Quota Slots on Clean Tier-0/1 Parents

**Status:** Phase 1 + Phase 2 + Wave 27A (`main@2c178ee3`) `0-CU` coupling check complete. **Final recommendation: DO NOT WIRE atop `w27a`; ARCHIVE cleanly as `INCONCLUSIVE`.**

## 1. Executive Summary (Phase 1 + Phase 2 + Wave 27A Coupling Check)

Wave 26B replaces Wave 24B's narrow Top-20 2-step cascades (`w24b_u2`) with unrestricted deduplicated **2-step MITM v2** (`1,592` deduplicated 2-step deltas on clean `1,113,305` Tier-0/1 Bioactive parents, `0` Tier-2 PubMed parents), **calibrated timsTOF `±5.0 ppm` + `mass_gauss`**, and **dedicated tautomer-deduplicated 2-step quota slots** (`K25_Q4` at exact `K=25`, `0` extra Stage-2 GPU cost; `K30_Q5` at `K=30`, `<= 4.63 h` Kaggle `2× T4`).

- **Pure Class 3 Recovery (Standalone Stage-2 OOF MRR@25, `n = 1,175`, `n_boot = 10,000` vs `w24b_u2`) — STATISTICALLY SIGNIFICANT BREAKTHROUGH:**
  - Under W24B's Stage-2 scorer (`regime_blind_oof`): `K25_Q4` lifts 3A `+0.01468` (`[+0.00717, +0.02156]`) and 3B `+0.01052` (`[+0.00270, +0.01788]`); `K30_Q5` lifts 3A `+0.01928` and 3B `+0.01579` (`NP-637` 3B `+0.01976`).
  - Under merged Wave 27A's 21-weight `C1_centered_3a_only` scorer: `K25_Q4` STILL lifts 3A `+0.01259` (`[+0.00511, +0.01943]`) / `+0.01067` (OOF refit) and 3B `+0.01160` (`[+0.00381, +0.01865]`) / `+0.01141` (OOF refit); `K30_Q5` lifts 3A `+0.01551` and 3B `+0.01425` (`NP-637` 3B `+0.01784`).
- **Coupled `boardsim_ac dev_2_3` Directly Atop Merged Wave 27A (`main@2c178ee3`, `n_boot = 10,000`, BOTH `base_0501` AND `base_0501_w22b`) — CLEAR NEGATIVE ON ALL 3 RANK-1 FLAGSHIP MODES:**
  - Exact `0.00000` `w27a` baseline parity verified on all 8/8 `w24b` numbers (`flag 0.51930 / 0.51936`, `frnt 0.51930 / 0.51965`, `t275 0.51973 / 0.51980`, `k1 0.51478 / 0.51485`, `max_weight_diff = 0.000000`).
  - On ALL THREE `w27a` Rank-1 modes (`flag`, `frnt`, `t275`), BOTH `K25_Q4` AND `K30_Q5` **regress `boardsim_ac` `m7` AND `m6_sub1`** vs `w24b + w27a` under BOTH frozen `w27a` weights AND 5-fold OOF refit, BOTH unedited (`H_top1 = 4` on `K25_Q4`, `H_top1 = 19` on `K30_Q5`) AND with `r1_require_1step=True` (`K25_Q4`: `m7 = -0.00049` to `-0.00128`; `K30_Q5`: `m7 = -0.00099` to `-0.00263`)!
  - Even on the strict KEEP1 twin (`v2_u2_c1_sufmax2_k1`), `m7` is only `+0.00031` to `+0.00040` (95% CI `[-0.00019, +0.00059]`, crossing zero, with `Class 2B = -0.00133` to `-0.00175`), despite Real `NP-637` Class 3B still gaining `+0.0049` to `+0.0117` (`CI > 0`).
  - **Root cause:** `w27a`'s `sufmax_v2` relies on precision-sensitive `t0_gf05` (`+0.5*g2/0.10 + 0.5*fiora/0.10`) and virtual self-confidence gap `gap_p2 = score_p2(v0) - score_p2(v1)`. Flooding Top-25/30 with 4–5 dedicated 2-step MITM quota slots creates high-scoring 2-step isomers that dilute `Class 2B` (`-0.00383` to `-0.00644` vs `w27a`'s `+0.00063`) and compress `gap_p2` on `Class 3A` (`-0.00044` to `-0.00351`), erasing `w27a`'s precision advantage.
  - **Decision:** Do NOT wire `w26b` atop `w27a`; archive cleanly as `INCONCLUSIVE`.

*(Pre-`w27a` coupling vs `w22b + w24b + w26c` is retained below in Sections 4–5 for completeness.)*

## 2. Phase-1 Stage-1 Results & Pre-GPU Verification (`0.0 CU`, Opus Audit `PASS`)

Exact literal `mass_vnp.py` enumeration on `1,113,305` clean Tier-0/1 parents (`0` Tier-2, `149.61 MiB <= 180 MiB`, `3,358.4` cands/mol, `max_surviving_3b_parent_tanimoto = 0.719512 < 0.72`, `0` eval reads in `mitm_v2_catalog.json`, `0` `final_slice_t1` overlap):

| Policy | Cands/Mol | Proj Kaggle `2× T4` | 3A Pool / R@K | 3A Rel vs `w24b` | Enveda 3A | 3B Pool / R@K (Blind) | 3B Rel vs `w24b` (95% CI) | Enveda 3B | TIMS 3B | Real-NP 637 3B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`w24b_u2` (shipped `main`)** | 2,890.0 | 3.92 h | 48.43% / 42.64% | — | 94.29% | 35.15% / 30.47% | — | 80.95% (85/105) | 92.31% | 48.35% |
| **`K25_Q4` (exact `K=25`)** | 3,358.4 | **4.31 h** | 53.02% / **45.11%** | **+5.79%** | **96.19%** | 40.17% / **32.94%** | **+8.10%** `[+0.0101, +0.0372]` | **88.57%** (+8) | **92.31%** | **50.86%** |
| **`K30_Q5` (`K=30` stretch)** | 3,358.4 | **4.63 h** | 53.02% / **45.45%** | **+6.59%** | **96.19%** | 40.17% / **33.62%** | **+10.34%** `[+0.0182, +0.0434]` | **88.57%** (+8) | **92.31%** | **51.96%** |

- 20-mol stratified literal production parity (`prod_phase2_parity_report.json`): `0/1,800` provenance diffs (`0.000e+00`), `sym_diff = 0` on `20/20` mols, `1.000000` Jaccard (`20/20` exact order).
- 4-way T4 cache invariance (`W19A`/`W20C`/`W23B`/`W24B`, 6/6 pairs): `0.000e+00`, `67.46%` reuse (`25,527 / 37,842`), `12,580` delta pass (`12,315` net-new + `265` 10-mol parity).

## 3. Phase-2 Colab `L4` Delta Scoring & 16/16 Parity (`phase2_delta_score_meta.json`, `phase2_parity_merge_report.json`)

- **Option-A Execution (`-s w26b-c3-2step-mitm-p2r2`, `NVIDIA L4`, `964.8s` GPU compute, `3.57 CU` spent, VM verified released `Active assignments: 0`):**
  - Stage 1 `per_scan_ens4.parquet` pre-scored locally on CPU (`0.0 CU`, `470.9s`, `max_abs <= 6.14e-06`, `r = 1.000000`).
  - Stages 2–6 on Colab `L4`: `FLARE v1/v2 + W13-C1` (`266.3s`), `GLACIER v2` (`227.8s`, `fp32 TF32 off`), `FIORA v2` (`62.3s`, `12,580/12,580` valid), and all 4 exact slate-matched `F7-AnaCross` bundles (`anacross_k25_3a/3b` + `anacross_3a/3b`, `92.5–110.2s` each, **`blind_max_abs == 0.0` on all 4/4 slates**, finite coverage `98.19%–98.55%`, 3A/3B distinctness `61.45%–63.78%`).
- **10-Molecule Cross-Architecture Parity (`n = 265` rows across `W19A`/`W20C`/`W23B`/`W24B`):** **`16/16` PASS**, `0 / 4,240` NaN mismatches, `r >= 0.999963` across all 16 channels (`<= 6.14e-06` on all 9 FP32 channels; `|mean_signed| <= 1.17e-04`, `mean_abs <= 7.69e-04` on `[0,1]` Ada-L4 vs Turing-T4 AMP channels).
- Merged table: `build/w26b_c3_2step_mitm_reach/top30_neural_scores_dev23.parquet` (`37,842` rows, `SHA-256 = b31cdd4547e759f6a24b41e294411ffc0cbe87b75e7d4c4e28f63e865c87d04e`).

## 4. Phase-2 Standalone Stage-2 OOF MRR@25 (`regime_blind_oof`, `n_boot = 10,000` vs `w24b_u2`)

| System | 3A ALL (n=1,175) | 3A Δ vs `w24b` (95% CI) | 3A Real NP-637 (Δ / CI) | 3A Enveda | 3B ALL (n=1,175) | 3B Δ vs `w24b` (95% CI) | 3B Real NP-637 (Δ / CI) | 3B Enveda | 3B COCO | 3B Analog |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`w24b_u2`** | 0.35533 | — | 0.54070 | 0.85924 | 0.24627 | — | 0.39965 | 0.67171 | 0.33545 | 0.06466 |
| **`w26b_mitm_k25q4`** | **0.37001** | **+0.01468** `[+0.00717, +0.02156]` | **0.55658** (`+0.01588` `[+0.00631, +0.02626]`) | **0.88311** | **0.25679** | **+0.01052** `[+0.00270, +0.01788]` | **0.41214** (`+0.01249` `[+0.00164, +0.02393]`) | **0.68615** | **0.34788** | **0.07281** |
| **`w26b_mitm_k30q5`** | **0.37461** | **+0.01928** `[+0.01194, +0.02684]` | **0.56029** (`+0.01959` `[+0.00958, +0.03077]`) | **0.88249** | **0.26206** | **+0.01579** `[+0.00843, +0.02352]` | **0.41942** (`+0.01976` `[+0.00919, +0.03133]`) | **0.68644** | **0.35726** | **0.07575** |

Under `nested_cond_oof`, 2-step-only answers in Top-K jump from `3` (`w24b_u2`) to `37` (`k25q4`, median `s_neural_virt = 29.30` vs 1-step `30.26`) and `39` (`k30q5`), lifting Enveda 3B MRR from `0.6825 -> 0.7024` (`k25q4`) / `0.7035` (`k30q5`).

## 5. Phase-2 Coupled `boardsim_ac dev_2_3` Evaluation (`base_0501_w22b`, `n_boot = 10,000`, `regime_blind_oof`)

All `w24b_u2` `sufmax` baselines match newly merged `w26c` (`main@b4c40ce3`) on **6/6** numbers to the 5th decimal place (`0.51405 / 0.51385 / 0.51623 / 0.51603 / 0.51686 / 0.51666`).

### 5A. Pre-Registered Unedited Placement Policies (`phase2_coupled_boardsim_report.json`)

| Policy (vs `w24b_u2` same policy) | `w24b` `m7` | `k25q4` `m7` | `k25q4` Δ `m7` (95% CI) | `k25q4` Δ `m6` | `k25q4` `H1` | `k25q4` Δ `NP637` `m7` | `k25q4` Δ Real `NP3B` (95% CI) | `k30q5` `m7` (Δ `m7`) | `k30q5` Δ Real `NP3B` (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `k1_r2r3_t30_k25` (legacy KEEP1) | 0.51260 | 0.51269 | +0.00009 `[-0.00011, +0.00015]` | +0.00016 | **0** | +0.00038 | — | 0.51252 (-0.00008) | — |
| `cal_r1_shipped_t9_lg60` | 0.51416 | 0.51425 | +0.00009 `[-0.00011, +0.00015]` | +0.00016 | **0** | +0.00052 | — | 0.51408 (-0.00008) | — |
| `cal_r1_nested_oof` | 0.51293 | 0.51346 | +0.00053 `[-0.00011, +0.00077]` | +0.00070 | **0** | +0.00034 | — | 0.51285 (-0.00008) | — |
| **`sufmax_k1_fixed` (8/8 PASS)** | 0.51405 | **0.51463** | **+0.00058** `[-0.00043, +0.00094]` | **+0.00076** | **0** | **+0.00089** | **+0.00452** `[+0.00032, +0.00921]` | 0.51424 (+0.00019) | **+0.00668** `[+0.00269, +0.01132]` |
| `sufmax_k1_nested_oof` | 0.51385 | **0.51444** | **+0.00059** `[-0.00043, +0.00093]` | **+0.00077** | **0** | -0.00004 | — | 0.51398 (+0.00013) | — |
| `sufmax_t30_fixed` (unedited) | 0.51623 | **0.51707** | **+0.00084** `[-0.00043, +0.00120]` | **+0.00114** | 4 (`0.0005`) | **+0.00103** | **+0.00609** `[+0.00084, +0.01238]` | 0.51624 (+0.00001) | **+0.00904** `[+0.00339, +0.01596]` |
| `sufmax_t30_nested_oof` (unedited) | 0.51603 | **0.51687** | **+0.00084** `[-0.00043, +0.00119]` | **+0.00115** | 4 (`0.0005`) | -0.00078 | — | 0.51597 (-0.00006) | — |
| `sufmax_t20_fixed` (unedited) | 0.51686 | **0.51770** | **+0.00084** `[-0.00043, +0.00120]` | **+0.00114** | 4 (`0.0005`) | **+0.00121** | **+0.00766** `[+0.00143, +0.01513]` | 0.51687 (+0.00001) | **+0.01061** `[+0.00397, +0.01857]` |
| `sufmax_t20_nested_oof` (unedited) | 0.51666 | **0.51721** | **+0.00055** `[-0.00043, +0.00083]` | **+0.00079** | 4 (`0.0005`) | -0.00148 | — | 0.51631 (-0.00035) | — |

Per-stratum deltas on `sufmax_t30_fixed` (`w26b_mitm_k25q4` vs `w24b_u2`): `Class 1 = 0.00000`, `Class 2A = -0.00003`, `Class 2B = -0.00185` (`-0.00125` from the single `H1` molecule), `Class 3A = +0.00536`, `Class 3B = +0.00140`, `Enveda = 0.00000`, `TIMS Bench = 0.00000`. Identical deltas hold on `base_0501` (`0.51205 -> 0.51289` on `sufmax_t30_fixed`, `0.51268 -> 0.51352` on `sufmax_t20_fixed`).

### 5B. Post-Hoc Diagnostic: 1-Line Physical Guard `r1_require_1step=True` (`phase2_posthoc_diagnostics.json`)

Restricting Rank-1 promotion to `any_1step == True` (while letting all 2-step MITM candidates compete freely at Ranks 2–25 via `sufmax`) leaves shipped `w24b_u2` **bit-identical (`0.00000`)** across all 4 policies, eliminates **4/4 (`100%`)** of `H_top1` harms, and restores **8/8 Keep Gates PASS**:

| Guarded Policy (vs unedited `w24b_u2`) | `k25q4` `m7` (Δ / 95% CI) | `k25q4` `H1` | `k25q4` Δ `NP637` `m7` | `k25q4` Δ Real `NP3B` (95% CI) | `k30q5` `m7` (Δ `m7`) | `k30q5` Δ `NP637` `m7` | `k30q5` Δ Real `NP3B` (95% CI) | Gates |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`sufmax_t30_fixed`** | **0.51681** (+0.00058 `[-0.00043, +0.00094]`) | **0** | **+0.00089** | **+0.00452** `[+0.00032, +0.00921]` | 0.51642 (+0.00019) | **+0.00130** | **+0.00747** `[+0.00290, +0.01308]` | **8/8 PASS** |
| `sufmax_t30_nested_oof` | 0.51661 (+0.00059 `[-0.00043, +0.00093]`) | **0** | -0.00004 | +0.00073 `[-0.00407, +0.00583]` | 0.51616 (+0.00013) | +0.00000 | +0.00143 `[-0.00418, +0.00789]` | 7/8 (`NP637`) |
| **`sufmax_t20_fixed`** | **0.51744** (+0.00058 `[-0.00043, +0.00094]`) | **0** | **+0.00089** | **+0.00452** `[+0.00032, +0.00921]` | 0.51705 (+0.00019) | **+0.00130** | **+0.00747** `[+0.00290, +0.01308]` | **8/8 PASS** |
| **`sufmax_t20_nested_oof`** | **0.51725** (+0.00059 `[-0.00043, +0.00093]`) | **0** | **+0.00037** | +0.00308 `[-0.00309, +0.01061]` | 0.51679 (+0.00013) | **+0.00042** | +0.00378 `[-0.00312, +0.01203]` | **8/8 PASS** |

## 6. Definitive `0-CU` Coupling Check Directly Atop Merged Wave 27A (`main@2c178ee3`, `n_boot = 10,000`)

Coupled BOTH `w26b_mitm_k25q4` and `w26b_mitm_k30q5` with Wave 27A's exact `C1_centered_3a_only` 21-weight scorer + `sufmax_v2` (`t0_gf05` + `gap_p2` + `a_np`) via `phase2_eval_w27a_coupling.py` -> `phase2_w27a_coupling_report.json` on BOTH `base_0501` (public all-time best `0.508` without `w22b`) AND `base_0501_w22b` (exact identical deltas on both bases; `8/8` `w24b + w27a` parity exact to 5 decimals).

| `w27a` Mode | Variant vs `w24b + w27a` | `base_0501` `m7` | `base_0501_w22b` `m7` | Δ `m7` [95% CI] | Δ `m6` | `H1` | `Ev` / `TB` / `C1` | `C2A` / `C2B` / `C3A` / `C3B` | Δ Real `NP3A` / `NP3B` [95% CI] |
|---|---|---:|---:|---|---:|---:|---|---|---|
| `flag` (`w24b`: `0.51512/0.51930`) | `K25_Q4` frozen uned. | 0.51418 | 0.51836 | **-0.00094** `[-0.00270, +0.00020]` | -0.00091 | 4 | +.00001 / .0 / +.00008 | +.00006 / **-.00540** / -.00107 / +.00003 | +.00353 / **+.00857** `[+.00167, +.01666]` |
| `flag` (`w24b`: `0.51512/0.51930`) | `K25_Q4` frozen `r1_1s` | 0.51393 | 0.51810 | **-0.00119** `[-0.00274, +0.00020]` | -0.00128 | **0** | +.00001 / .0 / +.00008 | +.00006 / **-.00415** / -.00351 / +.00003 | +.00196 / +.00465 `[-.00110, +.01062]` |
| `flag` (`w24b`: `0.51519/0.51936`) | `K25_Q4` OOF `r1_1s` | 0.51390 | 0.51808 | **-0.00128** `[-0.00279, +0.00017]` | -0.00139 | **0** | .0 / .0 / +.00008 | +.00003 / **-.00385** / -.00338 / -.00116 | +.00279 / **+.00494** `[+.00002, +.01012]` |
| `frnt` (`w24b`: `0.51512/0.51930`) | `K25_Q4` frozen `r1_1s` | 0.51438 | 0.51856 | **-0.00074** `[-0.00154, +0.00103]` | -0.00072 | **0** | +.00001 / .0 / +.00008 | +.00006 / **-.00415** / -.00098 / +.00003 | +.00091 / +.00360 `[-.00183, +.00905]` |
| `frnt` (`w24b`: `0.51548/0.51965`) | `K25_Q4` OOF `r1_1s` | 0.51426 | 0.51843 | **-0.00122** `[-0.00201, +0.00002]` | -0.00131 | **0** | .0 / .0 / +.00008 | +.00003 / **-.00385** / -.00302 / -.00116 | +.00096 / +.00266 `[-.00304, +.00828]` |
| `frnt` (`w24b`: `0.51548/0.51965`) | `K30_Q5` OOF `r1_1s` | 0.51287 | 0.51704 | **-0.00261** `[-0.00643, -0.00009]` | -0.00174 | 15 | -.00018 / .0 / +.00005 | **-.00340** / **-.00477** / -.00161 / -.00126 | +.00187 / **+.00597** `[+.00025, +.01225]` |
| `t275` (`w24b`: `0.51556/0.51973`) | `K25_Q4` frozen `r1_1s` | 0.51448 | 0.51865 | **-0.00108** `[-0.00180, +0.00009]` | -0.00114 | **0** | +.00001 / .0 / +.00008 | +.00006 / **-.00415** / -.00288 / +.00003 | +.00169 / +.00360 `[-.00183, +.00905]` |
| `t275` (`w24b`: `0.51562/0.51980`) | `K25_Q4` OOF `r1_1s` | 0.51460 | 0.51877 | **-0.00102** `[-0.00170, +0.00017]` | -0.00107 | **0** | .0 / .0 / +.00008 | +.00003 / **-.00385** / -.00193 / -.00116 | +.00095 / +.00461 `[-.00122, +.01102]` |
| `k1` (`w24b`: `0.51061/0.51478`) | `K25_Q4` frozen | 0.51101 | 0.51519 | **+0.00040** `[-0.00019, +0.00059]` | +0.00057 | **0** | +.00001 / .0 / +.00008 | +.00006 / -.00165 / +.00228 / +.00170 | +.00196 / **+.00517** `[+.00077, +.01007]` |
| `k1` (`w24b`: `0.51067/0.51485`) | `K30_Q5` OOF | 0.51102 | 0.51520 | **+0.00035** `[-0.00040, +0.00059]` | +0.00050 | **0** | -.00018 / .0 / +.00005 | +.00001 / -.00133 / +.00274 / +.00040 | +.00266 / **+.00723** `[+.00302, +.01215]` |

## 7. Scope Hygiene & Artifacts

- **Zero scope drift:** `pipeline/isomer_rank/stage.py` (`0` lines touched), `pipeline/config.py` (`996 < 1000` lines, `0` lines touched), `0` CASMI reads, `0` `sealed_1_3` reads, `0` `final_slice_t1` overlap, `0` Tier-2 parents, all Stage-1/Stage-2 weights `>= 0`, `0%` prior shrinkage.
- **Committed Phase-2 records & scripts:**
  - `phase2_delta_score_meta.json`, `phase2_parity_merge_report.json`
  - `phase2_eval_coupled_boardsim.py`, `phase2_coupled_boardsim_report.json`
  - `phase2_diagnostics.py`, `phase2_posthoc_diagnostics.json`
  - `phase2_eval_w27a_coupling.py`, `phase2_w27a_coupling_report.json`
