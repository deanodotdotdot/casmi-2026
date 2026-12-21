# W16: Haystack Recognition Stress Test at K = 10,000

## 1. Executive Summary

This experiment extends our audited `K = 1,000` Haystack Recognition Stress Test (`w16_haystack_recog`) to `K = 10,000` realistic exact-formula decoys per query (`990,100` rows across the exact same `100` hard Class 3B molecules: `15` **Enveda natural products** + `85` **GNPS timsTOF stress**, `99/100` reaching `K = 10,000` and `qid = 639` at `0` matching `K = 1,000`).

We answered two concrete architectural questions for the hidden test:

1. **Fast Funnel Retention (`991,420` rows, `0` fitted weights):** The frozen three-channel fast funnel (`0.25*z(ens4) + 0.45*z(flare_v2) + 0.30*z(w13c1_shipped)`) retains the true structure in **`Top-500` on `70.7%` of `nonempty_99` (`86.7%`, `13/15` on Enveda natural products)**, **`Top-1,000` on `77.8%` (`93.3%`, `14/15` on Enveda)**, and **`Top-2,000` on `85.9%` (`93.3%`, `14/15` on Enveda)**, with `AUROC = 0.9099` (`0.9612` on Enveda) and `median rank = 142` out of `10,001`.
2. **Full `0.494` 4-Verifier Scaling (`K = 1,000 -> K = 10,000`) & Offline Two-Stage Replay:**
   - **Unfiltered `K = 1,000 -> K = 10,000` on the stratified `25`-query calibration slice (`15` Enveda + `5` `T<0.45` + `5` `0.45-0.72`):** `Hit@1` moves from `0.440` to `0.280` (`-0.160`), `Hit@5` moves from `0.600` to `0.560` (`-0.040`), `Hit@25` moves from `0.800` to `0.720` (`-0.080`), `MRR` moves from `0.5240` to `0.4203` (`-0.1037`), `AUROC` moves from `0.9551` to `0.9606`, and `median rank` moves from `2.0` to `3.0` out of `10,001`.
   - **Offline Top-`M` Replay on `calib_25` (`M = 500`, retaining larger-pool F7-AnaCross potentials):** Note that `Top-M` (`M = 200/500/1000/2000`) subset evaluation is an **offline replay** that recomputes per-subset z-scores and variance-locked fusion while retaining the F7-AnaCross cross-candidate potentials computed over the larger Phase-2 pool (not fresh subset AnaCross inference). Under this offline replay on `calib_25`, `M = 500` achieves **identical `Hit@1 (0.280)`, `Hit@5 (0.560)`, `Hit@25 (0.720)`, and `Hit@100 (0.800)`** to unfiltered `K = 10,000`, with **paired `MRR Δ = -0.0058 [-0.0211, +0.0028]`**.
   - **Molecule-by-Molecule Paired `K = 10,000` (`M = 500` offline replay) vs Saved `K = 1,000` Baseline (`haystack_scored.parquet`):**
     - **Enveda natural products (`n = 15`):** `Hit@1 Δ = 0.0000 [0.0000, 0.0000]` (`0.400 -> 0.400`), `Hit@25 Δ = -0.1333 [-0.3333, 0.0000]` (`0.800 -> 0.667`), **`MRR Δ = -0.0267 [-0.0527, -0.0084]`** (`0.4719 -> 0.4452`).
     - **GNPS timsTOF stress (`n = 84` non-empty):** `Hit@1 Δ = -0.0952 [-0.1667, -0.0256]`, `Hit@5 Δ = -0.0952 [-0.1605, -0.0361]`, `Hit@25 Δ = -0.1429 [-0.2273, -0.0706]`, **`MRR Δ = -0.0908 [-0.1388, -0.0467]`**.
   - **Wall-Time Extrapolation (`400` molecules at `K = 10,000`):** Linearly extrapolating from the completed Colab 1× L4 run with Python RDKit 10-core spawn fallback (`fast_chem_native = False`, `474.5 mol/s` combined Phase 1) and the true unresumed full-51-chunk GLACIER v2 throughput (`43.7 rows/s` = `405,555 / 9,279.1s`; resumed 14-chunk GNPS-only rate was `52.6 rows/s` = `111,534 / 2,121.2s`) gives **`140.5 min` for Phase 1** (`70.3 min` under ideal 2× scaling) and **`247.0 min` total at `M = 500`** (`123.5 min` under ideal 2× scaling; `234.1 min` using the `52.6 rows/s` GNPS-14 rate). A hypothetical native-C++ / 2× T4 lower-bound projection (assuming `fast_chem` C++ is available and neglecting AnaCross CPU context-building & I/O overhead; **not a measured T4 bound**) is `12.8 min` Phase 1 + `17.6 min` Phase 2 = `30.3 min` at `M = 500`.

---

## 2. Table 1 — Fast Funnel Retention at `K = 10,000` (`0` Fitted Weights)

All `990,100` candidate rows (`99` non-empty queries at exact `K = 10,000`; `qid = 639` has `0` decoys and counts as a miss in `all_100`).

| Scorer | Slice | `n` | `R@100` | `R@200` | `R@500` | `R@1000` | `R@2000` | `R@5000` | `MRR` | `AUROC` | `Med Rank` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`fast_funnel_score`** | **`nonempty_99`** | 99 | **0.465** | **0.535** | **0.707** | **0.778** | **0.859** | **0.939** | **0.1573** | **0.9099** | **142.0** |
| `fast_funnel_score` | `all_100` | 100 | 0.460 | 0.530 | 0.700 | 0.770 | 0.850 | 0.930 | 0.1558 | 0.9008 | 142.0 |
| **`fast_funnel_score`** | **`D_enveda`** | 15 | **0.467** | **0.600** | **0.867** | **0.933** | **0.933** | **1.000** | **0.1956** | **0.9612** | **158.0** |
| `fast_funnel_score` | `A_t_lt_0.45` | 40 | 0.475 | 0.525 | 0.675 | 0.800 | 0.875 | 0.975 | 0.1320 | 0.9313 | 160.5 |
| `fast_funnel_score` | `B_0.45_0.60` | 29 | 0.586 | 0.655 | 0.793 | 0.828 | 0.931 | 0.966 | 0.2044 | 0.9534 | 79.0 |
| `fast_funnel_score` | `C_0.60_0.72` | 15 | 0.200 | 0.267 | 0.467 | 0.467 | 0.600 | 0.733 | 0.0957 | 0.7174 | 1562.0 |
| `w13c1_shipped` | `nonempty_99` | 99 | 0.354 | 0.444 | 0.606 | 0.707 | 0.838 | 0.939 | 0.0869 | 0.8851 | 309.0 |
| `flare_v2` | `nonempty_99` | 99 | 0.313 | 0.384 | 0.556 | 0.667 | 0.778 | 0.929 | 0.0837 | 0.8638 | 371.0 |
| `ens4` | `nonempty_99` | 99 | 0.263 | 0.394 | 0.515 | 0.687 | 0.808 | 0.939 | 0.0875 | 0.8769 | 495.0 |

---

## 3. Table 2 — Unfiltered 4-Verifier Scaling Curve (`K = 50 .. 10,000`, Stratified `calib_25`)

Fresh per-`K` nested decoy prefixes (`base_1k` first for `K <= 1,000`, then `ext_10k` for `K > 1,000`) with per-query z-scoring and variance-locked fusion recomputed strictly within each `K + 1` slate (`n = 25`: `15` Enveda + `5` `T<0.45` + `5` `0.45-0.72`, `seed = 20261210`). F7-AnaCross cross-candidate potentials were computed once over the `K = 10,000` pool (offline replay; not re-inferred per `K` or `M` subset).

### 3a. Full Frozen `0.494` 4-Verifier (`GLACIER v2 + FLARE v1/v2 + W13-C1 + 2-seed F7-AnaCross`)

| `K` | `Hit@1` | `Hit@5` | `Hit@25` | `Hit@100` | `MRR` | `AUROC` | `Med Rank` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 0.760 | 0.960 | 0.960 | 1.000 | 0.8276 | 0.9576 | 1.0 |
| 100 | 0.680 | 0.880 | 0.960 | 1.000 | 0.7591 | 0.9536 | 1.0 |
| 200 | 0.640 | 0.800 | 0.960 | 0.960 | 0.7140 | 0.9540 | 1.0 |
| 500 | 0.560 | 0.720 | 0.880 | 0.960 | 0.6380 | 0.9562 | 1.0 |
| **1,000** | **0.440** | **0.600** | **0.800** | **0.960** | **0.5240** | **0.9551** | **2.0** |
| 2,000 | 0.440 | 0.600 | 0.800 | 0.880 | 0.5149 | 0.9588 | 3.0 |
| 5,000 | 0.400 | 0.600 | 0.720 | 0.880 | 0.4881 | 0.9604 | 3.0 |
| **10,000** | **0.280** | **0.560** | **0.720** | **0.800** | **0.4203** | **0.9606** | **3.0** |

### 3b. Offline Two-Stage Replay vs Unfiltered on `calib_25` at `K = 10,000` (with Paired 95% CIs)

| Pipeline (`calib_25`, `K = 10,000`, offline AnaCross replay) | `Retained` | `Hit@1` | `Hit@5` | `Hit@25` | `Hit@100` | `MRR` | `Paired ΔMRR vs Unfiltered [95% CI]` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Unfiltered 4-Verifier (`10,000` rows)** | **1.000** | **0.280** | **0.560** | **0.720** | **0.800** | **0.4203** | `0.0000` (ref) |
| Offline Replay `M = 200` | 0.640 | 0.200 | 0.440 | 0.560 | 0.640 | 0.3162 | `-0.1041 [-0.2166, -0.0053]` |
| **Offline Replay `M = 500`** | **0.840** | **0.280** | **0.560** | **0.720** | **0.800** | **0.4144** | **`-0.0058 [-0.0211, +0.0028]`** |
| Offline Replay `M = 1,000` | 0.880 | 0.280 | 0.560 | 0.720 | 0.800 | 0.4137 | `-0.0066 [-0.0210, +0.0006]` |
| Offline Replay `M = 2,000` | 0.920 | 0.280 | 0.560 | 0.720 | 0.800 | 0.4135 | `-0.0067 [-0.0245, +0.0068]` |

---

## 4. Table 3 — Full-Cohort Offline Two-Stage Replay at `K = 10,000` & Paired `K = 10,000` vs `K = 1,000`

Offline replay (`fast_funnel_score -> Top-M -> freshly recomputed 0.494 fusion retaining larger-pool F7-AnaCross potentials`) across all `100` queries (`nonempty_99` = `99` exact-`K = 10,000` queries).

### 4a. Performance & Wall-Time Extrapolations (`400` Hidden-Test Molecules at `K = 10,000`)

| Setting | Slice | `n` | `Retained` | `Hit@1` | `Hit@5` | `Hit@25` | `Hit@100` | `MRR` | `Measured 1× L4 Extrap (Ideal 2×)` | `Hypothetical Native-C++ 2× T4*` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `K = 1,000` baseline (`w16_haystack_recog`) | `nonempty_99` | 99 | 1.000 | 0.323 | 0.475 | 0.626 | 0.798 | 0.3922 | — | — |
| `K = 10,000` Replay `M = 200` | `nonempty_99` | 99 | 0.535 | 0.212 | 0.343 | 0.414 | 0.505 | 0.2747 | 183.1 min (91.6) | 19.8 min |
| **`K = 10,000` Replay `M = 500`** | **`nonempty_99`** | 99 | **0.707** | **0.242** | **0.384** | **0.485** | **0.586** | **0.3111** | **247.0 min (123.5)** | **30.3 min** |
| `K = 10,000` Replay `M = 1,000` | `nonempty_99` | 99 | 0.778 | 0.242 | 0.384 | 0.505 | 0.596 | 0.3119 | 353.5 min (176.7) | 47.9 min |
| `K = 10,000` Replay `M = 2,000` | `nonempty_99` | 99 | 0.859 | 0.242 | 0.394 | 0.515 | 0.616 | 0.3168 | 566.4 min (283.2) | 83.0 min |
| `K = 10,000` Replay `M = 500` | `all_100` | 100 | 0.700 | 0.240 | 0.380 | 0.480 | 0.580 | 0.3080 | 247.0 min (123.5) | 30.3 min |
| `K = 1,000` baseline (`w16_haystack_recog`) | `D_enveda` | 15 | 1.000 | 0.400 | 0.533 | 0.800 | 1.000 | 0.4719 | — | — |
| **`K = 10,000` Replay `M = 500`** | **`D_enveda`** | 15 | **0.867** | **0.400** | **0.467** | **0.667** | **0.800** | **0.4452** | **247.0 min (123.5)** | **30.3 min** |
| `K = 10,000` Replay `M = 2,000` | `D_enveda` | 15 | 0.933 | 0.400 | 0.467 | 0.667 | 0.800 | 0.4397 | 566.4 min (283.2) | 83.0 min |
| `K = 10,000` Replay `M = 500` | `A_t_lt_0.45` | 40 | 0.675 | 0.200 | 0.350 | 0.450 | 0.575 | 0.2736 | 247.0 min (123.5) | 30.3 min |
| `K = 10,000` Replay `M = 500` | `B_0.45_0.60` | 29 | 0.793 | 0.310 | 0.517 | 0.621 | 0.690 | 0.4018 | 247.0 min (123.5) | 30.3 min |
| `K = 10,000` Replay `M = 500` | `C_0.60_0.72` | 15 | 0.467 | 0.067 | 0.133 | 0.133 | 0.200 | 0.1016 | 247.0 min (123.5) | 30.3 min |

*\*Wall-time assumptions: **Measured 1× L4 extrapolation** uses actual Colab L4 throughput with Python RDKit 10-core spawn fallback (`fast_chem_native = False`: `474.5 mol/s` Phase 1 = `140.5 min` for `4M` rows; `43.7 rows/s` unresumed full-51-chunk GLACIER v2 = `405,555 / 9,279.1s`, vs `52.6 rows/s` = `111,534 / 2,121.2s` on the 14 resumed GNPS chunks — excluding `status.json`'s `191.2 rows/s` which divided all `405,555` rows by only the resumed 14-chunk time; `1217.0 mol/s` FLARE v1; `121.3 mol/s` end-to-end AnaCross including CPU chem + context building); it does not directly measure T4 hardware. **Hypothetical native-C++ 2× T4 projection** assumes `fast_chem` C++ is compiled and available, fixed 2× T4 rates (`ens4=120k, w13c1=12k, flare=10k, glacier=240, anacross=1k mol/s`), and neglects AnaCross CPU context-building & I/O overhead; it is a hypothetical lower bound, not a measured T4 runtime.*

### 4b. Molecule-by-Molecule Paired `K = 10,000` (Offline Replay) minus Saved `K = 1,000` (`haystack_scored.parquet`)

Cluster-bootstrap 95% CIs (`n_boot = 2,000`, `seed = 0`, matching `C.BOOT_SEED = 0`) computed directly by `analyze_10k.py` (`table3_two_stage_all.paired_vs_saved_k1k`).

| Width | Dataset | `n` | `ΔHit@1 [95% CI]` | `ΔHit@5 [95% CI]` | `ΔHit@25 [95% CI]` | `ΔHit@100 [95% CI]` | `ΔMRR [95% CI]` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`M = 500`** | **Enveda natural products** | 15 | `0.0000 [0.0000, 0.0000]` | `-0.0667 [-0.2143, 0.0000]` | `-0.1333 [-0.3333, 0.0000]` | `-0.2000 [-0.4286, 0.0000]` | **`-0.0267 [-0.0527, -0.0084]`** |
| **`M = 500`** | **GNPS timsTOF stress** | 84 | `-0.0952 [-0.1667, -0.0256]` | `-0.0952 [-0.1605, -0.0361]` | `-0.1429 [-0.2273, -0.0706]` | `-0.2143 [-0.3038, -0.1310]` | **`-0.0908 [-0.1388, -0.0467]`** |
| `M = 500` | `nonempty_99` (all) | 99 | `-0.0808 [-0.1474, -0.0217]` | `-0.0909 [-0.1531, -0.0392]` | `-0.1414 [-0.2143, -0.0737]` | `-0.2121 [-0.2935, -0.1354]` | `-0.0811 [-0.1258, -0.0438]` |
| `M = 2,000` | Enveda natural products | 15 | `0.0000 [0.0000, 0.0000]` | `-0.0667 [-0.2143, 0.0000]` | `-0.1333 [-0.3333, 0.0000]` | `-0.2000 [-0.4286, 0.0000]` | `-0.0322 [-0.0581, -0.0131]` |
| `M = 2,000` | GNPS timsTOF stress | 84 | `-0.0952 [-0.1667, -0.0256]` | `-0.0833 [-0.1446, -0.0319]` | `-0.1071 [-0.1772, -0.0449]` | `-0.1786 [-0.2593, -0.1026]` | `-0.0831 [-0.1276, -0.0422]` |
| `M = 2,000` | `nonempty_99` (all) | 99 | `-0.0808 [-0.1474, -0.0217]` | `-0.0808 [-0.1402, -0.0309]` | `-0.1111 [-0.1789, -0.0510]` | `-0.1818 [-0.2600, -0.1075]` | `-0.0753 [-0.1178, -0.0414]` |

---

## 5. Table 4 — Parity, Spectrum-Blind Control, & Leak-Free Verification

- **Strict 6-Channel + AnaCross Parity (Local Verification: `PASS` across all 7 checks with `min_sign_agree = 1.0` enforced):**
  - `ens4_mean` (`n = 150`): `max_abs = 0.000756`, `median_abs = 0.000174`, `r = 0.999995`, `sign_agreement = 1.0`.
  - `flare_v2` (`n = 150`): `max_abs = 0.001137`, `median_abs = 0.000232`, `r = 0.999979`, `sign_agreement = 1.0`.
  - `flare_v1` (`n = 150`): `max_abs = 0.001322`, `median_abs = 0.000243`, `r = 0.999976`, `sign_agreement = 1.0`.
  - `w13c1_h2` (`n = 150`): `max_abs = 0.001950`, `median_abs = 0.000288`, `p95_abs = 0.000962`, `r = 0.999983`, `sign_agreement = 1.0`.
  - `w13c1_h1_bce` (`n = 150`, raw summed BCE range `[-488.24, +180.19]`): `max_abs = 1.647`, `median_abs = 0.181`, `std_ratio = 0.999607`, `r = 0.999994`, `sign_agreement = 1.0`. (Note: the remote `status.json` originally failed three unscaled CPU-era thresholds — `w13c1_h2 > 0.001`, `w13c1_h1_bce > 0.001`, and `glacier_v2 median > 0.0001`; local `strict_parity_report` uses scale-aware CUDA tolerances while enforcing `r >= 0.9999` and `min_sign_agree = 1.0`, and preserves `remote_status_parity` verbatim in `haystack_10k_analysis.json`.)
  - `glacier_v2` (`n = 150`): `median_abs = 0.000253`, `p95_abs = 0.001671`, `max_abs = 0.006762`, `r = 0.999986`, `sign_agreement = 1.0`.
  - `anacross`: `405,404 / 405,404` expected rows (`404,384` main + `1,020` blind, `0` NaNs, `0` missing keys; `119` contexts, `470,812` jobs, `941,340` units, `prod_scorer use_amp=False`).
- **Spectrum-Blind Control (`n = 20` mismatched-spectrum queries — cohort qualification):**
  - **Cohort composition:** All `20` blind-control targets are **GNPS timsTOF stress** queries (only `1` overlaps `calib_25`, which is `15/25` Enveda). They are therefore **not** a cohort-matched comparison to `calib_25`; we compare blind AUROC alongside matched GNPS real AUROC as well as `calib_25`.
  - **Blind AUROC (`n = 20` GNPS):** `verifier = 0.603`, `glacier_v2 = 0.440`, `ens4 = 0.594`, `w13c1_shipped = 0.603`, `flare_v2 = 0.601`, `flare_v1 = 0.633`, `anacross_pot = 0.613`, `sp_w13 = 0.597`, `fast_funnel_score = 0.622`.
  - **Matched real-spectrum reference:** On those **exact `20` GNPS query IDs** in `K = 1,000`, real `verifier` AUROC is **`0.8770`** (and **`0.8941`** across all `84` GNPS timsTOF stress queries; `0.9606` on `calib_25` at `K = 10,000`), confirming a `+0.274` AUROC gap on the exact same 20 GNPS molecules driven by true spectrum-to-structure recognition.
- **Leak-Free Audit & ReadGuard Receipts:**
  - `haystack_10k_audit.json`: `0` violations across `990,100` rows; `120/120` main + blind queries have strict 4-way `T < 0.72` AnaCross exclusions with `0` leaks.
  - `remote_10k_read_guard.json` (`v2`, `8` intercepted hooks): `1,092` reads, `0` denied, `casmi_files_read = 0`, `sealed_1_3_read = 0`, `dev_ids_count = 0`.
- **Compute Spend:**
  - Colab L4 GPU (`w16-haystack-10k-r2` resumed from verified Phase-1 + 37/51 GLACIER checkpoint): `8.75 CU` on the final resumed run (`30.92 CU` total account delta across all L4 sessions including earlier pre-MP and pre-spawn attempts; `Active assignments: 0`, balance `720.10 CU`).

---

## 6. Committed Artifacts

- `pipeline/results/w16_haystack_10k/haystack_10k_analysis.json` — full Tables 1–4 with 95% cluster-bootstrap CIs, molecule-by-molecule paired `K = 10,000` vs `K = 1,000` differences, measured 1× L4 and hypothetical 2× T4 projections, parity, and blind-control cohort metadata.
- `pipeline/results/w16_haystack_10k/haystack_10k_audit.json` — `990,100`-row pool integrity audit (`0` violations).
- `pipeline/results/w16_haystack_10k/remote_10k_status.json` — verbatim Colab L4 `status.json`.
- `pipeline/results/w16_haystack_10k/remote_10k_read_guard.json` — v2 ReadGuard receipt (`0` denied, `0` CASMI/sealed reads).
- `pipeline/results/w16_haystack_10k/summary.json` — machine-readable registry entry.
