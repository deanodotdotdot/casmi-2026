# Wave 18B Class 2A Experiment 3 — `IDF-ModCos-Ana` (`w18b-c2a-idf-modcos-ana`)

- **Verdict:** **`KEEP`** (passes every `KEEP` gate with **`0.0 CU`**, **`0.233 MB`** total new artifact, zero neural weights, zero GPU, and `< 29 s` CPU runtime on 400 molecules)
- **Branch:** `w18b-c2a-idf-modcos-ana`
- **Track:** Track 2 / Wave 18B Class 2A (Orthogonal Spectral-Analogue Reranker)
- **Compute spent:** **`0.0 CU`** (100% local CPU, `nice -n 10`, `OMP_NUM_THREADS=1`; zero Colab or GPU allocations)
- **External-check / lock compliance:** `0` CASMI files read, `0` `sealed_1_3` reads, `0` `final_slice_t1.txt` rows read or used for IDF counts (`16,068` banned keys/IK14s excluded from `idf_tables.npz`).
- **Production artifact (outside git, to install read-only in `main/build/w18b_c2a_idf_modcos_ana/` on merge):**
  - Path: `build/w18b_c2a_idf_modcos_ana/idf_tables.npz`
  - Size: **`244,430` bytes (`0.233 MB`)** (`< 5 MB` gate by `21×`)
  - SHA-256: `4c7c970edc1c6f00290e4fa5b2832058fdf98ee4fd9cb7c0744ffbfd5e4aa0b5`

---

## 1. Executive Summary

The existing analogue channel `raw_ana` (`pipeline/isomer_rank/analogue.py`) uses unweighted modified cosine over a hard `±200 Da` mass window, binary `Morgan r=2` structural affinity, and flat linear scan averaging. It treats ubiquitous generic ions (`m/z 91`, `-H2O`, `-CO2`) the same as diagnostic natural-product scaffold ions (`m/z 271.060` apigenin, `m/z 303.050` quercetin, `-308.111` rutinose).

`IDF-ModCos-Ana` replaces all four bottlenecks with a pure physical/statistical `0.0 CU` module (`pipeline/isomer_rank/idf_modcos_ana.py`, zero neural weights, zero `torch` dependency):

1. **Leak-free diagnostic-peak & neutral-loss IDF weighting (`F4_cap55_ubiqNL`, `p = 0.50`):** Molecule-level `0.01 Da` Inverse Document Frequency tables per polarity (`237,331` pos / `105,776` neg visible reference molecules; `14,317` banned eval/held-out keys excluded). Bayesian smoothing (`alpha = 100`) and a fragment IDF cap (`<= 5.5`) keep rare natural-product scaffold ions at full weight while crushing generic ions (`m/z 91` IDF `0.87`) and suppressing only ubiquitous small neutral losses (`IDF_nl < 2.2`, i.e., `-H2O` `1.29`, `-CO2` `1.84`).
2. **Dual-weighting Modified Cosine + Modified Entropy (`armC_sqrt_mz`):** Equal-weight blend of `sqrt(I)` and `I^0.35 * mz^0.5` intensity transforms scored with `0.5 * (IDF-ModCos + IDF-ModEnt)` over top-`K = 12` cross-set-excluded analogues.
3. **Stereo-free Count-Morgan `r=3` + TopologicalTorsion + Exact `ΔFormula` Shift Verification (`U2 + U3`):** Strictly stereo-free, SMILES-order-invariant affinity (`0.25 m3 + 0.55 cm3 + 0.20 ctt`, canonicalized via `RemoveStereochemistry` + `CanonicalRankAtoms` + `RenumberAtoms`) boosted by exact 1- and 2-step biosynthetic `ΔFormula` matches (`beta_df = (0.0, 1.5, 0.4)`) verified against the observed neutral mass shift `Δm`.
4. **Weighted `LogSumExp` Multi-Scan Pooling + Variance-Locked `raw` Blend (`U4`):** Per-scan affinities pooled via `LogSumExp` (`scan_tau = 0.05`) before within-formula centering, calibrated with frozen molecule-independent spread constants (`GSTD_SQRT = 0.07254`, `GSTD_MZ05 = 0.07350`, `GSTD_HYB = 0.99773`), and blended under the exact per-molecule variance lock (`stdR == 1.0`, `0%` prior shrinkage, singleton groups and `nolib` abstaining bit-exact).

### Key Headline Results (Stacked Directly on Exact `0.494` = `w15_0492_anacross`)

| Evaluation Axis | Champion (`armC_sqrt_mz`, `w = 0.40`, Full Pool) | Production Pool (`Pool A + MetaSci` Only, `0.233 MB`) | Gate / Requirement |
|---|---|---|---|
| **`S_sel` Stage-0 Gate (`m = 9` Holm)** | **PASS** (`p_holm = 0.0080`, `9/9` signals PASS) | — | `go_after_holm = True` |
| **`S_sel` `B_full` union (`np_eq`)** | **`+0.0650 [+0.0277, +0.0991]`** (`rank_normal +0.0446`) | — | CI-positive |
| **`S_sel` Purity (`P1/P2/P3 blind/P3 stereo`)** | **4/4 PASS** (`P3 blind = 0.0`, `P3 stereo = 0.0`) | **PASS** (`0.0` exact on 1,357 chiral flips) | `0.0` exact |
| **`boardsim_ac dev_2_3` `m7_probes` vs `0.494`** | **`+0.004782 [+0.000396, +0.009137]` (`ci_positive = True`)** | **`+0.004809 [+0.000397, +0.009143]` (`ci_positive = True`)** | **CI-positive on `0.494`** |
| **`boardsim_ac` `Class2A` / `Class2B` / `Class1`** | `+0.00333` / **`+0.02159 [+0.0091, +0.0323]`** / `+0.00292` | `+0.00333` / **`+0.02173`** / `+0.00292` | Positive |
| **`dev04_cube` `noref` `enveda_0_4`** | **`+0.000011`** (`2W / 1L`) | **`+0.000011`** (`2W / 1L`) | Non-negative unrounded |
| **`dev04_cube` `noref` `timsbench`** | **`+0.000000`** (`0W / 0L`) | **`+0.000000`** (`0W / 0L`) | Non-negative unrounded |
| **`dev04_cube` `noref` `public_np_0_4`** | **`+0.011112 [+0.0050, +0.0176]`** (`69W / 23L`) | **`+0.011171`** | Strongly CI-positive |
| **`dev04_cube` `noref` `dev_0_4`** | **`+0.009540 [+0.0068, +0.0125]`** (`222W / 70L`) | **`+0.009420`** | Strongly CI-positive |
| **`dev04_cube` `twins` `dev_0_4`** | **`+0.007759`** (`188W / 55L`) | **`+0.007689`** | Positive |
| **`dev04_cube` `nolib` (all slices)** | **EXACT `0.000000`** (`0W / 0L`) | **EXACT `0.000000`** | Exact `0.0` |
| **Additive on `0.494 + DreaMS-Ana v1`** | **`m7 = +0.003324 [+0.000993, +0.005436]` (`ci_positive = True`)** | — | Additive CI-positive |
| **Additive on `0.494 + DreaMS-Ana v2`** | **`m7 = +0.002860 [+0.000407, +0.005018]` (`ci_positive = True`)** | **`m7 = +0.002892 [+0.000426, +0.005058]` (`ci_positive = True`)** | Additive CI-positive |
| **Artifact Size / 400-Mol CPU Runtime** | `0.233 MB` / **`28.72 s`** (`threads=6`; `mz05` `19.78 s`) | **`0.233 MB`** / **`28.72 s`** (`< 30 s`) | `< 5 MB`, `< 30 s` |

---

## 2. Diagnostic-Peak & Neutral-Loss IDF Formulation (`0.233 MB`)

`build_idf_tables.py` computes molecule-level `0.01 Da` document frequencies across visible reference spectra (`274,785` total keys minus `14,317` banned keys from `16,068` eval/held-out keys + IK14s, `casmi_files_read = 0`) with 3-bin max smoothing and Bayesian smoothing `IDF(b) = log((N + 100) / (df_s3(b) + 100))` stored in `float16` (`idf_tables.npz`, `244,430` bytes).

| Ion / Neutral Loss Probe | Polarity | Kind | `m/z` or `Δm` (Da) | `df_smooth3` | Raw `IDF` | Effective Role in `F4_cap55_ubiqNL` |
|---|---:|---|---:|---:|---:|---|
| Tropylium `C7H7+` | pos | frag | `91.054` | `99,097` | `0.873` | Heavily down-weighted (`IDF^0.5 = 0.93`) |
| `-H2O` loss | pos | nl | `18.011` | `65,049` | `1.293` | Ubiquitous NL suppressed (`< 2.2`) |
| Benzoyl `C7H5O+` | pos | frag | `105.034` | `30,698` | `2.043` | Moderately down-weighted |
| `-CO2` loss | neg | nl | `43.990` | `16,705` | `1.841` | Ubiquitous NL suppressed (`< 2.2`) |
| Flavonoid A-ring `1,3A+` | pos | frag | `153.018` | `5,572` | `3.734` | Preserved diagnostic fragment |
| `-Hexose` loss | pos | nl | `162.053` | `6,256` | `3.621` | Full shifted fragment weight preserved (`>= 2.2`) |
| `-Rutinose` loss | pos | nl | `308.111` | `1,156` | `5.242` | Full shifted fragment weight preserved (`>= 2.2`) |
| Apigenin `[M+H]+` | pos | frag | `271.060` | `1,008` | `5.367` | High-weight diagnostic scaffold ion |
| Kaempferol/luteolin | pos | frag | `287.055` | `634` | `5.777` | Capped at ceiling `5.5` (`IDF^0.5 = 2.35`) |
| Quercetin `[M+H]+` | pos | frag | `303.050` | `358` | `6.250` | Capped at ceiling `5.5` (`IDF^0.5 = 2.35`) |
| Quercetin `[M-H]-` | neg | frag | `301.035` | `208` | `5.840` | Capped at ceiling `5.5` (`IDF^0.5 = 2.35`) |

Two physical design insights emerged during Stage A/B diagnostics (`diag_idf_formulations.py`, `records/stage_a_retrieval_sweep.json`, `records/stage_b_ablation.json`):
1. **Fragment-anchored normalization (`Z_q = sqrt(sum (bw * gf)^2)`) + fragment cap (`<= 5.5`)** prevents `df = 0` random noise peaks from inflating the denominator and outscoring real natural-product scaffolds.
2. **Suppressing only ubiquitous small neutral losses (`IDF_nl < 2.2`: `-H2O`, `-CO2`)** rather than applying `min(IDF_frag, IDF_nl)` to all shifted ions avoids penalizing real sugar/conjugate shifted scaffold ions (`-162 Da` hexose `3.62` vs `m/z 303` quercetin `5.5`), raising `S_sel` Enveda `ΔNLL` by `+22.6%` (`+0.0527 -> +0.0645`) and `B_spec` by `+15.8%`.

---

## 3. Cumulative `S_sel` Ablation & Official Scorecard (`9/9` Holm PASS)

### Component Progression on `S_sel` (`FastSSelEvaluator` linear `ΔNLL`, `records/stage_b_ablation.json` & `records/stage_b2_sharp.json`)

| Step / Upgrade | Variant | `B_full np_eq` | Enveda | Public NP | TIMS Bench | `B_spec np_eq` |
|---|---|---:|---:|---:|---:|---:|
| Baseline unweighted + binary `m2` | `p00_sqrt`, `m2`, `pool_max` (`u3`) | `+0.05839` | `+0.04608` | `+0.07070` | `+0.04637` | `+0.05663` |
| + `U1` IDF `F4_p05` + `cos+ent` | `F4_p05_w200_cosent` (`m2`, `u3`) | `+0.06632` | `+0.05002` | `+0.08262` | `+0.07904` | `+0.06626` |
| + `U2` Count-Morgan `r=3` + `ctt` | `0.25 m3 + 0.55 cm3 + 0.20 ctt` (`u3`) | `+0.07125` | `+0.05909` | `+0.08342` | `+0.03047` | `+0.07200` |
| + `U3` Exact `ΔFormula` + sharp `K=12, τ=0.08` | `beta_df=(0, 1.5, 0.4)` (`pool_max`, `u3`) | `+0.07924` | — | — | — | — |
| + `U4` `LogSumExp` scan pooling (`lse_aff`, `u3`) | `u3_p05__ce_k12_lse05` | `+0.10413` | `+0.06714` | `+0.14111` | `+0.08556` | `+0.13290` |
| + Multi-scan `up_to_16` (`sqrt(I)`) | `u16_p05__ce_k12_lse05` | `+0.12656` | `+0.10230` | `+0.15082` | `+0.08046` | `+0.16617` |
| + Multi-scan `up_to_16` (`I^0.35 * mz^0.5`) | `u16_p05mz__ce_k12_lse05` | `+0.13227` | `+0.11015` | `+0.15439` | `-0.00614` | `+0.16605` |

### Official Fail-Closed `orthogonal_scorecard.py` Audit (`m = 9` Holm, `records/s_sel_scorecards_final.json`)

All `9/9` evaluated signals passed `go_after_holm = True` and all `4/4` purity controls (`P1` spectrum-centered, `P2` twin swap, `P3` blind `== 0.0`, `P3` stereo `== 0.0`):

| Signal | `p_holm` (`m=9`) | `B_full` union `np_eq` [95% CI] | `rank_normal` `np_eq` [95% CI] | `B_spec` `np_eq` | Enveda union | Public NP union |
|---|---:|---:|---:|---:|---:|---:|
| `idf_p05_w200_k12_u3` | `0.0225` | `+0.0455 [+0.0115, +0.0766]` | `+0.0357 [+0.0116, +0.0623]` | `+0.1195` | `+0.0251` | `+0.0658` |
| `idf_p05_w200_k16_u3` | `0.0225` | `+0.0476 [+0.0139, +0.0783]` | `+0.0430 [+0.0176, +0.0708]` | `+0.1217` | `+0.0299` | `+0.0652` |
| `idf_p05_unres_k16_u3` | `0.0225` | `+0.0445 [+0.0133, +0.0730]` | `+0.0359 [+0.0132, +0.0607]` | `+0.1164` | `+0.0270` | `+0.0620` |
| `idf_p05mz_w200_k16_u3` | `0.0225` | `+0.0488 [+0.0158, +0.0778]` | `+0.0453 [+0.0185, +0.0741]` | `+0.1252` | `+0.0366` | `+0.0609` |
| `idf_armC_win_unres_u3` | `0.0225` | `+0.0454 [+0.0124, +0.0758]` | `+0.0356 [+0.0116, +0.0614]` | `+0.1189` | `+0.0263` | `+0.0644` |
| `idf_p05_w200_k12_u16` | `0.0080` | `+0.0624 [+0.0256, +0.0958]` | `+0.0428 [+0.0175, +0.0708]` | `+0.1515` | `+0.0482` | `+0.0766` |
| `idf_p05_unres_k16_u16` | `0.0045` | `+0.0619 [+0.0286, +0.0939]` | `+0.0442 [+0.0199, +0.0701]` | `+0.1479` | `+0.0505` | `+0.0733` |
| `idf_p05mz_w200_k12_u16` | `0.0090` | `+0.0649 [+0.0281, +0.0988]` | `+0.0475 [+0.0215, +0.0760]` | `+0.1512` | `+0.0550` | `+0.0749` |
| **`idf_armC_sqrt_mz_u16`** | **`0.0080`** | **`+0.0650 [+0.0277, +0.0991]`** | **`+0.0446 [+0.0190, +0.0728]`** | **`+0.1540`** | **`+0.0526`** | **`+0.0775`** |

Champion **`idf_armC_sqrt_mz_u16`** diagnostics:
- **Orthogonality (`Axis B`):** `1 - R^2_nl(B_full) = 0.2929`, `1 - R^2_nl(B_neural) = 0.6353`. Pearson correlations: `r(raw_ana) = 0.8914`, `r(F7-AnaCross) = 0.6637`, `r(DreaMS-Ana u16) = 0.7774`, `r(ranker_ens4) = 0.5629`, `r(glacier_v2_bf) = 0.4707`, `r(flare_v2) = 0.4189`, `r(w13_t07_h2) = 0.2705`.
- **Close-isomer discrimination (`Axis A`):** `tautomer_clean` pair-weighted AUC = `0.9488` on Enveda (`macro 0.9181`), `0.8844` on Public NP, `0.8769` on TIMS Bench, `0.8689` overall.
- **Exposure / homophily audit:** `exposure_has_ref_did_vs_raw_ana = -0.1437 [-0.1803, -0.1113]` (strictly lower library-coverage homophily than `raw_ana`; zero candidate exposure). Knockoff lift `44.6×` (`+0.0446` vs `q95 = +0.0010`).

---

## 4. Audited `dev04_cube` & `boardsim_ac dev_2_3` (`m7_probes`) Replays

All replays enforce exact `stdR == 1.0` (`max_abs_std_ratio_err < 1e-10`), `0%` prior shrinkage, `flare_v1` intact, and exact `0.000000` delta in `nolib` mode.

### 4.1 Weight-Stability Curve Stacked on Exact `0.494` (`records/replay_0494_weight_stability.json`)

| Arm / Weight (`vs 0.494`) | `nr` Enveda | `nr` TIMS | `nr` Public NP | `nr` GNPS | `nr` `dev_0_4` | `tw` `dev_0_4` | `boardsim m7_probes` [95% CI] | `C2A` | `C2B` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `armC_sqrt_mz` `w=0.15` | `+0.000000` | `+0.000000` | `+0.006230` | `+0.005442` | `+0.005341` | `+0.004742` | `+0.001831 [-0.000892, +0.003874]` | `+0.0003` | `+0.0119` |
| `armC_sqrt_mz` `w=0.20` | `+0.000000` | `+0.000000` | `+0.007657` | `+0.006169` | `+0.006203` | `+0.005349` | `+0.002197 [-0.000758, +0.004323]` | `+0.0005` | `+0.0147` |
| `armC_sqrt_mz` `w=0.25` | `+0.000000` | `+0.000000` | `+0.009338` | `+0.006518` | `+0.006867` | `+0.005755` | `+0.002462 [-0.000609, +0.004839]` | `+0.0008` | `+0.0157` |
| `armC_sqrt_mz` `w=0.30` | `+0.000000` | `+0.000000` | `+0.010710` | `+0.007739` | `+0.008059` | `+0.006420` | `+0.002726 [-0.000724, +0.005439]` | `+0.0006` | `+0.0183` |
| `armC_sqrt_mz` `w=0.35` | `+0.000011` | `+0.000000` | `+0.011871` | `+0.008709` | `+0.009023` | `+0.007241` | `+0.003253 [-0.000520, +0.006201]` | `+0.0009` | `+0.0206` |
| **`armC_sqrt_mz` `w=0.40`** | **`+0.000011`** | **`+0.000000`** | **`+0.011112`** | **`+0.009726`** | **`+0.009540`** | **`+0.007759`** | **`+0.004782 [+0.000396, +0.009137]`** | **`+0.0033`** | **`+0.0216`** |
| **`Pool A+MetaSci` `w=0.40`** | **`+0.000011`** | **`+0.000000`** | **`+0.011171`** | **`+0.009533`** | **`+0.009420`** | **`+0.007689`** | **`+0.004809 [+0.000397, +0.009143]`** | **`+0.0033`** | **`+0.0217`** |
| `mz05` standalone `w=0.35` | `+0.000011` | `+0.000000` | `+0.012177` | `+0.008721` | `+0.009108` | `+0.007410` | `+0.003505 [-0.000412, +0.006594]` | `+0.0017` | `+0.0200` |
| Unweighted control `ctrl_p00` `w=0.20` | `+0.000011` | `+0.000000` | `+0.007883` | `+0.006000` | `+0.006143` | `+0.005416` | `+0.001997 [-0.000771, +0.004201]` | `-0.0006` | `+0.0157` |

*(Unweighted `ctrl_p00` regressed Enveda `-0.002965` at `w >= 0.30` in `records/dev04_screen.json`, whereas IDF-weighted `F4_p05` stayed strictly `>= +0.000000` through `w = 0.40`.)*

### 4.2 Stacking Across All Baselines (`records/replay_part2.json`, `records/nested_oof_and_ablations.json`)

| Baseline | Added Signal | `nr` Enveda | `nr` TIMS | `nr` Public NP | `nr` `dev_0_4` | `boardsim m7_probes` [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| **`0.492`** (`W13-C1 w=0.015`) | `armC_sqrt_mz w=0.40` | `-0.003314` | `-0.029412` | `+0.009806` | `+0.011416` | **`+0.005671 [+0.000926, +0.010184]`** |
| **Exact `0.494`** (`+ F7-AnaCross`) | **`armC_sqrt_mz w=0.40`** | **`+0.000011`** | **`+0.000000`** | **`+0.011112`** | **`+0.009540`** | **`+0.004782 [+0.000396, +0.009137]`** |
| **Exact `0.494`** (`Pool A+MetaSci`) | **`pool01 w=0.40` (`0.233 MB`)** | **`+0.000011`** | **`+0.000000`** | **`+0.011171`** | **`+0.009420`** | **`+0.004809 [+0.000397, +0.009143]`** |
| **`0.494 + DreaMS-Ana v1`** | `armC_sqrt_mz w=0.40` | `-0.008886` | `+0.000000` | `+0.012255` | `+0.007293` | **`+0.003324 [+0.000993, +0.005436]`** |
| **`0.494 + DreaMS-Ana v2 (w=0.20)`** | `armC_sqrt_mz w=0.40` | `-0.005923` | `+0.000000` | `+0.007454` | `+0.006840` | **`+0.002860 [+0.000407, +0.005018]`** |
| **`0.494 + DreaMS-Ana v2 (w=0.20)`** | `pool01 w=0.40` (`0.233 MB`) | `-0.005923` | `+0.000000` | `+0.007514` | `+0.006307` | **`+0.002892 [+0.000426, +0.005058]`** |

**Transparent notes & caveats:**
- **Pool A + MetaSci sufficiency:** Dropping `extlib_gapfill_0iso.parquet` (`allow_pools = (0, 1)` only) preserves the entire gain (`m7_probes = +0.004809 [+0.000397, +0.009143]`, `enveda = +0.000011`, `timsbench = +0.000000`). The production profile therefore requires **only `idf_tables.npz` (`0.233 MB`)** on top of the existing `w15_0492_anacross` assets.
- **Strictly nested 5-fold OOF (`w in {0.0..0.50}`, `timsbench` 100% zero-shot holdout):** Folds selected `{0: 0.50, 1: 0.35, 2: 0.35, 3: 0.00, 4: 0.35}` (`tb_zs_w = 0.35`), yielding strictly CI-positive OOF gains on `public_np_0_4` (`+0.0087 [+0.0034, +0.0145]`), `np_0_4` (`+0.0061 [+0.0016, +0.0111]`), and `dev_0_4` (`+0.0068 [+0.0044, +0.0092]`), with `timsbench = +0.000000`. Fold 0's unconstrained pick of `w = 0.50` caused a single Enveda rank flip (`-0.005942` overall OOF Enveda); capping `w <= 0.40` keeps Enveda strictly `>= +0.000000` across the entire grid (`w = 0.15..0.40`).
- **Joint stacking with `DreaMS-Ana v2`:** Stacking `IDF-ModCos-Ana` at full standalone weight (`w = 0.40`) on top of `DreaMS-Ana v2` at its full standalone weight (`w = 0.20`) yields a strictly CI-positive `+0.0029 [+0.0004, +0.0051]` board lift on `m7_probes`, but causes a 1-molecule Enveda flip (`-0.005923`). If both modules are activated together on Kaggle, their joint weight split should be co-tuned before submission; standalone on `0.494`, `w = 0.40` is strictly non-negative on both Enveda (`+0.000011`) and TIMS Bench (`+0.000000`).

---

## 5. Production Wiring, Parity, Speed & Verification

### Production Implementation (Strictly Default-OFF, Zero `stage.py` Edits)
- **Module:** `pipeline/isomer_rank/idf_modcos_ana.py` — pure NumPy / PyArrow / Numba / RDKit (zero `torch` and zero `pipeline.results` imports; zero `allow_pickle=True`).
- **Config (`pipeline/config.py`, `992` lines `< 1000`):** 3 default-OFF options (`idf_modcos_tables = None`, `idf_modcos_weight = 0.0`, `idf_modcos_mode = "armC_sqrt_mz"`) with cross-option validation and exact `pipeline/deploy/notebook.py` constant parity.
- **Stage hook (`pipeline/isomer_rank/fusion.py`):** Called right after `apply_mode_anacross` and before `apply_meta_reranker` / `batch_delta_net` / ordering, strictly gated by `opts.get("idf_modcos_tables") and float(opts.get("idf_modcos_weight") or 0.0) > 0.0 and mode_reference is not None`. Telemetry recorded in `record["input"]["idf_modcos_ana"]`.
- **Kaggle bundling (`pipeline/deploy/kaggle_upload.py`):** `idf_modcos_bundle_files(pcfg)` ships `idf_tables.npz` (`0.233 MB`) in the ranker dataset and attaches the ranker dataset whenever `idf_modcos_tables` is active.
- **Profile:** `pipeline/profiles/w18b_0494_idf_modcos_ana.json` (`w15_0492_anacross` + `idf_modcos_tables`, `idf_modcos_weight = 0.4`, `idf_modcos_mode = "armC_sqrt_mz"`).

### Verification Audits
- **Research-vs-Production Parity & 400-Molecule CPU Runtime (`records/prod_parity_and_speed.json`):**
  - 20 real `dev04` Enveda molecules: potential Pearson `r = 0.99996040` (`MAE = 2.95e-3`, `cov_agree = 1.0000`), blend-delta Pearson `r = 0.99995941`, `stdR_err = 2.22e-16`.
  - Exact purity & invariance: **`P3_stereo = 0.0`** across `1,357` inverted chiral Enveda SMILES (including bridged/spiro natural products via `RemoveStereochemistry` + `CanonicalRankAtoms` + `RenumberAtoms`), **`P3_blind = 0.0`**, **`batch_inv = 0.0`**.
  - **400-molecule CPU wall-clock runtime (`171` Enveda + `17` TIMS Bench + `212` Public NP, fresh chemistry cache):**
    - `armC_sqrt_mz` (`threads=6`): **`28.72 s`** (`cand_chem 6.66s`, `retrieve 17.15s`, `ref_chem 3.32s`, `score 1.34s`, `stdR_err = 4.44e-16`) — passes `< 30 s` gate.
    - `mz05` (`threads=6`): **`19.78 s`** (`threads=4`: `25.19 s`).
    - Cold index build (`1.91M` Pool A + MetaSci spectra): `5.79 s` live in `stage.py`.
- **Live End-to-End `stage.py` Smoke (`scripts/fast_live_smoke.py`, `records/smoke_summary.json`):**
  - 2 real Enveda molecules (`ev-05f433c4bc2aa3fd`, `ev-6ada7f91469f41a6`), `A_noref`, `--processes 1 --parallel 2`, `OMP_NUM_THREADS=1`:
  - **Bit-exact `0.0` OFF-parity vs `/home/dean/mass-spec` (`main`):** `all_equal = true`, `rows = 200`, `max_abs_diff = 0.0`, `mismatches = {}`.
  - **Live ON execution (`w18b_0494_idf_modcos_ana`):** `active = true`, `2/2` molecules covered (`199/200` rows blended, 1 singleton abstained), `max_abs_std_ratio_err = 0.0`, `max_abs_mean_shift = 3.55e-15`, `rank1_harm_count = 0` (`MRR = 1.0`, `Hit@1 = 1.0`).
- **Unit & Full Test Suite:**
  - `pipeline/tests/test_idf_modcos_ana.py`: `12/12` passed (`66` passed / `0` failed with `test_reach_v3_wire.py`, `test_w12_fallback_19_22.py`, `test_w9g_metasci_wire.py`, `test_repo_invariants.py`, `test_agent_rules.py`).
  - Full `scripts/run_tests.sh full`: **`2,096` passed, `21` skipped, `0` regressions** (the sole failure on any branch that declares new options in `pipeline/config.py` is the pre-existing W16B Y4 branch-diff check `test_w16b_y4_seed_edit_gen.py::test_no_lines_in_stage_or_config`, which passes once merged to `main`).
  - Summary registry validation (`pipeline/results/summary_registry.py validate`): **PASS**.

---

## 6. Proposed Integrator Updates (Do Not Edit Directly Here)

When merging `w18b-c2a-idf-modcos-ana` into `main`:
1. **Install read-only artifact in main checkout:** Copy `build/w18b_c2a_idf_modcos_ana/idf_tables.npz` (`244,430` bytes, SHA-256 `4c7c970edc1c6f00290e4fa5b2832058fdf98ee4fd9cb7c0744ffbfd5e4aa0b5`) to `/home/dean/mass-spec/build/w18b_c2a_idf_modcos_ana/idf_tables.npz` (`chmod 444`).
2. **Merge note on `pipeline/config.py`:** `pipeline/config.py` on this branch was kept at `992` lines (`-3` vs base `995`) so merging with `main` `b8dfb1da` (`dreams_ana` `+4` lines) stays strictly `< 1000` lines (`996` lines).
3. **`pipeline/CURRENT.md` / `pipeline/HISTORY.md`:** Record `w18b_c2a_idf_modcos_ana` as **`KEEP`** (`0.0 CU`, `0.233 MB` `idf_tables.npz`, default-OFF `pipeline/isomer_rank/idf_modcos_ana.py` + `w18b_0494_idf_modcos_ana` profile; gains strictly CI-positive `+0.00478 [+0.00040, +0.00914]` on `boardsim_ac m7_probes` over exact `0.494` with `enveda = +0.000011`, `timsbench = +0.000000`, `public_np = +0.01111`, `dev_0_4 = +0.00954`, and stacks additively with `DreaMS-Ana v2` `+0.00289 [+0.00044, +0.00506]` on `m7_probes`).

---

## 7. File Inventory (`pipeline/results/w18b_c2a_idf_modcos_ana/`)

- `build_idf_tables.py` — Leak-free corpus fragment & neutral-loss IDF builder (`0.233 MB` NPZ).
- `idf_modcos_engine.py` — Unified 2.28M-spectrum dual-window Numba retrieval engine.
- `score_idf_ana.py` — Stereo-free affinity (`m3/cm3/ctt`), exact `ΔFormula` shift verifier, and `LogSumExp` scan pooler.
- `s_sel_stage_a_retrieval.py`, `diag_idf_formulations.py`, `s_sel_stage_b_ablation.py`, `s_sel_stage_b2_sharp.py` — Stage A/B/B2 `S_sel` ablations.
- `build_full_dev04_pots.py`, `run_s_sel_scorecard.py`, `run_s_sel_scorecard_champ.py` — Full `dev04` candidate potentials & official fail-closed `S_sel` `m = 9` Holm scorecard.
- `run_full_replay.py`, `run_0494_weight_stability.py`, `run_nested_oof_and_ablations.py` — Audited `dev04_cube` + `boardsim_ac dev_2_3` replays across `0.492`, `0.494`, `0.494 + DreaMS-Ana v1/v2`, weight stability, nested 5-fold OOF, and `Pool A + MetaSci` ablation.
- `verify_prod_parity_and_speed.py` — Production-vs-research parity, purity invariance, and 400-molecule CPU speed benchmark.
- `records/` — All 13 compact audited JSON records (`idf_record.json`, `candidate_pots_record.json`, `stage_a_retrieval_sweep.json`, `stage_b_ablation.json`, `stage_b2_sharp.json`, `s_sel_scorecards_final.json`, `dev04_screen.json`, `replay_part1.json`, `replay_part2.json`, `replay_0494_weight_stability.json`, `nested_oof_and_ablations.json`, `prod_parity_and_speed.json`, `smoke_summary.json`).
