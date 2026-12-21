# Astra CPU-Only Pilot: MS2-to-MS2 Coherent Signed Fragment-Mass ppm Offset Calibration (`exp-w14-diag-ms2-ppm-shift`)

- **Branch:** `exp-w14-diag-ms2-ppm-shift` · **Track:** `research` · **Compute:** `0 CU` (local CPU, `28.51 s` wall-clock time: `7.67 s` Stage 1A, `19.29 s` Stage 1B; **0 CASMI reads**, **0 `sealed_1_3` reads**, **0 `external_check` rows**, **0 production code edits**)
- **Baseline:** Shipped `wave_d_s4_t1a_v2_t1c` measured library matching (`metric="entropy"`, `cross_adduct=True`, `min_matched_peaks=4`, `polarity_blend=0.75`, `min_linear_cosine=0.50`, `lib_cutoff=0.75`, `light_lib_cutoff=0.80`, `e180_high_gate_cutoff=0.90`, flat `TOL_DA=0.01`)
- **Verdict:** **`DROP`** (Stage 1B falsified the hypothesis; stopped cleanly before Stage 2 per prespecified gate)
- **Source artifacts:** [`run_ms2_ppm_shift_pilot.py`](run_ms2_ppm_shift_pilot.py) · [`ms2_ppm_shift_pilot.json`](ms2_ppm_shift_pilot.json)

---

## 1. Hypothesis & Prespecified Protocol

Wave 14 `T18` ([`pipeline/results/w14_t18_lib_15ppm_m2/README.md`](../w14_t18_lib_15ppm_m2/README.md)) showed that tightening library matching from flat `10 mDa` to `max(10 ppm, 2 mDa)` gained `+0.010714` on `enveda_0_4 noref` (`+0.005475` on `np_0_4 noref`) but lost `-0.009921` on `enveda_0_4 twins` and `-0.029412` on `timsbench twins`. We tested whether a **coherent pair-specific signed fragment-mass ppm offset** between query and reference MS2 spectra causes the `T18` lost twins and separates them from `T18` false promotions.

**Prespecified Stage 1B rules (label-blind, fixed before inspecting labels):**
- **Peak discovery window:** flat `TOL_DA = 0.01 Da` (matching the shipped matcher; secondary sensitivity check at `max(50 ppm, 2 mDa)` on `enveda_0_4` and `timsbench`), precursor-stripped at `effective_precursor - 1.5 Da` with positive finite intensities.
- **Unambiguous 1-to-1 rule:** query peak `i` and reference peak `j` are retained iff `|mz_q[i] - mz_r[j]| <= window` and both `i` and `j` have degree `1` in the bipartite match graph.
- **Signed residual:** `r_i = 1e6 * (mz_q[i] - mz_r[j]) / mz_r[j]`, sorted ascending by `mz_r`.
- **Disjoint splits (`K_min = 4`, requiring `>= 2` peaks per half):**
  1. Primary: alternating even/odd indices (`A = [0, 2, ...]`, `B = [1, 3, ...]`).
  2. Secondary robustness check: low-`m/z` half vs high-`m/z` half (`A = [:K//2]`, `B = [K//2:]`).
- **Estimator & controls:** `delta_hat_A = median(r[A])`, evaluated on disjoint `B` against (1) zero offset (`delta = 0`) and (2) `1,000` within-group random permutations of `delta_hat_A` (seed `20261206`), with `2,000`-resample molecule-clustered 95% bootstrap CIs. Ground-truth `is_answer` labels are used strictly for evaluation stratification.
- **Stratum definitions:**
  - `t18_lost_twins_best_10mDa_pair`: winning `10 mDa` pair for the true candidate (`is_answer == True`) in every molecule where `10 ppm` lost `twins` MRR vs flat `10 mDa`.
  - `all_10mDa_fp_best_pair`: winning `10 mDa` pair for every wrong candidate (`is_answer == False`) promoted under flat `10 mDa` (`cand_lib_10mDa >= eff_cut`).
  - `t18_elim_fp_best_pair`: winning `10 mDa` pair for every wrong candidate with `cand_lib_10mDa >= eff_cut` in molecules where `10 ppm` gained `noref` MRR vs flat `10 mDa` (note: on `enveda_0_4`, this covers `8` promoted wrong-candidate pairs across `5` molecules; under `10 ppm`, `6/8` candidates dropped below `eff_cut = 0.75` while `2/8` remained `>= 0.75` after polarity blending, and `4/8` single winning pairs remained `>= 0.75`).
- **Stage 1B -> Stage 2 gate thresholds (all 3 required):**
  1. `enveda_0_4` `t18_lost_twins_best_10mDa_pair` alternating-split `MAE_B` `d0` 95% CI upper bound `< 0.0`.
  2. `true_ref_best_10mDa_pair` low/high-`m/z`-split `MAE_B` `d0 < 0.0` on both `enveda_0_4` and `timsbench`.
  3. `enveda_0_4` `t18_lost_twins_best_10mDa_pair` alternating-split `MAE_B` `d0` lower than both `t18_elim_fp_best_pair` and `all_10mDa_fp_best_pair` by `> 0.5 ppm`.

---

## 2. Stage 1A — Exact `T18` Reproduction (`dev04`, folds 0–4 only)

Exact match to `T18` `oof_sweep_results.json` (`ppm10_m2off` vs flat `10 mDa` baseline):

| Mode | Slice | `N` | Baseline MRR | `10 ppm` MRR | Paired Delta | Wins / Losses |
|---|---|---:|---:|---:|---:|---:|
| `noref` | `enveda_0_4` | 168 | `0.856856` | `0.867570` | **`+0.010714`** | `5 / 0` |
| `noref` | `timsbench` | 17 | `0.911765` | `0.911765` | `+0.000000` | `0 / 0` |
| `noref` | `public_np_0_4` | 844 | `0.683166` | `0.687708` | `+0.004542` | `9 / 0` |
| `noref` | `np_0_4` | 1,029 | `0.715301` | `0.720775` | `+0.005475` | `14 / 0` |
| `twins` | `enveda_0_4` | 168 | `0.928323` | `0.918403` | **`-0.009921`** | `1 / 5` |
| `twins` | `timsbench` | 17 | `1.000000` | `0.970588` | **`-0.029412`** | `0 / 1` |
| `twins` | `public_np_0_4` | 844 | `0.751249` | `0.742109` | `-0.009141` | `3 / 15` |
| `twins` | `np_0_4` | 1,029 | `0.784269` | `0.774666` | `-0.009603` | `4 / 21` |

Enumerated failure cases: `5` `T18` lost twins on `enveda_0_4`, `1` on `timsbench`, `15` on `public_np_0_4`; `5` `T18`-eliminated false-promotion molecules (`8` promoted wrong-candidate pairs) on `enveda_0_4`, `0` on `timsbench`, `9` (`10` pairs) on `public_np_0_4`.

---

## 3. Stage 1B — Disjoint-Peak Signed ppm Shift Cross-Validation (`win_10mDa`)

| Dataset | Stratum | `n_cv / n_tot` (cov, mols) | `med\|δ\|` (`>10 ppm`) | ALT `r(δA,δB)` | ALT `MAE_B` `0→sh` (`Δ0` [95% CI]) | ALT `ΔShuf` [95% CI] | ALT `w10` `0→sh` | HLF `r(δA,δB)` | HLF `Δ0` [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `enveda_0_4` | `true_ref_all_pairs` | `17,336/29,065` (0.60, 164) | `4.5` (0.19) | `0.664` | `11.20→9.80` (`-1.40` `[-1.79,-1.00]`) | `-3.79` `[-4.07,-3.52]` | `0.644→0.700` | `0.560` | **`+1.21`** `[+0.68,+1.86]` |
| `enveda_0_4` | `true_ref_best_10mDa_pair` | `157/165` (0.95, 157) | `3.8` (0.14) | `0.791` | `10.02→8.62` (`-1.40` `[-2.05,-0.77]`) | `-3.53` `[-4.07,-2.96]` | `0.670→0.718` | `0.518` | **`+1.18`** `[+0.12,+2.35]` |
| `enveda_0_4` | **`t18_lost_twins_best_10mDa_pair`** | `5/5` (1.00, 5) | `3.6` (**`0.00`**) | `0.723` | `7.87→7.69` (**`-0.18`** `[-0.81,+0.51]`) | `-1.65` `[-2.93,-0.56]` | **`0.716→0.716`** | **`-0.249`** | **`+0.91`** `[-0.91,+3.34]` |
| `enveda_0_4` | `wrong_same_formula_best_10mDa_pair` | `1,472/2,234` (0.66, 122) | `4.2` (0.18) | `0.201` | `17.00→18.10` (`+1.10` `[+0.18,+2.00]`) | `-2.25` `[-3.25,-1.17]` | `0.574→0.560` | `0.127` | `+2.62` `[+1.83,+3.42]` |
| `enveda_0_4` | **`all_10mDa_fp_best_pair`** | `39/39` (1.00, 26) | `3.2` (0.08) | `0.750` | `7.39→6.03` (**`-1.36`** `[-2.16,-0.71]`) | `-2.44` `[-3.01,-1.94]` | **`0.777→0.852`** | `0.771` | `+0.46` `[-0.26,+1.31]` |
| `enveda_0_4` | **`t18_elim_fp_best_pair`** | `8/8` (1.00, 5) | `4.0` (0.00) | `0.710` | `6.71→5.93` (**`-0.78`** `[-1.95,+0.35]`) | `-1.77` `[-3.96,-0.80]` | **`0.792→0.862`** | `0.640` | `+0.17` `[-0.53,+2.17]` |
| `timsbench` | `true_ref_best_10mDa_pair` | `15/17` (0.88, 15) | `4.1` (0.33) | `0.905` | `10.76→8.33` (`-2.42` `[-4.09,-0.72]`) | `-5.58` `[-6.35,-4.72]` | `0.634→0.789` | `0.334` | **`+2.88`** `[-0.04,+5.76]` |
| `timsbench` | **`t18_lost_twins_best_10mDa_pair`** | `1/1` (1.00, 1) | `14.4` (1.00) | — | `31.60→24.88` (`-6.72`) | — | `0.308→0.564` | — | **`+15.67`** (`8.78→24.45`) |
| `public_np_0_4` | `true_ref_best_10mDa_pair` | `625/734` (0.85, 625) | `3.7` (0.18) | `0.656` | `9.87→8.43` (`-1.44` `[-1.80,-1.06]`) | `-4.45` `[-4.77,-4.13]` | `0.707→0.770` | `0.408` | **`+0.50`** `[+0.05,+1.00]` |
| `public_np_0_4` | `t18_lost_twins_best_10mDa_pair` | `15/15` (1.00, 15) | `5.0` (0.40) | `0.851` | `11.24→9.76` (`-1.47` `[-3.09,-0.07]`) | `-4.24` `[-6.06,-2.66]` | `0.614→0.646` | `0.712` | `-0.14` `[-1.60,+1.22]` |
| `public_np_0_4` | `all_10mDa_fp_best_pair` | `164/164` (1.00, 124) | `1.5` (0.04) | `0.871` | `4.49→3.22` (`-1.27` `[-1.76,-0.84]`) | `-2.73` `[-3.14,-2.36]` | `0.888→0.925` | `0.792` | `-0.07` `[-0.49,+0.39]` |
| `public_np_0_4` | `t18_elim_fp_best_pair` | `10/10` (1.00, 9) | `5.5` (0.10) | `0.930` | `10.02→6.91` (`-3.11` `[-7.08,+0.11]`) | `-5.76` `[-8.16,-3.63]` | `0.683→0.747` | `0.906` | `-0.48` `[-1.34,+0.94]` |

The `max(50 ppm, 2 mDa)` sensitivity window reproduces the same pattern (`enveda_0_4` `t18_lost_twins` ALT `Δ0 = -0.14 [-0.90, +0.63]`, HLF `Δ0 = +0.69`; `true_ref_best` HLF `Δ0 = +0.58`; `all_10mDa_fp_best` ALT `Δ0 = -1.55 [-2.48, -0.80]`).

---

## 4. Why Stage 1B Falsified the Hypothesis (Stage 2 Gate: `STOP_AT_STAGE_1B_FALSIFIED`)

All three prespecified Stage 1B gate checks failed (`stage2_executed = false`):

1. **`T18` lost twins on `enveda_0_4` are NOT driven by a `>10 ppm` coherent signed shift:** `0/5` (`0.00`) `enveda_0_4` lost twins have `|delta_all| > 10 ppm` (`+1.68`, `-8.32`, `-2.79`, `-4.35`, `+3.55 ppm`; median `3.6 ppm`). Shifting by `delta_hat_A` yields `MAE_B` `Δ0 = -0.18 ppm [-0.81, +0.51]` (CI includes 0) and **`+0.000`** change in `within_10ppm_B` (`0.716 -> 0.716`). The single `timsbench` lost twin (`ev-4f9a14f26134a3a5`, `delta_all = +14.42 ppm`) has `+29.44 ppm` on the low-`m/z` half vs `+4.76 ppm` on the high-`m/z` half, so applying the low-`m/z` ppm shift worsens high-`m/z` `MAE_B` from `8.78` to `24.45 ppm` (`+15.67 ppm`).
2. **A constant ppm shift fails the low-`m/z` vs high-`m/z` robustness split on every dataset:** Although alternating even/odd peaks show local coherence on `true_ref`, estimating a constant ppm shift from the low-`m/z` half worsens held-out high-`m/z` `MAE_B` relative to `delta = 0` on `enveda_0_4` (`+1.18 ppm [+0.12, +2.35]` best pair; `+1.21 [+0.68, +1.86]` all pairs), `public_np_0_4` (`+0.50 ppm [+0.05, +1.00]` best pair), and in point estimate on `timsbench` (`+2.88 ppm [-0.04, +5.76]` best pair, 95% CI marginally crossing `0`).
3. **Shifting does NOT separate `T18` lost twins from false promotions — measured held-out gains are equal or larger on false-promotion strata:** On `enveda_0_4`, `all_10mDa_fp_best_pair` (`39` pairs, `26` mols) achieves ALT `Δ0 = -1.36 [-2.16, -0.71]` and `within_10ppm_B` `0.777 -> 0.852` (`+0.075`), and `t18_elim_fp_best_pair` (`8` pairs, `5` mols) achieves ALT `Δ0 = -0.78 [-1.95, +0.35]` and `within_10ppm_B` `0.792 -> 0.862` (`+0.070`) — stronger than `enveda_0_4` `t18_lost_twins` (`Δ0 = -0.18`, `within_10ppm_B +0.000`). On `public_np_0_4`, `t18_elim_fp_best_pair` (`10` pairs, `9` mols) is likewise more coherent on both splits (ALT `r = 0.930`, `Δ0 = -3.11`; HLF `r = 0.906`, `Δ0 = -0.48`) than `t18_lost_twins` (ALT `r = 0.851`, `Δ0 = -1.47`; HLF `r = 0.712`, `Δ0 = -0.14`). (Untested hypothesis: promoted wrong-isomer pairs may share identical fragment subformulas, producing comparable pair-specific residual coherence to true references.)
