# LCHO-01 — Energy-Resolved Precursor Survival Yield & Breakdown Slope Specialist

- **Branch:** `exp-lcho-01-survival-yield` · **Track:** `track3` · **Compute:** `0 CU` (100% local CPU, `99.2 s` end-to-end)
- **Verdict:** **`INCONCLUSIVE`** (real orthogonal kinetic signal, positive `+0.00053` point estimate on `np_cho_light_le348 noref`, all guards clean and `np_chno == +0.00000` bit-exact, null control PASS `-0.000622`; 95% CI `[-0.00002, +0.00157]` does not clear strictly `> 0` standalone — not promoted standalone; aligned `oof_scores.parquet` saved for optional `LCHO-10` Stage-2 bundling).
- **Pre-run prediction:** `np_cho_light_le348 noref +0.004` to `+0.010` (`np_cho +0.002` to `+0.005`, board forecast `+0.001` to `+0.002`).

## 1. Hypothesis & Physical Mechanism

Every existing scorer (`GLACIER v2`, `library_match`, `fragments.py`, `analogue.py`) strips `m/z >= precursor_mz - 1.5 Da`, discarding experimental **Precursor Survival Yield**:

$$\text{SY}(s) = \frac{I_{\text{prec}}(s)}{I_{\text{prec}}(s) + \sum_{m < \text{prec} - 1.5} I(s)} \in [0, 1]$$

where $I_{\text{prec}}(s) = \sum_{|m - m_{\text{prec}}| \le 0.05} I(s)$, along with same-adduct multi-CE breakdown slopes $\partial \text{SY} / \partial E$ (per `20 eV` whenever $\ge 2$ single-CE spectra span $\ge 5\text{ eV}$).

We train a **Forward Kinetic Regressor** (50/50 ensemble of shallow `HistGradientBoostingRegressor` + L2 `Ridge`, exported to pure-NumPy JSON with `max_abs_diff = 0.000e+00` sklearn parity) using **only 29 stereo-stripped (`Chem.RemoveStereochemistry`) topological / rigidity / functional-group features** + adduct one-hot + collision energy (`collision_energy_ev`, `is_stepped_ce`, `ce_is_missing`) + instrument bucket (**zero Morgan fingerprint bits**). Shortlisted light-`CHO` candidates (`<= 350.0 Da`, pure `{C, H, O}`, group size `>= 2`) are scored by negative Huber residual concordance on `SY` and multi-CE slope, mean-centered within `(molecule_id, formula_key)`, and combined with `0.0%` prior shrinkage (`tot_new = tot_base + w_sy * s_sy_centered + w_slope * s_slope_centered`, `w >= 0`) via 5-fold nested OOF CLL on `np_0_4`.

## 2. Leak-Free Kinetic Training & Validation Comparison

- **Zero leakage:** Excluded all `15,330` `collect_banned_keys()` (`casmi_files_read = 0`) checked on both table `inchikey14` and RDKit-computed `IK14`, using `combined.parquet` (`enveda-180` + `gnps ToF` + `QTOF`/`Orbitrap` CHO), `metasci_clean.parquet`, and `iimn_propagated_pack.parquet` (`131,086` rows across `59,987` unique `IK14`s).
- **Held-out leak-free validation (20% IK14 split):**

| Kinetic Training Pool | Train Rows | Val `timsTOF CHO` R² / MAE / Spearman $\rho$ | Val `QTOF/Orbi CHO` R² / MAE / Spearman $\rho$ |
|---|---:|---:|---:|
| Pool A: `timsTOF` CHO-only | `312` | `0.6566` / `0.0855` / `0.3763` | `-0.2022` / `0.2391` / `0.1484` |
| Pool B: `timsTOF` all-element | `61,435` | `0.6497` / `0.0840` / `0.3998` | `0.0696` / `0.2012` / `0.2152` |
| **Pool C: `timsTOF` all-elem + `QTOF/Orbi` CHO (selected)** | **`116,008`** | **`0.4669` / `0.1113` / `0.5378`** | **`0.3383` / `0.1642` / `0.5188`** |

- Refitted Pool C on 100% of leak-free data (`131,086` rows), exported to `kinetic_sy_model.json` (`222,429 B`, SHA-256 `7750d2b5…`, pure-NumPy vs sklearn `max_abs_diff = 0.000e+00`).

## 3. Within-Formula Signal & 5-Fold Nested OOF Results (`dev04`)

- **Univariate within-formula signal on `np_0_4` light CHO:**
  - `sy_c` (`314` groups with variance): **`mean_within_group_AUC = 0.5508`**, wins vs formula-group mean **`197 / 314` (`62.7%`)**
  - `sl_c` (`113` multi-CE ladder groups): **`mean_within_group_AUC = 0.5358`**, wins vs formula-group mean **`67 / 113` (`59.3%`)**
  - Near-zero correlation with `tot_base` (`r = 0.0092`), confirming genuine orthogonality.
  - **Bottleneck diagnosis:** On the beaten light-CHO molecules (`answer != top1` under `wave_d_s4_t1a_v2_t1c`), `s_centered` beats the rank-1 decoy on only **`51 / 97` (`52.6%`)** because the top-2 isomers selected by `ens4 + GLACIER v2 + FLARE v1/v2` already share closely matched scaffold rigidity.
- **5-fold nested OOF standardized CLL weights (`l2 = 1.0`, `46,323` active rows):**
  - `mean_w_std(sy, slope) = [0.03375, 0.00000]` (per fold: `0: 0.0216`, `1: 0.0329`, `2: 0.0000`, `3: 0.0777`, `4: 0.0366`; `slope = 0.0` in all 5 folds).

### Incremental Paired Bootstrap vs `wave_d_s4_t1a_v2_t1c` (`10,000` reps, `noref`)

| Slice | N | Base | Cand | Diff | 95% CI | +/- |
|---|---:|---:|---:|---:|---:|---:|
| **`np_cho_light_le348`** | `335` | `0.6227` | `0.6232` | **`+0.00053`** | `[-0.00002, +0.00157]` | `+2/-2` |
| **`np_cho`** | `717` | `0.6496` | `0.6499` | **`+0.00025`** | `[-0.00001, +0.00075]` | `+2/-2` |
| `np_cho_heavy_gt348` | `382` | `0.6732` | `0.6732` | `+0.00000` | `[+0.00000, +0.00000]` | `+0/-0` |
| `np_0_4` | `1029` | `0.7181` | `0.7183` | `+0.00017` | `[-0.00001, +0.00051]` | `+2/-2` |
| `enveda_0_4` | `168` | `0.8590` | `0.8590` | `-0.00001` | `[-0.00003, +0.00000]` | `+0/-1` |
| `enveda_light_le348` | `79` | `0.8697` | `0.8697` | `-0.00002` | `[-0.00007, +0.00000]` | `+0/-1` |
| `enveda_cho` | `87` | `0.7987` | `0.7987` | `-0.00002` | `[-0.00006, +0.00000]` | `+0/-1` |
| `timsbench` | `17` | `0.9118` | `0.9118` | `+0.00000` | `[+0.00000, +0.00000]` | `+0/-0` |
| `np_chno` | `277` | `0.8824` | `0.8824` | `+0.00000` | `[+0.00000, +0.00000]` | `+0/-0` |
| `dev_pubchem_only` | `501` | `0.7029` | `0.7029` | `+0.00000` | `[+0.00000, +0.00000]` | `+0/-0` |
| `gnps_0_4` | `2341` | `0.6236` | `0.6236` | `-0.00002` | `[-0.00011, +0.00004]` | `+2/-1` |

- **`nolib`:** `np_cho_light_le348 +0.00054 [-0.00002, +0.00160]` (`+2/-2`), `np_cho +0.00025` (`+2/-2`).
- **`twins`:** `np_cho_light_le348 +0.00004 [-0.00002, +0.00012]` (`+1/-1`), `np_cho +0.00002` (`+1/-1`).
- **Official `judge.py cube --tier dev04 --baseline wave_d_s4_t1a`:** [`judge_cube_dev04.json`](judge_cube_dev04.json) (`np_0_4 noref +0.0158 [+0.0106, +0.0216]` vs `wave_d_s4_t1a`, i.e. `+0.00017` over `wave_d_s4_t1a_v2_t1c` `+0.0157`).
- **5-seed within-formula null control:** `np_cho_light_le348 noref` mean **`-0.000622 <= +0.0002` (PASS)**.
- **Secondary diagnostic (`> 350 Da` heavy CHO):** `94,948` active rows, `np_cho_heavy_gt348 noref -0.00100 [-0.00390, +0.00069]` (`+3/-1`), confirming the `<= 350 Da` boundary.

## 4. Artifacts

- [`kinetic_sy_model.json`](kinetic_sy_model.json): pure-NumPy JSON kinetic ensemble (`SHA-256: 7750d2b5cb1e3fa388f3314de47f5113b879f2bfee15b41125625cb732afde9a`).
- [`oof_scores.parquet`](oof_scores.parquet): 396,292-row zstd table (`dataset, molecule_id, key, orig_row, s_centered, oof_delta`; `SHA-256: 7347a79983ba5743ee5ecbaa8f0d8cc0fdea112ae2935df7959a4e940585bc20`).
- [`experiment_report.json`](experiment_report.json), [`judge_cube_dev04.json`](judge_cube_dev04.json), [`summary.json`](summary.json).
