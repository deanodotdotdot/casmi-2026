# GLACIER Region-Replacement Independent-Reference Oracle on Close Isomers

**Verdict:** `INFRA` (CPU-only diagnostic, `0 CU`, `0` CASMI reads, `0` `sealed_1_3` reads, `0` `external_check` rows, `0` held-out overlap, `0` production code edits).

> [!IMPORTANT]
> **Scope caveat:** This diagnostic evaluates cached dev-fold (`0–4`) close-isomer pairs (`Tanimoto >= 0.5`) from `gnps_timstof_stress` (`534` directions) and `public_natural_products` (`2` directions) — `536` directions total (`509` unique molecules, `168` connected molecule-pair components). **No Enveda natural products inference is drawn from this GNPS-dominated sample.**

## Key Findings

On cached dev close-isomer pairs scored with the shipped GLACIER similarity metric (`hybrid = 0.50 * cosine + 0.50 * weighted_entropy`, `max(0.01 Da, 15 ppm)` greedy 1-to-1 matching, precursor cut `precursor_mz - 1.5 Da`, query top-60 `>= 0.5%` base peak, candidate top-100 peaks, L1 pre-splice normalization), symmetrically replacing a spectral region in **both** candidate GLACIER simulations (`S_A`, `S_B`) with each candidate's own independent experimental reference (`R_A`, `R_B`) against an untouched query replicate (`Q_A`) shows:

1. **Higher-m/z fragments (`m/z >= 150`) drive almost all of the total close-isomer ranking gain.** Replacing `m/z >= 150` raises win rate from `0.6735` (`base_sim`) to `0.7920` (`Δwin = +0.1185 [+0.0579, +0.1766]`, `Δmargin = +0.1025`), closing **`96.2%`** of the hybrid win-rate oracle gap under L1 pre-splice scaling (`75.4%` of the hybrid margin gap; `65.9%` of win-rate gap and `53.1%` of margin gap under `base_peak = 1.0` scaling; `full_ref` win rate `0.7966`, `Δwin = +0.1231 [+0.0580, +0.1862]`, `Δmargin = +0.1361`). Replacing `m/z < 150` yields `0.7080` (`Δwin = +0.0345 [-0.0117, +0.0812]`, `Δmargin = +0.0255`, **`28.0%`** of the win-rate gap; 95% CI includes `0`). Head-to-head `mz_ge_150 - mz_lt_150`: `Δwin = +0.0840 [+0.0340, +0.1373]`, `Δmargin = +0.0770 [+0.0458, +0.1071]`.
2. **Stronger peaks (`>= 5%` base peak) drive the ranking gain; weak peaks (`0.5–5%`) add almost nothing.** Replacing `height >= 5%` raises win rate to `0.7631` (`Δwin = +0.0896 [+0.0290, +0.1483]`, `Δmargin = +0.1186`, **`72.7%`** of the oracle gap). Replacing `0.5–5%` yields `0.6838` (`Δwin = +0.0103 [-0.0304, +0.0517]`, `Δmargin = +0.0103`, **`8.3%`** of the gap; 95% CI includes `0`). Head-to-head `height_strong - height_weak`: `Δwin = +0.0793 [+0.0114, +0.1431]`, `Δmargin = +0.1083 [+0.0724, +0.1414]`. Within `>= 5%`, both `>= 20%` (`Δwin = +0.0877 [+0.0237, +0.1524]`, `71.2%` of gap) and `5–20%` (`Δwin = +0.0588 [+0.0102, +0.1040]`, `47.7%` of gap) are statistically positive, while `< 0.5%` is near zero (`Δwin = +0.0103 [-0.0088, +0.0292]`, `Δmargin = +0.0005`).
3. **Matched-budget controls separate mass/count volume from per-peak leverage.**
   - **`m/z < 150` vs `m/z >= 150`:** `m/z >= 150` holds nearly twice as much L1 intensity mass (`0.655` vs `0.345` pooled) and more peaks (`61.1` removed / `53.2` inserted vs `38.9` / `21.1`). When subsampled to **matched peak count** (`27.08` peaks) or **matched L1 mass** (`0.266` L1) across 10 seeds, random partial replacement inside `m/z >= 150` does **not** beat `m/z < 150` on win rate (`+0.0047 [-0.0315, +0.0469]` count-matched; `-0.0037 [-0.0416, +0.0364]` L1-matched; and `-0.0295 [-0.0415, -0.0173]` margin under L1-matched random partial splicing). Thus `m/z >= 150`'s large full-band win is consistent with both its larger share of intensity mass (`65.5%`) and coherent full-band replacement (`+0.1810 Δwin / L1` vs `+0.0999 Δwin / L1` for `m/z < 150`).
   - **`0.5–5%` vs `>= 5%` base peak:** Even when strictly matched on **peak count** (`22.35` peaks) or **L1 mass** (`0.162` L1), `height >= 5%` still beats `0.5–5%` on paired `Δmargin` with 95% CIs excluding `0` in both modes (`+0.0886 [+0.0454, +0.1285]` count-matched; `+0.0134 [+0.0027, +0.0242]` L1-matched) and achieves a positive win-rate gain vs `base_sim` under L1 matching (`+0.0476 [+0.0023, +0.0912]` vs `+0.0103 [-0.0304, +0.0517]`), although the paired win-rate difference (`height >= 5%` minus `0.5–5%`) includes `0` in both matched-budget modes (`+0.0470 [-0.0194, +0.1137]` count-matched; `+0.0373 [-0.0081, +0.0841]` L1-matched).
4. **Robust across metrics, pre-splice scaling, and stricter duplicate filtering.** The same ordering and statistical separation hold under `cosine` alone, `entropy` alone, `base_peak = 1.0` pre-splice normalization, and after excluding the `15` directions with `cosine(Q_A, R_A) >= 0.99` (`N = 521`).

## Data Audit, Pairing Rule, and Anti-Duplicate Guards

- **Source cache (READ-ONLY):** `/home/dean/mass-spec-exp-intensity-probes/build/intensity_probes/glacier_isomers/` (`sims/part_*.parquet` plus the three tables below):
  - `evaluation_pairs.parquet`: `84,411` bytes, `sha256=6ac52fd17f98c8a7bdb0fba4aa2099519e1896b66cce4ae3fd78dc1d755bdfad`
  - `evaluation_spectra.parquet`: `3,838,011` bytes, `sha256=84d319b4d48814da86860ce27ecceae2fe0e361dbaa347975562b69df04fa0dc`
  - `sim_tasks.parquet`: `89,288` bytes, `sha256=07a927f3b3636e5a5bdf8edd47be592f225dd188e4c2c64b70bd4bf8c4af6d72`
- **Dev-fold and leakage verification:** Every molecule in the `536` directions maps to dev folds `0–4` in `build/evaluation/{gnps_timstof_stress,public_natural_products}/*/splits.parquet` (`0` `external_check`, `0` `sealed_1_3`, `0` CASMI reads, `0` overlap in keys, molecule IDs, or spectrum IDs with `pipeline.evaluation.identity.load_protected()`).
- **Deterministic label-blind pairing:** Iterate `evaluation_pairs.parquet` filtered to `tanimoto >= 0.5` in canonical `(pair_idx, side)` order (`a->b`, then `b->a`). Keep every direction where query molecule `A` has an independent replicate `rep_spectrum` (`R_A`) and rival `B` has its primary `spectrum` (`R_B`). All `536` directions have `energy == "none"` (`534` `timsTOF`, `2` `Orbitrap`) and all `509` unique `(smiles, instrument)` pairs have cached GLACIER simulations at `(20, 40, 60)` eV merged with shipped `ENVEDA_MERGE_WEIGHTS` (`0.507 / 0.331 / 0.162`). Replicate independence is checked by `spectrum_id` only (`evaluation_spectra.parquet` has no separate acquisition-level column; all directions have `energy == "none"`, and `cosine(Q_A, R_A)` reaches as low as `0.0`, p10 `0.2292`, median `0.8968`, max `0.9964`).
- **Anti-duplicate guards (applied before scoring):**
  - Starting directions: `536` (`534` `gnps_timstof_stress`, `2` `public_natural_products`).
  - Shared `spectrum_id` among `(Q_A, R_A, R_B)`: `0` rejected.
  - Exact byte-identical `(round(mz, 5), round(it/max(it), 5))` after m/z sorting: `0` rejected.
  - Near-copy (identical peak count AND (`exact_cosine >= 0.999` OR `max_mz_diff < 1e-4 Da`)) on `(Q_A, R_A)`, `(Q_A, R_B)`, or `(R_A, R_B)`: `0` rejected (`cosine(Q_A, R_A)` min = `0.0`, p10 = `0.2292`, median = `0.89682`, max = `0.99638`).
  - Post-guard set: **`536` directions**, **`509` unique molecules** (`261` unique query molecules), **`168` connected molecule-pair components**.
  - Stricter sensitivity threshold (`cosine(Q_A, R_A) < 0.99`): removes `15` directions -> `N = 521` (`166` components); removing cross-isomer `>= 0.99` as well yields the identical `N = 521` (`166` components).
- **Identity sanity checks:** `max |raw - prepped| = 4.44e-16` (`base_sim`) and `5.55e-16` (`full_ref`); `max |mz_union - full_ref| = 0.0`; `max |height_union - full_ref| = 0.0`.

## Primary Results (`hybrid`, L1 Pre-Splice, `N = 536`, `168` Components)

All 95% confidence intervals use `2,000` bootstrap draws clustered by connected molecule-pair component (query-molecule-clustered CIs are also recorded in `glacier_region_oracle_report.json` and closely match).

| Arm | Win Rate | ΔWin Rate [95% CI] | ΔMargin | Oracle Gap (Win) | Flips (+/-/=) | Cov (Any) | Peaks Rem / Ins | Mean L1 Rem / Ins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_sim` | 0.6735 | +0.0000 [+0.0000, +0.0000] | +0.0000 | 0.0% | +0 / -0 / =536 | 0.000 | 0.0 / 0.0 | 0.000 / 0.000 |
| `full_ref` | 0.7966 | +0.1231 [+0.0580, +0.1862] | +0.1361 | 100.0% | +138 / -71 / =327 | 1.000 | 100.0 / 74.3 | 1.000 / 1.000 |
| `mz_lt_150` | 0.7080 | +0.0345 [-0.0117, +0.0812] | +0.0255 | 28.0% | +68 / -49 / =419 | 1.000 | 38.9 / 21.1 | 0.447 / 0.244 |
| `mz_ge_150` | 0.7920 | +0.1185 [+0.0579, +0.1766] | +0.1025 | 96.2% | +127 / -63 / =346 | 1.000 | 61.1 / 53.2 | 0.553 / 0.756 |
| `height_weak_0p5_to_5pct` | 0.6838 | +0.0103 [-0.0304, +0.0517] | +0.0103 | 8.3% | +51 / -47 / =438 | 1.000 | 47.4 / 48.3 | 0.122 / 0.203 |
| `height_strong_ge_5pct` | 0.7631 | +0.0896 [+0.0290, +0.1483] | +0.1186 | 72.7% | +129 / -80 / =327 | 1.000 | 33.1 / 17.7 | 0.870 / 0.788 |
| `height_sub_0p5pct` | 0.6838 | +0.0103 [-0.0088, +0.0292] | +0.0005 | 8.3% | +14 / -8 / =514 | 0.715 | 19.4 / 8.2 | 0.009 / 0.009 |
| `height_mid_5_to_20pct` | 0.7323 | +0.0588 [+0.0102, +0.1040] | +0.0234 | 47.7% | +90 / -58 / =388 | 1.000 | 20.9 / 12.2 | 0.250 / 0.203 |
| `height_top_ge_20pct` | 0.7612 | +0.0877 [+0.0237, +0.1524] | +0.0823 | 71.2% | +118 / -70 / =348 | 1.000 | 12.3 / 5.6 | 0.619 / 0.585 |

### Head-to-Head Comparisons (`hybrid`, L1 Pre-Splice)

- `mz_ge_150 - mz_lt_150`: `Δwin = +0.0840` (`[+0.0340, +0.1373]` comp, `[+0.0332, +0.1410]` mol), `Δmargin = +0.0770 [+0.0458, +0.1071]`.
- `height_strong_ge_5pct - height_weak_0p5_to_5pct`: `Δwin = +0.0793` (`[+0.0114, +0.1431]` comp, `[+0.0163, +0.1427]` mol), `Δmargin = +0.1083 [+0.0724, +0.1414]`.
- `height_top_ge_20pct - height_mid_5_to_20pct`: `Δwin = +0.0289` (`[-0.0283, +0.0928]` comp), `Δmargin = +0.0588 [+0.0320, +0.0857]`.

## Matched-Budget Controls (`hybrid`, 10 Seeds)

| Comparison | Mode | Mean Budget | Band A ΔWin [95% CI] | Band B ΔWin [95% CI] | B − A ΔWin [95% CI] | B − A ΔMargin [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| `mz_lt_150` (A) vs `mz_ge_150` (B) | Peak count | 27.08 peaks | +0.0093 [-0.0365, +0.0548] | +0.0140 [-0.0284, +0.0546] | +0.0047 [-0.0315, +0.0469] | -0.0055 [-0.0174, +0.0066] |
| `mz_lt_150` (A) vs `mz_ge_150` (B) | L1 mass | 0.266 L1 | +0.0106 [-0.0335, +0.0533] | +0.0069 [-0.0342, +0.0479] | -0.0037 [-0.0416, +0.0364] | -0.0295 [-0.0415, -0.0173] |
| `height_weak_0p5_to_5pct` (A) vs `height_strong_ge_5pct` (B) | Peak count | 22.35 peaks | +0.0029 [-0.0232, +0.0287] | +0.0499 [-0.0231, +0.1170] | +0.0470 [-0.0194, +0.1137] | +0.0886 [+0.0454, +0.1285] |
| `height_weak_0p5_to_5pct` (A) vs `height_strong_ge_5pct` (B) | L1 mass | 0.162 L1 | +0.0103 [-0.0304, +0.0517] | +0.0476 [+0.0023, +0.0912] | +0.0373 [-0.0081, +0.0841] | +0.0134 [+0.0027, +0.0242] |

## Sensitivity Checks

- **Cosine only (L1):** `full_ref` `Δwin = +0.1250 [+0.0557, +0.1930]`; `mz_ge_150` `+0.1129 [+0.0513, +0.1733]` (`90.3%`) vs `mz_lt_150` `+0.0382 [-0.0069, +0.0839]` (`30.6%`); `height_strong_ge_5pct` `+0.1045 [+0.0421, +0.1679]` (`83.6%`) vs `height_weak_0p5_to_5pct` `+0.0103 [-0.0319, +0.0552]` (`8.2%`).
- **Entropy only (L1):** `full_ref` `Δwin = +0.1343 [+0.0698, +0.2002]`; `mz_ge_150` `+0.1278 [+0.0676, +0.1876]` (`95.1%`) vs `mz_lt_150` `+0.0457 [-0.0010, +0.0896]` (`34.0%`); `height_strong_ge_5pct` `+0.0951 [+0.0285, +0.1597]` (`70.8%`) vs `height_weak_0p5_to_5pct` `+0.0215 [-0.0218, +0.0650]` (`16.0%`).
- **Base-peak = 1.0 pre-splice (`hybrid`):** `mz_ge_150` `+0.0812 [+0.0191, +0.1423]` (`65.9%`) vs `mz_lt_150` `+0.0103 [-0.0337, +0.0527]` (`8.3%`); `height_strong_ge_5pct` `+0.0765 [+0.0124, +0.1367]` (`62.1%`) vs `height_weak_0p5_to_5pct` `+0.0065 [-0.0377, +0.0502]` (`5.3%`).
- **Strict `cosine(Q_A, R_A) < 0.99` (`hybrid`, L1, `N = 521`):** `full_ref` `+0.1161 [+0.0509, +0.1842]`; `mz_ge_150` `+0.1113 [+0.0526, +0.1719]` (`95.9%`) vs `mz_lt_150` `+0.0317 [-0.0150, +0.0800]` (`27.3%`); `height_strong_ge_5pct` `+0.0873 [+0.0253, +0.1488]` (`75.2%`) vs `height_weak_0p5_to_5pct` `+0.0077 [-0.0334, +0.0490]` (`6.6%`).

## Reproduction

Runtime: **`11.39 s`** on 1 CPU core (`nice -n 15`, `OMP_NUM_THREADS=1`).

```bash
OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python -I \
  pipeline/results/diag_glacier_region_oracle/run_glacier_region_oracle.py
```

Outputs:
- [run_glacier_region_oracle.py](run_glacier_region_oracle.py)
- [glacier_region_oracle_report.json](glacier_region_oracle_report.json)
- [summary.json](summary.json)
