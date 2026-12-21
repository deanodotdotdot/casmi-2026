# Astra CPU-Only Dev-Score Provenance Audit: T07/T33 W13-C1 Same-Input `up_to_3` + `read_spectra` Replay

## Executive Summary

This self-contained CPU-only audit (`0 CU`, `246.92 s` wall-clock, `0` CASMI reads, `0` `sealed_1_3` reads, `0` `external_check` rows, `0` production code edits) tests whether the input-provenance mismatch between `T07`'s cached `W13-C1` scores (`queries/up_to_16_spectra.parquet` via a direct parquet loader) and the `dev04_cube` / live `isomer_rank/stage.py` path (`evaluation_runs/<ds>/up_to_3_spectra/spectra/spectra.parquet` via `read_spectra`) distorts the `T33` dev-fold evaluation on **Enveda natural products** (`enveda_0_4`, `n=168`) and **TIMS Bench plant standards** (`timsbench`, `n=17`).

**Key findings:**

1. **Zero full-stack `T33` distortion on `enveda_0_4` and `timsbench`:** Under frozen `T33` weights (`mol_top1_pubchem`, `w_base=0.02`, `w_pub=0.35`, `h1_frac=0.25`, exact variance lock `stdR == 1.0`, `max_abs_std_ratio_err = 0.0`, `0%` prior shrinkage), replaying `W13-C1` on the exact `dev04_cube` `up_to_3` spectra through `read_spectra` (**Arm 2**) produces **bit-identical full-stack MRR@25 and `0` changed molecules** compared to cached `T07` `up_to_16` scores (**Arm 0**) across BOTH `noref` and `twins` modes (`enveda_0_4` `Arm 2 vs Arm 0 = +0.0000`, `+0/-0/168`; `enveda_pubchem_only` `+0.0000`, `+0/-0/1`; `timsbench` parity view `+0.0000`, `+0/-0/17`). The true same-input `W13-C1` gain on `enveda_0_4` (`+0.0030` in both `noref` and `twins`, driven by `+0.5000` on `enveda_pubchem_only` `n=1`) is fully preserved.
2. **Standalone `W13-C1` (`H12`) does lose `-0.0157` MRR@25 from the archived `up_to_3` cleaned spectra file, not from `read_spectra` filtering:** On `enveda_0_4`, `read_spectra` keeps `785/785` `up_to_16` scans (`Arm 1 vs Arm 0` standalone `H12` diff `= +0.0000`, `z_h2` Pearson `r = 1.000000`). Moving from raw `up_to_16` (`785` scans, mean `4.673`/mol) to the archived `up_to_3` cleaned spectra file (`423` scans, mean `2.518`/mol; fewer scans and Stage-1 filtered/shorter peak lists — `378/432` Enveda scans have shorter peak lists in `up_to_3` vs raw `up_to_16`) lowers standalone `H12` MRR@25 by `-0.0157` (`0.4606 -> 0.4450`, 95% CI `[-0.0391, +0.0068]`, `+14/-32/122`), while per-molecule shortlist `z`-scores remain tightly correlated (`z_h2` `r = 0.9924`, `z_h1_bce` `r = 0.9961`).
3. **Important live-pipeline finding on unlabeled adducts (`timsbench`):** On raw `timsbench` `up_to_16_spectra.parquet`, all `73/73` scans have `<null>` adduct. Passing that file through `isomer_rank.stage.read_spectra(..., ranker_columns=True)` (**Arm 1**) drops all `73/73` scans (`unknown_adduct = 73`, `0/1,700` shortlist rows scored, standalone `H12` MRR@25 `0.3133 -> 0.0000`) **before** `apply_stage_subformula_ranker` can invoke `infer_missing_adduct=True`. On the `up_to_3` parity view (`44/44` documented conditional adducts), `infer_missing_adduct=False` vs `True` after `read_spectra` (**Arm 3b vs Arm 2**) and direct vs `read_spectra` (**Arm 3a vs Arm 2**) are both bit-exact `0.0` (`max_abs_diff = 0.0`).

---

## 1. Exact Scan & Adduct Provenance (`enveda_0_4` and `timsbench`)

> **TIMS Bench Parity-View Notice:** `evaluation_runs/timsbench_plant_standards/up_to_3_spectra/spectra/spectra.parquet` contains documented conditional adducts (`44` scans) and is used **solely as a parity view** against `dev04_cube`. By contrast, raw `queries/up_to_16_spectra.parquet` contains `73` unlabeled (`<null>`) scans that are all filtered out by `isomer_rank.stage.read_spectra`.

| Dataset (dev04 folds 0-4) | Source | Mols | Raw Scans | Scans/Mol (min / med / mean / max) | `ADDUCT_TO_ID` Known / Unknown | `read_spectra` Kept Scans | `read_spectra` Dropped (`unknown_adduct` / `no_usable_precursor` / `empty`) |
| --- | --- | ---: | ---: | --- | --- | ---: | --- |
| `enveda_natural_products` | Raw `up_to_16` | 168 | 785 | 1 / 4.0 / 4.673 / 13 | 785 / 0 | **785** (168 mols) | 0 / 0 / 0 |
| `enveda_natural_products` | Cube `up_to_3` | 168 | 423 | 1 / 3.0 / 2.518 / 3 | 423 / 0 | **423** (168 mols) | 0 / 0 / 0 |
| `timsbench_plant_standards` | Raw `up_to_16` | 17 | 73 | 1 / 4.0 / 4.294 / 13 | 0 / 73 (`<null>`) | **0** (0 mols) | 73 / 0 / 0 |
| `timsbench_plant_standards` | Cube `up_to_3` *(parity view)* | 17 | 44 | 1 / 3.0 / 2.588 / 3 | 44 / 0 | **44** (17 mols) | 0 / 0 / 0 |

**Adduct breakdowns (kept by `read_spectra`):**
- `enveda_0_4` raw `up_to_16` (`785`): `[M+H]+` 387, `[M-H]-` 186, `[M+CH2O2-H]-` 74, `[M+NH4]+` 63, `[M+Na]+` 46, `[M+K]+` 10, `[M-H2O+H]+` 10, `[M+Cl]-` 6, `[M-2H2O+H]+` 3.
- `enveda_0_4` cube `up_to_3` (`423`): `[M+H]+` 215, `[M-H]-` 93, `[M+CH2O2-H]-` 36, `[M+Na]+` 34, `[M+NH4]+` 27, `[M+K]+` 8, `[M-H2O+H]+` 5, `[M+Cl]-` 4, `[M-2H2O+H]+` 1.
- `timsbench` raw `up_to_16` (`73` raw -> `0` kept): `<null>` 73 (all dropped as `unknown_adduct`).
- `timsbench` cube `up_to_3` parity view (`44`): `[M+H]+` 29, `[M+Na]+` 10, `[M-H]-` 3, `[M+K]+` 1, `[M-2H2O+H]+` 1.

---

## 2. Live Repro Parity Check (Zero Code-Drift Confound)

Before comparing arms, we re-scored a deterministic sample directly from raw `up_to_16_spectra.parquet` with the frozen checkpoint (`w13c1_subformula_v2_last.pt`, SHA-256 `9d0b1839...ad3dc`, `per_candidate_formula=True, infer_missing_adduct=True`) and compared against cached `w13c1_v2_dev04_scores_t07.parquet` (SHA-256 `7acc6051...fa235`):

- `enveda_0_4` (`10` mols, `969` shortlist rows): `max|dh2| = 1.0e-6`, `max|dh1| = 5.0e-5`, `max|dz_h2| = 3.4e-5`, `max|dz_h1| = 1.0e-6` (`r = 1.000000`).
- `timsbench` (`5` mols, `500` shortlist rows): `max|dh2| = 9.0e-6`, `max|dh1| = 1.5e-5`, `max|dz_h2| = 2.2e-4`, `max|dz_h1| = 0.0` (`r = 1.000000`).

---

## 3. Factorial Decomposition: Score Parity & Standalone `H12` MRR@25

All 5 arms were evaluated on the exact same fixed `dev04_cube` shortlist (`16,747` rows on `enveda_0_4`; `1,700` rows on `timsbench`):

| Comparison | Dataset | `z_h2` Pearson `r` | `z_h2` MAE | `z_h1_bce` Pearson `r` | Standalone `H12` MRR@25 Diff | 95% Bootstrap CI | `+W / -L / T` |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `Arm 1 (up16 read_spectra)` vs `Arm 0 (cached up16)` | `enveda_0_4` | 1.000000 | 0.000002 | 1.000000 | `+0.000000` | `[+0.0000, +0.0000]` | `+0 / -0 / 168` |
| `Arm 2 (up3 read_spectra)` vs `Arm 1 (up16 read_spectra)` | `enveda_0_4` | 0.992365 | 0.070826 | 0.996052 | `-0.015652` | `[-0.0391, +0.0068]` | `+14 / -32 / 122` |
| `Arm 2 (up3 read_spectra)` vs `Arm 0 (cached up16)` | `enveda_0_4` | 0.992365 | 0.070826 | 0.996052 | `-0.015652` | `[-0.0391, +0.0068]` | `+14 / -32 / 122` |
| `Arm 3a (up3 direct ima=on)` vs `Arm 2 (up3 read_spectra)` | `enveda_0_4` | 1.000000 | 0.000000 | 1.000000 | `+0.000000` | `[+0.0000, +0.0000]` | `+0 / -0 / 168` |
| `Arm 3b (up3 rs ima=off)` vs `Arm 2 (up3 read_spectra)` | `enveda_0_4` | 1.000000 | 0.000000 | 1.000000 | `+0.000000` | `[+0.0000, +0.0000]` | `+0 / -0 / 168` |
| `Arm 1 (up16 read_spectra)` vs `Arm 0 (cached up16)` | `timsbench` | n/a (`0` scored) | 0.783196 | n/a (`0` scored) | `-0.313288` | `[-0.4879, -0.1607]` | `+0 / -15 / 2` |
| `Arm 2 (up3 parity view)` vs `Arm 0 (cached up16)` | `timsbench` *(parity)* | 0.991102 | 0.073151 | 0.984193 | `-0.039866` | `[-0.1629, +0.0313]` | `+5 / -1 / 11` |
| `Arm 3a (up3 direct)` vs `Arm 2 (up3 parity view)` | `timsbench` *(parity)* | 1.000000 | 0.000000 | 1.000000 | `+0.000000` | `[+0.0000, +0.0000]` | `+0 / -0 / 17` |
| `Arm 3b (up3 rs ima=off)` vs `Arm 2 (up3 parity view)` | `timsbench` *(parity)* | 1.000000 | 0.000000 | 1.000000 | `+0.000000` | `[+0.0000, +0.0000]` | `+0 / -0 / 17` |

Standalone `H12` MRR@25 by arm:
- `enveda_0_4`: `Arm 0 = 0.460640`, `Arm 1 = 0.460640`, `Arm 2 = Arm 3a = Arm 3b = 0.444988`.
- `timsbench`: `Arm 0 = 0.313288`, `Arm 1 = 0.000000` (all 73 scans filtered by `read_spectra`), `Arm 2 = Arm 3a = Arm 3b = 0.273422` (parity view).

---

## 4. Full-Stack Paired Per-Molecule Evaluation (Frozen `T33` & `T07` Weights)

Evaluated on `dev04_cube` (`wave_d_s4_t1a_v2_t1c` baseline, `stdR == 1.0`, `max_abs_std_ratio_err = 0.0`, `0%` prior shrinkage, `2,000` bootstrap draws, zero refitting).

### Frozen `T33` (`mol_top1_pubchem`, `w_base=0.02`, `w_pub=0.35`, `h1_frac=0.25`)

| Mode | Slice | `n` | Baseline (`w=0`) | `Arm 0 - Base` (cached `up16`) | `Arm 2 - Base` (replay `up3 rs`) | `Arm 2 - Arm 0` (total mismatch) | `Arm 1 - Arm 0` (filter) | `Arm 2 - Arm 1` (scans) |
| --- | --- | ---: | ---: | --- | --- | --- | --- | --- |
| `noref` | `enveda_0_4` | 168 | `0.859039` | `+0.002988` `[+0.0000, +0.0090]` (`+2/-0`) | `+0.002988` `[+0.0000, +0.0090]` (`+2/-0`) | **`+0.000000`** (`+0/-0`) | `+0.000000` (`+0/-0`) | `+0.000000` (`+0/-0`) |
| `noref` | `enveda_pubchem_only` | 1 | `0.500000` | `+0.500000` `[+0.5000, +0.5000]` (`+1/-0`) | `+0.500000` `[+0.5000, +0.5000]` (`+1/-0`) | **`+0.000000`** (`+0/-0`) | `+0.000000` (`+0/-0`) | `+0.000000` (`+0/-0`) |
| `noref` | `timsbench` *(parity)* | 17 | `0.911765` | `+0.000000` `[+0.0000, +0.0000]` (`+0/-0`) | `+0.000000` `[+0.0000, +0.0000]` (`+0/-0`) | **`+0.000000`** (`+0/-0`) | `+0.000000` (`+0/-0`) | `+0.000000` (`+0/-0`) |
| `twins` | `enveda_0_4` | 168 | `0.934474` | `+0.002976` `[+0.0000, +0.0089]` (`+1/-0`) | `+0.002976` `[+0.0000, +0.0089]` (`+1/-0`) | **`+0.000000`** (`+0/-0`) | `+0.000000` (`+0/-0`) | `+0.000000` (`+0/-0`) |
| `twins` | `enveda_pubchem_only` | 1 | `0.500000` | `+0.500000` `[+0.5000, +0.5000]` (`+1/-0`) | `+0.500000` `[+0.5000, +0.5000]` (`+1/-0`) | **`+0.000000`** (`+0/-0`) | `+0.000000` (`+0/-0`) | `+0.000000` (`+0/-0`) |
| `twins` | `timsbench` *(parity)* | 17 | `1.000000` | `+0.000000` `[+0.0000, +0.0000]` (`+0/-0`) | `+0.000000` `[+0.0000, +0.0000]` (`+0/-0`) | **`+0.000000`** (`+0/-0`) | `+0.000000` (`+0/-0`) | `+0.000000` (`+0/-0`) |

### Frozen `T07` Uniform (`w=0.015`, `h1_frac=0.25`)

- Across all slices (`enveda_0_4`, `enveda_pubchem_only`, `timsbench`) and both modes (`noref`, `twins`): `Arm 0 - Base = +0.000000`, `Arm 2 - Base = +0.000000`, `Arm 2 - Arm 0 = +0.000000` (`+0/-0`).

### Changed Molecules Between `Arm 2` and `Arm 0` (Frozen `T33`)

- **`0` molecules changed rank** between `Arm 2 (up_to_3 read_spectra)` and `Arm 0 (cached T07 up_to_16)` in `enveda_0_4` (`noref` and `twins`) and `timsbench` (`noref` and `twins`).

---

## 5. Read-Only `T08` Weight Sensitivity Diagnostic Curve (`Arm 2` vs `Arm 0`)

No fitting or selection — strictly diagnostic comparison of `Arm 2` (`up_to_3 read_spectra`) vs `Arm 0` (`cached up_to_16`) on `enveda_0_4` (`n=168`) and `timsbench` (`n=17`):

| `w_base` | `w_pub` | `enveda_0_4` `noref` (`A0-B` / `A2-B` / `A2-A0`) | `enveda_0_4` `twins` (`A0-B` / `A2-B` / `A2-A0`) | `timsbench` `noref` & `twins` (`A2-A0`) |
| ---: | ---: | --- | --- | --- |
| 0.015 | 0.015 | `+0.0000` / `+0.0000` / `+0.0000` (`+0/-0`) | `+0.0000` / `+0.0000` / `+0.0000` (`+0/-0`) | `+0.0000` (`+0/-0`) |
| 0.020 | 0.020 | `+0.0000` / `+0.0000` / `+0.0000` (`+0/-0`) | `+0.0000` / `+0.0000` / `+0.0000` (`+0/-0`) | `+0.0000` (`+0/-0`) |
| 0.020 | 0.050 | `+0.0000` / `-0.0002` / `-0.0002` (`+0/-1`) | `+0.0000` / `-0.0002` / `-0.0002` (`+0/-1`) | `+0.0000` (`+0/-0`) |
| 0.020 | 0.100 | `+0.0000` / `+0.0000` / `+0.0000` (`+0/-0`) | `+0.0000` / `+0.0000` / `+0.0000` (`+0/-0`) | `+0.0000` (`+0/-0`) |
| 0.020 | 0.200 | `+0.000012` / `+0.000012` / `+0.0000` (`+0/-0`) | `+0.0000` / `+0.0000` / `+0.0000` (`+0/-0`) | `+0.0000` (`+0/-0`) |
| 0.020 | 0.350 | `+0.0030` / `+0.0030` / `+0.0000` (`+0/-0`) | `+0.0030` / `+0.0030` / `+0.0000` (`+0/-0`) | `+0.0000` (`+0/-0`) |

---

## 6. Reproducibility & Artifacts

- Script: `pipeline/results/diag_t07_spectra_parity/run_t07_spectra_parity_audit.py`
- Full JSON report: `pipeline/results/diag_t07_spectra_parity/t07_spectra_parity_report.json`
- Run command:
  ```bash
  nice -n 15 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    .venv/bin/python -I pipeline/results/diag_t07_spectra_parity/run_t07_spectra_parity_audit.py
  ```
- Runtime: `246.92 s` total (`0.10 s` provenance, `234.96 s` CPU scoring of all arms, `10.69 s` dev04 cube full-stack evaluation).
- Threading note: the script called `torch.set_num_threads(2)` at module import under `nice -n 15` and `OMP_NUM_THREADS=1`; `locks.torch_num_threads` in `t07_spectra_parity_report.json` recorded `32` when queried at the end of `main()` after `judge.score_arrangement_on_cube` ran.
