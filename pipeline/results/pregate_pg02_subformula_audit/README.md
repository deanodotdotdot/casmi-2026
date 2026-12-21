# PG-02 — 10-Adduct Parent-Constrained Subformula Tokenizer Coverage, Ambiguity & Close-Isomer Audit

- **Branch:** `exp-pg02-subformula-tokenizer-audit` · **Track:** `track3` · **Compute:** `0 CU` (100% local CPU, `33.02 s` total across 7 workers under `nice -n 10` and `OMP_NUM_THREADS=1`; **0 CASMI file reads**)
- **Gate Target:** Locks `tokenizer_spec.json` ahead of `W13-C1` (`exp-w13c-subformula-ranker-fp`, `20–30 CU`)
- **Gate Verdict:**
  - **Recommended grammar:** **`M2`** (`M0` carrier-retained + `M1` carrier-loss + `M2` `±1–2 H•` radical / H-transfer shifts)
  - **Recommended mass tolerance:** **`max(15 ppm, 2 mDa)`** (`floor_2mDa`, `15 ppm`)
  - **Recommended candidate pooling:** **`top_k = 4`** per peak (ranked by grammar tier `M0 < M1 < M2`, then `|ppm_err|` ascending, pooled via ppm-error-weighted softmax attention)
  - **Continuous Fourier `m/z` residual embedding:** **`REQUIRED`** (unassigned base-peak-normalized TIC exceeds the `10%` gate threshold on **8/10 adducts** in `w13_real_strat10k`, **10/10 adducts** in `dev04_all`, and on the **`>500 Da` mass bin** in both `w13_real_strat10k` (`15.69%`) and `dev04_all` (`44.82%`), peaking at **`54.33%`** on `[M+K]+` and **`45.57%`** on `[M+Na]+` in `w13_real_strat10k` and **`57.27%`** on `[M-H]-` in `dev04_all`).
  - **Critical `W13-C1` Sim-vs-Real Shortcut Warning:** `w13_sim_strat3k` (`GLACIER v2` simulated spectra) has **`0.31%`** unassigned TIC vs **`24.38%`** on `w13_real_strat10k` (a **79× gap**). `W13-C1` MUST apply **15–25% stochastic subformula-token dropout** (masking assigned subformulas to `<UNASSIGNED>` while keeping continuous Fourier `m/z`) on `sim_spectra` during training so the unassigned-token rate cannot act as a domain shortcut.

---

## 1. Method & Audited Datasets (Zero CASMI Access)

We implemented a Numba-JIT parent-constrained subformula enumerator ([`subformula_enumerator.py`](subformula_enumerator.py)) covering all **10 elements** (`C, H, N, O, P, S, F, Cl, Br, I`) and all **10 test adducts** (`[M+H]+`, `[M+Na]+`, `[M+K]+`, `[M+NH4]+`, `[M-H2O+H]+`, `[M-2H2O+H]+`, `[M-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`, `[M-H2O-H]-`). Because `m(C) = 12.0 Da` exactly and `m(H) = 1.00782503207 Da`, the solver pins `(C, H)` in `O(1)` per heteroatom tuple `(N, O, P, S, F, Cl, Br, I)` and deduplicates canonical ion compositions `(c, h_ion, n, o, p, s, f, cl, br, i, metal_tag)` across channels. It matches a pure-Python brute-force enumerator bit-for-bit across all 10 adducts and all 3 grammar modes (`test_pg02_subformula_audit.py`).

Three nested grammar modes were audited across `{5, 10, 15, 20} ppm` under both pure ppm (`floor = 0`) and a `2 mDa` low-`m/z` floor (`max(ppm, 2 mDa)`), with zero peak truncation:
- **`M0`:** Strict even-electron subformula retaining the adduct carrier (with dehydrated parent bounds for `[M-H2O+H]+`, `[M-2H2O+H]+`, `[M-H2O-H]-`).
- **`M1`:** `M0` plus adduct-carrier loss (`[F+H]+` from `[M+Na]+`, `[M+K]+`, `[M+NH4]+`; `[F-H]-` from `[M+CH2O2-H]-`, `[M+Cl]-`).
- **`M2`:** `M1` plus `±1–2 H•` radical / H-transfer shifts (odd-electron ions allowed with `RDBE_ion >= -0.5`, including homolytic `Cl•`/`HCOO•` loss to `[M]•-`).

### Overall Coverage & Ambiguity by Dataset (`M2`, `max(15 ppm, 2 mDa)`)

| Dataset (non-CASMI) | Spectra | Above-Prec TIC | Top-32 Peak Assigned | Top-32 TIC Assigned | Full-Spec TIC Assigned | Full-Spec Unassigned TIC | Assigned Unique (`1`) | Assigned `2–3` | Assigned `4+` | Mean Cands / Assigned |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Enveda natural products** (`dev04`) | 785 | 1.1% | 80.76% | 93.51% | 89.97% | **10.03%** | 82.23% | 14.90% | 2.87% | 1.32 |
| **TIMS Bench plant standards** (`dev04`) | 73 | 4.4% | 72.98% | 76.42% | 76.34% | **23.66%** | 95.30% | 4.70% | 0.00% | 1.05 |
| **Public natural products** (`dev04`) | 23,773 | 1.0% | 65.65% | 70.76% | 48.72% | **51.28%** | 80.29% | 14.56% | 5.14% | 1.57 |
| **GNPS timsTOF stress** (`dev04`) | 21,136 | 0.6% | 83.46% | 90.13% | 89.18% | **10.82%** | 58.42% | 27.68% | 13.90% | 2.30 |
| **`dev04_all` pooled** | 45,767 | 0.9% | 73.76% | 78.44% | 58.75% | **41.25%** | 69.51% | 21.07% | 9.43% | 1.92 |
| **`w13_real_strat10k`** (10 adducts × 4 bins) | 9,958 | 1.2% | 71.13% | 78.77% | 75.62% | **24.38%** | 66.63% | 24.44% | 8.93% | 1.91 |
| **`w13_sim_strat3k`** (`GLACIER v2` parity) | 3,000 | 0.1% | 99.15% | 99.68% | 99.69% | **0.31%** | 84.61% | 12.11% | 3.28% | 1.34 |

---

## 2. Mode × Tolerance Sweep (`w13_real_strat10k`)

| Tolerance Mode | Grammar | `5 ppm` (p32 / TIC / u1 / 4+) | `10 ppm` (p32 / TIC / u1 / 4+) | `15 ppm` (p32 / TIC / u1 / 4+) | `20 ppm` (p32 / TIC / u1 / 4+) |
|---|---|---|---|---|---|
| `pure_ppm` | `M0` | 33.2% / 39.0% / 95.3% / 0.5% | 43.4% / 49.9% / 88.9% / 1.4% | 48.3% / 54.5% / 83.0% / 2.7% | 51.4% / 57.2% / 77.9% / 4.3% |
| `pure_ppm` | `M1` | 42.4% / 49.4% / 93.7% / 0.8% | 55.2% / 62.8% / 86.3% / 2.3% | 60.8% / 68.0% / 80.0% / 3.9% | 64.0% / 70.6% / 74.2% / 5.9% |
| `pure_ppm` | `M2` | 50.0% / 55.2% / 86.0% / 2.3% | 63.9% / 69.2% / 75.2% / 5.5% | 69.8% / 74.7% / 67.5% / 9.0% | 73.1% / 77.4% / 61.3% / 12.4% |
| **`floor_2mDa`** | `M0` | 44.6% / 50.1% / 90.2% / 0.8% | 46.5% / 52.6% / 87.6% / 1.4% | 49.1% / 55.2% / 82.8% / 2.6% | 51.7% / 57.4% / 77.9% / 4.2% |
| **`floor_2mDa`** | `M1` | 57.1% / 63.3% / 86.2% / 1.3% | 59.2% / 66.2% / 83.9% / 2.2% | 61.9% / 68.8% / 79.4% / 3.9% | 64.4% / 70.9% / 74.1% / 5.8% |
| **`floor_2mDa`** | **`M2`** | 66.1% / 69.9% / 74.3% / 4.5% | 68.4% / 72.9% / 71.4% / 5.9% | **71.1% / 75.6% / 66.6% / 8.9%** | 73.6% / 77.8% / 61.1% / 12.3% |

*Key takeaway:* Adding a `2 mDa` floor rescues low-`m/z` timsTOF fragments (`+14.7 pp` TIC at `5 ppm`, `+3.7 pp` at `10 ppm`) with negligible ambiguity inflation. Stepping from `10 ppm` to `15 ppm` lifts Enveda natural products full-spectrum TIC from `85.1%` to `90.0%` (`93.5%` top-32 TIC) while keeping `4+` ambiguity at `2.87%` on Enveda and `8.93%` on `w13_real_strat10k`.

---

## 3. Stratification Across All 10 Adducts (`max(15 ppm, 2 mDa)`)

### `w13_real_strat10k` (Deterministic Stratified Sample Across All 10 Adducts)

| Adduct | Spectra | `M0` TIC | `M1` TIC | `M2` TIC | **`M2` Unassigned TIC** | `M2` Top-32 Peak | `M2` Unique (`1`) | `M2` `2–3` | `M2` `4+` | Mean Cands |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `[M+CH2O2-H]-` | 1,000 | 64.89% | 88.10% | 92.48% | 7.52% | 73.03% | 57.81% | 29.89% | 12.29% | 2.10 |
| `[M-H]-` | 1,158 | 82.78% | 82.78% | 90.84% | 9.16% | 71.11% | 53.69% | 33.48% | 12.83% | 2.06 |
| `[M+H]+` | 1,164 | 79.80% | 79.80% | 87.34% | **12.66%** | 79.67% | 65.58% | 26.49% | 7.93% | 1.90 |
| `[M+NH4]+` | 1,144 | 31.65% | 78.67% | 85.54% | **14.46%** | 75.49% | 64.72% | 29.67% | 5.62% | 1.65 |
| `[M+Cl]-` | 1,052 | 34.33% | 80.21% | 84.06% | **15.94%** | 72.88% | 44.05% | 29.05% | 26.90% | 3.83 |
| `[M-H2O+H]+` | 1,158 | 77.50% | 77.50% | 82.94% | **17.06%** | 78.37% | 86.17% | 12.44% | 1.39% | 1.23 |
| `[M-2H2O+H]+` | 1,070 | 72.42% | 72.42% | 78.91% | **21.09%** | 76.06% | 92.99% | 6.90% | 0.11% | 1.08 |
| `[M-H2O-H]-` | 78 | 61.32% | 61.32% | 67.99% | **32.01%** | 60.70% | 65.29% | 25.23% | 9.48% | 1.90 |
| `[M+Na]+` | 1,163 | 33.83% | 46.59% | 54.43% | **45.57%** | 52.72% | 46.26% | 37.72% | 16.02% | 2.51 |
| `[M+K]+` | 971 | 21.27% | 36.95% | 45.67% | **54.33%** | 52.60% | 50.91% | 30.77% | 18.32% | 2.80 |

- **`M0 -> M1` carrier-loss impact:** `+47.0 pp` on `[M+NH4]+`, `+45.9 pp` on `[M+Cl]-`, `+23.2 pp` on `[M+CH2O2-H]-`, `+15.7 pp` on `[M+K]+`, and `+12.8 pp` on `[M+Na]+`.
- **`M1 -> M2` radical/H-transfer impact:** `+3.9` to `+8.7 pp` across all 10 adducts.
- **Metal-cationized adducts (`[M+Na]+`, `[M+K]+`)** still leave `45.6%–54.3%` of TIC unassigned (due to metal-mediated rearrangements, salt clusters, and co-isolated contaminants), proving that a pure discrete subformula tokenizer cannot safely represent `[M+Na]+`/`[M+K]+` without continuous `m/z` residual tokens.

---

## 4. Stratification by Precursor Mass Bin (`M2`, `max(15 ppm, 2 mDa)`)

| Dataset | Mass Bin | Spectra | Top-32 Peak Assigned | Full-Spec TIC Assigned | **Unassigned TIC** | Unique (`1`) | `2–3` | `4+` | `5+` | Mean Cands |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Enveda NP** | `<250 Da` | 101 | 73.76% | 91.41% | 8.59% | 89.84% | 10.16% | 0.00% | 0.00% | 1.10 |
| **Enveda NP** | `250–350 Da` | 200 | 76.63% | 88.33% | **11.67%** | 94.66% | 5.32% | 0.02% | 0.00% | 1.06 |
| **Enveda NP** | `350–500 Da` | 296 | 81.63% | 89.71% | **10.29%** | 84.46% | 14.93% | 0.61% | 0.36% | 1.20 |
| **Enveda NP** | `>500 Da` | 188 | 87.55% | 91.45% | 8.55% | 63.69% | 26.10% | **10.20%** | 6.90% | 1.86 |
| **`w13_real_strat10k`** | `<250 Da` | 2,147 | 51.46% | 53.29% | **46.71%** | 93.33% | 6.66% | 0.02% | 0.00% | 1.07 |
| **`w13_real_strat10k`** | `250–350 Da` | 2,618 | 70.36% | 77.07% | **22.93%** | 68.24% | 28.24% | 3.52% | 1.26% | 1.48 |
| **`w13_real_strat10k`** | `350–500 Da` | 2,634 | 79.08% | 82.60% | **17.40%** | 61.01% | 28.20% | 10.79% | 6.32% | 1.88 |
| **`w13_real_strat10k`** | `>500 Da` | 2,559 | 78.20% | 84.31% | **15.69%** | 57.80% | 25.25% | **16.96%** | 12.44% | 2.81 |
| **`dev04_all`** | `>500 Da` | 12,566 | 81.27% | 55.18% | **44.82%** | 54.97% | 25.64% | **19.40%** | 14.57% | 2.97 |

---

## 5. Close-Isomer Discriminating Peaks Audit (`dev04`, `Tanimoto >= 0.5`)

Across `dev04`, we extracted **1,913 same-formula, same-adduct close-isomer pairs** (`Tanimoto >= 0.5`, Morgan r=2 2048-bit; `1,168` pairs from `public_natural_products`, `745` pairs from `gnps_timstof_stress`, `0` pairs from `enveda_natural_products` which has only 3 multi-isomer formulas, none with `Tanimoto >= 0.5`), yielding **117,497 isomer-discriminating peaks** (bright in isomer A with `I >= 5%` base peak and `mz <= precursor - 0.5 Da`, absent or `>= 5×` weaker in isomer B):

| Tolerance & Grammar | Zero (`0`) Assigned | Unique (`1`) Assigned | Ambiguous `2–3` | Ambiguous `4+` | Top-32 Discriminating TIC Assigned |
|---|---:|---:|---:|---:|---:|
| `pure_ppm`, `M0`, `10 ppm` | 47.89% | 50.50% | 1.52% | 0.08% | — |
| `pure_ppm`, `M1`, `10 ppm` | 44.83% | 52.46% | 2.47% | 0.25% | — |
| `floor_2mDa`, `M1`, `15 ppm` | 36.24% | 58.21% | 4.81% | 0.75% | — |
| **`floor_2mDa`, `M2`, `15 ppm`** | **28.17%** | **63.72%** | **6.79%** | **1.31%** | **74.98%** |

- Among assigned close-isomer discriminating peaks at `M2`, `max(15 ppm, 2 mDa)`, **`88.71%` receive a UNIQUE (`1`) subformula** and **`98.98%` have `<= 4` candidates** — confirming that exact subformula tokenization carries clean, low-ambiguity discriminating signal on ~72% of isomer-separating peaks while the remaining **28.17% unassigned discriminating peaks** strictly require continuous Fourier `m/z` residual embeddings so `W13-C1` never blinds itself to them.

---

## 6. Artifacts & Reproducibility

- [`subformula_enumerator.py`](subformula_enumerator.py): Fast Numba `O(1)` `(C, H)` 10-adduct, 10-element parent-constrained subformula enumerator + pure-Python brute-force reference.
- [`run_audit.py`](run_audit.py): Deterministic `0-CU` audit runner (`seed = 20261204`, `nice -n 10`, `OMP_NUM_THREADS=1`, zero CASMI reads).
- [`tokenizer_spec.json`](tokenizer_spec.json): Machine-readable `W13-C1` gate specification (`pg02_tokenizer_spec/v1`).
- [`audit_report.json`](audit_report.json): Complete stratified tables across all datasets, all 10 adducts, all 4 mass bins, 4 tolerances × 2 floors × 3 grammar modes, and close-isomer discriminating peaks.
- [`summary.json`](summary.json): Validated `experiment_summary/v1` registry record.
- [`pipeline/tests/test_pg02_subformula_audit.py`](../../tests/test_pg02_subformula_audit.py): Unit tests verifying bit-exact brute-force parity across all 10 adducts, 10 elements, 3 grammar modes, monotonicity, and `tokenizer_spec.json` gate invariants.
