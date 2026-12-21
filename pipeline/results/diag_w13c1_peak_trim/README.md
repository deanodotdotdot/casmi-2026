# W13-C1 Spectrum-Tower Masked-Peak Length Bucketing & Trimming Pilot (CPU-Only)

## Executive Summary

- **Verdict:** `LOW_END_TO_END_ROI_ON_CPU_DEFER_OR_OPTIONAL` (`verdict: "INFRA"`, `track: "track3"`, `0.0 CU`, `0` CASMI / `0` `sealed_1_3` / `0` `external_check` reads, zero production code edits).
- **Parity & Safety (100% PASS):** Slicing only peak axes (`[:L_max]`) in `model.encode_spectra(...)` and restoring original row order plus zero-padding back to `max_peaks=64` before Head-2 is mathematically lossless:
  - `trimmed_exact` (length-sorted contiguous `batch_size=64` chunks): **bit-exact `0.00e+00`** FP32 diff across all spectrum-tower tensors (`mean_fp_logits`, `global_vec`, `peak_weights`, `peak_tokens_valid`, `peak_tokens_masked`) and scorer arrays (`h1_bce`, `h2`, `z_h1_bce`, `z_h2`) on both Enveda25 (`2,469` candidates) and TIMS Bench (`1,700` candidates).
  - `trimmed_bucket8` (8-peak buckets): `max_abs_diff <= 4.77e-06` on `mean_fp_logits`, `<= 2.38e-07` on `h2`, `0.0` on masked peak slots.
  - **Rank agreement:** **`0` answer rank flips** and **`0` full candidate-order flips** on standalone `H12` and full-stack `T33` (`mol_top1_pubchem`, `w_base=0.02`, `w_pub=0.35`, `h1_frac=0.25`, `stdR == 1.0`, `max_abs_std_ratio_err == 0.0`) across `noref` and `twins`.
  - **Mandatory 10-case edge-case mask suite** (`0, 1, 2, 7, 8, 9, 15, 32, 64`, scrambled `[64, 0, 9, 1, 32, 7, 8]`): **10/10 PASS** (`0` NaNs, exact `(B, 64, ...)` shapes, exact `peak_mask`, masked slots exact `0.0`).
- **Controlled 1-Core Throughput & RAM (`taskset -c 31`, `torch_num_threads == 1`, `torch_num_interop_threads == 1`):**
  - **Spectrum-tower-only (warm, 3x `ABABAB`):**
    - **TIMS Bench (`17` mols, `94` rows, `74.47% <= 32` peaks):** `trimmed_exact` achieves **`1.78x` (`+43.75%` wall saved: `1.575s -> 0.886s`)**; `trimmed_bucket8` (1-pass ref) achieves **`2.35x` (`+57.43%` wall saved: `1.575s -> 0.671s`)**.
    - **Enveda 25-mol slice (`25` mols, `280` rows, `74.29% == 64` peaks):** `trimmed_exact` achieves **`1.01x` (`+0.75%` wall saved: `4.803s -> 4.767s`)** because 4 of 5 contiguous 64-row batches hit `L_max = 64`; `trimmed_bucket8` avoids dragging short rows into `L=64` batches and achieves **`1.16x` (`+13.67%` wall saved: `4.803s -> 4.146s`)**.
  - **Full 4-stage End-to-End (cold isolated `taskset -c 31` subprocesses, `baseline` vs `trimmed_exact`):**
    - Combined (`42` mols): `49.517s -> 48.251s` (**`1.026x`**, **`+2.56%`** saved; Enveda25 `+1.39%`, TIMS Bench `+8.50%`).
    - Warm TIMS Bench full 4-stage (2x `ABAB`): `7.931s -> 7.341s` (**`1.080x`**, **`+7.44%`** saved).
    - **Peak RAM (isolated subprocesses):** `VmHWM` `2168.59 MiB -> 2153.38 MiB` (`-15.21 MiB`); `ru_maxrss` `2185.59 MiB -> 2185.59 MiB` (`0.0 MiB`).
  - **Why End-to-End CPU ROI is Modest:** In the 4-stage CPU profile, the spectrum tower is only **`11.30%`** of Enveda25 cold wall time (`18.54%` of TIMS Bench; `12.46%` combined), while molecule Graphormer + FP5286 encoding (`44.09%` Enveda25 cold, `79.78%` TIMS Bench) and cold Numba JIT tokenization (`44.34%` Enveda25 cold, `1.04%` TIMS Bench once JIT-warm) dominate. Peak trimming is therefore **low-priority / optional** for CPU-only scoring (if implemented later, prefer **8-peak bucketing** over contiguous length-sorted 64-row chunks so short spectra are not pulled up to `L=64`).

---

## Strict Single-Core Governance & Pre-Cap Incident Root Cause

- **Pre-cap incident (discarded):** An earlier unpinned run (PID `1588103`) spiked to **25.9 real cores** across 37 OS threads at `09:36 UTC` despite `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `OPENBLAS_NUM_THREADS=1`. Direct verification showed that without Linux CPU affinity pinning before Python startup, PyTorch initializes `interop=32` threads, Numba defaults to `32` threads, and PyArrow initializes an `8`-thread IO pool. **All timings from PID `1588103` were discarded and are NOT reported here.**
- **Controlled 1-core protocol:** Every timing in [w13c1_peak_trim_report.json](w13c1_peak_trim_report.json) comes from a fresh run launched with `nice -n 15 taskset -c 31` and `OMP/MKL/OPENBLAS/NUMEXPR/VECLIB/NUMBA/ARROW_NUM_THREADS=1`, verified at both start and end of main and worker subprocesses (`cpu_affinity == [31]`, `torch_num_threads == 1`, `torch_num_interop_threads == 1`, `numba_num_threads == 1`, `pyarrow_cpu_count == 1`, `pyarrow_io_thread_count == 1`, `os_process_threads == 2..4`, actual total wall time `279.07s` / ~4.7 min across all steps including both isolated cold subprocesses, vs the ~3 min initial target).
- **Bounded Enveda timing slice:** To keep strictly single-core runtime bounded (actual `279.07s` / ~4.7 min total), timing and parity evaluations use all **17** TIMS Bench dev04 molecules (`44` scans, explicitly labeled as a **conditional-adduct parity view** against `dev04_cube`) plus the deterministic first **25** Enveda dev04 molecules sorted by `molecule_id` (`63` scans, `280` tokenized rows). The full **168**-molecule / **423**-scan Enveda raw peak-length distribution is also reported below.

---

## 1. Valid-Peak Length Distributions

| Dataset / View | Mols | Scans / Rows | Min | p10 | Median | p75 | p90 | Max | `<=16` | `<=32` | `==64` | Projected `L^2` Frac (Exact-b64) | Projected `L^2` Frac (Bucket8) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Enveda Full (`168` mols, raw scans) | 168 | 423 | 3 | 18.0 | 68.0 | 149.5 | 292.6 | 300 | 8.98% | 21.51% | 54.37% | 0.7761 | 0.7227 |
| Enveda Slice25 (raw scans) | 25 | 63 | 8 | 34.2 | 99.0 | 221.0 | 295.6 | 300 | 3.17% | 9.52% | 66.67% | 1.0000 | 0.8452 |
| Enveda Slice25 (tokenized rows) | 25 | 280 | 8 | 8.0 | 64.0 | 64.0 | 64.0 | 64 | 11.43% | 17.86% | 74.29% | 0.9723 | 0.8170 |
| TIMS Bench (raw scans, cond-adduct parity) | 17 | 44 | 2 | 5.6 | 24.0 | 56.0 | 88.7 | 176 | 38.64% | 63.64% | 25.00% | 1.0000 | 0.3679 |
| TIMS Bench (tokenized rows) | 17 | 94 | 2 | 3.3 | 23.5 | 32.75 | 64.0 | 64 | 35.11% | 74.47% | 18.09% | 0.4589 | 0.3088 |
| Combined Bounded (`42` mols, tokenized rows) | 42 | 374 | 2 | 8.0 | 64.0 | 64.0 | 64.0 | 64 | 17.38% | 32.09% | 60.16% | 0.7263 | 0.6893 |

---

## 2. Step 1 — 4-Stage Unmodified Baseline Profile (1 Pinned Core, `batch_size=64`)

| Dataset | Stage (a) Tokenize | Stage (b) Graph + FP5286 | Stage (c) Spectrum Tower | Stage (d) H1 + H2 Score | Total E2E |
|---|---:|---:|---:|---:|---:|
| Enveda Slice25 (`25` mols, `280` rows) | 18.706s (44.34%)* | 18.600s (44.09%) | 4.766s (11.30%) | 0.116s (0.27%) | 42.188s |
| TIMS Bench (`17` mols, `94` rows) | 0.084s (1.04%) | 6.426s (79.78%) | 1.494s (18.54%) | 0.051s (0.64%) | 8.055s |
| Combined Bounded (`42` mols, `374` rows) | 18.790s (37.40%) | 25.026s (49.81%) | 6.260s (12.46%) | 0.167s (0.33%) | 50.243s |

*\*Includes one-time cold Numba JIT compilation in Stage (a) on the first dataset (`enveda_natural_products`). Once warm, Enveda25 `tok + spec + h1h2` combined is `5.321s`.*

- **Astra early-stop gate (`< 2.0%` projected E2E speedup):** NOT triggered on theoretical `L^2` projection (`3.41%` projected combined E2E savings from `12.46%` spec share × `27.37%` op reduction).

---

## 3. Step 2 — Controlled 1-Core A/B Throughput & Isolated Peak RAM

### Warm Alternating `ABABAB` — Spectrum Tower Only (includes sort/slice/restore/repad overhead)

| Dataset | Baseline Mean (3x) | `trimmed_exact` Mean (3x) | Exact Speedup | `trimmed_bucket8` (1-pass) | Bucket8 Speedup |
|---|---:|---:|---:|---:|---:|
| Enveda Slice25 (`280` rows) | 4.803s | 4.767s | 1.0075x (+0.75%) | 4.146s | **1.1584x (+13.67%)** |
| TIMS Bench (`94` rows) | 1.575s | 0.886s | **1.7779x (+43.75%)** | 0.671s | **2.3490x (+57.43%)** |
| Combined (`374` rows) | 6.378s | 5.653s | **1.1283x (+11.37%)** | 4.817s* | **1.3242x (+24.48%)*** |

*\*Derived from the sum of the two 1-pass `trimmed_bucket8` times (`4.1462s + 0.6706s = 4.8168s`) vs the 3-pass baseline mean sum (`6.3783s`); not a separate JSON field.*

### Warm Alternating `ABAB` — End-to-End `score_shortlist`

- **TIMS Bench full 4-stage uncached (2x `ABAB`):** `7.931s -> 7.341s` (**`1.0804x`**, **`+7.44%`** wall saved).
- **Enveda Slice25 warm SMILES-cache `tok + spec + H1/H2` (2x `ABAB`):** `5.321s -> 5.002s` (**`1.0638x`**, **`+6.00%`** wall saved).

### Cold Isolated Fresh Subprocesses (`taskset -c 31`, full 4-stage E2E + Peak RAM)

| Subprocess (`affinity=[31]`) | Enveda25 Spec | TIMS Spec | Combined Spec | Enveda25 E2E | TIMS E2E | Combined E2E | `VmHWM` | `ru_maxrss` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` (`max_peaks=64`) | 4.747s | 1.509s | 6.256s | 41.402s | 8.114s | 49.517s | 2168.59 MiB | 2185.59 MiB |
| `trimmed_exact` | 4.625s | 0.878s | 5.502s | 40.826s | 7.425s | 48.251s | 2153.38 MiB | 2185.59 MiB |
| Delta (`trimmed_exact` vs `baseline`) | +2.57% | **+41.85%** | **+12.05%** | +1.39% | **+8.50%** | **+2.56%** | **-15.21 MiB** | 0.00 MiB |

---

## 4. Step 3 — FP32 Parity, Final Per-Molecule Ranks, & Mandatory Edge-Case Suite

### Replay Parity (`Enveda25` + `TIMS Bench`, `42` molecules, `4,169` shortlisted candidates)

| Mode | Dataset | `max|d mean_fp_logits|` | `max|d peak_tokens (valid / masked)|` | `max|d h1_bce|` | `max|d h2|` | H12 Flips (Ans / Full) | T33 `noref` Flips | T33 `twins` Flips |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `trimmed_exact` | Enveda25 | `0.00e+00` | `0.00e+00 / 0.00e+00` | `0.00e+00` | `0.00e+00` | `0 / 0` | `0 / 0` | `0 / 0` |
| `trimmed_exact` | TIMS Bench | `0.00e+00` | `0.00e+00 / 0.00e+00` | `0.00e+00` | `0.00e+00` | `0 / 0` | `0 / 0` | `0 / 0` |
| `trimmed_bucket8` | Enveda25 | `4.77e-06` | `1.34e-07 / 0.00e+00` | `4.12e-05` | `1.19e-07` | `0 / 0` | `0 / 0` | `0 / 0` |
| `trimmed_bucket8` | TIMS Bench | `2.86e-06` | `8.94e-08 / 0.00e+00` | `2.43e-05` | `2.38e-07` | `0 / 0` | `0 / 0` | `0 / 0` |

- T33 variance lock verified: `max_abs_std_ratio_err == 0.0` across all runs (`stdR == 1.0`, `0%` prior shrinkage).

### Mandatory 10-Case Edge-Case Mask Suite

- Tested `empty_0`, `singleton_1`, `short_2`, `short_7`, `short_8`, `short_9`, `short_15`, `short_32`, `full_64`, and `mixed_scrambled_0_1_7_8_9_32_64` (`[64, 0, 9, 1, 32, 7, 8]`) for both `trimmed_exact` and `trimmed_bucket8`.
- **Result:** `all_passed: true` (`10/10` cases): safe `L_max=1` handling on `empty_0` (`0` NaNs), exact `(B, 64, ...)` shapes, exact `peak_mask`, masked slots exact `0.0`, and `max_abs_diff <= 4.77e-06` vs `max_peaks=64` baseline (`<= 3.34e-06` for `trimmed_exact` on `short_2`, and `<= 4.77e-06` for `trimmed_bucket8` on `mixed_scrambled`; `trimmed_exact` is bit-exact `0.00e+00` on all real replay batches).

---

## Reproducibility

```bash
nice -n 15 taskset -c 31 env \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  NUMBA_NUM_THREADS=1 ARROW_NUM_THREADS=1 \
  .venv/bin/python -I pipeline/results/diag_w13c1_peak_trim/run_w13c1_peak_trim_pilot.py
```

- Script: [run_w13c1_peak_trim_pilot.py](run_w13c1_peak_trim_pilot.py)
- Full JSON report: [w13c1_peak_trim_report.json](w13c1_peak_trim_report.json)
- Checkpoint: `build/w13c1_subformula_v2/w13c1_subformula_v2_last.pt` (`sha256: 9d0b18393e0f6fa45d2a8eddbb741f425ef9024607c2df2e3d1550601d4ad3dc`)
