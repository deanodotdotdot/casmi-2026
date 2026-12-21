# W16 Stage B: `W1-A v2` Accelerated Multi-Verifier Search + Full `0.494` 4-Verifier Rerank

**Status (`INFRA`, not `KEEP`):** Both Stage B Colab L4 runs — **Width #1 (`w950r`: `250/350/350`, `rounds=2`)** and **Width #2 (`w1400r1`: `400/1000`, `64` parents, `rounds=1`)** — finished scoring all `144/144` queries with **`0` integrity violations**, **`0/20` blind search rescues**, and all Colab VMs stopped cleanly (`Active assignments: 0`). However, both [`status_w950r.json`](status_w950r.json) and [`status_w1400r1.json`](status_w1400r1.json) record **`complete: false` and `parity_failed: true`** because their CUDA FP16 parity slices exceeded the declared `1e-4` CPU FP32 tolerances on `ens4` and summed 5,286-bit `w13c1_h1_bce` (details below). Because those parity gates failed and head-to-head numbers are offline conditional ceilings rather than proven live board gains, this record is classified as **`INFRA`** (not `KEEP`). Pre-GPU audit passed Round 13 (`VERDICT: PASS`, `0/0/0` findings at `784ff319`).

## Head-to-Head Summary: `W1-A v1` vs `w950r R0-1` vs `w950r R0-2` vs `w1400r1`

- **Artifacts:**
  - Width #1 (`w950r`): [`analysis_w950r.json`](analysis_w950r.json), [`status_w950r.json`](status_w950r.json) (`complete=false, parity_failed=true`), [`h2h_merge204060_w950r.json`](h2h_merge204060_w950r.json) (`6.70 CU` ledger delta, `2,435 s` resumed for 45 new queries + full Phase 2).
  - Width #2 (`w1400r1`): [`analysis_w1400r1.json`](analysis_w1400r1.json), [`status_w1400r1.json`](status_w1400r1.json) (`complete=false, parity_failed=true`), [`h2h_merge204060_w1400r1.json`](h2h_merge204060_w1400r1.json) (`8.01 CU` spent + `0.23 CU` 503 retry, `7,019 s` unresumed full 144 queries, peak RSS `7,162 MB`, `181,484 / 182,892` = `99.23%` `F7-AnaCross` covered).

### 1. Novel-Only Pool Performance (`124` Real + `20` Blind, `score_0494` unless noted)

| Run & Slice | Mean cands/q | `all_124` `Hit@1` | `Hit@5` | `Hit@25` | `Hit@100` | `Hit@all` | Paired vs `v1` | `all_124` MRR | `enveda_24` `Hit@1`/`@25`/`@all` | `enveda_24` MRR | Blind Search Rescues |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `W1-A v1` (`R0-1`) | — | — | — | 26 | — | 34 | baseline (R1) | 0.0810 | — / 4 / 5 | 0.0929 | 0/20 |
| `W1-A v1` (`R0-2`) | — | — | — | 22 | — | 39 | baseline (R2) | 0.0759 | — / 5 / 6 | 0.0891 | 0/20 |
| **`w950r R0-1` (`score_0494`)** | **535.0** | **9** | 17 | **28** | **34** | 41 | `+7/-0` vs v1 R1 (`25` search rescues) | **0.1092** | 1 / 5 / 7 | 0.0853 | **0/20** (`p=0.016209`) |
| **`w950r R0-1` (`guide_score`)** | **535.0** | **9** | 16 | **31** | — | 41 | `+7/-0` vs v1 R1 (`25` search rescues) | 0.1027 | **3 / 6 / 7** | **0.1430** | **0/20** (`p=0.016209`) |
| **`w1400r1` (`score_0494`, `rounds=1`)** | 1,269.3 | 8 | **18** | 26 | 33 | 42 | **`+8/-0`** vs v1 R1 (`[+2.4%,+11.4%]`) | **0.1062** | 1 / 4 / 7 | 0.0823 | **0/20** (`p=0.013485`) |
| `w950r R0-2` (`score_0494`, `rounds=2`) | 885.0 | 7 | 14 | 22 | 31 | **43** | **`+4/-0`** vs v1 R2 (`[+0.7%,+7.1%]`, `27` search rescues) | 0.0825 | 1 / 4 / 7 | 0.0599 | **0/20** (`p=0.011199`) |

### 2. Policy-Matched `merge204060` Head-to-Head vs Real Class-3B Known-DB Shortlists (`0.0 CU`)

Evaluated in [`h2h_merge204060_w950r.json`](h2h_merge204060_w950r.json) and [`h2h_merge204060_w1400r1.json`](h2h_merge204060_w1400r1.json) using exact 4-way tautomer-safe `T < 0.72` Class-3B exclusion on real `dev_0_4` known-DB shortlists with all `9,884/9,884` GNPS known-DB `GLACIER v2` rows overridden to policy-matched `merge204060` (zero `35 eV` fallback).

> [!IMPORTANT]
> The `24% × MRR` and `11.6% × MRR` columns below are **conditional gross-recovery ceilings**, **not** unconditional board-gain forecasts: they assume perfect placement on the novel slice and zero harm to existing known-DB answers. Real net board gain must further discount for realistic C3Placer placement and any false-positive displacement of known-DB answers.

| Pool & Scorer | `all_124` Truth `#1` / `<=3` / `<=25` | `all_124` Comb. MRR | `enveda_24` Truth `#1` / `<=3` / `<=25` | `enveda_24` Comb. MRR | Blind-20 FP (`#1` / `<=3`) | Conditional Gross Ceiling (`24%` novel) | Probe-3 Calibrated Gross Ceiling (`11.6%` Class 3B) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`w950r R0-1` (`score_0492`)** | **6 / 11 / 26** | **0.0818** | 1 / 2 / **6** | 0.0830 | **1/20 (5.0%)** / 1/20 (5.0%) | `0.0196` (Env `0.0199`) | `0.0095` (Env `0.0096`) |
| **`w950r R0-1` (`glacier_h2`)** | **8 / 12 / 30** | **0.0970** | **3 / 3 / 6** | **0.1410** | **0/20 (0.0%)** / 4/20 (20.0%) | `0.0233` (Env `0.0339`) | `0.0113` (Env `0.0164`) |
| **`w1400r1` (`score_0492`)** | **6 / 13 / 25** | **0.0830** | 1 / **3** / 5 | **0.0835** | **1/20 (5.0%)** / 1/20 (5.0%) | `0.0199` (Env `0.0200`) | `0.0096` (Env `0.0097`) |
| **`w1400r1` (`glacier_h2`)** | **8 / 13 / 25** | **0.0949** | 1 / **3** / 5 | 0.0959 | **0/20 (0.0%)** / 4/20 (20.0%) | `0.0228` (Env `0.0230`) | `0.0110` (Env `0.0111`) |
| `w950r R0-2` (`score_0492`) | 5 / 8 / 20 | 0.0634 | 1 / 1 / 4 | 0.0607 | 1/20 (5.0%) / 1/20 (5.0%) | `0.0152` (Env `0.0146`) | `0.0074` (Env `0.0070`) |
| `w950r R0-2` (`glacier_h2`) | 6 / 11 / 25 | 0.0793 | 2 / 3 / 6 | 0.1066 | 1/20 (5.0%) / 5/20 (25.0%) | `0.0190` (Env `0.0256`) | `0.0092` (Env `0.0124`) |

- **Scope of offline ceilings:** Only the reproducible arithmetic conditional gross-recovery products (`11.6% × MRR` at Probe-3 Class 3B share and `24% × MRR` upper-bound share) are reported here. True net board gain after realistic C3Placer placement and any false-positive displacement of existing known-DB answers is **unmeasured in this offline study** and is not estimated here.

### Key Conclusions & True Unresumed Runtime Projections (`2× T4`, 400 Molecules)
1. **Stopping at Round 1 (`rounds=1`) dominates Round 2** across both widths: avoiding Round-2 tight-isomer decoys lifts `score_0494` novel MRR from `0.0825` (`R0-2`) to **`0.1092`** (`w950r R0-1`) / **`0.1062`** (`w1400r1`) and raises Probe-3-calibrated `11.6%` gross ceilings from `0.0074` (`R0-2`) to `0.0095`–`0.0164` (`R0-1`) at `0%–5%` blind Top-1 FP rate.
2. **True unresumed `2× T4` runtime projections (400 molecules, scaling factor `0.8×` vs L4):**
   - `w950r R0-1` (`r0=250, r1=350, parents=32`, mean `535` rows/q): **`103.1 min`** for **search alone** (before Phase-2 reranking), using true unresumed per-query timings.
   - `w950r R0-2` (`250/350/350`, mean `885` rows/q): **`217.6 min`** for full unresumed **search + Phase-2 reranking** (note: `status_w950r.json`'s `88.3 min` field divided resumed 45-query session wall time by all 144 queries and omitted the 99 resumed queries' search time).
   - `w1400r1` (`rounds=1`, `400/1000`, `64` parents, mean `1,269` rows/q): **`258.2 min`** unresumed **search + Phase-2 reranking**.
   - Between the two widths, `w950r R0-1` (`535` rows/q) is the better speed/quality operating point, though further speedup (e.g., native C++ `fast_chem` on Kaggle) is needed for comfortable `2× T4` headroom.

### Exact CUDA FP16 Parity Slice Diagnostics (`200` Enveda Rows — Why `complete=false, parity_failed=true`)
Both `status_w950r.json` and `status_w1400r1.json` failed their fail-closed parity gates (`complete=false`, `parity_failed=true`):
- **Passed gates:** `FLARE v2` (`w950r: 0.00048`, `w1400r1: 0.00050`, tol `2e-3`), `FLARE v1` (`w950r: 0.00041`, `w1400r1: 0.00041`, tol `2e-3`), and `W13-C1 h2` (`w950r: 0.00024`, `w1400r1: 0.00034`, tol `1e-3`).
- **Failed gates (CUDA FP16 AMP vs CPU FP32 tolerances):**
  - `ens4` (4 checkpoints, CUDA FP16 `Tier1FastScorer` vs FP32 `CON.Ranker`): `w950r` `median_abs_diff = 0.00040–0.00052`, `max_abs_diff = 0.00178–0.00301`; `w1400r1` `max_abs_diff = 0.00354` (all 4 exceeded `1e-4` tol).
  - `W13-C1 h1_bce` (5,286-bit BCE sum on `[-300, 0]` scale): `w950r` `median_abs_diff = 0.03088`, `max_abs_diff = 0.79364` (Pearson `r = 0.9999948` vs CPU FP32 reference); `w1400r1` `max_abs_diff = 0.44808` (both exceeded `1e-4` tol).
- These differences are explained by CUDA FP16 AMP rounding (on CPU, 2-query parity smoke is `<= 3.4e-5` and native vs `PreCudaSpawnPool` parity is `0.0`), but because the declared parity gates were not satisfied, this record remains `INFRA` until CUDA FP16 parity tolerances/reference paths are explicitly reconciled.

## Pre-GPU Verification Results (`0.0 CU`)
1. **10-Query CPU Tier-1 Speedup vs `W1-A v1`** ([`cpu_speedup_bench.json`](cpu_speedup_bench.json)): `8.51×` mutation speedup, `2.34×` scoring speedup, `2.45×` total CPU Tier-1 speedup, `0` violations / `2,000` checked.
2. **2-Query CPU Parity Smoke** ([`cpu_smoke_v2.json`](cpu_smoke_v2.json)): native C++ vs `PreCudaSpawnPool` (`MASS_SPEC_DISABLE_FAST_CHEM=1 --processes 4`) `max_abs_diff = 0.0` across all 14 channels and 90 rows.
3. **144-Query GPU Pack & Dry-Run** ([`colab_dryrun_v2.json`](colab_dryrun_v2.json)): `contains_answers: false`, `0` 4-way `T < 0.72` `F7-AnaCross` leaks.
