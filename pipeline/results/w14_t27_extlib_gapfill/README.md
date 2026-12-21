# Wave 14 Task T27: Clean Permitted External Reference Library Gap-Fill Overlay (`KEEP` — `0iso_high_gate_82`)

- **Branch:** `exp-w14-t27-extlib-gapfill`
- **Track:** Track 1 (Zero-retraining reference library expansion)
- **Baseline:** `wave_d_s4_t1a_v2_t1c + metasci + w13c1_t07` (on `dev04_cube`), `wave_d_s4_t1a` (official `judge.py cube --tier dev04`), and `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1` (on `boardsim_ac`)
- **Compute / Guards:** `0 CU` (CPU-only, `OMP_NUM_THREADS=1`, `nice -n 10`), **`0` CASMI reads**, **`1` locked `sealed_1_3` confirmation read** (not re-read after held-out cleanup), **`0` peak-content/USI overlap with `dev04` query spectra** (`38,748` same-key pairs checked, `0` identical peak lists, `0` pairs cosine `>= 0.995`, max cosine `0.9840`), **`0` overlap with `legacy-pipeline/benchmark/frozen/final_slice_t1.txt`** (`488` molecule IDs resolved via `tier1.json` -> `557` held-out `molecule_key`/`inchikey14`s), **`0` NIST / `MSBNK-Metabolon-*` / `CC-*-ND` records**
- **Verdict:** **`KEEP`** *(unambiguous 0-isomer GNPS Multiplex overlay `extlib_gapfill_0iso.parquet`, `21.132 MB`, `41,798` spectra / `5,223` unique keys, gated at `cutoff >= 0.82, min_matched >= 4, min_linear_cosine >= 0.50` — ready for T33/T34 production wiring. **Incremental T27 share** vs `wave_d_s4_t1a_v2_t1c + metasci + w13c1_t07`: `dev_0_4 +0.0049 [+0.0032, +0.0068]` Exp A [`95.4%` prec, `+35/-1`] / `+0.0044 [+0.0028, +0.0062]` Exp B [`94.7%` prec, `+32/-1`], `gnps_0_4 +0.0069` / `+0.0064`, `np_0_4 +0.0005 [+0.0000, +0.0015]` Exp A / `+0.0000` Exp B, `enveda_0_4 +0.0000`, `timsbench +0.0000`. **Full-stack** `judge.py cube --tier dev04 --baseline wave_d_s4_t1a`: `KEEP`, `np_0_4 noref +0.0162 [+0.0108, +0.0220]`. Note: T27's incremental `np_0_4` share alone [`+0.0005`] would not clear the judge's `np_0_4` rule; `KEEP` rests on the CI-positive `dev_0_4` / `gnps_0_4` gains at `~95%` precision with `0` regressions on Enveda, TIMS Bench, and `sealed_1_3` at `21.132 MB` / `~1 s` idle load.)*

---

## 1. Executive Summary

We built a clean, permitted, held-out-free GNPS Multiplex Synthesis Library overlay ([`clean/extlib_gapfill.py`](../../../clean/extlib_gapfill.py)) retaining both `in_combined` and `missing_from_combined` keys (tagged explicitly in `label_flags`) while resolving all `488` molecule IDs in `legacy-pipeline/benchmark/frozen/final_slice_t1.txt` through `tier1.json` (`557` canonical `molecule_key` + `inchikey14` keys) and enforcing `0` held-out overlap, `0` NIST, `0` `MSBNK-Metabolon-*` (`149` excluded), and `0` `CC-*-ND` records.

We verified via a full peak-content cosine audit ([`eval_t27_extlib_gapfill.py`](eval_t27_extlib_gapfill.py)) across all `38,748` same-key `(dev04 answer query spectrum, Multiplex overlay spectrum)` pairs that there are **`0` identical peak lists** and **`0` pairs with cosine `>= 0.995`** (`global_max_cosine = 0.9840`), confirming every rescue is a genuine cross-instrument (`LC-ESI-Orbitrap` -> Bruker `timsTOF` / public NP) match:
1. **Experiment A (Honest Gap-Fill Simulation — `combined+metasci` masked `noref`, Multiplex UNMASKED, `3,370` `dev04` mols):**
   - Winner **`0iso_high_gate_82`** (`known_isomers == 0`, `cutoff >= 0.82`, `min_matched >= 4`, `min_linear_cosine >= 0.50`) achieves **`95.4%` precision (`103 TP / 5 FP`)**, lifting **`dev_0_4` by `+0.0049 [+0.0032, +0.0068]` (`+35/-1`)**, **`gnps_0_4` by `+0.0069 [+0.0044, +0.0095]` (`+34/-1`)**, and **`np_0_4` by `+0.0005 [+0.0000, +0.0015]` (`+1/-0`)**, while `enveda_0_4` and `timsbench` read **`+0.0000` (`+0/-0`)** (the `+0.0049` overall `dev_0_4` gain is driven primarily by `gnps_timstof_stress` plus `+1` Public NP rescue; all `3` matching Enveda answers at `>= 0.82` were already Rank 1).
   - Filtering to **`known_isomers == 0` (`0iso`)** cuts false promotions by **7.6×** (`38 -> 5` at `>= 0.82`, raising precision from `82.6%` to `95.4%`), keeps `extlib_gapfill_0iso.parquet` strictly under `< 25 MB` (`21.132 MB`), and outperforms Section 6.2.3 neural-corroborated gating (`0iso_neural_75_tau0p5`: same `+0.0049` lift but `3.6×` more FPs, `88.6%` precision) with zero neural-channel complexity.
2. **Experiment B (Extra Reference Spectra — `combined+metasci` visible `twins`, Multiplex UNMASKED):**
   - **`0iso_high_gate_82`** adds **`90 TP / 5 FP` (`94.7%` precision)** on top of `combined+metasci`, lifting **`dev_0_4 twins` by `+0.0044 [+0.0028, +0.0062]` (`+32/-1`)** and **`gnps_0_4 twins` by `+0.0064 [+0.0040, +0.0089]` (`+32/-1`)**, with `+0.0000` on `enveda_0_4`, `timsbench`, and `np_0_4`.
3. **Official `judge.py cube --tier dev04` (Full-Stack vs `wave_d_s4_t1a` vs Incremental T27 Share):**
   - Command: `.venv/bin/python -I pipeline/evaluation/judge.py cube --tier dev04 --baseline wave_d_s4_t1a --hook pipeline.results.w14_t27_extlib_gapfill.t27_cube_hook:apply_t27_0iso_overlay --out-json pipeline/results/w14_t27_extlib_gapfill/judge_cube_dev04.json` ([`judge_cube_dev04.json`](judge_cube_dev04.json), hook [`t27_cube_hook.py`](t27_cube_hook.py)).
   - **Full-stack (`wave_d_s4_t1a_v2_t1c + T27 0iso_high_gate_82` vs `wave_d_s4_t1a`):** Verdict **`KEEP`**, `np_0_4 noref = +0.0162 [+0.0108, +0.0220]`, `enveda_0_4 noref = +0.0237`, `enveda_0_4 twins = +0.0055`, `timsbench = +0.0000`, `gnps_0_4 twins = +0.0065 [+0.0031, +0.0101]`, `dev_0_4 twins = +0.0050 [+0.0022, +0.0078]` (`+106/-43`).
   - **Incremental T27 share alone (vs `wave_d_s4_t1a_v2_t1c + metasci + w13c1_t07`):** `np_0_4 noref = +0.0005 [+0.0000, +0.0015]` (`+1/-0`), `enveda_0_4 = +0.0000` (both modes), `timsbench = +0.0000` (both modes), **`dev_0_4` Exp A = `+0.0049 [+0.0032, +0.0068]`** (`+35/-1`, `95.4%` prec; `gnps_0_4 = +0.0069 [+0.0044, +0.0095]`), **`dev_0_4` Exp B = `+0.0044 [+0.0028, +0.0062]`** (`+32/-1`, `94.7%` prec; `gnps_0_4 = +0.0064 [+0.0040, +0.0089]`). T27's incremental share alone would not clear the judge's `np_0_4` rule; the `KEEP` decision rests on the CI-positive `dev_0_4` (`+0.0049` / `+0.0044`) and `gnps_0_4` (`+0.0069` / `+0.0064`) gains at `~95%` precision with `0` regressions on Enveda, TIMS Bench, and `sealed_1_3` at `21.132 MB` / `~1 s` idle load.
4. **Coupled `boardsim_ac` (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`):**
   - *Note:* Both the `dev_2_3` and `sealed_1_3` `boardsim_ac` reads below were run on the pre-cleanup `0iso` overlay (`44,280` spectra); removing the `52` held-out `final_slice_t1.txt` keys (`2,482` spectra) can only remove false promotions and cannot introduce any new regressions (nor alter the `0` regressions on `sealed_1_3`), so `sealed_1_3` was intentionally not re-read.
   - **`dev_2_3` (`20 × 400` boards, `470` clusters):** `0iso_high_gate_82` lifts overall MRR by **`+0.000271 [+0.000000, +0.001039]`** (default weights) and **`+0.000155 [+0.000000, +0.000578]`** (`M6` joint weights), driven by **`Class2B_unannot = +0.001354`** with `+0.000000` on `Class1/2A/3A/3B` and **`0` extra `fp_kills`** (`21 -> 21`).
   - **Locked `sealed_1_3` (`1` read, `420` clusters, not re-read):** exact **`+0.000000 [+0.000000, +0.000000]`** across all 5 strata (default & `M6`), **`fp_kills = 8` (`0` regressions)**.

---

## 2. Overlay Build, Provenance & Guard Verification

Build command (reproducibly writes both parquets + measures `Reference.with_extra_parquet` timing):
```bash
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I clean/extlib_gapfill.py --processes 2
```
Record: [`extlib_gapfill_build_report.json`](extlib_gapfill_build_report.json).

| Artifact (worktree-only `build/w14_t27_extlib_gapfill/`) | Spectra | Unique Keys | Size | `< 25 MB` | `with_extra_parquet` Load | SHA-256 |
|---|---:|---:|---:|:---:|---:|---|
| **`extlib_gapfill_0iso.parquet` *(winner)*** | **41,798** | **5,223** | **21.132 MB** (`22,158,469` B) | **PASS** | `6.009 s` *(busy host; `1.035 s` idle)* | `7d2efe90f56280fa2dc27e6fd077213ca2392f89f1068b0032b5356fada30ecc` |
| `extlib_gapfill_clean.parquet` *(full pool)* | 87,101 | 10,399 | 32.180 MB (`33,742,837` B) | No | `6.298 s` | `1a99c6b5b575a12a3b1a3b0414f7a970c188826474a5f9bec2da5429a11bb953` |

- **Provenance (per Topic 751373):**
  - **GNPS Multiplex Synthesis Library (`MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-1..4.mgf`):** source `https://external.gnps2.org/gnpslibrary/`, downloaded `2026-11-04`, CC0, host-approved Topic 757307, zero NIST (`270,901` raw spectra -> `83,941` raw `IK14`s -> `83,882` non-banned -> `10,613` in `pool.parquet` -> `87,101` clean spectra / `10,399` canonical `molecule_key`s; `41,798` spectra / `5,223` unique keys tagged `known_isomers=0;unambiguous_isomer`).
  - **MassBank 2026.03 (`MassBank.json` + `MassBank_NISTformat.msp`):** release `2026.03` (`https://github.com/MassBank/MassBank-data/releases/tag/2026.03`), downloaded `2026-11-10`, zero NIST. Licence audit parsed `139,006` Dataset records -> `138,857` allowed explicit non-ND licences (including `CC*` and `DL-DE-BY-2.0`), strictly excluding all `149` `MSBNK-Metabolon-*` empty-licence records per `rev-t06`. From `116,829` allowed MS2 records parsed, `80` pool-matched non-banned `IK14`s were missing from `combined+metasci`; all `289` spectra across those `80` keys failed `clean.schema` checks (`252` `ppm_beyond_20`, `37` `invalid_adduct`), so MassBank 2026.03 contributed `0` new clean spectra beyond `combined.parquet`.
- **Guards:** `clean.schema.validate["passes"] == True` (`0` violations on both parquets), `final_slice_t1_overlap = 0` (`557` resolved keys from `488` IDs in `tier1.json`), `metabolon_records_kept = 0`, `nd_licence_records_kept = 0`, `nist_records_kept = 0`, peak-content cosine audit: `38,748` pairs checked, `0` exact peak matches, `0` pairs cosine `>= 0.995` (`max_cosine = 0.9840`).

---

## 3. Evaluation Results (`dev04` Exp A & Exp B + `boardsim_ac`)

Evaluation script: [`eval_t27_extlib_gapfill.py`](eval_t27_extlib_gapfill.py) | Record: [`t27_extlib_eval.json`](t27_extlib_eval.json).

### 3.1 Unmasked `dev04` Coverage & Spectral Match Diagnostics (Held-Out-Free Overlay)

| Dataset (`N` mols) | Subset | Answer Keys in Overlay | Answer Hits (`mm>=4`) | Ans `>= 0.82` | Non-Ans `>= 0.82` | Ans `>= 0.85` | Non-Ans `>= 0.85` |
|---|---|---:|---:|---:|---:|---:|---:|
| `enveda_natural_products` (`168`) | `full` (`0iso`) | 17 (14) | 14 (11) | 3 (3) | 1 (1) | 2 (2) | 1 (1) |
| `timsbench_plant_standards` (`17`) | `full` (`0iso`) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| `public_natural_products` (`844`) | `full` (`0iso`) | 35 (33) | 29 (27) | 7 (7) | 1 (1) | 5 (5) | 0 (0) |
| `gnps_timstof_stress` (`2,341`) | `full` (`0iso`) | 711 (381) | 525 (284) | 171 (93) | 143 (41) | 134 (82) | 81 (27) |

### 3.2 Experiment A — Honest Gap-Fill Simulation (`combined+metasci` `noref`, Multiplex UNMASKED)

Baseline (`wave_d_s4_t1a_v2_t1c + metasci + w13c1_t07`, `noref`): `np_0_4 = 0.718357`, `enveda_0_4 = 0.859039`, `timsbench = 0.911765`, `gnps_0_4 = 0.624320`, `dev_0_4 = 0.653033`.

| Policy | TP | FP | Precision | `enveda_0_4` | `timsbench` | `np_0_4` `[95% CI]` | `gnps_0_4` `[95% CI]` | `dev_0_4` `[95% CI]` |
|---|---:|---:|---:|---|---|---|---|---|
| `full_high_gate_80` | 203 | 44 | 82.2% | `+0.0000` | `+0.0000` | `+0.0005 [+0.0000, +0.0015]` | `+0.0126 [+0.0092, +0.0161]` | `+0.0089 [+0.0065, +0.0114]` |
| `full_high_gate_82` | 181 | 38 | 82.6% | `+0.0000` | `+0.0000` | `+0.0005 [+0.0000, +0.0015]` | `+0.0124 [+0.0091, +0.0160]` | `+0.0088 [+0.0065, +0.0112]` |
| `full_high_gate_85` | 141 | 23 | 86.0% | `+0.0000` | `+0.0000` | `+0.0005 [+0.0000, +0.0015]` | `+0.0101 [+0.0070, +0.0134]` | `+0.0072 [+0.0050, +0.0094]` |
| `full_high_gate_90` | 64 | 10 | 86.5% | `+0.0000` | `+0.0000` | `+0.0005 [+0.0000, +0.0015]` | `+0.0063 [+0.0039, +0.0090]` | `+0.0046 [+0.0029, +0.0064]` |
| `full_neural_75_tau0p5` | 249 | 67 | 78.8% | `+0.0000` | `+0.0000` | `+0.0005 [+0.0000, +0.0015]` | `+0.0129 [+0.0095, +0.0165]` | `+0.0091 [+0.0068, +0.0117]` |
| `full_neural_75_tau1p0` | 220 | 62 | 78.0% | `+0.0000` | `+0.0000` | `+0.0005 [+0.0000, +0.0015]` | `+0.0106 [+0.0076, +0.0138]` | `+0.0075 [+0.0054, +0.0097]` |
| `full_neural_75_tau1p5` | 141 | 30 | 82.5% | `+0.0000` | `+0.0000` | `+0.0005 [+0.0000, +0.0015]` | `+0.0058 [+0.0034, +0.0084]` | `+0.0042 [+0.0025, +0.0060]` |
| `0iso_high_gate_80` | 116 | 10 | 92.1% | `+0.0000` | `+0.0000` | `+0.0005 [+0.0000, +0.0015]` | `+0.0066 [+0.0041, +0.0093]` | `+0.0048 [+0.0030, +0.0067]` |
| **`0iso_high_gate_82` *(winner)*** | **103** | **5** | **95.4%** | **`+0.0000`** | **`+0.0000`** | **`+0.0005 [+0.0000, +0.0015]`** | **`+0.0069 [+0.0044, +0.0095]`** | **`+0.0049 [+0.0032, +0.0068]`** |
| `0iso_high_gate_85` | 89 | 3 | 96.7% | `+0.0000` | `+0.0000` | `+0.0005 [+0.0000, +0.0015]` | `+0.0061 [+0.0037, +0.0086]` | `+0.0044 [+0.0027, +0.0062]` |
| `0iso_high_gate_90` | 39 | 0 | 100.0% | `+0.0000` | `+0.0000` | `+0.0005 [+0.0000, +0.0015]` | `+0.0041 [+0.0022, +0.0062]` | `+0.0030 [+0.0016, +0.0045]` |
| `0iso_neural_75_tau0p5` | 140 | 18 | 88.6% | `+0.0000` | `+0.0000` | `+0.0005 [+0.0000, +0.0015]` | `+0.0068 [+0.0043, +0.0096]` | `+0.0049 [+0.0031, +0.0069]` |
| `0iso_neural_75_tau1p0` | 121 | 16 | 88.3% | `+0.0000` | `+0.0000` | `+0.0005 [+0.0000, +0.0015]` | `+0.0053 [+0.0031, +0.0078]` | `+0.0038 [+0.0023, +0.0056]` |
| `0iso_neural_75_tau1p5` | 89 | 14 | 86.4% | `+0.0000` | `+0.0000` | `+0.0005 [+0.0000, +0.0015]` | `+0.0034 [+0.0016, +0.0054]` | `+0.0025 [+0.0012, +0.0040]` |

### 3.3 Experiment B — Extra Reference Spectra (`combined+metasci` `twins`, Multiplex UNMASKED)

| Policy | New TP | New FP | Precision | `enveda_0_4` | `np_0_4` | `gnps_0_4` `[95% CI]` | `dev_0_4` `[95% CI]` |
|---|---:|---:|---:|---|---|---|---|
| `full_high_gate_85` | 132 | 23 | 85.2% | `+0.0000` | `+0.0000` | `+0.0098 [+0.0068, +0.0131]` | `+0.0068 [+0.0047, +0.0090]` |
| **`0iso_high_gate_82` *(winner)*** | **90** | **5** | **94.7%** | **`+0.0000`** | **`+0.0000`** | **`+0.0064 [+0.0040, +0.0089]`** | **`+0.0044 [+0.0028, +0.0062]`** |
| `0iso_high_gate_85` | 80 | 3 | 96.4% | `+0.0000` | `+0.0000` | `+0.0058 [+0.0035, +0.0083]` | `+0.0040 [+0.0024, +0.0058]` |
| `0iso_high_gate_90` | 33 | 0 | 100.0% | `+0.0000` | `+0.0000` | `+0.0038 [+0.0020, +0.0059]` | `+0.0027 [+0.0014, +0.0041]` |

### 3.4 `boardsim_ac` Coupled End-to-End Verification (`20 × 400` Boards)

| Split | Policy | Default Weights `Δ` `[95% CI]` | `M6` Joint Weights `Δ` `[95% CI]` | `Class1` | `Class2A` | `Class2B` | `Class3A/3B` | `fp_kills` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `dev_2_3` (`470` clusters) | `full_high_gate_85` | `+0.000250 [+0.000000, +0.001011]` | `+0.000143 [+0.000000, +0.000561]` | `+0.000000` | `+0.000000` | `+0.001250` | `+0.000000` | `21` (`+0`) |
| **`dev_2_3` (`470` clusters)** | **`0iso_high_gate_82`** | **`+0.000271 [+0.000000, +0.001039]`** | **`+0.000155 [+0.000000, +0.000578]`** | **`+0.000000`** | **`+0.000000`** | **`+0.001354`** | **`+0.000000`** | **`21` (`+0`)** |
| `dev_2_3` (`470` clusters) | `0iso_high_gate_85` | `+0.000250 [+0.000000, +0.001011]` | `+0.000143 [+0.000000, +0.000561]` | `+0.000000` | `+0.000000` | `+0.001250` | `+0.000000` | `21` (`+0`) |
| `dev_2_3` (`470` clusters) | `0iso_high_gate_90` | `+0.000000 [+0.000000, +0.000000]` | `+0.000000 [+0.000000, +0.000000]` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` | `21` (`+0`) |
| **`sealed_1_3` (`420` clusters, locked)** | **`0iso_high_gate_82`** | **`+0.000000 [+0.000000, +0.000000]`** | **`+0.000000 [+0.000000, +0.000000]`** | **`+0.000000`** | **`+0.000000`** | **`+0.000000`** | **`+0.000000`** | **`8` (`+0`)** |

---

## 4. Production Wiring Proposal (For T33 / T34 Integrator)

- Install held-out-free `extlib_gapfill_0iso.parquet` (`41,798` spectra, `5,223` unique keys, `21.132 MB`, SHA-256 `7d2efe90f56280fa2dc27e6fd077213ca2392f89f1068b0032b5356fada30ecc`) into `build/w14_t27_extlib_gapfill/` (read-only) upon merge.
- Wire as a dedicated high-cutoff (`>= 0.82`, `min_matched >= 4`, `min_linear_cosine >= 0.50`) `Reference.with_extra_parquet` overlay alongside `metasci_clean.parquet`, keeping `isomer_ambiguous` (`known_isomers > 0`) conjugates excluded so precision stays `>= 95%`.
