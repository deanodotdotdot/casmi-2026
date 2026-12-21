# Wave 20B (`w20b-keep1-rrf-massprior`): 0-CU Audit of `KEEP1` Multi-Scorer `z-score + RRF`, Calibrated `timsTOF` Precursor `ppm` Prior, and Same-Formula Same-Tier Unanimous Swap

- **Branch:** `w20b-keep1-rrf-massprior` (base `main` @ `94e67b26`)
- **Track:** Track 2 / zero-GPU post-BDN inference reranking
- **Baselines (incremental & stacked):** `0.501` (`w18_0500_lse_fiora_v2`) and `w18e` (`0.501 + post-BDN KEEP1 IDF w=0.35`, verified to `0.000e+00` max abs diff against [`eval_keep1_idf_oof.json`](../w18e_keep1_idf/eval_keep1_idf_oof.json) and [`eval_keep1_idf_boardsim.json`](../w18e_keep1_idf/eval_keep1_idf_boardsim.json)).
- **Compute & Guards:** `0.0 CU` (CPU-only), `0` CASMI reads, `0` `sealed_1_3` reads, `0` `final_slice_t1.txt` reads, `0` production files modified (`0` diff in `pipeline/config.py`, `pipeline/isomer_rank/stage.py`, `pipeline/isomer_rank/fusion.py`), `0%` prior shrinkage on Arm A (`stdR == 1.0`), exact `H_top1 == 0.0000` on all `KEEP1` arms.
- **Verdict:** **`DROP`** on all three arms and their combination. None clears the promotion bar (`boardsim_ac dev_2_3 m7_probes` strict 5-fold cluster-disjoint nested OOF `95% CI > 0` and `>= +0.0010` canon with `Enveda noref >= 0.0` and `TIMS Bench noref >= 0.0`).

---

## 1. Exact Baseline Parity (`0.000e+00`)

Reconstructed by [`data_loader.py`](data_loader.py), [`eval_dev04_oof_and_null.py`](eval_dev04_oof_and_null.py), and [`eval_boardsim_ac.py`](eval_boardsim_ac.py):

- **`dev04_cube` (`3,370` molecules, `max_abs_diff = 0.000e+00`):**
  - `0.501` (`noref`): `Enveda 0.85827` (`Hit@1 0.77381`, `R2..25 0.08446`), `TIMS Bench 0.91176` (`Hit@1 0.82353`, `R2..25 0.08824`), `Public NP 0.70539`, `GNPS 0.63344`, `dev_0_4 0.66407`.
  - `w18e` (`noref`): `Enveda 0.85829`, `TIMS Bench 0.91176`, `Public NP 0.70808`, `GNPS 0.63678`, `dev_0_4 0.66707`.
- **`boardsim_ac dev_2_3` (`20 × 400` virtual boards, `m7_probes`, `max_abs_diff = 0.000e+00`):**
  - `0.501`: `0.502894`; `w18e`: `0.504497` (`w18e - 0.501 = +0.00160 [+0.00040, +0.00270]`, `C2B +0.00980`, `H_top1 = 0.0000`).

---

## 2. Summary of Strict Nested 5-Fold OOF Results

### A. Coupled `boardsim_ac dev_2_3` (`m7_probes`, 20×400, Cluster-Disjoint 5-Fold Nested OOF)

| Arm (Incremental vs Base) | Consensus (`folds 0..4`) | `m7_probes` `[95% CI]` | `ci_pos` | `C1` | `C2A` | `C2B` | `C3A` | `C3B` | `H_top1 / G_top1` | Gate (`>= +0.0010`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Arm A** vs `w18e` (`KEEP1`, `lib_max<0.80`) | `S_all9_rrf05_w0.30` (`5/5`) | **`+0.00032`** `[+0.00002, +0.00085]` | `True` | `-0.0000` | `+0.0005` | `+0.0008` | `+0.0000` | `-0.0000` | `0.0000 / 0.0000` | **FAIL** (`3×` below bar) |
| **Arm A** vs `0.501` (`KEEP1`, `lib_max<0.80`) | `S_neural6_z_w0.45` (`5/5`) | `+0.00023` `[-0.00013, +0.00059]` | `False` | `+0.0001` | `+0.0002` | `+0.0008` | `+0.0000` | `+0.0002` | `0.0000 / 0.0000` | **FAIL** |
| **Arm B FULL** vs `w18e` (`ppm`, Ranks `1..25`) | `off145_c8_w0.5_FULL` (`4/5`, F4=`OFF`) | **`-0.00037`** `[-0.00072, +0.00001]` | `False` | `-0.0001` | `-0.0003` | `-0.0017` | `+0.0000` | `+0.0000` | `0.0005 / 0.0000` | **FAIL** |
| **Arm B KEEP1** vs `w18e` (`ppm`, Ranks `2..25`) | `off145_c8_w1.0_K1` (`4/5`, F4=`OFF`) | **`-0.00020`** `[-0.00052, +0.00001]` | `False` | `-0.0001` | `-0.0004` | `-0.0001` | `+0.0000` | `+0.0000` | `0.0000 / 0.0000` | **FAIL** |
| **Arm B** vs `0.501` | `cal_c8_w1.5_FULL` (`4/5`, F4=`OFF`) | **`-0.00093`** `[-0.00181, +0.00003]` | `False` | `-0.0001` | `-0.0004` | `-0.0051` | `+0.0000` | `+0.0000` | `0.0014 / 0.0000` | **FAIL** |
| **Arm C** vs `w18e` (`sameF & sameTier`) | `__OFF__` (`5/5`) | `+0.00000` `[+0.00000, +0.00000]` | `False` | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` | `0.0000 / 0.0000` | **FAIL** |
| **Combo A+B** vs `w18e` | `all9_0.30 + raw_2.0_K1` (`4/5`, F4=`OFF`) | `-0.00004` `[-0.00056, +0.00051]` | `False` | `-0.0002` | `-0.0001` | `+0.0002` | `+0.0000` | `+0.0001` | `0.0000 / 0.0000` | **FAIL** |
| **Combo A+B** vs `0.501` | `__OFF__` (`4/5`) | `-0.00065` `[-0.00124, +0.00002]` | `False` | `-0.0000` | `-0.0005` | `-0.0031` | `+0.0000` | `+0.0002` | `0.0009 / 0.0000` | **FAIL** |

### B. `dev04_cube` Strict 5-Fold Nested OOF (`TIMS Bench` 100% Zero-Shot, `noref` & `nolib`)

| Arm (Incremental vs Base) | `Enveda` (`W/L`) | `TIMS Bench` | `Public NP` | `GNPS` | `PubChem-only` | `dev_0_4 noref` `[95% CI]` | `dev_0_4 nolib` |
|---|---:|---:|---:|---:|---:|---|---:|
| **Arm A** vs `0.501` | `+0.00000` (`0/0`) | `+0.00000` | `+0.00115` | `+0.00086` | `+0.00055` | `+0.00088` `[+0.00031, +0.00148]` | `+0.00034` |
| **Arm A** vs `w18e` (`S_all9_z_w0.45`, `5/5`) | `+0.00000` (`0/0`) | `+0.00000` | `+0.00063` | `+0.00060` | `+0.00029` | `+0.00057` `[+0.00016, +0.00100]` | `+0.00024` |
| **Arm A** fixed `S_all9_rrf05_w0.30` vs `w18e` | `+0.00000` (`0/0`) | `+0.00000` | `+0.00065` | `+0.00007` | `-0.00049` | `+0.00021` (`53W/28L`) | `-0.00000` (`TIMS -0.00980`) |
| **Arm B KEEP1** vs `0.501` (`L1_raw_c8_w2.0`, `5/5`) | `+0.00000` (`0/0`) | `+0.00000` | `+0.00000` | `+0.00444` | `+0.00195` | `+0.00309` `[+0.00151, +0.00464]` | `+0.00280` |
| **Arm B FULL** vs `0.501` (`L1_off145_c8_w1.5`, `5/5`) | `+0.00000` (`0/0`) | `+0.00000` | `+0.00000` | `+0.00563` | `+0.00318` | `+0.00391` `[+0.00113, +0.00673]` | `+0.00361` |
| **Arm B KEEP1** vs `w18e` (`L1_raw_c8_w2.0`, `5/5`) | `+0.00000` (`0/0`) | `+0.00000` | `+0.00000` | `+0.00406` | `+0.00211` | `+0.00282` `[+0.00119, +0.00439]` | `+0.00280` |
| **Arm B FULL** vs `w18e` (`4/5 off145`, `1/5 raw`) | `+0.00000` (`0/0`) | `+0.00000` | `+0.00000` | `+0.00470` | `+0.00331` | `+0.00327` `[+0.00055, +0.00602]` | `+0.00327` |
| **Arm C C1 (`all !prom`)** vs `w18e` | `+0.00000` (`0/0`) | `+0.00000` | `-0.00118` | `-0.00115` | `-0.00033` | **`-0.00110`** `[-0.00213, -0.00016]` | `-0.00129` |
| **Arm C C2 (`neg/non-MH/MW>=450`)** vs `w18e` | `+0.00000` (`0/0`) | **`-0.02941`** | `+0.00000` | `-0.00043` | `+0.00000` | `-0.00045` `[-0.00119, +0.00015]` | `-0.00059` |

### C. 5-Seed Shuffled-Spectrum Null Controls (Base = `w18e`)

Every arm passes `mean_null <= +0.0002` (all turn strictly negative when candidate-to-signal correspondence is permuted within each molecule, proving `0%` prior-shrinkage or metadata leakage):

| Control Target | `dev04_cube noref` 5-seed mean `(sd)` | `boardsim_ac dev_2_3 m7_probes` 5-seed mean `(sd)` | Pass (`<= +0.0002`) |
|---|---:|---:|---|
| **Arm A** (`S_all9_w0.30_K1`) | `-0.00031 (0.00037)` | `-0.00081 (0.00017)` | `True` |
| **Arm B FULL** (`L1_off145/cal_c8_w1.5_FULL`) | `-0.00770 (0.00109)` | `-0.00298 (0.00067)` | `True` |
| **Arm B KEEP1** (`L1_off145/cal_c8_w2.0_K1`) | `-0.00062 (0.00017)` | `-0.00143 (0.00023)` | `True` |
| **Arm C** (`4fam_fwd_only_t0.00_pg0.01`) | `-0.04045 (0.00135)` | `-0.02197 (0.00056)` | `True` |

---

## 3. Forensic Diagnosis: Why All Three Arms Missed the Promotion Bar

1. **Arm A (`KEEP1` multi-scorer `z-score + RRF`):** Unlike the `0.532` public notebook (which lacked a strong combined neural scorer before RRF), our `0.501` ranker (`combiner_v2` + `LSE` + `FIORA v2` + `W13-C1` + `F7-AnaCross` + `BDN`) and `w18e` (`+ KEEP1 IDF w=0.35`, `+0.00160` on `m7_probes`) already fuse all 6 spectral families under a variance lock. Re-blending the already-used scorers in `KEEP1` yields only `+0.00032 [+0.00002, +0.00085]` on `boardsim_ac` over `w18e` (`+0.00023` over `0.501`), with `all_sl` (`+0.00025` / `+0.00047`) slightly above `r2_25` (`+0.00025` / `+0.00045`) and `sameF_r2_25` (`+0.00022` / `+0.00043`), and `Aw18e_S_all9_rrf05_w0.30` slipping `-0.00980` on `TIMS Bench nolib`. Unconstrained direct `zscore + RRF` mixing without a `stdR == 1.0` variance lock shrinks `prior` differences inside Ranks `2..25` and degrades `Enveda` (`-0.00198`) and `Public NP` (`-0.00110`).
2. **Arm B (Calibrated `timsTOF` precursor `ppm` residual):** Our shipped `formula` (`timstof_ppm_offset=1.45`) and `formula_rank` (`window5_prior_ppm`) stages already achieve **100% shortlist formula accuracy** on `Enveda` (`0` wrong-formula shortlist errors in `168` mols), `TIMS Bench` (`0` in `17` mols), and `Public NP` (`0` in `844` mols). All `45` wrong-formula shortlist errors in `dev04_cube` sit in `gnps_timstof_stress` (`34` in `boardsim_ac` primary pool, where only `20/34` have closer `|ppm|` for the answer than Rank 1). On `boardsim_ac dev_2_3`, the entire apparent `+0.00259` point estimate of `Bw18e_off145_c8_w0.5_FULL` came from a single Fold-4 cluster (`95% CI [-0.00043, +0.00792]`). In strict 5-fold cluster-disjoint nested OOF, Fold 4 selected `__OFF__`, and across the other `469` clusters Arm B turned net negative (`-0.00037 FULL`, `-0.00020 KEEP1`, `Class 2B -0.0017` to `-0.0053`), because normal `2–5 ppm` timsTOF measurement errors on masked `Class 2B` natural products lose to accidental `0.5 ppm` wrong-formula decoys.
3. **Arm C (Same-formula, same-annotation-tier unanimous Rank-1 swap):** Even strictly restricted to same formula and same annotation tier (`0%` `npflag` waiver), `0.501`/`w18e` already incorporates all forward-physics models (`GLACIER v2`, `FIORA v2`, `FLARE v1`, `FLARE v2`, `ICEBERG`), `W13-C1`, `F7-AnaCross`, and `ens4`. Same-tier Rank-1 disagreements reflect legitimate within-tier literature/NP prior differences (`prior(R1) - prior(c)`), causing `2–3×` more false swaps than true swaps (`dev04` nested OOF `-0.00110 [-0.00213, -0.00016]` C1, `-0.00045` with `TIMS -0.02941` C2; `boardsim_ac` nested OOF chooses `__OFF__` in `5/5` folds).

---

## 4. Artifacts & Reproducibility

- [`data_loader.py`](data_loader.py) — Exact `0.501`/`w18e` reconstructor (`0.000e+00` parity check) + MS1 precursor `ppm` feature extractor.
- [`diag_phase0.py`](diag_phase0.py) & [`diag_phase0b.py`](diag_phase0b.py) — Error anatomy and initial grid diagnostics.
- [`eval_dev04_oof_and_null.py`](eval_dev04_oof_and_null.py) -> [`dev04_oof_and_null.json`](dev04_oof_and_null.json) — Full `dev04_cube` strict 5-fold nested OOF, 5-seed null controls, and `±1.5 ppm` drift robustness sweep.
- [`eval_boardsim_ac.py`](eval_boardsim_ac.py) -> [`boardsim_dev23_report.json`](boardsim_dev23_report.json) — Coupled post-BDN `boardsim_ac dev_2_3` (`20 × 400`, `64` arms), strict 5-fold cluster-disjoint nested OOF, and 5-seed null controls.
- [`summary.json`](summary.json) — Structured `experiment_summary/v1` record.
