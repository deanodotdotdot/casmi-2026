# Wave 14 T36 — Empirical COCONUT 2.0 1+2-Site Graph-Transform Miner & Wide `W13-C1 H1` CSR Generator (`VERDICT: DROP`)

**Branch:** `exp-w14-t36-mined-coconut-transforms` (`ce6695be`, rebased on `origin/main` `3ecd4870`; record-only archive on `main` — runnable scripts require branch `exp-w14-t36-mined-coconut-transforms` at `ce6695be` for `pipeline/formula_to_isomer/mined_coconut_transforms.py`)  
**Final Verdict:** **`DROP`** (`~0.93 CU` own L4 share [2.73 CU/hr × 1,223 s; `~1.02 CU` by `read_cumulative_ledger_cu`; `1.70 CU` account-wide drop including concurrent `w14-t28-seedB`, see `cu_ledger.jsonl`] for `11,321` GNPS `dev_2_3` pairs + `0.0 CU` local CPU for `1,262` Enveda/TIMS Bench pairs; DROP from `boardsim_ac dev_2_3` with no pipeline profile / no `judge.py` record; `0` CASMI spectra reads, `0` `sealed_1_3` molecules evaluated, `0` `fold == -1` / `external_check` rows).

## 1. Executive Summary

- **Phase 1 (`0 CU`, `PASS_PRE_GPU`):** Mining `13,680` recurrent (`support >= 5`) 1-site (`10,000`) and 2-site (`3,680`) natural-product transforms across `422,042` leak-free, congener-free COCONUT 2.0 molecules (`16,099` banned keys incl. `699` CASMI answer keys ONLY + `141` `external_check` fold answer keys, `casmi_spectra_files_read = 0`, fail-closed in `collect_t36_banned_keys()`; `19,693` `T >= 0.72` congeners across all `1,654` primary-pool targets excluded; `104,196 B` / `0.10 MB` zstd Parquet) and pruning via blind bit-packed `W13-C1 H1` CSR (`0.0351 ms/mol`) + `FLARE v2` decisively cleared the Phase 1 recall kill gates: on `Class 3B` (`strict_tier3b=True`, `T >= 0.72` excluded, congener decoys competing honestly), T36 Top-12 rescued **`12/43` (`+27.91 pp [+14.29, +41.86]`, `+10.17 pp [+5.08, +15.97]` abs)** on `enveda_0_4 + timsbench` `dev_2_3` (`N=118`) and **`65/843` (`+7.71 pp [+5.98, +10.10]`, `+5.53 pp [+4.33, +7.04]` abs)** on `boardsim_ac dev_2_3` (`N=1,175`).
- **Phase 2 (`~0.93 CU`, `DROP`):** Scoring all `12,583` net-new `dev_2_3` Top-12 pairs (`1,133` Enveda + `129` TIMS Bench on local CPU at `0.0 CU`; `11,321` GNPS on `1x L4` in `287.97 s` GPU / `20m23s` wall, `n_failed=0`, `n_unsimulable=0`; note the earlier `67.5 min / 3.07 CU` T20 linear extrapolation was an overestimate vs the `45 min` timeout and actual `~0.93 CU` cost) and evaluating strictly below-live / isolated admission obeying `w14-t20-prm-2hop-gen-05dec` on `boardsim_ac --split dev_2_3` (`20 x 400` boards, `470` clusters, 5-fold cluster-disjoint nested OOF, `H_top1 == 0`) failed to produce a CI-positive or shippable board lift:
  - **5-Fold Nested OOF:** `default = +0.000529 [-0.000521, +0.001286]`, **`M6 = +0.000514 [-0.000468, +0.001282]`** (both CIs cross 0; `+55/-115`; `C3B = +0.001556`, `C3A = +0.002518`, but `C2A = -0.000976`, `C1 = -0.000223`, `C2B = -0.000121`).
  - **Arm A (strict isolated `n_live < 2` fallback):** `+0.000000 [+0.000000, +0.000000]` (`+0/-0`).
  - **Arm B (best fixed below-live tail `armB_below_live_k1_p4_m-0.5`):** `M6 = +0.000759 [-0.000319, +0.001629]` (CI crosses 0; `C3A = +0.00336`, `C3B = +0.00198`, `C2A = -0.00091`, `+67/-159`, `H_top1 = 0`).
  - **Arm C (best weak-live gated `armC_weak_live_k1_w+0.0_m+0.5`):** `+7/-0` (`C2A = +0.00000`, `C3A = +0.00024`, `C3B = +0.00028`), but `M6 = +0.000093 [+0.000000, +0.000367]` (`< +0.0001`, negligible vs `+0.003` ship bar and `124.0 s` Kaggle 400-mol cost).
- Because `dev_2_3` failed to clear CI > 0 or `+0.003`, **`sealed_1_3` was NOT read (`0` reads)** and T36 is cleanly archived as **`DROP`**.

## 2. Phase 1 (`0-CU`) Clean Full-Exclusion `dev_2_3` Recall (`phase1_killtest_report.json`)

- **Mined Library (`mine_t36_library.py`):** `422,042` unique leak-free, congener-free COCONUT 2.0 molecules (`16,099` banned keys, `casmi_spectra_files_read = 0`, `19,693` `T >= 0.72` congeners excluded), `7,153,416` verified `T in [0.55, 0.95)`, `|dMW| <= 220` pairs -> **`13,680` transforms** (`10,000` 1-site + `3,680` 2-site) across `1,956` unique `ΔFormulas`.
  - `t36_coconut_transforms.parquet`: `104,196` bytes (`0.10 MB`), SHA-256 `fddad22c1c0e4d452fcbb94b890e03baaf107795bb37b7063cef358d6c91c9f8`
  - `pairs_to_score.parquet`: `685,679` bytes, `12,583` net-new `dev_2_3` Top-12 pairs, SHA-256 `20a1fe2feb3f40a05e12b8d156f1665a03b29a3de02fead19824255b3a2614e5`
  - `per_molecule_outcomes_dev23.parquet`: SHA-256 `f3fb2a4444b354a0e7050971be376ab71f529bffcaf7c3832980ae7c042c0903`

| Regime | Slice (`N` / Clusters) | Baseline `live + #59v2` | Misses | Combined `Top-30` | Combined `Top-12` | Miss Rescue `Top-12` (Cluster 95% CI) | Abs Gain `Top-12` (Cluster 95% CI) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Class 3B` (`T>=0.72` excl) | `enveda_0_4 + timsbench` `dev_2_3` (`118` / `109`) | `75` (`63.56%`) | `43` | `88` (`74.58%`) | `87` (`73.73%`) | `+27.91 pp` `[+14.29, +41.86]` | `+10.17 pp` `[+5.08, +15.97]` |
| `Class 3B` (`T>=0.72` excl) | `boardsim_ac dev_2_3` (`1,175` / `882`) | `332` (`28.26%`) | `843` | `402` (`34.21%`) | `397` (`33.79%`) | `+7.71 pp` `[+5.98, +10.10]` | `+5.53 pp` `[+4.33, +7.04]` |
| `Class 3A` (LAO) | `enveda_0_4 + timsbench` `dev_2_3` (`118` / `109`) | `100` (`84.75%`) | `18` | `101` (`85.59%`) | `101` (`85.59%`) | `+5.56 pp` `[+0.00, +17.65]` | `+0.85 pp` `[+0.00, +2.61]` |
| `Class 3A` (LAO) | `boardsim_ac dev_2_3` (`1,175` / `882`) | `487` (`41.45%`) | `688` | `538` (`45.79%`) | `533` (`45.36%`) | `+6.69 pp` `[+4.46, +8.43]` | `+3.91 pp` `[+2.45, +5.20]` |

## 3. Phase 2 (`boardsim_ac dev_2_3`, `20 x 400`, Obeying `w14-t20-prm-2hop-gen-05dec`) (`phase2_eval_dev_2_3.json`)

- **Stage-2 Scored Artifacts (`0` failed, `0` unsimulable, `0` nonfinite):**
  - `scored_timsbench_plant_standards/scores.parquet` (`129` rows, CPU `187.0 s`, `0.0 CU`, SHA-256 `de2efe241888...`)
  - `scored_enveda_natural_products/scores.parquet` (`1,133` rows, CPU `1420.8 s`, `0.0 CU`, SHA-256 `59e1a2cbbdec...`)
  - `scored_gnps_timstof_stress/scores.parquet` (`11,321` rows, `1x L4` `287.97 s` GPU / `20m23s` wall, `~0.93 CU`, SHA-256 `9a3e1abfe289563743b17a4859fca1997479600f157b28e6db225cf40740d1a6`)

| Policy Arm | Default Delta (Cluster 95% CI) | M6 Joint Delta (Cluster 95% CI) | `C1` | `C2A` | `C2B` | `C3A` | `C3B` | `+Imp / -Harm` | `H_top1` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **5-Fold Nested OOF** | `+0.000529` `[-0.000521, +0.001286]` | **`+0.000514`** `[-0.000468, +0.001282]` | `-0.00022` | `-0.00098` | `-0.00012` | `+0.00252` | `+0.00156` | `+55 / -115` | `0` |
| Arm A (`isolated_nlive_lt2`) | `+0.000000` `[+0.000000, +0.000000]` | `+0.000000` `[+0.000000, +0.000000]` | `0.00000` | `0.00000` | `0.00000` | `0.00000` | `0.00000` | `+0 / -0` | `0` |
| Arm B best (`k1_p4_m-0.5`) | `+0.000778` `[-0.000383, +0.001651]` | `+0.000759` `[-0.000319, +0.001629]` | `-0.00023` | `-0.00091` | `-0.00023` | `+0.00336` | `+0.00198` | `+67 / -159` | `0` |
| Arm B high-margin (`k1_p4_m+1.0`) | `+0.000732` `[-0.000138, +0.001491]` | `+0.000701` `[-0.000098, +0.001439]` | `-0.00001` | `-0.00033` | `+0.00014` | `+0.00270` | `+0.00106` | `+44 / -43` | `0` |
| Arm C best (`k1_w+0.0_m+0.5`) | `+0.000097` `[+0.000000, +0.000392]` | `+0.000093` `[+0.000000, +0.000367]` | `0.00000` | `0.00000` | `0.00000` | `+0.00024` | `+0.00028` | `+7 / -0` | `0` |

### Integrator & Review Notes (`rev-t36-final PASS`)
- **Enveda/TIMS Bench breakdown:** `boardsim_ac dev_2_3` boards contain 0 Class 3B observations from `enveda_0_4` / `timsbench`; on those two datasets, out-of-fold deltas are negative (`C2A = -0.000588`, `C2B = -0.000348`), supporting `DROP`.
- **Score-scale confound:** Arms B and C compared a T36 candidate's score without `formula_llr` against known candidates' score with `formula_llr` (5th–95th percentile spread `-3.32` to `+1.47`, wider than the `-0.5..+1.5` margin grid); future tests should compare like-for-like.
- **No `judge.py` record:** T36 never created a pipeline profile, so `DROP` rests on the failed `boardsim_ac dev_2_3` gate (Arm A had 12 eligible observations, 0 passing margin). `cu_ledger.jsonl` is archived beside this README.

## 4. Proposed `graveyard.jsonl` Line (9 Keys)

```json
{"id": "w14-t36-mined-coconut-transforms-06dec", "date": "2026-12-06", "track": "track2", "idea": "T36: Empirical COCONUT 2.0 1- and 2-site graph-transform miner (13,680 rules, support>=5, T in [0.55, 0.95), |dMW|<=220) + blind bit-packed W13-C1 H1 CSR pruning (raw -> Top-30 -> Top-12) admitted strictly below live (obeying w14-t20-prm-2hop-gen-05dec)", "verdict": "DROP", "evidence": "~0.93 CU (1x L4 for 11,321 gnps dev_2_3 pairs in 287.97s GPU + 0 CU local CPU for 1,133 enveda & 129 timsbench pairs; 0 CASMI spectra reads, 0 sealed_1_3 reads, 16,099 banned keys + 19,693 T>=0.72 congeners excluded from mining). Phase 1 blind Top-12 recall passed decisively on Class 3B (enveda+tims dev_2_3 12/43 misses +27.91 pp [+14.29,+41.86], +10.17 pp abs; boardsim_ac dev_2_3 65/843 misses +7.71 pp [+5.98,+10.10], +5.53 pp abs; H1 CSR 0.0351 ms/mol), but Phase 2 Stage-2 strictly below-live admission on boardsim_ac dev_2_3 (20x400, 470 clusters, H_top1=0) failed: 5-fold cluster-disjoint nested OOF default +0.000529 [-0.000521,+0.001286] / M6 +0.000514 [-0.000468,+0.001282] (+55/-115; C3A +0.00252, C3B +0.00156, C2A -0.00098, C1 -0.00022); Arm A isolated n_live<2 +0.000000 (+0/-0); Arm C weak-live gated +0.000093 [+0.000000,+0.000367] (+7/-0).", "why_failed": "Although empirical 1+2-site COCONUT transforms substantially lift Class 3B generation recall (+7.71 to +27.91 pp on misses), strictly below-live admission at Place >=4 caps each rescued Class 3 hit at <=0.25 MRR while Stage-2 sp_neural margin alone still triggers false tail insertions on !promoted Class 2A/Class 1 queries (displacing genuine in-DB answers at Places 4-10, C2A -0.00098), and gating strictly to weak/empty live pools yields <=+0.000093 overall lift.", "rule": "Do not ship wide mined 1+2-site COCONUT graph-transform candidates under Place >=4 below-live sp_neural-margin admission on top of reach_v4_shift_p59v2; any future high-recall Class 3 generator requires a dedicated calibrated novel-vs-inDB posterior (separating true Class 3 misses from !promoted Class 2A/1 queries) capable of safe Rank 1-3 admission.", "ref": "pipeline/results/w14_t36_mined_coconut_transforms/README.md"}
```
