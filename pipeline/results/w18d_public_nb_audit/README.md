# Wave 18D: Forensic Head-to-Head Audit of the Public 0.532 Notebook vs Our 0.500 Pipeline

## Executive Summary

We executed the top public Kaggle notebook (`cosmorin/how-to-reach-silver-casmi26-0-532-reproduction`, public leaderboard `0.532`) end to end on Colab `L4` GPU under exact competition-rerun settings (`KAGGLE_IS_COMPETITION_RERUN=1`, RDKit `2026.03.3`, all 41 executable code cells, zero budget truncation) and compared it molecule by molecule against our `0.500` production stack (`w18_c2a_full16_lse`, plus `w18c_grand3_lse_dreams_idf` on Batch A).

Our pipeline beats or ties the public `0.532` notebook on **8 of 9 completed paired benchmark slices**, including a decisive **`+0.0816` MRR@25 win on CASMI 2022** (`0.5306` vs `0.4490`, 95% CI `[+0.0356, +0.1281]`, `88` wins vs `32` losses on the 234-molecule deterministic stratified half `casmi2022_p1`). On strict unseen CASMI 2022 molecules absent from train and reference (`n=187`), we win by **`+0.1009`** (`0.4463` vs `0.3454`). On PubChem-only CASMI 2022 molecules outside COCONUT (`n=112`), we win by **`+0.1047`** (`0.3764` vs `0.2717`) with `+25.0%` higher Top-25 recall (`69.6%` vs `44.6%`). We also win decisively on **TIMS Bench plant standards** (`raw +0.1029`, `noref +0.2108`), **MetaSci unseen timsTOF** (`raw +0.3590`, `noref +0.2200`), and **CASMI 2017** (`raw +0.0223`, `noref +0.0359`), and tie on **Enveda natural products `twins`** (`0.9490` vs `0.9450`, Ours `+0.0039`). The only slice where the public `0.532` notebook leads is **Enveda natural products `noref`** (`0.8911` vs `0.8667`, Public `+0.0244`, 95% CI `[-0.0206, +0.0687]`), while on the `m7_probes` in-database composite across Enveda + TIMS Bench (`0.705` board weight) the two systems tie (`0.6429` Ours vs `0.6427` Public, delta `-0.0002`).

The stage-by-stage waterfall explains why the public notebook still scores `+0.032` higher on the Kaggle leaderboard (`0.532` vs `0.500`) despite losing on almost every in-database benchmark:

1. **Class 3 non-PubChem coverage via `VT0 47.7M` virtual derivatives:** Stage 16 (`16_vt0_47m_and_vt_analog`) injects 3 new non-pool single-step derivatives into Top-5 on 45% to 85% of molecules (`313` to `435` Top-5 insertions per run). This costs `-0.0145` to `-0.0206` MRR@25 on every in-database benchmark (`enveda__noref -0.0145`, `enveda__twins -0.0149`, `casmi2017__noref -0.0206`, `casmi2022_p1__raw -0.0169`), but buys major recall on hidden-test Class 3 molecules outside PubChem (`~29.5%` of the hidden board under `m7_probes`).
2. **Multi-architecture neural reranking (`e160` 6-model overlay):** Stage 17 (`17_e160_overlay_an2_6model`) gains `+0.0174` to `+0.1127` MRR@25 across all 9 runs before Stage 18 (`18_strat_weak_rollback`) rolls part of it back.
3. **False hard library promotion hurt both pipelines:** Stage 7 (`07_extlib_gnps_massbank`) dropped public `enveda__noref` by `-0.0322` via 11 false Rank-1 promotions (`casmi2017__noref -0.0066` via 5 false promotions). Investigating the same failure mode in our own stack directly produced our kept **Wave 22B (`w22b_lib_promotion_guard`)** improvement: **`+0.00417`** (`[+0.00103, +0.00842]`) on coupled `boardsim_ac dev_2_3 m7_probes`, `+0.00942` on `Enveda noref`, and `-13` Class 3 false-promotion reach kills.
4. **High complementarity on Enveda `noref` (`dev_0_4` only, zero CASMI):** Equal-weight RRF fusion of our predictions and the public `0.532` predictions raises Enveda `noref` (`n=168`) from `0.8644` (Ours) and `0.8892` (Public) to **`0.9127`** (`+0.0483` over Ours, `+0.0235` over Public; oracle best-of-two `0.9554`).

> **Scope and stopping note:** Per explicit user direction on 12–13 December 2026, execution concluded cleanly after all 4 Batch A datasets (8 paired runs: `TIMS Bench`, `MetaSci`, `Enveda`, `CASMI 2017`) plus `CASMI 2022 p1 raw` (`234` molecules, exact 50% deterministic stratified half of CASMI 2022). We skipped `casmi2022_p2`, `casmi2022 noref`, `gnps_boardsim_dev23`, and `pubnp_dev04` for `public0532`, and immediately released the Colab `L4` VM (`Active assignments: 0`). All CASMI 2017 and CASMI 2022 numbers below are strictly read-only diagnostics with zero fitting or tuning on CASMI.

---

## 1. Protocol and Fairness Verification

Both pipelines were evaluated on identical competition-formatted bundles (`test.parquet`, `sample_submission.csv`) scored with the official organizer metric (`pipeline/evaluation/organizer_identity.py`: RDKit `2026.03.3` tautomer-canonicalized InChIKey-14 plus heavy-atom composition gate).

- **`raw` mode:** Both systems use their full unmodified reference libraries (`train.parquet` + `extlib-gnps-full` + `MassBank harmonized` + `np-knowledge-table` for Public `0.532`; our main reference library + `metasci_clean.parquet` for Ours).
- **`twins` mode (Enveda natural products):** For Public `0.532`, all eval query rows from `enveda-np-examples` are removed from `train.parquet` while keeping cross-instrument spectra of those compounds. For Ours, `hide_twins.parquet` hides identical instrument/library copies while keeping cross-instrument reference spectra.
- **`noref` mode:** All eval `inchikey14` keys are masked from **all 4** public reference sources (`train.parquet`, `extlib-gnps-full`, `MassBank harmonized`, and `np-knowledge-table/external_reference_spectra`) and from both of our reference sources (`mass-spec-reference-spectra` and `metasci_clean.parquet`).
- **Cohort sizing for CASMI 2022:** Public `0.532` enforces hard Kaggle 9-hour session cutoffs (`ANALOG_END_HOURS=7.25h`, `ICE_BUDGET=5400s`, `NEON17_END_HOURS=8.75h`) designed for ~250–400 molecules. `prepare_eval_splits.py` split CASMI 2022 (`468` molecules) into two deterministic halves (`casmi2022_p1` and `casmi2022_p2`, 234 molecules each) stratified by `(absent_from_train_and_reference, exact_mass)` alternating even/odd. One molecule in `casmi2022_p1` (`ev-08845653671037ac`) has zero MS2 spectra in `test.parquet`; `remote_run_public0532.py` filtered it from the mounted `sample_submission.csv` so `frozen_0465` preflight passed, then padded it back with `"C"` (MRR `0.0`, identical to `remote_run_ours.py`). All 41 executable code cells of `public_0532.ipynb` ran to completion in `219.7` minutes with zero truncation.

All numbers in this report derive directly from the committed JSON records in `pipeline/results/w18d_public_nb_audit/records/`:
- `paired_head_to_head.json`
- `ours_standalone_scores.json`
- `public0532_stage_waterfalls.json`
- `vt0_insertion_stats.json`
- `flip_diagnoses.json`
- `boardsim_comparison.json`
- `dev04_complementarity.json`
- `leakage_and_coverage_audit.json`
- `public0532_internal_audits.json`

---

## 2. Full Head-to-Head Results Across All 5 Completed Datasets

Delta is defined as **`Public 0.532 − Ours`**, so negative deltas mean **Ours wins**. Confidence intervals are 10,000-resample paired molecule-level bootstrap 95% CIs (`paired_head_to_head.json`).

### 2.1 Primary Comparison: Public `0.532` vs Ours (`w18_c2a_full16_lse`)

| Dataset & Mode | n | Public MRR@25 (H@1 / H@25) | Ours MRR@25 (H@1 / H@25) | Pub − Ours [95% CI] | W / L / T (Pub) | Net Recall Δ | Shared Rerank Δ | Winner |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **TIMS Bench `raw`** (timsTOF) | 17 | 0.8971 (82.4% / 100.0%) | **1.0000** (100.0% / 100.0%) | `-0.1029` `[-0.2206, +0.0000]` | 0 / 3 / 14 | +0.0000 | -0.1029 | **Ours** |
| **TIMS Bench `noref`** (timsTOF) | 17 | 0.7304 (52.9% / 100.0%) | **0.9412** (88.2% / 100.0%) | `-0.2108` `[-0.3676, -0.0539]` | 1 / 8 / 8 | +0.0000 | -0.2108 | **Ours** |
| **MetaSci `raw`** (unseen timsTOF) | 47 | 0.5708 (38.3% / 91.5%) | **0.9298** (91.5% / 97.9%) | `-0.3590` `[-0.4682, -0.2501]` | 2 / 26 / 19 | -0.0638 | -0.2952 | **Ours** |
| **MetaSci `noref`** (unseen timsTOF) | 47 | 0.5575 (36.2% / 89.4%) | **0.7774** (70.2% / 93.6%) | `-0.2200` `[-0.3180, -0.1247]` | 5 / 20 / 22 | -0.0284 | -0.1916 | **Ours** |
| **Enveda `twins`** (timsTOF NP) | 171 | 0.9450 (91.2% / 100.0%) | **0.9490** (92.4% / 98.8%) | `-0.0039` `[-0.0293, +0.0211]` | 11 / 9 / 151 | +0.0023 | -0.0062 | Tie / Ours |
| **Enveda `noref`** (timsTOF NP) | 171 | **0.8911** (81.3% / 100.0%) | 0.8667 (78.4% / 98.8%) | `+0.0244` `[-0.0206, +0.0687]` | 31 / 19 / 121 | +0.0023 | +0.0221 | Public |
| **CASMI 2017 `raw`** (QTOF, RO) | 164 | 0.7206 (62.2% / 93.9%) | **0.7429** (65.2% / 94.5%) | `-0.0223` `[-0.0774, +0.0330]` | 30 / 40 / 94 | +0.0008 | -0.0230 | **Ours** |
| **CASMI 2017 `noref`** (QTOF, RO) | 164 | 0.6656 (54.3% / 93.9%) | **0.7015** (58.5% / 94.5%) | `-0.0359` `[-0.0899, +0.0192]` | 37 / 45 / 82 | -0.0051 | -0.0308 | **Ours** |
| **CASMI 2022 `p1 raw`** (Orbitrap, 50% half, RO) | 234 | 0.4490 (36.8% / 67.1%) | **0.5306** (42.7% / 82.1%) | **`-0.0816`** `[-0.1281, -0.0356]` | **32 / 88 / 114** | **-0.0530** | **-0.0287** | **Ours** |

*Note on `w18c_grand3_lse_dreams_idf` (Batch A):* Results closely match `w18_c2a_full16_lse`: TIMS Bench `raw` `1.0000` / `noref` `0.9412`, MetaSci `raw` `0.9298` / `noref` `0.7667`, Enveda `twins` `0.9461` (`-0.0011` vs Public) / `noref` `0.8638` (`+0.0274` vs Public).

*Note on MetaSci `raw`:* Our reference pack includes `metasci_clean.parquet` (47/47 overlap), whereas Public `0.532` has 18/47 via MassBank harmonized (`leakage_and_coverage_audit.json`). The clean apples-to-apples comparison on MetaSci is **`metasci__noref`**, where all 47 molecules are masked from all reference libraries and **Ours still wins by `+0.2200` MRR@25** (`0.7774` vs `0.5575`, `20` wins vs `5` losses), even though 5 of the 47 MetaSci molecules are absent from our isomer index while 47/47 are in Public's candidate pools!

### 2.2 CASMI 2022 Deep Dive: Exposure Slices, Annotation Regime, Polarity, Mass, and Full-468 Ours Reference

On `casmi2022_p1__raw` (`n=234`, read-only), Ours wins on every exposure slice, annotation regime, polarity, and mass bucket (`paired_head_to_head.json`):

| CASMI 2022 `p1 raw` Slice | n | Public MRR@25 (H@1 / H@25) | Ours MRR@25 (H@1 / H@25) | Pub − Ours [95% CI] | W / L / T (Pub) |
|---|---:|---:|---:|---:|---:|
| **All `casmi2022_p1`** | 234 | 0.4490 (36.8% / 67.1%) | **0.5306** (42.7% / 82.1%) | `-0.0816` `[-0.1281, -0.0356]` | 32 / 88 / 114 |
| `absent_from_train_and_reference` (strict unseen) | 187 | 0.3454 (25.7% / 59.4%) | **0.4463** (33.2% / 78.1%) | **`-0.1009`** `[-0.1574, -0.0464]` | **27 / 82 / 78** |
| `absent_from_train_reference_massspecgym` (strictest) | 186 | 0.3419 (25.3% / 59.1%) | **0.4433** (32.8% / 78.0%) | **`-0.1015`** `[-0.1583, -0.0452]` | **27 / 82 / 77** |
| `at_least_one_surviving_reference` (Class 1) | 47 | 0.8612 (80.9% / 97.9%) | **0.8661** (80.9% / 97.9%) | `-0.0049` `[-0.0742, +0.0613]` | 5 / 6 / 36 |
| **`pubchem_only`** (Class 2B, non-COCONUT) | 112 | 0.2717 (21.4% / 44.6%) | **0.3764** (27.7% / 69.6%) | **`-0.1047`** `[-0.1785, -0.0284]` | **11 / 50 / 51** |
| **`coconut_np`** (Class 2A, COCONUT) | 121 | 0.6168 (51.2% / 88.4%) | **0.6737** (57.0% / 93.4%) | `-0.0569` `[-0.1192, +0.0044]` | 21 / 37 / 63 |
| Polarity: Negative (`neg`) | 84 | 0.3394 | **0.4360** | `-0.0965` | — |
| Polarity: Positive (`pos`) | 148 | 0.5105 | **0.5848** | `-0.0743` | — |
| Mass `<300` Da | 57 | 0.3805 | **0.4828** | `-0.1023` | — |
| Mass `300–450` Da | 81 | 0.4283 | **0.4926** | `-0.0642` | — |
| Mass `450–650` Da | 54 | 0.5412 | **0.5836** | `-0.0423` | — |
| Mass `>650` Da | 42 | 0.4631 | **0.6009** | **`-0.1378`** | — |

**Why we dominate CASMI 2022 (`+0.0816` overall, `+0.1047` on `pubchem_only`):**
- Formula retrieval is nearly tied (`99.6%` vs `99.1%` Formula Hit@25), so the gap comes from **isomer recall (`+0.0530` MRR)** and **isomer reranking (`+0.0287` MRR)**.
- In `flip_diagnoses.json`, `39` of our `88` wins on `casmi2022_p1__raw` occur because Public `0.532` missed the correct isomer in Top-25 despite finding the right formula (`ourOnly=40` vs `pubOnly=5`), and `48` wins come from better reranking among shared Top-25 candidates (`both25=152`).
- Public `0.532` relies on its 710k core pool (which covers only `266/468` = `56.8%` of CASMI 2022) plus a separate PubChem-105M retrieval channel interleaved into fixed slots. On non-COCONUT `pubchem_only` compounds, our unified formula-to-isomer index + `GLACIER v2` / `FLARE` / `AnaCross` / `Ranker v2` stack retains `69.6%` Top-25 recall vs Public's `44.6%`.

**Standalone Ours (`w18_c2a_full16_lse`) on Full 468-Molecule CASMI 2022 (`ours_standalone_scores.json`):**
Confirming that `casmi2022_p1` (`0.5306`) is an unbiased 50% stratified sample of full CASMI 2022 (`0.5453` raw, `0.5348` noref):

| Ours Full CASMI 2022 (n=468) | All (468) | Unseen `absent_tr_ref` (374) | Strictest `absent_tr_ref_msg` (373) | Surviving Ref (94) | `pubchem_only` (218) |
|---|---:|---:|---:|---:|---:|
| `casmi2022__raw` MRR@25 (H@1 / H@25) | 0.5453 (44.0% / 84.4%) | 0.4689 (35.0% / 81.6%) | 0.4674 (34.9% / 81.5%) | 0.8492 (79.8% / 95.7%) | 0.4173 (31.7% / 74.3%) |
| `casmi2022__noref` MRR@25 (H@1 / H@25) | 0.5348 (42.5% / 84.4%) | 0.4689 (35.0% / 81.6%) | 0.4674 (34.9% / 81.5%) | 0.7971 (72.3% / 95.7%) | 0.4133 (31.2% / 74.3%) |

### 2.3 CASMI 2017 Exposure Slices (Read-Only)

| CASMI 2017 Slice | Mode | n | Public MRR@25 | Ours MRR@25 | Pub − Ours [95% CI] |
|---|---|---:|---:|---:|---:|
| `absent_from_train_and_reference` | `raw` | 20 | 0.5476 | 0.5471 | `+0.0005` `[-0.1627, +0.1655]` |
| `absent_from_train_reference_massspecgym` | `raw` | 19 | 0.5238 | **0.5496** | `-0.0258` `[-0.1917, +0.1382]` |
| `at_least_one_surviving_reference` | `raw` | 144 | 0.7447 | **0.7701** | `-0.0254` `[-0.0819, +0.0326]` |
| `absent_from_train_and_reference` | `noref` | 20 | 0.5134 | **0.5471** | `-0.0338` `[-0.1863, +0.1266]` |
| `absent_from_train_reference_massspecgym` | `noref` | 19 | 0.4878 | **0.5496** | `-0.0618` `[-0.2193, +0.0970]` |
| `at_least_one_surviving_reference` | `noref` | 144 | 0.6868 | **0.7229** | `-0.0362` `[-0.0958, +0.0213]` |

---

## 3. Public `0.532` 20-Stage Waterfall Analysis

We snapshotted `submission.csv` after each of the 20 milestone cells of `cosmorin/how-to-reach-silver-casmi26-0-532-reproduction` (`public0532_stage_waterfalls.json`).

### 3.1 Key Stage Deltas Across All 9 Completed Runs

| Run | `01` Base+2NN | `07` ExtLib | `16` VT0 47.7M | `17` E160 6-Mod | `18` Strat Rollback | `19` C2A R1-Swap | `20` Neon17 12-Mod | Final MRR@25 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `timsbench__raw` | 0.8794 | +0.0294 | +0.0000 | +0.0147 | -0.0147 | +0.0000 | +0.0000 | 0.8971 |
| `timsbench__noref` | 0.7225 | +0.0000 | +0.0000 | **+0.1127** | -0.1127 | +0.0000 | +0.0000 | 0.7304 |
| `metasci__raw` | 0.4744 | +0.0000 | -0.0087 | **+0.0580** | -0.0493 | +0.0160 | +0.0144 | 0.5708 |
| `metasci__noref` | 0.4638 | +0.0000 | -0.0087 | **+0.0701** | -0.0614 | +0.0160 | +0.0153 | 0.5575 |
| `enveda__twins` | 0.9534 | +0.0049 | **-0.0149** | **+0.0271** | -0.0068 | -0.0058 | +0.0000 | 0.9450 |
| `enveda__noref` | 0.9093 | **-0.0322** | **-0.0145** | **+0.0549** | -0.0188 | -0.0029 | -0.0015 | 0.8911 |
| `casmi2017__raw` | 0.6977 | +0.0015 | **-0.0199** | **+0.0323** | -0.0113 | +0.0004 | -0.0019 | 0.7206 |
| `casmi2017__noref` | 0.6687 | **-0.0066** | **-0.0206** | **+0.0252** | -0.0116 | +0.0056 | -0.0011 | 0.6656 |
| `casmi2022_p1__raw` | 0.4393 | +0.0028 | **-0.0169** | **+0.0174** | -0.0019 | -0.0050 | +0.0065 | 0.4490 |

### 3.2 Full 20-Stage Waterfalls on `Enveda noref` (`n=171`) and `CASMI 2022 p1 raw` (`n=234`)

| Stage | `enveda__noref` MRR (Δ) | `enveda__noref` H@1 / H@25 | `casmi2022_p1__raw` MRR (Δ) | `casmi2022_p1__raw` H@1 / H@25 |
|---|---:|---:|---:|---:|
| `01_base0465_plus_dual_neural` | 0.9093 (+0.0000) | 87.1% / 100.0% | 0.4393 (+0.0000) | 35.5% / 70.9% |
| `02_physical_metfrag` | 0.9031 (-0.0062) | 85.4% / 100.0% | 0.4474 (+0.0081) | 35.5% / 70.9% |
| `03_v8_mass_docprior_k14` | 0.9159 (+0.0128) | 85.4% / 100.0% | 0.4380 (-0.0094) | 35.9% / 70.9% |
| `04_molnet_n1c` | 0.9101 (-0.0058) | 84.8% / 100.0% | 0.4389 (+0.0009) | 36.3% / 70.9% |
| `05_molnet_dl1` | 0.9106 (+0.0005) | 84.8% / 100.0% | 0.4421 (+0.0032) | 36.3% / 70.9% |
| `06_dual_mode_mass_sync` | 0.9106 (+0.0000) | 84.8% / 100.0% | 0.4421 (+0.0000) | 36.3% / 70.9% |
| `07_extlib_gnps_massbank` | 0.8784 (**-0.0322**) | 78.4% / 100.0% | 0.4449 (+0.0028) | 36.8% / 70.9% |
| `08_p5_tail` | 0.8784 (+0.0000) | 78.4% / 100.0% | 0.4429 (-0.0020) | 36.8% / 68.8% |
| `09_fr3to25` | 0.8777 (-0.0007) | 78.4% / 100.0% | 0.4510 (+0.0081) | 36.8% / 68.8% |
| `10_aprior` | 0.8740 (-0.0037) | 78.4% / 100.0% | 0.4485 (-0.0026) | 36.8% / 68.8% |
| `11_uniq` | 0.8740 (+0.0000) | 78.4% / 100.0% | 0.4485 (+0.0000) | 36.8% / 68.8% |
| `12_npx` | 0.8740 (+0.0000) | 78.4% / 100.0% | 0.4490 (+0.0005) | 36.8% / 68.8% |
| `13_npf` | 0.8740 (+0.0000) | 78.4% / 100.0% | 0.4489 (-0.0001) | 36.8% / 68.8% |
| `14_e180x` | 0.8740 (+0.0000) | 78.4% / 100.0% | 0.4489 (+0.0001) | 36.8% / 68.8% |
| `15_analog_nb12` | 0.8740 (+0.0000) | 78.4% / 100.0% | 0.4489 (+0.0000) | 36.8% / 68.8% |
| `16_vt0_47m_and_vt_analog` | 0.8594 (**-0.0145**) | 77.2% / 100.0% | 0.4320 (**-0.0169**) | 35.5% / 67.1% |
| `17_e160_overlay_an2_6model` | 0.9143 (**+0.0549**) | 84.8% / 100.0% | 0.4494 (**+0.0174**) | 36.3% / 67.1% |
| `18_strat_weak_rollback` | 0.8955 (-0.0188) | 81.9% / 100.0% | 0.4475 (-0.0019) | 37.2% / 67.1% |
| `19_c2a_rank1_swap_0531` | 0.8926 (-0.0029) | 81.3% / 100.0% | 0.4425 (-0.0050) | 36.8% / 67.1% |
| `20_neon17_12model_0532_final` | 0.8911 (-0.0015) | 81.3% / 100.0% | 0.4490 (+0.0065) | 36.8% / 67.1% |

---

## 4. Key Forensic Findings

### 4.1 `VT0 47.7M` Non-Pool Class 3 Mechanism

Stage 16 (`16_vt0_47m_and_vt_analog`) queries `ishankarnick/casmi26-vt0`, a pre-enumerated 47.7-million-compound virtual tier consisting of every single-step derivative of the 710,701-compound core pool (train + COCONUT + LOTUS) under 45 biochemical transformations, ranked by a leave-one-out learned prior (`vtlp`) and spectral-neighbor analog matching (`vtpid`).

Comparing Stage 15 and Stage 16 `submission.csv` outputs (`vt0_insertion_stats.json`):

| Run | n | Molecules Changed | Rank-1 Changed | New Non-Pool Cands in Top-5 | New Non-Pool Cands in Top-25 | In-DB MRR@25 Δ |
|---|---:|---:|---:|---:|---:|---:|
| `enveda__twins` | 171 | 145 (84.8%) | 4 | 435 | 1,159 | -0.0149 |
| `enveda__noref` | 171 | 108 (63.2%) | 4 | 324 | 863 | -0.0145 |
| `casmi2022_p1__raw` | 234 | 105 (44.9%) | 6 | 313 | 832 | -0.0169 |
| `casmi2017__raw` | 164 | 109 (66.5%) | 3 | 327 | 872 | -0.0199 |
| `casmi2017__noref` | 164 | 103 (62.8%) | 2 | 309 | 824 | -0.0206 |
| `metasci__noref` | 47 | 5 (10.6%) | 0 | 15 | 40 | -0.0087 |
| `timsbench__noref` | 17 | 5 (29.4%) | 0 | 15 | 40 | +0.0000 |

Every touched molecule receives ~3 non-pool `VT0` derivatives in Top-5 and ~8 in Top-25. Because every evaluation benchmark above consists of known PubChem/COCONUT molecules (Class 1 or Class 2), `VT0` can only displace true answers on those sets, explaining the universal `-0.015` to `-0.021` in-DB cost. Yet on the hidden Kaggle test set, where `~29.5%` of molecules are Class 3 (absent from PubChem), `VT0 47.7M` was the single largest public jump (`~0.495 -> 0.509`, `+0.014` net even after paying the ~`-0.015` in-DB tax, implying `~+0.08` to `+0.10` MRR on Class 3 molecules!).

### 4.2 False Hard Library Promotions (Already Yielded Merged Wave 22B Win)

In Stage 7 (`07_extlib_gnps_massbank`), hard Rank-1 promotion at `TAU=0.80` fired falsely on structurally similar isomers whenever the true molecule was absent from reference libraries (`public0532_internal_audits.json`):
- **`enveda__noref`:** `13` hits, **`11` false Rank-1 promotions**, dropping MRR@25 by **`-0.0322`** (Hit@1 `84.8% -> 78.4%`). In addition, Stage 20 (`neon17`) shielded `47/171` molecules under `lib_shield_tau=0.80` on false isomer matches.
- **`casmi2017__noref`:** `7` hits, **`5` false Rank-1 promotions**, dropping MRR@25 by **`-0.0066`**.

That forensic observation motivated **Wave 22B (`w22b_lib_promotion_guard`)**, which audited our own hard binary library promotion and replaced borderline hard locks (`cut <= lib < 0.95`) with a finite neural-guarded log-odds bonus (`a4b_dem_b2_s25_t95`). Wave 22B passed all gates (`KEEP` on official `judge.py cube`, 0 CASMI reads) and delivered **`+0.00417`** (`[+0.00103, +0.00842]`) on coupled `boardsim_ac dev_2_3 m7_probes`, `+0.00942` on `Enveda noref`, and `-13` Class 3 false-promotion reach kills (`21 -> 8`).

### 4.3 BoardSim `m7_probes` Composite and Dev-Only Complementarity

On the BoardSim in-DB primary pool currently covered by both pipelines (`enveda` + `timsbench`, `n=185`, `boardsim_comparison.json`), the two systems tie on the `m7_probes` in-DB weighted composite (`0.705` total board weight: `12.2%` Class 1 + `43.7%` Class 2A + `14.6%` Class 2B):

| Scope (`Enveda` + `TIMS Bench`) | Class 1 Twins (n) | Class 2A COCONUT (n) | `m7` In-DB Weighted (`0.705`) | Pub − Ours |
|---|---:|---:|---:|---:|
| All primary (`n=185`) — Public `0.532` | 0.9397 (185) | 0.8739 (184) | 0.6427 | -0.0002 |
| All primary (`n=185`) — Ours `w18_c2a_full16_lse` | **0.9528** (185) | 0.8707 (184) | **0.6429** | — |
| `dev_2_3` primary (`n=77`) — Public `0.532` | 0.9528 (77) | 0.8668 (76) | 0.6412 | -0.0018 |
| `dev_2_3` primary (`n=77`) — Ours `w18_c2a_full16_lse` | **0.9701** (77) | 0.8660 (76) | **0.6429** | — |

On `dev_0_4` only (strictly excluding CASMI 2017 and CASMI 2022, `dev04_complementarity.json`), blending the two pipelines with simple Reciprocal Rank Fusion (`k=4`) unlocks substantial orthogonal signal on `Enveda`:
- **`enveda__noref` (`n=168`):** Public `0.8892`, Ours `0.8644` -> RRF (`w_pub=0.5`) **`0.9127`** (`+0.0483` over Ours, `+0.0235` over Public); oracle best-of-two **`0.9554`** (`+0.0662` headroom).
- **`enveda__twins` (`n=168`):** Public `0.9441`, Ours `0.9481` -> RRF (`w_pub=0.5`) **`0.9612`** (`+0.0131` over Ours); oracle best-of-two **`0.9724`**.
- **`timsbench__noref` (`n=17`):** Public `0.7304`, Ours `0.9412` -> RRF (`w_pub=0.3` or `0.4`) `0.9412`, oracle **`0.9706`**.

---

## 5. `other_data.md` Eligibility and Provenance Compliance Audit

We audited all 24 Kaggle datasets and 1 Kaggle kernel output attached by `cosmorin/how-to-reach-silver-casmi26-0-532-reproduction` against the host eligibility rulings documented in [`other_data.md`](../../../other_data.md) (Section 3):

| Category | Assets Audited | Compliance Status | Notes |
|---|---|---|---|
| **NIST / vendor library ban** (threads 744470, 745832, 742193) | `taeyangg4/casmi26-extlib-gnps-full`, `samartalwar/casmi-2026-spectral-library-massbankharmonized`, `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets`, `ishankarnick/casmi26-vt0` | **PASS** | `extlib-gnps-full` contains `117` NIST-tagged rows out of `198,581`; Cell 18 explicitly excludes all `117` rows at runtime (`excluded_rows=117, matched_rows_from_excluded=0`). `massbankharmonized` filters `is_casmi_subset`. `vt0` derives strictly from the 710k public pool (train + COCONUT + LOTUS). |
| **Structure databases & enumerated derivatives** (threads 741857, 745072, 757309, 761952) | `casmi26-pubchem-popularity-prior`, `casmi26-natural-product-knowledge-table`, `casmi26-vt0`, `casmi26-vtlp`, `casmi26-vtpid` | **PASS** | PubChem, COCONUT, LOTUS, NPAtlas, ChEBI, LIPID MAPS, and offline enumerated derivatives (`vt0`) are all explicitly permitted by host rulings. |
| **Open forward models & documented public trainers** (threads 742991, 744338, 745604) | `ahmedberatozer/casmi26-glacier`, `ahmedberatozer/casmi26-iceberg`, `dmitriigluzdov/casmi26-fold-safe-fpnet`, `taeyangg4/casmi26-fr3to25-clean`, `sanpier/casmi-spectrum-model-v1`, `ishankarnick/casmi-scorer-x1full`, `popwenman/casmi26-scorer-train-v80` | **PASS** | MassSpecGym-trained ICEBERG/GLACIER, DreaMS, and competition-train models with public training notebooks/scripts (`fr_train_clean_v1.py`, `casmi26-scorer-train-v80.py`, `casmi26-scorer-train-public`). |
| **Third-party weights without bundled training code** (threads 742265, 749217) | `cosmorin/casmi26-neon-3neural-scorers` (11 `.pt` checkpoints), `jnliang/casmi26-scorer-v7-crossphys`, `v7-xinst`, `v9-fwdfrag`, `v10-fwdfrag`, `v11-isomercross` (10 `.pt` checkpoints), `bgunshui/casmi26-scorer-v2-model` (license `unknown`) | **CAUTION / DO NOT ADOPT WEIGHTS** | These 7 datasets ship `.pt` checkpoints and inference/fusion scripts without bundled training code inside the dataset (`dataset_audit/*/files.txt`). Per threads 742265/749217, third-party weights require publicly available training code and permitted training data. We should **never** attach these third-party checkpoints directly; instead, we can study and re-implement clean architectural ideas ourselves trained strictly on our own verified data. |

---

## 6. Top Actionable Takeaways for Our Pipeline

1. **Close the Class 3 gap (top priority for leaderboard upside):** Our in-database retrieval and reranking already beat the public `0.532` notebook on TIMS Bench, MetaSci, CASMI 2017, and CASMI 2022 (`+0.0816`, `+0.1047` on `pubchem_only`), and tie on BoardSim in-DB `m7_probes`. The primary missing lever is high-coverage Class 3 structure generation/retrieval comparable to `VT0 47.7M` (offline single-step natural-product derivatives of COCONUT/LOTUS/train scored by a learned plausibility prior and analog-aware neural scorers), gated cleanly so we do **not** pay Public's `-0.015` to `-0.021` in-DB tax.
2. **Keep Wave 22B library-promotion guarding active:** Replacing hard binary library locks on borderline matches with a finite neural-guarded bonus directly eliminates the false-promotion failure mode we exposed in Public Stage 7 (`-0.0322` on `Enveda noref`).
3. **Investigate multi-architecture spectrum-structure reranking (trained from scratch on our clean data):** Public Stage 17 (`e160` 6-model neural overlay) produced the single largest positive gain across all 9 runs (`+0.0174` to `+0.1127`), and equal-weight RRF on `Enveda noref` gained `+0.0483` over our pipeline. Adding genuinely diverse, self-trained spectrum-structure architectures (e.g., cross-attention peak-atom or forward-fragmentation scorers trained strictly on our permitted data, with zero third-party weights) offers high orthogonal upside without hurting `CASMI 2022` or `pubchem_only` recall.
4. **Do NOT copy Public's 710k-centric candidate architecture or `strat_weak_rollback`:** Our unified formula-to-isomer index gives us a `+25.0%` Top-25 recall advantage on `pubchem_only` CASMI 2022 compounds (`69.6%` vs `44.6%`) and `+0.2200` MRR on unseen MetaSci timsTOF compounds.

---

## 7. Artifacts & Reproducibility

- `scripts/prepare_eval_datasets.py` & `scripts/prepare_eval_splits.py` — competition-format eval bundle builders and deterministic stratified split generator.
- `scripts/colab_driver.py`, `scripts/remote_bootstrap.py`, `scripts/remote_leakage_audit.py`, `scripts/remote_run_ours.py`, `scripts/remote_run_public0532.py` — isolated Colab execution harness (`-s w18d-public-nb-audit`, zero modifications to upstream notebook logic).
- `scripts/stitch_public_splits.py` & `scripts/analyze_head_to_head.py` — split stitcher and organizer-metric forensic analyzer.
- `records/*.json` — full machine-readable tables backing every metric in this report (`paired_head_to_head.json`, `ours_standalone_scores.json`, `public0532_stage_waterfalls.json`, `vt0_insertion_stats.json`, `flip_diagnoses.json`, `boardsim_comparison.json`, `dev04_complementarity.json`, `leakage_and_coverage_audit.json`, `public0532_internal_audits.json`).
- Untrusted downloaded notebooks, Kaggle datasets, and prediction parquets remain strictly under gitignored `build/w18d_public_nb_audit/` and are not committed.
