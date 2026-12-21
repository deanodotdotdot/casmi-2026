# Wave 12 — Idea #36 Live Parent GLACIER v2 Double-Differential Shift + Pure-NumPy `v1_shift` Specialist Ensemble

- **Branch:** `exp-w12-idea36-parent-shift`
- **Track:** Track 2 (Novel Candidate Reranking & Live Parent Spectral Shift)
- **Profile:** [`pipeline/profiles/wave_d_s4_t1a_v2_t1c_reach_v4_shift.json`](../../profiles/wave_d_s4_t1a_v2_t1c_reach_v4_shift.json)
- **Baselines:**
  1. Newly-merged `wave_d_s4_t1a_v2_t1c_reach_v4_unlocked` (`2afe4575`, shipped `t1_plus_tail_v1`)
  2. `wave_d_s4_t1a_v2_t1c_reach_v3_p12_hygiene` (`#51a`-filtered `reach_v3_p12_hygiene`)
- **Compute:** `0.0` GPU CUs (100% CPU, `<= 7` cores under `nice -n 10`, `OMP_NUM_THREADS=1`), `0` CASMI files read, `0` writes to `main/build/`.
- **Verdict:** **`KEEP` (`CI-Positive Bundling` under 4 December 2026 ruling)** — strictly CI-positive over `reach_v4_unlocked` on BOTH `np_annotated` AND `enveda_0_4` in BOTH `noref` AND `twins`, with **`timsbench +0.0000 [0.0, 0.0]` exact** and **`H_top1 = 0.0000` exact**; ready for fresh independent pre-CASMI & pre-merge review.

---

## 1. Diagnosis of `v1_shift` vs `reach_v4_unlocked` & 50/50 Specialist Ensemble (`bench_01_diagnose_and_ensemble.json`)

- **Why standalone `v1_shift_only` dropped `-0.0015` (`0/1`) on `timsbench`:**
  - Direct molecule-level audit (`bench_01_diagnose_and_ensemble.py`) isolated the single affected TIMS-Bench query: `ev-d2220b60ee7a63d7` (truth hit `VABYUUZNAVQNPG`, `p_v1 = 0.4681 -> p_v1_shift = 0.4940`, `dd_composite = 0.0`). Because `VABYUUZNAVQNPG` lacked `#36` shift features while a rival gained a positive `dd_composite`, standalone `v1_shift_only` pushed `VABYUUZNAVQNPG` from Condition-B place `5 -> 10` (`timsbench -0.0015`).
- **50/50 ensemble `ens_a50` (`0.50 * p_v1 + 0.50 * p_v1_shift`, strict 5-fold OOF via production `LIR.admit_specialist_candidates`):**
  - Eliminates the `timsbench` regression completely (`+0.0000 [0.0, 0.0]` exact in BOTH `noref` and `twins`) while achieving **strictly CI-positive** gains over `reach_v4_unlocked` on BOTH `np_annotated` AND `enveda_0_4` in BOTH `noref` AND `twins`!

| Variant | Mode | vs `reach_v3_p12_hygiene` (`np_annotated` / `enveda_0_4` / `timsbench`) | vs `reach_v4_unlocked` (`np_annotated` / `enveda_0_4` / `timsbench`) | `np_cho` vs hyg | `dev_pubchem_only` vs hyg | `H_top1` | `gen_A` |
|---|---|---|---|---|---|---:|---:|
| `reach_v4_unlocked` (`alpha=0.0`) | `noref` | `+0.0028 [+0.0020, +0.0037]` / `+0.0035 [+0.0011, +0.0063]` / `+0.0000` | `+0.0000` / `+0.0000` / `+0.0000` | `+0.0020` | `+0.0009` | `0.0000` | `1.088` |
| `ens_a35` (`alpha=0.35`) | `noref` | `+0.0031 [+0.0022, +0.0040]` / `+0.0039 [+0.0016, +0.0068]` / `+0.0000` | `+0.0003 [+0.0001, +0.0005]` / `+0.0005 [+0.0001, +0.0010]` / `+0.0000` | `+0.0024` | `+0.0011` | `0.0000` | `1.104` |
| **`ens_a50` (`alpha=0.50`, shipped)** | **`noref`** | **`+0.0032 [+0.0023, +0.0041]` / `+0.0042 [+0.0018, +0.0071]` / `+0.0000`** | **`+0.0004 [+0.0001, +0.0007]` / `+0.0007 [+0.0001, +0.0015]` / `+0.0000`** | **`+0.0025`** | **`+0.0011`** | **`0.0000`** | **`1.110`** |
| **`ens_a50` (`alpha=0.50`, shipped)** | **`twins`** | **`+0.0032 [+0.0023, +0.0041]` / `+0.0040 [+0.0016, +0.0069]` / `+0.0000`** | **`+0.0003 [+0.0001, +0.0006]` / `+0.0005 [+0.0001, +0.0012]` / `+0.0000`** | **`+0.0025`** | **`+0.0013`** | **`0.0000`** | **`0.804`** |
| `ens_a65` (`alpha=0.65`) | `noref` | `+0.0031 [+0.0023, +0.0041]` / `+0.0043 [+0.0019, +0.0073]` / `-0.0015` | `+0.0003 [-0.0001, +0.0007]` / `+0.0009 [+0.0001, +0.0019]` / `-0.0015` | `+0.0025` | `+0.0011` | `0.0000` | `1.117` |
| `v1_shift_only` (`alpha=1.0`) | `noref` | `+0.0033 [+0.0024, +0.0043]` / `+0.0055 [+0.0028, +0.0087]` / `-0.0015` | `+0.0005 [-0.0001, +0.0011]` / `+0.0020 [+0.0007, +0.0036]` / `-0.0015` | `+0.0025` | `+0.0011` | `0.0000` | `1.130` |

---

## 2. Official `judge.py` Records (`bench_02_fit_and_judge.json`)

- **`judge_lao_reach_v4_shift_ens50_noref_dev04.json`: `KEEP`** (`np_annotated Net@25% = +0.0342 [+0.0315, +0.0369]` `+548/-35`, `enveda_0_4 = +0.0489 [+0.0418, +0.0564]` `+119/-1`, `timsbench = +0.0300 [+0.0166, +0.0438]` `+10/-0`, `dev_pubchem_only = +0.0102 [+0.0080, +0.0126]`, `H_top1 = 0.0000`).
- **`judge_lao_reach_v4_shift_ens50_twins_dev04.json`: `KEEP`** (`np_annotated Net@25% = +0.0344`, `enveda_0_4 = +0.0489`, `timsbench = +0.0300`, `H_top1 = 0.0000`).
- **`judge_dirs_reach_v4_shift_ens50_condA_vs_v4_dev04.json`: `INCONCLUSIVE`** (guards passed, zero `DROP`, `np_0_4 noref +0.0000 [-0.0001, +0.0001]`, `enveda_0_4 noref +0.0002 [+0.0000, +0.0007]` `+1/-0`, `timsbench +0.0000`, `T1 596->596`).
- **`judge_dirs_reach_v4_shift_ens50_condA_vs_hyg_dev04.json`: `INCONCLUSIVE`** (guards passed, zero `DROP`).

---

## 3. Production Wiring, Pure-NumPy Specialist Artifact & Live End-to-End Verification

- **Production modules (zero imports from `pipeline.results.*` or `legacy-pipeline/`):**
  - [`pipeline/isomer_rank/parent_shift.py`](../../isomer_rank/parent_shift.py): pure-NumPy `#36` double-differential + SIMILE Laplacian shift features + batched live `GLACIER v2` e35 simulation (`simulate_shift_spectra` / `attach_live_shift_features`). Verified **`0.000e+00`** `max_abs_diff` across all `4,270` Enveda `noref` candidate rows against `run_part2_double_diff_shift.py`.
  - [`pipeline/isomer_rank/local_isomer_reranker.py`](../../isomer_rank/local_isomer_reranker.py): registered `FEATURE_SCHEMA_V1_SHIFT = "v1_shift"` (`50` features, all `8` `dd_*` features strictly monotone `+1`).
  - [`pipeline/config.py`](../../config.py) & [`pipeline/deploy/notebook.py`](../../deploy/notebook.py): opt-in `deep_reach_shift_specialist_dir` (`None` default -> 100% legacy bit-exact) and `deep_reach_shift_blend_weight` (`None` default -> `0.5` when enabled).
  - [`pipeline/isomer_rank/deep_reach_stage.py`](../../isomer_rank/deep_reach_stage.py): loads `v1_shift` specialist, batch-computes live `#36` shift features once per run reusing `pidx.smiles` and `s3_arm3_v2.pt` / `s3_neg_v2.pt`, and ensembles `(1 - alpha) * p_v1 + alpha * p_v1_shift` before `LIR.admit_specialist_candidates`.
- **Outside-git artifact to install read-only in `main/build/track2_w12_idea36_parent_shift/production_specialist_v1_shift/` ONLY after pre-merge `PASS`:**
  - Source in worktree: `build/track2_w12_idea36_parent_shift/production_specialist_v1_shift/` (`0` `.joblib` files — pure-NumPy JSON only; `max |dp| vs sklearn = 0.000e+00`, `all_monotone_pos_ge_zero = True`, `hgbr_monotonic_cst_verified = True`, `dd_composite_vs_pool_second` logit weight `= +0.4062`):
    - `monotone_hgbr.json`: `120,292` bytes, SHA-256 `9dc5239c2aef8de18dbd17137f53d2c25628fc4eb836bf714649d2460df2dae0`
    - `monotone_logistic.json`: `6,713` bytes, SHA-256 `9eebde8df41f51133af41bf5b664c8aa3dc4d8c1e1a58b297ee4b806c6c8b8a6`
    - `specialist.record.json`: provenance & SHA-256 manifest
- **End-to-end live `timsbench_plant_standards` verification (`wave_d_s4_t1a_v2_t1c_reach_v4_shift`, `noref`):**
  - Completed cleanly (`17/17` ranked, `0` fallbacks, `strip_stereo=False` intact across `ens4` + `FLARE v1/v2`).
  - `shift_specialist_enabled = True`, `shift_blend_weight = 0.5`, `shift_stats = {"n_total": 308, "n_nonzero": 30, "n_needed_sims": 54}`, `e180_parents_excluded = 180,650`, `n_admitted = 20` (`mean 1.1765/mol`), `95.56s` total deep-reach stage on CPU (`< +1.5 min` projected on Kaggle `2× T4` GPU across 1,000 test molecules).

---

## 4. Single Locked External CASMI Check (`casmi_external_check.json`, `0.0 CU`)

Authorized after fresh read-only independent pre-CASMI & pre-merge review ([`reviewer_pass_record.md`](reviewer_pass_record.md), `rev-w12-idea36`, commit `fc811393`, board `#148`, **`Verdict: PASS`**). Executed ONCE via `eval_casmi_w12_idea36.py --casmi-locked --reviewer-pass-record pipeline/results/track2_w12_idea36_parent_shift/reviewer_pass_record.md` (zero fitting/tuning on CASMI; `1,938` missing CASMI SMILES simulated in `36.3s` on 6 CPU workers).

| Dataset | Mode | N | `hyg` `Net@25%` | `v4` `Net@25%` | `v4_shift` `Net@25%` | `ΔNet@25%` vs `v4` (95% CI, `+/-`) | `ΔNet@25%` vs `hyg` (95% CI, `+/-`) | `H_mrr25` | `H_top1` | `mean_gen_in_top25` |
|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|
| `casmi2022_transfer` | `noref` | 467 | `0.0025` | `0.0035` | **`0.0037`** | `+0.0002 [-0.0002, +0.0007]` (`+10/-12`) | **`+0.0012 [+0.0005, +0.0021]`** (`+28/-27`) | `-0.0025` | **`0.0000`** | `0.715` |
| `casmi2022_transfer` | `twins` | 467 | `0.0025` | `0.0035` | **`0.0037`** | `+0.0002 [-0.0002, +0.0007]` (`+10/-12`) | **`+0.0012 [+0.0005, +0.0021]`** (`+28/-26`) | `-0.0024` | **`0.0000`** | `0.668` |
| `casmi2017` | `noref` | 164 | `0.0126` | `0.0142` | **`0.0154`** | **`+0.0012 [+0.0000, +0.0025]`** (`+9/-5`) | **`+0.0028 [+0.0012, +0.0046]`** (`+18/-8`) | `-0.0008` | **`0.0000`** | `0.860` |
| `casmi2017` | `twins` | 164 | `0.0126` | `0.0142` | **`0.0154`** | **`+0.0012 [+0.0000, +0.0025]`** (`+9/-5`) | **`+0.0028 [+0.0012, +0.0046]`** (`+18/-7`) | `-0.0008` | **`0.0000`** | `0.713` |

- **Official `judge.py dirs --casmi-locked` (`judge_dirs_casmi_reach_v4_shift_vs_{v4,hyg}.json`):**
  - `casmi2022_transfer` `unseen_noref_annotated (key172, N=171)` vs `v4`: `0.5552 -> 0.5548` (`-0.0004 [-0.0010, -0.0000]`, `top1 72->72`, `hit25 0.9123->0.9123`).
  - `casmi2017` `unseen_noref_annotated (N=16)` vs `v4` & `hyg`: **`0.5578 -> 0.5578` (`+0.0000 [0.0, 0.0]`, `top1 6->6`, `hit25 0.8750->0.8750`)**.

