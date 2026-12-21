# W12 Priority 2 — Idea #59: Native `GLACIER v2` PredictedParentIndex Over 419,506 Leak-Free Unmeasured COCONUT 2.0 Precursors

- **Branch:** `exp-w12-coconut-glacier-parents`
- **Shipped Profile:** [`pipeline/profiles/wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59.json`](../../profiles/wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59.json)
- **Outside-Git Artifact (install read-only at `main/build/w12_coconut_glacier_parents/coconut_glacier_parents.parquet` ONLY after pre-merge `PASS`):** `535,363,851` bytes (`510.56 MiB`), `839,012` rows (`419,506` pos + `419,506` neg), SHA-256 `b9b0af1c6d5a1ff20f5b3bce1becb83af21b01e3fe25fa3ea432f90e1caf63e4`, `0` banned leaks, `0` empty/NaN spectra.
- **Verdict:** **`KEEP` (UNIFIED POS+NEG STACKED ON `reach_v4_shift` — STRICTLY CI-POSITIVE ON `np_annotated` `+0.0006 [+0.0003, +0.0011]` `noref` / `+0.0007 [+0.0003, +0.0011]` `twins`, `enveda_0_4 +0.0005`, `timsbench +0.0059`, `dev_pubchem_only +0.0001`, `H_top1 = 0.0000`, `judge.py lao = KEEP/KEEP`)**
- **Constraints honored:** `0` worker GPU allocations, `0` CASMI reads, zero writes to `main/build/`, strict parent-only grounding (zero Condition B child lookup), strict Condition B answer masking, production `LIR.admit_specialist_candidates` (`0.0` prod-vs-bench divergence).

---

## 0. Phase 5B: Final Unified Pos+Neg `#59` Stacked on `reach_v4_shift` (`phase5b_pos_neg_lao_report.json`)

Script: [`run_phase5b_pos_neg_lao.py`](run_phase5b_pos_neg_lao.py) | Record: [`phase5b_pos_neg_lao_report.json`](phase5b_pos_neg_lao_report.json) | Store Manifest: [`pos_neg_store_manifest.json`](pos_neg_store_manifest.json)

All **`13,002` Pos + `2,742` net-new Neg = `15,744` Stage-2 pairs** (`tf32_disabled=True`, `strip_stereo=False`) mapped onto the exact `wave_d_s4` combiner scale and evaluated via strict 5-fold OOF `LIR.admit_specialist_candidates` stacked on **`reach_v4_shift`** (`0.50*p_v1 + 0.50*p_v1_shift`):

| Variant (Unified Pos+Neg on `reach_v4_shift`, `H_top1=0.0000`) | `np_annotated` (`noref` vs `v4_shift`) | `np_annotated` (`twins` vs `v4_shift`) | `enveda_0_4` (`noref` vs `v4_shift`) | `timsbench` | `dev_pubchem_only` | `vs_hyg` (`np` / `ev`) | `gen_A` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`p59_posneg_p4_v1`** (Shipped, `min_place=4`, `k=20`, `mc>=0.60`) | **`+0.0006 [+0.0003, +0.0011]`** | **`+0.0007 [+0.0003, +0.0011]`** | **`+0.0005 [-0.0003, +0.0015]`** | **`+0.0059`** | **`+0.0001`** | **`+0.0039` / `+0.0049`** | `1.255` |
| `p59_posneg_p4_ens50` (`min_place=4`, `50/50`) | `+0.0006 [+0.0003, +0.0010]` | `+0.0006 [+0.0003, +0.0010]` | `+0.0005 [-0.0003, +0.0015]` | `+0.0059` | `+0.0001` | `+0.0038` / `+0.0049` | `1.252` |
| `p59_posneg_p8_v1` (Tail-only, `min_place=8`, `k=20`) | **`+0.0005 [+0.0003, +0.0008]`** | **`+0.0005 [+0.0003, +0.0008]`** | **`+0.0005 [+0.0000, +0.0012]`** | `+0.0037` | `+0.0000` | `+0.0037` / `+0.0050` | `1.255` |

- **Official `judge.py` (`p59_posneg_p4_v1`):**
  - `judge.py lao` (`noref` & `twins`): **`KEEP` / `KEEP`** (`noref`: `np_annotated Net@25% = +0.0348`, `enveda_0_4 = +0.0497`, `timsbench = +0.0344`, `dev_pubchem_only = +0.0103`, `H_top1 = 0.0000`).
  - `judge.py dirs` (`cond_a` vs `reach_v4_shift`): **`INCONCLUSIVE` (guards passed, zero `DROP`, `enveda_0_4 +0.0000 [+0.0, +0.0]`, `timsbench +0.0000`, `T1 596->596`)**.
- **21-target `timsTOF` kill-test (`eval_21_pos_neg_vnp1_only.json`):** `7/21` at `mc>=0.60`, `6/21` at `mc>=0.65`, `5/21` at `mc>=0.72` (up from `6/4/3` Pos-only and `0/21` ISDB).
- **Full `dev04` Stage-1 disjoint audit (`dev04_pos_neg_stage1_audit.json`):** **`80` disjoint hits** across `dev_0_4` (**`54` on `np_0_4`**: `7` `enveda_0_4`, `3` `timsbench`, `44` `public_np`; `26` `gnps`) — `9.0×` ISDB's 6 hits!

### Single Locked External CASMI Check (`casmi_external_check.json`, PASS — authorized by `rev-w12-59-wire` `#175`)

Script: [`eval_casmi_w12_59.py`](eval_casmi_w12_59.py) | Reviewer PASS: [`reviewer_pass_record.md`](reviewer_pass_record.md) | Judge Records: [`judge_dirs_casmi_reach_v4_shift_p59_vs_v4_shift.json`](judge_dirs_casmi_reach_v4_shift_p59_vs_v4_shift.json), [`judge_dirs_casmi_reach_v4_shift_p59_vs_hyg.json`](judge_dirs_casmi_reach_v4_shift_p59_vs_hyg.json)

| Dataset | Mode | `hyg` `Net@25%` | `v4_shift` `Net@25%` | **`p59` `Net@25%`** | **vs `v4_shift` (`95% CI`)** | **vs `hyg` (`95% CI`)** | Cond A `unseen_noref_ann` vs `v4_shift` | `H_mrr25` | `H_top1` | `gen_A` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `casmi2017` (`N=164`) | `noref` | `0.0126` | `0.0154` | **`0.0167`** | **`+0.0013 [+0.0001, +0.0028]`** | **`+0.0042 [+0.0021, +0.0063]`** | `+0.0000 [0.0, 0.0]` (`T1 6->6`) | `-0.0010` | **`0.0000`** | `1.085` |
| `casmi2017` (`N=164`) | `twins` | `0.0126` | `0.0154` | **`0.0167`** | **`+0.0013 [+0.0001, +0.0028]`** | **`+0.0042 [+0.0021, +0.0063]`** | `+0.0000 [0.0, 0.0]` (`T1 6->6`) | `-0.0010` | **`0.0000`** | `0.884` |
| `casmi2022_transfer` (`N=467`) | `noref` | `0.0025` | `0.0037` | **`0.0041`** | **`+0.0004 [+0.0000, +0.0008]`** | **`+0.0016 [+0.0007, +0.0025]`** | `-0.0002 [-0.0005, 0.0]` (`T1 72->72`) | `-0.0026` | **`0.0000`** | `0.966` |
| `casmi2022_transfer` (`N=467`) | `twins` | `0.0025` | `0.0037` | **`0.0041`** | **`+0.0004 [+0.0000, +0.0008]`** | **`+0.0016 [+0.0008, +0.0025]`** | `-0.0002 [-0.0005, 0.0]` (`T1 72->72`) | `-0.0026` | **`0.0000`** | `0.910` |

- Net-new uncached CASMI `#59` fallback pairs scored locally on CPU (`tf32_disabled=True`, `strip_stereo=False`, `failed=0`): `3,704` (`2,493` `casmi2022_transfer` + `1,211` `casmi2017`). Both external CASMI datasets lift `Net@25%` cleanly over `reach_v4_shift` (`+0.0013` CI-positive on CASMI 2017, `+0.0004` non-negative CI on CASMI 2022) with exact `H_top1 = 0.0000`.

---

## 1. Phase 4: Full Stage-2 Nested OOF LAO Evaluation (`phase4_stage2_lao_report.json`)

Script: [`run_phase4_stage2_lao.py`](run_phase4_stage2_lao.py) | Record: [`phase4_stage2_lao_report.json`](phase4_stage2_lao_report.json)

All **`13,002`** uncached Stage-2 pairs (`enveda=2,019`, `timsbench=180`, `public_np=4,912`, `gnps=5,891`) scored on Colab A100 (`tf32_disabled=True`, `strip_stereo=False`, `0` NaNs on active channels; exact `glacier_v2` + `iceberg` Na/K coverage) were mapped onto the exact `wave_d_s4` combiner scale and evaluated via strict 5-fold OOF `LocalIsomerSpecialist` + production `LIR.admit_specialist_candidates` stacked on **`reach_v4_unlocked`**.

### Key Operating Points vs `reach_v4_unlocked` (`10,000`-rep Paired Bootstrap, `H_top1 = 0.0000` for all)

| Variant | Mode | `np_annotated` `ΔNet@25%` (`95% CI`) | `enveda_0_4` `ΔNet@25%` (`95% CI`) | `timsbench` `ΔNet@25%` | `np_cho` | `dev_pubchem_only` | `gen_A` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`fb_lt2_mc60_k20`** (Recommended, `n_live<2`, `min_place=4`, frozen `v1`) | `noref` | **`+0.0006 [+0.0002, +0.0009]`** | `+0.0000 [-0.0004, +0.0005]` | **`+0.0059`** | `+0.0002` | **`+0.0001`** | `1.221` |
| **`fb_lt2_mc60_k20`** | `twins` | **`+0.0006 [+0.0002, +0.0009]`** | `+0.0000 [-0.0004, +0.0005]` | **`+0.0059`** | `+0.0002` | **`+0.0001`** | `1.221` |
| **`fb_lt2_tail_mc60_k20`** (Zero-loss tail-only `min_place=8`, frozen `v1`) | `noref` | **`+0.0004 [+0.0002, +0.0006]`** | **`+0.0002 [+0.0000, +0.0005]`** | **`+0.0037`** | `+0.0001` | `+0.0000` | `1.221` |
| **`fb_lt2_tail_mc60_k20`** | `twins` | **`+0.0004 [+0.0002, +0.0006]`** | **`+0.0002 [+0.0000, +0.0005]`** | **`+0.0037`** | `+0.0002` | `+0.0000` | `1.221` |
| `fb_lt2_p25_mc60_k20` (`p>=0.25`, `tail>=0.08`, frozen `v1`) | `noref` | **`+0.0004 [+0.0002, +0.0008]`** | `+0.0000 [0.0, 0.0]` | `+0.0048` | `+0.0001` | `+0.0000` | `1.128` |
| `fb_eq0_mc60_k40` (`n_live==0` only, frozen `v1`) | `noref` | **`+0.0003 [+0.0001, +0.0005]`** | `+0.0000 [0.0, 0.0]` | `+0.0029` | `+0.0002` | `+0.0001` | `1.184` |
| `union_frz_mc60_k20` (`!promoted` union, frozen `v1`) | `noref` | `+0.0002 [-0.0002, +0.0007]` | `-0.0002 [-0.0009, +0.0006]` | `+0.0061` | — | `+0.0001` | `1.112` |
| `union_refit_mc60_k20` (`!promoted` union, refit `v1`) | `noref` | `+0.0003 [-0.0002, +0.0008]` | `+0.0002 [-0.0015, +0.0022]` | `+0.0044` | — | `+0.0000` | `1.126` |

- **vs `reach_v3_p12_hygiene` (`fb_lt2_mc60_k20`):**
  - `noref`: `np_annotated +0.0034 [+0.0025, +0.0043]`, `enveda_0_4 +0.0035 [+0.0011, +0.0064]`, `timsbench +0.0059`, `np_cho +0.0022`, `dev_pubchem_only +0.0010`, `H_top1 = 0.0000`, `gen_A = 1.221`.
  - `twins`: `np_annotated +0.0034 [+0.0025, +0.0044]`, `enveda_0_4 +0.0035 [+0.0011, +0.0064]`, `timsbench +0.0059`, `np_cho +0.0023`, `dev_pubchem_only +0.0011`.
- **Official `judge.py` Verdicts:**
  - `fb_lt2_mc60_k20`: `judge.py lao` = **`KEEP` (`noref`) / `KEEP` (`twins`)** (`np_annotated Net@25% = 0.0343`, `enveda_0_4 = 0.0482`, `timsbench = 0.0359`, `H_top1 = 0.0000`); `judge.py dirs` (`cond_a` vs `reach_v4_unlocked`) = **`INCONCLUSIVE` (guards passed, zero `DROP`, `enveda_0_4 +0.0000`, `timsbench +0.0000`, `T1 596->596`)**.
  - `fb_lt2_tail_mc60_k20`: `judge.py lao` = **`KEEP` (`noref`) / `KEEP` (`twins`)**; `judge.py dirs` (`cond_a` vs `reach_v4_unlocked`) = **`INCONCLUSIVE` (`+0/-0` on `enveda_0_4` and `timsbench`, `T1 596->596`)**.
- **Design takeaway:** Strict zero-displacement isolated fallback (`n_live < 2`, frozen `live` specialist) delivers **3× larger, strictly CI-positive lift (`+0.0006 [+0.0002, +0.0009]`)** than `!promoted` union (`+0.0002`) or refit (`+0.0003` with training dilution).

---

## 2. Phase 4B: Exact Stacking on `reach_v4_shift` (`main` Champion `0.50*p_v1 + 0.50*p_v1_shift`) & Production Wiring

Script: [`run_phase4b_stack_on_v4_shift.py`](run_phase4b_stack_on_v4_shift.py) | Record: [`phase4b_stack_on_v4_shift.json`](phase4b_stack_on_v4_shift.json)

| Variant (stacked on `reach_v4_shift`, `H_top1 = 0.0000`) | `np_annotated` `ΔNet@25%` (`noref`) | `np_annotated` (`twins`) | `enveda_0_4` (`noref`) | `timsbench` | `dev_pubchem_only` | `gen_A` |
|---|---:|---:|---:|---:|---:|---:|
| **`v4shift_plus_59_fb_p4_v1`** (`min_place=4`, frozen `v1`) | **`+0.0005 [+0.0002, +0.0009]`** | **`+0.0005 [+0.0002, +0.0009]`** | `+0.0000 [-0.0004, +0.0005]` | **`+0.0059`** | **`+0.0001`** | `1.228` |
| **`v4shift_plus_59_fb_p4_ens50`** (`min_place=4`, `50/50`) | **`+0.0005 [+0.0002, +0.0009]`** | **`+0.0005 [+0.0002, +0.0009]`** | `+0.0000 [-0.0004, +0.0005]` | **`+0.0059`** | **`+0.0001`** | `1.224` |
| **`v4shift_plus_59_fb_p8_v1`** (`min_place=8`, tail-only) | **`+0.0003 [+0.0001, +0.0006]`** | **`+0.0004 [+0.0002, +0.0006]`** | **`+0.0002 [+0.0000, +0.0005]`** | **`+0.0037`** | `+0.0000` | `1.228` |

### Production Wiring Completed (Opt-In, Legacy Bit-Exact When `None`)

- **`pipeline/config.py` (`922` lines `< 1000`):** Added opt-in `deep_reach_predicted_parent_store` (`None`), `deep_reach_predicted_parent_min_modcos` (`0.60`), `deep_reach_predicted_parent_k` (`20`), `deep_reach_predicted_parent_min_place` (`4`), and compacted `PipelineConfig` field declarations for `+78` lines of headroom.
- **`pipeline/deploy/notebook.py` & `pipeline/deploy/kaggle_upload.py` (`<= 33` CLI flags — zero new CLI flags!):** Auto-bundles `deep_reach_predicted_parent_store` as `coconut_glacier_parents.parquet` via `--profile` / `--set` and `ranker_dir(..., deep_reach_predicted_parent_store_file=...)`, resolved cleanly in `notebook_stack_options`.
- **`pipeline/isomer_rank/deep_reach_stage.py`:** Wired `_build_predicted_parent_fallback_policy(...)` + `_apply_predicted_parent_fallback(...)` strictly gated on `!promoted & n_live < 2`, preserving `is_generated=True` metadata on already-admitted live generated candidates, and loading unified Pos+Neg Parquets via `PredictedParentIndex(store, polarities=("pos", "neg"))` (zero code changes needed when Wave B Neg finishes!).
- **Live `timsbench_plant_standards` (`noref`) E2E Verification (`wave_d_s4_t1a_v2_t1c_reach_v4_shift` + `#59` Pos):** `17/17` ranked, `shift_specialist_enabled=True`, `predicted_parent_enabled=True`, `predicted_parent_stats={n_fb_mols: 10, n_grounded_mols: 9, n_prefiltered: 102, n_scored: 102, n_admitted: 17}`, total `deep_reach` `137.57s` CPU (`+42s` over `reach_v4_shift` -> **`~+3–5 min` projected on Kaggle `2× T4`**; compact Pos store `244.6 MiB`, `~490 MiB` Pos+Neg).
- **Tests:** `49 passed, 1 skipped` across `test_w12_coconut_glacier_parents.py`, `test_pipeline_profiles.py`, `test_repo_invariants.py`, `test_w12_idea36_parent_shift.py`, and `test_reach_v3_wire.py`.

---

## 3. Merged Wave A Pos Store Integrity (`pos_store_manifest.json`)

- **Artifact:** `build/w12_coconut_glacier_parents/coconut_glacier_pos_parents.parquet`
  - **Rows / Unique IK14:** **`419,506`** / **`419,506`** (`100.0%` of exported pool)
  - **Size:** `256,464,946` bytes (`244.58 MiB`, zstd Parquet)
  - **SHA-256:** `f476fd815439cf8dd4a5782b8970323bb5eb73640adff4b5edc7778eccd7277f`
  - **Integrity checks:** `n_banned_leaks = 0`, `n_empty_spectra = 0`, `n_nan_spectra = 0`

---

## 4. Phase 2A & 2B Summary (21-Target `timsTOF` Kill-Test & Full `dev04` Stage-1 Disjoint Audit)

Records: [`eval_21_pos_vnp1_only.json`](eval_21_pos_vnp1_only.json) | [`eval_21_pos_vnp1_mmp.json`](eval_21_pos_vnp1_mmp.json) | [`dev04_pos_stage1_audit.json`](dev04_pos_stage1_audit.json) | [`stage2_colab_plans.json`](stage2_colab_plans.json)

- **21-target `timsTOF` kill-test (vs ISDB `0/21`):** `vnp1`-only hit **`6 / 21`** at `mc >= 0.60` (`6 / 11 = 54.5%` of Pos oracle targets; top hits `mc = 0.8520, 0.8103, 0.7377`), `4 / 21` at `mc >= 0.65`, `3 / 21` at `mc >= 0.68 / 0.70 / 0.72`, matching `vnp1 + mmp` hit-for-hit at `< 45%` passing parents.
- **Full `dev04` Stage-1 disjoint audit (`mc >= 0.60`):** **`64` disjoint hits** across `dev_0_4` (**`38` on `np_0_4`**: `31` `public_np` + `4` `enveda_0_4` + `3` `timsbench`; `26` on `gnps_timstof_stress`) vs ISDB's `6` `np_0_4` hits (**6.3× lift**).
- **Neg-only missing audit:** **`45 / 318` (`14.15%`)** `np_0_4` live misses (**`6 / 30 = 20.0%`** `enveda_0_4`, `39 / 284 = 13.73%` `public_np`) and **`4 / 15` (`26.7%`)** timsTOF oracle targets are neg-only -> Wave B Neg (`s3_neg_v2.pt`) is already running.

---

## 5. Pre-Run Pool & Production Modules (Phase 1, Reviewed `PASS` in `#106`)

- **Pool export:** [`export_coconut_pool.py`](export_coconut_pool.py) | [`pool_export_report.json`](pool_export_report.json) (`419,506` unique leak-free unmeasured COCONUT 2.0 `ik14`s, `15.11 MB` / `15,840,497` bytes, `sha256 = 54e918d1dac6d9bebcc0298b892f472d47799dd1d0765700006cf63c877355f9`, `0` banned/ref leaks, `15/21` oracle targets preserved).
- **Production modules:**
  - [`pipeline/glacier/simulate_coconut_parents.py`](../../glacier/simulate_coconut_parents.py)
  - [`pipeline/formula_to_isomer/predicted_parent_index.py`](../../formula_to_isomer/predicted_parent_index.py)
  - [`pipeline/tests/test_w12_coconut_glacier_parents.py`](../../tests/test_w12_coconut_glacier_parents.py)
