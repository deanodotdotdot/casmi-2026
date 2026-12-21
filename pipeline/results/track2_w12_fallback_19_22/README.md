# Wave 12 — Isolated-Fallback `#22` (Formula Rescue) vs `#19` (MMP v2) Stacked on `reach_v4_shift_p59`

- **Branch:** `exp-w12-fallback-19-22` (merged with `main` `0d7e91db`)
- **Track:** Track 2 (Isolated-Fallback Formula Rescue & Novel-Candidate Reach)
- **Shipped Profile:** [`pipeline/profiles/wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb.json`](../../profiles/wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb.json)
- **Baselines:**
  1. `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59` (`0d7e91db`: Reach v4 Shift + `#59` 839k GLACIER v2 COCONUT Pos+Neg)
  2. `wave_d_s4_t1a_v2_t1c_reach_v4_shift` (`4afdcda6`: Reach v4 Unlocked + `#36` live parent GLACIER v2 shift 50/50 ensemble)
- **Compute:** `#22` `2,903` pairs scored locally on CPU (`0` CU, `1,032.7s`, `tf32_disabled=True`, `strip_stereo=False`, `0` failed); `#19` `25,475` pairs scored by coordinator on Colab T4 (`tf32_disabled=True`, `strip_stereo=False`, `0` failed, SHA-256 `3bd869e19927...`). `0` worker GPUs, `0` CASMI files read, `0` writes to `main/build/`.
- **Verdict:**
  - **`#22` (`formula_rescue_gen`, `rescue22_tot_lt2_p4_tiered`): `KEEP` (`CI-Positive Bundling`, ZERO LOSSES `+4/-0` on `np_annotated` stacked on BOTH `reach_v4_shift` and `reach_v4_shift_p59`, ZERO external files, `< +2 min` Kaggle `2× T4` runtime).**
  - **`#19` (`mmp_edit` v2): `DROP`** (`+0.0001 [-0.0001, +0.0003]`, `+3/-8` more worse than better on `reach_v4_shift_p59`, `enveda_0_4 -0.0000`, `25,475` pairs + `4.3 MB` external JSON). `pipeline/formula_to_isomer/mmp_edit_gen.py` reverted cleanly to `main`.

---

## 1. Strict Zero-Displacement Isolated-Fallback Evaluation (`step4_full_eval_report.json`)

All runs enforce `#51a` `e180`-parent exclusion (`180,650` synthetic keys excluded from `RefParentIndex`), strict Condition-B answer masking (`0` leaks verified by `rev-w12-fb19-22` `#179`), frozen OOF `live` `v1` specialist scoring (zero refit dilution), production `LIR.admit_specialist_candidates` (`0.0` prod-vs-bench divergence), `tier1_prob=None` on fallback candidates (`H_top1 = 0.0000` exact), and 10,000-rep paired bootstrap (`seed = 2026`).

### Stacked on `reach_v4_shift_p59` (`0d7e91db`, current `main` champion)

| Variant (`!promoted`, frozen `v1`) | Mode | `np_annotated` `ΔNet@25%` [95% CI] (`+`/`-`) | `enveda_0_4` | `timsbench` | `np_cho` | `dev_pubchem_only` | `dev_0_4` | `H_top1` | `gen_A` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`#22` `tot_lt2_p4_tiered` (Shipped)** | **`noref`** | **`+0.0003 [0.0000, +0.0005]` (`+4/-0`)** | **`+0.0004`** | **`+0.0000`** | **`+0.0002`** | **`+0.0021`** | **`+0.0007`** | **`0.0000`** | **`1.288`** |
| **`#22` `tot_lt2_p4_tiered` (Shipped)** | **`twins`** | **`+0.0003 [0.0000, +0.0005]` (`+4/-0`)** | **`+0.0004`** | **`+0.0000`** | **`+0.0002`** | **`+0.0021`** | **`+0.0007`** | **`0.0000`** | **`0.961`** |
| `#22` `main_lt2_p4_tiered` | `noref` | `+0.0002 [0.0000, +0.0005]` (`+5/-2`) | `+0.0004` | `+0.0000` | `+0.0002` | `+0.0028` | `+0.0009` | `0.0000` | `1.303` |
| `#22` `tot_lt2_p8_tail` | `noref` | `+0.0001 [0.0000, +0.0002]` (`+4/-0`) | `+0.0002` | `+0.0000` | `+0.0001` | `+0.0010` | `+0.0003` | `0.0000` | `1.288` |
| `#19` `tot_lt2_p4_tiered` (`DROP`) | `noref` | `+0.0001 [-0.0001, +0.0003]` (`+3/-8`) | `-0.0000` | `+0.0000` | `-0.0000` | `+0.0006` | `+0.0002` | `0.0000` | `1.328` |
| `#19+#22` `tot_lt2_p4_tiered` (`DROP`) | `noref` | `+0.0004 [0.0000, +0.0008]` (`+6/-8`) | `+0.0007` | `+0.0000` | `+0.0002` | `+0.0025` | `+0.0009` | `0.0000` | `1.335` |

### Stacked on `reach_v4_shift` (`4afdcda6`, confirming 100% additivity with `#59`)

- **`#22` `tot_lt2_p4_tiered`:** **`np_annotated +0.0003 [+0.0001, +0.0005]` (`+4/-0` ZERO LOSSES in BOTH `noref` & `twins`)**, `enveda_0_4 +0.0004 (+1/-0)`, `timsbench +0.0000`, `np_cho +0.0002 (+2/-0)`, `dev_pubchem_only +0.0021 [+0.0012, +0.0032]`, `dev_0_4 +0.0008 [+0.0005, +0.0010]`, `H_top1 = 0.0000`.
- Why `#22` is 100% additive with `#59`: `#59` searches top-2 formulas against unmeasured COCONUT predicted parents, whereas `#22` rescues rank 3–8 and `parent_delta` formulas missed by top-2 formula selection.

### Official `judge.py` Records (`on_p59__rescue22_tot_lt2_p4_tiered`, apples-to-apples `--base-a-dir`)

- **`judge_lao_on_p59__rescue22_tot_lt2_p4_tiered_noref_dev04.json`: `KEEP`** (`np_annotated Net@25% = +0.0350`, `enveda_0_4 = +0.0498`, `timsbench = +0.0344`, `dev_pubchem_only = +0.0124`, `dev_0_4 = +0.0194`, `H_top1 = 0.0000`).
- **`judge_lao_on_p59__rescue22_tot_lt2_p4_tiered_twins_dev04.json`: `KEEP`** (`np_annotated Net@25% = +0.0353`, `enveda_0_4 = +0.0498`, `timsbench = +0.0344`, `dev_pubchem_only = +0.0127`, `dev_0_4 = +0.0196`, `H_top1 = 0.0000`).
- **`judge_dirs_on_p59__rescue22_tot_lt2_p4_tiered_condA_vs_v4shift_dev04.json` (Cond A vs `reach_v4_shift_p59`): `INCONCLUSIVE`** (guards passed, zero `DROP`, **`+0/-0` across all 1,029 NP molecules** in BOTH `noref` and `twins`, `T1 596->596` noref / `726->726` twins, `enveda_0_4 +0.0000`, `timsbench +0.0000`, `dev_pubchem_only +0.0000`).

---

## 2. Production Wiring, Kaggle Zero-Artifact Simplicity & Live E2E Verification

- **Production modules (zero imports from `pipeline.results.*` or `legacy-pipeline/`, zero new external files):**
  - [`pipeline/formula_to_isomer/formula_rescue_gen.py`](../../formula_to_isomer/formula_rescue_gen.py): leak-free parent-grounded formula rescue (`MODE_BOTH` = `parent_delta` + `rank_window` 3..8, `prior = 0.0`).
  - [`pipeline/config.py`](../../config.py) (`929` lines `< 1,000`) & [`pipeline/deploy/notebook.py`](../../deploy/notebook.py): opt-in `deep_reach_formula_rescue` (`False` default -> 100% legacy bit-exact), `deep_reach_formula_rescue_min_modcos` (`0.68`), `deep_reach_formula_rescue_cap` (`16`), `deep_reach_formula_rescue_min_place` (`4`). **Zero changes to `kaggle_upload.py` (`<= 33` CLI flags untouched, zero new dataset artifacts).**
  - [`pipeline/isomer_rank/deep_reach_stage.py`](../../isomer_rank/deep_reach_stage.py): `_apply_formula_rescue_fallback` runs strictly after live Reach + `#59` on `!promoted & n_live_admitted < 2`, reuses existing `#51a`-filtered `RefParentIndex` + `Index` + v1 `coconut_mmp_lib.json`, enforces `tier1_prob=None` (`H_top1=0.0000`), and preserves `is_generated=True` metadata on already-admitted live/`#59` candidates.
  - [`pipeline/profiles/wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb.json`](../../profiles/wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb.json): shipped profile (`reach_v4_shift_p59` + `deep_reach_formula_rescue=true`).
- **Live `timsbench_plant_standards` (`noref`) E2E verification (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb`):**
  - Completed cleanly (`17/17` ranked, `0` fallbacks, `strip_stereo=False` intact, `e180_parents_excluded=180,650`).
  - `shift_specialist_enabled=True`, `predicted_parent_enabled=True` (`n_fb_mols=10, n_admitted=17`), `formula_rescue_enabled=True` (`n_fb_mols=4, n_raw_candidates=0, n_admitted=0`, exact match to benchmark).
  - Projected Kaggle `2× T4` runtime overhead: **`< +2 min`** (`2,903` uncached pairs across `3,370` dev04 molecules = `0.86 pairs/mol`).
- **Tests:** `47 passed, 1 skipped` (`test_w12_fallback_19_22.py`, `test_reach_v3_wire.py`, `test_w9g_metasci_wire.py`, `test_pipeline_profiles.py`, `test_repo_invariants.py`).

---

## 3. Single Locked External CASMI Check (`casmi_external_check.json`, `0.0 CU`)

Authorized after fresh read-only independent pre-CASMI & pre-merge review ([`reviewer_pass_record.md`](reviewer_pass_record.md), `rev-w12-fb19-22`, commit `8df86794`, board `#192`, **`Verdict: PASS`**). Executed ONCE via `eval_casmi_w12_fb22.py --casmi-locked --reviewer-pass-record pipeline/results/track2_w12_fallback_19_22/reviewer_pass_record.md` (`63` net-new CASMI `#22` pairs scored locally on CPU: `62` `casmi2022_transfer`, `1` `casmi2017`, `0` failed, `0` unsimulable, `strip_stereo=False`).

| Dataset | Mode | N | `hyg` `Net@25%` | `p59` `Net@25%` | `p59_fb` `Net@25%` | `ΔNet@25%` vs `p59` (95% CI, `+/-`) | `ΔNet@25%` vs `hyg` (95% CI) | `H_mrr25` | `H_top1` | `mean_gen_in_top25` |
|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|
| `casmi2022_transfer` | `noref` | 467 | `0.0025` | `0.0041` | **`0.0041`** | **`+0.0000 [0.0, 0.0]` (`+0/-0`)** | **`+0.0016 [+0.0007, +0.0025]`** | `-0.0026` | **`0.0000`** | `0.968` |
| `casmi2022_transfer` | `twins` | 467 | `0.0025` | `0.0041` | **`0.0041`** | **`+0.0000 [0.0, 0.0]` (`+0/-0`)** | **`+0.0016 [+0.0008, +0.0025]`** | `-0.0026` | **`0.0000`** | `0.912` |
| `casmi2017` | `noref` | 164 | `0.0126` | `0.0167` | **`0.0167`** | **`+0.0000 [0.0, 0.0]` (`+0/-0`)** | **`+0.0042 [+0.0021, +0.0063]`** | `-0.0010` | **`0.0000`** | `1.085` |
| `casmi2017` | `twins` | 164 | `0.0126` | `0.0167` | **`0.0167`** | **`+0.0000 [0.0, 0.0]` (`+0/-0`)** | **`+0.0042 [+0.0021, +0.0063]`** | `-0.0010` | **`0.0000`** | `0.884` |

- **Official `judge.py dirs --casmi-locked` (`judge_dirs_casmi_reach_v4_shift_p59_fb_vs_{v4_shift_p59,hyg}.json`):**
  - `casmi2022_transfer` `unseen_noref_annotated (key172, N=171)` vs `p59`: **`0.5546 -> 0.5546` (`+0.0000 [0.0, 0.0]`, `+0/-0`, `T1 72->72`)** in both `noref` & `twins`.
  - `casmi2017` `unseen_noref_annotated (N=16)` vs `p59` & `hyg`: **`0.5578 -> 0.5578` (`+0.0000 [0.0, 0.0]`, `+0/-0`, `T1 6->6`)** in both `noref` & `twins`.
- **Outside-git artifacts required in `main/build/`:** **NONE** (`0` files). Ready for merge to `main`.
