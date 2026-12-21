# Wave 13 Track 2 — Strict 5-Fold Nested OOF Tier-1/2/3 Threshold Calibration (`wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal`)

- **Branch:** `exp-t2-reach-v4-tier-calib`
- **Track:** Track 2 (Novel Candidate Admission & Tiered Placement Calibration)
- **Shipped Opt-In Profile:** [`pipeline/profiles/wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal.json`](../../profiles/wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal.json)
- **Baseline:** `wave_d_s4_t1a_v2_t1c_reach_v4_shift` (`0.50 * p_v1 + 0.50 * p_v1_shift`, `#51a` e180-filtered, `tier1=0.96/2.5, tier2=0.90/1.5, tier3=0.70`) + additive `#59` / `#22` isolated fallbacks (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb`)
- **Compute:** `0.0 CU` (100% local CPU under `nice -n 10`, `OMP_NUM_THREADS=1`, 4 workers), **`+0 min` Kaggle runtime**, **`0` new external files**, **`0` CASMI files read**, **`0` writes to `main/build/`**
- **Verdict:** **`KEEP` (`CI-Positive Bundling` under 4 December 2026 ruling)** — unanimous **5/5 outer-fold nested OOF** selection of `tier1_p82_m15_t2p70_m10` (`tier1=0.82/1.5, tier2=0.70/1.0, tier3=0.60`), official `judge.py lao --baseline-lao` **`KEEP`** in BOTH `noref` and `twins`, **`H_top1 = 0.0000` exact** (`0` Condition-A Tier-1 promotions across all `3,370` `dev_0_4` molecules in both modes), ready for fresh independent read-only review + single locked external CASMI check.

---

## 1. Key Findings & Exact Baseline Reproduction (`nested_oof_tier_calib_report.json`)

1. **Exact Production Parity (`0.0` prod-vs-bench divergence):**
   - Rebuilt strict 5-fold OOF `v1` and `v1_shift` specialists (`#51a` e180-filtered) and evaluated the exact `0.50 * p_v1 + 0.50 * p_v1_shift` ensemble through production `LIR.admit_specialist_candidates` (`tier1_require_multi_parent=True`, `protect_library_hits=True`, `!promoted` Tier-1 gate).
   - Reproduced shipped `reach_v4_shift` bit-for-bit: `np_annotated Net@25% = 0.0342` (`noref`) / `0.0344` (`twins`), `enveda_0_4 = 0.0492`, `timsbench = 0.0300`, `dev_pubchem_only = 0.0102`, `H_top1 = 0.0000`, `mean_gen_in_top25 = 1.110` (`noref`) / `0.804` (`twins`).
2. **Why Strict Ensemble Validation Mattered vs PG-06 (`p_v1`-only):**
   - On PG-06's `p_v1`-only sweep, `tier1_p80_m15` (`0.80/1.5/0.75/1.5/0.65`) had `H_top1 = 0.0000`.
   - On the actual shipped `0.50 * p_v1 + 0.50 * p_v1_shift` ensemble, `tier1_p80_m15` triggers **`1` Condition-A Tier-1 promotion** (`H_top1 = -0.0010` on `np_annotated`, `-0.0003` on `dev_0_4` in `noref`).
   - Raising `tier1_prob` slightly to `0.82` while calibrating Tier-2/3 (`tier1=0.82/1.5, tier2=0.70/1.0, tier3=0.60`, named `tier1_p82_m15_t2p70_m10`) eliminates that Condition-A flip completely (`0` Condition-A Tier-1 promotions across all `3,370` `dev_0_4` molecules in BOTH `noref` and `twins`) while delivering **>1.5× larger gains** (`+0.0064` NP, `+0.0134` Enveda).
3. **Unanimous 5/5 Outer-Fold Nested OOF Selection (`strict_zero_flip_all`):**
   - On every outer fold `f in {0, 1, 2, 3, 4}`, selecting strictly on inner folds `folds != f` subject to hard zero-flip safety (`H_top1 == 0.0000` on `enveda_0_4`, `np_annotated`, and `dev_0_4` in BOTH `noref` and `twins`, plus `timsbench >= 0.0`, `dev_pubchem_only >= -0.0005`, `mean_gen_in_top25 <= 3.5`) **unanimously selected `tier1_p82_m15_t2p70_m10` on all 5/5 folds**.
   - Therefore, the strictly out-of-fold stitched predictions and the fixed opt-in profile `wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal.json` are **100% identical**.
4. **Exact `#59` / `#22` Isolated-Fallback Independence:**
   - Verified `0` molecules across all `3,390` `dev04` queries change their `!promoted & n_live < 2` fallback trigger state in either `noref` or `twins` (`fallback_lt2_trigger_diffs = {"noref": 0, "twins": 0}`).
   - In production (`deep_reach_stage.py`), `#59` (`deep_reach_predicted_parent_store`) uses fixed `min_place=4` with `tier1/2/3=None`, and `#22` (`deep_reach_formula_rescue`) enforces `tier1_prob=None`, making this calibration cleanly additive on both `reach_v4_shift_p59` and `reach_v4_shift_p59_fb`.

---

## 2. Official `judge.py lao` (Incremental vs `reach_v4_shift`) & `judge.py dirs` Results (`dev04`)

| Slice | Mode | `N` | `Net@25%` | `ΔNet@25%` vs `reach_v4_shift` [95% CI] | `+`/`-` | `ΔG_mrr25` | `H_mrr25` (`ΔH`) | `H_top1` | `t1A` | `t1B` (`shipped -> cal`) | `gen_A` |
|---|---|---:|---:|---|---:|---:|---|---:|---:|---:|---:|
| **`np_annotated`** | **`noref`** | 1,028 | **`0.0406`** | **`+0.0064 [+0.0050, +0.0079]`** | **`+107/-1`** | `+0.0257` | `-0.0010 (-0.0002)` | **`0.0000`** | **0** | **`11 -> 35`** | `1.109` |
| **`np_annotated`** | **`twins`** | 1,028 | **`0.0408`** | **`+0.0064 [+0.0050, +0.0079]`** | **`+107/-1`** | `+0.0257` | `-0.0008 (-0.0002)` | **`0.0000`** | **0** | **`11 -> 35`** | `0.802` |
| **`enveda_0_4`** | **`noref`** | 168 | **`0.0626`** | **`+0.0134 [+0.0090, +0.0183]`** | **`+37/-0`** | `+0.0535` | `-0.0003 (+0.0000)` | **`0.0000`** | **0** | **`3 -> 10`** | `1.208` |
| **`enveda_0_4`** | **`twins`** | 168 | **`0.0626`** | **`+0.0134 [+0.0090, +0.0183]`** | **`+37/-0`** | `+0.0535` | `-0.0003 (+0.0000)` | **`0.0000`** | **0** | **`3 -> 10`** | `0.833` |
| **`timsbench`** | **`noref`/`twins`** | 17 | **`0.0300`** | **`+0.0000 [0.0000, 0.0000]`** | `+0/-0` | `+0.0000` | `0.0000 (+0.0000)` | **`0.0000`** | **0** | `0 -> 0` | `0.765` |
| **`dev_pubchem_only`** | **`noref`** | 501 | **`0.0125`** | **`+0.0022 [+0.0010, +0.0038]`** | **`+15/-0`** | `+0.0090` | `-0.0007 (+0.0000)` | **`0.0000`** | **0** | `0 -> 3` | `1.012` |
| **`dev_pubchem_only`** | **`twins`** | 501 | **`0.0127`** | **`+0.0022 [+0.0010, +0.0038]`** | **`+15/-0`** | `+0.0090` | `-0.0005 (+0.0000)` | **`0.0000`** | **0** | `0 -> 3` | `0.617` |
| **`dev_0_4`** | **`noref`** | 3,370 | **`0.0219`** | **`+0.0035 [+0.0028, +0.0041]`** | **`+190/-4`** | `+0.0142` | `-0.0011 (-0.0001)` | **`0.0000`** | **0** | `13 -> 40` | `1.109` |
| **`dev_0_4`** | **`twins`** | 3,370 | **`0.0220`** | **`+0.0035 [+0.0029, +0.0041]`** | **`+190/-3`** | `+0.0142` | `-0.0009 (-0.0001)` | **`0.0000`** | **0** | `13 -> 40` | `0.802` |

- **Per-fold consistency (`np_annotated ΔNet@25%` / `enveda_0_4 ΔNet@25%`, identical in `noref` & `twins`, `H_top1 = 0.0000` on every fold):**
  - Fold 0: `+0.0087` / `+0.0218`
  - Fold 1: `+0.0029` / `+0.0061`
  - Fold 2: `+0.0065` / `+0.0067`
  - Fold 3: `+0.0056` / `+0.0173`
  - Fold 4: `+0.0087` / `+0.0152`
- **Official `judge.py` Records:**
  - `judge_lao_nested_oof_strict_zero_flip_all_inc_vs_v4shift_noref_dev04.json`: **`KEEP`**
  - `judge_lao_nested_oof_strict_zero_flip_all_inc_vs_v4shift_twins_dev04.json`: **`KEEP`**
  - `judge_dirs_nested_oof_strict_zero_flip_all_condA_vs_v4shift_dev04.json`: **`INCONCLUSIVE`** (all guards passed, zero `DROP`; `enveda_0_4 +0.0000 (+0/-0)`, `timsbench +0.0000 (+0/-0)`, `dev_pubchem_only +0.0000 (+0/-0)`, `np_0_4 -0.0002 (+0/-1)`, `T1 596->596` noref / `726->726` twins, `dev_0_4 T1 1831->1831` noref / `2077->2077` twins).

---

## 3. Secondary Ablation (`allow_1_np_flip`) & 5-Seed Shuffled Null Control

- **Secondary ablation (`allow_1_np_flip`, allowing `np_annotated H_top1 >= -0.0010`):**
  - Fold 0 picked `tier1_p75_m10` while Folds 1–4 picked `tier1_p82_m15_t2p70_m10`. In `noref`, `np_annotated ΔNet@25%` stayed `+0.0064 [+0.0047, +0.0081]` (wider CI, `H_top1 = -0.0010` with `1` Condition-A flip), offering no `noref` `np_annotated` advantage over unanimous zero-flip `tier1_p82_m15_t2p70_m10`.
- **5-Seed Within-Molecule Shuffled-Specialist-Prob Null Control (`seeds 2026..2030`):**
  - Permuting `specialist_probs` within each molecule's generated pool collapses `np_annotated Net@25%` from `0.0406 -> 0.0033` (`-0.0309` vs `shipped_reach_v4_shift` in `noref`, `-0.0311` in `twins`) and `enveda_0_4` from `0.0626 -> 0.0054` (`-0.0438` in `noref`, `-0.0434` in `twins`), confirming the gain comes strictly from calibrated specialist separation.

---

## 4. Production Wiring & External Artifacts

- **Changed files (disjoint ownership):**
  - [`pipeline/profiles/wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal.json`](../../profiles/wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal.json): extends `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb.json` with ONLY the 5 calibrated tier keys (`tier1_prob=0.82, tier1_margin=1.5, tier2_prob=0.70, tier2_margin=1.0, tier3_prob=0.60`).
  - [`pipeline/tests/test_t2_reach_v4_tier_calib.py`](../../tests/test_t2_reach_v4_tier_calib.py): profile parity, `config.py <-> notebook.py` parity, `H_top1` protection on promoted & single-parent rows, Tier-1/Tier-2 admission checks, and results integrity.
  - `pipeline/results/track2_w13_reach_v4_tier_calib/`: script, full JSON report, official `judge.py` JSONs, `README.md`, `summary.json`.
- **Outside-git artifacts required in `main/build/`:** **NONE (`0` files).**
- **CASMI status:** Single locked external CASMI check **PASS** (authorized by `rev-t2-tier-cal` `#119 PASS` on `095c0c6e`).

---

## 5. Single Locked External CASMI Check (`casmi_external_check.json`, `0.0 CU`)

Authorized after fresh read-only independent review ([`reviewer_pass_record.md`](reviewer_pass_record.md), `rev-t2-tier-cal`, commit `095c0c6e`, board `#119`, **`Verdict: PASS`**). Executed ONCE via `eval_casmi_tier_calib.py --casmi-locked --reviewer-pass-record pipeline/results/track2_w13_reach_v4_tier_calib/reviewer_pass_record.md` (zero fitting/tuning on CASMI; `stop_rule = PASS`).

| Dataset | Mode | `N` | `hyg` `Net@25%` | `v4_shift` `Net@25%` | `tier_cal` `Net@25%` | `ΔNet@25%` vs `v4_shift` [95% CI] (`+`/`-`) | `ΔNet@25%` vs `hyg` [95% CI] | `H_mrr25` | `H_top1` | `t1A` | `t1B` | `gen_A` |
|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|
| `casmi2022_transfer` | `noref` | 467 | `0.0025` | `0.0037` | **`0.0044`** | `+0.0007 [-0.0000, +0.0017]` (`+6/-1`) | **`+0.0020 [+0.0008, +0.0033]`** | `-0.0026` | **`0.0000`** | **0** | `2` | `0.715` |
| `casmi2022_transfer` | `twins` | 467 | `0.0025` | `0.0037` | **`0.0046`** | **`+0.0009 [+0.0002, +0.0018]`** (`+6/-0`) | **`+0.0021 [+0.0010, +0.0034]`** | `-0.0024` | **`0.0000`** | **0** | `2` | `0.668` |
| `casmi2017` | `noref` | 164 | `0.0126` | `0.0154` | **`0.0186`** | **`+0.0033 [+0.0010, +0.0063]`** (`+10/-0`) | **`+0.0061 [+0.0030, +0.0098]`** | `-0.0008` | **`0.0000`** | **0** | `2` | `0.860` |
| `casmi2017` | `twins` | 164 | `0.0126` | `0.0154` | **`0.0186`** | **`+0.0033 [+0.0010, +0.0063]`** (`+10/-0`) | **`+0.0061 [+0.0030, +0.0098]`** | `-0.0008` | **`0.0000`** | **0** | `2` | `0.713` |

- **Official `judge.py dirs --casmi-locked` (`judge_dirs_casmi_reach_v4_tier_cal_vs_v4_shift.json`):**
  - `casmi2022_transfer` `unseen_noref_annotated (key172, N=171)` vs `v4_shift`: **`0.5548 -> 0.5548` (`+0.0000 [0.0, 0.0]`, `+0/-0`, `T1 72->72`, `hit25 0.9123->0.9123`)**.
  - `casmi2017` `all (N=164)` & `unseen_noref_annotated (N=16)` vs `v4_shift`: **`+0.0000 [0.0, 0.0]` (`+0/-0`, `T1 96->96` / `6->6`)**.
  - Ready for merge to `main`.
