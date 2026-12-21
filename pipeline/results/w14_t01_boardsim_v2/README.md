# Wave 14 Task Card T01: `boardsim_ac` v2 (Sealed 1/3 Cluster Holdout, Live `W13-C1`, M8 Fate Table & 4-Arm M9)

- **Branch:** `exp-w14-t01-boardsim-v2`
- **Track:** `infra`
- **Compute:** `0 CU` (local CPU only), **`0` CASMI reads (`casmi_files_read == 0`)**, **`0` overlap with `final_slice_t1.txt`**, **`0` reads of `sealed_1_3` scores**.
- **Code & Tests:** [`pipeline/evaluation/boardsim_ac_data.py`](../../evaluation/boardsim_ac_data.py), [`pipeline/evaluation/boardsim_ac.py`](../../evaluation/boardsim_ac.py), [`pipeline/tests/test_boardsim_ac_v2.py`](../../tests/test_boardsim_ac_v2.py), [`pipeline/tests/test_boardsim_ac.py`](../../tests/test_boardsim_ac.py).
- **Artifacts:** [`m9_class2b_ablations_dev23.json`](m9_class2b_ablations_dev23.json), [`historical_calibration.json`](historical_calibration.json), [`historical_calibration.csv`](historical_calibration.csv), [`run_t01_boardsim_v2.py`](run_t01_boardsim_v2.py), [`summary.json`](summary.json).

---

## 1. Sealed 1/3 Congener-Cluster Holdout (`boardsim_ac_data/v2`)

Every molecule in `timstof_np_expanded` (`1,701` primary pool molecules) is grouped into connected components by identical `primary_key` or Morgan-2048 Tanimoto `>= 0.72` (matching `Tier 3B` congener clustering). Each component's canonical `cluster_id` (lexicographically smallest `primary_key`) is partitioned deterministically via `SHA-256(f"w14_boardsim_seal_v1:{cluster_id}") % 3 == 0`:

| Split | Primary Molecules | Congener Clusters | Share of Clusters | Lock Policy |
|---|---:|---:|---:|---|
| **`dev_2_3` (default)** | `1,175` | `882` | `67.7%` | Open for Wave 14 tuning |
| **`sealed_1_3`** | `526` | `420` | `32.3%` | Refuses with `PermissionError` before any disk/manifest I/O unless `--sealed-confirm-locked` is passed |
| **`legacy_all` / `full_calibration`** | `1,701` | `1,302` | `100.0%` | Also requires `--sealed-confirm-locked` (includes `sealed_1_3` clusters); `cluster_overlap == 0` |

*Scope note:* `sealed_1_3` is sealed inside `boardsim_ac` against multi-wave tuning; `dev04_cube` still holds all folds 0–4 molecules for standard `judge.py` evaluations. Read-only `INPUTS/eval_boardsim_ac/` caches are never modified in place; missing `cluster_id`/`board_split` columns are computed in memory when reading an older cache. All paired bootstrap 95% CIs in `compare_profiles` are grouped by `cluster_id` (`bootstrap_group == "cluster_id"`).

---

## 2. Live `W13-C1` Support & Honest `unsupported_knobs` Accounting

- **`W13-C1` (`subformula_ranker_*` + conditional blend hook) — WIRED LIVE:** `BoardSimContext` loads `142,652` primary-pool rows read-only from `build/w13c1_subformula_v2/w13c1_v2_dev04_scores.parquet` and blends via production `SR_SCORER.apply_variance_locked_blend` with exact per-molecule variance lock (`w13c1_max_abs_std_ratio_err == 0.00e+00`, `0%` prior shrinkage), preserving `fragment_rules_v2 + water_loss + substructure` terms additively. Supports `subformula_ranker_conditional_mode="mol_top1_pubchem"`. A profile combining live Track 2 Reach + `W13-C1` (without `#59`/`#22`/`#51b`) has `unsupported_knobs == ()`.
- **`#59` / `#22` / `#51b` (`deep_reach_predicted_parent_*`, `deep_reach_formula_rescue*`, `reach_novel_formula_rescue`) — HONESTLY FLAGGED AS `unsupported_knobs`:** Because no unbiased 0-CU Stage-2 neural score cache exists for novel `#59v2`/`#22` rival decoys (falling back to `dev04_cube` would score 100% of deleted answers while dropping >96% of rival decoys), `profile_spec_from_json` explicitly surfaces `#59`, `#22`, and `#51b` in `unsupported_knobs` and refuses `eval` unless `--allow-unsupported-knobs` is passed (which evaluates the live Track 2 pool + live `W13-C1` cleanly).

---

## 3. `dev_2_3` Historical Calibration Backtest (`historical_calibration.json`, `20 x 400` Boards)

| Profile | Historical LB | `dev_2_3` Overall MRR | `Class 1` | `Class 2A` | `Class 2B` | `Class 3A` | `Class 3B` | `fp_kills` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `wave_d_s4` | `0.482` | `0.4113` | `0.8994` | `0.7262` | `0.3584` | `0.0000` | `0.0000` | `0` |
| `wave_d_s4_t1a` | `0.486` | `0.4156` | `0.8921` | `0.7489` | `0.3624` | `0.0000` | `0.0000` | `0` |
| `wave_d_s4_t1a_v2_t1c_reach_v2` | `0.491` | `0.4234` | `0.8954` | `0.7580` | `0.3641` | `0.0137` | `0.0110` | `0` |
| `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb` | `0.492` | `0.4250` | `0.8953` | `0.7578` | `0.3632` | `0.0196` | `0.0139` | `21` |
| `wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal` | `0.490` | `0.4255` | `0.8953` | `0.7576` | `0.3629` | `0.0212` | `0.0154` | `21` |
| `w13_a2_global_K200_half_noobt_on_reach_v4` | — | `0.4251` | `0.8954` | `0.7578` | `0.3637` | `0.0196` | `0.0139` | `21` |
| `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1` *(live Reach + live W13-C1)* | — | `0.4253` | `0.8954` | `0.7579` | `0.3642` | `0.0196` | `0.0139` | `21` |

*Calibration note:* The 4-step historical ladder (`0.482 < 0.486 < 0.491 < 0.492`) orders cleanly (`0.4113 < 0.4156 < 0.4234 < 0.4250`), while `tier_cal` (`0.4255`) sits within noise of `reach_v4_shift_p59_fb` (`0.4250`) and `p59v2_fb_w13c1` (`0.4253`), trading `-0.0003` on `Class 2B` and `-0.0002` on `Class 2A` for higher `Class 3A/3B` placement.

---

## 4. Measurement M8 — Per-Molecule Fate Table (`dev_2_3`, `20 x 400` Boards)

Full baseline (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`, live Track 2 + live `W13-C1`, `overall MRR = 0.4253`, `8,000` observations across `470` unique congener clusters):

### In-DB Strata (`Class 1`, `Class 2A`, `Class 2B`)

| Stratum | `n` | MRR | `rank_1` | `rank_2_3` | `rank_4_25` | `in_shortlist_gt25` | `not_in_shortlist` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Class1_twins` | `1,600` | `0.8954` | `1,375 (85.9%)` | `102 (6.4%)` | `59 (3.7%)` | `32 (2.0%)` | `32 (2.0%)` |
| `Class2A_coconut` | `1,760` | `0.7579` | `1,195 (67.9%)` | `254 (14.4%)` | `158 (9.0%)` | `53 (3.0%)` | `100 (5.7%)` |
| **`Class2B_unannot`** | **`1,600`** | **`0.3642`** | **`363 (22.7%)`** | **`383 (23.9%)`** | **`368 (23.0%)`** | **`183 (11.4%)`** | **`303 (18.9%)`** |

### Missing-from-DB Strata (`Class 3A`, `Class 3B`)

| Stratum | `n` | MRR | `placed_1_3` | `placed_4_25` | `killed_by_false_promo` | `stage2_rejected_by_specialist` | `generated_filtered_stage1` | `parent_retrieved_not_generated` | `no_parent_retrieved` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Class3A_1hop`** | `1,840` | `0.0196` | `15 (0.8%)` | `167 (9.1%)` | `16 (0.9%)` | `108 (5.9%)` | `0 (0.0%)` | `1,534 (83.4%)` | `0 (0.0%)` |
| **`Class3B_cluster`** | `1,200` | `0.0139` | `8 (0.7%)` | `72 (6.0%)` | `5 (0.4%)` | `55 (4.6%)` | `0 (0.0%)` | `1,052 (87.7%)` | `8 (0.7%)` |

---

## 5. Measurement M9 — 4-Arm Input-Ablated `Class 2B` Baselines (`dev_2_3`, `20 x 400` Boards)

All paired 95% CIs are grouped by `cluster_id` (`470` overall clusters, `404` `Class 2B` clusters). `spectral_only_fixed_shortlist` holds the exact `Class 2B` masked shortlist fixed (identical shortlist membership and neural coverage as `full_baseline`) while setting `prior = 0`, removing any shortlist re-selection confound:

| Arm | Overall MRR | Overall `Δ` [95% CI] | `Class 2B` MRR | `Class 2B` `Δ` [95% CI] | `Class 2B` `rank_1` | `Class 2A` MRR | `C2B` Shortlist Finite (`GL` / `FL2` / `W13`) |
|---|---:|---|---:|---|---:|---:|---:|
| **`full_baseline`** | `0.4253` | baseline | **`0.3642`** | baseline | `22.7%` | `0.7579` | `97.9% / 98.9% / 100.0%` |
| **`spectral_only_fixed_shortlist`** | `0.3910` | `-0.0343 [-0.0621, -0.0166]` | **`0.4706`** | **`+0.1064 [+0.0780, +0.1480]`** | **`36.1%`** | `0.5790` | `97.9% / 98.9% / 100.0%` |
| **`spectral_only`** *(re-shortlisted)* | `0.3915` | `-0.0338 [-0.0613, -0.0164]` | **`0.4730`** | **`+0.1088 [+0.0797, +0.1528]`** | **`36.2%`** | `0.5791` | `97.1% / 98.0% / 100.0%` |
| **`prior_only` (`spectral = 0`)** | `0.2067` | `-0.2186 [-0.3114, -0.1549]` | **`0.0148`** | **`-0.3495 [-0.4269, -0.2973]`** | `0.2%` | `0.4719` | `97.9% / 98.9% / 100.0%` |

**M9 Diagnosis (`weight_limited`):**
- Holding the masked `Class 2B` shortlist fixed (`spectral_only_fixed_shortlist`), zeroing priors lifts `Class 2B` by **`+0.1064 [+0.0780, +0.1480]`** (`0.3642 -> 0.4706`, `rank_1` `22.7% -> 36.1%`), confirming `Class 2B` is strongly **weight-limited** under the annotated-vs-PubChem-only prior gap (not a shortlist-coverage artifact).
- Simultaneously, `Class 2A` drops `-0.1789` (`0.7579 -> 0.5790`) when priors are zeroed globally, confirming Wave 14 should target conditional/unannotated-focused spectral weighting and `#78`/pre-shortlist rescue rather than global prior reduction.
