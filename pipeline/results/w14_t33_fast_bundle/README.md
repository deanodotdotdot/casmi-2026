# Wave 14 T33 (`INT-14-FAST` -> `w14-fast-bundle`, Locked `sealed_1_3` + CASMI Complete)

## Summary & Scope

This branch (`exp-w14-t33-fast-bundle`, rebased cleanly onto `origin/main` `3ecd4870`) integrates all four merged, `PASS`ed, `0-CU` Wave 14 `KEEP` upgrades into the production pipeline, declarative JSON profiles, Kaggle deploy scripts (`pipeline/deploy/notebook.py`, `pipeline/deploy/kaggle_upload.py`), and test suite. Following `rev-t33-precasmi-v4 PASS` (`#253`, commit `38125579`), we executed the ONE authorized locked `boardsim_ac --split sealed_1_3` check and ONE authorized locked external CASMI check (`CASMI 2022 transfer` + `CASMI 2017`) with **zero** post-read edits to any code, weights, or profile (`0` Kaggle uploads, `0.0 CU` GPU compute spent):

1. **`T07` (`w13c1` bugfixes):** Wires `w13c1_use_per_candidate_formula` and `w13c1_infer_missing_adduct` (with 51-vocab guard and real polarity derived from spectrum metadata or adduct suffix) into `pipeline/config.py`, `pipeline/subformula_ranker/scorer.py`, `pipeline/isomer_rank/stage.py`, `pipeline/deploy/notebook.py`, and `pipeline/deploy/kaggle_upload.py`.
2. **`T08` + `T37` Step 0 (`mol_top1_pubchem` conditional blend):** Wires `w13c1_cond_weight_mode`, `w13c1_weight`, and `w13c1_weight_pubchem` with exact `stdR == 1.0` (`0%` prior shrinkage). Aligns `pipeline/evaluation/boardsim_ac.py` so `mol_top1_pubchem` computes `argmax` strictly over `in_shortlist` (matching `conditional_blend.py`). Locks `(w_base=0.02, w_pub=0.35)` over `(0.015, 0.25)` on `dev_2_3` and `dev04_cube`.
3. **`T27` (`extlib_gapfill_0iso.parquet`, `22,158,469` B, SHA-256 `7d2efe90f56280fa2dc27e6fd077213ca2392f89f1068b0032b5356fada30ecc`):** Wires opt-in `extlib_gapfill_parquet`, `extlib_gapfill_cutoff=0.82`, and `extlib_gapfill_min_matched=4` via pure NumPy/PyArrow `Reference.from_parquet()` (`~0.19 s` load) in `pipeline/isomer_rank/reference.py`, `stage.py`, and `fusion.py` (firing ONLY on molecules with zero primary-library promotion at `>= 0.82`, `min_matched >= 4`), and bundles `extlib_gapfill_0iso.parquet` in `kaggle_upload.py` / `notebook.py`.
4. **`T15` (Unified Multi-Condition Specialist v3, pure NumPy JSONs, zero `.joblib`/pickle):** Reuses `origin/main`'s unified `deep_reach_multicond_specialist_dir` option and `multicond_*` Kaggle bundling (`T35`), adding the standalone `deep_reach_bayes_allocator_file=None` path in `pipeline/isomer_rank/deep_reach_stage.py` using `specialist_multicond.build_known_context(live_known_top25, ...)` directly (verified `max|dX| < 1e-12` and `max|dp| < 1e-12` on `N = 40 > 25` candidates in `test_apply_deep_reach_post_stage_multicond_n40_live_vs_offline_parity`), with `protect_library_hits=True` unconditionally enforced.

All new options are **default-OFF**, preserving bit-exact `0.0` diff for the bare CLI default.

### Pre-Existing Hygiene Fixes Included

- **`pipeline/evaluation/boardsim_ac_data.py` (`load_final_slice_t1_keys`):** Fixed to resolve all `579` protected keys through `pipeline.evaluation.identity.load_protected()` (instead of raw `b1_*` text lines), covered by unit test.
- **`pipeline/evaluation/boardsim_ac.py` (`mol_top1_pubchem`):** Restricted `argmax` strictly to `in_shortlist` rows, covered by unit test.
- **Note on archived `ctx["short"]` hooks:** Earlier Wave 14 archived scripts (`pipeline/results/w14_t07*`, `w14_t08*`, `track3_*`) were left untouched per repository policy; our new `T33` `dev04_cube` judge hook (`pipeline/results/w14_t33_fast_bundle/t33_cube_hook.py`, invoked via `.venv/bin/python -I pipeline/evaluation/judge.py cube --tier dev04 --hook pipeline.results.w14_t33_fast_bundle.t33_cube_hook:apply_t33_t07_t08_t27 --out-json pipeline/results/w14_t33_fast_bundle/judge_dev04_t07_t08_020_350_t27.json` and `T33_W_BASE=0.015 T33_W_PUB=0.25 .venv/bin/python -I pipeline/evaluation/judge.py cube --tier dev04 --hook pipeline.results.w14_t33_fast_bundle.t33_cube_hook:apply_t33_t07_t08_t27 --out-json pipeline/results/w14_t33_fast_bundle/judge_dev04_t07_t08_015_250_t27.json`) safely converts `ctx["short"]` integer indices via `np.asarray(ctx["short"], dtype=np.int64)` / boolean mask conversion, covered by unit test.

---

## DEV-ONLY Evaluation Results (`ZERO sealed_1_3` reads, `ZERO CASMI` reads)

### 1. Official `judge.py` on `dev04_cube` (`T07 + T08 + T27`, fixed `ctx["short"]`)

Note: `judge.py cube --tier dev04` compares against the bare `wave_d_s4_t1a` baseline, so the deltas below are **cumulative vs bare `wave_d_s4_t1a`** (where shipped `T1A v2 + T1C` already accounts for `+0.0237` on `noref enveda_0_4` and `+0.0157` on `noref np_0_4`, giving an incremental `T07 + T08 + T27` lift of `~+0.003` on `enveda_0_4` and `~+0.001` on `np_0_4`).

| Configuration (Cumulative vs bare `wave_d_s4_t1a`) | Verdict | `noref enveda_0_4` | `noref timsbench` | `noref np_0_4` | `twins np_0_4` | `nolib np_0_4` |
|---|---|---|---|---|---|---|
| `T07 + T08(0.015, 0.25) + T27` | **KEEP** | `+0.0267 [+0.0076, +0.0477]` | `+0.0000` | `+0.0164 [+0.0103, +0.0229]` | `+0.0003` | `+0.0035` |
| `T07 + T08(0.020, 0.35) + T27` | **KEEP** | `+0.0267 [+0.0076, +0.0477]` | `+0.0000` | `+0.0168 [+0.0103, +0.0237]` | `+0.0012` | `+0.0039` |

`(w_base=0.020, w_pub=0.35)` strictly beats `(0.015, 0.25)` on `dev04_cube` AND on `boardsim_ac dev_2_3` (`+0.002323` vs `+0.001748` Default; `+0.002035` vs `+0.001217` M6) and is locked for all `w14_fast_*` profiles.

### 2. Stacked 4-Upgrade Bundle on `boardsim_ac dev_2_3` (STRICT 5-Fold Cluster-Disjoint OOF `T15`)

All `T15` scores in `t33_dev_selection_report.json` (`schema_version = w14_t33_dev_selection/v2_strict_oof`) come from **strict 5-fold cluster-disjoint OOF** `MultiCondSpecialist` models trained on `12,639` non-sealed episodes (`dev04_minus_sealed`, `420` `sealed_1_3` clusters excluded, `T07`-corrected `w13c1` scores attached). Zero in-sample `*_nonsealed` scoring was used.

Evaluated across `20 × 400 = 8,000` observations (`470` clusters) vs `0.492` baseline (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`):

| Comparison (STRICT OOF) | Default Weighted | M6 Weighted | `C1` twins | `C2A` coconut | `C2B` unannot | `C3A` 1-hop | `C3B` cluster | `H_top1` | Prom Top-1 Flips | Prom Reg (vs `0.492` / Stage5-vs-Stage4) |
|---|---|---|---|---|---|---|---|---|---|---|
| `T07+T08(0.015,0.25)+T27` vs `0.492` | `+0.001748 [+0.000452, +0.003498]` | `+0.001217 [+0.000294, +0.002440]` | `-0.000008` | `+0.002736` | `+0.004892` | `+0.000667` | `+0.000107` | `0.000000` | `0` | `7 / 48` |
| `T07+T08(0.020,0.35)+T27` vs `0.492` | `+0.002323 [+0.000695, +0.004339]` | `+0.002035 [+0.000521, +0.004208]` | `+0.001909` | `+0.003474` | `+0.004819` | `+0.000805` | `+0.000190` | `0.000000` | `0` | `8 / 48` |
| **`w14_fast_armA` vs `0.492` (LOCKED)** | **`+0.004379 [+0.001949, +0.009921]`** | **`+0.004003 [+0.001682, +0.009150]`** | **`+0.001916`** | **`+0.003477`** | **`+0.004886`** | **`+0.005422`** | **`+0.006711`** | **`0.000000`** | **`0`** | `16 / 46` |
| `w14_fast_armB` vs `0.492` | `+0.004506 [+0.001796, +0.011031]` | `+0.004405 [+0.001860, +0.010748]` | `+0.001693` | `+0.002526` | `+0.001193` | `+0.007658` | `+0.010747` | `-0.002419` (12 flips) | `0` | `18 / 39` |
| `w14_fast_armB` vs `w14_fast_armA` | `+0.000127 [-0.001087, +0.002536]` | `+0.000402 [-0.000485, +0.002622]` | `-0.000223` | `-0.000951` | `-0.003693` | `+0.002236` | `+0.004036` | `-0.002419` (12 flips) | `0` | `2 / 39` |

**Transparent note on promoted MRR regressions in `boardsim_ac dev_2_3`:** Across all `8,000` board observations, `promoted_top1_flips == 0` for every configuration (promoted library hits at rank 1 are 100% protected). Both arms still record promoted-molecule MRR regressions (`16` vs `0.492` / `46` Stage-5-vs-Stage-4 for Arm A; `18` vs `0.492` / `39` Stage-5-vs-Stage-4 for Arm B) on molecules where a decoy isomer is promoted while the unpromoted ground truth sits at rank `>= 4` and Stage 5 admits a generated candidate below the promoted hit (pushing that unpromoted ground truth down by one place). Notice that the shipped `0.492` Stage-5 specialist itself exhibits `48` such Stage-5-vs-Stage-4 regressions (`w14_fast_armA` reduces this to `46` while gaining `+0.001916` net on `Class1_twins`).

### 3. Stacked 4-Upgrade Bundle on `dev04` Section 6.1 Joint Expected-Board-MRR (STRICT 5-Fold OOF)

Section 6.1 Joint = `0.635 * dCondA + 0.365 * dCondB` (evaluated strictly OOF across all `3,358` `dev04` molecules):

| Arm vs `0.492` | Mode | Slice (`N`) | `dCondA` | `dCondB` | Joint Sec 6.1 `[95% CI]` | `H_top1` Cond A | Prom Flips A / Reg B (vs `0.492` / Stage5) |
|---|---|---|---|---|---|---|---|
| **`w14_fast_armA`** | `noref` | **`enveda_0_4 + timsbench` (`185`)** | `+0.002703` | `+0.037197` | **`+0.015293 [+0.009186, +0.022266]`** | `0.000000` | `0 / 0 / 0` |
| **`w14_fast_armA`** | `noref` | `enveda_0_4` (`168`) | `+0.002976` | `+0.039299` | `+0.016234 [+0.009621, +0.023690]` | `0.000000` | `0 / 0 / 0` |
| **`w14_fast_armA`** | `noref` | `timsbench` (`17`) | `+0.000000` | `+0.016422` | `+0.005994 [-0.000089, +0.012972]` | `0.000000` | `0 / 0 / 0` |
| **`w14_fast_armA`** | `noref` | `np_0_4` (`843`) | `-0.002239` | `+0.026305` | `+0.008180 [+0.004317, +0.011860]` | `0.000000` | `0 / 10 / 0` |
| **`w14_fast_armA`** | `twins` | `np_0_4` (`843`) | `-0.004212 [-0.008053, -0.001000]` | `+0.026305` | `+0.006927 [+0.003544, +0.010204]` | `0.000000` | `0 / 10 / 0` |
| **`w14_fast_armA`** | `noref` | `gnps_0_4` (`2,330`) | `+0.005396` | `+0.010255` | `+0.007169 [+0.005008, +0.009172]` | `-0.000429` | `0 / 8 / 0` |
| **`w14_fast_armA`** | `twins` | `gnps_0_4` (`2,330`) | `+0.003478` | `+0.010255` | `+0.005951 [+0.003992, +0.007880]` | `-0.000429` | `0 / 8 / 0` |
| **`w14_fast_armA`** | `noref` | `dev_pubchem_only` (`1,879`) | `+0.002406` | `+0.012470` | `+0.006079 [+0.003338, +0.008810]` | `-0.000532` | `0 / 15 / 0` |
| **`w14_fast_armA`** | `noref` | `all_dev04` (`3,358`) | `+0.003331` | `+0.015768` | `+0.007870 [+0.006088, +0.009681]` | `-0.000298` | `0 / 18 / 0` |
| `w14_fast_armB` | `noref` | `enveda_0_4 + timsbench` (`185`) | `+0.002574` | `+0.086432` | `+0.033182 [+0.023403, +0.043633]` | `0.000000` | `0 / 0 / 0` |
| `w14_fast_armB` | `noref` | `np_0_4` (`843`) | `-0.005687` | `+0.054912` | `+0.016432 [+0.011438, +0.021588]` | `-0.005931` | `0 / 13 / 0` |
| `w14_fast_armB` | `twins` | `np_0_4` (`843`) | `-0.005471` | `+0.054912` | `+0.016569 [+0.011919, +0.021291]` | `-0.002372` | `0 / 13 / 0` |
| `w14_fast_armB` | `noref` | `all_dev04` (`3,358`) | `+0.001599` | `+0.034081` | `+0.013455 [+0.011248, +0.015784]` | `-0.002680` | `0 / 25 / 0` |
| `w14_fast_armB` vs `armA` | `noref` | `enveda_0_4 + timsbench` (`185`) | `-0.000129` | `+0.049236` | `+0.017889 [+0.010870, +0.025799]` | `0.000000` | `0 / 0 / 0` |

**Profile selection decision (`w14_fast_bundle.json -> w14_fast_armA`):**
In `eval_t33_dev_selection.py`, the automated gate rejected Arm B on `b_prom_safe=False` (note that Arm A also has `16` `dev_2_3` / `18` `dev04` promoted-molecule MRR regressions vs `0.492`, though `0` Stage-5-vs-Stage-4 promoted Cond B regressions on `dev04`). While `w14_fast_armB` outperforms `w14_fast_armA` on `dev04` `enveda_0_4 + timsbench` (`+0.017889 [+0.010870, +0.025799]`, driven by Cond B `+0.049236`), under strict 5-fold OOF evaluation on `boardsim_ac dev_2_3` `w14_fast_armB` vs `w14_fast_armA` does NOT clear `95% CI > 0` (`+0.000127 [-0.001087, +0.002536]` Default, `+0.000402 [-0.000485, +0.002622]` M6), regresses `Class2A_coconut` (`-0.000951`) and `Class2B_unannot` (`-0.003693`), and violates the roadmap top-1 harm guard (`<= -0.0015` on `np_annotated`, `pipeline/docs/three_track_roadmap.md:263`: Arm A maintains `H_top1 = 0.000000` on `dev_2_3` and `np_0_4`, whereas Arm B incurs `H_top1 = -0.002419` / `12` flips on `dev_2_3` and `-0.005931` / `5` flips on `np_0_4`). By contrast, `w14_fast_armA` gains across **all five strata** on `dev_2_3` (`+0.004379` Default, `+0.004003` M6, both `95% CI > 0`), achieves **`+0.015293 [+0.009186, +0.022266]`** on `enveda_0_4 + timsbench`, and preserves `H_top1 = 0.000000` on `dev_2_3`, `enveda_0_4 + timsbench`, and `np_0_4` (while Submission #3 `T34` is designated to carry the Place-1-unlocked `T35` allocator). Both `pipeline/profiles/w14_fast_armA.json` and `pipeline/profiles/w14_fast_armB.json` are committed, with `pipeline/profiles/w14_fast_bundle.json` locked to `w14_fast_armA`.

---

## Unmocked 5-Molecule Live Kaggle-Parity Smoke Test (`smoke_5mol_receipt.json`)

Executed `pipeline/results/w14_t33_fast_bundle/run_smoke_5mol.py` with `--profile w14_fast_bundle` on 4 diverse public `data/competition/test.parquet` molecules (`m_c567df`, `m_0f05e7`, `m_0259d4`, `m_8e45f7` covering `[M+H]+`, `[M+Na]+`, `[M+NH4]+`, `[M+CH2O2-H]-`) plus 1 real 0-isomer public spectrum (`m_extlib_0iso`, `mx27bbba4914f4fa4f75` from `extlib_gapfill_0iso.parquet`, unpromoted in primary reference by construction):

- **`T07` live:** `per_candidate_formula=True`, `infer_missing_adduct=True`, `500/500` candidates scored (`21.98 s` on CPU).
- **`T08` live:** `cond_weight_mode="mol_top1_pubchem"`, `w_base=0.02`, `w_pub=0.35`, `molecules_blended=5`, `molecules_elevated=4`, `mean_std_ratio=1.0`, `max_abs_std_ratio_err=2.22e-16`.
- **`T27` live:** `extlib_gapfill_0iso.parquet` loaded in `0.194 s` (`41,798` spectra, `5,223` keys); skipped the 4 primary-promoted molecules and queried & promoted the 1 unpromoted molecule (`candidates_queried=1`, `candidates_promoted=1`, `molecules_promoted=1`, `match_seconds=0.017 s`).
- **`T15` live:** `multicond_specialist_enabled=True` (`v3_multicond_w13c1`, `blend_weight=0.5`, `protect_library_hits=True`, `n_scored=92`, `n_admitted=4`), `0` sklearn/joblib/pickle warnings.
- **Safety & runtime:** `submission.check(parse=True)` **PASS**, peak RSS `13.525 GB` (`< 30 GB`), elapsed `194.48 s` on 4-thread CPU (`259.3 min` projected 400-mol local CPU; well under `390 min` on `2× T4` GPU).

---

## Post-`rev-t33-precasmi-v4 PASS` Locked Evaluations (ZERO Tuning / ZERO Code Changes)

### 1. Locked `boardsim_ac --split sealed_1_3` (`sealed_1_3_locked_report.json`)

Executed `eval_t33_sealed_1_3.py` on the locked `w14_fast_bundle` (`w14_fast_armA`, using the installed `specialist_v3_armA_htop1_zero_nonsealed` pure-NumPy JSON, trained strictly on `dev04_minus_sealed` with all `420` `sealed_1_3` clusters excluded) paired against the shipped `0.492` baseline across `20 × 400 = 8,000` observations (`420` held-out clusters, `526` primary molecules; `0` T27 hits on `sealed_1_3`):

| Comparison (Locked `sealed_1_3`) | Default Weighted | M6 Weighted | `C1` twins | `C2A` coconut | `C2B` unannot | `C3A` 1-hop | `C3B` cluster | `H_top1` | Prom Top-1 Flips / Reg (vs `0.492` / Stage5) |
|---|---|---|---|---|---|---|---|---|---|
| `T07+T08(0.02,0.35)+T27` vs `0.492` | `+0.005035 [+0.001488, +0.008976]` | `+0.003066 [+0.000935, +0.005399]` | `+0.000007` | `+0.003314` | `+0.021636` | `+0.000129` | `-0.000348` | `0.000000` | `0 / 0 / 6` |
| **`w14_fast_bundle` (`Arm A`) vs `0.492`** | **`+0.008120 [+0.003849, +0.012654]`** | **`+0.006071 [+0.002966, +0.009344]`** | **`+0.000085 [0.0, +0.000271]`** | **`+0.003359 [0.0, +0.009596]`** | **`+0.021186 [+0.004685, +0.040018]`** | **`+0.011242 [+0.002986, +0.022231]`** | **`+0.003610 [+0.000485, +0.007424]`** | **`0.000000`** | **`0 / 0 / 6`** |

Every single one of the five strata is strictly non-negative (`ci_low >= 0.0` on all five), with **`+0.008120` Default** and **`+0.006071` M6** (cleanly additive: `+0.005035` from `T07+T08+T27` plus `+0.003085` from `T15 Arm A`), **`H_top1 = 0.000000`**, `0` promoted top-1 flips, and `0` promoted MRR regressions vs `0.492`.

### 2. Locked External CASMI Check (`casmi_external_locked_report.json`)

Executed `eval_t33_casmi_locked.py` (`judge.py dirs --casmi-locked --reviewer-pass-record rev_t33_precasmi_v4_pass.json`) evaluating `T07 + T08 (0.02, 0.35) + T27 (extlib_gapfill_0iso.parquet >= 0.82, min_matched >= 4)` paired against the shipped `0.492` W13-C1 baseline on `casmi_reach_v2_cache/stage_base` (`CASMI 2022 transfer`, `N=467`, Orbitrap; `CASMI 2017`, `N=164`, QTOF). **Explicit T27 design note:** `extlib_gapfill_0iso.parquet` runs with `hidden=None` by design (it contains zero isomers of the primary reference and fires only on unpromoted molecules at `>= 0.82, min_matched >= 4`; CASMI spectra are not excluded from `extlib_gapfill_0iso.parquet`), promoting `0/0` (`noref/twins`) molecules on `CASMI 2022 transfer` and `1/1` (`noref/twins`) molecule on `CASMI 2017`. (`T15 Arm A` Stage 5 was independently evaluated on CASMI in `T15` with `H_top1 == 0.0`.)

| Dataset (`N`) | Mode | `unseen_noref_annotated` (Board-forecast stratum) | `annotated` | `pubchem_only` | `all` |
|---|---|---|---|---|---|
| `CASMI 2022 transfer` (`467`) | `noref` | **`+0.0051 [-0.0076, +0.0184]`** (`+24/-15`, `n=171`) | `+0.0002 [-0.0108, +0.0105]` (`n=249`) | `-0.0176 [-0.0314, -0.0059]` (`n=218`) | `-0.0081 [-0.0168, -0.0000]` |
| `CASMI 2022 transfer` (`467`) | `twins` | **`+0.0051 [-0.0076, +0.0184]`** (`+24/-15`, `n=171`) | `+0.0007 [-0.0103, +0.0110]` (`n=249`) | `-0.0176 [-0.0314, -0.0059]` (`n=218`) | `-0.0078 [-0.0165, +0.0002]` |
| `CASMI 2022 transfer` (`467`) | `nolib` | **`+0.0051 [-0.0081, +0.0186]`** (`+24/-15`, `n=171`) | `+0.0002 [-0.0108, +0.0106]` (`n=249`) | `-0.0177 [-0.0316, -0.0059]` (`n=218`) | `-0.0082 [-0.0169, -0.0000]` |
| `CASMI 2017` (`164`) | `noref` | `-0.0589 [-0.1354, +0.0000]` (`+1/-3`, `n=16`) | `-0.0013 [-0.0147, +0.0120]` (`n=158`) | `+0.0000 [+0.0000, +0.0000]` (`n=6`) | `-0.0013 [-0.0141, +0.0117]` |
| `CASMI 2017` (`164`) | `twins` | `-0.0589 [-0.1354, +0.0000]` (`+1/-3`, `n=16`) | `-0.0013 [-0.0146, +0.0121]` (`n=158`) | `+0.0000 [+0.0000, +0.0000]` (`n=6`) | `-0.0012 [-0.0140, +0.0117]` |
| `CASMI 2017` (`164`) | `nolib` | `-0.0276 [-0.0750, +0.0031]` (`+1/-2`, `n=16`) | `+0.0019 [-0.0098, +0.0140]` (`n=158`) | `+0.0000 [+0.0000, +0.0000]` (`n=6`) | `+0.0018 [-0.0092, +0.0135]` |

On `CASMI 2022 transfer`, the board-forecast stratum `unseen_noref_annotated` (`key172`, `n=171`) rises **`+0.0051`** (`+24/-15`), while Orbitrap `pubchem_only` (`n=218`) drops `-0.0176` (consistent with `T08`'s Orbitrap-vs-timsTOF domain shift; on real Bruker timsTOF `sealed_1_3`, `Class2B_unannot` rises **`+0.021186 [+0.004685, +0.040018]`**, and per `AGENTS.md` we forecast the board from `enveda_0_4` + `timsbench` and `sealed_1_3`, never from `CASMI 2022 transfer`).

---

## Merge & Authorized Submission #2/3 Status

- `rev-t33-precasmi-v4`: **PASS** (`#253`, commit `38125579`)
- `sealed_1_3_reads = 1` (locked post-PASS check: **`+0.008120` Default / `+0.006071` M6**, `H_top1 = 0.0`)
- `casmi_files_read = 1` (locked post-PASS external check: `CASMI 2022 transfer` `unseen_noref_annotated +0.0051`, `CASMI 2017` `nolib +0.0018` / `noref -0.0013` / `unseen_noref_annotated -0.0589` `n=16`, `+1/-3`)
- `kaggle_uploads = 0` (awaiting merge to `main` before uploading **Authorized Kaggle Submission #2/3 (`w14-fast-bundle`)**)
- `gpu_cu_spent = 0.0`

