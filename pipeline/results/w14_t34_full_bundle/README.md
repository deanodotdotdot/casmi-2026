# Wave 14 `T34` (`w14_full`) — Full-Bundle Integration (`T33 + T35`) Final Review Package

**Status:** Locked external CASMI check complete (`rev-t34-precasmi PASS` #347, `0` GPU CU, `0` `sealed_1_3` reads, `1` locked CASMI read, `0` Kaggle uploads; zero production code or profile edits after `54e2a666`).
**Locked Profile:** [`pipeline/profiles/w14_full.json`](../../profiles/w14_full.json) — locked cleanly to **`T33 + T35`** (`deep_reach_bayes_allocator_file: "$INPUTS/w14_t35_bayes_rank1_placer/lf_armB_cap3_rk15_nonsealed.json"` SHA-256 `434e48e4aa1c...`, `deep_reach_predicted_parent_store: null`, `deep_reach_formula_rescue: false`, `w13c1_extra_checkpoints: null`).
**`T28` Disposition:** `T28` (`3-seed W13-C1`) was ruled **`INCONCLUSIVE`** after `rev-t28-final` (every incremental CI vs shipped 1-seed `seedA` crossed zero and 1 Enveda molecule dropped `22 -> 25`). Consequently, `T28` is NOT slotted into `w14_full.json`; the `w13c1_extra_checkpoints` multi-seed ensemble wiring remains cleanly default-OFF (`null`) ready for Wave 15.
**Holdout / Validation Discipline Disclosure:** Because `T35`'s `sealed_1_3` split remains marked contaminated from Round 1 (`07c15cff`), `T34` makes **`0` `sealed_1_3` reads** and relies strictly on 5-fold cluster-disjoint OOF `dev_2_3` (`ZERO p_shipped` in `T35`), real `timsTOF` `dev04` (`enveda_0_4 + timsbench`, `noref` & `twins`), and the single locked post-`PASS` external CASMI check (`casmi_locked_eval.json`).
**Allocator Provenance Note (`rev-t34-precasmi` Finding #1):** The installed shipping artifact `lf_armB_cap3_rk15_nonsealed.json` (`434e48e4...`) was fit by `T35` on `0.492 + T07` dev_2_3 records, whereas `T34`'s OOF evaluation (`eval_t34_phase1_oof.py`) refit 5-fold OOF allocators on `T33` (`T07 + T08 + T27`) dev_2_3 records; the locked CASMI check (`eval_t34_casmi_locked.py`) and 5-mol live smoke evaluate the exact shipping `434e48e4...` artifact end-to-end.

## 1. Critical `main` Bugfix & `rev-t35-v4` Parity Polishes
1. **Fixed `deep_reach_stage.py:2987` integer-index `short` bug:** Replaced `np.asarray(short[rows_m], dtype=bool)` with exact shortlist index membership (`short_mask_full = np.zeros(n_total_cands, dtype=bool); short_mask_full[short_arr.astype(np.int64)] = True; sl_local = short_mask_full[rows_m]`), hoisted once above the per-molecule loop alongside channel arrays. Verified bit-exact parity vs boolean `short` and end-to-end `fusion.finalize_and_write_mode -> deep_reach_stage.apply_deep_reach_post_stage` with integer `short` in [`pipeline/tests/test_w14_t35_bayes_rank1_placer.py`](../../tests/test_w14_t35_bayes_rank1_placer.py).
2. **`rev-t35-v4` parity polishes:**
   - Filtered `min_base_rank=4` in `bayes_slot_allocator.extract_live_vouched_db_rows` on `r["rank"]` instead of list position.
   - Added Reach-row SMILES fallback (`sr.get("smiles") or g.get("smiles") or ""`) when a vouched DB row is outside `keep`.
   - Matched offline/production tie-break order (`score desc`, `formula_rank asc`, contract row order asc) via `np.lexsort` in `deep_reach_stage.py`.
3. Kept `pipeline/isomer_rank/stage.py` at **896/900 lines** (`+0` lines) and `pipeline/config.py` at **984/1000 lines**.

## 2. Default-OFF Multi-Seed `W13-C1` Ensemble Wiring (`w13c1_extra_checkpoints`, Ready for Wave 15)
- Declared `w13c1_extra_checkpoints` (`path_list`, default `None`, requires `subformula_ranker_file`) in [`pipeline/config.py`](../../config.py), `W13C1_EXTRA_CHECKPOINTS = None` in [`pipeline/deploy/notebook.py`](../../deploy/notebook.py), flat-dataset bundling + SHA-256 manifest hashing in [`pipeline/deploy/kaggle_upload.py`](../../deploy/kaggle_upload.py), and per-query z-score-calibrated averaging (`combine_multiseed_zscores`) before variance-locked blending (`stdR == 1.0`, `0%` prior shrinkage) in [`pipeline/subformula_ranker/scorer.py`](../../subformula_ranker/scorer.py).
- Verified single-seed identity (`0.0` diff), duplicate-seed identity (`< 1e-12`), `10x` scale-spread invariance (`< 1e-12` per `AGENTS.md`), `stdR == 1.0`, and Kaggle bundling/restore in [`pipeline/tests/test_w14_t34_full_bundle.py`](../../tests/test_w14_t34_full_bundle.py).

## 3. Strictly OOF `T33 + T35` Benchmark (`dev_2_3` + `dev04`, `0` `sealed_1_3` / `0` CASMI)
Script: [`eval_t34_phase1_oof.py`](eval_t34_phase1_oof.py) | Report: [`t34_phase1_oof_report.json`](t34_phase1_oof_report.json).
All `T15` and `T35` models are strictly 5-fold cluster-disjoint OOF (`ZERO p_shipped` in `T35`; OOF head AUROCs: `known=0.93995`, `novel=0.86948`, `vouched=0.90852`).

### `boardsim_ac --split dev_2_3` (`20×400`, 468 clusters, all 3 `expected_board_mrr` presets)
| Arm | Comparison | `default` Δ [95% CI] | `m6_joint` Δ [95% CI] | `m6_sub1_calibrated` (`w_C2B=0.1321`) Δ [95% CI] | `C1` | `C2A` | `C2B` | `C3A` | `C3B` | `H_top1` |
|---|---|---|---|---|---|---|---|---|---|---|
| `t34_full_base_rk15` (`T33+T35`) | vs `0.492` | **`+0.007178`** `[+0.003007, +0.018172]` | **`+0.006512`** `[+0.002932, +0.016837]` | **`+0.006582`** `[+0.002870, +0.017047]` | `-0.002345` | `-0.002811` | `+0.001532` | **`+0.019200`** | **`+0.023624`** | `-0.003831` |
| `t34_full_base_rk15` (`T33+T35`) | vs `T33` | **`+0.005709`** `[+0.001731, +0.016366]` | **`+0.005220`** `[+0.001756, +0.015139]` | **`+0.005266`** `[+0.001714, +0.015208]` | `-0.002352` | `-0.003021` | `+0.000071` | **`+0.016838`** | **`+0.019714`** | `-0.003831` |
| `t34_full_base_lockr1` (ablation) | vs `T33` | `+0.004730` `[+0.001588, +0.012351]` | `+0.003740` `[+0.001030, +0.010516]` | `+0.003908` `[+0.001135, +0.010837]` | `-0.002352` | `-0.003021` | `+0.007051` | `+0.012853` | `+0.009992` | `0.000000` |
| `t34_full_base_novouch` (ablation) | vs `T33` | `+0.003845` `[+0.000890, +0.013492]` | `+0.004541` `[+0.001668, +0.013915]` | `+0.004348` `[+0.001488, +0.013747]` | `-0.001086` | `-0.001684` | `-0.012401` | `+0.016929` | `+0.020131` | `-0.003831` |

### `dev04` (`enveda_0_4 + timsbench`, `N=185`, Section 6.1 Joint `0.635*CondA + 0.365*CondB`)
`judge.py` runs are **incremental vs `0.492`** (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`), and paired timsTOF Joint CIs are reported both vs `0.492` and vs `T33` (`w14_fast_bundle`).
| Mode | `judge.py` (incremental vs `0.492`) | timsTOF Joint vs `0.492` | timsTOF Joint vs `T33` | `enveda` Cond A vs `0.492` | `timsbench` Cond A vs `0.492` | `dev_pubchem_only` Cond A vs `0.492` / vs `T33` | `np_0_4` Cond A vs `0.492` / vs `T33` | `promA` / `promB` vs `T33` |
|---|---|---|---|---|---|---|---|---|
| `noref` | **KEEP** (`ΔNet@25%=+0.0203 [+0.0173, +0.0233]`) | **`+0.044419`** `[+0.034081, +0.055951]` | **`+0.025792`** `[+0.014668, +0.037428]` | `+0.003082` (`n=168`) | `+0.000000` (`n=17`) | `+0.003895` / `-0.001057` (`n=1,295`) | `-0.002837` / `-0.003488` (`n=843`) | **`+24/-0`** (`n=550`) / `+15/-29` (`-0.007301`, `n=495`) |
| `twins` | **KEEP** (`ΔNet@25%=+0.0213 [+0.0184, +0.0244]`) | **`+0.044281`** `[+0.033979, +0.055802]` | **`+0.025655`** `[+0.014524, +0.037357]` | `+0.002844` (`n=168`) | `+0.000000` (`n=17`) | `+0.002774` / `-0.000863` (`n=1,295`) | `-0.001054` / `-0.001476` (`n=843`) | **`+20/-0`** (`n=1,674`) / `+15/-29` (`-0.007301`, `n=495`) |

- `dev04` `enveda_0_4 + timsbench` (`N=185`) Cond A delta vs `T33`: `-0.000084` (`noref`), `-0.000300` (`twins`) (while Cond B gains `+0.070809` in both modes, yielding Section 6.1 Joint `+0.025792` / `+0.025655`).
- `#59v2` (`deep_reach_predicted_parent_store`) and `#22` (`deep_reach_formula_rescue`) remain disabled (`null` / `false`) in `w14_full.json` to preserve exact parity with `T35`'s evaluated profile (neither fallback is modeled in `boardsim_ac`/`dev04_cube`, and disabling them saves Kaggle dataset size and runtime).

## 4. Single Locked External CASMI Check (`eval_t34_casmi_locked.py`, Post-`rev-t34-precasmi PASS`)
Report: [`casmi_locked_eval.json`](casmi_locked_eval.json) | Official `judge.py` JSONs: [`casmi_locked_judge_vs_0492.json`](casmi_locked_judge_vs_0492.json), [`casmi_locked_judge_vs_t33.json`](casmi_locked_judge_vs_t33.json) | Reviewer PASS record: [`rev_t34_precasmi_pass.json`](rev_t34_precasmi_pass.json).
Evaluates the exact shipping `w14_full` stack (`T07 + T08(0.02,0.35) + T27 + T15 Arm A + T35 lf_armB_cap3_rk15_nonsealed.json` SHA `434e48e4...`) paired directly against both `0.492` and `T33` (`0.0 CU`, `891.0 s` CPU, `0` `sealed_1_3` reads, zero post-read tuning):

| Dataset | Mode | Comparison | Cond A All Δ [95% CI] | `unseen_noref_annotated` Δ [95% CI] | `pubchem_only` Δ | Cond B (Novel Truth) Δ | Sec 6.1 Joint (`0.635A+0.365B`) | `H_top1` lost / `nov` / `vouch` |
|---|---|---|---|---|---|---|---|---|
| `CASMI 2017` (`n=164`) | `noref` | vs `0.492` | `-0.02186` `[-0.039768, -0.005764]` | `-0.0784` `[-0.1589, -0.0145]` (`n=16`) | `-0.0196` | **`+0.07493`** | **`+0.01347`** | `1` / `449` / `0` |
| `CASMI 2017` (`n=164`) | `noref` | vs `T33` | `-0.01788` `[-0.029325, -0.008982]` | `-0.0160` `[-0.0385, -0.0020]` (`n=16`) | `-0.0252` | **`+0.09052`** | **`+0.02169`** | `1` / `449` / `0` |
| `CASMI 2017` (`n=164`) | `twins` | vs `0.492` | `-0.01842` `[-0.036182, -0.002738]` | `-0.0784` `[-0.1589, -0.0145]` (`n=16`) | `-0.0127` | **`+0.07493`** | **`+0.01565`** | `1` / `346` / `0` |
| `CASMI 2017` (`n=164`) | `twins` | vs `T33` | `-0.01757` `[-0.028072, -0.009732]` | `-0.0160` `[-0.0385, -0.0020]` (`n=16`) | `-0.0127` | **`+0.09052`** | **`+0.02189`** | `1` / `346` / `0` |
| `CASMI 2022 transfer` (`n=467`) | `noref` | vs `0.492` | `-0.03192` `[-0.044312, -0.021088]` | `-0.0273` `[-0.0479, -0.0082]` (`n=171`) | `-0.0395` | **`+0.03477`** | `-0.00758` | `7` / `1,260` / `0` |
| `CASMI 2022 transfer` (`n=467`) | `noref` | vs `T33` | `-0.02335` `[-0.031049, -0.016768]` | `-0.0331` `[-0.0484, -0.0196]` (`n=171`) | `-0.0213` | **`+0.03748`** | `-0.00114` | `7` / `1,260` / `0` |
| `CASMI 2022 transfer` (`n=467`) | `twins` | vs `0.492` | `-0.03132` `[-0.043551, -0.020570]` | `-0.0273` `[-0.0479, -0.0082]` (`n=171`) | `-0.0395` | **`+0.03477`** | `-0.00720` | `7` / `1,138` / `0` |
| `CASMI 2022 transfer` (`n=467`) | `twins` | vs `T33` | `-0.02298` `[-0.030667, -0.016480]` | `-0.0331` `[-0.0484, -0.0196]` (`n=171`) | `-0.0213` | **`+0.03748`** | `-0.00091` | `7` / `1,138` / `0` |

- **Interpretation & Cache Caveats:** Cond A drops on **both** CASMI datasets (`CASMI 2017` `noref`: `-0.02186` vs `0.492`, `-0.01788` vs `T33`, 95% CIs excluding zero; `CASMI 2022 transfer` `noref`: `-0.03192` vs `0.492`, `-0.02335` vs `T33`), and `unseen_noref_annotated` also drops on both (`-0.0784` on `CASMI 2017` vs `0.492`, `-0.0331` on `CASMI 2022 transfer` vs `T33`). At the same time, Cond B (out-of-DB novel truth) gains strongly on both (`CASMI 2017`: `+0.07493` vs `0.492`, `+0.09052` vs `T33`; `CASMI 2022 transfer`: `+0.03477` vs `0.492`, `+0.03748` vs `T33`), yielding positive Section 6.1 Joint MRR on `CASMI 2017` (`+0.01347` / `+0.01565` vs `0.492`, `+0.02169` / `+0.02189` vs `T33`) and near-flat Joint on `CASMI 2022 transfer` (`-0.00114` / `-0.00091` vs `T33`, `-0.00758` / `-0.00720` vs `0.492`). Note that `CASMI 2017` Cond A/B script cells evaluate `n=163` cached molecules (1 missing molecule scores `0` in both arms, giving `judge.py` `-0.0217` vs script `-0.02186`). Four exact differences separate `casmi_reach_v2_cache` from live production:
  1. `stage_base` lacks `flare_v2` on known candidate rows;
  2. Novel rows use un-offset `raw_lin` (`eval_t34_casmi_locked.py:487` comment notes median-offset, but the code applies no offset);
  3. Annotation flags come from `eval_boardsim_ac/candidate_index_flags.parquet`, which covers only `16/467` `CASMI 2022` truths (vs `249` in `judge.py`) and `42/163` `CASMI 2017` truths (vs `158/164` in `judge.py`), feeding incomplete `is_annotated`/`known_top1_is_annotated` (`+0.21` known / `-0.90` novel) into the allocator, whereas live production reads real index annotation flags (`deep_reach_stage.py:3072,3121`);
  4. Zero vouched placements occurred (`vouch=0` across all 8 cells), so live `#78` vouching was not exercised by this CASMI cache run.
  Novel insertion rates on CASMI (`2.70/mol` `CASMI 2022`, `2.75/mol` `CASMI 2017`) are comparable to unpromoted `dev04` rates (`2.41/mol` Enveda, `2.35/mol` TIMS Bench, `2.71/mol` PubChem-only, and `2.16/mol` on `dev_2_3`). Per `AGENTS.md`, board forecasts are anchored on `enveda_0_4` + `timsbench` (`+0.0444` vs `0.492`, `+0.0258` vs `T33`), never on `CASMI 2022 transfer`.

## 5. Unmocked 5-Molecule Kaggle-Parity Smoke Test (`run_smoke_5mol.py`)
Receipt: [`smoke_5mol_receipt.json`](smoke_5mol_receipt.json) (commit `54e2a666`).
- Ran `submission.run` live with `--profile w14_full` on 5 real molecules (`4` public `test.parquet` covering `[M+H]+`, `[M+Na]+`, `[M+NH4]+`, `[M+CH2O2-H]-` + `1` real 0-isomer `extlib` spectrum).
- **Result:** `5/5` ranked (`0` fallbacks), `submission.check(parse=True)` **PASS**, `0` sklearn/joblib warnings, peak RSS **`13.258 GB`** (`< 30 GB`), `391.06 s` on 4 CPU cores. Empirical `2× T4` runtime bound: Sub #2 (`w14_fast_bundle`, `59421778`) finished full hidden-test scoring in **`<= 115 min`** (`<= 390 min`), and `w14_full` disables `#59v2`/`#22` fallbacks while adding `< 0.05 ms/mol` Bayes allocation.
- **Unpromoted-path verification:** In `smoke_5mol_receipt.json` all 5 molecules were library-promoted; the unpromoted `T35` Bayes + `#78` vouching + integer-`short` path was independently verified live end-to-end both in `test_fusion_to_deep_reach_bayes_e2e_integer_short` and in `rev-t34-precasmi`'s 8-mol unmocked live run with library promotion off (`0` crashes, `13.1 GB` RSS, `stdR=1.0`, `submission.check PASS`).
