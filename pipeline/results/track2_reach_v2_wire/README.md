# Unified Track 2 Reach v2 Production Wiring (`track2_reach_v2_wire`)

## Summary

Wired all four reviewed (`PASS`), CASMI-verified Track 2 Reach v2 upgrades into the single-source-of-truth production pipeline (`pipeline/config.py`, `pipeline/deploy/notebook.py`, `pipeline/deploy/kaggle_upload.py`, `pipeline/isomer_rank/{deep_reach_stage.py,deep_reach_wide.py,local_isomer_reranker.py,virtual_np_stage.py,stage.py}`), with two new production profiles:

- [`pipeline/profiles/wave_d_s4_t1a_reach_v2.json`](../../profiles/wave_d_s4_t1a_reach_v2.json) (`wave_d_s4_t1a` + full Reach v2)
- [`pipeline/profiles/wave_d_s4_t1a_v2_t1c_reach_v2.json`](../../profiles/wave_d_s4_t1a_v2_t1c_reach_v2.json) (`wave_d_s4_t1a_v2_t1c` + full Reach v2)

All 10 new Reach v2 options default to OFF / legacy values so `wave_d_s4_t1a` and `wave_d_s4_t1a_deep_reach` stay 100% bit-exact.

## Combined `dev04` LAO Verification (`0 CU`, `0` CASMI reads)

Merged the existing cached Stage-2 score parquets from `deep_reach_wide` (`69,068` pairs) and `mmp_edit` (`+5,053` net-new pairs -> `74,121` combined unique pairs across `dev04`) and evaluated `deep_reach_wide + mmp_edit + 5-fold OOF LocalIsomerSpecialist` (`kmax=2, protect_top_m=2, min_place=4, prob_threshold=0.12, sp_slot_margin=1.0, regio_slot_margin=2.5`) via official `judge.py lao --tier dev04` (`live_vs_cube_baseline: false`):

| Mode | Verdict | `np_annotated` Net@25% (95% CI) | `np_annotated` Hit@25 | `enveda_0_4` Net@25% | `dev_pubchem_only` Net@25% | `np_light_le348` Net@25% | `dev_0_4` Net@25% | `H_top1` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `noref` | **KEEP** | **+0.0236** `[+0.0219, +0.0254]` | **46.40%** | +0.0331 (`65.48%`) | **+0.0077** | **+0.0290** | **+0.0132** | **0.0000** |
| `twins` | **KEEP** | **+0.0238** `[+0.0221, +0.0255]` | **46.40%** | +0.0331 (`65.48%`) | **+0.0077** | **+0.0292** | **+0.0132** | **0.0000** |

### Paired Bootstrap vs `deep_reach_wide` (`+0.0232` / `+0.0335`) & `vanilla_wide` (`noref`)

- **vs `deep_reach_wide`:** clean additive synergy with zero negative interaction!
  - `dev_0_4`: **`+0.0006` `[+0.0002, +0.0009]`** (`Hit@25 +0.80 pp`, `dH = +0.0002`)
  - `np_light_le348`: **`+0.0009` `[+0.0001, +0.0016]`** (`Hit@25 +1.98 pp`)
  - `np_annotated`: **`+0.0005` `[-0.0001, +0.0010]`** (`Hit@25 +0.97 pp`)
  - `dev_pubchem_only`: **`+0.0005` `[-0.0002, +0.0013]`** (`Hit@25 +1.00 pp`)
  - `enveda_0_4`: `-0.0004 [-0.0013, +0.0003]` (statistically tied)
- **vs `vanilla_wide`:** **`+0.0028` `[+0.0017, +0.0040]`** on `np_annotated`, **`+0.0027` `[+0.0002, +0.0053]`** on `enveda_0_4`, **`+0.0033` `[+0.0027, +0.0038]`** on `dev_0_4` (`+6.26 pp` Hit@25).
- **vs vanilla `deep_reach` (`+0.0189` / `+0.0289`):** **`+0.0047`** on `np_annotated`, **`+0.0042`** on `enveda_0_4`.
- **OOF Specialist diagnostics:** `mean_np_auroc = 0.9571`, `mean_np_ap = 0.7298`, balanced Condition B admissions across all sources (`local_spec_v1_regio: 648`, `local_spec_vnp1: 591`, `local_spec_regio: 393`, `local_spec_mmp_seed: 142`, `local_spec_mmp_parent: 107`, `local_spec_vnp2: 31`).

## Live End-to-End Verification on `timsbench_plant_standards` (`17` mols, `noref`, `0 CU`)

Ran the live wired `wave_d_s4_t1a_reach_v2` profile end-to-end on `timsbench_plant_standards` (`noref`):

- **Generated pool:** `v1=68, v2=38, regio=141, glyco=4, mmp=83 -> 318 merged -> 318 scored -> 7 admitted` (`mean 0.4118/mol`).
- **Hard zero-harm invariants:** `n_nonfinite_scores = 0`, `max_gen_per_mol = 2` (`<= 2`), `min_gen_rank = 5` (`>= 4`, zero generated candidates in Ranks 1..3), `max_gen_abs_prior = 0.0`, `any_gen_promoted = False`, `top1_identical_to_baseline = True`, **`H_top1 = 0.0000`**.
- **Runtime:** `87.03 s` for `deep_reach` on CPU (`5.12 s/mol`; `228.6 s` total stage time), projecting ~**`7.6–12.5 min`** for 400 molecules on Kaggle `2× T4` (well within the Kaggle submission budget).

## External Artifacts (Read-Only in `/home/dean/mass-spec/build/`)

- `/home/dean/mass-spec/build/track2_deep_reach_wide/production_specialist/{monotone_logistic.json,monotone_hgbr.joblib,specialist.record.json}`
- `/home/dean/mass-spec/build/track2_mmp_edit/coconut_mmp_lib.json`

## Records

- [judge_lao_combined_noref_dev04.json](judge_lao_combined_noref_dev04.json)
- [judge_lao_combined_twins_dev04.json](judge_lao_combined_twins_dev04.json)
- [paired_vs_deep_reach_wide.json](paired_vs_deep_reach_wide.json)
- [paired_vs_vanilla_wide.json](paired_vs_vanilla_wide.json)
- [oof_combined_diagnostics.json](oof_combined_diagnostics.json)
- [live_timsbench_e2e.json](live_timsbench_e2e.json)
- [run_verify_reach_v2.py](run_verify_reach_v2.py)
