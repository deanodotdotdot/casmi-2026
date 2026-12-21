# Wave 14 Authorized Kaggle Submission #3 of 3: `w14-full` (`59449008`)

This submission ships the Wave 14 `T34` full stack (`pipeline/profiles/w14_full.json`, clean `main` commit `89ec767e`) on top of the `0.492` baseline:
- **T07:** per-candidate neutral formula + 51-vocab adduct inference for `W13-C1` Subformula-Ranker (`w13c1_use_per_candidate_formula=true`, `w13c1_infer_missing_adduct=true`)
- **T08:** conditional variance-locked `mol_top1_pubchem` blend (`w_base=0.02`, `w_pub=0.35`, `stdR==1.0`, `0%` prior shrinkage)
- **T27:** 0-isomer external library gap-fill (`extlib_gapfill_0iso.parquet`, 21 MB, `cutoff>=0.82`, `min_matched>=4` on unpromoted molecules)
- **T15 Arm A:** `MultiCondSpecialist` v3 (`v3_multicond_w13c1`, pure-NumPy JSONs, `0.50` blend with shipped specialist, `protect_library_hits=True`)
- **T35 + #78 vouching + `deep_reach_stage.py:2987` fix:** leak-free Bayes Rank-1 placer (`lf_armB_cap3_rk15_nonsealed.json`, `bayes_allocator_enabled=True`, `tier1_require_multi_parent=True`)

## Submission Details

- **Submission ref:** `59449008` (`SubmissionStatus.PENDING` at submit, `public_score: null`, submitted `2026-12-06T16:01:37.047000Z`, `2` daily slots remaining)
- **Notebook:** `deanodotdotdot/mass-spec-pipeline-submit-w14-fast-bundle` **v3** (`--notebook-variant w14-fast-bundle`, `enable_gpu: true`, `--commit-smoke-n 10`; reused already-GPU-proven scored notebook slug without affecting completed submission `59421778` on v2)
- **Code dataset:** `deanodotdotdot/mass-spec-pipeline-code-w14-full` **v1** (`code.json` `11,432 B`, SHA-256 `bf104186c6d625d5c6ca9a3318432fd798caf57b352c10feb7d5d3a94ae991bf`; `code.zip` `1,474,795 B`, SHA-256 `81ed06abc9d0784a4dec6137ca1c54cd5845ee3efc5a3ad60c02ee749bdf18c5`, `240` files, clean `89ec767ee09a82debd71bdc389af6531695ee77f`, zero `-dirty`)
- **Ranker dataset:** `deanodotdotdot/mass-spec-ranker-w14-full` **v1** (`ready`, `33` files / `2,951,562,127 B`, `ranker_manifest.json` SHA-256 `9d2497a7...`, bundling `lf_armB_cap3_rk15_nonsealed.json` `434e48e4...`, `w13c1_subformula_v2_last.pt` `9d0b1839...`, `extlib_gapfill_0iso.parquet` `7d2efe90...`, and pure-NumPy `multicond_monotone_logistic.json` / `multicond_monotone_hgbr.json` / `multicond_specialist.record.json`; all 32/32 manifest SHA-256 checks matched local `build/`)
- **Profile:** `--profile w14_full`
- **Receipt JSON:** [`w14_sub3_full_bundle_submission.json`](w14_sub3_full_bundle_submission.json)

## Commit Smoke Verification (`--commit-smoke-n 10`, `2× Tesla T4`)

- **Status:** `KernelWorkerStatus.COMPLETE` in `520 s` notebook execution (`717 s` wall, `325.6 s` pipeline, `318.5 s` `isomer_rank`, `330.0 s` for 10/400 molecules, `10/10` ranked, `0` fallbacks).
- **W13-C1 Subformula-Ranker (T07+T08):** `mode=mol_top1_pubchem`, `w=0.020`, `w_pub=0.350`, `pcf=True`, `ima=True`, scored `1,000/1,000` on CUDA (`stdR=1.000000`, `27.51 s`).
- **External library gap-fill (T27):** loaded `41,798` spectra / `5,223` keys from `extlib_gapfill_0iso.parquet` in `0.49 s` (`0` unpromoted queries in the 10-molecule smoke slice, `0.007 s`).
- **Deep reach + MultiCondSpecialist v3 + T35 Bayes allocator + #78 vouching:** `multicond_specialist_enabled=True` (`v3_multicond_w13c1`, `0.5` blend), `bayes_allocator_enabled=True`, `tier1_require_multi_parent=True`, `230` merged, `230` scored, `2` admitted (`{'local_spec_mmp_seed': 1, 'local_spec_regio': 1}`, `96.59 s` on `cuda`), `0` sklearn/joblib unpickle warnings.
- **Submission check:** Downloaded `submission.csv` (`16,300 B`, SHA-256 `63f44cda82b9161fd214bec050cd110a3d1709de3000cf1b826444f4c634b8cb`) passed `submission.check(parse=True)` across all `400` rows.
- **CASMI reads:** `0`; **`sealed_1_3` reads:** `0`; **Colab CU:** `0.0`.

## Proposed `pipeline/deploy/SUBMISSIONS.md` Row

| date (UTC) | notebook version | commit | what it is | public score |
|---|---|---|---|---:|
| 2026-12-06 16:01 | 3 of `mass-spec-pipeline-submit-w14-fast-bundle` (`--notebook-variant w14-fast-bundle`) | `89ec767e` (`main`, profile [`w14_full.json`](../profiles/w14_full.json); record [`w14_sub3_full_bundle_submission.json`](../results/w14_sub3_full_bundle/w14_sub3_full_bundle_submission.json)) | **Wave 14 Authorized Submission #3/3 (`w14-full`, `T34` = `T33` + `T35` leak-free Bayes Rank-1 placer + `#78` vouching + `deep_reach_stage.py:2987` fix)**: `0.492` base + `T07` + `T08` (`mol_top1_pubchem` `0.02/0.35`, `stdR==1.0`) + `T27` (21 MB `extlib_gapfill_0iso.parquet`) + `T15` Arm A (`MultiCondSpecialist` v3 pure-NumPy JSONs, `0.50` blend) + `T35` (`lf_armB_cap3_rk15_nonsealed.json`, `tier1_require_multi_parent=True`; `dev_2_3` `+0.00718` def / `+0.00658` M6, `dev04` Joint `+0.0444` KEEP). Code dataset `mass-spec-pipeline-code-w14-full` v1 (`code.zip` `1.47 MB`, clean `89ec767e`), ranker dataset `mass-spec-ranker-w14-full` v1 (`2.95 GB`, 33 files). Commit smoke (`--commit-smoke-n 10`, `2× T4`, `520 s` notebook / `325.6 s` pipeline, `10/10` ranked, `0` fallbacks, `W13-C1 stdR=1.000000`, `extlib_gapfill` `41,798` spectra, `v3_multicond_w13c1` `0` unpickle warnings, `bayes_allocator_enabled=True`, `tier1_require_multi_parent=True`, `submission.check(parse=True)` PASS). Submission 59449008 (`PENDING`) | PENDING |
