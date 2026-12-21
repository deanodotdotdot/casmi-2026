# Wave 14 Authorized Kaggle Submission #2 of 3: `w14-fast-bundle` (`59421778`)

This submission ships the Wave 14 `T33` 4-upgrade 0-CU stack (`pipeline/profiles/w14_fast_bundle.json`, commit `62f51ae3`, `rev-t33-final PASS`) on top of the `0.492` baseline:
- **T07:** per-candidate neutral formula + 51-vocab adduct inference for `W13-C1` Subformula-Ranker (`w13c1_use_per_candidate_formula=true`, `w13c1_infer_missing_adduct=true`)
- **T08:** conditional variance-locked `mol_top1_pubchem` blend (`w_base=0.02`, `w_pub=0.35`, `stdR==1.0`, `0%` prior shrinkage)
- **T27:** 0-isomer external library gap-fill (`extlib_gapfill_0iso.parquet`, 21 MB, `cutoff>=0.82`, `min_matched>=4` on unpromoted molecules)
- **T15 Arm A:** `MultiCondSpecialist` v3 (`v3_multicond_w13c1`, pure-NumPy JSONs, 0.50 blend with shipped specialist, `protect_library_hits=True`, `H_top1==0.0`)

## Submission Details

- **Submission ref:** `59421778` (`SubmissionStatus.COMPLETE`, **public score `0.485`**, `-0.007` vs `0.492` co-best `59361080`/`59382872`, inside `0.030` noise; submitted `2026-12-06T04:11:43Z`, recorded `2026-12-06T06:06:30Z`)
- **Notebook:** `deanodotdotdot/mass-spec-pipeline-submit-w14-fast-bundle` **v2** (`enable_gpu: true`, `--commit-smoke-n 10`; v1 sat in `QUEUED` for 18 min, v2 ran immediately and completed cleanly)
- **Code dataset:** `deanodotdotdot/mass-spec-pipeline-code-w14-fast-bundle` **v1** (`code.zip` `1,447,638 B`, SHA-256 `5cfa1ab223b6307ae0b148b151565650db3d641616944d7c91ee21403dbfaa23`, `237` files, clean `62f51ae3`, zero `-dirty`)
- **Ranker dataset:** `deanodotdotdot/mass-spec-ranker-w14-fast-bundle` **v1** (`ready`, bundling `w13c1_subformula_v2_last.pt` `9d0b1839...`, `extlib_gapfill_0iso.parquet` `7d2efe90...`, and pure-NumPy `multicond_monotone_logistic.json` / `multicond_monotone_hgbr.json` / `multicond_specialist.record.json`)
- **Profile:** `--profile w14_fast_bundle`
- **Receipt JSON:** [`w14_sub2_fast_bundle_submission.json`](w14_sub2_fast_bundle_submission.json)

## Commit Smoke Verification (`--commit-smoke-n 10`, `2× Tesla T4`)

- **Status:** `KernelWorkerStatus.COMPLETE` in `496 s` total (`350.9 s` pipeline, `342.2 s` `isomer_rank`, `10/10` ranked, `0` fallbacks).
- **W13-C1 Subformula-Ranker (T07+T08):** `mode=mol_top1_pubchem`, `w=0.020`, `w_pub=0.350`, `pcf=True`, `ima=True`, scored `1,000/1,000` on CUDA (`stdR=1.000000`, `28.39 s`).
- **External library gap-fill (T27):** loaded `41,798` spectra / `5,223` keys from `extlib_gapfill_0iso.parquet` in `3.09 s` (`0` unpromoted queries in the 10-molecule smoke slice, `0.007 s`).
- **Deep reach + MultiCondSpecialist v3 (T15 Arm A):** `multicond_specialist_enabled=True` (`v3_multicond_w13c1`, `0.5` blend), `230` merged, `230` scored, `3` admitted (`{'local_spec_regio': 2, 'local_spec_mmp_seed': 1}`, `112.69 s`), `0` sklearn/joblib unpickle warnings.
- **Submission check:** Downloaded `submission.csv` (`16,290 B`, SHA-256 `c7527aa9feb588aba0aa81d0dc1e5f2cfa416c5af2b580929db1e8ea8502b09d`) passed `submission.check(parse=True)` across all `400` rows.
- **CASMI reads:** `0`; **Colab CU:** `0.0`.

## Recorded `pipeline/deploy/SUBMISSIONS.md` Row

| date (UTC) | notebook version | commit | what it is | public score |
|---|---|---|---|---:|
| 2026-12-06 04:11 | 2 of `mass-spec-pipeline-submit-w14-fast-bundle` (v1 wedged in `QUEUED`) | `62f51ae3` (`main`, profile [`w14_fast_bundle.json`](../profiles/w14_fast_bundle.json); record [`w14_sub2_fast_bundle_submission.json`](../results/w14_sub2_fast_bundle/w14_sub2_fast_bundle_submission.json)) | **Wave 14 Authorized Submission #2/3 (`w14-fast-bundle`, `T33` 4-upgrade 0-CU stack)**: `0.492` base + `T07` (`W13-C1` per-candidate neutral formula + 51-vocab adduct inference) + `T08` (`mol_top1_pubchem` conditional variance-locked blend `w_base=0.02`, `w_pub=0.35`, `stdR==1.0`) + `T27` (21 MB `extlib_gapfill_0iso.parquet`, `>=0.82`, `min_matched>=4`) + `T15` Arm A (`MultiCondSpecialist` v3 pure-NumPy JSONs, `0.50` blend, `H_top1=0.0`; `sealed_1_3` `+0.00812` def / `+0.00607` M6). Code dataset `mass-spec-pipeline-code-w14-fast-bundle` v1 (`code.zip` `1.45 MB`, clean `62f51ae3`), ranker dataset `mass-spec-ranker-w14-fast-bundle` v1. Commit smoke (`--commit-smoke-n 10`, `2× T4`, `496 s` total / `350.9 s` pipeline, `10/10` ranked, `0` fallbacks, `W13-C1 stdR=1.000000`, `extlib_gapfill` loaded `41,798` spectra, `v3_multicond_w13c1` `0` unpickle warnings, `submission.check(parse=True)` PASS). Submission 59421778 (`COMPLETE`) | 0.485 |
