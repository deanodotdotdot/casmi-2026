# Wave 15 Authorized Kaggle Submission #1 of 2: `w15-ma1a-full` (`59485178`)

This submission ships the merged Wave 15 full stack (`pipeline/profiles/w15_ma1a_full.json`, clean `main` commit `5c79d9ce`), upgrading `w14_full` (`T33 + T35` leak-free Bayes Rank-1 placer + `#78` vouching + `T27` + `T15` Arm A) by swapping single-spectrum `W13-C1 v2` for multi-view cross-adduct **`MA-1A-Joint-Rxn`** (`w15_ma1a_joint_rxn_ema.pt`, SHA-256 `0a2d11eb8a0c4156be93d82c32276ed0c31e6e65ab30735cc7e7062fa39531dc`) under exact shipped `T07+T08` conditional variance-locked blending (`w_base=0.02`, `w_pub=0.35`, `h1_frac=0.25`, `stdR==1.0`, `0%` prior shrinkage).

## Submission Details

- **Submission ref:** `59485178` (`SubmissionStatus.PENDING` at submit, `2026-12-07T09:02:22Z`, `4` daily slots remaining)
- **Notebook:** `deanodotdotdot/mass-spec-pipeline-submit-w14-fast-bundle` **v4** (`--notebook-variant w14-fast-bundle`, `enable_gpu: true`, `--commit-smoke-n 10`)
- **Code dataset:** `deanodotdotdot/mass-spec-pipeline-code-w15-ma1a-full` **v1** (`code.zip` `1.49 MB`, clean `5c79d9ce`)
- **Ranker dataset:** `deanodotdotdot/mass-spec-ranker-w15-ma1a-full` **v1** (`33` files, `w15_ma1a_joint_rxn_ema.pt` SHA `0a2d11eb8a0c...`, `lf_armB_cap3_rk15_nonsealed.json` SHA `434e48e4...`, `extlib_gapfill_0iso.parquet`, `multicond_*`, `metasci_clean.parquet`, `index_np_score.npy`)
- **Profile:** `--profile w15_ma1a_full`
- **Receipt JSON:** [`w15_ma1a_sub1_full_submission.json`](w15_ma1a_sub1_full_submission.json)

## Live `2x Tesla T4` Commit Smoke Verification (`--commit-smoke-n 10`)

- **Status:** `KernelWorkerStatus.COMPLETE` in `476 s` total (`281.5 s` pipeline, `272.4 s` `isomer_rank`, `10/10` ranked, `0` fallbacks).
- **MA-1A-Joint-Rxn on live Tesla T4 CUDA:** `path=/tmp/subformula_ranker_file/w15_ma1a_joint_rxn_ema.pt`, `sha256=0a2d11eb8a0c...`, `device=cuda`, `amp_dtype=torch.bfloat16`, `1,000/1,000` scored in `27.07 s` (`0` NaNs), `mode=mol_top1_pubchem`, `w_base=0.02`, `w_pub=0.35`, `h1_frac=0.25`, `pcf=True`, `ima=True`, `mean_std_ratio=1.0` (`max_abs_std_ratio_err=2.22e-16`).
- **Stack parity:** `extra_reference_parquet` `+846` spectra (`2.43 s`), `extlib_gapfill_parquet` `41,798` spectra (`0.45 s`), `deep_reach` `230/230` scored / `2` admitted (`102.06 s` CUDA), `multicond_specialist_enabled=True`, `bayes_allocator_enabled=True`, `0` warnings.
- **Submission check:** Downloaded `submission.csv` (`16,317 B`, SHA-256 `883fcb404ffa47ad...`) passed `submission.check(parse=True)` across all `400` rows.
