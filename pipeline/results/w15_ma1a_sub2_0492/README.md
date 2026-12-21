# Wave 15 Authorized Kaggle Submission #2 of 2: `w15-ma1a-0492` (`59486012`)

This submission ships the proven `0.492` co-best stack (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`, keeping `#59v2` predicted parents and `#22` formula rescue, without `T27`/`T15`/`T35`) upgraded with shipped `T07+T08` conditional variance-locked blending (`w_base=0.02`, `w_pub=0.35`, `h1_frac=0.25`, `stdR==1.0`, `0%` prior shrinkage) and multi-view cross-adduct **`MA-1A-Joint-Rxn`** (`w15_ma1a_joint_rxn_ema.pt`, SHA-256 `0a2d11eb8a0c4156be93d82c32276ed0c31e6e65ab30735cc7e7062fa39531dc`, profile `pipeline/profiles/w15_ma1a_0492.json`, clean `main` commit `5c79d9ce`).

## Submission Details

- **Submission ref:** `59486012` (`SubmissionStatus.PENDING` at submit, `2026-12-07T09:23:03Z`, `3` daily slots remaining)
- **Notebook:** `deanodotdotdot/mass-spec-pipeline-submit-w14-fast-bundle` **v5** (`--notebook-variant w14-fast-bundle`, `enable_gpu: true`, `--commit-smoke-n 10`; pushed to warm reusable slug after `mass-spec-pipeline-submit-w13c1-p59v2` v2 stayed queued > 8 min)
- **Code dataset:** `deanodotdotdot/mass-spec-pipeline-code-w15-ma1a-0492` **v1** (`code.zip` `1.49 MB`, clean `5c79d9ce`)
- **Ranker dataset:** `deanodotdotdot/mass-spec-ranker-w15-ma1a-0492` **v1** (`29` files, `w15_ma1a_joint_rxn_ema.pt` SHA `0a2d11eb8a0c...`, `coconut_glacier_parents.parquet`, `metasci_clean.parquet`, `index_np_score.npy`)
- **Profile:** `--profile w15_ma1a_0492`
- **Receipt JSON:** [`w15_ma1a_sub2_0492_submission.json`](w15_ma1a_sub2_0492_submission.json)

## Live `2x Tesla T4` Commit Smoke Verification (`--commit-smoke-n 10`)

- **Status:** `KernelWorkerStatus.COMPLETE` in `408 s` total (`290.9 s` pipeline, `276.3 s` `isomer_rank`, `10/10` ranked, `0` fallbacks).
- **MA-1A-Joint-Rxn on live Tesla T4 CUDA:** `path=/tmp/subformula_ranker_file/w15_ma1a_joint_rxn_ema.pt`, `sha256=0a2d11eb8a0c...`, `device=cuda`, `amp_dtype=torch.bfloat16`, `1,000/1,000` scored in `26.95 s` (`0` NaNs), `mode=mol_top1_pubchem`, `w_base=0.02`, `w_pub=0.35`, `h1_frac=0.25`, `pcf=True`, `ima=True`, `mean_std_ratio=1.0` (`max_abs_std_ratio_err=2.22e-16`).
- **Stack parity:** `predicted_parent_enabled=True`, `formula_rescue_enabled=True`, `multicond_specialist_enabled=False`, `bayes_allocator_enabled=False`, `deep_reach` `230/230` scored / `3` admitted (`104.67 s` CUDA), `0` warnings.
- **Submission check:** Downloaded `submission.csv` (`16,314 B`, SHA-256 `f70fcb2839b95aea...`) passed `submission.check(parse=True)` across all `400` rows.
