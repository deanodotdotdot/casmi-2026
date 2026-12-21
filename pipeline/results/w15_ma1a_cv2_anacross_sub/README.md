# Wave 15 Stacked Kaggle Submission: `w15-ma1a-cv2-anacross` (`59504391`)

This submission stacks both Wave 15 orthogonal upgrades cleanly onto our proven `0.492` co-best base (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`: `#59v2` + `#22` on, no `T08`, no `T35`, profile [`w15_ma1a_cv2_anacross_0492.json`](../../profiles/w15_ma1a_cv2_anacross_0492.json), clean `main` commit `5cf6f4e5`):

1. **`MA-1A-Joint-Rxn` inside `combiner_v2` (dropping `flare_v1`):** `w15_ma1a_joint_rxn_ema.pt` (SHA-256 `0a2d11eb8a0c…`, pure Head-2 `h1_frac = 0.0`, `T07 pcf+ima = True`) at `30%` weight inside [`combiner_v2_ma1a_w30.json`](../w15_ma1a_combiner_v2/combiner_v2_ma1a_w30.json) (SHA-256 `db57cd96…`), omitting redundant `flare_v1` (`-381.3 MB`) with the strictly gated Track 2 specialist `flare_v1 -> flare_v2` fallback.
2. **`F7-AnaCross` 2-seed relative-spectrum comparator:** `anacross_seed1.pt` (`22a796a8…`) + `anacross_seed2.pt` (`950ea268…`) with `ref_structs_v1.parquet` (`8bf7be6e…`) and `ref_meta.npz` (`28b0618b…`), variance-lock blended at `anacross_weight = 0.25` (`raw` mode, exact `stdR == 1.0`, `0%` prior shrinkage).

## Submission Details

- **Submission ref:** `59504391` (`SubmissionStatus.PENDING` at submit, `2026-12-07T18:03:10Z`, `2` daily slots remaining)
- **Notebook:** `deanodotdotdot/mass-spec-pipeline-submit-w14-fast-bundle` **v7** (`--notebook-variant w14-fast-bundle`, `enable_gpu: true`, `--commit-smoke-n 10`)
- **Code dataset:** `deanodotdotdot/mass-spec-pipeline-code-w15-ma1a-anacross` **v1** (`code.zip` `1.65 MB`, SHA-256 `10418a46…`, `264` files, clean `5cf6f4e5`)
- **Ranker dataset:** `deanodotdotdot/mass-spec-ranker-w15-ma1a-anacross` **v1** (`32` manifest files, `3.4 GB`, `flare_v1_last.pt` omitted)
- **Receipt JSON:** [`w15_ma1a_cv2_anacross_submission.json`](w15_ma1a_cv2_anacross_submission.json)
- **Local 5-mol smoke receipt:** [`smoke_5mol_stacked.json`](smoke_5mol_stacked.json)

## Live `2× Tesla T4` Commit Smoke Verification (`--commit-smoke-n 10`)

- **Status:** `KernelWorkerStatus.COMPLETE` in `470 s` total (`318.4 s` pipeline, `305.9 s` `isomer_rank`, `10/10` ranked, `0` fallbacks).
- **`flare_v1` dropped:** only `flare_v2_ema.pt` loaded (`7.21 s` on `cuda:0, cuda:1`, `1,000/1,000` scored, `0` unsimulable).
- **`MA-1A-Joint-Rxn` -> `combiner_v2` on live CUDA:** `head=h2`, `h1_frac=0.0`, `pcf=True`, `ima=True`, `1,000/1,000` scored in `27.31 s` (`0a2d11eb8a0c…`); 4-ch `combiner_v2` (`db57cd96…`) combined `10/10` molecules in `0.0 s`.
- **`F7-AnaCross` on live CUDA:** `device=cuda`, `dtype=torch.bfloat16`, `spread_ratio=1.018` (`<= 1.25`), `40` contexts / `1,880` jobs / `976` of `1,000` rows covered, `mean_std_ratio=1.0` (`max_abs_std_ratio_err=2.22e-16`) in **`37.52 s` total (`11.00 s` GPU scoring)** — projecting cleanly to ~125 min (400 mols) / ~215 min (1,200 mols) well under the 540 min Kaggle GPU limit.
- **Track 2 `deep_reach`:** `predicted_parent_enabled=True`, `formula_rescue_enabled=True`, `230/230` scored / `4` admitted (`local_spec_regio=3, local_spec_mmp_seed=1`) in `99.35 s` on CUDA.
- **Submission check:** Downloaded `submission.csv` (`16,234 B`, SHA-256 `55277d8c…`) passed `submission.check(parse=True)` across all `400` rows with `0` pipeline warnings.
