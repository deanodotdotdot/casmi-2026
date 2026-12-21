# Wave 14 Authorized Kaggle Submission #1 of 3: `unannotated-db-at-place` Probe (`59413117`)

This submission runs the `T02` zero-noise additive probe `--probe unannotated-db-at-place` on the co-best `0.492` profile (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`, commit `98230193`) to measure the exact hidden-board `Class 2B` (unannotated PubChem-only DB) contribution ahead of `T35`, `T37`, and `T34`.

## Submission Details

- **Submission ref:** `59413117` (`SubmissionStatus.COMPLETE`, **public score `0.053`**, submitted `2026-12-05T23:59:20Z`; `T02` `M6` joint solver predicted `0.0460` -> implies **`w_C2B ≈ 0.053 / 0.4012 = 13.2%`** of the hidden test board is Class 2B unannotated DB)
- **Notebook:** `deanodotdotdot/mass-spec-pipeline-submit-w14-probe-c2b` **v2** (`enable_gpu: true`, `--commit-smoke-n 5`; v1 wedged in `QUEUED`, v2 ran immediately and completed cleanly)
- **Code dataset:** `deanodotdotdot/mass-spec-pipeline-code-w14-probe-c2b` **v1** (`code.zip` `1,366,338 B`, SHA-256 `5b1581db7b10359c2f98cb1b23fa01a6382a574f0aa1437dacadf1ca62df636b`, `228` files, clean `98230193`)
- **Ranker dataset:** Reused `deanodotdotdot/mass-spec-ranker-w13c1-p59v2` **v1** untouched (zero giant dataset re-upload)
- **Profile & probe:** `--profile wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1 --probe unannotated-db-at-place`
- **Receipt JSON:** [`w14_sub1_probe_c2b_submission.json`](w14_sub1_probe_c2b_submission.json)

## Verification

- **Local unit tests:** `pipeline/tests/test_w14_lb_probes.py` — 19/19 passed.
- **Local real-parquet check:** Verified `submission.guesses(..., probe="unannotated-db-at-place")` end-to-end against real `ranked.parquet` + `formula_to_isomer/candidates.parquet` (`400/400` molecules with unannotated DB slots, `8,116` kept at exact rank).
- **Kaggle v2 commit smoke (`--commit-smoke-n 5`, `2× Tesla T4`):**
  - Completed in `380 s` total (`238.1 s` pipeline, `222.1 s` `isomer_rank`, `5/5` ranked, `0` fallbacks).
  - `W13-C1` Subformula-Ranker scored `500/500` on CUDA (`stdR=1.000000`, `22.31 s`); `deep_reach` scored `112/112` on CUDA (`87.21 s`).
  - Probe log: `A PROBE (unannotated-db-at-place): 5/5 molecules with unannotated DB slots (101 kept at exact rank); guesses per molecule {25: 5}`.
  - Downloaded `submission.csv` (`9,820 B`, SHA-256 `f0aeb94b682e962d3399e3f9870c56a80e73d699d968598078bf6b56fa1cc407`) passed `submission.check(parse=True)`.
- **CASMI reads:** `0`.

## Proposed `pipeline/deploy/SUBMISSIONS.md` Row (for Integrator)

| date (UTC) | notebook version | commit | what it is | public score |
|---|---|---|---|---:|
| 2026-12-05 23:59 | 2 of `mass-spec-pipeline-submit-w14-probe-c2b` (v1 wedged in `QUEUED`) | `98230193` (`main`, profile [`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1.json`](../profiles/wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1.json); record [`w14_sub1_probe_c2b_submission.json`](../results/w14_sub1_probe_c2b/w14_sub1_probe_c2b_submission.json)) | **a probe, not a ranking (`--probe unannotated-db-at-place`, Wave 14 Authorized Submission #1/3)**: exact `0.492` `w13c1-p59v2` pipeline (`59382872`) unchanged, keeping only unannotated non-promoted DB candidates at their exact emitted ranks `1..25` (16–88 Da fillers elsewhere) to measure zero-noise hidden-board `Class 2B` share. Code dataset `mass-spec-pipeline-code-w14-probe-c2b` v1 (`code.zip` `1.37 MB`, clean `98230193`), reused `mass-spec-ranker-w13c1-p59v2` v1. Commit smoke (`--commit-smoke-n 5`, `2× T4`, `380 s` total / `238.1 s` pipeline, `5/5` ranked, `0` fallbacks, `101` unannotated DB slots kept at exact rank, `submission.check(parse=True)` PASS). Submission 59413117 (`w_C2B ≈ 13.2%` vs `M6` predicted `0.0460`) | 0.053 |
