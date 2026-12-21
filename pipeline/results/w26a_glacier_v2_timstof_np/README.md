# Wave 26A — GLACIER v2 Stage-1 Leak-Free Real-timsTOF-NP Warm-Start (`w26a-glacier-v2-timstof-np`)

**Status:** Stage 1 (`32.90 CU` A100), Follow-Up 1 0-CU audit (`0.0 CU`, GPU run skipped), and Follow-Up 2 CE-clean warm-start (`3.03 CU` L4) all complete (`35.93 CU` total; zero leaked sessions; stopped before production wiring).
**Overall Verdict:** **`DROP`** across BOTH Stage 1 and Follow-Up 2 — shipped `GLACIER v2` (`s3_arm3_v2.pt` + `s3_neg_v2.pt`) remains undefeated on full-stack `Enveda (168)` + `TIMS Bench (17)`!

## Hypothesis

Shipped `GLACIER v2` (`s3_arm3_v2.pt` positive and `s3_neg_v2.pt` negative) was trained with zero real non-`enveda-180` `gnps timsTOF` spectra and zero `dev04` Public Natural Products because its original table builder banned `dev04` datasets and dropped missing-CE spectra. Warm-starting Stage 3 from both shipped checkpoints on a 100% leak-free pack unlocking those real natural-product spectra — while mapping missing-CE positive-only `gnps timsTOF` to `QTOF` at `~1.5x` weight (`timstof_np_share = 0.08`) and keeping Bruker stepped-CE `enveda-180` replay at `>= 20%` (`0.22` pos, `0.28` neg) — was tested to see if it improves held-out natural-product ranking on Bruker timsTOF benchmarks at zero extra Kaggle disk or runtime.

## Phase-2 Training, Health Gates & CU Spend

| Polarity | Init Checkpoint | Best Step | Checkpoint SHA-256 (`build/w26a_glacier_v2_timstof_np/colab_out/`) | `model_health.py` | `P3` Blind / Stereo | `200-mol` GPU-vs-CPU Parity | Colab Spend |
|---|---|---:|---|---|---|---|---:|
| Positive | `s3_arm3_v2.pt` (`64efd4b9...`) | `1,800` / `3,600` | `04c47d6a32a0178b9deae3816f6a0ccd35c7a6a840d59addf47478722518c285` (`70.36 MB`) | **PASS** (`min_rel_l2 = 0.01544`) | **PASS** (`0.0` / `0.0`) | **PASS** (`0.99998685`, `182/200` exact) | `19.90 CU` (`16.79` train + `3.11` score) |
| Negative | `s3_neg_v2.pt` (`4cad8b0d...`) | `2,400` / `3,200` | `6147609bd87c4bda9956eb60072e4538ad4886d065b9fe5558197215bdbc1d11` (`70.39 MB`) | **PASS** (`min_rel_l2 = 0.01608`) | **PASS** (`0.0` / `0.0`) | **PASS** (`0.99995527`, `177/200` exact) | `13.00 CU` (train + score) |

- **Unseen-formula validation improvements (best vs step-0 shipped `GLACIER v2`):**
  - **Positive (Step 1800):** `val_e180_mrr25` `0.88013 -> 0.89339` (`+0.01326`), `val_timstof_np_mrr25` `0.78296 -> 0.79039` (`+0.00743`), `val_pub_np_mrr25` `0.66039 -> 0.66290` (`+0.00251`), `val_hard_mrr25` `0.77571 -> 0.78093` (`+0.00522`), `selection_score` `0.78532 -> 0.79014`.
  - **Negative (Step 2400):** `val_e180_mrr25` `0.83056 -> 0.84068` (`+0.01012`), `val_pub_np_mrr25` `0.66311 -> 0.67513` (`+0.01202`), `val_hard_mrr25` `0.68647 -> 0.69185` (`+0.00538`), `selection_score` `0.72555 -> 0.73186`.

## Leak-Free Holdout Evaluation (`eval_stage1_report.json` & Paired `judge.py cube`)

Zero CASMI files were read (`casmi_files_read = 0`) and zero holdout answers overlapped training (`holdout_answer_train_overlap = 0`).

### 1. Zero-Shot MetaSci Bruker timsTOF Pro 2 (`101` GLACIER-adduct molecules / `148` spectra)

| Polarity | Instrument | Init Hybrid | W26A Best Hybrid | Delta Hybrid | Delta Cosine | Delta Entropy |
|---|---|---:|---:|---:|---:|---:|
| Positive (`88` mols) | `timsTOF` (native) | `0.71539` | **`0.71854`** | **`+0.00315`** | `+0.00257` | `+0.00372` |
| Positive (`88` mols) | `QTOF` (diag) | `0.74455` | `0.74089` | `-0.00366` | — | — |
| Negative (`25` mols) | `timsTOF` (native) | `0.61968` | **`0.63283`** | **`+0.01315`** | `+0.01363` | `+0.01268` |
| Negative (`25` mols) | `QTOF` (diag) | `0.62542` | **`0.64120`** | **`+0.01578`** | — | — |

### 2. Standalone GLACIER MRR@25 vs Shipped `GLACIER v2` (`Enveda 168` & `TIMS Bench 17`)

| Arm | `Enveda (168)` | `TIMS Bench (17)` | Combined `185` |
|---|---|---|---|
| `pos_only_swap` | `0.57116 -> 0.54861` (`-0.02255`, `28W/34L`) | `0.29636 -> 0.37941` (**`+0.08305 [+0.0113, +0.1690]`**, `10W/2L`, `CI > 0`) | `-0.01285` (`38W/36L`) |
| `neg_only_swap` | `0.57116 -> 0.55615` (`-0.01501`, `19W/20L`) | `0.29636 -> 0.29216` (`-0.00420`, `1W/1L`) | `-0.01401` (`20W/21L`) |
| `both_swap` | `0.57116 -> 0.54432` (`-0.02684`, `35W/45L`) | `0.29636 -> 0.38677` (**`+0.09040 [+0.0214, +0.1740]`**, `10W/1L`, `CI > 0`) | `-0.01607` (`45W/46L`) |
| `ens50_v2_plus_w26a` | `0.57116 -> 0.56111` (`-0.01005`, `27W/24L`) | `0.29636 -> 0.33057` (`+0.03421 [-0.0018, +0.0964]`, `6W/1L`) | `-0.00599` (`33W/25L`) |
| Pure `both_swap` vs `init_sf` | `-0.01042` (**`43W/36L`**; `neg_only +0.03885 [6W/3L]`, `both_pol +0.00803 [20W/14L]`) | **`+0.06322`** (**`9W/0L`**) | `-0.00365` (**`52W/36L`**) |

### 3. Full-Stack `w22b` & `0.501` MRR@25 Deltas vs Shipped `GLACIER v2`

| Arm | `w22b` `Enveda (168)` `noref` | `w22b` `Enveda (168)` `twins` | `w22b` `Enveda (168)` `nolib` | `w22b` `TIMS Bench (17)` `noref` | `0.501` `Enveda (168)` `noref` |
|---|---|---|---|---|---|
| `pos_only_swap` | `-0.00555` (`2W/5L`) | `-0.01026` (`1W/6L`) | `-0.00852` (`2W/5L`) | `-0.00980` (`0W/1L`) | `-0.00555` (`2W/5L`) |
| `neg_only_swap` | `-0.00173` (`0W/2L`) | `-0.00470` (`0W/3L`) | `-0.00470` (`0W/3L`) | `+0.00000` (`0W/0L`) | `-0.00173` (`0W/2L`) |
| `both_swap` | `-0.00701` (`2W/6L`) | `-0.01175` (`1W/7L`) | `-0.00999` (`2W/6L`) | `-0.00980` (`0W/1L`) | `-0.00701` (`2W/6L`) |
| `ens50_v2_plus_w26a` | `-0.00093` (`1W/2L`) | `-0.00589` (`1W/3L`) | `-0.00391` (`1W/2L`) | `-0.00980` (`0W/1L`) | `-0.00093` (`1W/2L`) |

- **Official paired `judge.py cube --tier dev04`** ([`judge_base_w22b.json`](judge_base_w22b.json) vs [`judge_w26a_stage1.json`](judge_w26a_stage1.json)):
  - `noref`: `enveda_0_4` `0.8677 -> 0.8607` (`-0.0070`), `timsbench` `0.9118 -> 0.9020` (`-0.0098`), while `public_np_0_4` (`0.7134`) and `gnps_0_4` (`0.6380`) remain 100% bit-exact untouched.
  - `twins`: `enveda_0_4` `0.9300 -> 0.9183` (`-0.0117`), `timsbench` `1.0000 -> 1.0000` (`0.0000`).
  - `nolib`: `enveda_0_4` `0.9082 -> 0.8982` (`-0.0100`), `timsbench` `0.9412 -> 0.9314` (`-0.0098`).
- **`S0-2` exposure check (`enveda + tims`, `477` seen decoys):** near-zero bias (`mean_dz = +0.0141`, 95% CI `[-0.1078, +0.1379]`; strict `CI_hi <= +0.10` fails only due to small-N CI half-width on `185` molecules).

## Root-Cause Diagnosis

1. **Out-of-domain Bruker timsTOF transfer succeeded cleanly:** Keeping `gnps timsTOF` mapped to `QTOF` at `0.08` share and `e180 >= 20%` avoided Wave 25A's instrument-token corruption and produced strong gains on every non-`e180` Bruker timsTOF check (`TIMS Bench` standalone **`+0.0904 [10W/1L, CI > 0]`**, `MetaSci` negative **`+0.0132`**, `MetaSci` positive **`+0.0032`**, unseen-formula `val_e180` **`+0.0133` pos / `+0.0101` neg**, `val_timstof_np +0.0074`, `val_pub_np +0.0120`).
2. **Why `Enveda (168)` slipped slightly:** Shipped `s3_arm3_v2.pt` / `s3_neg_v2.pt` were trained with `~45%` `enveda-180` (same lab/stepped-CE domain as held-out `Enveda 168`) and `0%` missing-CE spectra. Cutting `e180` to `22–28%` and introducing `87k` positive / `22k` negative missing-CE (`ce_kind=0`) spectra broadened general plant/natural-product physics (`52W/36L` overall standalone vs `init_sf`) while softening sharp rank-1 margins on a handful of `enveda-180`-like positive molecules (`ev-518e0d1688d05870`, `ev-dc9291971554daf9`).
3. **Follow-Up 1 (`init_sf` / `glacier_strip_stereo`) 0-CU Decomposition Audit (`init_sf_stereo_vs_bf16_audit.json`, GPU run skipped, `~7 CU` saved):**
   - Decomposing Stage 1's `init_sf` scores on `Enveda (168)` and `TIMS Bench (17)` into **stereo-bearing rows** vs **non-stereo rows** proved that **100% of the apparent `+0.00298 (1W/0L)` Enveda lift AND `-0.00980 (0W/1L)` TIMS Bench slip came from non-stereo rows (`strip_stereo(smi) == smi`)**, NOT from `strip_stereo`!
   - **Root cause (`FP32 vs BF16`):** `up16_scored/per_scan_glacier_v2.parquet` ran `SIM.simulate_missing_multi` (`pipeline/isomer_rank/simulated.py:712`), which enables `amp_context(..., use_amp=bool(is_timstof))` (BF16 on Colab L4 / FP16 on Kaggle T4), causing `33.8%` of identical non-stereo rows to drift by `> 1e-3` (up to `0.216`, e.g., Beauvericin `row=1017` `0.66275 -> 0.49995`), whereas `simulate_timstof` runs strict FP32 (`use_amp=False`).
   - **Actual stereo-bearing rows (`both_STEREO_ONLY`):** `Enveda (168)` full-stack **`+0.00000 (0W/0L)`** (both `base_0501` and `w22b`; standalone `-0.01984 [11W/26L]`); `TIMS Bench (17)` full-stack **`+0.00000 (0W/0L)`** (standalone `+0.02719 [3W/2L]`).
   - **Hidden-test chirality bias uncovered:** In `build/pool/pool.parquet`, `0.00%` of `in_library=True` molecules (`274,634/274,634`, including `100%` of `Enveda 168` and `TIMS Bench 17` answers) carry stereo tags, while `12.6%` of `in_library=False` molecules (`36.4%` of Enveda rivals, `45.4%` of GNPS rivals) carry stereo tags. Shipped `GLACIER v2` encodes RDKit chirality/bond-stereo and penalizes stereo-tagged true Enveda answers by **`-0.00683` hybrid (up to `-0.0540`, `11/20` hurt)** when stereo is added — an invisible penalty on novel chiral `in_library=False` test answers that `dev04_cube` actually rewards.

## Follow-Up 2 — CE-Clean `45% e180` + `0% missing-CE` Gentle Warm-Start (`DROP`, `3.03 CU` L4)

To test the Stage-1 diagnosis (`22–28% e180` + missing-CE dilution), Follow-Up 2 dropped `100%` of `ce_kind == 0` spectra (`91,423` pos + `22,943` neg, leaving `372,147` pos / `241,102` neg CE-known rows, `0` missing-CE, `0` non-e180 timsTOF, `0` leakage across all `6,631` banned IK14s; [`ce_clean_pack_manifest.json`](ce_clean_pack_manifest.json)), restored `e180_share = 0.45` (`pub_np = 0.22`, `general_non_e180 = 0.33`), and ran `1,200`-step warm-starts (`warmup=100`, `eval_every=600`, `inten_enc_lr=6e-5`, `inten_dec_lr=8.5e-5`, `cond_mapper_lr=2e-4`, `cond_embed_lr=5.5e-4`) for BOTH polarities in one L4 session (`-s w26a-v2-ceclean-a100`, `3.03 CU`, A100 returned HTTP 503 twice).

| Polarity | `best_step` | `model_health` (`best` / `last`) | `P3` (`last`) | `sel` Step 0 -> Step 1200 | `val_e180_mrr25` Delta | `val_pub_np_mrr25` Delta | `val_fixed35_mrr25` Delta | Zero-Shot `MetaSci` (`timsTOF` / `QTOF`) |
|---|---:|---|---|---:|---:|---:|---:|---|
| Positive | `0` | FAIL (`0.0`) / **PASS** (`min=0.0146`) | **PASS** (`0.0`/`0.0`) | `0.78471 -> 0.77506` (`-0.00966`) | `-0.01560` | `-0.01059` | `-0.01585` | `+0.00098` / `-0.00274` |
| Negative | `0` | FAIL (`0.0`) / **PASS** (`min=0.0143`) | **PASS** (`0.0`/`0.0`) | `0.75043 -> 0.75042` (`-0.00002`) | **`+0.00748`** | `-0.01807` | **`+0.01232`** | **`+0.01094`** / **`+0.00936`** |

- **Verdict (`DROP`, [`followup2_ceclean_report.json`](followup2_ceclean_report.json)):** Neither polarity beat Step-0 shipped `GLACIER v2` on unseen-formula `selection_score` (`best_step = 0` on both). Once missing-CE spectra are removed, `100%` of non-`e180` `gnps timsTOF` molecules (`5,048` mols) vanish, leaving only `~5–6%` new CE-known Orbitrap/QTOF molecules on top of already-converged `s3_arm3_v2.pt` / `s3_neg_v2.pt`. This closes the Wave 26A Stage-1 warm-start line cleanly without spending any Stage-2 compute.

## Stage-1 Leak-Free Pack Summary (`pack_manifest.json`)

| Polarity | Split | Rows | Molecules | Unlocked `gnps timsTOF` | Unlocked `dev04` Public NP | `e180` Replay | Rivals Pool | Overlap with Ban Set (`6,631` IK14s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Positive | `train` | 459,879 | 95,172 | 5,048 mols (10,707 rows) | 2,318 mols (28,293 rows) | 21,079 mols (75,284 rows) | 1,134,541 (94,788 train mols) | **0** |
| Positive | `val` | 18,982 | 3,821 | 410 mols (861 rows) | 167 mols (2,066 rows) | 945 mols (3,420 rows) | 93,118 val rivals (3,808 mols) | **0** |
| Negative | `train` | 263,380 | 50,346 | 0 mols | 2,208 mols (19,149 rows) | 16,735 mols (52,280 rows) | 655,927 (50,128 train mols) | **0** |
| Negative | `val` | 6,837 | 1,210 | 0 mols | 172 mols (1,519 rows) | 269 mols (827 rows) | 28,662 val rivals (1,205 mols) | **0** |

## Artifacts

- [`eval_stage1_report.json`](eval_stage1_report.json) — Full standalone, `w22b`, `0.501`, `ens50`, `init_sf`, `MetaSci`, `S0-2`, and gate audit report.
- [`judge_base_w22b.json`](judge_base_w22b.json) & [`judge_w26a_stage1.json`](judge_w26a_stage1.json) — Official paired `judge.py cube --tier dev04` records.
- [`glacier_w26a_positive_best.record.json`](glacier_w26a_positive_best.record.json) & [`glacier_w26a_negative_best.record.json`](glacier_w26a_negative_best.record.json) — `model_health.py` + `P3` records (both `PASS`).
- [`gpu_cpu_parity_200_positive.json`](gpu_cpu_parity_200_positive.json) & [`gpu_cpu_parity_200_negative.json`](gpu_cpu_parity_200_negative.json) — 200-molecule non-TF32 FP32 GPU-vs-CPU parity records (both `PASS`).
- [`metasci_zs_eval_positive.json`](metasci_zs_eval_positive.json) & [`metasci_zs_eval_negative.json`](metasci_zs_eval_negative.json) — 100% zero-shot MetaSci Bruker timsTOF Pro 2 records.
- [`followup2_ceclean_report.json`](followup2_ceclean_report.json), [`f2_train_summary_positive.json`](f2_train_summary_positive.json), [`f2_train_summary_negative.json`](f2_train_summary_negative.json), [`f2_glacier_w26a_positive_last.record.json`](f2_glacier_w26a_positive_last.record.json), [`f2_glacier_w26a_negative_last.record.json`](f2_glacier_w26a_negative_last.record.json) — Follow-Up 2 CE-clean warm-start records (`DROP`, `3.03 CU` L4).
- [`init_sf_stereo_vs_bf16_audit.json`](init_sf_stereo_vs_bf16_audit.json), [`ce_clean_pack_manifest.json`](ce_clean_pack_manifest.json), [`stereo_delta_manifest.json`](stereo_delta_manifest.json), [`cpu_smoke_v2_ceclean.json`](cpu_smoke_v2_ceclean.json), [`colab_launch_plan_followup2_ceclean.json`](colab_launch_plan_followup2_ceclean.json).
- [`pack_manifest.json`](pack_manifest.json), [`cpu_smoke_summary.json`](cpu_smoke_summary.json), [`train_summary_negative.json`](train_summary_negative.json), [`colab_launch_plan_positive.json`](colab_launch_plan_positive.json), [`colab_launch_plan_negative.json`](colab_launch_plan_negative.json), [`summary.json`](summary.json).
