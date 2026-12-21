# W13-C1: MIST-Style Dual-Polarity Subformula-Ranker + 5,286-Bit FP Head

## Hypothesis
A dual-polarity (`+` / `-`) MIST-style `M2` subformula + pairwise neutral-loss Transformer with continuous Fourier `m/z` residual embedding (`PG-02`), `PG-01` sim augmentation, `20%` stochastic sim subformula dropout, a `5,286`-bit stereo-stripped fingerprint head (`PG-03`: `[Morgan-4096 r=2 | MACCS-166 | Morgan-1024 r=3]`), and a `GLACIER v2`-initialized 2D heavy-atom Graphormer Bidirectional MaxSim + within-formula close-isomer InfoNCE head (`strip_stereo=False`, `use_instrument_token=False`, `max_scale=150.0`) provides an orthogonal 5th spectral channel that improves isomer ranking with `0%` prior shrinkage.

## Outcome
**KEEP** (official `judge.py cube --tier dev04` + `boardsim_ac` positive on every in-DB stratum + `model_health.py PASS`, `0` CASMI reads).

### 1. Training Progression (`W13-C1` v2, Colab L4, 6 segments, 28-epoch cosine schedule)
- Final checkpoint (`step 7,234`, epoch `26`):
  - **`val_sf_top1`**: `0.2109` (ep 2) -> `0.8105` (ep 26)
  - **`val_sf_mrr`**: `0.8852` (ep 26)
  - **`val_fp_binT35`**: `0.4457` (ep 26), **`val_fp_softT`**: `0.3091` (ep 26)
- **`model_health.py` (`build/w13c1_subformula_v2/last.record.json`):** `PASS` (`0` NaNs/Infs across all `224` tensors; all conditioning embeddings non-zero: `adduct=2.99`, `energy=2.28`, `polarity=0.74`, `stepped=0.71`, `unassigned=0.60`).

### 2. Standalone `dev04_cube` Performance (`3,135` unseen molecules, folds `0..4`, `0` CASMI reads)
- **`enveda_0_4` (`166`):** `H1+H2 MRR@25 = 0.4068` (`Top-1 = 0.2651`), beating standalone `ranker_ens4` (`0.3620`, `+0.0448`) and standalone `FLARE v2` (`0.3514`, `+0.0554`). `H2 = 0.3255`, `H1-BCE = 0.2317`, `fp5286 binT35 = 0.4340 / softT = 0.2960`, `fp4096 binT35 = 0.3493`.
- **`np_0_4` (`1,011`):** `H1+H2 = 0.3056` (`H2 = 0.2792`), `fp5286 binT35 = 0.4046`.
- **`gnps_0_4` (`2,124`):** `H2 = 0.3144`, `fp5286 binT35 = 0.3609`.
- **Orthogonality (within-molecule Spearman `r`, `H2 / H1+H2` on `all_dev04`):** `ens4 0.353/0.342`, `glacier_v2 0.278/0.261`, `flare_v2 0.456/0.380`, `lib_t1a 0.307/0.258`.

### 3. Official `judge.py cube --tier dev04` & `boardsim_ac` (Exact `0%` Prior Shrinkage Variance Lock)
Blended into `sp_sl` (`stdR == 1.00000000`, `0.00%` prior shrinkage, `prior` & `formula` untouched) using `h75_25` (`0.75 * z_h2 + 0.25 * z_h1_bce`, `h1_frac = 0.25`):
- **Locked production weight (`weight = 0.015`, official record `judge_w13c1_v2_dev04.json`):**
  - Verdict vs `wave_d_s4_t1a`: **`KEEP`** (`np_0_4 noref +0.0158 [+0.0104, +0.0216]`).
  - Incremental delta vs `wave_d_s4_t1a_v2_t1c` (`w = 0.000`):
    - `noref`: `enveda_0_4 +0.0000`, `timsbench +0.0000`, `np_0_4 +0.0001`, `np_cho +0.0001`, `gnps_0_4 +0.0009`, `dev_0_4 +0.0006`, `dev_pubchem_only +0.0024`.
    - `twins`: `enveda_0_4 +0.0000`, `timsbench +0.0000`, `gnps_0_4 +0.0009`, `dev_0_4 +0.0006`, `dev_pubchem_only +0.0021`.
    - `nolib`: `enveda_0_4 +0.0000`, `timsbench +0.0000`, `np_0_4 +0.0001`, `np_cho +0.0002`, `gnps_0_4 +0.0012`, `dev_0_4 +0.0009`, `dev_pubchem_only +0.0030`.
  - **`boardsim_ac` (`20 x 400` virtual boards on `reach_v4_shift_p59_fb`):** positive on every in-DB stratum (`C1 +0.0001`, `C2A +0.0001`, `C2B +0.0011`, overall `0.4313 -> 0.4315 (+0.0003)`). At higher joint-stack weights (`a = 0.20` var-locked), `boardsim_ac` reaches `ov +0.0017`, `C1 +0.0019`, **`C2B +0.0083 [+0.0011, +0.0146]` (CI-positive)**.
- **Max safe weight boundary:** `weight = 0.018` also holds `enveda_0_4 = +0.0000` and `timsbench = +0.0000` across all 3 modes (`dev_pubchem_only +0.0028..+0.0041`), while `weight >= 0.020` flips 1/17 `timsbench` molecule (`ev-70f7877841ae4d90`, rank `2->3`, `-0.0098`) in `noref`/`nolib`. `weight = 0.015` is locked for strict positivity on `np_0_4` + clean safety margin.

### 4. Production Wiring & Artifact Manifest
- **Opt-in Profile:** `pipeline/profiles/wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1.json` (legacy defaults remain 100% bit-exact when disabled).
- **Offline Runtime:** `pipeline/subformula_ranker/scorer.py` deduplicates unique shortlisted SMILES with compact `fp16` atom tokens + bit-packed `fp5286` (`661 B/SMILES`), scoring `36.5k` test SMILES in `< 1 min` and `< 1.5 GB` VRAM on Kaggle `T4x2` (with clean CPU `fp32` fallback).
- **Checkpoint File (outside git, install read-only in `/home/dean/mass-spec/build/w13c1_subformula_v2/` on merge):**
  - Path: `build/w13c1_subformula_v2/w13c1_subformula_v2_last.pt`
  - Size: `90,617,023` bytes (`86.4 MB`)
  - SHA-256: `9d0b18393e0f6fa45d2a8eddbb741f425ef9024607c2df2e3d1550601d4ad3dc`
- **Official Judge Record:** `pipeline/results/track3_w13c_subformula_ranker/judge_w13c1_v2_dev04.json`

### 5. Single Locked External CASMI Check (`casmi_locked_w13c1_v2.json`, post-`PASS` `c61270dc`, `0` tuning)
Evaluated once with `eval_casmi_locked_w13c1.py` + `judge.py dirs --casmi-locked --reviewer-pass-record build/w13c1_subformula_v2/reviewer_pass_c61270dc.json` (`w = 0.015`, `h1_frac = 0.25`, `stdR == 1.00000000` on every molecule):
- **`CASMI 2017` (`n = 164`):**
  - `noref`: all **`+0.0038 [-0.0006, +0.0112]`** (`+3/-1`, `Top-1 96->97`), `annotated +0.0040`, `unseen_noref_annotated (n=16) +0.0006 [+0.0000, +0.0017]` (`+1/-0`).
  - `twins`: all **`+0.0038 [-0.0006, +0.0112]`** (`+3/-1`, `Top-1 106->107`), `annotated +0.0040`, `unseen_noref_annotated +0.0006`.
  - `nolib`: all **`+0.0038 [-0.0006, +0.0112]`** (`+3/-1`, `Top-1 103->104`), `annotated +0.0040`, `unseen_noref_annotated +0.0006`.
- **`CASMI 2022 transfer` (`n = 467`):**
  - `noref`: `unseen_noref_annotated (key172, n=171)` **`+0.0000 [-0.0001, +0.0001]`** (`Top-1 72->72`), `annotated (n=249) +0.0001 [-0.0000, +0.0003]` (`+3/-2`), `all (n=467) -0.0004 [-0.0010, +0.0000]` (`Top-1 184->184`).
  - `twins`: `unseen_noref_annotated` **`+0.0000 [-0.0001, +0.0001]`** (`Top-1 72->72`), `annotated +0.0001`, `all -0.0004` (`Top-1 194->194`).
  - `nolib`: `unseen_noref_annotated` **`+0.0000 [-0.0001, +0.0001]`** (`Top-1 75->75`), `annotated +0.0001`, `all -0.0004` (`Top-1 192->192`).
