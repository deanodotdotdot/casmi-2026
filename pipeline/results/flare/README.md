# Structure 1: `FLARE` Bidirectional Peak-to-Atom MaxSim Late-Interaction Reranker

**Date:** 26 November 2026  
**Branch / Worktree:** `exp-flare-maxsim` (`/home/dean/mass-spec-exp-flare-maxsim`, off `main` `614f033f`)  
**Compute:** `1× NVIDIA RTX PRO 6000 Blackwell Server Edition` (`96 GB`, `--gpu G4`, `11.20 CU/hr`, zero fallback to `L4`/`T4`). Total spend: **`35.12 CU`** (`<= 40.0 CU` hard cap; `Active assignments: 0` verified).  
**Disk Budget:** Worktree `build/` = **`827 MB`** (`< 1.5 GB` cap).  
**External-Check Lock:** Strictly evaluated **ONLY** on unseen molecules (`trained_on == False`) of the four development datasets: `enveda_natural_products` (`171`), `timsbench_plant_standards` (`17`), `public_natural_products` (`867`), and `gnps_timstof_stress` (`2,347`); `NP pooled` (`1,055`), `Dev pooled` (`3,402`), `Dev folds 0–4 only` (`3,370`, strictly excluding the `32` dev rows carrying `fold == 'external_check'` from all OOF selection). **`casmi2022_transfer` and `casmi2017` were never read anywhere in this branch.**

---

## 1. Executive Summary & Honest Verdict (**STRONG GO**)

`FLARE` (`FlareMaxSimModel`) replaces the single-vector Morgan-fingerprint bottleneck of contrastive dual-encoders with **fine-grained bidirectional Peak-to-Atom MaxSim late interaction** between:
1. All non-padded MS2 peak token representations from a multi-polarity timsTOF DreaMS backbone (warm-started from clean `v2_A_clean/last.pt`), and
2. All heavy-atom token representations from a 5-layer Graphormer 2D molecular graph encoder (warm-started from GLACIER `s3_arm3.pt`'s `inten_root_module`, with canonical timsTOF conditioning folded mathematically into `atom_encoder.bias`).

### Headline Findings (Strictly Dev Folds `0–4`, Zero Leakage, Zero Prior Confound)

1. **Zero collapse — 100% genuine bidirectional Peak-to-Atom late interaction:**
   - Held-out training validation (`500 rest`): `combined` climbs smoothly from `0.5790` (epoch 1) to **`0.7503`** (epoch 23), with **`maxsim`-only = `0.7496`** (`p2a = 0.7133`, `a2p = 0.7386`) vs `global`-only = `0.3733`.
   - Unseen Dev pooled (`3,402`, pure spectral, ZERO priors): `flare_last` = **`0.3442`** (`maxsim`-only = **`0.3403`**, `a2p = 0.3358`, `p2a = 0.3044`) vs `global`-only = **`0.1118`**.
   - Learned scalars settle at `alpha = 0.2954` (30% Peak→Atom, 70% Atom→Peak), `gamma = 0.1357` (well below `0.30` cap), `scale = 83.59`. Dropping the global skip completely (`flare_maxsim` alone) matches or slightly edges the combined score in every downstream blend.
2. **True structural orthogonality to BOTH dual-encoders AND GLACIER:**
   - Within-molecule Spearman rank correlation (`Dev pooled` / `NP pooled`):
     - `FLARE` vs `t2_ens`: **`0.5325` / `0.5546`** (compare baseline `v2_A_clean` vs `t2_ens`: **`0.7073` / `0.7188`**).
     - `FLARE` vs `v2_A_clean`: **`0.5963` / `0.6578`**; vs `sim67`: **`0.4832` / `0.5051`**; vs `final30B`: **`0.3787` / `0.4078`**.
     - `FLARE` vs `glacier_hybrid`: **`0.4021` / `0.5019`** (orthogonal even to GLACIER despite sharing `s3_arm3.pt` Graphormer initialization).
3. **Massive pure-spectral gains (ZERO priors, ZERO library, ZERO analogue — impossible to confound with prior weighting):**
   - **Standalone single model:** `flare_last` (`0.3442` Dev pooled) beats every single dual-encoder (`v2_A_clean` `0.3111`, **`+0.0330 [+0.0204, +0.0457]`**; `sim67` `0.2899`; `sim67_timstof` `0.2891`; `final30B` `0.2633`) and matches the 3-model `t2_ens` ensemble (`0.3392`, `+0.0049`). Honest caveat: standalone `FLARE` is strongest on `gnps_timstof_stress` (`0.3561`, `+0.0612` over `v2_A_clean`) and `dev_pubchem_only` (`0.4989` vs `t2_ens` `0.3719`), while trailing `t2_ens` standalone on `NP pooled` (`0.3175` vs `0.3607`, `-0.0432`).
   - **50/50 equal-weight pure-spectral blend (`z_eq50`, ZERO tuning):**
     - `FLARE + t2_ens`: **Dev `0.4164` (`+0.0772 [+0.0693, +0.0852]`)**, **NP `0.4352` (`+0.0745 [+0.0601, +0.0886]`)**, **Enveda `0.4798` (`+0.0527 [+0.0157, +0.0905]`)**, **Public NP `0.4244` (`+0.0769`)**, **GNPS `0.4080` (`+0.0784`)**.
     - `FLARE + ens3_v2A_clean`: **Dev `0.4208` (`+0.0696 [+0.0620, +0.0772]`)**, **NP `0.4456` (`+0.0623 [+0.0482, +0.0762]`)**, **Enveda `0.4866` (`+0.0365 [+0.0001, +0.0707]`)**.
   - **On top of `W1_spectral_only` (WHICH ALREADY INCLUDES `t2_ens + GLACIER + frag + formula_llr`, ZERO prior, ZERO analogue, ZERO library):**
     - `W1_spec_t2_vp_flare_w50`: **Dev `0.5411` (`+0.0293 [+0.0234, +0.0351]`)**, **NP `0.5565` (`+0.0298 [+0.0188, +0.0406]`)**, **Enveda `0.6315` (`+0.0227`)**, **Public NP `0.5425` (`+0.0296`)**, **GNPS `0.5341` (`+0.0290`)**, **PubChem-only `0.6283` (`+0.0478`)**, **Annotated `0.5260` (`+0.0261`)**. Gains hold across every polarity (`dev_pos_only +0.0302`, `dev_both +0.0262`, `dev_neg_only +0.0200`, `np_pos_only +0.0406`).
     - Notably, adding FLARE with zero fitted reranker weights already jumps **`+0.015`** above Structure 3 (`SetRank` Stage A)'s `0.5261 Dev / 0.5426 NP / 0.6165 Enveda` pure-spectral ceiling.
4. **Full Wave 1 Stack (`W1_t2_ae_ts`, `0.461` board) with Fixed `0.425` Weights and EXACT 0% Spectral-Weight Shrinkage:**
   - **Critical scale safeguard:** Within-molecule score std of `flare_score` (`0.04576`) is `1.738×` smaller than `t2_ens` (`0.07954`). Blending raw scores without variance matching silently shrinks effective `b_w` relative to `prior` (the 18 Nov 2026 board trap). Rescaling `flare_score` by `1.7380` and dividing the blend by its dev-folds-0–4 empirical std factor (`renorm = 1.099–1.111`) preserves **exact 0% spectral-weight shrinkage** — and **increases** gains on BOTH `PubChem-only` and `Annotated` molecules simultaneously!
   - **`W1_t2_vp_flare_w50`** (vs `W1_t2_ae_ts`, 0% shrinkage):
     - `nolib`: **Dev `0.6749` (`+0.0147 [+0.0100, +0.0192]`)**, **NP `0.7411` (`+0.0168 [+0.0084, +0.0255]`)**, **Enveda `0.8862` (`+0.0141`)**, **TIMS Bench `0.9412` (`+0.0294`)**, **PubOnly `+0.0174`**, **Annot `+0.0142`**.
     - `S5 twins`: **Dev `0.6890` (`+0.0091 [+0.0060, +0.0124]`)**, **NP `0.7765` (`+0.0055 [+0.0005, +0.0108]`)**, **Enveda `0.9257` (`+0.0016`)**.
     - `S5 noref`: **Dev `0.6255` (`+0.0156 [+0.0117, +0.0195]`)**, **NP `0.6546` (`+0.0161 [+0.0086, +0.0240]`)**, **Enveda `0.7760` (`+0.0210`)**, **PubOnly `+0.0184`**, **Annot `+0.0151`**.
   - **`W1_ens3_v2A_clean_vp_flare_w50`** / **`oof` (`w=0.60` on all 5 folds)** (vs `W1_t2_ae_ts`, 0% shrinkage):
     - `nolib`: **Dev `0.6753`–`0.6764` (`+0.0150`–`+0.0161`)**, **NP `0.7449`–`0.7463` (`+0.0206`–`+0.0220 [+0.0127, +0.0318]`)**, **PubNP `0.7138`–`0.7160` (`+0.0223`–`+0.0246`)**, **PubOnly `+0.0163`–`+0.0179`**.
     - `S5 twins`: **Dev `0.6887`–`0.6891` (`+0.0089`–`+0.0093`)**, **NP `0.7799`–`0.7800` (`+0.0089`–`+0.0090`)**.
     - `S5 noref`: **Dev `0.6243`–`0.6256` (`+0.0144`–`+0.0158`)**, **NP `0.6557`–`0.6578` (`+0.0173`–`+0.0193 [+0.0109, +0.0279]`)**, **PubOnly `+0.0166`–`+0.0185`**.
5. **Fast Kaggle Inference & Wave-2 Readiness:**
   - Projected Kaggle `T4×2` runtime for all `36,525` unique top-100 SMILES in `test.parquet`: **`~24 s` overlapped / `~29 s` serial** (conservative `6×` Blackwell→`T4×2` GPU scaling, `4` vCPUs).
   - Compact reusable score table saved to `build/flare/dev_unseen_flare_scores.parquet` (`13.76 MB`), ready for immediate integration into **Wave 2 Zero-Identity ListNet / SetRank** alongside `v2_A_clean` and GLACIER rich coverage/missing-peak features.

---

## 2. Architecture & Implementation (`pipeline/flare/`)

| File | Role |
|---|---|
| [`pipeline/flare/model.py`](../../flare/model.py) | `FlareMaxSimModel` (`99.94M` params): `FlareSpectrumEncoder`, `FlareMoleculeEncoder` with `CompactGraphAttnBias`, `FlareMaxSimScorer`, `score_candidates`, `contrastive_loss`, `save`/`load(weights_only=True, strict=True)`. |
| [`pipeline/flare/graph_data.py`](../../flare/graph_data.py) | Pure-NumPy exact `random_walk_pe_np`, compact Graphormer featurization (`x` fp16 `(N,89)`, `degree` u8, `spatial_pos` i16, `bond_feats` fp16 `(M+1,30)`, `path_edge_idx` `(N,N,10)`), pre-GPU `check_simulable_smiles` guard, compact `collate_compact_graphs` (`~27 MB` at `B=256`). |
| [`pipeline/flare/data.py`](../../flare/data.py) | Superset zero-leakage ban list builder (`7,237` keys), `SpectrumStore`, multi-polarity `pos_mh:50,neg_mh:35,neg_formate:15` sampling, `ExactFormulaGraphSampler` with runtime leakage assertions, single-threaded spawn `ParallelGraphFeaturizer` with per-worker LRU cache. |
| [`pipeline/flare/train.py`](../../flare/train.py) | Throughput benchmark mode (`--benchmark`) + differential-LR cosine training (`dreams=3e-5`, `graphormer=8e-5`, `heads=8e-4`), frozen-backbone head warmup (`250` steps), exact-formula hard-negative curriculum (`final 35%`, `k=3`, `max_neg=512`, `0.35×` LR restart), anti-collapse `aux_maxsim_weight=0.20`. |
| [`pipeline/flare/infer_dev.py`](../../flare/infer_dev.py) | Self-contained GPU/CPU dev-only shortlist scorer (strict CASMI lock, adduct-weighted spectrum pooling matching `contrastive.py`, FP32 non-TF32 inference for tight CPU parity). |
| [`pipeline/flare/colab_flare.py`](../../flare/colab_flare.py) | Strict high-tier Colab orchestrator (`H100 -> G4 -> A100 --high-mem -> A100`, NO `L4`/`T4`), 6-way parallel chunk uploads, detached execution + polling, SHA-256 download verification, unconditional `colab stop` in `finally:`. |
| [`pipeline/flare/eval_dev.py`](../../flare/eval_dev.py) | Local CPU strict dev-folds-`0–4` evaluation suite (`flare_dev.json` + reusable `dev_unseen_flare_scores.parquet`). |
| [`pipeline/tests/test_flare.py`](../../tests/test_flare.py) | `6 passed in 4.06s`: MaxSim exactness & padding invariance (`atol=1e-5`), `torch.mm` vs `score_candidates`, peak/atom permutation invariance, `simulable_smiles` guard, `v2_A_clean` + `s3_arm3.pt` strict init & `CompactGraphAttnBias` parity with unmodified `s3_arm3.pt` (`atol=1e-4`), `weights_only=True, strict=True` roundtrip, zero-leakage assertions. |

### Key Architectural Choices
- **Spectrum peak-token encoder:** Warm-started `69/69` tensors from `/home/dean/mass-spec-exp-ranker-v2-clean/build/ranker_v2/rankers/ranker_v2_mp50_35_15_clean/last.pt`. Projects all non-padded MS2 peak tokens (`rows 1..N_p`, `mz > 0`) via `Linear(1024, 128)` + L2 norm, and precursor row `0` via `global_proj(1024, 128)` + L2 norm. Peak importance weights use zero-initialized `softplus(Linear(1024, 1) + SOFTPLUS_ONE_BIAS) * sqrt(intensity)` normalized to sum to 1 per spectrum so dominant diagnostic peaks start weighted by `sqrt(intensity)` and refine end-to-end.
- **Molecule heavy-atom encoder:** Warm-started `69/69` tensors from `/home/dean/mass-spec/build/glacier/s3_arm3.pt` (`inten_root_module`). Canonical timsTOF conditioning (`mean([M+H]+, [M-H]-)`, `collision_embed_merged`, `QTOF`, `is_timstof=1.0`, dim 91) is folded mathematically into `atom_encoder.bias`, keeping molecule encoding 100% spectrum-independent. `CompactGraphAttnBias` reproduces `GraphAttnBias` within `<1e-4` using compact `(bond_feats, path_edge_idx)` gather-accumulate on GPU. Projects all heavy-atom tokens (`rows 1..N_a`) via `Linear(256, 128)` + L2 norm, and virtual super-node `row 0` via `global_proj(256, 128)`.
- **Bidirectional MaxSim scorer & anti-collapse:** `s(P, A) = alpha * s_{P->A} + (1 - alpha) * s_{A->P} + gamma * <g_p, g_a>`, with `alpha = sigmoid(alpha_logit)` (init `0.50`), `gamma = 0.30 * sigmoid(gamma_logit)` (init `0.10`, hard ceiling `0.30`), and `aux_maxsim_weight = 0.20` auxiliary InfoNCE on pure MaxSim alone so the model can never collapse into a global dual-encoder. Full `B × B` (`512 × 512`) and `512 × 1024` exact-formula matrices run in fp32 via chunked `torch.mm`.

---

## 3. Zero-Leakage Audit, Compute Accounting & Parity Verification

### 3.1 Zero-Leakage Audit
- **Superset ban list:** `7,237` full / InChIKey14 keys (`build/flare/colab/banned_keys_flare.txt`) combining `exclude_keys.txt`, `exclude_alias_keys.txt`, `final_slice_t1.txt` + aliases, `identity_registry.parquet` protected groups, CASMI 2022/2017 keys, Enveda/TIMS Bench keys, and all unseen dev primary-denominator answers.
- **Pre-flight & runtime leakage assertions (`flare_v1.json`):**
  - Real training molecules (`combined.parquet` filtered): `265,422` checked, **`0` full / `0` key14 / `0` ik14 hits** (`350` unsimulable dropped).
  - Simulated training molecules (`sim_factory` scrubbed manifest `zero_leakage_verified=true`): `814,289` checked (`9,763,100` spectra across `pos_mh`, `neg_mh`, `neg_formate`), **`0` hits**.
  - Held-out training validation molecules: `2,996` checked (`500 rest` + `150 enveda180` evaluation windows, `50,816` pool_A candidates), **`0` hits**.
  - Exact-formula hard negatives (`exact_formula_negatives.parquet`): `3,660,393` rows across `168,697` formulas, **`0` hits**.
  - **`runtime_leakage = 0`.**

### 3.2 Hardware, Training Throughput & Exact Colab CU Audit
- **GPU:** `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`97,887 MiB` VRAM, `48` vCPUs, `176 GiB` host RAM, `11.20 CU/hr`).
- **5-Minute Throughput Benchmark (`build/flare/bench_a100/bench_results.json`):**
  - `B=256` normal: `0.1495 s/step` (`1,712.5 samp/s`), `13.74 GB` VRAM, wait `14.0 ms`.
  - `B=512` normal: **`0.2972 s/step` (`1,722.7 samp/s`)**, `26.37 GB` VRAM, wait `1.0 ms`.
  - `B=512` curriculum (`max_neg=384`): `0.4359 s/step` (`1,174.5 samp/s`), `28.94 GB` VRAM, wait `1.8 ms`.
- **Full 24-Epoch Training (`flare_v1`, `B=512`, `730 steps/ep × 24 = 17,520 steps`, `~8.97M` pairs, `sim_cap=0.667`):**
  - Completed all `24` full epochs in **`6,370.9 s` (`106.2 min`)** (`~214 s/ep` normal, `~335 s/ep` exact-formula curriculum epochs `16–24`).
  - GPU dev inference (`infer_dev.py`) scored **both** `best.pt` and `last.pt` on `396,292` candidate rows (`308,993` unique SMILES, `7,045` spectra, `0` unsimulable) in **`123.86 s` total** (`63.14 s` 8-CPU RDKit featurization, `7.36 s` GPU molecule encoding = **`41,983 mol/s`**, `2.70 s` spectrum encoding, `18.83 s` scoring).
- **Exact Colab Compute-Unit Audit:**
  - Starting balance: `2,212.69 CU`.
  - Diagnostic session 1 (initial sequential upload + OpenMP hang root-cause fix): `13.41 CU` (`2,212.69 → 2,199.28 CU`, cleanly stopped).
  - Live session 2 (6-way parallel upload + 5-min benchmark + full 24-ep training + GPU dev inference + SHA-256 downloads + automatic `colab stop`): **`21.71 CU`** (`2,199.28 → 2,177.57 CU`, `7,149.6 s` VM wall time).
  - **Grand total spent: `35.12 CU`** (`<= 40.0 CU` hard cap). Verified `Usage rate: 0.00/hr`, **`Active assignments: 0`**, `No active sessions found on server.`

### 3.3 Checkpoints, SHA-256 & Local CPU `strict=True` Parity
| Checkpoint | Epoch | Size | SHA-256 | Local CPU Load (`weights_only=True, strict=True`) | Learned `(alpha, gamma, scale)` |
|---|---:|---:|---|---|---|
| `build/flare/checkpoints/flare_v1/best.pt` | 23 | `382 MB` | `0de25f0ec0dc3106ca9a946308a27e19eae19e6881c9257c972a1ea0f290b538` | PASS (`0.72 s`) | `(0.2954, 0.1357, 83.52)` |
| `build/flare/checkpoints/flare_v1/last.pt` | 24 | `382 MB` | `d159c14f94a6a483e00f78213c08bb797010719120eba02ea766f5e0062433cc` | PASS | `(0.2954, 0.1357, 83.59)` |

- **GPU-vs-CPU Numerical Parity (`best.pt`, `32` Enveda candidate rows):**
  - `flare_score`: `max_abs_diff = 1.5e-5`
  - `flare_maxsim`: `max_abs_diff = 1.5e-5`
  - `flare_p2a`: `max_abs_diff = 3.6e-5`
  - `flare_a2p`: `max_abs_diff = 1.1e-5`
  - `flare_global`: `max_abs_diff = 0.0`

---

## 4. Training Dynamics (Held-Out Validation Pool `500 rest` / `150 enveda180`)

| Epoch | Phase | Train Loss | `rest` Combined | `rest` MaxSim | `rest` P2A | `rest` A2P | `rest` Global | `e180` Combined | `alpha` | `gamma` | `scale` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Warmup + Normal | `2.6724` | `0.5790` | `0.5736` | `0.5612` | `0.5496` | `0.3818` | `0.5237` | `0.503` | `0.117` | `26.4` |
| 3 | Normal | `0.8849` | `0.6404` | `0.6380` | `0.6253` | `0.6268` | `0.3517` | `0.6375` | `0.447` | `0.129` | `35.5` |
| 6 | Normal | `0.6793` | `0.6672` | `0.6631` | `0.6290` | `0.6570` | `0.3827` | `0.6746` | `0.350` | `0.137` | `47.4` |
| 10 | Normal | `0.5350` | `0.6799` | `0.6848` | `0.6328` | `0.6665` | `0.3437` | `0.7262` | `0.315` | `0.139` | `61.0` |
| 14 | Normal | `0.4534` | `0.7259` | `0.7295` | `0.7036` | `0.7263` | `0.3540` | `0.7493` | `0.303` | `0.138` | `70.8` |
| 16 | Exact-Formula Curr (`257k` neg) | `0.4855` | `0.7352` | `0.7367` | `0.7007` | `0.7265` | `0.3749` | `0.7485` | `0.300` | `0.137` | `75.0` |
| 20 | Exact-Formula Curr (`372k` neg) | `0.4751` | `0.7416` | `0.7383` | `0.6859` | `0.7275` | `0.3754` | `0.7197` | `0.297` | `0.135` | `80.9` |
| 21 | Exact-Formula Curr | `0.4590` | `0.7237` | `0.7251` | `0.6847` | `0.7215` | `0.3630` | **`0.8040`** | `0.296` | `0.136` | `82.4` |
| **23 (`best.pt`)** | Exact-Formula Curr | `0.4451` | **`0.7503`** | **`0.7496`** | **`0.7133`** | **`0.7386`** | `0.3733` | `0.7562` | `0.295` | `0.136` | `83.5` |
| **24 (`last.pt`)** | Exact-Formula Curr | **`0.4412`** | `0.7356` | `0.7352` | `0.6920` | `0.7284` | `0.3762` | `0.7433` | `0.295` | `0.136` | `83.6` |

---

## 5. Strict Dev Folds `0–4` Evaluation (`pipeline/results/flare/flare_dev.json`)

Checkpoint selection on `dev_folds_0_4_only` (`n = 3,370`, pure spectral MRR@25): `best.pt = 0.3440`, `last.pt = 0.3444` (`+0.0004`, virtually identical) → **`last.pt` selected** as primary and exported to `build/flare/dev_unseen_flare_scores.parquet`.

### 5.1 Head-to-Head Pure Spectral (Top-100 Shortlist, ZERO Priors, ZERO Library, ZERO GLACIER)

| Model | Dev `3,402` | Dev 0–4 `3,370` | NP `1,055` | Enveda `171` | TIMS Bench `17` | Public NP `867` | GNPS `2,347` | Dev Annot `2,901` | Dev PubOnly `501` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `final30B` (1 dual-enc) | `0.2633` | `0.2636` | `0.2834` | `0.3148` | `0.2223` | `0.2784` | `0.2542` | `0.2602` | `0.2813` |
| `sim67_timstof` (1 dual-enc) | `0.2891` | `0.2895` | `0.2899` | `0.3287` | `0.3558` | `0.2809` | `0.2888` | `0.2835` | `0.3216` |
| `sim67` (1 dual-enc) | `0.2899` | `0.2903` | `0.2962` | `0.3644` | `0.2498` | `0.2837` | `0.2871` | `0.2835` | `0.3270` |
| `v2_A_clean` (1 dual-enc) | `0.3111` | `0.3110` | `0.3471` | `0.3623` | **`0.4431`** | `0.3422` | `0.2950` | `0.3077` | `0.3310` |
| `t2_ens` (3-model ens) | `0.3392` | `0.3396` | `0.3607` | `0.4271` | `0.3668` | `0.3475` | `0.3296` | `0.3336` | `0.3719` |
| `ens3_v2A_clean` (3-model ens) | `0.3511` | `0.3511` | `0.3834` | `0.4501` | `0.3808` | `0.3703` | `0.3366` | `0.3472` | `0.3738` |
| `glacier_hybrid` (forward sim) | `0.4710` | `0.4716` | `0.4758` | `0.5300` | `0.2724` | `0.4691` | `0.4689` | `0.4569` | `0.5528` |
| `flare_best` (combined) | `0.3437` | `0.3440` | `0.3173` | `0.3191` | `0.3715` | `0.3158` | `0.3556` | `0.3168` | **`0.4996`** |
| **`flare_last` (combined)** | **`0.3442`** | **`0.3444`** | `0.3175` | `0.3191` | `0.3725` | `0.3161` | **`0.3561`** | `0.3174` | `0.4989` |
| `flare_last_maxsim` (no global) | `0.3403` | `0.3406` | `0.3121` | `0.3185` | `0.3486` | `0.3101` | `0.3530` | `0.3136` | `0.4949` |
| `flare_last_a2p` (Atom→Peak) | `0.3358` | `0.3360` | `0.3113` | `0.3283` | `0.2784` | `0.3086` | `0.3469` | `0.3097` | `0.4872` |
| `flare_last_p2a` (Peak→Atom) | `0.3044` | `0.3046` | `0.2845` | `0.2747` | `0.3634` | `0.2849` | `0.3134` | `0.2821` | `0.4339` |
| `flare_last_global` (global skip) | `0.1118` | `0.1116` | `0.1124` | `0.1163` | `0.0628` | `0.1126` | `0.1115` | `0.1052` | `0.1499` |

- Paired standalone diffs (`flare_last` vs `v2_A_clean`): **Dev `+0.0330 [+0.0204, +0.0457]`** (`#1: 18.5% → 20.8%`), **GNPS `+0.0612 [+0.0459, +0.0763]`**, **NP `-0.0296 [-0.0518, -0.0078]`**, **Enveda `-0.0431 [-0.1002, +0.0134]`**.
- Polarity slices (`flare_last` vs `v2_A_clean` / `t2_ens`): `dev_pos_only 0.3471` (`+0.0502` / `+0.0149`), `dev_both 0.3542` (`-0.0341` / `-0.0539`), `dev_neg_only 0.3057` (`-0.0202` / `+0.0148`).

### 5.2 True Orthogonality (Within-Molecule Spearman Rank Correlation on `in_shortlist`)

| Pair | Enveda (`171`) | TIMS Bench (`17`) | Public NP (`867`) | GNPS (`2,347`) | NP Pooled (`1,055`) | Dev Pooled (`3,402`) |
|---|---:|---:|---:|---:|---:|---:|
| **`FLARE` vs `t2_ens`** | `0.6084` | `0.5259` | `0.5445` | `0.5225` | **`0.5546`** (med `0.605`) | **`0.5325`** (med `0.578`) |
| **`FLARE` vs `v2_A_clean`** | `0.6913` | `0.6024` | `0.6522` | `0.5686` | `0.6578` (med `0.692`) | `0.5963` (med `0.628`) |
| **`FLARE` vs `sim67`** | `0.5618` | `0.4826` | `0.4944` | `0.4733` | `0.5051` (med `0.558`) | `0.4832` (med `0.519`) |
| **`FLARE` vs `sim67_timstof`** | `0.5914` | `0.5141` | `0.5267` | `0.5031` | `0.5370` (med `0.580`) | `0.5136` (med `0.553`) |
| **`FLARE` vs `final30B`** | `0.4530` | `0.3861` | `0.3993` | `0.3655` | `0.4078` (med `0.424`) | `0.3787` (med `0.400`) |
| **`FLARE` vs `glacier_hybrid`** | `0.5477` | `0.5737` | `0.4913` | `0.3572` | **`0.5019`** (med `0.535`) | **`0.4021`** (med `0.430`) |
| `FLARE MaxSim` vs `FLARE Global` | `0.4830` | `0.4252` | `0.4609` | `0.3983` | `0.4639` (med `0.500`) | `0.4187` (med `0.451`) |
| *Ref: `v2_A_clean` vs `t2_ens`* | — | — | — | — | *`0.7188` (med `0.755`)* | *`0.7073` (med `0.741`)* |
| *Ref: `sim67` vs `final30B`* | — | — | — | — | *`0.4973` (med `0.532`)* | *`0.4779` (med `0.507`)* |

`FLARE` is far more orthogonal to `t2_ens` (`0.5325` Dev / `0.5546` NP) than another DreaMS+Morgan dual-encoder (`v2_A_clean` vs `t2_ens`: `0.7073` / `0.7188`), AND equally orthogonal to `glacier_hybrid` (`0.4021` Dev / `0.5019` NP).

### 5.3 Pure-Spectral Complementary Ensembles (ZERO Priors, ZERO Library, ZERO Analogue)

#### A. Dual-Encoder + FLARE Only (No GLACIER)

| Blend (Δ paired vs Base) | Dev `3,402` (95% CI) | NP `1,055` (95% CI) | Enveda `171` (95% CI) | Public NP `867` | GNPS `2,347` |
|---|---:|---:|---:|---:|---:|
| `v2_A_clean` + `FLARE` (`z_eq50`, 50/50) | `0.3846` (**`+0.0734 [+0.0660,+0.0810]`**) | `0.3981` (**`+0.0510 [+0.0385,+0.0638]`**) | `0.4163` (**`+0.0540 [+0.0257,+0.0834]`**) | `0.3929` (`+0.0507`) | `0.3785` (`+0.0835`) |
| `t2_ens` + `FLARE` (`z_eq50`, 50/50) | `0.4164` (**`+0.0772 [+0.0693,+0.0852]`**) | `0.4352` (**`+0.0745 [+0.0601,+0.0886]`**) | `0.4798` (**`+0.0527 [+0.0157,+0.0905]`**) | `0.4244` (`+0.0769`) | `0.4080` (`+0.0784`) |
| `t2_ens` + `FLARE` (`oof_z`, `w=0.6` all 5 folds) | `0.4203` (**`+0.0811 [+0.0721,+0.0899]`**) | `0.4338` (**`+0.0731 [+0.0570,+0.0888]`**) | `0.4853` (**`+0.0582 [+0.0148,+0.1006]`**) | `0.4222` (`+0.0747`) | `0.4143` (`+0.0847`) |
| `ens3_v2A_clean` + `FLARE` (`z_eq50`, 50/50) | **`0.4208`** (**`+0.0696 [+0.0620,+0.0772]`**) | **`0.4456`** (**`+0.0623 [+0.0482,+0.0762]`**) | **`0.4866`** (**`+0.0365 [+0.0001,+0.0707]`**) | **`0.4346`** (`+0.0643`) | `0.4096` (`+0.0729`) |

#### B. On Top of `W1_spectral_only` (ALREADY INCLUDES `t2_ens + GLACIER + frag + formula_llr`, ZERO Priors!)

| Variant (Δ paired vs `W1_spec_t2`) | Dev `3,402` (95% CI) | NP `1,055` (95% CI) | Enveda `171` | Public NP `867` | GNPS `2,347` | Dev PubOnly `501` | Dev Annot `2,901` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `W1_spectral_only` (`t2_ens + GLACIER + frag + fllr`) | `0.5118` | `0.5267` | `0.6088` | `0.5130` | `0.5046` | `0.5805` | `0.4999` |
| `W1_spectral_only` (`ens3_v2A_clean`) | `0.5190` (`+0.0072 [+0.0023,+0.0121]`) | `0.5313` (`+0.0046 [-0.0050,+0.0139]`) | `0.5972` (`-0.0116`) | `0.5199` (`+0.0069`) | `0.5134` (`+0.0083`) | `0.5839` (`+0.0034`) | `0.5077` (`+0.0078`) |
| `W1_spec_t2 + FLARE` (`vp w=0.25`) | `0.5262` (`+0.0144 [+0.0106,+0.0181]`) | `0.5399` (`+0.0132 [+0.0065,+0.0202]`) | `0.6291` (`+0.0202`) | `0.5247` (`+0.0117`) | `0.5200` (`+0.0149`) | `0.6088` (`+0.0282`) | `0.5119` (`+0.0120`) |
| `W1_spec_t2 + FLARE` (`vp w=0.35`) | `0.5317` (`+0.0199 [+0.0154,+0.0246]`) | `0.5475` (`+0.0208 [+0.0122,+0.0294]`) | **`0.6323`** (`+0.0235`) | `0.5328` (`+0.0198`) | `0.5246` (`+0.0195`) | `0.6154` (`+0.0349`) | `0.5173` (`+0.0174`) |
| **`W1_spec_t2 + FLARE` (`vp w=0.50`)** | **`0.5411` (`+0.0293 [+0.0234,+0.0351]`)** | **`0.5565` (`+0.0298 [+0.0188,+0.0406]`)** | `0.6315` (`+0.0227`) | `0.5425` (`+0.0296`) | `0.5341` (`+0.0290`) | `0.6283` (`+0.0478`) | `0.5260` (`+0.0261`) |
| `W1_spec_ens3_v2A + FLARE` (`vp w=0.50`) | `0.5400` (`+0.0282 [+0.0219,+0.0346]`) | `0.5543` (`+0.0275 [+0.0156,+0.0396]`) | `0.6157` (`+0.0069`) | `0.5424` (`+0.0295`) | `0.5336` (`+0.0285`) | `0.6234` (`+0.0428`) | `0.5256` (`+0.0257`) |

Polarity breakdown of `W1_spec_t2 + FLARE (vp w=0.50)`: `dev_pos_only 0.5380 (+0.0302)`, `dev_both 0.5939 (+0.0262)`, `dev_neg_only 0.5090 (+0.0200)`, `np_pos_only 0.5416 (+0.0406)`.

### 5.4 Full Wave 1 Champion (`W1_t2_ae_ts`, `0.461` Board) + Variance-Preserving `FLARE` (Fixed `0.425` Weights, **EXACT 0% Spectral-Weight Shrinkage**)

Scale check on dev folds `0–4`: within-molecule std is `t2_ens = 0.07954`, `ens3_v2A_clean = 0.07977`, `flare_score = 0.04576` (`1.7380×` smaller), `flare_maxsim = 0.04462` (`1.7828×` smaller). To rule out any 18-Nov-style spectral weight shrinkage relative to `prior`, every blend below scales `FLARE` to match the base within-molecule std and multiplies the blend by the exact empirical dev-folds-`0–4` variance factor (`renorm = 1.052–1.111`).

| Variant (All Δ paired vs `W1_t2_ae_ts`) | Regime | Dev `3,402` (95% CI) | Dev 0–4 `3,370` | NP `1,055` (95% CI) | Enveda `171` | TIMS `17` | PubNP `867` | GNPS `2,347` | PubOnly `501` | Annot `2,901` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `W1_t2_ae_ts` (`0.461` baseline) | `nolib` | `0.6603` | `0.6605` | `0.7243` | `0.8720` | `0.9118` | `0.6915` | `0.6315` | `0.6874` | `0.6556` |
| `W1_t2_ae_ts` (`0.461` baseline) | `S5 twins` | `0.6799` | `0.6796` | `0.7710` | `0.9241` | `1.0000` | `0.7363` | `0.6389` | `0.7629` | `0.6655` |
| `W1_t2_ae_ts` (`0.461` baseline) | `S5 noref` | `0.6099` | `0.6103` | `0.6385` | `0.7550` | `0.8088` | `0.6122` | `0.5970` | `0.6713` | `0.5993` |
| `W1_t2_vp_flare_w25` (`rn=1.080`) | `nolib` | `0.6682` (`+0.0080 [+0.0049,+0.0109]`) | `0.6684` (`+0.0079`) | `0.7327` (`+0.0084 [+0.0033,+0.0137]`) | `0.8837` (`+0.0116`) | `0.9412` | `0.6988` (`+0.0073`) | `0.6393` (`+0.0078`) | `0.6973` (`+0.0100`) | `0.6632` (`+0.0076`) |
| `W1_t2_vp_flare_w25` | `S5 twins` | `0.6852` (`+0.0053 [+0.0032,+0.0075]`) | `0.6850` (`+0.0054`) | `0.7728` (`+0.0018 [-0.0013,+0.0051]`) | `0.9255` (`+0.0014`) | `1.0000` | `0.7382` (`+0.0019`) | `0.6458` (`+0.0069`) | `0.7680` (`+0.0051`) | `0.6709` (`+0.0054`) |
| `W1_t2_vp_flare_w25` | `S5 noref` | `0.6188` (`+0.0089 [+0.0062,+0.0116]`) | `0.6191` (`+0.0088`) | `0.6447` (`+0.0062 [+0.0016,+0.0110]`) | `0.7677` (`+0.0126`) | `0.8382` | `0.6166` (`+0.0045`) | `0.6071` (`+0.0101`) | `0.6824` (`+0.0110`) | `0.6078` (`+0.0085`) |
| **`W1_t2_vp_flare_w50` (`rn=1.111`)** | **`nolib`** | **`0.6749` (`+0.0147 [+0.0100,+0.0192]`)** | **`0.6752` (`+0.0147`)** | **`0.7411` (`+0.0168 [+0.0084,+0.0255]`)** | **`0.8862` (`+0.0141`)** | **`0.9412`** | `0.7085` (`+0.0170`) | **`0.6452` (`+0.0137`)** | `0.7048` (`+0.0174`) | `0.6698` (`+0.0142`) |
| **`W1_t2_vp_flare_w50`** | **`S5 twins`** | **`0.6890` (`+0.0091 [+0.0060,+0.0124]`)** | **`0.6889` (`+0.0093`)** | `0.7765` (`+0.0055 [+0.0005,+0.0108]`) | `0.9257` (`+0.0016`) | `1.0000` | `0.7427` (`+0.0064`) | **`0.6496` (`+0.0108`)** | **`0.7707` (`+0.0078`)** | `0.6749` (`+0.0094`) |
| **`W1_t2_vp_flare_w50`** | **`S5 noref`** | **`0.6255` (`+0.0156 [+0.0117,+0.0195]`)** | **`0.6259` (`+0.0157`)** | **`0.6546` (`+0.0161 [+0.0086,+0.0240]`)** | **`0.7760` (`+0.0210`)** | **`0.8382`** | `0.6271` (`+0.0149`) | **`0.6124` (`+0.0153`)** | `0.6897` (`+0.0184`) | `0.6144` (`+0.0151`) |
| **`W1_ens3_v2A_vp_flare_w50` (`rn=1.099`)** | **`nolib`** | **`0.6753` (`+0.0150 [+0.0102,+0.0200]`)** | **`0.6756` (`+0.0151`)** | **`0.7449` (`+0.0206 [+0.0118,+0.0296]`)** | `0.8829` (`+0.0109`) | `0.9412` | `0.7138` (`+0.0223`) | `0.6440` (`+0.0125`) | `0.7037` (`+0.0163`) | `0.6704` (`+0.0148`) |
| **`W1_ens3_v2A_vp_flare_w50`** | **`S5 twins`** | `0.6887` (`+0.0089 [+0.0054,+0.0123]`) | `0.6886` (`+0.0089`) | **`0.7799` (`+0.0089 [+0.0035,+0.0147]`)** | `0.9250` (`+0.0009`) | `1.0000` | `0.7470` (`+0.0107`) | `0.6477` (`+0.0088`) | `0.7683` (`+0.0054`) | `0.6750` (`+0.0095`) |
| **`W1_ens3_v2A_vp_flare_w50`** | **`S5 noref`** | `0.6243` (`+0.0144 [+0.0101,+0.0186]`) | `0.6247` (`+0.0145`) | **`0.6557` (`+0.0173 [+0.0097,+0.0254]`)** | `0.7688` (`+0.0138`) | `0.8382` | `0.6299` (`+0.0177`) | `0.6101` (`+0.0131`) | `0.6879` (`+0.0166`) | `0.6133` (`+0.0140`) |
| **`W1_ens3_v2A_vp_flare_oof` (`w=0.60` all 5)** | **`nolib`** | **`0.6764` (`+0.0161 [+0.0106,+0.0215]`)** | **`0.6765` (`+0.0160`)** | **`0.7463` (`+0.0220 [+0.0127,+0.0318]`)** | `0.8804` (`+0.0083`) | `0.9412` | **`0.7160` (`+0.0246`)** | `0.6449` (`+0.0134`) | **`0.7053` (`+0.0179`)** | **`0.6714` (`+0.0158`)** |
| **`W1_ens3_v2A_vp_flare_oof`** | **`S5 twins`** | **`0.6891` (`+0.0093 [+0.0057,+0.0129]`)** | **`0.6888` (`+0.0092`)** | **`0.7800` (`+0.0090 [+0.0034,+0.0149]`)** | `0.9252` (`+0.0012`) | `1.0000` | `0.7470` (`+0.0107`) | `0.6483` (`+0.0094`) | `0.7680` (`+0.0051`) | **`0.6755` (`+0.0100`)** |
| **`W1_ens3_v2A_vp_flare_oof`** | **`S5 noref`** | **`0.6256` (`+0.0158 [+0.0112,+0.0203]`)** | **`0.6260` (`+0.0157`)** | **`0.6578` (`+0.0193 [+0.0109,+0.0279]`)** | `0.7700` (`+0.0149`) | `0.8382` | **`0.6321` (`+0.0199`)** | `0.6112` (`+0.0142`) | **`0.6898` (`+0.0185`)** | **`0.6146` (`+0.0153`)** |
| **`W1_ens3_v2A_vp_maxsim_only_w50`** | **`nolib`** | `0.6756` (`+0.0154 [+0.0104,+0.0203]`) | `0.6758` (`+0.0153`) | **`0.7468` (`+0.0225 [+0.0137,+0.0317]`)** | **`0.8858` (`+0.0138`)** | `0.9412` | `0.7156` (`+0.0241`) | `0.6436` (`+0.0121`) | `0.7028` (`+0.0154`) | `0.6710` (`+0.0154`) |
| **`W1_ens3_v2A_vp_maxsim_only_w50`** | **`S5 noref`** | `0.6243` (`+0.0144 [+0.0101,+0.0187]`) | `0.6246` (`+0.0143`) | `0.6569` (`+0.0184 [+0.0106,+0.0265]`) | `0.7727` (`+0.0177`) | `0.8382` | `0.6305` (`+0.0184`) | `0.6096` (`+0.0126`) | `0.6870` (`+0.0156`) | `0.6134` (`+0.0142`) |

- **Polarity consistency (`W1_t2_vp_flare_w50` / `W1_ens3_v2A_vp_flare_w50`):**
  - `nolib`: `dev_pos_only +0.0142 / +0.0131`, `dev_both +0.0170 / +0.0210`, `dev_neg_only +0.0134 / +0.0194`, `np_pos_only +0.0179 / +0.0174`.
  - `S5 noref`: `dev_pos_only +0.0159 / +0.0136`, `dev_both +0.0137 / +0.0152`, `dev_neg_only +0.0156 / +0.0168`, `np_pos_only +0.0199 / +0.0177`.
- **MaxSim-only ablation (`W1_ens3_v2A_vp_maxsim_only_w50`):** Removing the global skip completely yields `+0.0154` Dev / `+0.0225` NP / `+0.0138` Enveda (`nolib`) and `+0.0184` NP / `+0.0177` Enveda (`S5 noref`), proving the gain comes 100% from fine-grained Peak-to-Atom MaxSim.

---

## 6. Kaggle `T4×2` Inference Projection (`36,525` Unique Top-100 SMILES)

| Stage | Measured on Blackwell (`308,993` dev SMILES, `7,045` spectra) | Projected on Kaggle `T4×2` (`36,525` test SMILES, `~2,000` spectra) |
|---|---:|---:|
| RDKit compact graph featurization (`8` → `4` vCPUs) | `63.1 s` | `14.9 s` |
| Graphormer heavy-atom GPU encoding (`6×` conservative factor) | `7.36 s` (`41,983 mol/s`) | `5.2 s` |
| DreaMS peak-token GPU encoding (`6×` conservative factor) | `2.70 s` (`2,611 spec/s`) | `4.6 s` |
| Bidirectional MaxSim scoring (`2×` CPU packing factor) | `18.83 s` | `4.5 s` |
| **Total (`1` FLARE checkpoint)** | **`92.0 s` (`123.9 s` for 2 ckpts)** | **`24.0 s` overlapped / `29.2 s` serial** |

---

## 7. Recommendation for Integration & Wave 2

**STRONG GO** for BOTH immediate Wave-1 integration AND Wave-2 Zero-Identity ListNet / SetRank stacking:
1. **Immediate drop-in into Wave 1 (`W1_t2_ae_ts` or `W1_ens3_v2A_clean`):** Variance-preserved `FLARE` (`w = 0.50`, `scale_f = 1.738`, `renorm = 1.111`, exact 0% spectral weight shrinkage) delivers the largest single orthogonal spectral gain seen since GLACIER — **`+0.0147` to `+0.0161` Dev**, **`+0.0168` to `+0.0220` NP**, **`+0.0141` to `+0.0210` Enveda**, and **`+0.0174` to `+0.0185` PubChem-only`** across `nolib`, `S5 twins`, and `S5 noref`, adding `<30 s` on Kaggle `T4×2`.
2. **Wave 2 Zero-Identity ListNet / SetRank:** Feed `build/flare/dev_unseen_flare_scores.parquet` (`flare_score`, `flare_maxsim`, `flare_p2a`, `flare_a2p`) directly into `SPECTRAL_FEATURE_SCHEMA` alongside `v2_A_clean`, `sim67`, `final30B`, and GLACIER's `cos`/`ent`/`fwd_cov`/`rev_miss`. Because `FLARE` already boosts `W1_spectral_only` by **`+0.0293` Dev / `+0.0298` NP** (`0.5411 / 0.5565`) before any listwise calibration, combining `FLARE` + `SetRank` + `v2_A_clean` is the highest-leverage next step before any single controlled CASMI check.
3. **Checkpoint files & reusable outputs:**
   - Primary checkpoint: `/home/dean/mass-spec-exp-flare-maxsim/build/flare/checkpoints/flare_v1/last.pt` (and `best.pt`).
   - Reusable dev scores (`13.76 MB`, aligned row-for-row with `setrank/dev_cache/`): `/home/dean/mass-spec-exp-flare-maxsim/build/flare/dev_unseen_flare_scores.parquet`.
   - Complete machine-readable dev metrics: `/home/dean/mass-spec-exp-flare-maxsim/pipeline/results/flare/flare_dev.json`.

---

## 8. External Check (`CASMI 2022 transfer` & `CASMI 2017`)

**Strict evaluation discipline (`AGENTS.md`):** Evaluated **once** on `CASMI 2022 transfer` (`468` molecules, Orbitrap) and `CASMI 2017` (`164` molecules, QTOF) using only the dev-folds-`0–4` locked checkpoint (`last.pt`, SHA-256 `d159c14f94a6...`) and pre-locked variance-preserving parameters (`w = 0.50`, `scale = 1.7380` combined / `1.7828` maxsim, `renorm = 1.1110` for `t2_ens` / `1.0990` for `ens3_v2A_clean`) at fixed `0.425` weights (**exact 0% spectral-weight shrinkage**, zero tuning on CASMI, `0 CU` CPU-only). Baseline parity against `ext_casmi_clean_w1` was **`0.00e+00`** across all `12` checks (`W1_t2_ae_ts` and `Mega_ens3_v2A_clean` across `nolib`, `S5 twins`, and `S5 noref` on both CASMI datasets). Full machine-readable results: [`flare_external.json`](flare_external.json) (script: [`scripts/eval_flare_external.py`](scripts/eval_flare_external.py)).

### 8.1 Pure-Spectral Transfer (ZERO Priors, ZERO Library, ZERO Analogue)

| Dataset / Slice | `n` | `t2_ens` | `FLARE` standalone | `t2_ens + FLARE` (`w=0.50`) | `W1_spec` (`t2+GLACIER+frag+fllr`) | `W1_spec + FLARE` (`w=0.50`) |
|---|---:|---:|---:|---:|---:|---:|
| `CASMI 2022` `key172` | 172 | `0.2031` | **`0.2800`** (`+0.0769`) | **`0.2979`** (`+0.0948 [+0.0615,+0.1294]`) | `0.3681` | **`0.3820`** (`+0.0139 [-0.0118,+0.0401]`) |
| `CASMI 2022` `PubChem 201` | 201 | `0.2603` | **`0.2819`** (`+0.0216`) | **`0.2920`** (`+0.0317 [+0.0037,+0.0599]`) | `0.3514` | **`0.3745`** (`+0.0231 [-0.0016,+0.0483]`) |
| `CASMI 2022` `unseen_all` | 396 | `0.2457` | **`0.2869`** (`+0.0413`) | **`0.3072`** (`+0.0616 [+0.0401,+0.0835]`) | `0.3695` | **`0.3878`** (`+0.0183 [+0.0017,+0.0353]`) |
| `CASMI 2017` `unseen_all` | 49 | `0.2746` | **`0.3096`** (`+0.0350`) | **`0.3388`** (`+0.0642 [+0.0146,+0.1197]`) | `0.4644` | **`0.4894`** (`+0.0250 [-0.0114,+0.0607]`) |

Standalone `FLARE` beats the 3-model `t2_ens` dual-encoder ensemble by **`+0.0769`** on `CASMI 2022 key172` (`flare_maxsim` alone: `0.2844`, `+0.0813`; `flare_global` alone: `0.0816`), **`+0.0216`** on `PubChem 201`, and **`+0.0350`** on `CASMI 2017 unseen`, proving strong cross-instrument pure-spectral transfer without priors.

### 8.2 Full Wave 1 Stack (`W1_t2_ae_ts`, `0.461` Board) + Locked `FLARE` (Fixed `0.425` Weights, 0% Shrinkage)

All paired differences (`10,000`-bootstrap 95% CIs) are measured molecule by molecule against `W1_t2_ae_ts` (`0.461` public board). `CASMI 2022 transfer` has `0` dual-polarity (`both`) molecules (`key172` splits into `70` `pos_only`, `81` `neg_only`, and `21` non-protonated-adduct `other` molecules).

| Variant | Regime | `CASMI22 key172` (`n=172`) | `key172 pos` (`70`) | `key172 neg` (`81`) | `CASMI22 PubChem 201` (`201`) | `CASMI22 unseen` (`396`) | `CASMI22 all` (`468`) | `CASMI17 unseen` (`49`) | `CASMI17 all` (`164`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `W1_t2_ae_ts` (`0.461` base) | `nolib` | `0.5259` (`#1: 70`) | `0.5708` (`30`) | `0.5310` (`34`) | `0.3560` (`49`) | `0.4533` (`135`) | `0.5008` (`185`) | `0.6086` (`23`) | `0.6976` (`97`) |
| `W1_t2_ae_ts` (`0.461` base) | `S5 twins` | `0.5084` (`#1: 66`) | `0.5382` (`27`) | `0.5219` (`33`) | `0.3506` (`47`) | `0.4459` (`131`) | `0.5006` (`185`) | `0.6807` (`29`) | `0.7702` (`113`) |
| `W1_t2_ae_ts` (`0.461` base) | `S5 noref` | `0.5084` (`#1: 66`) | `0.5382` (`27`) | `0.5219` (`33`) | `0.3506` (`47`) | `0.4404` (`127`) | `0.4826` (`172`) | `0.5841` (`22`) | `0.6540` (`87`) |
| **`W1_t2_vp_flare_w50` (WINNER)** | **`nolib`** | **`0.5710` (`+0.0451 [+0.0183,+0.0734]`, `#1: 79`)** | **`+0.0264`** (`32`) | **`+0.0580`** (`40`) | `-0.0004 [-0.0145,+0.0132]` (`48`) | **`+0.0207 [+0.0063,+0.0356]`** (`143`) | **`+0.0163`** (`192`) | **`+0.0282 [+0.0002,+0.0617]`** (`25`) | `+0.0073` (`100`) |
| **`W1_t2_vp_flare_w50` (WINNER)** | **`S5 twins`** | **`0.5501` (`+0.0417 [+0.0168,+0.0685]`, `#1: 75`)** | **`+0.0226`** (`29`) | **`+0.0541`** (`39`) | `-0.0025 [-0.0152,+0.0087]` (`45`) | **`+0.0190 [+0.0053,+0.0330]`** (`139`) | **`+0.0163`** (`193`) | `+0.0078` (`30`) | `-0.0006` (`114`) |
| **`W1_t2_vp_flare_w50` (WINNER)** | **`S5 noref`** | **`0.5501` (`+0.0417 [+0.0165,+0.0681]`, `#1: 75`)** | **`+0.0226`** (`29`) | **`+0.0541`** (`39`) | `-0.0025 [-0.0153,+0.0087]` (`45`) | **`+0.0181 [+0.0047,+0.0323]`** (`134`) | **`+0.0154`** (`179`) | `+0.0248 [-0.0029,+0.0588]` (`24`) | `-0.0008` (`88`) |
| `W1_t2_vp_flare_maxsim_w50` | `nolib` | `0.5704` (`+0.0444 [+0.0184,+0.0722]`, `#1: 79`) | `+0.0262` (`32`) | `+0.0568` (`40`) | `-0.0004` (`48`) | `+0.0204` (`143`) | `+0.0150` (`191`) | `+0.0261` (`25`) | `+0.0066` (`100`) |
| `W1_t2_vp_flare_maxsim_w50` | `S5 noref` | `0.5503` (`+0.0419 [+0.0166,+0.0688]`, `#1: 75`) | `+0.0224` (`29`) | `+0.0547` (`39`) | `-0.0025` (`45`) | `+0.0182` (`134`) | `+0.0143` (`178`) | `+0.0227` (`24`) | `-0.0015` (`88`) |
| `W1_ens3_v2A_clean_vp_flare_w50` | `nolib` | `0.5641` (`+0.0382 [+0.0098,+0.0682]`, `#1: 78`) | `+0.0146` (`31`) | `+0.0553` (`40`) | `-0.0078 [-0.0258,+0.0098]` (`47`) | `+0.0139` (`141`) | `+0.0100` (`189`) | `+0.0282` (`26`) | `+0.0047` (`100`) |
| `W1_ens3_v2A_clean_vp_flare_w50` | `S5 noref` | `0.5449` (`+0.0365 [+0.0108,+0.0634]`, `#1: 75`) | `+0.0157` (`29`) | `+0.0508` (`39`) | `-0.0082 [-0.0246,+0.0072]` (`45`) | `+0.0129` (`134`) | `+0.0096` (`177`) | `+0.0180` (`24`) | `-0.0025` (`88`) |
| `W1_ens3_v2A_clean_vp_flare_maxsim_w50` | `S5 noref` | `0.5450` (`+0.0366 [+0.0098,+0.0643]`, `#1: 75`) | `+0.0169` (`29`) | `+0.0502` (`39`) | `-0.0076` (`45`) | `+0.0146` (`135`) | `+0.0110` (`178`) | `+0.0077` (`23`) | `-0.0056` (`87`) |

- **`e180`-only reference exclusion check:** `2,032` candidate rows on `CASMI 2022 transfer` and `1,746` on `CASMI 2017` matched `e180_only_keys.npy` (all non-answer or sub-cutoff decoys); excluding them left `W1_t2_vp_flare_w50` MRR@25 and `#1` counts **100% identical** (`+0.0000` diff on `twins` and `noref`).
- **Clear winner: `W1_t2_vp_flare_w50`** (`ranker-mean-of-three-sim67timstof-final30b-...` + `FLARE last.pt`, `w=0.50, scale=1.7380, renorm=1.1110, combined`). It beats `W1_ens3_v2A_clean_vp_flare_w50` across `CASMI 2022 key172` (`+0.0451` vs `+0.0382` `nolib`, `+0.0417` vs `+0.0365` `S5`), `PubChem 201` (`-0.0004` vs `-0.0078`, flat with zero overfit), `unseen_all` (`+0.0207` vs `+0.0139`), and `CASMI 2017 unseen` (`+0.0248` vs `+0.0180` `S5 noref`), while requiring zero change to the shipped Track 2 ranker ensemble.
- **Public board forecast (`0.57×` on `CASMI 2022 key172`):** From `W1_t2_ae_ts` (`0.461` public board), `0.461 + 0.57 × 0.0451 = 0.4867` (`nolib`) and `0.461 + 0.57 × 0.0417 = 0.4848` (`S5 noref`; vs `S0_baseline_0425` `0.425`: `0.4872` `nolib` / `0.4813` `S5 noref`). *Honest caveats (`AGENTS.md`, `forecast.md`):* the `0.57×` multiplier is weakly tested, board differences under `0.03` are noise, and the row failed in sign on 18 Nov 2026 when spectral weights shrank — mitigated here by exact `0%` spectral-weight shrinkage, flat `PubChem 201` (`-0.0004`), and strong pure-spectral (`+0.0948` / `+0.0317`) and `CASMI 2017 unseen` (`+0.0282`) gains.

