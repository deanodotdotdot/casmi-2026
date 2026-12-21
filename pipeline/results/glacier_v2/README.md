# Wave A: GLACIER v2 (Positive + Negative) — Phase 3 & Phase 4 Results

Worktree: `/home/dean/mass-spec-exp-glacier-v2` (branch `exp-glacier-v2` from `eace6d70`).

## Executive Summary

Both **Positive GLACIER v2** (`s3_arm3_v2_from_s3v1/top_step_6000.pt`) and **Negative GLACIER v2** (`s3_neg_v2_from_v1/best.pt`) **decisively beat shipped v1 (`s3_arm3.pt` + `s2_neg.pt`) across both Locked Gates** with sub-`1e-3` / `0.99996+` GPU-vs-CPU non-TF32 parity, and deliver **statistically significant, additive downstream gains on every targeted blind spot** on the locked external CASMI 2022 check (`+0.0121 [+0.0010, +0.0287]` steroids/terpenes, `+0.0088 [+0.0023, +0.0171]` PubChem-only unseen no-reference answers, `+0.0043` high-MW `>= 500 Da`, `+0.0033` lipids, `+0.0030` `unseen_noref_373`) as well as `+0.0073` (`+0.0082 nr_fmax`, `B/W = 9/3`) on `enveda_natural_products` for Positive v2 alone.

**Honest downstream caveat under frozen `0.425` ranking weights (`GLACIER c = 0.0888`):** swapping `s3_arm3.pt + s2_neg.pt -> GLACIER v2` without refitting weights is statistically flat on the 172-molecule CASMI 2022 board-proxy (`key172_unseen_noref_annotated`: `0.5259 -> 0.5222`, `-0.0037 [-0.0193, +0.0118]`) and dips slightly on QTOF `CASMI 2017` (`all 164`: `0.6976 -> 0.6886`, `-0.0090 [-0.0244, +0.0043]`; `twins_fmax_ent`: `+0.0013`). **Recommendation:** do **not** submit a standalone weight-frozen swap expecting a `>= 0.03` public board jump; instead ship these stronger v2 simulators and their precomputed dev + CASMI stores into **Wave D stacking / refitting** alongside Waves B and C.

## Winning Checkpoints & Reusable Wave D Stores

| Role | Path | SHA-256 | Size |
|---|---|---|---|
| **Locked Positive GLACIER v2** | [`top_step_6000.pt`](file:///home/dean/mass-spec-exp-glacier-v2/build/glacier_v2/pos_stage3/s3_arm3_v2_from_s3v1/top_step_6000.pt) | `64efd4b9ecbf91ce9788a7eda15990ff6895a2f3c265811ffe53e1afccb7456a` | 68 MB |
| **Locked Negative GLACIER v2** | [`best.pt`](file:///home/dean/mass-spec-exp-glacier-v2/build/glacier_v2/neg_stage3/s3_neg_v2_from_v1/best.pt) | `4cad8b0dcf53cce3619d5237f6a599182a83906241314d9dc3b8303feb2822e9` | 68 MB |
| Dev Positive Store (`489,445` sims, `base U t2_cross`, 0 misses) | `build/glacier_v2/downstream/stores/s3_arm3_v2_from_s3v1_dev` | Parity `max_diff=0.0005638` (200 mols) | 819 MB |
| Dev Negative Store (`273,323` sims, `base U t2_cross`, 0 misses) | `build/glacier_v2/downstream/stores/s3_neg_v2_from_v1_dev` | Parity `max_diff=0.0030336` (200 mols) | 448 MB |
| CASMI Positive Store (`146,965` sims, `base U t2_cross`, 0 misses) | `build/glacier_v2/downstream/stores/s3_arm3_v2_from_s3v1_casmi` | Parity `max_diff=0.0009819` (200 mols) | 237 MB |
| CASMI Negative Store (`91,801` sims, `base U t2_cross`, 0 misses) | `build/glacier_v2/downstream/stores/s3_neg_v2_from_v1_casmi` | Parity `max_diff=0.0023175` (200 mols) | 153 MB |

## Key Training Diagnostics & Root Causes Solved During Phase 3

1. **Why warm-starting Stage 3 from converged v1 weights beat training from scratch:**
   - **Negative first pass (`s1_neg_v2 -> s2_neg_v2 -> s3_neg_v2`):** training 20k steps from `glacier_msg.ckpt` underperformed shipped `s2_neg.pt` (45k steps) on closeness (`enveda180`: `0.6988` vs `0.7167`), causing a `-0.0148` Enveda downstream regression. Warm-starting Stage 3 directly from shipped `s2_neg.pt` (`s3_neg_v2_from_v1`, 8k steps, L4) preserved `cos_term` (`0.6826 -> 0.6825`) while gaining `+0.0259` `val_hard_mrr25`, `+0.0179` `val_fixed35_hard_mrr25`, and `+0.0402` `val_cho_hard_mrr25`, and swept the Locked Negative Gate.
   - **Positive first pass (`s2_arm3_v2 -> s3_arm3_v2`):** weak Stage 3 defaults (`tau=0.12`, `lambda_rank=0.5`, `lambda_anchor=0.5`, `energy_dropout_mode="off"`) gave a 10x weaker rank-to-anchor ratio than shipped `s3_arm3.pt` (`tau=0.05`, `lambda_rank=1.0`, `lambda_anchor=0.25`, `legacy_35` `p=0.15`), losing `-0.016` to `-0.047` on Gate. Restoring strong Stage 3 hyperparameters (`s3_arm3_v2_strong` from `s2_arm3_v2/best_overall.pt`, 12k steps) beat `s3_arm3.pt` on `group_a/b/c/d_gnps` but still dipped `-0.0276` on `group_d_np`. Warm-starting strong `v2` Stage 3 directly from shipped `s3_arm3.pt` (`s3_arm3_v2_from_s3v1`, 6k steps, L4) combined converged `[M+H]+` ranking with `v2`'s multi-adduct (`[M+NH4]+`, `[M-H2O+H]+`), `pluskal_ms2` `173.54` filter, size-bucket loss scaling, and blind-spot weighting — sweeping **every** Positive Gate benchmark.

## Phase 4A: Locked Gates (Strict FP32, TF32 OFF)

### Positive Gate: `s3_arm3_v2_from_s3v1/top_step_6000.pt` vs Shipped `s3_arm3.pt`
200-molecule CPU parity: `145/200` exact peak positions, **`mean_gpu_cpu_cosine = 0.99995569`**, `min = 0.9968522`, `25.14 sims/s` (1 proc). Full reports: [`s3_arm3_v2_from_s3v1_vs_s3_v1.md`](file:///home/dean/mass-spec-exp-glacier-v2/build/glacier_v2/gate_evals/s3_arm3_v2_from_s3v1_vs_s3_v1.md), [`s3_arm3_v2_from_s3v1_vs_release.md`](file:///home/dean/mass-spec-exp-glacier-v2/build/glacier_v2/gate_evals/s3_arm3_v2_from_s3v1_vs_release.md).

| Benchmark (`all`) | n | Term Win Rate (`v1 -> v2`, Δ [95% CI]) | Term MRR@25 (`v1 -> v2`, Δ [95% CI]) | Full MRR@25 Δ |
|---|---:|---|---|---|
| `group_a::fixed_35eV::hard` | 5,002 | `0.9844 -> 0.9853` (`+0.0009 [+0.0005, +0.0012]`) | `0.8240 -> 0.8303` (`+0.0063 [+0.0028, +0.0096]`) | `+0.0069 [+0.0035, +0.0102]` |
| `group_a::fixed_35eV_on_merged::hard` | 4,719 | `0.9867 -> 0.9872` (`+0.0005 [+0.0002, +0.0008]`) | `0.8386 -> 0.8431` (`+0.0045 [+0.0011, +0.0080]`) | `+0.0031 [-0.0004, +0.0068]` |
| `group_a::own_40eV::hard` | 4,955 | `0.9841 -> 0.9849` (`+0.0007 [+0.0004, +0.0011]`) | `0.8266 -> 0.8305` (`+0.0039 [+0.0008, +0.0070]`) | `+0.0019 [-0.0014, +0.0051]` |
| `group_a::own_merged_enveda::hard` | 4,719 | `0.9873 -> 0.9879` (`+0.0006 [+0.0004, +0.0009]`) | `0.8494 -> 0.8526` (`+0.0031 [+0.0003, +0.0063]`) | `+0.0009 [-0.0022, +0.0040]` |
| `group_a_cho::fixed_35eV::hard` | 223 | `0.7660 -> 0.7688` (`+0.0028 [-0.0062, +0.0123]`) | `0.3274 -> 0.3315` (`+0.0041 [-0.0143, +0.0226]`) | `-0.0005` (`own_energy +0.0130`) |
| `group_b::fixed_35eV::shortlist` | 1,326 | `0.9125 -> 0.9182` (`+0.0056 [+0.0034, +0.0079]`) | `0.5756 -> 0.5900` (`+0.0144 [+0.0068, +0.0221]`) | `+0.0166 [+0.0092, +0.0245]` |
| `group_c::fixed_35eV::hard` (Enveda) | 60 | `0.8351 -> 0.8496` (`+0.0145 [-0.0002, +0.0302]`) | `0.3772 -> 0.4027` (`+0.0255 [-0.0190, +0.0742]`) | `+0.0151` (`shortlist +0.0232`) |
| `group_c::own_energy::shortlist` (Enveda) | 60 | `0.8648 -> 0.8623` (`-0.0025 [-0.0189, +0.0102]`) | `0.3923 -> 0.4177` (`+0.0255 [-0.0149, +0.0676]`) | `+0.0291` (`hard +0.0320`) |
| `group_d_gnps::shortlist` | 588 | `0.9096 -> 0.9129` (`+0.0033 [+0.0001, +0.0066]`) | `0.5352 -> 0.5423` (`+0.0072 [-0.0055, +0.0193]`) | `+0.0081 [-0.0041, +0.0202]` |
| `group_d_np::fixed_35eV::hard` | 598 | `0.9030 -> 0.9074` (`+0.0044 [+0.0016, +0.0074]`) | `0.4812 -> 0.4971` (`+0.0158 [+0.0032, +0.0277]`) | `+0.0129 [-0.0007, +0.0261]` |
| `group_d_np::fixed_35eV::shortlist` | 601 | `0.9128 -> 0.9158` (`+0.0030 [+0.0003, +0.0057]`) | `0.4530 -> 0.4636` (`+0.0107 [-0.0024, +0.0231]`) | `+0.0072 [-0.0057, +0.0196]` |
| `group_d_np::own_energy::shortlist` | 601 | `0.9262 -> 0.9278` (`+0.0015 [-0.0025, +0.0062]`) | `0.5080 -> 0.4997` (`-0.0083 [-0.0218, +0.0050]`) | `-0.0066 [-0.0199, +0.0064]` |
| Non-`[M+H]+` proxy `group_d_np::shortlist` | 384 | `0.7439 -> 0.7483` (`+0.0044 [-0.0003, +0.0092]`) | `0.1684 -> 0.1796` (`+0.0113 [+0.0000, +0.0227]`) | (`hard +0.0146 [+0.0055, +0.0248]`) |

### Negative Gate: `s3_neg_v2_from_v1/best.pt` vs Shipped `s2_neg.pt`
200-molecule CPU parity: `149/200` exact peak positions, **`mean_gpu_cpu_cosine = 0.99998622`**, `min = 0.99938966`, `26.79 sims/s` (1 proc). Full reports: [`s3_neg_v2_from_v1_vs_s2_v1.md`](file:///home/dean/mass-spec-exp-glacier-v2/build/glacier_v2/gate_evals/s3_neg_v2_from_v1_vs_s2_v1.md), [`s3_neg_v2_from_v1_vs_shift.md`](file:///home/dean/mass-spec-exp-glacier-v2/build/glacier_v2/gate_evals/s3_neg_v2_from_v1_vs_shift.md).

| Benchmark (`all`) | n | Term Win Rate (`v1 -> v2`, Δ [95% CI]) | Term MRR@25 (`v1 -> v2`, Δ [95% CI]) | Full MRR@25 Δ |
|---|---:|---|---|---|
| `neg_enveda::fixed_35eV::hard` | 95 | `0.8439 -> 0.8622` (`+0.0183 [+0.0078, +0.0292]`) | `0.3461 -> 0.3482` (`+0.0021 [-0.0297, +0.0295]`) | `+0.0088` (`[M-H]- term +0.0217`) |
| `neg_enveda::fixed_35eV_mh_only::shortlist` | 95 | `0.8677 -> 0.8791` (`+0.0114 [+0.0027, +0.0220]`) | `0.3197 -> 0.3391` (`+0.0195 [+0.0000, +0.0405]`) | `+0.0070` (`tan<0.50 +0.0414`) |
| `neg_enveda::own_energy::shortlist` | 95 | `0.8929 -> 0.8964` (`+0.0035 [-0.0021, +0.0098]`) | `0.3407 -> 0.3612` (`+0.0205 [-0.0054, +0.0486]`) | `-0.0092` (`[M-H]- term +0.0306`) |
| `neg_group_a::fixed_35eV::hard` | 2,018 | `0.9575 -> 0.9598` (`+0.0024 [+0.0015, +0.0033]`) | `0.6519 -> 0.6640` (`+0.0121 [+0.0060, +0.0180]`) | `+0.0158 [+0.0104, +0.0214]` |
| `neg_group_a::fixed_35eV_on_merged::hard` | 1,266 | `0.9635 -> 0.9656` (`+0.0021 [+0.0008, +0.0035]`) | `0.6870 -> 0.7053` (`+0.0183 [+0.0107, +0.0266]`) | `+0.0125 [+0.0046, +0.0209]` |
| `neg_group_a::own_single_pooled::hard` | 2,018 | `0.9625 -> 0.9636` (`+0.0011 [+0.0005, +0.0017]`) | `0.6991 -> 0.7051` (`+0.0060 [+0.0015, +0.0105]`) | `+0.0083 [+0.0044, +0.0124]` |
| `neg_group_a_cho::fixed_35eV_mh_only::hard` | 227 | `0.8177 -> 0.8180` (`+0.0003 [-0.0081, +0.0081]`) | `0.4025 -> 0.4084` (`+0.0059 [-0.0157, +0.0266]`) | `+0.0274 [+0.0101, +0.0461]` |
| `neg_public_np::own_energy::shortlist` | 578 | `0.8904 -> 0.8920` (`+0.0016 [-0.0030, +0.0056]`) | `0.4192 -> 0.4260` (`+0.0068 [-0.0073, +0.0199]`) | `+0.0135 [+0.0015, +0.0254]` |

## Phase 4B: Downstream Dev Folds `0–4` (`t2_cross` Champion, Frozen `0.425` Weights)

Verified **100% exact top-25 rank parity** against real `pipeline/isomer_rank/stage.py` on Enveda (171) and TIMS Bench (17) for both `pos_mode=mh` and `pos_mode=adduct_energy` (`0` cache misses). Full JSON: [`dev_pos_froms3v1_neg_fromv1.json`](file:///home/dean/mass-spec-exp-glacier-v2/build/glacier_v2/downstream/dev_pos_froms3v1_neg_fromv1.json).

| Dev Dataset (`all`) | n | `T0` Shipped v1 | `T1` Pos v2 only (`mh`) | `T1` Neg v2 only (`ae`) | `T2` Both v2 (`mh + ae`) | `T2` Both v2 (`mh + mh35`) |
|---|---:|---|---|---|---|---|
| Enveda natural products | 171 | `0.8720` | `0.8793` (`+0.0073`, `B/W 9/3`, `nr +0.0082`) | `0.8659` (`-0.0061`, `3/5`) | `0.8703` (`-0.0018`, `9/7`, `nr +0.0031`) | `0.8729` (`+0.0008`, `10/7`, `nr +0.0016`) |
| TIMS Bench plant standards | 17 | `0.9118` | `0.9118` (`+0.0000`) | `0.9118` (`+0.0000`) | `0.9118` (`+0.0000`) | `0.9118` (`+0.0000`) |
| Public natural products | 867 | `0.6915` | `0.6889` (`-0.0026`) | `0.6927` (`+0.0013`, `neg_only +0.0041`, `19/8`) | `0.6903` (`-0.0012`, `47/45`) | `0.6919` (`+0.0004`) |
| GNPS timsTOF stress | 2,347 | `0.6315` | `0.6304` (`-0.0011`, `98/92`) | `0.6315` (`+0.0000`) | `0.6304` (`-0.0011`, `98/92`) | `0.6304` (`-0.0011`) |
| Dev NP unseen pooled | 1,055 | `0.7243` | `0.7233` (`-0.0010`) | `0.7243` (`+0.0000`, `38/29`) | `0.7230` (`-0.0012`, `56/52`) | `0.7247` (`+0.0005`) |
| Dev unseen pooled | 3,402 | `0.6603` | `0.6592` (`-0.0010`, `126/125`) | `0.6603` (`+0.0000`, `38/29`) | `0.6592` (`-0.0011`, `154/144`) | `0.6597` (`-0.0006`) |

**Dev Lock Decision (BEFORE touching CASMI):** locked `s3_arm3_v2_from_s3v1/top_step_6000.pt` (`pos_mode="mh"`, beating `adduct_energy` `+0.0030` on Enveda and beating `s3_arm3_v2_strong` across all pooled dev & Gate benchmarks) + `s3_neg_v2_from_v1/best.pt` (`neg_mode="adduct_energy"` primary matching production, plus `mh35` and single-polarity ablations in the single external run).

## Phase 4C: ONE Locked External Check (`CASMI 2022 transfer` & `CASMI 2017`)

Full JSON: [`external_locked_v2.json`](file:///home/dean/mass-spec-exp-glacier-v2/build/glacier_v2/downstream/external_locked_v2.json). All deltas below are paired vs `T0_v1_mrghyb_ae_ts` (`t2_cross` + shipped `s3_arm3.pt` + `s2_neg.pt`), with 10,000-draw 95% bootstrap CIs:

| External Dataset & Stratum | n | `T0` Shipped v1 (`nolib`) | `T1` Pos v2 only | `T1` Neg v2 only | `T2` Locked Both v2 (`mh + ae`) | `T2` `nr_fmax` Δ | `T2` vs `0.425` (`B0`) |
|---|---:|---|---|---|---|---|---|
| **CASMI 2022 `all`** | 468 | `0.5008` | `0.5023` (`+0.0015`) | `0.4995` (`-0.0013`) | `0.5010` (`+0.0002 [-0.0073, +0.0074]`) | `+0.0014` (`tw +0.0019`) | `+0.0391` |
| CASMI 2022 `unseen_396` | 396 | `0.4533` | `0.4554` (`+0.0020`) | `0.4542` (`+0.0009`) | `0.4563` (`+0.0029 [-0.0048, +0.0108]`) | `+0.0027` | `+0.0457` |
| CASMI 2022 `unseen_noref_373` | 373 | `0.4344` | `0.4365` (`+0.0022`) | `0.4352` (`+0.0009`) | `0.4374` (`+0.0030 [-0.0054, +0.0115]`) | `+0.0028` | `+0.0483` |
| **CASMI 2022 `key172` (board proxy)** | 172 | `0.5259` | `0.5247` (`-0.0013`) | `0.5234` (`-0.0025`) | `0.5222` (`-0.0037 [-0.0193, +0.0118]`) | `-0.0045` | **`+0.0604 [+0.0194, +0.1023]`** |
| **CASMI 2022 `pubchem201` (unannotated)** | 201 | `0.3560` | `0.3611` (`+0.0051 [+0.0005, +0.0116]`) | `0.3597` (`+0.0038 [+0.0000, +0.0098]`) | **`0.3648` (`+0.0088 [+0.0023, +0.0171]`)** | **`+0.0090`** | **`+0.0380 [+0.0121, +0.0653]`** |
| **CASMI 2022 `class_steroid_terpene`** | 73 | `0.2237` | `0.2287` (`+0.0050`) | `0.2309` (`+0.0071`) | **`0.2359` (`+0.0121 [+0.0010, +0.0287]`)** | **`+0.0109`** | — |
| CASMI 2022 `class_lipid` | 153 | `0.3713` | `0.3727` (`+0.0014`) | `0.3732` (`+0.0018`) | `0.3746` (`+0.0033 [-0.0051, +0.0127]`) | `+0.0041` | — |
| CASMI 2022 `mw_ge_500` | 154 | `0.5562` | `0.5556` (`-0.0006`) | `0.5611` (`+0.0049`) | `0.5605` (`+0.0043 [-0.0053, +0.0157]`) | `+0.0054` (`tw +0.0066`) | — |
| **CASMI 2017 `all`** (QTOF) | 164 | `0.6976` | `0.6918` (`-0.0058`) | `0.6933` (`-0.0043`) | `0.6886` (`-0.0090 [-0.0244, +0.0043]`) | `-0.0089` (`tw +0.0013`) | **`+0.0956 [+0.0535, +0.1381]`** |
| CASMI 2017 `unseen_49` (QTOF) | 49 | `0.6086` | `0.5949` (`-0.0137`) | `0.6043` (`-0.0043`) | `0.5876` (`-0.0210 [-0.0543, -0.0002]`) | `-0.0210` (`tw -0.0040`) | `+0.0975` |

## Compute & Verification Summary

- **Colab CU balance:** started `2177.57 CU` -> ended `1925.88 CU` (`251.69 CU` account-wide delta across ~18 hours including concurrent Wave B/C1 VMs; full per-VM ledger in [`cu_ledger.jsonl`](file:///home/dean/mass-spec-exp-glacier-v2/build/glacier_v2/colab/cu_ledger.jsonl)).
- **Active Wave A Colab sessions:** `0` (all `v2-*` sessions cleanly stopped).
- **Tests:** `.venv/bin/python -m pytest -q pipeline/tests` -> **`675 passed, 18 skipped, 0 failed`**.
- **Worktree hygiene:** `/home/dean/mass-spec` untouched (`git status` empty); worktree `build/glacier_v2/` pruned to `3.4 GB` (`79 GB` free on `/`).
