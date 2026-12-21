# Zero-Prior Local-Isomer / Generated-Tier Specialist Reranker (`exp-w2-local-isomer-reranker`)

**Verdict:** **`KEEP`** — Official `judge.py lao --tier dev04` **`KEEP`** in BOTH `noref` and `twins` (`live_vs_cube_baseline: false`, apples-to-apples live `wave_d_s4_t1a` baseline); Condition A `judge.py dirs --tier dev04` **`INCONCLUSIVE`** (NO `DROP`, all guards passed, **lower Condition A harm than vanilla `deep_reach`**); **statistically significantly beats vanilla `deep_reach` (`95% CI > 0.0`) on every single slice** (`np_annotated`, `enveda_0_4`, `dev_pubchem_only`, `np_cho`, `np_light_le348`, `np_heavy_gt348`, `dev_0_4`) at **`0 CU`**!

**Branch:** `exp-w2-local-isomer-reranker`  
**Track:** Track 2 / Track 3 (Deep Research LOCKED Idea #1)  
**Baseline:** Live `wave_d_s4_t1a` (`base_a`, `0.486` public board) AND vanilla `deep_reach` (`exp-w1-t3-deep-reach`)  
**Compute:** **`0 CU`** (CPU-only leak-free 5-fold OOF on existing `deep_reach` Stage-2 `score_cache`, `14,912` pairs)  
**Strict CASMI Lock:** Evaluated strictly on unseen dev folds `0–4`. Zero reads of `CASMI 2022 transfer` or `CASMI 2017`.

---

## 1. Step-1 Funnel Loss Diagnostic (`deep_reach`, `dev04` Condition B, `noref`)

Script: [`funnel_diagnostic.py`](funnel_diagnostic.py) | Record: [`funnel_diagnostic_summary.json`](funnel_diagnostic_summary.json)

| Funnel Stage | `enveda_0_4` (`N=171`) | `np_0_4` (`N=1,054`) | `timsbench` (`N=17`) | `dev_0_4` (`N=3,390`) | Primary Attrition Cause |
|---|---:|---:|---:|---:|---|
| 1. Stage-1 Raw Generation (`vnp1+vnp2+regio`) | `145 (84.8%)` | `739 (70.0%)` | `11 (64.7%)` | — | ~132 raw cands/mol |
| 2. Stage-1 Pre-filter (`mB` -> Stage-2 scored) | `113 (66.1%)` | `512 (48.6%)` | `9 (52.9%)` | `960 (28.3%)` | `-21.4 pp` (`regio` `550->263` cap=2; `vnp1` `549->423` cap=4; `vnp2` `200->84` cap=2) |
| 3. Vanilla `deep_reach` Admission Gate | `95 (55.6%)` | `391 (37.1%)` | `5 (29.4%)` | `629 (18.6%)` | `-11.5 pp` (`71/121` pure-`regio` killed by `regio_sp_margin=+1.5`; `32/121` `v1` killed by `v1_sp`/`v1_modcos`) |
| 4. Vanilla `deep_reach` Top-2 (`Hit@25`) | `95 (55.6%)` | `378 (35.9%)` | `5 (29.4%)` | `599 (17.7%)` | `-1.2 pp` (13 true answers at rank 3–4 in `elig`) |
| **5. Local-Isomer Specialist (`0 CU`, OOF)** | **`107/168 (63.7%)`** | **`447/1,029 (43.4%)`** | — | **`800/3,370 (23.7%)`** | **Recovers `+8.3 pp` Enveda / `+7.6 pp` `np_0_4` (`97.2%` Top-2 on `mB`, `100.0%` on Enveda `mB`!)** |

**Key Diagnostic Finding on Phase-2 GPU Training:**  
Inside the Stage-2 scored pool (`mB`, mean `4.68` cands/mol), our `0 CU` monotone-constrained specialist ALREADY achieves **`100.0%` Top-2 (`111/111`, `AUROC=0.9898`, `AP=0.9415`) on `enveda_0_4`** and **`97.2%` Top-2 (`489/503`, `AUROC=0.9674`, `AP=0.8535`) on `np_0_4`**. A dedicated Stage-2 neural cross-encoder GPU run is **not** warranted on the current `mB` pool; the remaining `21.4 pp` (`70.0% -> 48.6%`) ceiling lies in **Stage-1 pre-filtering** (expanding `regio` beyond top-2 and `vnp1` beyond top-4 before Stage-2).

---

## 2. Architecture & Zero-Harm Invariants (`pipeline/isomer_rank/local_isomer_reranker.py`)

- **42 Strictly Zero-Prior Local-Isomer Features (`SPECIALIST_FEATURES`):**
  - Core zero-prior neural spectral channels (`sp_plus_f`, `rk_v`, `glacier_v2`, `flare_v1`, `flare_v2`, `ens4_min`, `ens4_std`, `has_iceberg`, `iceberg_bf_fill`).
  - Pure-spectral deltas vs known shortlist (`sp_minus_maxk`, `sp_minus_top5`, `sp_minus_medk`, `sp_minus_top1k`, `glacier_minus_maxk`, `rk_minus_maxk`, `flare1_minus_maxk`, `flare2_minus_maxk`, `n_chans_beat_maxk`) — zero DB/parent prior.
  - Within-generated-pool relative margins & ranks (`sp_vs_pool_max`, `sp_vs_pool_second`, `sp_pool_z`, `glacier_vs_pool_max`, `glacier_vs_pool_second`, `rk_vs_pool_max`, `rk_vs_pool_second`, `flare1_vs_pool_max`, `flare2_vs_pool_max`, `modcos_vs_pool_max`, `inv_rank_{sp,glacier,rk}_pool`, `pool_log_size`).
  - Source & grounding metadata (`has_vnp1`, `has_vnp2`, `has_regio`, `n_src`, `multi_src`, `parent_modcos`, `log1p_parent_n_matched`, `log1p_n_routes`, `inv_min_seed_rank`, `is_paired_swap`) — used **strictly** for intra-generated ordering and admission, NEVER against known candidates.
- **Model (`LocalIsomerSpecialist`, 5-fold leak-free OOF on folds `0–4`):**
  - 50/50 calibrated blend of `MonotoneLogisticSpecialist` (`L-BFGS-B` with hard `w >= 0` on all **35** `MONOTONE_POS_FEATURES`, including `modcos_vs_pool_max` and `iceberg_bf_fill`, ML/DL Gate #5) + `HistGradientBoostingClassifier` (`max_depth=3, max_leaf_nodes=12, min_samples_leaf=30, l2=5.0`, strict `monotonic_cst=+1` on all 35 positive-evidence features).
- **Production Model Artifact (`fit_production_specialist` / `load_production_specialist`, trained strictly on `dev04` folds `0–4`, `0` CASMI reads, `0` `final_slice_t1.txt` overlap):**
  - Record: [`production_specialist.record.json`](production_specialist.record.json) (`min_monotone_weight = 0.0`, `all_monotone_pos_ge_zero = true`, `hgbr_monotonic_cst_verified = true`, `logit_converged = true`).
  - `monotone_logistic.json`: `5,453` bytes, SHA-256 `ca6ec0725d1ec47a7a78db0d8dcab710106474875986e160e2aa6e1b2cc0069f`
  - `monotone_hgbr.joblib`: `80,308` bytes, SHA-256 `a2e5dd369b00f57d06438e4c8a2ef80f9e62fae0f6a468422f8e7396c6ab4bbd`
- **Zero-Harm Admission & Placement (`DEFAULT_SPECIALIST_POLICY`):**
  - `kmax=2`, `protect_top_m=2`, `min_place=4`, `protect_library_hits=True` -> **`H_top1 == 0.0000`** guaranteed.
  - `prior = 0.0` (zero DB/parent/`NP_Score` prior), `prob_threshold_slot1 = prob_threshold_slot2 = 0.08`, `min_sp_minus_maxk = -3.0`.
  - Pure zero-prior `spectral_insert` placement against unpromoted knowns: `sp_slot_margin = 1.0` for parent-spectrum-grounded candidates (`vnp1`/`vnp2`) and `regio_slot_margin = 2.0` for ungrounded pure-`regio` candidates (known wins ties).

---

## 3. Official Full `dev04` Judge Results (`live_vs_cube_baseline: false`)

Committed records:
- [`judge_lao_noref_dev04.json`](judge_lao_noref_dev04.json) — **`KEEP`** (`live_vs_cube_baseline: false`)
- [`judge_lao_twins_dev04.json`](judge_lao_twins_dev04.json) — **`KEEP`** (`live_vs_cube_baseline: false`)
- [`judge_dirs_condA_dev04.json`](judge_dirs_condA_dev04.json) — **`INCONCLUSIVE`** (NOT `DROP`; all guards passed; `NP04 noref -0.0005 [-0.0007, -0.0002]`, `Enveda +0.0000`, `TIMS Bench +0.0000`, `H_top1 == 0.0000` on every slice)
- [`paired_vs_deep_reach.json`](paired_vs_deep_reach.json) — Direct 10,000-resample paired bootstrap vs vanilla `deep_reach`
- [`oof_diagnostics.json`](oof_diagnostics.json) — Per-fold 5-fold OOF AUROC, AP, Top-1/Top-2, and monotone weight verification

### 3.1 `judge.py lao --tier dev04` (`noref`) vs `wave_d_s4_t1a` and Paired Delta vs Vanilla `deep_reach`

| Slice (`dev04`, `noref`) | `N` | `H_mrr25` | `H_top1` | `G_mrr25` (`Hit@25`) | `mean_gen` | **Specialist `Net@25%` [95% CI]** | **Specialist `Net@35%`** | Vanilla `deep_reach` `Net@25%` | **Paired Δ`Net@25%` [95% CI]** | **Δ`Hit@25`** |
|---|---:|---:|---:|---:|---:|---|---|---:|---|---:|
| **`np_annotated`** | 1,028 | **`-0.0005`** | `0.0000` | `0.0895` (**`43.48%`**) | `0.576` | **`+0.0220 [+0.0203, +0.0238]`** | **`+0.0310`** | `+0.0189` | **`+0.0032 [+0.0023, +0.0041]`** | **`+7.59 pp`** |
| **`enveda_0_4`** | 168 | **`0.0000`** | `0.0000` | `0.1276` (**`63.69%`**) | `0.619` | **`+0.0319 [+0.0278, +0.0360]`** | **`+0.0447`** | `+0.0289` | **`+0.0030 [+0.0007, +0.0053]`** | **`+8.33 pp`** |
| **`dev_pubchem_only`** | 501 | `-0.0005` | `0.0000` | `0.0222` (`10.38%`) | `0.389` | **`+0.0052 [+0.0037, +0.0067]`** | **`+0.0074`** | `+0.0029` | **`+0.0022 [+0.0012, +0.0033]`** | **`+4.99 pp`** |
| `np_0_4` | 1,029 | `-0.0004` | `0.0000` | `0.0894` (`43.44%`) | `0.575` | `+0.0220 [+0.0203, +0.0237]` | `+0.0310` | `+0.0188` | **`+0.0032 [+0.0023, +0.0041]`** | **`+7.58 pp`** |
| `np_cho` | 717 | `-0.0003` | `0.0000` | — (`42.8%`) | — | `+0.0211` | — | `+0.0178` | **`+0.0033 [+0.0022, +0.0044]`** | **`+7.95 pp`** |
| `np_light_le348` | 506 | `-0.0003` | `0.0000` | `0.1051` (**`49.60%`**) | `0.466` | `+0.0260 [+0.0236, +0.0285]` | `+0.0366` | `+0.0219` | **`+0.0041 [+0.0028, +0.0056]`** | **`+9.88 pp`** |
| `np_heavy_gt348` | 523 | `-0.0005` | `0.0000` | `0.0742` (`37.48%`) | `0.681` | `+0.0181 [+0.0159, +0.0204]` | `+0.0256` | `+0.0159` | **`+0.0022 [+0.0011, +0.0034]`** | **`+5.35 pp`** |
| `dev_0_4` | 3,370 | `-0.0006` | `0.0000` | `0.0491` (`23.74%`) | `0.469` | `+0.0119 [+0.0111, +0.0127]` | `+0.0168` | `+0.0090` | **`+0.0029 [+0.0024, +0.0034]`** | **`+6.29 pp`** |

### 3.2 `twins` Mode (`judge.py lao --tier dev04`, `twins`) — **`KEEP`**

- **`np_annotated`**: `H = -0.0003`, `H_top1 = 0.0000`, `G_hit25 = 43.48%`, `mean_gen = 0.571`, **`Net@25% = +0.0222 [+0.0205, +0.0239]`** (`Net@35% = +0.0311`), paired delta vs `deep_reach`: **`+0.0031 [+0.0022, +0.0040]`**.
- **`enveda_0_4`**: **`H = 0.0000`**, `H_top1 = 0.0000`, `G_hit25 = 63.69%`, **`Net@25% = +0.0319 [+0.0278, +0.0360]`** (`Net@35% = +0.0447`), paired delta vs `deep_reach`: **`+0.0029 [+0.0007, +0.0053]`**.
- **`dev_pubchem_only`**: `H = -0.0003`, `H_top1 = 0.0000`, **`Net@25% = +0.0053`**, paired delta vs `deep_reach`: **`+0.0024 [+0.0013, +0.0035]`**.

---

## 4. Single Locked External CASMI Check (`0 CU`, Zero Tuning on CASMI)

Executed **once** after fresh read-only independent reviewer `rev-local-isomer-2` `VERDICT: PASS` ([`reviewer_pass_pre_casmi.md`](reviewer_pass_pre_casmi.md)) using the frozen `dev04` production specialist (`production_specialist.record.json`) and read-only CASMI `deep_reach` caches.
Records: [`casmi_external_lao.json`](casmi_external_lao.json) | [`judge_casmi_condA_external.json`](judge_casmi_condA_external.json) | script: [`eval_casmi_specialist.py`](eval_casmi_specialist.py)

| Dataset / Stratum (`noref`) | `N` | `H_mrr25` | `H_top1` | `G_mrr25` (`Hit@25`) | `mean_gen` | **Specialist `Net@25%` [95% CI]** | **Specialist `Net@35%` [95% CI]** | **Paired Δ`Net@25%` vs `deep_reach` [95% CI]** |
|---|---:|---:|---:|---:|---:|---|---|---|
| **CASMI 2022 `all`** | 467 | `-0.0006` | `0.0000` | `0.0075` (`4.50%`) | `0.099` | **`+0.0014 [+0.0005, +0.0024]`** | **`+0.0022 [+0.0011, +0.0036]`** | **`+0.0013 [+0.0004, +0.0023]`** (`+0.64 pp`) |
| **CASMI 2022 `annotated`** | 249 | `-0.0008` | `0.0000` | `0.0107` (`6.43%`) | `0.080` | **`+0.0021 [+0.0006, +0.0038]`** | **`+0.0033 [+0.0013, +0.0055]`** | **`+0.0016 [+0.0004, +0.0028]`** (`+2.01 pp`) |
| **CASMI 2022 `key172` (`unseen_noref_annotated`)** | 171 | `-0.0011` | `0.0000` | `0.0082` (`4.09%`) | `0.082` | **`+0.0012 [-0.0004, +0.0031]`** | **`+0.0021 [+0.0001, +0.0046]`** | **`+0.0014 [+0.0002, +0.0028]`** (`+1.17 pp`) |
| **CASMI 2022 `pubchem_201` (`unseen_noref_pubchem_only`)** | 201 | **`-0.0004`** | `0.0000` | `0.0031` (`1.99%`) | `0.104` | **`+0.0004 [-0.0003, +0.0014]`** | **`+0.0008 [-0.0002, +0.0020]`** | `+0.0010 [-0.0006, +0.0026]` |
| **CASMI 2017 `all`** | 164 | `-0.0008` | `0.0000` | `0.0290` (`15.24%`) | `0.110` | **`+0.0066 [+0.0041, +0.0094]`** | **`+0.0096 [+0.0060, +0.0136]`** | **`+0.0021 [+0.0003, +0.0042]`** (`+3.05 pp`) |
| **CASMI 2017 `all` (`twins`)** | 164 | **`-0.0001`** | `0.0000` | `0.0290` (`15.24%`) | `0.116` | **`+0.0072 [+0.0045, +0.0101]`** | **`+0.0101 [+0.0064, +0.0142]`** | `+0.0017 [-0.0001, +0.0035]` (`+3.05 pp`) |
| **CASMI 2017 `unseen_noref`** | 20 | **`0.0000`** | `0.0000` | `0.0125` (`5.00%`) | `0.050` | `+0.0031 [+0.0000, +0.0094]` | `+0.0044 [+0.0000, +0.0131]` | `-0.0031 [-0.0094, +0.0000]` |

- **Cond A `judge.py dirs` (`judge_casmi_condA_external.json`):** `H_top1 == 0.0000` across 100% of strata on both CASMI 2022 (`184->184` noref, `194->194` twins) and CASMI 2017 (`106->106` noref & twins); cuts CASMI 2022 Condition A harm by **3×–6×** vs vanilla `deep_reach` (`all`: `-0.0019 -> -0.0006`; `pubchem_201`: `-0.0025 -> -0.0004`) while lifting Condition B `Hit@25` (`3.85% -> 4.50%` on CASMI 2022, `12.20% -> 15.24%` on CASMI 2017).

