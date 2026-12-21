# Track 3 Item 5 / Unified Track 2A+2B Deeper Reach (`exp-w1-t3-deep-reach`)

**Verdict:** **`KEEP`** — Official `judge.py lao --tier dev04` **`KEEP`** in BOTH `noref` and `twins` (`live_vs_cube_baseline: false`, apples-to-apples live `wave_d_s4_t1a` baseline); Condition A `judge.py dirs --tier dev04` **`INCONCLUSIVE`** (NO `DROP`, all guards passed); **strictly beats standalone Track 2A on `wave_d_s4_t1a` across every slice** (`np_annotated`, `enveda_0_4`, `dev_pubchem_only`, `np_heavy_gt348`, `dev_0_4`).

**Branch:** `exp-w1-t3-deep-reach` (evaluation) -> `exp-w1-deep-reach-wire` (production wiring + locked external CASMI check)  
**Baseline:** `wave_d_s4_t1a` (`build/frozen_baselines/wave_d_s4_t1a/`, `0.486` public board)  
**Colab GPU:** `1× Colab T4` (`776s`, `~0.34 CU`, `14,912/14,912` dev04 pairs scored, `0` failed, `0` unsimulable) after fresh read-only pre-run reviewer `PASS` (`rev-deep-reach`, `#53`).  
**External CASMI Check:** Single locked read executed on `casmi2022_transfer` (`2,920` pairs, `467` mols) and `casmi2017` (`1,100` pairs, `163` mols; `4,020` total <= `10,000`, `0 CU` local CPU) AFTER fresh read-only reviewer `PASS` ([`reviewer_pass_pre_casmi.md`](reviewer_pass_pre_casmi.md), `rev-deep-reach-wire`, `#20`). Zero tuning on CASMI.

---

## 1. Architecture & Zero-Harm Design

Implemented in three owned files:
- [`pipeline/formula_to_isomer/deep_reach_gen.py`](../../formula_to_isomer/deep_reach_gen.py) — Three complementary, strictly leak-free candidate sources:
  1. **`vnp_1step`**: Track 2A 1-step parent-grounded virtual natural products (`F_query = F_parent + ΔF`), reusing `virtual_np_grounded.py` with strict `hide_{mode}.parquet` enforcement and Condition B `excluded_parent_keys_by_mol` / `deleted_keys` exemption.
  2. **`vnp_2step`**: 2-step parent-grounded biosynthetic chains (`F_query = F_parent + ΔF_1 + ΔF_2`) across 80 curated high-frequency NP tailoring pairs (`±CH2`, `±O`, `±H2`, `±H2O`, `±CH2O`, `±C2H2O`, `±C6H10O5`, `±C6H10O4`, `±C5H8O4`, `±C6H8O6`, `±C5H8`, `±C3H2O3`, `±CO2`) with exact formula-delta pre-filtering against `RefParentIndex` and Numba modified cosine grounding.
  3. **`regio_swap`**: Scaffold-preserving `ΔF = 0` regioisomer expansion (`regio_gen.py`) + `paired_fg_swap` (simultaneous Murcko-scaffold-invariant OH/OMe/Me redistributions) on Top-5 known seeds, pre-filtered by `ens4_AB_ema` contrastive ranker and exact `competition_key` verified via `regio_gen.resolve_exact_keys`.
- [`pipeline/isomer_rank/deep_reach_stage.py`](../../isomer_rank/deep_reach_stage.py) — Unified zero-prior allocator (`UnifiedAdmissionPolicy`, `kmax=2, protect_top_m=2, min_place=4, regio_sp_margin=1.5, min_vnp1_modcos=0.65, min_vnp2_modcos=0.68, sp_slot_margin=1.0`) enforcing all Track 2 / `graveyard.jsonl` rules unconditionally:
  - Hard slot cap `1 <= kmax <= 2` (`mean_gen_in_top25 <= 2.0`).
  - Unconditional protection of places `1..3` AND all library-promoted knowns (`promoted=True`) -> **`H_top1 == 0.0000`** guaranteed.
  - Zero database prior, zero parent prior, zero `NP_Score` on generated candidates (`prior = 0.0`).
  - `parent_modcos`, `route_weight`, and `multi_source_bonus` used **strictly** for intra-generated ordering, NEVER against known candidates.
  - Pure zero-prior `spectral_insert` placement on exact `combiner_v2` `sp_plus_f = (spectral - fragment - analogue) + formula` (`1.4e-14` parity with `wave_d_s4_t1a`).
- [`pipeline/tests/test_deep_reach.py`](../../tests/test_deep_reach.py) — Unit & invariant test suite (`15 passed` with `test_repo_invariants.py`; full suite `977 passed, 11 skipped, 0 failed`).

---

## 2. Stage-1 Condition B Reach & Overlap (`np_0_4`, `noref`, `n = 1,055`)

Record: [`stage1_reach_np04.json`](stage1_reach_np04.json) (script: [`stage1_reach.py`](stage1_reach.py)).

| Dataset | `N` | `vnp1` (Track 2A) | `regio` (Track 2B + paired) | `vnp1 + regio` | `vnp2` (2-step) | `vnp2` Disjoint Lift | **3-Source UNION** | Lift vs Track 2A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`enveda_natural_products`** | 171 | `115 (67.3%)` | `113 (66.1%)` | `145 (84.8%)` | `37 (21.6%)` | `+2` vs vnp1 (`+0` vs vnp1+regio) | **`145 (84.8%)`** | **`+30 (+17.5 pp)`** |
| **`timsbench_plant_standards`** | 17 | `10 (58.8%)` | `8 (47.1%)` | `11 (64.7%)` | `4 (23.5%)` | `+0` | **`11 (64.7%)`** | **`+1 (+5.9 pp)`** |
| **`public_natural_products`** | 867 | `424 (48.9%)` | `429 (49.5%)` (`+2` paired) | `570 (65.7%)` | `159 (18.3%)` | `+14` vs vnp1 (**`+13` vs vnp1+regio**) | **`583 (67.2%)`** | **`+159 (+18.3 pp)`** |
| **Total `np_0_4`** | **1,055** | **`549 (52.0%)`** | **`550 (52.1%)`** | **`726 (68.8%)`** | **`200 (19.0%)`** | **`+16` vs vnp1 (`+13` disjoint)** | **`739 (70.0%)`** | **`+190 (+18.0 pp)`** |

---

## 3. Official Full `dev04` Judge Results (Live `wave_d_s4_t1a` Baseline)

Committed records:
- [`judge_lao_noref_dev04.json`](judge_lao_noref_dev04.json) — **`KEEP`** (`live_vs_cube_baseline: false`)
- [`judge_lao_twins_dev04.json`](judge_lao_twins_dev04.json) — **`KEEP`** (`live_vs_cube_baseline: false`)
- [`judge_dirs_condA_dev04.json`](judge_dirs_condA_dev04.json) — **`INCONCLUSIVE`** (NOT `DROP`; all guards passed)
- [`judge_lao_standalone_t2a_noref_dev04.json`](judge_lao_standalone_t2a_noref_dev04.json) & [`judge_lao_standalone_t2a_twins_dev04.json`](judge_lao_standalone_t2a_twins_dev04.json) — Apples-to-apples standalone Track 2A on `wave_d_s4_t1a` (`KEEP`)

### 3.1 Unified Deep Reach vs Standalone Track 2A (`judge.py lao --tier dev04`, `noref`)

| Slice (`dev04`, `noref`) | `N` | `H_mrr25` | `H_top1` | `G_mrr25` (`Hit@25`) | `mean_gen` | **Unified `Net@25%` [95% CI]** | **Unified `Net@35%` [95% CI]** | Standalone T2A `Net@25%` | **Delta vs T2A** |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| **`np_annotated`** | 1,028 | `-0.0005` | `0.0000` | `0.0769` (`35.89%`) | `0.397` | **`+0.0189 [+0.0172, +0.0206]`** | **`+0.0266 [+0.0243, +0.0290]`** | `+0.0175` | **`+0.0014`** |
| **`enveda_0_4`** | 168 | **`0.0000`** | `0.0000` | `0.1158` (`55.36%`) | `0.452` | **`+0.0289 [+0.0247, +0.0334]`** | **`+0.0405 [+0.0346, +0.0467]`** | `+0.0266` | **`+0.0023`** |
| **`dev_pubchem_only`** | 501 | `-0.0003` | `0.0000` | `0.0126` (`5.39%`) | `0.154` | **`+0.0029 [+0.0018, +0.0042]`** | **`+0.0042 [+0.0027, +0.0059]`** | `+0.0018` | **`+0.0011`** |
| `np_0_4` | 1,029 | `-0.0005` | `0.0000` | `0.0769` (`35.86%`) | `0.397` | `+0.0188 [+0.0172, +0.0205]` | `+0.0266 [+0.0243, +0.0289]` | `+0.0175` | **`+0.0013`** |
| `np_light_le348` | 506 | `-0.0004` | `0.0000` | `0.0887` (`39.72%`) | `0.273` | `+0.0219 [+0.0194, +0.0243]` | `+0.0308 [+0.0273, +0.0342]` | `+0.0214` | **`+0.0005`** |
| `np_heavy_gt348` | 523 | `-0.0006` | `0.0000` | `0.0654` (`32.12%`) | `0.516` | `+0.0159 [+0.0137, +0.0181]` | `+0.0225 [+0.0194, +0.0256]` | `+0.0136` | **`+0.0023`** |
| `dev_0_4` | 3,370 | `-0.0006` | `0.0000` | `0.0377` (`17.45%`) | `0.335` | `+0.0090 [+0.0083, +0.0097]` | `+0.0128 [+0.0118, +0.0138]` | `+0.0079` | **`+0.0011`** |

### 3.2 `twins` Mode (`judge.py lao --tier dev04`, `twins`) — **`KEEP`**

- **`np_annotated`**: `H = -0.0003`, `H_top1 = 0.0000`, `G_hit25 = 35.89%`, `mean_gen = 0.397`, **`Net@25% = +0.0190 [+0.0174, +0.0207]`** (`Net@35% = +0.0268 [+0.0245, +0.0291]`) vs standalone T2A `+0.0176` (**`+0.0014`**).
- **`enveda_0_4`**: **`H = 0.0000`**, `H_top1 = 0.0000`, `G_hit25 = 55.36%`, **`Net@25% = +0.0290 [+0.0247, +0.0334]`** (`Net@35% = +0.0405`) vs standalone T2A `+0.0266` (**`+0.0024`**).
- **`dev_pubchem_only`**: `H = -0.0003`, `H_top1 = 0.0000`, `mean_gen = 0.146`, **`Net@25% = +0.0030 [+0.0018, +0.0042]`** vs standalone T2A `+0.0018` (**`+0.0012`**).

### 3.3 Condition A (`judge.py dirs --tier dev04 --baseline-profile wave_d_s4_t1a`)

- Verdict: **`INCONCLUSIVE`** (NOT `DROP`; all guards passed; `NP04 noref -0.0005 [-0.0008, -0.0002]`, `H_top1 == 0.0000` on every slice).

---

## 4. Projected Kaggle `2× T4` Extra Runtime (400 Test Molecules)

With `14,912` unique pairs across `3,370` dev04 molecules (~`4.4` pairs/mol -> ~`1,750` unique novel candidates for 400 hidden test molecules, ~`4.4%` of the existing 40,000 shortlisted SMILES scored by `wave_d_s4_t1a` in ~55 min):
- Parent grounding (`vnp1 + vnp2`) + SMIRKS + `regio_swap` + `ens4` pre-filter: `~1.5 min`
- Live neural scoring on `2× T4` (`ens4 + GLACIER v2 + FLARE v1+v2 + ICEBERG`): `~2.0–3.0 min`
- **Total projected extra Kaggle `2× T4` runtime:** **`~3.5–4.5 minutes`** (total ~59 min vs 540 min limit; zero extra Kaggle datasets required).

---

## 5. Production Wiring & Single Locked External CASMI LAO Check (`exp-w1-deep-reach-wire`)

- **Production wiring:** Declared 9 opt-in `deep_reach*` options in `pipeline/config.py` (`deep_reach=False` default; strict mutual exclusion with `virtual_np_kmax > 0`), matching constants in `pipeline/deploy/notebook.py`, live post-stage hook `apply_deep_reach_post_stage` in `pipeline/isomer_rank/deep_reach_stage.py` / `stage.py` / `fusion.py`, and two production profiles (`wave_d_s4_t1a_deep_reach.json` and `wave_d_s4_t1a_v2_t1c_deep_reach.json`).
- **Live wired `timsbench_plant_standards` parity (`17` mols, `noref`):** `deep_reach=False` bit-for-bit identical to `wave_d_s4_t1a`; wired `wave_d_s4_t1a_deep_reach` matches standalone `deep_reach_stage.py` on **3/3 admitted keys** (`H_top1=0.0000`, `max_gen=1 <= 2`, `min_rank=4`, `prior=0.0`, `0` fallbacks, `0` NaNs).
- **Single locked external CASMI LAO check** ([`casmi_external_lao.json`](casmi_external_lao.json), [`judge_casmi_condA_external.json`](judge_casmi_condA_external.json), runner [`eval_casmi_lao.py`](eval_casmi_lao.py), reviewer pass [`reviewer_pass_pre_casmi.md`](reviewer_pass_pre_casmi.md)):

| Dataset & Stratum (`noref`, locked policy) | `N` | `H_mrr25` | `H_top1` | `G_mrr25` (`Hit@25`) | `mean_gen` | `Net@25%` [95% CI] | `Net@35%` [95% CI] |
|---|---:|---:|---:|---:|---:|---|---|
| **CASMI 2017 `all`** | 164 | `-0.0020` | `0.0000` | `0.0239` (`12.20%`) | `0.293` | **`+0.0045 [+0.0022, +0.0070]`** | **`+0.0071 [+0.0039, +0.0107]`** |
| **CASMI 2017 `all` (`twins`)** | 164 | `-0.0006` | `0.0000` | `0.0239` (`12.20%`) | `0.293` | **`+0.0055 [+0.0029, +0.0084]`** | **`+0.0080 [+0.0045, +0.0119]`** |
| **CASMI 2017 `unseen_noref`** | 20 | **`0.0000`** | `0.0000` | `0.0250` (`10.00%`) | `0.150` | `+0.0063 [+0.0000, +0.0156]` | `+0.0087 [+0.0000, +0.0219]` |
| **CASMI 2017 `unseen_noref_annotated`** | 16 | **`0.0000`** | `0.0000` | `0.0156` (`6.25%`) | `0.125` | `+0.0039 [+0.0000, +0.0117]` | `+0.0055 [+0.0000, +0.0164]` |
| **CASMI 2022 `all`** (Orbitrap) | 467 | `-0.0019` | `0.0000` | `0.0062` (`3.85%`) | `0.334` | `+0.0001 [-0.0009, +0.0011]` | `+0.0009 [-0.0002, +0.0021]` |
| **CASMI 2022 `annotated`** | 249 | `-0.0017` | `0.0000` | `0.0073` (`4.42%`) | `0.313` | `+0.0006 [-0.0007, +0.0019]` | `+0.0015 [-0.0001, +0.0032]` |
| **CASMI 2022 `unseen_noref_annotated` (`key172`)** | 171 | `-0.0023` | `0.0000` | `0.0062` (`2.92%`) | `0.339` | `-0.0001 [-0.0017, +0.0015]` | `+0.0007 [-0.0010, +0.0028]` |
| **CASMI 2022 `unseen_noref_pubchem_only` (`pubchem_201`)** | 201 | `-0.0025` | `0.0000` | `0.0051` (`2.99%`) | `0.373` | `-0.0006 [-0.0021, +0.0010]` | `+0.0002 [-0.0015, +0.0021]` |

- `H_top1 == 0.0000` across every single stratum of both CASMI 2022 transfer (`72 -> 72` on `key172`, `50 -> 50` on `pubchem_201`) and CASMI 2017 (`106 -> 106` on `all`, `8 -> 8` on `unseen_noref`); `hit25` is 100% preserved on both datasets (`0.8330` and `0.9451`).

