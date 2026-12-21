# Wave 14 T03 — Read-Only Diagnostics (`M1`, `M2`, `M10`)

0-CU local CPU diagnostics (`0` CASMI files read, `0` cluster-out leaks) evaluating three Round 6 kill gates on branch `exp-w14-t03-diag-m1-m2-m10`:

| Gate | Diagnostic | Criterion | Measured Result | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **`T20` (`#70` 2-step Reach)** | `M1` Bucket 3 (Cluster-Out SMIRKS) | 2-step reaches `>= +5%` more cluster-out answers than 1-step | Curated 1-hop -> 2-hop: `enveda_0_4` misses `36 -> 58` (`+61.1%` rel / `+23.91 pp`), `np_0_4` misses `270 -> 428` (`+58.5%` rel / `+23.65 pp`), `timstof_np_expanded` misses `154 -> 273` (`+77.3%` rel / `+9.03 pp`) | **GO** |
| **`T15` (`#69` within-pool specialist)** | `M1` Bucket 4 (Cluster-Out Survival, strict int-fold OOF + `P4._build_known_ctx`) | `LocalIsomerSpecialist` within-pool Top-1 drops `>= 5 pp` below `86.67%` answer-out rate | `enveda_0_4` OOF v1 (`n=76` paired): full AO `117/135 (86.67%)`, paired AO `64/76 (84.21%)` -> CO `66/76 (86.84%)` (`-2.63 pp` paired drop, `-0.17 pp` vs `86.67%`). However, `sp_plus_f`-only jumped `46.1% -> 60.5%` paired, shrinking specialist margin over `sp_plus_f` from `+38.2 pp` to `+26.3 pp` (`-11.9 pp`). **Scope note:** tests within-pool Cond-B ranking only; does **NOT** test `#79`'s cross-query `Class 2B` displacement calibration. | **DROP `#69` within-pool** (`#79` cross-query untested) |
| **`T13` (`#78` Class 2B Known-Key)** | `M10` (`boardsim_ac` Class 2B, with `cand_key != seed_key` MMP self-seed guard) | Drops if `< 5.0%` of Class 2B molecules have truth below Place 3 AND generated with known-key filter off | `187 / 1,701 (10.99%)` of all `Class 2B` molecules (`29.54%` of the `633` sitting below Place 3); `>= 5.37%` on every stratum (`enveda_0_4` `28.57%`, `timsbench` `35.29%`, `gnps_coconut` `12.22%`, `gnps_np_analog` `5.37%`) | **GO** |

---

## 1. `M1` — Cluster-Out Reach Funnel (`Tier 3B`, `tau_cluster = 0.72`)

All four PG-06 funnel scripts were adapted to strict `boardsim_ac_data.compute_congener_exclusions(..., regime="tier3b", tau_cluster=0.72)` and `filter_generated_by_parent_exclusion(..., strict_tier3b=True)` with canonical `tot_base` seed ordering (matching `boardsim_ac.py:1084-1094` so Buckets 1–3 and Bucket 4 agree on cluster-out hit sets: `76` Enveda, `383` `timstof_np_expanded`), and tabulated across dev04 slices plus the `1,701`-molecule `timstof_np_expanded` primary pool.

### Bucket 1 — Parent-Pool Proximity (`m1_bucket1_parent_proximity.json`)
Combined parent pool: `513,366` unique IK14s (`419,506` COCONUT + `93,860` ref-only e180-excluded; `cluster_leaks = 0` verified).

| Slice | `N` | Close Parent (`T>=0.60, |dMW|<=180`) | Close (`T>=0.50`) | Median `top1 T4096` | `top1` in 1-step Delta |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `enveda_0_4_co_miss` | 92 | 89 (96.7%) | 92 (100.0%) | 0.7143 | 37 |
| `np_0_4_co_miss` | 668 | 577 (86.4%) | 609 (91.2%) | 0.7083 | 273 |
| `timstof_np_expanded_all` | 1,701 | 1,148 (67.5%) | 1,406 (82.7%) | 0.6744 | 361 |
| `timstof_np_expanded_co_miss` | 1,318 | 855 (64.9%) | 1,070 (81.2%) | 0.6667 | 232 |

### Bucket 2 — Parent Retrieval Rank (`m1_bucket2_parent_retrieval_rank.json`)
Under strict cluster-out, the 1-step delta filter becomes the dominant retrieval bottleneck:

| Slice (`T>=0.60, |dMW|<=180` CO misses) | `N` | Actual `top_25` | Unreached by 1-step Delta | Virtual `top_25` (if delta added) | Median Direct `modcos` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `enveda_0_4_close60_co_miss` | 89 | 15 (16.9%) | 54 (60.7%) | 49 (55.1%) | 0.6000 |
| `np_0_4_close60_co_miss` | 577 | 110 (19.1%) | 325 (56.3%) | 284 (49.2%) | 0.4809 |
| `timstof_np_expanded_close60_co_miss` | 855 | 115 (13.5%) | 665 (77.8%) | 657 (76.8%) | 0.5185 |

### Bucket 3 — 2-Hop & Expanded SMIRKS Oracle (`m1_bucket3_smirks_oracle.json`) — **`T20` Gate: GO**
Unlike answer-out PG-06 (where 2-step added `+0/33` on Enveda), under cluster-out **2-hop curated SMIRKS delivers a `+58.5%` to `+77.3%` relative recall jump** (at `11.2x–14.2x` branching):

| Cluster-Out Missed Slice | `N` | `curated_1hop` | `curated_2hop` | Curated Lift (`rel` / `abs`) | Branching Ratio | `expanded_1hop` | `expanded_2hop` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `enveda_0_4_co_misses` | 92 | 36 (39.1%) | 58 (63.0%) | `+22` (`+61.1%` / `+23.91 pp`) | `14.17x` | 37 | 58 |
| `np_0_4_co_misses` | 668 | 270 (40.4%) | 428 (64.1%) | `+158` (`+58.5%` / `+23.65 pp`) | `11.16x` | 274 | 436 |
| `timstof_np_expanded_co_misses` | 1,318 | 154 (11.7%) | 273 (20.7%) | `+119` (`+77.3%` / `+9.03 pp`) | `11.46x` | 156 | 275 |

Note: Expanded biosynthetic SMIRKS adds negligible recall over curated 2-hop (`58 -> 58` Enveda, `273 -> 275` `timstof_np_expanded`); the gain comes from 2-hop application of existing curated reactions.

### Bucket 4 — Cluster-Out Specialist Survival Curve (`m1_bucket4_survival_curve.json`) — **Paired AO vs CO & `T15` Scope**
Verified via empty-exclusion identity control (`P4._build_known_ctx` + strict `oof_models_ao[int(it["fold"])]`): reproduces `117/135 (86.67%)` on `enveda_0_4` and `521/679 (76.73%)` on `np_0_4` bit-exact.

Paired AO vs CO on the **exact same surviving CO molecules** (`oof_v1_specialist`, strict integer-fold OOF):

| Slice | Full AO Spec Top-1 (`sp_only`, margin) | Paired `N` | Paired AO Spec Top-1 (`sp_only`, margin) | CO Spec Top-1 (`sp_only`, margin) | Paired Spec Drop | Margin Change (Paired) |
| :--- | :--- | ---: | :--- | :--- | ---: | ---: |
| `enveda_0_4` | `117/135` 86.67% (41.5%, +45.2 pp) | 76 | `64/76` 84.21% (46.1%, +38.2 pp) | `66/76` **86.84%** (60.5%, +26.3 pp) | `-2.63 pp` (higher) | `-11.9 pp` |
| `np_0_4` | `521/679` 76.73% (43.1%, +33.6 pp) | 360 | `276/360` 76.67% (47.8%, +28.9 pp) | `286/360` **79.44%** (55.6%, +23.9 pp) | `-2.77 pp` (higher) | `-5.0 pp` |
| `timstof_np_expanded` | `480/681` 70.48% (43.8%, +26.7 pp) | 383 | `264/383` 68.93% (46.2%, +22.7 pp) | `283/383` **73.89%** (54.0%, +19.8 pp) | `-4.96 pp` (higher) | `-2.9 pp` |
| `dev_0_4` | `991/1481` 66.91% (39.4%, +27.5 pp) | 753 | `505/753` 67.07% (44.2%, +22.9 pp) | `537/753` **71.31%** (50.7%, +20.6 pp) | `-4.24 pp` (higher) | `-2.3 pp` |

(`prod_specialist` shows the same pattern: `enveda_0_4` paired AO `66/76 [86.84%]` -> CO `67/76 [88.16%]`, `-1.32 pp` paired drop.)

**Interpretation & Scope:** On the literal Round 6 within-pool Top-1 accuracy kill gate (`drop >= 5 pp` below `86.67%`), `LocalIsomerSpecialist` does **not** drop (`enveda_0_4` CO `86.84%` vs full AO `86.67%` [`-0.17 pp`] and paired AO `84.21%` [`-2.63 pp`]), so **`#69` (within-pool specialist upgrade) is DROP**. However, because removing congener parents shrinks the generated pool, `sp_plus_f`-only Top-1 jumps sharply (`46.1% -> 60.5%` paired on `enveda_0_4`), shrinking the specialist's added margin over `sp_plus_f` from `+38.2 pp` to `+26.3 pp` (`-11.9 pp`). Crucially, **Bucket 4 tests within-pool Condition-B ranking only and does NOT test `#79`'s cross-query `Class 2B` displacement calibration**.

---

## 2. `M2` — Updated Local Loss Table on `0.492` Stack (`m2_local_loss.json`)

Mutually exclusive 8-bucket counts on folds 0–4 (`enveda_0_4` `n=168`, `timsbench` `n=17`, combined `n=185`), compared against the stale `0.486` baseline (`research/pipeline-improvements-2026-12-03:pipeline/results/deep_research_2026-12-03/records/a2_local_loss.json`, `wave_d_s4_t1a` + `reach_v3`):

| Profile & Mode | `MRR@25` | `place_1` | `wrong_lib_promo` | `places_2_to_3` | `places_4_to_25` | `in_sl_not_25` | `cut_before_sl` | `not_gen` | `wrong_form` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stale `0.486`** Cond-A `enveda` `noref` | 0.8353 | 124 | 23 | 13 | 4 | 2 | 0 | 0 | 2 |
| **`tier_cal_p59v2`** Cond-A `enveda` `noref` | **0.8587** | **131** | **16** | 12 | 5 | 2 | 0 | 0 | 2 |
| **`shift_p59v2_fb_w13c1`** Cond-A `enveda` `noref` | **0.8587** | **131** | **16** | 12 | 5 | 2 | 0 | 0 | 2 |
| **Stale `0.486`** Cond-A `comb185` `noref` | 0.8423 | 138 | 24 | 15 | 4 | 2 | 0 | 0 | 2 |
| **`0.492` stack** Cond-A `comb185` `noref` | **0.8636** | **145** | **17** | 14 | 5 | 2 | 0 | 0 | 2 |
| **Stale `0.486`** Cond-B LAO `enveda` `noref` | 0.1808 | 0 | 8 | 48 | 54 | 25 | 9 | 15 | 9 |
| **`shift_p59v2_fb_w13c1`** Cond-B LAO `enveda` | **0.1994** | **3** | 9 | 49 | 62 | **12** | 9 | 15 | 9 |
| **`tier_cal_p59v2`** Cond-B LAO `enveda` | **0.2544** | **11** | 10 | 47 | 55 | **12** | 9 | 15 | 9 |
| **`shift_p59v2_fb_w13c1`** Cond-B LAO `comb185` | **0.1923** | **3** | 9 | 50 | 71 | **15** | 10 | 18 | 9 |
| **`tier_cal_p59v2`** Cond-B LAO `comb185` | **0.2421** | **11** | 10 | 48 | 64 | **15** | 10 | 18 | 9 |

On `enveda_0_4` `twins`, both `0.492` profiles achieve `MRR@25 = 0.9342` (`place_1 = 153`, `wrong_library_promotion = 2`, `places_2_to_3 = 5`, `places_4_to_25 = 4`, `in_shortlist_not_in_25 = 2`, `wrong_formula = 2`). On `timsbench` `noref`, both achieve `0.9118` (`place_1 = 14`, `places_2_to_3 = 2`, `wrong_library_promotion = 1`). Note: M2 Condition-B reports `#59v2` isolated-fallback (`fb_lt2`) Stage-1 disjoint hits (`80` Enveda mols -> `1` hit, `7` TIMS Bench mols -> `0` hits) separately without GPU Stage-2 re-ranking of `#59v2`/`#22`.

---

## 3. `M10` — `#78` Kill-Test Count on `boardsim_ac` `Class 2B` (`m10_killtest_78_class2b.json`) — **`T13` Gate: GO**

Running all 6 Reach generators (`vnp1`, `vnp2`, `regio_swap`, `glyco_recomb`, `mmp_edit`, `#59v2`) with known-key filtering disabled (and an explicit `cand_key != seed_key` self-seed guard on `mmp_edit_seed`, matching `regio_swap` and `glyco_core`) across all `1,701` `boardsim_ac` `Class 2B` molecules:

- **Overall (`1,701` Class 2B molecules)**: `633 (37.21%)` sit below Place 3 (`432` in `K=100` shortlist, `201` cut before shortlist). **`187 / 1,701 (10.99%)`** of all Class 2B molecules (`29.54%` of below-Place-3 molecules) are generated with known-key filtering off — **well above the `5.0%` `T13` gate -> GO**.
- **Shortlist vs Pre-Shortlist**: `186 / 187` hits are already in the `K=100` shortlist (`1 / 187` cut before shortlist), meaning `#78` acts as a specialist reranking/promotion signal for shortlisted Class 2B answers buried by the PubChem-only prior rather than a pre-shortlist rescue.
- **Breakdown by Generator Source (`1,701` Class 2B molecules)**:
  - `vnp1`: `97` (`5.70%`)
  - `mmp_edit_any`: `95` (`5.58%`) — `mmp_edit_parent`: `72` (`4.23%`), `mmp_edit_seed`: `40` (`2.35%`)
  - `regio_swap`: `71` (`4.17%`)
  - `#59v2`: `57` (`3.35%`) (`+15` disjoint hits over the 5 live generators: `172 -> 187`)
  - `glyco_recomb_any`: `23` (`1.35%`) — `core`: `17` (`1.00%`), `parent`: `12` (`0.71%`)
  - `vnp2`: `20` (`1.18%`)
- **Breakdown by `timstof_np_expanded` Stratum**:
  - `enveda_0_4` (`n=168`): `57` below Place 3 -> **`48 (28.57%` of all Class 2B, `84.21%` of below-Place-3)**
  - `timsbench` (`n=17`): `8` below Place 3 -> **`6 (35.29%` / `75.00%`)**
  - `gnps_timstof_coconut` (`n=753`): `241` below Place 3 -> **`92 (12.22%` / `38.17%`)**
  - `gnps_timstof_np_analog` (`n=763`): `327` below Place 3 -> **`41 (5.37%` / `12.54%`)**

---

## Reproducibility

```bash
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w14_t03_diag_funnel_m1_m2_m10/m1_bucket1_parent_proximity.py
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w14_t03_diag_funnel_m1_m2_m10/m1_bucket2_parent_retrieval.py
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w14_t03_diag_funnel_m1_m2_m10/m1_bucket3_smirks_oracle.py
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w14_t03_diag_funnel_m1_m2_m10/m1_bucket4_survival_curve.py
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w14_t03_diag_funnel_m1_m2_m10/m2_local_loss.py
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w14_t03_diag_funnel_m1_m2_m10/m10_killtest_78_class2b.py
```
