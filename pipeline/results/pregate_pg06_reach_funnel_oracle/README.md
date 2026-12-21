# PG-06 (`exp-pg06-reach-v4-funnel-oracle`): 4-Stage Condition-B Waterfall Post-Mortem & 2-Hop SMIRKS Oracle

- **Branch:** `exp-pg06-reach-v4-funnel-oracle`
- **Compute:** `0.0 CU` (100% local CPU under `nice -n 10`, `OMP_NUM_THREADS=1`), **`0` CASMI files read**, **`0` self-`IK14` leaks**
- **Verdict:** **`INFRA`** (Diagnostic Pre-Gate for Track 2 `colab_batch_score.py`, `MS-BART`, and `390 min` Kaggle funnel)
- **Artifacts:** [`roi_report.json`](roi_report.json) | [`summary.json`](summary.json) | [`bucket1_parent_proximity.json`](bucket1_parent_proximity.json) | [`bucket2_parent_retrieval_rank.json`](bucket2_parent_retrieval_rank.json) | [`bucket3_smirks_oracle.json`](bucket3_smirks_oracle.json) | [`bucket4_survival_curve.json`](bucket4_survival_curve.json)

---

## Executive Diagnosis

The bottleneck on unseen natural products is **NOT** missing scaffolds (`90.9%` of missed `enveda_0_4` targets already have a close parent in our `513k` COCONUT + ref pool, median Tanimoto `0.8367`), **NOT** missing 2-hop / expanded SMIRKS (`+0/33` Enveda oracle lift over 1-hop `CURATED_REACTIONS`), and **NOT** Stage-1 `k=20` truncation (`+0.0000` Enveda / `+0.0003` `np_0_4` `Net@25%` from `k=20 -> 100`).

Instead, Condition-B Top-1 and `Net@25%` are lost at **two concrete points**:
1. **Conservative Tier-1 Promotion (`0 CU`, `0 min` Kaggle):** `LocalIsomerSpecialist` already ranks the true Condition-B answer **#1 inside the generated pool on `117/135` (`86.67%`) Enveda** (`12/13 = 92.31%` TIMS Bench, `521/679 = 76.73%` `np_0_4`), yet `shipped_reach_v4` (`tier1_prob=0.96, margin=2.5`) promotes only **`3/135` (`2.2%`)** to Rank 1. Lowering Tier-1/2/3 to `tier1_p80_m15` (`0.80 / 1.5 / 0.75 / 0.65`) lifts `enveda_0_4` `Net@25%` by **`+0.0086`** (`0.0482 -> 0.0568`, Top-1 `3 -> 10`) and `np_0_4` by **`+0.0046`** (`0.0338 -> 0.0384`, Top-1 `11 -> 35`) with **`H_top1 = 0.0000` exact** across all `3,358` `dev_0_4` molecules and `timsbench +0.0000`.
2. **Parent Retrieval on Existing 1-Hop COCONUT Parents:** `22/33` (`66.7%`) missed Enveda NPs (`235/350 = 67.1%` `np_0_4`) are ALREADY reachable in **1 hop of current `CURATED_REACTIONS`** from their top-5 structural parents (`74.9%` of `np_0_4` top-1 parents sit in the `839k` simulated COCONUT store), but `#59` misses most of them because `43.3%` (`13/30`) of Enveda close misses fall outside 1-step `UNIQUE_DELTAS` on their top-1 parent and `GLACIER v2` `modcos` hovers right at the `0.60` cutoff (`median = 0.5948` Enveda, `0.4771` `np_0_4`).

---

## Prioritized ROI Table (Gate Output for Coordinator)

| Rank | Intervention | Train CU | Kaggle ΔTime | Expected Cond-B Top-1 Gain (`Enveda` / `np_0_4`) | Expected `Net@25%` Gain (`Enveda` / `np_0_4`) | `H_top1` (`dev_0_4`) | Recommendation |
|---:|---|---:|---:|---|---|---:|---|
| **1** | **Calibrated Tier-1/2/3 Promotion (`tier1_p80_m15`)** | **`0 CU`** | **`+0 min`** | **`+7` (`3->10`) / `+24` (`11->35`)** | **`+0.0086` / `+0.0046`** | **`0.0000`** | **DO FIRST** (nested OOF + locked CASMI check) |
| **2** | **Fix `#59` 1-Hop COCONUT Parent Retrieval** (neural/FLARE parent rerank + lower `mc` floor) | `0–2 CU` | `+3–8 min` | `+0–2` / `+3–8` (`22` Ev / `235` NP 1-hop oracle pool) | `+0.0025–0.0050` / `+0.0020–0.0045` | `0.0000` | **DO SECOND** (8× lower branching than 2-hop) |
| **3** | **(iv) Full GPU `MS-BART`** (de-novo scaffold-orphan tail) | `15–35 CU` | `+15–40 min` | `+0–1` / `+2–6` (`11/168` Ev / `115/1029` NP residual ceiling) | `+0.0010–0.0025` / `+0.0010–0.0030` | `0.0000` | **DEFER** behind #1 & #2; gate on `W13-B` + `PG-03` |
| **4** | **(ii) 2-Hop / Expanded Biosynthetic SMIRKS** + `colab_batch_score.py` | `2–5 CU` | `+15–35 min` | **`+0`** / `+0–2` (`+0/33` Ev, `+28/350` NP at `7.5–9.9×` branching) | **`+0.0000`** / `+0.0005–0.0010` | `0.0000` | **DO NOT SHIP** blind 2-hop (`7.5–9.9×` branching blowup) |
| **5** | **(iii) Index CC0 `67M` NP-Like Structures** (zero-prior fallback) | `0 CU` | `+20–60 min` | `+0–1` / `+1–3` (only `3/33` Ev / `44/350` NP orphans) | `+0.0002–0.0010` / `+0.0005–0.0015` | `0.0000` | **DO NOT BUILD** (high dilution, tiny orphan tail) |
| **6** | **(i) Widen Stage-1 `k=20 -> 80`** on Kaggle (`live` + `#59`) | `0 CU` | `+25–45 min` | **`+0`** / **`+0`** (`live` `k=20->100`: `+0` Ev; `p59` `k=20->60`: `+1` Ev / `+4` NP) | **`+0.0000`** / **`+0.0003`** | `0.0000` | **DO NOT WIDEN `live`** (optionally `#59` `k=20->40` only) |

---

## 4-Bucket Detailed Measurements (`dev04` Folds 0–4, `0` CASMI Reads)

### Bucket 1 — Parent-Pool Proximity (`513,366` Unique COCONUT + Ref Parents, Strict Self-`IK14` Exclusion)

| Slice | `N` | `close_parent_exists` (`T>=0.60, |ΔMW|<=180`) | `true_scaffold_orphan` | Median Top-1 `Tanimoto` | Top-1 from COCONUT `#59` | Top-1 in 1-Step `UNIQUE_DELTAS` | Any Top-5 in 1-Step `UNIQUE_DELTAS` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `enveda_0_4_live_B_miss` | 33 | **30 (90.9%)** | **3 (9.1%)** | **0.8367** | 19 (57.6%) | 19 (57.6%) | 28 (84.8%) |
| `timsbench_live_B_miss` | 4 | 3 (75.0%) | 1 (25.0%) | 0.8244 | 4 (100.0%) | 3 (75.0%) | 4 (100.0%) |
| `public_np_live_B_miss` | 313 | 273 (87.2%) | 40 (12.8%) | 0.8085 | 239 (76.4%) | 192 (61.3%) | 277 (88.5%) |
| **`np_0_4_live_B_miss`** | **350** | **306 (87.4%)** | **44 (12.6%)** | **0.8099** | **262 (74.9%)** | **214 (61.1%)** | **309 (88.3%)** |
| `gnps_0_4_live_B_miss` | 1,539 | 1,160 (75.4%) | 379 (24.6%) | 0.7564 | 384 (25.0%) | 453 (29.4%) | 790 (51.3%) |
| `dev_0_4_live_B_miss` | 1,889 | 1,466 (77.6%) | 423 (22.4%) | 0.7671 | 646 (34.2%) | 667 (35.3%) | 1,099 (58.2%) |

### Bucket 2 — Parent Retrieval Rank (`modcos + neutral-loss shift` on `close_parent_exists` Misses)

| Slice (`close_parent_exists` misses) | `N` | Mode | `top-25` | `26–100` | `101–500` | `>500` | `unreached_by_1step_delta` | `no_visible_spec` | Median Direct `modcos` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `enveda_0_4` | 30 | Actual 1-step | 8 | 5 | 2 | 1 | **13 (43.3%)** | 1 | `0.5948` |
| `enveda_0_4` | 30 | Virtual (if ΔF added) | **19 (63.3%)** | **6 (20.0%)** | 2 | 2 | — | 1 | `0.5948` |
| `np_0_4` | 306 | Actual 1-step | 86 | 29 | 32 | 28 | **128 (41.8%)** | 3 | `0.4771` |
| `np_0_4` | 306 | Virtual (if ΔF added) | **171 (55.9%)** | **41 (13.4%)** | 46 | 45 | — | 3 | `0.4771` |

### Bucket 3 — Transform Grammar & 2-Hop Biosynthetic SMIRKS Oracle (Top-5 Structural Parents, Strict Self-`IK14` Exclusion)

| Slice | Regime | Exact `IK14` Hits | Recall | Mean Cands / Target | P90 Cands / Target | Branching vs 1-Hop |
|---|---|---:|---:|---:|---:|---:|
| `enveda_0_4_misses` (`N=33`) | `curated_1hop` (65 rxns) | **22 / 33** | **66.7%** | 7.8 | 20.2 | 1.0× |
| `enveda_0_4_misses` (`N=33`) | `curated_2hop` | 22 / 33 | 66.7% (`+0`) | 50.7 | 130.8 | **6.5×** |
| `enveda_0_4_misses` (`N=33`) | `expanded_1hop` (+27 rxns) | 22 / 33 | 66.7% (`+0`) | 8.1 | 20.4 | 1.0× |
| `enveda_0_4_misses` (`N=33`) | `expanded_2hop` | 22 / 33 | 66.7% (`+0`) | 58.4 | 153.0 | **7.5×** |
| `np_0_4_misses` (`N=350`) | `curated_1hop` (65 rxns) | **235 / 350** | **67.1%** | 8.3 | 20.1 | 1.0× |
| `np_0_4_misses` (`N=350`) | `curated_2hop` | 257 / 350 | 73.4% (`+22`) | 73.4 | 197.1 | **8.8×** |
| `np_0_4_misses` (`N=350`) | `expanded_1hop` (+27 rxns) | 236 / 350 | 67.4% (`+1`) | 8.7 | 21.0 | 1.0× |
| `np_0_4_misses` (`N=350`) | `expanded_2hop` | 263 / 350 | 75.1% (`+28`) | 82.4 | 221.3 | **9.9×** |

### Bucket 4 — Stage-1 Shortlist Width `k`, Specialist Rank, & Promotion Survival Curve

- **Stage-1 `k` truncation (`live` pool, `REACH_V4_POLICY`):**
  - `enveda_0_4`: `k=10` `Net@25%=0.0430` (`s1=107, hit25=100, top1=3`) -> `k=20` **`0.0482`** (`s1=130, hit25=118, top1=3`) -> `k=40/60/100` **`0.0482`** (`s1=135, hit25=118, top1=3`; **`+0.0000`** beyond `k=20`).
  - `np_0_4`: `k=10` `0.0299` -> `k=20` **`0.0335`** (`s1=651, hit25=538`) -> `k=40/60/100` **`0.0338`** (`s1=679, hit25=547`; **`+0.0003`** beyond `k=20`).
  - `#59` isolated fallback (`!promoted & n_live < 2`, `mc >= 0.60`, `N=502` `np_0_4` mols): `k=20` `32` hits (`3,805` cands) -> `k=40` `35` hits (`5,278`) -> `k=60` `36` hits (`5,651`) -> `k=100` `36` hits (`+0` beyond `k=60`).
- **Stage-2 `LocalIsomerSpecialist` within-pool rank & fate (`shipped_reach_v4`):**
  - `enveda_0_4` (`135` generated answers): Specialist Rank-1 = **`117/135` (`86.67%`)**, Top-5 = **`129/135` (`95.56%`)**; final fates: `admitted_rank1 = 3`, `admitted_rank2_3 = 45`, `admitted_rank4_25 = 70`, `dropped_below_prob = 12`, `blocked_by_promoted = 4`, `dropped_by_sp_margin = 1`.
  - `np_0_4` (`679` generated answers): Specialist Rank-1 = **`521/679` (`76.73%`)**, Top-5 = **`630/679` (`92.78%`)**; final fates: `admitted_rank1 = 11`, `admitted_rank2_3 = 162`, `admitted_rank4_25 = 374`, `dropped_below_prob = 87`, `blocked_by_promoted = 36`, `dropped_by_sp_margin = 9`.
- **Promotion threshold sweep (`0 CU`, `0` extra runtime):**
  - `shipped_reach_v4` (`tier1=0.96/2.5`): `enveda_0_4` `top1=3, G=0.1944, Net@25%=0.0482`; `np_0_4` `top1=11, G=0.1374, Net@25%=0.0338`; `H_top1=0.0000`.
  - `tier1_p90_m20` (`tier1=0.90/2.0, tier2=0.85`): `enveda_0_4` `top1=5, G=0.2033, Net@25%=0.0504 (+0.0022)`; `np_0_4` `top1=19, Net@25%=0.0352 (+0.0014)`; `H_top1=0.0000`.
  - **`tier1_p80_m15` (`tier1=0.80/1.5, tier2=0.75, tier3=0.65`)**: **`enveda_0_4` `top1=10, G=0.2289, Net@25%=0.0568 (+0.0086)`**; **`np_0_4` `top1=35, G=0.1563, Net@25%=0.0384 (+0.0046)`**; `timsbench +0.0000`; **`H_top1=0.0000` exact across all `3,358` `dev_0_4` molecules**.
  - `tier1_p70_m10` (`tier1=0.70/1.0`): `enveda_0_4` `top1=16, Net@25%=0.0641 (+0.0159)`, `np_0_4` `top1=56, Net@25%=0.0419 (+0.0081)`, but `H_top1` turns non-zero (`0.0010` on `np_0_4`, `0.0012` on `dev_0_4`).
