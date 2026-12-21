# Track O5: Adaptive Per-Query Kaggle Compute Routing (`w16-o5-adaptive-routing`)

**Status:** Complete (`INFRA`, `0.0 CU` CPU-only, `0` CASMI reads, **`0` `sealed_1_3` molecules**, `0` edits to protected files; `identity.load_protected()` is used solely to assert zero overlap with protected keys, never for truth evaluation or threshold tuning).

## Executive Summary
Kaggle enforces a hard **9-hour (`540 min`)** runtime ceiling on `2× T4` GPUs (`480 min` usable budget after a `60 min` safety margin). Running fixed-width `W1-A v2` Class 3 search uniformly on all `N_test = 2,000–4,000` hidden test queries wastes GPU time on confident Class 1 and Class 2A database hits.

We built a strictly causal, monotone 3-tier per-query router, a pre-batch cost allocator (`allocate_batch_budgets`), and a live elapsed-time **`WallClockDeadlineController`** in [`pipeline/glacier_search/adaptive_router.py`](../../glacier_search/adaptive_router.py):
- **Tier 0 (`SKIP`, `0` GPU s):** Promoted library hits and high-confidence known-DB hits (`0.0000` top-1 harm guaranteed by construction).
- **Tier 1 (`STANDARD`, `1×` width):** Moderately uncertain unpromoted queries.
- **Tier 2 (`DEEP`, `3×` width):** Empty-DB (`n_known == 0`) or low-confidence unpromoted queries where Class 3 probability is highest.

**Offline replay scope (exact provenance):**
- Cohort: strictly non-sealed **`boardsim_ac dev_2_3`** primary pool (`n = 1,175` molecules: `1,057` GNPS + `105` non-sealed Enveda + `13` non-sealed TIMS Bench = `5,875` episodes; **`0` `sealed_1_3` molecules**), plus the exact non-sealed `dev_2_3` intersection of the `W1-A` cohort (`113` queries, `36` `W1-A v1` rescues, `22` search-created rescues).
- Baseline shortlist: exact **`0.492` pre-AnaCross** known-DB shortlist (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`, `deep_reach=False`, `batch_delta_net=False`), because `BoardSimContext` / `dev04_cube` does not store precomputed `F7-AnaCross` potentials for all `dev_2_3` candidates. At live `0.494` inference time, `adaptive_router.py` accepts `top1_anacross` directly when present.
- Threshold calibration: strictly **nested 5-fold out-of-fold (`folds 0..4`)** unsupervised quantile calibration. The exported policy in [`routing_policy_v1.json`](routing_policy_v1.json) is the **coordinate-wise fold-median** of the 5 OOF fold policies (alongside all 5 per-fold policies and stability bounds) — **zero thresholds are fitted on the full evaluation cohort**.

Key nested-OOF results:
- **Recommended `50%` policy (`o5_routing_policy_v1_r50_oof_median`):** Captures **`68.5%`** of `boardsim Cond B` Class 3 queries, **`73.5%`** (`83/113`) of the non-sealed `W1-A` cohort, and **`61.1%`** (`22/36`) of `W1-A v1` rescues (`63.6%` = `14/22` of search-created rescues), while cleanly bypassing **`77.0%`** of already-correct Rank-1 DB hits (`89.6%` `A_twins`, `78.7%` `A_noref`, `75.3%` non-sealed Enveda DB hits) at **`0.0000` Tier-0 harm** and projecting **`3.34×`–`3.88×` wider `DEEP` search** across `N_test = 2,000–4,000`.
- **High-recall `65%` operating point:** Captures **`83.6%`** of `boardsim Cond B`, **`87.6%`** (`99/113`) of the non-sealed `W1-A` cohort, **`83.3%`** (`30/36`) of `W1-A v1` rescues, and **`90.9%`** (`20/22`) of search-created rescues, while bypassing **`58.1%`** of Rank-1 DB hits and projecting **`2.50×`–`2.79×` wider `DEEP` search**.

---

## 1. Audit of `0.492` Pre-AnaCross Known-DB Signals (`dev_2_3`, `n = 1,175`)

| Condition | `n` | Promoted | Top-1 Hit | MRR@25 | Median `top1_score` | Median `margin_12` | Median `top1_glacier_v2` | Median `top1_flare_v2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_twins` (Class 1) | 1,175 | 53.6% | 71.4% | 0.755 | 22.96 | 2.58 | 0.568 | 0.885 |
| `A_noref` (Class 2A) | 1,175 | 6.7% | 64.6% | 0.713 | 22.98 | 2.55 | 0.570 | 0.884 |
| `A_unannot` (Class 2B) | 1,175 | 6.7% | 36.2% | 0.506 | 20.03 | 0.87 | 0.566 | 0.884 |
| `B_tier3a` (Class 3A) | 1,175 | 6.7% | 0.0% | 0.000 | 18.74 | 0.81 | 0.513 | 0.880 |
| `B_tier3b` (Class 3B) | 1,175 | 5.3% | 0.0% | 0.000 | 18.44 | 0.84 | 0.499 | 0.878 |

The monotone confidence score uses non-negative weights (`w_score=0.25`, `w_margin=0.40`, `w_glacier=0.30`, `w_flare=0.05`) on robust median/IQR-standardized causal features, with hard rules `n_known == 0 -> DEEP` and `is_promoted -> SKIP`.

---

## 2. Kaggle `2× T4` Runtime Envelope (Measured Provenance vs Planning Projections)

**Measured repo records (`pipeline/deploy/SUBMISSIONS.md` and `pipeline/results/w16_w1a_glacier_search/w1a_l4_analysis.json`):**
- Kaggle hard limit: `540 min` (`9 h`); usable budget with `60 min` safety margin: **`480 min`**.
- Measured hidden-test runs on Kaggle `2× T4`:
  - `59382872` (`0.492` `w13c1-p59v2`): **`<= 103 min`** (`59413117`: `<= 100 min`; `59421778`: `<= 115 min`).
  - `59542674` (`0.494` + live 2-hop + `C3Placer`): **`~155 min`**.
  - `59504538` (`0.494` `w15_0492_anacross`): 10-query commit smoke measured `546 s` total / `350.7 s` pipeline (full hidden-test runtime not separately logged).
- Observed unaccelerated `W1-A` latency (`w1a_l4_analysis.json`, Colab L4 without `_fast_chem_native.so`): **`65.019 ms/cand`**.

**Planning projections & live deadline enforcement:**
- Projected `0.494` baseline runtime: **`120 min`** (interpolated between measured `59421778 <= 115 min` and `59542674 ~155 min`), leaving a projected **`360 min`** budget (`325 min` if `C3Placer + 2-hop` is also enabled).
- Assumed accelerated FP16 `2× T4` `W1-A v2` latency (`w1a_l4_analysis.json` `assumed_t4_s_per_row_fp16`): **`18.0 ms/cand`**, plus planning allowances of `2.0 s/routed query` and `60.0 s` batch setup.
- **Pre-batch cost projection vs live clock-checked cutoff:** `allocate_batch_budgets` computes a pre-batch candidate-width plan against assumed latency (`18.0 ms/cand` default). For actual live Kaggle execution, `run_budgeted_search` pairs that plan with **`WallClockDeadlineController`**, which reads `time.monotonic()` against `start_monotonic_s` before every query and before every candidate chunk (`chunk_size = 32` candidates, `~2.1 s` even at `65.019 ms/cand`), updates its conservative `effective_ms_per_cand` online from measured chunk durations, and immediately shrinks or halts remaining chunks/queries once elapsed wall-clock time reaches `effective_deadline_s = target_seconds - hard_stop_margin_s`. Because interruption granularity is bounded by at most one chunk inside `hard_stop_margin_s`, even a sudden `3.6×` slowdown (`18 -> 65.019 ms/cand`) stops cleanly at the cutoff without exceeding `target_minutes`.

---

## 3. Nested 5-Fold OOF Pareto Curve (`pareto_curve.json`, Non-Sealed `dev_2_3` Only)

Thresholds `(tau_skip, tau_deep)` are calibrated strictly on the 4 training folds (`fold != f`) weighted by `m7_probes` (`12.2%` C1, `43.7%` C2A, `14.6%` C2B, `29.5%` C3) with zero truth labels. Per-fold stability at `50%` routed: `tau_skip in [0.23177, 0.25257]` (median `0.24949`, std `0.00788`), `tau_deep in [-0.35537, -0.34718]` (median `-0.34988`, std `0.00269`).

| Target Routed | Realized (`m7`) | `Cond B` T1+2 (T2) | `W1-A C113` T1+2 (T2) | `W1-A R36` T1+2 | `Search 22` T1+2 | `EnvMiss1` (`n=24`) | `DB1 Bypass` (`m7`) | `T2 Mult` (`N=2k`, proj) | `T2 Mult` (`N=4k`, proj) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 15% | 15.1% | 18.4% (8.8%) | 23.0% (11.5%) | 5.6% (2/36) | 4.5% (1/22) | 8.3% (2/24) | 98.7% | 4.11× | 10.64× |
| 25% | 25.1% | 32.9% (14.8%) | 43.4% (18.6%) | 22.2% (8/36) | 22.7% (5/22) | 16.7% (4/24) | 94.9% | 4.11× | 8.66× |
| 35% | 35.0% | 48.6% (22.0%) | 57.5% (28.3%) | 38.9% (14/36) | 40.9% (9/22) | 20.8% (5/24) | 89.4% | 4.11× | 5.96× |
| **50% (v1)** | **50.0%** | **68.5% (32.9%)** | **73.5% (43.4%)** | **61.1% (22/36)** | **63.6% (14/22)** | **25.0% (6/24)** | **77.0%** | **3.34×** | **3.88×** |
| **65%** | **65.0%** | **83.6% (44.5%)** | **87.6% (54.9%)** | **83.3% (30/36)** | **90.9% (20/22)** | **25.0% (6/24)** | **58.1%** | **2.50×** | **2.79×** |
| 100% (Unif) | 100.0% | 100.0% (0.0%) | 100.0% (0.0%) | 100.0% (36/36) | 100.0% (22/22) | 100.0% (24/24) | 0.0% | 1.00× | 1.00× |

### Class 1 / Class 2A Zero-Harm Proof
- Every query routed to **Tier 0 (`SKIP`)** receives `0` generated candidates and `0.0 s` search compute, guaranteeing **`H_top1 = 0.0000`** on all skipped molecules (`77.0%` of all in-DB Rank-1 hits at `50%` routed: `89.6%` `A_twins`, `78.7%` `A_noref`, `75.3%` non-sealed Enveda Rank-1 hits).
- Under an adversarial upper bound where every routed correct Rank-1 DB hit were overwritten, worst-case in-DB exposure drops from `59.9%` (uniform) to **`13.8%`** at `50%` routed (and **`0.0000` exact** with a `min_place >= 2` / Rank-1-protected placer).

---

## 4. Projected Budget Sensitivity (`360 min` Projected Budget, `50%` Policy)

| Latency Regime | `N_test = 2,000` (Unif -> T1 / T2) | `DEEP` Mult (`N=2k`) | `N_test = 4,000` (Unif -> T1 / T2) | `DEEP` Mult (`N=4k`) | Projected `<= 360 m` |
|---|---|---:|---|---:|---|
| Assumed FP16 `2× T4` (`18.0 ms/cand`) | `487` -> `542` / `1,626` | **3.34×** | `188` -> `243` / `729` | **3.88×** | PASS (`<= 359.99 m`) |
| Conservative `2×` margin (`36.0 ms/cand`) | `243` -> `271` / `813` | **3.35×** | `94` -> `121` / `364` | **3.87×** | PASS (`<= 359.99 m`) |
| **Observed unaccelerated L4 (`65.019 ms/cand`)** | `134` -> `150` / `450` | **3.36×** | `52` -> `67` / `202` | **3.88×** | PASS (`<= 359.88 m`) |

---

## 5. Verification & Artifacts
- Code: [`pipeline/glacier_search/adaptive_router.py`](../../glacier_search/adaptive_router.py)
- Evaluation script: [`eval_adaptive_routing.py`](eval_adaptive_routing.py)
- Artifacts: [`pareto_curve.json`](pareto_curve.json), [`routing_policy_v1.json`](routing_policy_v1.json), [`summary.json`](summary.json)
- Tests: [`pipeline/tests/test_w16_o5_adaptive_routing.py`](../../tests/test_w16_o5_adaptive_routing.py)
