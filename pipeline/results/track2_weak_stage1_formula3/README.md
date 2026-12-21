# Wave 6 W6-C: Confidence-Gated Weak-Query Stage-1 Routing (Idea #30) & Pure-`formula_llr` Top-3 Formula Pass (`track2_weak_stage1_formula3`)

**Verdict: `DROP` (both Part C1 and Part C2).** `0` compute units spent, `0` GPU sessions allocated, `0` CASMI files read. `pipeline/isomer_rank/deep_reach_stage.py` is left untouched (100% bit-exact with `main`).

---

## Part C1 — Stripped Idea #30: Confidence-Gated Weak-Query Stage-1 Pool Routing

### Hypothesis & Setup
In Reach v3 (`track2_reach_v3_placement`, merged at `0ab94ddd`), replacing the per-source `live` Stage-1 pool (`wide` 10/6/10 + `glyco_live` + `mmp_live`) unconditionally with the wider unified `v3` pool raised Condition-B Stage-1 recall (`np_0_4`: `65.99% -> 67.74%`, `enveda_0_4`: `80.36% -> 83.93%`) but read `judge.py dirs` `DROP` (`-0.0006`) because extra decoys hit strong queries and dropped per-source diversity caps.

Part C1 tests routing a query to a wider Stage-1 pool **only when `!promoted` and `max_known_sp <= tau_weak`**, keeping `live` on strong/promoted queries. Using the read-only installed Reach v2/v3 score cache (`build/track2_reach_v2/score_cache/`), we test:
1. **`v3` pool** (`unified24` + `glyco_live` + `mmp_live`) on weak queries, reusing the `live` OOF specialist (`route_v3_live_spec`).
2. **`union` pool** (`live U v3`, preserving `live` rows first so per-source diversity is never lost) with the `live` OOF specialist (`route_union_live_spec`) and with a specialist refit on `union` (`route_union_refit_spec`).

Baseline is Reach v3 (`live_v1_nested_t3t2`, reproduced identically: `np_annotated Net@25% = +0.02891`, `enveda_0_4 = +0.04131`, `np_0_4 H = -0.00049`). For each held-out fold `f in 0..4`, `tau_weak` is chosen over 10 quantiles (`never, q10..q90, all_unpromoted`) strictly on the 4 other folds using 20 inner-OOF specialists that never saw fold `f` (`run_part_c1_routing.py`, [`part_c1_routing_report.json`](part_c1_routing_report.json)).

### Strict 5-Fold Nested OOF Results vs Reach v3 (`live_v1_nested_t3t2`)

| Variant | Per-fold `tau_weak` picks (`0..4`) | `np_annotated` ΔNet@25% [95% CI] (`noref`) | `enveda_0_4` ΔNet@25% (`noref`) | `np_annotated` ΔNet@25% (`twins`) | `judge.py lao` (`noref`/`twins`) | `judge.py dirs` (Cond A) |
|---|---|---:|---:|---:|---|---|
| `route_v3_live_spec` | `never, never, q40, never, never` | `+0.00002 [0.0000, +0.0001]` (`+1/-0`) | `+0.00000` | `+0.00002 [0.0000, +0.0001]` | `KEEP` / `KEEP` | `INCONCLUSIVE` |
| `route_union_live_spec` | `never, never, q30, never, never` | `+0.00000 [0.0000, +0.0000]` (`+0/-0`) | `+0.00000` | `+0.00000 [0.0000, +0.0000]` | `KEEP` / `KEEP` | `INCONCLUSIVE` |
| `route_union_refit_spec` | `never, never, q30, never, never` | `+0.00027 [-0.0001, +0.0007]` (`+22/-13`) | `+0.00065` | `+0.00031 [-0.0001, +0.0007]` | `KEEP` / `KEEP` | **`DROP`** (`np_0_4 -0.0006`) |

### Why Part C1 Fails (Fixed-Quantile Sweep Diagnostic, `noref`)
Even in-sample across all 10 fixed quantiles (no nested selection), the peak gain is `4x–10x` below the `+0.0010` drop threshold:
- **`v3` (`live` specialist):** Stage-1 recall rises from `0.6605 -> 0.6770` (`np_0_4`) and `0.8036 -> 0.8393` (`enveda_0_4`), but `np_annotated ΔNet@25%` peaks at **`+0.00024 [0.0000, +0.0005]`** (`q40`, `enveda +0.00037`) and turns negative (`-0.00011`) at `all_unpromoted`.
- **`union` (`live U v3`, `live` specialist):** Stage-1 recall rises further to `0.6916` (`np_0_4`) and `0.8393` (`enveda_0_4`), yet `np_annotated ΔNet@25%` peaks at **`+0.00010 [0.0000, +0.0003]`** (`q30`/`q40`) and degrades to `-0.00040` at `all_unpromoted`.
- **Shipped Reach v3 policy (`0.16 / t3=0.70 / t2=0.90 m=1.5`) at `q50`:** `v3` reads `+0.00013 [-0.0002, +0.0005]` (`enveda +0.00037`); `union` reads `-0.00011 [-0.0004, +0.0001]` (`enveda +0.00000`).

**Root cause:** The extra Stage-1 tail candidates recalled by `v3` or `live U v3` on weak queries have weak Stage-2 neural/specialist support and fail to clear Reach v3's `0.16` specialist admission threshold. Refitting the specialist on the wider `union` pool slightly shifts calibration and triggers `judge.py dirs` **`DROP`** (`np_0_4` Condition A `-0.0006 [-0.0009, -0.0003]`).

---

## Part C2 — Hidden `2 -> 9` Condition B `wrong_formula` Audit (Pure-`formula_llr` Top-3 Pass)

### Root Cause of the `2 -> 9` Enveda `wrong_formula` Jump
In `records/a2_local_loss.json`, Enveda Condition B `wrong_formula` rises from `2` (Condition A, outside 10 ppm window) to `9` (`+7` molecules). Auditing `dev04_cube` (`run_part_c2_audit.py`, [`part_c2_formula3_audit.json`](part_c2_formula3_audit.json)) reveals two distinct effects:

1. **Stale legacy `formula_rank` in `dev04_cube` / `track2_reach_v2/score_cache/` (already fixed in live production):**
   - `evaluation_runs/*/formula_to_isomer/candidates.parquet` was built with `formula_llr_legacy` before `formula_llr_fix3` (`window5_prior_ppm`) shipped. `track2_reach_v2/score_cache/` passed Top-2 by that legacy `formula_rank`, yielding `155/166` Enveda and `721/828` Public NP formula recall.
   - Under pure **`formula_llr_fix3` Top-2** — which is **already active** in live production `wave_d_s4_t1a_v2_t1c_reach_v3` (`"formula_rank_mode": "window5_prior_ppm"`) — formula recall jumps to `162/166` (`+7`) on Enveda and `778/828` (`+57`) on Public NP, covering **4 of the 7** Enveda `wrong_formula` misses at Top-2 and **1** more at Rank 3.
   - Running all 4 live parent-grounded generators (`vnp1`, `vnp2`, `glyco`, `mmp`, Condition B `noref`, `hide_noref` + answer excluded as parent) on `fix3_top2 \ legacy_top2` yields `10` disjoint `np_0_4` Stage-1 hits (`1` Enveda `ev-063458a3cb126738`, `0` TIMS, `9` Public NP; `693` `np_0_4` / `2,475` `dev04` net-new pairs) — already present in live `window5_prior_ppm` runs.

2. **Genuinely adding Formula #3 (`fix3_top3 \ fix3_top2`) has near-zero Stage-1 ceiling:**

| Dataset (folds 0–4, Cond B `noref`) | Formula recall `leg@2` / `fix3@2` / `fix3@3` | `fix3_top2 \ leg_top2` disjoint hits (net-new pairs) | **`fix3_rank3 \ fix3_top2` disjoint hits (net-new pairs)** | `leg_rank3 \ leg_top2` disjoint hits (net-new pairs) |
|---|---:|---:|---:|---:|
| `enveda_natural_products` (168) | `155 / 162 / 164` | `1` (`95`) | **`1`** (`47`) | `1` (`85`) |
| `timsbench_plant_standards` (17) | `16 / 16 / 16` | `0` (`0`) | **`0`** (`0`) | `0` (`0`) |
| `public_natural_products` (844) | `721 / 778 / 792` | `9` (`598`) | **`2`** (`206`) | `4` (`385`) |
| **`np_0_4` total (1,029)** | `892 / 956 / 972` | **`10`** (`693`) | **`3`** (`253`) | **`5`** (`470`) |
| `gnps_timstof_stress` (2,341) | `1,659 / 1,929 / 2,010` | `31` (`1,782`) | `13` (`1,107`) | `21` (`1,750`) |
| **`dev_0_4` total (3,370)** | `2,551 / 2,885 / 2,982` | `41` (`2,475`) | `16` (`1,360`) | `26` (`2,220`) |

Adding Formula #3 on top of `formula_llr_fix3` Top-2 reaches only **3 disjoint `np_0_4` answers** (`1` Enveda `ev-4e20145f575d3a42`, `0` TIMS, `2` Public NP), an upper-bound Stage-1 ceiling of `+0.00018` (at Rank 4) to `+0.00036` (at Rank 2) on `np_annotated Net@25%` — less than a third of `track2_formula_rescue` (`#22`)'s `11` disjoint `np_0_4` rescues, which already judged `INCONCLUSIVE` at `+0.00031 [-0.00004, +0.00070]`. Even under legacy `formula_rank`, Formula #3 adds only `5` disjoint `np_0_4` answers. Per the stop rule, Part C2 stops cleanly at the 0-CU Stage-1 audit.

---

## Records & Artifacts

- [`run_part_c1_routing.py`](run_part_c1_routing.py) -> [`part_c1_routing_report.json`](part_c1_routing_report.json)
- Official `judge.py` JSON outputs: `judge_lao_{route_v3_live_spec,route_union_live_spec,route_union_refit_spec}_{noref,twins}_dev04.json`, `judge_dirs_{route_v3_live_spec,route_union_live_spec,route_union_refit_spec}_condA_dev04.json`
- [`run_part_c2_audit.py`](run_part_c2_audit.py) -> [`part_c2_formula3_audit.json`](part_c2_formula3_audit.json)
- [`summary.json`](summary.json)
- Unit tests: [`pipeline/tests/test_weak_stage1_formula3.py`](../../tests/test_weak_stage1_formula3.py)
