# Track O6: Zero-Training Diverse Sampling of Big 1D v3 `best_val_lift` (Step 42,000)

**Status:** **COMPLETE (`1.88 CU` actual spend on Colab `L4`, VM confirmed stopped; `1,104 / 1,175` non-sealed queries sampled & scored, `0` CASMI / `0` sealed clusters / `0` dead draws / `0` non-finite logps).**

## Executive Summary & Verdict
Running zero-retraining diverse exact-formula sampling (`N = 512, t = 1.0`, `shipped_top3` formulas) on the saved `Big 1D v3` `best_val_lift` checkpoint (step `42,000`, `+0.1719` nats validation spectrum lift) completed **`1,104` non-sealed queries** (`599/599` priority queries in both `t1.0` and `blind_t1.0` + `505` `rest_primary` queries in `t1.0`; `2,166,784` total draws) in `2,114.6 s` on a single Colab `L4` (`bfloat16`, peak `11.26 GB` VRAM) for **`1.88 CU`** (vs `8.0 CU` cap; balance `730.96 -> 729.08 CU`).

- **Strong genuine spectrum reliance (`t1.0` vs `blind_t1.0` on `n = 599` priority queries):**
  - `Hit@25`: **`15.86%` (`95/599`)** vs `4.17%` (`25/599`) -> **`+11.69 pp`** (95% cluster-bootstrap CI `[+8.97, +14.62] pp`).
  - `Hit@100`: **`18.20%` (`109/599`)** vs `4.67%` (`28/599`) -> **`+13.52 pp`** (`[+10.81, +16.50] pp`).
  - `Hit@all`: **`19.87%` (`119/599`)** vs `5.68%` (`34/599`) -> **`+14.19 pp`** (`[+11.46, +17.35] pp`).
- **Paired vs `best_val_ce__shipped_top3` (`n = 612` non-sealed overlap) — Complementary Union Gain (`KEEP` as ensemble/seed source, not a solo replacement):**
  - Solo `best_val_lift` (`42k`) is statistically tied with / slightly below `best_val_ce` (`54k`) (`Hit@all`: `19.77%` vs `20.10%`, diff `-0.33 pp` `[-2.16, +1.46]`; `Enveda`: `62.86%` vs `63.81%`, diff `-0.95 pp` `[-6.80, +4.76]`).
  - **Union recall (`best_val_lift U best_val_ce`)** gains **`+13` net-new exact structures** missed by `best_val_ce`:
    - **Overall (`n = 612`):** `Hit@all` `20.10%` (`123`) -> **`22.22%` (`136`, `+13` lift-only hits)**; `Hit@25` `16.83%` (`103`) -> **`18.14%` (`111`, `+8` lift-only)**.
    - **Enveda natural products (`n = 105`):** `Hit@all` `63.81%` (`67`) -> **`68.57%` (`72`, `+5` lift-only)**; `Hit@25` `59.05%` (`62`) -> **`62.86%` (`66`, `+4` lift-only)**.
    - **TIMS Bench plant standards (`n = 13`):** `Hit@all` `76.92%` (`10`) -> **`84.62%` (`11`, `+1` lift-only)**.
    - **`boardsim T < 0.60` (`n = 486`):** `Hit@all` `9.26%` (`45`) -> **`10.70%` (`52`, `+7` lift-only)**; `Hit@25` `6.38%` (`31`) -> **`7.20%` (`35`, `+4` lift-only)**.
- **`W1-A` Class 3B cohort & remaining misses (`n = 1,104` scored):**
  - `W1-A` cohort (`n = 109` sampled): **`5 / 109` (`4.59%`)** exact hits.
  - **`W1-A v1` remaining misses (`n = 75` sampled): `2 / 75` (`2.67%`)** net-new exact hits.
- **Round-0 scaffold seed export (`build/w16_o6_big1d_lift/round0_seeds_big1d_lift.parquet`):**
  - Exported **`138,755` deduplicated valid exact-formula stereo-free seeds** across `1,104` queries (`125.68` seeds/query, `source = "seed:big1d_v3_lift"`, SHA-256 `4e8e0f58f6f31f48f68cc65e93e44531c96617833d85052aadb16b4d55c2dd0e`), rejecting `14` protected keys, `4,798` 4-way excluded keys, and `183` tautomer duplicates.

---

## 1. Standalone `best_val_lift` (`t1.0`, `N = 512`) Exact-Structure Recall (`lift_l4_scored.json`)
| Slice | `n` | Hit@1 | Hit@10 | Hit@25 | Hit@100 | **Hit@all (`hits / n`)** |
|---|---:|---:|---:|---:|---:|---:|
| **All sampled (non-sealed)** | 1,104 | 0.1042 | 0.1649 | 0.1857 | 0.2083 | **0.2310 (`255/1104`)** |
| **Enveda natural products** | 105 | 0.3905 | 0.5333 | 0.5524 | 0.6000 | **0.6286 (`66/105`)** |
| **TIMS Bench plant standards** | 13 | 0.4615 | 0.5385 | 0.6154 | 0.6923 | **0.7692 (`10/13`)** |
| **`boardsim T < 0.60`** | 486 | 0.0267 | 0.0473 | 0.0617 | 0.0782 | **0.0905 (`44/486`)** |
| **`W1-A` Class 3B cohort** | 109 | 0.0092 | 0.0183 | 0.0275 | 0.0367 | **0.0459 (`5/109`)** |
| **`W1-A v1` remaining misses** | 75 | 0.0000 | 0.0133 | 0.0133 | 0.0133 | **0.0267 (`2/75`)** |

## 2. Paired Comparison & Union Recall vs `best_val_ce__shipped_top3` (`n = 612` non-sealed overlap)
| Slice (`n`) | `ce` Hit@all | `lift` Hit@all | Paired Diff (`95% CI`) | **Lift-Only Hits** | **Union (`lift U ce`) Hit@all** |
|---|---:|---:|---:|---:|---:|
| **All paired (`612`)** | 0.2010 (`123`) | 0.1977 (`121`) | `-0.0033` `[-0.0216, +0.0146]` | **`+13`** | **0.2222 (`136/612`)** |
| **Enveda (`105`)** | 0.6381 (`67`) | 0.6286 (`66`) | `-0.0095` `[-0.0680, +0.0476]` | **`+5`** | **0.6857 (`72/105`)** |
| **TIMS Bench (`13`)** | 0.7692 (`10`) | 0.7692 (`10`) | `+0.0000` `[-0.2308, +0.2308]` | **`+1`** | **0.8462 (`11/13`)** |
| **`boardsim T < 0.60` (`486`)** | 0.0926 (`45`) | 0.0905 (`44`) | `-0.0021` `[-0.0195, +0.0153]` | **`+7`** | **0.1070 (`52/486`)** |

## 3. Compute, Integrity & Audit Trail
- **Pre-GPU audit:** `astra xhigh` Round 6 `VERDICT: PASS` (`0/0/0/0` findings, `384/384` lifecycle checks) at commit `b973842b` (`build/w16_o6_big1d_lift/rev_pregpu_astra_r6.txt`).
- **Colab `L4` run (`colab_run_lift.json`):** `elapsed_s = 2,511.16 s` (sampling `2,114.58 s`, `bfloat16`, peak `11.26 GB` VRAM), **`spent_cu = 1.88 CU`** (`730.96 -> 729.08 CU`), VM confirmed stopped, `out.tar` (`64.4 MB`, SHA-256 `aa9adb861271...`).
- **Strict exclusions & leakage:** `579` protected keys (`identity.load_protected()`) + `3,818,305` full-`index.arrow` 4-way excluded pairs (`1,175/1,175` queries covered, SHA-256 + per-query row counts verified); `0` CASMI reads, `0` sealed clusters, `0` `final_slice_t1.txt` overlap, `0` edits to protected repository files.
