# Wave 16 Wall #1 Track W1-A — `GLACIER v2`-Guided Multi-Round Exact-Formula Search (`w16-w1a-glacier-search`)

**Status:** **COMPLETE — BREAKTHROUGH (`KEEP`).** Full Colab `L4` GPU run finished 100% cleanly (`144/144` queries = `124` unsolved Class 3B misses + `20` spectrum-blind controls; `87,510` rows; `275,530` `GLACIER v2` sims; peak `3.73 GB` RSS; **`7.3232 CU`** actual spend; VM confirmed stopped; `0` integrity or leak violations across all `87,510` rows).

---

## Executive Summary & Breakthrough Result
Guiding a 2-to-3-round exact-formula evolutionary search (local moves + ring-topology moves + genetic BRICS crossover) with **Tier-1 (`union_75_25`: Top-75% `ens4` + Top-25% `W13-C1 h1_bce`) -> Tier-2 (`FP16 GLACIER v2 + W13-C1 h2`)** rescued **`39 / 124` (`31.5%`, 95% cluster-bootstrap CI `[24.1%, 39.7%]`)** of previously **UNSOLVED Class 3B misses**:
- **Search-created net-new rescues (Rounds 1–2 vs Round 0):** **`+23 / 124` (`+18.55%`, 95% CI `[+11.97%, +26.85%]`)**, lifting pool recall from `16/124` (`12.9%`) in Round 0 -> `34/124` (`27.4%`, `Hit@25 = 26/124 = 21.0%`) in Round 1 -> **`39/124` (`31.5%`)** in Round 2.
- **Hardest alien scaffolds (`boardsim T < 0.60`, `n = 50`):** Jumped from **`0 / 50` (`0.0%`)** in Round 0 -> `10 / 50` (`20.0%`) in Round 1 -> **`13 / 50` (`26.0%`, 95% CI `[14.0%, 38.0%]`)** in Round 2!
- **Enveda natural products (`n = 24`, highest board-forecast priority):** Climbed from `4 / 24` (`16.7%`) -> `5 / 24` (`20.8%`) -> **`6 / 24` (`25.0%`, 95% CI `[7.7%, 45.8%]`)**, including **Rank `#1`** (`q=112`, `relocate`, Round 2) and **Rank `#4`** (`q=149`, `crossover_exact_formula`, Round 1).
- **Formula-Wall `#4–#10` (`n = 23`):** Climbed from `4 / 23` (`17.4%`) -> `7 / 23` (`30.4%`) -> **`8 / 23` (`34.8%`, paired lift `+17.4%` `[+3.9%, +35.0%]`)**.
- **20-query spectrum-blind control (proves genuine spectral guidance):** **`0 / 20` (`0.0%`) search-created rescues** in Rounds 1–3 vs **`23 / 124` (`18.55%`)** with real spectra (paired on the exact same 20 queries: `4/20` real search rescues vs `0/20` blind search rescues; Fisher exact two-sided **`p = 0.0438`**). The only 2 blind hits were Round-0 `seed:z9_a1_brics` seeds buried at Ranks `#486` and `#550` (`glacier_v2 = 0.062` and `0.084`).
- **2-Round Sweet Spot & Full-Verifier Rerank Design Law:** `100%` of search rescues (`23/23`) occur in **Rounds 1–2** (`18` in R1 + `5` in R2; `0` in R3). Running Round 3 adds `0` rescues while causing single-verifier `GLACIER v2` over-optimization (`Hit@25` peaks at `26` in R1, `22` in R2, and drops to `18` in R3). **Stopping at Round 2** cuts search compute by `~25%` (`650 -> 500` rows/query) and **reranking the Round 0–2 pool with the full `0.494` verifier (`GLACIER v2 + FLARE v1/v2 + W13-C1 + F7-AnaCross`)** is the immediate next high-ROI step to convert `39/124` pool hits into Top-1 / Top-25 MRR!

---

## 1. Colab `L4` GPU Run: Round-by-Round Trajectories & Cluster-Bootstrap CIs (`w1a_l4_analysis.json`, `w1a_l4_forensics.json`)

### A. Overall Round-by-Round Progression (`all`, `n = 124`, `105` clusters)
| Round | Mean Cands | Hit@1 (`%`) | Hit@5 | Hit@25 (`95% CI`) | Hit@100 | **Hit@all (`95% CI`)** | Mean Max Tanimoto | Mean Best `GLACIER v2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Round 0 (Blind Seeds) | 157.1 | 4 (3.2%) | 9 | 12 (`9.7%` `[5.0%, 15.7%]`) | 16 | 16 (`12.9%` `[6.6%, 18.4%]`) | 0.6020 | 0.5268 |
| Round 1 (Search) | 306.8 | 6 (4.8%) | **14** | **26 (`21.0%` `[14.3%, 28.6%]`)** | 30 | 34 (`27.4%` `[20.6%, 34.6%]`) | 0.6599 | 0.5516 |
| **Round 2 (Sweet Spot)** | **456.8** | **6 (4.8%)** | 11 | 22 (`17.7%` `[11.3%, 25.7%]`) | **32** | **39 (`31.5%` `[24.1%, 39.7%]`)** | 0.6723 | 0.5676 |
| Round 3 (Over-opt) | 606.5 | 6 (4.8%) | 11 | 18 (`14.5%` `[8.0%, 22.7%]`) | 28 | 39 (`31.5%` `[24.1%, 39.7%]`) | 0.6739 | 0.5796 |

### B. Stratified Round 0 -> Round 2 Net-New Search Lift (`95%` Cluster-Bootstrap CI, `2,000` draws)
| Stratum | `n` (clusters) | Round 0 Hit@all | Round 1 Hit@all (Hit@25) | **Round 2 Hit@all (`95% CI`)** | **Paired R2 - R0 Lift (`95% CI`)** |
|---|---:|---:|---:|---:|---:|
| **All Unsolved Misses** | 124 (105) | 16 (12.9%) | 34 (26) | **39 (`31.5%` `[24.1%, 39.7%]`)** | **`+23` (`+18.6%` `[+12.0%, +26.9%]`)** |
| **Enveda Natural Products** | 24 (22) | 4 (16.7%) | 5 (4) | **6 (`25.0%` `[7.7%, 45.8%]`)** | **`+2` (`+8.3%` `[+0.0%, +20.0%]`)** |
| **`boardsim T < 0.60`** | 50 (50) | 0 (0.0%) | 10 (8) | **13 (`26.0%` `[14.0%, 38.0%]`)** | **`+13` (`+26.0%` `[+14.0%, +38.0%]`)** |
| **`boardsim 0.60 <= T < 0.72`** | 50 (34) | 12 (24.0%) | 19 (14) | **20 (`40.0%` `[28.0%, 61.8%]`)** | **`+8` (`+16.0%` `[+6.1%, +35.3%]`)** |
| **Formula-Wall `#4–#10`** | 23 (20) | 4 (17.4%) | 7 (4) | **8 (`34.8%` `[15.0%, 53.9%]`)** | **`+4` (`+17.4%` `[+3.9%, +35.0%]`)** |

### C. Operator Attribution Across All `39` Rescues (`16` Round-0 Seeds + `23` Search-Created)
| Operator | Origin | Rescues | Share of Search Rescues | Notable Examples |
|---|---|---:|---:|---|
| `relocate` | Search (R1–R2) | **11** | **47.8%** | Enveda `q=112` (Rank `#1`, R2); GNPS `q=257` & `q=354` & `q=825` (Rank `#1`) |
| `crossover_exact_formula` | Search (R1–R2) | **7** | **30.4%** | Enveda `q=149` (Rank `#4`, R1); Formula-Wall `q=951` (Rank `#2`, R1) & `q=1203` (Rank `#7`, R1) |
| `ring_hetero_swap` | Search (R1) | **3** | **13.0%** | GNPS `T < 0.60` `q=1064` (Rank `#1`, R1) |
| `ring_resize_56` | Search (R1) | **1** | **4.3%** | GNPS `q=744` (new ring-topology move!) |
| `alkene_shift` | Search (R1) | **1** | **4.3%** | GNPS `q=933` |
| `seed:z9_a1_brics` | Round-0 Seed | 15 | — | — |
| `seed:big1d_v3_divdec` | Round-0 Seed | 1 | — | — |

---

## 2. Strict Leak, Novelty & Spectrum-Blind Forensics (`w1a_l4_forensics.json`, `0.0 CU`)
- **All `87,510` rows audited (`all_checks_passed: true`):**
  - `excluded_key_violations`: **`0`** (against all `442,536` unmasked Class-3B `index.arrow` + `U_base` keys)
  - `protected_key_violations`: **`0`** (`identity.load_protected()` `final_slice_t1`)
  - `exact_formula_violations`: **`0`** (`100%` exact `CalcMolFormula` match)
  - `stereo_token_violations`: **`0`**, `multicomponent_violations`: **`0`**, `glacier_v2_nan_rows`: **`0`**, `tier2_score_nan_rows`: **`0`**
- **Novelty audit (`23 / 23` strictly novel, `0` violations):** All `23` search-created rescues (Rounds 1–2) are strictly absent from Round-0 seeds (both `key` and `smiles`), full `U_base`, unmasked `index.arrow`, and protected keys.
- **20-query spectrum-blind control:** `0 / 20` (`0.0%`) Round 1–3 search rescues vs `23 / 124` (`18.55%`) real search rescues (`p = 0.0438` Fisher exact; `4/20` vs `0/20` on the exact same 20 paired queries). The 2 blind hits (`q=295`, `q=610`) were both Round-0 `seed:z9_a1_brics` seeds ranked `#550` and `#486` (`glacier_v2 = 0.0835` and `0.0616`).

---

## 3. Tier-1 Fast Funnel (`0.0 CU` `haystack-recog` Benchmark) & Compute Accounting
- **Tier-1 Funnel (`tier1_funnel_benchmark.json`, `99,781` rows, `n = 99`):** `union_75_25` (Top-75% `ens4` + Top-25% `W13-C1 h1_bce`) achieved the highest end-to-end MRR into both `GLACIER v2` (`Top-200` survival `0.727`, Hit@25 `0.535`, MRR `0.3567`) and `0.494` `verifier` (`MRR 0.3836`), lifting `C_0.60_0.72` survival from `0.400 -> 0.667` (`+26.7 pp`). Standalone `FastW13H1Scorer` verified `max_abs_diff = 0.000e+00` vs `SubformulaRankerScorer` (`fp5286 = 0.0943 ms/cand`, `10k` matmul `6.71 ms`).
- **Colab `L4` Compute (`colab_run_w1a.json`):** Audited commit `6550eb8e` (`rev_pregpu_pass_r3.txt` `VERDICT: PASS`), `contains_answers: false`, remote wall time `5,689.8 s` (`39.51 s/query`, `65.0 ms/row` without `_fast_chem_native.so`), **actual spend `7.3232 CU`** (vs `16.5 CU` cap), peak RSS `3,729.6 MB`, VM confirmed stopped.
- **Kaggle `2× T4` runtime note:** With compiled `_fast_chem_native.so` on Kaggle (eliminating the `~18 s/query` pure-Python RDKit CPU bottleneck) and stopping at **Round 2** (`500` rows/query = `200,000` rows for `400` test molecules, FP16 `GLACIER v2`), projected Kaggle `2× T4` runtime is **`~30–40 min`** (comfortably inside the 9-hour Kaggle budget!).
- **Repo invariants:** `+0` lines in `pipeline/isomer_rank/stage.py`, `+0` lines in `pipeline/config.py`, `0` edits to existing files or protected `main` docs, `0` CASMI / `sealed_1_3` reads, `0` Kaggle uploads/submits.
