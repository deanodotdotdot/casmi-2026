# Stage A: Full `0.494` 4-Verifier Rerank of Saved `W1-A` Candidates (`w16-w1a-rerank`)

**Branch:** `w16-w1a-rerank` (branched from `main` `d0fadccb`, pre-GPU audit `VERDICT: PASS` at `0c3734dd`)
**GPU Run:** NVIDIA L4 (`-s w16-w1a-rerank`, `48.5 min` / `2,909.6s`, VM verified stopped cleanly, `0` NaNs across all `87,810` rows and `317,117` AnaCross jobs, `300/300` Enveda + GNPS parity rows passed with `glacier_v2` `r = 0.999933`, `median_abs = 0.000213`).

## Key Findings

1. **Full `0.494` 4-verifier (`full_0494_verifier`) leads R0–R2 `Hit@5` (`12`), `Hit@25` (`23`), and `Hit@100` (`33`), and leads R0–R3 `MRR` (`0.0743` vs `glacier_v2`'s `0.0571` and `w1a_tier2_score`'s `0.0681`).** At R0–R2, `glacier_v2` solo has slightly higher `MRR` (`0.0783` vs `full_0494_verifier`'s `0.0776`; `Hit@1`: `7` vs `6`), while `full_0494_verifier` beats `fast_search_3verif` significantly on both `MRR` (`+0.0111`, 95% CI `[+0.0026, +0.0233]`) and `AUROC` (`+0.0130`, 95% CI `[+0.0028, +0.0221]`).
2. **`F7-AnaCross` (`anacross_2seed` solo) is the standout discovery:** it achieves the **highest AUROC on rescued queries at R0–R2 (`0.8872`) and R0–R3 (`0.8993`)** and exhibits **ZERO Round-3 drift** — improving from R0–R2 (`Hit@1=3, Hit@25=21, MRR=0.0561`) to R0–R3 (`Hit@1=6, Hit@25=23, MRR=0.0718`). In `full_0494_verifier`, `F7-AnaCross` cuts Round 2 -> Round 3 MRR drift by **6.4×** vs `glacier_v2` (`-0.0033` vs `-0.0212`) while preserving `Hit@1 = 6`.
3. **Critical guidance for Stage B (`fast_search_3verif`):** `FLARE v1/v2` solo collapsed on W1-A's tight evolutionary isomers (`Hit@1=0, Hit@5=0, Hit@25=5, AUROC=0.6642`), dragging `fast_search_3verif` (`Hit@1=5, Hit@25=21, MRR=0.0666`) **below** `w1a_tier2_score` (`Hit@1=6, Hit@25=22, MRR=0.0759`). Stage B should **NOT** put `FLARE` in the search loop — keep `GLACIER v2 + W13-C1` (stopping at R0–R2) for fast search, and apply `F7-AnaCross` (`full_0494_verifier`) for final reranking.
4. **Policy-Matched (`merge204060`) Downstream Class 3B Head-to-Head vs Real `0.494` Known-DB Shortlist (`T < 0.72` 4-way, `9,884` GNPS known-DB rows recomputed at `merge204060`):**
   - `all_124` (`39/124` rescued): **`6` beat known-DB Rank #1** (`4.84%`), **`11` enter Top-3**, **`22` enter Top-25** (median rank `15.0` overall).
   - `enveda_24` (known-CE, `6/24` rescued): **`1` beats Rank #1**, **`2` enter Top-3**, **`5` enter Top-25** (median rank `16.0`).
   - `gnps_null_ce_100` (null-CE, `33/100` rescued): **`5` beat Rank #1**, **`9` enter Top-3**, **`17` enter Top-25** (median rank `15.0`).
   - `dev_2_3` (`36/113` rescued): **`5` beat Rank #1**, **`10` enter Top-3**, **`20` enter Top-25** (median rank `18.5`).
   - `blind_20` spectrum-blind control (donor-matched on same donor spectrum, policy-matched `merge204060`): Top-1 false-positive rate is **`0/20 = 0.0%`** (95% CI `[0.0%, 0.0%]`), Top-3 is **`1/20 = 5.0%`** (95% CI `[0.0%, 16.7%]`), and `real - blind` Top-1 novelty rate delta is **`+94.35%`** (joint-cluster 95% CI `[+90.40%, +99.05%]`).
5. **Accelerated GPU Wall-Time & `2× T4` Kaggle Projection:** Full `87,810` rows (`87,510` pool + `300` parity) + `317,117` AnaCross jobs took **`48.5 min`** on 1× L4 (`ens4`: `31.8s`, `flare`: `165.3s`, `anacross`: `357.9s`, `w13c1`: `491.7s`, `glacier`: `1,850.5s`). Prorated for `65,942` R0–R2 rows: **`36.3 min`** on L4; conservative `2× T4` Kaggle projection for `400` molecules (`180k` rows): **`79.2 min`**.

## R0–R2 & R0–R3 Scorer Comparison (`all_124`, `39/124` Rescued)

| Scorer | R0–R2 Hit@1 | R0–R2 Hit@5 | R0–R2 Hit@25 | R0–R2 MRR | R0–R2 AUROC | R0–R3 Hit@1 | R0–R3 Hit@25 | R0–R3 MRR | R0–R3 AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ens4` | 1 | 3 | 8 | 0.0177 | 0.6540 | 1 | 6 | 0.0143 | 0.6350 |
| `flare_v1_v2` | 0 | 0 | 5 | 0.0054 | 0.6642 | 0 | 3 | 0.0042 | 0.6433 |
| `w13c1_shipped` | 2 | 4 | 9 | 0.0292 | 0.7924 | 1 | 7 | 0.0210 | 0.7777 |
| `glacier_v2` | **7** | 11 | 21 | **0.0783** | 0.8615 | 4 | 17 | 0.0571 | 0.8449 |
| `w1a_tier2_score` | 6 | 11 | 22 | 0.0759 | 0.8677 | 6 | 18 | 0.0681 | 0.8449 |
| `anacross_2seed` | 3 | 7 | 21 | 0.0561 | **0.8872** | 6 | **23** | 0.0718 | **0.8993** |
| `fast_search_3verif` | 5 | 10 | 21 | 0.0666 | 0.8475 | 5 | 19 | 0.0619 | 0.8293 |
| `combiner_v2` | 5 | 9 | 21 | 0.0642 | 0.8388 | 4 | 18 | 0.0545 | 0.8202 |
| `combiner_v2_w13c1` | 5 | 9 | 21 | 0.0645 | 0.8403 | 4 | 18 | 0.0546 | 0.8210 |
| **`full_0494_verifier`** | 6 | **12** | **23** | 0.0776 | 0.8605 | **6** | 19 | **0.0743** | 0.8464 |

## Receipts & Artifacts

- `w1a_rerank_l4_analysis.json` — Complete R0–R3 analysis, 300-row unified parity, policy-matched `merge204060` head-to-head (`enveda_24` + `gnps_null_ce_100`), paired CIs, drift diagnostics, and L4 timing.
- `colab_run_rerank.json` — Colab L4 launch record (`0c3734dd`, `stop_ok: true`, CU ledger).
- `analyze_read_guard.json`, `pack_read_guard.json` — `ReadGuard` receipts (`casmi_reads: 0`, `n_denied: 0`).
- `cpu_smoke_rerank.json`, `colab_dryrun_rerank.json`, `rerank_pack.json` — Pre-GPU smoke, dry-run, and pack audit receipts.
