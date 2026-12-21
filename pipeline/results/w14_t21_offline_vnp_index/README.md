# Wave 14-3 T21 (`E04`) — Offline Formula-Indexed 419.5k COCONUT 2.0 1-Step VNP Index (Phase 1 `0-CU` Kill-Test)

- **Branch:** `exp-w14-t21-offline-vnp-index`
- **Track:** Track 2 (Offline Formula-Indexed 1-Step VNP Generation + `W13-C1` `H1` `FP5286` CPU Pre-Filtering)
- **Compute & Locks:** **`0.0 CU`** local CPU only (`OMP_NUM_THREADS=1`, `nice -n 10`, 2 worker processes). **`casmi_files_read = 0`**, **`sealed_1_3_molecules = 0`**, **`fold_minus1_molecules = 0`**, **`banned_parent_overlap = 0`**, **`final_slice_t1_overlap = 0`**, **`strip_stereo = False`**, **`use_instrument_token = False`**, **`0` GPU allocated**.
- **Raw Report:** [`phase1_killtest_report.json`](phase1_killtest_report.json)
- **Scripts:** [`run_phase1_killtest.py`](run_phase1_killtest.py), [`phase2_colab_score_t21.py`](phase2_colab_score_t21.py) (archived, unused)
- **Module & Tests:** [`pipeline/formula_to_isomer/offline_vnp_index.py`](../../formula_to_isomer/offline_vnp_index.py) (default-OFF, bit-exact no-op when `enabled=False`), [`pipeline/tests/test_w14_t21_offline_vnp_index.py`](../../tests/test_w14_t21_offline_vnp_index.py)

---

## Executive Verdict: **DROP (`0.0 CU`)**

Under strictly blind predicted surviving formulas from `dev04_cube/base_candidates.parquet` (zero oracle formula peeking, zero `sealed_1_3` reads, zero CASMI reads, and same-formula `T >= 0.72` near-duplicates kept as competitors in Tier 3B), **T21 (`E04`) fails the Phase 1 `0-CU` Kill Gate (`< 5` `enveda_0_4 + timsbench` Tier 3A misses entering `H1_bce` `Top-20`)**:

| Kill Gate | Criterion | Strictly Blind Result (`dev_2_3` only) | Status |
| :--- | :--- | :--- | :--- |
| **1. Blind Recall (`enveda_0_4 + timsbench` Tier 3A misses, `n=24`)** | `>= 5` missed answers enter `H1_bce` `Top-20` | **Blind Top-1: `3 / 24` (`12.5%`)** (`fcov=17`, `gen=12`, `Top-10=3`, `Top-30=5`)<br>**Blind Top-3 (joint `H1_bce`): `4 / 24` (`16.7%`)** (`fcov=21`, `gen=14`, `Top-10=4`, `Top-30=6`)<br>*(True-formula oracle ceiling only: `5 / 24`)* | **FAIL (`DROP`)** |
| **2. Blind Recall (`boardsim_ac` `dev_2_3` GNPS misses, `n=100`)** | Statistical power check (`50` COCONUT + `50` NP-analog) | **Tier 3A:** Blind Top-1 **`2 / 100` (`2.0%`)**, Blind Top-3 **`2 / 100` (`2.0%`)** (oracle `6 / 100`)<br>**Tier 3B:** Blind Top-1 **`1 / 100` (`1.0%`)**, Blind Top-3 **`2 / 100` (`2.0%`)** (oracle `4 / 100`) | **WEAK** |
| **3. CPU CSR `H1_bce` Scoring Latency** | `< 3.0 ms/mol` (Kaggle `<= +5 min`) | `0.1528 ms/mol` (Top-1) / `0.1685 ms/mol` (Top-3) mean on `enveda_tb` Tier 3A (in-memory CSR, excluding cold shard decompression) | PASS (in-memory) |
| **4. Full 419.5k Disk / RAM Footprint** | `<= 4.0 GB` disk & Kaggle RAM feasible | `~25.69M` linear-upper entries (`11.306 GB` raw CSR + 25.7M SMILES in RAM if monolithic; `3.428 GB` compressed linear / `~3.8+ GB` growth-curve + parent keys, requiring on-disk formula sharding) | MARGINAL |

We stop cleanly at **`0.0 CU`** (zero GPU allocated).

---

## 1. Strictly Blind Phase 1 Results (`dev_2_3` Only)

All `158` `dev_2_3` missed queries (`58` `enveda_0_4 + timsbench` misses + deterministic `50` `gnps_timstof_coconut` + `50` `gnps_timstof_np_analog` Tier 3A misses, seed `20261205`) were conditioned with `w13c1_subformula_v2_last.pt` on each candidate formula (`425` `(query, formula)` pairs encoded on CPU in `54.4 s`, `use_instrument_token = False`), enumerated across all `419,506` leak-free COCONUT 2.0 parents (`0` banned, `0` `final_slice_t1`, `0` self/cluster parent leaks, `strip_stereo = False`), and ranked by CSR `h1_bce` (`y @ fp_logits`) and `h1_soft_tani`:

| Cohort (`dev_2_3` misses) | Formula Mode | `N` | True Formula Covered | Generated | `H1_bce` Top-10 | `H1_bce` Top-20 | `H1_bce` Top-30 | `H1_soft` Top-20 | Pool Med / Max | CSR Score Mean (ms/mol) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`enveda_0_4 + timsbench` Tier 3A** | **Blind Top-1** | **24** | 17 | 12 | 3 | **3 (12.5%)** | 5 | 5 | 286 / 7,668 | 0.1528 |
| **`enveda_0_4 + timsbench` Tier 3A** | **Blind Top-3** | **24** | 21 | 14 | 4 | **4 (16.7%)** | 6 | 5 | 465 / 7,981 | 0.1685 |
| `enveda_0_4 + timsbench` Tier 3A | *Oracle (diag)* | 24 | 24 | 15 | 4 | *5 (20.8%)* | 7 | 7 | 457 / 7,668 | 0.1592 |
| **`enveda_0_4 + timsbench` Tier 3B** | **Blind Top-1** | **58** | 45 | 30 | 13 | **15 (25.9%)** | 15 | 14 | 512 / 7,934 | 0.1667 |
| **`enveda_0_4 + timsbench` Tier 3B** | **Blind Top-3** | **58** | 52 | 33 | 14 | **16 (27.6%)** | 16 | 15 | 975 / 8,202 | 0.1903 |
| `enveda_0_4 + timsbench` Tier 3B | *Oracle (diag)* | 58 | 58 | 34 | 15 | *17 (29.3%)* | 17 | 16 | 707 / 7,934 | 0.1755 |
| `gnps_coconut` Tier 3A | Blind Top-1 | 50 | 29 | 7 | 2 | 2 (4.0%) | 2 | 2 | 186 / 4,376 | 0.0738 |
| `gnps_coconut` Tier 3A | Blind Top-3 | 50 | 35 | 8 | 2 | 2 (4.0%) | 2 | 2 | 560 / 7,743 | 0.1244 |
| `gnps_coconut` Tier 3A | *Oracle (diag)* | 50 | 50 | 12 | 5 | *5 (10.0%)* | 5 | 5 | 331 / 4,376 | 0.0784 |
| `gnps_np_analog` Tier 3A | Blind Top-1 | 50 | 21 | 0 | 0 | 0 (0.0%) | 0 | 0 | 110 / 6,264 | 0.1040 |
| `gnps_np_analog` Tier 3A | Blind Top-3 | 50 | 32 | 0 | 0 | 0 (0.0%) | 0 | 0 | 697 / 6,930 | 0.1560 |
| `gnps_np_analog` Tier 3A | *Oracle (diag)* | 50 | 50 | 1 | 1 | *1 (2.0%)* | 1 | 1 | 321 / 6,264 | 0.1182 |
| **`gnps_combined` Tier 3A** | **Blind Top-1** | **100** | 50 | 7 | 2 | **2 (2.0%)** | 2 | 2 | 146 / 6,264 | 0.0889 |
| **`gnps_combined` Tier 3A** | **Blind Top-3** | **100** | 67 | 8 | 2 | **2 (2.0%)** | 2 | 2 | 615 / 7,743 | 0.1402 |
| **`gnps_combined` Tier 3B** | **Blind Top-1** | **100** | 50 | 4 | 1 | **1 (1.0%)** | 1 | 1 | 146 / 6,264 | 0.0862 |
| **`gnps_combined` Tier 3B** | **Blind Top-3** | **100** | 67 | 5 | 2 | **2 (2.0%)** | 2 | 2 | 607 / 7,743 | 0.1361 |

### Why It Failed Under Blind Evaluation

1. **Formula prediction bottleneck on shipped Reach misses:** Shipped Reach misses are disproportionately enriched for hard/wrong-formula queries (`fcov = 17/24` Top-1 and `21/24` Top-3 on `enveda_tb` Tier 3A; `50/100` Top-1 and `67/100` Top-3 on `gnps_combined`). Under blind Top-1, `enveda_tb` Tier 3A `H1_bce` Top-20 drops from `5/24` (oracle) to **`3/24`**, and under blind Top-3 joint ranking it only reaches **`4/24`** (`< 5` kill gate; the 5th oracle hit sits at `formula_rank = 17`). On `gnps_combined` (`n=100`), blind Top-20 collapses 3× (`6/100` oracle -> **`2/100`** Top-1/Top-3 on Tier 3A; `4/100` -> **`1/100`** Top-1 / **`2/100`** Top-3 on Tier 3B).
2. **Storage & RAM cost for marginal gain:** Enumerating all 65 `CURATED_REACTIONS` on `419,506` COCONUT 2.0 parents produces `~25.69M` novel products (`61.28` raw novel/parent on a 1,000-parent sample, `mean_active_bits = 202.16`): `11.306 GB` raw uncompressed CSR (`440.01 B/entry`), or `3.428 GB` zlib-compressed monolith (`133.40 B/entry`: `109.71 B` compressed CSR + `23.70 B` zstd Parquet), which still requires on-disk formula sharding (pushing near `~3.8–4.0 GB` with growth/parent-key overhead) to avoid exceeding Kaggle RAM.

---

## Proposed `pipeline/docs/graveyard.jsonl` Line (9 Keys — For Integrator Only)

```json
{"id": "w14-t21-offline-vnp-index-e04-05dec", "date": "2026-12-05", "track": "track2", "idea": "T21 / E04: Offline formula-indexed 1-step VNP enumeration of all 419.5k CC0 COCONUT 2.0 parents (65 CURATED_REACTIONS) ranked per query by W13-C1 H1 FP5286 (h1_bce)", "verdict": "DROP", "evidence": "0-CU strictly blind Phase 1 kill-test on dev_2_3 (0 CASMI, 0 sealed_1_3, 0 fold==-1, 0 banned/self/cluster parent leaks, Tier 3B near-dups kept as competitors): enveda_0_4 + timsbench Tier 3A misses (n=24) hit only 3/24 (12.5%) in H1_bce Top-20 under blind Top-1 surviving formula (fcov=17, gen=12) and 4/24 (16.7%) under blind Top-3 joint H1_bce (fcov=21, gen=14) vs >=5 kill gate (oracle ceiling 5/24); gnps_combined dev_2_3 misses (n=100) collapse to 2/100 (2.0%) Tier 3A and 1/100 (Top-1) / 2/100 (Top-3) Tier 3B (oracle 6/100 and 4/100). Projected full 419.5k index is 25.69M entries (11.31 GB raw CSR / 3.43 GB compressed linear monolith requiring formula sharding to fit Kaggle RAM).", "why_failed": "Shipped Reach misses are heavily enriched for hard/wrong-formula queries (only 17/24 enveda+timsbench and 50/100 GNPS have truth at blind formula rank 1), so formula-indexed offline lookup without parent MS2 grounding misses the formula on too many queries while paying a ~3.4-4.0 GB sharded index footprint.", "rule": "Do not build an ungrounded offline formula-indexed 419.5k COCONUT 1-step VNP index (E04/T21) ranked only by H1_bce; always evaluate formula-indexed generators under strictly blind surviving predicted formulas (never oracle formula).", "ref": "pipeline/results/w14_t21_offline_vnp_index/README.md"}
```
