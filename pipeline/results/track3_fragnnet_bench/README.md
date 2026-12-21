# Track 3 Feasibility Benchmark: NIST-Free `FraGNNet` Recursive Bond-Breaking DAG (`exp-w4-fragnnet-bench`)

- **Date:** 2026-12-02
- **Branch:** `exp-w4-fragnnet-bench`
- **Track:** Track 3 (CHO Ranking Order — Deep Research Idea #13a / Gap #4)
- **Compute:** `0 CU` (CPU-only, `211.1 s` total wall clock, `processes=5` under `nice -n 10`, `OMP_NUM_THREADS=1`)
- **Leakage Guard:** Strictly `dev04` `enveda_natural_products` CHO molecules (`is_dev04 == True`); **zero** reads of `CASMI 2022 transfer` or `CASMI 2017`; **zero** NIST files or checkpoints.
- **Verdict:** **NO-GO (`DROP` full NIST-free `FraGNNet` GPU training)** — save Colab GPU CU.

---

## 1. Executive Summary & GO / NO-GO Recommendation

Before committing Colab GPU compute to training a NIST-free `FraGNNet` (BSD-2) recursive-DAG forward simulator from scratch, we benchmarked pure-Python/PyTorch recursive fragmentation DAG construction (`RecFrag` exact Algorithm 1 and induced-subgraph `RingPair`) and a 964k-parameter two-stage `FraGNNetLiteGNN` (`MolGINE` + `FragGINE`, zero `torch_geometric`, zero `Cython`) on **20 representative `dev04` Enveda CHO natural products × `K = 100` shortlisted candidates (`2,000` unique CHO SMILES; `800` at `K = 40`)**, spanning `178–1,108 Da`, `0–8` rings, `10` beaten (`place_nolib >= 2`) + `10` solved molecules, plus peak coverage across **all 87 `dev04` Enveda CHO answers**.

**Why NO-GO (`DROP`):**
1. **Severe combinatorial explosion on heavy polycyclic CHO natural products:** At depth `d=3` (standard `FraGNNet-D3`), exact `RecFrag` hits the `max_states=10,000` cap on **43.9%** of all `2,000` CHO candidates, **96.9%** of `>500 Da` candidates (`n=900`), and **81.7%** of `>=5`-ring polycycles (`n=873`). Induced-subgraph `RingPair` explodes even earlier (`36.0%` truncated at `d=2`, `89.6%` at `d=3`, `100.0%` for `>=350 Da` at `d=3`).
2. **Depth `d=2` avoids explosion (`0.15%` truncated) but misses 43.8% of real CHO peak intensity:** `recfrag_d2` covers only **56.2%** of real Enveda CHO MS2 intensity (vs **82.3%** for existing `GLACIER v2`). Even truncated `recfrag_d3` (**71.6%**) and `ringpair_d2` (**73.5%**) trail `GLACIER v2` (**82.3%**) by `9–11 pp`.
3. **Near-identical DAGs on half of beaten CHO regioisomers:** Across the 10 beaten (`place_nolib >= 2`) Enveda CHO molecules (Answer vs Place-1 beating rival), **5/10** substituent-position regioisomers have near-identical `recfrag_d3` DAGs (`edge_pathway_cos = 0.000–0.033`, `ans_only_int = 0.0000`). Mean unique real-spectrum intensity explained *only* by the answer vs *only* by the Place-1 rival is just **`1.81%` vs `1.03%`** (`+0.78%` net) at `recfrag_d3`, and **negative** at `recfrag_d2` (`0.52%` vs `4.10%`) and `ringpair_d2` (`1.35%` vs `1.84%`).
4. **Upstream dependency mismatch:** Upstream `FraGNNet/fragnnet` (verified **BSD-2-Clause**, zero NIST required when trained from scratch) requires `torch_geometric` and compiled `Cython` extensions, neither of which is installed in `.venv` or our offline Kaggle `code.zip`. While a pure-PyTorch `index_add_` GINE port is clean and fast (`5.9–41.6 min` projected on Kaggle `2× T4` for `400×100` when capped), the underlying combinatorial DAG fails the heavy-CHO explosion and regioisomer-separation gates.

---

## 2. Latency, Graph Size & Combinatorial Explosion (`2,000` CHO SMILES)

All runs used `max_states=10,000`, `max_nodes=2,000`, `timeout_s=2.0`, `min_heavy=2`. Kaggle `2× T4` projections assume 4 CPU cores (`effective_4core_ms = single_core_ms / 3.0`) + `2× Tesla T4` FP16 GNN forward pass (`25×` speedup over 1-thread CPU PyTorch, pipelined collate on CPU).

| Config | 1-Core Mean (p50 / p95) | 5-Proc Wall (`2k`) | Mean Nodes / Edges | Overall Trunc | `>500 Da` Trunc (`n=900`) | `>=5` Rings Trunc (`n=873`) | Kaggle `2× T4` `400×100` | Kaggle `2× T4` `400×40` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`recfrag_d2`** | 22.7 ms (15.0 / 50.3) | 9.8 s | 247 / 519 | **0.15%** (`3/2000`) | **0.3%** | **0.0%** | **5.9 min** (5.0 DAG + 0.8 GNN) | **2.4 min** |
| **`recfrag_d3`** | 169.7 ms (157.8 / 346.1) | 71.5 s | 980 / 3,161 | **43.9%** (`877/2000`) | **96.9%** | **81.7%** | **41.6 min** (37.7 DAG + 3.9 GNN) | **16.7 min** |
| **`ringpair_d2`** | 38.2 ms (41.5 / 77.5) | 16.5 s | 1,299 / 3,348 | **36.0%** (`720/2000`) | **79.7%** | **71.7%** | **13.3 min** (8.5 DAG + 4.8 GNN) | **5.3 min** |
| **`ringpair_d3`** | 59.2 ms (53.9 / 96.3) | 24.9 s | 1,889 / 6,340 | **89.6%** (`1792/2000`) | **100.0%** | **100.0%** | **20.2 min** (13.2 DAG + 7.0 GNN) | **7.9 min** |

- Pure-PyTorch `FraGNNetLiteGNN` (`hidden_dim=256, L_mol=4, L_frag=3`, `964,109` params): CPU collate `2.12–13.48 ms/mol`, 1-thread CPU forward `13.28–150.88 ms/mol`.

---

## 3. Real Enveda CHO MS2 Peak Coverage (All 87 `dev04` CHO Answers)

Measured on all query-eligible `enveda_natural_products` `dev04` CHO acquisitions (`n=87` molecules; `H-shifts = (-2, -1, 0, +1, +2)`, tolerance `max(5 mDa, 10 ppm)`, peaks `>= 1%` base peak and `<= precursor - 1.5 Da`).

| Method | `all 87` Int Cov | `all 87` Sqrt-Int Cov | `all 87` Peak Cov | `sel 20` Int Cov |
|---|---:|---:|---:|---:|
| `legacy_frag2` (1-cut / 2-cut static) | 0.3694 | 0.2922 | 0.2238 | 0.3907 |
| `recfrag_d2` | 0.5617 | 0.4707 | 0.3937 | 0.6088 |
| `recfrag_d3` | 0.7163 | 0.6472 | 0.5831 | 0.7496 |
| `ringpair_d2` | 0.7353 | 0.6699 | 0.6084 | 0.7815 |
| `ringpair_d3` | 0.7984 | 0.7380 | 0.6798 | 0.8138 |
| **`GLACIER v2`** (existing simulator, `n=13` matched in store) | **0.8226** | **0.7756** | **0.7253** | **0.8946** |

---

## 4. CHO Regioisomer DAG-Topology Separability (Answer vs Top-5 & Beaten Place-1)

| Config | Top-5 (`n=82`) `formula_jacc` | Top-5 `formula_depth_jacc` | Top-5 `mult_cos` | Top-5 `edge_pathway_cos` | Beaten P1 (`n=10`) `edge_cos` | Beaten P1 `ans_only_int` | Beaten P1 `rival_only_int` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `recfrag_d2` | 0.295 | 0.300 | 0.084 | 0.156 | 0.133 | 0.0052 | 0.0410 |
| `recfrag_d3` | 0.285 | 0.315 | 0.098 | 0.207 | 0.170 | 0.0181 | 0.0103 |
| `ringpair_d2` | 0.274 | 0.295 | 0.137 | 0.201 | 0.151 | 0.0135 | 0.0184 |
| `ringpair_d3` | 0.263 | 0.309 | 0.123 | 0.211 | 0.137 | 0.0124 | 0.0081 |

- **Per-molecule beaten CHO breakdown (`recfrag_d3`, Answer vs Place-1 rival):**
  - **5/10 beaten molecules have near-identical DAGs (`edge_cos <= 0.033`, `ans_only_int = 0.0000`):** `ev-bf01d5094f32cb9a` (`0.000`), `ev-459ffd11f3ad8aef` (`0.004`), `ev-dcae990555ee2bca` (`0.013`), `ev-a600673c8e25cb03` (`0.016`), `ev-be03375683972410` (`0.033`).
  - **2/10 high-`sp3` polycycles (`fsp3 >= 0.80`) show real DAG separation:** `ev-518e0d1688d05870` (534 Da, 6 rings, `fsp3=0.90`, `ans_only=13.8%` vs `0.4%`) and `ev-c6ebd07fd87f9eb2` (516 Da, 4 rings, `fsp3=0.81`, `ans_only=3.2%` vs `0.0%`, `edge_cos=0.703`).

---

## 5. Artifacts & Reproducibility

- Module: [`pipeline/isomer_rank/fragnnet_dag.py`](../../isomer_rank/fragnnet_dag.py)
- Tests: [`pipeline/tests/test_fragnnet_dag.py`](../../tests/test_fragnnet_dag.py)
- Benchmark script: [`run_benchmark.py`](run_benchmark.py)
- Full JSON record: [`benchmark_record.json`](benchmark_record.json)
- Structured summary: [`summary.json`](summary.json)
