# Wave 2-D: Forward-Oracle-Guided Inference-Time Iterative Search (`exp-w2-oracle-search`)

**Verdict:** **`INCONCLUSIVE` (NOT KEPT — stopped cleanly at Stage-1 diagnostic / `--mode plan`, `0 CU` GPU spent)**  
**Branch:** `exp-w2-oracle-search` | **Track:** Track 2 (Deep Research Idea #7)  
**Baseline:** `wave_d_s4_t1a` (`0.486` public board) & `deep_reach` (`exp-w1-t3-deep-reach`)  
**Strict CASMI Lock:** Evaluated strictly on unseen dev folds `0–4` (`np_0_4`, `N = 1,055`). **Zero** reads of `CASMI 2022 transfer` or `CASMI 2017`. **Zero** Colab GPU CU allocated.

---

## 1. Hypothesis & Architecture

We implemented [`pipeline/formula_to_isomer/oracle_search.py`](../../formula_to_isomer/oracle_search.py) — a multi-round (`R = 3`, beam `B = 12`, Murcko scaffold diversity `max_per_scaffold = 4`) forward-oracle-guided exact-formula-preserving (`ΔF = 0`) RDKit graph search seeded from Top-5 Condition B known DB candidates:

1. **Fast Real Spectral Oracle (`FLAREAtomOracle`):**
   - Encodes each molecule's query spectra once with **`FLARE v2`** (`flare_v2_ema.pt`, bidirectional Peak-to-Atom MaxSim) and **`ens4_AB_ema`** (`ranker_v2_v2_A_best_ema.pt` + `ranker_v2_v2_B_best_ema.pt`, `multi_adduct` weights).
   - Computes exact **per-atom MaxSim spectral support** `atom_support[j] = sum_s w_s * max_i <p_{s,i}, a_j> / sum_s w_s` on every beam candidate to target mutations toward low-support / spectrum-inconsistent regions.
   - Uses two-stage intra-round scoring (`ens4_AB_ema` fast screen -> `FLARE v2` exact MaxSim + per-atom attribution on top-48 + 12 diverse new-operator children -> `0.55 * FLARE + 0.45 * ens4`).
2. **Six Exact-Formula-Preserving (`ΔF = 0`) RDKit Graph Operators:**
   - `regio_guided` (multi-round chaining of `regio_gen`'s 6 families to reach 2–3 hop rearrangements)
   - `ch2oh_ether_rearrange` (`-CH2OH <-> -OCH3`, `-CH2OH <-> -CH3 + -OH`)
   - `carbon_hetero_methyl_shift` (`C-CH3 <-> N-CH3 / O-CH3 / C-H`)
   - `tautomer_coupled_shift` (heterocycle `n(R)-c=n <-> n=c-n(R)` e.g. purine N7/N9 + keto-enol)
   - `chain_macro_slide` (1-hop pendant slide along acyclic/macrocyclic chains)
   - `ring_size_rewire` (5<->6 membered ring expansion/contraction `C(CH3) <-> CH2`)

All candidates strictly preserve exact neutral formula (`ΔF = 0`), pass RDKit sanitization + GLACIER/FLARE graph simulability, create zero new 3/4-membered strained rings or unstable heteroatom/gem-diol/cumulene motifs, and are deduplicated by exact `structures.competition_key` against `index.arrow` (exempting only `deleted_keys` in Condition B).

---

## 2. Critical Stage-1 Condition B Diagnostic (`np_0_4`, `noref`, `N = 1,055`)

Records: [`stage1_oracle_reach_enveda.json`](stage1_oracle_reach_enveda.json), [`stage1_oracle_reach_tb_pub.json`](stage1_oracle_reach_tb_pub.json), [`disjoint_vs_full_stage1.json`](disjoint_vs_full_stage1.json), [`stage2_plan_dev04.json`](stage2_plan_dev04.json).

| Dataset | `N` | `oracle_search` Solo (Top-24) | `deep_reach` `gen_v1` (`mB`) | Disjoint vs `gen_v1` (`mB`) | Union w/ `gen_v1` | `deep_reach` Full Stage-1 Missed | **Truly Disjoint vs Full Stage-1 `deep_reach`** | CPU 1-Core Median / Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`enveda_natural_products`** | 171 | `66 (38.60%)` | `113 (66.08%)` | **`+8 / 58 (13.79%)`** | `121 (70.76%)` | 26 | **`+0 / 26 (0.00%)`** | `2.95s / 4.08s` |
| **`timsbench_plant_standards`** | 17 | `8 (47.06%)` | `9 (52.94%)` | **`+2 / 8 (25.00%)`** | `11 (64.71%)` | 6 | **`+1 / 6 (16.67%)`** | `2.18s / 2.22s` |
| **`public_natural_products`** | 867 | `218 (25.14%)` | `390 (44.98%)` | **`+42 / 477 (8.81%)`** | `432 (49.83%)` | 284 | **`+14 / 284 (4.93%)`** | `3.21s / 4.37s` |
| **Total `np_0_4`** | **1,055** | **`292 (27.68%)`** | **`512 (48.53%)`** | **`+52 / 543 (9.58%)`** | **`564 (53.46%)`** | **316** | **`+15 / 316 (4.75%)`** | **`3.16s / 4.29s`** |

### Top-K Oracle-Rank Retention (`np_0_4`, `N = 1,055`)

| Cutoff `K` | Solo Hits | Disjoint vs `dr_genv1` (`543` missed) | From Multi-Round (`r >= 2`) | Using New Constitutional Ops |
|---:|---:|---:|---:|---:|
| Top-1 | `97 (9.2%)` | `+9` | `+4` | `+3` |
| Top-2 | `134 (12.7%)` | `+15` | `+5` | `+5` |
| Top-4 | `171 (16.2%)` | `+19` | `+6` | `+8` |
| Top-8 | `206 (19.5%)` | `+25` | `+6` | `+10` |
| Top-12 | `236 (22.4%)` | `+36` | `+8` | `+16` |
| Top-24 | `292 (27.7%)` | `+52` | `+12` | `+20` |

### Why We Stop Cleanly at `--mode plan` (`0 CU`)

1. **Truly Disjoint Reach Ceiling Is Too Small for Standalone GPU Investment:**
   - Against full Stage-1 `deep_reach` (`739/1,055 = 70.05%`), 3-round FLARE-guided search rescues **`0/26` (0.00%)** on Enveda and only **`+15/316` (4.75%)** on `np_0_4` (`+1` TIMS Bench via `ring_size_rewire`, `+14` Public NP including 7 from Rounds 2–3 and 4 from new constitutional operators).
   - Even with a 100% oracle Stage-2 reranker placing all 15 rescues at Rank 4 (`MRR = 0.25`, `H = 0`), the theoretical maximum `Net@25%` lift is **`+0.00089` on `np_0_4`** and **`+0.0000` on `enveda_0_4`** — far below the Track 2 promotion bar.
   - Full `dev04` Stage-2 scoring at Top-24 (`~79,400` pairs) or Top-8 (`~26,900` pairs) exceeds the `10,000`-pair local cap, and allocating Colab GPU CU for a `<= +0.00089` ceiling is not justified.
2. **High-Leverage Actionable Finding (Funnel Bottleneck > Multi-Round Graph Search):**
   - **`37 / 52 (71.2%)`** of our disjoint rescues vs `deep_reach gen_v1.json` (**`8/8 = 100%`** on Enveda!) were **already generated by Stage-1 `deep_reach`** and only lost because `deep_reach` pre-filtered `regio` to `cap = 2` using `ens4_AB_ema` alone (without `FLARE v2`).
   - **Recommendation:** Rather than deploying 3-round iterative graph search, use **`FLARE v2 + ens4_AB_ema`** to widen Stage-1 pre-filtering on `deep_reach`'s existing `vnp1 + vnp2 + regio` pool (which recovers **2.5× more** missed candidates at **0.2× runtime**), and optionally port `ring_size_rewire` / `tautomer_coupled_shift` / `carbon_hetero_methyl_shift` as cheap 1-step operators in `regio_gen.py`.

---

## 3. Kaggle `2× T4` Runtime Projection (400 Test Molecules)

- Measured 1-CPU-core runtime on `np_0_4` (`1,055` mols): `median = 3.16s/mol`, `mean = 4.29s/mol`, `p95 = 10.7s/mol`.
- Projected 400 Kaggle test molecules: `~7.2 min` purely on 4 CPU cores, or **`~3–5 min` on Kaggle `2× T4`** (`< 1%` of Kaggle's 540-minute budget).

---

## 4. Verification

- Unit & invariant tests: [`pipeline/tests/test_oracle_search.py`](../../tests/test_oracle_search.py) + `test_repo_invariants.py` (`14 passed`).
- Full test suite: `scripts/run_tests.sh full` (verified before commit).
