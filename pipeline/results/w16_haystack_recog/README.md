# Wave 16 Haystack Recognition Stress Test (`w16-haystack-recog`) — Full `0.494` Stage-2 GPU Results

**Status:** **COMPLETE** (`A100` GPU run succeeded on Round 1; **`12.68 CU`** actual spend vs `18.33 CU` projected; all `300/300` parity rows `PASS`; VM cleanly released).

## Core Scientific Question & Verdict
> **"If we search the molecule space 10x–20x more aggressively and hand our verifiers 1,000 realistic exact-formula decoys on hard Class 3B (`T < 0.60`) novel scaffolds, can our full `0.494` verifier stack (`GLACIER v2 + FLARE v1+v2 + W13-C1 + F7-AnaCross`) still recognize the true molecule — or do false positives bury it?"**

**Verdict: YES — the full `0.494` verifier stack does NOT collapse in a 1,000-decoy exact-formula haystack.**
- At `K = 1,000` realistic exact-formula decoys (`n = 99` non-empty hard Class 3B queries), the frozen `0.494` `verifier` achieves **Hit@1 = `32.3%`** (`4.5x` `ens4`'s `7.1%`), **Hit@25 = `62.6%`** (`2.4x` `ens4`), **MRR = `0.3922`** (`3.2x` `ens4`), **AUROC = `0.9075`**, and **median rank = `9.0`** (vs `79.0` for `ens4`).
- On the hardest alien scaffolds (**`T < 0.45`**, `n = 40`), `verifier` reaches **Hit@1 = `35.0%`**, **Hit@25 = `67.5%`**, **AUROC = `0.9415`**, median rank **`8.0`**.
- On **Enveda natural products** (`n = 15`), `verifier` reaches **Hit@1 = `40.0%`**, **Hit@25 = `80.0%`**, **MRR = `0.4719`**, **AUROC = `0.9829`**, median rank **`3.0`**.
- On **adversarial tight regioisomers** (`0.75 <= T < 0.99`, `n = 69`), `F7-AnaCross` is the strongest single regioisomer discriminator (Hit@1 = `52.2%`, median rank `1.0`), lifting the full `verifier` to **Hit@1 = `52.2%`**, **Hit@5 = `89.9%`**, **AUROC = `0.8197`**, median rank **`1.0`**.
- **Pre-filtering design law:** Passing `ens4` Top-100 kills `44.4%` of true molecules (`MRR 0.3922 -> 0.3297`). Passing **`ens4` Top-200** recovers **`100%` of Hit@1 (`32.3%`)** and **`97.7%` of MRR (`0.3832`)** at `5x` lower Stage-2 GPU cost. Aggressive candidate search WILL unlock large Class 3 MRR gains.

---

## 1. Cohort, Exact-Formula Haystacks & Sanity Checks
- **Cohort (`queries_100.parquet`):** Deterministic (`seed = 20261209`), strictly `is_dev04 == True`, folds `0–4`, `0` CASMI, `0` `sealed_1_3`, `0` protected `final_slice_t1` keys (`identity.load_protected()`). Strata: `A_t_lt_0.45` (`40`), `B_0.45_0.60` (`30`, `29` with realistic decoys), `C_0.60_0.72` (`15`), `D_enveda` (`15`, `9` with negative-ion spectra). All `100` are unsolved Z8 misses.
- **Haystack pool (`haystack_pool.parquet`, `haystack_audit.json`):** `99,781` rows (`98/100` reach full `K = 1,000` realistic decoys; median `1,000.0`). Sources: `gen_real` (`60,356`), `polish_blind` (`38,277`), `brics_blind` (`269`), `adv_regio_only` (`779` across `69` queries), `truth` (`100`).
- **Zero-artifact / zero-leak checks:** `0` stereo tokens, `0` formula mismatches, `0` duplicate `(query_id, key)` pairs, `0` protected or in-DB `index.arrow` key leaks. Feature parity (truth vs realistic decoys): heavy atoms `29.50` vs `29.53`, ring count `3.56` vs `3.36`, QED `0.504` vs `0.513`, SMILES length `50.77` vs `50.66`.

---

## 2. Full `0.494` Stage-2 Verifier K-Curves (`A100` GPU Run, `12.68 CU`)

### A. Individual Verifiers vs Frozen `0.494` Ensemble at `K = 1,000` (`all`, `n = 99`)
| Scorer | Hit@1 (95% CI) | Hit@5 | Hit@25 (95% CI) | Hit@100 | MRR | AUROC | Median Rank |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ens4` (Stage-1) | 0.071 `[0.027, 0.128]` | 0.172 | 0.263 `[0.183, 0.355]` | 0.556 | 0.1240 | 0.8414 | 79.0 |
| `flare_v1` | 0.091 `[0.039, 0.152]` | 0.172 | 0.364 `[0.263, 0.471]` | 0.606 | 0.1410 | 0.8214 | 65.0 |
| `flare_v2` | 0.121 `[0.060, 0.194]` | 0.182 | 0.353 `[0.257, 0.459]` | 0.606 | 0.1648 | 0.8445 | 55.0 |
| `w13c1_h2` | 0.131 `[0.065, 0.204]` | 0.202 | 0.353 `[0.257, 0.456]` | 0.596 | 0.1773 | 0.8397 | 70.0 |
| `anacross_pot` | 0.121 `[0.060, 0.192]` | 0.172 | 0.313 `[0.227, 0.406]` | 0.414 | 0.1594 | 0.7112 | 168.0 |
| `glacier_v2` | 0.303 `[0.212, 0.402]` | 0.424 | 0.596 `[0.482, 0.713]` | 0.727 | 0.3766 | 0.8640 | 10.0 |
| `sp` (`ens4+GLACIER+FLARE`) | 0.303 `[0.211, 0.406]` | 0.455 | 0.606 `[0.495, 0.723]` | 0.798 | 0.3759 | 0.9047 | 9.0 |
| `sp_w13` (`+ W13-C1`) | 0.303 `[0.211, 0.406]` | 0.455 | 0.606 `[0.495, 0.723]` | 0.798 | 0.3781 | 0.9051 | 8.0 |
| **`verifier` (Full `0.494`)** | **0.323 `[0.227, 0.426]`** | **0.475** | **0.626 `[0.510, 0.745]`** | **0.798** | **0.3922** | **0.9075** | **9.0** |

### B. Nested Realistic Haystack K-Curve (`verifier` vs `ens4`, `all`, `n = 99`, 20 draws/K)
| `K` (decoys) | `verifier` Hit@1 (`ens4`) | `verifier` Hit@5 | `verifier` Hit@25 (`ens4`) | `verifier` MRR (`ens4`) | `verifier` AUROC | Median Rank |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 0.617 (0.317) | 0.848 | 0.998 (0.999) | 0.7178 (0.4831) | 0.9068 | 1.0 |
| 50 | 0.553 (0.237) | 0.768 | 0.941 (0.915) | 0.6506 (0.3804) | 0.9069 | 1.0 |
| 100 | 0.484 (0.185) | 0.683 | 0.881 (0.768) | 0.5810 (0.2950) | 0.9082 | 1.5 |
| 200 | 0.427 (0.152) | 0.610 | 0.805 (0.604) | 0.5167 (0.2328) | 0.9075 | 2.5 |
| 500 | 0.367 (0.102) | 0.528 | 0.685 (0.402) | 0.4462 (0.1657) | 0.9076 | 5.0 |
| **1,000** | **0.323 (0.071)** | **0.475** | **0.626 (0.263)** | **0.3922 (0.1240)** | **0.9075** | **9.0** |

### C. `K = 1,000` Stratified Breakdown (`verifier` vs `ens4`)
| Stratum | `n` | `verifier` Hit@1 (`ens4`) | `verifier` Hit@5 | `verifier` Hit@25 (`ens4`) | `verifier` MRR | `verifier` AUROC | Median Rank |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 99 | 0.323 (0.071) | 0.475 | 0.626 (0.263) | 0.3922 | 0.9075 | 9.0 |
| `A_t_lt_0.45` (`T < 0.45`) | 40 | 0.350 (0.050) | 0.475 | 0.675 (0.125) | 0.4008 | 0.9415 | 8.0 |
| `B_0.45_0.60` (`0.45–0.60`) | 29 | 0.345 (0.069) | 0.621 | 0.690 (0.345) | 0.4688 | 0.9481 | 2.0 |
| `C_0.60_0.72` (`0.60–0.72`) | 15 | 0.133 (0.000) | 0.133 | 0.200 (0.200) | 0.1414 | 0.6631 | 148.0 |
| **`D_enveda` (Enveda NP)** | **15** | **0.400 (0.200)** | **0.533** | **0.800 (0.533)** | **0.4719** | **0.9829** | **3.0** |

### D. Two-Stage `ens4` Pre-Filter Top-`K` -> Full `0.494` Verifier (`n = 99`)
| Stage-1 Cutoff | `ens4` Retention (Kill Rate) | End-to-End Hit@1 | End-to-End Hit@5 | End-to-End Hit@25 | End-to-End MRR |
|---|---:|---:|---:|---:|---:|
| `ens4` Top-25 | 0.263 (73.7% killed) | 0.151 | 0.212 | 0.263 | 0.1810 |
| `ens4` Top-50 | 0.404 (59.6% killed) | 0.202 | 0.293 | 0.364 | 0.2417 |
| `ens4` Top-100 | 0.556 (44.4% killed) | 0.283 | 0.384 | 0.475 | 0.3297 |
| **`ens4` Top-200** | **0.717 (28.3% killed)** | **0.323** | **0.465** | **0.545** | **0.3832** |
| `ens4` Top-500 | 0.929 (7.1% killed) | 0.323 | 0.475 | 0.616 | 0.3913 |
| Full `K = 1,000` | 1.000 (0.0% killed) | 0.323 | 0.475 | 0.626 | 0.3922 |

### E. Adversarial Tight Regioisomers (`adv_regio_only`, `0.75 <= T < 0.99`, `n = 69`)
| Scorer | Hit@1 | Hit@5 | MRR | AUROC | Median Rank |
|---|---:|---:|---:|---:|---:|
| `ens4` | 0.333 | 0.812 | 0.5406 | 0.6835 | 2.0 |
| `flare_v1` / `flare_v2` | 0.290 / 0.261 | 0.754 / 0.739 | 0.4806 / 0.4698 | 0.5982 / 0.5813 | 3.0 / 2.0 |
| `w13c1_h2` | 0.290 | 0.783 | 0.5016 | 0.6558 | 2.0 |
| `glacier_v2` | 0.420 | 0.855 | 0.6013 | 0.7468 | 2.0 |
| **`anacross_pot`** | **0.522** | 0.768 | 0.6412 | 0.7239 | **1.0** |
| **`verifier` (Full `0.494`)** | **0.522** | **0.899** | **0.6688** | **0.8197** | **1.0** |

---

## 3. Parity, Spectrum-Blind Control & Compute Accounting
- **Colab A100 Run (`colab_run_haystack.json`):** Allocated `NVIDIA A100-SXM4-40GB` on Round 1, audited commit `ddf7c924` (`rev-neon-haystack-r2` `#462` `VERDICT: PASS`), `contains_answers: false`, remote wall time `3,409.0 s`, **actual spend `12.6797 CU`**, VM confirmed stopped (`No active sessions found on server`).
- **Parity (`300/300` rows, `PASSED`):** `w13c1_h2` (`n = 150`) max_abs `3.16e-6`; `flare_v1` (`n = 150`) max_abs `4.35e-6`; `flare_v2` (`n = 150`) max_abs `2.56e-6`; `glacier_v2` (`n = 150`) median_abs `4.95e-8`, p95 `5.26e-4`, max `2.62e-3`.
- **20-Query GPU Spectrum-Blind Control (`gpu_blind_control_auroc.json`, `1,020` rows):** `glacier_v2` AUROC `0.441`, `w13c1_h2` `0.578`, `ens4` `0.594`, `flare_v2` `0.601`, `sp_w13` `0.597` (versus `0.9075` real AUROC; `0.9829` on Enveda), confirming strong genuine spectral recognition rather than structural artifacts.
- **Repo invariants:** `+0` lines in `pipeline/isomer_rank/stage.py`, `+0` lines in `pipeline/config.py`, `0` edits to existing files, `0` Kaggle submissions.
