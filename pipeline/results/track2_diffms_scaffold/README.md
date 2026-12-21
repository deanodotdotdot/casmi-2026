# Wave 7 Idea #32: Scaffold-Conditioned Formula-Constrained `DiffMS` / `MADGEN` Graph Diffusion (`0-CU` CPU Kill-Test)

**Branch:** `exp-w7b-diffms` · **Track:** Track 2 · **Verdict:** **`DROP` (stopped cleanly at the `0-CU` CPU kill-test)**  
**Compute:** `0 CU` (`0` GPU sessions) · **CASMI files read:** `0` · **Production pipeline config/stages modified:** None (`pipeline/config.py` untouched).

---

## 1. Kill-Test Decision Summary

The mandatory `<25 min` `0-CU` CPU kill-test (`swarm_coordinator_prompt.md` line 119) required BOTH:
1. **Check 1:** `>= 25%` Murcko / generic-Murcko scaffold overlap on `not_generated` Condition B misses; AND
2. **Check 2:** `>= 3%` (`>= 1` on `18` `not_generated` / `>= 2` on 50-mol **unseen** Condition B disjoint from `live`) exact IK14 recall from pretrained NIST-free `DiffMS` (`coleygroup/DiffMS @ 6d62bbe8`, Zenodo `15122968`, `MIT`, zero NIST), plus offline Kaggle dependency feasibility.

**Outcome:**
- **Check 1 (Scaffold Overlap): `PASS`** — `42.9%` exact / `66.7%` generic Murcko on combined `timsTOF` `a2` `not_generated` (`n=21`; `50.0%` exact / `61.1%` generic on `enveda_0_4` `n=18`, median ring MCS `0.843`), and `32.0%` exact / `40.9%` generic on `public_natural_products` (`n=291`).
- **Offline Kaggle Dependency Check: `PASS`** — `DiffMS` inference (`GraphTransformer` + `SpectraEncoderGrowing` + `merge_function` + `MarginalUniformTransition`) runs in **100% pure PyTorch + RDKit** with **zero** `torch_geometric`, `pytorch_lightning`, `omegaconf`, `hydra`, or `wandb` dependencies (`pipeline/formula_to_isomer/diffms_inpaint.py` loads `diffms_msg.ckpt` with `weights_only=True`, `strict=True` in `0.86s` and runs MIST strictly at `batch_size=1`).
- **Anti-Leakage Audit & Check 2 (50-Molecule Pretrained DiffMS CPU Smoke): `FAIL` -> `DROP`** —
  - Strict overlap audit against `MassSpecGym.tsv` (`22,746` train / `3,185` val / `2,998` test unique IK14s) revealed **`79.8%` (`134/168`)** of `enveda_0_4`, **`88.2%` (`15/17`)** of `timsbench`, and **`66.4%` (`560/844`)** of `public_np_0_4` are already in MassSpecGym `train` (`0/488` on `final_slice_t1.txt`).
  - While naive un-audited recall on the 50 Condition B `not_generated` molecules appeared to be `3/50 (6.0%)`, **100% (`3/3`) of those hits were MassSpecGym `train` memorization** (`ev-dcb003fd0133f1c9`, `ev-4156179eee09e1e5`, `ev-5ed7aa394ac750f2`: `3/14 = 21.43%` on `MSG train+val`, mean best Tanimoto `0.4615`).
  - On **truly unseen** `not_generated` molecules disjoint from MassSpecGym `train+val` (`n = 36`: `8` timsTOF + `28` Public NP), pretrained `DiffMS` recovered **`0 / 36 (0.00%)`** exact IK14 answers (`0 / 8 = 0.00%` truly unseen timsTOF), with mean best Morgan Tanimoto **`0.0849`** unconstrained / **`0.0677`** scaffold-inpainted (max single-molecule Tanimoto across all 576 unseen trajectories = `0.2881`).
  - Zero-shot discrete Murcko-scaffold RePaint (`full_core`, soft release at `t=15`; verified to generate exact caffeine `RYYVLZVUVIJVGH` on `n=14` in `39.7s` CPU) **degraded** natural-product generation relative to unconstrained `DiffMS`: validity dropped `69.4% -> 47.6%`, exact-formula rate dropped `24.5% -> 12.0%`, and mean best Tanimoto dropped `0.1925 -> 0.1370`.
  - **Positive-ion-only limitation:** `DiffMS` / `MIST` `ION_LST` contains only 7 positive adducts (`[M+H]+`, `[M+Na]+`, `[M+K]+`, `[M-H2O+H]+`, `[M+H3N+H]+`, `[M]+`, `[M-H4O2+H]+`) and **zero negative-mode adducts** (`0/12` hits on negative-only misses).
  - **`MADGEN` (`HassounLab/MADGEN @ 0099dcbd`, `MIT`) audit:** Zenodo `15036069` contains only preprocessed datasets (`msgym.pkl`, `canopus.pkl`) and **no pretrained model checkpoints**, so evaluating `MADGEN` would require multi-day from-scratch diffusion training violating the `< 2.0 hr` Colab session rule.

---

## 2. Check 1 — Murcko / Generic-Murcko Scaffold Overlap & MCS Audit

Script: [`audit_scaffold_overlap.py`](audit_scaffold_overlap.py) · Record: [`check1_scaffold_overlap.json`](check1_scaffold_overlap.json)

| Dataset (`dev04` `not_generated`, right-formula Cond B misses) | `N` | Seeds Exact Murcko | Seeds Generic Murcko | Seeds Median Ring MCS | Union (+`modcos>=0.45` Ref) Exact Murcko | Union Generic Murcko | Union Median Ring MCS |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`enveda_0_4` (`a2` `not_generated`)** | 18 | `9` (`50.0%`) | `11` (`61.1%`) | `0.843` | `9` (`50.0%`) | `11` (`61.1%`) | `0.913` |
| `enveda_0_4` (`profile` `not_generated`) | 19 | `10` (`52.6%`) | `12` (`63.2%`) | `0.852` | `10` (`52.6%`) | `12` (`63.2%`) | `0.926` |
| **`timsbench` (`a2` `not_generated`)** | 3 | `0` (`0.0%`) | `3` (`100.0%`) | `0.765` | `0` (`0.0%`) | `3` (`100.0%`) | `0.765` |
| **`timsTOF` combined (`a2` `not_generated`)** | **21** | **`9` (`42.9%`)** | **`14` (`66.7%`)** | **`0.833`** | **`9` (`42.9%`)** | **`14` (`66.7%`)** | **`0.875`** |
| **`public_np_0_4` (`not_generated`)** | **291** | **`93` (`32.0%`)** | **`119` (`40.9%`)** | **`0.706`** | **`115` (`39.5%`)** | **`150` (`51.5%`)** | **`0.783`** |

---

## 3. Strict Anti-Leakage Audit (`MassSpecGym.tsv` vs `dev04` & `final_slice_t1.txt`)

Record: [`msg_leakage_audit.json`](msg_leakage_audit.json) (`MassSpecGym.tsv` unique IK14s: `22,746` train, `3,185` val, `2,998` test, `28,929` total).

| Split / Dataset | `N` | In MSG `train` | In MSG `train+val` | In MSG `all` | Truly Unseen (`not in train+val`) |
|---|---:|---:|---:|---:|---:|
| **`final_slice_t1.txt`** | 488 | **`0` (`0.0%`)** | **`0` (`0.0%`)** | **`0` (`0.0%`)** | **488 (`100.0%`)** |
| `enveda_natural_products` (`dev04`) | 168 | `134` (`79.8%`) | `141` (`83.9%`) | `148` (`88.1%`) | `27` (`16.1%`) |
| `timsbench_plant_standards` (`dev04`) | 17 | `15` (`88.2%`) | `15` (`88.2%`) | `15` (`88.2%`) | `2` (`11.8%`) |
| `public_natural_products` (`dev04`) | 844 | `560` (`66.4%`) | `597` (`70.7%`) | `620` (`73.5%`) | `247` (`29.3%`) |

---

## 4. Check 2 — Pretrained `DiffMS` (`diffms_msg.ckpt`, `bs=1` MIST) 50-Molecule CPU Smoke

Script: [`run_check2_cpu_smoke.py`](run_check2_cpu_smoke.py) · Record: [`check2_cpu_smoke.json`](check2_cpu_smoke.json)  
Config: `diffms_msg.ckpt` (`Zenodo 15122968`, `MIT`, zero NIST), MIST `batch_size=1` (`-inf` padding mask verified in `DiffMS/src/mist/models/transformer_layer.py`), `8` unconstrained + `8` `full_core` soft-RePaint (`release_t=15`) samples/mol, `n_steps=80` exact multi-step Markov posterior (`beta_{t|s} = 1 - alpha_t_bar / alpha_s_bar`), `6` CPU workers (`nice -n 10`, `OMP_NUM_THREADS=1`), `2,098s` total (`0 CU`).

| Slice (`50` Condition B `not_generated` mols) | `N` (`supp.`) | Unconstrained IK14 Hits | Scaffold-Inpaint IK14 Hits | **Union IK14 Hits** | Unc. Valid / Exact-F | Scaff. Valid / Exact-F | Mean Best Tanimoto (Unc / Scaff / Union) |
|---|---:|---:|---:|---:|---:|---:|---:|
| All `50` (un-audited mix) | `50` (`49`) | `3` (`6.00%`) | `1` (`2.00%`) | `3` (`6.00%`) | `69.4%` / `24.5%` | `47.6%` / `12.0%` | `0.193` / `0.137` / `0.231` |
| **In MSG `train+val` (memorized)** | **`14` (`14`)** | **`3` (`21.43%`)** | **`1` (`7.14%`)** | **`3` (`21.43%`)** | `76.8%` / `34.8%` | `54.5%` / `18.8%` | **`0.462` / `0.296` / `0.526`** |
| **Truly Unseen (`not in MSG train+val`)** | **`36` (`35`)** | **`0` (`0.00%`)** | **`0` (`0.00%`)** | **`0` (`0.00%`)** | `66.4%` / `20.4%` | `44.5%` / `9.0%` | **`0.085` / `0.068` / `0.113`** |
| Truly Unseen `timsTOF` (`enveda` + `tims`) | `8` (`7`) | **`0` (`0.00%`)** | **`0` (`0.00%`)** | **`0` (`0.00%`)** | `50.0%` / `7.1%` | `28.6%` / `3.6%` | `0.089` / `0.063` / `0.126` |
| Positive-adduct molecules (`MIST` supported) | `38` (`38`) | `3` (`7.89%`) | `1` (`2.63%`) | `3` (`7.89%`) | `70.4%` / `25.3%` | `49.0%` / `12.2%` | `0.226` / `0.154` / `0.269` |
| Negative-only molecules (`MIST` unsupported) | `12` (`11`) | **`0` (`0.00%`)** | **`0` (`0.00%`)** | **`0` (`0.00%`)** | `65.9%` / `21.6%` | `41.7%` / `11.1%` | `0.076` / `0.067` / `0.100` |

All 3 hits were `in_msg_train == True`: `ev-dcb003fd0133f1c9` (`C15H13NO3`, Enveda), `ev-4156179eee09e1e5` (`C19H15N3O`, TIMS Bench), and `ev-5ed7aa394ac750f2` (`C10H19NO`, TIMS Bench).

---

## 5. Proposed `graveyard.jsonl` Entry (for Integrator)

```json
{"id": "w7b-diffms-scaffold-03dec", "date": "2026-12-03", "track": "track2", "branch": "exp-w7b-diffms", "verdict": "DROP", "reason": "0-CU CPU kill-test: Check 1 passed (>=25% Murcko overlap: 42.9% exact / 66.7% generic on timsTOF a2 n=21), but strict anti-leakage audit proved 100% (3/3) of pretrained DiffMS (diffms_msg.ckpt, bs=1 MIST) hits were MassSpecGym train memorization (79.8% Enveda / 88.2% TIMS in MSG train); truly unseen Condition B recall was 0/36 (0.00%, 0/8 unseen timsTOF, mean best Tanimoto 0.085), zero-shot scaffold RePaint degraded validity (69.4% -> 47.6%) and Tanimoto (0.193 -> 0.137), MIST is positive-only (0/12 neg-only), and MADGEN ships no pretrained weights.", "record": "pipeline/results/track2_diffms_scaffold/check2_cpu_smoke.json"}
```

## 6. Files

- Module (archived on `origin/exp-w7b-diffms @ 6f94eaf5`, not merged): `pipeline/formula_to_isomer/diffms_inpaint.py`
- Unit tests (archived on `origin/exp-w7b-diffms @ 6f94eaf5`, not merged): `pipeline/tests/test_diffms_inpaint.py`
- Scripts & records: [`audit_scaffold_overlap.py`](audit_scaffold_overlap.py), [`check1_scaffold_overlap.json`](check1_scaffold_overlap.json), [`msg_leakage_audit.json`](msg_leakage_audit.json), [`run_check2_cpu_smoke.py`](run_check2_cpu_smoke.py), [`check2_cpu_smoke.json`](check2_cpu_smoke.json), [`summary.json`](summary.json)
