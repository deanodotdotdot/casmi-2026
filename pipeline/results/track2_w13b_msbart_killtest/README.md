# W13-B (`exp-w13b-msbart-killtest`): Path A Phase-0 `(Formula + Morgan-4096 FP) -> SELFIES` BART Decoder Kill-Test

- **Branch:** `exp-w13b-msbart-killtest`
- **Track:** Track 2 / Track 3 (Path A Phase-0 Decoder Gate)
- **Verdict:** **`DROP` / `STOP`** (cleanly missed the Go/No-Go gate of `>= 4 / 36` noisy-FP or `>= 2 / 14` hard timsTOF; **stops `W13-D2` Path A de novo wiring**)
- **Compute & Guardrails:** `2.08 CU` on `1× L4` (`45.8 min`, `13,688` steps / 4 epochs over `437,928` leak-free COCONUT 2.0 natural products; `val_loss = 0.16112`, `model_health.py PASS`), `0.0 CU` local 16-core CPU Phase-0 evaluation (`1,989.5s`, `440` target-mode runs × `256` samples/mol = `112,640` SELFIES generations), **`0` CASMI files read**, zero writes to `main/build/`, `pipeline/config.py` untouched.
- **Licence & Provenance:** 100% original pure-PyTorch + RDKit code under [`pipeline/denovo/`](../../denovo/) (zero `transformers`, zero `safetensors`, zero code copied/read from unlicensed `github.com/OpenDFM/MS-BART`). Pure-Python `selfies-2.2.0-py3-none-any.whl` (`Apache-2.0`) staged in worktree `build/msbart/wheels/`.

---

## 1. Pre-Registered Prediction vs Measured Outcome

- **Pre-registered prediction:** Oracle FP `>= 10 / 36`, Noisy FP (`T ~ 0.60`) `4–6 / 36` (`11–17%`).
- **Go/No-Go Gate for `W13-D2`:** `GO` if noisy-FP (`T ~ 0.60`) recovers `>= 4 / 36` unseen targets in `Top-80` OR `>= 2 / 14` hard timsTOF misses; `STOP` if `< 3 / 36`.
- **Measured Outcome (`phase0_eval.json`, `msbart_w13b.pt` SHA `d2afe948…`, `model_health.py PASS`):**

| Evaluation Mode (`N = 256` samples/mol, `Top-80` exact `IK14`) | Mean Input `binT` | `unseen_36` Hits | `unseen_36` Valid / Exact Rate | `unseen_36` Mean Unique Exact | `unseen_36` Mean Best `Tanimoto` | `hard_timstof_14` Hits | `hard_timstof_14` Mean Best `Tanimoto` |
|---|---:|---:|---|---:|---:|---:|---:|
| **Clean Oracle FP (`T = 1.0`)** | `1.0000` | **`1 / 36` (`2.78%`)** | `99.3%` / `2.8%` | `0.0` | `0.0278` | **`0 / 14` (`0.00%`)** | `0.0161` |
| **Noisy Binary (`T ~ 0.60`, 3 seeds mean)** | `0.6015` | **`1.67 / 36` (`4.63%`)** | `99.4%` / `3.2%` | `0.3` | `0.0648` | **`0.0 / 14` (`0.00%`)** | `0.0156` |
| **Noisy Continuous Beta (`T ~ 0.60`, 3 seeds mean)** | `0.6015` | **`1.33 / 36` (`3.70%`)** | `99.3%` / `2.9%` | `0.1` | `0.0450` | **`0.0 / 14` (`0.00%`)** | `0.0183` |
| **Real `PG-03` `real_pg03_prob` (`[:4096]`)** | `0.2228` | **`0 / 36` (`0.00%`)** | `99.1%` / `1.1%` | `0.4` | `0.0264` | **`0 / 14` (`0.00%`)** | `0.0197` |
| **Real `PG-03` `real_pg03_tau35` (`p >= 0.35`)** | `0.2504` | **`0 / 36` (`0.00%`)** | `99.1%` / `0.3%` | `0.5` | `0.0299` | **`0 / 14` (`0.00%`)** | `0.0254` |
| **Real `PG-03` `real_pg03_tau50` (`p >= 0.50`)** | `0.2228` | **`0 / 36` (`0.00%`)** | `99.1%` / `2.1%` | `0.9` | `0.0400` | **`0 / 14` (`0.00%`)** | `0.0139` |

- **Exact hits recovered (all at `Rank #1` on small `12–16` heavy-atom `public_natural_products`):**
  - `ev-79b55f30a1d81e7a` (`C10H10O2`, Rank #1 across oracle + all 6 noisy seeds),
  - `ev-adc2d6353035d601` (`C14H12O2`, Rank #1 in `noisy_bin_s101`, `noisy_cont_s101`, `noisy_bin_s102`).
  - Zero hits across all `14` hard timsTOF misses and zero hits across all `3` real `PG-03` posterior modes.

---

## 2. Diagnosis & Model Health (`msbart_w13b.record.json`)

- **Model Health (`pipeline/model_health.py`: `PASS`):** All 4 trainable modules adapted strongly (`fp_adapter = 0.8155`, `model.decoder = 0.6415`, `model.encoder = 0.6137`, `model.shared = 1.8276`; `min_rel_l2 = 0.6137 >= 0.01`; zero NaN/Inf; all conditioning/embedding norms healthy; `val_loss = 0.16112`).
- **Why it failed the Phase-0 gate:**
  1. **Exact-H / RDBE bottleneck on complex natural products:** While `HeavyAtomBudgetLogitsProcessor` + SELFIES achieves `99.1–99.5%` RDKit validity, satisfying exact `(H, RDBE)` simultaneously on `20–68` heavy-atom polycyclic natural products drops exact-formula yield to `2.8–3.7%` (only small `12–16` heavy-atom targets hit at Rank #1).
  2. **Severe Stage-1 FP quality gap on `not_generated` misses:** Real `PG-03` Morgan-4096 posteriors achieve only `binT = 0.22–0.25` on the `36` unseen and `14` hard timsTOF `not_generated` targets (far below `0.60`), yielding **`0 / 36`** and **`0 / 14`** exact recovery even when the decoder receives continuous probabilities or optimal `tau = 0.35 / 0.50` thresholds.
  3. **Training data verified zero-leakage:** `coconut_leakfree_finetune.parquet` (`446,959` unique `IK14`, `0` banned leaks, `0` target leaks, `0` OOV tokens across `targets_44`).

---

## 3. Proposed `pipeline/docs/graveyard.jsonl` Entry (for Integrator)

```json
{"id": "w13b-msbart-denovo-05dec", "date": "2026-12-05", "track": "track2", "branch": "exp-w13b-msbart-killtest", "verdict": "DROP", "reason": "Phase-0 kill-test STOP (2.08 CU L4 4-epoch train on 437,928 leak-free COCONUT 2.0 mols, val_loss=0.1611, model_health PASS; 0.0 CU local CPU eval across 44 targets x 10 modes x 256 samples, 0 CASMI reads). Exact IK14 recovery in Top-80 missed the >=4/36 noisy-FP or >=2/14 hard-timsTOF gate: Oracle FP 1/36 (2.78%) unseen / 0/14 hard timsTOF; synthetic noisy T~0.60 1.67/36 binary & 1.33/36 continuous / 0/14 hard timsTOF (only small C10H10O2 and C14H12O2 hit at Rank #1); real PG-03 FP posteriors (mean binT 0.22-0.25 on not_generated targets) recovered 0/36 and 0/14 across prob, tau=0.35, and tau=0.50. Heavy-atom SELFIES masking reached 99.3% validity but only 2.8-3.7% exact-(H,RDBE) rate on complex NPs. Stops Path A W13-D2 cleanly.", "record": "pipeline/results/track2_w13b_msbart_killtest/phase0_eval.json"}
```
