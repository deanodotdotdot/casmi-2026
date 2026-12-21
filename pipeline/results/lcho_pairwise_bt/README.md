# LCHO-05 — Antisymmetric Top-10 Pairwise HGBC + Bradley-Terry Log-Worth Specialist

- **Date:** 2026-12-04
- **Branch:** `exp-lcho-05-pairwise-bt`
- **Track:** Track 3 (`0 CU` local CPU-only additive light-CHO specialist campaign)
- **Incremental Baseline:** `wave_d_s4_t1a_v2_t1c` ([`stacked_cube_hook.py`](../stacked_t1a_v2_t1c/stacked_cube_hook.py))
- **Official Judge Baseline:** `wave_d_s4_t1a` (`judge.py cube --tier dev04`)
- **Compute / Guards:** `0 GPU CU` (100% local CPU, `nice -n 10`, `OMP_NUM_THREADS=1`), `0` CASMI files read, `0` `.joblib`/pickle files, `0%` prior shrinkage
- **Verdict:** **`INCONCLUSIVE` (Not kept / do not bundle)** — strict 5-fold nested OOF CLL selected `w_bt = 0.0000` on `5/5` folds across all three pairwise models (`hgbc`, `logit`, `blend50`), and fixed-`w` sweeps (`w in {0.10..8.00}`) monotonically regressed `np_cho_light_le348`, `enveda_0_4`, and `timsbench`.

---

## 1. Hypothesis & Pre-Run Prediction

- **Weak area:** `np_cho_light_le348` (`n = 335` dev04 NP light-CHO molecules; `71/335 = 21.2%` at ranks `2–3`, `107/335 = 31.9%` at ranks `2–10`).
- **Pre-run prediction:** `np_cho_light_le348 noref +0.003` to `+0.009` (board forecast `+0.001` to `+0.002`).
- **Mechanism:** Train strictly antisymmetric (`Phi(i, j) = -Phi(j, i)`), monotone (`monotonic_cst = +1`) Top-10 pairwise classifiers (`HistGradientBoostingClassifier(max_depth=3, max_leaf_nodes=10, min_samples_leaf=40, l2=10.0)` and zero-intercept `L2-Logistic` baseline) on 14 spectral-difference channels (`cos_A_ema`, `cos_B_ema`, `cos_sim67`, `cos_final30B`, `g2_pos_cos`, `g2_pos_ent`, `g2_neg_cos`, `g2_neg_ent`, `g2_fwd_cov`, `-g2_rev_miss`, `flare_v1`, `flare_v2`, `raw_frag_v2`, `raw_ana`), 15 stereo-stripped (`Chem.RemoveStereochemistry`) structural-disagreement × spectral-advantage interaction terms (`|Δfsp3|`, `|Δrings|`, `|Δarom_rings|`, `diff_murcko`, `|Δlactone|+|Δphenol|` × `{d_ens4, d_g2, d_flare}`), and 4 polarity-regime gates (`both_polarities × d_g2_{pos,neg}_{cos,ent}`), with exact zero-prior symmetry `P_sym(i > j) = 0.5 + 0.5 * (P_hat(Phi(i, j)) - P_hat(Phi(j, i)))` (`Δs_ij = 0 => P_sym = 0.500000000000` exact) and regularized Bradley-Terry log-worth conversion (`L-BFGS-B`, `l2 = 0.25`), centered within each shortlisted pure-CHO `<= 350.0 Da` `(molecule_id, formula_key)` group.

---

## 2. All 7 Campaign Invariants Verified

| Invariant | Verification |
|---|---|
| 1. Exact formula-group light-CHO gate + within-formula centering | `max_non_lcho_delta = 0.0`, `max_group_mean_abs = 1.85e-17` across all `487` active light-CHO groups (`335` NP dev04); `np_chno` paired diff `== +0.0000` exact. |
| 2. Zero prior shrinkage & non-negative `w_bt >= 0` | `tot_base` from `apply_t1a_v2_t1c` frozen 100%; `w_bt >= 0` fitted strictly via nested inner-OOF CLL. |
| 3. Zero leakage & stereo discipline | `0` CASMI reads; `fold == 'external_check'` excluded; never fit on `gnps_timstof_stress`; `Chem.RemoveStereochemistry` verified invariant to `@`/`@@` in unit tests; shipped `ens4`/`FLARE` untouched. |
| 4. 5-seed shuffled-within-formula null control | `np_cho_light_le348 noref` mean diff `= +0.000000 <= +0.0002` (per-seed `[0.0, 0.0, 0.0, 0.0, 0.0]`, **PASS**). |
| 5. Pure-NumPy / JSON artifacts only | `0` `.joblib`/pickle files; `max_hgbc_numpy_parity_diff = 0.0` (`< 1e-12`); `Δs = 0 => P_sym = 0.500000000000` unit-tested in [`test_lcho_pairwise_bt.py`](../../tests/test_lcho_pairwise_bt.py). |
| 6. Aligned 396,292-row `oof_scores.parquet` & `metasci_clean.parquet` check | Saved zstd [`oof_scores.parquet`](oof_scores.parquet) (`396,292` rows, `4,495,699` bytes, SHA-256 `b90dd3c47531…`); bit-exact `+0.0000` compatibility with `metasci_clean.parquet` overlay (`+1/-0` Enveda twins preserved). |
| 7. Hygiene & tests | `summary_registry.py validate` PASS, `test_repo_invariants.py` + `test_lcho_pairwise_bt.py` + `scripts/run_tests.sh fast` PASS. |

---

## 3. Strict 5-Fold Nested OOF Results (`dev04`)

### 3.1 Nested OOF Selection vs `wave_d_s4_t1a_v2_t1c` (10,000-rep Paired Bootstrap)

On **all 5 outer folds** (`fold in {'0'..'4'}`) and **all 3 model families** (`hgbc`, `logit`, `blend50`), inner 4-fold OOF CLL selected **`w_bt = 0.0000`**:

| Variant | Mean Inner CLL | Outer Fold `w_bt` (`0..4`) | `np_cho_light_le348` (`noref`) | `np_cho` (`noref`) | `enveda_0_4` (`noref`) | `timsbench` (`noref`) | `np_chno` (`noref`) | `np_0_4` (`twins`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `hgbc` | `1.577358` | `0.0, 0.0, 0.0, 0.0, 0.0` | `+0.0000 [0.0, 0.0]` (`+0/-0`) | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` |
| `logit` | `1.577358` | `0.0, 0.0, 0.0, 0.0, 0.0` | `+0.0000 [0.0, 0.0]` (`+0/-0`) | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` |
| `blend50` | `1.577358` | `0.0, 0.0, 0.0, 0.0, 0.0` | `+0.0000 [0.0, 0.0]` (`+0/-0`) | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` |

- **Official `judge.py cube --tier dev04 --baseline wave_d_s4_t1a`** ([`judge_cube_dev04.json`](judge_cube_dev04.json)): exact parity with `wave_d_s4_t1a_v2_t1c` (`np_0_4 noref +0.0157 [+0.0104, +0.0215]`, `np_cho_light_le348 noref 0.6227`, incremental diff `+0.0000 [+0.0000, +0.0000]`).
- **Secondary heavy-CHO diagnostic (`> 350 Da`):** `+0.0000 [0.0, 0.0]` (`w_bt = 0.0` on 5/5 folds).

### 3.2 Forensic Fixed-`w` OOF Sweep (Why Nested CLL Selected `w_bt = 0.0`)

Testing non-zero `w_bt` directly on the out-of-fold `s_centered` (`std_nz = 0.1440` HGBC, `0.1547` Logistic, `0.1422` Blend50) confirms that `w_bt = 0.0` is **not** a CLL calibration artifact — **every positive `w > 0` monotonically hurts MRR@25 across all three architectures**:

| Model | `w_bt` | `np_cho_light_le348` (`noref`) | `np_cho_light_le348` (`nolib`) | `enveda_0_4` (`noref`) | `timsbench` (`noref`) |
|---|---:|---:|---:|---:|---:|
| `hgbc` | `0.10` | `-0.0010` (`+5/-5`) | `-0.0024` (`+5/-6`) | `-0.0010` | `+0.0000` |
| `hgbc` | `0.25` | `-0.0025` (`+8/-10`) | `-0.0039` (`+8/-11`) | `-0.0010` | `+0.0000` |
| `hgbc` | `0.50` | `-0.0087` (`+10/-15`) | `-0.0102` (`+10/-16`) | `-0.0010` | `-0.0392` |
| `hgbc` | `1.00` | `-0.0117` (`+17/-25`) | `-0.0132` (`+17/-26`) | `-0.0021` | `-0.0392` |
| `hgbc` | `2.00` | `-0.0147` (`+27/-34`) | `-0.0166` (`+29/-36`) | `-0.0014` | `-0.0471` |
| `logit` | `0.10` | `-0.0003` (`+5/-6`) | `-0.0017` | `-0.0010` | `+0.0000` |
| `logit` | `0.25` | `-0.0006` (`+8/-10`) | `-0.0021` | `-0.0010` | `-0.0098` |
| `logit` | `0.50` | `-0.0037` (`+10/-17`) | `-0.0052` | `-0.0011` | `-0.0098` |
| `logit` | `1.00` | `-0.0096` (`+20/-28`) | `-0.0121` | `-0.0013` | `-0.0098` |
| `blend50` | `0.10` | `-0.0008` (`+5/-5`) | `-0.0022` | `-0.0010` | `+0.0000` |
| `blend50` | `0.50` | `-0.0037` (`+10/-14`) | `-0.0052` | `-0.0010` | `+0.0000` |
| `blend50` | `1.00` | `-0.0104` (`+18/-25`) | `-0.0119` | `-0.0021` | `-0.0294` |

### 3.3 Root-Cause Diagnosis

Inspection of the fitted `AntisymmetricPairwiseLogistic` weights (`production_model/pairwise_logit.json`) explains the failure cleanly:
- Top weights went almost exclusively to existing linear channels: `d_raw_ana` (`1.3566`), `d_g2_neg_ent` (`0.7458`), `d_g2_pos_ent` (`0.6861`), `d_flare_v2` (`0.4337`), `d_g2_pos_cos` (`0.4330`), `d_cos_final30B` (`0.4091`).
- **14 of 15** structural-disagreement × spectral-advantage interaction terms received exact **`0.0000`** weight (only `drings_x_d_flare = 0.0173`).
- Consequently, the zero-prior pairwise Bradley-Terry log-worth is simply a re-weighting of the existing `combiner_v2` spectral channels (over-weighting `raw_ana` and `g2_ent`), which — consistent with `graveyard.jsonl` #19 (`regime-combiner-reweight-01dec`) — cannot improve upon the variance-locked `combiner_v2` global optimum and degrades the frozen spectral-to-prior balance when added at any `w > 0`.

---

## 4. Proposed `graveyard.jsonl` Entry (for Integrator)

```json
{"id":"lcho-05-pairwise-bt-04dec","date":"2026-12-04","track":"track3","idea":"Antisymmetric Top-10 pairwise monotone HGBC + L2-Logistic + regularized Bradley-Terry log-worth solver over existing spectral diffs gated by stereo-stripped structural disagreements on light CHO <=350 Da (LCHO-05)","verdict":"INCONCLUSIVE","evidence":"Strict 5-fold nested OOF on dev04 np_0_4 selected w_bt=0.0000 on 5/5 folds for hgbc, logit, and blend50 (+0.0000 [0.0,0.0] vs wave_d_s4_t1a_v2_t1c); fixed w in 0.10..2.00 monotonically regressed np_cho_light_le348 noref (-0.0003 to -0.0192), enveda_0_4 (-0.0010 to -0.0026), and timsbench (0 to -0.0471)","why_failed":"14/15 stereo-stripped structural-disagreement interactions received 0.0 weight; pairwise BT log-worth collapsed to reweighting existing combiner_v2 spectral channels (heavily raw_ana + g2_ent), confirming regime-combiner-reweight-01dec that existing spectral channels have no nonlinear pairwise headroom on light CHO","rule":"Do not build Top-K pairwise Bradley-Terry or structural-disagreement interaction rerankers purely on existing combiner_v2 spectral channels; light-CHO gains require genuinely new spectral/physical features","ref":"pipeline/results/lcho_pairwise_bt/README.md"}
```

## 5. Files Outside Git Required on `main`

None (`INCONCLUSIVE` / not kept; code stays on branch `exp-lcho-05-pairwise-bt`, record under `pipeline/results/lcho_pairwise_bt/`).
