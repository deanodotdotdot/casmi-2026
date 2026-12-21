# Wave 14-1 T12 (`E15`): MCS-Masked Non-Core Atom-to-Peak MaxSim & Reliability-Weighted `FP5286` Diff Judge

**Verdict: `DROP`** (`0.0` GPU CU, `0` CASMI reads, `0` `external_check` rows, `0` `boardsim_ac sealed_1_3` reads, `strip_stereo = False` enforced, exact `0%` prior shrinkage `stdR == 1.000000` with `max_abs_std_ratio_err = 0.00e+00`, `weight >= 0`).

## Executive Summary

Masking out the conserved `rdFMCS` core in frozen `FLARE v2` and `W13-C1 H2` Atom-to-Peak MaxSim and weighting unique `FP5286` bit differences by exact held-out bit PR-AUC (`r_bits`) fails to improve close-isomer ranking over the shipped `wave_d_s4_t1a_v2_t1c + W13-C1 (w=0.015, h1_frac=0.25)` stack:

1. **Kill-Test 1 (Beaten Rank-2/3 close-isomer pairwise win-rate, threshold `> 52.5%`):** On `dev_0_4` (`n=408` pairs / `334` mols), `rel_fp5286_diff_ll` reaches `54.04%` (`> 52.5%`, triggering strict 5-fold nested OOF), while `ALL 3-ch` (`51.47%` `dev_0_4`, `42.31%` `np_0_4`, `44.14%` `np_cho`, `35.71%` `enveda_0_4`) and `MCS 2-ch` (`45.71%` `dev_0_4`, `43.85%` `np_0_4`, `45.05%` `np_cho`, `42.86%` `enveda_0_4`) fall below `52.5%` on every slice. Individual MCS non-core channels are below `50%` on `dev_0_4` (`FLARE v2` non-core `43.01%`, `W13-C1 H2` non-core `48.16%`) and `np_0_4` (`46.92%`, `48.46%`), with small-slice exceptions on `np_cho` (`W13-C1 H2` non-core `53.15%`, `n=111`) and `enveda_0_4` (`FLARE v2` non-core `71.43%`, `n=14`, while `H2` non-core is `21.43%`). Across all `5,163` Top-5 true-vs-rival close pairs, standalone accuracy is `62.58%` (`FLARE v2` non-core), `65.64%` (`W13-C1 H2` non-core), `59.97%` (`FP5286` rel-diff), and `69.53%` (`ALL 3-ch`) (for context, `T05` reported `80.5%`/`80.6%` full-molecule accuracy on the broader `20,961`-pair full-shortlist close-isomer set).
2. **Kill-Test 2 (5-seed Query-Spectrum Permutation Control, threshold `<= +0.0002`):** **PASS** (zero static topology shortcut): mean MRR@25 delta across 5 seeds (`101, 202, 303, 404, 505`, `w = 0.05`) is `np_cho = -0.003660`, `np_0_4 = -0.002760`, `enveda_0_4 = -0.003800`, `dev_0_4 = -0.000320` for exact held-out `rel_fp5286_diff_ll` (`<= +0.0002`; initial 3-channel control also passed at `np_cho = -0.001920`, `np_0_4 = -0.001500`, `enveda_0_4 = -0.003500`, `dev_0_4 = +0.000160`).
3. **Strict 5-fold nested OOF on `dev04_cube` (`vs wave_d_s4_t1a_v2_t1c + W13-C1`):** Selected **`weight = 0.0` on 4/5 folds** (folds `0, 1, 2, 4`) and `h2_fp_eq w=0.01` on fold `3` (`train_np_noref_gain = +0.000017`), yielding **`+0.000000 [0.0, 0.0]`** on `np_cho`, `np_0_4`, `enveda_0_4`, `timsbench`, and `dev_pubchem_only` across all 3 modes (`noref`/`twins`/`nolib`), and `0.0000 [-0.0001, +0.0001]` on `dev_0_4 noref`. **9/9 fixed-weight sensitivity ablations** (`all3_eq`, `mcs2_eq`, `fp_only` at `w in {0.01, 0.03, 0.05}`) are negative on `np_cho` (`-0.0002` to `-0.0024`) and `np_0_4` (`-0.0001` to `-0.0022`) and negative or zero on `enveda_0_4` (`+0.0000` to `-0.0089`) and `timsbench` (`+0.0000` to `-0.0098`).
4. **Runtime wall:** Top-5 close-isomer gating (`Tanimoto >= 0.50`, same formula) triggers on `2,804 / 3,358` (`83.5%`) dev04 molecules (`12,424` pairs). `rdFMCS.FindMCS(timeout=1, ringMatchesRingOnly=True)` + scoring takes `2,013.05 s` (`599.48 ms/mol`), projecting to **`240.03 s` across 400 molecules** (480× slower than the `< 0.5 s` target).

Because the method yields zero OOF lift (`+0.000000` on all NP/Enveda/TIMS Bench slices), degrades every fixed-weight ablation on NP, and exceeds the runtime budget by 480×, we stopped cleanly before reading `boardsim_ac sealed_1_3` or any external CASMI set and archive as **`DROP`**.

---

## 1. Exact Held-Out `r_bits` Provenance & Model Parity

- **Exact held-out `r_bits` (`5,286` OOF bit PR-AUCs):** Computed strictly on the exact `512` held-out validation molecules (`3,061` real spectra, `seed = 20261204`) matching `pipeline/subformula_ranker/data.py:345-406` bit-for-bit (filtering unsimulable and banned molecules via `filter_simulable_smiles` + `build_w13c1_banned_ik14s()` BEFORE `np.unique(real_mid)` and inside `HardNegativeIndex`). Explicitly verified **`0` overlap** with `dev04_cube`, `collect_banned_keys()`, and `legacy-pipeline/benchmark/frozen/final_slice_t1.txt`, and **`0` CASMI files read**. Active bits (`r_bits > 0`): `4,364 / 5,286` (mean `0.216895`, median `0.116352`).
- **Exact parity:** `FLARE v2` full-molecule score parity against `dev04_cube/channels/flare_v1_v2.parquet` (`flare_v2_score_fe`, `n = 250` checked rows): `max|err| = 2.01e-05`. `W13-C1` Head 1 dot product `fp @ logit` differs from `h1_bce` solely by the per-query BCE constant `-sum(log(1 + exp(logit)))`, which cancels identically in `((fp_a - fp_b) * r_bits) @ logit_H1(q)`.

---

## 2. Kill-Test 1: Beaten Rank-2/3 Close-Isomer Pairwise Win-Rate

Pairs where the true answer sits at Rank 2 or Rank 3 (`pos_b in {1, 2}`) behind a same-formula `Tanimoto >= 0.50` rival at Rank 1 or Rank 2 under `wave_d_s4_t1a_v2_t1c + W13-C1 (0.015/0.25)`:

| Slice | Pairs (Mols) | `FLARE v2` non-core | `W13-C1 H2` non-core | `FP5286` rel-diff | `MCS 2-ch` | `ALL 3-ch` |
|---|---:|---:|---:|---:|---:|---:|
| `dev_0_4` | 408 (334) | 43.01% | 48.16% | 54.04% | 45.71% | 51.47% |
| `np_0_4` | 130 (110) | 46.92% | 48.46% | 42.31% | 43.85% | 42.31% |
| `np_cho` | 111 (95) | 46.85% | 53.15% | 46.85% | 45.05% | 44.14% |
| `enveda_0_4` | 14 (13) | 71.43% | 21.43% | 28.57% | 42.86% | 35.71% |
| *Diag: ALL Top-5 true-vs-rival* | *5,163* | *62.58%* | *65.64%* | *59.97%* | — | *69.53%* |

---

## 3. Kill-Test 2: 5-Seed Query-Spectrum Permutation Control (`w = 0.05`)

Permuting query spectra across triggered molecules within each dataset while keeping candidate structures and MCS non-core masks fixed:

### Exact held-out `rel_fp5286_diff_ll` (`w = 0.05`)

| Seed | `np_cho` (`noref`) | `np_0_4` (`noref`) | `enveda_0_4` (`noref`) | `dev_0_4` (`noref`) |
|---:|---:|---:|---:|---:|
| `101` | -0.004200 | -0.002900 | -0.002500 | +0.000100 |
| `202` | -0.003500 | -0.002600 | -0.002500 | +0.000000 |
| `303` | -0.004200 | -0.003300 | -0.005500 | -0.000700 |
| `404` | -0.002600 | -0.002300 | -0.005500 | -0.000800 |
| `505` | -0.003800 | -0.002700 | -0.003000 | -0.000200 |
| **Mean** | **-0.003660** | **-0.002760** | **-0.003800** | **-0.000320** |

### Full 3-channel (`ALL 3-ch`, `w = 0.05`)

| Seed | `np_cho` (`noref`) | `np_0_4` (`noref`) | `enveda_0_4` (`noref`) | `dev_0_4` (`noref`) |
|---:|---:|---:|---:|---:|
| `101` | -0.002800 | -0.002300 | -0.005000 | +0.000300 |
| `202` | -0.003600 | -0.002500 | -0.006000 | -0.000200 |
| `303` | -0.000900 | +0.000000 | +0.000700 | +0.000500 |
| `404` | -0.001500 | -0.002200 | -0.008200 | -0.000300 |
| `505` | -0.000800 | -0.000500 | +0.001000 | +0.000500 |
| **Mean** | **-0.001920** | **-0.001500** | **-0.003500** | **+0.000160** |

---

## 4. Strict 5-Fold Nested OOF & Fixed-Weight Sensitivity Ablations (`dev04_cube`, `noref`)

Strict 5-fold nested OOF over `{all3_eq, mcs2_eq, flare_only, h2_only, fp_only, h2_fp_eq} x {0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08}` on `np_0_4` folds `0–4` selected **`weight = 0.0` on 4/5 folds** (`0, 1, 2, 4`) and `h2_fp_eq w=0.01` on fold `3` (`train_np_noref_gain = +0.000017`). Fixed-weight sensitivity ablations (all exact `stdR = 1.00000000`, `max_abs_std_ratio_err = 0.00e+00`):

| Config | `np_cho` | `np_0_4` | `enveda_0_4` | `timsbench` | `dev_0_4` |
|---|---:|---:|---:|---:|---:|
| `5-fold nested OOF (4/5 w=0.0)` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` |
| `all3_eq w=0.01` | `-0.000200` | `-0.000100` | `+0.000000` | `+0.000000` | `+0.000000` |
| `all3_eq w=0.03` | `-0.001200` | `-0.001300` | `-0.006000` | `+0.000000` | `-0.000300` |
| `all3_eq w=0.05` | `-0.002400` | `-0.002200` | `-0.006000` | `-0.009800` | `-0.000300` |
| `mcs2_eq w=0.01` | `-0.001100` | `-0.000800` | `+0.000000` | `-0.009800` | `-0.000100` |
| `mcs2_eq w=0.03` | `-0.001300` | `-0.000900` | `+0.000000` | `-0.009800` | `-0.000100` |
| `mcs2_eq w=0.05` | `-0.002100` | `-0.002000` | `-0.003000` | `-0.009800` | `-0.000400` |
| `fp_only w=0.01` | `-0.000400` | `-0.000300` | `-0.003000` | `+0.000000` | `+0.000100` |
| `fp_only w=0.03` | `-0.001000` | `-0.001000` | `-0.005000` | `+0.000000` | `-0.000200` |
| `fp_only w=0.05` | `-0.001500` | `-0.002000` | `-0.008900` | `+0.000000` | `-0.000600` |

---

## 5. Proposed `graveyard.jsonl` Line (for Integrator)

```json
{"id": "w14-t12-mcs-diff-judge-05dec", "date": "2026-12-05", "track": "track3", "idea": "Wave 14-1 T12 (E15): MCS-masked non-core Atom-to-Peak MaxSim over frozen FLARE v2 + W13-C1 H2 and exact held-out PR-AUC-weighted FP5286 diff judge on Top-5 same-formula close isomers (Tanimoto >= 0.50)", "verdict": "DROP", "evidence": "0-CU CPU-only on 3,358 dev04 mols (excl external_check, 0 CASMI, 0 sealed_1_3 reads, FLARE v2 parity max|err|=2.01e-5, strip_stereo=False, exact stdR=1.00000000, exact held-out 512-mol val r_bits with 4,364/5,286 active bits mean 0.216895 median 0.116352 and 0 leaks, 5-seed spectrum-perm control PASS at np_cho -0.00366 / dev_0_4 -0.00032 for FP and np_cho -0.00192 / dev_0_4 +0.00016 for 3-ch): on beaten Rank-2/3 close-isomer pairs (n=408 dev_0_4 / 130 np_0_4 / 111 np_cho / 14 enveda_0_4), MCS_2ch scored 45.71% dev / 43.85% np (FLARE_nc 43.01% dev / 46.92% np; H2_nc 48.16% dev / 48.46% np / 53.15% np_cho), FP5286_rel 54.04% dev / 42.31% np, ALL_3ch 51.47% dev / 42.31% np / 35.71% enveda; strict 5-fold nested OOF selected w=0.0 on 4/5 folds (fold 3 h2_fp_eq w=0.01) yielding +0.000000 on np_cho/np_0_4/enveda_0_4/timsbench/dev_pubchem_only across all 3 modes; 9/9 fixed-weight ablations were negative on np_cho (-0.0002..-0.0024) and np_0_4 (-0.0001..-0.0022); rdFMCS across 12,424 pairs took 2,013.05s (599.48 ms/mol -> 240.03s projected / 400 mols vs <0.5s target)", "why_failed": "Frozen FLARE v2 and W13-C1 H2 atom tokens are trained for full-molecule bidirectional MaxSim where core atoms anchor fragment-to-scaffold alignment; post-hoc masking to non-core MCS atoms or reweighting FP5286 bit diffs by held-out bit PR-AUC adds no orthogonal OOF signal beyond shipped W13-C1 + FLARE v2 and incurs 480x over-budget rdFMCS runtime", "rule": "Do not apply zero-training post-hoc MCS non-core atom masking over frozen FLARE v2 or W13-C1 H2 atom tokens or PR-AUC-reweighted FP5286 diffs for Top-5 reranking; close-isomer improvements require contrastive retraining on hard positional edits rather than post-hoc atom subsetting", "ref": "pipeline/results/w14_t12_mcs_diff_judge/README.md"}
```

## Artifacts

- [`run_t12_mcs_diff_judge.py`](run_t12_mcs_diff_judge.py): Full 0-CU CPU runner (exact held-out `r_bits`, FLARE v2 + W13-C1 encoding, parity check, `rdFMCS` non-core scoring, kill-test, 5-seed spectrum-permutation control, 5-fold nested OOF).
- [`refresh_heldout_rbits.py`](refresh_heldout_rbits.py): Fast exact held-out `r_bits` refresh script matching `pipeline/subformula_ranker/data.py:345-406` bit-for-bit.
- [`finalize_t12_report.py`](finalize_t12_report.py): Fast finalizer computing OOF + fixed-weight sensitivity ablations from cached `12,424` pairs.
- [`killtest_and_oof_report.json`](killtest_and_oof_report.json): Full machine-readable report.
- [`summary.json`](summary.json): `experiment_summary/v1` registry record (`verdict: "DROP"`).
