# Wave 2-E: Anti-Memorization Differential Listwise Cross-Candidate Set-Transformer (`exp-w2-diff-reranker`)

- **Branch:** `exp-w2-diff-reranker`
- **Track:** Track 3 (CHO isomer ordering, Deep Research Idea #12)
- **Baseline:** Frozen `wave_d_s4_t1a` on `dev04_cube` (`np_0_4 noref = 0.7025`, `np_cho = 0.6322`, `np_chno = 0.8692`, `enveda_0_4 = 0.8353`, `timsbench = 0.9118`, `dev_pubchem_only = 0.7009`)
- **Verdict:** **NOT KEPT / `DROP`** on official [`judge_cube_dev04.json`](judge_cube_dev04.json) (`noref np_0_4 = -0.0022 [-0.0053, +0.0005]`, `np_cho = -0.0030 [-0.0073, +0.0010]`, `np_chno = -0.0007 [-0.0020, +0.0000]`, `enveda_0_4 = -0.0035 [-0.0099, +0.0000]`, `timsbench = +0.0000`, `dev_pubchem_only = +0.0000`).

## 1. Architecture, Packs & Colab GPU Training

- **Model (`pipeline/isomer_rank/diff_reranker.py`):** Compact 2D Axial Set-Transformer (`DiffRerankerNet`, **1,131,140 parameters**, `d_model=128`, `n_heads=4`, `4` axial row+col layers + `2` candidate layers, `K=25`, `M=48`). Strictly zero candidate SMILES/InChIKey/Morgan FP/DB prior inputs; 16 aligned differential peak features + 10 zero-identity candidate spectral summaries; residual anchor `score = base_sp + alpha * delta` (`alpha = softplus(raw_alpha) >= 0`, ML/DL Gate #5).
- **Zero-Leakage Dual-Polarity GLACIER v2 Packs ([`leakage_audit.json`](leakage_audit.json)):** Built with 100% production `GLACIER v2` (`s3_arm3_v2.pt` pos + `s3_neg_v2.pt` neg) and hard-rival mining (`7,934` train shortlists: `7,427` GLACIER v2 cross-energy regioisomers + `507` real dual-polarity; `264` strictly unseen real val shortlists: `146` CHO + `118` CHNO; `0` leaks across all 5 checks, `0` empty-peak rows, `0` dead features, `casmi_files_read = 0`).
- **Colab GPU Run (`diff-reranker-1`, T4, `rc=0`, VM stopped) & Health Gates ([`diff_reranker_best.record.json`](diff_reranker_best.record.json)):**
  - Checkpoint: `build/track3_diff_reranker/colab_run/diff_reranker_best.pt` (`4,565,707` bytes, SHA-256 `5536e3420ad4fe09cce35e0845b4891c7a9baf5a58e6da426d21dddb2a573e19`).
  - **All ML/DL Health Gates PASSED (`health.passed = true`):** all core modules moved `8.2%–221.6%` (`rel_l2 >= 0.01`), `alpha = 0.0580 >= 0` (well within `[0, 5.0]`), `logit_scale = 11.10` (well within `[0.5, 40.0]`), all tensors finite.
  - **Unseen Real Validation (`val_pack.npz`, 264 mols, best epoch 5):** `val_mrr25 = 0.8152` vs `base_mrr25 = 0.8144` (`+0.0008`), `val_cho = 0.6911` vs `0.6920` (`-0.0010`), `val_chno = 0.9688` vs `0.9659` (`+0.0029`).
  - **Blind-Twin Anti-Memorization Control:** `best_blind_twin val_mrr25 = 0.5548`, `main_in_twin_mode val_mrr25 = 0.3862` (vs `random = 0.1675` and `main = 0.8152`), showing the model uses the query strongly (`+0.429` over twin mode) while cross-candidate simulated-peak distribution stats still carry residual non-query richness signal on `val_pack`.

## 2. Official `judge.py cube --tier dev04` Results vs `wave_d_s4_t1a`

Evaluated across all `1,028` comparable `np_0_4` molecules (`17,495` pos + `13,756` neg GLACIER v2 top-25 SMILES, strict 5-fold OOF `w >= 0` selecting `w = {0: 0.02, 1: 0.0, 2: 0.05, 3: 0.0, 4: 0.0}`, exact `0.0%` spectral-to-prior shrinkage on all 5 folds, full `feature_parity_report.json` `max_abs_mean_z_shift = 1.453`):

| Slice (N) | `noref` Diff (95% CI) | `twins` Diff (95% CI) | `nolib` Diff (95% CI) |
|---|---|---|---|
| **`np_0_4` (1,029)** | **`-0.0022 [-0.0053, +0.0005]`** (`+7/-17`) | `-0.0017 [-0.0046, +0.0009]` | `-0.0022 [-0.0055, +0.0009]` |
| **`np_cho` (717)** | **`-0.0030 [-0.0073, +0.0010]`** (`+7/-15`) | `-0.0022 [-0.0063, +0.0015]` | `-0.0028 [-0.0076, +0.0015]` |
| `np_chno` (277) | `-0.0007 [-0.0020, +0.0000]` (`+0/-2`) | `-0.0006 [-0.0018, +0.0000]` | `-0.0007 [-0.0020, +0.0000]` |
| **`enveda_0_4` (168)** | **`-0.0035 [-0.0099, +0.0000]`** (`+0/-2`) | `+0.0000 [+0.0000, +0.0000]` | `-0.0040 [-0.0119, +0.0000]` |
| `timsbench` (17) | `+0.0000 [+0.0000, +0.0000]` (`+0/-0`) | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` |
| `dev_pubchem_only` (501) | `+0.0000 [+0.0000, +0.0000]` (`+0/-0`) | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` |
| `np_both_polarities` (511) | `-0.0010 [-0.0056, +0.0032]` (`+5/-10`) | `-0.0009 [-0.0055, +0.0034]` | `-0.0012 [-0.0058, +0.0031]` |

## 3. Diagnosis & Takeaway

Even a healthy, zero-leakage, dual-polarity **1.13M-param 2D Axial Cross-Candidate Set-Transformer** attending directly over the top-48 disagreement peaks of production `GLACIER v2` simulations (`s3_arm3_v2.pt` + `s3_neg_v2.pt`) fails to improve `np_cho` (`-0.0030`) or `enveda_0_4` (`-0.0035`) on `wave_d_s4_t1a` (with 3/5 OOF folds selecting `w = 0.0`). Combined with `glacier-v2-peak-physics-02dec`, this confirms that the CHO isomer bottleneck on `wave_d_s4_t1a` is not recoverable by linear OR non-linear cross-candidate reranking over existing `GLACIER v2` simulated peaks; closing CHO order requires genuinely new representations (e.g., exact parent-constrained subformula stoichiometry or improved forward/inverse neural models).
