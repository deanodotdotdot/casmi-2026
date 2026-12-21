# Wave 2 Exp 2: Zero-Shrinkage OOF Regime Spectral Combiner Study

- **Branch:** `exp-w2-regime-combiner`
- **Track:** Track 3 / Track 1 (zero-GPU spectral combiner study)
- **Baseline:** Frozen `wave_d_s4` on `dev04_cube` (`combiner_v2.json` global weights `ranker: 0.2015, glacier: 0.3741, flare_v1: 0.1817, flare_v2: 0.2426`, `global_renorm = 4.6543`, frozen `0.425` database priors & `frag/loss/ana`)
- **Verdict:** **DROP / NOT KEPT** (0 of 21 strict 5-fold OOF variants pass the Track 3 non-GPU gate; best official `judge.py cube --tier dev04` verdict is `INCONCLUSIVE` with `np_cho = -0.0011 [-0.0055, +0.0030]`, `enveda_0_4 = -0.0031`, `timsbench = -0.0294`; **in-sample** per-polarity 4-channel oracle ceiling on `np_cho` is only `+0.0072`, below the `+0.010` gate).

## 1. Hypothesis & Protocol

We tested whether replacing `combiner_v2.json`'s single global 4-channel linear weighting (and equal 4-way averaging inside `ens4_AB_ema`) with low-DOF, online-computable regime-specific weights or per-query calibration improves `np_cho` (`>= +0.010` with 95% CI > 0) without harming `np_chno` (`>= -0.005`), `enveda_0_4` (`>= 0`), or `timsbench` (`>= 0`).

Hard invariants enforced in [`regime_combiner.py`](regime_combiner.py) and verified in [`pipeline/tests/test_regime_combiner.py`](../../tests/test_regime_combiner.py):
1. **Strict 5-fold OOF CV on `np_0_4` only:** Every fold `f in {'0'..'4'}` is scored strictly with parameters fitted on `np_0_4` molecules with `fold != f`. GNPS (`gnps_timstof_stress`) is **never** used for fitting. External CASMI sets were **never** touched.
2. **Non-negative simplex weights (`w >= 0`, `sum(w) = 1`):** Enforced via softmax parameterization on every positive spectral channel (`AGENTS.md` Gate 5).
3. **Exact `0.0%` spectral-to-prior variance shrinkage:** Locked `mean_within_mol_std(new_spectral) == mean_within_mol_std(wave_d_s4_spectral)` on every training fold (`|train_shrinkage_pct| < 1e-6%`; empirical OOF shrinkage `-0.04%` to `+0.17%`). All database priors (`prior`, `a * formula_llr_fix3`) and `frag/loss/ana` remain 100% frozen.
4. **Zero ground-truth leakage:** Predicted element class (`pred_CHO` vs `non_CHO`, 91.1% agreement with ground truth on `np_0_4`) is inferred strictly from each molecule's top-1 `formula_llr_fix3` candidate SMILES. All other regime features (`polarity`, `regime`, `is_light_le348`) come strictly from query spectra.

*(Note on ICEBERG: in `dev04_cube`, `iceberg_backfill` is populated only on the 3,800 Na/K shortlist rows where GLACIER is NaN — already backfilled into GLACIER by `combiner_v2`. Broad ICEBERG ensembling on every molecule was already ruled a dead end in `graveyard.jsonl`: `iceberg-ensemble-every-molecule-27nov`.)*

## 2. Official `judge.py cube --tier dev04` Records (10,000-rep Bootstrap)

All diffs are `noref` MRR@25 vs frozen `wave_d_s4` (`np_0_4 = 0.6666`, `np_cho = 0.5883`, `np_chno = 0.8499`, `enveda_0_4 = 0.7916`, `timsbench = 0.8382`, `dev_pubchem_only = 0.6976`):

| Record | Variant | Judge Verdict | `np_0_4` | `np_cho` (95% CI) | `np_chno` | `enveda_0_4` | `timsbench` | `dev_pubchem_only` | `np_0_4` (twins) |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| [`judge_cube_dev04.json`](judge_cube_dev04.json) | `C2_rk4_polarity` (7-ch per-ckpt `ens4` + polarity OOF) | `INCONCLUSIVE` | `-0.0019` | `-0.0011 [-0.0055, +0.0030]` | `-0.0034` | `-0.0031` | `-0.0294` | `-0.0002` | `-0.0008` |
| [`judge_cube_dev04_A2_adduct5.json`](judge_cube_dev04_A2_adduct5.json) | `A2_adduct5` (4-ch `context_vp` 5 adduct regimes OOF) | `INCONCLUSIVE` | `-0.0016` | `-0.0018 [-0.0060, +0.0022]` | `-0.0012` | `+0.0005` | `-0.0588` | `+0.0003` | `-0.0016` |
| [`judge_cube_dev04_B1_zscore.json`](judge_cube_dev04_B1_zscore.json) | `B1_zscore_global` (4-ch per-query z-score OOF) | `DROP` | `-0.0134` | `-0.0144 [-0.0228, -0.0064]` | `-0.0120` | `-0.0223` | `-0.0882` | `-0.0031` | `-0.0110` |

## 3. Full 21-Variant OOF Ablation Sweep ([`ablation_sweep.json`](ablation_sweep.json))

| Variant | Verdict | `np_0_4` | `np_cho` | `np_chno` | `enveda_0_4` | `timsbench` | `dev_pubchem_only` | `twins` | `nolib` | OOF Shrk% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A1_np_global` | INCONCLUSIVE | `-0.0019` | `-0.0023` | `-0.0011` | `-0.0035` | `-0.0392` | `+0.0020` | `-0.0013` | `-0.0025` | `-0.01%` |
| `A2_adduct5` | INCONCLUSIVE | `-0.0016` | `-0.0018` | `-0.0012` | `+0.0005` | `-0.0588` | `+0.0003` | `-0.0016` | `-0.0016` | `+0.01%` |
| `A3_polarity` | INCONCLUSIVE | `-0.0019` | `-0.0030` | `-0.0010` | `-0.0025` | `-0.0588` | `+0.0003` | `-0.0016` | `-0.0023` | `+0.09%` |
| `A4_polarity_lowl2` | INCONCLUSIVE | `-0.0017` | `-0.0028` | `-0.0007` | `-0.0027` | `-0.0686` | `-0.0010` | `-0.0014` | `-0.0029` | `+0.17%` |
| `A5_pred_cho` | DROP | `-0.0021` | `-0.0025` | `-0.0012` | `-0.0035` | `-0.0392` | `+0.0020` | `-0.0014` | `-0.0039` | `+0.00%` |
| `A6_pol_x_cho` | DROP | `-0.0026` | `-0.0032` | `-0.0011` | `-0.0055` | `-0.0294` | `-0.0010` | `-0.0018` | `-0.0030` | `+0.05%` |
| `A7_light_heavy` | DROP | `-0.0028` | `-0.0036` | `-0.0011` | `+0.0002` | `-0.0294` | `+0.0051` | `-0.0024` | `-0.0044` | `-0.02%` |
| `B1_zscore_global` | DROP | `-0.0134` | `-0.0144` | `-0.0120` | `-0.0223` | `-0.0882` | `-0.0031` | `-0.0110` | `-0.0169` | `+0.03%` |
| `B2_zscore_damped_global` | DROP | `-0.0059` | `-0.0066` | `-0.0036` | `-0.0110` | `-0.0686` | `+0.0027` | `-0.0050` | `-0.0059` | `+0.04%` |
| `B3_rankgauss_global` | DROP | `-0.0394` | `-0.0356` | `-0.0480` | `-0.0556` | `-0.0879` | `-0.0103` | `-0.0183` | `-0.0397` | `+0.01%` |
| `B4_zscore_damped_pol` | DROP | `-0.0056` | `-0.0068` | `-0.0026` | `-0.0112` | `-0.0735` | `+0.0026` | `-0.0048` | `-0.0044` | `+0.09%` |
| `B5_zscore_damped_cho` | DROP | `-0.0053` | `-0.0059` | `-0.0038` | `-0.0100` | `-0.0294` | `+0.0040` | `-0.0044` | `-0.0056` | `+0.03%` |
| `C1_rk4_global` | DROP | `-0.0017` | `+0.0007` | `-0.0056` | `-0.0117` | `-0.0294` | `-0.0008` | `+0.0006` | `+0.0004` | `-0.04%` |
| `C2_rk4_polarity` | INCONCLUSIVE | `-0.0019` | `-0.0011` | `-0.0034` | `-0.0031` | `-0.0294` | `-0.0002` | `-0.0008` | `-0.0001` | `+0.08%` |
| `C3_rk4_pred_cho` | DROP | `-0.0019` | `+0.0005` | `-0.0058` | `-0.0092` | `-0.0392` | `-0.0008` | `+0.0002` | `+0.0001` | `-0.02%` |
| `C4_rk4_zdamped_pol` | DROP | `-0.0030` | `-0.0018` | `-0.0039` | `-0.0097` | `-0.0294` | `-0.0030` | `-0.0013` | `-0.0023` | `+0.07%` |
| `D1_g2ent_global` | DROP | `-0.0051` | `-0.0060` | `-0.0034` | `-0.0069` | `-0.0294` | `+0.0047` | `-0.0047` | `-0.0068` | `-0.02%` |
| `D2_g2ent_hyb_global` | DROP | `-0.0034` | `-0.0035` | `-0.0037` | `-0.0037` | `-0.0294` | `+0.0032` | `-0.0030` | `-0.0058` | `+0.01%` |
| `D3_g2ent_hyb_polarity` | DROP | `-0.0034` | `-0.0042` | `-0.0034` | `-0.0029` | `-0.0588` | `+0.0012` | `-0.0027` | `-0.0051` | `+0.15%` |
| `D4_rk4_g2ent_hyb_pol` | DROP | `-0.0030` | `-0.0026` | `-0.0039` | `-0.0006` | `-0.0294` | `+0.0004` | `-0.0011` | `-0.0022` | `+0.14%` |
| `D5_g2all_global` | INCONCLUSIVE | `-0.0016` | `-0.0009` | `-0.0047` | `-0.0046` | `-0.0686` | `+0.0054` | `-0.0019` | `-0.0008` | `+0.03%` |

## 4. Why This Failed (and In-Sample Oracle Ceiling Proof)

1. **`combiner_v2.json` is already at the global optimum of the 4-channel simplex.** A 1,771-point exhaustive simplex grid search (step `0.05`, `nolib` shortlist, exact `0%` shrinkage, [`oracle_ceiling.py`](oracle_ceiling.py) / [`oracle_ceiling.json`](oracle_ceiling.json)) shows:
   - Best global 4-channel vector in-sample on `np_0_4`: **`+0.0001`** (`dCHO = -0.0007`, `dEnveda = -0.0009`).
   - Best global 4-channel vector in-sample on `np_cho`: **`-0.0001`**.
   - Even the **overfit in-sample per-polarity oracle ceiling** on `np_cho` is only **`+0.0072`** (`pos_only +0.0058`, `neg_only +0.0023`, `both +0.0087`) — **still below the `+0.010` Track 3 non-GPU gate** before any out-of-fold penalty, and collapsing to `-0.0028` / `-0.0030` under strict 5-fold OOF CV.
2. **Per-query z-scoring and rank-Gaussianization actively harm ranking (`-0.0134` to `-0.0394` on `np_0_4`).** Normalizing each molecule's spectral scores to unit within-molecule variance destroys cross-molecule spectral confidence magnitude: flat/uninformative spectra get their noise amplified to full weight and override frozen database priors.
3. **Unbundling `ens4` or swapping GLACIER sub-channels loses diversity / complementarity.** Even though `cos_B_ema` (`0.3417`) beats `cos_sim67` (`0.2779`) standalone on `np_cho` and `g2_ent` (`0.4885`) beats `g2_hybrid` (`0.4815`) standalone on `np_0_4`, equal `zscore_mean` inside `ens4` and `g2_hybrid` inside `combiner_v2` already maximize complementarity with the other channels and frozen priors.
4. **Rule for the swarm / graveyard:** Do not spend further effort reweighting, regime-splitting, or per-query normalizing the existing `wave_d_s4` spectral channels (`ranker`, `glacier_v2`, `flare_v1`, `flare_v2`). Closing the CHO gap requires **genuinely new spectral or structural evidence**, not linear reweighting of the current channels.
