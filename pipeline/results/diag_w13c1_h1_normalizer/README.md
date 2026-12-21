# Post-T07 W13-C1 Head-1 Cross-Formula Bernoulli Normalizer Pilot (`diag_w13c1_h1_normalizer`)

**Recommendation: DO NOT SHIP `-sum(softplus(mean_fp_logits))` on `W13-C1 v2`.**

## Summary

After Wave 14 `T07` (`per_candidate_formula=True`), each candidate formula `F_k` in a multi-formula shortlist gets its own spectrum-tower fingerprint logit vector `z(F_k) = mean_fp_logits(query, F_k)`. The shipped scorer (`pipeline/subformula_ranker/scorer.py:445`) computes Head-1 as the raw dot product `h1_dot = y_cand @ z(F_k)` and z-scores it across all formulas in the shortlist. This CPU-only diagnostic (`0.0 CU`, `0` CASMI reads, `0` `sealed_1_3` reads, `0` production edits, `0` fitting) tests whether subtracting the exact Bernoulli log-partition term `norm_softplus(query, F_k) = sum_j softplus(z_j(F_k))` improves cross-formula ranking on **Enveda natural products** (`enveda_0_4`, 168 dev folds 0–4 molecules; 104 multi-formula) and **TIMS Bench plant standards** (`timsbench`, 17 molecules; 9 multi-formula).

**Outcome:**
1. **Full-stack MRR@25 effect is exactly zero (`+0.000000`, `0` wins, `0` losses, `185/185` ties)** across both locked blend configs (`T07` uniform `w=0.015`, `h1_frac=0.25`; and `T08`/`w14_fast_bundle` conditional `mol_top1_pubchem`, `w_base=0.02`, `w_pub=0.35`, `h1_frac=0.25`), both `noref` and `twins` modes, and exact variance lock (`stdR == 1.0`, `max_abs_std_ratio_err = 0.0`, `0%` prior shrinkage). The normalizer genuinely shifted multi-formula full-stack scores (max abs score diff `0.0870` under `T07` and `0.7805` under `T08`, vs `7.1e-15` on single-formula queries), but no answer rank moved.
2. **Standalone Head-1 MRR@25 is significantly NEGATIVE on Enveda natural products:** `-0.004647` (`95% CI [-0.009163, -0.001152]`, `3` wins vs `11` losses, `90` ties) on the 104 multi-formula Enveda queries (`-0.002877`, `[-0.005644, -0.000642]` across all 168 Enveda queries). On TIMS Bench (`9` multi-formula queries), standalone Head-1 moved `+0.050712` (`[-0.015954, +0.167379]`, `2` wins / `1` loss, driven by one molecule moving rank `2 -> 1`). Combined across all 113 multi-formula queries, standalone Head-1 moved `-0.000238` (`[-0.007754, +0.010038]`, `5` wins / `12` losses / `96` ties).
3. **Measured cross-formula shift:** The within-query cross-formula range of `sum(softplus(z(F_k)))` is large (median `59.95`, mean `83.33`, p90 `199.02`, max `380.71` — `0.87x` median / `0.98x` mean of the within-query `std(h1_dot)`). In 6 of the 12 standalone Head-1 losses (including all 5 largest losses, `-0.050` to `-0.133`), a competing wrong formula overtook the true formula in Head-1 max score (`truth_formula_h1max_direction == "down"`). The true formula's normalizer exceeded the candidate median in 2 of the 12 losses (and 5 of 34 rank-changed molecules). A plausible hypothesis (not directly measured here) is that because `W13-C1` was trained with per-bit BCE conditioned only on the true formula, `sum(softplus(z(F_k)))` is uncalibrated across competing formulas and can favor wrong formulas with smaller normalizers.

## Mandatory Controls (All Passed)

| Control | Scope | Metric | Result |
| --- | --- | --- | --- |
| **Control #1: Live baseline reproduction** | First 10 multi-formula Enveda queries (`969` shortlist rows, `37.63 s`) | Live CPU `score_shortlist(..., per_candidate_formula=True, infer_missing_adduct=True)` vs saved `w13c1_v2_dev04_scores_t07.parquet` (`float32`) | **PASS**: `max_abs_diff_h2 = 2.62e-6` (`< 1e-5`), `max_abs_diff_z_h1 = 7.79e-7` (`< 1e-5`), `max_abs_diff_h1 = 4.96e-5` (`< 1e-4`, CPU vs GPU/CPU `float32` storage) |
| **Control #2: Within-formula H1 ordering** | All `544` `(query, formula)` groups with `>= 2` candidates (`751,885` candidate pairs) | `std(h1_norm - h1_dot)` and pairwise inversions | **PASS**: `max_std = 3.41e-13` (`< 1e-12`), `0` pairwise inversions |
| **Control #3: Single-formula shortlist invariance** | All `72` single-formula shortlists (`64` Enveda + `8` TIMS Bench) | `z_h1` diff, full-stack score diff, rank changes, MRR diff | **PASS**: `max_z_h1_diff = 1.02e-14`, `max_fullstack_score_diff = 7.11e-15`, `0` rank changes, `0.0` MRR diff |

## Key Numbers

- **Normalizer CPU runtime:** `100.84 s` for all `927` unique `(query, formula)` pairs across `185` molecules (`144.38 s` total pilot wall-clock time under `nice -n 15`, `OMP_NUM_THREADS=1`).
- **Full-stack paired MRR@25 (`h1_norm` vs `h1_dot`, `stdR == 1.0`):**
  - `T07_uniform_w015` (`w=0.015`, `h1_frac=0.25`): `noref` Enveda `0.859039 -> 0.859039` (`+0.000000`, `+0/-0`), TIMS Bench `0.911765 -> 0.911765` (`+0.000000`, `+0/-0`); `twins` Enveda `0.934474 -> 0.934474` (`+0.000000`), TIMS Bench `1.000000 -> 1.000000` (`+0.000000`).
  - `T08_cond_w020_w350` (`mol_top1_pubchem`, `w_base=0.02`, `w_pub=0.35`, `h1_frac=0.25`): `noref` Enveda `0.862027 -> 0.862027` (`+0.000000`, `+0/-0`), TIMS Bench `0.911765 -> 0.911765` (`+0.000000`, `+0/-0`), `pubchem_only` (`n=1`) `1.000000 -> 1.000000` (`+0.000000`); `twins` Enveda `0.937450 -> 0.937450` (`+0.000000`), TIMS Bench `1.000000 -> 1.000000` (`+0.000000`).

## Reproducibility

```bash
nice -n 15 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -I pipeline/results/diag_w13c1_h1_normalizer/run_h1_normalizer_pilot.py
```

Full machine-readable output is in [h1_normalizer_pilot.json](h1_normalizer_pilot.json).
