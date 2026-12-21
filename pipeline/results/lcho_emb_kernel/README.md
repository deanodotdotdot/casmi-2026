# LCHO-09: De-Contaminated CHO Dual-Tower Embedding Retrieval + Positional-Isomer Kernel Specialist

- **Branch:** `exp-lcho-09-emb-ring-kernel` (Track 3, `0 CU` local CPU, `0` CASMI reads)
- **Baseline:** `wave_d_s4_t1a_v2_t1c` (frozen `0.0%` prior shrinkage)
- **Verdict:** **`INCONCLUSIVE` (not kept / do not bundle)**
- **Proposed graveyard ID:** `lcho-09-emb-ring-kernel-04dec`

## Hypothesis & Pre-Run Prediction

In `pipeline/results/isomer_rank/embedding_analogues.md`, DreaMS spectrum-embedding analogue retrieval gained `+0.0030` on dev `noref` using legacy `sim67` and circular `Morgan r=2` fingerprints. Here we tested a dual-tower (`ranker_v2_v2_A_best_ema.pt` + `ranker_v2_v2_B_best_ema.pt`, `strip_stereo = False` untouched) CPU bfloat16 spectrum-embedding Softmax-kNN (`k = 20`, `tau = 0.05`) over a de-contaminated non-`e180` pure-CHO `<= 450.0 Da` reference index (`11,656` `(key, polarity)` spectra across `8,212` unique keys: `6,896` pos, `4,760` neg, `35` MetaSci timsTOF Pro 2; `54.5 MiB` fp16), replacing `Morgan r=2`-only similarity with stereo-stripped (`Chem.RemoveStereochemistry`) Atom-Pair (`s_ap`), Topological Torsion (`s_tt`), and Morgan `r=2` (`s_morgan`) Tanimoto kernels centered strictly within shortlisted pure-CHO `<= 350.0 Da` `(molecule_id, formula_key)` groups (`size >= 2`).

- **Pre-run prediction:** `np_cho_light_le348 noref +0.004` to `+0.011` (board forecast `+0.001` to `+0.003`).

## Outcome & Root-Cause Diagnosis

The hypothesis failed to add signal on top of `wave_d_s4_t1a_v2_t1c`. Strict 5-fold nested OOF non-negative L2-regularized CLL (`w_ap >= 0, w_tt >= 0, w_morgan >= 0`, `l2 = 1e-2`, `0.0%` prior shrinkage) shrank all three weights to **`[0.0, 0.0, 0.0]` on 4/5 outer folds and on the full 5-fold production fit** (fold 4 selected `[0.0, 0.1778, 0.0]`, which lost `-0.0004` on `np_cho_light_le348`).

Standalone within-formula diagnostics on the `n = 314` active `np_0_4` light-CHO groups explain why:

| Channel | Standalone MRR@25 (`n = 314`) | Median Place | Spearman vs `raw_ana` | Spearman vs `cos_A_ema` | Spearman vs `cos_B_ema` |
|---|---:|---:|---:|---:|---:|
| **`raw_ana` (shipped)** | **0.4102** | **4.0** | `1.000` | — | — |
| **`cos_B_ema` (shipped)** | **0.3243** | **6.0** | — | — | `1.000` |
| **`cos_A_ema` (shipped)** | **0.3078** | **7.0** | — | `1.000` | — |
| `s_morgan` (`LCHO-09`) | `0.2658` | `8.5` | `0.713` | `0.323` | `0.318` |
| `s_ap` (`LCHO-09` Atom-Pair) | `0.2295` | `10.5` | `0.544` | `0.291` | `0.286` |
| `s_tt` (`LCHO-09` Torsion) | `0.2277` | `11.0` | `0.591` | `0.294` | `0.290` |

1. **Strictly weaker than shipped `raw_ana` and direct `A_ema`/`B_ema` structure towers:** Direct modified-cosine/entropy analogue retrieval (`raw_ana`, MRR@25 `0.4102`) and direct dual-tower cosines (`cos_A_ema` `0.3078`, `cos_B_ema` `0.3243`) already dominate embedding-kNN retrieval (`0.2277–0.2658`).
2. **Positional fingerprints (`s_ap`, `s_tt`) underperform `s_morgan` over embedding analogues:** Embedding neighbours at `k = 20` are structural relatives with differing substituents/scaffolds rather than exact isomers, making through-bond `Atom-Pair` and `Topological Torsion` noisier than circular `Morgan r=2` (`0.2295 / 0.2277` vs `0.2658`).
3. **High collinearity with `raw_ana` (`Spearman r = 0.544–0.713`):** Every positive fixed-weight probe (`w in {0.5, 1.0, 2.0}` on `0.5 * (s_ap + s_tt)`) is negative on `np_cho_light_le348 noref` (`-0.0018`, `-0.0011`, `-0.0138 [-0.0271, -0.0013]`), negative on `nolib` (`-0.0033`, `-0.0041`, `-0.0168`), and lowers `timsbench` (`-0.0098`).

## Evaluation Summary (`dev04` Folds `0–4`, 10,000-Rep Paired Bootstrap)

### Incremental vs `wave_d_s4_t1a_v2_t1c` (Strict 5-Fold Nested OOF)

| Slice | `noref` Diff `[95% CI]` (`+/-`) | `twins` Diff `[95% CI]` | `nolib` Diff `[95% CI]` |
|---|---|---|---|
| **`np_cho_light_le348` (`n=335`)** | `-0.0004 [-0.0010, +0.0001]` (`+1/-2`) | `-0.0004 [-0.0010, +0.0001]` | `-0.0004 [-0.0010, +0.0001]` |
| `np_cho` (`n=717`) | `-0.0002 [-0.0005, +0.0000]` (`+1/-2`) | `-0.0002 [-0.0005, +0.0000]` | `-0.0002 [-0.0005, +0.0000]` |
| `np_cho_heavy_gt348` (`n=382`) | `+0.0000 [+0.0000, +0.0000]` (`+0/-0`) | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` |
| `np_0_4` (`n=1029`) | `-0.0001 [-0.0003, +0.0000]` (`+1/-2`) | `-0.0001 [-0.0003, +0.0000]` | `-0.0001 [-0.0003, +0.0000]` |
| `enveda_0_4` (`n=168`) | `+0.0000 [+0.0000, +0.0000]` (`+0/-0`) | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` |
| `enveda_light_le348` (`n=79`) | `+0.0000 [+0.0000, +0.0000]` (`+0/-0`) | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` |
| `enveda_cho` (`n=87`) | `+0.0000 [+0.0000, +0.0000]` (`+0/-0`) | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` |
| `timsbench` (`n=17`) | `+0.0000 [+0.0000, +0.0000]` (`+0/-0`) | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` |
| `np_chno` (`n=277`) | `+0.0000 [+0.0000, +0.0000]` (`+0/-0`) | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` |
| `dev_pubchem_only` (`n=501`) | `+0.0000 [+0.0000, +0.0000]` (`+0/-0`) | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` |
| `gnps_0_4` (`n=2341`) | `+0.0000 [+0.0000, +0.0000]` (`+0/-0`) | `+0.0000 [+0.0000, +0.0000]` | `+0.0000 [+0.0000, +0.0000]` |

- **Official `judge.py cube --tier dev04 --baseline wave_d_s4_t1a`** ([`judge_dev04.json`](judge_dev04.json)): `np_0_4 noref +0.0156 [+0.0103, +0.0213]` (`-0.0001` below `wave_d_s4_t1a_v2_t1c` `+0.0157`).
- **Leakage & Invariant Checks:** `0` leaked hidden reference rows across all `485` active molecules (`46,323` active rows); pure-JSON parity `max_abs_diff = 0.000e+00 < 1e-12`; `0` `.joblib` files; `0` CASMI reads.
- **5-seed within-formula shuffled null control:** `np_cho_light_le348` mean `+0.00108` (`np_0_4` mean `+0.00036`) — discrete single-molecule tie breaks on fold 4 (the only non-zero fold) exceeded the unshuffled `-0.0004` OOF reading, reinforcing that no positive signal is present.

## Artifacts

- `pipeline/isomer_rank/lcho_emb_kernel.py` — module, dual-tower index builder, leakage-guarded retrieval, stereo-stripped AP/TT/Morgan kernel, non-negative CLL fitter, and `judge.py` hook.
- `pipeline/tests/test_lcho_emb_kernel.py` — unit tests (gate/centering, stereo-stripped AP/TT/Morgan, `hide_noref`/`hide_twins` leakage guard, pure-JSON parity `< 1e-12`, CASMI lock).
- `pipeline/results/lcho_emb_kernel/run_lcho09.py` — reproducible end-to-end driver.
- `pipeline/results/lcho_emb_kernel/oof_scores.parquet` (SHA-256 `d8c0eb11b639…`, 396,292 rows, zstd).
- `pipeline/results/lcho_emb_kernel/model.json` (SHA-256 `a73e803a86a6…`, pure JSON).
- `pipeline/results/lcho_emb_kernel/eval_report.json` (SHA-256 `3de8dc33114b…`).
- `pipeline/results/lcho_emb_kernel/judge_dev04.json` (SHA-256 `bca087b01b45…`).
- `pipeline/results/lcho_emb_kernel/summary.json` (`experiment_summary/v1`).
- Zero files outside git required on `main` (reference index `54.5 MiB` and query embeddings kept strictly inside worktree `build/lcho_emb_kernel/`).
