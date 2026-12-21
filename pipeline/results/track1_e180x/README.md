# Workstream 1D: `E180X` Synthetic-Candidate Tail-Push in Ranking (`exp-w2-e180x`)

- **Date:** 2026-12-02
- **Branch:** `exp-w2-e180x`
- **Baseline:** `wave_d_s4_t1a` (frozen `dev04_cube` baseline; already uses `e180_library_policy="high_gate"` at `cutoff=0.90, min_matched=4`)
- **Compute:** `0 CU` (CPU only, zero CASMI reads, 0% spectral-to-prior shrinkage)
- **Official `judge.py` Verdict:** **`INCONCLUSIVE`** (**NOT KEPT** for production wiring)

## 1. Hypothesis

Public notebooks (`0.511–0.518`) report pushing synthetic-only `enveda-180` candidates down in ranking (`E180X`, part of a `+0.005` Grade-C layer). In `wave_d_s4_t1a`, `e180_only_keys.npy` (`180,650` synthetic-only 14-char InChIKeys) is applied only inside reference library matching (`e180 high_gate`), not in candidate ranking. We tested whether adding an `O(N log M)` ranking-stage penalty or tail-push (`pipeline/isomer_rank/e180_tail_push.py`) that demotes unpromoted `e180_only` candidates while never demoting `e180 high_gate`-promoted hits improves MRR@25 on natural-product folds without harming `dev_pubchem_only` or `gnps_0_4`.

## 2. Exact `e180_only` Prevalence Audit

### 2.1 Full 90.48M Isomer Index (`build/formula_to_isomer/index/index.arrow`)
- Total index rows: `90,476,057`
- `e180_only_keys.npy` (`180,650` sorted `|S14` keys) matches: **`180,650`** (`0.1997%` of index; `100.00%` of `e180_only_keys.npy` present)
- Annotation flags of those `180,650` `e180_only` keys:
  - `annotated` (any `ANNOTATION_FLAGS` set; `in_library` excluded): **`253`** (`0.14%`)
  - `in_coconut`: **`43`** (`0.02%`)
  - `in_library`: **`180,650`** (`100.00%`)
  - **PubChem-only (`~annotated`)**: **`180,397`** (**`99.86%`**)

### 2.2 `dev04_cube` Prevalence (`3,370` dev04 molecules, `392,505` candidate rows)
`base_candidates["e180_mask"]` has `100.00%` exact parity with `e180_only_keys.npy`. Shortlist prior quantiles on `dev04`: `e180_only` (`n=111`) median `-11.22` (IQR `[-12.35, -10.16]`, max `-4.90`) vs non-`e180` (`n=334,097`) median `-7.46` (IQR `[-9.39, -5.62]`, max `-0.15`).

| Slice | Mols | All rows | `e180` all | `e180` shortlist | Mols w/ `e180` SL | `e180` answers | `e180` top-25 (`wave_d_s4_t1a`) | `e180` rank-1 | `e180` above top-25 answer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `np_0_4` | 1,029 | 120,326 | 11,179 | 12 | 9 | 0 | 1 | 0 | 0 |
| `enveda_0_4` | 168 | 19,200 | 1,488 | 4 | 3 | 0 | 1 | 0 | 0 |
| `timsbench` | 17 | 2,189 | 347 | 0 | 0 | 0 | 0 | 0 | 0 |
| `public_np_0_4` | 844 | 98,937 | 9,344 | 8 | 6 | 0 | 0 | 0 | 0 |
| `np_cho` | 717 | 82,690 | 6,477 | 0 | 0 | 0 | 0 | 0 | 0 |
| `np_chno` | 277 | 33,731 | 4,345 | 7 | 6 | 0 | 1 | 0 | 0 |
| `gnps_0_4` | 2,341 | 272,179 | 29,046 | 99 | 73 | 0 | 16 | 2 | 0 |
| `dev_pubchem_only` | 501 | 61,613 | 8,548 | 20 | 15 | 0 | 5 | 1 | 0 |
| `dev_0_4` | 3,370 | 392,505 | 40,225 | 111 | 82 | 0 | 17 | 2 | 0 |

*(Top-25 `e180` counts are identical across `noref`, `twins`, and `nolib`; `0` `e180_only` candidates are library-promoted.)*

- The single `np_0_4` molecule with an `e180_only` candidate in top-25 is `ev-150592cf838108b6` (`enveda_natural_products`), where the `e180_only` decoy sits at rank `17` while the true answer is already at rank `2`.
- The two `gnps_0_4` molecules with an `e180_only` candidate at rank `1` (`ev-eb3bc9c8cb0c28e7`, `ev-f81d643c8ea07197`) have their true answers at rank `57` and `>100`, respectively.
- `data/competition/test.parquet` is not present locally.

## 3. Official `judge.py cube --tier dev04` Results (vs `wave_d_s4_t1a`)

All 5 policies were evaluated via `pipeline/evaluation/judge.py cube --tier dev04 --baseline wave_d_s4_t1a --preset wave_d_s4_t1a --hook pipeline.isomer_rank.e180_tail_push:judge_hook` across `noref`, `twins`, and `nolib` (`10,000`-rep paired bootstrap):

| Policy | Record JSON | `e180` in top-25 (rank-1) | Verdict | `np_0_4` (`noref`/`twins`/`nolib`) | `enveda_0_4` (`noref`) | `timsbench` (`noref`) | `np_cho` (`noref`) | `dev_pubchem_only` (`noref`) | `gnps_0_4` (`noref`) |
|---|---|---:|---|---|---|---|---|---|---|
| Baseline (`off`) | — | `17` (`2`) | — | `0.7025 / 0.7848 / 0.7532` | `0.8353` | `0.9118` | `0.6322` | `0.7009` | `0.6199` |
| `penalty -2.0` | `judge_dev04_penalty_2p0.json` | `5` (`1`) | `INCONCLUSIVE` | `+0.0000` `[+0.0000, +0.0000]` (`+0/-0`) | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` |
| `penalty -4.0` | `judge_dev04_penalty_4p0.json` | `2` (`1`) | `INCONCLUSIVE` | `+0.0000` `[+0.0000, +0.0000]` (`+0/-0`) | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` |
| `penalty -6.0` | `judge_dev04_penalty_6p0.json` | `1` (`0`) | `INCONCLUSIVE` | `+0.0000` `[+0.0000, +0.0000]` (`+0/-0`) | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` |
| `soft_annotated` | `judge_dev04_soft_annotated.json` | `0` (`0`) | `INCONCLUSIVE` | `+0.0000` `[+0.0000, +0.0000]` (`+0/-0`) | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` |
| `tail_push (k=25)` | `judge_dev04_tail_push.json` | `0` (`0`) | `INCONCLUSIVE` | `+0.0000` `[+0.0000, +0.0000]` (`+0/-0`) | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` |

## 4. Mechanism & Conclusion

1. **Zero harm on `dev_pubchem_only` and `gnps_0_4`:** `0 / 3,370` dev04 answers are in `e180_only_keys.npy`, so `E180X` produces `+0/-0` regressions across all slices.
2. **Already redundant with `wave_d_s4_t1a`:** Because `99.86%` of `e180_only_keys.npy` are PubChem-only (`~annotated`) and `in_library` is excluded from `ANNOTATION_FLAGS`, `wave_d_s4_t1a`'s biological-annotation class prior + `npflag_before_shortlist` + `npobt_before_shortlist` + `e180_library_policy="high_gate"` ALREADY eliminates `99.72%` of `e180_only` rows before ranking (`40,225 -> 111` shortlist -> `17` top-25 across 3,370 mols; only `1` in `np_0_4`, `0` above any top-25 answer).
3. **Decision:** **`INCONCLUSIVE` / NOT KEPT** for production wiring into `config.py`/`stage.py`. Do not spend further ranking-stage effort on `E180X` while `npflag_before_shortlist`, `npobt_before_shortlist`, and `e180_library_policy="high_gate"` are active.
