# Wave 18E: Post-BDN `KEEP1` `IDF-ModCos-Ana` (`armC_sqrt_mz_keep1`) + `T27` Clean Overlay on `w18_0500_lse_fiora_v2`

- **Branch:** `w18e-keep1-idf`
- **Track:** Track 2 / Class 2A + Class 2B zero-retraining inference reranking
- **Baselines:** Incremental candidate over `w18_0500_lse_fiora_v2` (`0.500` champion `w18_c2a_full16_lse` + `FIORA-timsTOF v2` `alpha=0.14 hybrid`) and stacked over `w18_c2a_full16_lse` (`0.500`, `59704122`); cube baseline `wave_d_s4_t1a` for official `judge.py cube --tier dev04`
- **Compute / Guards:** `0.0 CU` (CPU-only), **`0` CASMI reads**, **`0` `sealed_1_3` reads**, **`0` `final_slice_t1.txt` reads**, **`0%` prior shrinkage**, **`stdR == 1.0`** on the pre-projection variance-locked blend, **`0` Rank-1 flips (`H_top1 == 0.0000`)** across all `3,370` `dev04` molecules, exact **`0.000000` `nolib` invariance**, **`0` new lines in `pipeline/config.py`** (`992` lines `< 1000`), **`0` diff in `pipeline/isomer_rank/stage.py`**, and exact pre-BDN bit-exactness preserved in `pipeline/isomer_rank/fusion.py` for OFF and all legacy non-`_keep1` modes.
- **Verdict:** **`KEEP`** *(Incremental over `w18_0500_lse_fiora_v2`: coupled post-BDN `boardsim_ac dev_2_3 m7_probes` **`+0.00160 [+0.00040, +0.00270]` (`ci_positive=True`)** with **`Class 2B +0.00980 [+0.00517, +0.01298]`**; `dev04_cube` fixed `w=0.35` `Public NP noref +0.00270 [+0.00105, +0.00439]` (`38W/16L`), `GNPS noref +0.00333 [+0.00213, +0.00462]` (`116W/32L`), `dev_0_4 noref +0.00299 [+0.00203, +0.00397]` (`155W/48L`), `Enveda +0.00002` (`1W/0L`), `TIMS Bench +0.00000` (`0W/0L`), `rank1_flips == 0`; strict nested 5-fold OOF `dev_0_4 noref +0.00322 [+0.00214, +0.00436]`, `Public NP +0.00252 [+0.00074, +0.00431]`, `TIMS Bench +0.00000`, `Enveda -0.00147` (`1W/1L`, fold 4 picked `w=0.65`). Stacked over `0.500` LSE champion: `boardsim_ac m7_probes` **`+0.00585 [+0.00238, +0.01008]` (`ci_positive=True`)**, separating `FIORA v2`'s `+0.00424` from `KEEP1 IDF`'s incremental `+0.00160`. Official `judge.py cube --tier dev04` vs `wave_d_s4_t1a`: **`KEEP`**, `NP04 noref +0.0336 [+0.0241, +0.0433]`.)*

---

## 1. Motivation & Design

Earlier Wave 18C experiments showed that unconstrained `IDF-ModCos-Ana` (`0.233 MB` `idf_tables.npz`, `0` GPU) improved `Class 2B` and `dev_0_4` MRR but regressed Rank 1 on real timsTOF natural products (`Enveda -0.0040..-0.0074`, `TIMS Bench -0.0294`; `Grand3` submission `59711771 = 0.497` vs `0.500`).

Production [`pipeline/isomer_rank/fusion.py`](../../isomer_rank/fusion.py) (`finalize_and_write_mode`) runs legacy non-`_keep1` `IDF-ModCos-Ana` modes before `batch_delta_net` (`BDN`) and routes opt-in `_keep1` modes (`idf_modcos_mode="armC_sqrt_mz_keep1"`) **strictly after** `apply_batch_delta_net_post_stage` (`BDN`) and before `order_and_cut`. Running `_keep1` strictly post-BDN prevents downstream `BDN` confidence gates (`query_max_p1=0.90`, `anchor_min_margin=1.0`) from reacting to compressed Ranks `2..N` challenger margins and flipping Rank 1 (which caused a `-0.0294` TIMS Bench flip when placed pre-BDN), while keeping OFF and all non-`_keep1` modes bit-exact unchanged.

Inside [`pipeline/isomer_rank/idf_modcos_ana.py`](../../isomer_rank/idf_modcos_ana.py), `apply_keep1_projection` locks each molecule's post-BDN Rank-1 candidate and score (matching `pipeline/isomer_rank/score.py:order` tie-breaks) while preserving exact unconstrained `IDF-ModCos-Ana` ordering across Ranks `2..N`:

1. **Exact Rank-1 lock:** `out[i0] = score_base[i0]`, guaranteeing `H_top1 == 0.0000` and `rank1_flips == 0`.
2. **Zero distortion below ceiling:** Non-leader rows below `ceiling = s_lead - max(1e-4, 1e-7 * |s_lead|)` keep their exact variance-locked `IDF-ModCos` blended score.
3. **Exact rank-spaced compression above ceiling:** Any non-leader challengers exceeding `ceiling` are sorted by exact tie-broken candidate order `(-score_cand, formula_rank, row_order)` and placed at strictly decreasing rank-spaced values inside `(ceiling, s_lead - 1e-3 * eff_eps)`. This preserves exact Ranks `2..N` ordering parity with unconstrained `armC_sqrt_mz` even under `~1e-14` score gaps or `>1e10` / `+inf` excess while guaranteeing `out[j] < out[i0]` for every `j != i0`.
4. **Library-promoted molecules & variance accounting:** On molecules with a library-promoted candidate, `order_and_cut` places the promoted row(s) at Rank 1 first, while `apply_keep1_projection` locks the highest-scoring shortlisted row directly behind the promoted row (verified live on `ev-6d9c1e40b1f17c76` below). Note that `info["blend"]` reports the pre-projection `stdR == 1.0` variance-locked raw blend statistics; when challengers are actively capped on a molecule, the post-projection score spread can shrink slightly below `1.0`.
5. **Minimal footprint:** Zero new options or lines in `pipeline/config.py` (extends `idf_modcos_mode` choices with `"armC_sqrt_mz_keep1"`), zero diff in `stage.py`, `notebook.py`, and `kaggle_upload.py`.
6. **Clean companion profile:** [`w18_0500_lse_fiora_k1idf_t27.json`](../../profiles/w18_0500_lse_fiora_k1idf_t27.json) combines `w18_0500_lse_fiora_k1idf` (`w = 0.35`, `0.233 MB`) with the already-merged, Opus-reviewed `T27` unambiguous `0iso` GNPS Multiplex overlay (`build/w14_t27_extlib_gapfill/extlib_gapfill_0iso.parquet`, `21.132 MB`, `41,798` spectra / `5,223` unique keys, `cutoff = 0.82`, `min_matched = 4`, `95.4%` precision, `0` regressions on Enveda, TIMS Bench, and `sealed_1_3`; see [`pipeline/results/w14_t27_extlib_gapfill/README.md`](../w14_t27_extlib_gapfill/README.md)).

---

## 2. Official `judge.py cube --tier dev04` Results

Reproducible CLI command (`judge_k1idf_w035.json`, exact post-BDN `tot_post - prior` hook [`judge_keep1_idf_hook.py`](judge_keep1_idf_hook.py)):
```bash
.venv/bin/python -I pipeline/evaluation/judge.py cube --tier dev04 \
  --baseline wave_d_s4_t1a --preset wave_d_s4_t1a \
  --hook pipeline.results.w18e_keep1_idf.judge_keep1_idf_hook:apply_lse_fiora_k1idf_w035 \
  --out-json pipeline/results/w18e_keep1_idf/judge_k1idf_w035.json \
  --branch w18e-keep1-idf --track track2
```

- **Official `judge.py` Verdict (vs `wave_d_s4_t1a` cube baseline):** **`KEEP`** — `NP04 noref +0.0336 with 95% CI [+0.0241, +0.0433] > 0 and all guards pass`.
- Paired breakdown of `judge_k1idf_w035.json` against [`judge_0500_lse_fiora_v2.json`](../w18b_c2a_fiora_ik14_v2/judge_0500_lse_fiora_v2.json) (incremental `KEEP1 IDF`) and [`judge_0500_lse_base.json`](../w18b_c2a_fiora_ik14_v2/judge_0500_lse_base.json) (stacked `FIORA v2 + KEEP1 IDF` vs `0.500`), showing identical Top-1 count on every slice (`0` Rank-1 flips):

| Mode | Slice | `0.500` LSE | `0.500 + FIORA v2` | `+ KEEP1 IDF (0.35)` | `Δ vs FIORA v2` | `Δ vs 0.500` | Top-1 (`FIORA -> K1-IDF`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `noref` | `np_0_4` (`1,029`) | `0.7336` | `0.7338` | **`0.7361`** | **`+0.0023`** | **`+0.0025`** | `638 -> 638` |
| `noref` | `enveda_0_4` (`168`) | `0.8573` | `0.8583` | **`0.8583`** | **`+0.0000`** | **`+0.0010`** | `130 -> 130` |
| `noref` | `timsbench` (`17`) | `0.9118` | `0.9118` | **`0.9118`** | **`+0.0000`** | **`+0.0000`** | `14 -> 14` |
| `noref` | `public_np_0_4` (`844`) | `0.7054` | `0.7054` | **`0.7082`** | **`+0.0028`** | **`+0.0028`** | `494 -> 494` |
| `noref` | `gnps_0_4` (`2,341`) | `0.6299` | `0.6332` | **`0.6372`** | **`+0.0040`** | **`+0.0073`** | `1267 -> 1267` |
| `noref` | `dev_0_4` (`3,370`) | `0.6616` | `0.6639` | **`0.6674`** | **`+0.0035`** | **`+0.0058`** | `1905 -> 1905` |
| `noref` | `dev_pubchem_only` (`501`) | `0.7073` | `0.7139` | **`0.7170`** | **`+0.0031`** | **`+0.0097`** | `314 -> 314` |
| `twins` | `np_0_4` (`1,029`) | `0.8011` | `0.8010` | **`0.8026`** | **`+0.0016`** | **`+0.0015`** | `747 -> 747` |
| `twins` | `enveda_0_4` (`168`) | `0.9360` | `0.9330` | **`0.9330`** | **`+0.0000`** | `-0.0030` | `152 -> 152` |
| `twins` | `timsbench` (`17`) | `1.0000` | `1.0000` | **`1.0000`** | **`+0.0000`** | **`+0.0000`** | `17 -> 17` |
| `twins` | `public_np_0_4` (`844`) | `0.7702` | `0.7707` | **`0.7726`** | **`+0.0019`** | **`+0.0024`** | `578 -> 578` |
| `twins` | `gnps_0_4` (`2,341`) | `0.6566` | `0.6587` | **`0.6627`** | **`+0.0040`** | **`+0.0061`** | `1366 -> 1366` |
| `twins` | `dev_0_4` (`3,370`) | `0.7007` | `0.7022` | **`0.7054`** | **`+0.0032`** | **`+0.0047`** | `2113 -> 2113` |
| `twins` | `dev_pubchem_only` (`501`) | `0.7660` | `0.7686` | **`0.7709`** | **`+0.0023`** | **`+0.0049`** | `356 -> 356` |
| `nolib` | All slices (`3,370`) | — | exact match | exact match | **`+0.0000`** | `+0.0032` (`dev_0_4`) | identical |

*(Note: `twins enveda_0_4 -0.0030` vs `0.500` is inherited unchanged from `w18_0500_lse_fiora_v2`; `KEEP1 IDF-ModCos` adds exact `+0.0000` with `0` Rank-1 flips.)*

---

## 3. Strict Nested 5-Fold OOF (`eval_keep1_idf_oof.json`)

Generated by [`eval_keep1_idf_all.py`](eval_keep1_idf_all.py) using exact post-BDN `PS.blend(tot_post - prior, ...)` over grid `w in {0.0, 0.20, 0.35, 0.50, 0.65}` (selecting `w` on the 4 training folds maximizing `dev_0_4 noref` subject to `enveda_0_4 >= 0`; `timsbench` 100% zero-shot):

- **Selected weights:** `{'0': 0.35, '1': 0.35, '2': 0.35, '3': 0.35, '4': 0.65}` (`0.35` on 4/5 folds + zero-shot `timsbench = 0.35`).
- **Rank-1 flips across all `3,370` molecules:** `0` in `noref` and `0` in `twins` for every weight in the grid.

| Config (`vs w18_0500_lse_fiora_v2`) | Mode | `enveda_0_4` (`W/L`) | `timsbench` (`W/L`) | `public_np_0_4` `[95% CI]` (`W/L`) | `gnps_0_4` `[95% CI]` (`W/L`) | `dev_0_4` `[95% CI]` (`W/L`) |
|---|---|---:|---:|---|---|---|
| Fixed `w = 0.35` | `noref` | **`+0.00002`** (`1/0`) | **`+0.00000`** (`0/0`) | **`+0.00270`** `[+0.00105, +0.00439]` (`38/16`) | **`+0.00333`** `[+0.00213, +0.00462]` (`116/32`) | **`+0.00299`** `[+0.00203, +0.00397]` (`155/48`) |
| Fixed `w = 0.35` | `twins` | **`+0.00002`** (`1/0`) | **`+0.00000`** (`0/0`) | **`+0.00186`** `[+0.00045, +0.00325]` (`29/13`) | **`+0.00347`** `[+0.00242, +0.00462]` (`110/25`) | **`+0.00287`** `[+0.00203, +0.00374]` (`140/38`) |
| Strict Nested OOF | `noref` | `-0.00147` (`1/1`) | **`+0.00000`** (`0/0`) | **`+0.00252`** `[+0.00074, +0.00431]` (`38/20`) | **`+0.00383`** `[+0.00246, +0.00529]` (`121/33`) | **`+0.00322`** `[+0.00214, +0.00436]` (`160/54`) |
| Strict Nested OOF | `twins` | `-0.00147` (`1/1`) | **`+0.00000`** (`0/0`) | `+0.00145` `[-0.00003, +0.00292]` (`29/17`) | **`+0.00399`** `[+0.00271, +0.00534]` (`115/26`) | **`+0.00306`** `[+0.00208, +0.00404]` (`145/44`) |
| Both (`w=0.35` & OOF) | `nolib` | **`+0.00000`** (`0/0`) | **`+0.00000`** (`0/0`) | **`+0.00000`** (`0/0`) | **`+0.00000`** (`0/0`) | **`+0.00000`** (`0/0`) |

*(Note: on fold 4, the 4 training folds picked `w=0.65` because the single Enveda molecule with a Rank 2–25 slip at `w >= 0.50` sits in fold 4, producing the nested OOF Enveda `-0.00147` `1W/1L`; fixed `w = 0.35` is selected on 4/5 folds and zero-shot TIMS Bench with `0` Enveda losses.)*

---

## 4. Coupled Post-BDN `boardsim_ac dev_2_3` (`eval_keep1_idf_boardsim.json`)

20 virtual 400-molecule boards (`m7_probes` and `default` official cluster-bootstrap 95% CIs, exact post-BDN `PS.blend(tot_post - prior, ...)` execution matching production `fusion.py`):

| Paired Comparison | `m7_probes` `[95% CI]` | `ci_pos` | `Class1_twins` | `Class2A_coconut` | `Class2B_unannot` | `Class3A_1hop` | `Class3B_cluster` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`w18_0500_lse_fiora_k1idf` vs `0.500 + FIORA v2` (incremental)** | **`+0.00160`** `[+0.00040, +0.00270]` | **`True`** | `+0.00059` | `+0.00040` | **`+0.00980`** `[+0.00517, +0.01298]` | `-0.00021` | `-0.00035` |
| `w18_0500_lse_fiora_v2` vs `0.500` LSE (`FIORA v2` alone) | **`+0.00424`** `[+0.00086, +0.00848]` | **`True`** | `+0.00195` | **`+0.00745`** `[+0.00064, +0.01607]` | `+0.00486` | `+0.00016` | `+0.00012` |
| **`w18_0500_lse_fiora_k1idf` vs `0.500` LSE (stacked total)** | **`+0.00585`** `[+0.00238, +0.01008]` | **`True`** | `+0.00254` | **`+0.00785`** `[+0.00090, +0.01641]` | **`+0.01466`** `[+0.00823, +0.02141]` | `-0.00004` | `-0.00024` |

*(Uniform `default` board preset is also strictly CI-positive both incrementally `+0.00207 [+0.00080, +0.00305]` and stacked `+0.00512 [+0.00254, +0.00780]`.)*

---

## 5. Live End-to-End 3-Molecule Smoke & OFF-Parity (`fast_live_smoke_k1idf_t27.json`)

Executed via `scripts/fast_live_smoke.py --profile w18_0500_lse_fiora_k1idf_t27 --base-profile w18_0500_lse_fiora_v2 --n-tims 1 --n-enveda 2 --must-tims ev-054ce0e8ddfa13d8 --must-enveda ev-6d9c1e40b1f17c76,ev-7405d259e5f8df97 --conditions A_noref --check-off-parity --processes 4 --parallel 2` (`5` runs total, `442.13 s` wall-clock, `PASS`):

- **Bit-exact OFF parity (`w18_0500_lse_fiora_v2` branch vs `main`):** `all_equal = true`, `rows = 100`, **`max_abs_diff = 0.0`**, `0` mismatches.
- **Live ON TIMS Bench (`1` mol: `ev-054ce0e8ddfa13d8`):** `MRR = 1.0`, `Hit@1 = 1.0`, `rank1_harm_count = 0`, peak RSS `15.69 GB`, `idf_modcos_ana` `mode="armC_sqrt_mz_keep1"`, `w=0.35`, `100` rows covered, `max_abs_std_ratio_err = 0.0`, `keep1.active = true` (`molecules_locked = 1`, `molecules_capped = 0`), `13.6 s`; `extlib_gapfill` loaded `41,798` spectra / `5,223` keys (`SHA-256 7d2efe90…`) in `0.495 s`.
- **Live ON Enveda (`2` mols: `ev-6d9c1e40b1f17c76`, `ev-7405d259e5f8df97` — pinning real capping):** `MRR = 0.75` (exact match vs base `0.75`), `rank1_harm_count = 0`, peak RSS `15.69 GB`, `idf_modcos_ana` `186` rows covered, `max_abs_std_ratio_err = 1.11e-16`, **`keep1.active = true` (`molecules_locked = 2`, `molecules_capped = 1`)**, `9.72 s`; `extlib_gapfill` loaded `41,798` spectra / `5,223` keys in `1.418 s`. On `ev-6d9c1e40b1f17c76`, `apply_keep1_projection` actively capped the library-promoted row (`JDCPEKQWFDWQLI`, `25.225526 -> 25.574309 = 25.574359 - 5.005e-5`) strictly below the locked non-promoted score leader (`NODILNFGTFIURN`, exact `25.574359`), preserving Rank 1 (`promoted=True`) and Rank 2 while reordering `11/24` Ranks `2..25` rows; on non-promoted `ev-7405d259e5f8df97`, Rank 1 stayed identical (`max_abs_diff = 3.14e-9`) while `11/24` Ranks `2..25` rows reordered.

---

## 6. Reused Installed Assets & Offline Eval Cache Provenance

Zero new production binary weights or tables are added; both profiles reuse assets already installed read-only in `/home/dean/mass-spec/build/`:
- `build/w18b_c2a_fiora_ik14_v2/fiora_timstof_best.pt` (`128,246,563` bytes, SHA-256 `0ac0774d671446f7d07963d0367e0cfb33896ba48224038abafc3d9088ec1112`)
- `build/w18b_c2a_idf_modcos_ana/idf_tables.npz` (`244,430` bytes, SHA-256 `4c7c970edc1c6f00290e4fa5b2832058fdf98ee4fd9cb7c0744ffbfd5e4aa0b5`)
- `build/w14_t27_extlib_gapfill/extlib_gapfill_0iso.parquet` (`22,158,469` bytes, SHA-256 `7d2efe90f56280fa2dc27e6fd077213ca2392f89f1068b0032b5356fada30ecc`)

Offline `dev04_cube` evaluation cache (used only by `judge_keep1_idf_hook.py` and `eval_keep1_idf_all.py`, NOT a production input; produced by Wave 18B Exp 8):
- `/home/dean/mass-spec-w18b-c2a-idf-modcos-ana/build/w18b_c2a_idf_modcos_ana/pool01_pots.npz` (`2,411,141` bytes, SHA-256 `83642bcb7ec6d0ca6ce76c6d177a04470e87557577d81b2f8ba8cc8bda2390b6`)

*(Integrator notes from Claude Opus 5.5 high Round 2 `PASS`: the ~0.0005 difference between the `judge.py` and `eval_keep1_idf_all.py` GNPS/dev04 deltas reflects a ~0.0002 baseline difference between `judge.py`'s cube replay and `eval_keep1_idf_all.py`'s standalone reconstruction; both agree in sign and on Enveda/TIMS Bench. Offline judge, OOF, and boardsim evaluations cover `w18_0500_lse_fiora_k1idf`; `T27` `extlib_gapfill_0iso.parquet` is orthogonally verified in [`w14_t27_extlib_gapfill/README.md`](../w14_t27_extlib_gapfill/README.md) and exercised live in `fast_live_smoke_k1idf_t27.json`.)*
