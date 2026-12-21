# Wave 2 Stacked Stack: `wave_d_s4_t1a_v2_t1c` & `wave_d_s4_t1a_v2_t1c_t2a`

*Branch: `exp-w2-wire-stack` · Date: 2 December 2026 · Verdict: **`KEEP`** (dev folds `0–4`; 0 CASMI files read; 0 GPU allocated; 0 Kaggle uploads).*

## 1. Summary & Production Wiring

Wired Track 1C (`pipeline/isomer_rank/batch_delta_net.py`, `RECOMMENDED_CONFIG`) cleanly as a single opt-in boolean option `batch_delta_net: bool = False` (`notebook_const="BATCH_DELTA_NET"`) across:
- [`pipeline/config.py`](../../config.py) (`992` lines, strictly `< 1000` invariant limit)
- [`pipeline/deploy/notebook.py`](../../deploy/notebook.py) (`BATCH_DELTA_NET = False`)
- [`pipeline/isomer_rank/stage.py`](../../isomer_rank/stage.py) (strict boolean validation + `bdn_cache` reuse across `extra_hides`)
- [`pipeline/isomer_rank/fusion.py`](../../isomer_rank/fusion.py) (`apply_batch_delta_net_post_stage` right before `order_and_cut` and `virtual_np_stage.apply_virtual_np_post_stage`, loading SMILES only for in-scope / promoted rows, never overriding library promotion, matching `batch_delta_net.apply_batch_delta_network(..., RECOMMENDED_CONFIG)` with `max_abs_diff = 0.0`)

Shipped two declarative profiles:
- [`pipeline/profiles/wave_d_s4_t1a_v2_t1c.json`](../../profiles/wave_d_s4_t1a_v2_t1c.json) (`wave_d_s4_t1a_v2` + `batch_delta_net: true`)
- [`pipeline/profiles/wave_d_s4_t1a_v2_t1c_t2a.json`](../../profiles/wave_d_s4_t1a_v2_t1c_t2a.json) (`wave_d_s4_t1a_v2` + `batch_delta_net: true` + Track 2A `virtual_np_*` options from `wave_d_s4_t1a_t2a.json`)

When `batch_delta_net=False` (default), all legacy profiles (`wave_d_s4`, `wave_d_s4_t1a`, `wave_d_s4_t1a_t2a`, `wave_d_s4_t1a_v2`) remain bit-for-bit unchanged.

## 2. Official `dev04_cube` Additive Stacking (`judge.py cube --tier dev04`)

Evaluated via [`stacked_cube_hook.py`](stacked_cube_hook.py) (`apply_t1a_v2_library` → `batch_delta_net.cube_hook_recommended`):
- **vs `wave_d_s4_t1a`** ([`judge_cube_vs_t1a.json`](judge_cube_vs_t1a.json)): **`KEEP`** — `np_0_4 noref +0.0157 [+0.0104, +0.0215]` (`+58/-5`, Top-1 `596 → 621`), all guards pass.
- **vs `wave_d_s4_t1a_v2`** ([`judge_cube_vs_t1a_v2.json`](judge_cube_vs_t1a_v2.json), [`eval_vs_t1a_v2.py`](eval_vs_t1a_v2.py)): **`KEEP`** — `np_0_4 noref +0.0028 [-0.0002, +0.0060]` (`+15/-5`), `enveda_0_4 +0.0022`, `dev_0_4 +0.0025 [+0.0011, +0.0041]`, all guards pass.

| Mode / Slice | N | `t1a_v2` vs `t1a` | `t1c` vs `t1a` | **Stacked vs `t1a`** | **Stacked vs `t1a_v2`** | Interaction `Δ` | Top-1 (`t1a → stacked`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `noref` `np_0_4` | 1,029 | `+0.0128` | `+0.0028` | **`+0.0157`** `[+0.0104, +0.0215]` | **`+0.0028`** (`+15/-5`) | `+0.0001` | `596 → 621` |
| `noref` `enveda_0_4` | 168 | `+0.0215` | `+0.0022` | **`+0.0237`** `[+0.0054, +0.0438]` | **`+0.0022`** (`+3/-1`) | `+0.0000` | `124 → 131` |
| `noref` `enveda_light_le348` | 79 | `+0.0433` | `-0.0084` | **`+0.0349`** `[-0.0000, +0.0728]` | `-0.0084` (`+0/-1`) | `+0.0000` | `57 → 62` |
| `noref` `timsbench` | 17 | `+0.0000` | `+0.0000` | **`+0.0000`** `[+0.0000, +0.0000]` | `+0.0000` (`+0/-0`) | `+0.0000` | `14 → 14` |
| `noref` `public_np_0_4` | 844 | `+0.0114` | `+0.0030` | **`+0.0144`** `[+0.0092, +0.0201]` | **`+0.0030`** (`+12/-4`) | `+0.0000` | `458 → 476` |
| `noref` `gnps_0_4` | 2,341 | `+0.0013` | `+0.0024` | **`+0.0037`** `[+0.0019, +0.0057]` | **`+0.0024`** (`+53/-22`) | `+0.0000` | `1235 → 1248` |
| `noref` `dev_0_4` | 3,370 | `+0.0048` | `+0.0025` | **`+0.0074`** `[+0.0053, +0.0096]` | **`+0.0025`** (`+68/-27`) | `+0.0001` | `1831 → 1869` |
| `noref` `np_cho` | 717 | `+0.0135` | `+0.0038` | **`+0.0174`** `[+0.0107, +0.0246]` | **`+0.0038`** (`+14/-5`) | `+0.0001` | `348 → 366` |
| `noref` `np_chno` | 277 | `+0.0126` | `+0.0006` | **`+0.0132`** `[+0.0048, +0.0235]` | **`+0.0006`** (`+1/-0`) | `+0.0000` | `222 → 229` |
| `noref` `np_both_polarities` | 511 | `+0.0153` | `+0.0028` | **`+0.0181`** `[+0.0103, +0.0266]` | **`+0.0028`** (`+8/-3`) | `+0.0000` | `283 → 296` |
| `noref` `dev_pubchem_only` | 501 | `+0.0010` | `+0.0010` | **`+0.0020`** `[-0.0006, +0.0054]` | **`+0.0010`** (`+8/-3`) | `+0.0000` | `307 → 309` |
| `twins` `np_0_4` | 1,029 | `-0.0006` | `+0.0018` | **`+0.0017`** `[-0.0033, +0.0066]` | **`+0.0023`** (`+11/-3`) | `+0.0005` | `726 → 730` |
| `twins` `enveda_0_4` | 168 | `-0.0006` | `+0.0062` | **`+0.0055`** `[-0.0010, +0.0151]` | **`+0.0062`** (`+3/-0`) | `-0.0001` | `151 → 153` |
| `twins` `dev_0_4` | 3,370 | `-0.0018` | `+0.0022` | **`+0.0006`** `[-0.0017, +0.0029]` | **`+0.0024`** (`+62/-23`) | `+0.0002` | `2077 → 2081` |
| `nolib` `np_0_4` | 1,029 | `+0.0000` | `+0.0026` | **`+0.0026`** `[-0.0008, +0.0062]` | **`+0.0026`** (`+15/-6`) | `+0.0000` | `682 → 687` |
| `nolib` `dev_0_4` | 3,370 | `+0.0000` | `+0.0025` | **`+0.0025`** `[+0.0008, +0.0043]` | **`+0.0025`** (`+72/-33`) | `+0.0000` | `2009 → 2022` |

Track 1A Phase 2 and Track 1C stack with zero interference (`|interaction| <= 0.0001` on `noref`, `+0.0005` positive synergy on `np_0_4 twins`, exact `0.0000` on `nolib`).

## 3. Live `timsbench` Parity & Local 5-Molecule `test.parquet` Smoke

Run via [`run_live_timsbench_and_smoke.py`](run_live_timsbench_and_smoke.py) (records: [`live_timsbench_and_smoke.json`](live_timsbench_and_smoke.json), [`judge_dirs_timsbench.json`](judge_dirs_timsbench.json)):
- **Live `timsbench_plant_standards` parity (`wave_d_s4_t1a_v2_t1c` vs `judge_cube_vs_t1a.json` and `wave_d_s4_t1a_v2`):** exact `+0.0000` (`+0/-0`) across all 3 modes — `noref` `0.9118` (T1 `14→14`), `twins` `1.0000` (T1 `17→17`), `nolib` `0.9412` (T1 `15→15`); Track 1C ran in `0.07–0.15 s` (`10` anchors, `3` queries updated).
- **Track 1C + Track 2A (`wave_d_s4_t1a_v2_t1c_t2a`) safety on live `timsbench`:** `H_top1=0` (Top-1 100% identical to `wave_d_s4_t1a_v2_t1c` across `noref`/`twins`/`nolib`), `min_place=4` enforced, library promotions preserved.
- **Kaggle config round-trip parity (local dry run, NO upload):** both `wave_d_s4_t1a_v2_t1c` (`34` stack options) and `wave_d_s4_t1a_v2_t1c_t2a` (`35` stack options) load in `kaggle_mode=True` and round-trip through `kaggle_upload.notebook_source(...)` + `notebook.stack_options()` with zero dropped options.
- **Local 5-molecule `test.parquet` end-to-end smoke (`wave_d_s4_t1a_v2_t1c_t2a`):** `5/5` stratified competition molecules (`m_005e53`, `m_00b5aa`, `m_0259d4`, `m_06e13d`, `m_0f05e7`) completed cleanly in `133.0 s` (`0` fallbacks, `500` ranked rows, Track 1C `0.04 s`, Track 2A `19.2 s`, schema-checked `submission.csv`).

## 4. Files Outside Git Required on `main`

None (`0` new checkpoints, tables, or caches required in `/home/dean/mass-spec/build/`). Both Track 1A Phase 2 and Track 1C already passed their locked external CASMI checks on `main`.
