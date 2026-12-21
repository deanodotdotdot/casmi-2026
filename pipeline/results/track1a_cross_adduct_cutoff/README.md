# Wave 6 Experiment W6-A (Track 1A): Asymmetric Cross-Adduct Library Promotion Cutoff

*Branch: `exp-w6a-cross-adduct` · Date: 3 December 2026 · Verdict: **`DROP`** (`INCONCLUSIVE` / noise on `judge.py`, fails W6-A kill-test guards on both `wave_d_s4_t1a` and `wave_d_s4_t1a_v2_t1c`; dev folds `0–4` only; 0 CASMI files read; 0 GPU allocated).*

## 1. Hypothesis & Mechanism

Stripped Idea #34 (Track 1A, without `MS2DeepScore 2.0`): keep exact-adduct hard-promotion cutoffs untouched (`0.75` base, `0.80` for light precursors `<= 350 Da` in `t1a_v2`, `0.90` for `e180` high_gate), and raise the promotion cutoff strictly to `cross_adduct_cutoff` (`~0.83`, swept over `[0.78, 0.80, 0.82, 0.83, 0.84, 0.86, 0.88, inf]`) ONLY when a candidate's promotion relies on a `COMPATIBLE_ADDUCTS` cross-adduct fallback (`[M+NH4]+ -> [M+H]+`, `[M-H2O+H]+ -> [M+H]+`, `[M+CH2O2-H]- -> [M-H]-`) rather than an exact-adduct visible hit passing the exact-adduct cutoff (with consistent polarity-blended exact reduction `exact_blended` when `polarity_blend < 1.0`).

Implemented cleanly behind `cross_adduct_cutoff: float | None = None` in [`pipeline/isomer_rank/library_match.py`](../../isomer_rank/library_match.py) (100% bit-exact backward compatibility when `None`), with unit and parity tests in [`pipeline/tests/test_cross_adduct_cutoff.py`](../../tests/test_cross_adduct_cutoff.py).

## 2. Diagnostic Anatomy on `dev04` (Why the Signal Is Saturated)

From [`sweep_cross_adduct_cutoff.py`](sweep_cross_adduct_cutoff.py) -> [`sweep_results.json`](sweep_results.json) across all `3,370` dev `0–4` molecules (`1,029` NP):

| Stack | Mode | Cross-Adduct-Reliant Promoted Cands | Molecules | True Answers | Breakdown by Dataset (sim quantiles) |
|---|---|---:|---:|---:|---|
| `wave_d_s4_t1a` | `noref` | `4` | `4` | `0` | `enveda`: 1 (`0.7791`); `public_np`: 2 (`0.7535, 0.7795`); `gnps`: 1 (`0.8883`) |
| `wave_d_s4_t1a` | `twins` | `13` | `12` | **`9`** | `enveda`: 4/3m/3ans (`0.763–0.809`); `public_np`: 7/7m/5ans (`0.754–0.848`); `gnps`: 2/2m/1ans (`0.825–0.888`) |
| `wave_d_s4_t1a_v2` | `noref` | **`3`** | **`3`** | `0` | `enveda`: 1 (`0.7791`); `public_np`: 1 (`0.7795`); `gnps`: 1 (`0.8883`) |
| `wave_d_s4_t1a_v2` | `twins` | `10` | `9` | **`7`** | `enveda`: 3/2m/2ans (`0.763–0.809`); `public_np`: 5/5m/4ans (`0.772–0.848`); `gnps`: 2/2m/1ans (`0.825–0.888`) |

Across all `3,370` dev `0–4` molecules, only **3 false-positive candidates** (`1` in `enveda_0_4`, `1` in `public_np_0_4`, `1` in `gnps_0_4`) rely on `COMPATIBLE_ADDUCTS` fallback under `t1a_v2`, and only **1 single molecule** changes rank in `noref` (`+0.0005` `np_0_4`, `+0.0030` `enveda_0_4`), whereas `7` true `twins` answers rely on cross-adduct fallback (costing `-0.0017` `np_0_4 twins` and `-0.0019` `np_0_4 has_ref_twins` at `>= 0.82`).

## 3. Cutoff Sweep & 5-Fold OOF Results (`dev04`, 10,000-Rep Paired Bootstrap)

Incremental paired diffs are **identical** across all three stacks (`wave_d_s4_t1a`, `wave_d_s4_t1a_v2`, and `wave_d_s4_t1a_v2_t1c` — `batch_delta_net` does not alter the affected molecules):

| `cross_adduct_cutoff` | `np_0_4 noref` (95% CI) | `enveda_0_4 noref` (95% CI) | `enveda_light` / `timsbench` / `np_both_pol` | `np_cho noref` | `np_0_4 twins` (95% CI) | `np_0_4 has_ref_twins` (`n=916`) | Kill-Test / Judge Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `0.78`, `0.80` | `+0.0005` `[+0.0000, +0.0015]` (`+1/-0`) | `+0.0030` `[+0.0000, +0.0089]` (`+1/-0`) | `+0.0000` / `+0.0000` / `+0.0000` | `+0.0007` (`+1/-0`) | `-0.0007` `[-0.0022, +0.0000]` (`+0/-1`) | `-0.0008` `[-0.0025, +0.0000]` (`+0/-1`) | `INCONCLUSIVE` (1 mol, noise; `< +0.0050` Enveda) |
| `0.82`, **`0.83`**, `0.84`, `0.86`, `0.88`, `inf` | `+0.0005` `[+0.0000, +0.0015]` (`+1/-0`) | `+0.0030` `[+0.0000, +0.0089]` (`+1/-0`) | `+0.0000` / `+0.0000` / `+0.0000` | `+0.0007` (`+1/-0`) | **`-0.0017`** `[-0.0044, +0.0000]` (`+0/-2`) | **`-0.0019`** `[-0.0049, +0.0000]` (`+0/-2`) | **`DROP`** (`np_0_4 twins < -0.0015`; `INCONCLUSIVE` on `judge.py`) |
| **5-Fold OOF (`0–4`)** | **`+0.0000`** (`+0/-0`) | **`+0.0000`** (`+0/-0`) | **`+0.0000`** / **`+0.0000`** / **`+0.0000`** | **`+0.0000`** | **`+0.0000`** (`+0/-0`) | **`+0.0000`** (`+0/-0`) | **`DROP`** (selects `base` on 4/5 folds; zero OOF gain) |

- **Official `judge.py cube --tier dev04` records:**
  - [`judge_cube_dev04_t1a_083.json`](judge_cube_dev04_t1a_083.json): `wave_d_s4_t1a + cross_adduct_cutoff=0.83` vs `wave_d_s4_t1a` -> **`INCONCLUSIVE`** (`np_0_4 noref +0.0005 [+0.0000, +0.0015] (+1/-0)`, `enveda_0_4 noref +0.0030 [+0.0000, +0.0089] (+1/-0)`, `np_0_4 twins -0.0017 [-0.0044, +0.0000] (+0/-2)`, `nolib +0.0000`).
  - [`judge_cube_dev04_t1a_v2_t1c_083_vs_t1a.json`](judge_cube_dev04_t1a_v2_t1c_083_vs_t1a.json): `wave_d_s4_t1a_v2_t1c + cross_adduct_cutoff=0.83` vs `wave_d_s4_t1a` (paired delta over `wave_d_s4_t1a_v2_t1c` in `sweep_results.json` is identical: `+0.0005` `np_0_4 noref`, `-0.0017` `np_0_4 twins`, `-0.0019` `has_ref_twins`, `+0.0000` 5-fold OOF).

## 4. Conclusion & Graveyard Recommendation

**Verdict: `DROP` on both `wave_d_s4_t1a` and `wave_d_s4_t1a_v2_t1c`.**

Raising the promotion cutoff on `COMPATIBLE_ADDUCTS` cross-adduct fallbacks does not solve residual library false promotions (confirming the residual diagnosis in `track1a_library_v2/README.md`: only `~1%` of residual FPs come from cross-adduct fallback, vs `~1.9%` of TPs). At `>= 0.82` it trips the `np_0_4 twins < -0.0015` guard (`-0.0017`, `has_ref_twins -0.0019`), at `0.78–0.80` it moves only 1 molecule (`+0.0005`, `INCONCLUSIVE`), and 5-fold OOF gain is identically `+0.0000`. Do not wire into `pipeline/config.py` or profiles, and do not read CASMI.
