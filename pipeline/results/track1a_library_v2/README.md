# Track 1A Phase 2: Safer Hard-Promotion Library Rule (`wave_d_s4_t1a_v2`)

*Branch: `exp-w1-t1a-lib-v2` · Date: 2 December 2026 · Verdict: **`KEEP`** (dev folds `0–4`; 0 CASMI files read; 0 GPU allocated).*

## 1. Residual Diagnosis on `wave_d_s4_t1a`

On `wave_d_s4_t1a` (`library_cutoff=0.75`, `library_min_matched=4`, `library_polarity_blend=0.75`, `e180 high_gate 0.90/mm4`), residual library wrong promotions still cost **`-0.0508`** MRR@25 on `np_0_4` (`121` harmed molecules), **`-0.0605`** on `enveda_0_4`, **`-0.0770`** on `enveda_light_le348`, **`-0.0592`** on `np_cho`, and **`-0.0631`** on `np_both_polarities`.

Diagnostic inspection of all `284` residual false-positive (`noref`) vs `483` true-positive (`twins`) promoted `np_0_4` candidates ([`diagnose_residual.py`](diagnose_residual.py)) showed:

1. **Cross-adduct, intensity coverage, and sqrt-cosine are already saturated by `t1a`:** Among residual FPs, `0.0%` have `best_cos < 0.70` (median `0.898`), `0.0%` miss the query base peak, only `1.4%` have `min_int_frac < 0.70`, and only `1.1%` (`3/284`) are cross-adduct matches (vs `1.9%` of TPs).
2. **Same-polarity multi-spectrum / multi-adduct blending hurts true hits more than FPs:** In `twins`, `same_pol_add_min < 0.40` occurs in `66.4%` of TPs vs `46.3%` of FPs (median `0.155` vs `0.418`), because different adducts (`[M+Na]+`, `[M-H2O+H]+`) or collision energies within the same polarity legitimately fragment differently.
3. **Two orthogonal physical signals cleanly separate residual FPs from TPs:**
   - **Dual-metric unweighted linear fragment cosine floor (`min_linear_cosine = 0.50`):** Weighted spectral entropy compresses peak intensities (`p^(0.25 + 0.25*S)`), allowing isomers with mismatched base-peak intensities (or contradictory opposite-polarity spectra) to score moderately high in entropy while scoring `< 0.50` in unweighted linear fragment cosine (`sum(a*b) / (||a||_2 ||b||_2)`). Alone, `min_linear_cosine = 0.50` gains `+0.0054` on `np_0_4 noref` (`+0.0078` CHO, `+0.0090` both polarities) while *improving* `np_0_4 twins` (`+0.0010`), `np_0_4 has_ref_twins` (`+0.0006`), and sparse `has_ref_twins` (`+0.0018`).
   - **Light-precursor promotion cutoff (`light_cutoff = 0.80` for `min(precursor_mz) <= 350.0 Da`):** Lighter molecules have fewer fragment peaks and smaller fragmentation space, causing structural isomers to collide more frequently in `[0.75, 0.80)`. The effect is smooth across mass thresholds from `300 Da` to `400 Da` (`PASS_ALL` at `300, 325, 348, 375, 400 Da` with `twins enveda_0_4 = +0.0000`), and uses `spectra["precursor_mz"]` directly inside `library_match.py`.

## 2. Mechanism Ablation Summary (Dev Folds `0–4`, vs `wave_d_s4_t1a`)

From [`prototype_v2_rules.py`](prototype_v2_rules.py) and [`check_candidates.py`](check_candidates.py):

| Mechanism / Rule | `np_0_4` `noref` | `enveda_light` `noref` | `np_cho` `noref` | `np_both_pol` `noref` | `np_0_4` `twins` | `enveda_0_4` `twins` | `np_0_4` `has_ref_twins` | Gate Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `metric=hybrid, cutoff=0.80` | `+0.0080` | `+0.0053` | `+0.0092` | `+0.0067` | `-0.0035` | `-0.0030` | `-0.0039` | FAIL (`EL, TW`) |
| `same_pol_spec_blend=0.85` | `+0.0062` | `+0.0148` | `+0.0067` | `+0.0035` | `-0.0032` | `-0.0079` | `-0.0038` | FAIL (`EL, TW, TWE`) |
| `no_cross_adduct` | `+0.0005` | `+0.0000` | `+0.0007` | `+0.0000` | `-0.0017` | `+0.0000` | `-0.0019` | FAIL (`EL, NP, CHO, BP`) |
| `min_int_frac=0.80` | `+0.0138` | `+0.0064` | `+0.0175` | `+0.0221` | `-0.0055` | `-0.0060` | `-0.0062` | FAIL (`EL, TW, TWE`) |
| `min_matched=5` (hard) | `+0.0017` | `+0.0000` | `+0.0024` | `+0.0019` | `-0.0016` | `+0.0000` | `-0.0018` | FAIL (`EL, NP`) |
| `min_linear_cosine=0.50` only | `+0.0054` | `+0.0064` | `+0.0078` | `+0.0090` | `+0.0010` | `-0.0006` | `+0.0006` | FAIL (`EL`) |
| `light_cutoff=0.80` (`<=350 Da`) only | `+0.0089` | `+0.0433` | `+0.0078` | `+0.0083` | `-0.0006` | `+0.0000` | `-0.0007` | **PASS_ALL** |
| **`min_linear_cosine=0.50` + `light_cutoff=0.80` (`<=350 Da`)** | **`+0.0128`** | **`+0.0433`** | **`+0.0135`** | **`+0.0153`** | **`-0.0006`** | **`-0.0006`** | **`-0.0012`** | **PASS_ALL (Selected)** |

## 3. Official Judge Results (Dev Folds `0–4`, 10,000-Rep Paired Bootstrap)

Run via official `judge.py cube --tier dev04 --baseline wave_d_s4_t1a --preset wave_d_s4_t1a --hook pipeline.results.track1a_library_v2.t1a_v2_cube_hook:apply_t1a_v2_library` ([`t1a_v2_cube_hook.py`](t1a_v2_cube_hook.py), record [`judge_cube_dev04.json`](judge_cube_dev04.json)):

- **Verdict:** **`KEEP`** (`NP04 noref +0.0128 with 95% CI [+0.0085, +0.0176] > 0 and all guards pass`)

| Mode / Slice | N | `wave_d_s4_t1a` | `t1a_v2` | Paired Diff | 95% CI | Better / Worse | Top-1 | Roadmap 1A Gate |
|---|---:|---:|---:|---:|---|---|---:|---|
| **`noref` `np_0_4`** | 1,029 | 0.7025 | 0.7153 | **`+0.0128`** | `[+0.0085, +0.0176]` | `+43 / -0` | `596 → 616` | `>= +0.005` **PASS (2.6×)** |
| **`noref` `enveda_0_4`** | 168 | 0.8353 | 0.8569 | **`+0.0215`** | `[+0.0075, +0.0382]` | `+10 / -0` | `124 → 130` | Guard **PASS** |
| **`noref` `enveda_light_le348`** | 79 | 0.8349 | 0.8782 | **`+0.0433`** | `[+0.0148, +0.0781]` | `+8 / -0` | `57 → 63` | `>= +0.015` **PASS (2.9×)** |
| **`noref` `timsbench`** | 17 | 0.9118 | 0.9118 | **`+0.0000`** | `[+0.0000, +0.0000]` | `+0 / -0` | `14 → 14` | Guard **PASS** |
| **`noref` `public_np_0_4`** | 844 | 0.6718 | 0.6832 | **`+0.0114`** | `[+0.0070, +0.0163]` | `+33 / -0` | `458 → 472` | — |
| **`noref` `gnps_0_4`** | 2,341 | 0.6199 | 0.6212 | **`+0.0013`** | `[+0.0004, +0.0024]` | `+10 / -0` | `1235 → 1240` | — |
| **`noref` `dev_0_4`** | 3,370 | 0.6451 | 0.6499 | **`+0.0048`** | `[+0.0033, +0.0065]` | `+53 / -0` | `1831 → 1856` | — |
| **`noref` `dev_pubchem_only`** | 501 | 0.7009 | 0.7019 | **`+0.0010`** | `[+0.0000, +0.0030]` | `+1 / -0` | `307 → 308` | `>= -0.005` **PASS** |
| **`noref` `np_cho`** | 717 | 0.6322 | 0.6458 | **`+0.0135`** | `[+0.0083, +0.0194]` | `+36 / -0` | `348 → 361` | CI > 0 **PASS** |
| **`noref` `np_chno`** | 277 | 0.8692 | 0.8818 | **`+0.0126`** | `[+0.0036, +0.0217]` | `+7 / -0` | `222 → 229` | `>= -0.003` **PASS** |
| **`noref` `np_both_polarities`** | 511 | 0.6986 | 0.7139 | **`+0.0153`** | `[+0.0087, +0.0228]` | `+25 / -0` | `283 → 294` | CI > 0 **PASS** |
| **`twins` `np_0_4`** | 1,029 | 0.7848 | 0.7843 | **`-0.0006`** | `[-0.0053, +0.0039]` | `+14 / -10` | `726 → 726` | `>= -0.003` **PASS** |
| **`twins` `enveda_0_4`** | 168 | 0.9289 | 0.9283 | **`-0.0006`** | `[-0.0018, +0.0000]` | `+0 / -1` | `151 → 151` | `>= -0.003` **PASS** |
| **`twins` `timsbench`** | 17 | 1.0000 | 1.0000 | **`+0.0000`** | `[+0.0000, +0.0000]` | `+0 / -0` | `17 → 17` | — |
| **`twins` `gnps_0_4`** | 2,341 | 0.6509 | 0.6486 | **`-0.0023`** | `[-0.0042, -0.0007]` | `+3 / -10` | `1351 → 1343` | — |
| **`nolib` `dev_0_4`** | 3,370 | 0.6781 | 0.6781 | **`+0.0000`** | `[+0.0000, +0.0000]` | `+0 / -0` | `2009 → 2009` | 0% weight change |

### `has_ref_twins` & Fold-by-Fold Stability ([`eval_has_ref_twins_and_parity.py`](eval_has_ref_twins_and_parity.py), [`v2_details.json`](v2_details.json))

| Slice | N | `wave_d_s4_t1a` | `t1a_v2` | Paired Diff | 95% CI | Better / Worse |
|---|---:|---:|---:|---:|---|---|
| `np_0_4` `has_ref_twins` | 916 | 0.8146 | 0.8134 | **`-0.0012`** | `[-0.0063, +0.0037]` | `+13 / -10` |
| `enveda_0_4` `has_ref_twins` | 165 | 0.9398 | 0.9391 | **`-0.0006`** | `[-0.0018, +0.0000]` | `+0 / -1` |
| `public_np_0_4` `has_ref_twins` | 734 | 0.7822 | 0.7809 | **`-0.0013`** | `[-0.0077, +0.0048]` | `+13 / -9` |
| `dev_0_4` `has_ref_twins` | 2,001 | 0.8745 | 0.8713 | **`-0.0032`** | `[-0.0064, -0.0002]` | `+16 / -20` |
| `dev_0_4` sparse `has_ref_twins` (`mp <= 8`) | 408 | 0.7299 | 0.7282 | **`-0.0017`** | `[-0.0069, +0.0030]` | `+5 / -3` |

- **Fold-by-fold `np_0_4` `noref` diffs (all 5 folds positive):** `f0: +0.0174`, `f1: +0.0110`, `f2: +0.0111`, `f3: +0.0177`, `f4: +0.0064`.
- **Fold-by-fold `np_0_4` `twins` diffs:** `f0: +0.0058`, `f1: -0.0012`, `f2: +0.0004`, `f3: -0.0053`, `f4: -0.0027`.
- **Note on `dev_pubchem_only twins`:** `-0.0104` (`+0/-8`, all in `gnps_0_4` synthetic light molecules with `0.75–0.80` entropy matches), while `dev_pubchem_only noref` is `+0.0010` (`+1/-0`).

## 4. Live End-to-End `stage.run` + `judge.py dirs` Parity (`timsbench_plant_standards`)

Run live via [`run_live_timsbench.py`](run_live_timsbench.py) (`spectra` → `formula` → `formula_rank` → `formula_to_isomer` → `isomer_rank` with `profile="wave_d_s4_t1a"` vs `profile="wave_d_s4_t1a_v2"` and `extra_hides` for `noref`/`twins`/`nolib`), judged by `judge.py dirs --baseline-profile wave_d_s4_t1a` ([`judge_dirs_timsbench.json`](judge_dirs_timsbench.json)):
- **Backward-compatibility parity (`wave_d_s4_t1a` live vs frozen `wave_d_s4_t1a`):** exact `+0.0000` (`+0/-0`) across `noref` (`0.9118`, T1 `14→14`), `twins` (`1.0000`, T1 `17→17`), and `nolib` (`0.9412`, T1 `15→15`).
- **`wave_d_s4_t1a_v2` live vs `judge_cube_dev04.json`:** exact parity across all three modes — `noref` `0.9118 → 0.9118 (+0.0000, +0/-0, T1 14→14; promoted 2→1)`, `twins` `1.0000 → 1.0000 (+0.0000, +0/-0, T1 17→17; promoted 13→9)`, `nolib` `0.9412 → 0.9412 (+0.0000)`.

## 5. Locked External Check (`CASMI 2022 transfer` & `CASMI 2017`, Single Read, Zero Tuning)

Cleared by independent reviewer `rev-t1a-v2` (`VERDICT: PASS` at HEAD `f8fa7981` / code `c70711b3`, recorded in [`reviewer_pass_record.md`](reviewer_pass_record.md)). Run live via [`run_casmi_external.py`](run_casmi_external.py) (`wave_d_s4_t1a` vs `wave_d_s4_t1a_v2`, `noref`/`twins`/`nolib`), judged by `judge.py dirs --casmi-locked` ([`judge_casmi_external.json`](judge_casmi_external.json)) with `has_ref_twins` computed by [`summarize_casmi_external.py`](summarize_casmi_external.py) ([`casmi_has_ref_twins.json`](casmi_has_ref_twins.json)):

| Dataset / Mode / Stratum | N | `wave_d_s4_t1a` | `wave_d_s4_t1a_v2` | Paired Diff | 95% CI | Better / Worse | Top-1 |
|---|---:|---:|---:|---:|---|---|---:|
| **`casmi2022_transfer` `noref` `all`** | 467 | 0.5202 | 0.5232 | **`+0.0030`** | `[+0.0004, +0.0068]` | `+5 / -0` | `188 → 190` |
| **`casmi2022_transfer` `noref` `unseen_noref`** | 372 | 0.4581 | 0.4619 | **`+0.0038`** | `[+0.0005, +0.0085]` | `+5 / -0` | `124 → 126` |
| **`casmi2022_transfer` `noref` `unseen_noref_annotated` (key171)** | 171 | 0.5614 | 0.5687 | **`+0.0073`** | `[+0.0000, +0.0175]` | `+4 / -0` | `72 → 74` |
| **`casmi2022_transfer` `noref` `unseen_noref_pubchem_only` (pubchem_201)** | 201 | 0.3702 | 0.3710 | **`+0.0008`** | `[+0.0000, +0.0025]` | `+1 / -0` | `52 → 52` |
| **`casmi2022_transfer` `twins` `all`** | 467 | 0.5333 | 0.5349 | **`+0.0016`** | `[-0.0028, +0.0059]` | `+5 / -1` | `198 → 199` |
| **`casmi2022_transfer` `twins` `has_ref_twins`** | 81 | 0.8630 | 0.8547 | **`-0.0082`** | `[-0.0247, +0.0000]` | `+0 / -1` | `66 → 65` |
| **`casmi2022_transfer` `nolib` `all`** | 467 | 0.5328 | 0.5328 | **`+0.0000`** | `[+0.0000, +0.0000]` | `+0 / -0` | `196 → 196` |
| **`casmi2017` `noref` `all`** | 164 | 0.6984 | 0.7012 | **`+0.0028`** | `[+0.0005, +0.0062]` | `+4 / -0` | `96 → 96` |
| **`casmi2017` `noref` `unseen_noref`** | 20 | 0.5659 | 0.5659 | **`+0.0000`** | `[+0.0000, +0.0000]` | `+0 / -0` | `8 → 8` |
| **`casmi2017` `twins` `all`** | 164 | 0.7404 | 0.7373 | **`-0.0030`** | `[-0.0091, +0.0000]` | `+0 / -1` | `106 → 105` |
| **`casmi2017` `twins` `has_ref_twins`** | 135 | 0.7835 | 0.7798 | **`-0.0037`** | `[-0.0111, +0.0000]` | `+0 / -1` | `95 → 94` |
| **`casmi2017` `nolib` `all`** | 164 | 0.7251 | 0.7251 | **`+0.0000`** | `[+0.0000, +0.0000]` | `+0 / -0` | `102 → 102` |

**Interpretation:** On `casmi2022_transfer`, `wave_d_s4_t1a_v2` gains in BOTH `noref` (`+0.0030`, 95% CI strictly `> 0`, `key171 +0.0073`, `pubchem_201 +0.0008`, `0` harmed) AND `twins` (`+0.0016`, `+5/-1`), with only 1 molecule lost in `has_ref_twins` (`-0.0082`, `+0/-1`). On `casmi2017` (legacy QTOF/Orbitrap), `noref` gains `+0.0028` (`+4/-0`, 95% CI strictly `> 0`) while `has_ref_twins` loses only 1 molecule out of 135 (`-0.0037`, `+0/-1`) — cleanly avoiding Phase 1's `-0.0520` (`+5/-13`) cross-instrument `has_ref_twins` drop.

## 6. Production Wiring & Tests

- **Config, stage, notebook & profile:** `pipeline/config.py` (`library_light_cutoff=None`, `library_light_precursor_mz=350.0`, `library_min_linear_cosine=0.0`), `pipeline/isomer_rank/library_match.py`, `pipeline/isomer_rank/stage.py`, `pipeline/isomer_rank/fusion.py`, `pipeline/deploy/notebook.py`, and `pipeline/profiles/wave_d_s4_t1a_v2.json`.
- **Tests:** `pipeline/tests/test_library_v2_rule.py`, `pipeline/tests/test_library_safe_rule.py`, `pipeline/tests/test_repo_invariants.py`, and `scripts/run_tests.sh full`.
- **No external non-git files required** (zero new checkpoints or caches).
