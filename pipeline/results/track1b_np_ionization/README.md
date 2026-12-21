# Track 1B — Natural-Product Physicochemical Ionization Propensity (`APRIOR v2`) on `wave_d_s4_t1a`

**Verdict: NOT KEPT** (fails Roadmap 1B gate of `enveda_0_4 >= +0.003` and `np_0_4 >= +0.003` in both `noref` and `nolib`; Place 1 free reads `INCONCLUSIVE` on `np_0_4` `+0.0015` / `enveda_0_4` `+0.0000`; Place 1 protected reads `KEEP` on `np_0_4` `+0.0011` / `enveda_0_4` `+0.0000`).

- **Branch:** `exp-w2-t1b-np-ion`
- **Code:** [`pipeline/aprior/np_ionization.py`](../../aprior/np_ionization.py), [`pipeline/tests/test_np_ionization.py`](../../tests/test_np_ionization.py)
- **Scripts:** [`train_np_ion.py`](train_np_ion.py), [`eval_oof_cube.py`](eval_oof_cube.py)
- **Records:** [`leakage_audit.json`](leakage_audit.json), [`training_metrics.json`](training_metrics.json), [`oof_sweep.json`](oof_sweep.json), [`judge_cube_dev04.json`](judge_cube_dev04.json) (Place 1 free), [`judge_cube_dev04_keep1.json`](judge_cube_dev04_keep1.json) (Place 1 protected), [`summary.json`](summary.json)
- **External CASMI sets read:** **0** (strictly `dev04` folds 0–4 only). **GPU compute:** `0 CU` (CPU-only).

## 1. Hypothesis & Design (Fixing Both Earlier Flat Runs)

Two prior APRIOR attempts read flat (`+0.0003` at Wave D merge; `adduct_propensity.md` on 18 Nov 2026) because:
1. `adduct_propensity.md` trained a 2,048-bit Morgan logistic regression solely on synthetic `enveda-180` (which contains only **8 CHO molecules out of 182,941**) and summed 9 adducts including noisy positive `Na`/`K`/`NH4`.
2. `pipeline/aprior/scorer.py` scored only observed adducts (`mean log P(c | S)`) with zero absent-adduct signal (`log(1 - P(neg | S))`).

`APRIOR v2` fixes both flaws cleanly:
- **Zero-leakage systematic multi-polarity natural-product training set:** 54,003 unique molecules (**5,679 CHO**, 710× more CHO than `enveda-180`) from 8 systematic multi-polarity libraries (`pluskal_ms2`, `riken`, `mona`, `massbank`, `msdial`, `multims2`, `cbio_inhouse`, `utrecht_endogenous`), strictly excluding all 17,045 keys from `final_slice_t1.txt`, `exclude_keys.txt`, `exclude_alias_keys.txt`, `identity_registry.parquet`, and `dev04_cube` answers (**0 overlaps**, **0 CASMI files read**; see [`leakage_audit.json`](leakage_audit.json)).
- **40 low-DOF physicochemical acid/base & ionization features:** 20 SMARTS functional-group counts (carboxylic acid, carboxylate, phenol OH, catechol, aliphatic OH, enol/beta-dicarbonyl, enol OH, ester, lactone, ketone, aldehyde, ether, primary/secondary/tertiary aliphatic amines, aromatic N, amide N, quaternary N, nitro, sulfonic/phosphoric acid, sugar ring) + 20 physicochemical/elemental descriptors (zero Morgan fingerprint bits).
- **Calibrated pure-NumPy JSON models:** Both L2 Logistic Regression (2.2 KB) and shallow regularized GBDT (`max_depth=4`, 227 KB) with Platt calibration on 5-fold OOF logits, probability clipping `p in [0.05, 0.95]`, and tempered absent-adduct weight `alpha in {0.0, 0.25, 0.5, 1.0}`.

## 2. Ionization Prediction Quality (Strong, Well-Calibrated Signal)

All Platt temperatures finished cleanly in `[0.91, 1.02]` (far from clamp bounds `[0.1, 10.0]`), and GBDT ECE was `< 0.005` on every head. On held-out natural products, `APRIOR v2` GBDT beats `adduct_propensity.md` (`0.77` for `[M-H]-` and `[M+CH2O2-H]-` on Enveda NPs):

| Head | Train 5-fold OOF AUC (all / CHO) | GBDT ECE | Enveda NPs AUC (all `n=169` / CHO `n=89`) | Public NPs AUC (all `n=851` / CHO `n=631`) |
|---|---:|---:|---:|---:|
| `has_neg_mode` | `0.8775` / `0.8506` | `0.0048` | `0.7994` / `0.7944` | `0.8033` / `0.7868` |
| `has_pos_mode` | `0.9165` / `0.7981` | `0.0020` | `0.6589` / `0.6515` | `0.6909` / `0.6486` |
| `neg_mh` (`[M-H]-`) | `0.8867` / `0.8719` | `0.0049` | **`0.8343`** / **`0.8389`** | **`0.8095`** / **`0.8077`** |
| `neg_formate` (`[M+CH2O2-H]-`) | `0.8659` / `0.8990` | `0.0026` | **`0.8576`** / **`0.8391`** | `0.7142` / `0.6810` |
| `pos_h2o` (`[M-H2O+H]+`) | `0.8945` / `0.8242` | `0.0014` | `0.6940` / `0.6310` | **`0.8380`** / **`0.8183`** |
| `pos_mh` (`[M+H]+`) | `0.9175` / `0.7642` | `0.0023` | — | — |

## 3. Official `judge.py cube` Results vs `wave_d_s4_t1a` (`dev04`)

Across all 128 swept configurations (2 models × 4 formulations × 4 `alpha` × 2 centerings × 2 `keep1`), strict 5-fold OOF CV on `np_0_4` (`noref`, `weight >= 0`, `0%` spectral shrinkage, never fit on GNPS) selected `gbdt`, `adduct_targeted`, `alpha=1.0`, `center=shortlist`, `w=0.2` on all 5 folds (`{"0": 0.2, "1": 0.2, "2": 0.2, "3": 0.2, "4": 0.2}`).

### Primary: Place 1 Free (`keep1=False`, per Roadmap 1B; [`judge_cube_dev04.json`](judge_cube_dev04.json))
- **Judge verdict:** **`INCONCLUSIVE`** (`np_0_4` `noref` `+0.0015 [-0.0002, +0.0034]`, `+24/-11`, T1 `596->597`)

| Slice | Mode | Base | Var | Diff | 95% CI | +/- | T1 `b->v` |
|---|---|---:|---:|---:|---|---|---|
| `np_0_4` (`n=1029`) | `noref` | `0.7025` | `0.7040` | **`+0.0015`** | `[-0.0002, +0.0034]` | `+24/-11` | `596->597` |
| `np_0_4` (`n=1029`) | `nolib` | `0.7532` | `0.7553` | **`+0.0020`** | `[+0.0000, +0.0044]` | `+24/-11` | `682->684` |
| `np_0_4` (`n=1029`) | `twins` | `0.7848` | `0.7860` | **`+0.0012`** | `[+0.0002, +0.0025]` | `+19/-9` | `726->727` |
| `enveda_0_4` (`n=168`) | `noref` / `nolib` / `twins` | `0.8353` / `0.8958` / `0.9289` | unchanged | **`+0.0000`** | `[+0.0000, +0.0000]` | `+0/-0` | `124->124` |
| `timsbench` (`n=17`) | `noref` | `0.9118` | `0.9118` | **`+0.0000`** | `[+0.0000, +0.0000]` | `+0/-0` | `14->14` |
| `np_cho` (`n=717`) | `noref` | `0.6322` | `0.6344` | **`+0.0022`** | `[+0.0006, +0.0042]` | `+21/-8` | `348->349` |
| `np_chno` (`n=277`) | `noref` | `0.8692` | `0.8692` | **`+0.0000`** | `[-0.0052, +0.0054]` | `+3/-3` | `222->222` |
| `np_both_polarities` (`n=511`) | `noref` | `0.6986` | `0.7006` | **`+0.0020`** | `[-0.0015, +0.0059]` | `+12/-9` | `283->284` |
| `np_single_adduct` (`n=355`) | `noref` | `0.6976` | `0.6989` | **`+0.0013`** | `[+0.0003, +0.0026]` | `+8/-0` | `210->210` |
| `dev_pubchem_only` (`n=501`) | `noref` | `0.7009` | `0.7019` | **`+0.0010`** | `[-0.0021, +0.0048]` | `+6/-6` | `307->308` |

### Secondary: Place 1 Protected (`keep1=True`; [`judge_cube_dev04_keep1.json`](judge_cube_dev04_keep1.json))
- **Judge verdict:** **`KEEP`** (`np_0_4` `noref` `+0.0011 [+0.0003, +0.0019]`, `+22/-10`, T1 `596->596`; `nolib` `+0.0011 [+0.0003, +0.0020]`; `twins` `+0.0007 [+0.0000, +0.0015]`; `enveda_0_4` `+0.0000`; `np_cho` `+0.0015 [+0.0004, +0.0027]`; `np_single_adduct` `+0.0013 [+0.0003, +0.0026]`; `dev_pubchem_only` `-0.0000 [-0.0003, +0.0002]`).
- Still **fails the Roadmap 1B gate** (`enveda_0_4` `+0.0000 < +0.003`, `np_0_4` `+0.0011 < +0.003`).

## 4. Scientific Diagnosis: Why Strong Ionization AUCs (`0.83–0.86`) Still Fail to Move `wave_d_s4_t1a`

Pairwise win-rate decomposition of `APRIOR v2` on `dev04_cube` (`adduct_targeted`, `alpha=1.0`, `center=formula`):
- **Answer vs all same-formula rivals:** `59.3%` on Enveda NPs (`n=166`), `58.2%` on Public NPs (`n=795`) — strong real signal above `50%` chance.
- **Answer vs `wave_d_s4_t1a` top-5 rivals:** drops to `52.9%` on Enveda NPs and `54.5%` on Public NPs.
- **When answer is at places 2–5, `APRIOR v2` beats Place 1:** **`42.1%`** on Enveda NPs (`n=19`) and **`49.7%`** on Public NPs (`n=194`) — at or below coin-flip!

**Conclusion:** `wave_d_s4_t1a`'s neural spectral stack (4-model contrastive ranker + GLACIER v2 + FLARE v1/v2 + fragment/neutral-loss + substructure) already resolves coarse functional-group isomers (e.g., carboxylic acids vs esters). The remaining errors at places 2–5 are close regioisomers and stereoisomers sharing identical acid/base functional groups and ionization propensities. Raising `w >= 0.5` degrades both Enveda (`-0.0034` at `w=0.5`, `-0.0106` at `w=1.0`) and Public NPs (`-0.0012` at `w=0.5`, `-0.0053` at `w=1.0`). Track 1B (`APRIOR`) is definitively closed as **NOT KEPT** on `wave_d_s4_t1a`.
