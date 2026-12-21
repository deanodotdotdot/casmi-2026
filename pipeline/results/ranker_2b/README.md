# Experiment 2b (`exp-ranker-2b`): Exact-Formula Hard Negatives and Square-Root Peak Intensities

This experiment runs a controlled two-arm trainer A/B on the existing `815k` `s2_arm3` timsTOF simulated training table (`simulated_timstof_s2_arm3.parquet`, `3,262,020` spectra) to test two contrastive ranker training upgrades before full `Ranker-v2` training (`Exp 2`) on the multi-polarity simulation factory (`Exp 2a`).

All evaluations hold the shipped 21 November 2026 default ranking weights fixed (`ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable`, public board `0.425`, zero refitting) and keep all existing checkpoints, stores, and main checkout files untouched.

## Recommendation for `Ranker-v2` (`Exp 2`)

| Trainer change | Recommendation for `Exp 2` (`Ranker-v2`) | Summary of evidence |
|---|---|---|
| **Exact same-formula constitutional isomer hard negatives** (`NEGATIVES ONLY`, zero PubChem positives; `curriculum_final_share=0.25`, `k_negatives=16`, `exact_pubchem_share=0.5`, `negative_library_share=0.5`) | **GO — adopt as default** (paired with `Exp 2a`'s multi-polarity `[M+H]+` + `[M-H]-` simulations) | Large, statistically significant unseen ranker-alone gains on every dataset (**`+0.0222` `[+0.0136, +0.0309]`** solo and **`+0.0092` `[+0.0038, +0.0146]`** 3-way vs `sim67_timstof` across 3,402 unseen dev molecules; **`+0.0383`** solo / **`+0.0158`** 3-way on CASMI 2022 transfer; **`+0.0697`** solo / **`+0.0621`** 3-way on CASMI 2017). In the fixed-weight `0.425` pipeline vs `0.425` baseline, gains on zero-reference dev strata (`+0.0203` `nolib` / **`+0.0252` `[+0.0049, +0.0476]`** `twins`), CASMI 2022 transfer (`+0.0094` overall, `+0.0084` `nolib` / `+0.0053` `twins` on key `172` `#1: 55 -> 59`, **`+0.0198` `[+0.0055, +0.0361]`** on unseen `pos_only`), and CASMI 2017 (**`+0.0379` `[+0.0101, +0.0681]`** overall, **`+0.0659`** unseen). Against `sim67_timstof_ens` in the full `0.425` pipeline, point estimates are positive on CASMI (`+0.0036` overall / `+0.0031` `nolib` and `-0.0002` `twins` on key `172`, `+0.0103` CASMI 2017) with all full-pipeline CIs spanning zero (the main proof is ranker-alone). Does **not** hurt PubChem-only answers (`+0.0169` dev, `+0.0061` CASMI 2022). *(Note: `e2b_iso` vs `sim67_timstof` bundles three curriculum changes together: exact-formula vs `5 ppm` `pool_A`, adding `50%` PubChem-only negatives, and `25%` vs `10%` curriculum length.)* |
| **Square-root peak intensities** (`intensity_transform="sqrt"`, `sqrt(clip(it / it.max(), 0, 1))`) | **NO-GO for primary `Ranker-v2` recipe** (keep `intensity_transform="linear"` default; retain opt-in code flag) | Despite higher in-distribution training validation (`+0.0052` on `rest`), `sqrt` **loses** to `linear` on real unseen natural-product ranker-alone (`-0.0137` pooled NP unseen, **`-0.0142` `[-0.0281, -0.0004]`** on `neg-spec-only`, `-0.0249` within-annotated on Enveda) and loses on both external checks in the full pipeline (`-0.0039` CASMI 2022 overall, **`-0.0076` `nolib` / `-0.0069` `twins`** on key `172` annotated `#1: 59 -> 57`, **`-0.0163`** CASMI 2017 unseen, **`-0.0629`** CASMI 2017 zero-ref annotated). Likely caused by mismatch with DreaMS's linear-intensity pretraining and 10× amplification of 1% noise peaks. |

**Key polarity mechanism for `Exp 2`:** On `815k` `[M+H]+`-only simulations, a `25%` exact-formula curriculum at `simulated_cap = 0.67` allocates ~92% of curriculum steps to positive mode and ~8% to negative mode. Consequently, Arm 1 (`ens_e2b_iso_last`) delivers strong positive-mode full-pipeline gains (`+0.0049` `[+0.0003, +0.0094]` dev unseen `pos_only`; **`+0.0198` `[+0.0055, +0.0361]`** CASMI 2022 unseen `pos_only`, `#1: 69 -> 77`), while losing on negative-only molecules (`-0.0294` `[-0.0547, -0.0056]` dev unseen `neg_only`; `-0.0093` CASMI 2022 `neg_only`). Pairing exact-formula hard negatives with `Exp 2a`'s multi-polarity (`[M+H]+` + `[M-H]-`) simulation table directly resolves this polarity skew.

---

## Experimental Setup and Zero-Leakage Audit

### 1. Exact Same-Formula Constitutional Isomer Negative Pool (`NEGATIVES ONLY`)
Built locally from `/home/dean/mass-spec/build/formula_to_isomer/index/index.arrow` via `pipeline/results/ranker_2b/scripts/build_exact_formula_negatives.py` into `build/ranker_2b/negatives/` (`140 MB` total; full manifest in `build/ranker_2b/negatives/record.json`):

- **Zero-leakage exclusions (`10,811` InChIKey14 blocks excluded):** Union of `legacy-pipeline/benchmark/frozen/{exclude_keys.txt,exclude_alias_keys.txt,final_slice_t1.txt}`, all `CASMI 2022 transfer` and `CASMI 2017` answers, all development `external_check` and never-seen answers, `placeholder_answers.parquet` (`7,782` blocks via `build_table.load_all_exclusions()`), plus the trainer's `3,000` validation molecules (`3,034` blocks).
- **Verified zero leakage:** Build-time audit, unit test (`pipeline/tests/test_ranker_2b.py`), and runtime trainer guard (`ExactFormulaSampler.load`) all confirm **`0` excluded key overlap**, **`0` plain InChIKey14 overlap**, and **`0` self-hits** across every epoch.
- **Pool composition (`exact_formula_negatives.parquet`, `125.32 MB`, SHA-256 `36930c82ff7c...`):**
  - `3,672,627` unique constitutional isomer rows across `169,614` formulas (`193,174` in-library annotated, `622,582` annotated non-library, `2,856,871` neutral `charge == 0` PubChem-only; capped per formula at `40` annotated + `24` PubChem-only, 50/50 top-literature+low-CID / uniform random).
  - Coverage: `99.63%` of library training molecules (`median 62` rivals) and `97.55%` of simulated training molecules (`median 46` rivals).
  - **Zero PubChem-only positives:** PubChem-only molecules appear strictly as curriculum negatives, never as positives. Library-share discipline (`negative_library_share=0.5` on library positives, `0.0` on simulated positives) is preserved on the annotated half, with `pool_A` `5 ppm` fallback when a formula has `< 16` exact rivals.

### 2. Controlled Two-Arm Training (Colab L4, Seed-Matched Trajectory)
Both arms trained with identical `sim67_timstof` hyperparameters (`--preset E2`, DreaMS `ssl_model.ckpt`, `30` epochs, `patience=1000`, `batch_size=256`, `simulated_cap=0.6666667`, `1,464` steps/epoch, `43,920` steps total, `seed=0`, `815,248` simulated + `265,979` library training molecules = `1,081,227` total) and identical exact-formula curriculum (`curriculum_final_share=0.25`, `k_negatives=16`, `curriculum_lr_restart=0.3`, `exact_pubchem_share=0.5`), differing **only** in `intensity_transform`:

| Arm | `intensity_transform` | Hardware / Train Time | Exact-Formula Hit Rate / PubChem Share / Self-Hits | Epoch 30 Val `MRR@25` | Epoch 30 `rest` (997) | Epoch 30 `enveda180` (2,003) | Best `rest` (Epoch) | `last.pt` SHA-256 (`424.53 MB`) |
|---|---|---|---:|---:|---:|---:|---:|---|
| `sim67_timstof` (Track 2 ref) | `linear` (10% `pool_A`) | A100 / `2.38 h` | — | `0.7193` | `0.7166` | `0.7206` | — | `6cb8772c4ddc...` |
| **Arm 1 (`e2b_iso`)** | **`linear`** | L4 / `8.80 h` (`9.92 h` VM) | `85.8%` / `46.6%` / `0` | `0.7097` | `0.7133` | `0.7079` | `0.7177` (ep 24) | `5ec574cfa2106631...` |
| **Arm 2 (`e2b_sqrt_iso`)** | **`sqrt`** | L4 / `8.89 h` (`9.98 h` VM) | `85.8%` / `46.6%` / `0` | `0.7127` | `0.7185` | `0.7098` | `0.7214` (ep 25) | `f50f6c2265d5b115...` |

**`last.pt` vs `best.pt`:** Post-curriculum Epoch 30 `last.pt` decisively beat `best.pt` on unseen natural products (`1,055` mols) for both arms (`e2b_iso`: `0.3336` vs `0.3112`, **`+0.0225` `[+0.0126, +0.0327]`** solo; `e2b_sqrt_iso`: `0.3199` vs `0.3056`, **`+0.0143` `[+0.0056, +0.0232]`** solo, and `+0.0163` `[+0.0001, +0.0461]` on NP zero-ref in the full pipeline). All evaluations below use `last.pt`; superseded `best.pt` weights were pruned after recording their SHA-256 hashes (`3517c706aa81...` and `6cf08c404572...`).

---

## Development Evaluation (Folds 0–4 — Locked Before Reading CASMI)

### 1. Ranker Cosine Alone (3,402 Unseen Development Molecules; `records/dev_ranker_alone.json`)

| Comparison (unseen molecules) | All 4 Dev Pooled (3,402) | 95% CI | NP Pooled (1,055) | GNPS Stress (2,347) |
|---|---:|---|---:|---:|
| **Solo:** `e2b_iso` vs `sim67_timstof` | `0.2827 -> 0.3049` (**`+0.0222`**) | `[+0.0136, +0.0309]` | **`+0.0520`** | `+0.0088` |
| **Solo:** `e2b_sqrt_iso` vs `sim67_timstof` | `0.2827 -> 0.3015` (**`+0.0188`**) | `[+0.0102, +0.0272]` | **`+0.0383`** | `+0.0100` |
| **Solo A/B:** `e2b_sqrt_iso` vs `e2b_iso` (`sqrt - lin`) | `0.3049 -> 0.3015` (`-0.0034`) | `[-0.0118, +0.0049]` | `-0.0137` | `+0.0012` |
| **3-way:** `mean(e2b_iso, sim67, final30B)` vs `0.425` `base3` | `0.3272 -> 0.3459` (**`+0.0187`**) | `[+0.0126, +0.0247]` | **`+0.0300`** | **`+0.0136`** |
| **3-way:** `mean(e2b_sqrt_iso, sim67, final30B)` vs `0.425` `base3` | `0.3272 -> 0.3431` (**`+0.0160`**) | `[+0.0099, +0.0221]` | **`+0.0234`** | **`+0.0126`** |
| **3-way:** `mean(e2b_iso, sim67, final30B)` vs `t2_ens` | `0.3366 -> 0.3459` (**`+0.0092`**) | `[+0.0038, +0.0146]` | **`+0.0137`** | **`+0.0072`** |
| **3-way:** `mean(e2b_sqrt_iso, sim67, final30B)` vs `t2_ens` | `0.3366 -> 0.3431` (**`+0.0065`**) | `[+0.0012, +0.0119]` | `+0.0072` | `+0.0062` |
| **3-way A/B:** `ens_sqrt` vs `ens_iso` (`sqrt - lin`) | `0.3459 -> 0.3431` (`-0.0027`) | `[-0.0078, +0.0024]` | `-0.0065` | `-0.0010` |
| **Bonus 3-way (no QTOF):** `mean(e2b_iso, sim67_timstof, final30B)` vs `t2_ens` | `0.3366 -> 0.3303` (`-0.0064`) | `[-0.0129, -0.0000]` | `-0.0023` | `-0.0082` |
| **Bonus 4-way:** `mean(e2b_iso, sim67_timstof, sim67, final30B)` vs `t2_ens` | `0.3366 -> 0.3448` (**`+0.0082`**) | `[+0.0034, +0.0130]` | **`+0.0123`** | `+0.0063` |

Per-dataset solo unseen MRR@25 (`sim67_timstof -> e2b_iso / e2b_sqrt_iso`):
- **Enveda natural products (`171`):** `0.3263 -> 0.3794` (`+0.0531`) / `0.3598` (`+0.0335`); within annotated candidates only: `sim67_timstof = 0.5748`, **`e2b_iso = 0.5836` (`+0.0088`)**, `e2b_sqrt_iso = 0.5587` (`-0.0161`).
- **TIMS Bench plant standards (`17`):** `0.3388 -> 0.4022` (`+0.0634`) / `0.3685` (`+0.0297`).
- **Public natural products unseen (`867`):** `0.2717 -> 0.3232` (`+0.0516`) / `0.3111` (`+0.0394`).
- **GNPS timsTOF stress unseen (`2,347`):** `0.2832 -> 0.2920` (`+0.0088`) / `0.2932` (`+0.0100`).

#### Polarity and Non-`[M+H]+` / Negative-Mode Ranker-Alone Slices (3,402 Unseen Dev Molecules)

| Slice | n | Solo `iso - s67t` | Solo `sqrt - s67t` | Solo `sqrt - iso` (95% CI) | 3-way `ens_iso - t2_ens` | 3-way `ens_sqrt - ens_iso` |
|---|---:|---:|---:|---|---:|---:|
| `pos_only` | 2,662 | `+0.0162` | `+0.0148` | `-0.0013` `[-0.0107, +0.0081]` | `+0.0081` | `-0.0017` |
| `dual` | 592 | **`+0.0476`** | `+0.0388` | `-0.0088` `[-0.0287, +0.0109]` | `+0.0116` | `-0.0082` |
| `neg_only` | 148 | `+0.0295` | `+0.0098` | `-0.0197` `[-0.0504, +0.0112]` | `+0.0188` | `+0.0015` |
| `neg-spec-only` (`has_neg_spec`) | 740 | **`+0.0274`** | `+0.0133` | **`-0.0142` `[-0.0281, -0.0004]`** | `+0.0116` | `-0.0081` |
| `non-[M+H]+` spectra (`has_non_mh_spec`) | 1,316 | **`+0.0262`** | `+0.0264` | `+0.0002` `[-0.0100, +0.0105]` | `+0.0084` | `-0.0045` |

### 2. Full `0.425` Pipeline on Development Datasets (Weights Fixed; `records/dev_*.json`)

| Dataset | Group | n | `baseline_0425` (`nolib`) | `ens_e2b_iso` vs `0425` (`nolib` / `twins`) | `ens_e2b_sqrt_iso` vs `0425` (`nolib` / `twins`) | `ens_e2b_iso` vs `t2_ens` (`nolib`) | `ens_sqrt` vs `ens_iso` (`nolib` / `twins`) |
|---|---|---:|---:|---:|---:|---:|---:|
| Enveda natural products | every molecule (unseen) | 171 | 0.8420 | `-0.0164` / `-0.0093` | `-0.0106` / `-0.0105` | `-0.0130` | `+0.0058` / `-0.0012` |
| TIMS Bench plant standards | every molecule (unseen) | 17 | 0.9020 | `+0.0098` / `+0.0000` | `+0.0000` / `-0.0098` | `-0.0294` | `-0.0098` / `-0.0098` |
| Public natural products | every molecule | 3,332 | 0.7306 | **`+0.0086`** `[+0.0044,+0.0129]` / **`+0.0040`** | **`+0.0061`** / **`+0.0036`** | `+0.0015` | `-0.0025` / `-0.0004` |
| Public natural products | the ranker never saw | 867 | 0.6436 | `+0.0035` / `+0.0012` | `+0.0004` / `-0.0003` | `-0.0031` | `-0.0032` / `-0.0015` |
| Public natural products | never seen, no ref left, ann. | 35 | 0.5580 | **`+0.0637`** `[+0.0009,+0.1344]` / `+0.0603` | `+0.0553` / `+0.0520` | `+0.0437` | `-0.0083` / `-0.0083` |
| GNPS timsTOF stress | every molecule | 8,033 | 0.7506 | `+0.0019` / `+0.0009` | **`+0.0039`** / **`+0.0026`** | `+0.0008` | **`+0.0020`** / **`+0.0017`** |
| GNPS timsTOF stress | the ranker never saw | 2,347 | 0.6173 | `+0.0040` / `+0.0002` | **`+0.0056`** `[+0.0008,+0.0106]` / `+0.0034` | `-0.0001` | `+0.0016` / **`+0.0032`** |
| **Dev pooled** | **every molecule** | **11,553** | **0.7464** | **`+0.0036` `[+0.0018,+0.0055]`** / **`+0.0016`** | **`+0.0043` `[+0.0024,+0.0062]`** / **`+0.0027`** | `+0.0007` | `+0.0007` / **`+0.0010`** |
| **Dev pooled** | **the ranker never saw** | **3,402** | **0.6367** | `+0.0029` `[-0.0012,+0.0069]` / `-0.0000` | `+0.0035` `[-0.0007,+0.0076]` / `+0.0017` | `-0.0016` | `+0.0006` / `+0.0017` |
| **Dev pooled** | **never seen, no ref left** | **173** | **0.4803** | `+0.0203` `[-0.0017,+0.0450]` / **`+0.0252` `[+0.0049,+0.0476]`** | `+0.0225` / **`+0.0245` `[+0.0019,+0.0487]`** | `+0.0047` (`tw +0.0127`) | `+0.0022` / `-0.0007` |
| **Dev pooled** | **... annotated answer** | **67** | **0.6200** | `+0.0256` `[-0.0125,+0.0659]` / `+0.0320` | `+0.0155` / `+0.0220` | `+0.0233` (`tw +0.0307`) | `-0.0100` / `-0.0100` |
| **Dev pooled** | **... PubChem-only answer** | **106** | **0.3920** | `+0.0169` `[-0.0086,+0.0474]` / `+0.0209` | **`+0.0269` `[+0.0032,+0.0569]`** / **`+0.0261`** | `-0.0071` (`tw +0.0014`) | **`+0.0099`** / **`+0.0052`** |
| Dev pooled | unseen: `pos_only` | 2,662 | 0.6287 | **`+0.0049` `[+0.0003,+0.0094]`** / `+0.0005` | **`+0.0056` `[+0.0011,+0.0102]`** / `+0.0031` | `-0.0003` | `+0.0007` / **`+0.0026`** |
| Dev pooled | unseen: `dual` | 592 | 0.6782 | `+0.0020` / `+0.0010` | `-0.0009` / `-0.0020` | `-0.0050` | `-0.0028` / `-0.0030` |
| Dev pooled | unseen: `neg_only` | 148 | 0.6147 | **`-0.0294` `[-0.0547,-0.0056]`** / `-0.0133` | `-0.0176` / `-0.0091` | `-0.0122` | `+0.0118` / `+0.0042` |

**Cross-simulator diversity confirmed again:** Replacing QTOF `sim67` with `sim67_timstof` (`mean(arm, sim67_timstof, final30B)`) degrades folds 0–4 unseen full-pipeline MRR@25 by **`-0.0044` `[-0.0085, -0.0004]`** (`nolib`) / `-0.0032` (`twins`) for Arm 1 and `-0.0041` / `-0.0026` for Arm 2 relative to `t2_ens`.

**Locked folds 0–4 selection before reading CASMI:** Arm 1 (`e2b_iso_last`, exact-formula negatives + `linear` intensities) was locked as primary winner based on superior ranker-alone performance across all 3,402 unseen molecules and all three natural-product datasets (`+0.0137` solo NP, `+0.0249` within-annotated Enveda) plus annotated zero-ref (`+0.0100`), with **`ens_e2b_iso_last = mean(e2b_iso_last, sim67, final30B)`** as the locked 3-way ensemble. Arm 2 (`ens_e2b_sqrt_iso_last`), `ens_e2b_iso_last_s67t`, and 4-way `ens4_e2b_iso_last` were evaluated once alongside it on CASMI.

---

## External Check (`CASMI 2022 transfer` and `CASMI 2017` — Read Once)

### 1. Ranker Cosine Alone (`records/ext_ranker_alone.json`)

| Dataset | Stratum | n | Solo `iso - s67t` | Solo `sqrt - s67t` | Solo `sqrt - iso` | 3-way `ens_iso - t2_ens` | 3-way `ens_iso - base3` | 3-way `ens_sqrt - ens_iso` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | unseen | 396 | **`+0.0383` `[+0.0161,+0.0615]`** | **`+0.0310` `[+0.0062,+0.0557]`** | `-0.0074` | **`+0.0158` `[+0.0034,+0.0281]`** | `+0.0106` | `+0.0026` |
| CASMI 2022 transfer | never seen, no ref, annotated | 172 | `+0.0245` `[-0.0012,+0.0508]` | **`+0.0344` `[+0.0011,+0.0676]`** | `+0.0098` | **`+0.0238` `[+0.0086,+0.0403]`** | **`+0.0268` `[+0.0018,+0.0527]`** | `+0.0052` |
| CASMI 2022 transfer | never seen, no ref, PubChem-only | 201 | **`+0.0573` `[+0.0233,+0.0923]`** | **`+0.0371` `[+0.0021,+0.0732]`** | `-0.0202` | `+0.0146` `[-0.0019,+0.0312]` | `-0.0034` | `-0.0050` |
| CASMI 2022 transfer | unseen: `pos_only` / `neg_only` / `non-[M+H]+` | 229 / 165 / 271 | `+0.0461` / `+0.0280` / `+0.0308` | `+0.0421` / `+0.0158` / `+0.0119` | `-0.0040` / `-0.0121` / `-0.0189` | `+0.0154` / `+0.0165` / `+0.0138` | — | — |
| CASMI 2017 | unseen | 49 | **`+0.0697` `[+0.0017,+0.1432]`** | **`+0.0878` `[+0.0031,+0.1749]`** | `+0.0181` | **`+0.0621` `[+0.0157,+0.1181]`** | **`+0.0671` `[+0.0184,+0.1281]`** | `-0.0149` |
| CASMI 2017 | never seen, no ref, annotated | 16 | **`+0.0896` `[+0.0059,+0.1951]`** | **`+0.1639` `[+0.0712,+0.2671]`** | `+0.0743` | `+0.0135` | `+0.0246` | `-0.0037` |

*(Note: In ranker-alone ensembling only, mixing linear + sqrt in 4-way `mean(e2b_iso, e2b_sqrt_iso, sim67, final30B)` reached `0.2673` on CASMI 2022 unseen [`+0.0203` vs `base3`] and `0.2345` on key `172` [`+0.0401` `[+0.0082, +0.0712]` vs `base3`], indicating mild linear/sqrt ensemble diversity even though solo `sqrt` loses to `linear`.)*

### 2. Full `0.425` Pipeline External Check (`records/ext_*.json`)

| Dataset | Group | n | Cond. | `0.425` base | `ens_e2b_iso` vs `0.425` (locked Arm 1) | `ens_e2b_sqrt_iso` vs `0.425` (Arm 2) | `ens_e2b_iso` vs `t2_ens` | `ens_sqrt` vs `ens_iso` (`sqrt - lin`) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| CASMI 2022 transfer | every molecule | 468 | `nolib` | 0.4619 | **`+0.0094`** `[-0.0018,+0.0208]` (`#1: 162->170`) | `+0.0055` (`#1: 162->167`) | `+0.0036` (`#1: 169->170`) | `-0.0039` `[-0.0118,+0.0036]` |
| CASMI 2022 transfer | the ranker never saw | 396 | `nolib` | 0.4106 | **`+0.0064`** `[-0.0058,+0.0188]` (`#1: 115->120`) | `+0.0028` (`#1: 115->117`) | `+0.0018` (`#1: 120->120`) | `-0.0035` `[-0.0116,+0.0042]` |
| CASMI 2022 transfer | never seen, no ref left | 373 | `nolib` | 0.3891 | **`+0.0072`** `[-0.0051,+0.0200]` (`#1: 99->104`) | `+0.0057` (`#1: 99->103`) | `+0.0019` (`#1: 104->104`) | `-0.0015` `[-0.0092,+0.0060]` |
| **CASMI 2022 transfer** | **never seen, no ref, annotated** | **172** | **`nolib`** | **0.4618** | **`+0.0084` `[-0.0152,+0.0325]` (`#1: 55->59`)** | `+0.0008` `[-0.0231,+0.0248]` (`#1: 55->57`) | **`+0.0031`** (`#1: 58->59`) | **`-0.0076`** `[-0.0224,+0.0061]` |
| **CASMI 2022 transfer** | **never seen, no ref, annotated** | **172** | **`twins`** | **0.4514** | **`+0.0053` `[-0.0157,+0.0264]` (`#1: 54->57`)** | `-0.0016` `[-0.0234,+0.0188]` (`#1: 54->55`) | `-0.0002` (`#1: 57->57`) | **`-0.0069`** `[-0.0196,+0.0032]` |
| **CASMI 2022 transfer** | **never seen, no ref, PubChem-only** | **201** | **`nolib`** | **0.3268** | **`+0.0061`** `[-0.0043,+0.0162]` (`#1: 44->45`) | `+0.0098` `[-0.0010,+0.0216]` (`#1: 44->46`) | `+0.0009` | `+0.0037` `[-0.0025,+0.0113]` |
| CASMI 2022 transfer | unseen: `pos_only` | 229 | `nolib` | 0.4295 | **`+0.0198` `[+0.0055,+0.0361]` (`#1: 69->77`)** | `+0.0157` `[-0.0001,+0.0330]` (`#1: 69->76`) | `+0.0050` (`#1: 76->77`) | `-0.0042` |
| CASMI 2022 transfer | unseen: `neg_only` | 165 | `nolib` | 0.3834 | `-0.0093` `[-0.0292,+0.0088]` (`#1: 45->43`) | `-0.0120` `[-0.0324,+0.0069]` (`#1: 45->41`) | `-0.0026` | `-0.0027` |
| **CASMI 2017** | **every molecule** | **164** | **`nolib`** | **0.5930** | **`+0.0379` `[+0.0101,+0.0681]` (`#1: 76->84`)** | **`+0.0326` `[+0.0085,+0.0596]`** (`#1: 76->81`) | `+0.0103` (`#1: 80->84`) | `-0.0052` |
| **CASMI 2017** | **the ranker never saw** | **49** | **`nolib`** | **0.4901** | **`+0.0659` `[+0.0142,+0.1277]` (`#1: 16->21`)** | **`+0.0496` `[+0.0063,+0.1031]`** (`#1: 16->19`) | `+0.0115` (`#1: 19->21`) | `-0.0163` |
| **CASMI 2017** | **never seen, no ref, annotated** | **16** | **`nolib`** | **0.4933** | **`+0.0715`** `[-0.0071,+0.1849]` (`#1: 5->7`) | `+0.0086` (`#1: 5->5`) | `+0.0202` (`#1: 6->7`) | `-0.0629` `[-0.1773,+0.0204]` |

Bonus ensembles read once on CASMI:
- `ens_e2b_iso_last_s67t = mean(e2b_iso_last, sim67_timstof, final30B)` vs `0.425`: CASMI 2022 overall `+0.0043`, key `172` `+0.0082` `nolib` / `+0.0075` `twins` (`#1: 54 -> 58`), CASMI 2017 **`+0.0510` `[+0.0163, +0.0873]`** overall / **`+0.0868`** unseen / **`+0.1564` `[+0.0413, +0.2881]`** zero-ref annotated (`#1: 5 -> 9`), but lost `-0.0044` on folds 0–4 unseen vs `t2_ens`.
- 4-way `ens4_e2b_iso_last = mean(e2b_iso_last, sim67_timstof, sim67, final30B)` vs `0.425`: CASMI 2022 overall `+0.0049`, key `172` `-0.0002` `nolib` / `-0.0009` `twins`, CASMI 2017 **`+0.0446`** overall / **`+0.0821`** unseen; underperformed 3-way `ens_e2b_iso_last` on CASMI 2022 while adding 33% Kaggle ranker runtime.

**Public-board forecast caveats (`pipeline/results/evaluation/board_moves/forecast.md`):** On CASMI 2022 transfer's key `172` row, `ens_e2b_iso_last` gains `+0.0084` (`nolib`, `#1: 55 -> 59`) and `+0.0053` (`twins`, `#1: 54 -> 57`) over `0.425` without refitting any weights or lowering spectral evidence weights. Individual board moves under `0.03` are within public-board noise; the primary value of Experiment 2b is proving that **exact-formula constitutional isomer hard negatives** (`linear` intensities) are a strong, zero-leakage trainer upgrade to carry straight into `Exp 2` (`Ranker-v2`) on `Exp 2a`'s multi-polarity simulation factory.

---

## Code Changes, Artifacts, and Compute Accounting

### Code Changes on Branch `exp-ranker-2b`
- `pipeline/isomer_rank/featurise.py`: added opt-in `intensity_transform: str = "linear"` (`"linear"` | `"sqrt"`) to `preprocess_spectrum` and `query_batch`; default `"linear"` is bit-for-bit identical to the prior code.
- `pipeline/isomer_rank/contrastive.py`: `Ranker` automatically dispatches `intensity_transform` from the checkpoint record (defaulting legacy checkpoints to `"linear"`), logs it, and exposes it in `Ranker.info()`.
- `pipeline/results/ranker_2b/ranker/`: worktree-local trainer copy with opt-in `intensity_transform` (`data.py`, `model.py`, `train.py`) and `ExactFormulaSampler` (`negatives.py`, `train.py`). `/home/dean/mass-spec-trainer-topup/ranker/` was not modified.
- `pipeline/results/ranker_2b/scripts/`: `build_exact_formula_negatives.py`, `colab_ranker_2b.py`, `eval_ranker_2b.py`.
- `pipeline/tests/test_ranker_2b.py`: unit tests covering linear parity, `sqrt` invariants, `Ranker` checkpoint dispatch, `ExactFormulaSampler` leakage/self-hit/library-share discipline, and the built negative pool audit.

### Local Artifacts (`build/ranker_2b/`, `1.3 GB` total — strictly under 3 GB cap)
- `build/ranker_2b/negatives/{exact_formula_negatives.parquet,train_molecule_formulas.parquet,record.json}` (`140 MB`) — reusable zero-leakage negative pool for `Exp 2`.
- `build/ranker_2b/rankers/e2b_iso/{last.pt,last.sha256,best.sha256,e2b_iso.json,train.log}` (`405 MB`, `last.pt` SHA-256 `5ec574cfa2106631674071a9815b3e2f89f22a0a086607052649b95daf9263ed`).
- `build/ranker_2b/rankers/e2b_sqrt_iso/{last.pt,last.sha256,best.sha256,e2b_sqrt_iso.json,train.log}` (`405 MB`, `last.pt` SHA-256 `f50f6c2265d5b115cb4225596f02575503b8c48db0933004bde1038b817a49d6`).
- `build/ranker_2b/alone/*.parquet` (`1.6 MB`) and `build/ranker_2b/runs/` (`342 MB`).
- Peak `build/` during `gnps_timstof_stress` caching was `2.87 GiB` (`2,936 MB`), strictly under `3.0 GB`. Nothing was written to `/home/dean/mass-spec/build/`.

### Compute Accounting
- **Google Colab:** Ran both 30-epoch arms on Colab `L4` GPUs (`e2b-ab-32647` `9.92 h`, `e2b-arm2-40637` `9.98 h`, plus `0.48 h` on initial `e2b-ab-30790` aborted on Zenodo hang before switching to Modal read-only `ssl_model.ckpt` fetch = `20.38 L4-hours`, `~44.4 CU`, within the `45 CU` cap; final balance `2,261.09 CU`, `0` active assignments verified via `colab sessions` and `colab usage`).
- **Modal GPU spend:** `$0.00` (read-only volume `mass-spec-ranker-data` used only to stage verified `ssl_model.ckpt` before Colab allocation, deleted locally right after upload).
