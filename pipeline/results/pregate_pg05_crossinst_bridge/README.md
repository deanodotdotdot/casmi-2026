# PG-05 — Paired `Orbitrap/QTOF <-> timsTOF` Peak-Survival Bridge Pre-Gate

**Gate Verdicts:**
- **Track 3 (`GLACIER v3` `133k` Orbitrap CHO Data-Bridge Gate, requires `>= +0.05` `F1@1%` gain):** **`NO_GO`**
- **Track 1A (Cross-Instrument Library Likelihood Follow-Up to `W13-A1`):** **`NO_GO`**
- **Registry verdict:** `INFRA` (`0 CU` CPU pre-gate, `0` CASMI reads, `0` `IK14` leaks, `0` `.joblib` files, `0` shared `pipeline/` modules modified).

---

## Executive Summary

We audited whether a leak-free, `IK14`-disjoint two-stage GBDT (`HistGradientBoostingClassifier` for peak survival `P(present_timsTOF >= 1%)` + `HistGradientBoostingRegressor` for conditional `log10(I_timsTOF)` + spectrum-level precursor-depletion head) trained on paired `Orbitrap/QTOF <-> timsTOF` spectra can:
1. Translate `133k` real `Orbitrap` CHO/NP spectra into pseudo-`timsTOF` training targets for `GLACIER v3` (gate: `>= +0.05` peak-presence `F1@1%` gain), and
2. Separate `W13-A1`'s cross-instrument `noref` false library promotions from true `twins` hits on `dev04` (`wave_d_s4_t1a_v2_t1c`, `0%` prior shrinkage).

**Both gates return a decisive `NO_GO`:**

1. **`e180` domain-shift trap exposed in Evaluation 1:** On the strictly leak-free 5-fold `IK14`-OOF corpus (`3,459` spectrum pairs across `2,428` unique `IK14`s, `87.8%` `enveda-180`), overall `F1@1%` rises by `+0.0631` (`0.5048 -> 0.5679`). However, stratifying by source proves this gain is **100% an `enveda-180` synthetic-library artifact (`+0.0748`)**: on non-`e180` real `timsTOF` natural products and `CHO` molecules, the translator **actively degrades** every metric:
   - Clean OOF `metasci_msv000101494` (`n=422`): `F1@1%` **`-0.0215`**, `entropy_frag` **`-0.0213`**
   - Clean OOF `CHO` (`n=136`): `F1@1%` **`-0.0245`**, `entropy_frag` **`-0.0338`**
   - Zero-shot held-out non-`e180` real `timsTOF` (`n=5,519`, `0` train overlap): `F1@1%` **`-0.0317`**, `entropy_frag` **`-0.0387`**
   - Zero-shot `CHO` (`n=126`): `F1@1%` **`-0.0219`**, `entropy_frag` **`-0.0178`**
2. **Intrinsic physics ceiling confirmed by non-`e180` sensitivity & upper-bound audits:** Even removing `enveda-180` completely (`metasci`-only training, `n=422`, `0%` `e180`) yields only `+0.0025` OOF `CHO` `F1@1%` (`-0.0025` zero-shot `CHO`). Even a diagnostic 5-fold `IK14`-OOF upper bound trained directly on all `5,519` non-`e180` real `timsTOF` pairs (`gnps` + `metasci` + `enveda` + `timsbench`) achieves only `+0.0357` overall (`< +0.05` gate) and **`-0.0038` on `CHO` (`n=124`)**. An omniscient oracle keeping only true surviving Orbitrap peaks with exact ground-truth `timsTOF` intensities caps at `F1@1% = 0.5002` (OOF `CHO`) / `0.4678` (ZS `CHO`), because roughly half of ground-truth `timsTOF` `CHO` peaks (`>= 1%`) are completely absent (`0.0`) from the paired `Orbitrap/QTOF` spectrum.
3. **Track 1A cross-instrument likelihood (`Evaluation 2`) fails to separate false promotions from true `twins`:** While `13/15` (`86.7%`) of `enveda_0_4` hurt `noref` promotions and `67/71` (`94.4%`) of `public_natural_products` hurt `noref` promotions are cross-instrument (`Orbitrap/QTOF`), asymmetric peak-survival likelihood achieves only `ROC-AUC = 0.5722` (`ll_mean`) / `0.5782` (`surv_recall`) / `0.5678` (`ent_trans`) on `enveda_0_4` — far below raw `lib_sim` (`0.7407`). Across 19 veto-gate and additive/blended variants on `dev04`, the best `twins`-safe rule gains only `+0.0004 [+0.0000, +0.0010]` on `np_0_4 noref` (`enveda_0_4 +0.0008`, `gnps_pubchem_only twins -0.0020`).

---

## 1. Leak-Free Paired `(IK14, adduct)` Corpus

Extracted from `build/clean/combined.parquet` + `build/track1_w9g_metasci_timstof/metasci_clean.parquet` excluding all `15,330` keys from `collect_banned_keys()` (`final_slice_t1.txt`, frozen `exclude_keys.txt` & `exclude_alias_keys.txt`, and all `dev04` evaluation answers; `casmi_files_read = 0`).

| Corpus Split | Spectrum Pairs | Unique `(IK14, adduct)` | Unique `IK14` | `CHO` Pairs | `timsTOF` Sources | `Orbitrap` / `QTOF` |
|---|---:|---:|---:|---:|---|---|
| **Clean Train/OOF** (`0` `banned_all`) | `3,459` | `3,269` | `2,428` | `136` | `enveda-180` (`3,037`), `metasci` (`422`) | `3,252` / `207` |
| **Zero-Shot Held-Out `dev04`** (`0` `banned_nodev`, `0` train overlap) | `5,522` | `4,704` | `4,304` | `126` | `gnps` (`5,260`), `metasci` (`233`), `enveda-np` (`19`), `timsbench` (`7`), `e180` (`3`) | `4,684` / `838` |

Leakage assertions verified: `clean_vs_banned_all_ik14_overlap = 0`, `zs_vs_banned_nodev_ik14_overlap = 0`, `clean_vs_zs_ik14_overlap = 0`, `casmi_files_read = 0`.

---

## 2. Evaluation 1 — Track 3 `GLACIER v3` `133k` Orbitrap CHO Data-Bridge Gate

Full metrics in [bridge_gate_report.json](bridge_gate_report.json). Clean OOF peak diagnostics (`135,765` peaks): `survival_roc_auc = 0.8540`, `survival_pr_auc = 0.8137`, `logi_mae_present = 0.4498` (vs raw `0.5135`), `prec_survival_roc_auc = 0.8819`, optimal `tau = 0.45`.

| Regime / Slice | `n_pairs` | `F1@1%` Raw | `F1@1%` Trans | **`Δ F1@1%`** | `F1@1%` Oracle (Existing Peaks) | `Δ F1@10%` | `Δ Entropy (frag)` | `Δ Cosine (frag)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Clean OOF — All** (`87.8%` `e180`) | `3,459` | `0.5048` | `0.5679` | `+0.0631` | `0.6792` | `+0.0864` | `+0.0336` | `+0.0467` |
| Clean OOF — `enveda-180` | `3,037` | `0.5191` | `0.5939` | `+0.0748` | `0.7008` | `+0.1000` | `+0.0412` | `+0.0564` |
| **Clean OOF — `non_e180` (`metasci`)** | `422` | `0.4024` | `0.3809` | **`-0.0215`** | `0.5232` | `-0.0121` | `-0.0213` | `-0.0235` |
| **Clean OOF — `CHO`** | `136` | `0.3634` | `0.3390` | **`-0.0245`** | `0.5002` | `-0.0267` | `-0.0338` | `-0.0364` |
| **Zero-Shot Held-Out `non_e180`** | `5,519` | `0.5375` | `0.5058` | **`-0.0317`** | `0.7813` | `-0.0253` | `-0.0387` | `-0.0358` |
| **Zero-Shot Held-Out `CHO`** | `126` | `0.3186` | `0.2967` | **`-0.0219`** | `0.4678` | `-0.0119` | `-0.0178` | `-0.0224` |
| Sensitivity A1 (`metasci`-only OOF `CHO`) | `135` | `0.3637` | `0.3662` | `+0.0025` | `0.4984` | — | `-0.0066` | — |
| Sensitivity A1 (`metasci`-only ZS `CHO`) | `126` | `0.3186` | `0.3161` | `-0.0025` | `0.4678` | — | `-0.0069` | — |
| Diagnostic Upper Bound A3 (`non_e180` OOF All) | `5,519` | `0.5375` | `0.5732` | `+0.0357` | `0.7813` | `+0.0727` | `+0.0180` | — |
| Diagnostic Upper Bound A3 (`non_e180` OOF `CHO`) | `124` | `0.3134` | `0.3097` | **`-0.0038`** | `0.4611` | `-0.0089` | `+0.0047` | — |

**Decision for `GLACIER v3`:** **`NO_GO`** on translating `133k` Orbitrap CHO spectra into pseudo-`timsTOF` targets via peak-survival GBDT.

---

## 3. Evaluation 2 — Track 1A Cross-Instrument Library Likelihood Check (`W13-A1` Follow-Up)

Evaluated strictly on `dev04` folds `0–4` against frozen `wave_d_s4_t1a_v2_t1c` (`0%` prior shrinkage, `0` CASMI reads) using the strictly leak-free `clean_unweighted` bridge (`0` `dev04` keys in training).

### Cross-Instrument Separation of Hurt `noref` False Promotions vs True `twins` Promotions

| Dataset | Hurt `noref` Mols (`cross-inst`) | True `twins` Promos (`cross-inst`) | `raw_lib_sim` AUC | `ll_mean` AUC | `ll_wmean` AUC | `surv_recall` AUC | `ent_trans` AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `enveda_natural_products` | `15` (`13`, `86.7%`) | `121` (`89`, `73.6%`) | **`0.7407`** | `0.5722` | `0.5877` | `0.5782` | `0.5678` |
| `public_natural_products` | `71` (`67`, `94.4%`) | `313` (`275`, `87.9%`) | `0.5765` | `0.5698` | `0.5738` | `0.5581` | `0.5940` |
| `timsbench_plant_standards` | `1` (`0`, `0.0%`) | `8` (`5`, `62.5%`) | — | — | — | — | — |
| `gnps_timstof_stress` | `152` (`15`, `9.9%`) | `783` (`754`, `96.3%`) | `0.6363` | `0.5525` | `0.5610` | `0.5483` | `0.6617` |

### Selected Variant Sweeps (`Δ MRR@25` vs `wave_d_s4_t1a_v2_t1c`)

| Variant | `np_0_4 noref` (`95% CI`) | `enveda_0_4 noref` | `np_0_4_has_ref twins` | `enveda_0_4 twins` | `timsbench twins` | `gnps_pubchem_only twins` |
|---|---|---|---|---|---|---|
| `veto_srec_lt_0.40_marg` | `+0.0001 [+0.0000, +0.0004]` | `+0.0000` | `+0.0009` | `+0.0000` | `+0.0000` | `+0.0000` |
| `veto_srec_lt_0.50_marg` | `+0.0004 [+0.0000, +0.0010]` | `+0.0008` | `+0.0000` | `+0.0000` | `+0.0000` | `-0.0020` |
| `veto_srec_lt_0.60_marg` | `+0.0016 [+0.0003, +0.0032]` | `+0.0008` | `-0.0015` | `+0.0000` | `+0.0000` | **`-0.0030`** |
| `veto_ll_lt_+0.50_marg` | `+0.0003 [+0.0000, +0.0008]` | `+0.0003` | `+0.0000` | `+0.0000` | `+0.0000` | `-0.0020` |
| `blend_ent_trans_0.10` | `+0.0010 [-0.0013, +0.0034]` | `+0.0000` | `+0.0004` | **`-0.0020`** | `+0.0000` | **`-0.0038`** |
| `blend_ent_trans_0.50` | `+0.0033 [-0.0012, +0.0081]` | `+0.0040` | `+0.0030` | **`-0.0176`** | `+0.0000` | **`-0.0152`** |
| `add_ll_0.02` | `-0.0066 [-0.0102, -0.0036]` | `-0.0139` | `+0.0014` | `+0.0030` | `+0.0000` | `+0.0146` |

**Decision for Track 1A:** **`NO_GO`** — cross-instrument peak-survival likelihood does not separate residual post-`t1a_v2` false library promotions from true `twins` hits. Production library code remains untouched.

---

## Artifacts & Reproducibility

- [bridge_model.py](bridge_model.py): Leak-free paired corpus extraction, stereo-stripped descriptors, 5-fold `IK14`-OOF two-stage GBDT + precursor-depletion head, and spectrum translation metrics.
- [track1a_bridge_eval.py](track1a_bridge_eval.py): Evaluation 2 (`dev04` Track 1A cross-instrument likelihood & variant sweep against frozen `wave_d_s4_t1a_v2_t1c`).
- [run_pg05.py](run_pg05.py): End-to-end runner (`308.17 s` on local CPU, `0 CU`, `0` CASMI reads).
- [bridge_gate_report.json](bridge_gate_report.json): Complete structured JSON report (`0` `.joblib` files).
- [summary.json](summary.json): Experiment summary registry entry (`INFRA`).
- [test_pg05_crossinst_bridge.py](../../tests/test_pg05_crossinst_bridge.py): Unit & zero-leak/report-integrity tests.

## Proposed `graveyard.jsonl` Entry (for integrator)

```json
{"id": "pg05-paired-crossinst-bridge-04dec", "date": "2026-12-04", "track": "track3", "idea": "PG-05", "verdict": "DROP", "reason": "IK14-disjoint Orbitrap/QTOF -> timsTOF two-stage GBDT peak-survival bridge fails BOTH gates (0 CU, 0 CASMI reads, 0 leaks). Eval 1 (GLACIER v3 133k Orbitrap CHO data-bridge, gate >= +0.05 F1@1%): NO_GO — overall clean OOF +0.0631 F1@1% (3,459 pairs) is 100% an enveda-180 library artifact (+0.0748 e180 vs -0.0215 non-e180 metasci, -0.0245 OOF CHO, -0.0317 zero-shot non-e180 n=5,519, -0.0219 zero-shot CHO n=126); metasci-only (+0.0025 OOF CHO) and 5,519-pair non-e180 diagnostic upper bound (+0.0357 all, -0.0038 CHO) also fail, with oracle existing-peaks CHO ceiling capped at F1@1%=0.47-0.50 because ~50% of timsTOF CHO peaks are absent from Orbitrap. Eval 2 (Track 1A cross-instrument library likelihood on dev04 wave_d_s4_t1a_v2_t1c): NO_GO — enveda_0_4 cross-inst separation ROC-AUC is 0.57-0.59 vs raw lib_sim 0.7407, and best twins-safe rule gains only +0.0004 [+0.0000,+0.0010] np_0_4 noref.", "record": "pipeline/results/pregate_pg05_crossinst_bridge/README.md"}
```
