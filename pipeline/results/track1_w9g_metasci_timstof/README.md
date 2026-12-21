# W9-G — Idea #54: Ingest CC0 `MSV000101494` MetaSci Bruker timsTOF Pro 2 Standards into `reference/` (Zero Retraining)

- **Date:** 2026-12-03
- **Branch:** `exp-w9g-metasci-wire` (initial evaluation on `exp-w9g-metasci-timstof-ref`)
- **Track:** Track 1 (Zero-retraining reference library expansion)
- **Incremental Baseline:** `wave_d_s4_t1a_v2_t1c` (official `judge.py cube --tier dev04` baseline: `wave_d_s4_t1a`)
- **Compute / Guards:** `0 GPU CU` (CPU-only), `1` locked pre-merge external CASMI check after fresh read-only reviewer `PASS` (`rev-w9g-premerge`, `#82`), `0` Kaggle uploads
- **Verdict:** **`KEEP`** *(promoted per explicit user ruling of 3 December 2026 as a zero-reupload `1.1 MB` opt-in `extra_reference_parquet` overlay)*

---

## 1. Hypothesis & Pre-Registered Keep Gates

**Hypothesis:** Ingesting the CC0 1.0 Aristotle University of Thessaloniki MetaSci standard mixes acquired on a Bruker timsTOF Pro 2 (`MSV000101494`) into `reference/` (zero retraining) would either:
1. **Gate 1 (Direct `dev04` `twins` / `has_ref_twins` lift):** Improve `np_0_4 twins` or `dev_0_4 has_ref_twins` by **`> +0.0005`** paired MRR@25 (more molecules up than down) with `np_0_4 noref >= -0.0005` and `enveda_0_4 noref >= -0.0010`; **or**
2. **Gate 2 (Net-new timsTOF coverage):** Add **`>= 75`** verified non-banned (`~collect_banned_keys() & ~final_slice_t1`) net-new timsTOF `IK14`s **and** **`>= 300`** upgraded existing-`IK14` timsTOF spectra with zero `np_0_4` / `enveda_0_4` `noref` harm (`>= -0.0002`) and non-negative `twins` (`>= 0.0000`).

---

## 2. Step 1 & Step 2 — Download, Resolution, Join & Cleaning Summary

- **Step 1 (`download_metasci.py`, `PROVENANCE.json`):**
  - Downloaded **only** the `165` MetaboScape annotation CSVs (`0.61 MB`) from `search/Search Engine Files/` and `163` processed MGF peak lists (`105.89 MB`) from `peak/Peak List Files/` (`106.50 MB` total, well below the `2 GiB` cap; **`0`** raw `.d` directories downloaded).
  - Every file's relative path, FTP path, byte size, SHA-256, and `CC0 1.0` licence provenance is recorded in [`PROVENANCE.json`](PROVENANCE.json).
- **Step 2 (`resolve_and_ingest.py`, `ingest_report.json`):**
  - Parsed all `165` CSVs (`148` Schema A + `17` Schema B; `7,606` rows, `928` named rows, `648` unique named compounds).
  - Resolved **`643 / 648` (`99.23%`)** unique compounds (`398` KEGG REST, `245` PubChem name) to canonical SMILES and `structures.competition_key(smiles)` (`IK14`) with **`0` formula mismatches** (`0` deuterated compounds).
  - Paired all **`163 / 163`** MGFs 1-to-1 with CSVs (normalizing 3 CSV filename typos: `FE 4.4`, `ME 11.2`, `PE 14.4`).
  - Joined `MSLEVEL=2` spectra strictly (Schema B: exact `FEATURE_ID`; Schema A: `|ΔRT| <= 0.03 min` and `|Δm/z| <= 0.005 Da` with unique-match enforcement): `953` matched (`897` Schema A, `56` Schema B, `0` ambiguous multi-matches).
  - After `clean.adducts.norm_adduct`, `|ppm_error| <= 10.0 ppm` (`22` dropped), `clean.peaks.clean_peaks`, and `>= 2` peaks (`20` empty, `54` `< 2` peaks, `9` unresolved, `2` invalid adduct), **`846` verified Bruker timsTOF Pro 2 spectra (`542` unique `IK14`s)** passed `clean.schema.validate` 100%.

### Clean Non-Banned (`~collect_banned_keys() & ~final_slice_t1`) timsTOF Pro 2 Counts

| Metric | Count | Gate 2 Requirement | Status |
|---|---:|---|---|
| Total non-banned clean timsTOF spectra | **406** | — | — |
| Non-banned `CHO` timsTOF spectra | **166** | — | — |
| Non-banned unique `IK14`s | **265** | — | — |
| **Net-new `IK14`s** (not in existing `reference/`) | **45** (`27` CHO, `60` spectra) | `>= 75` | **FAIL (`45 < 75`)** |
| **Upgraded existing `IK14`s** (already in `reference/`) | **220** (`346` spectra) | `>= 300` spectra | PASS (`346 >= 300`) |
| By adduct (non-banned) | `[M+H]+`: 295, `[M-H]-`: 82, `[M+NH4]+`: 14, `[M+Na]+`: 12, `[M-H2O+H]+`: 3 | — | — |

---

## 3. Step 3 & Step 4 — Worktree-Isolated `dev04` Evaluation & `RefParentIndex` LAO

- **Step 3 (`build_augmented_ref.py`, `augmented_ref_report.json`):**
  - Built worktree-isolated `build/metasci_msv000101494/reference_plus_metasci/` (`2,235,970 + 846 = 2,236,816` spectra, `274,830` keys).
  - Verified `MSV000101494` is completely independent of all 4 `dev04` evaluation datasets.
  - Augmented `hide_noref.parquet` with all MetaSci answer rows (`208` `public_np`, `67` `enveda`, `10` `timsbench`, `141` `gnps`) and asserted **`0`** answer-`IK14` MetaSci rows visible in `noref`. Kept MetaSci rows visible in `hide_twins.parquet`.

### Direct Paired Evaluation vs `wave_d_s4_t1a_v2_t1c` (`dev04`, 10,000-rep bootstrap, `dev04_metasci_eval.json`)

| Slice | Mode | N | Base (`t1a_v2_t1c`) | + MetaSci | Paired Diff | 95% CI | Up / Down |
|---|---|---:|---:|---:|---:|---|---:|
| `np_0_4` | `noref` | 1,029 | 0.7181 | 0.7181 | **+0.0000** | `[+0.0000, +0.0000]` | `+0 / -0` |
| `enveda_0_4` | `noref` | 168 | 0.8590 | 0.8590 | **+0.0000** | `[+0.0000, +0.0000]` | `+0 / -0` |
| `timsbench` | `noref` | 17 | 0.9118 | 0.9118 | **+0.0000** | `[+0.0000, +0.0000]` | `+0 / -0` |
| `np_cho` | `noref` | 717 | 0.6496 | 0.6496 | **+0.0000** | `[+0.0000, +0.0000]` | `+0 / -0` |
| `dev_pubchem_only` | `noref` | 501 | 0.7029 | 0.7029 | **+0.0000** | `[+0.0000, +0.0000]` | `+0 / -0` |
| `dev_0_4` | `noref` | 3,370 | 0.6525 | 0.6525 | **+0.0000** | `[+0.0000, +0.0000]` | `+0 / -0` |
| **`np_0_4`** | **`twins`** | 1,029 | 0.786524 | 0.787010 | **`+0.000486`** | `[+0.0000, +0.0015]` | **`+1 / -0`** |
| `enveda_0_4` | `twins` | 168 | 0.934474 | 0.937450 | `+0.002976` | `[+0.0000, +0.0089]` | `+1 / -0` |
| `timsbench` | `twins` | 17 | 1.0000 | 1.0000 | `+0.0000` | `[+0.0000, +0.0000]` | `+0 / -0` |
| `np_cho` | `twins` | 717 | 0.727834 | 0.728531 | `+0.000697` | `[+0.0000, +0.0021]` | `+1 / -0` |
| `dev_0_4` | `twins` | 3,370 | 0.692386 | 0.692535 | `+0.000148` | `[+0.0000, +0.0004]` | `+1 / -0` |
| `np_0_4_has_ref` | `twins` | 916 | 0.816126 | 0.816672 | `+0.000546` | `[+0.0000, +0.0016]` | `+1 / -0` |
| **`dev_0_4_has_ref`** | **`twins`** | 2,001 | 0.872752 | 0.873002 | **`+0.000250`** | `[+0.0000, +0.0008]` | **`+1 / -0`** |

- **Official `judge.py cube --tier dev04 --baseline wave_d_s4_t1a`** ([`judge_cube_dev04.json`](judge_cube_dev04.json)): `np_0_4 noref = +0.0157 [+0.0104, +0.0215]` (identical to `wave_d_s4_t1a_v2_t1c`), `np_0_4 twins = +0.0022 [-0.0029, +0.0072]`.
- **Promotion & Coverage Diagnostics:**
  - **`0`** newly covered `has_ref_twins` molecules (`2,001 -> 2,001` on `dev_0_4`, `916 -> 916` on `np_0_4`).
  - **`0`** new library promotions across all 4 `dev04` datasets in both `noref` and `twins`.
  - The sole moving molecule across all 3,370 `dev_0_4` molecules is `ev-12871ba853517d89` (`enveda_natural_products`, fold 3), whose already-promoted answer moved Place `2 -> 1` via a timsTOF entropy tiebreak.
- **`RefParentIndex` LAO (`Condition B`, `e180` excluded per `#51a`, `dev04_metasci_eval.json`):**
  - Across `1,028` `np_0_4` molecules: grounded parents `7,820 -> 7,823` (`+3`), raw Stage-1 hits **`560 -> 560 (+0)`** (`public_np 433->433`, `enveda 116->116`, `timsbench 11->11`).

---

## 4. User Promotion Ruling (3 December 2026), Opt-In Wiring & Locked External CASMI Check

Although the initial standalone rebuild gates (`>= +0.0005` `dev04` `twins`, `>= 75` net-new non-banned `IK14`s) were missed under the assumption of rebuilding and re-uploading the `1.8 GiB` `reference/` dataset, the user explicitly instructed on **3 December 2026** to **include W9-G (`MSV000101494`)** because it is purely additive (`+0.0000` `noref`, `+1/-0` `twins`, `846` verified real Bruker timsTOF Pro 2 spectra / `542` `IK14`s) and can be shipped as a **`1.1 MB` opt-in `extra_reference_parquet` overlay** with zero `1.8 GiB` `reference/` rebuild or Kaggle re-upload.

- **Production wiring (`exp-w9g-metasci-wire`, commit `57e902d2`, pre-merge `VERDICT: PASS` by `rev-w9g-premerge` in [`reviewer_pass_record.md`](reviewer_pass_record.md)):**
  - `Reference.with_extra_parquet` (`pipeline/isomer_rank/reference.py`): pure NumPy + PyArrow (zero RDKit import), bit-for-bit identical to `reference.build(base + extra)`, merges `846` MetaSci spectra onto `2,235,970` base spectra (`2,236,816` total, `+45` keys) in **`0.46–0.55 s`**.
  - Wired once in `pipeline/isomer_rank/stage.py`, declared in `pipeline/config.py` (`extra_reference_parquet`), `pipeline/deploy/notebook.py`, `pipeline/deploy/kaggle_upload.py`, and profile `wave_d_s4_t1a_v2_t1c_reach_v3_p12_hygiene_metasci`.
  - Pure-parser `clean/metasci.py` (Schema A/B CSV + MGF, zero network calls).
  - Verified artifact `metasci_clean.parquet`: `1,098,805` bytes, SHA-256 `90f6de4c986edb837d261418c30402755d376b9796ebed86d074237a83143d74`.

### Locked Pre-Merge External CASMI Check ([`casmi_external_check.json`](casmi_external_check.json), 10,000-rep paired bootstrap)

Run once via [`eval_casmi_w9g_metasci.py`](eval_casmi_w9g_metasci.py) behind `--casmi-locked --reviewer-pass-record reviewer_pass_record.md` with augmented `hide_noref` (`4` `casmi2022_transfer` and `3` `casmi2017` MetaSci answer rows hidden; `0` leaked asserted; `0` source overlap with CASMI):

| Dataset | Mode | Stratum | N | Base (`t1a_v2_t1c`) | + MetaSci | Paired Diff | 95% CI | Up / Down | New Promos |
|---|---|---|---:|---:|---:|---:|---|---:|---:|
| `casmi2022_transfer` | `noref` | `all` | 467 | 0.5153 | 0.5153 | **+0.0000** | `[+0.0000, +0.0000]` | `+0 / -0` | `0` (`60 -> 60`) |
| `casmi2022_transfer` | `noref` | `annotated` | 249 | 0.6180 | 0.6180 | **+0.0000** | `[+0.0000, +0.0000]` | `+0 / -0` | — |
| `casmi2022_transfer` | `noref` | `pubchem_only` | 218 | 0.3980 | 0.3980 | **+0.0000** | `[+0.0000, +0.0000]` | `+0 / -0` | — |
| `casmi2022_transfer` | `noref` | `unseen_noref` | 372 | 0.4574 | 0.4574 | **+0.0000** | `[+0.0000, +0.0000]` | `+0 / -0` | — |
| `casmi2022_transfer` | `noref` | `unseen_noref_annotated` | 171 | 0.5648 | 0.5648 | **+0.0000** | `[+0.0000, +0.0000]` | `+0 / -0` | — |
| `casmi2022_transfer` | `twins` | `all` | 467 | 0.5270 | 0.5270 | **+0.0000** | `[+0.0000, +0.0000]` | `+0 / -0` | `0` (`106 -> 106`) |
| `casmi2022_transfer` | `twins` | `annotated` | 249 | 0.6380 | 0.6380 | **+0.0000** | `[+0.0000, +0.0000]` | `+0 / -0` | — |
| `casmi2022_transfer` | `twins` | `pubchem_only` | 218 | 0.4003 | 0.4003 | **+0.0000** | `[+0.0000, +0.0000]` | `+0 / -0` | — |
| `casmi2022_transfer` | `twins` | `unseen_noref` | 372 | 0.4574 | 0.4574 | **+0.0000** | `[+0.0000, +0.0000]` | `+0 / -0` | — |
| `casmi2017` | `noref` | `all` | 164 | 0.7007 | 0.7007 | **+0.0000** | `[+0.0000, +0.0000]` | `+0 / -0` | `0` (`18 -> 18`) |
| `casmi2017` | `noref` | `annotated` | 158 | 0.7109 | 0.7109 | **+0.0000** | `[+0.0000, +0.0000]` | `+0 / -0` | — |
| `casmi2017` | `twins` | `all` | 164 | 0.7368 | 0.7368 | **+0.0000** | `[+0.0000, +0.0000]` | `+0 / -0` | `0` (`54 -> 54`) |
| `casmi2017` | `twins` | `annotated` | 158 | 0.7433 | 0.7433 | **+0.0000** | `[+0.0000, +0.0000]` | `+0 / -0` | — |
