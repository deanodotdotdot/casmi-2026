# W12 Priority 3 — Re-opened Idea `#60`: TIMS-Bench 27 Non-NIST Study MGFs + LC-RT / IIMN Multi-Adduct Propagation (`0.0 CU`)

- **Branch:** `exp-w12-timsbench-iimn`
- **Verdict:** **PASS (`>= 400` leak-free real-`timsTOF` CHO/NP keys cleared at `<= 2%` decoy FDR; `317,375` 100%-decontaminated unlabelled real-`timsTOF` spectra — `287,914` strictly non-*Piper* — ready for Priority 4 `DreaMS` SSL)**
- **Compute / CASMI:** `0.0 GPU CU`, `0` CASMI files read, `0` writes to `/home/dean/mass-spec/build/`.

## 1. Provenance & NIST-Free Verification

- **Source:** Zenodo `20816379` (`data_clean_2026-06-23.zip`, `9,122,277,960` bytes, `CC-BY-4.0`, verified MD5 `89c87d04ffe2d2314f0ed474c2e11e8d`).
- **Strict NIST exclusion:** `data_clean_tmp/library_spectra/all_sorted_library_spectra.parquet` was **never opened or extracted**. Only the **27 non-NIST study MGFs** across **13 Bruker timsTOF studies** (`10` `public_dataset/` + `3` `groundtruth_dataset/` studies) were parsed strictly as text via `parse_timsbench_mgfs.py`.
- **Raw archive cleanup:** The `9.12 GB` raw ZIP was deleted immediately after `timsbench_27studies_spectra.parquet` was verified.

## 2. Built Artifacts (in Worktree `build/w12_timsbench_iimn/`)

| Artifact | Rows | Size | SHA-256 | Intended Downstream Use |
|---|---:|---:|---|---|
| `build/w12_timsbench_iimn/timsbench_27studies_spectra.parquet` | `317,375` (`287,914` non-*Piper*) | `100,001,987` B (`100.00 MB`) | `8caea49e839137a31f9c15b8c7b9e2aa107e904ca837d66e49fbd2608b1da0cf` | 100% `dev04`/`test.parquet`-decontaminated (`0` overlaps at `10 ppm` & `cos >= 0.85`); includes `overlaps_piper_study` (`study_id == "MSV000090327"`, `29,461` rows) so Priority 4 `DreaMS` SSL (`#14a`) pairs `287,914` strictly non-*Piper* TIMS-Bench + `228,128` clean *Piper* = **`516,042`** unique clean real Bruker `timsTOF` spectra (`545,503` if including `MSV000090327` FBMN consensus) |
| `build/w12_timsbench_iimn/iimn_propagated_pack.parquet` | `436` | `270,445` B (`0.27 MB`) | `9a7a757cc01abe02d990054f0ae4de43ba7d9089f73cb9f18dce51ca718e2a36` | Leak-free real-`timsTOF` supervised multi-adduct pack (`ent >= 0.85`, `|ΔRT| <= 0.75 s`, `<= 3 ppm`, `+7.03 Da` decoy FDR `1.89%`) |

## 3. Leakage Guards

- Excluded all **`15,330` banned keys** from `collect_banned_keys()` (`579` `final_slice_t1.txt`, `5,806` `exclude_keys.txt`, `683` `exclude_alias_keys.txt`, `12,007` `dev04` truth keys; `0` CASMI files read).
- Excluded every unlabelled spectrum within **`10 ppm` AND `fragment_cosine >= 0.85`** of ANY `dev04` (both `+` and `-`) or `data/competition/test.parquet` spectrum (and dropped all `12,792` matching rows directly from `timsbench_27studies_spectra.parquet` on disk via `decontaminate_timsbench_parquet.py`):
  - TIMS-Bench dropped on disk: `12,792` (`330,167 -> 317,375` 100%-clean rows; `29,461` flagged `overlaps_piper_study=True` for `MSV000090327`, `287,914` strictly non-*Piper*).
  - *Piper* excluded: `39` -> `228,128` clean rows.
  - Combined clean unlabelled corpus: **`545,503`** rows (**`516,042`** strictly study-disjoint when filtering `~overlaps_piper_study`).
- Verified `0` `dev04`/`test.parquet` (`10 ppm`, `cos >= 0.85`) rows remain in `timsbench_27studies_spectra.parquet` on disk (`test_w12_timsbench_iimn.py`).
- Reference library: `686,589` non-`enveda-180`, non-banned spectra (`77,194` unique keys).
- Verified `0` overlap between `iimn_propagated_pack.parquet` and `collect_banned_keys()` on **both** stored `inchikey14` and RDKit-recomputed `MolToInchiKey(smiles)[:14]` (`test_w12_timsbench_iimn.py`).

## 4. Anchor Lock & `+7.03 Da` Decoy FDR Results

### Default Window (`|ΔRT| <= 1.5 s`, `<= 5 ppm`)

| Min Entropy | Locked Peaks (dedup) | Unique IK14 | CHO / NP IK14 | Real Prop Hits | `+7.03 Da` Decoys | Decoy FDR | `<= 2%` |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| `>= 0.85` | `343` | `228` | `170` | `142` | `7` | `4.93%` | No |
| `>= 0.80` | `958` | `495` | `352` | `497` | `30` | `6.04%` | No |
| `>= 0.75` | `1,941` | `785` | `548` | `884` | `47` | `5.32%` | No |

*Note:* Because `iimn_fbmn.mgf` consensus tables pack `30k–55k` study features into one LC gradient, `±1.5 s` admits ~5% random co-elution collisions. Tightening the co-elution window to Bruker `timsTOF` FBMN precision (`0.5–0.75 s`, `3 ppm`) drops decoy FDR to `0.00%–1.89%`:

### Tight FBMN Window Sweep (`+7.03 Da` Decoy Control)

| Operating Point | Unique IK14 | CHO / NP IK14 | Real Prop Hits | Decoys | Decoy FDR | `<= 2%` | Pack Rows |
|---|---:|---:|---:|---:|---:|:---:|---:|
| `ent_0.85_rt0.5s_3ppm` | `228` | `170` | `64` | `0` | **`0.00%`** | **YES** | `402` |
| `ent_0.85_rt0.5s_5ppm` | `228` | `170` | `69` | `1` | **`1.45%`** | **YES** | `406` |
| **`ent_0.85_rt0.75s_3ppm` (selected)** | **`228`** | **`170`** | **`106`** | **`2`** | **`1.89%`** | **YES** | **`436`** |
| `ent_0.80_rt0.5s_3ppm` | `495` | `352` | `218` | `6` | `2.75%` | No | `1,121` |
| `ent_0.75_rt0.5s_3ppm` | `785` | `548` | `391` | `10` | `2.56%` | No | `2,242` |

### Selected Pack Breakdown (`ent_0.85_rt0.75s_3ppm`, `436` rows) & Combined Real-`timsTOF` Yield

- **Breakdown:** `343` locked anchors + `93` LC-RT propagated multi-adduct spectra (`100%` positive polarity `+`; `232` with explicit CE: `20 eV` 97, `30 eV` 25, `35 eV` 25, stepped/other 85).
- **Adducts:** `[M+H]+` `286`, `[M+Na]+` `58`, `[M+NH4]+` `54`, `[M-H2O+H]+` `22`, `[M+K]+` `14`, `[M-2H2O+H]+` `2`.
- **Union with W9-G `MetaSci` (`406` gold Bruker `timsTOF Pro 2` spectra, `265` unique IK14s, `252` CHO/NP):**
  - **Total unique leak-free real-`timsTOF` IK14s:** **`473`**
  - **Total unique leak-free real-`timsTOF` CHO/NP IK14s:** **`403`** (**CLEARS `>= 400` CHO/NP key gate** at `1.89% <= 2%` decoy FDR!)
  - **Total real-`timsTOF` supervised spectra:** **`842`** (`436` IIMN + `406` MetaSci).

## 5. Verification

- `pytest -q pipeline/tests/test_w12_timsbench_iimn.py pipeline/tests/test_repo_invariants.py`: **13 passed, 0 failed**.
- `summary_registry.py validate`: **OK**.
