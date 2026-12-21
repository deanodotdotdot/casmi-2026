# Experiment 4: Permitted Public Natural-Product & Metabolite Database Coverage Audit

- **Worktree:** `/home/dean/mass-spec-exp-cause1-db-audit`
- **Index audited:** `/home/dean/mass-spec/build/formula_to_isomer/index` (`90,476,057` rows across `2,857,800` formulas; `1,125,890` Tier A biological rows)
- **Canonicalization:** Exact pipeline `pipeline.formula_to_isomer.structures.neutral_form` + `competition_key` (`RDKit 2026.03.3`, verified `0 / 1,000` cache conflicts against live index rows)
- **Dev crowding query set (STRICT CASMI LOCK — ZERO CASMI 2022/2017 reads):** `1,012` unseen dev molecules in folds `0–4` (`168` Enveda natural products + `844` Public natural products; `1,012 / 1,012 = 100%` already in our 93M index Tier A)
- **Full machine-readable output:** [`exp4_results.json`](file:///home/dean/mass-spec-exp-cause1-db-audit/build/db_audit/exp4_results.json)

---

## Executive Summary

1. **Public natural-product and metabolite databases are already 99.6–99.99% inside our 93M index.** Across all 20 clean natural-product and metabolite databases audited (on disk + freshly downloaded permitted public releases), **`12,238`** valid structures are absent from our 93M index — but **`82.9%` (`10,148`) lie outside the `150–1200 Da` mass scope** (`2,137 < 150 Da`, `8,011 > 1200 Da`, outside both PubChem's `MASS_RANGE` and the hidden test's `157–1,159 Da` scope).
2. **Only `2,090` valid clean NP/metabolite structures are missing inside `150–1200 Da` (`2,045` inside `157–1,159 Da`) — and `595` (`28.5%`) of those are tautomer-enumeration duplicates of molecules ALREADY in our index.** Removing plain-`InChIKey14` duplicates already in COCONUT/pool leaves **`1,495` genuinely novel in-scope NP/metabolite skeletons** (**`1,097`** strictly CC0/CC BY/CC BY-NC/CC BY-SA licensed, excluding unstated-license NPASS 3.0 and SMSD Saponins).
3. **Top genuine non-PubChem/non-COCONUT contributors (in-scope `150–1200 Da`, novel skeletons):**
   - **ChEBI (Nov 2026, CC BY 4.0):** `654` (`616` from SMILES + `38` rescued from `standard_inchi` after catching a Marvin aromatic-`n` kekulization quirk)
   - **SMSD Saponins (license unstated, GraphQL):** `383` (100% heavy `>=500 Da`, 324 in `700–1200 Da`, 97% CHO)
   - **MIBiG 4.0 (CC BY):** `279` (microbial BGC natural products; `22` brand-new formulas)
   - **NP Atlas 3.0 (CC BY-NC):** `64`
   - **LOTUS Wikidata 2026-10-19 (CC BY):** `42`
   - **LIPID MAPS LMSD (CC0):** `42`
   - **NPASS 3.0 (license unstated):** `15`
   - **COCONUT 2.0 (CC0):** only `4` truly missed single-component molecules (plus `10` desalted salt parents) — effective coverage is `99.999%`.
4. **Crowding cost is essentially zero (`median +0.0`, `p90 +1.0`, `mean +0.20` extra rivals per `±5 ppm` window)** against the legacy unguarded crowding bar (`+4` median / `+17` p90) and our baseline index (`100.5` median Tier A, `3,201` median Tier A+B). By contrast, **`gnps_multiplex`** (`72,125` in-scope missing conjugates) adds `median +1.0`, `p90 +12.0`, `mean +4.15`, `max 65` rivals/window.
5. **Strategic Verdict for Cause 1 (Class 3 recall):** Adding the `~1,097–1,495` genuinely missing public NP/metabolite structures is a **zero-crowding-risk hygiene win** (rich in `>=500 Da` natural products: `52.1%` are `>=500 Da`), **but it will NOT materially move Class 3 recall** (`+0.13%` of Tier A). Experiment 4 decisively rules out "missing public NP structure databases" as a primary lever for Class 3; meaningful Class 3 reach requires targeted structure generation/enumeration, not more database scraping.

---

## Part 4A — Audit of Databases in `/home/dean/mass-spec/data/`

*(Note: Several directories in `/home/dean/mass-spec/data/` had raw files pruned after `build/clean/combined.parquet` and `build/pool/pool.parquet` were created, leaving only `SOURCE.md`. Compact permitted files `<100 MB` were re-downloaded cleanly into `build/db_audit/downloads/` for full auditing; larger cleaned libraries were verified via `combined.parquet`.)*

### Table 4A-1: Structure & Spectral Databases (SMILES/InChI Audited)

| Dataset | Raw rows | Valid unique `(fk, key)` | In 93M index (%) | Missing valid (all) | Missing `150–1200 Da` | Tautomer dup already in pool/COCO | Genuinely novel `150–1200 Da` | Brand-new formulas (`150–1200`) | Dropped unique SMILES |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`coconut_2026_10`** (on disk, CC0) | 738,794 | 469,905 | 469,483 (99.91%) | 422 | 343 | 339 | **4** | 0 | 6,644 |
| **`chebi_nov2026`** (SMILES, CC BY 4.0) | 201,766 | 123,291 | 117,226 (95.08%) | 6,065 | 808 | 190 | **618** | 38 | 28,494 |
| └ `chebi_unparsable_inchi_rescue` (`standard_inchi` rescue) | 12,781 | 10,465 | 10,132 (96.82%) | 333 | 93 | 54 | **39** | 2 | 567 |
| **`isdb_lotus`** (on disk, CC BY 4.0) | 298,084 | 148,722 | 148,591 (99.91%) | 131 | 98 | 92 | **6** | 0 | 213 |
| **`massbank_2026_03`** (on disk, incl. GC/EI/CI) | 139,006 | 17,020 | 16,341 (96.01%) | 679 | 4 | 1 | **3** | 0 | 1,265 |
| **`mona_natural_products_all`** (all 13 zips on disk) | 59,601 | 3,770 | 3,768 (99.95%) | 2 | 0 | 0 | **0** | 0 | 76 |
| └ `mona_pfp_uvpd_only` (excluded from `combined`) | 4,747 | 1,640 | 1,640 (100.00%) | 0 | 0 | 0 | **0** | 0 | 10 |
| **`boku_flavonoids`** (on disk, CC BY 4.0) | 7,787 | 239 | 239 (100.00%) | 0 | 0 | 0 | **0** | 0 | 0 |
| **`cembio_oxylipins`** (all 4 MGFs in zip, CC BY 4.0) | 1,764 | 203 | 203 (100.00%) | 0 | 0 | 0 | **0** | 0 | 0 |
| **`plant_metabolite_library`** (SQLite, CC BY 4.0) | 506 | 397 | 397 (100.00%) | 0 | 0 | 0 | **0** | 0 | 22 |
| **`utrecht_endogenous`** (CSV+MGF, CC BY 4.0) | 2,425 | 98 | 98 (100.00%) | 0 | 0 | 0 | **0** | 0 | 1 |
| **`expolib`** (ESI+/ESI- MSP, CC BY 4.0) | 4,096 | 166 | 166 (100.00%) | 0 | 0 | 0 | **0** | 0 | 0 |
| **`cbio_inhouse`** (MSP SMILES subset, CC0) | 1,815 | 81 | 81 (100.00%) | 0 | 0 | 0 | **0** | 0 | 0 |
| **`gnps_reframe_orbitrap`** (pos+neg MGF, CC0) | 13,298 | 8,010 | 8,010 (100.00%) | 0 | 0 | 0 | **0** | 0 | 35 |
| **`combined_cleaned_library`** (`combined.parquet`) | 2,235,970 | 274,661 | 274,661 (100.00%) | 0 | 0 | 0 | **0** | 0 | 120 |
| **`competition_train`** (`train.parquet` raw) | 2,539,608 | 274,096 | 273,628 (99.83%) | 468 | 404 | 0 | **404** | 9 | 100 |
| **`gnps_small_libraries_all`** (7 MGFs on disk) | 9,097 | 3,010 | 1,937 (64.35%) | 1,073 | 1,068 | 0 | **1,068** | 3 | 729 |
| └ `GNPS-SYNTHESIS-CARNITINES` (flagged synthetic) | 1,559 | 803 | 148 (18.43%) | 655 | 655 | 0 | **655** | 0 | 0 |
| └ `N-ACYL-DIPEPTIDES` (flagged synthetic) | 2,087 | 442 | 30 (6.79%) | 412 | 412 | 0 | **412** | 3 | 0 |
| └ Other 5 GNPS small libs (`TUEBINGEN`, `SUMNER`, `LIPID-MAPS`, `NIH`, `DRUGS-OF-ABUSE`) | 5,451 | 1,823 | 1,817 (99.67%) | 6 | 1 | 0 | **1** | 0 | 729 |
| **`gnps_multiplex`** *(SEPARATE — Tier C failed on Kaggle)* | 270,901 | 82,897 | 10,726 (12.94%) | 72,171 | 72,125 | 0 | **72,125** | 1,982 | 164 |

*Zero `key_in_index_other_formula` collisions were observed across all 34 datasets.*

### Table 4A-2: InChIKey-Only & Unstructured / Pruned Datasets in `data/`

- **`norman_susdat` (`SusDat_InChIKeys_20250603.txt`, CC BY 4.0):** `104,174` unique 14-char blocks -> `73,153` found in `index.arrow` `key`, `76,950` in `pool.parquet` `molecule_key`, `77,209` in `{index, pool, COCONUT plain_ik14}` (`26,965` absent; note SusDat contains inorganics, metals, salts, `<150 Da` small pollutants, PFAS polymers `>1200 Da`, and ~3.8% plain-vs-tautomer key shifts).
- **`pubchemlite` (v3.3.0, CC BY 4.0, 200 MB > 100 MB cap):** `469,602` PubChem CIDs -> `411,707` blocks in `pool.parquet` (`build_counts.json`). 100% PubChem CIDs by construction; the remaining ~58k CIDs are stereoisomers sharing blocks, salts/mixtures, or compounds outside `150–1200 Da`.
- **`tims_bench_plant` (`plant_spikein_lib.pq`, CC BY 4.0):** `39 / 39` (100%) covered (`38` direct match + 39th `GVKKJJOMQCNPGB` cryptotanshinone present in COCONUT & ChEBI under a tautomer-shifted `competition_key`).
- **`cbio_inhouse` (InChIKey-only rows):** `372` unique blocks -> `312` in index/pool, `313` including COCONUT plain IK14 (`59` absent — mostly salts/tautomer-shifted/low-mass entries).
- **Other `data/` directories:** `luebeck_ms2` (506 compounds, 0 SMILES/InChIKeys, 461 HMDB IDs); `clead` (1.28 GB, names only, no SMILES/InChIKeys); `ornl_metasci` (empty, OSTI HTML failure); `tims_bench` (9.1 GB zip; `all_sorted_library_spectra.parquet` is NIST-banned); `snyder_ms2` (`426+396`), `margherita` (`556`), `multims2` (`2,667`), `gnps_library` (`801`), `enveda180_public` (`182,941`) all covered 100% via `combined.parquet` / `train.parquet`.

### Key Forensic Findings on Drop Reasons & Silent Leaks (COCONUT, ChEBI, `train.parquet`)

1. **COCONUT 2.0 (`6,644` dropped unique SMILES; `422` missing valid):**
   - **Drop reasons (unique SMILES):** `several_components`: **4,247** (`3,429` valid after largest-fragment desalting -> `3,419` already in index, only **`10` missing in `150–1200 Da`**!); `element_outside_the_ten`: **1,181** (`Si: 378`, `B: 194`, `As: 141`, `Se: 109`, `Fe: 55`, `Co: 53`, `Mg: 42`, `Hg: 20`); `fails_the_rules:parity`: **799** (**100% explicit free radicals** `[C]`, `[NH]`, `[O]` in the checked subset `714/714` — zero valid closed-shell permanent cations dropped because `H' = H - q` preserves quaternary ammonium/flavylium/thiazolium cations!); `count_overflows_the_key`: **330** (giant `>1200 Da` peptides/polysaccharides); `fails_the_rules:carbon`: **82**; `unparsable`: **4**; `fails_the_rules:rdbe`: **1** (`C[SH](C)(O)=S`).
   - **Root cause of all `422` "missing" valid COCONUT entries:** **100% (`422/422`)** were shadowed in `clean/lookup.py:coconut_structures()` by an earlier COCONUT row sharing the exact same plain `standard_inchi_key[:14]`. Of those, **`418`** are tautomer-overflow artifacts (e.g. imidic-acid `/C(O)=N/` vs amide `C(=O)N` on large cyclic peptides hitting RDKit `maxTautomers = 1000`, or flavylium resonance forms) whose molecule is **already in our 93M index**! Only **`4`** valid single-component COCONUT molecules were truly dropped (because an earlier row with the same `ik14` was a radical that failed parity).
2. **ChEBI Nov 2026 (`28,494` dropped unique raw SMILES; `6,065 + 333` missing valid):**
   - **Major parser quirk caught:** **`13,109`** unique ChEBI SMILES (`13,180` rows) failed `Chem.MolFromSmiles` (`unparsable`) because ChemAxon/Marvin writes aromatic indole/pyrrole/imidazole nitrogens as bare lowercase `n` instead of `[nH]` (`12,788` rows kekulization fail; `386` `*`; `6` R-groups). Rescuing `12,781` of these via ChEBI's `standard_inchi` column recovers **`10,465` valid structures**, of which **`10,132` (`96.82%`)** are already in our 93M index and only **`93`** are missing in `150–1200 Da` (`39` genuinely novel skeletons).
   - **Other ChEBI drop reasons:** `element_outside_the_ten`: **9,685** (dominated by **`*` Markush/polymer wildcards: `7,755`**, plus `Si: 225`, `Se: 175`, `B: 169`, `As: 165`, `Fe: 161`, `Mg: 112`); `several_components`: **4,643** (`3,271` valid after desalting -> `3,125` already in index, `91` missing in `150–1200 Da`); `fails_the_rules:carbon`: **464**; `count_overflows_the_key`: **440**; `fails_the_rules:parity`: **101** (radicals); `negative_hydrogen`: **52** (`N#[O+]`, `N#[N+2]`).
   - **Combined ChEBI coverage (SMILES + `standard_inchi` rescue):** **`127,358 / 133,756` (`95.22%`)** in index; of `6,398` missing, `5,497` (`85.9%`) are `<150 Da` or `>1200 Da`, leaving **`901`** in `150–1200 Da` (`657` genuinely novel skeletons).
3. **`competition_train` (`468` missing valid, `404` in `150–1200 Da`):**
   - `435` from `gnps`, `31` from `riken`, `24` from `massbank`, `4` from `mona` — **`99.61%` had `|precursor_error_ppm| > 10 ppm`** and were filtered out by `clean/clean_source.py` before `combined.parquet` -> `BASE_POOL`. Mostly GNPS bile-acid / reverse-metabolomics conjugates absent from PubChem and COCONUT.

---

## Part 4B — Audit of Permitted Public NP / Metabolite Databases Not Yet on Disk

### Table 4B-1: Downloaded & Audited Compact Permitted Databases

| Database | License | Raw rows | Valid unique `(fk, key)` | In 93M index (%) | Missing (all) | Missing `150–1200 Da` | Tautomer dup in pool/COCO | Genuinely novel `150–1200 Da` | Brand-new formulas (`150–1200`) | Heavy `>=500 Da` (`500–1200`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LOTUS Wikidata (2026-10-19)** (Zenodo 23478723, 8.5 MB) | CC BY 4.0 | 227,420 | 150,075 | 149,896 (99.88%) | 179 | 134 | 87 | **47** | 2 | 107 |
| **NP Atlas 3.0** (`npatlas.org`, 33.7 MB) | CC BY-NC | 36,454 | 33,343 | 33,225 (99.65%) | 118 | 97 | 33 | **64** | 1 | 46 |
| **LIPID MAPS LMSD (2026-11-30)** (`lipidmaps.org`, 7.9 MB) | CC0 | 50,850 | 42,684 | 38,745 (90.77%) | 3,939 | 59 | 17 | **42** | 0 | 23 |
| **MIBiG 4.0** (`dl.secondarymetabolites.org`, 0.95 MB) | CC BY | 5,443 | 3,683 | 3,316 (90.03%) | 367 | 286 | 6 | **280** | 22 | 131 |
| **NPASS 3.0 / NPASS-2026** (`bidd.group`, 64.7 MB) | Unstated | 203,390 | 141,212 | 140,971 (99.83%) | 241 | 182 | 165 | **17** | 0 | 122 |
| **SMSD Saponins** (GraphQL `47.92.73.208:4000`, 1.8 MB) | Unstated | 4,196 | 3,656 | 3,070 (83.97%) | 586 | 383 | 0 | **383** | 0 | 383 |

- **LOTUS frozen (2026-04-13, Zenodo 19360665, CC BY 4.0, InChIKey-only):** `151,895` unique plain `InChIKey14` blocks -> **`151,868` (`99.98%`)** in LOTUS Wikidata 2026-10-19 and **`151,890` (`99.997%`)** in LOTUS Wikidata or COCONUT (only `5` blocks outside both).
- **LIPID MAPS LMSD note:** `3,716` of its `3,939` missing entries are `>1200 Da` lipids (`164` are `<150 Da`); inside `150–1200 Da`, coverage is **`99.85%`**!

### Table 4B-2: Release Checks, Blocked Endpoints, and Large Multi-GB Sources (Not Downloaded)

| Source | License | Status / Size / Finding |
|---|---|---|
| **COCONUT 2.0 `2026-11` check** | CC0 | Exists at `coconut.s3.uni-jena.de/prod/downloads/2026-11/coconut_csv-11-2026.zip` (`2026-11-01`), size **`247,958,739` B** vs our `2026-10` copy **`247,959,854` B** (`-1,115` B delta — virtually unchanged). |
| **PubChem Extras refresh** | Public domain | Updated `2026-11-30` (`CID-Mass.gz` 1.396 GB, `CID-SMILES.gz` 1.491 GB; ~1 month newer than our `2026-10-26` snapshot; not re-downloaded). |
| **NP-MRD** (`281,859` NPs) | CC BY-NC | `https://np-mrd.org/downloads` returned **HTTP `502 Bad Gateway`**. |
| **FooDB** (`70,926` food compounds) | CC BY-NC | `https://foodb.ca/downloads` returned **HTTP `403 Forbidden`** (bot/Cloudflare block; not bypassed; partially covered via PubChem `taxonomy2cid`). |
| **HMDB 5.0** (`~221k` metabolites) | CC BY-NC 4.0 | Scripted access blocked (`other_data.md`); covered via PubChem `CID-Identifiers` (`203,803` HMDB CIDs -> `99,967` blocks in pool). |
| **ChEMBL 37** (`2.92M` compounds) | CC BY-SA | Accessible on EBI FTP (`chembl_37_chemreps.txt.gz`, `292.5 MB`, `2026-05-29`; `>100 MB` cap, not downloaded). Predominantly synthetic medicinal chemistry already in PubChem; generator corpus, not an NP pool. |
| **MassSpecGym pools (4M / 50M)** | MIT | Accessible on HF (`4M` 1.25 GB, `2.5M` 707 MB, `50M` 16.6 GB, `SAFE-GPT` 48.7 GB; not downloaded). Synthetic PubChem/ZINC/UniChem/Enamine pretraining corpora; would violate crowding bars if added to retrieval. |

---

## Part 4C — Crowding Cost, Chemical Profile & Combined Union

### Baseline 93M Index Crowding on Unseen Dev Queries (`168` Enveda + `844` Public NP = `1,012`, folds `0–4`, NO CASMI)

| Query set | Queries (`in 93M / Tier A`) | Tier A `±5 ppm` med / p90 | Tier A+B `±5 ppm` med / p90 | Tier A exact-formula med | Tier A+B exact-formula med |
|---|---:|---:|---:|---:|---:|
| Enveda natural products | 168 (`168 / 168`) | `81.5` / `195.2` | `3,157.5` / `10,511.3` | `70.5` | `826.0` |
| Public natural products | 844 (`844 / 844`) | `104.0` / `294.0` | `3,221.0` / `9,280.0` | `81.5` | `797.5` |
| **Combined unseen dev** | **1,012 (`1,012 / 1,012`)** | **`100.5` / `268.6`** | **`3,201.0` / `9,499.0`** | **`78.5`** | **`805.0`** |

### Combined Unions & Crowding Comparison (vs Legacy Bar: `+4` median, `+17` p90 unguarded)

| Union / Cohort | All missing valid | In-scope (`150–1200 Da`) | Genuinely novel (`150–1200 Da`) | Brand-new formulas (`150–1200`) | `±5 ppm` med / p90 / mean (max) | Exact-formula med / p90 / mean |
|---|---:|---:|---:|---:|---|---|
| **`pure_np_cc_licensed_only`** *(strictly CC0/BY/BY-NC/BY-SA)* | 11,561 | 1,637 | **1,097** | 65 (62 distinct) | `0.0` / `1.0` / `0.229` (`4`) *(novel: `0.172`)* | `0.0` / `1.0` / `0.217` *(novel: `0.163`)* |
| **`pure_np_metabolite_union`** *(all 20 clean NP/metabolite DBs)* | 12,238 | 2,090 | **1,495** | 65 (62 distinct) | `0.0` / `1.0` / `0.259` (`4`) *(novel: `0.197`)* | `0.0` / `1.0` / `0.247` *(novel: `0.188`)* |
| `clean_np_plus_n_acyl_dipeptides` *(+ 412 N-acyl dipeptides)* | 12,650 | 2,502 | **1,907** | 68 (64 distinct) | `0.0` / `1.0` / `0.261` (`4`) *(novel: `0.199`)* | `0.0` / `1.0` / `0.249` *(novel: `0.190`)* |
| `all_non_multiplex_union` *(+ 655 carnitines + 404 train)* | 13,743 | 3,559 | **2,964** | 77 (73 distinct) | `0.0` / `1.0` / `0.310` (`8`) *(novel: `0.248`)* | `0.0` / `1.0` / `0.285` *(novel: `0.225`)* |
| **`gnps_multiplex`** *(separate reference; Tier C failed)* | 72,171 | 72,125 | **72,125** | 1,982 | **`1.0` / `12.0` / `4.151` (`65`)** | `0.0` / `10.0` / `3.786` |
| *Legacy unguarded crowding bar* | — | — | — | — | **`4.0` / `17.0`** | — |

### Chemical Profile of `pure_np_metabolite_union` Missing Structures

- **Mass distribution (all `12,238` missing valid):**
  - `< 150 Da`: `2,137` (`17.5%`) | `150–300 Da`: `303` | `< 300 Da` combined: `2,440` (`19.9%`)
  - `300–500 Da`: `649` (`5.3%`)
  - `500–700 Da`: `339` (`2.8%`)
  - `700–1200 Da`: `799` (`6.5%`)
  - `> 1200 Da`: `8,011` (`65.5%`)
- **Mass distribution of the `1,495` genuinely novel in-scope (`150–1200 Da`) skeletons:**
  - `150–300 Da`: **`238`** (`15.9%`)
  - `300–500 Da`: **`478`** (`32.0%`)
  - `500–700 Da`: **`230`** (`15.4%`)
  - `700–1200 Da`: **`549`** (`36.7%`) -> **`779` (`52.1%`) are heavy `>=500 Da` natural products!** (`1,465` fall inside `157–1,159 Da` test scope; `388 / 1,097 = 35.4%` heavy `>=500 Da` in the strictly CC-licensed union).
- **Elemental breakdown of the `1,495` genuinely novel in-scope (`150–1200 Da`) skeletons (and all `2,090` in-scope):**
  - **`CHO`-only:** `759` (`50.8%`) | *(all 2,090: `895`)*
  - **`CHNO`-only (`N > 0`, no S/P/Hal):** `417` (`27.9%`) | *(all 2,090: `789`)*
  - **Contains `S`:** `160` (`10.7%`) | *(all 2,090: `221`)*
  - **Contains `P`:** `110` (`7.4%`) | *(all 2,090: `127`)*
  - **Contains `Hal` (`F/Cl/Br/I`):** `87` (`5.8%`: `F=24, Cl=57, Br=12, I=2`) | *(all 2,090: `101`)*

---

## Bottom-Line Recommendation

1. **Public NP/metabolite databases are NOT a meaningful untapped source of Class 3 candidates.** Our 93M index already absorbs `99.6–99.99%` of COCONUT, LOTUS, ISDB, NPASS, NP Atlas, in-scope LIPID MAPS, and in-scope ChEBI. Only **`1,097` strictly CC-licensed** (`1,495` including SMSD + NPASS 3.0) genuinely novel in-scope natural-product/metabolite skeletons exist across all audited public databases.
2. **Adding them is virtually free in crowding (`median +0.0`, `p90 +1.0`, `mean +0.17–0.20` extra rivals per `±5 ppm` window)**, so folding the `~1,097` CC-licensed in-scope additions (ChEBI with `standard_inchi` rescue + MIBiG 4.0 + NP Atlas 3.0 + LOTUS Wikidata + LIPID MAPS + COCONUT's 4 missed single-component + 10 desalted parents) into a future index rebuild is safe, clean hygiene — especially for heavy `>=500 Da` microbial NPs and metabolites (`65` structures in `62` brand-new formulas).
3. **Do NOT expect this to solve Cause 1 (Class 3 misses).** To recover Class 3 answers absent from PubChem and COCONUT, effort must go into **targeted chemical-transformation / de novo structure generation** (and/or fixing `clean/lookup.py` + `TautomerEnumerator` cyclic-peptide tautomer drift), not scraping additional public NP registries.
