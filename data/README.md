# data/: raw inputs

This folder holds raw data only, one directory per source, exactly as downloaded. Nothing in here is
cleaned, merged or reformatted; that happens later, outside this folder. Everything under `data/` is
gitignored except this README and each directory's `SOURCE.md` (source URL, download date, licence,
file sizes, sha256 and the provider's md5 where one was published and verified).

Current data policy is in [POLICY.md](../legacy-pipeline/POLICY.md#data). This page is the inventory and source evidence,
not a separate policy document.

Rebuild with `.venv/bin/python scripts/download_raw.py` (`--only`, `--skip`, `--list`); competition inputs come from
Kaggle. [Download procedure](../legacy-pipeline/docs/workflows/local-operations.md#downloads). `DATA_AUDIT.md` records source suitability
and cleaning needs, backed by `results/data_audit/audit.json` from `scripts/audit_raw.py`. The statistics below come
from `scripts/peak_stats.py --markdown` (with `rdata` for the R libraries).

## Inventory (23 October 2026)

| directory | contents | files | size | licence | status |
|---|---|---|---|---|---|
| `competition/` | the Kaggle files: `train.parquet` (2,539,608 spectra, 11 libraries), the placeholder `test.parquet` (1,213 rows), `sample_submission.csv` | 3 | 3,038 MB | competition rules | ok |
| `coconut/` | COCONUT 2.0 full CSV, October 2026 release: 738,794 natural-product structures, no spectra | 2 | 948 MB | CC0 1.0 | ok |
| `massbank_2026.03/` | MassBank release 2026.03, NIST-format MSP and full JSON | 2 | 672 MB | CC BY-SA 4.0 (per-record field in the JSON) | ok |
| `gnps_library/` | GNPS-LIBRARY, the community-deposit library, current MGF | 1 | 143 MB | CC0 for direct deposits; imports keep their own | ok |
| `gnps_reframe_orbitrap/` | GNPS REFRAME positive and negative libraries (Orbitrap; same plates as train's timsTOF REFRAME rows) | 2 | 23 MB | CC0 | ok |
| `gnps_small_libraries/` | N-acyl dipeptides, LIPID MAPS standards, SUMNER, Tübingen natural products, NIH pharmacologically active, synthesis carnitines, drugs of abuse | 7 | 89 MB | CC0 unless the import says otherwise (LIPID MAPS CC BY 4.0; SUMNER CC BY-NC-SA 4.0) | ok |
| `mona_natural_products/` | MoNA exports (JSON and MSP): Vaniya/Fiehn Natural Products Library, UC Davis natural-product sets (BEH C18, HCD, PFP, UVPD, alkaloids), MetaboBASE, dipeptides | 26 | 386 MB | not stated per record (host accepts unspecified); MetaboBASE CC BY-NC-SA | ok; MetaboBASE in the combined table since 28 October 2026 (held as flagged for its non-commercial licence alone; the user accepted it) |
| `gnps_multiplex/` | GNPS multiplex synthesis libraries, FILTERED partitions 1 to 4, added 4 November 2026 for the class-3 pool probe (`results/rankers/class3pool/`): 270,901 Orbitrap positive-mode spectra of reverse-metabolomics conjugates, each entry with SMILES and InChI, plus the GNPS2 API's library listing | 5 | 547 MB | CC0 (GNPS default) | ok (no provider checksum; partition 2 holds 10 spectra more than the API's count) |
| `multims2/` | MultiMS2 curated spectra, beam-type QTOF at 20/40/60 eV | 1 | 77 MB | CC0 | ok |
| `pubchem_links/` | PubChem Target links, added 27 October 2026 for the candidate pool: `taxonomy2cid` (3.2 M organism–compound rows from FooDB, NPASS, LOTUS, HMDB, KNApSAcK, NP Atlas, NORMAN and others; 333,243 CIDs), `pathway2cid` (64,586 CIDs), `taxonomy2info`, README; no spectra | 4 | 99 MB | PubChem: public domain | ok |
| `chebi/` | ChEBI release 256 flat files, added 27 October 2026: structures (141,132 distinct InChIKey first blocks), compounds, chemical data, compound origins, database accessions; no spectra | 8 | 123 MB | CC BY 4.0 (LICENSE; the README text says CC BY-SA) | ok |
| `norman_susdat/` | NORMAN SusDat S0.0.6.1, added 27 October 2026: the InChIKey list (108,671 keys, 104,176 first blocks) and the column metadata; no spectra | 2 | 4 MB | CC BY 4.0 | ok |
| `pubchemlite/` | PubChemLite for Exposomics v3.3.0, added 27 October 2026: one CSV of PubChem compounds with annotation categories and PubMed/patent counts; no spectra | 1 | 200 MB | CC BY 4.0 | ok (469,602 compounds; fetched with aria2c after Zenodo served a single connection at kB/s) |
| `pubchem_extras/` | PubChem Compound Extras of the 2026-10-26 dump, added 27 October 2026: CID-SMILES, CID-Mass, CID-InChI-Key, CID-Parent, CID-Identifiers, CID-PMID, README-Extras; 124,857,663 compounds, no spectra | 7 | 11,232 MB | PubChem: public domain | ok (every file verified against PubChem's md5) |
| `casmi2022/` | CASMI 2022 challenge spectra and answer key (MassFormer's processed copy, per-run MSP) | 1 | 24 MB | CC BY 4.0 (Zenodo copy) | ok |
| `casmi2017/` | CASMI 2017 solutions, corrected challenge MGF archives (243 MS/MS, 45 MS1), acquisition metadata and source pages; recovered 10 November 2026 | 7 | 0.31 MB | not stated (public organiser release) | recovered separately; [overlap audit](../results/casmi2017_overlap/README.md), not added to the combined library |
| `boku_flavonoids/` | BOKU flavonoid and prenylated-flavonoid library | 1 | 19 MB | CC BY 4.0 | ok |
| `cembio_oxylipins/` | CEMBIO oxylipin libraries (Agilent QTOF, negative mode, rare adducts) | 1 | 6 MB | CC BY 4.0 | ok |
| `utrecht_endogenous/` | Utrecht endogenous metabolite library (QE-HF) | 2 | 2 MB | CC BY 4.0 | ok |
| `expolib/` | ExpoLib 1.0, toxicants on ZenoTOF at 20 to 70 V (MSP, JSON, SDF, overviews) | 8 | 15 MB | CC BY 4.0 | ok |
| `cbio_inhouse/` | CBIO in-house library, Bruker maXis HD | 4 | 10 MB | CC0 | ok |
| `luebeck_ms2/` | Lübeck MS2 library, mzVault SQLite (4,160 Q Exactive HCD spectra of 506 compounds at NCE 10, 30, 50, 75, 100 and stepped 10/50/100; both polarities) plus compound sheet | 2 | 9 MB | CC BY 4.0 | ok |
| `plant_metabolite_library/` | Plant Metabolite Spectral Library, mzVault SQLite (1,897 HCD spectra of 506 compounds, Q Exactive / Plus / HF) | 1 | 6 MB | CC BY 4.0 | ok |
| `snyder_ms2/` | Snyder lab HILIC and RPLC MS2 libraries, R `.rda` (metid `databaseClass`: compound table plus spectra per polarity, compound and NCE) | 2 | 2 MB | not stated | ok; in the combined table since 28 October 2026 (held as flagged for its unstated data licence alone; the user accepted it) |
| `margherita/` | margheRita R package source; its library is `inst/extdata/mRlib_*.rds` (2,131 spectra, 1,841 precursor entries with name, formula, CAS, SMILES) | 1 | 108 MB | GPL-3.0-or-later | ok; in the combined table since 28 October 2026 (held as flagged for its licence alone, the data's unstated and the package GPL-3; the user accepted it) |
| `clead/` | "MSP spectral kit" by H. Tsugawa: four MSPs, positive/negative × CID/EAD, SCIEX ZenoTOF, natural-product and TCM standards | 1 | 1,280 MB | CC BY 4.0 | ok |
| `enveda180_public/` | Enveda-180 public release, filtered parquet: 1,175,202 rows of metadata only (precursor, adduct, CCS, RT, formula, InChIKey, SMILES, Enamine ID, PubChem CID, entropy); no peak lists in this file | 1 | 366 MB | CC BY 4.0 | ok |
| `massbank_human/` | Shin-MassBank: 353,432 SIRIUS `.ms` files (one spectrum each: `>compound`, `>ionization`, `>parentmass`, `>ms1`, `>ms2`) in 76 zips, one per human dataset; annotations are confidence level 2 to 3 | 77 | 1,572 MB | CC BY 4.0 | ok |
| `tims_bench/` | TIMS-Bench, one 9.1 GB zip: `library_spectra/` (plant spike-in library, 290 timsTOF spectra of 39 natural products; REFRAME library, 7,219 spectra; `all_sorted_library_spectra.parquet`, 2.3 GB, NIST-derived, do not use), three ground-truth timsTOF datasets and ten public timsTOF studies, each as harmonised parquet, feature MGFs from MZmine and MetaboScape, MS-DIAL tables, DreaMS embeddings and precomputed similarity tables | 1 | 9,122 MB | CC BY 4.0 | ok |
| `tims_bench_plant/` | Exact plant-spike-in Parquet member only (290 spectra, 39 source InChIKeys), recovered 10 November 2026 using HTTP ranges into the published TIMS-Bench ZIP | 1 | 0.22 MB | CC BY 4.0 | ZIP-member CRC verified; separate source census, not added to the combined library |
| `dreams/` | DreaMS pretrained weights, added 27 October 2026 for the class-2 ranker: `ssl_model.ckpt`, the self-supervised backbone (Bushuiev et al. 2024, Zenodo 10997887; md5 verified); a Lightning checkpoint read only through a restricted unpickler (`ranker/backbone.py`), no spectra | 1 | 1,393 MB | CC BY 4.0 (weights); the DreaMS code is MIT | ok |
| `isdb/` | ISDB 5.0.0, the In Silico Spectral Database of natural products (Zenodo 14887271), added 4 November 2026 for the isdb scorer: CFM-ID 4.4.7's energy-summed predictions (10, 20 and 40 eV) for the LOTUS natural products, `isdb_lotus_pos_energySum.mgf` ([M+H]+, 149,176 records) and `isdb_lotus_neg_energySum.mgf` ([M-H]-, 148,908); simulated spectra, not measured | 2 | 1,664 MB | CC BY 4.0 | ok |
| `ornl_metasci/` | ORNL MetaSci library (QE-HF and SCIEX 5600, six energies) | 0 | 0 | not stated | failed: OSTI serves an HTML page, not the files |

Total on disk: 14.9 GB in 22 directories with data (the ORNL one is empty); the pool's structure sources and the DreaMS weights added on 27 October 2026 bring it to 31.0 GB, and ISDB's two MGFs (4 November 2026) to 32.6 GB (`scripts/download_raw.py` prints the total).

Not downloaded, by choice: raw instrument runs behind these libraries (MultiMS2 41 GB, REFRAME 39 GB, Enveda-180 443 GB, ExpoLib 12 GB, CEMBIO 1.4 GB), the sea-cucumber library (manual download only), the weakly labelled GNPS suspect and propagated libraries, in-silico spectra beyond ISDB's two LOTUS energy-summed files (its Wikidata and per-energy files, the ICEBERG atlas), and model weights (DreaMS, MIST). Banned by the competition: NIST, METLIN, mzCloud and vendor libraries.

## Peak-list statistics: new libraries against train

A random sample of up to 2,500 spectra per source. "Real peaks" is the number of peaks at or above 1% of the base peak; "peaks for 95%" is how many of the most intense peaks are needed to hold 95% of the spectrum's total intensity. Generated by `scripts/peak_stats.py --markdown` on 23 October 2026.

| source | spectra sampled | peaks p50 | p90 | max | share > 500 peaks | real peaks (≥ 1% of base) | peaks for 95% of intensity |
|---|---|---|---|---|---|---|---|
| train: enveda-180 (1,153,785 rows) | 2,500 | 133 | 577 | 3,573 | 13.2% | 14 | 16 |
| train: pluskal_ms2 (527,581 rows) | 2,500 | 20 | 81 | 499 | 0.0% | 12 | 9 |
| train: riken (347,171 rows) | 2,191 | 10 | 76 | 8,465 | 0.4% | 10 | 7 |
| train: gnps (220,849 rows) | 2,488 | 48 | 422 | 43,474 | 8.0% | 18 | 19 |
| train: massbank (101,727 rows) | 2,407 | 13 | 59 | 909 | 0.1% | 9 | 7 |
| train: mona (92,416 rows) | 2,491 | 58 | 615 | 25,410 | 14.3% | 21 | 23 |
| train: spectraverse (50,933 rows) | 2,491 | 48 | 228 | 2,351 | 4.1% | 22 | 25 |
| train: msdial (40,765 rows) | 2,397 | 12 | 84 | 8,404 | 0.6% | 12 | 8 |
| train: drug_plus (2,545 rows) | 2,500 | 108 | 200 | 200 | 0.0% | 28 | 29 |
| train: enveda-np-examples (1,184 rows) | 1,184 | 141 | 660 | 3,121 | 16.0% | 28 | 37 |
| train: masaryk (652 rows) | 646 | 9 | 20 | 51 | 0.0% | 6 | 4 |
| massbank_2026.03 | 2,500 | 26 | 58 | 227 | 0.0% | 13 | 11 |
| gnps_library | 2,500 | 157 | 679 | 25,746 | 12.9% | 31 | 71 |
| gnps_small_libraries: DRUGS-OF-ABUSE-LIBRARY | 480 | 84 | 229 | 700 | 1.2% | 29 | 31 |
| gnps_small_libraries: GNPS-LIPID-MAPS-STANDARDS-SPECTRA-DB | 1,627 | 83 | 173 | 1,442 | 0.7% | 29 | 35 |
| gnps_small_libraries: GNPS-NIH-SMALLMOLECULEPHARMACOLOGICALLYACTIVE | 1,460 | 1946 | 6596 | 17,762 | 81.0% | 59 | 1562 |
| gnps_small_libraries: GNPS-SYNTHESIS-CARNITINES | 1,559 | 36 | 87 | 205 | 0.0% | 17 | 15 |
| gnps_small_libraries: N-ACYL-DIPEPTIDES | 2,087 | 70 | 108 | 178 | 0.0% | 25 | 34 |
| gnps_small_libraries: SUMNER | 898 | 9 | 44 | 250 | 0.0% | 7 | 6 |
| gnps_small_libraries: TUEBINGEN-NATURAL-PRODUCT-COLLECTION | 980 | 47 | 165 | 557 | 0.3% | 20 | 22 |
| gnps_reframe_orbitrap: REFRAME-NEGATIVE-LIBRARY | 2,500 | 30 | 64 | 218 | 0.0% | 13 | 12 |
| gnps_reframe_orbitrap: REFRAME-POSITIVE-LIBRARY | 2,500 | 41 | 89 | 330 | 0.0% | 15 | 15 |
| multims2 | 2,500 | 4 | 10 | 76 | 0.0% | 4 | 3 |
| boku_flavonoids | 2,500 | 12 | 51 | 169 | 0.0% | 10 | 8 |
| utrecht_endogenous | 2,324 | 9 | 28 | 97 | 0.0% | 6 | 5 |
| expolib: ESI+ | 2,027 | 8 | 38 | 518 | 0.0% | 7 | 6 |
| expolib: ESI- | 1,733 | 8 | 21 | 131 | 0.0% | 7 | 5 |
| cbio_inhouse | 1,774 | 12 | 25 | 107 | 0.0% | 7 | 5 |
| casmi2022 (all runs) | 2,500 | 16 | 46 | 200 | 0.0% | 14 | 12 |
| cembio_oxylipins: LIPID_MAPS_filtered.mgf | 494 | 78 | 151 | 1,442 | 0.4% | 37 | 42 |
| cembio_oxylipins: CEMBIO_standard_individual_20eV.mgf | 75 | 50 | 50 | 50 | 0.0% | 48 | 33 |
| cembio_oxylipins: merged_library.mgf | 882 | 65 | 197 | 3,344 | 2.8% | 38 | 39 |
| cembio_oxylipins: CEMBIO_standard_mix_20eV.mgf | 313 | 41 | 449 | 3,344 | 7.3% | 37 | 36 |
| mona_natural_products: Alkaloids_QE_neg | 132 | 17 | 49 | 77 | 0.0% | 10 | 8 |
| mona_natural_products: Alkaloids_QE_pos | 674 | 42 | 90 | 294 | 0.0% | 21 | 19 |
| mona_natural_products: BEH_C18_2_1_mm_Natural_Products_Neg | 1,849 | 32 | 142 | 393 | 0.0% | 16 | 16 |
| mona_natural_products: BEH_C18_2_1_mm_Natural_Products_Pos | 2,500 | 50 | 341 | 2,201 | 5.8% | 17 | 21 |
| mona_natural_products: Dipeptide_neg | 315 | 14 | 25 | 37 | 0.0% | 14 | 12 |
| mona_natural_products: Dipeptide_pos | 521 | 11 | 23 | 47 | 0.0% | 11 | 7 |
| mona_natural_products: HCD_natural_product_library | 1,947 | 14 | 25 | 43 | 0.0% | 12 | 9 |
| mona_natural_products: MetaboBASE | 1,251 | 12 | 47 | 250 | 0.0% | 9 | 7 |
| mona_natural_products: PFP_NP_library | 2,500 | 315 | 556 | 922 | 16.2% | 138 | 199 |
| mona_natural_products: TOF_alkaloids_neg | 148 | 36 | 127 | 393 | 0.0% | 17 | 17 |
| mona_natural_products: TOF_alkaloids_pos | 565 | 215 | 791 | 2,201 | 24.6% | 21 | 35 |
| mona_natural_products: UVPD_Library | 1,223 | 32 | 90 | 327 | 0.0% | 23 | 18 |
| mona_natural_products: Vaniya-Fiehn_Natural_Products_Library | 2,500 | 27 | 98 | 8,615 | 7.0% | 27 | 19 |
| clead: Neg CID MSP.msp | 2,500 | 504 | 2145 | 12,606 | 50.2% | 36 | 160 |
| clead: Pos CID MSP.msp | 2,500 | 459 | 1976 | 12,606 | 47.4% | 37 | 132 |
| clead: Pos EAD MSP.msp | 2,500 | 449 | 1947 | 12,606 | 46.8% | 37 | 130 |
| clead: Neg EAD MSP.msp | 2,500 | 464 | 2040 | 12,606 | 48.0% | 37 | 141 |
| massbank_human (SIRIUS .ms, first 4 zips) | 2,500 | 8 | 17 | 27 | 0.0% | 7 | 5 |
| luebeck_ms2 (mzVault) | 2,500 | 7 | 14 | 89 | 0.0% | 6 | 4 |
| plant_metabolite_library (mzVault) | 1,896 | 28 | 79 | 538 | 0.1% | 8 | 6 |
| snyder_ms2: mpsnyder_hilic_ms2 | 2,108 | 22 | 46 | 182 | 0.0% | 8 | 6 |
| snyder_ms2: mpsnyder_rplc_ms2 | 1,617 | 24 | 48 | 240 | 0.0% | 9 | 8 |
| margherita: mRlib_peaks_list | 2,130 | 171 | 1116 | 5,567 | 25.0% | 15 | 25 |
| tims_bench: plant_spikein_lib.pq | 285 | 23 | 116 | 461 | 0.0% | 16 | 14 |
| tims_bench: reframe_spikein_lib.pq | 2,433 | 19 | 50 | 150 | 0.0% | 19 | 12 |
| tims_bench study: MSV000095813_iimn_fbmn.mgf | 508 | 14 | 53 | 241 | 0.0% | 13 | 12 |
| tims_bench study: ST002402_iimn_fbmn.mgf | 2,500 | 7 | 35 | 568 | 0.0% | 7 | 6 |

Not in the table: `enveda180_public` (its filtered parquet holds metadata only, and the spectra are train's enveda-180 rows), `coconut` (structures, no spectra), `casmi2017` (answer key only at the time of these October statistics; spectra recovered separately on 10 November). The R-format rows need the `rdata` package: `uv run --with rdata --no-sync python -I scripts/peak_stats.py --markdown`.

### What the table says

- **Signal content is the same everywhere.** A spectrum carries 6 to 30 real peaks, and 5 to 40 peaks hold 95% of its intensity, in train and in the new libraries alike. The exceptions are the electron-activation libraries (PFP NP, UVPD), which genuinely fragment differently, and the NIH library, which is noise almost throughout.
- **The noise tail belongs to the producer, not to old versus new.** Train is a mixture: MassBank, RIKEN, Pluskal, MS-DIAL and Masaryk rows are tight (p90 below 90 peaks); Enveda's timsTOF rows and the GNPS and MoNA imports carry a long tail with 8 to 16% of spectra above 500 points. The new MassBank, REFRAME, CASMI, BOKU, ExpoLib and most MoNA sets sit with the tight group; GNPS-LIBRARY and the TOF alkaloids sit with the tailed group, like their train counterparts.
- **The queries will be the tailed kind.** The hidden test is produced by the same Enveda pipeline as `enveda-np-examples`: a typical spectrum has 141 points of which 28 matter, and one in six has more than 500. Cleaning must be applied to the query exactly as to the references.

### Cleaning principles (to be implemented later, outside this folder)

1. Centroid where the point spacing says profile (CleaD; about 7% of VF-NPL records). Merging points closer than the instrument resolution is a no-op on already centroided data, so it can run everywhere.
2. Drop peaks below a relative intensity floor; the old pipeline used 0.1% of the base peak.
3. Cap the number of peaks kept (the old pipeline kept 200).
4. Record, per spectrum, how much intensity the cleaning discarded, as a quality flag; a match against a noise-dominated reference should count for less.

## Notes per dataset

Add to these as the data is used.

- **clead/**: near-profile point lists (median 500 points, 37 real peaks, the flanks carry intensity), no SMILES or InChIKeys (names must be mapped to structures; PubChem resolved 70 of 72 sampled names), CID and EAD in separate files; use CID only for matching. The name "CleaD" comes from our earlier catalogue and does not appear in the files; cite the Zenodo record.
- **gnps_small_libraries/GNPS-NIH-SMALLMOLECULEPHARMACOLOGICALLYACTIVE.mgf**: 81% of spectra above 500 points and 1,562 peaks needed for 95% of intensity; noise rivals signal. Keep only after cleaning, and flag.
- **mona_natural_products/**: records carry no licence field and no instrument field; infer the instrument from the library name (TOF, QE, LTQ, PFP = EAD, UVPD). VF-NPL has a 7% minority of profile records, probably the LTQ subset. PFP and UVPD are not collision-induced dissociation and should be tagged or left out of CID matching.
- **multims2/**: unusually sparse, median 4 peaks per spectrum; probably annotated peaks only. Check before relying on it for cosine matching.
- **gnps_library/**: the whole library; the deposits after the train snapshot are the new part. Diff by spectrum id against train before counting anything as new.
- **enveda180_public/**: the same spectra as train's `enveda-180` with extra columns; not new reference spectra.
- **tims_bench/**: validation data (timsTOF spike-ins), not a search library. The spike-in library stores peak lists as JSON strings, the REFRAME library as arrow lists; both carry `inchikey_2d`. The study MGFs are MZmine feature spectra (merged across samples, CCS and collision energy in the header) without annotations. Do not use `all_sorted_library_spectra.parquet`: it contains NIST23-derived spectra, which are banned.
- **casmi2022/**: the key's 500 rows (497 structures) are matched to the runs' DDA scans by `clean/casmi2022.py` (file, 10 ppm, 0.2 min, the chromatographic peak's scans: 499 rows, 6,153 scans; results/clean/casmi2022_mapping.json) and cleaned as the held-out source `casmi2022` (build/clean/casmi2022.parquet, never combined into the library). The copy carries no instrument or energy: Thermo Orbitrap family by the `.raw` native ids, energies null; the scans of a precursor rotate through up to three fragmentation patterns, as a multi-energy method would give (SOURCE.md, "Instrument and energies"). The key's precursor m/z is theoretical (measured scans 1.2 ppm below it). 392 of the 497 structures are outside the cleaned table and 391 of those outside MassSpecGym too (results/benchmark/casmi2022/classification.json).
- **massbank_human/**: SIRIUS `.ms` format, one file per spectrum, intensities scaled to 999; the ionization line gives the adduct and `>parentmass` the precursor m/z, but the compound identity is only an accession, so structures must be looked up through the MassBank-Human record ids. Auto-annotated at confidence level 2 to 3, so labels are weak.
- **luebeck_ms2/** and **plant_metabolite_library/**: mzVault SQLite; peaks are little-endian float64 blobs (`blobMass`, `blobIntensity`), already thresholded by the vendor software. Lübeck has no SMILES or InChIKeys (251 CAS and 461 HMDB ids of 506 compounds); the plant library has InChIKeys for 433 of 506.
- **snyder_ms2/**: metid `databaseClass` objects; read with the `rdata` package (`uv run --with rdata`), never by loading in R. The compound table has SMILES and InChIKeys for most entries.
- **margherita/**: the library is in `inst/extdata/mRlib_peaks_list.rds` (peaks as an n × 3 array per spectrum) and `mRlib_precursors.rds` (SMILES, formula, CAS); the other `.rds` files are MS-DIAL processing outputs, not reference spectra. The spectra are SWATH-derived and noisy: a quarter have more than 500 points for 15 real peaks, so they belong with the tailed group and need the cleaning step.
- **enveda180_public/**: the filtered parquet has no peak lists; the MGF, MSP and JSONL releases on the same Zenodo record do, but they are the same spectra as train.
- **ornl_metasci/**: nothing downloaded; OSTI returns an HTML page. Needs a manual download if wanted.
- **pubchem_links/**: tab-separated with a header line. `taxonomy2cid` columns: NCBI taxonomy id, CID, data source, source compound, source compound id, source taxonomy, source taxonomy id; the sources by row count are FooDB 2.8 M, NPASS 722 k, LOTUS 434 k, HMDB 104 k, KNApSAcK 36 k, NP Atlas 16 k, NORMAN 4.6 k. 133,292 of the 333,243 CIDs have two or more taxa. `taxonomy2info` carries domain, rank and lineage per taxon, which is how a plants / mammals / microbes prior would be built. Parsed by `pool/sources.py`.
- **chebi/**: the 2025 reorganised layout. `structures.tsv.gz` is one row per structure with the molfile embedded as a quoted multi-line field, then `smiles`, `standard_inchi`, `standard_inchi_key`, `dimension`, `default_structure`; read it with a CSV parser that honours quotes, not line by line. The directory's LICENSE says CC BY 4.0 while its README text says CC BY-SA 4.0.
- **norman_susdat/**: `SusDat_InChIKeys_20250603.txt` is one standard InChIKey per line; the 124 MB full CSV was not taken.
- **pubchemlite/**: a quoted CSV with a header: `Identifier` (CID), `FirstBlock` (InChIKey first block), `PubMed_Count`, `Patent_Count`, `Related_CIDs`, `Synonym`, `MolecularFormula`, `SMILES`, `InChI`, `InChIKey`, `MonoisotopicMass`, `XLogP`, `CompoundName`, `AnnoTypeCount` and eleven annotation categories (AgroChemInfo, BioPathway, DrugMedicInfo, FoodRelated, PharmacoInfo, SafetyInfo, ToxicityInfo, KnownUse, DisorderDisease, Identification, NORMANSLE). Zenodo served it at a few kB/s on 27 October 2026 and refuses range requests, so an interrupted download starts over.
- **pubchem_extras/**: tab-separated, one row per CID, sorted by CID, no header; `README-Extras` documents every file. CID-Mass is CID, formula, monoisotopic mass, exact mass; CID-SMILES is CID and isomeric SMILES; CID-InChI-Key is CID, the full InChI and the InChIKey (6.9 GB because of the InChI strings); CID-Parent maps salts and mixtures to a parent CID; CID-Identifiers is CID, identifier, identifier type; CID-PMID is CID, PubMed id, link type. NCBI capped the download at about 2.3 MB/s in total whatever the number of connections. Joined by `pool/pubchem.py`. Structure databases carry no spectra, so `DATA_AUDIT.md`'s checks do not apply to them; what they add is measured in `results/pool/README.md`.
- **dreams/**: `ssl_model.ckpt` is a PyTorch Lightning checkpoint, a zip of pickled tensors with the model's arguments pickled as an `argparse.Namespace` and two objects of DreaMS's old package name (`msml.utils.dformats.DataFormatA`, `msml.utils.data.SpectrumPreprocessor`). `ranker/backbone.py` reads it with torch's weights-only unpickler and inert stand-ins for those two classes, which admits tensors and plain containers only; never load it with a full unpickle. The record's other file, `embedding_model.ckpt` (the contrastive head on the same backbone), is not taken. The DreaMS layer code is vendored in `ranker/dreams_layers.py` (MIT), because the package's pins conflict with the project's (ranker/README.md).
- **isdb/**: two MGFs with GNPS-style `KEY=value` headers (`CHARGE`, `IONMODE`, `COLLISION_ENERGY=energySum`, `ADDUCT` [M+H]+ or [M-H]-, `FRAGMENTATION_MODE=in silico`, `MOLECULAR_FORMULA`, `SMILES`, `INCHI`, `INCHIKEY`, `SCANS`, `NUM_PEAKS`, `CONFIDENCE=PREDICTED BY CFM-ID 4.4.7`, `PARENT_MASS`, `COMPOUND_NAME` (the InChIKey's first block), `PRECURSOR_MZ`), then `mz intensity` lines in m/z order, float32 values printed in full, intensities relative to a base peak of 100, the precursor ion included. One record per structure and polarity; every record has a SMILES and an InChI. The first records are CFM-ID's failures, a single peak at the precursor (34 positive, 106 negative); the rest carry a median 145 (positive) and 103 (negative) peaks, at most 455 and 513. Parsed with `clean/readers.py`'s MGF reader by `rankers/isdb/build_index.py` (results/rankers/isdb/README.md). CFM-ID 4 was fitted on METLIN spectra, which the competition bans as data: the predictions are allowed by the host's ruling on CFM-ID, but they may echo measured spectra of benchmark molecules.
- **gnps_multiplex/**: GNPS2 MGF (`KEY=value`), read by `clean.readers.iter_mgf`; every entry carries `SMILES`, `INCHI` and a unique `SPECTRUMID`, all positive mode, `M+H` most often then `M+NH4`, `M+Na`, `M+H-H2O`. The `NAME` is `<acid>_<partner> (known isomers: N; isobaric peaks: K) <adduct>`: one spectrum is annotated with one of N+1 isomeric structures, so the labels are isomer-ambiguous (`other_data.md` 5.4) and only the 0-isomer entries are unambiguous. Some names carry an isotope label (`(24- 13C)`) that the SMILES omits. GNPS regenerates the files and publishes no checksum; the GNPS2 API's `spectra_count` (in `gnps2_libraries.json`, as of its July 2026 import) matches partitions 1, 3 and 4 exactly and is 10 below partition 2's 84,792 distinct spectrum ids. The `-ALL-PARTITION-{1..6}` set (492,331 spectra) is not taken (`results/rankers/class3pool/README.md` says why).
- **coconut/**: structures only; the candidate pool for molecules without public spectra, not part of spectral search.
