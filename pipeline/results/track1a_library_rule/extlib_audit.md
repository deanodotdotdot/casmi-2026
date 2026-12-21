# External Reference Library Audit (`ExtLib` Follow-Up Assessment)

*Audited 1 December 2026 against `data/DATA_AUDIT.md`, `other_data.md`, `clean/sources.py`, and `/home/dean/mass-spec/build/isomer_rank/reference/record.json` (built from `build/clean/combined.parquet`, 2,235,970 spectra across 274,785 competition keys).*

## 1. What `build/isomer_rank/reference/` Already Contains

`build/clean/combined.parquet` (and therefore `build/isomer_rank/reference/`) **already includes** `train.parquet` plus all 24 NIST-free `YES_ORDER` external sources from `clean/sources.py`:
- `multims2` (24,546 spectra), `gnps_reframe_orbitrap` (12,893), `boku_flavonoids` (6,315), `massbank_2026.03` (3,610), `expolib` (3,603), `snyder_ms2` (2,938), `margherita` (1,841), `utrecht_endogenous` (1,175), `gnps_library` (1,036), `cbio_inhouse` (543), `cembio_oxylipins` (520), `TUEBINGEN-NATURAL-PRODUCT-COLLECTION` (189), `tims_bench:plant_spikein_lib` (136), and all 11 MoNA natural-product/alkaloid/dipeptide/VF-NPL/MetaboBASE exports (~10,930 spectra).

Note: `build/isomer_rank/reference/` is already far broader than raw `train.parquet` (274,785 keys vs. public notebooks' `ExtLib` claims of `+0.006` over bare `train.parquet`).

## 2. NIST-Free Measured Spectra on Disk Missing from `build/isomer_rank/reference/`

| Source on disk (`data/`) | Status in `clean/sources.py` | Measured CID/HCD spectra | New molecules vs. `train` | Licence | Quality / Caveats | Worth Wave 2 follow-up? |
|---|---|---:|---:|---|---|---|
| `gnps_small_libraries:GNPS-LIPID-MAPS-STANDARDS-SPECTRA-DB` | `FLAGGED_ORDER` (cleaned, excluded from `combined.parquet`) | 777 Orbitrap/FT (of 1,627; 831 are QQQ) | ~41 (44% of 405 before QQQ filter) | CC BY 4.0 | High-res Orbitrap/FT subset is reference-grade after dropping deuterated standards and impossible adducts. | **Low–Medium** (small, already cleaned; trivial to test if needed, ~41 lipids). |
| `gnps_small_libraries:N-ACYL-DIPEPTIDES` | `FLAGGED_ORDER` | 2,087 (Orbitrap Exploris 120, HCD) | 442 (100%) | CC0 | Multiplex synthesis with `[n Conflicting Annotations]` (unresolved positional isomers). Risk of false promotions on isomers. | **No** (unresolved isomer labels + dipeptide niche). |
| `gnps_small_libraries:GNPS-SYNTHESIS-CARNITINES` | `FLAGGED_ORDER` | 1,559 (Orbitrap) | ~780 (97% of 808) | CC0 | Synthetic acyl-carnitine reaction mixtures with unresolved isomers/isobaric peaks. | **No** (synthetic mixtures, not NP). |
| `plant_metabolite_library` | Not in `clean/sources.py` (`after mapping`) | 1,897 (Q Exactive HCD) | ~26 (6% of 433; 83% have old InChIKey14) | Public | 29% have unexplained precursor offset; only ~26 new molecules after InChIKey14 mapping. | **Low** (~26 new plant metabolites; modest effort, tiny coverage gain). |
| `luebeck_ms2` | Not in `clean/sources.py` (`after mapping`) | 4,160 (Q Exactive HCD NCE ladders) | ~0 (sample 0/12 new) | Public | Names + HMDB IDs only; adds NCE ladders for known human metabolites already in `train`, not new natural products. | **No** (0% sampled new molecules, human metabolites). |
| `clead` (CID subset) | Not in `clean/sources.py` (`after mapping`) | 24,477 CID (of 50,686; rest EAD) | ~0 (sample 0/30 new) | Public | Names only; 47–50% >500 peaks (profile-like, needs centroiding); polarity file names wrong; 14% inconsistent MW. | **No** (high cleaning cost, ~0% new molecules). |
| `casmi2022` | `HELD_ORDER` (cleaned, strictly held out) | ~500 challenges | 394 natural products | CC BY 4.0 | **Strictly held out** as our locked external-check benchmark. Must NEVER be added during development/evaluation. | **No** (locked external check). |

## 3. Not on Disk (Cataloged in `other_data.md`)

- **Sea cucumber triterpene glycoside library** (Popov et al., *Metabolites* 2023, CC BY 4.0): 494 Bruker Impact II QTOF spectra of 191 marine natural products (0/8 sampled in `train`). Small, specialized marine niche, mostly negative/sulfated.
- **Post-2026.03 MassBank / recent GNPS-LIBRARY deposits**: marginal incremental updates over our already-ingested `massbank_2026.03` and `gnps_library`.

## 4. Recommendation for Wave 2

**Do not prioritize an `ExtLib` rebuild for Wave 2.** Our `build/isomer_rank/reference/` already incorporates all 24 clean public external libraries (`YES_ORDER`), leaving almost zero clean natural-product molecules on disk (~26 in `plant_metabolite_library`, ~41 high-res lipids in `GNPS-LIPID-MAPS-STANDARDS`). The only large uningested natural-product set on disk is `casmi2022` (394 new NPs), which must remain strictly held out as our external check.
