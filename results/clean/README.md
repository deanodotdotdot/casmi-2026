# Cleaning: the raw sources and train.parquet into one table

Written 26 October 2026 from the reports in this directory, which are the output of the `clean/` package
(docs/handoff/cleaning_handoff.md is the brief). Every source rated "yes" or "yes, flagged" in `data/DATA_AUDIT.md`, and
train.parquet itself, went through the same seven conversions into exactly train's schema plus nine provenance and
quality columns; the required sources and train were then merged and deduplicated into
`build/clean/combined.parquet` (gitignored; rebuilt by the commands below). Nothing under `data/` was changed.
Updated 28 October 2026: MoNA MetaboBASE, the Snyder libraries and margheRita moved from the flagged group into the
combined table (decision 4, "The admission of 28 October 2026" below); the tables of this page are regenerated.

## How to rebuild

```
.venv/bin/python -m pytest tests                                   # 62 unit tests on hand-written records
.venv/bin/python -I clean/clean_source.py --list                   # the 27 sources (train, 24 required, 3 flagged)
.venv/bin/python -I clean/clean_source.py train --processes 10     # 3 minutes; build/clean/train.parquet
.venv/bin/python -I clean/clean_source.py massbank_2026.03         # one source -> build/clean/<name>.parquet + results/clean/<name>.json
uv run --with rdata --no-sync python -I clean/clean_source.py snyder_ms2   # the two R-format sources (also margherita)
.venv/bin/python -I clean/clean_source.py test                     # the peak cleaning alone on test.parquet -> build/clean/test.parquet
.venv/bin/python -I clean/combine.py                               # build/clean/combined.parquet, results/clean/combined.json
.venv/bin/python -I clean/combine.py --include-flagged             # build/clean/combined_flagged.parquet
.venv/bin/python -I clean/report.py                                # the tables of this page
.venv/bin/python -I scripts/admission_counts.py                   # what the 28 October admission added (admission.json)
.venv/bin/python -I scripts/peak_cleaning_study.py                 # the measurements behind the peak parameters (peak_cleaning_study.txt)
.venv/bin/python -I scripts/train_conventions.py                   # train's key, energy and adduct conventions (train_conventions.txt)
```

`clean/peaks.py` depends on numpy only and is the function to apply to the competition's test spectra at inference;
`clean/lookup.py fetch <InChIKey>...` is the one step that touches the network (PubChem), and its answers are
committed in `pubchem_inchikey_cache.json` so every rebuild runs offline.

## Decisions

Agreed before implementation (the questions of the handoff's section 11 and the ones found while reading the data):

1. **Peak cleaning**: drop peaks above precursor + 2 Da (the organisers' rule on the test); merge runs of points
   closer than 20 ppm into their local maxima; drop peaks below 0.1 % of the base peak; keep at most 300 peaks by
   intensity; divide by the base peak. Measured on all 1,184 `enveda-np-examples` rows (the test proxy) and 1,500
   rows per other library (`peak_cleaning_study.txt`): the 0.1 % floor keeps 73 of a median 141 points and 0.26 %
   of total intensity is lost (0.5 %: 39 points, 3.0 %; 1 %: 28 points, 5.4 %); a cap of 300 truncates 12 % of
   test-like spectra (200: 22 %, 500: 4.5 %); replicate-versus-impostor cosine separation (same molecule and adduct
   versus a different molecule at the same precursor, 0.01 Da matching, square-root intensities) is the same at
   every floor and cap within sampling noise, so the parameters were chosen on cost and on symmetry with the test's
   processing, not on accuracy; 28 % of consecutive gaps in test-proxy spectra are at most 0.01 Da, they are
   independent low-level points about one FWHM apart rather than shoulders (median intensity ratio 0.34), and a
   merge within 20 ppm moves 0.5 % of their intensity (10 ppm is a no-op, 0.01 Da moves 2.2 %). The test file
   cleans to a median of 52 peaks from 230 with a median 1.4 % of intensity discarded.
2. **Low-resolution instruments** (triple quadrupoles, ion traps) are kept everywhere, train included, with
   `instrument_class` and the flag `low_resolution`; only gas-chromatography and hard or field ionisation
   (`GC-*`, `EI`, `CI`, `FI`, `FD`, `SI`) and non-MS2 records are dropped. The handoff's MassBank filter dropped
   them; the earlier analysis in this session showed triple-quadrupole spectra match timsTOF spectra of the same
   molecule at 0.5 Da nearly as well as other high-resolution libraries do.
3. **Train rows that fail the recomputed 20 ppm precursor check are dropped** (67,297), like any source's; no
   relabelling in this version.
4. **The flagged sources are cleaned by the same code** (their own parquet and report each) and excluded from
   `combined.parquet`; `--include-flagged` writes `combined_flagged.parquet`. The flagged group is now three sources,
   the GNPS small libraries N-acyl dipeptides, synthesis carnitines and LIPID MAPS standards, held for their chemistry
   and labels (unresolved isomers, conflicting annotations, synthetic mixtures, charged structures labelled `[M+H]+`),
   not their licences. **On 28 October 2026 the user admitted MoNA MetaboBASE (CC BY-NC-SA 4.0), the Snyder libraries
   (licence unspecified) and margheRita (licence unspecified, a GPL-3 R package) into `combined.parquet`**: their
   licences were the only reason they had been flagged, and the user accepts them. They are last in the deduplication
   precedence (`clean/sources.py` `YES_ORDER`, after `tims_bench:plant_spikein_lib`), so every earlier source keeps
   exactly the rows it had; their per-row flags (`licence_unspecified`, `instrument_unknown`) stay as information.
5. **PubChem** was queried for the InChIKeys that neither train nor COCONUT could resolve (CBIO; TIMS-Bench's
   39 molecules are all in train): 46 keys, 5 resolved, because CBIO's keys are non-standard (`...NA-N`, charged
   `-L`/`-M` suffixes) which PubChem does not index.
6. **Keys**: `inchikey14` stays the plain InChIKey first block of `normalized_smiles` (train's column equals it for
   100 % of 3,000 sampled structures); the added `molecule_key` is the scorer's key (first block after RDKit's
   canonical tautomer) and differs for 4,467 of 277,566 train structures (1.61 %); the label key, the observation
   key and deduplication use `molecule_key`.
7. **Deduplication precedence**: train first, then the sources in the handoff's ingestion order; within a source a
   row with a known energy beats one without, then file order; train is deduplicated within itself too.
8. **Energies without units** (MassBank's bare numbers, 48 % of its rows) keep the raw string and a null eV list,
   as train does for its 325,078 such rows.
9. **NCE to eV** is train's rule including Thermo's charge factor: eV = NCE × m/z / 500 × (1.00, 0.90, 0.85, 0.80,
   0.75 for 1+ to 5+), one decimal, each step of a stepped energy; train applies it on all 841 of its multiply
   charged NCE rows (`train_conventions.txt`).

## The schema

Train's 18 columns with train's types and conventions, plus:

| column | value |
|---|---|
| `source_id` | the source's identifier (MassBank accession, GNPS SPECTRUMID, MoNA DB#, file:row); `train:<row>` for train rows |
| `licence` | per row: `CC0`, `CC BY 4.0`, `CC BY-SA 4.0`, `CC BY-NC-SA 4.0`, `CC BY-NC 4.0`, `DL-DE-BY 2.0`, `unspecified`, `competition` (train) |
| `instrument_class` | `timsTOF`, `Orbitrap`, `QTOF`, `ion trap`, `FT-ICR`, `QQQ`, `unknown` from the free-text instrument (`clean/instruments.py`; train's gnps `ToF` is timsTOF) |
| `activation` | `CID`, `HCD`, `unknown`: the source's field where one exists, else inferred (beam instruments and ion traps CID, Orbitrap HCD) |
| `peak_discarded_share`, `peak_count_raw` | the handoff's `peak_quality`: share of the raw total intensity removed by the cleaning, and the raw point count |
| `label_flags` | comma-joined tokens: `low_resolution`, `ion_trap_cid`, `charged_structure`, `salt_desalted`, `chimeric`, `merged_scans`, `isomers_unresolved`, `conflicting_annotations`, `synthetic_mixture`, `library_quality=N`, `licence_unspecified`, `instrument_unknown`, `tautomer_failed` |
| `molecule_key` | the scorer's key (decision 6) |
| `observation_key` | sha1 of `molecule_key`, `adduct`, `instrument_class`, the energies bucketed to 5 eV (`unknown` when null) and the 20-strongest-peak fingerprint (m/z to 0.01, intensity to 0.01); unique in the combined table |

Conventions kept from train and applied to every source: `normalized_smiles` is RDKit's canonical SMILES of the
largest fragment with stereochemistry removed and charges kept; `ionization_mode` is the adduct's sign (the source's
own polarity field is only cross-checked); `precursor_error_ppm` is recomputed from the structure and adduct;
`base_peak_intensity` is null when a source ships relative intensities (detected: every base peak is 1, 100, 999 or
1000); `collision_energy_orig` keeps the raw string.

The adduct vocabulary (`clean/adducts.py`) is the handoff's 20-entry table extended with the labels of train that
are ions of the intact molecule (dimer and trimer formate, acetate and sodium adducts, `[M+3H]3+`, `[M+H+Na]2+`,
calcium, bromide, trifluoroacetate, further water losses, `[M]2+`, `[M-2H]-`, `[M]-`; 54 entries) and 100 spelling
synonyms. In-source products (`[M-CH3]-`, `[M+O+H]+`), solvent clusters (`[M+ACN+H]+`, `[M+CH3COONa-H]-`), dual
labels and impossible labels map to nothing and the record is dropped; every unmapped spelling is listed per source
in its report.

## Acceptance criteria (handoff section 9)

1. Every required source has `build/clean/<name>.parquet` in the exact schema and a report with the count after
   each stage (table below); final counts against the audit's "admitted" numbers and the explanation of every
   difference above 10 % follow the table.
2. Every output table passes the checks of `clean/schema.py validate` (`validation` in each report: m/z ascending,
   intensity maximum exactly 1.0, `num_peaks` equal to the list length, polarity consistent with the adduct, every
   `precursor_error_ppm` within ±20, no row without a structure, no non-collisional activation, no MS1 rows).
3. The combined table has unique observation keys, keeps every train row that survives the same filters and
   deduplication, and its report lists the per-source drop counts.
4. The audit's precursor check, re-run on the combined table from the stored SMILES and adducts, passes 100 %.
5. This page.

## Per-source counts (`clean/report.py`)

| source | group | read | after filters | with structure | adduct mapped | precursor ≤ 20 ppm | final | audit's admitted | difference | validation |
|---|---|---|---|---|---|---|---|---|---|---|
| train | train | 2,539,608 | 2,539,494 | 2,539,494 | 2,537,663 | 2,470,366 | 2,461,621 | | | pass |
| massbank_2026.03 | yes | 139,006 | 116,446 | 116,009 | 109,051 | 98,771 | 98,766 | 96,870 | +2% | pass |
| gnps_reframe_orbitrap | yes | 13,298 | 13,298 | 13,298 | 13,298 | 13,139 | 13,139 | 13,298 | -1% | pass |
| gnps_library | yes | 16,137 | 16,136 | 12,286 | 12,245 | 9,772 | 9,741 | 10,138 | -4% | pass |
| multims2 | yes | 43,728 | 35,673 | 35,673 | 28,727 | 28,724 | 28,724 | 28,402 | +1% | pass |
| boku_flavonoids | yes | 7,787 | 7,787 | 7,787 | 7,707 | 7,707 | 7,707 | 7,121 | +8% | pass |
| mona_natural_products:Vaniya-Fiehn_Natural_Products_Library | yes | 44,936 | 41,635 | 41,634 | 41,600 | 37,814 | 37,814 | 37,840 | -0% | pass |
| gnps_small_libraries:TUEBINGEN-NATURAL-PRODUCT-COLLECTION | yes | 980 | 980 | 919 | 919 | 885 | 885 | 738 | +20% | pass |
| cembio_oxylipins | yes | 882 | 778 | 778 | 705 | 699 | 699 | 728 | -4% | pass |
| expolib | yes | 4,096 | 4,096 | 3,997 | 3,997 | 3,997 | 3,997 | 3,665 | +9% | pass |
| utrecht_endogenous | yes | 2,324 | 2,324 | 2,289 | 2,289 | 2,277 | 2,277 | 2,169 | +5% | pass |
| cbio_inhouse | yes | 1,815 | 859 | 638 | 579 | 579 | 579 | 569 | +2% | pass |
| mona_natural_products:BEH_C18_Natural_Products_Pos | yes | 2,509 | 2,509 | 2,509 | 2,509 | 2,499 | 2,499 | 2,504 | -0% | pass |
| mona_natural_products:BEH_C18_Natural_Products_Neg | yes | 1,851 | 1,851 | 1,851 | 1,851 | 1,841 | 1,841 | 1,846 | -0% | pass |
| mona_natural_products:HCD_natural_product_library | yes | 1,947 | 1,947 | 1,947 | 1,947 | 1,941 | 1,941 | 1,941 | +0% | pass |
| mona_natural_products:Alkaloids_QE_pos | yes | 674 | 674 | 673 | 673 | 669 | 669 | 670 | -0% | pass |
| mona_natural_products:Alkaloids_QE_neg | yes | 132 | 132 | 132 | 132 | 130 | 130 | 130 | +0% | pass |
| mona_natural_products:TOF_alkaloids_pos | yes | 565 | 565 | 565 | 565 | 565 | 565 | 565 | +0% | pass |
| mona_natural_products:TOF_alkaloids_neg | yes | 150 | 150 | 149 | 149 | 148 | 148 | 147 | +1% | pass |
| mona_natural_products:Dipeptide_pos | yes | 521 | 521 | 521 | 521 | 519 | 519 | 519 | +0% | pass |
| mona_natural_products:Dipeptide_neg | yes | 315 | 315 | 315 | 315 | 313 | 313 | 304 | +3% | pass |
| tims_bench:plant_spikein_lib | yes | 290 | 290 | 290 | 136 | 136 | 136 | 123 | +11% | pass |
| mona_natural_products:MetaboBASE | yes | 1,254 | 866 | 866 | 669 | 513 | 513 | 711 | -28% | pass |
| snyder_ms2 | yes | 3,725 | 3,725 | 3,573 | 3,573 | 3,359 | 3,350 | 3,455 | -3% | pass |
| margherita | yes | 2,131 | 2,131 | 2,121 | 1,915 | 1,889 | 1,889 | 2,097 | -10% | pass |
| gnps_small_libraries:N-ACYL-DIPEPTIDES | flagged | 2,087 | 2,087 | 2,087 | 2,087 | 2,087 | 2,087 | 2,087 | +0% | pass |
| gnps_small_libraries:GNPS-SYNTHESIS-CARNITINES | flagged | 1,559 | 1,559 | 1,559 | 1,559 | 489 | 489 | 1,559 | -69% | pass |
| gnps_small_libraries:GNPS-LIPID-MAPS-STANDARDS-SPECTRA-DB | flagged | 1,627 | 1,358 | 1,358 | 1,343 | 1,015 | 1,015 | 637 | +59% | pass |

## Drops and unmapped adducts

| source | dropped at each stage (count) | adduct spellings that did not map (top 5) |
|---|---|---|
| train | precursor 67,297, peaks:empty_after_cleaning 8,745, adduct:unmapped 1,831, filters:ionisation 114 | `[M-H2O]+` 624, `[M-CH3]-` 619, `[M+C2H4N]+` 158, `[M-C3H6NO2]-` 72, `[M+CH5O]+` 67 |
| massbank_2026.03 | filters:ms_level_1 21,010, adduct:missing 6,747, precursor 6,619, precursor:missing 3,661, filters:ms_level_3 1,018, filters:ionisation 532, structure 437, adduct:unmapped 211, peaks:empty_after_cleaning 5 | `[M+H-NH3]+` 31, `[M-CH3]-` 18, `[M+HOO]-` 16, `[M-O3S+H]+` 11, `[M-OH]+` 9 |
| gnps_reframe_orbitrap | precursor 159 | none |
| gnps_library | structure 3,850, precursor 2,452, peaks:empty 30, adduct:unmapped 29, precursor:missing 21, adduct:missing 12, filters:ionisation 1, peaks:empty_after_cleaning 1 | `M+CH3OH+H` 5, `M-H2O` 4, `M+NH3` 4, `M-CO+H` 3, `M-Ac-H-` 2 |
| multims2 | filters:activation_not_CID 8,055, adduct:unmapped 6,946, precursor 3 | `[M+O+H]+` 761, `[M-NH3+H]+` 556, `[M+O-H]-` 406, `[M+O+H-H2O]+` 366, `[M-H2O+NH4]+` 340 |
| boku_flavonoids | adduct:unmapped 80 | `[M-CO2-H]-` 56, `[M+H2O-2H]-` 24 |
| mona_natural_products:Vaniya-Fiehn_Natural_Products_Library | precursor 3,786, filters:ms_level_3 3,301, adduct:missing 34, structure 1 | none |
| gnps_small_libraries:TUEBINGEN-NATURAL-PRODUCT-COLLECTION | structure 61, precursor 34 | none |
| cembio_oxylipins | filters:chimeric 104, adduct:unmapped 73, precursor 6 | `[M+CH3COONa-H]-` 55, `[M+NO3]-` 9, `[M+NaNO3-H]-` 9 |
| expolib | structure 99 | none |
| utrecht_endogenous | structure 35, precursor 12 | none |
| cbio_inhouse | filters:ms_level_1 956, structure 221, adduct:missing 59 | none |
| mona_natural_products:BEH_C18_Natural_Products_Pos | precursor:missing 6, precursor 4 | none |
| mona_natural_products:BEH_C18_Natural_Products_Neg | precursor:missing 6, precursor 4 | none |
| mona_natural_products:HCD_natural_product_library | precursor 6 | none |
| mona_natural_products:Alkaloids_QE_pos | precursor 4, structure 1 | none |
| mona_natural_products:Alkaloids_QE_neg | precursor 2 | none |
| mona_natural_products:TOF_alkaloids_pos | none | none |
| mona_natural_products:TOF_alkaloids_neg | precursor 1, structure 1 | none |
| mona_natural_products:Dipeptide_pos | precursor 2 | none |
| mona_natural_products:Dipeptide_neg | precursor 2 | none |
| tims_bench:plant_spikein_lib | adduct:missing 154 | none |
| mona_natural_products:MetaboBASE | filters:not_ms2 388, adduct:missing 197, precursor 156 | none |
| snyder_ms2 | precursor 214, structure 152, peaks:empty_after_cleaning 9 | none |
| margherita | adduct:missing 206, precursor 26, structure 10 | none |
| gnps_small_libraries:N-ACYL-DIPEPTIDES | none | none |
| gnps_small_libraries:GNPS-SYNTHESIS-CARNITINES | precursor 1,070 | none |
| gnps_small_libraries:GNPS-LIPID-MAPS-STANDARDS-SPECTRA-DB | precursor 328, filters:deuterated 250, filters:ionisation 19, adduct:unmapped 15 | `[M-H]+` 15 |

## Column vocabularies

| source | ingest_lib values (rows) | instrument classes | activation | energy units | licences | flags |
|---|---|---|---|---|---|---|
| train | enveda-180 1,153,785, pluskal_ms2 526,968, riken 300,022, gnps 206,199, massbank 92,026, mona 86,725, spectraverse 50,928, msdial 40,677, drug_plus 2,456, enveda-np-examples 1,183, masaryk 652 | timsTOF 1,178,086, Orbitrap 932,236, QTOF 286,807, unknown 33,772, QQQ 16,102, ion trap 14,618 | CID 1,495,613, HCD 932,236, unknown 33,772 | eV 1,343,734, NCE 767,408, unknown 305,706, V 44,773 | competition 2,461,621 | low_resolution 30,720, ion_trap_cid 14,618, charged_structure 8,991 |
| massbank_2026.03 | massbank_2026.03 98,766 | QTOF 51,923, Orbitrap 45,927, QQQ 745, unknown 163, ion trap 8 | CID 52,676, HCD 45,927, unknown 163 | unknown 47,756, NCE 36,227, eV 11,711, V 3,072 | CC BY 4.0 43,185, DL-DE-BY 2.0 20,649, CC BY-SA 4.0 15,321, CC BY-NC-SA 4.0 12,668, CC0 6,926, CC BY-NC 4.0 11, unspecified 6 | charged_structure 2,706, low_resolution 753, ion_trap_cid 8, salt_desalted 1 |
| gnps_reframe_orbitrap | gnps_reframe_orbitrap:REFRAME-POSITIVE-LIBRARY 9,466, gnps_reframe_orbitrap:REFRAME-NEGATIVE-LIBRARY 3,673 | Orbitrap 13,139 | HCD 13,139 | unknown 13,139 | CC0 13,139 | none |
| gnps_library | gnps_library 9,741 | Orbitrap 5,810, QTOF 3,900, ion trap 30, QQQ 1 | HCD 5,810, CID 3,931 | unknown 9,741 | CC0 9,741 | library_quality=3 5,078, library_quality=1 4,421, library_quality=2 242, charged_structure 64, low_resolution 31, ion_trap_cid 30, salt_desalted 1 |
| multims2 | multims2 28,724 | QTOF 28,724 | CID 28,724 | eV 28,724 | CC0 28,724 | chimeric 1,731, charged_structure 203 |
| boku_flavonoids | boku_flavonoids 7,707 | Orbitrap 7,707 | HCD 5,188, CID 2,519 | eV 7,707 | CC BY 4.0 7,707 | ion_trap_cid 2,519, charged_structure 82 |
| mona_natural_products:Vaniya-Fiehn_Natural_Products_Library | mona_natural_products:VF-NPL-QE 27,678, mona_natural_products:VF-NPL-QTOF 9,985, mona_natural_products:VF-NPL-LTQ 151 | Orbitrap 27,678, QTOF 9,985, ion trap 151 | HCD 27,678, CID 10,136 | NCE 27,678, V 9,985, unknown 151 | unspecified 37,814 | ion_trap_cid 151, low_resolution 151, charged_structure 48 |
| gnps_small_libraries:TUEBINGEN-NATURAL-PRODUCT-COLLECTION | gnps_small_libraries:TUEBINGEN-NATURAL-PRODUCT-COLLECTION 885 | Orbitrap 885 | HCD 885 | unknown 885 | CC0 885 | none |
| cembio_oxylipins | cembio_oxylipins 699 | Orbitrap 488, QTOF 211 | HCD 624, CID 75 | NCE 417, eV 282 | CC BY 4.0 699 | none |
| expolib | expolib:ESI+ 2,209, expolib:ESI- 1,788 | QTOF 3,997 | CID 3,997 | V 3,997 | CC BY 4.0 3,997 | none |
| utrecht_endogenous | utrecht_endogenous 2,277 | Orbitrap 2,277 | HCD 2,277 | NCE 2,277 | CC BY 4.0 2,277 | charged_structure 24 |
| cbio_inhouse | cbio_inhouse 579 | QTOF 579 | CID 579 | eV 579 | CC0 579 | charged_structure 7 |
| mona_natural_products:BEH_C18_Natural_Products_Pos | mona_natural_products:BEH_C18_Natural_Products_Pos 2,499 | unknown 2,499 | unknown 2,499 | unknown 2,499 | unspecified 2,499 | charged_structure 157 |
| mona_natural_products:BEH_C18_Natural_Products_Neg | mona_natural_products:BEH_C18_Natural_Products_Neg 1,841 | unknown 1,841 | unknown 1,841 | unknown 1,841 | unspecified 1,841 | none |
| mona_natural_products:HCD_natural_product_library | mona_natural_products:HCD_natural_product_library 1,941 | Orbitrap 1,941 | HCD 1,941 | unknown 1,941 | unspecified 1,941 | charged_structure 7 |
| mona_natural_products:Alkaloids_QE_pos | mona_natural_products:Alkaloids_QE_pos 669 | Orbitrap 669 | HCD 669 | unknown 669 | unspecified 669 | charged_structure 89 |
| mona_natural_products:Alkaloids_QE_neg | mona_natural_products:Alkaloids_QE_neg 130 | Orbitrap 130 | HCD 130 | unknown 130 | unspecified 130 | none |
| mona_natural_products:TOF_alkaloids_pos | mona_natural_products:TOF_alkaloids_pos 565 | QTOF 565 | CID 565 | unknown 565 | unspecified 565 | charged_structure 48 |
| mona_natural_products:TOF_alkaloids_neg | mona_natural_products:TOF_alkaloids_neg 148 | QTOF 148 | CID 148 | unknown 148 | unspecified 148 | none |
| mona_natural_products:Dipeptide_pos | mona_natural_products:Dipeptide_pos 519 | unknown 519 | unknown 519 | unknown 519 | unspecified 519 | none |
| mona_natural_products:Dipeptide_neg | mona_natural_products:Dipeptide_neg 313 | unknown 313 | unknown 313 | unknown 313 | unspecified 313 | none |
| tims_bench:plant_spikein_lib | tims_bench:plant_spikein_lib 136 | timsTOF 136 | CID 136 | unknown 136 | CC BY 4.0 136 | charged_structure 4 |
| mona_natural_products:MetaboBASE | mona_natural_products:MetaboBASE 513 | QTOF 513 | CID 513 | eV 513 | CC BY-NC-SA 4.0 513 | none |
| snyder_ms2 | snyder_ms2:mpsnyder_hilic_ms2 1,880, snyder_ms2:mpsnyder_rplc_ms2 1,470 | Orbitrap 3,350 | HCD 3,350 | NCE 3,350 | unspecified 3,350 | licence_unspecified 3,350, salt_desalted 8 |
| margherita | margherita 1,889 | unknown 1,889 | unknown 1,889 | unknown 1,889 | unspecified (GPL-3 package) 1,889 | instrument_unknown 1,889, licence_unspecified 1,889 |
| gnps_small_libraries:N-ACYL-DIPEPTIDES | gnps_small_libraries:N-ACYL-DIPEPTIDES 2,087 | Orbitrap 2,087 | HCD 2,087 | NCE 2,087 | CC0 2,087 | isomers_unresolved 2,087, conflicting_annotations 1,731 |
| gnps_small_libraries:GNPS-SYNTHESIS-CARNITINES | gnps_small_libraries:GNPS-SYNTHESIS-CARNITINES 489 | Orbitrap 489 | HCD 489 | unknown 489 | CC0 489 | isomers_unresolved 489, synthetic_mixture 489 |
| gnps_small_libraries:GNPS-LIPID-MAPS-STANDARDS-SPECTRA-DB | gnps_small_libraries:GNPS-LIPID-MAPS-STANDARDS-SPECTRA-DB 1,015 | Orbitrap 647, QQQ 368 | HCD 647, CID 368 | unknown 818, NCE 127, eV 70 | CC BY 4.0 1,015 | low_resolution 368, salt_desalted 1 |

## Combined (required sources)

rows in 2,680,462, rows out 2,235,970, dropped 444,492; distinct molecule keys 274,785; observation-key duplicates 0; precursor re-check 2,235,970 of 2,235,970 within 20 ppm (100.0%, median 0.90 ppm); validation pass.

| source | rows in | kept | dropped | dropped as a duplicate of (rule:source, count) |
|---|---|---|---|---|
| train | 2,461,621 | 2,165,523 | 296,098 | fingerprint:train 152,853, cosine:train 143,245 |
| massbank_2026.03 | 98,766 | 3,610 | 95,156 | fingerprint:train 93,895, cosine:train 706, fingerprint:massbank_2026.03 418, cosine:massbank_2026.03 137 |
| gnps_reframe_orbitrap | 13,139 | 12,893 | 246 | cosine:gnps_reframe_orbitrap 186, fingerprint:gnps_reframe_orbitrap 33, cosine:train 27 |
| gnps_library | 9,741 | 1,036 | 8,705 | fingerprint:train 7,905, cosine:train 723, fingerprint:gnps_library 77 |
| multims2 | 28,724 | 24,546 | 4,178 | cosine:multims2 3,931, cosine:train 128, fingerprint:multims2 119 |
| boku_flavonoids | 7,707 | 6,315 | 1,392 | cosine:boku_flavonoids 875, fingerprint:boku_flavonoids 411, cosine:train 89, fingerprint:train 14, fingerprint:massbank_2026.03 2, cosine:massbank_2026.03 1 |
| mona_natural_products:Vaniya-Fiehn_Natural_Products_Library | 37,814 | 2,600 | 35,214 | fingerprint:train 33,249, cosine:train 1,955, fingerprint:mona_natural_products:Vaniya-Fiehn_Natural_Products_Library 5, cosine:mona_natural_products:Vaniya-Fiehn_Natural_Products_Library 3, fingerprint:massbank_2026.03 2 |
| gnps_small_libraries:TUEBINGEN-NATURAL-PRODUCT-COLLECTION | 885 | 189 | 696 | fingerprint:train 667, cosine:train 29 |
| cembio_oxylipins | 699 | 520 | 179 | fingerprint:train 179 |
| expolib | 3,997 | 3,603 | 394 | cosine:expolib 159, fingerprint:expolib 145, fingerprint:train 48, cosine:train 33, cosine:mona_natural_products:Vaniya-Fiehn_Natural_Products_Library 4, fingerprint:mona_natural_products:Vaniya-Fiehn_Natural_Products_Library 3 |
| utrecht_endogenous | 2,277 | 1,175 | 1,102 | cosine:utrecht_endogenous 858, cosine:train 149, fingerprint:utrecht_endogenous 95 |
| cbio_inhouse | 579 | 543 | 36 | cosine:train 13, cosine:cbio_inhouse 13, fingerprint:train 9, fingerprint:cbio_inhouse 1 |
| mona_natural_products:BEH_C18_Natural_Products_Pos | 2,499 | 2,447 | 52 | cosine:mona_natural_products:BEH_C18_Natural_Products_Pos 47, fingerprint:mona_natural_products:BEH_C18_Natural_Products_Pos 5 |
| mona_natural_products:BEH_C18_Natural_Products_Neg | 1,841 | 1,821 | 20 | cosine:mona_natural_products:BEH_C18_Natural_Products_Neg 12, fingerprint:mona_natural_products:BEH_C18_Natural_Products_Neg 7, cosine:train 1 |
| mona_natural_products:HCD_natural_product_library | 1,941 | 1,936 | 5 | cosine:mona_natural_products:HCD_natural_product_library 3, cosine:train 2 |
| mona_natural_products:Alkaloids_QE_pos | 669 | 628 | 41 | cosine:mona_natural_products:Alkaloids_QE_pos 39, cosine:train 1, fingerprint:mona_natural_products:Alkaloids_QE_pos 1 |
| mona_natural_products:Alkaloids_QE_neg | 130 | 129 | 1 | cosine:train 1 |
| mona_natural_products:TOF_alkaloids_pos | 565 | 561 | 4 | cosine:mona_natural_products:TOF_alkaloids_pos 2, fingerprint:mona_natural_products:TOF_alkaloids_pos 2 |
| mona_natural_products:TOF_alkaloids_neg | 148 | 146 | 2 | fingerprint:mona_natural_products:TOF_alkaloids_neg 1, cosine:train 1 |
| mona_natural_products:Dipeptide_pos | 519 | 519 | 0 |  |
| mona_natural_products:Dipeptide_neg | 313 | 313 | 0 |  |
| tims_bench:plant_spikein_lib | 136 | 136 | 0 |  |
| mona_natural_products:MetaboBASE | 513 | 2 | 511 | fingerprint:train 509, cosine:train 2 |
| snyder_ms2 | 3,350 | 2,938 | 412 | fingerprint:snyder_ms2 175, cosine:snyder_ms2 149, cosine:train 86, cosine:utrecht_endogenous 1, cosine:gnps_reframe_orbitrap 1 |
| margherita | 1,889 | 1,841 | 48 | cosine:margherita 39, cosine:train 7, fingerprint:margherita 2 |

| train library | rows in | dropped as duplicates |
|---|---|---|
| enveda-180 | 1,153,785 | 16,473 |
| pluskal_ms2 | 526,968 | 78,953 |
| riken | 300,022 | 74,383 |
| gnps | 206,199 | 79,571 |
| massbank | 92,026 | 8,471 |
| mona | 86,725 | 25,284 |
| spectraverse | 50,928 | 6,339 |
| msdial | 40,677 | 6,615 |
| drug_plus | 2,456 | 0 |
| enveda-np-examples | 1,183 | 1 |
| masaryk | 652 | 8 |

## Combined with the flagged sources

rows in 2,684,053, rows out 2,239,021, dropped 445,032; distinct molecule keys 275,468; observation-key duplicates 0; precursor re-check 2,239,021 of 2,239,021 within 20 ppm (100.0%, median 0.90 ppm); validation pass.

| source | rows in | kept | dropped | dropped as a duplicate of (rule:source, count) |
|---|---|---|---|---|
| train | 2,461,621 | 2,165,523 | 296,098 | fingerprint:train 152,853, cosine:train 143,245 |
| massbank_2026.03 | 98,766 | 3,610 | 95,156 | fingerprint:train 93,895, cosine:train 706, fingerprint:massbank_2026.03 418, cosine:massbank_2026.03 137 |
| gnps_reframe_orbitrap | 13,139 | 12,893 | 246 | cosine:gnps_reframe_orbitrap 186, fingerprint:gnps_reframe_orbitrap 33, cosine:train 27 |
| gnps_library | 9,741 | 1,036 | 8,705 | fingerprint:train 7,905, cosine:train 723, fingerprint:gnps_library 77 |
| multims2 | 28,724 | 24,546 | 4,178 | cosine:multims2 3,931, cosine:train 128, fingerprint:multims2 119 |
| boku_flavonoids | 7,707 | 6,315 | 1,392 | cosine:boku_flavonoids 875, fingerprint:boku_flavonoids 411, cosine:train 89, fingerprint:train 14, fingerprint:massbank_2026.03 2, cosine:massbank_2026.03 1 |
| mona_natural_products:Vaniya-Fiehn_Natural_Products_Library | 37,814 | 2,600 | 35,214 | fingerprint:train 33,249, cosine:train 1,955, fingerprint:mona_natural_products:Vaniya-Fiehn_Natural_Products_Library 5, cosine:mona_natural_products:Vaniya-Fiehn_Natural_Products_Library 3, fingerprint:massbank_2026.03 2 |
| gnps_small_libraries:TUEBINGEN-NATURAL-PRODUCT-COLLECTION | 885 | 189 | 696 | fingerprint:train 667, cosine:train 29 |
| cembio_oxylipins | 699 | 520 | 179 | fingerprint:train 179 |
| expolib | 3,997 | 3,603 | 394 | cosine:expolib 159, fingerprint:expolib 145, fingerprint:train 48, cosine:train 33, cosine:mona_natural_products:Vaniya-Fiehn_Natural_Products_Library 4, fingerprint:mona_natural_products:Vaniya-Fiehn_Natural_Products_Library 3 |
| utrecht_endogenous | 2,277 | 1,175 | 1,102 | cosine:utrecht_endogenous 858, cosine:train 149, fingerprint:utrecht_endogenous 95 |
| cbio_inhouse | 579 | 543 | 36 | cosine:train 13, cosine:cbio_inhouse 13, fingerprint:train 9, fingerprint:cbio_inhouse 1 |
| mona_natural_products:BEH_C18_Natural_Products_Pos | 2,499 | 2,447 | 52 | cosine:mona_natural_products:BEH_C18_Natural_Products_Pos 47, fingerprint:mona_natural_products:BEH_C18_Natural_Products_Pos 5 |
| mona_natural_products:BEH_C18_Natural_Products_Neg | 1,841 | 1,821 | 20 | cosine:mona_natural_products:BEH_C18_Natural_Products_Neg 12, fingerprint:mona_natural_products:BEH_C18_Natural_Products_Neg 7, cosine:train 1 |
| mona_natural_products:HCD_natural_product_library | 1,941 | 1,936 | 5 | cosine:mona_natural_products:HCD_natural_product_library 3, cosine:train 2 |
| mona_natural_products:Alkaloids_QE_pos | 669 | 628 | 41 | cosine:mona_natural_products:Alkaloids_QE_pos 39, cosine:train 1, fingerprint:mona_natural_products:Alkaloids_QE_pos 1 |
| mona_natural_products:Alkaloids_QE_neg | 130 | 129 | 1 | cosine:train 1 |
| mona_natural_products:TOF_alkaloids_pos | 565 | 561 | 4 | cosine:mona_natural_products:TOF_alkaloids_pos 2, fingerprint:mona_natural_products:TOF_alkaloids_pos 2 |
| mona_natural_products:TOF_alkaloids_neg | 148 | 146 | 2 | fingerprint:mona_natural_products:TOF_alkaloids_neg 1, cosine:train 1 |
| mona_natural_products:Dipeptide_pos | 519 | 519 | 0 |  |
| mona_natural_products:Dipeptide_neg | 313 | 313 | 0 |  |
| tims_bench:plant_spikein_lib | 136 | 136 | 0 |  |
| mona_natural_products:MetaboBASE | 513 | 2 | 511 | fingerprint:train 509, cosine:train 2 |
| snyder_ms2 | 3,350 | 2,938 | 412 | fingerprint:snyder_ms2 175, cosine:snyder_ms2 149, cosine:train 86, cosine:utrecht_endogenous 1, cosine:gnps_reframe_orbitrap 1 |
| margherita | 1,889 | 1,841 | 48 | cosine:margherita 39, cosine:train 7, fingerprint:margherita 2 |
| gnps_small_libraries:N-ACYL-DIPEPTIDES | 2,087 | 2,018 | 69 | cosine:gnps_small_libraries:N-ACYL-DIPEPTIDES 69 |
| gnps_small_libraries:GNPS-SYNTHESIS-CARNITINES | 489 | 448 | 41 | cosine:train 20, cosine:gnps_small_libraries:GNPS-SYNTHESIS-CARNITINES 20, fingerprint:gnps_small_libraries:GNPS-SYNTHESIS-CARNITINES 1 |
| gnps_small_libraries:GNPS-LIPID-MAPS-STANDARDS-SPECTRA-DB | 1,015 | 585 | 430 | fingerprint:cembio_oxylipins 255, fingerprint:train 174, cosine:gnps_small_libraries:GNPS-LIPID-MAPS-STANDARDS-SPECTRA-DB 1 |

| train library | rows in | dropped as duplicates |
|---|---|---|
| enveda-180 | 1,153,785 | 16,473 |
| pluskal_ms2 | 526,968 | 78,953 |
| riken | 300,022 | 74,383 |
| gnps | 206,199 | 79,571 |
| massbank | 92,026 | 8,471 |
| mona | 86,725 | 25,284 |
| spectraverse | 50,928 | 6,339 |
| msdial | 40,677 | 6,615 |
| drug_plus | 2,456 | 0 |
| enveda-np-examples | 1,183 | 1 |
| masaryk | 652 | 8 |

Reading the combined reports: the required sources add 70,447 rows to train's 2,165,523 (2,235,970 in all,
274,785 distinct molecule keys; before the admission of 28 October 2026, 65,666 rows, 2,231,189 and 274,634);
the duplicates are where the audit put them, with MassBank 2026.03 (93,895 exact re-exports of train's MassBank rows), VF-NPL (35,214), GNPS-LIBRARY (8,705) and Tübingen (696) collapsing onto
train and REFRAME's cross-instrument pairs surviving (12,893 of 13,139). Train's own 296,098 within-train
duplicates are the cross-library re-imports the audit's cosine sample predicted: gnps loses 38.6 %, mona 29.2 %,
riken 24.8 % (replicate injections of few-peak spectra), pluskal_ms2 15.0 % (MassSpecGym was built from the same
libraries), enveda-180 1.4 %. MetaboBASE keeps 2 of 513 (509 exact duplicates of train's mona rows, the audit's
81 %), Snyder 2,938 of 3,350 and margheRita 1,841 of 1,889 (their own replicates and a few train rows). The flagged
table adds 3,051 more rows (2,239,021 in all, unchanged by the admission since it holds the same sources in another
order): N-acyl dipeptides 2,018 of 2,087, synthesis carnitines 448 of 489, LIPID MAPS 585 of 1,015 (255 duplicates of
CEMBIO's copy of the same library, 174 of train).

## The admission of 28 October 2026

Decided by the user: MoNA MetaboBASE, the Snyder libraries and margheRita join `combined.parquet`
(`docs/merges/final_model_and_merge_plan.md`, step 1). Counts from `admission.json` (`scripts/admission_counts.py`; the table
without the three sources' rows is the table before, checked column by column against the earlier
`combined.parquet`, of which it is an exact prefix). Negative mode is the adduct's sign.

| | rows | molecules | negative-mode rows | negative-mode share of rows | molecules with negative-mode spectra | their share |
|---|---|---|---|---|---|---|
| before (26 October 2026) | 2,231,189 | 274,634 | 572,481 | 25.66 % | 114,853 | 41.82 % |
| after (28 October 2026) | 2,235,970 | 274,785 | 574,988 | 25.72 % | 115,023 | 41.86 % |
| net | +4,781 | +151 | +2,507 | | +170 | |

| source | rows cleaned | rows kept | negative-mode rows kept | molecules | new to the table | already in it |
|---|---|---|---|---|---|---|
| mona_natural_products:MetaboBASE | 513 | 2 | 2 | 2 | 0 | 2 |
| snyder_ms2 (HILIC 1,684, RPLC 1,254) | 3,350 | 2,938 | 1,662 | 659 | 129 | 530 |
| margherita | 1,889 | 1,841 | 843 | 556 | 23 | 533 |

One new molecule is in both Snyder and margheRita, so the three add 151 molecules, a 0.05 % change; the rows
mostly add spectra (and negative-mode spectra, 52 % of the kept rows against 26 % in the table) to molecules the table
already had. Against the candidate pool (`build/pool/pool.parquet`, built before the admission): 150 of the 151 new
molecules are already in tier A (130 of them through COCONUT, the others through PubChem's biology links), none is
flagged `in_library` (the flag predates them), and one is absent from the pool altogether (`XDMOKLUPESOCSR`,
`CCCCCC=CC=CC(=O)CCCC(=O)O`, a Snyder oxo-fatty acid). The pool was not rebuilt: the ranker reads library membership
from the table, not from the pool's flag (`ranker/data.py` `library_key_sets`), and the one absent molecule can still
train, since the pool windows only supply its negatives. The benchmark's frozen definitions are unaffected
(`benchmark/README.md`).

## Why some final counts differ from the audit's "admitted" numbers by more than 10 %

- **Tübingen +20 %**: the audit's adduct normaliser could not read the bare `M+Cl-` and `M+FA-` spellings (166
  records); the cleaning maps them.
- **TIMS-Bench +11 %**: the audit had structures for 258 of the 290 spectra; all 39 molecules are in train, so every
  spectrum has a structure and 136 instead of 123 match exactly one adduct within 10 ppm; the other 154 stay
  unlabelled, as the handoff asks.
- **LIPID MAPS +59 %**: under decision 2 the triple-quadrupole half is kept and flagged; the audit counted the
  Orbitrap half only.
- **Synthesis carnitines −69 %**: 1,070 records draw the carnitine as a cation or anion (net charge ±1, the
  quaternary ammonium with the carboxylic acid protonated) and label it `[M+H]+`; the predicted m/z is one proton
  off and they fail the 20 ppm check, which the audit had skipped for charged structures. They are recoverable with
  a charge-state convention (treat the label as `[M]+` of the cation); not done in this version (decision 3).
- **MetaboBASE −28 %** and **margheRita −10 %**: the audit's count kept records with no adduct label at all; a train
  row needs one, so they drop at the adduct stage (MetaboBASE 197, margheRita 206). MetaboBASE also loses 156
  records at the precursor check, the audit's 77 % pass rate.

Within 10 % but worth knowing: MassBank gains 2 % because decision 2 keeps 753 triple-quadrupole and ion-trap
records the audit excluded, while 6,747 of its MS2 records have no precursor type and 3,661 no precursor m/z;
MultiMS2 loses 6,946 records to in-source adduct labels (`[M+O+H]+`, `[M-NH3+H]+`, ...), the 19 % the audit
predicted; GNPS-LIBRARY loses 3,850 records without a structure and 2,452 at the precursor check.

## What the cleaning found that the audit missed

1. **Train rows whose every peak is above the precursor.** 11,053 train rows have no peak at or below precursor
   + 2 Da; 10,976 are RIKEN rows, 57 % with exactly one peak and 90 % with at most four: background ions heavier
   than the precursor, not fragment spectra. The precursor + 2 Da cut empties them and they are dropped
   (8,745 reached that stage; the rest had already failed the precursor check).
2. **Train's polarity column disagrees with the adduct's sign for 373 rows**; the adduct's sign is kept.
3. **Train's adduct vocabulary beyond the handoff's table.** 6,021 rows carry one of 101 other labels: 3,100
   are ions of the intact molecule and are now in the table; 1,831 are in-source losses, solvent clusters or
   impossible labels and were dropped under the handoff's rule 2 (`[M-H2O]+` 624, `[M-CH3]-` 619, acetonitrile
   `[M+C2H4N]+` 158, ...).
4. **The audit's ionisation filter dropped APCI.** Its `CI-` pattern matched `APCI-ITFT`, `LC-APCI-QFT` and
   `GC-APCI-QTOF`; the cleaning matches the ionisation token, so APCI records (soft ionisation, tandem spectra)
   are kept and only GC-coupled, EI, CI, FI, FD and SI records go.
5. **VF-NPL's LTQ subset is mostly not MS2.** Of its 6,679 ion-trap records, 3,301 are `Spectrum_type: MS3` and
   most of the rest fail the 20 ppm check at the trap's unit resolution; 151 survive, flagged `low_resolution`
   and `ion_trap_cid`.
6. **MassBank's licences are per record and not one licence.** 43,185 CC BY 4.0, 20,649 DL-DE-BY 2.0 (the
   German open-data licence, UFZ and BfR records), 15,321 CC BY-SA 4.0, 12,668 CC BY-NC-SA 4.0, 6,926 CC0; the
   catalogue had it as CC BY-SA.
7. **CBIO's InChIKeys are non-standard** (second block `...NA`, charged-form suffixes), so an InChIKey lookup
   resolves 299 of its 358 key-only molecules through train, 14 through COCONUT and 5 through PubChem; 40 molecules
   and the 151 name-only records (alkylquinolone shorthand such as `C5:1-HQ`) stay out.
8. **MultiMS2 ships 1,731 records its own quality field marks as chimeric**; they are kept with the flag `chimeric`,
   as the handoff asked to keep the quality fields, and can be filtered downstream.
9. **BOKU's 2,519 CID records are ion-trap CID on an Orbitrap-class instrument** (the IQ-X), and the same holds for
   any stated CID on a Thermo trap-Orbitrap hybrid; they carry `ion_trap_cid` with `instrument_class = Orbitrap`.

## Limitations, for the next step

- No label is corrected, only checked: the sodium/proton and ammonium/proton swaps and the charged structures
  labelled `[M+H]+` (about 4,000 train rows and 1,000 carnitine records) could be relabelled under an explicit rule.
- MassBank's bare-number energies (47,756 rows) have unknown units; the instrument could decide most of them
  (QTOF rows are eV, Orbitrap rows NCE) if a later step wants the ladder.
- The merge step was exercised on centroided data and on VF-NPL's few surviving LTQ traces only; CleaD, the one
  truly profile source, is out of scope here.
- `peak_discarded_share` is relative to the raw list; sources that were thresholded by their producers (MassBank,
  RIKEN, MS-DIAL) show 0 and are not comparable with Enveda's raw tails on that column alone (`peak_count_raw` is).
