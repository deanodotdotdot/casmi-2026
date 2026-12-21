# Data audit: every raw source against the train.parquet format

Written 23 October 2026 from `results/data_audit/audit.json`, the output of
`uv run --with rdata --no-sync python -I scripts/audit_raw.py`, plus the probes described in each section.
Every number below is in that JSON or in the named probe; nothing is quoted from the publishers' pages.

**Question.** Which of the 24 directories under `data/` can become rows of a table in the exact shape of
`data/competition/train.parquet`, what has to be done to each to get it there, and which are not worth it.

**Definitions used throughout**

- *Suitable* means reference grade: an experimental MS/MS spectrum of one known structure (SMILES or InChIKey
  that resolves to a structure), with precursor m/z, adduct and polarity, from a collisional activation
  (CID or HCD), under a licence the competition allows. Auto-annotated or propagated labels are not
  reference grade; they are noted in the last section for later.
- *New molecule*: the InChIKey first block (14 characters, stereo-free) is absent from train's 275,810 distinct
  `inchikey14` values. Computed from each source's own InChIKey, else from its SMILES with RDKit.
- *Precursor check*: for records with a neutral SMILES and a canonical adduct, the precursor m/z predicted from
  the structure and the adduct table (README) is compared with the file's precursor m/z. Records that disagree by
  more than 20 ppm have a wrong structure, a wrong adduct label or a wrong precursor, and the share beyond
  1,000 ppm is a direct measure of label corruption.
- *Real peaks*: peaks at or above 1% of the base peak; "> 500" is the share of spectra with more than 500
  points, which marks noise tails or profile traces (see `data/README.md`).
- Samples: every source was parsed in full up to 50,000 records, spread evenly over the file; the total count
  is from streaming the whole file. CleaD was sampled from the first 200 MB of each member, MassBank Human from
  three of its 76 zips.

## 1. The gold standard: what a train.parquet row is

Measured on the file itself (2,539,608 rows, 21 row groups):

| column | type | convention in train |
|---|---|---|
| `ingest_lib` | string | source library name (11 values) |
| `normalized_smiles` | string | RDKit canonical SMILES with stereochemistry removed (0% of rows carry `@`, `/` or `\`), charges kept (3.4% of rows), one fragment |
| `inchikey`, `inchikey14` | string | InChIKey of the normalised SMILES (second block `UHFFFAOYSA`, no stereo) and its first 14 characters |
| `molecular_formula` | string | from the structure |
| `ionization_mode` | string | `positive` (1,899,640) or `negative` (639,968), lower case |
| `instrument_type` | string | free text from the source: `timsTOF` 1,154,969, `Orbitrap` 745,562, `QTOF` 125,936, `LC-ESI-QTOF` 104,482, `ESI-QFT` 77,342, `LC-ESI-QFT` 55,024, `LC-ESI-ITFT` 45,109, `qTof` 33,777, null 33,053, `ToF` 26,535, `qtof` 26,111, `LC-ESI-QQ` 19,283, ... |
| `adduct` | string | normalised bracket notation, 120 distinct values; the ten test adducts plus the rest |
| `adduct_orig` | string | the source's spelling (`[M+H4N]+` → `[M+NH4]+`, `[M+CH2O2]-` and `[M+CHO2]-` → `[M+CH2O2-H]-`, `[M-HO]+` → `[M-H2O+H]+`, `[M-H3O2]+` → `[M-2H2O+H]+`, `[Cat]+` → `[M]+`, `[M+H2]2+` → `[M+2H]2+`, `[M-H3O]-` → `[M-H2O-H]-`) |
| `precursor_mz` | double | as measured |
| `precursor_error_ppm` | double | observed minus theoretical; median 1.5 ppm, p99 2,884 ppm, so it is not a reliable filter |
| `ms2_mzs` | list<double> | ascending (100% of sampled rows) |
| `ms2_normalized_intensities` | list<double> | divided by the base peak: maximum is exactly 1.0 in every row |
| `num_peaks` | int | equals the list length |
| `base_peak_intensity` | double | raw base-peak height; null for drug_plus and massbank rows |
| `collision_energy_ev` | list<double> or null | one value, or several for stepped energies (`[20, 50]`); null when unknown |
| `collision_energy_orig`, `collision_energy_orig_units` | string | raw string (`40`, `20;50`, `50% (nominal)`, `6V`, `-60,-40,-20`) and units `eV` 1,368,908 / `NCE` 789,066 / `unknown` 325,078 / `V` 56,556; NCE rows are converted as eV = NCE × precursor m/z / 500 (e.g. 50% at m/z 428.23 → 42.8) |

Train's own quirks, which the cleaning has to be consistent with: 7.5% of its rows have more than 500 peaks
(Enveda's timsTOF data and the GNPS and MoNA imports), `precursor_error_ppm` is unreliable, its gnps "ToF"
rows are timsTOF, and 1.58% of its `inchikey14` values disagree with the key recomputed from the SMILES.

## 2. Summary

Fields: ✓ complete, ◐ partial or inferable, – absent. "New" is the share of sampled molecules absent from
train, with the count of molecules in the sample in brackets. Verdicts: **yes** (reference grade after the
listed cleaning), **yes, flagged** (reference grade with a caveat worth a column), **after mapping** (needs
structures or scan matching first), **no**.

| source | MS/MS spectra | structure | precursor / adduct / polarity | CE | instrument | activation | precursor check (≤ 20 ppm) | peaks p50 / > 500 | new molecules | verdict | cleaning needed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| massbank_2026.03 | 116,978 of 139,006 records are MS2 | ✓ SMILES 100%, InChIKey 98% | ✓ / ✓ 84% / ✓ | ✓ mixed strings | ✓ | – (not stated) | 92% | 14 / 0.2% | 2% after the MS2 and instrument filters: 176 of 8,998 (the 40% in the raw sample were EI, GC and MS1 records) | **yes** | keep `Spectrum_type: MS2` only; drop EI, CI, GC and low-resolution types; parse CE strings; drop dual adduct labels; precursor filter |
| gnps_library | 16,137 | ◐ SMILES 76%, InChI 39% | ✓ / ✓ from NAME / ✓ | – | ✓ | – | 84%, 6.6% beyond 1,000 ppm | 93 / 15% | 5% (5,481) | **yes, flagged** | require a structure; precursor filter; use LIBRARYQUALITY (1: 5,018, 2: 448, 3: 10,671); noise cleaning; dedupe against train |
| gnps_small: N-ACYL-DIPEPTIDES | 2,087 | ✓ | ✓ / ✓ / ✓ | ✓ NCE 48.3 | ✓ Orbitrap Exploris 120 | HCD | 100% | 70 / 0% | 100% (442) | **yes, flagged** | names carry "[n Conflicting Annotations]": positional isomers unresolved |
| gnps_small: GNPS-SYNTHESIS-CARNITINES | 1,559 | ✓ | ✓ / ✓ / ✓ | – | ✓ Orbitrap | – | 100% (489 neutral) | 36 / 0% | 97% (808) | **yes, flagged** | synthetic acyl-carnitine mixtures; "known isomers" count in the name; zwitterionic SMILES need a neutral-mass convention |
| gnps_small: GNPS-LIPID-MAPS-STANDARDS | 1,627 | ✓ | ✓ / ✓ 98% / ✓ | ◐ | ✓ 831 QQQ, 777 Orbitrap/FT | – | 74% | 83 / 1% | 44% (405) | **yes, flagged** | keep the Orbitrap/FT half only; drop deuterated standards (`-d11` names) and the 34 impossible adducts (`[M-H]+`, `[M.]+`) |
| gnps_small: TUEBINGEN-NATURAL-PRODUCT-COLLECTION | 980 | ◐ SMILES 94% | ✓ / ✓ 83% / ✓ | – | ✓ Orbitrap | – | 96% | 47 / 0% | 12% (340) | **yes** | map `M+Cl-`, `M+FA-` spellings; precursor filter |
| gnps_small: GNPS-NIH-SMALLMOLECULEPHARMACOLOGICALLYACTIVE | 1,460 | ✓ | ✓ / ✓ / ✓ | – | ✓ qTof | – | 50%, 45% beyond 1,000 ppm | 1,946 / 81% | 47% (1,282) | **no** | labels contradict the structures in half the records and the spectra are noise-dominated |
| gnps_small: DRUGS-OF-ABUSE-LIBRARY | 480 | ✓ | ✓ / ✓ / ✓ | – | ✓ qToF | – | 23%, 46% beyond 1,000 ppm | 84 / 1% | 30% (236) | **no** | structure and precursor disagree in three records of four |
| gnps_small: SUMNER | 904 | ◐ 88% | ✓ / ✓ / ✓ | – (in NAME) | ✓ impact HD | – | 64%, 20% beyond 1,000 ppm | 9 / 0% | 1% (242) | **no** | names end in "(PUT)" (putative), molecules already in train |
| gnps_reframe_orbitrap (pos + neg) | 13,298 | ✓ SMILES + InChI | ✓ / ✓ / ✓ | – | ✓ Orbitrap | – | 100% | 41, 30 / 0% | 15–16% (7,351 / 3,242) | **yes** | CE stays unknown; dedupe against train's timsTOF REFRAME rows by key + adduct (different instrument, so keep both) |
| multims2 | 43,728 (35,673 CID + 8,055 EAD) | ✓ | ✓ / ◐ 81% canonical / ✓ | ✓ eV lists | ✓ ZenoTOF qTof | CID, EAD | 99.99% | 17 / 0% | 4% (2,899) | **yes** | keep CID only; drop the 19% in-source adducts (`[M+O+H]+`, `[M-NH3+H]+`, …); parse `[20.0]` lists |
| boku_flavonoids | 7,787 | ✓ | ✓ / ✓ 98% / ✓ | ✓ eV 10–90 | ✓ Orbitrap IQ-X, QE HF | HCD 5,254, CID 2,533 | 100% | 17 / 0% | 22% (239) | **yes** | the 2,533 CID spectra are ion-trap CID on the IQ-X: tag them; otherwise ready |
| utrecht_endogenous | 2,324 | ✓ 98% | ✓ / ✓ 95% / ✓ | ✓ 30 (NCE, unlabelled) | ✓ Orbitrap | HCD | 100% | 9 / 0% | 5% (99) | **yes** | units must be set to NCE by hand |
| expolib (ESI+ and ESI−) | 4,096 | ✓ | ✓ / ✓ / ✓ | ✓ 20–70 V ladder | – in MSP (ZenoTOF in the JSON) | "HCD" (SCIEX CID) | 100% | 7 / 0% | 12–13% (106 / 121) | **yes** | instrument from the JSON twin; activation label is wrong for a SCIEX instrument; toxicants, not natural products |
| cbio_inhouse | 859 of 1,815 (956 are MS1) | ◐ InChIKey 69%, InChI 13%, no SMILES | ◐ 47% / – / ✓ | ◐ 49% | ✓ maXis HD ESI-TOF | – | not computable | 11 / 0% | 16% (372) | **yes** | keep MS2 only; infer the adduct from precursor minus exact mass; structures via InChI or InChIKey lookup |
| cembio_oxylipins (merged) | 882 | ✓ | ✓ / ✓ 83% / ✓ | ✓ 20 eV, NCE for the LIPID MAPS part | ✓ Agilent 6546 QTOF, Orbitraps | HCD (QTOF CID) | 99% | 65 / 3% | 13% (207) | **yes** | drop the 142 sodium-acetate and nitrate cluster adducts; drop records flagged chimeric; the file duplicates `LIPID_MAPS_filtered.mgf` |
| mona: BEH C18 NP pos / neg, HCD NP, Alkaloids QE, TOF alkaloids | 8,018 | ✓ InChIKey + SMILES | ✓ / ✓ / ✓ | – | – (only in the library name) | – | 99–100% | 14–215 / 0–25% | 0–2% | **yes** | instrument from the export name; CE stays unknown; TOF alkaloids pos needs the noise cleaning; adds adduct coverage, not molecules |
| mona: Dipeptide pos / neg | 836 | ✓ | ✓ / ✓ 97–100% / ✓ | – | – | – | 100% | 11–14 / 0% | 54–55% (310 / 274) | **yes** | dipeptides, not natural products; instrument unknown |
| mona: MetaboBASE | 866 MS2 of 1,254 | ✓ | ◐ 69% / ◐ 53% / ✓ | ✓ 80% | ✓ impact HD | – | 77% | 11 / 0% | 2% (273) | **yes, flagged** | keep MS2 with precursor and adduct; CC BY-NC-SA |
| mona: Vaniya-Fiehn NPL (QTOF, QE, LTQ) | 44,936 | ✓ | ✓ / ✓ / ✓ | ✓ `10 V`, `35HCD` | ✓ QTOF, QFT (LTQ by name) | – | 99.7% | 169 / 19% | 2% (1,975) | **yes** | parse the two CE spellings; exclude or tag the 6,679 LTQ ion-trap spectra (profile-like); noise cleaning; the [M+K]+ (1,917) and [M+NH4]+ (2,888) coverage is the value |
| mona: PFP NP library, UVPD library | 4,747 | ✓ | ✓ / ✓ / ✓ | – | – | EAD, UVPD | 100% | 285, 32 | 1% | **no** (excluded activation) | keep tagged in case a model wants non-collisional spectra |
| clead (4 files) | 24,477 CID of 50,686 | – names only (30/30 resolve in PubChem) | ✓ / ◐ inferred 50–58% / ◐ file names wrong | ✓ ±10/12/30/40 | – (ZenoTOF per catalogue) | CID, EAD | not computable | 456–504 / 47–50% | sample 0/30 | **after mapping** | names → structures; polarity from the sign of precursor − MW or of CE; drop the 14% with inconsistent MW; centroid; EAD excluded |
| casmi2022 (spectra + key) | 82,922 DDA scans, 500 labelled compounds | key only: InChIKey + SMILES 100% | ✓ / key only / file name | – | – | – | not computable | 17 / 0% | 79% (497) | **after mapping** | match scans to the key by file, precursor m/z and RT; everything unmatched is unlabelled |
| casmi2017 | 0 (answer key only) | ✓ | – | – | – | – | – | – | – | **no** (nothing to convert) | spectra were never downloaded |
| massbank_human | 353,432 | – accession only; GitHub records carry a placeholder SMILES | ✓ / ◐ 28% canonical / ✓ | ◐ ramp in records | ✓ QFT in records | – | not computable | 8 / 0% | unknown | **no** | weak labels: L5 70%, L4 15%, L3 13%, L2 2.5% of a 40-record sample |
| luebeck_ms2 | 4,160 | – names and HMDB ids (29/30 resolve) | ✓ / ◐ inferred 98% / ✓ | ✓ NCE ladders | ✓ Q Exactive | HCD | not computable | 6 / 0% | sample 0/12 | **after mapping** | HMDB id → structure; adduct from precursor − neutral mass |
| plant_metabolite_library | 1,897 | ◐ InChIKey first block for 83% of compounds (old 25-character keys) | ✓ / ◐ inferred 71% / ✓ | ✓ NCE | ✓ Q Exactive family | HCD | not computable | 28 / 0% | 6% (433) | **after mapping** | InChIKey14 → structure; 29% of spectra have an unexplained precursor offset |
| snyder_ms2 (HILIC + RPLC) | 3,725 | ✓ 96% | ✓ / assumed [M+H]+ or [M−H]− / ✓ | ✓ NCE 25/35, 25/50 | ✓ QE Plus (package metadata) | HCD | 96%, 3.5% beyond 1,000 ppm | 22–24 / 0% | 17–19% (463 / 423) | **yes, flagged** | desalt (hydrochloride entries); precursor filter; licence unspecified |
| margherita | 2,131 | ✓ SMILES by name join | ✓ / ◐ 90% / ◐ 90% | ◐ 10–45, unlabelled | – | – (SWATH-derived) | 99% | 170 / 25% | 5% (576) | **yes, flagged** | instrument and units unknown, GPL package; low value |
| tims_bench: plant_spikein_lib | 290 | ◐ InChIKey (with stereo) 100%, SMILES 50% via the zip's cache, the rest by name lookup | ✓ (feature-level accuracy) / – / – | – | ✓ timsTOF | – | 123 of 258 match one adduct at 10 ppm; 135 match none | 22 / 0% | 0% (39) | **yes, flagged** | adduct and polarity by unique match within 10 ppm only; half the precursors are tens of mDa off or in-source fragments and stay unlabelled |
| tims_bench: reframe_spikein_lib | 7,219 | ✓ | ✓ / – / – | – | ✓ timsTOF | – | not computable | 17 / 0% | 0% (5,356) | **no** (duplicate) | train's gnps "ToF" REFRAME rows |
| tims_bench: 27 study MGFs | 11,606 + 551 sampled | – | ✓ / ◐ 12% / ✓ | ✓ | timsTOF | CID | – | 5–12 / 0% | – | **no** (unlabelled) | useful as unlabelled timsTOF spectra only |
| enveda180_public | 0 (metadata only) | ✓ | ✓ | ✓ | ✓ | – | – | – | 0% | **no** | the spectra are train's enveda-180 rows |
| coconut | 0 (structures) | ✓ | – | – | – | – | – | – | – | **no** (not spectra) | candidate pool |

Counting only the verdicts "yes" and "yes, flagged", the usable pool is about 230,000 MS/MS spectra, most of
them of molecules train already has.

### Exact molecule counts

`scripts/count_new_molecules.py` reads every record of the rated sources (no sampling), applies the filters
above (MS2 only, collisional activation, canonical adduct, precursor within 20 ppm of the structure where
checkable, the per-source exclusions), takes the largest fragment of each SMILES, and compares InChIKey first
blocks with train's. Output: `results/data_audit/new_molecules.json`.

| set | distinct molecules in the set | new versus train | train + new |
|---|---|---|---|
| train (distinct `inchikey14`) | 275,810 | | 275,810 |
| sources rated **yes** | 24,000 | 2,188 | 277,998 |
| sources rated yes or **yes, flagged** | 25,583 | 3,576 | 279,386 |

Where the new molecules come from (after filtering): REFRAME Orbitrap 1,115 positive + 505 negative (drugs),
GNPS-LIBRARY 216, MassBank 2026.03 176, MoNA dipeptides 168 + 145, Tübingen 38, BOKU 53, CBIO 59, MultiMS2
76, CEMBIO 24, VF-NPL 18, ExpoLib 14 + 14, the UC Davis MoNA sets 35 together, Utrecht 4, TIMS-Bench 0; and
among the flagged sources the synthesis carnitines 780, N-acyl dipeptides 442, Snyder 70 + 75, LIPID MAPS 41,
margheRita 25, MetaboBASE 2. The raw sample had suggested 40% new molecules for MassBank; those were its EI,
GC and MS1 records, which the MS2 and instrument filters remove. CASMI 2022, rated "after mapping", would add
up to 394 more natural products once its scans are matched to the key.

### What the admitted spectra add, observation by observation

`scripts/compare_observations.py` classifies every admitted spectrum against train's spectra of the same
molecule: new molecule; known molecule but new adduct; known adduct but new instrument class (timsTOF,
Orbitrap, QTOF, ion trap, QQQ, unknown); known instrument but new collision energy (5 eV buckets, NCE converted
with train's rule, "unknown" as its own value); or a replicate of conditions train already has. For spectra of
known molecules it also computes the best cosine (0.01 Da bins, top 50 peaks, square-root intensities) against
up to 30 train spectra of the same molecule and adduct. Output: `results/data_audit/observations.json`.

| group | admitted spectra | new molecule | new adduct | new instrument class | new energy | replicate of known conditions |
|---|---|---|---|---|---|---|
| yes | 210,449 | 8,748 (4%) | 10,155 (5%) | 28,150 (13%) | 40,444 (19%) | 122,952 (58%) |
| yes, flagged | 10,546 | 4,110 | 683 | 831 | 2,691 | 2,231 |

| source | group | admitted | new molecule | new adduct | new instrument | new energy | replicate | replicates: median best cosine / share ≥ 0.99 | non-replicates: median best cosine |
|---|---|---|---|---|---|---|---|---|---|
| massbank_2026.03 | yes | 96,870 | 2,431 | 3,135 | 180 | 8,736 | 82,388 | 1.00 / 73% | 0.50 |
| gnps_library | yes | 10,138 | 276 | 243 | 90 | 62 | 9,467 | 1.00 / 69% | 0.86 |
| reframe: positive | yes | 9,620 | 1,325 | 520 | 4,424 | 520 | 2,831 | 0.92 / 1% | 0.87 |
| reframe: negative | yes | 3,678 | 533 | 1,775 | 31 | 757 | 582 | 0.92 / 1% | 0.81 |
| multims2 (CID) | yes | 28,402 | 669 | 1,785 | 18,229 | 3,759 | 3,960 | 0.89 / 9% | 0.79 |
| boku_flavonoids | yes | 7,121 | 2,040 | 272 | 364 | 3,131 | 1,314 | 0.90 / 3% | 0.63 |
| utrecht_endogenous | yes | 2,169 | 54 | 216 | 109 | 832 | 958 | 0.96 / 9% | 0.84 |
| expolib ESI+ / ESI− | yes | 1,983 / 1,682 | 327 / 205 | 262 / 216 | 510 / 909 | 881 / 344 | 3 / 8 | 0.76 / 0%, 0.92 / 12% | 0.83 |
| cbio_inhouse (MS2) | yes | 569 | 87 | 471 | 1 | 5 | 5 | 0.96 / 40% | 0.82 |
| cembio merged | yes | 728 | 35 | 72 | 78 | 380 | 163 | 0.81 / 18% | 0.69 |
| gnps_small: Tübingen | yes | 738 | 88 | 30 | 4 | 3 | 613 | 1.00 / 86% | 0.68 |
| mona: BEH C18 pos / neg | yes | 2,504 / 1,846 | 28 / 17 | 192 / 268 | 1,280 / 1,045 | 4 / 3 | 1,000 / 513 | 0.86 / 0%, 0.90 / 0% | 0.85 / 0.91 |
| mona: HCD natural products | yes | 1,941 | 0 | 23 | 562 | 137 | 1,219 | 0.99 / 47% | 0.99 |
| mona: Alkaloids QE pos / neg | yes | 670 / 130 | 7 / 2 | 11 / 31 | 11 / 2 | 208 / 46 | 433 / 49 | 0.92 / 0%, 0.94 / 2% | 0.44 / 0.70 |
| mona: TOF alkaloids pos / neg | yes | 565 / 147 | 10 / 0 | 34 / 47 | 96 / 53 | 138 / 21 | 287 / 26 | 0.78 / 0%, 0.83 / 0% | 0.62 / 0.79 |
| mona: Dipeptide pos / neg | yes | 519 / 304 | 277 / 159 | 112 / 101 | 124 / 44 | 0 / 0 | 6 / 0 | 0.83 / 17% | 0.70 / 0.26 |
| mona: Vaniya-Fiehn NPL | yes | 37,840 | 178 | 54 | 4 | 20,477 | 17,127 | 1.00 / 80% | 1.00 |
| tims_bench: plant spike-in | yes | 285 | 0 | 285 (adduct not in file; to be inferred) | 0 | 0 | 0 | | |
| gnps_small: N-acyl dipeptides | flagged | 2,087 | 2,087 | 0 | 0 | 0 | 0 | | |
| gnps_small: synthesis carnitines | flagged | 1,559 | 1,339 | 15 | 43 | 0 | 162 | 0.96 / 0% | 0.68 |
| gnps_small: LIPID MAPS (high-res) | flagged | 637 | 68 | 18 | 36 | 405 | 110 | 0.92 / 27% | 0.57 |
| mona: MetaboBASE | flagged | 711 | 3 | 193 | 0 | 1 | 514 | 1.00 / 81% | 1.00 |
| snyder HILIC / RPLC | flagged | 1,951 / 1,504 | 234 / 272 | 93 / 110 | 148 / 194 | 486 / 476 | 990 / 452 | 0.90 / 3%, 0.91 / 4% | 0.69 / 0.65 |
| margherita | flagged | 2,097 | 107 | 254 | 410 | 1,323 | 3 | 0.90 / 0% | 0.82 |

How to read it:

- **Replicates split into two kinds.** Where the replicates' best cosine is 1.00 with most above 0.99
  (MassBank 73%, VF-NPL 80%, GNPS-LIBRARY 69%, MetaboBASE 81%, Tübingen 86%), they are the same acquisitions
  arriving by another route: train's massbank, mona and gnps rows came from these libraries. Those are
  duplicates to drop, roughly 85,000 spectra. Where the replicates sit at 0.89 to 0.96 with almost none above
  0.99 (REFRAME, MultiMS2, BOKU, Snyder, ExpoLib), they are independent remeasurements of conditions train has,
  which is useful: they show how much a spectrum varies between acquisitions.
- **Non-replicates are genuinely different observations.** A new adduct, instrument or energy of a known
  molecule has a median best cosine of 0.5 to 0.9 against train's spectra of that molecule and adduct. The
  REFRAME libraries put a number on cross-instrument distance: Orbitrap spectra of molecules train has on
  timsTOF agree at a median cosine of 0.81 to 0.87, and MultiMS2's ZenoTOF spectra of molecules train has on
  Orbitraps at 0.79. That is the gap a timsTOF query faces against an Orbitrap library.
- **After dropping the duplicates**, the "yes" sources contribute about 125,000 spectra that are new
  observations: 8,748 of new molecules, 10,155 new adducts of known molecules, 28,150 on a new instrument class
  (mostly MultiMS2's QTOF and REFRAME's Orbitrap), 40,444 at new energies (half of them VF-NPL's Q Exactive
  35/45/65 series and MassBank's ladders), and about 38,000 independent replicates.
- The TIMS-Bench spike-in library counts as "new adduct" only because its file has no adduct column; once the
  adduct is inferred from the precursor, its 285 spectra are new timsTOF observations of 39 known molecules.

## 3. What every source needs to become a train row

The same seven conversions recur. They are listed once here and referred to by number below.

1. **Structure normalisation.** Parse the SMILES with RDKit, remove stereochemistry, keep the largest fragment
   (train rows are single fragments; salts such as Snyder's "hydrochloride" entries and GNPS counter-ions must
   go), keep formal charges, write the canonical SMILES, derive InChIKey, `inchikey14` and the formula. Records
   whose SMILES does not parse are dropped; in this audit that is under 1% everywhere.
2. **Adduct normalisation.** Map the source spelling to train's notation and keep the spelling in `adduct_orig`.
   Spellings met: `M+H` (GNPS, no brackets), `[M+H4N]+`, `[M+NH3+H]+`, `[M+FA-H]-`, `M+FA-`, `[M+HCOO]-`,
   `[M+CHO2]-`, `[M+HCOOH-H]-`, `[M+CH3COO]-`, `[M+HAc-H]-`, `[M+H-H2O]+`, `[M-HO]+`, `M+Cl-`, `[M+H]1+`, and
   nonsense such as `[M-H]+`. Dual labels (`[M+CH3COO]-/[M-CH3]-`) and cluster adducts (`[M+CH3COONa-H]-`,
   `[M+NaNO3-H]-`, `[M+NO3]-`, `[M+ACN+H]+`) and in-source products (`[M+O+H]+`, `[M-NH3+H]+`) are dropped,
   because the molecule that produced the spectrum is not the labelled one.
3. **Precursor check.** Predict the precursor m/z from the normalised structure and adduct; keep records
   within 20 ppm (train's own median is 1.5 ppm). This is the single most effective filter: it removes the
   corrupted half of the NIH and drugs-of-abuse libraries and the 6.6% corrupted GNPS-LIBRARY records, and it
   fills `precursor_error_ppm` the way train defines it.
4. **Polarity.** Lower-case `positive`/`negative`; where absent, from the adduct charge sign; the CleaD file
   names cannot be trusted (both signs occur in each file).
5. **Energy.** Keep the raw string and units. Parse: plain numbers with `eV`, `V` or nothing; `30%`,
   `35HCD`, `10(NCE)` and `(nominal)` as NCE; `Ramp 20%-70%` as a stepped list; `[20.0]` lists; `20;50`;
   signed SCIEX values (sign is polarity). Convert NCE to eV with train's rule (NCE × m/z / 500) and leave
   `unknown` where the source has nothing, which is what train does for 325,078 rows.
6. **Peaks.** Sort by m/z, centroid where the point spacing says profile (CleaD, VF-NPL's LTQ subset), apply
   the noise floor and cap decided in `data/README.md`, store intensities divided by the base peak, keep the
   raw base peak, and record the discarded intensity share as a quality flag. Apply identically to the
   competition's test spectra.
7. **Deduplication against train.** Match on `inchikey14`, adduct, instrument class and energy, then on the
   peak list; most MoNA, SUMNER, GNPS-LIBRARY and TIMS-Bench REFRAME spectra are already in train. A different
   instrument or energy of a molecule train has is still new information and is kept.

Two format details that are easy to get wrong: `instrument_type` in train is the source's free text, so the
clean table should carry both the raw string and a small controlled class (timsTOF, Orbitrap, QTOF, ion trap,
FT-ICR, triple quadrupole, unknown); and `collision_energy_ev` is a list, not a scalar, because stepped
energies are common (MassBank "Ramp", enveda "20;50").

## 4. Source by source

### massbank_2026.03 (MassBank release 2026.03, NIST-format MSP + JSON)

*Read:* 50,000 of 139,006 records, every field; the JSON was used only to confirm it carries the per-record
licence and the same fields.

*What is there.* Name, DB# accession, InChIKey (98%), InChI, SMILES (100%), formula, `Precursor_type`,
`PrecursorMZ`, `Ion_mode`, `Instrument_type`, `Instrument`, `Collision_energy`, `Spectrum_type`, SPLASH.
Peak lists are clean (median 14 peaks, 10 real).

*What is not MS/MS.* `Spectrum_type` is `MS2` for 116,978 records, `MS` (MS1) for 21,010, `MS3`/`MS4`/`MSn` for
1,018. Instrument types include `EI-B` 11,810, `GC-EI-TOF` 1,298 and `CI-B` 796 (gas chromatography), and
`LC-ESI-QQ` 9,615, `LC-ESI-QQQ` 1,956, `LC-ESI-Q` 2,738 (unit-resolution instruments whose fragment masses are
integers). All of these parse as if they were LC-MS/MS and have to be excluded by the two fields.

*Labels.* 84% of records carry a canonical adduct; the rest are MS1, `[M]+*` radical cations from EI, or dual
labels like `[M+CH3COO]-/[M-CH3]-` (281). The precursor check passes 92% at 20 ppm; 1.3% are beyond 1,000 ppm.
Energy strings come in at least six shapes: `40`, `10 eV`, `30%`, `Ramp 20%-70% (nominal)`, `10(NCE)`,
`45 V`; 31% of sampled records have a shape the parser could not assign units to.

*Novelty.* In the raw sample 40% of the 10,885 molecules were absent from train, but after keeping only MS2
records from LC instruments with a canonical adduct and a passing precursor check, the full file yields 8,998
molecules of which only 176 are new: the apparent novelty was the EI, GC and MS1 records, which train never
had and which are not MS/MS. Train's `massbank` rows (101,727) come from release 2025.10; the 2026.03 additions
are mostly spectra of molecules train already has (new energies, adducts and instruments), plus a few hundred
new compounds.

*Verdict: yes.* The largest clean addition of spectra, not of molecules. Conversions 1 to 7, with the MS2 and
instrument filters first. Licence is per record (CC BY-SA 4.0 for most); carry it in a column.

### gnps_library (GNPS-LIBRARY, the community-deposit library)

*Read:* all 16,137 records.

*What is there.* `PEPMASS`, `IONMODE`, `SOURCE_INSTRUMENT`, `NAME`, `SMILES`, `INCHI`, `INCHIAUX`,
`LIBRARYQUALITY`, `SPECTRUMID`; no collision energy, no formula. The adduct is not a field: it is the tail of
`NAME` (`... M+H`, `... [M-H]-`), and 96% of names yield one. 24% of records have `N/A` as SMILES and most of
those also lack an InChI, so 76% have a structure.

*Quality.* `LIBRARYQUALITY` is 3 (bronze) for 10,671, 1 (gold) for 5,018, 2 for 448. The precursor check passes
84%; 6.6% are beyond 1,000 ppm, which is the known rate of mislabelled deposits in GNPS. 15% of spectra have
more than 500 peaks (noise tail, as in train's gnps rows). Instruments: qTof 7,000, Orbitrap 6,900, ion trap
376, FT-ICR 175.

*Novelty.* 95% of the 5,481 molecules are in train (train's gnps rows are this library at the organisers'
snapshot). The 5% new are recent deposits, roughly 280 molecules.

*Verdict: yes, flagged.* Require a structure, pass the precursor check, carry `LIBRARYQUALITY` as a column and
prefer 1 and 2 for anything that trains a model; deduplicate against train by key, adduct and peak list so only
the deposits after the snapshot are added.

### gnps_small_libraries (seven GNPS2 libraries)

*Read:* all records of each.

- **N-ACYL-DIPEPTIDES** (2,087 spectra, 442 molecules, all new). Complete GNPS2 metadata: SMILES, InChI,
  InChIKey, formula, `ADDUCT`, `COLLISION_ENERGY` 48.3 (NCE, the units field says nothing), HCD, Orbitrap
  Exploris 120, precursor check 100%. Many names start with "[2 Conflicting Annotations, See Library]":
  the library was made by multiplex synthesis and positional isomers (Ala-Glu versus Glu-Ala) could not all be
  separated. *Yes, flagged* with an isomer-ambiguity column; the flag matters because the metric key cannot
  tell the isomers apart either.
- **GNPS-SYNTHESIS-CARNITINES** (1,559 spectra, 808 molecules, 97% new). Orbitrap, precursor check 100% on the
  489 records with a neutral SMILES; the others are zwitterionic carnitine SMILES whose neutral mass needs a
  convention. No energy. *Yes, flagged*: synthetic acyl-carnitine conjugates measured as reaction mixtures,
  with "known isomers" and "isobaric peaks" counts in the name.
- **GNPS-LIPID-MAPS-STANDARDS-SPECTRA-DB** (1,627 spectra, 405 molecules, 44% new). 831 spectra are from an
  `ESI-QQQ` and 74% pass the precursor check overall; the Orbitrap and FT half (777) is reference grade. 19
  records are labelled `[M.]+` and 15 `[M-H]+`, which is impossible. Names such as
  "(+/-)11,12-EpETrE-d11" are deuterated standards; their SMILES is the unlabelled lipid, so the precursor is
  11 Da off and they must be dropped. *Yes, flagged*: high-resolution subset only.
- **TUEBINGEN-NATURAL-PRODUCT-COLLECTION** (980 spectra, 340 molecules, 12% new). Orbitrap, SMILES 94%,
  adducts spelled `M+Cl-` and `M+FA-` (166 records) that the normaliser must map, precursor check 96%. *Yes.*
- **GNPS-NIH-SMALLMOLECULEPHARMACOLOGICALLYACTIVE** (1,460 spectra). qTof, SMILES 100%, but only 50% pass the
  precursor check and 45% are beyond 1,000 ppm: the precursor, the adduct or the structure is wrong in half
  the records, and 81% of spectra have more than 500 points (median 1,946; 59 real). *No.* Nothing in the
  file lets us tell the good half from the bad except the precursor check, and what survives is noise-dominated.
- **DRUGS-OF-ABUSE-LIBRARY** (480 spectra). Precursor check passes 23%, 46% beyond 1,000 ppm. *No.*
- **SUMNER** (904 spectra, 242 molecules, 1% new). Bruker impact HD, negative mode, names ending in "(PUT)"
  for putative identifications, precursor check 64%, CC BY-NC-SA, and already in train. *No.*

### gnps_reframe_orbitrap (REFRAME-POSITIVE and NEGATIVE libraries)

*Read:* all 13,298 records. Complete GNPS metadata with SMILES and InChI, canonical adducts (`[M+H]+` 8,261,
`[M+Na]+` 1,008, `[M+NH4]+` 350; `[M-H]-` 3,678), LC-ESI-Orbitrap, no energy. Precursor check passes 100%;
peaks clean. 84 to 85% of molecules are in train, where the same plates were measured on Enveda's timsTOF (the
gnps "ToF" rows), so the new molecules are about 1,100 positive and 500 negative, with overlap, and every record
is a cross-instrument pair for a molecule the test instrument has seen. *Verdict: yes*, conversions 1 to 7,
energy left unknown.

### multims2 (MultiMS2, Zamboni lab)

*Read:* all 43,728 records. The most complete metadata of any source: SMILES, InChI, InChIKey, formula,
`ADDUCT`, `PRECURSOR_MZ`, `COLLISION_ENERGY` as `[20.0]`, `FRAGMENTATION_METHOD` CID 35,673 / EAD 8,055,
`INSTRUMENT_TYPE` qTof (ZenoTOF 7600), quality fields (`PRECURSOR_PURITY`, `QUALITY_CHIMERIC`,
`QUALITY_EXPLAINED_INTENSITY`). Precursor check passes 99.99%. 19% of adducts are in-source products
(`[M+O+H]+` 929, `[M-NH3+H]+` 638, `[M+O-H]-` 452, `[M+O+H-H2O]+` 403) that must be dropped: the spectrum is of
an oxidised or deaminated species, not of the labelled molecule. 96% of the 2,899 molecules are in train (the
MSMLS commercial standard set). Median 17 peaks in this audit's parse. *Verdict: yes*: CID, canonical adducts,
with the quality fields carried along. Its value is the 20/40/60 eV ladder on a beam-type QTOF, the closest
physics to the test instrument among the new sources.

### boku_flavonoids

*Read:* all 7,787 records. RMassBank-style MGF with every field: SMILES, InChI, InChIKey, formula,
`ADDUCT`, `PEPMASS`, `COLLISION_ENERGY` "10 eV (absolute)" (10 to 90 eV), `FRAGMENTATION_METHOD` HCD 5,254 /
CID 2,533, `INSTRUMENT` Orbitrap IQ-X (ITFT) and Q Exactive HF, `IONMODE` as `+`/`-`, `CENTROIDED: TRUE`.
Adducts 98% canonical (also `[2M+Na]+`, `[M-CO2-H]-` in-source losses to drop). Precursor check 100%. 239
molecules, 22% new (53 flavonoids and prenylated flavonoids). *Verdict: yes.* The CID spectra are ion-trap CID
on the IQ-X, which fragments differently from beam CID; keep them with an activation tag.

### utrecht_endogenous

*Read:* all 2,324 records. Complete (SMILES, InChI, InChIKey, formula, adduct, HCD, Orbitrap), one energy
(`30.0`, NCE on a Q Exactive, units not stated in the file). 99 molecules, 95% in train. *Verdict: yes*; adds
five molecules and one more energy for common metabolites.

### expolib (ExpoLib 1.0)

*Read:* all 4,096 MSP records; the JSON twin was read for the first record. SMILES, InChI, InChIKey, formula,
`Precursor_type`, `Collision_energy` `[40.0]` (20 to 70 V, a SCIEX ladder), `Method: HCD` (a Thermo term on a
SCIEX ZenoTOF; it is beam CID), `Ion_mode`. The MSP has no instrument field; the JSON says ZenoTOF 7600 / qTof.
Precursor check 100%, peaks clean (median 7). 227 molecules, 12 to 13% new; toxicants and drugs, not
natural products. *Verdict: yes*, instrument taken from the JSON, activation corrected to CID.

### cbio_inhouse (CBIO Standards, Bruker maXis HD)

*Read:* all 1,815 records. 956 are `Spectrum_type: MS1` and 859 `MS2`; only the MS2 records have a precursor.
No SMILES; InChI for 13% and InChIKey for 69% of records, so structures come from the InChI where present and
from an InChIKey lookup otherwise. No adduct field (`[M+H]+`/`[M-H]-` in 19 records); it has to be inferred
from precursor minus the exact mass. Energy present for the MS2 records (7 to 20 and up, units not stated;
Bruker eV). 372 compounds, 16% new (Pseudomonas quinolones and rhamnolipids). *Verdict: yes* for the MS2 half,
after conversions 1 to 7 with the adduct inferred.

### cembio_oxylipins

*Read:* all four MGFs (882 merged = 494 LIPID MAPS filtered + 75 single standards + 313 mixture spectra).
SMILES and InChI, `ADDUCT`, `PEPMASS`, `COLLISION_ENERGY` 20 (Agilent 6546 QTOF, eV) or NCE for the LIPID MAPS
part, `INSTRUMENT` strings. 142 records carry cluster adducts (`[M+CH3COONa-H]-` 68, `[M+NaNO3-H]-` 51,
`[M+NO3]-` 23) to drop; `[M+Cl]-` 52 and `[M-H2O-H]-` 29 are the useful rare test adducts. Precursor check
99%. 207 molecules, 13% new. The mixture file has a 7% noise tail. *Verdict: yes*, from `merged_library.mgf`
only, dropping cluster adducts and the records the authors flag as chimeric.

### mona_natural_products (MoNA exports)

*Read:* every record of each MSP export (VF-NPL: 19,593 of 44,936). The MSP carries Name, DB#, InChIKey,
`Precursor_type`, `PrecursorMZ`, `Ion_mode`, formula and a Comments field from which SMILES is recovered
(`"computed SMILES=..."`, present for 100%). `Instrument_type` and `Collision_energy` are present only in
VF-NPL and MetaboBASE; for the UC Davis sets the instrument is known only from the export's name (TOF = Agilent
6530 QTOF, QE = Q Exactive, PFP = EAD, UVPD).

- **BEH C18 Natural Products pos (2,509) / neg (1,851), HCD natural product library (1,947), Alkaloids QE pos
  (674) / neg (132), TOF alkaloids pos (565) / neg (150).** Precursor check 99 to 100%. Adducts are canonical
  and include `[M+Cl]-` (316 + 35 + 22), `[M+NH4]+` (163 + 226), `[M+C2H4O2-H]-` (216), `[M-H2O-H]-` (35 + 63),
  `[M]+` (157 + 89 + 48). 98 to 100% of molecules are in train (the catalogue's earlier estimate that the
  spectra themselves are mostly absent from train still holds and is what makes them worth adding). TOF
  alkaloids pos has 25% of spectra above 500 points and BEH C18 pos 6%: noise, not profile. *Yes*, energy
  unknown, instrument from the export name.
- **Dipeptide pos (521) / neg (315).** 584 molecules, 55% new; instrument and energy unknown. *Yes.*
- **MetaboBASE (1,254).** Bruker impact HD plant natural products; 388 records have no `Spectrum_type: MS2`,
  only 69% have a precursor and 53% an adduct (all `[M-H]-`); energy for 80%; precursor check 77%; 98% of
  molecules in train; CC BY-NC-SA (allowed by the host). *Yes, flagged*, MS2 records with precursor and adduct
  only.
- **PFP NP library (3,524, EAD) and UVPD library (1,223).** Complete and consistent (precursor check 100%),
  but electron activation and photodissociation. *No* under the agreed rule; keep tagged.
- **Vaniya-Fiehn Natural Products Library (44,936).** Three sub-libraries by `DB#` prefix: QTOF (9,997,
  `10 V`/`20 V`/`40 V`), Q Exactive (28,260, `35HCD`/`45HCD`/`65HCD`, i.e. NCE), LTQ (6,679, ion trap; about
  7% of records are profile traces). Adducts: `[M-H]-` 5,167, `[M+H]+` 5,165, `[M+Na]+` 4,217, `[M+NH4]+`
  2,888, `[M+K]+` 1,917, `[M+Cl]-` 132, `[M+FA-H]-` 107 in the sample: the only large grid of sodium,
  potassium and ammonium adducts of natural products anywhere in `data/`. Precursor check 99.7%. 19% of spectra
  exceed 500 points. 98% of the 1,975 molecules are in train. *Yes*: parse both energy spellings, tag or drop
  the LTQ subset, run the peak cleaning; the gain is adduct and energy coverage, not molecules.

### clead ("MSP spectral kit", H. Tsugawa, Zenodo 17852375)

*Read:* 31,457 of 50,686 records (the first 200 MB of each member).

*What is there.* `Name`, `MW` (monoisotopic), `CAS` (empty), `Formula`, `PrecursorMZ`, `Collision_energy`,
empty `Comments`, and peaks. No structure, no polarity, no adduct, no instrument, no spectrum type.

*What the file names claim and the data say.* The members are "Pos CID", "Neg CID", "Pos EAD", "Neg EAD", but in
the "Pos CID" sample precursor − MW is +1.007 Da for 490 records and −1.007 Da for 372, and the "Neg CID"
sample has 439 at −1.007 and 398 at +1.007: each file mixes both polarities, and the energy sign
(`-40`, `-30`, `-12`, `-10`, `10`, `12`, `30`, `40`) is the reliable polarity indicator, as is the sign of
precursor − MW. For 86% of records that difference is exactly a proton; for the remaining 14% it is an
arbitrary value (−463, −405, +68, +114 Da), which means the `MW` line and the spectrum do not belong to the
same compound, and those records must be dropped.

*Structures.* A PubChem name lookup on 30 random names resolved all 30 with the file's formula agreeing in all
30, so name mapping will work for most of the library. All 30 resolved structures are already in train, so the
library adds few molecules; its value would be ZenoTOF CID ladders (10/12/30/40 eV) of natural-product and
traditional-medicine standards.

*Peaks.* Near-profile: median 456 to 504 points with 36 real peaks, 47 to 50% above 500 points; the point
spacing is 0.01 to 0.05 Da. Centroiding is required, not optional.

*Verdict: after mapping.* Names → structures (conversion 1 afterwards), polarity and adduct from the mass
difference and energy sign, drop the inconsistent 14%, centroid, exclude the two EAD files. Low priority
because the novelty looks small.

### casmi2022 (MassFormer's copy of the CASMI 2022 challenge data)

*Read:* 50,000 of 82,922 MS2 records from the 132 per-run MSPs, and the full answer key.

*What is there.* The MSPs are every DDA MS2 scan of every run (`Name: A_M14_posPFP_01.64.64.1`,
`Precursor_type: Unknown`, `PRECURSORMZ`, `RETENTIONTIME`, scan number), with polarity only in the file name
(`posPFP`/`negPFP`). No structure, adduct, energy or instrument in the spectra. The answer key
(`all_meta_results.csv`, 500 rows, 250 priority + 250 bonus) has `File`, `RT [min]`, `Precursor m/z`,
`Adduct` (`[M+H]+` 177, `[M-H]-` 108, `[M+NH4]+` 67, `[M+FA-H]-` 67, `[M+Na]+` 60, `[M+Cl]-` 21), InChIKey
and SMILES for every compound, formula and monoisotopic mass. 497 distinct molecules, 394 absent from train.

*What blocks it.* The 500 labelled compounds have to be found among 82,922 scans: match on file, precursor m/z
within 10 ppm and retention time within a window, then keep the scans in the chromatographic peak. The
collision energy and the instrument are not in this copy and must come from the CASMI 2022 documentation
(the original Google Drive files; see `other_data.md`).

*Verdict: after mapping.* High value per molecule: natural-product standards from the same vendor family as
much of the test's chemistry, on exactly the test's adduct types including `[M+Cl]-` and formate.

### casmi2017

Only `CASMI-solutions.csv` (243 rows: challenge, InChIKey, SMILES, PubChem CID) is on disk; no spectra were
downloaded. *Verdict: no* as it stands; 21 of 170 molecules would be new if the per-challenge spectra were fetched.

### massbank_human (Shin-MassBank SIRIUS inputs, 76 zips)

*Read:* 1,682 of 353,432 `.ms` files (three zips, evenly sampled) plus 46 corresponding MassBank-Human records
fetched from GitHub.

*What is there.* Each `.ms` file has `>compound` (an accession), `>ionization` (the adduct, 28% canonical; the
rest are `[M+ACN+H]+`, `[M+2ACN+H]+` and escaped spellings), `>parentmass`, an MS1 block and an MS2 block with
intensities scaled to 999. No structure, formula, energy or instrument.

*What the GitHub records add, and what they hide.* The records (CC BY-NC-SA) carry `RECORD_TITLE` with a
confidence level, `AC$INSTRUMENT_TYPE` LC-ESI-QFT, energy `10-35,ramp`, and `CH$SMILES`. In a 40-record sample
the levels were L5 (m/z only) 28, L4 (formula only) 6, L3 (class or candidates) 5, L2 (probable structure) 1.
Every "Uncharacterized" record at L3 to L5 carries the same placeholder SMILES, a C39H42O2 polyalkyne that has
nothing to do with the spectrum. A parser that reads `CH$SMILES` would attach that structure to hundreds of
thousands of spectra. Only L2 records, about 2.5% of the library, name a specific compound.

*Verdict: no* for the reference library. See section 6 for the weak-label note.

### luebeck_ms2 (mzVault SQLite)

*Read:* all 4,160 spectra and 506 compounds. Spectra: precursor, neutral mass, `CollisionEnergy` (10, 30, 50,
75, 100 and stepped `10,50,100`), polarity, HCD, Q Exactive, thresholded peaks (median 6), empty
`PrecursorIonType`; the adduct inferred from precursor − neutral mass is `[M-H]-` 2,268, `[M+H]+` 1,780,
water losses 22. Compounds: name, formula, CAS for 251, HMDB id for 461, no SMILES or InChIKey. A PubChem
lookup on 30 names resolved 29, with the formula agreeing for 25 (names like "Retinoate" resolve to the acid);
the HMDB ids are the safer key. All 12 resolved structures checked are in train. *Verdict: after mapping*, low
priority: common metabolites train has, with energy ladders as the only gain.

### plant_metabolite_library (mzVault SQLite)

*Read:* all 1,897 spectra and 506 compounds. Like Lübeck in structure and fields (Q Exactive, Q Exactive Plus
and HF; HCD; NCE 10 to 70; `CurationType` "Thresholded, Recalibrated"). 433 compounds carry an InChIKey, but in
an old 25-character form (`DSLZVSRJTYRBFB-DUHBMQHGBT`); the first block is intact, and 409 of 433 are in train.
Adduct inference from precursor − neutral mass succeeds for 71% (`[M+H]+` 664, `[M-H]-` 647, `[M]+` 31); the
other 29% have an unexplained offset and should be dropped or examined. *Verdict: after mapping* (first block →
structure through PubChem), low priority: about 24 new molecules.

### snyder_ms2 (metid databases, HILIC and RPLC)

*Read:* all 3,725 spectra. Compound table with SMILES and InChIKey for 96%, formula for about half, HMDB and
KEGG ids; spectra per polarity, compound and NCE (25/35 HILIC, 25/50 RPLC); the package metadata says Q
Exactive Plus. The adduct is implicit (`[M+H]+` from `mz.pos`, `[M-H]-` from `mz.neg`). Precursor check passes
96%, with 3.5% beyond 1,000 ppm: names such as "5-methylcytosine hydrochloride" have salt SMILES, so conversion
1's largest-fragment step is required. 463 and 423 molecules, 81 to 83% in train. The data licence is not
stated (the package is GPL-3). *Verdict: yes, flagged* for the licence; about 150 new molecules.

### margherita

*Read:* all 2,131 entries, joined to the 1,841-row precursor table by compound name (the two tables use
different id spaces, `M1…` and `L1…`). SMILES for 100% after the join, adduct and polarity for 90% (by matching
the entry's precursor to the POS or NEG column), energy 10 to 45 with negative values for negative mode and no
units, no instrument (SWATH-derived, probably a TripleTOF), 25% of spectra above 500 points. Precursor check
99%. 576 molecules, 95% in train. GPL-3 on the package; the data licence is unclear. *Verdict: yes, flagged*,
but with 29 new molecules, an unknown instrument and a questionable licence it is not worth the effort now.

### tims_bench

*Read:* both library parquet files in full and two of the 27 study MGFs.

- **plant_spikein_lib.pq** (290 spectra, 39 natural products, timsTOF): `normalized_mzs` and
  `normalized_intensities` stored as JSON strings, `precursor_mz`, `inchikey_2d` (with stereo, despite the name),
  `metabolite_name`; no adduct, polarity or energy. SMILES for 50% of molecules come from the zip's
  `inchikey_smiles_map.json`; the rest need a name lookup. Adduct and polarity follow from precursor minus the
  exact mass, with a rule: assign only when exactly one adduct of the table lies within 10 ppm. On the 258
  spectra with a verified structure (36 of 39 molecules; the cache plus PubChem by name with the InChIKey
  block checked), 123 match one adduct (median 1.7 ppm, maximum 7.4, never two), and 135 match none: their
  precursor-minus-mass offsets are −1.09 and −1.04 Da (deprotonated ions recorded 30 to 80 mDa off), −171.08
  and −189.09 (in-source fragments of withaferin A) and scattered values, so `precursor_mz` here is a
  feature-finder value, not a calibrated precursor. With deliberately wrong structures the same test matches
  by chance 0.5% of the time, which is the inference's false-assignment rate. All 39 molecules are in train,
  but per the catalogue only 4 have timsTOF spectra there, so the 123 assignable spectra are the only
  test-instrument spectra of known natural products outside train. *Verdict: yes, flagged*: the 123 unique
  matches only, the rest unlabelled; also the natural validation set for instrument transfer.
- **reframe_spikein_lib.pq** (7,219 spectra, 5,356 molecules, all in train): the same spectra as train's gnps
  "ToF" REFRAME rows. *No* (duplicate).
- **Study MGFs** (MZmine feature spectra, merged across samples, CCS and energy in the header, 12 to 13% with an
  ion-identity adduct): no structures. *No* as training data; keep as unlabelled timsTOF spectra.
- `all_sorted_library_spectra.parquet` (2.3 GB) contains NIST23-derived spectra and was not opened.

### enveda180_public, coconut, competition

The Enveda-180 filtered parquet has 1,175,202 rows of metadata and no peak lists; its spectra are train's
enveda-180 rows. COCONUT is 738,794 structures without spectra. Neither is a spectral source. `competition/`
is the gold standard itself.

## 5. Issues that block or distort a conversion

1. **No structures in the file**: CleaD (names only), Lübeck (names, HMDB ids), MassBank Human (accessions),
   CASMI 2022 spectra (the key is separate), half of TIMS-Bench's plant library, CBIO (InChI for 13%).
   Name lookups work for CleaD and Lübeck (30/30 and 29/30 resolved) but formula agreement must be checked.
2. **Placeholder structures**: MassBank-Human records put one dummy SMILES on every uncharacterised record.
3. **Structure and precursor disagree**: NIH pharmacologically active (45% beyond 1,000 ppm), drugs of abuse
   (46%), SUMNER (20%), the QQQ half of LIPID MAPS, Snyder's salts (3.5%), GNPS-LIBRARY (6.6%). Only the
   precursor check catches these; the files give no warning.
4. **Not MS/MS, or not collisional**: MassBank's 21,010 MS1 and 14,000 GC records, CBIO's 956 MS1 records,
   MetaboBASE's 388, the EAD files of CleaD and MultiMS2, MoNA's PFP and UVPD sets.
5. **Wrong or missing polarity**: CleaD's file names; MoNA's UC Davis sets and CASMI carry it only indirectly.
6. **Adduct labels that are not the molecule**: in-source products in MultiMS2 (19%), cluster adducts in
   CEMBIO (142), dual labels in MassBank (281), `[M+ACN+H]+` in MassBank Human; and deuterated standards in
   LIPID MAPS whose SMILES is the unlabelled compound.
7. **Energy strings without units**: Utrecht (NCE), N-acyl dipeptides (NCE), ExpoLib (V), MultiMS2 (eV lists),
   CleaD (signed eV), VF-NPL (`35HCD`), MassBank (six shapes). Each needs a per-source rule, not a generic parser.
8. **Profile or unthresholded peaks**: CleaD (all), VF-NPL's LTQ subset, TOF alkaloids pos, margheRita,
   GNPS-LIBRARY's tail, the NIH library.
9. **Licences**: SUMNER and MetaboBASE CC BY-NC-SA (allowed by the host), Snyder and MoNA unspecified,
   margheRita GPL-3 on the package, MassBank per record. Carry the licence as a column.
10. **Duplicates of train**: TIMS-Bench REFRAME (100%), most MoNA sets (98 to 100% of molecules), SUMNER,
    GNPS-LIBRARY (95%). Deduplication by key, adduct, instrument class, energy and peak list is mandatory
    before any count of "new spectra" is believed.

## 6. Weak labels to keep in mind for later

Not reference grade, but worth remembering once a model exists that can use noisy supervision:

- **MassBank Human**: the L2 records (about 2.5% of 353,432, roughly 9,000 spectra) name a probable compound
  and could be recovered from the GitHub records by accession; L3 records give a compound class; L4 a
  formula. The spectra are averaged across files, intensities scaled to 999, Q Exactive-type instruments,
  human serum and urine chemistry that train largely covers already.
- **N-acyl dipeptides and synthesis carnitines**: real spectra of synthesised standards whose isomers were not
  all separated; the structure is right up to isomer order.
- **GNPS-LIBRARY quality 3** (10,671 spectra): community deposits of varying care; the precursor check removes
  the worst.
- **TIMS-Bench study MGFs**: 27 files of unannotated timsTOF feature spectra with collision energy and CCS,
  the only large body of test-instrument spectra for self-supervised or instrument-adaptation work.

## 7. Suggested order of ingestion

1. MassBank 2026.03 (largest clean source of spectra; 176 new molecules) and the REFRAME Orbitrap libraries
   (1,620 new drugs, cross-instrument pairs for molecules train has on timsTOF).
2. CASMI 2022 after scan matching (394 new natural products on the test adducts).
3. GNPS-LIBRARY's post-snapshot deposits (216 new molecules, recent natural-product deposits).
4. MultiMS2 CID, BOKU, VF-NPL (energy ladders and the Na, K, NH4 adduct grid on a beam-type QTOF and Orbitraps).
5. The small clean sets: N-acyl dipeptides and carnitines (flagged), Tübingen, CEMBIO, ExpoLib, Utrecht, CBIO,
   the UC Davis and dipeptide MoNA sets, TIMS-Bench's plant library.
6. Only if time allows, the name-mapping sets: CleaD, Lübeck, the plant library, Snyder, margheRita.

## Structure databases added 27 October 2026 (outside this audit's scope)

`pubchem_extras/`, `pubchem_links/`, `pubchemlite/`, `chebi/` and `norman_susdat/` hold structures and
annotations, not spectra, so none of the checks above apply to them: they can never become rows of a table in
train's shape. They feed the candidate pool (`pool/`), and what each one adds, measured as coverage of test-like
molecules and as the crowding of a 5 ppm mass window, is in `results/pool/README.md`. Their provenance is in the
`SOURCE.md` of each directory, their layouts in `data/README.md`'s notes.
