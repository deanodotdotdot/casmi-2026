# Handoff: cleaning the raw sources and building the combined training set

> Historical session record. Current policy is [POLICY.md](../../POLICY.md); instructions and authorization below belong to the original session.

For the agent who will (1) write a cleaning script per source rated "yes" in `data/DATA_AUDIT.md` and
(2) combine the cleaned sources with the competition data into one dataset for training. Written 25 October
2026 after the data audit. Read `README.md`, `data/README.md` and `data/DATA_AUDIT.md` first; this page
tells you what has been decided, what is known about each source, and what "done" means.

## 1. Context in five sentences

The task is the Kaggle competition Enveda CASMI 2026: identify a molecule's 2D structure from its tandem mass
spectra, scored by MRR@25 on a molecule key (parse SMILES, drop stereo, RDKit canonical tautomer, InChIKey
first block, RDKit 2026.03.3). The hidden test is about 1,500 timsTOF spectra of about 400 natural-product-like
molecules in three novelty classes. The organisers' `train.parquet` (2,539,608 spectra from 11 public
libraries) is the gold-standard format and the reference library; 22 further public sources were downloaded
to `data/` and audited. The audit found they add about 2,188 new molecules and roughly 125,000 genuinely new
observations (new adducts, instruments, energies) of molecules train already has, plus about 85,000 exact
duplicates of train rows that must be removed. Your job is to turn the admitted sources into rows of the
train schema and merge them with train into one clean, deduplicated table.

## 2. Rules that do not change

- `data/` is raw and read-only. Never write into it, never execute, import or unpickle anything from it;
  read files with parsers (`scripts/audit_raw.py` already has readers for every format). Write outputs under
  `build/clean/` (gitignored) and small summaries under `results/clean/` (tracked).
- Molecule identity is the scorer's key (`README.md`, "Molecule identity"). Never use a source's own
  InChIKey as identity without recomputing it from the normalised structure; sources disagree with each other
  and with train for about 1.6% of molecules.
- Reference grade only: experimental MS/MS of one known structure, collisional activation (CID or HCD),
  precursor m/z within 20 ppm of the structure plus adduct. EAD and UVPD spectra are excluded (keep them
  tagged in a separate file if you like, never in the training table). Weakly labelled sets are excluded.
- Every number you report comes from a script you commit. Commits by an agent end with
  `Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>`. Never push unless asked.
- Python: `uv sync` creates `.venv`; use `.venv/bin/python`. RDKit stays pinned at 2026.3.3. The R-format
  sources need `uv run --with rdata --no-sync python -I ...`.

## 3. The target schema

Exactly train's columns, types and conventions, measured on the file (`data/DATA_AUDIT.md`, section 1):

| column | type | value |
|---|---|---|
| `ingest_lib` | string | source name: keep train's 11 values for train rows; use the `data/` directory name (plus a sub-library suffix where a directory holds several, e.g. `mona_natural_products:VF-NPL-QTOF`) for new rows |
| `normalized_smiles` | string | RDKit canonical SMILES after: largest fragment, stereochemistry removed, formal charges kept |
| `inchikey`, `inchikey14` | string | InChIKey of `normalized_smiles` (second block `UHFFFAOYSA`) and its first 14 characters |
| `molecular_formula` | string | RDKit `CalcMolFormula` of the normalised structure |
| `ionization_mode` | string | `positive` or `negative`, lower case, consistent with the adduct's charge sign |
| `instrument_type` | string | the source's instrument string, as train does (free text) |
| `adduct` | string | canonical notation (the 20-entry table in `scripts/audit_raw.py` `ADDUCTS`; train's full vocabulary is the `adduct` column of train) |
| `adduct_orig` | string | the source's spelling |
| `precursor_mz` | double | as measured |
| `precursor_error_ppm` | double | (measured − predicted) / predicted × 10⁶, predicted from the structure and adduct |
| `ms2_mzs` | list<double> | ascending |
| `ms2_normalized_intensities` | list<double> | divided by the base peak; maximum exactly 1.0 |
| `num_peaks` | int64 | length of the lists |
| `base_peak_intensity` | double | raw base-peak height; null when the source gives relative intensities only |
| `collision_energy_ev` | list<double> or null | one value, or several for stepped energies; null when unknown |
| `collision_energy_orig`, `collision_energy_orig_units` | string | raw string and `eV` / `NCE` / `V` / `unknown`; NCE converts as eV = NCE × precursor m/z / 500 |

Add these columns to the combined table (train rows get them too, filled where possible):

| column | purpose |
|---|---|
| `source_id` | the source's own identifier (accession, SPECTRUMID, DB#, row number) |
| `licence` | per row (`CC0`, `CC BY 4.0`, `CC BY-SA 4.0`, `CC BY-NC-SA 4.0`, `unspecified`, ...) |
| `instrument_class` | `timsTOF`, `Orbitrap`, `QTOF`, `ion trap`, `FT-ICR`, `QQQ`, `unknown`; the mapping in `scripts/compare_observations.py` `instrument_class` is a start, extend it from train's vocabulary |
| `activation` | `CID`, `HCD`, `unknown` (ion-trap CID, as in BOKU's IQ-X spectra, is `CID` with `instrument_class = ion trap` or a separate flag) |
| `peak_quality` | share of total intensity discarded by the peak cleaning, and the original point count |
| `label_flags` | free text for caveats: `isomers_unresolved` (N-acyl dipeptides, carnitines), `putative`, `salt_desalted`, `merged_scans` |
| `observation_key` | hash of (`inchikey14`, `adduct`, `instrument_class`, `collision_energy_ev` bucketed to 5 eV, peak fingerprint); unique in the final table |

Train's own rows also need: the peak cleaning (7.5% of train rows have more than 500 points), the recomputed
`inchikey14` (1.58% change), and `instrument_class`. Treat train as one more source that runs through the same
code path, so the combined table is uniform.

## 4. The seven conversions

Implement each once, as a function, and apply the same code to every source and to train
(`data/DATA_AUDIT.md`, section 3, has the full detail):

1. **Structure**: parse, largest fragment, remove stereo, canonical SMILES, InChIKey, formula. Drop on parse
   failure (under 1% everywhere).
2. **Adduct**: normalise spellings (`M+H`, `[M+H4N]+`, `[M+FA-H]-`, `[M+HCOO]-`, `[M+CH3COO]-`, `[M+H-H2O]+`,
   `M+Cl-`, `[M+NH3+H]+`, ...); drop dual labels, cluster adducts, in-source products, impossible labels.
   `scripts/audit_raw.py` `norm_adduct` and `SYNONYMS` are the starting point; extend them and log every
   spelling that fails to map, per source.
3. **Precursor check**: predict from structure + adduct; keep within 20 ppm; store the ppm.
4. **Polarity**: from the adduct's charge sign; cross-check against the source's field and report conflicts.
5. **Energy**: per-source parsing rules (section 6); store raw string, units, and the eV list.
6. **Peaks**: sort; centroid where the point spacing says profile (merge points closer than the instrument
   resolution); drop peaks below the relative floor; cap the count; normalise to the base peak; record the
   discarded share. The floor and cap are yours to choose; the first pipeline used 0.1% of the base peak and
   200 peaks. Whatever you choose must be applied to the competition's test spectra at inference time too.
7. **Deduplication**: see section 7.

## 5. The sources in scope

Verdicts and counts are from `data/DATA_AUDIT.md` (sections 2 and 4) and
`results/data_audit/observations.json`. "Admitted" is the number of spectra that passed the audit's filters;
"duplicates" is the share of replicates with cosine ≥ 0.99 to a train spectrum of the same molecule and adduct.

### Required ("yes")

| source (directory and file) | format, reader | admitted spectra | exact duplicates of train | what to do beyond the seven conversions |
|---|---|---|---|---|
| `massbank_2026.03/MassBank_NISTformat.msp` | MSP, `parse_msp` | 96,870 | about 73% of 82,388 replicates | keep `Spectrum_type: MS2`; drop instrument types matching EI, CI, GC, QQ, QQQ, single Q, IT; energy strings `40`, `10 eV`, `30%`, `Ramp 20%-70% (nominal)`, `10(NCE)`, `45 V`; licence from the JSON twin per accession |
| `gnps_library/GNPS-LIBRARY.mgf` | MGF, `parse_mgf` | 10,138 | about 69% of 9,467 replicates | SMILES `N/A` means no structure; adduct is the tail of `NAME`; carry `LIBRARYQUALITY`; no energy |
| `gnps_reframe_orbitrap/*.mgf` | MGF | 13,298 | few | no energy; `instrument_type` LC-ESI-Orbitrap |
| `gnps_small_libraries/TUEBINGEN-NATURAL-PRODUCT-COLLECTION.mgf` | MGF | 738 | about 86% of 613 | adducts `M+Cl-`, `M+FA-` |
| `multims2/multims2_spectra.mgf` | MGF | 28,402 CID | about 9% of 3,960 | keep `FRAGMENTATION_METHOD=CID`; drop in-source adducts; energy `[20.0]` lists in eV; keep the quality fields |
| `boku_flavonoids/in-house_MSMS_library.mgf` | MGF with `KEY: value` | 7,121 | about 3% of 1,314 | energy `10 eV (absolute)`; `FRAGMENTATION_METHOD` CID means ion-trap CID on the IQ-X: tag it |
| `utrecht_endogenous/*.mgf` | MGF | 2,169 | about 9% of 958 | energy `30.0` is NCE |
| `expolib/ExpoLib1.0_ESI+.msp`, `ESI-.msp` | MSP | 3,665 | none | instrument from the JSON twin (SCIEX ZenoTOF 7600); `Method: HCD` is really CID; energy `[40.0]` in V |
| `cbio_inhouse/CBIO_Standards.msp` | MSP | 569 | about 40% of 5 | `Spectrum_type: MS2` only; structure from `InChI` (13%) or an InChIKey lookup (69%); adduct by unique match within 10 ppm |
| `cembio_oxylipins/MSMS_libraries.zip::merged_library.mgf` | MGF in zip | 728 | about 18% of 163 | drop cluster adducts; drop chimeric-flagged records; the other MGFs in the zip are subsets of this one |
| `mona_natural_products/*-msp.zip` (BEH C18 pos/neg, HCD NP, Alkaloids QE, TOF alkaloids, Dipeptide pos/neg, Vaniya-Fiehn) | MSP in zip | 46,466 | VF-NPL about 80% of 17,127; HCD NP 47%; others low | SMILES from `Comments` (`"computed SMILES=..."`); instrument from the export name where the MSP lacks it; VF-NPL energies `10 V` (QTOF) and `35HCD` (NCE, Q Exactive); tag or drop VF-NPL's LTQ subset (`DB#` prefix); TOF alkaloids pos is noisy |
| `tims_bench/data_clean_2026-06-23.zip::data_clean_tmp/library_spectra/plant_spikein_lib.pq` | parquet in zip, peak lists as JSON strings | 123 assignable of 290 | none | structures: `cache/inchikey_smiles_map.json` plus PubChem by name with the InChIKey block verified; adduct only by unique match within 10 ppm; leave the rest unlabelled |

### Optional ("yes, flagged"): include with `label_flags` set, or leave for later

`gnps_small_libraries/N-ACYL-DIPEPTIDES.mgf` (2,087, isomers unresolved), `GNPS-SYNTHESIS-CARNITINES.mgf`
(1,559, synthetic mixtures, zwitterionic SMILES), `GNPS-LIPID-MAPS-STANDARDS-SPECTRA-DB.mgf` (high-resolution
half only, drop `-d11` deuterated names), `mona_natural_products` MetaboBASE (MS2 with precursor and adduct
only, CC BY-NC-SA), `snyder_ms2/*.rda` (desalt; licence unspecified; needs `rdata`),
`margherita/margheRita-0.6.tar.gz` (instrument unknown; GPL package).

### Out of scope

Everything rated "no" or "after mapping" in the audit: CleaD, CASMI 2022, MassBank Human, Lübeck, the plant
metabolite library, the NIH, drugs-of-abuse and SUMNER libraries, MoNA PFP and UVPD, TIMS-Bench's REFRAME
library and study MGFs, Enveda-180 public, COCONUT, CASMI 2017. CASMI 2022 is the one worth revisiting
later (394 new natural products once its scans are matched to its answer key).

## 6. Per-source energy rules

| source | raw form | units | rule |
|---|---|---|---|
| train | `40`, `20;50`, `50% (nominal)`, `6V`, `-60,-40,-20` with a units column | given | keep as is |
| MassBank | `40`, `10 eV`, `30%`, `Ramp 20%-70% (nominal)`, `10(NCE)`, `45 V` | parse | `%`, `nominal`, `NCE` → NCE; `eV` → eV; `V` → V; `Ramp a-b` → stepped list; bare number → `unknown` units but keep the number |
| GNPS-LIBRARY, REFRAME, Tübingen, MoNA UC Davis sets | none | | null, `unknown` |
| MultiMS2 | `[20.0]`, `[12.0]` | eV | list |
| BOKU | `10 eV (absolute)` | eV | number |
| Utrecht | `30.0` with HCD on an Orbitrap | NCE | convert |
| ExpoLib | `[40.0]` on a ZenoTOF | V | list; units V |
| CBIO | `7`, `14.5` on a maXis | eV (Bruker) | number |
| CEMBIO | `20` (QTOF) or NCE for the LIPID MAPS records | per record | by the instrument string |
| VF-NPL | `10 V`, `35HCD` | V / NCE | by the suffix |
| N-acyl dipeptides | `48.3333` with HCD | NCE | convert |
| Snyder | key names `NCE25`, `NCE35` | NCE | convert |

## 7. Deduplication and keys

- **Label key**: `inchikey14` of the normalised structure. Used for scoring, for grouping (any split must keep
  all spectra of a molecule on one side), and for overlap counts.
- **Observation key**: `inchikey14` + `adduct` + `instrument_class` + energy bucket (5 eV, `unknown` as its own
  value) + peak fingerprint. The fingerprint is the top peaks after cleaning with m/z rounded to 0.01 Da and
  intensities to two decimals, hashed.
- **Drop** a row when another row (including a train row) has the same `inchikey14`, `adduct` and
  `instrument_class` and either the same fingerprint or a cosine ≥ 0.99 at the same precursor (0.01 Da bins).
  Keep both when the cosine is lower: independent remeasurements are information.
- Report, per source, how many rows were dropped as duplicates of train and of other sources; the audit's
  expectation is about 85,000 in total, concentrated in MassBank, VF-NPL, GNPS-LIBRARY, MetaboBASE and Tübingen.

## 8. Suggested layout

```
clean/                 one package, importable
  readers.py           MGF, MSP, SIRIUS .ms, mzVault, parquet-in-zip, rdata (lift from scripts/audit_raw.py)
  normalize.py         the seven conversions as functions, each with a unit test on a hand-written record
  sources.py           one entry per source: paths, reader, per-source rules (filters, energy rule, instrument, licence)
  clean_source.py      CLI: python -m clean.clean_source <name>  -> build/clean/<name>.parquet + results/clean/<name>.json (counts per step)
  combine.py           CLI: train + all cleaned sources -> build/clean/combined.parquet, dedup report in results/clean/combined.json
tests/                 unit tests for normalize.py and for each reader on a tiny excerpt kept in tests/fixtures/
```

Keep per-source logic as data (a dict of rules) rather than as code paths where you can; the audit shows the
variation is in field names, energy strings and filters, not in structure.

## 9. Acceptance criteria

The work is done when all of these hold and are shown by committed output in `results/clean/`:

1. Every required source has a `build/clean/<name>.parquet` with exactly the schema of section 3, and a
   `results/clean/<name>.json` with the count of records at each step: read, parsed structure, adduct mapped,
   precursor check passed, MS2 and activation filters passed, peaks cleaned, final. The final counts should be
   near the "admitted" column of section 5; explain any difference larger than 10%.
2. On every output table: `ms2_mzs` ascending, intensity maximum exactly 1.0, `num_peaks` equal to the list
   length, `ionization_mode` consistent with the adduct sign, `precursor_error_ppm` within ±20, no row without a
   structure, no EAD or UVPD rows, no MS1 rows.
3. The combined table has unique `observation_key`, keeps every train row that survives the same filters, and
   its dedup report lists per-source drop counts.
4. Re-running the audit's precursor check on the combined table passes 100% (it is now a definition, not a
   finding).
5. A short `results/clean/README.md` with the per-source and combined counts, the parameters chosen for the
   peak cleaning, and anything you found that the audit missed (there will be something).

## 10. Known traps, collected from the audit

- GNPS `SMILES=N/A` and `INCHI=N/A` are strings, not nulls. GNPS adducts live in `NAME`.
- MoNA MSP files put the SMILES in `Comments`; their JSON twins have it as a field. The MSP `Ion_mode` is `P`/`N`.
- MassBank's NIST MSP has 21,010 MS1 (`Spectrum_type: MS`) and 14,000 GC records; `[M]+*` is an EI radical cation.
- BOKU's MGF uses `KEY: value` lines, and `IONMODE: +`.
- VF-NPL's `DB#` prefix identifies the sub-library (QTOF, QExactive, LTQ); the LTQ records include profile traces.
- MultiMS2 has 19% in-source adducts with plausible-looking names; the precursor check does not catch them
  because the structure is the parent. Filter on the adduct string.
- LIPID MAPS has deuterated standards whose SMILES is the unlabelled lipid; the precursor check catches them
  (11 Da off), but drop them by name too.
- TIMS-Bench `precursor_mz` is a feature-level value, often tens of mDa off; half its spike-in spectra cannot
  be assigned at 10 ppm. Do not widen the window.
- Train's `precursor_error_ppm` column is unreliable (p99 2,884 ppm); recompute it.
- Train's gnps "ToF" rows are timsTOF (map `ToF` → `timsTOF` in `instrument_class`).
- Everything the first pipeline learned about peak cleaning is in `data/README.md` ("Peak-list statistics"):
  the hidden test will look like `enveda-np-examples`, with a noise tail, so the cleaning must be symmetric.

## 11. Open questions for the user

- The peak-cleaning parameters (relative floor, cap, centroiding tolerance) are a modelling choice; propose
  values with a measurement, do not inherit the first pipeline's 0.1% / 200 blindly.
- Whether the optional flagged sources go into the first combined table or a second one.
- Whether train rows that fail the recomputed precursor check (a small number) are dropped or kept with a flag.
