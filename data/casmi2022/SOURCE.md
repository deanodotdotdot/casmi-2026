# CASMI 2022 challenge spectra and answer key (MassFormer's processed copy)

- Source page: https://zenodo.org/records/8399738
- Downloaded: 2026-10-23 by scripts/download_raw.py
- Re-downloaded: 2026-11-11 by scripts/download_raw.py for the evaluation-dataset build (`pipeline/evaluation/`); provider
  md5 verified and sha256 identical to the 2026-10-23 copy below.
- Licence: CC BY 4.0 (Zenodo record); CASMI site: no licence stated
- Notes: casmi_2022.tgz only: per-run MSP plus all_meta_results.csv. The record's NIST-derived files are not taken.
- Untrusted data: never execute, import or unpickle anything in this directory.

## Files

| file | bytes | sha256 | provider md5 | status |
|---|---|---|---|---|
| casmi_2022.tgz | 23,855,837 | febe375faf786ab65950c50ec8f0c4ee8ea9c8ce6ff10b4cd68f25fcd5ce1e31 | a49055f71d4a6983c20f665c41c59eb6 (verified) | ok |

## Layout (read 3 November 2026)

`casmi_2022/all_meta_results.csv`: a sharing notice line, then a header and 500 rows (Compound Number, File, RT [min],
Precursor m/z (Da), Priority/Bonus, Adduct, InChIKey, SMILES, Collection, Rack ID or UCD Barcode, Well ID, Formula,
Monoisotopic Mass, Mix or Set Number): 497 distinct InChIKeys first blocks, 409 AnalytiCon and 91 eMolecules rows, adducts
[M+H]+ 177, [M-H]- 108, [M+NH4]+ 67, [M+FA-H]- 67 (5 with a trailing space), [M+Na]+ 60, [M+Cl]- 21. The precursor m/z
is theoretical (the matched scans read 1.2 ppm below it at the median). `casmi_2022/all/<run>.msp`: 130 runs
(`A_` and `E_` mixes, `posPFP` / `negPFP`, replicate `_01` to `_04`), 82,922 MS2 scans with `PRECURSORMZ`,
`RETENTIONTIME` (0.1 to 10.0 min) and `Comments: File:"<run>.raw", NativeID:"controllerType=0 controllerNumber=1
scan=N"`; no structure, adduct, energy or instrument field. The key's 129 runs are all present. The mapping of key rows to
scans is `clean/casmi2022.py` (results/clean/casmi2022_mapping.json).

## Instrument and energies (looked up 3 November 2026)

Neither is in this copy. What could be established:

- **Thermo, Orbitrap family; model not recorded.** The scans name `.raw` files and Thermo's native id format
  (`controllerType=0 controllerNumber=1 scan=N`); Thermo's accurate-mass LC-MS/MS instruments are Orbitraps. The cleaning
  stores `instrument_type` "Orbitrap (Thermo; model not recorded in this copy)", class Orbitrap, activation HCD by the
  class rule. MassFormer's preprocessing of the same files (`preproc_scripts/prepare_casmi22_data.py` in
  github.com/Roestlab/massformer, read through the GitHub API) hard-codes `inst_type = "FT"` and `frag_mode = "HCD"` and
  leaves `nce` as NaN ("determined at test time"); it matches scans at 0.005 Da and 0.1 min, keeps the one scan of the
  largest summed intensity per compound, and uses [M+H]+ and [M+Na]+ only.
- **Collision energies: unknown, stored null.** The MassIVE record MSV000089239 ("GNPS - 2022 CASMI Contest - Raw
  Data", principal investigator Oliver Fiehn, CC0) lists the instrument as "Unknown" and says only "raw LC-accurate mass
  MS/MS data in both +ESI and - ESI mode". The scans of one precursor within its chromatographic peak fall into up to three
  distinct fragmentation patterns in strict rotation (for instance key row 10: three spectra repeating A, B, C over 44
  scans), as a method cycling several collision energies per precursor would produce, but no value is recorded anywhere
  in this copy.
- **Not reachable from the session that looked:** fiehnlab.ucdavis.edu/casmi and its results page (connection refused),
  massive-ftp.ucsd.edu (connection refused; the raw mzML there would carry the model and the per-scan energy),
  casmi-contest.org/2022 (certificate mismatch), the MassFormer article (paywalled), the organisers' Google Drive. The
  catalogue's "Thermo Orbitrap LC-DDA" (other_data.md) is consistent with the above but was not verified against the
  organisers' own documentation.
- Chromatography: a PFP column by the run names (`posPFP` / `negPFP`), a 10-minute gradient by the retention times.
