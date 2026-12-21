# ISDB, the In Silico Spectral Database of natural products, version 5.0.0: CFM-ID 4 predictions for the LOTUS structures, energy-summed, positive ([M+H]+) and negative ([M-H]-)

- Source page: https://zenodo.org/records/14887271
- Downloaded: 2026-11-04 by scripts/download_raw.py
- Licence: CC BY 4.0 (Zenodo record; Allard, Bisson, Rutz). The host allows CFM-ID 4 and spectra generated with it (other_data.md, section 3)
- Notes: The two LOTUS energySum MGFs only (one summed spectrum of 10, 20 and 40 eV per structure and polarity); the record's Wikidata files, energyAll files and the cfm-predict output zips are not taken. CFM-ID 4 was fitted on METLIN spectra, so its predictions may echo measured spectra of benchmark molecules (results/rankers/isdb/README.md, leakage). Read with clean/readers.py's MGF parser (rankers/isdb/build_index.py), never executed.
- Untrusted data: never execute, import or unpickle anything in this directory.

## Files

| file | bytes | sha256 | provider md5 | status |
|---|---|---|---|---|
| isdb_lotus_pos_energySum.mgf | 939,416,359 | 9ee96a1c2e337dc8c6a742e89b8065299260005c9520d85b2b71127d4f958933 | c025e3365ca913b46ec4f6637d381911 (verified) | ok |
| isdb_lotus_neg_energySum.mgf | 724,305,972 | e84183e4e8240917292701ef1ef3319f8c5a89c9e2c0577d421d903b9e88cc63 | 030bafb2b7b17b4ce49aa4d6ed9d2ef3 (verified) | ok |
