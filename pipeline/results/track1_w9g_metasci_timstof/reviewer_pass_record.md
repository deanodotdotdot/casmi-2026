# W9-G Pre-Merge Reviewer PASS Record & User Promotion Ruling

- **Date (UTC):** 2026-12-03
- **Branch:** `exp-w9g-metasci-wire`
- **Commit:** `57e902d22352e3ff5687e0cc990f3ac511f9110f`
- **Reviewer:** `rev-w9g-premerge` (`claude-opus-5-5-high`, fresh read-only review)
- **Swarm Board Record:** `#82`
- **VERDICT: PASS**

## Summary of Pre-Merge Review (`#82`)
- `Reference.with_extra_parquet` audited against the full `2,235,970`-spectrum `INPUTS/isomer_rank/reference`: bit-exact keys, adducts, observation keys, precursors, group codes/starts, and peaks (`0.47 s`–`0.55 s`, zero RDKit import, full fail-closed checks).
- `pipeline/isomer_rank/stage.py` wires `opened_ref` once across `analogue`, `library_match`, `deep_reach_stage`, and `virtual_np_stage`, with 100% bit-exact default-OFF invariance when `extra_reference_parquet=None`.
- `pipeline/config.py` (`995 <= 1000` lines), `pipeline/deploy/notebook.py`, `pipeline/deploy/kaggle_upload.py`, and `wave_d_s4_t1a_v2_t1c_reach_v3_p12_hygiene_metasci.json` round-trip cleanly.
- Reproduced artifact `metasci_clean.parquet` (`1,098,805` bytes, SHA-256 `90f6de4c986edb837d261418c30402755d376b9796ebed86d074237a83143d74`): `846` verified real Bruker timsTOF Pro 2 spectra (`542` unique `IK14`s, `45` net-new `IK14`s, `0` formula mismatches, `0` `e180_only_keys` overlap, `0` observation-key collisions with base `reference/`).
- Full test suite: `1127 passed, 14 skipped, 0 failed`.

## User Ruling (3 December 2026)
- The user explicitly promoted W9-G (`MSV000101494` MetaSci Bruker timsTOF Pro 2 standards) as an additive **`KEEP`** opt-in overlay (`+0.0000` `noref`, `+1/-0` `twins`, `846` real timsTOF Pro 2 spectra / `542` `IK14`s, `1.1 MB` parquet overlay with zero `1.8 GiB` `reference/` rebuild or Kaggle re-upload).
- Authorized for the ONE pre-merge locked external CASMI check (`casmi2022_transfer` + `casmi2017`) with augmented `noref` hide files (`0` answer-`IK14` MetaSci spectra visible in `noref`).
