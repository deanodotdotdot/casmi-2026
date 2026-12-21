# Overlap of the six proposed source populations

10 November 2026. This report covers only **Enveda natural products, TIMS Bench plant standards, Public natural
products, CASMI 2022 transfer, GNPS timsTOF stress, and CASMI 2017**. No legacy benchmark population is substituted.

These are source censuses before the proposed mass, adduct and label-quality eligibility rules. The main tables
exclude protected final-holdout identities and their recorded aliases. They are not yet final enrolled dataset sizes.
Counts use distinct canonical molecule identities, with stereochemistry removed and canonical tautomers grouped.

Evidence: [summary](20261110/summary.json), [source and code hashes](20261110/provenance.json),
[unresolved-record check](20261110/unresolved_record_check.json).
Generator: [audit_proposed_datasets.py](../../scripts/audit_proposed_datasets.py).

## Overlap with the existing corpora

| Proposed source pool, protected holdout excluded | Molecules | In competition training corpus | In cleaned reference library | In MassSpecGym, any split | Absent from all three |
|---|---:|---:|---:|---:|---:|
| Enveda natural products | 176 | 176 (100%) | 176 (100%) | 162 (92.0%) | 0 |
| TIMS Bench plant standards | 28 | 28 (100%) | 28 (100%) | 24 (85.7%) | 0 |
| Public natural products | 3,677 | 3,460 (94.1%) | 3,658 (99.5%) | 2,371 (64.5%) | 3 |
| CASMI 2022 transfer | 493 | 99 (20.1%) | 101 (20.5%) | 63 (12.8%) | 391 |
| GNPS timsTOF stress | 8,404 | 8,404 (100%) | 8,085 (96.2%) | 2,087 (24.8%) | 0 |
| CASMI 2017 | 168 | 147 (87.5%) | 147 (87.5%) | 114 (67.9%) | 20 |

The overlap columns intersect; the last column subtracts their union. The reference library includes retained
source-query records where present, so this column is not a count of independent reference acquisitions. Membership
in the supplied training corpus does not establish that a particular fitted model trained on the molecule.
MassSpecGym's train/validation/test counts are separate in the machine-readable summary.

## Overlap between the six populations

Distinct shared identities, after the same protected-holdout exclusion. Diagonal and duplicate lower-triangle
entries are omitted.

| | Enveda NP | TIMS plant | Public NP | CASMI 2022 | GNPS timsTOF | CASMI 2017 |
|---|---:|---:|---:|---:|---:|---:|
| Enveda NP | — | 0 | 108 | 2 | 53 | 1 |
| TIMS plant | | — | 21 | 0 | 4 | 0 |
| Public NP | | | — | 10 | 120 | 100 |
| CASMI 2022 | | | | — | 21 | 1 |
| GNPS timsTOF | | | | | — | 1 |
| CASMI 2017 | | | | | | — |

## Source definitions and coverage

| Proposed dataset | Input population | Before protected exclusion | Protected identities/aliases removed |
|---|---|---:|---:|
| Enveda natural products | Every `enveda-np-examples` identity in raw competition train | 250 | 74 |
| TIMS Bench plant standards | All 290 records in the published plant-spike-in Parquet member; all 39 source identities resolved | 39 | 11 |
| Public natural products | Union of the specified MoNA, BOKU, CyanoMetDB, Tuebingen and CEMBIO source collections below | 3,760 | 83 |
| CASMI 2022 transfer | Full committed 497-identity answer census | 497 | 4 |
| GNPS timsTOF stress | Raw competition `gnps` rows classified as timsTOF using the existing instrument rule (`ToF`); no NP-score or query-count restriction | 8,834 | 430 |
| CASMI 2017 | Full recovered answer census, challenges 1–243 | 170 | 2 |

Public Natural Products covers the design's initial source list, with these distinct resolved identities before
cross-source deduplication and protected exclusion:

| Source | Raw records | Resolved identities |
|---|---:|---:|
| MoNA Vaniya–Fiehn NP | 44,936 | 2,621 |
| MoNA HCD NP | 1,947 | 1,281 |
| MoNA Alkaloids QE positive | 674 | 350 |
| MoNA Alkaloids QE negative | 132 | 88 |
| MoNA TOF alkaloids positive | 565 | 344 |
| MoNA TOF alkaloids negative | 150 | 112 |
| BOKU flavonoids | 7,787 | 239 |
| MassBank CyanoMetDB (`MSBNK-EAWAG-EC*`, `-ED*`, `MSBNK-MLU-ED*`) | 3,126 | 157 |
| Tuebingen natural-product collection | 980 | 338 |
| CEMBIO merged oxylipin library | 882 | 207 |

These source counts overlap and must not be summed as molecules. Across 61,179 source records the union contains
3,760 resolved identities. **61 Tuebingen records lack a resolvable identity**: 54 have no structure/key and seven
carry two unparseable structures. They are recorded as unresolved and excluded from molecular intersection counts;
their unique-molecule count cannot be established from the supplied labels. Chimeric or otherwise uncertain
but parseable labels remain in this census pending the proposed enrollment review.

The raw BOKU, CEMBIO, MassBank and small-GNPS source files were recovered through the repository downloader;
their hashes match the previously recorded copies. TIMS Bench's plant member was recovered separately using
HTTP byte ranges into the published ZIP, with its member CRC verified and no other spectral member read.
See [plant-source provenance](../../data/tims_bench_plant/SOURCE.md). MoNA inputs use the existing local raw archives.
CASMI 2022 uses the committed full answer census; recovering its scan payload was unnecessary for identity overlap.

## Reproduction

```sh
/home/dean/mass-spec/.venv/bin/python -I scripts/download_raw.py \
  --only tims_bench_plant,boku_flavonoids,cembio_oxylipins,massbank_2026.03,gnps_small_libraries
/home/dean/mass-spec/.venv/bin/python -I scripts/audit_proposed_datasets.py \
  --input-root /home/dean/mass-spec --out build/proposed_dataset_overlap_repeat
```

The worktree also needs the six listed raw MoNA MSP ZIPs and the earlier CASMI 2017 identity audit. The input
checkout supplies competition train, the cleaned reference library, MassSpecGym labels/splits, the CASMI 2022
identity census and protected membership/aliases. Input and implementation hashes are committed. The script writes
the summary, provenance and detailed membership/census CSVs; this report commits concise summaries and leaves
the larger derived CSVs under `build/proposed_dataset_overlap/`.

No evaluation sets were enrolled and no models were trained, tuned or scored. Validation: all 70 data, cleaning,
audit and download tests passed, including selective ZIP retrieval and source-header parsing.
