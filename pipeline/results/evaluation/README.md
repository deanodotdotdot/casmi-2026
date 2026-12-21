# Evaluation datasets

Built on 11 November 2026 from source records by [pipeline/evaluation](../../evaluation/README.md), following the
[testing-datasets design](../../docs/testing-datasets.md) and reconciled against the
[six-source audit](../../../results/proposed_dataset_overlap/README.md). Build `5e355c3567a61a6b`; machine-readable
record [20261111_5e355c3567a61a6b/summary.json](20261111_5e355c3567a61a6b/summary.json) (inputs with SHA-256, definition
hashes, the counts below, the full validation report) and input paths [inputs.json](20261111_5e355c3567a61a6b/inputs.json).
Earlier records are kept as history: [20261111_4996cfa626abd522](20261111_4996cfa626abd522/summary.json) (before the second
review) and [20261111_e7f31bf0bd4ec582](20261111_e7f31bf0bd4ec582/summary.json) (CASMI 2022 adducts only in conditional
files; otherwise identical to this build).
No model was trained, tuned or scored, and no outcome was read; the pipeline compatibility run recorded only that the
stages read the files.

**The pipeline's readings on these datasets** (tier 0 and tier 1, against the pipeline as submitted, beside the public
board and the legacy tiers; which molecules the archived ranker was trained on) are a separate page:
[pipeline_readings.md](pipeline_readings.md). `scripts/pipeline_summary.py` writes it from the runs' records; run it
again whenever the pipeline changes. The page and records of the pipeline as it was submitted on 11 November 2026 are
kept under [pipeline_readings/submitted_2026-11-11/](pipeline_readings/submitted_2026-11-11/pipeline_readings.md).

**What the readings here are worth as a forecast of the public board**:
[what the submission of 12 November 2026 taught](submission_2026-11-12.md). A change that read higher on every dataset
left the board where it was; the molecules the ranker never saw that have no reference spectrum left are the ones to
read.

**The molecules whose answer the pipeline finds and does not put first** are a dataset of their own, derived from the
six below: [Answers at places 2 to 25](../../evaluation/answers_at_places_2_to_25/README.md), with the ranking stage's
inputs for each molecule. Its members and counts are recorded in
[answers_at_places_2_to_25/](answers_at_places_2_to_25/counts.md). The pipeline's outcome chooses its molecules, so it
serves the study of the ranking stage's order and not a reading of the pipeline.

**Six datasets are materialized and validated**: 12,185 enrolled molecules in the primary denominators (11,804 distinct
identity groups across datasets), 328 in separately reported label-uncertain groups and 25 CASMI 2022 molecules in an
out-of-range comparison view. Every validation check passes, including an independent rebuild with identical content.
Two independent reviews (Opus 5.5, read-only, checked against the data) found defects; every finding of medium
severity or above is fixed here, and most low ones ([Review](#review)). Use the datasets off the shelf:

```sh
/home/dean/mass-spec/.venv/bin/python -I pipeline/evaluation/catalog.py list
/home/dean/mass-spec/.venv/bin/python -I pipeline/run.py --spectra-state raw --out OUT \
    --spectra "$(/home/dean/mass-spec/.venv/bin/python -I pipeline/evaluation/catalog.py path enveda_natural_products up_to_3_spectra)"
/home/dean/mass-spec/.venv/bin/python -I pipeline/evaluation/catalog.py solution enveda_natural_products   # organiser-format answers
/home/dean/mass-spec/.venv/bin/python -I pipeline/evaluation/catalog.py combined                          # deduplicated population
```

Query files are raw, in the competition's form: `run.py --spectra-state raw`. From a worktree without its own `build/`,
pass `run.py --index` and `--reference` and `catalog.py --root` with the main checkout's paths. For TIMS Bench and CASMI
2017 pass `--conditional` to `catalog.py path`: their standard files carry no adduct.

`organizer_identity.score(solution, submission, "molecule_id")` scores a submission against a `solution*.csv` with the
pinned organiser metric. The data live under the main checkout's `build/evaluation/` (gitignored): build
`1bf0c7c7a888f90f`, built from the merged code on `main` and identical, file for file, to the validated build
`5e355c3567a61a6b`. That build, with its rebuild and the earlier builds, was in the `evaluation-datasets` worktree; the
worktree was removed on 15 November 2026, after its raw inputs were copied into the main checkout's `data/` (identical
by sha256) and its validation reports into the main checkout's `build/evaluation_validation/`. The build record pins
every input, and a build takes about 9 minutes, so any of these builds can be made again. The earlier builds,
superseded: `d611d14ca000acdd` (the first review's
defects), `99a7f82efdd37ce5`, `4996cfa626abd522` (the second review's defects), `1bf712e477cf1020` and `3cce5f414f0dbcaa`
(intermediates of the second round), and `e7f31bf0bd4ec582` (CASMI 2022 adducts only in conditional files). `index.json` names the current one.

## Final populations

Cases are molecules: global identity groups (metric key and alias components) within a dataset. Query spectra are the
model-facing rows of each view's primary file. "No spectrum" counts enrolled molecules that stay in the denominator
without one.

| Dataset | Source records | Enrolled | Label-uncertain | Pool acquisitions | up_to_1 | up_to_3 (default) | up_to_8 | up_to_16 | No spectrum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 1,184 rows | **171** | 0 | 800 | 171 | 432 | 733 | 800 | 0 |
| TIMS Bench plant standards | 290 rows | **17** (conditional) | 0 | 73 | 17 | 44 | 68 | 73 | 0 |
| Public natural products | 61,179 records | **3,332** | 28 | 47,109 | 3,332 | 8,488 | 17,032 | 24,709 | 0 |
| CASMI 2022 transfer | 500 key rows, 6,153 scans | **468** (+25 comparison) | 0 | 6,115 | 467 | 1,384 | 3,330 | 4,895 | 1 |
| GNPS timsTOF stress | 26,534 rows | **8,033** | 300 | 22,104 | 8,033 | 16,255 | 20,641 | 21,217 | 0 |
| CASMI 2017 | 243 challenges | **164** (conditional) | 0 | 236 | 164 | 236 | 236 | 236 | 0 |

The default three-spectrum view gives three spectra to 113 of 171 Enveda molecules, 12 of 17 TIMS, 2,398 of 3,332
public, 455 of 468 CASMI 2022 and 3,626 of 8,033 GNPS molecules. CASMI 2017 has at most two spectra per molecule, one per
polarity challenge. Each dataset's `summary.json` has the full histograms.

**Query adducts.** Queries carry an adduct as the current competition's test set does. Enveda, Public NP and GNPS use
reported adducts. CASMI 2022 uses its key's `Adduct` column, the organiser's record of each ion
(`adduct_origin=organiser_answer_key`, recorded as a selection dependency), in every view. How the 2022 contest itself
was posed (its challenge list may not have named adducts) does not matter here. TIMS Bench and CASMI 2017 publish no
adduct:
- Their standard views carry a null adduct, so the enumerator drops every spectrum and every molecule scores zero.
- Their `__conditional_adducts` views carry a unique answer-mass inference (TIMS within 10 ppm, the existing adapter's
  rule; CASMI 2017 within 15 ppm), `adduct_origin=answer_mass_inference`. These are conditional spectrum and ranking
  tests: they cannot validate adduct inference or precursor tolerance.

**Precursor origins in the query pools.**

| Dataset | Origins |
|---|---|
| Enveda, TIMS Bench, CASMI 2022 | all `measured` |
| CASMI 2017 | 38 measured (the MS1 extraction), 198 `suspected_calculated` (every 46–243 value) |
| Public NP | 4,673 `calculated` (BOKU); 33,386 `suspected_calculated` (VF-NPL QEHF 25,611, MassBank CyanoMetDB 2,875, VF-NPL QTOF 2,757, HCD NP 1,629, CEMBIO and LIPID MAPS 514); 9,050 `unknown` (VF-NPL QTOF 6,683, Tuebingen 863, Alkaloids QE 601, TOF alkaloids 562, VF-NPL QEHF 285, LIPID MAPS 55, HCD NP 1) |
| GNPS | 22,104 `unknown` (three decimals, too coarse for the test) |

A value is `suspected_calculated` when it lies in a **spike** at the answer's theoretical m/z. Per group (source study,
subcollection, adduct) the window is 0.1 mDa (or the written precision, if wider). The window must hold at least 5
values, and at least 75% of them must be in excess of the flat background that the band out to five windows predicts. A
measured collection has no spike, so its chance matches stay `unknown`. VF-NPL QTOF is a mixed collection. Its `[M+H]+`
and `[M-H]-` groups put 1,308 of 2,967 and 1,341 of 2,935 values in the window, against a background of about 155 and
190. Its `[M+Na]+` (121 of 2,022, background 114) and `[M+NH4]+` groups show no spike, so their values stay `unknown`.
- **Electron mass.** HCD NP's `[M-H2O-H]-` values sit exactly 0.549 mDa below theory: the electron was left out. An
  electron-mass offset counts only when its window holds 80% of the group, because measured calibration biases near
  ±0.55 mDa produce local spikes there. The CASMI 2022 eMolecules `[M+NH4]+` group is an example (21 of 43).
- **Trailing zeros.** A value written with fewer than four decimals never makes a spike. In a spiked group it joins when
  it lies within 0.1 mDa: MassBank drops trailing zeros (`887.4680` is written `887.468`).
- **Negative controls.** The measured datasets (Enveda, TIMS, CASMI 2022) show no spike in any group.
- **Per-group record.** `precursor_calculation_groups.parquet` holds the test for every group.

## Reconciliation with the audit census

The audit counted distinct metric keys after protected exclusion, and this build reproduces those counts exactly. Molecules
here are identity groups, which merge alias keys.

| Dataset | Audit after protected | Metric keys after protected | Identity groups | Protected removed (records) | Scope exclusions | No eligible acquisition | Label-uncertain | Enrolled |
|---|---:|---:|---:|---:|---|---|---:|---:|
| Enveda NP | 176 | 176 | 176 | 74 molecules (370) | 5 below 157 Da | 0 | 0 | 171 |
| TIMS plant | 28 | 28 | 28 | 11 (128) | 5 below 157 Da | 6: no unique competition adduct by answer mass (2 also `[M]+` ions) | 0 | 17 |
| Public NP | 3,677 | 3,677 | **3,672** | 83 (1,906) | 111 below, 77 above | 124 (below) | 28 | 3,332 |
| CASMI 2022 | 493 | 493 | 493 | 4 (38 scans) | 25 outside, kept as comparison | 0 | 0 | 468 |
| GNPS timsTOF | 8,404 | 8,404 | 8,404 | 430 (1,577) | 69 below 157 Da | 2: non-competition adducts only | 300 | 8,033 |
| CASMI 2017 | 168 | 168 | 168 | 2 (3 challenges) | 1 below 157 Da | 3: permanently charged, `[M]+` only | 0 | 164 |

Every change from the audit's census:

- **Public NP 3,677 → 3,672 molecules.** Five pairs of metric keys share a plain InChIKey block (one drawn tautomer
  canonicalizes differently from another), so each pair is one molecule here. The audit counted keys.
- **Public NP unresolved records: 63, not 61.** The audit's 61 Tuebingen records are reproduced: 54 have no structure or
  key, 7 have unparseable structures. Two MoNA records (`Alkaloids000606`, `TOF_alkaloids_neg000109`) also carry an
  unparseable structure. The audit fell back to their InChIKey; this build keeps a record whose structure field is broken
  unresolved. Both molecules are present through other records, so no molecule count changes. No structure is invented
  from a compound name.
- **Public NP no eligible acquisition (124):**
  - 80 have only low-resolution or ion-trap-instrument records (mostly VF-NPL LTQ, often beside MS1/MS3 records).
  - 32 have only non-competition or non-intact adducts (one also non-MS2).
  - 3 have only ion-trap CID (BOKU IQ-X).
  - 8 have only non-MS2 records.
  - 1 has only an isotope-labelled (deuterated) standard.
- **Label-uncertain (Public NP 28, GNPS 300).** Every acquisition of the molecule fails a label-quality rule; all 328 fail
  the precursor-label check (the record's own precursor is more than 50 ppm beyond its written precision from its own
  structure and adduct). That check compares with the answer, so it applies only to Public NP and GNPS. The 2,303 GNPS and
  170 Public NP spectra it removes from enrolled molecules' pools record it in `selection_dependency`, and each case
  counts them in `n_acquisitions_removed_by_answer_mass_check`. CEMBIO's chimeric (104) and isomer-unresolved (191) flags
  also remove acquisitions, but those molecules keep label-certain ones. No record has a structure-field or
  source-InChIKey conflict.
- **Deuterated standards:** 46 LIPID MAPS spectra of `[2H]`-labelled structures share a metric key with the unlabelled
  molecule. They are excluded from every query pool and answer set; one molecule had nothing else.
- **CASMI 2017 absent from the three corpora: 19, not 20.** One of the audit's 17 challenges-1–45 molecules (a permanently
  charged choline ester, 280.154 Da) has only an `[M]+` ion, which is not one of the ten competition adducts.
- **Enveda:** the provider's 250 structures, minus 74 protected, minus 5 below 157 Da. The legacy development set's 171
  is a comparison only; no list was copied.

## Source-specific handling

- **CASMI 2017 challenges 1–45 precursors.** Extracted from each challenge's MS1 spectrum without the answer:
  - Candidates are the MS1 peaks inside the summary value's rounding interval (±0.05 Da); any peak with a peak 1.00336 Da
    below it is rejected as an isotope. All 45 resolve to a unique monoisotopic peak.
  - Judge-side check on the 42 challenges outside the protected holdout: 39 lie within −5.8 to +7.1 ppm of the answer's
    `[M+H]+` or `[M-H]-` (challenge 30 at +2.2 ppm of `[M+H]+`), and 3 match `[M]+` of permanently charged compounds.
  - The rule never chooses by intensity, although in all 45 spectra the selected peak is also the base peak.
- **CASMI 2017 challenges 46–243: PEPMASS is not a measurement.** All 198 values lie within 0.052 mDa of the answer's
  theoretical m/z (median 0.05 ppm, maximum 0.17 ppm). All are `suspected_calculated`: the 172 four-decimal values make the
  spike, and the 26 written with two or three decimals (trailing zeros dropped) join it. These queries carry near-exact
  masses, valid for spectrum and ranking transfer but not for mass-error tolerance.
- **CASMI 2017 polarity.** Challenge 30's MS/MS file and archive summary say negative; its MS1 file and acquisition sheet
  say positive. No field is preferred, so the polarity is unresolved in the standard view. The conditional view's
  answer-mass inference finds `[M+H]+`.
- **CASMI 2017 corrections and flags.** The archives hold the corrected releases (MS1 29 and 42, MS/MS 15). Challenge 15
  keeps `original_contest_excluded` and is enrolled. The six stale summary peak counts (71, 89, 98, 105, 106, 144) are
  flagged, not rewritten. The two acquisition groups stay apart (`challenge_subgroups`): 37 molecules from 1–45, 127 from
  46–243.
- **CASMI 2022.**
  - Scans come from the raw MSPs by the documented recipe, which reads the answer key's m/z and retention time; every scan
    records `selection_dependency`.
  - Queries carry each scan's measured `PRECURSORMZ`. Validation confirms that none equals the key's theoretical value.
  - Key row 393 (`A_M18_negPFP_03`; nearest in-tolerance scan 0.34 min away) stays enrolled with
    `query_failure=no_acquisition_in_query_pool`.
  - Subgroups: AnalytiCon 391 enrolled + 14 comparison; eMolecules 77 + 11.
  - Historical membership is frozen separately: all 468 are in the legacy census, and 374 were absent from the
    then-cleaned table (the historical 392, less exclusions and range). The 17 logged prior reads are recorded on every case.
  - Adducts come from the organiser key released with the solutions: `adduct_origin=organiser_answer_key`, recorded in
    every scan's `selection_dependency`, and given in every view, as the competition gives adducts. Polarity comes from
    the run file name. Energies stay unknown.
- **TIMS Bench.** Only the allowlisted `plant_spikein_lib.pq` member is read; the adapter refuses any other file.
  Structures come only from exact InChIKey matches. No adduct, polarity or energy is published.
- **BOKU.** `PEPMASS` is `calculated`. Isolate (NMR-confirmed) and commercial-standard label evidence is kept as a flag.
  IQ-X CID (ion-trap) spectra are outside the query pool; the HCD spectra are used.
- **GNPS chemistry groups (enrolled).**
  - 1,566 confirmed multiplex products: exact metric-key match to the 98,270 distinct GNPS multiplex FILTERED structures,
    keeping the source's known-isomer and isobaric-peak counts.
  - 633 multiplex-related: nearest Morgan r2/2048 Tanimoto ≥ 0.7, not an exact match.
  - 5,834 other or unresolved provenance.
  - Train rows carry no library name, so known subcollections cannot be separated by source mapping; that stays unresolved.
    The instrument rule's values are in `gnps_instrument_rule.json`.
- **MoNA and MassBank.**
  - The source study is the originating collection: VF-NPL, HCD NP, Alkaloids QE, TOF alkaloids, each CEMBIO
    `SOURCE_LIBRARY`, MassBank MLU-ED, and MassBank EAWAG EC and ED together.
  - EAWAG EC and ED hold the same CyanoMetDB acquisitions. 984 of 1,010 EC records have an ED record with the same
    accession number, structure, precursor text, adduct and energy; their peak lists differ slightly, as two processings
    of one acquisition would. They form one study, and a pair is one acquisition (`same_accession_reprocessed`).
  - VF-NPL LTQ records are low resolution and stay out of the query pools.
  - Bundles split by instrument class, so VF-NPL QTOF and QE spectra never pool together. 2,090 public molecules have more
    than one usable bundle.
  - The ordinary bundle is chosen by a fixed hash over bundles. `queries/source_bundles__up_to_3_spectra.parquet` holds
    every bundle of every enrolled case (single-bundle cases included) for paired source reads; its reference-subset
    manifest is valid for every bundle.
  - Duplicates collapsed inside a bundle (`duplicate_evidence`): 120 identical export copies and 853 EAWAG accession
    pairs in Public NP. In GNPS, 19 re-uploads have identical peaks, adduct and energy, with precursors re-rounded within
    0.01 Da.

## Overlap

Enrolled molecules against the pinned corpora; columns intersect. Most "cleaned reference" membership is the query
records themselves: the cleaned library contains Enveda's `train:<row>` rows and every public source. It is not a count
of independent references; the twin-removed reference counts below are.

| Dataset | Molecules | Competition train | Cleaned reference | MassSpecGym any split (train / val / test) | Absent from all three |
|---|---:|---:|---:|---:|---:|
| Enveda NP | 171 | 171 | 171 | 157 (143 / 7 / 7) | 0 |
| TIMS plant | 17 | 17 | 17 | 16 (16 / 0 / 0) | 0 |
| Public NP | 3,332 | 3,128 | 3,331 | 2,230 (1,923 / 168 / 139) | 1 |
| CASMI 2022 | 468 | 93 | 94 | 63 (45 / 10 / 8) | 373 |
| GNPS timsTOF | 8,033 | 8,033 | 8,013 | 2,047 (1,353 / 344 / 350) | 0 |
| CASMI 2017 | 164 | 144 | 144 | 113 (101 / 1 / 11) | 19 |

Pairwise shared identity groups, enrolled. The census after protected exclusion is in brackets and equals the audit's table.

| | TIMS plant | Public NP | CASMI 2022 | GNPS timsTOF | CASMI 2017 |
|---|---:|---:|---:|---:|---:|
| Enveda NP | 0 (0) | 106 (108) | 2 (2) | 53 (53) | 1 (1) |
| TIMS plant | | 12 (21) | 0 (0) | 3 (4) | 0 (0) |
| Public NP | | | 9 (10) | 109 (120) | 97 (100) |
| CASMI 2022 | | | | 21 (21) | 1 (1) |
| GNPS timsTOF | | | | | 1 (1) |

`_global/<hash>/combined_population.parquet` deduplicates the 12,185 enrolled cases into 11,804 identity groups (313 in
two datasets, 34 in three). Precedence is Enveda, TIMS, CASMI 2022, CASMI 2017, Public NP, GNPS, and each group takes its
bundle from its primary dataset. `enveda_and_plant_standards.parquet` is the optional union view; the two share no
molecule after exclusions.

## Splits and exposure

- **Molecule folds** are global: 11,499 development identity groups are dealt to five folds (2,299–2,300 each), balanced
  per stratum.
  - All 656 groups holding a CASMI case are `external_check`. That includes 128 groups also in a development dataset (3
    Enveda, 106 Public NP and 21 GNPS cases), which stay outside routine fitting there too.
  - Per dataset: Enveda 33/34/34/35/32, Public NP 645/644/647/649/641, GNPS 1,598–1,610, TIMS 3/3/4/4/3.
- **Scaffold groups:**
  - The largest group is at most 12% of any dataset (TIMS, 2 of 17), so balanced five-fold scaffold reads are feasible.
  - Scaffold folds deal whole groups by their development members, and CASMI groups take `scaffold_fold=external_check`.
    Because folds are dealt globally, per-dataset sizes vary (Public NP 490–810, Enveda 23–43).
  - Acyclic molecules form one conservative group (Public NP 202, GNPS 152 cases in the group holding the acyclic
    scaffold). Concentration (largest groups, HHI) is in `_global/<hash>/scaffold_report.json`.
- **Source groups:** 11 public source studies, plus six others (Enveda, GNPS timsTOF, TIMS plant, CASMI 2022 and the two
  CASMI 2017 groups).
  - `source_held_out_exclusions.parquet` lists, for each study, every identity group with an acquisition in it, wherever
    else that group occurs.
  - `manifests/source_provenance_exclusion.parquet` lists the library rows deriving from any of the study's records.
- **Reference twins:** a library row is a twin of an acquisition when it is
  - the same source record (37,540 links),
  - an identical 20-peak fingerprint (55,116), or
  - a near-identical copy (78,287). Precursors must agree within 10 mDa. Peaks are compared below the lower
    precursor + 1.5 Da and renormalized, so a peak that a re-rounded precursor moves across the organiser's cut does not
    count. Then either at least 90% of each spectrum's peaks at ≥ 5% match within 3 mDa and 0.03 relative intensity,
    both ways, or the greedy cosine is at least 0.99 with 90% of those peaks matched within 0.01 Da. The query is tested
    both in the library's processing and under the organiser's rule alone, since a library row from another export may
    keep peaks that the cleaning drops.

  The last test also catches genuine near-identical acquisitions, which only makes reference conditions stricter.
  Removing every twin of every pool acquisition of the case, in every bundle, leaves at least one target reference for
  Enveda 171, Public NP 2,886, GNPS 5,476, CASMI 2022 94, CASMI 2017 144 and TIMS 17 molecules. Median surviving
  references: Enveda 111, Public NP 13, GNPS 1.
- **Exposure:**
  - Corpus membership is recorded per case. Checkpoint exposure is `exposure_unknown` throughout, because no training
    receipt exists.
  - The full populations stay primary. The named restricted subsets are:
    - absent from train, reference and MassSpecGym: CASMI 2022 373, CASMI 2017 19, Public NP 1, others 0;
    - not in MassSpecGym test;
    - at least one surviving target reference.
  - The Enveda, TIMS and GNPS populations are wholly in competition train, so no unseen-molecule claim can be made for
    them with existing models.
- **Visibility:** every dataset has the identity manifest (every key of each identity group, its records and accepted
  answers), the twin manifest, the nested 1/3/10 reference-subset manifest and the source-provenance manifest. Applying
  them needs the runner and an allowed index view, which are not built. No dataset is declared class-2 or class-3 ready
  ([evaluation/README.md](../../evaluation/README.md#contracts) lists what each condition still needs).
- **Ids:** `molecule_id` and `spectrum_id` are hashes of source locators, never of a structure. They do not leak an
  answer by accident, but they are not secret: anyone holding the public source files can recompute them.

## Validation

`validate.py` ran against an independent rebuild into `build/evaluation_rebuild` (fresh caches, so normalization and
twins were recomputed). Every check passes:

| Check | Result |
|---|---|
| Determinism | all 188 files' content digests identical between the build and the rebuild (6 dataset directories and the global one); identical definition and global hashes |
| Protected exclusion | 0 of the 579 protected keys in any answer, attached record or identity manifest; 0 rows of protected groups in the global files |
| Fold consistency | 12,548 case rows: one fold and scaffold group per identity group; no answer key in two groups; no CASMI group in a development molecule or scaffold fold, and no development group in `external_check` |
| Nested views | `up_to_1 ⊆ 3 ⊆ 8 ⊆ 16` for every case; query files match their selections; conditional variants hold the same spectra |
| Source accounting | every record and challenge has one status, and the counts match independent sources: 1,184; 290; 61,179; 6,153 CASMI 2022 scans; 26,534 GNPS rows recounted from train; 243; challenges 500 and 243. One case per group |
| Answer leakage | 45 query files hold exactly the 12 test columns and no answer SMILES, key or formula; adducts inferred from the answer's mass appear only in `__conditional_adducts` files, and in all of them; every CASMI 2022 query carries its key adduct; precursors equal the source text; no isotope-labelled spectrum; CASMI 2022 never within 1e-6 of the key's theoretical m/z; CASMI 2017 1–45 always the MS1 extraction |
| Enrolled failures | every enrolled molecule appears in every view's histogram, including the CASMI 2022 failure |
| Twins and reference subsets | none of the 57,497 kept reference-subset rows is a recorded twin of any pool acquisition (every bundle), and none is a copy under the validator's own stricter test (organiser-rule peaks; 90% of peaks within 1.1 mDa and 0.006 intensity, or a greedy cosine of at least 0.995 within 5 mDa), written apart from the builder's; counts add up |
| Solutions | all 9 solution files parse; the pinned organiser score gives 1.0 to each case's answer read from `answers.parquet` and 0.0 to ethanol |
| Selection dependencies | every answer-dependent removal (GNPS 3,233 and Public NP 6,271 flagged acquisitions), every conditional pool acquisition, and every CASMI 2022 scan (key matching and key adduct, with its origin) records its dependency |
| Pipeline compatibility | on `main`'s pipeline: the spectra step (`--state raw`) and the enumerator read all 11 default-view query files (molecules in = molecules out); `run.py --spectra-state raw` runs end to end, through the ranking stage (tier 0), on Enveda, TIMS and CASMI 2017 (conditional) against the main checkout's index and reference file |

The report on `main`'s pipeline is `build/evaluation_validation/_validation_main/5e355c3567a61a6b/report.json`. The run
before the merge, against the branch's pipeline, is `build/evaluation_validation/_validation/5e355c3567a61a6b/report.json`.
Both are in the main checkout, copied there from the `evaluation-datasets` worktree on 15 November 2026 with the other
reports of `_validation/` and `_validation_rerun/`.

Unit tests: `pipeline/tests/test_evaluation.py` has 26 tests, including the identity functions and `score`, checked
against the archived organiser extraction. On `main` after the merge, `pipeline/tests`: 145 passed and 8 skipped (tier 1's
checkpoint is not installed in a fresh worktree). `tests`: 70 passed.

## Review

Two independent reviews (Opus 5.5 at xhigh effort, read-only, each checking its findings against the built data) were
run. Every finding of medium severity or above is fixed.

**First review** (of build `d611d14ca000acdd`):

| Severity | Finding | Fix |
|---|---|---|
| High | Library copies of query spectra survived as references: exact 2-decimal fingerprints miss re-rounded exports (VF-NPL QEHF copies under `riken` rows) | A near-identical twin test; validation rechecks kept subset rows |
| High | `solution.csv` rows with several accepted answers were unquoted (55 Public NP and 14 GNPS rows did not parse) | Written with a CSV writer; validation parses and scores every solution |
| Medium | Calculated precursors were mostly labelled `unknown` | Precision-aware test (replaced in the second round) |
| Medium | The answer-dependent precursor-label check removed 2,303 GNPS and 170 Public NP spectra without recording it | Recorded in `selection_dependency` and per case; applies only to Public NP and GNPS |
| Medium | Deuterated LIPID MAPS standards were pooled with their unlabelled molecule | Excluded from query pools and answers |
| Low–medium | CASMI groups received ordinary scaffold folds | `scaffold_fold=external_check` |

**Second review** (of build `4996cfa626abd522`). It found no critical or high defect. It confirmed:
- protected exclusion, recomputing 640 alias keys independently;
- byte-identical rebuilds;
- the census reconciliation;
- the CASMI folds;
- the solutions;
- the answer-mass gate;
- the isotope exclusion.

| Severity | Finding | Fix |
|---|---|---|
| Medium | Query copies still survived as references (81 kept rows in 57 Public NP cases; 6 at limit 1). The all-peaks rule failed when a re-rounded precursor moved a peak across the precursor + 2 Da cut, when a precursor moved more than 5 mDa, or when one strong peak was merged away | The copy test above: a boundary cut, 90% of peaks, a greedy-cosine alternative, 10 mDa precursors, both query processings. All 81 reported pairs are now twins. Validation rechecks every kept row against every pool spectrum with a separately written, stricter test. On an intermediate build that recheck found 5 near-identical pairs (cosine 0.995–0.997) the builder missed: cleaning had dropped a peak, or mutual-nearest pairing had undercounted. Both causes are fixed |
| Medium | Twins were removed only for each case's ordinary bundle, while the source-bundle query file carries the alternate bundles (3,885 kept rows were twins of an alternate-bundle spectrum) | Twins of every pool acquisition in every bundle are removed |
| Medium | MassBank EAWAG EC and ED records are one acquisition each, treated as independent studies. Counterparts survived as references: 543 rows in 65 cases | One study; accession pairs collapse to one acquisition; 0 counterparts remain as references |
| Medium | About 4,500 calculated precursors stayed `unknown`: VF-NPL QTOF is mixed, QEHF values lie up to 0.1 mDa off, and HCD NP uses the electron-free convention. The README misread QTOF as chance | The spike test, per adduct, with a 0.1 mDa floor and electron offsets (above) |
| Medium–low | CASMI 2022 adducts come from the answer key but were labelled `reported` and given in the standard view | `adduct_origin=organiser_answer_key`, recorded as a selection dependency. They stay in every view: the datasets follow the current competition, whose test set supplies adducts (decided after review; an intermediate build had moved them to conditional files) |

These low-severity findings were also fixed:
- The `run.py` example names the flags a worktree needs.
- GNPS re-uploads with a re-rounded precursor collapse.
- Validation dropped a check that could not fail. It now checks CASMI molecule and scaffold folds, builds its perfect
  submission from `answers.parquet`, compares CASMI 2022 precursors with a tolerance, and confirms that answer-derived
  adducts appear only in conditional files.
- README statements on structure conflicts and the twin recheck are corrected.
- The identity manifest adds every key that records of the group carry in any dataset.
- `git_state` keeps the first character of a dirty file name.
- `base_peak_intensity` is the intensity of the peak a query is normalized to.
- The scaffold report marks the CASMI datasets not applicable.
- `catalog.py combined` points to the deduplicated population.

Two low findings stand:
- **Ids:** `molecule_id` and `spectrum_id` are unsalted hashes of public locators (stated under Ids above).
- **File names:** the `__label_uncertain` and `__comparison_outside_mass_scope` names say which population a file holds.
  That status is the population split itself, not an answer.

## Readiness

| Dataset / view | Ready for | Not ready for |
|---|---|---|
| Enveda NP, all views | the primary instrument check; reported-adduct precursor calibration | unseen-molecule claims (all in train) |
| TIMS plant, `__conditional_adducts` | a small conditional spectrum/ranking supplement | adduct inference or tolerance; a standalone estimate (17 molecules) |
| Public NP, all views | broad development reads; source-transfer reads (source bundles, study exclusions); calculated, suspected and unknown precursor strata | measured-precursor claims (no Public NP source documents a measured precursor; `unknown` is not `measured`) |
| CASMI 2022, all views | external transfer evidence (373 corpus-absent); AnalytiCon/eMolecules subgroups | routine fitting; unconstrained mass-error tails (answer-key scan selection); adduct inference (key adducts); fresh confirmation (explored) |
| GNPS timsTOF, all views | stress reads by chemistry group | a natural-product or unseen-chemistry estimate; precursor tails beyond 50 ppm (filtered against the answer) |
| CASMI 2017, `__conditional_adducts` | external check by acquisition group (1–45 measured; 46–243 near-exact masses) | mass-tolerance reads on 46–243; a standard-adduct read |
| Any dataset, visibility conditions | manifests | class-2/class-3 reads, until the runner applies them before formula selection |

## Reproduce

```sh
/home/dean/mass-spec/.venv/bin/python -I scripts/download_raw.py --only casmi2022
/home/dean/mass-spec/.venv/bin/python -I pipeline/evaluation/build.py --inputs pipeline/evaluation/inputs/remote_box.json --out build/evaluation
/home/dean/mass-spec/.venv/bin/python -I pipeline/evaluation/build.py --inputs pipeline/evaluation/inputs/remote_box.json --out build/evaluation_rebuild
/home/dean/mass-spec/.venv/bin/python -I pipeline/evaluation/validate.py --build build/evaluation/_builds/5e355c3567a61a6b.json \
    --rebuild build/evaluation_rebuild/_builds/1bc42b1db5709047.json --inputs pipeline/evaluation/inputs/remote_box.json \
    --pipeline-check --index /home/dean/mass-spec/build/formula_to_isomer/index --out build/evaluation/_validation_main
/home/dean/mass-spec/.venv/bin/python -I pipeline/results/evaluation/scripts/summarize.py --build build/evaluation/_builds/5e355c3567a61a6b.json \
    --validation build/evaluation/_validation/5e355c3567a61a6b/report.json --out pipeline/results/evaluation/20261111_5e355c3567a61a6b
```

The input file names each shared input by its real path:
- main checkout: competition train, cleaned library, pool, MassSpecGym, multiplex;
- the testing-datasets worktree: CASMI 2017, TIMS plant, BOKU, CEMBIO, MassBank, Tuebingen, MoNA;
- the `evaluation-datasets` worktree: the CASMI 2022 archive (only there; `scripts/download_raw.py --only casmi2022`
  fetches it) and the frozen holdout and CASMI 2022 history files (the same bytes as the main checkout's).

The build hash covers the output paths, so the rebuild's (`1bc42b1db5709047`) differs; its definition and global hashes,
and every file's content, equal the build's.

Artifacts:
- dataset directories `build/evaluation/<dataset>/<definition_hash>/`: Enveda `3a087f5cd97bb869`, TIMS
  `8b1bbda511116c24`, Public `f242d50756e10c63`, CASMI 2022 `8a1062adb114550b`, GNPS `39e5eb4ccb6b1cca`, CASMI 2017
  `952185add632ece4`;
- the global directory `build/evaluation/_global/8d5c71a42914082d/`;
- the index `build/evaluation/index.json`;
- the validation reports `build/evaluation/_validation_main/5e355c3567a61a6b/report.json` (on `main`'s pipeline) and
  `build/evaluation/_validation/5e355c3567a61a6b/report.json` (before the merge);
- the copy on `main`: `/home/dean/mass-spec/build/evaluation/` (build `1bf0c7c7a888f90f`; identical content).
