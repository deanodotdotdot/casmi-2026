# Evaluation datasets

The dataset-construction part of [the testing-datasets design](../docs/testing-datasets.md): source adapters, one
identity registry across every dataset, enrollment with a frozen denominator, acquisition provenance, model-facing query
views, global molecule/source/scaffold splits, exposure and visibility exclusion manifests, and validation. It builds
six datasets alongside the existing benchmarks; nothing under `build/benchmark/`, `legacy-pipeline/` or the recorded
results changes. Model training, the ranking stage and the submission are outside it.

The measured result of the first build (counts, reconciliation, overlaps, splits, validation) is
[pipeline/results/evaluation/README.md](../results/evaluation/README.md).

| Report name | Dataset ID | Membership | Role |
|---|---|---|---|
| Enveda natural products | `enveda_natural_products` | every raw train row with `ingest_lib` `enveda-np-examples` | development; primary instrument check and precursor calibration |
| TIMS Bench plant standards | `timsbench_plant_standards` | every row of the allowlisted `plant_spikein_lib.pq` member | development; conditional on answer-mass adducts |
| Public natural products | `public_natural_products` | the MoNA, BOKU, CyanoMetDB, Tuebingen and CEMBIO collections of the design and audit | development; source groups for transfer reads |
| CASMI 2022 transfer | `casmi2022_transfer` | every key row of the challenge, acquisitions from the raw runs | external check (explored; outside routine fitting) |
| GNPS timsTOF stress | `gnps_timstof_stress` | raw train `gnps` rows the existing rule classes as timsTOF | stress; multiplex chemistry groups |
| CASMI 2017 | `casmi2017` | all 243 challenges in two acquisition groups (1–45, 46–243) | external check; conditional on answer-mass adducts |

**A seventh dataset, chosen by the pipeline's outcome:** [Answers at places 2 to 25](answers_at_places_2_to_25/README.md)
(`answers_at_places_2_to_25`) holds every molecule of these six whose answer the default pipeline ranks at places 2 to
25 with the library off, with the ranking stage's inputs for it. It is for the study of the ranking stage's order. It
is not for a reading of the pipeline, and `build.py` here does not build it: its own page says how it is built and
what it may be used for.

## Using a finished build

`build/evaluation/index.json` names the current build and every file of every dataset; `catalog.py` reads it:

```sh
/home/dean/mass-spec/.venv/bin/python -I pipeline/evaluation/catalog.py list                        # datasets, counts, query files
/home/dean/mass-spec/.venv/bin/python -I pipeline/evaluation/catalog.py path casmi2017 up_to_3_spectra --conditional
/home/dean/mass-spec/.venv/bin/python -I pipeline/evaluation/catalog.py solution public_natural_products   # organiser-format answers
/home/dean/mass-spec/.venv/bin/python -I pipeline/evaluation/catalog.py combined                    # the deduplicated population
/home/dean/mass-spec/.venv/bin/python -I pipeline/run.py --spectra-state raw --out OUT \
    --spectra "$(/home/dean/mass-spec/.venv/bin/python -I pipeline/evaluation/catalog.py path enveda_natural_products)"
```

Query files are raw, in the competition's `test.parquet` form, so `run.py` takes `--spectra-state raw` (its spectra step
cleans them once). From a worktree without its own `build/`, pass `--index` and `--reference` (the main checkout's
`build/formula_to_isomer/index` and `build/isomer_rank/reference`) and `catalog.py --root` (the main checkout's
`build/evaluation`).

A query file goes straight to `pipeline/run.py --spectra ... --spectra-state raw`; `solution*.csv` is the organiser metric's solution format
(accepted SMILES comma-separated per case) for scoring a submission of the same case ids. In Python:
`catalog.query_path(dataset, view, conditional, group)`, `catalog.solution_path(...)`, `catalog.population(dataset)`,
`catalog.answers(dataset)`, `catalog.combined()`. Query files are model-facing; every other file is judge-side. Queries
carry an adduct as the competition's test set does. TIMS Bench and CASMI 2017 publish none: their standard files carry
none (every molecule then scores zero in the pipeline), and their `--conditional` files carry one inferred from the
answer's mass.

## Running it

From the worktree root, with the main checkout's interpreter and the shared inputs passed by their real paths
([inputs/remote_box.json](inputs/remote_box.json) is the file of this build):

```sh
/home/dean/mass-spec/.venv/bin/python -I scripts/download_raw.py --only casmi2022     # the raw runs and key, if absent
/home/dean/mass-spec/.venv/bin/python -I pipeline/evaluation/build.py \
    --inputs pipeline/evaluation/inputs/remote_box.json --out build/evaluation
/home/dean/mass-spec/.venv/bin/python -I pipeline/evaluation/build.py \
    --inputs pipeline/evaluation/inputs/remote_box.json --out build/evaluation_rebuild   # the determinism check
/home/dean/mass-spec/.venv/bin/python -I pipeline/evaluation/validate.py \
    --build build/evaluation/_builds/<build_hash>.json --rebuild build/evaluation_rebuild/_builds/<rebuild_hash>.json \
    --inputs pipeline/evaluation/inputs/remote_box.json --pipeline-check \
    --index /home/dean/mass-spec/build/formula_to_isomer/index
/home/dean/mass-spec/.venv/bin/python -m pytest -q pipeline/tests/test_evaluation.py
```

The build hash covers the output paths, so a rebuild into another root has its own build hash (`<rebuild_hash>`) while its
dataset and global definition hashes, and every file's content, must equal the build's.

A completed directory is never written again: the builder refuses an output whose definition hash is already sealed, and
an unsealed directory (a failed attempt) too. A changed source, definition, rule or code file yields new hashes and new
directories beside the old ones. `_cache/` under the output root holds only content-keyed structure normalizations;
a fresh `--out` recomputes them.

## Layout

```text
pipeline/evaluation/
  definitions/          common.json (rules, seeds, views, thresholds) and one JSON per dataset; hashed into every output
  inputs/               the input-path file of the recorded build
  organizer_identity.py the competition's identity functions (Apache-2.0 extraction; tested against the archive's copy)
  identity.py           structure resolution, the InChIKey resolver, the alias graph, protected identities
  sources/              adapters: competition (Enveda, GNPS timsTOF), tims_bench, public_np, casmi2022, casmi2017
  enrollment.py         identities on records, protected exclusion, judge-side diagnostics, eligibility, label quality, cases
  views.py              label-free query processing, bundles, copy collapse, coverage order, nested views, query tables
  splits.py             molecule folds, scaffold groups and folds, source groups
  exposure.py           corpus overlap, structure availability, twins, nested reference subsets, multiplex groups
  build.py              the orchestrator; writes the dataset directories, the global directory and index.json
  catalog.py            off-the-shelf access through index.json (paths, solutions, populations)
  validate.py           the checks on a finished build
build/evaluation/
  <dataset>/<definition_hash>/
    manifest.json                 every file's sha256 and content digest; judge-side and model-facing files listed apart
    definition.json               the dataset and common definitions and every dependency hash
    census_records.parquet        every source record: locator, identity route and keys, one census status
    census_challenges.parquet     CASMI only: every key row / challenge and its status
    population.parquet            judge side: one row per case (identity group) with its status, strata, fold, exposure
    answers.parquet               judge side: accepted answers (normalized SMILES, metric key, composition) per case
    acquisitions.parquet          judge side: provenance, field origins, diagnostics, eligibility, duplicate group and its
                                  evidence (export_copy_of, duplicate_evidence), order rank
    precursor_calculation_groups.parquet   judge side: the suspected-calculated spike test per group and offset
    acquisition_peaks.parquet     the attached acquisitions' peak lists as published
    query_selection.parquet       (case, bundle, view, rank, acquisition) for every bundle and view
    queries/<view>[__<group>][__conditional_adducts].parquet   model side: test.parquet's schema only
    queries/source_bundles__up_to_3_spectra.parquet            every usable bundle of every enrolled case, molecule ids
                                                               <case>~<bundle> (paired source reads; written when some case has two)
    splits.parquet                fold, stratum, scaffold group and scaffold fold per case
    exposure.parquet              corpus membership, availability strata, target-reference counts, checkpoint exposure
    manifests/identity_exclusion.parquet          every key of every case (metric, plain, source InChIKey block, every key of
                                                  its identity group and of that group's records in any dataset)
    manifests/acquisition_twins.parquet           cleaned-library rows that are the same record, a fingerprint or a near-identical copy
    manifests/reference_subsets.parquet           nested 1/3/10 target-reference subsets after removing the twins of every
                                                  pool acquisition (every bundle, so every query file can use them)
    manifests/source_provenance_exclusion.parquet library rows deriving from any record of each source study (same record,
                                                  fingerprint copy; near-identical copies for attached records)
    subsets/<name>.parquet        named exposure-restricted subsets (case ids); the full population stays primary
    solution.csv, solution__<group>.csv   organiser-format accepted answers (judge side)
    summary.json                  counts
  _global/<global_hash>/          identity registry, identity groups (folds, scaffolds), source groups and held-out
                                  exclusions, cross-study copies, combined and Enveda+plant views, protected record,
                                  overlap and reconciliation, scaffold and fold reports
  _builds/<build_hash>.json       the build record (inputs, code, definitions, directories, timings)
  index.json                      the current build and every file's path (a pointer file, not a symlink)
  _validation*/<build_hash>/      sealed validation reports (validate.py --out; the results README names the current one)
```

## Contracts

**Identity.** The metric key is `canonicalize_smiles_to_ik14` of the accepted answer and the heavy-atom composition is
its gate, exactly the pinned organiser functions (RDKit 2026.03.3). The accepted answer is `clean.chem.normalize`'s
normalized SMILES (largest fragment, stereo removed, charges kept), train's convention. A case keeps every distinct
label-certain form as an accepted answer, so the organiser's multiple-answer semantics survive; the grouping identity is
the global identity group, a connected component of metric keys and plain InChIKey first blocks over every record of
every dataset. A record with only an InChIKey (TIMS-Bench) resolves through an exact key in the competition train or the
cleaned library, never by name.

**Protected identities.** `final_slice_t1.txt`'s 488 ids, their tier-1 keys and their alias keys. A record carrying one
in any key field (metric, plain, cleaned key, desalted parent, source InChIKey, alternative structure fields), and every
identity group holding one, is excluded before enrollment. New ids and new sources cannot bypass it because the check
runs on keys, not ids.

**Enrollment.** In order: identity resolved; not protected; accepted structure within 157–1,159 Da; at least one
acquisition that is MS2, collisional, high resolution (timsTOF, Orbitrap, QTOF, FT-ICR; ion-trap CID excluded), has a
precursor, polarity and peaks, is not an isotope-labelled standard, and is in one of the ten competition adducts
(reported, including CASMI 2022's organiser key; or, for TIMS-Bench and CASMI 2017, a unique answer-mass inference,
marked conditional). Label quality decides
between the primary group and a separately reported label-uncertain group: the record's structure fields disagree, its
InChIKey contradicts its structure, the source flags it chimeric or isomer-unresolved, or (Public NP and GNPS only,
`label_mass_check_gates_query_pool`) its own precursor contradicts its own structure and adduct by more than 50 ppm beyond
the written precision. That last rule compares with the answer: every acquisition it removes records it in
`selection_dependency`, and each case counts its removals. Enveda, whose design forbids requiring mass agreement, and
the CASMI and TIMS datasets are not gated by it. The denominator is frozen at that point: a case whose spectra
all fail query processing, or whose scans could not be extracted, stays with `query_failure`. Nothing reads COCONUT
membership, reference counts, retrieval, a model or the old benchmark's sampling.

**Answers and queries.** Answer-derived values (theoretical m/z, ppm errors, inferred adducts, suspected-calculated
flags, label quality) live in judge-side tables. Query files carry only `test.parquet`'s twelve columns; `molecule_id`
is an opaque case id hashed from a source locator and `spectrum_id` one hashed from the acquisition id, neither from a
structure. Those ids are answer-free but not secret: anyone holding the public source files can recompute them, so they
protect against accidental, not adversarial, leakage. Query processing applies only the organiser's test rule (drop peaks above precursor + 2 Da, divide by the base
peak); runtime cleaning remains the pipeline's.

**Field origins.** Precursor: `measured` (Enveda, TIMS-Bench, CASMI 2022 scans, CASMI 2017 1–45 MS1 extraction),
`calculated` (BOKU), `suspected_calculated`, `unknown` (other undocumented sources). An otherwise undocumented value is
`suspected_calculated` when it lies in a spike at the answer's theoretical m/z: per group (source study, subcollection,
adduct) the window `|precursor - theoretical| <= max(written precision, 1e-4 Da)` must hold at least 5 values, at
least 75% of them in excess of the flat background its near band (out to five windows) predicts; an electron-mass
offset (a collection computing ions without the electron) counts only when it holds 80% of the group. Values written
with fewer than four decimals never make a spike; in a spiked group they join it within 1e-4 Da (an exporter dropping
trailing zeros writes 887.4680 as 887.468). `precursor_calculation_groups.parquet` has the test per group. Adduct: `reported`,
`organiser_answer_key` (CASMI 2022: the key's `Adduct` column, the organiser's record of each ion, released with the
solutions; given in every view, as the competition's test set gives adducts, and recorded as a selection dependency),
`answer_mass_inference` (only in `__conditional_adducts` files), `unknown`; no adduct is inferred from polarity. Energies are the
source's values with the conversion named; a CASMI scan rotation is not an energy. Every acquisition keeps the raw file
hash, archive member and row/scan locator, source study, publisher preprocessing and any answer-dependent selection.

**Views.** A bundle is one case's acquisitions from one source study and instrument class; the ordinary bundle is
`argmin sha256(seed|case|bundle)` among bundles with a usable acquisition. One acquisition is kept once inside a bundle:
export copies (identical processed peaks, precursor, adduct and energy text), re-uploads whose peaks, adduct and energy
are identical and whose precursors differ by at most 0.01 Da, and source-stated duplicates (MassBank's EAWAG EC and ED
series hold each CyanoMetDB acquisition twice under one accession number; they form one source study). The coverage order prefers an uncovered polarity, then
an uncovered reported adduct, then an uncovered energy list, with a fixed hash tie-break; `up_to_{1,3,8,16}` are its
prefixes and nest by construction. Three spectra is the default view. The conditional variant selects the same spectra and
only fills the adduct inferred from the answer's mass.

**Splits.** One fold per identity group, everywhere. Groups holding a CASMI case are `external_check` and stay out of
routine fitting in every dataset where they occur; the rest go to five folds balanced per stratum (primary dataset,
primary source study, mass band, structure availability). Scaffold groups connect identity groups sharing any accepted
answer's Murcko scaffold (acyclic molecules form one conservative group); scaffold folds deal whole groups by their
development members, external-check groups take `scaffold_fold=external_check`, and a dataset whose largest group
exceeds a fifth of its cases is reported infeasible for balanced scaffold folds. Source
groups are originating studies; a leave-one-study-out read excludes every identity group with an acquisition in that
study, wherever else it occurs.

**Exposure and visibility.** Overlap with competition train, the cleaned library and MassSpecGym's splits is recorded per
case against hashed snapshots; checkpoint exposure stays `exposure_unknown`, because no training receipt exists. The full
eligible populations stay primary; `subsets/` names the exposure-restricted subsets. The manifests support the design's
visibility conditions, but applying them is not implemented here:

| Condition | What this build provides | Still required |
|---|---|---|
| `reference_available` | the library twins of every acquisition in each case's query pool, in every source bundle: the same source record, an identical 20-peak fingerprint, or a near-identical copy (`twin_rule`: the query both in the library's processing and under the organiser's rule alone; precursors within 10 mDa; peaks below the lower precursor + 1.5 Da, renormalized; at least 90% of each spectrum's peaks at >= 5% matched within 3 mDa and 0.03 relative intensity both ways, or a greedy cosine of at least 0.99 with 90% of those peaks matched within 0.01 Da); the test also catches genuine near-identical acquisitions, which only makes the condition stricter | runner applies the twin removal to the reference library |
| `reference_limit_{1,3,10}` | nested target-reference subsets after twin removal, frozen permutation | runner/index view that keeps only those rows |
| `structure_available_no_reference` | every target key (identity manifest) and the availability stratum | view compiler that removes library-only entries and recomputes evidence, applied before formula selection |
| `structure_withheld` | every target key and alias | view compiler over the isomer index and formula keys, applied before formula selection |
| `structure_and_close_analogues_withheld` | the Morgan r2/2048 definition, threshold 0.7 | neighbour computation over the index; not built |

No dataset is labelled class-2 or class-3 ready on the strength of these manifests.
