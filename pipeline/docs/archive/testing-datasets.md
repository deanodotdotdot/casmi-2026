# Testing datasets built from the public catalog

Draft design, 10 November 2026.

Build a new evaluation collection from the admitted public catalog, with names that describe its molecules and
measurements. Keep the existing benchmark files, definitions and recorded results intact. The new collection should
answer four questions separately: transfer to the test instrument, identification without a reference spectrum,
transfer to different chemical families, and performance from raw spectra through the submitted list.

The first build should contain **Enveda natural products**, **TIMS Bench plant standards**, **Public natural products**,
**CASMI 2022 transfer**, and **GNPS timsTOF stress**. Dataset membership describes the source population. Separate
settings describe available references and structures, query acquisitions, and training exclusions. A dataset called
“natural products” must not silently mean “COCONUT molecules with several public reference libraries.”

The [six-source overlap audit](../../results/proposed_dataset_overlap/README.md) now reports the proposed five
source populations plus CASMI 2017 against competition train, the cleaned reference library, MassSpecGym and one
another. Its main tables exclude protected final identities and aliases. These are source censuses before final
mass/adduct/label eligibility, not legacy-panel counts or final enrolled sizes.

This design does not change the isomer ranking implementation, its current experiments, or submission settings. The
existing final holdout remains excluded. New datasets are development evidence unless their acquisition and exposure
history establishes a stronger claim. A new filename or split does not erase previous model training or exploration.

## Decisions proposed

| Decision | Proposed default |
|---|---|
| Build strategy | Build alongside the existing datasets directly from catalog sources and raw acquisition provenance. No migration, alias layer, or replacement of the old benchmark. |
| Primary instrument check | Enveda natural products; show TIMS Bench separately and optionally as a deduplicated combined view. |
| Main broader development population | Public natural products, selected by source provenance and label quality, without requiring COCONUT membership or multiple spectral libraries. |
| External transfer check | CASMI 2022, preserving its history as repeatedly explored transfer evidence. |
| GNPS role | A separate stress dataset, with confirmed multiplex products and suspected related chemistry identified explicitly. |
| Precursor treatment | Separate measured, calculated, suspected calculated and unknown origins. Use reported-adduct Enveda measurements for calibration. |
| Query information | One acquisition bundle per molecule and source; report up to 1, 3, 8 and 16 spectra as explicit views. Three spectra is the default reduced-information comparison, not a reconstructed test distribution. |
| Novelty experiment | Explicit reference and structure visibility, including library-derived flags and all equivalent identities. |
| Model evaluation | Molecule-grouped folds as the ordinary development read; source and scaffold exclusions as additional transfer experiments. |
| Headline result | A small table of named populations and conditions, with full-population MRR and stage recall. No weighted global score presented as a test forecast. |

## Why the existing populations need companions

The [composition record](../results/evaluation_design/legacy_composition.json) measures the existing development sets,
after excluding the 488 final-holdout molecules. Its [provenance](../results/evaluation_design/provenance.json) records
the inputs and reproduction command. These are baseline counts, **not promised sizes for the new datasets**.

| Existing population | Molecules | Observed limitation | Consequence for the new collection |
|---|---:|---|---|
| GNPS timsTOF development uploads | 1,958 | 91.2% of the old first development set; entirely positive mode, no energy metadata, median mass 451.3 Da. The five largest Murcko scaffolds contain 591 molecules. | Keep its chemistry and quality challenges visible without letting its size determine the main result. |
| Enveda NP examples | 171 | Best acquisition match, but median 111 reference spectra per molecule. | Read with references available and withheld; report documentation and reference abundance. |
| TIMS Bench plant spike-ins | 17 | Small and well referenced; median 80 references. | Supplement the instrument check; do not estimate a standalone model improvement from this size alone. |
| Off-instrument COCONUT development set | 3,172 | COCONUT and multiple libraries required; median eight query spectra; calculated precursors in several sources. | Rebuild a broader public population with source, precision and acquisition views. |
| CASMI 2022 absent from the historical combined table | 392 | Different acquisition and chemistry; previously used for many comparisons. Historically 374 fall in the competition mass range. | Preserve the transfer question and exposure history; rebuild eligibility from source records rather than copy the old count. |

The old [builder](../../legacy-pipeline/benchmark/build.py) deliberately selected the first four populations this way.
The [CASMI record](../../legacy-pipeline/results/benchmark/casmi2022/README.md) records a historical model's MRR of
0.450 on its new annotated compounds versus about 0.85 on the corresponding development group, and 0.214 on its
PubChem-only compounds versus about 0.58 on development. The acquisition, chemistry, documentation and exposure all
differ; this is evidence of optimistic transfer estimates, not a controlled measurement of one cause.

The [current candidate-recall page](../results/README.md) also records 81.2% recall for 1,010 GNPS molecules labelled
“in no database.” Their structures are present through the spectral library. That reading measures lookup with
known answers available, and cannot stand for recovery of structures absent from the allowed lookup sources.

The hidden test's reported median mass is 348 Da and median query count is three, with both polarities and energy
metadata. Its novelty mixture and detailed acquisition distribution are undisclosed. The downloadable placeholder
is not an empirical estimate of that distribution. These facts are the repository's recorded
[competition description](../../other_data.md#3-what-the-competition-tests-and-allows).

## Names and the meaning of a result

Use readable names in reports and descriptive snake_case IDs in files. Version numbers identify frozen definitions;
they do not indicate quality, difficulty or an implicit hierarchy.

| Report name | Dataset ID | What determines membership |
|---|---|---|
| Enveda natural products | `enveda_natural_products` | Organiser-designated `enveda-np-examples` acquisitions |
| TIMS Bench plant standards | `timsbench_plant_standards` | The plant spike-in source only |
| Public natural products | `public_natural_products` | Explicitly enrolled natural-product source collections and authenticated compounds |
| CASMI 2022 transfer | `casmi2022_transfer` | The challenge collection, restricted to the stated evaluation scope |
| GNPS timsTOF stress | `gnps_timstof_stress` | Audited timsTOF uploads, with source and chemistry subgroups |

A result must also name its **visibility condition**, **query view**, **training split**, and **exposure status**.
For example:

> Enveda natural products / structure available without references / up to three spectra / molecule-held-out /
> checkpoint exposure unknown

“Reference available” describes inference evidence. “Molecule-held-out” describes training. They are independent:
a model can be evaluated on a molecule it did not train on while legitimately looking up a public reference.
“Structure withheld” is a controlled removal experiment; “absent from PubChem” is an observation against a specified
database snapshot. The names must preserve that difference.

Use `annotated_structure`, `pubchem_only_structure` and `library_only_structure` for candidate provenance summaries,
with the exact annotation flags recorded. Do not reuse A/B/C, tier numbers, or novelty classes as dataset names.
Historical identifiers remain in a provenance crosswalk only. Human-facing reports spell out conditions.

## Constructing the five datasets

### Enveda natural products

Read `data/competition/train.parquet` rows whose original `ingest_lib` is `enveda-np-examples`, preserving raw peak
lists, measured precursor values, reported adducts, energy lists and source row ordinals. Recover the labelled
population from those source rows before applying any model's cleaning. Do not start from the surviving rows of
`combined.parquet`.

Enroll every unambiguously labelled molecule in the 157–1,159 Da scope with a source acquisition in a competition
adduct, after protected-holdout identity exclusion. Do not require a positive NP score, COCONUT membership, a public
reference, good mass agreement, or candidate-index coverage. The provider designation establishes the collection;
those other properties become report columns.

Preserve each genuinely merged energy spectrum as one acquisition. Different listed energies and polarities are
eligible for query selection; a row with missing energy stays missing. Report the original pool of 250 provider
structures, each exclusion reason, and the final enrolled count. The old 171 development molecules are a comparison
point, not a selection list.

This is the primary instrument and precursor-calibration population. Its common compounds and high documentation
counts limit claims about unfamiliar chemistry. Report literature-count bins and scarce-reference conditions beside
the full-reference result.

### TIMS Bench plant standards

Read only the permitted plant spike-in material in the cataloged TIMS Bench archive. The catalog separately warns
about NIST-derived material elsewhere in that distribution; source members must be allowlisted.

The present [adapter](../../clean/sources.py) looks up structures by InChIKey and infers a unique adduct from the known
mass within 10 ppm. Record `adduct_origin=answer_mass_inference` wherever that route was used. Such acquisitions can
support a documented conditional spectrum/ranking test, but they do not independently validate adduct inference or
precursor tolerance. Prefer independently reported adducts if the source supplies them. Do not silently describe
reconstructed fields as instrument measurements.

Keep this dataset's result separate. An optional “Enveda and plant standards” view takes the union by competition
identity, records overlap and uses Enveda as the primary source when a molecule is in both. It must not count one
molecule twice or pool unrelated acquisitions into a richer query.

### Public natural products

Build a census from the catalog entries below, then freeze the eligible collection and its source subgroups. Read
all eligible compounds before deciding any optional development subset size. The builder must not choose molecules
because they have many references, occur in COCONUT, or are retrieved by the current model.

| Initial catalog source | What it contributes | Required distinctions |
|---|---|---|
| MoNA Vaniya–Fiehn natural products, HCD NP and alkaloid collections | A broader natural-product population and Orbitrap/QTOF acquisitions | Preserve original collection and acquisition provenance across MoNA/GNPS imports; separate low-resolution and ion-trap records. |
| BOKU flavonoids and prenylated flavonoids | Flavonoids, isolates, both polarities and useful water-loss adducts | Main acquisition view uses high-resolution collisional spectra. `PEPMASS` is calculated; isolate/commercial label evidence and activation remain explicit. |
| MassBank 2026.03 CyanoMetDB records | Cyanobacterial peptides and heavier natural products | Enroll the identified study/accession groups, not the entire MassBank release as natural products; report the upper mass tail separately. |
| Tuebingen natural-product collection | A separate source collection | Resolve source labels and missing metadata; retain source as a transfer group. |
| CEMBIO oxylipins | Lipid mediators and additional negative-mode/adduct coverage | Preserve its quality flags, original study and precursor provenance; do not infer measured mass from an instrument name. |

These sources already have catalog and cleaning records in [other_data.md](../../other_data.md) and
[results/clean](../../results/clean/README.md). Source-specific eligibility and label authentication remain required;
“admitted for training” does not imply “unambiguous evaluation answer.” Unresolved isomer mixtures, propagated-only
labels and name-only tentative annotations belong in a separately reported label-uncertain group, not the primary
exact-identification denominator. Where the source establishes several valid answers, retain all accepted answers
using the organiser metric's semantics; do not invent accepted answers from every plausible isomer.

Record database status against frozen snapshots as `independently_available`, `library_only`, or `unresolved`.
Independently available structures include a separate PubChem-only subgroup. These strata describe the population;
they do not decide admission. Low-literature-count and PubChem-only molecules are necessary measurements, not rare
exceptions to discard. An additional training sample may oversample them, with sampling weights and natural-frequency
results retained separately.

RIKEN and clearly attributed natural-product subsets of other admitted sources can extend this collection after a
source census. Broad screening sources such as Enveda-180, REFRAME and MSnLib remain useful training data and
instrument/precision diagnostics, but their membership alone does not establish natural-product provenance.
MultiMS2 also remains useful for spectra and cross-instrument experiments; its calculated precursors need the same
treatment as BOKU's. This design requires no new download. Further catalog additions receive a new dataset version.

### CASMI 2022 transfer

Reconstruct query bundles from the cataloged raw MSP runs and challenge key, retaining the original challenge,
collection, run and scan IDs. Preserve the documented extraction recipe and identify the theoretical key precursor
separately from each scan's **measured** precursor. Never replace the latter with the former.

The historical external group contains 392 identities absent from the then-combined table, 374 in the test mass
range. Freeze both historical membership and current snapshot overlap as separate fields: expanding the reference
library must not silently change what “previously absent” means. Use the eligible in-range population for the new
primary read; retain the full historical population as a comparison view. Separate AnalytiCon natural products from
eMolecules compounds. Keep eligible challenges with failed extraction in the denominator as acquisition failures.

The existing 10 ppm/retention-time matching uses the challenge answer key to locate an acquisition. Record that
selection dependency: CASMI is valuable transfer evidence, but the selected scans cannot validate unconstrained
mass-error tails. Energy remains unknown unless recovered independently from acquisition metadata. The mapping's
one-to-three spectral clusters are not inferred numeric collision energies.

CASMI has been repeatedly explored, as its [read log](../../legacy-pipeline/results/benchmark/casmi2022/reads.log)
shows. Keep it as external transfer evidence, outside routine coefficient/hyperparameter fitting. Its prior reads
must remain visible; rebuilding cannot make it fresh confirmation. Existing model exposure is checked component by
component, and additional overlaps are excluded or reported rather than assumed away.

### Older CASMI collections

**CASMI 2017 has now been recovered and audited.** The [full overlap report](../../results/casmi2017_overlap/README.md)
and [source hashes](../../data/casmi2017/SOURCE.md) cover the corrected 243 MS/MS challenge spectra, 45 MS1 spectra,
answer key and acquisition metadata. The organiser's HTTP endpoint works; HTTPS failed certificate hostname
verification. Raw files remain separate and no new evaluation dataset has been enrolled.

| Acquisition group | Distinct molecules | In competition train | In cleaned reference | In MassSpecGym, any split | Absent from these corpora and existing evaluation/alias sets |
|---|---:|---:|---:|---:|---:|
| Challenges 1–45, Waters SYNAPT QTOF | 43 | 26 | 26 | 19 | **17** |
| Challenges 46–243, Waters HDMS SYNAPT MSᴱ | 127 | 123 | 123 | 97 | **3** |

The columns overlap and cannot be added. The catalog's historical 21/170 count now has a complete-source audit:
170 is the number of distinct molecules across all 243 challenges. Of the 21 outside both train and reference,
one appears in MassSpecGym's test split. That establishes prior benchmark exposure, not model training. The first
group also overlaps two protected final-holdout identities; exclude them and their aliases before any new enrollment.
The 20 remaining molecules avoid the audited corpora and existing evaluation/alias sets, but their complete model
pretraining history and analogue/scaffold relationships remain unverified.

Use **CASMI 2017 manual-challenge transfer** (`casmi2017_manual_transfer`) for the first group, with its 17 remaining
molecules a small supplemental transfer condition. The source includes plant, endogenous human and NP/synthetic
analogue compounds, all on Waters QTOF; it is not instrument-matched to timsTOF. Use **CASMI 2017 MSᴱ reference
transfer** (`casmi2017_mse_transfer`) for the later group's largely familiar chemistry. Keep the three remaining
molecules separately identifiable by acquisition group if they accompany the first panel.

Enrollment still needs query-side precursor/adduct handling. The first 45 MGFs have blank precursor fields and
their summary rounds masses to one decimal; their recovered MS1 spectra provide measured peaks from which an
explicit, answer-independent extraction procedure is needed. The source does not supply a reliable per-case
adduct label for the later group. Do not replace missing precursors with theoretical masses or infer adducts from
polarity alone. Corrected files cover MS1 challenges 29/42 and MS/MS challenge 15 (excluded from the original
contest scoring); TSV-only intensity corrections for 46–243 do not require modifying the recovered MGF intensities.
Six stale summary peak counts are preserved as audit flags. The [report](../../results/casmi2017_overlap/README.md)
details these issues and the remaining exposure checks.

**CASMI 2016 is a secondary option**, under `casmi2016_transfer`. The categories 2/3 collection has 208 challenge
cases and 312 training cases; keep those partitions separate. Its raw archive is available as `casmi_2016.tgz`
in [MassFormer's Zenodo record](https://zenodo.org/records/8399738). Fetch only the relevant CASMI files through the
repository downloader if selected; that record also holds prohibited NIST-derived material. The repository's
[training-overlap catalog](../../other_data.md#511-already-in-train-do-not-re-download) places CASMI 2016 among
sources with 95–100% overlap in its samples. It can support a deliberately withheld/retrained or reference-transfer
experiment, but is a weak candidate for evaluating existing models on unseen molecules.

CASMI 2013 and 2014 are smaller diagnostic additions: 16 unique structures in the former (18 entries counting
alternative tautomer forms) and 42 LC-MS challenge chemicals in the latter. Their scale favours regression and
case analysis over model selection. The [published cross-year evaluation](https://www.mdpi.com/2218-1989/10/6/260)
documents these counts and the 2016 partitions, as well as label/identity discrepancies requiring reconciliation.

For every older year, first report overlap with permitted spectral libraries, actual model training populations,
the protected final holdout, the other evaluation datasets and their chemical families. Separate unseen identities
from newly recovered acquisitions of familiar identities. Preserve the source's measured precursor and adduct
provenance, and use the same eligibility, visibility and full-denominator rules as CASMI 2022. No older year is
automatically a new final holdout or an independent class-3 dataset.

### GNPS timsTOF stress

Rebuild from the audited timsTOF rows in the competition's GNPS source, with an explicit record of the instrument
reclassification. Retain all eligible query counts and downsample at the query-view stage; do not exclude a molecule
merely because it has more than sixteen source spectra. NP-likeness is a descriptor, not the admission rule.

Report at least these chemistry groups:

- **Confirmed multiplex products:** source linkage or an exact competition-identity match to the cataloged multiplex
  structures, with the source's ambiguity flags retained.
- **Multiplex-related structures:** a recorded fingerprint-neighbour criterion without direct source confirmation.
  Similarity is evidence of related chemistry, not proof of origin.
- **Other or unresolved GNPS provenance:** no affirmative claim that these molecules are non-multiplex or natural
  products. Separate known subcollections when source mapping supports it.

Retain molecular-mass, precursor-quality, energy-availability, adduct and label-quality strata. The old 1,010
“outside databases” identities are a historical membership flag, not the definition of genuine novel chemistry.
The [multiplex analysis](../../legacy-pipeline/results/rankers/class3pool/README.md) and
[submission experiment](../../legacy-pipeline/experiments/tierc.md) justify keeping these results separate. The small
public-score difference does not prove that the hidden test contains no related compounds.

## Enrollment and acquisition provenance

Maintain one identity registry across all datasets, all libraries and training corpora. Use the organiser's pinned
competition identity procedure, including tautomer/stereochemistry handling and heavy-atom matching requirements.
Store accepted structures separately from the identity used for grouping; the scorer must retain multiple-answer
semantics. Raw `inchikey14` alone is insufficient. Equivalent accepted identities and aliases form connected groups
for split purposes, so an alternative label cannot cross a fold boundary.

The builder first resolves protected final-holdout identities from the existing frozen membership, then rejects them
and their aliases from every new enrollment and training pool. New molecule IDs cannot bypass that exclusion. This
step reads the frozen identity mapping; it does not evaluate or profile the holdout's outcomes.

Dataset admission can use independently authenticated labels and the stated mass/adduct scope. Record all resulting
exclusions in a census. After the population is frozen, processing failures stay in its denominator. In particular,
do not call the complete label-aware `clean.convert` pipeline to decide which evaluation molecules exist: it checks
precursor agreement against the answer, can infer adducts from its mass, and drops spectra. Use parsers and suitable
conversion primitives from `clean/`, with answers available only to enrollment and judging. Runtime query cleaning
must use only information a competition query supplies.

Every selected spectrum records these origins:

| Field | Required provenance |
|---|---|
| Identity and label | Original source ID, accepted structure evidence, ambiguity flags and competition identity version |
| Acquisition | Raw file hash, archive member/table row/scan locator, original study/lab and duplicate-acquisition group |
| Precursor | Original value and declared precision; `measured`, `calculated`, `suspected_calculated` or `unknown`; evidence for that classification |
| Adduct | `reported`, `independently_recovered`, `answer_mass_inference` or `unknown` |
| Energy | Original value/units, any conversion recipe and whether it is a merged acquisition |
| Peaks | Original payload location and processing already performed by the publisher; “raw” here means the available source record, not necessarily vendor profile data |
| Label selection | Any answer-dependent scan mapping, mass-consistency filter or structural lookup used during enrollment |

Origin is classified per source/acquisition where justified. A narrow ppm distribution is a reason to investigate,
not sufficient proof of calculated mass. Preserve uncertain classifications. Measured precursor plus a theoretical
mass-selected acquisition still carries selection bias, as in the CASMI extraction.

## Query views and precursor experiments

### Query information

A bundle is a molecule's acquisitions from one original source/study, not all its spectra across public libraries.
Freeze the source-choice rule before scoring: designated source for source datasets; for multi-source public molecules,
a fixed hash over source IDs selects the ordinary bundle. Preserve other bundles for paired instrument comparisons
and source-transfer reads. Do not choose the source with the most spectra or the best prediction.

Within a bundle, first collapse verified copies of the same acquisition while retaining distinct genuine energies
and adducts. Freeze a seed and a deterministic ordering that covers distinct polarities, then adducts, then energies
where supplied; use a hash tie-break independent of intensity, answers and model score. Nested prefixes define
`up_to_1_spectrum`, `up_to_3_spectra`, `up_to_8_spectra` and `up_to_16_spectra`. Report the actual resulting count
histogram. Never synthesize missing polarities or energies to meet a quota. The one-spectrum view may select either
polarity under the frozen ordering; provide explicit polarity-only sensitivity views when needed.

The common comparison uses up to three spectra. Also report the acquisition bundle up to sixteen and the one-spectrum
case, so an apparent gain cannot be attributed to different information budgets. Do not claim that this reproduces
the hidden distribution merely because its reported median is three. Additional rare-adduct coverage is a named
stress view with its own counts, not silently added to the main population.

### Mass provenance

The unperturbed measurements are permanent. Every report separates measured, calculated and uncertain precursor
origins; mixed bundles have a declared acquisition-level filter and report how many molecules lose all queries.
A molecule with no surviving query in that view stays as a zero, unless the view's declared population was explicitly
restricted before the run. Both the parent and restricted denominator must be recorded.

Use Enveda's reported-adduct measurements for estimating instrument bias and variability. Fit any correction or
perturbation distribution on the training portion of a fold and apply it to the held-out portion. Show signed bias,
absolute-error quantiles, precision, adduct and mass bands, and uncorrected performance. Do not calibrate from
TIMS Bench's answer-inferred adducts, CASMI's mass-selected scans, or calculated-precursor sources.

For calculated-precursor sources, an optional `precursor_perturbed` sensitivity view samples a molecule-level offset
plus acquisition residuals from that development-only empirical model, preserves dependence across a bundle, and
rounds using the declared acquisition precision. Freeze random draws and use the same draws for paired methods.
Reference spectra and fragment masses are unchanged; this is explicitly a precursor-only experiment. It cannot
recreate timsTOF fragmentation or establish measured-data generalization. If the data do not support an adduct-specific
noise model, use and label a pooled model; report several fixed draws rather than selecting the most favourable one.

## Reference and structure visibility

Apply visibility to a frozen evaluation population before inference. The ordinary conditions remove the union of
that population's forbidden identities from the declared lookup sources. Record collateral reference/candidate removals
and all changes to candidate crowding. A radius experiment may need per-query views; it must name that scope rather
than silently apply the union of every target's neighbours.

| Report condition | ID | Reference spectra available | Structures available |
|---|---|---|---|
| Reference available | `reference_available` | Real references other than query acquisitions and their copies | All independently permitted lookup entries |
| At most one reference | `reference_limit_1` | A frozen nested subset of at most one surviving target reference | Same lookup rule |
| At most three references | `reference_limit_3` | At most three surviving target references | Same lookup rule |
| At most ten references | `reference_limit_10` | At most ten surviving target references | Same lookup rule |
| Structure available without references | `structure_available_no_reference` | No spectra of any accepted target identity or alias | Target retained only through independently permitted structural sources |
| Structure withheld | `structure_withheld` | No spectra of the target identities | No target identity or alias in any lookup/generation seed source |
| Structure and close analogues withheld | `structure_and_close_analogues_withheld` | Also remove references for the specified close structures | Also remove those analogue structures; the threshold and fingerprint are explicit |

Choose reference subsets by one frozen random permutation after query/twin removal. The one-reference subset is
contained in the three-reference subset, which is contained in the ten-reference subset. Keep the same decoy references
within a paired comparison and report actual retained target-reference counts. The ordinary availability view retains
zero-reference molecules in its full result; the conditional “at least one surviving reference” result is labelled
and reports its own denominator. Such molecules cannot support a claim about successful reference transfer.

Under `structure_available_no_reference`, independently sourced PubChem/COCONUT structures and annotations remain
legitimate. Remove the target's library-only entries; recompute `in_library`, library counts, composite `biological`
flags and every feature derived from the visible references. Do not zero independent literature or taxonomy evidence.
Report independently-available, library-only and unresolved target groups separately. The independent subgroup measures
identification with a known structure; the full population also measures lack of coverage. Changing a “tier” flag on
the answer after candidate retrieval is insufficient.

The current index merges source flags by OR and documentation counts by maximum. Preserve the contributing source
records in the new view compiler so it can distinguish independent public evidence from removed library evidence.
Where the aggregate cannot be reconstructed from surviving sources, mark that feature's provenance unresolved and
omit it from the audited condition until resolved. Do not guess its allowed value from the answer's class. Ordinary
operational reads can still use the original index, with their different visibility stated.

Under `structure_withheld`, remove matching identities everywhere: charged/protomer/tautomer aliases admitted by the
metric, index rows under every formula, additional structure pools, direct spectrum lookup, fingerprint/embedding
lookup tables and any enumerated product cache. A generator may independently reconstruct the right answer from
permitted inputs; its training/derivation exposure is audited separately. This is simulated absence even when the
molecule really exists in PubChem.

A genuinely database-absent natural-product result additionally needs measured spectra, authenticated structures,
absence against declared sufficiently complete snapshots, and an auditable exposure history. None of the new names
certifies that automatically. If no qualifying cohort is found, the report says that this question is unmeasured.

For analogue sensitivity, initially record stereo-free Morgan radius-2, 2,048-bit Tanimoto at threshold 0.7, matching
the archived diagnostic. Give exact-only and radius results side by side, with nearest-permitted-neighbour distributions.
This is a defined distance experiment, not a biological novelty threshold. It must not stand in for a family training
split, and adding a stricter threshold requires a separately named view.

### Apply restrictions before formula selection

The current runner restricts formula scoring to `index/formula_keys.npy`, then hands on the best formulas with known
structures (the first twenty when this note was written; since 12 November 2026 as many as keep enough probability,
which itself counts each formula's known structures: `pipeline/formula_to_isomer/README.md`). A withheld target may be
the only structure under its formula. Consequently, masking the final candidate table after retrieval leaves earlier
stages using forbidden availability information and may change which formulas should have been selected.

Compile a consistent allowed index view for every condition, with its own surviving formula-key set, candidate rows
and recomputed evidence fields. Formula scoring, formula selection, isomer lookup and ranking all use that same view.
No training or inference cache may be reused across different visibility identities unless its declared dependencies
prove that it is unaffected. Cache keys include source snapshots, model/configuration, query view and visibility view.

A practical first implementation can enumerate formulas from label-free queries, then have a trusted view compiler
materialize the permitted rows for the union of **all enumerated formulas**, not just an initial top twenty. This
bounds copied index data without preselecting the answer or inheriting an unmasked top-k result. Larger runs can use a
filtered index interface with identical semantics. Do not make a full 90-million-row index copy per molecule.
The model-facing interface exposes allowed entries and formula keys, not the removed answer keys or the condition.

The visibility builder and judge may read labels. The predictor receives opaque case IDs, query columns, allowed
lookup data and the model. Source labels, true novelty classes, accepted structures and removal receipts remain on
the judging side. This is a data-access contract; it need not introduce a new deployment sandbox.

## Training splits and exposure

The same molecule must have one global identity group across source datasets. Copies, aliases, all spectra, augmented
queries, candidate-list variants and fitted-feature labels inherit its assignment. Overlapping datasets may report
separate source views, but any combined metric deduplicates by molecule and declares how its query bundle was chosen.

| Read | Training exclusion | Interpretation |
|---|---|---|
| Molecule-held-out | All evaluation molecule groups across every training source | Transfer to another molecule, with familiar sources/families potentially present |
| Source-held-out | The original study/collection and all evaluation identities wherever copied elsewhere | Transfer across acquisition/source domains |
| Scaffold-held-out | All training molecules in the frozen scaffold groups of the evaluation targets | Transfer beyond those structural scaffolds |

Use five globally assigned molecule folds for development, balanced as feasible by source, mass band and independent
structure availability. Choose the seed and balancing procedure before model scores are read. Use inner development
splits for stopping and hyperparameters; outer-fold predictions are used once for the stated comparison. A later
choice informed by all outer scores makes that collection development evidence, not a fresh test.

Source groups refer to the originating experiment, not the host website: a MassBank record copied into MoNA is one
source acquisition. Start with leave-one-source-group-out experiments on the public collection. When source links
are unresolved, mark the transfer claim unresolved instead of treating host names as independent. Exclude held-out
identities from every other source even if their source group differs.

For the scaffold read, freeze the RDKit Murcko definition/version and connect shared accepted-identity scaffold
groups. Report group-size concentration. Treat acyclic molecules as one conservative group for the initial scaffold
experiment; report that group separately because an empty scaffold does not imply one chemical family. Five balanced
folds may be impossible for a highly concentrated dataset. Publish feasible groups or a separate leave-group-out
result rather than splitting a group to obtain the requested fold count. Source and scaffold reads remain separate;
a joint union can collapse the whole dataset through connected sources and families.

For each model component, record exposure to paired spectra/structures, reranker labels, fitted fragment statistics,
validation/model selection, structure-only pretraining, sampled negatives and generator rules/corpora. For a strict
molecule/scaffold read, remove the prohibited identities/families from those fitting inputs before training; lookup
availability is then governed independently by the visibility condition. All feature fitting and learned mass/energy
corrections follow the same fold boundary. Record actually consumed populations where the trainer can provide them.

An existing checkpoint trained on the newly enrolled molecules does not become held-out by hiding its library rows.
Report it as `known_training_overlap` or `exposure_unknown`; compare audited components on the common clean subset as
an additional result, showing both subset size and the full operational result. Source-disjoint fresh training may be
needed to support a clean transfer claim. GPU training remains on Modal.

The 488 final-holdout identities remain protected everywhere under [AGENTS.md](../../AGENTS.md), including new source
imports and negatives. CASMI remains an explored external check rather than a routine fitting pool. This design
neither releases either population for training nor changes the final submission policy.

## What every evaluation reports

The primary unit is a molecule. Freeze its denominator before pipeline execution. Empty-after-cleaning queries,
missing candidates, unsupported adducts and other recoverable processing failures contribute zero; their counts and
reasons are also reported. A malformed submission that violates the organiser's rules is a failed run, not a zero-score
model. Use the organiser metric, with versioned identity behaviour and multiple-answer tests.

| Measurement | Denominator and interpretation |
|---|---|
| Formula enumeration recall | All enrolled molecules; answer formula enumerated under the declared neutral-form convention |
| Formula selection recall at k | All enrolled molecules; distinguish unrestricted formula ranking from ranking restricted by the allowed structure index |
| Candidate recall | All enrolled molecules; an accepted identity occurs in the candidates actually handed to the next stage |
| Conditional ranking MRR | Only molecules with an accepted retrieved candidate; explicitly conditional and accompanied by their count |
| Final MRR at 25 and hit at 1/5/25 | All enrolled molecules, using the exact submitted ordering and missing-row semantics |
| Coverage and cost | Acquisition/cleaning failures, reference availability, candidate-count quantiles, stage runtime and model/source identities |

Report paired differences with a molecule-cluster bootstrap: all conditions and query variants of a molecule stay
together in each draw. Include a scaffold-cluster sensitivity interval where enough independent groups exist and
report that group count. Neither spectra nor repeated conditions are independent observations. A broad fixed
leaderboard noise threshold is not a decision rule; uncertainty belongs to the actual comparison.

The primary dashboard has named rows for Enveda, plant standards, each public source and CASMI, under explicit
visibility and query conditions. GNPS stress and calculated-precursor diagnostics have separate tables. Show both
micro-averages and equal-source summaries for public sources, with their weighting definitions. Avoid a result in
which thousands of related GNPS products overwhelm the small instrument-matched set.

Always stratify by precursor origin, query-count band, ion mode, adduct availability, mass, source, structural
availability, literature-count band and nearest-permitted analogue distance where the sample supports it. Small cells
show counts and wide intervals or descriptive results; do not make unstable cells into automatic pass/fail gates.
Compare mass-only and spectrum-blind structure-prior baselines against spectral methods using the same candidates
and denominator. Conditional ranking alone cannot establish end-to-end improvement.

Optional novelty-mixture tables combine the named condition means under explicitly hypothetical weights, including
corners and intermediate mixtures. Show the same scenarios for both methods and their paired differences. The old
20/40/40 mixture, a uniform mix, or a literature-count reweighting is not a measured test distribution. In particular,
the reranking design's user-set `q = 1/3` is a candidate prior setting; this evaluation design neither changes it nor
interprets it as a test novelty share. Report effective sample size when weighting concentrates on a few molecules.

## Artifacts and integration boundary

The proposed implementation belongs in `pipeline/evaluation/` and imports `clean/` and other new-pipeline modules,
not the archive. Archived designs and records are evidence, and the old frozen final identity list remains a data
input. Reuse compatible contracts from the isomer ranking work when it lands; do not prescribe its model internals.

```text
pipeline/evaluation/                         proposed implementation
  definitions/                               source membership, query and condition specifications
  catalog.py                                 source census and raw acquisition provenance
  enrollment.py                              identities, eligibility and exclusion reports
  splits.py                                  molecule, source and scaffold assignments
  views.py                                   query selection and allowed reference/index views
  run.py                                     orchestrate existing stages against one frozen view
  judge.py                                   organiser scoring, stage recall and paired reports
build/evaluation/<dataset>/<definition_hash>/ derived datasets, separate from build/benchmark/
  manifest.json
  population.parquet                         judge-side labels and frozen denominator
  acquisitions.parquet                       source locators, field origins and query selection
  splits.parquet                             global identity assignment and source/scaffold groups
  queries/<query_view>.parquet                source spectra in the query schema
  views/<visibility_hash>/                    allowed index/reference artifacts
  runs/<run_hash>/                            predictions, traces, metrics and provenance
pipeline/results/evaluation/                  concise future records and reporting scripts
```

The manifest binds raw source hashes, catalog version, identity/scorer version, eligibility rules, excluded protected
identities digest, source/scaffold mappings, query selection, database snapshots and visibility definitions. Record
parent datasets and exact membership for every restricted view. Population rows have stable opaque case IDs,
global identity groups, accepted structures, source/collection, mass scope, documentation/database strata and exposure
history. Model-facing query files contain only the competition query schema and opaque IDs.

Training records bind a model to its input/split/feature provenance. Run records bind the model and configuration,
allowed view, query view, source/runtime versions, full population, stage outputs and submitted lists. A changed
source, selection rule or mask produces a new definition/view hash. Completed results are not overwritten.

The runner calls the evolving `pipeline/run.py` and submission stages through a small adapter using explicit paths.
The adapter must support all enrolled IDs even when no query or candidate survives, preserve the serving path's
fallback and formatting behaviour, and keep diagnostics from changing predictions. Full-path inputs allow another
worktree to reuse read-only source/index assets. Use the main checkout's `.venv/bin/python` with `-I`; create no
symlinks or duplicated environments. Derived outputs belong to the new worktree's own `build/evaluation/` directory.

## Build sequence

1. **Census and identity registry.** Re-read source inventories, map original studies and fields, record label
   quality, recover raw locators, audit protected identities, and produce proposed counts. Freeze definitions only
   after reporting overlap, missing fields, label uncertainty and precursor provenance. No model score selects membership.
2. **First raw datasets.** Build Enveda and CASMI bundles, with TIMS Bench as its explicit conditional supplement.
   Validate the denominator and three-spectrum/full-bundle views. Establish label-free processing and permitted
   identity matching using the new pipeline's contracts.
3. **Public natural products.** Enroll the initial catalog sources without the old COCONUT/multiple-library filters.
   Publish source and structure-availability counts. Produce the measured/calculated/uncertain mass views and molecule
   folds. Audit existing checkpoint exposure before calling a result held-out.
4. **Visibility and transfer.** Implement reference thinning, absence of target references, structure withholding and
   consistent formula/index restriction. Add source/scaffold experiments; keep radius tests explicit. A strict model
   transfer experiment can require fresh training and is separate from dataset construction.
5. **Stress and reporting.** Build GNPS source/chemistry groups, add optional precursor perturbations, and publish the
   named dashboard and hypothetical mixture comparisons. Confirm that dataset/query/condition changes never silently
   change the primary denominator.

There is no requirement to move old files, rerun old models, rewrite old results, or make the old benchmark commands
accept the new names. Both collections can coexist. The reranking/submission work can finish against its existing
inputs, then adopt the new runner through the integration boundary above.

## Acceptance checks for implementation

These are proposed checks for the future builder and runner, not claims that they already pass.

- Rebuilding from fixed inputs reproduces identities, acquisition choices, nested reference subsets and split hashes.
  Census accounting covers every source label and every exclusion, without selecting on a model's success.
- No protected final identity or equivalent accepted alias appears in any new dataset or fitting/negative population.
  Molecule, source and scaffold exclusions hold across copies and every fold-dependent fitted feature.
- Query files contain no answer structures, true mass/formula, novelty labels or answer-derived diagnostic fields.
  An independently maintained enrollment/label table cannot change predictions for an unchanged permitted view.
- Query acquisitions and verified copies are absent from references; retained reference counts are computed after all
  exclusions. Near-identical legitimate acquisitions are distinguished from export copies using source evidence.
- Class-2 simulation removes library-only target entries and derived membership evidence while preserving independently
  sourced structures. Aliases in unrelated source keys cannot bypass the restriction.
- Withholding the sole structure under a formula removes that formula from the allowed key set. Enumeration-union
  materialization and a full filtered-index implementation produce the same selected formulas and candidates.
- Cached predictions/features from a different query, allowed view or model are rejected. A traced and untraced run
  produces identical submitted lists.
- Every enrolled molecule is accounted for, including an unusable query, no candidates and a missing submission row.
  Valid misses score zero; invalid submission formats follow the organiser's failure semantics. Accepted alternatives,
  tautomer identity, duplicate guesses and the 25-guess boundary match the pinned metric.
- Calculated precursors never appear in the measured-calibration population. Answer-inferred adducts and mass-selected
  scans carry their selection limitations. Perturbations are reproducible and calibrated only on the fitting fold.
- A reference-available/library-search baseline behaves differently from its no-reference condition; a pure lookup
  method cannot recover a fully withheld accepted structure. Generated correct structures remain scoreable.
- Training exposure, reused historical results and unsupported independence claims remain visible in every comparison.
  A reported clean subset names its exclusions and denominator, and never replaces the full operational result silently.

## Evidence and remaining design choices

The [reproducible composition audit](../results/evaluation_design/scripts/audit_legacy_sets.py) and its saved JSON
supply the counts at the start of this design. The [precursor analysis](../results/formula_rank/scorer_rank.md),
[cleaning implementation](../../clean/convert.py), [TIMS Bench source adapter](../../clean/sources.py),
[BOKU catalog entry](../../other_data.md#boku-flavonoid-and-prenylated-flavonoid-library) and
[CASMI extraction](../../clean/casmi2022.py) supply the field-provenance distinctions.

The archived [raw competition judge](../../legacy-pipeline/docs/evaluation/competition-judge.md),
[training/source lineage design](../../legacy-pipeline/docs/evaluation/competition-lineage.md) and
[class-3 evaluation review](../../legacy-pipeline/docs/evaluation/class3-evaluation.md) already identify several of
these problems. They are design evidence; their smoke-tested adapters do not constitute a complete new dataset or
an independent natural-product benchmark. The current [isomer ranking design](isomer-reranking.md) provides the
integration context, particularly documentation bias and its fixed candidate prior.

The first census must resolve three practical choices: how many distinct authenticated public molecules remain after
identity and source reconciliation; which acquisitions have independently supported measured precursors/adducts; and
which source/scaffold splits have enough independent groups to be useful. Those determine final sizes and feasibility.
They do not postpone the naming, population, visibility or reporting decisions above. No held-out score or new
submission is needed to settle them.
