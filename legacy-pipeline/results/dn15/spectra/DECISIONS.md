# DN15 spectra: three fixed experiments

Decision timestamp: 2026-11-07T15:25:06.587828+00:00. Base `1898952418274ae2645b4098279dc83132a6f771`.
Owner `dn15-spectra-agent`, branch `lab/dn15-spectra`. Selection is delegated by
the user. Discovery began at 15:07 UTC and included historical results, both
scout reports, clean-input/visibility audits, code inspection and synthetic
construction/feature tests. No candidate comparative DEV read has occurred.

## Population, baseline and boundaries

Each arm is read once on all 2,146 DEV molecules (894 would-be A, 242 would-be B,
1,010 harder would-be 3), under exact class3 and radius t=.7. The radius uses the
pinned depth1000 post-filter approximation, not a fresh exhaustive search. Every
report includes each group's full per-molecule nn_lib values and histogram.

Use the frozen round10 `mass_feasible` control, preserving every <=300 baseline
candidate and its provenance unchanged. The historic exact/radius MRR is
0.05079/0.03001. Reproduce all 4,901 control counts/reach before interpreting any
arm; if scoring is triggered, reproduce its saved feature/probability and
selection results too. v20 pool-only reach is structurally zero under these
masks, and its full fit is in-sample on DEV. Insertion costs use the existing
609 held-out crossfit2 predictions, five overlapping groups and the unchanged
published rule (threshold .02, slots 2/5/10). Torch numerical threads stay four
inside CPU affinity 9–11; process defaults use all three assigned CPUs.

`inputs.json` pins historical jobs, deep tables, model, embeddings, donor SMILES,
query rows and prior results. Jobs' answer/group/cost metadata stays in an
evaluation-only parquet. Worker payloads contain only query mass, cleaned
spectra, visible reference structures/similarities and observed spectrum count.
The generator accepts only `Query(mass, relatives, spectra)`. It cannot read data
files. Radius hiding and aliases belong to the evaluator and are audited before
serialization. Query spectra/twins are excluded from historical reference
retrieval; near-duplicate query exports cannot supply two consensus votes.

No true formula, answer fragments, answer fingerprints, oracle donors, fitted
new representation, negative pool, final/CASMI/confirmation metric, downloaded
checkpoint or new source is used. Final IDs are read solely for exclusions.
Fragment vocabularies are rebuilt within each query's visible donor set and
released afterward. No shared checkout, branch, input or serving code is edited.

## Shared fixed assembly grammar and budget

Fragment donors: first 80 visible spectral relatives, keeping original ranks;
no truth- or formula-based parent selection. Neutral, single-component donors of
at most 64 heavy atoms; remove stereochemistry and canonicalize before indexing
bonds. Single, acyclic heavy-atom bonds only, first 24 in canonical atom/bond order.
One-port pieces come from one cut; two-port pieces from the first 64 lexicographic
pairs of eligible cuts. Keep pieces with 2–48 heavy atoms and mass below precursor
neutral mass. Deduplicate pieces by canonical dummy-atom SMILES, retaining all
visible donor witnesses; cap each one-/two-port vocabulary at 2,400 by best
relative rank then SMILES. This is a local cut graph, not BRICS recombination.

Dummy atoms preserve the original hydrogen count. Joining ports sums the piece
masses; accept only fully connected, sanitized, charge-neutral products with no
remaining dummy and <=5 ppm precursor error. Require at least two visible donor
keys across the selected pieces. Exact competition metric keys deduplicate
products; evaluation separately requires the official heavy composition check.
No answer identity guides ordering, truncation or attachment enumeration.

Spectral constraints use the existing frag2 feature extraction from already
cleaned rows: top 40 fragment-region peaks, 1% of base intensity, square-root
weights, precursor minus 1.5 Da. Singly charged single-molecule adducts only;
positive/negative proton carriers and the existing Na/K retained-carrier
alternatives, H shifts -1/0/+1. Ion matching tolerance max(5 mDa,10 ppm).
Multiple plausible structural fragments may explain a peak; these are hypotheses,
not observed atom annotations or a learned subformula assignment.

**New-product output budget is 1,200 metric keys in addition to the full baseline
(up to 1,500 candidates total).** Raw coverage means all unique valid products
within the fixed search budget, not an unbounded search. Remove keys already in
the baseline before applying the new-product cap. Order new products by descending
observed support, best anchor relative rank, then canonical SMILES. Distinct
traces for the same key merge; the original baseline's candidates/provenance stay
unchanged. Record search/vocabulary/output saturation separately.

The search is deterministic, no stochastic generation. Seed 20261107 is fixed for
4,000 paired molecule bootstrap replicates. Intervals are descriptive and
unadjusted for this 15-arm adaptive round; there is no independent confirmation.

## S1 — complement

Hypothesis: two query-supported complementary fragments can assemble a structure
that a single-relative edit table cannot reach. Select up to 256 one-port pieces
with observed fragment-ion support. Pair only pieces whose masses sum to the
precursor within 5 ppm; both need distinct supporting observations (one ambiguous
peak cannot count as both fragments). Join their ports. Limit 6,000 attempted
complete assemblies. Support is the sum of each fragment's per-spectrum maximum
matched weight, averaged over distinct usable spectra.

This is new topology generation from peaks and two donors, unlike the old
fragment-preselection reordering of the same local-edit products. It is the
scout's S1 idea implemented through exact masses of allowed structural fragments,
without an unrestricted formula-enumeration stage.

## S2 — loss_paths

Hypothesis: a consistent observed low→high→precursor path identifies a sequence
of attachments, reaching products beyond independent complementary pairs.
Select up to 128 observed one-port anchors. For every anchor ion, consider higher
peaks in the same spectrum, with the same carrier and H-shift hypothesis. Match
the peak difference to a two-port bridge with <=14 heavy atoms, tolerance
max(10 mDa,10 ppm times the sum of both peak masses), and verify the resulting
intermediate ion within the ordinary single-peak tolerance. The terminal
one-port piece must exactly fill the remaining precursor mass. A terminal peak
is not required. Enumerate both bridge-port orientations.

For each observed edge use at most 32 matching bridges by donor rank/SMILES and
64 mass-compatible terminals by observed support/rank/SMILES. Visit anchors by
support; anchor observations and high peaks by weight, with deterministic ties.
Limit 2,048 distinct anchor/bridge intermediates and 12,000 complete attempts.
Support is low-peak plus high-peak weight plus terminal spectral support. This is
a three-piece topology search constrained by a measured relation, not three
settings of S1. Rearrangements and real fragmentation paths outside these simple
mass relations are an explicit limitation.

## S3 — consensus_core

Hypothesis: a core independently supported in multiple query spectra can be
retained while reconstructing two substituents from visible fragment donors.
Choose up to 128 two-port cores with >=6 heavy atoms, 25–85% of precursor mass,
and fragment-ion support in at least two distinct usable spectra. Sort by number
of supporting spectra, support, donor rank and SMILES. Query spectra may differ
by energy or adduct; carrier conversion is per spectrum. Require one of up to
256 observed one-port tails; search up to 64 second tails filling residual mass.
Enumerate both core-port mappings; limit 12,000 complete attempts. Score support
as the sum of core and both tails' per-spectrum evidence. Queries with fewer
than two distinct usable spectra produce no new candidates, by design.

Unlike S1 this preserves an internal two-attachment region and reconstructs two
sides; unlike S2 it uses evidence across spectra rather than a same-spectrum
path. It adapts the scout's S3 suggestion to a two-port core instead of a one-cut
remainder replacement, making a more substantial topological change.

## Conditional scoring, provenance and failure policy

If an arm adds any raw or capped exact/radius reach, generate its class1 cost
jobs and run the frozen channel on its changed candidate sets. Reachable C3
lists and all changed cost lists require scoring; structurally unreachable
non-cost lists can have RR zero without inference. Unchanged lists reuse the
pinned baseline after control parity. A full-coverage null completes a missing-
structure experiment; do not claim its MRR or insertion cost was measured.

New provenance describes an actual derivation from the anchor donor: cut-retain
then one attachment (S1), cut-retain then two attachments (S2), or double-cut-retain
then two attachments (S3). Count products per anchor/sequence over the sanitized
search result before output capping. Secondary donors remain in assembly traces;
they are not fictitious independent whole-product derivations. These preserve
the shared feature meanings; new operation sequences use the frozen default edit
prior. The frozen tree was not fitted on these operations, so probability
calibration/transfer is uncertain. Do not fabricate chemistry priors or feature
values. Historical merge parameters are read at their manifest hash
`5a1e7fdebacb6def8cac2d304e51a08ac0523834c5c8edac69c766f3351e9731`.

The manager's pre-read encoder audit flags possible inherited alias-negative
exposure in 21 would-be-A DEV molecules. Generation is independent of that
encoder. Any frozen-ranking report will show the whole panel as exposure-affected
and additionally the predeclared 2,125-ID conservative alias-clean subset (all
1,010 hard molecules remain). Costs are also restricted to these IDs for that
secondary report. The subset addresses this alias screen only and does not
establish complete training-provenance cleanliness. Pin the manager audit and ID
file in `model_provenance.json` before the first arm read.

No chemistry fallback or post-read retuning is authorized by this decision. An
interrupted process may resume byte-identical per-query checkpoints with pinned
source/decision hashes. A provenance/runtime defect is preserved as a failed
attempt and corrected only if it leaves the declared candidate unchanged; a
changed mechanism would need a separately dated failure/replacement declaration.
No GPU job is needed (cost $0). Keep CPU work private and stay engaged until all
three trials and conditional follow-through finish.

## Evidence and sources

Report raw/capped metric-key + composition reach, retained baseline answers,
valid candidates, query coverage, candidate counts, all budget saturation, runtime,
per-molecule deltas and bootstrap intervals for A/B/hard, exact/radius. Scoring,
when triggered, includes final MRR and crossfit insertion costs, separately from
coverage. Keep every completed evidence file immutable.

Historical: `results/c3_novel30/README.md`, `results/rounds/c3-novel30.md`,
`results/rounds/c3-round11.md`, `experiments/c3r10-fragment-preselection.md` and the
scout's `preliminary.md` and `README.md`. Discovery details: `DISCOVERY.md`.
Primary sources: [MADGEN paper](https://arxiv.org/abs/2501.01950) and
[official code](https://github.com/HassounLab/MADGEN),
[FRIGID official corrected code](https://github.com/coleygroup/FRIGID),
[MIST-CF paper](https://arxiv.org/abs/2307.08240),
[SIRIUS 4](https://doi.org/10.1038/s41592-019-0344-8).
These supply algorithmic motivation; no published performance is claimed here.
