# Frozen splits, actual training lineage and inference diagnostics

These additive contracts support the raw competition judge. They do not change
`champion.json`, the old metric/suites, or final/CASMI authorization. Existing
natural-product and multiplex sources remain explored development evidence.

## Frozen membership

`lab competition freeze-split --records members.json --source-history history.json
--mode joint --output split.json` writes `competition-split/v1`. Records contain
`molecule_id`, accepted `smiles`, `source`, optional `molecule_key`/`aliases`, and
optional `partition` (`train`, `development`, `confirmation`). Enrollment's
`split` field is also accepted. Unassigned connected groups are deterministically
hashed with the frozen seed and fractions. The source history is a hashed input;
its statuses are `explored`, `trained`, `unknown`, or `unseen-declared`.
Explored/trained sources cannot be assigned confirmation. Unknown or merely
declared unseen history never establishes confirmation eligibility.

Metric keys use the pinned organizer adapter. Metric aliases and repeated molecule
IDs stay together. `source` blocks sources; `family` blocks chemical families;
`joint` takes both transitive unions. Membership records separately retain
`population_unit`, `family_ids`, `family_cluster`, `source`, `split_group`, and
`partition`. Family tokens use the frozen RDKit Murcko scaffold definition; all
acyclic structures share one conservative block. Overlapping accepted family
lists form a transitive family cluster, independent of source blocks. This is a
scaffold split, not a claim of a particular fingerprint distance. Source shift,
scaffold disjointness and permitted-pool analogue Tanimoto remain separate fields.

`build-panel --split split.json` verifies the enrolled metric identities and
heldout membership. Only the opaque split identity enters serving; full membership
and family/source labels stay with the judge. Existing development enrollment
cannot be relabeled as new independent chemistry. Naturally absent panels require
a sealed `competition-cohort/v1` bundle with bound measurements, source history,
structural-authentication evidence and complete declared reference universes;
`independent_absence='verified'` alone is rejected. Consistency of evidence is not
independent authentication. No new eligible independent cohort is supplied here.

## Training receipts

`competition-training/v1` records components independently, with exposure kind,
identity domain, availability and actual populations. Paired spectrum/structure
supervision, structure-only negatives, reranker labels, fitted-feature labels,
upstream pretraining, generator derivation and model-selection labels are distinct.
A record of eligible structures is explicitly `eligible-not-consumed`.

The active `fit` and `stack_fit` stages now record actual post-filter frame IDs,
positive candidate keys, consumed negative candidate keys, input hashes,
source/runtime identities and model-selection exposure. JSON model metadata
contains a receipt bound to the model content excluding that receipt; optional
`lineage` output binds the complete model bytes. Absent allowed IDs are never
reported as trained. `stack_fit` passes actual frame IDs into its numerical tier.
Ordinary and regrouped populations must agree.

Optional `split` input enables the new protocol. `split_policy=reject` fails on
heldout supervision before fitting; explicit `filter` removes those query rows.
Candidate negatives must still resolve to training identities, including metric
aliases. Unknown identities fail closed. Fixed-round `fit` uses frozen split
groups for folds. Label-fitted features require model-bound fold and refit
receipts tied to consumed feature bytes, audited before the first fit. The legacy
stack fitted-feature protocol remains numerically unchanged and is unsupported
under the new clean split. Legacy stack folds also reject multiple alias IDs
of one molecule; fixed-round fit groups them. Legacy feature declarations alone
remain unknown.

`ranker.train.Config.split_manifest` enables frozen membership in representation
training. Benchmark exclusions still apply; train and development membership
replace the random split. Fingerprint and polarity filters precede the recorded
eligible corpus. Clean negatives admit registered train identities only;
confirmation/unregistered structures also leave validation candidate windows.
Actual successful hard-negative fingerprints, in-batch negatives, sampled
positives, spectrum-store rows, validation candidates and validation rows are
recorded at consumption sites. `best.pt.training.json` and
`last.pt.training.json` bind their own checkpoint bytes and optimizer/epoch
cutoffs. An earlier best checkpoint does not inherit later gradients. The best sidecar is finalized with all validation observations used to choose it,
while preserving its gradient cutoff and cutoff-only validation snapshot. The
final run record also links those selection observations.
This adds receipts to new runs; it does not reconstruct existing checkpoints.

Prediction accepts `--training-receipt` (repeatable) only for consumed model bytes.
The sealed prediction includes `lineage.json` and its identity. Used opaque
weights, installed NP/SA corpora, fitted fragment-loss populations and generator
edit derivation remain unknown without actual records. Components a method does
not use are marked `not-used`; supplying unused checkpoints is rejected.
Content binding establishes consistency, not a digital signature or independent
proof that a producer truthfully recorded every upstream dataset.

## Inference traces and judge diagnostics

`predict.run.predict(..., trace_path=...)` optionally records truth-free
`competition-trace/v1` JSONL events. The competition adapter enables tracing and
seals its identity. The serving process accepts no answers or novelty labels.
Trace strings retain serving order, duplicates and invalid values; tracing never
canonicalizes them or alters the predictor's metric memo/RNG.

Merge windows record fingerprinted retrieval candidates before and after their
keep limit, library hits, reranker candidates, the pre-insertion list, selected
and inserted generated structures, and the exact submitted top 25. Generation
records the generator's returned candidates before/after the preorder cap. The
earlier relative and edit-product caps remain explicitly unknown; this is not an
exhaustive generation trace. Simple retrieval's earlier internal limits also
remain unknown. Absent generation is `not-run`; an uninstrumented boundary is
`unknown`, never an observed zero.

The judge alone joins accepted structures. `diagnostics.parquet` and result JSON
report stage coverage, covered-only conditional MRR, unconditional full-population
MRR, candidate-limit/ranking/insertion failures, counts/timing, and availability.
Class1/2 harm includes both the baseline-relative delta and the within-method
pre-insertion delta. Oracle outputs are separate and currently not run.
The entire final trace list must equal the submitted list, even when two lists
have the same rank/MRR. Missing rows retain zero score in the full denominator.
The paired bootstrap clusters by `population_unit`, with a separate family
sensitivity result. Cross-case aggregation must join shared identities and family
tokens again; spectra and repeated conditions are not independent observations.

The staged adapters are `labtools.stages.competition:split`, `:panel`, `:predict`
and `:judge`; split and lineage are optional inputs on the existing stage graph.
The task recipe uses its own checkout paths and preserves earlier receipts.
The full 93-million-row unbounded pool operational check remains pending.
