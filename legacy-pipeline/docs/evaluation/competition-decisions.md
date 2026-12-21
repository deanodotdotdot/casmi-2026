# Frozen manager decisions, historical calibration and future confirmation

The opt-in competition path returns `promote`, `reject`, or `inconclusive` for a
specified estimand. It preserves the existing dev-v2/champion policy. A completed
run, a development selection and verified transfer are distinct fields. Neither
result changes the champion or authorizes a submission. See [POLICY.md](../../POLICY.md).

## Predeclare before prediction

[`competition-decision-v1.json`](../../suites/competition-decision-v1.json) fixes a
0.01 MRR worthwhile gain on the natural-product development panel, separate 0.01
worthwhile independent-class3 gain for a transfer claim, and 0.01 noninferiority
margins for class1/2 and both regrouped-B conditions. These are explicit initial
manager design choices, not thresholds estimated to fit a hidden test. A method
change cannot alter the sealed policy used by that run. Retrospective calibration
is marked seen evidence and cannot become a prospective result by resealing it.

`competition-decision-policy/v1` binds the specification, base revision, planned
comparison, exact judge case set, common split, metric, both method/code/model
records and evidence mode. Freeze it before predictions. The generated graph
makes policy a dependency of both predictors. Predictors check planned assets
before execution and seal the policy identity. The judge rejects a different
policy or method before reading answers. Existing imported lists can only enter
this workflow as retrospective calibration.

`decide` verifies original judge/prediction/evaluation bundles, exact cases and
populations, full ranked lists, paired ranks (recomputed with the pinned metric),
trace bindings and both methods' consumed-data lineage. Missing, duplicated or
contradictory evidence is an error. Missing scientific groups or unsupported
replication produce `inconclusive`, rather than an empty/NaN pass. A scientifically
ineligible run may still demonstrate a clear failure of a declared development
objective; such rejection does not establish hidden-test harm.

## Estimands and uncertainty

Within each declared group, repeated conditions/acquisitions of a molecule are
averaged, then molecules receive equal weight. Across all cases, shared molecule
identities and transitive family/source tokens are reunited before resampling.
Source and family are separate sensitivity axes. Each draw samples entire
connected components and divides summed effects by the sampled molecule count;
it never silently switches to equal-source averaging. Every molecule remains in
the denominator, including retrieval misses. Group selectors can include
condition, panel kind, would-be status, refs and regrouping; unavailable metadata
cannot silently qualify a row.

The bootstrap seed, count, minimum independent clusters, axes and multiplicity
are frozen. Bonferroni tails cover planned comparisons × declared groups × axes.
The initial template requires four clusters per axis. Intervals are approximate
cluster-bootstrap sensitivity, not a guarantee with four sources or a model of
unknown competition composition. A source-specific gain is not evidence for an
unseen source population. Unchanged guardrails pass noninferiority when their
bounds satisfy the declared margin. A positive primary gain is separately
required. Exact same-method/no-change comparisons reject a positive worthwhile
gain objective; this is a null check, not new transfer evidence.

Transfer also requires a worthwhile gain in its explicitly isolated independent
class3 estimand, sufficient replication there, raw-serving and trace evidence,
complete nonoverlapping consumed training/model-selection populations on both
sides, artifact-bound cohort evidence and a completed prospective read receipt.
A tiny unused independent side panel cannot unlock a proxy-only transfer claim.
The current legacy checkpoint/prior/generator lineages remain unknown. No eligible
new independent measured cohort is supplied, so current smoke runs cannot pass.

Mixtures accept only finite nonnegative weights summing to one. They report
assumed projections separately from measured group effects. The break-even report
solves `p*g + (1-p)*h = 0` for positive class3 gain `g` and negative class1/2 delta
`h`, explicitly using the worst observed required guardrail as its latter
assumption. The historical class3 helper's new `normalized-ratios/v2` output
normalizes its old ratio grid and writes a different filename; old evidence is
untouched. Below the recorded 0.03 public resolution, differences are unresolved.

## Current-checkout run

Use the interpreter printed by `lab bootstrap`. Generate into a fresh private
path; local source/spec paths point to the checkout running the command, while
scientific data resolve through the assignment's read-only input root:

```sh
python lab competition recipe --output build/lab/my-decision.json --name my-decision
python lab plan --experiment build/lab/my-decision.json
python lab run --experiment build/lab/my-decision.json
```

This bounded graph uses the same two explored NP development molecules, four
threads, the declared NP library restriction and 25-ppm pool windows. It runs
`enroll → split → panel → policy → baseline/candidate → judge → decision`.
`labtools.stages.competition:policy` and `:decision` add the new contracts. Policy
inputs support common assets plus `candidate_`/`baseline_` overrides for
`merge_params`, `checkpoint`, `glacier`, and each `*_lineage` receipt; an override
wins over its common default. Decision forwards optional `cohort` and
`confirmation` evidence. Old
recipes remain historical. The generator never resolves source files in an old
worktree. The full 93-million-row pool remains operationally unvalidated.

For multi-case CLI use, `freeze-policy --spec SPEC --bindings BINDINGS --comparison
NAME --base-revision REV --output POLICY` accepts `{"cases": [judge_directories],
"methods": {"candidate": planned_record, "baseline": planned_record}}`. Obtain
registered-method records with `benchmark.competition.serving.planned_method`.
`decide --policy POLICY --records RECORDS --output DIR` accepts a list of objects
with `judge`, `candidate`, `baseline`, `evaluation`, and optional `cohort` bundle
paths. One common frozen split registry must cover all cases. Initial stage
adapters expose a single-case convenience graph; CLI decisions support multiple
cases with cross-case dependence.

## Honest retrospective replay

[`competition-replay-v1.json`](../../suites/competition-replay-v1.json) registers
library, router, selected regrouped-B, poolstruct, generated-edits and tier-C
interventions, plus a same-list null. Selection reasons point to recorded final
choices. Summary imports retain source hashes, missing artifacts and comparability
limits. They do not invent a historical baseline or claim a raw pipeline replay.

```sh
python lab competition replay --registry suites/competition-replay-v1.json \
  --input-root /path/to/read-only-data --output build/lab/history-import
python lab competition replay --registry suites/competition-replay-v1.json \
  --input-root /path/to/read-only-data --intervention tierC --output build/lab/tierc-rescore
python lab competition replay --registry suites/competition-replay-v1.json \
  --input-root /path/to/read-only-data --intervention no-change --output build/lab/null-rescore
```

Rescoring uses retained full lists, filtered to frozen DEV IDs before format/
metric work. Answer parquet reads are filtered to the same IDs. Missing submitted
DEV rows remain misses. Old masks, traces and training hygiene are never declared
equivalent to the modern physical-view adapter. Source/family metadata can be
reconstructed for this DEV denominator, but cannot establish old training absence.
The tier-C episode does not substantiate its strong projected transfer claim;
public v16 0.404 → v17 0.401 is a -0.003 difference below the 0.03 resolution,
**not proven harm**. Historical calibration has already informed design.

## Future new-cohort confirmation

This protocol is for a genuinely new custodian-prepared source/family cohort. It
does not replace existing final-slice/CASMI rules or authorize reading either.
The custodian builds and seals the label-bearing judge/cohort bundles. The
candidate developer freezes policy and public inventory without parsing those
labels. Hashing opaque payload bytes is permitted; label interpretation is the
metered action. This is a cooperative access protocol, not an OS sandbox.

The `competition-confirmation-inventory/v1` bundle declares `cohort_id`, complete
`sources`, `families`, `population_units`, `metric_keys`, and `label_files` mapping
each exact case ID to its unopened `answers.parquet` file record. Its sealed
`source_history.json` must bind `unseen-declared` histories to materialized review
evidence files. A declaration alone does not authenticate freshness. Known explored
source/chemistry membership in the versioned exposure catalog and development
reads recorded in the ledger can never be relabeled fresh. The judge records
actual development exposure immediately after opening labels, including when
subsequent scoring fails; completing a decision is not required to spend exposure. The catalog is a known
lower bound; cohort review must establish its completeness for the proposed
source and families.

1. Freeze a `prospective-confirmation` policy with exact planned candidate assets.
   `freeze-confirmation --policy POLICY --inventory INVENTORY --output DESIGN`
   binds that policy and public inventory, and reserves the cohort in the canonical
   Git-common-dir `lab/competition-confirmation/ledger.jsonl` shared by worktrees.
2. Run the single frozen candidate and baseline on the custodian's truth-free
   serving view, with that policy and roles. No labels are read by prediction.
3. `confirm --design DESIGN --records RECORDS --output DIR` verifies bindings,
   appends `read-started` and per-case `case-opened` receipts before parsing labels,
   checks opened membership against the public inventory and evaluates exactly
   those candidate lists. Failures consume the read. New output paths, renamed
   cohorts, overlapping sources/families/chemistry or identical label hashes cannot
   reset the budget. The hash-chained ledger uses a file lock, append and fsync.
4. `decide --policy POLICY --records RECORDS --confirmation DIR/receipt.json
   --output DECISION` accepts only the completed bound read. Reverification of
   those same lists is allowed; a second candidate is not.

Ordinary judge commands reject confirmation data before label parsing, even if
policy is omitted. Ordinary decision commands require a completed receipt before
recomputing ranks. Bundle hashes/ledger chains establish consistency, not digital
signatures, independent authentication, or resistance to an administrator deleting
history. Maintain the ledger and exposure catalog as scientific records.
