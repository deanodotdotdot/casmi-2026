# Candidate count clarification

Added 2026-11-07 after the Q1 coverage table was committed and before its final
report, following manager review. The existing paired CSV remains immutable.

`raw_count` counts generated canonical-SMILES archive rows. Subtracting
`invalid_key` gives valid proposal rows, which can overlap the baseline or share a
metric identity with another proposal. The historical `raw_valid_candidates`
column adds the valid baseline rows to those valid proposal rows **before overlap
and metric-key deduplication**. It does not count a deduplicated union.

Every final arm report adds `<arm>_count_definitions.csv` and reports:

- `raw_valid_proposal_rows = raw_count - invalid_key`.
- `raw_valid_rows_with_baseline_before_dedup = raw_valid_candidates`.
- `raw_retained_union_rows = base_valid_count + raw_unique_metric_new`.
- `n_valid_candidates`: the capped baseline-plus-extension rows already reported.

Both union row counts preserve original legacy baseline rows, including any
baseline-internal duplicate identities. New identities exclude baseline overlap.
The required final key-only audit separately checks uniqueness among retained new
candidates and their non-overlap with the baseline.

This changes count labels and additive reporting only. The generator, proposals,
candidate ordering, coverage judgments, scoring, caps and original source pins
are unchanged. Full mutation traces were not archived; generation provenance is
supported by pinned inputs/source/RNG and separate deterministic replay audits.
