# Execution notes

The dated decisions remain unchanged. These notes describe infrastructure, not
additional candidate choices or tuning.

2026-11-07, before any new comparative arm read: preparation rejected missing
reference SMILES. Preserve their positions in the original analogue sequence and
skip only their structure computations. `preparation_failure_1.json` records the
failure. All original candidate counts/reach are still required to reproduce.

2026-11-07: the first synthetic crossover fixture had only parent-reproducing
equal-formula halves. Replaced the fixture with n-butyl butyrate versus isobutyl
isobutyrate, which has genuinely recombinable isomeric halves. No search operation
was changed to satisfy the test. Ten targeted tests subsequently passed.

2026-11-07 16:06 UTC: the first three nonempty completed Q1 jobs reproduced exactly,
including all ordered raw/retained candidates and optimizer statistics, without
reading answers. See `real_job_determinism.json`. Exact and radius for the first
query have identical full permitted inputs and identical outputs. Identity checks
take much longer than the graph search on these cases.

For Q2/Q3, `execute_cached.py` can reuse a pure generation result only when opaque
ID, measured mass, the entire ordered reference list (including all similarities)
and baseline candidate records are equal. The algorithm never consumes condition
as a search input; its seed depends on ID and arm. This is exact memoization, not
a smaller search budget or a fallback. Every job still represents the same 4,096
proposal algorithm. Physical jobs/reused jobs are reported separately; copied jobs
record zero additional runtime and their source checkpoint. Q1's live executor is
unchanged. Completed evidence is never overwritten. Current generator hashes must
match every source pin at closure.

Scoring also reuses the metric keys already computed during generation. A targeted
test proves identical selection with cached and uncached keys, including tautomer
duplicates. Scoring settings and features are unchanged.

Coverage reads use `evaluate.py` after the entire control's generation/identity/
score/cost parity checks finish. It reuses the control's verified counts, validity
and labels, and judges each saved new candidate by the exact metric key and heavy
composition already computed by the shared judge. It does not repeat hundreds of
thousands of tautomer canonicalizations per arm. A synthetic test checks tautomer
agreement, composition mismatch rejection and invalid-key rejection. Inputs,
candidate choices and metric definitions are unchanged; source and control hashes
are recorded for each full-panel read.
