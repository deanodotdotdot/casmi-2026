# C3 round 11: composition and insertion costs

7 November 2026, before candidate execution or comparative readings. User asked
to merge/submit the saved C3 round-10 result, then conduct another follow-up round.
Submission target is the persisted mass-compatible retrieval method from
`results/c3_followups/README.md`; new experiments do not change that submission.
Base revision: 962229d. Single agent on `lab/c3-round11`.

## Prior evidence and bounded discovery

Read `results/rounds/c3-followups.md`, its paired readings, and the original
class-3 rule search in `results/rankers/class3/README.md`. Conjugate exchange has
the better harder-proxy signal; mass retrieval has the largest broad gain but
increases B/regrouped insertion costs. The old rule search already studied single
slots on the original generator. Do not present single insertion as a new general
idea: here it tests the previously untested combined generator and cross-fitted
cost regime. Full mass+exchange composition and empty-generation backfill were
not found in the relevant experiment records searched.

## Fixed candidates, independently evaluated

Controls: original channel, submitted mass-compatible channel, conjugate exchange.
All use the existing frozen channel model and ranker; no new training.

1. **mass_exchange**: conjugate-exchange edit combinations with first 20
   precursor-compatible references from depth 1,000; up to 300 candidates.
2. **mass_backfill**: original first-20 spectral references (within first 100);
   only when that generates zero candidates, use mass-compatible retrieval with
   the original edit table. Nonempty shallow lists are left exactly unchanged.
3. **mass_exchange_backfill**: the same empty-list fallback, with conjugate
   exchange enabled in both shallow and deep generation.
4. **mass_exchange_single**: mass_exchange with at most one inserted candidate
   at slot 2; same scores and threshold, removing only slots 5 and 10.

All other arms use slots 2/5/10; threshold 0.02, no library gate. Feature analogues
are the first 100 plus any deeper provenance used by retained candidates. Preserve
the original spectral ranks and the ordinary channel's behavior. Add opt-in
conjugate exchange and empty-generation backfill to the shared serving code;
table generation calls this code. Check exchange parity with the historical
experimental generator, and preserve the mass-compatible submitted path.

## Population, evaluation and provenance

Reuse exactly the previous follow-up's 2,146 DEV IDs, condition masks, depth-1,000
retrievals, precursor masses and spectra; source hashes must match its committed
panel record. Exact class 3 and radius 0.7 with full nn_lib distributions; show
the 1,010 would-be-3 proxy separately. Radius remains a post-filter approximation.
Report paired deltas against the submitted mass method and the original channel.
The pool-only champion's class-3 MRR is structurally zero under the condition.

Costs: the same 609 A/B IDs and held-out crossfit2 ranks (480 class1_refs, 379 A,
230 B and each regrouped condition). Keep pool answers visible and use the shared
selection/insertion arithmetic. Show costs versus pool-only, mass and exchange;
do not add overlapping groups or project a public-board score.

This is adaptive development, with no untouched confirmation claim. No final
slice or CASMI reading. One fixed candidate per comparison; no threshold sweep,
new fallback candidate or automatic selection for a second submission. An
implementation error alone permits a corrected rerun with the failed evidence
preserved. A system-killed run may be retried unchanged with a fresh output path.

Generation uses all 32 CPUs; torch threads 4 for numerical parity. Reuse saved
controls only where their candidate/scoring inputs match exactly, with explicit
parity checks. Candidate features and scores stay in private build outputs; commit
per-molecule results, concise tables, input/code hashes and a round reflection.

Execution clarification: the round-10 package was uploaded as Kaggle kernel v22,
but API authentication/access errors prevented reading its placeholder result and
therefore blocked the competition submission. The planned mass-method control is
unchanged; follow-up work proceeds while authentication recovery is pending.
The first generation attempt lost a worker. Preserve its partial files and source;
the implementation correction shares identical per-edit caches across arms and
clears them between molecules, keeping all 32 workers and the fixed candidate rules.
