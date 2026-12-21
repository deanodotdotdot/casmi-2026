# Frozen-channel follow-up: mass_feasible

6 November 2026, 23:00 UTC; recorded after the ten generator screens and before
any new channel probability or MRR reading. `mass_feasible` is selected by the
predeclared rule: largest positive capped-reach gain at r0.7, also positive exact.
The candidate and all settings remain those in DECISIONS.md.

Use `predict/class3/channel_c3.json`, its fitted edit priors, the existing ranker
checkpoint and query embeddings. No fit, threshold selection or model changes.
The channel rule stays P >= 0.02, slots 2/5/10, no library gate. Base features,
structure encoder, metric keys, pool-row exclusion and radius-aware selection
use the existing functions shared with serving/evaluation. Torch threads = 4,
the historical class-3 table builder's pinned numeric setting.

For baseline, features see the first 100 visible spectral analogues. For the
candidate, features see those same 100 plus any reference used to generate a
retained candidate beyond rank 100. Those references' true spectral similarities
and original ranks are retained. This makes the expanded retrieval accessible to
the frozen feature computation without pretending a deep reference was a top-20
neighbor. The model has not been refitted to this reference distribution.

Compute the full ranking for both arms on every molecule-condition where either
arm generated an accepted answer. Other molecule-conditions have MRR exactly
zero regardless of their ordering, so inference there is unnecessary. Keep all
600 molecules in each denominator. This optimization does not change predictions
on evaluated molecules and supplies no answer input to feature/ranking functions.
It cannot measure insertion frequency or class-1/2 costs.

Use the established radius reader's pool exclusion and slots, verifying that
the exact pool windows support the slots. Report paired MRR differences and
descriptive 95% bootstrap intervals by group with nn_lib distributions. This
is adaptive development evidence on the same screened panel, not independent
confirmation, a public-board projection, or a submission-ready result.

Fallback only if an implementation invariant fails: correct it, preserve failed
evidence, and rerun the unchanged candidate. A negative MRR result ends the line
for this round rather than triggering a new ranking rule.

Implementation check: the first attempt stopped before feature calculation
because two of all 600 molecules have fewer than nine exact 5-ppm pool keys.
Neither arm generates their answer. Their RR is therefore zero for every list
length. The corrected invariant checks slot support on the union of reachable
molecules, while retaining the all-panel pool-length diagnostic. The aborted log
is preserved as `build/c3_round10/logs/rank.log`.
