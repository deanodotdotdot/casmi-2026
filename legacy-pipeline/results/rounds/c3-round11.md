# C3 round 11 — reflection

## Question and starting point

The user requested merging/submitting round 10's saved mass-compatible method,
then another follow-up round. Base revision 962229d; one agent on `lab/c3-round11`.
Prior evidence: [the previous round](c3-followups.md) and
[its cost/ranking report](../c3_followups/README.md). The
[new fixed decisions](../c3_round11/DECISIONS.md) precede candidate execution.

Four candidates test full composition of mass retrieval and conjugate exchange,
two empty-generation fallback rules, and one insertion for the full combination.
The latter revisits an older idea in a new generator/cross-fit regime; it was not
claimed as a novel general insertion rule. The prior model, panels and cost
predictions are reused with input hashes and control parity checked.

## Observations and interpretation

The [results](../c3_round11/README.md), [paired tables](../c3_round11/tables.md),
and [novelty distributions](../c3_round11/novelty.md) cover exact and radius 0.7.
No new candidate establishes a gain over the round-10 mass method. The full
combination has the best new point estimates, with intervals crossing zero and
roughly unchanged insertion costs. Its reference budget changes with its edit
table, so combining mechanisms does not preserve all of either parent's reach.

The empty-generation rules do not identify safe opportunities to insert into a
strong pool list. Limiting to one insertion loses class-3 answers while retaining
almost all measured cost. The
[parent comparison](../c3_round11/insertion_diagnostic.json) supports the first
insertion as the main cost source. This suggests studying whether to insert,
rather than further reducing later slots. It does not validate any particular
confidence gate, and none was tuned here.

All findings remain adaptive DEV evidence. The current champion's pool-only
class-3 MRR is structurally zero under these masks; class-1/2 comparisons use
held-out cross-fit predictions to avoid an in-sample reading of v20. No final
slice, CASMI set or new-round Kaggle submission was used. A public-score difference
below 0.03 would not establish superiority.

## Process findings

The original generator, frozen probabilities, direct judged reciprocal ranks and
cross-fit cost ranks all reproduce on controls. Keep these parity checks when
moving experimental chemistry into serving.

One worker terminated during the first generation pass. Its cause was not proven;
cache growth was a plausible contributor. Reusing per-edit caches across the arms
and clearing them between molecules completed the run at the same 32-worker count.
Every completed feature file preserved from the first attempt matches the retry.
Keep shared input data read-only and bound the lifetime of query-specific caches.

The separate Kaggle operation reached kernel v22 on main, but access errors blocked
placeholder verification and competition submission. The package and checks are
recorded on main under `results/kaggle/v22`; user reauthentication was requested.
The independent follow-up work proceeded while that external dependency remained
unavailable. No replacement kernel or blind competition submission was attempted.

## Next evidence

Retain mass-compatible retrieval and plain conjugate exchange as reference points.
Do not advance empty-generation backfill or a simple one-insertion cap on these
results. Further work should provide a cleanly fitted, fixed insertion decision
using pool/generated-candidate evidence, or a combination that preserves the
mass method's reference budget. Require the same exact/radius novelty strata and
cross-fitted costs; keep final and confirmation slices outside the adaptive loop.
