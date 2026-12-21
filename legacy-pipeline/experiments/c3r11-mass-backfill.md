# c3r11-mass-backfill: Deeper references only after empty generation

## Hypothesis

Restricting deep mass-compatible retrieval to queries where shallow generation is
empty preserves useful baseline lists and reduces harmful insertions.

## Outcome

All-DEV MRR falls against mass by −0.0031 exact / −0.0025 radius, with negative
upper limits. Harder-proxy MRR is 0.0061 / 0.0019. Regrouped point costs worsen;
the rule does not supply the intended cost protection. Do not advance it.

## Evidence

[Report](../results/c3_round11/README.md), [paired tables](../results/c3_round11/tables.md),
[both conditions' novelty distributions](../results/c3_round11/novelty.md), and
[fixed decisions](../results/c3_round11/DECISIONS.md). Adaptive DEV only. No public
score; a public difference below 0.03 would not establish superiority.

## Revisit condition

Evidence relating an insertion decision to pool-answer confidence, beyond whether
the shallow chemistry produces any candidates. Fix a new gate before reading it.
