# Class-3 follow-ups — 7 November 2026

## Question and scope

The user requested persistence of the advance-first mass-compatible retrieval
experiment and follow-ups on the high-priority methods from
[c3-round10](c3-round10.md). One agent, branch `lab/c3-round10`, base revision
1053220. Owned additions: `rankers/class3_followups`, `results/c3_followups`,
new experiment notes, and the opt-in shared serving implementation/tests.
The [fixed decisions](../c3_followups/DECISIONS.md) preceded the readings.

Three independent candidates: mass-compatible retrieval, conjugate exchange and
conjugate + core. Each is compared with the original frozen channel. Expanded DEV
provides ranking evidence; the saved held-out cross-fit supplies class-1/2 costs.
No adaptive combinations, fits, thresholds, final-slice reads or submissions.

## Observations

[Results](../c3_followups/README.md), [paired tables](../c3_followups/tables.md),
and [novelty distributions](../c3_followups/novelty.md) cover exact and radius 0.7.
All three produce positive overall ranking gains on the expanded DEV set, including
its additional molecules. Mass-compatible retrieval gives the largest overall gain
but increases insertion costs on B and regrouped lists. Conjugate exchange improves
the harder would-be-3 proxy with positive lower limits in both conditions and no
additional rank cost in any measured cost group. Conjugate + core is weaker on that
proxy and adds costs. These are adaptive readings, not an independent confirmation.

The mass-compatible method is a named serving candidate. Default serving is
byte-identical on the placeholder subset; the new method produces valid lists.
The shared implementation reproduces all original generator rows, probabilities
and reciprocal ranks checked. See [validation](../c3_followups/validation.json).

## Bottleneck and interpretation

Generating more answers is useful but insufficient: candidate ranking and the
choice to insert into a strong pool list determine the tradeoff. Mass compatibility
expands broad reach; its hardest-proxy gain remains uncertain. Conjugate exchange
has the more promising hardest-proxy signal at present. The data support prioritizing
its integration, not declaring universal or pairwise superiority. The existing
channel's total cost against pool-only is still present even when incremental costs
are zero. No mixture-weighted board estimate is justified here; a public-score
difference below 0.03 would not establish superiority.

## Process reflection

Keep the split between generation, frozen ranking, clean costs and serving parity.
The previous generator-only screen did not expose the insertion-cost tradeoff.
Cross-fit files supplied a clean comparison without a new fit; their five extra
class-1-only IDs required the documented input-scope clarification before scoring.
Keep prior-screen parity as a check when moving experimental code into serving.

One serving run was system-killed during preprocessing; preserving the log and
retrying unchanged after the baseline finished resolved it without a resource cap
or changing other users' jobs. A registry ordering test caught the new variant being
appended after a historically final registration; inserting it beside its base fixed
the failure. Scientific scope and settings did not change for either correction.

## Next evidence

Prioritize shared-serving integration and parity for conjugate exchange, followed by
its own submission decision if requested. For mass-compatible retrieval, any new
gating proposal should be fixed before a separate read and report the same exact /
radius novelty strata and cross-fitted costs. Revisit conjugate + core only with a
ranking or insertion hypothesis explaining its lost molecules. Keep the persisted
mass-compatible recipe as experimental; this round changes no champion and launches
no Kaggle job.
