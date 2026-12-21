# Interpretation of the three fixed reconstruction trials

The only retained hard coverage gain is **one molecule in F2**, under both exact
and radius masks. No trial improves hard MRR. These are adaptive DEV findings on
2,146 molecules (1,010 harder would-be 3), not an independent validation or a
public-board prediction. The immutable per-trial stage summaries supply the
point estimates below; the closure report supplies the prespecified paired
intervals and complete population/novelty tables.

| Trial | Hard new exact / radius reach, raw → retained | All-DEV Δ MRR, exact / radius | Hard Δ MRR, exact / radius |
|---|---:|---:|---:|
| [F1 double-edge swaps](edge_swap/stage_summary.json) | 1 → 0 / 0 → 0 | +0.000466 / −0.001072 | 0 / 0 |
| [F2 coordinated atom/bond reconstruction](atom_bond_reconstruction/stage_summary.json) | 1 → 1 / 1 → 1 | +0.000606 / +0.000419 | 0 / 0 |
| [F3 inferred-formula beam](formula_beam/stage_summary.json) | 0 → 0 / 0 → 0 | −0.035974 / −0.021202 | −0.004554 / −0.001287 |

## What the coverage and ranking results mean

F1 generates the one new hard exact answer at new-key position 929, beyond the
fixed 768-key allowance. Its exact nn_lib is .867; it is absent from the radius
search. No cap was enlarged after this diagnosis. The retained class3 additions
are nine A answers in each mask. None of the new exact answers scores; one new
radius answer scores, while losses elsewhere dominate. The exact MRR increase
comes entirely from reranking previously reachable answers. See the
[cap-loss context](edge_swap/hard_cap_loss_context.json) and paired score table.

F2's new hard answer is at new-key position 133, from eligible visible parent
rank 17. Its exact/radius nn_lib is .823/.692. This is evidence that the
coordinated label/order reconstruction can add a missing structure within the
fixed cap. The frozen channel assigns it probability 0.0000971, below .02, with
212 candidates strictly above it; it scores zero in both masks. All measured MRR
gains are on previously reachable A answers. The result supports a bounded
coverage mechanism, not a hard score improvement. See
[provenance](atom_bond_reconstruction/new_reach_provenance.json) and
[frozen ranking diagnosis](atom_bond_reconstruction/new_answer_ranking.json).

F3 generates new candidates for 975/1,010 hard molecules, with 532,529 raw new
metric keys and 526,514 retained keys in each mask, but reaches no new hard
answer even before the cap. The inferred formula list contains the answer's
composition for only 218 hard molecules. Formula selection and the bounded
construction grammar are both real limitations; this result does not estimate
an oracle-formula generator. The grammar cannot create new fused rings. Its
single new A answer has nine heavy atoms, exceeds the primitive size, has
nn_lib .417 in both masks, and scores zero. See the
[coverage diagnosis](formula_beam/coverage_diagnosis.json) and
[constructed-product audit](formula_beam/new_reach_provenance.json).

F3 deliberately changes ranking wherever it adds candidates: `frag2_weighted`
ranks the combined retained-control/new list, while unchanged lists reuse the
control. Its .02 cutoff is an uncalibrated spectral evidence share, not an
answer probability. Its substantial score losses therefore describe this
**combined generation and ranking policy**, not an isolated causal effect of
formula generation. The selected score is independent of the learned-loss
table, although the shared feature routine loads that artifact for discarded
columns. No fabricated parent features or new score calibration were used.

## Costs, scope and resources

All baseline candidates and answers are retained. Five overlapping cost groups
use the pinned 609-molecule crossfit2 predictions and unchanged slots 2/5/10.
F1 and F2 improve every cost point estimate relative to the mass-feasible
control, but every cost group remains worse than pool-only. F3 worsens every
cost group: incremental MRR deltas range from −.005361 to −.022697. See each
stage summary and immutable cost table; overlapping group counts must not be
summed.

Generation wall times were 13,353.1 s (F1), 3,533.3 s (F2), and 2,855.6 s (F3),
with three workers on CPUs 3–5. F3 reuses pure query-only constructions across
masks; reports distinguish logical proposals from actually executed cache-miss
proposals. Frozen torch inference keeps numerical pin four. No GPU, new data,
training, pretrained generator, push or submission was used. The final F3
reader independently identifies 315,635 distinct structures above its cutoff;
its [workload receipt](formula_beam/reader_workload.json) explains the extra
reader cost.

The round10 control reproduces all 4,901 candidate counts/reaches and all
147,180 recomputed probabilities exactly, including exact/radius MRR
.0507921715/.0300093197. V20's full fit is in-sample on this DEV panel. Radius
uses the historical depth1000 post-filter approximation. Frozen ranking retains
the inherited possible final30 alias-negative exposure caveat; the separately
pinned 2,125-ID subset addresses that specific audit only. No final-slice,
CASMI or confirmation-panel metric was read. Intervals are descriptive and
unadjusted for the 15-arm round and prior adaptive selection. The public-board
noise floor is .03; these DEV deltas are not board projections.

The historical round10 worktree disappeared during F1. The failed dependent
stage is preserved; later stages use a separate path-only launcher and private
recovered files matching every original hash. Generator and original manifest
pins were not changed. Champion parameter drift remains unreblessed.

## Recommendations

Do not promote any of these scoring policies from this evidence. F2 is the
useful coverage lead: a future, separately preregistered study could fit a
compatible scorer to the new candidate distribution with grouped held-out
features, strict benchmark/alias exclusions and independent insertion-cost
measurement. The present frozen threshold must not be tuned on its one new
answer. F3 needs better observed-input formula recall and a richer construction
grammar, assessed independently; this run gives no evidence that merely raising
the final candidate cap would solve its hard null. No shared interface or
serving change is required for the completed research, and none was made.
