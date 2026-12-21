# Stage recall and the hit@k curve

A design note for the pipeline refactor (9 November 2026). It adds two diagnostic readings to every evaluation:
**recall at each candidate cut** and **the hit@k curve of the final order**. It changes no policy:
[POLICY.md](../../POLICY.md) stays the only policy, **MRR@25 remains the only promotion and submission criterion**, and
nothing here gates a push, a submission or the champion. These readings say *where* a change acted; MRR@25 says
whether it paid.

## Why

MRR@25 is close to a top-1 metric: rank 1 earns 1.0, rank 2 earns 0.5, rank 25 earns 0.04. Two consequences for
a cascade like ours:

- A stage that only decides *which candidates survive* (the mass window, the pool tiers, S4's scope) is nearly
  invisible in MRR until a later stage turns the survivors into leaders. Its effect is a recall, not a rank.
- At the final list, an answer that was never retrieved and an answer retrieved but ranked past 25 both score 0.
  The headline cannot tell a retrieval failure from a ranking failure.

The gap anatomy ([results/gap/anatomy](../../results/gap/anatomy/README.md)) shows this is where the largest loss
sits. On refs-0 would-be-B dev molecules, 25 of 78 answers are not among the 300 candidates at all: a 0.32 MRR
ceiling that no re-ranker can touch. Answers retrieved but ranked 26 to 300 are 0 to 9 molecules in every dev group,
so the cutoff itself is not the problem; the missing attribution is. Extending the metric (MRR@100) does not help:
the difference to MRR@25 is bounded by the share of ids at rank 26 to 100 times 1/26, about 0.002 on dev.

## Conventions (fix these first; every number below depends on them)

- **The unit is one `molecule_id`**, the bundle of spectra the pipeline predicts one list for and Kaggle scores one
  reciprocal rank for. Denominators count the ids of the dev group, *including* ids whose window is empty or whose
  answer never entered the pipeline, so that recalls chain and the identity below holds. Never count spectra.
- **A match is a metric-key match against any accepted structure**: the scorer's key
  (`benchmark/scorer.py:key_and_composition`, stereo removed, canonical tautomer, InChIKey first block), never the
  pool's `inchikey14` column, never SMILES string equality. One accepted structure surviving is enough.
- **Positions in a stage's order are counted on keys as the list holds them** (as `rankers/scope.py:coverage` does).
  The final rank is counted after metric-key deduplication, as the submission is. A miss has rank 0 in the scorer's
  convention; use "absent" explicitly in new code rather than a sentinel number.
- Readings are **per dev group**, the five the suites use (`labtools/evaluate.py:GROUPS`: `class1_refs`, `class2_A`,
  `class2_B`, `regrouped_kept`, `regrouped_resampled`), with the suite's slices as secondary breakdowns. Comparisons
  are **paired by id** between candidate and baseline with the bootstrap already used for MRR
  (`benchmark/scorer.py:paired_difference`, `bootstrap_ci`).

## Stage recall

For a stage s that hands a candidate set C_s(m) to the next stage, with A(m) the accepted keys of id m:

```
R_s  = (ids whose answer is in C_s(m)) / (ids in the group)          absolute stage recall
P_s  = R_s / R_{s-1}                                                   pass-through: of the answers handed to s, the share it kept
```

R_s is the fraction of ids whose answer survived the cut. P_s isolates the stage: a random cut from 1,000,000 to
1,000 has P = 0.001, which is the floor the stage's ordering has to beat.

The champion's stages and cuts, in serving order (`predict/merge.py`, `predict/rerank.py`, the variant block in
`predict/merge_params.json`):

| stage | candidate set C_s(m) | report as |
|---|---|---|
| library hits | spectra with cosine at or above the 0.7 cutoff, promoted to the front | part of the window stage |
| mass window | tier A at 10 ppm, tier B at 5 ppm, a 10 ppm fill when the window holds fewer than 50 | **R_window** (with and without the fill) |
| S4 order and scope | z(ranker) + 0.15·pop, keep 350, re-rank the first 300 | **R_300** (and R_350 if it ever differs) |
| GLACIER scope | same-formula groups among the first 100 positions | **R_100** |
| re-ranked list, deduplicated, cut at 25 | the submission | **hit@25** (= R_25) |

A variant with a different architecture declares its own stages. The contract is the same: nested candidate sets per
id, each with the order that produced the cut.

**The identity that ties it to the headline.** Because the submitted 25 are drawn from the 300, rr(m) = 0 whenever
the answer is not in the 300, so

```
MRR|ret = Σ_{ids with the answer in the 300} rr(m) / (number of such ids)      ranking quality given retrieval
MRR@25  = R_300 × MRR|ret
```

Judge window, pool and scope changes by their paired ΔR_window and ΔR_300 first. Judge re-ranker changes by
ΔMRR|ret, hit@1 and MRR@25, since R_300 is fixed for them. The identity breaks for a variant whose final list draws
from outside the 300 (the class-3 generation channel): treat that channel as its own stage and report its recall
separately.

## The hit@k curve

```
hit@k = (ids whose answer is at final rank 1 to k) / (ids in the group)
```

Report it at **k ∈ {1, 2, 3, 5, 10, 25, 50, 100, 300}**. The differences between adjacent k are the rank histogram
the anatomy already prints; hit@25 is the recall of the submitted list; hit@1 carries most of MRR, and MRR@25 is the
sum over k of (hit@k − hit@k−1)/k. Beside the curve, give **the median and quartiles of the final rank over
retrieved ids**: one line per group that moves when ranks 30 to 300 move, where MRR cannot. Values of k above 25 need
the full re-ranked order of the 300, which the dev tables hold and a submission does not; the curve is a dev
reading, never a Kaggle one.

Optional, if a single tail-sensitive scalar is wanted: NDCG@300 with the 1/log2(1+rank) discount, which is the
objective the XGBoost re-ranker trains with (rank 26 weighs 0.21 there against 0.038 in MRR). Start with the
curve; every number in it is a count.

## Reporting

Per group, one table with: n, MRR@25 (paired delta and interval, unchanged), **R_window, R_300, R_100, MRR|ret**,
**hit@1, hit@5, hit@25, hit@100**, the **loss buckets** (not retrieved; retrieved, rank > 25; rank 2 to 25;
rank 1: counts and MRR lost, as `rankers/gap_anatomy/anatomy.py:analyse` computes them), and for paired comparisons
**the counts of ids improved, worsened and unchanged**. Counts matter because of power: fixing 10 ids of 609 moves
MRR by at most 0.016, inside the dev intervals and under the board's 0.03 floor; it is visible as a count.

Within-formula MRR (`rankers/report.py`, MRR among same-formula rivals) belongs in the same table: in about nine of
ten losses the candidate above the answer is a same-formula isomer, so formula accuracy is saturated and this is
the ranking question that remains.

The promotion check (`suites/dev-v2*.json`) is unchanged: positive paired MRR deltas with nonnegative lower limits
in every required group. The new columns are reported next to it, never inside it.

## What exists to reuse

- `benchmark/scorer.py`: `rank_submission` (per-id rank, 0 = miss), `summary` (hit@1, hit@5, hit@25, formula
  accuracy), `bootstrap_ci`, `paired_difference`. Extend `summary` with the extra k rather than writing a second scorer.
- `labtools/evaluate.py`: `statistics` already reports `retrieval_recall` (the answer present in the scored frame,
  i.e. R_300 for a top-300 scope) and `render` prints it; the per-id frame has `candidate_rr`, `baseline_rr`,
  `retrieved`. Add MRR|ret, the hit@k columns and the id counts here.
- `rankers/scope.py:coverage`: c(N) over S4's `position`, with and without fill rows, on the `--top 0
  --positions-only` tables of `benchmark/rerank_features.py`. This *is* R_N; R_window is its `anywhere_with_fill` and
  `whole` entries. The shipped `build/merge/rerank_t1*_top300.parquet` tables are already cut, so R_window needs the
  positions-only tables or a window-stage artifact in the refactored graph.
- `rankers/gap_anatomy/anatomy.py`: `answer_ranks`, the loss buckets, the "who beats the answer" breakdown.
- `rankers/report.py:order_rank`: 1-based rank within an id by a column, ties by S4's position; within-formula MRR.
- Table columns the readings rely on: `molecule_id`, `condition`, `candidate_key`, `position`, `s4_rank`,
  `is_answer`, `formula_group`, `tier_b`, `composition`.

## Acceptance

Unit tests on synthetic frames: recalls are monotone along the chain (R_window ≥ R_300 ≥ R_100 ≥ hit@25 ≥ hit@1);
MRR@25 equals R_300 × MRR|ret to floating precision when the list is drawn from the 300; hit@25 from the new code
equals the scorer's existing hit@25; the hit@k differences reproduce the rank histogram; an id with an empty window
counts in every denominator and in no numerator; two pool keys sharing one metric key count once. On real data, the
new readings for the champion must reproduce the anatomy's buckets and the scope record's c(300) = 209 of 232 on the
regrouped would-be-B dev set.
