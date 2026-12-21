# The batch-analogue (neighbour) term on the vendor set: a board check (21 November 2026)

Branch `exp-neighbour-default`, not merged. The default set of weights does not change.

Scripts: [`scripts/neighbour_default_set.py`](scripts/neighbour_default_set.py) (writes the set),
[`scripts/neighbour_default_reading.py`](scripts/neighbour_default_reading.py) (the local readings). Records:
[`neighbour_default_submission.json`](neighbour_default_submission.json) (the Kaggle run and the submission),
[`neighbour_default_reading.txt`](neighbour_default_reading.txt) (the readings as printed). The set of weights:
[`ranker-mean-of-three-glacier-fragments-substructure-batch-npshare-before-obtainable`](../../isomer_rank/weight_sets/ranker-mean-of-three-glacier-fragments-substructure-batch-npshare-before-obtainable.json).
The term itself: [`batch_analogues.md`](batch_analogues.md).

**The result.** The vendor set (`ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable`, public
board 0.420) with the batch-analogue term switched on scored **0.420** on the public board (submission 58662403): no
difference. The local readings before the score were small and mixed. The set is not proposed as the default, and
this record closes the check.

## What was submitted

The vendor set, entry for entry, plus the batch term's three entries (`ba` = 2.0404, `batch_eps` = 0.05 and the rule)
copied from `ranker-glacier-fragments-analogues-batch`, where the weight was fitted on 17 November around
`ranker-glacier-fragments-analogues`. **The weight was not fitted again around this set.** A joint refit around the
sets that became the vendor set had made it negative with a development gain of +0.001
(`pipeline/results/isomer_rank/combined.md`, round 3, on the branch `exp-combined`), and the refit of the vendor set on the development folds lost 0.039 on the
board, so the fitted value was held. The set differs from the vendor set by the scorer `batch` only (checked when it
was written).

On Kaggle the notebook `mass-spec-pipeline-submit-neighbour` (version 1) ran 7,704 s; the batch term's second pass took
18 s. Against the local run on the same test file, all 400 first guesses are equal, 374 molecules have the same 25
guesses and 208 have them in the same order, as for earlier notebooks that simulate with GLACIER on Kaggle (373 and
193 on 13 November).

## The local readings

The ranking stage on the saved default run's own inputs, library off, each run's molecules as the batch, nothing
fitted; the paired difference of MRR@25 with a 95 % bootstrap interval. CASMI 2022 transfer and CASMI 2017 were read
once.

| dataset | molecules | vendor set | with the term | difference | first guess |
|---|---:|---:|---:|---|---|
| Enveda natural products, folds 0 to 4 | 168 | 0.8375 | 0.8424 | +0.0049 [−0.0020, +0.0148] | gained 2, lost 0 |
| TIMS Bench plant standards | 17 | 0.9020 | 0.9118 | +0.0098 [+0.0000, +0.0294] | gained 0, lost 0 |
| CASMI 2022 transfer | 468 | 0.4636 | 0.4622 | −0.0013 [−0.0052, +0.0015] | gained 0, lost 1 |
| CASMI 2022 transfer, with an [M+H]+ spectrum | 162 | 0.5720 | 0.5663 | −0.0057 [−0.0156, +0.0002] | gained 0, lost 1 |
| CASMI 2022 transfer, never seen by the ranker | 396 | 0.4085 | 0.4072 | −0.0013 [−0.0058, +0.0019] | gained 0, lost 1 |
| CASMI 2017 | 164 | 0.5964 | 0.5954 | −0.0009 [−0.0106, +0.0104] | gained 1, lost 1 |

The vendor set's numbers equal the saved runs'. The row the repository forecasts the board from (CASMI 2022 transfer:
never seen, no reference spectrum left, annotated answer) was not read, so no forecast by that rule was made; the
expectation stated before the score was "inside the noise band of 0.03 around 0.420".

## The board, beside the other checks of that week

| submission | change from the vendor set | public score |
|---|---|---:|
| the vendor set (58508813, 18 November) | none | 0.420 |
| the batch term (58662403, 21 November) | the batch-analogue term on | 0.420 |
| `final30B` (58630029, 20 November) | one of the three ranker checkpoints replaced | 0.421 |
| the water rule (58632982, 20 November) | water losses in the fragment term | 0.424 |
| the water rule with `final30B` (58660446, 21 November) | both | 0.425 |
| `sim67` topped up (58643471, 21 November) | one ranker checkpoint trained further | 0.416 |

All lie within 0.03 of 0.420, which is noise by the repository's rule.

## Notes

- The statement in the proposal that led to this check, "+0.013 on CASMI 2022 transfer's key row", is the reading of
  17 November around the default of that day ([`batch_analogues.md`](batch_analogues.md)), not around the vendor set.
- The test table of `test_a_set_runs_only_with_the_centring_it_was_fitted_with` names the new set (the equal centring).
- The Kaggle objects of the run are private and still there: the datasets `mass-spec-ranker-neighbour` and
  `mass-spec-pipeline-code-neighbour` (version 1 each) and the notebook.
- `pipeline/deploy/SUBMISSIONS.md` is edited by the integrator only; the row proposed for it is in
  [`neighbour_default_submission.json`](neighbour_default_submission.json).
