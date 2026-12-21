# posterior_annealing

Adaptive DEV evidence. Frozen mass-feasible baseline retained; missing-feature frozen-tree scoring, with unvalidated calibration on evolutionary structures. Historical predictions inherit possible alias-negative exposure. No new encoder calls.

Sources: [posterior_annealing_report.json](posterior_annealing_report.json), [posterior_annealing_paired.csv](posterior_annealing_paired.csv), [posterior_annealing_scored.csv](posterior_annealing_scored.csv), [posterior_annealing_cost.csv](posterior_annealing_cost.csv), [posterior_annealing_count_definitions.csv](posterior_annealing_count_definitions.csv).

| Condition | Group | n | New raw / capped reach | Δ MRR [95% interval] | New-candidate queries |
|---|---|---:|---:|---|---:|
| exact | all | 2146 | 1 / 1 | -0.004147 [-0.005965, -0.002563] | 1765 |
| exact | would-be A | 894 | 1 / 1 | -0.008613 [-0.012752, -0.005145] | 791 |
| exact | would-be B | 242 | 0 / 0 | -0.002479 [-0.007035, +0.000000] | 210 |
| exact | would-be 3 | 1010 | 0 / 0 | -0.000594 [-0.001782, +0.000000] | 764 |
| r0.7 | all | 2146 | 1 / 1 | -0.002936 [-0.004520, -0.001584] | 1760 |
| r0.7 | would-be A | 894 | 1 / 1 | -0.006152 [-0.009620, -0.003244] | 786 |
| r0.7 | would-be B | 242 | 0 / 0 | -0.001240 [-0.003719, +0.000000] | 210 |
| r0.7 | would-be 3 | 1010 | 0 / 0 | -0.000495 [-0.001485, +0.000000] | 764 |

Intervals are descriptive, unadjusted for the 15-arm selection. The JSON includes the conservative alias-clean subset, full nn_lib distributions, candidate counts/validity/budget saturation, runtimes, and all cost groups. Historical raw_valid_candidates counts valid rows before overlap/key deduplication; raw_retained_union_rows counts original baseline rows plus uncapped unique new metric identities. The additive count table preserves this distinction without rewriting the paired evidence. Row-level novelty is in [novelty.csv](novelty.csv). Radius uses the depth1000 post-filter approximation. No final-slice, CASMI or confirmation metrics. Full mutation traces were not archived; provenance rests on source/input/RNG pins and separate replay audits. A public-board difference below .03 does not establish superiority.
