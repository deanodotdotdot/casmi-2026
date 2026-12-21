# population_crossover

Adaptive DEV evidence. Frozen mass-feasible baseline retained; missing-feature frozen-tree scoring, with unvalidated calibration on evolutionary structures. Historical predictions inherit possible alias-negative exposure. No new encoder calls.

Sources: [population_crossover_report.json](population_crossover_report.json), [population_crossover_paired.csv](population_crossover_paired.csv), [population_crossover_scored.csv](population_crossover_scored.csv), [population_crossover_cost.csv](population_crossover_cost.csv), [population_crossover_count_definitions.csv](population_crossover_count_definitions.csv).

| Condition | Group | n | New raw / capped reach | Δ MRR [95% interval] | New-candidate queries |
|---|---|---:|---:|---|---:|
| exact | all | 2146 | 31 / 31 | -0.005871 [-0.008574, -0.003308] | 1765 |
| exact | would-be A | 894 | 18 / 18 | -0.011521 [-0.017114, -0.006152] | 791 |
| exact | would-be B | 242 | 5 / 5 | -0.004959 [-0.013636, +0.003306] | 210 |
| exact | would-be 3 | 1010 | 8 / 8 | -0.001089 [-0.002673, +0.000000] | 764 |
| r0.7 | all | 2146 | 34 / 34 | -0.004101 [-0.006524, -0.001864] | 1760 |
| r0.7 | would-be A | 894 | 20 / 20 | -0.009060 [-0.014209, -0.004362] | 786 |
| r0.7 | would-be B | 242 | 3 / 3 | +0.000000 [-0.008264, +0.008264] | 210 |
| r0.7 | would-be 3 | 1010 | 11 / 11 | -0.000693 [-0.001881, +0.000000] | 764 |

Intervals are descriptive, unadjusted for the 15-arm selection. The JSON includes the conservative alias-clean subset, full nn_lib distributions, candidate counts/validity/budget saturation, runtimes, and all cost groups. Historical raw_valid_candidates counts valid rows before overlap/key deduplication; raw_retained_union_rows counts original baseline rows plus uncapped unique new metric identities. The additive count table preserves this distinction without rewriting the paired evidence. Row-level novelty is in [novelty.csv](novelty.csv). Radius uses the depth1000 post-filter approximation. No final-slice, CASMI or confirmation metrics. Full mutation traces were not archived; provenance rests on source/input/RNG pins and separate replay audits. A public-board difference below .03 does not establish superiority.
