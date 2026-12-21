# disagreement_particles

Adaptive DEV evidence. Frozen mass-feasible baseline retained; missing-feature frozen-tree scoring, with unvalidated calibration on evolutionary structures. Historical predictions inherit possible alias-negative exposure. No new encoder calls.

Sources: [disagreement_particles_report.json](disagreement_particles_report.json), [disagreement_particles_paired.csv](disagreement_particles_paired.csv), [disagreement_particles_scored.csv](disagreement_particles_scored.csv), [disagreement_particles_cost.csv](disagreement_particles_cost.csv), [disagreement_particles_count_definitions.csv](disagreement_particles_count_definitions.csv).

| Condition | Group | n | New raw / capped reach | Δ MRR [95% interval] | New-candidate queries |
|---|---|---:|---:|---|---:|
| exact | all | 2146 | 11 / 11 | -0.005778 [-0.007922, -0.003681] | 1765 |
| exact | would-be A | 894 | 6 / 6 | -0.012416 [-0.017114, -0.008277] | 791 |
| exact | would-be B | 242 | 4 / 4 | -0.001240 [-0.008264, +0.005785] | 210 |
| exact | would-be 3 | 1010 | 1 / 1 | -0.000990 [-0.002475, +0.000000] | 764 |
| r0.7 | all | 2146 | 8 / 8 | -0.003868 [-0.005825, -0.002050] | 1760 |
| r0.7 | would-be A | 894 | 6 / 6 | -0.008837 [-0.013199, -0.004922] | 786 |
| r0.7 | would-be B | 242 | 1 / 1 | +0.000826 [-0.003719, +0.006198] | 210 |
| r0.7 | would-be 3 | 1010 | 1 / 1 | -0.000594 [-0.001782, +0.000000] | 764 |

Intervals are descriptive, unadjusted for the 15-arm selection. The JSON includes the conservative alias-clean subset, full nn_lib distributions, candidate counts/validity/budget saturation, runtimes, and all cost groups. Historical raw_valid_candidates counts valid rows before overlap/key deduplication; raw_retained_union_rows counts original baseline rows plus uncapped unique new metric identities. The additive count table preserves this distinction without rewriting the paired evidence. Row-level novelty is in [novelty.csv](novelty.csv). Radius uses the depth1000 post-filter approximation. No final-slice, CASMI or confirmation metrics. Full mutation traces were not archived; provenance rests on source/input/RNG pins and separate replay audits. A public-board difference below .03 does not establish superiority.
