# Fragment evidence, probed on the first 100 candidates

2026-11-12. Written by [`scripts/fragment_probe.py`](scripts/fragment_probe.py) from [`fragment_probe.json`](fragment_probe.json); the script's docstring defines every term. The development molecules of the evaluation datasets (folds 0 to 4) that the ranker never saw, each molecule's first 100 candidates under the current tier-1 score (sim67, the shipped weights, library off).

## Does the term separate the answer from the isomers of its formula?

Within-formula AUC: the share of the answer's same-formula rivals among the 100 that the column places below it (0.5 is chance).

| dataset | molecules | ranker's term | current score | archive's explained share | frag, eps 0.05 | frag, eps 0.2 | loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 166 | 0.862 | 0.959 | 0.718 | 0.706 | 0.709 | 0.584 |
| TIMS Bench plant standards | 17 | 0.824 | 0.984 | 0.667 | 0.622 | 0.631 | 0.558 |
| Public natural products | 792 | 0.800 | 0.917 | 0.702 | 0.696 | 0.697 | 0.564 |
| GNPS timsTOF stress | 1,890 | 0.827 | 0.888 | 0.779 | 0.769 | 0.773 | 0.556 |
| the four, pooled | 2,865 | 0.822 | 0.901 | 0.753 | 0.744 | 0.747 | 0.560 |

## Does it move the answer up?

The current score plus the term(s), weights fitted on the other four folds. MRR@25, library off, current → re-ranked (paired difference [95 %]; molecules up, down). An answer outside the 100 stays outside.

**frag_0.05** (weights by fold: {'0': [2.3288], '1': [2.2816], '2': [2.4807], '3': [2.2642], '4': [2.3219]})

| dataset | every molecule | PubChem-only answer | no reference spectrum left |
|---|---|---|---|
| Enveda natural products | 0.657 → 0.657 (-0.000 [-0.024, +0.025]; 17 up, 19 down) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]; 0 up, 0 down) | – |
| TIMS Bench plant standards | 0.680 → 0.689 (+0.009 [-0.004, +0.029]; 1 up, 1 down) | – | – |
| Public natural products | 0.480 → 0.488 (+0.008 [-0.003, +0.021]; 154 up, 123 down) | – | 0.496 → 0.511 (+0.015 [-0.008, +0.040]; 6 up, 5 down) |
| GNPS timsTOF stress | 0.442 → 0.467 (+0.025 [+0.019, +0.030]; 418 up, 149 down) | 0.532 → 0.575 (+0.043 [+0.030, +0.057]; 114 up, 20 down) | 0.358 → 0.393 (+0.035 [+0.009, +0.063]; 27 up, 12 down) |
| the four, pooled | 0.464 → 0.483 (+0.019 [+0.014, +0.025]; 590 up, 292 down) | 0.533 → 0.576 (+0.043 [+0.030, +0.057]; 114 up, 20 down) | 0.386 → 0.416 (+0.031 [+0.011, +0.054]; 33 up, 17 down) |

**frag_0.05 + loss** (weights by fold: {'0': [2.268, 0.6932], '1': [2.2339, 0.6374], '2': [2.4301, 0.7387], '3': [2.195, 0.865], '4': [2.2627, 0.7809]})

| dataset | every molecule | PubChem-only answer | no reference spectrum left |
|---|---|---|---|
| Enveda natural products | 0.657 → 0.657 (+0.000 [-0.028, +0.029]; 18 up, 21 down) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]; 0 up, 0 down) | – |
| TIMS Bench plant standards | 0.680 → 0.689 (+0.008 [-0.004, +0.029]; 1 up, 1 down) | – | – |
| Public natural products | 0.480 → 0.493 (+0.013 [+0.000, +0.025]; 169 up, 120 down) | – | 0.496 → 0.516 (+0.020 [-0.004, +0.049]; 6 up, 5 down) |
| GNPS timsTOF stress | 0.442 → 0.467 (+0.025 [+0.019, +0.031]; 424 up, 138 down) | 0.532 → 0.575 (+0.043 [+0.030, +0.056]; 115 up, 19 down) | 0.358 → 0.396 (+0.037 [+0.011, +0.067]; 28 up, 11 down) |
| the four, pooled | 0.464 → 0.484 (+0.020 [+0.015, +0.026]; 612 up, 280 down) | 0.533 → 0.576 (+0.043 [+0.030, +0.057]; 115 up, 19 down) | 0.386 → 0.420 (+0.034 [+0.014, +0.058]; 34 up, 16 down) |

**frag_0.2** (weights by fold: {'0': [4.0592], '1': [3.9951], '2': [4.3355], '3': [3.9689], '4': [4.0746]})

| dataset | every molecule | PubChem-only answer | no reference spectrum left |
|---|---|---|---|
| Enveda natural products | 0.657 → 0.655 (-0.003 [-0.027, +0.023]; 17 up, 19 down) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]; 0 up, 0 down) | – |
| TIMS Bench plant standards | 0.680 → 0.689 (+0.009 [-0.004, +0.029]; 1 up, 1 down) | – | – |
| Public natural products | 0.480 → 0.491 (+0.011 [-0.001, +0.024]; 157 up, 125 down) | – | 0.496 → 0.511 (+0.015 [-0.008, +0.041]; 6 up, 5 down) |
| GNPS timsTOF stress | 0.442 → 0.468 (+0.026 [+0.020, +0.032]; 423 up, 146 down) | 0.532 → 0.575 (+0.043 [+0.030, +0.057]; 112 up, 21 down) | 0.358 → 0.393 (+0.034 [+0.009, +0.063]; 25 up, 11 down) |
| the four, pooled | 0.464 → 0.484 (+0.021 [+0.015, +0.026]; 598 up, 291 down) | 0.533 → 0.576 (+0.043 [+0.030, +0.057]; 112 up, 21 down) | 0.386 → 0.416 (+0.031 [+0.011, +0.053]; 31 up, 16 down) |

**frag_0.2 + loss** (weights by fold: {'0': [3.9596, 0.6814], '1': [3.9165, 0.6239], '2': [4.2527, 0.7264], '3': [3.8552, 0.8498], '4': [3.9784, 0.7704]})

| dataset | every molecule | PubChem-only answer | no reference spectrum left |
|---|---|---|---|
| Enveda natural products | 0.657 → 0.657 (-0.001 [-0.029, +0.028]; 19 up, 21 down) | 1.000 → 1.000 (+0.000 [+0.000, +0.000]; 0 up, 0 down) | – |
| TIMS Bench plant standards | 0.680 → 0.689 (+0.008 [-0.004, +0.029]; 1 up, 1 down) | – | – |
| Public natural products | 0.480 → 0.492 (+0.013 [+0.000, +0.025]; 167 up, 122 down) | – | 0.496 → 0.516 (+0.020 [-0.004, +0.049]; 6 up, 5 down) |
| GNPS timsTOF stress | 0.442 → 0.468 (+0.026 [+0.020, +0.032]; 429 up, 142 down) | 0.532 → 0.575 (+0.043 [+0.030, +0.057]; 113 up, 20 down) | 0.358 → 0.398 (+0.039 [+0.013, +0.069]; 27 up, 11 down) |
| the four, pooled | 0.464 → 0.485 (+0.021 [+0.015, +0.027]; 616 up, 286 down) | 0.533 → 0.576 (+0.043 [+0.030, +0.057]; 113 up, 20 down) | 0.386 → 0.421 (+0.035 [+0.015, +0.059]; 33 up, 16 down) |

