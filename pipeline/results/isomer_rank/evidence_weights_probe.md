# Are the evidence weights the same on every population?

2026-11-13. Written by [`scripts/evidence_weights_probe.py`](scripts/evidence_weights_probe.py) from [`evidence_weights_probe.json`](evidence_weights_probe.json); the script's docstring has the thesis, the method and the rule, written before the run.

**The rule's verdict: the thesis fails.** (1) Every evidence weight's intervals overlap between every two populations: **no**. (2) No population reads more than 0.01 lower with another population's weights than with its own: **no** (the largest loss 0.0635).

## The weights, fitted inside comparison sets (the answer's formula and class)

| | comparison sets | cos (ranker) | frag | loss | ana | pop (a population term) |
|---|---:|---|---|---|---|---|
| GNPS timsTOF stress | 1,743 | 8.62 [7.61, 9.77] | 3.33 [2.74, 4.12] | 1.08 [0.33, 1.97] | 5.61 [5.27, 5.99] | 0.38 [0.34, 0.42] |
| Public natural products | 778 | 12.45 [11.13, 14.02] | 3.21 [2.50, 4.04] | 0.23 [-0.15, 0.74] | 2.42 [2.12, 2.77] | 0.26 [0.24, 0.28] |
| Enveda natural products and TIMS Bench plant standards | 177 | 15.61 [11.69, 19.70] | 3.51 [0.36, 6.66] | 0.60 [-0.48, 1.94] | 1.09 [0.09, 2.12] | 0.46 [0.39, 0.59] |
| the three, pooled | 2,698 | 9.76 [8.91, 10.51] | 3.33 [2.88, 3.83] | 0.58 [0.20, 1.02] | 4.20 [3.97, 4.46] | 0.30 [0.28, 0.32] |

Intervals overlap between every two populations: cos **no**; frag **yes**; loss **yes**; ana **no**; pop **no**.

## Each population read with each population's weights

The answer's mean reciprocal rank within its comparison set (the share placed first).

| read on \\ weights fitted on | GNPS timsTOF stress | Public natural products | Enveda natural products and TIMS Bench plant standards | pooled | cosine alone |
|---|---|---|---|---|---|
| GNPS timsTOF stress | 0.806 (0.698) | 0.782 (0.672) | 0.743 (0.636) | 0.801 (0.693) | 0.594 (0.462) |
| Public natural products | 0.681 (0.541) | 0.698 (0.567) | 0.694 (0.568) | 0.692 (0.559) | 0.473 (0.305) |
| Enveda natural products and TIMS Bench plant standards | 0.884 (0.814) | 0.911 (0.864) | 0.923 (0.887) | 0.885 (0.814) | 0.601 (0.424) |

## The controls: the fits as they were made, per population

Over each molecule's whole candidate list, the class term an offset (`fit.py`).

| | molecules | log-likelihood: a | λ | b | MRR@25 grid: λ | b |
|---|---:|---:|---:|---:|---:|---:|
| GNPS timsTOF stress | 2,124 | 1.1436 | 0.0004 | 21.3579 | 0.8 | 70.0 |
| Public natural products | 828 | 2.148 | -0.0529 | 19.9076 | 0.1 | 24.8251 |
| Enveda natural products and TIMS Bench plant standards | 183 | 3.3225 | 0.1003 | 23.3803 | 0.1 | 24.8251 |
