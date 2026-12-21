# The formula's term and the ranker's cosine in the final score: what leaving them out costs today (21 November 2026)

Written by [`scripts/drop_terms.py`](scripts/drop_terms.py) from [`drop_terms.json`](drop_terms.json); do not edit it by hand. A diagnostic for [the pair model's design](../../docs/pair-model.md), section 1. Nothing is fitted.

Each molecule's shortlist (its first 100 candidates by the ranker's score) of the vendor set's saved runs, library off, is ordered again by the sum of some of the score's terms. MRR@25 is of the answer's place among the shortlisted candidates. "Without both" is the score of a pipeline that uses the formula's score and the ranker's cosine only to draw the shortlist. The evidence terms are GLACIER's cosine, the fragment and loss terms and the analogue term, standing in for the pair model. Intervals: 95 %, 2,000 bootstrap draws over molecules.

**Enveda natural products** (171 molecules; 43 % of the shortlists hold more than one formula; of the saved order's first 25 candidates, 1.1 on average are of another formula than the answer)

| the final score | MRR@25 | paired difference | up | down |
|---|---:|---|---:|---:|
| the full score | 0.840 | | | |
| without the formula's term | 0.840 | +0.000 [+0.000, +0.000] | 0 | 0 |
| without the ranker's cosine | 0.831 | -0.010 [-0.043, +0.025] | 18 | 21 |
| without both | 0.831 | -0.010 [-0.045, +0.025] | 18 | 21 |
| the evidence terms alone (no prior) | 0.614 | -0.226 [-0.277, -0.177] | 3 | 71 |

**TIMS Bench plant standards** (17 molecules; 29 % of the shortlists hold more than one formula; of the saved order's first 25 candidates, 0.8 on average are of another formula than the answer)

| the final score | MRR@25 | paired difference | up | down |
|---|---:|---|---:|---:|
| the full score | 0.902 | | | |
| without the formula's term | 0.902 | +0.000 [+0.000, +0.000] | 0 | 0 |
| without the ranker's cosine | 0.891 | -0.011 [-0.168, +0.137] | 2 | 2 |
| without both | 0.891 | -0.011 [-0.160, +0.137] | 2 | 2 |
| the evidence terms alone (no prior) | 0.481 | -0.421 [-0.634, -0.192] | 2 | 10 |

**Public natural products, never seen by the ranker, folds 0 to 4** (844 molecules; 41 % of the shortlists hold more than one formula; of the saved order's first 25 candidates, 1.6 on average are of another formula than the answer)

| the final score | MRR@25 | paired difference | up | down |
|---|---:|---|---:|---:|
| the full score | 0.645 | | | |
| without the formula's term | 0.644 | -0.001 [-0.003, +0.000] | 1 | 1 |
| without the ranker's cosine | 0.635 | -0.010 [-0.028, +0.008] | 162 | 167 |
| without both | 0.635 | -0.011 [-0.028, +0.006] | 162 | 167 |
| the evidence terms alone (no prior) | 0.440 | -0.206 [-0.229, -0.183] | 60 | 417 |

**CASMI 2022 transfer, never seen by the ranker (the external check: a look, nothing fitted)** (396 molecules; 52 % of the shortlists hold more than one formula; of the saved order's first 25 candidates, 3.2 on average are of another formula than the answer)

| the final score | MRR@25 | paired difference | up | down |
|---|---:|---|---:|---:|
| the full score | 0.409 | | | |
| without the formula's term | 0.408 | -0.000 [-0.001, +0.000] | 2 | 4 |
| without the ranker's cosine | 0.370 | -0.038 [-0.062, -0.013] | 70 | 123 |
| without both | 0.368 | -0.041 [-0.066, -0.015] | 69 | 125 |
| the evidence terms alone (no prior) | 0.298 | -0.111 [-0.143, -0.077] | 68 | 161 |
