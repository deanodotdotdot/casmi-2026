# The evidence models on casmi2017, read once

2026-11-13. Written by [`scripts/evidence_trees_test.py`](scripts/evidence_trees_test.py) `--read-external casmi2017`. An external-check dataset, read after [the test's](evidence_trees_test.md) rule was applied, at the user's request; nothing is chosen on it. The answer's mean reciprocal rank within its group (its candidates of the answer's class in the shipped tier 1's first 100), the share placed first in brackets.

| model | every molecule (158) | never seen (48) |
|---|---:|---:|
| tier1 alone | 0.4304 (0.253) | 0.3062 (0.125) |
| shipped flat score | 0.5433 (0.392) | 0.4652 (0.333) |
| linear, trained on natural products | 0.5629 (0.399) | 0.4930 (0.333) |
| curves, trained on natural products | 0.5393 (0.373) | 0.4417 (0.271) |
| curves with context, trained on natural products | 0.5449 (0.380) | 0.4566 (0.292) |
| linear, trained on gnps timstof stress | 0.5491 (0.380) | 0.4951 (0.333) |
| curves, trained on gnps timstof stress | 0.5442 (0.380) | 0.5051 (0.333) |
| curves with context, trained on gnps timstof stress | 0.5505 (0.380) | 0.5166 (0.354) |

Paired, curves with context minus linear:

- every molecule, trained on natural_products: -0.0180 [-0.0470, +0.0125] (25 up, 42 down)
- every molecule, trained on gnps_timstof_stress: +0.0014 [-0.0204, +0.0222] (31 up, 32 down)
- never seen, trained on natural_products: -0.0364 [-0.0898, +0.0121] (10 up, 17 down)
- never seen, trained on gnps_timstof_stress: +0.0215 [-0.0056, +0.0525] (12 up, 10 down)
