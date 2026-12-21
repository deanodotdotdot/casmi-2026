# Visible-library novelty

All arms share the same evaluator-owned masks. [Full empirical observations](novelty.csv) preserve each nn_lib value. Radius is the depth1000 post-filter approximation.

| Mask | Population | n | Median | [0, 0.3) | [0.3, 0.5) | [0.5, 0.7) | [0.7, 0.85) | [0.85, 1.0] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| exact | would-be 3 | 1010 | 0.6190 | 0.00% | 10.89% | 68.02% | 18.61% | 2.48% |
| exact | would-be A | 894 | 0.6452 | 1.01% | 20.81% | 38.37% | 29.64% | 10.18% |
| exact | would-be B | 242 | 0.6325 | 0.83% | 25.62% | 41.32% | 25.21% | 7.02% |
| exact | all | 2146 | 0.6267 | 0.51% | 16.68% | 52.66% | 23.95% | 6.20% |
| r0.7 | would-be 3 | 1010 | 0.6154 | 0.00% | 11.09% | 88.91% | 0.00% | 0.00% |
| r0.7 | would-be A | 894 | 0.6061 | 1.45% | 23.38% | 75.17% | 0.00% | 0.00% |
| r0.7 | would-be B | 242 | 0.6000 | 0.83% | 28.51% | 70.66% | 0.00% | 0.00% |
| r0.7 | all | 2146 | 0.6104 | 0.70% | 18.17% | 81.13% | 0.00% | 0.00% |
