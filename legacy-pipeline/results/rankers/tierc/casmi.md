# CASMI 2022: P + C against P, served (`rankers/tierc/casmi_read.py`; the rule `results/rankers/tierc/README.md`)

Code ff06c28; P's recorded read re-scored and equal. MRR@25 [95 %]; the difference P + C minus P paired over the same molecules.

| group | n | P | P + C | difference [95 %] | changed (gained / lost) |
|---|---|---|---|---|---|
| new | 392 | 0.3622 | 0.3605 | -0.0017 [-0.0052, +0.0008] | 21 (9 / 12) |
| new, would-be A | 202 | 0.4667 | 0.4630 | -0.0037 [-0.0102, +0.0005] | 12 (5 / 7) |
| new, would-be B | 182 | 0.2622 | 0.2627 | +0.0005 [-0.0011, +0.0029] | 9 (4 / 5) |
| new, would-be 3 | 8 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 0 (0 / 0) |
| new, GLACIER-clean | 391 | 0.3606 | 0.3589 | -0.0017 [-0.0050, +0.0008] | 21 (9 / 12) |
| new, GLACIER-clean, would-be A | 201 | 0.4640 | 0.4603 | -0.0037 [-0.0102, +0.0006] | 12 (5 / 7) |
| new, GLACIER-clean, would-be B | 182 | 0.2622 | 0.2627 | +0.0005 [-0.0011, +0.0029] | 9 (4 / 5) |
| new, AnalytiCon | 363 | 0.3440 | 0.3422 | -0.0018 [-0.0052, +0.0009] | 21 (9 / 12) |
| new, eMolecules | 29 | 0.5905 | 0.5905 | +0.0000 [+0.0000, +0.0000] | 0 (0 / 0) |
| new, mass <348 | 159 | 0.2305 | 0.2314 | +0.0009 [-0.0013, +0.0036] | 13 (6 / 7) |
| new, mass >=348 | 233 | 0.4521 | 0.4487 | -0.0034 [-0.0092, -0.0000] | 8 (3 / 5) |
| in table | 105 | 0.8041 | 0.8045 | +0.0004 [+0.0000, +0.0012] | 1 (1 / 0) |
| in table, GLACIER-clean | 40 | 0.7836 | 0.7836 | +0.0000 [+0.0000, +0.0000] | 0 (0 / 0) |
| all | 497 | 0.4556 | 0.4543 | -0.0012 [-0.0040, +0.0008] | 22 (10 / 12) |

The bar: the new molecules' difference -0.0017 against the floor -0.01: no breach.
The run: 253.5 s for 496 molecules; tier-C rows in the windows 1672.
