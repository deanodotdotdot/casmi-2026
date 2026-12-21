# A spectrum-blind baseline on the isomer stage's candidates

Written by `scripts/prior_baseline.py` from `prior_baseline.json`. Each molecule's candidates (`candidates/v1`, the first 20
formulas with a known structure) are ordered by what the index says about them and by nothing read from a spectrum beyond the
formula stage's own score. The denominator is every molecule of the set; an answer that is not among the candidates is a miss.
Tier 1 is read without its held-out slice. No order reads the library flag except `formula_lib_lit`.

## Order `index`

| set | molecules | answer among the candidates | hit@1 | hit@5 | hit@25 | MRR@25 | 95 % interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 188 | 98.4 % | 0.0 % | 1.6 % | 10.6 % | 0.011 | 0.005 to 0.018 |
| tier 1, GNPS uploads in COCONUT or a biological source | 706 | 89.7 % | 0.3 % | 0.9 % | 3.1 % | 0.007 | 0.003 to 0.012 |
| tier 1, GNPS uploads in PubChem only | 242 | 89.3 % | 0.0 % | 1.2 % | 5.4 % | 0.007 | 0.003 to 0.012 |
| tier 1, GNPS uploads in no database | 1,010 | 81.2 % | 0.2 % | 0.7 % | 6.8 % | 0.008 | 0.005 to 0.011 |
| **tier 1, all** | 2,146 | 86.4 % | 0.2 % | 0.9 % | 5.8 % | 0.007 | 0.005 to 0.010 |
| **tier 2, all** | 3,172 | 92.2 % | 0.4 % | 2.4 % | 9.7 % | 0.016 | 0.014 to 0.019 |

## Order `formula_lit`

| set | molecules | answer among the candidates | hit@1 | hit@5 | hit@25 | MRR@25 | 95 % interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 188 | 98.4 % | 43.1 % | 71.3 % | 81.9 % | 0.553 | 0.491 to 0.612 |
| tier 1, GNPS uploads in COCONUT or a biological source | 706 | 89.7 % | 24.9 % | 44.5 % | 51.0 % | 0.333 | 0.302 to 0.363 |
| tier 1, GNPS uploads in PubChem only | 242 | 89.3 % | 1.7 % | 7.0 % | 13.6 % | 0.040 | 0.024 to 0.060 |
| tier 1, GNPS uploads in no database | 1,010 | 81.2 % | 0.1 % | 0.4 % | 4.7 % | 0.005 | 0.003 to 0.007 |
| **tier 1, all** | 2,146 | 86.4 % | 12.2 % | 21.9 % | 27.7 % | 0.165 | 0.151 to 0.179 |
| **tier 2, all** | 3,172 | 92.2 % | 17.6 % | 33.1 % | 50.8 % | 0.249 | 0.236 to 0.262 |

## Order `formula_bio_lit`

| set | molecules | answer among the candidates | hit@1 | hit@5 | hit@25 | MRR@25 | 95 % interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 188 | 98.4 % | 43.1 % | 71.8 % | 83.5 % | 0.557 | 0.497 to 0.615 |
| tier 1, GNPS uploads in COCONUT or a biological source | 706 | 89.7 % | 25.2 % | 45.6 % | 52.3 % | 0.339 | 0.310 to 0.369 |
| tier 1, GNPS uploads in PubChem only | 242 | 89.3 % | 0.4 % | 3.3 % | 9.9 % | 0.020 | 0.010 to 0.032 |
| tier 1, GNPS uploads in no database | 1,010 | 81.2 % | 0.0 % | 0.4 % | 3.9 % | 0.003 | 0.002 to 0.005 |
| **tier 1, all** | 2,146 | 86.4 % | 12.1 % | 21.9 % | 27.5 % | 0.164 | 0.150 to 0.178 |
| **tier 2, all** | 3,172 | 92.2 % | 18.5 % | 35.8 % | 57.6 % | 0.268 | 0.255 to 0.280 |

## Order `formula_bio_pmid`

| set | molecules | answer among the candidates | hit@1 | hit@5 | hit@25 | MRR@25 | 95 % interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 188 | 98.4 % | 50.5 % | 73.9 % | 84.0 % | 0.615 | 0.556 to 0.672 |
| tier 1, GNPS uploads in COCONUT or a biological source | 706 | 89.7 % | 25.8 % | 42.1 % | 50.4 % | 0.332 | 0.301 to 0.364 |
| tier 1, GNPS uploads in PubChem only | 242 | 89.3 % | 0.4 % | 3.3 % | 9.9 % | 0.020 | 0.010 to 0.032 |
| tier 1, GNPS uploads in no database | 1,010 | 81.2 % | 0.0 % | 0.4 % | 3.9 % | 0.003 | 0.002 to 0.005 |
| **tier 1, all** | 2,146 | 86.4 % | 13.0 % | 20.9 % | 26.9 % | 0.167 | 0.152 to 0.182 |
| **tier 2, all** | 3,172 | 92.2 % | 19.7 % | 38.6 % | 58.8 % | 0.285 | 0.271 to 0.298 |

## Order `formula_lib_lit`

| set | molecules | answer among the candidates | hit@1 | hit@5 | hit@25 | MRR@25 | 95 % interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 188 | 98.4 % | 43.1 % | 71.8 % | 83.5 % | 0.557 | 0.500 to 0.617 |
| tier 1, GNPS uploads in COCONUT or a biological source | 706 | 89.7 % | 25.2 % | 45.3 % | 52.3 % | 0.338 | 0.307 to 0.369 |
| tier 1, GNPS uploads in PubChem only | 242 | 89.3 % | 3.7 % | 12.8 % | 30.6 % | 0.084 | 0.060 to 0.112 |
| tier 1, GNPS uploads in no database | 1,010 | 81.2 % | 2.4 % | 8.5 % | 29.4 % | 0.062 | 0.051 to 0.073 |
| **tier 1, all** | 2,146 | 86.4 % | 13.6 % | 26.7 % | 41.8 % | 0.199 | 0.185 to 0.213 |
| **tier 2, all** | 3,172 | 92.2 % | 18.5 % | 35.7 % | 57.4 % | 0.267 | 0.254 to 0.280 |

## Order `formula_bio`

| set | molecules | answer among the candidates | hit@1 | hit@5 | hit@25 | MRR@25 | 95 % interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 188 | 98.4 % | 5.3 % | 14.4 % | 39.9 % | 0.107 | 0.075 to 0.143 |
| tier 1, GNPS uploads in COCONUT or a biological source | 706 | 89.7 % | 3.7 % | 12.3 % | 30.6 % | 0.081 | 0.065 to 0.096 |
| tier 1, GNPS uploads in PubChem only | 242 | 89.3 % | 0.0 % | 0.8 % | 4.5 % | 0.005 | 0.002 to 0.010 |
| tier 1, GNPS uploads in no database | 1,010 | 81.2 % | 0.0 % | 0.4 % | 4.3 % | 0.004 | 0.002 to 0.006 |
| **tier 1, all** | 2,146 | 86.4 % | 1.7 % | 5.6 % | 16.1 % | 0.038 | 0.032 to 0.045 |
| **tier 2, all** | 3,172 | 92.2 % | 4.7 % | 15.7 % | 39.4 % | 0.105 | 0.097 to 0.113 |

## Order `flat_bio_lit`

| set | molecules | answer among the candidates | hit@1 | hit@5 | hit@25 | MRR@25 | 95 % interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 188 | 98.4 % | 54.8 % | 84.0 % | 96.3 % | 0.679 | 0.627 to 0.731 |
| tier 1, GNPS uploads in COCONUT or a biological source | 706 | 89.7 % | 41.9 % | 76.1 % | 85.5 % | 0.564 | 0.534 to 0.593 |
| tier 1, GNPS uploads in PubChem only | 242 | 89.3 % | 0.0 % | 1.2 % | 8.3 % | 0.010 | 0.005 to 0.017 |
| tier 1, GNPS uploads in no database | 1,010 | 81.2 % | 0.0 % | 0.4 % | 2.1 % | 0.002 | 0.001 to 0.003 |
| **tier 1, all** | 2,146 | 86.4 % | 18.6 % | 32.7 % | 38.5 % | 0.247 | 0.231 to 0.264 |
| **tier 2, all** | 3,172 | 92.2 % | 25.9 % | 51.3 % | 75.6 % | 0.372 | 0.358 to 0.386 |

## Order `flat_bio_pop`

| set | molecules | answer among the candidates | hit@1 | hit@5 | hit@25 | MRR@25 | 95 % interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 188 | 98.4 % | 62.8 % | 88.8 % | 96.3 % | 0.739 | 0.687 to 0.789 |
| tier 1, GNPS uploads in COCONUT or a biological source | 706 | 89.7 % | 45.6 % | 78.3 % | 85.7 % | 0.594 | 0.564 to 0.622 |
| tier 1, GNPS uploads in PubChem only | 242 | 89.3 % | 0.0 % | 1.2 % | 8.3 % | 0.010 | 0.005 to 0.016 |
| tier 1, GNPS uploads in no database | 1,010 | 81.2 % | 0.0 % | 0.4 % | 2.1 % | 0.002 | 0.001 to 0.003 |
| **tier 1, all** | 2,146 | 86.4 % | 20.5 % | 33.9 % | 38.5 % | 0.262 | 0.246 to 0.279 |
| **tier 2, all** | 3,172 | 92.2 % | 27.7 % | 53.5 % | 76.0 % | 0.391 | 0.378 to 0.405 |

## Order `flat_bio`

| set | molecules | answer among the candidates | hit@1 | hit@5 | hit@25 | MRR@25 | 95 % interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 188 | 98.4 % | 5.9 % | 19.1 % | 47.9 % | 0.128 | 0.095 to 0.166 |
| tier 1, GNPS uploads in COCONUT or a biological source | 706 | 89.7 % | 5.7 % | 19.0 % | 48.9 % | 0.127 | 0.109 to 0.145 |
| tier 1, GNPS uploads in PubChem only | 242 | 89.3 % | 0.0 % | 0.0 % | 3.7 % | 0.003 | 0.001 to 0.005 |
| tier 1, GNPS uploads in no database | 1,010 | 81.2 % | 0.0 % | 0.4 % | 2.9 % | 0.003 | 0.002 to 0.004 |
| **tier 1, all** | 2,146 | 86.4 % | 2.4 % | 8.1 % | 22.0 % | 0.054 | 0.048 to 0.062 |
| **tier 2, all** | 3,172 | 92.2 % | 7.6 % | 24.3 % | 54.9 % | 0.160 | 0.151 to 0.170 |

## Order `flat_lit`

| set | molecules | answer among the candidates | hit@1 | hit@5 | hit@25 | MRR@25 | 95 % interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 188 | 98.4 % | 54.8 % | 83.0 % | 94.2 % | 0.673 | 0.620 to 0.727 |
| tier 1, GNPS uploads in COCONUT or a biological source | 706 | 89.7 % | 41.8 % | 74.9 % | 83.0 % | 0.557 | 0.528 to 0.588 |
| tier 1, GNPS uploads in PubChem only | 242 | 89.3 % | 1.2 % | 7.8 % | 18.6 % | 0.043 | 0.027 to 0.062 |
| tier 1, GNPS uploads in no database | 1,010 | 81.2 % | 0.1 % | 0.4 % | 3.0 % | 0.004 | 0.002 to 0.006 |
| **tier 1, all** | 2,146 | 86.4 % | 18.7 % | 33.0 % | 39.1 % | 0.249 | 0.233 to 0.265 |
| **tier 2, all** | 3,172 | 92.2 % | 24.9 % | 45.6 % | 62.0 % | 0.341 | 0.327 to 0.354 |

## Order `fitted`

| set | molecules | answer among the candidates | hit@1 | hit@5 | hit@25 | MRR@25 | 95 % interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 188 | 98.4 % | 65.4 % | 90.4 % | 96.8 % | 0.765 | 0.715 to 0.811 |
| tier 1, GNPS uploads in COCONUT or a biological source | 706 | 89.7 % | 45.6 % | 74.2 % | 84.6 % | 0.582 | 0.553 to 0.612 |
| tier 1, GNPS uploads in PubChem only | 242 | 89.3 % | 0.0 % | 0.4 % | 7.8 % | 0.007 | 0.004 to 0.011 |
| tier 1, GNPS uploads in no database | 1,010 | 81.2 % | 0.0 % | 0.4 % | 2.4 % | 0.002 | 0.001 to 0.003 |
| **tier 1, all** | 2,146 | 86.4 % | 20.7 % | 32.6 % | 38.3 % | 0.260 | 0.243 to 0.278 |
| **tier 2, all** | 3,172 | 92.2 % | 30.3 % | 55.8 % | 77.8 % | 0.418 | 0.403 to 0.432 |

## Order `class_prior_q15`

| set | molecules | answer among the candidates | hit@1 | hit@5 | hit@25 | MRR@25 | 95 % interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 188 | 98.4 % | 60.6 % | 88.8 % | 95.7 % | 0.729 | 0.678 to 0.781 |
| tier 1, GNPS uploads in COCONUT or a biological source | 706 | 89.7 % | 39.1 % | 66.4 % | 78.2 % | 0.510 | 0.479 to 0.541 |
| tier 1, GNPS uploads in PubChem only | 242 | 89.3 % | 0.0 % | 0.0 % | 6.6 % | 0.006 | 0.003 to 0.009 |
| tier 1, GNPS uploads in no database | 1,010 | 81.2 % | 0.0 % | 0.4 % | 2.6 % | 0.002 | 0.001 to 0.004 |
| **tier 1, all** | 2,146 | 86.4 % | 18.2 % | 29.8 % | 36.1 % | 0.233 | 0.218 to 0.250 |
| **tier 2, all** | 3,172 | 92.2 % | 31.2 % | 55.9 % | 78.1 % | 0.424 | 0.409 to 0.439 |

## Order `class_prior_q30`

| set | molecules | answer among the candidates | hit@1 | hit@5 | hit@25 | MRR@25 | 95 % interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 188 | 98.4 % | 61.7 % | 89.4 % | 95.7 % | 0.737 | 0.686 to 0.787 |
| tier 1, GNPS uploads in COCONUT or a biological source | 706 | 89.7 % | 40.4 % | 68.0 % | 79.0 % | 0.523 | 0.492 to 0.553 |
| tier 1, GNPS uploads in PubChem only | 242 | 89.3 % | 0.0 % | 0.0 % | 6.6 % | 0.006 | 0.003 to 0.009 |
| tier 1, GNPS uploads in no database | 1,010 | 81.2 % | 0.0 % | 0.4 % | 2.6 % | 0.002 | 0.001 to 0.004 |
| **tier 1, all** | 2,146 | 86.4 % | 18.7 % | 30.4 % | 36.4 % | 0.238 | 0.222 to 0.255 |
| **tier 2, all** | 3,172 | 92.2 % | 31.1 % | 55.9 % | 78.1 % | 0.423 | 0.409 to 0.438 |

## Order `class_prior_q50`

| set | molecules | answer among the candidates | hit@1 | hit@5 | hit@25 | MRR@25 | 95 % interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 188 | 98.4 % | 63.8 % | 88.8 % | 95.7 % | 0.748 | 0.698 to 0.797 |
| tier 1, GNPS uploads in COCONUT or a biological source | 706 | 89.7 % | 41.6 % | 69.7 % | 79.9 % | 0.539 | 0.508 to 0.570 |
| tier 1, GNPS uploads in PubChem only | 242 | 89.3 % | 0.4 % | 0.8 % | 7.0 % | 0.011 | 0.004 to 0.021 |
| tier 1, GNPS uploads in no database | 1,010 | 81.2 % | 0.0 % | 0.4 % | 2.7 % | 0.003 | 0.001 to 0.004 |
| **tier 1, all** | 2,146 | 86.4 % | 19.3 % | 31.0 % | 36.7 % | 0.245 | 0.229 to 0.263 |
| **tier 2, all** | 3,172 | 92.2 % | 31.1 % | 56.0 % | 78.0 % | 0.423 | 0.408 to 0.438 |

## What a perfect order within the formula could reach

`formula first`: the answer first within its formula, the formulas in strict order. `interleaved`: one candidate per formula in turn.

| set | answer's formula ranked 1 | 2 | 3 | 4-5 | 6-10 | 11-20 | MRR@25, formula first | MRR@25, interleaved | first formula's candidates (median) | fewer than 25 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 151 | 18 | 3 | 4 | 7 | 2 | 0.815 | 0.868 | 802 | 9.6 % |
| tier 1, GNPS uploads in COCONUT or a biological source | 362 | 59 | 40 | 48 | 66 | 58 | 0.519 | 0.607 | 381 | 20.0 % |
| tier 1, GNPS uploads in PubChem only | 82 | 32 | 17 | 21 | 48 | 16 | 0.348 | 0.480 | 280 | 17.4 % |
| tier 1, GNPS uploads in no database | 362 | 164 | 71 | 70 | 60 | 93 | 0.379 | 0.493 | 46 | 40.8 % |
| **tier 1, all** | 957 | 273 | 131 | 143 | 181 | 169 | 0.460 | 0.562 | 142 | 28.6 % |
| **tier 2, all** | 1,897 | 372 | 153 | 179 | 172 | 150 | 0.614 | 0.696 | 327 | 25.4 % |

## By the answer's PubMed count (molecules whose answer is among the candidates)

### **tier 1, test-like**

| PubMed records of the answer | molecules | MRR@25 `index` | MRR@25 `formula_bio_lit` | MRR@25 `flat_bio_lit` | MRR@25 `fitted` | MRR@25 `class_prior_q30` | hit@25 `index` | hit@25 `formula_bio_lit` | hit@25 `flat_bio_lit` | hit@25 `fitted` | hit@25 `class_prior_q30` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 6 | 0.000 | 0.040 | 0.246 | 0.167 | 0.167 | 0.0 % | 33.3 % | 50.0 % | 50.0 % | 50.0 % |
| 1-9 | 17 | 0.004 | 0.382 | 0.300 | 0.336 | 0.363 | 5.9 % | 88.2 % | 94.1 % | 100.0 % | 88.2 % |
| 10-99 | 37 | 0.007 | 0.493 | 0.475 | 0.652 | 0.601 | 5.4 % | 97.3 % | 100.0 % | 100.0 % | 100.0 % |
| 100+ | 125 | 0.013 | 0.638 | 0.828 | 0.904 | 0.874 | 13.6 % | 83.2 % | 100.0 % | 100.0 % | 100.0 % |

### tier 1, GNPS uploads in COCONUT or a biological source

| PubMed records of the answer | molecules | MRR@25 `index` | MRR@25 `formula_bio_lit` | MRR@25 `flat_bio_lit` | MRR@25 `fitted` | MRR@25 `class_prior_q30` | hit@25 `index` | hit@25 `formula_bio_lit` | hit@25 `flat_bio_lit` | hit@25 `fitted` | hit@25 `class_prior_q30` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 71 | 0.016 | 0.187 | 0.256 | 0.164 | 0.223 | 2.8 % | 42.2 % | 63.4 % | 62.0 % | 62.0 % |
| 1-9 | 111 | 0.006 | 0.339 | 0.453 | 0.422 | 0.439 | 3.6 % | 62.2 % | 98.2 % | 91.9 % | 88.3 % |
| 10-99 | 199 | 0.006 | 0.341 | 0.630 | 0.683 | 0.585 | 2.5 % | 55.8 % | 99.5 % | 100.0 % | 89.5 % |
| 100+ | 252 | 0.006 | 0.479 | 0.810 | 0.859 | 0.747 | 4.4 % | 63.1 % | 100.0 % | 100.0 % | 94.4 % |

### tier 1, GNPS uploads in PubChem only

| PubMed records of the answer | molecules | MRR@25 `index` | MRR@25 `formula_bio_lit` | MRR@25 `flat_bio_lit` | MRR@25 `fitted` | MRR@25 `class_prior_q30` | hit@25 `index` | hit@25 `formula_bio_lit` | hit@25 `flat_bio_lit` | hit@25 `fitted` | hit@25 `class_prior_q30` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 139 | 0.009 | 0.007 | 0.003 | 0.004 | 0.004 | 5.0 % | 5.0 % | 3.6 % | 4.3 % | 4.3 % |
| 1-9 | 66 | 0.005 | 0.050 | 0.025 | 0.017 | 0.013 | 7.6 % | 22.7 % | 19.7 % | 18.2 % | 15.2 % |
| 10-99 | 11 | 0.006 | 0.045 | 0.039 | 0.008 | 0.000 | 9.1 % | 18.2 % | 18.2 % | 9.1 % | 0.0 % |
| 100+ | 0 | – | – | – | – | – | – | – | – | – | – |

### tier 1, GNPS uploads in no database

| PubMed records of the answer | molecules | MRR@25 `index` | MRR@25 `formula_bio_lit` | MRR@25 `flat_bio_lit` | MRR@25 `fitted` | MRR@25 `class_prior_q30` | hit@25 `index` | hit@25 `formula_bio_lit` | hit@25 `flat_bio_lit` | hit@25 `fitted` | hit@25 `class_prior_q30` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 820 | 0.009 | 0.004 | 0.002 | 0.003 | 0.003 | 8.4 % | 4.8 % | 2.6 % | 2.9 % | 3.2 % |
| 1-9 | 0 | – | – | – | – | – | – | – | – | – | – |
| 10-99 | 0 | – | – | – | – | – | – | – | – | – | – |
| 100+ | 0 | – | – | – | – | – | – | – | – | – | – |

### **tier 1, all**

| PubMed records of the answer | molecules | MRR@25 `index` | MRR@25 `formula_bio_lit` | MRR@25 `flat_bio_lit` | MRR@25 `fitted` | MRR@25 `class_prior_q30` | hit@25 `index` | hit@25 `formula_bio_lit` | hit@25 `flat_bio_lit` | hit@25 `fitted` | hit@25 `class_prior_q30` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1,036 | 0.010 | 0.017 | 0.021 | 0.015 | 0.019 | 7.5 % | 7.5 % | 7.1 % | 7.4 % | 7.6 % |
| 1-9 | 194 | 0.006 | 0.244 | 0.294 | 0.277 | 0.287 | 5.1 % | 51.0 % | 71.1 % | 67.5 % | 63.4 % |
| 10-99 | 247 | 0.007 | 0.351 | 0.580 | 0.648 | 0.562 | 3.2 % | 60.3 % | 96.0 % | 96.0 % | 87.0 % |
| 100+ | 377 | 0.009 | 0.532 | 0.816 | 0.874 | 0.789 | 7.4 % | 69.8 % | 100.0 % | 100.0 % | 96.3 % |

### **tier 2, all**

| PubMed records of the answer | molecules | MRR@25 `index` | MRR@25 `formula_bio_lit` | MRR@25 `flat_bio_lit` | MRR@25 `fitted` | MRR@25 `class_prior_q30` | hit@25 `index` | hit@25 `formula_bio_lit` | hit@25 `flat_bio_lit` | hit@25 `fitted` | hit@25 `class_prior_q30` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 651 | 0.021 | 0.098 | 0.115 | 0.134 | 0.147 | 13.1 % | 39.0 % | 52.2 % | 56.2 % | 57.6 % |
| 1-9 | 955 | 0.019 | 0.208 | 0.256 | 0.295 | 0.304 | 11.7 % | 65.2 % | 80.0 % | 83.6 % | 83.7 % |
| 10-99 | 608 | 0.013 | 0.344 | 0.497 | 0.570 | 0.569 | 7.9 % | 72.7 % | 96.2 % | 98.0 % | 97.7 % |
| 100+ | 709 | 0.017 | 0.534 | 0.788 | 0.861 | 0.862 | 8.9 % | 71.8 % | 100.0 % | 100.0 % | 100.0 % |

## Re-weighted to a population's documentation mix

Each set's molecules re-weighted so that the answers' PubMed strata have the shares of a population of the index
(`documentation_mix.json`); the share of answers among the candidates is kept. MRR@25, `formula_bio_lit` / `fitted` / `class_prior_q30`.

| set | as measured | coconut_no_library | biological_no_library | pubchem_only |
|---|---:|---:|---:|---:|
| **tier 1, test-like** | 0.557 / 0.765 / 0.737 | 0.112 / 0.204 / 0.208 (n_eff 9) | 0.104 / 0.201 / 0.205 (n_eff 9) | 0.047 / 0.168 / 0.169 (n_eff 6) |
| tier 1, GNPS uploads in COCONUT or a biological source | 0.339 / 0.582 / 0.523 | 0.197 / 0.199 / 0.243 (n_eff 110) | 0.194 / 0.194 / 0.239 (n_eff 105) | 0.171 / 0.152 / 0.205 (n_eff 74) |
| tier 1, GNPS uploads in PubChem only | 0.020 / 0.007 / 0.006 | 0.015 / 0.006 / 0.005 (n_eff 196) | 0.014 / 0.005 / 0.005 (n_eff 191) | 0.008 / 0.004 / 0.004 (n_eff 146) |
| tier 1, GNPS uploads in no database | 0.003 / 0.002 / 0.002 | not estimable | not estimable | not estimable |
| **tier 1, all** | 0.164 / 0.260 / 0.238 | 0.058 / 0.065 / 0.069 (n_eff 1245) | 0.054 / 0.061 / 0.064 (n_eff 1265) | 0.019 / 0.018 / 0.022 (n_eff 1083) |
| **tier 2, all** | 0.268 / 0.418 / 0.423 | 0.114 / 0.159 / 0.170 (n_eff 1003) | 0.112 / 0.156 / 0.167 (n_eff 958) | 0.093 / 0.127 / 0.139 (n_eff 682) |

## How the first 25 places are shared between the formulas

Molecules with at least 25 candidates: the places of the first 25 that go to the first formula's candidates, and the formulas the 25 come from.

| tier | order | molecules | from the first formula (mean) | (median) | formulas in the 25 (mean) |
|---|---:|---:|---:|---:|---:|
| tier 1 | formula_bio_lit | 2,134 | 20.0 | 25 | 1.6 |
| tier 1 | flat_bio_lit | 2,134 | 10.6 | 8 | 3.6 |
| tier 1 | fitted | 2,134 | 13.4 | 16 | 2.8 |
| tier 1 | class_prior_q30 | 2,134 | 14.1 | 17 | 2.6 |
| tier 2 | formula_bio_lit | 3,162 | 20.5 | 25 | 1.7 |
| tier 2 | flat_bio_lit | 3,162 | 12.2 | 13 | 3.7 |
| tier 2 | fitted | 3,162 | 14.7 | 20 | 3.0 |
| tier 2 | class_prior_q30 | 3,162 | 15.1 | 20 | 2.8 |

## The fitted weights

`fitted`: four free weights, each molecule counted once.

| used for | fitted on | formula_llr | annotation | log1p_pmid_count | log1p_patent_count |
|---|---:|---:|---:|---:|---:|
| tier 1's reading | tier 2 (2,923 molecules) | 4.575 | 9.639 | 0.519 | 0.151 |
| tier 2's reading | tier 1 (1,034 molecules) | 2.589 | 3.684 | 0.434 | 0.411 |

`class_prior_qNN`: the class term fixed by the assumed share q, two weights fitted with the molecules weighted to `coconut_no_library`'s PubMed strata.

| used for | q | fitted on | formula_llr | pop |
|---|---:|---:|---:|---:|
| tier 1's reading | 0.15 | tier 2 (2,923 molecules) | 4.310 | 0.049 |
| tier 1's reading | 0.30 | tier 2 (2,923 molecules) | 4.431 | 0.072 |
| tier 1's reading | 0.50 | tier 2 (2,923 molecules) | 4.694 | 0.107 |
| tier 2's reading | 0.15 | tier 1 (1,034 molecules) | 1.821 | 0.114 |
| tier 2's reading | 0.30 | tier 1 (1,034 molecules) | 2.002 | 0.135 |
| tier 2's reading | 0.50 | tier 1 (1,034 molecules) | 2.255 | 0.168 |
