# The isomer re-ranking stage on the dev sets

Written by `pipeline/isomer_rank/recall.py` from `recall_t1.json` and `recall_t2.json` (and `fit.json`). Tier 0: the class prior, the literature counts and the formula score, library hits first; tier 1 (its own section) adds the contrastive cosine. Sections 1 to 3 and those after them are tier 0's. The denominator is every molecule of the set: an answer not among the candidates is a miss, and so is one ranked below the stage's `--keep` (100); the GNPS uploads in no database are misses by definition. Tier 1 is read without its held-out slice. Intervals: 2,000 bootstrap resamples of the set's molecules. The test-like slice and the GNPS uploads in no database are read with the shipped weights; tier 2 and the GNPS uploads in a database with weights cross-fitted without their fold.

## 1. Library off (spectrum-blind)

| set | molecules | answer among the candidates | hit@1 | hit@5 | hit@25 | MRR@25 [95 % interval] |
|---|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 188 | 98.9 % | 63.8 % | 89.9 % | 96.3 % | 0.752 [0.701, 0.804] |
| tier 1, GNPS uploads in a database | 948 | 95.1 % | 32.8 % | 55.1 % | 65.8 % | 0.426 [0.398, 0.453] |
| … A: in COCONUT or a biological source | 706 | 95.8 % | 44.0 % | 73.9 % | 86.0 % | 0.570 [0.541, 0.599] |
| … B: in PubChem only | 242 | 93.4 % | 0.0 % | 0.0 % | 7.0 % | 0.006 [0.003, 0.009] |
| tier 1, GNPS uploads in no database | 1,010 | 85.5 % | 0.0 % | 0.0 % | 0.0 % | 0.000 [0.000, 0.000] |
| **tier 1, all** | 2,146 | 91.0 % | 20.1 % | 32.2 % | 37.5 % | 0.254 [0.237, 0.271] |
| **tier 2, all** | 3,172 | 96.6 % | 31.3 % | 57.5 % | 81.8 % | 0.432 [0.417, 0.447] |

The GNPS uploads in no database have their answer among the candidates only through the library entry that measured them, and count as misses here (and in tier 1's total).

## 2. No public spectrum (every reference spectrum of the answer's key hidden)

| set | molecules | hit@1 | hit@5 | hit@25 | MRR@25 [95 % interval] | molecules with a promoted candidate | of those, a wrong one | MRR@25 minus library off |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 188 | 46.3 % | 87.2 % | 95.7 % | 0.638 [0.587, 0.689] | 59 | 59 | -0.114 [-0.145, -0.082] |
| tier 1, GNPS uploads in a database | 948 | 29.4 % | 54.4 % | 65.8 % | 0.404 [0.378, 0.432] | 115 | 115 | -0.022 [-0.029, -0.015] |
| … A: in COCONUT or a biological source | 706 | 39.5 % | 73.1 % | 86.0 % | 0.541 [0.511, 0.571] | 84 | 84 | -0.029 [-0.039, -0.020] |
| … B: in PubChem only | 242 | 0.0 % | 0.0 % | 7.0 % | 0.006 [0.003, 0.009] | 31 | 31 | -0.000 [-0.000, +0.000] |
| tier 1, GNPS uploads in no database | 1,010 | 0.0 % | 0.0 % | 0.0 % | 0.000 [0.000, 0.000] | 263 | 263 | +0.000 [+0.000, +0.000] |
| **tier 1, all** | 2,146 | 17.1 % | 31.7 % | 37.5 % | 0.234 [0.218, 0.251] | 437 | 437 | -0.020 [-0.024, -0.016] |
| **tier 2, all** | 3,172 | 28.1 % | 56.2 % | 81.5 % | 0.407 [0.394, 0.421] | 662 | 662 | -0.025 [-0.029, -0.021] |

With the answer's spectra hidden every promoted candidate is a wrong one: the column counts the molecules whose list a wrong library hit heads.

## 3. With public spectra (the query spectra and their twins hidden)

| set | molecules | read: a reference of the answer left | hit@1 | hit@5 | hit@25 | MRR@25 [95 % interval] | answer promoted | a wrong promotion first | with one under a query adduct: MRR@25 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 188 | 188 | 78.2 % | 93.6 % | 97.9 % | 0.853 [0.813, 0.891] | 134 | 24 | 186: 0.857 [0.814, 0.899] |
| tier 1, GNPS uploads in a database | 948 | 818 | 77.9 % | 86.7 % | 90.1 % | 0.818 [0.793, 0.843] | 577 | 33 | 766: 0.849 [0.825, 0.872] |
| … A: in COCONUT or a biological source | 706 | 654 | 79.2 % | 89.8 % | 93.9 % | 0.839 [0.814, 0.864] | 455 | 25 | 620: 0.854 [0.830, 0.879] |
| … B: in PubChem only | 242 | 164 | 72.6 % | 74.4 % | 75.0 % | 0.735 [0.669, 0.802] | 122 | 8 | 146: 0.826 [0.766, 0.885] |
| tier 1, GNPS uploads in no database | 1,010 | 5 | 0.0 % | 0.0 % | 0.0 % | 0.000 [0.000, 0.000] | 1 | 1 | 4: 0.000 [0.000, 0.000] |
| **tier 1, all** | 2,146 | 1,011 | 77.5 % | 87.5 % | 91.1 % | 0.821 [0.798, 0.841] | 712 | 58 | 956: 0.847 [0.826, 0.867] |
| **tier 2, all** | 3,172 | 3,148 | 78.5 % | 89.5 % | 94.2 % | 0.834 [0.823, 0.846] | 2,502 | 274 | 2,999: 0.855 [0.844, 0.866] |

## Tier 1 beside tier 0

Tier 1: the same score with the contrastive cosine (the archived `final30`, adduct-weighted mean over the molecule's spectra) times b, each molecule with its cross-fitted a, lambda and b (`fit_tier1.json`); the cosines from the tier's cosine cache. The difference is paired by molecule, its interval 2,000 bootstrap resamples of the set's molecules.

| set | reading | molecules | tier 0 MRR@25 | tier 1 MRR@25 [95 % interval] | tier 1 − tier 0 [95 % interval] | hit@1 | hit@25 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 1. library off | 188 | 0.752 | 0.596 [0.542, 0.650] | -0.156 [-0.217, -0.089] | 63.8 % → 44.7 % | 96.3 % → 94.2 % |
| **tier 1, test-like** | 2. no public spectrum | 188 | 0.638 | 0.525 [0.473, 0.577] | -0.113 [-0.167, -0.055] | 46.3 % → 33.5 % | 95.7 % → 94.2 % |
| **tier 1, test-like** | 3. with public spectra | 188 | 0.853 | 0.818 [0.770, 0.863] | -0.035 [-0.074, +0.001] | 78.2 % → 74.5 % | 97.9 % → 96.3 % |
| tier 1, GNPS uploads in a database | 1. library off | 948 | 0.426 | 0.529 [0.501, 0.557] | +0.102 [+0.072, +0.134] | 32.8 % → 42.2 % | 65.8 % → 79.8 % |
| tier 1, GNPS uploads in a database | 2. no public spectrum | 948 | 0.404 | 0.507 [0.480, 0.535] | +0.103 [+0.076, +0.132] | 29.4 % → 39.0 % | 65.8 % → 79.8 % |
| tier 1, GNPS uploads in a database | 3. with public spectra | 818 | 0.818 | 0.797 [0.772, 0.821] | -0.021 [-0.038, -0.003] | 77.9 % → 76.2 % | 90.1 % → 88.6 % |
| … A: in COCONUT or a biological source | 1. library off | 706 | 0.570 | 0.645 [0.614, 0.676] | +0.075 [+0.038, +0.113] | 44.0 % → 53.5 % | 86.0 % → 87.8 % |
| … A: in COCONUT or a biological source | 2. no public spectrum | 706 | 0.541 | 0.618 [0.588, 0.648] | +0.078 [+0.041, +0.113] | 39.5 % → 49.7 % | 86.0 % → 87.8 % |
| … A: in COCONUT or a biological source | 3. with public spectra | 654 | 0.839 | 0.808 [0.778, 0.835] | -0.031 [-0.054, -0.009] | 79.2 % → 76.9 % | 93.9 % → 89.5 % |
| … B: in PubChem only | 1. library off | 242 | 0.006 | 0.190 [0.154, 0.228] | +0.184 [+0.148, +0.220] | 0.0 % → 9.1 % | 7.0 % → 56.6 % |
| … B: in PubChem only | 2. no public spectrum | 242 | 0.006 | 0.181 [0.147, 0.218] | +0.175 [+0.140, +0.212] | 0.0 % → 7.8 % | 7.0 % → 56.6 % |
| … B: in PubChem only | 3. with public spectra | 164 | 0.735 | 0.757 [0.691, 0.818] | +0.022 [+0.010, +0.038] | 72.6 % → 73.2 % | 75.0 % → 85.4 % |
| tier 1, GNPS uploads in no database | 1. library off | 1,010 | 0.000 | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] | 0.0 % → 0.0 % | 0.0 % → 0.0 % |
| tier 1, GNPS uploads in no database | 2. no public spectrum | 1,010 | 0.000 | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] | 0.0 % → 0.0 % | 0.0 % → 0.0 % |
| tier 1, GNPS uploads in no database | 3. with public spectra | 5 | 0.000 | 0.000 [0.000, 0.000] | +0.000 [+0.000, +0.000] | 0.0 % → 0.0 % | 0.0 % → 0.0 % |
| **tier 1, all** | 1. library off | 2,146 | 0.254 | 0.286 [0.268, 0.303] | +0.032 [+0.017, +0.047] | 20.1 % → 22.6 % | 37.5 % → 43.5 % |
| **tier 1, all** | 2. no public spectrum | 2,146 | 0.234 | 0.270 [0.254, 0.286] | +0.035 [+0.022, +0.049] | 17.1 % → 20.2 % | 37.5 % → 43.5 % |
| **tier 1, all** | 3. with public spectra | 1,011 | 0.821 | 0.797 [0.774, 0.819] | -0.023 [-0.040, -0.008] | 77.5 % → 75.5 % | 91.1 % → 89.6 % |
| **tier 2, all** | 1. library off | 3,172 | 0.432 | 0.581 [0.567, 0.596] | +0.149 [+0.131, +0.164] | 31.3 % → 46.1 % | 81.8 % → 89.2 % |
| **tier 2, all** | 2. no public spectrum | 3,172 | 0.407 | 0.541 [0.527, 0.555] | +0.134 [+0.118, +0.148] | 28.1 % → 40.4 % | 81.5 % → 89.1 % |
| **tier 2, all** | 3. with public spectra | 3,148 | 0.834 | 0.850 [0.838, 0.861] | +0.016 [+0.009, +0.021] | 78.5 % → 80.0 % | 94.2 % → 94.8 % |

## The class share q, library off

| set | MRR@25 at q = 0.15 | 1/3 | 0.50 |
|---|---:|---:|---:|
| **tier 1, test-like** | 0.743 | 0.752 | 0.752 |
| tier 1, GNPS uploads in a database | 0.414 | 0.426 | 0.437 |
| … A: in COCONUT or a biological source | 0.554 | 0.570 | 0.583 |
| … B: in PubChem only | 0.006 | 0.006 | 0.010 |
| tier 1, GNPS uploads in no database | 0.000 | 0.000 | 0.000 |
| **tier 1, all** | 0.248 | 0.254 | 0.259 |
| **tier 2, all** | 0.424 | 0.432 | 0.435 |

Each q with its own weights, fitted (and cross-fitted) at that q.

## By the answer's PubMed records, and re-weighted to COCONUT's structures without a library spectrum

Re-weighted: each set's molecules weighted so that the answers' PubMed strata have the shares of `coconut_no_library` (`documentation_mix.json`), the share of answers among the candidates kept; `n_eff` is the effective number of molecules.

### 1. library off

| set | PubMed 0: molecules: MRR@25 | PubMed 1-9: molecules: MRR@25 | PubMed 10-99: molecules: MRR@25 | PubMed 100+: molecules: MRR@25 | re-weighted MRR@25 |
|---|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 6: 0.250 | 17: 0.363 | 38: 0.612 | 125: 0.883 | 0.275 (hit@1 17.1 %, hit@25 57.6 %; n_eff 9) |
| tier 1, GNPS uploads in a database | 226: 0.077 | 195: 0.281 | 220: 0.571 | 261: 0.789 | 0.119 (hit@1 6.1 %, hit@25 31.3 %; n_eff 338) |
| … A: in COCONUT or a biological source | 78: 0.218 | 127: 0.424 | 210: 0.598 | 261: 0.789 | 0.253 (hit@1 12.3 %, hit@25 66.1 %; n_eff 121) |
| … B: in PubChem only | 148: 0.003 | 68: 0.014 | 10: 0.000 | – | 0.005 (hit@1 0.0 %, hit@25 5.8 %; n_eff 208) |
| tier 1, GNPS uploads in no database | – | – | – | – | not estimable |
| **tier 1, all** | 232: 0.082 | 212: 0.288 | 258: 0.577 | 386: 0.820 | 0.066 (hit@1 3.4 %, hit@25 17.1 %; n_eff 349) |
| **tier 2, all** | 678: 0.150 | 989: 0.302 | 643: 0.529 | 755: 0.835 | 0.180 (hit@1 8.2 %, hit@25 62.0 %; n_eff 1044) |

### 2. no public spectrum

| set | PubMed 0: molecules: MRR@25 | PubMed 1-9: molecules: MRR@25 | PubMed 10-99: molecules: MRR@25 | PubMed 100+: molecules: MRR@25 | re-weighted MRR@25 |
|---|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 6: 0.139 | 17: 0.353 | 38: 0.522 | 125: 0.746 | 0.185 (hit@1 3.9 %, hit@25 57.6 %; n_eff 9) |
| tier 1, GNPS uploads in a database | 226: 0.075 | 195: 0.269 | 220: 0.553 | 261: 0.735 | 0.115 (hit@1 5.7 %, hit@25 31.3 %; n_eff 338) |
| … A: in COCONUT or a biological source | 78: 0.213 | 127: 0.406 | 210: 0.580 | 261: 0.735 | 0.245 (hit@1 11.7 %, hit@25 66.1 %; n_eff 121) |
| … B: in PubChem only | 148: 0.003 | 68: 0.014 | 10: 0.000 | – | 0.005 (hit@1 0.0 %, hit@25 5.8 %; n_eff 208) |
| tier 1, GNPS uploads in no database | – | – | – | – | not estimable |
| **tier 1, all** | 232: 0.077 | 212: 0.276 | 258: 0.549 | 386: 0.738 | 0.062 (hit@1 3.0 %, hit@25 17.1 %; n_eff 349) |
| **tier 2, all** | 678: 0.145 | 989: 0.283 | 643: 0.495 | 755: 0.788 | 0.171 (hit@1 7.4 %, hit@25 61.7 %; n_eff 1044) |

### 3. with public spectra

| set | PubMed 0: molecules: MRR@25 | PubMed 1-9: molecules: MRR@25 | PubMed 10-99: molecules: MRR@25 | PubMed 100+: molecules: MRR@25 | re-weighted MRR@25 |
|---|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 6: 0.583 | 17: 0.596 | 38: 0.775 | 125: 0.938 | 0.582 (hit@1 49.1 %, hit@25 84.8 %; n_eff 9) |
| tier 1, GNPS uploads in a database | 167: 0.753 | 164: 0.860 | 200: 0.844 | 255: 0.917 | 0.745 (hit@1 72.3 %, hit@25 80.7 %; n_eff 252) |
| … A: in COCONUT or a biological source | 66: 0.777 | 114: 0.885 | 193: 0.844 | 255: 0.917 | 0.768 (hit@1 73.4 %, hit@25 88.8 %; n_eff 102) |
| … B: in PubChem only | 101: 0.738 | 50: 0.802 | 7: 0.857 | – | 0.724 (hit@1 71.2 %, hit@25 73.9 %; n_eff 143) |
| tier 1, GNPS uploads in no database | – | – | – | – | not estimable |
| **tier 1, all** | 173: 0.747 | 181: 0.835 | 238: 0.833 | 380: 0.924 | 0.737 (hit@1 71.0 %, hit@25 80.8 %; n_eff 262) |
| **tier 2, all** | 670: 0.827 | 979: 0.826 | 639: 0.860 | 755: 0.946 | 0.800 (hit@1 74.7 %, hit@25 91.2 %; n_eff 1032) |

## By ion mode

MRR@25 by the modes of the molecule's query spectra (molecules).

| set | reading | positive only | negative only | both |
|---|---:|---:|---:|---:|
| **tier 1, test-like** | 1. library off | 0.746 (84) | 0.672 (13) | 0.769 (91) |
| **tier 1, test-like** | 2. no public spectrum | 0.664 (84) | 0.672 (13) | 0.608 (91) |
| **tier 1, test-like** | 3. with public spectra | 0.877 (84) | 0.762 (13) | 0.843 (91) |
| tier 1, GNPS uploads in a database | 1. library off | 0.426 (948) | – | – |
| tier 1, GNPS uploads in a database | 2. no public spectrum | 0.404 (948) | – | – |
| tier 1, GNPS uploads in a database | 3. with public spectra | 0.818 (818) | – | – |
| … A: in COCONUT or a biological source | 1. library off | 0.570 (706) | – | – |
| … A: in COCONUT or a biological source | 2. no public spectrum | 0.541 (706) | – | – |
| … A: in COCONUT or a biological source | 3. with public spectra | 0.839 (654) | – | – |
| … B: in PubChem only | 1. library off | 0.006 (242) | – | – |
| … B: in PubChem only | 2. no public spectrum | 0.006 (242) | – | – |
| … B: in PubChem only | 3. with public spectra | 0.735 (164) | – | – |
| tier 1, GNPS uploads in no database | 1. library off | 0.000 (1,010) | – | – |
| tier 1, GNPS uploads in no database | 2. no public spectrum | 0.000 (1,010) | – | – |
| tier 1, GNPS uploads in no database | 3. with public spectra | 0.000 (5) | – | – |
| **tier 1, all** | 1. library off | 0.229 (2,042) | 0.672 (13) | 0.769 (91) |
| **tier 1, all** | 2. no public spectrum | 0.215 (2,042) | 0.672 (13) | 0.608 (91) |
| **tier 1, all** | 3. with public spectra | 0.819 (907) | 0.762 (13) | 0.843 (91) |
| **tier 2, all** | 1. library off | 0.426 (1,346) | 0.381 (368) | 0.451 (1,458) |
| **tier 2, all** | 2. no public spectrum | 0.403 (1,346) | 0.350 (368) | 0.426 (1,458) |
| **tier 2, all** | 3. with public spectra | 0.812 (1,329) | 0.628 (364) | 0.906 (1,455) |

## The runs

| tier | run | q | library | hide file | candidates | cosines | promoted | seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tier 1 | nolib | 0.333 | no | none | 8,672,822 | 0 | 0 | 7.3 |
| tier 1 | nolib_q15 | 0.150 | no | none | 8,672,822 | 0 | 0 | 6.5 |
| tier 1 | nolib_q50 | 0.500 | no | none | 8,672,822 | 0 | 0 | 7.8 |
| tier 1 | hide_answer | 0.333 | yes | 58,433 rows | 8,672,822 | 402,434 | 807 | 9.0 |
| tier 1 | hide_queries | 0.333 | yes | 5,238 rows | 8,672,822 | 491,948 | 1,519 | 7.3 |
| tier 1 | t1_nolib | 0.333 | no | none | 8,672,822 | 0 | 0 | 10.8 |
| tier 1 | t1_hide_answer | 0.333 | yes | 58,433 rows | 8,672,822 | 402,434 | 807 | 11.6 |
| tier 1 | t1_hide_queries | 0.333 | yes | 5,238 rows | 8,672,822 | 491,948 | 1,519 | 11.7 |
| tier 2 | nolib | 0.333 | no | none | 16,534,718 | 0 | 0 | 12.7 |
| tier 2 | nolib_q15 | 0.150 | no | none | 16,534,718 | 0 | 0 | 14.9 |
| tier 2 | nolib_q50 | 0.500 | no | none | 16,534,718 | 0 | 0 | 14.2 |
| tier 2 | hide_answer | 0.333 | yes | 107,718 rows | 16,534,718 | 1,678,457 | 1,405 | 16.8 |
| tier 2 | hide_queries | 0.333 | yes | 19,834 rows | 16,534,718 | 1,928,430 | 3,907 | 14.8 |
| tier 2 | t1_nolib | 0.333 | no | none | 16,534,718 | 0 | 0 | 20.0 |
| tier 2 | t1_hide_answer | 0.333 | yes | 107,718 rows | 16,534,718 | 1,678,457 | 1,405 | 21.6 |
| tier 2 | t1_hide_queries | 0.333 | yes | 19,834 rows | 16,534,718 | 1,928,430 | 3,907 | 21.0 |

## The weights (`fit.json`)

Fitted on 3,967 molecules (tier1 902, tier2 3,065: tier 2 and tier 1's GNPS uploads in a database whose answer is among their candidates), weighted to `coconut_no_library`; 5 cross-fitting folds.

| q | a (all) | lambda (all) | a over the folds | sd | lambda over the folds | sd |
|---|---:|---:|---:|---:|---:|---:|
| 0.150 | 3.716 | 0.0711 | 3.579 to 3.934 | 0.141 | 0.0665 to 0.0742 | 0.0033 |
| 0.333 | 3.891 | 0.0999 | 3.781 to 4.098 | 0.130 | 0.0955 to 0.1027 | 0.0030 |
| 0.500 | 4.113 | 0.1294 | 4.013 to 4.319 | 0.127 | 0.1252 to 0.1323 | 0.0028 |
