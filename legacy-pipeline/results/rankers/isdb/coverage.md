# ISDB coverage and the membership trap (2026-11-04, `rankers/isdb/coverage.py`, commit df2baf0)

## The pool

| | rows | with an ISDB prediction | share |
|---|---|---|---|
| tier A (by the metric key of the row's SMILES) | 1,140,414 | 150,117 (positive 148,860, negative 148,543) | 13.16% |
| tier B (by the pool key) | 91,863,037 | 44 | 0.0000% |

Of the index's 148,891 metric keys, 148,719 are a tier-A row's, 15 only a tier-B row's (by key) and 157 in no pool row by key.

## The answers

| set | group | n | positive | negative | either | share | on a tier-A row |
|---|---|---|---|---|---|---|---|
| tier 1 dev (final slice excluded) | all | 2146 | 258 | 309 | 309 | 14.4% | 309 |
| tier 1 dev (final slice excluded) | 3 | 1010 | 0 | 0 | 0 | 0.0% | 0 |
| tier 1 dev (final slice excluded) | A | 894 | 257 | 308 | 308 | 34.4% | 308 |
| tier 1 dev (final slice excluded) | B | 242 | 1 | 1 | 1 | 0.4% | 1 |
| tier 1 dev by slice | gnps | 1958 | 121 | 153 | 153 | 7.8% | 153 |
| tier 1 dev by slice | np | 171 | 120 | 139 | 139 | 81.3% | 139 |
| tier 1 dev by slice | tb | 17 | 17 | 17 | 17 | 100.0% | 17 |
| tier 2 | all | 3172 | 1342 | 1426 | 1439 | 45.4% | 1439 |
| tier 2 | A | 3172 | 1342 | 1426 | 1439 | 45.4% | 1439 |
| CASMI 2022 new molecules | all | 392 | 134 | 135 | 135 | 34.4% | 135 |
| CASMI 2022 new molecules | 3 | 8 | 0 | 0 | 0 | 0.0% | 0 |
| CASMI 2022 new molecules | A | 202 | 134 | 135 | 135 | 66.8% | 135 |
| CASMI 2022 new molecules | B | 182 | 0 | 0 | 0 | 0.0% | 0 |
| CASMI 2022 new by collection | Analyticon | 363 | 134 | 135 | 135 | 37.2% | 135 |
| CASMI 2022 new by collection | Emolcules | 29 | 0 | 0 | 0 | 0.0% | 0 |
| CASMI 2022 in the cleaned table | all | 105 | 44 | 44 | 45 | 42.9% | 45 |
| CASMI 2022 in the cleaned table | A | 105 | 44 | 44 | 45 | 42.9% | 45 |

## The membership trap: AUC of "has an ISDB prediction" for "is the answer"

| table | has | condition | rows | answer rows with | decoy rows with | AUC, rows | AUC, tier-A rows | tier-A answer / decoy rows with | mean within-list AUC (lists) |
|---|---|---|---|---|---|---|---|---|---|
| `rerank_t2_top300.parquet` | key in the tier-A map (membership, the tier ignored) | class2 | 927,982 | 0.4284 | 0.0809 | 0.6738 | 0.5421 | 0.4517 / 0.3674 | 0.6767 (3,063) |
| `rerank_t2_top300.parquet` | key in the tier-A map (membership, the tier ignored) | all | 4,639,949 | 0.4307 | 0.0809 | 0.6749 | 0.5432 | 0.4538 / 0.3674 | 0.6778 (15,471) |
| `rerank_t2_top300.parquet` | the scorer's rule (map and held as tier A) | class2 | 927,982 | 0.4284 | 0.0809 | 0.6738 | 0.5421 | 0.4517 / 0.3674 | 0.6767 (3,063) |
| `rerank_t2_top300.parquet` | the scorer's rule (map and held as tier A) | all | 4,639,949 | 0.4307 | 0.0809 | 0.6749 | 0.5432 | 0.4538 / 0.3674 | 0.6778 (15,471) |
| `rerank_t2_retier_resample_top300.parquet` | key in the tier-A map (membership, the tier ignored) | class2 | 901,835 | 0.407 | 0.0826 | 0.6622 | 0.8148 | 1.0 / 0.3704 | 0.6737 (2,706) |
| `rerank_t2_retier_resample_top300.parquet` | key in the tier-A map (membership, the tier ignored) | all | 901,835 | 0.407 | 0.0826 | 0.6622 | 0.8148 | 1.0 / 0.3704 | 0.6737 (2,706) |
| `rerank_t2_retier_resample_top300.parquet` | the scorer's rule (map and held as tier A) | class2 | 901,835 | 0.0041 | 0.0826 | 0.4608 | 0.8148 | 1.0 / 0.3704 | 0.4682 (2,706) |
| `rerank_t2_retier_resample_top300.parquet` | the scorer's rule (map and held as tier A) | all | 901,835 | 0.0041 | 0.0826 | 0.4608 | 0.8148 | 1.0 / 0.3704 | 0.4682 (2,706) |
| `rerank_t1_top300.parquet` tier 1 dev, would-be A (894) | the scorer's rule (map and held as tier A) | class2 | 265,916 | 0.3235 | 0.0508 | 0.6364 | 0.5186 | 0.3552 / 0.3181 | 0.6377 (869) |
| `rerank_t1_top300.parquet` tier 1 dev, would-be A (894) | the scorer's rule (map and held as tier A) | all | 1,329,588 | 0.3251 | 0.0508 | 0.6372 | 0.5194 | 0.3568 / 0.3181 | 0.6387 (4,370) |
| `rerank_t1_top300.parquet` tier 1 dev, would-be B (242) | the scorer's rule (map and held as tier A) | class2 | 71,230 | 0.0043 | 0.019 | 0.4926 | 0.4068 | 0.0043 / 0.1908 | 0.4916 (230) |
| `rerank_t1_top300.parquet` tier 1 dev, would-be B (242) | the scorer's rule (map and held as tier A) | all | 356,150 | 0.0043 | 0.019 | 0.4926 | 0.4067 | 0.0043 / 0.1908 | 0.4916 (1,158) |
| `rerank_t2_top300.parquet` | isdb_cos present in the score table | class2 | 927,982 | 0.4206 | 0.08 | 0.6703 | 0.54 | 0.4434 / 0.3633 | 0.673 (3,063) |
| `rerank_t2_top300.parquet` | isdb_cos present in the score table | all | 4,639,949 | 0.4217 | 0.08 | 0.6709 | 0.5405 | 0.4444 / 0.3633 | 0.6735 (15,471) |
| `rerank_t2_retier_resample_top300.parquet` | isdb_cos present in the score table | class2 | 901,835 | 0.0041 | 0.0817 | 0.4612 | 0.8169 | 1.0 / 0.3663 | 0.4685 (2,706) |
| `rerank_t2_retier_resample_top300.parquet` | isdb_cos present in the score table | all | 901,835 | 0.0041 | 0.0817 | 0.4612 | 0.8169 | 1.0 / 0.3663 | 0.4685 (2,706) |
