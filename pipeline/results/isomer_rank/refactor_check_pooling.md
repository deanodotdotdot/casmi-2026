# The ranking stage: the check that nothing moved

2026-11-14. Written by [`scripts/refactor_check.py`](scripts/refactor_check.py) from [`refactor_check_pooling.json`](refactor_check_pooling.json).

**What is compared.** Two trees of the ranking stage after change A, both with today's names: the before tree's runs (`/home/dean/mass-spec-ranking-stage-decoupled/build/compare/new`, code 3303fc07f296055a87327e9e7de95146adf9fb93-dirty) and the after tree's (`/home/dean/mass-spec-ranking-stage-decoupled/build/cap/refactor_check`, code 8d703e932826e1348483197e9a3030a8b0b2c09f-dirty), run on the same candidates, spectra, hide files, reference spectra, cosine caches and GLACIER simulations. The tolerance, the user's of 14 November 2026: every score within 0.0001; two candidates swap places only when their old scores differ by less than 0.0001; the board-like MRR@25 (the twins hidden) of each dataset and set within 0.001, read only where the answers are read: not on CASMI 2017, CASMI 2022 transfer, whose runs are compared by the scores and the orders alone.

**The runs:** `formula_only_twins`, `ranker_twins`, `ranker_glacier_twins_run`, `ranker_fragments_analogues_twins_run`, `ranker_fragments_twins` on Enveda natural products, TIMS Bench plant standards, CASMI 2017, CASMI 2022 transfer.

**Result: 20 of 20 runs within the tolerance; 20 identical.**

| dataset | view | set of weights | library | cosines | molecules | molecules reordered | swaps outside the tolerance | answers moved | largest score difference | board-like MRR@25, before → after | within | cause |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| Enveda natural products | up_to_3_spectra | `formula-only` | twins | none | 171 | 0 | 0 | 0 | 0.0e+00 | 0.8317 → 0.8317 | yes | identical |
| Enveda natural products | up_to_3_spectra | `ranker-fragments-analogues` | twins | cache | 171 | 0 | 0 | 0 | 0.0e+00 | 0.8235 → 0.8235 | yes | identical |
| Enveda natural products | up_to_3_spectra | `ranker-fragments` | twins | cache | 171 | 0 | 0 | 0 | 0.0e+00 | 0.8049 → 0.8049 | yes | identical |
| Enveda natural products | up_to_3_spectra | `ranker-glacier` | twins | cache | 171 | 0 | 0 | 0 | 0.0e+00 | 0.8191 → 0.8191 | yes | identical |
| Enveda natural products | up_to_3_spectra | `ranker` | twins | cache | 171 | 0 | 0 | 0 | 0.0e+00 | 0.8036 → 0.8036 | yes | identical |
| TIMS Bench plant standards | up_to_3_spectra | `formula-only` | twins | none | 17 | 0 | 0 | 0 | 0.0e+00 | 0.9118 → 0.9118 | yes | identical |
| TIMS Bench plant standards | up_to_3_spectra | `ranker-fragments-analogues` | twins | cache | 17 | 0 | 0 | 0 | 0.0e+00 | 0.8824 → 0.8824 | yes | identical |
| TIMS Bench plant standards | up_to_3_spectra | `ranker-fragments` | twins | cache | 17 | 0 | 0 | 0 | 0.0e+00 | 0.8824 → 0.8824 | yes | identical |
| TIMS Bench plant standards | up_to_3_spectra | `ranker-glacier` | twins | cache | 17 | 0 | 0 | 0 | 0.0e+00 | 0.8824 → 0.8824 | yes | identical |
| TIMS Bench plant standards | up_to_3_spectra | `ranker` | twins | cache | 17 | 0 | 0 | 0 | 0.0e+00 | 0.8824 → 0.8824 | yes | identical |
| CASMI 2017 | up_to_3_spectra | `formula-only` | twins | none | 163 | 0 | 0 | not read | 0.0e+00 | - | yes | identical |
| CASMI 2017 | up_to_3_spectra | `ranker-fragments-analogues` | twins | cache | 163 | 0 | 0 | not read | 0.0e+00 | - | yes | identical |
| CASMI 2017 | up_to_3_spectra | `ranker-fragments` | twins | cache | 163 | 0 | 0 | not read | 0.0e+00 | - | yes | identical |
| CASMI 2017 | up_to_3_spectra | `ranker-glacier` | twins | cache | 163 | 0 | 0 | not read | 0.0e+00 | - | yes | identical |
| CASMI 2017 | up_to_3_spectra | `ranker` | twins | cache | 163 | 0 | 0 | not read | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_3_spectra | `formula-only` | twins | none | 467 | 0 | 0 | not read | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_3_spectra | `ranker-fragments-analogues` | twins | cache | 467 | 0 | 0 | not read | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_3_spectra | `ranker-fragments` | twins | cache | 467 | 0 | 0 | not read | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_3_spectra | `ranker-glacier` | twins | cache | 467 | 0 | 0 | not read | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_3_spectra | `ranker` | twins | cache | 467 | 0 | 0 | not read | 0.0e+00 | - | yes | identical |

**The molecules whose answer moved** on Enveda natural products, TIMS Bench plant standards (every run): none.

The score columns compared: `score`, `prior`, `formula`, `spectral`, `fragment`, `analogue`, `simulated`, `library_cosine`, over the candidates both runs kept (joined by molecule and key). "Computed" cosines (every run of the one- and eight-spectrum views, and the runs so marked) come from the checkpoint; the other runs read them from the cosine caches of the three-spectrum view.


Run on 14 November 2026 for the cap on the pooled cosine ([pooling_cap.md](pooling_cap.md)): the stage of the code with the pooling named (a frozen copy of its source) against the runs of the code before it in build/compare/new, on the four small datasets, every shipped set with the ranker's cosine and formula-only. The answers of CASMI 2017 and CASMI 2022 transfer were not read.
