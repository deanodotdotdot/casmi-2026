# The ranking stage in four steps: the check that nothing moved

2026-11-14. Written by [`scripts/refactor_check.py`](scripts/refactor_check.py) from [`refactor_check.json`](refactor_check.json).

**What is compared.** The ranking stage of commit `3303fc0` (sets of weights named by tier) and the stage after change A (the shortlist, the scorers, the prior and one combiner under named sets of weights: [the design](../../docs/ranking-stage-decoupled.md), section 6), run on the same candidates, spectra, hide files, reference spectra, cosine caches and GLACIER simulations. The tolerance, the user's of 14 November 2026: every score within 0.0001; two candidates swap places only when their old scores differ by less than 0.0001; the board-like MRR@25 (the twins hidden) of each dataset and set within 0.001.

**The matrix: full.** Every set of weights under every library condition (`--matrix full`): the five sets with the library off, with the twins hidden and with no reference spectrum (the readings' runs of pipeline_readings.py and the script's own), with the cosines read from the caches and, on the four small datasets, computed again; and the readings of the one- and eight-spectrum views.

**Result: 136 of 136 runs within the tolerance; 136 identical.**

| dataset | view | set of weights | library | cosines | molecules | molecules reordered | swaps outside the tolerance | answers moved | largest score difference | board-like MRR@25, before → after | within | cause |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| Enveda natural products | up_to_3_spectra | `formula-only` | nolib | none | 171 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Enveda natural products | up_to_3_spectra | `formula-only` | noref | none | 171 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Enveda natural products | up_to_3_spectra | `formula-only` | twins | none | 171 | 0 | 0 | 0 | 0.0e+00 | 0.8317 → 0.8317 | yes | identical |
| Enveda natural products | up_to_3_spectra | `ranker-glacier` | nolib | cache | 171 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Enveda natural products | up_to_3_spectra | `ranker-glacier` | nolib | computed | 171 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Enveda natural products | up_to_3_spectra | `ranker-glacier` | noref | cache | 171 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Enveda natural products | up_to_3_spectra | `ranker-glacier` | twins | cache | 171 | 0 | 0 | 0 | 0.0e+00 | 0.8191 → 0.8191 | yes | identical |
| Enveda natural products | up_to_3_spectra | `ranker` | nolib | cache | 171 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Enveda natural products | up_to_3_spectra | `ranker` | nolib | computed | 171 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Enveda natural products | up_to_3_spectra | `ranker` | noref | cache | 171 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Enveda natural products | up_to_3_spectra | `ranker` | twins | cache | 171 | 0 | 0 | 0 | 0.0e+00 | 0.8036 → 0.8036 | yes | identical |
| Enveda natural products | up_to_3_spectra | `ranker-fragments` | nolib | cache | 171 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Enveda natural products | up_to_3_spectra | `ranker-fragments` | nolib | computed | 171 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Enveda natural products | up_to_3_spectra | `ranker-fragments` | noref | cache | 171 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Enveda natural products | up_to_3_spectra | `ranker-fragments` | twins | cache | 171 | 0 | 0 | 0 | 0.0e+00 | 0.8049 → 0.8049 | yes | identical |
| Enveda natural products | up_to_3_spectra | `ranker-fragments-analogues` | nolib | cache | 171 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Enveda natural products | up_to_3_spectra | `ranker-fragments-analogues` | nolib | computed | 171 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Enveda natural products | up_to_3_spectra | `ranker-fragments-analogues` | noref | cache | 171 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Enveda natural products | up_to_3_spectra | `ranker-fragments-analogues` | twins | cache | 171 | 0 | 0 | 0 | 0.0e+00 | 0.8235 → 0.8235 | yes | identical |
| Enveda natural products | up_to_1_spectrum | `formula-only` | nolib | none | 170 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Enveda natural products | up_to_1_spectrum | `formula-only` | noref | none | 170 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Enveda natural products | up_to_1_spectrum | `formula-only` | twins | none | 170 | 0 | 0 | 0 | 0.0e+00 | 0.8923 → 0.8923 | yes | identical |
| Enveda natural products | up_to_1_spectrum | `ranker-glacier` | nolib | computed | 170 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Enveda natural products | up_to_1_spectrum | `ranker-fragments-analogues` | nolib | computed | 170 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Enveda natural products | up_to_8_spectra | `formula-only` | nolib | none | 171 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Enveda natural products | up_to_8_spectra | `formula-only` | noref | none | 171 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Enveda natural products | up_to_8_spectra | `formula-only` | twins | none | 171 | 0 | 0 | 0 | 0.0e+00 | 0.8393 → 0.8393 | yes | identical |
| Enveda natural products | up_to_8_spectra | `ranker-glacier` | nolib | computed | 171 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Enveda natural products | up_to_8_spectra | `ranker-fragments-analogues` | nolib | computed | 171 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| TIMS Bench plant standards | up_to_3_spectra | `formula-only` | nolib | none | 17 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| TIMS Bench plant standards | up_to_3_spectra | `formula-only` | noref | none | 17 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| TIMS Bench plant standards | up_to_3_spectra | `formula-only` | twins | none | 17 | 0 | 0 | 0 | 0.0e+00 | 0.9118 → 0.9118 | yes | identical |
| TIMS Bench plant standards | up_to_3_spectra | `ranker-glacier` | nolib | cache | 17 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| TIMS Bench plant standards | up_to_3_spectra | `ranker-glacier` | nolib | computed | 17 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| TIMS Bench plant standards | up_to_3_spectra | `ranker-glacier` | noref | cache | 17 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| TIMS Bench plant standards | up_to_3_spectra | `ranker-glacier` | twins | cache | 17 | 0 | 0 | 0 | 0.0e+00 | 0.8824 → 0.8824 | yes | identical |
| TIMS Bench plant standards | up_to_3_spectra | `ranker` | nolib | cache | 17 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| TIMS Bench plant standards | up_to_3_spectra | `ranker` | nolib | computed | 17 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| TIMS Bench plant standards | up_to_3_spectra | `ranker` | noref | cache | 17 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| TIMS Bench plant standards | up_to_3_spectra | `ranker` | twins | cache | 17 | 0 | 0 | 0 | 0.0e+00 | 0.8824 → 0.8824 | yes | identical |
| TIMS Bench plant standards | up_to_3_spectra | `ranker-fragments` | nolib | cache | 17 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| TIMS Bench plant standards | up_to_3_spectra | `ranker-fragments` | nolib | computed | 17 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| TIMS Bench plant standards | up_to_3_spectra | `ranker-fragments` | noref | cache | 17 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| TIMS Bench plant standards | up_to_3_spectra | `ranker-fragments` | twins | cache | 17 | 0 | 0 | 0 | 0.0e+00 | 0.8824 → 0.8824 | yes | identical |
| TIMS Bench plant standards | up_to_3_spectra | `ranker-fragments-analogues` | nolib | cache | 17 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| TIMS Bench plant standards | up_to_3_spectra | `ranker-fragments-analogues` | nolib | computed | 17 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| TIMS Bench plant standards | up_to_3_spectra | `ranker-fragments-analogues` | noref | cache | 17 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| TIMS Bench plant standards | up_to_3_spectra | `ranker-fragments-analogues` | twins | cache | 17 | 0 | 0 | 0 | 0.0e+00 | 0.8824 → 0.8824 | yes | identical |
| CASMI 2017 | up_to_3_spectra | `formula-only` | nolib | none | 163 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2017 | up_to_3_spectra | `formula-only` | noref | none | 163 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2017 | up_to_3_spectra | `formula-only` | twins | none | 163 | 0 | 0 | 0 | 0.0e+00 | 0.6174 → 0.6174 | yes | identical |
| CASMI 2017 | up_to_3_spectra | `ranker-glacier` | nolib | cache | 163 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2017 | up_to_3_spectra | `ranker-glacier` | nolib | computed | 163 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2017 | up_to_3_spectra | `ranker-glacier` | noref | cache | 163 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2017 | up_to_3_spectra | `ranker-glacier` | twins | cache | 163 | 0 | 0 | 0 | 0.0e+00 | 0.6929 → 0.6929 | yes | identical |
| CASMI 2017 | up_to_3_spectra | `ranker` | nolib | cache | 163 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2017 | up_to_3_spectra | `ranker` | nolib | computed | 163 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2017 | up_to_3_spectra | `ranker` | noref | cache | 163 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2017 | up_to_3_spectra | `ranker` | twins | cache | 163 | 0 | 0 | 0 | 0.0e+00 | 0.6567 → 0.6567 | yes | identical |
| CASMI 2017 | up_to_3_spectra | `ranker-fragments` | nolib | cache | 163 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2017 | up_to_3_spectra | `ranker-fragments` | nolib | computed | 163 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2017 | up_to_3_spectra | `ranker-fragments` | noref | cache | 163 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2017 | up_to_3_spectra | `ranker-fragments` | twins | cache | 163 | 0 | 0 | 0 | 0.0e+00 | 0.6588 → 0.6588 | yes | identical |
| CASMI 2017 | up_to_3_spectra | `ranker-fragments-analogues` | nolib | cache | 163 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2017 | up_to_3_spectra | `ranker-fragments-analogues` | nolib | computed | 163 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2017 | up_to_3_spectra | `ranker-fragments-analogues` | noref | cache | 163 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2017 | up_to_3_spectra | `ranker-fragments-analogues` | twins | cache | 163 | 0 | 0 | 0 | 0.0e+00 | 0.7022 → 0.7022 | yes | identical |
| CASMI 2017 | up_to_1_spectrum | `formula-only` | nolib | none | 163 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2017 | up_to_1_spectrum | `formula-only` | noref | none | 163 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2017 | up_to_1_spectrum | `formula-only` | twins | none | 163 | 0 | 0 | 0 | 0.0e+00 | 0.6122 → 0.6122 | yes | identical |
| CASMI 2017 | up_to_1_spectrum | `ranker-glacier` | nolib | computed | 163 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2017 | up_to_1_spectrum | `ranker-fragments-analogues` | nolib | computed | 163 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2017 | up_to_8_spectra | `formula-only` | nolib | none | 163 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2017 | up_to_8_spectra | `formula-only` | noref | none | 163 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2017 | up_to_8_spectra | `formula-only` | twins | none | 163 | 0 | 0 | 0 | 0.0e+00 | 0.6174 → 0.6174 | yes | identical |
| CASMI 2017 | up_to_8_spectra | `ranker-glacier` | nolib | computed | 163 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2017 | up_to_8_spectra | `ranker-fragments-analogues` | nolib | computed | 163 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_3_spectra | `formula-only` | nolib | none | 467 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_3_spectra | `formula-only` | noref | none | 467 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_3_spectra | `formula-only` | twins | none | 467 | 0 | 0 | 0 | 0.0e+00 | 0.2334 → 0.2334 | yes | identical |
| CASMI 2022 transfer | up_to_3_spectra | `ranker-glacier` | nolib | cache | 467 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_3_spectra | `ranker-glacier` | nolib | computed | 467 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_3_spectra | `ranker-glacier` | noref | cache | 467 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_3_spectra | `ranker-glacier` | twins | cache | 467 | 0 | 0 | 0 | 0.0e+00 | 0.3810 → 0.3810 | yes | identical |
| CASMI 2022 transfer | up_to_3_spectra | `ranker` | nolib | cache | 467 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_3_spectra | `ranker` | nolib | computed | 467 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_3_spectra | `ranker` | noref | cache | 467 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_3_spectra | `ranker` | twins | cache | 467 | 0 | 0 | 0 | 0.0e+00 | 0.3428 → 0.3428 | yes | identical |
| CASMI 2022 transfer | up_to_3_spectra | `ranker-fragments` | nolib | cache | 467 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_3_spectra | `ranker-fragments` | nolib | computed | 467 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_3_spectra | `ranker-fragments` | noref | cache | 467 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_3_spectra | `ranker-fragments` | twins | cache | 467 | 0 | 0 | 0 | 0.0e+00 | 0.3675 → 0.3675 | yes | identical |
| CASMI 2022 transfer | up_to_3_spectra | `ranker-fragments-analogues` | nolib | cache | 467 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_3_spectra | `ranker-fragments-analogues` | nolib | computed | 467 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_3_spectra | `ranker-fragments-analogues` | noref | cache | 467 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_3_spectra | `ranker-fragments-analogues` | twins | cache | 467 | 0 | 0 | 0 | 0.0e+00 | 0.3946 → 0.3946 | yes | identical |
| CASMI 2022 transfer | up_to_1_spectrum | `formula-only` | nolib | none | 465 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_1_spectrum | `formula-only` | noref | none | 465 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_1_spectrum | `formula-only` | twins | none | 465 | 0 | 0 | 0 | 0.0e+00 | 0.2249 → 0.2249 | yes | identical |
| CASMI 2022 transfer | up_to_1_spectrum | `ranker-glacier` | nolib | computed | 465 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_1_spectrum | `ranker-fragments-analogues` | nolib | computed | 465 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_8_spectra | `formula-only` | nolib | none | 467 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_8_spectra | `formula-only` | noref | none | 467 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_8_spectra | `formula-only` | twins | none | 467 | 0 | 0 | 0 | 0.0e+00 | 0.2324 → 0.2324 | yes | identical |
| CASMI 2022 transfer | up_to_8_spectra | `ranker-glacier` | nolib | computed | 467 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| CASMI 2022 transfer | up_to_8_spectra | `ranker-fragments-analogues` | nolib | computed | 467 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Public natural products | up_to_3_spectra | `formula-only` | nolib | none | 3,331 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Public natural products | up_to_3_spectra | `formula-only` | noref | none | 3,331 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Public natural products | up_to_3_spectra | `formula-only` | twins | none | 3,331 | 0 | 0 | 0 | 0.0e+00 | 0.5171 → 0.5171 | yes | identical |
| Public natural products | up_to_3_spectra | `ranker-glacier` | nolib | cache | 3,331 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Public natural products | up_to_3_spectra | `ranker-glacier` | noref | cache | 3,331 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Public natural products | up_to_3_spectra | `ranker-glacier` | twins | cache | 3,331 | 0 | 0 | 0 | 0.0e+00 | 0.6889 → 0.6889 | yes | identical |
| Public natural products | up_to_3_spectra | `ranker` | nolib | cache | 3,331 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Public natural products | up_to_3_spectra | `ranker` | noref | cache | 3,331 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Public natural products | up_to_3_spectra | `ranker` | twins | cache | 3,331 | 0 | 0 | 0 | 0.0e+00 | 0.6812 → 0.6812 | yes | identical |
| Public natural products | up_to_3_spectra | `ranker-fragments` | nolib | cache | 3,331 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Public natural products | up_to_3_spectra | `ranker-fragments` | noref | cache | 3,331 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Public natural products | up_to_3_spectra | `ranker-fragments` | twins | cache | 3,331 | 0 | 0 | 0 | 0.0e+00 | 0.6871 → 0.6871 | yes | identical |
| Public natural products | up_to_3_spectra | `ranker-fragments-analogues` | nolib | cache | 3,331 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Public natural products | up_to_3_spectra | `ranker-fragments-analogues` | noref | cache | 3,331 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| Public natural products | up_to_3_spectra | `ranker-fragments-analogues` | twins | cache | 3,331 | 0 | 0 | 0 | 0.0e+00 | 0.7063 → 0.7063 | yes | identical |
| GNPS timsTOF stress | up_to_3_spectra | `formula-only` | nolib | none | 8,020 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| GNPS timsTOF stress | up_to_3_spectra | `formula-only` | noref | none | 8,020 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| GNPS timsTOF stress | up_to_3_spectra | `formula-only` | twins | none | 8,020 | 0 | 0 | 0 | 0.0e+00 | 0.5876 → 0.5876 | yes | identical |
| GNPS timsTOF stress | up_to_3_spectra | `ranker-glacier` | nolib | cache | 8,020 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| GNPS timsTOF stress | up_to_3_spectra | `ranker-glacier` | noref | cache | 8,020 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| GNPS timsTOF stress | up_to_3_spectra | `ranker-glacier` | twins | cache | 8,020 | 0 | 0 | 0 | 0.0e+00 | 0.6593 → 0.6593 | yes | identical |
| GNPS timsTOF stress | up_to_3_spectra | `ranker` | nolib | cache | 8,020 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| GNPS timsTOF stress | up_to_3_spectra | `ranker` | noref | cache | 8,020 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| GNPS timsTOF stress | up_to_3_spectra | `ranker` | twins | cache | 8,020 | 0 | 0 | 0 | 0.0e+00 | 0.6494 → 0.6494 | yes | identical |
| GNPS timsTOF stress | up_to_3_spectra | `ranker-fragments` | nolib | cache | 8,020 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| GNPS timsTOF stress | up_to_3_spectra | `ranker-fragments` | noref | cache | 8,020 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| GNPS timsTOF stress | up_to_3_spectra | `ranker-fragments` | twins | cache | 8,020 | 0 | 0 | 0 | 0.0e+00 | 0.6541 → 0.6541 | yes | identical |
| GNPS timsTOF stress | up_to_3_spectra | `ranker-fragments-analogues` | nolib | cache | 8,020 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| GNPS timsTOF stress | up_to_3_spectra | `ranker-fragments-analogues` | noref | cache | 8,020 | 0 | 0 | 0 | 0.0e+00 | - | yes | identical |
| GNPS timsTOF stress | up_to_3_spectra | `ranker-fragments-analogues` | twins | cache | 8,020 | 0 | 0 | 0 | 0.0e+00 | 0.6615 → 0.6615 | yes | identical |

**The molecules whose answer moved** on Enveda natural products, CASMI 2017, TIMS Bench plant standards (every run): none.

The score columns compared: `score`, `prior`, `formula`, `spectral`, `fragment`, `analogue`, `simulated`, `library_cosine`, over the candidates both runs kept (joined by molecule and key). "Computed" cosines (every run of the one- and eight-spectrum views, and the runs so marked) come from the checkpoint; the other runs read them from the cosine caches of the three-spectrum view.

## How it was run

Both trees hold the same candidates (the isomer stage run once by the old code, `pipeline_readings.py --reuse` of this box's `build/evaluation_runs`, and copied) and the same hide files; both read the same reference spectra, cosine caches, structure table, GLACIER stores and one shared GLACIER cache (the old runs simulated what no store held, the new runs read it), with the same process and thread counts. The old tree's runs carry the old code's names (`t0`, `t1`, `t1plain` for the ranker without GLACIER's term, `t2`, `t3`); the record maps them.

```sh
# the candidates: the old code's readings tree (a checkout at 3303fc0; --reuse runs only the isomer stage and the ranking), its
# formula_to_isomer and hide files copied into TREE_NEW; with --matrix full the new code's readings over the same tree as well
(cd OLD && python -I -B pipeline/results/evaluation/scripts/pipeline_readings.py --out TREE_OLD --reuse RUNS --cosines CACHES ... --processes 16)
python -I pipeline/results/evaluation/scripts/pipeline_readings.py --out TREE_NEW --reuse RUNS --cosines CACHES ... --processes 16
python -I pipeline/results/isomer_rank/scripts/refactor_check.py run --matrix full --code OLD --old-code --tree TREE_OLD ... --processes 12
python -I pipeline/results/isomer_rank/scripts/refactor_check.py run --matrix full --code . --tree TREE_NEW ... --processes 12
python -I pipeline/results/isomer_rank/scripts/refactor_check.py compare --matrix full --old TREE_OLD --new TREE_NEW --evaluation E
```

**Time, as run on 14 November 2026** (this box, 32 CPUs shared). The full matrix: the old code's side took 84 minutes of wall clock (03:22 to 04:46: the readings on 16 processes, the other configurations on 12 and the submissions below on 8, at once; its runs simulated with GLACIER the structures no store held, into the shared cache), the new code's side 57 minutes (04:56 to 05:53, the same three at once, every simulation read from that cache), and the comparison 79 s. The ranking stage's own time over the 136 runs of a side: 6,956 s (old) and 5,500 s (new). The small default matrix is 920 s (old) and 796 s (new) of the stage's time on the six datasets, of which 109 s and 88 s on the four small ones: about 15 minutes a side with each run's start-up, 2 minutes on the four small datasets, and its comparison 20 s. **Beside it:** `pipeline/submission.py` on the public test file (400 molecules) writes the same `submission.csv`, byte for byte, under both codes for `ranker-glacier` and for `ranker-fragments-analogues` (400 of 400 molecules with the same first guess, the same 25 guesses and the same order; every score the same); and the evidence fit (`fit.py`'s `evidence_table` and `fit_evidence`) run on the new code's runs of the set `ranker` gives the shipped f, l and an of both fragment sets, over the same 955 comparison sets.
