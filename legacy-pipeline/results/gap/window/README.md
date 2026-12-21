# Gap window: why refs-0 dev answers fall outside the mass window (6 November 2026)

**Question.** Are the mass-window misses on the dev molecules without other public reference spectra
(`refs == "0"`) a property of the method that the hidden test shares, or of these dev records? What would a 10 ppm
tier-B window, or a recentred one, recover and cost? A diagnosis: nothing fitted, no table rebuilt.

**Answer.** Neither a label problem nor a structure mismatch: no dev record is beyond 20 ppm, and no miss matches
under another adduct. The refs-0 records (all from the `gnps` slice, 78% of them with one spectrum) have noisy
precursor m/z: 24% of them are beyond 5 ppm and 12% beyond 10 ppm, against 2.3% and 0% on the Enveda slice. A 10 ppm
tier-B window reaches 7 of T-B's 17 absent answers for 1.66 times the tier-B rows; the other 10 are at 10 to 20 ppm.

**Method.** [`rankers/gap_window/window.py`](../../../rankers/gap_window/window.py); every number is in
[window.json](window.json). `ppm = (answer exact mass − method neutral mass) / method neutral mass × 1e6`, the method's
mass being the median over the molecule's spectra of `predict.search.neutral_mass(precursor, adduct)`
(`predict.merge.molecule_query`). All 2,146 tier-1 dev molecules (5,238 spectra, all timsTOF); final-slice rows are
never loaded. Intervals: 95% bootstrap over molecules, 2,000 resamples, seed 0. Check: `|ppm|` agrees with the
re-ranker table's `mass_error_ppm` on the answers' rows within 0.001 ppm for 1,951 of 1,953 molecules (largest
difference 0.04 ppm). T-A and T-B are the GLACIER-clean refs-0 would-be-A and would-be-B molecules of the anatomy.

## 1. The signed error per molecule

| group | n | median ppm | within 3 | within 5 | within 10 | after slice median: within 3 / 5 |
|---|---:|---|---:|---:|---:|---|
| slice `np` (Enveda) | 171 | −1.48 [−1.63, −1.25] | 0.866 | 0.977 [0.953, 0.994] | 1.000 | 0.942 / 0.994 |
| slice `tb` | 17 | −1.17 [−1.75, −0.34] | 0.941 | 1.000 | 1.000 | 1.000 / 1.000 |
| slice `gnps` | 1,958 | −1.25 [−1.33, −1.13] | 0.687 | 0.844 | 0.923 | 0.706 / 0.835 |
| `gnps`, refs ≥ 1 | 823 | −1.73 [−1.81, −1.63] | 0.814 | 0.960 [0.945, 0.973] | 0.984 | 0.917 / 0.959 |
| refs 0 (all `gnps`) | 1,135 | −0.34 [−0.52, −0.15] | 0.596 | 0.759 [0.735, 0.782] | 0.879 [0.860, 0.897] | 0.553 / 0.745 |
| refs 0, one spectrum | 889 | −0.42 | 0.549 | 0.721 | 0.854 | 0.510 / 0.704 |
| refs 0, two or more spectra | 246 | −0.23 | 0.764 | 0.898 | 0.972 | 0.711 / 0.894 |
| would-be A / B / 3 | 894 / 242 / 1,010 | −1.64 / −1.66 / −0.21 | 0.810 / 0.793 / 0.588 | 0.950 / 0.917 / 0.757 | 0.981 / 0.959 / 0.878 | |
| T-A | 51 | −1.36 [−1.93, −0.55] | 0.686 | 0.824 [0.726, 0.922] | 0.902 [0.804, 0.980] | 0.706 / 0.824 |
| T-B | 78 | −1.74 [−2.26, −0.69] | 0.628 | 0.744 [0.641, 0.833] | 0.872 [0.795, 0.949] | 0.577 / 0.756 |
| A, refs ≥ 1 (GLACIER-clean) | 328 | −1.71 | 0.835 | 0.982 | 0.997 | 0.948 / 0.982 |
| B, refs ≥ 1 (GLACIER-clean) | 152 | −1.63 | 0.868 | 1.000 | 1.000 | 0.980 / 1.000 |

- Every error is within 20 ppm (largest 19.87): cleaning drops records beyond 20 ppm (`clean/schema.py`,
  `PPM_LIMIT`), so a wrong adduct label or a mismatched structure cannot be in the benchmark. The refs-0 histogram is
  flat out to that limit (62 molecules at 15 to 20 ppm, 75 at 10 to 15, 136 at 5 to 10; `histogram_per_molecule`).
- **The Enveda slice is centred near −1.5 ppm here too**: per spectrum (799) the median is −1.56, 93.5% within ±3 ppm
  of the centre and 98.4% within ±5, as the public notebook reports. The offset depends on the mode: [M+H]+ −2.02
  (394 spectra), [M+Na]+ −1.82, [M-H]- −0.46 (189), [M+CH2O2-H]- −0.23 (`distribution_per_spectrum`).
- **The refs-0 records' precursors are noisy, shown without any answer**: among molecules with two or more spectra,
  the neutral mass differs between spectra of one molecule by more than 10 ppm in 17.5% of refs-0 molecules, against
  4.4% (`gnps`, refs ≥ 1) and 0.7% (Enveda); by more than 5 ppm in 39.8%, 9.0% and 8.8%
  (`within_molecule_spread_ppm`).

## 2. The misses (`answer_in_window` False; one row each in `misses`)

| set | n | inside 5 ppm | 5 to 10 ppm | 10 to 20 ppm | beyond 20 |
|---|---:|---:|---:|---:|---:|
| refs 0, T-A | 9 | 0 | 4 (all retrieved through tier A's 10 ppm window) | 5 (T-A's 5 absent answers) | 0 |
| refs 0, T-B | 20 | 0 | 10 (3 retrieved through the fill, 7 absent) | 10 (absent) | 0 |
| refs ≥ 1 (all would-be A) | 8 | 2 | 5 (all retrieved) | 1 (absent) | 0 |

25 of the 29 refs-0 misses have one query spectrum, 27 are [M+H]+ only, 24 are negative. No miss matches the answer
under another adduct within 10 ppm. The two refs ≥ 1 misses inside 5 ppm (0.7 and 1.2 ppm) are not a mass matter
and were not diagnosed. 35 more would-be-A dev molecules outside the GLACIER-clean set are flagged (5 / 19 / 11).

## 3. The cost of a wider tier-B window (tier-B pool rows per molecule)

| window | sample of 200 (seed 0): median / mean / p90 | sum against 5 ppm | Enveda slice (171): median | T-B answers inside (of 78) | Enveda answers inside (of 171) |
|---|---|---:|---:|---:|---:|
| ±5 ppm (the method) | 1,310 / 2,935 / 8,025 | 1 | 3,217 | 58 | 167 |
| ±10 ppm | 2,827 / 4,875 / 11,991 | 1.66 | 5,604 | 68 | 171 |
| ±5 ppm about the slice median | 1,354 / 2,874 / 7,710 | 0.98 | 2,968 | 59 | 170 |
| ±3 ppm about the slice median | 752 / 2,027 / 4,558 | 0.69 | 1,622 | 45 | 161 |

Over all 1,136 would-be A/B dev molecules the 10 ppm sum is 1.62 times the 5 ppm sum. Tier A at 10 ppm holds a
median of 45 rows in the sample.

## 4. The champion's refs-0 reading by error (its recorded per-molecule reciprocal ranks)

| population | all | within 5 ppm | 5 to 10 ppm | beyond 10 ppm | without the records beyond 10 ppm |
|---|---|---|---|---|---|
| T-A | 0.642 [0.529, 0.756], n 51 | 0.761 [0.648, 0.862], n 42 | 0.198, n 4 | 0, n 5 | 0.712 [0.608, 0.816], n 46 |
| T-B kept | 0.404 [0.312, 0.497], n 78 | 0.517 [0.409, 0.622], n 58 | 0.157, n 10 | 0, n 10 | 0.464 [0.371, 0.567], n 68 |
| T-B resampled | 0.382 [0.291, 0.472], n 78 | 0.486 [0.379, 0.598], n 58 | 0.159, n 10 | 0, n 10 | 0.438 [0.342, 0.541], n 68 |

With refs ≥ 1 the readings are 0.879 (A) and 0.668 / 0.645 (B), so the mass error explains roughly half of the refs-0
deficit (0.12 of 0.24 on T-A, 0.11 of 0.26 on T-B kept) and the rest remains inside the window. Board arithmetic with the brief's shares (`expected_board`): all
refs-0 records 0.418 (kept) / 0.415 (resampled); without the records beyond 10 ppm 0.447 / 0.443; with the Enveda
slice's share inside 5 ppm (0.977 times T-B's within-5 reading) 0.454 / 0.449.

## 5. Conclusion

- **Not artefacts of labels or structures.** None of the first-stage loss is a wrong adduct or a wrong structure.
  All of it is precursor noise in these records: on T-B 17 absent answers (0.218 of MRR), on T-A 5 (0.098).
- **What a window recovers on dev.** A 10 ppm tier-B window puts 7 of T-B's 17 absent answers inside the window, at
  most +0.090 of T-B's MRR (7/78, every one at rank 1) for 1.66 times the rows; 10 stay out. T-A's 5 are beyond tier
  A's 10 ppm already. Recentring at ±5 ppm adds 1 T-B answer and 3 Enveda answers for 0.98 times the rows; ±3 ppm
  recentred loses 13 T-B answers and 6 Enveda answers.
- **What the hidden test most likely shares.** The −1.5 ppm offset, yes. The wide tails, probably not: the test is
  about 1,500 curated timsTOF spectra of about 400 molecules (README), several spectra per molecule, and the Enveda
  slice measured on those instruments has 97.7% [95.3%, 99.4%] of answers within 5 ppm and all within 10. This is an
  inference from the slice, not a measurement of the test.
- **The refs-0 subset as the test-like reading** then understates the champion by the records no window reaches. The
  15 GLACIER-clean refs-0 molecules beyond 10 ppm (5 A, 10 B) are in `artefact_ids.glacier_clean_refs0_10_to_50ppm`
  (all 150 dev ones in `all_dev_10_to_50ppm`); without them the board arithmetic reads 0.44 to 0.45, not 0.415.

## Limits

- T-A and T-B are 51 and 78 molecules; the 5 to 10 ppm readings rest on 4 and 10.
- The cost is counted in pool rows. What a wider window does to S4's first 300 and to MRR was not measured (no table
  rebuilt). The earlier ranker-alone reading (`results/merge/tierb/README.md`, T5) had AB at 10 ppm at −0.016
  [−0.027, −0.005] on would-be B.
- The slice medians are estimated on the molecules the recentred windows are read on.
- The brief asked for a check against `features_t1_AB.parquet`'s `ppm`; that column is the table's window width
  (constant 5.0), so the check uses the re-ranker table's `mass_error_ppm`.
- Whether the test's class-2 precursors are as precise as the Enveda slice's cannot be checked from here, and the
  board cannot tell either: the difference is 0.03 to 0.04, its noise floor.

## Recommendation

**Drop the 10 ppm tier-B window; keep 5 ppm.** On Enveda-like records it can add at most 4 answers in 171 for 1.5 to
1.7 times the tier-B rows. A recentred ±5 ppm window (−1.5 ppm, or −2.0 positive and −0.5 negative) is free in rows
and worth 3 answers in 171: adopt it only when the window code is next touched; it is not a gap closer. **Read the
refs-0 subset both ways**, with and without the 15 listed molecules, and prefer the within-10-ppm reading as the
test-like one.
