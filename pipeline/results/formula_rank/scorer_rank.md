# The spectrum scorer on the enumerated formulas (9 November 2026)

The question the formula stage left open ([design note](../../docs/per-query-formula-enumeration.md),
open questions): can MS/MS subformula explanation narrow the enumerated formula table, and by how much at a given
recall? This page measures the **existing** scorer, `legacy-pipeline/predict/formula.py` (legacy-pipeline/results/rankers/formula/README.md: the
`explained`, `precision` and `llr` scores of a formula's subformulae against the molecule's fragment peaks, frag2's
spectrum conventions, nothing retuned), on the tables `pipeline/formula/stage.py` wrote for the dev sets, against a
mass-only baseline (`abs_ppm`: the formula's distance from the consensus mass, the table's `ppm` column). Script:
[`scripts/scorer_rank.py`](scripts/scorer_rank.py) (`score`, then `read`); records: `scorer_rank_t{1,2}.json` (the
summaries quoted here) and `scorer_rank_t{1,2}.csv` (one row per molecule); the per-formula scores are in
`build/formula/scores/tier{1,2}/` on the remote box (not committed).

**What was scored.** Every molecule whose answer's formula is in the table (`../formula/recall_t*.csv`, `found`; tier 1 without the
final slice, which the stage output excludes). A molecule with at most 10,000 formulas is scored in full; a larger one on
its answer plus a uniform sample of 10,000 formulas, its counts scaled to the table (`sampled` in the CSV; the standard
error of a share from 10,000 draws is at most 0.5 percentage points). Ranks are 1 + the formulas scoring strictly
better; the **pessimistic** rank also counts the formulas tied with the answer. The scorer's own cost decided the
sampling (`cost_by_band`, the workers' CPU-seconds over the formulas they scored, with the subformula-space cache
limited to one entry so that 32 workers fit in memory): 0.4–0.5 ms per formula at 157–300 Da, 1.9 ms at 300–500,
8–13 ms at 500–700, 72–92 ms at 700–900 and 530–630 ms above 900 Da, where 14–24 % of the formulas exceed its
4-million-ion subformula space and get NaN. The 68 molecules above 900 Da cost 366,000 of the two runs' 539,000
CPU-seconds.

## Tier 1 (dev, without the final slice): 2,031 molecules, 1,345,926 of 15,754,759 formulas scored

41 molecules sampled; 11 molecules have no spectrum the scorer accepts (a multiply charged or multimer adduct) and are
NaN throughout; every answer with a usable spectrum received a score. 1,728 s wall on 32 processes, 55,154 CPU-seconds.

**Recall at k, pessimistic** (the share of the 2,020 molecules with a usable spectrum whose answer is within the first
k formulas; `rank.all.<score>.recall_at_k_pessimistic`):

| k | llr | precision | explained | abs_ppm (baseline) |
|---:|---:|---:|---:|---:|
| 1 | **38.7 %** | 9.2 % | 1.7 % | 5.2 % |
| 5 | **59.4 %** | 26.0 % | 5.9 % | 20.1 % |
| 10 | **65.0 %** | 43.0 % | 10.8 % | 31.7 % |
| 20 | **72.3 %** | 57.7 % | 20.4 % | 47.8 % |
| 50 | **80.5 %** | 74.9 % | 37.7 % | 69.3 % |
| 100 | **87.2 %** | 84.1 % | 54.8 % | 81.7 % |
| 200 | 91.6 % | 90.7 % | 69.1 % | 90.3 % |
| 500 | 94.8 % | 95.0 % | 85.0 % | **95.9 %** |
| 1000 | 96.7 % | 97.6 % | 93.0 % | 97.7 % |

**By band and slice, under `llr`** (`rank.by_band`, `rank.by_slice`, `rank.test_like`; the kept share is the share of
the molecule's table a cut exactly at the answer's score would keep):

| set | molecules | formulas per molecule, median / p90 | answer first, untied | within 10 | within 100 | kept share at the answer, median / p90 |
|---|---:|---|---:|---:|---:|---|
| 157–300 Da | 299 | 22 / 97 | 62 % | 88 % | 100 % | 9.1 % / 50.0 % |
| 300–500 Da | 1,194 | 141 / 812 | 39 % | 66 % | 90 % | 3.5 % / 31.1 % |
| 500–700 Da | 498 | 528 / 3,693 | 27 % | 54 % | 77 % | 1.9 % / 42.0 % |
| 700–900 Da | 24 | 43,427 / 239,467 | 0 % | 0 % | 0 % | 41.6 % / 70.8 % |
| 900–1,200 Da | 5 | 2,511,811 / 4,128,021 | 0 % | 0 % | 0 % | 62.6 % / 84.0 % |
| **test-like (`np` + `tb`)** | 188 | 100 / 6,716 | **62 %** | **79 %** | **91 %** | 2.5 % / 19.6 % |
| GNPS uploads | 1,832 | 159 / 1,178 | 36 % | 64 % | 87 % | 4.0 % / 38.6 % |

The mass-only baseline on the test-like slice: first 6 %, within 10 44 %, within 100 81 %.

**Hard cuts at a fixed recall** (`thresholds`; a formula the scorer cannot score is kept): keeping 99 % of the answers
by `llr` keeps 94.6 % of the table under a relative cut (score ≥ best − 2.79) and 95.9 % under an absolute one
(llr ≥ −0.46); by band, the median molecule keeps 21 of 22 formulas at 157–300 Da, 136 of 141 at 300–500 and 503 of 528
at 500–700. At 99.9 % recall the cuts keep 97–99 % of the table. `explained`'s cuts keep less (57–72 %) only because
they fall on the five molecules above 900 Da, where its ties are not a ranking.

## Tier 2: 3,142 molecules, 4,077,103 of 155,055,227 formulas scored

231 molecules sampled; 2 have no spectrum the scorer accepts; every answer with a usable spectrum received a score.
15,134 s wall on 32 processes (4.2 hours), 483,690 CPU-seconds, 466,000 of them on the 210 molecules above 700 Da. The
record's commit is stamped `23d5762-dirty`: the script and this page were uncommitted while it ran.

**Recall at k, pessimistic** (3,140 molecules with a usable spectrum):

| k | llr | precision | explained | abs_ppm (baseline) |
|---:|---:|---:|---:|---:|
| 1 | 39.4 % | 19.4 % | 3.9 % | **45.2 %** |
| 5 | 58.3 % | 39.2 % | 15.7 % | **66.5 %** |
| 10 | 65.7 % | 47.5 % | 23.3 % | **73.3 %** |
| 20 | 71.6 % | 56.7 % | 31.8 % | **79.0 %** |
| 50 | 78.9 % | 67.7 % | 45.4 % | **85.6 %** |
| 100 | 83.3 % | 75.2 % | 56.1 % | **88.5 %** |
| 200 | 87.6 % | 81.8 % | 66.9 % | **91.4 %** |
| 500 | 91.2 % | 88.5 % | 79.0 % | **93.9 %** |
| 1000 | 92.9 % | 92.1 % | 84.7 % | **95.1 %** |

**By band, under `llr`, with the mass-only baseline beside it** (`rank.by_band`):

| band | molecules | formulas per molecule, median / p90 | llr: answer first, untied | within 10 | within 100 | kept share at the answer, median / p90 | mass alone: first | within 10 |
|---|---:|---|---:|---:|---:|---|---:|---:|
| 157–300 Da | 1,099 | 23 / 106 | 64 % | 92 % | 99 % | 8.3 % / 47.4 % | 70 % | 93 % |
| 300–500 Da | 1,478 | 237 / 1,172 | 33 % | 63 % | 87 % | 3.3 % / 33.5 % | 41 % | 75 % |
| 500–700 Da | 353 | 2,151 / 9,318 | 12 % | 32 % | 64 % | 1.3 % / 47.5 % | 11 % | 44 % |
| 700–900 Da | 147 | 51,734 / 310,197 | 0 % | 1 % | 6 % | 36.0 % / 86.1 % | 0 % | 6 % |
| 900–1,200 Da | 63 | 1,015,835 / 5,108,209 | 0 % | 0 % | 0 % | 74.1 % / 91.5 % | 0 % | 0 % |
| all | 3,140 | 152 / 5,165 | 39 % | 66 % | 83 % | 5.3 % / 50.0 % | 45 % | 73 % |

**Why mass alone wins on tier 2 and loses on tier 1: the libraries wrote theoretical precursors.** The baseline ranks
formulas by their distance from the consensus mass, so it puts the answer first whenever the recorded precursor is
the answer's exact m/z. `precursor_accuracy` (the answer's distance from the consensus mass, and the answer's
pessimistic rank by mass alone and by `llr`, per query library with 20 or more molecules):

| tier 2 library | molecules | answer's \|ppm\|, median / p90 | within 0.5 ppm | mass alone: first / within 10 | llr: first / within 10 |
|---|---:|---|---:|---|---|
| pluskal_ms2 | 819 | 0.046 / 0.12 | 100 % | 51 % / 86 % | 38 % / 65 % |
| multims2 | 271 | 0.006 / 0.01 | 100 % | 92 % / 100 % | 27 % / 53 % |
| cembio_oxylipins | 26 | 0.057 / 0.10 | 100 % | 92 % / 100 % | 96 % / 96 % |
| massbank | 427 | 0.089 / 1.85 | 80 % | 57 % / 82 % | 49 % / 74 % |
| mona | 607 | 0.099 / 2.69 | 66 % | 42 % / 69 % | 49 % / 74 % |
| gnps | 481 | 0.740 / 2.51 | 35 % | 24 % / 63 % | 38 % / 69 % |
| gnps_reframe_orbitrap, positive | 67 | 0.703 / 1.64 | 40 % | 15 % / 58 % | 24 % / 49 % |
| gnps_reframe_orbitrap, negative | 22 | 0.650 / 1.86 | 32 % | 27 % / 59 % | 18 % / 64 % |
| riken | 333 | 2.069 / 10.56 | 29 % | 19 % / 39 % | 26 % / 49 % |
| gnps_library | 30 | 2.083 / 9.26 | 10 % | 3 % / 27 % | 20 % / 47 % |
| **tier 2, all** | 3,140 | 0.089 / 2.53 | 70 % | 45 % / 73 % | 39 % / 66 % |
| **tier 1, GNPS uploads** | 1,832 | 1.864 / 5.00 | 11 % | 5 % / 30 % | 36 % / 64 % |
| **tier 1, Enveda NP examples (`np`)** | 171 | 1.503 / 3.31 | 13 % | 5 % / 42 % | 60 % / 77 % |

Seventy percent of tier 2's answers lie within 0.5 ppm of their consensus mass (pluskal_ms2 and multims2, 1,090
molecules, write the computed m/z to the microdalton); the competition's own NP examples, measured on an instrument,
have a median error of 1.5 ppm and 13 % within 0.5 ppm, as the GNPS uploads of tier 1 do. On the tier-2 libraries
whose precursors are measured (riken, gnps_library, the GNPS slice) `llr` beats mass alone as it does on tier 1; on
the computed ones mass alone is unbeatable by construction. The hidden test's precursors are measured ([the stage's
results](../formula/README.md): the placeholder test and the Enveda library carry four decimals, a measured value's precision),
so tier 1's test-like slice is the reading to trust for the baseline, and tier 2's mass-alone column is a property of
its libraries, not of the hidden test.

**Hard cuts at a fixed recall** (`thresholds`): keeping 99 % of the answers by `llr` keeps 96.1 % of the table under
a relative cut (score ≥ best − 2.50) and 97.4 % under an absolute one (llr ≥ −0.46); the median molecule keeps 21 of
23 formulas at 157–300 Da, 229 of 237 at 300–500 and 1,784 of 2,151 at 500–700. At 99.9 % recall the cuts keep 98.5 %
and 99.8 %.

**Saturation** (`llr_saturation_by_band`): the share of scored formulas whose chance term is clipped is 0.1 % at
157–300 Da, 23 % at 300–500, 62 % at 500–700, 60 % at 700–900 and 70 % above 900; of the answers 0 %, 0.1 %, 4.8 %,
19.7 % and 27 %. The answer's median `llr` falls from 1.81 to 1.18, 0.67, 0.12 and −0.05 across the bands; above 900 Da
it ranks in the bottom quarter (median 883,878 of 1,015,835). `explained` puts the answer first for 30 % of the
molecules and first untied for 4 %.

## The peak-decomposition scorer (`pipeline/formula_rank/score.py`), 9 November 2026

The three changes the committed scorer's failure above 700 Da asked for, built as a new module next to the stage, now its own package
([`pipeline/formula_rank/README.md`](../../formula_rank/README.md), "What the scorer does"), with the
committed scorer's fragment rules and spectrum conventions kept: **the chance term per peak and never clipped** (q is the
share of the peak's Dalton the formula's ion windows cover, counting at least the ion a matched peak landed on; a hit under a formula that covers the Dalton is worth
nothing, a miss always costs log(1 − PI), so the score grows with what is explained), **the deviation of each match
scored** (normal with sigma a third of the tolerance under the true formula, uniform under chance), and **decomposition
of the observed peaks instead of enumeration of the subformula space** (the formula's (hetero vector, carbon) pairs,
each an arithmetic progression of ions in the hydrogen count, indexed by phase; `pipeline/tests/test_formula_rank.py` checks
the pairs stand for exactly the committed ion space). `llr_hits` is the repaired chance model alone, `llr` the repair
with the deviation term; `explained` is unchanged. PI = 0.6, sigma = tolerance ⁄ 3, 64 phase bins, 2 million pairs at
most (`record.scorer_parameters`); nothing tuned on any set. Same script, `--scorer peaks`; records
`scorer_rank_peaks_t{1,2}.json` and `.csv`. The chance term in these two sections is the module's default, the
formula's ion density over the peak's whole Dalton; the calibration further down finds that density miscalibrated
and the ion count within ±5 tolerances calibrated, but built in as an option (`window=5`; `--window 5`; records
`scorer_rank_peaks_w5_t{1,2}.*`) the window ranks the answer worse on both tiers, for the reason the last section
gives, and the default stayed. The readings below are the second run of both tiers: a review found that a
peak matched by an ion just across its Dalton's edge, in a formula with no ion inside that Dalton, got q = 10⁻⁹ and a
hit worth log(PI ⁄ 10⁻⁹) (it pushed six tier-2 answers down, one from first to second and one from second to
twelfth); the matched ion now counts, which changed the scores of 85 tier-1 and 68 tier-2 formulas and no tier-1 rank.

### Tier 1: the same 2,031 molecules and 1,345,926 formulas

347 s wall on 32 processes, 10,994 CPU-seconds (the committed scorer: 1,728 s and 55,154). No answer unscored; the
formulas the scorer cannot score fall from 24.2 % to 0.4 % above 900 Da (`nan_share_of_formulas_by_band`).

**Recall at k, pessimistic**, the committed `llr` beside the new scores (`rank.all`):

| k | committed llr | llr_hits (chance model repaired) | llr (with the deviation term) | abs_ppm (baseline) |
|---:|---:|---:|---:|---:|
| 1 | 38.7 % | 43.9 % | **44.6 %** | 5.2 % |
| 5 | 59.4 % | 64.9 % | **67.2 %** | 20.1 % |
| 10 | 65.0 % | 70.8 % | **74.4 %** | 31.7 % |
| 20 | 72.3 % | 77.2 % | **81.3 %** | 47.8 % |
| 50 | 80.5 % | 86.6 % | **87.1 %** | 69.3 % |
| 100 | 87.2 % | **91.8 %** | 91.7 % | 81.7 % |
| 200 | 91.6 % | 94.7 % | **94.8 %** | 90.3 % |
| 500 | 94.8 % | 97.7 % | **98.0 %** | 95.9 % |
| 1000 | 96.7 % | 99.1 % | **99.7 %** | 97.7 % |

**By band and slice** (`rank.by_band`, `rank.by_slice`, `rank.test_like`; answer first untied / within 10 / within 100):

| set | molecules | formulas, median | new `llr` | committed `llr` | mass alone | new `llr`: kept share at the answer, median / p90 |
|---|---:|---:|---|---|---|---|
| 157–300 Da | 299 | 22 | **73 / 90 / 100 %** | 62 / 88 / 100 % | 19 / 77 / 100 % | 7.1 % / 50.0 % |
| 300–500 Da | 1,194 | 141 | **43 / 77 / 95 %** | 39 / 66 / 90 % | 4 / 30 / 88 % | 2.3 % / 20.0 % |
| 500–700 Da | 498 | 528 | **30 / 61 / 80 %** | 27 / 54 / 77 % | 1 / 11 / 60 % | 1.1 % / 55.6 % |
| 700–900 Da | 24 | 43,427 | **42 / 50 / 75 %** | 0 / 0 / 0 % | 0 / 0 / 0 % | 0.0 % / 0.7 % |
| 900–1,200 Da | 5 | 2,511,811 | **100 / 100 / 100 %** | 0 / 0 / 0 % | 0 / 0 / 0 % | 0.0 % / 0.0 % |
| all | 2,020 | 153 | **45 / 74 / 92 %** | 39 / 65 / 87 % | 5 / 32 / 82 % | 2.4 % / 31.5 % |
| **test-like (`np` + `tb`)** | 188 | 100 | **80 / 95 / 98 %** | 62 / 79 / 91 % | 6 / 44 / 81 % | 1.2 % / 11.5 % |
| GNPS uploads | 1,832 | 159 | **41 / 72 / 91 %** | 36 / 64 / 87 % | 5 / 30 / 82 % | 2.5 % / 35.4 % |

The five molecules above 900 Da, whose answers the committed scorer put at a median rank of 1.93 million of 2.51
million, are first under the new `llr`, with no tie (`llr_hits` alone: four of five). The 24 molecules at 700–900 Da go
from no answer within 100 to three quarters within 100 and half within 10.

**Cost by band** (`cost_by_band`, the workers' CPU-seconds over the formulas they scored; milliseconds per formula):

| band | committed scorer | peak decomposition | formulas the scorer cannot score, committed → new |
|---|---:|---:|---|
| 157–300 Da | 0.41 | 0.38 | 0 → 0 % |
| 300–500 Da | 1.89 | 0.51 | 0 → 0 % |
| 500–700 Da | 8.42 | 0.93 | 0 → 0 % |
| 700–900 Da | 72.1 | 5.6 | 0 → 0 % |
| 900–1,200 Da | 633 | 177 | 24.2 → 0.4 % |

Above 900 Da the remaining cost is the construction and sort of the pairs of halogen- and hetero-rich formulas
(a million or more pairs each), not the matching, which costs about a millisecond per formula; those bands cost
10,186 of the run's 10,994 CPU-seconds.

**Hard cuts at a fixed recall** (`thresholds`): keeping 99 % of the answers by the new `llr` keeps 52.5 % of the table
under a relative cut (score ≥ best − 1.77) and 71.1 % under an absolute one (llr ≥ −0.48). The cut now bites where the
tables are large: the median molecule keeps 16 of 22 formulas at 157–300 Da, 118 of 141 at 300–500, 474 of 528 at
500–700, 9,354 of 43,427 at 700–900 and 1.37 of 2.51 million above 900. At 99.9 % recall the relative cut keeps
99.3 % of the table and the absolute cut everything (its tau is log(1 − PI), the score of a formula that explains
nothing).

**The deviation term is a small signal** (`deviation` in the CSV: the answer's intensity-weighted mean |deviation| ⁄
tolerance over its matched peaks, and the median of the other formulas'): below 700 Da the answer's median is 0.185
against the others' 0.208, and the answer's matches are more accurate than the median other formula's in only 53 % of
molecules (59 % above 700 Da). Formulas a few ppm apart share most fragments and their deviations. The term still
adds 2 to 4 points of recall at k = 2 to 20 on tier 1 (0.6 at k = 1) and 12 points of untied first place on the
test-like slice, where it breaks ties and near-ties at the head; it adds under a point from k = 50 on. Sigma was set at a third of the tolerance,
not fitted.

### Tier 2: the same 3,142 molecules and 4,077,103 formulas

2,959 s wall on 32 processes, 94,201 CPU-seconds (the committed scorer: 15,134 s and 483,690). No answer unscored;
0.35 % of the formulas above 900 Da exceed the pair cap (the committed scorer: 14.3 %).

**Recall at k, pessimistic** (`rank.all`):

| k | committed llr | llr_hits | llr | abs_ppm (baseline) |
|---:|---:|---:|---:|---:|
| 1 | 39.4 % | 46.7 % | **58.3 %** | 45.2 % |
| 5 | 58.3 % | 66.9 % | **76.0 %** | 66.5 % |
| 10 | 65.7 % | 74.3 % | **80.9 %** | 73.3 % |
| 20 | 71.6 % | 79.7 % | **85.3 %** | 79.0 % |
| 50 | 78.9 % | 86.9 % | **90.6 %** | 85.6 % |
| 100 | 83.3 % | 90.6 % | **93.3 %** | 88.5 % |
| 200 | 87.6 % | 94.2 % | **95.1 %** | 91.4 % |
| 500 | 91.2 % | **97.4 %** | 97.0 % | 93.9 % |
| 1000 | 92.9 % | **98.4 %** | 97.8 % | 95.1 % |

**By band** (answer first untied / within 10 / within 100):

| band | molecules | formulas, median | new `llr` | committed `llr` | mass alone | new `llr`: kept share at the answer, median / p90 |
|---|---:|---:|---|---|---|---|
| 157–300 Da | 1,099 | 23 | **76 / 94 / 99 %** | 64 / 92 / 99 % | 70 / 93 / 100 % | 6.7 % / 39.6 % |
| 300–500 Da | 1,478 | 237 | **54 / 79 / 94 %** | 33 / 63 / 87 % | 41 / 75 / 93 % | 1.2 % / 13.3 % |
| 500–700 Da | 353 | 2,151 | **32 / 63 / 84 %** | 12 / 32 / 64 % | 11 / 44 / 75 % | 0.3 % / 11.1 % |
| 700–900 Da | 147 | 51,734 | **34 / 48 / 71 %** | 0 / 1 / 6 % | 0 / 6 / 26 % | 0.0 % / 6.0 % |
| 900–1,200 Da | 63 | 1,015,835 | **68 / 68 / 76 %** | 0 / 0 / 0 % | 0 / 0 / 2 % | 0.0 % / 1.4 % |
| all | 3,140 | 152 | **58 / 81 / 93 %** | 39 / 66 / 83 % | 45 / 73 / 88 % | 2.0 % / 25.0 % |

The new `llr` now beats mass alone on tier 2 as a whole, computed precursors and all, and by library
(`precursor_accuracy`; answer first / within 10): on the libraries with measured precursors, GNPS 62 / 83 % against
24 / 63 % by mass, RIKEN 29 / 51 % against 19 / 39 %, the GNPS library 40 / 63 % against 3 / 27 %; on MassBank 64 / 85 %
against 57 / 82 % and MoNA 64 / 85 % against 42 / 69 %. Only where the precursor is the computed m/z does mass alone keep
its lead (multims2 92 % first by mass against 48 %).

**Cost by band** (milliseconds per formula): 0.40, 0.54, 1.18, 7.4 and 130 against the committed scorer's 0.46, 1.86,
12.8, 92 and 532. The 63 molecules above 900 Da take 81,725 of the run's 94,201 CPU-seconds.

**Hard cuts at a fixed recall**: keeping 99 % of the answers by the new `llr` keeps 38.4 % of the table under a
relative cut (score ≥ best − 1.30) and 63.1 % under an absolute one (llr ≥ −0.45); the median molecule keeps 11 of 23
formulas at 157–300 Da, 126 of 237 at 300–500, 1,079 of 2,151 at 500–700, 7,961 of 51,734 at 700–900 and 208 thousand
of 1.02 million above 900 under the relative cut. At 99.9 % recall the relative cut keeps 81.8 % of the table and the
absolute cut everything.

**The deviation term is a stronger signal on tier 2 than on tier 1.** Below 700 Da the answer's matches are more
accurate than the median other formula's in 76 % of the molecules (0.137 against 0.222 of the tolerance; tier 1: 53 %),
on the computed-precursor libraries and the rest alike (pluskal_ms2 and multims2: 88 %, 0.109 against 0.194; the
others: 70 %, 0.169 against 0.237; the CSV's `query_lib`, bands below 700 Da), so the term lifts
the answer's untied first place from 47 % to 58 % and within 10 from 74 % to 81 %. These library spectra are better
calibrated than tier 1's uploads; the hidden test's spectra are the competition's own, which tier 1's test-like slice
represents, and there the term is worth 12 points of first place and 6 of within 10.

## What the reading says

- **`llr` is the only one of the committed scores that orders enumerated formulas.** `explained` ties by
  construction: a formula with more atoms has a superset of subformulae, so 23–31 % of tier 1's formulas in each band
  below 700 Da (17 % and 14 % above) explain at least 99.9 % of the intensity and a median 7 other formulas tie with the
  answer (221 at 700–900 Da, 7,481 above 900). Its untied first-place share is 2 % on tier 1 and 4 % on tier 2. `precision` has no ties but is
  weak (first 9 % and 19 %, within 10 43 % and 48 %).
- **Below 700 Da the spectrum beats the mass, when the mass is measured.** On tier 1 the committed `llr` puts the
  answer first for 39 % of the dev molecules and 62 % of the test-like ones, within 10 for 65 % and 79 %; the mass-only
  order gives 5 % and 32 %. Tier 2's mass-only order gives 45 % and 73 % because 70 % of its answers lie within 0.5 ppm
  of the recorded precursor: the libraries wrote the computed m/z. The competition's own NP examples are measured
  (median error 1.5 ppm), so tier 1's test-like slice is the reading to trust for the baseline.
- **The committed scorer fails above 700 Da for a reason in its chance model, and is too slow there.** Its chance term
  q = (ions in the fragment region) × 2 × tolerance ÷ region width is clipped at 0.95; past the clip the score falls as
  a formula explains more (`llr_saturation_by_band`: 56–70 % of the scored formulas above 700 Da are in that regime,
  and 17–40 % of the answers), the answer's median `llr` falls to −0.05 above 900 Da and ranks in the bottom quarter in
  both tiers, and at 0.07–0.6 s per formula a million-formula table is about six CPU-days for one molecule.
- **The peak-decomposition scorer repairs both.** With the chance term per peak and never clipped, the deviation of
  each match scored and the peaks decomposed instead of the space enumerated, the answer is first untied for 45 % of
  tier 1's molecules and 80 % of the test-like ones (committed: 39 % and 62 %), within 10 for 74 % and 95 % (65 % and
  79 %), and for 58 % and 81 % of tier 2's (39 % and 66 %), ahead of mass alone there too. Above 700 Da, where the
  committed scorer placed no answer within 100, the new one puts 42 % and 34 % first at 700–900 Da and all five
  tier-1 and 68 % of tier-2 answers first above 900 Da, in tables of millions. The repaired chance model alone does
  nearly all of this; the deviation term adds 2 to 4 points of recall at k = 2 to 20 on tier 1 and under a point from
  k = 50 on, 12 points of first place on the test-like slice and 12 on tier 2. The cost falls fivefold (10,994 and
  94,201 CPU-seconds against 55,154 and 483,690), to 0.4–1.2 ms per formula below 700 Da, 6–7 ms at 700–900 and
  130–180 ms above 900, where what remains is building and sorting the pairs of halogen-rich formulas, and the formulas it
  cannot score fall from 14–24 % to 0.4 % above 900 Da.
- **Order first, filter where the tables are large.** Below 700 Da the median molecule's table is small (100 formulas
  for the test-like slice, 141 and 237 at 300–500 Da) and a cut that keeps 99 % of answers under the new `llr` still
  keeps 73–90 % of the table there (16 of 22, 118 of 141, 474 of 528 on tier 1), so the scorer is an order for spending
  an isomer budget top-down: the first 10 formulas per molecule hold the answer for 74 % of tier 1's molecules, 95 % of
  the test-like ones and 81 % of tier 2's; the first 100 for 92 %, 98 % and 93 %. Above 700 Da the same cut removes
  78–85 % of the median molecule's table at 700–900 Da (9,354 of 43,427 and 7,961 of 51,734 kept) and 45 % and 80 %
  above 900 (1.37 of 2.51 million and 0.21 of 1.02 million kept), a filter the committed scorer could not provide. Those bands hold 1.4 % of tier 1's
  molecules, 6.7 % of tier 2's and 11 of the 188 test-like molecules, so the hidden test will have them too.
- **What no fragmentation scorer removes.** Formulas a few ppm apart are related by mass-neutral swaps (O4 for S2 with
  O for CH4) and share most fragments and their deviations; only fragments that exceed the other formula's element
  bounds discriminate. That caps first place, not the first ten, and it is where a prior on the formula itself would
  act. Nothing in the new scorer was tuned: PI = 0.6 is the committed value, sigma a third of the tolerance and the
  Dalton band are choices, not fits. PI estimated from the competition's labelled examples is 0.92, and tier 1 rescored
  under it ranks the answer one to two points worse at every k than 0.6 (next section): the model wants a PI per
  spectrum, not another constant. The Dalton band is miscalibrated: against the wrong formulas' observed hit rates q is
  two to three times too low at low mass and four to seven times too high above 700 Da, while a window of ±5
  tolerances is calibrated within 0.02 in every band. Built in, the calibrated window ranks the answer worse by seven
  to eight points of first place on both tiers: the Dalton density is nearly the same at every peak of a formula, so
  it prices the formula's density, and the answer is among the sparsest 7 % of its table; the window count is the
  same for every formula that hits a peak and carries no such prior. Built as its own term, a prior on the log of
  the formula's ion count restores the first ten and the test-like slice under the window but not first place on the
  GNPS molecules, and under the Dalton it is a wash at the top and two points better at k = 50 to 100; the answers it
  helps are those whose spectra the true formula explains least, those it hurts explain nearly everything, the
  mirror image of what the measured PI did. The scale of the evidence per spectrum is not what holds it back: a prior
  weakened on spectra with many peaks ranks no better than one strength for all, and the best strength per molecule,
  chosen with the answer known, reaches 51.6 % first (the last five sections).

## PI from the data (`scripts/pi_estimate.py`), 9 November 2026

PI, the model's probability that a peak is a fragment of the true formula, was frag2's 0.6 above. It is a property of
the spectra rather than a knob, so it was estimated from the competition's labelled examples instead of searched for:
under the model the true formula's hit rate on a peak is PI + (1 − PI) q, so PI = Σ W (hit − q) / Σ W (1 − q) over the
peaks of the answers' spectra, with W frag2's peak weight and each molecule counting once, as the score averages
([`scripts/pi_estimate.py`](scripts/pi_estimate.py); records `pi_estimate_t1_np+tb.json`, `pi_estimate_t1_gnps.json`,
`pi_estimate_t2_all.json`; the scorer's own `peak_terms` supplies the hits and chance terms).

| spectra | molecules | peaks | PI | raw hit share | mean chance term |
|---|---:|---:|---:|---:|---:|
| tier 1, the test-like slices np and tb | 188 | 21,775 | 0.92 | 0.93 | 0.12 |
| tier 1, the GNPS slice | 1,832 | 100,393 | 0.86 | 0.88 | 0.16 |
| tier 2, every library | 3,140 | 350,812 | 0.82 | 0.84 | 0.15 |

On the test-like slice the estimate is 0.91–0.96 in every mass band (0.93 on np, 0.80 on tb's 17 molecules), so one
value is justified there; on tier 2 it runs from 0.53 (riken) through 0.74 (MoNA) and 0.89 (MassBank) to 0.92
(pluskal_ms2) and 0.96–0.98 (the REFRAME libraries): a property of the source. The per-molecule estimates are wide,
quantiles 10/25/50/75/90 of 0.73, 0.91, 0.97, 1.00, 1.00 on the slice and 0.55, 0.82, 0.96, 1.00, 1.00 on GNPS.

**Tier 1 rescored under the estimate.** `scorer_rank.py score/read --scorer peaks --pi 0.92` (354 s wall), and under
0.86, the GNPS value, as a check of the direction (344 s); records `scorer_rank_peaks_pi0.92_t1.*` and
`scorer_rank_peaks_pi0.86_t1.*`, the comparison `pi_compare_t1.json` ([`scripts/pi_compare.py`](scripts/pi_compare.py)).
Pessimistic recall at k, all 2,020 molecules with a usable spectrum; the last row the test-like slice's answer first and
within 10:

| k | `llr` 0.6 | `llr` 0.86 | `llr` 0.92 | `llr_hits` 0.6 | `llr_hits` 0.86 | `llr_hits` 0.92 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 44.6 % | 43.6 % | 43.0 % | 43.9 % | 44.7 % | 44.7 % |
| 2 | 55.8 % | 54.6 % | 53.6 % | 53.5 % | 53.5 % | 53.6 % |
| 5 | 67.2 % | 65.2 % | 64.4 % | 64.9 % | 64.3 % | 63.8 % |
| 10 | 74.4 % | 72.7 % | 72.1 % | 70.8 % | 69.8 % | 69.8 % |
| 20 | 81.3 % | 79.3 % | 78.7 % | 77.2 % | 76.6 % | 75.9 % |
| 50 | 87.1 % | 85.6 % | 84.9 % | 86.6 % | 85.7 % | 85.3 % |
| 100 | 91.7 % | 90.7 % | 90.4 % | 91.8 % | 91.2 % | 90.9 % |
| test-like, first / within 10 | 80 / 95 % | 82 / 94 % | 80 / 94 % | 68 / 89 % | 74 / 90 % | 77 / 90 % |

Paired over the same molecules, `llr` under 0.92 against 0.6: 422 answers rank better, 469 worse and 1,129 the same;
29 enter the first ten and 76 leave; 43 gain first place and 74 lose it. The losses sit at 157–300 Da (18 better
against 35 worse) and 500–700 Da (119 against 193); 300–500 Da gains a little (280 against 238). The answers that lose
explain less of their spectra (median `explained` 0.78) than those that gain (0.99) or hold (0.98). Under 0.86 the
picture is the same, smaller (399 better, 423 worse; first place 36 gained, 56 lost). `llr_hits` moves the other way
at first place (95 gained, 79 lost; on the slice 18 against 2) and still trails `llr` at 0.6 from k = 2 on.

**Reading.** The measured PI ranks worse than 0.6 by one to two points at every k from 1 to 100 on tier 1, within noise
on the test-like slice, and the molecules it hurts are those whose answer explains least. That is what one PI over
spectra of unequal quality does: the per-molecule estimates run from 0.55 to 1.00, and under the population value a
spectrum whose true formula misses a fifth of its peaks pays log(1 − 0.92) = −2.5 per miss while dense wrong formulas
that catch those peaks by chance are rewarded for them; at 0.6 a miss costs −0.9 and the chance ratio where both
formulas hit, which is what separates the answer from its mass-neutral neighbours, carries more of the score. The
estimate is the honest value of the parameter the model has; the ordering prefers a smaller one because the model
has one PI for every spectrum. The default stays at 0.6, not as a fit but as the committed value, and the change this
points to is a PI per spectrum (the spectrum's own hit rate with a prior on PI integrated out, so that its quality
sets its miss penalty) rather than another constant. One more thing the runs show: the deviation term's contribution
shrinks as PI rises, from +0.7 points of first place at 0.6 (`llr` 44.6 against `llr_hits` 43.9) to −1.7 at 0.92
(43.0 against 44.7), because a larger miss penalty leaves less of the score to the deviation of the hits. The next
section qualifies this reading: the chance term the hits are weighed against is itself miscalibrated, so PI's balance
of hits against misses was struck against a wrong hit term, and the PI question is open again once q is repaired.

## The chance band: is q calibrated? (`scripts/chance_calibration.py`), 9 November 2026

The scorer's q is a prediction: the probability that a wrong formula has an ion within tolerance of a peak. The
enumerated tables hold millions of wrong formulas, so the prediction can be checked against their observed hit rate
without looking at any rank. Per molecule, the answer and a uniform sample of other rows of the table (60 on tier 1,
30 on tier 2); each wrong formula's ions materialised exactly; per peak, over its carriers as the scorer collapses
them, whether an ion lay within tolerance and the chance term 1 − exp(−λ) under six definitions of the ion density
around the target: the scorer's own (the Dalton histogram, at least one ion for a matched peak), the exact count in
the peak's Dalton, the ions within ±5, ±10 and ±25 tolerances over that window, and the ions within ±0.5 Da
([`scripts/chance_calibration.py`](scripts/chance_calibration.py); records `chance_calibration_t{1,2}.json`). Tier 1:
103,977 wrong formulas of 2,031 molecules (81 above the 4-million-ion cap skipped), 6.46 million (peak, formula)
rows, 14.5 s wall; tier 2: 79,918 formulas of 3,142 molecules (279 skipped), 9.04 million rows, 37 s. The histogram's
estimate runs 3–4 % above the exact Dalton count (mean λ ratio 1.033 and 1.042), as the module's docstring says.

The clean test is the peaks the answer does not explain, 672,435 on tier 1 and 1,636,930 on tier 2: under the model a
wrong formula's hit there is a chance hit. Mean prediction against observed hit rate, the Bernoulli log-likelihood per
peak (higher is better) and the Brier score (lower is better):

| density | tier 1 predicted / observed | log-lik | Brier | tier 2 predicted / observed | log-lik | Brier |
|---|---:|---:|---:|---:|---:|---:|
| scorer (Dalton histogram) | 0.330 / 0.410 | −0.665 | 0.214 | 0.292 / 0.326 | −0.801 | 0.236 |
| exact Dalton count | 0.326 / 0.410 | −0.665 | 0.214 | 0.286 / 0.326 | −0.802 | 0.237 |
| ±5 tolerances | 0.407 / 0.410 | −0.209 | 0.067 | 0.312 / 0.326 | −0.201 | 0.065 |
| ±10 tolerances | 0.417 / 0.410 | −0.240 | 0.077 | 0.338 / 0.326 | −0.257 | 0.083 |
| ±25 tolerances | 0.416 / 0.410 | −0.320 | 0.103 | 0.374 / 0.326 | −0.452 | 0.142 |
| ±0.5 Da | 0.326 / 0.410 | −0.665 | 0.214 | 0.285 / 0.326 | −0.802 | 0.237 |

By band, predicted / observed on those peaks:

| density | 157–300 | 300–500 | 500–700 | 700–900 | 900–1200 |
|---|---:|---:|---:|---:|---:|
| scorer, tier 1 | 0.134 / 0.322 | 0.288 / 0.380 | 0.433 / 0.483 | 0.416 / 0.058 | 0.638 / 0.137 |
| ±5 tol, tier 1 | 0.305 / 0.322 | 0.382 / 0.380 | 0.476 / 0.483 | 0.070 / 0.058 | 0.155 / 0.137 |
| scorer, tier 2 | 0.151 / 0.285 | 0.311 / 0.333 | 0.579 / 0.424 | 0.553 / 0.349 | 0.624 / 0.327 |
| ±5 tol, tier 2 | 0.268 / 0.285 | 0.318 / 0.333 | 0.416 / 0.424 | 0.347 / 0.349 | 0.325 / 0.327 |

By bin of the prediction (tier 1): the scorer's q predicts 0.04 where 0.11 is observed, 0.075 where 0.19, 0.15 where
0.32, 0.25 where 0.43, 0.39 where 0.56, and at the top 0.80 where 0.70 and 0.96 where 0.65. The ±5 window predicts
0.39 where 0.32 is observed, 0.61 where 0.66, 0.82 where 0.90 and 0.97 where 0.99; its one miss is the bin with a
single ion in the window, 0.18 predicted and 0.08 observed (41,623 peaks; 0.09 on tier 2). Forty per cent of the
missed peaks have no ion within ±5 tolerances at all, where prediction and observation are both zero by construction.
On the peaks the answer does explain, a wrong formula hits 89 % of the time on tier 1 and 83 % on tier 2 under every
definition's prediction of 0.37–0.76: those are shared fragments, structure rather than chance, the mass-neutral
swaps that cap first place.

**Reading.** The Dalton is the wrong scale. Ions cluster by mass defect within a Dalton and real peaks sit where the
ions of CHNO fragments sit, so for the sparse formulas of low mass q is two to three times too low, and for the dense
formulas above 700 Da, whose ions cover the Dalton on average but still miss the peaks' defects, it is four to seven
times too high (0.42 predicted against 0.06 observed at 700–900 Da on tier 1). The ranking survived because the
formulas of one molecule share the error, but the hit term's scale is wrong, and the PI reading above balanced hits
against misses on that wrong scale. A window of ±5 tolerances around the peak is calibrated within 0.02 in every band
on both tiers, with three times the log-likelihood and a third of the Brier score; ±10 is nearly as good and the wider
windows degrade toward the Dalton. With it a hit is worth at most log(PI ⁄ 0.18 + 1 − PI) = 1.3 at PI = 0.6, against
4.1 now for the sparsest formulas, and the chance ratio between two formulas that both hit a peak becomes the ratio
of their ion counts near that peak, which is what the data say is real. The residual over-prediction at one ion in
the window is the near-miss of a mass-neutral neighbour's shifted fragment, and an empirical q per ion count read
from this calibration would close it without a parameter. The change to the scorer is one more pass of the phase
search at five times the tolerance, counting the solutions instead of taking the closest; after it, both tiers again,
and only then PI, whose balance moves with the hit term. Both tiers again, next section: the window ranks the answer
worse, and the reason revises this reading.

## The window chance term (`--window 5`), 9 November 2026

The calibration above chose the exact ion count within ±5 tolerances of the peak over the Dalton density, and the
module gained it as `window`: `match` counts the formula's ions within ±5 tol in the same phase search that finds the
closest, and q = 1 − exp(−Σ n ⁄ 5) over the peak's carriers (`--window 5` in `scorer_rank.py`; records
`scorer_rank_peaks_w5_t{1,2}.json` and `.csv`; the comparison with the Dalton runs above, `window_compare_t{1,2}.json`,
by [`scripts/window_compare.py`](scripts/window_compare.py)). Both tiers again, the same molecules and formulas,
PI = 0.6: tier 1 in 351 s wall and 11,117 CPU-seconds (the Dalton runs: 347 s and 10,994), tier 2 in 3,048 s and
97,042 (2,959 s and 94,201); the second pass adds up to a quarter per formula below 700 Da and nothing measurable
above, where building and sorting the pairs is the cost. Pessimistic recall at k, Dalton against window:

| k | tier 1 `llr` | window | tier 1 `llr_hits` | window | tier 2 `llr` | window | tier 2 `llr_hits` | window |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 44.6 % | 36.1 % | 43.9 % | 34.2 % | 58.3 % | 51.5 % | 46.7 % | 40.4 % |
| 2 | 55.8 % | 44.0 % | 53.5 % | 45.8 % | 67.0 % | 59.1 % | 56.4 % | 48.7 % |
| 5 | 67.2 % | 54.6 % | 64.9 % | 59.1 % | 76.0 % | 67.1 % | 66.9 % | 60.5 % |
| 10 | 74.4 % | 61.3 % | 70.8 % | 65.9 % | 80.9 % | 71.7 % | 74.3 % | 68.4 % |
| 20 | 81.3 % | 68.6 % | 77.2 % | 72.4 % | 85.3 % | 75.8 % | 79.7 % | 74.6 % |
| 50 | 87.1 % | 77.8 % | 86.6 % | 81.1 % | 90.6 % | 80.7 % | 86.9 % | 83.2 % |
| 100 | 91.7 % | 84.2 % | 91.8 % | 88.2 % | 93.3 % | 85.0 % | 90.6 % | 87.7 % |
| test-like, first / within 10 | 80 / 95 % | 72 / 86 % | 68 / 89 % | 61 / 89 % | | | | |

By band, the answer first / within 10 under `llr`, Dalton → window: tier 1 73/90 → 68/91 at 157–300 Da, 43/77 →
36/63 at 300–500, 30/61 → 17/40 at 500–700, 42/50 → 38/38 at 700–900 and 100/100 → 60/60 above 900 (five
molecules); tier 2 76/94 → 71/91, 54/79 → 46/68, 32/63 → 26/47, 34/48 → 27/35 and 68/68 → 44/44. Paired over the
same molecules under `llr`: on tier 1 234 answers rank better, 976 worse and 810 the same (34 enter the first ten and
298 leave; 40 gain first place and 210 lose it; on the 188 test-like molecules 9 better against 41 worse, first place
2 gained and 18 lost); on tier 2 352 better, 1,136 worse and 1,652 the same (52 enter the first ten and 341 leave; 126
gain first place and 339 lose it). The answers that lose explain less of their spectra (median `explained` 0.94 on
tier 1 and 0.86 on tier 2) than those that gain (0.995 and 0.97).

**Why a calibrated q ranks worse.** Read from the per-formula scores of both runs (`window_compare_t{1,2}.json`):

- **The Dalton density is a property of the formula more than of the peak.** It is the formula's ion count over a
  Dalton, nearly the same at every peak of one molecule, so dividing every hit's evidence by it taxes a dense formula
  on each of its hits: a prior on the formula's density in the guise of a chance term. And the answer is a sparse
  formula among its table's: by the count of (hetero vector, carbon) pairs before the fragment bounds it sits at the
  7th percentile of its table on tier 1 and the 6th on tier 2 (medians over molecules; in the sparsest quarter for
  84 % and 82 % of them). Within a molecule the change in `llr_hits` from the Dalton to the window correlates with the
  pair count (Spearman median 0.66 on tier 1, positive for 93 % of the molecules with 20 or more formulas; 0.48 and
  81 % on tier 2): the window lifts the dense formulas.
- **The window count is a property of the peak's neighbourhood**, nearly the same for every formula that hits it (one
  to three ions, the mass-neutral neighbours of the fragment), so the hits of the answer and of a wrong formula are
  worth about the same and the hit term stops separating them: the answer's `llr_hits` exceeds the median wrong
  formula's by 0.77 on tier 1 and 0.79 on tier 2 under the Dalton, by 0.26 and 0.25 under the window. What is left is
  `explained` and the deviation term. Of the 210 tier-1 answers that lose first place under the window, the formula
  that takes it is denser than the answer for 91 % (median 1.8 times the pairs) and explains at least as much of the
  spectra for 80 %; of the 339 on tier 2, 87 % and 81 % (2.3 times). The 40 and 126 answers that gain first place
  displace a formula sparser than themselves (denser for 18 % and 24 %).
- **The calibration measured the right thing and asked the wrong question.** It checked q as the probability of a
  chance hit on the peaks the answer misses, and there the window is right and the Dalton wrong; but the rank is
  decided on the peaks every candidate hits, where the Dalton's error was the density prior the data want and the
  window's accuracy removes it. A calibrated chance term remains the right account of chance hits; what the ordering
  lost is the prior, which belongs in the score as its own term (the formula's pair count, or the Dalton density
  taken once per formula instead of once per hit) beside the window's q, to be measured on tier 1 first (next
  section: it restores the first ten, not first place).

The module's default stays the Dalton density (`CHANCE_WINDOW = None`); `window=5` remains available and its records
stand. The PI reading above is therefore still posed against the Dalton term, and the per-spectrum PI it asks for
comes after the prior, since both move the balance of hits against misses.

## A density prior as its own term (`--prior`), 9 November 2026

The term the previous section asked for: `prior` × log(ion count) subtracted once from `llr_hits` and `llr`, the ion
count the size of the formula's ion space (the sum over its pairs of the hydrogen range), stored per formula as
`log_ions` with `log_pairs` beside it (`pipeline/formula_rank/score.py`, `PRIOR`, 0 by default). Because the term is one number
per formula, one scoring run per chance term serves every strength: tier 1 scored once under the window (366 s wall,
11,596 CPU-seconds) and once under the Dalton (353 s, 11,165) with the two logs, and `scorer_rank.py sweep` re-ranks
the stored scores under each strength (records `prior_sweep_peaks_w5_t1.json` and `prior_sweep_peaks_t1.json`). The
strength is chosen on the 1,832 tier-1 molecules outside the test-like slice by the pessimistic recall at 1 of
`llr`, the slice's 188 molecules confirm. Pessimistic recall at 1 / within 10 of `llr` less prior × `log_ions`:

| prior | window, rest | window, slice | window, all | Dalton, rest | Dalton, slice | Dalton, all |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 32.5 / 58.8 % | 71.8 / 85.6 % | 36.1 / 61.3 % | 40.9 / 72.3 % | 80.3 / 94.7 % | 44.6 / 74.4 % |
| 0.1 | 36.6 / 68.3 % | 78.7 / 93.6 % | 40.5 / 70.7 % | 41.1 / 73.1 % | 79.8 / 94.7 % | 44.7 / 75.1 % |
| 0.15 | 37.1 / 70.8 % | 80.9 / 94.7 % | 41.2 / 73.0 % | 41.1 / 72.9 % | 79.8 / 94.7 % | 44.7 / 74.9 % |
| 0.2 | 37.3 / 71.5 % | 78.7 / 94.7 % | 41.1 / 73.7 % | 41.3 / 72.9 % | 78.2 / 93.6 % | 44.7 / 74.9 % |
| 0.25 | 36.9 / 71.5 % | 76.6 / 94.1 % | 40.6 / 73.6 % | 40.7 / 72.8 % | 76.1 / 93.6 % | 44.0 / 74.8 % |
| 0.3 | 35.0 / 71.5 % | 72.3 / 93.1 % | 38.5 / 73.5 % | 40.9 / 72.5 % | 72.9 / 92.6 % | 43.9 / 74.4 % |
| 0.5 | 25.3 / 65.7 % | 57.4 / 82.4 % | 28.3 / 67.3 % | 36.2 / 71.6 % | 70.2 / 90.4 % | 39.4 / 73.4 % |
| 1 | 12.9 / 54.1 % | 27.7 / 70.7 % | 14.3 / 55.7 % | 22.4 / 63.8 % | 48.9 / 77.1 % | 24.9 / 65.0 % |

The chosen strength is 0.2 under both chance terms (the grid runs in steps of 0.05 to 0.5, then 0.75 to 3; the
records hold every step and `llr_hits` too). With `log_pairs` as the measure the picture is the same within half a
point (best 37.7 / 71.5 % on the rest and 79.8 / 95.2 % on the slice under the window at 0.2; 41.3 / 73.4 % and
80.9 / 94.7 % under the Dalton at 0.15). Both configurations at 0.2 were then read in full (`read --prior 0.2`, which
applies the term to the stored scores; records `scorer_rank_peaks_w5_prior0.2_t1.*` and `scorer_rank_peaks_prior0.2_t1.*`)
and paired against the Dalton default molecule by molecule ([`scripts/prior_compare.py`](scripts/prior_compare.py);
records `prior_compare_w5_prior0.2_t1.json` and `prior_compare_prior0.2_t1.json`). Pessimistic recall at k of `llr`,
all 2,020 molecules with a usable spectrum:

| k | Dalton (default) | Dalton + prior 0.2 | window + prior 0.2 | window alone |
|---:|---:|---:|---:|---:|
| 1 | 44.6 % | 44.7 % | 41.1 % | 36.1 % |
| 2 | 55.8 % | 56.7 % | 50.5 % | 44.0 % |
| 5 | 67.2 % | 68.2 % | 65.5 % | 54.6 % |
| 10 | 74.4 % | 74.9 % | 73.7 % | 61.3 % |
| 20 | 81.3 % | 81.8 % | 80.5 % | 68.6 % |
| 50 | 87.1 % | 89.8 % | 88.1 % | 77.8 % |
| 100 | 91.7 % | 93.3 % | 92.8 % | 84.2 % |
| test-like, first / within 10 | 80 / 95 % | 78 / 94 % | 79 / 95 % | 72 / 86 % |

Paired against the default: Dalton + prior moves 423 answers up and 492 down (62 gain first place, 59 lose it; 56
enter the first ten, 47 leave; on the slice 13 better against 19 worse); window + prior moves 390 up and 672 down (48
gain first place, 117 lose it; 47 enter the first ten, 62 leave; on the slice 15 against 20, first place 6 gained and
9 lost). By band under `llr`, first / within 10, Dalton default → Dalton + prior → window + prior: 73/90 → 71/91 →
72/91 at 157–300 Da, 43/77 → 44/77 → 40/76 at 300–500, 30/61 → 31/62 → 25/59 at 500–700, 42/50 → 38/50 → 42/54 at
700–900. In both comparisons the answers the prior lifts are those whose spectra the true formula explains least
(median `explained` 0.76 and 0.79) and the answers it sinks explain nearly everything (0.99 and 0.98).

**Reading.** The prior does what the diagnosis said it would, and no more. Under the window it recovers what the
window lost in the first ten (61 → 74 %, the default's 74 %) and on the test-like slice (72 / 86 → 79 / 95 %, the
default's 80 / 95 %), and it leaves first place on the GNPS molecules three and a half points short (41.1 against
44.6 %): a global count of the formula's ions is not the whole of what the Dalton density carries. One candidate for
the rest, not measured here, is that the Dalton density is taken at the observed peaks, so that a fragment near the
precursor, where few subformulae of any candidate lie, counts for more than one at low mass, where many do. Under the
Dalton the prior is a wash at the top (plus one answer first, plus eleven within ten) and worth two to three points
from k = 50 on, where the tables are large, at the cost of two points of first place on the slice (four molecules):
a gain for a cut that keeps fifty or a hundred formulas, none for first place. Who gains and who loses is the mirror
image of the PI reading, not the same pattern. The measured PI of 0.92 sank the answers whose spectra the true
formula explains least (median `explained` 0.78) and lifted those that explain nearly everything (0.99); the prior
lifts the first kind (0.76) and sinks the second (0.99). Both act on one group, the answers that explain about three
quarters of their spectra and stand below denser formulas that explain more: a larger PI makes their misses cost
more, a density prior taxes the formulas above them. The module's default stays `PRIOR = 0`, the term and the sweep
remain available, and tier 2 was not run.

## Is it the scale of the evidence per spectrum? (`scripts/prior_scale.py`), 10 November 2026

A spectrum's evidence is frag2's weighted mean over its peaks, the weights summing to one, so it does not grow with
the number of peaks. An earlier draft of the reading above took that to be what holds the prior back, and what the
PI, chance-band and prior readings share: a fixed term against evidence of fixed scale helps a poor spectrum and
fights a rich one. The stored tier-1 scores answer it without a scoring run
([`scripts/prior_scale.py`](scripts/prior_scale.py), record `prior_scale_t1.json`).

**What a scale can do.** Without a prior, a positive factor on a spectrum's evidence moves no rank in the table of a
molecule with one usable spectrum, and 49.2 % of the 2,020 tier-1 molecules have one. So a scale cannot account for
the PI or the chance-band results, which were both measured without a prior. It can act in two ways only: as a
strength of the prior that differs per molecule, measured here, and as a reweighting of the spectra within a
molecule that has several, which needs a scoring run and was not measured.

**The scaled prior.** Rank by `llr` − c × `log_ions` ⁄ N^α, N the molecule's peaks per usable spectrum over the
tier's median (26; the 10th and 90th percentiles are 6 and 40). α > 0 weakens the prior on spectra with many peaks,
which is the proposal; α < 0 strengthens it; α = 0 is the one strength of the previous section. c is chosen per α on
the 1,832 molecules outside the test-like slice from eight values between 0.05 and 0.5, by the sweep's criterion.
Pessimistic recall of `llr`, first place outside the slice / on the slice / on all, then within 10 and within 50 on
all:

| α | Dalton: c | first | within 10 / 50 | window: c | first | within 10 / 50 |
|---:|---:|---:|---:|---:|---:|---:|
| no prior | | 40.9 / 80.3 / 44.6 % | 74.4 / 87.1 % | | 32.5 / 71.8 / 36.1 % | 61.3 / 77.8 % |
| −1 | 0.15 | 41.8 / 79.3 / 45.2 % | 75.4 / 89.6 % | 0.15 | 37.3 / 77.1 / 41.0 % | 73.4 / 87.0 % |
| −0.5 | 0.15 | 41.6 / 80.3 / 45.2 % | 75.2 / 89.5 % | 0.15 | 37.2 / 79.3 / 41.1 % | 73.4 / 86.9 % |
| 0 (one strength) | 0.2 | 41.3 / 78.2 / 44.7 % | 74.9 / 89.8 % | 0.2 | 37.3 / 78.7 / 41.1 % | 73.7 / 88.1 % |
| 0.5 | 0.05 | 41.0 / 80.3 / 44.7 % | 75.0 / 88.1 % | 0.2 | 37.0 / 79.3 / 40.9 % | 72.5 / 87.7 % |
| 1 | 0.05 | 40.7 / 80.3 / 44.4 % | 74.9 / 88.2 % | 0.1 | 35.6 / 81.9 / 40.0 % | 68.7 / 85.4 % |
| best strength per molecule | | 48.3 / 84.0 / 51.6 % | 81.3 / 93.4 % | | 44.0 / 83.5 / 47.7 % | 80.7 / 94.9 % |

The proposal's direction is level with one strength or below it under both chance terms, and under the Dalton the
selection at α = 0.5 and 1 takes the smallest c offered, which is to say nearly no prior. The opposite direction is
half a point of first place better under the Dalton, ten molecules, with c chosen from eight values: not a result.
With the molecule's total peak count over its usable spectra as N the picture is the same (44.2 to 44.9 % first under
the Dalton, 39.0 to 41.5 % under the window; the record holds every row and α = ±0.25).

**The bound.** The last row gives each molecule the strength, of sixteen from 0 to 3, that ranks its answer highest,
chosen with the answer known. No rule that sets the prior's strength per molecule from the spectra can do better,
and it reaches 51.6 % first under the Dalton against 44.6 % without a prior, and 47.7 % under the window. What
decides the strength an answer needs is not the size of its spectra: among the 143 answers first only with a prior
(Dalton), the smallest strength that puts them first has a Spearman correlation of −0.10 with the peaks per
spectrum, −0.06 with the total peaks and +0.01 with the number of spectra (233 answers under the window: +0.03,
−0.23, −0.25).

**Who the prior moves.** That the prior lifts the answers that explain least is not a consequence of where they
stood: within each band of the rank an answer had without the prior, the split holds (Dalton + 0.2 against the
Dalton, median `explained` and median peaks per spectrum):

| rank without the prior | molecules | lifted | sunk |
|---|---:|---|---|
| 1 | 900 | none | 59: 0.98, 26 peaks |
| 2–10 | 603 | 165: 0.90, 38 peaks | 194: 0.98, 23 peaks |
| 11–100 | 349 | 152: 0.69, 21 peaks | 177: 0.99, 16 peaks |
| above 100 | 168 | 106: 0.53, 21 peaks | 62: 1.00, 16 peaks |

But a spectrum the true formula explains little of is not a poor spectrum in the sense of few peaks. The explained
share and the peaks per spectrum are nearly unrelated (Spearman −0.16), and in every band the answers the prior
lifts have more peaks than those it sinks. The 143 answers that are first only with a prior have a median of 40
peaks per spectrum, the cap, against 26 over the tier. A prior weakened on many peaks is weakened where it is needed.

**Reading.** The scale of the evidence per spectrum is not the lever, at the level this check reaches. What the PI
and prior readings do share is the group both move, in opposite directions: answers that explain about three
quarters of their spectra, below denser formulas that explain more. That is a question about what the unexplained
peaks of a true formula cost, which is the per-spectrum PI the PI section asked for; it is not measured. The
reweighting of spectra within a molecule is open too, and none of the readings so far argues for it.

## The compiled pass: the same order, eleven times cheaper (`scripts/scorer_speed.py`), 10 November 2026

The peak-decomposition scorer spent its time building each formula's pairs, not matching them: a formula above
900 Da has a hundred thousand to two million pairs, `pairs()` materialised and sorted them for every formula, and a
table there holds millions of formulas. `pipeline/formula_rank/score.py` now scores through a compiled pass (numba) that
visits the same pairs in the same order without storing or sorting them. Per pair it adds to the Dalton histogram
and looks up, among the molecule's targets sorted by phase once, the few whose phase lies within the search
half-width of the pair's; to those it applies `match()`'s own test. `pairs`, `match` and `molecule_scores` are kept
as the definition (`reference_scores`), and `pipeline/tests/test_formula_rank.py` checks that the pass returns their
arrays and scores bit for bit: light, heavy and halogen-rich formulas, three carriers, phases that wrap, both chance
terms, the prior and the two caps.

**One change to the numbers (scorer revision 4).** The mass of a hetero vector was a matrix product, and a linear
algebra library computes a product in its own order and across its own threads. On this machine 252 of 53 million
such masses differ between the library's 32 threads and one, and 27.0 % differ from a plain sum taken element by
element, by at most 9.1 × 10⁻¹³ Da ([`scripts/mass_sum_check.py`](scripts/mass_sum_check.py), record
`mass_sum_check.json`). So the last bit of every score depended on the library and the core count, and the compiled
pass could not reproduce it. Both paths now take the plain sum. The product had a second cost: each of a run's 32
workers also ran the library's threads on its larger products, more threads than the machine has cores, so part of
the heavy bands' cost recorded above was waiting, and part of the gain below is its removal.

**Tier 1, the same 1,345,926 formulas** (record `scorer_speed_t1.json`: the stored Dalton run of revision 3
against a run of revision 4 on the same 32 processes; the workers' seconds are each task's own clock, so they
include waiting):

| band | formulas scored | ms per formula, before → after | workers' seconds, before → after | faster by |
|---|---:|---:|---:|---:|
| 157–300 Da | 11,638 | 0.37 → 0.32 | 4 → 4 | 1.2 |
| 300–500 Da | 398,224 | 0.52 → 0.22 | 205 → 88 | 2.3 |
| 500–700 Da | 646,041 | 0.91 → 0.26 | 590 → 169 | 3.5 |
| 700–900 Da | 240,018 | 5.72 → 0.66 | 1,372 → 159 | 8.6 |
| 900–1,200 Da | 50,005 | 179.9 → 11.9 | 8,994 → 593 | 15.2 |
| all | 1,345,926 | | 11,165 → 1,013 | 11.0 |

The run takes 37 s of wall time against 353 s. `explained`, `llr_hits`, `log_ions` and `log_pairs` are identical in
every row, so no hit moved. `llr` differs in 18 rows and `deviation` in 275, by at most 1.2 × 10⁻⁷ and 3 × 10⁻⁸,
the last digit of the stored float32: the trace of the masses' last bit. No formula's rank within its molecule
differs under `llr`, `llr_hits` or `explained`. Tier 2 was not compared.

**What a run does not show: whole tables.** A run scores at most 10,000 formulas per molecule. Projected to every
formula (a molecule's seconds per scored formula times its table's size, same record):

| band | molecules | formulas, median per molecule | workers' seconds per molecule, median / max, after | the band, before → after |
|---|---:|---:|---:|---:|
| 157–300 Da | 300 | 22 | 0.00 / 1 s | 4 → 4 s |
| 300–500 Da | 1,201 | 142 | 0.02 / 4 s | 206 → 88 s |
| 500–700 Da | 501 | 521 | 0.07 / 36 s | 899 → 239 s |
| 700–900 Da | 24 | 43,427 | 24 / 534 s | 8.2 → 0.6 hours |
| 900–1,200 Da | 5 | 2,511,811 | 4.7 / 39.5 hours | 834 → 61 hours |

All of tier 1's 15.75 million formulas would take 61.9 workers' hours against 842.6, and 61.2 of them belong to
the five molecules above 900 Da: the heaviest (1,109 Da, 4.69 million formulas, 11 spectra) takes 39.5 hours alone,
the next (1,079 Da, 3.29 million, 5 spectra) 15.5. Below 900 Da the whole tier, 2,026 molecules, is 2,546 workers'
seconds.

**Reading.** Scoring every formula is now cheap wherever the tables are small, which is below 900 Da: a molecule
there costs seconds, a few minutes at worst. Above 900 Da it is not, and no constant factor will make it so: the
cost is the number of formulas times the pairs of each, and both are in the millions. The pass still does one
formula at a time. What the heavy tables need is work shared across a molecule's formulas (their pairs overlap
almost entirely), or a cheap cut of the table before the scorer sees it. Neither is built.

