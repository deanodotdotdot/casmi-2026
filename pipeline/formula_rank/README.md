# pipeline/formula_rank: scoring the enumerated formulas by the spectra

The consumer of the [mass → formula stage](../formula/README.md)'s table: each formula a query's windows allow is
scored by how well its possible fragments explain the query's peaks, so that the formulas can be ranked.
Evidence: [pipeline/results/formula_rank](../results/formula_rank/scorer_rank.md).

**Not wired into serving.** Nothing in the legacy pipeline imports this package, and predictions are unchanged.
[`pipeline/run.py`](../run.py) runs it as the second of the new pipeline's three stages.

It imports `pipeline.formula` (the element tables in `elements.py`, the element order of `rules.ELEMENTS`, which the
enumerator's table follows, and the enumerator's `part_files`) and `clean.adducts`; the enumerator imports nothing from
here, and nothing here imports a later stage: the one later-stage file it reads, the index's `formula_keys.npy`, is
passed by path.

## Modules

| module | what it holds |
|---|---|
| `score.py` | the spectra's evidence on the enumerated formulas, by peak decomposition: `pairs` (a formula's (hetero vector, carbon) pairs, each an arithmetic progression of ions in the hydrogen count, built without a filter and indexed by phase), `match` (per peak: the closest ion within tolerance and the formula's ions within the chance window), `peak_terms` (per peak, over its carriers: hit, chance term, relative deviation), `molecule_scores` and `formula_scores` (`explained`, `llr_hits`, `llr`, `deviation`, `log_ions`, `log_pairs`, under a `pi` that defaults to frag2's 0.6, the chance `window` and a density `prior` that defaults to 0); the committed scorer's fragment rules and spectrum conventions (`legacy-pipeline/predict/formula.py`) kept |
| `spectra.py` | a molecule's usable spectra as the scorer reads them (`spectrum`, `spectra_of_specs`, `Targets`, the tolerance and `PI`): frag2's conventions, copied from the legacy formula scorer and checked equal by the tests |
| `stage.py` | the scoring stage (CLI, `run`): the enumerator's table read part by part, restricted to a list of formula keys when given, scored in tasks of 500 formulas on worker processes, written in the contract's order; `read_scores`, how a later stage reads it, checking the contract; `order`, the contract's order |

## What the scorer does

Written after the committed formula scorer (`legacy-pipeline/predict/formula.py`) was measured on the stage's table
([results](../results/formula_rank/scorer_rank.md)). That scorer enumerates every plausible
subformula of a formula and asks which peaks fall within tolerance of one; on the enumerated tables it orders the
formulas well below 700 Da and fails above, because its chance term, the share of the fragment region the formula's
ion windows cover, is clipped at 0.95 and past the clip its score falls as a formula explains more, and because a
formula above 900 Da has millions of subformulae at half a second each. `score.py` keeps its definitions of a
plausible fragment (the element-ratio bounds, the two RDBE bounds on the hydrogen count, frag2's hydrogen shift) and
of a usable spectrum (frag2's peaks, weights, carriers and tolerance), and changes three things:

- **Decomposition instead of enumeration.** For a fixed hetero-atom sub-vector and carbon count the allowed ions form
  an arithmetic progression in the hydrogen count, so a peak matches the pair iff its mass minus the pair's base is
  within tolerance of a multiple of m(H) in the pair's hydrogen range. The pairs are built in closed form (each hetero
  vector's least carbon count from the ratio bounds, its largest from the RDBE bounds), sorted once by (phase bin,
  base), and a peak reads the few pairs of the two or three phase bins its tolerance spans. `pipeline/tests/test_formula_rank.py`
  checks that the pairs stand for exactly the committed scorer's ion space, halogen-rich formulas included.
- **The deviation of a match.** A matched peak is scored by how far it lands from the ion: under the true formula the
  deviation is normal with sigma a third of the tolerance, under chance uniform over the window, and the ratio of the
  two densities multiplies the hit's evidence (2.4 at a perfect match, 0.03 at the window's edge).
- **A chance term per peak that never clips.** q = 1 − exp(−λ), λ the formula's ion density around the peak times
  the hit window's width, summed over the peak's carriers. By default the density is over the peak's whole Dalton,
  from a histogram of the pairs' progressions (counting at least the matched ion); a hit under a formula whose ions
  cover the Dalton is worth nothing, a miss always costs log(1 − PI), so the score grows with what is explained: the
  committed scorer's inversion is gone (`llr_hits` is that repair alone, `llr` the repair with the deviation term).
  `window=5` takes instead the exact count of the formula's ions within ±5 tolerances of the peak, read by the same
  phase search that finds the match (a hit is then worth at most log(PI ⁄ 0.18 + 1 − PI) = 1.3). Checked against the
  observed hit rate of the tables' wrong formulas on the peaks the answer does not explain
  ([`pipeline/results/formula_rank/scripts/chance_calibration.py`](../results/formula_rank/scripts/chance_calibration.py)),
  the Dalton density is two to three times too low at low mass and four to seven times too high above 700 Da, because
  ions cluster by mass defect within a Dalton, and the window count is within 0.02 in every band on both tiers; but
  the window ranks the answer worse on both (first place 44.6 → 36.1 % on tier 1, 58.3 → 51.5 % on tier 2). The
  Dalton density is nearly the same at every peak of a formula, so dividing each hit by it prices the formula's
  density, and the answer is among the sparsest 7 % of its table; the window count is the same for every formula
  that hits a peak and carries no such prior. The default stays the Dalton density
  ([results](../results/formula_rank/scorer_rank.md), "The chance band" and "The window chance term").
- **A density prior as its own term** (`prior`, 0 by default): `prior` × the log of the formula's ion count, the size
  of its ion space, subtracted once from `llr_hits` and `llr`; `log_ions` and `log_pairs` are returned per formula so
  that a run scored once serves every strength (`scorer_rank.py sweep`). Measured on tier 1 at the strength chosen
  outside the test-like slice (0.2): under the window it restores the first ten (61 → 74 %) and the slice (79 / 95 %)
  to the Dalton default's level but leaves first place three and a half points short (41.1 against 44.6 %); under the
  Dalton it is a wash at the top and two to three points better from k = 50 on, two points worse on the slice. The
  answers it lifts are those whose spectra the true formula explains least and the ones it sinks explain nearly
  everything, the mirror image of what the measured PI did. The scale of the evidence per spectrum (a weighted mean
  that does not grow with the peak count) is not what holds it back: a prior weakened on spectra with many peaks
  ranks no better than one strength, and the best strength per molecule, chosen with the answer known, reaches
  51.6 % first against 44.6 % ([results](../results/formula_rank/scorer_rank.md), "A density prior as its own
  term" and "Is it the scale of the evidence per spectrum?").

- **A compiled pass** (`formula_scores`; numba). Building and sorting a formula's pairs was the scorer's cost above
  700 Da, where a formula has ten thousand to two million of them. The pass visits the same pairs without storing or
  sorting them and gives the scores of `reference_scores` (the path through `pairs`, `match` and `molecule_scores`)
  bit for bit. Tier 1's run takes 37 s against 353 s, 15 times less per formula above 900 Da, and no formula's rank
  moves. Whole tables remain out of reach above 900 Da: all of tier 1 would take 62 workers' hours, 61 of them on
  five molecules ([results](../results/formula_rank/scorer_rank.md), "The compiled pass"). Since revision 4 a hetero
  vector's mass is a plain sum, element by element; as a matrix product its last bit depended on the linear algebra
  library's threads.

```python
from pipeline.formula_rank import score, spectra
score.formula_scores(counts, spectra.spectra_of_specs(specs))   # (n, 6): explained, llr_hits, llr, deviation, log_ions, log_pairs
```

`counts` are rows over the ten elements as the stage's table holds them. The measurement and its cost by band:
[`pipeline/results/formula_rank/scorer_rank.md`](../results/formula_rank/scorer_rank.md).

Both scoring functions take `pi`, the model's probability that a peak is a fragment of the true formula (frag2's 0.6 by
default). It is a property of the spectra, and
[`pipeline/results/formula_rank/scripts/pi_estimate.py`](../results/formula_rank/scripts/pi_estimate.py) estimates it from
labelled spectra as the answers' chance-corrected hit rate: 0.92 on the competition's examples, 0.86 on tier 1's GNPS
slice, 0.53–0.98 by library on tier 2. Tier 1 rescored under 0.92 ranks the answer one to two points worse at every k
than under 0.6, and the answers it moves down are those that explain least of their spectra: one PI over spectra of
unequal quality over-penalises their misses ([results](../results/formula_rank/scorer_rank.md), "PI from the
data"). The default therefore stays, and what the reading asks for is a PI per spectrum rather than another constant.

## The stage

```sh
.venv/bin/python -I pipeline/formula_rank/stage.py --formulas build/formula_to_isomer/tier1/formula \
    --spectra build/benchmark/tier1_queries.parquet --out build/formula_to_isomer/tier1/formula_rank \
    --restrict-to build/formula_to_isomer/index/formula_keys.npy
```

It reads the enumerator's output directory (contract [`formulas/v1`](../formula/README.md#the-output-contract-formulasv1))
and the spectra file the enumerator read, and scores every formula of the table, or with `--restrict-to` only those
whose key is in a `.npy` of sorted, distinct `uint64` keys. Nothing is sampled or capped. The pipeline
([`pipeline/run.py`](../run.py)) always passes the index's `formula_keys.npy`, the formulas with at least one known
structure, because the next stage hands on only such formulas and a formula's score depends on nothing but the formula
and the molecule's spectra: scored among a restricted set it is bit for bit its score among all
(`pipeline/tests/test_formula_rank.py`; 301,037 rows of the dev tiers, below). Options: `--processes` (default: every
CPU the process may use). The spectra file must be the one the enumerator read: the enumerator records the file's
SHA-256 and the stage refuses a file with another (or an enumerator output written before the hash was recorded),
saying which to re-run. It is read for the enumerator's molecules only; adduct labels go through
`clean.adducts.norm_adduct`, as in the enumerator. `--spectra` takes the spectra step's directory
([`pipeline/spectra`](../spectra/README.md), the pipeline's first step) or a cleaned file; the peaks are read as cleaned
and never cleaned here.

### The output (contract `scores/v1`)

Under `--out`:

| file | contents |
|---|---|
| `scores.parquet` | one row per formula scored: `molecule_id` (string), `formula_key` (`uint64`), then `explained`, `llr_hits`, `llr`, `deviation`, `log_ions`, `log_pairs` (`float64`, `score.SCORES`). Sorted by `molecule_id`, then `llr` descending with NaN last, then `formula_key` ascending; (`molecule_id`, `formula_key`) is unique. `llr` is NaN when the molecule has no usable spectrum or the formula more than `score.MAX_PAIRS` pairs. A formula of the enumerator's table without a row was left out by `--restrict-to`; a molecule without rows has none in the table or none in the restriction |
| `molecules.parquet` | one row per molecule of the enumerator's `molecules.parquet`, in `molecule_id` order: `n_formulas` (in the enumerator's table), `n_scored` (rows in `scores.parquet`), `n_unscored` (of those, `llr` NaN), `n_spectra` (rows of the spectra file), `n_spectra_usable` (`spectra.spectra_of_specs`), `seconds` (the CPU time of its scoring) |
| `record.json` | written last: the configuration (the scores, the order, whether restricted, `pi`, the chance window, the prior and the other parameters of `score.py`), the inputs (the enumerator's directory and commit, the spectra file with its SHA-256, the restriction file with its SHA-256 and size), the counts (molecules without formulas or without a usable spectrum; formulas in the table, left out by the restriction, scored, unscored by reason), the timing, the git commit |

A later stage reads it with `stage.read_scores(out)`, which refuses a directory without its record, another
contract, another schema, rows out of order or a (molecule, formula) pair twice, and says what to re-run.

### What it costs (measured)

[`pipeline/results/formula_to_isomer/scripts/scoring_cost.py`](../results/formula_to_isomer/scripts/scoring_cost.py),
`scoring_cost_t{1,2}.json` there: per molecule, the stage's own CPU time on the formulas with a known structure,
against every formula of its table scored and timed one at a time (tables of at most 20,000 formulas), or a uniform
sample of 1,000 timed and scaled to the table (larger ones). CPU seconds per molecule, by consensus mass:

| tier | band (Da) | molecules | formulas (median) | with a known structure (median) | every formula: median / worst | total | restricted: median / worst | total |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | below 300 | 307 | 22 | 12 | 0.00 / 0.04 s | 0.00 h | 0.001 / 0.046 s | 0.5 s |
| 1 | 300-500 | 1,262 | 137 | 32 | 0.01 / 1.80 s | 0.01 h | 0.003 / 1.67 s | 14.2 s |
| 1 | 500-700 | 547 | 512 | 48 | 0.06 / 36 s | 0.06 h | 0.005 / 1.07 s | 12.8 s |
| 1 | 700-900 | 25 | 41,858 | 23 | 21 / 520 s | 0.58 h | 0.002 / 0.089 s | 0.3 s |
| 1 | 900 and above | 5 | 2,511,811 | 41 | 16,210 / 93,549 s | 42.78 h | 0.007 / 0.048 s | 0.1 s |
| 1 | all | 2,146 | 150 | 31 | 0.01 / 93,549 s | 43.43 h | 0.003 / 1.67 s | 28.0 s |
| 2 | below 300 | 1,114 | 23 | 12 | 0.00 / 0.04 s | 0.00 h | 0.001 / 0.014 s | 2.1 s |
| 2 | 300-500 | 1,489 | 236 | 54 | 0.03 / 1.21 s | 0.03 h | 0.006 / 1.99 s | 21.2 s |
| 2 | 500-700 | 358 | 2,174 | 126 | 0.44 / 39 s | 0.13 h | 0.018 / 1.43 s | 15.6 s |
| 2 | 700-900 | 148 | 51,970 | 70 | 35 / 3,459 s | 8.17 h | 0.012 / 0.70 s | 4.0 s |
| 2 | 900 and above | 63 | 1,015,835 | 69 | 5,484 / 175,005 s | 373.60 h | 0.019 / 0.080 s | 1.6 s |
| 2 | all | 3,172 | 152 | 37 | 0.02 / 175,005 s | 381.92 h | 0.004 / 1.99 s | 44.4 s |

- **Every formula** costs 43 CPU-hours on tier 1 and 382 on tier 2, nearly all of it on the molecules from 900 Da,
  whose tables hold a million formulas or more; the worst molecule alone takes 49 CPU-hours. Below 700 Da it would be
  affordable; the cost of the larger tables is estimated from a timed sample, the rest measured in full.
- **Restricted** to the formulas with a known structure, the stage scores 0.7 % of tier 1's formulas and 0.1 % of
  tier 2's: 28 and 44 CPU-seconds in all, a median of 3-4 ms a molecule and at most 2 s. Its wall time is 3 s and
  11 s on 28 processes, of which reading the enumerator's table is 1.2 s and 8.9 s (`restricted_stage_record` in the
  same records). A test of 2,000 molecules with tier 2's mass mix would take about half a CPU-minute to score.
- **The same scores**: every restricted row (108,557 and 192,480) equals the score of the same formula among all of its
  table's, bit for bit. Not in a record (checked by hand in review): of the rows the stage shares with the measurement
  (`scorer_rank.py`, below, run with revision 1 of `score.py`; 102,560 and 175,793 rows), cast to float32, all equal
  the scores it stored except 4 and 2 rows whose `llr` or `deviation` differ in float32's last place.

## The measurement script

The scorer was measured over the enumerator's table by a results script, which scores a molecule with more than
10,000 formulas on its answer and a uniform sample of 10,000 and is not the pipeline's path:

```sh
.venv/bin/python -I pipeline/results/formula_rank/scripts/scorer_rank.py score --tier 1 --scorer peaks   # build/formula/scores/peaks/tier1
.venv/bin/python -I pipeline/results/formula_rank/scripts/scorer_rank.py read  --tier 1 --scorer peaks   # pipeline/results/formula_rank/scorer_rank_peaks_t1.*
```

It reads the enumerator's output (`build/formula/tier<N>`) and its recall reading
(`pipeline/results/formula/recall_t<N>.csv`, for the molecules whose answer is in the table).

## Tests

`pipeline/tests/test_formula_rank.py` (23; the legacy formula scorer's own tests are
`legacy-pipeline/tests/test_formula.py`): `pipeline/formula/elements.py` and `spectra.py` equal the legacy formula
scorer's tables, spectra and targets; the pairs of eleven formulas expand to
exactly the committed scorer's ion space; the hits agree with the committed scorer's `explained`; the deviation term
rewards an exact match over one 4 mDa off and the chance term a sparse formula over a dense one explaining the same
peaks; under `window=5` the chance term is the Poisson probability from the exact ion count within the window and the
default Dalton density differs from it; the repaired chance model grows with what is explained where the committed one falls; a match across a
Dalton's edge counts its ion in the chance term; `pi` is a parameter of the likelihood (every miss is worth log(1 − pi)
and a hit grows with pi); the cap, a missing spectrum and bad counts give NaN; the phase search agrees with a brute-force search over the ions, wrap-around
included, and the Dalton histogram's error is measured; the compiled pass gives the reference's scores bit for bit (light, heavy and halogen-rich formulas, three carriers, wrapped phases, both chance terms, the prior, the caps); the density prior is one exact term per formula (`prior` × the log of the ion count off `llr_hits` and `llr`, nothing else moved, 0 by default). The stage: restricted to every third formula and scored in chunks of 7 on two processes, each row equals the same
formula's row scored among all, all six scores bit for bit; a molecule without a usable spectrum has NaN rows and is
counted; the `scores/v1` schema, order and counts; a restriction file that is not sorted distinct `uint64` keys is
refused and leaves no record.
