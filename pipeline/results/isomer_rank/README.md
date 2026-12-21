# Measurements for the isomer re-ranking stage

**Since 12 November 2026** the isomer stage hands on by its cut by share in place of a fixed 20 formulas, and this
stage's weights were fitted again on those lists. Regenerated with them: `fit.json`, `fit_tier1.json`, `recall_t{1,2}`
and [recall.md](recall.md). **Everything else on this page and beside it** (`tier1.md` and its readings, the dry runs,
the check of every guess, the library diagnosis, the board predictions, the baselines behind the design) **was measured
on the fixed cut of 20 with the weights of that time and is kept as dated measurements.** The change read on the
evaluation datasets: [../formula_to_isomer/posterior_cut.md](../formula_to_isomer/posterior_cut.md); the current
pipeline on them: [../evaluation/pipeline_readings.md](../evaluation/pipeline_readings.md). The sets named here are the
legacy dev tiers; the [legacy recall page](../README.md) says what "tier 1", "tier 2" and "test-like" are.

Two kinds of record. **The stage's own** (built 10 November 2026 as tier 0 of the design note, and on 11 November
tier 1 beside it: the [package](../../isomer_rank/README.md)): its readings on the dev sets, its fitted weights, its
reference file, tier 1's port checks, readings, bars and time, dry runs of the whole submission and the check of every
guess. **The measurements behind the design** ([isomer
re-ranking](../../docs/isomer-reranking.md)), made before the stage existed: the index's documentation mix, a
spectrum-blind baseline on the candidates, the earlier stages by ion mode. Tier 1 is read without its held-out slice
(`legacy-pipeline/benchmark/frozen/final_slice_t1.txt`) everywhere: the candidates were made with `--exclude`, the
answers and the query metadata are filtered as the files are read, and a stage output that holds a held-out molecule is
refused.

```sh
.venv/bin/python -I pipeline/isomer_rank/fit.py                                 # fit.json, weights.py, the dev weights
.venv/bin/python -I pipeline/isomer_rank/cosine_cache.py --tier 1               # tier 1: the dev cosines (7 min; tier 2 18 min)
.venv/bin/python -I pipeline/isomer_rank/cosine_cache.py --tier 2
.venv/bin/python -I pipeline/isomer_rank/fit.py --tier 1                        # fit_tier1.json, weights.py's TIER1, the dev weights (5 min)
.venv/bin/python -I pipeline/isomer_rank/recall.py all --tier 1                 # recall_t1.{csv,json}, recall.md (tier 0 and tier 1)
.venv/bin/python -I pipeline/isomer_rank/recall.py all --tier 2                 # recall_t2.{csv,json}, recall.md
.venv/bin/python -I pipeline/results/isomer_rank/scripts/tier1_readings.py      # tier1_readings.json, tier1_readings_t{1,2}.csv, tier1.md (70 s)
.venv/bin/python -I pipeline/results/isomer_rank/scripts/structure_form.py      # structure_form.json (2 min)
.venv/bin/python -I pipeline/results/isomer_rank/scripts/timing_tier1.py        # timing_tier1.json, bar G (4 min on 4 CPUs)
.venv/bin/python -I pipeline/results/isomer_rank/scripts/dry_run.py --tier 0    # dry_run.json; nothing is uploaded
.venv/bin/python -I pipeline/results/isomer_rank/scripts/dry_run.py --tier 1 --out build/submission_tier1 \
    --zip-out build/submission_tier1_codezip                                    # dry_run_tier1.json (4 CPUs); nothing is uploaded
.venv/bin/python -I pipeline/results/isomer_rank/scripts/check_guesses.py --submission build/submission/submission.csv \
    build/submission_codezip/submission.csv build/submission_tier1/submission.csv build/submission_tier1_codezip/submission.csv \
    --ranked build/submission/isomer_rank build/submission_tier1/isomer_rank build/formula_to_isomer/tier{1,2}/isomer_rank_*
.venv/bin/python -I pipeline/results/isomer_rank/scripts/query_state.py         # query_state.json
.venv/bin/python -I pipeline/results/isomer_rank/scripts/library_diagnosis.py   # library_diagnosis.json; about 6 min
.venv/bin/python -I pipeline/results/isomer_rank/scripts/documentation_mix.py   # 14 s; reads the index's flags and counts
.venv/bin/python -I pipeline/results/isomer_rank/scripts/prior_baseline.py      # 4 min; reads the dev tiers' candidates
.venv/bin/python -I pipeline/results/isomer_rank/scripts/by_ion_mode.py         # 1 s; reads the isomer stage's recall records
```

*Note of 14 November 2026:* the commands above are those of the day. The ranking stage's tiers became named sets of
weights ([the table](../../isomer_rank/README.md#the-sets-of-weights)): `fit.py` now takes `--fit formula-only` where it
took no option, and `--fit ranker` where it took `--tier 1`; `dry_run.py` takes `--weights formula-only` and `--weights
ranker` where it took `--tier 0` and `--tier 1`. The `--tier 1` and `--tier 2` of `cosine_cache.py` and `recall.py`
name the legacy dev sets and are unchanged.

| file | what it holds |
|---|---|
| `recall_t{1,2}.json`, `recall_t{1,2}.csv` | The stage's dev readings (`pipeline/isomer_rank/recall.py`): per set and reading (library off at q = 0.15, 1/3 and 0.50; no public spectrum; with public spectra; and the three in tier 1, each with its paired difference from tier 0), hit@1, hit@5, hit@25 and MRR@25 with bootstrap intervals; by the answer's PubMed stratum and re-weighted to `coconut_no_library`; by ion mode; the promotions; each run's configuration, counts and seconds. The `.csv`: one row per molecule, the answer's place and library cosine in each run. |
| [`recall.md`](recall.md) | The tables of those two records, written by `recall.py`. |
| `fit.json` | The fit of `a` and `λ` (`pipeline/isomer_rank/fit.py`): at each q, on all the fit's molecules and on each of 5 cross-fitting folds' complements, with the spread; the shipped weights. |
| `fit_tier1.json` | Tier 1's fits (`fit.py --tier 1`): a, λ and b for the shipped configuration (the archive's adduct weights, q = 1/3), at q = 0.15 and 0.50, with a plain mean, with the adduct weights re-fitted jointly (their values per fold), and for the blind cosine; each on all the fit's molecules and on each fold's complement; the caches and the checkpoint's SHA-256. |
| `tier1_readings.json`, `tier1_readings_t{1,2}.csv` | Tier 1 against tier 0 (`scripts/tier1_readings.py`): per set and reading, every configuration (tier 0 and tier 1 at three q, b halved and doubled, the plain mean, the re-fitted adduct weights, the blind control with tier 1's weights and fitted for itself, formula order), paired against tier 0 and against tier 1; tier 1 by PubMed stratum, re-weighted, by ion mode and by an [M+H]+ or [M−H]− spectrum; the answer's rank within its formula under the cosine alone; the library rule's variants under tier 1's order; bars C to G; the check that the places equal the stage's own runs. The `.csv`: one row per molecule, its place under every configuration. |
| [`tier1.md`](tier1.md) | The tables of `tier1_readings.json`. |
| `structure_form.json` | Which SMILES the archived ranker's fingerprints came from (training positives, negatives, the archive's predictions) against the index's: identical fingerprints by tier, the examples that differ, and what the training positives' form does to the cosine of the answers and of the other candidates. |
| `timing_tier1.json` | Bar G: tier 1's term on the test-like slice on 4 pinned CPUs (4 torch threads, 4 fingerprint processes), its rates, and the projection to 400 molecules, 1,500 spectra and 2.27 M candidates, here and at the archive's Kaggle rates. |
| `dry_run_tier1.json` | The whole submission in tier 1 on the public test file, from the checkout and from `code.zip` on 4 CPUs with scipy blocked and RDKit from the cp312 wheel installed offline by the notebook's own function: the seconds of each stage and of the spectral term, the counts, the two files' hashes. |
| [`shuffle_probe.md`](shuffle_probe.md), `shuffle_probe.json` | The shuffle probe of 11 November 2026: tier 1's 25 guesses per molecule submitted in a seeded random order, so that the public score divided by 0.1526 estimates the share of hidden-test molecules with the answer among the 25. Its check on the public test file, the expectation written before the submission, the result (0.083, a hit@25 of about 0.54, standard error 0.055 to 0.078) and what follows for the share of the test in no database. |
| `reference_record.json` | A copy of `build/isomer_rank/reference/record.json`: the reference file's source, the key check, the counts, the files' hashes, the build time. |
| `dry_run.json` | The whole submission on the public test file from the checkout and from `code.zip` with RDKit, scipy and torch blocked: the seconds of each stage, the counts, the two files' hashes. |
| `guesses_check.json` | Every guess of that submission and the first 25 of each molecule of the ten dev outputs, parsed with RDKit: unparsed guesses, keys repeated within a molecule, stored keys that differ from the key computed from the SMILES. |
| `query_state.json` | The dev tiers' query spectra against their rows of the cleaned table: identical, and how many a second cleaning would change (why the spectra step passes the dev query files through). |
| `library_diagnosis.json` | Why the library rule misses bars A and B: the readings under the per-molecule hidings and under the legacy conditions' (from every molecule at once), at cut-offs 0.50 to 0.95, per set; on the test-like slice with public spectra, the stage's rule against the best cosine and against the legacy anchor's order (every hit by its best cosine); the wrong candidates put first without a public spectrum (their formula, whether they are dev molecules, their libraries, their cosines, what the affected molecules lose). For information: nothing is tuned on it. |
| `documentation_mix.json` | The share of the index's entries with 0, 1-9, 10-99 and 100 or more PubMed records, for the entries without a library spectrum that are in COCONUT, that carry any biological annotation, and that are in PubChem only. |
| `prior_baseline.json` | By dev set and by order: hit@1, hit@5, hit@25 and MRR@25 of each molecule's candidates (`candidates/v1`) ordered without reading a spectrum; the same by the answer's PubMed stratum and re-weighted to each population's mix; the ceilings of a perfect order within the formula; how the first 25 places are shared between the formulas; the fitted weights. |
| [`prior_baseline.md`](prior_baseline.md) | The tables of that record, written by the script. |
| `prior_baseline_t{1,2}.csv` | One row per dev molecule: its set, the answer's formula rank, flags and counts, and its place under each order. |
| `by_ion_mode.json` | The stages built so far by ion mode and adduct: per dev set, how often the answer's formula is first and among the 20 for molecules with positive spectra only, negative only, or both, and with neither an [M+H]+ nor an [M−H]− spectrum; and how many molecules carry each of the test's ten adducts. |

## What tier 1 reads (11 November 2026)

Tier 1 adds b times the archived contrastive ranker's cosine (a = 1.592, λ = 0.0119, b = 24.43, cross-fitted per
molecule; [`tier1.md`](tier1.md), [`fit_tier1.json`](fit_tier1.json)). MRR@25, tier 0 → tier 1, paired difference [95 %
interval]:

| set | library off | no public spectrum | with public spectra |
|---|---|---|---|
| **tier 1, test-like** (188) | 0.749 → 0.572, −0.177 [−0.244, −0.109] | 0.635 → 0.504, −0.131 [−0.188, −0.074] | 0.847 → 0.811, −0.037 [−0.072, −0.002] |
| GNPS uploads in a database (948) | 0.407 → 0.491, +0.084 [+0.055, +0.114] | 0.386 → 0.467, +0.081 [+0.053, +0.107] | 0.767 → 0.743, −0.025 [−0.042, −0.007] |
| … B: in PubChem only (242) | 0.006 → 0.192, +0.185 [+0.149, +0.224] | 0.006 → 0.183, +0.177 [+0.142, +0.211] | 0.677 → 0.698, +0.020 [+0.009, +0.036] |
| **tier 2, all** (3,172) | 0.415 → 0.551, +0.136 [+0.120, +0.152] | 0.390 → 0.512, +0.122 [+0.107, +0.137] | 0.798 → 0.812, +0.014 [+0.008, +0.021] |

- **Bars**: C held (answers with fewer than 10 PubMed records: tier 2 +0.319 [+0.297, +0.342], the annotated GNPS uploads
  +0.328 [+0.256, +0.396]); **D not held** (test-like −0.177 [−0.246, −0.112]); E held (B 0.192; A costs nothing between
  q = 0.15 and 1/3); F held (+0.096 [+0.061, +0.135] over formula order on the test-like slice); G held (19.3 min
  projected at Kaggle's speed from the test-like slice; the public test file's 3.65 M distinct candidates in
  `dry_run_tier1.json` at the same rates: 27.4 to 30.7 min with 1,500 spectra and the other stages). The blind control keeps none of C's gain (−0.145 and −0.170 with tier 1's weights,
  −0.043 and −0.026 fitted for itself). Tier 0 stays the default: the shipping rule needed C and D.
- **Where the gain is**: answers with few or no PubMed records (tier 2: 0.152 → 0.660 with none, 0.306 → 0.497 with
  1-9) and PubChem-only answers; re-weighted to COCONUT's mix tier 2 reads 0.174 → 0.578. **Where it costs**: answers
  with 100 or more records (tier 2 0.838 → 0.666, test-like 0.883 → 0.613), molecules without an [M+H]+ or [M−H]−
  spectrum (test-like 13: 0.949 → 0.451), and with public spectra, where only unpromoted answers can move.
- **The port reproduces the archive** bit for bit on embeddings and per-pair cosines (the tests), and within the
  formula among annotated candidates the cosine alone reads MRR 0.593 on tier 2 and 0.672 on the annotated GNPS uploads,
  the archive's 0.59 and 0.65. The index's SMILES give the archive's prediction form's fingerprint for 99.7 % of
  sampled candidates (`structure_form.json`).
- **The library rule under tier 1's order** (side reading): the best spectrum's cosine at 0.7 reads +0.102 [+0.065,
  +0.142] with public spectra on the test-like slice and costs 0.050 without; on tier 2 +0.008 and −0.082. Nothing
  changed.

## What the stage reads, tier 0 (10 November 2026)

MRR@25 [95 % interval] over every molecule of the set (`recall_t{1,2}.json`; all four columns, the strata and the
modes are in [recall.md](recall.md)):

| set | molecules | 1. library off | 2. no public spectrum | minus library off | 3. with public spectra: molecules read | MRR@25 |
|---|---:|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 188 | 0.749 [0.697, 0.801] | 0.635 [0.583, 0.687] | −0.114 [−0.146, −0.082] | 188 | 0.847 [0.805, 0.885] |
| tier 1, GNPS uploads in a database | 948 | 0.407 [0.381, 0.435] | 0.386 [0.358, 0.413] | −0.021 [−0.028, −0.015] | 818 | 0.767 [0.737, 0.793] |
| … A: in COCONUT or a biological source | 706 | 0.545 [0.514, 0.574] | 0.516 [0.486, 0.547] | −0.029 | 654 | 0.790 [0.761, 0.818] |
| … B: in PubChem only | 242 | 0.006 [0.003, 0.010] | 0.006 [0.003, 0.009] | −0.000 | 164 | 0.677 [0.610, 0.745] |
| tier 1, GNPS uploads in no database | 1,010 | 0 | 0 | 0 | 5 | 0 |
| **tier 1, all** | 2,146 | 0.246 [0.229, 0.261] | 0.226 [0.210, 0.241] | −0.019 [−0.024, −0.015] | 1,011 | 0.778 [0.753, 0.801] |
| **tier 2, all** | 3,172 | 0.415 [0.400, 0.430] | 0.390 [0.377, 0.404] | −0.025 [−0.029, −0.021] | 3,148 | 0.798 [0.785, 0.810] |

- **The library rule against the design's bars.** Bar A (test-like molecules with a reference left: MRR ≥ 0.90, first
  for ≥ 85 %) reads 0.847 and 77.7 %: 133 of the 188 answers are promoted, and 24 molecules are headed by a wrong
  promotion. Bar B (the rule's cost on test-like molecules without a public spectrum: no more than 0.05) reads 0.114
  [0.082, 0.146]: 59 of the 188 molecules have a wrong candidate at a mean cosine of 0.7 or more, and it heads their
  list. Neither holds. Every molecule is read with only its own answer's spectra hidden, so a wrong promotion is a
  candidate of another key, under one of the 20 formulas, whose own reference spectra match the query at 0.7 or more.
- **Why: neither the port nor the dev hiding** (`library_diagnosis.json`).
  - *The hiding.* Hiding as the legacy conditions did, from every molecule at once (class 2: every spectrum of the
    tier's molecules; class 1: every query spectrum and twin), reads the test-like slice exactly as the per-molecule
    hiding does at 0.7: 0.635 with 59 wrong first places, 0.847 with 24. None of the 59 is another tier-1 dev
    molecule; 58 are isomers of the answer's own formula whose reference spectra come from public libraries (34 from
    several, 11 from pluskal_ms2 alone, 7 gnps, 3 massbank, 2 riken, 1 spectraverse, 1 enveda-180; 2 have an
    enveda-np-examples spectrum), at a mean cosine of 0.70 to 0.99 (median 0.80). Elsewhere the per-molecule hiding is
    the stricter: molecules headed by a wrong promotion 430 against 184 on tier 1 (the GNPS uploads 114 against 85),
    655 against 584 on tier 2, for 0.001 to 0.004 of MRR. It is the honest stand-in for the test, where a molecule
    sees every public spectrum, other dev molecules' among them.
  - *Bar A* was set from the legacy anchor `cosine_library` (0.927, first for 88.2 %, on the 245 NP examples, the
    held-out ones among them), which orders every hit by its **best** cosine over the query spectra. On these
    candidates that order reads 0.925 and 88.3 %: the cosine and the reference file reproduce it. The rule the design
    specified, the legacy merge's **mean** cosine at 0.7, reads 0.847; the best cosine at 0.7 reads 0.916 and 87.8 %.
    The bar compared the rule with another statistic.
  - *Bar B* was the legacy merge's cost against its window order, which read about 0.53 on the NP examples. The
    spectrum-blind score here puts the answer first for 64 % of the slice, so a wrong promotion costs more: the 59
    molecules read 0.700 with the library off (first for 55.9 %) and 0.336 with it.
  - *The cut-off* (not re-tuned), MRR@25 with no public spectrum / with public spectra: test-like 0.521 / 0.884 at
    0.50, 0.635 / 0.847 at 0.70, 0.695 / 0.818 at 0.80, 0.742 / 0.768 at 0.90, 0.748 / 0.748 at 0.95; tier 2 0.361 /
    0.826, 0.390 / 0.798, 0.401 / 0.748, 0.409 / 0.630, 0.413 / 0.535.
- **Re-weighted to COCONUT's documentation mix**, library off: 0.174 on tier 2 (n_eff 1,003), 0.248 on the GNPS uploads
  A (110), 0.005 on B (196); the test-like slice has 6 answers without a PubMed record and n_eff 9.
- **q**, library off, moves the test-like slice 0.740 / 0.749 / 0.750 and tier 2 0.409 / 0.415 / 0.418 at 0.15 / 1/3 /
  0.50; the PubChem-only GNPS uploads stay at 0.006 to 0.007.
- **The weights** (`fit.json`): a = 3.645 and λ = 0.093 on 3,772 molecules; between the 5 folds a moves 3.47 to 4.03, λ
  0.089 to 0.096.

## What the design measurements say

**The documentation mix** (`documentation_mix.json`). Of COCONUT's 443,273 structures without a library spectrum,
78.9 % have no PubMed record, 19.8 % have 1 to 9, 1.1 % have 10 to 99 and 0.2 % have 100 or more. The dev answers are
nothing like that: the test-like slice's answers have a median 505 PubMed records, and 125 of its 185 answers among the
candidates have 100 or more. `patent_count` is PubChemLite's: no entry outside PubChemLite has one.

**The spectrum-blind baseline** (`prior_baseline.json`; MRR@25 over every molecule of the set, an answer that is not
among the candidates counted as a miss):

| order | tier 1, test-like (188) | GNPS uploads, annotated (706) | GNPS uploads, PubChem only (242) | tier 2 (3,172) |
|---|---:|---:|---:|---:|
| `index`: the formula's rank, then the key (what `submission.py` writes today) | 0.011 | 0.007 | 0.007 | 0.016 |
| `formula_bio`: the formula's rank, then annotated first | 0.107 | 0.081 | 0.005 | 0.105 |
| `formula_bio_lit`: the formula's rank, then annotated first, then the literature counts | 0.557 | 0.339 | 0.020 | 0.268 |
| `flat_bio_pop`: annotated first, then the counts, over all 20 formulas at once | 0.739 | 0.594 | 0.010 | 0.391 |
| `fitted`: one linear score, four weights fitted freely on the other tier | 0.765 | 0.582 | 0.007 | 0.418 |
| `class_prior_q30`: the design's score with its spectral term off | 0.737 | 0.523 | 0.006 | 0.423 |
| a perfect order within the formula, formulas in strict order | 0.815 | 0.519 | 0.348 | 0.614 |
| a perfect order within the formula, one candidate per formula in turn | 0.868 | 0.607 | 0.480 | 0.696 |

- **The order of today's submission is worth 0.011 on the test-like slice**; the public board gave it 0.010
  ([deploy](../../deploy/README.md)).
- **The index's columns alone rank the well-documented answers.** `class_prior_q30` puts the answer first for 61.7 %
  of the test-like slice and within 25 for 95.7 %.
- **That is a property of the dev answers.** By the answer's PubMed records, `class_prior_q30` reads on tier 2: 0.147
  with none (651 molecules), 0.304 with 1 to 9 (955), 0.569 with 10 to 99 (608), 0.862 with 100 or more (709).
  Re-weighted to the mix of COCONUT's structures without a library spectrum it reads 0.170 on tier 2 and 0.243 on the
  annotated GNPS uploads; the test-like slice has 6 answers without a PubMed record and cannot be re-weighted.
- **An answer that is in PubChem only gets nothing from any order here** (0.003 to 0.043): nothing in the index tells
  it from its formula's other undocumented isomers.
- **One score over all 20 formulas beats the formula's rank followed by a score within the formula**, on the same
  information: `class_prior_q30` minus `formula_bio_lit` is +0.180 [+0.132, +0.231] on the test-like slice, +0.184 on
  the annotated GNPS uploads and +0.156 on tier 2. It gives the first formula a mean 14 to 15 of the first 25 places
  where the strict order gives it 20.
- **The formula stages are no worse in negative mode** (`by_ion_mode.json`). On the test-like slice the answer's
  formula is first for 84.6 % of the 13 molecules with negative spectra only, 79.1 % of the 91 with both modes and
  81.0 % of the 84 with positive only; on tier 2, 69.0 % (368), 61.5 % (1,458) and 55.5 % (1,346). The test-like
  slice has no molecule with an [M−H2O−H]− spectrum and 4 with an [M+Cl]− one.
- **A weight fitted on the dev answers' flags measures how the tier was built.** The free fit gives `annotation` a
  weight of 9.64 on tier 2, whose molecules are all in COCONUT by construction, and 3.68 on tier 1.
