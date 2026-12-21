# Analogues among the batch's own queries (17 November 2026)

Script: [`scripts/batch_analogues.py`](scripts/batch_analogues.py). Record: [`batch_analogues.json`](batch_analogues.json).
The term: [`pipeline/isomer_rank/batch_term.py`](../../isomer_rank/batch_term.py). The set of weights:
`ranker-glacier-fragments-analogues-batch` (a candidate, not the default).

**The result.** A test file is one laboratory's batch of molecules, and such batches hold series. A new term lets the
molecules of one run inform each other: when two queries' spectra match under a mass shift, each candidate of one query
gains credit for its structural likeness to the other query's first candidate. On the external check, read once, it
gains a little on every row and loses on none. On CASMI 2022 transfer's key row (never seen by the ranker, no reference
spectrum left, annotated answer; 172 molecules), board-like MRR@25 moves by +0.013 [+0.004, +0.025] (18 molecules up,
4 down). On the PubChem-only answers of the same stratum (201) it moves by +0.002 [−0.001, +0.005]. The forecast by the
protocol's rule is 0.412 to 0.416 against the board's 0.409, inside the board's noise of 0.03. The term is a second pass
of the ranking stage, turned on by a new named set; the default set and its output are unchanged.

## 1. The premise (no rank read)

Each molecule's batch relatives: the other molecules of its batch whose spectra match under a mass shift, by the
analogue search's own measure (`analogue.py`: the entropy similarity over peaks matched directly or shifted by the
precursor difference, spectra of one polarity, neutral masses within 200 Da, at least 4 matched peaks). Batches:
Enveda natural products (one), TIMS Bench plant standards (one), each source library of Public natural products, CASMI
2022 transfer and CASMI 2017 (pairs form only between spectra of one ionisation mode), GNPS timsTOF stress (the
never-seen molecules of folds 0 to 4 in six random batches of up to 400) and the public test
file (`data/competition/test.parquet`, its cleaned spectra from the dry run; its answers are not known here, so only
the first columns are read). The answers' closeness is the Morgan Tanimoto (radius 2, 2,048 bits) of the best
relative's answer, against 4,000 random pairs of the same batches. No pair of two molecules of one identity group (the
evaluation build's identity registry) was found in any batch, so none was left out.

| batch | molecules | relative at 0.3 | at 0.5 | at 0.7 | best relative at 0.5: median Tanimoto of the answers | random pairs: median (95th percentile) | answers above the random 95th percentile, share of all molecules |
|---|---:|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 171 | 88 % | 57 % | 23 % | 0.34 | 0.10 (0.21) | 37 % |
| TIMS Bench plant standards | 17 | 76 % | 47 % | 0 % | 0.22 | 0.11 (0.22) | 24 % |
| Public natural products (by library) | 3,332 | 86 % | 69 % | 38 % | 0.40 | 0.15 (0.59) | 22 % |
| CASMI 2022 transfer | 468 | 70 % | 49 % | 25 % | 0.25 | 0.10 (0.24) | 24 % |
| CASMI 2017 | 164 | 68 % | 45 % | 13 % | 0.31 | 0.12 (0.28) | 24 % |
| GNPS timsTOF stress, never seen, batches of 400 | 2,341 | 72 % | 44 % | 24 % | 0.56 | 0.11 (0.40) | 30 % |
| the public test file | 400 | 93 % | 59 % | 15 % | not known | not known | not known |

The premise holds: in every batch more than 15 % of the molecules have a relative whose answer is closer than the 95th
percentile of random pairs. The public test file has as many relatives as Enveda natural products.

## 2. The term

For molecule A, each of its 10 best batch relatives B (similarity s) and each candidate c among A's first 100 by the
default set's score (library off):

    K(c)     = the mean of the 3 largest values over B of s^3 * T(c, B's first candidate)
    batch(c) = log((0.05 + K(c)) / (0.05 + the mean of K over c's formula among A's first 100))
    score(c) = the default score + ba * batch(c)

T is the Morgan Tanimoto, 1 for the same key. No answer of B is read: only its candidates and scores, as on the test.
The relatives may be of any fold, as unlabelled queries are on the test. ba is fitted by the conditional log-likelihood
of the answer among the shortlisted candidates of its formula, every other weight held (fit.py's comparison set is the
formula and class; the runs do not hold the class), cross-fitted by fold on folds 0 to 4 of Enveda natural products
(168), TIMS Bench plant standards (17) and the never-seen molecules of Public natural products (844). The harness reads
the default set's library-off runs of the branch `pubchem-only-share` and gives every place of that reading at ba = 0
(0 places differ over 1,029 development molecules, 2,341 of GNPS timsTOF stress, 468 and 164 on the external check).

## 3. The development folds

Paired by molecule against the default set, cross-fitted, 95 % bootstrap intervals. "Alone" is the term alone inside
the answer's formula on Enveda natural products: the answer's median place among the shortlisted candidates of its
formula (a median of 99 of them) and the share first. The existing analogue term alone reads 2.5 and 0.31 there.

| variant | ba | Enveda, no reference | Enveda, board-like | pooled, no reference | pooled, board-like | alone | rank correlation with the analogue term |
|---|---:|---|---|---|---|---|---:|
| expected (softmax T 1), best relative | 1.68 | +0.0014 [−0.0111, +0.0139] | +0.0064 [−0.0005, +0.0159] | +0.0038 [−0.0010, +0.0086] | +0.0022 [−0.0014, +0.0059] | 12.3 / 0.11 | 0.50 |
| expected T 1, mean of best 3 | 2.66 | +0.0050 [−0.0053, +0.0162] | +0.0074 [+0.0000, +0.0178] | +0.0054 [+0.0006, +0.0101] | +0.0021 [−0.0022, +0.0060] | 10.5 / 0.14 | 0.55 |
| expected T 3, best | 2.15 | +0.0068 [+0.0004, +0.0160] | +0.0059 [−0.0001, +0.0149] | +0.0039 [−0.0002, +0.0081] | +0.0017 [−0.0019, +0.0052] | 10.5 / 0.13 | 0.52 |
| expected T 3, mean of best 3 | 3.32 | +0.0035 [−0.0000, +0.0100] | +0.0030 [−0.0001, +0.0090] | +0.0042 [+0.0002, +0.0083] | +0.0024 [−0.0011, +0.0060] | 10.0 / 0.13 | 0.56 |
| first candidate, best | 1.42 | +0.0032 [−0.0094, +0.0155] | +0.0080 [+0.0010, +0.0179] | +0.0032 [−0.0019, +0.0085] | +0.0016 [−0.0023, +0.0055] | 12.8 / 0.11 | 0.47 |
| **first candidate, mean of best 3 (chosen)** | 2.04 | +0.0065 [−0.0039, +0.0182] | +0.0084 [+0.0010, +0.0189] | +0.0057 [+0.0013, +0.0100] | +0.0026 [−0.0010, +0.0062] | 10.0 / 0.14 | 0.54 |
| expected T 1 + substructure credit on B's first 5, best | 1.61 | −0.0011 [−0.0145, +0.0124] | +0.0067 [−0.0005, +0.0163] | +0.0038 [−0.0011, +0.0088] | +0.0028 [−0.0009, +0.0067] | 11.0 / 0.12 | 0.50 |
| expected T 1, best, not centred | 5.33 | +0.0073 [+0.0004, +0.0169] | +0.0070 [+0.0000, +0.0169] | +0.0055 [+0.0016, +0.0095] | +0.0031 [−0.0002, +0.0064] | 12.3 / 0.11 | 0.44 |
| expected T 1, mean of best 3, not centred | 6.28 | +0.0035 [+0.0000, +0.0100] | +0.0030 [+0.0000, +0.0089] | +0.0035 [+0.0006, +0.0066] | +0.0015 [−0.0011, +0.0043] | 10.5 / 0.14 | 0.50 |
| first candidate, mean of best 3, not centred | 5.94 | +0.0045 [+0.0003, +0.0119] | +0.0040 [+0.0000, +0.0109] | +0.0044 [+0.0012, +0.0078] | +0.0021 [−0.0006, +0.0050] | 10.0 / 0.14 | 0.48 |

The rule of choice, written after the first eight variants and before the last two: the largest mean of the four
cross-fitted gains in the table, and the simpler variant within 0.0005. "First candidate, mean of best 3" (+0.0058)
and "expected T 1, best, not centred" (+0.0057) tie; the first needs no temperature. Over the 665 development molecules
with a relative at 0.5 it reads +0.0094 [+0.0028, +0.0159] (no reference). The development datasets hold one
PubChem-only answer.

**Diagnoses (the chosen variant).**

- *The ceiling.* With each relative's true answer in place of its first candidate (a diagnosis only: it reads B's
  answer, which the test does not give), the gain is +0.0064 [+0.0008, +0.0122] pooled and +0.0133 [+0.0039, +0.0251] on
  Enveda (no reference), and the term alone places the answer at a median of 10 of 99, first for 15 %. Pooled, the
  term with the first candidate gets most of that ceiling (+0.0057); on Enveda about half (+0.0065). The ceiling is low
  because a relative's answer is close to many isomers of the answer's formula, not to the answer alone.
- *A second iteration* (each relative's first candidate taken after the first iteration's term): pooled +0.0037,
  Enveda +0.0060 (no reference). No gain over one iteration.
- *The batch size.* Each batch split at random into batches of n (5 seeds), every molecule read, ba held:

  | n | share with a relative at 0.5 | pooled, no reference | Enveda, no reference | Enveda, board-like |
  |---:|---:|---:|---:|---:|
  | 25 | 19 % | +0.0014 | +0.0006 | +0.0016 |
  | 50 | 27 % | +0.0010 | −0.0001 | +0.0010 |
  | 100 | 38 % | +0.0025 | +0.0041 | +0.0051 |
  | 171 | 48 % | +0.0035 | +0.0065 | +0.0084 |
  | 400 | 57 % | +0.0033 | +0.0065 | +0.0084 |

  The gain grows with the batch up to about 170 molecules. The hidden test is about 400 molecules, and the public test
  file has 59 % of its molecules with a relative at 0.5.

**The guard** (the protocol's section of 13:40; read before the external check, never fitted on): GNPS timsTOF stress,
the 2,341 never-seen molecules of folds 0 to 4 in random batches of 400, board-like: every answer +0.0003 [−0.0007,
+0.0014]; annotated answers (1,841) −0.0001 [−0.0004, +0.0003]; PubChem-only answers (500) +0.0018 [−0.0026, +0.0062].
No warning.

## 4. The external check (read once, the chosen variant at ba = 2.0404)

Board-like (twins hidden), paired by molecule against the default set. CASMI 2022 transfer is one batch per ionisation
mode; 49 % of its molecules have a relative at 0.5.

| CASMI 2022 transfer | n | default set | with the term | difference | up / down |
|---|---:|---:|---:|---|---|
| key row: never seen, no reference spectrum left, annotated answer | 172 | 0.3784 | 0.3912 | +0.0128 [+0.0035, +0.0247] | 18 / 4 |
| the same, with a batch relative | 93 | 0.4104 | 0.4339 | +0.0235 [+0.0061, +0.0441] | 15 / 4 |
| PubChem-only answers of the same stratum | 201 | 0.2671 | 0.2686 | +0.0015 [−0.0014, +0.0048] | 17 / 4 |
| the same, with a batch relative | 108 | 0.2669 | 0.2712 | +0.0042 [+0.0009, +0.0097] | 15 / 2 |
| the whole stratum (never seen, no reference spectrum left) | 373 | 0.3184 | 0.3252 | +0.0067 [+0.0022, +0.0126] | 35 / 8 |
| the whole dataset | 468 | 0.4132 | 0.4185 | +0.0053 [+0.0016, +0.0099] | 35 / 8 |
| CASMI 2017, the whole dataset | 164 | 0.7082 | 0.7120 | +0.0038 [−0.0007, +0.0116] | 5 / 4 |

The forecast by the protocol's rule (the board has moved by 0.26 to 0.57 of the key row's gain): 0.412 to 0.416
against 0.409, under the board's noise of 0.03. The manager's regression over the ten scored pipelines (not the
repository's rule), 0.44 × key-row change + 0.63 × PubChem-only change: +0.007.

**On top of the integration branch's combined set** (development only; no external dataset read). The harness
reproduces the reading of `ranker-mean-of-three-glacier-fragments-substructure-npshare-before` on the branch
`exp-combined` (0 places differ), whose runs hold Enveda natural products and TIMS Bench plant standards only. With ba
held at 2.0404, Enveda natural products (168, folds 0 to 4) reads +0.0080 [−0.0027, +0.0207] no reference (9 up, 2
down) and +0.0038 [−0.0059, +0.0149] board-like (`additivity`). On the default set the same rows read +0.0065 and
+0.0084: the term adds about as much on top of the combined set, whose substructure analogue term it does not repeat.
ba refitted on those two datasets alone is 3.34; it was not used.

## 5. The stage

`batch_term.py` is a scorer of a second pass: the stage combines the score with every other scorer, orders it with the
library off, takes each molecule's first 100 rows and each molecule's first candidate from that order, computes the
relatives among the run's molecules and the term, and combines again (`stage.py`; `combiner.SECOND_PASS`). The column
`analogue` holds an × ana + ba × batch. The set `ranker-glacier-fragments-analogues-batch` is the default set's
weights and constants with ba and the term's rule (written by `batch_analogues.py set` from the record); the stage
refuses it when `batch_term.RULE` changes. A set without ba computes nothing new.

**What changed in the stage's assumptions.** With the batch set a molecule's ranking depends on the other molecules
of the run: the run is the batch. Every other set keeps each molecule independent. A dev reading of a whole dataset
with this set treats the whole dataset as one batch (Public natural products would be one batch of 3,332, not one per
library as here).

**Checks.** On Enveda natural products (171 molecules), the stage with the default set writes the reading's
ranked.parquet row for row and score for score; with the batch set it gives the harness's place for every molecule,
library off (MRR@25 0.7751 both) and board-like with the library (0.8378 both). The term computed by `batch_term.py`
equals the harness's to 4e-8 (the harness keeps the Tanimoto in float32). Tests: `pipeline/tests/test_batch_term.py`
(the relatives, the term by hand, the scope and first candidates from the first pass, the sets) and
`test_the_batch_term_in_the_stage` in `test_isomer_rank.py`.

**Cost on Kaggle.** On the public test file (400 molecules, 40,000 rows) the relatives take 0.8 s on one thread and
the term 3.5 s (the candidates' fingerprints), measured here; a few seconds more on Kaggle's CPU (not measured there).
Nothing new ships: RDKit and numba are already in the notebook.

## Reproduce

    .venv/bin/python -I pipeline/results/isomer_rank/scripts/batch_analogues.py pairs
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/batch_analogues.py premise
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/batch_analogues.py development
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/batch_analogues.py choose --variant "first candidate, mean of best 3" --why ...
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/batch_analogues.py diagnose
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/batch_analogues.py guard
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/batch_analogues.py external     # once
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/batch_analogues.py set

The stage's check on Enveda natural products (T the reading's
`.../pubchem-only-share/enveda_natural_products/up_to_3_spectra`; S the main checkout's
`build/evaluation_runs/enveda_natural_products/up_to_3_spectra/spectra`):

    .venv/bin/python -I pipeline/isomer_rank/stage.py --candidates $T/formula_to_isomer --spectra $S --out build/batch_check/nolib \
        --no-library --weights ranker-glacier-fragments-analogues-batch \
        --cosines /home/dean/mass-spec/build/evaluation_cosines/sim67/enveda_natural_products \
        --analogue-reference /home/dean/mass-spec/build/isomer_rank/reference --analogue-hide $T/hide_noref.parquet \
        --structures /home/dean/mass-spec/build/isomer_rank/analogue/structures.parquet --simulation-cache build/glacier/cache/MH_35eV
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/batch_analogues.py stage-check --dataset enveda_natural_products --run build/batch_check/nolib

and the same with `--reference /home/dean/mass-spec/build/isomer_rank/reference --hide $T/hide_twins.parquet` in place
of `--no-library`, checked with `--condition twins`. The simulation cache is a copy of the branch
`pubchem-only-share`'s. The pairs are cached in this checkout's `build/isomer_rank/batch_analogues/`. The runs read: the branch
`pubchem-only-share`'s `build/evaluation_runs/branches/pubchem-only-share/<dataset>/up_to_3_spectra/` (the default set's
library-off runs and formula-only's library runs) and the main checkout's spectra files.
