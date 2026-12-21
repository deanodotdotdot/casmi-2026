# The candidate sets of 17 and 18 November 2026 on one branch (`exp-combined-2`, 18 November 2026)

This branch is a merge candidate for the integrator. It holds every set of weights proposed on 17 and 18 November
2026, the Kaggle path of the vendor table, and the records of the three Kaggle submissions of those two days. **A merge
changes no default.** The default set `ranker-glacier-fragments-analogues` gives the same output here as on main, row
for row. Every new set is a new file that runs only when named, and the new options are off unless a set names them.
The page sets every candidate side by side (section 2), lists the closed experiments of 18 November (section 5), and
says what a merge would change (section 6) and what is not done (section 7). The wording proposed for the integrator's
files is in [combined_2_proposals.md](combined_2_proposals.md).

**In short.** Five branches merged, with three conflicts resolved by hand: two lists that both sides extended and one
record added on both sides. The pipeline's tests pass. The default gives main's output row for row on TIMS Bench plant
standards, and the vendor set and step C give their own branches' recorded outputs row for row on CASMI 2017 and CASMI
2022 transfer. The strongest candidate is still step C, `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c`
(CASMI 2022 transfer's key row +0.123 against the default, its PubChem-only answers +0.000; forecast 0.441 to 0.479;
not submitted). One optional set was written and read once: step C with the entropy library rule. Against step C it
reads −0.003 [−0.011, +0.001] on the key row and +0.001 on the whole dataset, so the rule adds nothing measurable to
step C; it is a candidate, not proposed over step C. The scores: the default 0.409, the first set 0.418, the sibling
0.407, the vendor set 0.420 (read at 15:09). Step C and the class-weights set are running on Kaggle (notebooks pushed,
not yet submitted). The follow-up (section 9) filled the reading's gaps on the development datasets and read GNPS
timsTOF stress's 2,341 never-seen molecules of folds 0 to 4: there step C reads the default's level and reads
−0.019 [−0.027, −0.011] against the vendor set, losing in both classes of answer. The whole stress set would take about 31.5 CPU-hours.

## 1. What was merged

The branch starts from `exp-annotated-refit` (`85d385f9`), which is on `ship-obtainable`, which is on `exp-combined`.

| branch, head | what it brings | conflicts |
|---|---|---|
| `exp-annotated-refit`, `85d385f9` (the base) | the sets of 17 November ([combined.md](combined.md)), the Kaggle path of the vendor table (`ship-obtainable`), and the vendor set's refit: `...-obtainable-refit-c` ("step C") and its sibling `...-npflag-obtainable-refit-c` ([annotated_refit.md](annotated_refit.md)) | none (the base) |
| `ship-obtainable`, `de625d1c`, and again `55c42f22` | the vendor set's Kaggle run and submission record, [obtainable_submission.json](obtainable_submission.json) (58508813; the second merge brings its public score, 0.420) | none |
| `exp-library-recall`, `e6219ea0` | a set's own library rule (`library_similarity`, `library_cutoff`: the entropy similarity in place of the cosine, cut 0.61) and the set `...-obtainable-library-entropy` ([library_recall.md](library_recall.md)) | two lists that both sides extended: the table of sets in `pipeline/isomer_rank/README.md` and the centrings of the sets in `pipeline/tests/test_isomer_rank.py`; both sides kept. The code (`combiner.py`, `cosine.py`, `stage.py`) merged without conflict, since `exp-annotated-refit` changed no code |
| `submit-sibling`, `e9232d89` | the records of the first set's submission ([combined_submission.json](combined_submission.json), 58480591, public score 0.418) and of the sibling's ([sibling_submission.json](sibling_submission.json), 58503974, public score 0.407), and the short dry-run script with its two records | none |
| `submit-combined`, `e4e8f06a` | the first set's submission record, in the same two commits as `submit-sibling` (rebased) | `combined_submission.json` (added on both sides): `submit-sibling`'s version kept, which holds the public score 0.418 read on 18 November 2026; `submit-combined`'s has none |
| `exp-class-weights`, `9983d564` (merged last, at 16:05) | a stage option, off by default, that gives PubChem-only candidates their own ranker and GLACIER weights and a class margin (`combiner.py`, `stage.py`, `test_class_weights.py`), and two sets, `...-refit-c-class-weights` (0.80 / 0.20) and `...-refit-c-class-weights-p35` (0.65 / 0.35) ([class_weights.md](class_weights.md)) | `combiner.py`: three hunks where both sides added a field, a block of `describe()` and a function after `configure()`; both kept. Two tests that list the sets failed for the two new sets (their branch did not list them): the centrings test now lists them, and the test that a set's own λ and b come from step C's refit now also accepts step C's λ and b carried over unchanged, as these two sets do |

Not merged, as asked: the branches of the closed experiments of 18 November (section 5). The last merge, `exp-class-weights`,
was made at 16:05 on the manager's request, after this branch's readings were committed. Their pages stay on their
branches.

## 2. Every candidate set

CASMI 2022 transfer, board-like MRR@25 (twins hidden), each set paired by molecule against the default, with a 95 %
bootstrap interval over molecules. Every reading is the one recorded on the set's own page, read once on the external
check, except the last row (section 4). The forecast is the repository's rule: the board has moved by 0.26 to 0.57 of
the key row's gain, from 0.409; board differences under 0.03 are noise. Levels of the default: key row 0.378,
PubChem-only row 0.267, whole dataset 0.413, CASMI 2017 0.708.

| set of weights | key row: never seen, no reference left, annotated answer (172) | PubChem-only answers of the same stratum (201) | whole dataset (468) | CASMI 2017, whole (164) | forecast | what ships beyond the default | public score |
|---|---|---|---|---|---|---|---:|
| `ranker-glacier-fragments-analogues` (the default) | 0.378 | 0.267 | 0.413 | 0.708 | | what ships today | **0.409** |
| `ranker-mean-of-three-glacier-fragments-substructure-npshare-before` (the "first set": three checkpoints, the NP share, the substructure analogues, npflag; [combined.md](combined.md)) | +0.017 [−0.009, +0.041] | +0.058 [+0.034, +0.083] | +0.033 [+0.019, +0.049] | +0.005 [−0.015, +0.027] | 0.413 to 0.418 | sim50.pt and final30.pt in the ranker dataset (849 MB); the branch's code | **0.418** (58480591) |
| `ranker-mean-of-three-glacier-fragments-substructure-npflag` (the "sibling": the first set without the NP share) | +0.024 [+0.003, +0.046] | −0.009 [−0.030, +0.012] | +0.007 [−0.006, +0.020] | +0.008 [−0.009, +0.026] | 0.415 to 0.423 | as the first set | **0.407** (58503974) |
| `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable` (the "vendor set": the first set and npobt = log 3; [combined.md](combined.md), round 5) | +0.072 [+0.039, +0.105] | +0.052 [+0.027, +0.077] | +0.051 [+0.034, +0.069] | +0.015 [−0.007, +0.039] | 0.428 to 0.450 (optimistic: npobt was chosen partly on this key row) | as the first set, and the 1 MB table of keys (the dataset `mass-spec-coconut-obtainable`) | **0.420** (58508813) |
| `ranker-mean-of-three-glacier-fragments-substructure-npflag-obtainable` (the "vendor sibling") | +0.072 [+0.043, +0.103] | −0.010 [−0.031, +0.011] | +0.025 [+0.009, +0.041] | +0.014 [−0.006, +0.036] | 0.428 to 0.450 (the same caution) | as the vendor set | not submitted |
| **`ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c`** ("step C": the vendor set with f, l, an, npflag, npobt, λ, b and c fitted on the development folds; [annotated_refit.md](annotated_refit.md)) | **+0.123 [+0.076, +0.171]** | +0.000 [−0.035, +0.033] | +0.049 [+0.025, +0.074] | +0.062 [+0.027, +0.101] | **0.441 to 0.479** (the key row's gain is larger than any the rule was measured on; the guard warns on PubChem-only answers) | as the vendor set; its notebook dry run passed (3,376 s here) | notebook running (`mass-spec-pipeline-submit-refit-c`, pushed 14:44), not yet submitted |
| `ranker-mean-of-three-glacier-fragments-substructure-npflag-obtainable-refit-c` (step C of the vendor sibling) | +0.123 [+0.078, +0.168] | **−0.108 [−0.146, −0.075]** | +0.003 [−0.022, +0.028] | +0.049 [+0.017, +0.086] | 0.441 to 0.479 | as the vendor set | not submitted |
| `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-library-entropy` (the vendor set with the entropy library rule; [library_recall.md](library_recall.md)) | +0.075 [+0.042, +0.108] | +0.052 [+0.027, +0.078] | +0.055 [+0.037, +0.073] | +0.019 [−0.017, +0.056] | 0.428 to 0.451 | as the vendor set (the set's file only) | not submitted |
| `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-embedding` (the first set and the embedding-analogue term; combined.md, round 2) | +0.025 [−0.001, +0.050] | +0.057 [+0.033, +0.082] | +0.035 [+0.021, +0.051] | +0.011 [−0.009, +0.031] | 0.416 to 0.423 | as the first set, and the embeddings file (563 MB, not yet a Kaggle dataset); the term's refitted weight is negative | not submitted |
| `ranker-mean-of-three-glacier-fragments-substructure-npflag-embedding` (the sibling and the embedding-analogue term) | +0.029 [+0.007, +0.052] | −0.007 [−0.028, +0.013] | +0.010 [−0.003, +0.023] | +0.014 [−0.004, +0.034] | 0.416 to 0.425 | as the line above | not submitted |
| `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c-library-entropy` (step C with the entropy library rule; written and read here, section 4) | +0.120 [+0.074, +0.166] | +0.001 [−0.034, +0.034] | +0.050 [+0.026, +0.074] | +0.066 [+0.019, +0.114] | 0.440 to 0.477 | as step C (the set's file only) | not submitted |
| `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c-class-weights` (step C with the PubChem-only candidates' own ranker and GLACIER weights and a class margin, mix 0.80 / 0.20; [class_weights.md](class_weights.md); merged last) | +0.093 [+0.046, +0.141] | +0.057 [+0.020, +0.092] | +0.063 [+0.039, +0.089] | +0.047 [+0.013, +0.083] | 0.433 to 0.462. The success written before its external reading was not met: the key row's interval against the vendor set includes zero (+0.022 [−0.016, +0.058]); its mix was chosen from a frontier table | as step C; its notebook dry run passed (2,717 s here) | notebook running (`mass-spec-pipeline-submit-class-weights`, pushed 15:08), not yet submitted |
| `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c-class-weights-p35` (the same option at the mix 0.65 / 0.35, written last on that branch; [class_weights.md](class_weights.md), the third question) | +0.056 [+0.009, +0.100] | **+0.091 [+0.052, +0.132]** | +0.063 [+0.037, +0.090] | +0.024 [−0.009, +0.056] | 0.424 to 0.441. Its success written beforehand was met (PubChem-only row +0.040 [+0.009, +0.070] against the vendor set; key row −0.015 and CASMI 2017 +0.008 not below it beyond their intervals) | as step C (by test); no dry run of its own | not submitted |

The vendor set and step C on Public natural products and Enveda natural products, and on GNPS timsTOF stress's
never-seen molecules: section 9.

How each row was read: through the ranking stage end to end (`pipeline_readings.py --treatment-set`, library off,
then formula-only's library hits first, as every set of the reading), except the two sets with the entropy library rule,
which `pipeline_readings.py` cannot read with their own rule: `library_recall.py`'s harness and this branch's
`combined_2.py` read them, and the stage itself gives the harness's places on the development datasets (section 4).

The other new set files on the branch are the components that the sets above combine, each read on its own page on 17
November and none a candidate to ship: `ranker-mean-of-three`, `ranker-mean-of-three-glacier-fragments-analogues`
([ranker_ensemble.md](ranker_ensemble.md)), `ranker-glacier-fragments-analogues-npshare`, `-npshare-before`, `-nplike`
([structure_prior.md](structure_prior.md)), `-npflag`, `-npflag-obtainable` ([annotated_subclass.md](annotated_subclass.md)),
`-substructure` ([analogue_variants.md](analogue_variants.md)), `-embedding` ([embedding_analogues.md](embedding_analogues.md))
and `-batch` ([batch_analogues.md](batch_analogues.md)).

**The trade the table shows.** Against the vendor set, step C gains on the key row (+0.051 [+0.018, +0.085]) and loses
the same on the PubChem-only answers (−0.051 [−0.079, −0.027]). The first set's +0.058 on PubChem-only answers moved the
board by nothing visible (0.418 against 0.409); whether a loss of that size on them costs nothing is not measured. The
vendor set's score is the first board reading of npobt.

**What the vendor set's score says.** The vendor column gained +0.055 on CASMI 2022 transfer's key row (the vendor set
against the first set) and about nothing on the board (0.420 against 0.418), so the key row over-read this column. The
three scored candidate sets' board moves against the default (+0.009, −0.002, +0.011 for the first set, the sibling and
the vendor set) follow their PubChem-only rows (+0.058, −0.009, +0.052) more closely than their key rows (+0.017,
+0.024, +0.072). Four scores within the board's noise of 0.03 do not prove it.

## 3. The checks

**Tests.** `.venv/bin/python -m pytest -q pipeline/tests` on the merged branch: 410 passed, 1 skipped (before the
optional set); with the optional set and its test, 411 passed, 1 skipped, in 83 s; after the last merge
(`exp-class-weights`) and the two test fixes of section 1, 443 passed, 1 skipped, in 65 s. The skipped test needs a system pip
or an RDKit wheel of the box's Python in `build/kaggle/wheels` (`test_isomer_rank.py:1331`).
`test_a_simulation_made_by_the_stage_is_the_store_s` passed in both whole-suite runs; in one run of
`test_isomer_rank.py` and `test_combined_set.py` together it failed, and it passed alone, as known on the base. A
first whole-suite run with the new set failed one test: the set's provenance lacked step C's `"step": "C"`, which a
test asks of every set with its own λ and b. `combined_2.py write-set` now copies it, and the set was written again;
only its provenance changed, so the readings of section 4, made with the first file, stand.

**The default set is untouched.** Its file and `_stage.json` are unchanged against main (`f0cdf2de`). Run through this
branch's stage on TIMS Bench plant standards (`pipeline_readings.py --reuse`, library off), it gives main's output row
for row: the 1,700 ranked rows in the same order with every score equal to main's run in
`/home/dean/mass-spec/build/evaluation_runs/` (made at `e333b885`, whose code is main's). The three other library-off
runs of the reading (`ranker-glacier`, `ranker-fragments-analogues`, `formula-only`) are equal too. On CASMI 2017 and
CASMI 2022 transfer the default's runs equal the `pubchem-only-share` reading's (that branch is merged into main) row for
row. The default's Kaggle path was checked unchanged at each step of the chain this branch is built on: main to
`exp-combined` (combined.md, "What changed in `pipeline/deploy/`"), and `exp-combined` to `ship-obtainable`
([ship_obtainable_check.json](ship_obtainable_check.json): the datasets attached, the kernel metadata, the further
checkpoints, the notebook's inputs but the new key `obtainable` (false), and the arguments handed to `submission.run`
are equal). `exp-annotated-refit` and `exp-library-recall` changed nothing in `pipeline/deploy/`.

**The vendor set and step C give their branches' recorded outputs.** Run through this branch's stage on CASMI 2017 and
CASMI 2022 transfer (library off, the same inputs and cosine caches), each gives the recorded run of its own branch row
for row, every score equal: the vendor set exp-combined's, step C exp-annotated-refit's.

| set | dataset | compared with | rows | identical |
|---|---|---|---:|---|
| the default `ranker-glacier-fragments-analogues` | TIMS Bench plant standards | main's run (`e333b885`) | 1,700 | yes |
| `ranker-glacier`, `ranker-fragments-analogues`, `formula-only` (library off) | TIMS Bench plant standards | main's runs | 1,700 each | yes |
| the default | CASMI 2017 | `pubchem-only-share`'s run | 16,300 | yes |
| the default | CASMI 2022 transfer | `pubchem-only-share`'s run | 46,102 | yes |
| the vendor set | CASMI 2017 | `exp-combined`'s run (round 5) | 16,300 | yes |
| the vendor set | CASMI 2022 transfer | `exp-combined`'s run (round 5) | 46,102 | yes |
| step C | CASMI 2017 | `exp-annotated-refit`'s run | 16,300 | yes |
| step C | CASMI 2022 transfer | `exp-annotated-refit`'s run | 46,102 | yes |

"Identical" means the same rows in the same order (molecule, rank, key, SMILES, formula, promoted, source) and every
score column (score, prior, formula, spectral, fragment, analogue, simulated) equal, the largest difference 0. These
runs reproduce recorded outputs; no set was chosen on them.

Record: [combined_2_identity.json](combined_2_identity.json) (`scripts/combined_2_identity.py`).

**After the last merge** (`exp-class-weights`, whose option touches the stage and the combiner): the default, the three
other library-off sets of the reading, the vendor set and step C, run again through the merged stage on TIMS Bench plant
standards, give this branch's runs of them made before that merge row for row, every score equal (1,700 rows each;
[combined_2_identity_post_merge.json](combined_2_identity_post_merge.json), `combined_2_identity.py --post-merge`).
The same procedure run before the merge, as a control, gave the same.

## 4. The optional set: step C with the entropy library rule

**What it is.** Step C (the strongest candidate) and the entropy library rule (a small gain over the vendor set) were
each read once on the external check. This set joins them without a fit: `combined_2.py write-set` copies the step-C
set's file and adds `library_similarity` "entropy" and `library_cutoff` 0.61 from the library-entropy set's file
(no number typed). Its test checks that it differs from step C in those two constants and the provenance only, and
that it ships what step C ships (`test_step_c_with_the_entropy_rule_is_step_c_with_the_library_entropy_set_s_rule_and_ships_the_same`).
On Kaggle it adds under 1 s for 400 molecules (library_recall.md's estimate) and no file but its own.

**The expectation, written and committed before the reading** (`f3574271`; `EXPECTATION` in
[`scripts/combined_2.py`](scripts/combined_2.py)): the library rule acts before the scored order, so the new set's
places differ from step C's only where the entropy rule promotes other candidates than the cosine rule. Against step C,
each row should move by about what library_recall.md measured over the vendor set's order (key row +0.003,
PubChem-only +0.000, whole dataset +0.004, reference left +0.012), within ±0.01 with every interval holding zero, but
CASMI 2017's 20 never-seen molecules, which may lose a few hundredths again. Against the default: about step C's rows
plus those. Forecast about 0.442 to 0.481.

**The stage gives the harness's places.** Run through `stage.run` with the library on and the twins hidden, the new
set places every answer where the harness does: 17 of 17 molecules of TIMS Bench plant standards and 168 of 168 of
Enveda natural products ([combined_2_end_to_end.json](combined_2_end_to_end.json)). On the external datasets the harness
reproduces the recorded board-like places of the default, the vendor set and step C on all 468 and 164 molecules, and
the library-entropy set's recorded levels on every row.

**The reading, once** ([combined_2_external.json](combined_2_external.json); `library_recall.py`'s harness with step
C's library-off order from this branch's stage run), board-like MRR@25, paired by molecule, 95 % bootstrap interval:

| dataset | row | n | default | vendor set | step C | new set | new set vs the default | vs the vendor set | vs step C (up / down) |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| CASMI 2022 transfer | **key row**: never seen, no reference spectrum left, annotated answer | 172 | 0.378 | 0.450 | 0.501 | 0.498 | **+0.120 [+0.074, +0.166]** | +0.048 [+0.016, +0.081] | **−0.003 [−0.011, +0.001]** (3 / 3) |
| CASMI 2022 transfer | PubChem-only answers of the same stratum | 201 | 0.267 | 0.319 | 0.268 | 0.268 | +0.001 [−0.034, +0.034] | −0.051 [−0.078, −0.026] | +0.001 [−0.000, +0.003] (1 / 1) |
| CASMI 2022 transfer | the whole stratum | 373 | 0.318 | 0.379 | 0.375 | 0.374 | +0.056 [+0.027, +0.085] | −0.005 [−0.026, +0.015] | −0.001 [−0.004, +0.001] (4 / 4) |
| CASMI 2022 transfer | whole dataset | 468 | 0.413 | 0.464 | 0.462 | 0.463 | +0.050 [+0.026, +0.074] | −0.002 [−0.019, +0.017] | +0.001 [−0.006, +0.007] (9 / 7) |
| CASMI 2022 transfer | reference left (twins hidden) | 94 | 0.794 | 0.807 | 0.811 | 0.819 | +0.025 [−0.014, +0.067] | +0.012 [−0.020, +0.042] | +0.008 [−0.021, +0.037] (5 / 3) |
| CASMI 2017 | whole dataset | 164 | 0.708 | 0.723 | 0.770 | 0.775 | +0.066 [+0.019, +0.114] | +0.051 [+0.010, +0.094] | +0.005 [−0.027, +0.036] (11 / 15) |
| CASMI 2017 | never seen, no reference spectrum left | 20 | 0.399 | 0.468 | 0.592 | 0.559 | +0.160 [+0.005, +0.333] | +0.091 [−0.054, +0.256] | −0.033 [−0.100, 0.000] (0 / 1) |
| CASMI 2017 | reference left (twins hidden) | 144 | 0.751 | 0.759 | 0.795 | 0.805 | +0.054 [+0.006, +0.103] | +0.046 [+0.004, +0.089] | +0.010 [−0.024, +0.049] (11 / 14) |

Promotions by the library rule: CASMI 2022 transfer 60 true and 166 wrong with the entropy rule, 62 and 180 with the
cosine rule; CASMI 2017 97 and 170 against 93 and 234.

**Against the expectation.** Against step C every row moved by 0.01 or less with its interval holding zero, but CASMI
2017's 20 never-seen molecules, which lost 0.033: all as expected. The key row's sign differs: −0.003 where +0.003 was
expected (over the vendor set's order the rule had gained +0.003 there; over step C's order 3 molecules move up and 3
down, with a net −0.003). The molecules with a reference left gain +0.008 and +0.010, as over the vendor set's order,
within noise. **The forecast** by the repository's rule:
0.440 to 0.477, against step C's 0.441 to 0.479, the same within the board's noise. **The entropy rule adds nothing
measurable to step C.** The set is a candidate on this branch, not proposed over step C. Its possible gain is on the
hidden test's molecules with a public reference, 16 % to 19 % of them by the archive's estimate: +0.01 on those is
about +0.002 on the board (library_recall.md's own estimate, not the repository's rule), far under the board's noise.

## 5. The closed experiments of 18 November 2026 (not merged)

Each branch's page holds its result; none proposes a set or a change of the stage.

- **COCONUT's sources as a graded prior** (`exp-source-prior`, `source_prior.md`): per-source log-odds in place of the
  binary npobt gained +0.048 [+0.029, +0.071] over the vendor set on the timsTOF standards with no reference left, and
  lost on CASMI 2022 transfer's key row, −0.049 [−0.088, −0.012] against the vendor set. The binary column stays.
- **A pseudo-rare development view** (`exp-rare-view`, `rare_view.md`): giving development answers the documentation of
  rarer answers predicted the recorded external differences a little better than the plain view, until step C's pair
  broke the validation. The set fitted on it (`...-obtainable-rare-joint`, on that branch only) read +0.009 on the key
  row against the vendor set and −0.043 [−0.081, −0.007] against step C; nothing proposed.
- **One answer per structure in a run** (`exp-batch-assignment`, `batch_assignment.md`): a second pass that gives a
  structure to at most one molecule of a run gained +0.0001 [−0.0005, +0.0007] on the development folds and moved no
  molecule of CASMI 2022 transfer or CASMI 2017.
- **Adapters on the ranker's embeddings** (`exp-ranker-adapter`, records in `ranker_adapter/` and the commit `be408d30`;
  no page): three small adapters on sim67's frozen embeddings, trained on CPU. None gained in place on Enveda natural
  products and TIMS Bench plant standards with no reference left (−0.0024, +0.0042, −0.0027, every interval holding
  zero); as an added term one gained +0.008, as much as the unadapted cosine reweighted. No external reading.
- **The adducts a molecule forms** (`exp-adduct-propensity`, `adduct_propensity.md`, finished on 18 November): a model
  of which adducts a structure forms, trained on the host's timsTOF library, has signal, but added to the vendor set its
  better form gains +0.003 [0.000, +0.008] on Enveda natural products and TIMS Bench plant standards and about 0 on
  Public natural products never seen. The rule was not met, so CASMI was not read.

## 6. What a merge would change, and what it would not

**It would not change** the default set (`_stage.json` names `ranker-glacier-fragments-analogues`; its file is
unchanged), the default's output (section 3), the default's Kaggle path (its notebook, its datasets and the arguments
the notebook hands to the stage), the standard page, or any shipped set's numbers. No existing set file changes.

**It would add:**

- 22 new set files in `pipeline/isomer_rank/weight_sets/`, each run only when named (`--weights NAME`).
- Scorers and options that run only for a set that names them: the mean of several ranker checkpoints
  (`contrastive.py`, `scorers.py`), the class share divided by NP-likeness (`structure_prior.py`), npflag and npobt
  (`annotation_kind.py`; npobt reads the table of keys given by `--obtainable`, and a set with npobt stops at once
  without it), the substructure form of the analogue term (`analogue_term.py`), the embedding-analogue and
  batch-analogue terms (`embedding_term.py`, `batch_term.py`), and a set's own library rule (`combiner.library_rule`,
  the entropy kernel in `cosine.py`; the stage's rule is unchanged for every set that names none), and the class
  weights (`combiner.class_weights`, `class_offset`; off unless a set names `b_pubchem_only`, `c_pubchem_only` and
  `pubchem_only_margin`).
- The Kaggle path of these sets: `kaggle_upload.py` ships the further checkpoints a set names and the table of keys as
  the dataset `mass-spec-coconut-obtainable` (attached only for a set with npobt); the notebook finds them under
  `/kaggle/input`; `run.py` and `submission.py` take `--obtainable`.
- The records of the three submissions and the pages of the experiments behind the sets.
- The branch's reading, `pipeline/results/evaluation/readings/exp-combined-2/` (section 8).

## 7. What is not done (for a merge by AGENTS.md's rules)

- **The branch's reading on GNPS timsTOF stress** covers the default only. No candidate set was run through the stage on
  all of it: that needs about 31.5 CPU-hours, about 4 hours on 8 CPUs (section 9). Section 9 reads the vendor set and
  step C on its 2,341 never-seen molecules of folds 0 to 4, outside the reading.
- **The vendor sibling and step C's sibling** are read on the two CASMI sets only; no set but the default on GNPS
  timsTOF stress.
- **The two sets with the entropy library rule** are read in the branch's reading as their sets without the rule
  (`pipeline_readings.py` assembles every set's library hits from formula-only's cosine runs); their own readings are in
  library_recall.md and section 4.
- **No notebook dry run** of the two sets with the entropy library rule (their Kaggle inputs equal those of the set
  without the rule, by test; the stage's added cost is under 1 s for 400 molecules, estimated).
- **The one- and eight-spectrum views** of the three small datasets are not in the branch's reading and were not
  started (the manager's follow-up). The default's output does not move on this branch, so its readings there are
  pubchem-only-share's.
- **No dry run of the default's notebook on this merged branch**; its path is checked by the chain of section 3.
- **The scores of step C and the class-weights set**: their notebooks run on Kaggle; not yet submitted.
- **For the integrator after a merge** (AGENTS.md): the rows of `pipeline/deploy/SUBMISSIONS.md`, `CURRENT.md` and a
  `HISTORY.md` paragraph (proposed in [combined_2_proposals.md](combined_2_proposals.md)); remove
  `readings/exp-combined-2/`, `readings/exp-combined/` and `readings/pubchem-only-share/` (the last is still on main);
  this merge does not move the default's output, so it gives no new reason to write the standard page again (it has not
  read the default since 17 November: CURRENT.md, "The standard page"); remove the
  worktrees once nothing in their `build/` is used (this branch's tree copies what it read from
  `/home/dean/mass-spec-exp-combined/` and `/home/dean/mass-spec-exp-annotated-refit/`, and section 4's harness reads
  `/home/dean/mass-spec-pubchem-only-share/` and `/home/dean/mass-spec-exp-combined/`).

## 8. The branch's reading

[readings/exp-combined-2/](../evaluation/readings/exp-combined-2/pipeline_readings.md), written by `pipeline_summary.py`
from `build/evaluation_runs/branches/exp-combined-2/` (its `seeded_from.json` says where each part came from):

- **The view**: the three-spectrum view only. The one- and eight-spectrum views of the three small datasets were not
  run on this branch.
- **Run here, with this branch's code** (`pipeline_readings.py --reuse /home/dean/mass-spec/build/evaluation_runs`,
  section 3): the standard runs (`formula-only`, `ranker-glacier`, `ranker-fragments-analogues`, the default) on TIMS
  Bench plant standards, Enveda natural products, CASMI 2017 and CASMI 2022 transfer; the vendor set on TIMS Bench plant
  standards, CASMI 2017 and CASMI 2022 transfer; step C on all four. In the follow-up (section 9): the standard runs,
  the vendor set and step C on Public natural products (all 3,332 molecules), and the vendor set on Enveda natural
  products.
- **Copied from recorded runs** (each run's ranked output, molecules and record; copied, not linked): the first set, the
  sibling and the two embedding sets on the same four datasets and on Public natural products (exp-combined's runs); the vendor sibling on the two CASMI
  sets (exp-combined's); step C's sibling on the two CASMI sets (exp-annotated-refit's).
- **Seeded with the records and the per-molecule table only**: GNPS timsTOF stress from pubchem-only-share's reading
  (the default, and the three class-share options read there, `__share_0p15`, `__share_0p05` and `__annotated_first`,
  which are already on main).
- **Not in it**: any candidate set on GNPS timsTOF stress (section 9 reads its never-seen molecules of folds 0 to 4,
  outside the reading); the vendor
  sibling and step C's sibling outside the two CASMI sets; the two sets with the entropy library rule (the reading
  cannot apply a set's own library rule, so they are not run as treatments; section 4 holds the new one's reading).
- Step C's rows on Enveda natural products (+0.056), TIMS Bench plant standards (+0.088) and the never-seen molecules of
  Public natural products are partly in sample: its weights were fitted and its step chosen on folds 0 to 4 of these
  datasets. Its CASMI rows equal annotated_refit.md's (key row +0.1230).

## 9. Follow-up: the gaps of the branch's reading (the manager's request, 18 November 2026, 13:45)

### Public natural products and Enveda natural products

The vendor set and step C were run through the stage on all 3,332 molecules of Public natural products, and the vendor
set on Enveda natural products, as treatments of the branch's reading (three-spectrum view, library off, then
formula-only's library hits first). Paired by molecule against the default and against the vendor set, 95 % bootstrap
interval ([combined_2_followup.json](combined_2_followup.json), `combined_2.py cells`). Step C's weights were fitted
and its step chosen on folds 0 to 4 of these datasets, so its never-seen rows are partly in sample; the vendor set's
npobt was chosen partly on development answers too (combined.md, round 5).

| dataset, molecules | n | condition | default | vendor set | step C | vendor set vs the default | step C vs the default | step C vs the vendor set |
|---|---:|---|---:|---:|---:|---|---|---|
| Public natural products, every molecule | 3,332 | board-like | 0.705 | 0.736 | 0.734 | +0.032 [+0.026, +0.037] (537 up / 187 down) | +0.029 [+0.021, +0.037] (603 / 319) | −0.003 [−0.009, +0.004] (354 / 361) |
| Public natural products, every molecule | 3,332 | no reference left | 0.599 | 0.651 | 0.657 | +0.052 [+0.045, +0.059] | +0.058 [+0.048, +0.068] | +0.006 [−0.002, +0.013] |
| Public natural products, never seen by the ranker | 867 | board-like | 0.661 | 0.692 | 0.726 | +0.031 [+0.021, +0.042] (142 / 43) | +0.066 [+0.051, +0.081] (190 / 42) | +0.034 [+0.023, +0.046] (135 / 48) |
| Public natural products, never seen by the ranker | 867 | no reference left | 0.504 | 0.565 | 0.618 | +0.060 [+0.048, +0.073] | +0.114 [+0.096, +0.132] | +0.054 [+0.040, +0.068] |
| Enveda natural products (every molecule is never seen) | 171 | board-like | 0.830 | 0.859 | 0.886 | +0.029 [+0.008, +0.053] (15 / 4) | +0.056 [+0.030, +0.087] (21 / 1) | +0.027 [+0.009, +0.049] (14 / 1) |
| Enveda natural products | 171 | no reference left | 0.663 | 0.716 | 0.770 | +0.053 [+0.025, +0.082] | +0.106 [+0.073, +0.145] | +0.054 [+0.030, +0.081] |

On the molecules the ranker saw in training, step C gives back what it gains on the others: over all of Public natural
products it reads −0.003 against the vendor set, against +0.034 on the never-seen molecules. A likely reason, not
measured here: step C lowers the weights of the ranker's and GLACIER's cosines (b and c fall by a factor of 3 to 4), and
the ranker's cosine is at its best on molecules it was trained on. The repository reads a set on the molecules the
ranker never saw (AGENTS.md).

### GNPS timsTOF stress: the cost of the whole reading, measured

No cache holds the two further checkpoints' cosines (sim50, final30) for GNPS timsTOF stress's 48.7 million candidate
rows (30.3 million distinct structures); sim67's exists. The cost was measured on 100 molecules drawn at random from the
2,341 never-seen molecules of folds 0 to 4 (seed 0; list [combined_2_gnps_m100_molecules.txt](combined_2_gnps_m100_molecules.txt)):
each checkpoint's cosine cache built on 6 CPUs (4 torch threads, 2 fingerprint processes), then each set run through
the stage on 4 processes, GLACIER simulating what its stores and the branches' caches lack. The box was shared (load 9
to 12 of 32), and the step-C run on Public natural products ran at the same time for part of it.
([combined_2_gnps_m100.json](combined_2_gnps_m100.json), `combined_2_gnps.py cost`).

| step | measured on 100 molecules (371,922 rows, 370,778 structures) | scaled to the 8,033 molecules (by structures for the caches, by molecules for the runs) |
|---|---:|---:|
| sim50's cosine cache (6 CPUs) | 50 s | 4,071 s |
| final30's cosine cache (6 CPUs) | 54 s | 4,430 s |
| the vendor set through the stage (4 processes; GLACIER simulated 1,265 of 9,690 shortlisted structures, 56 s) | 108 s | 8,692 s |
| step C through the stage (4 processes; GLACIER simulated 740 of 9,677, 34 s) | 86 s | 6,892 s |
| **the whole reading of both sets** | | **24,085 s at that parallelism: 31.5 CPU-hours, about 4 hours on 8 CPUs** |

So the two sets' reading of the whole dataset could not finish by 16:20, and it was not started. The estimate assumes
that the share of shortlisted structures that GLACIER must simulate stays as in the sample (13 % and 8 %; step C ran
after the vendor set and reused its simulations through this checkout's cache).

### GNPS timsTOF stress: every never-seen molecule of folds 0 to 4

Both sets were run through the ranking stage end to end on all 2,341 molecules of GNPS timsTOF stress that the ranker
never saw in folds 0 to 4 (1,841 annotated answers, 500 PubChem-only), in seven parts of one random permutation (numpy
`default_rng(0)`; m100, then p1 to p6 of 400, 400, 400, 400, 400 and 241 molecules; the lists
`combined_2_gnps_<part>_molecules.txt`), each part with its own three cosine caches, library off, GLACIER's stores and
the branches' caches read and what they lack simulated. It began as the largest random sample that could finish by
16:20 and reached the whole population. Board-like (twins hidden) and with no reference left, paired by molecule
against the default's places in the pubchem-only-share reading, 95 % bootstrap interval (up / down). GNPS timsTOF
stress is a stress set: read, never fitted on ([combined_2_gnps_sample.json](combined_2_gnps_sample.json)).

| answers | n | condition | default | vendor set | step C | vendor set vs the default | step C vs the default | step C vs the vendor set |
|---|---:|---|---:|---:|---:|---|---|---|
| every answer | 2,341 | board-like | 0.600 | 0.619 | 0.600 | +0.019 [+0.013, +0.025] (338 / 124) | -0.000 [-0.009, +0.009] (310 / 268) | -0.019 [-0.027, -0.011] (197 / 311) |
| every answer | 2,341 | no reference left | 0.545 | 0.569 | 0.541 | +0.023 [+0.015, +0.031] (416 / 187) | -0.005 [-0.016, +0.006] (404 / 367) | -0.028 [-0.037, -0.018] (251 / 403) |
| annotated answers | 1,841 | board-like | 0.553 | 0.581 | 0.564 | +0.027 [+0.021, +0.035] (303 / 87) | +0.010 [-0.001, +0.021] (282 / 208) | -0.017 [-0.026, -0.008] (176 / 251) |
| annotated answers | 1,841 | no reference left | 0.512 | 0.549 | 0.538 | +0.037 [+0.030, +0.045] (359 / 102) | +0.026 [+0.014, +0.037] (353 / 215) | -0.012 [-0.021, -0.002] (211 / 259) |
| PubChem-only answers | 500 | board-like | 0.773 | 0.762 | 0.735 | -0.011 [-0.025, +0.002] (35 / 37) | -0.038 [-0.056, -0.021] (28 / 60) | -0.027 [-0.041, -0.013] (21 / 60) |
| PubChem-only answers | 500 | no reference left | 0.668 | 0.639 | 0.552 | -0.029 [-0.050, -0.008] (57 / 85) | -0.116 [-0.144, -0.088] (51 / 152) | -0.087 [-0.111, -0.064] (40 / 144) |

**What it says.** On these 2,341 molecules the vendor set gains +0.019 [+0.013, +0.025] board-like against the default,
and step C reads the default's level (−0.000 [−0.009, +0.009]). Step C loses to the vendor set in both classes: annotated
answers −0.017 [−0.026, −0.008], PubChem-only answers −0.027 [−0.041, −0.013] (−0.087 with no reference left). This is
the guards' warning (annotated_refit.md: −0.022 over 300 PubChem-only answers), now on the whole population, and it
includes the annotated answers, where CASMI 2022 transfer's key row reads the other way (+0.051 for step C over the
vendor set). It is not the dataset's reading: the other 5,692 molecules of GNPS timsTOF stress were not run, and the
branch's reading (section 8) holds only the default on this dataset. The 2,241 molecules after the first 100 took 68
minutes on 8 CPUs (about 9 CPU-hours), which scales to about 33 CPU-hours for 8,033 molecules, in line with the
estimate above.

## Reproduce

    scripts/new_worktree.sh exp-combined-2 exp-annotated-refit          # then the five merges of section 1
    cp /home/dean/mass-spec-ship-obtainable/build/isomer_rank/coconut_obtainable.parquet build/isomer_rank/
    S=pipeline/results/isomer_rank/scripts
    $S/combined_2_runs.sh set ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable timsbench_plant_standards casmi2017 casmi2022_transfer
    $S/combined_2_runs.sh copy                                          # the other branches' recorded treatment runs
    $S/combined_2_runs.sh set ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c timsbench_plant_standards enveda_natural_products casmi2017 casmi2022_transfer
    $S/combined_2_runs.sh seed                                          # GNPS timsTOF stress
    # the follow-up (section 9), 8 processes
    PROCESSES=8 $S/combined_2_runs.sh set ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable enveda_natural_products public_natural_products
    PROCESSES=8 $S/combined_2_runs.sh set ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c public_natural_products
    .venv/bin/python -I $S/combined_2.py cells public_natural_products enveda_natural_products
    G=$S/combined_2_gnps.py                                             # GNPS timsTOF stress: the cost, then the sample
    .venv/bin/python -I $G subset m100 100 --seed 0
    for c in sim50 final30 sim67; do .venv/bin/python -I $G caches m100 $c --threads 4 --processes 2; done
    for s in <the vendor set> <step C>; do .venv/bin/python -I $G run m100 $s --processes 4; done
    .venv/bin/python -I $G cost m100
    # parts p1, p2, ... of 400 molecules (--skip 100, 500, ...), caches at --threads 6 --processes 2, runs at --processes 8
    .venv/bin/python -I $G read sample m100 p1 p2 p3 p4 p5 p6           # p6: 241 molecules, --skip 2100
    .venv/bin/python -I $S/combined_2_identity.py                       # section 3
    .venv/bin/python -I $S/combined_2.py write-set                      # section 4
    .venv/bin/python -I $S/combined_2.py end-to-end timsbench_plant_standards enveda_natural_products
    .venv/bin/python -I $S/combined_2.py external                       # read once
    .venv/bin/python -I pipeline/results/evaluation/scripts/pipeline_summary.py

`combined_2.py` reads `library_recall.py`'s pairs from this checkout's `build/library_recall/pairs/` (copied from
branch exp-library-recall's `build/library_recall/pairs/` for the four datasets it reads).
