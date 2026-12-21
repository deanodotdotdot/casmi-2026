# True library hits that the library rule misses (18 November 2026, branch `exp-library-recall`)

The ranking stage puts a candidate first when its reference spectra match the query at a mean cosine of 0.7 or more
(per query spectrum the best cosine over the candidate's references under the spectrum's adduct, the mean over the
spectra). The hidden test is timsTOF; most references come from other instruments, so a true match can score under
the cut. This experiment asks whether another similarity recovers true hits that the rule misses, without more wrong
promotions. The earlier work on the rule (`library_term.md` on the branch `exp-library-term`; the in-library prior in
[annotated_subclass.md](annotated_subclass.md)) looked at the wrong promotions only.

**The result in short.** Many true hits are missed: 27 % to 41 % of the development molecules with a reference left.
The **entropy similarity** in place of the cosine, at a cut of 0.61, recovers some of them with fewer wrong
promotions. At that cut it fires on no more development molecules without a reference than the rule does. On the
development folds it gains over the vendor set +0.016 [+0.000, +0.033] on Enveda natural products and TIMS Bench plant
standards and +0.013 [+0.004, +0.023] on Public natural products never seen (molecules with a reference left). It
passed the rule written before the external check. The external check, read once, points the same way but is within
noise: CASMI 2022 transfer's key row +0.003 [−0.000, +0.007], its 94 molecules with a reference left +0.012 [−0.009,
+0.036]. CASMI 2017's 20 never-seen molecules with no reference left lose 0.035 [−0.103, 0.000]. The new set
`ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-library-entropy` is the vendor set with
this rule. It is a candidate, not the default.

## Method

- **Board-like** throughout: each molecule's own acquisitions (twins) are hidden from the library; its other
  references stay. "Every reference hidden" also hides the answer's other references: every candidate it then
  promotes is wrong. It stands in for the molecules with no reference left, which are few on the development sets.
- **The order** is the vendor set's library-off order (`ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable`),
  captured with `combined.py capture` on Enveda natural products, TIMS Bench plant standards and Public natural products
  never seen (844 molecules). The rule does not read the ranker; the order decides only where the candidates that are
  not promoted land. The harness reproduces the default set's board-like places on 3,410 of 3,411 development
  molecules (one tie) and both baselines on all 632 molecules of the two CASMI sets.
- **The similarities** were fixed before any ranking metric: (a) the rule as it is; (b) the best spectrum's best
  cosine; (c1) the entropy similarity (Li et al. 2021's weighting) over the cosine's own matched peaks, with the
  rule's arithmetic; (c2) the cosine of the query spectra merged with the references merged (all energies), per
  adduct; (d) the cosine between the ranker sim67's embeddings of the query and of the candidate's one spectrum in the
  embeddings file (`exp-embedding-analogues`; where that spectrum is a twin, the spectrum the file's plan would have
  chosen among the others, embedded here with the same tower: 1,257 answers of the development sets); (e) the rule, or (c1) at the cut and
  within the first 3 of the vendor set's order.
- **The cut** of each, out of fold: the lowest cut at which it promotes something in no more molecules with every
  reference hidden than the rule at 0.7 (each fold's cut chosen on the other four).
- **The rule**, written before any ranking metric of a variant (`RULE` in `scripts/library_recall.py`, commit
  `98ae307c`): pass when the gain over the molecules with a reference left has a 95 % interval above 0 on Enveda +
  TIMS Bench and on Public natural products never seen; with every reference hidden it fires on no more molecules than
  the rule on each dataset and loses no more than 0.002.

## 1. Describe (board-like, folds 0 to 4; `library_recall_describe.json`)

| | Enveda NP | TIMS Bench | Public NP never seen | GNPS timsTOF stress (read only) |
|---|---:|---:|---:|---:|
| molecules / with a reference left | 168 / 168 | 17 / 17 | 844 / 810 | 8,012 / 5,455 |
| answer with a library cosine | 164 | 17 | 721 | 4,942 |
| true hits promoted / **missed** (cosine under 0.7) | 118 / **46** | 11 / **6** | 387 / **334** | 4,236 / **706** |
| missed, share of the molecules with a reference left | 27 % | 35 % | 41 % | 13 % |
| missed: library-off rank 1 / 2-5 / 6-25 / over 25 | 32 / 10 / 1 / 3 | 5 / 1 / 0 / 0 | 165 / 88 / 45 / 36 | 543 / 87 / 31 / 45 |
| missed: mean reciprocal rank under the rule | 0.689 | 0.917 | 0.548 | 0.806 |
| missed, with a wrong candidate promoted above | 12 | 0 | 82 | 38 |
| reference left only under another adduct | 2 | 0 | 61 | 214 |
| molecules with a wrong promotion | 53 | 5 | 248 | 758 |
| answers with a reference of the query's instrument class | 0 | 0 | 585 (224 missed) | 54 (14 missed) |
| answers whose query has only [M+H]+ (missed) | 47 (10) | 7 (0) | 119 (34) | 3,461 (415) |

With the twins hidden, no answer of the timsTOF sets keeps a timsTOF reference: every true hit is a cross-instrument
match. The missed hits are mostly already first or second by the score, so the room is moderate (Enveda: at most
+0.085 over the molecules with a reference left).

How often the answer's similarity is above the best wrong candidate's (molecules with a reference left):

| similarity | Enveda NP | TIMS Bench | Public NP never seen | GNPS |
|---|---:|---:|---:|---:|
| (a) mean cosine | 0.835 | 0.941 | 0.656 | 0.952 |
| (b) best spectrum's cosine | 0.902 | 0.706 | 0.659 | 0.941 |
| (c1) entropy | 0.860 | 0.882 | 0.667 | 0.960 |
| (c2) merged cosine | 0.713 | 0.529 | 0.601 | 0.953 |
| (d) embedding cosine | 0.614 | 0.647 | 0.430 | 0.902 |

## 2-3. Development reading (`library_recall_dev.json`, `library_recall_dev_vs_default.json`)

Pooled over the three development sets at the cut chosen on all five folds (each fold's own cut is the same for (b) and (c1)
and within 0.02 for the others),
with the share of molecules where something is promoted with every reference hidden at 0.29 for every variant:

| variant (cut) | true hits promoted | wrong candidates promoted | Enveda + TIMS, reference left, vs vendor | Public NP never seen, reference left, vs vendor | every reference hidden (Enveda + TIMS / Public NP) | passes |
|---|---:|---:|---|---|---|---|
| (a) the rule (0.7) | 516 | 685 | | | | |
| (b) best cosine (0.82) | 570 | 917 | +0.028 [−0.005, +0.062] | −0.009 [−0.025, +0.007] | +0.022 / −0.005 | no |
| **(c1) entropy (0.61)** | **538** | **633** | **+0.016 [+0.000, +0.033]** | **+0.013 [+0.004, +0.023]** | **+0.009 / +0.004** | **yes** |
| (c2) merged cosine (0.57) | 464 | 586 | −0.042 [−0.078, −0.008] | −0.020 [−0.036, −0.005] | −0.029 / +0.002 | no |
| (d) embedding (0.63) | 253 | 845 | −0.019 [−0.058, +0.020] | −0.081 [−0.105, −0.057] | +0.055 / −0.012 | no |
| (e) rule or entropy in the first 3 (0.70) | 518 | 685 | +0.000 | +0.000 | +0.000 / −0.001 (one more molecule fires) | no |

The entropy variant against the default set (its gain includes the vendor set's): +0.045 [+0.017, +0.073] and +0.045
[+0.032, +0.059] over the molecules with a reference left. TIMS Bench alone promotes 3 true hits fewer (8 against 11).

**The guard** (GNPS timsTOF stress, never seen, folds 0 to 4, over the default set's order; `library_recall_guard_c1_mean_entropy.json`),
entropy minus the rule: board-like, annotated answers (1,841) +0.002 [−0.001, +0.004], PubChem-only answers (500)
+0.002 [−0.008, +0.013]; every reference hidden +0.003 and +0.007. No warning. On its 1,054 annotated answers with no
reference left the variant fires on 289 molecules against the rule's 277 (−0.000).

## 4. External check, read once (`library_recall_external_c1_mean_entropy.json`)

Board-like, paired by molecule, 95 % bootstrap interval:

| CASMI 2022 transfer | n | default | vendor | entropy | vs default | vs vendor |
|---|---:|---:|---:|---:|---|---|
| key row: never seen, no reference left, annotated | 172 | 0.378 | 0.450 | 0.453 | +0.075 [+0.042, +0.108] | +0.003 [−0.000, +0.007] |
| PubChem-only answers of the same stratum | 201 | 0.267 | 0.319 | 0.319 | +0.052 [+0.027, +0.078] | +0.000 [−0.000, +0.001] |
| the whole stratum | 373 | 0.318 | 0.379 | 0.381 | +0.062 [+0.042, +0.084] | +0.002 [+0.000, +0.004] |
| whole dataset | 468 | 0.413 | 0.464 | 0.468 | +0.055 [+0.037, +0.073] | +0.004 [−0.001, +0.008] |
| reference left | 94 | 0.794 | 0.807 | 0.818 | +0.025 [−0.007, +0.060] | +0.012 [−0.009, +0.036] |

| CASMI 2017 | n | default | vendor | entropy | vs default | vs vendor |
|---|---:|---:|---:|---:|---|---|
| whole dataset | 164 | 0.708 | 0.723 | 0.727 | +0.019 [−0.017, +0.056] | +0.003 [−0.027, +0.034] |
| never seen, no reference left | 20 | 0.399 | 0.468 | 0.433 | +0.034 [−0.062, +0.127] | −0.035 [−0.103, +0.000] |
| reference left | 144 | 0.751 | 0.759 | 0.768 | +0.017 [−0.022, +0.060] | +0.009 [−0.025, +0.048] |

Promotions: CASMI 2022 transfer 60 true and 166 wrong (the rule: 62 and 180); CASMI 2017 97 and 170 (93 and 234).

**Forecast.** The repository's rule (0.26 to 0.57 of the key row's gain over the default, from 0.409): 0.428 to 0.451;
the vendor set's own was 0.428 to 0.450, so the rule's change adds +0.001 to +0.002. The key row has no reference
left; it gains here because the variant promotes fewer wrong candidates there. **Our own estimate, not the
repository's rule:** the gain on the molecules with a reference left (+0.012) times the 16 to 19 % of the hidden test
with a public reference: +0.002. Both are far under the board's noise of 0.03.

## 5. Kaggle

The stage computes the entropy similarity in place of the cosine for the same pairs. Measured on one thread here,
after compilation: 0.19 to 0.46 s for CASMI 2022 transfer's 75,930 pairs against 0.12 to 0.18 s for the cosine;
0.36 to 0.49 s against 0.26 to 0.34 s for Enveda natural products' 72,552. For 400 molecules: under 1 s added
(estimated). The kernel compiles in about 2 s, in place of the cosine's (not added). Files: the set's JSON only, in
the code dataset; everything else as the vendor set (the three checkpoints and the table of vendor keys). The
embedding variant would have needed the 546 MiB embeddings file; it is not proposed.

**The stage end to end** (`library_recall_end_to_end.json`): the new set through `stage.run` with the library on and the
twins hidden gives the harness's reciprocal rank for all 168 molecules of Enveda natural products and all 17 of TIMS
Bench plant standards.

## Limits

- `pipeline_readings.py` assembles every set's library hits from formula-only's cosine runs, so it would read this
  set as the vendor set. The harness and the stage read its own rule.
- On the development sets nearly every molecule has a reference left with the twins hidden (Enveda 168 of 168), so the
  molecules with no reference left are read through "every reference hidden".
- The embedding variant was read with one spectrum per library molecule, as the file ships.

## Reproduce

```sh
.venv/bin/python -I pipeline/results/isomer_rank/scripts/library_recall.py capture DATASET           # the vendor set, library off (3 dev sets)
.venv/bin/python -I pipeline/results/isomer_rank/scripts/library_recall.py pairs DATASET ...         # every pair, every similarity (6 datasets)
.venv/bin/python -I pipeline/results/isomer_rank/scripts/library_recall.py replace DATASET ...       # the embeddings' stand-ins for twins
.venv/bin/python -I pipeline/results/isomer_rank/scripts/library_recall.py describe
.venv/bin/python -I pipeline/results/isomer_rank/scripts/library_recall.py dev
.venv/bin/python -I pipeline/results/isomer_rank/scripts/library_recall.py dev-vs-default c1_mean_entropy
.venv/bin/python -I pipeline/results/isomer_rank/scripts/library_recall.py guard c1_mean_entropy
.venv/bin/python -I pipeline/results/isomer_rank/scripts/library_recall.py external c1_mean_entropy
.venv/bin/python -I pipeline/results/isomer_rank/scripts/library_recall.py write-set
.venv/bin/python -I pipeline/results/isomer_rank/scripts/library_recall.py end-to-end timsbench_plant_standards enveda_natural_products
```

The harness writes under this checkout's `build/library_recall/` and reads the `pubchem-only-share` and `exp-combined`
trees, the ensemble experiment's cosines and the embeddings file read-only.

