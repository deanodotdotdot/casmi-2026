# The library rule with a score gate (17 November 2026)

The ranking stage puts every candidate whose own reference spectra match the query at a mean cosine of 0.7 or more
before every other candidate. When the molecule itself has no reference spectrum, that rule promotes wrong candidates:
isomers that do have library spectra and fragment alike. This experiment read variants of the rule on the development
folds in two conditions, chose one by a rule written before the external check, and read the external check once.

**The variant chosen:** a candidate goes first only when its **best query spectrum's** cosine is **0.8 or more** and
its **score is within 4 of its molecule's best score** (library off). The promoted candidates are ordered by that
cosine. It is the option `library_rule` of the combiner's order, which the new set of weights
`ranker-glacier-fragments-analogues-library-gate` turns on. That set holds the default set's weights unchanged. The
default set and its output do not change.

**The result in short.** On the development folds the variant gains in both conditions on Enveda natural products
(+0.046 with the twins hidden, +0.053 with no reference). On Public natural products (never seen by the ranker) it
gains +0.021 with no reference and loses 0.006 with the twins hidden. On CASMI 2022 transfer's key row it gains +0.005
[+0.001, +0.012], so the public board would move by +0.001 to +0.003: noise. On the external check, molecules whose
answer has reference spectra lose with the twins hidden: −0.036 on CASMI 2022 transfer (76 molecules) and −0.106 on
CASMI 2017 (136 molecules). There, the score does not put the true library hit within 4 of the best, so the gate stops
true hits.

## The two conditions and the mix

- **Twins hidden** (board-like): the molecule's own acquisitions are hidden from the library; its other reference
  spectra stay.
- **No reference**: every reference spectrum of the molecule is hidden.
- **R**: the molecules whose answer has a library cosine with the twins hidden. Each molecule of R is read in both
  conditions. "Mix x %" is x × the difference with the twins hidden + (1 − x) × the difference with no reference, over R.
  The hidden test's mix is not known. Library search alone scored 0.169 on the public board, which suggests that
  about a fifth of the hidden test's molecules have reference spectra.

## The false promotions (development folds; `library_term_characterisation.txt`)

| | Enveda natural products (168) | Public natural products, never seen (844) |
|---|---|---|
| R | 164 | 721 |
| twins hidden: promoted answers / wrong candidates | 118 / 118 | 387 / 556 |
| molecules with a wrong promotion | 53 (31.5 %) | 248 (29.4 %) |
| mean cosine, median: answers / wrong | 0.864 / 0.788 | 0.865 / 0.796 |
| best spectrum's cosine, 90th percentile: answers / wrong | 0.950 / 0.936 | 0.974 / 0.989 |
| reference spectra read, median: answers / wrong | 154 / 18 | 30 / 24 |
| library-off rank, median: answers / wrong | 1 / 9 | 1 / 9 |
| promoted wrong candidate already above the answer by score | 32 % | 54 % |
| Tanimoto of the first wrong promotion to the answer: median; share ≥ 0.7 | 0.51; 34 % | 0.52; 26 % |
| wrong promotion of the answer's formula | 100 % | 98.8 % |

The cosine does not separate the answers from the wrong candidates: their distributions overlap, and on Public natural
products the wrong candidates' best spectra match better at the top. The score separates them better: the true hits
are first or second by the score alone, and the wrong ones are a median 9th. Half of the wrong candidates are close
analogues of the answer (Tanimoto 0.5 or more), all of the same formula. Several candidates are often promoted at once:
up to 27 in one molecule.

## The variants on the development folds

Paired differences in MRR@25 against the default set, over R. 62 variants were read (`library_term.json`); the main
ones:

| variant | Enveda: twins / no ref / mix 25 % | Public NP never seen: twins / no ref / mix 25 % | passes the rule |
|---|---|---|---|
| default (mean ≥ 0.7) | 0.845 / 0.680 | 0.712 / 0.528 | |
| a. mean ≥ 0.9 | −0.057 / +0.087 / +0.051 | −0.068 / +0.064 / +0.031 | no |
| b. best spectrum ≥ 0.7 | +0.098 / −0.052 / −0.015 | +0.022 / −0.054 / −0.035 | no |
| b. mean, 5+ matched peaks, ≥ 0.8 | −0.021 / +0.068 / +0.045 | −0.033 / +0.056 / +0.034 | no |
| c. mean ≥ 0.7, library-off rank ≤ 5 | −0.007 / +0.042 / +0.029 | −0.036 / +0.037 / +0.019 | no |
| c. mean ≥ 0.7, score within 4 of the first | +0.004 / +0.033 / +0.026 | −0.009 / +0.028 / +0.018 | yes |
| d. term w·g(mean cosine), no promotion (g a binned likelihood ratio, w cross-fitted) | −0.052 / +0.096 / +0.059 | −0.105 / +0.069 / +0.026 | no |
| d. term w·g(best spectrum), w = 2 | +0.054 / +0.010 / +0.021 | −0.009 / +0.001 / −0.002 | no |
| e. term, promotion at mean ≥ 0.9 | −0.038 / +0.061 / +0.036 | −0.047 / +0.052 / +0.027 | no |
| f. mean ≥ 0.7, promoted ones by score + term | +0.000 / +0.000 / +0.000 | −0.001 / +0.000 / −0.000 | no |
| **best spectrum ≥ 0.8, score within 4 of the first (chosen)** | **+0.046 / +0.053 / +0.051** | **−0.006 / +0.021 / +0.014** | **yes** |
| best spectrum ≥ 0.8, score within 5 of the first | +0.056 / +0.051 / +0.052 | −0.002 / +0.017 / +0.012 | yes |

The chosen variant at the mixes 10 / 25 / 50 %: Enveda +0.052 / +0.051 / +0.049; Public natural products never seen
+0.018 / +0.014 / +0.007. TIMS Bench plant standards (17 molecules): twins +0.059, no reference +0.110.

- The term (d) fitted at the 25 % mix chose the smallest weight on its grid. That is close to switching the library
  off, which on Enveda reads 0.782 in both conditions. A term strong enough to keep the true hits brings the false
  promotions back. A cosine-only rule cannot do better here, because the cosines of answers and wrong candidates overlap.
- The variants were chosen on all five development folds. **The choice cross-fitted** (for each fold, the rule applied
  to the other four folds over the 50 variants without a fitted part, and the chosen one read on the held-out fold;
  `library_term_crossfit.py`) reads nearly the same: Enveda natural products twins +0.047 [+0.007, +0.084], no
  reference +0.048 [+0.025, +0.072], mix 25 % +0.048 [+0.028, +0.070]; Public natural products never seen −0.009
  [−0.029, +0.009], +0.018 [+0.009, +0.028], +0.011 [+0.002, +0.021]. The folds chose the best spectrum at 0.8 with a
  margin of 3.5 or 5 four times, and the mean at 0.65 with a margin of 4 once.

## The rule, written before the external check

On each of Enveda natural products and Public natural products never seen: the gain with no reference over R above 0,
and the loss with the twins hidden over R at most a third of that gain. Among the variants that pass, the largest mean
25 % mix difference of the two datasets. "It gains" when that difference is above 0 on both. The chosen variant passes
(Public natural products: −0.0063 against a bound of −0.0070) and gains (+0.051, +0.014). The rule as written, with
the time of the choice, is in `library_term.json` (`rule`).

## The external check, read once

Paired by molecule against the default set, MRR@25 [95 % bootstrap interval over molecules]. Board-like is twins hidden.

| CASMI 2022 transfer | molecules | default | variant | difference |
|---|---:|---:|---:|---:|
| never seen, no reference left, annotated answer (the key row) | 172 | 0.378 | 0.384 | +0.005 [+0.001, +0.012] |
| never seen, no reference left, PubChem-only answer | 201 | 0.267 | 0.270 | +0.003 [+0.000, +0.009] |
| never seen, no reference left | 373 | 0.318 | 0.322 | +0.004 [+0.001, +0.008] |
| whole dataset | 468 | 0.413 | 0.410 | −0.003 [−0.011, +0.006] |
| whole dataset, no reference | 468 | 0.386 | 0.391 | +0.005 [+0.002, +0.009] |
| answer has a reference: twins hidden / no reference | 76 | 0.878 / 0.710 | 0.842 / 0.720 | −0.036 [−0.083, +0.009] / +0.011 [+0.001, +0.028] |

| CASMI 2017 | molecules | default | variant | difference |
|---|---:|---:|---:|---:|
| whole dataset, twins hidden | 164 | 0.708 | 0.628 | −0.081 [−0.126, −0.031] |
| whole dataset, no reference | 164 | 0.439 | 0.502 | +0.063 [+0.038, +0.092] |
| answer has a reference: twins hidden / no reference | 136 | 0.780 / 0.455 | 0.674 / 0.523 | −0.106 [−0.164, −0.047] / +0.068 [+0.040, +0.101] |
| never seen, no reference left | 20 | 0.399 | 0.432 | +0.033 [+0.001, +0.087] |

**The forecast.** The public board has moved by 0.26 to 0.57 of the key row's gain: +0.001 to +0.003 from 0.409.
That is far under the board's noise of 0.03. The key row can gain little from any library rule (its library-off reading
is 0.389).

**What the external check says.** The trade-off read on the development folds does not hold on the two CASMI sets.
On them, the loss with the twins hidden is more than three times the gain with no reference, so the variant fails the
rule there. The loss comes mostly from the cutoff, not from the gate: CASMI's true hits match their references less
well. With the twins hidden, 93 answers of CASMI 2017 reach the default's mean of 0.7 and 74 reach a best spectrum of
0.8, and the gate stops 9 of those 74 (12 %). On CASMI 2022 transfer the counts are 62 and 56, and the gate stops none.
On the development datasets the gate stops 2 % to 3 % of the answers at 0.8 or more. (This count was read after the
external check, to explain it; no variant was read on the external check again.) Enveda natural products, timsTOF natural products measured by the competition's
host, is the closest public set to the hidden test, and it reads +0.046 with the twins hidden and +0.053 with no
reference.

## The cost on Kaggle

None measurable: the stage already computes each query spectrum's best cosine before taking the mean, and the gate is
one maximum per molecule. The new set needs no file beyond its JSON in `weight_sets/`, which the code dataset ships.

## Reproduce

```sh
.venv/bin/python -I pipeline/results/isomer_rank/scripts/library_term.py pairs       # every library cosine, 5 datasets, 2 min
.venv/bin/python -I pipeline/results/isomer_rank/scripts/library_term.py capture --processes 4   # library-off scores, 12 min
.venv/bin/python -I pipeline/results/isomer_rank/scripts/library_term.py check enveda_natural_products public_natural_products   # the default reproduced
.venv/bin/python -I pipeline/results/isomer_rank/scripts/library_term_variants.py --out variants.json   # the development folds
.venv/bin/python -I pipeline/results/isomer_rank/scripts/library_term_crossfit.py crossfit.json   # the choice cross-fitted
.venv/bin/python -I pipeline/results/isomer_rank/scripts/library_term_char.py       # the false promotions
.venv/bin/python -I pipeline/results/isomer_rank/scripts/library_term_isomer.py isomer.json   # their similarity to the answer
.venv/bin/python -I pipeline/results/isomer_rank/scripts/library_term_external.py external.json   # the external check
.venv/bin/python -I pipeline/results/isomer_rank/scripts/library_term.py write-set   # weight_sets/ranker-glacier-fragments-analogues-library-gate.json
.venv/bin/python -I pipeline/results/isomer_rank/scripts/library_term.py end-to-end enveda_natural_products   # the stage itself
```

The harness reads the runs of the reading `pubchem-only-share` (`RUNS` in `library_term.py`) and writes under this
checkout's `build/library_term/`. It reproduces the default set's readings on every molecule of Enveda natural
products, TIMS Bench plant standards and Public natural products in all three conditions (the answer's place equal for
each molecule). The stage run end to end with the new set gives the harness's place for all 171 molecules of Enveda
natural products in both conditions: 0.8732 with the twins hidden, 0.7139 with no reference.

## The second reading: the default's cutoff kept, a score gate only

*Written before any reading of this variant on the external check.* The first external reading (above) led to this
second choice, on the manager's request: the hidden test's molecules with references will have references from other
laboratories and instruments, as CASMI's do, and the loss there came from the raised cutoff. So the cutoff stays the
default's exactly (the mean cosine of 0.7 or more, as the stage computes it): every candidate the new rule promotes is
one the default promotes. Only a gate on the library-off score is added: within a margin m of the molecule's best
score, or inside the score's first K. This is a disclosed second reading of the external check by this experiment.

**The rule** (the first rule, and one more condition): on each of Enveda natural products and Public natural products
never seen, over R, the no-reference gain above 0 and the twins-hidden loss at most a third of it; among the
development molecules whose answer the default promotes (twins hidden) at a mean cosine under 0.8, the "low-cosine true
hits" of the kind CASMI has, the variant keeps at least 90 % of those promotions; then the largest mean 25 % mix
difference of the two datasets. There are 137 such molecules: 27 of Enveda natural products, 4 of TIMS Bench plant
standards, 106 of Public natural products never seen.

**The development reading** (`library_term_gate.json`, `scripts/library_term_gate.py`), over R, twins hidden / no
reference / 25 % mix, and the share of low-cosine true hits kept:

| gate (the default's cutoff kept) | Enveda natural products | Public NP never seen | low-cosine hits kept | passes |
|---|---|---|---:|---|
| within 2 of the best score | −0.018 / +0.044 / +0.029 | −0.042 / +0.039 / +0.019 | 81 % | no |
| within 3 | +0.001 / +0.036 / +0.027 | −0.022 / +0.031 / +0.018 | 91 % | no |
| **within 4 (chosen)** | **+0.004 / +0.033 / +0.026** | **−0.009 / +0.028 / +0.018** | **95 %** | **yes** |
| within 5 | +0.006 / +0.031 / +0.025 | −0.006 / +0.024 / +0.017 | 96 % | yes |
| within 6 | +0.012 / +0.024 / +0.021 | −0.004 / +0.022 / +0.015 | 98 % | yes |
| within 8 | +0.009 / +0.014 / +0.013 | +0.001 / +0.017 / +0.013 | 99 % | yes |
| inside the score's first 5 | −0.007 / +0.042 / +0.029 | −0.036 / +0.037 / +0.019 | 80 % | no |
| inside the first 25 | −0.003 / +0.018 / +0.012 | −0.006 / +0.019 / +0.013 | 96 % | no |
| inside the first 50 | +0.002 / +0.013 / +0.010 | +0.001 / +0.016 / +0.012 | 99 % | yes |
| within 4 of the best score without the analogue term | +0.004 / +0.036 / +0.028 | −0.009 / +0.029 / +0.019 | 95 % | yes, not a candidate |

- **The order among the promoted.** By score instead of by cosine loses with the twins hidden for every gate (the
  default cutoff with no gate: Enveda −0.004, Public natural products −0.015) and changes nothing with no reference.
  The promoted candidates stay ordered by cosine.
- **The gate on the score without the analogue term** reads +0.0017 better at the 25 % mix than the chosen gate, within
  noise. Its inputs (every candidate's analogue term) exist here only for Enveda natural products and Public natural
  products, from the loss decomposition's tables; reading it on the guard and on CASMI 2017 would need the stage run
  again on them, and the stage would need the analogue column passed to the order. It is not a candidate.
- **The choice:** a candidate the default promotes keeps its promotion only when its library-off score is within 4 of
  its molecule's best. Public natural products passes narrowly (−0.009 against a bound of −0.0093). It needs no new
  code: the combiner's `library_rule` with `spectrum` mean, `cutoff` 0.7, `within` 4.

**The guard, read before the external check** (`scripts/library_term_guard.py`): GNPS timsTOF stress, the 2,341
molecules the ranker never saw, folds 0 to 4, assembled as the reading assembles a condition (the default's places
reproduced for all 2,341; no promotion left undecided by the first 100). Twins hidden / no reference:

| GNPS timsTOF stress, never seen, folds 0 to 4 | molecules | twins hidden | no reference |
|---|---:|---|---|
| all | 2,341 | +0.000 [−0.004, +0.004] | +0.018 [+0.014, +0.022] |
| annotated answer | 1,841 | +0.007 [+0.004, +0.011] | +0.018 [+0.014, +0.023] |
| PubChem-only answer | 500 | **−0.026 [−0.041, −0.012]** | +0.017 [+0.009, +0.025] |

A warning: with the twins hidden the gate stops true library hits of PubChem-only answers, which the class prior puts
far below the best score.

**The second external reading, read once** (`scripts/library_term_external_gate.py`). Paired against the default,
MRR@25 [95 % interval]:

| | molecules | twins hidden | no reference |
|---|---:|---|---|
| CASMI 2022 transfer: never seen, no reference left, annotated answer (the key row) | 172 | +0.002 [+0.001, +0.004] | +0.002 [+0.001, +0.005] |
| … PubChem-only answer | 201 | +0.003 [+0.000, +0.009] | +0.003 [+0.000, +0.009] |
| … never seen, no reference left | 373 | +0.003 [+0.001, +0.006] | +0.003 [+0.001, +0.006] |
| … whole dataset | 468 | +0.002 [+0.001, +0.005] | +0.003 [+0.001, +0.007] |
| … answer has a reference | 76 | +0.000 [+0.000, +0.000] | +0.008 [+0.000, +0.024] |
| CASMI 2017: whole dataset | 164 | **−0.038 [−0.074, −0.007]** | +0.049 [+0.029, +0.073] |
| … answer has a reference | 136 | **−0.051 [−0.093, −0.012]** | +0.055 [+0.031, +0.082] |
| Enveda natural products, development folds | 168 | +0.004 [−0.017, +0.023] | +0.032 [+0.016, +0.051] |

The board forecast from the key row: +0.001 (0.26 to 0.57 of +0.002), noise.

**The result: it fails.** The pass condition was no loss beyond noise with the twins hidden on both CASMI sets and a
gain with no reference. CASMI 2022 transfer passes: the gate stops none of its 62 promoted true hits. CASMI 2017 does
not: the gate stops 13 of its 93 promoted true hits (a median of 5.9 below the best score; 11 of them annotated
answers, 8 of molecules the ranker was trained on), and the twins-hidden loss excludes 0. With the guard's warning on
GNPS timsTOF stress's PubChem-only answers, no second set is written. The first set,
`ranker-glacier-fragments-analogues-library-gate`, stays as recorded; neither is proposed as the default.

What it says about the hidden test: a score gate stops wrong promotions for molecules without a reference (+0.018 to
+0.055 with no reference on every dataset read), but wherever the score ranks a true hit low (CASMI 2017's spectra,
PubChem-only answers) it stops true hits too. The mix of the two in the hidden test decides the sign, and the board's
key row cannot see it.
