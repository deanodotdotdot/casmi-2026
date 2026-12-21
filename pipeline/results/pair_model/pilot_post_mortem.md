# The pair model's pilot: post-mortem (22 November 2026)

**What this page is.** The full account of the first test of the pair model: what the test was for, what was built,
what ran, every result, why the model lost, what the test does and does not show, and how to run it again. It is
written for a reader who was not there, above all for the agent who takes the work up again on another GPU service.

**Where its numbers come from.** The pilot's readings are [pilot_readings.md](pilot_readings.md), written by
[`scripts/pilot_readings.py`](scripts/pilot_readings.py); that script and the rule it applies were finished before any
model existed. The study of the scores is [pilot_diagnosis.md](pilot_diagnosis.md), written by
[`scripts/pilot_diagnosis.py`](scripts/pilot_diagnosis.py) **after** the result. The design is
[docs/pair-model.md](../../docs/pair-model.md). The run's own records are named in section 11. Sections 6.2 to 6.5
interpret numbers; where a sentence is an inference and not a measurement, it says so. Section 9 holds proposals: none
of them is tested.

**The words used here.**

| word | meaning |
|---|---|
| the pair model | one transformer that reads a query spectrum's peaks and one candidate's simulated peaks as one sequence, and gives one number for the pair |
| the twin | the same model trained the same way, but without the measured peaks. It can learn only what a candidate gives away by itself. It is a control |
| GLACIER | the simulator that predicts a structure's [M+H]+ spectrum at 35 eV. It is frozen. It is the source of every candidate's simulated peaks |
| GLACIER's cosine | the ranking stage's matched-peak cosine between a measured spectrum and a candidate's simulation, here always over the [M+H]+ spectra that the pair model reads (`glacier_mh`). It is the fixed formula that the pair model was meant to replace |
| the shortlist | a molecule's first 100 candidates by the upstream score, as the ranking stage draws them |
| a group | one training example: one spectrum, its answer, and 15 rivals drawn from its shortlist |
| never seen | a development molecule (folds 0 to 4) that the ranker did not train on. The pair model did not train on it either |
| the memory sample | 250 training molecules of each training dataset, scored like the never-seen molecules, to show what the model does on molecules it trained on |
| the natural products | the never-seen molecules of Enveda natural products (130), TIMS Bench plant standards (17) and Public natural products (515): 662 molecules. The rule is judged on them |
| MRR@25 | the mean over molecules of 1 / the answer's place, 0 beyond place 25. The competition's metric |
| within the answer's formula | only the shortlisted candidates that have the answer's formula are ordered. Then the precursor's mass error cannot decide the order |

## 1. Summary

1. **The question.** Can a transformer that reads a spectrum's peaks and a candidate's simulated peaks together order
   a real shortlist better than GLACIER's fixed cosine, on molecules that no model saw? The user asked for a first
   run that costs $10 or less and tests the idea itself.
2. **The answer of this run is no.** Within the answer's formula the pair model reads 0.353 where GLACIER's cosine
   reads 0.435 on the natural products: −0.082 [−0.110, −0.053]. On GNPS timsTOF stress it reads 0.419 against 0.554:
   −0.135 [−0.152, −0.119]. The rule, written before the run, says "stop".
3. **The model does read the peaks.** It is 0.24 to 0.28 above the twin, which sees no measured peak. It learned a
   comparison, but a rough one: its order agrees with the cosine's order at a rank correlation of 0.43 to 0.53, and
   even a cosine with a tolerance of 1 Da beats it.
4. **The input was not the limit.** A cosine computed from the exact 100 measured and 100 simulated rows that the
   model reads gives 0.439 and 0.555, the same as the stage's own cosine. What the cosine uses is in the model's input.
5. **Training rewarded memory.** The twin, with no measured peak, orders the *training* molecules better than
   GLACIER's cosine does (0.50 against 0.45, and 0.68 against 0.60) and is near a random order on never-seen molecules
   (0.12 and 0.14). The model saw the same 6,476 answers 12 times, and remembering which candidate is the answer was
   the cheapest way to lower the loss.
6. **The run had no validation set, and that hid the failure until the end.** On groups of 16 the pair model's loss
   is 0.27 to 0.58 on training molecules and 1.62 to 1.71 on never-seen ones. Training's own log showed a loss of
   0.53 and the answer first in 79 % of the groups, which looked healthy.
7. **What the pilot does not show.** It does not show that a transformer cannot beat the cosine. It tested one model,
   on 6,476 training molecules, for 12 passes, read at its last pass only. It does show that this set-up fails, and
   why.
8. **Cost.** At most $4.67 of the $10 cap (Modal had billed $3.88 when this was written; the bill did not yet cover
   the last hour). The estimate before the run was about $5.40.
9. **State.** The design is stopped by its rule; whether it is closed is the user's decision. The user said on 22
   November 2026 that a later attempt will run on Google Cloud GPU credits with another agent. Sections 9 and 10 are
   written for that attempt.

## 2. What the pilot tested, and why

**The idea.** Today the ranking stage orders a molecule's candidates by a sum of terms: a prior, the formula's score,
the ranker's cosine, GLACIER's cosine, a fragment term, a loss term and an analogue term. Each evidence term squeezes
a comparison of many peaks into one number before the sum sees it. The pair model is one learned model in place of
the evidence terms. It reads the query's peaks and a candidate's evidence together and gives one number
([the design](../../docs/pair-model.md), "In short").

**The decisions that shaped it** (the user's, 21 and 22 November 2026; the design's section 10):

- The formula's score and the ranker's cosine are not inputs of the model and not terms of the final score. They
  select the shortlist upstream. The final order of a shortlist is `prior + w × pair`.
- The rivals of a training example are drawn properly from the stage's own shortlist; nothing corrects the loss
  afterwards. A model's lean towards the kind of molecule its training answers are is accepted as a fact of the data.
  The twin stays as a measurement only.
- The first run is a pilot that costs $10 or less and tests the idea itself.

**Why a pilot.** Three earlier records said that the idea could fail (the design's section 2, findings 3 to 5):
GLACIER's simulations are not sharp, a closer simulation did not rank better, and the ranker's spectrum encoder as it
was added nothing when compared with the simulations. None of them had trained a model to separate the answer from
the rivals of its shortlist by reading both peak lists. The pilot was that missing test, made as cheap as it could be:
it trained on shortlists that saved runs already held, so nothing had to be drawn or simulated.

**What it replaces.** The first term the pair model was to replace is GLACIER's cosine. So the pilot's deciding
reading is the pair model against GLACIER's cosine, on the same spectra and the same simulations.

## 3. What was built

All of it is in `pipeline/pair_model/` ([its README](../../pair_model/README.md)), with the readings script and
[`tests/test_pair_model.py`](../../tests/test_pair_model.py) (57 tests, one of them for a GPU only). One agent built
it and a second reviewed it (both Opus 5.5); section 3.8 lists what the review found.

### 3.1 The model

`pipeline/pair_model/model.py`, class `PairScorer`. It is the spectrum encoder of the ranker checkpoint `sim67`
(DreaMS), unchanged, with two small new parts.

| part | from | weights |
|---|---|---:|
| the front end: a row's m/z and intensity to 1,024 numbers (980 from the m/z through Fourier features, 44 from m/z and intensity) | `sim67.pt` | 7.4 million |
| seven transformer layers, 8 heads, width 1,024, pre-norm, with an attention bias from the difference of two rows' m/z | `sim67.pt` | 88.1 million |
| the adduct and energy tables, added to row 0 | `sim67.pt` | 0.08 million |
| a kind vector per kind of row (precursor, measured, candidate ion, simulated), added to the row | new; starts at zero, except the candidate ion's, which starts at the adduct and energy vectors that `sim67` gave a simulated spectrum ([M+H]+, 35 eV) | 4 × 1,024 |
| an output layer: row 0's last vector to one number | new; starts at zero | 1,025 |

In all 95,636,423 weights from `sim67` and 5,121 new ones (the run's record). The ranker's fingerprint encoder is not
used. `sim67` was trained to turn *one* spectrum into one vector; it never compared two spectra inside one sequence.

### 3.2 The rows of one sequence

One sequence is one query spectrum and one candidate, always exactly 202 rows (`pipeline/pair_model/tokens.py`):

```
row      kind           m/z                                     second number
0        precursor      the measured precursor m/z              1.1   (+ the adduct and energy vectors)
1-100    measured       a peak's m/z                            its intensity over the base peak
101      candidate ion  the candidate's [M+H]+ m/z              1.1
102-201  simulated      a simulated peak's m/z                  its intensity over the simulation's base peak
```

- The measured rows are the ranker's own (`featurise.preprocess_spectrum`): the 100 most intense cleaned peaks,
  intensities divided by the base peak, **not square-rooted**, with no cut below the precursor.
- The simulated rows are GLACIER's [M+H]+ simulation at 35 eV, as `sim67`'s training presented simulations: cleaned
  against the [M+H]+ m/z, the 100 most intense.
- A block with fewer peaks is filled with empty rows, so that a sequence's number does not depend on its batch (a
  test holds this).
- The twin's sequence is rows 0 and 101 to 201: 102 rows.
- The model reads [M+H]+ spectra only.
- The number of a candidate is the mean of its sequences' numbers over the molecule's [M+H]+ spectra, as GLACIER's
  term pools.

### 3.3 Training

`pipeline/pair_model/train.py`; the run's record holds the configuration.

| setting | value |
|---|---|
| one example | one training spectrum, its answer and 15 rivals: a group of 16 |
| the rivals | drawn evenly, without replacement, from the molecule's shortlisted candidates that may be drawn; drawn anew each pass |
| the loss | softmax cross-entropy over the group (minus the log of the answer's share); a model that knows nothing gives log 16 = 2.773 |
| a step | 16 groups: 256 sequences |
| a pass | every training spectrum once: 11,096 groups, 694 steps |
| passes | 12 (8,328 steps), fixed before the run from the cost estimate, not from any learning curve |
| pass 1 | the encoder frozen and in eval mode; only the 5,121 new weights train |
| passes 2 to 12 | every weight trains (except the Fourier frequencies), with DreaMS's dropouts of 0.1 |
| the optimiser | AdamW, weight decay 0.01; the encoder at a rate of 0.00001, the new parts at 0.001; one cosine decay over all 8,328 steps, no warm-up; gradients clipped at 1.0 |
| precision | bfloat16 autocast on the GPU, the m/z front end and the loss in float32 |
| the precursor rule | a training spectrum whose stored precursor is within 0.2 ppm of the theoretical mass (1,648 of 11,096) gets, each pass, an error drawn from the 9,209 measured errors of the training table's timsTOF spectra (median +1.9 ppm); never in scoring |
| the seed | 0 |
| the checkpoint | `state.pt` at the end of each pass, overwritten; `model.pt` at the end. **Only the last pass's model exists** |
| validation | **none**. The step count was fixed before the run, and the design read each result once at the end |

### 3.4 The tables

`pipeline/pair_model/table.py` builds both tables from the saved shortlists of the vendor set's runs on the evaluation
datasets, library off (the captures of the study set "Answers at places 2 to 25"), in about 160 s on the box. The
build is deterministic: built twice, every data file had the same SHA-256.

| table | molecules | [M+H]+ spectra | what |
|---|---:|---:|---|
| training | 6,476 | 11,096 | the development molecules (folds 0 to 4) that the ranker trained on: 1,419 of Public natural products (1,887 spectra) and 5,057 of GNPS timsTOF stress (9,209 spectra); 646,362 candidates, 602,228 distinct simulated blocks |
| reading | 3,085 | 5,060 | the 2,585 never-seen molecules (Enveda natural products 130, TIMS Bench plant standards 17, Public natural products 515, GNPS timsTOF stress 1,923) and the memory sample (250 training molecules of each training dataset); 307,534 candidates, 504,502 sequences to score |

A molecule is usable when its answer is shortlisted with a simulation and it has an [M+H]+ spectrum.

**What stays out of training** (checked by the build, every count 0): every molecule kept for the readings, the
exclusion lists (`exclude_keys.txt`, `exclude_alias_keys.txt`), the held-out list (`final_slice_t1.txt`), the
external check (CASMI 2022 transfer and CASMI 2017) and the placeholder test file's 400 molecules. The same holds for
rivals: of 639,886 training rivals, 2,290 may not be drawn (753 are answers of evaluation molecules that are not
training molecules, 1,536 are in the exclusion lists, 1 is a placeholder test molecule).

### 3.5 The twin

The same model, the same start, the same groups, the same steps, without rows 1 to 100. It was added after the plan's
review (finding 1: "a model can win by spotting the kind of candidate"). The design named two things a candidate
could give away by itself: being a documented molecule (99 to 100 % of the development natural products' answers are
annotated, and 31 to 38 % of their rivals), and having a simulation that `sim67` saw in its own training (true of no
development answer and of 17 to 39 % of the rivals). The pilot found a third, larger one: plain memory of the
training answers (section 6.3).

### 3.6 The readings and the rule

Fixed in `pilot_readings.py` before any model existed. All on the never-seen molecules' saved shortlists; differences
paired by molecule; 95 % intervals from 2,000 bootstrap draws of answers (a structure can be the answer of two
molecules, so a draw takes answers, not molecules).

1. **The comparison itself:** within the answer's formula, MRR@25 by the pair model minus MRR@25 by GLACIER's cosine.
2. **In today's score:** the saved final score with `w × pair` in place of GLACIER's term, against the saved score,
   over the shortlist. w gives the new term the spread of the term it replaces.
3. **Memory:** reading 1's measure on the memory sample beside the never-seen molecules; and how far the pair
   model's order follows the ranker's cosine.
4. **The twin** against a random order, and by kind of rival.
5. **For information:** the cascade's order; the pair model alone; readings 1 and 2 on the molecules that GLACIER
   never saw and on the molecules whose formula no training molecule has.
6. **For information:** the rivals that the training saw.

**The rule**, on the natural products: *go on* when reading 1 is above zero with its interval above zero and reading
2 is not below zero (and, when the twin is above a random order, when the pair model beats the cosine by more than
the twin beats a random order); *stop* when reading 1 is below zero with its interval below zero; otherwise the pilot
does not decide.

### 3.7 The cost guard

`pipeline/pair_model/guard.py`. Every launch on Modal goes through it. Each step has a hard time limit; `launch`
refuses a step whose worst case would take the pilot over $10; a watchdog stops every app at $9.50 by the larger of
Modal's bill and the clock. The worst case of the four steps was $9.39.

### 3.8 The two reviews

**The plan's review** (before the build; the design's section 11) found seven major points. The ones that mattered
most here: a model can win on the kind of candidate (hence the twin), a reading can be won on the precursor's mass
error (hence "within the answer's formula"), and padded rows change a number (hence 202 rows always).

**The build's review** (before any run; the design's section 12) found two blockers and five medium points, all fixed
before the run:

- **Blocker: the baseline was not like for like.** Reading 1 first compared the model, which reads [M+H]+ spectra,
  with the saved GLACIER term, which pools negative spectra too, where GLACIER is weak. GLACIER's own cosine over the
  [M+H]+ spectra reads +0.020 [+0.004, +0.035] against the saved term, so a model no better than GLACIER would have
  passed half of the rule. The baseline became `glacier_mh`.
- **Blocker: the cost guard could switch itself off.** One failed listing of Modal's apps made it mark every run as
  ended.
- **Medium:** the twin was not in the rule; no reading covered rivals that the training also saw; the intervals drew
  molecules, not answers; two faults in the guard's ledger; one wrong download command.

## 4. What ran

Everything ran on 22 November 2026 from commit `80f8a74f` of the branch `design/pair-model`. Times are the box's
(CET); the containers' logs are in UTC, one hour earlier.

| step | started | wall time | GPU | what it did | cost |
|---|---|---:|---|---|---:|
| the tables | 15:07 | 161 s | none (the box) | built again from the committed code; every data file identical to the reviewed build | $0 |
| the upload | 15:10 | under 1 min | none | the tables (741 MB) and `sim67.pt` (405 MB) to the Modal volume `mass-spec-pair-model` | $0 |
| the trial | 15:10 | 197 s with the image build; 112 s in the function | A100 80 GB | 200 steps of the pair model, 100 of the twin; the speeds, the memory, float32 against mixed precision | $0.10 billed |
| the pair model | 15:14 | 3,138 s; 3,068 s in the function | A100 80 GB | 12 passes | about $2.73 by the clock |
| the twin | 15:14 | 1,660 s; 1,595 s in the function | A100 80 GB | 12 passes, beside the pair model's run | $1.40 billed |
| the scoring | 16:06 | 507 s; 379 s of scoring | A100 80 GB | 504,502 sequences with each model, mixed precision | about $0.44 by the clock |
| the readings | 16:15 | under 1 min | none (the box) | `pilot_readings.py` | $0 |
| **all** | | | | | **at most $4.67** |

**Software in the container:** Python 3.12.10, torch 2.14.1+cu130, numpy 2.5.4, pandas 3.0.6, pyarrow 26.0.0 (the
box's versions, pinned in `modal_app.py`). The resources of one step: one A100 80 GB, 8 CPU cores, 32 GiB of memory.

**The cost in detail.** The guard's rate is $3.13 an hour for one step's container. Modal's bill is by the hour and
late: when this page was written it gave $0.1035 for the trial and $1.3983 for the twin, and it did not yet cover the
hour from 15:00 UTC, which holds the end of the pair model's run and the scoring. The guard's upper bound, by the
bill where it exists and by the clock elsewhere, is $4.67. `guard.py reconcile` updates the ledger when the bill is
complete.

| | estimated before the run | measured |
|---|---:|---:|
| the pair model's speed, every weight training | about 600 sequences a second | 718 |
| the pair model's speed, encoder frozen | | 1,087 |
| the twin's speed, every weight training | | 1,353 |
| peak GPU memory at 256 sequences a step | about 26 GB (from a CPU run) | 25.7 GB (the twin: 13.5 GB) |
| the pair model's 12 passes | about $3.00 | about $2.73 |
| the twin's 12 passes | about $1.60 | $1.40 |
| the scoring | about $0.40 | about $0.44 |
| the trial | about $0.40 | $0.10 |
| the total | about $5.40 | at most $4.67 |

**Float32 against mixed precision** (the trial, on its own model after 200 steps, 2,323 pairs of 24 training
spectra): the largest difference in a number is 0.045 where the mean spread within a spectrum is 1.54 (3 %); the
first candidate is the same for all 24 spectra; the mean Spearman correlation within a spectrum is 0.9999. Float32
scoring is 4.3 times slower (417 against 1,810 sequences a second). The trained models were not compared in float32.

**Nothing failed on Modal.** No step was restarted or preempted, and the guard stopped no step before its end.

## 5. The result

### 5.1 The verdict

**Stop.** On the natural products reading 1 is −0.082 with the interval [−0.110, −0.053], below zero. The other
conditions agree: reading 2 is below zero, and the pair model's margin over the cosine minus the twin's margin over a
random order is −0.136 [−0.170, −0.105].

### 5.2 The readings

MRR@25. The natural products: 662 molecules, 583 distinct answers. GNPS timsTOF stress: 1,923 molecules.

| reading | the natural products | GNPS timsTOF stress |
|---|---|---|
| **1. pair − GLACIER's cosine, within the answer's formula** | **−0.082 [−0.110, −0.053]** | **−0.135 [−0.152, −0.119]** |
| … MRR@25 by the pair model / by GLACIER's cosine | 0.353 / 0.435 | 0.419 / 0.554 |
| … against the saved term (every spectrum of GLACIER's family; for information) | −0.062 [−0.091, −0.033] | −0.135 [−0.152, −0.119] |
| **2. `w × pair` in place of GLACIER's term, over the shortlist** (w = 0.608) | −0.024 [−0.040, −0.008] | −0.049 [−0.059, −0.039] |
| … MRR@25 with it / the saved score | 0.731 / 0.755 | 0.686 / 0.734 |
| **4. the twin − a random order, within the answer's formula** | +0.055 [+0.038, +0.072] | +0.044 [+0.034, +0.054] |
| … the twin's number: annotated rivals − other rivals | +0.547 [+0.453, +0.643] | +0.544 [+0.469, +0.619] |
| … the pair model − the twin, within the answer's formula | +0.238 [+0.209, +0.265] | +0.281 [+0.265, +0.298] |
| … (pair − GLACIER) − (twin − random), the rule's margin | −0.136 [−0.170, −0.105] | −0.179 [−0.197, −0.161] |
| **5. the cascade − the full score** (w' = 0.965) | −0.071 [−0.097, −0.045] | −0.122 [−0.138, −0.107] |
| … the pair model alone − the full score | −0.404 [−0.435, −0.371] | −0.348 [−0.366, −0.330] |
| … reading 1 on the molecules GLACIER never saw | +0.019 [−0.060, +0.099] (61 molecules) | −0.159 [−0.179, −0.136] (1,334) |
| … reading 2 on the molecules GLACIER never saw | −0.048 [−0.127, +0.026] | −0.063 [−0.077, −0.048] |
| … reading 1, the answer's formula not a training formula | −0.081 [−0.117, −0.046] (359) | −0.141 [−0.160, −0.122] (1,610) |
| **6. reading 1 on shortlists cut to the answer and the rivals that training never saw** | −0.079 [−0.107, −0.051] | −0.130 [−0.147, −0.114] |
| … the pair model's number: rivals that are training answers − other rivals | +1.984 [+1.500, +2.488] | +0.791 [−0.139, +1.745] |
| … the twin's number: rivals that are training answers − other rivals | +3.273 [+2.912, +3.638] | +6.384 [+5.820, +6.991] |

**Reading 3, memory.** Reading 1's measure on the training molecules of the memory sample beside the never-seen ones:

| dataset | memory sample (training molecules) | never seen |
|---|---|---|
| Public natural products | +0.171 [+0.117, +0.224] | −0.081 [−0.111, −0.050] |
| GNPS timsTOF stress | +0.174 [+0.128, +0.224] | −0.135 [−0.152, −0.119] |

How far the pair model's order follows the ranker's cosine, minus how far GLACIER's cosine follows it (a difference
of mean Spearman correlations): −0.007 [−0.022, +0.010] on the never-seen natural products and −0.012 [−0.022,
−0.001] on never-seen GNPS timsTOF stress.

### 5.3 The training curves

The mean loss of each pass and the share of groups with the answer first, on the training groups.

| run | 1 (frozen) | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| the pair model | 1.934 / 36 % | 1.766 / 42 % | 1.364 / 53 % | 1.168 / 60 % | 1.005 / 64 % | 0.891 / 68 % | 0.792 / 71 % | 0.696 / 75 % | 0.626 / 77 % | 0.592 / 78 % | 0.553 / 79 % | 0.535 / 79 % |
| the twin | 2.618 / 12 % | 2.564 / 15 % | 2.388 / 21 % | 2.215 / 27 % | 2.008 / 34 % | 1.773 / 42 % | 1.552 / 48 % | 1.324 / 56 % | 1.135 / 62 % | 1.008 / 66 % | 0.939 / 68 % | 0.902 / 69 % |

Two things to see. First, with the encoder frozen and only 5,121 weights training, the pair model reaches a loss of
1.93 in one pass (1.83 over the pass's last tenth). Second, the twin's curve: a model with no measured peak ends with
the answer first in 69 % of its training groups. Section 6.3 says what that means.

## 6. Why it is worse: the diagnosis

Every number of this section is from [pilot_diagnosis.md](pilot_diagnosis.md), a study made after the result, on the
development folds. Its parts are named A to G there.

### 6.1 The input holds what the cosine uses (part G)

The first question after the result: does the model's input hold the information at all? The model reads 100
measured rows and 100 simulated rows. The stage's cosine reads its own peak lists (the 60 strongest measured peaks,
cut below the precursor). So the study computed a matched-peak cosine from the model's own rows.

| the cosine, on never-seen molecules, within the answer's formula | the natural products | GNPS timsTOF stress |
|---|---:|---:|
| the stage's own cosine (`glacier_mh`) | 0.435 | 0.554 |
| the stage's rule on the model's rows (the cut, the 60 strongest, square-root intensities, one-to-one matching within max(0.01 Da, 15 ppm)) | 0.439 | 0.555 |
| all 100 rows, no cut, square-root intensities, the same tolerance | 0.431 | 0.539 |
| all 100 rows, no cut, **the intensities as the model sees them** (no square root), the same tolerance | 0.320 | 0.436 |
| all 100 rows, no cut, square root, 0.003 Da | 0.426 | 0.488 |
| all 100 rows, no cut, square root, 0.03 Da | 0.423 | 0.533 |
| all 100 rows, no cut, square root, 0.1 Da | 0.403 | 0.519 |
| all 100 rows, no cut, square root, 1 Da | 0.385 | 0.494 |
| **the pair model** | **0.353** | **0.419** |

- **The information is in the input.** The stage's rule applied to the model's rows gives the stage's result (the two
  agree at a correlation of 0.998 over 194,281 candidates). The pilot did not fail because of what the model was
  given.
- **The square root is worth 0.10 to 0.11.** The same cosine without it reads 0.320 and 0.436. The model is given
  the intensity over the base peak, as DreaMS reads it. The pair model's level (0.353 and 0.419) is the level of a
  cosine without the square root. **This is a match of levels, not proof of what the model computes:** the pair
  model's order agrees more with the square-root cosine (a rank correlation of 0.54 and 0.42) than with the plain one
  (0.45 and 0.34).
- **Even a coarse cosine beats the model.** With a tolerance of 1 Da the cosine reads 0.385 and 0.494; the pair model
  is 0.031 and 0.075 below it. So the model's weakness is not only a matter of fine mass resolution.

### 6.2 The model learned a rough comparison (parts A and C)

- **It reads the peaks.** The twin reads 0.116 and 0.138; the pair model 0.353 and 0.419. The measured peaks are
  worth 0.24 to 0.28.
- **Its order is partly the cosine's.** The mean rank correlation between the pair model's order and the cosine's
  order, within the answer's formula, is 0.53 on the natural products and 0.43 on GNPS timsTOF stress.
- **It separates the answer less sharply.** In standard scores within a molecule's candidates, the answer stands at
  +1.86 by the cosine and +1.39 by the pair model on the natural products, and at +2.33 against +1.50 on GNPS
  timsTOF stress.
- **It puts fewer answers first.** On the natural products the cosine has the answer first for 29 % of the molecules
  and the pair model for 21 %. Both have it first for 95 molecules, the cosine alone for 96, the pair model alone for
  43, neither for 428. The pair model places the answer better than the cosine for 189 molecules and worse for 301.

**An inference, not a measurement:** the cosine has the comparison built in (match a measured peak to a simulated
peak of the same mass, weigh by the square root of both intensities, sum). The pair model had to learn all of it
from 6,476 molecules, starting from an encoder that had only ever read one spectrum at a time. What it learned in
that time is a blurred version of the same comparison.

### 6.3 Training rewarded memory of the answers (parts A and F)

This is the main finding of the study.

**The twin on training molecules.** MRR@25 within the answer's formula:

| molecules | a random order | GLACIER's cosine | the pair model | the twin |
|---|---:|---:|---:|---:|
| the natural products, training molecules (the memory sample, 250) | 0.101 | 0.452 | 0.623 | 0.497 |
| the natural products, never seen (662) | 0.061 | 0.435 | 0.353 | 0.116 |
| GNPS timsTOF stress, training molecules (the memory sample, 250) | 0.128 | 0.604 | 0.779 | 0.681 |
| GNPS timsTOF stress, never seen (1,923) | 0.094 | 0.554 | 0.419 | 0.138 |

The twin sees no measured peak. On training molecules it still beats GLACIER's cosine. It can only do that by
remembering which candidate is the answer. On never-seen molecules that memory is worth almost nothing: the twin is
0.05 above a random order.

**The same loss, on training and on new molecules.** The study computed the training loss itself (the answer and 15
rivals drawn evenly from the shortlist) on the reading table:

| model | molecules | loss | answer first |
|---|---|---:|---:|
| the pair model | the natural products, training molecules | 0.578 | 79 % |
| the pair model | the natural products, never seen | 1.714 | 47 % |
| the pair model | GNPS timsTOF stress, training molecules | 0.274 | 90 % |
| the pair model | GNPS timsTOF stress, never seen | 1.619 | 53 % |
| the twin | the natural products, training molecules | 0.958 | 70 % |
| the twin | the natural products, never seen | 3.284 | 16 % |
| the twin | GNPS timsTOF stress, training molecules | 0.524 | 83 % |
| the twin | GNPS timsTOF stress, never seen | 4.303 | 13 % |

A model that knows nothing gives 2.773 and 6 %.

- **The pair model's loss on new molecules is three to six times its loss on training molecules.** A validation set
  would have shown this during the run.
- **The twin on new molecules is worse than knowing nothing** (3.28 and 4.30 against 2.77). It is confident and
  wrong: what it learned about candidates is memory, not a rule that carries over.
- **The pair model carries the same memory.** On the never-seen natural products' shortlists, a rival that is a
  *training answer* gets a number 1.98 [1.50, 2.49] higher than the other rivals from the pair model, and 3.27 higher
  from the twin (reading 6). The pair model remembers training answers as answers. On GNPS timsTOF stress the pair
  model's difference is +0.79 with an interval that holds zero (175 such rivals), and the twin's is +6.38.

**Why memory won** (an inference). The model has 95.6 million weights. It saw 6,476 answers, each in 12 passes, about
20 times in all (11,096 spectra a pass). To lower the loss it could learn a better comparison of peaks, which is
hard and helps a little on each example, or remember that a given simulated spectrum is an answer, which is easy and
drives that example's loss towards zero. From the second pass on, every weight could do the second.

**What the frozen pass suggests** (an inference from numbers that are not on the same footing). After pass 1, with
only 5,121 trainable weights, the training loss was 1.83 to 1.93; so few weights cannot remember 6,476 answers. At
the end, after eleven more passes with every weight, the loss on never-seen molecules was 1.62 to 1.71. If the two
are comparable, most of what carries over to new molecules was learned in the first pass, and the eleven later passes
bought mostly memory. They are not strictly comparable: pass 1's loss is on training molecules, which `sim67` itself
knows, and with drawn precursor errors. Only a run that reads new molecules at every pass can settle it (section 9.1).

### 6.4 The loss is even across kinds of molecule (parts B and E)

The pair model is below the cosine in every part the study looked at. No single kind of molecule explains the gap.

| never seen, by dataset | molecules | GLACIER's cosine | the pair model | pair − GLACIER |
|---|---:|---:|---:|---|
| Enveda natural products | 130 | 0.506 | 0.416 | −0.089 [−0.154, −0.021] |
| TIMS Bench plant standards | 17 | 0.397 | 0.352 | −0.046 [−0.166, +0.079] |
| Public natural products | 515 | 0.418 | 0.337 | −0.081 [−0.111, −0.050] |
| GNPS timsTOF stress | 1,923 | 0.554 | 0.419 | −0.135 [−0.152, −0.119] |

By quarter of the natural products (GLACIER's cosine / the pair model):

- **by the answer's own cosine** (how well the answer's simulation matches the measurement): 0.19 / 0.17 in the
  lowest quarter, then 0.43 / 0.29, 0.51 / 0.46, and 0.61 / 0.50 in the highest. Where the simulation matches best,
  the cosine finds the answer and the pair model still loses 0.11. Where it matches worst, neither can do much.
- **by precursor m/z:** 0.47 / 0.30 below 275, then 0.44 / 0.38, 0.44 / 0.34, and 0.40 / 0.39 above 451. The gap is
  largest for the lightest molecules and almost closed for the heaviest.
- **by the number of measured peaks:** 0.42 / 0.35, 0.47 / 0.36, 0.42 / 0.35. No trend.

On GNPS timsTOF stress the gap grows with the number of measured peaks (0.51 / 0.43 for under 30 peaks, 0.56 / 0.34
for 98 to 100) and with the number of candidates.

### 6.5 What the pair model holds beyond the cosine (part D)

A sum of the two orders, in standard scores within a molecule's candidates of the answer's formula:

| the order | the natural products, against GLACIER's cosine | GNPS timsTOF stress |
|---|---|---|
| z(GLACIER) + 0.25 z(pair) | +0.021 [+0.007, +0.034] | +0.009 [+0.002, +0.015] |
| z(GLACIER) + 0.5 z(pair) | +0.020 [+0.004, +0.037] | +0.014 [+0.004, +0.023] |
| z(GLACIER) + 1 z(pair) | +0.009 [−0.012, +0.028] | +0.005 [−0.007, +0.016] |
| z(GLACIER) + 2 z(pair) | −0.007 [−0.031, +0.017] | −0.015 [−0.029, −0.002] |

With a small weight the pair model adds about 0.01 to 0.02 to the cosine. **No weight was chosen before the result,**
so this is a hint and not a finding, and it is under the 0.03 that counts as noise on the board. It says that the
pair model's order is not only a worse copy of the cosine: it holds a little that the cosine lacks. Reading 2 already
said that it does not hold enough to replace the term.

Subtracting the twin's number from the pair model's makes it worse (−0.107 and −0.067 at half weight): the twin's
number is not a clean estimate of the memory inside the pair model.

### 6.6 What was checked and ruled out

| a possible cause | the check | the finding |
|---|---|---|
| the model's input lacks what the cosine uses | the stage's cosine computed from the model's own rows (6.1) | ruled out: 0.439 and 0.555 |
| the baseline is not like for like | the baseline is GLACIER's cosine over the same [M+H]+ spectra and the same simulations; with it as a stand-in for the model, reading 1 is exactly 0 | ruled out; against the first, weaker baseline the model also loses (−0.062) |
| the scoring path is broken | the same path gives the training molecules of the memory sample 0.62 and 0.78 | ruled out |
| training and scoring build different rows | one function builds both (`tokens.pair_sequences`); a test holds it | ruled out |
| a number depends on its batch | a test: the same alone, in any batch, at any place | ruled out |
| the tables leak a reading molecule into training | the build's checks, and the review's own recount from the structures | ruled out |
| mixed precision | float32 against mixed precision in the trial: 3 % of a spectrum's spread, the same first candidate | not the cause, as far as the trial's untrained model shows |
| the mass error decides it | reading 1 is within one formula | ruled out for reading 1 |
| the model only repeats the ranker's cosine (the design's risk 5) | reading 3: the pair model's order is no closer to the ranker's cosine than GLACIER's cosine is (−0.007, −0.012) | did not show |
| rivals that the training saw | reading 6: on shortlists without them reading 1 is −0.079 and −0.130 | not the cause |
| one kind of molecule | 6.4 | no; the loss is general |
| GLACIER's memory of the molecule flatters the cosine | reading 1 on the molecules GLACIER never saw: +0.019 [−0.060, +0.099] on 61 natural products, −0.159 on 1,334 GNPS molecules | not decided on the natural products (61 molecules); not the cause on GNPS timsTOF stress |

### 6.7 What was not tested

- **Any earlier pass.** Only the last pass's model exists. Whether pass 1, 2 or 3 reads better on new molecules is
  not known.
- **More training molecules,** or fewer passes over them.
- **A model that cannot remember** (the encoder frozen throughout, or a small trained part).
- **A model that starts from the cosine** (the cosine as a part of the number, or matched-peak marks on the rows).
- **Square-root intensities as the input.**
- **Another start than `sim67`** (the released DreaMS weights, or `final30`).
- **The trained models in float32.**
- **The external check.** It was not read, as the design fixed.

## 7. What the pilot shows, and what it does not

**It shows:**

1. This model, trained this way, is worse than GLACIER's cosine by 0.08 on the natural products and 0.14 on GNPS
   timsTOF stress, and the intervals are clear of zero. Every dataset, every part of section 6.4 and both populations agree.
2. The model's input is enough to reach the cosine's level. The failure is in the learning.
3. A model of this size on 6,476 answers for 12 passes learns the answers by heart, and that memory does not carry
   over.
4. The training log alone cannot tell a model that learns from one that remembers. The pair model's log showed 79 %.
5. The cost and speed of such a run are now measured, not estimated (section 9.5).
6. The readings and their rule worked: the verdict is clear, and the review's fix of the baseline mattered (without
   it, a model equal to GLACIER would have read +0.020).

**It does not show:**

1. That a transformer over both peak lists cannot beat the cosine. The design said before the run: "A failed pilot
   is weaker evidence than a passed one: its 6,476 training molecules are few."
2. That more data would be enough. Nothing in the pilot measures how the reading moves with the number of training
   molecules.
3. Anything about the later stages of the design (the fragment marks, the library relatives, negative spectra).
4. Anything about the board. The pilot reads development molecules only.

**How to read the "stop".** The rule was written to stop spending early when the first cheap test fails, and it did
that. The design stands closed unless the user decides otherwise. The diagnosis says that the cheap test was weaker
than it looked, for a reason that can be removed (the memory shortcut and the missing validation). A second cheap
test that removes it is a fair use of free GPU credits. Buying the larger table before such a test is not.

## 8. What went well, and what went wrong

**What went well.**

- **The rule was written before the run,** and the readings script was tested before a model existed. There was
  nothing to argue about after the result.
- **Two independent reviews paid for themselves.** The plan's review added the twin and the reading within one
  formula. The build's review found the baseline that was not like for like, which would have turned a tie into a
  pass, and the guard that could switch itself off.
- **The twin and the memory sample made the diagnosis possible.** Without them the result would be one number, −0.082,
  with no cause.
- **The trial step first.** For $0.10 it showed that the image builds, that the model fits in memory, and how fast it
  runs, before the two long runs started.
- **The cost guard held,** and the estimate was right within 15 %.
- **The tables are deterministic** and their record carries every input's hash, so the run can be repeated.

**What went wrong.**

- **No validation during training.** The design gave the pilot "no validation groups of its own: its step count is
  fixed before the run". That saved a decision and cost the one signal that would have shown the failure at pass 2
  or 3.
- **One checkpoint.** `state.pt` is overwritten at each pass. After the run, no earlier pass can be read. Keeping
  twelve models of 383 MB would have cost nothing that matters.
- **The number of passes came from the budget, not from learning.** Twelve passes fitted under $10, so twelve passes
  ran.
- **The design saw two kinds of memory and missed the plain one.** It planned for a model that repeats the ranker's
  cosine (risk 5) and for a model that spots the kind of candidate (section 5.5). It did not plan for a model that
  simply remembers 6,476 answers, although the same repository had recorded that "learned terms gain by memory"
  (the design's finding 6).
- **The training log gave false comfort.** During the run the pair model's 79 % was reported pass by pass. Only the
  twin's 69 % showed that the number meant little.
- **The model must rediscover what the baseline has by construction.** The cosine's square root alone is worth 0.10
  to 0.11 (6.1). The pilot gave the model raw rows and no part of the comparison. That was the design's choice, made
  to test whether a model can learn the comparison by itself; the pilot's answer is "not from this much data".

## 9. For the next attempt

**Everything in this section is a proposal.** Nothing here is tested. The user decides what runs.

### 9.1 Needed whatever else changes

1. **A validation set, read at every pass.** Compute, at the end of each pass, the loss on groups of 16 and reading
   1's measure on molecules that the model does not train on. `pilot_diagnosis.py`'s `group_loss` and
   `pilot_readings.py`'s functions already compute both from a score file.
2. **Which molecules validate.** A validation set taken from the training molecules is not enough by itself: `sim67`
   trained on all of them, so a model that starts from `sim67` is flattered there. A proposal: a fixed half of the
   never-seen molecules of GNPS timsTOF stress (1,923 molecules; a stress set, and not what the rule is judged on)
   validates, and the natural products are kept for the one reading under the rule. This uses up part of a
   development set, so it is the user's decision.
3. **Keep the model of every pass** (12 × 383 MB), and choose the pass on the validation set only, before the
   natural products are read.
4. **Report the twin's training curve beside the pair model's** from the first pass. The gap between them, not the
   pair model's own number, is what the log should show.
5. **Keep the readings, the rule, the twin and the memory sample as they are.** They worked.

### 9.2 Ways to take the memory shortcut away

| way | what it is | cost and risk |
|---|---|---|
| fewer passes | stop when the validation loss stops falling | free once 9.1 is in place; may stop before the comparison is learned |
| more distinct molecules, each seen about once | the larger table of the design's stage 0, from the cleaned table (231,683 molecules) | the dear part is not the GPU: every training molecule needs its shortlist drawn by the upstream stages and about 87 distinct simulations (section 9.5) |
| a part that cannot remember | the encoder frozen for the whole run (5,121 trainable weights reached a training loss of 1.83), or only the last layers trained, or small added layers | cheap; may cap what the model can learn |
| stronger regularisation | more weight decay, more dropout, the simulated rows thinned at random | cheap; unknown effect on a memory that is keyed on the candidate |
| a loss that a candidate alone cannot lower | for example, also ask which of several spectra a candidate belongs to: a number that depends on the candidate alone cancels there | needs other spectra of nearly the same mass to be a real question; few exist |
| the twin's number as an offset in training | the pair model learns only what the twin cannot explain | **the user rejected this on 22 November 2026**, before these numbers existed, because it also removes true signal. The pilot now shows that on new molecules the twin's signal is worse than nothing (6.3). The decision stays the user's |

### 9.3 Ways to give the model the comparison

| way | what it is | cost and risk |
|---|---|---|
| start from the cosine | the number is `a × cosine + pair`, with the output layer at zero and `a` learned: at step 0 the order is the cosine's, and training can only move away from it | cheap; with the memory shortcut still open the model can still drift below the cosine on new molecules, and validation would show it. Note that reading 1 then asks "does it beat the cosine it contains" |
| mark the matches on the rows | on each measured row, the matched simulated intensity within the tolerance (and on each simulated row, the matched measured intensity); the design's annotation layer (its section 3.3) carries such numbers | a small build in `tokens.py` and `model.py`; the model then learns which matches matter, not how to match |
| square-root intensities | give the rows the square root of the intensity | one line; but `sim67`'s front end was trained on plain intensities, so the start is off its training range |

The first two change the question from "can the model learn the comparison" to "can the model improve a comparison
it is given". For the goal of replacing the term, the second question is the one that matters.

### 9.4 A proposed order of runs

Each run is about 50 minutes of one A100 for the pair model and 27 for a twin, on the pilot's tables, which exist.

1. **The pilot again with 9.1 in place.** The same model and settings, a model kept at every pass, the validation
   reading at every pass. It answers what 6.3 can only infer: does the reading on new molecules peak early and fall,
   or rise and flatten?
2. **A model that cannot remember:** the encoder frozen for all passes. It gives the level that the pretrained
   encoder reaches on new molecules without memory.
3. **A model that starts from the cosine** (9.3, the first or second way), with its twin.
4. **Then decide on the larger table**, with the curves of runs 1 to 3 in hand. If none of them reaches the cosine
   on validation, the larger table is not worth its cost.

Each design is read once on the natural products, by the pilot's rule, at the pass that the validation set chose.

### 9.5 Planning numbers, measured in this run

| what | value |
|---|---|
| training speed, 202 rows a sequence, every weight, bfloat16, one A100 80 GB | 718 sequences a second |
| training speed, encoder frozen | 1,087 sequences a second |
| the twin's training speed (102 rows), every weight | 1,353 sequences a second |
| peak GPU memory at 256 sequences a step | 25.7 GB (the twin: 13.5 GB) |
| one pass over the pilot's 11,096 spectra | 247 s (the twin: 131 s) |
| scoring speed, mixed precision, batches of 512 | 1,974 sequences a second (the twin: 4,102); float32 is 4.3 times slower |
| scoring the whole reading table (504,502 sequences) | 256 s (the twin: 123 s) |
| time to load the table and the checkpoint | 6 to 11 s; writing a checkpoint about 5 s |
| a model file | 383 MB; a training state with the optimiser 1.15 GB |

**Arithmetic from these, not measurements:**

- One million sequences of 202 rows take about 1,390 s of one A100 80 GB.
- The cleaned table has 1,428,705 spectra of 231,683 molecules before the exclusions and before the limit to [M+H]+
  spectra. At most 22.9 million sequences a pass, so at most about 9 hours of one A100 for one pass.
- **The larger table's cost is mostly not on the GPU.** The pilot's 9,061 molecules needed 786,618 distinct candidate
  simulations (87 a molecule), all of which the saved runs already held. GLACIER simulated 831,511 structures in
  8,658 s on the box (8 processes of 4 threads: 96 structures a second;
  [simulate_MH_35eV.json](../glacier/simulate_MH_35eV.json)). At 87 a molecule, 231,683 molecules need about 20
  million simulations, about 58 hours of the box at that rate, less what the stores already hold. Each molecule also
  needs its shortlist drawn by the formula stages, the isomer index and the ranker; that time is not estimated here.
  Measure both on a sample before planning the table.

### 9.6 The rule for the next run

Keep the pilot's rule and its readings. Add two sentences before the run: which molecules validate, and that the
pass is chosen on them alone. Fix every number of the rule before the first reading, as this time.

## 10. How to run it again

### 10.1 What a run needs

- **The code:** `clean/`, `pipeline/__init__.py`, `pipeline/paths.py`, `pipeline/isomer_rank/` and
  `pipeline/pair_model/` of this repository. That is exactly what `modal_app.py` puts into its image, and the run
  proved it is enough for training and scoring.
- **Python 3.12** with torch 2.14.1 (a CUDA build), numpy 2.5.4, pandas 3.0.6 and pyarrow 26.0.0.
- **The inputs:** the training table (`table/train/`, 8 files), the reading table (`table/read/`, 7 files),
  `table/record.json`, in all 741 MB; and the ranker checkpoint `sim67.pt` (405 MB). Section 11 gives where they are
  and their hashes.
- **A GPU with bfloat16 and at least 32 GB** for the pilot's step of 256 sequences (the peak was 25.7 GB). An A100
  of 40 GB or 80 GB fits. A card of 24 GB or less does not fit this step; `groups_per_step` is a field of
  `train.Config` and not yet a command-line option. On a card without bfloat16, `--float32` runs, several times
  slower.

### 10.2 The commands on any GPU machine

From the repository root, with the tables under `T/` and the outputs under `R/`:

```sh
# the tables, if they are not copied: about 3 minutes on the box, no GPU (it needs the saved shortlists: section 11)
.venv/bin/python -I pipeline/pair_model/table.py

# a short trial first: the speeds, the memory, float32 against mixed precision (about 2 minutes on an A100)
python -I -c "import sys; sys.path.insert(0, '.'); from pipeline.pair_model.train import trial; trial(table='T/train', ranker='sim67.pt', out='R/trial', device='cuda')"

# the pair model and the twin (about 51 and 27 minutes on an A100 80 GB)
python -I pipeline/pair_model/train.py --table T/train --ranker sim67.pt --out R/pair --passes 12 --device cuda
python -I pipeline/pair_model/train.py --table T/train --ranker sim67.pt --out R/twin --passes 12 --device cuda --twin

# the scores of the reading table (about 4 and 2 minutes)
python -I pipeline/pair_model/score.py --model R/pair/model.pt --out R/scores/pair.parquet --table T/read --device cuda --precision mixed
python -I pipeline/pair_model/score.py --model R/twin/model.pt --out R/scores/twin.parquet --table T/read --device cuda --precision mixed

# back on the box (no GPU): the readings and the study
.venv/bin/python -I pipeline/results/pair_model/scripts/pilot_readings.py --pair R/scores/pair.parquet --twin R/scores/twin.parquet \
    --pair-record R/pair/record.json --twin-record R/twin/record.json --out SOME/NEW/DIR
.venv/bin/python -I pipeline/results/pair_model/scripts/pilot_diagnosis.py --pair R/scores/pair.parquet --twin R/scores/twin.parquet \
    --pair-record R/pair/record.json --twin-record R/twin/record.json --out SOME/NEW/DIR
```

- **Give the readings a new `--out`.** By default both scripts write into `pipeline/results/pair_model/` and would
  overwrite this pilot's pages.
- A training run that is started again in the same `--out` with the same settings resumes after its last finished
  pass.
- The readings and the study run on the box, not on the GPU machine: they read the saved shortlists (section 11).
- A run on another machine will not give the same numbers bit for bit. The seed fixes the draws, not the GPU's
  arithmetic.

### 10.3 What is specific to Modal

- `modal_app.py`: the image, the volume and the four functions. On another service, the commands of 10.2 replace it.
- `guard.py`: it lists Modal's apps and reads Modal's bill. **It does not guard a run anywhere else.** A run on
  another service needs its own bounds before it starts: a time limit on each command (for example `timeout`), a
  machine that stops itself when the command ends, and a budget alert on the account. Check the service's current
  documentation for how to set a maximum run time on a machine; do not rely on memory of the flags.
- The Modal volume `mass-spec-pair-model` still holds the tables, `sim67.pt`, the three runs' directories (with the
  two training states of 1.15 GB, which exist nowhere else) and the scores. The two models, the logs, the records
  and the scores are also on the box (section 11).

### 10.4 Rules of the repository to settle before a run elsewhere

- **AGENTS.md says "GPU training on Modal".** The user said on 22 November 2026 that a later attempt will use Google
  Cloud GPU credits. The integrator should change that line when the work starts, so that the next agent does not
  have to choose between the rule and the task.
- **The data rules do not change:** permitted public data and models only; the held-out list and the external check
  stay out of training; `data/` is never executed. The tables hold public spectra, public structures and GLACIER's
  simulations of them.
- **Nothing private goes into a request to an outside service:** no name, no e-mail address, no project name in a
  header or a label.
- **Spending needs the user's word,** as on Modal: the user authorised this pilot's run explicitly, after the build
  and its review.

## 11. Where everything is

**In git** (the branch `design/pair-model`, merged into main on 22 November 2026):

| path | what |
|---|---|
| `pipeline/docs/pair-model.md` | the design, with its reviews (sections 11 and 12) and the result (section 13) |
| `pipeline/pair_model/` | the code: `tokens.py`, `model.py`, `table.py`, `train.py`, `score.py`, `modal_app.py`, `guard.py`, `README.md` |
| `pipeline/tests/test_pair_model.py` | the tests |
| `pipeline/results/pair_model/pilot_readings.md`, `.json` | the pilot's readings and verdict |
| `pipeline/results/pair_model/pilot_diagnosis.md`, `.json` | the study of the scores |
| `pipeline/results/pair_model/pilot_post_mortem.md` | this page |
| `pipeline/results/pair_model/drop_terms.md`, `shortlist_kinds.md` | the two measurements behind the design |
| `pipeline/results/pair_model/scripts/` | `pilot_readings.py`, `pilot_diagnosis.py`, `drop_terms.py`, `shortlist_kinds.py` |

**On the box, not in git** (the worktree `/home/dean/mass-spec-design-pair-model`; **keep this worktree** while the
work may be taken up again):

| path under `build/pair_model/` | what | SHA-256 |
|---|---|---|
| `table/train/`, `table/read/`, `table/record.json` | the two tables (741 MB); `record.json` holds every file's hash and every input's (a rebuild gives the same data files and a new `record.json`, which holds the time) | `record.json`: `51409e106b2f44c968132810a69ce4576c0d9df8cf5125262dccdc65eec457eb` |
| `runs/pair/model.pt` | the trained pair model (383 MB) | `759151638c760932aa9db3f5072185186091b5357d4836bbf4bae9deeae28c8e` |
| `runs/twin/model.pt` | the trained twin (383 MB) | `112edfa0d15d0d9878445a82b80498cc8da370d73b30c2e329693c1028a9026e` |
| `runs/pair/record.json`, `runs/twin/record.json` | each run's configuration, hardware, every step's loss, every pass's numbers | |
| `runs/pair/train.log`, `runs/twin/train.log` | the training logs | |
| `scores/pair.parquet`, `scores/twin.parquet`, their `.json` | one number per (spectrum, candidate) of the reading table | |
| `modal/ledger.json`, `guard.log`, `trial.json`, `*.log` | the guard's ledger, the trial's measurements, each step's client log | |

**The tests need the tables.** In a checkout whose `build/pair_model/table/` does not exist, 12 of the pair
model's 57 tests skip and say so (on main after the merge: 469 passed, 14 skipped). Build the tables in your own
worktree with `table.py`, or copy them from this one, before you change the package.

**Shared inputs** (the main checkout's `build/`, read-only):

- `/home/dean/mass-spec/build/isomer_rank/ranker/sim67.pt`: the start of the model; SHA-256
  `247494853ccace05007249fe83770eb0718d8dcb40142d7f6d3355951b9c93ac`.
- GLACIER's stores of simulations, named in `table/record.json`; GLACIER's checkpoint has SHA-256
  `f43322c71802eafd1fe35886598df9b95649c9074a24d5fb5b84733159ea8fdb`.

**In another branch's worktree** (a dependency that can break):

- `/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture/<dataset>/`: the saved
  shortlists. `table.py`, `pilot_readings.py` and `pilot_diagnosis.py` read them. If that worktree is removed, the
  tables cannot be built again and the readings cannot run. A later attempt should copy what it needs or build its
  own captures.

**On Modal:** the volume `mass-spec-pair-model` (section 10.3). The apps are stopped.

## 12. Open decisions for the user

1. **Whether the design is closed.** The rule says stop. Section 7 says how far that reaches.
2. **Whether a second cheap test runs** (section 9.4), and on which service.
3. **Which molecules validate** (section 9.1, point 2).
4. **Whether the twin's number may be an offset in training** (section 9.2): the user's decision of 22 November
   stands unless the user changes it.
5. **The Modal volume:** keep or delete. It is small, and the two training states exist only there.
6. **AGENTS.md's line on where GPU training runs** (section 10.4).
7. Still open from the design: the prior in the final score, molecules without an [M+H]+ spectrum, MassSpecGym's
   molecules in a larger table, and the competition's closing date, which the repository does not record.

## 13. Corrections to statements made on 22 November 2026

- **"The memory risk did not show."** The first note of the result said this. It is true only of one memory: a model
  that repeats the ranker's cosine (the design's risk 5; reading 3). Another memory showed strongly: of the training
  answers themselves (section 6.3).
- **"The larger table, at about $33."** That figure is the design's estimate for five cross-fitted rankers, another
  remedy. The plan's review estimated about $40 for one arm of stage 1 on the larger table; section 9.5 gives the
  arithmetic from the measured speed, and the larger cost that is not on the GPU.
- **The training numbers reported during the run** (the answer first in 79 % of the groups) were reported with the
  warning that they held memory. The warning was right, and the size of it was not known until the twin finished at
  69 %.
