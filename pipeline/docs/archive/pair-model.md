# The pair model: one transformer over the query's peaks and a candidate's evidence (a design, 21 November 2026)

**Status: the pilot ran on 22 November 2026, and its verdict by the rule of section 6 is "stop"** (section 13): the
model reads the measured peaks, but it ranks the answer's formula worse than GLACIER's cosine over the same peaks.
[The post-mortem](../results/pair_model/pilot_post_mortem.md) says why, what the pilot does and does not show, and
how to run it again. Whether the design is closed is the user's decision. Nothing else of the design is built. Written on the branch `design/pair-model` at the user's request. Revised on 21
November 2026 for the user's decision on the final score (section 1), and on 22 November 2026 for an independent
review and the user's decisions on it (section 11). This branch measured two things: the diagnostic of section 1
([drop_terms.md](../results/pair_model/drop_terms.md)) and the counts of section 5
([shortlist_kinds.md](../results/pair_model/shortlist_kinds.md)). Every other number is quoted from a record that the
text names, or from the review, and then the text says "the review's check". Section 2 quotes records of branches that
are not merged; read them on their branches.

**In short.** Today the ranking stage adds terms: the prior, the formula's score, the ranker's cosine, GLACIER's
cosine, the fragment and loss terms, the analogue term. Each evidence term squeezes a comparison of many peaks into one
number before the sum sees it. The pair model is one transformer that reads a query spectrum's peaks and one
candidate's evidence together, as one sequence of rows, and gives one number. It starts from the `sim67` DreaMS
spectrum encoder and keeps GLACIER frozen as the source of each candidate's simulated peaks. It is trained to put the
answer first among the candidates of its shortlist.

- **The pipeline becomes a cascade.** The formula's score and the ranker's cosine work upstream only: they draw each
  molecule's shortlist of 100 candidates. The final order of the shortlist is `prior + w × pair` (the user's decision
  of 21 November 2026).
- **What the model replaces:** GLACIER's cosine first, then the fragment and loss terms, then the analogue term. Each
  term leaves the final score only when the pair model beats it by a rule written before the reading.
- **What the cascade costs today,** with today's evidence terms standing in for the model: leaving the formula's term
  out of the final score costs nothing; leaving the ranker's cosine out costs 0.010 on the development natural
  products (inside the noise) and 0.038 [0.013, 0.062] on CASMI 2022 transfer's never-seen molecules. The pair model
  must earn that back.
- **A pilot comes first, for $10 or less** (the user's decision of 22 November 2026). Three records of the last week
  say that the idea may fail (section 2, findings 3 to 5). The pilot trains one model on shortlists that the saved
  runs already hold, and reads it against GLACIER's cosine on molecules that no model saw. Its rule is written before
  the run (section 6). Its estimate is about $5.50.
- **The model trains on the ranking stage's own shortlists** (section 5.2): the answer, and rivals drawn evenly from
  the 100 candidates that the final score must order.
- **It needs a GPU notebook on Kaggle, which is allowed** (section 8): on Kaggle's 4 CPUs the estimate is about 20
  hours against the limit of 9. It runs there in float32, and its scores are checked against the box's within a
  tolerance.

## 1. The goal, and the final score

The user's goal (21 November 2026): replace the fixed formula of terms with one learned model. The formula's score and
the ranker's cosine are neither inputs of the model nor terms of the final score: they select, upstream, and a fault
in the selection is fixed upstream. Whether the prior stays in the final score is open.

```
the shortlist     each molecule's first 100 candidates by the upstream score (the prior, the formula's score and the
                  ranker's cosine), as today
the final score   score(c) = prior(c) + w * pair(c)        for the shortlisted candidates
the order         the library hits first, as today; then the shortlist by the final score; then every other
                  candidate in the upstream order
```

While the stages of section 6 run, the evidence terms that the model has not yet replaced stay in the final score:
after stage 1 it is `prior + w × pair + f × frag + l × loss + an × ana`.

| term | its role | why |
|---|---|---|
| GLACIER's cosine, the fragment and loss terms, the analogue term | inside the model, stage by stage | they are evidence about one question: which structure explains the spectrum |
| the formula's score | upstream only: it chooses the formulas handed on and enters the shortlist's order | the user's decision; measured below: within the shortlist it changes almost no order |
| the ranker's cosine | upstream only: it draws the shortlist from millions of candidates | the user's decision. It is not an input of the model either: it reads 0.2 to 0.35 higher on molecules it trained on |
| the prior (the class share, the literature counts, the natural-product and vendor flags) | in the final score, outside the model | every development answer is a library molecule, so a model that sees the counts or flags learns "documented means right"; this has cost the board three times (section 2, finding 2) |

**What leaving the two terms out costs today** ([drop_terms.md](../results/pair_model/drop_terms.md);
`results/pair_model/scripts/drop_terms.py`). Each shortlist of the vendor set's saved runs, library off, ordered again
with terms left out; MRR@25 among the shortlisted candidates; nothing fitted. The evidence terms of today stand in for
the pair model. The column of CASMI 2022 transfer is a look at the external check, made once for this decision. No
later step of this design reads the external check before the one reading of section 6.

| the final score | Enveda natural products (171) | Public natural products, never seen, folds 0 to 4 (844) | CASMI 2022 transfer, never seen (396; a look) |
|---|---|---|---|
| the full score | 0.840 | 0.645 | 0.409 |
| without the formula's term | +0.000 | −0.001 [−0.003, +0.000] | −0.000 [−0.001, +0.000] |
| without the ranker's cosine | −0.010 [−0.043, +0.025] | −0.010 [−0.028, +0.008] | −0.038 [−0.062, −0.013] |
| without both (the cascade) | −0.010 [−0.045, +0.025] | −0.011 [−0.028, +0.006] | −0.041 [−0.066, −0.015] |
| the evidence terms alone (no prior) | −0.226 [−0.277, −0.177] | −0.206 [−0.229, −0.183] | −0.111 [−0.143, −0.077] |

What it says:

- **The formula's term does nothing once the shortlist is drawn.** 41 to 52 % of the shortlists hold more than one
  formula, but of the first 25 candidates only 1 to 3 are of another formula than the answer. The decision costs
  nothing here.
- **The ranker's cosine still orders the shortlist a little.** The cost is inside the noise on the development natural
  products and real on CASMI 2022 transfer (−0.038). The ranker and GLACIER fail together less often than two copies
  of one model would (their within-formula places correlate at 0.46; branch `study-models`), so the cosine holds
  something today's other evidence does not. The pair model does not see it and must earn it back. Every reading of
  gate B also gives the order with the cosine added back, so that the cost is known at each stage.
- **The prior carries a large part.** Without it the stand-in loses 0.11 to 0.23. The design keeps the prior in the
  final score, and every reading also gives the order by `pair` alone, so that the user's open question is answered
  by the model itself.

**Why the ranker's cosine is not an input of the model.** It could be, at a cost. The ranker trained on nearly every
molecule the pair model would train on, and on those it reads 0.2 to 0.35 higher than on a molecule it never saw. A
model trained with that cosine as an input would learn to trust it almost fully and to read the peaks little; on the
test, where no molecule was seen, the cosine is far weaker than the model learned. The molecules the ranker never saw
(5,806 keys) are the ones kept for the readings, so they cannot be the training set. The way round is cross-fitting:
five rankers, each trained without a fifth of the molecules, so that every training molecule has a cosine from a ranker
that never saw it (about 12 GPU hours and $33 at `sim67`'s cost, and the scoring). It is not taken here. The one test
of a model that chose how far to trust the cosine, the trees over the scores, found nothing over a fixed weight
(finding 1), and a fixed weight needs no cross-fitting: if the cascade's cost stays, the cheap remedy is the cosine as
a term of the final score, which gate B reads beside every order.

**Two consequences for the model.**

1. **Its number must compare candidates of different formulas.** No formula term and no cosine orders them any more.
   So the model is trained over the whole shortlist, not within one formula, its output is not centred, and it is
   given the candidate's own ion mass (section 3.2).
2. **w is the balance between the prior and the evidence.** Fitted balances have lost on the board (finding 2). How w
   is set is part of gate B (section 6).

## 2. What is already known

Ten findings that shape the design. "Key row" is CASMI 2022 transfer's row of 172 molecules that the ranker never saw,
with no reference spectrum left and an annotated answer ([AGENTS.md](../../AGENTS.md)).

| # | finding | where | what the design takes from it |
|---:|---|---|---|
| 1 | A learned model over the finished scores did not beat the sum: trees read +0.0001 [−0.011, +0.011] against it on natural products, and lost 0.041 against 0.008 when moved between populations | [evidence_trees_test.md](../results/isomer_rank/evidence_trees_test.md) | read peaks, not scores |
| 2 | Weights fitted on the development folds lost on the board twice (−0.020, −0.039). Every weight fitted together raised λ from 0.0143 to 0.277 and cut b from 24.8 to 10.1 and c from 17.8 to 8.7; the key row gained +0.035 and the PubChem-only answers lost −0.060 [−0.090, −0.032]. The archive's trees learned "this is a library molecule" from the counts | [CURRENT.md](../CURRENT.md); branch `exp-joint-fit`, `results/isomer_rank/joint_fit.md`; [ranking-evidence-model.md](ranking-evidence-model.md) | the prior stays outside; the model sees no count and no flag; w is not simply fitted (section 6) |
| 3 | GLACIER's simulations are not sharp. Against a real reference spectrum the answer's simulation has a median cosine of 0.453; the best of about 100 isomers' simulations has 0.506. With a clean reference spectrum as the query, the answer's simulation is first among its isomers for 31 % of molecules. Among the beaten answers the winner's simulation matches the query at least as well in 71 to 75 % | branch `study-models`, `results/failure_study/models.md` | simulated peaks alone may cap the model: the pilot (section 6); the fragments are a second source (stage 2) |
| 4 | A closer simulation did not rank better. Fine-tuning GLACIER's intensity stage raised the answer's cosine with the query from 0.461 to 0.510 on 243 unseen timsTOF molecules; MRR@25 moved by −0.012 to +0.006; the answer beat a candidate of its formula as often as before (0.784, then 0.781). The rivals' simulations got closer by as much. A rival loss stayed flat, but had few hard rivals | branch `exp-glacier-finetune`, `results/glacier_finetune/README.md` (closed on the user's decision, 21 November 2026) | train on separation, not closeness: the loss is over the answer and the rivals of its real shortlist (section 5.2), and a later arm tells the model which peaks its rivals share (section 3.3) |
| 5 | The `sim67` spectrum encoder, as it is, compared with GLACIER's simulations: every variant's fitted weight was negative, and the term's own part on the key row was −0.002 [−0.012, +0.010] | branch `exp-sim-embedding`, `results/simulated_feature/sim_embedding.md` | the test without training is done; it does not decide a trained model, because the encoder was not trained for this comparison. It does say what a pair model must not become: the ranker's cosine computed a second time (section 9, risk 5) |
| 6 | Learned terms gain by memory. MIST's term gained +0.048 on the molecules MIST saw and +0.004 [−0.011, +0.022] on the others. A model given more peaks fitted its training molecules faster and generalised worse. The release GLACIER's answer cosine is 0.43 on 436 development molecules and 0.21 on the 199 it never saw | branches `exp-mist-term`, `exp-small-peaks-learned`, `exp-glacier-finetune` | read the model only on molecules that the ranker and the pair model never saw, and also on those GLACIER never saw; a control without the spectrum (section 5.5) |
| 7 | Both spectral models fail on chemistry far from the public libraries (nearest training molecule under 0.40 in Tanimoto: the ranker's within-formula percentile is 0.557, no better than random; at 0.70 and over, 0.236). Molecules with only C, H and O hold about 80 % of the lost score | branches `study-models`, `exp-glacier-finetune` | report by these strata; draw C, H, O-only molecules more often in training |
| 8 | Negative query spectra are compared with an [M+H]+ simulation moved by two protons: the answer's median cosine is 0.120, against 0.494 in [M+H]+. FIORA's own [M−H]− simulation gained +0.015 [+0.003, +0.028] there. The placeholder test file has 7 % of molecules with negative spectra only | branches `study-models`, `exp-fiora-term` | the model reads [M+H]+ spectra only until stage 4; a molecule without one keeps today's score (section 3.4) |
| 9 | Simulating at the query's collision energy did not gain: +0.004 [−0.004, +0.013] | branch `exp-glacier-energy`, `results/simulated_feature/energy.md` | simulated rows at 35 eV; the query's energy stays an input of row 0 |
| 10 | Evidence added with one weight has transferred: the fragment and analogue terms gained +0.053 locally and +0.043 on the board | [ranking_evidence.md](../results/isomer_rank/ranking_evidence.md) | each stage adds evidence and no free weights beyond w |

Findings 3 to 5 are the case against the model. The case for it: none of them trained a model to separate the answer
from the rivals of its shortlist by reading both peak lists. Finding 4 changed the simulation and kept the cosine;
finding 5 kept a model trained for another task. The pilot is the test that is missing, and its rule is written so
that a failure stops the work early and cheaply.

## 3. The model

### 3.1 The parts

| part | from | weights |
|---|---|---:|
| the front end: each row's mass and intensity to a vector of 1,024 numbers (980 from the mass through Fourier features, 44 from mass and intensity) | `sim67.pt`, as it is | 7.4 million |
| seven transformer layers, 8 heads | `sim67.pt`, as it is | 88.1 million |
| the adduct and energy tables, added to row 0 | `sim67.pt`, as it is | 0.08 million |
| **a kind vector** per kind of row, added to the row | new, starts at zero; the candidate ion row's starts at the adduct and energy vectors that `sim67`'s training gave a simulated spectrum ([M+H]+, 35 eV) | 1,024 per kind |
| **an annotation layer**: a row's extra numbers (section 3.3) to 1,024 numbers, added to the row | new, starts at zero; not in the pilot | a few thousand |
| **an output layer**: row 0's last vector to one number | new, starts at zero | 1,025 |

The counts are read from `build/isomer_rank/ranker/sim67.pt` (the spectrum encoder: 95.6 million). The ranker's
fingerprint encoder is not used. The encoder has no input for a row's place in the list: a row's place comes from its
mass, so a longer sequence needs no new weights.

**Why start from `sim67`.** The archive trained the same encoder from random weights once (run E4): it read 0.058
lower on the legacy tier 1 (the test-like molecules and the GNPS uploads) and 0.176 lower on that tier's natural
products on timsTOF (`legacy-pipeline/results/ranker/README.md`). `sim67` has also read 815,245 structures' simulated
spectra in training. That start has two costs, both measured by the pilot: `sim67` holds a memory of its training
molecules (section 9, risk 5), and it has seen the rivals' simulations more often than the answers' (section 5.5).

**Padding: one fixed layout.** The encoder's attention hides a padded row as a reader, and not as a row that is read
(`isomer_rank/dreams_layers.py`, line 244). So its output depends on how many padded rows a spectrum has: one spectrum
padded to 202 rows in place of 101 gives a vector with a cosine of 0.991 to the first (the review's check). The ranker
is consistent with itself, because it always fills a spectrum to 101 rows. The pair model does the same: **every
sequence has exactly 202 rows, in training and in use**, and a block with fewer peaks is filled with empty rows. Then
a sequence's number does not depend on its batch, and a test holds that (section 7). The encoder's code is not
changed. The first draft said that the model at step 0 gives a measured spectrum exactly the vector `sim67` gives it.
That holds for a block alone, and a test holds it: the measured block of 101 rows alone gives exactly `sim67`'s
vector, and so does the candidate block alone for its simulated spectrum. For the sequence of 202 rows it is close,
not equal.

### 3.2 The rows of one sequence

One sequence is one query spectrum and one candidate.

```
row      kind           mass                                   second number
0        precursor      the precursor m/z                      1.1        (+ adduct, + energy, as today)
1-100    measured       a kept peak's m/z                      its intensity over the base peak
101      candidate ion  the candidate's m/z for this adduct    1.1
102-201  simulated      a simulated peak's m/z                 its intensity over the simulation's base peak
```

- **Measured rows** are `featurise.preprocess_spectrum`'s, unchanged: the 100 most intense cleaned peaks.
- **The candidate ion row** is the exact m/z that the candidate would have with the query's adduct. Beside row 0 it
  shows the model the precursor's mass error for this candidate's formula, which the final score no longer gets from
  the formula's term. Two rules follow from the review. (1) Many library records store the theoretical precursor: in
  one large Orbitrap library 71 % of the spectra are under 0.1 ppm, against 2 % on timsTOF, where the median error is
  1.9 ppm (the review's check). A model trained on such records would learn a tolerance far tighter than the test
  gives. In training, a precursor stored as the theoretical mass gets an error drawn from the timsTOF spectra's
  measured errors. As built: "stored as the theoretical mass" is an error under 0.2 ppm (1,648 of the pilot's 11,096
  training spectra), and the draw is from all 9,209 errors of the training table's timsTOF spectra (median +1.9 ppm);
  never in scoring. (2) No rule that decides whether the model works may be won on the mass error: the deciding
  reading compares candidates of one formula (section 6).
- **Simulated rows** are GLACIER's [M+H]+ simulation at 35 eV, presented as `sim67`'s training presented simulations:
  cleaned with `clean.peaks.clean_peaks` against the [M+H]+ precursor, the 100 most intense.
- **The model reads [M+H]+ spectra only**, until stage 4. A spectrum of another adduct has no sequence.
- **One module owns both peak lists.** The stage's functions `simulated.peaks_of` and `fragments.explain` work on
  peak lists of their own, cleaned for their terms, and those are not the model's 100 rows. `tokens.py` (section 7)
  builds the measured and the simulated rows, and computes every annotation for a row's own m/z.
- **Stage 2** adds what the candidate's bond-cut fragments say, as numbers on the measured rows (section 3.3), not as
  new rows: a candidate has too many fragment ions to list.
- **Stage 3** adds one row per library relative of the query (the analogue search's): the mass shift, the relative's
  similarity to the query, and its likeness to this candidate. These rows have no peak mass. Their part of the
  attention's mass bias starts at the mean of the peak rows' bias, not at zero: at zero they would get 40 to 100
  times a peak's attention at the start (the review's check).

### 3.3 The annotations: what the rivals share

Finding 4 says that closeness is not separation. A peak that every candidate predicts cannot separate them. The
fragment term handles this by hand: "a peak every isomer explains counts 0". The pair model gets the same fact as an
input. For a molecule's shortlisted candidates (the group):

| row | annotation | stage |
|---|---|---:|
| simulated | the share of the group's candidates whose simulation has a peak at this mass (within the term's tolerance) | 1, arm B |
| measured | the share of the group's candidates whose simulation has a peak at this mass | 1, arm B |
| measured | how well this candidate's fragments explain the peak (1, 0.5 or 0, by the fragment term's rule) and the group's mean of it | 2 |

**The group is the whole shortlist of 100, in training as in use.** A training example scores 16 of the 100 (section
5.1), and its annotations are computed over the 100 before the draw. Computed over 16 in training and over 100 in
use, an annotation would be two different inputs.

**Arm B is not in the pilot, and has a check of its own before it is trained.** On a molecule that the ranker trained
on, the shortlist's rivals are the answer's near neighbours (section 5.2). The answer's peaks are then the most
shared, and a model can learn "the most typical candidate wins" without reading the spectrum. The check needs no
model: order each shortlist by the mean share of a candidate's simulated peaks, and read where the answer stands, on
the training shortlists and on the never-seen molecules' shortlists. If that order finds the answer on the first and
not on the second, arm B is not trained on these shortlists.

### 3.4 The output

One number per sequence, from row 0 after the last layer. For a candidate, the mean over the molecule's [M+H]+
spectra, as GLACIER's term pools. That is the scorer `pair`. It is not centred: it must order the whole shortlist,
candidates of other formulas included.

- **A shortlisted candidate without a simulation** (GLACIER does not know one of its elements) has no sequence. It
  gets the median `pair` of its shortlist: no evidence moves it neither up nor down. Today's combiner would add 0,
  which for a number that is not centred is an arbitrary place. The pilot has no such candidate: every shortlisted
  candidate of a usable molecule has a simulation (the build's record). The 1 to 2 % of rivals without a value of
  GLACIER's term in the saved runs belong to molecules that have no comparable spectrum.
- **A molecule without an [M+H]+ spectrum keeps today's score in full,** the ranker's cosine and GLACIER's cosine
  included, until stage 4 (a proposal: section 10). So no molecule's order changes without a reading that judges it.

## 4. Why the sequence is enough room

Each row keeps its own 1,024 numbers through seven layers, so a sequence of about 200 rows holds about 205,000
numbers of working state per layer. The squeeze that today's ranker makes (a whole spectrum into one vector, a whole
molecule into another, one cosine) does not happen here: the measured and the simulated rows read each other at every
layer. A wider model could not load the DreaMS weights. If the model fits its training groups poorly, add layers on
top of the seven; do not widen.

## 5. Training

### 5.1 One example, and the loss

An example is a training molecule with a known structure, one of its [M+H]+ spectra, and a **group**: the true
structure and K − 1 rivals from the molecule's shortlist (K = 16). The model scores the K sequences. The loss is the
softmax cross-entropy over the group: minus the log of the true structure's share. It pushes the true structure's
number up and the rivals' down, hardest on the rivals that score high.

### 5.2 The rivals: the ranking stage's own shortlist

The final score orders a shortlist, so the model trains on shortlists (the user's direction of 22 November 2026, in
place of the first draft's three sources of rivals).

- **The shortlist** of a training molecule is drawn as the stage draws a query's: the formula stages, the isomer
  index, and the first 100 candidates by the upstream score. The true structure is kept whatever its place.
- **The draw.** Each epoch draws the 15 rivals evenly from the other shortlisted candidates that have a simulation.
- **Why evenly.** The first draft took the rivals that `sim67` ranks highest. Then every rival has a high cosine, the
  model never meets the lower part of a shortlist, and it learns to push down whatever `sim67` likes: the wrong
  lesson for a number that must order all 100 (the review's finding 5). An even draw from the real shortlist makes
  the training groups a sample of exactly what the final score orders. No correction of the loss is needed.
- **What an even draw does not fix.** The ranker trained on nearly every training molecule. For such a molecule it
  puts the answer near the top and fills the shortlist with the answer's near neighbours, so a training shortlist is
  harder than the shortlist of a molecule the ranker never saw. The pair model scores one candidate at a time, so it
  cannot see where the answer stands among its rivals (arm A). The readings are on never-seen molecules' real
  shortlists and say whether the difference matters. If it does, the remedy is section 1's cross-fitted rankers.

**The saved runs already hold such shortlists** ([shortlist_kinds.md](../results/pair_model/shortlist_kinds.md);
`results/pair_model/scripts/shortlist_kinds.py`). The vendor set's runs on the evaluation datasets, library off, kept
each molecule's 100 shortlisted candidates, and GLACIER's stores hold the simulation of every shortlisted candidate
of a usable molecule. A molecule is usable when its answer is shortlisted with a simulation and it has an [M+H]+
spectrum. Development folds 0 to 4:

| dataset | usable molecules | the ranker trained on them | their [M+H]+ spectra | the ranker never saw them | their [M+H]+ spectra |
|---|---:|---:|---:|---:|---:|
| Enveda natural products | 130 | 0 | 0 | 130 | 213 |
| TIMS Bench plant standards | 17 | 0 | 0 | 17 | 29 |
| Public natural products | 1,934 | 1,419 | 1,887 | 515 | 693 |
| GNPS timsTOF stress | 6,980 | 5,057 | 9,209 | 1,923 | 3,312 |

The median shortlist holds 71 to 99 rivals of the answer's own formula, so the hard comparison is well covered.

### 5.3 The molecules, and what stays out

**The pilot** trains on the 6,476 development molecules that the ranker trained on (1,419 of Public natural products
and 5,057 of GNPS timsTOF stress; 11,096 [M+H]+ spectra). The ranker has seen them already, so the pilot uses up no
molecule that is kept for the readings. It reads on the 2,585 that the ranker never saw (section 6).

**Stage 0's larger table** takes the molecules of the cleaned table (`build/clean/combined.parquet`), as the GLACIER
fine-tune's table took them (1,428,705 spectra of 231,683 molecules there), and draws each one's shortlist with the
upstream stages on the box. Left out of both tables:

- `legacy-pipeline/benchmark/frozen/exclude_keys.txt` and `exclude_alias_keys.txt`, by key and by the InChIKey's first
  block: the 5,806 keys the ranker's training left out and their 683 aliases. They hold the held-out list and every
  never-seen molecule of the evaluation datasets. So a molecule the ranker never saw is one the pair model never saw.
- every molecule of CASMI 2022 transfer and CASMI 2017, the external check;
- the 400 molecules of the placeholder test file, whose rows are `enveda-180` rows (branch `exp-small-peaks-learned`),
  so that a dry run on the placeholder is not flattered;
- **the same molecules as rivals.** A rival that is the answer of a molecule kept for the readings is never drawn
  (the review's finding 9). Otherwise the model would learn that structure's simulation as "a rival" before it is
  read as an answer.

**MassSpecGym's molecules.** GLACIER trained on them, and its simulation of a molecule it saw is flattered (finding
6). The pilot keeps them, because without them few natural products are left, and gives each reading again on the
molecules that GLACIER never saw. For stage 0 the question is open (section 10).

**The split.** The larger table is split by formula: no formula is in both its training and its validation groups.
The pilot has no validation groups of its own: its step count is fixed before the run, and it reads each result again
on the molecules whose formula no training molecule has.

**The draw of molecules** in the larger table. `enveda-180` holds most of the spectra and is synthetic screening
chemistry. The share of the other libraries is set, and molecules with only C, H and O are drawn more often (the
fine-tune drew them 4 times as often).

### 5.4 The runs, and what they cost

On Modal, one A100, with the cost guard of [simulated_finetune](../results/simulated_finetune/README.md)
(`modal_guard.py`: a hard time limit, a refusal to launch over the limit, a watchdog at a dollar cap).

**The speed, estimated.** `sim67`'s run took 43,920 steps of 256 spectra in 2.37 hours
([sim67.json](../results/simulated_finetune/sim67.json)): about 1,300 sequences of 101 rows a second, in mixed
precision. A sequence of 202 rows costs about twice that, so about 600 sequences a second, or about 135,000 groups of
16 an hour. The guard's rate is $3.13 an hour. A trial run of 200 steps measures the speed before the pilot starts.

**The pilot's cost.**

| part | sequences | time | cost |
|---|---:|---:|---:|
| the trial run | | 5 minutes | $0.30 |
| the pair model: 12 passes over the 11,096 spectra, 16 sequences each | 2.13 million | about 1 hour | about $3.10 |
| the twin without the measured rows (section 5.5): the same, 102 rows a sequence | 2.13 million | about 0.5 hour | about $1.50 |
| scoring the 4,247 never-seen spectra with 100 candidates each, both models | 0.85 million | about 10 minutes | about $0.50 |
| **the total** | | | **about $5.50; the guard stops every run at $10** |

The schedule is the archive's: the new parts first with the encoder frozen (one pass), then every weight, the encoder
at a rate of 0.00001 and the new parts at 0.001, mixed precision, 16 groups a step. As built, from `sim67`'s run:
AdamW with a weight decay of 0.01, gradients clipped at 1.0, the rate decayed by a cosine over every step, dropout
off in the frozen pass and 0.1 after it. `sim67`'s condition dropout is not used. The last checkpoint is read. If the
trial run shows a lower speed, the passes are cut before the run so that the estimate stays under $8.

**The guard's bounds, as built** (`pipeline/pair_model/guard.py`; one A100 with 80 GB at $3.13 an hour). Each step
has a hard time limit, and `launch` refuses a step whose worst case would take the pilot over $10:

| step | time limit | worst case |
|---|---:|---:|
| the trial run | 900 s | $0.78 |
| the pair model | 5,400 s | $4.70 |
| the twin | 3,000 s | $2.61 |
| the scoring | 1,500 s | $1.30 |
| **the total** | | **$9.39** |

A watchdog stops every app of the pilot at $9.50. It covers what the time limits do not: a container that Modal
starts again after a preemption.

**Stage 1's cost** is set after the pilot, with the size of the larger table. The review estimated about $40 for one
arm on the cleaned table's molecules.

### 5.5 What a candidate alone can give away, and the controls

A model that orders candidates can learn to prefer a kind of candidate, whatever the spectrum says. Two such signals
are in the shortlists ([shortlist_kinds.md](../results/pair_model/shortlist_kinds.md)):

| of the shortlisted candidates | Enveda natural products | Public natural products | GNPS timsTOF stress | CASMI 2022 transfer (the make-up only; no score read) |
|---|---:|---:|---:|---:|
| answers that are annotated | 100 % | 99 % | 60 % | 65 % |
| rivals that are annotated | 31 % | 38 % | 14 % | 37 % |
| answers whose simulation `sim67` trained on | 0 % | 0 % | 0 % | 50 % |
| rivals whose simulation `sim67` trained on | 33 % | 39 % | 17 % | 35 % |

The last two rows are over the shortlists of the study set's members (the answer at places 2 to 25).

- **"A documented molecule is the answer."** This is true in the data. On the development natural products nearly
  every answer is annotated and two thirds of its rivals are not. The prior uses it on purpose. A model trained on
  such shortlists will lean the same way, as far as it can read "documented" from a simulation, and no rule of
  training takes that away without taking true signal away (the user's view of 22 November 2026; the design follows
  it). What can go wrong is the size. On CASMI 2022 transfer, the one local set that follows the board, 65 % of the
  answers are annotated. A preference learned where 99 % are is too strong there. That is the same error as a prior
  with too much weight, which has cost the board (finding 2).
- **"A simulation I have seen belongs to a rival."** This one is no fact about molecules. It comes from how `sim67`
  was trained: on the simulations of 815,245 structures, none of them a library molecule or a benchmark key
  ([simulated_finetune](../results/simulated_finetune/README.md)). So `sim67` trained on no development answer's
  simulation, and on the simulations of a sixth to two fifths of the shortlisted rivals. On CASMI 2022 transfer it
  trained on the simulations of 191 of the 468 answers (the same record). A model that starts from `sim67` and can
  tell a seen simulation from a new one would gain on every development dataset and lose on the board.

Whether a model can read either signal from a simulated spectrum is not known. So the design measures both and
changes no rule of training for them.

- **The twin: the same model without the measured rows,** from the same start, on the same groups, for the same
  steps. It can learn only what a candidate gives away. It is read on the never-seen molecules' real shortlists:
  against a random order, and by kind of rival. The two signals push the rivals in opposite directions: the first
  puts annotated rivals higher, the second lower. So the twin's mean number for annotated rivals and for the other
  rivals says which one is at work.
- **If the twin is no better than a random order,** both signals are closed for this model at the cost of one short
  run. **If it is better,** the pair model's result is read as its margin over the twin, and one more run starts from
  `final30`, which trained on measured spectra only and has seen no simulation: that separates the two signals.
- **Not taken** (the review's proposals for its finding 1; the user's decision of 22 November 2026). Matching the
  answer and the rivals by kind: the groups would no longer be real shortlists. Training the pair model on top of the
  twin's number as a fixed offset: the twin's number is added in training and left out in use, so that the pair model
  learns only what the twin cannot explain. It puts a second model inside every training run, and it removes the true
  part of the signal with the false part.
- **GLACIER's matched-peak cosine on the same shortlists** (the capture's `raw_glacier`): the term the model replaces.

## 6. The pilot, the stages, and the rule for each

Each rule is written before its reading.

| step | what | where | leaves the final score |
|---|---|---|---|
| the pilot | one pair model on measured and simulated rows, no annotations; the twin; the readings below | the box, then Modal under a $10 cap | nothing: it is a test |
| stage 0 | the larger training table (section 5.3); the stage's option for the cascade (section 7) | the box | the formula's term and the ranker's cosine |
| stage 1 | the pair model on the larger table; arms A and B; the twin | Modal, then the box | GLACIER's cosine |
| stage 2 | the fragment annotations | Modal | the fragment and loss terms |
| stage 3 | the library relatives' rows | Modal | the analogue term |
| stage 4 | negative spectra with FIORA's [M−H]− simulation as the simulated rows | Modal | today's rule for negative spectra |

### The pilot

**The question:** can a transformer that reads a spectrum's peaks and a candidate's simulated peaks together order a
real shortlist better than GLACIER's fixed cosine does, on molecules that no model saw?

**The readings.** All on the development molecules (folds 0 to 4) that the ranker never saw and that have an [M+H]+
spectrum, on their saved shortlists. Two populations, named before the run: **the natural products** (Enveda natural
products 130, TIMS Bench plant standards 17, Public natural products 515: 662 molecules) and **GNPS timsTOF stress**
(1,923 molecules). Nothing is fitted on them, no step count and no checkpoint is chosen on them, and the external
check is not read. Each difference is paired by molecule, with its interval. The 662 natural-product molecules have
583 distinct answers, because one structure can be in two datasets. So an interval draws answers, not molecules
(2,000 draws, seed 0), and the difference stays the mean over molecules. The script
`results/pair_model/scripts/pilot_readings.py` fixes every reading and the rule; it was finished and tested before
any model existed.

1. **The comparison itself.** Each shortlist's candidates of the answer's formula, ordered by `pair` and ordered by
   GLACIER's cosine: the difference of MRR@25. Only candidates of one formula are compared, so the precursor's mass
   error cannot decide it. **GLACIER's cosine is taken over the same [M+H]+ spectra that the model reads.** The saved
   term pools every spectrum of GLACIER's adduct family, negative ones included, where GLACIER is weak (finding 8);
   431 of the 662 natural-product molecules have such spectra. Against the saved term, GLACIER's own cosine over the
   [M+H]+ spectra reads +0.020 [+0.004, +0.035] here, so a model no better than GLACIER would have passed (the build's
   review). The reading against the saved term is given beside it, for information.
2. **In today's score.** The saved score with `w × pair` in place of `c × GLACIER's cosine` and nothing else changed:
   the difference of MRR@25 over the shortlist. w gives `w × pair` the spread of the term it replaces (below). This
   reading says whether the model holds evidence that today's sum does not: a model that only computes the ranker's
   cosine again would pass reading 1 and lose here, because the sum holds that cosine already.
3. **Memory.** Reading 1's measure on the training molecules beside the never-seen ones; and how far `pair` follows
   the ranker's cosine within a shortlist, beside how far GLACIER's cosine follows it.
4. **The twin** (section 5.5): its own order against a random order, among the candidates of the answer's formula,
   and its mean number for annotated rivals and for the other rivals.
5. **For information:** the cascade's order after stage 1, `prior + w × pair + f × frag + l × loss + an × ana`, beside
   the full score; the order by `pair` alone; readings 1 and 2 on the molecules that GLACIER never saw, and on the
   molecules whose formula no training molecule has.
6. **For information: rivals that the training saw.** 27 % of the natural products' shortlisted rivals (6 % of GNPS
   timsTOF stress's) could be drawn as a rival of some training molecule, and a few are training answers. A model
   could learn "a simulation I have seen as a rival is a rival". So reading 1 and the twin's reading are given again
   on shortlists cut to the answer and the rivals that the training never saw, and the mean number of the pair model
   and of the twin is given for seen rivals beside the others.

**The rule.**

- **Go on to stage 0** when, on the natural products, reading 1 is above zero with its interval above zero and
  reading 2 is not below zero.
- **Stop** when, on the natural products, reading 1 is below zero with its interval below zero. The record says so,
  and the design is closed unless the user decides otherwise.
- **Otherwise the pilot does not decide.** The record gives the five readings and the training curves, and the user
  decides whether the larger table is worth its cost. With 662 molecules the interval is about ±0.02 to ±0.03.
- **The twin is part of the rule.** If the twin is above a random order with its interval above zero, "go on" also
  needs this: the pair model beats GLACIER's cosine by more than the twin beats a random order, paired by molecule,
  with the interval above zero. If only that fails, the verdict is "not decided: the twin is above a random order".
  The record then gives the kind of rival the twin prefers, and the run from `final30` follows (about $3; if the $10
  does not hold it, the user decides). This wording was written for the build's review and awaits the user's word.

A failed pilot is weaker evidence than a passed one: its 6,476 training molecules are few, and a model on the larger
table could do better. The record says that too.

### Stage 1

**Gate A (decides whether to go on).** The pilot's readings and rule, for the model trained on the larger table.

**Gate B (in the ranking stage; decides whether the term is offered).** For a molecule with an [M+H]+ spectrum the
final score is the cascade's, `prior + w × pair + f × frag + l × loss + an × ana`. It is read against two baselines:
the cascade with GLACIER's cosine in place of `pair` (what the model replaces), and the default set's full score
(what ships today). Paired by molecule. The populations are the development molecules (folds 0 to 4) that the ranker
never saw: **the natural products** (Enveda natural products 168, TIMS Bench plant standards 17, Public natural
products 844: 1,029 molecules) and **GNPS timsTOF stress** (2,341). Each reading is given again on the molecules that
GLACIER never saw.

1. **Against the cascade's baseline:** on the natural products MRR@25 is higher with the interval above zero; on
   Enveda natural products alone the difference itself is not below −0.02.
2. **Against the default set's full score:** on the natural products the difference itself is zero or higher; on GNPS
   timsTOF stress it is not below zero with the interval below zero. While this fails, the cascade is behind what
   ships and the term is not offered. The record then gives the order with the ranker's cosine added back, and the
   user chooses between the two remedies of section 1: the cosine as a term again, or the cross-fitted rankers.
3. **Then, once, the external check,** against both baselines: on the key row, on the PubChem-only answers of its
   stratum (201 molecules) and on CASMI 2017, the difference itself is not below −0.01.

The first draft's conditions were "not lower with the interval below zero". At 168 molecules the interval is about
±0.04, so they would have passed a loss as large as the cascade's whole cost (the review's finding 7). A condition on
the difference itself, over a pooled population, does not. The numbers above are proposals: the user sets them before
stage 1 runs.

Beside each reading, for information: the order with the ranker's cosine added back, and the order by `pair` alone.

**How w is set.** Two values are read. The first is the one that every rule judges; that is fixed here, before any
reading.

- **matched:** w such that `w × pair` spreads over a shortlist as widely as the terms that leave the final score with
  it. In the pilot's reading 2 that is GLACIER's term alone. In the cascade it is the ranker's cosine and GLACIER's
  cosine together, `b × cosine + c × GLACIER`, under the shipped weights. The spread is the standard deviation over a
  shortlist's first 25 candidates, the mean over molecules. It keeps the shipped balance between the prior and the
  evidence, and reads no development answer. The first draft matched the cascade's w to GLACIER's term alone: that
  would have given the evidence 0.46 to 0.55 of its weight of today against an unchanged prior (the review's check),
  the direction that lost 0.039 on the board;
- **fitted:** w by `fit.py`'s conditional log-likelihood, cross-fitted on folds 0 to 4. Given for information: fitted
  balances have lost on the board (finding 2).

A pass makes a named set of weights. A submission is the user's decision; the key row alone does not justify one
([forecast.md](../results/evaluation/board_moves/forecast.md)).

**Stages 2 to 4** use gate B's form against the terms they replace.

## 7. What is built, and where

| file | what | first needed for |
|---|---|---|
| `pipeline/pair_model/tokens.py` | the rows of one (spectrum, candidate) pair, always 202, and the annotations. One function for training and for the stage, so that both give the model the same input. It owns both peak lists (section 3.2) | the pilot |
| `pipeline/pair_model/model.py` | the model: `isomer_rank.model.SpectrumEncoder` with the kind vectors, the annotation layer and the output layer; `from_ranker(sim67.pt)`; an option that leaves the measured rows out (the twin); `load` with torch's weights-only reader | the pilot |
| `pipeline/pair_model/table.py` | the training table, with section 5.3's exclusions, into this checkout's `build/pair_model/table/`, and `record.json` with the counts. For the pilot it reads the saved shortlists; for stage 0 it draws the shortlists with the upstream stages | the pilot |
| `pipeline/pair_model/train.py`, `modal_app.py` | the training loop, and its Modal app with the cost guard | the pilot |
| `pipeline/pair_model/score.py` | scores batches of sequences on a CPU or a GPU, in float32 or in mixed precision; the stage and the readings call it | the pilot |
| `pipeline/results/pair_model/` | the records, the page, and the scripts of the readings: `drop_terms.py` (section 1), `shortlist_kinds.py` (section 5), the pilot's readings, and later a harness that re-orders the default set's captured run and gives every place of the default reading when nothing is changed | the pilot |
| `pipeline/tests/test_pair_model.py` | a sequence's number is the same alone, in any batch and at any place in it; training and the stage build the same rows for the same pair; the table holds no molecule kept for the readings and no rival that is the answer of one; float32 on a CPU and mixed precision on a GPU agree within the tolerance; the checkpoint loads weights-only. From stage 0: the scorer has no value outside the shortlist; a candidate without a simulation gets its shortlist's median; a set without the cascade option gives today's order | the pilot |
| `pipeline/isomer_rank/combiner.py`, `score.py`, a set's JSON | **the cascade as an option of a set**: a set names the scorers that count for the shortlist only (`formula`, `cosine`). The combiner then scores the shortlisted rows without them, and the order sets the shortlist before every other row (`score.order`'s option `shortlisted`, which exists and no shipped set uses). A set that does not name the option runs as today | stage 0 |
| `pipeline/isomer_rank/pair_term.py` | the scorer `pair` (section 3.4), registered in `scorers.py` and `combiner.py` beside `glacier`, with its weight's letter, among the shortlist's scorers; not centred. A set that names it and finds no checkpoint stops and says so: no silent fallback | stage 1 |
| `pipeline/isomer_rank/weight_sets/<name>.json` | the set with the cascade and `pair`, written by a script from the records; no number is typed | stage 1 |

The pilot changes nothing in the ranking stage: it adds `pipeline/pair_model/`, its tests and its records. The
checkpoint is about 380 MB (95.6 million weights of 4 bytes). It is installed in `build/pair_model/` as the ranker's
checkpoints are installed, and ships as a Kaggle dataset of its own.

## 8. Kaggle

The competition is notebook-only, offline, with a limit of 9 hours; the default's notebook takes 7,790 s.

- **The load.** For the placeholder test file: 400 molecules, 100 shortlisted candidates, 1,213 spectra, so about
  120,000 sequences of 202 rows.
- **On 4 CPUs it does not fit.** The dry run embedded the 1,213 query spectra (101 rows each) in 112 s on this box
  with 4 threads, 92 ms each, and Kaggle ran the ranker's step 3.4 times slower. A sequence twice as long costs at
  least twice as much. That gives at least 6 hours on this box and about 20 hours on Kaggle. An estimate, not measured.
- **So the pair model needs a GPU notebook, and one is allowed** (the user, 21 November 2026). The notebook's metadata
  has the switch, off today (`kaggle_upload.py`: `enable_gpu` false); a set with `pair` turns it on.
- **It runs in float32 there** (the user, 22 November 2026). Kaggle's GPUs have no native bfloat16, the format of the
  training's mixed precision. The review's estimate for float32 is about 20 minutes; it is not measured.
- **The scores on Kaggle will be close to the box's, not equal.** The check uses tolerances. The proposal: on the dry
  run's molecules, the largest difference in `pair` is under 1 % of the number's spread over a shortlist, and the
  first 25 places are the same for at least 99 % of the molecules. The tolerances are fixed after the first
  measurement of the difference on the box, and before the dry run that they judge.
- The dry run on the placeholder gives the measured time before any submission.

## 9. Risks

1. **The simulations do not hold the difference** (finding 3). Then no reading of them separates the candidates. The
   pilot finds this for $10 or less; stage 2's fragments are the other source.
2. **The cascade starts behind.** Without the ranker's cosine in the final score, today's terms read 0.038 lower on
   CASMI 2022 transfer's never-seen molecules (section 1). Gate B's second condition holds the term back until the
   model has earned that, and says what follows if it does not.
3. **w is the balance that the board has punished** when it was fitted (finding 2). The matched w keeps the shipped
   balance; the fitted one is read beside it.
4. **A candidate alone gives the answer away** (section 5.5): by being documented, at a rate that is higher on the
   development sets than on the board; or by having a simulation that `sim67` has not seen, which is true of every
   development answer and of half of CASMI 2022 transfer's. The twin measures both.
5. **Memory in place of matching** (finding 6). `sim67` knows its training molecules: for one of them, its vector of
   the measured spectrum already points at the answer. A pair model that starts from `sim67` and trains on those
   molecules can lower its loss by reading the candidate's structure out of the simulation and comparing it with
   that memory. On a new molecule that is the ranker's cosine computed again, and less exactly. The first draft's
   rivals, chosen by `sim67`, made that memory of less use, and they are gone with the even draw (section 5.2). The
   pilot's readings 2 and 3 show it. The remedies, if it shows: start from the released DreaMS weights, which hold
   no memory of any answer (permitted by [other_data.md](../../other_data.md); not on the box), or the cross-fitted
   rankers.
6. **The training molecules are not like the test's.** Most timsTOF spectra are synthetic screening compounds, and
   most public natural products are in MassSpecGym. The pilot trains on two development datasets only; stage 0 counts
   the larger table; every rule reads natural products.
7. **The shortlist bounds it.** The final score orders the first 100 candidates by the upstream score. An answer
   beyond them, or not a candidate, cannot gain; that is fixed upstream.
8. **Run time on Kaggle** (section 8).

## 10. Decisions

**Decided by the user:**

- 21 November 2026: the formula's score and the ranker's cosine are not inputs of the model and not terms of the final
  score. They select upstream;
- 21 November 2026: a GPU notebook on Kaggle is allowed (section 8);
- 22 November 2026: the first run is a pilot that costs $10 or less and tests the idea itself (section 6);
- 22 November 2026: the rivals are chosen properly, not corrected for afterwards (section 5.2). The design reads this
  as an even draw from the stage's own shortlist;
- 22 November 2026: the lean of a model towards the kind of molecule its training answers are is accepted as a fact
  of the data. No fixed offset and no matching by kind (section 5.5). The twin stays as a measurement;
- 22 November 2026: float32 on Kaggle, with its scores checked against the box's within a tolerance (section 8).

**Open, for the user:**

1. **The prior in the final score** (section 1). This design keeps it and reads the order without it. With today's
   terms, leaving it out costs 0.11 to 0.23.
2. **Molecules without an [M+H]+ spectrum in stage 1** (the review's question 16). The proposal of section 3.4: they
   keep today's score in full until stage 4. The pilot does not touch them.
3. **MassSpecGym's molecules** in stage 0's table (section 5.3). The pilot keeps them.
4. **The numbers of gate B and of the Kaggle tolerance** (sections 6 and 8). The pilot's rule has no free number.
5. **The time left.** The competition's closing date is not recorded in the repository.

## 11. The review of 22 November 2026, and what the design does with it

An independent review (Opus 5.5, read-only) found no blocker, seven major findings, eight minor ones and one question.

| # | the finding | what the design does | section |
|---:|---|---|---|
| 1 | major: a model can win by spotting the kind of candidate, and the gates cannot see it | measured by the twin, on real shortlists, by kind of rival; the training groups are real shortlists; no offset and no matching by kind (the user's decision). The counts made the finding concrete: `sim67` trained on no development answer's simulation | 5.5 |
| 2 | major: gate A can be won on the precursor's mass error | the deciding reading compares candidates of one formula; a precursor stored as the theoretical mass gets a timsTOF-sized error in training | 3.2, 6 |
| 3 | major: annotations over 16 candidates in training and 100 in use; the answer is the most typical candidate | computed over the 100 in both; a check with no model before arm B; arm B is not in the pilot | 3.3 |
| 4 | major: the matched w halves the evidence | w is matched to both terms that leave the final score, over the first 25 candidates; the matched w is the judged one | 6 |
| 5 | major: rivals chosen by `sim67` teach only what the cosine lacks, and gate B may stall | an even draw from the stage's shortlist (the user's direction); gate B says what follows when the cascade stays behind. The even draw brings back a risk that the first draft's rivals partly covered (risk 5) | 5.2, 6, 9 |
| 6 | major: padded rows are attended to, so a number depends on the padding | one fixed layout of 202 rows; a test that a number does not depend on its batch; the claim "equal to `sim67` at step 0" is withdrawn | 3.1, 7 |
| 7 | major: gate B is weak at its sample sizes, and vague | named, pooled populations; conditions on the difference itself | 6 |
| 8 | minor: the training cost is not planned | the pilot: about $5.50 under a cap of $10; stage 1's budget after it | 5.4 |
| 9 | minor: the exclusions must hold for the rivals too | a rival that is the answer of a molecule kept for the readings is never drawn | 5.3 |
| 10 | minor: no rule for a shortlisted candidate without a `pair` value | its shortlist's median, with a test | 3.4, 7 |
| 11 | minor: the plan named functions that use other peak lists | `tokens.py` owns both peak lists | 3.2, 7 |
| 12 | minor: stage 3's rows with a zero bias get 40 to 100 times a peak's attention | their bias starts at the peaks' mean | 3.2 |
| 13 | minor: Kaggle's GPUs have no native bfloat16 | float32 there; scores checked within a tolerance | 8 |
| 14 | minor: the external check is read more than once | section 1's look is recorded as one; nothing else reads it before gate B's one reading | 1, 6 |
| 15 | minor: `sim67` saw gate A's validation molecules | gate A is read on molecules that the ranker never saw | 6 |
| 16 | question: negative spectra in stage 1 | a proposal: a molecule without an [M+H]+ spectrum keeps today's score | 3.4, 10 |

## 12. The pilot as built, and its review (22 November 2026)

The pilot's code is `pipeline/pair_model/` ([its README](../pair_model/README.md) has the launch commands), the
readings script `results/pair_model/scripts/pilot_readings.py` and `tests/test_pair_model.py`. It was built by one
agent and reviewed by a second (both Opus 5.5), and it has run on the box's CPU only. The tables' counts equal
[shortlist_kinds.md](../results/pair_model/shortlist_kinds.md)'s. No training molecule is a molecule kept for the
readings, and of 639,886 training rivals 2,290 may not be drawn (753 are answers of evaluation molecules that are
not training molecules, 1,536 are in the exclusion lists, 1 is a placeholder test molecule).

**The review's findings, all fixed before any run:**

| severity | the finding | the fix |
|---|---|---|
| blocker | reading 1 compared the model, which reads [M+H]+ spectra, with a GLACIER cosine pooled over negative spectra too; a model no better than GLACIER would have read +0.020 [+0.004, +0.035] | the baseline is GLACIER's cosine over the same [M+H]+ spectra; with it as a stand-in for the model, reading 1 is exactly 0 |
| blocker | one failed listing of Modal's apps made the guard mark every run ended and stop watching, so the spend could pass $10 | a failed listing changes nothing and refuses a launch; a run is ended only after two successful listings without it |
| medium | the verdict left the twin to a judgement after the result | the twin is in the rule (section 6) |
| medium | 27 % of the natural products' rivals were rivals in training, and no reading separated that | reading 6 |
| medium | 158 of the 662 natural-product molecules share an answer with another, so the intervals were too narrow | an interval draws answers |
| medium | the guard's ledger around a launch: a row written late, and a row that could never end | written before the launch; ended at once when the client exits without an app |
| medium | the command that brings the scores back wrote them one directory too deep | corrected, with a test |
| low | the drawn precursor errors had a hole under 0.2 ppm | drawn from every timsTOF error |
| low | the candidate ion row lacked the adduct and energy vectors that `sim67` saw on a simulated spectrum | its kind vector starts at them |
| low | the test of a run started again could not fail | it cuts after a pass with random draws |

**Checked and found sound by the review:** the loss and the groups; that the twin lacks only the measured rows; that
a block alone gives exactly `sim67`'s vector; no leak between the training and the reading tables, recomputed from
the structures; that a run started again equals an uninterrupted one. With the ranker's cosine as a stand-in for the
model, reading 1 was −0.030 on the natural products against the first baseline, and the corrected baseline is higher:
reading 1 does not reward a model that only computes the ranker's cosine again.

**Not checked, because the box has no GPU:** everything on Modal itself, the speed and the memory on the GPU, and
how far float32 and mixed precision differ. The trial run measures these first, for under $0.80.

**Known and left as they are:**

- The drawn precursor errors have a median of +1.9 ppm, the GNPS timsTOF spectra's own offset. A model can learn that
  offset. Reading 1 is not touched by it; readings 2 and 5 can be.
- Three molecules of Public natural products have no comparable [M+H]+ spectrum for GLACIER. Their baseline is the
  saved order, which is stronger than GLACIER's cosine.
- The readings are scored in mixed precision, as the models train. Kaggle will run float32 (section 8).
- The tables and the readings read the saved shortlists from another branch's worktree
  (`mass-spec-dataset-answer-places-2-to-25`). If that worktree is removed, the readings cannot run.

## 13. The pilot's result (22 November 2026)

The pilot ran on Modal on 22 November 2026 from commit `80f8a74f`, on one A100 80 GB: the trial, the pair model and
the twin for 12 passes each, and the scoring of the reading table. **The verdict by the rule of section 6 is "stop".**
The full page is [pilot_readings.md](../results/pair_model/pilot_readings.md), with
[its record](../results/pair_model/pilot_readings.json). Differences are in MRR@25, paired by molecule, with 95 %
intervals from a cluster bootstrap by answer.

| | the natural products (662 molecules) | GNPS timsTOF stress (1,923) |
|---|---|---|
| reading 1: pair − GLACIER's [M+H]+ cosine, within the answer's formula | −0.082 [−0.110, −0.053] | −0.135 [−0.152, −0.119] |
| … MRR@25 by the pair model / by GLACIER's cosine | 0.353 / 0.435 | 0.419 / 0.554 |
| reading 2: `w × pair` in place of GLACIER's term, over the shortlist | −0.024 [−0.040, −0.008] | −0.049 [−0.059, −0.039] |
| reading 4: the twin − a random order, within the answer's formula | +0.055 [+0.038, +0.072] | +0.044 [+0.034, +0.054] |
| … the pair model − the twin | +0.238 [+0.209, +0.265] | +0.281 [+0.265, +0.298] |
| reading 3: reading 1's measure on the training molecules (memory sample) | +0.171 [+0.117, +0.224] (Public natural products) | +0.174 [+0.128, +0.224] |
| reading 5: the cascade − the full score | −0.071 [−0.097, −0.045] | −0.122 [−0.138, −0.107] |
| … reading 1 on the molecules GLACIER never saw | +0.019 [−0.060, +0.099] (61 molecules) | −0.159 [−0.179, −0.136] (1,334) |

**What the result shows.**

- **The model reads the measured peaks.** It is 0.24 to 0.28 above the twin, which has no measured peaks.
- **It is worse than a cosine over the same two lists of peaks.** Within the answer's formula it reaches 0.353 where
  GLACIER's cosine reaches 0.435 on the natural products, and 0.419 against 0.554 on GNPS timsTOF stress. Both
  intervals are below zero, which is the rule's "stop".
- **It fits its training molecules and does not transfer.** On the training molecules the same measure is +0.17. On
  the never-seen molecules it is −0.08 and −0.14. The twin shows the same thing from the other side: with the
  candidate alone it puts the answer first in 69 % of its training groups, and it is only 0.05 above a random order
  on the never-seen molecules.
- **One memory did not show, and another did.** The pair model does not repeat the ranker's cosine (risk 5 of
  section 9): on the never-seen molecules its order is no closer to that cosine than GLACIER's cosine is (a
  difference in correlation of −0.007 and −0.012). But it remembers its training answers: on the never-seen natural
  products' shortlists, a rival that is a training answer gets a number 1.98 [1.50, 2.49] higher than the other
  rivals.
- **The 61 natural products that GLACIER never saw do not decide anything.** The reading there is +0.019 with an
  interval from −0.060 to +0.099.

**Why it is worse** ([the study of the scores](../results/pair_model/pilot_diagnosis.md), made after the result;
[the post-mortem](../results/pair_model/pilot_post_mortem.md), section 6).

- **The input was not the limit.** The stage's cosine computed from the model's own 100 measured and 100 simulated
  rows reads 0.439 and 0.555, the same as the stage's own cosine.
- **The model learned a rough comparison.** Its order agrees with the cosine's at a rank correlation of 0.43 to
  0.53, and a cosine with a tolerance of 1 Da still beats it (0.385 and 0.494).
- **Training rewarded memory of the answers.** On training molecules the twin, with no measured peak, reads 0.50
  and 0.68 where GLACIER's cosine reads 0.45 and 0.60. The training loss computed on never-seen molecules is 1.62
  to 1.71 for the pair model, against 0.27 to 0.58 on training molecules; the run had no validation set to show it.

**What the result does not show.**

- **Only the last checkpoint was read**, as the design fixed. The earlier passes' checkpoints were not kept, so the
  pilot cannot say whether an earlier pass reads better on the never-seen molecules.
- **Only 6,476 training molecules.** The pilot does not test the larger table of stage 0.

**For a later attempt** the post-mortem proposes (its section 9; nothing of it is tested): a validation set read at
every pass and a model kept at every pass, before anything else; then a run that cannot remember, and a run that
starts from the cosine; and the larger table only after one of them reaches the cosine on validation. The user
said on 22 November 2026 that a later attempt will run on Google Cloud GPU credits; the post-mortem's section 10
has the commands for any GPU machine and what is specific to Modal.

**The trial's measurements.** Training: 685 sequences a second for the pair model with every weight training (1,049
with the encoder frozen) and 1,380 for the twin (2,160 frozen); peak memory 25.7 GB and 13.5 GB. Scoring in mixed
precision: 1,974 sequences a second for the pair model and 4,102 for the twin; float32 is about 4.3 times slower.
Float32 against mixed precision, on the trial's model after 200 steps, over 2,323 pairs of 24 spectra: the largest
difference is 0.045 where the mean spread within a spectrum is 1.54, the first candidate is the same in all 24
spectra, and the mean Spearman correlation within a spectrum is 0.9999.

**The cost.** The pair model's run took 3,068 s and the twin's 1,595 s. Modal's bill is 0.10 dollars for the trial
and 1.40 for the twin; at the time of writing it did not yet cover the last hour of the pair model's run and the
scoring. The guard's upper bound by the clock is 4.67 dollars in all, under the cap of 10. The two checkpoints
(383 MB each) and the scores are on the Modal volume `mass-spec-pair-model` and in this branch's worktree
(`build/pair_model/`; the post-mortem's section 11 lists every file).
