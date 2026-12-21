# Do the small peaks that the cleaning drops hold structure information? (19 November 2026)

Written by [`scripts/small_peaks_learned.py`](scripts/small_peaks_learned.py) from
[`small_peaks_learned.json`](small_peaks_learned.json). The rules (below the tables) were committed before any
validation reading (commit `ac454021`), and the late-fusion check before it was run (commit `d72340ee`).

## The answer

**No, by the rule written before the reading: step 1 fails, so step 2 was not run and no ranking term is proposed.**
A model that reads the kept peaks and the small peaks together places the right isomer first less often than the same
model on the kept peaks alone: −8.7 points [−9.3, −8.1] of first-place share for [M+H]+ (15,007 validation molecules),
−6.3 points [−6.7, −5.9] over every adduct family. The small peaks alone do hold some structure information: arm (c)
places the right isomer first for 16.3 % of [M+H]+ molecules, against 8.3 % by chance and 8.3 % for the same model
with no peak at all. But almost all of it is information that the kept peaks already give. Adding arm (c)'s
small-peak signal to arm (a) after training (the late-fusion check) gains +1.6 points [+1.1, +2.0] for [M+H]+ on
enveda-180's isomers, under the bar of 2 points, and +1.0 [−0.3, +2.4] on the pipeline's own candidates (290
molecules). The gain is in the middle and strong thirds of the spectra by base peak; the weakest third reads none.

What this says about the user's hunch:

- **The small peaks are not empty.** On molecules and formula groups that no model saw, they predict structure better
  than the prior. So the shared sample of one injection is not all of their signal.
- **They add little beyond the kept peaks**, and a joint model does worse than the kept peaks alone. The joint model
  fits its training molecules faster (training loss 0.0599 against 0.0620 at epoch 3) and generalises worse (its best
  dev loss is 0.0682 against 0.0676). This suggests that the small peaks let it learn the training molecules
  themselves, the confound that the manager's check suspected.
- **The test-like spectra have fewer small peaks.** A median Enveda natural products query spectrum has 20 small peaks
  (68 % have at least one), and TIMS Bench plant standards' median spectrum has none. A median enveda-180 spectrum has
  68, and a median spectrum of its strongest third by base peak 266. The fused gain is +2.4 points in [M+H]+'s strongest third and +0.4 [−0.3, +1.2] in its
  weakest. So even the small gain would mostly not reach the hidden test.

## Step 1: the isomer test on enveda-180's own isomers

Validation: 16,345 molecules in 1,385 formula groups, none of them, nor any isomer of them, seen in training. One unit
per (molecule, adduct family); each is ranked among every enveda-180 molecule of its formula (median 30 for [M+H]+).
"first" is the share placed first; MRR is the mean reciprocal rank; Tanimoto is the fingerprint measure (the predicted
bits at probability 0.5 against the true bits). (p) is arm (c)'s model with every peak left out: what adduct, energy and
precursor alone give. Intervals: 95 %, 2,000 bootstrap draws over molecules.

| adduct family | molecules | chance first | first (a) kept | first (b) kept + small | first (c) small | first (p) no peak | MRR (a) | MRR (b) | MRR (c) | MRR (p) | Tanimoto (a) | Tanimoto (b) | Tanimoto (c) | Tanimoto (p) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [M+H]+ | 15,007 | 0.083 | 0.434 | 0.348 | 0.163 | 0.083 | 0.587 | 0.510 | 0.313 | 0.205 | 0.319 | 0.306 | 0.254 | 0.204 |
| [M−H]− | 5,596 | 0.104 | 0.370 | 0.297 | 0.140 | 0.118 | 0.532 | 0.466 | 0.294 | 0.268 | 0.297 | 0.281 | 0.220 | 0.213 |
| other | 7,754 | 0.078 | 0.139 | 0.128 | 0.101 | 0.094 | 0.272 | 0.260 | 0.228 | 0.220 | 0.226 | 0.227 | 0.223 | 0.221 |
| all families (28,357 units) | 16,345 | 0.086 | 0.341 | 0.278 | 0.141 | 0.093 | 0.490 | 0.433 | 0.286 | 0.221 | 0.289 | 0.279 | 0.239 | 0.210 |

The paired differences. The rule: (b) − (a) must be at least +0.020 in first place, with the interval above 0, for
[M+H]+ and for all families.

| adduct family | first (b) − (a) | MRR (b) − (a) | first (c) − chance | first (c) − (p) | MRR (c) − (p) | first, fused − (a) | MRR, fused − (a) |
|---|---|---|---|---|---|---|---|
| [M+H]+ | **−0.087 [−0.093, −0.081]** | −0.077 [−0.081, −0.073] | +0.080 [+0.074, +0.085] | +0.080 [+0.075, +0.085] | +0.108 [+0.104, +0.111] | +0.016 [+0.011, +0.020] | +0.017 [+0.014, +0.019] |
| [M−H]− | −0.073 [−0.082, −0.064] | −0.066 [−0.072, −0.060] | +0.036 [+0.028, +0.044] | +0.022 [+0.017, +0.027] | +0.026 [+0.023, +0.030] | +0.008 [+0.003, +0.014] | +0.007 [+0.004, +0.010] |
| other | −0.010 [−0.016, −0.005] | −0.011 [−0.015, −0.008] | +0.023 [+0.017, +0.029] | +0.006 [+0.004, +0.009] | +0.008 [+0.006, +0.010] | +0.004 [+0.001, +0.007] | +0.005 [+0.003, +0.007] |
| all families | **−0.063 [−0.067, −0.059]** | −0.057 [−0.060, −0.054] | +0.055 [+0.051, +0.060] | +0.048 [+0.045, +0.051] | +0.064 [+0.062, +0.067] | +0.011 [+0.008, +0.014] | +0.012 [+0.010, +0.013] |

- **Step 1 fails**: (b) − (a) is negative in every family, far from +0.020. Resampled by formula group in place of by
  molecule, the intervals of (b) − (a) are the same to 0.001 ([M+H]+ [−0.093, −0.081]; all families [−0.068, −0.059]).
- **Arm (c) is above chance** in every family. In the "other" family (mostly [2M+Na]+ and [2M+H]+) every arm is
  close to chance, and the small peaks add almost nothing there.
- **The fused reading** is z(a) + w · (z(c) − z(p)) with w = 1, the largest value of the grid, chosen on the 8,809
  dev molecules (pooled first place 0.338 at w = 0, 0.348 at w = 0.75 and at w = 1). It is under the bar of +0.020 in
  every family.

### By thirds of the base peak intensity

Thirds of each family's units by the median `base_peak_intensity` of their spectra. "small" is the median number of
small peaks per spectrum.

| family, third | base peak (median) | small peaks (median) | molecules | first (a) | first (b) | first (c) | first (p) | first (b) − (a) | first (c) − (p) | first, fused − (a) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| [M+H]+, weak | 138,414 | 80 | 5,003 | 0.440 | 0.356 | 0.157 | 0.094 | −0.085 [−0.095, −0.075] | +0.063 [+0.055, +0.070] | +0.004 [−0.003, +0.012] |
| [M+H]+, middle | 811,566 | 174 | 5,002 | 0.441 | 0.358 | 0.173 | 0.083 | −0.083 [−0.094, −0.074] | +0.090 [+0.082, +0.099] | +0.019 [+0.011, +0.027] |
| [M+H]+, strong | 7,359,440 | 278 | 5,002 | 0.422 | 0.329 | 0.160 | 0.072 | −0.093 [−0.103, −0.083] | +0.087 [+0.079, +0.096] | +0.024 [+0.016, +0.032] |
| [M−H]−, weak | 5,851 | 0 | 1,866 | 0.291 | 0.241 | 0.102 | 0.102 | −0.050 [−0.065, −0.034] | +0.000 [−0.003, +0.003] | +0.001 [−0.003, +0.004] |
| [M−H]−, middle | 39,476 | 5 | 1,865 | 0.380 | 0.298 | 0.124 | 0.114 | −0.082 [−0.099, −0.066] | +0.010 [+0.003, +0.018] | +0.005 [−0.005, +0.016] |
| [M−H]−, strong | 212,346 | 94 | 1,865 | 0.439 | 0.352 | 0.194 | 0.139 | −0.087 [−0.103, −0.070] | +0.055 [+0.042, +0.068] | +0.019 [+0.007, +0.031] |
| other, weak | 4,082 | 0 | 2,585 | 0.141 | 0.125 | 0.098 | 0.099 | −0.016 [−0.024, −0.007] | −0.002 [−0.003, −0.000] | −0.001 [−0.002, +0.001] |
| other, middle | 34,304 | 1 | 2,584 | 0.144 | 0.133 | 0.099 | 0.097 | −0.011 [−0.021, −0.001] | +0.002 [−0.002, +0.007] | +0.005 [−0.000, +0.009] |
| other, strong | 362,350 | 45 | 2,585 | 0.131 | 0.128 | 0.105 | 0.086 | −0.003 [−0.013, +0.006] | +0.019 [+0.012, +0.026] | +0.008 [+0.002, +0.015] |

Weak spectra hold no small peaks to read, as expected: [M−H]−'s and the other family's weakest thirds have a median of
none, and there arm (c) equals its no-peak reading. Arm (b) loses in every third, the weakest included, so its loss
is not only noise from many small peaks.

### The harder reading: the isomer index's candidates

439 validation units ([M+H]+ 290, [M−H]− 149), drawn with a fixed seed, each ranked among every structure the
pipeline's isomer index files under its formula (median 3,926 for [M+H]+; the answer was in the index for all 439).
11 drawn units whose formula has more than 20,000 structures were skipped.

| family | molecules | first (a) | first (b) | first (c) | first (p) | first, fused | MRR (a) | MRR (b) | MRR, fused | first (b) − (a) | MRR (b) − (a) | first, fused − (a) | MRR, fused − (a) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|
| [M+H]+ | 290 | 0.098 | 0.053 | 0.012 | 0.000 | 0.109 | 0.173 | 0.108 | 0.191 | −0.045 [−0.069, −0.024] | −0.065 [−0.085, −0.044] | +0.010 [−0.003, +0.024] | +0.018 [+0.007, +0.030] |
| [M−H]− | 149 | 0.074 | 0.034 | 0.007 | 0.007 | 0.087 | 0.121 | 0.071 | 0.131 | −0.040 [−0.074, −0.007] | −0.051 [−0.078, −0.026] | +0.013 [−0.013, +0.040] | +0.010 [−0.003, +0.025] |
| both (439 units) | 438 | 0.090 | 0.047 | 0.010 | 0.002 | 0.101 | 0.155 | 0.095 | 0.171 | −0.043 [−0.064, −0.025] | −0.060 [−0.076, −0.044] | +0.011 [−0.002, +0.025] | +0.016 [+0.007, +0.025] |

The same answer: the joint model loses, and the fused small-peak signal adds about one point of first place.

## The models and the data

- **Data**: enveda-180's 1,153,785 raw spectra in `data/competition/train.parquet`, split into kept and small peaks
  by the cleaning's own steps (the kept peaks equal `clean_peaks`'s output in all 23,105 spectra checked). Molecules
  left out: the 400 molecules of the placeholder test file's source rows (each of its 1,213 rows matched an
  enveda-180 row by adduct, precursor m/z and base peak intensity) and 2 molecules of the evaluation datasets. The
  held-out list's 579 keys hold no enveda-180 molecule. Left: 182,539 molecules; training 157,385 (20,147 formulas),
  dev 8,809 (715 formula groups), validation 16,345 (1,385 formula groups).
- **The model**: an embedding bag over the peaks' tokens (m/z at 0.01 Da and at 1 Da; precursor minus m/z at 0.01 Da
  and at 1 Da; one block of tokens per channel; weights √(intensity / base peak) for the kept peaks and
  √(intensity / (0.001 × base peak)) for the small peaks, each channel scaled to unit length per spectrum), the adduct,
  energy and precursor tokens, 256 dimensions, then a layer norm, 512 hidden units, dropout 0.2 and 2,048 Morgan bits
  (binary cross-entropy; Adam, learning rate 0.001, batch 512).
- **Training**: the same 400,000 training spectra for the three arms (drawn with a fixed seed from 994,877; the dev
  loss on all 54,742 dev spectra). Each arm stopped one epoch after its best dev loss.

| arm | input | best epoch | dev loss at best | training loss at epoch 3 | threads | minutes |
|---|---|---:|---:|---:|---:|---:|
| (a) | kept peaks | 3 | 0.06758 | 0.0620 | 1 | 17 |
| (b) | kept and small peaks | 2 | 0.06822 | 0.0599 | 3 | 27 |
| (c) | small peaks | 2 | 0.07287 | 0.0692 | 2 | 24 |

**Models trained: three, one per arm, each once.** No other variant was trained. Two runs did not finish and are not
counted: a 20-batch timing check of each arm, and a first launch of the three arms that was stopped after about a
minute because it used more memory than allowed (the fingerprint targets were then unpacked per batch; nothing else
changed). The late-fusion check and the reading (p) use the trained models; neither trains a model.

## What was not measured

- **Step 2** (a ranking term on Enveda natural products and TIMS Bench plant standards): not run, because step 1
  failed. No CASMI reading, no Kaggle cost.
- **Other model designs**: by the task's rule, no other design was tried. A design that keeps the small peaks from
  dominating the joint model (for example stronger regularisation of their channel) might do better than (b). The
  late-fusion check gives a guide to what such a design could add at most on these spectra: about +1.6 points for
  [M+H]+.
- **What kind of information the small peaks hold** (isotope peaks of kept fragments, weak fragments, or by-products
  of the library's synthesis that go with a chemotype) was not separated. The other branch, `exp-small-peaks`, reads
  hand-made fragment terms on them.
- The run used 1, 3 and 2 torch threads; a run on other thread counts can differ in the last digits.

## How to reproduce

From the worktree's root, CPU only; every output goes to `build/small_peaks_learned/` of the checkout (4.2 GB at the
end: the peak arrays 2.4 GB, the three models 1.2 GB). About 35 minutes in all on 6 threads.

```sh
S=pipeline/results/isomer_rank/scripts/small_peaks_learned.py
.venv/bin/python -I $S extract --processes 6         # the raw rows, kept and small peaks (40 s)
.venv/bin/python -I $S split --processes 6           # the leave-out list, the split, the Morgan bits (10 s)
OMP_NUM_THREADS=1 .venv/bin/python -I $S train a --threads 1 --epochs 6 --patience 1 --max-spectra 400000 &
OMP_NUM_THREADS=3 .venv/bin/python -I $S train b --threads 3 --epochs 6 --patience 1 --max-spectra 400000 &
OMP_NUM_THREADS=2 .venv/bin/python -I $S train c --threads 2 --epochs 6 --patience 1 --max-spectra 400000 &
wait                                                 # 17, 27 and 24 minutes
for arm in a b c; do .venv/bin/python -I $S predict $arm --threads 6; done
.venv/bin/python -I $S predict c --empty --threads 6                  # reading (p)
.venv/bin/python -I $S isomers                                         # the isomer test (20 s)
for arm in a c; do .venv/bin/python -I $S predict $arm --side dev --threads 6; done
.venv/bin/python -I $S predict c --side dev --empty --threads 6
.venv/bin/python -I $S fusion                                          # w on the dev molecules, then validation
.venv/bin/python -I $S index-isomers --n 300 --processes 6             # the isomer index's candidates (2 min)
.venv/bin/python -I $S report                                          # writes small_peaks_learned.json
```

## The rules, written before the reading

**The small peaks.** `clean/peaks.py` drops peaks above precursor + 2 Da, then merges points within 20 ppm, then drops
peaks under 0.1 % of the base peak, then keeps the 300 strongest. The small peaks are the merged peaks at or below
precursor + 2 Da that the floor or the cap removes. The kept peaks are the cleaning's output.

**The three arms.** One model is trained three times on enveda-180's raw timsTOF spectra. Only its input differs:
(a) the kept peaks; (b) the kept peaks and the small peaks, as two separate channels; (c) the small peaks alone. Every
arm also gets the adduct, the collision energy and the precursor m/z in 10 Da bins. The target is the molecule's Morgan
fingerprint (radius 2, 2,048 bits, chirality off). Each arm stops at the epoch with the lowest loss on the dev
molecules (whole formula groups that neither training nor validation holds). Three models are trained in all, one per
arm, with the same settings, the same training spectra and the same seed.

**Left out of training, dev and validation:** every molecule of the six evaluation datasets (by `plain_ik14` and
`metric_key`), the molecules of the placeholder test file's source rows, and the molecules of the held-out list
`legacy-pipeline/benchmark/frozen/final_slice_t1.txt` (through `tier1.json` and `alias_keys_t1.json`).

**The split.** By formula: every molecule of a formula with two or more molecules goes to one side, chosen by a hash of
the formula (10 % validation, 5 % dev, 85 % training). Molecules alone in their formula go to training. So no model has
seen a validation molecule or any of its same-formula isomers.

**The isomer test.** For each validation molecule and adduct family ([M+H]+, [M-H]-, other), the arm's logits are
averaged over the molecule's spectra of that family. Each same-formula molecule of enveda-180 is scored by the log
likelihood of its fingerprint bits under the predicted probabilities. Ties count as the expected rank under a random
order. Reported per arm: the share placed first and the mean reciprocal rank; and the paired difference (b) minus (a)
with a 95 % bootstrap interval over molecules (2,000 draws).

**The rule.** The small peaks **pass step 1** if (b) beats (a) on the isomer test with enveda-180's isomers, in the
[M+H]+ family and in all families pooled, by at least 2 points of first-place share with a 95 % interval above 0.
Arm (c) is above chance if its first-place share's interval lies above the mean of 1 / (number of isomers).

**The fingerprint measure.** The mean Tanimoto between the predicted bits (probability ≥ 0.5) and the true bits, per
molecule and family.

**Step 2** is run only if step 1 passes, with the rule of the task: (b)'s score added to the vendor set with one free
weight chosen by cross-validation over folds 0 to 4, every other weight fixed; (b) earns the term only if it gains at
least +0.010 MRR@25 on Enveda natural products, board-like and library off, with an interval above 0, and more than (a)
gains in the same way.

## A supplementary reading, written after the step 1 reading and before it is run

Step 1's reading showed arm (b) below arm (a), and arm (c) above the reading from adduct, energy and precursor alone.
Arm (b) may lose because one model overfits the larger input, not because the small peaks hold nothing that the kept
peaks lack. So one more reading, of the models already trained (no model is trained for it): the late fusion
z(a) + w · (z(c) − z(p)), where z are the arms' logits per (molecule, adduct family) and z(p) is arm (c)'s model with
every peak left out (so that the fusion adds what the small peaks change in (c)'s prediction, not (c)'s prior a second
time). w is chosen from {0, 0.1, 0.2, 0.3, 0.5, 0.75, 1} by the pooled first-place share of the isomer test on the dev
molecules, and then read once on the validation molecules against arm (a), paired, with the same intervals. It is a
check of step 1's answer, not a second chance at step 1's rule: if the fused reading gains 2 points or more with an
interval above 0, the page says the small peaks hold information that arm (b) failed to use, and step 1 still fails
as written.

## Step 2, asked for although step 1 failed: the rule, written before the reading

On the user's request of 19 November 2026 (21:00 CET), step 2 is read on Enveda natural products and TIMS Bench plant
standards although step 1 failed. The rule is `STEP2_RULE` in the script, committed before the reading. In short: the
three trained models, nothing trained again, the fusion weight kept at 1; each shortlisted candidate of the vendor set
scored by the log-likelihood of its Morgan bits under arm (a), arm (c) and the fused prediction; each term alone, and
added to the vendor set with free weights chosen by cross-validation over folds 0 to 4 ((a) alone, (c) alone, fused
alone, and (a) and (c) with two weights), every other weight fixed. The pass mark: "(a) and (c)" gains +0.010 or more
board-like on Enveda natural products with its interval above 0, and more than "(a) alone". No stage option is built
and CASMI is not read, whatever the result.

## Step 2: the reading (19 November 2026, 21:07 CET)

Written by `small_peaks_learned.py step2-prepare` and `step2-read` into
[`small_peaks_learned_step2.json`](small_peaks_learned_step2.json).

**The answer: the small peaks earn no term.** "(a) and (c)" gains +0.003 [+0.000, +0.009] board-like on Enveda natural
products (one molecule better, none worse), under the pass mark of +0.010, and it gains nothing over "(a) alone":
+0.000 [+0.000, +0.000]. On these natural products neither model carries signal. Each term alone places the answer
about as chance does, and the cross-validation gives each term a small negative weight. Within a formula, arm (c)'s
term correlates 0.99 with arm (c)'s no-peak reading (p), and arm (a)'s term 0.93. So on these molecules both models
mostly give back the fingerprints that are typical of enveda-180, the Enamine screening library that the organisers
call a different region of chemical space from the test.

**The checks.**

- No molecule of Enveda natural products (176 answers) or TIMS Bench plant standards (28) was among the models'
  molecules, by the plain key or by the competition key (1,032 and 86 enveda-180 molecules share an answer's formula;
  698 and 57 of them were training molecules). The 2 evaluation molecules left out of training were in GNPS timsTOF
  stress and Public natural products.
- The raw rows: all 423 query spectra of Enveda natural products (folds 0 to 4) are enveda-np-examples rows of the
  training file, with the same counts of kept and small peaks. TIMS Bench's query file is its raw form.
- The harness reproduces the vendor set's places: 0 of 168 and 0 of 17 differ, library off and board-like (MRR@25
  0.8375 and 0.856 on Enveda natural products; 0.902 and 0.941 on TIMS Bench plant standards).

**Point 3: each term alone.** The answer's median place and the share placed first among the shortlisted candidates of
its formula (median 97 a molecule), Enveda natural products, folds 0 to 4. In brackets: the number of molecules.

| term | all (166) | under 20 small peaks (45) | 20 to 99 (31) | 100 or more (90) | weak third (56) | middle third (56) | strong third (54) |
|---|---|---|---|---|---|---|---|
| chance | 47.5, 1.6 % | 47.5, 1.5 % | 48, 2.0 % | 47.75, 1.6 % | 47.5, 1.8 % | 46.25, 1.6 % | 48.5, 1.5 % |
| the vendor set's score | 1, 76.5 % | 1, 73.3 % | 1, 80.7 % | 1, 76.7 % | 1, 76.8 % | 1, 76.8 % | 1, 75.9 % |
| the ranker's cosine | 4, 25.0 % | 3, 35.6 % | 4, 22.6 % | 4, 20.6 % | 4, 27.7 % | 4, 23.2 % | 4, 24.1 % |
| GLACIER's cosine | 3, 26.5 % | 5, 26.7 % | 3, 22.6 % | 3, 27.8 % | 5, 23.2 % | 3, 17.9 % | 2, 38.9 % |
| fragment and loss | 18, 3.4 % | 13.5, 4.9 % | 24, 8.5 % | 15.5, 0.9 % | 21.25, 0.1 % | 14.5, 5.8 % | 17, 4.3 % |
| analogue | 1, 52.5 % | 2.5, 40.0 % | 1, 59.7 % | 1, 56.2 % | 1.25, 50.9 % | 1.5, 50.2 % | 1, 56.5 % |
| (a) kept peaks | 34, 0.6 % | 39, 0.0 % | 29, 0.0 % | 34, 1.1 % | 36, 0.0 % | 29, 0.0 % | 37.5, 1.8 % |
| (c) small peaks | 39, 0.6 % | 43, 0.0 % | 37, 0.0 % | 39, 1.1 % | 46.5, 0.0 % | 34, 0.0 % | 39.5, 1.8 % |
| fused | 34.5, 1.2 % | 39, 0.0 % | 28, 3.2 % | 34.5, 1.1 % | 36, 1.8 % | 31, 0.0 % | 34.5, 1.8 % |

The thirds are by the strongest base peak of the molecule's query spectra (medians 56,600, 525,560 and 3,729,873); the
small-peak groups are by the largest number of small peaks in one of its query spectra.

**Point 4: added to the vendor set, cross-validated.** The paired difference in MRR@25 against the vendor set (board-like
0.856, library off 0.8375), 168 molecules, with the molecules better and worse. Weights are in units of the term's
standard deviation, chosen on four folds and read on the fifth, in the order of the held-out fold 0 to 4.

| added | weights (held-out fold 0, 1, 2, 3, 4) | board-like | library off | TIMS Bench, board-like (17) |
|---|---|---|---|---|
| (a) alone | −0.125, −0.25, −0.25, −0.25, −0.25 | +0.003 [−0.000, +0.009] (1 / 1) | +0.008 [−0.001, +0.021] (3 / 3) | +0.000 |
| (c) alone | −0.125, −0.25, −0.25, −0.25, −0.25 | +0.003 [+0.000, +0.009] (1 / 0) | +0.009 [−0.000, +0.021] (3 / 1) | +0.000 |
| fused alone | −0.125, −0.25, −0.25, −0.25, −0.25 | +0.003 [+0.000, +0.009] (1 / 0) | +0.009 [−0.000, +0.021] (3 / 1) | +0.000 |
| (a) and (c), two weights | (a): 0, 0, +1, 0, 0; (c): −0.125, −0.25, −1, −0.25, −0.25 | +0.003 [+0.000, +0.009] (1 / 0) | +0.006 [−0.006, +0.021] (4 / 2) | +0.000 |
| (a) and (c) against (a) alone | | **+0.000 [+0.000, +0.000]** (1 / 0) | −0.002 [−0.009, +0.002] (3 / 1) | +0.000 |

Every weight is negative or 0, but for (a)'s +1 on one fold. A negative weight means the term, on top of the vendor set,
points away from the answer; the weights are small, and they move one to four molecules.

**Point 5: the board-like difference by stratum** (Enveda natural products; "(a) and (c)" against the vendor set and
against "(a) alone").

| stratum | molecules | (a) and (c) − vendor set | (a) and (c) − (a) alone |
|---|---:|---|---|
| under 20 small peaks | 45 | +0.000 (0 / 0) | +0.000 (0 / 0) |
| 20 to 99 small peaks | 31 | +0.016 [+0.000, +0.048] (1 / 0) | +0.000 (0 / 0) |
| 100 or more small peaks | 92 | +0.000 (0 / 0) | +0.000 [+0.000, +0.000] (1 / 0) |
| weak third | 56 | +0.009 [+0.000, +0.027] (1 / 0) | +0.000 (0 / 0) |
| middle third | 56 | +0.000 (0 / 0) | +0.000 [+0.000, +0.000] (1 / 0) |
| strong third | 56 | +0.000 (0 / 0) | +0.000 (0 / 0) |

**How strong the evidence is.** The evidence that the term adds nothing here is clear, but it says more about the model
than about the small peaks. The models were trained on enveda-180, and they do not carry over to natural products even
from the kept peaks: arm (a) alone places the answer first for 0.6 % of molecules, against 1.6 % by chance. So this
reading cannot show whether the small peaks of natural-product spectra hold isomer information. Step 1 is the stronger
evidence on that question: about +1.6 points of first place beyond the kept peaks on enveda-180's own isomers.
The models that read this were trained on that library.
