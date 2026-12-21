# The ranker's cosine from more than one checkpoint (17 November 2026)

**The result.** The ranker's cosine averaged over three checkpoints (sim67, sim50 and final30), with b refitted relative to sim67's, gains on the development folds and on the external check's key row. Development folds (1,029 molecules), the stage run: no reference +0.014 [+0.005, +0.023], board-like +0.006 [-0.000, +0.012]. CASMI 2022 transfer, read once, board-like: the key row (never seen, no reference spectrum left, annotated answer; 172 molecules) +0.026 [+0.009, +0.046]; its PubChem-only answers (201) -0.004 [-0.018, +0.010]; the whole dataset +0.008 [-0.002, +0.018]; CASMI 2017 +0.007 [-0.009, +0.024]. The forecast for the public board is 0.416 to 0.424 against 0.409, within the board's noise of 0.03. The gain comes from final30, the checkpoint trained without simulated spectra, whose order differs most from the other two; sim67 and sim50 together do not gain. Two new sets of weights hold it, ranker-mean-of-three and ranker-mean-of-three-glacier-fragments-analogues; the default set and its output are unchanged. The stage runs the new set end to end with the reading of the harness. It costs two more checkpoints on Kaggle, the candidates fingerprinted once for the three: about 33 minutes more for the hidden test (estimated, not measured); the deployment does not ship them yet.

## What was read

The default set (`ranker-glacier-fragments-analogues`) scores every candidate with b = 24.8251 times the cosine of one contrastive checkpoint, `sim67`. Two more checkpoints of the same architecture are on the box: `sim50`, an earlier point of the same training with simulated spectra, and `final30`, the archived ranker, trained on measured spectra only ([results/simulated_finetune](../simulated_finetune/README.md)). Each variant below replaces the ranker's cosine by a combination of the checkpoints' cosines (each pooled over the molecule's spectra by the stage's own arithmetic, the archive's adduct weights): one checkpoint alone; the mean of two or three; a weighted sum with one weight per checkpoint; the mean of each checkpoint's z-scores across the molecule's candidates. Every other weight of the default set is held.

**The weight b.** Fitted by the answers' conditional log-likelihood, as `fit.py` fits (L2 1e-4), on folds 0 to 4 of the development datasets, in two models: over the default's shortlist with the other terms (prior, formula fit, GLACIER, fragment, loss, analogue) held as the offset (model "shortlist"), and over every candidate of the ranker set's own score with a and lambda held (model "ranker", `fit.py --fit ranker`'s). Fitted on sim67 these give b = 11.31 and 20.34, not the shipped 24.83: the fit on these datasets would itself move the reading (the column "b refitted itself" below). So that only the cosine changes, each variant's weight is its fitted weight times 24.8251 over sim67's fitted the same way on the same folds ("relative"): sim67 then reads exactly as the default. The two models give nearly the same relative weight for the means (the mean of the three: 30.40 and 29.10); the tables use model "shortlist".

**Two readings.** The ranker's score (prior, formula fit, b times the cosine) chooses each molecule's shortlist of 100, the only candidates that get GLACIER's, the fragment and the analogue terms. *Order only* holds the shortlist at the default's and changes the cosine in the score (cheap; each fold read with the weights fitted on the other four). *Re-shortlisted* runs the stage itself with the variant's cosine: the shortlist is chosen by it, and its new entrants get GLACIER's term (simulated where no store held them, into this checkout's cache) and the fragment and analogue terms, re-centred; it is the real pipeline's reading.

The harness (`scripts/ranker_ensemble.py`) runs the ranking stage's own code with the cosine replaced and every candidate's terms captured. With sim67 it gives every place of the reading in the branch `pubchem-only-share` on all six datasets (0 places differ; the first 100 and their scores equal), in both readings.

## Do the checkpoints disagree?

Spearman's rank correlation of two checkpoints' cosines among the candidates of the answer's formula (median over molecules). sim67 and sim50 agree at about 0.9 over every candidate of the formula and about 0.8 among the shortlisted; final30 agrees with them at about 0.7 and 0.55. None is above 0.95, so an ensemble could help; final30 is the one whose errors differ.

| dataset | molecules | sim67 ~ sim50 | sim67 ~ final30 | sim50 ~ final30 | the same, shortlisted only (67~50, 67~30, 50~30) |
|---|---:|---|---|---|---|
| Enveda natural products | 169 | 0.922 | 0.735 | 0.789 | 0.828, 0.590, 0.661 |
| TIMS Bench plant standards | 17 | 0.921 | 0.724 | 0.760 | 0.872, 0.581, 0.665 |
| Public natural products, never seen | 820 | 0.905 | 0.704 | 0.760 | 0.826, 0.552, 0.632 |
| CASMI 2022 transfer | 449 | 0.890 | 0.662 | 0.716 | 0.779, 0.501, 0.589 |
| CASMI 2017 | 163 | 0.909 | 0.707 | 0.755 | 0.821, 0.528, 0.608 |

The correlations of CASMI 2022 transfer and CASMI 2017 were read before the external check; they read the cosines only, no place.

## The development folds

Folds 0 to 4 of Enveda natural products (168), TIMS Bench plant standards (17) and the molecules of Public natural products the ranker never saw (844): 1,029 molecules. MRR@25 paired by molecule against the default set, with a 95 % bootstrap interval; "no reference" hides every reference spectrum of the molecule, "board-like" hides the twins.

| variant | b (relative to sim67's) | order only: no reference | order only: board-like | re-shortlisted: no reference | re-shortlisted: board-like | answers in the shortlist |
|---|---|---|---|---|---|---|
| sim67 | 24.83 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | not run | not run |  |
| sim50 | 25.66 | -0.0033 [-0.0137, +0.0078] | -0.0044 [-0.0129, +0.0043] | not run | not run |  |
| final30 | 22.78 | -0.0004 [-0.0138, +0.0124] | -0.0012 [-0.0115, +0.0082] | not run | not run |  |
| mean sim67+sim50 | 27.02 | +0.0026 [-0.0040, +0.0094] | -0.0001 [-0.0054, +0.0053] | not run | not run |  |
| mean of the three | 30.40 | +0.0141 [+0.0055, +0.0234] | +0.0057 [-0.0005, +0.0120] | +0.0138 [+0.0051, +0.0230] | +0.0057 [-0.0004, +0.0122] | 0.950 -> 0.954 |
| weighted sim67, sim50, final30 | 12.30, 8.96, 12.52 | +0.0122 [+0.0029, +0.0216] | +0.0056 [-0.0012, +0.0123] | not run | not run |  |
| weighted sim67, final30 | 17.75, 14.47 | +0.0118 [+0.0031, +0.0207] | +0.0054 [-0.0008, +0.0116] | not run | not run |  |
| z-score mean of the three | 3.54 | +0.0120 [+0.0027, +0.0214] | +0.0041 [-0.0028, +0.0109] | not run | not run |  |
| z-score mean sim67+sim50 | 3.06 | -0.0014 [-0.0083, +0.0054] | -0.0036 [-0.0088, +0.0016] | not run | not run |  |

| variant | Enveda, board-like | TIMS Bench, board-like | Public NP never seen, no reference | Public NP never seen, board-like | b refitted itself (not relative), pooled board-like |
|---|---|---|---|---|---|
| sim67 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0060 [+0.0001, +0.0119] |
| sim50 | +0.0150 [+0.0006, +0.0333] | -0.0098 [-0.0294, +0.0000] | -0.0034 [-0.0158, +0.0080] | -0.0081 [-0.0181, +0.0012] | +0.0054 [-0.0031, +0.0141] |
| final30 | -0.0031 [-0.0275, +0.0213] | +0.0049 [-0.0539, +0.0784] | +0.0060 [-0.0094, +0.0199] | -0.0009 [-0.0121, +0.0096] | +0.0029 [-0.0065, +0.0123] |
| mean sim67+sim50 | +0.0093 [+0.0006, +0.0207] | -0.0098 [-0.0294, +0.0000] | +0.0026 [-0.0052, +0.0099] | -0.0018 [-0.0080, +0.0044] | +0.0034 [-0.0035, +0.0104] |
| mean of the three | +0.0049 [-0.0081, +0.0208] | +0.0196 [-0.0294, +0.0882] | +0.0156 [+0.0054, +0.0248] | +0.0056 [-0.0020, +0.0126] | +0.0049 [-0.0020, +0.0123] |
| weighted sim67, sim50, final30 | +0.0051 [-0.0066, +0.0185] | +0.0196 [-0.0294, +0.0882] | +0.0131 [+0.0021, +0.0235] | +0.0054 [-0.0026, +0.0132] | +0.0053 [-0.0015, +0.0124] |
| weighted sim67, final30 | +0.0017 [-0.0137, +0.0167] | +0.0196 [-0.0294, +0.0882] | +0.0147 [+0.0041, +0.0241] | +0.0059 [-0.0015, +0.0130] | +0.0047 [-0.0023, +0.0114] |
| z-score mean of the three | +0.0070 [-0.0056, +0.0221] | -0.0098 [-0.0294, +0.0000] | +0.0125 [+0.0018, +0.0227] | +0.0038 [-0.0040, +0.0118] | +0.0081 [+0.0016, +0.0147] |
| z-score mean sim67+sim50 | +0.0040 [-0.0032, +0.0136] | -0.0098 [-0.0294, +0.0000] | -0.0010 [-0.0091, +0.0064] | -0.0049 [-0.0112, +0.0013] | +0.0039 [-0.0029, +0.0110] |

**The control with every weight free** (b, c, f, l and an fitted together on the shortlist, order only, cross-fitted): mean of the three: no reference +0.0297 [+0.0193, +0.0401], board-like +0.0133 [+0.0052, +0.0214] (weights 13.30, 9.73, 1.37, 0.17, 2.96); sim67: no reference +0.0251 [+0.0153, +0.0352], board-like +0.0100 [+0.0022, +0.0177] (weights 10.96, 9.58, 1.42, 0.20, 3.16). Most of that gain is the refit of c, f and an on these datasets, not the ensemble; weights fitted on the development folds have misled before (the forecast's record), so the control chooses nothing.

**The choice**: mean of the three, b = 30.3994 (relative). Why: the best pooled gain on the development folds under no reference, order only, cross-fitted (+0.014 [+0.006, +0.023]; board-like +0.006 [-0.001, +0.012]), with one weight (b) where the weighted sums need three or two for no better reading; every variant holding final30 gains about the same, sim67+sim50 alone does not.

Re-shortlisted (the stage run, b fitted on all five folds): no reference +0.0138 [+0.0051, +0.0230], board-like +0.0057 [-0.0004, +0.0122]; the answer is in the shortlist for 95.0% of the molecules before and 95.4% after; hit@25 board-like 0.915 -> 0.917.

## The guard: GNPS timsTOF stress, PubChem-only answers

The development datasets hold one PubChem-only answer. The chosen variant was read, before the external check and choosing nothing, on a random sample of GNPS timsTOF stress's never-seen molecules of folds 0 to 4 (150 PubChem-only and 150 annotated answers, seed 0, of the never-seen molecules of folds 0 to 4; the caches of the whole set were too costly in the time):

| GNPS timsTOF stress, never seen | n | order only, no reference | order only, board-like | re-shortlisted, no reference | re-shortlisted, board-like | in the shortlist |
|---|---:|---|---|---|---|---|
| every answer | 300 | +0.0054 [-0.0046, +0.0163] | +0.0023 [-0.0044, +0.0095] | +0.0028 [-0.0129, +0.0191] | -0.0014 [-0.0119, +0.0074] | 0.850 -> 0.843 |
| annotated answers | 150 | +0.0004 [-0.0138, +0.0143] | -0.0049 [-0.0137, +0.0009] | -0.0003 [-0.0145, +0.0136] | -0.0056 [-0.0146, +0.0008] | 0.800 -> 0.800 |
| PubChem-only answers | 150 | +0.0103 [-0.0062, +0.0281] | +0.0095 [-0.0007, +0.0233] | +0.0060 [-0.0244, +0.0337] | +0.0028 [-0.0166, +0.0186] | 0.900 -> 0.887 |

## The external check (read once)

The chosen variant, board-like (twins hidden), paired by molecule against the default set; re-shortlisted (the stage run) and order only.

| CASMI 2022 transfer | n | default | variant | difference (re-shortlisted) | hit@25 | in the shortlist | difference (order only) |
|---|---:|---:|---:|---|---|---|---|
| key row: never seen, no reference spectrum left, annotated answer | 172 | 0.3784 | 0.4047 | +0.0263 [+0.0091, +0.0464] | 0.802 -> 0.826 | 0.889 -> 0.895 | +0.0222 [+0.0065, +0.0399] |
| PubChem-only answers of the same stratum | 201 | 0.2671 | 0.2635 | -0.0036 [-0.0184, +0.0098] | 0.577 -> 0.597 | 0.716 -> 0.721 | -0.0031 [-0.0158, +0.0092] |
| the whole stratum (never seen, no reference spectrum left) | 373 | 0.3184 | 0.3286 | +0.0102 [-0.0014, +0.0215] | 0.681 -> 0.702 | 0.796 -> 0.802 | +0.0086 [-0.0021, +0.0190] |
| whole dataset | 468 | 0.4132 | 0.4213 | +0.0082 [-0.0017, +0.0177] | 0.720 -> 0.739 | 0.823 -> 0.827 | +0.0069 [-0.0020, +0.0156] |
| CASMI 2017, whole dataset | 164 | 0.7082 | 0.7148 | +0.0066 [-0.0091, +0.0241] | 0.933 -> 0.927 | 0.963 -> 0.951 | +0.0068 [-0.0089, +0.0244] |

The forecast: the board has moved by 0.26 to 0.57 of the key row's gain, so 0.416 to 0.424 against 0.409; board differences under 0.03 are noise.

## The new sets of weights

`ranker-mean-of-three` holds the `ranker` set's a, lambda, adduct weights and pooling, the three checkpoints (`ranker_files`, each held to its SHA-256 in `ranker_sha256s`; `ranker_sha256` is the digest of the three, `scorers.ensemble_sha256`) and the chosen b; `ranker-mean-of-three-glacier-fragments-analogues` extends it with the default set's GLACIER, fragment, loss and analogue weights and constants, held. `ranker_ensemble.py write-sets` writes both from the record and the shipped sets (fit.write_weights_py; no number typed); the default set and every other set are unchanged. The stage computes such a set's cosine as the mean of each checkpoint's (`scorers.checkpoint_mean`), each checkpoint read from `build/isomer_rank/ranker/`, or from one dev cache per checkpoint. End to end on TIMS Bench plant standards (library off), the stage with `ranker-mean-of-three-glacier-fragments-analogues` gives the same first 100 in the same order as the harness, its scores within 7e-15, in 96 s (each checkpoint's structures embedded in 16.53, 17.72, 17.93 s; the candidates fingerprinted once for the three (contrastive.cosines_of_several): 71 s for the three checkpoints' cosines; the ranked output is identical to a run that fingerprinted the candidates once per checkpoint (75 s)). Test: `pipeline/tests/test_ranker_ensemble.py`.

## Cost on Kaggle

Not measured on Kaggle. For the public test file (400 molecules, 1,213 spectra, 3.65 million distinct candidates) one checkpoint's cosine took 403 s on this box with 4 torch threads (dry_run_tier1.json: spectra 112 s, structures 286 s) and 1,380 s in the Kaggle notebook (SUBMISSIONS.md, 13 November 2026). The new set fingerprints the candidates once and embeds them with each checkpoint (contrastive.cosines_of_several); each further checkpoint then costs its embeddings only: about 1,590 of one checkpoint's 2,190 CPU-seconds here (fingerprinting measured at 0.164 ms per candidate per core, about 600 CPU-seconds). On Kaggle's 4 cores that is about 1,000 s a checkpoint, about 2,000 s (33 minutes) for the two more, estimated by scaling, not measured; without the sharing it would be about 2,760 s. GLACIER's term costs nothing more: the notebook simulates every shortlisted structure, 100 per molecule, whatever the shortlist. Shipped: sim50.pt and final30.pt (424.5 MB each) beside sim67.pt in the ranker dataset. pipeline/deploy/notebook.py and kaggle_upload.py ship and pass one checkpoint (the ranker set's ranker_file) and need a change to ship the three and to point the stage at them; not done (the stage refuses the set, naming the missing checkpoints, rather than run without them).

## Reproduce

    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py subsets
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py caches --checkpoint sim50   # and final30 (about 70 min each on 4 CPUs)
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py base
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py correlation
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py development
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py control --variants "mean of the three" sim67
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py reshortlist --variant "mean of the three" && ... merge
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py choose --variant "mean of the three" --why ...
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py stress
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py external
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py write-sets
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py page

The runs read: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share` (view `up_to_3_spectra`): the default set's library-off runs, formula-only's library runs (the promoted candidates), the per-molecule readings; sim67's cosine caches in the main checkout's `build/evaluation_cosines/sim67/`; the caches of sim50 and final30 and every captured run in this checkout's `build/ranker_ensemble/`. The record: [ranker_ensemble.json](ranker_ensemble.json).
