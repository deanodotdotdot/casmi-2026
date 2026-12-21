# Analogues found in the ranker's embedding space: a small gain, a scorer and a named set (17 November 2026)

**The result.** A second analogue finder, the library molecules whose spectra the ranker's spectrum tower embeds nearest
to the query's, adds a small, consistent gain beside the existing analogue term. On the development folds the chosen
variant (`soft tau 0.05, k 20`, w = 0.76 fitted alone by the conditional log-likelihood, every other weight of the default
set held) reads +0.0030 [+0.0003, +0.0061] under no reference, pooled and cross-fitted, and +0.0003 [−0.0018, +0.0025]
board-like. On the external check, read once, CASMI 2022 transfer's key row (never seen, no reference spectrum left,
annotated answer; 172 molecules) moves by **+0.0104 [+0.0019, +0.0214]** board-like (16 molecules up, 7 down), its
PubChem-only answers (201) by +0.0012 [−0.0001, +0.0033], and CASMI 2017 by −0.0025 [−0.0097, +0.0022]. The forecast
for the public board is 0.412 to 0.415 against 0.409: inside the board's noise of 0.03. The guard on GNPS timsTOF stress's
PubChem-only answers shows no loss (+0.0028 [+0.0005, +0.0061] board-like). The term is read with 55 % of the library
molecules embedded (the time did not allow all of them). It is now a scorer of the stage and a named set,
`ranker-glacier-fragments-analogues-embedding`, which extends the default set unchanged; the default stays as it is. The
set does not run on Kaggle yet: the embeddings file is not a dataset of the notebook.

## What was built

**The library's embeddings** (`scripts/reference_embeddings.py`). The ranker `sim67`'s spectrum tower (the checkpoint of
the shipped `ranker` set) embedded one reference spectrum per library molecule (competition key) of the reference file,
on the CPU. The spectrum of each molecule was chosen without reading any answer: its adduct ([M+H]+ first, then
[M−H]−, then any other, [2M...] last), then its instrument class (timsTOF, QTOF, Orbitrap, then the others), then at
least 5 peaks, then a hash of its observation key. All 2.24 million spectra did not fit the time: the tower embeds about
4.4 spectra a second on one core of this shared box, so 7 processes for about 62 minutes embedded 150,528 of the
274,785 library molecules. They were embedded in a fixed order: the 94,135 molecules with a spectrum from any source
other than `enveda-180` first (the public libraries, the natural-product collections among them), then `enveda-180`'s,
each group in the order of a hash of the key. So the library read here is every public-library molecule and 56,393 of
`enveda-180`'s 180,650. The collision energies come from the cleaned table (the reference file does not hold them).

The tower ran under bfloat16 autocast, which is twice as fast here as float32: on 256 reference spectra the cosines
between the float32 and bfloat16 embeddings differ by 0.0003 on average and 0.0024 at most. The rows are stored as
float16 unit vectors, 2 KiB a spectrum (308 MB here; 563 MB for one spectrum of each of the 274,785 molecules).

**The queries.** The cosine caches (`build/evaluation_cosines/sim67/<dataset>/query_vectors.npy`) hold the query spectra's
embeddings. They are the same tower's float32 output in the same space: embedding 60 query spectra of Enveda natural
products again from the spectra file gives the cached vectors exactly (largest difference 0.0), unit length, and the
bfloat16 path agrees with them at a cosine of 0.99998 or more.

**The search.** For each molecule, the cosine of each of its query spectra (those with peaks and a finite embedding, as
the ranker's cosine reads them) with every embedded library spectrum; each library molecule's best over the molecule's
spectra; the 50 best. Three modes: any polarity; the query spectrum's own polarity only; and the molecule's query
spectra averaged first ("query mean", molecule to molecule). With one spectrum per library molecule, the variant that
averages the reference embeddings per library molecule first is the same search, so it is not read apart. **Hidden:**
every reference spectrum of the molecule's own keys (the `noref` hide file the analogue term of the reading reads), in
every condition, as the analogue term does.

**The term**, on each molecule's shortlisted candidates, in the existing analogue term's form (`analogue_term.py`:
Morgan radius 2, 2,048 bits, Tanimoto 1 for the same key, EPS 0.05, the equal centring of the default set):

    K(c)      = max over the k nearest library molecules j (cosine s_j >= theta) of s_j^p * Tanimoto(c, j)   ("max")
             or sum over them of softmax(s_j / tau) * Tanimoto(c, j)                                          ("soft")
    emb(c)    = log((EPS + K(c)) / (EPS + the mean of K over the shortlisted candidates of c's formula))
    new score = the default set's score + w * emb(c)     (0 outside the shortlist)

**The fit.** w by the conditional log-likelihood of the answer inside its formula and class among the shortlisted
candidates, as `fit.py --fit fragments` fits f, l and an (an L2 penalty of 1e-4), with every weight of the default set
held, cross-fitted on folds 0 to 4 of Enveda natural products (168), TIMS Bench plant standards (17) and the molecules
of Public natural products the ranker never saw (844). Two readings beside it, which choose nothing: the joint fit of
the fragment terms' scale (f and l together: the runs hold f·frag + l·loss as one column), an's scale and w, read
against the same fit without the term ("rescale only"); and w chosen by a search of MRR@25 (as `consensus_term.py` of
the branch `exp-consensus-term` chose its weight).

**In-sample embeddings.** The ranker was trained on the reference library, so its embedding of a library spectrum is
in-sample. That is also true at test time (the library is the training set), and the queries read here are molecules the
ranker never saw, so the reading is fair. The held-out list (`final_slice_t1.txt`) takes no part: the evaluation build
excludes every protected identity, and the fit reads only the development molecules of the evaluation datasets.

**The harness** (`scripts/embedding_analogues.py`) re-orders the default set's library-off run of each evaluation dataset
(the branch `pubchem-only-share`'s runs: each molecule's best 100 with every term) and assembles the library conditions
as `pipeline_readings.py` does. With w = 0 it gives every place of that reading: 0 places differ over the 1,029 development molecules, the 2,341 molecules of the stress set and the 632 of the external check. The shortlist is the rows with
GLACIER's term; the mean of K over a formula is over its shortlisted rows among the 100 (the stage's shortlist can hold a
few more rows of a formula below the 100: a constant per formula, which moves no order inside a formula).

## The term alone, inside the answer's formula

The chosen variant's term, alone, inside the answer's formula: the answer's place among the shortlisted candidates of its
formula (about 92 of them; ties shared), against the other terms read the same way. Development folds only (975
molecules whose answer is shortlisted with at least one other candidate of its formula).

| development dataset | molecules | median place: embedding term / existing analogue term / ranker's cosine / GLACIER's cosine | share first, the same order | median Spearman of the embedding term with: analogue / ranker / GLACIER |
|---|---:|---|---|---|
| Enveda natural products | 166 | 3 / 2.5 / 4 / 3 | 0.283 / 0.313 / 0.223 / 0.277 | 0.77 / 0.42 / 0.36 |
| TIMS Bench plant standards | 17 | 3 / 3 / 5 / 4 | 0.176 / 0.294 / 0.176 / 0.118 | 0.68 / 0.30 / 0.17 |
| Public natural products, never seen | 792 | 9 / 3 / 6 / 6 | 0.140 / 0.277 / 0.155 / 0.211 | 0.65 / 0.32 / 0.19 |
| pooled | 975 | 8 / 3 / 6 / 5 | 0.165 / 0.283 / 0.167 / 0.221 | 0.69 / 0.33 / 0.23 |

Alone, the term is weaker than the existing analogue term and about as strong as the ranker's cosine; on Enveda natural
products, the set nearest the hidden test, it is close to the existing term. It ranks the candidates much as the existing
analogue term does (Spearman 0.69), and differently from the two cosines. Every variant read alone:

| variant | molecules | median place: embedding term | existing analogue term | ranker's cosine | GLACIER's cosine | share first: embedding / analogue / ranker / GLACIER | median Spearman with analogue / ranker / GLACIER |
|---|---:|---:|---:|---:|---:|---|---|
| max, k 20, p 3 (base) | 975 | 7.0 | 3.0 | 6.0 | 5.0 | 0.159 / 0.283 / 0.167 / 0.221 | 0.654 / 0.317 / 0.239 |
| max, k 5 | 975 | 8.5 | 3.0 | 6.0 | 5.0 | 0.146 / 0.283 / 0.167 / 0.221 | 0.621 / 0.292 / 0.211 |
| max, k 50 | 975 | 6.5 | 3.0 | 6.0 | 5.0 | 0.158 / 0.283 / 0.167 / 0.221 | 0.649 / 0.317 / 0.24 |
| max, k 20, p 10 | 975 | 8.0 | 3.0 | 6.0 | 5.0 | 0.143 / 0.283 / 0.167 / 0.221 | 0.592 / 0.296 / 0.202 |
| max, k 20, p 30 | 975 | 13.0 | 3.0 | 6.0 | 5.0 | 0.119 / 0.283 / 0.167 / 0.221 | 0.511 / 0.263 / 0.168 |
| max, k 20, same mode | 975 | 7.0 | 3.0 | 6.0 | 5.0 | 0.157 / 0.283 / 0.167 / 0.221 | 0.653 / 0.314 / 0.24 |
| soft tau 0.02, k 20 | 975 | 10.0 | 3.0 | 6.0 | 5.0 | 0.139 / 0.283 / 0.167 / 0.221 | 0.6 / 0.296 / 0.196 |
| soft tau 0.05, k 20 | 975 | 8.0 | 3.0 | 6.0 | 5.0 | 0.165 / 0.283 / 0.167 / 0.221 | 0.686 / 0.33 / 0.228 |
| soft tau 0.1, k 20 | 975 | 7.0 | 3.0 | 6.0 | 5.0 | 0.180 / 0.283 / 0.167 / 0.221 | 0.687 / 0.342 / 0.234 |
| soft tau 0.05, k 5 | 975 | 8.0 | 3.0 | 6.0 | 5.0 | 0.157 / 0.283 / 0.167 / 0.221 | 0.629 / 0.308 / 0.206 |
| soft tau 0.05, k 50 | 975 | 7.0 | 3.0 | 6.0 | 5.0 | 0.166 / 0.283 / 0.167 / 0.221 | 0.693 / 0.334 / 0.233 |
| soft tau 0.05, k 20, same mode | 975 | 8.0 | 3.0 | 6.0 | 5.0 | 0.165 / 0.283 / 0.167 / 0.221 | 0.689 / 0.328 / 0.227 |
| max, k 50, theta 0.7 | 975 | 8.5 | 3.0 | 6.0 | 5.0 | 0.136 / 0.283 / 0.167 / 0.221 | 0.656 / 0.317 / 0.222 |
| max, k 50, theta 0.8 | 975 | 31.5 | 3.0 | 6.0 | 5.0 | 0.069 / 0.283 / 0.167 / 0.221 | 0.632 / 0.336 / 0.208 |
| soft tau 0.05, k 50, theta 0.8 | 975 | 31.5 | 3.0 | 6.0 | 5.0 | 0.075 / 0.283 / 0.167 / 0.221 | 0.61 / 0.335 / 0.201 |
| max, k 20, p 1 | 975 | 7.0 | 3.0 | 6.0 | 5.0 | 0.153 / 0.283 / 0.167 / 0.221 | 0.631 / 0.315 / 0.234 |
| soft tau 0.01, k 20 | 975 | 12.0 | 3.0 | 6.0 | 5.0 | 0.129 / 0.283 / 0.167 / 0.221 | 0.54 / 0.269 / 0.17 |
| soft tau 0.02, k 50 | 975 | 10.0 | 3.0 | 6.0 | 5.0 | 0.140 / 0.283 / 0.167 / 0.221 | 0.6 / 0.299 / 0.197 |
| soft tau 0.02, k 20, same mode | 975 | 11.0 | 3.0 | 6.0 | 5.0 | 0.140 / 0.283 / 0.167 / 0.221 | 0.594 / 0.292 / 0.196 |
| max, k 20, query mean | 975 | 7.0 | 3.0 | 6.0 | 5.0 | 0.153 / 0.283 / 0.167 / 0.221 | 0.636 / 0.319 / 0.229 |
| soft tau 0.05, k 20, query mean | 975 | 6.5 | 3.0 | 6.0 | 5.0 | 0.179 / 0.283 / 0.167 / 0.221 | 0.696 / 0.353 / 0.24 |

## The development folds

Each variant changes one or two things from `max, k 20, p 3`. w is fitted alone (every weight of the default set held) on
four folds and read on the fifth; gains are paired by molecule against the default set, with a 95 % bootstrap interval.
The last two columns are the joint fit (see "The fit" above).

| variant | w (all folds) | pooled, no reference | pooled, board-like | Enveda, no reference | Public NP never seen, no reference | joint fit (f·l scale, an scale, w) | joint, pooled no reference |
|---|---:|---|---|---|---|---|---|
| max, k 20, p 3 (base) | 0.38 | +0.0017 [-0.0007, +0.0044] | +0.0002 [-0.0019, +0.0023] | -0.0003 [-0.0021, +0.0010] | +0.0020 [-0.0009, +0.0051] | 0.41, 1.16, 0.24 | +0.0040 [-0.0009, +0.0092] |
| max, k 5 | 0.29 | +0.0021 [+0.0006, +0.0040] | +0.0006 [-0.0000, +0.0014] | +0.0011 [-0.0008, +0.0035] | +0.0022 [+0.0005, +0.0043] | 0.41, 1.18, 0.15 | +0.0037 [-0.0012, +0.0088] |
| max, k 50 | 0.23 | +0.0011 [-0.0008, +0.0032] | +0.0002 [-0.0014, +0.0017] | -0.0000 [-0.0013, +0.0009] | +0.0012 [-0.0010, +0.0036] | 0.41, 1.19, 0.04 | +0.0025 [-0.0024, +0.0075] |
| max, k 20, p 10 | 0.49 | +0.0020 [+0.0002, +0.0041] | +0.0015 [+0.0001, +0.0033] | -0.0003 [-0.0014, +0.0005] | +0.0025 [+0.0003, +0.0050] | 0.41, 1.17, 0.32 | +0.0039 [-0.0008, +0.0089] |
| max, k 20, p 30 | 0.64 | -0.0000 [-0.0005, +0.0005] | +0.0001 [-0.0002, +0.0005] | +0.0000 [+0.0000, +0.0000] | -0.0000 [-0.0006, +0.0006] | 0.41, 1.20, 0.46 | +0.0033 [-0.0014, +0.0083] |
| max, k 20, same mode | 0.39 | +0.0016 [-0.0010, +0.0043] | +0.0002 [-0.0019, +0.0021] | -0.0004 [-0.0022, +0.0008] | +0.0018 [-0.0012, +0.0050] | 0.41, 1.16, 0.25 | +0.0038 [-0.0011, +0.0088] |
| soft tau 0.02, k 20 | 0.34 | +0.0007 [-0.0015, +0.0031] | -0.0003 [-0.0022, +0.0017] | +0.0001 [-0.0004, +0.0005] | +0.0006 [-0.0020, +0.0034] | 0.41, 1.18, 0.19 | +0.0050 [+0.0001, +0.0101] |
| soft tau 0.05, k 20 | 0.76 | +0.0030 [+0.0003, +0.0061] | +0.0003 [-0.0018, +0.0025] | +0.0007 [-0.0008, +0.0023] | +0.0027 [-0.0002, +0.0061] | 0.42, 1.15, 0.51 | +0.0064 [+0.0010, +0.0117] |
| soft tau 0.1, k 20 | 1.07 | +0.0023 [-0.0008, +0.0053] | -0.0000 [-0.0024, +0.0021] | -0.0025 [-0.0092, +0.0014] | +0.0025 [-0.0006, +0.0058] | 0.43, 1.14, 0.72 | +0.0054 [+0.0003, +0.0104] |
| soft tau 0.05, k 5 | 0.55 | +0.0024 [-0.0003, +0.0055] | +0.0003 [-0.0018, +0.0025] | +0.0005 [-0.0010, +0.0020] | +0.0020 [-0.0008, +0.0049] | 0.41, 1.16, 0.37 | +0.0064 [+0.0012, +0.0117] |
| soft tau 0.05, k 50 | 0.74 | +0.0023 [-0.0007, +0.0054] | +0.0001 [-0.0020, +0.0022] | -0.0023 [-0.0092, +0.0019] | +0.0024 [-0.0004, +0.0058] | 0.42, 1.16, 0.44 | +0.0052 [+0.0001, +0.0102] |
| soft tau 0.05, k 20, same mode | 0.84 | +0.0032 [-0.0001, +0.0066] | +0.0007 [-0.0016, +0.0032] | -0.0024 [-0.0092, +0.0018] | +0.0036 [+0.0004, +0.0072] | 0.42, 1.14, 0.60 | +0.0061 [+0.0008, +0.0113] |
| max, k 50, theta 0.7 | 0.20 | +0.0004 [-0.0012, +0.0021] | -0.0002 [-0.0015, +0.0008] | -0.0004 [-0.0015, +0.0004] | +0.0006 [-0.0014, +0.0025] | 0.41, 1.19, 0.04 | +0.0033 [-0.0016, +0.0083] |
| max, k 50, theta 0.8 | 0.31 | +0.0002 [-0.0013, +0.0019] | -0.0002 [-0.0014, +0.0008] | -0.0006 [-0.0018, +0.0000] | +0.0004 [-0.0015, +0.0023] | 0.41, 1.18, 0.19 | +0.0029 [-0.0021, +0.0078] |
| soft tau 0.05, k 50, theta 0.8 | 0.45 | +0.0008 [-0.0013, +0.0032] | -0.0002 [-0.0021, +0.0017] | +0.0004 [-0.0004, +0.0015] | +0.0009 [-0.0017, +0.0036] | 0.41, 1.18, 0.32 | +0.0030 [-0.0018, +0.0080] |
| max, k 20, p 1 | 0.34 | +0.0008 [-0.0020, +0.0038] | -0.0007 [-0.0032, +0.0016] | -0.0034 [-0.0103, +0.0007] | +0.0015 [-0.0017, +0.0047] | 0.41, 1.17, 0.19 | +0.0026 [-0.0024, +0.0077] |
| soft tau 0.01, k 20 | 0.20 | +0.0004 [-0.0011, +0.0020] | -0.0003 [-0.0015, +0.0006] | +0.0002 [+0.0000, +0.0005] | +0.0003 [-0.0016, +0.0021] | 0.41, 1.19, 0.08 | +0.0034 [-0.0016, +0.0085] |
| soft tau 0.02, k 50 | 0.34 | +0.0007 [-0.0015, +0.0031] | -0.0003 [-0.0022, +0.0017] | +0.0001 [-0.0004, +0.0005] | +0.0006 [-0.0020, +0.0034] | 0.41, 1.18, 0.19 | +0.0050 [+0.0001, +0.0101] |
| soft tau 0.02, k 20, same mode | 0.35 | +0.0005 [-0.0016, +0.0029] | -0.0006 [-0.0025, +0.0013] | +0.0001 [-0.0004, +0.0005] | +0.0005 [-0.0021, +0.0033] | 0.41, 1.18, 0.21 | +0.0050 [+0.0001, +0.0099] |
| max, k 20, query mean | 0.22 | +0.0011 [-0.0007, +0.0031] | +0.0008 [-0.0009, +0.0026] | -0.0001 [-0.0013, +0.0008] | +0.0012 [-0.0009, +0.0036] | 0.41, 1.20, 0.01 | +0.0033 [-0.0018, +0.0081] |
| soft tau 0.05, k 20, query mean | 0.66 | +0.0029 [+0.0001, +0.0061] | +0.0007 [-0.0014, +0.0032] | +0.0032 [-0.0008, +0.0102] | +0.0022 [-0.0008, +0.0055] | 0.42, 1.17, 0.35 | +0.0042 [-0.0009, +0.0094] |

**The fragment terms' scale.** The joint fits all move f and l together to about 0.41 of the default set's and an to about
1.16 of it. That move alone, without the new term, reads +0.0029 [−0.0021, +0.0079] under no reference (+0.0012
[−0.0022, +0.0049] board-like): it is not the new term's gain, and it is not adopted here (the comparison sets of this
harness are the shortlisted rows among the final 100, not the fit's; the branch `exp-analogue-variants` varies the
existing term). Against that move, the chosen variant's joint fit adds +0.0035 [+0.0011, +0.0060] under no reference and
+0.0019 [+0.0004, +0.0038] board-like.

**w chosen by a search of MRR@25** (a sensitivity, not the fit) gives the chosen variant w = 1.5 to 6 by fold and +0.0014
[−0.0037, +0.0070] under no reference: a larger w than the likelihood's does not help.

**The library's size.** The same harness read on the way, at 36k, 64k and 72k embedded library molecules (the public
libraries' only), gave the same picture: gains of +0.002 to +0.003 under no reference, the term alone at a median place
of 7.5 to 8. The `enveda-180` molecules added last did not change it.

**The whole library, read afterwards** (after the external check, on the development folds only, choosing nothing; the
record [embedding_analogues_full_library.json](embedding_analogues_full_library.json)): with all 274,785 library molecules
embedded, the chosen variant's w is 0.7461 (0.7624 with 150,528) and its gain +0.0030 [+0.0004, +0.0061] under no
reference, as before; the other three variants read again move by 0.0002 or less. The weight of the named set holds
for the whole file.

**The choice**: `soft tau 0.05, k 20`, w = 0.7624 (the fit on every development fold; 0.67 to 0.93 by fold). Why: the
largest cross-fitted gain of w fitted alone whose interval lies above zero; the same-mode and query-mean variants differ
from it by less than the noise, and it is the simpler search; it was among the best at every library size read.

| molecules | n | no reference | board-like |
|---|---:|---|---|
| enveda_natural_products | 168 | +0.0007 [-0.0008, +0.0023] | -0.0005 [-0.0017, +0.0002] |
| timsbench_plant_standards | 17 | +0.0392 [+0.0000, +0.1176] | +0.0000 [+0.0000, +0.0000] |
| public_natural_products | 844 | +0.0027 [-0.0002, +0.0061] | +0.0005 [-0.0021, +0.0033] |
| pooled | 1029 | +0.0030 [+0.0003, +0.0061] | +0.0003 [-0.0018, +0.0025] |

## The guard: GNPS timsTOF stress

Read after the choice and before the external check, choosing nothing (the protocol's section of 13:40): the chosen
variant at w = 0.7624 on the molecules of GNPS timsTOF stress the ranker never saw, folds 0 to 4.

| GNPS timsTOF stress, never seen, folds 0 to 4 | n | no reference | board-like |
|---|---:|---|---|
| every | 2341 | +0.0008 [-0.0004, +0.0021] | +0.0010 [+0.0003, +0.0019] |
| annotated | 1841 | +0.0005 [-0.0008, +0.0018] | +0.0005 [-0.0000, +0.0012] |
| pubchem_only | 500 | +0.0022 [-0.0012, +0.0059] | +0.0028 [+0.0005, +0.0061] |

No warning: the PubChem-only answers do not lose (the structural-consensus term of the branch `exp-consensus-term` lost
there). The term rewards a candidate for resembling library molecules; it does not favour the annotated class.

## The external check (read once)

The chosen variant at w = 0.7624, board-like (the query's own twins hidden), paired by molecule against the default set
`ranker-glacier-fragments-analogues`. No other variant was read on the external check.

| stratum | n | default set | with the term | difference [95 %] | higher / lower |
|---|---:|---:|---:|---|---|
| casmi2022_transfer: key row: never seen, no reference spectrum left, annotated answer | 172 | 0.3784 | 0.3888 | +0.0104 [+0.0019, +0.0214] | 16 / 7 |
| casmi2022_transfer: PubChem-only answers of the same stratum | 201 | 0.2671 | 0.2684 | +0.0012 [-0.0001, +0.0033] | 15 / 4 |
| casmi2022_transfer: the whole stratum (never seen, no reference spectrum left) | 373 | 0.3184 | 0.3239 | +0.0054 [+0.0013, +0.0106] | 31 / 11 |
| casmi2022_transfer: whole dataset | 468 | 0.4132 | 0.4177 | +0.0045 [+0.0013, +0.0086] | 33 / 11 |
| casmi2017: whole dataset | 164 | 0.7082 | 0.7057 | -0.0025 [-0.0097, +0.0022] | 3 / 7 |

The board has moved by 0.26 to 0.57 of the key row's gain (the protocol), so the forecast is 0.412 to 0.415 against
0.409: a gain under the board's noise of 0.03, which one submission cannot show. CASMI
2017 moves by −0.0025 (3 molecules up, 7 down), within its noise.

## Cost on Kaggle

Not measured on Kaggle; estimated from this box.

- **Shipped:** the embeddings of the library, one spectrum per library molecule: 274,785 rows of 1,024 float16, 563 MB
  (308 MB for the 150,528 read here), with each row's competition key (S14, 3.8 MB) and polarity, as a Kaggle dataset.
  The query side needs nothing new: the stage already embeds the query spectra for the ranker's cosine.
- **Built offline, once:** the tower embeds about 4.4 spectra a second per core here under bfloat16; all 274,785 take
  about 2 hours on 8 cores (150,528 took 62 minutes on 7).
- **At run time, for about 400 molecules and 1,500 spectra:** measured in the stage on one core of this box with the
  150,528-row file: 21 s for CASMI 2022 transfer's 467 molecules (the search 10 s, the terms 10 s, most of it the
  candidates' fingerprints, which the analogue term also computes and the scorer does not yet share), 5 s for Enveda
  natural products' 171. With the whole library the search doubles. Estimated for the hidden test on the notebook's 4
  cores: about 15 to 25 s, plus about 3 s to read the 563 MB file.

## The scorer of the stage (made after the external check; the default set unchanged)

- **The scorer** `emb` (`pipeline/isomer_rank/embedding_term.py`; `scorers.embedding_analogues`), weight `e`: the search
  and the term above for the chosen variant (the soft weights, k = 20, tau = 0.05, any polarity), over the stage's
  shortlist, centred by the set's centring, hiding what the analogue term's hide file names (`--analogue-hide`, by
  observation key). It reads the query vectors the ranker's cosine already computed (or the dev cosine cache), the
  embeddings file (`--embedding-library DIR`) and the library molecules' fingerprints of the analogue term. Its value
  goes into the `analogue` column of `ranked/v4` (an·ana + e·emb): no contract change. One difference from the harness:
  K's mean over a formula is over the stage's whole shortlist of that formula, and an unreadable SMILES is left out of
  it (as `analogue_term.py` does).
- **The set** `ranker-glacier-fragments-analogues-embedding` (`weight_sets/`, written by `embedding_analogues.py
  weight-set` from the record, no number typed): the default set's every weight and constant as its file holds them,
  and e = 0.7624, `embedding_k` 20, `embedding_tau` 0.05, `embedding_eps` 0.05. The default set and its output are
  unchanged (the scorer is computed only for a set with e; the tests of `test_isomer_rank.py` pass, one GLACIER test
  flaky under the box's load and passing alone).
- **The embeddings file**: `scripts/reference_embeddings.py` (`plan`, `embed`, `merge`, then `library`: embeddings,
  keys and observation keys in `build/isomer_rank/embedding_library`). Not yet in `pipeline/isomer_rank/`, and not yet
  a Kaggle dataset: the notebook (`pipeline/deploy/kaggle_upload.py`) attaches no embeddings file, so the set does not
  run on Kaggle yet.
- **A unit test**: `pipeline/tests/test_embedding_term.py` (the search against a brute force with hidden rows, the term
  against a hand computation, the set, the library reader).
- **End to end** (`scripts/embedding_stage_check.py`): the stage run with the set on Enveda natural products, library
  off, with the reading's inputs and the 150,528-row embeddings file: every term of the default set equal to the
  reading's to the bit, and the answer's place equal to the harness's for all 166 molecules whose answer is placed
  (MRR@25 0.7690 in both). e·emb differs from the harness's by a constant per formula (median 0.0013): the fuller
  shortlist's mean. The same check on CASMI 2022 transfer (a check of the implementation with the
  chosen variant and weight, choosing nothing): the default set's terms equal to the bit, the answer's place equal for 385
  of 387 molecules, MRR@25 with the library off 0.4062 in both.

The whole library was embedded after the readings (274,785 rows; 124,257 more in 52 minutes on 7 processes), and the
stage's file of it is `build/isomer_rank/embedding_library` of this checkout (546 MiB). What is left: move the builder
into `pipeline/isomer_rank/`, copy the file to the main checkout's `build/isomer_rank/embedding_library` (the
integrator), ship it as a Kaggle dataset and attach it in the notebook for a set with e.

## Reproduce

    .venv/bin/python -I pipeline/results/isomer_rank/scripts/reference_embeddings.py plan
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/reference_embeddings.py embed --worker I --workers 7   # I = 0 .. 6, at once
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/reference_embeddings.py merge --chunks 147   # the 150,528 rows read here
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/embedding_analogues.py neighbours --datasets enveda_natural_products timsbench_plant_standards public_natural_products
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/embedding_analogues.py development
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/embedding_analogues.py choose --variant LABEL --why TEXT
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/embedding_analogues.py neighbours --datasets gnps_timstof_stress casmi2022_transfer casmi2017
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/embedding_analogues.py stress
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/embedding_analogues.py external
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/embedding_analogues.py tables
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/embedding_analogues.py weight-set
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/reference_embeddings.py library --out build/isomer_rank/embedding_library_150k
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/embedding_stage_check.py enveda_natural_products --library build/isomer_rank/embedding_library_150k
    .venv/bin/python -I pipeline/isomer_rank/stage.py --weights ranker-glacier-fragments-analogues-embedding --embedding-library DIR ...   # the stage

The record: [embedding_analogues.json](embedding_analogues.json). The embeddings and the neighbours are in this
checkout's `build/isomer_rank/reference_embeddings/` and `build/isomer_rank/embedding_analogues/`.
