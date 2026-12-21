# Ranking the known isomers and writing the submission (design, 10 November 2026)

The last stage of the new pipeline: the isomer stage hands on every known structure of a molecule's 20 best formulas,
and this stage orders them, keeps 25 and writes the submission.

> **Since 12 November 2026** the isomer stage hands on by its cut by share, not a fixed 20 formulas
> ([`pipeline/formula_to_isomer`](../formula_to_isomer/README.md)), and this stage's weights were fitted again on those
> lists: tier 0 a = 3.891, λ = 0.0999; tier 1 a = 2.4293, λ = 0.018, b = 24.4764. The stage's design is unchanged. The
> figures in the notes below and in the rest of this document are the fixed cut's, as measured on their dates.

    spectra -> formulas -> top 20 formulas -> known isomers -> [rank, cut to 25, write submission.csv]

> **Built, 10 November 2026: tier 0.** [`pipeline/isomer_rank/`](../isomer_rank/README.md) is "The recommendation"
> with `b` = 0, sections 3, 4, 6 and 7, and steps 1, 2 and 4 of section 8 for tier 0 (no checkpoint, no contrastive
> cosine, no boosted ranker; nothing submitted). The reference file holds the cleaned table's 2,235,970 spectra under
> 274,785 keys; the table's own `molecule_key` equals the index's competition key on all its 278,299 distinct SMILES.
> `a` = 3.645 and `λ` = 0.093 at `q` = 1/3, fitted on tier 2 and the GNPS uploads in a database (3,772 molecules); `a`
> moves 3.47 to 4.03 between five cross-fitting folds. Measured
> ([results/isomer_rank/recall.md](../results/isomer_rank/recall.md)), MRR@25 on the test-like slice: library off
> 0.749 [0.697, 0.801]; no public spectrum 0.635 [0.583, 0.687]; with public spectra 0.847 [0.805, 0.885], first for
> 77.7 %. On tier 2: 0.415, 0.390, 0.798. **Bars A and B of section 8 do not hold**: the rule's cost without a public
> spectrum is 0.114 [0.082, 0.146] on the test-like slice (bar: 0.05), because 59 of its 188 molecules have a wrong
> candidate at a mean cosine of 0.7 or more; with public spectra it reads 0.847 and 77.7 % (bar: 0.90 and 85 %). The
> cut-off was not re-tuned. Neither the port nor the dev hiding is the cause
> ([library_diagnosis.json](../results/isomer_rank/library_diagnosis.json)): hiding as the legacy conditions did reads
> the same; the 59 are isomers of the answer's formula with public spectra, none another dev molecule; bar A's 0.927
> was the legacy anchor that orders every hit by its best cosine, which reads 0.925 on these candidates against this
> note's rule (mean cosine at 0.7) 0.847; bar B's 0.047 was a cost against a weaker legacy order. The query spectra are
> cleaned by the pipeline's first step ([`pipeline/spectra`](../spectra/README.md)) and every stage reads them, the
> user's decision of the same day. The whole submission runs in 11.4 s locally on the public test file (a shared box).
> What differs from this note is listed in the package's README. The rest of this note is as written before the build.

> **Built, 11 November 2026: tier 1, not the default.** After tier 0 read 0.188 on the public board (predicted 0.262),
> the archived `final30` ranker was ported into [`pipeline/isomer_rank/`](../isomer_rank/README.md) for inference
> (decision 6): the model, the DreaMS layers (MIT notice kept), the featuriser and the fingerprint copied, the
> checkpoint copied to `build/isomer_rank/ranker/` and read weights-only (SHA-256 `00120a54…21b1`). The port is the
> archive's bit for bit on embeddings and per-pair cosines (tests). `score = prior + a·formula_llr + b·cosine`, the
> cosine raw and adduct-weighted with the archive's table; the library rule unchanged. Fitted on tier 2 and the GNPS
> uploads in a database at `q` = 1/3: **a = 1.592, λ = 0.0119, b = 24.43** (b 24.23 to 24.71 over the five folds; λ falls
> from tier 0's 0.093). Measured ([results/isomer_rank/tier1.md](../results/isomer_rank/tier1.md)), tier 0 → tier 1,
> library off: tier 2 0.415 → 0.551, +0.136 [+0.120, +0.152]; the PubChem-only GNPS uploads 0.006 → 0.192; the
> test-like slice 0.749 → 0.572, −0.177 [−0.244, −0.109]. **Bars**: C holds (+0.319 [+0.297, +0.342] on tier 2's answers
> with fewer than 10 PubMed records, +0.328 [+0.256, +0.396] on the annotated GNPS uploads'); **D does not** (−0.177
> against a floor of −0.03); E holds (0.192; the annotated answers read 0.025 higher at 1/3 than at 0.15, so no cost);
> F holds (+0.096 [+0.061, +0.135] over formula order on the test-like slice); G holds (19.3 min projected at Kaggle's
> speed from the test-like slice, as the bar reads; the public test file hands on 1.7 times as many distinct candidates
> as that projection, and at the same rates would take 27.4 to 30.7 min with 1,500 spectra and the other stages). The mean-embedding control keeps none of C's gain (−0.145 and −0.170 with tier 1's weights, −0.043 and
> −0.026 fitted for itself): the gain reads the spectrum. Tier 1 helps undocumented answers and costs documented ones
> (tier 2, 100+ PubMed records: 0.838 → 0.666), which is where the test-like slice's answers are. By the shipping rule
> (C and D, and less than half of C's gain surviving the control) **tier 0 stays the default**; tier 1 runs with
> `--tier 1`, and the Kaggle notebook can carry it (a fourth dataset with the checkpoint and RDKit wheels; dry-run
> locally on 4 CPUs in 443 s, not uploaded). Nothing was re-tuned. Different from this note: the dev cosines came from
> the copied code and a cache, not a checkout of `c7c1be7`; candidates are fingerprinted from the index's SMILES (the
> archive's prediction form) rather than the training positives' library drawing, which differs for 1 to 1.5 % of
> library keys and would act as a library flag (`structure_form.json`); the weighted mean adds spectra in order (within
> one float32 step of the archive's); the blind control is read with tier 1's weights and fitted for itself; bar E's
> second half is read as a cost. Not done: the boosted ranker (step 5, bar H).
>
> **Submitted, 11 November 2026: tier 1 scored 0.264 on the public board, tier 0 0.188.** On the user's authorization
> the notebook ran with `--tier 1` (version 4; 24 minutes on the public test file on Kaggle). The prediction committed
> before it was 0.27, range 0.23 to 0.33
> ([board_prediction_tier1.json](../results/isomer_rank/board_prediction_tier1.json)). The board sides with the
> poorly documented dev sets over the test-like slice, so bar D, which kept tier 1 from being the default, protects a
> set the hidden test does not resemble; which tier is the default is the user's to decide.

This is a design note, not policy, and nothing here is built, trained or submitted. It settles what a candidate is
scored with, how the scores are combined, where library search sits, what is done about the PubChem-only isomers that
crowd every formula, what needs training, how a result is read, and what is written.

Every figure is marked with its source: **(measured)** is measured for this note on the dev tiers, with the records
and scripts in [pipeline/results/isomer_rank](../results/isomer_rank/README.md); **(legacy: path)** is read in a
record of the archived pipeline, paths relative to `legacy-pipeline/`; **(literature)** is published and cited.
"Evidence and provenance" at the end says which legacy records I opened and which a reader extracted. Tier 1 is read
without its held-out slice throughout. MRR is MRR@25 over every molecule of the set, a lost answer counted as a miss.

**Revised the same day after the user's review.** Six things changed. The verdict on trees is no longer "no": the
archive holds a direct test of a linear mix of spectral evidence and prior, which I had not read, and it lost to the
trees (section 2). The class share `q` is no longer a forecast of the test: the user set it at one third, two thirds
of the prior to the annotated candidates, to be tuned later if a reading asks for it (section 4). The
blanket "0.03 of board noise" is gone; a board difference gets its own standard error (section 6). The cosine is
weighted by adduct, and the stages are read by ion mode and adduct ("Negative mode and the other adducts"). The
later additions (an analogue score, a fragment scorer, simulated spectra) are listed with what each was worth and in
no fixed order (section 1). And a section says what carries over to a molecule in no database ("Molecules in no
database").

## Decisions for the user

| | question | recommendation | does the evidence decide it? |
|---|---|---|---|
| 1 | how the scores are combined | one score over all of a molecule's candidates, sorted once; linear to begin with, and a boosted ranker on the same columns read beside it in the first experiment | over formula order, yes: +0.180 [+0.132, +0.231] on the same information (measured). Linear against trees, **no**: the archive's one direct test favours trees (section 2) |
| 2 | what the first build scores with | tier 0: the formula stage's score, a class prior, the literature counts, and library hits first. Tier 1 adds the contrastive cosine, weighted by adduct | tier 0 yes (measured); tier 1 on legacy evidence, to be confirmed or refuted by the first experiment |
| 3 | where library search lives | inside this stage, as a score on the candidates that have reference spectra; a candidate matched at a mean cosine of 0.7 or more goes first | yes: the legacy rule and its cut-off; searching outside the 20 formulas could add at most 3 of 188 test-like molecules |
| 4 | the share of the prior given to PubChem-only candidates (`q`) | **decided by the user, 10 November 2026: one third**, so two thirds to the annotated candidates; it may be tuned later | decided (section 4). The tables here were computed at 0.30 and move by at most 0.016 between 0.30 and 0.50 |
| 5 | the documentation mix the weights are fitted to and the readings re-weighted to | COCONUT's structures without a library spectrum, shown beside the reading as measured | **no** (open question 2); a tier-0 submission would measure it |
| 6 | whether the archived `final30` checkpoint serves first, and how it enters `pipeline/` | for the experiment: run from a checkout of `c7c1be7` into a score file. Into `pipeline/` only if the experiment passes: four modules copied, the checkpoint read by path | **approved by the user, 10 November 2026**: the legacy ranker's code may be copied into `pipeline/`; the work follows the tier-0 submission. Torch and an RDKit wheel in the Kaggle notebook come with it |
| 7 | retraining the contrastive ranker | not now; only if the experiment's bar for PubChem-only answers fails. About one A100-hour a run on Modal | **needs approval** when it comes |
| 8 | a Kaggle submission of tier 0 | recommended once, as a measurement of how documented the test's answers are | **needs authorization** |
| 9 | molecules the isomer stage hands nothing on for | the fallback guess | yes: 0 of the 188 test-like molecules (the isomer stage's record) |
| 10 | names | the package `pipeline/isomer_rank/`, the contract `ranked/v1` | a proposal |

## The recommendation

**One score per candidate, one sort per molecule, library hits first.**

    score(c) = log prior(c) + a × llr(formula of c) + b × cosine(the molecule's spectra, c)

    log prior(c) = log( share of c's class ÷ the molecule's candidates of that class ) + λ × pop(c)

- **The formula term** is the formula stage's `formula_llr`, already on every row of `candidates/v1`.
- **The class** is *annotated* (any of the index's source flags other than `in_library`: COCONUT, a PubChem organism
  or pathway link, PubChemLite, ChEBI, NORMAN, a metabolite-database identifier) or *PubChem-only*. The PubChem-only
  class holds a share `q` of the prior and the annotated class 1 − `q`, each divided equally among the molecule's
  candidates of the class. `q` is one third, the user's choice: two thirds of the prior goes to the annotated
  candidates. It is set, not fitted, and may be tuned later (section 4).
- **`pop`** is log1p(`pmid_count`) + log1p(`patent_count`), the legacy pipeline's documentation prior
  (legacy: `docs/merges/merge_prior.md`).
- **The cosine** is the contrastive spectrum-structure score, an adduct-weighted mean over the molecule's spectra
  ("Negative mode and the other adducts"). Tier 0 has no such term (`b` = 0).
- **Library hits**: a candidate whose own reference spectra match the query's at a mean cosine of 0.7 or more is
  placed above everything else, in cosine order.
- **Fitted**: three numbers, `a`, `b` and `λ`, by conditional logistic regression (a softmax over each molecule's
  candidates) on dev molecules weighted to the assumed documentation mix. Nothing else is fitted, and nothing is
  fitted on a flag of the dev answers.

Seven readings carry it.

1. **The stage is the whole score today.** The first 25 candidates in the index's order read MRR 0.011
   [0.005, 0.018] on the test-like slice (measured); the public board gave that submission 0.010
   ([deploy](../deploy/README.md)). The answer is among the candidates for 98.4 % of the slice and a perfect order
   within its formula would read 0.815 to 0.868 (measured).
2. **The index's own columns already rank, with no spectrum.** The recommended score with `b` = 0 reads MRR 0.737
   [0.686, 0.788] on the test-like slice: the answer first for 61.7 %, within 5 for 89.4 %, within 25 for 95.7 %
   (measured). That is the cheap baseline, and it is a complete submission.
3. **Most of that is how well documented the dev answers are.** The test-like answers have a median 505 PubMed
   records; of COCONUT's structures without a library spectrum 78.9 % have none (measured). On tier 2 the same score
   reads 0.147 for answers with no PubMed record and 0.862 for answers with 100 or more, and 0.170 once the tier is
   re-weighted to COCONUT's mix (measured). The legacy pipeline's prior was worth +0.043 on its benchmark and +0.010
   on the board (legacy: `results/merge/README.md`; `results/kaggle/submissions.csv`, 0.243 → 0.253). **Every
   spectral component is therefore read against this baseline, by the answer's documentation, and not against a
   random order.**
4. **One score over all 20 formulas beats formula order.** On the same information the recommended score reads
   +0.180 [+0.132, +0.231] above "the formula's rank, then annotation and counts within the formula" on the test-like
   slice, +0.184 on the annotated GNPS uploads and +0.156 on tier 2 (measured). The answer's formula is first for
   151 of the 188 test-like molecules and second for 18; a strict order gives those 18 nothing whenever the first
   formula has 25 isomers, which it does for 90.4 % of the slice (measured).
5. **Weights fitted on the dev answers' flags measure how the tier was built.** Fitted freely, the annotation flag
   gets a weight of 9.64 on tier 2, whose molecules are all in COCONUT by construction, and 3.68 on tier 1
   (measured). The legacy pipeline's source flags as tree features cost −0.055 [−0.068, −0.042] of expected board
   score for the same reason (legacy: `results/rankers/poolprior/verdict.json`). Hence a class share that is fixed,
   not fitted.
6. **A PubChem-only answer gets nothing without a spectrum, and too little with an unpenalised one.** Every
   spectrum-blind order reads 0.003 to 0.043 on the 242 GNPS uploads that are in PubChem only, where a perfect order
   within the formula would read 0.348 to 0.480 (measured). The legacy contrastive ranker separates same-formula
   isomers (within-formula AUC 0.92; legacy: `results/rankers/adductfit/stage1.json`), but fell from MRR 0.587 to
   0.218 on annotated answers when all of PubChem entered its window unpenalised, and held 0.586 with a penalty on
   PubChem-only candidates (legacy: `results/merge/tierb/experiments.json`). The class prior is that penalty, sized
   by the field instead of by hand.
7. **A library hit should not be re-ranked.** On the Enveda NP examples with their other reference spectra visible,
   ordering by the library cosine alone reads 0.952 [0.924, 0.977], and the legacy trees, free to re-order the hits,
   read 0.877 (legacy: `results/gap2/npanatomy/README.md`).

**What is left out until a measurement puts it in:** an analogue score, a fragment scorer, simulated spectra, slot
quotas, a second candidate source. Each is in "The components" with its evidence and cost. **What is not settled is
the combiner.** The score is linear to begin with because it has four terms; the archive says that trees applied the
prior better than any single weight did, so the first experiment reads a boosted ranker on the same columns beside it
(section 2).

### What the stage is

| | |
|---|---|
| input | the isomer stage's directory (`candidates/v1`: per molecule the known isomers of its 20 formulas, each with its formula's rank and score, its source flags and literature counts) and the spectra file |
| files read by path | built once, offline, like the isomer index: the reference spectra filed by competition key and adduct (from `build/clean/combined.parquet`); in tier 1 the contrastive checkpoint |
| per candidate | the linear score above; the library cosine when the candidate has reference spectra under one of the query's adducts |
| per molecule | one sort; candidates matched in the library at 0.7 or more first, then the rest by score; the first 25 are the guesses |
| output | `ranked/v1`: the ranked candidates with the score and its terms, one row per molecule with its status and counts, `record.json`; `pipeline/submission.py` writes `submission.csv` from it |
| not in this stage | a window or a filter by source (the class prior prices the source instead); any candidate the isomer stage did not hand on; generated structures; trees; a quota of places per formula |

### The tiers

Run times are for the hidden test at Kaggle's speed: about 400 molecules and 1,500 spectra, 4 vCPUs, and a mean
5,676 candidates per molecule (2.27 million in all; median 3,828, 90th percentile 15,822; measured on the test-like
slice). Each tier is a valid submission. Gains marked "legacy" were measured as features of the legacy trees on
mass-window lists, so they are expectations here, not measurements.

| tier | adds | needs in the notebook | run time | what it reads or is expected to add |
|---|---|---|---|---|
| **0** | the class prior, `pop`, the formula score; library hits first | what the pipeline uses now (numpy, pandas, pyarrow, numba); the reference spectra, about 1.3 GB | the sort: seconds. Library: 8-29 s to copy, 13-34 s to load, 15-16 s to score. With the three stages (82 s today), **about 3 minutes** | spectrum-blind part: MRR 0.737 on the test-like slice as measured, 0.170 (tier 2) to 0.243 (annotated GNPS uploads) re-weighted to COCONUT's mix (measured). Library hits on the Enveda NP examples read with their reference spectra: 0.93 (legacy) |
| **1** | the contrastive cosine of every candidate | torch (in Kaggle's image), an RDKit wheel, the 425 MB checkpoint | spectra: 0.16-0.20 s each, 4-5 min. Candidates: 0.36-0.40 ms each (fingerprint, then encoder), 14-15 min. **About 20 minutes**; 42-47 if every molecule had the 90th percentile's candidates | legacy: +0.129 on the board over a random order of the same candidates (0.233 against 0.104). Over tier 0 it is not known: the first experiment |
| later | the analogue score: Tanimoto of the candidate to the structures of the library spectra that resemble the query | RDKit; the library molecules' fingerprints, 18.5 MB | **2 to 3 minutes** (133-169 s in the legacy kernels) | legacy, as tree features: board 0.280 → 0.320; without it the test-like board falls 0.024 [0.007, 0.042], the most of any family |
| later | a bond-cut fragment score for the first 300 by tier 1 | RDKit | 1.0 ms a candidate plus 0.7 ms to fragment it: **about 4 minutes** at 300 a molecule, 65 for every candidate | legacy, as tree features: board 0.280 → 0.325; dev class 2 +0.017 [+0.013, +0.023]; without it, beside the others, 0.003 [−0.002, 0.008] |
| later | GLACIER simulated spectra for the first 40 to 100 same-formula candidates | ms-pred and its checkpoint; [M+H]+ and [M+Na]+ only | 108-132 ms a simulation: **68-82 minutes** at 94 a molecule; the answer's whole formula, 11 hours | legacy: board 0.325 → 0.342; without it the expected board falls 0.023 [0.014, 0.032] and the test-like one 0.011 [−0.002, 0.024] |

Tiers 0 and 1 are the build. The three additions below them are in no fixed order; all five together are under two
hours of the nine. The costs are from the legacy Kaggle runs on 4 CPUs
(legacy: `results/kaggle/README.md`, the rows of v4, v8, v11, v15, v16 and v17; `results/kaggle/v16/timing.json`; the
"without it" figures are `results/gap/ablate/README.md`, the champion's trees refitted without the family); no legacy
kernel ran on a GPU, so nothing here says what a GPU would save. Tier 1's cost is its PubChem-only candidates
(1.6 % of the test-like slice's candidates are annotated; measured): scored for the annotated candidates alone it
takes the spectra's 4-5 minutes and seconds more.

## What the index says without a spectrum (measured)

Each dev molecule's candidates were ordered by columns of `candidates/v1` alone
(`pipeline/results/isomer_rank/prior_baseline.json`; the script takes 4 minutes for both tiers). No order reads
`in_library`: every dev answer is a library molecule, and a test molecule without a public spectrum is not.

| order | tier 1, test-like (188) | GNPS uploads, annotated (706) | GNPS uploads, PubChem only (242) | tier 2 (3,172) |
|---|---:|---:|---:|---:|
| the formula's rank, then the key: today's submission | 0.011 | 0.007 | 0.007 | 0.016 |
| the formula's rank, then annotated first | 0.107 | 0.081 | 0.005 | 0.105 |
| the formula's rank, then annotated first, then the counts | 0.557 | 0.339 | 0.020 | 0.268 |
| annotated first, then `pop`, over all 20 formulas | 0.739 | 0.594 | 0.010 | 0.391 |
| one linear score, four weights fitted freely on the other tier | 0.765 | 0.582 | 0.007 | 0.418 |
| **the recommended score with `b` = 0** (computed at `q` = 0.30) | **0.737** | **0.523** | **0.006** | **0.423** |
| a perfect order within the formula, formulas in strict order | 0.815 | 0.519 | 0.348 | 0.614 |
| a perfect order within the formula, one candidate per formula in turn | 0.868 | 0.607 | 0.480 | 0.696 |

The recommended score by how documented the answer is, over the molecules whose answer is among the candidates:

| PubMed records of the answer | COCONUT's structures without a library spectrum | test-like: molecules | MRR | annotated GNPS: molecules | MRR | tier 2: molecules | MRR | hit@25 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 78.9 % | 6 | 0.167 | 71 | 0.223 | 651 | 0.147 | 57.6 % |
| 1 to 9 | 19.8 % | 17 | 0.363 | 111 | 0.439 | 955 | 0.304 | 83.7 % |
| 10 to 99 | 1.1 % | 37 | 0.601 | 199 | 0.585 | 608 | 0.569 | 97.7 % |
| 100 or more | 0.2 % | 125 | 0.874 | 252 | 0.747 | 709 | 0.862 | 100 % |
| **re-weighted to COCONUT's mix** | | 9 effective | (0.209) | 110 effective | 0.243 | 1,003 effective | 0.170 | 58.3 % |

- **The counts do the ranking.** Annotation alone leaves the answer among a median 78 annotated candidates
  (test-like; measured) and reads 0.107; the counts add +0.450 [+0.393, +0.509] on the test-like slice.
- **The baseline's value falls with the answer's documentation, and it still finds the answer.** Re-weighted, tier 2
  reads 0.170 with the answer first for 7.8 % and within 25 for 58.3 %: the undocumented answer is in the list and low
  in it. Moving it up is the spectral score's job.
- **The test-like slice cannot say what an undocumented answer gets**: it has 6 of them. Tier 2 and the annotated GNPS
  uploads can, and they are the sets to read a spectral component on.
- **The share `q` hardly matters without a spectrum**: 0.729, 0.737 and 0.748 on the test-like slice at `q` = 0.15,
  0.30 and 0.50; at 0.50 the other three sets read 0.539, 0.011 and 0.423. The tables here were computed at 0.30;
  `q` is now one third. It is the weight a spectral score works against, so its effect is read in the
  first experiment.
- **`patent_count` is not a patent count for most entries.** It is PubChemLite's and is zero for every entry outside
  PubChemLite (0 of 90.5 M; `documentation_mix.json`). `pmid_count` alone in place of the summed counts reads 0.615
  against 0.557 on the test-like slice, 0.285 against 0.268 on tier 2 and 0.332 against 0.339 on the annotated GNPS
  uploads, all in formula order (measured). The form of the count is not settled (open question 4).

## 1. The components

For each signal: its evidence on same-formula isomers, its cost at Kaggle's speed, and whether it is in.

| signal | evidence | cost | verdict |
|---|---|---|---|
| **the formula stage's score** | Constant within a formula; it orders the formulas. The answer's formula is first for 151 of the 188 test-like molecules, second for 18, third to twentieth for 16, not handed on for 3 (measured). As columns of the legacy trees: −0.0016 [−0.0065, +0.0028] (legacy: `results/rankers/formula/verdict_p.json`) | none: on the row | **keep**, as `a` × llr |
| **annotation and literature counts** | With no spectrum, an answer that is among the candidates is first among its own formula's isomers for 60.5 % of the test-like slice and 36.0 % of tier 2, against a median 892 and 972 rivals (measured). Legacy, annotated windows of the Enveda NP examples with their spectra hidden: prior alone 0.741 (its ties broken by the ranker), ranker alone 0.519, both 0.857 (legacy: `results/merge/prior.json`); on the board +0.010 | none | **keep** (tier 0), the class shares assumed |
| **library search** | Not an isomer signal: it names the structure when a reference spectrum exists. Enveda NP examples with their other references visible: MRR 0.927, first for 88.2 % (245 molecules; legacy: `results/benchmark/cosine_library_t1_class1.scores.json`). With no reference of the answer, 363 of 2,634 tier-1 molecules still have a hit at 0.7 or more, which costs 0.017 [0.014, 0.021] there and 0.047 on the NP examples (legacy: `results/merge/features_counts.json`, `results/merge/README.md`) | about a minute a run | **keep** (tier 0) |
| **contrastive cosine** (`final30`) | Within-formula AUC 0.92 [0.916, 0.928] (tier 2, 3,017 molecules; legacy: `results/rankers/adductfit/stage1.json`). Within-formula MRR 0.65 for annotated dev answers (869), 0.59 on tier 2 (3,063), 0.28 for PubChem-only answers under the legacy penalty (209) (legacy: `results/rankers/frag3/report_top300_dev.json`). Alone on the Enveda NP examples: 0.516 in annotated windows, 0.270 with all of PubChem (legacy: `results/merge/tierb/experiments.json`) | about 2 s at the median molecule, 6-7 s at the 90th percentile | **keep** (tier 1) if the first experiment passes |
| **analogue score** | Library spectra that resemble the query under a mass shift point to its structural relatives; a candidate is scored by its Tanimoto similarity, on Morgan radius-2 bit vectors of 2,048 bits, to the structures of the best such spectra (legacy: `predict/scorers/analogue.py`). Not an isomer reading on record, but the family the molecules without references depend on most: without it their PubChem-only lists lose 0.10 [0.06, 0.16], and it holds 60 % of the gain of the legacy trees fitted on spectral columns alone (legacy: `results/gap/ablate/README.md`, `results/rankers/gate/README.md`). Board 0.280 → 0.320 added alone | 133-169 s a run | **defer** |
| **fragment scorer** (frag2) | AUC 0.76-0.79. Within-formula MRR 0.30 for annotated answers against the contrastive score's 0.65, but 0.48 against 0.28 for PubChem-only answers, where it carries no penalty (legacy: `results/rankers/frag3/report_top300_dev.json`, the column of its successor frag3; frag2's own record reads 0.40 against 0.68 and 0.55 against 0.32, `results/rankers/frag2/report.json`). Board 0.280 → 0.325 added alone; beside the other families its removal costs 0.003 | 1.7 ms a candidate | **defer**; a fallback if the checkpoint fails, since it needs no model and is adduct-aware by rule |
| **GLACIER simulated spectra** | AUC 0.77 on clean tier-2 molecules, 0.89 on the NP examples (leaky); trained on [M+H]+ and [M+Na]+ only, 0.70 in negative mode by a shifted simulation, 0.57 for [M+K]+ (legacy: `results/rankers/glacier2/`). Board 0.325 → 0.342; its removal costs the dev board the most of any family, 0.023 | 108-132 ms a simulation | **defer**, scoped to the first 40-100 |
| ICEBERG; ISDB | ICEBERG 0.85-0.91, correlated 0.92 with GLACIER, −0.0009 [−0.0072, +0.0052] stacked. ISDB 0.78-0.82 on the 13 % of annotated structures it covers, +0.0021 [−0.0024, +0.0070]; it does predict [M−H]− (legacy: `results/rankers/iceberg/`, `isdb/`) | 43 ms on a laptop; a lookup | **drop**: neither was adopted, and precomputing does not change that |
| structure prior (NP-likeness and 21 more) | Alone within a formula: MRR 0.17-0.20. Stacked +0.0089 [+0.0035, +0.0146]; +0.031 on CASMI 2022's 392 new molecules, +0.048 on its 182 in PubChem only (legacy: `results/rankers/poolprior/`) | 0.2 ms a structure | **defer**: the one cheap signal aimed at PubChem-only answers |
| closed by the [re-audit](data_catalog_reaudit.md) | the adduct rule (AUC 0.55), bond energies, MIST, COCONUT's annotations, substance counts, source flags as tree features | | **drop** |

- **Start from the fewest**: tier 0 has three signals and no model. Tier 1 adds one model. Nothing else is in the
  first build.
- **What each later addition was worth in the legacy stack**, three ways. On the board, each added alone to the same
  trees: the fragment scorer +0.045, the analogue score +0.040; GLACIER +0.017 on top of the fragment scorer
  (legacy: `results/kaggle/submissions.csv`). Removed from the champion,
  on the dev board estimate: GLACIER −0.023, the analogue score −0.013, the fragment columns −0.003; on the molecules
  without references, the analogue score −0.024, the other two −0.011 each (legacy:
  `results/gap/ablate/README.md`). In trees given spectral columns only: the analogue score 60 % of the gain, GLACIER
  14 %, the fragment scorer 11 % (legacy: `results/rankers/gate/README.md`). The analogue score is cheap, reads every
  adduct within a polarity, and is the one the molecules without references lean on. GLACIER is worth more on the
  dev estimate and costs thirty times the run time, on two of the ten adducts.
- **Name the fingerprint with every similarity.** The legacy analogue score is Tanimoto on Morgan radius-2 bits; a
  Tanimoto of 0.43 on that fingerprint already marks two closely related molecules, where the same pair reads 0.79
  on RDKit's path fingerprint (literature: Landrum, [RDKit blog](https://greglandrum.github.io/rdkit-blog/posts/2025-07-17-naming-similarity-metrics.html), 17 July 2025).
  One of the legacy columns counts analogues at 0.5 or more, a strict bar on that fingerprint. Untested, and cheap to
  add once the score exists: the same Tanimoto on a path or atom-pair fingerprint, on counts instead of bits, and the
  difference between two of them, which separates "same skeleton, another decoration" from "same groups, another
  skeleton" and is not something trees build from the two columns by themselves.
- **The contrastive cosine is weighted by adduct**, not averaged plainly: "Negative mode and the other adducts".
- **Public notebooks warn about the weight `b`.** Letting a neural spectrum-structure model decide first place cost
  one public pipeline 0.472 → 0.448 → 0.359 as its weight went from 0.25 to 0.5 to 1.0
  (legacy: `docs/handoff/rankers_review_handoff.md`). `b` is fitted here; its fit is read at half and double its
  value before it is trusted.

## 2. How they are combined

Three options were on the table. The first is settled by measurement. Between the second and the third the archive
favours the third, and the note as first written did not say so.

| option | what is fitted | reading | verdict |
|---|---|---|---|
| formula order, then one score within the formula | nothing across formulas | 0.557 against the recommended 0.737 on the test-like slice with the same columns; its ceiling with a perfect score within the formula is 0.815 against 0.868 (measured) | **no** |
| **one linear score over all the candidates** | `a`, `b`, `λ`; the class shares fixed | 0.737 (0.423 on tier 2) with `b` = 0; 0.027 below the free four-weight fit on the test-like slice and 0.005 above it on tier 2 (measured) | **the first build, and the first-stage order of anything later** |
| a boosted ranker over the same columns | hundreds of trees | See below: in the archive's one direct test, trees beat every single weight on the prior | **read beside the linear score in the first experiment; expected once the spectral signals are several** |

**What the archive says about linear against trees.** Three records, the second of which I had not read when this
note was first written:

- **Trees over nearly the same signals gained.** The legacy linear order (the ranker's z-score plus 0.15 × `pop`)
  scored 0.253 on the board; trees over that order's columns and a fragmentation feature scored 0.280, and read
  +0.051 [+0.044, +0.058] on tier-1 molecules without spectra at a cost of 0.011 [0.005, 0.017] on those with
  (legacy: `results/kaggle/submissions.csv`, `results/merge/reranker.json`).
- **The archive tested this note's combiner family, and it lost.** "Spectral trees with no prior column, plus β times
  a fixed prior" was fitted and read at every β (legacy: `results/rankers/gate/README.md`, "Fix 2"). The prior traded
  annotated answers against PubChem-only ones along a curve: at β = 0.3, 0.810 and 0.488; at β = 1, 0.852 and 0.106.
  The trees of the day held 0.847 and 0.605 at once. No β reached both; at its rule's β the linear mix read −0.029
  [−0.039, −0.019] on the dev board estimate and −0.045 [−0.064, −0.025] on CASMI 2022's 392 new molecules, a set
  neither model was fitted on. The page's own reading: the trees "already apply the prior conditionally, better than
  any single beta of this family".
- **The same record shows what the trees were leaning on.** Its fitted prior gave the PubChem-only flag a weight of
  −8.07, "large and loosely fixed" because tier 2's answers are nearly all annotated; the free fit here gives 9.64 for
  the same reason (measured). The trees that won were trained with lists whose answers had been recast as
  PubChem-only rows, at a fifth of the weight, which is a class share chosen by hand, inside the training set.

What follows from the three:

- **The linear score is built first whatever the combiner becomes.** A learned ranker needs a first-stage order to
  scope the expensive scorers and to stand on: the candidate's position in the linear first stage held 48 to 57 % of
  the legacy trees' gain (legacy: `results/gap/final/fit.json`, `results/rankers/gate/README.md`). It is also the
  yardstick every added signal is read against, and with four terms there is little for trees to combine.
- **It is not claimed to beat the legacy champion's 0.420 or the public notebooks' 0.487**, which used 92 and 160
  columns. The claim is narrower: it is the right base, and the signals that carried those scores (the analogue
  score, the fragment scorer, the simulators) are added to it one at a time, each with its paired gain.
- **Linear against trees is an open measurement, and the first experiment makes it** (reading H): a boosted ranker,
  cross-fitted, on exactly the linear score's columns plus the list context a linear score cannot see (the
  candidate's rank and margin within its formula and within the list, the class sizes, the number of spectra and
  their adducts). The difference between this note's score and the archive's losing family is the class term that
  scales with the crowd; whether that recovers what the trees did is what the reading says.
- **What a learned combiner must keep, from the legacy failures**: no column that marks how a dev tier was built
  (source flags cost −0.055; COCONUT's fields and substance counts were nulls); PubChem-only answers present in
  its training lists; library hits placed by the rule and not by the model (the trees lost 0.075 there); cross-fitted
  readings; and every reading given by the answer's documentation.
- **More signals are expected, and the contract allows for them.** `ranked/v1` carries each term as a column, so a
  new scorer adds columns and the combiner is one replaceable function. "More evidence routes beat a better combiner"
  was the archive's own lesson from the public notebooks (legacy: `docs/handoff/rankers_review_handoff.md`).

**The linear score itself:**

- **Why one score is right, not only better here.** With one accepted answer per molecule, the expected reciprocal
  rank is highest when candidates are sorted by their probability of being the answer. A candidate's probability is
  its formula's times its own within the formula; the sum of the log terms is that product. Formula order is the
  special case where the first formula is certain, and it is first for 80.3 % of the test-like slice.
- **How the 25 places are shared between the first formula and the others.** No quota. Under the recommended score
  the first formula's candidates take a mean 14.1 of the first 25 places on tier 1 and 15.1 on tier 2 (median 17 and
  20), and the 25 come from 2.6 and 2.8 formulas; under formula order the first formula takes 20.0 and 20.5 (median
  25) (measured). The share moves with the gap between the formulas' scores, which is what a quota cannot do.
- **What is fitted, and on what.** `a`, `b` and `λ`, by maximising the log-probability of the answer under a softmax
  over each molecule's candidates. The molecules are those of tier 2 and the GNPS dev uploads whose answer is among
  their candidates, each weighted so that the answers' PubMed strata have the assumed mix (decision 5); the GNPS
  uploads in no database enter no fit. The test-like slice is read with weights it took no part in, and tier 2 with
  weights fitted without it.
- **The values found with `b` = 0**: `a` = 4.43 and `λ` = 0.072 fitted on tier 2; `a` = 2.00 and `λ` = 0.135 fitted
  on tier 1 (measured). `λ` is an order of magnitude below the free fit's 0.43-0.52 per count: weighting to an
  undocumented mix takes most of the count's weight away, and costs the test-like reading 0.027 [0.009, 0.048].
  `a` differs twofold between the tiers; the build fits it on both and reports the spread.
- **The fit takes seconds to minutes on a CPU** and its weights are three numbers in the stage's record. No model
  file.

## 3. Molecules with public spectra

**Library search lives inside this stage, as a score on candidates.** A candidate whose competition key is in the
reference file has reference spectra. Going by the index's `in_library` flag, which marks them, a median 11 of a
test-like molecule's candidates do, 76 at the 90th percentile and at most 227 (measured). The stage reads each such
candidate's reference spectra under the query's adducts and scores them against the query. It matches by key and
reads the flag nowhere. No search by precursor mass is needed: the candidate's formula was enumerated within the mass
tolerance, so its references already match in mass.

| | |
|---|---|
| the score | the legacy pipeline's: a cosine with square-rooted intensities and peaks matched within 0.01 Da, same adduct only; per candidate, the mean over the query spectra that have a reference of it (legacy: `predict/search.py`, `predict/merge.py`) |
| the rule | candidates at 0.7 or more first, in cosine order; every other candidate by the linear score. A candidate below 0.7 gets nothing from its references |
| the cut-off | 0.7, chosen by the legacy pipeline on tier 2. Its tier-1 curve is flat from 0.50 to 0.70 for molecules with references (0.660 to 0.658) and rises for molecules without (0.456 to 0.497) (legacy: `results/merge/README.md`, "The R1 cutoff curve"). Not re-tuned here |
| what it pays | +0.104 [+0.094, +0.114] on tier-1 molecules read with their references, +0.281 on the Enveda NP examples (legacy: `results/merge/README.md`, S0 − S3) |
| what it costs | −0.017 on tier-1 molecules read without, −0.047 on the NP examples: a same-formula isomer in the library matches well and takes first place. In 10 of 30 such losses on the NP examples the candidate above the answer is a library hit (legacy: `results/gap2/npanatomy/README.md`) |
| on the board | +0.018 (0.243 against 0.225 without the library); from its first two submissions the legacy pipeline inferred that 0.16-0.19 of the test is in reach of library search (legacy: `results/kaggle/README.md`) |

- **Why inside, and not a stage before.** A stage that searched by precursor mass would be a second source of
  candidates with its own contract, and this stage would read two directories. Scoring only the candidates handed on
  keeps one contract in and one out. What it gives up is a library molecule whose formula the cut did not hand on:
  the answer's formula is outside the 20 for 3 of the 188 test-like molecules (measured), about 0.003 of board score
  if a fifth of the test has reference spectra.
- **Why a rule, and not a term of the score.** The legacy pipeline tried five other rules, among them a binned
  calibration and a logistic fit of the cosine; none beat the hard cut-off on tier 1 by more than the 0.011 spread of
  that reading (legacy: `results/merge/README.md`). A term of the score also lets the other terms out-vote a hit,
  which is what the trees did at a cost of 0.075.
- **The reference file** is built once, offline: the cleaned reference table's 2,235,970 spectra, of about 274,600
  molecules (legacy: `results/kaggle/v2/log.txt`), filed by the competition's key and adduct, the key computed at
  build time with the isomer index's own function so that the two files agree. The query spectra are cleaned by
  `clean/` as the references were.
- **For the dev readings only**, the stage takes a file of reference spectra to hide per molecule (section 6). On
  the test there is none, and the record says so.

## 4. Crowding by PubChem-only isomers

The answer's formula has a median 904 known isomers, about 70 of them annotated
([formula → isomers](formula-to-isomers.md)). What the legacy pipeline measured when the rest of PubChem entered a
mass window of the same size, on tier-1 molecules with every spectrum of theirs hidden
(legacy: `results/merge/tierb/experiments.json`; the window grows from a median 49 candidates to 3,120):

| what is done with PubChem-only candidates | annotated answers (1,278) | PubChem-only answers (346) |
|---|---:|---:|
| left out | 0.587 | 0.028 |
| ranked with the rest, no penalty | 0.218 | 0.281 |
| their cosine multiplied by 0.6 (the legacy choice) | 0.586 | 0.149 |
| multiplied by 0.7 / 0.8 | 0.576 / 0.532 | 0.189 / 0.227 |
| at most 5 of the 25 places | 0.265 | 0.268 |
| ranker retrained with PubChem-only negatives, no penalty | 0.235-0.241 | 0.281 + 0.023 to 0.030 |

- **A penalty on the class works; quotas and retraining did not.** The multiplier bought back the whole loss at a
  cost of 0.002. A cap on places only interpolates between the two extremes. Retraining with half or three quarters
  of the hard negatives drawn from PubChem-only window rows recovered 7 and 11 % of the loss, and the top candidate
  was still a PubChem-only structure in 71 % of windows (legacy: `results/ranker/README.md`).
- **The design's penalty is the class prior.** The PubChem-only class holds a share `q` of the prior however many
  candidates it has, so each PubChem-only candidate starts log((1 − `q`) ÷ `q`) + log(its class's candidates ÷ the
  annotated class's) below an annotated one. At `q` = one third the first term is log 2 = 0.7 and the second is the
  size of the crowd: for the median test-like molecule (78 annotated candidates of 3,828; measured), log(3,750 ÷ 78)
  = 3.9. The sum, 4.6, is 0.18 of cosine at the legacy pipeline's fit of a softmax over the ranker's cosines
  (temperature 0.040; legacy: `results/merge/README.md`, "The fits"). The 0.6 multiplier was 0.18 at a cosine of
  0.45. The two
  are the same size where the legacy pipeline tuned its factor; the prior also grows with the crowd, and is defined
  for a negative cosine (the multiplier raised those: 72 of 130,999 rows).
- **Why there is a class share at all.** Something has to say how much more evidence an unannotated candidate needs
  than an annotated one, and no version of this pipeline went without it: the legacy merge's 0.6, the β of section 2,
  the fifth of the training weight given to recast answers, and, wherever it was fitted, a weight of 8 to 9.6 that
  measures the dev tier. Leaving the term out is not neutral either. It gives every candidate the same prior, which
  is the "no penalty" row above (0.587 → 0.218), and keeping annotated candidates only is `q` = 0. The choice is
  whether the number is visible, not whether it exists.
- **Why one third.** The user's decision of 10 November 2026: lean toward the annotated candidates, two to one, and
  tune it later if a reading asks for it. It is not fitted on the dev answers and it is not a forecast of the test's
  mix. What bears on it:
  - *Where a set's make-up does not decide the class, the PubChem-only share runs from none to one half*: none of the
    185 test-like answers among the candidates and 25.5 % of the GNPS uploads in a database (242 of 948) (measured);
    47 % of CASMI 2022's new molecules that are in a database (182 of 384; legacy:
    `results/rankers/poolprior/README.md`).
  - *The crowd's size does most of the work*: 3.9 at the median molecule, against 0.7 for the share.
  - *The legacy factor's best value barely moved with the share.* Mixing the two columns of the table above, the 0.6
    and 0.7 factors read 0.477 and 0.479 at a PubChem-only share of 0.25, and 0.367 and 0.382 at 0.5.

  The first experiment reads `q` at 0.15, one third and 0.50, to show its price on each side.
- **A learned combiner would not remove it.** Trees need PubChem-only answers among their training lists, and their
  share there is the same assumption, less visibly.
- **What tells whether it works**: the 242 GNPS uploads that are in PubChem only. Their answers carry no annotation
  once the library flag is not read, so they are PubChem-only rows as a test answer would be. Tier 0 reads 0.006 to 0.011
  on them; the legacy penalty gave such answers 0.149 in mass windows. The first experiment sets its bar there.
- **Their documentation is not corrected.** Those 242 answers keep their own PubMed counts (139 of the 216 among the
  candidates have none; measured). The legacy pipeline also read them with a stranger's counts, and lost a further
  0.03 (legacy: `results/gap/crossfit2/screen.md`, 0.587 kept against 0.557 resampled).

## Negative mode and the other adducts

**The stage does not rest on GLACIER.** GLACIER is the last tier because it was trained on two of the test's ten
adducts. The spectral term of tier 1 is the contrastive ranker, which was trained on every adduct of the cleaned
table, both modes, with the adduct as an input.

| part | what it reads | by adduct or mode |
|---|---|---|
| the formula stages (built) | all ten adducts, through the adduct table | Test-like slice: the answer's formula is first for 79.1 % of the 91 molecules with both modes, 84.6 % of the 13 with negative spectra only and 81.0 % of the 84 with positive only; in the 20 for 98.9, 92.3 and 98.8 %. Tier 2: first for 69.0 % with negative only (368) and 55.5 % with positive only (1,346). With neither an [M+H]+ nor an [M−H]− spectrum: 9 of 13 test-like molecules first and all in the 20; 63.3 % first on tier 2 (180) (measured: `by_ion_mode.json`) |
| the prior; library hits | no spectrum; references under the query's own adduct | |
| the contrastive ranker | every adduct | On the same tier-2 molecules, one adduct against another: [M+H]+ 0.502 against [M−H]− 0.449 (1,246 molecules); against the formate adduct 0.591 and 0.512 (237); against [M+Cl]− 0.651 and 0.449 (195). [M+Na]+ 0.258 against [M−H]− 0.360 (546); [M+K]+ 0.222 against 0.329 (319); [M+NH4]+ and [M−H2O+H]+ level with [M−H]− (legacy: `results/ranker/README.md`, "By adduct", an earlier run of the same model) |
| the analogue score | any adduct, within a polarity | not read by adduct in the records I opened |
| the fragment scorer | all ten, by rule: the metal stays on the fragments of [M+Na]+ and [M+K]+, negative spectra are deprotonated | not read by adduct in the records I opened |
| GLACIER | [M+H]+ and [M+Na]+; [M+NH4]+ and the water losses through the [M+H]+ simulation | 0.70 in negative mode by a shifted simulation, 0.57 for [M+K]+ (legacy: `results/rankers/glacier2/`) |

- **Negative mode is not the weak point; the adducts that fragment little are.** A deprotonated spectrum reads 0.05
  below a protonated one of the same molecule on tier 2 (0.13 on tier 1's 100 molecules). Sodium and potassium
  adducts read 0.10 below the deprotonated spectrum, and chloride 0.20 below the protonated one.
- **Most molecules have a well-read adduct**: 175 of the 188 test-like molecules have an [M+H]+ or an [M−H]−
  spectrum, and 2,992 of tier 2's 3,172 (measured). The 13 that do not lean on the formula and the prior.
- **So the cosine is weighted by adduct.** A plain mean lets a sodium spectrum dilute a protonated one, and 104 of
  the 188 test-like molecules have spectra in negative mode, 91 of them in both (measured). The legacy weights come
  first ([M+H]+ and [M−H]− 1.0, [M+NH4]+ 0.4, the formate adduct and [M−2H2O+H]+ 0.3, the other five 0.2; fitted on
  tier 2, worth +0.031 [+0.015, +0.048] on tier 1's 604 molecules with several adducts; legacy:
  `predict/merge_params.json`), and they are re-fitted beside the three weights in the first experiment. The
  counter-evidence: a public notebook that does not down-weight ties the legacy pipeline on molecules with an
  [M+Na]+ spectrum (legacy: `results/public_compare/README.md`).
- **Where the dev sets are blind.** Of the test's ten adducts the test-like slice has [M−H2O−H]− for no molecule,
  [M+Cl]− and [M−2H2O+H]+ for 4 each and [M+K]+ for 11 (measured). Tier 2 has them (29, 264, 31 and 364 molecules),
  on other instruments. Nothing here says how a chloride adduct reads on timsTOF.
- **If a forward model for negative mode is wanted**, FIORA is the one eligible model with [M−H]−
  ([re-audit](data_catalog_reaudit.md)), and ISDB's precomputed spectra have it for the 13 % of annotated structures
  they cover. Neither is in a tier.

## Molecules in no database

Nothing in this stage finds a molecule that no database lists: its candidates are the lookup's, and that is decided.
The question for this note is narrower: when candidates from another source arrive, does the stage have to be
rebuilt? Mostly not, and the prior is the part that would.

| signal | does it read a structure no database holds? |
|---|---|
| the formula score | yes: it is a property of the formula. But the isomer stage counts only formulas with a known structure toward its 20, so a new formula is cut before this stage ([formula → isomers](formula-to-isomers.md)) |
| the class prior | no annotation, so it needs a class of its own with its own share: the same construction as `q`, and the same objection |
| `pop` | zero by definition |
| a library hit | none; such a molecule has no reference spectrum |
| the contrastive cosine | yes, from the SMILES. It was trained on library molecules, and its own blind control is worth 0.235 on tier 1 (legacy: `results/ranker/final30.json`): part of what it learned is what a known molecule looks like |
| the analogue score | yes, and the most natural of them: it scores any structure by its similarity to the relatives the spectrum points to |
| the fragment scorer; simulated spectra | yes, from the SMILES |

- **What the design does for that day.** One additive score with the prior as its own term puts a generated
  candidate on the same scale as a listed one: the same spectral terms, a prior it lacks. The legacy trees could not
  do that. They scored generated structures with a separate model and gave them fixed places in the list
  ([formula → isomers](formula-to-isomers.md), "Ranking what the stage hands on").
- **The cosine is used raw, not as a z-score within the list.** An absolute scale is what lets a later stage say
  "none of the listed structures fits", which a score normalised within the list cannot.
- **The archive's cue on how much the prior weighs against such molecules.** With the prior taken out, the legacy
  spectral trees read 0.296 against the champion's 0.262 on CASMI 2022's PubChem-only new molecules, and lost 0.099
  on its annotated ones (legacy: `results/rankers/gate/README.md`).
- **What is unfriendly, and would change**:
  - Tier 0 is all prior. It has nothing for an unlisted molecule.
  - The softmax assumes the answer is among the candidates. An unlisted molecule's list is full of wrong known
    isomers and nothing in it says so. The repair is a candidate that stands for "none of the listed", scored by a
    threshold on the absolute spectral evidence; its probability is the gate a generation channel needs. Not
    designed here.
  - `candidates/v1` has no column for where a candidate came from. `ranked/v1` should carry a `source` column from
    its first version, so that a second source is a new value and not a new contract.
  - The three weights are fitted on molecules that are all listed.
  - The no-database row of the recall page is 0 by definition, and its proxy is one synthetic chemistry.

## 5. Training

| what | trained or fitted | on what | cost | approval |
|---|---|---|---|---|
| `a`, `b`, `λ` | fitted, three numbers | tier 2 and the GNPS dev uploads, weighted (section 2) | CPU, minutes | none |
| the class share `q`, the library cut-off 0.7 | neither: set at one third by the user; taken from the legacy record | | | decision 4 |
| the contrastive ranker, first | **nothing**: the archived `final30` checkpoint | trained by the legacy pipeline on 265,979 molecules and 2.02 M spectra of the cleaned table, every tier-1 and tier-2 molecule excluded (5,806 keys), the held-out slice among them (legacy: `results/ranker/final30.json`, `ranker/README.md`) | none | decision 6 |
| the contrastive ranker, retrained | only if the first experiment's bar for PubChem-only answers fails | below | about one A100-hour a run on Modal; three seeds | **yes** (GPU) |

**Can `final30` serve first?** Yes. Every tier-1 and tier-2 key was taken out of its training, validation and
negative sampling, so its dev readings are clean, and the weights fitted around it are cross-fitted. The exclusion
was by key: a dev molecule's entry under another InChIKey block could still be drawn as a negative
(legacy: `results/ranker/README.md`, its deviation 13). It needs no GPU: the legacy kernels ran it on 4 CPUs.
What it has not been measured on is a formula-selected field of 3,828 candidates: its hard negatives were 16 per
positive in the last tenth of training, drawn from annotated structures within 5 ppm
(legacy: `ranker/README.md`), which are mostly same-formula isomers but never PubChem-only ones.

**How it would enter `pipeline/`**, given that `pipeline/` imports nothing from the archive:

1. *For the first experiment, it does not.* The cosines of the dev candidates are computed from a checkout of
   `c7c1be7` with the main checkout's `.venv/bin/python`, written to a file under `build/isomer_rank/`, and read by
   the experiment's script: the route [formula → isomers](formula-to-isomers.md) proposed in its open question 3.
   About half an hour of CPU for both tiers (26.6 M candidate rows; the fingerprints dominate).
2. *If the experiment passes*, four modules are copied into `pipeline/isomer_rank/` as the element tables and the
   spectrum conventions were: the model (`ranker/model.py`), the vendored DreaMS layers (`ranker/dreams_layers.py`,
   MIT), the fingerprint (`ranker/structures.py`: Morgan counts, radius 2, 4,096 bits) and the spectrum featuriser.
   A test holds the copies to the archive's cosines on a handful of pairs. The checkpoint
   (`build/ranker/checkpoints/final30/best.pt`, 424.5 MB) is copied under `build/isomer_rank/` and read by path.
3. *What that changes for the notebook*: torch becomes a dependency of one stage (Kaggle's image has it), and an
   RDKit wheel has to be attached to fingerprint candidates, where the pipeline needs no RDKit today. Precomputing
   instead is not practical: 90.5 M structures at 2,048 bytes are 185 GB.

**If it is retrained**, the changes the records point at, each from the legacy pipeline's own notes on what it did
not try (legacy: `results/ranker/README.md`, `docs/rankers/ranker_tierb_negatives.md`):

- negatives are the known isomers of the positive's formula, read from the isomer index, half annotated and half
  PubChem-only, **added to** the 16 window negatives instead of replacing some of them;
- they switch on for the last third of training, not the last tenth;
- three seeds, since one reseed moved the legacy ranker's reading on the NP examples by 0.056;
- the same exclusions: every tier-1 and tier-2 key, the held-out slice included.

The legacy run was 0.82 A100-hours (2,967 s) and its PubChem-negative variants 0.86-0.87; the dollar cost was not
recorded (legacy: `results/ranker/final30.json`, `results/ranker/README.md`). Expect little from retraining alone:
the variants that tried it moved PubChem-only answers by +0.03.

## 6. Evaluation

**The columns this stage adds to the recall chain** are hit@1, hit@5, hit@25 and MRR@25, with the page's
denominators: every molecule of the set, a molecule lost at an earlier stage counted as a miss at this one. Each set
is read under two conditions. The page as it would stand after tier 0, the spectrum-blind part filled in from this
note's measurement:

| set | molecules | answer among the candidates | no public spectrum: hit@1 | hit@5 | hit@25 | MRR@25 | with public spectra: hit@1 … MRR@25 |
|---|---:|---:|---:|---:|---:|---:|---|
| **tier 1, test-like** | 188 | 98.4 % | 61.7 % | 89.4 % | 95.7 % | 0.737 | the first experiment |
| tier 1, GNPS uploads in a database | 948 | 89.6 % | 30.1 % | 50.6 % | 60.5 % | 0.391 | |
| tier 1, GNPS uploads in no database | 1,010 | 81.2 % | 0 | 0 | 0 | 0 | not read |
| **tier 1, all** | 2,146 | 86.4 % | 18.7 % | 30.2 % | 35.1 % | 0.237 | |
| **tier 2, all** | 3,172 | 92.2 % | 31.1 % | 55.9 % | 78.1 % | 0.423 | |

(Measured, `class_prior_q30`; no library score was computed, so these are the no-public-spectrum columns of a stage
whose library never fires. The third column is the page's own. A GNPS upload in no database is among the candidates
only through the library that measured it, so this stage's columns count it as a miss by definition, in its own row
and in tier 1's total.)

**How a dev molecule stands in for one with no public spectrum.** Every dev answer is a library molecule, so three
things are done, each stated in the stage's record:

1. **Its reference spectra are hidden.** *No public spectrum*: every reference spectrum of the answer's key. *With
   public spectra*: only the query spectra themselves and their twins (the same peak list under another id), and only
   the molecules with a reference left are read; the others are molecules without a public spectrum in disguise
   (legacy: `benchmark/README.md`, "Conditions", "Reading the anchors"). The hiding is this pipeline's own code, in
   the reading, the one place that knows answers.
2. **The library flag is never a prior.** The class is defined without `in_library`, so nothing has to be undone for
   the answer. Counting the flag is worth +0.064 [+0.044, +0.087] to the PubChem-only GNPS answers (measured), which
   is the flattery the legacy benchmark had to remove by re-tiering.
3. **Its documentation is priced, not hidden.** Every reading is given as measured and re-weighted by the answer's
   PubMed stratum to the assumed mix (decision 5), with the effective number of molecules beside it. A molecule the
   list holds only through the library that measured it (the GNPS uploads in no database) is a miss by definition.

**What the dev tiers still cannot stand in for**: natural-product analogues and synthetic molecules of the kind the
organisers describe; [M+Cl]− and [M−H2O−H]− queries on timsTOF (tier 1 has none); and how documented the test's
answers are, which nothing here measures (legacy: `benchmark/README.md`, last section).

**The baselines a spectral score is read against**, on the same candidates:

- *Tier 0*, the score with `b` = 0: the spectrum-blind baseline. A spectral component's value is its paired
  difference over tier 0, by PubMed stratum, never its difference over a random order.
- *Its own blind control*: the contrastive cosine to the mean query embedding in place of the query's. The legacy
  ranker's control read 0.235 on tier 1 and 0.100 on the NP examples (legacy: `results/ranker/final30.json`,
  `results/ranker/README.md`); rankers trained against candidate negatives learn a spectrum-independent prior over
  them worth 0.12-0.14 MRR (literature: "Separability Is Not Alignability", arXiv 2610.37979, as read for the
  [re-audit](data_catalog_reaudit.md)).

**Reading a result on the board.** The public score is exact for the molecules it covers: the pipeline is
deterministic, so nothing in it varies from run to run. What is uncertain is whether a difference between two
submissions would hold on other molecules, and that depends on how many molecules the change moves. The first version
of this note applied the archive's "differences under 0.03 are noise" to everything. The archive never derived that
figure, and it is dropped.

- **Each comparison has its own standard error**: the standard deviation of the per-molecule difference in reciprocal
  rank between the two orders, read on the dev sets, over the square root of the board's molecules (about 125 if the
  public board is 31 % of the test, as the archive has it; legacy: `docs/handoff/rankers_review_handoff.md`). From
  this note's per-molecule records, on the test-like slice: tier 0 against formula order moves 36 % of the molecules
  and has a standard error of 0.030 at 125 molecules; tier 0 against the free fit moves 16 % and has 0.012; `q` =
  0.50 against 0.30 moves 3 % and has 0.008, and 0.002 on tier 2 (measured: `prior_baseline_t{1,2}.csv`). One
  threshold is right for a wholesale re-ordering and four to ten times too wide for a small change.
- **A single score is less certain than a difference**: 0.032 to 0.037 for one MRR on 125 molecules (the same
  records). That is the error of the public score as an estimate of the private one.
- **Dev decides, on paired intervals; the board is one more paired observation**, read with its own standard error
  beside the prediction written before the submission, neither a veto nor a selector. The legacy board differences
  are quoted in this note as what they were, without a verdict on their size.
- **A fitted combiner adds a noise of its own.** A reseed alone moved a legacy dev group by up to 0.017 (legacy:
  `results/gap/bag/README.md`). The linear fit has no seed; a boosted ranker would, and its readings would carry it.
- **Tier 0's prediction is wide, and that is its use.** With the legacy shares (0.19 with reference spectra, 0.28
  annotated without, 0.15 PubChem-only; legacy: `results/kaggle/README.md`) and library hits at 0.9, tier 0 is 0.17
  + 0.28 × (the annotated answers' reading). That reading is 0.17 if the test's answers are documented as COCONUT is
  and 0.74 if as the dev slice is: a board score between 0.22 and 0.38. The two ends are 0.16 apart, more than four
  standard errors of one board score, so one tier-0 submission measures the documentation mix that every dev reading
  here depends on. The legacy prior's +0.010 on the board points to the low end. The shares are the archive's
  inferences and enter this one sum only.

## 7. The submission

**The output contract, `ranked/v1`**, under `--out`:

| file | contents |
|---|---|
| `ranked.parquet` | one row per (molecule, kept candidate), in `molecule_id` order, then rank: `molecule_id`, `rank` (1 to `--keep`, default 100, so that a reading sees past 25), `key`, `smiles`, `formula_key`, `formula_rank`, `score`, its terms (`prior`, `formula`, `spectral`: null in tier 0), `library_cosine` (null without a reference) and `promoted` (placed first by the library rule) |
| `molecules.parquet` | one row per molecule of the isomer stage's `molecules.parquet`, in its order: the isomer stage's `status`, this stage's (`ranked` or `fallback`), `n_candidates`, the candidates with a reference and those promoted, `n_guesses` |
| `record.json` | written last: the weights and where they were fitted, `q`, the cut-off, the tier; the inputs (the candidates' commit and index hash, the reference file's hash, the checkpoint's SHA-256, whether a hide file was given); molecules by status; guesses per molecule; the seconds of each component; the git commit |

`pipeline/submission.py` writes `submission.csv` from the first 25 rows of each molecule: `guesses` is replaced and
nothing else, as its docstring provides. What a submission must satisfy, and what guarantees it:

| requirement | guaranteed by |
|---|---|
| at most 25 guesses, distinct by the competition's key | `key` is unique among a molecule's candidates: the index holds one row per key within a formula and no key under two formulas ([isomer stage](../formula_to_isomer/README.md)). The stage asserts it and drops a repeat |
| every SMILES parses in RDKit 2026.03.3 | the index was built with that RDKit, parsed every stored SMILES and dropped the 28,274 that failed; the stage writes them unchanged. A test parses every guess of the dev outputs; `check` re-parses them whenever RDKit can be imported |
| never an empty list; no NaN | a molecule without a candidate gets the fallback guess, `CCO` as today; `check` refuses an empty or missing cell |
| every molecule present, once | one row per molecule of the spectra file, as `check` requires now |

**What is written for each status of the isomer stage.**

| status | dev molecules (test-like / tier 1 / tier 2) | written |
|---|---|---|
| `full` | 120 / 1,475 / 2,151 | the first 25 by the rule |
| `short` | 68 / 660 / 1,018 | the same. A molecule with fewer than 25 candidates writes them all and is not padded: none of the 188 test-like molecules; 7 of tier 2's 3,172, beside its 3 with none (measured) |
| `none_known` | 0 / 0 / 0 | the fallback guess |
| `no_usable_spectrum` | 0 / 11 / 2 | the fallback guess |
| `no_formula` | 0 / 0 / 1 | the fallback guess |

A molecule with no usable spectrum still has a precursor mass, and the isomers of the formulas nearest that mass,
ordered by the prior, would be a better guess than `CCO`. That needs the isomer stage to hand formulas on without a
score, which is the cut, and the cut is decided. With none of the 188 test-like molecules affected, the fallback
stands.

## Alternatives considered

- **Formula order, then a score within the formula.** Simplest, and 0.18 below one score on the same columns; it
  caps the stage at the formula stage's first-place rate.
- **A boosted ranker as the first build.** Not rejected: the archive's one direct test favours trees over a single
  weight on the prior (section 2). Not first, because it needs the linear order to stand on, there are four terms to
  combine, and its three legacy failures (the dev tiers' flags learned, library hits re-ordered, a class share hidden
  in the training lists) are fixed by what it is fed, which the linear build settles first.
- **Fitting the class weight on dev answers.** 9.64 on tier 2 and 3.68 on tier 1 for the same flag here, 8.07 in the
  legacy fit: the fit reads the benchmark, not the test.
- **A fixed factor on PubChem-only cosines** (the legacy 0.6). The same purpose as the class prior and the same size
  where it was tuned; hand-set, blind to the crowd's size, wrong for negative cosines.
- **A quota of places for PubChem-only candidates or for the later formulas.** The legacy caps only interpolated;
  one score shares the places by itself.
- **Annotated candidates only.** The limit `q` = 0: the field falls to 1.6 % of itself and crowding with it, and every
  PubChem-only answer is lost. The legacy board read 0.233 for it against 0.243 with the rest of PubChem behind a
  penalty. It stays available as a setting, not as the design.
- **Library search as its own stage, by precursor mass.** A second candidate source and a second contract, for at
  most 3 of 188 test-like molecules.
- **The library cosine as a term of the score.** No better than the cut-off in the legacy record, and it lets the
  other terms out-vote a hit.
- **Simulated spectra in the first build.** 70 % of the legacy notebook's run time for +0.017 on the board, on two
  of the test's ten adducts. Worth as much as any family on dev; last because of its cost and its adducts.
- **Rebuilding the counts from PubChem's Literature dump** before building anything
  ([re-audit](data_catalog_reaudit.md)). Plausibly better counts, and a 1.8 GB download outside this task. Since the
  counts carry most of tier 0, it is the first data change to price (open question 4).

## Open questions for the user

1. **`q`: decided.** One third of the prior to the PubChem-only class, set by the user on 10 November 2026; it may be
   tuned later. The first experiment shows its price on each side at 0.15, one third and 0.50.
2. **Which documentation mix to assume, and whether to spend a submission on measuring it.** This is an assumption
   about the test of the same kind as `q`, and unlike `q` it has no neutral value. COCONUT's structures without a
   library spectrum (79 % with no PubMed record) is the pessimistic choice; the dev slice as measured is the
   optimistic one, and the truth decides how much of the score the prior carries and how large `λ` should be.
   A tier-0 submission would place the test between the two (0.22 to 0.38). It costs one submission and needs
   authorization.
3. **Whether the archived ranker may enter `pipeline/`** as copied modules with its checkpoint read by path, and
   whether the notebook may carry torch and an RDKit wheel. The first experiment does not need the answer; building
   tier 1 does.
4. **The form of the literature count.** `patent_count` exists only for PubChemLite's entries; PubMed counts alone
   read better on two dev sets of three; the PubMed counts are from a file the [re-audit](data_catalog_reaudit.md)
   dates to August 2025, unverified there. Keep `pop` as the legacy pipeline defined it, or rebuild the counts first?
5. **Whether the PubChem-only GNPS uploads are an acceptable stand-in for PubChem-only test answers.** They are 242
   drug-like uploads, some with precursors 10-20 ppm off. CASMI 2022's 182 new molecules in PubChem only are the
   alternative the legacy pipeline used; they are Orbitrap spectra and would be a third dev set to carry.

## 8. The first experiment

**Build tier 0 as the stage, score the dev candidates with the archived checkpoint from outside, and read both
against each other.** No GPU, no training, no submission.

1. **The stage, tier 0**: `pipeline/isomer_rank/` with the linear score, writing `ranked/v1`; `submission.guesses`
   reading it; its `recall.py`, and the four columns on [the recall page](../results/README.md) under the two
   conditions.
2. **The library score**: the reference file, the cosine, the rule, and the hide file for the dev readings.
3. **The contrastive cosines** of both tiers' candidates from a checkout of `c7c1be7` (section 5), and the control
   with the mean query embedding.
4. **The readings**, per set and condition, paired by molecule: hit@1, 5, 25 and MRR@25 of tier 0 and tier 1; the
   same by PubMed stratum and re-weighted, by ion mode, and by whether the molecule has an [M+H]+ or an [M−H]−
   spectrum; `q` at 0.15, one third and 0.50; `b` at half and double its fit; the adduct weights as the legacy pipeline
   set them, re-fitted, and replaced by a plain mean; formula order against one score; the answer's rank within its
   own formula; seconds per molecule.
5. **The combiner**: a boosted ranker, cross-fitted on the same molecules, over the linear score's columns and the
   list context a linear score cannot see (the candidate's rank and margin within its formula and within the list,
   the two class sizes, the number of spectra and their adducts), read beside the linear score on every set.

The bars, set now:

| | reading | confirms at | because |
|---|---|---|---|
| A | library rule, test-like molecules with a reference left | MRR ≥ 0.90, first for ≥ 85 % | the legacy cosine alone read 0.927 and 88.2 % |
| B | what the rule costs, test-like molecules read without a public spectrum | no more than 0.05 | the legacy cost was 0.047 [0.030, 0.067] on the NP examples |
| C | tier 1 over tier 0, answers with fewer than 10 PubMed records: tier 2 (1,606 molecules; tier 0 reads 0.240) and the annotated GNPS uploads (182; 0.355) | +0.10 or more on each, interval above zero | a third of what the legacy ranker gained over its own blind control in annotated windows (+0.29); less, and the model is not doing here what it did there |
| D | tier 1 over tier 0, the test-like slice (tier 0 reads 0.737) | the interval's lower end above −0.03 | on documented answers the spectral term may add nothing; it must not cost |
| E | PubChem-only GNPS answers (242; tier 0 reads 0.006 to 0.011) at `q` = one third | MRR ≥ 0.10, with the annotated GNPS answers within 0.02 of their reading at `q` = 0.15 | the legacy penalty gave such answers 0.149 to 0.189 in mass windows at a cost of 0.002 to 0.012 to the annotated ones |
| F | one score against formula order, with the spectral term in | above zero, interval excluding it | +0.18 without it |
| G | tier 1's time for the test-like slice, projected to 400 molecules at Kaggle's speed | under 30 minutes | the estimate above is 20 |
| H | the boosted ranker over the linear score, same columns | it becomes the combiner if it leads on C's and E's sets by 0.02 or more, intervals above zero, and is not behind on the test-like slice or on A | the archive's trees held both ends of a trade no single weight did (section 2); 0.02 is above what a reseed alone moved a legacy reading |

**What would refute the design**, and what follows:

- **C under +0.03**, a tenth of the legacy gain. The archived checkpoint does not carry over to formula-selected
  candidates. It is not ported; the analogue score and the fragment scorer are tried in its place as the spectral
  term, and retraining is argued from that reading.
- **More than half of C's gain survives the mean-embedding control.** The gain is a prior over structures, not a
  reading of the spectrum: the same conclusion.
- **E under 0.05 at every `q` up to 0.50.** A prior does not handle the crowd. Retraining with same-formula
  PubChem-only negatives becomes the next step and needs approval; until then `q` is set low and the loss on
  PubChem-only answers is taken.
- **F not above zero.** Once a spectral score orders the isomers, the formula order is enough, and the stage loses
  its formula term and its fit of `a`.
- **H holds.** Not a refutation of the stage, but of its combiner: the linear score stays as the first-stage order
  and the baseline, and the boosted ranker writes the final order from tier 1 on.
- **A under 0.85.** The library port or its cut-off is wrong on these candidates, and is fixed before anything is
  read from the rest.

**What it tells us either way**: the hit@k and MRR@25 columns of the chain under both conditions; the three weights
and how far they move between tiers; where the answer sits within its own formula under the contrastive score, which
is what any retraining has to move; whether the combiner stays linear; how each reading holds in negative mode and
without a well-read adduct; and which of the later additions to try.

## Evidence and provenance

- **Measured for this note** ([pipeline/results/isomer_rank](../results/isomer_rank/README.md), scripts in its
  `scripts/`): the documentation mix of the index (`documentation_mix.json`) and the spectrum-blind baseline on both
  dev tiers' `candidates/v1` (`prior_baseline.json`, `prior_baseline.md`, `prior_baseline_t{1,2}.csv`), from the
  candidates of commit `81258e7` on the index of 90,476,057 structures; and, for the revision, the built stages by
  ion mode and adduct (`by_ion_mode.json`). CPU only, 14 seconds, 4 minutes and a second. The standard errors of
  section 6 are computed from the per-molecule records' places and are not in a record of their own. The
  measured ties are broken by the formula's rank and then the competition key, the order a submission would have,
  not against the answer as on the recall page.
- **The held-out slice.** Tier 1's candidates were made with `--exclude`, the answers are filtered as the file is
  read, and the script refuses a stage output holding a held-out molecule. No reader was given the list, and each was
  told not to open it or any per-molecule file. **The legacy figures are another matter**: the archive's tier-1
  aggregates of before the slice was cut (the ranker's, the merge's and the library search's, on 2,634, 1,278, 346
  and 245 molecules) include its molecules. They are quoted as the archive records them; none was used to choose a
  number here, and every bar of the first experiment is set on dev sets.
- **Legacy records I opened**: `results/merge/tierb/experiments.json` (the crowding table, the window sizes),
  `results/ranker/final30.json` (readings, blind control, data, hardware, seconds),
  `results/rankers/adductfit/stage1.json` and `results/rankers/frag3/report_top300_dev.json` (within-formula AUC and
  MRR), `results/merge/prior.json` (the prior alone), `results/merge/features_counts.json` (confident hits),
  `results/benchmark/cosine_library_t{1,2}_class1.scores.json`, `results/gap/final/fit.json` (gain shares),
  `results/rankers/poolprior/verdict.json`, `results/kaggle/submissions.csv`, `results/kaggle/v16/timing.json`; and
  on their pages the rows I cite of `results/kaggle/README.md` (v4 to v20), `results/merge/README.md` (S0 − S3, the
  cut-off curve, the fits), `results/gap2/npanatomy/README.md`, `results/gap/ablate/README.md`,
  `results/gap/crossfit2/screen.md`, `results/ranker/README.md` (the PubChem-negative runs) and
  `docs/handoff/rankers_review_handoff.md`. For the revision: `results/rankers/gate/README.md` ("Fix 2" and the
  CASMI reads), `results/merge/reranker.json` (the trees over the linear order), the table of
  `results/gap/ablate/README.md`, "By adduct" in `results/ranker/README.md`, the docstring of
  `predict/scorers/analogue.py`, and the CASMI rows of `results/rankers/poolprior/README.md`.
- **What the first version missed.** `results/rankers/gate/` was in neither the task's reading list nor a reader's
  brief, and it holds the one direct test of a linear mix of spectral evidence and prior against trees. The first
  version's "no" to trees was written without it.
- **Literature**: the similarity-naming post was read through a fetched summary, not the page itself.
- **Extracted by readers and not opened by me** (six readers, Claude Opus 5.5, each working from the result pages
  and the JSON beside them): the model and training details of `ranker/README.md`; the rules tried in
  `docs/merges/`; `predict/merge_params.json` and the library search's docstrings; the simulators' pages
  (`results/rankers/glacier2/`, `iceberg/`, `isdb/`, `mist/`); `results/rankers/formula/`, `frag2/`, `regroup/`;
  `results/gap/bag/`; `results/public_compare/README.md`; `benchmark/README.md` and `docs/evaluation/`. The readers
  found one page figure that its JSON does not hold: the prior alone reads 0.393 in `docs/merges/merge_prior.md` and
  0.428 in `results/merge/prior.json`, a tie-break the page explains. The figures here are the JSON's.
- **Not measured**: any spectral score on `candidates/v1`; the library score on these candidates; a GPU's speed for
  any tier; the test's class mix and how documented its answers are. The run times are the legacy kernels' rates
  multiplied by this stage's candidate counts, not runs of this stage.
- **Corrections to figures quoted elsewhere.** [formula → isomers](formula-to-isomers.md) gives the contrastive
  ranker 0.33 ms a candidate on Kaggle; the kernels' own rows give 0.36-0.40 (v4 and v8: 511-556 s of fingerprints
  and 490-546 s of encoder for 2,793,335 rows). The "0.82 against 0.56-0.59" it cites for PubChem-only answers is
  `results/gap/crossfit2/screen.md`'s 0.817 with the library flag against 0.587 and 0.557 without.
