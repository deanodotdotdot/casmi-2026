# The ranking stage: weights chosen for MRR@25, fragment evidence and analogue evidence (12–13 November 2026)

**This page is the record of the change of 12 to 13 November 2026 as it was submitted (notebook versions 9 and 10).**
Later on 13 November the stage was changed again: tier 1 went back to the weights of 12 November, the analogue term
reads tier 1's score, and tier 3's three weights are fitted together on the natural-product development datasets. The
current stage, its readings and why: [joint_evidence.md](joint_evidence.md). The weights and the fits named below
(`fit.py --population evaluation --tier 2` and `--tier 3`) are those of commit `6f735fd`.

**In short.** Three changes to the ranking stage, each read on the evaluation datasets' development folds with weights
fitted without the molecule's fold, then read once on the external check (CASMI 2022 transfer and CASMI 2017):

1. **Tier 1's weights chosen by MRR@25 on the evaluation datasets** (λ 0.0143 → 0.5, b 24.83 → 70, a unchanged). The
   ranker's cosine now outweighs the class prior where it should: PubChem-only answers that an annotated isomer used to
   block move up.
2. **Tier 2, fragment evidence**: tier 1's score plus `f` × frag + `l` × loss over each molecule's first 100 candidates,
   where frag is a likelihood ratio of the query's peaks given the candidate's own bond-cut fragments against given the
   other likely isomers of its formula ([`fragment_term.py`](../../isomer_rank/fragment_term.py); the fragment
   machinery is the archive's frag2, ported value for value, [`fragments.py`](../../isomer_rank/fragments.py)).
3. **Tier 3, analogue evidence**: tier 2's score plus `an` × ana over each molecule's first 100 candidates by tier 2,
   where ana weighs how much the candidate resembles the library molecules whose spectra match the query under a mass
   shift, its relatives, against the other likely isomers of its formula
   ([`analogue_term.py`](../../isomer_rank/analogue_term.py); the search is the archive's, ported bit for bit,
   [`analogue.py`](../../isomer_rank/analogue.py)).

Together, on the external check's molecules most like the hidden test (CASMI 2022 transfer, never seen by the ranker,
no reference spectrum left; 373 molecules), board-like MRR@25 goes **0.232 → 0.300, +0.068 [+0.046, +0.090]** (139
molecules up, 48 down), and on its PubChem-only answers 0.177 → 0.269, +0.092 [+0.065, +0.121] (90 up, 6 down); CASMI
2017 +0.057 [+0.029, +0.087]; on the development folds Enveda natural products +0.051 [+0.027, +0.081] (21 up, none
down) ([evaluation_ranking_change.md](evaluation_ranking_change.md)).

**On the public board, tier 3 scored 0.371** (submission 58291408, notebook version 9, 13 November 2026), against 0.348 for the pipeline it replaced: +0.023, at the low end of the range predicted before the submission (0.40, 0.37 to 0.44; [board_prediction_tier3.json](board_prediction_tier3.json)). The board moved about a third as far as CASMI 2022 transfer's never-seen molecules with no reference left (+0.068); at the last ranker change it moved about twice as far.

**Tier 1 alone on the new weights scored 0.328** (submission 58293714, notebook version 10; predicted 0.355, range 0.33 to 0.37): below the 0.348 of the old weights. The board splits the change:

| part | CASMI 2022, never seen, no reference left | public board |
|---|---|---|
| tier 1's weights chosen by MRR@25 (λ 0.0143 → 0.5, b 24.8 → 70) | +0.015 | **−0.020** |
| the fragment and analogue terms (tier 3 on those weights) | +0.053 | **+0.043** |

**The evidence terms transferred to the board at about their reading; the weights chosen on the development folds did not.** The development folds that chose λ and b are mostly GNPS timsTOF stress's never-seen molecules, weighted to an assumed documentation mix; λ = 0.5 favours well-documented candidates and b = 70 the ranker over the class prior, and the board's molecules answered neither as those folds did. The next reading is tier 3's terms on the old tier-1 weights.

## Why the stage was changed this way

Of the development molecules the ranker never saw whose answer was ranked 2 to 100, the first candidate was an isomer
of the answer's own formula for 86 % (GNPS timsTOF stress) to 100 % (Enveda natural products); 96 % on CASMI 2022. Two
failures share the rest:

- **the class prior overruled the ranker**: an annotated isomer placed first over a PubChem-only answer (51 % of GNPS
  timsTOF stress's misses, 41 % of CASMI 2022's), the class term's median gap 4.3 to 4.4; in 56 % and 33 % of those
  the answer already had the better ranker score;
- **within a class the ranker preferred a wrong isomer** (the rest, and every miss of the natural-product sets).

Formula-level evidence can fix neither. The first asks how far the ranker's cosine is trusted against the class
prior; the second needs evidence about the structure that the ranker does not have.

## Step 1: tier 1's three weights refitted on the evaluation datasets

[`fit_tier1_evaluation.json`](fit_tier1_evaluation.json), [evaluation_refit.md](evaluation_refit.md);
`pipeline/isomer_rank/fit.py --population evaluation`. The fit reads the development folds' molecules the ranker never
saw (3,135 with the answer among their candidates; the ranker inflates its cosine on its own training molecules, so
that fitted on all of them, the `split` variant, gives the cosine of a trained-on molecule twice the weight of the
others, 39.3 against 19.7), weighted to the same documentation mix as before.

| variant | how chosen | a | λ | b | development folds, never seen, board-like |
|---|---|---:|---:|---:|---|
| shipped until now | log-likelihood, legacy dev tiers | 2.0887 | 0.0143 | 24.83 | |
| `unseen` | log-likelihood, never-seen molecules | 1.209 | −0.004 | 20.95 | lower on every dataset (GNPS −0.003, Public NP −0.011) |
| `split` | log-likelihood, every molecule | 1.098 | −0.056 | 19.72 | lower still |
| **`mrr`** | **MRR@25 (mix-weighted), never-seen molecules** | 2.0887 (held) | **0.5** | **70** | GNPS +0.012 [+0.007, +0.016]; Public NP +0.037 [+0.025, +0.050] |

**The log-likelihood fit misleads here.** It maximises the answer's probability over every candidate, thousands per
molecule, and gains it on answers deep in the list at the cost of the first places: on its own population the
`unseen` weights raise the mix-weighted log-probability (−4.464 → −4.432) and lower MRR@25 (0.497 → 0.470), even
among answers without a PubMed record (0.271 → 0.248). Chosen by MRR@25 instead, on a grid with each fold's choice made
without it (λ 0.5 to 0.6, b 60 to 70 across the folds), the ranker gets nearly three times the weight: the class
prior no longer overrules a clear spectral preference. The formula weight `a` moves MRR@25 by at most 0.001 over 1 to
4 and was held at its shipped value.

The external check, read once: CASMI 2022 transfer +0.014 [+0.001, +0.028], never seen with no reference left +0.015
[−0.001, +0.030], PubChem-only answers +0.052 [+0.029, +0.078] (70 up, 9 down); CASMI 2017 +0.017 [−0.001, +0.039].
The gain is on PubChem-only answers; annotated answers lose a little.

## Step 2: fragment evidence (tier 2)

[`fragment_probe.md`](fragment_probe.md) (the probe on the shipped score), [`fit_tier2_evaluation.json`](fit_tier2_evaluation.json),
[evaluation_fragments.md](evaluation_fragments.md); `fit.py --population evaluation --tier 2`.

- **The probe** (first 100 candidates under the shipped score, never-seen development molecules): the fragment term
  separates the answer from its same-formula rivals with a within-formula AUC of 0.75 (the ranker's term 0.82) and,
  added with weights fitted on the other folds, raised MRR@25 with the library off by +0.021 [+0.015, +0.027] (3,358
  molecules; PubChem-only answers +0.043, no reference left +0.035). The two carry different information.
- **The fit**, on tier 1's `mrr` score as a fixed offset: f 6.18 (5.88 to 6.51 across folds), l 1.32 (1.17 to 1.50).
- **Against tier 1 on the `mrr` weights**, development folds: GNPS timsTOF stress never seen +0.002 [+0.000, +0.004]
  board-like and +0.014 [+0.009, +0.018] library off; its PubChem-only answers +0.010 and +0.019; Public natural
  products never seen +0.007 [+0.002, +0.014]. Smaller than the probe: part of what fragments added to the shipped
  score, a larger ranker weight already gives.
- **The external check**, read once: CASMI 2022 transfer never seen with no reference left **+0.019 [+0.008, +0.030]**
  (81 up, 39 down); CASMI 2017 +0.011 [+0.001, +0.022].

## Step 3: analogue evidence (tier 3)

[`analogue_probe.md`](analogue_probe.md) (the probe on the tier-2 score), [`fit_tier3_evaluation.json`](fit_tier3_evaluation.json),
[evaluation_analogues.md](evaluation_analogues.md); `fit.py --population evaluation --tier 3`. Every dev reading hides
each molecule's own reference spectra from its analogue search (the evaluation's noref hide file), so the answer is never
its own analogue.

- **The probe** (first 100 tier-2 candidates, never-seen development molecules): the relatives separate the answer from
  its same-formula rivals with a within-formula AUC of 0.89, and added to the tier-2 score raised MRR@25 with the library
  off by +0.045 [+0.038, +0.051] pooled (PubChem-only answers +0.055, no reference left +0.045). Of the forms read, the
  closest relative weighed by its entropy similarity cubed (the archive's analogue_ap, with the entropy similarity) was
  kept: level with a smooth weighted mean overall, ahead on the two strata most like the board.
- **The fit**, on tier 2's score as a fixed offset: an 9.44 (9.06 to 9.84 across folds).
- **Against tier 2**, development folds: GNPS timsTOF stress never seen +0.009 [+0.006, +0.013] board-like and +0.065
  [+0.056, +0.073] library off, no reference left +0.079 [+0.046, +0.118]; Public natural products never seen +0.016
  [+0.007, +0.025]; Enveda natural products +0.001 [−0.014, +0.017].
- **The external check**, read once: CASMI 2022 transfer never seen with no reference left **+0.034 [+0.019, +0.050]**
  (106 up, 34 down); CASMI 2017 +0.029 [+0.010, +0.050]. CASMI 2022's molecules are a natural-product library outside
  the reference spectra: the gain is not the synthetic libraries of GNPS timsTOF stress finding their own relatives.

## What it costs

On Kaggle, tier 2 adds the fragmenting of each molecule's first 100 candidates: RDKit, about 1.1 ms a structure on one
process (fragments.py's docstring), about 40,000 structures for the hidden test's 400 molecules. In the dev runs the
whole tier-2 stage took 280 s for GNPS timsTOF stress's 8,033 molecules on 6 processes. Tier 3 adds the analogue index
over the reference file (about 10 s, 3 GiB resident), the search (about 10 ms a query spectrum on 4 threads: some 15 s
for the hidden test's spectra), the candidates' fingerprints, and the library molecules' structure table (22.5 MB) as
one more input; the reference file is already shipped for the library rule.

## Caveats

- **λ = 0.5 is a strong preference for well-documented candidates.** It was chosen on the assumed documentation mix of
  the hidden test (COCONUT's structures without a library spectrum: 79 % without a PubMed record). If the hidden test is
  better documented than that the choice is conservative; if worse, it costs.
- **The development folds' molecules that the ranker never saw are mostly GNPS timsTOF stress's** (2,124 of 3,135),
  with rough precursors and many synthetic products.
- **The tier-1 weights were chosen on a grid** (MRR_LAMBDAS × MRR_BS in fit.py), a coarse optimum of a flat surface.
- **The analogue term's gain on the development folds sits mostly in GNPS timsTOF stress**, whose synthetic libraries can
  hold close relatives of a molecule; the external check, a natural-product library outside the reference spectra, gains
  as much.
- **Every tier was fitted on the one above it held fixed**: tier 1's weights by MRR@25, then f and l on tier 1's score,
  then an on tier 2's. A joint fit was not tried.
- **The standard page** ([pipeline_readings.md](../evaluation/pipeline_readings.md)) has not been regenerated with these
  weights and tiers 2 and 3 yet.
