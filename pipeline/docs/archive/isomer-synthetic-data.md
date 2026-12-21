# Synthetic training data focused on same-formula isomers (design, 12 November 2026)

**The outcome (13 November 2026): no gain; neither run is shipped.** Tier 1 was level on CASMI 2022 transfer and lost
about 0.02 on Enveda natural products; the ranker's own cosine got worse, mostly on annotated answers, and the
PubChem-only answers did not gain. A small dose (90,000 isomers, `sim50`'s annotated exposure kept) was level on
CASMI 2022 transfer (−0.006) and still worsened the cosine, so the line of work ends. The readings:
[results/isomer_finetune](../results/isomer_finetune/README.md).

**The aim.** Teach the contrastive ranker to separate same-formula isomers by their spectra, with simulated spectra of
the isomers it currently confuses, including structures known only through PubChem.

**Why.** The ranker trained with simulated spectra of annotated structures took the public board from 0.264 to 0.348
([results/simulated_finetune](../results/simulated_finetune/README.md)). A second dose of the same data added nothing.
What is left is mostly lost among isomers:

- On CASMI 2022 transfer the answer is among the candidates for 98 % of molecules and among the 25 guesses for 67 %.
  For the 143 answers outside the 25, a median of 95 same-formula isomers score above the answer (65 % of all the
  candidates above it); on the ranker's cosine alone, a median of 110. Inside the 25 the median is 1.
- 71 % of the answers found but outside the 25 are known only through PubChem. No PubChem-only structure has ever been a
  training positive: every simulated structure was annotated, and every real one a library molecule.
- GLACIER separates isomers about as much as measured spectra do (on 4,906 library isomer pairs: median cosine 0.08
  simulated, 0.04 measured; rank correlation 0.53), so its isomer spectra carry the signal
  ([results/glacier/isomer_similarity.json](../results/glacier/isomer_similarity.json)).

## What the first selection taught (12 November 2026, evening)

A first selection without a natural-product filter (`results/glacier/isomers_selection_unfiltered.json`) chose 1.73
million isomers, mostly synthetic-looking: Ertl's natural-product-likeness (RDKit Contrib NP_Score) median −0.57, 31 %
above 0 ([isomers_np_likeness.json](../results/glacier/isomers_np_likeness.json)). The test's competitors are not:

| CASMI 2022 transfer, tier 1 with sim67 | natural-product-likeness, median | above 1 | annotated | PubChem-only | in the simulated data |
|---|---:|---:|---:|---:|---:|
| the 143 answers outside the 25 | 2.36 | 93 % | 31 % | 69 % | 26 % |
| the same-formula isomers above them (first 20 each) | 2.31 | 82 % | 87 % | 13 % | 76 % |

([competitors_np_likeness.json](../results/glacier/competitors_np_likeness.json),
[competitors_class.json](../results/glacier/competitors_class.json).) The ranker loses natural-product-like PubChem-only
answers, which it never saw as positives, to annotated isomers it trained on. So the new structures are
natural-product-like PubChem-only isomers (a floor of 1), batched with their annotated isomers, and as many of them as
the cap allows: in the first experiment an answer whose own structure was simulated gained most (+0.050 against
+0.024). The simulation of the first selection was stopped after 5,000 structures.

## The data

**Formula groups.** One group per formula of the existing simulated training molecules (the 815,502 structures of
`simulated_v1`, annotated, without a library spectrum, neutral, 157 to 1,159 Da): about 165,000 formulas. A group is
the formula's annotated structures (already simulated) and selected PubChem-only isomers (new).

**The candidates.** The isomer index's structures of the formula (`build/formula_to_isomer/index/`, one row per
formula and competition key) that carry none of the ranking stage's annotation flags and are not library molecules
(PubChem-only, as the ranking stage counts them), with no charge and no isotope label, that are not a benchmark key
or one of its aliases, and whose natural-product-likeness is at least 1 (1.68 million of 59.1 million, in 55,673
formulas). Library molecules stay out: they have measured spectra and include the trainer's validation molecules.

**Picking isomers by what the ranker confuses.** Per formula:

1. a seeded random sample of at most 256 candidates (the formula's PubChem-only isomers number a median of 31 but up
   to 43,424; the sample bounds the scoring);
2. each sampled candidate scored by the shipped ranker (`sim67`): its structure's cosine with the simulated spectra
   (35 eV) of at most 4 of the formula's annotated structures (a seeded sample), the highest of them. Four, not 16,
   because embedding a spectrum costs about 1/35 s of the box's CPU: 314,000 anchor spectra at 4 against 517,000 at 16. This is the ranking stage's own
   arithmetic (`isomer_rank/contrastive.cosines`), each formula taking the place of a molecule;
3. the 48 highest-scoring candidates (the isomers the ranker would put above the formula's own structures) and 16
   more at random from the rest of the sample, so that the set is not only the hardest.

**The limit per formula.** 64 PubChem-only isomers. With the floor most formulas hold few candidates (a median of 4;
44 at the 90th percentile), so the cap binds on crowded formulas only. Without a cap a few crowded formulas would
dominate.

**The selection** ([isomers_selection.json](../results/glacier/isomers_selection.json)): 714,928 isomers of 55,673
formulas, 642,161 chosen by confusion and 72,767 at random; natural-product-likeness median 1.38. Their best cosine
with an anchor's spectrum has a median of 0.45 (chosen by confusion) and 0.32 (at random), against 0.75 for an anchor's
own spectrum; 7.5 % of them outrank their formula's weakest anchor. The ranker sim67 scored them; 1.25 hours on the box.

**Simulation.** GLACIER, [M+H]+, QTOF, at 20, 35 and 60 eV, with `pipeline/glacier/bulk.py` as before: about 90 to
130 simulations a second on the box, so 1.5 to 2 hours an energy. The spectra become training rows exactly as
`simulated_v1`'s did: the three energies and their sum, each cleaned with `clean/peaks.py` and cut to the 100 peaks
the model reads. All three energies, not 35 eV alone: an independent review of the trainer change found that with
one energy the spectrum would tell the kind of answer. Every annotated structure has four spectra (20, 35, 60 eV and
the sum) and the trainer draws one at random, so three quarters of annotated positives would carry a spectrum no
PubChem-only structure ever has; the model could learn "not 35 eV, so not PubChem-only" and push PubChem-only answers
down on real spectra.

## The training

**What the batches hold now.** `sim50` cut half of the simulated batches at random and half by mass. Same-formula
structures share a mass, so a batch cut by mass already holds isomers, but few: an epoch reads a random 15 % of the
simulated molecules (8 % once the isomers are added), so a formula of 10 structures has one or two in it.

**Isomer batches** (the trainer's `simulated_groups`, `ranker.data.FormulaGroupSampler`). The half cut by mass is
drawn instead as whole formula groups: at most 16 structures of a formula, half of them PubChem-only where the formula
has enough of both kinds. Formulas are drawn without replacement with weight min(size, 16), so a structure of a small
formula is drawn about as often as at random. The groups are ordered by mass and cut into batches of 256, so a batch
holds about 16 groups of near-isobars and each spectrum is set against about 15 isomers' structures. The other half
stays random. The library's real spectra stay in batches of their own, as in `sim50`.

**Near-duplicates** (the trainer's `simulated_near_duplicates`). Within a batch, a pair of same-formula structures
whose simulated spectra are nearly the same (cosine above 0.9) is not counted as each other's negative: GLACIER cannot
tell them apart, and asking the ranker to would teach GLACIER's noise. Among `simulated_v1`'s structures, 5.7 % of the
same-formula pairs are such pairs, 1.38 million of them, involving 289,000 structures
(`pipeline/results/simulated_finetune/scripts/near_duplicates.py`, 0.01 Da bins). In `simulated_v2`, with the
isomers: 4.0 % of 56.8 million same-formula pairs, 2.27 million (1.38 million annotated with annotated, 333,000 mixed,
552,000 PubChem-only with PubChem-only), involving 485,000 structures
([near_duplicates.json](../results/simulated_finetune/near_duplicates.json)).

**The table** ([isomer_table.json](../results/simulated_finetune/isomer_table.json)): `simulated_v2`, 1,530,430
structures (815,502 annotated, 714,928 PubChem-only, every isomer kept), four spectra each, 6,121,720 rows.

**The trainer change** is `pipeline/results/simulated_finetune/trainer_change_isomers.patch` (it includes the first
experiment's change, `trainer_change.patch`), against the archive's commit 2879d1e as before. Both settings are off
by default: a run without them is the run it was.

**Two runs, one change each, against `sim50`** (Modal, about $4 to 5 each; to be approved before they run):

| run | data | batches |
|---|---|---|
| A | `simulated_v2`: `simulated_v1` plus the PubChem-only isomers | as `sim50`: half random, half cut by mass |
| B | the same | half random, half formula groups; near-duplicates not counted as negatives |

A against `sim50` reads "more varied data"; B against A reads "batches of isomers".

## What else to watch

- **Chemistry.** Most PubChem-only structures are screening-library compounds. Choosing them by what the ranker
  confuses with natural-product anchors keeps them near the test's chemistry. They are also the first PubChem-only
  training positives, which removes a possible shortcut (until now every positive was annotated or a library molecule).
- **Evaluation.** The list is chosen without any answer key, as the hidden test's molecules would be, so some answers of
  the evaluation datasets will be in it (47 % of CASMI 2022 transfer's answers are PubChem-only). Readings are split by
  whether the answer, and the answer's formula group, is in the data. The public board decides.
- **GLACIER's ceiling.** A measured spectrum matches its own simulation at a median cosine of 0.61 and its isomer's at
  0.05. The ranker learns GLACIER's view of what separates isomers.
- **The class prior.** The ranking stage gives PubChem-only candidates one third of the prior. A ranker that gets better
  at PubChem-only answers may call for that share to be read again.
- **Other formulas.** 35 % of the candidates above a missed answer have another formula; this data does not address
  them.

## Where it lives

`pipeline/glacier/isomers.py` (the selection), `pipeline/glacier/bulk.py simulate --structures` (the simulation),
records in `pipeline/results/glacier/`, data in `build/glacier/isomers/`. The training table:
`pipeline/results/simulated_finetune/scripts/isomer_table.py` (`simulated_v2.parquet` and its molecule table, with each
structure's formula and kind) and `near_duplicates.py` (the near-duplicate pairs), into `build/simulated_finetune/`.
