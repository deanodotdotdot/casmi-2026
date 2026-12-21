# The ranker trained with simulated same-formula isomers (13 November 2026)

**The answer: no gain. No run is shipped; `sim67` stays; the line of work ends.** Adding 714,928 simulated PubChem-only isomers to the
simulated training data left tier 1 level on CASMI 2022 transfer. It made the ranker's own cosine worse there and on
Enveda natural products, and it did not lift the PubChem-only answers it was aimed at. A small dose that kept `sim50`'s annotated exposure (`iso10`, below) was no better.

## The question

The ranker trained with simulated spectra of annotated structures (`sim50`, [simulated_finetune](../simulated_finetune/README.md))
took the public board from 0.264 to 0.347. What it still misses, it mostly loses among same-formula isomers, and most of
those misses are PubChem-only answers, a kind no simulated or real training positive had ever been. Would simulated
spectra of natural-product-like PubChem-only isomers, batched with their annotated isomers, teach it to separate them?
The design: [isomer-synthetic-data.md](../../docs/isomer-synthetic-data.md).

## What was built

| step | what | where |
|---|---|---|
| the selection | per formula of the simulated training structures, PubChem-only isomers with an Ertl natural-product-likeness of at least 1, the 48 the shipped ranker confuses most with the formula's annotated structures and 16 at random: 714,928 isomers of 55,673 formulas | [`pipeline/glacier/isomers.py`](../../glacier/isomers.py), [isomers_selection.json](../glacier/isomers_selection.json) |
| the simulations | GLACIER, [M+H]+, QTOF, at 20, 35 and 60 eV; every isomer simulated at every energy; about 5 hours on the box | `build/glacier/isomers/simulations/` |
| the training table | `simulated_v2`: `simulated_v1`'s 815,502 annotated structures and the 714,928 isomers, each with the same four spectra (the three energies and their sum) | [`isomer_table.py`](../simulated_finetune/scripts/isomer_table.py), [isomer_table.json](../simulated_finetune/isomer_table.json) |
| the near-duplicates | same-formula pairs whose 35 eV simulated spectra have a cosine above 0.9: 2.27 million, 4.0 % of the pairs | [`near_duplicates.py`](../simulated_finetune/scripts/near_duplicates.py), [near_duplicates.json](../simulated_finetune/near_duplicates.json) |
| the trainer | the first experiment's trainer plus isomer batches (half of each epoch's simulated molecules drawn as whole formula groups of at most 16, half of them PubChem-only where possible) and near-duplicates left out of the negatives, both off by default | [trainer_change_isomers.patch](../simulated_finetune/trainer_change_isomers.patch) (on a copy at `2879d1e`) |

An independent review of the trainer change before launch found one shortcut and two smaller faults, all fixed before
the runs. The shortcut: with a 35 eV spectrum alone for the isomers, a 20 eV, 60 eV or summed spectrum would have told
the model its answer was annotated. So every isomer was simulated at all three energies. The smaller faults: a NaN
gradient under the mask with a learned temperature (these runs do not learn it), and near-duplicate partners drawn as
curriculum negatives.

## The runs (Modal, one A100 each)

| run | what it trains on | batches of simulated spectra | hours | billed |
|---|---|---|---:|---:|
| `isoA` | real spectra plus `simulated_v2`, half of each epoch's molecules (124,760 of 1,530,173 each epoch) | as `sim50`: half random, half cut by mass | 1.65 | $4.78 |
| `isoB` | the same | half random, half formula groups; near-duplicates not negatives | 1.60 | $4.60 |

Both: 30 epochs, 29,280 steps, the same settings and seed as `sim50`; the final checkpoints are read, as for `sim50`.
Records: [isoA.json](isoA.json), [isoB.json](isoB.json). A smoke run of `isoB` cost $0.04. The experiment's limit was
$20; it cost $9.42 (Modal's bill). On the trainer's validation molecules (3,000 library molecules) the last epochs read
0.708 (isoA) and 0.711 (isoB); that set cannot show an isomer gain. In `isoB` the simulated batches' loss was about
twice `isoA`'s before the curriculum (0.43 against 0.23 at epoch 16): the isomer batches were harder, as intended. In
the curriculum's epochs, with hard negatives in both runs, the two were level (0.54).

## The readings

Every checkpoint read with the shipped tier-1 weights (fitted for `sim67`), paired by molecule against `sim50`
([comparison.md](comparison.md), [comparison.json](comparison.json); `scripts/compare_checkpoints.py` of
simulated_finetune with `--isomers`). MRR@25 [95 % interval].

| | molecules | `sim50` | isoA − sim50 | isoB − sim50 |
|---|---:|---:|---|---|
| **CASMI 2022 transfer, tier 1 board-like** | 468 | 0.328 | +0.003 [−0.012, +0.018] | −0.002 [−0.018, +0.014] |
| … PubChem-only answers | 218 | 0.210 | +0.011 [−0.002, +0.025] | +0.004 [−0.015, +0.024] |
| … answer among the new isomers | 80 | 0.144 | −0.000 [−0.012, +0.011] | +0.016 [−0.013, +0.051] |
| CASMI 2022 transfer, the ranker alone | 468 | 0.234 | −0.031 [−0.052, −0.011] | −0.021 [−0.043, +0.001] |
| … PubChem-only answers | 218 | 0.260 | −0.027 [−0.060, +0.004] | −0.018 [−0.051, +0.016] |
| … annotated answers | 250 | 0.211 | −0.034 [−0.061, −0.009] | −0.024 [−0.051, +0.005] |
| **Enveda natural products, tier 1 board-like** | 171 | 0.808 | −0.022 [−0.043, −0.004] | −0.019 [−0.041, +0.001] |
| Enveda natural products, the ranker alone | 171 | 0.346 | −0.061 [−0.105, −0.021] | −0.046 [−0.089, −0.009] |
| CASMI 2017, never seen by final30, tier 1 | 49 | 0.530 | +0.006 [−0.035, +0.052] | +0.003 [−0.051, +0.054] |
| CASMI 2017, never seen by final30, the ranker alone | 49 | 0.204 | +0.012 [−0.028, +0.065] | +0.067 [+0.013, +0.128] |
| TIMS Bench plant standards, tier 1 | 17 | 0.863 | +0.034 [−0.078, +0.167] | −0.047 [−0.123, +0.000] |

What the readings say:

- **The ranker's own cosine got worse,** by 0.02 to 0.06 on CASMI 2022 transfer and Enveda natural products, and the
  loss falls mostly on annotated answers. A likely cause: 715,000 PubChem-only positives taught the ranker that
  natural-product-like PubChem-only structures can be answers, and most of any molecule's candidates are PubChem-only.
  Two other things may add to it: each annotated simulated structure was seen half as often as in `sim50`, and
  GLACIER's view of what separates isomers may not be the measured one.
- **The target did not move.** PubChem-only answers did not gain on the cosine. The 80 answers whose own structure got
  simulated spectra in training did not gain either (+0.016 [−0.013, +0.051] in isoB), whereas `sim50`'s answers in its
  simulated list gained +0.050.
- **Tier 1 hides most of the loss on CASMI 2022** (the prior and the formula term carry it) **but not on Enveda**, the
  closest set to the hidden test, where both runs lose about 0.02.
- **Isomer batches against random batches** (isoB against isoA): no clear difference. B lost less on the ranker alone
  and gained on CASMI 2017's 49 never-seen molecules, but neither is better than `sim50`.

Not read: Public natural products and GNPS timsTOF stress (over 30 minutes a checkpoint each), and a board forecast.
With CASMI 2022 transfer level and Enveda natural products down, neither would change the decision.

## Caveats

- The tier-1 weights were fitted for `sim67`. A checkpoint whose cosines are spread differently is mis-weighted, but the
  ranker-alone reading has no weights and shows the loss too.
- One run per arm, one seed; no run was repeated with another seed. The intervals are over molecules, not over
  training runs.
- What was not tried: a smaller dose of isomers that keeps the annotated exposure of `sim50`, and isomers as negatives
  only (structures without spectra), which would teach separation without adding PubChem-only positives.

## The small dose (`iso10`, 13 November 2026)

Whether the loss came from the dose. `sim50`'s recipe with a seeded random 90,000 of the 714,928 isomers added
(9.9 % of the simulated molecules; [`isomer_subset.py`](../simulated_finetune/scripts/isomer_subset.py),
[simulated_v3.json](../simulated_finetune/simulated_v3.json)), and the simulated share of each epoch raised from 0.5
to 0.5262 so that each annotated structure is seen as often as in `sim50` (about 124,760 a epoch). Batches as in
`sim50` and `isoA`. Launched 17:15.

**The rule, written before the run:** promising if, against `sim50` with the shipped weights, CASMI 2022 transfer
tier 1 board-like gains more than +0.01 (point estimate; the size that would justify a board check) and Enveda
natural products tier 1 board-like does not fall below −0.01. Otherwise this line of work ends.

**The result: not promising; the line of work ends.** Against `sim50` ([iso10/comparison.md](iso10/comparison.md);
record [iso10.json](iso10.json), 1.60 hours; validation `rest` 0.724 at the last epoch):

| | molecules | iso10 − sim50 | isoA − sim50 |
|---|---:|---|---|
| **CASMI 2022 transfer, tier 1 board-like** (the rule: above +0.01) | 468 | −0.006 [−0.021, +0.008] | +0.003 [−0.012, +0.018] |
| … PubChem-only answers | 218 | +0.002 [−0.015, +0.021] | +0.011 [−0.002, +0.025] |
| CASMI 2022 transfer, the ranker alone | 468 | −0.023 [−0.041, −0.005] | −0.031 [−0.052, −0.011] |
| … PubChem-only answers | 218 | −0.030 [−0.053, −0.006] | −0.027 [−0.060, +0.004] |
| **Enveda natural products, tier 1 board-like** (the rule: not below −0.01) | 171 | −0.008 [−0.027, +0.008] | −0.022 [−0.043, −0.004] |
| Enveda natural products, the ranker alone | 171 | −0.007 [−0.050, +0.032] | −0.061 [−0.105, −0.021] |
| CASMI 2017, tier 1 board-like | 164 | +0.004 [−0.015, +0.023] | −0.004 [−0.027, +0.018] |

The first condition fails. The small dose costs less than the full one on Enveda natural products, so the dose
explains part of `isoA`'s loss there. But even 90,000 isomers made the ranker's cosine worse on CASMI 2022 transfer,
on its PubChem-only answers too: simulated PubChem-only isomers as training positives do not teach this ranker what
the test needs. (Too few CASMI 2022 answers are among the 90,000 for that stratum to be read.)

## Cost

$9.42 billed for the smoke run, `isoA` and `isoB`; `iso10` about $5 (its last hour not yet billed when this was
written; the clock's upper bound for the whole experiment is $14.65). The limit set for the experiment was $20.
