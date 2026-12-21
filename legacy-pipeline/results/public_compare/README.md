# The public 0.482 notebook's lists against ours, molecule by molecule (7 November 2026)

The user asked for a comparison of the molecules the public notebook (Roman Rozen's, run privately on our 609
GLACIER-clean would-be A and B dev molecules by the gap-public agent; `results/gap/public/` on branch `lab/gap-public`)
got right against ours, and for experiments on the patterns found. This page is the comparison; the experiments are in
[results/rankers/window/README.md](../rankers/window/README.md). Every number comes from the scratch script of this
session over `results/gap/public/{per_molecule.csv,submission_public.csv}`, P's prediction table (the ordinary class-2
table, `build/lab/stage-store/objects/03d13249…/outputs/predictions.parquet`, whose reconstructed ranks match P's
evaluation record on all 609 molecules), `build/benchmark/tier1_{answers,queries}.parquet` and RDKit over their SMILES;
the per-molecule table is [per_molecule.csv](per_molecule.csv).

**"Ours" is P** (`merge_rerank_combined3_regroup_top300_poolstruct`, kernel v16, public 0.404): its trees trained on
tier 2 only, so its class-2 reading on these molecules is out of sample (MRR 0.813). The champion (kernel v20, 0.420)
trained on these molecules and cannot be read on them; its cross-fit estimate adds about +0.03 to P on would-be A
(`results/gap/final/README.md`). The gap-public record calls P's reading "the champion's class-2 reading"; it is P's.
**Theirs is optimistic**: their models trained on Kaggle's train.parquet, which holds these spectra (`results/gap/public/README.md`).

## Where the first places differ

| | n | share would-be B | refs "0" | has an [M+Na]+ spectrum | peaks per spectrum (median) | collision energy (median eV) | answer's documentation (pop, median) |
|---|---:|---:|---:|---:|---:|---:|---:|
| both first | 328 | 0.30 | 0.11 | 0.34 | 38 | 37.5 | 6.2 |
| theirs first, ours not | 52 | 0.52 | 0.17 | 0.38 | 25 | 35 | 0.0 |
| ours first, theirs not | 123 | 0.43 | 0.25 | 0.18 | 37.5 | 50 | 1.95 |
| neither first | 106 | 0.49 | 0.49 | 0.21 | 35.5 | 60 | 1.1 |

All 609 are timsTOF; 98 % positive mode; no instrument, mode, mass-bin, halogen or COCONUT split separates the
groups by more than a few points.

- **The battleground is same-formula isomers.** Where they are first and we are not (52), our first guess has the
  answer's heavy-atom composition in 85 % and the answer sits at our rank 2 to 5 in 35 of 52. Where we are first and
  they are not (123), their first guess has the answer's composition in 82 %, with a Morgan Tanimoto to the answer of
  0.27 (median): a structurally distant isomer. Our documentation prior (pop) is what they lack: the answers we get
  and they miss are documented (pop median 1.95); the answers they get and we miss are undocumented (pop 0), and in
  several of them our first guess is a much more documented isomer (b1_2da258a1, b1_5ada727c, b1_897ea6c5,
  b1_a550909e, b1_ba644fa0, b1_bf86a2c3 in the table).
- **The lists share little.** The two top-25 lists overlap by 7 structures (median; metric keys). Their first guess
  is outside our 300-candidate scope for 95 of 609 molecules (36 of the 123 where we are first): their pool is the
  training structures plus COCONUT, ours the mass window. Our first guess is outside their 25 for 71.
  **Erratum (7 November 2026, pc-anatomy):** the 95 was a key mismatch in this session's script; matched by the
  scorer's metric key, their first guess is outside our 300 for 43 of 609 (566 are in P's 300; 596 of 609 in our
  pool), and the anatomy's section 3 has the counts (`results/pc/anatomy/README.md`). The same record finds the
  52 lists only about half explained by documentation: the leader is more documented in 15, less in 13, both at
  pop 0 in 19.
- **Fusion does not help.** The best of the two lists per molecule would read 0.882 (an oracle); reciprocal-rank
  fusion of the two lists reads 0.808 (k 5), 0.793 (k 20), 0.788 (k 60), below ours alone (0.813). Not servable in
  any case (their models trained on the dev spectra).

## By subset (MRR@25, rank-1 counts)

| subset | n | ours | theirs | theirs − ours | rank-1 ours / theirs |
|---|---:|---:|---:|---:|---|
| all | 609 | 0.813 | 0.734 | −0.079 | 451 / 380 |
| has an [M+Na]+ spectrum | 176 | 0.835 | 0.832 | −0.003 | 134 / 132 |
| no [M+Na]+ spectrum | 433 | 0.804 | 0.694 | −0.110 | 317 / 248 |
| [M+H]+ spectra only | 409 | 0.799 | 0.698 | −0.101 | 298 / 237 |
| one spectrum | 188 | 0.707 | 0.616 | −0.091 | 118 / 90 |
| two or three spectra | 257 | 0.842 | 0.761 | −0.081 | 197 / 168 |
| four or more spectra | 164 | 0.888 | 0.825 | −0.063 | 136 / 122 |
| peaks per spectrum under 25 | 203 | 0.794 | 0.759 | −0.035 | 147 / 136 |
| 25 to 40 | 124 | 0.806 | 0.711 | −0.095 | 90 / 71 |
| 40 and more | 282 | 0.829 | 0.726 | −0.104 | 214 / 173 |
| in COCONUT | 186 | 0.781 | 0.681 | −0.100 | 131 / 98 |

**Two patterns with a mechanism.** (1) On molecules with an [M+Na]+ spectrum they tie us (−0.003) while we lead by
0.11 elsewhere: our merge combines spectra with the [M+Na]+ weight 0.2 (`predict/merge_params.json`), theirs does not
down-weight them. (2) On spectra with few peaks they come closest (−0.035): with little fragment evidence our prior
decides, and it decides for the documented isomer.

## Where our scope has no answer at all

21 of the 609 answers are not among our 300 class-2 candidates (P's record says 31 "absent": 10 more are in the
table beyond rank 25). Theirs has 8 of the 21 within 25 (4 at rank 1); 13 are missed by both. **16 of the 21 have a
consensus precursor mass 10 to 20 ppm off the answer's exact mass** under the annotated adduct (15 of the 16 above
it, 15 of 16 single-spectrum molecules), outside our 5 ppm window and 10 ppm fill. The error is one-sided over the
whole set: 536 of 609 consensus masses read above the exact mass, median +1.67 ppm, 99th percentile +12.6. By band:

| consensus error, ppm | n | ours MRR | theirs MRR | answers absent from our 300 |
|---|---:|---:|---:|---:|
| [0, 1) | 142 | 0.874 | 0.768 | 3 |
| [1, 2) | 201 | 0.823 | 0.730 | 2 |
| [2, 3) | 147 | 0.840 | 0.781 | 0 |
| [3, 5) | 84 | 0.844 | 0.772 | 0 |
| [5, 10) | 19 | 0.582 | 0.534 | 0 |
| 10 and more | 16 | 0.000 | 0.075 | 16 |

The five absent answers within 2 ppm are b1_635b8d82, b1_6c297a4a, b1_a34a1be1 (0.9, 0.7 and 0.4 ppm; theirs rank 1, 1
and 7), b1_0e36d2eb and b1_e86405dc (1.2 and 1.7 ppm; theirs rank 1): large windows where S4's order did not keep the
answer among its 350 candidates.

**Where this leads** ([results/rankers/window/README.md](../rankers/window/README.md)): the tail beyond 5 ppm is a
property of the dev set's source (GNPS ToF rows) and is absent from the competition's test spectra (all 400 within
5 ppm of their library twins' structures), so a wider window cannot pay on the board; the one-sided +2 ppm bias is
shared by the test spectra and the Kaggle training library (timsTOF), and a calibration is the experiment.
