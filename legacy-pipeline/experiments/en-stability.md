# en-stability

## Hypothesis

Among same-formula candidates the true structure tends to be the thermodynamically more stable one, so a relative ground-state energy (semi-empirical or machine-learned potential) separates the answer from its isomers and adds to the champion re-ranker.

## Outcome

**Null: the true structure is no more stable than its same-formula rivals.**

The pre-registered stage 1 (`results/rankers/stab/PREREGISTRATION.md`, with amendment 1) used GFN2-xTB 6.7.1
gas-phase energies of GFN2-optimised geometries. It covered 400 seeded tier-2 class-2 molecules, comparing each answer
with its first 10 same-formula rivals in S4's order. 4,222 structures were computed; 9 have no energy, none of them an
answer.

- **The gate fails.** `auc_within` of the relative energy is **0.504** (95 % interval 0.472–0.537, 2,000 bootstrap
  resamples over molecules). The gate needed the interval to exclude 0.5 and the point to be ≥ 0.55 or ≤ 0.45.
- **Everything else agrees:**
  - complete pairs: 0.503;
  - the answer is the most stable member in 10.3 % of molecules, against 9.9 % by chance;
  - the answer's stability rank is flat from 1 to 11;
  - the answers' and the rivals' relative energies match (median 14.6 against 15.1 kcal/mol);
  - no split by group size, mass or aromatic ring count departs from 0.5.
- **Noise does not explain the null** (post-hoc, no gate). The answer–rival gaps have a median of 11 kcal/mol.
  Pairs at least 2, 5 or 10 kcal/mol apart still give about 0.51. Only pairs at least 20 kcal/mol apart lean, at
  0.549 (0.495–0.599): the interval includes 0.5, and it is one of five cuts.
- **The energy is unrelated to poolstruct.** Its within-group Spearman correlation is 0.01 with NP-likeness and 0.03
  with SA score. NP-likeness itself separates the same groups at 0.565.
- **Stage 2 did not run.** The gate failed, and at the measured cost it would not fit anyway:
  - **The pilot's cost:** 5.05 CPU-s per structure, 5.9 CPU-h for the pilot.
  - **Stage 2:** about 80 h on 8 CPUs.
  - **Kaggle:** about 485 CPU-s per molecule, against the 25 allowed.

**How the run went.**

- **Who ran what:** the geometry rule chose optimisation on a 50-structure check whose GFN2 cost turned out 2.5 times
  lower than the pilot's. The energies step was run by the manager, because this session's permission classifier
  refused it.
- **Three runs:** a stall on a trans-cyclooctene that RDKit cannot embed, which led to amendment 1's 300 s RDKit
  limit; a crash when the shared disk filled, whose 29 false failures the manager removed by status alone; and the
  completing run.
- **Earlier:** one unauthorised xtb run, before approval, is disclosed in the README. Nothing uses it.

## Evidence

- **Records:** `results/rankers/stab/README.md`, `stage1.json`, `posthoc.json`, `energies.json`, `geometry.json`,
  `rdkit_scan.json`, `PREREGISTRATION.md`, `sample.json`, `scope.json`, `rdkit_cost.json` and `provenance.json`.
- **Energies:** `build/rankers/stab/pilot_energies_opt.parquet` (untracked).
- **Code:** `predict/scorers/stab.py`, `rankers/stab/` and `tests/test_stab.py`.

## Revisit when

- **An isomer energy of a different kind becomes affordable.** That means a free energy with solvent, at DFT level or
  from a DFT-trained potential, with a conformer search, cheap enough for about 4,000 structures. Then re-read the
  same 400 molecules under the same rule. Expect little: GFN2's order already leaves the answer typical, even among
  pairs 10 kcal/mol apart.
- **Candidates come from a de novo generator** rather than databases. A strain or energy filter against very
  high-energy rivals is the only use the data hint at (the post-hoc ≥ 20 kcal/mol cut, 0.549, not significant).
- **Not as a re-ranker column** for the current candidate pool: it is a null at stage 1 and 19 times over the Kaggle
  budget.

## Completion receipt

Recorded by `lab finish` at commit `3dead4291feb998641537c64e713a5a865878e66` (`experiments/en-stability.result.json`).

- `/home/dean/mass-spec-en-stability/results/rankers/stab/stage1.json` — SHA256 `a8cfee9032378d712e478ebac6761d7a660272f227d5db757b27f10455917442`
- `/home/dean/mass-spec-en-stability/results/rankers/stab/energies.json` — SHA256 `ba3ebc297ebb9960047cbea6a3ef813b58e9e87ec2ffef5c05c289ae1d2af30b`
- `/home/dean/mass-spec-en-stability/results/rankers/stab/posthoc.json` — SHA256 `892c7de222169951f938e274737cd7e278e1856281dce915c6039e02c46fbae4`
- `/home/dean/mass-spec-en-stability/results/rankers/stab/geometry.json` — SHA256 `d0e24678595026f761b0f1fcb2f6d97726e29465fc9ca88884e11a49882dc756`
- `/home/dean/mass-spec-en-stability/results/rankers/stab/rdkit_scan.json` — SHA256 `e2ddd782bd15c8742543768f9951410b4778b96ca13486bc0290d24f374c6760`
- `/home/dean/mass-spec-en-stability/results/rankers/stab/PREREGISTRATION.md` — SHA256 `27a5d0fdcf81d99d769ee36776f9b05ac7fdc13a07fee332bc6f1eac886f8a4a`
- `/home/dean/mass-spec-en-stability/results/rankers/stab/README.md` — SHA256 `43302540d1d2ae8c3fb65457d026fb9546d9ccc18a81d4fc5c83f930a2d1d71c`
- `/home/dean/mass-spec-en-stability/build/rankers/stab/pilot_energies_opt.parquet` — SHA256 `0f43cd901a5a01ac4ababd4d05afb1ba73d6c1bac006a67d08fce8944eb1b3b5`
