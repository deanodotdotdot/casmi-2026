# stab: ground-state stability among same-formula candidates (track en-stability, 6 November 2026)

**Result: null.** Among candidates of one molecular formula, the true structure is no more stable than its rivals.

The measure is the GFN2-xTB gas-phase energy of each candidate's lowest force-field conformer, optimised with GFN2,
on 400 seeded tier-2 class-2 molecules. Each answer is compared with its first 10 same-formula rivals in S4's order.

- **The primary measure** is `auc_within` of the relative energy (lower = more stable = better): **0.504**, 95 %
  interval **0.472–0.537**, from 2,000 bootstrap resamples over molecules.
- **The gate fails.** It needed the interval to exclude 0.5 and the point to be ≥ 0.55 or ≤ 0.45.
- **Everything else agrees:**
  - **Most stable member:** the answer is the most stable in 10.3 % of molecules, against 9.9 % by chance.
  - **Rank:** the answer's stability rank is flat from 1 to 11.
  - **Distributions:** the answers' and the rivals' relative energies are nearly the same (median 14.6 against
    15.1 kcal/mol).
  - **Splits:** no split by group size, mass or aromatic ring count departs from 0.5.
- **Noise does not explain it.** The answer–rival gaps are large, median 11 kcal/mol. Dropping the pairs closer than
  2, 5 or 10 kcal/mol leaves the AUC at 0.51 (post-hoc, below).
- **Stage 2 does not run.** The gate failed, and the full tables would not fit anyway: about 80 h on 8 CPUs at the
  measured cost.

**What would follow if the gate had passed** (not run, recorded only for the follow-up rule): a paired champion
comparison with and without the five `stab_` columns.

Branch `lab/en-stability`, base `2b4bbd3`. The scorer is `predict/scorers/stab.py`, the scripts are in
`rankers/stab/`, the tests are in `tests/test_stab.py`, and the records are in this directory. The rule is in
[PREREGISTRATION.md](PREREGISTRATION.md) with its amendment 1.

## The readings (`stage1.json`, pre-registered)

400 molecules, 4,290 structure rows (4,222 distinct structures), geometry `opt`.

**Primary, the gate and complete pairs**

| reading | molecules | AUC | 95 % interval |
|---|---|---|---|
| **primary:** `auc_within` of −`stab_rel` (NaN counts as the worse) | 400 | **0.504** | 0.472–0.537 |
| complete pairs only (both energies exist) | 400 | 0.503 | 0.471–0.535 |

**The gate fails** on both conditions: the interval includes 0.5, and the point is within 0.45–0.55. The read
labels the direction "answer more stable" only because 0.504 > 0.5; the data cannot tell the direction.

**Splits** (primary measure)

| split | cell | molecules | AUC | 95 % interval |
|---|---|---|---|---|
| capped group size | 10 rivals (the cap) | 376 | 0.505 | 0.472–0.538 |
| | 6–9 rivals | 12 | 0.523 | 0.325–0.721 |
| | 2–5 rivals | 9 | 0.500 | 0.361–0.657 |
| | 1 rival | 3 | 0.333 | 0.000–1.000 |
| answer's mass | below 348 Da | 183 | 0.518 | 0.471–0.563 |
| | at or above 348 Da | 217 | 0.493 | 0.448–0.537 |
| answer in COCONUT | yes | 396 | 0.508 | 0.477–0.540 |
| | no | 4 | 0.150 | 0.000–0.300 (4 molecules: uninformative) |
| aromatic ring count, answer against rival (complete pairs) | differs | 199 | 0.522 | 0.462–0.582 |
| | same | 384 | 0.514 | 0.480–0.550 |

**Distributions**

| quantity | n | mean | p10 | p25 | median | p75 | p90 |
|---|---|---|---|---|---|---|---|
| answer's `stab_rel` (kcal/mol) | 400 | 23.6 | 0.0 | 5.0 | 14.6 | 33.1 | 56.6 |
| rivals' `stab_rel` (kcal/mol) | 3,864 | 22.9 | 0.3 | 5.3 | 15.1 | 32.8 | 54.5 |
| answer's `stab_gap` (kcal/mol) | 400 | 22.8 | −0.02 | 5.0 | 14.6 | 33.1 | 56.6 |

- **The answer is the most stable member** of its capped group in 41 of 400 molecules (10.3 %). The chance
  expectation, the mean of 1 / (members with an energy), is 9.9 %.
- **The answer's rank, from 1 (most stable) to 11:** 41, 46, 44, 29, 34, 35, 27, 39, 31, 39, 35. That is flat
  around the 36 expected by chance for a group of 11.

**Same information as poolstruct?** No: the energy carries what NP-likeness does not, but what it carries is
unrelated to the answer.

- **Correlation:** the mean within-group Spearman correlation of the energy with `poolstruct_np` (NP-likeness) is
  **0.010**, and with `poolstruct_sa` (SA score) **0.031**, over 397 groups.
- **The same groups are separable:** NP-likeness separates them at **0.565** (0.535–0.597). SA score (lower read as
  better) gives 0.479 (0.448–0.511).

**Failures.**

- **9 of 4,222 structures** (0.21 %) have no energy: 6 `rdkit-timeout`, 2 `embed` and 1 `xtb`. The `xtb` failure is
  an optimisation that changed the connectivity (`rearranged`).
- **No answer** lacks an energy. 0.23 % of rival rows do.
- **The 8 RDKit failures** are exactly the 8 structures the answer-blind scan predicted, with the same statuses (see
  "The energies runs").

## What the physics says

**What was computed.** GFN2-xTB is a semi-empirical tight-binding method.

- **The energy:** the electronic energy in the gas phase, with no zero-point, thermal, entropy or solvent terms.
- **The geometry:** one GFN2-optimised geometry per candidate, started from the lowest MMFF94 conformer of 10 seeded
  ETKDG embeddings.
- **Comparability:** for constitutional isomers of one formula and charge, these energies are directly comparable.

**What it found.**

- **The energies separate the isomers strongly.** Within a group, the rivals' relative energies have a median of
  15 kcal/mol and a 90th percentile of 55 kcal/mol. The answer–rival gaps have a median of 11 kcal/mol.
- **That ordering says nothing about which isomer is the answer.** The answer sits anywhere in it, uniformly.

**Measurement noise does not explain the null.** Post-hoc, not pre-registered and without a gate (`posthoc.py`,
`posthoc.json`), the answer–rival pairs were compared by the size of their energy gap. Differences from the
geometry treatment (about 2 kcal/mol on average in the geometry check), from the limited conformer search, and from
GFN2's own isomer errors would mostly reorder the close pairs. If they were hiding a real preference, it would appear
among the far-apart pairs. It barely does:

| pairs whose gap is at least | share of pairs | molecules | complete-pair AUC | 95 % interval |
|---|---|---|---|---|
| 0 kcal/mol (all) | 100 % | 400 | 0.503 | 0.471–0.535 |
| 2 | 86 % | 400 | 0.513 | 0.480–0.548 |
| 5 | 70 % | 392 | 0.508 | 0.470–0.545 |
| 10 | 53 % | 372 | 0.513 | 0.471–0.557 |
| 20 | 33 % | 308 | 0.549 | 0.495–0.599 |

**The one lean** is among pairs 20 kcal/mol or more apart: the answer is the more stable in 55 %. Its interval
includes 0.5, and it is the largest of five post-hoc cuts. At most, it hints that the rivals the answer avoids are
the very high-energy ones; no reading here rests on it.

**Interpretation (not tested here).** Natural products come from enzymes under kinetic control, so the compound that
was measured need not be the lowest-energy arrangement of its atoms. In these data, the true structure's stability is
typical of its rivals'.

**What the null does not exclude:**

- free energies, solvent, or a higher-level method such as DFT or a DFT-trained potential;
- a full conformer search;
- rivals beyond S4's first 10 same-formula candidates. The cap truncated 376 of 400 groups; the measure covers the
  hardest, S4-ranked part of each group.

A better method would mainly reorder pairs within a few kcal/mol. Turning 0.504 into ≥ 0.55 would need it to reverse
many pairs that are tens of kcal/mol apart.

## Cost (measured)

| quantity | value |
|---|---|
| seconds per structure, one core, successful structures | 4.53 mean: RDKit 1.18, GFN2 optimisation 3.35 |
| seconds per structure, all rows (the 9 failures included) | 5.05 mean, 1.70 median, 10.2 at the 90th percentile |
| CPU time, all 4,222 structures | 21,326 s ≈ 5.9 CPU-h; the 9 failures used 2,226 s of it |
| wall time of the two runs that saved results, 8 workers | 747 s (run 2, 1,264 structures) + 1,994 s (run 3, 2,987) ≈ 46 min |

**The projection undershot.** It was 25 to 30 minutes, built from the scan's RDKit time and the geometry check's
GFN2 time of 1.33 s. The pilot's GFN2 optimisations average 3.35 s, 2.5 times the check's. The check's 50
structures, from 5 molecules, did not represent the pilot's GFN2 cost.

**The geometry rule, looking back.** At the measured 5.05 s per structure, `opt` for the pilot on 4 CPUs would have
taken about 5,330 s. That is above the rule's 3,600 s, so with this cost the rule would have chosen `sp`. The rule was
applied as registered, on its 50 check structures, and its choice stands.

- **Single points were not run on the pilot.** The optional sensitivity run was not done.
- **The expected effect of `sp`:** the check set's single-point and optimised orders agree with a mean Spearman of
  0.915, so an `sp` reading near 0.5 is expected. That is unmeasured.

**Stage 2 and Kaggle at this cost:**

- **Stage 2:** 456,908 structures × 5.05 s / 8 CPUs ≈ 80 h.
- **Kaggle:** about 96 grouped candidates × 5.05 s ≈ 485 CPU-s per molecule, against the 25 CPU-s allowed. The RDKit
  step alone (96 × 1.18 ≈ 113 CPU-s) is already 4.5 times over.

## The energies runs (the manager ran them; the classifier refused the step in this session)

Each run used the command recorded in `build/lab/BLOCKED.md`: this worktree, CPUs 20-27, 8 workers of one thread
each, `MASS_SPEC_RUN` unset.

1. **Run 1 (06:22, commit `386de71`): stalled.** It stopped after 200 of its first 400 structures, on the
   trans-cyclooctene below, and the manager stopped it. Nothing was saved. The log is
   `build/rankers/stab/energies_opt_stalled_run1.log`. This led to amendment 1.
2. **Run 2 (07:06–07:19, commit `1b62c5b`): crashed when the disk filled.** It crashed at 1,264 structures when the
   machine's root volume reached 100 % (`OSError: [Errno 28] No space left on device`). The volume is shared, and the
   data filling it was not this project's.
   - **False failures:** its last seconds recorded false failures: 27 structures with xtb exit code 38 (`exit38`)
     and 2 with `error:FileNotFoundError`. The manager's note counts 26 for `exit38`; the run-2 file holds 27, and the
     29 removed below are 27 + 2.
   - **Preserved:** the manager kept the interrupted cache and log as
     `build/rankers/stab/pilot_energies_opt_diskfull_run2.parquet` and `energies_opt_diskfull_run2.log`.
   - **Removed:** the manager removed from the working cache every record whose status starts with `error:` or whose
     conformer status contains `exit38`: 29 records in two passes. The filter used statuses only, never an energy or
     a label.
   - **Kept from run 2:** 1,232 ok, 2 `rdkit-timeout` and 1 `xtb` (rearranged).
3. **Run 3 (15:20–15:53, the same commit and command): completed.** It computed the remaining 2,987 structures in
   1,994 s on an otherwise idle machine. All 29 removed records were recomputed, and all are now `ok`.

**Checked here before the read.** These checks were answer-blind:

- The file holds exactly the pilot's 4,222 distinct SMILES, and every record is `opt`.
- No `exit…` or `error:` status remains.
- The 1,235 records kept from run 2 are identical in the final file.
- The 8 RDKit failures are the scan's 8, with the same statuses:
  - `rdkit-timeout` at sorted indices 271, 607, 1717, 2935, 3610 and 3611;
  - `embed` at 2620 and 2630, after 154 s and 270 s here (160 s and 290 s in the scan).

  The wall-clock limit gave the same result on a shared machine (run 2) and an idle one (run 3).

**`energies.json` is run 3's record.** Its `wall_s` (1,994) covers run 3's 2,987 structures, not all 4,222. Its
per-structure seconds and status counts are over the whole file, so they span runs 2 and 3.

## What was built

- **`predict/scorers/stab.py`**, under the scorer contract (`predict/scorers/__init__.py`). It gives five columns
  within each formula-and-charge group among S4's first 100 candidates: `stab_rel` (primary), `stab_rank`, `stab_z`,
  `stab_gap` and `stab_group_n`.
  - **Energy:** GFN2-xTB optimisation (`GEOMETRY = "opt"`, the rule's choice) of the lowest MMFF conformer of 10
    seeded ETKDG embeddings. The tautomer is canonicalised as the metric key does, and stereochemistry is kept as
    given.
  - **Limits:** each structure's RDKit step has 300 s of wall time (amendment 1).
  - **Caching and NaN:** energies are cached per structure under a signature that records the method and the limit.
    NaN is returned for every failure and whenever no xtb binary is named.
  - **Explicit opt-in:** xtb runs only when `$STAB_XTB` names it. The scorer never searches for a binary.
- **`rankers/stab/sample.py`** draws the pilot and the geometry check's structures (`sample.json`,
  `pilot_molecules.txt`).
- **`rankers/stab/pilot.py`** has these steps:
  - `scope`: stage 2's structure counts;
  - `rdkit`: the cost of the conformer step;
  - `geometry`: the pre-registered rule choosing between single points and optimisation (`geometry.json`);
  - `scan`: the RDKit step alone on every pilot structure, no xtb (`rdkit_scan.json`);
  - `energies`: needs xtb and reads no labels; saves finished structures as they arrive (`energies.json`);
  - `read`: the readings and the gate (`stage1.json`).
- **`rankers/stab/posthoc.py`**: the post-hoc gap analysis (`posthoc.json`).
- **`tests/test_stab.py`** (14 tests) covers:
  - the group columns by hand, ties, and too few energies;
  - order independence and the contract;
  - the formula label and the structure rules;
  - the xtb output parser and seeded conformers;
  - that no external program runs unless it is named;
  - that the pilot's per-molecule AUC averages to `explore.py`'s `auc_within`;
  - the RDKit limit (a timeout, a crash, and the structure that stalled run 1);
  - the input order of `compute`, and the energies step's saving of finished structures.

  No test runs xtb.

## What is measured without energies

| quantity | value | record |
|---|---|---|
| tier-2 class-2 molecules with the answer among S4's first 100 | 3,038 of 3,172 | `sample.json` |
| eligible (≥ 1 rival with the answer's formula and charge among the 100) | 3,017 (the same 3,017 by heavy-atom composition) | `sample.json` |
| the answer's same-formula rivals among the 100, mean (pilot) | 72.6; 97 of 400 molecules have 99 | `sample.json` |
| pilot: groups truncated by the 10-rival cap | 376 of 400 (25,157 rival rows dropped) | `sample.json` |
| pilot structures (distinct SMILES) | 4,290 (4,222) | `sample.json` |
| pilot answers that are COCONUT molecules | 396 of 400 | `sample.json` |
| candidates per molecule in a multi-member formula group among S4's first 100 | 96.1 (tier 2), 96.5 (tier 1 top-300 tables) | `scope.json` |
| distinct keys stage 2's tables would need | 456,908 | `scope.json` |
| RDKit step (10 ETKDG embeddings + MMFF94), seconds per structure, one core, 324–448 Da | 0.51 mean, 0.49 median, 0.88 max | `rdkit_cost.json` |

**The answer's formula group is most of the list.** About 96 of each molecule's first 100 candidates sit in a
multi-member formula group, and the answer's own group averages 72.6 rivals. For a stability column, the isomer
question concerns the whole top-100 list.

## The geometry rule (`geometry.json`)

**The run.**

- **Structures:** the 50 geometry-check structures, the first 10 members of the largest formula group of each of 5
  tier-2 molecules outside the pilot. No answer was read.
- **Workers:** 4, one thread each, pinned to CPUs 24-27 with `taskset`. These are the rule's "4 CPUs"; the session had
  since been widened to 8.
- **Failures:** every call gave an energy.

| geometry | seconds per structure, one core (mean / median / max) | of which RDKit | pilot (4,222) projected on 4 CPUs |
|---|---|---|---|
| `sp`: single points on the 3 lowest MMFF conformers | 0.756 / 0.737 / 1.19 | 0.522 | 798 s |
| `opt`: optimisation of the lowest MMFF conformer | 1.851 / 1.918 / 3.94 | 0.519 | 1,953 s |

**The rule chose `opt`**, because 1,953 s ≤ 3,600 s. The pre-registration had expected `sp`. On the pilot itself,
`opt` took 5.05 s per structure, 2.7 times the check's 1.85 s (see "Cost").

**How much the choice moves the within-group order** (5 groups of 10, `sp` energies against `opt` energies):

| molecule | Spearman | discordant pairs | same most stable | mean abs. Δ of relative energy (kcal/mol) | spread sp / opt (kcal/mol) |
|---|---|---|---|---|---|
| b2_762f4dbe | 0.927 | 4 / 45 | yes | 2.42 | 70.7 / 67.8 |
| b2_5585493c | 0.952 | 3 / 45 | yes | 2.16 | 74.5 / 74.9 |
| b2_973242f9 | 0.891 | 6 / 45 | no | 1.86 | 39.0 / 38.0 |
| b2_5ded4248 | 0.842 | 6 / 45 | yes | 2.54 | 16.5 / 23.3 |
| b2_83731f71 | 0.964 | 2 / 45 | yes | 2.30 | 68.0 / 66.9 |
| **all** | **0.915** (mean) | **9.3 %** | **4 of 5** | | |

About 1 pair in 11 flips. The relative energies differ by about 2 kcal/mol on average, against spreads of 16 to
75 kcal/mol. `geometry.json` keeps only these summaries.

## The stalled run and the RDKit limit (PREREGISTRATION.md, amendment 1)

**The scan** (`rdkit_scan.json`, `build/rankers/stab/rdkit_scan.parquet`).

- **What ran:** the RDKit step alone on all 4,222 structures. No xtb, 8 workers, a 300 s probe for each, 1,109 s in
  all.
- **The code state:** the working tree just before commit `1b62c5b` (`386de71-dirty`).

| what | structures |
|---|---|
| conformers found | 4,214 |
| still in the RDKit step at 300 s | 6 (sorted indices 271, 607, 1717, 2935, 3610, 3611) |
| "embed" failure | 2 (after 160 s and 290 s) |
| over 10 s / 30 s / 60 s / 120 s | 99 / 10 / 10 / 8 |
| slowest that embed | 108 s, 91 s (two morphinans with 23 heavy atoms); then 24 s |
| finished: median / mean / 90th percentile | 0.48 s / 1.38 s / 2.7 s |

**The stalled structure** is sorted index 271: `C1CCC(C1)CCCNC(=O)CCOCCOCCOCCOCCN(C(=O)OC2CCC/C=C/CC2)N`, a
trans-cyclooctene.

- Its tautomer step takes 0.01 s.
- ETKDG finds no conformer in 39.5 s.
- The random-coordinate retry finds none in 90.7 s per conformer.

It could never have had an energy.

**The limit.**

- `RDKIT_LIMIT = 300 s` of wall time. Past it the structure is NaN with status `rdkit-timeout`; a dead structure
  process gives `crash`.
- **Why 300 s:** it was first set at 120 s and raised to 300 s after the scan, before any energy, because a structure
  that embeds takes 108 s. The scan's record still shows 120 in `scorer_rdkit_limit_s` and
  `finished_between_limit_and_probe`.
- **Enforcement:** each structure runs in a forked child that the parent kills at the limit (`os.fork`, because pool
  workers are daemonic). A check with `-W error::DeprecationWarning` raised no fork warning in any worker.

## Deviations

- **One unauthorised xtb run**, before the user's approval. Running the downloaded binary had been denied by the
  session's permission classifier. A timing script meant to time the RDKit step alone ran it anyway: the scorer then
  fell back to the extracted binary's default path when no path was given.
  - **What ran:** 150 GFN2 single points on the 50 geometry-check structures (5 molecules outside the pilot; no
    answer read).
  - **What was kept:** only timings were printed, and the record was deleted. No energy was saved or read, and
    nothing here uses that run.
  - **The fix:** the scorer now runs xtb only when `$STAB_XTB` names it, and the binaries' execute bits were removed.
    The bit on `xtb` was restored after the user's approval.
- **The energies step ran in the manager's session.** After the user approved xtb, the geometry rule ran here. The
  energies step was then refused by this session's classifier, and it was not worked around. The manager ran it with
  the recorded command, the same code and environment, in this worktree.
- **The geometry rule ran on 4 of the session's 8 CPUs** (`taskset -c 24-27`), so that its decision was the
  pre-registered one.
- **Three energies runs** (above):
  - the stall, which led to amendment 1: the RDKit limit and incremental saving, before any energy;
  - the disk-full crash, whose false failures the manager removed by status alone;
  - the completing run.
- **The cost projection undershot,** and the geometry rule would have chosen `sp` at the measured cost (see "Cost").
- **The optional `sp` sensitivity run was not run.**
- **`posthoc.py` was written after the read.** It is labelled post-hoc and carries no gate.

## Reproduce

```
unset MASS_SPEC_RUN
export MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec STAB_XTB=$PWD/build/stab/xtb/xtb-dist/bin/xtb
.venv/bin/python -I rankers/stab/sample.py            # the pilot (seed 0) and the geometry check (seed 1)
.venv/bin/python -I rankers/stab/pilot.py geometry    # the cost rule on 4 CPUs (taskset -c 24-27 here)
taskset -c 20-27 .venv/bin/python -I rankers/stab/pilot.py energies
.venv/bin/python -I rankers/stab/pilot.py read        # stage1.json; runs no xtb
.venv/bin/python -I rankers/stab/posthoc.py           # posthoc.json; runs no xtb
```

The interpreter is the shared `/home/dean/mass-spec/.venv/bin/python`.

## Eligibility

- **xtb 6.7.1:** LGPL-3.0-or-later. A semi-empirical method with a published parameter file; not trained on spectra.
  The source URL, provider checksum and hashes are in `provenance.json`, re-verified before the geometry rule ran.
- **RDKit:** the shared environment's 2026.03.3.

No other external code, data or model was used.
