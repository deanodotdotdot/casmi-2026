# The pipeline on the evaluation datasets, as it was submitted (11 November 2026)

**A dated record.** This is the page as it was written for the pipeline of 11 November 2026: the isomer stage's fixed
cut of 20 formulas and the ranking weights of that day (tier 0: a 3.6447, λ 0.093; tier 1: a 1.5915, λ 0.0119, b
24.4288). The two submissions on the public board (0.188 and 0.264) and the shuffle probe ran this pipeline, so its
comparison with the board stands here. The pipeline has changed since: the current reading is
[pipeline_readings.md](../../pipeline_readings.md), which also sets the current pipeline against this one. "The
current pipeline" below means the pipeline of 11 November 2026. The commands under "Reproduce" now run the current
pipeline; this page's runs were made at commit `a1d2299`.

11 November 2026. The current pipeline, tier 0 and tier 1 of the ranking stage with the shipped weights, run over the
six [evaluation datasets](../../README.md) (build `1bf0c7c7a888f90f`): 12,185 molecules in the default three-spectrum view,
and the one- and eight-spectrum views of the three small sets. Every figure here is measured for this page and is in
[`pipeline_readings/summary.json`](summary.json) unless it is marked **(legacy: path)** or
**(board)**; [`pipeline_readings/per_molecule.csv`](per_molecule.csv) has one row per molecule and
view. Nothing was fitted or tuned on these datasets. MRR@25 throughout; intervals are 95 % bootstraps over molecules.

## Summary

- **CASMI 2022 is the first local set that reproduces the public board.** Read as a hidden-test molecule would be, it
  gives tier 0 0.215, tier 1 0.302 and the answer among the 25 guesses for 61.5 %. The board gave 0.188, 0.264 and
  about 54 %. One factor, 0.88, maps all three within 1 %. Every other set, old or new, misses by 37 to 80 %.
- **It also orders methods as the board does.** On its molecules that are new to our libraries, our tier 1 reads
  0.207 where the archived pipeline's same-ranker stage read 0.198 and its later versions 0.297 and 0.331; the boards
  were 0.264, 0.253, 0.359 and 0.387.
- **The archived ranker was trained on 8,338 of the 12,185 molecules.** On molecules it trained on it reads 0.2 to
  0.35 higher than on molecules it never saw, at every level of documentation. Tier-1 figures on the two large sets
  cannot be taken at face value; the datasets record this exposure as unknown.
- **The ranker helps poorly documented answers and hurts famous ones, on every set.** Never-seen molecules: +0.26
  with no PubMed record, +0.15 with 1 to 9, +0.03 with 10 to 99, −0.19 with 100 or more.
- **The board's misses need not be molecules in no database.** On CASMI 2022, 96 % of the answers are among the
  candidates and only 61.5 % reach the 25. The misses are PubChem-only answers lost among their isomers. The earlier
  reading of the shuffle probe (28 to 40 % of the test in no database) was probably too high; about 12 % fits.
- **The library rule gets worse when more spectra are offered.** On the Enveda set, three spectra in place of one
  lower its reading by 0.063, while the ranker alone gains 0.076.
- **Enveda plus TIMS Bench are the legacy test-like slice**: the same 188 molecules, the same readings.

## How it was run

[`scripts/pipeline_readings.py`](../../scripts/pipeline_readings.py) takes each dataset's query file through the spectra
step and the three stages before the ranking once (`--spectra-state raw`), then runs the ranking stage as tier 0 and
tier 1 under three library conditions. [`scripts/pipeline_summary.py`](../../scripts/pipeline_summary.py) collates.

| name here | what the library rule sees | the legacy reading it corresponds to |
|---|---|---|
| library off | nothing | 1. library off |
| no reference | every reference spectrum filed under any key of the molecule hidden (`manifests/identity_exclusion.parquet`) | 2. no public spectrum |
| twins hidden | only the library rows that are copies of the molecule's own query acquisitions hidden (`manifests/acquisition_twins.parquet`) | 3. with public spectra |

- TIMS Bench and CASMI 2017 publish no adduct; their `__conditional_adducts` files are used, whose adduct is inferred
  from the answer's mass.
- The library rule does not depend on the tier, so tier 1 under a library condition is assembled from tier 0's
  promoted candidates and tier 1's library-off order. A real tier-1 run with the twins hidden gave the same 25
  guesses for all 171 Enveda molecules.
- The per-molecule scoring equals the organiser's scorer (`organizer_identity.score` against `solution.csv`): 0.5628
  both ways on the Enveda set, tier 1 with the library off.
- The whole run took about 45 minutes on 16 processes (GNPS 28, Public NP 11).

## Per dataset

Three spectra offered. "Among candidates" is the answer among the known isomers handed to the ranking; "formula
first" is the answer's formula ranked first of those with a known structure.

| dataset | molecules | among candidates | formula first | candidates (median) | tier 0, library off | tier 1 | tier 0, no reference | tier 1 | tier 0, twins hidden | tier 1 | tier 1 hit@25, twins hidden |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 171 | 0.983 | 0.784 | 3,504 | 0.751 | 0.563 | 0.633 | 0.493 | 0.826 | 0.789 | 0.947 |
| TIMS Bench plant standards | 17 | 1.000 | 0.882 | 4,894 | 0.760 | 0.564 | 0.638 | 0.530 | 0.912 | 0.824 | 1.000 |
| CASMI 2017 | 164 | 0.976 | 0.683 | 3,944 | 0.245 | 0.418 | 0.224 | 0.329 | 0.599 | 0.624 | 0.835 |
| CASMI 2022 transfer | 468 | 0.959 | 0.607 | 2,535 | 0.179 | 0.278 | 0.176 | 0.271 | 0.215 | 0.302 | 0.615 |
| Public natural products | 3,332 | 0.930 | 0.597 | 2,488 | 0.343 | 0.567 | 0.307 | 0.512 | 0.497 | 0.641 | 0.881 |
| GNPS timsTOF stress | 8,033 | 0.789 | 0.321 | 3,605 | 0.296 | 0.547 | 0.287 | 0.529 | 0.493 | 0.596 | 0.724 |

This table counts a structure known only through the spectral libraries as findable, because the isomer index holds
it. 1,778 GNPS and 22 Public NP molecules are of that kind; the next table does not count them.

## Beside the public board

**Board-like** means: the twins hidden (a test molecule's own spectra are not public), and a molecule whose structure
is known only through the libraries scored 0 (on the test such a molecule is in no index). The board: tier 0 0.188,
tier 1 0.264 **(board)**, hit@25 about 0.544 with a standard error of 0.055 to 0.078
([shuffle probe](../../../isomer_rank/shuffle_probe.md)). "Scale" is the one factor that best maps the set's three
readings onto the board's, and "largest miss" what is left at that factor.

| set | molecules | out of reach | tier 0 | tier 1 | hit@25 | tier 1 − tier 0 | MRR when hit | scale | largest miss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Enveda natural products | 171 | 0 | 0.826 [0.776, 0.874] | 0.789 [0.735, 0.840] | 0.947 [0.912, 0.977] | −0.037 [−0.078, −0.001] | 0.83 | 0.40 | 75 % |
| TIMS Bench plant standards | 17 | 0 | 0.912 [0.824, 1.000] | 0.824 [0.696, 0.941] | 1.000 | −0.088 [−0.196, −0.010] | 0.82 | 0.37 | 80 % |
| CASMI 2017 | 164 | 0 | 0.599 [0.536, 0.661] | 0.624 [0.553, 0.688] | 0.835 [0.774, 0.890] | +0.025 [−0.015, +0.066] | 0.75 | 0.51 | 61 % |
| **CASMI 2022 transfer** | 468 | 0.2 % | **0.215** [0.185, 0.250] | **0.302** [0.267, 0.336] | **0.615** [0.568, 0.658] | +0.086 [+0.061, +0.112] | 0.49 | **0.88** | **0.9 %** |
| Public natural products | 3,332 | 0.7 % | 0.497 [0.482, 0.512] | 0.640 [0.626, 0.654] | 0.877 [0.866, 0.889] | +0.143 [+0.131, +0.155] | 0.73 | 0.52 | 37 % |
| GNPS timsTOF stress | 8,033 | 22.4 % | 0.492 [0.481, 0.503] | 0.535 [0.524, 0.546] | 0.595 [0.584, 0.606] | +0.043 [+0.038, +0.047] | 0.90 | 0.63 | 65 % |
| **the board** | | | **0.188** | **0.264** | **0.544** | +0.076 | 0.49 | | |

CASMI 2022 × 0.88 is 0.190, 0.266 and 0.542. The other sets are too easy in level (most of their answers have
reference spectra left, or are famous) and wrong in shape (their answers, once among the 25, sit near the top).

**Subsets of CASMI 2022.** The 396 molecules the ranker never saw read 0.136 → 0.239 (hit@25 0.591); the 373 absent
from the competition's train file, the cleaned library and MassSpecGym read 0.101 → 0.207 (hit@25 0.576). Neither
matches the board's three readings as the whole set does (largest miss 30 % and 46 %): the board, like the whole set,
has a minority of molecules with public spectra.

### Beside the archived pipeline

The archived pipeline was read on CASMI 2022's 392 molecules outside the cleaned table
(legacy: `results/benchmark/casmi2022/README.md`) and on the board (legacy: `results/kaggle/submissions.csv`). Ours is
the 373 of those enrolled here that are absent from every corpus, board-like.

| method | CASMI 2022, new molecules | public board |
|---|---:|---:|
| archived: library search alone (`cosine_padded`) | 0.040 | 0.169 |
| ours: tier 0 | 0.101 [0.076, 0.124] | 0.188 |
| archived: the same ranker with a prior (S4 `merge_prior`) | 0.198 [0.169, 0.229] | 0.253 |
| ours: tier 1 | 0.207 [0.175, 0.238] | 0.264 |
| archived: trees with fragment, simulated-spectrum and analogue signals (`combined3`) | 0.297 [0.258, 0.334] | 0.359 |
| archived: the same, regrouped training (S1) | 0.331 [0.296, 0.369] | 0.387 |

The order is the same on both, and the ranker-based methods sit about 0.06 higher on the board than on these
molecules. Tier 1 is where the archived pipeline's S4 was; what it added after that was worth +0.13 on both.

### Beside the legacy tiers

| population | legacy reading (tier 0 → tier 1) | new reading |
|---|---|---|
| test-like, library off | 0.749 → 0.572 (188) | Enveda 0.751 → 0.563 (171); TIMS 0.760 → 0.564 (17) |
| test-like, no reference | 0.635 → 0.504 | 0.633 → 0.493; 0.638 → 0.530 |
| test-like, own spectra hidden | 0.847 → 0.811 | 0.826 → 0.789; 0.912 → 0.824 |

Legacy figures: [isomer_rank/tier1.md](../../../isomer_rank/tier1.md), cross-fitted weights, every query spectrum of the
molecule. The 171 Enveda and 17 TIMS molecules are all in legacy tier 1: together they are the test-like slice. The
legacy tiers needed assumed class shares to be turned into a board figure, and those forecasts missed (0.262 for tier
0 against 0.188; 0.329 from the dev arithmetic for tier 1 against 0.264;
[board_prediction_tier1.json](../../../isomer_rank/board_prediction_tier1.json)).

## The ranker's training exposure

`final30` was trained on the cleaned table without the 5,806 keys of the legacy tiers
(legacy: `results/ranker/final30.json`). For every molecule of these datasets, "in a legacy tier" equals membership
of that list, so **trained on** is: in the cleaned table and not in a legacy tier. The datasets carry
`checkpoint_exposure = exposure_unknown`; `per_molecule.csv` has the `trained_on` column.

| dataset | molecules | trained on | never seen | never seen are |
|---|---:|---:|---:|---|
| Enveda natural products | 171 | 0 | 171 | legacy tier 1 |
| TIMS Bench plant standards | 17 | 0 | 17 | legacy tier 1 |
| CASMI 2017 | 164 | 115 | 49 | 29 legacy, 20 outside the cleaned table |
| CASMI 2022 transfer | 468 | 72 | 396 | 22 legacy, 374 outside the cleaned table |
| Public natural products | 3,332 | 2,465 | 867 | legacy tiers (866) |
| GNPS timsTOF stress | 8,033 | 5,686 | 2,347 | legacy tier 1 (2,327) |

Library off, tier 0 → tier 1:

| dataset | never seen | trained on |
|---|---|---|
| CASMI 2017 | 0.191 → 0.298, +0.108 [+0.006, +0.220] | 0.268 → 0.469, +0.201 [+0.108, +0.294] |
| CASMI 2022 transfer | 0.129 → 0.233, +0.104 [+0.072, +0.136] | 0.455 → 0.527, +0.073 [−0.020, +0.161] |
| Public natural products | 0.417 → 0.416, −0.001 [−0.033, +0.031] | 0.317 → 0.620, +0.303 [+0.284, +0.321] |
| GNPS timsTOF stress | 0.267 → 0.373, +0.107 [+0.092, +0.122] | 0.309 → 0.619, +0.310 [+0.299, +0.320] |

The two columns differ in documentation as well as in exposure, so the comparison is made within documentation
strata. Reachable molecules whose answer is among the candidates, pooled over the six datasets, library off:

| the answer's PubMed records | never seen: molecules | tier 0 | tier 1 | gain | trained on: molecules | tier 0 | tier 1 | gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 593 | 0.066 | 0.325 | +0.259 [+0.232, +0.288] | 1,495 | 0.133 | 0.671 | +0.538 [+0.517, +0.556] |
| 1 to 9 | 643 | 0.275 | 0.427 | +0.152 [+0.120, +0.186] | 2,295 | 0.329 | 0.748 | +0.418 [+0.402, +0.434] |
| 10 to 99 | 532 | 0.534 | 0.568 | +0.034 [−0.006, +0.073] | 1,541 | 0.612 | 0.854 | +0.242 [+0.220, +0.263] |
| 100 or more | 834 | 0.823 | 0.633 | −0.190 [−0.222, −0.159] | 879 | 0.799 | 0.842 | +0.043 [+0.016, +0.068] |

The new clean evidence for the current checkpoint is therefore CASMI 2022 (396 never seen) and a little of CASMI 2017
(49). The never-seen parts of the other four sets are legacy-tier molecules we had already read. For a ranker
retrained on the datasets' folds, the whole 12,185 become usable.

## What CASMI 2022 says the misses are

| CASMI 2022, all 468 | |
|---|---:|
| answers with no PubMed record | 57.9 % |
| PubChem-only answers | 46.6 % |
| no reference spectrum left | 79.9 % |
| never seen by the ranker | 84.6 % |
| answer among the candidates | 95.9 % |
| answer's formula ranked first | 60.7 % |

Board-like, by the answer's class and documentation:

| | molecules | among candidates | tier 0 | tier 1 | hit@25 | hit@100 |
|---|---:|---:|---:|---:|---:|---:|
| annotated answers | 250 | 0.956 | 0.311 | 0.411 | 0.772 | 0.892 |
| PubChem-only answers | 218 | 0.963 | 0.106 | 0.177 | 0.436 | 0.633 |
| no PubMed record | 271 | | 0.057 | 0.190 | 0.502 | |
| 1 to 9 | 120 | | 0.289 | 0.341 | 0.767 | |
| 10 to 99 | 32 | | 0.571 | 0.572 | 0.812 | |
| 100 or more | 45 | | 0.722 | 0.676 | 0.756 | |
| AnalytiCon (natural products) | 391 | 0.985 | 0.129 | 0.239 | | |
| eMolecules (commercial) | 77 | 0.831 | 0.653 | 0.617 | | |

- 161 answers are among the candidates and outside the 25. 71 % of them are PubChem-only, the median rank of their
  formula is 1, and 88 are beyond place 100. The formula is right; the structure loses among its isomers.
- **What this does to the shuffle probe's reading.** The probe gave a hit@25 of about 0.54 on the board, and the page
  read that as 28 to 40 % of the test in no database, taking 75 to 90 % as the share of in-database answers that reach
  the 25. On CASMI 2022 that share is 64 %. If the test is CASMI 2022 with some molecules out of reach, the factor 0.88
  puts them at about 12 %. The probe cannot tell an unknown molecule from a known one ranked below 25, and CASMI 2022
  is a population in which the second alone explains most of the misses.

## The number of spectra, and the library rule

The same molecules offered one, three and eight spectra. Paired differences in MRR@25.

| | molecules | spectra used (1 / 3 / 8 offered) | tier 1, library off: 3 − 1 | tier 0, twins hidden: 3 − 1 | tier 1, twins hidden: 3 − 1 | tier 1, twins hidden: 8 − 3 |
|---|---:|---|---:|---:|---:|---:|
| CASMI 2022 | 468 | 1.00 / 2.96 / 7.12 | +0.012 [−0.001, +0.025] | +0.009 [−0.004, +0.022] | +0.016 [+0.004, +0.029] | +0.003 [−0.007, +0.014] |
| Enveda | 171 | 1.00 / 2.53 / 4.29 | +0.076 [+0.020, +0.131] | **−0.063 [−0.114, −0.012]** | −0.030 [−0.090, +0.028] | +0.011 [−0.004, +0.027] |
| CASMI 2017 | 164 | 1.00 / 1.44 / 1.44 | +0.120 [+0.052, +0.194] | +0.045 [−0.051, +0.142] | +0.083 [−0.007, +0.169] | 0 |

"3 − 1" is over the molecules with more than one spectrum (462, 148, 72).

- More spectra help the ranker a little on CASMI 2022 and clearly on the two sets with spectra in both polarities.
  Beyond three there is nothing measurable.
- **On the Enveda set the library reading falls when more spectra are offered**: the answer is placed first for
  84.8 % of molecules with one spectrum and 75.4 % with three. The rule promotes a candidate at a *mean* cosine of 0.7
  over the query spectra, and each further spectrum can pull a true match's mean under the cut-off. This is the
  measurement the open question on the rule (mean or best spectrum) lacked.

## Other readings

- **GNPS chemistry groups**, board-like: confirmed multiplex products (1,566; 26 % reachable) 0.041 → 0.087;
  multiplex-related (633; 25 % reachable) 0.069 → 0.103; other provenance (5,834; 97 % reachable) 0.659 → 0.702.
- **The formula stages** rank the answer's formula first for 32 % of GNPS molecules against 60 to 88 % elsewhere, and
  the answer is among the candidates for 79 % against 93 to 100 %. GNPS precursors are written to three decimals.

## For a combiner

Notes for work on a combiner that trusts the literature counts when they exist and the ranker when they do not.

- **Judge it on molecules the ranker never saw** (`trained_on` false in `per_molecule.csv`). On the others the cosine
  is in-sample and a combiner will learn to trust it too much: the gain of adding the ranker is +0.04 on famous
  trained-on molecules and −0.19 on famous never-seen ones.
- **The size of the prize.** Never-seen molecules, library off: tier 0 reads 0.066 / 0.275 / 0.534 / 0.823 by PubMed
  stratum and tier 1 0.325 / 0.427 / 0.568 / 0.633. Taking the better tier per stratum would lift the famous stratum by
  0.19 and cost nothing elsewhere; a combiner should at least reach that.
- **CASMI 2022 is the yardstick, and it is an external check.** The datasets keep it outside routine fitting
  (`fold = external_check`). Read a finished candidate on it; do not fit or tune on it. Its board-like figures to
  beat: tier 1 0.302 [0.267, 0.336], hit@25 0.615; by class, annotated 0.411 and PubChem-only 0.177; by PubMed
  records 0.190 / 0.341 / 0.572 / 0.676. A paired difference of about 0.03 is resolvable on its 468 molecules.
- **What the board rewards.** 58 % of CASMI 2022's answers have no PubMed record and 47 % are PubChem-only. A combiner
  that only repairs the famous stratum gains on 45 of 468 molecules there. The larger loss is the PubChem-only answer
  ranked below its annotated isomers: the class prior gives the PubChem-only class one third.
- **Where the per-candidate data are** (gitignored, on the box): `build/evaluation_runs/<dataset>/<view>/`.
  - `formula_to_isomer/candidates.parquet`: every candidate with `formula_rank`, `formula_llr`, the source flags and
    the literature counts.
  - `isomer_rank_t1_nolib/ranked.parquet`: the best 100 per molecule under tier 1 with `score`, `prior`, `formula`
    and `spectral` (b × cosine, b = 24.43). `isomer_rank_t0_nolib/` is the same under tier 0. The cosine of a
    candidate outside tier 1's 100 is not stored; rerun the stage with a larger `--keep` to get it.
  - `isomer_rank_t0_twins/` and `isomer_rank_t0_noref/`: the library rule's promotions (`promoted`,
    `library_cosine`) under the two hiding conditions; `hide_twins.parquet` and `hide_noref.parquet` are the stage's
    `--hide` files.
  - `per_molecule.parquet`: the committed CSV's rows with every stratum of the dataset's `population.parquet`.
- **Folds.** `fold` is the datasets' global molecule fold (0 to 4, or `external_check`); the shipped weights were
  fitted on legacy tier 2 and the legacy GNPS uploads, which are the never-seen molecules of Public NP and GNPS here.

## Caveats

- CASMI 2022 has 468 molecules (tier 1 ± 0.035), Orbitrap spectra where the test is timsTOF, and adducts taken from
  the organiser's key. The factor 0.88 is fitted to three board readings that are not independent, one of them with a
  standard error of 0.055 to 0.078.
- The archived pipeline's CASMI figures are on 392 molecules under its own conditions; ours are on 373.
- The ranker's 3,000 validation molecules count as trained on here.
- TIMS Bench and CASMI 2017 are read with adducts inferred from the answer's mass.
- Public NP's precursors are mostly calculated, not measured, which flatters the formula stages there.

## Reproduce

```sh
.venv/bin/python -I pipeline/results/evaluation/scripts/pipeline_readings.py --processes 16      # all six, three spectra: about 45 minutes
.venv/bin/python -I pipeline/results/evaluation/scripts/pipeline_readings.py --view up_to_1_spectrum \
    --datasets enveda_natural_products casmi2017 casmi2022_transfer                              # and --view up_to_8_spectra
.venv/bin/python -I pipeline/results/evaluation/scripts/pipeline_summary.py                      # summary.json, per_molecule.csv
```
