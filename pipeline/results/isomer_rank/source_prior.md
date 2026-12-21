# Which annotated candidates look like a bought standard: COCONUT's sources as a graded prior (18 November 2026)

Branch `exp-source-prior`, made from `ship-obtainable`. Script: [`scripts/source_prior.py`](scripts/source_prior.py).
Records: [source_prior_describe.json](source_prior_describe.json), [source_prior_dev.json](source_prior_dev.json) (the
development reading and the choice, committed before the guard and the external check),
[source_prior_guard.json](source_prior_guard.json), [source_prior_external.json](source_prior_external.json),
[source_prior_stage_check.json](source_prior_stage_check.json).

**The question.** The vendor set (`ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable`) gives
an annotated candidate 3 times the share of its class when COCONUT holds it in two or more collections and a vendor sells
it (the binary column npobt). Do COCONUT's fields say more about which annotated candidates are standards that the
competition's host would have bought, and does a graded prior beat the binary column?

**The result: the graded prior gains on the timsTOF standards and loses on the external check; nothing to propose.**
The fields do separate the answers from their isomers beyond npobt on the development folds. The variant chosen there by
the rule (c: per-source log-odds, shrunk, fitted out of fold on the 185 timsTOF standards) gains over the vendor set
+0.0481 [+0.0290, +0.0707] (26 up, 1 down) with no reference left. Read once on CASMI 2022 transfer, it **loses to the
vendor set on the key row, -0.0494 [-0.0881, -0.0121] (31 up, 57 down)**, and gains +0.0133 [-0.0014, +0.0280] on the
PubChem-only answers; against the default it reads +0.0222 on the key row (the vendor set +0.0716). The repository's
forecast is 0.415 to 0.422, under the vendor set's 0.428 to 0.450. The binary column stays. The reason is the one of
17 November: CASMI 2022 transfer's answers are far less documented than the development answers (13 % have eight or
more COCONUT collections, against 76 % of the timsTOF standards), so a graded prior favours their well-known isomers.

## The table

`source_prior.py table` reads `data/coconut/coconut_csv-10-2026.csv` with pandas (nothing in `data/` is executed) and
keeps, per competition key (the first InChIKey block, coconut_fields.py's join): the union of the collections of its
rows, the catalogue-number prefixes among their synonyms (a synonym of letters, an optional separator and digits, such
as `AKOS000121371` or `HY-N0123`), and whether one has a CAS number. 479,690 keys. A vendor is one of the prefixes named
in `VENDOR_PREFIXES` (AKos, MDL numbers, MedChemExpress, ChemScene, Vitas-M, the NIH screening library, NCGC, Broad,
Enamine, TargetMol, MicroSource Spectrum, Prestwick, NCI and others, named before any reading) or one of the five
vendors' collections of COCONUT (InterBioScreen, AnalytiCon, PhytoLab, Specs, Indofine).

## Describe (folds 0 to 4, before any ranking metric)

The answers of the timsTOF standards (Enveda natural products 168 and TIMS Bench plant standards 17: 183 answers
annotated with the answer's formula; the 3 Enveda molecules of the external-check fold left out), against the annotated
candidates of the same formula that are not the answer (14,026 in 177 molecules). Counts, then shares.

| source | answers (183) | competitors (14,026) |
|---|---:|---:|
| npobt (two or more collections and obtainable) | 157 (86 %) | 1,355 (9.7 %) |
| CAS number | 160 (87 %) | 1,438 (10.3 %) |
| no COCONUT collection / 1 / 2 to 4 / 5 to 7 / 8 or more | 9 / 11 / 10 / 14 / 139 (76 %) | 4,558 / 2,849 / 4,707 / 1,168 / 744 (5.3 %) |
| no vendor / 1 / 2 to 3 / 4 or more | 16 (9 %) / 13 / 29 / 125 (68 %) | 12,079 (86 %) / 472 / 852 / 623 (4.4 %) |
| AKos (an aggregator) | 130 (71 %) | 1,477 (10.5 %) |
| MedChemExpress | 112 (61 %) | 387 (2.8 %) |
| ChemScene | 99 (54 %) | 516 (3.7 %) |
| NCGC pharmaceutical collection | 96 (52 %) | 274 (2.0 %) |
| MDL number | 78 (43 %) | 276 (2.0 %) |
| MicroSource Spectrum (BSPBIO) | 55 (30 %) | 48 (0.3 %) |
| AnalytiCon collection | 79 (43 %) | 197 (1.4 %) |
| PhytoLab collection | 73 (40 %) | 113 (0.8 %) |
| InterBioScreen collection | 38 (21 %) | 659 (4.7 %) |
| ChEBI NPs collection | 106 (58 %) | 440 (3.1 %) |
| GNPS collection (a spectral library) | 97 (53 %) | 229 (1.6 %) |

Public natural products never seen (828 answers, 96,439 competitors): npobt 72 % against 9.3 %, eight or more
collections 53 % against 5.5 %, four or more vendors 49 % against 4.6 % (the record holds every collection and prefix).

- **No single supplier covers most of the answers.** A vendor catalogue number covers 138 of 183 (75 %); AKos alone 130,
  and the eight commonest vendor prefixes together 136. MedChemExpress (61 %), PhytoLab (40 %) and AnalytiCon (43 %) are
  each far commoner among the answers than among their isomers, but none covers most of them. The answers are compounds
  that many vendors sell: 68 % have four or more vendors, against 4.4 % of their isomers.
- **The fields separate the answers beyond npobt.** Among the candidates that carry npobt, the answer has more
  collections than its npobt competitors of the same molecule with a probability of 0.93 (134 molecules; 0.80 on Public
  natural products) and more vendors with 0.78 (0.70). So the step went on.
- **The warning of 17 November applies.** The development answers are well-known standards with public spectra. Many
  of these fields (the number of collections, ChEBI, the GNPS collection) also measure how well a compound is
  documented, the habit that made ZINC NP fail on CASMI 2022 transfer.

## The variants (written before any ranking metric; commit `c6dabaf6`)

Each replaces npobt's division inside the annotated class of the vendor set; everything else is the vendor set's. g is
an annotated candidate's log-multiplier of its share of the class (0 for a key outside COCONUT's table).

- **a**: the binary column as shipped (g = log 3 on npobt's keys); no free weight.
- **b**: graded by vendors, g = w log(1 + number of vendors); one weight.
- **c**: per source, shrunk: g = the sum of w_s over the key's sources (each vendor prefix, each vendor's collection,
  each COCONUT collection), each w_s with a Gaussian prior of standard deviation 0.5.
- **d**: graded by collections, g = w log(1 + number of collections); one weight.

**The fit**: the conditional log-likelihood of the answer among its molecule's annotated captured rows (the shortlist, 30
more, the answers; combined.md's capture of the vendor set's base), the vendor set's score without npobt as the offset;
on the timsTOF standards only, each fold read with the weights fitted on the other four (Public natural products read
with the same out-of-fold weights). **The harness** re-ranks combined.md's captures; with variant a and with no npobt it
reproduces combined.md's recorded development reading of the vendor set exactly (Enveda +0.0144 board-like, +0.0332 no
reference left; Public natural products +0.0198, +0.0391).

**The rule** (written with the variants): a wins unless another variant beats it on the timsTOF standards with a 95 %
interval above zero in one condition (board-like or no reference left), its point estimate in the other is not below
zero, and it does not lose on Public natural products never seen with an interval below zero. Among several: the larger
no-reference gain; within 0.002, the fewer weights.

**A correction, disclosed.** c as written counted COCONUT's spectral collections (GNPS, ReSpect, Spektraris NMR), which
carry library membership and which coconut_fields.py had already left out for that reason. After the first development
reading and before the guard, c was read without them; the first form is kept as c0 for information. Its reading is
nearly the same (below), and it took no part in the choice.

## The development reading (out of fold; MRR@25; 95 % intervals over molecules)

| variant | weights (all folds) | timsTOF standards (185), board-like, vs a | the same, no reference left, vs a | Public NP never seen (844), board-like, vs a | the same, no reference left, vs a |
|---|---|---|---|---|---|
| a (level) | log 3 | 0.8638 | 0.7209 | 0.6945 | 0.5661 |
| b | w 1.97 (1.88 to 2.10) | +0.0105 [-0.0045, +0.0260] (9 up, 4 down) | +0.0261 [+0.0064, +0.0482] (21 up, 9 down) | +0.0100 [+0.0006, +0.0199] | +0.0194 [+0.0078, +0.0312] |
| **c** | 73 to 77 sources above 0.05 | **+0.0212 [+0.0085, +0.0368] (11 up, 1 down)** | **+0.0481 [+0.0290, +0.0707] (26 up, 1 down)** | +0.0138 [+0.0033, +0.0247] | +0.0266 [+0.0137, +0.0400] |
| d | w 3.18 (2.96 to 3.35) | +0.0083 [-0.0143, +0.0280] (12 up, 5 down) | +0.0186 [-0.0147, +0.0501] (25 up, 8 down) | +0.0015 [-0.0107, +0.0138] | +0.0056 [-0.0090, +0.0217] |
| c0 (information) | | +0.0229 [+0.0089, +0.0396] | +0.0480 [+0.0273, +0.0711] | +0.0153 [+0.0047, +0.0260] | +0.0281 [+0.0154, +0.0414] |

Against the default set, on the timsTOF standards: a +0.0286 board-like and +0.0527 with no reference left; c +0.0498
and +0.1008 (44 up, 2 down).

**The choice by the rule: c.** b and c qualify; c's no-reference gain is larger by 0.022. d does not qualify. c's
largest weights (every fold): the collections BIOFACQUIM, ChEBI NPs, Australian natural products, AnalytiCon, HIM,
TIPdb, ZINC NP and NPASS, and the prefixes NCGC and Broad (0.5 to 0.75 each); its smallest: BitterDB, Asinex, PubChem
NPs, InflamNat and UNPD (-0.27 to -0.37). A key's weight is the sum over its sources: median +0.41, 99th percentile
+3.8, largest +12.6.

**Its weight with every other weight free** (information, on the same fit sets): with npflag's weight and multipliers
of the formula fit, the cosine, GLACIER's term and the fragment terms free, c's source weights hardly move (correlation
0.97 with the fit above; their sum 12.6 against 14.1) and npflag rises (it is not identified: no answer lacks the
flag). The column does not repeat existing evidence in the sense of the lesson of 17 November.

## The guard (GNPS timsTOF stress, never seen, folds 0 to 4; read, never fitted)

The combined experiment's capture of the round-1 set through the stage (150 PubChem-only and 147 annotated answers),
with each variant's division added to its final prior.

| answers | condition | c vs a | c vs the default | a vs the default | b vs a |
|---|---|---|---|---|---|
| PubChem-only (150) | board-like | -0.0082 [-0.0198, +0.0004] (2 up, 4 down) | -0.0103 [-0.0383, +0.0155] | -0.0021 | -0.0006 |
| PubChem-only (150) | no reference left | **-0.0169 [-0.0342, -0.0011] (4 up, 13 down)** | -0.0334 [-0.0741, +0.0074] | -0.0164 | -0.0123 [-0.0224, -0.0040] |
| annotated (147) | board-like | +0.0045 [-0.0059, +0.0151] | +0.0297 [+0.0106, +0.0495] | +0.0251 | +0.0097 |
| annotated (147) | no reference left | +0.0004 [-0.0138, +0.0125] | +0.0371 [+0.0106, +0.0629] | +0.0366 | +0.0051 |

**A warning.** Against the vendor set, c loses on the stress set's PubChem-only answers (b too). A graded column
concentrates the annotated class's share on its best-documented candidates, which then also pass PubChem-only answers.
No rule was written to act on it; c went to the external check as chosen.

## The external check (read once, with c, through the stage end to end)

`pipeline_readings.py --treatment-set` (library off, the three checkpoints' cosine caches, GLACIER's stores; nothing new
simulated), board-like (twins hidden), paired by molecule against the default set (the same tree) and against the vendor
set (its stage run in round 5 of combined.md). The default's places are the same in both trees on every molecule.

| dataset | row | n | default | vendor set | c | c vs the default | c vs the vendor set |
|---|---|---:|---:|---:|---:|---|---|
| CASMI 2022 transfer | **key row: never seen, no reference spectrum left, annotated answer** | 172 | 0.3784 | 0.4500 | 0.4006 | +0.0222 [-0.0162, +0.0594] (54 up, 41 down) | **-0.0494 [-0.0881, -0.0121] (31 up, 57 down)** |
| CASMI 2022 transfer | PubChem-only answers of the same stratum | 201 | 0.2671 | 0.3187 | 0.3320 | +0.0649 [+0.0353, +0.0948] (80 up, 14 down) | +0.0133 [-0.0014, +0.0280] (48 up, 13 down) |
| CASMI 2022 transfer | the whole stratum | 373 | 0.3184 | 0.3793 | 0.3636 | +0.0452 [+0.0209, +0.0693] (134 up, 55 down) | -0.0157 [-0.0356, +0.0034] (79 up, 70 down) |
| CASMI 2022 transfer | whole dataset | 468 | 0.4132 | 0.4643 | 0.4529 | +0.0397 [+0.0202, +0.0594] (141 up, 57 down) | -0.0115 [-0.0263, +0.0031] (82 up, 71 down) |
| CASMI 2017 | whole dataset | 164 | 0.7082 | 0.7234 | 0.7217 | +0.0135 [-0.0173, +0.0459] (24 up, 17 down) | -0.0018 [-0.0230, +0.0210] (13 up, 16 down) |
| CASMI 2017 | key row | 16 | 0.3985 | 0.4317 | 0.4197 | +0.0213 [-0.0091, +0.0562] | -0.0120 [-0.0464, +0.0219] |

- **The forecast** (the repository's rule, 0.26 to 0.57 of the key row's gain against the default, from 0.409): **0.415
  to 0.422**. The vendor set's is 0.428 to 0.450.
- The guard warned on the PubChem-only answers; on CASMI 2022 transfer they gain a little instead. The loss is on the
  annotated answers, which the guard's annotated answers (+0.0045) did not foresee either.

**Why (information, after the reading).** How documented each population's answers are, by COCONUT's sources:

| answers | n | npobt | 8 or more collections | 4 or more vendors | no vendor | median weight of c |
|---|---:|---:|---:|---:|---:|---:|
| timsTOF standards (folds 0 to 4) | 183 | 0.86 | 0.76 | 0.68 | 0.09 | 5.54 |
| Public natural products never seen | 828 | 0.72 | 0.53 | 0.49 | 0.23 | 3.41 |
| CASMI 2022 transfer, key row | 172 | 0.43 | 0.13 | 0.07 | 0.49 | 1.23 |
| CASMI 2017, key row | 16 | 0.50 | 0.12 | 0.06 | 0.44 | 1.68 |

On the key row, in 75 of the 126 molecules whose answer is not first under c, the candidate placed first carries more of
c's weight than the answer (median 2.15 against 1.23). The binary column asks only "sold and in two collections"; the
graded one asks "how well known", and CASMI 2022's answers, catalogue compounds of one vendor, are rarely well known.
Which population the hidden test resembles is the open question: Enveda's own train standards look like the
development answers (76 % with eight or more collections), but the archive's estimate of the hidden answers with public
spectra (16 % to 19 %) is near CASMI 2022 transfer's 20 %, and 53 % of the timsTOF standards' answers are in COCONUT's
GNPS collection.

## The set in the stage

**`ranker-mean-of-three-glacier-fragments-substructure-npshare-before-sources`**: the vendor set entry for entry, with
npobt 1 and `npobt_weighted`. Written by `source_prior.py write-set` from the record (no number typed); its table of keys
`isomer_rank/coconut_sources_weighted.parquet` (477,642 keys, 4,646,673 bytes; key and weight) is built by the same
command into this checkout's `build/`.

- `annotation_kind.py`: a weighted table (a column `weight`), `weight_of`, `weighted_spread` and `check_table`;
  `default_table(weighted=True)` names the weighted table.
- `stage.py`: a set with `npobt_weighted` multiplies an annotated candidate's spread by exp(npobt × weight); every other
  set reads the binary table as before. A binary set given a weighted table, or the reverse, is refused.
- `combiner.py`: `npobt_weighted` goes into the configuration's info, and `needs` refuses a missing table or the wrong
  kind before any scorer runs.

**Checks.** The set through the stage places every molecule of TIMS Bench plant standards as the harness does (17 of
17; MRR 0.9706 both). The vendor set through this branch's stage writes round 5's `ranked.parquet` on CASMI 2017 row for
row (16,300 rows, every column equal). The default set does not read npobt, so its output does not move. The tests of the
changed files pass (`test_annotation_kind.py` with a new test of the weighted path, and `test_combined_set.py`: 14
passed; the set tests of `test_isomer_rank.py`: 26 passed, the new set added to the list of centrings).

## Kaggle

**What would ship**: the weighted table (4.6 MB) as a file of an attached dataset, `annotation_kind.py`, `stage.py`,
`combiner.py` and the set's file in `code.zip`; everything else as for the vendor set (the three checkpoints, GLACIER, the
index, the reference spectra, the analogue structures). **Not built**: the deployment does not attach the weighted
table yet. It would need the table in a dataset of its own (`kaggle_upload.py obtainable` takes `--obtainable FILE`
but names one shared dataset), `attached` adding it for a set with `npobt_weighted`, and the notebook looking for
`coconut_sources_weighted.parquet` instead of `coconut_obtainable.parquet` for such a set. **Time**: the lookup of
1,717,803 candidate keys of CASMI 2022 transfer in the table took 0.14 s here (the binary table's 0.04 s); the shortlist
does not move, so GLACIER simulates nothing new. The set adds well under a second for 400 molecules (not measured on
Kaggle).

## Reproduce

    .venv/bin/python -I pipeline/results/isomer_rank/scripts/source_prior.py table
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/source_prior.py describe
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/source_prior.py dev --processes 5
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/source_prior.py guard
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/source_prior.py write-set
    build/source_prior/reading.sh      # pipeline_readings.py --treatment-set <the set> on TIMS Bench, CASMI 2022 transfer, CASMI 2017
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/source_prior.py external
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/source_prior.py stage-check

Inputs read in other checkouts (read only): combined.md's captures and the vendor set's stage runs
(`/home/dean/mass-spec-exp-combined/build/`), the default set's reading (`/home/dean/mass-spec-pubchem-only-share/build/`),
the ensemble experiment's pooled cosines and subsets, the structure-prior experiment's NP-likeness and the analogue lists.
npobt's binary table is copied from `/home/dean/mass-spec-ship-obtainable/build/isomer_rank/`.

# Follow-up: which population the hidden test resembles (18 November 2026)

The manager asked to split the timsTOF answers by whether they have a public spectrum from another source, to describe
each half, and to fit c again with the answers that have one weighted to 17.5 % (the middle of the archive's estimate of
the hidden answers with a public spectrum). Script: `source_prior.py describe2`; record:
[source_prior_describe2.json](source_prior_describe2.json).

**A correction to the report above.** The 53 % quoted there is the share of timsTOF answers in COCONUT's GNPS
collection, not the share with a public spectrum. The split was made on the cleaned library instead: an answer has a
public spectrum from another source when the library holds a spectrum of its key from a source other than its own
dataset's. **All 185 timsTOF molecules of folds 0 to 4 have one** (RIKEN 152 of 168 Enveda answers, MSnLib 151, MS-DIAL
150, MoNA 147, GNPS 144, MassBank 138; 166 of 168 even without MSnLib). The half without a public spectrum is empty, so
the development data hold no host standard of the kind the archive estimates to be 81 % to 84 % of the hidden test. The
weighted fit (c2) and the weighted binary weight cannot be estimated, and nothing was read on the external check.

| answers | n | npobt | 8+ collections | 4+ vendors | MedChemExpress | any vendor number |
|---|---:|---:|---:|---:|---:|---:|
| timsTOF answers (all have a public spectrum from another source) | 183 | 157 (86 %) | 139 (76 %) | 125 (68 %) | 112 (61 %) | 138 (75 %) |
| their annotated isomers | 14,026 | 1,355 (10 %) | 744 (5 %) | 623 (4 %) | 387 (3 %) | 1,727 (12 %) |
| timsTOF answers held by 1 to 4 other public libraries | 23 | 17 (74 %) | 15 (65 %) | 12 (52 %) | 13 (56 %) | 15 (65 %) |
| timsTOF answers held by 7 or more | 132 | 115 (87 %) | 100 (76 %) | 97 (74 %) | 85 (64 %) | 104 (79 %) |
| GNPS timsTOF stress annotated answers, no reference left (described only) | 32 | 12 (38 %) | 1 (3 %) | 9 (28 %) | 9 (28 %) | 19 (59 %) |
| CASMI 2022 transfer key-row answers | 172 | 74 (43 %) | 22 (13 %) | 12 (7 %) | 22 (13 %) | 82 (48 %) |

Even the timsTOF answers that the fewest public libraries hold are well documented (65 % with eight or more
collections), so the gradient inside the development data does not reach CASMI 2022's level. The unweighted counts
imply a binary npobt weight of log(0.858 / 0.095) = log 9.0 = 2.2, against the shipped log 3; the same population chose
c, so this was not read.

# Second follow-up: a rare-compound development view inside Public natural products (18 November 2026)

**The view.** Public natural products, folds 0 to 4, reachable, annotated answers that the board-like view leaves with
no reference spectrum (CASMI 2022 transfer's key-row definition): **392 molecules, of which 354 were seen by the
ranker** (only 34 never seen). The list is committed as
[source_prior_rare_view.csv](source_prior_rare_view.csv) (dataset, molecule_id, fold, trained_on, source,
in_held_out_list; none is on the held-out list). Script: `source_prior.py describe3` and `rare`; records:
[source_prior_describe3.json](source_prior_describe3.json), [source_prior_rare.json](source_prior_rare.json).

| answers (share; their annotated isomers after the slash) | n | npobt | 8+ collections | 4+ vendors | MedChemExpress | any vendor number |
|---|---:|---|---|---|---|---|
| Public NP, never seen, reference left | 795 | 73 % / 9 % | 54 % / 6 % | 49 % / 4 % | 40 % / 3 % | 65 % / 11 % |
| Public NP, no reference left (the view), never seen | 33 | 39 % / 13 % | 36 % / 4 % | 30 % / 8 % | 21 % / 4 % | 39 % / 16 % |
| the view, seen by the ranker | 354 | 16 % / 9 % | 11 % / 5 % | 8 % / 4 % | 9 % / 2 % | 18 % / 12 % |
| **the view, all** | 387 | 18 % / 10 % | 13 % / 5 % | 10 % / 4 % | 10 % / 2 % | 20 % / 12 % |
| the view: Tuebingen | 181 | 18 % | 14 % | 6 % | 13 % | 21 % |
| the view: MassBank Eawag and MLU (cyanobacterial) | 114 | 1 % | 1 % | 0 % | 0 % | 1 % |
| the view: MoNA | 67 | 40 % | 33 % | 39 % | 18 % | 48 % |
| the view: CEMBIO / BOKU | 20 / 5 | 30 % / 40 % | 5 % / 40 % | 0 % / 40 % | 10 % / 40 % | 15 % / 40 % |
| CASMI 2022 transfer key row | 172 | 43 % | 13 % | 7 % | 13 % | 48 % |
| timsTOF standards (for comparison) | 183 | 86 % | 76 % | 68 % | 61 % | 75 % |

The view is as little documented as CASMI 2022 transfer's key row (8 or more collections 13 % in both), but far less
often sold (npobt 18 % against 43 %; any vendor number 20 % against 48 %): a third of it is cyanobacterial peptides of
one laboratory, almost half Tuebingen's collection.

**The reading (rule committed before it, `3c7cbe0c`).** The round-1 set's stage run of exp-combined, its kept 100 rows
per molecule re-ranked with each variant's division over every annotated candidate (NP-likeness computed for the
view's annotated candidates). With no division it reproduces the round-1 set's board-like place on 392 of 392
molecules. Board-like MRR@25, paired, 95 % intervals:

| variant | against (i), the vendor set (0.7742) | never seen (34) |
|---|---|---|
| (ii) npobt at this view's likelihood ratio, out of fold (log 1.81 = 0.60; folds 0.51 to 0.62) | +0.0023 [-0.0022, +0.0072] (11 up, 7 down) | +0.0181 |
| (iii) c refitted on the view, out of fold | +0.0083 [-0.0032, +0.0202] (27 up, 17 down) | +0.0566 [-0.0116, +0.1309] |

Neither interval excludes zero: **(i), the vendor set as it is, wins by the rule; nothing was read on the external
check.** For context (information): npobt's own gain on the view (the vendor set against the round-1 set) is +0.0020
[-0.0060, +0.0104] (15 up, 22 down), against +0.0551 on CASMI 2022 transfer's key row. The view does not respond to the
vendor column the way CASMI 2022 does, because its answers are rarely sold.

**Is it a usable rare-compound development view?** For questions of documentation (how well known the answer is), yes:
it matches CASMI 2022 transfer's key row there. For questions of purchase (vendor columns, supplier priors), no: its
answers are isolations that no vendor sells. And 354 of its 392 molecules were seen by the ranker, so the ranker's
cosine is optimistic on them: a refit of the ranker or of the weights of spectral terms cannot be judged on it, and its
never-seen part (34) is too small to judge anything.
