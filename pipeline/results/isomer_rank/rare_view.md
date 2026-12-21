# A pseudo-rare development view: does it predict the external check? (18 November 2026)

Branch `exp-rare-view`, made from `ship-obtainable`. Script: [`scripts/rare_view.py`](scripts/rare_view.py). Records:
[rare_view_validate.json](rare_view_validate.json) (the validation), [rare_view_fit.json](rare_view_fit.json) (step 3's
fit), [rare_view_external.json](rare_view_external.json) (the external reading), [rare_view_guard.json](rare_view_guard.json),
[rare_view_stage_check.json](rare_view_stage_check.json), [rare_view_competitors.json](rare_view_competitors.json),
[rare_view_lambda_check.json](rare_view_lambda_check.json), and the set read in step 3, [rare_view_set.json](rare_view_set.json).

**The question.** Every development answer that the ranker never saw is a well-documented compound (76 % of the timsTOF
answers are in 8 or more COCONUT collections, 86 % carry npobt). CASMI 2022 transfer's key-row answers are not (13 %,
43 %). So a change chosen on development can turn around on the external check (the graded supplier prior of
`exp-source-prior`: +0.048 on the timsTOF standards, -0.049 on the key row). Can a development view whose answers carry
the documentation of rarer answers predict the external readings that already exist?

**The result.** A view that gives each development answer the documentation (literature counts, npflag's flags,
npobt, the graded supplier weight) of a CASMI 2022 transfer key-row answer (T1) predicts the recorded external
differences better than the plain development view: it gets the sign of all six that exclude zero (the plain view 5 of
6; it misses the graded supplier prior) and its mean absolute error is 0.0151 against 0.0171 (correlation 0.78 against
0.27). By the rule written before, T1 and its mixture are usable; T2 (Public natural products' rare answers, 18 %
sold) is not. The test is weak: only three of the eight pairs move between views, and on npobt's two pairs T1 is
further from the external value than the plain view (it under-reads npobt). Used once (step 3), the prior-side weights
fitted on the mixture view gained over the vendor set out of fold (+0.0128 [+0.0076, +0.0179]), so a set was written;
read once on CASMI 2022 transfer it gains on the key row over the vendor set, **+0.0318 [+0.0111, +0.0533]**, and
loses on the PubChem-only answers, **-0.0669 [-0.0920, -0.0436]**, so the whole dataset loses (-0.0169). The key row's
reading is not independent of T1. The repository's forecast is 0.436 to 0.468; it reads the key row only. Not
proposed for the default: its PubChem-only loss, warned by the guard, is the open question.

## The view

For each development molecule the ranker never saw with an annotated answer (folds 0 to 4: Enveda natural products 166,
TIMS Bench plant standards 17, Public natural products never seen 828; 1,011 molecules), the spectra and every candidate
are kept. Only the **answer's** documentation features are replaced, jointly, by those of one answer drawn at random
from a target population:

- the literature counts behind the prior's lambda term (`pmid_count`, `patent_count`);
- npflag's flag (`in_coconut` or `in_taxonomy`);
- npobt's column (the key in `coconut_obtainable.parquet`);
- the graded supplier weight of the "sources" set (the key's weight in `coconut_sources_weighted.parquet`).

What stays the answer's own: its structure (so its NP-likeness and the class-share NP prior), its annotated class, and
every spectral term (the ranker's cosine, GLACIER's term, the fragment, loss and analogue terms). The competitors keep
all their features. The shortlist is drawn again from every candidate's values, as the stage would; a candidate that
enters it and was not in the base's real shortlist gets no GLACIER, fragment or analogue term (as in combined.md's
pseudo-PubChem-only view). Eight draws per molecule, seed 20261118; each molecule's reciprocal rank is the mean over
the draws. **The mixture** is 17.5 % plain view and 82.5 % pseudo-rare view, molecule by molecule.

The targets, from features only (never rankings):

| answers | n | npobt | npflag's flag | PubMed count, median | no PubMed record | sources weight, median |
|---|---:|---:|---:|---:|---:|---:|
| T1: CASMI 2022 transfer, key row (an annotated answer row in the stage's own class) | 168 of 172 | 43 % | 100 % | 1 | 45 % | 1.21 |
| T2: Public natural products' rare answers (source_prior.md's rare view) | 387 of 392 | 18 % | 100 % | 1 | 38 % | 0.46 |
| development: Enveda natural products | 166 | 85 % | 100 % | 668 | 3 % | 5.54 |
| development: TIMS Bench plant standards | 17 | 94 % | 100 % | 101 | 0 % | 5.70 |
| development: Public natural products never seen | 828 | 72 % | 100 % | 11 | 12 % | 3.41 |

Every answer of every population carries npflag's flag, so npflag does not move between views. T1 and T2 differ
mostly in npobt (43 % against 18 %) and the sources weight.

**Checks.** The plain view reproduces combined.py's recorded per-molecule reading on all 1,011 molecules for the four
sets recorded there (default, ensemble alone, NP share alone, npflag alone), board-like and with no reference left.
The faster read used by the fit (one sort and a count) equals the exact read on every molecule tested (TIMS Bench and
Enveda, four sets, three views, and an extreme point of the grid).

## The validation (no new external reading)

**The rule** (committed before the validation was read, `c65a4c22`): the view is usable if, with every reference of
the answer hidden (CASMI 2022 transfer's key row has none left), it gets the sign of every recorded external
difference whose 95 % interval excludes zero, and its mean absolute error against the external column is below the
plain view's.

Paired differences in MRR@25 over the 1,011 development molecules, every reference of the answer hidden. The external
column is CASMI 2022 transfer's key row (172 molecules, board-like), with its 95 % interval: the first five pairs paired
by molecule from the kept stage runs of exp-combined and exp-source-prior (they equal the recorded figures; the default's
places are the same in both trees on all 172), the last three from the pages that recorded them.

| pair | external, key row | plain view | T1 | T2 | mixture, T1 | mixture, T2 |
|---|---|---:|---:|---:|---:|---:|
| first set minus default | +0.0165 [-0.0093, +0.0406] | +0.0205 | +0.0230 | +0.0230 | +0.0226 | +0.0225 |
| sibling minus default | **+0.0242 [+0.0032, +0.0462]** | +0.0292 | +0.0318 | +0.0317 | +0.0314 | +0.0313 |
| vendor set minus first set | **+0.0551 [+0.0311, +0.0810]** | +0.0389 | +0.0107 | -0.0137 | +0.0156 | -0.0045 |
| vendor sibling minus sibling | **+0.0482 [+0.0221, +0.0757]** | +0.0369 | +0.0094 | -0.0130 | +0.0142 | -0.0043 |
| sources set minus vendor set | **-0.0494 [-0.0881, -0.0121]** | +0.0323 | -0.0478 | -0.0685 | -0.0338 | -0.0509 |
| ensemble alone minus default | **+0.0263 [+0.0091, +0.0464]** | +0.0140 | +0.0149 | +0.0149 | +0.0148 | +0.0147 |
| npflag alone minus default | **+0.0128 [+0.0046, +0.0231]** | +0.0140 | +0.0140 | +0.0136 | +0.0140 | +0.0137 |
| NP share alone minus default | +0.0004 [-0.0165, +0.0166] | -0.0049 | -0.0089 | -0.0089 | -0.0082 | -0.0082 |
| correlation with the external column | | +0.27 | +0.78 | +0.57 | +0.81 | +0.61 |
| mean absolute error | | 0.0171 | **0.0151** | 0.0231 | **0.0155** | 0.0185 |
| signs of the 6 external differences that exclude zero | | 5 of 6 | **6 of 6** | 4 of 6 | **6 of 6** | 4 of 6 |

**By the rule, T1 and the mixture under T1 are usable; T2 and its mixture are not.** Board-like (twins hidden, for
information) the ranking of the views is the same: mean absolute error 0.0215 plain, 0.0208 T1, 0.0228 T2, 0.0209 and
0.0226 for the mixtures; T1 6 of 6 signs, T2 4 of 6 (the record holds every cell with its interval).

**How strong is this?** Weak. Only three of the eight pairs move between views: the five others (the ensemble, npflag,
the NP share, the first set and the sibling against the default) read the same on every view, because no feature they
use is replaced. The whole gain over the plain view comes from one pair: the sources set, which the plain view reads
+0.032 and T1 -0.048 (external -0.049). On the two pairs of npobt, T1 does worse than the plain view: it reads +0.011
and +0.009 against +0.055 and +0.048 outside (the plain view +0.039 and +0.037). Eight pairs, three of them informative,
are a small test.

## Which target, and what it says about npobt

T1 does better than T2 on every measure. T1 and T2 differ mostly in how many answers a vendor sells (npobt 43 % against
18 %; both 100 % on npflag, both a median of one PubMed record). The gain of npobt in the view falls with the share of
answers it marks: +0.039 at the development's own share (72 % to 94 %), +0.011 at 43 % (T1), -0.014 at 18 % (T2); a
line through T1 and T2 crosses zero near 32 %. So **npobt helps only if about a third or more of the answers are sold**;
on a population like T2 (isolations no vendor sells) it costs.

The external gain of npobt (+0.055 on the key row, whose answers are 43 % npobt) is larger than any view gives, even
the plain view with twice as many npobt answers. The competitors do not explain it: 7.8 % of the key row's annotated
competitors of the answer's formula carry npobt, against 9.3 % to 11.5 % on development
([rare_view_competitors.json](rare_view_competitors.json)). The likely reason is that the view draws a feature
independently of how hard the molecule is, while on CASMI 2022 transfer which answers are sold is not independent of
where the spectral terms put them. The view therefore under-reads npobt. It reads the graded supplier prior's loss
correctly because that loss comes from well-documented competitors overtaking poorly documented answers, which the
draw does reproduce.

## Step 3: the prior-side weights fitted on the mixture view, used once

**The rule** (`rare_view.py`, FIT_RULE; committed with the code before the validation was read, `389adc0a`): the
prior-side weights (lambda, npflag, npobt, np_annotated, np_pubchem_only) are fitted by coordinate ascent over a fixed
grid from the vendor set's values, at most two passes, on the mixture view under T1 (MRR@25 with every reference of the
answer hidden, pooled over the 1,011 molecules); f, l, an (and a, b, c) held at the vendor set's. Each fold is read
with the weights fitted on the other four. A new named set (the ascent on all five folds) is written only if the
out-of-fold mixture view gains over the vendor set with a 95 % interval above zero; then it is read once on CASMI 2022
transfer and CASMI 2017. The same fit under T2 is reported on development only. Grid: lambda -0.1 to 0.1 (7 values),
npflag 0 to 6, npobt 0 to 3, np_annotated 0 to 1.3, np_pubchem_only 0 to 3.5 (the record holds it).

| fitted under | lambda | npflag | npobt | np_annotated | np_pubchem_only | out of fold vs the vendor set: mixture | plain view | pseudo-rare view |
|---|---:|---:|---:|---:|---:|---|---|---|
| (the vendor set) | 0.0143 | 3.40 | 1.10 (log 3) | 0.565 | 2.47 | | | |
| **T1** (all folds; folds: npobt 1.6 to 2.2, lambda -0.02 to 0.0143, np_annotated 0.3 to 0.565) | -0.02 | 6.0 | 2.2 | 0.3 | 0.0 | **+0.0128 [+0.0076, +0.0179]** (234 up, 108 down) | +0.0166 [+0.0093, +0.0240] | +0.0120 [+0.0067, +0.0171] |
| T2 (development only; every fold npobt 0) | 0.1 | 6.0 | 0.0 | 0.3 | 0.0 | +0.0204 [+0.0145, +0.0270] (its own mixture) | +0.0026 [-0.0057, +0.0109] | +0.0242 [+0.0177, +0.0310] |

By dataset, T1 out of fold on the mixture: Enveda natural products +0.0104 [-0.0009, +0.0220], TIMS Bench plant
standards -0.0040 [-0.0212, +0.0091], Public natural products never seen +0.0136 [+0.0078, +0.0197].

**The rule is met under T1**, so the set was written: **`ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-rare-view`**
(`rare_view.py write-set`, no number typed; commit `db2f59ff`, before any external reading; now kept as a record,
[rare_view_set.json](rare_view_set.json): see "Where the set is"). Two weights end at the
edge of the grid on every fold: npflag at its largest value (6.0) and np_pubchem_only at 0, which switches off the
NP-likeness spread inside the PubChem-only class, the change that gained +0.058 on CASMI 2022 transfer's PubChem-only
answers. The development view holds no PubChem-only answer, so it cannot see that cost. Under T2 the fit drops npobt
on every fold, as the validation's slope predicts.

**The guard** (GNPS timsTOF stress, never seen, folds 0 to 4, read, never fitted; the set captured through the stage,
`combined.py capture --base S_<set>`, 36 structures simulated): against the default set.

| answers | condition | n | default | the set | the set vs the default | the vendor set vs the default (source_prior.md) |
|---|---|---:|---:|---:|---|---|
| PubChem-only | board-like | 150 | 0.8205 | 0.7980 | -0.0224 [-0.0547, +0.0049] | -0.0021 |
| PubChem-only | no reference left | 150 | 0.6889 | 0.6192 | **-0.0697 [-0.1149, -0.0288]** | -0.0164 |
| annotated | board-like | 147 | 0.5837 | 0.5890 | +0.0053 [-0.0081, +0.0174] | +0.0251 |
| annotated | no reference left | 147 | 0.5346 | 0.5435 | +0.0089 [-0.0111, +0.0275] | +0.0366 |

**A warning**: the set loses on the stress set's PubChem-only answers, about 0.05 more than the vendor set with no
reference left, and gains less than the vendor set on its annotated answers. No rule was written to act on the guard;
the set went to the external check as written.

**The external check** (read once, through the stage end to end: `pipeline_readings.py --treatment-set`, library off,
the three checkpoints' cosine caches, GLACIER's stores, 11 structures simulated; board-like, twins hidden; paired by
molecule against the default set of the same tree and the vendor set's stage run of exp-combined; the default's places
equal in both trees on all 468 and 164 molecules). [rare_view_external.json](rare_view_external.json).

| dataset | row | n | default | vendor set | the set | the set vs the default | the set vs the vendor set |
|---|---|---:|---:|---:|---:|---|---|
| CASMI 2022 transfer | **key row: never seen, no reference spectrum left, annotated answer** | 172 | 0.3784 | 0.4500 | 0.4818 | **+0.1034 [+0.0676, +0.1395]** (74 up, 25 down) | **+0.0318 [+0.0111, +0.0533]** (51 up, 14 down) |
| CASMI 2022 transfer | PubChem-only answers of the same stratum | 201 | 0.2671 | 0.3187 | 0.2519 | -0.0153 [-0.0399, +0.0061] (39 up, 34 down) | **-0.0669 [-0.0920, -0.0436]** (9 up, 73 down) |
| CASMI 2022 transfer | the whole stratum | 373 | 0.3184 | 0.3793 | 0.3579 | +0.0395 [+0.0183, +0.0617] | -0.0214 [-0.0386, -0.0046] |
| CASMI 2022 transfer | whole dataset | 468 | 0.4132 | 0.4643 | 0.4475 | +0.0343 [+0.0163, +0.0526] | -0.0169 [-0.0317, -0.0035] |
| CASMI 2017 | whole dataset | 164 | 0.7082 | 0.7234 | 0.7388 | +0.0307 [+0.0057, +0.0577] | +0.0154 [+0.0009, +0.0308] |
| CASMI 2017 | key row (never seen, no reference left, annotated) | 16 | 0.3985 | 0.4317 | 0.4642 | +0.0658 [+0.0019, +0.1591] | +0.0325 [-0.0164, +0.1042] |

- **Not independent of the target.** T1 draws the development answers' documentation from CASMI 2022 transfer's own
  key-row answers, so the key row's gain is partly in sample. CASMI 2017 is independent of T1 and gains too (+0.015
  over the vendor set on the whole dataset), but holds 16 key-row molecules.
- **The PubChem-only answers lose what the vendor set gained on them, and more** (-0.067 against the vendor set; 9 up,
  73 down), as the guard warned: np_pubchem_only 0 and npflag 6 put flagged annotated candidates above PubChem-only
  answers. The whole stratum and the whole dataset lose to the vendor set.
- **The forecast** (the repository's rule, 0.26 to 0.57 of the key row's gain against the default, from 0.409): 0.436
  to 0.468, against the vendor set's 0.428 to 0.450. The rule reads the key row only; it would hide the PubChem-only
  loss. On 17 November the first set's PubChem-only gain (+0.058) moved the board by nothing visible, so a PubChem-only
  loss may also not show; this is not tested. If the hidden test holds a share of PubChem-only answers like CASMI 2022
  transfer (201 of 373 in the stratum), the set loses to the vendor set on the stratum.
- The view under-read the set's key-row gain over the vendor set (+0.013 on the mixture, +0.032 outside), as it
  under-reads npobt.

**The stage check.** The set through the stage on TIMS Bench plant standards places all 17 molecules as the harness's
plain view does (MRR 0.9412 both; [rare_view_stage_check.json](rare_view_stage_check.json)). A first run of the check
read 16 of 17: the harness took lambda from the base set, not from the set's own entry; corrected in `cfg_of` before
this check, after the external reading (the fit set lambda itself and was not affected). The default set does not read the new file, so
its output does not move.

## Use the view for another change

`rare_view.py` gives every set's per-molecule reciprocal ranks on the plain view, T1, T2 and both mixtures, under both
conditions (columns `<view>_<condition>`: views `plain`, `T1`, `T2`, `mixT1`, `mixT2`; conditions `noref`, every
reference of the answer hidden, and `twins`, board-like; also `<view>_in_shortlist`). One row per development molecule
with an annotated answer (1,011), with `dataset` and `fold`.

    # a set named in SETS ("default", "first set", "sibling", "vendor set", "vendor sibling", "sources set",
    # "ensemble alone", "npflag alone", "npshare alone"), or any set in weight_sets/ with its captured base
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/rare_view.py rr "vendor set" --out build/rare_view/vendor.parquet
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/rare_view.py rr <set name> --base e11 --form sub5_top3 --cos mean3 --out x.parquet

    # in Python (from the repository root): load once, read many sets or weights
    import sys; sys.path.insert(0, "pipeline/results/isomer_rank/scripts")
    import rare_view as R
    h = R.Harness(processes=6)                    # about a minute: the full tables, the targets
    df = h.rr(R.cfg_of("vendor set"), fast=True)  # a minute for a base's analogue term the first time, then seconds
    c = R.cfg_of("vendor set"); c.npobt = 2.2     # or change a prior-side weight in place
    df2 = h.rr(c, fast=True)

The bases are combined.md's captures in `/home/dean/mass-spec-exp-combined/build/combined/` (read only): b00 sim67 and
the plain prior, b10 the mean of three, b01 sim67 with the NP share before the shortlist, e11 the mean of three with it,
e10 the mean of three without it. A set whose shortlist differs from its base's gets no GLACIER, fragment or analogue
term for a candidate outside the base's shortlist. A change to a spectral term needs a new capture. Use T1 or its
mixture, with every reference hidden; read T2 as the case of a hidden test whose answers are rarely sold.

## Where the set is, and Kaggle

**The set is not a shipped set.** It was written into `weight_sets/` and read there; afterwards it was moved to
[rare_view_set.json](rare_view_set.json), because a set that extends another may not name lambda (the repository's
rule that each number is written once; `test_the_sets_of_weights_are_the_scored_pipelines_and_each_number_is_written_once`
fails with it in `weight_sets/`). To read it through the stage again, copy it back to
`pipeline/isomer_rank/weight_sets/ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-rare-view.json`.
To ship it, the integrator would choose between holding lambda at the base's 0.0143 and a new base set with lambda
-0.02. Lambda matters on development (information, not read outside): the set with lambda held at 0.0143 reads -0.0019
[-0.0042, +0.0001] on the mixture view, -0.0047 [-0.0071, -0.0026] on T1 and +0.0113 [+0.0066, +0.0162] on the plain
view, all with no reference left ([rare_view_lambda_check.json](rare_view_lambda_check.json)): a negative lambda helps
when the answers are poorly documented and costs when they are well documented.

Otherwise it would ship what the vendor set ships (the three checkpoints, npobt's table, GLACIER, the index, the
reference spectra, the analogue structures) and no new file. Its shortlist differs from the vendor set's, so GLACIER
simulates other entrants but the same number (100 per molecule): no time added (not measured on Kaggle). Nothing was
uploaded.

## Reproduce

    .venv/bin/python -I pipeline/results/isomer_rank/scripts/rare_view.py external      # the recorded external pairs
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/rare_view.py validate --processes 6
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/rare_view.py table
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/rare_view.py fit --processes 4
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/rare_view.py write-set
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/combined.py capture gnps_timstof_stress --base S_<the set> --processes 1
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/combined.py guard --set <the set>
    build/rare_view/reading.sh   # pipeline_readings.py --treatment-set <the set> on TIMS Bench, CASMI 2022 transfer, CASMI 2017
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/rare_view.py external-read
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/rare_view.py stage-check
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/rare_view_lambda_check.py   # information: lambda held at 0.0143

The guard, the reading and the stage check ran with the set in `weight_sets/` (commit `db2f59ff`); copy
[rare_view_set.json](rare_view_set.json) back there to run them again.

Inputs read in other checkouts (read only): combined.md's captures and the sets' stage runs
(`/home/dean/mass-spec-exp-combined/build/`), the sources set's stage run and its weighted table and set file
(`/home/dean/mass-spec-exp-source-prior/`), the default set's reading (`/home/dean/mass-spec-pubchem-only-share/build/`),
the ensemble experiment's pooled cosines, the structure-prior experiment's NP-likeness and the analogue lists. npobt's
table is copied from `/home/dean/mass-spec-ship-obtainable/build/isomer_rank/`. The list of T2's molecules is
[rare_view_t2_molecules.csv](rare_view_t2_molecules.csv) (source_prior_rare_view.csv of exp-source-prior).

# Follow-up (18 November, 12:35): step C on the views, and one fit of every weight on 0.65 × T1 + 0.35 × pseudo-PubChem-only

The manager asked to read branch `exp-annotated-refit`'s step-C set
(`ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c`: λ 0.094, b 10.6, c 4.35, npflag
4.40, npobt 1.49, f 3.61, l 0.16, an 2.49; read once outside: key row +0.051 [+0.018, +0.085] and PubChem-only -0.051
against the vendor set) on these views, then to fit every weight but a on 0.65 × the T1 view + 0.35 × the
pseudo-PubChem-only view (structure_prior.md's: each answer re-classed PubChem-only, its literature counts 0). Record:
[rare_view_followup.json](rare_view_followup.json).

**How.** Step C's shortlist is not the vendor set's (b and λ move it), so the harness takes each shortlisted row's
GLACIER, fragment, loss and analogue values from step C's own capture through the stage (exp-annotated-refit's
`build/annotated_refit/captures`), else from the vendor set's (e11). With them, step C's plain view reproduces its
capture's places on every molecule of TIMS Bench plant standards and Enveda natural products, both conditions; the
vendor set reads the same on the union as on its own base. All readings with every reference of the answer hidden
unless named; 1,011 molecules.

| set | plain | T1 | mixture T1 | pseudo-PubChem-only | objective (0.65 T1 + 0.35 PO) | plain, board-like |
|---|---:|---:|---:|---:|---:|---:|
| default | 0.5451 | 0.5328 | 0.5350 | 0.2063 | 0.4185 | 0.7064 |
| vendor set | 0.6045 | 0.5665 | 0.5731 | 0.3231 | 0.4813 | 0.7379 |
| step C | 0.6598 | 0.5582 | 0.5760 | 0.2338 | 0.4447 | 0.7717 |
| step C, λ 0.0143 | 0.6393 | 0.5786 | 0.5892 | 0.2426 | 0.4610 | 0.7594 |
| **step C vs the vendor set** | +0.0553 [+0.0428, +0.0680] | **-0.0083 [-0.0177, +0.0017]** | +0.0028 [-0.0064, +0.0121] | -0.0893 [-0.1024, -0.0758] | -0.0366 [-0.0453, -0.0278] | +0.0339 |
| step C, λ 0.0143, vs the vendor set | +0.0348 [+0.0241, +0.0455] | +0.0121 [+0.0034, +0.0210] | +0.0161 [+0.0075, +0.0249] | -0.0805 [-0.0939, -0.0664] | -0.0203 [-0.0286, -0.0119] | +0.0215 |
| step C vs the default | +0.1147 | +0.0254 | +0.0410 | +0.0276 | +0.0261 | +0.0653 |

**The step-C pair breaks the validation.** Outside, step C beats the vendor set on the key row by +0.051 [+0.018,
+0.085]. The plain view reads +0.055; T1 reads -0.008, the wrong sign. With the pair added (9 pairs, 7 whose interval
excludes zero), the mean absolute error is 0.0157 for the plain view, 0.0200 for T1 and 0.0191 for the mixture under T1;
signs 6, 6 and 7 of 7; correlation 0.42, 0.64 and 0.71. By the rule of the validation, neither T1 nor its mixture is
usable any more (T1 misses a sign; both have a larger error than the plain view). The view reads documentation terms
better than the plain view (the sources set) and spectral weights worse (step C's b and c cut to a third): T1 makes
the answers' prior weaker, so the spectral terms carry more of the ranking in the view than outside. The
pseudo-PubChem-only view gets step C's direction on PubChem-only answers right (-0.089; outside -0.051).

## One fit of every weight on 0.65 × T1 + 0.35 × pseudo-PubChem-only

**The rule** (`rare_view.py`, FIT2_RULE; committed in `305210d2` before any reading): every weight but a is fitted by
coordinate ascent from step C's weights, two passes at most, each on the grid start + k × step (k from -3 to 3,
extended one step at a time while the best value lies on the edge, up to 6 extensions; b, c and the NP and class
weights not below 0). Objective: 0.65 × the T1 view (draws 0 to 3) + 0.35 × the pseudo-PubChem-only view, every
reference hidden, pooled over the 1,011 molecules. Out of fold (all 8 draws). The set is written, as a full set without
`extends`, only if out of fold it beats both the vendor set and step C on the objective with 95 % intervals above zero.

| weights | λ | b | c | f | l | an | npflag | npobt | np_annotated | np_pubchem_only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| step C (the start) | 0.094 | 10.58 | 4.35 | 3.61 | 0.16 | 2.49 | 4.40 | 1.49 | 0.565 | 2.47 |
| the vendor set | 0.0143 | 30.40 | 17.77 | 2.69 | -0.16 | 1.86 | 3.40 | 1.10 | 0.565 | 2.47 |
| **the joint fit, all folds** | **-0.236** | 19.58 | 17.85 | 2.11 | 1.36 | **10.29** | **11.40** | 1.99 | 1.82 | 1.87 |
| range over the five folds | -0.42 to -0.24 | 19.6 to 25.6 | 16.4 to 17.9 | 1.36 to 3.61 | 0.76 to 1.06 | 9.7 to 10.9 | 8.4 to 11.4 | 1.99 to 2.99 | 0.82 to 1.82 | 1.87 to 2.47 |

No weight ends on the edge of its grid (652 points read). The fit moves far from both sets: a negative literature
weight (a candidate's PubMed and patent counts now count against it), an analogue weight four to five times the
others', and npflag 11.4 (a flagged annotated candidate takes almost all of its class's share).

| out of fold, vs | objective | T1 | pseudo-PubChem-only | mixture T1 | plain view | plain, board-like |
|---|---|---|---|---|---|---|
| the vendor set | **+0.0582 [+0.0488, +0.0680]** | +0.0242 [+0.0140, +0.0346] | +0.1214 [+0.1062, +0.1357] | -0.0087 [-0.0188, +0.0018] | **-0.1637 [-0.1836, -0.1449]** | -0.0680 |
| step C | **+0.0948 [+0.0842, +0.1052]** | +0.0325 [+0.0213, +0.0430] | +0.2107 [+0.1929, +0.2291] | -0.0115 [-0.0215, -0.0020] | -0.2190 [-0.2395, -0.1984] | -0.1018 |

**The rule is met**, so the set `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-rare-joint`
was written (`rare_view.py write-set2`, a full set: the vendor set resolved over `ranker-mean-of-three`, every number
copied from the files or the record; commit `6ac40ce5`, before any external reading). Its gain sits wholly in the
pseudo views: on the plain view, the well-documented development answers, it loses 0.16 to the vendor set. Two
warnings stand before the reading: the T1 view no longer passes its own validation (above), and the objective leaves
out the answers with a public spectrum (the archive's 16 % to 19 %), on which this set loses most.

**The external check** (read once: `pipeline_readings.py --treatment-set`, library off, 424 structures simulated on
CASMI 2022 transfer; board-like; paired against the default of the same tree, the vendor set's run of exp-combined and
step C's run of exp-annotated-refit, whose default places equal this tree's on all 468 and 164 molecules; step C's key
row reproduces at +0.123 against the default). [rare_view_external2.json](rare_view_external2.json). **T1 draws the
answers' documentation from CASMI 2022 transfer's own key-row answers, so this reading is not independent of the target.**

| dataset | row | n | the set vs the default | vs the vendor set | vs step C |
|---|---|---:|---|---|---|
| CASMI 2022 transfer | key row | 172 | +0.0802 [+0.0330, +0.1275] | +0.0086 [-0.0302, +0.0461] | **-0.0428 [-0.0814, -0.0066]** |
| CASMI 2022 transfer | PubChem-only answers | 201 | +0.0339 [-0.0049, +0.0726] | -0.0177 [-0.0474, +0.0103] | +0.0336 [-0.0005, +0.0677] |
| CASMI 2022 transfer | the whole stratum | 373 | +0.0553 [+0.0243, +0.0860] | -0.0056 [-0.0295, +0.0175] | -0.0016 [-0.0262, +0.0241] |
| CASMI 2022 transfer | whole dataset | 468 | +0.0409 [+0.0151, +0.0663] | -0.0102 [-0.0301, +0.0092] | -0.0079 [-0.0284, +0.0119] |
| CASMI 2017 | whole dataset | 164 | +0.0346 [+0.0096, +0.0631] | +0.0194 [+0.0012, +0.0397] | -0.0270 [-0.0527, -0.0024] |
| CASMI 2017 | key row | 16 | +0.1493 [+0.0322, +0.2979] | +0.1161 [+0.0110, +0.2542] | -0.0515 [-0.1952, +0.0719] |

**The objective did not predict the external check.** On development it put the set +0.058 above the vendor set and
+0.095 above step C. Outside, weighted the same way (0.65 × key row + 0.35 × PubChem-only row), it reads -0.001 against
the vendor set and -0.016 against step C; it loses to step C on the key row and on CASMI 2017. The repository's
forecast is 0.430 to 0.455, under step C's 0.441 to 0.479. **Nothing is proposed.** The set sits between the two
ends of the trade (key row between the vendor set and step C; PubChem-only answers between them too), with weights
far from either.

**The guard** (GNPS timsTOF stress, never seen, folds 0 to 4; the set captured through the stage, its places against
the default's reading and the vendor set's and step C's own captures of exp-annotated-refit; captured before the
external reading, read after it). [rare_view_guard2.json](rare_view_guard2.json).

| answers | condition | n | vs the default | vs the vendor set | vs step C |
|---|---|---:|---|---|---|
| PubChem-only | board-like | 150 | -0.0548 [-0.0986, -0.0179] | -0.0527 [-0.0872, -0.0235] | -0.0086 [-0.0407, +0.0209] |
| PubChem-only | no reference left | 150 | -0.1971 [-0.2627, -0.1339] | **-0.1806 [-0.2311, -0.1305]** | -0.0508 [-0.1150, +0.0145] |
| annotated | board-like | 147 | +0.0276 [-0.0086, +0.0620] | +0.0025 [-0.0326, +0.0355] | +0.0202 [-0.0234, +0.0664] |
| annotated | no reference left | 147 | -0.0007 [-0.0432, +0.0396] | -0.0374 [-0.0792, +0.0030] | -0.0198 [-0.0711, +0.0293] |

The guard warns strongly: the stress set's PubChem-only answers, which have public spectra and literature, lose 0.18
against the vendor set with no reference left. The negative literature weight works against any answer that is
documented.

**What the follow-up shows.** A view that only redraws the answer's documentation cannot stand in for the hidden test
when the spectral weights are free: the fit used the freedom to turn the documentation against the development answers
(λ -0.24, npflag 11.4) and to lean on the analogue term (an 10.3), and none of it carried to CASMI 2022 transfer. The
plain development view predicted step C's external gain over the vendor set (+0.055 against +0.051) better than T1
(-0.008). Step C remains the better candidate of the three.
