# Spectral weights that differ by the candidate's class (18 November 2026)

Branch `exp-class-weights` (from `exp-annotated-refit`). Script: [`scripts/class_weights.py`](scripts/class_weights.py).
Record: [class_weights.json](class_weights.json).

**The result: the trade is still there, and the rule is not met.** With the PubChem-only candidates' own ranker and
GLACIER weights and a class margin, chosen out of fold on 0.65 × the plain view + 0.35 × the pseudo-PubChem-only view,
the pseudo view gains **+0.079 [+0.068, +0.092]** over step C but the plain view loses **0.023 [−0.029, −0.017]**
(board-like, 1,029 development molecules). The rule needed the plain view's interval to include zero, so no set was
written, and CASMI 2022 transfer, CASMI 2017 and the guard were not read. No out-of-fold mix holds the plain view and
gains on the pseudo view: at 0.90/0.10 the plain view holds (+0.001) and the pseudo view does not move (−0.002); at
0.85/0.15 the pseudo view gains +0.016 and the plain view loses 0.003 beyond its interval. The class weights move the
frontier outwards, though: against the vendor set the chosen weights hold the plain view (+0.008 [−0.002, +0.018]) and
gain +0.037 [+0.029, +0.047] on the pseudo view, and for the vendor set's pseudo gain over step C (+0.042) they lose
0.007 on the plain view, not 0.030. The stage has the option (off by default; every shipped set gives its old output),
but nothing ships.

**The second question** (below; weaker evidence, its mix chosen from the frontier): a set at the vendor set's pseudo
level that beats it on the plain view. Its development rule was met and the set
`ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c-class-weights` was written. Read
once on CASMI 2022 transfer, its key row gains +0.093 against the default and +0.022 [−0.016, +0.058] against the vendor
set; its PubChem-only answers hold the vendor set's level (+0.005 [−0.024, +0.033]; +0.057 against the default). The
success written beforehand (the key row above the vendor set's beyond its interval) is not met. Forecast 0.433 to 0.462.
The guard warns: GNPS timsTOF stress's PubChem-only answers fall to step C's level (−0.023 against the vendor set).

## The question

Step C of [annotated_refit.md](annotated_refit.md) (the vendor set refitted on the plain development view: λ 0.094,
b 10.58, c 4.35) and the vendor set (λ 0.0143, b 30.4, c 17.8) mark the two ends of a trade. On CASMI 2022 transfer's
key row (annotated answers) step C gains +0.123 against the default and the vendor set +0.072; on the PubChem-only
answers of the same stratum step C gains +0.000 and the vendor set +0.052. Lower spectral weights help an annotated
answer against its annotated isomers. They hurt a PubChem-only answer, because only spectral evidence lets it pass the
annotated candidates' class prior. Every fit so far used one b and one c for every candidate. Here a PubChem-only
candidate's two cosines take their own weights.

## How

- **The score.** An annotated candidate keeps step C's score. A PubChem-only candidate's ranker cosine takes the weight
  b_P and its GLACIER cosine c_P, and its prior takes the class margin m:

      annotated:     prior + a * formula + b_A * cos + [shortlisted] (c_A * glacier + f * frag + l * loss + an * ana)
      PubChem-only:  prior + m + a * formula + b_P * cos + [shortlisted] (c_P * glacier + f * frag + l * loss + an * ana)

- **The centring, and why the margin is a free number.** The stage keeps both cosines raw: score.py writes
  spectral = b × cosine, and combiner.py writes simulated = c × GLACIER's cosine on the shortlisted rows and 0 beyond.
  Only the fragment, loss and analogue terms are centred (on the shortlisted candidates of their formula), and they keep
  one weight for both classes. With a raw cosine, b_P above b_A lifts every PubChem-only candidate by (b_P − b_A) × cos
  against the annotated ones (the mean ranker cosine of step C's shortlisted rows is 0.371, so b_P 30 against b_A 10.6
  is a lift of about 7 nats). The margin m takes that lift back; it is fitted with b_P and c_P and reported. A margin on
  every PubChem-only candidate's prior is the same as another PubChem-only share q'
  (log(q'/(1 − q')) = log(q/(1 − q)) + m). For the grid, m = m0 − (b_P − b_A) × 0.371 − (c_P − c_A) × 0.157, the two
  numbers being the mean cosines of step C's shortlisted rows on the development datasets, so that m0 = 0 leaves a
  candidate of average cosines where it was. The margin applies in the shortlist's score and in the final score.
- **The fit**, out of fold on folds 0 to 4: for each fold k, every other weight at step C's fit without fold k, the
  grid point (b_P in {b_A, 15, 20, 25, 30.4}, c_P in {c_A, 8, 12, 17.77}, m0 in {−3, −2, −1, −0.5, 0, 0.5, 1, 2}; 160
  points) that maximises 0.65 × the plain view's board-like MRR@25 + 0.35 × the pseudo-PubChem-only view's MRR@25 over
  the molecules of the other four folds is read on fold k; the five readings are pooled over the 1,029 development
  molecules (Enveda natural products 168, TIMS Bench plant standards 17, Public natural products never seen 844). The
  pseudo-PubChem-only view re-classes each never-seen development answer as PubChem-only (flags off, literature zero,
  the shortlist drawn again). Paired by molecule against step C read the same way; 95 % bootstrap intervals (2,000
  resamples, seed 0).
- **The terms of the shortlisted rows** are those of step C's own stage run on the development datasets
  (exp-annotated-refit's capture). A row outside its shortlist takes the vendor set's capture's terms when that capture
  shortlisted it (27,947 rows in all), and otherwise none (the harness's limit).
- **Checks.** The harness reproduces exp-annotated-refit's recorded readings molecule by molecule: step C out of fold
  (1,029 of 1,029 molecules on the plain view, with no reference left and on the pseudo view; board-like 0.7552, no
  reference 0.6459, pseudo 0.5517), the vendor set as written (1,029 of 1,029 on all three; 0.7250, 0.5939, 0.5934),
  step C against the vendor set (+0.0303, +0.0520, −0.0417), and the external rows of both sets from
  exp-annotated-refit's stage runs (equal on every row). With the vendor capture's terms added, step C reads the same
  to four decimals (1,027 of 1,029 molecules equal).

## The rule, written before any grid reading (commit `3da9970f`)

A set is written only if, paired by molecule against step C, out of fold, (i) the plain view's board-like difference
has an interval that includes zero or lies above it, and (ii) the pseudo view's difference has an interval wholly above
zero. Otherwise nothing is written and the external check is not read.

## The development reading (out of fold, the rule's mix)

Board-like MRR@25 unless named; 1,029 molecules; paired by molecule, 95 % intervals.

| reading | level | vs step C | vs the vendor set |
|---|---:|---|---|
| plain view, board-like | 0.7325 | **−0.0227 [−0.0286, −0.0171]** (3 up, 121 down) | +0.0075 [−0.0019, +0.0175] |
| plain view, no reference left | 0.5972 | −0.0487 [−0.0567, −0.0403] | +0.0033 [−0.0095, +0.0176] |
| pseudo-PubChem-only view | 0.6309 | **+0.0791 [+0.0681, +0.0916]** (278 up, 12 down) | +0.0374 [+0.0286, +0.0472] |
| plain view, timsTOF standards (185) | 0.8707 | −0.0138 [−0.0282, −0.0032] | |
| pseudo view, timsTOF standards (185) | 0.8104 | +0.0767 [+0.0499, +0.1074] | |

Step C reads 0.7552, 0.6459 and 0.5517 (plain, no reference, pseudo); the vendor set 0.7250, 0.5939 and 0.5934. The
folds chose b_P 15 to 20 (step C's b_A 9.1 to 11.5), c_P 8 in four folds and c_A in one, and margins m of −1.0 to −3.9
(m0 0 to +1). No choice lies on the grid's edge. **The rule is not met** (condition (i) fails), so `choose-all`, `write`,
the stage check, the guard and the external check were not run.

## The frontier

Each row paired against step C, pooled over the 1,029 molecules. The out-of-fold rows under mixes other than 0.65/0.35
were read from the same grid after the rule's reading, as information; the in-sample rows are single grid points read
on every fold and picked after seeing the grid, so they are not a fair choice.

| reading | plain view, board-like | pseudo-PubChem-only view | no reference left |
|---|---|---|---|
| out of fold, plain only (1.00/0.00): the margin alone, m0 −3 | +0.0044 [+0.0022, +0.0070] | −0.0571 [−0.0668, −0.0479] | +0.0046 |
| out of fold, 0.90/0.10 | +0.0010 [−0.0012, +0.0032] | −0.0024 [−0.0087, +0.0034] | −0.0011 |
| out of fold, 0.85/0.15 | −0.0030 [−0.0057, −0.0006] | +0.0161 [+0.0082, +0.0240] | −0.0090 |
| out of fold, 0.80/0.20 | −0.0074 [−0.0110, −0.0041] | +0.0418 [+0.0321, +0.0515] | −0.0215 |
| **out of fold, 0.65/0.35 (the rule's)** | **−0.0227 [−0.0286, −0.0171]** | **+0.0791 [+0.0681, +0.0916]** | −0.0487 |
| out of fold, 0.50/0.50 | −0.0493 [−0.0584, −0.0401] | +0.1155 [+0.1019, +0.1306] | −0.1058 |
| in sample, b_P 15, c_P 8, m0 −1 | −0.0001 [−0.0023, +0.0019] | +0.0101 [+0.0037, +0.0166] | −0.0032 |
| in sample, b_P 25, c_A, m0 −2 | −0.0019 [−0.0046, +0.0006] | +0.0159 [+0.0088, +0.0231] | −0.0047 |
| the vendor set as written | −0.0303 [−0.0400, −0.0202] | +0.0417 [+0.0335, +0.0506] | −0.0520 |

- **The trade is still there.** Every gain on the pseudo view costs the plain view; out of fold, the plain view's interval
  leaves zero just where the pseudo view's gain leaves it (between 0.90 and 0.85).
- **But the frontier lies outside the vendor set's.** For the vendor set's pseudo gain (+0.042) the class weights lose
  0.007 on the plain view (0.80/0.20), the vendor set 0.030. At the rule's mix they match the vendor set on the plain
  view and gain 0.037 more on the pseudo view. The steep part is cheap: the first +0.01 to +0.016 on the pseudo view
  costs 0.000 to 0.003 on the plain view.
- **A lower PubChem-only share alone** (the margin at m0 −3, step C's b and c) gains +0.004 on the plain view and loses
  0.057 on the pseudo view, as pubchem_only_share.md found for the share.

## On Kaggle

Nothing ships, and nothing was uploaded. A set with class weights would need no change to the notebook path: the three
numbers live in the set's file, the stage reads each candidate's class from the index's flags it already reads, and
`notebook.py`'s inputs (checkpoints, GLACIER, npobt's table) follow from b, c and npobt as for step C's set. Its cost is
three array operations over the candidates (not measured; well under a second for 400 molecules).

## The option in the stage

`combiner.CLASS_WEIGHTS_RULE`: a set that names `b_pubchem_only`, `c_pubchem_only` and `pubchem_only_margin` (all three
or none) scores a PubChem-only candidate's ranker cosine by `b_pubchem_only` and its GLACIER cosine by
`c_pubchem_only`, and adds the margin to its prior, in the shortlist's score and the final score; a molecule without a
ranker cosine keeps b 0 in both classes. No shipped set names them. `pipeline/tests/test_class_weights.py`: every
shipped set configures without class weights and its combiner output does not depend on the rows' classes; by hand for
a set that names them; at b_P = b, c_P = c and a margin of 0 the output is the set's own. The stage's tests pass but
`test_a_simulation_made_by_the_stage_is_the_store_s`, which fails on the base branch's stage and combiner too (GLACIER's
simulation bit for bit; unrelated).

## Reproduce

    .venv/bin/python -I pipeline/results/isomer_rank/scripts/class_weights.py check       # the reproductions: build/class_weights/check.json
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/class_weights.py grid        # the grid out of fold and the rule: build/class_weights/grid.json (about 18 min, 5 processes)
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/class_weights.py frontier    # the frontier and the record class_weights.json

The vendor table (`coconut_obtainable.parquet` of `ship-obtainable`) must be in this checkout's `build/isomer_rank/`.

# The second question (the manager's follow-up, 18 November 2026, 14:00)

**Is there a set at least the vendor set's on the PubChem-only side and clearly better than it on the annotated side?**
The first rule asked whether a set holds step C's plain view; the answer was no. This question is another one, and it
is **weaker evidence**: its mix, 0.80 plain / 0.20 pseudo, was chosen from the frontier table above, after the grid was
read, because there the pseudo view matches the vendor set's level against step C (+0.042 for both).

## The second rule, written before its reading (commit `f4b9cc17`)

Out of fold on the 1,029 development molecules (the same grid and folds), board-like, paired by molecule against the
vendor set as written: write the set only if (i) the plain view beats the vendor set with an interval wholly above zero,
and (ii) the pseudo view is not worse than the vendor set (its interval includes zero or lies above it). The set's
class weights are then chosen at this mix on every development fold with step C's every-fold weights. Success on the
external check, written at the same time: on CASMI 2022 transfer, the set's key row above the vendor set's (paired
interval wholly above zero) and its PubChem-only row not below the vendor set's (paired interval includes zero or lies
above it).

## Its development reading (out of fold, mix 0.80 / 0.20)

| reading | level | vs the vendor set | vs step C |
|---|---:|---|---|
| plain view, board-like | 0.7478 | **+0.0229 [+0.0130, +0.0326]** (137 up, 60 down) | −0.0074 [−0.0110, −0.0041] |
| plain view, no reference left | 0.6244 | +0.0305 [+0.0181, +0.0439] | −0.0215 [−0.0274, −0.0158] |
| pseudo-PubChem-only view | 0.5935 | **+0.0001 [−0.0082, +0.0085]** (117 up, 145 down) | +0.0418 [+0.0321, +0.0515] |

**The second rule is met.** The folds chose b_P 20 (three folds), b_A and 25, c_P 8 (four folds) and c_A, m0 −0.5 and −1.
The every-fold choice (`choose-all`, step C's every-fold weights, the 1,029 molecules) is b_P 25, c_P = c_A 4.35, m0 −1,
so the class margin is −6.35 (in sample: plain 0.750 against step C's 0.758, pseudo 0.604 against 0.550). The set
`ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c-class-weights` was written by
`class_weights.py write` from that record: step C's set entry for entry, with `b_pubchem_only` 25, `c_pubchem_only`
4.3521 and `pubchem_only_margin` −6.3513. `test_the_class_weight_set_ships_what_step_c_ships_and_differs_in_its_class_weights_only`:
the same datasets attached, notebook inputs and checkpoints as step C's set; an annotated candidate's score is step C's.

## The external check, read once

The set run through the ranking stage end to end on CASMI 2022 transfer and CASMI 2017 (`class_weights_external.sh`:
`pipeline_readings.py --treatment-set`, library off, the reading's inputs, the three checkpoints' cosine caches, GLACIER
simulating what no store held). Board-like, paired by molecule. The default's places in this branch's tree equal
exp-combined's on every molecule (468 and 164); the vendor set's places are exp-combined's stage run, step C's
exp-annotated-refit's.

| dataset | row | n | new vs the default | new vs the vendor set | new vs step C |
|---|---|---:|---|---|---|
| CASMI 2022 transfer | **key row**: never seen, no reference spectrum left, annotated answer | 172 | +0.0933 [+0.0462, +0.1407] | **+0.0217 [−0.0155, +0.0583]** | −0.0298 [−0.0506, −0.0129] |
| CASMI 2022 transfer | **PubChem-only answers** of the same stratum | 201 | +0.0570 [+0.0204, +0.0923] | **+0.0054 [−0.0235, +0.0325]** | +0.0567 [+0.0293, +0.0859] |
| CASMI 2022 transfer | the whole stratum | 373 | +0.0737 [+0.0443, +0.1029] | +0.0129 [−0.0092, +0.0345] | +0.0168 [−0.0011, +0.0355] |
| CASMI 2022 transfer | whole dataset | 468 | +0.0628 [+0.0385, +0.0891] | +0.0116 [−0.0067, +0.0302] | +0.0139 [+0.0001, +0.0284] |
| CASMI 2017 | whole dataset | 164 | +0.0472 [+0.0126, +0.0832] | +0.0320 [+0.0062, +0.0592] | −0.0144 [−0.0351, +0.0032] |
| CASMI 2017 | never seen, no reference spectrum left | 20 | +0.1875 [+0.0596, +0.3370] | +0.1185 [+0.0144, +0.2503] | −0.0055 [−0.1291, +0.1197] |

For reference, against the default: the vendor set +0.0716 (key row) and +0.0516 (PubChem-only); step C +0.1230 and
+0.0003.

**The success written beforehand is not met.** The PubChem-only row holds the vendor set's level (+0.005 [−0.024,
+0.033]), but the key row's gain over the vendor set (+0.022) has an interval that includes zero. The set sits between
the two ends: it keeps the vendor set's PubChem-only gain and adds about 40 % of step C's key-row gain over the vendor
set (+0.022 of +0.051). Of the three sets compared here, it reads highest on the whole stratum and the whole dataset
(against step C +0.017 [−0.001, +0.036] and +0.014 [+0.000, +0.028]; against the vendor set +0.013 and +0.012, both
intervals including zero).

**The forecast** by the repository's rule (0.26 to 0.57 of the key row's gain of +0.093, from 0.409): **0.433 to
0.462**. Step C's is 0.441 to 0.479, the vendor set's 0.428 to 0.450. The same cautions as annotated_refit.md: the
vendor set's npobt column was chosen partly from this key row's composition, and the mix of the second rule was chosen
after the grid was read.

Because the success was not met, the local dry run of the notebook (step 4 of the follow-up) was not started.

## The stage check and the guard

**The stage places every development answer as the harness does**: the set run through the stage on the development
datasets (`class_weights_capture.py`), each molecule's place from the stage's own scores against the harness's reading
of the same set (step C's every-fold weights, the class weights written, the capture's terms): 1,029 of 1,029
molecules, board-like and with no reference left (`class_weights.py stage-check`).

**The guard** (GNPS timsTOF stress, never seen by the ranker, folds 0 to 4; read after the external check, never
fitted on): the first sample of annotated_refit.md (150 PubChem-only and 147 annotated answers; the set's capture) and
its second sample (150 more PubChem-only answers; the set run through the stage on exp-annotated-refit's subset and
cosine caches). Board-like:

| answers | n | new vs the default | new vs the vendor set | new vs step C |
|---|---:|---|---|---|
| PubChem-only, both samples | 300 | −0.0388 [−0.0619, −0.0163] | **−0.0229 [−0.0381, −0.0085]** (first −0.038, second −0.008) | −0.0007 [−0.0135, +0.0122] |
| PubChem-only, both samples, no reference left | 300 | −0.1241 | −0.0980 [−0.1286, −0.0690] | −0.0151 [−0.0410, +0.0104] |
| annotated, first sample | 147 | +0.0191 [−0.0147, +0.0551] | −0.0060 [−0.0422, +0.0300] | +0.0117 [−0.0033, +0.0307] |

**The guard warns** as it warned for step C: on this stress set the class weights' PubChem-only answers read at step C's
level (−0.001 against it), not the vendor set's (−0.023 against it), unlike CASMI 2022 transfer's PubChem-only row,
which holds the vendor set's level. The stress set's PubChem-only answers are largely synthetic products with rough
precursors; which of the two the hidden test resembles is not known.

## Reproduce the second question

    .venv/bin/python -I pipeline/results/isomer_rank/scripts/class_weights.py rule2         # the second rule's reading (from the grid)
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/class_weights.py choose-all    # the every-fold choice at 0.80 / 0.20
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/class_weights.py write
    pipeline/results/isomer_rank/scripts/class_weights_external.sh <the set>
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/class_weights.py external
    .venv/bin/python -I -u pipeline/results/isomer_rank/scripts/class_weights_capture.py <the set> 6 enveda_natural_products timsbench_plant_standards public_natural_products gnps_timstof_stress
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/class_weights.py guard2-run
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/class_weights.py guard
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/class_weights.py stage-check
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/class_weights.py record        # class_weights.json

## The dry run (the manager's request after the external check; local, nothing uploaded)

Asked so that the set is ready if the user wants it as a middle candidate between the vendor set and step C. The
success written before the external check was **not met**, and this does not change that.

`kaggle_upload.py prepare --weights ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c-class-weights`
builds the three local folders without uploading: `build/kaggle/code/` (code.zip of commit `2d8603f6`, which holds the
set's file and the class-weight option), `build/kaggle/ranker/` (sim67.pt, sim50.pt, final30.pt, glacier_msg.ckpt, the
RDKit wheels) and `build/kaggle/obtainable/` (the table, SHA-256 2b647d45…, the same as `ship-obtainable`'s).

**What ships, against step C's set** ([class_weights_ship_check.json](class_weights_ship_check.json),
`scripts/class_weights_ship_check.py`, refit_ship_check.py with step C as the reference): the datasets attached (index,
reference, code, ranker, analogue, obtainable), the kernel metadata, the further checkpoints (sim50.pt, final30.pt), the
notebook's inputs and the keyword arguments the notebook's main hands to `submission.run` are equal, but for the set's
name (`weights`); the notebook's source differs in its WEIGHTS line only.

**The dry run** (`scripts/dry_run_notebook.py <the set> --input-dir <a directory in the session's scratch space> --cpus
0,1,2,3`: the notebook's own source with its WEIGHTS line, code.zip extracted by its main, 4 pinned CPUs, no GLACIER
store or cache, the public placeholder test file and npobt's table in a stand-in directory outside every `build/`) ran
from 14:21 to 15:06 ([dry_run_notebook_ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c-class-weights.json](dry_run_notebook_ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c-class-weights.json)):
**2,717 s** wall, exit 0; the three checkpoints' cosines 1,069 s, NP-likeness 463 s, GLACIER 1,126 s simulating all
38,168 shortlisted structures (none from a store), fragments and analogues 47 s. The stage logged the class weights
(b 25, c 4.3521, margin −6.3513 on 3,676,671 PubChem-only candidates), npflag 4.4002 and npobt 1.4897, and 1,393
annotated candidates in the table. `submission.csv`: 400 molecules, none with the fallback guess; it passes the
submission's own check with every guess parsed in RDKit (SHA-256 e9b45754…). Step C's set took 2,449 to 3,376 s for the
same scorers on this machine (its own dry runs, the box loaded differently); on Kaggle the set should take what step C's
and the vendor set's take (about 7,900 to 8,000 s estimated; not measured).

**The commands that would upload and run it** (written down, not run; each needs the Kaggle CLI logged in; the last is
the user's call). Under `--variant class-weights` the notebook attaches `USER/mass-spec-pipeline-code-class-weights` and
`USER/mass-spec-ranker-class-weights` and keeps the shared `USER/mass-spec-coconut-obtainable`, whose version 1 holds
the same table (SHA-256 2b647d45…) and is reused, not uploaded again.

    cd /home/dean/mass-spec-exp-class-weights     # a clean commit of this branch; code.zip records it
    # 1. creates USER/mass-spec-pipeline-code-class-weights (this commit's code.zip: the set's file and the class-weight option)
    .venv/bin/python -I pipeline/deploy/kaggle_upload.py code --variant class-weights
    # 2. creates USER/mass-spec-ranker-class-weights: sim67.pt, sim50.pt, final30.pt, glacier_msg.ckpt, the RDKit wheels (1.4 GB)
    .venv/bin/python -I pipeline/deploy/kaggle_upload.py ranker --variant class-weights --weights ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c-class-weights
    # 3. creates the notebook USER/mass-spec-pipeline-submit-class-weights (version 1), runs it on the public test file, downloads its output
    .venv/bin/python -I pipeline/deploy/kaggle_upload.py notebook --variant class-weights --weights ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c-class-weights --wait-minutes 240
    # 4. the submission, after its output is checked (build/kaggle/notebook/output/)
    kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k USER/mass-spec-pipeline-submit-class-weights -v 1 -f submission.csv -m "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c-class-weights, code <commit>"

# The third question (the manager's last follow-up, 18 November 2026, 15:07): the 0.65 / 0.35 end against the vendor set

**Why.** The board read the vendor set at 0.420 (the first set 0.418, the sibling 0.407, the default 0.409). The three
board moves (+0.009, −0.002, +0.011) follow each set's PubChem-only row on CASMI 2022 transfer (+0.058, −0.009, +0.052)
or its whole dataset, not its key row. Four scores inside the board's noise prove little. The set this reading favours
is the first rule's own mix, 0.65 / 0.35, chosen before any grid was seen; out of fold it held the vendor set's plain
view and beat it on the pseudo view.

**The third rule, written before its external reading (commit `a1fa6328`).** Development: the plain view not worse
than the vendor set and the pseudo view above it beyond its interval, out of fold (measured in the first reading:
+0.0075 [−0.0019, +0.0175] and +0.0374 [+0.0286, +0.0472]; **met**). Success on the external check, each by the paired
difference against the vendor set: CASMI 2022 transfer's PubChem-only row above the vendor set's beyond its interval,
and the key row and CASMI 2017 not below it.

**The set.** The every-fold choice at 0.65 / 0.35 (step C's every-fold weights, the 1,029 molecules) is b_P 15, c_P 8,
m0 +1, so the class margin is −1.214 (in sample: plain 0.737, pseudo 0.636; step C 0.758 and 0.550). Written by
`class_weights.py write --which p35` as
`ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable-refit-c-class-weights-p35`. It ships
exactly what the 0.80 / 0.20 set ships (`test_the_p35_set_ships_what_the_class_weight_set_ships_and_differs_in_its_class_weights_only`:
the same datasets, notebook inputs and checkpoints; only the three class weights and the provenance differ).

## Its external check, read once

Board-like, paired by molecule, through the stage end to end as for the 0.80 / 0.20 set.

| dataset | row | n | vs the default | vs the vendor set | vs step C | vs the 0.80 / 0.20 set |
|---|---|---:|---|---|---|---|
| CASMI 2022 transfer | key row | 172 | +0.0563 [+0.0093, +0.1002] | −0.0153 [−0.0541, +0.0213] | −0.0667 [−0.0922, −0.0440] | −0.0369 [−0.0560, −0.0194] |
| CASMI 2022 transfer | **PubChem-only answers** | 201 | +0.0913 [+0.0521, +0.1316] | **+0.0397 [+0.0087, +0.0704]** | +0.0910 [+0.0607, +0.1195] | +0.0343 [+0.0139, +0.0552] |
| CASMI 2022 transfer | the whole stratum | 373 | +0.0752 [+0.0445, +0.1056] | +0.0144 [−0.0096, +0.0374] | +0.0183 [−0.0024, +0.0384] | +0.0015 [−0.0130, +0.0160] |
| CASMI 2022 transfer | whole dataset | 468 | +0.0626 [+0.0367, +0.0901] | +0.0114 [−0.0070, +0.0315] | +0.0137 [−0.0030, +0.0303] | −0.0002 [−0.0115, +0.0110] |
| CASMI 2017 | whole dataset | 164 | +0.0237 [−0.0086, +0.0556] | +0.0084 [−0.0127, +0.0298] | −0.0380 [−0.0610, −0.0184] | −0.0236 [−0.0397, −0.0099] |

**The success written beforehand is met**: the PubChem-only row gains +0.040 over the vendor set beyond its interval,
and neither the key row (−0.015) nor CASMI 2017 (+0.008) falls below the vendor set's beyond its interval.

**The four points of the frontier on the external check** (each against the default, board-like):

| set | key row (172) | PubChem-only row (201) | whole dataset (468) | CASMI 2017 (164) |
|---|---:|---:|---:|---:|
| the vendor set | +0.072 | +0.052 | +0.051 | +0.015 |
| class weights, 0.65 / 0.35 (`-class-weights-p35`) | +0.056 | **+0.091** | +0.063 | +0.024 |
| class weights, 0.80 / 0.20 (`-class-weights`) | +0.093 | +0.057 | +0.063 | +0.047 |
| step C | +0.123 | +0.000 | +0.049 | +0.062 |

**The forecasts.** By the repository's rule (0.26 to 0.57 of the key row's gain of +0.056): **0.424 to 0.441**.
Separately, the manager's reading of four board scores, which is not the repository's rule: 0.409 + 0.18 × the
PubChem-only row's gain (+0.091) = **0.425**, and 0.409 + 0.25 × the whole dataset's gain (+0.063) = **0.425**.

## Its stage check and guard

**The stage places every development answer as the harness does**: 1,029 of 1,029 molecules, board-like and with no
reference left (`class_weights.py stage-check --which p35`).

**The guard** (GNPS timsTOF stress, the two samples as above; read after the external check), board-like:

| answers | n | vs the default | vs the vendor set | vs step C | vs the 0.80 / 0.20 set |
|---|---:|---|---|---|---|
| PubChem-only, both samples | 300 | −0.0430 [−0.0676, −0.0191] | **−0.0271 [−0.0438, −0.0111]** | −0.0050 [−0.0213, +0.0109] | −0.0043 [−0.0144, +0.0052] |
| annotated, first sample | 147 | +0.0254 [−0.0075, +0.0591] | +0.0002 [−0.0329, +0.0318] | +0.0180 [−0.0026, +0.0403] | +0.0063 [−0.0100, +0.0217] |

**The guard warns again.** On the stress set's PubChem-only answers the 0.65 / 0.35 set reads at step C's and the
0.80 / 0.20 set's level, 0.027 below the vendor set, although on CASMI 2022 transfer's PubChem-only answers it is 0.040
above it. All three class-weight and refit sets lower b and c for the annotated candidates and differ from the vendor
set there; the stress set's PubChem-only answers (many synthetic products, rough precursors) do not follow CASMI 2022
transfer's.

## Reproduce the third question

    .venv/bin/python -I pipeline/results/isomer_rank/scripts/class_weights.py rule3
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/class_weights.py choose-all --which p35
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/class_weights.py write --which p35
    build/class_weights/chain_p35.sh's steps: class_weights_external.sh <the set>; class_weights_capture.py <the set> 6 <the three development datasets> gnps_timstof_stress;
        class_weights.py guard2-run --which p35; class_weights.py stage-check --which p35
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/class_weights.py external --which p35
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/class_weights.py guard --which p35
    .venv/bin/python -I pipeline/results/isomer_rank/scripts/class_weights.py record
