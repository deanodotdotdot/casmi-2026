# A deeper or better shortlist (17 November 2026)

**Result: no variant gains, and none is proposed.** A deeper shortlist (200 candidates with every term) and a cascade
(the fragment, loss and analogue terms on the first 500, GLACIER's term on the first 100 by the score with them) each
move CASMI 2022 transfer's key row by less than 0.001 of MRR@25, with intervals that hold 0: the board forecast is no
move. The development datasets read no change either. A deeper shortlist does hold more of the answers (85 % of the
stratum's answers for 200, against 80 % for 100), but the answers it adds stay far below the first 25: the obstacle is
the score gap, not the shortlist. The default set and its output are unchanged; this branch adds the harness and this
page. The rule below was written and committed before any reading of the external check, and the readings follow it.

## The question

The default set of weights, `ranker-glacier-fragments-analogues`, computes GLACIER's simulated-spectrum cosine and the
fragment, loss and analogue terms only on each molecule's first 100 candidates by the ranker-only score (the class
prior, the literature counts, the formula fit and the ranker's cosine). A loss decomposition of the same day found that
on CASMI 2022 transfer's molecules that the ranker never saw and that have no reference spectrum left, 28 % of the 201
PubChem-only answers and 11 % of the 172 annotated answers (the key row) are outside that shortlist, and never reach the
first 25. A shortlist of 200, 500 or 1,000 would hold 79 %, 88 % or 91 % of the PubChem-only answers and 92 %, 95 % or
97 % of the annotated ones. On the development datasets the shortlist of 100 already holds 94 to 99 % of the answers,
so they can show only that a deeper shortlist does no harm.

## The harness

`scripts/shortlist_depth.py` reads the variants from the default set's runs (the reading of the branch
`pubchem-only-share`) without running the stage once per variant. Per dataset it computes once, over a pool deeper than
any variant reads (each molecule's first 1,000 candidates by the ranker-only score and the first 100 of each class),
the values of each candidate that do not depend on the shortlist: the fragment explanation matrices (one per query
spectrum), the losses the candidate can make and the molecule's observed loss strengths, the analogue closeness K, and
GLACIER's cosine. A variant is then a choice of rows: the shortlist, over which the fragment, loss and analogue terms
are centred with the equal centring as the stage centres them, and the rows that get GLACIER's term. Every weight of
the default set is held. With the shortlist of 100 the harness gives the default set's place of the answer for every
molecule, library off and board-like (the check is printed by `read`).

**The centring.** The default set centres frag, loss and ana over the shortlisted candidates of the candidate's
formula with equal weights (`shortlist.EQUAL`). The harness does the same over each variant's own shortlist: a longer
shortlist changes the baseline each term is measured against (the mean over more isomers of the formula), and so the
terms' values. That is part of what is measured. Inside a formula the order of the shortlisted candidates by one term
does not change; between formulas, and between a shortlisted candidate and one beyond the shortlist (whose terms are 0),
it can.

## The variants (every weight of the default held)

| name | shortlist (fragment, loss, analogue terms) | GLACIER's term on |
|---|---|---|
| `default_100` | first 100 by the ranker-only score | the same 100 |
| `deep_200`, `deep_300`, `deep_500` | first 200, 300, 500 | the same rows |
| `cascade_D_gK` (D = 500, 1,000; K = 100, 200, 300) | first D | each molecule's first K of the D by the score with the fragment, loss and analogue terms |
| `quota_100_100` | the first 100 annotated and the first 100 PubChem-only candidates by the ranker-only score (it holds the first 100 of all) | the same rows |
| `quota_100all_50pub` | the first 100, and the first 50 PubChem-only | the same rows |

A candidate beyond the shortlist has no GLACIER, fragment or analogue value, so a shortlisted candidate with negative
fragment or analogue evidence can fall below it. The two cascades with GLACIER on 100 were read also with the option
`shortlisted_first` (every shortlisted candidate before every other one), against the default with the same option:
on the three development datasets the readings are those without it (it moves four answers of Public natural products,
all beyond place 89 and only under the default), so the fall costs nothing there. The other variants were not read
with it.

## The rule (written before the external check)

1. **Development reading.** Enveda natural products (its 168 molecules of folds 0 to 4), TIMS Bench plant standards
   (17), and a seeded sample (`random_state` 0) of 150 molecules of Public natural products of folds 0 to 4 that the
   ranker never saw. Board-like (the twins hidden), paired by molecule against `default_100`, MRR@25 and hit@25 with a
   95 % bootstrap interval over molecules.
2. **No loss beyond noise.** A variant passes when on none of the three datasets the 95 % interval of its paired MRR@25
   difference lies wholly below 0, and its point estimate over the 335 development molecules together is −0.005 or
   more.
3. **Cost.** The Kaggle cost of a variant is the extra GLACIER simulations per molecule (about 86 ms each on Kaggle's
   4 cores), then the extra rows of the fragment and analogue terms (about 0.1 s and 0.3 s per molecule per 100 rows).
   By the composition facts above every variant holds more answers than the default, so each is one the facts say
   should help.
4. **What the external check reads.** First named: the cheapest passing cascade whose GLACIER term reads 100
   candidates per molecule (no extra GLACIER cost): `cascade_500_g100`, else `cascade_1000_g100`. Second: the cheapest
   passing deep shortlist (`deep_200`, else `deep_300`, else `deep_500`). Each is read once on CASMI 2022 transfer's
   373 molecules that the ranker never saw with no reference spectrum left, board-like, paired against the default:
   the key row (172 annotated answers), the 201 PubChem-only answers, and the 373. The first-named reading is the one
   that counts.
5. **Made real when it gains.** The first-named variant becomes a new named set of weights when its key row's paired
   MRR@25 difference is above 0; when only the PubChem-only row gains, it is reported and not proposed. The forecast of
   the public board is 0.26 to 0.57 of the key row's gain. (For the cascade, the stage got an option, a set's
   `glacier_shortlist`, with its unit tests, in commit `b99c1913`; since no variant gained it was taken out again, and
   that commit keeps it.)

## The development reading and the choice (written before the external check)

*14:05, 17 November 2026.* GLACIER simulated about 2 structures per second on this box in the afternoon (the box's
load was 40 to 48 on 32 cores; at 13:50 it was 20 per second), so the variants whose GLACIER term reads more than 100
candidates per molecule could be read only on the development molecules whose simulations were all made. Each variant
is paired against the default on its own complete molecules (`summary`; the count is given). The cascades with
GLACIER's term on 100 candidates need almost no new simulation and were read on every development molecule.

Board-like MRR@25, paired against the default, each variant on its complete molecules:

| variant | Enveda natural products | TIMS Bench plant standards | Public natural products, never seen (sample) |
|---|---|---|---|
| `cascade_500_g100` | 168 molecules: +0.0000 (none moves) | 17: +0.0000 | 150: −0.0000 [−0.0001, +0.0000] (one answer from place 17 to 19; seven others move beyond the first 25) |
| `cascade_1000_g100` | 168: +0.0000 | 17: +0.0000 | 150: −0.0000 [−0.0001, +0.0000] |
| `deep_200` | 113: +0.0000 | not yet complete | 74: −0.0011 [−0.0034, +0.0000] |
| `quota_100_100` | 117: +0.0000 | not yet complete | 72: +0.0000 |
| `quota_100all_50pub` | 157: +0.0000 | 14: +0.0000 | 122: +0.0000 |
| `cascade_500_g200`, `cascade_1000_g200` | 113: +0.0000 | not yet complete | 73: −0.0011 [−0.0034, +0.0000] |

The development datasets cannot rank the variants: their answers are almost all in the first 100 already, and no
variant moves any answer's place within the first 25 except one molecule of Public natural products. Under the rule:

- **First named: `cascade_500_g100`.** It passes (no dataset's interval wholly below 0, the pooled point estimate
  −0.0000) and it is the cheapest passing cascade: GLACIER's term reads 100 candidates per molecule, as now.
- **Second named: `deep_200`**, the cheapest deep shortlist, which passes on the molecules read so far. Its
  development reading is completed with the remaining molecules before its external check is read, and the second
  name stands only if it still passes.

## The external check of the first-named variant, `cascade_500_g100` (read once, 14:13)

CASMI 2022 transfer, board-like (twins hidden), paired by molecule against the default set, 95 % bootstrap intervals
over molecules. Every GLACIER row of the variant was simulated (no molecule incomplete). The harness gives the
default's place for all 468 molecules exactly as the reading of `pubchem-only-share` does.

| row | molecules | MRR@25 default → cascade | difference | hit@25 default → cascade | difference |
|---|---:|---|---|---|---|
| key row: never seen, no reference left, annotated answer | 172 | 0.378 → 0.379 | +0.0006 [−0.0009, +0.0021] (4 up, 3 down) | 0.802 → 0.802 | +0.000 [−0.017, +0.017] |
| PubChem-only answers of the same stratum | 201 | 0.267 → 0.266 | −0.0009 [−0.0045, +0.0015] (2 up, 3 down) | 0.577 → 0.587 | +0.010 [+0.000, +0.025] |
| the stratum | 373 | 0.318 → 0.318 | −0.0002 [−0.0023, +0.0013] | 0.681 → 0.686 | +0.005 [−0.005, +0.016] |
| the whole dataset | 468 | 0.413 → 0.413 | −0.0002 [−0.0018, +0.0010] | 0.720 → 0.724 | +0.004 [−0.004, +0.013] |

Forecast of the public board: 0.26 to 0.57 of the key row's +0.0006, that is +0.0002 to +0.0003: no move.

**Why it does not help.** The cascade's first cut (the first 500 by the ranker-only score; 453 candidates per molecule
on average here) holds 91.2 % of the stratum's answers, against 79.6 % for the default's 100. But the fragment, loss
and analogue terms lift few of the newly held answers into the first 100 by their score: GLACIER's rows hold 82.0 %
of the answers, against 79.6 %. The answers beyond the default's shortlist sit at a median ranker-only place of 434
(the loss decomposition), mostly PubChem-only answers behind the annotated candidates of their formula by the class
term (about 3.4 in score, the decomposition's mean); f, l and an move a candidate by a fraction of that.

By the letter of rule 5 the key row's point estimate is above 0, but its interval holds 0 and the forecast is no
move; it is not proposed as a change of the default.

## The development reading of `deep_200`, completed (14:45, before its external check)

Every development molecule's GLACIER rows of `deep_200` were simulated by 14:45. Board-like MRR@25 against the default,
paired: Enveda natural products (168) +0.0000, TIMS Bench plant standards (17) +0.0000, the Public natural products
sample (150) −0.0006 [−0.0017, +0.0000] (two answers a few places lower within the first 25, none higher); the 335
together −0.0003. Library off the same. It passes the rule, and the second name stands. The shortlist of 200 holds the
answer for 96.7 % of the Public natural products sample (93.3 % for 100), and for every Enveda and TIMS Bench molecule
whose answer is a candidate, as the shortlist of 100 does.

`quota_100_100` (165, 17 and 135 molecules complete), `quota_100all_50pub` (168, 17, 149) and the cascades read the
same: no change beyond −0.0011 on any dataset. `deep_300`, `deep_500` and the cascades with GLACIER on 300 were not
read: their simulations (about 69,000 structures for the development molecules) did not fit in the day at the rates
GLACIER reached on the loaded box. They are not measured.

## The external check of the second-named variant, `deep_200` (read once, 14:48)

Read because the task allowed one cascade and one deep shortlist on the external check; the first-named reading
(`cascade_500_g100`, above) is the one that counts. Every GLACIER row was simulated; CASMI 2022 transfer, board-like,
paired against the default.

| row | molecules | MRR@25 default → `deep_200` | difference | hit@25 default → `deep_200` | difference |
|---|---:|---|---|---|---|
| key row: never seen, no reference left, annotated answer | 172 | 0.378 → 0.379 | +0.0003 [−0.0011, +0.0018] (3 up, 3 down) | 0.802 → 0.796 | −0.006 [−0.023, +0.012] |
| PubChem-only answers of the same stratum | 201 | 0.267 → 0.266 | −0.0008 [−0.0037, +0.0013] (2 up, 3 down) | 0.577 → 0.587 | +0.010 [+0.000, +0.025] |
| the stratum | 373 | 0.318 → 0.318 | −0.0003 [−0.0020, +0.0011] | 0.681 → 0.684 | +0.003 [−0.008, +0.013] |
| the whole dataset | 468 | 0.413 → 0.413 | −0.0002 [−0.0017, +0.0009] | 0.720 → 0.722 | +0.002 [−0.006, +0.011] |

Forecast of the public board: 0.26 to 0.57 of +0.0003, that is +0.0001 to +0.0002: no move.

**Where the added answers go.** The shortlist of 200 holds the answer for 21 more molecules of the stratum (85.3 %
against 79.6 %; GLACIER's term reads 171 candidates per molecule here, against 87). Those answers rise, from a median
place of about 140 to about 93, but only 3 of the 21 reach the first 25 (places 11, 24 and 25), and 15 of them are
PubChem-only answers that stay behind the annotated candidates of their formula. Meanwhile the candidates the deeper
shortlist adds push 3 key-row answers down (from 7, 22 and 24 to 10, 29 and 29), two of them out of the first 25.
The cascade moves much the same few molecules: it lifts two PubChem-only answers into the first 25 (243 to 9, 106 to
24) and one annotated answer (93 to 24), and pushes three annotated answers down (7 to 13, 22 to 25, 24 to 28) and one
PubChem-only answer (2 to 5). The terms GLACIER, fragment, loss and analogue add a few units of score; an answer at ranker-only place 100
to 200 is behind the first 25 by more than that.

## CASMI 2017 (read once, 15:04, both variants)

Board-like, paired against the default; every GLACIER row simulated (the dataset's 164 molecules; one has no
candidate).

| rows | molecules | `cascade_500_g100` MRR@25 | hit@25 | `deep_200` MRR@25 | hit@25 |
|---|---:|---|---|---|---|
| the whole dataset (0.708) | 164 | −0.0009 [−0.0023, +0.0000] (3 down) | −0.012 [−0.031, +0.000] | −0.0003 [−0.0006, +0.0000] (3 down) | +0.000 |
| never seen by the ranker (0.592) | 49 | −0.0029 [−0.0075, +0.0000] | −0.041 [−0.102, +0.000] | −0.0008 [−0.0021, +0.0000] | +0.000 |
| never seen, no reference left (0.399) | 20 | −0.0042 [−0.0125, +0.0000] | −0.050 [−0.150, +0.000] | −0.0010 [−0.0031, +0.0000] | +0.000 |

No molecule moves up under either variant; the cascade pushes two answers out of the first 25.

## The Kaggle cost (estimated from the scored notebook's run, not measured here)

GLACIER's rate on this box ranged from 1 to 24 structures per second over the afternoon with the box's load, so it was
not timed here; the scored Kaggle run simulated 39,238 structures for the 400 molecules of the public test file in
3,398 s (86 ms each), the fragment terms took 49 s and the analogue term 137 s on the first 100.

| variant | GLACIER's rows per molecule | extra GLACIER time, 400 molecules | fragment and analogue terms | files to ship |
|---|---|---:|---|---|
| `cascade_500_g100` | 100, as now (about 13 of them other structures) | 0 s | on about 450 to 490 candidates instead of 100: up to about +190 s (fragments) and +500 s (analogues, if their time scales with the candidates; their search does not) | none: a set file and the stage's cascade option (commit `b99c1913`) |
| `deep_200` | about 195 (on the public test file about 2 × 98) | about +3,400 s (+39,000 simulations) | on 200: about +50 s and up to +140 s | none: a set file |

## What was not measured

- `deep_300`, `deep_500` and the cascades with GLACIER on 200 or 300 on every development molecule (the cascades with
  GLACIER on 200: 114 of 168 Enveda molecules and 73 of 150 Public natural products molecules), and every variant but
  the two above on the external check.
- The stage's time on this box for any variant.

## What to try next

- Refit c, f, l and an on a shortlist of 200: the weights were fitted on the first 100, and the added candidates are
  the ones whose terms they never saw.
- Read the answers the decomposition puts outside the first 100 one by one: whether the ranker-only score's deficit is
  the class term, the ranker's cosine or the formula.
- Since the shortlist is not the obstacle, keep the shortlist of 100: the Kaggle notebook's time is better spent on a
  term that moves answers already in it.

## Reproduce

From the worktree (the default set's runs of the branch `pubchem-only-share` are read in place; GLACIER's new
simulations go to this checkout's cache, `build/glacier/cache/MH_35eV`):

    S=pipeline/results/isomer_rank/scripts/shortlist_depth.py
    for d in enveda_natural_products timsbench_plant_standards public_natural_products casmi2022_transfer casmi2022_transfer_rest; do
      .venv/bin/python -I $S prepare $d --processes 8; .venv/bin/python -I $S glacier $d --processes 2; done
    .venv/bin/python -I $S need --datasets enveda_natural_products timsbench_plant_standards public_natural_products casmi2022_transfer --out need.txt
    .venv/bin/python -I $S simulate need.txt    # then `glacier DATASET --own-cache-only` for each dataset
    .venv/bin/python -I $S read --datasets timsbench_plant_standards enveda_natural_products public_natural_products --tag _dev
    .venv/bin/python -I $S summary --datasets timsbench_plant_standards enveda_natural_products public_natural_products --tag _dev
    .venv/bin/python -I $S read --datasets casmi2022_transfer casmi2022_transfer_rest --variants default_100 cascade_500_g100 --tag _ext1
    .venv/bin/python -I $S external --tag _ext1    # and _ext2 with deep_200

The external readings' numbers are in `shortlist_depth_external_cascade.json`, `shortlist_depth_external_deep200.json`
and `shortlist_depth_external_casmi2017.json` (`prepare casmi2017`, then `read --datasets casmi2017 --variants
default_100 cascade_500_g100 deep_200 --tag _c17`).

# Follow-up (17 November 2026, afternoon): the depth on top of the natural-product prior

The external check above showed that a deeper shortlist brings PubChem-only answers in but leaves them behind the
annotated candidates of their formula. The branch `exp-structure-prior` (merged here) closes part of that gap with a
class-share prior: each class's share divided among its candidates in proportion to exp(w_class × NP-likeness),
w_annotated 0.5654 and w_pubchem_only 2.47, drawn before the shortlist (the set
`ranker-glacier-fragments-analogues-npshare-before`, called **the base** below). Its fourth external reading: CASMI
2022 transfer's key row +0.0001, PubChem-only row +0.057 [+0.039, +0.079], PubChem-only answers in the shortlist 0.716
→ 0.821. This follow-up reads the shortlist's depth again on top of the base.

**The harness, extended.** Every candidate's NP-likeness (copied from that branch's `np_all`), its literature counts
and whether it is an accepted answer join the base table; the prior of a view is recomputed from the flags (checked
equal to the stage's recorded prior on every row) with the class-share form, and the deep pool is drawn again: the
union of the earlier pool and the first 1,000 by the ranker-only score under the class-share prior, in the real and in
the pseudo-PubChem-only view. **The pseudo-PubChem-only view** (`exp-structure-prior`'s): each development answer
re-classed as PubChem-only, every source flag off and its literature counts 0, and the shortlist drawn again under that
prior. Unlike that branch's harness, a candidate that enters a shortlist here gets its GLACIER, fragment and analogue
terms (simulated where needed), and the fragment and analogue terms are centred over the variant's own shortlist.

**The variants** (every weight of the base held): `base_100` (the base itself), `deep_150`, `deep_200`, `deep_300` (the
shortlist and GLACIER's rows the first 150, 200 or 300 by the ranker-only score under the base's prior), and the
cascades `cascade_500_g100` and `cascade_500_g200` (the cheap terms on the first 500, GLACIER on the first 100 or 200
of them by the score with the cheap terms).

## The follow-up's rule (the manager's; written and committed before any new external reading)

1. Development: Enveda natural products (168), TIMS Bench plant standards (17) and the sample of 150 never-seen
   molecules of Public natural products, each read on the real view and on the pseudo view, board-like, paired against
   `base_100`; each variant on the molecules whose GLACIER rows were all simulated in both views (counted).
2. The objective: 0.64 × (the real view's MRR@25 change) + 0.36 × (the pseudo view's change), pooled over the
   development molecules. A variant whose real-view interval lies wholly below 0 is out.
3. Among the variants within 0.002 of the largest objective, the lowest Kaggle cost (GLACIER about 86 ms a structure
   on Kaggle's 4 cores, about 98 structures per molecule per 100 rows; the notebook has used 5,129 s of 32,400, and the
   NP prior adds about 260 s): `cascade_500_g100` (no extra GLACIER; the cheap terms on 500: up to about +700 s) <
   `deep_150` (about +1,700 s) < `deep_200`, `cascade_500_g200` (about +3,400 s) < `deep_300` (about +6,700 s).
4. If no variant beats the base by more than 0.003 on the objective, none is chosen, and no new external reading is
   made.
5. If one is chosen: CASMI 2022 transfer (the 373-molecule stratum at least) and CASMI 2017 read once, as a disclosed
   further reading, against the default and against the base: the protocol's rows with hit@25 and the share of answers
   inside the shortlist; beside the key-row forecast, 0.44 × key-row change + 0.63 × PubChem-only-row change labelled
   as the manager's regression, not the repository's rule.

## The harness against the base's published readings (checks, not new readings)

- **CASMI 2022 transfer.** With the shortlist of 100 under the base's prior, the harness's first 100 candidates equal
  those of `exp-structure-prior`'s stage run of `ranker-glacier-fragments-analogues-npshare-before` for all 372
  molecules of the stratum that have candidates (the first 25 too), and its rows against the default are the published
  ones: key row +0.0001 [−0.0169, +0.0170] (18 up, 35 down), hit@25 0.802 → 0.797, answers in the shortlist 0.890 →
  0.895; PubChem-only row +0.0572 [+0.0378, +0.0787] (71 up, 3 down), hit@25 0.577 → 0.672, in the shortlist 0.716 →
  0.821. The base's new shortlist entrants were simulated by that branch's stage (its cache, read here as a store).
- **Development.** That branch ran the class-share form before the shortlist through the stage on Enveda natural
  products and TIMS Bench plant standards at its development weights (w_pubchem_only 2.4665, set
  `dev-share-two-before-shortlist`). At those weights the harness's first 100 equal the stage's for all 168 and all
  17 molecules.

## The follow-up's development reading (15:39) and the choice: none

Every GLACIER row of every variant was simulated in both views for all 335 development molecules (23,689 new
structures, about 14 per second per process on this box in the late afternoon). Board-like MRR@25, paired against the
base:

| variant | real view, 335 molecules | pseudo view: Enveda (168) | TIMS Bench (17) | Public natural products (150) | pseudo view, pooled | objective 0.64 real + 0.36 pseudo | pseudo answers in the shortlist (base 0.878) |
|---|---|---|---|---|---|---:|---:|
| `cascade_500_g100` | +0.0000 (none moves) | +0.0006 (2 up) | +0.0000 | −0.0002 (1 down) | +0.0002 [−0.0001, +0.0007] | +0.00007 | 0.967 (cheap terms) |
| `deep_150` | +0.0000 | +0.0006 (2 up) | +0.0000 | −0.0002 (1 down) | +0.0002 [−0.0001, +0.0007] | +0.00007 | 0.907 |
| `deep_200` | +0.0000 | +0.0006 (2 up) | +0.0000 | −0.0003 (1 down) | +0.0002 [−0.0003, +0.0007] | +0.00007 | 0.928 |
| `cascade_500_g200` | +0.0000 | +0.0012 (3 up) | +0.0000 | −0.0004 (1 down) | +0.0004 [−0.0004, +0.0014] | +0.00014 | 0.967 (cheap terms) |
| `deep_300` | +0.0000 | +0.0012 (3 up) | +0.0000 | −0.0004 (1 down) | +0.0005 [−0.0003, +0.0014] | +0.00018 | 0.943 |

The base itself against the default, real view, on these molecules: Enveda natural products 0.830 → 0.827, TIMS Bench
0.882 → 0.882, Public natural products 0.665 → 0.665 (the published development grid read −0.0025 on the real view
over 1,011 molecules).

**The choice, by the rule: none.** The largest objective is +0.00018 (`deep_300`), far below the 0.003 a variant must
beat the base by. No new external reading was made; CASMI 2022 transfer and CASMI 2017 were not read with any
variant of the follow-up.

**What it says.** On top of the base, a deeper shortlist still brings more pseudo-PubChem-only answers inside (0.878
→ 0.907, 0.928 and 0.943 for 150, 200 and 300; 0.967 for the cascade's first cut of 500), but almost none of them
reaches the first 25: 2 or 3 Enveda answers rise into it, one Public natural products answer falls a little. Under the
class-share prior the answers that the first 100 misses are still too far behind; the prior moves answers that sit
near the cut, and the base's own shortlist of 100 already holds those. The real view does not move at all: the
development's annotated answers are inside the first 100 under the base already.

Reproduce the follow-up (after `prepare` and `glacier` of each dataset with the merged code):

    S=pipeline/results/isomer_rank/scripts/shortlist_depth.py
    .venv/bin/python -I $S check-base casmi2022_transfer
    SHORTLIST_DEPTH_NP=0.5654,2.4665 .venv/bin/python -I $S check-base enveda_natural_products --run dev-share-two-before-shortlist
    .venv/bin/python -I $S need-np --datasets timsbench_plant_standards enveda_natural_products public_natural_products \
        --levels base_100 cascade_500_g100,deep_150 deep_200,cascade_500_g200 deep_300 --out need.txt
    .venv/bin/python -I $S simulate need.txt    # then `glacier DATASET --own-cache-only`
    for v in np np_pseudo; do .venv/bin/python -I $S read --view $v --datasets timsbench_plant_standards enveda_natural_products \
        public_natural_products --variants base_100 cascade_500_g100 deep_150 deep_200 cascade_500_g200 deep_300 --tag _np3_$v; done
    .venv/bin/python -I $S objective --tag _np3 --out pipeline/results/isomer_rank/shortlist_depth_npprior.json
