# pc-formula: formula-group aggregate columns (the public-comparison round, 7 November 2026)

Branch `lab/pc-formula` from `f682b18`. Every number here is in [record.json](record.json) (built from
[screen.json](screen.json), [fit.json](fit.json), [analysis.json](analysis.json) and the manager's random-column control
`/home/dean/mass-spec/build/quickscreen/null_random_r720/screen.json`). Candidate decision: [candidate.md](candidate.md).

**Question.** Do formula-group aggregate columns let the trees separate "is this the right formula" from "is this the
right isomer", and raise would-be A and class 1 where the leader has the wrong composition?

**In short: null.** The eight columns take 0.38 % of the trees' gain; both board deltas sit inside the random-column
control; and the mechanism has almost no room: the base arm's first guess already has the answer's composition in
94 to 99 % of the lists whose answer is in the table, and the candidate changes that in at most two lists per group.

## Method

`rankers/pc_formula/blocks.py` builds the brief's eight columns per list `(condition, molecule_id)` over the rows of
the same `composition`, from the candidates tables' first-stage columns only: `fg_n`, `fg_share`, `fg_rank` (1 + groups
with a strictly higher best `order_score`), `fg_best_order`, `fg_best_ranker`, `fg_best_frag`, `fg_n_lib`, `fg_doc`.
`is_answer` is never loaded, and each block is recomputed from a shuffled copy and asserted equal (no row-order
dependence). `fg_doc` is computed from `pop` as it stands, so in the two resampled tables the retiered answers' donor
counts (the tables' own donor, drawn from the whole 5 ppm window) carry through. No row lacks a composition; no value
is NaN. The quick screen (`rankers/quickscreen.py fit` / `read`) fitted the champion's recipe on tier 2 with the
columns (seed 0, 8 threads, the base arm's 720 rounds) and read candidate minus the shared base arm on the 609
GLACIER-clean dev molecules. `rankers/pc_formula/analyze.py` splits the per-molecule differences by whether P's leader
has the answer's composition (`results/public_compare/per_molecule.csv`, `our_first_same_comp`) and scores both arms
with `labtools.evaluate.score_frame` to count lists whose first guess has the answer's composition.

## Readings (candidate − base; paired molecule bootstrap, 2,000 resamples, seed 0)

| group | n | delta [95 %] | better / worse | random control |
|---|---|---|---|---|
| class1_refs | 485 | +0.0031 [−0.0032, +0.0102] | 15 / 13 | +0.0035 |
| class2_A | 379 | +0.0007 [−0.0088, +0.0115] | 24 / 16 | +0.0050 |
| class2_B | 230 | −0.0052 [−0.0202, +0.0096] | 12 / 14 | +0.0124 |
| regrouped_kept | 230 | +0.0031 [−0.0080, +0.0138] | 20 / 15 | +0.0003 |
| regrouped_resampled | 230 | +0.0142 [+0.0043, +0.0250] | 24 / 9 | +0.0025 |
| class2_A refs 0 | 51 | −0.0127 [−0.0485, +0.0207] | 6 / 4 | +0.0040 |
| class2_B refs 0 | 78 | −0.0311 [−0.0639, −0.0034] | 4 / 8 | +0.0151 |
| regrouped_kept refs 0 | 78 | +0.0095 [−0.0029, +0.0277] | 7 / 4 | +0.0083 |
| regrouped_resampled refs 0 | 78 | +0.0132 [+0.0006, +0.0318] | 8 / 3 | +0.0057 |

- **Expected board delta** (p2B 0): +0.0008 [−0.0023, +0.0040]; control +0.0021 [−0.0007, +0.0052]. At p2B 0.2:
  +0.0025 [−0.0011, +0.0067]; control +0.0024 [−0.0011, +0.0062].
- **Test-like board delta**: −0.0011 [−0.0116, +0.0088]; control +0.0029 [−0.0074, +0.0136].
- **Noise floor** (`results/gap/bag/README.md`): a seed alone moves a dev group by up to 0.017, a refs-0 subset by
  0.032, the expected board delta by 0.0013, the test-like by 0.003. Regrouped resampled (+0.014) and class2_B refs 0
  (−0.031) are inside it.
- **Gain share** of the eight columns: 0.0038 (largest `fg_best_order` 0.0017; `fg_n` 0.00003).

**Split by P's leader composition** (molecules where P's first guess has a composition other than the answer's,
against the rest):

| group | other composition: n, delta [95 %], better/worse | same composition: n, delta [95 %], better/worse |
|---|---|---|
| class1_refs | 10, −0.0151 [−0.0551, +0.0167], 1/3 | 464, +0.0036 [−0.0028, +0.0112], 13/10 |
| class2_A | 5, −0.1219 [−0.3219, +0.0095], 1/2 | 365, +0.0024 [−0.0076, +0.0125], 23/14 |
| class2_B | 9, −0.0174 [−0.0730, +0.0401], 1/3 | 209, −0.0050 [−0.0209, +0.0105], 11/11 |
| regrouped_kept | 9, −0.0244 [−0.0614, 0.0000], 0/2 | 209, +0.0045 [−0.0074, +0.0160], 20/13 |
| regrouped_resampled | 9, −0.0185 [−0.0556, 0.0000], 0/1 | 209, +0.0164 [+0.0055, +0.0282], 24/8 |

The target population is tiny (14 molecules of 588 with a known P leader) and the candidate is, if anything, worse
there; the regrouped-resampled gain comes from the same-composition molecules, so it is not the formula mechanism.

**The formula decision directly** (lists with the answer in the table; first guess has the answer's composition):

| group | lists | base | candidate | gained / lost |
|---|---|---|---|---|
| class1_refs | 482 | 473 | 474 | 1 / 0 |
| class2_A | 370 | 365 | 364 | 0 / 1 |
| class2_B | 218 | 207 | 207 | 0 / 0 |
| regrouped_kept | 197 | 187 | 187 | 1 / 1 |
| regrouped_resampled | 195 | 184 | 184 | 1 / 1 |

## What it means for the gap

Our trees already make the formula decision: 94 to 99 % of first guesses carry the answer's composition, so formula
columns have at most 5 to 11 lists per group to fix, and these columns fix none. The 15 to 18 % of composition flips
in the public comparison are mostly the public notebook's wrong formula, not ours (P's leader has another composition
in only 14 of 588 molecules). The gap is the within-formula isomer order, as `results/public_compare/` concluded;
this agrees with `results/rankers/formula/` (fragment-based formula columns, also null).

## Limits

One seed, the quick screen (not the champion's full procedure). The split is by P's leader (from the comparison), not
the base arm's, and its other-composition subset is 5 to 10 molecules per group. The resampled tables' donor for
`fg_doc` is the tables' own (whole-window) donor, not one drawn from the list's rows. Not read on the final slice.

## Recommendation

Drop. Revisit only if a change to the first stage makes wrong-formula leaders common (say above 10 % of lists).
