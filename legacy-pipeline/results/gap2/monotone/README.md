# gap2-monotone: trees that may use each piece of evidence only in its known direction (6 November 2026)

**Question.** Do the champion's trees, refitted with XGBoost `monotone_constraints` on the columns whose direction is
known, read better than the unconstrained base arm, on the dev groups and on the refs-0 subsets?

**Answer.** Slightly, and not clearly beyond the noise: expected board delta +0.0043 [-0.0015, +0.0101] at p2B 0.2
(seed floor 0.0013; 0.0024 with the random column), test-like board delta +0.0039 [-0.0087, +0.0163] (floor 0.003).
The two regrouped tables move in opposite directions and tier 2's own inner validation is lower. Not worth adopting on
its own; at most one paired arm in the cross-fit recipe.

Every number is in `monotone.json` (the read is its `screen`), `constraints.json` or `check_free.json`; the script is
`rankers/gap2_monotone/monotone.py`.

## Method

- **The list, fixed on tier 2 before any dev number** (`constraints.json`, committed in `87d5ddd` before the fit and
  the read). The manager's 49 columns (+1: the scores, cosines, explained intensities, analogue scores,
  documentation counts and every `_gap`; -1: `s4_rank`, `mass_error_ppm` and every `_rank`) were checked on the
  tier-2 training rows: the mean over lists (676 class-2 lists and 582 regrouped lists that hold the answer) of the
  answer's within-list percentile, ties averaged, rows without a value left out, with a molecule bootstrap (2,000,
  seed 0). **45 kept (35 increasing, 10 decreasing), 4 dropped and left free:** `lib_best_cosine`,
  `lib_mean_cosine`, `lib_matching_share` (0.4910 [0.4898, 0.4920]: a tier-2 class-2 answer has no visible library
  row, so it sits at the list's floor) and `lib_rank` (the answer has a value in no list). The weakest kept
  constraints are `frag2_loss_nb_rank` 0.4702 [0.4487, 0.4922] and `frag2_loss_nb_gap` 0.5452 [0.5243, 0.5667]; all
  others are further than 0.12 from 0.5. The other 43 columns were never listed and stay free. No sign was flipped.
- **The fit.** The quick screen's code path with no blocks and no drops (699 molecules, 996,532 ordinary and 194,849
  regrouped rows, the same weights and parameters, 720 rounds, 8 threads, seed 0) plus `monotone_constraints`.
  **Without the constraints the same script gives the base arm's 720 trees exactly** (`check_free.json`: features,
  trees and base margin equal; inner validation 0.814274 as the base recorded).
- **The read.** `rankers/quickscreen.py read` against the shared base arm on the GLACIER-clean dev molecules.

## Readings (constrained minus base; noise floor from `results/gap/bag/README.md`)

| | n | base | constrained | delta [95 %] | better / worse | seed floor |
|---|---|---|---|---|---|---|
| class1_refs | 485 | 0.9068 | 0.9123 | +0.0055 [-0.0047, +0.0153] | 30 / 20 | 0.017 |
| class2_A | 379 | 0.8364 | 0.8487 | +0.0123 [+0.0012, +0.0241] | 33 / 21 | 0.017 |
| class2_B | 230 | 0.7556 | 0.7831 | +0.0275 [+0.0059, +0.0481] | 25 / 10 | 0.017 |
| regrouped_kept | 230 | 0.5868 | 0.6013 | +0.0145 [-0.0076, +0.0356] | 27 / 26 | 0.017 |
| regrouped_resampled | 230 | 0.5602 | 0.5433 | -0.0169 [-0.0362, +0.0018] | 14 / 38 | 0.017 |
| class2_A, refs 0 | 51 | 0.6505 | 0.6620 | +0.0114 [-0.0300, +0.0522] | 10 / 3 | 0.032 |
| class2_B, refs 0 | 78 | 0.6157 | 0.6286 | +0.0129 [-0.0304, +0.0570] | 7 / 7 | 0.032 |
| regrouped_kept, refs 0 | 78 | 0.4032 | 0.4076 | +0.0045 [-0.0322, +0.0380] | 8 / 10 | 0.032 |
| regrouped_resampled, refs 0 | 78 | 0.3862 | 0.3768 | -0.0094 [-0.0435, +0.0215] | 4 / 12 | 0.032 |
| **expected board, p2B 0.2** (regrouped: mean of the two tables) | | | | **+0.0043 [-0.0015, +0.0101]** | | 0.0013 |
| expected board, p2B 0 | | | | +0.0045 [+0.0007, +0.0088] | | 0.0013 |
| expected board, p2B 0.2, regrouped = kept / resampled | | | | +0.0074 [+0.0013, +0.0136] / +0.0011 [-0.0048, +0.0072] | | 0.0013 |
| **test-like board** | | | | **+0.0039 [-0.0087, +0.0163]** | | 0.003 |

- Only class2_B is beyond the group floor (which is class2_B's own reseed range); regrouped_resampled is at the floor
  on the negative side with a lopsided count (14 better, 38 worse). No refs-0 subset is beyond its floor.
- The natural-product slice has 14 molecules here: class2_A +0.0393 [+0.0000, +0.1143], class1 +0.0060; not readable.
- **Tier-2 inner validation (ndcg@25, 140 molecules, one split): 0.8009 at 720 rounds against the base's 0.8143**;
  the constrained curve peaks at round 759 with 0.8044. The design fixed 720 rounds for both arms.

## Gain shares (total gain; the base's 15 largest)

| column | constraint | base | constrained |
|---|---|---|---|
| s4_rank | -1 | 0.5137 | 0.5047 |
| analogue_rank | -1 | 0.0810 | 0.1087 |
| order_score | +1 | 0.0567 | 0.0528 |
| pop_pmid | +1 | 0.0519 | 0.0669 |
| ranker_score | +1 | 0.0412 | 0.0260 |
| analogue_gap | +1 | 0.0347 | 0.0358 |
| analogue_tan_top | +1 | 0.0190 | 0.0198 |
| glacier_cos_z | +1 | 0.0164 | 0.0156 |
| analogue_tan_max | +1 | 0.0130 | 0.0198 |
| pop | +1 | 0.0106 | 0.0083 |
| glacier_cos_gap | +1 | 0.0105 | 0.0074 |
| poolstruct_np | free | 0.0066 | 0.0060 |
| poolstruct_np_z | free | 0.0066 | 0.0071 |
| frag2_cover_w | +1 | 0.0064 | 0.0069 |
| analogue_a1 | +1 | 0.0062 | 0.0063 |

The 45 constrained columns carry 0.951 of the base's gain and 0.942 of the constrained model's: the base already
uses them almost entirely, and the constraints mostly move gain from `ranker_score` to `analogue_rank` and `pop_pmid`.

## What it means, and limits

- The base's trees were already close to monotone where it matters, so forbidding the wrong direction changes little:
  +0.004 on the expected board, about a quarter of the cross-fit's +0.017 and far below the public board's 0.03.
  It does not touch the isomer-ranking loss the first round found.
- My reading of the split between the regrouped tables (an interpretation, not tested): the constrained model leans
  more on documentation (`pop_pmid` 0.052 to 0.067), which helps where the answer keeps its own counts (kept +0.0145)
  and costs where it carries a donor's tier-B counts (resampled -0.0169). The second is the nearer picture of an
  undocumented test answer, and with it the expected board delta is +0.0011.
- Not done: no reseed of the constrained arm (its own seed noise is unknown; one fit, one read); rounds were not
  reselected; the champion's full procedure, class 3, the final slice and Kaggle were not run. `monotone.json` was
  regenerated once before it was committed (its gain table had been ordered by name); the fits and the read were not rerun.

## Recommendation

**Do not adopt as a change of its own.** If a follow-up is wanted, the only one worth its cost is one paired
constrained arm in gap-crossfit2's cross-fit (five more fits on 1,308 molecules, read out of fold on 609), since that
is the recipe of the model now being scored and a constraint costs nothing at serving. Otherwise drop.
