# pc-noorder: the trees without the first-stage order

**Question.** S4 = z(ranker) + 0.15 x pop enters the trees through `s4_rank` (gain share 0.51) and `order_score`
(0.06), mixing the documentation prior with the spectral score at a fixed weight. Without those two columns, do the
trees weigh documentation against the spectral columns themselves, the dev groups hold and the refs-0 readings rise?

**Method.** One quick screen (`rankers/quickscreen.py fit --drop s4_rank order_score`, then `read`): the champion's
recipe refitted on tier 2, seed 0, 8 threads, the base arm's 720 rounds, no new columns; read paired against the
shared base arm (`/home/dean/mass-spec/build/quickscreen/base`) on the 609 GLACIER-clean dev molecules, molecule
bootstrap 2,000, seed 0. Movement by public-comparison group and peak count: `rankers/pc_noorder/analyze.py`.
Records: [screen.json](screen.json) / [screen.md](screen.md), [fit.json](fit.json), [movement.json](movement.json),
[candidate.md](candidate.md) (written before the fit).

## Readings (candidate minus base; [screen.json](screen.json))

| group | n | base | no order | delta [95 %] | better / worse |
|---|---|---|---|---|---|
| class1_refs | 485 | 0.9068 | 0.9103 | +0.0035 [-0.0050, +0.0117] | 24 / 20 |
| class2_A | 379 | 0.8364 | 0.8206 | **-0.0158 [-0.0286, -0.0035]** | 17 / 40 |
| class2_B | 230 | 0.7556 | 0.7410 | -0.0146 [-0.0358, +0.0056] | 14 / 25 |
| regrouped_kept | 230 | 0.5868 | 0.5811 | -0.0057 [-0.0217, +0.0100] | 20 / 27 |
| regrouped_resampled | 230 | 0.5602 | 0.5656 | +0.0055 [-0.0119, +0.0215] | 28 / 20 |
| class2_A_refs0 | 51 | 0.6505 | 0.6209 | -0.0297 [-0.0857, +0.0188] | 4 / 8 |
| class2_B_refs0 | 78 | 0.6157 | 0.5875 | -0.0282 [-0.0762, +0.0164] | 6 / 11 |
| regrouped_kept_refs0 | 78 | 0.4032 | 0.4028 | -0.0004 [-0.0224, +0.0221] | 9 / 10 |
| regrouped_resampled_refs0 | 78 | 0.3862 | 0.3919 | +0.0057 [-0.0148, +0.0271] | 11 / 7 |

- **Expected board delta: -0.0038 [-0.0079, +0.0003]** (the same at every p2B 0 to 0.3). The random-column control at
  720 rounds (`/home/dean/mass-spec/build/quickscreen/null_random_r720/screen.md`) reads +0.0021 [-0.0007, +0.0052];
  the seed floor is 0.0013 (`results/gap/bag/README.md`). The candidate lies below the control's interval and about
  three seed floors below zero: a small loss, not a null.
- **Test-like board delta: -0.0072 [-0.0224, +0.0068]**; control -0.0002 / +0.0029 [-0.0074, +0.0136], seed floor
  0.003. Inside the control's interval, leaning negative.
- class2_A's -0.016 is just beyond the seed floor for a group (0.017 is the largest seed move; its interval excludes 0);
  class2_B's -0.015 and both refs-0 class-2 subsets (-0.03, the refs-0 seed floor is 0.032) are within noise but on
  the same side. Nothing rises: the hypothesis's "refs-0 readings rise" is not borne out.
- 609 class-2 molecules together: MRR 0.8059 -> 0.7905, -0.0154 [-0.0264, -0.0039], 31 better / 65 worse
  ([movement.json](movement.json)).

## Where it moved ([movement.json](movement.json); ranks are the base arm's, not P's)

| public-comparison group | n | delta [95 %] | better / worse | first places base -> no order |
|---|---|---|---|---|
| theirs 1st only | 52 | -0.0071 [-0.0606, +0.0450] | 9 / 14 | 2 -> 4 |
| ours 1st only | 123 | -0.0231 [-0.0532, +0.0074] | 4 / 12 | 110 -> 107 |
| both 1st | 328 | -0.0164 [-0.0272, -0.0061] | 1 / 12 | 324 -> 315 |
| neither 1st | 106 | -0.0072 [-0.0386, +0.0247] | 17 / 27 | 5 -> 8 |

The 52 lists the notebook wins gain two first places and lose on balance; the 123 we win lose three first places;
most of the loss is in the 328 lists both get right (9 first places lost). By peak count: under 25 peaks -0.0208
[-0.0415, -0.0003] (n 203), 25 or more -0.0126 [-0.0254, +0.0005] (n 406): the few-peak lists, where the prior
decides, lose more, not less.

**Gain shares** ([movement.json](movement.json), `gain_share_by_family`): the order's 0.570 went mostly to the
ranker's own columns (0.050 -> 0.385; `ranker_score` alone 0.041 -> 0.316) and to the analogue columns
(0.154 -> 0.306; `analogue_rank` 0.081 -> 0.209); documentation rose 0.067 -> 0.130 (`pop_pmid` 0.052 -> 0.093,
`pop` 0.011 -> 0.025). The trees did rebuild the order from its parts, and the rebuilt version is slightly worse.

## Limits

- One fit, one seed; quick-screen procedure (no five-fold CV), so this is a screen, not the champion's procedure.
- Base arm is the quick screen's (seed 0), not P; the 52 / 123 groups were defined by P's lists, and the base arm
  already has 2 of the 52 first.
- fit.json's gain shares omit columns below about 0.004, so family sums are slight underestimates.
- No public-board reading; any difference here is far below the board's 0.03 noise floor.

## Recommendation

Drop. The fixed 0.15 mix is worth about +0.004 expected board delta and +0.016 on class2_A over letting the trees
rebuild it from `ranker_score` and `pop_*`; removing the order does not move the isomer battleground toward the
notebook. The documentation prior's loss on the 52 is not caused by its being frozen inside `s4_rank`.
