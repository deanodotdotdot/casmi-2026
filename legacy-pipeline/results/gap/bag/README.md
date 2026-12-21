# gap-bag: the quick screen's seed noise, and a five-seed bag (6 November 2026)

**Question.** (1) How much do the dev groups move when only XGBoost's seed changes? (2) Does the average of five
seeds read better than the single base fit, on the groups and on the refs-0 (test-like) subsets?

**Answer.** (1) A reseed alone moves a dev group by up to 0.017 (class2_B; the other four by at most 0.009), a
refs-0 subset by up to 0.032 (class2_B, n 78; the other three by at most 0.016), the expected board delta by at most
0.0013 and the test-like board delta by at most 0.0029. (2) No: the bag is +0.0022 [-0.0006, +0.0053] on the expected
board and -0.0035 [-0.0141, +0.0061] on the test-like board, for 6.5 times the scoring time. Drop the bag; keep the
noise floor.

## Method

`rankers/quickscreen.py` on base `b6c837e`, 8 threads, 720 rounds, no blocks, no drops. Four fits with `--seed` 1 to 4
(`rankers/gap_bag/run_fits.sh`), each read against the shared base arm `/home/dean/mass-spec/build/quickscreen/base`
(seed 0); `bag` of the base and the four (3,600 trees, each leaf divided by 5) read against the same base
(`run_reads.sh`). Dev-v2-top300 over the GLACIER-clean dev molecules; paired bootstrap over molecules, 2,000
resamples, seed 0. `summarize.py` writes [summary.json](summary.json) and [summary.md](summary.md) (every number below;
the four per-seed differences are in summary.md); the five screens are in [screens/](screens/). The base arm was
fitted with `--select-rounds`, whose final refit is the same `xgb.train` call on the same rows as the fixed-rounds
path (read in the code, `rankers/regroup.py` `fit_plain_validation`; not refitted), so the arms differ in the seed only.

## Readings

"Reseeds" are the four "seed s minus seed 0" differences; "SD" is the sample standard deviation of the five single
fits' readings; "bag - mean single" is per molecule the bag's reciprocal rank minus the mean of the five single fits'
(free of seed 0's own luck); the random column is the manager's control at 720 rounds (`null_random_r720`).

| row | n | reseeds [min, max] | largest abs | SD | bag - seed 0 [95 %] | outside reseeds | bag - mean single [95 %] | random column - seed 0 |
|---|---|---|---|---|---|---|---|---|
| class1_refs | 485 | [-0.0009, +0.0060] | 0.0060 | 0.0029 | +0.0032 [+0.0001, +0.0067] | no | +0.0007 [-0.0020, +0.0034] | +0.0035 |
| class2_A | 379 | [-0.0053, +0.0080] | 0.0080 | 0.0048 | +0.0038 [-0.0048, +0.0134] | no | +0.0033 [-0.0010, +0.0078] | +0.0050 |
| class2_B | 230 | [-0.0171, +0.0001] | 0.0171 | 0.0072 | -0.0048 [-0.0159, +0.0063] | no | +0.0020 [-0.0039, +0.0081] | +0.0124 |
| regrouped_kept | 230 | [-0.0083, -0.0013] | 0.0083 | 0.0039 | -0.0013 [-0.0090, +0.0064] | no | +0.0027 [-0.0037, +0.0094] | +0.0003 |
| regrouped_resampled | 230 | [-0.0091, +0.0082] | 0.0091 | 0.0069 | +0.0067 [+0.0011, +0.0141] | no | +0.0058 [+0.0006, +0.0113] | +0.0025 |
| class2_A_refs0 | 51 | [-0.0070, +0.0051] | 0.0070 | 0.0045 | -0.0140 [-0.0505, +0.0197] | yes, below | -0.0128 [-0.0305, +0.0003] | +0.0040 |
| class2_B_refs0 | 78 | [-0.0320, -0.0078] | 0.0320 | 0.0152 | -0.0263 [-0.0518, -0.0063] | no | -0.0060 [-0.0180, +0.0065] | +0.0151 |
| regrouped_kept_refs0 | 78 | [-0.0159, +0.0082] | 0.0159 | 0.0092 | -0.0021 [-0.0046, -0.0001] | no | +0.0010 [-0.0060, +0.0089] | +0.0083 |
| regrouped_resampled_refs0 | 78 | [-0.0145, +0.0129] | 0.0145 | 0.0112 | -0.0006 [-0.0018, +0.0002] | no | +0.0026 [-0.0052, +0.0121] | +0.0057 |
| expected board, p2B 0.2 | | [-0.0013, +0.0013] | 0.0013 | | +0.0022 [-0.0006, +0.0053] | yes, above | +0.0019 [+0.0003, +0.0037] | +0.0024 |
| test-like board | | [-0.0029, +0.0021] | 0.0029 | | -0.0035 [-0.0141, +0.0061] | yes, below | -0.0032 [-0.0084, +0.0009] | +0.0029 |

- **The noise floor.** From the seed alone: 0.017 on a group, 0.032 on a refs-0 subset, 0.0013 on the expected
  board delta, 0.003 on the test-like board delta (largest of four reseeds; SD up to 0.007 and 0.015). The two board
  composites are much steadier than their parts.
- **The molecule bootstrap does not contain it.** 4 of the 44 reseed rows have a 95 % interval that excludes zero
  (`rows.*.seed_minus_base.*.ci95`), among them class2_B_refs0 for seed 4, -0.0320 [-0.0624, -0.0073]. The interval
  treats both fits as fixed.
- **Seed 0 is a high draw on class2_B.** It reads 0.7556 (seeds 1 to 4: 0.7557, 0.7385, 0.7481, 0.7460) and on the
  refs-0 subset 0.6157 (0.6079, 0.5844, 0.5852, 0.5837). Four draws are weak evidence, and the random column moved
  the same two rows the other way (+0.0124, +0.0151), so read class2_B as noisy by about 0.02 to 0.03 in either
  direction, not as biased.
- **The random-column control is seed-sized.** In absolute size it is within the largest reseed on every group and
  refs-0 subset, equal to it on the test-like board delta (+0.0029) and above it on the expected board delta
  (+0.0024 against 0.0013). So the expected board's floor is nearer 0.0025 than 0.0013.
- **The bag.** No group is outside what one reseed does. Three rows are: the expected board (+0.0022, above, but
  the random column reads +0.0024 there), the test-like board (-0.0035, below) and class2_A_refs0 (-0.0140, below; the bag reads 0.6366 where the five single
  fits read 0.6436 to 0.6556, 5 molecules better and 9 worse than their mean). All three intervals against seed 0
  cover zero. Against the mean single fit the bag is ahead on all five groups (+0.0007 to +0.0058; only
  regrouped_resampled's and the expected board's intervals exclude zero) and behind on class2_A_refs0 and
  class2_B_refs0. Averaging helps the library-like molecules slightly and not the test-like ones.

## Cost at serving

[serve_time.json](serve_time.json) (`serve_time.py`): `predict.rerank.TreeModel(...).raw` on the 1,070,657 dev rows
the screen reads (92 features, the compiled single-threaded walk; one warm-up, then five calls). Base, 720 trees:
10.4 s minimum, 11.4 s median. Bag, 3,600 trees: 67.7 s minimum, 72.6 s median. Ratio 6.5, not 5; the cause was not
investigated, and the machine is shared (the calls ranged 10.4 to 15.2 s and 67.7 to 100.6 s). Scaling the brief's
"about 90 s of a 5,800 s Kaggle run" by 5 to 6.5 gives about 450 to 590 s, 6 to 9 % more run time; that is
arithmetic, not a Kaggle measurement.

## Limits

- Four reseeds: the "largest abs" is a low estimate of the range, and the SD of five fits is itself uncertain.
- The seed changes row and column subsampling only; the fit's other instability (the rounds, 363 against 720, moved
  groups by 0.02 in the manager's control) is not in these numbers.
- The refs-0 subsets are small (51 and 78 molecules); a single molecule moving between ranks 1 and 2 is 0.010 and
  0.006 of their MRR.
- One bag size, as designed. Whether a bag-against-bag comparison would make a steadier screen was not tested.
- The final slice was not read; no answers were read except through the tables' labels in the standard reader.

## Recommendation

**Drop the bag as a gap closer.** Its effect is within 0.004 of zero on both board composites with opposite signs,
negative where it matters (the test-like subset, intervals covering zero), far below the board's 0.03 noise floor,
and it costs 6 to 9 % of the run. Seed variance is not part of the 0.10 gap between the dev prediction and the board.
**Adopt the noise floor for reading this round's screens:** a column that moves a single group by less than about
0.02, or a refs-0 subset by less than about 0.03, has not shown anything, whatever its molecule-bootstrap interval
says; the expected board delta (floor 0.0013 from the reseeds, 0.0024 with the random column) and the test-like
board delta (floor 0.003) are the rows to read.
