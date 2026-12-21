# gap2-experts: two sets of trees, chosen per list by whether the library has a hit (6 November 2026)

**Question.** Do two sets of trees, one fitted on the training lists that have a library hit above the cutoff and
one on those that have none, each applied to the dev lists of its own kind, read better than the single base model?

**Answer.** No. Routing moves reciprocal rank between groups without a net gain: class 1 rises by 0.011 and the
resampled regrouped lists by 0.020, would-be A falls by 0.014, and the expected board delta is +0.0004
[-0.0049, +0.0059], inside the seed noise (0.0013). The test-like board delta is -0.0067 [-0.0223, +0.0077]: below
the seed noise (0.003), interval including zero. Drop.

## Method

`rankers/gap2_experts/experts.py` on base `e127f52`; every number below is in [experts.json](experts.json)
([screen.md](screen.md) is its table), the gain shares in [gain_share.json](gain_share.json).

- **Gate, per list:** "hit" if any row of the list has `lib_above_cutoff == 1`, else "none". No label is used.
- **Fit:** the base arm's training rows (`rankers/quickscreen.py fit`: 996,532 plain rows of 699 tier-2 molecules,
  194,849 regrouped rows of 682, the same query weights 0.25 / 2 / 0.5), split by the gate. Each expert: the
  champion's 92 columns and setting, 720 rounds, 8 threads, seed 0, the `xgb.train` call of
  `rankers/gap_crossfit/crossfit.py`'s `fold`; no weight rescaled.

  | expert | rows | lists | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | regrouped | molecules | weight |
  |---|---|---|---|---|---|---|---|---|---|---|
  | hit | 596,680 | 2,069 | 516 | 368 | 431 | 481 | 138 | 135 | 524 | 792.5 |
  | none | 594,701 | 2,108 | 183 | 331 | 268 | 218 | 561 | 547 | 561 | 1,645.5 |

  A hit exists in 73.8 % of the `class1` training lists and 19.7 % of the `class2` lists (as the brief says); 386
  molecules have lists in both experts.
- **Read:** the routed margin on the class1 and class2 rows of the 1,619 GLACIER-clean dev molecules in the suite's
  three tables, as a one-column score table per variant, read by `labtools.evaluate.evaluate` as a column experiment
  against the shared base model (`/home/dean/mass-spec/build/quickscreen/base`), then the quick screen's report.
  Paired bootstrap over molecules, 2,000 resamples, seed 0. Tier 2 fitted, tier-1 dev read; the final slice is
  excluded (asserted with `rankers.realistic.dev_mask`).
- **Column-path check (passed before the routed read):** the base model's own margin read through the same column
  path against the base model: 0 of 940,665 + 64,996 + 64,996 rows with another rank, and in all five groups no
  molecule with another rank and every paired difference exactly 0.

## Readings (routed minus base)

"Reseed" is the largest absolute difference of four reseeds of the base arm on the same row
(`results/gap/bag/README.md`); "beyond" says whether the difference is outside it.

| row | n | base | routed | delta [95 %] | better / worse | reseed | beyond |
|---|---|---|---|---|---|---|---|
| class1_refs | 485 | 0.9068 | 0.9179 | +0.0111 [+0.0023, +0.0203] | 30 / 16 | 0.0060 | above |
| class2_A | 379 | 0.8364 | 0.8225 | -0.0139 [-0.0284, -0.0006] | 27 / 32 | 0.0080 | below |
| class2_B | 230 | 0.7556 | 0.7523 | -0.0033 [-0.0215, +0.0149] | 14 / 15 | 0.0171 | no |
| regrouped_kept | 230 | 0.5868 | 0.5888 | +0.0020 [-0.0126, +0.0177] | 21 / 17 | 0.0083 | no |
| regrouped_resampled | 230 | 0.5602 | 0.5800 | +0.0198 [+0.0055, +0.0355] | 27 / 9 | 0.0091 | above |
| class2_A_refs0 | 51 | 0.6505 | 0.6072 | -0.0433 [-0.0989, +0.0045] | 4 / 9 | 0.0070 | below |
| class2_B_refs0 | 78 | 0.6157 | 0.5851 | -0.0307 [-0.0663, +0.0012] | 4 / 9 | 0.0320 | no |
| regrouped_kept_refs0 | 78 | 0.4032 | 0.4186 | +0.0155 [-0.0041, +0.0432] | 9 / 3 | 0.0159 | no |
| regrouped_resampled_refs0 | 78 | 0.3862 | 0.4126 | +0.0264 [+0.0036, +0.0576] | 11 / 2 | 0.0145 | above |
| **expected board, p2B 0.2** | | | | **+0.0004 [-0.0049, +0.0059]** | | 0.0013 | no |
| **test-like board** | | | | **-0.0067 [-0.0223, +0.0077]** | | 0.0029 | below |

Expected board at other regrouped shares (regrouped term the mean of the two tables): p2B 0 -0.0018
[-0.0066, +0.0025], 0.1 -0.0007 [-0.0056, +0.0040], 0.3 +0.0015 [-0.0045, +0.0076]. Natural-product slice (14
molecules): class1_refs +0.0119 [+0.0000, +0.0298], class2_A -0.0643 [-0.2286, +0.0714].

## By the gate

Share of dev lists with a hit: class1_refs 359 of 485 (74.0 %), class2_A 34 of 379 (9.0 %; refs 0: 9 of 51),
class2_B 9 of 230 (3.9 %; refs 0: 2 of 78), each regrouped table 9 hit, 211 none and 10 molecules without a list.

| group / expert that read it | n | base | routed | delta [95 %] | better / worse |
|---|---|---|---|---|---|
| class1_refs / hit | 359 | 0.9537 | 0.9658 | +0.0121 [+0.0031, +0.0221] | 17 / 3 |
| class1_refs / none | 126 | 0.7732 | 0.7814 | +0.0082 [-0.0131, +0.0311] | 13 / 13 |
| class2_A / hit | 34 | 0.7265 | 0.6393 | -0.0872 [-0.1998, +0.0162] | 6 / 10 |
| class2_A / none | 345 | 0.8472 | 0.8405 | -0.0067 [-0.0188, +0.0041] | 21 / 22 |
| class2_A refs 0 / hit | 9 | 0.4815 | 0.5529 | +0.0714 [-0.0073, +0.1892] | 3 / 1 |
| class2_A refs 0 / none | 42 | 0.6868 | 0.6189 | -0.0679 [-0.1265, -0.0198] | 1 / 8 |
| class2_B / none | 221 | 0.7570 | 0.7535 | -0.0034 [-0.0213, +0.0128] | 12 / 14 |
| class2_B refs 0 / none | 76 | 0.6231 | 0.5917 | -0.0315 [-0.0693, +0.0007] | 4 / 9 |
| regrouped_kept / none | 211 | 0.6166 | 0.6166 | -0.0000 [-0.0162, +0.0155] | 19 / 16 |
| regrouped_resampled / none | 211 | 0.5875 | 0.6044 | +0.0168 [+0.0037, +0.0315] | 24 / 8 |
| regrouped_resampled refs 0 / none | 66 | 0.4502 | 0.4807 | +0.0305 [+0.0039, +0.0646] | 10 / 2 |

(The rows with 9 or 2 hit lists are in screen.md.) What the split shows:

- The hit expert is where class 1 gains (17 better, 3 worse on the 359 hit lists). On the class-2 lists it reads,
  the hit is another molecule's spectrum, and there it loses most: 34 lists (9 % of class2_A) carry more than half
  of class2_A's loss, with an interval that includes zero.
- The none expert, whose training weight is 85 % class 2 and regrouped lists, does not rank would-be A isomers
  better than the base (-0.007, inside the noise) and is worse on the refs-0 would-be A lists it reads
  (-0.068 [-0.127, -0.020], n 42). It is better on the resampled regrouped lists and no different on the kept ones.

So the single model's trade between the two problems is still there after routing; it has moved (class 1 and the
resampled regrouped lists up, would-be A down), and the test-like molecules are on the losing side.

## Gain shares (15 largest of each, [gain_share.md](gain_share.md))

The none expert looks like the base (`s4_rank` 0.475 against 0.514, `ranker_score` 0.051 against 0.041,
`analogue_tan_max` 0.022 against 0.013, `glacier_cos_z` 0.021 against 0.016). The hit expert leans on the analogue
score (`analogue_rank` 0.186 against 0.081, `analogue_tan_top` 0.052 against 0.019) and away from the ranker
(`ranker_score` 0.009, `order_score` 0.016 against 0.057) and GLACIER (`glacier_cos_z` 0.006).

## Limits

- One fit per expert at seed 0. The reseed noise above was measured on single models; the routed arm is two fits on
  half the lists each, so its own seed noise is probably larger and was not measured.
- 720 rounds for each expert, the base arm's, as the design fixes; an expert on half the lists may want fewer.
  Not tuned.
- Small sets: 51 and 78 refs-0 molecules, 14 natural-product molecules, 34 and 9 class-2 hit lists. The gate split
  is descriptive; its subsets were not tested against each other.
- Trained on tier 2 only, so this says nothing about experts fitted on the experiment-8 rows (tier 2 plus the 609
  dev molecules).
- The base arm's `fit.json` predates the `seed` field; its seed is the recipe's 0 (`benchmark.merge_rerank.XGB_FIXED`).
- A defect in the record, left as written: the `gain_share` block of experts.json and the last table of screen.md
  list the alphabetically first 15 columns of each fit record, not the largest (the JSON writer sorts keys).
  `experts.py gains` wrote the intended table to gain_share.json from the same fit records; no reading is affected.
- Not checked: whether a full-data fit through this module reproduces the base model tree for tree (the base arm
  was fitted with `--select-rounds`, whose final refit is the same call on the same rows according to
  `results/gap/bag/README.md`; read there, not refitted here).

## Recommendation

Drop. A hard gate on `lib_above_cutoff` gives the trees nothing they cannot already split on, and halves each
expert's training lists. Revisit only with at least twice the training lists per expert (for example tier 2 plus
the dev lists, cross-fitted), and then read the none expert on refs-0 would-be A lists first.
