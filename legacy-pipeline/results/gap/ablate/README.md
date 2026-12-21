# gap-ablate: which column families carry the test-like molecules (6 November 2026)

**Result.** No family of the champion's columns hurts the test-like molecules (`refs == "0"`). Refitting the trees
without any one of the eight families never raises the test-like board delta beyond the random-column control's interval, and
seven of the eight point estimates are losses. The refs-0 molecules depend most on the **analogue** columns (test-like
board -0.024 [-0.042, -0.007] without them, the only resolved one), then on documentation (-0.017 [-0.035, +0.001])
and poolstruct (-0.016 [-0.033, +0.001]). **GLACIER**, the family the dev headline depends on most (expected board
-0.023 [-0.032, -0.014]), gives the refs-0 regrouped lists less than a quarter of what it gives the lists of molecules
with references. Recommendation: drop "one over-trusted family" as an explanation of the gap; nothing to adopt.

Every number comes from [record.json](record.json) (4 decimals there, 3 here), which is built from the eight screens
in the family directories and the control in [null_random_r720/](null_random_r720/screen.md).

## Question

For each family of the champion's columns, what do the dev groups, and the refs-0 subsets in particular, lose or
gain when the trees are refitted without it?

## Method

- **Eight arms** (`rankers/gap_ablate/run.py`), one per family, fixed by the brief: `rankers/quickscreen.py fit
  --drop <the family's columns>` (no blocks, the base arm's 720 rounds, 8 threads) and one `read`, run one after
  another against the shared base arm (`/home/dean/mass-spec/build/quickscreen/base`, 92 columns). The columns of
  each family are in `record.json` (`families.<name>.columns`). `order_score`, `s4_rank`, the six `lib_*`,
  `n_spectra` and `positive_share` stay in every arm.
- **Differences are ablated minus base**, paired over molecules, 2,000 bootstrap resamples, seed 0. **Negative: the
  trees lose without the family.** Dev-v2-top300 over the GLACIER-clean dev molecules; the final slice is not read.
- **One reading added** by `rankers/gap_ablate/record.py` from the screens' per-molecule reciprocal ranks: the same
  differences over the molecules with references (`refs != "0"`), and a "with-references board" built like the
  screen's test-like board. The refs-0 readings recomputed this way equal the screens' in every arm.
- **Control:** the manager's random column added to the base at the same rounds; last row of both tables.

## Readings

Base arm MRR: class 1 0.907, would-be A 0.836, would-be B 0.756, regrouped kept 0.587, regrouped resampled 0.560;
refs 0: A 0.651, regrouped kept 0.403, regrouped resampled 0.386. Bold: the 95 % interval excludes zero.

| arm (columns dropped) | class 1, refs >= 1 (n 485) | class 2 would-be A (n 379) | class 2 would-be B (n 230) | regrouped kept (n 230) | regrouped resampled (n 230) | A, refs 0 (n 51) | regrouped kept, refs 0 (n 78) | regrouped resampled, refs 0 (n 78) | expected board, p2B 0.2 | test-like board |
|---|---|---|---|---|---|---|---|---|---|---|
| documentation (4) | +0.002 [-0.009, +0.014] | **-0.033 [-0.052, -0.014]** | **+0.031 [+0.009, +0.058]** | **-0.039 [-0.064, -0.015]** | **-0.026 [-0.050, -0.004]** | -0.039 [-0.104, +0.017] | -0.037 [-0.079, +0.001] | **-0.040 [-0.084, -0.000]** | **-0.015 [-0.023, -0.008]** | -0.017 [-0.035, +0.001] |
| tier (2) | -0.001 [-0.008, +0.004] | -0.006 [-0.016, +0.005] | -0.003 [-0.012, +0.006] | +0.004 [-0.002, +0.009] | +0.002 [-0.006, +0.011] | -0.021 [-0.063, +0.016] | +0.003 [-0.005, +0.011] | -0.001 [-0.010, +0.008] | -0.002 [-0.005, +0.002] | -0.006 [-0.018, +0.005] |
| ranker (6) | +0.006 [-0.003, +0.015] | +0.011 [-0.000, +0.024] | +0.008 [-0.009, +0.025] | -0.015 [-0.037, +0.004] | -0.007 [-0.026, +0.012] | +0.030 [-0.013, +0.076] | +0.003 [-0.034, +0.038] | +0.005 [-0.034, +0.041] | +0.002 [-0.003, +0.008] | +0.010 [-0.003, +0.024] |
| mass_window (3) | **+0.007 [+0.001, +0.015]** | -0.001 [-0.009, +0.007] | **-0.017 [-0.033, -0.000]** | -0.001 [-0.013, +0.010] | +0.007 [-0.003, +0.017] | -0.023 [-0.069, +0.015] | +0.001 [-0.008, +0.011] | +0.005 [-0.002, +0.014] | +0.002 [-0.002, +0.005] | -0.005 [-0.017, +0.006] |
| fragments (26) | +0.000 [-0.008, +0.008] | +0.002 [-0.012, +0.016] | **-0.020 [-0.040, -0.002]** | **-0.020 [-0.038, -0.004]** | -0.016 [-0.034, +0.002] | -0.041 [-0.091, +0.003] | +0.013 [-0.014, +0.041] | -0.006 [-0.030, +0.016] | -0.003 [-0.008, +0.002] | -0.011 [-0.026, +0.003] |
| glacier (7) | +0.002 [-0.006, +0.010] | **-0.025 [-0.045, -0.007]** | **-0.040 [-0.068, -0.011]** | **-0.082 [-0.116, -0.051]** | **-0.083 [-0.118, -0.047]** | -0.026 [-0.065, +0.012] | -0.029 [-0.076, +0.015] | -0.021 [-0.067, +0.020] | **-0.023 [-0.032, -0.014]** | -0.011 [-0.024, +0.002] |
| analogue (12) | -0.013 [-0.030, +0.003] | -0.003 [-0.019, +0.015] | -0.019 [-0.046, +0.008] | **-0.053 [-0.081, -0.026]** | **-0.047 [-0.074, -0.019]** | -0.021 [-0.079, +0.034] | **-0.101 [-0.155, -0.056]** | **-0.095 [-0.148, -0.050]** | **-0.013 [-0.021, -0.004]** | **-0.024 [-0.042, -0.007]** |
| poolstruct (22) | +0.006 [-0.002, +0.014] | **-0.016 [-0.030, -0.003]** | +0.007 [-0.012, +0.027] | **-0.018 [-0.035, -0.002]** | -0.007 [-0.025, +0.010] | -0.050 [-0.109, +0.004] | -0.019 [-0.048, +0.006] | -0.018 [-0.050, +0.008] | **-0.006 [-0.012, -0.000]** | -0.016 [-0.033, +0.001] |
| random column added (control) | +0.004 [-0.002, +0.010] | +0.005 [-0.004, +0.015] | +0.012 [-0.004, +0.028] | +0.000 [-0.012, +0.012] | +0.003 [-0.007, +0.013] | +0.004 [-0.031, +0.041] | +0.008 [-0.005, +0.028] | +0.006 [-0.001, +0.014] | +0.002 [-0.001, +0.006] | +0.003 [-0.007, +0.014] |

The same differences, refs 0 beside refs >= 1 ("regrouped" is the mean of the kept and resampled tables):

| arm | A, refs 0 (n 51) | A, refs >= 1 (n 328) | B, refs 0 (n 78) | B, refs >= 1 (n 152) | regrouped (mean of the two tables), refs 0 (n 78) | regrouped, refs >= 1 (n 152) | test-like board | with-references board |
|---|---|---|---|---|---|---|---|---|
| documentation (4) | -0.039 [-0.104, +0.017] | **-0.032 [-0.052, -0.013]** | +0.004 [-0.023, +0.031] | **+0.045 [+0.013, +0.078]** | **-0.039 [-0.080, -0.000]** | **-0.030 [-0.057, -0.003]** | -0.017 [-0.035, +0.001] | **-0.013 [-0.021, -0.006]** |
| tier (2) | -0.021 [-0.063, +0.016] | -0.004 [-0.014, +0.005] | +0.000 [-0.020, +0.020] | -0.005 [-0.013, +0.005] | +0.001 [-0.007, +0.009] | +0.004 [-0.004, +0.014] | -0.006 [-0.018, +0.005] | -0.001 [-0.004, +0.002] |
| ranker (6) | +0.030 [-0.013, +0.076] | +0.008 [-0.003, +0.021] | -0.007 [-0.039, +0.024] | +0.015 [-0.004, +0.035] | +0.004 [-0.033, +0.039] | -0.019 [-0.040, +0.001] | +0.010 [-0.003, +0.024] | +0.001 [-0.004, +0.005] |
| mass_window (3) | -0.023 [-0.069, +0.015] | +0.002 [-0.004, +0.009] | -0.030 [-0.064, +0.001] | -0.010 [-0.028, +0.008] | +0.003 [-0.004, +0.013] | +0.003 [-0.011, +0.017] | -0.005 [-0.017, +0.006] | +0.003 [-0.001, +0.006] |
| fragments (26) | -0.041 [-0.091, +0.003] | +0.009 [-0.004, +0.023] | **-0.035 [-0.074, -0.003]** | -0.013 [-0.038, +0.011] | +0.003 [-0.020, +0.026] | **-0.029 [-0.049, -0.011]** | -0.011 [-0.026, +0.003] | -0.002 [-0.008, +0.003] |
| glacier (7) | -0.026 [-0.065, +0.012] | **-0.024 [-0.043, -0.005]** | -0.036 [-0.079, +0.005] | **-0.043 [-0.079, -0.005]** | -0.025 [-0.069, +0.016] | **-0.112 [-0.156, -0.070]** | -0.011 [-0.024, +0.002] | **-0.024 [-0.033, -0.016]** |
| analogue (12) | -0.021 [-0.079, +0.034] | +0.000 [-0.018, +0.018] | **-0.095 [-0.149, -0.046]** | +0.021 [-0.006, +0.049] | **-0.098 [-0.151, -0.053]** | -0.025 [-0.059, +0.007] | **-0.024 [-0.042, -0.007]** | -0.006 [-0.014, +0.001] |
| poolstruct (22) | -0.050 [-0.109, +0.004] | -0.011 [-0.024, +0.003] | -0.015 [-0.049, +0.019] | +0.019 [-0.004, +0.045] | -0.018 [-0.047, +0.006] | -0.010 [-0.031, +0.010] | -0.016 [-0.033, +0.001] | -0.004 [-0.009, +0.002] |
| random column added (control) | +0.004 [-0.031, +0.041] | +0.005 [-0.003, +0.014] | +0.015 [-0.014, +0.049] | +0.011 [-0.006, +0.029] | +0.007 [-0.002, +0.019] | -0.002 [-0.015, +0.013] | +0.003 [-0.007, +0.014] | +0.002 [-0.002, +0.005] |

**What the refs-0 molecules depend on most.** Analogue first: their regrouped lists lose 0.101 (kept) and 0.095
(resampled) of a base 0.40 and 0.39 without it. Then documentation (A -0.039, regrouped -0.037 and -0.040),
poolstruct (A -0.050 [-0.109, +0.004]), fragments (A -0.041 [-0.091, +0.003]) and GLACIER (-0.02 to -0.03 on all
three). On these three subsets (n 51 and 78) only the analogue losses, and documentation on the resampled lists, exclude zero.

**Families the trees are better off without: none.** The only positive test-like board delta is the ranker family's,
+0.010 [-0.003, +0.024] (would-be A refs 0 +0.030 [-0.013, +0.076], 9 molecules better and 3 worse), against the
control's +0.003 [-0.007, +0.014]: not resolved. On the expected board, ranker (+0.002 [-0.003, +0.008]) and
mass_window (+0.002 [-0.002, +0.005]) equal the control (+0.002 [-0.001, +0.006]). The tier columns are not missed
anywhere (no interval excludes zero), and do no harm. One cell outside the board terms: without
documentation the un-regrouped would-be B lists gain +0.031 [+0.009, +0.058], all of it on molecules with references
(+0.045 [+0.013, +0.078]; refs 0 +0.004), while the regrouped lists of the same molecules lose.

**Refs 0 against molecules with references** (second table).

- GLACIER carries the regrouped lists of molecules with references (-0.112 [-0.156, -0.070] without it) far more
  than those of refs-0 molecules (-0.025 [-0.069, +0.016]). Its with-references board delta is -0.024
  [-0.033, -0.016], its test-like one -0.011 [-0.024, +0.002].
- Analogue is the reverse: -0.098 [-0.151, -0.053] at refs 0 against -0.025 [-0.059, +0.007] with references.
- Fragments matter to the regrouped lists with references (-0.029 [-0.049, -0.011]) and not to those at refs 0
  (+0.003 [-0.020, +0.026]).
- Documentation is the same in both: A -0.039 and -0.032, regrouped -0.039 and -0.030.
- Gain is a poor guide to this: the analogue columns hold at least 15.4 % of the base arm's gain and GLACIER's at
  least 3.6 % (`base_gain_share_listed`), yet GLACIER's removal costs the dev headline most.

## What it means for the gap

- The champion's 92 columns hold no tier-2 habit that removing one family exposes, so the distance between the dev
  reading and the board is not one mis-trusted family.
- Part of the dev benchmark's optimism is where GLACIER's gain sits: the dev headline credits it with 0.023 of
  expected board, the test-like molecules with 0.011 [-0.002, +0.024].
- The test-like molecules live on analogue and documentation evidence; that is where columns for the hidden test
  should be looked for first.

## Limits

- The refs-0 sets hold 51 and 78 molecules: the would-be A intervals are 0.04 to 0.06 either side, and only
  analogue is resolved on the test-like board.
- The first table has 80 intervals and no correction for that. Cells that barely exclude zero (mass_window on class 1
  and on would-be B, poolstruct's expected board) are at the size of the control's own movements.
- The refs-0 against with-references contrasts are read off two intervals, were not tested as interactions, and
  were picked out after seeing the table. Treat them as leads.
- Single families only: where two families carry the same information, dropping one lets the other stand in. The
  always-kept columns were not ablated (`s4_rank` alone has 51 % of the base arm's gain: its `fit.json`,
  `gain_share`).
- A screen, not the champion's procedure: the final refit only, 720 rounds in every arm (an ablated arm's own choice
  of rounds was not made, by design), and one draw of the control, which adds a column rather than dropping one.
- The first read of the documentation arm stopped with "working source changed during evaluation" (I wrote
  `record.py` while it ran). It was read again from the same fitted model; no number comes from the stopped read.

## Recommendation

Drop the over-trusted-family explanation; adopt nothing and remove nothing. Leads, none of them run here: why
GLACIER helps refs-0 regrouped lists so much less than the others; whether the ranker family's positive test-like
reading survives on a larger refs-0 set (51 molecules cannot resolve 0.01); and analogue-type evidence as the place
to add for the test-like molecules.
