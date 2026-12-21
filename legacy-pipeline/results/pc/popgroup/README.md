# pc-popgroup: documentation relative to the same-formula group (7 November 2026)

**Question.** Do documentation columns relative to the candidate's same-composition group in its list let the trees
spend the documentation prior where it separates isomers and withhold it where the whole group is undocumented,
raising the refs-0 and would-be-A readings without a cost elsewhere? (Pattern from `results/public_compare/README.md`.)

**Method.** Six columns per row within each list `(condition, molecule_id)` over the rows of the same `composition`,
from the table's own `pop`: `docg_n`, `docg_n_doc`, `docg_max`, `docg_rel`, `docg_rank`, `docg_share`
([blocks.py](../../../rankers/pc_popgroup/blocks.py); definitions in its docstring). The builder never loads
`is_answer` and asserts order independence (recomputed on a shuffled copy) and no NaN/inf (`pop` has no NaN in any of
the five tables; [blocks_summary.json](blocks_summary.json)). In the two resampled tables the retiered answers
already carry a donor's counts in `pop` (the tables' donor, drawn from the whole 5 ppm window and not recorded), so
the columns inherit that substitution; no further donor was drawn. One quick-screen fit at the base arm's 720 rounds,
seed 0, 8 threads (`rankers/quickscreen.py fit/read`), read against the base arm on the 609 GLACIER-clean dev
molecules. Candidate fixed in advance ([candidate.md](candidate.md)); no tuning, no fallback.

**Readings** ([screen.md](screen.md), [screen.json](screen.json), [record.json](record.json)); control = random
column at 720 rounds (`/home/dean/mass-spec/build/quickscreen/null_random_r720`, copied into record.json).

| group | n | delta [95 %] | better / worse | control delta [95 %] |
|---|---|---|---|---|
| class1_refs | 485 | +0.0039 [-0.0032, +0.0107] | 19 / 14 | +0.0035 [-0.0022, +0.0101] |
| class2_A | 379 | +0.0004 [-0.0083, +0.0093] | 22 / 17 | +0.0050 [-0.0036, +0.0151] |
| class2_B | 230 | -0.0067 [-0.0206, +0.0079] | 10 / 17 | +0.0124 [-0.0035, +0.0283] |
| regrouped_kept | 230 | -0.0071 [-0.0177, +0.0027] | 11 / 21 | +0.0003 [-0.0118, +0.0124] |
| regrouped_resampled | 230 | +0.0055 [-0.0034, +0.0143] | 16 / 10 | +0.0025 [-0.0066, +0.0126] |
| class2_A refs 0 | 51 | -0.0282 [-0.0620, -0.0028] | 4 / 6 | +0.0040 [-0.0310, +0.0410] |
| class2_B refs 0 | 78 | -0.0181 [-0.0503, +0.0139] | 4 / 8 | +0.0151 [-0.0141, +0.0490] |
| regrouped_kept refs 0 | 78 | -0.0105 [-0.0256, -0.0007] | 2 / 8 | +0.0083 [-0.0051, +0.0275] |
| regrouped_resampled refs 0 | 78 | -0.0087 [-0.0239, +0.0006] | 3 / 5 | +0.0057 [-0.0006, +0.0144] |

- Expected board delta (p2B 0.16 region, mean of the two regrouped tables): +0.0008 [-0.0023, +0.0038] at p2B 0.1,
  +0.0007 [-0.0027, +0.0041] at 0.2; control +0.0022 / +0.0024. Inside the seed floor (0.0013) and the control: null.
- Test-like board delta: **-0.0087 [-0.0185, -0.0009]**; control +0.0029 [-0.0074, +0.0136]. Beyond the seed floor
  (0.003), just below the control's interval, and every refs-0 subset is negative (the refs-0 seed floor is 0.032, so
  no single subset is beyond noise; the consistent sign is).
- Gain share of the six columns 0.0095 (`docg_rank` 0.0051, `docg_rel` 0.0015, `docg_share` 0.0014; [fit.json](fit.json)):
  the trees barely use them.
- Public-comparison molecules ([movement.json](movement.json), class-2 lists, paired against the base arm): the 52
  where the notebook is first and P is not: -0.0224 [-0.0622, +0.0133], 6 better / 9 worse (control -0.0062
  [-0.0483, +0.0390], 8 / 7); the 123 where P is first and the notebook not: +0.0169 [-0.0068, +0.0434], 8 / 3
  (control +0.0318 [+0.0054, +0.0623], 9 / 2). The columns did not move the battleground molecules the intended way.

**Limits.** One fit, one seed; a quick screen, not the champion's procedure. The base arm is not P (it ranks 110 of
the 123 "ours first" molecules first, not 123), so the 52/123 sets are P's, read on the base arm. The groups are large
(mean 160 to 185 rows; 97 % of rows share their composition with another row), so `docg_n`/`docg_max` are close to
list-level constants. The donor of the resampled tables is the tables' own (whole-window) donor, not one drawn from
the list's rows.

**Recommendation: drop.** The expected board delta is null and the test-like reading moves the wrong way (refs-0
subsets all negative, -0.0087 test-like); the hypothesis that group-relative documentation helps the undocumented
isomer is not supported. Revisit only if a fragment-evidence column that separates same-formula isomers exists to
pair with it (the prior alone cannot know when to stand down).
