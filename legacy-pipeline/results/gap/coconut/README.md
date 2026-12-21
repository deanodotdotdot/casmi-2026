# gap-coconut: COCONUT's own documentation of a structure (6 November 2026)

**Question.** Do COCONUT's per-structure documentation fields (collections, organisms, DOIs, synonyms, annotation
level, CAS) add to the champion's trees, in particular on the test-like would-be-A molecules (`refs == "0"`)?

**Answer.** No. The quick screen reads negative in four of five groups and the expected board delta is
-0.006 to -0.009; on the test-like subsets nothing is distinguishable from zero. Recommendation: **drop**.

## Method

- `rankers/gap_coconut/build.py` parses `data/coconut/coconut_csv-10-2026.csv` (CC0, sha256 `ad4b1744…4b46a`, 738,794
  rows, 479,690 14-character blocks) with pandas `usecols`, joins on the first 14 characters of `standard_inchi_key`
  (maximum of each count over rows sharing a block) and writes the ten columns fixed in the brief as five blocks.
- Resampled tables: each retiered answer (`is_answer` and `tier_b == 1`) takes the raw values of one donor, a tier-B
  non-answer row of the same list drawn with `rankers.regroup.donor(molecule_id, keys)`. **The donor is drawn from the
  list's rows** (the tables' own donor came from the whole 5 ppm window and is not recorded). All 616 tier-2 and 196
  tier-1 retiered answers took a donor; every donor's COCONUT values are zero.
- One fit and one read with `rankers/quickscreen.py` (8 threads) against the shared base
  (`/home/dean/mass-spec/build/quickscreen/base`, model sha256 `b69b7d50…ffa13`). Tier-1 rows are read through a filter
  on the GLACIER-clean dev molecules; the final slice is never loaded.
- Join coverage: of the candidate rows the pool flags `in_coconut`, the join matched **0.902** (272,574 of 302,188;
  0.886 to 0.907 per table); 1,725 rows joined without the flag. The rest was not repaired.

Every number below comes from [blocks.json](blocks.json) (parse, blocks, coverage, step 1), [fit.json](fit.json),
[screen.json](screen.json) / [screen.md](screen.md), and the manager's null control, copied here as
`null_random_screen.{md,json}` and `null_random_fit.json` (from `/home/dean/mass-spec/build/quickscreen/null_random`,
screen.json sha256 `c40d3d20…2bf9`).

## Step 1: before any fit (tier-1 ordinary table, class-2 lists, GLACIER-clean dev)

Each list ordered by one column alone; MRR@25, ties at the mean rank, 0 when the answer is not in the list, no
metric-key deduplication; bootstrap over molecules, 2,000 resamples, seed 0.

| group | lists (with answer) | answers in COCONUT | rivals in COCONUT | answer strictly top `coco_doc` (or tied) | MRR by `coco_doc` | MRR by `pop` | difference |
|---|---|---|---|---|---|---|---|
| would-be A, refs == 0 | 51 (46) | 0.457 | 0.069 | 0.000 (0.059) | 0.068 [0.036, 0.105] | 0.405 [0.297, 0.519] | -0.337 [-0.455, -0.222] |
| would-be A, refs >= 1 | 328 (324) | 0.398 | 0.072 | 0.073 (0.134) | 0.133 [0.105, 0.163] | 0.596 [0.556, 0.635] | -0.462 [-0.510, -0.415] |
| would-be B, refs == 0 | 78 (68) | 0.000 | 0.056 | 0.000 (0.026) | 0.000 | 0.059 [0.029, 0.097] | -0.059 [-0.097, -0.029] |
| would-be B, refs >= 1 | 152 (150) | 0.000 | 0.042 | 0.000 (0.020) | 0.000 | 0.061 [0.042, 0.082] | -0.061 [-0.082, -0.042] |

Membership does separate would-be-A answers from rivals (0.40 to 0.46 against 0.07), but more than half of those
answers are not in COCONUT by this join, and an answer that is there almost never has the list's highest `coco_doc`
(never, on the 51 test-like lists). As an ordering, COCONUT's documentation is far below our `pop`. Would-be B: no
answer is in COCONUT, as expected; the columns can only count against the answer there.

## Step 2: the quick screen (candidate minus base)

Fit: 428 rounds (base 720), inner tier-2 validation 0.8245 against the base's 0.8143. The ten columns hold **3.9 %** of
the trees' gain: `coco_in` 1.33 %, `coco_synonyms` 1.13 %, `coco_doc_rank` 0.56 %, `coco_collections` 0.35 %, the other
six 0.13 % or less each.

| group | n | base | candidate | delta [95 %] | better / worse |
|---|---|---|---|---|---|
| class1_refs | 485 | 0.9068 | 0.9082 | +0.0013 [-0.0079, +0.0101] | 21 / 21 |
| class2_A | 379 | 0.8364 | 0.8136 | -0.0228 [-0.0382, -0.0060] | 30 / 47 |
| class2_B | 230 | 0.7556 | 0.7293 | -0.0263 [-0.0458, -0.0068] | 12 / 30 |
| regrouped_kept | 230 | 0.5868 | 0.5756 | -0.0112 [-0.0274, +0.0047] | 17 / 32 |
| regrouped_resampled | 230 | 0.5602 | 0.5557 | -0.0044 [-0.0225, +0.0128] | 17 / 32 |
| class2_A_refs0 | 51 | 0.6505 | 0.6115 | -0.0390 [-0.1057, +0.0184] | 9 / 9 |
| class2_B_refs0 | 78 | 0.6157 | 0.5746 | -0.0411 [-0.0777, -0.0093] | 6 / 13 |
| regrouped_kept_refs0 | 78 | 0.4032 | 0.4130 | +0.0098 [-0.0154, +0.0353] | 9 / 10 |
| regrouped_resampled_refs0 | 78 | 0.3862 | 0.3908 | +0.0046 [-0.0176, +0.0286] | 7 / 9 |

Expected board delta (regrouped term the mean of the two tables): p2B 0: -0.0061 [-0.0111, -0.0012], 0.1: -0.0069
[-0.0120, -0.0020], 0.2: -0.0077 [-0.0134, -0.0023], 0.3: -0.0085 [-0.0152, -0.0023].
Test-like board delta: **-0.0095 [-0.0277, +0.0073]**.

**The null control** (one random column, 363 rounds, gain share 0.04 %): class1_refs +0.0138 [+0.0074, +0.0207],
class2_A +0.0034 [-0.0078, +0.0163], class2_B +0.0214 [+0.0015, +0.0420], regrouped_kept -0.0062 [-0.0204, +0.0074],
regrouped_resampled -0.0174 [-0.0330, -0.0018]; expected board +0.0036 to +0.0000; test-like board -0.0002
[-0.0103, +0.0096]. A random column therefore moves single groups by up to 0.02 with intervals that exclude zero, so
the bootstrap intervals understate a refit's noise and the sizes above are within it. What the screen supports is
"no gain", not "a measured loss of 0.02".

## Why it does not help (a reading, not a test)

The trees are fitted on tier 2, whose answers are 0.90 in COCONUT (the 616 retiered answers' own `coco_in`,
`blocks.json`), and read on dev molecules whose would-be-A answers are 0.40 to 0.46 in COCONUT and whose would-be-B
answers are never there. The inner tier-2 validation improves (+0.010) while the dev reading falls: the columns teach a
membership prior that the test-like molecules do not share. This is the pattern earlier sessions gave for keeping
membership features out of the trees.

## Limits

- One quick-screen fit, not the champion's procedure; noise as shown by the null control.
- The test-like subsets are small (n 51 and 78).
- 9.8 % of the rows the pool flags `in_coconut` are not matched by the 14-character join and read as absent.
- The fallback (a second fit without `coco_in`) was **not run**: its condition, a clearly positive first screen, did
  not occur. Whether the count columns alone would be neutral is therefore not known.
- In tier 1 the kept and resampled blocks are identical (no would-be-B answer is in COCONUT, every donor is absent
  too), so the two regrouped rows differ only through the tables' other columns.
- `name` was listed as a field to use but none of the ten fixed columns needs it; it was not read.

## Recommendation

Drop. COCONUT's own fields do not explain the gap to the public pipeline: on the same lists they order far worse than
our `pop`, and the trees gain nothing from them on dev. If a documentation prior is what we lack, it is the
PubChem-wide part (substance records, depositor classes, synonym counts), not COCONUT's record of the structure.
