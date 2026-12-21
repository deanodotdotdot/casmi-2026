# gap-sid: PubChem substance-record counts as documentation evidence (6 November 2026)

**Result: a null.** Nine columns built from PubChem substance-record counts, the core of the public pipeline's
documentation prior, do not improve the champion's trees on any headline dev group, and not on the test-like
molecules. The trees use the columns (6.6 % of the gain), but none of the five group differences is larger than what
one random column produced (up to 0.021). Recommendation: drop them as re-ranker columns.

Every number below comes from the JSON files in this directory; [record.json](record.json) lists them with their
sha256 and puts the candidate beside the random-column control.

## Question

Do PubChem substance-record counts add to the champion's trees, and how much on the molecules with no other public
reference spectrum (`refs == "0"`, the test-like subset)?

## Method

- **Data.** The Kaggle dataset `prvsiyan/pubchem-popularity-counts` (CC0): 105,880,815 InChIKey first blocks with
  their distinct substance records and PubMed articles. Seven files, each sha256 equal to the dataset's
  `PROVENANCE.json` ([sources.json](sources.json)). The substance counts come from PubChem's `CID-SID.gz` of
  27 September 2026, the PubMed counts from `CID-PMID.gz` of 29 August 2025.
- **Columns (nine, fixed in the brief).** `sid_log = ln(1 + substances)`, `sidpm_log = ln(1 + PubMed)`,
  `pop_public = sid_log + sidpm_log`, and within each list the rank, z-score and gap to the best other row of
  `sid_log` and of `pop_public`. A key the dataset lacks has NaN in all nine.
- **Blocks** ([blocks.json](blocks.json), `rankers/gap_sid/build.py`). Five, one per table. In the two resampled
  tables each retiered answer takes the raw counts of a donor drawn with `rankers.regroup.donor` from **the list's
  own tier-B non-answer rows** (the tables' own donor came from the whole 5 ppm window and is not recorded); all 616
  tier-2 and 196 tier-1 retiered answers got a donor. The tier-1 blocks hold only the rows the screen reads, so no
  final-slice molecule was used.
- **Screen.** `rankers/quickscreen.py`, 8 threads, against the shared base (`build/quickscreen/base`, 720 rounds).
  One fit (677 rounds), one read. No second variant.

## Readings

### Before any fit ([step1.json](step1.json))

The dataset covers 98.8 % of the 368,352 unique candidate keys of the 1,619 dev class-2 lists (tier-B rows 100.0 %,
tier-A rows 85.6 %). Our `pop` is 0 for 92.6 % of those rows.

| lists | n (answer in list) | answer rows covered | answer strictly top by `sid_log` | answer's percentile: `sid_log` / `pop_public` / our `pop` | MRR alone: `pop_public` / our `pop` | difference [95 %] |
|---|---|---|---|---|---|---|
| would-be A, refs 0 | 51 (46) | 0.935 | 0.239 | 0.901 / 0.904 / 0.892 | 0.333 / 0.405 | -0.072 [-0.162, +0.008] |
| would-be A, refs ≥ 1 | 328 (324) | 0.925 | 0.302 | 0.911 / 0.911 / 0.976 | 0.517 / 0.596 | -0.078 [-0.110, -0.048] |
| regrouped kept, refs 0 | 68 (53) | 0.982 | 0.057 | 0.736 / 0.773 / 0.640 | 0.066 / 0.059 | +0.008 [-0.029, +0.043] |
| regrouped kept, refs ≥ 1 | 152 (144) | 0.979 | 0.056 | 0.760 / 0.760 / 0.651 | 0.128 / 0.058 | +0.070 [+0.045, +0.098] |

Ordering by one column alone: mid-rank for ties, MRR@25, raw table rows, a missing key counted as 0. The regrouped
rows count the lists present in the kept table (68 of the 78 refs-0 molecules the screen reads).

- On would-be A lists the public prior alone orders **worse** than our `pop` alone, by 0.07 to 0.08.
- On regrouped would-be B lists it orders better than ours only where the molecule has other reference spectra
  (+0.070); on the test-like lists the difference is +0.008 with an interval spanning zero. There the answer has the
  strictly highest substance count in 3 of 53 lists and sits at the 74th percentile of its list.

### The screen ([screen.json](screen.json), [fit.json](fit.json)); control: [null_random_screen.json](null_random_screen.json)

| group | n | base | candidate − base [95 %] | better / worse | random column − base [95 %] |
|---|---|---|---|---|---|
| class1_refs | 485 | 0.9068 | -0.0037 [-0.0122, +0.0061] | 24 / 22 | +0.0138 [+0.0074, +0.0207] |
| class2_A | 379 | 0.8364 | -0.0008 [-0.0169, +0.0182] | 33 / 40 | +0.0034 [-0.0078, +0.0163] |
| class2_B | 230 | 0.7556 | -0.0202 [-0.0432, +0.0033] | 16 / 33 | +0.0214 [+0.0015, +0.0420] |
| regrouped_kept | 230 | 0.5868 | +0.0011 [-0.0166, +0.0187] | 27 / 24 | -0.0062 [-0.0204, +0.0074] |
| regrouped_resampled | 230 | 0.5602 | +0.0031 [-0.0140, +0.0198] | 21 / 17 | -0.0174 [-0.0330, -0.0018] |
| class2_A, refs 0 | 51 | 0.6505 | -0.0208 [-0.0941, +0.0439] | 8 / 8 | -0.0054 [-0.0416, +0.0286] |
| class2_B, refs 0 | 78 | 0.6157 | -0.0681 [-0.1123, -0.0293] | 3 / 20 | +0.0155 [-0.0151, +0.0489] |
| regrouped_kept, refs 0 | 78 | 0.4032 | -0.0135 [-0.0385, +0.0094] | 6 / 11 | -0.0058 [-0.0112, -0.0018] |
| regrouped_resampled, refs 0 | 78 | 0.3862 | +0.0053 [-0.0176, +0.0296] | 8 / 5 | -0.0098 [-0.0242, -0.0016] |

- **Expected board delta** (regrouped term the mean of the two tables): -0.0009 at p2B 0 to -0.0003 at p2B 0.3,
  every interval spanning zero (at p2B 0.2: -0.0005 [-0.0071, +0.0060]). Control: +0.0012 [-0.0034, +0.0062] at
  p2B 0.2.
- **Test-like board delta:** -0.0072 [-0.0265, +0.0138]. Control: -0.0002 [-0.0103, +0.0096].
- **Gain share of the nine columns:** 0.0658. Largest: `pop_public_z` 0.0203, `sidpm_log` 0.0134, `pop_public`
  0.0101, `pop_public_rank` 0.0070, `sid_log_z` 0.0051. The control's random column took 0.0004.
- **The control sets the noise.** One random column moved three of the five groups by 0.014 to 0.021 with bootstrap
  intervals that exclude zero (its fit stopped at 363 rounds against the base's 720). The bootstrap interval covers
  the sampling of molecules, not the refit, so a group difference of about 0.02 or less cannot be told from the
  control. Four of the candidate's five group differences are under 0.004 in size; `class2_B` is -0.0202, the size of
  the control's +0.0214 on the same group.
- **One reading stands outside the control:** `class2_B` on refs 0, -0.068 [-0.112, -0.029], 3 better and 20 worse.
  This is the ordinary table's would-be B lists, where the answer sits in tier A with its own counts; it is a
  required promotion group but not a term of the expected board. Its cause was not examined.

## What it means for the gap

The brief reports that the public lineage went from 0.358 to 0.456 when it added this prior. As extra columns on top
of our champion the same counts add nothing measurable: the conservative reading (`regrouped_resampled`) is +0.003, the optimistic one (`regrouped_kept`) +0.001,
and the test-like board delta is -0.007 with an interval of about ±0.02. Step 1 gives a reason that does not depend
on a fit: among the 300 candidates of a test-like would-be B list, substance count barely singles out the answer.
As re-ranker columns these counts do not close any of the board gap. Whether they help where the public pipeline uses
them, to order PubChem candidates before a re-ranker sees them, was not tested here.

## Limits

- **Library deposits.** The dev answers are library molecules, and spectral libraries deposit substance records in
  PubChem. The dataset counts distinct substance records from every depositor and cannot separate them, so the
  ordinary and kept readings are flattered. They are null even so. The +0.070 of step 1 on molecules with other
  reference spectra, against +0.008 on those without, is consistent with this confound but does not prove it.
- **The donor** comes from the list's 300 rows, not from the 5 ppm window.
- **A screen, not the champion's procedure:** one final refit without the five-fold cross-validation, one fit per
  arm, one random-column control.
- **Small subsets:** 51 and 78 molecules on refs 0; their intervals are wide.
- **Dates.** The substance counts (September 2026) are a year newer than the PubMed counts (August 2025), and neither
  was matched to the date of our pool.
- **Not checked:** the public pipeline's later additions (depositor classes, natural-product membership, LOTUS
  reference counts, synonym counts); substance counts as a retrieval-stage prior, before the first 300, which is a
  different question from re-ranker columns; the cause of the `class2_B` refs-0 drop.

## Recommendation

Drop as re-ranker columns: no headline group moves beyond the control, and one required group falls. Do not follow
up with tuned variants of the same counts. Revisit only with a source that separates depositors (so library deposits
can be removed), or if a documentation prior is wanted at the retrieval stage.
