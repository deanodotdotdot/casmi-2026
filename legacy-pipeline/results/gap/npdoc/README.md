# gap-npdoc: do the documentation columns read differently on the Enveda natural-product slice? (6 November 2026)

**Question.** Read over all dev molecules with GLACIER-free arms, do the COCONUT columns and the substance-count
columns help on the Enveda natural-product slice (`np`, 171 dev molecules) while they do not on the gnps slice?

**Answer.** No, for both.
- **COCONUT columns:** negative on both slices and *worse* on the natural-product slice: class 1 -0.081 against
  -0.017, class 2 would-be A -0.074 against -0.041. The dev verdict is not the opposite of the natural-product one; it
  understated it.
- **Substance-count columns:** nothing distinguishable from zero on either slice, and the two slices do not differ
  (class 2 would-be A: np +0.016, gnps +0.002, difference +0.014 [-0.011, +0.040]).

**Recommendation: drop both.** Neither arm is worth a board probe (below).

## Method

- Three fits with `rankers/quickscreen.py fit --rounds 720 --threads 8 --drop` (the seven `glacier_*` columns):
  `base_ng` (85 columns), `coco_ng` (+ the ten COCONUT columns, 4.0 % of the trees' gain), `sid_ng` (+ the nine
  substance-count columns, 6.0 %). Tier-2 blocks: the two experiments' own files (sha256 in each `*_fit.json`).
- Tier-1 blocks rebuilt for every kept dev molecule by `rankers/gap_npdoc/build.py`, which calls the two builders'
  functions unchanged (`rankers/gap_coconut/build.py`, `rankers/gap_sid/build.py`). On the GLACIER-clean molecules the
  rebuilt blocks are bit-identical to the experiments' own (`blocks.json`: 940,665 + 64,996 + 64,996 rows per arm).
  Resampled table: each of the 209 retiered answers takes the raw values of one donor,
  `rankers.regroup.donor(molecule_id, keys)` over the list's tier-B non-answer rows. **The donor is drawn from the
  list's rows** (the tables' own donor came from the whole 5 ppm window and is not recorded).
- Two reads, `read --base base_ng --keep-ids build/gap_npdoc/dev_all_nofinal.txt --tag all`. **Decision:** the kept
  set is `dev_all.txt` minus the final slice's ids (2,146 of 2,634 molecules), not `dev_all.txt` itself, because
  `dev_all.txt` names the 488 final-slice molecules and the read wants a block row for every row of the kept
  molecules; building those would have loaded final-slice rows. The suite removes the final slice either way, so the
  molecules scored are the same. Every table is read through a parquet filter on the kept ids.
- Contrast between slices (`rankers/gap_npdoc/collect.py`): mean paired difference on `np` minus that on `gnps`, each
  slice's molecules resampled independently, 2,000 resamples, seed 0.

Every number is in [record.json](record.json) (groups, slices, contrasts, the control), [blocks.json](blocks.json),
[membership.json](membership.json) or the copied screens (`*_screen_all.{json,md}`, `*_fit.json`).

## Readings (candidate minus `base_ng`, all dev molecules, final slice excluded)

| group | n | base | COCONUT columns | substance-count columns |
|---|---|---|---|---|
| class1_refs | 1011 | 0.8847 | -0.0291 [-0.0389, -0.0194] | -0.0068 [-0.0149, +0.0013] |
| class2_A | 894 | 0.8316 | -0.0490 [-0.0619, -0.0366] | +0.0039 [-0.0069, +0.0140] |
| class2_B | 242 | 0.7185 | -0.0419 [-0.0625, -0.0206] | -0.0471 [-0.0760, -0.0214] |
| regrouped_kept | 242 | 0.5173 | +0.0211 [+0.0034, +0.0408] | +0.0115 [-0.0078, +0.0306] |
| regrouped_resampled | 242 | 0.4912 | +0.0191 [+0.0037, +0.0361] | -0.0018 [-0.0219, +0.0165] |
| class2_A, refs 0 | 52 | 0.6156 | -0.0037 [-0.0383, +0.0296] | +0.0235 [-0.0393, +0.0867] |
| expected board (p2B 0 to 0.3) | | | -0.0192 to -0.0132 | -0.0002 to +0.0013 |
| test-like board | | | -0.0029 [-0.0142, +0.0073] | +0.0044 [-0.0142, +0.0228] |

Per slice (better / worse molecules in brackets):

| group, slice | n | base | COCONUT columns | substance-count columns |
|---|---|---|---|---|
| class1_refs, np | 171 | 0.8775 | -0.0813 [-0.1163, -0.0469] (5 / 40) | -0.0009 [-0.0256, +0.0234] (12 / 15) |
| class1_refs, gnps | 823 | 0.8868 | -0.0168 [-0.0265, -0.0074] (37 / 64) | -0.0074 [-0.0160, +0.0006] (44 / 52) |
| class1_refs, **np - gnps** | | | **-0.0645 [-0.1001, -0.0291]** | +0.0064 [-0.0205, +0.0329] |
| class2_A, np | 171 | 0.8781 | -0.0742 [-0.1068, -0.0440] (7 / 36) | +0.0162 [-0.0046, +0.0387] (15 / 10) |
| class2_A, gnps | 706 | 0.8197 | -0.0411 [-0.0557, -0.0276] (47 / 108) | +0.0022 [-0.0102, +0.0135] (67 / 56) |
| class2_A, **np - gnps** | | | **-0.0331 [-0.0676, +0.0025]** | +0.0140 [-0.0107, +0.0398] |

The `tb` slice (17 molecules) is in the record and not interpreted. class2_B and the two regrouped groups hold gnps
molecules only (242 of 242).

**The noise** (the manager's control, `null_random_r720_screen.md`: one random column at 720 rounds, with GLACIER's
columns, on the GLACIER-clean molecules): class1_refs +0.0035 [-0.0022, +0.0101] (n 485), class2_A +0.0050
[-0.0036, +0.0151] (n 379), class2_B +0.0124 [-0.0035, +0.0283] (n 230). A refit alone moves a group of a few hundred
molecules by up to about 0.01, so the bootstrap intervals above understate the noise.

- COCONUT: the sign is the same on both slices (negative). The natural-product slice's losses (-0.07 to -0.08) and
  the class-1 difference between slices (-0.065) are several times the noise; the class-2 difference (-0.033) is not
  clearly outside it. The hypothesis needed a positive sign on `np`; it is ruled out.
- Substance counts: on `np` class 1 is flat and class 2 would-be A is +0.016 with an interval that includes zero; the
  differences between slices (+0.006, +0.014) are inside the noise. No natural-product-specific effect is shown.

## Why COCONUT loses on the slice built for it (a reading, not a test)

`membership.json` (class-2 lists of would-be-A molecules, each row its own values, no fit): 0.953 of the `np` answers
are in COCONUT by the join (gnps 0.539), but so are 0.140 of their rival rows, a median of 22 rivals per list (gnps
0.080, median 10). The answer is strictly the list's best-documented structure by `coco_doc` in 0.568 of the `np`
lists; by our `pop` it already is in 0.633 (by `pop_public` in 0.657). So on natural-product lists membership does
not single out the answer, COCONUT's own documentation orders the list no better than the counts the trees already
have, and the base already reads 0.878: the columns mostly have room to displace a first-ranked answer with a
better-documented natural-product isomer (class 1: 5 molecules better, 40 worse).

## Limits

- The natural-product examples are popular, heavily referenced molecules (all 171 have other reference spectra and
  are would-be A; base 0.878 in both conditions, which read the same 171 molecules, so the two `np` rows are not
  independent). The hidden test's class 2 has no public spectra. Nothing here reads undocumented natural products.
- Would-be-B and regrouped groups hold no natural-product molecule, so the tier-B side of the test is not read by slice.
- The arms are GLACIER-free (85 base columns): sizes are not the champion's. The noise control is not GLACIER-free
  and was read on other molecules; no GLACIER-free random column was fitted (one question, one candidate).
- Not followed up: the COCONUT arm's positive regrouped readings (+0.021, +0.019; with GLACIER's columns
  [gap-coconut](../coconut/README.md) read -0.011 and -0.004 there, at 428 rounds), and the substance arm's class2_B loss (-0.047; refs 0: -0.088
  [-0.139, -0.039], n 78). Both are gnps-only groups and outside this question.
- The substance-count read's first launch failed before Python started (shell variables lost in a background
  subshell); it was relaunched with the same arguments. Nothing was overwritten.

## Recommendation

**Drop both, the COCONUT columns for good.** For COCONUT the board is not needed as an arbiter: the organisers' own
natural-product examples, the best case for the columns (0.95 of answers are members), read worst. For the
substance counts the most favourable reading is +0.016 on class 2 would-be A; at the board's class-2-A share of 0.28
that is about +0.005, six times below the board's 0.03 noise floor, so a probe could not confirm or refute it, and
171 molecules offline cannot either.

Sources: COCONUT CSV `data/coconut/coconut_csv-10-2026.csv` (CC0 1.0, sha256 `ad4b1744…4b46a`); substance arrays, the
Kaggle dataset `prvsiyan/pubchem-popularity-counts` (CC0-1.0, https://www.kaggle.com/datasets/prvsiyan/pubchem-popularity-counts),
re-verified against its `PROVENANCE.json` (`blocks.json`, `sid.sources`). No downloads in this experiment.
