# pc-votes: do the molecule's spectra agree on the candidate? (7 November 2026)

**Question.** The public notebook ties us on molecules with several spectra and trails elsewhere. The trees see only
`ranker_max`, `ranker_min` and `ranker_wmean` of the per-spectrum cosines. Do columns that say whether the spectra
*agree* on a candidate add to the trees on molecules with several spectra, at no cost on single-spectrum molecules?

**Answer: no (a null).** Both board deltas are slightly negative, inside the random-column control and the noise
floor. No spectrum-count split shows the gain the hypothesis predicts. Drop.

## Method

- **The candidate.** Four columns per row (`rankers/pc_votes/votes.py`, the brief's fixed design). They come from the
  raw per-spectrum cosine between each usable query spectrum (`predict.merge.molecule_query`'s rule) and the
  candidate's structure embedding.
  - Tier-A candidates use the precomputed `pool_A_embeddings`. Every other key goes from fingerprint to structure
    tower to float16, as `MergeRanker.tier_b` does: 470,196 structures, 0 failures, about 2 minutes (`embed.json`).
    The tier-A-only fallback was not needed.
  - A candidate's rank within its list is 1 + the number of rows with a strictly larger cosine, so it does not depend
    on row order.
  - The columns: `vote_top1` (share of spectra that rank the candidate first), `vote_top5` (share that rank it in
    their first five), `vote_rank_med` (median rank), `vote_spread` ((max − min rank) / list size).
- **Data hygiene.** No column reads `is_answer` (asserted; it is never loaded). These are not documentation columns,
  so the resampled tables' donor rule does not apply: a retiered answer's cosine is its own, as `ranker_max` is.
  The tier-1 blocks hold only the GLACIER-clean dev molecules, minus the final slice.
- **Check against the tables.** 97.9 to 99.7 % of rows match the tables' `ranker_max` and `ranker_min` within 1e-5,
  and the spectrum counts match on every row (`columns.json`). The mismatches cluster in a few lists:
  - tier 1: 14 of 3,238 lists differ entirely and 78 partly;
  - tier 2: 20 of 3,495 entirely and 135 partly (`diagnose.json`).

  The tables were probably built from slightly different query or fingerprint inputs. Not diagnosed further; the
  columns are what today's inputs give.
- **Screen.** `rankers/quickscreen.py fit/read` against the shared base arm: 720 rounds, seed 0, 8 threads in both
  arms. Bootstrap: 2,000 molecule resamples, seed 0. Subgroups: `rankers/pc_votes/subgroups.py`. Spectrum counts
  and [M+Na]+ come from the tier-1 query file, which agrees with `results/public_compare/per_molecule.csv` on all
  609 shared molecules.

## Readings (`record.json`; `screen.md`, `subgroups.md`)

The trees use the columns: their gain share is 0.0120, against 0.0010 for the random column. By column:
`vote_rank_med` 0.0060, `vote_top5` 0.0036, `vote_spread` 0.0016, `vote_top1` 0.0008.

| group | n | candidate − base [95 %] | random column (null_random_r720) |
|---|---|---|---|
| class1_refs | 485 | +0.0014 [−0.0051, +0.0075] | +0.0035 [−0.0022, +0.0101] |
| class2_A | 379 | −0.0061 [−0.0158, +0.0034] | +0.0050 [−0.0036, +0.0151] |
| class2_B | 230 | +0.0063 [−0.0120, +0.0254] | +0.0124 [−0.0035, +0.0283] |
| regrouped_kept | 230 | −0.0046 [−0.0205, +0.0108] | +0.0003 [−0.0118, +0.0124] |
| regrouped_resampled | 230 | −0.0038 [−0.0193, +0.0110] | +0.0025 [−0.0066, +0.0126] |
| class2_A refs 0 | 51 | −0.0261 [−0.0733, +0.0121] | +0.0040 [−0.0310, +0.0410] |
| class2_B refs 0 | 78 | +0.0028 [−0.0305, +0.0368] | +0.0151 [−0.0141, +0.0490] |
| regrouped_kept refs 0 | 78 | +0.0037 [−0.0228, +0.0332] | +0.0083 [−0.0051, +0.0275] |
| regrouped_resampled refs 0 | 78 | +0.0052 [−0.0201, +0.0344] | +0.0057 [−0.0006, +0.0144] |
| **expected board delta** (p2B 0) | | **−0.0014 [−0.0042, +0.0016]** | +0.0021 [−0.0007, +0.0052] |
| expected board delta (p2B 0.2) | | −0.0023 [−0.0063, +0.0020] | +0.0024 [−0.0011, +0.0062] |
| **test-like board delta** | | **−0.0063 [−0.0201, +0.0061]** | +0.0029 [−0.0074, +0.0136] |

A second control, with rounds selected per arm (null_random, 363 rounds; not the same procedure), reads +0.0036
expected board delta at p2B 0 and −0.0002 test-like. The seed noise floor (`results/gap/bag/README.md`) is 0.017 per
group, 0.032 per refs-0 subset, 0.0013 for the expected board delta and 0.003 for the test-like one. Every group
interval spans zero, and every group lies inside its floor. Both board deltas' intervals contain the control's
deltas. A null by the brief's rule.

**By number of spectra and adduct.** The board delta is 0.19 × class1_refs + 0.28 × class2_A + 0.16 × the mean of
the two regrouped tables, within each split.

| split | candidate | random column |
|---|---|---|
| 1 spectrum | −0.0045 [−0.0124, +0.0035] | +0.0001 [−0.0066, +0.0071] |
| 2–3 spectra | −0.0001 [−0.0061, +0.0054] | +0.0055 [+0.0003, +0.0104] |
| 4+ spectra | −0.0028 [−0.0082, +0.0021] | −0.0005 [−0.0039, +0.0037] |
| with [M+Na]+ | +0.0014 [−0.0025, +0.0058] | +0.0007 [−0.0029, +0.0046] |
| without [M+Na]+ | −0.0038 [−0.0087, +0.0008] | +0.0029 [−0.0011, +0.0070] |

The hypothesis predicts gains on the 4+ and 2–3 splits with nothing lost at 1. The reading shows the opposite of a
gain at 4+, and the per-group cells there (class2_B +0.014, class2_A −0.010, n 62 and 102) are well inside the 0.017
floor. The [M+Na]+ split is the only one leaning positive, and it sits inside the control's own spread. Per-group
cells are in `subgroups.md`.

## Limits

- This is a quick screen (one fit per arm, no cross-validated rounds), not the champion's procedure. A random column
  moves a group by about 0.01 here.
- The dev answers are library molecules. Agreement columns are not documentation, so they are not flattered by that.
- The split cells are small (62 to 322 molecules per group) and post hoc.
- Tier-1 molecules average 2.6 usable spectra and tier-2 molecules 6.2 (`columns.json`). The trees train on lists
  with far more spectra than the dev reads, so the columns' scales differ between fitting and reading. This may
  be part of why they buy nothing.
- The 2 % of rows whose cosines differ from the tables' `ranker_max`/`ranker_min` were not traced.

## Recommendation

Drop. Per-spectrum agreement, as these four columns state it, adds nothing beyond `ranker_max`, `ranker_min` and
`ranker_wmean` on the dev set, including on molecules with several spectra. The gap on multi-spectrum molecules lies
elsewhere: the public notebook's edge is on same-formula isomers (`results/public_compare/`), and spectrum agreement
does not separate isomers the ranker itself confuses.
