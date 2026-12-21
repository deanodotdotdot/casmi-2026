# pc-evidence: does the query's evidence strength let the trees weigh the prior? (7 November 2026)

**Question.** On spectra with under 25 peaks the public 0.482 notebook comes closest to P (results/public_compare/).
The trees have per-candidate fragment columns but nothing describing the query itself. Do query-level
evidence-strength columns, constant within a list, let them trust the documentation prior less when the spectrum
says little, and raise the refs-0 readings?

**Method.** Seven columns per list from the molecule's stored query spectra ([blocks.py](../../../rankers/pc_evidence/blocks.py),
counts in [blocks_summary.json](blocks_summary.json)): peaks per spectrum (mean, min, max, total over spectra), top-5
intensity share, Shannon entropy (natural log) and the intensity share below `precursor_mz − 1.5` (means over
spectra). No NaN arose (every molecule has spectra; no empty spectrum). The columns read only the query spectra and the
tables' key columns, never `is_answer`, `tier_b` or documentation; they are not documentation columns, so the
resampled tables' donor rule does not apply. One quick-screen fit (`rankers/quickscreen.py fit`, seed 0, the base arm's
720 rounds, 8 threads) and one read against the shared base arm; the few-peak split by
[split.py](../../../rankers/pc_evidence/split.py) (`npeaks` from results/public_compare/per_molecule.csv; bootstrap
over molecules, 2,000 resamples, seed 0). Candidate decision recorded before the read: [candidate.md](candidate.md).

**Readings** ([screen.md](screen.md), [screen.json](screen.json), [fit.json](fit.json); candidate − base; the random
column control `build/quickscreen/null_random_r720` beside it)

| | candidate | random-column control |
|---|---|---|
| gain share of the new columns | 0.0023 | 0.0010 |
| expected board delta (p2B 0.2) | −0.0011 [−0.0053, +0.0028] | +0.0024 [−0.0011, +0.0062] |
| test-like board delta | −0.0038 [−0.0158, +0.0078] | +0.0029 [−0.0074, +0.0136] |
| class1_refs (485) | +0.0041 [−0.0027, +0.0110] | +0.0035 |
| class2_A (379) | −0.0031 [−0.0137, +0.0076] | +0.0050 |
| class2_B (230) | −0.0066 [−0.0215, +0.0094] | +0.0124 |
| regrouped kept / resampled (230) | −0.0087 [−0.0236, +0.0053] / −0.0020 [−0.0172, +0.0118] | +0.0003 / +0.0025 |
| class2_A refs 0 (51) | −0.0097 [−0.0503, +0.0304] | +0.0040 |
| class2_B refs 0 (78) | −0.0304 [−0.0594, −0.0052] | +0.0151 |
| regrouped kept / resampled refs 0 (78) | −0.0106 [−0.0280, +0.0023] / −0.0124 [−0.0336, +0.0030] | +0.0083 / +0.0057 |

Noise floor (results/gap/bag/README.md): the seed alone moves a dev group by up to 0.017, a refs-0 subset by up to
0.032, the expected board delta by 0.0013 and the test-like board delta by 0.003. Both board deltas sit inside the
control's intervals: **a null**. The one interval excluding zero (class2_B refs 0, −0.030) is within the refs-0 seed
floor (0.032).

**The few-peak split** ([split.md](split.md), [split.json](split.json); 5 class-1 molecules outside the 609 left out)

| group | npeaks < 25 | the rest | few − rest |
|---|---|---|---|
| class1_refs | +0.0015 [−0.0097, +0.0146] (158) | +0.0055 [−0.0013, +0.0137] (322) | −0.0039 [−0.0188, +0.0108] |
| class2_A | −0.0054 [−0.0277, +0.0174] (119) | −0.0021 [−0.0134, +0.0088] (260) | −0.0033 [−0.0292, +0.0224] |
| class2_B | +0.0050 [−0.0197, +0.0309] (84) | −0.0132 [−0.0328, +0.0063] (146) | +0.0182 [−0.0129, +0.0501] |
| regrouped kept | −0.0002 [−0.0206, +0.0217] (84) | −0.0136 [−0.0321, +0.0031] (146) | +0.0134 [−0.0139, +0.0428] |
| regrouped resampled | +0.0076 [−0.0154, +0.0343] (84) | −0.0075 [−0.0257, +0.0108] (146) | +0.0151 [−0.0140, +0.0473] |

The B-side groups lean the hypothesised way (few-peak lists slightly better than the rest), but every few − rest
interval contains zero, and on the few-peak refs-0 molecules (22 class2_A, 23 B-side) the readings are flat or
negative (class2_A −0.053 [−0.121, −0.000], 4 worse, 0 better).

**What it means.** The trees barely use the columns (0.23 % of the gain, about twice a random column's) and the
board deltas are null. Query-level evidence strength, as constant-per-list columns at the recipe's depth, does not
let the trees reweigh the prior: the evidence-poor lists are not rescued, so the few-peak gap to the public notebook
is not a missing "how much does the spectrum say" signal the trees could pick up this way.

**Limits.** One seed, the quick screen (not the champion's full procedure); the few-peak split is post hoc on the
public comparison's `npeaks` (which differs from our per-spectrum peak count on some molecules: Spearman 0.97 with
`q_peaks_mean`); no control split for the random column (its per-molecule result is not kept). The columns were
offered as plain features, not as interactions with the documentation columns.

**Recommendation.** Drop. Revisit only if a model form makes the interaction explicit (e.g. a gated or
per-evidence-bin prior weight) rather than leaving it to the trees to find.
