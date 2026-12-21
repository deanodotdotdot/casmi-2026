# Gap anatomy: where the champion loses on test-like dev molecules (6 November 2026)

**Question.** On the GLACIER-clean dev molecules without other public reference spectra (`refs == "0"`), where does
the champion (`merge_rerank_combined3_regroup_top300_poolstruct`) lose its reciprocal rank, and which evidence would
have fixed it? A diagnosis: nothing fitted, no new features.

**Method.** `rankers/gap_anatomy/anatomy.py` scores the champion's three tier-1 tables (class-2 condition) with
`labtools.evaluate.score_frame`, checks the ranks against the champion's recorded per-molecule ranks, and decomposes
the loss. Every number below is in [anatomy.json](anatomy.json) (MRR@25; intervals are 95% bootstraps over molecules,
2,000 resamples, seed 0). The rank check passed on all 379 + 230 + 230 molecules (`rank_check`).

Populations: T-A = would-be A, refs 0 (ordinary table); T-B = would-be B, refs 0 (regrouped tables, counts kept /
resampled); the same groups with refs ≥ 1 as comparison.

## 1. Loss decomposition (molecules; MRR lost)

| population | n | champion MRR | not in the 300 | in 300, rank > 25 | rank 2 to 25 | rank 1 |
|---|---:|---|---|---|---|---|
| T-A | 51 | 0.642 [0.529, 0.756] | 5; 0.098 [0.020, 0.196] | 2; 0.039 [0, 0.098] | 16; 0.221 [0.128, 0.317] | 28 |
| A, refs ≥ 1 | 328 | 0.879 [0.849, 0.908] | 4; 0.012 [0, 0.024] | 1; 0.003 [0, 0.009] | 51; 0.106 [0.080, 0.134] | 272 |
| T-B kept | 78 | 0.404 [0.312, 0.497] | 25; 0.321 [0.218, 0.423] | 2; 0.026 [0, 0.064] | 28; 0.250 [0.177, 0.328] | 23 |
| T-B resampled | 78 | 0.382 [0.291, 0.472] | 26; 0.333 [0.231, 0.449] | 3; 0.038 [0, 0.090] | 27; 0.246 [0.172, 0.327] | 22 |
| B, refs ≥ 1, kept | 152 | 0.668 [0.604, 0.730] | 8; 0.053 [0.020, 0.092] | 8; 0.053 [0.020, 0.092] | 53; 0.227 [0.175, 0.282] | 83 |
| B, refs ≥ 1, resampled | 152 | 0.645 [0.583, 0.708] | 9; 0.059 [0.026, 0.099] | 9; 0.059 [0.026, 0.099] | 56; 0.237 [0.186, 0.289] | 78 |

## 2. Who beats the answer (answer in the 300, rank ≥ 2)

The leader is a same-formula isomer in 16 of 18 (T-A), 28 of 30 (T-B, both tables), 49 of 52 and 52 of 61 (refs ≥ 1,
A and B kept). Its tier: T-A 17 of 18 tier A; T-B 15 tier B and 15 tier A (kept), 16 and 14 (resampled).

Share of these molecules where the answer is better / equal / worse than the leader (NaN counts as worst):

| feature | T-A (18) | T-B kept (30) | T-B resampled (30) |
|---|---|---|---|
| `pop` | 0.39 / 0.22 / 0.39 | 0.20 / 0.50 / 0.30 | 0.00 / 0.67 / 0.33 |
| `pop_pmid` | 0.28 / 0.33 / 0.39 | 0.23 / 0.50 / 0.27 | 0.00 / 0.70 / 0.30 |
| `pop_patent` | 0.39 / 0.28 / 0.33 | 0.00 / 0.80 / 0.20 | 0.00 / 0.83 / 0.17 |
| `n_taxa` | 0.17 / 0.50 / 0.33 | 0.00 / 0.80 / 0.20 | 0.00 / 0.80 / 0.20 |
| `ranker_z` | 0.28 / 0 / 0.72 | 0.17 / 0 / 0.83 | 0.17 / 0 / 0.83 |
| `glacier_cos` | 0.28 / 0.06 / 0.67 | 0.20 / 0 / 0.80 | 0.20 / 0 / 0.80 |
| `frag2_weighted` | 0.17 / 0.44 / 0.39 | 0.17 / 0.63 / 0.20 | 0.17 / 0.63 / 0.20 |
| `analogue_ap` | 0.28 / 0.11 / 0.61 | 0.37 / 0.03 / 0.60 | 0.33 / 0.03 / 0.63 |
| `poolstruct_np` (higher taken as better) | 0.67 / 0 / 0.33 | 0.43 / 0 / 0.57 | 0.47 / 0 / 0.53 |
| `mass_error_ppm` (lower is better) | 0.17 / 0.44 / 0.39 | 0.13 / 0.47 / 0.40 | 0.13 / 0.43 / 0.43 |

The answer has no GLACIER score (`glacier_cos` NaN) in 11% (T-A), 23% and 27% (T-B) of these molecules.

MRR at stake if one kind of competitor above the answer were removed (`competitors_above_answer`; the kinds overlap,
so the stakes do not add):

| removed | T-A | T-B kept | T-B resampled |
|---|---|---|---|
| same-formula isomers | +0.204 [0.119, 0.298] | +0.237 [0.165, 0.312] | +0.222 [0.154, 0.295] |
| of which tier-A isomers | +0.137 [0.069, 0.216] | +0.053 [0.023, 0.089] | +0.037 [0.013, 0.064] |
| of which tier-B isomers | +0.010 [0.001, 0.021] | +0.114 [0.064, 0.169] | +0.117 [0.068, 0.170] |
| other formulas | +0.031 [0.002, 0.075] | +0.006 [0, 0.016] | +0.006 [0, 0.017] |

## 3. Single-feature orders within the champion's 300 (ties by S4's position, NaN last)

| order | T-A | A, refs ≥ 1 | T-B kept | T-B resampled | B, refs ≥ 1, kept |
|---|---:|---:|---:|---:|---:|
| champion | 0.642 | 0.879 | 0.404 | 0.382 | 0.668 |
| S4 `position` | 0.550 | 0.766 | 0.149 | 0.133 | 0.149 |
| `ranker_z` | 0.484 | 0.659 | 0.159 | 0.159 | 0.149 |
| `pop` | 0.421 | 0.599 | 0.081 | 0.034 | 0.079 |
| `pop_patent` | 0.437 | 0.591 | 0.103 | 0.093 | 0.109 |
| `pop_pmid` | 0.345 | 0.515 | 0.110 | 0.038 | 0.119 |
| `n_taxa` | 0.312 | 0.460 | 0.112 | 0.106 | 0.117 |
| `glacier_cos` | 0.355 | 0.534 | 0.269 | 0.260 | 0.595 |
| `frag2_weighted` | 0.171 | 0.261 | 0.115 | 0.112 | 0.439 |
| `analogue_ap` | 0.306 | 0.308 | 0.370 | 0.357 | 0.375 |
| `poolstruct_np` | 0.039 | 0.094 | 0.036 | 0.035 | 0.084 |
| `mass_error_ppm` | 0.138 | 0.116 | 0.014 | 0.013 | 0.056 |

Intervals are in the record (half-widths up to 0.12 on T-A and 0.09 on T-B). Readings: on T-B `analogue_ap` alone
(0.370 [0.286, 0.464]) is close to the whole champion (0.404); the documentation counts carry nothing for tier-B
answers (0.03 to 0.11); GLACIER and frag2 alone are far weaker on refs-0 B molecules than on refs ≥ 1 ones (0.269
against 0.595, 0.115 against 0.439), more than the absent answers explain. On T-A the order S4 already makes (0.550)
is the strongest single source; S4, the ranker, the documentation counts, GLACIER and frag2 are all lower than on
refs ≥ 1 (the analogue score is not).

## 4. First stage

S4 recall of the answer at positions 25 / 100 / 300: T-A 0.863 / 0.882 / 0.902; A refs ≥ 1 0.966 / 0.982 / 0.988;
T-B kept 0.423 / 0.590 / 0.679; T-B resampled 0.410 / 0.564 / 0.667; B refs ≥ 1 kept 0.638 / 0.855 / 0.947. A retrieved
T-B answer's S4 position has median 9, upper quartile 50 (kept).

Why T-B answers are not in the 300 (`absent_answers`, from `build/merge/features_t1_AB.parquet`):

- **Outside the mass window: 17 of 78** (MRR lost 0.218 [0.128, 0.321]). The molecule's `answer_in_window` is False
  and the table has no answer row. 15 of the 17 have one query spectrum and 15 are [M+H]+ only.
- **Inside the window, beyond S4's first 300: 8** (kept; 0.103 [0.038, 0.180]) or 9 (resampled; 0.115 [0.051, 0.192]):
  the answer's ranker rank in its window is 271 to 4,200, in tier-B windows of 429 to 26,732 candidates.
- T-A's 5 absent answers are all outside the mass window. With refs ≥ 1 none of B's 8 absent answers and 3 of A's 4 are.

`answer_in_window` is False for 9 of 51 (T-A) and 20 of 78 (T-B) molecules against 8 of 328 and 0 of 152 with
refs ≥ 1; 4 and 3 of them are still retrieved through the wider tier-A and fill windows. Retrieved answers with a
mass error over 5 ppm: T-A 8.7%, T-B 5.7%, refs ≥ 1 1.5% (A) and 0% (B).

Answers in the 300 without a GLACIER score (GLACIER scores S4's first 100 positions): T-B 7 (kept; their MRR 0.19,
MRR lost 0.073 [0.025, 0.127]) and 8 (resampled; 0.091 [0.037, 0.156]); T-A 3 (0.036).

## 5. Conclusion: the three largest causes

**T-B** (MRR lost 0.596 kept, 0.618 resampled):

1. **The first stage, 0.32 to 0.33.** Two thirds of it (0.218) is answers outside the 5 ppm mass window, one third
   (0.10 to 0.12) answers S4 ranks beyond 300 in large tier-B windows. Evidence that addresses it: precursor-mass
   handling for the first part (window width or recalibration), a stronger first-stage order or a deeper scope for
   the second. No re-ranking feature or prior can touch it. If absent answers scored as retrieved ones do, the stake
   is 0.19 (`absent_stake_at_retrieved_mean`).
2. **Same-formula isomers above the answer, 0.22 to 0.24**, half of it tier-B isomers (0.11 to 0.12). The ranker,
   GLACIER and the analogue score prefer the leader in 60 to 83% of cases and the documentation counts are equal (mostly both zero) in 50 to
   83%, so nothing in the table separates them. Evidence: documentation that exists for tier-B (PubChem-only)
   structures, or a better isomer-level spectral score.
3. **Answers deep in S4's order without GLACIER evidence, 0.07 to 0.09** (overlaps cause 2); tier-A isomers
   outranking the tier-B answer are 0.04 to 0.05. Evidence: GLACIER beyond position 100 on tier-B lists.

**T-A** (MRR lost 0.358):

1. **Same-formula isomers above the answer, 0.204**, mostly tier A (0.137). The ranker, GLACIER and the analogue
   score favour the leader in 61 to 72%; our documentation counts are split (answer better 39%, worse 39%). Evidence: a documentation prior
   that separates documented isomers better than PubMed and patent counts, or isomer-level spectral evidence.
2. **Answers outside the mass window, 0.098** (5 of 51; 0.070 if they scored as retrieved ones do).
3. **Other-formula competitors, 0.031**, and two answers in the 300 below rank 25 (0.039). Small.

With the board shares of the brief (p2A 0.28, p2B 0.16) the stakes are: isomers 0.28 × 0.204 + 0.16 × 0.237 = 0.095;
first stage 0.28 × 0.098 + 0.16 × 0.321 = 0.079 (upper bounds: every affected answer at rank 1).

## Limits

- Small groups: 51 and 78 molecules; the "who beats the answer" shares rest on 18 and 30. Read the intervals.
- **The tables cannot tell** how far outside the window an absent answer lies, nor whether the cause is the query's
  precursor mass, its adduct label or the annotation: the features table has no row for it, and the brief allows no
  answer masses. They also cannot tell whether the hidden test's spectra share this problem. If they do not, about
  0.22 of T-B's and 0.10 of T-A's loss is specific to these dev records, and the refs-0 subset then understates us.
- The tables cannot tell whether the public pipeline's richer `pop` would favour the answers over their isomers; they
  show only that our counts do not.
- The removal counterfactuals are bounds, not achievable gains, and overlap. `poolstruct_np`'s direction is a choice.

## Recommendation

Follow up; nothing here is a model change to adopt.

1. Measure the mass-window misses first (one script with the answers' masses on these 29 refs-0 dev molecules: the
   miss in ppm, and tier-B window recall and size at 10 and 20 ppm). It is the largest single item on T-B and decides
   whether the refs-0 subset is a fair picture of the test.
2. The documentation prior matters for T-A's isomers (0.204 at stake); for T-B it helps only if it carries signal for
   PubChem-only structures, where ours is silent.
3. GLACIER on tier-B lists beyond position 100 is a small, cheap third item.
