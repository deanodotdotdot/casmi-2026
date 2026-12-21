# The merge on tier A plus B windows (29 October 2026)

The tier-B evaluation that `docs/merges/merge_tierb_experiments.md` asks for: the first round's feature table rebuilt on
windows over the whole pool (tier A plus B: a median of 1,700 candidates at 5 ppm on tier 1 and 3,202 on tier 2,
against 31 and 55 in tier A), the 346 benchmark molecules that would be tier B on the hidden test re-tiered, and the
rules of the first round read again, so that the choice between tier A, tier A plus B and a two-stage variant rests on
numbers. Everything ran on
this laptop's CPU; nothing ran on Modal, Kaggle or a devbox, no merge method was built, and nothing was pushed.

```
.venv/bin/python -I benchmark/merge_features_ab.py --ppm 5          # the 5 ppm build (both tiers), then:
.venv/bin/python -I benchmark/merge_features_ab.py --ppm 10         # the 10 ppm build (also writes the 3 and 5 ppm tables and compares them with the 5 ppm build's)
.venv/bin/python -I benchmark/merge_features_ab.py --feasibility    # T7
.venv/bin/python -I benchmark/merge_tierb.py                        # T1 to T6, the checks, results/merge/tierb/experiments.json
.venv/bin/python -I benchmark/merge_tierb.py --tables               # the tables below, from the two JSON files
```

Every number on this page comes from `results/merge/tierb/experiments.json` or `results/merge/tierb/features_counts.json`;
the tables are printed from them by `benchmark/merge_tierb.py --tables`. The tables themselves are under `build/merge/`
(gitignored): `pool_AB_windows_t{1,2}.parquet` (the window union), `windows_t{1,2}_AB.parquet` (every window row),
`features_t{1,2}_AB{,_3ppm,_10ppm}.parquet` and `spectrum_scores_t{1,2}_AB.parquet`. MRR@25 is computed from the
tables' `is_answer` (the scorer's rule), intervals are `benchmark.scorer.bootstrap_ci` and paired differences
`benchmark.scorer.paired_difference` (1,000 resamples, seed 0). The spreads to beat: 0.004 (tier 2), 0.011 (tier 1),
0.056 (np slice).

**The readings.** *A*: the first round's tier-A table; on tier 1 under class 2 the accepted answers of the 346
would-be-B molecules are removed from their windows, so those molecules score 0. *AB*: the windows over tiers A and B;
those answers stay, as tier-B rows. Under the class-1 conditions nothing is re-tiered. Tier-1 class-2 numbers are read
on the 1,278 would-be-A molecules (the crowding cost, paired), the 346 would-be-B ones (the coverage gain, from 0) and
all 2,634; tier 2 is all would-be A. The share curve: the class-2 score at a tier-B share s of the hidden test's class 2
is (1 − s) · MRR(would-be A) + s · MRR(would-be B); tier A is 0 on the second term.

## What the evaluation says

- **On AB windows the ranker alone falls below the library-first anchor on tier 1.** Class 2 over all 2,634 tier-1
  molecules: 0.233 [0.221, 0.246] on AB against the anchor's 0.372 (and 0.436 on A re-tiered). On the would-be-A
  molecules the ranker drops from 0.587 to 0.218 (−0.370 [−0.392, −0.353], paired), on tier 2 from 0.533 to 0.297
  (−0.236 [−0.247, −0.225]); the 346 would-be-B molecules gain 0.281 [0.241, 0.318] from 0 (they scored 0.687 when
  they were tier-A rows in the first round). The `max` and S1-weighted combinations change none of this (T1).
- **Plain AB overtakes tier A only when most of the test's class 2 is tier B.** The breakeven share of the ranker
  alone is 0.569 [0.534, 0.604] on tier 1 (0.457 on tier 2 with tier 1's would-be-B reading); with the merge (R1 at
  each pool's own tier-2 cutoff, class 1 included) it is 0.637 [0.600, 0.678] at 20/40/40 and 0.680 [0.638, 0.726] at
  the even mix on tier 1 (0.464 and 0.470 on tier 2). AB also costs class 1 in the merge: −0.079 [−0.093, −0.064] for
  R1 at 20/40/40, because every class-1 molecule without a promoted hit relies on the crowded window (T2, T3).
- **The ranker's score does not keep its meaning in an AB window** (T6): the top candidate of an AB
  window is a tier-B structure in 0.558 of tier-2 windows and 0.750 of the would-be-A tier-1 windows, the margin halves
  (tier-2 median 0.021 to 0.010), and at the same top score hit@1 falls from 0.395–0.465 to 0.090–0.234 (tier 2,
  deciles 2 to 10). So a gate on the tier-A top score cannot select the windows where tier B helps (T4 (b)), and a cap
  of tier-B slots only interpolates between A and AB (T4 (d)).
- **A tier prior is almost free and buys half of AB's gain.** Multiplying the tier-B candidates' scores by g = 0.6
  before the sort (T4 (c)) costs −0.002 [−0.003, −0.001] on the would-be-A molecules and −0.002 [−0.003, −0.001] on
  tier 2, and scores 0.149 on the 346 (AB: 0.281); its breakeven against tier A is 0.011 on both tiers. g = 0.5 costs
  −0.001 for 0.110; g = 0.7 costs −0.012 [−0.017, −0.008] for 0.189. The best order of the whole family at each share
  (tier 1, class 2): tier A at s = 0, g 0.6 at 0.1, g 0.7 at 0.25 and 0.5, g 0.8 at 0.75, AB at 1.
- **Inside the merge the prior keeps the tier-A cutoff and costs class 1 a little** (T4b, an addition): with R1 at
  20/40/40 the window order with g = 0.6 chooses the same cutoff as tier A (0.94), costs class 1 −0.009 [−0.012,
  −0.007], the would-be-A class 2 −0.002 and tier 2's class 2 −0.002, and its mix overtakes tier A's from a share of
  0.042 [0.031, 0.055] on tier 1 (0.020 on tier 2); under the even mix 0.066 [0.050, 0.089] (0.021). R1_mean behaves
  the same (0.035 and 0.057 on tier 1).
- **The ladder on AB**: the cutoffs fall (R1 0.94 to 0.84 at 20/40/40, 0.89 to 0.78 at even; R1_mean 0.7 to 0.6 and
  0.63 to 0.55): with a weaker window the library hit is worth promoting earlier. R1_mean beats R1 by more than the
  spread on A under both settings (+0.012 and +0.013) and on AB at 20/40/40 (+0.013 [+0.010, +0.015]), where it is
  selected; at the even mix AB selects R1 (R1_mean +0.007 [+0.004, +0.010]). No other rule beats R1 by more than the
  spread on either pool (T3).
- **The window** (T5): on AB 3 ppm loses (−0.021 [−0.028, −0.014] on the would-be-A molecules, −0.031 [−0.052, −0.013]
  on the would-be-B ones) and 10 ppm costs a little (−0.004 [−0.008, −0.001] and −0.016 [−0.027, −0.005]; tier 2 +0.002
  [−0.002, +0.005]) while finding 334 of the 346 answers instead of 323; on A, 10 ppm gains +0.009 [+0.005, +0.013] on
  tier 2, as in the first round.
- **Kaggle** (T7): the tier-B path for 400 tier-1 molecules took 50.7 s on this laptop with 4 processes (32.4 s of
  fingerprints, 12.3 s of encoder, 5.4 s of reading, 0.6 s of cosines), and needs the pool's four columns,
  2,169,074,744 bytes.

## The build

`benchmark/merge_features_ab.py` (a sibling of the first round's builder rather than a flag on it: every stage but the
library's differs). Per tier: the union of the 10 ppm windows around the consensus masses (the median neutral mass, as
in the first round) is read once through `pool/windows.py` and cached; every narrower window is drawn from it with the
same searchsorted arithmetic. The tier-B rows of the build's windows are fingerprinted with
`ranker.structures.FingerprintSet.compute` in chunks of 1,000,000 on 12 processes into
`build/ranker/fingerprints/pool_B_t{tier}.parquet` (`pool_A.parquet` is not grown); one pass over the molecules in mass
order embeds them with `ranker.embed.embed_structures` on the CPU (rounded to float16 like the precomputed tier-A file)
and computes each molecule's per-spectrum cosines at once, so no tier-B embedding is stored. Tier-A candidates keep the
precomputed `final30` file, and the query embeddings are the first round's (`build/merge/query_embeddings_t{tier}.npy`).
The library side (hits, cosines, visibility) is the first round's table: the pool does not change it.

The tables hold, per molecule, the window rows that can reach the first 25 of any rule the experiments read, not the
whole window: the rows ranked within 25; the deeper rows with fewer than 25 never-demotable rows ranked between 26 and
them (for R5d, whose window probability is one value beyond rank 25); every library hit; every accepted answer. The
scorer's rule (`is_answer`) is run on those rows and on the first 25 rows of every other order an experiment reads (26
for the tier-A-only and tier-B-only orders, in case the re-tiering moves one more row; the three combinations; 3, 5 and
10 ppm); the coverage by the answer's pool key is counted on every row. R5's window
calibration adds the dropped rows back to its "> 25" bin. The claim is checked against the whole windows below.

### Counts

| tier | molecules | spectra | union of the 10 ppm windows (rows read) | build ppm | window rows | tier-B fingerprints computed by this build | tier-B rows without a fingerprint | tier-A rows without an embedding | rows scored | per-spectrum rows (5 ppm) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2,634 | 6,913 | 11,264,080 | 10 | 14,088,567 | 4,127,710 | 1,177 | 0 | 296,649 | 25,050,551 |
| 2 | 3,172 | 19,614 | 15,345,984 | 10 | 21,085,452 | 4,903,135 | 2,145 | 0 | 343,145 | 85,908,815 |

| tier, table | rows (5 conditions) | window rows | kept window rows | window size median / p90 / mean | empty windows | answer in window: key / scorer |
|---|---|---|---|---|---|---|
| t1 AB 3ppm | 911,167 | 5,891,661 | 150,591 | 936 / 5639 / 2236.8 | 12 | 1,874 / 1,875 |
| t1 AB 5ppm | 926,791 | 8,665,074 | 163,842 | 1700 / 8353 / 3289.7 | 1 | 2,284 / 2,285 |
| t1 AB 10ppm | 930,018 | 14,088,567 | 180,109 | 3406 / 13027.6 / 5348.7 | 0 | 2,461 / 2,463 |
| t2 AB 3ppm | 1,149,849 | 9,804,804 | 189,430 | 1924.5 / 7280.9 / 3091 | 3 | 2,844 / 2,846 |
| t2 AB 5ppm | 1,157,705 | 13,822,322 | 204,557 | 3202 / 9774.9 / 4357.6 | 1 | 2,950 / 2,952 |
| t2 AB 10ppm | 1,160,604 | 21,085,452 | 225,883 | 5745.5 / 13520.5 / 6647.4 | 0 | 3,077 / 3,079 |

### Sanity checks

| check | reading | rule | pass |
|---|---|---|---|
| tier-B path on 2,000 tier-A keys against their precomputed vectors | max abs difference 3.05e-05; identical 0.9995; min cosine 1.000000 | within float16 precision (max abs difference <= 1e-3) | yes |
| t1 would-be tiers against results/merge/estimate.json | 3 1,010, A 1,278, B 346 | equal | yes |
| t2 would-be tiers against results/merge/estimate.json | A 3,172 | equal | yes |
| t1 tier-A rows of the 5 ppm AB windows against the first round's windows | 155,864 of 155,864 matched (0 / 0 unmatched); ranker_mean max abs difference 4.2e-07; rank among tier A differs for 0 | same rows; ranker_mean within float16 precision (5e-4) | yes |
| t1 answer in the window, would-be-A molecules | first round 1,196; A 1,196; AB 1,196 (by the scorer: A 1,196, AB 1,197) | by the answer's pool key: A and AB equal the first round on every would-be-A molecule | yes |
| t1 window size at 5 ppm (AB) | median 1700, p90 8353, mean 3289.7 | near 1,900 (results/pool/README.md: 1908.5 at the tier-1 answers' masses) | see text |
| t1 ranker alone on the tier-A rows of the AB windows (no re-tiering) | 0.5262 against 0.5262 (0 molecules differ) | within 0.002 | yes |
| t1 AB 3ppm table: the 5 ppm build against the 10 ppm build | rows 911,167 / 911,167 (0 / 0 unmatched); ranker_mean max abs difference 1.7e-06; ranks differ 10, answers differ 0 | same rows, scores within 5e-4 | yes |
| t1 AB 5ppm table: the 5 ppm build against the 10 ppm build | rows 926,791 / 926,791 (0 / 0 unmatched); ranker_mean max abs difference 1.7e-06; ranks differ 10, answers differ 0 | same rows, scores within 5e-4 | yes |
| t2 tier-A rows of the 5 ppm AB windows against the first round's windows | 302,752 of 302,752 matched (0 / 0 unmatched); ranker_mean max abs difference 4.8e-07; rank among tier A differs for 0 | same rows; ranker_mean within float16 precision (5e-4) | yes |
| t2 answer in the window, would-be-A molecules | first round 2,950; A 2,950; AB 2,950 (by the scorer: A 2,950, AB 2,952) | by the answer's pool key: A and AB equal the first round on every would-be-A molecule | yes |
| t2 window size at 5 ppm (AB) | median 3202, p90 9774.9, mean 4357.6 | near 1,900 (results/pool/README.md: 1908.5 at the tier-1 answers' masses) | see text |
| t2 ranker alone on the tier-A rows of the AB windows (no re-tiering) | 0.5334 against 0.5334 (0 molecules differ) | within 0.002 | yes |
| t2 AB 3ppm table: the 5 ppm build against the 10 ppm build | rows 1,149,849 / 1,149,849 (0 / 0 unmatched); ranker_mean max abs difference 1.7e-06; ranks differ 0, answers differ 0 | same rows, scores within 5e-4 | yes |
| t2 AB 5ppm table: the 5 ppm build against the 10 ppm build | rows 1,157,705 / 1,157,705 (0 / 0 unmatched); ranker_mean max abs difference 1.7e-06; ranks differ 0, answers differ 0 | same rows, scores within 5e-4 | yes |
| the kept rows against the whole windows (21 rule readings on t1 class2, t1 class1, t2 class2) | at most 0 molecules differ; R5's window fit max abs difference 0.0e+00 | identical | yes |
| the reader at the tier-1 answers' exact masses (5 ppm) against results/pool/coverage.json | AB median / p90 / max 1908.5 / 8503.2 / 43,807; tier A 38.5 / 168 / 686 | equal | yes |
| the re-tiering on tier 1, class 2 | A: 0 would-be-B answer rows in the window (323 rows removed); AB: 325 rows for 323 molecules, 325 labelled tier B | none in A; all in AB as tier B | yes |

Every check passes (the window size is a reading, not a test). Three need a word:

- **The window size** at 5 ppm has a median of 1,700 on tier 1 rather than the page's "near 1,900": the pool's
  record (1,908.5) was taken at the answers' exact masses, the tables use the consensus masses of the query spectra. At
  the answers' exact masses the reader reproduces the pool's record exactly (the reader row). Tier 2's windows are
  larger (median 3,202; 13,822,322 window rows at 5 ppm, against the page's expectation of a union of about 6 million).
- **The would-be-A coverage check failed in the 5 ppm build's record** (`t{1,2}_build_5ppm` in the counts file): the
  first round's table has no row for 21 tier-1 and 4 tier-2 molecules (an empty window and no hit) and the check read
  their missing value as covered. The coverage itself was equal; the check was fixed before the 10 ppm build, whose
  record is the one above.
- **The scorer finds one more answer than the key** among the would-be-A molecules on tier 1 (two on tier 2): a tier-B
  row the scorer accepts under another pool key (the scorer's key is that of the canonical tautomer, so two PubChem
  keys can share it), in a window that does not hold the answer's own row. No would-be-B molecule has an accepted
  tier-A row other than its own (`would_be_B_with_other_accepted_tier_A_rows` is 0 on both tiers), so the re-tiering
  removes exactly one row per molecule.

## The experiments

### T0: coverage

The answer in the window by the answer's pool key (by the scorer's rule where it differs); A is re-tiered (the would-be-B answers are not in tier A).

| tier, group | n | A 3ppm | A 5ppm | A 10ppm | AB 3ppm | AB 5ppm | AB 10ppm | window size A median / p90 at 5 ppm | AB median / p90 at 5 ppm |
|---|---|---|---|---|---|---|---|---|---|
| t1 all | 2,634 | 1,604 | 1,961 | 2,127 (2,128) | 1,874 (1,875) | 2,284 (2,285) | 2,461 (2,463) | 31 / 159.7 | 1700 / 8353 |
| t1 would-be A | 1,278 | 1,010 | 1,196 | 1,240 (1,241) | 1,010 (1,011) | 1,196 (1,197) | 1,240 (1,242) | 49 / 189.3 | 3120 / 10580.3 |
| t1 would-be B | 346 | 0 | 0 | 0 | 270 | 323 | 334 | 26 / 150.5 | 2838 / 7963.5 |
| t1 would-be 3 | 1,010 | 594 | 765 | 887 | 594 | 765 | 887 | 20 / 92 | 557 / 4010.7 |
| t1 gnps | 2,365 | 1,369 | 1,700 | 1,860 (1,861) | 1,639 (1,640) | 2,023 (2,024) | 2,194 (2,196) | 28 / 150.6 | 1541 / 8011 |
| t1 np slice | 245 | 213 | 238 | 243 | 213 | 238 | 243 | 73 / 200 | 3256 / 9602.8 |
| t1 tb | 24 | 22 | 23 | 24 | 22 | 23 | 24 | 119 / 209.9 | 5270 / 14505.8 |
| t2 all | 3,172 | 2,844 | 2,950 | 3,077 | 2,844 (2,846) | 2,950 (2,952) | 3,077 (3,079) | 55 / 229 | 3202 / 9774.9 |

Tier B adds no coverage for the would-be-A molecules (the answer is a tier-A row, in both windows or in neither) and
puts 323 of the 346 would-be-B answers in their 5 ppm windows (334 at 10 ppm). The would-be-3 molecules keep their
answers in both readings (they are library molecules, tier A here; on the hidden test they would be class 3).

### T1: the ranker alone, A against AB (5 ppm, whole windows)

| combine | tier, group | n | A | AB | AB − A (paired) |
|---|---|---|---|---|---|
| mean | t1 would-be A | 1,278 | 0.587 [0.567, 0.609] | 0.218 [0.200, 0.234] | -0.370 [-0.392, -0.353] |
| mean | t1 would-be B | 346 | 0.000 [0.000, 0.000] | 0.281 [0.241, 0.318] | +0.281 [+0.241, +0.318] |
| mean | t1 all | 2,634 | 0.436 [0.420, 0.453] | 0.233 [0.221, 0.246] | -0.203 [-0.216, -0.188] |
| mean | t1 would-be 3 | 1,010 | 0.394 [0.370, 0.418] | 0.237 [0.215, 0.259] | -0.157 [-0.172, -0.141] |
| mean | t1 np | 245 | 0.516 [0.468, 0.565] | 0.270 [0.229, 0.312] | -0.246 [-0.285, -0.210] |
| mean | t1 linked | 1,193 | 0.589 [0.563, 0.612] | 0.214 [0.196, 0.231] | -0.375 [-0.396, -0.355] |
| mean | t1 gnps | 2,365 | 0.428 [0.412, 0.446] | 0.230 [0.216, 0.244] | -0.198 [-0.214, -0.182] |
| mean | t1 tb | 24 | 0.409 [0.259, 0.576] | 0.169 [0.072, 0.302] | -0.240 [-0.387, -0.121] |
| mean | t2 all | 3,172 | 0.533 [0.520, 0.549] | 0.297 [0.285, 0.310] | -0.236 [-0.247, -0.225] |
| max | t1 would-be A | 1,278 | 0.573 [0.553, 0.595] | 0.208 [0.190, 0.225] | -0.365 [-0.385, -0.347] |
| max | t1 would-be B | 346 | 0.000 [0.000, 0.000] | 0.294 [0.257, 0.333] | +0.294 [+0.257, +0.333] |
| max | t1 all | 2,634 | 0.430 [0.414, 0.447] | 0.230 [0.218, 0.243] | -0.200 [-0.214, -0.185] |
| max | t1 would-be 3 | 1,010 | 0.397 [0.373, 0.421] | 0.236 [0.214, 0.258] | -0.161 [-0.177, -0.145] |
| max | t1 np | 245 | 0.513 [0.461, 0.565] | 0.274 [0.230, 0.319] | -0.239 [-0.280, -0.199] |
| max | t1 linked | 1,193 | 0.576 [0.551, 0.598] | 0.206 [0.188, 0.223] | -0.369 [-0.389, -0.348] |
| max | t1 gnps | 2,365 | 0.422 [0.406, 0.441] | 0.226 [0.212, 0.241] | -0.196 [-0.212, -0.180] |
| max | t1 tb | 24 | 0.405 [0.265, 0.556] | 0.190 [0.077, 0.330] | -0.215 [-0.319, -0.127] |
| max | t2 all | 3,172 | 0.511 [0.498, 0.526] | 0.255 [0.243, 0.267] | -0.257 [-0.268, -0.245] |
| s1 | t1 would-be A | 1,278 | 0.597 [0.577, 0.621] | 0.228 [0.210, 0.245] | -0.369 [-0.391, -0.352] |
| s1 | t1 would-be B | 346 | 0.000 [0.000, 0.000] | 0.304 [0.266, 0.340] | +0.304 [+0.266, +0.340] |
| s1 | t1 all | 2,634 | 0.441 [0.425, 0.458] | 0.241 [0.229, 0.255] | -0.200 [-0.213, -0.186] |
| s1 | t1 would-be 3 | 1,010 | 0.395 [0.370, 0.419] | 0.237 [0.215, 0.259] | -0.158 [-0.174, -0.143] |
| s1 | t1 np | 245 | 0.528 [0.481, 0.581] | 0.277 [0.235, 0.319] | -0.251 [-0.295, -0.213] |
| s1 | t1 linked | 1,193 | 0.599 [0.574, 0.623] | 0.225 [0.206, 0.244] | -0.374 [-0.394, -0.354] |
| s1 | t1 gnps | 2,365 | 0.432 [0.415, 0.451] | 0.238 [0.223, 0.252] | -0.194 [-0.210, -0.178] |
| s1 | t1 tb | 24 | 0.435 [0.282, 0.605] | 0.196 [0.083, 0.335] | -0.239 [-0.373, -0.127] |
| s1 | t2 all | 3,172 | 0.544 [0.531, 0.559] | 0.309 [0.297, 0.321] | -0.234 [-0.245, -0.224] |

The first round's tier-A table without the re-tiering (mean): would-be A 0.587, would-be B 0.687, all 0.526. The library-first anchor on tier 1 (results/ranker/final30.json, t1_class2_library_first): 0.372.

hit@1 and hit@25 (mean combine):

| tier, group | A hit@1 | AB hit@1 | A hit@25 | AB hit@25 |
|---|---|---|---|---|
| t1 would-be A | 0.462 | 0.118 | 0.884 | 0.575 |
| t1 would-be B | 0.000 | 0.168 | 0.000 | 0.616 |
| t1 all | 0.330 | 0.136 | 0.698 | 0.562 |
| t2 all | 0.405 | 0.185 | 0.861 | 0.664 |

The crowding cost is the same for the three combinations (−0.365 to −0.370 on the would-be-A molecules, −0.234 to
−0.257 on tier 2) and so is the gain (0.281 to 0.304). It is not a matter of a few lost answers: hit@25 falls from
0.884 to 0.575 on the would-be-A molecules, and hit@1 from 0.462 to 0.118.

### T2: the share curve

Class-2 MRR@25 at tier-B share s: (1 − s) · MRR(would-be A) + s · MRR(would-be B); tier A scores 0 on the would-be-B molecules. Tier 2 has no would-be-B molecule: its curve takes tier 1's would-be-B reading.

| combine | tier | pool | s 0 | s 0.1 | s 0.25 | s 0.5 | s 0.75 | s 1 | breakeven (AB overtakes A) |
|---|---|---|---|---|---|---|---|---|---|
| mean | t1 | A | 0.587 | 0.529 | 0.441 | 0.294 | 0.147 | 0.000 | |
| mean | t1 | AB | 0.218 | 0.224 | 0.233 | 0.249 | 0.265 | 0.281 | 0.569 [0.534, 0.604] |
| mean | t2 | A | 0.533 | 0.480 | 0.400 | 0.267 | 0.133 | 0.000 | |
| mean | t2 | AB | 0.297 | 0.296 | 0.293 | 0.289 | 0.285 | 0.281 | 0.457 |
| max | t1 | A | 0.573 | 0.516 | 0.430 | 0.287 | 0.143 | 0.000 | |
| max | t1 | AB | 0.208 | 0.217 | 0.230 | 0.251 | 0.273 | 0.294 | 0.554 [0.521, 0.591] |
| max | t2 | A | 0.511 | 0.460 | 0.384 | 0.256 | 0.128 | 0.000 | |
| max | t2 | AB | 0.255 | 0.259 | 0.265 | 0.275 | 0.284 | 0.294 | 0.466 |
| s1 | t1 | A | 0.597 | 0.537 | 0.448 | 0.298 | 0.149 | 0.000 | |
| s1 | t1 | AB | 0.228 | 0.235 | 0.247 | 0.266 | 0.285 | 0.304 | 0.549 [0.518, 0.583] |
| s1 | t2 | A | 0.544 | 0.489 | 0.408 | 0.272 | 0.136 | 0.000 | |
| s1 | t2 | AB | 0.309 | 0.309 | 0.308 | 0.306 | 0.305 | 0.304 | 0.436 |

The mixes, with the merge (R1 at each pool's cutoff chosen on tier 2) giving class 1 and class 2, class 3 at 0:

| setting (mix) | tier | pool | R1 cutoff | class 1 | s 0 | s 0.1 | s 0.25 | s 0.5 | s 0.75 | s 1 | breakeven |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 20/40/40 | t1 | A | c 0.94 | 0.549 | 0.343 | 0.319 | 0.284 | 0.226 | 0.168 | 0.110 | |
| 20/40/40 | t1 | AB | c 0.84 | 0.470 | 0.177 | 0.180 | 0.184 | 0.191 | 0.197 | 0.204 | 0.637 [0.600, 0.678] |
| 20/40/40 | t2 | A | c 0.94 | 0.842 | 0.370 | 0.350 | 0.319 | 0.269 | 0.219 | 0.168 | |
| 20/40/40 | t2 | AB | c 0.84 | 0.847 | 0.274 | 0.274 | 0.275 | 0.277 | 0.278 | 0.279 | 0.464 |
| even | t1 | A | c 0.89 | 0.593 | 0.389 | 0.370 | 0.342 | 0.294 | 0.246 | 0.198 | |
| even | t1 | AB | c 0.78 | 0.527 | 0.244 | 0.246 | 0.249 | 0.255 | 0.261 | 0.266 | 0.680 [0.638, 0.726] |
| even | t2 | A | c 0.89 | 0.865 | 0.450 | 0.434 | 0.409 | 0.369 | 0.329 | 0.288 | |
| even | t2 | AB | c 0.78 | 0.862 | 0.371 | 0.371 | 0.372 | 0.374 | 0.376 | 0.378 | 0.470 |

### T3: the ladder on AB next to the ladder on A


**20/40/40 setting** (points chosen on tier 2 by the 20/40/40 mix; tier-1 readings; class 2 on the three groups):

| pool | rule | chosen point | class1 | class1_k1 | class1_k3 | class1_k10 | class2 would-be A | class2 would-be B | class2 all | even | 50/30/20 | 20/40/40 | 60/40/0 | 20/40/40 interval | tier-2 20/40/40 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | R0 | - | 0.526 | 0.526 | 0.526 | 0.526 | 0.587 | 0.000 | 0.436 | 0.321 | 0.394 | 0.280 | 0.490 | [0.270, 0.289] | 0.320 |
| A | R1 | c 0.94 | 0.549 | 0.529 | 0.533 | 0.538 | 0.582 | 0.000 | 0.433 | 0.328 | 0.405 | 0.283 | 0.503 | [0.274, 0.293] | 0.370 |
| A | R1_mean | c 0.7 | 0.635 | 0.571 | 0.596 | 0.618 | 0.562 | 0.000 | 0.421 | 0.352 | 0.444 | 0.296 | 0.550 | [0.287, 0.305] | 0.372 |
| A | R2 | c 0.95, k window | 0.545 | 0.530 | 0.532 | 0.535 | 0.584 | 0.000 | 0.434 | 0.326 | 0.403 | 0.283 | 0.501 | [0.274, 0.292] | 0.363 |
| A | R5d | demote (0.7, 0.3) | 0.571 | 0.508 | 0.536 | 0.558 | 0.586 | 0.000 | 0.436 | 0.336 | 0.416 | 0.289 | 0.517 | [0.280, 0.298] | 0.351 |
| AB | R0 | - | 0.233 | 0.233 | 0.233 | 0.233 | 0.218 | 0.281 | 0.233 | 0.156 | 0.187 | 0.140 | 0.233 | [0.133, 0.148] | 0.178 |
| AB | R1 | c 0.84 | 0.470 | 0.321 | 0.374 | 0.426 | 0.208 | 0.275 | 0.228 | 0.233 | 0.303 | 0.185 | 0.373 | [0.178, 0.193] | 0.274 |
| AB | R1_mean | c 0.6 | 0.547 | 0.409 | 0.482 | 0.522 | 0.201 | 0.269 | 0.221 | 0.256 | 0.340 | 0.198 | 0.417 | [0.191, 0.206] | 0.278 |
| AB | R2 | c 0.85, k window | 0.449 | 0.311 | 0.359 | 0.407 | 0.209 | 0.279 | 0.229 | 0.226 | 0.293 | 0.181 | 0.361 | [0.174, 0.189] | 0.264 |
| AB | R5d | demote (0.7, 0.5) | 0.433 | 0.306 | 0.357 | 0.402 | 0.207 | 0.274 | 0.227 | 0.220 | 0.285 | 0.177 | 0.351 | [0.170, 0.185] | 0.261 |

AB − A for each rule at its own chosen point, paired (tier 1, and tier 2's class 2 and class 1):

| rule | t1 class1 | t1 class2 would-be A | t1 class2 would-be B | t1 20/40/40 | t2 class1 | t2 class2 |
|---|---|---|---|---|---|---|
| R0 | -0.293 [-0.306, -0.279] | -0.370 [-0.392, -0.353] | +0.281 [+0.241, +0.318] | -0.140 [-0.147, -0.132] | -0.236 [-0.247, -0.225] | -0.236 [-0.247, -0.225] |
| R1 | -0.079 [-0.093, -0.064] | -0.374 [-0.395, -0.356] | +0.275 [+0.235, +0.310] | -0.098 [-0.105, -0.090] | +0.005 [-0.004, +0.012] | -0.243 [-0.253, -0.232] |
| R1_mean | -0.088 [-0.098, -0.078] | -0.361 [-0.381, -0.344] | +0.269 [+0.230, +0.305] | -0.098 [-0.104, -0.091] | -0.003 [-0.009, +0.003] | -0.236 [-0.246, -0.226] |
| R2 | -0.096 [-0.110, -0.081] | -0.375 [-0.396, -0.357] | +0.279 [+0.240, +0.315] | -0.101 [-0.109, -0.094] | -0.003 [-0.013, +0.006] | -0.245 [-0.256, -0.234] |
| R5d | -0.138 [-0.149, -0.126] | -0.379 [-0.401, -0.360] | +0.274 [+0.236, +0.311] | -0.111 [-0.118, -0.104] | +0.073 [+0.064, +0.082] | -0.260 [-0.271, -0.249] |

**even setting** (points chosen on tier 2 by the even mix; tier-1 readings; class 2 on the three groups):

| pool | rule | chosen point | class1 | class1_k1 | class1_k3 | class1_k10 | class2 would-be A | class2 would-be B | class2 all | even | 50/30/20 | 20/40/40 | 60/40/0 | even interval | tier-2 even |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | R0 | - | 0.526 | 0.526 | 0.526 | 0.526 | 0.587 | 0.000 | 0.436 | 0.321 | 0.394 | 0.280 | 0.490 | [0.311, 0.331] | 0.356 |
| A | R1 | c 0.89 | 0.593 | 0.537 | 0.549 | 0.567 | 0.575 | 0.000 | 0.429 | 0.341 | 0.425 | 0.290 | 0.528 | [0.331, 0.352] | 0.450 |
| A | R1_mean | c 0.63 | 0.647 | 0.576 | 0.604 | 0.628 | 0.551 | 0.000 | 0.415 | 0.354 | 0.448 | 0.295 | 0.554 | [0.344, 0.364] | 0.455 |
| A | R2 | c 0.85, k window | 0.616 | 0.550 | 0.569 | 0.591 | 0.571 | 0.000 | 0.428 | 0.348 | 0.436 | 0.294 | 0.541 | [0.338, 0.358] | 0.439 |
| A | R5d | demote (0.7, 0.5) | 0.585 | 0.534 | 0.551 | 0.570 | 0.578 | 0.000 | 0.430 | 0.338 | 0.421 | 0.289 | 0.523 | [0.329, 0.349] | 0.423 |
| AB | R0 | - | 0.233 | 0.233 | 0.233 | 0.233 | 0.218 | 0.281 | 0.233 | 0.156 | 0.187 | 0.140 | 0.233 | [0.147, 0.164] | 0.198 |
| AB | R1 | c 0.78 | 0.527 | 0.369 | 0.435 | 0.494 | 0.204 | 0.271 | 0.225 | 0.251 | 0.331 | 0.196 | 0.406 | [0.242, 0.260] | 0.371 |
| AB | R1_mean | c 0.55 | 0.557 | 0.415 | 0.497 | 0.535 | 0.195 | 0.267 | 0.217 | 0.258 | 0.344 | 0.198 | 0.421 | [0.250, 0.267] | 0.376 |
| AB | R2 | c 0.8, k window | 0.504 | 0.351 | 0.416 | 0.471 | 0.205 | 0.279 | 0.227 | 0.244 | 0.320 | 0.192 | 0.393 | [0.235, 0.253] | 0.354 |
| AB | R5d | demote (0.3, 1) | 0.457 | 0.338 | 0.386 | 0.429 | 0.204 | 0.272 | 0.225 | 0.227 | 0.296 | 0.181 | 0.364 | [0.219, 0.236] | 0.351 |

AB − A for each rule at its own chosen point, paired (tier 1, and tier 2's class 2 and class 1):

| rule | t1 class1 | t1 class2 would-be A | t1 class2 would-be B | t1 even | t2 class1 | t2 class2 |
|---|---|---|---|---|---|---|
| R0 | -0.293 [-0.306, -0.279] | -0.370 [-0.392, -0.353] | +0.281 [+0.241, +0.318] | -0.165 [-0.174, -0.156] | -0.236 [-0.247, -0.225] | -0.236 [-0.247, -0.225] |
| R1 | -0.066 [-0.078, -0.054] | -0.371 [-0.392, -0.353] | +0.271 [+0.232, +0.307] | -0.090 [-0.097, -0.083] | -0.004 [-0.010, +0.002] | -0.234 [-0.245, -0.223] |
| R1_mean | -0.090 [-0.099, -0.080] | -0.356 [-0.376, -0.339] | +0.267 [+0.228, +0.301] | -0.096 [-0.102, -0.090] | -0.009 [-0.015, -0.004] | -0.230 [-0.241, -0.220] |
| R2 | -0.112 [-0.123, -0.100] | -0.366 [-0.386, -0.349] | +0.279 [+0.239, +0.315] | -0.104 [-0.112, -0.097] | -0.030 [-0.036, -0.024] | -0.223 [-0.234, -0.213] |
| R5d | -0.128 [-0.139, -0.116] | -0.374 [-0.396, -0.355] | +0.272 [+0.233, +0.308] | -0.111 [-0.118, -0.103] | +0.037 [+0.029, +0.045] | -0.251 [-0.262, -0.240] |

The selection rule on each pool (the simplest rule within the interval of the best at the mix, tier 1):

| pool | setting | best rule (value, interval) | within the interval | selected (point, value) | beats R1 by more than 0.011 | R0 − R1 | R1_mean − R1 | R2 − R1 | R5d − R1 |
|---|---|---|---|---|---|---|---|---|---|
| A | 20/40/40 | R1_mean (0.2956, [0.2868, 0.3050]) | R1_mean, R5d | R1_mean (c 0.7, 0.2956) | R1_mean | -0.004 [-0.005, -0.002] | +0.012 [+0.010, +0.015] | -0.000 [-0.001, +0.000] | +0.005 [+0.003, +0.008] |
| A | even | R1_mean (0.3540, [0.3443, 0.3645]) | R1_mean, R2 | R1_mean (c 0.63, 0.3540) | R1_mean | -0.020 [-0.023, -0.017] | +0.013 [+0.010, +0.017] | +0.007 [+0.005, +0.009] | -0.003 [-0.006, +0.000] |
| AB | 20/40/40 | R1_mean (0.1980, [0.1906, 0.2056]) | R1_mean | R1_mean (c 0.6, 0.1980) | R1_mean | -0.045 [-0.048, -0.042] | +0.013 [+0.010, +0.015] | -0.004 [-0.005, -0.003] | -0.008 [-0.010, -0.006] |
| AB | even | R1_mean (0.2580, [0.2498, 0.2668]) | R1, R1_mean | R1 (c 0.78, 0.2509) | none | -0.095 [-0.101, -0.090] | +0.007 [+0.004, +0.010] | -0.007 [-0.009, -0.005] | -0.024 [-0.027, -0.021] |

The R1 curve on both pools (tier 1 class 2 on the groups; the mixes over all molecules):

| c | pool | t1 class1 | t1 class1_k1 | t1 class2 would-be A | t1 class2 would-be B | t1 class2 | t1 20/40/40 | t1 even | t2 class1 | t2 class2 | t2 20/40/40 | t2 even |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.50 | A | 0.660 | 0.563 | 0.480 | 0.000 | 0.375 | 0.282 | 0.345 | 0.886 | 0.351 | 0.318 | 0.412 |
| 0.50 | AB | 0.574 | 0.420 | 0.175 | 0.253 | 0.204 | 0.196 | 0.259 | 0.872 | 0.200 | 0.255 | 0.357 |
| 0.55 | A | 0.662 | 0.568 | 0.500 | 0.000 | 0.387 | 0.287 | 0.350 | 0.886 | 0.371 | 0.326 | 0.419 |
| 0.55 | AB | 0.574 | 0.417 | 0.183 | 0.258 | 0.210 | 0.199 | 0.261 | 0.871 | 0.210 | 0.258 | 0.360 |
| 0.60 | A | 0.661 | 0.570 | 0.520 | 0.000 | 0.399 | 0.292 | 0.353 | 0.887 | 0.393 | 0.335 | 0.427 |
| 0.60 | AB | 0.570 | 0.412 | 0.190 | 0.261 | 0.215 | 0.200 | 0.262 | 0.871 | 0.222 | 0.263 | 0.364 |
| 0.65 | A | 0.660 | 0.572 | 0.532 | 0.000 | 0.406 | 0.294 | 0.355 | 0.887 | 0.410 | 0.341 | 0.432 |
| 0.65 | AB | 0.566 | 0.405 | 0.195 | 0.264 | 0.218 | 0.201 | 0.261 | 0.870 | 0.230 | 0.266 | 0.367 |
| 0.70 | A | 0.658 | 0.573 | 0.541 | 0.000 | 0.411 | 0.296 | 0.356 | 0.887 | 0.426 | 0.348 | 0.438 |
| 0.70 | AB | 0.558 | 0.396 | 0.198 | 0.266 | 0.221 | 0.200 | 0.260 | 0.868 | 0.238 | 0.269 | 0.369 |
| 0.75 | A | 0.651 | 0.570 | 0.551 | 0.000 | 0.417 | 0.297 | 0.356 | 0.884 | 0.440 | 0.353 | 0.442 |
| 0.75 | AB | 0.541 | 0.380 | 0.202 | 0.271 | 0.224 | 0.198 | 0.255 | 0.864 | 0.246 | 0.271 | 0.370 |
| 0.80 | A | 0.640 | 0.561 | 0.560 | 0.000 | 0.422 | 0.297 | 0.354 | 0.883 | 0.456 | 0.359 | 0.446 |
| 0.80 | AB | 0.511 | 0.351 | 0.205 | 0.273 | 0.226 | 0.193 | 0.246 | 0.858 | 0.253 | 0.273 | 0.370 |
| 0.85 | A | 0.620 | 0.548 | 0.569 | 0.000 | 0.426 | 0.294 | 0.349 | 0.875 | 0.472 | 0.364 | 0.449 |
| 0.85 | AB | 0.455 | 0.311 | 0.209 | 0.275 | 0.229 | 0.182 | 0.228 | 0.842 | 0.262 | 0.273 | 0.368 |
| 0.90 | A | 0.584 | 0.534 | 0.577 | 0.000 | 0.431 | 0.289 | 0.338 | 0.861 | 0.487 | 0.367 | 0.449 |
| 0.90 | AB | 0.371 | 0.268 | 0.212 | 0.275 | 0.230 | 0.166 | 0.200 | 0.815 | 0.270 | 0.271 | 0.362 |
| 0.95 | A | 0.544 | 0.529 | 0.584 | 0.000 | 0.434 | 0.282 | 0.326 | 0.831 | 0.508 | 0.369 | 0.446 |
| 0.95 | AB | 0.269 | 0.240 | 0.216 | 0.278 | 0.232 | 0.147 | 0.167 | 0.755 | 0.282 | 0.264 | 0.346 |

Does the cutoff move? Yes, down by about 0.1 for R1 and R1_mean under both settings: on AB tier 2 chooses to promote
more library hits, since the window behind them is weaker. Does any rule beat R1 by more than the spread on AB? R1_mean
at 20/40/40 (+0.013 [+0.010, +0.015]); at the even mix nothing (R1_mean +0.007 [+0.004, +0.010]). The A ladder is the
first round's grids on the re-tiered tables with R1 refined by 0.01 (its 20/40/40 cutoff becomes 0.94); with R1_mean as
a rung, the first round's selection rule picks R1_mean on A under both settings.

### T4: two-stage variants (the ranker alone, mean, 5 ppm)

Gate thresholds (b): the 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9 quantiles of the top tier-A ranker score (mean) of tier 2's molecules with a non-empty tier-A window: 0.4437, 0.5020, 0.5318, 0.5566, 0.5779, 0.5984, 0.6182, 0.6403, 0.6694.

| variant | t1 would-be A | t1 would-be B | t1 all | t2 all | t1 would-be A − A | t2 − A | t1 would-be A − AB | t1 would-be B − AB | t2 − AB | breakeven against A (t1) | against A (t2 with t1's B term) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A (re-tiered) | 0.587 | 0.000 | 0.436 | 0.533 | - | - | | | | | |
| AB | 0.218 | 0.281 | 0.233 | 0.297 | | | - | - | - | 0.569 | 0.457 |
| (a) A first | 0.587 | 0.028 | 0.440 | 0.533 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.370 [+0.353, +0.392] | -0.252 [-0.288, -0.217] | +0.236 [+0.225, +0.247] | 0 (always) | 0 (always) |
| (b) gate empty only | 0.587 | 0.028 | 0.440 | 0.533 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.370 [+0.353, +0.392] | -0.252 [-0.288, -0.217] | +0.236 [+0.225, +0.247] | 0 (always) | 0 (always) |
| (b) gate 0.44373 (q 0.1) | 0.512 | 0.153 | 0.399 | 0.506 | -0.076 [-0.090, -0.064] | -0.027 [-0.032, -0.022] | +0.294 [+0.276, +0.314] | -0.128 [-0.159, -0.097] | +0.209 [+0.199, +0.219] | 0.331 | 0.150 |
| (b) gate 0.50204 (q 0.2) | 0.436 | 0.193 | 0.354 | 0.464 | -0.151 [-0.169, -0.134] | -0.070 [-0.077, -0.062] | +0.219 [+0.203, +0.237] | -0.088 [-0.115, -0.063] | +0.167 [+0.157, +0.176] | 0.439 | 0.265 |
| (b) gate 0.53176 (q 0.3) | 0.389 | 0.208 | 0.324 | 0.434 | -0.199 [-0.218, -0.180] | -0.100 [-0.108, -0.091] | +0.171 [+0.157, +0.188] | -0.072 [-0.097, -0.050] | +0.136 [+0.128, +0.145] | 0.488 | 0.324 |
| (b) gate 0.55659 (q 0.4) | 0.360 | 0.224 | 0.309 | 0.407 | -0.227 [-0.247, -0.209] | -0.126 [-0.136, -0.117] | +0.142 [+0.129, +0.158] | -0.057 [-0.080, -0.036] | +0.110 [+0.102, +0.118] | 0.504 | 0.361 |
| (b) gate 0.57788 (q 0.5) | 0.336 | 0.226 | 0.293 | 0.383 | -0.252 [-0.272, -0.232] | -0.150 [-0.160, -0.140] | +0.118 [+0.105, +0.132] | -0.054 [-0.077, -0.034] | +0.086 [+0.079, +0.093] | 0.527 | 0.399 |
| (b) gate 0.5984 (q 0.6) | 0.303 | 0.238 | 0.273 | 0.366 | -0.285 [-0.306, -0.266] | -0.168 [-0.178, -0.157] | +0.085 [+0.074, +0.097] | -0.042 [-0.061, -0.025] | +0.069 [+0.062, +0.075] | 0.544 | 0.413 |
| (b) gate 0.61816 (q 0.7) | 0.278 | 0.248 | 0.261 | 0.345 | -0.309 [-0.330, -0.290] | -0.188 [-0.199, -0.178] | +0.061 [+0.051, +0.071] | -0.032 [-0.049, -0.017] | +0.048 [+0.042, +0.053] | 0.555 | 0.431 |
| (b) gate 0.64035 (q 0.8) | 0.255 | 0.263 | 0.251 | 0.329 | -0.332 [-0.353, -0.313] | -0.205 [-0.216, -0.195] | +0.038 [+0.031, +0.046] | -0.017 [-0.030, -0.006] | +0.031 [+0.027, +0.036] | 0.558 | 0.438 |
| (b) gate 0.66939 (q 0.9) | 0.237 | 0.268 | 0.242 | 0.312 | -0.350 [-0.371, -0.332] | -0.222 [-0.232, -0.211] | +0.020 [+0.015, +0.025] | -0.012 [-0.024, -0.003] | +0.014 [+0.011, +0.018] | 0.566 | 0.452 |
| (c) prior g 0.5 | 0.587 | 0.110 | 0.449 | 0.533 | -0.001 [-0.001, -0.000] | -0.001 [-0.001, -0.000] | +0.369 [+0.352, +0.391] | -0.171 [-0.203, -0.138] | +0.235 [+0.224, +0.246] | 0.005 | 0.006 |
| (c) prior g 0.6 | 0.586 | 0.149 | 0.451 | 0.532 | -0.002 [-0.003, -0.001] | -0.002 [-0.003, -0.001] | +0.368 [+0.351, +0.390] | -0.132 [-0.159, -0.107] | +0.234 [+0.223, +0.245] | 0.011 | 0.011 |
| (c) prior g 0.7 | 0.576 | 0.189 | 0.446 | 0.528 | -0.012 [-0.017, -0.008] | -0.006 [-0.008, -0.004] | +0.358 [+0.340, +0.379] | -0.092 [-0.117, -0.070] | +0.230 [+0.220, +0.242] | 0.059 | 0.029 |
| (c) prior g 0.8 | 0.531 | 0.227 | 0.421 | 0.513 | -0.056 [-0.066, -0.047] | -0.021 [-0.024, -0.017] | +0.314 [+0.297, +0.334] | -0.054 [-0.072, -0.039] | +0.215 [+0.205, +0.226] | 0.198 | 0.083 |
| (c) prior g 0.9 | 0.421 | 0.250 | 0.357 | 0.462 | -0.166 [-0.182, -0.152] | -0.071 [-0.078, -0.065] | +0.204 [+0.189, +0.219] | -0.030 [-0.044, -0.019] | +0.165 [+0.155, +0.174] | 0.399 | 0.222 |
| (c) prior g 1 | 0.218 | 0.281 | 0.233 | 0.297 | -0.370 [-0.392, -0.353] | -0.236 [-0.247, -0.225] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0.569 | 0.457 |
| (d) cap m 5 | 0.265 | 0.268 | 0.263 | 0.324 | -0.322 [-0.342, -0.306] | -0.209 [-0.219, -0.199] | +0.047 [+0.044, +0.051] | -0.013 [-0.017, -0.010] | +0.027 [+0.025, +0.028] | 0.546 | 0.438 |
| (d) cap m 10 | 0.241 | 0.276 | 0.248 | 0.310 | -0.346 [-0.367, -0.329] | -0.223 [-0.234, -0.212] | +0.024 [+0.022, +0.025] | -0.005 [-0.006, -0.003] | +0.013 [+0.012, +0.014] | 0.556 | 0.447 |
| (d) cap m 15 | 0.232 | 0.278 | 0.243 | 0.305 | -0.355 [-0.376, -0.338] | -0.228 [-0.239, -0.217] | +0.015 [+0.013, +0.016] | -0.003 [-0.004, -0.002] | +0.008 [+0.007, +0.008] | 0.561 | 0.451 |
| (d) cap m 25 | 0.218 | 0.281 | 0.233 | 0.297 | -0.370 [-0.392, -0.353] | -0.236 [-0.247, -0.225] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0.569 | 0.457 |

The best order at each share (tier 1, class 2; A, AB and every variant above):

| share | 0 | 0.1 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|---|
| best | A (0.587) | c 0.6 (0.542) | c 0.7 (0.479) | c 0.7 (0.382) | c 0.8 (0.303) | AB (0.281) |

(a) costs nothing and gains little (0.028 on the 346: only windows whose tier-A list is shorter than 25 get tier-B
candidates); (b) is (a) plus the whole window wherever the tier-A top score is below the threshold, and since that
score does not tell the tier-B windows apart (T6) every threshold pays almost the full crowding cost on the windows it
opens; (d) keeps tier B's best candidates at the top of the list, so even 5 slots cost −0.322; (c) is the only variant
that leaves the tier-A order where the ranker is confident. The best variant against tier A is (c) at g 0.6 (best at
s = 0.1, within 0.002 of A at s = 0); against plain AB it is better on the would-be-A molecules by +0.368 [+0.351,
+0.390] and on tier 2 by +0.234 [+0.223, +0.245], and worse on the 346 by −0.132 [−0.159, −0.107]. No variant is chosen
on tier 2: tier 2 has no would-be-B molecule, so it can only measure the cost.

### T4b (an addition): the window orders inside the merge

R1 and R1_mean with the window in each order, the cutoff chosen on tier 2 for each order; tier-1 readings, paired against the tier-A order; the mix's share curve against the tier-A order (tier 2 with tier 1's B term).


**20/40/40 setting, R1** (20/40/40 mix):

| order | cutoff | t1 class1 | t1 class1_k1 | t1 class2 would-be A | t1 class2 would-be B | t1 mix | t2 class1 | t2 class2 | t2 mix | class1 − A | would-be A − A | would-be B − A | t2 class2 − A | mix at s 0 / 0.1 / 0.25 / 0.5 (t1) | breakeven t1 | breakeven t2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | c 0.94 | 0.549 | 0.529 | 0.582 | 0.000 | 0.2832 | 0.842 | 0.503 | 0.3698 | - | - | - | - | 0.343 / 0.319 / 0.284 / 0.226 | - | - |
| AB | c 0.84 | 0.470 | 0.321 | 0.208 | 0.275 | 0.1853 | 0.847 | 0.261 | 0.2737 | -0.079 [-0.093, -0.064] | -0.374 [-0.395, -0.356] | +0.275 [+0.235, +0.310] | -0.243 [-0.253, -0.232] | 0.177 / 0.180 / 0.184 / 0.191 | 0.637 [0.600, 0.678] | 0.464 |
| (a) A first | c 0.94 | 0.544 | 0.527 | 0.582 | 0.028 | 0.2838 | 0.840 | 0.503 | 0.3694 | -0.004 [-0.007, -0.003] | +0.000 [+0.000, +0.000] | +0.028 [+0.021, +0.037] | +0.000 [+0.000, +0.000] | 0.342 / 0.320 / 0.286 / 0.231 | 0.080 [0.044, 0.127] | 0.037 |
| (c) prior g 0.5 | c 0.94 | 0.542 | 0.525 | 0.582 | 0.110 | 0.2869 | 0.840 | 0.503 | 0.3690 | -0.006 [-0.009, -0.004] | -0.001 [-0.001, -0.000] | +0.110 [+0.090, +0.135] | -0.001 [-0.001, -0.000] | 0.341 / 0.322 / 0.294 / 0.247 | 0.034 [0.023, 0.048] | 0.017 |
| (c) prior g 0.6 | c 0.94 | 0.540 | 0.522 | 0.581 | 0.148 | 0.2873 | 0.839 | 0.502 | 0.3686 | -0.009 [-0.012, -0.007] | -0.002 [-0.003, -0.001] | +0.148 [+0.122, +0.173] | -0.002 [-0.003, -0.001] | 0.340 / 0.323 / 0.297 / 0.254 | 0.042 [0.031, 0.055] | 0.020 |
| (c) prior g 0.7 | c 0.94 | 0.528 | 0.511 | 0.570 | 0.188 | 0.2829 | 0.838 | 0.498 | 0.3666 | -0.021 [-0.025, -0.017] | -0.012 [-0.017, -0.008] | +0.188 [+0.157, +0.217] | -0.006 [-0.007, -0.004] | 0.334 / 0.319 / 0.295 / 0.257 | 0.111 [0.088, 0.141] | 0.041 |
| (c) prior g 0.8 | c 0.94 | 0.494 | 0.473 | 0.526 | 0.225 | 0.2663 | 0.833 | 0.484 | 0.3600 | -0.055 [-0.061, -0.048] | -0.056 [-0.065, -0.047] | +0.225 [+0.192, +0.258] | -0.020 [-0.023, -0.017] | 0.309 / 0.297 / 0.279 / 0.249 | 0.296 [0.259, 0.346] | 0.099 |
| (c) prior g 0.9 | c 0.93 | 0.436 | 0.397 | 0.416 | 0.249 | 0.2288 | 0.825 | 0.431 | 0.3373 | -0.113 [-0.123, -0.102] | -0.166 [-0.182, -0.152] | +0.249 [+0.213, +0.283] | -0.073 [-0.080, -0.066] | 0.254 / 0.247 / 0.237 / 0.220 | 0.536 [0.493, 0.589] | 0.252 |

Best order at each share (tier-1 mix): s 0: A (0.343); s 0.1: c 0.6 (0.323); s 0.25: c 0.6 (0.297); s 0.5: c 0.7 (0.257); s 0.75: c 0.8 (0.219); s 1: AB (0.204).

**20/40/40 setting, R1_mean** (20/40/40 mix):

| order | cutoff | t1 class1 | t1 class1_k1 | t1 class2 would-be A | t1 class2 would-be B | t1 mix | t2 class1 | t2 class2 | t2 mix | class1 − A | would-be A − A | would-be B − A | t2 class2 − A | mix at s 0 / 0.1 / 0.25 / 0.5 (t1) | breakeven t1 | breakeven t2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | c 0.7 | 0.635 | 0.571 | 0.562 | 0.000 | 0.2956 | 0.860 | 0.501 | 0.3725 | - | - | - | - | 0.352 / 0.329 / 0.296 / 0.239 | - | - |
| AB | c 0.6 | 0.547 | 0.409 | 0.201 | 0.269 | 0.1980 | 0.857 | 0.266 | 0.2777 | -0.088 [-0.098, -0.078] | -0.361 [-0.381, -0.344] | +0.269 [+0.230, +0.305] | -0.236 [-0.246, -0.226] | 0.190 / 0.193 / 0.197 / 0.203 | 0.643 [0.607, 0.685] | 0.470 |
| (a) A first | c 0.7 | 0.632 | 0.569 | 0.562 | 0.028 | 0.2965 | 0.856 | 0.501 | 0.3717 | -0.003 [-0.005, -0.001] | +0.000 [+0.000, +0.000] | +0.028 [+0.021, +0.037] | +0.000 [+0.000, +0.000] | 0.351 / 0.330 / 0.298 / 0.244 | 0.051 [0.024, 0.089] | 0.071 |
| (c) prior g 0.5 | c 0.7 | 0.631 | 0.567 | 0.561 | 0.110 | 0.2998 | 0.856 | 0.500 | 0.3714 | -0.004 [-0.006, -0.003] | -0.001 [-0.001, -0.000] | +0.110 [+0.090, +0.135] | -0.001 [-0.001, -0.000] | 0.351 / 0.333 / 0.306 / 0.260 | 0.025 [0.016, 0.036] | 0.025 |
| (c) prior g 0.6 | c 0.7 | 0.628 | 0.564 | 0.560 | 0.148 | 0.3002 | 0.856 | 0.499 | 0.3710 | -0.007 [-0.009, -0.005] | -0.002 [-0.002, -0.001] | +0.148 [+0.122, +0.173] | -0.002 [-0.003, -0.001] | 0.350 / 0.333 / 0.308 / 0.267 | 0.035 [0.025, 0.046] | 0.025 |
| (c) prior g 0.7 | c 0.7 | 0.620 | 0.555 | 0.550 | 0.187 | 0.2965 | 0.855 | 0.495 | 0.3692 | -0.015 [-0.019, -0.012] | -0.012 [-0.016, -0.008] | +0.187 [+0.157, +0.216] | -0.006 [-0.007, -0.004] | 0.344 / 0.330 / 0.308 / 0.271 | 0.097 [0.075, 0.125] | 0.042 |
| (c) prior g 0.8 | c 0.7 | 0.603 | 0.529 | 0.507 | 0.224 | 0.2834 | 0.853 | 0.481 | 0.3631 | -0.032 [-0.037, -0.027] | -0.055 [-0.065, -0.046] | +0.224 [+0.189, +0.256] | -0.020 [-0.023, -0.017] | 0.323 / 0.312 / 0.295 / 0.267 | 0.256 [0.221, 0.301] | 0.096 |
| (c) prior g 0.9 | c 0.7 | 0.575 | 0.479 | 0.399 | 0.247 | 0.2526 | 0.846 | 0.432 | 0.3420 | -0.060 [-0.067, -0.054] | -0.163 [-0.179, -0.148] | +0.247 [+0.211, +0.282] | -0.069 [-0.075, -0.062] | 0.275 / 0.269 / 0.259 / 0.244 | 0.471 [0.432, 0.518] | 0.241 |

Best order at each share (tier-1 mix): s 0: A (0.352); s 0.1: c 0.6 (0.333); s 0.25: c 0.6 (0.308); s 0.5: c 0.7 (0.271); s 0.75: c 0.8 (0.238); s 1: AB (0.217).

The tier-A and AB orders reproduce T3's R1 at T3's points (20/40/40): yes.

**even setting, R1** (even mix):

| order | cutoff | t1 class1 | t1 class1_k1 | t1 class2 would-be A | t1 class2 would-be B | t1 mix | t2 class1 | t2 class2 | t2 mix | class1 − A | would-be A − A | would-be B − A | t2 class2 − A | mix at s 0 / 0.1 / 0.25 / 0.5 (t1) | breakeven t1 | breakeven t2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | c 0.89 | 0.593 | 0.537 | 0.575 | 0.000 | 0.3409 | 0.865 | 0.484 | 0.4499 | - | - | - | - | 0.389 / 0.370 / 0.342 / 0.294 | - | - |
| AB | c 0.78 | 0.527 | 0.369 | 0.204 | 0.271 | 0.2509 | 0.862 | 0.251 | 0.3707 | -0.066 [-0.078, -0.054] | -0.371 [-0.392, -0.353] | +0.271 [+0.232, +0.307] | -0.234 [-0.245, -0.223] | 0.244 / 0.246 / 0.249 / 0.255 | 0.681 [0.638, 0.726] | 0.470 |
| (a) A first | c 0.89 | 0.590 | 0.535 | 0.575 | 0.028 | 0.3409 | 0.864 | 0.484 | 0.4495 | -0.004 [-0.006, -0.002] | +0.000 [+0.000, +0.000] | +0.028 [+0.021, +0.037] | +0.000 [+0.000, +0.000] | 0.388 / 0.370 / 0.343 / 0.297 | 0.131 [0.067, 0.218] | 0.039 |
| (c) prior g 0.5 | c 0.89 | 0.588 | 0.533 | 0.574 | 0.110 | 0.3433 | 0.864 | 0.484 | 0.4492 | -0.006 [-0.008, -0.004] | -0.001 [-0.001, -0.000] | +0.110 [+0.090, +0.135] | -0.001 [-0.001, -0.000] | 0.387 / 0.372 / 0.349 / 0.310 | 0.055 [0.037, 0.080] | 0.018 |
| (c) prior g 0.6 | c 0.89 | 0.585 | 0.530 | 0.573 | 0.148 | 0.3431 | 0.864 | 0.483 | 0.4488 | -0.008 [-0.011, -0.006] | -0.002 [-0.003, -0.001] | +0.148 [+0.122, +0.173] | -0.002 [-0.003, -0.001] | 0.386 / 0.372 / 0.351 / 0.315 | 0.066 [0.050, 0.089] | 0.021 |
| (c) prior g 0.7 | c 0.89 | 0.575 | 0.519 | 0.563 | 0.187 | 0.3380 | 0.863 | 0.479 | 0.4471 | -0.018 [-0.022, -0.015] | -0.012 [-0.017, -0.008] | +0.187 [+0.156, +0.216] | -0.006 [-0.007, -0.004] | 0.379 / 0.367 / 0.348 / 0.317 | 0.152 [0.123, 0.190] | 0.044 |
| (c) prior g 0.8 | c 0.88 | 0.557 | 0.489 | 0.517 | 0.224 | 0.3236 | 0.863 | 0.461 | 0.4415 | -0.037 [-0.043, -0.030] | -0.057 [-0.067, -0.048] | +0.224 [+0.189, +0.257] | -0.023 [-0.026, -0.020] | 0.358 / 0.348 / 0.334 / 0.309 | 0.333 [0.290, 0.391] | 0.102 |
| (c) prior g 0.9 | c 0.84 | 0.546 | 0.440 | 0.403 | 0.247 | 0.2978 | 0.866 | 0.403 | 0.4229 | -0.047 [-0.058, -0.037] | -0.172 [-0.187, -0.157] | +0.247 [+0.211, +0.281] | -0.081 [-0.088, -0.074] | 0.316 / 0.311 / 0.303 / 0.290 | 0.523 [0.472, 0.577] | 0.247 |

Best order at each share (tier-1 mix): s 0: A (0.389); s 0.1: c 0.6 (0.372); s 0.25: c 0.6 (0.351); s 0.5: c 0.7 (0.317); s 0.75: c 0.7 (0.285); s 1: AB (0.266).

**even setting, R1_mean** (even mix):

| order | cutoff | t1 class1 | t1 class1_k1 | t1 class2 would-be A | t1 class2 would-be B | t1 mix | t2 class1 | t2 class2 | t2 mix | class1 − A | would-be A − A | would-be B − A | t2 class2 − A | mix at s 0 / 0.1 / 0.25 / 0.5 (t1) | breakeven t1 | breakeven t2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | c 0.63 | 0.647 | 0.576 | 0.551 | 0.000 | 0.3540 | 0.877 | 0.489 | 0.4553 | - | - | - | - | 0.399 / 0.381 / 0.353 / 0.307 | - | - |
| AB | c 0.55 | 0.557 | 0.415 | 0.195 | 0.267 | 0.2580 | 0.868 | 0.259 | 0.3756 | -0.090 [-0.099, -0.080] | -0.356 [-0.376, -0.339] | +0.267 [+0.228, +0.301] | -0.230 [-0.241, -0.220] | 0.251 / 0.253 / 0.257 / 0.263 | 0.716 [0.675, 0.762] | 0.481 |
| (a) A first | c 0.63 | 0.645 | 0.575 | 0.551 | 0.028 | 0.3545 | 0.874 | 0.489 | 0.4543 | -0.002 [-0.004, -0.001] | +0.000 [+0.000, +0.000] | +0.028 [+0.021, +0.037] | +0.000 [+0.000, +0.000] | 0.399 / 0.381 / 0.355 / 0.311 | 0.085 [0.037, 0.154] | 0.107 |
| (c) prior g 0.5 | c 0.63 | 0.643 | 0.573 | 0.551 | 0.107 | 0.3568 | 0.874 | 0.488 | 0.4540 | -0.004 [-0.006, -0.002] | -0.001 [-0.001, -0.000] | +0.107 [+0.088, +0.131] | -0.001 [-0.001, -0.000] | 0.398 / 0.383 / 0.361 / 0.324 | 0.043 [0.026, 0.063] | 0.037 |
| (c) prior g 0.6 | c 0.63 | 0.640 | 0.570 | 0.550 | 0.145 | 0.3567 | 0.874 | 0.487 | 0.4537 | -0.007 [-0.009, -0.005] | -0.002 [-0.002, -0.001] | +0.145 [+0.120, +0.170] | -0.002 [-0.003, -0.001] | 0.397 / 0.383 / 0.363 / 0.329 | 0.057 [0.040, 0.076] | 0.034 |
| (c) prior g 0.7 | c 0.63 | 0.633 | 0.561 | 0.539 | 0.184 | 0.3524 | 0.873 | 0.483 | 0.4521 | -0.014 [-0.018, -0.011] | -0.012 [-0.016, -0.008] | +0.184 [+0.154, +0.213] | -0.005 [-0.007, -0.004] | 0.391 / 0.379 / 0.361 / 0.332 | 0.133 [0.105, 0.167] | 0.051 |
| (c) prior g 0.8 | c 0.63 | 0.617 | 0.537 | 0.496 | 0.220 | 0.3391 | 0.871 | 0.469 | 0.4469 | -0.030 [-0.035, -0.025] | -0.055 [-0.065, -0.046] | +0.220 [+0.185, +0.252] | -0.019 [-0.023, -0.016] | 0.371 / 0.362 / 0.348 / 0.325 | 0.309 [0.269, 0.359] | 0.106 |
| (c) prior g 0.9 | c 0.6 | 0.595 | 0.495 | 0.387 | 0.243 | 0.3100 | 0.872 | 0.416 | 0.4293 | -0.052 [-0.059, -0.046] | -0.164 [-0.180, -0.150] | +0.243 [+0.207, +0.276] | -0.073 [-0.080, -0.067] | 0.327 / 0.322 / 0.315 / 0.303 | 0.533 [0.488, 0.585] | 0.248 |

Best order at each share (tier-1 mix): s 0: A (0.399); s 0.1: c 0.5 (0.383); s 0.25: c 0.6 (0.363); s 0.5: c 0.7 (0.332); s 0.75: c 0.8 (0.302); s 1: c 0.8 (0.279).

The tier-A and AB orders reproduce T3's R1 at T3's points (even): yes.

### T5: the window (the ranker alone, mean)

| pool, ppm | t1 answer in window (all / would-be A / would-be B) | t1 window size median | t2 answer in window | t2 window size median | t1 would-be A | t1 would-be B | t1 all | t2 all | − 5 ppm, same pool (would-be A / would-be B / t2) | − A at 5 ppm (would-be A / would-be B / t2) |
|---|---|---|---|---|---|---|---|---|---|---|
| A, 3ppm | 1,604 / 1,010 / 0 | 16 | 2,844 | 38 | 0.509 | 0.000 | 0.367 | 0.522 | -0.078 [-0.093, -0.064] / +0.000 [+0.000, +0.000] / -0.012 [-0.016, -0.008] | - |
| AB, 3ppm | 1,874 / 1,010 / 270 | 936 | 2,844 | 1924.5 | 0.197 | 0.249 | 0.202 | 0.292 | -0.021 [-0.028, -0.014] / -0.031 [-0.052, -0.013] / -0.005 [-0.008, -0.002] | -0.391 [-0.412, -0.372] / +0.249 [+0.210, +0.287] / -0.241 [-0.252, -0.230] |
| A, 5ppm | 1,961 / 1,196 / 0 | 31 | 2,950 | 55 | 0.587 | 0.000 | 0.436 | 0.533 | - | - |
| AB, 5ppm | 2,284 / 1,196 / 323 | 1700 | 2,950 | 3202 | 0.218 | 0.281 | 0.233 | 0.297 | - | -0.370 [-0.392, -0.353] / +0.281 [+0.241, +0.318] / -0.236 [-0.247, -0.225] |
| A, 10ppm | 2,127 / 1,240 / 0 | 52 | 3,077 | 82 | 0.588 | 0.000 | 0.452 | 0.543 | +0.001 [-0.006, +0.008] / +0.000 [+0.000, +0.000] / +0.009 [+0.005, +0.013] | - |
| AB, 10ppm | 2,461 / 1,240 / 334 | 3406 | 3,077 | 5745.5 | 0.213 | 0.265 | 0.234 | 0.299 | -0.004 [-0.008, -0.001] / -0.016 [-0.027, -0.005] / +0.002 [-0.002, +0.005] | -0.374 [-0.396, -0.356] / +0.265 [+0.225, +0.302] / -0.234 [-0.246, -0.223] |

### T6: the ranker's confidence across pools (mean, 5 ppm)

| tier, group, pool | n | top score p10 / p25 / p50 / p75 / p90 | margin p10 / p25 / p50 / p75 / p90 | top from tier B |
|---|---|---|---|---|
| t2 all A | 3,140 | 0.444 / 0.518 / 0.578 / 0.628 / 0.669 | 0.002 / 0.008 / 0.021 / 0.054 / 0.148 | - |
| t2 all AB | 3,171 | 0.496 / 0.545 / 0.595 / 0.645 / 0.682 | 0.001 / 0.004 / 0.010 / 0.022 / 0.039 | 0.558 |
| t1 would-be A A | 1,261 | 0.406 / 0.476 / 0.554 / 0.617 / 0.671 | 0.004 / 0.012 / 0.030 / 0.072 / 0.165 | - |
| t1 would-be A AB | 1,277 | 0.485 / 0.530 / 0.594 / 0.651 / 0.690 | 0.001 / 0.005 / 0.011 / 0.023 / 0.038 | 0.750 |
| t1 would-be B A | 337 | 0.281 / 0.342 / 0.424 / 0.529 / 0.607 | 0.004 / 0.012 / 0.034 / 0.069 / 0.119 | - |
| t1 would-be B AB | 346 | 0.474 / 0.509 / 0.573 / 0.630 / 0.673 | 0.002 / 0.007 / 0.015 / 0.029 / 0.048 | 0.925 |
| t1 all A | 2,550 | 0.331 / 0.430 / 0.519 / 0.595 / 0.649 | 0.004 / 0.012 / 0.031 / 0.070 / 0.156 | - |
| t1 all AB | 2,633 | 0.455 / 0.507 / 0.571 / 0.630 / 0.679 | 0.002 / 0.005 / 0.014 / 0.028 / 0.049 | 0.744 |

hit@1 / hit@25 per decile of the top score, t2 all (decile edges from the A windows: 0.444, 0.502, 0.532, 0.557, 0.578, 0.598, 0.618, 0.640, 0.669):

| decile | A n | A hit@1 | A hit@25 | AB n | AB hit@1 | AB hit@25 |
|---|---|---|---|---|---|---|
| 1 | 314 | 0.233 | 0.519 | 126 | 0.064 | 0.198 |
| 2 | 314 | 0.462 | 0.901 | 234 | 0.090 | 0.457 |
| 3 | 314 | 0.459 | 0.898 | 278 | 0.169 | 0.586 |
| 4 | 314 | 0.427 | 0.885 | 322 | 0.162 | 0.630 |
| 5 | 314 | 0.420 | 0.879 | 331 | 0.178 | 0.695 |
| 6 | 314 | 0.395 | 0.908 | 343 | 0.207 | 0.720 |
| 7 | 314 | 0.405 | 0.888 | 319 | 0.185 | 0.693 |
| 8 | 314 | 0.405 | 0.946 | 368 | 0.234 | 0.755 |
| 9 | 314 | 0.424 | 0.933 | 385 | 0.216 | 0.727 |
| 10 | 314 | 0.465 | 0.936 | 465 | 0.215 | 0.759 |

hit@1 / hit@25 per decile of the top score, t1 would-be A (decile edges from the A windows: 0.406, 0.456, 0.495, 0.524, 0.554, 0.583, 0.607, 0.632, 0.671):

| decile | A n | A hit@1 | A hit@25 | AB n | AB hit@1 | AB hit@25 |
|---|---|---|---|---|---|---|
| 1 | 126 | 0.333 | 0.635 | 24 | 0.000 | 0.042 |
| 2 | 126 | 0.452 | 0.833 | 39 | 0.026 | 0.385 |
| 3 | 126 | 0.524 | 0.873 | 100 | 0.060 | 0.400 |
| 4 | 126 | 0.556 | 0.968 | 124 | 0.097 | 0.468 |
| 5 | 126 | 0.476 | 0.889 | 145 | 0.083 | 0.490 |
| 6 | 126 | 0.436 | 0.913 | 147 | 0.082 | 0.524 |
| 7 | 126 | 0.484 | 0.921 | 128 | 0.164 | 0.695 |
| 8 | 126 | 0.468 | 0.976 | 142 | 0.162 | 0.690 |
| 9 | 126 | 0.484 | 0.976 | 203 | 0.128 | 0.640 |
| 10 | 127 | 0.472 | 0.976 | 225 | 0.169 | 0.693 |

In two sentences: adding tier B raises the window's top ranker score and halves its margin, and the new top candidate
is a tier-B structure in 0.744 of tier 1's windows, so the top score no longer says whether the top candidate is right
(on tier 2, hit@1 per decile of the top score falls from 0.395–0.465 to 0.090–0.234 above the first decile). A gate or
a calibration fitted on tier-A windows would not transfer to AB windows; the ranker was trained against tier-A
negatives only (`pool_tiers` A in `results/ranker/final30.json`).

### T7: Kaggle feasibility of the tier-B path (this laptop, 4 processes)

| stage | seconds | per molecule | for 400 molecules |
|---|---|---|---|
| reader | 5.4 | 0.014 | 5.4 |
| fingerprints | 32.4 | 0.081 | 32.4 |
| encoder | 12.3 | 0.031 | 12.3 |
| cosines | 0.6 | 0.002 | 0.6 |
| total | 50.7 | 0.127 | 50.7 |

400 tier-1 molecules (seed 0), 1,336,152 tier-B window rows (1,290,154 distinct), 111 unparsed; the reader opened 82 of 89 row groups. Bytes: the pool file 2,567,708,238; the four columns the reader needs 2,169,074,744 (molecule_key 834,025,803, smiles 1,295,077,160, exact_mass 38,464,804, tier 1,506,977).

The submission would also ship the pool's four columns (2,169,074,744 bytes) and run RDKit at prediction time; Kaggle's
CPUs are slower than this laptop's, so the 50.7 s is a lower bound, but several times it is still minutes. The tier-A
candidates come from the precomputed embeddings and are not timed here.

## Seconds per stage

| stage | seconds |
|---|---|
| build: loading the model and the tier-A embeddings | 0.9 |
| build: the would-be tiers (windowed read of the answers' rows) | 3.4 |
| build: the tier-B path check | 0.9 |
| build t1 (10 ppm): read_windows | 1.0 |
| build t1 (10 ppm): fingerprints | 73.7 |
| build t1 (10 ppm): score_lookup_A | 0.9 |
| build t1 (10 ppm): score_embed_B | 115.2 |
| build t1 (10 ppm): score_cosines | 4.8 |
| build t1 (10 ppm): score_total | 121.1 |
| build t1 (10 ppm): ranks | 41.2 |
| build t1 (10 ppm): keys_and_compositions | 20.1 |
| build t1 (10 ppm): write | 20.3 |
| build t1 (10 ppm): sanity | 0.2 |
| build t1 (10 ppm): tier_total | 278.3 |
| build t1_build_5ppm (5 ppm): read_windows | 1.0 |
| build t1_build_5ppm (5 ppm): fingerprints | 88.9 |
| build t1_build_5ppm (5 ppm): score_lookup_A | 0.7 |
| build t1_build_5ppm (5 ppm): score_embed_B | 67.5 |
| build t1_build_5ppm (5 ppm): score_cosines | 2.3 |
| build t1_build_5ppm (5 ppm): score_total | 70.8 |
| build t1_build_5ppm (5 ppm): ranks | 19.9 |
| build t1_build_5ppm (5 ppm): keys_and_compositions | 67.2 |
| build t1_build_5ppm (5 ppm): write | 13.7 |
| build t1_build_5ppm (5 ppm): sanity | 0.2 |
| build t1_build_5ppm (5 ppm): tier_total | 262.1 |
| build t2 (10 ppm): read_windows | 1.5 |
| build t2 (10 ppm): fingerprints | 88.6 |
| build t2 (10 ppm): score_lookup_A | 1.1 |
| build t2 (10 ppm): score_embed_B | 155.4 |
| build t2 (10 ppm): score_cosines | 6.6 |
| build t2 (10 ppm): score_total | 163.4 |
| build t2 (10 ppm): ranks | 72.4 |
| build t2 (10 ppm): keys_and_compositions | 42.4 |
| build t2 (10 ppm): write | 30.9 |
| build t2 (10 ppm): sanity | 0.5 |
| build t2 (10 ppm): tier_total | 401.6 |
| build t2_build_5ppm (5 ppm): read_windows | 1.4 |
| build t2_build_5ppm (5 ppm): fingerprints | 125.6 |
| build t2_build_5ppm (5 ppm): score_lookup_A | 1.0 |
| build t2_build_5ppm (5 ppm): score_embed_B | 99.7 |
| build t2_build_5ppm (5 ppm): score_cosines | 4.1 |
| build t2_build_5ppm (5 ppm): score_total | 105.2 |
| build t2_build_5ppm (5 ppm): ranks | 36.8 |
| build t2_build_5ppm (5 ppm): keys_and_compositions | 116.5 |
| build t2_build_5ppm (5 ppm): write | 25.3 |
| build t2_build_5ppm (5 ppm): sanity | 0.6 |
| build t2_build_5ppm (5 ppm): tier_total | 412.9 |
| experiments: load | 2.0 |
| experiments: t1 | 21.6 |
| experiments: t4 | 158.1 |
| experiments: t3 | 74.8 |
| experiments: t2 | 0.1 |
| experiments: t4b | 338.5 |
| experiments: t5 | 28.5 |
| experiments: t6 | 19.9 |
| experiments: truncation_check | 69.1 |
| experiments: total | 713.0 |
| experiments: the reader check (a windowed read at 2,634 masses) | 6.5 |
| T7 (4 processes, 400 molecules): loading the model / the tier-B path | 0.8 / 50.7 |

The 5 ppm build took 262.1 s (tier 1) and 412.9 s (tier 2), well under the page's hour, so the 10 ppm build was run
(278.3 s and 401.6 s; it fingerprinted only the rows the 5 ppm build had not). The build's `read_windows` seconds are
reads of the union cache, which the first measurement of the window sizes wrote with the same function; one pass over
the pool takes 5.4 s (T7, 400 masses) to 6.5 s (the reader check, 2,634 masses). The log timestamps are continuous (`build/merge/*.log`), so no
sleep interrupted a run.

## Choices made, and deviations

1. **A sibling script**, `benchmark/merge_features_ab.py`, rather than `--pool-tiers AB` on the first round's
   builder: the reader, the tier-B embedding pass, the truncation and the re-tiering share nothing with its tier-A path.
2. **The tables hold the rows that can reach a list**, not whole windows (five conditions of tier 2's 13,822,322 window
   rows at 5 ppm). The rule and its argument are in the builder's docstring; `truncation_check` rebuilds every window
   row for t1 class 2, t1 class 1 and t2 class 2 and finds the same per-molecule ranks for R0, R1, R1_mean, R2 and R5d
   at 21 points, and the same R5 window fit. The R0-type experiments (T1, T4, T5, T6) read the whole windows
   (`windows_t{tier}_AB.parquet`) directly.
3. **No tier-B embedding is stored**: `df -h` showed room for them before the build, but every experiment reads the
   per-row scores, so storing the 11,101,089 (tier 1) and 15,112,800 (tier 2) tier-B vectors of the 10 ppm windows
   would only have cost disk. The per-spectrum cosines are kept at 5 ppm (25,050,551 and 85,908,815 rows) and every
   combination is computed during the pass. The tier-B vectors are rounded to float16 like the precomputed tier-A file,
   so both tiers carry the same precision; the check re-embeds 2,000 tier-A keys through the tier-B path.
4. **The scorer's rule** runs on the 296,649 (tier 1) and 343,145 (tier 2) rows any experiment can list in its first
   25, not on the 14,088,567 and 21,085,452 window rows (its tautomer canonicalisation is the slow part of the scorer);
   coverage is also counted by the answer's pool key on every row. The scored SMILES were added to the benchmark's key
   cache (`build/benchmark/key_cache.parquet`).
5. **The re-tiering removes every row the scorer accepts** for a would-be-B molecule (the answer's own row and any
   other accepted row) from tier A under class 2, and labels them tier B in AB; there was exactly one such row per
   molecule in its tier-A window.
6. **The A reading is the first round's table**, re-tiered; the AB windows' tier-A rows are checked to be the same rows
   with the same scores and ranks.
7. **The library side is the first round's** (hits, cosines, visibility, keys), joined by key: library molecules are
   tier-A rows, so the pool could change only which hits are window candidates, and at 5 ppm none moves (the AB tables
   count 34,240 hits in the window under t1 class1 and 46,823 under t2 class2, as the first round does).
8. **The window sizes** are at the consensus masses (the first round's windows), hence the median of 1,700 against the
   page's 1,900 (see the sanity checks).
9. **T2's tier-2 curve** borrows tier 1's would-be-B reading as its B term (tier 2 has no would-be-B molecule). The
   mixes use the merge for both classes: R1 (best cosine) at each pool's own cutoff chosen on tier 2 under each setting,
   class 3 at 0, class 1 over all molecules. The breakeven intervals resample the would-be-A and would-be-B molecules
   separately (1,000 resamples).
10. **T3**: R1 and R1_mean are refined by 0.01 within ±0.04 of the 0.05-grid optimum; R1_mean (the first round's sweep B
    "library mean") is a rung after R1 in the selection order (R1, R1_mean, R2, R5d); R2 uses the best cosine; R5d is fit
    with the dropped rows added back. The A ladder is recomputed with the same grids on the re-tiered tables.
11. **T4**: on the ranker alone (mean, 5 ppm). (a) fills the slots the tier-A list leaves with tier-B candidates in their
    order. (b) uses the whole window in the ranker's order where the tier-A window is empty or its top score is below the
    threshold, and (a) elsewhere; an "empty only" point is added to the nine quantiles. (c) multiplies the mean cosine:
    72 of the 130,999 rows ranked within 50 on tier 1 (71 of 157,619 on tier 2) have a negative score, where the
    multiplication raises rather than lowers a tier-B candidate. (d) puts the tier-B candidates beyond the m-th after
    every tier-A one instead of dropping them. Nothing is chosen on tier 2; the "best variant" is read on tier 1's share
    curve.
12. **T4b is an addition**: the window orders of T4 inside R1 and R1_mean, each order's cutoff chosen on tier 2, so that
    the pool proposal rests on the merge's mixes rather than on the ranker alone. Its "A" and "AB" orders reproduce T3's
    R1 exactly.
13. **T5 includes 10 ppm**, built because the 5 ppm build took well under an hour per tier; the 10 ppm build's 3 and
    5 ppm tables equal the 5 ppm build's (the same rows, answers and hits; scores within 1.7e-6, ten near-tie rank swaps
    on tier 1).
14. **T6** bins both pools by the deciles of the tier-A windows' top score on the same molecules, so the bins compare.
15. **T7** times 400 tier-1 molecules (seed 0) directly, so the "extrapolation to 400" is the measurement; the bytes are
    the compressed sizes of the pool's columns the reader needs, from the file's metadata.
16. **The reader check** (an addition) reads the windows at the tier-1 answers' exact masses and compares them with
    `results/pool/coverage.json`.

## What this says about the pool

The share of tier-B molecules in the hidden test's class 2 is unknown, and the leaderboard is the only read of it. The
benchmark says three things about it.

1. **Plain tier A plus B is not a candidate for the first submission.** It is better than tier A only above a share of
   0.57 for the ranker alone and 0.64 to 0.68 for the merge on tier 1 (0.46 to 0.47 on tier 2): most of the test's class
   2 would have to be outside tier A. At the merge's mixes it loses 0.098 [0.090, 0.105] (20/40/40) and 0.090 [0.083,
   0.097] (even) on tier 1's benchmark mix, class 1 included.
2. **Tier B behind a prior is nearly free.** The tier-A list with the tier-B candidates' scores multiplied by g = 0.6,
   inside R1 at the tier-A cutoff, gives up 0.003 of the 20/40/40 mix at s = 0 (0.343 to 0.340 on tier 1), overtakes
   tier A from a share of 0.042 [0.031, 0.055] (even mix: 0.066 [0.050, 0.089]; tier 2: 0.020 and 0.021), and is the
   best order of the family with R1 for shares 0.1 to 0.25 under both mixes. Its cost is within every spread (−0.009
   on class 1, −0.002 on class 2); its gain on a tier-B molecule is about half of what plain AB gets (0.148 against
   0.275 in the merge).
3. **The proposal: the first submission on tier A plus tier B behind the prior g = 0.6** (two-stage variant (c)), with
   the merge's rule and cutoff unchanged from tier A's (R1 at 0.94 / 0.89 or R1_mean at 0.7 / 0.63, as the user's mix
   decides); it costs about 0.003 of the mix if the test has no tier-B molecule and gains about 0.148 × s of class-2
   MRR. If the tier-B path (2,169,074,744 bytes of pool columns, RDKit at prediction time, 50.7 s of laptop time for 400
   molecules) is not ready, the first submission on tier A and the prior as the second: the two differ only where
   tier-B candidates enter a list, so their leaderboard difference is close to a direct read of the share (about
   0.4 × 0.148 × s at 20/40/40). Plain AB only if that read says most class-2 molecules are tier B; a larger g if it
   says more than a quarter (with R1, g 0.7 is best at s = 0.5 and g 0.8 at s = 0.75).

The caveat: the 346 would-be-B molecules are library molecules that happen to have a PubChem CID and no biology link,
and the ranker was trained on tier-A negatives only. A hidden test whose tier-B molecules are synthetic screening
compounds may gain less (or more) than 0.148 from the prior; the cost side (the would-be-A molecules and tier 2) does
not depend on that.

## Another checkpoint: `final30B`, the ranker retrained with tier-B hard negatives (1 November 2026)

`benchmark/merge_features_ab.py --checkpoint CKPT --pool-embeddings STEM --tag TAG` builds the same AB tables for
another ranker checkpoint under tagged names. It embeds the query spectra and the tier-B rows with that checkpoint,
reads its tier-A embeddings from STEM, and writes nothing untagged. `benchmark/merge_tierb.py --tag TAG [--tables]`
then reads T1 and T6 for it next to `final30`'s, paired on the same molecules, into `experiments_TAG.json`. Run
through this path with `final30` itself, the 10 ppm build reproduces every table and every T1 and T6 value of this
page exactly. For `final30B` (`docs/rankers/ranker_tierb_negatives.md`; 10 ppm build, `experiments_final30B.json`), the
ranker alone, `mean`, 5 ppm windows, `final30B` − `final30`:

| tier, group | n | A | AB |
|---|---|---|---|
| t1 would-be A | 1,278 | 0.587 to 0.580, −0.008 [−0.016, +0.000] | 0.218 to 0.235, +0.017 [+0.009, +0.026] |
| t1 would-be B | 346 | 0 to 0 | 0.281 to 0.310, +0.030 [+0.012, +0.048] |
| t2 all | 3,172 | 0.533 to 0.534, +0.001 [−0.004, +0.005] | 0.297 to 0.317, +0.019 [+0.014, +0.024] |

The top candidate of an AB window is a tier-B structure in 0.707 of the would-be-A windows (0.750) and 0.517 of
tier 2's (0.558). The AB margin stays half the A margin (tier-2 median 0.011 against 0.020). The follow-up at a
tier-B share of 0.75 (`experiments_final30B75.json`) reads, on AB windows, would-be A +0.024 [+0.015, +0.033], would-be
B +0.023 [+0.004, +0.042] and tier 2 +0.025 [+0.019, +0.031]; on tier-A windows, would-be A −0.015 [−0.025, −0.006].
The decision and the full tables are in `results/ranker/README.md`, "final30B: tier-B hard negatives". Neither
checkpoint passed, so the merge keeps `final30` and its flat tier-B factor. Under that factor (g = 0.6,
`benchmark/tierb_prior_checkpoints.py`, `prior_checkpoints.json`) `final30B` reads −0.006 [−0.011, −0.001] on tier 1
and +0.001 on tier 2 against `final30`. It leads only from a tier-B share of about 0.5 of the test's class 2, and only
with g raised to 0.8.
