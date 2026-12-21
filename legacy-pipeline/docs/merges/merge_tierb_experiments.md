# The merge: the tier-B evaluation (29 October 2026)

The score-combination experiments of `docs/merges/merge_experiments.md` (results in `results/merge/README.md`) measured
every rule on tier-A windows, a median of 38 candidates. The submission may have to propose from tier B as well,
where a window holds about 1,900, and the user's reading is that this should have been part of the evaluation from
the start. This page asks for that evaluation: the same feature table on tier A plus B windows, the rules that
survived the first round read again on those windows, the coverage gain that tier B buys on the molecules that would
be tier B on the hidden test, and the cost of the larger windows on the rest, so that the decision between tier A,
tier A plus B and a two-stage variant rests on numbers. Written for the agent that runs it locally. The rules of
the first page apply unchanged (section 5 there); the additions are in section 5 here.

## 1. Definitions

- **The pool** (`build/pool/pool.parquet`, 93,003,451 rows, one per metric key, sorted by `exact_mass`, 89 row groups
  of 1,048,576 rows with min/max statistics on `exact_mass`; `results/pool/README.md`): **tier A** (1,140,414 rows:
  COCONUT, the library's molecules, PubChem rows linked to biology) and **tier B** (the rest of PubChem in the test's
  mass range). A row is tier A when any flag is set; `in_library` is one of the flags.
- **Would-be tier** of a benchmark molecule: what its tier would be on the hidden test, where class-2 molecules are
  not library molecules. From the pool's flags (`scripts/merge_estimate.py`, `would_be_tier` in
  `results/merge/estimate.json`): **A** when `in_coconut` or any biology link is set, **B** when only `in_library` is set
  and the row has a PubChem CID, **3** when only `in_library` is set and there is no CID. Tier 1: 1,278 A, 346 B (all in
  the gnps slice; 220 of them with 1 to 5 references), 1,010 class 3. Tier 2: all 3,172 A.
- **The answer re-tiering** (class 2 only): in the "tier A" reading, the 346 would-be-B molecules' answers are removed
  from their windows, since on the test they would not be in tier A; they score 0 there by construction. In the "tier
  A plus B" reading they are in their windows as tier-B rows. Every other candidate keeps its real tier: the library's
  molecules are legitimately tier A at test time. Under the class-1 conditions nothing is re-tiered (a class-1
  molecule is a library molecule, hence tier A). Report every tier-1 number on three groups: the 1,278 would-be-A
  molecules (the crowding cost is read here, paired), the 346 would-be-B molecules (the coverage gain is read here,
  against 0), and all 2,634.
- **The tier-B share** `s`: the unknown share of the hidden test's class-2 molecules that are tier B. The class-2 score
  of a pool choice at share `s` is `(1 − s) · MRR(would-be-A molecules) + s · MRR(would-be-B molecules)`; for tier A
  alone the second term is 0. Report the curve for `s` in 0, 0.1, 0.25, 0.5, 0.75, 1 and the breakeven `s`.

## 2. What to build

1. **A windowed pool reader** (`pool/windows.py`, reusable by the submission later): given query masses, a ppm and
   the tiers, return the pool rows (`molecule_key`, `smiles`, `exact_mass`, `tier`) within each window, by one
   streaming pass over the row groups whose mass range intersects any window (the statistics are in the file's
   metadata), never loading the whole pool. For the benchmark, cache the union of the tier-A-plus-B window rows per
   tier at the widest ppm used, under `build/merge/pool_AB_windows_t{tier}.parquet`, and derive the narrower windows
   from it. Expected: about 5 million rows for tier 1 and 6 million for tier 2 at 5 ppm, a few minutes to read.
2. **The tier-B embedding path.** Tier-B candidates have no precomputed embeddings: fingerprint them with
   `ranker.structures.FingerprintSet.compute` in batches on 12 processes (about a millisecond per molecule: 7 to 10
   minutes per tier) into a separate cache per tier (`build/ranker/fingerprints/pool_B_t{tier}.parquet`; do not grow
   `pool_A.parquet`), embed them with `ranker.embed.embed_structures` in batches (seconds to minutes on the CPU), and
   compute the per-spectrum cosines against the molecule's query embeddings at once, so that the embeddings need not
   be stored (5 million by 1,024 float16 is 10 GB; store them as a memory-mapped file only if the disk allows and it
   simplifies the sweeps; check `df -h` first and record the choice). Tier-A candidates keep the precomputed file.
   The query embeddings of the first round are in `build/merge/query_embeddings_t{tier}.npy`; reuse them.
3. **The feature table on tier A plus B** (`benchmark/merge_features.py --pool-tiers AB`, or a sibling script if that
   is cleaner; record which): `build/merge/features_t{tier}_AB.parquet` and `spectrum_scores_t{tier}_AB.parquet`, the
   schema of the first page's section 3 plus `candidate_tier` (A or B) and `would_be` per molecule, at 5 ppm as the
   base and 3 ppm as a variant (10 ppm only if the 5 ppm build is well under an hour per tier). The library side is
   unchanged by the pool. The sanity checks: the tier-A rows of the AB table reproduce the A table's `ranker_mean`
   within float16 precision; `answer_in_window` on the would-be-A molecules is unchanged; the window-size median is
   near 1,900.
4. **The experiments** (`benchmark/merge_tierb.py`), reading both tables, writing `results/merge/tierb/experiments.json`
   and the tables of `results/merge/tierb/README.md`.
5. **Tests** in `tests/test_merge_tierb.py`: the reader on a small synthetic mass-sorted parquet with several row
   groups (every row within each window and none outside, the tiers filter, a window spanning two row groups, an
   empty window), the re-tiering (the would-be-B answers absent from the A reading and present in the AB reading,
   the other candidates untouched), the share curve and the breakeven against hand-computed values, the two-stage
   orders. The full suite must pass.

## 3. The experiments

All paired with `benchmark.scorer.paired_difference` on the same molecules, with the bootstrap intervals; fit on
tier 2, read on tier 1; both mix settings (class 2 weighted twice class 1, and equal) as in the first round; the
spreads as before (0.004 tier 2, 0.011 tier 1, 0.056 np).

| experiment | what | read |
|---|---|---|
| T0 coverage | answers in the window for tier A and tier A plus B at 3, 5 and 10 ppm, per tier, slice and would-be group; the window sizes (median, p90) | counts |
| T1 the ranker alone | R0 with `mean`, `max` and the S1-weighted mean (the weights of `results/merge/experiments.json`), on A (re-tiered) against AB | the crowding cost on the would-be-A molecules and on tier 2 (paired); the gain on the 346 (from 0); per slice, the np slice and the linked subset |
| T2 the share curve | the class-2 score of A and of AB as a function of `s`, and the breakeven; the same for the full mixes with class 1 as the merge's class-1 score | the curve, both tiers |
| T3 the ladder on AB | R1 with the best and the mean cosine over the cutoff grid (0.5 to 0.95 by 0.05, finer around the optimum), R2 (agreement, k in 1, 3, 5, 10, 25, window), R5d (the demotion), and R0; chosen on tier 2, read on tier 1; the R1 curve on AB next to the one on A | does the cutoff move; does any rule beat R1 by more than the spread on AB |
| T4 two-stage variants | (a) the tier-A list first, tier-B candidates only in the slots left; (b) tier B interleaved only when the tier-A window is empty or its top ranker score is below a threshold (grid by tier-2 quantiles); (c) a tier prior: tier-B scores multiplied by g in 0.5, 0.6, 0.7, 0.8, 0.9, 1.0 before the sort; (d) a cap of m tier-B slots in 25, m in 5, 10, 15, 25 | each against plain AB and against A, on the three groups and the share curve |
| T5 the window | AB at 3 ppm against 5 ppm (and 10 if built) | coverage against crowding, as T1 |
| T6 the ranker's confidence across pools | the distribution of the top ranker score and of the margin on A against AB windows, and the hit@1 and hit@25 per decile of the top score, both pools | whether the ranker's score keeps its meaning in a 1,900-candidate window, which the gate relies on |
| T7 Kaggle feasibility | seconds per molecule of the tier-B path (reader, fingerprints, encoder, cosines) on this laptop with 4 processes, extrapolated to 400 molecules; the bytes the submission would ship | a table |

Selection: the first round's rule for the ladder, applied on AB; for the pool choice, no selection, the share
curve and the breakeven are the result, and the README says plainly at which `s` tier A plus B (or a two-stage
variant) overtakes tier A under each mix and tier. If the ranker's class-2 score on AB falls below the library-first
anchor's 0.372 on tier 1, say so first.

## 4. Reporting

`results/merge/tierb/README.md`: the build's counts and sanity checks; T0 to T7 as tables; the share curves; the
ladder on AB next to the ladder on A; seconds per stage; "Choices made, and deviations"; and a closing section "What
this says about the pool", with the breakeven shares and what the author would propose for the first submission
(tier A, AB, or a two-stage variant) given that the test's share is unknown and the leaderboard is the only read of
it. Every number from `results/merge/tierb/experiments.json` or the counts file.

## 5. Instructions for the agent that runs this

The rules of `docs/merges/merge_experiments.md` section 5 apply unchanged: never a devbox; nothing on Modal; never push to
Kaggle; never push to git at all; `.venv/bin/python -I`; no new dependency; nothing committed under `data/` or
`build/`; the commit identity and the `Co-Authored-By` line; do not build the `merge` method, do not touch `deploy/`,
the ranker's training code or the benchmark's frozen definitions. Work on a branch `merge-tierb` created from
`merge-experiments` (the current branch; it holds the first round's code and results). The machine has 52 GB of
memory and 16 cores; the expected cost is under an hour of compute per tier for the base table, and if a tier
exceeds two hours stop and find out why. Check timestamps before trusting an elapsed time (the laptop sleeps with
the lid closed).

Read first: `docs/merges/merge_experiments.md` (all of it) and `results/merge/README.md` (all of it, especially "What this
proposes for step 3", "S1" and "Choices made, and deviations"); then `benchmark/merge_features.py`,
`benchmark/merge_experiments.py` (the `Table` class and `rule_order`, which the AB experiments should reuse),
`benchmark/merge_sweeps.py` (`with_ranker_score`, `with_library_score`), `predict/ranker.py`; `pool/build.py` (the
pool's layout and flags), `results/pool/README.md`; `ranker/structures.py`, `ranker/embed.py`, `ranker/negatives.py`;
`scripts/merge_estimate.py` (`would_be_tier`); `docs/merges/merge_design.md`, point 4.

Build in the order of section 2; commit in three or four commits (the reader and its tests; the AB table and its
counts; the experiments, the JSON and the README). When something is unclear, decide, record it under "Choices
made", and continue. If a sanity check fails, find the cause before reading any experiment.

Report back with: the counts and sanity checks; T0 in one table; T1's paired cost on the would-be-A molecules and
tier 2, and the gain on the 346, for the three combines; the share curve and the breakeven per tier and mix; the
ladder on AB (one row per rule at its chosen point, class 1, `class1_k1`, class 2 on the three groups, the mixes);
T4's best variant against plain AB and A; T6 in two sentences; T7's table; seconds per stage; the commits; every
deviation; and what you would propose for the first submission's pool, with the numbers.
