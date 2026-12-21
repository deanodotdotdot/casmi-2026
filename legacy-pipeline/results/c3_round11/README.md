# C3 round 11 — composition and insertion costs

Four predeclared follow-ups are complete. **None establishes an improvement over
the round-10 mass-compatible candidate.** Full mass + conjugate exchange is the
most promising of the new variants by its point estimates, but its paired intervals
include zero. Empty-generation backfill and a one-insertion cap do not solve the
cost problem. Keep the round-10 mass method and plain conjugate exchange as the
reference methods for further work.

All numbers are in [readings.json](readings.json), with [paired tables](tables.md),
[per-molecule class-3 results](class3_per_molecule.csv) and
[cross-fitted costs](cost_per_molecule.csv). This is adaptive DEV evidence, not
independent confirmation. No final slice or CASMI set was read.

## Fixed comparisons

MRR differences below use round-10 mass-compatible retrieval as the control.
The full DEV population has 2,146 molecules; 1,010 form the harder would-be-3 proxy.

| New candidate | All DEV Δ exact / radius 0.7 | Harder-proxy MRR exact / radius 0.7 | Finding |
|---|---|---|---|
| Full mass + conjugate exchange | +0.0006 / +0.0009 | 0.0083 / 0.0038 | Small, inconclusive gain over mass; B/regrouped costs remain |
| Mass only when shallow generation is empty | −0.0031 / −0.0025 | 0.0061 / 0.0019 | Loses class-3 MRR; no reliable cost improvement |
| Exchange, with deep mass fallback only on empty generation | −0.0016 / −0.0012 | 0.0083 / 0.0036 | Improves over plain exchange but inherits almost all deep-retrieval costs |
| Full mass + exchange, one insertion | −0.0014 / −0.0011 | 0.0079 / 0.0030 | Loses correct answers while retaining nearly all insertion cost |

The combined method's all-DEV gain over mass is +0.0006 [−0.0017, +0.0027] exact
and +0.0009 [−0.0012, +0.0030] radius. Its gains over plain exchange are clearer
(+0.0039 and +0.0034, both positive lower limits), with extra B/regrouped losses.
Its exact answer reach is 274 versus mass's 279, despite its slightly higher MRR.
Adding edit combinations also changes which references enter the 20-reference
budget; the gains are not simply the union of the two methods' answers.

The combined method's costs against the pool-only cross-fit are −0.0030 on
class1_refs, −0.0045 on class2_A, −0.0073 on class2_B, and −0.0156/−0.0158 on
regrouped kept/resampled. Compared with mass, all five cost intervals include zero.
Compared with plain exchange, the additional B/regrouped losses have negative
upper limits. Groups overlap and must not be summed.

## What the insertion comparison explains

The [planned single-versus-three insertion diagnostic](insertion_diagnostic.json)
uses identical candidates and probabilities. Keeping only slot 2 loses 23 class-3
answers under exact masking and 25 under radius 0.7, reducing all-DEV MRR by 0.0020
and 0.0021 respectively, with negative upper limits. It retains **96.8–98.3%** of
the three-slot cost across the five cost groups. The harder proxy loses two / four
answers in the two conditions.

Most of the measured cost therefore comes from the first insertion. A useful next
cost intervention should decide whether to insert using evidence about the pool
and generated candidate, with clean fitted features. Merely requiring empty
shallow generation did not provide that evidence in this regime. No such gate was
selected or tuned in this round.

The [full nn_lib distributions](novelty.md) accompany every arm, condition and
panel partition. All-DEV medians are 0.6267 exact / 0.6104 radius; harder-proxy
medians are 0.6190 / 0.6154. The original 600 and additional 1,546 DEV molecules
are reported separately, without an independent-confirmation claim. The radius
condition remains the recorded depth-1,000 post-filter approximation.

## Implementation, validation and provenance

[DECISIONS.md](DECISIONS.md) was committed before the new candidates ran. The shared
generator now supports opt-in conjugate exchange; the shared channel supports
deep retrieval only when its shallow generator returns no candidates. All new
[recipes](../../rankers/class3_round11/recipes.json) are registered as development
methods extending v20. Existing variant blocks are unchanged. No new-round method
has been submitted to Kaggle.

[panel.json](panel.json) verifies the previous panel's input hashes and the fixed
model/checkpoint/embedding pins. Frozen ranking uses threshold 0.02 and slots 2/5/10,
except the fixed one-slot arm. Costs use the same 609 held-out crossfit2 A/B IDs
(480 class1_refs, 379 A, 230 B and each regrouped group), with pool answers visible.
The shared selector determines insertions and the shared insertion arithmetic
shifts saved held-out answer ranks. This is a channel comparison on a frozen base,
not a refit of the complete serving model.

[validation.json](validation.json) and [parity.json](parity.json) record:

- All 14,703 control generation rows match counts and reach; 242,889 saved control
  probabilities match exactly, as do 12,876 reciprocal ranks and 4,647 cost ranks.
- An initial worker termination was preserved. Its cause was not established;
  repeated cache growth was plausible. Sharing identical per-edit caches between
  arms and clearing them between molecules allowed the retry to complete with all
  32 workers. All 1,034 completed feature files from the failed run match the retry
  exactly after decompression.
- Targeted checks: 44 passed, one skipped. Full suite: 988 passed, 26 skipped;
  two collection errors are the missing raw MoNA archives covered by POLICY.md.

Derived features, probabilities and failed-run payloads remain private under
`build/c3_round11/`. The run records and per-molecule metrics are committed.
To reproduce in fresh private `BUILD`/`RESULTS` paths with the hash-matched previous
inputs, use `.venv/bin/python -I rankers/class3_round11/run.py` with stages `prepare`,
`generate`, `rank`, `read`, then `report.py`, `insertion_diagnostic.py` and `verify.py`.
Set `MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec`; torch is pinned to four threads for
numerical parity and generation uses all 32 CPUs.

The round-10 package was merged to main and uploaded as Kaggle kernel v22 before
these reads. Kaggle access errors blocked its placeholder verification and
competition submission; authentication recovery is pending. This round does not
replace that authorized target. There is no board projection: a public-score
difference below the repository's 0.03 noise floor would not establish superiority.
