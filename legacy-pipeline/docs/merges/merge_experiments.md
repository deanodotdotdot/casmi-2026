# The merge: the proposed structure and the score-combination experiments (29 October 2026)

The agreed shape of the submission (steps 1, 2 and 4 to 6 below) and the experiments that decide step 3, how the
library search's scores and the ranker's scores combine into one ranked list. Written for the agent that runs the
experiments locally. The discussion behind it is `docs/merges/merge_design.md`; the project's rules are `README.md`
("Rules"), `AGENTS.md` and `docs/merges/final_model_and_merge_plan.md`. The merge method itself is built after these
experiments are read; this page asks for the measurements, not the method.

## 1. The proposed structure of a prediction

For each test molecule:

1. **Library search** (as today, `predict/methods.py` and `predict/search.py`): the library spectra with the same
   adduct within 10 ppm of each query spectrum, the exact cosine, the best cosine per library molecule and the
   number of query spectra that reach it. These are the library hits.
2. **Ranker** (`final30`, `build/ranker/checkpoints/final/best.pt`): each query spectrum encoded once; the tier-A
   pool window within 5 ppm of the molecule's consensus mass (the median neutral mass over its spectra, as
   `predict.methods.rank` computes it) read from the precomputed embeddings (`build/ranker/pool_A_embeddings`); one
   cosine per candidate per spectrum; combined over the spectra by a mean (`mean` beat `max` on every run), later a
   weighted mean by adduct if experiment S1 pays.
3. **One combined order** over the library hits and the window candidates. **This is what the experiments decide.**
4. **One list**: duplicates removed by metric key, cut at 25.
5. **Fill**: when the list is shorter than 25, the remaining candidates of a 10 ppm window in ranker order; when
   nothing remains, the fallback guess.
6. **Write** through the strict writer (`predict/submission.py`).

Everything fitted goes into one committed JSON that the method reads; the fit uses benchmark tier 2 only and the
result is read on tier 1. Nothing is tuned on tier 1.

## 2. Why step 3 is an experiment

The router's hard cutoff (library first when the best cosine is at least 0.7) is a bet on the class mix: it trades a
class-1 gain for a class-2 loss, and at the probes' mix (20/40/40) it is worth nothing over the ranker alone on tier 1
and less than nothing on tier 2 (`results/merge/estimate.json`, `docs/merges/merge_design.md`). Among library hits alone any
monotone map of the cosine gives the same order; the map only matters for where a hit is inserted among the ranker's
candidates. So the rules below are different parametrisations of one insertion rule, and the ranker's own opinion
of the hit (its rank of that structure on the window, "agreement") is the feature a cutoff on the cosine alone
throws away: among confident tier-1 class-1 hits the ranker has the right hit at rank 1 for 0.556 and a wrong hit at
rank 1 for 0.146.

## 3. The feature table (built once, the input to every experiment)

Two parquet files per tier under `build/merge/` (gitignored), built by a new script `benchmark/merge_features.py`,
with their counts in `results/merge/features_counts.json`:

**`features_t{tier}.parquet`**, one row per (condition, molecule, candidate), for the conditions `class1`,
`class1_k1`, `class1_k3`, `class1_k10` and `class2`, on the **tier-A pool** (`build/pool/pool.parquet`, tiers `A`; the
cache `build/ranker/pool_A.parquet` exists). Class 3 is left out (every method scores 0 there by construction).

| column | definition |
|---|---|
| `condition`, `molecule_id`, `candidate_key` | the keys; `candidate_smiles` from the pool (the library's hits are pool rows too: every library molecule carries the tier-A flag `in_library`) |
| `in_window` | the candidate is in the molecule's 5 ppm tier-A window and has a precomputed embedding |
| `is_library_hit` | the candidate has at least one visible library row (under the condition) in a same-adduct 10 ppm window of at least one query spectrum (`predict.methods.rank`'s `count` set) |
| `library_visible` | the candidate has any visible library row under the condition (`ranker.score.visible_library_keys`; the cache files `build/ranker/visible_library_t{tier}_{condition}.txt` exist for `class2` and are built on first use for the others) |
| `best_cosine` | the best exact cosine over the query spectra to any visible library row of the candidate (0 when none; `predict.search.similarities` as in `rank`) |
| `n_spectra_rows` | the number of query spectra with a visible same-adduct library row of the candidate within 10 ppm |
| `n_spectra_matching` | the number of query spectra whose best cosine to the candidate is above 0 (the sparse bound skips rows below 0.05, so "above 0" means "at least 0.05") |
| `lib_rank` | the candidate's rank among the molecule's library hits by `best_cosine` (ties by key, as `rank` does); 0 when not a hit |
| `ranker_mean`, `ranker_max` | the ranker's cosine combined over the molecule's spectra; NaN when not in the window |
| `ranker_rank` | the rank by `ranker_mean` among the window's candidates (stable ties); 0 when not in the window |
| `window_size` | the number of window candidates with an embedding |
| `margin` | the window's top `ranker_mean` minus its second (per molecule; NaN for windows of one) |
| `is_answer` | the scorer's rule: the candidate's heavy-atom composition equals an accepted answer structure's and its metric key equals that structure's (`benchmark.scorer.keys_and_compositions` on the candidate SMILES and on the answers' `smiles`, which may list several structures joined by `;`) |
| `composition` | the candidate's heavy-atom composition from the same call |
| per molecule, repeated | `n_query_spectra`, `adducts` (joined), `slice`, `refs`, `in_coconut`, `mass_bin`, `ion_modes` from `build/benchmark/tier{tier}_answers.parquet`, and `answer_in_window` |

The ranker's columns do not depend on the condition (it never reads the library), so compute them once per tier and
join them to every condition's library columns.

**`spectrum_scores_t{tier}.parquet`**, one row per (molecule, spectrum index, candidate) with the per-spectrum ranker
cosine, the spectrum's adduct and its polarity (`ranker.data.adduct_polarity`), for experiment S1.

How to compute the pieces (all existing code; read these before writing anything):

- Query spectra and their embeddings: `ranker.score.load_queries(BENCHMARK_BUILD / "tier{tier}_queries.parquet")`,
  `ranker.model.PairModel.load(checkpoint, "cpu")`, `ranker.score.embed_queries(model, specs, "cpu")` with the tokens
  as given (the `tokens_unknown` rows are not needed). Use the CPU: the recorded numbers were scored on it, and bf16
  autocast is off there by design. About 2 minutes for tier 1 and 5 for tier 2.
- Windows and candidate embeddings: `ranker.negatives.load_pool(POOL, "A", BUILD)`, `PoolArrays`,
  `window_bounds(masses, 5.0)`, `ranker.embed.PoolEmbeddings.read(stem, structure_digest(model))` (the digest check
  must pass: the file on disk is `final30`'s). Candidates without an embedding are skipped (6 of 1,140,414).
  Per-spectrum cosines are `spectrum_vectors @ candidate_vectors.T` (both unit norm). `ranker.score.rank_queries` is
  the reference for all of this; the new script can reuse its pieces but must keep the scores, which `rank_queries`
  discards.
- Library side per condition: `predict.search.Library(COMBINED)` (the table with `observation_key`),
  `benchmark.conditions.library_mask`, `lib.index(visible)`, then per query spectrum `Library.window(index, adduct, mz,
  PPM_LIBRARY)` and `predict.search.similarities`, exactly as `predict.methods.rank` does. Build the index once per
  condition. `benchmark/baselines.py` shows the loop; the first version of `library_mask` was slow, the current one
  takes seconds.
- Queries for the library side come from `predict.search.queries_from_parquet` (the sparse query vectors); the
  ranker's loader reads the same file. Join on `molecule_id` and the spectrum's position in the file.
- Keys and compositions: `benchmark.scorer.keys_and_compositions(smiles_list, processes)`, cached on disk
  (`build/benchmark/key_cache.parquet` already holds most pool SMILES the anchors proposed).

**Sanity checks the table must pass before any experiment is read** (write them into the counts file):

- The ranker-alone order from the table (`ranker_mean`, window candidates only, top 25) scores MRR@25 0.526 on tier 1
  and 0.533 on tier 2 (`results/ranker/final30.json`, `t{tier}_class2_mean`), within 0.002, and `answer_in_window` is
  2,284 (tier 1) and 2,950 (tier 2).
- The number of molecules with a library hit at or above 0.7 matches `results/merge/estimate.json`
  (`gate_preview.t{tier}_{condition}.confident_0.7`) exactly for `class1` and `class2` (those were run on the tier-A
  pool), and within a few molecules for the `k` conditions (those were run on the base pool, whose SMILES differ for
  some keys).
- "Library hits at or above 0.7 in cosine order, then the ranker's order" scores at least the estimate's
  `library_when_confident_else_ranker` number (the estimate filled with a random order, this fills with the ranker's).

## 4. The experiments

Every rule produces, per condition and tier, a ranked list of at most 25 keys per molecule from the table alone; the
score is MRR@25 by the table's `is_answer` (no RDKit needed at this point), with `benchmark.scorer.bootstrap_ci` for
the interval and `benchmark.scorer.paired_difference` against R0 (the ranker alone) and against R1 at 0.7 (the
router's shape) on the same molecules. Report the four mixes of `benchmark.run.MIXES` with class 3 as 0, the np
slice and the linked subset on tier 1 (`build/ranker/linked_answers_t1.txt`), and the per-slice class-2 numbers.
**Fit on tier 2, read on tier 1.** The spreads to beat: 0.004 of MRR@25 on tier 2, 0.011 on tier 1's overall
reading, 0.056 on the np slice (`results/ranker/README.md`); the merge is deterministic given the checkpoint, so the
bootstrap interval is the only noise of a single rule and the spread is the bar for calling a difference real.

The calibration mix (the weight of class-2 molecules against class-1 ones wherever a fit pools the conditions): run
every fit twice, with class 2 weighted **twice** class 1 (the provisional headline mix, 20/40/40) and with **equal**
weights, and report both. The user has not yet chosen the headline mix; the selection rule below is applied under
20/40/40 and again under the even mix, and both results are reported.

The list order shared by every rule: library hits that the rule places first go in cosine order; window candidates go
in `ranker_mean` order; a library hit that is also a window candidate appears once, at the better of its two
positions; hits the rule does not place first go after the window candidates, in cosine order. Then the cut at 25.

**The primary ladder, step 3:**

| rule | definition | grid |
|---|---|---|
| R0 | the ranker alone: window candidates by `ranker_mean` | none |
| R1 | cutoff: library hits with `best_cosine >= c` first, then the ranker's order, then the other hits | `c` in 0.50, 0.55, …, 0.95 |
| R2 | cutoff plus agreement: a hit goes first only if `best_cosine >= c` and its `ranker_rank` is between 1 and `k` | `c` as R1; `k` in 1, 3, 5, 10, 25; also "in window at all" |
| R3 | insertion ladder: the best hit goes to rank 1 if `best_cosine >= a`, rank 2 if `>= b`, rank 4 if `>= c`, otherwise after the ranker's top 10; the other hits follow the same thresholds behind it; a variant inserts only when `ranker_rank` is between 1 and 25 | `a > b > c` from the R1 grid |
| R4 | reciprocal rank fusion: `score = w / (k0 + lib_rank) + 1 / (k0 + ranker_rank)`, a missing rank counted as 26; sort by score | `w` in 0.5, 1, 2, 4; `k0` in 1, 5, 20, 60 |
| R5 | binned calibration: `p_hit` = the share of library hits that are the answer on tier 2 per (cosine bin, agreement bin) under the calibration mix; `p_window` = the share of window candidates that are the answer on tier 2 class 2 per (`ranker_rank` bin, `margin` bin); every candidate gets one probability (a hit in the window gets the larger of its two); sort by probability | cosine bins of 0.1 from 0 and a bin for "no hit"; agreement bins {1, 2–3, 4–10, 11–25, not in top 25, not in window}; rank bins {1, 2, 3–5, 6–10, 11–25, >25}; margin bins by tier-2 quartiles |
| R5d | R5 plus demotion: a window candidate with `library_visible` true and `best_cosine < x` has its probability multiplied by `f` | `x` in 0.3, 0.5, 0.7; `f` in 0.1, 0.3, 0.5, 1.0 |
| R6 | the smooth version of R5: `p_hit = σ(α·best_cosine + β·[agreement feature] + γ·n_spectra_matching/n_query_spectra + δ)` fit by maximum likelihood on tier 2 (scipy, no new dependency), `p_window` = softmax of `ranker_mean / T` over the window with `T` fit on tier 2 class 2; sort | the agreement feature as `1/ranker_rank` (0 when absent) |
| margin | R2 and R5 repeated with the margin added: in R2 the hit goes first also when `margin < m` and `best_cosine >= c'` (a second, lower cutoff for windows where the ranker is unsure); in R5 the margin bin is already a dimension of `p_window` | `m` by tier-2 quartiles, `c'` in 0.5, 0.6 |

For the grids, the search runs on tier 2 (choose the grid point by the 20/40/40 mix and, separately, by the even mix)
and the chosen point is scored on tier 1. Report tier 1 for the chosen point only, plus the full R1 curve
(cosine cutoff against class-1 and class-2 MRR@25) for both tiers, because the curve describes the problem.

**The selection rule, written before the runs**: the simplest rule (R1 before R2 before R3 before R4 before R5
before R6) whose tier-1 score at the mix is within the bootstrap interval of the best rule's tier-1 score at that
mix is the proposed step 3. State the result under 20/40/40 and under the even mix; if the two disagree, say so and
propose nothing, the choice is the user's.

**The secondary experiments** (from the same tables, after the ladder is reported):

| experiment | what | read |
|---|---|---|
| S1 adduct weights | the ranker's combination as a weighted mean over spectra with one weight per adduct, coordinate search on tier 2 over the 1,953 molecules with several adducts starting from [M+H]+ 1.0; [M-H]-, [M+NH4]+, [M-H2O+H]+ 0.9; [M+CH2O2-H]- 0.8; [M+Na]+, [M+K]+, [M+Cl]- 0.6; weights on a grid 0.2 to 1.0 | paired against the plain mean on tier 1's 604 molecules with several adducts and its 133 both-mode molecules; a weight set is proposed only if the tier-1 paired gain clears its interval |
| S2 window coverage | `answer_in_window` at 5 ppm (the table), at 10 ppm, and for the union of the per-adduct windows (one window per query spectrum's own neutral mass) instead of the median consensus mass | counts per tier and slice; the cost in `window_size` |
| S3 formula hedging | on the chosen rule's list: after the top `k` guesses of one composition, insert the best remaining candidate of each other composition present in the window | `k` in 3, 5, 10, paired against no hedging, tier 2 then tier 1 |
| S4 demotion alone | R0 with the R5d demotion (no library hits promoted), to read the demotion's own class-2 gain against its `class1_k1` and `class1_k3` cost | both tiers, paired against R0 |

## 4b. Hyperparameter sweeps (added 29 October 2026, after the discussion)

The grids of section 4 cover each rule's own knobs. The sweeps below vary the structure's other settings and the
fits' own settings, so that the chosen rule is read with its sensitivity rather than as one point. Run the base table
and the ladder first and commit them, so that a result exists; then the sweeps as a further commit. Every sweep
reads the tables; only A rebuilds parts of them. Budget: about one to two hours of laptop compute in all.

| sweep | what varies | cost |
|---|---|---|
| A. tolerances | the ranker's window at 3, 5, 7.5 and 10 ppm (re-window; the embeddings are precomputed); the library's window at 5, 10 and 20 ppm (the cosine search again per condition) | minutes per ranker setting; about 25 s per condition per library setting, about 12 minutes for both tiers |
| B. combination over spectra | the ranker's candidate score as `max`, `mean`, the mean of the candidate's best k spectra (k in 1, 2, 3) and a trimmed mean; the library's as the best cosine, the mean over the spectra with rows, and the best times the share of spectra matching | seconds each |
| C. wider rule grids | R1 in steps of 0.025; R2 with k also 2 and 50; R3 insertion positions (1, 2, 4), (1, 2, 3), (1, 3, 6), (1, 5, 10) crossed with "otherwise after the ranker's top N" for N in 5, 10, 25 and never; R4 with w in 0.25 to 8 and k0 in 0.5, 1, 2, 5, 10, 20, 60, 100 | seconds each |
| D. calibration settings | R5: cosine bins of 0.05, 0.1 and 0.2; fine rank bins (1, 2, 3, 4, 5, 6–10, 11–25, >25) against the coarse ones; Laplace smoothing of 0, 1, 5 and 20 pseudo-counts per bin. R6: feature ablations (cosine only; plus agreement as 1/rank; agreement as the ranker's score instead; plus the matching share; plus the margin; plus log window size) and an L2 penalty of 0, 0.01, 0.1 and 1; the softmax temperature in 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, and R5's rank bins as the alternative to the softmax | seconds to a minute each |
| E. the calibration mix | the class-2 weight relative to class 1 in 0.5, 1, 2, 4 and 8, for every fitted rule and for the grid choice of R1 to R4: how the chosen point and its tier-1 class-1 and class-2 scores move with the weight. This is the sensitivity the user's mix decision needs | seconds each |
| F. fit stability | each fitted rule refit, and each grid re-picked, on 20 bootstrap resamples of tier 2's molecules: the spread of the chosen point and of its tier-1 score; and once the reversed read (fit on tier 1, read on tier 2), as a check that the order of the rules is not an artefact of tier 2's analogue density | minutes |
| G. finer demotion and hedging | demotion x in 0.2 to 0.8 by 0.1 and f in 0, 0.1, 0.2, 0.3, 0.5, 0.7, 1; hedging k in 1, 2, 3, 5, 10, 15 | seconds each |

Reporting: a "Sensitivity" section in `results/merge/README.md` with, for each sweep, the best and the worst tier-2
value and the tier-1 value at the chosen point, and one summary table of which settings move the chosen rule's
tier-1 score at the mix by more than its spread (0.011) and which do not. The selection rule of section 4 is applied
to the base grids; the sweeps qualify the result: if a sweep moves the chosen rule's tier-1 score by more than the
spread, name the setting and propose the one the sweep supports. All of it goes into `results/merge/experiments.json`
under a `sweeps` key.

## 5. Instructions for the agent that runs this

**Rules (binding).** Never use a devbox. Nothing on Modal. Never push to Kaggle. Never push to `main`; do not push at
all. Work on a branch `merge-experiments` created from `merge-design`. Every number in a README comes from a committed
file or a script named next to it. Commits use `git -c user.name=deanodotdotdot -c user.email=<email>`
and end with `Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>`. Never commit anything under `data/` or
`build/`. Run Python as `.venv/bin/python -I`. Add no dependency (numpy, scipy, pandas, pyarrow, torch and RDKit are
present). Do not build the `merge` method, do not touch `deploy/`, do not change the ranker or the benchmark's
frozen definitions.

**Read first, in this order**: `docs/merges/merge_design.md`; `docs/merges/final_model_and_merge_plan.md` (step 3); `README.md`
("Facts to keep straight" and "Rules"); `benchmark/README.md`; `predict/methods.py`, `predict/search.py`,
`benchmark/baselines.py`, `benchmark/conditions.py`, `benchmark/scorer.py`, `benchmark/run.py`; `ranker/score.py`
(`load_queries`, `embed_queries`, `rank_queries`, `visible_library_keys`, `linked_answer_ids`), `ranker/embed.py`,
`ranker/negatives.py` (`load_pool`, `PoolArrays`); `scripts/merge_estimate.py` and `results/merge/estimate.json`;
`results/ranker/README.md`, "The final checkpoint"; `AGENTS.md` ("Long jobs on the laptop": the machine sleeps with
the lid closed, so check timestamps before trusting an elapsed time).

**Build, in order:**

1. `predict/ranker.py`: a small adapter the merge method will reuse later: `RankerScorer(checkpoint, embeddings_stem,
   pool_path, pool_tiers="A", device="cpu")` with `embed(specs)` (the ranker's query loader's spectrum dicts),
   `window(mass, ppm)` (keys with embeddings) and `scores(spectrum_vectors, keys)` (the per-spectrum cosine matrix).
   Import torch lazily so that `predict/` still runs without it for the cosine methods.
2. `benchmark/merge_features.py`: writes the two tables per tier and the counts file, with the sanity checks above
   printed and recorded. Log the seconds per stage.
3. `benchmark/merge_experiments.py`: the ladder and the secondary experiments from the tables, writing
   `results/merge/experiments.json` (every rule, every grid point on tier 2; the chosen points on tier 1; the paired
   differences; the mixes; the fitted bins and parameters) and printing the tables of the README.
4. Unit tests in `tests/test_merge.py` on hand-made tables: each rule's list order on a few molecules (the hit also in
   the window appears once; the cut at 25; the fallback-free empty case), the binned calibration on a tiny table, the
   fusion score, the mix arithmetic, and the paired difference against hand-computed values. `.venv/bin/python -m
   pytest -q tests/` must pass, the existing tests included.
5. `results/merge/README.md`: the table's counts and sanity checks; one section per rule with the tier-2 grid summary
   and the tier-1 reading of the chosen point (per condition, the four mixes, np and linked on tier 1, the class-2
   slices); the R1 curve as a table; the paired differences against R0 and against R1 at 0.7; the selection rule's
   result under 20/40/40 and under the even mix; the secondary experiments; seconds per stage; a "Choices made, and
   deviations" section for every decision this page left open and every departure from it. Every number in it must
   come from `results/merge/experiments.json` or `features_counts.json`.
6. Commit on `merge-experiments` in a few commits (the adapter and the table builder; the experiments and the tests;
   the README and the JSON). Do not push.

**When something is unclear**: decide, record the decision in "Choices made", and continue; do not stop to ask. If a
sanity check fails, find the cause before running any experiment, and record what it was. If the table build exceeds
30 minutes per tier, stop and record the timings: something is wrong (the expected cost is minutes).

**Report back** with: the sanity-check results; the ladder's tier-1 table (one row per rule at its chosen point:
class 1, `class1_k1`, class 2, the four mixes); the selection rule's answer under both mixes; the R1 curve in three
or four points; S1 to S4 in one line each; seconds per stage; every deviation from this page; and what you would
propose for step 3.
