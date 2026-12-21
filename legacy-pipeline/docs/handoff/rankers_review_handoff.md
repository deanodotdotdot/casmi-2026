# Handoff: the data weaknesses, the public pipeline, and what to plan next (2 November 2026)

> Historical session record. Current policy is [POLICY.md](../../POLICY.md); instructions and authorization below belong to the original session.

For the agent that reviews where the model stands and writes the next plans. Your job is to check this document against
the repository, then propose plans. Do not start building, and do not spend a Kaggle submission, without the user's
decision. Every number here names the file it comes from. Where a claim is not verified, it says so (section 9).

## 1. Read first

1. `README.md` (the repository's rules) and `AGENTS.md` (practical lessons).
2. `rankers/README.md`: the harness every new scorer goes through. It covers the scorer contract, the score tables,
   the standard report, the stacked test, the skew check, packaging and the Kaggle lock.
3. `results/kaggle/README.md`, `results/kaggle/submissions.csv`: every submission and its reading.
4. `results/rankers/{analogue,frag2,glacier,mist}/README.md`: each scorer's build, readings and deviations.
5. `results/rankers/combined/compare.md`, `results/rankers/combined{3,4}/stack.md`: the combined models.
6. `docs/merges/merge_next_steps.md`: the earlier list of options. Items 1 and 2 (the tree re-ranker and the fragment
   feature) are done.

## 2. Where things stand

The pipeline, in order:

1. A library search finds exact cosine matches in about 2.24 million cleaned public spectra.
2. A candidate pool proposes structures: COCONUT, the library's molecules, and PubChem in two tiers. Tier A is
   PubChem linked to biology; tier B is the rest.
3. A contrastive spectrum-structure model (`final30`) scores each mass window.
4. S4 orders the window by that score plus a documentation prior (PubMed articles and patents).
5. An XGBoost `rank:ndcg` re-ranker re-orders S4's first 100 candidates. It uses S5's 29 features
   (`predict/rerank.py`, `FEATURES`) plus the columns of each scorer that the method names in
   `predict/merge_params.json` (`variants.<method>.rerank.extra`).

The scorers are in `predict/scorers/`. Each one adds feature columns:

| scorer | columns | what it measures | trained on our benchmark molecules? |
|---|---|---|---|
| `frag2` | 22 | fragment explanation compared among same-formula rivals | no (rules and a small fit on tier 2) |
| `analogue` | 12 | library spectra similar under a mass shift; candidate's similarity to those relatives | no |
| `glacier` | 7 | GLACIER-simulated spectrum compared with the measured one, within formula groups | yes: MassSpecGym-trained, sees 2,473 of 3,172 tier-2 molecules |
| `mist` | 10 | MIST-predicted fingerprint compared with the candidate's | yes: sees about 2,550 of 3,172 tier-2 molecules |

The benchmark readings come from the stacked test (`results/rankers/<label>/stack.md`). They are tier 1, 20/40/40
mix, against S5 as shipped, read on each model's own training subset. The public scores come from
`results/kaggle/submissions.csv`:

| method | scorers | re-ranker trained on (tier 2) | benchmark gain vs S5 | public | gain vs S5 |
|---|---|---|---|---|---|
| `merge_rerank_combined3` (v14) | frag2 + glacier + analogue | 699 GLACIER-clean | +0.059 [+0.052, +0.066] | **0.359** | +0.079 |
| `merge_rerank_frag2_glacier` (v13) | frag2 + glacier | 699 GLACIER-clean | +0.041 | 0.342 | +0.062 |
| `merge_rerank_mist` (v12) | mist | 622 MIST-clean | +0.006 | 0.285 | +0.005 |
| `merge_rerank_analogue` (v11) | analogue (version 1) | all 3,172 | +0.029 | 0.320 | +0.040 |
| `merge_rerank_frag2` (v10) | frag2 | all 3,172 | +0.009 | 0.325 | +0.045 |
| `merge_rerank` (S5) | none | all 3,172 | | 0.280 | |

combined3 beat combined4 (combined3's three scorers plus MIST, trained on 486 molecules) by +0.0049
[+0.0014, +0.0087]. That was read on the 1,428 tier-1 molecules clean for both models, under a decision rule
written before the runs (`results/rankers/combined/compare.md`).

The leaderboard leader is at 0.521; the best public notebook is at 0.479. The public board scores about 31% of the
hidden test, about 125 molecules: moving one molecule from rank 2 to rank 1 is worth +0.004, and differences under
about 0.03 are noise.

## 3. Where the artefacts are

- **Candidate tables** (S4's first 100 per condition and molecule, with the 29 features and `is_answer`):
  `build/merge/rerank_t1.parquet`, `rerank_t2.parquet`, `rerank_t1_retier.parquet`. The last one holds tier 1's
  would-be-B molecules with their answer moved to tier B.
- **Score tables:** `build/rankers/<scorer>/scores_{t1,t1_retier,t2}.parquet`, each with a `.json` manifest
  recording the scorer version. Analogue version 1's tables, which v11 was trained on, are kept in
  `build/rankers/analogue/v1_tables/`.
- **Leakage-clean molecule lists:** `build/rankers/glacier/clean_ids.txt` (tier 1: 1,875; tier 2: 699),
  `build/rankers/mist/clean_ids.txt` (1,477; 622), and `results/rankers/combined/clean_mist_glacier.txt` (1,428;
  486). Each file's header says how it was made.
- **Exported models:** `predict/rerank_model*.json` (plus `.xgb.json`); the method variants are in
  `predict/merge_params.json`.
- **Kaggle datasets** (private, user `deanodotdotdot`): `mass-spec-pipeline` (big, unchanged since S0),
  `mass-spec-code` (code, parameters and counts; re-uploaded per submission), `mass-spec-analogue`,
  `mass-spec-glacier`, `mass-spec-mist`.
- **Disk:** about 42 GB free (96% full) on 2 November. `build/` is shared by every worktree through a symlink.

## 4. The data weaknesses

**Review of 2 November.** `docs/evaluation/rankers_review.md` checks this section and adds two weaknesses: the training table's
class-2 answers are all library molecules (tier B, documentation and organism links separate them from their decoys),
and the leakage-clean tier-1 subsets are mostly would-be-3 molecules, whose class-2 reading is not test-like. Tier-1
readings are now taken over a dev set, with a held-out final slice (`benchmark/frozen/final_slice_t1.txt`) and a
written finals rule; the combined3-versus-combined4 choice is re-read in `results/rankers/combined/compare_realistic.md`.

1. **The re-ranker's honest training data is small.** The problem is not the number of molecules: tier 2 has 3,172,
   against 2,250 for the public second engine's ranker. Leakage is the problem. GLACIER and MIST saw most of tier 2,
   so any re-ranker using them trains on 699 or 486 molecules.
   - Evidence: MIST's stacked test lost on tier 2 out of fold (−0.004, `results/rankers/mist/README.md`), and
     combined4 lost to combined3 (section 2).
   - Effect: each learned feature from an off-the-shelf model shrinks the training set, so adding features stops
     paying.
2. **The re-ranker only sees S4's first 100.** The answer is in them for 96% of realistic tier-1 class-2 molecules,
   but only for 269 of the 334 regrouped would-be-B ones (`results/merge/reranker.json`, `tables.t1_retier`).
   Answers that S4 ranks below 100, mostly PubChem-only ones, can never be placed.
3. **No candidates for molecules in no database.** Class 3 scores about 0.01 on the benchmark, and we generate no
   candidates. The hidden test's share of such molecules is unknown.
4. **The benchmark is made of library molecules.** Its answers are documented and have public spectra by
   construction. The documentation prior gained +0.043 on the benchmark against +0.010 on the board, while frag2
   and GLACIER gained more on the board than the benchmark predicted. The regrouped would-be-B reading is the
   correction to use whenever a change touches PubChem-only answers or documentation.
5. **Thin documentation data.** Our prior uses PubMed articles and patents only. It has no PubChem substance-record
   counts and no natural-product database flags. The public pipeline's prior was worth about +0.01 to +0.013.

## 5. What the public pipeline teaches

The sources, all public:

- **Notebooks**, pulled with `kaggle kernels pull <ref> -p <new empty dir> -m` and read as text only, never run:
  - `dmitriigluzdov/casmi-26-from-spectra-to-structures`: the method, with its version table in section 14;
  - `dmitriigluzdov/casmi-26-the-data-behind-spectra-to-structures`: the 0.465 base;
  - `baidalinadilzhan/casmi26-midx-exact-dedup-fill-0-479`: the 0.479 layer;
  - `sanpier/pubchem-neural025-lb-0-466` and `romantamrazov/casmi-2026-spectral-parallax`.
- **Datasets**, read for their files and READMEs:
  - `ahmedberatozer/casmi26-v4b-models`: the main engine's code; `code/casmi/engine.py` has `FEATURES`, and
    `MANIFEST.json` has the family features;
  - `megayak/casmi26-simulated-ranker-rows` (README);
  - `prvsiyan/casmi26-ranker-features`.

What they did, verified in those sources:

- **Their climb from 0.341 to 0.480 had two parts.**
  - About +0.098 came from new evidence or fixes: a new engine with a PubChem search and ICEBERG; merging duplicate
    structures before fusing; a second engine fused by rank; the prior; simulator handling for other adducts;
    GLACIER.
  - About +0.041 came from constants and rules tuned on the board. Each of those steps was +0.001 to +0.007, below
    the noise.
- **Their main ranker** is LightGBM `lambdarank` (4 boosters) over 160 features: 94 engine features and 66 family
  features.
  - Families we lack: a predicted fingerprint (17, plus 7 comparing three fingerprint models), predicted element
    counts (5), formula-level peak explanation (8), structure relations to analogues (13), derivation from
    analogues (19), and a learned fragmentation scorer (14).
  - It was trained on a simulation set (`sim1x`) whose size is not stated.
- **Their simulated queries are simulated novelty, not simulated spectra.** They take real spectra of known
  molecules and hide them: the query's library (class 1), every spectrum of the molecule (class 2), or the
  molecule itself from the pool (class 3). This is the same idea as our benchmark conditions.
- **Their second engine's ranker** trained on 2,250 molecules (399,790 rows).
  - Its fingerprint model had seen most library structures, so one contributor retrained FPNet from scratch with
    the 3,150 simulation structures held out (20,000 steps on one T4).
  - The retrained model was weaker on its own (0.452 against 0.493), but it gave the ranker honest features: class-2
    MRR 0.655 without fingerprint features, 0.689 with them.
- **ICEBERG and GLACIER sit outside their ranker.** They re-sort each same-formula group among the top 40 by
  `z(score) + 1.0·z(ICEBERG) + 1.0·z(GLACIER)`. The weights are fixed by hand and nothing is learned from leaked
  rows. They did not retrain GLACIER, and they do not use MIST.
- **Letting the contrastive (neural) model decide rank 1 hurt them:** 0.472 at weight 0.25, 0.448 at 0.50, 0.359 at
  1.0. That is well beyond the noise.

The principles to take: more evidence routes beat a better combiner; a model that has seen the answers must not teach
a learned combiner how much to trust it; rank 1 deserves the most reliable evidence; simulators work inside
same-formula groups, where 87% of S5's near misses were. Their settings are not to be copied (section 7).

## 6. Candidate improvements, for review and planning

Ranked by what we think they are worth for their cost. The first three need no GPU and no scorer retraining.
Check each against the code and the records before planning it.

1. **Train the re-ranker on all 3,172 molecules with leak-free features only; apply GLACIER (and optionally MIST)
   afterwards.**
   - Use S5, analogue and frag2 as the re-ranker's features.
   - Then re-sort each same-formula group with a small adjustment, for example `z(re-ranker) + w·z(GLACIER)`.
     Fit `w` (one or two numbers) on the clean tier-2 molecules and read it on clean tier 1. This is their idea of
     simulators outside the ranker, with weights fitted on the benchmark, not the board.
   - It needs an adjustment step on the serving path (`predict/rerank.py`) and a fitting script.
   - Compare it with combined3 on the 1,428 clean tier-1 molecules, using `rankers/compare.py` or an extension of
     it.
2. **Score the whole 5 ppm window, not just S4's first 100.**
   - Today the re-ranker can only reach answers S4 puts in its first 100. Run the leak-free scorers over the whole
     window, and limit GLACIER to same-formula groups to bound its cost.
   - Measure the share of answers now in the list, and the regrouped would-be-B reading.
   - Check the Kaggle kernel's time (v13 took 3,513 s; the limit is 9 hours).
3. **Re-tune the trees for 70 features.** The S5 setting (depth 4, min child weight 10) was chosen for 29 features
   and 3,172 molecules. Run `rankers/stack.py --grid`, choose on tier-2 out of fold, read on tier 1. About an hour.
4. **More honest training molecules for the re-ranker.**
   - First count how many of the contrastive model's 3,000 validation molecules (held out of its training;
     `docs/rankers/class2_ranker_plan.md`) MassSpecGym did not see, and how natural-product-like they are. About two thirds
     of the library is enveda-180's synthetic compounds.
   - Cross-fitting the contrastive model, or retraining scorers without the benchmark molecules, is the larger
     option. **The user does not want to commit to retraining GLACIER or MIST**, so propose it only with its
     measured case.
5. **A richer documentation prior.**
   - Add PubChem substance-record counts and natural-product database flags as re-ranker features, rather than a
     hand-weighted sum.
   - Read it on the regrouped groups. The library-membership flags were kept out of S5 on purpose, because the
     benchmark flatters them (`docs/merges/merge_reranker.md`).
6. **A leak-free fingerprint model of our own**, trained with every benchmark molecule held out, as their second
   engine did. GPU work; it needs the user's decision on compute.
7. **ICEBERG beside GLACIER.** Check first that the checkpoint was not trained on NIST, which is banned in any form
   (`other_data.md`, section 3).
8. **Candidates for molecules in no database** (structures generated by editing strong analogues). Large; defer
   until the test's share of such molecules can be estimated.

The open fixes and checks (`docs/merges/merge_next_steps.md`) still stand:

- **The class-1 guard.** combined3's dry run scored placeholder MRR 1.0, so exact library matches no longer drop to
  rank 2 there. Re-check on the benchmark before building it.
- **The gated PubChem channel.**
- **The tier-B list rules.**

## 7. Rules for any plan

These are the user's decisions and the repository's rules. Do not relax them.

**Compute**
- Laptop: an Apple M4 Max with 16 cores and 48 GB.
- Never use a devbox.
- Modal or any GPU only with the user's explicit decision.
- At most 4 worker processes or threads per heavy job, and one heavy job at a time. Other sessions share the laptop.

**Data**
- `data/` and every download are untrusted: never execute, import or unpickle from them.
- Load checkpoints only with `torch.load(..., weights_only=True)`.
- Nothing NIST-derived, in any form.

**Measurement**
- Fit on tier 2, read on tier 1. Tier 1 never enters any scorer's or re-ranker's training.
- Write the decision rule down before the runs.
- Compare variants paired, on the same molecules. Use clean subsets for scorers that saw the benchmark.
- Read the regrouped would-be-B molecules for anything touching PubChem-only answers or documentation.
- No constant is tuned on the board. Hand-set numbers are fitted on the benchmark.

**Kaggle**
- One submission per component, and only with the user's decision.
- Work from `build-code` to `record` under `rankers/kaggle_lock.py`.
- Assume 5 submissions per UTC day for the team.
- The skew check must find 0 molecules differing, and the dry run must pass, before any push.

**Repository**
- Every number in a README comes from a committed file or a script named next to it.
- The full test suite passes before each code commit: `.venv/bin/python -m pytest -q`.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Never push.
- Work in a worktree on its own branch: `git worktree add .claude/worktrees/<name> -b <name> main`, then
  `sh rankers/link_worktree.sh /Users/dean/dev/mass-spec`. Write only under `build/rankers/<name>/` in the shared
  `build/`.

## 8. Pitfalls already met

- **Cleaning.** Scorers receive spectra that are already cleaned, on every path (`predict.run.scorer_rows`; the
  benchmark's query sets are cleaned). A scorer must not clean again. `rankers/skew.py` cannot catch a violation,
  because both of its sides read the cleaned benchmark sets.
- **Leakage.** A score from a model that saw the molecule teaches the re-ranker false trust. The public pipeline's
  fingerprint model scored 0.76–0.82 on query sets whose structures it had seen; a copy retrained without them scored 0.52–0.62. Check every new
  learned scorer against the benchmark molecules before stacking.
- **Wait loops that match themselves.** `until ! pgrep -f "x.py"` finds the waiting shell itself and never ends.
  Thirteen such loops were left running once. Use `pgrep -f "[x].py"`.
- **Shared Kaggle state.** `deploy/kaggle.py` writes `build/kaggle/` for every worktree. The lock exists because
  concurrent `build-code` or `push` runs overwrite each other.
- **Dry runs.** Set `PYTHON_CPU_COUNT=4` so the dry run stays within the laptop's process cap and mimics Kaggle's 4
  CPUs. Kaggle ran v13 about 6× slower than the laptop's dry run.
- **The analogue scorer's versions.** v11 (`merge_rerank_analogue`) was trained on analogue version 1's tables, which
  cleaned spectra twice. The current tables are version 2.

## 9. Verified and not verified

| claim | status | source |
|---|---|---|
| Our board scores and benchmark readings | verified | `results/kaggle/submissions.csv`, `results/rankers/*/stack.md`, `results/rankers/combined/compare.md` |
| The public score history and the two parts of their climb | numbers verified; the split is our judgement | the notebooks' version tables (section 5) |
| Their second engine's ranker: 2,250 molecules; the leak-free FPNet holding out 3,150 structures | verified | `megayak/casmi26-simulated-ranker-rows` README |
| ICEBERG and GLACIER applied after their ranker at weight 1.0 | verified | their notebook code |
| Their main ranker's 160 features | verified | `ahmedberatozer/casmi26-v4b-models`: `MANIFEST.json`, `code/casmi/engine.py` |
| The size of their main ranker's training set | unknown | not stated in what was read |
| MassSpecGym holds about 30,000 molecules | unverified, from memory | check before any GLACIER retrain |
| Their private-board score will fall by up to about 0.04 | inference | the size and selection of their board-tuned steps |
| Our pool covers about half the hidden test | estimate | the probe submissions' arithmetic, `docs/merges/merge_prior.md` |

## 10. Decisions that belong to the user

- Any GPU or Modal use, including cross-fitting and retraining GLACIER, MIST or a fingerprint model.
- Each Kaggle submission.
- Whether to build candidates for molecules in no database.
- Merging branches into `main`.
