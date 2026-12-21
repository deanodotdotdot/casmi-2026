# The merge after the prior: the options, explained (30 October 2026)

Context for the agents that pick up the next steps. Written in Simplified Technical English, with every term
defined, from a session on 29 and 30 October 2026. The records behind the numbers are `results/kaggle/README.md`
(the board scores and their readings), `results/merge/README.md` (every offline experiment on the merge),
`results/merge/tierb/README.md` (the tier-B evaluation) and the briefs `docs/merges/merge_design.md`,
`docs/merges/merge_experiments.md`, `docs/merges/merge_tierb_experiments.md`, `docs/merges/merge_build.md`, `docs/merges/merge_prior.md` and
`docs/merges/merge_reranker.md`.

## Where the project stood when the question was asked

- The submission is a merge of two components: the library cosine search (class 1: the molecule has public
  spectra) and the class-2 ranker `final30` (the structure is in the pool, no spectra). Four probe submissions on
  29 October read the hidden test: S0 `merge` 0.243, S1 without tier B 0.233, S3 without the library 0.225, S2
  with a random order in place of the ranker 0.104. The ranker works on the test (S1 − S2 = +0.129); the pool
  covers about half of the test's molecules; the library and tier B add little as used.
- The public notebooks at 0.477 and the leader at 0.517 sit inside the ceiling that our pool coverage allows, so
  they order candidates better rather than finding more of them. Their one shared ingredient that we lacked was a
  documentation prior; we added it (S4 `merge_prior`, 0.253, +0.010 over S0, inside the board's noise of about
  0.03, well below the benchmark's +0.043).
- The lesson that shapes everything below: every benchmark answer is a library molecule, so any feature that
  encodes library membership or documentation is flattered on the benchmark and transfers weakly to the hidden
  test. The ranker's +0.3 over its spectrum-blind control became about 0.225 alone on the board; the prior's +0.043
  became +0.010.

## The question

Two orders of work had been proposed. The first: the tree re-ranker on the existing feature table, then the
fragmentation and analogue features as inputs to it. The second: a gated PubChem channel, substance-record counts
in the prior, analogue propagation, then the tree re-ranker, each read on the re-tiered benchmark and checked on
the board. The user asked for each item to be explained simply and thoroughly, with all jargon defined. The
answer follows, unchanged. Items 1 and 2 have since been built, reviewed, submitted and merged into `main`
(the section "Where main stands" at the end); items 3 to 7 are open.

## The answer

**Common definitions**

- **Candidate**: one structure that we can put in the list of 25.
- **Window**: all the candidates with a mass close to the molecule's mass.
- **Feature**: one number about a candidate. Examples: the ranker's score, the library cosine, the number of articles.
- **Feature table**: a table with one row per candidate and one column per feature. We built it for every benchmark molecule. It is on disk.
- **Benchmark**: our offline test set, cut from public spectra. Tier 1 reports, tier 2 tunes.
- **Board**: the Kaggle public leaderboard. It is the only measurement on the hidden test.
- **Noise floor**: about 0.03. A board difference below it can be chance.

**1. The tree re-ranker**

- **Re-ranker**: a second model. It does not find candidates. It puts the candidates we already have in a better order.
- **Tree model**: a model made of decision trees. A decision tree is a sequence of yes/no questions on the features, for example "is the ranker score above 0.6?" and then "are there more than 10 articles?". XGBoost and LightGBM are libraries that build hundreds of small trees and add their votes.
- **What we would do**: train the trees on the feature table of tier 2 to predict "this candidate is the answer". Then sort each molecule's candidates by the predicted probability. Read the result on tier 1.
- **Why it can help**: today we combine two or three features with a formula we wrote by hand. The trees can use all the features and find interactions, for example "documentation matters more when the window is large".
- **What it costs**: minutes of computer time and one board submission.
- **The risk**: every benchmark answer is a library molecule. The trees will learn "library molecules are answers". On the hidden test this is false. So we must remove the library flags from the features and read the result where the answer is not a library molecule.

**2. Fragmentation features**

- **Fragmentation**: in the mass spectrometer, a molecule breaks into pieces. The spectrum shows the masses of the pieces.
- **In-silico fragmentation**: a computer program breaks a candidate structure into pieces by cutting one or two bonds. It computes the mass of each piece.
- **The feature**: for each candidate, the share of the spectrum's intensity that the candidate's pieces explain. A candidate that explains 80 % of the peaks scores higher than one that explains 20 %.
- **Why it can help**: two isomers have the same mass and the same formula. The ranker can confuse them. But their bonds are different, so their pieces are different. This feature sees the difference. The public 0.477 notebook uses a simple version of it, called a fragment check.
- **What it costs**: about a millisecond per candidate with RDKit. For 400 molecules with 2,000 candidates each, this is minutes.

**3. Analogue propagation**

- **Analogue**: a molecule that is similar to another one. It shares most of its structure and differs by one small part.
- **Mass shift**: the mass difference between a molecule and its analogue, for example 14 Da for one extra CH2 group.
- **The idea**: a class-2 molecule has no spectrum in the library. But its analogues often do. Two analogues break into almost the same pieces. Some pieces are offset by the mass shift.
- **How it works**: compare the query spectrum with every library spectrum within a few hundred daltons. Permit peaks to match with a constant offset. This gives a list of similar library molecules, the analogues. Then score each candidate by how similar its structure is to those analogues, weighted by the spectral similarity. **Tanimoto similarity** is the structure comparison: the share of fingerprint bits that two structures have in common.
- **Why it can help**: it turns our library into evidence for class-2 molecules. The library is our strongest asset. Today we only use it for exact hits.
- **What it costs**: a wider library search per molecule, seconds each. One or two days of code.

**4. The gated PubChem channel**

- **PubChem**: the large public database of structures. Our tier B holds its 92 million structures in the test's mass range.
- **Channel**: a separate source of candidates with its own order. Today we have two: the library hits and the window from the pool.
- **Gate**: a rule that decides when a channel is used. The public pipeline uses the PubChem channel only when the library match is weak, below 0.9.
- **Interleaved slots**: the PubChem channel's best candidates go into fixed positions of the final list, for example positions 4, 8, 12, 16 and 20. The pool's candidates keep the other positions. Position 1 stays with the pool.
- **Promotion**: an exception. One PubChem candidate goes to position 1 only when it is an extreme outlier: a z-score above 6 in its window and good documentation, or a very large margin over the pool's best candidate.
- **z-score**: the candidate's score minus the window's mean, divided by the window's standard deviation. It says how unusual the score is.
- **Why it can help**: our tier B today uses a flat factor of 0.6 on every tier-B score. This gave +0.010 on the board. The gate and the slots let PubChem answers in at a low cost, because the pool's first position is almost never displaced.
- **What it costs**: a day of code. The rules have thresholds that we must tune.

**5. Substance-record counts in the prior**

- **Substance record**: one entry in PubChem from one depositor, for example a vendor, a database or a laboratory. A well-known compound has hundreds of records. An obscure one has one.
- **Our prior today**: the number of PubMed articles plus the number of patents.
- **The change**: add the logarithm of the substance-record count. This is what the public notebooks use. It is a broader signal: a compound that many vendors sell is well known even when nobody wrote an article about it.
- **What it costs**: a download of PubChem's counts and a join on our pool. Hours.

**6. Measured on the re-tiered benchmark reading**

- **The problem**: every benchmark answer is a library molecule. So it is in tier A and it is documented. The hidden test's class-2 answers are not library molecules.
- **Re-tiered reading**: the 346 benchmark molecules that would be tier B on the hidden test have their answer removed from tier A. They are scored as tier-B molecules. Their results show what happens to a real tier-B answer.
- **Why it matters**: the plain reading flatters every method that favours library molecules or documented molecules. The prior gained 0.04 on the plain benchmark and 0.01 on the board. The re-tiered reading is the stricter one, and a new PubChem rule must be read there.

**7. Forward simulator scores**

- **Forward model**: a model that predicts the spectrum from a structure. ICEBERG and GLACIER are two public models of this kind.
- **The feature**: simulate a spectrum for each candidate, then compare it with the measured spectrum. A high similarity is evidence for the candidate.
- **Why it can help**: like fragmentation, it separates isomers. It is more accurate than bond cutting, because it learned real fragmentation patterns.
- **What it costs**: a GPU and minutes per molecule. The public notebooks limit it to the top 40 candidates per molecule.

**8. A board check for each step**

- **The lesson**: the benchmark said +0.3 for the ranker and +0.04 for the prior. The board gave much less each time. The benchmark's molecules are library molecules. The hidden test's class-2 molecules are not.
- **The rule**: each new component gets one board submission before we build the next one on it. The benchmark still goes first, because it is free and it catches errors. But the benchmark alone does not decide any more.

**The two orders, in one sentence each.** The first order builds the combiner first (the trees), then adds evidence to it (fragmentation, analogues). The second order builds the missing evidence first (the PubChem channel with its gate, the better prior, analogues), then the combiner. The second order is safer after the prior's board result, because it adds evidence that the board can measure, and because the trees have little to combine until that evidence exists.

## Where main stands (31 October 2026)

Everything below is on `main` (merge commit `60a9a27`) and pushed to `origin/main`.

- **Items 1 and 2 are done.** The user chose to build them first, with XGBoost as the tree library
  (`xgboost==3.4.1`, added to `pyproject.toml` and `uv.lock`), a fresh review before any submission, and one
  submission only if a rule written before the runs held (`docs/merges/merge_reranker.md`, section 4). The build is
  `predict/fragments.py` (the fragmentation feature), `predict/rerank.py` and `predict/rerank_model.json` (the
  trees, exported to JSON and evaluated with numpy, so the kernel needs no XGBoost), the method `merge_rerank` in
  `predict/merge.py`, the table and model scripts `benchmark/rerank_features.py`, `benchmark/merge_rerank.py` and
  `benchmark/merge_rerank_tables.py`, the records `results/merge/reranker.json`, `rerank_features.json` and
  `rerank_runs.json`, and the section "The tree re-ranker and the fragmentation feature" of
  `results/merge/README.md` (choices 63 to 83 record every decision, the review's fixes among them).
- **The chosen model**: `rank:ndcg` with the molecule as the query group, class-2 rows weighted 2:1 against the
  four class-1 conditions, depth 4, 349 rounds; the full re-rank of S4's first 100 candidates (variant A). On the
  benchmark, paired against S4: tier 1 +0.018 [+0.015, +0.022] at the 20/40/40 mix (class 2 +0.051, class 1 −0.011),
  tier 2 out of fold +0.042, the np slice +0.068, the re-tiered would-be-A group +0.097 and would-be-B +0.025. The
  fragmentation feature alone is worth about +0.005 out of fold; S4's rank, the PubMed term of the prior and the
  ranker score carry most of the model.
- **The board**: S5 `merge_rerank` scored **0.280** (kernel version 9, submission 57839390; `results/kaggle/v9`,
  `results/kaggle/README.md`, "The reading of 31 October 2026"): +0.027 over S4 and +0.037 over S0. This time the
  benchmark transferred: the class-2 part of the gain is about +0.03, a per-molecule gain near 0.1 at the probes'
  class shares, between tier 1's and tier 2's readings. The membership features were excluded and the re-tiered
  groups gained, so the gain is not the benchmark's library-molecule artefact.
- **Scores so far**: `cosine_padded` 0.169, `router` 0.160, the first pipeline 0.219, S0 `merge` 0.243, S1 0.233,
  S3 0.225, S2 0.104, S4 `merge_prior` 0.253, S5 `merge_rerank` 0.280. The public pipeline is at 0.477 and the
  leader at 0.517.
- **Packaging**: the big dataset `mass-spec-pipeline` v3 (6.4 GB) is unchanged since S0; code changes go through
  the small private dataset `mass-spec-code` (v2 for S5; `deploy.kaggle build-code`, `upload --code`), which
  uploads in under a minute. A kernel run takes about 17 minutes on Kaggle's 4 CPUs.

## What is next (the author's order)

1. **A class-1 guard** (not in the list above; recorded by the builder and the reviewer): keep a library leader with a
   very high mean cosine at rank 1 instead of letting the trees move it. Costs nothing on class 2 by construction and
   recovers the −0.045 that S5 gave back on the np slice's class 1. Choose the cosine threshold on tier 2, read on tier
   1, one submission. A tier-blind model (no tier flags; would-be-B +0.051 on the benchmark) is the second candidate.
2. **Item 4, the gated PubChem channel**, read on the re-tiered groups (item 6) before it costs a submission.
3. **Item 3, analogue propagation**, as new evidence for the trees.
4. **Item 5, substance-record counts**, and **item 7, forward simulators**, as features, each measured first.
5. **Item 8 stands**: one board submission per component, before the next is built on it.

Rules unchanged: never a devbox; nothing on Modal without the user; never push to Kaggle until the user says so;
every number in a README from a committed file; fit on tier 2, read on tier 1, and read on the re-tiered groups
whenever a change touches tier B or documentation.

## For cloud agents (31 October 2026)

- `docs/rankers/ranker_tierb_negatives.md`: the spec for retraining the ranker with tier-B hard negatives (`final30B`), with
  the decision rule written before the run.
- `docs/workflows/cloud_bootstrap.md`: what a fresh cloud session fetches from the Modal volume, what it rebuilds, and the
  verification gate it must pass before any new number is trusted.
