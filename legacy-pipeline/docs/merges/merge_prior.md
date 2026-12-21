# The merge with a documentation prior (30 October 2026)

The four submissions of `docs/merges/merge_build.md` scored 0.243 (S0), 0.233 (S1), 0.225 (S3) and 0.104 (S2)
(`results/kaggle/README.md`, "The readings"). The ranker works on the hidden test (S1 − S2 = +0.129) and the pool
covers about half of its molecules, so a perfect order would score about 0.55; the public notebooks at 0.477 and the
leader at 0.517 sit inside that ceiling. They order the candidates better, and the one ingredient they share that we
lack is a **documentation prior**: `pop = ln(1 + PubChem substance records) + ln(1 + PubMed articles)`, used as
`z(ranker score) + 0.15 · pop` to re-order every candidate list (the public pipeline's history: a gated PubChem channel
0.358, plus this prior 0.456, plus a neural fusion 0.466, plus a fragment check 0.477). Our benchmark's "gain over
blind" discipline treated such priors as confounds; on this test, being a documented molecule is evidence.

Measured on our own feature tables (class-2 windows of the merge, `build/merge/features_t{1,2}.parquet` and
`features_t1_AB.parquet`, with `pop = log1p(pmid_count) + log1p(patent_count)` from `build/pool/pool.parquet`; the
script is in the session's scratch, to be redone as a committed script by this work):

| set | ranker alone | prior alone | z(ranker) + 0.15 · prior |
|---|---|---|---|
| tier 1, np slice | 0.519 | 0.735 | 0.857 |
| tier 1, all | 0.543 | 0.393 | 0.623 |
| tier 2 | 0.540 | 0.412 | 0.627 |
| tier 1 on tier A + B (tier-B scores × 0.6 before z) | 0.474 | 0.380 | 0.555 |

The np numbers are optimistic (benchmark molecules are library molecules, hence documented), but the public panel of
250 natural products shows the same (the prior alone at 0.80 among same-formula PubChem candidates), and the hidden
test is confirmed and hypothesised natural products.

## What to build

1. **The prior** in `predict/merge.py`, a new method name `merge_prior` (S4): S0's order with the window candidates'
   combined ranker score replaced by `z(score) + λ · pop`, where `score` is the adduct-weighted mean cosine with the
   tier-B factor 0.6 applied first, `z` standardises over the molecule's window (mean and standard deviation of the
   candidates' scores; a standard deviation of 0 or a window of one gives z = 0), and `pop = log1p(pmid_count) +
   log1p(patent_count)` from the pool (missing counts count as 0; both columns exist in `build/pool/pool.parquet`;
   `pool/windows.py` and the tier-A cache must carry them, so extend the cached columns and the dataset's
   `pool.parquet`). Library hits keep S0's rule (mean cosine at or above 0.7 first, in cosine order). Also the fill:
   S0 never reaches its 10 ppm tier-A fill because a tier A plus B window always fills 25 slots; score the 10 ppm
   tier-A candidates inside the order instead (the build agent's finding, worth about +0.006), if that is a small
   change; otherwise leave it and say so.
2. **λ chosen on tier 2, read on tier 1**, from the feature tables (seconds per point): λ in 0.05, 0.10, 0.15, 0.20,
   0.25, 0.35, 0.50; the selection by the 20/40/40 mix with class 1 from the `class1` condition and class 2 from
   `class2`; report tier 1 at the chosen λ (overall, np slice, linked subset, the k conditions) next to the even mix's
   choice. Write the script as `benchmark/merge_prior.py` and its output to `results/merge/prior.json`; add the table
   to `results/merge/README.md` under a new section "The documentation prior". Expect λ near 0.10 to 0.15.
3. **The end-to-end benchmark** of `merge_prior` through `benchmark/baselines.py` on both tiers and all six conditions
   (tier A plus B, as S0), recorded like the others, with the paired difference against S0 (`merge@poolAB`) per
   condition and the mixes; the rows added to `benchmark/README.md` and to "The method end to end".
4. **Package and submit once.** The code and the parameters change, and the dataset's `pool.parquet` gains two
   columns, so a new dataset version is needed; prefer the cheaper path if it is simple: a second small private
   dataset `mass-spec-code` holding `code.zip`, `merge_params.json` and a small `pool_counts.parquet`
   (`molecule_key`, `pmid_count`, `patent_count` for tiers A and B, read by the method when present), attached to the
   kernel next to the big dataset, so that code changes stop re-uploading 6.4 GB; otherwise a full new version
   (about 1.5 hours). Then `dry-run` for `merge_prior` (the placeholder must still score 1.0: the library hits stay
   first), `push`, `submit --wait`, `record`, and the score with its reading (S4 − S0 against the benchmark's paired
   expectation) in `results/kaggle/README.md`. Exactly one scored submission; a second only if the first run errored
   before producing a score.

## Rules

Those of `docs/merges/merge_build.md` section 5, with the branch `merge-prior` created from `main` (which holds the build),
Kaggle authorised for exactly the one submission above, and no other change to the method's settings (cutoff 0.7,
5 ppm, the adduct weights, the tier-B factor 0.6). Never a devbox; nothing on Modal; never `git push`;
`.venv/bin/python -I`; no new dependency; nothing committed under `data/` or `build/`; the commit identity and the
`Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>` line; every README number from a committed file; the full
test suite passing before each code commit; decide and record rather than ask.

Report back with: the λ table (tier 2 and tier 1, overall and np, both mixes) and the chosen λ; the end-to-end
benchmark rows of `merge_prior` next to S0 with the paired differences; the packaging path taken and its upload
time; the kernel's run time; the public score and its reading; the commits; every deviation; what you would do next.
