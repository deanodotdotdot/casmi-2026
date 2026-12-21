# The legacy pipeline

Everything built up to 9 November 2026: the library search, the candidate pool, the contrastive ranker, the extra
scorers and the re-ranker, the offline benchmark, the lab tooling, the Kaggle deployment and the champion submission,
with the documentation, results and tests that belong to them. It was moved here unchanged on 10 November 2026, when
the new pipeline started in [`pipeline/`](../pipeline/README.md). The competition, the data folder and the facts about
identity, the scorer and the adducts are described in the [repository README](../README.md).

**This is an archive, not a working tree.** The code, documentation, recorded configurations and pinned records were
moved without being rewritten, so every path inside them is still written relative to the old repository root, which
is now this directory. The code expects `data/`, `build/`, `clean/`, `.venv`, `pyproject.toml`, `uv.lock` and
`other_data.md` beside it; they are at the repository's top level, one directory up, and nothing here links to them.
The commands in these documents therefore do not run in place. To run the legacy pipeline as it was, check out the
last commit before the move, `c7c1be7`.

Where the things this pipeline shared with the rest of the repository are now:

- The data scripts (`download_raw.py`, `peak_stats.py`, the audits and the cleaning measurements) are in the top-level
  [`scripts/`](../scripts); `scripts/` here holds the ones that belong to this pipeline.
- The cleaning package is [`clean/`](../clean), with its results in [`results/clean/`](../results/clean/README.md) and
  its tests in `../tests/`.
- The mass → formula stage and its scorer, which began here as `pool/formula/`, are
  [`pipeline/formula/`](../pipeline/formula/README.md).
- The dev tiers that `benchmark/build.py` built stay in the top-level `build/benchmark/`, where the new pipeline reads
  them, and the held-out list it must not use is `benchmark/frozen/final_slice_t1.txt` here.

The repository was reset on 23 October 2026. The first pipeline (library cosine search, a fingerprint MLP
and a calibrated merge) scored 0.219 on the public leaderboard against 0.504 for the best team; it is kept in
git history at commit `39eb0da` and snapshotted at `4de5127`. The restart begins with a known-compound
searcher built on every public spectral library we can use.

## Layout

```
benchmark/      The offline benchmark: test-like query sets cut from the cleaned table (timsTOF tier, off-instrument
                tier), the three novelty-class conditions made by hiding, the competition's scorer, a runner with
                bootstrap intervals, and the anchors (predict's methods run under every condition); benchmark/README.md.
                Scores go to results/benchmark/.
predict/        The prediction path: the library index and exact cosine (search.py), the ranked candidate lists per
                molecule (methods.py: precursor_count, formula_random, cosine_library, cosine_padded, router), the
                submission format (submission.py) and the entry point (run.py: raw test spectra in, submission out).
                The notebook and the benchmark run this same code. scripts/placeholder_answers.py recovers the
                placeholder test file's answers so the whole path can be checked end to end.
pool/           The candidate pool: COCONUT, the library's molecules and PubChem in two tiers (A: linked to biology
                through organism, pathway, metabolite-database, PubChemLite, ChEBI or NORMAN records; B: the rest of
                PubChem in the test's mass range), one row per InChIKey first block, sorted by mass
                (build/pool/pool.parquet). results/pool/README.md has the coverage of test-like molecules per tier and
                the crowding of a 5 ppm window.
ranker/         The class-2 candidate ranker: a spectrum encoder initialised from DreaMS (condition tokens, extended Fourier
                range, freezing regimes) and a fingerprint encoder trained into one space with InfoNCE, pool-window isomers as
                hard negatives, the presets E0..E4, a smoke run, and the scoring of a checkpoint on the benchmark's class-2
                condition (ranker/README.md; the decisions in docs/rankers/class2_ranker.md, the plan in docs/rankers/class2_ranker_plan.md).
rankers/        The rankers harness: extra candidate scorers (predict/scorers/) beside the contrastive model, their benchmark
                score tables, the standard report, the stacked test into S5's re-ranker, the skew check and the Kaggle lock
                (rankers/README.md).
lab, labtools/  Local evaluation and isolated scorer runs, with content manifests and immutable publication.
suites/         Versioned local evaluation policies; experiments/ holds candidate and baseline configurations.
deploy/         Kaggle mechanics: dataset build and upload, kernel push per method, submission, record (deploy/README.md).
results/kaggle/ The record of each submission: run log, timings, manifest, submission file, scores.
docs/           Knowledge map (docs/README.md): workflows/ for operating procedures, rankers/ and merges/ for
                design and decisions, evaluation/ for measurement policy, and handoff/ for dated session briefs
                and their prompts. Package commands and measured results stay beside their code and in results/.
```

The [knowledge map](docs/README.md) explains the documentation tiers and links to each topic and its evidence.
For new agent experiments, start with the [local experiment workflow](docs/workflows/experiments.md).

## Rules

[POLICY.md](POLICY.md) is the policy this pipeline was built and submitted under. Start agents working on it with
[AGENTS.md](AGENTS.md) and the [role-specific startup guides](docs/agents/README.md).
