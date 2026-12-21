# Submitting to Kaggle

Current repository policy is centralized in [POLICY.md](../POLICY.md); this page documents procedures and evidence.

The competition is notebook-only, offline, 9 hours. A submission is therefore a Kaggle notebook that runs
`predict.run` on `/kaggle/input/competitions/<competition>/test.parquet` (the hidden test replaces the placeholder
when Kaggle re-runs the notebook for scoring) with everything it needs attached as a private dataset.

`python -m deploy.kaggle <command>` does the packaging and the submission; `deploy/notebook.py` is the kernel.
Both are thin: the prediction path is `predict/` (see its README section in the top-level README), unchanged
between the benchmark and the notebook.

## What goes to Kaggle

| Where | What |
|---|---|
| dataset `<user>/mass-spec-pipeline` (private) | `library.parquet`: the cleaned library's search columns (`molecule_key`, `adduct`, `precursor_mz`, peaks) from `build/clean/combined.parquet`; `pool.parquet`: `molecule_key`, `smiles`, `exact_mass`, `tier` of `build/pool/pool.parquet`, tiers A and B (93 M rows), written row group by row group so that the file's mass order, its 89 row groups and their `exact_mass` statistics are kept (`pool/windows.py` reads only the row groups that meet a window); `pool_A.parquet`: the ranker's tier-A cache (`build/ranker/pool_A.parquet`, the rows the precomputed embeddings belong to); `ranker.pt`: the ranker checkpoint `final30`; `pool_A_embeddings.npy` and `pool_A_embeddings_keys.parquet`: its precomputed tier-A structure embeddings (float16) and their key index, whose metadata carries the structure encoder's digest; `code.zip`: the `.py` files of `predict/`, `clean/`, `ranker/` (without `modal_app.py` and the benchmark tools) and `pool/` (`__init__.py`, `windows.py`), plus `predict/merge_params.json`; RDKit 2026.3.3 Linux wheels for Python 3.11, 3.12 and 3.13 (the kernel installs one only if the image has no RDKit); `manifest.json` with the git commit, row counts, file list, sizes and the structure digest. 6.4 GB in all for the merge (1.45 GB before it) |
| dataset `<user>/mass-spec-code` (private, from 30 October 2026) | the small second dataset, built by `build-code`: `code.zip` (as above), `merge_params.json` (`predict/merge_params.json`), `pool_counts.parquet` (`molecule_key`, `pmid_count`, `patent_count` of the pool's tiers A and B, the 2,430,711 keys with a count above 0, 24 MB: `merge_prior`'s documentation prior; from 31 October also `n_taxa`, for `merge_rerank`, and the 2,549,554 keys with any of the three above 0, 26 MB) and `code_manifest.json` (the git commit, the files, the parameters' and the re-ranker model's sha256). `code.zip` also holds `predict/rerank_model.json` (`merge_rerank`'s trees, read with numpy) and XGBoost's own `predict/rerank_model.xgb.json` (the fallback, unused by the method). When it is attached the kernel takes the code, the parameters and the counts from it, so that a change to the code or the parameters uploads a few MB instead of the 6.4 GB above |
| kernel `<user>/mass-spec-submit` (private) | `notebook.ipynb`, one cell: `deploy/notebook.py` with `METHOD` set by `--method`; sources: the competition, the dataset and, once `build-code` has run, the code dataset; internet off, no GPU |

The cosine methods do not import RDKit (every guess is a stored SMILES, deduplicated by metric key). The merge methods
(`merge`, `merge_tierA`, `merge_nolib`, `merge_random`, `merge_prior`, `merge_rerank`; `predict/merge.py`) do: the tier-B candidates
are fingerprinted at prediction time, and `merge_rerank` fragments its first 100 candidates per molecule (`predict/fragments.py`). The kernel unpacks `code.zip` (the code dataset's when it is attached, found by
its `code_manifest.json`) into `/kaggle/working/code` (writable, so numba can cache the compiled matching loop), copies
the data files it needs to local disk outside the working directory (`/tmp/mass-spec-data`; falling back to
`/kaggle/working/data`, deleted after the run, when `/tmp` lacks the space), and runs `python -m predict.run --method
<METHOD>` there with `PYTHONPATH` set; for a merge method with the checkpoint, the embeddings, the tier-A cache, one
process and one torch thread per CPU and, from the code dataset, `--merge-params` and `--pool-counts`. torch comes from Kaggle's
image (2.11.0 in v1's log); the ranker's modules import nothing beyond torch, numpy and pyarrow at module level.

## Steps

```sh
uv tool install kaggle && kaggle auth login     # once; accept the competition rules on the website
python -m deploy.kaggle build --method cosine_padded   # build/kaggle/dataset and build/kaggle/kernel
python -m deploy.kaggle build-code --method merge_rerank  # build/kaggle/code_dataset: code, parameters, pool counts (seconds)
python -m deploy.kaggle dry-run [--methods M ...]   # optional (POLICY.md): the notebook in a fresh venv against a /kaggle-shaped tree; scores the placeholder
python -m deploy.kaggle upload                  # create the dataset or add a version; waits until ready
python -m deploy.kaggle upload --code           # the same for the code dataset
python -m deploy.kaggle push --method cosine_padded    # run the kernel on the placeholder's 40-molecule subset (minutes); waits, downloads log + submission.csv
python -m deploy.kaggle submit -m "message" --wait 7200   # submit that kernel version, wait for the score
python -m deploy.kaggle record                  # results/kaggle/v<version>/ with log, submission, timing, manifest
python -m deploy.kaggle push --method router && python -m deploy.kaggle submit -m "router 0.7" && python -m deploy.kaggle record
python -m deploy.kaggle submissions             # scores so far
```

`build` needs `uv` (RDKit wheel download via `uvx pip download`) and the cleaned library and pool on disk. Rebuild
and re-upload the big dataset after a change to the library, the pool or the ranker's files; after a change to
`predict/`, `clean/`, `ranker/`, `pool/windows.py` or the parameters, `build-code` and `upload --code` are enough;
`push` alone after a change to the notebook or the method. One kernel version is one submission: the two methods are
two pushes. Under `python -I` (the project's rule) the module form does not find the package; run
`.venv/bin/python -I deploy/kaggle.py <command>`, which puts the repository on the path itself.

**The submission gate** is POLICY.md's "Before a Kaggle submission": the kernel's own placeholder score (printed by `push`, which downloads and scores the output) is the check, and the local dry run is optional. `push` needs only the kernel directory and the code dataset, not `build`'s 13 GB dataset tree.

**The run a push starts predicts only 40 placeholder molecules** (from 6 November 2026). The kernel recognises the
placeholder by its sha256 (`data/competition/SOURCE.md`) and predicts the 40 molecules of the local subset check
(`rankers/perf/serve.py subset --n 40 --seed 0`, 130 spectra); the other 360 get the one-guess fallback row, so
`submission.csv` keeps the full format, and `placeholder_subset.json` in the output names the predicted ones, which
`output`, `dry-run` and `record` use to score only those. A full placeholder run took 1.6 to 2 hours (v16 5,857 s, v17
7,008 s, `results/kaggle/README.md`) before the scoring run's own 3 hours. Any other test file, such as the hidden test
of the scoring rerun, is predicted in full, so a file the check fails to recognise costs time, never a truncated
submission. What the subset run no longer shows: crashes on the other 360 molecules and the full set's runtime on
Kaggle. `push --full-placeholder` (and `dry-run --full-placeholder`) predicts the whole placeholder when a question
needs those.

**The placeholder is a check, not a measurement.** `data/competition/test.parquet` is 1,213 copies of train's
enveda-180 rows, so its answers are known (`scripts/placeholder_answers.py` writes
`build/predict/placeholder_answers.parquet`) and `dry-run` and `output` score the submission on them: a library
search must put every placeholder molecule's own structure first (MRR 1.0). `merge_nolib` has no library, so its
dry run asserts only a valid row for every molecule and records its MRR. The dry run's venv has the image's packages
(torch 2.11.0 and the wheel's RDKit included); each method's timings and placeholder score go to
`results/kaggle/dry_run.json`. The hidden test is what the leaderboard scores.

**If `submit` fails with 403 Forbidden** while `upload` and `push` worked (as on 2026-10-23), the account is not
eligible to submit rather than the token being wrong: Kaggle requires a verified phone number for competition
submissions and the current rules to be accepted. Open the notebook on the website
(`https://www.kaggle.com/code/<user>/mass-spec-submit`) and use its Submit button once; the dialog names what is
missing. After that, `submit` works from here. If it still fails, log in again with `kaggle auth login --force`,
or create an API token on the Kaggle settings page and save it as `~/.kaggle/kaggle.json`.

## What the runs showed

- 2026-10-23, v1 (`results/kaggle/v1/log.txt`, the first pipeline): Kaggle's image had Python 3.13.15, numpy 2.1.3,
  pandas 2.3.3, pyarrow 23.0.1, scipy 1.16.3, torch 2.11.0 (CPU) and **no RDKit**, so the cp313 wheel from the
  dataset was installed. Inputs are mounted under nested paths: `/kaggle/input/datasets/<user>/<slug>/` and
  `/kaggle/input/competitions/<slug>/`; the kernel locates them by marker file (`manifest.json`, `test.parquet`)
  with a recursive glob. The run took 162 s on the placeholder with 4 CPUs and 2.9 GB peak memory.
- Later runs: `results/kaggle/README.md`. The merge's kernels (v4 to v7, 30 October UTC) took 315 s to 1,523 s on
  4 CPUs with 6.4 GB of data copied to `/tmp` in 60 to 125 s; the tier-B fingerprints and the structure encoder are
  most of the slow ones.
- 2026-10-30, the code dataset `mass-spec-code` (version 1, 24 MB) was created in 41 s (`results/kaggle/code_dataset.json`);
  Kaggle extracted its `code.zip` into `code/`, as it did for the big dataset. Kernel version 8 (`merge_prior`) was the
  first to attach both: it found the code dataset at `/kaggle/input/mass-spec-code` (not under `datasets/<user>/`)
  and ran in 1,592 s, 157 s of it copying the data (`results/kaggle/v8/log.txt`).
- 2026-10-31, `merge_rerank` (S5): the code dataset rebuilt locally (`build-code --method merge_rerank`: `code.zip` 0.42 MB
  with the model JSON, `pool_counts.parquet` 26 MB with `n_taxa`) and not uploaded; its dry run on the placeholder scored
  MRR 0.9975 (hit@1 0.995: two of 400 library leaders at cosine 1.0 moved to second place); the review repeated it at
  commit `bbbb5f3` after its notebook change: the same MRR in 84.5 s, of which 4.0 s for the fragment check of 39,408
  candidates and 0.5 s scoring the trees (`results/kaggle/dry_run.json`). The fresh venv has no XGBoost and needs none
  (the trees are read with numpy); the notebook logs the image's xgboost and scikit-learn versions from their package
  metadata, without importing them next to torch (the review's change), so the next kernel run says whether the
  fallback would be available. No kernel was pushed; before a push, `upload --code` must publish this code dataset
  (the method, its model and the counts' `n_taxa` exist only there).

## Notes

- Everything is private. The dataset licence field is "other": this repository has no LICENSE file yet.
- The kernel runs on CPU: the library search takes seconds per 1,000 spectra, so a GPU buys nothing.
- The leaderboard score is the only number from the hidden test; what the benchmark predicts for a method is in
  `benchmark/README.md`.
