# Bootstrapping a cloud session (31 October 2026, revised 5 November 2026)

What a fresh cloud session needs before it can train, score or benchmark anything, and the checks that say the
bootstrap worked. The repository's large artefacts (`build/`, `data/`) are gitignored; the remote box holds the
working copies and the Modal volume holds the copies that matter for a fresh machine.

## What is where

| artefact | path in the checkout | on the Modal volume `mass-spec-ranker-data` | size |
|---|---|---|---|
| the cleaned spectral table (with `observation_key`, which the benchmark's hiding needs) | `build/clean/combined.parquet` | `combined.parquet` | 1.4 GB |
| the candidate pool, tiers A and B, sorted by mass | `build/pool/pool.parquet` | `pool.parquet` | 2.6 GB |
| the DreaMS checkpoint (training only) | `data/dreams/ssl_model.ckpt` | `ssl_model.ckpt` | |
| the ranker checkpoints | `build/ranker/checkpoints/<run>/best.pt` | `checkpoints/<run>/best.pt` | 425 MB each |
| the fingerprint caches and the tier-A pool cache | `build/ranker/fingerprints/`, `build/ranker/pool_A.parquet` | `fingerprints/`, `pool_A.parquet` | 96 MB (`fingerprints/pool_A.parquet`) |
| the run records | `results/ranker/<run>.json` (committed) | `results/<run>.json` | |
| the benchmark's derived tables | `build/benchmark/tier{1,2}_{queries,answers,meta}.parquet` | not on the volume (rebuilt from the table, below) | 25 MB |
| the benchmark's peak-hash and twin caches | `build/benchmark/peak_hash.parquet`, `peak_twins.parquet` | not on the volume (rebuilt, below) | 64 MB |
| COCONUT 2.0, October 2026 (the benchmark's `in_coconut` set) | `data/coconut/coconut_csv-10-2026.csv` | not on the volume (downloaded, below) | 700 MB |
| the competition files | `data/competition/` | not on the volume (Kaggle, below) | 3 GB |
| the tier-A pool embeddings for the merge | `build/ranker/pool_A_embeddings.npy` + `_keys.parquet` | not on the volume (rebuilt, below) | 2.35 GB |
| the Kaggle datasets (private) | | `mass-spec-pipeline` v3, `mass-spec-code` v2 | 6.4 GB |

## Steps

1. Clone the repository and `uv sync`; use `.venv/bin/python -I`. Check `import modal`, `import xgboost`,
   `import rdkit` (RDKit must be 2026.03.3, the scorer's version). Modal needs `MODAL_TOKEN_ID` and
   `MODAL_TOKEN_SECRET` in the environment (or `modal token new` / `modal token set`). Kaggle is needed once, for the
   competition files: `uv tool install kaggle --with six` (Kaggle CLI 2.2.5 imports `six` without declaring it), then
   `kaggle auth login`.
2. Fetch from the volume (about 5 GB): `modal volume get mass-spec-ranker-data combined.parquet build/clean/combined.parquet`,
   `pool.parquet build/pool/pool.parquet`, `checkpoints/final/best.pt build/ranker/checkpoints/final/best.pt`,
   `pool_A.parquet build/ranker/pool_A.parquet`, `library_keys.parquet build/ranker/library_keys.parquet`, and
   `fingerprints/pool_A.parquet build/ranker/fingerprints/pool_A.parquet` (saves about 20 minutes of RDKit). The
   volume's fingerprint cache was replaced on 5 November 2026 by the laptop's: the 29 October copy held 871,148 of
   `pool_A.parquet`'s 1,140,414 keys, the current one 1,140,408 (sha256 `e3a9c7dc…c8c8215f`; 6 keys have no cached
   fingerprint). Then the inputs that are not on the volume, checked against their `SOURCE.md`:
   - the competition files: `kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p data/competition`,
     unzipped there. `benchmark/build.py` reads `data/competition/test.parquet`'s schema.
   - COCONUT: the zip named in `data/coconut/SOURCE.md` (its URL and sha256), unzipped in `data/coconut/`.
     `benchmark/build.py` reads `data/coconut/*.csv` (`clean.lookup.coconut_structures`) for tier 2's molecules and
     the `in_coconut` flag. The verified run below used this CSV; the pool's `in_coconut` flag is untested as a substitute.
3. Rebuild the benchmark tables: `.venv/bin/python -I benchmark/build.py` (reads the cleaned table, the frozen
   definitions in `benchmark/frozen/`, COCONUT and the competition test file's schema). Then the peak-hash and twin
   caches: `.venv/bin/python -I benchmark/peak_hash.py --processes <n>` (under a minute). `benchmark.conditions.library_mask`
   hides each query spectrum's twins under every condition and refuses to run without `peak_twins.parquet`, so
   `baselines.py`, `merge_features.py` and `ranker/score.py --drop-visible-library` need it. The caches record the
   cleaned table's size and modification time and their readers refuse a cache built from another copy, so rebuild
   them rather than copy them. The scorer's key cache (`build/benchmark/key_cache.parquet`) rebuilds itself with RDKit on first use (an hour
   or two on 12 processes for a full benchmark run).
4. Rebuild the tier-A embeddings: `.venv/bin/python -I ranker/embed.py --checkpoint build/ranker/checkpoints/final/best.pt`
   (minutes with the fingerprint cache from step 2).
5. **The verification gate, before any new number is trusted**:
   - `ranker/score.py --tier 1 --condition class2 --checkpoint build/ranker/checkpoints/final/best.pt --pool-tiers A
     --pool-embeddings build/ranker/pool_A_embeddings` must give `mean` 0.526 and, on tier 2, 0.533, within 0.002 of
     `results/ranker/final30.json`.
   - `benchmark/baselines.py --tiers 1 --conditions class2 --methods merge_prior --pool build/pool/pool.parquet
     --pool-tiers AB --label-suffix @poolAB` must reproduce the committed
     `results/benchmark/merge_prior@poolAB_t1_class2.scores.json` (0.597) within 0.005. Without `--tiers` and
     `--conditions` it runs both tiers under every condition.
   If either fails, stop and find out why before going on. Both commands overwrite committed result files; compare with
   `git diff`, keep the new files outside the repository, then `git restore results/`.
6. Scoring on Modal instead of locally: `ranker/modal_app.py --score` expects the benchmark tables under
   `benchmark/` on the volume; put them there with `modal volume put` after step 3, then
   `modal run ranker/modal_app.py --score --run <run> --tier {1,2}`. The AB readings of `benchmark/merge_tierb.py`
   run locally on the fetched artefacts.

Disk: about 20 GB. Memory: 32 GB or more for the tier A plus B feature tables. Time: one to three hours for the
whole bootstrap, most of it the key cache and the fingerprints.

## Verified run (5 November 2026)

A fresh 32-core Linux machine (Ubuntu 24.04, no GPU) at commit `aba3902` followed these steps with 24 processes in
about 70 minutes. The rebuilt artifacts reproduce the scores but not every byte that `champion.json` pins, so the full
`lab doctor` and the champion graph need the pinned copies ([pipeline stages](pipeline-stages.md#rebuilt-or-copied)).
The benchmark's queries and meta tables matched the laptop's byte for byte, and its answers tables
differed only in `exact_mass` in the last bit (at most 1.1e-13). The ranker scored 0.5265 (tier 1) and 0.5336
(tier 2), and `merge_prior` 0.5970, all within 0.0004 of the committed results. The steps, timings, hashes and
scores are in `results/bootstrap/2026-11-05_linux.json`.
