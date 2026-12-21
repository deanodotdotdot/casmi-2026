# Pipeline stages: what each one needs

What it takes to run each stage of the pipeline, where its inputs come from, what it costs, and which inputs the
remote box holds (5 November 2026). Sizes are of the full outputs. Timings name their source; timings recorded
before 5 November 2026 were measured on the retired laptop ([operations](local-operations.md#machines)).

| Stage | Command | Needs (← producer) | Writes | Full size | On the remote | Cost (source) |
|---|---|---|---|---|---|---|
| Raw data | `scripts/download_raw.py [--only NAME]`; competition files with the Kaggle CLI | the internet | `data/<source>/` with `SOURCE.md` | 31 GB (pubchem_extras 10, tims_bench 8.5, competition 2.8, dreams 1.3, coconut 0.9) | competition and coconut only | unmeasured |
| Cleaning | `clean/clean_source.py <source>` (train with `--processes 10`), then `clean/combine.py` | `data/*` (24 sources plus train) | `build/clean/combined.parquet` and per-source tables | 4.2 GB (combined 1.4) | `combined.parquet` | train 3 min ([results/clean](../../../results/clean/README.md)); the rest unmeasured |
| Candidate pool | `benchmark/pool.py`, `pool/pubchem.py`, `pool/build.py` | COCONUT, combined; `data/pubchem_extras`, `pubchem_links`, `pubchemlite`, `chebi`, `norman_susdat` | `build/pool/pool.parquet` | 5.4 GB (pool 2.6) | `pool.parquet` | about 10 min, tens of minutes and a few minutes (the scripts' docstrings) |
| Formula stage (development only, 9 November 2026) | from the repository root, not from this directory: `pipeline/formula/stage.py --spectra build/benchmark/tier1_queries.parquet --out build/formula/tier1 --exclude legacy-pipeline/benchmark/frozen/final_slice_t1.txt`, the same for tier 2; then `pipeline/formula/recall.py --tier N --stage build/formula/tierN` | the benchmark query tables (← Benchmark tables); no pool, no library | `build/formula/tier{1,2}/formulas/part-*.parquet`, `molecules.parquet` and `record.json`; the readings in `pipeline/results/formula/` | tier 1 0.5 GB (15.8 M rows), tier 2 4.5 GB (156 M rows) | yes | 4 s and 19 s on 32 processes ([results/pool/formula](../../../pipeline/results/formula/README.md)); not part of serving |
| Benchmark tables | `benchmark/build.py`, `benchmark/peak_hash.py` | combined, `benchmark/frozen/`, COCONUT, the competition test file's schema | `build/benchmark/tier{1,2}_*`, `peak_hash`, `peak_twins`; the scorer's `key_cache` builds itself | 1.0 GB | yes, with the champion's pinned bytes | 35 s and 42 s on the remote ([bootstrap run](../../results/bootstrap/2026-11-05_linux.json)) |
| Ranker | `modal run ranker/modal_app.py --preset …`; `ranker/embed.py`; `ranker/score.py` | combined, pool, `ssl_model.ckpt` (all on the Modal volume) | `build/ranker/checkpoints/<run>/best.pt`, `pool_A_embeddings.npy` | 16 GB (checkpoints 8.3, three embedding sets 2.2 each) | `final`, `final30`, the pinned embeddings | training 2,967 s on one A100 (`results/ranker/final30.json`); embed 141 s, score 584 s (tier 1) and 1,445 s (tier 2) on the remote |
| Merge tables and features | `benchmark/merge_features_ab.py`; `benchmark/rerank_features.py --top 300 [--retier-t1 …]` | the tier tables, pool, embeddings, fingerprints, key cache | `build/merge/features_t{1,2}_AB`, `rerank_t{1,2}[_retier_*]_top300` | 9.8 GB | the champion's tables (`rerank_t1_*_top300`, `rerank_t2*`, `features_t1_AB`); the query-embedding caches `query_embeddings_t1.npy` and `query_embeddings_t2.npy` (tier 2's published 6 November 2026, [record](../../results/bootstrap/2026-11-06_query_embeddings_t2.json)) | features 262–626 s per tier (laptop logs); `rerank_t1_top300` 180 s on 12 processes ([perf](../../results/rankers/perf/README.md)) |
| Extra scorer tables | `rankers/score.py --scorer {frag2,glacier,analogue,poolstruct} --tier … [--retier --variant …]` | the rerank tables, pool, combined, twins; `glacier_msg.ckpt` (Zenodo 23303289), analogue structures, `predict/scorers/frag2_losses.json` | `build/rankers/<scorer>/scores_*.parquet` | 27 GB (perf runs 11 of it) | the champion's score tables (GLACIER's recomputed on the remote, below), fold tables, the scorers' `kaggle_dataset` assets, GLACIER's laptop simulation cache (1.2 GB) and the remote's own (`sim_cache_remote`, 674 MB) | per table in its sidecar JSON (e.g. analogue about 200–250 s per tier-2 condition); a cold GLACIER pass is 251,612 simulations, 1,215 s under the laptop's 12x1 layout ([perf](../../results/rankers/perf/README.md)) |
| Re-ranker fit and export | `rankers/stack.py --scorers … --export --register` | the tier-2 tables, score tables and fold tables | `predict/rerank_model_*.json`, a variant in `predict/merge_params.json` (committed) | small | the committed models | 455 s at 12 threads (`results/rankers/combined3_regroup_top300_poolstruct/stack.json`) |
| Staged dev comparison | `lab run --experiment experiments/champion-pipeline.json` | the published baseline bundle and its sources (below) | private stage store | bundle 1.8 GB | yes, against a baseline rebuilt on the remote ([remote baseline](../../results/bootstrap/2026-11-05_remote_baseline.json)) | 174 s cold on the remote; 101 s on the laptop ([pipeline timings](pipeline-timings.md)) |
| Serving | `.venv/bin/python -I predict/run.py --method …` | combined, pool, ranker checkpoint and embeddings, the scorers' assets | `submission.csv` | | yes | placeholder 588 s on the remote with every core, MRR 1.0 ([full run](../../results/bootstrap/2026-11-05_linux_full_run.json)); 5,790 s on Kaggle, v16 ([perf](../../results/rankers/perf/README.md)) |
| Kaggle | `deploy/kaggle.py build`, `build-code`, `dry-run`, `upload`, `push`, `submit`, `record` | combined, pool, `final30`, embeddings, wheels | `build/kaggle/` | 13 GB | not built: `build` rebuilds it from the inputs above | dry run 1,010–1,078 s for the champion family on 4 CPUs, laptop ([results/kaggle/dry_run.json](../../results/kaggle/dry_run.json)) |

GPU work runs on Modal; everything else runs on the remote. The remote holds what the champion's comparison, its
serving path and a Kaggle build need. Rebuilding the merge and scorer tables for other variants, or cleaning and
the pool from raw data, first needs those stages' inputs: download the raw sources with `scripts/download_raw.py`
and rebuild the tables with the commands above.

## Rebuilt or copied

A rebuilt artifact reproduces the scores but not always the bytes. On the remote, a rebuilt `tier1_answers.parquet`
differed from the pinned one in the last bit of `exact_mass`, `peak_twins.parquet` records its own table's
modification time, and a rebuilt `pool_A_embeddings.npy` hashed differently; all three still gave the committed scores
([bootstrap run](../../results/bootstrap/2026-11-05_linux.json)). `champion.json` pins exact bytes, so the full
`lab doctor` and bundle publication need the pinned copies, which is what the remote now holds. The pinned
`peak_twins.parquet` and `peak_hash.parquet` are stamped with the pinned `combined.parquet`'s modification time
(`1793230463801730660` ns), which the remote's copy carries; the twin readers refuse a cache stamped with another
table's.

GLACIER's tables are the exception: its simulations differ across machines, so on 5 November 2026 the champion's
five GLACIER tables were recomputed on the remote with its own simulation cache and `champion.json` now pins those
([comparison](../../results/bootstrap/2026-11-05_glacier_tables.json): same rows, keys and `glacier_n`; 18–31% of
rows differ in the cosine features, by at most 0.062 in `glacier_cos`). The laptop-built tables are kept in
`build/rankers/glacier/laptop_2026-11-03/`.

## The champion graph on the remote

Since 5 November 2026 the baseline bundle is relocatable: bundled files are relative to the bundle's directory,
its external sources (library, pool, twins, GLACIER checkpoint, analogue structures, frag2 losses) are relative to
the input root, and the committed pointer `results/stages/bundles/published.json` is relative to the checkout. On
5 November 2026 the champion's GLACIER tables were recomputed on the remote and the bundle was republished there from
them (`9f91b972…`, 1.9 GB in `build/lab/bundles/`); the laptop tables are kept in
`build/rankers/glacier/laptop_2026-11-03/`. The bundle and every file `champion.json` and
`results/stages/bundles/source-bindings.json` pin (118 files) are on the remote and match their pins, and the full
`lab doctor` passes there (71 checks). `lab run --experiment experiments/champion-pipeline.json` gives the
same n in every group as the laptop baseline `results/stages/champion/evaluation.json`, and baseline MRR lower by
0.0010 (class1_refs), 0.00001 (class2_A), 0.0022 (class2_B), 0.0006 (regrouped_kept) and 0.0006
(regrouped_resampled) ([remote baseline](../../results/bootstrap/2026-11-05_remote_baseline.json)). Before the
recomputation the laptop-built bundle reproduced all 35 numbers of that file
([full run](../../results/bootstrap/2026-11-05_linux_full_run.json)). A bundle's identity includes the environment it
was published in, so a bundle published elsewhere gets a new identity and a new pointer.
