# The merge: build, benchmark, package and submit (29 October 2026)

The decisions are made; this page is the build brief. It follows `docs/merges/merge_design.md` (the discussion),
`docs/merges/merge_experiments.md` and `results/merge/README.md` (the score-combination experiments), and
`docs/merges/merge_tierb_experiments.md` and `results/merge/tierb/README.md` (the tier-B evaluation). Written for the agent
that builds the method, scores it on the benchmark, packages it and submits the four kernels.

## 0. What the user decided (29 October 2026)

1. **The structure** of `docs/merges/merge_experiments.md` section 1, with step 3 settled as the cutoff rule with the mean
   cosine (`R1_mean` in `results/merge/README.md`): library hits whose mean cosine reaches the cutoff first, then the
   ranker's order, then the other hits.
2. **The pool**: tier A plus tier B with the tier prior 0.6 (`results/merge/tierb/README.md`, T4 and T4b): a tier-B
   candidate's ranker score is multiplied by 0.6 before the sort. The window is 5 ppm (10 ppm paid on tier A alone and
   not on tier A plus B, T5).
3. **The settings**: cutoff 0.7 on the mean cosine (the tier-2 choice at the 20/40/40 mix for "library mean + S1
   adduct weights", `results/merge/experiments.json`, `sweeps`, H; 0.65 at the even mix; both near tier 1's optimum);
   the ranker's spectra combined by the adduct-weighted mean with the weights of `secondary.S1.weights` in that file:
   [M+H]+ 1.0, [M-H]- 1.0, [M+NH4]+ 0.4, [M+CH2O2-H]- 0.3, [M-2H2O+H]+ 0.3, [M+Na]+ 0.2, [M+K]+ 0.2, [M+Cl]- 0.2,
   [M-H2O+H]+ 0.2, [M-H2O-H]- 0.2 (the JSON is authoritative). No demotion, no formula hedging, no calibrated rule.
4. **Four submissions, authorised by the user, in this order and no others**:

   | # | name | what it is | what its difference reads |
   |---|---|---|---|
   | S0 | `merge` | the candidate: library + ranker, tier A plus B with the prior | the score |
   | S1 | `merge_tierA` | S0 without tier B (tier A only, everything else equal) | S0 − S1 ≈ the test's tier-B share × about 0.15 |
   | S3 | `merge_nolib` | S0 without the library (the ranker alone on tier A plus B with the prior) | S0 − S3 ≈ the library's net value on the test; near zero means dense analogues and a higher cutoff |
   | S2 | `merge_random` | S1 with the ranker replaced by a seeded random order of the same tier-A window | S1 − S2 ≈ the share of class 2 in tier A × about 0.36 (the ranker's gain over a random order) |

   Differences below about 0.03 are not legible on the public subset (the two earlier probes differed by 0.009 and
   that was noise). The finals to keep on Kaggle are S0 and S1.
5. Everything is committed on `main` up to this page. The build goes on a branch `merge-build` from `main`; nothing
   is pushed to git; the user merges.

## 1. The method

One method family in `predict/`, written so that the benchmark and the notebook run the same code. Suggested
layout: `predict/merge.py` (the algorithm and its parameters) and the four names registered in
`predict.methods.METHODS` so that `predict/run.py --method`, `benchmark/baselines.py --methods` and
`deploy.kaggle --method` all accept them. Parameters live in a committed `predict/merge_params.json` (cutoff, library
ppm, window ppm, fill ppm, prior, the adduct weights, the library score "mean", the combine "weighted_mean", the
provenance: which experiment chose each value). Per molecule:

1. **Queries.** The raw spectra are cleaned once as `predict/run.py` does (`--cleaned` for the benchmark's query
   sets). Two views of each spectrum: the library search's sparse vector (`predict.search.queries`) and the ranker's
   input dict (`mz`, `it`, `precursor`, `adduct`, `instrument`, `energies`; `ranker.score.load_queries` shows the
   fields; the test file carries `instrument_type` and `collision_energy_ev`, and so do the benchmark's query sets).
   A molecule whose spectra are all unusable gets the fallback guess, as today.
2. **Consensus mass**: the median neutral mass over the molecule's spectra (`predict.methods.rank`).
3. **Library hits**: for each query spectrum the visible library rows with the same adduct within 10 ppm, the exact
   cosine (`predict.search.similarities`); per library molecule the **mean cosine over the query spectra that have a
   row of that molecule** (a spectrum with a row and a cosine of 0 counts as 0; a spectrum with no row of the molecule
   is left out of the mean). Reproduce exactly what `benchmark/merge_sweeps.py` `with_library_score(..., "mean")`
   computed from the feature table, and say so in the docstring. Keep the best cosine and the counts in the record.
4. **The window**: the pool rows within 5 ppm of the consensus mass. Tier A from the cached tier-A table and the
   precomputed embeddings (`predict/ranker.py`); tier B through `pool/windows.py` (the streaming reader), RDKit
   fingerprints (`ranker.structures`) and the structure encoder (`ranker.embed.embed_structures`), in batches, as
   `benchmark/merge_features_ab.py` does; candidates without an embedding are skipped. On the benchmark the tier-B
   fingerprint caches `build/ranker/fingerprints/pool_B_t{tier}.parquet` already exist; reuse them.
5. **Ranker scores**: one cosine per spectrum and candidate from the query embeddings; combined by the weighted mean
   `Σ w_a · s / Σ w_a` with the adduct weights (an adduct outside the table gets weight 1.0 and a log line).
6. **The tier prior**: tier-B candidates' combined scores multiplied by 0.6.
7. **The order**: hits with mean cosine at or above the cutoff, by cosine descending; then the window candidates by
   combined score descending (stable ties by key); then the remaining hits by cosine; a hit that is also a window
   candidate appears once, at the better of its two positions; duplicates removed by metric key; cut at 25.
8. **Fill**: when fewer than 25, the 10 ppm window's candidates not yet listed, by combined score (tier B with the
   prior); when nothing remains, the fallback guess. The strict writer is unchanged.
9. **Variants**: `merge_tierA` (step 4 without tier B); `merge_nolib` (steps 3 and the hit positions of 7 skipped);
   `merge_random` (tier A only; step 5 replaced by one seeded permutation of the window per molecule, from
   `np.random.default_rng(0)` consumed in molecule order, as `formula_random` does). Forbidden keys (class 3 on the
   benchmark) are never proposed, as in `rank`.

Tests in `tests/test_merge_method.py` on the hand-written library and pool of `tests/test_predict.py`: the order of
each step with a tiny fake ranker (a callable returning fixed cosines), the hit also in the window appearing once,
the cutoff, the prior, the fill, the fallback, the variants, the parameters file read once, and the end-to-end CLI
writing a valid submission for every molecule. The full suite must pass.

## 2. The benchmark

Run the four methods through `benchmark/baselines.py` on both tiers and all six conditions, on the tier-A-plus-B pool
for S0 and S3 and on tier A for S1 and S2 (`--pool build/pool/pool.parquet --pool-tiers AB|A`, the labels suffixed
`@poolAB` / `@poolA` as the anchors are). The ranker needs a hook in `baselines.py` (`--checkpoint`,
`--pool-embeddings`, the tier-B path) and should embed each tier's query spectra once and cache them
(`build/merge/query_embeddings_t{tier}.npy` exists). Expected cost: minutes per tier for the ranker, about 25 s per
condition for the search, plus the tier-B path from the caches.

**Checks before anything is reported**: the end-to-end S1 numbers on tier 1 must reproduce the feature-table
reading of the same configuration ("library mean + S1 adduct weights" at cutoff 0.7, 5 ppm, in
`results/merge/experiments.json` under `sweeps`, H) within 0.005 on class 1 and class 2, and S2's class-2 number must
sit near `formula_random@poolA`'s 0.143; S0's class-2 reading against `results/merge/tierb/experiments.json`
(`t4b_merge`, the R1_mean rows with g 0.6, which were read with the 346 would-be-B answers re-tiered: the plain
benchmark run keeps them as tier-A rows, so state which reading is which). If a check fails, find the cause before
going on.

Record: `results/benchmark/merge*_t{tier}_{condition}.scores.json` as for the anchors; the anchor tables of
`benchmark/README.md` gain the four rows; a section "The method end to end" in `results/merge/README.md` with the
per-condition tables, the mixes (`benchmark/run.py --mix`), the np slice and the linked subset on tier 1, and the
paired differences S0 − S1, S1 − S2, S0 − S3 on the benchmark (so that the leaderboard readings have a benchmark
expectation next to them). Add a dated correction at the top of the gate table in `docs/merges/merge_design.md`: its
confident counts are overstated by about 8 % (the cause is in `results/merge/README.md`, "Sanity checks"); the
conclusions stand.

## 3. Packaging

`deploy/` builds and uploads the dataset and pushes the kernel (`deploy/README.md`, `deploy/kaggle.py`,
`deploy/notebook.py`); extend it, do not replace it. What the dataset must hold:

| file | source | size |
|---|---|---|
| `library.parquet` | the search columns of `build/clean/combined.parquet`, as today | 1.3 GB |
| `pool.parquet` | `molecule_key`, `smiles`, `exact_mass`, `tier` of `build/pool/pool.parquet`, **tiers A and B, in the file's mass order with its row groups and statistics kept** (the reader depends on them: check `write_parquet_subset` preserves order and writes row groups of about a million rows with statistics; if it does not, write the subset with `pyarrow.parquet.ParquetWriter` row group by row group) | about 2.2 GB |
| `ranker.pt` | `build/ranker/checkpoints/final/best.pt` (`final30`) | 425 MB |
| `pool_A_embeddings.npy`, `pool_A_embeddings_keys.parquet` | `build/ranker/` | 2.35 GB |
| `code.zip` | `predict/`, `clean/`, `ranker/` (the vendored DreaMS layer code is MIT), `pool/` (`__init__.py`, `windows.py`), `predict/merge_params.json` | small |
| RDKit wheels, `manifest.json` | as today | |

About 6.3 GB in all against 1.45 GB today. Upload is one dataset version. If Kaggle refuses the size, split the
embeddings into a second private dataset and attach both to the kernel; record what was needed.

The kernel (`deploy/notebook.py`): copy the parquet files and the embeddings to local disk as it does for the
library (reading through the input mount was 50 minutes in kernel version 2); import torch from the image (2.11,
CPU; set its threads to the CPU count); install RDKit from the wheel when the image lacks it; `ranker/` must import
without Modal, Lightning or the DreaMS package (check `ranker/__init__.py` and `ranker/train.py` import nothing heavy
at module level; move imports into functions if they do); run `predict.run --method <METHOD>` as today. Expected
run time on 4 CPUs: a few minutes (library load about a minute, query embedding under a minute for 1,500 spectra,
the tier-B path about a minute for 400 molecules by `results/merge/tierb/README.md` T7).

`deploy.kaggle dry-run` must run all four methods locally against the placeholder before any upload: its fresh venv
needs torch (CPU) and the wheel's RDKit added to `RUNTIME_DEPS`; its assertion that the placeholder scores above 0.99
holds for S0, S1 and S2 (every placeholder spectrum is in the library at cosine 1.0, above the cutoff) and must be
relaxed for S3, which has no library (assert instead that every molecule gets a valid row and record its MRR).

## 4. Submitting

In order: `build --method merge`, `dry-run` (all four), `upload`, then for each of S0, S1, S3, S2: `push --method
<name>`, `submit -m "<name>: <one line>" --wait 7200`, `record`. One kernel version is one submission. After the four
scores are in (`submissions`), write them into `results/kaggle/README.md` as the table rows the page already uses,
plus a section "The readings of 29 October 2026" with S0 − S1, S1 − S2 and S0 − S3, the benchmark expectation of
each from section 2, the noise floor of about 0.03, and what each reading says by the table in section 0. If a push
or a submission fails, fix the cause and repeat that step; never submit anything other than these four, and never
more than once each unless a run errored before producing a score.

## 5. Rules and the report

The rules of `docs/merges/merge_experiments.md` section 5 apply, with two changes: Kaggle is authorised for exactly the
four submissions above (through `deploy/`, with the record it keeps); and the branch is `merge-build` from `main`.
Never a devbox; nothing on Modal; never `git push`; `.venv/bin/python -I`; no new project dependency (torch is
already in the environment and in Kaggle's image); nothing committed under `data/` or `build/`; the commit identity
`-c user.name=deanodotdotdot -c user.email=<email>` and the line `Co-Authored-By: Claude Fable 5.1
<noreply@anthropic.com>`; every number in a README from a committed file; do not change the ranker's checkpoint, its
training code or the benchmark's frozen definitions. Decide and record under "Choices made, and deviations" rather
than ask; the laptop sleeps with the lid closed, so check timestamps.

Commit in stages (the method and its tests; the benchmark hook, scores and READMEs; the packaging; the records of
the submissions). Report back with: the end-to-end benchmark table (four methods, both tiers, the six conditions,
the mixes); the checks of section 2; the dataset's files and sizes and the dry-run timings; each kernel's Kaggle
run time; the four public scores and the three readings with their interpretation; the commits; every deviation;
and what you would do next.
