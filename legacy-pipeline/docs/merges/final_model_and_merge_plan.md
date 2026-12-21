# Plan: the final class-2 checkpoint, then the merge (28 October 2026)

Where the project stands after the ranker experiments, what the next agent does (admit three data sources, train
the final checkpoint pair), and the discussion points for the step after that (the merge of the library search and
the ranker against the three-class benchmark, then scoring and submission). The records behind every number are
`results/ranker/README.md`, `benchmark/README.md`, `results/clean/README.md` and `results/kaggle/README.md`; the
decisions are the dated rows of `docs/rankers/class2_ranker.md`.

## Where things stand

- **The ranker's configuration is decided**: E2. A DreaMS-initialised spectrum encoder with every layer trained at 1e-5
  after one frozen warm-up epoch (question B), the Morgan-count fingerprint network on the structure side (question 1:
  the graph encoder lost by 0.043 on tier 1 and 0.072 on tier 2), InfoNCE with the pool-isomer curriculum in the final
  10 % of steps (question 4: +0.036 on tier 1 and +0.029 on tier 2 over batch negatives alone), the DreaMS
  initialisation kept (E4 from scratch lost 0.058 at matched compute), E5 dropped (the negative-mode lag is small at
  fixed chemistry and not explained by the fine-tune's imbalance or, by E4's evidence, by the pretraining).
- **E2's numbers** (tier-A pool, class 2): tier 1 MRR@25 0.515 [0.499, 0.532] with `max` over a molecule's spectra,
  0.522 [0.505, 0.538] with `mean`; gain over the spectrum-blind control +0.285 [+0.269, +0.300]; tier 2 0.496 and 0.519.
  `mean` beat `max` on every run and both tiers: the submission combines by `mean`. Validation `rest` MRR@25 0.701 at
  its best epoch, which was its last (20). Checkpoint `build/ranker/checkpoints/E2/best.pt` (425 MB) and
  `checkpoints/E2/best.pt` on the Modal volume `mass-spec-ranker-data`.
- **How to read a new run**: paired differences on the same molecules (`ranker/compare_runs.py`,
  `benchmark.scorer.paired_difference`), against the measured run-to-run spread of the fine-tuned regime: 0.001 of
  absolute MRR@25, 0.011 on the tier-1 gain over blind, 0.056 on the np slice (245 molecules), 0.004 on tier 2.
- **The benchmark's class 2 rewards library membership** (every answer is a library molecule, the library-first
  anchor scores 0.372 without reading a spectrum), which is why runs are read on the gain over blind and why the
  `drop_visible` rows exist. The hidden test's class-2 molecules are not library molecules.
- **Everything so far was trained on the cleaned table of 2,231,189 spectra and 274,634 molecules** (26 October 2026);
  the three sources below are not in it.

## Step 1: admit MoNA MetaboBASE, the Snyder libraries and margheRita

*Done 28 October 2026 (branch `final-model`): 2,235,970 rows and 274,785 molecules against 2,231,189 and 274,634; `results/clean/README.md`, "The admission of 28 October 2026".*

Decided by the user on 28 October 2026: the three sources join the combined table. Their licences (MetaboBASE CC
BY-NC-SA 4.0; Snyder and margheRita unspecified, margheRita a GPL-3 package) were the only reason they were held in
the `flagged` group; the user accepts them. The three GNPS small libraries in the same group (N-acyl dipeptides,
synthesis carnitines, LIPID MAPS standards) stay flagged: they were held for their chemistry and labels, not their
licences, and nobody has decided otherwise.

What exists already: each source is downloaded under `data/<source>/` with its `SOURCE.md`, cleaned by
`clean/clean_source.py` into `build/clean/mona_natural_products__MetaboBASE.parquet` (513 rows),
`build/clean/snyder_ms2.parquet` (3,350 rows) and `build/clean/margherita.parquet` (1,889 rows), with their reports
under `results/clean/`. `build/clean/combined_flagged.parquet` holds all six flagged sources and is not what we want.

The work, in order:

1. `clean/sources.py`: move the three entries from group `"flagged"` to `"yes"`, append them to `YES_ORDER` (after
   `tims_bench:plant_spikein_lib`, so the deduplication precedence of every existing source is unchanged) and remove
   them from `FLAGGED_ORDER`; the assertion at the end of the file checks the groups. Keep their per-row label flags
   (`licence_unspecified`, `instrument_unknown`) as information; keep their `notes`.
2. `.venv/bin/python -I clean/combine.py` rebuilds `build/clean/combined.parquet` and `results/clean/combined.json`;
   `--include-flagged` rebuilds the flagged variant for the three that remain. Then `clean/report.py` prints the tables
   of `results/clean/README.md`: replace them, update item 4 of its "Decisions" (the flagged group is now three sources,
   the three admitted ones are named with the date and the user's licence decision), and record the new totals (rows,
   molecules, negative-mode share) next to the old 2,231,189 / 274,634. Expect a few thousand spectra and a few hundred
   molecules net of deduplication; say what it was. Update the `status` column of `data/README.md`'s inventory and the
   three catalogue entries in `other_data.md` to say they are admitted and why.
3. Downstream of the table:
   - `benchmark/build.py` rebuilds `build/benchmark/tier{1,2}_*.parquet`; the frozen definitions under
     `benchmark/frozen/` are reused, so the query sets and `exclude_keys.txt` do not change, only the class-1 references
     gain spectra. Rerun `benchmark/baselines.py` for the anchors if its runtime allows (about 25 s per condition on
     tier 2) and either refresh the tables of `benchmark/README.md` or state that they predate the admission.
   - The candidate pool (`build/pool/pool.parquet`, `results/pool/README.md`) carries `in_library` flags for the
     library's molecules. Count how many of the admitted molecules are absent from it. If it is a handful, record the
     count and leave the pool; a full rebuild of the PubChem tiers is hours and not worth it for that. The molecules
     absent from the pool can still train (the training windows only supply negatives) and at worst count as validation
     misses if the hash puts them in the validation split.
   - The ranker's caches: delete `build/ranker/library_keys.parquet` and `build/ranker/visible_library_t{1,2}_class2.txt`
     (both derived from the table; rebuilt on first use), leave `build/ranker/fingerprints/` (it grows on its own) and
     `build/ranker/pool_A.parquet` and `linked_answers_t*.txt` (pool-derived) unless the pool changed.
   - The Modal volume: `modal volume put mass-spec-ranker-data build/clean/combined.parquet combined.parquet` (replace;
     about 10 minutes) and `modal volume rm mass-spec-ranker-data library_keys.parquet` so the runs rebuild it. Do not
     touch `pool.parquet`, `ssl_model.ckpt`, `fingerprints/` or the earlier runs' `checkpoints/` and `results/`.
4. Commit the code change, the records and the documentation on a branch, push it, open a pull request; the user
   merges. Never push `main`, never push to Kaggle, never use a devbox.

## Step 2: the final checkpoint pair

*Done 29 October 2026: the final checkpoint is `final30` (tier 1 class 2 `mean` 0.526, tier 2 0.533; `results/ranker/README.md`, "The final checkpoint"; the decisions row of `docs/rankers/class2_ranker.md`). Wherever this page or step 3 says `checkpoints/final/best.pt`, that is `final30`.*

E2's recipe on the new table, as two runs launched in parallel on Modal (one A100 each, the app's default; the volume
above; `modal run --detach`; nothing else created on Modal):

| run | command | why |
|---|---|---|
| `final20` | `modal run --detach ranker/modal_app.py --preset E2 --overrides '{"run_name": "final20"}'` | the known recipe: 20 epochs, the curriculum over the final 10 % (epochs 19 and 20), seed 0 |
| `final30` | `modal run --detach ranker/modal_app.py --preset E2 --overrides '{"epochs": 30, "run_name": "final30"}'` | E2's best epoch was its last and its validation was still rising when the curriculum ended; 30 epochs keep the curriculum at the final 10 % (the last 3) and cost about 0.8 GPU hours against 0.5 |

Fixed, on purpose: the benchmark's 5,806 molecules and the 3,000 validation molecules stay excluded from training, so
the benchmark and validation numbers remain usable for the merge's calibration (folding them in would buy about 3 %
more molecules and lose the only measurements we have); seed 0; every other preset value as committed. The only
overrides are `run_name` and `epochs`.

Then, on the laptop: download each record and `best.pt`; score both on tiers 1 and 2 with `--pool-tiers A
--drop-visible-library --split-polarity`; compare them with each other and with E2 (`ranker/compare_runs.py`; note that
the comparison with E2 includes the table change, which should be invisible at this size); write a section in
`results/ranker/README.md` with the usual tables and a dated row in `docs/rankers/class2_ranker.md` choosing the final
checkpoint by validation `rest` and the tier-1 and tier-2 gains over blind, read against the spread. Then:

- Copy the chosen checkpoint to `build/ranker/checkpoints/final/best.pt` and `checkpoints/final/best.pt` on the volume,
  and say which run it is everywhere the name appears.
- Precompute the tier-A pool embeddings for the packaging: `ranker/embed.py --checkpoint build/ranker/checkpoints/final/best.pt`
  writes `build/ranker/pool_A_embeddings.npy` (1,140,414 rows of 1,024 float16, about 2.3 GB, with a key index and the
  encoder's digest that `score.py --pool-embeddings` verifies).
- If the two runs tie within the spread, take `final20`: the recipe every recorded experiment used.

Report back the same way as the earlier handoffs: the tables, the decision and its numbers, seconds per step and GPU
hours per run, the GPU served, every deviation.

## Step 3, for discussion: the merge against the three-class benchmark

Not for the agent above. Points to settle with the agent that builds the merge, with the numbers that frame them.

1. **What each class can score today, and the mix.** Class 1 (public spectra exist): the library cosine search scores
   0.483 on tier 1 overall, 0.924 on the np slice, about 0.88 over molecules with at least one reference; with a single
   reference (`class1_k1`) 0.309. Class 2 (structure in the pool, no spectra): the ranker, 0.515 to 0.522 on tier 1 with
   the tier-A pool. Class 3 (not in PubChem): zero by construction for anything that ranks a pool; it is a write-off
   unless a structure generator is built, and it must not break the submission. The test's class shares are unknown.
   The two Kaggle probes (library-only methods, 0.169 and 0.160 on the public leaderboard) say about one molecule in six
   has a usable library hit and that the formula window over the base pool added nothing measurable, so the hidden
   molecules are mostly outside COCONUT plus the library. `benchmark/run.py --mix` combines per-class scores under assumed
   mixes; agree on the mixes to report (even; 50/30/20; 20/40/40) and remember the leaderboard is the only true read.
2. **The gate between library hit and ranker.** The first pipeline's failure in one number: `cosine_padded` (library
   first, then the mass window) scores 0.104 on class 2, below the 0.181 of a random order, because wrong library hits
   occupy the top slots. `router` (cosine above 0.7 trusts the library, otherwise the window first) recovers most of it
   (0.171) and keeps class 1. The merge needs a calibrated version: the library's best cosine and the ranker's scores
   mapped to a common confidence, with the threshold chosen on the benchmark's class-1 and class-2 conditions jointly,
   not per class.
3. **Use the visible library against the class-2 prior.** At test time the whole library is visible. A window
   candidate that has library spectra which do not match the query is evidence against that candidate; the benchmark's
   `drop_visible` rows (the ranker on windows stripped of candidates with visible library spectra) show the ranker
   gains 0.03 when such candidates are removed, and on the hidden test every class-2 answer is by definition a molecule
   whose library spectra do not exist. Decide whether to demote or drop window candidates whose library spectra score
   below the class-1 threshold against the query. This is the mirror image of the gate in point 2 and the cheapest
   correction available for the library prior the ranker learned.
4. **Candidate coverage: tier A against tier B.** Tier A (COCONUT, the library, PubChem linked to biology) gives
   windows of a median 38 candidates and holds the answer for 87 % of tier-1 molecules; tier B (the rest of PubChem in
   the mass range) gives about 1,900 per molecule. The probes suggest the hidden molecules are outside tier A often; the
   fingerprint encoder can embed tier B on the fly (0.01 ms per candidate on the CPU, 760 k evaluations for 400
   molecules in minutes), but 1,900 candidates per window will drown the answer unless the ranking is sharp and the
   formula and mass gates are tight. Measure on the benchmark with `--pool-tiers AB` before deciding; the np slice's
   coverage per tier is in `results/pool/README.md`.
5. **The 25 slots.** How to fill them: the library hit(s) first when trusted; then the ranker's order; whether to hedge
   across the window's formulas (the scorer gives nothing to a guess whose heavy-atom composition differs from the
   answer's, so a window with several formulas is several bets) and across adducts (a molecule's spectra carry several
   adducts; the consensus mass is the median neutral mass); whether to reserve slots for tier-B candidates when tier A
   is empty or weak. Empty windows get the fallback guess; a duplicate id or an empty list makes the whole submission an
   error, so the writer must stay strict.
6. **Combining a molecule's spectra**: `mean` over spectra is decided for the ranker; the library search combines by
   its best hit. Several spectra per molecule also allow a consistency check between the two methods (do they agree on
   the top candidate?), which is another gate signal.
7. **Calibration data**: the benchmark's conditions give per-class score distributions (tier 1 for the claim, tier 2 for
   tuning; the `k` conditions for sparse references), `results/benchmark/*.per_molecule.csv` give per-molecule ranks for
   paired comparisons, and the ranker's records give the blind-control and library-first anchors. Fit the gate's
   threshold and any score mapping on tier 2, read the result on tier 1, report the mixes.
8. **Packaging constraints to carry into the design**: a Kaggle notebook, 9 hours, CPU or one GPU, no internet;
   datasets of the checkpoint (425 MB), the pool (2.6 GB), the tier-A embeddings (2.3 GB float16), the library index
   for the cosine search, the cleaned library's structures; RDKit pinned to 2026.03.3 for the scorer's key. The
   `deploy/` package already builds and uploads datasets and pushes kernels; `predict/run.py` is the entry point the
   benchmark runs too, so the merge should be written as a method in `predict/methods.py` and scored with
   `benchmark/baselines.py` like the anchors.
9. **Order of work**: build the merge as a benchmark method first, score it on all three conditions of both tiers,
   submit once to get the leaderboard read, then decide tier B and the rest on that read.
