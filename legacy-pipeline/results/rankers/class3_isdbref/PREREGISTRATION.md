# c3-isdbref: pre-registration (committed before any arm's table, fit or reading exists)

Assignment `c3-isdbref` (`build/lab/assignment.json`, base `c0e712d`). One candidate, read once on tier 1's dev set.
At the time of this commit nothing of this track has been computed: no ISDB reference table, no analogue dump, no
candidate table, no fit and no reading.

## Question

The class-3 channel (`predict/class3/`) edits the analogue search's 20 best **measured** library relatives
(`predict/scorers/analogue.py`, `AnalogueScorer.find`). Its real reach on tier-1 dev is 235 molecules at the exact
class-3 condition and 152 at r0.7, about half of the oracle's 444 and 345
(`results/evaluation/class3-radius/exp1/readings.json`). Do ISDB's CFM-ID 4 simulated spectra of the LOTUS natural
products (`data/isdb/`, energy-summed, one file per polarity), searched as **extra references**, surface relatives the
measured library lacks and raise the channel's reach and class-3 MRR at exact and at r0.7?

## The ISDB references

- Both energySum MGFs parsed with `clean.readers.iter_mgf` (through `rankers.isdb.build_index.iter_records`); each
  record keyed by the metric key (`benchmark.scorer.key_and_composition` of its SMILES, its InChI when the SMILES fails,
  as `rankers/isdb/build_index.py`), with its own InChIKey first block recorded.
- Cleaning, and only this: points sorted by m/z; non-finite and non-positive points dropped (the entropy similarity
  takes their logarithm); records with fewer than 2 peaks dropped (CFM-ID's failure, the precursor alone); one record per
  (metric key, polarity), the smallest InChIKey (as `rankers/isdb/build_index.py`); intensities divided by the base peak
  (a scale, which no similarity sees). No intensity floor, no peak cap, no 20 ppm merge: CFM-ID's peaks are kept. The
  positive file is `[M+H]+`, the negative file `[M-H]-`.
- Searched with the analogue scorer's own kernels and constants (`predict.scorers.analogue`: the prefilter, the exact
  modified cosine and entropy similarity, `WINDOW_DA` 200, `EXACT_K` 10,000, `MIN_PREFILTER` 0.05, `LOSS_MIN` 17,
  `MIN_MATCHED` 4, `TOL_DA` 0.01, `SIM` entropy), the query's spectra as the channel reads them (`query_spectra`), each
  spectrum against the ISDB rows of its own polarity (negative-mode spectra search the negative file); per ISDB
  structure its best row over the molecule's spectra (`AnalogueScorer.analogues`' arithmetic), the best 200 kept.

## Hiding (tested in `tests/test_class3_isdbref.py`)

- **Class 3, tier t**: the hidden key set is the tier's molecule keys, their alias keys (`benchmark.conditions.
  hidden_candidate_keys(t, "class3")`) and the InChIKey first blocks of the tier's answers' SMILES. An ISDB row is hidden
  when its metric key **or** its record's InChIKey first block is in that set. Tier 2's fit uses tier 2's set, tier 1's
  read tier 1's.
- **r0.7** (tier-1 dev only): per molecule, also every ISDB structure whose Morgan (radius 2, 2,048 bits) Tanimoto to
  the answer is >= 0.7 (`benchmark.class3_radius.core`: the record's SMILES fingerprinted by
  `predict.scorers.analogue.fingerprint`, the answer's by `benchmark.class3_radius.structures.answers_t1`). The ISDB
  search runs under each molecule's own mask (no post-filter).
- The measured side is unchanged: tier 1 from the radius tool's deep list post-filtered per condition
  (`benchmark/class3_radius/dump.py`, `core.filter_analogues`); tier 2 from `rankers/class3/dump.py`'s search under tier
  2's class-3 mask.

## The single candidate (arm 1)

Per molecule and condition:

1. **Measured relatives unchanged**: the measured analogues A (at most 100) and the channel's first 20 of them with a
   SMILES (`predict.class3.channel.relatives_of`).
2. **ISDB relatives**: the best **K = 10** structures of the molecule's ISDB list (best first by SIM) whose metric key is
   not among A's keys, with the record's SMILES; provenance rank 100 + j (j = 1..10), after the measured search's full
   depth, so that the pre-order prefers a measured relative's candidates at equal edit count.
3. **Generator unchanged**: the edit table and pairs on the 20 + at most 10 relatives; the pre-order cap of 300.
4. **Features**: the channel's own `base_features` on the analogue dict A followed by the ISDB relatives' (SIM, cosine,
   entropy, mass difference), so that `rel_sim`, `rel_cos`, `ap`, `ap_ent`, `tan_max`, `n50`, `tan_rel` and `top_sim`
   carry the ISDB similarities (an ISDB structure's fingerprint: the library's structure table where it holds the key,
   else the record's SMILES'); the ranker's columns as the channel computes them; plus **one flag feature `isdb_only`**
   (1 when every provenance relative of the candidate is an ISDB relative, else 0). 35 features.
5. **Model**: `rankers/class3/fit.py`'s procedure (its XGBoost parameters with nthread 4, 300 rounds, 5 molecule folds
   with seed 0, the nested edit prior, the final refit on all rows) on tier 2's arm-1 class-3 table, all 3,172
   molecules.
6. **Rule unchanged and not re-chosen**: slots 2, 5 and 10, P >= 0.02, no library gate (`read_c3.json`'s).

**Arm 0** is the same pipeline with K = 0 and the channel's 34 features, refitted by the same procedure. Both arms use the
same tier-2 molecules, folds, parameters and seeds and differ only in the ISDB relatives and the flag.

Fixed inputs of both arms: on tier 2 the relatives' SMILES come from the pool's `in_library` rows (the source the
registered training table was built with at `8bd97d7`, `results/rankers/class3/README.md` "Deviations"), on tier 1 from
`build/ranker/pool_A.parquet` (the served source, the radius tool's). Tier 2's query embeddings are absent from the input
root and are computed here with `ranker.score.embed_queries` (torch 4 threads), after checking that a fresh embedding of
tier 1's first 64 query spectra matches `build/merge/query_embeddings_t1.npy` within 1e-4. Torch 4 threads for the
structure encoder, XGBoost 4 threads, in every arm.

## Reproduction checks (before any arm-1 reading) and tolerances

- **R1, the pipeline**: arm 0's tier-1 dev tables read with the registered `predict/class3/channel_c3.json` reproduce the
  radius tool's readings (`results/evaluation/class3-radius/exp1/readings.json`, `per_molecule.parquet`) at exact and
  r0.7 within the radius tool's own exact-check tolerances: class-3 MRR within 0.0010 (all), 0.0020 (would-be A), 0.0025
  (would-be B), 0.0010 (would-be 3); real reach within 3 molecules per group.
- **R2, the fit** (diagnostic, reported): arm 0's tier-2 table against the registered record
  (`results/rankers/class3/jobs/cands_t2_class3.json`: 142,965 rows, 2,023 molecules with candidates, 1,043 with the
  answer), the refit's out-of-fold AUC against `fit_c3.json`'s 0.9683, and the refit's P against the registered model's
  on arm 0's tier-1 dev candidates (max and mean absolute difference).
- **R3, the refitted arm 0** (step 6): arm 0's tier-1 dev reading with its refitted model reproduces the radius tool's
  exact and r0.7 readings within R1's tolerances.

**Fallback, only if R1 or R3 fails**: find the cause and report the discrepancy as the result; no arm-1 reading.

## The readings (once, tier-1 dev: 2,146 molecules; the final slice never read)

For arm 0 (refit), arm 1 (refit) and, as information, the registered model unchanged on arm 1's tables (the flag
dropped); conditions exact and r0.7; groups all, would-be A, would-be B, would-be 3:

- class-3 MRR under the rule (the radius tool's arithmetic: `core.select_radius` with the standard forbidden keys and the
  radius-hidden pool rows, `core.reciprocal_rank`);
- real reach (the answer among the candidates);
- oracle reach: arm 0 the radius tool's oracle (the best 30 visible library structures at an edit's mass difference with
  Tanimoto >= 0.3); arm 1 those plus the best 10 visible ISDB structures by the same test whose keys are not among them;
- rank given reach (mean 1/rank by P over reached molecules; share first);
- the share of molecules taking candidates;
- paired arm 1 minus arm 0 differences with 95 % intervals: 2,000 bootstrap resamples of molecules, seed 0, the same
  resamples for every arm and condition;
- the `nn_lib` distribution of each set (the radius tool's novelty, shared bins) and, as information, the nearest
  visible structure over the library and ISDB together;
- the reached answers whose every answer candidate comes from ISDB relatives only.

## The bar (fixed now)

Arm 1 is **worth a follow-up** when all three hold: arm 1 minus arm 0 class-3 MRR over all dev molecules is positive at
exact **and** at r0.7; the r0.7 difference's 95 % lower limit is above 0; real reach at r0.7 is higher in arm 1. Otherwise
it is not worth a follow-up as built. The groups are reported, not used for the decision; the registered-model reading
never decides.

## Cost proxy

If cheap after the reading: the share of tier-1 dev molecules taking candidates under the class-1 mask (library: the
class-1 visible rows; ISDB: every row, since class 1 hides only query spectra), per arm with its refitted model.
Otherwise reported as not read.
