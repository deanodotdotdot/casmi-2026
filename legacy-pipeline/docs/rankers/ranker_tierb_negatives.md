# Spec: retrain the ranker with tier-B hard negatives (`final30B`, 31 October 2026)

## 1. Why

The class-2 ranker `final30` orders a molecule's pool window by the cosine between the spectrum's vector and each
candidate's structure vector. Its score keeps its meaning in tier-A windows (median 38 candidates) and loses it in
tier A plus B windows (median about 1,700): the tier-B evaluation (`results/merge/tierb/README.md`, T1 and T6)
measured, on the same benchmark molecules, that the top score rises when tier B is added (tier-2 median 0.578 to
0.595), the margin between the best and the second-best halves (0.021 to 0.010), the top candidate becomes a tier-B
structure in 75 % of the windows whose answer is tier A, and hit@1 at the same top score falls from 0.395–0.465 to
0.090–0.234 by decile. The ranker alone falls from 0.587 to 0.218 on the 1,278 would-be-tier-A molecules.

The cause is the training signal. The contrastive loss pulls a spectrum's vector toward its own structure and pushes
it away from negatives; the hard negatives of the curriculum (`ranker/negatives.py`, `Curriculum.sample`: K = 16
structures per positive in the final 10 % of steps, half from the window's library molecules and half from its
other molecules) are drawn from windows built on the tier-A cache (`train.py`: `load_pool(cfg.pool, cfg.pool_tiers)`
with `pool_tiers = "A"`). The model has never been pushed away from a tier-B structure, and tier B is 80 times
larger than tier A. The merge therefore uses tier B only behind a flat factor of 0.6 (worth +0.010 on the board),
and the gated PubChem list of `docs/merges/merge_next_steps.md` item 4 would sort noise until this is fixed.

## 2. The change

One new source of hard negatives, everything else E2's recipe as in `final30`:

- **Config** (`ranker/train.py`, `Config`): `negative_pool_tiers: str = "A"` (the tiers the hard negatives are drawn
  from; `"AB"` for this run) and `negative_tier_b_share: float = 0.0` (the share of the K negatives drawn from the
  window's tier-B rows; 0.5 for this run). `pool_tiers` stays `"A"`: validation keeps ranking tier-A windows, so the
  validation `rest` metric stays comparable with every recorded run. Both fields go into the run record.
- **Sampler** (`ranker/negatives.py`): a `TierBSampler` over the whole pool (`pool.parquet`: `molecule_key`,
  `smiles`, `exact_mass`, `tier`, 93 M rows, sorted by mass; hold the columns as Arrow arrays, not Python objects;
  about 8 GB), with `window_bounds` by `searchsorted` on the mass column as `PoolArrays` does. For each positive in a
  curriculum step it draws up to `round(K × negative_tier_b_share)` tier-B rows uniformly from the molecule's 5 ppm
  range (rejection sampling on the tier column within `[lo, hi)`), excluding the benchmark's keys and the batch's own
  keys as the tier-A draw does; the remaining `K − n_B` come from the existing tier-A draw with its library/other
  split. A window with no tier-B row hands its share back to the tier-A draw. Seeded by the run's generator, so the
  run is reproducible as the others are.
- **Fingerprints on the fly**: the sampled tier-B rows are fingerprinted with `ranker.structures.fingerprint` in a
  process pool (12 workers) with a dict cache keyed by metric key, and appended to the batch's negative columns as
  the tier-A negatives are. Budget: about 4,096 fingerprints per step at a millisecond each; log the seconds per
  curriculum step and the cache's hit rate. If a step exceeds 1.5 s on average, pre-sample instead: at the start of
  each curriculum epoch, draw 32 tier-B rows per training molecule in one pass and fingerprint them in a CPU Modal
  function, then sample from that reservoir. Record which path ran.
- **Counts in the record**: tier-B negatives per epoch, their share of the K, the number of windows without tier-B
  rows, and the fingerprint seconds.
- **Tests** (`tests/test_ranker.py`): on the synthetic pool with a `tier` column: the sampler draws only tier-B rows
  within the ppm range, respects K and the share, excludes the benchmark keys and the batch's own keys, hands a
  missing tier-B share back to tier A, and is deterministic under the seed; the config round-trips through the
  record; one training step of the smoke configuration with `negative_pool_tiers = "AB"` runs and records the counts.

## 3. The run

`final30` is the control; the only change is the negatives:

```
modal run --detach ranker/modal_app.py --preset E2 --overrides '{"epochs": 30, "run_name": "final30B", "negative_pool_tiers": "AB", "negative_tier_b_share": 0.5}'
```

Seed 0, 30 epochs with the curriculum over the last three, every other value as committed; one A100 on the volume
`mass-spec-ranker-data` (which holds `combined.parquet`, `pool.parquet`, `ssl_model.ckpt`, the fingerprint caches
and the earlier checkpoints). Expected cost: `final30` took 0.82 GPU hours; the tier-B fingerprinting adds minutes
per curriculum epoch; stop and investigate if the run passes 2.5 GPU hours. Nothing else is created on Modal.
A smoke run first (`--smoke` with the two overrides) proves the path end to end on the GPU before the real run.

## 4. The readings and the decision rule (written before the run)

Score `final30B` exactly as `final30` was scored, on the laptop or on Modal (`docs/workflows/cloud_bootstrap.md`):

1. **Tier-A readings**: `ranker/score.py --tier {1,2} --condition class2 --pool-tiers A --drop-visible-library
   --split-polarity`; `ranker/compare_runs.py` paired against `final30`. Must-not-lose: tier-1 class-2 `mean` within
   0.011 of `final30`'s 0.526 and tier 2 within 0.004 of 0.533 (the measured spreads), the gain over blind likewise.
2. **AB readings**: the tier-B evaluation's T1 and T6 for the new checkpoint (`benchmark/merge_features_ab.py` and
   `benchmark/merge_tierb.py` with `--checkpoint`; add the option if it is missing): the ranker alone on 5 ppm AB
   windows on the 1,278 would-be-A molecules (`final30`: 0.218) and the 346 would-be-B (0.281), paired; and hit@1 per
   top-score decile on A against AB windows.
3. **Adopt `final30B`** if (1) holds and the would-be-A AB reading improves by more than +0.03 with its interval
   excluding zero while the would-be-B reading does not fall. Otherwise keep `final30`, record the result, and say
   which condition failed. A larger tier-B share (0.75) is the one follow-up run allowed if the result is positive but
   small; nothing else without the user.
4. **If adopted**: `ranker/embed.py --checkpoint build/ranker/checkpoints/final30B/best.pt` recomputes
   `pool_A_embeddings.npy` (the re-ranker's feature tables and the trees depend on the ranker's scores, so the tables
   are rebuilt and the trees refit before any submission); the merge's expectation rule is read again; the
   submission is the user's call.

## 5. Deliverables

The code and tests; `results/ranker/final30B.json` (training and benchmark sections) and the score files under
`results/benchmark/ranker_final30B_*`; the AB readings under `results/merge/tierb/`; a section "final30B: tier-B
hard negatives" in `results/ranker/README.md` with the tables above and "Choices made, and deviations"; a dated row
in `docs/rankers/class2_ranker.md`; `checkpoints/final30B/best.pt` on the volume and under `build/ranker/checkpoints/` where
scoring ran. Every number from a committed file.

## 6. Rules

Never a devbox. Modal only for the smoke run, the run itself and, if the laptop's artefacts are unavailable, the
scoring (`docs/workflows/cloud_bootstrap.md`); nothing else created there. Never push to Kaggle. Work on a branch
`ranker-tierb-negatives` from `main`; push the branch and open a pull request; never push `main`, never merge.
`.venv/bin/python -I`; no new dependency; nothing committed under `data/` or `build/`; the commit identity
`-c user.name=deanodotdotdot -c user.email=<email>` and the line `Co-Authored-By: Claude Fable 5.1
<noreply@anthropic.com>`; the full test suite passing before each code commit; decide and record rather than ask.
