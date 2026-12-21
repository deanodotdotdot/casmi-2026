# Class-2 ranker: implementation plan

Note (28 October 2026): the review fixes recorded in `ranker/README.md` ("Changes from the review") and the dated
amendments in `docs/rankers/class2_ranker.md` supersede this plan where they conflict: the m/z front end's precision, the
instrument token (off) and the energy dropout (0.5), the cap on enveda-180 molecules per epoch and the per-group
validation, the batch modes, the learning-rate restart and checkpoint selection with the curriculum, the
library-split hard negatives and the scoring rows (anchors, the linked subset, `--drop-visible-library`).

The decisions behind this plan are in `docs/rankers/class2_ranker.md` (read it first; its decisions table is binding).
This page turns them into a package, its interfaces, the training and scoring runs, and the acceptance criteria.
The first deliverable is code that trains the ranker and scores it on the benchmark's class-2 condition; nothing
here touches the Kaggle notebook or the merge (AGENTS.md: model first, packaging later).

## Scope of the first pull request

In: the `ranker/` package (data, structures, negatives, model, training, embedding, scoring), its tests, its README,
a Modal app file that is written but not deployed, the run configurations E0 to E4, and a CPU smoke run on a small
subset proving the loop trains and scores end to end.

Out: running the real experiments (that is a Modal job the user launches), the graph encoder beyond an interface
and a stub (E3 is a later pull request), continued masked-peak pretraining (E5), the formula gate, the forward-model
re-rank, priors, calibration, the merge, Kaggle packaging.

## Package layout

```
ranker/
  __init__.py      paths: BUILD = build/ranker, RESULTS = results/ranker, CHECKPOINTS = build/ranker/checkpoints
  data.py          training pairs from the cleaned table; held-out splits; molecule-first sampling; spectrum and
                   condition preprocessing into model inputs
  structures.py    Morgan count fingerprints (radius 2, 4,096 bits) for library and pool molecules, cached sparse
  negatives.py     pool-window isomers per training molecule (5 ppm, tier A by default), excluding self and the
                   benchmark's keys; the curriculum sampler
  model.py         the spectrum encoder (DreaMS backbone + condition tokens + extended Fourier range + freezing
                   regimes), the structure encoder (fingerprint network; graph encoder interface and stub), the
                   pair module with L2-normalised 1,024-d outputs
  loss.py          symmetric InfoNCE with temperature, with and without appended hard negatives
  train.py         the training loop, configs E0..E4 as named presets, validation, checkpoints, run records
  embed.py         batch embedding of spectra and of structures (pool tier A precomputed to a file)
  score.py         the benchmark run: rank each query molecule's pool window with a checkpoint, write submissions,
                   score with benchmark/run.py, record results/ranker/<run>.json
  modal_app.py     the Modal app (image, volume, GPU function calling train.py); written, never deployed here
  README.md        how to run a smoke run locally, the experiments on Modal, and the scoring
tests/test_ranker.py
```

## Data (`ranker/data.py`)

- Source: `build/clean/combined.parquet` (schema in `clean/schema.py`): `molecule_key`, `normalized_smiles`, `adduct`,
  `ionization_mode`, `instrument_class`, `collision_energy_ev` (a list; empty when unknown), `precursor_mz`,
  `ms2_mzs`, `ms2_normalized_intensities`, `observation_key`.
- Exclusions: every molecule key in `benchmark/frozen/exclude_keys.txt` is removed from training and validation.
- Validation split: 3,000 molecules chosen by a deterministic hash of the key (not by position), disjoint from the
  benchmark keys, with all their spectra; used for early stopping and the per-epoch mini-retrieval only.
- Sampling: an epoch is one pass over the training molecules in random order; each draws one of its spectra at
  random. Implement as a sampler over molecule indices with a per-molecule spectrum list.
- Spectrum preprocessing, matching DreaMS's `SpectrumPreprocessor` so the pretrained front end sees what it was
  trained on: keep the 100 most intense peaks, intensities relative to the base peak (already so in the table),
  no transform, the precursor prepended as a pseudo-peak with intensity 1.1 at position 0, zero rows as padding.
  Keep this in one function that both training and scoring call.
- Conditions: three integer ids per spectrum. Adduct: the vocabulary of `clean/adducts.py` `ADDUCTS` plus
  `unknown`. Instrument class: the values the cleaning writes (`instrument_class`) plus `unknown`. Energy: 5 eV bins
  from 0 to 150 plus `unknown` and a multi-hot for merged lists (a spectrum with energies 20;40;60 marks three
  bins; its token is the sum of the three bin embeddings). During training each condition is replaced by
  `unknown` with probability 0.1 so the model cannot lean on it as a library prior.

## Structures (`ranker/structures.py`)

- Morgan count fingerprint, radius 2, 4,096 bits, from the SMILES with RDKit's fingerprint generator (count
  simulation on, chirality off); stored sparse (indices and counts) per molecule key in
  `build/ranker/fingerprints/<set>.parquet` for the library molecules and for pool tier A. Densify on the fly, counts
  as `log1p`.
- A failed parse is recorded and skipped, never silently zeroed.

## Negatives (`ranker/negatives.py`)

- For each training molecule: the pool rows (default tier A, `build/pool/pool.parquet`) within 5 ppm of its exact
  mass, by `searchsorted` on the mass-sorted pool, minus itself and minus the benchmark keys. Precomputed once as
  ragged arrays; windows are small (median 38).
- The curriculum sampler yields K = 16 negatives per positive, uniformly from the window (fewer when the window is
  smaller), only during the final 10 % of training steps (configurable).

## Model (`ranker/model.py`)

Spectrum encoder. Load DreaMS's `ssl_model.ckpt` through its own package (`dreams`, MIT; the weights are CC BY 4.0
on Zenodo record 10997887). Add the DreaMS package as a dependency with `uv add` if it is on PyPI, else as a git
dependency, and fetch the checkpoint through `scripts/download_raw.py` into `data/dreams/` with a SOURCE.md, as for
every raw file. Read the DreaMS source (`dreams/models/dreams/dreams.py`, `dreams/models/layers/feed_forward.py`,
the Fourier features module, `dreams/utils/data.py`) before writing any of the following; the facts recorded in
`docs/rankers/class2_ranker.md` are what was read on 27 October 2026 and must be re-confirmed against the installed version:

1. **Condition tokens.** Three embedding tables (adduct, energy bins, instrument class) of the backbone's width,
   zero-initialised, producing three tokens inserted after the precursor pseudo-peak and before the peaks; the
   padding mask extended accordingly. The energy token for a merged list is the sum of its bins' embeddings.
2. **Extended Fourier range.** Two added sinusoid pairs with periods of 2,000 and 4,000 Da in the m/z feature
   encoding, laid out the same way DreaMS lays out its existing frequencies; the first feed-forward layer that
   consumes the Fourier features gains the matching input columns with zero-initialised weights. The division of
   m/z by DreaMS's maximum (1,000) stays as is. At step 0 the module's output must equal the unmodified backbone's
   on any spectrum below 1,000 Da; write that as a test.
3. **Freezing regimes**, selectable by config: `frozen` (backbone frozen, only tokens, Fourier additions and the
   structure encoder train), `lower_frozen` (the lower half of the transformer layers frozen), `all` (every weight,
   with the pretrained ones at their own learning rate).
4. Output: the precursor token's final hidden state, 1,024-d, L2-normalised. No projection head.

Structure encoder. `FingerprintEncoder`: 4,096 to 2,048 to 1,024, GELU, dropout 0.1, L2-normalised output. A
`StructureEncoder` interface with `encode(smiles_or_fingerprints) -> tensor` and a `GraphEncoder` stub raising
`NotImplementedError` with a docstring describing E3, so the swap is a one-line config change later.

From-scratch variant (E4): the same spectrum encoder architecture with random initialisation, selected by config.

## Loss (`ranker/loss.py`)

Symmetric InfoNCE: for a batch of B spectrum vectors and their B structure vectors, cosine similarities divided by a
temperature (0.05, fixed; a config option to learn it), cross-entropy in both directions, averaged. With hard
negatives: the K negatives of every spectrum in the batch are embedded and appended as extra columns of the
spectrum-to-structure logits (shared across the batch is acceptable and simpler); the positive index is unchanged.
A unit test checks the loss against a hand-computed value on a 3-pair batch.

## Training (`ranker/train.py`)

- Config as a dataclass serialised to JSON; presets:
  - `E0`: fingerprint encoder, batch negatives only, backbone `frozen`.
  - `E0b`: as E0, `lower_frozen`. `E0c`: as E0, `all`.
  - `E1`: the chosen regime (a config field, default `all` until E0b/E0c say otherwise), batch negatives only.
  - `E2`: E1 plus the isomer curriculum (K = 16, final 10 % of steps).
  - `E4`: E2's configuration with the backbone from scratch.
- Defaults: batch 256, AdamW, learning rate 1e-5 for pretrained weights and 1e-3 for new ones, one epoch of frozen
  warm-up before the chosen regime applies (skipped when the regime is `frozen`), cosine decay, mixed precision on
  GPU, gradient clipping at 1.0, 20 epochs, early stopping on the validation retrieval MRR with patience 3.
- Validation each epoch: on the 3,000 held-out molecules, rank each molecule's tier-A window (negatives.py's
  windows, built for validation keys too) by cosine over one sampled spectrum; report MRR@25 and hit@1. This is
  cheap and tracks the benchmark's class-2 condition without touching the benchmark.
- Checkpoints to `build/ranker/checkpoints/<run>/`; a run record `results/ranker/<run>.json` with the config, the
  per-epoch validation curve, the elapsed time and the hardware.
- `--smoke` flag: 2,000 training molecules, 200 validation molecules, 2 epochs, batch 32, CPU; must finish in
  minutes on the laptop and is the acceptance test of the loop.
- Every stage logs its timing (the project's habit); the data loader must not be the bottleneck: precompute the
  per-spectrum arrays once per run into memory or a memory-mapped file.

## Embedding and scoring (`ranker/embed.py`, `ranker/score.py`)

- `embed.py`: `embed_spectra(checkpoint, spectra_table) -> array`, `embed_structures(checkpoint, keys, fingerprints)
  -> array`; batched; tier A's 1.14 M structures precomputed to `build/ranker/pool_A_embeddings.npy` (float16) with a
  key index.
- `score.py --tier {1,2} --condition class2 --checkpoint <path> --combine {max,mean} --pool-tiers A`: for every query
  molecule of the benchmark tier, embed its query spectra (`build/benchmark/tier{N}_queries.parquet` is already
  cleaned; apply the same preprocessing without re-cleaning), take the pool window within 5 ppm of the consensus
  neutral mass (`predict.methods.Pool.window`), score candidates by cosine, combine over spectra by max or mean,
  write the top 25 as a submission through `predict.submission.write_submission` (the fallback guess when the
  window is empty), score with `benchmark.run.score_file` under label `ranker_<run>_<combine>@poolA`, and append
  the scores (overall and the `ion_modes` and `mass_bin` slices) to `results/ranker/<run>.json`. Both `max` and
  `mean` are produced from one embedding pass. Class 3 is not meaningful here; class 1 is not the ranker's job.

## Modal (`ranker/modal_app.py`)

Written, not deployed, not run: an app with an image built from `pyproject.toml`, a volume holding
`combined.parquet`, `pool.parquet`, the DreaMS checkpoint and the fingerprint caches, a GPU function
(`A100`, one) that runs `train.py` for a named preset and writes checkpoints and the run record to the volume, and
a CPU function that runs `score.py`. The README states the exact commands to populate the volume and launch each
preset, and that nothing in the pull request has touched Modal. The agent must not create a Modal token, app,
volume or secret, and must not run anything on Modal.

## Tests (`tests/test_ranker.py`)

Synthetic, no checkpoint required (a tiny random backbone stands in where the real one would load; the test for the
Fourier extension uses that stand-in's architecture):

- preprocessing: top-100 selection, the precursor pseudo-peak, padding, merged-energy multi-hot, unknown ids,
  condition dropout at probability 1 and 0;
- structures: fingerprint sparse round trip, parse failure recorded;
- negatives: window excludes self and benchmark keys, K respects small windows, curriculum switches on at the
  right step;
- loss: hand-computed value on 3 pairs, with and without hard negatives;
- model: output shapes and unit norm; zero-initialised additions leave the backbone's output unchanged at step 0;
  freezing regimes set `requires_grad` as specified;
- train: the `--smoke` configuration on 50 synthetic molecules runs one step and writes a run record;
- score: on a 5-molecule synthetic pool and benchmark-shaped tables, the submission has one row per molecule and
  25 guesses at most, and max against mean differ when they should.

The whole suite (`.venv/bin/python -m pytest -q tests/`) must pass; the existing 78 tests must keep passing.

## Documentation

- `ranker/README.md`: what the package is, the presets and what each decides, how to run the smoke run, the Modal
  commands (not run), how to score and where results go, and the DreaMS facts confirmed against the installed
  version (width, depth, heads, parameter count, Fourier layout) with the file and line they came from.
- Top-level `README.md` layout: a `ranker/` line. `docs/rankers/class2_ranker.md`: a line under the decisions table saying
  the plan is implemented in `ranker/` as of the pull request.

## Acceptance

1. `tests/` passes in full.
2. `.venv/bin/python -I ranker/train.py --preset E0 --smoke` finishes on the laptop CPU in minutes and writes
   `results/ranker/E0_smoke.json`.
3. `.venv/bin/python -I ranker/score.py --tier 1 --condition class2 --checkpoint <the smoke checkpoint>` runs end to
   end and writes a scored submission (its score will be near the random-order level; that is expected).
4. The Fourier-extension and token-insertion tests prove step-0 equivalence with the unmodified backbone.
5. No Modal, Kaggle or other external resource was created or run; the only downloads are the DreaMS package and
   its checkpoint, recorded under `data/dreams/SOURCE.md` through `scripts/download_raw.py`.
