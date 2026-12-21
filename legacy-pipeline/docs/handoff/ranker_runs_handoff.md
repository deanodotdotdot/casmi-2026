# Handoff: run and record the class-2 ranker experiments E0, E0b, E0c and E1

> Historical session record. Current policy is [POLICY.md](../../POLICY.md); instructions and authorization below belong to the original session.

For the agent that runs the first real training of the class-2 ranker on Modal and records the results. Written
28 October 2026 on the `ranker` branch (pull request #1, https://github.com/deanodotdotdot/mass-spec/pull/1).

## What you are doing and why

The ranker (`ranker/`) scores candidate structures for a molecule from its spectra. Four runs decide one thing,
question B in `docs/rankers/class2_ranker.md`: how much of the DreaMS backbone to fine-tune.

| run | preset | what differs | what it is for |
|---|---|---|---|
| E0 | `E0` | backbone frozen; only the condition tables, the Fourier extension and the structure network train | the pipeline at scale, and the first regime |
| E0b | `E0b` | the lower half of the transformer frozen | the second regime |
| E0c | `E0c` | every weight trains, pretrained ones at 1e-5 | the third regime |
| E1 | `E1` | the chosen regime with batch negatives: the baseline every later experiment (E2, E4) is read against | the baseline |

E1's preset is `all`, which is E0c's regime. If E0c wins, E1 is E0c's run under the name E1 and needs no new
training; if E0 or E0b wins, run `E1` with `--set regime=frozen` or `--set regime=lower_frozen` and the run name
`E1`. Everything else (batch 256, mixed batches, 30 % enveda-180 cap, additive conditions with energy dropout 0.5,
InfoNCE at temperature 0.05, 20 epochs with early stopping on the non-enveda-180 validation group) is fixed by the
presets; do not change it. E2, E3, E4 and E5 are not yours.

## Read first

1. `AGENTS.md` and `README.md`: the repository's rules. Two matter most here: never use a devbox under any
   circumstances (training runs on Modal, nothing else), and train the most performant model first, so no Kaggle
   constraint enters these runs.
2. `ranker/README.md`: what the package does, the presets, the Modal commands ("The experiments on Modal"), the
   smoke run's numbers and the "What the benchmark can and cannot say about class 2" section, which tells you how to
   read a score.
3. `docs/rankers/class2_ranker.md`: the decisions and their dated amendments; you will add rows to its decisions table.
4. `benchmark/README.md`: the benchmark's tiers, conditions and slices.

## What you may and may not do

- You may create the Modal volume, upload the data to it, run the Modal app's training and scoring functions, and
  download checkpoints and records. The Modal account and token are the user's; use the `modal` CLI as configured
  on this machine and do not create tokens, secrets or anything beyond the one volume and the app's runs.
- You may not use a devbox, push to Kaggle, or run anything on any other service.
- You may not change the model, the data pipeline or the presets. Config overrides through `--set` are allowed only
  where this page says so. If a run cannot proceed without a code change (a crash, an out-of-memory error that a
  batch-size override does not solve), make the smallest fix as its own commit, say so in the report, and do not
  touch the design decisions.
- Work on the `ranker` branch. Commit results and documentation as you go, with messages ending in the line
  `Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>` (or your own model's name). Push the branch when a run's
  results are committed (`git push origin ranker`; never push `main`, never merge the pull request).
- The laptop's disk was at 93 % on 27 October. Each `best.pt` is about 400 MB. Keep checkpoints under
  `build/ranker/checkpoints/<run>/` (gitignored), delete `last.pt` copies you do not need, and check `df -h` before
  each download.
- The machine sleeps with the lid closed and `caffeinate -i` does not prevent it; Modal runs continue regardless,
  but a `modal run` that streams logs will disconnect. Prefer `modal run --detach` for training and reattach with
  `modal app logs`.

## Which GPU

One A100 (40 GB), Modal's `A100`, for every run: the smoke run, the timing run and the four experiments. It is
the default of `ranker/modal_app.py` (the `RANKER_GPU` environment variable exists for later work; do not set it).
Memory is not a constraint: measured on the real model (106 M parameters, every layer training, 101 rows per
spectrum, 16 hard negatives per positive, fp32 on the laptop's GPU), a training step holds 80 MB of saved
activations per sample, so batch 256 is about 12 GB with the transformer in bfloat16 as the CUDA path runs it,
plus 1.7 GB for weights, gradients and the AdamW states: a peak of about 15 to 18 GB. An out-of-memory error would
contradict that measurement, so report it rather than work around it. The code is single-device; never request more
than one GPU. Record the GPU in each run's row of the results table.

## Procedure

### 1. Set up the volume (once)

```
modal volume create mass-spec-ranker-data
modal volume put mass-spec-ranker-data build/clean/combined.parquet combined.parquet          # 1.4 GB
modal volume put mass-spec-ranker-data build/pool/pool.parquet pool.parquet                   # 2.6 GB
modal volume put mass-spec-ranker-data data/dreams/ssl_model.ckpt ssl_model.ckpt              # 1.4 GB
```

Scoring is done on the laptop from the downloaded checkpoint (every reported number comes from a committed script
run here), so the benchmark tables are not needed on the volume unless you choose to score there as well. Uploads
run at the laptop's link speed, about 2 MB/s on 27 October: allow an hour. Verify with `modal volume ls`.

### 2. The smoke run on the GPU, then a one-epoch timing run

```
modal run ranker/modal_app.py --preset E0 --smoke
```

Compare its validation numbers with the laptop's CPU smoke record (`results/ranker/E0_smoke.json`: epoch 2
MRR@25 0.216 overall, 0.299 on the `rest` group). The GPU run uses bfloat16 for the transformer with the m/z front end
in float32, so the numbers will not be bit-identical but must be close (within a few hundredths). A large gap means a
precision problem on the GPU path: stop and report, do not proceed to the real runs. Then time one epoch:

```
modal run --detach ranker/modal_app.py --preset E0 --overrides '{"epochs": 1, "run_name": "E0_timing"}'
```

(The app's `--overrides` takes a JSON object of config fields; `train.py --help` lists them.) Record the seconds per
step and per epoch from the run record (`/vol/results/E0_timing.json`, fetched with `modal volume get`). With about
480 steps per epoch at batch 256, the expected rate is 0.3 to 0.6 s per step on an A100. If it is far slower, look
at the data loading before launching the rest, and report the measured rate before continuing.

### 3. The four runs

Launch each detached, one at a time or in parallel as Modal allows:

```
modal run --detach ranker/modal_app.py --preset E0
modal run --detach ranker/modal_app.py --preset E0b
modal run --detach ranker/modal_app.py --preset E0c
```

Each writes `/vol/checkpoints/<run>/best.pt` (and `last.pt`) and `/vol/results/<run>.json` on the volume. Download
the record and `best.pt`:

```
modal volume get mass-spec-ranker-data results/E0.json results/ranker/E0.json
modal volume get mass-spec-ranker-data checkpoints/E0/best.pt build/ranker/checkpoints/E0/best.pt
```

If a run fails with an out-of-memory error, rerun it with `--overrides '{"batch_size": 128}'` and say so in the
record's notes and the report; nothing else may change. If early stopping ends a run after fewer than 5 epochs, report
it; do not restart with different settings.

### 4. Score each run on the laptop

For each of E0, E0b, E0c (and E1 if it is a new run), on both benchmark tiers:

```
.venv/bin/python -I ranker/score.py --tier 1 --condition class2 --checkpoint build/ranker/checkpoints/E0/best.pt --pool-tiers A --drop-visible-library
.venv/bin/python -I ranker/score.py --tier 2 --condition class2 --checkpoint build/ranker/checkpoints/E0/best.pt --pool-tiers A --drop-visible-library
```

Each writes the score files `results/benchmark/ranker_<run>_<row>@poolA_t<tier>_class2.scores.json` (the
per-molecule CSVs are gitignored) and appends a `benchmark` section to `results/ranker/<run>.json`. Tier 1 takes
about two minutes on this laptop per call, tier 2 longer; `ranker/embed.py --checkpoint ...` precomputes the pool's
structure embeddings once per checkpoint if you score the same checkpoint repeatedly (`--pool-embeddings`).

### 5. Decide the regime and define E1

Read the three runs on these numbers, in this order, all from the score files and run records:

1. `gain_over_blind` on tier 1 class 2, overall and on the `linked_subset` (the paired difference against the
   spectrum-blind control, with its 95 % interval). This is the number a run is read on; the absolute MRR includes
   what the structure encoder knows about library molecules without reading a spectrum.
2. The same on tier 2.
3. The validation `rest` group's MRR@25 at the best epoch, from the run record.
4. The diagnostics: the `tokens_unknown` rows should not score above the model rows by more than noise, and
   `e180_top5_wrong_share` on the np slice should stay near the window's enveda-180 share (about 0.09); if a run
   fails either, say so, since it means the conditions are acting as a library prior again.

Choose the regime with the best gain over blind; when intervals overlap, choose the simpler regime (frozen before
lower-frozen before all). Then E1:

- if the winner is E0c: E1 is that run. Copy nothing; record in the results table that E1 = E0c.
- otherwise: `modal run --detach ranker/modal_app.py --preset E1 --overrides '{"regime": "<winner's regime>"}'`,
  download and score it as in steps 3 and 4.

Add a dated row to the decisions table in `docs/rankers/class2_ranker.md`: question B decided, the regime, the numbers that
decided it (tier-1 gain over blind overall and linked, with intervals, for all three runs).

### 6. Record

- `results/ranker/README.md` (new): one table with a row per run (E0, E0b, E0c, E1) and columns: GPU, epochs run, best
  epoch, seconds per step, GPU hours, validation rest MRR@25, tier-1 class-2 MRR@25 (max), tier-1 gain over blind
  overall and linked (with intervals), tier-2 MRR@25 (max), tier-2 gain over blind, np-slice MRR@25, the spectrum-blind
  and library-first rows for reference, and the enveda-180 top-5 share on np. Below the table: the timing-run numbers,
  the decision on B with its reasoning, anything that deviated from this page, and the Modal cost if the dashboard
  shows it. Every number must be in a committed JSON under `results/`.
- `ranker/README.md`: replace the "(not run)" in the Modal section's heading with the date, and point to
  `results/ranker/README.md` for the results.
- Commit the records, the score files and the documentation; push the branch; comment on pull request #1 with the
  results table (`gh pr comment 1 --body-file <file>`).

## Report back

When done: the results table; the decision on B and the numbers behind it; whether E1 was a new run; every
deviation from this page; the measured seconds per step and GPU hours per run; anything you could not do. If a run
had to be stopped or restarted, say what happened and what the record contains.
