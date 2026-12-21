# The class-2 ranker

Current repository policy is centralized in [POLICY.md](../POLICY.md); this page documents procedures and evidence.

A spectrum encoder initialised from DreaMS and a structure encoder trained into one space with a contrastive loss,
so that a test molecule's spectra rank the structures of its 5 ppm pool window: the method for the novelty class
whose structure is in the pool but has no public spectra. The decisions are in `docs/rankers/class2_ranker.md` (binding), the
plan in `docs/rankers/class2_ranker_plan.md`. This page is how to run it, what the first pull request verified, the DreaMS
facts confirmed against the checkpoint on disk, and where the implementation departs from the plan.

Status (27 October 2026): the package, its tests, the presets E0 to E4, a CPU smoke run and the scoring of its
checkpoint on the benchmark's class-2 condition. No real experiment had been run at that point; those are Modal jobs the user
launches (below). E0, E0b, E0c and E1 ran on Modal on 28 October 2026, then E0c's replicate, E2, E4 and E6 (`results/ranker/README.md`). **The final checkpoint** (29 October 2026) is `final30`, E2's preset for 30 epochs on the cleaned table with MetaboBASE, Snyder and margheRita admitted: `build/ranker/checkpoints/final/best.pt` and `checkpoints/final/best.pt` on the volume, its tier-A structure embeddings in `build/ranker/pool_A_embeddings.npy` (`results/ranker/README.md`, "The final checkpoint"). Nothing in the first pull request touched Modal, Kaggle or any other external service: the only
downloads were the DreaMS checkpoint (`data/dreams/SOURCE.md`, through `scripts/download_raw.py --only dreams`) and
the `modal` client package.

## Layout

| module | what |
|---|---|
| `__init__.py` | paths: `build/ranker/` (caches, checkpoints, submissions), `results/ranker/` (run records) |
| `data.py` | the cleaned table's spectra as model inputs (DreaMS's preprocessing), the condition vocabularies, the hash split, the molecule-first sampler |
| `structures.py` | Morgan count fingerprints (radius 2, 4,096 bits), cached sparse per molecule key under `build/ranker/fingerprints/`, exact masses |
| `negatives.py` | the tier-A pool cache, the 5 ppm windows as ragged arrays, the isomer curriculum, the tier-B sampler and its on-the-fly fingerprints (`final30B`) |
| `dreams_layers.py` | DreaMS's layer code, vendored verbatim (MIT; commit `dbec3a0b`) |
| `backbone.py` | the checkpoint reader (restricted unpickler) and the DreaMS backbone's forward pass |
| `model.py` | the conditions (added into the precursor row by default; attended tokens as the experiment), the extended Fourier range, the freezing regimes, the fingerprint encoder, the graph-encoder stub, the pair model |
| `loss.py` | symmetric InfoNCE with and without appended hard negatives; the temperature |
| `train.py` | the presets, the loop, validation, checkpoints, run records; `--smoke` |
| `embed.py` | batch embedding; the precomputed tier-A structure embeddings |
| `score.py` | the benchmark run on the class-2 condition, max and mean over a molecule's spectra, the anchors and the gain over the spectrum-blind control; `--split-polarity` scores the both-mode molecules on their positive-mode and negative-mode spectra alone (E6), and `--polarity-draws N` adds the count-controlled split, one spectrum per polarity |
| `compare_runs.py` | the paired differences between two scored runs from their committed outputs (`max` and `mean`, the gains over blind, the linked subset, the slices and ion-mode groups, the polarity split), as `results/ranker/e6_pairs.json` |
| `polarity_control.py` | the count-controlled polarity split of several runs side by side and paired between runs, with the adduct head-to-heads and the peak counts of the drawn spectra, from the committed polarity JSONs alone, as `results/ranker/polarity_control.json` |
| `check_backbone.py` | the DreaMS facts and the step-0 equivalence measured on the real checkpoint (`results/ranker/backbone_check.json`) |
| `modal_app.py` | the Modal app (run from this laptop on 28 October 2026 for E0 to E4; `results/ranker/README.md`) |
| `tests/test_ranker.py` | 33 tests on synthetic data (one on the real checkpoint when it is present) |

## How it runs

Training molecules are the cleaned table's molecules minus the benchmark's keys (`benchmark/frozen/exclude_keys.txt`,
5,806 keys) and minus a validation set chosen by a deterministic hash of the key (3,000 molecules; 200 in the smoke
run). An epoch is one pass, in random order, over every training molecule that is not enveda-180-only plus a fresh
random subset of the enveda-180-only ones (a molecule whose library spectra all come from that synthetic screening
library; `build/ranker/library_keys.parquet`) sized so that they are at most 30 % of the epoch (`synthetic_cap`),
each molecule drawing one of its spectra; the batches alternate between mass-sorted runs of near-isobars and random
draws (`batch_mode: mixed`; `mass` or `random` alone are the alternatives), so that the in-batch negatives are not
separable by mass. A spectrum
becomes 101 rows of (m/z, intensity): the precursor pseudo-peak at intensity 1.1, the 100 most intense peaks in
ascending m/z, zero rows as padding; plus an adduct id and a multi-hot over 5 eV energy bins (an instrument-class id
is carried but, by default, not given a table: `use_instrument_token`), the adduct replaced by `unknown` with
probability 0.1 during training (`condition_dropout`) and the energy with probability 0.5 (`energy_dropout`; the
review found the energy and instrument tokens naming the source library, "Changes from the review"). The condition
vectors (zero-initialised tables of the backbone's width) are added into the precursor row's input embedding
(`condition_mode: additive`, exact at step 0; attending them as extra rows, `tokens`, is the experiment: "Deviations
from the plan", item 3). The structure side is the log1p Morgan count
fingerprint through a 4,096 to 2,048 to 1,024 network. Both encoders end in L2-normalised 1,024-d vectors; the loss
is symmetric InfoNCE at temperature 0.05 over the batch, with K = 16 structures from each molecule's tier-A window
appended as extra columns during the final 10 % of steps when the preset asks for them, half of them drawn from the
window's library molecules and half from its other molecules (`negative_library_share`; every positive is a library
molecule, so uniform draws would make membership a label). With `negative_pool_tiers: "AB"` and a
`negative_tier_b_share` s (0 and `"A"` by default, as in every run before `final30B`; docs/rankers/ranker_tierb_negatives.md),
round(K × s) of each positive's K come first from its window's tier-B rows (`negatives.TierBSampler`: the pool's 92 M
tier-B rows held as one-chunk Arrow arrays, about 8 GB; a uniform draw without replacement in the 5 ppm range that
leaves out the benchmark's and the batch's keys) and the tier-A draw takes the rest, so a window with fewer tier-B rows
hands the shortfall back; the drawn rows are fingerprinted on the fly (`negatives.TierBFingerprints`, 12 spawned
workers, `negative_tier_b_processes`, cached by key) and appended after the tier-A negatives. The record then gains a
`tier_b` entry per epoch and a `negatives` summary (draws, share of the K, windows without a tier-B row, unique
negatives per tier, fingerprints computed, cache hit rate, parse failures, seconds per curriculum step); validation
still ranks tier-A windows. Each epoch ends with a
mini-retrieval on the validation molecules (one spectrum each, the full tier-A window ranked by cosine; MRR@25, hit@1
and hit@25 overall and per source group, `enveda180` against `rest`); early stopping and `best.pt` follow the `rest`
group, the one that looks like the hidden test. Scoring embeds the benchmark's query spectra and each molecule's pool window,
combines the cosines over the molecule's spectra by max and by mean, and writes both as submissions through the
same code the notebook uses; it scores the same checkpoint again with the energy (and instrument) tokens forced to
`unknown` (`<combine>_tokens_unknown`), and on the same windows a library-first anchor (`library_first`: the window's
library molecules first, random within, seed 0; what membership alone buys) and a spectrum-blind control
(`spectrum_blind`: every window ranked by cosine to the run's mean query embedding; what a model scores by knowing
what a library structure looks like); with `--drop-visible-library` it adds `<combine>_drop_visible`, the model on
windows stripped of every candidate with library spectra visible under the condition (for class 2, every library
molecule except the hidden answers), and `spectrum_blind_drop_visible`, the blind control on those stripped windows. With `--split-polarity` (E6) it also
takes every molecule whose queries carry both polarities (a spectrum's polarity is the sign of its adduct's charge,
`clean/adducts.py`; the answers' `ion_modes` of `negative+positive`) and ranks the same windows from the same
candidate embeddings over its positive-mode spectra alone and its negative-mode spectra alone
(`<combine>_positive_only`, `<combine>_negative_only`); those rows hold only the both-mode molecules, so they are
scored as the scorer's per-molecule rank tables over that subset rather than as tier submissions (a missing molecule
would count as 0): MRR@25, hit@1 and hit@25 for positive alone, negative alone and all spectra (the `<combine>` row
restricted to them), the paired differences positive minus negative and all minus each, and the per-molecule
reciprocal ranks, written to `results/benchmark/ranker_<run>_polarity@poolA_t<tier>_class2.json` and, without the
per-molecule ranks, to the record under `t<tier>_class2_polarity_split`. With `--polarity-draws N` as well (the
count-controlled split, `results/ranker/README.md`, "The polarity gap with the spectrum count controlled") every query
spectrum of those molecules also ranks the window alone (`spectrum_alone`, one rank table over the spectra by the
scorer's rule), and N seeded draws of one positive-mode and one negative-mode spectrum per molecule
(`draw_spectra`: `default_rng([draw, crc32(molecule_id)])`, so every run reads the same spectra) give the rows
`positive_one` and `negative_one` (with one spectrum `max` and `mean` coincide), each molecule's reciprocal rank averaged
over the draws, their paired gap, every draw's own gap, the every-spectrum limit, the breakdowns by adduct and by peak
count, and each combine's all-spectra gap against the one-spectrum gap, under the new key `one_spectrum` of the same JSON
and `t<tier>_class2_polarity_one_spectrum` of the record; nothing else changes. `polarity_control.py` sets runs side by
side and pairs them from those JSONs, and adds the adduct head-to-heads ([M+H]+ against each negative adduct, each
positive adduct against [M-H]-) and the peak counts of the drawn spectra (each spectrum weighted by its chance of being
drawn; the spectrum-weighted table in the polarity JSON weighs molecules by their spectrum counts and is not the one to
read).
For every row it reports the enveda-180 share of its top-5 wrong guesses per
slice (`e180_top5_wrong_share`; a molecule is enveda-180 when all its library spectra come from that library,
`build/ranker/library_keys.parquet`) and the scores on the biology-linked subset of the answers (`linked_subset`:
answers whose pool row has any flag other than `in_coconut` and `in_library`; `build/ranker/linked_answers_t<tier>.txt`).
Every model row is then read against the blind control on its own windows: `gain_over_blind` is the paired bootstrap
difference in MRR@25 over the same molecules (`benchmark.scorer.paired_difference`: difference, 95 % interval, share of
resamples above zero, n), overall and on the linked subset. That difference is the number a real run is read on; the
absolute MRR includes whatever the structure encoder knows about library molecules without reading a spectrum. The
record also counts the answers found in their window (`counts.answer_in_window`), the coverage every row is bounded by.

## The smoke run

```
.venv/bin/python -I ranker/train.py --preset E0 --smoke
.venv/bin/python -I ranker/score.py --tier 1 --condition class2 --checkpoint build/ranker/checkpoints/E0_smoke/best.pt --pool-tiers A --drop-visible-library
```

The record is `results/ranker/E0_smoke.json` (training) with a `benchmark` section appended by the scoring; the
benchmark's own files are `results/benchmark/ranker_E0_smoke_<row>@poolA_t1_class2.scores.json`, one per row (`max`,
`mean`, `max_tokens_unknown`, `mean_tokens_unknown`, `library_first`, `spectrum_blind`, `max_drop_visible`,
`mean_drop_visible`, `spectrum_blind_drop_visible`). On the laptop (Apple silicon, 16 cores, CPU only, torch 2.14.1),
after the review fixes (28 October 2026):

| stage | what | time |
|---|---|---|
| data | the keys of 2,231,189 rows read; 2,000 + 200 molecules' fingerprints and 17,290 spectra loaded; 1,357 of the 2,000 training molecules (53.8 % of their spectra) and 132 of the 200 validation molecules are enveda-180-only; the tier-A pool (1,140,414 rows) windowed at 5 ppm (median 77 rows; library molecules are 60.0 % of the 214,198 training-window negatives); the validation-window candidates' fingerprints loaded (the caches were built by an earlier identical run; a cold run adds the fingerprinting and the 5 s pool cache) | 2.1 s |
| model | the checkpoint read and loaded, the regime applied: 95,549,381 frozen backbone parameters, two condition vectors (adduct, energy) added into the precursor row | 1.3 s |
| epoch 1 | 918 molecules (643 non-enveda-180 plus 275 enveda-180 under the 30 % cap) in 30 batches of 32, `mixed`; backbone frozen, 0.5 s per step; validation on 200 molecules (median window 77.5 rows, the answer present in every window) | 13.6 s + 1.6 s |
| epoch 2 | | 14.3 s + 1.6 s |
| whole run | | 35.7 s |
| scoring | 6,913 query spectra of 2,634 tier-1 molecules embedded twice, tokens as given and tokens unknown (99.7 s); 116,263 window candidates embedded from cached fingerprints (1.2 s); the visible-library and linked-answer sets read from their caches; nine submissions written and scored and the gains over blind computed | 115.3 s |

Validation (200 molecules, 68 of them not enveda-180): epoch 1 MRR@25 0.179 overall, 0.232 on the `rest` group,
0.151 on `enveda180`; epoch 2 0.216 overall (hit@1 0.125, hit@25 0.655), 0.299 on `rest`, 0.174 on `enveda180`
(best: epoch 2, selected on `rest`). Benchmark, tier 1, class 2, tier-A pool, MRR@25 with the 95 % interval
(`results/ranker/E0_smoke.json`, `benchmark`):

| row | MRR | hit@1 | hit@25 | gain over blind [95 %] | linked subset (n 1,193) | linked gain over blind | np slice | enveda-180 in top-5 wrong, np |
|---|---|---|---|---|---|---|---|---|
| `max` | 0.225 [0.212, 0.237] | 0.120 | 0.639 | +0.080 [+0.068, +0.092] | 0.194 | +0.033 [+0.017, +0.051] | 0.140 | 0.077 |
| `mean` | 0.222 [0.210, 0.234] | 0.117 | 0.631 | +0.077 [+0.065, +0.090] | 0.189 | +0.028 [+0.013, +0.046] | 0.136 | 0.077 |
| `max_tokens_unknown` | 0.225 [0.213, 0.237] | 0.120 | 0.643 | +0.080 [+0.068, +0.092] | 0.195 | +0.034 [+0.018, +0.051] | 0.146 | 0.070 |
| `mean_tokens_unknown` | 0.222 [0.210, 0.234] | 0.117 | 0.632 | +0.076 [+0.065, +0.089] | 0.188 | +0.027 [+0.011, +0.045] | 0.132 | 0.074 |
| `library_first` (anchor, no spectrum) | 0.372 [0.359, 0.387] | 0.225 | 0.789 | anchor | 0.379 | anchor | 0.357 | 0.245 |
| `spectrum_blind` (control, no query) | 0.145 [0.136, 0.155] | 0.060 | 0.535 | the control | 0.161 | the control | 0.093 | 0.112 |
| `max_drop_visible` | 0.260 [0.247, 0.274] | 0.147 | 0.689 | +0.092 [+0.080, +0.105] | 0.231 | +0.043 [+0.026, +0.061] | 0.175 | 0.000 |
| `mean_drop_visible` | 0.259 [0.246, 0.272] | 0.147 | 0.685 | +0.091 [+0.078, +0.103] | 0.226 | +0.039 [+0.022, +0.057] | 0.167 | 0.000 |
| `spectrum_blind_drop_visible` (control on the stripped windows) | 0.168 [0.158, 0.179] | 0.072 | 0.577 | the control of the drop rows | 0.187 | the control | 0.105 | 0.000 |

The gain over blind is the paired bootstrap difference in MRR@25 against the blind control on the same windows and
molecules (`gain_over_blind`; the drop rows against `spectrum_blind_drop_visible`); every resample of every gain above
was positive (`share_positive` 1.00).

The answer is in its 5 ppm window for 2,284 of the 2,634 molecules (0.867; `counts.answer_in_window`): 79 windows are
empty and get the fallback guess, and 271 non-empty windows miss their answer, whose tier-A row (every answer has
one: library membership is a tier-A flag, `results/pool/README.md`) lies more than 5 ppm from the query spectra's
consensus mass. Every row above is bounded by that coverage. `--drop-visible-library`
removed 36,629 of the 116,263 window candidates and emptied 6 more windows, none of them an answer's
(`answer_in_window_after_drop` 2,284). For scale, a random order of the same windows scores MRR 0.143 with hit@25
0.551 (`results/benchmark/formula_random@poolA_t1_class2.scores.json`); the 0.630 of `results/pool/README.md` is
the expected hit@25 of a random order at the molecules' true masses when the answer is in the window, not the
windows' coverage, and the model's realised hit@25 is its score file's (0.639 for `max`). Slices of the `max` row:
gnps 0.235 (n 2,365), np 0.140 (245), tb 0.105 (24).

Read plainly: the gain over blind is the number to read, and the share of the gain over random that it explains is
not fixed, as these two smoke runs show. A random order scores 0.143; the blind control, which ranks every window by
cosine to the run's mean query embedding and reads no query, scores what the structure encoder knows about library
molecules without a spectrum; the model's gain over it is what reading the spectrum adds. The run reviewed before the
conditioning changed (attended tokens; its table is in commit `43bb5e1`) read mostly as a spectrum-blind structure
prior: blind 0.154, model 0.172, so of its +0.029 over random +0.011 was the prior and +0.018 [+0.012, +0.026] the
spectrum, with +0.002 [−0.008, +0.013] on the biology-linked subset, nothing. The run above, with the conditions
added into the precursor row and otherwise the same seed, data and two frozen epochs, reads the other way: blind
0.145, model 0.225, so of its +0.082 over random +0.002 is the prior and +0.080 [+0.068, +0.092] the spectrum, with
+0.033 [+0.017, +0.051] on the linked subset. The only change between the two runs is the conditioning: the frozen
regime cannot undo the token mode's step-0 drift, so it was learning around a damaged backbone. The library-first
order, which reads no spectrum either, still scores well above the model (0.372 against 0.225). Hiding the energy
token now moves the rows by at most 0.006 (the energy dropout of 0.5 is doing its work). None of this is a result
(two frozen epochs over 918 molecules); it is the proof that the loop trains and scores end to end, and the
gain-over-blind columns are what every real run is read on.

## The experiments on Modal (run 28 October 2026)

E0, E0b, E0c and E1 were run on Modal on 28 October 2026 and scored on this laptop, then the E0c replicate, E2 and E4; the
results tables, the timing-run numbers, the decisions on questions B and 4 and on the DreaMS initialisation are in
`results/ranker/README.md`.

The presets: `E0` fingerprint encoder, batch negatives, backbone frozen; `E0b` lower half of the transformer frozen;
`E0c` everything at a low learning rate; `E1` the chosen regime (`all`: E0c, decided 28 October 2026, `results/ranker/README.md`), batch negatives; `E2` E1
plus the isomer curriculum; `E3` the graph encoder (a stub that raises); `E4` E2 with the backbone from scratch at
matched compute (E2's preset with only the initialisation changed, so the epochs, batch and steps are the same by
construction; when early stopping ends one of the two sooner, the matched reading runs the other with the same
`--epochs`); `E6` E2 with the positive-only training molecules subsampled so that the molecules with positive spectra
equal those with negative spectra (`match_polarity_molecules`, below; run 28 October 2026, `results/ranker/README.md`,
"E6"). Defaults: batch 256, AdamW, learning rate 1e-5 on pretrained weights and 1e-3 on new ones; a from-scratch
backbone (E4) is its own optimiser group at `lr_scratch` 1e-4, DreaMS's own pretraining rate, under a linear warm-up
of `scratch_warmup_steps` (5,000, as DreaMS pretrained at batch 256; clamped to a tenth of the run's steps, so a
20-epoch run of about 10,000 steps warms up over about 1,000 and the 60-step smoke over 6) that multiplies the run's
schedule, after which the group follows the same cosine decay and curriculum restart as the others (the run record's
`schedule` has the clamped value, and every epoch records each group's rate at its last step, `lr`); one frozen
warm-up epoch before the regime applies (none when the regime is frozen or the backbone is
from scratch), cosine decay over all steps, bfloat16 autocast on CUDA (the m/z front end always in float32), gradient
clipping at 1.0, 20 epochs, early stopping on validation MRR@25 with patience 3, deferred in the presets with the
isomer curriculum until its first step has run (otherwise a run that plateaus before the final 10 % never sees a hard
negative and E2 silently equals E1); conditions: adduct and energy (`use_instrument_token: false`), added into the
precursor row (`condition_mode: additive`; `tokens` is the experiment), the adduct
dropped to `unknown` with probability 0.1 (`condition_dropout`) and the energy with 0.5 (`energy_dropout`); enveda-180
molecules at most 30 % of an epoch (`synthetic_cap`); batches `mixed` (`batch_mode`); hard negatives half from the
window's library molecules (`negative_library_share`); with the curriculum, the
learning rate restarts at 0.3 of peak when it starts (`curriculum_lr_restart`), with a 200-step linear warm-up
(`curriculum_warmup_steps`, clamped to half the curriculum's steps) and a cosine decay to the end, and `best.pt` is
chosen among the epochs after the curriculum has run (an interim `best.pt` is kept before that).
`E6` is E2 with `match_polarity_molecules` on: after the benchmark exclusion, the validation split and the fingerprint
check, and before the sampler, with N the training molecules that have a negative-mode spectrum (the sign of the
adduct's charge), B those with both polarities and P those with positive-mode spectra only, a random subset of the
positive-only molecules of size N − B is kept (a fresh generator at the run's seed) and the rest leave training, so
that the molecules with positive spectra equal the molecules with negative spectra; every spectrum of every kept
molecule stays, the validation set is untouched, the enveda-180 cap and the sampler then apply to the reduced set,
and the counts (overall and for the enveda-180-only group) go to the record's `data.polarity_match` (the flag is off
in every other preset, whose molecule set and record are unchanged). `--set key=value` overrides any config field (`train.py --help`).

Nothing below had been executed at the first pull request; the commands were run on 28 October 2026 (`results/ranker/README.md`).
`ranker/modal_app.py` expects a volume with the library, the pool, the DreaMS
checkpoint and, for scoring, the benchmark's derived tables:

```
modal volume create mass-spec-ranker-data
modal volume put mass-spec-ranker-data build/clean/combined.parquet combined.parquet
modal volume put mass-spec-ranker-data build/pool/pool.parquet pool.parquet
modal volume put mass-spec-ranker-data data/dreams/ssl_model.ckpt ssl_model.ckpt
modal volume put mass-spec-ranker-data build/benchmark/tier1_queries.parquet benchmark/tier1_queries.parquet   # and tier2, the answers, key_cache.parquet
modal run ranker/modal_app.py --preset E0 --smoke      # the smoke configuration on an A100
modal run ranker/modal_app.py --preset E0              # one A100; /vol/checkpoints/E0, /vol/results/E0.json
modal run ranker/modal_app.py --preset E0 --score --tier 1
modal volume get mass-spec-ranker-data checkpoints/E0/best.pt build/ranker/checkpoints/E0/best.pt
.venv/bin/python -I ranker/score.py --tier 1 --condition class2 --checkpoint build/ranker/checkpoints/E0/best.pt
```

Scoring on the remote box from the downloaded checkpoint is the intended path, so that every reported number comes from
a committed script. `ranker/embed.py --checkpoint ...` precomputes tier A's structure embeddings once per checkpoint
(`build/ranker/pool_A_embeddings.npy`, float16, with a key index) for repeated scoring (`score.py --pool-embeddings`);
the key index records a digest of the structure encoder, and `score.py` refuses a file made by another checkpoint. The file on disk since 29 October 2026 is the final checkpoint's (`final30`, digest `b438d063…`).

## Tests

```
.venv/bin/python -m pytest -q tests/test_ranker.py     # the ranker's tests; the whole suite is POLICY.md's push check
```

The ranker's tests use a tiny random backbone of DreaMS's architecture (2 layers, width 32) and a synthetic library
(ten of its molecules marked enveda-180), pool and exclusion list: preprocessing (top-100, the pseudo-peak, padding,
merged energies, unknown ids, the adduct and energy dropout rates at 0 and 1, the tokens-unknown batch), the hash
split, the sampler (the synthetic cap, a fresh subset per epoch, the batch modes' mass spread and coverage),
fingerprints (sparse round trip, a parse failure recorded, the cache growing), windows (self and benchmark keys
excluded from negatives, the batch's own molecules never a shared negative, K respecting small windows, the
library-split draws and their fallbacks, rows dropped with empty windows kept, the curriculum's start step and early
stopping waiting for it), the loss against hand-computed values with and without hard negatives, the model (shapes,
unit norm, step-0 equivalence, the instrument-token flag and its checkpoint round trip, the float32 front end under
bf16 autocast on the stand-in and on the real checkpoint when present, the regimes' `requires_grad`, the
learning-rate groups with E4's backbone in its own `scratch` group, the curriculum's restart schedule, the from-scratch
warm-up's values and clamp and a 20-epoch synthetic E4 run's recorded rates, E4 as E2 at matched compute), one training step of the smoke
configuration for E2 and E0 writing a run record and a checkpoint with the group validation and the selection, the
benchmark keys checked absent from the run's molecules and negatives, a three-epoch run selecting `best.pt` from the
curriculum, and the scoring path (combine rules, a checkpoint reloaded, one row per molecule, at most 25 guesses, the
fallback on an empty window, forbidden keys never proposed, the tokens-unknown rows, the anchors, the drop, the
linked subset and the visible library, the enveda-180 share, precomputed pool embeddings refused for another
checkpoint), and E6's two surfaces: the polarity match (the counts N, B, P, kept and dropped on a hand-made table and
on a synthetic library with positive-only and negative-only molecules, the order preserved, the same draw at the same
seed and another at another, the validation set untouched, every spectrum of a kept molecule kept, the E2 molecules
and record unchanged with the flag off, the preset E2 plus the flag, the record's counts after a training step) and
the polarity split (the polarity from the adduct's charge, the single-polarity rows holding only the both-mode
molecules and equal to a run on those spectra alone, the counts, the subset scores and paired differences against
hand-computed values), and the count-controlled split (the `spectrum_alone` row holding every spectrum of the both-mode
molecules and only those, each equal to a run on that spectrum alone by max and by mean, the other rows unchanged by the
flag; the draw seeded, deterministic, one spectrum per polarity, other draws other spectra; the averaging over draws, the
per-draw values, the every-spectrum limit, the adduct and peak breakdowns and the count control against hand-computed
values; `score()` end to end on a synthetic tier writing only the two new keys, every other key, row and score file as
`--split-polarity` alone writes them; `polarity_control.py`'s pairs, refused when the two runs' spectra differ, its adduct head-to-heads and its draw-weighted peak bins against
hand-computed values).

## The DreaMS backbone, confirmed against the checkpoint (27 October 2026)

`results/ranker/backbone_check.json` (from `ranker/check_backbone.py`) holds the values; the vendored source is
`ranker/dreams_layers.py` (line numbers below are in the original files of commit `dbec3a0b`, fetched from
github.com/pluskal-lab/DreaMS).

| fact | value | where |
|---|---|---|
| width | d_model 1,024 = d_peak 44 + d_fourier 980 | the checkpoint's `hyper_parameters.args`; `dreams/models/dreams/dreams.py` 43 (`d_model = sum(...)`) |
| depth, heads | 7 layers, 8 heads, head width 128 | args `n_layers`, `n_heads` |
| parameters | 95,549,381 in the backbone (5,997 of them the fixed Fourier frequencies); 116,051,429 with the pretraining heads `ff_out` (20,000 × 1,024 + 20,000) and `ro_out` (2,048) that are dropped | `backbone_check.json`; the state dict's keys |
| Fourier layout | `lin_float_int`: 5,997 frequencies, periods 0.0002 to 0.9998 Da in steps of 0.0002 (4,999, from `x_min = max_tbxic_stdev = 1e-4`) then 2 to 999 Da in steps of 1 (998, from `x_max = max_mz = 1000`); features are `cos` of all then `sin` of all (11,994); not trainable (`fourier_trainable: false`) | `dreams/models/layers/fourier_features.py` 25-28 (the layout), 33 (the parameter) and 38 (`cos` then `sin`); args |
| front end | `ff_fourier`: 11,994 → 512 → 512 → 512 → 512 → 980, ReLU after every layer including the last, dropout 0.1 between; `ff_peak`: Linear(2, 44) + ReLU on (m/z / 1000, intensity); concatenated to 1,024 | `dreams.py` 70-89 (construction) and 152-160 (forward); `feed_forward.py` |
| m/z-difference attention bias | `graphormer_mz_diffs: true`, non-parametrised: every head's logits get `sum_d (f_i - f_j)_d` over the 980-d `ff_fourier` outputs of rows i and j | `dreams.py` 172-174; `dreams/models/dreams/layers.py` 94 |
| encoder | pre-norm, LayerNorm (15: two per layer and a final one), fused QKV weights without biases (`no_transformer_bias: true`), feed-forward 4 × width with ReLU and no biases, dropout 0.1 on attention, residuals and feed-forward in pretraining | `layers.py` 11-32 (attention), 143-167 (feed-forward), 184-200 and 237 (the encoder and its final norm) |
| precursor token | prepended at row 0 with intensity 1.1 (`prec_intens`); the embedding is the row-0 output after the final norm | `dreams/utils/data.py` 148-150 and `dreams/utils/spectra.py` 363-366; `dreams/models/heads/heads.py` 86-90 (`embs[:, 0, ...]`) |
| padding | zero rows; `padding_mask = spec[:, :, 0] == 0`; applied as `masked_fill_(mask.unsqueeze(1).unsqueeze(-1), -1e9)`, which masks the **query rows** of padding tokens (uniform attention there) and leaves padding rows visible as keys, so real tokens attend the identical "null peak" rows and the amount of padding matters; every spectrum is padded to 101 rows as in DreaMS's own inference | `dreams.py` 142 and `layers.py` 98 |
| pretraining | masked-peak classification into 0.05 Da bins with a focal loss (`mask_mz_hot`), retention-order loss weight 0.2, 60 peaks per spectrum, m/z shift augmentation; Lightning 2.0.8, epoch 6, step 71,500 | args |
| data format A | precursor and fragments at most 1,000 Da, 3 to 128 peaks, charge 1 | `dreams/utils/dformats.py` 97-107 |
| bfloat16 | the front end must stay float32: with everything under CPU bf16 autocast the precursor embedding agrees with fp32 at a mean cosine of 0.241 (minimum −0.007) on 200 library spectra; with the front end in float32 and only the transformer under autocast, 0.99997 (minimum 0.99995; the default additive encoder) | `backbone_check.json`, `bf16_autocast` (`check_backbone.py`) |

The m/z is divided by 1,000 only in `ff_peak`'s input; the Fourier features take the raw m/z, and above 1,000 Da the
integer-period block (2 to 999 Da) aliases, which is what the two added periods (2,000 and 4,000 Da) address.

## Deviations from the plan

1. **The DreaMS package is not installed; its layer code is vendored.** `dreams` on PyPI is an unrelated project
   (electromagnetic scattering). The repository's `setup.py` pins `rdkit==2023.9.6` (the scorer needs 2026.03.3),
   `torch==2.2.1`, `pandas==2.2.1`, `pyarrow==15.0.2`, `numpy==1.25.0`, `numba==0.58.0`, `scikit-learn<1.6`,
   `plotly==5.20.0` and `matchms==0.27.0` (itself `numpy<1.27`, `numba<0.60`, Python `<3.13`), plus pyopenms, h5py, umap,
   igraph, wandb and a second git package; and its model module imports `dreams.utils.data`, which imports matchms,
   h5py, umap, igraph, pynndescent and pytorch_lightning. No set of `uv` overrides makes that importable next to the
   project's pins. `ranker/dreams_layers.py` is the three layer files of commit `dbec3a0b` verbatim (one helper
   inlined, one class renamed to avoid a clash), under their MIT licence; `ranker/backbone.py` reproduces the ten
   lines of `DreaMS.forward` the backbone needs. The checkpoint loads with `strict=True`, which fixes every parameter
   name and shape; the forward pass is the same arithmetic in the same order except for the attention bias (item 4).
2. **The checkpoint is read with a restricted unpickler.** `ssl_model.ckpt` pickles its arguments as an
   `argparse.Namespace` with a `pathlib.PosixPath` and two objects under DreaMS's old package name
   (`msml.utils.dformats.DataFormatA`, `msml.utils.data.SpectrumPreprocessor`). `read_checkpoint` uses torch's
   weights-only unpickler with inert stand-ins registered under those names; it admits tensors, plain containers
   and those four classes and refuses everything else, so nothing from `data/` executes. The model arguments are
   read from the Namespace, which is also where width, depth and heads come from, as the design notes expected.
3. **Condition tokens attended like peaks are not a no-op at step 0.** With every table at zero, a token's
   residual-stream value is zero but LayerNorm maps it to its bias, so its key and value are not zero, and even if
   they were, the extra keys renormalise every peak's softmax. Measured on 1,000 library spectra below 1,000 Da
   (`backbone_check.json`, with the default two tokens, adduct and energy): the token-mode encoder at step 0 has a
   mean cosine of 0.806 (median 0.818, minimum 0.437) to the unmodified backbone's precursor embedding, with a
   maximum absolute difference of 0.20 (0.783, 0.795, 0.424 with the instrument token as a third). The
   "added to the precursor token" alternative of the design notes is exact (maximum difference 0.0). The first
   pull request kept tokens as the default per the decision; since the third review the additive form is the
   default (`condition_mode: "additive"`; the amendment of 28 October 2026 in `docs/rankers/class2_ranker.md`) and
   `"tokens"` the experiment, because the design notes' reason "keeps the pretrained behaviour at step 0" holds for
   the additive form only, and a fine-tune that starts 0.2 away from the pretrained point has to relearn it first
   (the frozen regime cannot). `backbone_check.json`, `step0.default`, records that the default mode is exact on the
   real checkpoint, and the script fails if it is not. The step-0 tests prove the Fourier extension exact under
   either mode and the condition path exact in additive mode, with the adduct, the energy, the instrument flag, the
   energy dropout and the tokens-unknown control all acting through the added vectors; in token mode they prove the
   tables are zero and that at step 0 every condition gives the same output. If tokens are ever tried, it should be
   with a key-logit gate on the token rows initialised near −5 so that they enter the softmax as a no-op; the gate
   is not built.
4. **The m/z-difference attention bias is computed from row sums.** The plan's DreaMS notes did not mention the
   graphormer bias, which the released checkpoint uses. DreaMS materialises `(B, N, N, 980)` differences and sums the
   last axis; `sum_d (f_i - f_j)_d = s_i - s_j` with `s = f.sum(-1)`, so the backbone passes a `(B, N, N, 1)` tensor
   of `s_i - s_j` through the same attention code: the same number without the 980-wide intermediate (10.9 GB for a
   batch of 256). For the inserted condition tokens, which have no m/z, the bias of every pair that involves a
   token is zero.
5. **The Fourier extension's columns are a separate layer.** Rather than widening `ff_fourier.ff[0].weight` in
   place, the two added periods and their four zero-initialised input columns live in `FourierExtension`, a
   bias-free linear layer added to the first layer's pre-activation, the same arithmetic, so the `frozen` and
   `lower_frozen` regimes can train the added columns while the pretrained columns stay fixed. The added
   frequencies follow DreaMS's trainability (fixed).
6. **"Frozen" still needs the backward pass through the transformer.** The design notes expected the frozen regime to
   need no backward pass; the condition tokens and the Fourier columns sit at the encoder's input, so their
   gradients come through all seven layers (0.59 s against 0.27 s for the forward alone on a CPU batch of 32). The
   regime saves the weight gradients and the optimiser state, not the activations.
7. **Model inputs use 100 peaks; pretraining used 60.** The checkpoint's `max_peaks_n` is 60 (the pretraining trim),
   while DreaMS's own inference API trims to 100, which the plan adopted. Kept at 100 as planned; the fact is noted
   because the padding semantics (above) make the row count matter.

## Routine choices the plan left open

- Split: `blake2b` of the key, 64 bits; the validation set is the `n_val` smallest hashes among non-benchmark
  molecules, the smoke's 2,000 training molecules the next 2,000 in hash order (deterministic, position-free).
- Conditions: adducts are `clean/adducts.py`'s 56-entry vocabulary plus `unknown`; instrument classes are the seven
  strings `clean/instruments.py` can return (`timsTOF`, `Orbitrap`, `QTOF`, `FT-ICR`, `ion trap`, `QQQ`, `unknown`; the
  cleaned table holds no FT-ICR rows) and score-time `instrument_type` strings are classified by the same function;
  energies are 30 bins of 5 eV from 0 to 150 plus `unknown`, with energies at or above 150 eV (2,663 of the library's
  values) in the last bin and null or empty lists (241,517 library rows) as `unknown`.
- The frozen backbone runs in eval mode (DreaMS's dropouts off, deterministic features); the other regimes train
  with DreaMS's dropout 0.1. Weight decay 0.01 on every trainable parameter. No linear warm-up for a DreaMS-initialised
  run: the frozen epoch is the warm-up, and the cosine decay spans all steps; the from-scratch backbone (E4) is the
  exception ("The experiments on Modal").
- Mixed precision is bfloat16 (DreaMS masks with `-1e9`, which overflows float16), on CUDA only, for the transformer
  and the structure encoder; the m/z front end (Fourier features, the extension, `ff_fourier`, `ff_peak`, the
  attention-bias row sums) always runs in float32 inside an autocast-disabled region, and the InfoNCE logits are
  computed in float32 outside the autocast region. One rule (`PairModel.autocast`, from the checkpoint's
  `mixed_precision`) serves training, validation, `embed.py` and `score.py`, so a checkpoint is scored on the
  precision path it trained on. CPU bf16 is about ten times slower than fp32 here, so it is never enabled on CPU.
- Hard negatives: the union of up to K rows per molecule, unique, shared across the batch's spectrum-to-structure
  logits, with the batch's own molecules left out (a shared column holding another spectrum's answer would be a
  false negative); a molecule whose window holds nothing but itself and benchmark keys contributes none.
- Validation ranks the molecule's full window (its own row and any benchmark key included), one spectrum per
  molecule drawn with a per-epoch seed; a molecule whose key is not in its window counts as a miss (none of the
  smoke's 200). Training windows are fingerprinted only when hard negatives are on.
- Caches under `build/ranker/`: `pool_A.parquet` (the tier-A rows, 5 s to build), `fingerprints/library.parquet` and
  `fingerprints/pool_A.parquet` (sparse, growing as runs need more keys, parse failures remembered). Checkpoints are
  plain dictionaries of tensors and primitives (`best.pt`, `last.pt` per run), loaded weights-only.
- Scoring: the consensus mass is the median neutral mass over the molecule's spectra as in `predict.methods.rank`;
  candidates without a fingerprint are skipped; an empty window gives the fallback guess; class 1 and class 3 are
  refused.
- Pool rows and library molecules carry the scorer's key, so a library molecule's own pool row is found by key; the
  pool's `exact_mass` and the library molecule's RDKit mass agree within the window for all 200 smoke validation
  molecules.

## Changes from the review (28 October 2026)

Two reviews of the first pull request (correctness, then the deep-learning design) and a third of the review commits
led to these changes; the earlier review commits are in the git log (`git log --oneline main..ranker`). Each has a
test in `tests/test_ranker.py`.

1. **bf16 autocast corrupted the m/z encoding (critical).** Under autocast the Fourier matmul `2π·m/z @ b` and the
   feed-forwards consuming it ran in bfloat16, whose 8 significant bits turn 2π·m/z at 500 Da into steps of about
   1.3 Da, so every sub-dalton period (4,999 of DreaMS's 5,997) became noise. The front end now runs in float32 inside
   `torch.autocast(enabled=False)` and the embeddings are cast to the surrounding dtype for the transformer
   (`SpectrumEncoder.front_end`, `DreamsBackbone.front_end`), in both condition modes; validation, `embed.py` and
   `score.py` follow the checkpoint's `mixed_precision` flag through `PairModel.autocast`. Measured by
   `check_backbone.py` (`backbone_check.json`, `bf16_autocast`, CPU bf16 autocast on 200 library spectra): see the
   DreaMS table above. Tests: the stand-in backbone with DreaMS's Fourier layout and, when the checkpoint is present,
   the real one, at cosine above 0.99 to the fp32 forward.
2. **The instrument and energy tokens encoded the source library (critical).** In the library, timsTOF is 98.6 %
   enveda-180 and enveda-180 always carries known energies, so "timsTOF with a known eV" meant "synthetic screening
   compound", the bucket every hidden-test spectrum falls into; on the smoke checkpoint the review measured the
   tier-1 `np` slice at MRR 0.097 with the tokens as given against 0.130 with them unknown, and an enveda-180 share
   of 0.15 against 0.009 among the top-5 wrong guesses. Now: the instrument token is off by default
   (`use_instrument_token: false`, the code path kept for a later experiment; two tokens, adduct and energy), the
   energy token is dropped to `unknown` with probability 0.5 on every row (`energy_dropout`, separate from the 0.1
   `condition_dropout` the adduct keeps), and `score.py` always adds the `<combine>_tokens_unknown` rows and the
   enveda-180 share of the wrong guesses (above). Decision 3 is amended in `docs/rankers/class2_ranker.md`. Tests: the two
   dropout rates, the token count and tables with the flag off and on, the flag's round trip through a checkpoint
   (and an old checkpoint without it), the tokens-unknown batch, the share computation, and the scoring rows.
3. **Molecule-first sampling made the epoch 68 % enveda-180 (high).** The sampling decision counted spectra: with the
   benchmark keys excluded, enveda-180 is 55.8 % of the training spectra but 68.1 % of the training molecules (the
   review's measurement), so sampling molecules first made the epoch more synthetic. Now an epoch takes every
   non-enveda-180 training molecule and a fresh random subset of the enveda-180 ones capped at 30 % of the epoch
   (`synthetic_cap`; `data.MoleculeSampler`), the run record counts both groups (`data.enveda180_*`,
   `epoch_molecules`), validation reports every metric per group and overall, and early stopping and `best.pt`
   follow the `rest` group (`train.selection_metric`; the overall value when the validation set has no such
   molecule). The sampling decision is amended in `docs/rankers/class2_ranker.md`. Tests: the cap's size and a fresh subset
   per epoch with every other molecule once, the no-cap and all-synthetic cases, the group validation and the
   selection on the synthetic smoke run, and the fallback.
4. **In-batch negatives were separable by mass (high).** A random batch of 256 holds 0.06 expected negatives within
   5 ppm of a positive (the review's measurement), so batch-negative training mostly learned mass matching.
   `batch_mode` (`MoleculeSampler`): `random` as before; `mass` sorts the epoch's molecules by exact mass and cuts
   contiguous batches from a random offset per epoch (the sorted sequence rotated by the offset, so one batch per
   epoch wraps from the heaviest to the lightest) and shuffles the batch order; `mixed`, the default, splits the
   epoch at random into a mass-cut half and a random half and alternates their batches. The loss is unchanged. Test:
   `mass` batches have a median mass spread below a twentieth of `random` ones (a few Da against hundreds), every
   molecule appears once per epoch in every mode, the batch count matches `batches_per_epoch`, and all but the wrap
   batch are contiguous in mass order with the offset changing between epochs.
5. **The hard-negative curriculum ran at a near-zero learning rate (high).** The cosine decay leaves 0.16 % of the
   learning-rate budget to the final 10 % of steps, and `best.pt` was chosen over all epochs, so the scored E2 was
   effectively E1. Now `model.curriculum_restart` restarts the schedule when the curriculum starts: a linear
   warm-up over `curriculum_warmup_steps` (200; clamped to half the curriculum's steps) to `curriculum_lr_restart`
   (0.3 of peak), then a cosine decay to the end of training; before the start the schedule is the plain cosine.
   When the curriculum is enabled, `best.pt` is selected among the epochs after it has run: the selection (best
   value and patience) restarts at the first such epoch and the record says so (`best.selected_from_epoch`); an
   interim `best.pt` is kept before that, so an interrupted run still has one; `last.pt` is unchanged. Tests: the
   schedule's values before, at and after the restart, and a three-epoch synthetic run whose `best.pt` is the
   curriculum epoch with the restarted rate.
6. **The class-2 benchmark rewards library membership, and E2's negatives taught it (critical, from the correctness
   review).** Every benchmark answer is a library molecule, about a quarter of a tier-1 window is, and the pool
   isomers drawn uniformly as hard negatives are mostly not, so E2 could lower its loss by scoring library-like
   structures high and the benchmark would reward it. Three parts: (a) `Curriculum.sample` draws half of the K from
   the window's library molecules and half from its other molecules (`negative_library_share`, 0.5; each half falls
   back to the other when short; the library set is the cleaned table's keys, flagged on the windows); (b) `score.py`
   adds the `library_first` anchor, the `spectrum_blind` control and the `linked_subset` scores to every run (above);
   (c) `score.py --drop-visible-library` adds the `<combine>_drop_visible` rows, off by default. The measured facts
   are in the next section. Tests: the split's counts and fallbacks and the draws (2 + 2 of K = 4, varying, the
   batch's own keys out of both halves, an unflagged window all "other"), the anchor's order and determinism, the
   blind control on the same windows, the drop, the linked subset from a pool with flags (tier B and
   membership-only rows excluded) and its cache, the visible library under class 2 and class 1, and the subset
   scores.
7. **The gain over the spectrum-blind control was left to the reader, and the README read hit@25 as a coverage
   bound (from the third review).** The `spectrum_blind` row sat beside the model rows with no difference and no
   interval, so a run's class-2 claim had to be inferred from two absolute numbers whose bootstrap intervals
   overlap for reasons unrelated to the model. Now `score.py` reads every model row (`max`, `mean`, the
   `tokens_unknown` and the `drop_visible` rows) against the blind control on its own windows with
   `benchmark.scorer.paired_difference` over the same molecules (`gain_over_blind`: difference, 95 % interval,
   share of resamples above zero, n; overall and on the linked subset), adds `spectrum_blind_drop_visible` so the
   stripped-window rows have a control on their windows, counts the answers found in their window
   (`counts.answer_in_window`), and writes all of it to the run record; the smoke table above carries the gain. The
   sentence that read the random-order hit@25 of 0.630 as the windows' coverage is corrected above: that number is
   the expected hit@25 of a random order at the true mass, coverage is the share of answers in their window, and the
   model's realised hit@25 is its score file's. Tests: the gain on hand-made rank tables (the pairing over the common
   molecules, the linked subset, the anchors excluded, the drop rows read against the stripped-window control) and,
   end to end, the blind-drop row and the coverage counts.
8. **Attended condition tokens drifted the backbone at step 0 (from the third review).** Deviation 3 measured it
   (mean cosine 0.806 to the unmodified backbone with zero tables) and kept tokens as the default anyway. Now
   `condition_mode` defaults to `additive` in `model.py` (`DEFAULT_CONDITION_MODE`, `SpectrumEncoder`,
   `build_model`) and in `train.Config`: the condition vectors are added into the precursor row's input embedding,
   which is exact at step 0; the energy dropout of 0.5, the instrument flag and the tokens-unknown scoring row act on
   the batch and so are unchanged. `tokens` stays selectable as an experiment (with a key-logit gate near −5 if it
   is tried; not built). `check_backbone.py` reports the default mode's step-0 equivalence under `step0.default`
   and fails if it is not exact, and measures bf16 and the regimes on the default encoder. Decision 3 is amended
   again in `docs/rankers/class2_ranker.md`. Measured on the smoke run, with the same seed, data and two frozen epochs and
   the conditioning the only change: validation `rest` MRR@25 0.215 to 0.299, tier-1 `max` 0.172 to 0.225 and its
   gain over blind +0.018 to +0.080 (the smoke section above against the table in commit `43bb5e1`), what the
   frozen regime recovers once it no longer starts 0.2 away from the pretrained point. Tests: the defaults in the
   model and the config, the exactness with the default
   two tokens and the Fourier extension, the backbone's own sequence length against the token mode's, every condition
   acting through the added vectors, the dropout and the control as the same batch, the round trip through a
   checkpoint.
9. **E4 trained its from-scratch backbone at the new-parameter rate with no warm-up (from the third review).** The
   earlier fix moved the from-scratch backbone out of the 1e-5 group into the 1e-3 one, so a 95 M-parameter
   transformer trained from random weights at ten times the rate DreaMS itself was pretrained with and without the
   warm-up transformers need. Now `Config` has `lr_scratch` (1e-4, DreaMS's pretraining rate) and
   `scratch_warmup_steps` (5,000, DreaMS's; clamped to a tenth of the run, `train.scratch_warmup_steps`),
   `parameter_groups` puts the from-scratch backbone in its own `scratch` group, and `group_learning_rates`
   multiplies that group's rate by `model.linear_warmup` for the first steps of the run; after the warm-up the group
   follows the cosine decay and the curriculum restart like the others. `E4` is defined from `E2`'s preset with only
   `backbone_init` changed, so the two share epochs, batch and steps. The run record gains `schedule` (the steps, the
   curriculum's start, both warm-ups, the groups' base rates) and each epoch its groups' rates. Tests: the E4 config
   against E2's, the groups, the clamp (5,000; a tenth of the run; at least one; none for DreaMS weights), the
   schedule's values during and after the warm-up and under the curriculum restart, and a 20-epoch synthetic E4 run
   whose record shows the clamped warm-up and the rates at each epoch's last step.

## What the benchmark can and cannot say about class 2

The benchmark's class-2 condition hides a library molecule's spectra and keeps its structure in the pool. Its answers
are therefore all library molecules, while the hidden test's class-2 molecules, by definition, have no public spectra
and are never library molecules. Anything that scores library structures high gains on the benchmark and loses on
the test. Measured facts (the committed sources in brackets):

- In the tier-1 windows at 5 ppm, 24.2 % of the non-answer tier-A candidates are library molecules (the correctness
  review's probe); drawing hard negatives uniformly from the window therefore made about 76 % of them non-library
  while every positive was a library molecule. On the smoke run's 2,000 training molecules, 68 % of them enveda-180
  whose windows are full of other enveda-180 molecules, library molecules are 60.0 % of the 214,198 window negatives
  (`results/ranker/E0_smoke.json`, `data.train_window_negatives_library_share`); the full training split sits
  between the two figures.
- An order that reads no spectrum, library molecules first and random within, scores MRR 0.372 [0.359, 0.387] on
  tier 1 class 2 (`ranker_E0_smoke_library_first@poolA_t1_class2.scores.json`; hit@1 0.225, hit@25 0.789) against
  0.143 for a random order of the same windows (`formula_random@poolA`, `results/pool/README.md`) and 0.225 for the
  smoke checkpoint: membership alone is worth about +0.23, more than any ranker gain so far. The `spectrum_blind`
  row (0.145 for the smoke checkpoint) says how much of a run's score is explained without reading the query at
  all; the run's `gain_over_blind` (+0.080 [+0.068, +0.092] for the smoke `max` row, +0.033 [+0.017, +0.051] on the
  linked subset) is the part that is not.
- The `linked_subset` scores (answers that tier A would hold through PubChem's biology links alone, 1,193 of the
  2,634 tier-1 molecules; smoke `max` 0.194, library-first 0.379) are the closest the benchmark comes to the test's
  natural-product-like class-2 molecules; the `np` slice (245 Enveda natural-product examples) is the other proxy.
  Both are still library molecules, and the library-first order scores them just as well.
- `--drop-visible-library` removes every candidate with visible library spectra (36,629 of the 116,263 tier-1
  window candidates; 6 windows emptied): for class 2 that leaves, besides the answer, only non-library candidates
  and the tier's other hidden answers, so it is the pessimistic view in which membership cannot help at all; it also
  shrinks the windows (the smoke `max` row rises from 0.225 to 0.260 on them, and the blind control from 0.145 to
  0.168), so its absolute numbers are not comparable with the full-window rows, only its gain over the stripped-window
  control is informative.

What remains: the fix to the negatives removes the label from E2's training signal, and the anchors make the prior
visible beside every score, but the benchmark cannot itself contain a class-2 molecule that is not a library
molecule. Every real run is read on its `gain_over_blind` (the paired difference against `spectrum_blind` on the
same molecules, with its interval), not on its MRR: a run whose gain is within the interval of zero, or whose
`linked_subset` and `np` numbers do not move with its overall number, has learned the prior; the `drop_visible`
rows (read against `spectrum_blind_drop_visible`) and the tier-2 numbers (COCONUT molecules, 3,172) are the checks
to read before believing a class-2 gain.

## Out of scope (next pull requests)

The real experiments E0 to E4 on Modal (run 28 October 2026), the graph encoder (E3: run the same day, lost to the fingerprint network; its code is on branch `ranker-e3`, pull request 3, closed unmerged), continued masked-peak pretraining (E5; dropped on 28 October 2026 from E6, `results/ranker/README.md`), the formula
gate, the forward-model re-rank, priors, calibration, the merge with the library search, and Kaggle packaging.
