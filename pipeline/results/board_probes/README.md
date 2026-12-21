# Board probes (30 November and 1 December 2026): where the answers are and why 38 % are missing

Records: [`probes_2026-11-30.json`](probes_2026-11-30.json) (submissions `59141373`, `59141374`, `59160797`, `59161547`) and [`probes_2026-12-01.json`](probes_2026-12-01.json) (submissions `59183865`, `59183866`).

**The result.** Six submissions probed the current best model, Wave D + S4 (profile `wave_d_s4`, public score 0.482), on the molecules the public board scores. They are probes, not rankings: each ran the pipeline unchanged and wrote other guesses than the pipeline's own.

## Probes of 1 December 2026: diagnosing the missing ~38 % (`59183865`, `59183866`)

Two subset probes kept real top-25 guesses only for a deterministic slice of molecules and wrote 16 to 88 Da fillers (guaranteed 0 score) for the rest.

| Probe (Submission) | Kept slice | Public score | Implied MRR@25 (kept vs. filled) | What it shows |
|---|---|---:|---|---|
| `bottom-40-spectral` (`59183865`) | Bottom 40 % by zero-prior `max(score − prior)` | **0.174** | **~0.435** bottom 40 % vs. **~0.513** top 60 % | Rules out large-scale formula/spectrum collapse (`Cause 2 >= 15 %` rejected at `p < 0.004`; point estimate `~0–6 %`). Matches the pre-registered missing-from-DB (`Cause 1`) band (`0.160–0.193`). |
| `heavy-half` (`59183866`) | Heaviest 50 % by `consensus_mass` (`> ~348 Da`) | **0.274** | **~0.548** heavy 50 % vs. **~0.416** light 50 % | Refutes heavy-molecule failure (`Heavy < Light − 0.10` rejected at `p < 0.002`). Heavy molecules are our stronger half (`+0.132` MRR over Light, split SD `0.0275` on raw score, `z = +1.20`). |

- **Pre-registered expectations vs. outcome (`bottom-40-spectral`):** Local calibration on unseen dev folds `0–4` showed >95 % of formula/spectrum-collapse misses (`Cause 2`) fall into the bottom 40 % by zero-prior `max(score − prior)` (`AUROC 0.984–0.997`), predicting `~0.024` (`0.00–0.05`) if the missing 38 % were Cause 2, `~0.118` if 50/50 Cause 1 + Cause 2, and `0.160–0.193` if 100 % Cause 1 (where a close structural analogue in the 93M index achieves nearly normal spectral score, `AUROC 0.56–0.58`). The measured `0.174` lands dead-center in the Cause 1 band and confirms that pure-spectral confidence barely separates hits from misses on the hidden test (`0.435` vs. `0.513` MRR).
- **Split noise (`heavy-half` and `bottom-40-spectral`):** For `n_pub ≈ 125` sampled without replacement from `N ≈ 400`, the number of public molecules in a 50 % subset has SD `4.64` (`50 % ± 3.7 %`), giving `SD = 0.0275` on the raw `heavy-half` score under equal halves (`null = 0.241`, `obs = 0.274`, `z = +1.20`). For a 40 % subset, `SD = 4.55` molecules (`40 % ± 3.6 %`, 95 % range `33–47 %`). Under an optimistic Monte Carlo bound (giving solvable molecules in the bottom 40 % the same MRR as in the top 60 %, 4,000 draws), `Cause 2 >= 15 %` produces `>= 0.174` with probability `p <= 0.0037`.
- **Why the light half (`<= ~348 Da`) trails (`0.416` vs. `0.548`):** On unseen dev folds `0–4`, `Enveda` `nolib` scores nearly identically across the split (`0.9119` Light vs. `0.9018` Heavy), but turning `noref` library promotion on drops Light by `-0.1378` (`0.9119 → 0.7741`, `32.9 %` library-promoted) versus `-0.0761` for Heavy (`0.9018 → 0.8257`, `19.5 %` promoted), creating a `+0.0516` Heavy-over-Light gap (`+0.0554` on `Public NP`). Lighter molecules have fewer MS2 peaks (more false library promotions) and 10×–100× more PubChem isomers (heavier synthetic crowding), in addition to missing-from-DB structures.
- **Commit-run verification (`--commit-smoke-n 20`, `2× Tesla T4`):** Both reused `mass-spec-ranker-wave-d-s4` v1 unchanged. `probe-bot40` v1 finished in `395 s` (`20/20` ranked, `0` fallbacks, `8/20` kept in `[18.97, 32.89]`, `12/20` filled in `[33.30, 40.40]`); `probe-heavy` v1 finished in `360 s` (`20/20` ranked, `0` fallbacks, `10/20` kept in `[341.15, 404.09] Da`, `10/20` filled in `[249.14, 339.17] Da`). Code committed in `48c81256` after an independent read-only review (`PASS`).

## Probes of 30 November 2026: where the answers sit in the list (`59141373`, `59141374`, `59160797`, `59161547`)

Four submissions measured where the right structure is in the lists of Wave D + S4 (`0.482`) on the molecules the public board scores.

| Where the answer is | Share of the scored molecules | How it was read |
|---|---:|---|
| place 1 | **43.3 %** | the first guess alone scored 0.433 |
| places 2 to 25 | **about 15 %** (standard error 3 points) | the first guess, then the other 24 in a random order, scored 0.451 |
| places 26 to 50 | **0 to 0.8 %** (no molecule, or one) | those 25 candidates in a random order scored 0.000 |
| places 51 to 75 | **about 3 %** (2 to 8 molecules of about 125) | those 25 candidates in a random order scored 0.004 |
| not among the first 75 | **about 38 %** (31 % to 46 %) | the rest |

**What it says.** The main loss is not the order of our list. For about 4 in 10 of the scored molecules the answer is
not in the list at all, and it is not just below the list either: the 50 places under our 25 guesses hold the answer
for only about 2 % to 7 % of the molecules. A perfect order of the 25 guesses we submit now would score about 0.59,
and a perfect order of the first 75 places about 0.62.

## Why they were run

Kaggle returns one number per submission. MRR@25 mixes how often the answer is in the list with where it sits. The
[shuffle probe of 11 November 2026](../isomer_rank/shuffle_probe.md) read the first of the two for a much earlier
pipeline (0.264): the answer was among its 25 guesses for about 54 % of the molecules. The score has since risen to
0.482. These probes ask what the rise was made of, and where the answers that still score nothing are.

## How they work

Each probe is an option of the step that writes the submission (`pipeline/submission.py --probe NAME`; the notebook
and the uploader pass it on). The stages before it run as they did for the 0.482. The fillers named below are 25 small
structures of 16 to 88 Da that no test molecule can be, so a filler never scores.

| Probe | What it writes for each molecule | What its score reads |
|---|---|---|
| `first-only` | the first guess, then 24 fillers | the score is the share of molecules whose first guess is right |
| `tail-shuffle` (seed 0) | the first guess, then the other 24 guesses in a seeded random order | (score − the score of `first-only`) ÷ 0.1173 estimates the share with the answer at places 2 to 25 |
| `window-26-50`, `window-51-75` (seed 0) | the ranked candidates at those 25 places in a seeded random order, with fillers when there are fewer than 25 | score ÷ 0.1526 estimates the share with the answer at those places |
| `bottom-40-spectral` | real top-25 guesses for the bottom 40 % of molecules by zero-prior `max(score − prior)`, 25 fillers for the top 60 % | score ÷ 0.40 estimates conditional MRR@25 inside the bottom 40 %; `(0.482 − score) ÷ 0.60` inside the top 60 % |
| `heavy-half` | real top-25 guesses for the heaviest 50 % of molecules by `consensus_mass` (`precursor_mz` fallback), 25 fillers for the lightest 50 % | `2 × score` estimates Heavy MRR@25; `2 × (0.482 − score)` estimates Light MRR@25 |

A right guess in a random order sits at a uniformly random place k and scores 1/k. The mean of 1/k is 0.1173 over the
places 2 to 25 and 0.1526 over the places 1 to 25. The seed and the molecule's id fix the order, and the seed was fixed
before any reading. The ranking stage writes 100 places per molecule, so the windows are within what it ranks.

**Checked before each submission**, on the 20 molecules of each notebook's commit run:

- `first-only` and `tail-shuffle` hold the first guess of the 0.482 notebook's commit run in 20 of 20. `tail-shuffle`
  holds that run's 25 guesses in 20 of 20, in another order.
- Each window holds 25 distinct guesses and no filler. The windows were compared with the commit run of
  `tail-shuffle`, which holds the 25 guesses of the 0.482 notebook: no window shares a guess with those 25 or with
  another window, and the 25 guesses and the three windows together are exactly 100 distinct structures per molecule.
- No dataset the notebooks attach is newer than the 0.482 run.

The tests are `pipeline/tests/test_probe_first_guess.py`. An independent reviewer passed the window probes' code before
they were pushed. The two first-guess probes ran on `main` (`782d71e1`) with the probe code not yet committed, and had
no review before their submission.

## The noise

The public board scores about 31 % of the hidden test, about 125 of its about 400 molecules, and prints three
decimals. The count is not published. If the score is a plain mean over the molecules, the 0.433 of `first-only`
narrows it: 0.433 can be 52 of 120 or 55 of 127, and no count from 105 to 133 other than those two can print it. The
figures below hold for 120 to 128 scored molecules.

- **Place 1** has no placement noise: 0.433 is the share itself, to the board's rounding (0.4325 to 0.4335).
- **Places 2 to 25.** (0.451 − 0.433) ÷ 0.1173 = 0.153. The standard error from the random places is 0.032, and the
  board's rounding alone gives 0.145 to 0.162. A bound that does not depend on the random places: the proper order
  adds 0.482 − 0.433 = 0.049 over the first guess alone (at least 0.048 after the board's rounding), and one molecule
  adds at most 1/2. So at least 9.6 % of the molecules have the answer at places 2 to 25, and at least 52.9 % have it
  among the 25. The estimate for the 25 is 58.6 %, with a 95 % range of 53 % to 65 % (the lower end is the bound).
- **Places 26 to 50.** Two molecules with the answer there add at least 2/25 to the sum, which prints as 0.001. So
  the printed 0.000 allows no molecule or one, and one only when the shuffle put it deep in the list (9 of the 25
  places at 120 to 125 scored molecules, 10 of 25 at 126 to 128).
- **Places 51 to 75.** 0.004 ÷ 0.1526 = 0.026, about 3 molecules, with a standard error of 0.019. That plain estimate
  is unbiased. The printed score is possible for 1 to 13 molecules (14 at 125 to 128 scored molecules). With every
  count taken as equally likely
  beforehand, the most likely count is 5 and 90 % of the probability is on 2 to 8 molecules
  ([`window_likelihood.py`](window_likelihood.py)). The most likely count is above the plain estimate because 1/k is
  skewed: its median is 1/13 and its mean 0.153.
- **Not among the first 75.** 1 − 0.433 − 0.153 − 0.026 = 0.387, less up to 0.008 for places 26 to 50. Its standard
  error is 0.037 (0.032 from places 2 to 25 and 0.019 from places 51 to 75), which gives 31 % to 46 %.

Places 26 to 50 read lower than places 51 to 75. With counts this small that is within chance: if the answer were at
the places of each window for 2.4 % of the molecules (3 molecules expected in each), the first window would still
print 0.000 about one time in ten.

## What they were expected to read

Nothing was written before the two first-guess probes. For the window probes the table below was written into the
record at 13:40 UTC, before the submissions of 13:56 and 14:16 UTC. The record was first committed after both, so
git does not show that order; the record's own time stamp is the evidence. The expectation was a judgement, not a
model.

| Window | Expected share (range) | Expected score | Result |
|---|---:|---:|---|
| places 26 to 50 | 0.05 (0.01 to 0.10) | 0.008 | 0.000: at most 0.008 of the molecules, **below the range** |
| places 51 to 75 | 0.025 (0 to 0.06) | 0.004 | 0.004: the expected score |
| places 76 to 100 | 0.015 (0 to 0.05) | 0.002 | not submitted |

The window of places 76 to 100 was built and checked and was **not submitted**: the user kept the day's last
submission for another use. Its notebook stays private on Kaggle.

## What follows from it

- **The rise from 0.264 to 0.482 most likely came from the order, and the noise does not settle it.** The answer was
  among the 25 guesses for about 54 % of the molecules on 11 November 2026 and is among them for about 59 % now. An
  answer among the 25 was worth 0.49 on average then and is worth 0.82 now. At those central figures the order explains
  about 0.19 of the 0.218 rise and reach about 0.03. But the reading of 11 November is rough: that page gives its
  standard error for 400 or 200 scored molecules (5.5 to 7.8 points), and at about 125 it is about 9 points. The change
  in reach is +4 points with a 95 % range of −14 to +22 points. If the true value on 11 November was at the low end of
  that reading's 95 % range (37 %), reach explains about 0.16 of the rise and the order about 0.05.
- **The order within the 25 has about 0.10 left to give.** The first guess is right for 43.3 %. The order of places 2
  to 25 adds 0.049, which is a mean reciprocal rank of 0.32 for the answers there, about place 3. A perfect order of
  the same 25 guesses would score about 0.59. First place on the board is 0.569.
- **A longer list for a second ranker would add little.** Places 26 to 75 hold the answer for about 2 % to 7 % of the
  molecules, so a perfect order of the first 75 places would score about 0.62.
- **About 38 % of the answers are out of reach of the list as it is built now. The probes do not say why.** The
  answer can be at places 76 to 100 (not measured; the two windows above them say few are), ranked below place 100,
  cut before the ranking stage, or absent from the candidates: a wrong formula, or a structure that is not in the
  isomer index. So about 38 % (at most about 46 %) is an upper bound on the share of the test whose structure is in
  no database the index was built from.
- **The local evaluation datasets do not show a loss of this size.** These are saved readings of the same stack
  ([`forensic_0cu`](../forensic_0cu/README.md), `s4_external.json`). On Enveda natural products the answer is among
  the candidates for 168 of the 168 molecules the ranker never saw (168 of all 173 in folds 0 to 4). On CASMI 2022
  transfer it is among the candidates for 99.75 % of the 396 molecules the ranker never saw, and among the 100
  candidates the ranking stage scores for about 88 %. Those datasets hold known structures only.
- **A check that agrees, on an assumption.** On Enveda natural products, the closest public set to the hidden test,
  the same stack reads 0.79 on the 168 molecules the ranker never saw, with no reference spectrum left. If the part
  of the test that is within reach scores like that set, the share within reach is 0.482 ÷ 0.79 = 0.61. The probes
  read 0.62 among the first 75 places. The 0.79 was computed on a fixed shortlist of 100 candidates and leaves out a
  few answers that the full stack rescues, so the full stack would read slightly higher and the 0.61 slightly lower.
  That the hidden test holds structures in no database the index was built from is the likely cause of most of the
  38 %. It is an inference, not a measurement.
- **A correction to an earlier estimate.** Before these probes the order of places 2 to 25 was taken to be worth about
  0.12 and the first guess to be right for about 35 %. Both come from CASMI 2022 transfer (`s4_external.json`, the
  396 molecules the ranker never saw, no reference spectrum left: first guess right for 139, MRR@25 0.4728). On the
  board the two are 0.049 and 43.3 %. CASMI 2022 transfer matches the board's score and not the board's split of it:
  the [earlier reading](../isomer_rank/shuffle_probe.md) that only about 12 % of the test is out of reach rested on
  that set, and it needs the missed answers to sit below place 25 in our list, where these probes found few.

## Reproduce

```sh
# 30 November window probes (the code under a name of its own, then the notebook with the 0.482 ranker dataset)
.venv/bin/python -I pipeline/deploy/kaggle_upload.py code --variant probe-w26
.venv/bin/python -I pipeline/deploy/kaggle_upload.py notebook --profile wave_d_s4 --ranker-variant wave-d-s4 --gpu \
    --commit-smoke-n 20 --variant probe-w26 --probe window-26-50 --shuffle-seed 0   # then submit that notebook's version
.venv/bin/python -I -B pipeline/results/board_probes/window_likelihood.py

# 1 December subset probes (no --shuffle-seed)
.venv/bin/python -I pipeline/deploy/kaggle_upload.py code --variant probe-bot40
.venv/bin/python -I pipeline/deploy/kaggle_upload.py notebook --profile wave_d_s4 --ranker-variant wave-d-s4 --gpu \
    --commit-smoke-n 20 --variant probe-bot40 --probe bottom-40-spectral
.venv/bin/python -I pipeline/deploy/kaggle_upload.py code --variant probe-heavy
.venv/bin/python -I pipeline/deploy/kaggle_upload.py notebook --profile wave_d_s4 --ranker-variant wave-d-s4 --gpu \
    --commit-smoke-n 20 --variant probe-heavy --probe heavy-half
```

A probe goes to a notebook of its own (`--variant`); the uploader refuses `--probe` without it. A probe is not a
submission meant to score, and `--probe` is off by default everywhere.
