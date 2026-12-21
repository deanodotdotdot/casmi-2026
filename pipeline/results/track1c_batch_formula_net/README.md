# Within-batch formula networking before the shortlist (Deep Research Idea #24, `exp-w5-batch-formula-net`)

**Status: stopped at Phase 0. Not kept.** The formula stage already hands on the true formula for 1,023 of the 1,029
molecules of `np_0_4`, and for every molecule of Enveda natural products and TIMS Bench plant standards. Of the 6
molecules it misses, 0 to 1 have a batch neighbour that could vote for the true formula (the oracle ceiling). The
early-stop rule (a ceiling under 15 molecules on `np_0_4`) applies, so no method was built. No judge run was made.
0 compute units, CPU only (4 processes under `nice -n 10`); no CASMI file was read.

## 1. The idea and the hypothesis

The formula stage scores every molecule's formulas alone. The idea (from the research report) is to link molecules of
one test batch whose spectra are alike (modified cosine at least 0.45, at least 4 matched peaks) and whose formulas
differ by an exact one- or two-step biosynthetic difference (a methyl, an oxygen, a hexose, and the like). Molecules
whose formula is clear ("anchors") would then pass evidence to their neighbours and raise the score (`formula_llr`) of
a neighbour's formula before the formula -> isomer stage cuts the list of formulas and before the shortlist cuts the
candidates. The report forecast +0.003 to +0.008 on the board.

The hypothesis tested here: the cut loses true formulas often enough, and those molecules have anchor neighbours often
enough, that a network could bring at least 15 true formulas back into the list on `np_0_4`.

## 2. What was measured

`phase0_headroom.py` (three steps: `chain`, `audit`, `context`) wrote `phase0_headroom.json`.

- **Molecules.** The dev04 cube's molecules of folds 0 to 4 (`build/dev04_cube/molecules.parquet`, fold
  `external_check` left out): Enveda natural products 168, TIMS Bench plant standards 17, Public natural products
  844, GNPS timsTOF stress 2,341. `np_0_4` is the first three (1,029), as in `pipeline/evaluation/judge.py`. The
  evaluation build already keeps the held-out list (`final_slice_t1.txt`) out of these datasets.
- **The formula chain with the current best profile's options** (`wave_d_s4_t1a_v2_t1c_reach_v2`): ppm 15, timsTOF
  precursor offset 1.45 ppm, `formula_rank_mode = window5_prior_ppm`, the cut by share (`min_share` 1.4e-5, at most
  100 formulas; 250 at 500 Da or more). It was run again on the `up_to_3_spectra` view of each dataset, because the
  evaluation runs on main used ppm 10 and the legacy score. The script checks that its own replay of the cut equals
  the stage's `formulas.parquet`.
- **"Handed on"** means the formula is in the formula -> isomer stage's output (`formulas.parquet`): its candidates go
  to the ranking stage. The **rank** of a formula is its place in the stage's walk (score descending, among the
  formulas with at least one known structure).
- **Batches** (the Track 1C rule, `batch_delta_net._dev_batch_ids`, applied to folds 0 to 4 only): Enveda natural
  products is one batch (168), TIMS Bench plant standards one batch (17), Public natural products one batch per
  `source_studies` value (23 batches, 1 to 307 molecules), GNPS timsTOF stress random batches of at most 400
  (seed 0; 6 batches). Public natural products and GNPS timsTOF stress are mixed collections, not real measurement
  batches. Enveda natural products and TIMS Bench plant standards are the sets closest to the hidden test.
- **A qualifying link**: modified cosine at least 0.45 with at least 4 matched peaks between two spectra of the same
  polarity (`batch_delta_net.compute_batch_pairs`, `modcos` mode), neutral masses within 350 Da.
- **Biosynthetic differences**: the 41 one-step differences of `virtual_np_grounded.UNIQUE_DELTAS` and the 63 two-step
  differences of `deep_reach_gen.TWO_STEP_DELTAS` that are not one-step ones (largest 324.1 Da, two hexoses).
- **Anchors, chosen without labels.** `post90`, `post95`, `post99`: the formula -> isomer stage's own posterior of
  the molecule's first formula is at least 0.90, 0.95 or 0.99; the anchor's predicted formula is that first formula.
  `post90_or_lib_noref` and `post90_or_lib_twins`: `post90`, or a library hit of the dev04 cube's Track 1A library
  column with the answer's own reference spectra hidden (`noref`) or the query's twins hidden (`twins`); the
  predicted formula is the formula of the promoted candidate. The library rule is Track 1A's with v2's cutoffs and
  without v2's linear-cosine floor, so its hits are a superset of v2's: a generous anchor set for a ceiling.
- The true formula (the answer's neutral-form formula) is read only to count. It never chooses an anchor or a vote.

## 3. Results (folds 0 to 4)

### (a) and (b): molecules whose true formula is not handed on, and where it stands

| Slice | Molecules | True formula not handed on | at 400 Da or less | above 400 Da | Its rank: 3 to 8 | 9 to 20 | beyond 20 | absent from the walk |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `np_0_4` | 1,029 | **6** | 4 | 2 | 0 | 0 | 4 | 2 |
| `enveda_0_4` | 168 | **0** | 0 | 0 | 0 | 0 | 0 | 0 |
| TIMS Bench plant standards | 17 | **0** | 0 | 0 | 0 | 0 | 0 | 0 |
| Public natural products | 844 | 6 | 4 | 2 | 0 | 0 | 4 | 2 |
| GNPS timsTOF stress | 2,341 | 109 | 35 | 74 | 1 | 3 | 32 | 73 |

On `np_0_4` the 4 walked-but-cut formulas stand at ranks 30, 82, 135 and 338; the 2 absent ones lie outside the
formula window. On GNPS timsTOF stress, 61 of the 73 absent formulas lie outside the window (rough precursors), 11
are in the window but have no score, and 1 answer has no formula. These counts reproduce the roadmap's figures
(100% of Enveda natural products, 99.42% of the natural-product folds, 95.30% of GNPS timsTOF stress).

Where the true formula stands for all molecules (rank in the walk):

| Slice | 1 | 2 | 3 to 8 | 9 to 20 | beyond 20 | absent |
|---|---:|---:|---:|---:|---:|---:|
| `np_0_4` | 777 | 82 | 104 | 28 | 36 | 2 |
| `enveda_0_4` | 142 | 11 | 11 | 2 | 2 | 0 |
| TIMS Bench plant standards | 16 | 0 | 1 | 0 | 0 | 0 |
| GNPS timsTOF stress | 1,095 | 274 | 514 | 218 | 167 | 73 |

### (c): the oracle ceiling

Of the molecules of (a), those with at least one qualifying neighbour that is an anchor and whose predicted formula
differs from the molecule's true formula by an exact one- or two-step biosynthetic difference:

| Anchor rule | `np_0_4` | `enveda_0_4` | TIMS Bench | GNPS timsTOF stress |
|---|---:|---:|---:|---:|
| `post90` | **0** | 0 | 0 | 1 |
| `post95` | 0 | 0 | 0 | 0 |
| `post99` | 0 | 0 | 0 | 0 |
| `post90_or_lib_noref` | 0 | 0 | 0 | 3 |
| `post90_or_lib_twins` | **1** | 0 | 0 | 3 |

With the zero difference (same formula) added, the counts do not change on `np_0_4` (GNPS: 1, 1, 0, 4, 4). Of
these, the molecules whose true formula is in the walk at all (so that a change of score could reach it) are 0 on
`np_0_4` for every rule except `post90_or_lib_twins` (1), and 0 to 1 on GNPS timsTOF stress. The one `np_0_4`
molecule (`ev-d7ff831571f8447e`, 687 Da, Public natural products) has its true formula at rank 135 of 136 with the
cut at 133; in the dev04 cube's frozen `wave_d_s4_t1a` baseline its answer is already at place 1 (section 5, item 2).

### (d): the population at risk

Molecules whose true formula is handed on today and whose anchor links vote only for other formulas:

| Anchor rule | `np_0_4` | `enveda_0_4` | GNPS timsTOF stress (true formula at rank 1 among them) |
|---|---:|---:|---:|
| `post90` | 0 | 0 | 12 (2) |
| `post95` | 0 | 0 | 6 (2) |
| `post99` | 0 | 0 | 3 (0) |
| `post90_or_lib_noref` | 0 | 0 | 19 (7) |
| `post90_or_lib_twins` | 0 | 0 | 31 (8) |

The links are many: with `post90`, 478 molecules of `np_0_4` have an anchor link (2,050 links), and for 220 of them
the votes include the true formula. But for 205 of those 220 the true formula is already first: the votes agree
with the formula stage.

### Context, outside the early-stop rule: a network aimed at the first formula

A network could still change which formula is first. Of the 250 `np_0_4` molecules whose true formula is handed on
but not first, those with an anchor neighbour at an exact one- or two-step difference: 15 (`post90`), 10 (`post95`),
1 (`post99`), 40 (`post90_or_lib_noref`), 53 (`post90_or_lib_twins`); on `enveda_0_4`: 1, 1, 0, 4, 8. In the dev04
cube's frozen `wave_d_s4_t1a` baseline (`noref`), the final ranking already puts the answer at place 1 for 8 of the
15 (`post90`), and for 17 of the 40 (`post90_or_lib_noref`); 4 and 19 are at places 2 to 25. This is an oracle count,
not a gain, and it overlaps the merged Track 1C term, which already raises candidates whose formula is an exact
biosynthetic difference from an anchor's (`batch_delta_net`, `delta_boost = 1.0`).

## 4. Why the experiment stops

The early-stop rule set before the run: stop if the oracle ceiling (c) on `np_0_4` is under 15 molecules. It is 0
with the label-free formula anchors and 1 with the most generous anchors (library hits with only the twins hidden).
The formula stage is not where `np_0_4` loses its answers: it hands on the true formula for 99.4% of them, and the
cut misses formulas at ranks 30 to 338, far below any neighbour's evidence. The idea's target, ambiguous formulas
above 400 Da, holds 2 of the 6 misses on `np_0_4` and none on Enveda natural products.

Proposed graveyard line (the integrator's file):

```json
{"id":"batch-formula-net-02dec","date":"2026-12-02","track":"track1","idea":"Within-batch formula networking before the shortlist (ZODIAC-style: modified cosine >= 0.45, >= 4 matched peaks, exact 1-/2-step biosynthetic formula difference from label-free anchors) to raise formula_llr before formula_to_isomer (Deep Research Idea #24)","verdict":"DEAD","evidence":"Phase 0 on folds 0-4 with the profile's formula options (ppm 15, +1.45 ppm timsTOF, window5_prior_ppm, share cut, top_high_mw 250): the true formula is handed on for 1,023/1,029 np_0_4 (168/168 Enveda, 17/17 TIMS Bench); the oracle ceiling is 0 (posterior anchors) to 1 (with library hits, twins) on np_0_4 and 0 on Enveda; the population at risk is 0 on np_0_4","why_failed":"The formula cut already keeps the true formula for 99.4% of natural-product molecules; the 6 misses sit at ranks 30-338 or outside the window, and none has an anchor neighbour at an exact biosynthetic difference","rule":"Do not network formulas to change the formula -> isomer cut. A network that only changes the first formula overlaps Track 1C's exact-difference term at the ranking stage; test it there, in the cube, if at all","ref":"pipeline/results/track1c_batch_formula_net/README.md"}
```

## 5. Where documents disagree with what is on the box

1. **The hook's place.** The brief places a phase 2 hook in `pipeline/formula/stage.py`, but that stage only
   enumerates formulas and writes no score. `formula_llr` is written by `pipeline/formula_rank/stage.py`, and the cut
   is made by `pipeline/formula_to_isomer/stage.py`. A hook of this kind would sit between the two.
2. **The dev04 cube does not carry the profile's formula stage.** Its candidate lists come from the evaluation runs'
   formula chain (`build/evaluation_runs/<dataset>/up_to_3_spectra/formula/record.json`: ppm 10, no timsTOF offset,
   the legacy score, no `top_high_mw`); the cube only writes the S4 formula scores over those rows. The frozen
   baselines in `build/frozen_baselines/` are rendered from the cube. So `judge.py cube` and the frozen baselines
   cannot measure a change to which formulas are handed on, and a live `judge.py dirs` comparison with the frozen
   baseline would compare two different formula stages. Example: `ev-d7ff831571f8447e`'s true formula is not handed
   on by the profile's chain (rank 135, cut at 133), yet its answer is at place 1 in the cube's baseline. (The sibling
   experiment `exp-w5-formula-rescue` noted the ppm 10 against 15 difference for its own runs.)
3. **The current best model is named differently in three places.** `AGENTS.md` names Wave D + S4 + Track 1A
   (`0.486`), `pipeline/README.md` names Wave D + S4 (`0.482`), and `pipeline/CURRENT.md` names Unified Reach v2 on
   the order stack (`0.491`, the profile used here).
4. **`pipeline/formula/README.md` is out of date**: it says the stage is "not wired into serving" and gives ±10 ppm
   as the window; the stage is the pipeline's first scoring step, and the current profiles run it at ±15 ppm with the
   timsTOF offset. (The offset applies to no spectrum of Public natural products, which holds no timsTOF spectra.)
5. **Track 1C's batches include the `external_check` molecules** of each dataset (the judge hands the hook every cube
   molecule of a dataset); this record's batches hold folds 0 to 4 only. Enveda's batch is therefore 168 here and
   171 there.

The roadmap's statement that the formula stage keeps the answer's formula for 100% of Enveda natural products, 99.42%
of the natural-product folds and 95.30% of GNPS timsTOF stress is confirmed exactly by this run.

## 6. Files

| File | What it is |
|---|---|
| `phase0_headroom.py` | the chain run, the audit and the final-place context |
| `phase0_headroom.json` | every count above, per slice and anchor rule; the six `np_0_4` molecules of (a) |
| `summary.json` | the registry record |

Outside git, in this worktree's `build/track1c_batch_formula_net/` (none is needed by `main`; `chain` makes them again
in about one minute on 4 processes):

| Path | Bytes | SHA-256 |
|---|---:|---|
| `phase0_per_molecule.parquet` (one row per molecule: category, rank, links and votes per anchor rule) | 166,725 | `72de14aea663e2e7b8848e860c1fd1fa25e3e8c431150e1b5270ad8c259eb035` |
| `chain/<dataset>/{formula,formula_rank,formula_to_isomer}/` (the formula chain's outputs) | 3,423,420,737 in all | not recorded (made again by `chain`) |
