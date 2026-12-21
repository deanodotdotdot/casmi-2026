# GLACIER's simulated spectrum as a ranking feature (13 November 2026)

**Status: shipped in tier 1; the public board scored it 0.392, up from 0.348** ([on the public board](#on-the-public-board)).
On CASMI 2022 transfer's 372 molecules that neither model saw and that have no reference spectrum left, tier 1
board-like MRR@25 goes from 0.230 to 0.279: **+0.048 [+0.028, +0.069]**
([the external check](#the-external-check-read-once)), and the decision rule said go on. The plan and the decision rule below were written before any
reading. The 870,567 simulations ran from 04:18 to 06:11 on 13 November 2026, after the other agent's GLACIER
run had ended (the user's instruction): none failed. The fold readings are under
[Readings on folds 0 to 4](#readings-on-folds-0-to-4).

Branch `simulated-spectrum-feature`, from `main` at `bedb260`. Code:
[`scripts/glacier_feature.py`](scripts/glacier_feature.py); tests: `pipeline/tests/test_glacier_feature.py`.

## The question

Tier 1 of the ranking stage orders a molecule's candidates by a score: a class prior, the literature counts, the
formula's score and the contrastive ranker's cosine. The current ranker (`sim67`) was trained with GLACIER's simulated
spectra, but the ranking stage never compares the query with a simulated spectrum. **Does adding c times GLACIER's
cosine (the query's spectra against each candidate's simulated spectrum) put the answer higher, on molecules that
neither the ranker nor GLACIER has seen?**

Why it is worth a test:

- **The ranking step loses the most.** On CASMI 2022 transfer, 146 of 467 answers are among the candidates but below
  the 25 guesses (tier 1, the query's own library copies hidden). The formula step loses 8.
- **The archive measured this feature once, in another ranker.** GLACIER's cosines added to the archive's re-ranker
  raised the clean test-like molecules by +0.056 (class 2) and the public board from 0.325 to 0.342, inside the board's
  noise (legacy: `results/rankers/glacier/README.md`). The current pipeline has a different ranker and order; the
  measurement does not carry over.

## The design

| part | what | why |
|---|---|---|
| candidates | each molecule's first 100 in tier 1's library-off order (`build/evaluation_runs_sim67/<dataset>/up_to_3_spectra/isomer_rank_t1_nolib/ranked.parquet`) | what the evaluation runner keeps; an answer below 100 is not moved |
| simulations | GLACIER, [M+H]+, 35 eV, QTOF, one structure at a time on 4 torch threads per worker: the store's own settings (`pipeline/glacier/bulk.py`). The store's 148,589 structures are read from it; the other 870,567 are simulated into `build/simulated_feature/simulations/MH_35eV/` | every candidate, the answer included, gets its simulation the same way |
| comparison | the archive's cosine (`peaks_of`, `cosine` in `pipeline/results/fiora/scripts/fiora_check.py`): sqrt intensities, one-to-one matching within 0.01 Da or 15 ppm, below the compared ion minus 1.5 Da. [M+H]+, [M+NH4]+ and the water losses against the simulation; the negative adducts against the simulation moved by −2 protons; [M+Na]+ and [M+K]+ not compared. A candidate's value is the mean over its molecule's comparable spectra | GLACIER's measured setting (the answer above a same-formula rival 78 % of the time in [M+H]+ on molecules it never saw; 0.70 AUC in negative mode) |
| score | tier 1's score + c × the cosine; ties by tier 1's order. A molecule with no comparable spectrum keeps its order | one new weight; the other weights stay as shipped |
| library rule | unchanged: under a library condition, tier 0's promoted candidates first, then the new order (`pipeline_readings.orders`) | as the evaluation runner reads tier 1 |
| fit | c by the likelihood the shipped weights were fitted with (the mean log probability of the answer, a softmax over the 100), on the 1,480 molecules of folds 0 to 4 that neither model saw, with the answer among the 100 and a comparable spectrum: GNPS timsTOF stress 1,305, Public natural products 160, Enveda natural products 14, TIMS Bench plant standards 1 (*14 November 2026:* the fit read 1,469 of them, 1,295 / 159 / 14 / 1, those whose answer has a comparable spectrum: "Readings on folds 0 to 4" below and `fit.json`). Every molecule counts once. Also fitted without each fold, and per dataset | AGENTS.md: fit on folds 0 to 4 only |
| readings on the folds | each molecule read with the c fitted without its fold (cross-fitted) | no molecule is read with a c fitted on it |
| external check | CASMI 2022 transfer, CASMI 2017 and the external-check molecules of the other datasets, with c fitted on all of folds 0 to 4. Read once: `read --external` refuses to overwrite its record | AGENTS.md: read a finished change on them once |

### What the readings must control for

- **GLACIER saw MassSpecGym.** A molecule in MassSpecGym (the evaluation build's `in_massspecgym_any_split`; every
  split counts) has a simulation that may copy its measured spectrum. **157 of the 171 Enveda natural products and 16
  of the 17 TIMS Bench plant standards are in MassSpecGym**, so their readings show what GLACIER memorised and cannot
  decide. On the hidden test, a molecule in MassSpecGym has a public spectrum, and the library rule already handles it.
- **The ranker's exposure.** `trained_on`, as on the standard page.
- **The answer must be simulated like its rivals.** Every evaluation answer is a library molecule, and the store holds
  only structures without a library spectrum: before this run, 10,698 of the 11,032 answers in a first 100 had no
  simulation. A feature read with the answer missing would measure nothing. Here every candidate is simulated.

## The decision rule (written before any reading)

- **Primary reading:** CASMI 2022 transfer, tier 1 board-like (library rule on, the query's own library copies
  hidden, a molecule known only through the libraries scored 0), over the **372 molecules that neither model saw, whose
  structure is in the index and which have no reference spectrum left**: the paired difference in MRR@25 against
  tier 1 as it is, with its 95 % interval. This is the set and stratum that forecast the board (AGENTS.md; on
  12 November 2026 a gain that did not show there did not show on the board).
- **Go on** (build the feature into the ranking stage and work out its cost in a Kaggle notebook) if the primary
  interval lies above 0 and no dataset's board-like reading over all its molecules of folds 0 to 4 is lower with an
  interval below 0.
- **Otherwise** record the readings here and stop.
- Everything else is reported and does not decide: c per dataset and per fold, the readings by stratum (the ranker never
  saw, GLACIER never saw, both, GLACIER saw, PubChem-only, annotated, polarity), the library-off and twins-hidden
  readings, hit@25.

## Readings on folds 0 to 4

Written before the external check was read. `fit.json`, `readings_folds.json`; per molecule:
`build/simulated_feature/per_molecule_folds.parquet`.

**The fit.** c = 17.77 on all of folds 0 to 4 (1,469 molecules: the 1,480 counted at setup less those whose answer has
no comparable spectrum), between 16.91 and 18.61 without each fold. The mean log probability of the answer goes from
−3.14 to −2.21. The fit set is mostly GNPS timsTOF stress, and the datasets disagree: c = 18.68 on its 1,295 molecules,
6.93 on the 159 of Public natural products, 8.54 on the 14 of Enveda natural products.

**The decision rule's condition on the folds holds:** no dataset reads lower. Tier 1 board-like, MRR@25, cross-fitted
(the paired difference and its 95 % interval):

| dataset | molecules | tier 1 | with GLACIER | difference |
|---|---:|---:|---:|---|
| Enveda natural products | 168 | 0.805 | 0.821 | +0.016 [−0.006, +0.039] |
| TIMS Bench plant standards | 17 | 0.882 | 0.882 | +0.000 [−0.088, +0.088] |
| Public natural products | 3,226 | 0.682 | 0.692 | +0.009 [+0.003, +0.015] |
| GNPS timsTOF stress | 8,012 | 0.649 | 0.659 | +0.010 [+0.007, +0.012] |

**The gain on natural products comes from the molecules GLACIER saw.** On the natural products it never saw, the
feature does nothing; on GNPS timsTOF stress it helps whether GLACIER saw the molecule or not:

| dataset, molecules | molecules | tier 1 | with GLACIER | difference |
|---|---:|---:|---:|---|
| Enveda, GLACIER saw | 154 | 0.813 | 0.831 | +0.018 [−0.002, +0.040] |
| Enveda, GLACIER never saw (all: the ranker saw none) | 14 | 0.719 | 0.711 | −0.009 [−0.109, +0.103] |
| Public natural products, GLACIER saw | 2,143 | 0.698 | 0.714 | +0.016 [+0.009, +0.023] |
| Public natural products, GLACIER never saw | 1,083 | 0.652 | 0.648 | −0.004 [−0.015, +0.007] |
| Public natural products, neither model saw | 178 | 0.518 | 0.515 | −0.003 [−0.021, +0.015] |
| Public natural products, the board stratum | 25 | 0.525 | 0.529 | +0.005 [−0.050, +0.045] |
| GNPS timsTOF stress, GLACIER never saw | 5,980 | 0.567 | 0.579 | +0.012 [+0.009, +0.015] |
| GNPS timsTOF stress, neither model saw | 1,710 | 0.294 | 0.309 | +0.016 [+0.010, +0.021] |
| GNPS timsTOF stress, the board stratum | 137 | 0.308 | 0.396 | +0.088 [+0.049, +0.127] |

With the query's own library copies hidden but the libraries' other molecules scored (twins hidden), GNPS timsTOF stress
gains +0.029 [+0.025, +0.033] (+0.099 on the 1,710 neither model saw); with the library rule off, every dataset gains
(Enveda +0.071 [+0.031, +0.113]). In polarity, the gain is in positive mode: Enveda's 13 negative-only molecules read
−0.013 [−0.038, 0.000], Public natural products' 532 read +0.003 [−0.011, +0.018].

What this says before the external check: the feature works on GNPS's molecules, many of them synthetic, but there is
no sign yet that it works on natural products GLACIER never saw, which is what the hidden test holds. CASMI 2022
transfer decides; 58 of its 467 molecules have no comparable spectrum ([M+Na]+ only) and keep their order.

## The external check (read once)

Read on 13 November 2026 at 16:16, after the section above was written, with c = 17.77 (all of folds 0 to 4).
`readings_external.json`; per molecule: `build/simulated_feature/per_molecule_external.parquet`.

**The primary reading lies above 0, and no fold dataset reads lower: by the decision rule, go on.**

| molecules (tier 1 board-like, MRR@25) | molecules | tier 1 | with GLACIER | difference |
|---|---:|---:|---:|---|
| **CASMI 2022 transfer, the board stratum (the primary reading)** | **372** | **0.230** | **0.279** | **+0.048 [+0.028, +0.069]** |
| CASMI 2022 transfer, all | 468 | 0.343 | 0.381 | +0.038 [+0.021, +0.055] |
| CASMI 2022 transfer, GLACIER saw | 63 | 0.751 | 0.759 | +0.008 [0.000, +0.024] |
| CASMI 2022 transfer, PubChem-only answers | 218 | 0.225 | 0.281 | +0.056 [+0.030, +0.085] |
| CASMI 2022 transfer, positive only | 284 | 0.393 | 0.438 | +0.045 [+0.023, +0.068] |
| CASMI 2022 transfer, negative only | 182 | 0.265 | 0.294 | +0.029 [+0.004, +0.056] |
| CASMI 2017, all | 164 | 0.657 | 0.693 | +0.036 [+0.010, +0.064] |
| CASMI 2017, the board stratum | 19 | 0.231 | 0.401 | +0.170 [+0.069, +0.304] |
| Public natural products, external-check molecules | 106 | 0.640 | 0.633 | −0.007 [−0.043, +0.029] |
| GNPS timsTOF stress, external-check molecules | 21 | 0.837 | 0.881 | +0.044 [0.000, +0.119] |
| Enveda natural products, external-check molecules | 3 | 0.733 | 0.733 | 0.000 |

Hit@25 on the primary set goes from 0.613 to 0.653 (+0.040 [+0.013, +0.067]): the feature brings answers into the
25 guesses, not only up within them. Unlike on the folds, CASMI 2022's negative-mode molecules gain too.

**What it does not settle.** On the folds, natural products GLACIER never saw did not gain (Public natural products
−0.004 [−0.015, +0.007] on 1,083 molecules), and the external-check natural products of Public natural products read
−0.007. CASMI 2022 transfer is the one local set whose readings have matched the board, and it gains; whether the
hidden test's natural products behave like it or like Public natural products, only the board can say.

## On the public board

Tier 1 with the term (`pipeline/isomer_rank/simulated.py`, code `1b51362`) was submitted on 13 November 2026 at 19:54
UTC: submission 58319770, notebook `mass-spec-pipeline-submit-glacier` version 1. Everything else is as notebook
version 8, which scored 0.348 with sim67 alone.

| | public score |
|---|---:|
| tier 1 without the term (notebook version 8) | 0.348 |
| forecast, written before the submission ([`board_prediction.json`](board_prediction.json)) | 0.387 [0.369, 0.404] |
| **tier 1 with GLACIER's term** | **0.392** (+0.044) |

The score lies inside the forecast's range, 0.005 above its middle. The board's ratio of new to old (1.13) is close to
the ratio of CASMI 2022 transfer as a whole (1.11), from which the forecast was made. This answers the question left
open above: the public board's molecules gained as CASMI 2022 transfer's did, not as the natural products of Public
natural products, which did not gain.

The same day, tier 3 of the branch `ranking-evidence` (fragment, loss and analogue terms added to the same tier 1)
scored 0.386. The two additions have not been combined or compared on the same molecules. (*14 November 2026:* since
the merge of both branches the standard page reads them side by side on the same molecules,
[pipeline_readings.md](../evaluation/pipeline_readings.md); they still cannot run together:
[ranking-stage-decoupled.md](../../docs/ranking-stage-decoupled.md).)

**The cost on Kaggle.** The notebook ran in 4,949 s, against 1,594 s for version 8. GLACIER simulated 39,238
structures in 3,388 s on Kaggle's 4 CPUs, 86 ms each, and none failed. Kaggle's torch (2.11) is not the box's (2.14),
so the simulations differ slightly: against the local run, every first guess is the same, 373 of 400 molecules have
the same 25 guesses, and 193 have them in the same order.

## Not in this experiment

- **[M+Na]+ simulations, other energies, the sum of 20, 35 and 60 eV.** One fixed setting first, the archive's.

## Run it

```
.venv/bin/python -I pipeline/results/simulated_feature/scripts/glacier_feature.py structures   # done: structures.json
bash build/simulated_feature/launch.sh       # waits for the other GLACIER run, then `simulate` (about 2.2 hours)
.venv/bin/python -I pipeline/results/simulated_feature/scripts/glacier_feature.py cosines
.venv/bin/python -I pipeline/results/simulated_feature/scripts/glacier_feature.py fit
.venv/bin/python -I pipeline/results/simulated_feature/scripts/glacier_feature.py read
.venv/bin/python -I pipeline/results/simulated_feature/scripts/glacier_feature.py read --external   # once, last
```

`simulate` continues from its shards when it is stopped. The structures of molecules the ranker never saw come first
(246,011), then the rest (624,556).

## Records

| file | what |
|---|---|
| `structures.json` | the structures in the first 100s, by dataset: in the store, to simulate |
| `simulate.json` | the simulation run (written when it ends) |
| `fit.json` | c: on all of folds 0 to 4, without each fold, per dataset |
| `readings_folds.json` | the cross-fitted readings on folds 0 to 4, by dataset, stratum and reading |
| `readings_external.json` | the external check, read once |
