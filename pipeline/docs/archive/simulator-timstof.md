# A simulator that predicts timsTOF spectra: GLACIER trained further on our spectra (a design, 22 November 2026)

**Status: a design; nothing of it is built or run.** Written on the branch `design/simulator-timstof` at the user's
request, for the agent that will do the GPU work on Google Colab; revised on 22 November 2026 after a review of the
vendored model, the checkpoint and the cleaned table. **Its scope is the simulator only** (the user's
direction of 22 November 2026): it says how to make GLACIER's simulations better for our use and how to know that
they are better. It does not retrain the ranker, does not touch the pair model and does not simulate more structures;
section 2 lists what is out of scope and what this work must hand over.

Every number is quoted from a record that the text names. A statement about GLACIER's paper is from a reading of the
paper on 22 November 2026 ([arXiv 2606.29161](https://arxiv.org/abs/2606.29161), version 2) and says so.

**The words used here.**

| word | meaning |
|---|---|
| the simulator | GLACIER: a model that predicts the MS/MS spectrum of a structure, given the adduct, the collision energy and the instrument |
| the published simulator | GLACIER's released checkpoint trained on MassSpecGym, the one the pipeline uses today (`build/glacier/glacier_msg.ckpt`, SHA-256 `f43322c71802eafd1fe35886598df9b95649c9074a24d5fb5b84733159ea8fdb`) |
| the fragment part | the simulator's first part: it chooses the pieces (fragments) that a molecule breaks into |
| the peak-height part | the simulator's second part: it sets the height of each fragment's peak (the paper's "intensity predictor") |
| our table | the cleaned table on the box, `build/clean/combined.parquet`: 2,235,970 spectra of 275,892 molecules, merged from the public libraries and the competition's train file |
| the train file's timsTOF spectra | the library `enveda-180` in our table: the competition's train file, measured on a timsTOF, the test's instrument |
| the answer | a measured spectrum's true structure |
| a rival | a wrong structure with the answer's formula |
| closeness | how well the simulation of the answer matches the measured spectrum (a cosine) |
| separation | how often the simulation of the answer matches the measured spectrum better than a rival's simulation does |
| never seen | a development molecule (folds 0 to 4) that the ranker did not train on |

## In short

- **The aim:** a simulator whose [M+H]+ spectra look like the test's spectra: measured on a timsTOF, at 20, 40 and
  60 eV, with the fragment peaks (and, if stage 0 keeps it, the precursor peak) that our cleaning keeps.
- **The route:** train the published simulator further on our table. It learned from 31,602 molecules, mostly on
  Orbitrap; our table holds 216,338 distinct [M+H]+ molecules with a recorded collision energy before exclusions
  (about 200,000 after exclusions), including 587,767 [M+H]+ spectra from the train file's timsTOF library (429,842
  single-energy and 157,925 merged).
- **A small version was tried on 21 November 2026 and closed** (section 4): the simulations got closer to measured
  timsTOF spectra, and the ranking did not improve, because the rivals' simulations got closer by as much. That run
  trained only the peak-height part, on 64,000 spectra (about 7 % of one pass over the [M+H]+ spectra), on a CPU,
  against a filtered target. This design is the full
  version, and it may end the same way; the gate of section 8 says so early.
- **Two measures, because the simulator has two uses** (section 3): closeness, for simulations used as training
  spectra; separation, for simulations used as evidence about a candidate.
- **A gate, fixed before any training** (section 8), read on molecules that neither the published simulator nor the
  new one has seen, including a dedicated unseen C, H, O-only group alongside the synthetic timsTOF group. **Nothing
  downstream is retrained until the new simulator passes it** (the user, 22 November 2026).
- **Stages** (section 9): first a baseline and fixed-fragment diagnostics with no training; then the peak-height part
  at full scale on single-energy spectra first, with timsTOF conditioned inside the peak-height part; then the
  fragment part only if the diagnostics show missing fragments remain the limit; a run from random weights only if
  those call for it.

## 1. The goal

The hidden test is natural products measured on a timsTOF. The simulator feeds three things today, and all three read
its spectra as if they were the real thing:

1. **The ranker's training spectra.** The ranker `sim67` trained on GLACIER's simulations of 815,502 structures that
   have no measured spectrum, at 20, 35 and 60 eV and their sum; the public board went from 0.264 to 0.348
   ([results/simulated_finetune](../results/simulated_finetune/README.md)).
2. **GLACIER's term in the ranking stage:** the cosine between a query spectrum and the simulation of each of the
   first 100 candidates, at 35 eV, as a QTOF; the board went from 0.348 to 0.392
   ([results/simulated_feature](../results/simulated_feature/README.md)).
3. **The pair model's candidate rows** ([pair-model.md](pair-model.md); its pilot was stopped).

The published simulator was trained on MassSpecGym: 231,104 spectra of 31,602 molecules (the paper). Our own note
says what is wrong with its output for us: "A simulation is not a measurement. It is cleaner than a timsTOF spectrum,
and a model trained on both can learn to tell them apart instead of learning chemistry"
([pipeline/glacier/README.md](../glacier/README.md)).

**The goal:** a simulator that, for a structure it has never seen, predicts the cleaned [M+H]+ spectrum that a
timsTOF would measure at a given energy, closer than the published simulator does, and without losing the
published simulator's power to tell the answer from its rivals.

## 2. Scope

**In scope:** the training table for the simulator; what is held out; the measures and the gate; training the
peak-height part and the fragment part from the published weights; the records that a later user of the simulator
needs.

**Out of scope, each with what this work hands over for it:**

| not here | why | what this work must leave for it |
|---|---|---|
| retraining the ranker on new simulations | the user: nothing downstream until the simulator is shown to be better | the checkpoint, its record, and the gate's page |
| the pair model | the same | the list of the molecules that the new simulator trained on, so that nobody trains a later model on flattered simulations of them |
| simulating more structures (millions) | a question of count, not of the simulator; an earlier doubling of the ranker's simulated structures gave no gain ([results/isomer_finetune](../results/isomer_finetune/README.md)) | the measured speed of simulation on a GPU |
| a noise model for the peaks that no fragment explains | the simulator cannot predict them (section 5.3); it is a separate, later piece | per held-out spectrum, the share of the measured intensity that the simulator explains |
| five cross-fitted copies of the simulator | needed only when a later model trains on the simulator's own training molecules | the fold of every training molecule, written into the table now |
| other adducts and negative mode | the pipeline simulates [M+H]+ only | nothing |
| shipping to Kaggle | follows a pass of the gate | the time of one simulation, and whether the vendored code loads the checkpoint unchanged |

## 3. What the simulator is used for, and the two measures

| use of a simulation | what it must be | measure |
|---|---|---|
| a training spectrum for the ranker or another model: it stands in for a measured spectrum of a structure that has none | like a real cleaned timsTOF spectrum of that structure | **closeness** |
| evidence about a candidate: is this the structure that made the query? | more like the query for the answer than for a rival | **separation** |

The two can move apart. On 21 November 2026 closeness rose and separation did not move (section 4). So every stage
of this design reads both, and the gate names which use a result is good for.

## 4. What is already known

### 4.1 The published simulator

- **Its build** (the paper). A Graphormer reads the molecule. The fragment part marks breakpoint atoms, at most 3 per
  fragment, and the fragments are the pieces left when those atoms are removed. The peak-height part gives each
  fragment 26 outputs (13 hydrogen shifts, each with the charge kept or moved). It cannot model a rearrangement that
  changes how the heavy atoms are joined.
- **Its training** (the paper). The fragment part is trained against breakpoint labels from the MAGMa heuristic,
  which assigns measured peaks to substructures. The loss is a cosine distance, a breakpoint loss, and a third loss
  that forces MAGMa's fragments and fades after 2,500 steps. The paper says that training on the spectrum loss alone
  "fails to converge". It was trained on a workstation with four A5000 GPUs; the GPU hours are not stated. The public
  code is `coleygroup/ms-pred` (MIT).
- **Its size here:** 13.5 million weights, of which 5,164,570 are in the peak-height part (the probe of 21 November).
- **Its inputs:** the structure, the adduct ([M+H]+ and [M+Na]+ are the trained ones), the collision energy, and the
  instrument: [`pipeline/glacier/_chem.py`](../glacier/_chem.py) defines four instrument slots (`Orbitrap`, `QTOF`,
  `IT-FT` and `Unknown`), of which Orbitrap and QTOF were trained and `IT-FT` and `Unknown` are untrained
  ([`capability.json`](../../legacy-pipeline/results/rankers/glacier2/capability.json)). timsTOF spectra have been fed
  to it as QTOF. Three architectural details bind stage 1:
  - **Where the instrument enters** ([`_model.py`](../glacier/_model.py)): `instrument_embedder` is a frozen 4 × 4
    identity matrix concatenated to the atom features before the Graphormer (`root_module`), and `inten_calculation()`
    never receives `instruments`. The learned instrument weights live in `root_module`'s `atom_encoder`, which feeds
    both the fragment part and the peak-height part.
  - **The "merged or unknown" energy vector is untrained:** MassSpecGym held zero spectra without a collision energy
    (`capability.json`), so `collision_embed_merged` is a frozen all-zero vector. Passing `NaN` energy alters the
    predicted fragments and collapses peak heights (−0.078 AUC against 35 eV in
    [`legacy-pipeline/results/rankers/glacier/README.md`](../../legacy-pipeline/results/rankers/glacier/README.md)).
  - **No peaks above the precursor:** for the intact molecule (`frag_hs == total_hs`), `max_add = 0` (`_model.py`), so
    the simulator cannot emit any peak above the monoisotopic `[M+H]+` mass (no ¹³C isotope peaks).
- **Its speed:** 96 structures a second on the box's CPU (831,511 in 8,658 s, 8 processes of 4 threads;
  [simulate_MH_35eV.json](../results/glacier/simulate_MH_35eV.json)); 368.7 spectra a second on one A5000 (the
  paper); on Kaggle, 3,388 s for 39,238 simulations.
- **Its limits:** a structure it cannot parse, with an element it does not know, or with more than 100 heavy atoms
  gets no simulation.
- **What it has seen.** MassSpecGym holds 92 % of the molecules of Enveda natural products, 86 % of TIMS Bench plant
  standards and about 65 % of Public natural products. Of the pair model pilot's 662 never-seen natural products,
  only 61 are not in MassSpecGym; of its 1,923 never-seen molecules of GNPS timsTOF stress, 1,334 are not
  ([pilot_readings.md](../results/pair_model/pilot_readings.md)). On development molecules it saw, the answer's cosine
  is 0.43; on those it did not, 0.21 (the record of 21 November). **Its readings on our development sets are
  flattered by memory.**

### 4.2 The fine-tune of 21 November 2026 (branch `exp-glacier-finetune`, not merged, closed by the user)

Its record is `pipeline/results/glacier_finetune/README.md` on that branch, with scripts and records beside it.

- **What ran:** the peak-height part alone, from the published weights, on [M+H]+ spectra of molecules with at most 70
  heavy atoms, on the box's CPU: 4,000 steps of 16 spectra (64,000 spectra, about 7 % of one pass over the table's
  928,537 [M+H]+ spectra), learning rate 1e-4, 112 minutes (about 1.1 s per training step; an earlier small-molecule
  probe took 0.5 s). Run B added outputs for each fragment less one and two waters. Run C added a loss against one
  rival per spectrum.
- **The target** was each spectrum's peaks as GLACIER's term compares them: the 60 strongest, above 0.5 % of the base
  peak, cut 1.5 Da below the precursor.
- **Closeness rose.** On 243 timsTOF molecules of GNPS timsTOF stress that neither the ranker nor the published
  simulator saw, the answer's cosine went from 0.461 to 0.496 (run A) and 0.510 (run B); for answers with only C, H
  and O, from 0.371 to 0.425 (run B).
- **Separation did not move.** The answer scored above a candidate of its formula 0.784 of the time before, and
  0.780 and 0.781 after. MRR@25 with the new value in the saved score moved by −0.012 [−0.032, +0.007] and
  −0.005 [−0.024, +0.013]. "The rivals' simulations get closer to the query by as much as the answer's."
- **It was worse on molecules measured elsewhere.** On the 199 development molecules that MassSpecGym does not hold
  (184 of them Public natural products, measured mostly on an Orbitrap and simulated as QTOF at 35 eV), MRR@25 went
  from 0.550 to 0.524 (−0.026 [−0.046, −0.007]) and 0.528 (−0.021 [−0.043, −0.003]) at step 1,000.
- **The fragment part misses peaks.** The share of the measured fragment intensity at a mass that GLACIER proposes at
  all is 0.66 for molecules with only C, H and O and 0.86 for molecules with nitrogen. With each fragment less one or
  two waters it is 0.81 and 0.94.
- **What it did not try,** in its own words: new training spectra for the ranker, "the one use of this work that
  depends on closeness and not on separation"; the fragment part, "which needs GLACIER's own training code and a
  GPU"; an encoder of its own for the peak-height part; rivals from the isomer index.

### 4.3 The collision energy

- Matching the energy matters to the simulation: on 300 MSnLib molecules the measured spectrum matches GLACIER at its
  own energy better than at the other by 0.17 to 0.20 in cosine
  ([energy_response.json](../results/glacier/energy_response.json)).
- It has not helped the ranking: +0.004 [−0.004, +0.013] (branch `exp-glacier-energy`), and
  +0.012 [−0.005, +0.032] on Enveda natural products on 21 November.
- **The train file's timsTOF spectra all record their energy:** across all 587,767 [M+H]+ rows of `enveda-180`
  (counted on 22 November 2026 on `combined.parquet`): 40 eV 165,628; 60 eV 165,303; merged 20/40/60 eV 157,828 (plus
  97 two-energy rows); 20 eV 98,911. The pipeline simulates at 35 eV, an energy that none of them has. All 18,564
  [M+H]+ timsTOF spectra from GNPS record no energy.
- **How `enveda-180` merges energies and retains the precursor** (measured on 22 November 2026 on `combined.parquet`):
  on 500 molecules holding all four spectra (`20`, `40`, `60` and `20,40,60` eV), the merged spectrum matches a
  base-peak-intensity-weighted sum (mean shares 0.507 at 20 eV, 0.331 at 40 eV, 0.162 at 60 eV) at cosine 0.983,
  against 0.955 for an equal base-peak-normalized sum. The intact precursor carries 15.1 % of intensity at 20 eV (base
  peak in 13.3 %) and 15.0 % in merged spectra (base peak in 26.3 %), against 0.9 % at 40 eV and 0.0 % at 60 eV.

### 4.4 What the cleaning keeps

The cleaning ([`clean/peaks.py`](../../clean/peaks.py)) is light, and the pipeline applies the same step to the test
spectra before any model reads them: it drops peaks above the precursor + 2 Da, merges points closer than 20 ppm,
drops peaks under 0.1 % of the base peak and keeps at most 300 peaks. A count on 22 November 2026, [M+H]+ spectra:

| library | spectra | peaks before cleaning (median) | peaks after (median) | intensity removed (mean) |
|---|---:|---:|---:|---:|
| the train file, timsTOF (`enveda-180`) | 587,767 | 274 | 61 | 1.7 % |
| MSnLib (`pluskal_ms2`) | 242,391 | 31 | 30 | 0.1 % |
| RIKEN | 107,743 | 10 | 8 | 8.4 % |
| GNPS | 79,227 | 47 | 38 | 2.4 % |
| MassBank | 53,656 | 16 | 16 | 0.4 % |

The public libraries are tidier than the train file's timsTOF spectra. A simulator trained mostly on them learns
tidy spectra.

## 5. The training data

### 5.1 The table

The fine-tune of 21 November built its table with `scripts/table.py` (on its branch) in one minute; its record
gives the counts across all ten adducts: from our table's 2,235,970 spectra it kept **1,428,705 spectra of 231,683
molecules** (928,537 of them [M+H]+; 6,355 molecules with only C, H and O). For **[M+H]+ alone** (counted on 22
November 2026 on `combined.parquet`), our table holds 1,035,797 spectra of **216,338 molecules** with a recorded
collision energy (about 200,000 molecules after exclusions), plus 123,804 spectra without an energy.

This design starts from `table.py` with six changes:

1. **[M+H]+ single-energy spectra first** for stage 1 (429,842 single-energy rows of `enveda-180` at 20, 40 and 60 eV,
   plus single-energy library spectra). On 21 November, `train.py` summed raw unnormalized sigmoids across energies
   while downstream [`training_table.py`](../results/simulated_finetune/scripts/training_table.py) normalized each
   energy to its base peak before summing, and real `enveda-180` merged spectra follow raw base-peak-intensity weights
   (section 4.3). Training on single-energy spectra is three times cheaper per step and removes that mismatch; if
   merged spectra are added later, training and inference must share one merge rule.
2. **Filter out low-resolution and incompatible spectra** that 21 November's `table.py` kept (counted in `[M+H]+` on
   22 November 2026): `low_resolution` (13,288 rows: 9,186 QQQ and 4,102 ion trap, which `table.py` mapped to the
   untrained `Unknown` instrument), `ion_trap_cid` (4,734 rows, which fragment differently from beam CID/HCD;
   [`clean/instruments.py`](../../clean/instruments.py)), `charged_structure` (1,304 rows) and `chimeric` (802 rows).
   Keep only high-resolution beam-CID and HCD spectra (`timsTOF`, `QTOF`, `Orbitrap`).
3. **Keep molecules up to 100 heavy atoms** (GLACIER's own limit), removing `train.py`'s `max_heavy_atoms = 70` cut,
   which dropped 629 non-excluded `[M+H]+` molecules (204 of them C, H, O-only) even though the hidden test extends to
   1,159 Da. Bucket batches by heavy-atom count so padding stays small.
4. **The target is the 100 strongest cleaned peaks up to `precursor_mz + 0.05 Da`**, with no further floor. Cutting at
   `precursor_mz + 0.05 Da` (not `+ 2 Da`) removes ¹³C isotope peaks and co-isolated noise above `[M+H]+` (present at
   >1 % intensity in 32.5 % of `enveda-180` spectra), which GLACIER cannot emit (section 4.1). Whether the intact
   precursor peak itself (`precursor - 1.5 Da` to `precursor + 0.05 Da`) stays in the training target is decided by a
   small test in stage 0.
5. **Drop energy-less spectra in stage 1** (matching `table.py`), so the frozen Graphormer never receives the untrained
   `NaN` energy vector (section 4.1). If a later arm includes energy-less spectra (such as the 18,564 `gnps` timsTOF
   rows and 1,298 unseen energy-less C, H, O-only molecules), feed `35.0 eV` into the frozen `root_module` and pass a
   learned `"unknown_energy"` indicator into `token_mapper` inside `inten_calculation()`.
6. **timsTOF conditioned inside `inten_calculation()`** (section 5.2), and **more molecules held out** (section 6),
   with every training molecule carrying a fold number from 0 to 4 drawn by whole formula with a fixed seed.

### 5.2 The instrument, the energy and the draws

- **Condition `"timsTOF"` inside the peak-height part, not inside the frozen encoder.** Because `root_module` runs
  without gradients in stage 1 (section 4.1), adding a `"timsTOF"` row to `root_module` gives it zero gradient; and
  unfreezing it inside `root_module` perturbs the frozen fragment decoder's choices. Instead, stage 1 feeds `"QTOF"`
  to the frozen `root_module` for timsTOF spectra and **concatenates a three-class instrument one-hot (`Orbitrap`,
  `QTOF`, `timsTOF`) directly into `token_mapper` inside `inten_calculation()`**, with the three new input columns
  initialized to zero so step 0 equals the published checkpoint exactly (matching how GLACIER already passes
  `collision_encoding` into `token_mapper`). Because the 5.2 million peak-height weights remain shared across
  instruments, Orbitrap and QTOF outputs will still move; the gate enforces non-regression on them (section 8). In
  arm 3 (`own_encoder=True`), `inten_root_module` may also take the timsTOF label while `root_module` stays frozen on
  `"QTOF"`.
- **Each spectrum at its own energy** (single-energy spectra first in stage 1, as section 5.1 states).
- **The draws (guarding against `enveda-180` chemical-space confounding).** A count on 22 November 2026 on
  `combined.parquet` shows how sharp the chemistry gap is in `[M+H]+`:

  | library (`[M+H]+`) | distinct molecules | C, H, O-only | contains N | mass 5th–95th pct (Da) |
  |---|---:|---:|---:|---|
  | `enveda-180` (timsTOF) | 167,196 | 7 (0.004 %) | 99.97 % | 268–392 |
  | `enveda-np-examples` (timsTOF) | 210 | 96 (45.7 %) | 52.9 % | 178–718 |
  | `tims_bench` (timsTOF) | 27 | 13 (48.1 %) | 51.9 % | 167–440 |

  After section 6's exclusions, only 5 molecules (9 rows) of `enveda-np-examples` and 1 molecule of `tims_bench`
  remain in training, so timsTOF training data with energies is 99.997 % nitrogen-bearing Enamine screening compounds.
  Because C, H, O-only molecules hold about 80 % of the ranking stage's lost score, **cap `enveda-180`'s share of each
  pass below half (proposal: 25 to 40 %)** and upsample C, H, O-only and natural-product libraries in the remainder so
  that screening compounds do not drown out natural-product chemistry. Stage 0 fixes the shares before stage 1 runs.

### 5.3 What the simulator cannot learn

A simulation holds only peaks that are pieces of the molecule at or below `[M+H]+`. Peaks above `precursor_mz + 0.05 Da`
(¹³C isotopes, co-isolated ions) are removed from the training target (section 5.1). A measured peak below the
precursor that no fragment explains (noise, a contaminant, a rearrangement) cannot be predicted; the target keeps such
peaks, because the loss must see the cleaned fragment spectrum as it is, and the work reports how much of the measured
intensity the simulator explains (section 7). Adding the rest to a simulation is the noise model's job, which is out of
scope.

## 6. What is held out

**Never in the simulator's training, validation or tuning:**

| group | molecules | why |
|---|---:|---|
| `legacy-pipeline/benchmark/frozen/exclude_keys.txt` and `exclude_alias_keys.txt`, by key and by the InChIKey's first block | 5,806 keys and 683 aliases | every never-seen molecule of the evaluation datasets, and the held-out list `final_slice_t1.txt` |
| every molecule of CASMI 2022 transfer and CASMI 2017 | 699 with the external-check fold (the pair model's table record) | the external check |
| the placeholder test file's molecules (`build/predict/placeholder_answers.parquet`, as [`pipeline/pair_model/table.py`](../pair_model/table.py) reads them, by `molecule_key` and `inchikey14`) | 400 | a dry run on the placeholder must not be flattered |
| **group A: the gate's timsTOF group (new)** | 5,000 (a proposal) | a fair comparison on timsTOF needs molecules that neither simulator saw (below) |
| **group A-CHO: the gate's unseen C, H, O-only group (new)** | 200 to 250 (a proposal) | group A has ~0 C, H, O-only molecules and group C has only 61 natural products (below) |

**Group A (the gate's timsTOF group).** Take the train file's timsTOF molecules (`enveda-180`) that are not in
MassSpecGym and have an [M+H]+ spectrum with a recorded energy. The list of MassSpecGym's molecules is the one that
[`pipeline/evaluation/exposure.py`](../evaluation/exposure.py) reads (`massspecgym_any_split`). Draw whole formulas at
random with a fixed seed until they hold 5,000 molecules. No molecule of those formulas trains. Whole-formula draws
keep clusters small (largest formula in a 30k `enveda-180` sample: 78 molecules) and block same-formula rival leakage,
whereas Murcko scaffold splits cause class dropout and formula-or-scaffold clusters percolate into a single giant
component (67 % of the 30k sample). Because `enveda-180` is a combinatorial screening library with essentially no
C, H, O-only molecules (7 of 167,196), group A is always read alongside its low-Tanimoto slice and group A-CHO
(section 11, risk 3).

**Group A-CHO (the gate's unseen C, H, O-only group).** Counted on 22 November 2026 on `combined.parquet`, there are
1,362 non-excluded, non-MassSpecGym C, H, O-only `[M+H]+` molecules with a recorded energy (mostly Orbitrap and QTOF).
Draw whole formulas at random with a fixed seed until they hold 200 to 250 molecules (about 15 to 20 %, keeping over
1,100 unseen C, H, O-only molecules in training). Neither simulator has seen them, and they provide about four times as
much power on C, H, O-only chemistry (and on arm 2's water outputs) as group C's 61 molecules.

**A validation part** for choosing the step of a run: a further 2 % of the training molecules, drawn by whole formula.
It is not a gate group, and no gate group chooses a step.

## 7. The measures

All for one simulator on one group of molecules. A molecule's value is the mean over its [M+H]+ spectra. A
difference between two simulators is paired by molecule. Its interval is the 2.5 % and 97.5 % quantiles over 2,000
bootstrap draws of answers (seed 0), as [pilot_readings.py](../results/pair_model/scripts/pilot_readings.py) draws
them.

**The rivals do not come from the ranker.** For each molecule in groups A and A-CHO, read two rival sets from the
isomer index (`build/formula_to_isomer/index`), excluding the answer itself by the InChIKey's first block:

- **hard rivals (primary for separation):** the top 50 structures of the answer's formula nearest to the answer by
  Morgan Tanimoto (matching the difficulty of a real shortlist);
- **random rivals:** a seeded random 50 structures of the answer's formula (all of them when a formula has 50 or
  fewer).

For the development molecules that have a saved shortlist (groups B to D), read the shortlist's candidates of the
answer's formula as well, so that the result can be set beside the 0.784 of 21 November.

**The cosine** is the stage's own matched-peak cosine (`simulated.cosine`: square-root intensities, one-to-one
matching within max(0.01 Da, 15 ppm)) under two peak rules:

- **the term's rule (fragment region):** the 60 strongest measured peaks, above 0.5 % of the base peak, cut 1.5 Da
  below the precursor;
- **the full cleaned view:** the 100 strongest cleaned peaks up to `precursor_mz + 0.05 Da` (no cut below the
  precursor; the study of the pair model's pilot has this matcher in
  [pilot_diagnosis.py](../results/pair_model/scripts/pilot_diagnosis.py), `matched_cosine`).

**The measures:**

1. **Closeness:** the cosine between the measured spectrum and the answer's simulation, under both peak rules.
2. **Separation:** the share of a molecule's rivals whose simulation has a lower cosine with the measured spectrum
   than the answer's has (a tie counts half); and MRR@25 of the answer among itself and its rivals.
3. **What the simulator explains:** the share of the measured intensity at a mass the simulator proposes, as
   `loss_coverage.py` of 21 November counts it; and the share of the simulated intensity that meets a measured peak.

**Exact energy and instrument rules per group.**

- **Group A:** new simulator as `timsTOF` and published simulator as `QTOF`, at each spectrum's own energy (20, 40,
  60 eV and merged) **and** at fixed 35 eV (what Kaggle runs today).
- **Group A-CHO:** at each spectrum's matched instrument (`Orbitrap` or `QTOF`) and own energy, plus fixed 35 eV.
- **Group B (no recorded energy):** **always benchmark the published simulator at 35 eV as `QTOF`** (what the
  pipeline runs; never pass untrained `NaN` to the published simulator). Read the new simulator at 35 eV as `timsTOF`
  (and at its learned unknown-energy setting if a later arm trains on energy-less spectra).
- **Group C:** at each spectrum's matched instrument and own energy (falling back to 35 eV where energy is missing),
  plus 35 eV as `timsTOF` for the timsTOF natural products.

Report every measure again by **nearest-training-molecule Morgan Tanimoto** (highlighting the low-similarity slice,
`< 0.50` and `< 0.40` where counts allow), and on groups A-CHO, B and C also for C, H, O-only molecules and
glycosides.

**Non-[M+H]+ proxy diagnostic (groups A-CHO, B and C).** Because [`pipeline/isomer_rank/simulated.py`](../isomer_rank/simulated.py)
compares `[M+NH4]+`, `[M-H2O+H]+`, `[M-2H2O+H]+` and all four negative adducts (via a −2 proton shift) against the
`[M+H]+` simulation, report separation on those comparable non-`[M+H]+` spectra as a non-regression diagnostic.

**The groups:**

| group | molecules | instrument | has either simulator seen them? | role |
|---|---:|---|---|---|
| A. the gate's timsTOF group (section 6) | 5,000 | timsTOF, energies recorded | no | **the gate (timsTOF)** |
| A-CHO. the gate's unseen C, H, O-only group (section 6) | 200 to 250 | Orbitrap / QTOF, energies recorded | no | **the gate (unseen C, H, O-only)** |
| B. never-seen molecules of GNPS timsTOF stress that are not in MassSpecGym | 1,334 | timsTOF, no energy (read at 35 eV) | no | **the gate (timsTOF, other chemistry)** |
| C. never-seen natural products that are not in MassSpecGym | 61 (Public natural products 56, Enveda natural products 4, TIMS Bench plant standards 1) | mostly Orbitrap | no | sanity check (small) |
| D. the other never-seen development molecules | 601 natural products, 589 of GNPS timsTOF stress | mixed | the published one has | for information only |

The external check is not read by this work: a simulator is not a finished change of the pipeline.

## 8. The gate

Fixed before any training. Thresholds (minimum gains on group A and non-inferiority bounds on groups A-CHO and B) are
set by the user at the end of stage 0 from the baseline readings, rather than relying on `CI > 0` on 5,000 synthetic
molecules or "interval not wholly below zero" on 61-molecule group C.

**A pass for use as training spectra** needs all of:

1. on group A, closeness improves on **both** the fragment region (`the term's rule`, `<= precursor - 1.5 Da`) and the
   full cleaned view (`<= precursor + 0.05 Da`) by at least the stage-0 minimum gain, with both 95 % intervals above
   zero (and the low-Tanimoto slice reported beside it);
2. on group A, hard-rival separation meets the stage-0 non-inferiority bound;
3. on groups A-CHO and B (group B at 35 eV against the published simulator at 35 eV), fragment-region closeness meets
   the stage-0 non-inferiority bound (point estimate and lower 95 % bound); for arm 2 (water outputs), closeness on
   group A-CHO must improve with its interval above zero.

**A pass for use as evidence about a candidate** needs all of the above and:

4. on group A, **hard-rival separation** improves by at least the stage-0 minimum gain, with its interval above zero;
5. on groups A-CHO and B (at 35 eV against the published simulator at 35 eV), separation meets the stage-0
   non-inferiority bound (and improves on group A-CHO for arm 2).

Group C (`n = 61`) and the non-`[M+H]+` proxy diagnostic are reported with every gate reading as sanity checks.

**If a stage fails condition 1, the work stops** and the record says so. If it passes the first use and not the
second, the record says exactly that, and the user decides what follows. Nothing downstream is retrained on a
simulator that has not passed (the user, 22 November 2026).

## 9. The stages

### Stage 0: the baseline and fixed-fragment diagnostics (no training; table on the box, simulations on Colab)

1. **The table** of section 5 and the held-out groups of section 6 (including group A-CHO), with a record of every
   count and every input's SHA-256. The scripts of 21 November are the start; they are on the branch
   `exp-glacier-finetune`.
2. **The rivals** of groups A, A-CHO and B to D from the isomer index (hard top-50 by Morgan Tanimoto and random 50),
   and their baseline simulations by the published simulator at each energy in use (for group A: the three single
   energies `20`, `40`, `60` eV—forming merged spectra by combining them—plus `35` eV for the fixed-energy baseline).
   Run the ~900,000 gate simulations batched on the Colab GPU (once authorized) rather than on the box's CPU, with a
   200-molecule CPU parity check on the box.
3. **The published simulator's measures** on every group: the baseline of the gate, including the precursor-peak
   check (section 5.1).
4. **Fixed-fragment diagnostics (not a symmetric rival oracle).** Giving every rival the query's measured intensities
   is invalid as a separation ceiling: it erases intensity discrimination and rewards whichever rival proposes more
   masses (checked on 20 `enveda-180` formulas at 40 eV on 22 November 2026: baseline separation 1.000 against 0.945
   for the symmetric oracle). Instead, run two valid diagnostics, both **with and without arm 2's `-H2O` and `-2H2O`
   masses**:
   - **closeness ceiling (answer only):** keep the answer's proposed fragment masses and give each the query's
     measured intensity; this is the upper bound on answer closeness for fixed fragments;
   - **answer-oracle vs. baseline-rivals separation:** score the answer's oracle intensity spectrum against the
     published baseline's rival predictions; this shows how many baseline errors can be fixed by improving the
     answer's peak heights alone (and which molecules remain unfixable without new fragments or water-loss masses).
5. **A timing trial** on one GPU (Colab; the user's authorisation first): the seconds per step and memory of a
   training step, the simulations per second, and whether `_dag.unique_rows`'s `.cpu().numpy()` sync
   ([`_model.py`](../glacier/_model.py)) limits GPU utilization.

Stage 0 ends with a page. The user then fixes the gate's thresholds, the draws of section 5.2, whether the intact
precursor peak stays in the training target, and the budget.

### Stage 1: the peak-height part, at full scale, from the published weights

| | 21 November 2026 | stage 1 |
|---|---|---|
| spectra seen | 64,000 (about 7 % of one pass over the [M+H]+ spectra) | every filtered single-energy [M+H]+ training spectrum (up to 100 heavy atoms), for as many passes as the validation part allows |
| where | the box's CPU, 16 spectra a step | one GPU, larger size-bucketed batches |
| the target | the term's 60 peaks, a floor, the cut | the 100 strongest cleaned peaks up to `precursor_mz + 0.05 Da` (precursor kept or cut per stage 0) |
| the instrument | timsTOF fed as QTOF | frozen `root_module` fed QTOF; 3-class instrument one-hot (`Orbitrap`, `QTOF`, `timsTOF`) concatenated into `token_mapper` inside `inten_calculation()` (section 5.2) |
| the step that is read | the last, and every 1,000 | the one the validation part chooses |
| the rivals of the reading | from our structure lists and saved shortlists | hard top-50 + random 50 from the pool (section 7), plus saved shortlists on dev sets |

- **What trains:** the peak-height part's 5.2 million weights and the new zero-initialized instrument columns of
  `token_mapper`. `root_module` and the fragment part stay frozen; the fragment part's choice passes no gradient.
- **Two arms:** without and with the outputs for a fragment less one and two waters (run B of 21 November: for
  answers with only C, H and O the gain in closeness was +0.054 with them and +0.027 without). Both arms change the
  checkpoint layout (`token_mapper` columns, and `output_map_ext` in arm 2), so updated vendored code ships with them
  (section 10.3).
- **A third arm if the first two pass condition 1:** the peak-height part with an encoder of its own
  (`own_encoder=True`; `inten_root_module` trains with the timsTOF input while `root_module` stays frozen on QTOF).
- **The loss:** one minus the smooth matched-peak cosine of 21 November (ported to run on `masses.device`, fixing the
  hardcoded CPU tensors in `train.py`), with mild `weight_decay` (e.g. `1e-4`). No rival loss in stage 1.
- **What to build:** the 21 November trainer moved to a GPU, with size-bucketed batches up to 100 heavy atoms,
  on-the-fly CPU `DataLoader` featurisation (and optional cached fragment bitmasks if stage 0's trial shows
  `_dag.unique_rows` bottlenecks the GPU), resume from checkpoint, validation readings at fixed steps, and a record.
  `TrainableGLACIER` keeps its parity check: at step 0 with zero-initialized new columns, it matches the vendored
  model byte for byte.

Stage 1 ends at the gate (simulated on Colab GPU, with a 200-molecule CPU parity check on the box).

### Stage 2: the fragment part

Run it **only** if stage 0's fixed-fragment diagnostics (even with arm 2's water-loss masses) or stage 1's result says
that missing fragments remain the limit, and the user wants use 2 when stage 1 gave only use 1.

- **It needs the public training code** (`coleygroup/ms-pred`), which is not on the box and requires DGL,
  `torch_scatter` and Lightning, plus its MAGMa labelling step. Public `ms-pred` lacks arm 2's water-loss head
  (`output_map_ext`) and the `token_mapper` instrument input—and because `MAX_TREE_DEPTH = 3`, a fragment formed by
  breaking a ring (2 breakpoint atoms) has at most 1 breakpoint atom left, so retraining the fragment part alone still
  cannot represent ring cleavage plus `-2 H2O` without arm 2's outputs.
- **Labelling cost and disk:** MAGMa assigns each measured peak to a substructure on CPUs. Measure its time and disk
  footprint on 1,000 spectra first, and run full labelling on cloud/Colab scratch disk (not the box's 37 GB disk),
  starting with a targeted natural-product / C, H, O-only and matched `enveda-180` subset rather than all spectra at
  once.
- **From the published weights,** both parts together, the fragment part at a lower rate, with the paper's losses—but
  avoid restarting `magma_warmup_steps = 2500` full teacher forcing from scratch on a converged checkpoint, which can
  destabilize fragment-intensity alignment.
- **The same table, labels and gate** as stage 1.
- **Check the labelling on timsTOF spectra** before training: the train file's spectra have 61 peaks at the median,
  and the public libraries in our table have 8 to 38 (section 4.4). The labels were first made for spectra like the
  second kind.

Stage 2 ends at the gate.

### Stage 3: from random weights (not planned)

Only if stage 2 passes and the published simulator's memory of MassSpecGym's 31,602 molecules then blocks a use, or
if the user wants to know what nine times the molecules give from the start. It is the largest and riskiest run, and
the paper has no result on how the simulator grows with data.

## 10. What a run needs

### 10.1 On the box (no GPU)

Building the training table, the held-out groups and the rival lists, checking the gate metrics from compact score
files, and running a 200-molecule CPU parity check per candidate checkpoint. The inputs are the shared ones of the
main checkout's `build/` ([`pipeline/paths.py`](../paths.py)); the outputs go to the worktree's own `build/`. **The
box's disk is nearly full** (37 GB free on 22 November 2026, and another user's processes fill it). Keeping gate
simulations on Colab avoids writing ~3 GB and spending ~2.6 CPU hours on the box for every checkpoint; stage 0 writes
about 2 GB of tables on the box. Check the free space first.

### 10.2 On Google Colab (the GPU)

[AGENTS.md](../../AGENTS.md) has the rules for the `colab` tool; `colab skill` prints its guide. In short:

- **The user's authorisation before a GPU is allocated or compute units are spent.** Check `colab usage` and
  `colab sessions` first.
- A named session (`-s <name>`), its own `--config` file, a time limit on every remote command, and
  `colab stop -s <name>` at the end. `colab run` stops the machine when the script ends.
- **The machine's disk is lost when the session stops.** Download every checkpoint (54 MB) and compact reading/record
  to the box before the stop, and during a long run after each validation reading.
- No interactive command from an agent, and no private information in a request or a label.
- The cost guard of the pair model's pilot (`pipeline/pair_model/guard.py`) watches Modal only. Here the bounds are
  the time limits, the balance checked before and after, and a budget that the user sets after stage 0's trial.

**What goes up:** the code (`clean/`, `pipeline/__init__.py`, `pipeline/paths.py`, `pipeline/glacier/`,
`pipeline/isomer_rank/` for the cosine, and the trainer), the training table (about 2 GB), the published checkpoint
(52 MB), and for the readings the held-out spectra and their rivals. The cleaned table itself (1.3 GB) and the
isomer index (12.6 GB) stay on the box: the table and the rivals are built there.

**The GPU and features:** the model is small (13.5 million weights), so any of Colab's GPUs holds it. **Do not
precompute Graphormer features to disk:** measured on 32 `enveda-180` molecules on 22 November 2026
([`_features.py`](../glacier/_features.py)), `edge_input` takes **1.32 MB per molecule** (~285 GB for 216,000
molecules), while `create_graphormer_input` runs in **1.0 ms per molecule** on one CPU core. Compute Graphormer inputs
on the fly in parallel `DataLoader` CPU workers (with an in-memory per-molecule cache across energies). Let stage 0's
trial measure whether `_dag.unique_rows`'s `.cpu().numpy()` sync (`_model.py`) limits GPU utilization; only if it
does, precompute and cache the compact discrete fragment bitmasks (<1 GB) for stage 1. On 21 November a training step
of 16 spectra took ~1.1 s on 8 CPU threads (0.5 s in the small-molecule probe).

### 10.3 Kaggle, later

Out of scope, but two facts bind the design. The ranking stage simulates candidates inside the Kaggle notebook
(3,388 s for 39,238 simulations at fixed 35 eV), so a new simulator must not be much slower. Because both the
`token_mapper` instrument input and arm 2's water outputs change the checkpoint layout, the changed vendored code
ships with any checkpoint that passes the gate.

### 10.4 The rules

- **NIST is banned** in this competition: "any solution using or trained on NIST will be disqualified"
  ([other_data.md](../../other_data.md)). The public code and the paper also have a model trained on NIST'20. Do not
  download it, and do not use any NIST-derived file.
- **The published checkpoint is allowed:** it was trained on MassSpecGym with public code. Training it further on
  permitted data with that code is our own training.
- **Data:** `data/` is raw and untrusted; scripts that read data run with `-I`. Permitted public data only.
- **The held-out list and the external check** stay out, as section 6 says.
- **Work in a worktree;** run `.venv/bin/python -m pytest -q pipeline/tests` before a push; commits and pushes need
  the user's authorisation.

## 11. Risks

1. **Closeness rises and separation does not,** as on 21 November. Then the result is good for training spectra
   only, and the gate says so. Stage 0's answer-oracle vs. baseline-rivals diagnostic shows before training how many
   baseline ranking errors fixed fragments allow peak-height training to fix.
2. **A simulator bent towards timsTOF screening compounds gets worse for natural products measured elsewhere**
   (−0.026 on 21 November). The `token_mapper` instrument input, capping `enveda-180`'s draw share below half, and the
   gate's non-inferiority bounds on groups A-CHO and B are there for this.
3. **Instrument and chemistry remain confounded on timsTOF natural products.** `enveda-180` is 99.97 % nitrogen-bearing
   synthetic compounds (268–392 Da; 7 of 167,196 are C, H, O-only), and after exclusions only 5 `enveda-np-examples`
   molecules and 1 `tims_bench` molecule stay in training. Group A-CHO expands unseen C, H, O-only testing to 200–250
   molecules, but those spectra are Orbitrap and QTOF, not timsTOF; only 61 unseen natural products (mostly Orbitrap)
   sit in group C. Querying a heavy C, H, O-only natural product as `timsTOF` on the hidden test therefore extrapolates
   across `(instrument, chemistry)`.
4. **The fragment part does not train,** or the labelling does not fit timsTOF spectra, or `MAX_TREE_DEPTH = 3` still
   cannot express ring cleavage plus `-2 H2O`. Stage 2 runs only if stage 0/1 proves missing fragments are the limit,
   and measures labelling on 1,000 spectra first.
5. **The published simulator's memory** of 31,602 molecules stays in every model that starts from it. Read the gate
   only on groups A, A-CHO, B and C. A later model must not train on simulations of those molecules as if they were
   honest.
6. **A changed layout must ship to Kaggle** with its code, and the notebook's time must hold (section 10.3).
7. **The intact precursor peak** may inflate closeness without improving fragment prediction, or divert gradients from
   fragments. Peaks above `precursor + 0.05 Da` are already removed from the target; stage 0 decides whether the
   precursor peak itself stays in the training target, and gate condition 1 always requires fragment-region closeness
   (`<= precursor - 1.5 Da`) to rise.

## 12. Decisions

**The user's, 22 November 2026:**

- the work is on the simulator only, for now;
- retrain the simulator on our timsTOF spectra so that it predicts timsTOF-like spectra directly, and on our table;
- nothing is retrained downstream until we are confident that the simulator is better;
- GPU work may run on Google Colab ([AGENTS.md](../../AGENTS.md)).

**Proposed here and awaiting the user's word (revised 22 November 2026):**

1. start from the published weights, not from random weights (section 9);
2. filter low-resolution/ion-trap-CID/charged/chimeric spectra, keep molecules up to 100 heavy atoms, train on
   single-energy `[M+H]+` spectra first with target peaks cut at `precursor_mz + 0.05 Da`, drop energy-less spectra in
   stage 1, and condition `timsTOF` inside `token_mapper` in `inten_calculation()` (section 5);
3. the two measures, hard top-50 + random 50 rivals from the pool, non-`[M+H]+` proxy diagnostic, and the gate's
   minimum effect sizes and non-inferiority bounds set after stage 0 (sections 7 and 8);
4. whole-formula holdouts: group A (5,000 `enveda-180` molecules) and group A-CHO (200 to 250 unseen C, H, O-only
   molecules with energy), with low-Tanimoto slices reported on the gate (section 6);
5. the two arms of stage 1, without and with the water outputs;
6. run gate simulations on Colab GPU (with a 200-molecule CPU parity check on the box), and set the compute-unit
   budget after stage 0's trial.

## 13. Where things are

| what | where |
|---|---|
| the simulator's code, for simulation only | [`pipeline/glacier/`](../glacier/README.md) |
| the published checkpoint and its capability audit | `build/glacier/glacier_msg.ckpt` in the main checkout; [`legacy-pipeline/results/rankers/glacier2/capability.json`](../../legacy-pipeline/results/rankers/glacier2/capability.json) |
| the fine-tune of 21 November: its record, table, trainer, model subclass, readings and probes | branch `exp-glacier-finetune`, `pipeline/results/glacier_finetune/` (the worktree `mass-spec-exp-glacier-finetune` holds no built table; `scripts/table.py` builds it in a minute) |
| our table | `build/clean/combined.parquet` in the main checkout |
| the exclusion lists, held-out list and placeholder test keys | `legacy-pipeline/benchmark/frozen/`, `build/predict/placeholder_answers.parquet` |
| the pool and the isomer index | `build/pool/pool.parquet` (93,003,451 structures), `build/formula_to_isomer/index` |
| the stored simulations of the published simulator | `build/glacier/simulations/`, `build/glacier/isomers/simulations/`, `build/simulated_feature/simulations/` (2.38 million structures at 35 eV; the first two also at 20 and 60 eV) |
| the stage's cosine | [`pipeline/isomer_rank/simulated.py`](../isomer_rank/simulated.py) |
| the saved shortlists of the development molecules | the worktree `mass-spec-dataset-answer-places-2-to-25`, `build/answers_at_places_2_to_25/capture/` |
| the list of MassSpecGym's molecules (what the published simulator saw) | read by [`pipeline/evaluation/exposure.py`](../evaluation/exposure.py) |
| GLACIER's paper and public code | [arXiv 2606.29161](https://arxiv.org/abs/2606.29161); `coleygroup/ms-pred` on GitHub |
| the rules on outside data and models | [other_data.md](../../other_data.md) |
