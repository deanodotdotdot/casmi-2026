# GLACIER: simulated spectra of structures

GLACIER predicts the MS/MS spectrum of a structure. This package is the simulator, copied from the archive on
11 November 2026, and a runner that simulates a list of structures. It ranks nothing and trains nothing.

**Why it is here.** The contrastive ranker reads 0.2 to 0.35 higher on molecules whose measured spectra it trained on
([pipeline readings](../results/evaluation/pipeline_readings.md)), and a test molecule without a public spectrum has
none. Simulated spectra of the annotated structures are the material for trying a fine-tune on synthetic spectra.
GLACIER is the simulator that measured best here: in [M+H]+ the answer's simulation matches the query better than a
same-formula rival's 78 % of the time on molecules it never saw, against 68 % for FIORA
([results/fiora/check.json](../results/fiora/check.json)); ICEBERG was level or behind (legacy:
`results/rankers/iceberg/README.md`).

## The simulations on this box, and their energies

GLACIER's spectra exist at **20, 35 and 60 eV for the two sets of training structures, and at 35 eV only for the
ranking stage's candidates.** All are [M+H]+, QTOF, contract `simulations/v1` (below), made with the release
checkpoint (SHA-256 `f43322c7…`), under `build/`:

| set | structures | energies | made | used by |
|---|---:|---|---|---|
| `glacier/simulations/MH_{20,35,60}eV/` | 831,511 annotated structures without a library spectrum (831,357 simulated: 154 hold an element GLACIER does not know) | 20, 35, 60 eV | 11–12 November 2026 | the ranker's training data (`simulated_v1`: each energy and their sum, [results/simulated_finetune](../results/simulated_finetune/README.md)); the ranking stage reads the 35 eV set |
| `glacier/isomers/simulations/MH_{20,35,60}eV/` | 714,928 natural-product-like PubChem-only isomers | 20, 35, 60 eV | 12–13 November 2026 | the isomer experiment's training data (`simulated_v2`, `simulated_v3`; no gain, [results/isomer_finetune](../results/isomer_finetune/README.md)); the ranking stage reads the 35 eV set |
| `simulated_feature/simulations/MH_35eV/` | 870,567 candidates of the evaluation datasets (each molecule's first 100 that the 831,511 did not hold) | **35 eV only** | 13 November 2026 | GLACIER's term in the ranking stage ([results/simulated_feature](../results/simulated_feature/README.md)) |
| `glacier/cache/MH_35eV/` | what the ranking stage simulated on this box, run by run | **35 eV only** | from 13 November 2026 | GLACIER's term ([isomer_rank/README.md](../isomer_rank/README.md), "Simulations on this box") |

**GLACIER's term in the ranking stage uses 35 eV only** (`pipeline/isomer_rank/simulated.py`, `ENERGY`): it was
measured and its weight fitted with the archive's fixed setting, and other energies and the sum of 20, 35 and 60 eV
were not tried. Matching the energy matters to GLACIER: on 300 MSnLib molecules the measured spectrum matches GLACIER
at its own energy better than at the other by 0.17 to 0.20 in cosine
([results/glacier/energy_response.json](../results/glacier/energy_response.json)). Trying the term at other energies
needs the 870,567 candidates at 20 and 60 eV (about 1.7 million simulations, about 3.5 hours on this box; the 148,589
of the term's structures that are annotated training structures have all three already) and a term that takes its
energy as a setting. On Kaggle each further energy would add about an hour to the notebook (3,388 s for 39,238
simulations at 35 eV).

## What is in it

| file | what |
|---|---|
| `__init__.py` | `load`, `simulate`, `merge_rows`, `strongest`, `Simulation`: the archive's entry points, unchanged; the checkpoint's path and sha256 |
| `_model.py`, `_features.py`, `_decoder.py`, `_graphormer.py`, `_dag.py`, `_chem.py`, `_nn.py` | the vendored model, byte for byte the archive's (legacy: `predict/scorers/glacier/`); torch, numpy, scipy and RDKit only |
| `LICENSE-*.txt` | MIST, ms-pred and Graphormer, all MIT |
| `bulk.py` | `install` (the checkpoint), `parity` (the copy against the archive's stored simulations), `structures` (the list), `simulate` (the run) |

The archive's scorer (the seven `glacier_*` columns of its re-ranker) is not copied. When the ranking stage needs
GLACIER it imports this package.

## Running it

```
.venv/bin/python -I pipeline/glacier/bulk.py install                    # build/glacier/glacier_msg.ckpt, sha256 checked
.venv/bin/python -I pipeline/glacier/bulk.py parity                     # results/glacier/parity.json
.venv/bin/python -I pipeline/glacier/bulk.py structures                 # build/glacier/structures.parquet, results/glacier/structures.json
.venv/bin/python -I pipeline/glacier/bulk.py simulate --energies 35 20 60   # build/glacier/simulations/MH_<energy>eV/
```

`simulate` skips what its shards already hold, so a stopped run is continued by the same command. `--limit N` and
`--out DIR` make a trial that leaves the store alone.

## The structures

The rows of the list of known structures (`build/pool/pool.parquet`, one per competition key) that

- are **annotated**: any of the ranking stage's `ANNOTATION_FLAGS` (`pipeline/isomer_rank/score.py`);
- have **no library spectrum** (`in_library` false);
- lie in the **test's mass range**, 157 to 1,159 Da.

831,511 structures ([results/glacier/structures.json](../results/glacier/structures.json)): 422,637 in COCONUT; of the
rest 12,243 with an organism link, 97,213 in a pathway or a metabolite database, and 299,418 known only through
PubChemLite, NORMAN or DrugBank, which document a compound without saying it is natural.

- Every dev and held-out answer is a library molecule, so none is in the list.
- An answer of CASMI 2022 can be in it. The list is chosen without any answer key, as the hidden test's unreferenced
  molecules would be in it. What a training run may read of the list is that run's decision.
- GLACIER saw MassSpecGym. A structure of the list that is a MassSpecGym molecule would have a library spectrum and
  is therefore not in it.

## The output contract: `simulations/v1`

`build/glacier/simulations/<adduct>_<energy>eV/` (for example `MH_35eV/`): parquet shards `part-00000.parquet`, … of
5,000 rows, in the list's `order` (a seeded random order, so a run stopped early holds a uniform sample), and
`record.json` (the layout, the counts, whether the list is complete).

| column | |
|---|---|
| `molecule_key` | the competition's key |
| `smiles` | the list's SMILES |
| `glacier_smiles` | the canonical SMILES the model saw; null when it simulated nothing |
| `adduct`, `energy`, `instrument` | `[M+H]+`; eV; `QTOF` (the test is timsTOF, a QTOF) |
| `mz`, `intensity` | float64, m/z ascending: the 256 strongest merged peaks, the model's sigmoid outputs, not renormalised |
| `peaks_merged` | the merged peaks before that cut (about 1,000) |
| `error` | empty; the exception when the model raised |

A structure GLACIER cannot read (unparsable, an element it does not know, more than 100 heavy atoms) has empty lists.

The ranking stage's cache, `build/glacier/cache/MH_35eV/`, holds the same columns: what the stage simulated on this
box, one shard per run under a name of its own (`part-c<time>-<pid>-<random>.parquet`, not numbered; the shard's
metadata names GLACIER's checkpoint by SHA-256, the adduct, the energy and the instrument; a shard naming another is
not read), and `writes.jsonl`, one line per append, in place of `record.json`
([isomer_rank/README.md](../isomer_rank/README.md), "Simulations on this box").

## What to know before using the spectra

- **Two adducts were trained**: [M+H]+ and [M+Na]+. A negative spectrum has no simulation of its own; the archive
  compared it with the [M+H]+ simulation moved by −2 protons (0.70 against 0.78 in [M+H]+; FIORA's own [M−H]− model
  ties with that, [results/fiora/check.json](../results/fiora/check.json)).
- **One energy per simulation.** 35 eV was the best fixed energy in the archive's read; it falls off above
  (60 eV: −0.046) (legacy: `results/rankers/glacier2/README.md`). A merged spectrum is the sum of its energies'
  simulations.
- **The numbers depend on the machine and the thread count.** A run simulates one structure at a time on 4 torch
  threads per worker, the archive's layout on this box: `parity` finds 200 of 200 sampled simulations bit-identical to
  the archive's remote-box store ([results/glacier/parity.json](../results/glacier/parity.json)). One thread per
  worker moves intensities by up to 0.005 and changes which peaks are kept for 1 structure in 9. Do not mix layouts in
  one store.
- **A simulation is not a measurement.** It is cleaner than a timsTOF spectrum, and a model trained on both can learn
  to tell them apart instead of learning chemistry.
