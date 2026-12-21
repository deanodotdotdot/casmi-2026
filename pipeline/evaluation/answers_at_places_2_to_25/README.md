# Answers at places 2 to 25

A dataset of the molecules where the default pipeline finds the answer and does not put it first. It holds every
molecule of the six [evaluation datasets](../README.md) whose answer stands at places 2 to 25 in the ranking stage's
order, with what the ranking stage read and computed for it.

**Why it exists.** The metric is MRR@25, so a molecule with its answer at place 2 scores 0.5 and one at place 10 scores
0.1. A study of the ranking stage's inputs on 20 November 2026 (the branch `study-input-shift`, not merged) read the
162 molecules of CASMI 2022 transfer that have an [M+H]+ spectrum, with the library off. It found two things:

- The molecules with the answer at places 2 to 25 lose 0.24 of the 0.43 that the pipeline loses there. The answer is
  nearly always behind an annotated candidate of its own formula.
- The answer's closeness to the ranker's training molecules decides most of the score. MRR@25 is 0.36 when the nearest
  training molecule with a measured spectrum is under 0.55 in Tanimoto similarity, and 0.77 at 0.85 and over.

The dataset holds the material to study both: each candidate ahead of the answer with every scorer's value, and each
answer's similarity to the nearest training molecule.

**Dataset ID:** `answers_at_places_2_to_25`. **The counts of the current build:**
[results/evaluation/answers_at_places_2_to_25/counts.md](../../results/evaluation/answers_at_places_2_to_25/counts.md).

## What it is for, and what it is not for

The six evaluation datasets were built from source records, and no outcome was read. This dataset is different: the
pipeline's own outcome chooses its molecules. That limits its use.

- **Use it to study the order.** See which candidates stand ahead of the answer, which scorer puts them there, and
  what the ranker knew about the answer. Develop a feature or a transformation for the ranking stage on it.
- **Do not report a change of the pipeline on it.** No member has its answer at place 1, so no member can lose, and
  nearly any change of the weights reads as a gain here. Read a change on the full evaluation datasets, as
  [AGENTS.md](../../../AGENTS.md) says. The file `all_molecules.parquet` lists every molecule of the source datasets
  with its place, for the denominators.
- **Keep the folds.** Each molecule keeps the `fold` of its source dataset. Fit and choose on folds 0 to 4 only. The
  members from CASMI 2022 transfer and CASMI 2017 are in the fold `external_check`: look at them, and never fit or
  tune on them.
- **Mind what the ranker was trained on.** `trained_on` is true when the ranker was trained on the molecule's measured
  spectra. Most members from Public natural products and GNPS timsTOF stress are such molecules. Read the ranker's
  cosine on the others.
- **The membership belongs to one pipeline.** It is the order of the default set of weights on the day of the build,
  the "vendor set". When the default changes, the members change: build the dataset again, and compare by
  `members.csv`. **The default changed on 21 November 2026** (the vendor set with the checkpoint `final30B` in place
  of `final30` and the fragment term's water rule on), and the dataset was not built again: it still holds the vendor
  set's order.

## The rule

A molecule is a member when all of these are true:

- it is enrolled in the primary denominator of one of the six evaluation datasets;
- the ranking stage ran on its three-spectrum view (`up_to_3_spectra`; the conditional-adduct files for TIMS Bench
  plant standards and CASMI 2017) with the set of weights
  `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable` (the "vendor set", the default set on the
  day of the build and until 21 November 2026), and the library off;
- the best-placed accepted answer stands at places 2 to 25 among all the molecule's candidates.

The library is off because the dataset is about the ranking stage's own evidence. With the library on, a candidate
whose own reference spectrum matches the query goes first, whatever the scorers say. `n_target_references_surviving`
says how many reference spectra of the answer the library would still hold.

A molecule that is in two source datasets is a member once for each dataset where the rule holds, with that dataset's
spectra. `identity_group` names the molecule across datasets, and `one_per_identity_group` marks one case of each.

## The files

`build.py` writes them to `build/answers_at_places_2_to_25/dataset/` of the checkout that runs it.
`answers_at_places_2_to_25.directory()` gives that directory, or the main checkout's when this checkout built none.
`queries.parquet` is model-facing. Every other file is judge-side: it holds the answers.

| File | One row per | What it holds |
|---|---|---|
| `molecules.parquet` | member | the source dataset, the fold, the answer, its place, the candidates ahead of it in counts, the first candidate, the query's spectra in summary, the closeness to the training molecules |
| `candidates.parquet` | kept candidate of a member | the molecule's shortlist (its first 100 candidates by the ranker's score), every candidate at places 1 to 25, and every accepted answer: the structure, the annotation columns, the prior, each scorer's raw value and weighted term, the score, the place |
| `spectra.parquet` | cleaned query spectrum | the spectra as the ranking stage read them (the spectra step's output), with `source_dataset` |
| `queries.parquet` | raw query spectrum | the members' rows of the source datasets' query files, in the competition's `test.parquet` form: `pipeline/run.py --spectra queries.parquet --spectra-state raw` runs the pipeline on the dataset |
| `answers.parquet` | accepted answer | the source datasets' answer rows of the members (`metric_key`, `answer_smiles`) |
| `solution.csv` | member | the organiser metric's solution format, for `organizer_identity.score` |
| `all_molecules.parquet` | enrolled molecule of a source dataset | not part of the dataset: every molecule with its `status` (place 1, places 2 to 25, beyond place 25, answer not a candidate, no candidates), `place`, `fold`, `trained_on` and `member` |
| `record.json` | | written last: the rule, the counts, the checks, each capture's inputs and its check against the saved run, the SHA-256 of every file |

### `molecules.parquet`

- **Identity and split:** `molecule_id` (the source dataset's case id), `source_dataset`, `identity_group`,
  `one_per_identity_group`, `fold`, `scaffold_fold`, `scaffold_group_id`, `trained_on`, and the source dataset's
  exposure columns (`in_competition_train`, `in_cleaned_reference`, `in_massspecgym_any_split`, `in_legacy_tier1`,
  `in_legacy_tier2`, `n_target_references`, `n_target_references_surviving`, `source_studies`, `challenge_subgroups`,
  `gnps_chemistry_group`).
- **The answer:** `answer_key` and `answer_smiles` (the best-placed accepted answer, as the candidate list holds it),
  `primary_answer_smiles`, `formula`, `exact_mass`, `pubchem_only`, `answer_annotated` (the stage's class),
  `answer_pmid_count`, `answer_patent_count`, `answer_np_flag` (in COCONUT or with a taxonomy record), `answer_vendor`
  (the vendor table holds its key), `answer_np_value` (its natural-product-likeness), `answer_formula_rank`,
  `answer_shortlisted`, `answer_score`.
- **Its place:** `place` (2 to 25), `reciprocal_rank`.
- **The candidate list:** `n_candidates`, `n_formulas`, `n_annotated`, `n_shortlisted`, `n_same_formula` and
  `n_same_formula_annotated` (the candidates of the answer's formula), `cosine_place` and `cosine_place_same_formula`
  (the answer's place by the ranker's cosine alone, among all candidates and among those of its formula).
- **Ahead of the answer:** `n_ahead` (place minus 1), `n_ahead_same_formula`, `n_ahead_annotated`; the first candidate:
  `first_key`, `first_smiles`, `first_same_formula`, `first_annotated`, `first_score_minus_answer`,
  `first_tanimoto_to_answer`.
- **The query:** `n_spectra`, `adducts`, `ionization_modes`, `instrument_types`, `has_mh` (an [M+H]+ spectrum is among
  them), `precursor_mz_mean`, `fragment_peaks_mean` (peaks more than 1.5 Da below the precursor).
- **Closeness to the training molecules** ([closeness.py](closeness.py)), for each of the ranker's two training lists,
  `measured` (the molecules with measured spectra that all three checkpoints were trained on) and `simulated` (the
  structures that `sim50` and `sim67` saw as GLACIER simulations):
  - `answer_trained_<list>`: the answer is in the list;
  - `nearest_<list>` and `nearest_<list>_key`: the highest Tanimoto similarity (Morgan fingerprint, radius 2, 2,048
    bits) between the answer and a molecule of the list, and that molecule. It is 1 when the answer is in the list;
  - `nearest_other_<list>`: the same without the answer itself.

### `candidates.parquet`

- **The candidate:** `source_dataset`, `molecule_id`, `key` (the competition's key), `smiles`, `formula_key`,
  `formula_rank`, `formula_llr` (the formula's score), `pmid_count`, `patent_count`, `literature`
  (log1p of each count, summed: what the prior reads), the thirteen annotation columns (`in_coconut` to
  `metabolomics_workbench`), `annotated` (the stage's class: any of them), `np_value`, `np_flag`, `vendor`.
- **The score and its parts:** `score` = `prior` + `formula` + `spectral` + `simulated` + `fragment` + `analogue`, the
  stage's own columns (a null term adds 0). `prior` holds the class term, the literature counts, the
  natural-product share and the two flags.
- **Each scorer's raw value, before its weight:** `raw_cosine` (the ranker's cosine, the mean of the three
  checkpoints), `cosine_sim67`, `cosine_sim50`, `cosine_final30`, `raw_glacier` (GLACIER's simulated-spectrum cosine),
  `raw_frag`, `raw_loss`, `raw_ana`. The last four exist on the shortlist only.
- **The order:** `place` (among all the molecule's candidates), `shortlisted`, `is_answer`, `ahead_of_answer`,
  `same_formula_as_answer`, `tanimoto_to_answer`.
- **What the ranker saw:** `trained_measured`, `trained_simulated` (the candidate's key is in the training list).

Candidates beyond the shortlist and beyond place 25 are not kept, except accepted answers.

## How it is built

Three steps, from the worktree's root. Each writes to this checkout's `build/answers_at_places_2_to_25/`.

```sh
# 1. the fingerprints of the ranker's training molecules (two minutes, once)
.venv/bin/python -I pipeline/evaluation/answers_at_places_2_to_25/closeness.py

# 2. the capture of each source dataset (one to eight minutes each; GNPS timsTOF stress 40 minutes on 20 processes)
OMP_NUM_THREADS=1 .venv/bin/python -I pipeline/evaluation/answers_at_places_2_to_25/capture.py enveda_natural_products --processes 6

# 3. the dataset, and its tracked record
.venv/bin/python -I pipeline/evaluation/answers_at_places_2_to_25/build.py
```

- **The capture** ([capture.py](capture.py)) runs the ranking stage again on one source dataset, with the library off,
  and keeps what the stage computes and does not write: every scorer's raw value, the three checkpoints' cosines and
  the place among all candidates. [inputs/remote_box.json](inputs/remote_box.json) names a saved run of the default
  set for each dataset. The capture reads that run's inputs from its record and stops unless its own order equals the
  saved run's, key by key. The stage's own functions compute every value.
- **GNPS timsTOF stress** had no run of the default set. Its capture is its first run. It needs the cosine caches of
  `sim50` and `final30` (`pipeline/isomer_rank/cosine_cache.py`, about 47 minutes each on 12 threads), and it
  simulates with GLACIER the shortlisted structures that no store holds.
- **The build** ([build.py](build.py)) applies the rule, joins the source datasets' tables, computes the similarities,
  and runs its checks. It stops and writes nothing when a check fails. One check scores each molecule's first 25
  candidates with the pinned organiser metric and requires the mean of 1/place on every source dataset.
- **The tracked record** is `pipeline/results/evaluation/answers_at_places_2_to_25/`: `members.csv` (each member with
  its source dataset, fold and place), `summary.json` and `counts.md`. The data files are in `build/` and are not
  tracked.

After a merge, the integrator puts the dataset in the main checkout's `build/answers_at_places_2_to_25/dataset/`, so
that every worktree reads it from there: run the three steps on the main checkout, or copy the directory `dataset/`
from the worktree that built it (the build of 20 November 2026 was copied). `record.json` holds the SHA-256 of every
file, and the test `test_answers_at_places_2_to_25.py` compares them.
