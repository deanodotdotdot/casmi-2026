# pipeline/isomer_rank: the known isomers ranked, the submission's order

The fourth stage of the new pipeline: the [isomer stage](../formula_to_isomer/README.md) hands on every known structure
of the formulas it keeps for a molecule, and this stage scores each one, sorts the molecule's candidates once with its
library hits first, and writes the ranked list `pipeline/submission.py` takes its 25 guesses from. It was built on 10
November 2026 from the design note [isomer re-ranking](../docs/isomer-reranking.md): the class prior, the literature
counts and the formula score, library hits first. The ranker's cosine was added on 11 November 2026, GLACIER's term and
the fragment, loss and analogue terms on 13 November. Since 14 November 2026 the stage runs as four steps, and a named
**set of weights** says which scorers it computes and how much each counts (below). A change to this stage is tested on
the [evaluation datasets](../results/evaluation/README.md); the current reading is the standard page
[pipeline_readings.md](../results/evaluation/pipeline_readings.md).

**Since 12 November 2026** the isomer stage hands on by its cut by share in place of a fixed 20 formulas, and this
stage's weights were fitted again on those lists (`fit.py`): the formula-only set's a = 3.891, λ = 0.0999; the ranker's
a = 2.4293, λ = 0.018, b = 24.4764. The ranker's weights changed again on 12 November 2026 with its checkpoint, `sim50`
and then `sim67`; the shipped ones are sim67's, a = 2.0887, λ = 0.0143, b = 24.8251 (`weights.py`,
[`fit_tier1_sim67.json`](../results/isomer_rank/fit_tier1_sim67.json)). The change read on the evaluation datasets,
against the stage as it was: [posterior_cut.md](../results/formula_to_isomer/posterior_cut.md). **The two sections
dated 10 and 11 November 2026 below, and the other pages under results/isomer_rank (`tier1.md`, the dry runs, the
diagnoses), were measured on the fixed cut of 20 with the weights of that time (a = 3.6447, λ = 0.093; the ranker's a =
1.5915, λ = 0.0119, b = 24.4288) and are kept as dated measurements.** They name the sets of weights by their old tier
numbers; [the table below](#the-sets-of-weights) gives each one's name now.

## The sets of weights

`--weights NAME` chooses the set (`stage.py`, `pipeline/run.py`, `pipeline/submission.py`; the Kaggle notebook's
`WEIGHTS` line, which `pipeline/deploy/kaggle_upload.py notebook --weights NAME` sets). The default is
`weights.DEFAULT`, **`ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable`** since the
user's decision of 21 November 2026: the set that scored 0.425 on the public board, the highest score of this pipeline.
It is the default before it with the checkpoint `final30B` in place of `final30` and the fragment term's water rule on;
nothing in it was fitted. From 18 November until then the default was
`ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable`, the "vendor set" (0.420). From 17 November
until 18 November it was `ranker-glacier-fragments-analogues`, the candidate "refit" (0.409), and before that
`ranker-glacier`, the pipeline of the GLACIER notebook (0.392). Each of these scores is within the board's noise of 0.03
of the next.
Each set lives in `weights.COMBINER` with its provenance. A weight a set does not name is 0, and a scorer of weight 0 is
not computed.

| set | scorers (weights) | what it needs to run |
|---|---|---|
| `formula-only` | the prior (λ) and the formula fit (a) | numpy, pyarrow and numba only: no torch, RDKit or scipy |
| `ranker` | the same and the ranker's cosine (b), on every candidate | torch, RDKit and the ranker's checkpoint (`build/isomer_rank/ranker/sim67.pt`, the one the set names) |
| `ranker-glacier` (the default until 17 November 2026; public board 0.392) | the ranker's, and GLACIER's cosine (c = 17.767) on each molecule's first 100 by the ranker's score | the ranker's, scipy, and GLACIER's checkpoint (`build/glacier/glacier_msg.ckpt`) for every structure no store of simulations holds |
| `ranker-fragments` | the ranker's, and the fragment and loss terms (f, l) on the first 100 | the ranker's |
| `ranker-fragments-analogues` (public board 0.386) | the ranker's, and the fragment, loss and analogue terms (f, l, an) on the first 100 | the ranker's, the reference file and the library molecules' fingerprints (`build/isomer_rank/analogue/structures.parquet`) |
| `ranker-glacier-fragments-analogues` (the default from 17 to 18 November 2026, on the user's decisions of 16 to 17 November; public board 0.409, submitted for the board's comparison on the user's decision of 15 November 2026) | the ranker's, GLACIER's cosine (c = 17.767, as `ranker-glacier`) and the fragment, loss and analogue terms (f, l, an fitted around GLACIER's term, the equal centring) on the first 100: the candidate "refit" of [the design](../docs/ranking-stage-decoupled.md), section 7a | what `ranker-glacier` and `ranker-fragments-analogues` need |
| `ranker-glacier-fragments-analogues-nplike` (17 November 2026; not the default, not submitted) | `ranker-glacier-fragments-analogues`'s, entry for entry, and np = 0.6907 times each shortlisted candidate's natural-product-likeness (RDKit Contrib `NP_Score`) added to the prior once the shortlist is drawn (`structure_prior.py`; the shortlist does not move). Written by `pipeline/results/isomer_rank/scripts/structure_prior.py write-set` from [its record](../results/isomer_rank/structure_prior.json); [the experiment](../results/isomer_rank/structure_prior.md) | what `ranker-glacier-fragments-analogues` needs; the NP model ships inside RDKit's wheel |
| `ranker-glacier-fragments-analogues-npshare` (17 November 2026; not the default, not submitted) | `ranker-glacier-fragments-analogues`'s, entry for entry, with the class-share form of NP-likeness after the shortlist: each class's share divided among its candidates in proportion to exp(w × NP), np_annotated 0.5654, np_pubchem_only 2.4665 (`structure_prior.SHARE_RULE`; NP-likeness of every candidate) | what `ranker-glacier-fragments-analogues` needs |
| `ranker-glacier-fragments-analogues-npshare-before` (17 November 2026; not the default, not submitted) | the same form drawn before the shortlist (`np_before_shortlist`), np_annotated 0.5654, np_pubchem_only 2.47: the second follow-up's choice ([the experiment](../results/isomer_rank/structure_prior.md)) | what `ranker-glacier-fragments-analogues` needs; GLACIER simulates the structures the form brings into the shortlist |
| `ranker-mean-of-three` (17 November 2026; not the default, not submitted) | the `ranker` set's a and λ, and the mean of three checkpoints' cosines (`sim67`, `sim50`, `final30`; b = 30.3994) on every candidate | torch, RDKit and the three checkpoints in `build/isomer_rank/ranker/` (`ranker_files`) |
| `ranker-mean-of-three-glacier-fragments-analogues` (17 November 2026; not the default, not submitted) | `ranker-mean-of-three`'s, and `ranker-glacier-fragments-analogues`'s GLACIER, fragment, loss and analogue weights, held, on its first 100 ([ranker_ensemble.md](../results/isomer_rank/ranker_ensemble.md)) | what `ranker-glacier-fragments-analogues` needs, and the three checkpoints; the Kaggle notebook ships one checkpoint and does not run it yet |
| `ranker-glacier-fragments-analogues-substructure` (a candidate, 17 November 2026; not submitted) | `ranker-glacier-fragments-analogues` with another form of the analogue term (`analogue_form`: the substructure relation of the first 5 relatives, the mean of the 3 best s³T) and its own f, l and an, fitted as the default's ([analogue_variants.md](../results/isomer_rank/analogue_variants.md)) | what `ranker-glacier-fragments-analogues` needs; no other file |
| `ranker-glacier-fragments-analogues-npflag` (17 November 2026; not the default, not submitted) | `ranker-glacier-fragments-analogues`'s, entry for entry, and the annotated class's two thirds of the prior divided among the molecule's annotated candidates in proportion to exp(npflag) for a candidate in COCONUT or the taxonomy sources (`in_coconut` or `in_taxonomy`) and 1 for every other annotated candidate, npflag = log 30 (`annotation_kind.py`; the PubChem-only class's third is divided equally as before; after the shortlist, which does not move). Written by `pipeline/results/isomer_rank/scripts/annotated_subclass.py write-set` from [its record](../results/isomer_rank/annotated_subclass.json); [the experiment](../results/isomer_rank/annotated_subclass.md) | what `ranker-glacier-fragments-analogues` needs; nothing more (the flags are the isomer index's columns) |
| `ranker-mean-of-three-glacier-fragments-substructure-npshare-before` (17 November 2026; not the default; submitted that day, public board 0.418) | the four changes of 17 November together: the mean of three checkpoints' cosine (`ranker-mean-of-three`, b = 30.3994), the class-share NP prior before the shortlist (np_annotated 0.5654, np_pubchem_only 2.47), the substructure form of the analogue term, npflag = log 30 after the shortlist, GLACIER's c = 17.767, and f, l, an refitted around that base (2.6899, −0.1623, 1.8607). Written by `pipeline/results/isomer_rank/scripts/combined.py write-set` from [its record](../results/isomer_rank/combined_dev.json); [the experiment](../results/isomer_rank/combined.md) | what `ranker-glacier-fragments-analogues` needs, and the three checkpoints; on Kaggle the ranker dataset with them (`kaggle_upload.py ranker --weights` this set) |
| `ranker-glacier-fragments-analogues-embedding` (17 November 2026; not submitted, not the default) | `ranker-glacier-fragments-analogues`'s, unchanged, and the embedding-analogue term (e = 0.7624, `embedding_term.py`): the library molecules whose spectra the ranker's spectrum tower embeds nearest to the query's, their Tanimoto to each shortlisted candidate ([embedding_analogues.md](../results/isomer_rank/embedding_analogues.md)) | what `ranker-glacier-fragments-analogues` needs, and the embeddings file (`--embedding-library`; `results/isomer_rank/scripts/reference_embeddings.py`); not yet a Kaggle dataset |
| `ranker-glacier-fragments-analogues-batch` (a candidate, 17 November 2026; not scored on the board) | `ranker-glacier-fragments-analogues`'s, and the batch term (ba = 2.0404, `batch_term.py`): each candidate's likeness to the first candidates of the run's other molecules whose spectra match the query under a mass shift, a second pass over the first 100 by the default score. A molecule's ranking then depends on the run's other molecules ([the record](../results/isomer_rank/batch_analogues.md)) | what `ranker-glacier-fragments-analogues` needs |
| `ranker-glacier-fragments-analogues-npflag-obtainable` (17 November 2026; not the default, not submitted) | `-npflag`'s, entry for entry, and npobt = log 3: inside the annotated class a candidate whose key COCONUT holds in two or more collections and a vendor sells (a vendor-like synonym or a vendor's collection) gets 3 times the share, multiplied with npflag's (`annotation_kind.py`, after the shortlist). Written by `pipeline/results/isomer_rank/scripts/coconut_fields.py write-set` from [its record](../results/isomer_rank/coconut_fields.json); [the experiment](../results/isomer_rank/annotated_subclass.md), last section | what `ranker-glacier-fragments-analogues` needs, and the table of keys `isomer_rank/coconut_obtainable.parquet` under the built inputs (60,818 keys, 1.0 MB; `coconut_fields.py obtainable-table` builds it from COCONUT's CSV) |
| `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable` (the "vendor set"; the default from the user's decision of 18 November 2026 to that of 21 November 2026; submitted 18 November, public board 0.420) | `ranker-mean-of-three-glacier-fragments-substructure-npshare-before`'s, entry for entry (f, l and an not refitted), and npobt = log 3: inside the annotated class a candidate whose key COCONUT holds in two or more collections that a vendor sells gets 3 times the share (`annotation_kind.py`). Written by `pipeline/results/isomer_rank/scripts/combined.py` from [its record](../results/isomer_rank/combined_dev.json); [the experiment](../results/isomer_rank/combined.md), Round 5; [the Kaggle run](../results/isomer_rank/obtainable_submission.json) | what `ranker-mean-of-three-glacier-fragments-substructure-npshare-before` needs, and npobt's table of keys, `build/isomer_rank/coconut_obtainable.parquet` (1 MB; `--obtainable` names another); on Kaggle the dataset `mass-spec-coconut-obtainable` beside the ranker dataset with the three checkpoints |
| `ranker-mean-of-three-final30b` (20 November 2026; not the default, not submitted alone) | `ranker-mean-of-three`'s, entry for entry, with the checkpoint `final30B.pt` in place of `final30.pt` (`sim67`, `sim50`, `final30B`; b = 30.3994, not fitted again). `final30B` is `final30`'s recipe with half of the curriculum's hard negatives drawn from the rest of PubChem (`legacy-pipeline/results/ranker/README.md`). Written by `pipeline/results/isomer_rank/scripts/final30b_sets.py`, which types no number | torch, RDKit and the checkpoints `sim67.pt`, `sim50.pt` and `final30B.pt` in `build/isomer_rank/ranker/` (`contrastive.py install --source CKPT --name final30B.pt`) |
| `ranker-mean-of-three-final30b-glacier-fragments-substructure-npshare-before-obtainable` (20 November 2026; not the default; submitted that day, public board 0.421) | the vendor set's, entry for entry, on `ranker-mean-of-three-final30b` in place of `ranker-mean-of-three`; nothing fitted. Written by `final30b_sets.py` | what the vendor set needs, with `final30B.pt` in place of `final30.pt` |
| `ranker-mean-of-three-glacier-fragments-water-substructure-npshare-before-obtainable` (20 November 2026; not the default; submitted that day, public board 0.424) | the vendor set's, entry for entry, and the fragment term's water rule (`fragment_water` 2, below); f and l not fitted again. Written by `pipeline/results/isomer_rank/scripts/fragment_water_set.py` | what the vendor set needs |
| `ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable` (**the default** since the user's decision of 21 November 2026; submitted that day, public board 0.425) | the two rows above together: the vendor set's weights, entry for entry, on `ranker-mean-of-three-final30b`, with the water rule (`fragment_water` 2). Nothing fitted and no number typed: written by `pipeline/results/isomer_rank/scripts/water_final30b_set.py` from the two sets. Read on no evaluation dataset before the submission (a smoke run only) | what the vendor set needs, with `final30B.pt` in place of `final30.pt`; on Kaggle the ranker dataset with `sim67.pt`, `sim50.pt` and `final30B.pt` |

The sets after `ranker` extend it: each holds only its own weights and constants, and names the weights of
`ranker` it was fitted on (`fitted_on`). A set fitted on other weights of `ranker` is refused. A set with the fragment,
loss or analogue terms also names the centring of those terms its weights were fitted with (`centring`: `probability`
or `equal`, below), and runs only with it; the two fragment sets scored on the board name `probability`, and
`ranker-glacier-fragments-analogues` names `equal`. The `ranker` set names how
its cosine pools a molecule's spectra (`pooling`: `weighted-mean`, as every shipped set was fitted and scored, or
`capped`, below), and the sets that extend it name it among what they were fitted on. `--weights FILE.parquet`
gives each molecule its own weights (the dev readings; `fit.py` writes them): the columns `a`, `lambda` and `q` and any
of `b`, `c`, `f`, `l` and `an` name the scorers, and the constants of each scorer come from the shipped set that holds
it, and the column `centring` names the centring of its fragment and analogue weights (a file without it is of the
probability centring).

**Sets combined by name** (14 November 2026). Shipped sets that extend `ranker` can be named together, joined by `+`:
`--weights ranker-glacier+ranker-fragments-analogues` is the ranker's set with GLACIER's term (c and its setting from
`ranker-glacier`) and the fragment, loss and analogue terms (f, l, an, their constants and centring from
`ranker-fragments-analogues`). Every number is read from the set that holds it, and each part is checked as on its own;
two parts that weigh the same scorer, or that name a constant differently, are refused. It is not a shipped set: it is
the candidate "reuse" of the rule in [the design](../docs/ranking-stage-decoupled.md), section 7a, written before any
fit or reading of a set that holds GLACIER's term with the fragment terms.

**The set `ranker-glacier-fragments-analogues`** (15 November 2026) is that rule's other candidate, "refit", as a
named set, so that the Kaggle notebook can run it (the code dataset ships only `.py` files). `fit.py --refit-set` writes
it from the committed record of its fit (`pipeline/results/isomer_rank/fit_evidence_with_glacier.json`), and refuses a
record that is not the rule's refit; no number is typed. It holds c and GLACIER's constants as `ranker-glacier` holds
them, f, l and an fitted around GLACIER's term on every development fold, the constants of the fragment, loss and
analogue terms as `ranker-fragments-analogues` holds them, and the equal centring. On the user's decision of 15 November
2026 both candidates, "reuse" (the combined name) and "refit" (this set), were submitted so that the public board
compares them. "Reuse" scored 0.408 and "refit" 0.409, against `ranker-glacier`'s 0.392 and forecasts of 0.427 and
0.420: each gain is under the board's noise of 0.03, and the board does not tell the two apart
([the record](../results/isomer_rank/combined_set.md); [the submissions](../deploy/README.md#submissions)). On the
user's decisions of 16 to 17 November 2026 "refit" was the default set: `fit.py --refit-set --default
ranker-glacier-fragments-analogues` wrote `_stage.json` and the set's provenance, its numbers unchanged. A later fit
keeps the set as written while the `ranker` set it was fitted on stays, as it keeps `ranker-glacier`. On the user's
decision of 18 November 2026 the default was `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable`
(`fit.py --refit-set --default` with that name wrote `_stage.json`; no number of any set changed), and on the user's
decision of 21 November 2026 it is `ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable`, written
the same way.

**The water rule** (20 November 2026; `fragment_water` in a set, off in every set that does not name it). The fragment
term explains a peak by a bond-cut fragment of the candidate plus the charge carrier, with one hydrogen more or less.
With the rule on, for the proton carrier, a fragment that holds n or more oxygen atoms also gives the ions of that
fragment less n waters, for n from 1 to the set's `fragment_water` (2 in the shipped sets), each with the fragment's own
weight (`fragments.ion_table`). The reason is chemical: steroids and terpenoids fragment mostly as pieces that have
already lost water, and the cuts alone do not make those ions. The sets that name the rule hold the vendor set's f and
l, not fitted again, and without the rule the term's values are unchanged. The stage's record names the rule
(`config.fragment.water_rule`).

**No silent fallback.** A set whose inputs are missing stops before it ranks anything, names what is missing, and names
the set that needs none of them (`--weights formula-only`): the ranker's checkpoint, torch, RDKit, and GLACIER's
checkpoint when there is neither a store nor a cache of simulations. With stores, a run that must simulate a structure
and has no GLACIER checkpoint stops the same way once it knows what is missing.

**The old names.** Until 14 November 2026 the stage took `--tier N`, and the records, readings and pages named the sets
by number. Current text names the sets; this table maps the old numbers to the names. Dated records, dated scripts
and their outputs keep the numbers of their day: read them with this table.

| old name (until 14 November 2026) | what it was | name now |
|---|---|---|
| tier 0 (`--tier 0`; `weights.TIER = 0` made it the stage's default) | the prior and the formula fit, no spectral model | `formula-only` |
| tier 1 without GLACIER's term (`--tier 1 --no-simulated`, or `--tier 1` with a weights file; before 13 November 2026, all of tier 1) | the same and the ranker's cosine | `ranker` |
| tier 1 with GLACIER's term (`--tier 1` with the shipped weights, from 13 November 2026; the notebook's `TIER = 1`) | the same and GLACIER's cosine on the first 100 | `ranker-glacier` |
| tier 2 (`--tier 2`) | the ranker's and the fragment and loss terms on the first 100 | `ranker-fragments` |
| tier 3 (`--tier 3`) | the ranker's and the fragment, loss and analogue terms on the first 100 | `ranker-fragments-analogues` |

The other names that changed with them:

- `weights.py`: `TIER` is now `DEFAULT` (a name, `ranker-glacier`, where it was 0); `A`, `LAMBDA` and `PROVENANCE` are
  `COMBINER["formula-only"]`; `TIER1` and `PROVENANCE_TIER1` are `COMBINER["ranker"]`; `SIMULATED` is
  `COMBINER["ranker-glacier"]` (its `top` is `shortlist`, its `fitted_on_tier1` is `fitted_on`); `TIER2` and `TIER3` are
  `COMBINER["ranker-fragments"]` and `COMBINER["ranker-fragments-analogues"]` (their `scope` is `shortlist`, their
  `tier1` is `fitted_on`).
- The record: `config.tier` (and `config.simulated` for the choice of GLACIER's term) is `config.weights_set`, with the
  scorers in `config.configuration` (contract `ranked/v4`); `config.spectral.molecules_scored_as_tier_0` is
  `molecules_without_a_cosine`.
- The readings (`pipeline_readings.py`, `per_molecule.csv`, `summary.json`): `t0_<condition>` is
  `formula_only_<condition>`, `t1_<condition>` is `ranker_glacier_<condition>` (it held GLACIER's term from 13 November
  2026; before that it was the `ranker` set), `t3_<condition>` is `ranker_fragments_analogues_<condition>`, and the
  stage's directories `isomer_rank_t0_nolib` and so on follow. The snapshots of the submitted pipelines
  (`pipeline_readings/submitted_2026-11-1*`) keep their names.
- `fit.py`: `--tier 1` is `--fit ranker`, `--evidence` is `--fit fragments`, the plain fit is `--fit formula-only`, and
  `--default-tier` is `--default NAME`; the evidence fit's records name the sets. The kept file names of the fits
  (`fit_tier1*.json`, `weights_t1_*.parquet`) are those of the first fits.

**The term uses GLACIER at 35 eV only.** The training structures' simulations exist at 20, 35 and 60 eV, but the
candidates' store and the cache hold 35 eV only, and other energies have not been tried for the term
([glacier/README.md](../glacier/README.md), "The simulations on this box, and their energies"). GLACIER's term (13
November 2026, `simulated.py`): the mean over the molecule's comparable query spectra of the archive's matched-peak
cosine with GLACIER's [M+H]+ simulation at 35 eV ([M+H]+ family as it is, negative family moved by −2 protons, [M+Na]+
and [M+K]+ not compared). c = 17.767 was fitted on folds 0 to 4 on top of the `ranker` set's weights. On CASMI 2022
transfer's 372 molecules that neither model saw and that have no reference spectrum left, board-like MRR@25 went from
0.230 to 0.279 (+0.048 [+0.028, +0.069]); on the natural products GLACIER never saw the folds read no gain
([results/simulated_feature](../results/simulated_feature/README.md)). GLACIER simulates what the stores of its runs do
not hold, one structure at a time on 4 torch threads per process, as the stores were made: a test finds a simulation
made by the stage equal to the store's bit for bit. The fragment sets add their terms to the ranker's score without
GLACIER's term, as their weights were fitted.

**Simulations on this box: the stores and the cache** (`simulated.py`; 13 November 2026). On a checkout with
`build/glacier/` the stage reads, by default, the cache `build/glacier/cache/MH_35eV` first and then the stores that
exist (`simulated.STORES`: the 831,511 annotated structures of `results/glacier`, the evaluation datasets' candidates of
`results/simulated_feature`, the 714,928 isomers of `results/isomer_finetune`), and appends what it simulates to the
cache, so that a structure is simulated once for every later run: an experiment that changes which candidates get the
term (another ranker, other weights, more candidates) pays for its new structures once. A simulation that raised is
not cached; an empty one is. Each append is a shard of its own name (`part-c<time>-<pid>-<random>.parquet`, written
under a temporary name and renamed), so runs at once do not collide, and `writes.jsonl` logs it. The values are the
stores' bit for bit, so a reading does not depend on what was cached.

- `--simulations DIR ...` names the stores (given with no directory: none); `--simulation-cache DIR` the cache (a
  worktree can name the main checkout's); `--no-simulation-cache` neither reads nor appends to it. To time GLACIER,
  give both `--simulations` (no directory) and `--no-simulation-cache`: every structure is then simulated.
  `pipeline/run.py`, `pipeline/submission.py` and `results/evaluation/scripts/pipeline_readings.py` take the same.
- The environment: `PIPELINE_SIMULATION_CACHE=DIR` names the cache for every run that does not name one;
  `PIPELINE_LOCAL_SIMULATIONS=off` turns the default stores and cache off (stores or a cache named on the command line
  still apply). The tests and `results/isomer_rank/scripts/dry_run.py` set it, so that they run as the notebook does.
- A cache this process cannot write (another user's checkout, a full disk) is read but not appended to; a write that
  fails is logged, and the run goes on. A store whose `record.json`, or a cache shard whose metadata, names another
  setting (GLACIER's checkpoint, adduct, energy or instrument) is not read, nor a shard that cannot be read.
- When the simulations that raise are more than 1 % of the structures the term reads (the stores' and the cache's
  included), or all of them, the run stops with the count and the first error once the others are cached. The share is
  of every structure read, not of those simulated in the run: a structure that raised is not cached, so every later
  run simulates it again, and one such structure would otherwise be all of a rerun's simulations.
- On Kaggle the code ships without `build/`, so nothing is read or written there: the notebook simulates every
  structure, as before.
- The lookup reads each store's SMILES once and matches them all at once: GNPS timsTOF stress's 732,100 structures in
  13 s against three stores (90 s before), CASMI 2022 transfer's 37,249 in 4 s.

It imports `clean/` (the adduct vocabulary, the instrument classes), `pipeline.spectra` (how a stage reads the cleaned
spectra), `pipeline.formula_to_isomer` (paths, the held-out list, the competition key) and `pipeline.formula_rank` (two
helpers), and nothing from the legacy pipeline; only the tests compare it with the archive.

## The four steps (14 November 2026)

Change A of [the decoupled design](../docs/ranking-stage-decoupled.md). The stage before it and after it, run on the same
inputs, wrote the same scores and the same orders in all 136 runs of the check: every set of weights under every library
condition on the six evaluation datasets ([refactor_check.md](../results/isomer_rank/refactor_check.md)). The check
script's default is smaller: the sets `formula-only`, `ranker-glacier` and `ranker-fragments-analogues` with the twins
hidden, three runs a dataset (`refactor_check.py run` and `compare`; `--matrix full` for every set and condition).

| step | module | what it does |
|---|---|---|
| the set of weights | `combiner.py` (`configure`, `resolve`) | reads the named set from `weights.COMBINER` (or a dev weights file): the scorers it computes (those of weight other than 0), their weights, the shortlist's length and the scorers' constants. A stale set is refused |
| shortlist | `shortlist.py` | each molecule's first 100 candidates by the ranker's score (no GLACIER, fragment or analogue term), the library off, and their probabilities, the centring weights of the fragment, loss and analogue terms. Run only when a scorer reads it |
| scorers | `scorers.py` | one function per scorer, holding no weight: the formula fit and the ranker's cosine (every row), GLACIER's cosine, `frag`, `loss` and `ana` (the shortlisted rows) |
| prior | `score.py` (`prior`) | the class term at q and λ times the literature counts; a set with np adds np times each shortlisted candidate's natural-product-likeness once the shortlist is drawn (`structure_prior.py`) |
| combiner | `combiner.py` (`combine`, `order`) | the prior plus each scorer times its weight, then the order: library hits first, then the score |

- **One tie rule for every set**: candidates of equal score fall to the formula's rank, then to the candidates' order
  (the competition key within a formula). Until 14 November 2026 the set `ranker-glacier` broke a tie of the new score
  by the score without the term first; that rule is gone, and it moved no candidate in the check.
- **A molecule without a ranker cosine** (none of its spectra has a finite embedding) is one named rule,
  `combiner.no_cosine_rule`: the `formula-only` set's a and λ, b 0, the spectral column null, and every other scorer of
  the set as for the others (GLACIER's term included), over its shortlist by that score. No molecule of the evaluation
  datasets takes it; a unit test covers it.
- **The centring of frag, loss and ana** is the shortlist's probabilities, passed to the scorers as an explicit input
  (`centre`), so that the design's equal weights are a one-line change to be measured on its own.
- **Shortlisted candidates first** is an option (`shortlisted_first`; `score.order`'s `shortlisted`) that no shipped set
  uses. A row beyond the shortlist has no GLACIER, fragment or analogue value: its score is the prior, formula and
  spectral columns. Without the option, with the fragment terms a shortlisted candidate with negative evidence can fall
  below such a row; with GLACIER's term it cannot, because c and the cosine are never negative.

*14 November 2026, the centring named and measured:* the centring is now a named property of each set of weights
(`shortlist.CENTRINGS`): `probability`, the shortlist's probabilities under the ranker's score, which both shipped
fragment sets name and keep; or `equal`, every shortlisted candidate of the formula weighing the same (the design's
section 3). Inside a formula the two differ by one constant per term, so no order among the shortlisted candidates of a
formula changes; between formulas the order can. A set runs only with the centring its weights were fitted with
(`fit.py --fit fragments --centring`, which writes it into the fit's record, the per-molecule weights and
`weights.py`; a weights file's column `centring`); the stage refuses a run that asks for another (`--centring`).
Measured on its own ([equal_centring.md](../results/isomer_rank/equal_centring.md)): the fit gives the same f, l and an
under both centrings, the board-like reading moves by 0.001 or less on every dataset (every molecule, and the molecules
the ranker never saw) and on the external check, and the criterion adopts the equal centring for every set fitted from
now on; the shipped sets keep the probability
centring, and their output did not move ([refactor_check_centring.md](../results/isomer_rank/refactor_check_centring.md)).

*14 November 2026, the pooling named and the cap measured:* the ranker's cosine of a molecule is the mean of its
spectra's cosines weighted by adduct (`contrastive.ADDUCT_WEIGHTS`), divided by the weights' sum. How it pools is now a
named property of the `ranker` set (`scorers.POOLINGS`): `weighted-mean`, as every shipped set was fitted and scored;
or `capped`, divided by the larger of the sum and 1, so that a molecule with only weak-adduct spectra (one [M+Na]+
spectrum: weight 0.2) keeps them at their weight, and a molecule with an [M+H]+ or [M−H]− spectrum is unchanged. The
sets that extend `ranker` name the pooling among what they were fitted on (`fitted_on`). A dev run asks for the cap
with every weight held (`--pooling capped`, or a weights file's column `pooling`), and its record says so. **The cap
changes the shortlist's score too, for the molecules it touches. That is intended: the shortlist reads the same pooled
cosine as the combiner.** The cosine caches hold every (candidate, spectrum) cosine, so the cap is pooled from them
(`Cache.combine(pooling=...)`) without embedding again. Measured on its own
([pooling_cap.md](../results/isomer_rank/pooling_cap.md)): `ranker-glacier` with the cap reads −0.001 [−0.003, +0.000]
on the never-seen natural products, its criterion fails, and the pooling stays as scored; the shipped sets did not move
([refactor_check_pooling.md](../results/isomer_rank/refactor_check_pooling.md)).

## What the stage does

**One score per candidate, over all the molecule's candidates of the formulas handed on at once** (`score.py`,
`combiner.py`):

    score(c)   = prior(c) + formula(c) [+ spectral(c) + simulated(c) + fragment(c) + analogue(c), as the set weighs them]
    prior(c)   = log(share of c's class / the molecule's candidates of that class) + λ · pop(c)
    formula(c) = a · formula_llr(c)
    pop(c)     = log1p(pmid_count) + log1p(patent_count)

- **The class** is *annotated* when any of the index's flags `in_coconut`, `in_taxonomy`, `in_pathway`,
  `in_pubchemlite`, `in_chebi`, `in_norman`, `chebi_id`, `drugbank`, `hmdb`, `kegg`, `lipidmaps`, `metabolights`,
  `metabolomics_workbench` is set; otherwise *PubChem-only*. **`in_library` is read nowhere.** The PubChem-only class
  holds the share **q = 1/3** of the prior and the annotated class 2/3 (the user's decision of 10 November 2026; a
  parameter, `--q`, not fitted), each divided equally among the molecule's candidates of the class. A class without a
  candidate takes nothing. *17 November 2026:* q must lie strictly between 0 and 1. At 0 every PubChem-only candidate
  would score minus infinity, which loses their order among themselves, the shortlist's choice among them and their
  GLACIER, fragment and analogue terms; its limit is the option `--annotated-first` (off by default): every annotated
  candidate of a molecule before every PubChem-only one, after the library hits, in the shortlist and in the order, each
  class by its score (within a class the class term is one constant, so the order inside it does not depend on q). It
  is refused for a set with the probability centring. The experiment that reads q = 0.15, 0.05 and annotated first:
  [docs/pubchem-only-share.md](../docs/pubchem-only-share.md).
- **`a` and `λ`** are fitted offline (`fit.py`, below) and ship with the code in `weight_sets/`: the `formula-only` set's **a =
  3.891, λ = 0.0999** (3.6447 and 0.093 until 12 November 2026, on lists cut at 20); the `ranker` set's a = 2.0887, λ =
  0.0143 with b = 24.8251.
- **Ties** fall to the formula's rank, then to the candidates' contract order (the competition key within a formula).

**Library hits** (design section 3). Each candidate whose competition key has reference spectra is scored against the
molecule's query spectra: for each query spectrum with at least one reference spectrum of the candidate *under the
query spectrum's own adduct*, the best cosine over those references; the candidate's **library cosine** is the mean
over such spectra (a cosine of 0 counts; a spectrum without a reference of the candidate is left out). **Candidates
with a library cosine of 0.7 or more go first, by that cosine; every other candidate follows by the score.** The cosine
is the legacy `cosine_exact` (square-rooted intensities, peaks matched within 0.01 Da, each peak used once, strongest
products first), compiled with numba and computed exactly for every pair.

**The query spectra** must be cleaned exactly as the references were, once. That is the pipeline's first step,
[`pipeline/spectra`](../spectra/README.md): it cleans a raw file (the competition's `test.parquet`) with
`clean.peaks.clean_peaks` and passes a cleaned one (the legacy dev sets' query files) through, and this stage reads the
file it names (`--spectra <out>/spectra`, or the cleaned file itself) and cleans nothing. The dev query files are rows
of the cleaned table peak for peak (all 5,238 query spectra of legacy dev set 1 without the held-out slice and all
19,614 of set 2, matched by `observation_key`), and cleaning them again would change 40 and 1 of them, the double
cleaning the legacy pipeline once did ([`query_state.json`](../results/isomer_rank/query_state.json)). When the
candidates' record names the spectra file the chain read (the isomer stage carries its SHA-256 forward), the stage
refuses any other. Adduct labels go through `clean.adducts.norm_adduct`; a spectrum whose adduct is not an ion of the
intact molecule is left out, and one without peaks is kept and scores 0 against any reference, as in the legacy
pipeline.

**For dev readings only**, `--hide` names reference spectra a molecule's candidates may not be scored against
(molecule_id, observation_key), and `--weights` gives each molecule its cross-fitted weights; on the test there is
neither, and the record says so.

**Every molecule of the input gets a row.** A molecule without a candidate (the isomer stage's `no_usable_spectrum`,
`no_formula` or `none_known`) is `fallback`, and the submission writes its one fallback guess, `CCO`.

## Modules

| module | what it holds |
|---|---|
| `cosine.py` | `cosine` (one pair) and `pair_cosines` (many pairs of rows of two flat peak tables, in parallel): the legacy `cosine_exact`, compiled with numba |
| `reference.py` | the reference file: `build` (offline; the key check needs RDKit) and `Reference` (the reader: memory-mapped arrays; `key_index`, `groups` of (key, adduct), `spectra_of_observation_keys`) |
| `structure_prior.py` | the structure columns of a candidate, per distinct SMILES (RDKit Contrib's `NP_Score` and `SA_Score`, inside RDKit's wheel), and the term of the scorer `np` (`term`: np times NP-likeness on the shortlisted rows, 0 elsewhere); the class-share form (`share_spread`: a set's `np_annotated` and `np_pubchem_only` divide each class's share in proportion to exp(w_class × NP) through `score.prior`'s `spread`, before the shortlist when the set says `np_before_shortlist`; no shipped set uses it); RDKit |
| `score.py` | the prior and the order: `annotated`, `pop`, `class_term`, `prior`, `terms` (the shortlist's score: the prior, the formula fit and the ranker's cosine), `order` (with the option `shortlisted`); `Q`, `CUTOFF`, `ANNOTATION_FLAGS` |
| `weights.py` | reads the shipped sets of weights, one file each in `weight_sets/<name>.json` (each with its constants, the weights of `ranker` it was fitted on, and its provenance), as `COMBINER`, and `weight_sets/_stage.json` as the default set `DEFAULT` and the organism prior's exponent `ORGANISM` (0, off); `fit.py` writes the files. One file per set, so that two branches that fit different sets never edit the same file |
| `stage.py` | the stage (CLI, `run`): candidates/v1 and the cleaned spectra in, ranked/v4 out, the four steps in turn; `library_cosines` (with two options for dev diagnoses only: a mask hiding reference spectra from every molecule, the best spectrum in place of the mean); `read_ranked` checks an output against the contract and reads every earlier one |
| `combiner.py` | the sets of weights (`names`, `resolve`, `combined` for shipped sets joined by `+`, `configure`, `read_weights` for a dev weights file, `needs` and `refuse_missing`), `no_cosine_rule`, the combined score (`combine`) and the order (`order`) |
| `shortlist.py` | the shortlist (`rows`: each molecule's first 100 by the ranker's score, library off) and the centring weights (`centring_weights`, `probabilities`) of the two centrings (`CENTRINGS`: `probability`, `equal`) |
| `scorers.py` | one function per scorer: `formula_fit`, `ranker_cosine` (with `fill_missing_cosines`), `glacier_cosine`, `fragments` (frag and loss), `analogues` (ana) |
| `fit.py` | the offline fit (scipy): the `formula-only` set's `a` and `λ` (`--fit formula-only`), the `ranker` set's `a`, `λ` and `b` with their variants (`--fit ranker`), the cross-fitting folds, the per-molecule weights of the dev readings; on the evaluation datasets (`--population evaluation`), the `ranker` set cross-fitted by the evaluation build's folds, and the evidence weights of the two fragment sets on the shipped `ranker` set (`--fit fragments`): each set's weights together, inside each answer's same-formula, same-class candidates among the ranker's first 100 (where the class and formula terms cancel), on the natural-product development datasets; with `--glacier-runs`, f, l and an of the analogue set around GLACIER's term (the design's section 7a, "refit"; no weights.py), and `--refit-set` writes weights.py's `ranker-glacier-fragments-analogues` from that fit's record. GLACIER's weight is fitted by `pipeline/results/simulated_feature/scripts/glacier_feature.py` |
| `recall.py` | the readings on the legacy dev sets (kept as a record), the only module that opens their answer files: the hide files, the stage once per reading, the tables |
| `contrastive.py` | the ranker's cosine: `Ranker` (the checkpoint read by path, weights-only; spectra and structures embedded), `cosines` (every candidate's adduct-weighted cosine, each distinct key once), `ADDUCT_WEIGHTS` (the archive's table), `install` (the checkpoint copied to `build/isomer_rank/ranker/`) |
| `model.py` | the ranker's encoders for inference, copied from the archive's `ranker/model.py` and `ranker/backbone.py` (no training code) |
| `dreams_layers.py` | the DreaMS layers, copied from the archive's `ranker/dreams_layers.py` (vendored there verbatim from DreaMS, MIT; the notice kept) |
| `featurise.py` | the spectrum featuriser, copied from the archive's `ranker/data.py`: the top 100 peaks, the precursor pseudo-peak, the adduct, instrument and energy tokens |
| `fingerprint.py` | the structure features, copied from the archive's `ranker/structures.py`: Morgan counts, radius 2, 4,096 bits, chirality off, log1p densified; the worker pool. The only run-time importer of RDKit |
| `cosine_cache.py` | the dev cache: every dev candidate's cosine per query spectrum, computed once (`Cache.combine` re-weights it by adduct without embedding again); of a legacy dev set (`--tier 1` or `2`: the legacy dev sets' own numbers) or of any candidate list (`--candidates --spectra --out`: the evaluation datasets') |
| `simulated.py` | GLACIER's term: the archive's comparison (`peaks_of`, `cosine`, `comparable`, `candidate_cosine`, copied), the query spectra it compares (`query_spectra`), the stores (`store_lookup`, `STORES`: this box's; `default_stores`, `default_cache`), GLACIER run on the rest (`simulate_missing`, pipeline/glacier) and appended to the cache (`append_to_store`), and the cosines (`cosines`, a fork pool) |
| `fragments.py` | the fragment and loss terms' machinery: the archive's frag2 (`legacy-pipeline/predict/scorers/frag2.py`) ported without its features, held to it value for value by `pipeline/tests/test_fragments.py`: a structure's bond-cut fragments by kind, a spectrum's peaks and weights, which candidate explains which peak (`explain`), the diagnostic losses observed (`loss_strengths`) and the losses a structure can make (`can_lose`); RDKit |
| `analogue.py` | the analogue term's machinery: the archive's analogue search (`legacy-pipeline/predict/scorers/analogue.py`) ported without its features, held to it bit for bit by `pipeline/tests/test_analogue.py`: an index over the reference file's spectra, the shift-aware search (modified cosine and entropy similarity, numba), a molecule's analogues with its own spectra hidden in dev readings (`read_hide`), and the library molecules' fingerprints (`build_structures`, once, into `build/isomer_rank/analogue/structures.parquet`); RDKit |
| `embedding_term.py` | the embedding-analogue term over the shortlist (the set `ranker-glacier-fragments-analogues-embedding`): the search of the embeddings file with the query vectors of the ranker's cosine, a molecule's own reference spectra hidden in dev readings, and the softmax-weighted Tanimoto to the nearest library molecules as a ratio against its formula's shortlisted isomers |
| `analogue_term.py` | the analogue term over the shortlist, centred with the given weights: `ana`, the candidate's closest relative among the analogues (entropy similarity³ × Tanimoto) as a ratio against its formula's likely isomers; `table`, the same term of a dev reading for the fit; the term's other forms a set can name (`analogue_form`, `check_form`: the substructure relation, top-N pooling, the polarities' mean) |
| `fragment_term.py` | the fragment and loss terms over the shortlist, centred with the given weights: `frag`, a likelihood ratio of the peaks given the candidate against given its formula's likely isomers, and `loss`, the observed losses it can account for against those isomers; `table`, the same terms of a dev reading for the fit |

The `formula-only` set's run-time modules (`cosine`, `reference`'s reader, `score`, `shortlist`, `scorers`, `combiner`,
`weights`, `stage`) need numpy, pyarrow and numba only; a test runs the whole submission with that set and RDKit, scipy
and torch blocked. The ranker's cosine adds torch and RDKit, and GLACIER's term RDKit and scipy (a test runs the set
`ranker-glacier` with RDKit importable only from `fingerprint.py` and `pipeline/glacier`, and scipy only from
`pipeline/glacier`); the fragment and analogue terms of the default set add RDKit in `fragments.py` and `analogue.py`.

## Run it

```sh
.venv/bin/python -I pipeline/isomer_rank/reference.py --key-check 0           # once: build/isomer_rank/reference/ (4 min on 28 processes)
.venv/bin/python -I pipeline/isomer_rank/contrastive.py install               # once: the ranker's checkpoint to build/isomer_rank/ranker/
.venv/bin/python -I pipeline/glacier/bulk.py install                           # once: GLACIER's checkpoint to build/glacier/
.venv/bin/python -I pipeline/isomer_rank/stage.py --candidates <run>/formula_to_isomer --spectra <run>/spectra --out <dir> \
    [--weights NAME | --weights F.parquet] [--no-library] [--hide F] [--cosines D] \
    [--simulations D ...] [--glacier F] [--simulation-cache D | --no-simulation-cache]
.venv/bin/python -I pipeline/isomer_rank/fit.py --fit formula-only              # a and λ, the folds, weight_sets/ (65 s)
.venv/bin/python -I pipeline/isomer_rank/cosine_cache.py --tier 1             # legacy dev set 1: every candidate's cosines (7 min; set 2 17 min)
.venv/bin/python -I pipeline/isomer_rank/cosine_cache.py --tier 2
.venv/bin/python -I pipeline/isomer_rank/fit.py --fit ranker --default ranker   # a, λ, b and the variants, weight_sets/ranker.json (it drops the
                                                                              # sets fitted on the old one; --default names the default to write)
.venv/bin/python -I pipeline/isomer_rank/fit.py --refit-set                   # ranker-glacier-fragments-analogues from fit_evidence_with_glacier.json
.venv/bin/python -I pipeline/submission.py --spectra data/competition/test.parquet --out build/submission [--weights NAME]
```

Stage options: `--candidates` (the isomer stage's directory), `--spectra` (the spectra step's directory, or the cleaned
file it names), `--out`, `--weights` (a set's name, default `weights.DEFAULT`, or a dev weights file), `--ranker` (the
ranker's checkpoint, default the one the `ranker` set names: `build/isomer_rank/ranker/<ranker_file>`, `final30.pt`
when it names none; for a set of several checkpoints, the default set among them, the directory that holds them,
default `build/isomer_rank/ranker/`, and a path that is not a directory is refused), `--reference` (default `build/isomer_rank/reference`) or `--no-library`, `--hide`, `--cosines`
(dev readings: the ranker's cosines read from a cache in place of computing), `--q` (default 1/3), `--keep` (default
100), `--cutoff` (default 0.7), `--threads` and `--processes` (torch threads and fingerprint processes, default this
process's CPUs), `--glacier`, `--simulations` and the cache options (GLACIER's term), `--structures`,
`--analogue-reference` and `--analogue-hide` (the analogue term), `--annotated-first` (the limit of q = 0, above), `--centring` (dev readings: the centring the run must
use; a set fitted with another is refused), `--pooling` (dev readings: pool the ranker's cosine another way than the set's,
every weight held). `pipeline/run.py` and `pipeline/submission.py` take
`--weights`, `--ranker`, `--q` and `--annotated-first` too, and pass their `--processes` on as both. `pipeline/run.py` runs it as the fourth stage
with the reference file. The readings on the evaluation datasets run it through
`pipeline/results/evaluation/scripts/pipeline_readings.py`, with each dataset's hide files.

## The reference file (`build/isomer_rank/reference/`)

Built once from the cleaned reference table, `build/clean/combined.parquet`: every row, under its own adduct, its
peaks exactly as the table holds them, sorted by key, then adduct, then observation key. Its record is copied to
[`results/isomer_rank/reference_record.json`](../results/isomer_rank/reference_record.json).

- **The key.** The table's `molecule_key` equals `pipeline.formula_to_isomer.structures.competition_key` (the isomer
  index's own function) on every one of the table's 278,299 distinct SMILES (215 s on 28 processes): the file is
  filed under the table's column. The build refuses a table where any checked key differs.
- **What it holds**: 2,235,970 spectra of 274,785 keys in 518,111 (key, adduct) groups (median 4 spectra a group, at
  most 569), 112,461,851 peaks; none unsorted, none empty. 1.77 GiB (m/z and intensities as float64). Built in 232 s.

| file | contents |
|---|---|
| `keys.npy` | the distinct keys, sorted (`S14`) |
| `group_codes.npy`, `group_starts.npy` | one per (key, adduct): key position × number of adducts + adduct position, sorted (`int64`); the group's first spectrum, and the count last |
| `spectrum_key.npy`, `spectrum_adduct.npy` | per spectrum: its key's and its adduct's position (`int32`, `int16`); the adducts are listed in `record.json` |
| `spectrum_observation_key.npy` | per spectrum: the table's `observation_key` (`S20`), what a hide file names |
| `spectrum_precursor_mz.npy`, `spectrum_peak_starts.npy` | per spectrum: the precursor; its first peak and the count last |
| `peak_mz.npy`, `peak_intensity.npy` | the peaks (`float64`), m/z ascending within a spectrum |
| `record.json` | written last: the source table (path, size, SHA-256), the key check, the counts by adduct, each file's SHA-256, the times |

Opening it memory-maps the arrays: 0.03-0.04 s in the stage's records. No RDKit.

## The input (contract `candidates/v1`)

The isomer stage's directory ([formula_to_isomer/README.md](../formula_to_isomer/README.md#the-output-contract-candidatesv1)),
and the spectra file the chain read; every molecule of the candidates must have a row in it.

## The output (contract `ranked/v4`)

`ranked/v4` (14 November 2026) has `ranked/v3`'s columns; its record names the set of weights (`config.weights_set`) and
the scorers it computed (`config.configuration`) where `ranked/v3` named a tier. `ranked/v3` (13 November 2026) is
`ranked/v1` with three more columns: `fragment`, `analogue` and `simulated` (GLACIER's term). The two `ranked/v2` of 13
November 2026 each had a part of them (the evidence terms on one branch, GLACIER's term on the other); `read_ranked`
reads every earlier contract, the missing columns null.

Under `--out`:

| file | contents |
|---|---|
| `ranked.parquet` | one row per molecule and kept candidate (the first `--keep`, default 100), in `molecule_id` order, then `rank`: `molecule_id`, `rank` (`int32`, from 1), `key`, `smiles`, `formula_key` (`uint64`), `formula_rank`, `score`, its terms `prior`, `formula`, `spectral` (`b` × the ranker's cosine; null for a set without it and for a molecule without a cosine), `fragment` (`f` × frag + `l` × loss, 0 beyond the shortlist; null for a set without them) and `analogue` (`an` × ana, 0 beyond the shortlist; null for a set without it), `library_cosine` (null without a visible reference under one of the query spectra's adducts), `library_spectra` (the query spectra it was read over), `promoted` (placed first by the library rule), `source` (`"index"`: a later candidate source is a new value), `simulated` (`c` × GLACIER's cosine for the shortlisted rows; null elsewhere and for a set without it; `score` holds it). `key` is unique within a molecule: the stage keeps the first of a repeated key and counts the repeats |
| `molecules.parquet` | one row per molecule of the isomer stage's `molecules.parquet`, in its order: `molecule_id`, `isomer_status` (that stage's), `status` (`ranked`, or `fallback`: no candidate), `n_spectra` (query spectra with a known adduct), `n_candidates`, `n_with_reference` (with a library cosine), `n_promoted`, `n_guesses` (up to 25, or the one fallback guess) |
| `record.json` | written last: the set of weights, its scorers and the centring of its fragment and analogue terms (`config.configuration`; a record without it is of the probability centring), q, the cut-off, the order, the weights and their provenance (or the weights file), the spectral term (the checkpoint's SHA-256 and configuration, the adduct weights, the combine rule, its counts and seconds, or the cosine cache read), the class flags, the spectra file and its SHA-256 (and whether it was checked against the chain's), the candidates' commit and index, the reference's record and file hashes, the hide file or "none", the counts (statuses, candidates, duplicates dropped, spectra left out or sorted, library pairs and cosines, promoted), the seconds of each component, the git commit |

## The fit (`fit.py`; [`results/isomer_rank/fit.json`](../results/isomer_rank/fit.json))

`a` and `λ` by conditional logistic regression: the log-probability of the answer under a softmax over each molecule's
candidates, the class term (`score.class_term` at q) a fixed offset, an L2 penalty of 1e-4, each molecule weighted so
that the answers' PubMed strata (0, 1-9, 10-99, 100+) have the shares of COCONUT's structures without a library spectrum
(`coconut_no_library` of [`documentation_mix.json`](../results/isomer_rank/documentation_mix.json)). The fit still
reads the legacy dev tiers: legacy tier 2 (public-library molecules) and legacy tier 1's GNPS uploads that a database
lists, those whose answer is among their candidates. On the cut by share's lists that is 3,967 molecules (3,065 and
902; 3,772 on lists cut at 20). The 188 molecules of the Enveda and TIMS Bench sets and the GNPS uploads in no database
take no part; legacy dev set 1 is read without its held-out slice.

| q | a | λ | a over 5 cross-fitting folds | λ over the folds |
|---|---:|---:|---|---|
| 0.15 | 3.716 | 0.0711 | 3.579 to 3.934 (sd 0.141) | 0.0665 to 0.0742 |
| **1/3 (shipped)** | **3.891** | **0.0999** | 3.781 to 4.098 (sd 0.130) | 0.0955 to 0.1027 |
| 0.50 | 4.113 | 0.1294 | 4.013 to 4.319 (sd 0.127) | 0.1252 to 0.1323 |

On lists cut at 20 (until 12 November 2026) the shipped fit was a = 3.645, λ = 0.0930. The `ranker` set's fit on the new
lists (`fit_tier1.json`): a = 2.429, λ = 0.0180, b = 24.48 (a 2.139 to 2.723 over the folds, b 24.23 to 24.86). That fit
read `final30`'s cosines; the `ranker` set shipped now is `sim67`'s fit (`fit_tier1_sim67.json`): a = 2.0887, λ =
0.0143, b = 24.8251.

The design note's fits on one legacy dev set each were a = 4.43 (its tier 2, the public libraries) and 2.00 (its tier
1); fitted on both, `a` sits between and moves ±0.3 between folds; λ hardly moves.

*The two sections that follow are dated measurements (10 and 11 November 2026) and keep their text. They name the sets
of weights by their old tier numbers ([the table](#the-sets-of-weights)); "tier 1, test-like", "tier 1, GNPS uploads"
and "tier 2" in their tables are the legacy dev sets
([the section at the end of this page](#the-legacy-dev-tiers)).*

## Measured, tier 0 (10 November 2026)

**On the dev sets** ([`results/isomer_rank/recall.md`](../results/isomer_rank/recall.md), from `recall_t{1,2}.json`):
MRR@25 [95 % interval] over every molecule of the set; hit@1 in brackets after it.

| set | molecules | 1. library off | 2. no public spectrum | 3. with public spectra: molecules read | MRR@25 |
|---|---:|---:|---:|---:|---:|
| **tier 1, test-like** | 188 | 0.749 [0.697, 0.801] (63.8 %) | 0.635 [0.583, 0.687] (46.3 %) | 188 | 0.847 [0.805, 0.885] (77.7 %) |
| tier 1, GNPS uploads in a database | 948 | 0.407 [0.381, 0.435] | 0.386 [0.358, 0.413] | 818 | 0.767 [0.737, 0.793] |
| **tier 1, all** | 2,146 | 0.246 [0.229, 0.261] | 0.226 [0.210, 0.241] | 1,011 | 0.778 [0.753, 0.801] |
| **tier 2, all** | 3,172 | 0.415 [0.400, 0.430] | 0.390 [0.377, 0.404] | 3,148 | 0.798 [0.785, 0.810] |

- **Library off** reproduces the design note's spectrum-blind baseline (0.737 at q = 0.30 with tier-2 weights; 0.749
  here at q = 1/3 with weights fitted on both tiers).
- **The library rule costs more than its bar where no public spectrum exists.** On the test-like slice it takes 0.114
  [0.082, 0.146] off the spectrum-blind reading; 59 of the 188 molecules have a wrong candidate at 0.7 or more, and it
  heads their list. The design's bar B allowed 0.05. On tier 2 the cost is 0.025 [0.021, 0.029], on the GNPS uploads in
  a database 0.021.
- **With public spectra the rule falls short of its bar too.** On the test-like slice 133 of 188 answers are promoted,
  and 24 molecules are headed by a wrong promotion (13 of them with the answer promoted below it): MRR 0.847 and first
  for 77.7 %, against bar A's 0.90 and 85 %.
- **Why the bars are missed: not the port, not the hiding**
  ([`library_diagnosis.json`](../results/isomer_rank/library_diagnosis.json); details in
  [results/isomer_rank](../results/isomer_rank/README.md)). Hiding as the legacy conditions did reads the test-like
  slice exactly as the per-molecule hiding does (0.635 and 0.847); the 59 wrong first places are, but for one, isomers of
  the answer's own formula with public reference spectra, none of them another dev molecule. Bar A was set from the
  legacy anchor that orders every hit by its best cosine: on these candidates it reads 0.925 and 88.3 %, against the
  design rule's 0.847 (mean cosine at 0.7). Bar B's 0.047 was a cost against a weaker legacy order; here the 59
  affected molecules fall from 0.700 to 0.336. The per-molecule hiding is the honest stand-in for the test.
- **Re-weighted to COCONUT's documentation mix** the spectrum-blind reading is 0.174 on tier 2 and 0.248 on the GNPS
  uploads in COCONUT or a biological source (A), and the PubChem-only GNPS uploads (B) read 0.006 (0.005 re-weighted):
  the class prior does not lift an undocumented PubChem-only answer without a spectral term.
- **q** moves the test-like slice from 0.740 (0.15) to 0.749 (1/3) to 0.750 (0.50), library off.

**Run times**, on the box's 32 threads shared with other jobs (a load of 5 to 12 when these were measured; the same
runs read 3 to 8 s earlier the same day on a quieter box). The stage, five readings per tier (`recall_t{1,2}.json`):
tier 1 13.2-16.2 s a run (9.2 M candidates; 462,428 cosines in 0.21 s for `hide_answer`), tier 2 24.1-45.0 s (17.4 M
candidates; 1.74 M cosines in 0.26 s); most of it is reading the candidates and sorting them. The whole submission on
the public test file (400 molecules, 4.18 M candidates; [`dry_run.json`](../results/isomer_rank/dry_run.json)): 11.4 s,
of which the spectra step 0.3 s and this stage 4.9 s; from `code.zip` with RDKit, scipy and torch blocked and numba
compiling afresh 14.8 s (this stage 6.6 s), the same `submission.csv` byte for byte. Every guess of that submission and
of the ten dev outputs parses in RDKit, its competition key equals the stored key, and no key repeats within a molecule
(110,639 distinct SMILES; [`guesses_check.json`](../results/isomer_rank/guesses_check.json)).

## Tier 1 (built 11 November 2026; not the default)

**The score**: `score = prior + a · formula_llr + b · cosine`, the cosine raw. Per candidate, the cosine is the
adduct-weighted mean, over the molecule's query spectra with peaks (all of them when none has a peak), of the cosine
between the spectrum's embedding and the candidate's under the archived contrastive ranker `final30`; the adduct weights
are the archive's table (`contrastive.ADDUCT_WEIGHTS`: [M+H]+ and [M−H]− 1.0, [M+NH4]+ 0.4, the formate adduct and
[M−2H2O+H]+ 0.3, the other five 0.2, 1.0 for an adduct outside it; `legacy-pipeline/predict/merge_params.json`). Each
distinct competition key is fingerprinted and embedded once, however many molecules hold it. The library rule is
tier 0's, unchanged.

**What tier 1 does not read, and what it does without a cosine** (none of it happens on the dev sets or the public test
file; the tests run each case). A spectrum without a usable precursor (missing, not finite or not positive), which the
formula stage also leaves out, is not read by tier 1 (`no_usable_precursor` in the record's `spectra_counts`); the
archive would have embedded it to NaN and lost every cosine of its molecule. A spectrum whose embedding is not finite
is left out of its molecule's mean and counted (`spectra_without_a_finite_embedding`); a run in which no spectrum's
embedding is finite, or no candidate of a molecule with spectra gets a finite cosine, raises, so that a broken
checkpoint never hides behind tier 0's order. A candidate without a fingerprint (a SMILES RDKit cannot parse) takes its
molecule's lowest cosine; a molecule with no cosine for any candidate is scored as tier 0 (tier 0's shipped a and λ, a
null spectral term) and counted (`molecules_scored_as_tier_0`). An adduct outside the vocabulary or a null one leaves
the spectrum out, as in tier 0; a missing or NaN energy and an unknown instrument string read as `unknown`.

**The port.** `model.py`, `dreams_layers.py`, `featurise.py` and `fingerprint.py` are the archive's inference code
(`ranker/model.py`, `ranker/backbone.py`, `ranker/dreams_layers.py`, `ranker/data.py`, `ranker/structures.py`), the
training code left out; `contrastive.py` is the archive's run-time path (`predict/ranker.py`, `predict/merge.py`'s
`molecule_query` and `combine`). The checkpoint is copied, never linked, to `build/isomer_rank/ranker/final30.pt`
(`contrastive.py install`; 424,530,971 bytes, SHA-256 `00120a54…21b1`, equal to the archive's
`build/ranker/checkpoints/final30/best.pt` and to its `final/best.pt`) and read with `torch.load(weights_only=True)` and
`load_state_dict(strict=True)`; the structure encoder's digest is `b438d063…b226`, the one the archive's precomputed
tier-A embeddings record. No slimmer weights-only file is written: the file is its float32 tensors (424,525,012 bytes)
and a few kilobytes of configuration, so a smaller file would need another precision. Tests hold the port to the archive:
on synthetic spectra (top-100 cut, unknown adduct, merged, unknown, empty and above-150 eV energies) and 13 SMILES the
spectrum and structure embeddings and the per-pair cosines are equal bit for bit, and the weighted mean within 2e-7
(below). Against the archive's precomputed float16 file of the same structures, 0.33 % of the values differ by one
float16 step (at most 6.1e-5), the file having been computed on another machine (measured in a scratch check on 3,000
tier-A structures; not kept as a record).

**Three things checked to be exactly the archive's** (`results/isomer_rank/structure_form.json`, the tests):

- *The structure's form.* Training's positives were fingerprinted from the cleaned table's `normalized_smiles` (the
  first row's per key; stereo removed), its hard negatives and the archive's predictions from the legacy pool's
  `smiles`. The isomer index stores the pool's SMILES (isotope labels stripped from 122,573 rows; one entry kept per
  competition key within a formula), and the fingerprint has chirality off, so stereo marks change nothing. Measured on
  every library key among the dev candidates and on 20,000 other candidates a tier: the index's fingerprint is the
  pool's for 99.7 % of the others (19,300 of 19,353 and 19,278 of 19,321 with a pool row of the key: isotope labels and
  merged tautomers), and the training positives' for 99.1 % and 98.5 % of the library keys (36,649 of 36,988; 57,703 of
  58,573): the rest are tautomers drawn otherwise by a library (imidic acids, hydroxypyrimidines). Where they differ the
  training positives' form raises the cosine by a mean +0.012 to +0.024 for the answers and +0.023 to +0.029 for the
  other candidates alike (positive for 55 to 67 %): a drawing style the model associates with positives, not the
  molecule. **The stage fingerprints the index's SMILES**, which is the form of every hard negative and of the archive's
  own predictions; fingerprinting the library's drawing for the library's molecules would act as a library-membership
  flag for about 1 % of their keys. This is a choice against the letter of the brief, stated for the user to overrule.
- *The spectrum's form and tokens.* The archive's Kaggle path (`predict/run.py` `load_views`) cleaned the raw test file
  once with `clean.peaks`, normalised the adduct, and fed the file's own `instrument_type` and `collision_energy_ev`
  (unknown when a column is absent). Here the spectra step cleans once and keeps every other column, and the stage reads
  `instrument_type` and `collision_energy_ev` from that file when it has them: no extension of `spectra/v1` was needed
  (the competition's file and the dev query files carry both). `final30` has no instrument table
  (`use_instrument_token` false), so only the adduct and energy tokens reach the model. A test runs a raw file through
  the archive's loader and through this pipeline's spectra step and reader: the embeddings are equal bit for bit.
- *The arithmetic.* On a CPU the archive's autocast is off: everything float32. Structure embeddings are rounded through
  float16, as the archive's precomputed file and its on-the-fly tier B were. The archive combined the spectra with a BLAS
  product `w @ cos`; here `weighted_mean` adds the spectra in order, so that the stage and the dev cache agree to the
  bit whatever the matrix layout; the two differ by at most one float32 step (a test bounds it at 2e-7).

**The fit** (`fit.py --tier 1`; [`results/isomer_rank/fit_tier1.json`](../results/isomer_rank/fit_tier1.json)): as tier
0's (the same 3,772 molecules, weighting, penalty and five folds), with the cosine as a third column. At q = 1/3: **a =
1.592, λ = 0.0119, b = 24.43**; over the folds a 1.350 to 1.942 (sd 0.222), λ 0.0086 to 0.0153, b 24.23 to 24.71 (sd
0.20). 1/b = 0.041, the archive's fitted softmax temperature over the same cosines was 0.040 (legacy:
`results/merge/README.md`, "The fits"). With the cosine in, the
fit gives the literature counts almost nothing (λ from 0.093 to 0.012) and the formula half its weight (a from 3.64 to
1.59). The variants read below, each with its own fit and folds: q = 0.15 (b 25.04) and 0.50 (b 24.35); the plain mean
(b 24.93); the adduct weights re-fitted with a, λ and b ([M+H]+ held at 1: [M−H]− 0.71, the formate adduct 0.54,
[M+NH4]+ 0.35, [M−H2O+H]+ 0.35, [M+K]+ 0.12, [M+Cl]− 0.10, [M+Na]+, [M−2H2O+H]+ and [M−H2O−H]− at the floor 0.001; b
23.95); the blind cosine (b 2.97). weights.py ships these as `TIER1` with the checkpoint's SHA-256; the stage refuses
another checkpoint.

**Another checkpoint** (12 November 2026). `TIER1` may name its checkpoint's file in `build/isomer_rank/ranker/`
(`ranker_file`); the stage, `run.py`, `submission.py`, the cosine cache, `kaggle_upload.py ranker` and the notebook
then use that file by default, and `final30.pt` when `TIER1` names none. A checkpoint is shipped in four steps, the
first three offline:

```
.venv/bin/python -I pipeline/isomer_rank/contrastive.py install --source CKPT --name sim50.pt     # a copy and sim50.record.json
.venv/bin/python -I pipeline/isomer_rank/cosine_cache.py --tier 1 --ranker build/isomer_rank/ranker/sim50.pt --name sim50
.venv/bin/python -I pipeline/isomer_rank/cosine_cache.py --tier 2 --ranker build/isomer_rank/ranker/sim50.pt --name sim50
.venv/bin/python -I pipeline/isomer_rank/fit.py --tier 1 --cache-name sim50     # fit_tier1_sim50.json; TIER1 names sim50.pt
```

The named caches are `cosines_<name>/` beside final30's `cosines/`, and the dev weights `weights_t1_<variant>_<name>.parquet`.
With a per-molecule weights file (`--weights`, the dev readings) the stage does not require the shipped weights'
checkpoint: those readings bring their own checkpoint's cosines. The checkpoint shipped since 12 November 2026 is
`sim50.pt`, trained with simulated spectra ([results/simulated_finetune](../results/simulated_finetune/README.md)).
(*14 November 2026:* `sim50.pt` was shipped for a few hours of 12 November; `sim67.pt` replaced it the same day and is
the one shipped now. The commands above name `sim50`, the first one shipped this way; the fit's command is now
`fit.py --fit ranker --cache-name NAME --default ranker`, which writes the `ranker` set and drops the sets fitted on the
old one, `ranker-glacier` among them, until they are fitted again.)

**The dev cache** (`cosine_cache.py`, `build/isomer_rank/dev/tier{1,2}/cosines/`): every candidate row's cosine per
query spectrum, 24.1 M and 106.6 M of them (float32), each row's tier-1 cosine, its blind cosine and the spectra's
embeddings; 396 s for tier 1 (7.56 M distinct keys, 5,238 spectra) and 1,083 s for tier 2 (12.82 M, 19,614) on 16
threads and 12 fingerprint processes. Combining its pairs with the archive's weights gives the stage's cosines exactly
(its record checks it), and the stage run with `--cosines` writes what it writes computing them (a test).

**Measured** ([`results/isomer_rank/tier1.md`](../results/isomer_rank/tier1.md) from `tier1_readings.json`; the stage's
own three runs in [`recall.md`](../results/isomer_rank/recall.md)): MRR@25, tier 0 → tier 1, the difference paired by
molecule [95 % interval], each molecule with weights cross-fitted without its fold.

| set | library off | no public spectrum | with public spectra |
|---|---|---|---|
| **tier 1, test-like** (188) | 0.749 → 0.572, −0.177 [−0.244, −0.109] | 0.635 → 0.504, −0.131 [−0.188, −0.074] | 0.847 → 0.811, −0.037 [−0.072, −0.002] |
| GNPS uploads in a database (948; 818 read with public spectra) | 0.407 → 0.491, +0.084 [+0.055, +0.114] | 0.386 → 0.467, +0.081 [+0.053, +0.107] | 0.767 → 0.743, −0.025 [−0.042, −0.007] |
| … A: in COCONUT or a biological source (706; 654) | 0.545 → 0.594, +0.049 [+0.014, +0.085] | 0.516 → 0.564, +0.048 [+0.015, +0.081] | 0.790 → 0.754, −0.036 [−0.058, −0.014] |
| … B: in PubChem only (242; 164) | 0.006 → 0.192, +0.185 [+0.149, +0.224] | 0.006 → 0.183, +0.177 [+0.142, +0.211] | 0.677 → 0.698, +0.020 [+0.009, +0.036] |
| **tier 1, all** (2,146; 1,011) | 0.246 → 0.267, +0.021 [+0.008, +0.036] | 0.226 → 0.250, +0.024 [+0.012, +0.037] | 0.778 → 0.752, −0.027 [−0.043, −0.011] |
| **tier 2, all** (3,172; 3,148) | 0.415 → 0.551, +0.136 [+0.120, +0.152] | 0.390 → 0.512, +0.122 [+0.107, +0.137] | 0.798 → 0.812, +0.014 [+0.008, +0.021] |

- **The bars of section 8.** C holds: on answers with fewer than 10 PubMed records tier 2 reads 0.244 → 0.563, +0.319
  [+0.297, +0.342], and the annotated GNPS uploads 0.366 → 0.694, +0.328 [+0.256, +0.396]. **D does not hold**: the
  test-like slice reads −0.177 [−0.246, −0.112] (the bars' own resampling; the table's is [−0.244, −0.109]), its bar a
  lower end above −0.03. E holds: the PubChem-only GNPS answers
  read 0.192 [0.154, 0.232] (bar 0.10), and the annotated ones read +0.025 [+0.016, +0.033] *higher* at q = 1/3 than at
  0.15, so there is no cost to be within 0.02 of (taken literally, a difference within ±0.02, the +0.025 is outside it).
  F holds: one score beats formula order by +0.096 [+0.061, +0.135] on the test-like slice, +0.200 on tier 2. G holds:
  19.3 min projected (below).
- **The blind control keeps none of C's gain.** The cosine to the tier's mean query embedding with tier 1's weights
  reads −0.145 and −0.170 against tier 0 on C's two sets; fitted for itself (b = 2.97) −0.043 and −0.026: the gain is a
  reading of the spectrum. The share surviving is negative both ways (−0.46 and −0.52; −0.14 and −0.08).
- **Why D fails.** Fitted to COCONUT's documentation mix, the score trades the literature counts for the cosine, and the
  test-like slice's answers are documented (125 of its 185 found answers have 100 or more PubMed records: 0.883 → 0.613
  on those, while its 6 without a record go 0.250 → 0.764). The blind control fitted for itself, which keeps λ at
  0.084, reads 0.672 there. Nothing was re-tuned to move this.
- **By documentation**: re-weighted to COCONUT's mix tier 2 reads 0.174 → 0.578 and the annotated GNPS uploads 0.248 →
  0.624, library off. **By ion mode** on tier 2: positive only 0.410 → 0.530, negative only 0.373 → 0.504, both 0.430
  → 0.581. **Without an [M+H]+ or [M−H]− spectrum** tier 1 loses: tier 2's 180 such molecules 0.378 → 0.392, the
  test-like slice's 13 0.949 → 0.451.
- **q, b and the adduct weights** (library off, paired): q 0.15 / 1/3 / 0.50 reads 0.499 / 0.572 / 0.629 on the
  test-like slice and 0.526 / 0.551 / 0.565 on tier 2. b halved: +0.034 on the test-like slice, +0.012 on tier 2, −0.128
  on the PubChem-only GNPS uploads; doubled: −0.031, −0.027, +0.057. A plain mean costs 0.015 on tier 2 [0.010, 0.019];
  the re-fitted weights read −0.002 [−0.005, +0.001] there and −0.003 [−0.015, +0.009] on the test-like slice: the
  archive's table is as good as a fit on these sets.
- **The answer within its own formula**, by the cosine alone: first for 21.6 % of tier 2 (MRR 0.342, median rank 6)
  and 15.7 % of the test-like slice (0.296), among every known isomer; among the formula's annotated candidates only,
  MRR 0.593 on tier 2 and 0.672 on the annotated GNPS uploads, the archive's 0.59 and 0.65 (legacy:
  `results/rankers/frag3/report_top300_dev.json`). The blind cosine reads 0.036 on tier 2.
- **The library rule's variants** under tier 1's order (a side reading, nothing changed): with public spectra the best
  spectrum's cosine at 0.7 in place of the mean reads +0.102 [+0.065, +0.142] on the test-like slice, +0.025 on the GNPS
  uploads in a database and +0.008 on tier 2; without a public spectrum it costs 0.050 on the test-like slice and 0.082
  on tier 2. A cut-off of 0.8 on the mean gains without a public spectrum (+0.016 tier 2, +0.044 test-like) and loses
  with one (−0.035, −0.065); 0.6 the reverse. No variant leads under both conditions on the fit sets. The shipped rule
  stays mean ≥ 0.7; the choice is the user's.

**Time** ([`timing_tier1.json`](../results/isomer_rank/timing_tier1.json); bar G): on 4 CPUs of this box (4 torch threads,
4 fingerprint processes, pinned; the box shared, load 18 to 28), the test-like slice's 872 spectra took 98.9 s (0.113 s
each) and its 1,067,117 candidates (1,020,093 distinct keys) 112.8 s more (0.113 ms a key; the fingerprints overlap the
encoder and waited 2 s). Projected to 400 molecules, 1,500 spectra and 2.27 M candidates: 6.9 min here; at Kaggle's
speed, from the archive's own runs of the same arithmetic on Kaggle's 4 CPUs (0.16 to 0.20 s a spectrum, 0.36 to 0.39
ms a row; legacy: `results/kaggle/README.md`, v4, v6, v8), 16.9 to 19.3 min, 20.9 with the other stages: under the
bar's 30. Kaggle's CPUs ran this arithmetic 3.2 to 3.5 times slower than this box's. **The bar's projection understates
the public test file**: the bar scales the test-like slice (5,676 candidates a molecule), but the public file's 400
molecules hand on 4,175,112 candidates, 3,651,861 distinct keys ([`dry_run_tier1.json`](../results/isomer_rank/dry_run_tier1.json)),
1.7 times the projection's 2.17 M distinct keys. At the same Kaggle rates its 1,213 spectra and keys take 25.0 to 28.1
min, and with 1,500 spectra and the other stages 27.4 to 30.7 min (computed from those two records): G holds by its
letter, with a thin margin on a file like the public one. The notebook's limit is 9 hours.

**Not the default.** The brief's rule: tier 1 ships only if C and D hold and less than half of C's gain survives the
blind control. D fails, so `weights.TIER` stays 0 and tier 1 runs with `--tier 1` (the stage, `pipeline/run.py`,
`pipeline/submission.py`, the notebook's `TIER`).

## Where it differs from the design note

- **The reference file is 1.77 GiB**, not about 1.3 GB: m/z and intensities are kept as float64, the table's own
  numbers, and every adduct of the table is kept (a query reads only its own adduct's rows).
- **The key** is the table's `molecule_key`, after checking it against the competition key on every distinct SMILES.
- **The query spectra are cleaned by the pipeline's first step** ([`pipeline/spectra`](../spectra/README.md)), not here,
  so that the formula stages read the same cleaned spectra as the library search.
- **The cosine is exact for every pair.** The archive's fast path scored 0 the reference rows whose binned upper bound
  was below 0.05; ties among equal products are taken in a stable order (the archive's quicksort order may differ on
  exact ties). The library score is the plain mean over spectra the note's section 3 gives, not adduct-weighted (that
  weighting belongs to the ranker's contrastive cosine).
- **The dev hiding is per molecule.** "No public spectrum" hides the answer's own spectra from its own molecule, "with
  public spectra" its own query spectra and their twins; the legacy conditions hid every dev molecule's spectra from
  every query at once, so here another dev molecule's spectra stay visible as references of their own key. Reading 3
  is read over the molecules with a reference of the answer left under any adduct (the legacy convention); the
  subset with one under a query spectrum's adduct is read too.
- **The fit** pools legacy dev set 2 and the GNPS uploads in a database (the note's measurement fitted one set and read
  the other); the sets that take part are read with weights cross-fitted without their fold.
- **Two columns beyond the note's contract**: `library_spectra` in `ranked.parquet` and `n_spectra` in
  `molecules.parquet`.
- **Not done here from section 8**: step 5 (the boosted ranker, bar H). Steps 3 and 4 are the ranker's cosine (above),
  done inside `pipeline/` with the copied code rather than from a checkout of `c7c1be7` (section 5's route 1): the user
  had approved the copy (decision 6). The cut-off 0.7 was not re-tuned.
- **The ranker's cosine, against the note**: the structure is fingerprinted from the index's SMILES, not the training
  positives' drawing (above); the weighted mean adds the spectra in order (within one float32 step of the archive's BLAS
  product); each distinct key is embedded once (the archive embedded its windows); a candidate without a fingerprint
  takes its molecule's lowest cosine, a spectrum without a usable precursor or a finite embedding is left out, and a
  molecule without any cosine is scored by the `formula-only` set's weights (above; none on any dev set or the test
  file); the blind control is read twice, with the ranker's weights and fitted for itself, and its mean is over the dev
  set's query spectra; bar E's second half is read as a cost. The dev cosines came from a cache of the stage's own
  arithmetic, not a separate score file.

## Tests

`pipeline/tests/test_isomer_rank.py` (25 tests on 10 November 2026, 65 on 14 November): the score by hand on a tiny list
(the class counts, q, an empty class, `in_library` not annotating, per-molecule weights); ties; the 0.7 rule; the
cosine against the archive's `cosine_exact` on random spectra and edge cases; the reference file built from a tiny
cleaned table and refused when the table's key is not the competition's; the library score's mean-over-spectra rule (a
0 counted, an empty spectrum counted, a spectrum without a reference under its adduct left out), hiding, and the two
diagnosis options; the whole chain on a tiny spectra file, index and reference (a library hit first, every status and
the fallback, the counts); the contract's schemas and order, `read_ranked` refusing a broken one and reading
`ranked/v1`, both `ranked/v2` and `ranked/v3`; the stage on its own from the spectra step's directory equal to
`run.py`'s, `--keep`, no library, a hide file, per-molecule weights checked against q, a spectra file other than the
chain's refused; the spectra read as given, never cleaned here; a raw file through `run.py` cleaned once by the spectra
step alone, every stage's record naming the cleaned file, and the same ranking as the cleaned file's; the submission
from the ranked list and `submission.check` on each refusal; the shipped sets of weights; and the whole submission with
the `formula-only` set in a fresh interpreter with RDKit, scipy and torch blocked, equal to the run with them.

The ranker and the evidence terms (skipped without the installed checkpoint): the port against the archive's code
(embeddings, fingerprints, float16 rounding and per-pair cosines bit for bit, the weighted mean within 2e-7, the adduct
table, the structure digest); a raw file's spectra reaching the model as the archive's run-time loader fed them;
`contrastive.cosines` by hand (a key held by two molecules embedded once, the spectra with peaks, an unparsable SMILES,
the pairs, the blind cosine); the ranker's cosine in the stage (spectral = b · cosine in the score, the library rule
unchanged), the cosine cache built and read in place of computing with the same output, refused for other candidates
and for a set without the ranker's weight, a checkpoint of another SHA-256 refused; spectra without a usable precursor
(null, NaN, zero), adducts outside the vocabulary or null, NaN and missing energies and unknown instruments read through
the stage without changing the other spectra's cosines; a spectrum with a NaN embedding left out of its molecule's
mean, a molecule without any cosine scored exactly as the `formula-only` set scores it, and no finite embedding at all
refused; the set `ranker-glacier` in a fresh interpreter with scipy blocked and RDKit importable only from `fingerprint.py`
and GLACIER; the default set following `weights.DEFAULT`, an unknown name refused, and a missing ranker or GLACIER
checkpoint stopping the run with what is missing and `--weights formula-only` (no silent fallback); the joint
adduct-weight fit's gradient against central differences; and the notebook's offline install of the RDKit wheel with
pip, its `WEIGHTS` line and the set it runs. The fragment and analogue terms in the stage and by hand, a weight of 0
leaving a term uncomputed, the evidence fit inside comparison sets, and the two fragment sets standing on the shipped
`ranker` set (a stale one refused); GLACIER's term in the stage from a store (its first 100, its value, the order, c = 0
leaving it uncomputed), the stores, the cache and its settings, a simulation made by the stage equal to the store's, the
run stopped when too many simulations raise; the evidence tables and their fit refusing a run with GLACIER's term (or
of other scorers, or with the library on), and `evaluation_refit.py` running the `ranker` set without it;
`pipeline_readings.py` refusing an output whose record is another run's, and `pipeline_summary.py` runs of two
pipelines; the ranker's and analogue structures' Kaggle datasets; the four steps: the sets read from `weights.COMBINER`
(each number written once, a stale set refused, `write_weights_py` leaving `weight_sets/` byte for byte), the shortlist
and its centring weights, the one tie rule and the "shortlisted candidates first" option, the rule for a molecule
without a ranker cosine, and a set computing only the scorers it weighs. The centring (14 November 2026): the equal
centring by hand on two formulas (one constant per formula and term, different between formulas), a set refused with
another centring than its fit's (and a weights file of two centrings, a shipped fragment set naming none), the shipped
fragment sets' numbers and centring, the stage centring by a weights file's column, the readings comparing the
centring, and the evidence fit refusing tables of another centring and blind to the centring inside a comparison set. The pooling
(14 November 2026): the cap by hand (one weight-1 spectrum unchanged, one of weight 0.2 a fifth, weights summing to 1
or more unchanged, the weighted mean bit for bit without the cap), the pooling as a property of the sets (a set fitted
on another pooling refused as stale, the cap asked for by a run with every weight held, not for formula-only, a
weights file's column), and the stage capping a weak-adduct molecule from the checkpoint and from a cache alike while
an [M+H]+ molecule is scored bit for bit as before, and the shortlist ranking by the capped cosine. GLACIER's term with the fragment terms (14 November 2026, the rule of
the design's section 7a; synthetic data only): two shipped sets combined by name (each number from its own set; two
sets weighing one scorer, a stale part, a constant named differently refused), the stage computing GLACIER's term and
the fragment, loss and analogue terms in one run, each equal to the run of its own set, and the combined name equal to
a weights file of the same numbers; the fit around GLACIER's term (its offset from ranker-glacier's runs on the same
shortlist, refused on another shortlist or pooling; only the analogue set's weights, on molecules neither model saw;
c and the centring in the per-molecule weights; no weights.py; no file of the external check opened; a fit under another
centring never writing the shipped sets' record); and the rule's arithmetic and order of reads (the runs made and
checked before the external read starts, a read once started not made again, every run read checked and named in the
record, a refit fit that is not point 3's refused).

## The legacy dev tiers

*Moved here from the root AGENTS.md on 4 December 2026.* The first dev sets, "tier 1" and "tier 2" (`build/benchmark/`,
built by `legacy-pipeline/benchmark/build.py`), are no longer the default, and only the evaluation datasets are tracked
(the user's decision of 12 November 2026). One thing still uses the legacy tiers: the fit of the ranking weights
(`fit.py`). The legacy recall page ([pipeline/results/README.md](../results/README.md)) is kept as a record and is no
longer updated. Do not report a change by them. When you name them, say what they are:

- **tier 1, test-like**: the 188 molecules of Enveda natural products and TIMS Bench plant standards.
- **tier 1, GNPS uploads**: timsTOF spectra uploaded to GNPS, the source of GNPS timsTOF stress.
- **tier 2**: 3,172 molecules of the public libraries, on other instruments; it overlaps Public natural products.
