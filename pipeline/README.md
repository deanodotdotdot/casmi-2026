# The new pipeline

The pipeline goes from a spectra file to ranked candidate structures. A spectra step cleans the raw spectra once, as
the reference spectra were cleaned; then four stages enumerate the molecular formulas a query's mass allows, score them
against the query's peaks, look up the known isomers of the best formulas, and rank those isomers (the table below).
The ranking stage runs a named set of weights (`--weights NAME`; [the sets](isomer_rank/README.md#the-sets-of-weights)).

- [CURRENT.md](CURRENT.md): the pipeline as it is now: the current best model (**Unified Reach v2 on the
  order stack**, `0.491` public board, profile
  [`wave_d_s4_t1a_v2_t1c_reach_v2`](profiles/wave_d_s4_t1a_v2_t1c_reach_v2.json)), the bare CLI default (`_stage.json`), the shipped sets and their
  public scores. Only the integrator edits it, after a merge.
- [HISTORY.md](HISTORY.md): how the pipeline got here, change by change.
- [The submissions](deploy/SUBMISSIONS.md): every Kaggle submission and its public score.
- [The roadmap](docs/three_track_roadmap.md): where the pipeline loses score, how sure we are of each finding, and
  which experiments follow. [The weakness map](results/weakness_map/README.md) is the page it rests on, and
  [graveyard.jsonl](docs/graveyard.jsonl) lists the dead ends.
- [The records of earlier experiments](results/unmerged_branch_records.md) on branches that were never merged.

**How a change is tested:** on the [evaluation datasets](results/evaluation/README.md), under their names (Enveda
natural products, TIMS Bench plant standards, Public natural products, GNPS timsTOF stress, CASMI 2022 transfer, CASMI
2017). Fit and select on dev folds `0–4`, then run ONE locked external check on CASMI 2022 transfer and CASMI 2017.
[results/evaluation/pipeline_readings.md](results/evaluation/pipeline_readings.md) is a historical snapshot of the
14 November 2026 single-stack pipeline (`pipeline_summary.py` does not yet summarize the Wave 1–D multi-model stack;
see [CURRENT.md](CURRENT.md)). For changes to the current stack, record dev-fold and external-check results under
`results/<experiment>/`. The judge ([`evaluation/judge.py`](evaluation/judge.py)) gives the verdict on a change
from the development folds; no script of one's own does. To forecast the public board, read Enveda natural products
and TIMS Bench plant standards, not CASMI 2022 transfer ([AGENTS.md](../AGENTS.md); the roadmap's section 4.2).
[results/formula_to_isomer/posterior_cut.md](results/formula_to_isomer/posterior_cut.md) is the study behind the change
of 12 November 2026 (the isomer stage's cut by share and the weights fitted on its lists). That change read higher on
every dataset and left the public board at 0.264:
[results/evaluation/submission_2026-11-12.md](results/evaluation/submission_2026-11-12.md) says why. Its advice on
which molecules to read to forecast the board is the rule of that time, not today's.

**To study the ranking stage's order:** the dataset
[Answers at places 2 to 25](evaluation/answers_at_places_2_to_25/README.md) holds the molecules of the evaluation
datasets whose answer the default pipeline ranks at places 2 to 25 (library off), with each candidate's scorer values.
The pipeline's outcome chooses its molecules, so a change is not reported on it.

**The legacy dev tiers:** [results/README.md](results/README.md), the recall on the first dev sets ("tier 1",
"tier 2") end to end through the stages, with its history. It is a second reading and says what its names mean.

| Stage | Code | What it does | Writes (contract) | Evidence |
|---|---|---|---|---|
| Spectra (first) | [`spectra/`](spectra/README.md): `stage.py` | A raw spectra file cleaned once with `clean/peaks.py`, exactly as every reference spectrum was; an already-cleaned file (the dev tiers') passed through untouched. Every later stage reads the one file it names. | `spectra/`: the cleaned file and its record ([`spectra/v1`](spectra/README.md#the-output-contract-spectrav1)) | [results/spectra](results/spectra/README.md): on the placeholder test file, the formula stages read the same either way (the answer's formula first for 173 of 400, in the 20 for 384). |
| Formula enumerator | [`formula/`](formula/README.md): `elements.py`, `rules.py`, `decompose.py`, `stage.py`, `recall.py` | For each query molecule, every molecular formula within ±10 ppm of its spectra's neutral masses, under the physical validity rules alone. | `formula/`: the formula table ([`formulas/v1`](formula/README.md#the-output-contract-formulasv1)) | [results/formula/README.md](results/formula/README.md): the answer's formula is in the table for every test-like tier-1 molecule. |
| Formula scorer | [`formula_rank/`](formula_rank/README.md): `score.py`, `spectra.py`, `stage.py` | Scores each enumerated formula by how well its possible fragments explain the query's peaks; in the pipeline only the formulas with at least one known structure, in full. | `formula_rank/`: the scores ([`scores/v1`](formula_rank/README.md#the-output-contract-scoresv1)) | [results/formula_rank/scorer_rank.md](results/formula_rank/scorer_rank.md): where the answer's formula ranks; [formula_rank/README.md](formula_rank/README.md#what-it-costs-measured): the cost of scoring every formula against the restricted set. |
| Known isomers | [`formula_to_isomer/`](formula_to_isomer/README.md): `structures.py`, `index.py`, `lookup.py`, `posterior.py`, `stage.py`, `recall.py` | Every known structure filed under the formulas handed on: an index of 90.5 M known structures by the formula of their neutral form and the competition's key, built once, read by binary search. Each scored formula with a known structure gets a posterior (its number of known structures times exp(4.8 × its score)). The stage hands on a formula while one of its structures keeps a posterior of at least 1.4e-5, at most 100 formulas (the cut by share, the default since 12 November 2026; `--cut top` is the fixed cut of 20 before it). Each molecule gets a confidence, the posterior on the formulas handed on. | `formula_to_isomer/`: the candidates, the formulas handed on and the molecules ([`candidates/v1`](formula_to_isomer/README.md#the-output-contract-candidatesv1)) | [results/formula_to_isomer](results/formula_to_isomer/README.md): the measurements behind the design; `recall_top{20,50,100}_t{1,2}` there, the stage's recall. [posterior_cut.md](results/formula_to_isomer/posterior_cut.md): the posterior's fit, the confidence, and the cut by share against the fixed cut on the evaluation datasets. |
| Ranking (the set of weights `ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable` by default; another with `--weights NAME`) | [`isomer_rank/`](isomer_rank/README.md): `cosine.py`, `reference.py`, `score.py`, `weights.py`, `stage.py`, `shortlist.py`, `scorers.py`, `combiner.py`, `fit.py`, `recall.py`; the ranker's `contrastive.py`, `model.py`, `dreams_layers.py`, `featurise.py`, `fingerprint.py`, `cosine_cache.py`; GLACIER's term's `simulated.py`; the fragment and analogue terms' `fragments.py`, `fragment_term.py`, `analogue.py`, `analogue_term.py` | Every candidate scored once over all its molecule's formulas (weights fitted again on 12 November 2026, on the cut by share's lists): a class prior (a third of it to the PubChem-only candidates), the literature counts and the formula's score, weights fitted offline; `ranker-glacier` adds b times the archived contrastive ranker's adduct-weighted cosine (torch, and RDKit to fingerprint the candidates) and c times GLACIER's simulated-spectrum cosine of the first 100 (GLACIER, scipy); the two fragment sets add instead the fragment terms (and the analogue term) of the first 100 to the ranker's score without GLACIER's term (RDKit); the default set, `ranker-glacier-fragments-analogues`, adds GLACIER's term and the fragment, loss and analogue terms together; `formula-only` adds none of them and needs none of those libraries. Candidates whose own reference spectra match the query at a mean cosine of 0.7 or more first. The reference spectra (2.24 M, by competition key and adduct) built once, memory-mapped. | `isomer_rank/`: the ranked candidates ([`ranked/v4`](isomer_rank/README.md#the-output-contract-rankedv4)) | [results/isomer_rank](results/isomer_rank/README.md): `recall_t{1,2}` (the legacy dev sets: library off, no public spectrum, with public spectra), `fit.json`, `fit_tier1.json`, `tier1.md` (the ranker's bars, the blind control), the dry runs; `joint_evidence.md` and `ranking_evidence.md` (the fragment and analogue terms); `refactor_check.md` (the four steps against the stage before them); [results/simulated_feature](results/simulated_feature/README.md) (GLACIER's term). |

[`run.py`](run.py) runs the spectra step and the four stages in turn from a file in `test.parquet`'s schema, each
writing its own directory and `record.json` under `--out`; each also runs on its own from the previous step's
directory. `--spectra-state` is required: `raw` for the competition's files (the spectra step cleans them once),
`cleaned` for the dev tiers' query files, which are rows of the cleaned table and are passed through. Every stage reads
the spectra through the spectra step's directory (`--spectra O/spectra`, or the cleaned file itself), and no stage
cleans spectra; the scorer and the ranking stage refuse a spectra file other than the one the chain read. The ranking
stage also reads the reference file by path. A stage reads only the previous stage's directory (and the spectra); no
stage imports a later one, and the one later-stage file the scorer reads, the index's `formula_keys.npy`, is passed to
it by path.

The isomer stage follows the historical design note [docs/archive/formula-to-isomers.md](docs/archive/formula-to-isomers.md): it looks up the known isomers of each
formula handed on and generates none. The ranking stage follows [docs/archive/isomer-reranking.md](docs/archive/isomer-reranking.md) and
[docs/archive/ranking-stage-decoupled.md](docs/archive/ranking-stage-decoupled.md), extended with timsTOF-routed `GLACIER`, `FLARE` bidirectional peak-to-atom MaxSim, `ICEBERG` `[M+Na]+`/`[M+K]+` backfill, and variance-locked `combiner_v2` in the **Wave D + S4** stack (`0.482` public board), on which the current best model is built (`0.491`; [CURRENT.md](CURRENT.md)). The bare CLI default in `isomer_rank/weight_sets/_stage.json` still runs the legacy `0.425` single-stack weight set until the stack is unified.

The design behind the enumerator is in
[docs/archive/per-query-formula-enumeration.md](docs/archive/per-query-formula-enumeration.md). The plan this stage belongs to (spectra
→ neutral mass → formulas → isomers → ranked list) was written in the legacy documentation:
[pipeline refactor](../legacy-pipeline/docs/pipeline-refactor/README.md).

## Layout

```
config.py               single source of truth for all pipeline options (`OPTION_SPECS`), `PipelineConfig`, validation,
                        shared CLI flag builders, and Kaggle notebook stack resolution (stdlib + `paths.py` only)
profiles/               declarative JSON pipeline profiles (`legacy_0425.json`, `wave_d.json`, `wave_d_s4.json`,
                        `v3_template.json`, `v31_r6_fl31B_v2_t2q.json`) loaded via `--profile NAME` across `stage.py`, `run.py`, `submission.py`,
                        and `deploy/kaggle_upload.py`
run.py                  the spectra step and the four stages in turn, from a spectra file to the ranked candidates
submission.py           run.py, then submission.csv: each molecule's first 25 ranked candidates; `check` refuses a malformed one
deploy/                 a Kaggle submission: the uploads of the index, the reference spectra, the code, (sets with the
                        ranker) the ranker's checkpoint with GLACIER's and the RDKit wheels, (sets with the analogue
                        term) the analogue structures, and the notebook
dashboard/              the query dashboard (dashboard/README.md), not a stage: a local web page of one query's 25 guesses in
                        Kaggle's order, their score terms, what the ranker and the library saw of them, and their spectra;
                        prepare.py writes its tables to build/dashboard/, server.py serves them on this box
evaluation/             the evaluation datasets built from source records (testing-datasets design): adapters, identity
                        registry, enrollment, query views, global splits, exposure manifests, validation; writes
                        build/evaluation/ (evaluation/README.md; results in results/evaluation/README.md);
                        answers_at_places_2_to_25/, the dataset derived from them of the molecules whose answer the
                        default pipeline ranks at places 2 to 25, with the ranking stage's inputs (its own README);
                        `dev04_cube.py`, the frozen feature cube of the development folds (build/dev04_cube/);
                        `judge.py`, which scores a change against a frozen baseline on that cube or on live runs and
                        gives the verdict; `weakness_map.py`, which writes where a baseline loses score
spectra/                the spectra step: a raw file cleaned once (clean/peaks.py), and `resolve`, how every stage reads it
formula/                the enumerator, and the element tables the scorer shares with it
formula_rank/           the scorer of the enumerated formulas, its spectrum conventions and its stage; imports formula/, never the reverse
formula_to_isomer/      the known-isomer stage: the index of known structures by formula (built once, in
                        build/formula_to_isomer/index/), its lookup, the posterior over a molecule's formulas with the
                        confidence and the cut by share it gives, the stage and its recall reading;
                        imports formula/ and formula_rank/
isomer_rank/            the ranking stage: the reference spectra (built once, in build/isomer_rank/reference/), the
                        cosine, the score, the shipped sets of weights (`weight_sets/`), `stage.py` (orchestration),
                        `library_match.py` (reference matching, hide-list & `e180` gating), `fusion.py` (FLARE/ICEBERG/
                        combiner_v2/APRIOR/ListNet/meta_reranker fusion, ordering & output writing), `shortlist.py`,
                        `scorers.py`, `combiner.py`; the contrastive ranker (`contrastive.py`, `model.py`, `dreams_layers.py`,
                        `featurise.py`, `fingerprint.py`, `cosine_cache.py`); GLACIER's term (`simulated.py`); the fragment
                        and analogue terms (`fragments.py`, `fragment_term.py`, `analogue.py`, `analogue_term.py`); the
                        offline fit and dev readings; imports formula_to_isomer/ and formula_rank/
glacier/                the GLACIER forward simulator (glacier/README.md): the vendored model, timsTOF pos/neg routed
                        training and inference (`timstof.py`), and `bulk.py` for offline synthetic-spectrum generation
flare/                  FLARE bidirectional peak-to-atom MaxSim cross-modal reranker (DreaMS peak tokens x Graphormer
                        atom tokens, v1 + v2 checkpoints in `build/flare/`)
iceberg/                ICEBERG 2.1 timsTOF forward simulator used as `[M+Na]+`/`[M+K]+` backfill (`build/iceberg/`);
                        supports multi-GPU and parallel single-thread CPU worker sharding in `scorer.py`
                        (Note: the stopped 22 November 2026 `pair_model/` pilot code was retired on 28 November 2026;
                        its historical records remain in `results/pair_model/` and `docs/archive/pair-model.md`.)
results/README.md       the recall on the legacy dev tiers end to end and its history (results/recall.json, written by
                        results/scripts/recall.py)
results/evaluation/     the evaluation datasets' build record and the pipeline's reading on them: what a change is tested on
results/weakness_map/   where the current best model loses score on the development folds, by element class, mass,
                        known isomers, polarity and adduct (written by evaluation/weakness_map.py)
results/board_probes/   the probes of the public board: where the answers are in the best model's lists
results/unmerged_branch_records.md  the list of the experiments on branches that were never merged; their records
                        were copied into results/ on 1 December 2026
results/local_diagnostics_2026-11-30/  the records of four experiments whose worktrees were deleted, recovered from
                        the agent sessions' logs
results/formula/        the enumerator's records, its result page and scripts/, the measurements behind them
results/formula_rank/   the scorer's records, its result page (scorer_rank.md) and scripts/
results/formula_to_isomer/  the measurements behind the isomer stage's design, their result page and scripts/; the stage's
                        legacy recall records (recall_share_t{1,2}, the default cut; recall_top{20,50,100}_t{1,2}, the
                        fixed cuts; recall_plain_top20_t{1,2}, its first run), the cut against that run
                        (cut_compare_t{1,2}) and the scorer's cost (scoring_cost_t{1,2}); the posterior's fit, the
                        confidence, the cut by share and the refit test on the evaluation datasets (posterior_cut.md,
                        from posterior_cut.json, posterior_cut_external.json, cut_through_ranking.json, refit_share*.json)
results/isomer_rank/    the ranking stage's dev readings (recall_t{1,2}, recall.md), its fits, its reference file's record,
                        the ranker's readings, bars, structure forms and time (tier1.md), the dry runs, the check of every
                        guess and the diagnosis of the library rule; and the measurements
                        behind its design: the index's documentation mix and a spectrum-blind baseline on the candidates
results/spectra/        the formula stages on the placeholder test file reading raw against cleaned spectra
results/glacier/        the simulator's records: the copy against the archive's stored simulations (parity.json), the
                        list of structures (structures.json) and each run (simulate_MH_<energy>eV.json)
results/pair_model/     the pair model's records: the pilot's readings and verdict (pilot_readings.md), the study of
                        why it lost (pilot_diagnosis.md), the post-mortem (pilot_post_mortem.md: read it before any
                        new attempt), the two measurements behind the design, and scripts/
results/fiora/          FIORA checked as a forward model beside GLACIER (check.json: level in negative mode, behind in
                        positive), how it responds to the collision energy, and scripts/; it runs in its own
                        environment (build/fiora/venv), not the project's
docs/                   index ([docs/README.md](docs/README.md)); the roadmap (`three_track_roadmap.md`), the prompt
                        that starts a swarm's coordinator (`swarm_coordinator_prompt.md`) and the dead ends
                        (`graveyard.jsonl`); and `docs/archive/` holding the eleven superseded November 2026 design
                        notes kept for historical reference (see `CURRENT.md` and `AGENTS.md` for current
                        architecture and rules)
tests/                  unit and regression tests for every package and result script
                        (`.venv/bin/python -m pytest -q pipeline/tests`)
```

## Running it

Everything runs from the repository root. The pipeline's outputs go under `build/formula_to_isomer/` (one directory per
tier, one subdirectory per step; the ranking stage's dev readings beside them as `isomer_rank_<reading>/`).

```
.venv/bin/python -m pytest -q pipeline/tests
.venv/bin/python -I pipeline/run.py --spectra build/benchmark/tier1_queries.parquet --out build/formula_to_isomer/tier1 \
    --spectra-state cleaned --no-library --exclude legacy-pipeline/benchmark/frozen/final_slice_t1.txt   # the spectra step and the four stages
.venv/bin/python -I pipeline/run.py --spectra build/benchmark/tier2_queries.parquet --out build/formula_to_isomer/tier2 \
    --spectra-state cleaned --no-library
.venv/bin/python -I pipeline/isomer_rank/recall.py all --tier 1                 # the ranking stage's dev readings (after fit.py)
.venv/bin/python -I pipeline/formula_to_isomer/stage.py --scores build/formula_to_isomer/tier1/formula_rank \
    --out build/formula_to_isomer/tier1/formula_to_isomer_top50 --cut top --top 50  # one stage on its own, a fixed cut
.venv/bin/python -I pipeline/formula_to_isomer/recall.py --tier 1 --stage build/formula_to_isomer/tier1/formula_to_isomer
.venv/bin/python -I pipeline/results/formula_to_isomer/scripts/posterior_cut.py fit   # the posterior's A, min_share, their readings
.venv/bin/python -I pipeline/formula/recall.py --tier 1 --stage build/formula/tier1
.venv/bin/python -I pipeline/results/formula_rank/scripts/scorer_rank.py score --tier 1 --scorer peaks
.venv/bin/python -I pipeline/results/scripts/recall.py --log "what changed"   # the legacy recall page: kept as a record, no longer updated
.venv/bin/python -I pipeline/formula_to_isomer/index.py                       # once, about 9 hours on 28 processes
.venv/bin/python -I pipeline/isomer_rank/reference.py --key-check 0             # once, about 4 minutes on 28 processes
.venv/bin/python -I pipeline/isomer_rank/fit.py --fit formula-only              # the weights, offline (scipy)
.venv/bin/python -I pipeline/isomer_rank/contrastive.py install                 # the ranker's checkpoint, copied once
.venv/bin/python -I pipeline/glacier/bulk.py install                             # GLACIER's checkpoint, copied once
.venv/bin/python -I pipeline/submission.py --spectra data/competition/test.parquet --out build/submission [--weights NAME]
.venv/bin/python -I pipeline/evaluation/judge.py cube --tier dev04 --baseline wave_d_s4 --preset wave_d_s4 --no-log   # the judge on the feature cube
.venv/bin/python -I pipeline/evaluation/weakness_map.py --baseline wave_d_s4 --out pipeline/results/weakness_map      # the weakness map, again
```

The steps one at a time, as `run.py` calls them (`S` the input file; `--spectra O/spectra` may also be the cleaned
file itself, such as a dev tier's query file):

```
.venv/bin/python -I pipeline/spectra/stage.py --spectra S --state raw|cleaned --out O/spectra
.venv/bin/python -I pipeline/formula/stage.py --spectra O/spectra --out O/formula [--exclude FILE] [--precision-decimals K]
.venv/bin/python -I pipeline/formula_rank/stage.py --formulas O/formula --spectra O/spectra --out O/formula_rank \
    --restrict-to build/formula_to_isomer/index/formula_keys.npy
.venv/bin/python -I pipeline/formula_to_isomer/stage.py --scores O/formula_rank --out O/formula_to_isomer [--cut share|top] [--top N]
.venv/bin/python -I pipeline/isomer_rank/stage.py --candidates O/formula_to_isomer --spectra O/spectra \
    --out O/isomer_rank [--reference build/isomer_rank/reference | --no-library] [--weights NAME]
```

On the competition's files pass `--precision-decimals 4` (to `run.py` or the enumerator): they write the precursor to
four decimals ([formula/README.md](formula/README.md)). The enumerator's other options (`--ppm`, `--elements`,
`--no-precision-term`, `--molecules`) are not passed by `run.py`; run the stages one at a time to change them.
[formula/README.md](formula/README.md), [formula_rank/README.md](formula_rank/README.md) and
[formula_to_isomer/README.md](formula_to_isomer/README.md) have the commands in full and the contracts.

## What it depends on

- **`clean/adducts.py`** for the adduct table, **`clean/instruments.py`** for the ranker's instrument classes, and
  **`clean/peaks.py`** for the spectra step, which cleans the competition's raw spectra once as the references were.
  Those are its only imports from the rest of the repository.
- **The ranker's checkpoint**, the one the `ranker` set names (`isomer_rank/weight_sets/ranker.json`,
  `ranker_file`), copied to `build/isomer_rank/ranker/` by `isomer_rank/contrastive.py install`
  and read by path (weights only): `sim67.pt` since 12 November 2026, from the Modal volume's
  `checkpoints/sim67/last.pt` (SHA-256 `24749485…`); before it the archived `final30.pt`
  (`build/ranker/checkpoints/final30/best.pt`). torch and RDKit in the environment.
- **GLACIER's release checkpoint** for GLACIER's term (`glacier/README.md`), copied to `build/glacier/` by
  `glacier/bulk.py install` (SHA-256 `f43322c7…`); scipy in the environment.
- **The cleaned reference table**, `build/clean/combined.parquet`, from which `isomer_rank/reference.py` builds the
  reference spectra; read with parsers only.
- **The evaluation datasets**, `build/evaluation/` (`evaluation/catalog.py` finds their files): what a change is tested
  on. Their runs through the pipeline are in `build/evaluation_runs/` of the checkout that ran them on main, and in
  `build/evaluation_runs/branches/<branch>/` on a branch (the runs behind the standard page of 14 November 2026:
  `build/compare/new/` of the `ranking-stage-decoupled` worktree).
- **Where these are read from.** Every path above under `build/` is a built input: the code reads it from the main
  checkout's `build/`, from a worktree too, and writes its own outputs to its own checkout's `build/`
  ([`paths.py`](paths.py); `.venv/bin/python -I pipeline/paths.py` lists them and says which exist).
- **The legacy dev tiers**, `build/benchmark/tier{1,2}_queries.parquet` and `tier{1,2}_answers.parquet` (and, for the
  ranking stage's readings, `tier{1,2}_meta.parquet` and `peak_twins.parquet`, which name each query spectrum's row of
  the cleaned table and its twins). They are built by `legacy-pipeline/benchmark/build.py` from the cleaned table. The
  fit of the ranking weights (`isomer_rank/fit.py`) still reads them; the legacy recall page, which also did, is kept
  as a record and no longer updated (only the evaluation datasets are tracked, the user's decision of 12 November 2026).
- **The held-out list**, `legacy-pipeline/benchmark/frozen/final_slice_t1.txt`: the molecules of legacy dev set 1 no
  reading here may use.
- **The list of known structures**, `build/pool/pool.parquet` (built by the legacy pipeline's `pool/`), from which
  `formula_to_isomer/index.py` builds the isomer stage's index; it is read as a list of structures only.
- **Nothing in `legacy-pipeline/` is imported.** The element tables and the spectrum conventions the scorer shares
  with the legacy formula scorer are copies (`formula/elements.py`, `formula_rank/spectra.py`), and a test checks they
  stay equal to the originals. Two things still import the archived code: the tests that compare against it, and
  `scorer_rank.py --scorer space`, which measures the legacy formula scorer on the enumerated formulas.

## Reading the older records

The committed records under `results/formula/` and `results/formula_rank/` were written before the moves and are
unchanged, so the paths inside them are the old ones: `pool/formula/` is now `pipeline/formula/`, and
`results/pool/formula/` is now `pipeline/results/formula/`; the scorer's modules, `score.py` and `spectra.py`, are now
in `pipeline/formula_rank/`, and its records (`scorer_rank*`, `pi_*`, `prior_*`, `chance_calibration_*`,
`window_compare_*`, `scorer_speed_*`, `mass_sum_check.json`) in `pipeline/results/formula_rank/`.
