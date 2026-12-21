# pipeline/deploy: a Kaggle submission

The competition is notebook-only, offline, 9 hours. A submission is a private Kaggle notebook that runs the pipeline
on the competition's `test.parquet` and writes `submission.csv`, with what it needs attached as private datasets.

| piece | what it is | made by |
|---|---|---|
| dataset `<user>/mass-spec-isomer-index` | the isomer index: `index.arrow` (10.2 GB), `formula_keys.npy`, `formula_starts.npy`, `record.json` | `kaggle_upload.py index`, from `build/formula_to_isomer/index/` |
| dataset `<user>/mass-spec-reference-spectra` | the reference spectra by competition key and adduct (1.77 GiB): `keys.npy`, `group_codes.npy`, `group_starts.npy`, `spectrum_*.npy`, `peak_mz.npy`, `peak_intensity.npy`, `record.json` | `kaggle_upload.py reference`, from `build/isomer_rank/reference/` |
| dataset `<user>/mass-spec-pipeline-code` | `code.zip`: the `.py` files of `pipeline/` and `clean/` (no tests, results or deploy), with the fitted sets of weights, `pipeline/isomer_rank/weight_sets/*.json`, and `code.json` with the git commit | `kaggle_upload.py code` |
| dataset `<user>/mass-spec-ranker` (every set with the ranker) | the checkpoint the shipped `ranker` set names (`weights.COMBINER["ranker"]["ranker_file"]`; `final30.pt`, the archived contrastive ranker, 424.5 MB, SHA-256 `00120a54…21b1`, when they name none; `sim50.pt` since version 2 of the dataset, 12 November 2026, and `sim67.pt` since version 3 the same day), `ranker_record.json`, GLACIER's release checkpoint `glacier_msg.ckpt` (54.3 MB, SHA-256 `f43322c7…`) for GLACIER's term since 13 November 2026, the RDKit 2026.3.3 wheels for CPython 3.11, 3.12 and 3.13 (`manylinux_2_28_x86_64`, about 37 MB each, from PyPI) and `ranker_manifest.json` (every file's SHA-256), assembled as copies in `build/kaggle/ranker/` | `kaggle_upload.py ranker` |
| dataset `<user>/mass-spec-analogue-structures` (every set with the analogue term: `ranker-fragments-analogues`, `ranker-glacier-fragments-analogues`, and a combined name with one of them) | the library molecules' fingerprints keyed by the reference file's competition keys: `structures.parquet` (22.5 MB) and `structures.json`, from `pipeline/isomer_rank/analogue.py structures` | `kaggle_upload.py analogue`, copied from `build/isomer_rank/analogue/` to `build/kaggle/analogue/` |
| dataset `<user>/mass-spec-coconut-obtainable` (every set with npobt: the sets `...-obtainable`) | npobt's table of keys, `coconut_obtainable.parquet` (1 MB: the keys COCONUT holds in two or more collections that a vendor sells; `pipeline/isomer_rank/annotation_kind.py`), and `obtainable_manifest.json` (its SHA-256); the notebook finds the file and hands it to the stage as `obtainable`, and stops at once without it | `kaggle_upload.py obtainable [--obtainable FILE]`, copied to `build/kaggle/obtainable/` from the built inputs' `isomer_rank/coconut_obtainable.parquet` (else this checkout's; `coconut_fields.py obtainable-table` builds it) |
| notebook `<user>/mass-spec-pipeline-submit` | one cell, [`notebook.py`](notebook.py): finds its inputs by file name, for a set with the ranker installs RDKit from the wheel of its Python with pip, offline, and copies the checkpoint to `/tmp`; for a set with GLACIER's term finds `glacier_msg.ckpt` (and needs scipy); for a set with the analogue term finds `structures.parquet`; copies the index and the reference spectra to `/tmp`, runs [`pipeline/submission.py`](../submission.py) with its set of weights, copies `submission.csv` and the records of the spectra step and the four stages to the output | `kaggle_upload.py notebook [--weights NAME]` |

```sh
.venv/bin/python -I pipeline/deploy/kaggle_upload.py index      # once, and after the index is rebuilt
.venv/bin/python -I pipeline/deploy/kaggle_upload.py reference  # once, and after the reference spectra are rebuilt
.venv/bin/python -I pipeline/deploy/kaggle_upload.py ranker     # once, and after the ranker's or GLACIER's checkpoint or the RDKit version changes
.venv/bin/python -I pipeline/deploy/kaggle_upload.py code       # after a change to pipeline/ or clean/ (or a new fit)
.venv/bin/python -I pipeline/deploy/kaggle_upload.py notebook [--weights NAME]   # run the notebook on the public test file; output to build/kaggle/notebook/output/
.venv/bin/python -I pipeline/deploy/kaggle_upload.py notebook --weights ranker --shuffle-seed 0   # a probe, not a ranking: the same guesses in a seeded random order (results/isomer_rank/shuffle_probe.md)
.venv/bin/python -I pipeline/deploy/kaggle_upload.py notebook --profile wave_d_s4 --ranker-variant wave-d-s4 --gpu --variant probe-w26 --probe window-26-50 --shuffle-seed 0   # a probe, not a ranking, in a notebook of its own: first-only, tail-shuffle, window-*, bottom-40-spectral, or heavy-half (results/board_probes/README.md)
.venv/bin/python -I pipeline/deploy/kaggle_upload.py prepare    # build/kaggle/code/ and build/kaggle/ranker/ only; nothing is uploaded
```

**The set of weights.** The notebook runs the ranking stage's default set (`pipeline/isomer_rank/weight_sets/_stage.json`, `default`:
`ranker-glacier-fragments-analogues`, the candidate "refit", public board 0.409, since the user's decisions of 16 to 17
November 2026; `ranker-glacier`, the pipeline of the GLACIER notebook, public board 0.392, from 14 November 2026 until then) unless
`kaggle_upload.py notebook --weights NAME` sets its `WEIGHTS` line; the ranker's dataset is attached for every set with
the ranker, the analogue structures' for every set with the analogue term ([the sets, and the old tier numbers each
replaces](../isomer_rank/README.md#the-sets-of-weights)). Until 14 November 2026 the notebook's line was `TIER`, and the
rows of the submissions below name each set by that number. Since 15 November 2026 `--weights` also takes shipped sets
combined by name, joined by `+`: `--weights ranker-glacier+ranker-fragments-analogues` (the candidate "reuse" of [the
design](../docs/archive/ranking-stage-decoupled.md), section 7a) attaches the ranker's dataset, which holds GLACIER's checkpoint,
and the analogue structures', and the notebook resolves the name as the stage does (`combiner.resolve`). The candidate
"refit" runs as the named set `ranker-glacier-fragments-analogues` and attaches the same datasets. On the user's decision
of 15 November 2026 both were submitted so that the public board compares them (0.408 and 0.409, "Submissions" below);
"refit" was the default from the user's decisions of 16 to 17 November 2026 until 18 November 2026. From the user's
decision of that day the default was `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable`, which scored
0.420: it attaches the ranker's dataset with three checkpoints (`kaggle_upload.py ranker` ships the default set's
further checkpoints without `--weights`), the analogue structures' and the dataset of npobt's table of keys
(`kaggle_upload.py obtainable`). Since the user's decision of 21 November 2026 the default is
`ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable`, which scored 0.425: the same
datasets, with `final30B.pt` in place of `final30.pt` among the three checkpoints. It was submitted under names of its
own (`--variant water-final30b`: the datasets `mass-spec-ranker-water-final30b` and
`mass-spec-pipeline-code-water-final30b`). **The dataset `<user>/mass-spec-ranker` without a variant was not uploaded
again and still holds `final30.pt`:** run `kaggle_upload.py ranker` before a submission of the default set without
`--variant`.

**Checkpoints installed on a branch** (20 November 2026). `kaggle_upload.py ranker` and `prepare` read the installed
checkpoints and their records from the shared inputs' `build/isomer_rank/ranker/`. `--ranker-dir DIR` names another
directory: a branch that installed a checkpoint of its own passes its `build/isomer_rank/ranker`.

**The class share** (17 November 2026). The notebook's `SHARE` line, set by `kaggle_upload.py notebook --share VALUE`,
runs the ranking stage at another PubChem-only class share than the shipped one third (a number strictly between 0 and
1) or with every annotated candidate first (`--share annotated-first`, the limit of a share of 0); left at `None` the
notebook runs as before. `pipeline/submission.py` takes the same as `--q` and `--annotated-first`. The experiment:
[docs/archive/pubchem-only-share.md](../docs/archive/pubchem-only-share.md).

Submitting a notebook version to the competition is not scripted here: it needs the user's authorization.

**The guesses.** `submission.py` takes each molecule's first 25 rows of the ranking stage's `ranked.parquet`
([`pipeline/isomer_rank`](../isomer_rank/README.md): the class prior, the literature counts, the formula score and the
terms of its set of weights, library hits first), and `CCO` for a molecule without a candidate. `check` refuses a
missing or repeated molecule, an empty or missing cell, a row with no guess or more than 25, whitespace in a guess, a
SMILES or a competition key twice in a row, keys that do not match the guesses one for one; with RDKit it also parses
every guess (not on Kaggle). The test spectra are raw: the pipeline's first step
([`pipeline/spectra`](../spectra/README.md)) cleans them once (`clean/peaks.py`), as every reference spectrum was
cleaned, and every stage reads that cleaned file. Until 10 November 2026 the formula stages read the raw file, the first
Kaggle submission among them; on the placeholder test file that changed no status and none of the counts of the answer's
formula first or in the 20 ([`results/spectra`](../results/spectra/README.md)).

**What the notebook needs from Kaggle's image (the set `formula-only`):** numpy, pandas, pyarrow and numba. No RDKit:
the index stores each structure's SMILES and competition key, and the reference spectra are filed under the same key.
Locally (10 November 2026, after the ranking stage and the spectra step;
[`results/isomer_rank/dry_run.json`](../results/isomer_rank/dry_run.json), on a shared box) the whole submission on the
public test file takes 11.4 s from the checkout (spectra 0.3 s, formula 0.2 s, scoring 1.8 s, look-up 3.2 s, ranking 4.9
s) and 14.8 s from the extracted `code.zip` alone with RDKit, scipy and torch blocked and numba compiling afresh, with
the same `submission.csv` byte for byte. Every guess parses in RDKit and no competition key repeats within a molecule
([`guesses_check.json`](../results/isomer_rank/guesses_check.json)). On Kaggle the copy of the reference spectra to
`/tmp` comes on top: 1.77 GiB, against the index's 9.5 GiB in 53 s. No notebook has run the spectra step or the ranking
stage on Kaggle yet. (*14 November 2026:* every notebook version from 3 on, 10 November 2026 22:51, ran both on Kaggle:
"Submissions" below.)

**The ranker in the notebook** (11 November 2026). Kaggle's image has torch (2.11 on CPU) but no RDKit and no scipy.
RDKit is installed from the ranker's dataset with `python -m pip install --no-index --no-deps --find-links
<dataset> rdkit==2026.3.3`, the command the archive's kernels ran (4.6 s in its v4 log), and the ranking stage uses it
to fingerprint the candidates in its worker processes and for nothing else: the notebook passes `parse_guesses=False`,
so the submission's own check does not parse the guesses with it. scipy is not needed. (*14 November 2026:* the image
does have scipy, 1.16.3, as the archive's notebooks logged; the ranker's cosine needs none, GLACIER's term does, below.)
torch takes the notebook's 4 CPUs as threads, and the fingerprints 4 worker processes. Locally
([`dry_run_tier1.json`](../results/isomer_rank/dry_run_tier1.json), 11 November 2026): the whole submission on the
public test file pinned to 4 CPUs, from the checkout 416.5 s and from the extracted `code.zip` 443.4 s with scipy
blocked and RDKit taken from the cp312 wheel, installed offline into a fresh directory by `notebook.install_rdkit` (1.4
s) and never imported by the main process; the same `submission.csv` byte for byte (SHA-256 `4a6def3d…3563`). The
ranking stage took 410.6 s and 435.0 s of it: 1,213 spectra in 111.6 s and 90.6 s, 3,651,861 distinct candidates of
4,175,112 in about 290 s and 330 s. At the archive's Kaggle rates for the same arithmetic
(`results/isomer_rank/timing_tier1.json`) the public test file would take about 25 to 28 minutes in the ranking stage.
Every guess parses in RDKit and keeps its key ([`guesses_check.json`](../results/isomer_rank/guesses_check.json)). On
Kaggle (11 November 2026, notebook version 4, the ranker's dataset version 1 and the code's version 3): the whole run on
the public test file took 1,434 s, the ranking stage 1,279 s of it (1,213 spectra embedded in 193 s, the 3,651,861
distinct candidates in 1,256 s), RDKit 2026.3.3 installed offline from the cp313 wheel in 4 s. With Kaggle's torch 2.11
against this box's 2.14, 399 of the 400 molecules have the local run's 25 guesses in the same order and the other
differs from the sixth place on (`submission.csv` SHA-256 `76c191cf…8d6f`;
[`board_prediction_tier1.json`](../results/isomer_rank/board_prediction_tier1.json)).

**To extend:** another dataset is an entry in `kaggle_upload.DATASETS` and a function returning its directory; the
notebook finds a dataset by one of its file names (`index.arrow`, `peak_mz.npy`, `code.zip`, and the checkpoint the
shipped weights name, `final30.pt`, then `sim50.pt` and since 12 November 2026 `sim67.pt`, and `glacier_msg.ckpt` and
`structures.parquet`; `notebook.inputs` says which a set of weights needs).

**GLACIER's term in the notebook (13 November 2026).** The set `ranker-glacier` adds GLACIER's
simulated-spectrum term (`pipeline/isomer_rank/simulated.py`): each molecule's first 100 candidates are simulated in the
notebook's process on 4 torch threads, one structure at a time, as the stores of this box were made. GLACIER needs torch,
RDKit (installed for the ranker) and scipy: the archive's notebooks logged scipy 1.16.3 in Kaggle's image (legacy:
`results/kaggle/v21/log.txt`), and the notebook prints its version or stops before the pipeline runs when it is
missing. The archive measured 108 to 132 ms a simulation on Kaggle's 4 CPUs: about 1.2 to 1.5 hours for 400 molecules,
on top of the ranker's 27 minutes.

## What the runs on Kaggle showed (10 November 2026, the public test file, 400 molecules)

Kaggle's image had Python 3.13.18, numpy 2.1.3, pandas 2.3.3, pyarrow 23.0.1 and numba 0.61.2 on 4 CPUs; nothing was
installed. Both runs wrote the `submission.csv` the local run writes. Nothing was submitted to the competition.

| notebook version | the index | enumerate | score | look up | whole notebook |
|---|---|---:|---:|---:|---:|
| 1 | read in place through the input mount | 2.3 s | 7.1 s | 1,172 s | 1,192 s |
| 2 | copied to `/tmp` first (9.5 GiB in 53 s) | 2.0 s | 12.6 s | 4.5 s | 82 s |

The notebook therefore copies the index to `/tmp` when there is room, and says in its log when it could not.

## Avoiding stuck `QUEUED` GPU notebooks (6 December 2026)

Kaggle's batch GPU scheduler has repeatedly wedged brand-new Version 1 (`v1`) GPU notebooks in `QUEUED` (see
`reach-v3-p12` v1, `w14-probe-c2b` v1, and `w14-fast-bundle` v1 in [SUBMISSIONS.md](SUBMISSIONS.md)), whereas pushing a
new version to an already-initialized GPU notebook typically starts running within minutes. Follow these three rules:

1. **Reuse two permanent GPU notebook slugs (`--notebook-variant`).** Keep distinct `--variant <RUN>` names on `code`
   and `ranker` datasets for provenance, but target a permanent notebook slug:
   - Scored leaderboard runs: `--notebook-variant main` (`<user>/mass-spec-pipeline-submit-main`)
   - Diagnostic probes: `--notebook-variant probes` (`<user>/mass-spec-pipeline-submit-probes`; `--probe` refuses any
     effective notebook slug that does not contain `probe`, and scored runs refuse slugs containing `probe`)
   Pushing a newer version to a reusable notebook never alters earlier competition submissions, because Kaggle pins each
   submission to its exact version snapshot.
2. **Never overlap pushes on a shared notebook; submit explicitly with `-v N`.** Pushing a new version to a shared
   notebook while an earlier version is still `RUNNING` or `QUEUED` can cut off the active run (as happened on 13
   November 2026 when a shared-notebook push cut off GLACIER version 11; commit `1b513620`). Never push to `main` or
   `probes` while another version of that notebook is running or queued, keep GPU commit smokes sequential while no
   100-minute hidden rerun is active, always pass `-v N` explicitly to `kaggle competitions submit`, and submit Version
   `N` before pushing Version `N+1` so the target version stays unambiguous.
3. **8-minute stuck-queue alert and safe recovery.** `kaggle_upload.py notebook` alerts and exits after
   `DEFAULT_QUEUED_ALERT_SECONDS = 480` s (8 min) of continuous `QUEUED`. Do **not** blindly push `v+1` over a wedged
   `v1` when another batch GPU session may be active, because pushing a new version does not automatically cancel an
   earlier queued session. To recover:
   - On a reusable notebook (`--notebook-variant`), **never** run `kaggle kernels delete` (that removes the entire
     notebook and all its versions); stop the stuck version in Kaggle UI -> **Active Events** (bottom-left of
     kaggle.com) before retrying.
   - Only for an unsubmitted fresh-slug `v1`, you may delete it with `kaggle kernels delete <user>/<slug> -y` and switch
     to a reusable slug via `--notebook-variant`.

## Submissions

Every submission, with its commit, what it ran and its public score, is in [SUBMISSIONS.md](SUBMISSIONS.md).
Submissions need the user's authorization, and the integrator adds each row (AGENTS.md, "Working beside other agents").
