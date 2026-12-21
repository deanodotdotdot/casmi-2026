# casmi-2026

12th-place solution to the Kaggle competition
[Enveda CASMI 2026: Molecule ID from Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).
The task is to find a molecule's structure from its tandem mass spectra, with up to 25 ranked guesses per molecule.
The selected submission scored 0.510 (public) and 0.447 (private) MRR@25.

## Pipeline

1. Clean the spectra.
2. List the molecular formulas that fit the precursor mass.
3. Score the formulas.
4. Look up every known structure of the best formulas.
5. Rank the structures with neural models, a spectral library and two structure generators.

[`pipeline/README.md`](pipeline/README.md) has the details. [`pipeline/CURRENT.md`](pipeline/CURRENT.md) describes
the final model.

## Run

The model weights and data tables are not in git (59 files, 16.4 GB). They are on the release
[`final-submission-inputs`](https://github.com/deanodotdotdot/casmi-2026/releases/tag/final-submission-inputs).

```sh
uv sync
gh release download final-submission-inputs --repo deanodotdotdot/casmi-2026 --dir downloads
bash downloads/restore.sh downloads build
.venv/bin/python -I pipeline/submission.py --spectra data/competition/test.parquet --out build/submission \
    --profile w36a_0508_w30a_gslot_fg3s2_rx
```

`--spectra` takes a file in the schema of the competition's `test.parquet`. A CPU needs about two minutes per
molecule.

The same files are on Kaggle, as the submission notebook read them:
[model weights](https://www.kaggle.com/datasets/deanodotdotdot/mass-spec-ranker-day4-final),
[code](https://www.kaggle.com/datasets/deanodotdotdot/mass-spec-pipeline-code-day4-final),
[structure index](https://www.kaggle.com/datasets/deanodotdotdot/mass-spec-isomer-index),
[reference spectra](https://www.kaggle.com/datasets/deanodotdotdot/mass-spec-reference-spectra),
[analogue structures](https://www.kaggle.com/datasets/deanodotdotdot/mass-spec-analogue-structures),
[COCONUT table](https://www.kaggle.com/datasets/deanodotdotdot/mass-spec-coconut-obtainable).

## Layout

| Path | Contents |
|---|---|
| `pipeline/` | The final pipeline, with its profiles, its tests and the record of every experiment. |
| `clean/` | Converts every data source into one schema and one table. |
| `data/` | Raw inputs, not in git. `scripts/download_raw.py` fetches every source except the competition files. |
| `scripts/` | The data download and audit scripts. |
| `legacy-pipeline/` | An archive of the pipeline up to 9 November 2026. It does not run in place. |
| `other_data.md` | The external data sources and their licences. |

## Tests

```sh
.venv/bin/python -m pytest -q tests            # cleaning; test_readers_convert.py needs raw MoNA files in data/
.venv/bin/python -m pytest -q pipeline/tests   # pipeline
```

## Licence

The code, the release files and the Kaggle datasets are under the [MIT licence](LICENSE).

Third-party data inside those files keeps its own licence, and some licences are stricter than MIT. For example, the
reference spectra include two spectra from MoNA MetaboBASE (CC BY-NC-SA). The model weights were trained on these
spectra. [`other_data.md`](other_data.md) and the `SOURCE.md` file of each directory under `data/` give the licence
of every source.
