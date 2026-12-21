# pipeline/spectra: the query spectra, cleaned once

The pipeline's first step. The reference spectra the ranking stage searches were cleaned by `clean/peaks.py` when the
cleaned table was built; the query spectra must be cleaned the same way, once, before any stage reads them. This step
does that and names the one file every later stage reads: the formula enumerator, the formula scorer, the isomer stage
and the ranking stage. No stage cleans spectra itself (a test holds `clean_peaks` to this package). The user's decision
of 10 November 2026: cleaning is the first step, unconditionally.

It imports `clean/` and nothing from the legacy pipeline, and needs numpy and pyarrow only.

## What it does

`--state` is required ([`pipeline/run.py`](../run.py) passes its `--spectra-state`; [`submission.py`](../submission.py)
always `raw`):

| state | for | what is done |
|---|---|---|
| `raw` | the competition's `test.parquet` | each row's peaks go through `clean.peaks.clean_peaks(mz, intensities, precursor_mz)` once, exactly as `clean/clean_source.py` cleaned every row of the reference table: sorted, non-finite and non-positive points dropped, peaks above the precursor + 2 Da dropped, points within 20 ppm merged, peaks under 0.1 % of the base peak dropped, at most 300 kept, divided by the base peak. A row that cleaning empties, or that has no peaks, is kept with empty lists. Only the two peak columns change: the row order, `molecule_id`, `adduct`, `precursor_mz` and every other column are written as read. |
| `cleaned` | the dev tiers' query files (`build/benchmark/tier{1,2}_queries.parquet`, rows of the cleaned table peak for peak) | nothing: the file is passed through untouched and named as the file to read. Cleaning is not idempotent: a second pass changes 40 tier-1 and 1 tier-2 query spectra ([`query_state.json`](../results/isomer_rank/query_state.json)). |

**Later stages** take the step's directory (or a cleaned file) as `--spectra` and read it through
`pipeline.spectra.resolve`, which returns the file the record names after checking its SHA-256. The formula scorer
refuses a spectra file other than the one the enumerator read, and the ranking stage one other than the one the chain
read (the isomer stage carries the file's SHA-256 forward in its record).

## The output (contract `spectra/v1`)

Under `--out`:

| file | contents |
|---|---|
| `spectra.parquet` | state `raw` only: the cleaned file, in the input's schema and row order |
| `record.json` | written last: the state; the input (path, SHA-256); the output (`spectra`: the file every later stage reads, `spectra.parquet` beside the record or the input itself; `written`; its SHA-256); the cleaning and `clean.peaks.PARAMS`; the counts (rows, molecules, rows changed by cleaning, emptied by it, without peaks before and after it, peaks in and out); the seconds; the git commit |

```sh
.venv/bin/python -I pipeline/spectra/stage.py --spectra data/competition/test.parquet --state raw --out build/submission/spectra
.venv/bin/python -I pipeline/spectra/stage.py --spectra build/benchmark/tier1_queries.parquet --state cleaned --out build/formula_to_isomer/tier1/spectra
```

## Measured (10 November 2026)

- **On the placeholder test file** (1,213 rows of the `enveda-180` training library, 400 molecules): cleaning changes
  1,132 rows and empties none; 400,707 peaks in, 89,790 out. 1,210 of the 1,213 cleaned rows equal a row of the
  cleaned table's own `enveda-180` copy peak for peak, so the step cleans as the table was cleaned.
- **What reading raw spectra cost the formula stages** (the behaviour of every run until this step, the Kaggle
  submission of 10 November 2026 among them): nothing in aggregate. The answer's formula is first for 173 of the 400
  molecules and among the 20 handed on for 384 either way; the enumerator's output is identical (it reads only the
  precursor and the adduct); the scorer's rank of the answer's formula moves for 7 molecules, first under one reading
  and not the other for 1 each way; no status changes (246 `full`, 154 `short`)
  ([`results/spectra`](../results/spectra/README.md)).
- **On the dev tiers** the step passes the query files through, and the chain's outputs are the same files byte for
  byte as before it existed (the enumerator's parts, the scorer's `scores.parquet`, the isomer stage's two files; the
  `molecules.parquet` files differ in their `seconds` column only).

## Tests

`pipeline/tests/test_spectra.py`: one spectrum cleaned is `clean_peaks` once; a raw file cleaned row for row with its
schema, row order and other columns kept, a merged pair and an emptied row; the record and `resolve`, which refuses a
file changed after the step; a cleaned file passed through untouched. `pipeline/tests/test_isomer_rank.py` runs the
chain on a raw file: `clean_peaks` called once per spectrum with peaks, by this step alone, and every stage's record
naming the cleaned file.
