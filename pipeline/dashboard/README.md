# The query dashboard

A local web page to read what the pipeline guesses for one query. Choose an evaluation dataset and a query. The page
shows the 25 guesses in the order Kaggle sees. Each guess has its structure, its score split into terms, its share,
what the ranker and the library saw of it, and how close it is to the answer. For the selected guess it shows the
query spectra, GLACIER's simulation and the guess's reference spectra.

It is a viewer. It does not change the pipeline's output, and nothing in it fits or chooses anything. It shows the
answers, so the usual rules hold: look at the external-check fold (CASMI 2022 transfer, CASMI 2017), and never tune on
it ([AGENTS.md](../../AGENTS.md)).

## Run it

```sh
# once per dataset (about 3 minutes for Public natural products, under 30 s for the small ones)
.venv/bin/python -I pipeline/evaluation/answers_at_places_2_to_25/closeness.py --processes 12 --out build/dashboard/training_molecules
.venv/bin/python -I pipeline/dashboard/prepare.py [DATASET ...] --processes 16

# the page, on this box only (127.0.0.1)
.venv/bin/python -I pipeline/dashboard/server.py --port 8765
```

From your laptop, forward the port over SSH, then open `http://localhost:8765`:

```sh
ssh -N -L 8765:localhost:8765 <the box>
```

`prepare.py` writes `build/dashboard/<dataset>/` of this checkout. The server reads only those tables and the shared
reference spectra (`build/isomer_rank/reference/` of the main checkout), so it keeps working after the runs it was
prepared from are removed. The page loads Plotly from the installed Python package and nothing from the internet.

## What it reads

[`inputs/remote_box.json`](inputs/remote_box.json) names one ranking-stage run per dataset: the default set of weights
(`ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable`), the library off, the
three-spectrum view. These runs were made on the branch `read-water-final30b` (21 November 2026), and they are in that
branch's worktree. Everything else comes from each run's `record.json`: the candidates, the query spectra, GLACIER's
stores, and the formula-only run with the query's own twins hidden beside the candidates, which holds the library
cosines. The answers, folds and population come from the evaluation datasets (`pipeline/evaluation/catalog.py`).

**GNPS timsTOF stress is not here**: the default set has no run of it. To add it, run the stage on it and add the run
to the inputs file.

## What the page shows

**The order is Kaggle's**: the library on, with the query's own reference spectra (its twins) hidden so that the
answer cannot match itself. Candidates whose library cosine is 0.7 or more go first, by that cosine. Every other
candidate follows in the library-off order, by score. `prepare.py` rebuilds this order from the two runs and checks the
answer's place against the default set's reading, molecule by molecule. It stops on any difference except one: an exact
tie of library cosines. The stage breaks that tie by the set's score, and so does the page. The reading breaks it by
the formula-only set's order. Two molecules of Public natural products differ for this reason (in `record.json`).

**The stage writes only each query's first 100 candidates** (its order with the library off). This has three effects
on the page:

- A candidate past those 100 that the library promotes stands among the first places, with no score of the default set
  ("score not written").
- An answer past those 100 is pinned below the 25 guesses with its structure and facts, but with no score.
- The share is a softmax of the score over the 100 written candidates. It reads like a probability, but it overstates
  a guess's share of all the candidates.

**The score terms** are the stage's term columns. The prior is split in two:

- the literature part: λ × (log(1 + PubMed count) + log(1 + patent count));
- the rest: the class share, natural-product-likeness, npflag and npobt.

The fragment term is f × frag + l × loss: the stage does not write the two apart. GLACIER's, the fragment and the
analogue terms apply only to each query's first 100 candidates by the ranker's score.

**Seen before**: in the competition's train file; the ranker trained on measured spectra of it; `sim50` and `sim67`
saw GLACIER's simulations of it; its reference spectra by adduct; the nearest structure in each of the ranker's two
training lists, by Tanimoto similarity (Morgan, radius 2, 2,048 bits; `closeness.py`'s lists).

**The spectra**: the selected query spectrum, alone and mirrored against GLACIER's [M+H]+ simulation at 35 eV and
against one of the guess's reference spectra. The GLACIER note gives the cosine as GLACIER's term computes it. The
reference note gives the library cosine as the stage computes it: the mean, over the query spectra, of the best visible
reference cosine of each. Matched peaks are coloured. A check of 80 guesses found the GLACIER cosines equal to the
stage's term, and a check of 286 guesses found the library cosines equal to the stage's.

**Keys**: ↑ and ↓ move between guesses; `[` and `]` move between the queries of the filtered list. The address holds
the dataset, the query and the guess, so a link opens the same view.

## Files

| File | What it does |
|---|---|
| `prepare.py` | the tables of one dataset: the order, the guesses and their facts, the queries, the spectra, GLACIER's simulations of the guesses, the hidden twins; `record.json` last |
| `server.py` | the page and its data (the standard library's HTTP server): the tables, the structure drawings (RDKit), GLACIER's and the reference spectra against the query spectra |
| `static/` | the page: `index.html`, `app.js`, `style.css` |
| `inputs/remote_box.json` | the runs to read, one per dataset |

Tests: `pipeline/tests/test_dashboard.py` (the order against `score.order`, the nearest search against
`closeness.nearest`, the server's helpers).
