"""Extra candidate scorers for the tree re-ranker (rankers/README.md): one interface that the benchmark's score tables
(rankers/score.py) and the prediction path (predict/rerank.py's Reranker, run by predict.run and benchmark/baselines.py)
both call, so that a scorer's features are computed by the same code for training and for serving.

A scorer is a module predict/scorers/<name>.py that defines SCORER, an instance of a Scorer subclass. A merge variant
names its scorers in merge_params.json (variants.<method>.rerank.extra = ["<name>", ...]); the re-ranker appends each
scorer's columns, in that order, to predict.rerank.FEATURES, and the variant's model JSON must list exactly those
features.

The contract (what the scorer may read and what it must return):
  - per molecule: its spectra as rows in test.parquet's schema (MoleculeInput.rows: molecule_id, spectrum_id,
    ms2_mzs, ms2_normalized_intensities, precursor_mz, adduct, ionization_mode, collision_energy_ev, instrument_type
    and whatever else the file holds), ALREADY CLEANED the one way the pipeline cleans (clean.peaks and the adduct
    vocabulary; predict.run.scorer_rows): the benchmark's query sets are cleaned, and the prediction path cleans the raw
    test file before a scorer sees it. A scorer must not clean again (a second pass changes some spectra, and then the
    benchmark and Kaggle would differ). Then the candidate keys (S4's first 100, in S4's order) and their SMILES;
  - through Context: the cleaned library (predict.search.Library) with the index of the rows this run may see (in the
    benchmark, the condition's visible rows: a scorer must never read a library row outside `visible`), the pool's
    SMILES lookup, the worker budget and a logger;
  - per candidate, the tier the list holds it in (MoleculeInput.tier_b: the `tier_b` feature as the benchmark's tables
    and the serving path's feature matrix hold it, so that a regrouped table's retiered answer is a tier-B row to a
    scorer too);
  - a matrix scorer (one that sets `matrix_inputs`, a tuple of column names of the re-ranker's matrix: FEATURES or
    columns of scorers that come before it in the variant's rerank.extra) gets those columns of its molecule's rows as
    MoleculeInput.matrix (len(keys), len(matrix_inputs)), from the feature matrix assembled so far on the prediction
    path (predict.rerank.Reranker.extra_features) and from the candidate table and the earlier scorers' score tables on
    the table path (rankers/score.py), so that both compute on the same columns (predict/scorers/gate.py);
  - nothing about the answer, the benchmark's labels or the condition's name beyond what Context carries.
  It returns, per molecule, a float array of shape (len(keys), len(columns)), rows in the order of `keys`; NaN where a
  value does not exist (the trees route NaN as they learned to). Values may depend on the whole candidate set of the
  molecule (ranks, gaps to the best, z-scores within the set), never on the order of `keys`.
"""
from __future__ import annotations

import glob
import importlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np



@dataclass
class MoleculeInput:
    """One molecule's inputs: its cleaned spectra (a pandas DataFrame in test.parquet's schema; see the module's
    docstring), the candidate keys in S4's order and their SMILES (aligned with keys), and `tier_b`: each candidate's
    tier as the list holds it (aligned with keys: 1.0 for a tier-B row, 0.0 for tier A; the `tier_b` feature of
    predict.rerank.FEATURES, which a regrouped table sets to 1.0 for a retiered answer), or None when the caller does
    not know it. A scorer that reads the pool's per-row evidence (predict/scorers/poolprior.py) must read it: a row the
    list holds as tier B carries no flag, whatever the pool says of its key. `matrix`: for a matrix scorer only, the
    columns it names (Scorer.matrix_inputs) of the rows, aligned with keys; None for every other scorer."""
    molecule_id: str
    rows: object  # pandas.DataFrame
    keys: list[str]
    smiles: list[str]
    tier_b: object = None  # a sequence aligned with keys, or None
    matrix: object = None  # a matrix scorer's columns (Scorer.matrix_inputs) of the rows, (len(keys), k), or None


@dataclass
class Context:
    """What a scorer may read besides the molecules' own inputs.

    mode       "serve" (predict.run, the Kaggle kernel, benchmark/baselines.py's end-to-end run) or "benchmark" (the
               score tables of rankers/score.py)
    library    the cleaned library (predict.search.Library) or None when the scorer does not ask for it (uses_library)
               or the variant runs without a library
    index      Library.index over the rows this run may see (None: no library)
    visible    boolean mask over the library's rows that `index` was built from (None: every row)
    smiles_of  candidate key -> SMILES (the pool's lookup)
    key        a hashable that changes whenever the visible library changes (a scorer may cache per key)
    """
    mode: str
    library: object | None = None
    index: dict | None = None
    visible: np.ndarray | None = None
    smiles_of: Callable[[str], str] | None = None
    processes: int = 1
    log: Callable[[str], None] = print
    key: object = None
    extra: dict = field(default_factory=dict)


class Scorer:
    """Base class. Subclasses set `name` and `columns` (each column named f"{name}_..."), may set `uses_library`, and
    implement `score`; `prepare` loads models once (it is called before every `score` with the run's Context and must
    be cheap when nothing changed)."""
    name: str = ""
    columns: tuple[str, ...] = ()
    uses_library: bool = False
    version: str = "0"  # bump when the scores change, so that cached score tables can be told apart
    matrix_inputs: tuple[str, ...] = ()  # a matrix scorer's columns of the re-ranker's matrix (MoleculeInput.matrix); () for every other

    def prepare(self, ctx: Context) -> None:
        pass

    def score(self, molecules: list[MoleculeInput], ctx: Context) -> dict[str, np.ndarray]:
        raise NotImplementedError


def load(name: str) -> Scorer:
    """The SCORER of predict/scorers/<name>.py, checked against the contract's naming rules."""
    mod = importlib.import_module(f"predict.scorers.{name}")
    s = getattr(mod, "SCORER", None)
    if not isinstance(s, Scorer):
        raise TypeError(f"predict.scorers.{name} has no SCORER (a predict.scorers.Scorer instance)")
    if s.name != name:
        raise ValueError(f"predict.scorers.{name}: SCORER.name is {s.name!r}")
    if not s.columns or any(not c.startswith(f"{name}_") for c in s.columns) or len(set(s.columns)) != len(s.columns):
        raise ValueError(f"predict.scorers.{name}: columns must be non-empty, distinct and prefixed {name}_")
    return s


def check_output(s: Scorer, molecules: list[MoleculeInput], out: dict) -> dict[str, np.ndarray]:
    """The scorer's output, validated: one float64 array of shape (len(keys), len(columns)) per molecule."""
    res = {}
    for m in molecules:
        a = np.asarray(out.get(m.molecule_id), np.float64)
        if a.shape != (len(m.keys), len(s.columns)):
            raise ValueError(f"scorer {s.name}: molecule {m.molecule_id} returned shape {a.shape}, expected {(len(m.keys), len(s.columns))}")
        res[m.molecule_id] = a
    return res


def find_input(pattern: str, local: str | os.PathLike | None = None) -> Path | None:
    """A file a scorer ships outside code.zip (model weights, tables): `local` when it exists (the laptop: a path
    under build/rankers/<name>/), else the first match of `pattern` (a glob relative to any dataset) under
    $KAGGLE_ROOT/input (the kernel and the dry run). None when neither exists."""
    if local is not None and Path(local).exists():
        return Path(local)
    from predict.paths import active
    if active():
        raise FileNotFoundError(f"lab asset missing: {local}; place it under --input-root (Kaggle fallback is disabled)")
    root = Path(os.environ.get("KAGGLE_ROOT", "/kaggle")) / "input"
    hits = sorted(glob.glob(str(root / "**" / pattern), recursive=True), key=len)
    return Path(hits[0]) if hits else None
