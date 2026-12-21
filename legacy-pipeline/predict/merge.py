"""The merge: the library search's hits and the class-2 ranker's pool window in one ranked list per molecule
(docs/merges/merge_build.md, section 1; the structure of docs/merges/merge_experiments.md, section 1, with step 3 the cutoff rule on
the mean cosine, `R1_mean` in results/merge/README.md). The parameters are predict/merge_params.json, read once.

Per molecule:
  1. queries      two views of each cleaned spectrum: the library search's sparse vector (predict.search.queries) and
                  the ranker's input dict (mz, it, precursor, adduct, instrument, energies; ranker.score.load_queries)
  2. mass         the consensus neutral mass, the median over the molecule's spectra (predict.methods.rank)
  3. hits         library_hits: per library molecule with a visible same-adduct row within `library_ppm` of a query
                  spectrum, the mean over the query spectra that have a row of it of each spectrum's best cosine (a
                  spectrum with a row and a cosine of 0 counts as 0; a spectrum without a row is left out), plus the best
                  cosine and the counts. This is benchmark/merge_features.py's library_side and
                  benchmark/merge_sweeps.py's with_library_score(..., "mean") (sum_cosine / n_spectra_rows), row for row
  4. the window   the pool rows within `window_ppm` of the mass that have a structure embedding: tier A from the
                  precomputed embeddings (predict.ranker.RankerScorer), tier B read through pool/windows.py, fingerprinted
                  and embedded by the structure encoder in groups of consecutive masses (benchmark/merge_features_ab.py's
                  pass), rounded to float16 like the precomputed file
  4b. tier C      a variant with a `tier_c` block (results/rankers/tierc/README.md): the rows of its tier-C table
                  (TierC: structures in no pool row, one per metric key) within `window_ppm` of the mass join the main
                  window, fingerprinted and embedded on the fly as tier B's are, their combined score times the block's
                  factor, under the candidate key TIER_C_PREFIX + the metric key; the fill windows hold none. A tier-C row
                  enters S4's order like any undocumented row (pop 0) and reads as tier A in the re-ranker's features
                  (tier_b 0, tier_factor 1). Without the block nothing changes
  5. scores       one cosine per spectrum and candidate, combined by the adduct-weighted mean sum(w_a s) / sum(w_a)
                  (an adduct outside the table gets `default_adduct_weight` and a log line)
  6. the prior    tier-B candidates' combined scores multiplied by `tier_prior`
  6b. documents   merge_prior only (docs/merges/merge_prior.md): the window's order score is z(score) + prior_weight * pop, z
                  standardising the combined scores (after the tier prior) over the molecule's whole window
                  (standardise: the sample standard deviation, 0 for a window of one or a flat one) and pop =
                  log1p(pmid_count) + log1p(patent_count) of the candidate's pool row (PoolCounts; missing as 0)
  7. the order    hits whose mean cosine reaches `cutoff`, by mean cosine descending (ties by key); then the window by
                  combined score (merge_prior: its order score) descending (ties by key); then the remaining hits by
                  mean cosine; a key listed once, at its first position (so a hit that is also a window candidate sits at
                  the better of its two positions); cut at MAX_GUESSES
  8. the fill     when the list is shorter, the `fill_ppm` window's candidates not yet listed, by combined score (tier B
                  with the prior; merge_prior: by the fill window's own order score); an empty list becomes the fallback
                  guess through predict.methods.guesses. A variant with `window_ppm_A` reads tier A's window at that
                  width inside the order (the fill fix of docs/merges/merge_prior.md)
  6c. formulas    a variant with a `formula_order` block ({"weight": w, "score": "llr" | "explained" | "precision", "by":
                  "rows" | "formulas"}; results/rankers/formula/README.md) adds w * z(the score of each row's formula) to
                  step 6b's order score over the main window, z over the window's rows or its distinct formulas
                  (predict.formula.order_term), the score that of
                  predict/formula.py: how well the subformulae of the row's formula (its heavy-atom composition from
                  the SMILES, its hydrogens from the pool's exact mass) explain the molecule's fragment peaks under
                  each spectrum's adduct, computed once per distinct formula of the window. The fill window keeps
                  step 6b's order. Without the block nothing changes
  9. variants     merge (S0: tiers A and B), merge_tierA (S1: tier A), merge_nolib (S3: no library), merge_random (S2:
                  tier A, the window in one seeded permutation per molecule from default_rng(seed) consumed in molecule
                  order as formula_random does, the fill's candidates in a permutation from default_rng(fill_seed)
                  consumed the same way), merge_prior (S4: S0 with step 6b), merge_rerank (S5: S4's order read to 100
                  and re-ranked by predict/rerank.py's trees). Forbidden keys (the benchmark's class 3)
                  are never proposed. side_spec says which ranker side (MergeRanker.for_variant) a variant needs.

Only the best KEEP candidates of a window (by its order score, computed over the whole window) are kept per molecule;
a list that would need more raises rather than guess. torch, RDKit and the ranker package are imported only through
the scorer, so this module itself needs numpy (and pyarrow to read the pool's counts).
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from predict.search import Library, neutral_mass, similarities
from predict.submission import MAX_GUESSES

PARAMS_PATH = Path(__file__).resolve().parent / "merge_params.json"
VARIANTS = tuple(json.loads(PARAMS_PATH.read_text())["variants"])  # every variant of merge_params.json is a method (rankers/README.md)
KEEP = 100  # window candidates kept per molecule, best first: the 25 slots after promoted hits and forbidden keys
FILL_BELOW = 2 * MAX_GUESSES  # a fill window is computed for molecules whose window holds fewer candidates than this
GROUP_ROWS = 200_000  # tier-B rows embedded at once (about 0.8 GB of float32 vectors at 1,024 dimensions)


@lru_cache(maxsize=None)
def _read_params(path: str) -> dict:
    return json.loads(Path(path).read_text())


def load_params(path=None) -> dict:
    """The merge's parameters (predict/merge_params.json by default), read once per path."""
    return _read_params(str(Path(path or PARAMS_PATH).resolve()))


def variant_config(variant: str, params: dict) -> dict:
    if variant not in params["variants"]:
        raise ValueError(f"unknown merge variant {variant!r}; one of {sorted(params['variants'])}")
    return params["variants"][variant]


# ------------------------------------------------------------------------------------------------------- the library

@dataclass(frozen=True)
class Hit:
    """One library molecule's evidence for one query molecule."""
    mean: float  # the mean over the query spectra with a row of the molecule of each spectrum's best cosine
    best: float  # the best cosine over the query spectra
    n_rows: int  # query spectra with a visible same-adduct row of the molecule in their window
    n_matching: int  # query spectra whose best cosine to the molecule is above 0


def library_hits(specs: list, lib: Library, index: dict, ppm: float, forbidden=frozenset(), keep=None) -> dict[str, Hit]:
    """The library hits of one molecule. `specs` are predict.search.queries entries, `index` the visible library's index;
    `forbidden` keys are left out, and so are keys not in `keep` when given (the keys the pool has a SMILES for)."""
    count, best, matching, total = defaultdict(int), defaultdict(float), defaultdict(int), defaultdict(float)
    for a, mz, qv, qn, (qm, qi) in specs:
        rows = Library.window(index, a, mz, ppm)
        if len(rows) == 0:
            continue
        sims = similarities(lib, rows, qv, qn, qm, qi)
        spec_best: dict[str, float] = {}
        for r, c in zip(rows, sims):
            k = lib.molecule_key[r]
            if c > spec_best.get(k, -1.0):
                spec_best[k] = float(c)
        for k, c in spec_best.items():
            if k in forbidden:
                continue
            count[k] += 1
            total[k] += c
            if c > best[k]:
                best[k] = c
            if c > 0:
                matching[k] += 1
    return {k: Hit(total[k] / count[k], best[k], count[k], matching[k]) for k in count if keep is None or k in keep}


# --------------------------------------------------------------------------------------------------------- the ranker

_UNWEIGHTED: set = set()


def adduct_weights(adducts, params: dict, log=print) -> np.ndarray:
    """(n,) float32 weights of a molecule's spectra by adduct; all 1 when the combine is the plain mean."""
    if params["combine"] == "mean":
        return np.ones(len(adducts), np.float32)
    if params["combine"] != "weighted_mean":
        raise ValueError(params["combine"])
    table, default = params["adduct_weights"], float(params["default_adduct_weight"])
    out = []
    for a in adducts:
        if a not in table and a not in _UNWEIGHTED:
            _UNWEIGHTED.add(a)
            log(f"merge: adduct {a} is outside the weight table; weight {default}")
        out.append(float(table.get(a, default)))
    return np.array(out, np.float32)


def combine(sims: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """(n_spectra, k) cosines -> (k,) float64 scores, the weighted mean (benchmark/merge_features_ab.py's arithmetic)."""
    return (weights @ sims / weights.sum()).astype(np.float32).astype(np.float64)


def best_first(keys, scores: np.ndarray, keep: int | None = None) -> np.ndarray:
    """Positions of the candidates by score descending, ties by key; at most `keep`."""
    o = np.lexsort((np.asarray(keys).astype(str), -np.asarray(scores, np.float64))) if len(keys) else np.zeros(0, np.int64)
    return o if keep is None else o[:keep]


# ------------------------------------------------------------------------------------------- the documentation prior

COUNT_COLUMNS = ("pmid_count", "patent_count")
TAXA_COLUMN = "n_taxa"  # the re-ranker's (merge_rerank) organism count; not part of pop
SD_MIN = 1e-9  # a window whose scores vary less than this is flat: z is 0 for every candidate


class PoolCounts:
    """The documentation prior's evidence per pool key (docs/merges/merge_prior.md): pop = log1p(pmid_count) +
    log1p(patent_count), the PubMed articles and the patents PubChem links to the structure (the pool's columns, from
    PubChem and PubChemLite). A key without a row counts 0, as does a null or negative count; only the keys with a count
    above 0 are held (2.4 M of the pool's 93 M). `taxa`, when given (the pool's n_taxa, read by the re-ranker of
    merge_rerank), is held the same way: a key is kept when any of its counts is above 0, and pop does not use it."""

    def __init__(self, keys, pmid, patent, taxa=None):
        pmid = np.clip(np.nan_to_num(np.asarray(pmid, np.float64)), 0, None)
        patent = np.clip(np.nan_to_num(np.asarray(patent, np.float64)), 0, None)
        taxa = None if taxa is None else np.clip(np.nan_to_num(np.asarray(taxa, np.float64)), 0, None)
        keep = (pmid > 0) | (patent > 0) | (taxa > 0 if taxa is not None else False)
        self.keys = np.asarray(keys, object)[keep]
        self.pmid, self.patent = pmid[keep].astype(np.int64), patent[keep].astype(np.int64)
        self.taxa = None if taxa is None else taxa[keep].astype(np.int64)
        self.values = np.log1p(self.pmid) + np.log1p(self.patent)
        self._row = dict(zip(self.keys, range(len(self.keys))))
        if len(self._row) != len(self.keys):
            raise ValueError("the counts hold a key twice")

    def __len__(self) -> int:
        return len(self.keys)

    def rows(self, keys) -> np.ndarray:
        get = self._row.get
        return np.fromiter((get(k, -1) for k in keys), np.int64, len(keys))

    def pop(self, keys) -> np.ndarray:
        """(n,) float64: pop of each key, 0 for a key without counts."""
        rows = self.rows(keys)
        out = np.zeros(len(rows))
        ok = rows >= 0
        out[ok] = self.values[rows[ok]]
        return out

    def parts(self, keys) -> np.ndarray:
        """(n, 3) float64: log1p(pmid_count), log1p(patent_count) and log1p(n_taxa) of each key (0 without counts); raises
        when the counts were read without n_taxa."""
        if self.taxa is None:
            raise ValueError("the counts hold no n_taxa: the re-ranker needs a pool or a pool_counts.parquet with the n_taxa column")
        rows = self.rows(keys)
        out = np.zeros((len(rows), 3))
        ok = rows >= 0
        r = rows[ok]
        out[ok] = np.column_stack([np.log1p(self.pmid[r]), np.log1p(self.patent[r]), np.log1p(self.taxa[r])])
        return out

    @classmethod
    def read(cls, path, tiers: str | None = None, log=None) -> "PoolCounts":
        """From a parquet file with `molecule_key`, `pmid_count` and `patent_count` (and `n_taxa`, read when present): the
        pool itself (build/pool/pool.parquet, read row group by row group; only the rows of `tiers` when it has a `tier`
        column and `tiers` is given) or a pool_counts.parquet written by `write`. Raises when the columns are missing."""
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
        t0 = time.time()
        f = pq.ParquetFile(path)
        names = f.schema_arrow.names
        missing = [c for c in ("molecule_key", *COUNT_COLUMNS) if c not in names]
        if missing:
            raise ValueError(f"{path} has no column {missing}: the documentation prior needs the pool's counts (a pool_counts.parquet)")
        by_tier = bool(tiers) and "tier" in names
        with_taxa = TAXA_COLUMN in names
        cols = ["molecule_key", *COUNT_COLUMNS] + ([TAXA_COLUMN] if with_taxa else []) + (["tier"] if by_tier else [])
        keys, pmid, patent, taxa = [], [], [], []
        for i in range(f.num_row_groups):
            t = f.read_row_group(i, columns=cols)
            p = pc.fill_null(t.column("pmid_count"), 0).to_numpy(zero_copy_only=False)
            q = pc.fill_null(t.column("patent_count"), 0).to_numpy(zero_copy_only=False)
            x = pc.fill_null(t.column(TAXA_COLUMN), 0).to_numpy(zero_copy_only=False) if with_taxa else None
            keep = (p > 0) | (q > 0) | ((x > 0) if with_taxa else False)
            if by_tier:
                keep &= pc.is_in(t.column("tier"), value_set=pa_strings(sorted(set(tiers)))).to_numpy(zero_copy_only=False)
            idx = np.flatnonzero(keep)
            keys.extend(t.column("molecule_key").take(idx).to_pylist())
            pmid.append(p[idx])
            patent.append(q[idx])
            if with_taxa:
                taxa.append(x[idx])
        cat = lambda v: np.concatenate(v) if v else []  # noqa: E731
        out = cls(keys, cat(pmid), cat(patent), cat(taxa) if with_taxa else None)
        if log:
            log(f"pool counts {Path(path).name}{' tiers ' + tiers if by_tier else ''}: {len(out):,} keys with a PubMed or patent count"
                f"{' or taxa' if with_taxa else ''} ({time.time() - t0:.1f} s)")
        return out

    def write(self, path) -> None:
        """pool_counts.parquet: molecule_key, pmid_count, patent_count (and n_taxa when held) of the keys held."""
        import pyarrow as pa
        import pyarrow.parquet as pq
        cols = {"molecule_key": pa.array(list(self.keys), pa.string()), "pmid_count": pa.array(self.pmid, pa.int64()),
                "patent_count": pa.array(self.patent, pa.int64())}
        if self.taxa is not None:
            cols[TAXA_COLUMN] = pa.array(self.taxa, pa.int64())
        pq.write_table(pa.table(cols), path, compression="zstd")


def pa_strings(values):
    import pyarrow as pa
    return pa.array(list(values), pa.string())


def standardise(scores) -> np.ndarray:
    """z of a window's scores: (s - mean) / sd with the sample standard deviation (ddof 1, as docs/merges/merge_prior.md's
    measurement computed it); 0 for every candidate when the window holds one candidate or its scores do not vary."""
    s = np.asarray(scores, np.float64)
    if len(s) < 2:
        return np.zeros(len(s))
    sd = float(s.std(ddof=1))
    if not sd > SD_MIN:
        return np.zeros(len(s))
    return (s - s.mean()) / sd


def prior_scores(scores, keys, counts: PoolCounts, weight: float) -> np.ndarray:
    """The window's order under the documentation prior: z(scores) + weight * pop(keys), z over the whole window."""
    return standardise(scores) + float(weight) * counts.pop(keys)


def formula_window(comps, masses, spectra, score: str, by: str = "rows") -> dict:
    """Step 6c's evidence of one window (predict.formula.window_table) for the rows' compositions and pool masses and
    the molecule's spectra ((mz, it, precursor m/z, adduct) tuples), plus "z": the term the order adds per unit of
    weight (predict.formula.order_term of `score`, standardised `by` rows or formulas)."""
    from predict import formula as F
    tab = F.window_table(comps, masses, F.spectra_of_specs(spectra or []), score)
    tab["z"] = F.order_term(tab["row_scores"][:, F.SCORES.index(score)], tab["index"], by)
    return tab


@dataclass
class MoleculeQuery:
    """One molecule as the ranker sees it."""
    molecule_id: str
    mass: float  # the consensus neutral mass
    vectors: np.ndarray  # (n, d) spectrum embeddings
    weights: np.ndarray  # (n,) adduct weights
    spectra: list | None = None  # every spectrum's (mz, it, precursor m/z, adduct), for a formula order (predict/formula.py)


@dataclass
class Ranked:
    """A ranked key sequence; `complete` is False when candidates beyond the kept ones exist."""
    keys: list
    complete: bool = True


@dataclass
class Window:
    """A molecule's window, best first: at most KEEP keys with their scores (tier-B scores with the prior) and tiers,
    the number of candidates in the whole window, and (for the random variant) every key in pool order."""
    keys: np.ndarray
    scores: np.ndarray
    tiers: np.ndarray
    size: int
    pool_keys: np.ndarray | None = None
    detail: dict | None = None  # the re-ranker's (MergeRanker with detail=True): see MergeRanker.windows

    def ranked(self) -> Ranked:
        return Ranked(list(self.keys), len(self.keys) == self.size)


def empty_window() -> Window:
    return Window(np.zeros(0, object), np.zeros(0), np.zeros(0, "U1"), 0, np.zeros(0, object))


EMPTY_C = (np.zeros(0, object), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, object))  # a window without tier-C rows (step 4b)


PRECURSOR_CALIBRATION = "precursor_calibration"  # a top-level params key (default absent): calibration_spec's block


def _bands(bands, what: str) -> tuple:
    if not bands:
        raise ValueError(f"precursor calibration {what}: at least one band [lo, hi, ppm]")
    out = tuple((float(lo), float(hi), float(ppm)) for lo, hi, ppm in bands)
    for lo, hi, ppm in out:
        if not (0 <= lo < hi) or not np.isfinite(ppm) or abs(ppm) > 100:
            raise ValueError(f"precursor calibration band {(lo, hi, ppm)} ({what}): 0 <= lo < hi, a finite ppm within 100")
    return out


def calibration_spec(block: dict | None) -> tuple | None:
    """A precursor calibration (step 2; results/rankers/window/README.md): {"instrument", "bands": [[lo, hi, ppm], ...],
    optionally "by_adduct": {adduct: [[lo, hi, ppm], ...]}}. A spectrum of `instrument` has its measured precursor m/z
    corrected by the ppm of the band [lo, hi) it falls in (m/z times 1 - ppm 1e-6), the bands of its adduct when
    by_adduct names it, else "bands"; a value outside every band of its table is left as it is. None without a block."""
    if block is None:
        return None
    if set(block) - {"instrument", "bands", "by_adduct"} or {"instrument", "bands"} - set(block) or not isinstance(block["instrument"], str):
        raise ValueError(f"precursor calibration {block}: {{instrument, bands: [[lo, hi, ppm], ...], by_adduct?: {{adduct: bands}}}}")
    by_adduct = {a: _bands(b, a) for a, b in (block.get("by_adduct") or {}).items()}
    return (block["instrument"], _bands(block["bands"], "bands"), by_adduct)


def calibrated_precursor(mz: float, instrument, adduct, spec: tuple | None) -> float:
    """`mz` corrected by the calibration `spec` (calibration_spec) when the spectrum's instrument is its instrument and
    `mz` falls in one of the bands of its adduct's table (else the general bands); `mz` itself otherwise."""
    if spec is None or instrument != spec[0]:
        return mz
    for lo, hi, ppm in spec[2].get(adduct, spec[1]):
        if lo <= mz < hi:
            return mz * (1.0 - ppm * 1e-6)
    return mz


def with_calibration(params: dict, block: dict | None) -> dict:
    """A copy of `params` with the precursor calibration `block` (None: without one), as with_formula_order: the
    benchmark builds tables with a calibration without registering it (benchmark/rerank_features.py --calibration)."""
    import copy
    out = copy.deepcopy(params)
    if block is None:
        out.pop(PRECURSOR_CALIBRATION, None)
    else:
        calibration_spec(block)
        out[PRECURSOR_CALIBRATION] = copy.deepcopy(block)
    return out


def with_adduct_weights(params: dict, weights: dict | None) -> dict:
    """A copy of `params` whose adduct_weights take the values of `weights` ({adduct: weight}; None: unchanged), the
    other adducts' weights as they are, as with_formula_order: the benchmark builds tables with other weights without
    registering them (benchmark/rerank_features.py --adduct-weight)."""
    import copy
    out = copy.deepcopy(params)
    from clean.adducts import ADDUCTS
    for adduct, w in (weights or {}).items():
        if adduct not in ADDUCTS or not np.isfinite(float(w)) or not (0 <= float(w) <= 10):
            raise ValueError(f"adduct weight {adduct}={w}: a known adduct and a finite weight within [0, 10]")
        out["adduct_weights"][adduct] = float(w)
    return out


def molecule_query(molecule_id: str, specs: list[dict], vectors: np.ndarray, params: dict, log=print) -> MoleculeQuery:
    """`specs`: the ranker's dicts of one molecule's usable spectra, `vectors` their embeddings. The mass is over every
    spectrum (each spectrum's precursor calibrated first when `params` has a precursor calibration; the spectra
    themselves are untouched); the scores are over the spectra with peaks (all of them when none has a peak)."""
    cal = calibration_spec(params.get(PRECURSOR_CALIBRATION))
    mass = float(np.median([neutral_mass(calibrated_precursor(s["precursor"], s.get("instrument"), s["adduct"], cal), s["adduct"]) for s in specs]))
    has_peaks = np.array([len(s["mz"]) > 0 for s in specs])
    use = has_peaks if has_peaks.any() else np.ones(len(specs), bool)
    return MoleculeQuery(molecule_id, mass, np.asarray(vectors, np.float32)[use], adduct_weights([s["adduct"] for s, u in zip(specs, use) if u], params, log),
                         [(s["mz"], s["it"], s["precursor"], s["adduct"]) for s in specs])


def formula_spec(block: dict | None) -> tuple | None:
    """A variant's formula order (step 6c) as ("formula", weight, score, by), None without the block: `score` one of
    predict.formula.SCORES (default llr), `by` what its z standardises over, the window's rows or its distinct formulas
    (predict.formula.order_term; default rows)."""
    if block is None:
        return None
    from predict.formula import BY, SCORES
    w, score, by = float(block["weight"]), str(block.get("score", "llr")), str(block.get("by", "rows"))
    if score not in SCORES or by not in BY or not np.isfinite(w) or set(block) - {"weight", "score", "by"}:
        raise ValueError(f"formula_order {block!r}: a finite weight, a score among {SCORES}, by one of {BY}, nothing else")
    return ("formula", w, score, by)


def with_formula_order(params: dict, variant: str, block: dict | None) -> dict:
    """A copy of `params` whose `variant` has the formula order `block` (None: without one): the benchmark builds a
    variant's tables under another order without registering it (benchmark/rerank_features.py --formula-weight)."""
    import copy
    out = copy.deepcopy(params)
    cfg = variant_config(variant, out)
    if block is None:
        cfg.pop("formula_order", None)
    else:
        formula_spec(block)
        cfg["formula_order"] = dict(block)
    return out


def side_spec(cfg: dict) -> tuple:
    """What a variant asks of the ranker's side: its pool tiers, its documentation prior's weight (None: the window in
    the ranker's score order) and its tier-A window in ppm (None: `window_ppm`, as for tier B); a variant with a
    formula order (step 6c) adds its formula_spec, and a variant with a tier-C block (step 4b) its tier_c_spec, after
    them (every other variant's spec is as before)."""
    base = (cfg["tiers"], (float(cfg["prior_weight"]) if cfg["order"] == "prior" else None), cfg.get("window_ppm_A"))
    f = formula_spec(cfg.get("formula_order"))
    c = tier_c_spec(cfg.get(TIER_C_BLOCK))
    shift = window_shift(cfg)
    return base + ((f,) if f is not None else ()) + ((c,) if c is not None else ()) + ((("shift", shift),) if shift else ())


def window_shift(cfg: dict) -> float:
    """A variant's `window_shift_ppm` (step 4; default 0): every window of a molecule is drawn around its consensus mass
    times (1 + shift 1e-6) instead of the mass itself, so that a window of w ppm spans [shift - w, shift + w] ppm of the
    mass; the features (mass_error_ppm, the fill rule) keep the mass. Built for benchmark/rerank_features.py
    --window-shift-ppm (results/rankers/window/README.md: the precursor masses of the tier-1 spectra read high)."""
    shift = float(cfg.get("window_shift_ppm", 0.0) or 0.0)
    if not np.isfinite(shift) or abs(shift) > 100:
        raise ValueError(f"window_shift_ppm {shift}: a finite shift within 100 ppm")
    return shift


def with_window(params: dict, variant: str, window: dict) -> dict:
    """A copy of `params` with the windows of `window` ({"window_ppm", "fill_ppm", "window_ppm_A", "window_shift_ppm"};
    a missing or None key keeps the value), the first two at the top level, the others in `variant`, as
    with_formula_order: the benchmark builds a variant's tables with other windows without registering them
    (benchmark/rerank_features.py --window-ppm, --fill-ppm, --window-ppm-a, --window-shift-ppm)."""
    import copy
    if set(window) - {"window_ppm", "fill_ppm", "window_ppm_A", "window_shift_ppm"}:
        raise ValueError(f"window {sorted(window)}: window_ppm, fill_ppm, window_ppm_A and window_shift_ppm")
    out = copy.deepcopy(params)
    cfg = variant_config(variant, out)
    for key in ("window_ppm", "fill_ppm"):
        if window.get(key) is not None:
            if not (0 < float(window[key]) <= 100):
                raise ValueError(f"{key} {window[key]}: a width within 100 ppm")
            out[key] = float(window[key])
    if window.get("window_ppm_A") is not None:
        if not (0 < float(window["window_ppm_A"]) <= 100):
            raise ValueError(f"window_ppm_A {window['window_ppm_A']}: a width within 100 ppm")
        cfg["window_ppm_A"] = float(window["window_ppm_A"])
    if window.get("window_shift_ppm") is not None:
        cfg["window_shift_ppm"] = float(window["window_shift_ppm"])
        window_shift(cfg)
    if out["fill_ppm"] < out["window_ppm"]:
        raise ValueError(f"fill_ppm {out['fill_ppm']} below window_ppm {out['window_ppm']}")
    return out


# ------------------------------------------------------------------------------------------------------------- tier C

TIER_C_BLOCK = "tier_c"  # a variant's tier C (step 4b): {"table": a glob within its dataset, "local": the dataset's directory, "factor": g_C}
TIER_C_PREFIX = "tc:"  # a tier-C row's candidate key: this prefix and the row's metric key (never a pool key, which the benchmark's class 3 may forbid)


def tier_c_spec(block: dict | None) -> tuple | None:
    """A variant's tier-C block (step 4b) as ("tier_c", factor), None without one; checks the block."""
    if block is None:
        return None
    if not isinstance(block, dict) or "table" not in block or set(block) - {"table", "local", "factor"}:
        raise ValueError(f"tier_c {block!r}: table (a glob within its dataset), local (the dataset's directory) and factor, nothing else")
    f = float(block.get("factor", 1.0))
    if not np.isfinite(f) or f <= 0:
        raise ValueError(f"tier_c factor {f}: finite and above 0")
    return ("tier_c", f)


def with_tier_c(params: dict, variant: str, block: dict | None) -> dict:
    """A copy of `params` whose `variant` has the tier-C block `block` (None: without one), as with_formula_order: the
    benchmark builds a variant's tables with tier C without registering it (benchmark/rerank_features.py --tier-c)."""
    import copy
    out = copy.deepcopy(params)
    cfg = variant_config(variant, out)
    if block is None:
        cfg.pop(TIER_C_BLOCK, None)
    else:
        tier_c_spec(block)
        cfg[TIER_C_BLOCK] = dict(block)
    return out


class TierC:
    """A tier-C pool (step 4b; results/rankers/tierc/README.md): structures in no pool row, read whole from a parquet file
    with `molecule_key` (the scorer's metric key), `smiles` and `exact_mass`, sorted by mass, and optionally `pool_key`
    (the pool row a structure duplicates: the benchmark's table only). Its rows join each molecule's main window
    (MergeRanker with tier_c) under the candidate key TIER_C_PREFIX + molecule_key, their combined score times `factor`.
    A row whose pool_key is set and not in `hidden` duplicates a pool row the run may propose and is left out (the pool
    row wins): with nothing hidden (serving; the benchmark's classes 1 and 2) every such row is left out, and the
    benchmark's class 3, which hides the tier's answers and their aliases (benchmark.conditions.hidden_candidate_keys),
    keeps their twins."""

    def __init__(self, path, factor: float = 1.0, hidden=frozenset()):
        import pyarrow.parquet as pq
        self.path, self.factor, self.hidden = Path(path), float(factor), frozenset(hidden)
        names = pq.read_schema(self.path).names
        t = pq.read_table(self.path, columns=["molecule_key", "smiles", "exact_mass"] + (["pool_key"] if "pool_key" in names else []))
        mass = t.column("exact_mass").to_numpy().astype(np.float64)
        if len(mass) > 1 and (np.diff(mass) < 0).any():
            raise ValueError(f"{self.path}: not sorted by exact_mass")
        pool_key = t.column("pool_key").to_pylist() if "pool_key" in names else [None] * len(mass)
        keep = np.fromiter((p is None or p in self.hidden for p in pool_key), bool, len(mass))
        self.rows_in_table, self.duplicates_left_out = len(mass), int((~keep).sum())
        self.mass = mass[keep]
        self.keys = np.array([TIER_C_PREFIX + k for k in t.column("molecule_key").to_pylist()], dtype=object)[keep]
        self.smiles = np.array(t.column("smiles").to_pylist(), dtype=object)[keep]
        self.n = len(self.mass)
        if len(set(self.keys)) != self.n:
            raise ValueError(f"{self.path}: a metric key twice")

    @classmethod
    def of_variant(cls, block: dict, log=print) -> "TierC":
        """The table a variant's tier_c block names: `table` (a glob within its dataset, "mass-spec-tierc/tierc.parquet")
        from the `local` directory when it holds it (the laptop) and from $KAGGLE_ROOT/input otherwise
        (predict.scorers.find_input), at the block's factor, nothing hidden; raises when neither has it."""
        from predict import ROOT
        from predict.scorers import find_input
        f = tier_c_spec(block)[1]
        local = (ROOT / block["local"] / Path(block["table"]).name) if block.get("local") else None
        path = find_input(block["table"], local=local)
        if path is None:
            raise FileNotFoundError(f"the variant's tier-C table {block['table']} is neither in {block.get('local')} nor under $KAGGLE_ROOT/input: attach its dataset")
        out = cls(path, f)
        log(f"tier C: {out.n:,} rows of {path} (factor {f:g}; {out.duplicates_left_out:,} duplicates of pool rows left out)")
        return out

    def window_bounds(self, masses, ppm: float) -> tuple[np.ndarray, np.ndarray]:
        """(lo, hi) row bounds of each mass's window, m (1 - ppm 1e-6) <= exact_mass < m (1 + ppm 1e-6), as
        pool.windows.WindowedPool.window_bounds."""
        masses = np.asarray(masses, dtype=np.float64)
        return np.searchsorted(self.mass, masses * (1 - ppm * 1e-6)), np.searchsorted(self.mass, masses * (1 + ppm * 1e-6))


class MergeRanker:
    """The ranker's side of the merge for a set of molecules: each molecule's window at `window_ppm` and, where the
    window is small, at `fill_ppm`, over the pool tiers `tiers` ("A" or "AB").

    `scorer` is a predict.ranker.RankerScorer (or an object with its interface: pool.keys, window_rows, scores,
    smiles_of, fingerprints, embed_fingerprints). `pool_path` is the pool file the tier-B windows are read from;
    `fingerprint_cache` an optional parquet of tier-B fingerprints (ranker.structures.FingerprintSet).
    `prior_weight` (merge_prior) orders each window by z(score) + prior_weight * pop instead of the score, z over the
    whole window and pop from `pool_counts` (PoolCounts); `window_ppm_a` reads tier A's window at that width (the fill
    fix: tier A at the fill's 10 ppm inside the order, tier B at `window_ppm`). Use for_variant to build the side a
    variant needs.

    For the re-ranker (merge_rerank, predict/rerank.py): `keep` window candidates are kept per molecule instead of KEEP
    and a fill window is computed below `fill_below` candidates instead of FILL_BELOW (its scope is the first 100 of
    S4's order, after the promoted hits; the first 25 are unchanged), and `detail` records per kept candidate the
    ranker's per-spectrum statistics and the pool mass, and per window the statistics of its scores and its formula
    groups (windows()). `retier` (the benchmark's re-tiered reading only) maps a molecule id to keys read as tier B:
    they leave its tier-A window and join its tier-B window when they lie inside it, their tier-A embedding's score
    times the tier prior.

    `formula_order` (step 6c; a variant's block, {"weight", "score"}) adds weight * z(each row's formula score) to the
    main window's order score; the molecules' MoleculeQuery.spectra are scored against every distinct formula of the
    window (predict.formula.window_table). With `detail` the kept candidates' formula evidence is kept in
    Window.detail["formula"] (the three scores, the formula's rank, gap, group and z in the window, n_close and the
    window's formula count). The fill window keeps the order of before.

    `tier_c` (step 4b; a TierC) adds its rows within `window_ppm` of each molecule's mass to the main window (prepare),
    embedded on the fly (tier_c_part), their scores times its factor, tier "C" in Window.tiers; the fill windows hold
    none. Use for_variant, which reads a variant's tier_c block (the benchmark passes its own TierC)."""

    def __init__(self, scorer, params: dict, tiers: str, pool_path=None, fingerprint_cache=None, processes: int = 1, log=print,
                 prior_weight: float | None = None, pool_counts: PoolCounts | None = None, window_ppm_a: float | None = None,
                 keep: int | None = None, detail: bool = False, retier: dict | None = None, fill_below: int | None = None,
                 formula_order: dict | None = None, tier_c: TierC | None = None, window_shift_ppm: float = 0.0):
        if set(tiers) - {"A", "B"} or "A" not in tiers:
            raise ValueError(f"tiers {tiers!r}: A or AB")
        if "B" in tiers and pool_path is None:
            raise ValueError("tier B needs the pool file")
        if prior_weight is not None and pool_counts is None:
            raise ValueError("the documentation prior needs the pool's counts (PoolCounts)")
        self.scorer, self.params, self.tiers, self.pool_path = scorer, params, tiers, pool_path
        self.fingerprint_cache, self.processes, self.log = fingerprint_cache, processes, log
        self.prior_weight, self.pool_counts, self.window_ppm_a = prior_weight, pool_counts, window_ppm_a
        self.keep, self.detail, self.retier = keep, bool(detail), retier or {}  # keep None: KEEP
        self.fill_below = fill_below  # None: FILL_BELOW
        self.formula = formula_spec(formula_order)  # ("formula", weight, score) or None
        self.tier_c = tier_c  # step 4b: the tier-C rows of the main window (None: none)
        self.window_shift_ppm = window_shift({"window_shift_ppm": window_shift_ppm})  # the windows' centre, in ppm of the mass (0: the mass)
        self.spec = (tiers, None if prior_weight is None else float(prior_weight), window_ppm_a) + ((self.formula,) if self.formula else ()) + \
            ((("tier_c", float(tier_c.factor)),) if tier_c is not None else ()) + ((("shift", self.window_shift_ppm),) if self.window_shift_ppm else ())
        self.smiles_c: dict[str, str] = {}  # the tier-C rows' SMILES (step 4b), keyed TIER_C_PREFIX + metric key
        self._c: dict[str, tuple] = {}  # step 4b: each molecule's tier-C part of its main window (tier_c_part)
        self._composition: dict = {}  # SMILES -> heavy-atom composition (predict.formula.composition), for the formula order
        self.window: dict[str, Window] = {}
        self.fill: dict[str, Window | None] = {}
        self.smiles_b: dict[str, str] = {}
        self.smiles_gen: dict[str, str] = {}  # the class-3 channel's candidates (predict/class3/channel.py), keyed "c3:<SMILES>"
        self.timing: dict[str, float] = defaultdict(float)
        self.counts: dict[str, int] = defaultdict(int)

    @classmethod
    def for_variant(cls, scorer, params: dict, variant: str, pool_path=None, pool_counts: PoolCounts | None = None, tier_c: TierC | None = None,
                    **kw) -> "MergeRanker":
        """The side `variant` needs (side_spec): its tiers, its prior's weight, its tier-A window and, with a tier_c block
        (step 4b), its tier C: `tier_c` when given (the benchmark's table and hidden keys; its factor must be the
        block's), else the block's table (TierC.of_variant)."""
        cfg = variant_config(variant, params)
        tiers, weight, ppm_a = side_spec(cfg)[:3]
        spec_c = tier_c_spec(cfg.get(TIER_C_BLOCK))
        if tier_c is not None and (spec_c is None or spec_c[1] != float(tier_c.factor)):
            raise ValueError(f"{variant} has the tier-C spec {spec_c}; the given tier C has factor {tier_c.factor}")
        if tier_c is None and spec_c is not None:
            tier_c = TierC.of_variant(cfg[TIER_C_BLOCK], log=kw.get("log", print))
        return cls(scorer, params, tiers, pool_path, prior_weight=weight, pool_counts=pool_counts if weight is not None else None, window_ppm_a=ppm_a,
                   formula_order=cfg.get("formula_order"), tier_c=tier_c, window_shift_ppm=window_shift(cfg), **kw)

    def smiles_of(self, key: str) -> str | None:
        return self.scorer.smiles_of.get(key) or self.smiles_b.get(key) or self.smiles_gen.get(key) or self.smiles_c.get(key)

    def centre(self, m: MoleculeQuery) -> float:
        """The mass every window of `m` is drawn around: its consensus mass times (1 + window_shift_ppm 1e-6); the
        mass itself without a shift (x * 1.0 is x)."""
        return m.mass * (1.0 + self.window_shift_ppm * 1e-6)

    def prepare(self, molecules: list[MoleculeQuery], pool_order: bool = False) -> None:
        """The windows of every molecule; `pool_order` keeps every tier-A key of both windows in pool order (for
        merge_random, whose permutations need the whole windows of every molecule)."""
        t0 = time.time()
        p = self.params
        if self.tier_c is not None:  # step 4b: the tier-C rows of every main window, embedded once
            if pool_order:
                raise ValueError("tier C is not for merge_random (pool order)")
            self._c.update(self.tier_c_part(molecules, p["window_ppm"]))
        self.window.update(self.windows(molecules, p["window_ppm"], pool_order, self.window_ppm_a, formula=True, main=True))
        below = FILL_BELOW if self.fill_below is None else self.fill_below
        small = [m for m in molecules if pool_order or self.window[m.molecule_id].size < below]
        fill_a = max(p["fill_ppm"], self.window_ppm_a) if self.window_ppm_a is not None else None
        fills = self.windows(small, p["fill_ppm"], pool_order, fill_a) if small else {}
        for m in molecules:
            self.fill[m.molecule_id] = fills.get(m.molecule_id)
        self.counts["molecules"] += len(molecules)
        self.counts["fill_windows"] += len(small)
        self.timing["prepare_s"] += time.time() - t0
        sizes = np.array([self.window[m.molecule_id].size for m in molecules]) if molecules else np.zeros(1)
        self.log(f"merge windows ({self.tiers}): {len(molecules):,} molecules, {p['window_ppm']:g} ppm window size median {np.median(sizes):g}, "
                 f"empty {int((sizes == 0).sum())}; {len(small):,} fill windows at {p['fill_ppm']:g} ppm ({time.time() - t0:.1f} s)")

    def windows(self, molecules: list[MoleculeQuery], ppm: float, pool_order: bool = False, ppm_a: float | None = None,
                formula: bool = False, main: bool = False) -> dict[str, Window]:
        """Window per molecule at `ppm` (tier A at `ppm_a` when given): tier A from the precomputed embeddings, tier B
        (when in `tiers`) through the windowed reader; the best `keep` candidates by the ranker's score or, with the
        prior, by z + prior_weight * pop over the whole window (every tier-A candidate in pool order too when
        `pool_order`). With `detail`, Window.detail holds, aligned with the kept keys: "score" (the combined score, tier B
        times the prior), "wmean" (the adduct-weighted mean before the tier prior), "smax" and "smin" (the largest and
        smallest per-spectrum cosine), "mass" (the pool's exact mass); and for the whole window: "mean" and "sd" of the
        scores (z's, as standardise computes them), "margin" (the best score minus the second, NaN below two
        candidates) and "group_mass" / "group_count" (the candidates per exact mass rounded to 1e-5 Da: the formula
        groups, since two structures of one heavy-atom composition in a window narrower than a hydrogen have one
        formula and one mass). `formula` (the main window) applies the side's formula order (step 6c), if any; `main`
        (the main window) adds the side's tier-C rows (step 4b, computed by prepare), if any, after tier B's."""
        t0 = time.time()
        part_a = {}
        with_formula = bool(formula and self.formula)
        for m in molecules:
            rows = self.scorer.window_rows(self.centre(m), ppm if ppm_a is None else ppm_a)
            keys = self.scorer.pool.keys[rows]
            sims = self.scorer.scores(m.vectors, keys)
            extra = None
            if self.detail or with_formula:
                k = len(keys)
                extra = (sims.max(axis=0) if k and len(sims) else np.full(k, np.nan), sims.min(axis=0) if k and len(sims) else np.full(k, np.nan),
                         np.asarray(self.scorer.pool.mass, np.float64)[rows])
            part_a[m.molecule_id] = (keys, combine(sims, m.weights), extra)
        self.timing["tier_A_s"] += time.time() - t0
        part_b, wp = self.tier_b(molecules, ppm) if "B" in self.tiers else ({}, None)
        t0 = time.time()
        out = {}
        prior = float(self.params["tier_prior"])
        for m in molecules:
            ka, sa, xa = part_a[m.molecule_id]
            kb, sb, rb, *xb = part_b.get(m.molecule_id, (np.zeros(0, object), np.zeros(0), np.zeros(0, np.int64), np.zeros(0), np.zeros(0), np.zeros(0)))
            ka = np.asarray(ka, object)
            moved = self.retier.get(m.molecule_id)
            rb_moved = None
            if moved:  # the benchmark's re-tiered reading: these keys are tier B
                out_a = np.fromiter((k in moved for k in ka), bool, len(ka))
                lo, hi = self.centre(m) * (1 - ppm * 1e-6), self.centre(m) * (1 + ppm * 1e-6)
                mass_a = np.asarray(self.scorer.pool.mass, np.float64)[self.scorer.window_rows(self.centre(m), ppm if ppm_a is None else ppm_a)]
                into_b = out_a & (mass_a >= lo) & (mass_a < hi) if "B" in self.tiers else np.zeros(len(ka), bool)
                kb = np.concatenate([np.asarray(kb, object), ka[into_b]])
                sb = np.concatenate([sb, sa[into_b] * prior])
                rb_moved = int(into_b.sum())
                if self.detail or with_formula:
                    xb = [np.concatenate([xb[i], xa[i][into_b]]) for i in range(3)]
                    xa = tuple(x[~out_a] for x in xa)
                ka, sa = ka[~out_a], sa[~out_a]
            kc, sc, *xc = self._c.get(m.molecule_id, EMPTY_C) if (main and self.tier_c is not None) else EMPTY_C  # step 4b
            smc, xc = xc[3], xc[:3]
            keys = np.concatenate([ka, np.asarray(kb, object), np.asarray(kc, object)])
            scores = np.concatenate([sa, sb, sc])
            tiers = np.array(["A"] * len(ka) + ["B"] * len(kb) + ["C"] * len(kc), "U1")
            order = prior_scores(scores, keys, self.pool_counts, self.prior_weight) if self.prior_weight is not None else scores
            n_b_pool = len(kb) - (rb_moved or 0)  # tier-B rows read from the pool (the moved keys come last)
            ftab = None
            if with_formula:  # step 6c: weight * z(the rows' formula scores) over the main window
                t1 = time.time()
                smiles = [self.scorer.smiles_of.get(k) for k in ka]
                smiles += list(wp.smiles_at(rb)) if n_b_pool else []
                smiles += [self.scorer.smiles_of.get(k) for k in np.asarray(kb, object)[n_b_pool:]]
                smiles += list(smc)
                comps = [self.composition_of(x) for x in smiles]
                masses = np.concatenate([xa[2], xb[2], xc[2]]) if len(keys) else np.zeros(0)
                ftab = formula_window(comps, masses, m.spectra, self.formula[2], self.formula[3])
                order = order + self.formula[1] * ftab["z"]
                self.timing["formula_s"] += time.time() - t1
                self.counts["formula_rows"] += len(keys)
                self.counts["formula_formulas"] += len(ftab["formulas"])
            trace = getattr(self, "trace", None)
            if trace:
                trace_smiles = [self.scorer.smiles_of.get(k) for k in ka]
                trace_smiles += list(wp.smiles_at(rb)) if n_b_pool else []
                trace_smiles += [self.scorer.smiles_of.get(k) for k in np.asarray(kb, object)[n_b_pool:]]
                trace_smiles += list(smc)
                trace.emit(m.molecule_id, "retrieval_before_limit", trace_smiles, window="main" if main else "fill",
                           boundary="fingerprinted candidates before window keep", upstream_fingerprint_failures="unknown")
            top = best_first(keys, order, KEEP if self.keep is None else self.keep)
            if trace:
                trace.emit(m.molecule_id, "retrieval_after_limit", [trace_smiles[i] for i in top], window="main" if main else "fill")
            in_b = top[(top >= len(ka)) & (top < len(ka) + n_b_pool)] - len(ka)
            if len(in_b):
                for k, smi in zip(np.asarray(kb, object)[in_b], wp.smiles_at(rb[in_b])):
                    self.smiles_b[k] = smi
            detail = None
            if self.detail:
                wmean = np.where(tiers == "B", scores / prior, np.where(tiers == "C", scores / (self.tier_c.factor if self.tier_c is not None else 1.0), scores))
                smax = np.concatenate([xa[0], xb[0], xc[0]])
                smin = np.concatenate([xa[1], xb[1], xc[1]])
                mass = np.concatenate([xa[2], xb[2], xc[2]])
                n = len(scores)
                sd = float(scores.std(ddof=1)) if n >= 2 else 0.0
                margin = float(np.diff(np.sort(np.partition(scores, n - 2)[n - 2:]))[0]) if n >= 2 else float("nan")
                gm, gc = np.unique(np.round(mass * 1e5).astype(np.int64), return_counts=True)
                detail = {"score": scores[top], "wmean": wmean[top], "smax": smax[top], "smin": smin[top], "mass": mass[top],
                          "mean": float(scores.mean()) if n else float("nan"), "sd": sd if sd > SD_MIN else 0.0, "margin": margin,
                          "group_mass": gm, "group_count": gc}
                if ftab is not None:  # the formula evidence of the kept candidates (step 6c)
                    detail["formula"] = {"scores": ftab["row_scores"][top], "rank": ftab["rank"][top], "gap": ftab["gap"][top],
                                         "group": ftab["group"][top], "z": ftab["z"][top], "index": ftab["index"][top], "n_close": ftab["n_close"],
                                         "n_formulas": len(ftab["formulas"])}
            out[m.molecule_id] = Window(keys[top], order[top], tiers[top], len(keys), ka if pool_order else None, detail)
        self.timing["order_s"] += time.time() - t0
        return out

    def composition_of(self, smiles) -> str | None:
        """predict.formula.composition, memoised per SMILES for the side's lifetime."""
        c = self._composition.get(smiles, False)
        if c is False:
            from predict.formula import composition
            c = self._composition[smiles] = composition(smiles)
        return c

    def hit_detail(self, m: MoleculeQuery, keys) -> dict:
        """The re-ranker's ranker statistics of tier-A keys outside a molecule's kept windows (library hits): "score"
        and "wmean" (the adduct-weighted mean), "smax", "smin" and "mass", NaN for a key without an embedding or a
        tier-A row."""
        keys = list(keys)
        n = len(keys)
        out = {c: np.full(n, np.nan) for c in ("score", "wmean", "smax", "smin", "mass")}
        if not n:
            return out
        emb = getattr(self.scorer, "embeddings", None)
        index = getattr(self.scorer.pool, "index", None)
        ok = np.array([(emb is None or k in emb.index) and (index is None or k in index) for k in keys])
        if ok.any():
            sel = [k for k, o in zip(keys, ok) if o]
            sims = self.scorer.scores(m.vectors, sel)
            s = combine(sims, m.weights)
            out["score"][ok] = s
            out["wmean"][ok] = s
            if len(sims):
                out["smax"][ok] = sims.max(axis=0)
                out["smin"][ok] = sims.min(axis=0)
            if index is not None:
                out["mass"][ok] = np.asarray(self.scorer.pool.mass, np.float64)[[index[k] for k in sel]]
        return out

    def tier_c_part(self, molecules: list[MoleculeQuery], ppm: float) -> dict[str, tuple]:
        """Step 4b: {molecule_id: (the tier-C keys within `ppm` of its mass, their scores times the factor, their largest
        and smallest per-spectrum cosines, their masses, their SMILES)}. The rows of every window are fingerprinted once
        (the scorer's fingerprints, without a cache) and embedded once (embed_fingerprints, rounded through float16), as
        tier B's are; a row without a fingerprint (a SMILES RDKit cannot parse) is left out. Their SMILES go to smiles_c."""
        tc = self.tier_c
        t0 = time.time()
        masses = np.array([self.centre(m) for m in molecules], np.float64)
        lo, hi = tc.window_bounds(masses, ppm)
        rows = np.unique(np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)] + [np.zeros(0, np.int64)])).astype(np.int64)
        at = np.full(tc.n, -1, np.int64)
        vec = None
        if len(rows):
            fps = self.scorer.fingerprints(list(tc.keys[rows]), lambda pos: list(tc.smiles[rows[np.asarray(pos, np.int64)]]), None, self.processes, self.log)
            ok = np.fromiter((k in fps.index for k in tc.keys[rows]), bool, len(rows))
            if ok.any():
                vec = self.scorer.embed_fingerprints(fps, list(tc.keys[rows[ok]]))
                at[rows[ok]] = np.arange(int(ok.sum()))
            self.counts["tier_C_rows"] += int(len(rows))
            self.counts["tier_C_rows_without_fingerprint"] += int((~ok).sum())
        self.counts["tier_C_duplicates_left_out"] = tc.duplicates_left_out
        out = {}
        for i, m in enumerate(molecules):
            w = np.arange(lo[i], hi[i])
            w = w[at[w] >= 0]
            if len(w) == 0:
                continue
            sims = m.vectors @ vec[at[w]].T
            nan = np.full(len(w), np.nan)
            out[m.molecule_id] = (tc.keys[w], combine(sims, m.weights) * tc.factor, sims.max(axis=0) if len(sims) else nan,
                                  sims.min(axis=0) if len(sims) else nan, tc.mass[w], tc.smiles[w])
            self.smiles_c.update(zip(tc.keys[w], tc.smiles[w]))
        self.timing["tier_C_s"] += time.time() - t0
        return out

    def tier_b(self, molecules: list[MoleculeQuery], ppm: float) -> tuple[dict[str, tuple], object]:
        """({molecule_id: (the tier-B keys, their scores times the tier prior, their rows in the reader, and with `detail`
        their largest and smallest per-spectrum cosines, else NaN, and their masses)}, the reader). One
        read of the pool's tier-B rows within `ppm` of every mass, their fingerprints (from the cache, computed for the
        rest), then one pass over the molecules in mass order embedding the rows of each group of overlapping windows
        once. Every candidate with a fingerprint is returned; windows() keeps the best KEEP."""
        from pool.windows import WindowedPool, read_windows
        if not molecules:
            return {}, None
        prior = float(self.params["tier_prior"])
        t0 = time.time()
        masses = np.array([self.centre(m) for m in molecules])
        wp = WindowedPool(read_windows(self.pool_path, masses, ppm, tiers="B", log=self.log))
        lo, hi = wp.window_bounds(masses, ppm)
        rows = np.unique(np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)])).astype(np.int64)
        self.timing["tier_B_read_s"] += time.time() - t0
        t0 = time.time()
        fps = self.scorer.fingerprints(list(wp.keys[rows]), lambda pos: wp.smiles_at(rows[np.asarray(pos, np.int64)]), self.fingerprint_cache,
                                       self.processes, self.log)
        has_fp = np.zeros(wp.n, bool)
        has_fp[rows] = np.fromiter((k in fps.index for k in wp.keys[rows]), bool, len(rows))
        self.counts["tier_B_rows"] += int(len(rows))
        self.counts["tier_B_rows_without_fingerprint"] += int(len(rows) - has_fp[rows].sum())
        self.timing["tier_B_fingerprints_s"] += time.time() - t0
        # groups of molecules in mass order whose windows span at most GROUP_ROWS rows
        order = np.argsort(masses, kind="stable")
        groups, cur, c_lo, c_hi = [], [], 0, 0
        for i in order:
            if cur and max(c_hi, hi[i]) - min(c_lo, lo[i]) > GROUP_ROWS:
                groups.append(cur)
                cur = []
            if not cur:
                c_lo, c_hi = lo[i], hi[i]
            cur.append(i)
            c_lo, c_hi = min(c_lo, lo[i]), max(c_hi, hi[i])
        if cur:
            groups.append(cur)
        out = {}
        prev = None
        t_embed = t_score = 0.0
        for g in groups:
            r0, r1 = int(lo[g].min()), int(hi[g].max())
            n = r1 - r0
            need = np.zeros(n, bool)
            for i in g:
                need[lo[i] - r0:hi[i] - r0] = True
            need &= has_fp[r0:r1]
            vec, done = None, np.zeros(n, bool)
            t1 = time.time()
            if prev is not None:  # reuse the rows the previous group embedded
                p0, p1, pvec, pdone = prev
                a, b = max(r0, p0), min(r1, p1)
                if a < b and pvec is not None:
                    vec = np.zeros((n, pvec.shape[1]), np.float32)
                    vec[a - r0:b - r0] = pvec[a - p0:b - p0]
                    done[a - r0:b - r0] = pdone[a - p0:b - p0]
            todo = r0 + np.flatnonzero(need & ~done)
            if len(todo):
                v = self.scorer.embed_fingerprints(fps, list(wp.keys[todo]))
                if vec is None:
                    vec = np.zeros((n, v.shape[1]), np.float32)
                vec[todo - r0] = v
                done[todo - r0] = True
                self.counts["tier_B_rows_embedded"] += int(len(todo))
            t_embed += time.time() - t1
            t1 = time.time()
            for i in g:
                m = molecules[i]
                w = np.arange(lo[i], hi[i])
                w = w[has_fp[w]]
                if len(w) == 0:
                    out[m.molecule_id] = (np.zeros(0, object), np.zeros(0), np.zeros(0, np.int64), np.zeros(0), np.zeros(0), np.zeros(0))
                    continue
                sims = m.vectors @ vec[w - r0].T
                s = combine(sims, m.weights) * prior
                if self.detail and len(sims):
                    out[m.molecule_id] = (wp.keys[w], s, w, sims.max(axis=0), sims.min(axis=0), wp.mass[w])
                else:
                    out[m.molecule_id] = (wp.keys[w], s, w, np.full(len(w), np.nan), np.full(len(w), np.nan), wp.mass[w])
            t_score += time.time() - t1
            prev = (r0, r1, vec, done)
        self.timing["tier_B_embed_s"] += t_embed
        self.timing["tier_B_score_s"] += t_score
        return out, wp

    def keys(self, variant: str, molecule_id: str, hits: dict[str, Hit] | None, forbidden=frozenset(), rngs=None, limit: int = MAX_GUESSES) -> list[str]:
        """The ranked keys of one molecule under `variant` (the hits are ignored when the variant has no library), at
        most `limit` (merge_rerank's scope reads S4's order to 100). `rngs`: the (window, fill) generators of
        merge_random, consumed in molecule order by the caller's loop."""
        cfg = variant_config(variant, self.params)
        if cfg["tiers"] != self.tiers:
            raise ValueError(f"{variant} proposes from tiers {cfg['tiers']}, this ranker side holds {self.tiers}")
        if side_spec(cfg) != self.spec:
            raise ValueError(f"{variant} needs the ranker side {side_spec(cfg)} (tiers, prior weight, tier-A ppm), this one is {self.spec}")
        if cfg["order"] == "random":
            w5 = [k for k in self.window[molecule_id].pool_keys if k not in forbidden]
            window = Ranked([w5[i] for i in rngs[0].permutation(len(w5))])
            in5 = set(self.window[molecule_id].pool_keys)
            f = [k for k in self.fill[molecule_id].pool_keys if k not in forbidden and k not in in5]
            fill = Ranked([f[i] for i in rngs[1].permutation(len(f))])
        else:
            window = self.window[molecule_id].ranked()
            w10 = self.fill[molecule_id]
            fill = w10.ranked() if w10 is not None else Ranked([], complete=False)
        return merge_list(hits if cfg["library"] else None, window, fill, self.params["cutoff"], forbidden, limit)


def random_generators(params: dict, variant: str = "merge_random") -> tuple:
    """merge_random's two generators, fresh: one permutation of the window and one of the fill per molecule."""
    cfg = variant_config(variant, params)
    return np.random.default_rng(cfg["seed"]), np.random.default_rng(cfg["fill_seed"])


# ------------------------------------------------------------------------------------- one guess per metric key

METRIC_KEYS: dict = {}  # SMILES -> metric key; a caller may seed it from a cache of the same function (benchmark/baselines.py)
_TAUTOMERS = None


def metric_key(smiles: str) -> str | None:
    """The scorer's identity of a SMILES (README.md, "Molecule identity is the scorer's key"): stereochemistry removed,
    RDKit's canonical tautomer, the InChIKey's first block; None when it does not parse. The same computation as
    benchmark.scorer.key_and_composition's key (tests/test_hygiene.py checks the two agree), memoised in METRIC_KEYS."""
    global _TAUTOMERS
    if smiles in METRIC_KEYS:
        return METRIC_KEYS[smiles]
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    key = None
    if mol is not None:
        Chem.RemoveStereochemistry(mol)
        if _TAUTOMERS is None:
            _TAUTOMERS = rdMolStandardize.TautomerEnumerator()
        try:
            key = Chem.MolToInchiKey(_TAUTOMERS.Canonicalize(mol))[:14] or None
        except Exception:  # noqa: BLE001
            try:
                key = Chem.MolToInchiKey(mol)[:14] or None
            except Exception:  # noqa: BLE001  (a structure RDKit parses but InChI cannot take, results/rankers/scope/README.md)
                key = None
    METRIC_KEYS[smiles] = key
    return key


def _metric_keys_many(smiles_list) -> list:
    return [metric_key(s) for s in smiles_list]


PREFETCH_MIN = 2000  # below this many SMILES the keys are computed in the process, as before
PREFETCH_CHUNK = 250


def prefetch_metric_keys(smiles, processes: int = 1, log=None) -> int:
    """metric_key of every SMILES of `smiles` not yet in METRIC_KEYS, computed on `processes` spawned workers when there
    are PREFETCH_MIN or more (each key is a deterministic function of its SMILES, so a worker's key is the one the
    process would compute), into METRIC_KEYS; returns how many were computed. dedup_by_metric_key then finds them memoised
    (results/rankers/perf/README.md: the keys were most of the trees' stage on Kaggle)."""
    todo = list(dict.fromkeys(s for s in smiles if isinstance(s, str) and s and s not in METRIC_KEYS))
    if not todo:
        return 0
    if processes > 1 and len(todo) >= PREFETCH_MIN:
        from multiprocessing import get_context
        chunks = [todo[i:i + PREFETCH_CHUNK] for i in range(0, len(todo), PREFETCH_CHUNK)]
        with get_context("spawn").Pool(processes) as pool:
            for part, res in zip(chunks, pool.map(_metric_keys_many, chunks)):
                METRIC_KEYS.update(zip(part, res))
    else:
        _metric_keys_many(todo)
    if log:
        log(f"metric keys: {len(todo):,} SMILES on {processes if processes > 1 and len(todo) >= PREFETCH_MIN else 1} processes")
    return len(todo)


def dedup_by_metric_key(keys, smiles_of, limit: int = MAX_GUESSES, dedup: bool = True) -> list[str]:
    """`keys` in order, cut at `limit`, with every key whose SMILES has the metric key of an earlier one left out (with
    `dedup`): two pool rows of one molecule (a tautomer filed under its own InChIKey block, results/benchmark/hygiene/README.md,
    F1) would spend two of the 25 slots on one answer. A key without a metric key (no SMILES, one RDKit cannot parse, or
    one RDKit parses but InChI cannot take) is always left out, so the next candidates fill its slot: it can never match
    an answer under the scorer's rule, and a scorer that computes its key may raise on it (since 3 November 2026,
    results/rankers/scope/README.md; benchmark.merge_rerank.order_key mirrors both rules)."""
    out, seen = [], set()
    for k in keys:
        if len(out) >= limit:
            break
        smi = smiles_of(k)
        mk = metric_key(smi) if smi else None
        if mk is None:
            continue
        if dedup:
            if mk in seen:
                continue
            seen.add(mk)
        out.append(k)
    return out


# ----------------------------------------------------------------------------------------------------------- the list

def merge_list(hits: dict[str, Hit] | None, window: Ranked, fill: Ranked, cutoff: float, forbidden=frozenset(), limit: int = MAX_GUESSES) -> list[str]:
    """Step 7 and the fill of step 8: the promoted hits, the window, the other hits, then the fill, each key once, cut
    at `limit`. Raises when the list stays short while a truncated sequence still had candidates."""
    out: list[str] = []
    seen: set = set()

    def take(keys) -> None:
        for k in keys:
            if len(out) >= limit:
                return
            if k in seen or k in forbidden:
                continue
            seen.add(k)
            out.append(k)

    def take_ranked(r: Ranked, what: str) -> None:
        take(r.keys)
        if len(out) < limit and not r.complete:
            raise RuntimeError(f"the {what} was truncated and the list holds only {len(out)} keys: raise predict.merge.KEEP or FILL_BELOW")

    by_score = sorted(hits, key=lambda k: (-hits[k].mean, k)) if hits else []
    take(k for k in by_score if hits[k].mean >= cutoff)
    take_ranked(window, "window")
    take(k for k in by_score if hits[k].mean < cutoff)
    if len(out) < limit:
        take_ranked(fill, "fill window")
    return out[:limit]


# ------------------------------------------------------------------------------------------------ the class-3 channel

def channel_insert(base: list, extra: list, slots, limit: int | None = MAX_GUESSES) -> list:
    """The class-3 channel's insertion rule (predict/class3/channel.py; a variant's rerank block `class3`): the channel's
    keys `extra`, best first, each at its slot of `slots` (1-based list positions, ascending, after the pool's leader),
    the pool's keys `base` shifted down behind them; a slot beyond the list's end appends. Cut at `limit` (None: no cut).
    The benchmark's table readings (rankers/class3/read.py) and the served lists use this one function."""
    out = list(base)
    for s, k in zip(slots, extra):
        out.insert(min(int(s) - 1, len(out)), k)
    return out if limit is None else out[:limit]


def channel_list(base: list, extra: list, slots, smiles_of, limit: int = MAX_GUESSES, dedup: bool = True) -> list:
    """A molecule's final list with the class-3 channel: channel_insert, then one guess per metric key and none without one
    (dedup_by_metric_key: a channel candidate that is another key's tautomer leaves its later copy out), cut at `limit`;
    `base` itself, cut, when the channel takes nothing. `base` holds keys (the served path, `smiles_of` the side's lookup)
    or SMILES (the table readings, `smiles_of` the identity)."""
    if not extra:
        return list(base)[:limit]
    return dedup_by_metric_key(channel_insert(base, extra, slots, limit=None), smiles_of, limit, dedup=dedup)
