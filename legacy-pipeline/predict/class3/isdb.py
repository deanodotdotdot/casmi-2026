"""ISDB relatives for the class-3 channel (feature B; results/rankers/class3_ab/README.md): the best K structures of ISDB
(CFM-ID 4 energy-summed spectra of the LOTUS natural products, data/isdb/) that are not among the molecule's measured
analogues, added to the channel's relatives. One implementation for the table builder (rankers/class3_ab/tables.py) and
serving (predict.class3.channel.Channel, when a variant's class3 block sets "isdb": true); the arithmetic is
rankers/class3_isdbref's (search.py, tables.py, hiding.py), moved here.

  the references   the Kaggle dataset mass-spec-isdbref (rankers/class3_ab/asset.py builds it from
                   rankers/class3_isdbref/references.py's table): ROWS_FILE, one row per (metric key, polarity) with
                   its precursor m/z and peaks as CFM-ID wrote them (divided by the base peak), its record's own InChIKey
                   first block; KEYS_FILE, per metric key the representative record's SMILES and packed Morgan
                   fingerprint (the record with the smallest InChIKey). Found like every scorer asset
                   (predict.scorers.find_input): the local build directory, else $KAGGLE_ROOT/input/**
  hiding           a row is hidden when its metric key or its own InChIKey first block is a hidden key, widened to every
                   row of that metric key (class3_isdbref/hiding.py). Serving hides the run's forbidden keys (the
                   harness's class-3 set; nothing under classes 1 and 2 and on Kaggle); a table builder may pass a larger
                   set (rankers/class3_ab/tables.py adds the answers' own InChIKey first blocks on the training tier)
  the search       predict.scorers.analogue's own kernels and constants (query_spectra, query_bins, _search,
                   MIN_MATCHED, SIM) on the references through AnalogueIndex, each query spectrum against its own
                   polarity; per ISDB structure its best row over the molecule's spectra (AnalogueScorer.analogues'
                   arithmetic); the best DEPTH kept
  the relatives    the first K of that list (best first) whose key is not one of the molecule's measured analogues (all
                   of them, not only the 20 the channel edits) and that has a SMILES; provenance ranks RANK0 + 1 ... RANK0 + K
                   (after the measured search's full depth); their (SIM, cosine, entropy, mass difference) appended to the
                   analogue dict the channel's features read; their fingerprints the library structure table's where it
                   holds the key, else the representative record's; the column FLAG (isdb_only): every provenance
                   relative of the candidate an ISDB relative
"""
from __future__ import annotations

import time
from collections import ChainMap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

K, RANK0, DEPTH = 10, 100, 200
FLAG = "isdb_only"
SLUG = "mass-spec-isdbref"
ASSET_DIR = "build/rankers/class3_ab/kaggle_dataset"
ROWS_FILE, KEYS_FILE = "isdbref_rows.parquet", "isdbref_keys.parquet"
ADDUCTS = ["[M+H]+", "[M-H]-"]  # polarity +1, -1
ROOT = Path(__file__).resolve().parent.parent.parent


def asset(name: str) -> Path:
    """An ISDB asset file: the local build (the input root's, then this checkout's), else a Kaggle input dataset."""
    from predict.paths import input_path
    from predict.scorers import find_input
    local = next((p for p in (input_path(ASSET_DIR) / name, ROOT / ASSET_DIR / name) if p.exists()), None)
    path = find_input(name, local=local)
    if path is None:
        raise FileNotFoundError(f"{name}: neither {ASSET_DIR} nor a Kaggle input dataset ({SLUG}) holds it")
    return path


class Refs:
    """The ISDB references as an analogue-searchable library (the attributes predict.scorers.analogue.AnalogueIndex
    reads: adducts, adduct_code, precursor, off, fm, fi, molecule_key), with each row's own InChIKey first block, its
    metric key's code, and per metric key the representative SMILES and fingerprint."""

    def __init__(self, rows_path=None, keys_path=None):
        import pyarrow.parquet as pq
        t = pq.read_table(rows_path or asset(ROWS_FILE), columns=["metric_key", "polarity", "ik14", "precursor_mz", "mz", "intensity"])
        self.n = t.num_rows
        self.adducts = list(ADDUCTS)
        pol = t.column("polarity").to_numpy()
        self.adduct_code = np.where(pol > 0, 0, 1).astype(np.int64)
        self.precursor = t.column("precursor_mz").to_numpy().astype(np.float64)
        mz, it = t.column("mz").combine_chunks(), t.column("intensity").combine_chunks()
        self.off = np.asarray(mz.offsets.to_numpy(), np.int64) - int(mz.offsets[0].as_py())
        if not np.array_equal(self.off, np.asarray(it.offsets.to_numpy(), np.int64) - int(it.offsets[0].as_py())):
            raise ValueError("the ISDB peaks' m/z and intensity lists differ in length")
        self.fm = np.ascontiguousarray(mz.flatten().to_numpy(), np.float64)
        self.fi = np.ascontiguousarray(it.flatten().to_numpy(), np.float64)
        self.molecule_key = np.asarray(t.column("metric_key").to_pylist(), dtype=object)
        self.ik14 = np.asarray(t.column("ik14").to_pylist(), dtype=object)
        import pandas as pd
        self.key_code = pd.factorize(pd.Series(self.molecule_key, dtype=object))[0].astype(np.int64)
        k = pq.read_table(keys_path or asset(KEYS_FILE), columns=["metric_key", "smiles", "fp"])
        keys = k.column("metric_key").to_pylist()
        self.key_smiles = dict(zip(keys, k.column("smiles").to_pylist()))
        fp = k.column("fp").combine_chunks()
        self.fp = np.frombuffer(fp.buffers()[1], np.uint8, len(fp) * 256, fp.offset * 256).reshape(len(fp), 256)
        self.key_index = {key: i for i, key in enumerate(keys)}

    def key_fp(self, key: str) -> bytes:
        return self.fp[self.key_index[key]].tobytes()


def hidden_rows(refs: Refs, keys) -> np.ndarray:
    """(n,) bool: the rows whose metric key or own InChIKey first block is in `keys`, widened to every row of a hidden
    metric key (rankers/class3_isdbref/hiding.py's class3_hidden_rows)."""
    keys = keys or ()
    h = np.fromiter((a in keys or b in keys for a, b in zip(refs.molecule_key, refs.ik14)), bool, refs.n) if keys else np.zeros(refs.n, bool)
    if not h.any():
        return h
    hc = np.zeros(int(refs.key_code.max()) + 1, bool)
    hc[refs.key_code[h]] = True
    return hc[refs.key_code]


def search_one(index, vis: dict, spec: tuple) -> tuple:
    """AnalogueScorer.search on the ISDB index with an explicit visibility ({sign: bool over the polarity's rows})."""
    import predict.scorers.analogue as AN
    mz, it, prec, mass, sign = spec
    pol, v = index.pol[sign], vis[sign]
    lo, hi = pol.window(mass)
    if hi <= lo:
        e = np.zeros(0)
        return np.zeros(0, np.int64), e, e, np.zeros(0, np.int64), e
    fb, fw, nb, nw = AN.query_bins(mz, it, prec)
    fb_ok, nb_ok = (fb >= 0) & (fb < pol.n_bins - 1), (nb >= 0) & (nb < pol.n_bins - 1)
    lib = index.lib
    pos, cos, ent, m = AN._search(mz, it, prec, fb[fb_ok], fw[fb_ok].astype(np.float32), nb[nb_ok], nw[nb_ok].astype(np.float32), lo, hi, v,
                                  *pol.f, *pol.nl, pol.rows, pol.prec, lib.off, lib.fm, lib.fi, AN.EXACT_K, AN.MIN_PREFILTER, AN.TOL_DA, AN.LOSS_MIN)
    return pol.rows[pos], cos, ent, m, mass - pol.mass[pos]


def aggregate(index, results: list, depth: int = DEPTH) -> dict:
    """AnalogueScorer.analogues' arithmetic with `depth` in place of N_ANALOGUES: {ISDB key: (SIM, cos, ent, dm)} best first."""
    import predict.scorers.analogue as AN
    if not results:
        return {}
    rows, cos, ent, m, dm = (np.concatenate(v) for v in zip(*results))
    ok = m >= AN.MIN_MATCHED
    rows, cos, ent, dm = rows[ok], cos[ok], ent[ok], dm[ok]
    if len(rows) == 0:
        return {}
    sim = cos if AN.SIM == "cos" else ent
    codes = index.mol_code[rows]
    o = np.lexsort((codes, np.abs(dm), -sim))
    _, first = np.unique(codes[o], return_index=True)
    sel = o[np.sort(first)[:depth]]
    keys = index.mol_keys[codes[sel]]
    return {k: (float(sim[i]), float(cos[i]), float(ent[i]), float(dm[i])) for k, i in zip(keys, sel)}


class Searcher:
    """The references, their index (built once per process) and the visibility of each hidden-key set."""

    def __init__(self):
        self.refs = self.index = None
        self._vis: dict = {}
        self.timing = {"load_s": 0.0, "search_s": 0.0, "molecules": 0, "spectra": 0}

    def prepare(self, log=print) -> None:
        if self.refs is None:
            from predict.scorers.analogue import AnalogueIndex
            t = time.time()
            self.refs = Refs()
            self.index = AnalogueIndex(self.refs, log=log)
            self.timing["load_s"] += time.time() - t
            log(f"isdb: {self.refs.n:,} reference spectra of {len(self.refs.key_smiles):,} structures ({time.time() - t:.1f} s)")

    def visibility(self, hidden_keys) -> dict:
        """{sign: bool over the polarity's rows} for a hidden-key set (cached by the set's contents)."""
        sig = frozenset(hidden_keys or ())
        if sig not in self._vis:
            if len(self._vis) > 4:
                self._vis.clear()
            v = ~hidden_rows(self.refs, sig)
            self._vis[sig] = {s: np.ascontiguousarray(v[p.rows]) for s, p in self.index.pol.items()}
        return self._vis[sig]

    def lists(self, rows_of: dict, hidden_keys, threads: int = 1, depth: int = DEPTH, log=print) -> dict:
        """{molecule_id: its ISDB analogues, best first} for {molecule_id: cleaned rows}, under `hidden_keys`."""
        from predict.scorers.analogue import query_spectra
        self.prepare(log)
        t = time.time()
        vis = self.visibility(hidden_keys)
        specs = {m: query_spectra(r) for m, r in rows_of.items()}

        def one(mid):
            return mid, aggregate(self.index, [search_one(self.index, vis, s) for s in specs[mid]], depth)
        mids = list(specs)
        if threads > 1 and len(mids) > 1:
            with ThreadPoolExecutor(threads) as ex:
                out = dict(ex.map(one, mids))
        else:
            out = dict(map(one, mids))
        self.timing["search_s"] += time.time() - t
        self.timing["molecules"] += len(mids)
        self.timing["spectra"] += sum(len(v) for v in specs.values())
        return out

    def relatives(self, isdb: dict, measured_keys, k: int = K) -> list[tuple]:
        """One molecule's ISDB relatives: [(key, SMILES, SIM, cos, ent, dm, packed fingerprint)] (relatives_of)."""
        return relatives_of(isdb, measured_keys, k, self.refs.key_smiles.get, self.refs.key_fp)


SEARCHER = Searcher()


def relatives_of(isdb: dict, measured_keys, k: int, smiles_of, fp_of) -> list[tuple]:
    """The first `k` ISDB analogues (best first) whose key is not a measured analogue's and that have a SMILES:
    [(key, smiles, sim, cos, ent, dm, packed fingerprint bytes)] (rankers/class3_isdbref/tables.py's isdb_relatives)."""
    out, seen = [], set(measured_keys)
    for key, v in isdb.items():
        if len(out) >= k:
            break
        if key in seen:
            continue
        s = smiles_of(key)
        if s:
            out.append((key, s, *map(float, v), fp_of(key)))
    return out


def as_relatives(isdb_rels) -> list:
    """The ISDB relatives as the generator's Relative, at provenance ranks RANK0 + 1, RANK0 + 2, ..."""
    from predict.class3.generate import Relative
    return [Relative(r[0], r[1], RANK0 + j + 1, r[2], r[3]) for j, r in enumerate(isdb_rels)]


def analogue_dict(measured: dict, isdb_rels) -> dict:
    """The analogue dict the channel's features read: the measured analogues, then the ISDB relatives' (SIM, cos, ent, dm)."""
    if not isdb_rels:
        return measured
    a = dict(measured)
    for r in isdb_rels:
        if r[0] in a:
            raise ValueError(f"ISDB relative {r[0]} is a measured analogue")
        a[r[0]] = (r[2], r[3], r[4], r[5])
    return a


def flag_column(cands, isdb_rels) -> np.ndarray:
    """(n,) 1.0 where every provenance relative of the candidate is an ISDB relative."""
    keys = {r[0] for r in isdb_rels}
    return np.array([float(bool(keys) and all(p[1] in keys for p in c.provenance)) for c in cands], np.float64)


class _Rows:
    """Row lookup over the base fingerprints and the extra ones appended after them."""

    def __init__(self, base: np.ndarray, extra: np.ndarray):
        self.base, self.extra, self.n = base, extra, len(base)

    def __getitem__(self, idx):
        idx = np.asarray(idx, np.int64)
        out = np.empty((len(idx), self.base.shape[1]), np.uint8)
        b = idx < self.n
        out[b] = self.base[idx[b]]
        out[~b] = self.extra[idx[~b] - self.n]
        return out


class Structures:
    """predict.scorers.analogue.Structures with the ISDB relatives' fingerprints added for the keys it lacks (the
    library table's fingerprint is kept for a key it holds)."""

    def __init__(self, base, isdb_rels):
        add = [r for r in isdb_rels if r[0] not in base.row]
        extra = {r[0]: len(base.fp) + i for i, r in enumerate(add)}
        self.row = ChainMap(extra, base.row)
        self.fp = _Rows(base.fp, np.stack([np.frombuffer(r[6], np.uint8) for r in add]) if add else np.zeros((0, base.fp.shape[1]), np.uint8))


def structures_for(base, isdb_rels):
    """The structure table a molecule's features read: `base` itself without ISDB relatives."""
    return Structures(base, isdb_rels) if isdb_rels and base is not None else base
