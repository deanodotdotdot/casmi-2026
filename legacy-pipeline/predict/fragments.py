"""A MetFrag-style fragment check (docs/merges/merge_reranker.md, section 1): how much of a query spectrum the bond-cut
fragments of a candidate structure explain. This is a cheap combinatorial check, not MetFrag: no scoring of bond
energies, no fragment tree beyond two cuts, no neutral-loss rules.

The rules, exactly:

  bonds        a bond is cuttable when it is a single bond (RDKit bond type SINGLE) and not aromatic. Acyclic cuttable
               bonds (not in any ring) are cut alone and in pairs; ring bonds are cut only in pairs of cuttable bonds
               of the same ring of RDKit's smallest set of smallest rings (a ring needs two cuts). No other
               combination is enumerated (no ring pair plus an acyclic bond, no pair across two rings).
  large        a structure with more than PAIR_MAX_HEAVY (60) heavy atoms gets the single cuts only (no pairs at all).
  fragments    the connected components of the molecular graph after the cuts, plus the uncut structure itself (zero
               cuts: it explains the precursor ion when the spectrum keeps it). A component with fewer than MIN_HEAVY
               (2) heavy atoms is dropped. A cut set that does not disconnect the graph (two bonds of a fused ring
               whose atoms stay connected through the other ring) adds nothing new.
  mass         a fragment's neutral mass is the sum over its atoms of the atom's monoisotopic mass (the most common
               isotope, or the isotope the SMILES names) plus its hydrogens (RDKit's total H count) times the
               hydrogen atom mass; formal charges are ignored (an electron is 0.00055 Da). The masses are kept as
               float32 (about 0.06 mDa of rounding at 1,000 Da against a 10 mDa tolerance), unique and sorted, so that
               the cache under build/merge/fragments/ holds exactly what a fresh computation gives.
  ions         each fragment as a singly charged ion with a hydrogen rearrangement of -2 to +2 hydrogens:
               m/z = mass + k * H_ATOM + PROTON for a positive-mode spectrum, mass + k * H_ATOM - PROTON for a negative
               one, k in -2..2 (protonated or deprotonated whatever the spectrum's adduct; clean.adducts.PROTON).
  matching     a peak is explained when some fragment ion lies within max(TOL_DA, TOL_PPM * 1e-6 * peak m/z) of it
               (0.01 Da or 20 ppm, whichever is larger); each peak counts at most once however many ions match it.
  feature      per spectrum: the explained intensity share sum(sqrt(intensity of explained peaks)) / sum(sqrt(intensity of
               all peaks)) (the cosine's weighting) and the share of peaks explained; per molecule and candidate the
               mean and the max of each over the molecule's spectra that have peaks (NaN when none has, or when the
               SMILES does not parse). Deterministic; RDKit and numpy only.

  fragment_masses(smiles)               the sorted unique neutral fragment masses of one structure (None: unparsable)
  fragment_many(smiles, processes)      the same for many, through a process pool (benchmark.scorer's pattern)
  FragmentCache(directory)              the per-candidate mass lists keyed by the pool's molecule key, as parquet shards
  spectrum_shares(masses, spectra)      (explained intensity share, peak share) per spectrum
  candidate_features(masses, spectra)   the four per-molecule features: explained mean and max, peaks mean and max
"""
from __future__ import annotations

import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from clean.adducts import ADDUCTS, PROTON

H_ATOM = 1.00782503207  # the 1H atom
H_SHIFTS = np.arange(-2, 3, dtype=np.float64)  # hydrogen rearrangements
TOL_DA, TOL_PPM = 0.01, 20.0
MIN_HEAVY = 2
PAIR_MAX_HEAVY = 60
FEATURES = ("frag_explained_mean", "frag_explained_max", "frag_peaks_mean", "frag_peaks_max")

_PT = None


def _atom_mass(atom) -> float:
    global _PT
    if _PT is None:
        from rdkit import Chem
        _PT = Chem.GetPeriodicTable()
    z, iso = atom.GetAtomicNum(), atom.GetIsotope()
    m = _PT.GetMassForIsotope(z, iso) if iso else _PT.GetMostCommonIsotopeMass(z)
    return m + atom.GetTotalNumHs() * H_ATOM


def _find(parent: list, i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def _components(n: int, edges, skip: set) -> list:
    """Component label per atom of the graph with `edges` minus the edge indices in `skip`."""
    parent = list(range(n))
    for e, (a, b) in enumerate(edges):
        if e in skip:
            continue
        ra, rb = _find(parent, a), _find(parent, b)
        if ra != rb:
            parent[ra] = rb
    return [_find(parent, i) for i in range(n)]


def fragment_masses(smiles: str) -> np.ndarray | None:
    """The sorted unique neutral fragment masses (float32 values, as float64) of one structure by the rules of the
    module docstring; None when RDKit cannot parse the SMILES."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    atoms = list(mol.GetAtoms())
    n = len(atoms)
    mass = np.array([_atom_mass(a) for a in atoms])
    heavy = np.array([a.GetAtomicNum() > 1 for a in atoms], np.int64)
    edges, bridge, ring_cut = [], [], set()
    for b in mol.GetBonds():
        e = len(edges)
        edges.append((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        cuttable = b.GetBondType() == Chem.BondType.SINGLE and not b.GetIsAromatic()
        if cuttable and not b.IsInRing():
            bridge.append(e)
        elif cuttable:
            ring_cut.add(e)
    out_m, out_h = [], []

    def add(m, h) -> None:
        out_m.append(np.atleast_1d(np.asarray(m, np.float64)))
        out_h.append(np.atleast_1d(np.asarray(h, np.int64)))

    # zero cuts: the connected components of the structure (the structure itself when it is one piece)
    comp0 = np.array(_components(n, edges, set()))
    labels0, inv0 = np.unique(comp0, return_inverse=True)
    add(np.bincount(inv0, weights=mass), np.bincount(inv0, weights=heavy).astype(np.int64))
    pairs = int(heavy.sum()) <= PAIR_MAX_HEAVY
    if bridge:
        # contract every bond but the cuttable acyclic ones: the cuttable acyclic bonds are bridges, so the contracted
        # graph is a forest whose edges are exactly those bonds
        node = np.unique(_components(n, edges, set(bridge)), return_inverse=True)[1]
        n_node = int(node.max()) + 1
        node_m = np.bincount(node, weights=mass, minlength=n_node)
        node_h = np.bincount(node, weights=heavy, minlength=n_node).astype(np.int64)
        adj = [[] for _ in range(n_node)]
        for j, e in enumerate(bridge):
            a, b = node[edges[e][0]], node[edges[e][1]]
            adj[a].append((b, j))
            adj[b].append((a, j))
        child = np.zeros(len(bridge), np.int64)  # the bridge's endpoint farther from the root
        tree = np.full(n_node, -1, np.int64)
        tin, tout = np.zeros(n_node, np.int64), np.zeros(n_node, np.int64)
        sub_m, sub_h = node_m.copy(), node_h.copy()
        clock = 0
        for root in range(n_node):
            if tree[root] >= 0:
                continue
            tree[root] = root
            stack, order = [(root, -1, 0)], []
            while stack:  # iterative DFS: tin on entry, tout after the subtree
                v, pe, state = stack.pop()
                if state == 0:
                    tin[v] = clock
                    clock += 1
                    order.append(v)
                    stack.append((v, pe, 1))
                    for w, j in adj[v]:
                        if j != pe and tree[w] < 0:
                            tree[w] = root
                            child[j] = w
                            stack.append((w, j, 0))
                else:
                    tout[v] = clock
            for v in reversed(order):  # subtree sums, children before parents
                for w, j in adj[v]:
                    if child[j] == w and tin[w] > tin[v]:
                        sub_m[v] += sub_m[w]
                        sub_h[v] += sub_h[w]
        tot_m = np.bincount(tree, weights=node_m, minlength=n_node)
        tot_h = np.bincount(tree, weights=node_h, minlength=n_node).astype(np.int64)
        c = child
        T_m, T_h = tot_m[tree[c]], tot_h[tree[c]]
        add(sub_m[c], sub_h[c])  # single cuts: the child's side and the rest of its tree
        add(T_m - sub_m[c], T_h - sub_h[c])
        if pairs and len(bridge) > 1:
            i, j = np.triu_indices(len(bridge), 1)
            ci, cj = c[i], c[j]
            same = tree[ci] == tree[cj]
            i, j, ci, cj = i[same], j[same], ci[same], cj[same]
            T_m, T_h = tot_m[tree[ci]], tot_h[tree[ci]]
            j_under_i = (tin[ci] <= tin[cj]) & (tin[cj] < tout[ci])
            i_under_j = (tin[cj] <= tin[ci]) & (tin[ci] < tout[cj])
            nested = j_under_i | i_under_j
            inner = np.where(j_under_i, cj, ci)  # the deeper child of a nested pair
            outer = np.where(j_under_i, ci, cj)
            # nested: the inner subtree, the outer subtree without it, the rest of the tree
            add(np.where(nested, sub_m[inner], sub_m[ci]), np.where(nested, sub_h[inner], sub_h[ci]))
            add(np.where(nested, sub_m[outer] - sub_m[inner], sub_m[cj]), np.where(nested, sub_h[outer] - sub_h[inner], sub_h[cj]))
            add(np.where(nested, T_m - sub_m[outer], T_m - sub_m[ci] - sub_m[cj]), np.where(nested, T_h - sub_h[outer], T_h - sub_h[ci] - sub_h[cj]))
    if pairs and ring_cut:
        done = set()
        for ring in mol.GetRingInfo().BondRings():
            cut = sorted(e for e in ring if e in ring_cut)
            for x in range(len(cut)):
                for y in range(x + 1, len(cut)):
                    pair = (cut[x], cut[y])
                    if pair in done:
                        continue
                    done.add(pair)
                    lab = np.unique(_components(n, edges, set(pair)), return_inverse=True)[1]
                    if lab.max() == inv0.max():  # still connected: nothing new
                        continue
                    add(np.bincount(lab, weights=mass), np.bincount(lab, weights=heavy).astype(np.int64))
    m, h = np.concatenate(out_m), np.concatenate(out_h)
    return np.unique(m[h >= MIN_HEAVY].astype(np.float32)).astype(np.float64)


def _fragment_one(smiles: str):
    return fragment_masses(smiles)


def fragment_many(smiles_list, processes: int = 1, chunksize: int = 64) -> list:
    """fragment_masses of each SMILES, in order; a process pool (spawned, as benchmark.scorer.keys_and_compositions
    does) when there are enough of them."""
    smiles_list = list(smiles_list)
    if processes <= 1 or len(smiles_list) < 200:
        return [fragment_masses(s) for s in smiles_list]
    with get_context("spawn").Pool(processes) as pool:
        return pool.map(_fragment_one, smiles_list, chunksize=chunksize)


class FragmentCache:
    """The per-candidate fragment mass lists keyed by the pool's molecule key, as parquet shards under a directory
    (build/merge/fragments/ on the benchmark): `get` computes the keys the shards lack (through fragment_many) and
    writes them as a new shard. A key whose SMILES does not parse is stored with a null list."""

    def __init__(self, directory, log=print):
        self.dir = Path(directory) if directory is not None else None
        self.log = log
        self.masses: dict = {}
        self.timing = {"computed": 0, "seconds": 0.0}
        if self.dir is not None and self.dir.exists():
            import pyarrow.parquet as pq
            t0 = time.time()
            for p in sorted(self.dir.glob("part-*.parquet")):
                t = pq.read_table(p)
                keys = t.column("molecule_key").to_pylist()
                col = t.column("masses").combine_chunks()
                offs = col.offsets.to_numpy()
                flat = col.values.to_numpy(zero_copy_only=False).astype(np.float64)
                valid = col.is_valid().to_numpy(zero_copy_only=False)
                for k, a, b, ok in zip(keys, offs[:-1], offs[1:], valid):
                    self.masses[k] = flat[a:b] if ok else None
            if self.masses:
                log(f"fragments: {len(self.masses):,} candidates from {self.dir} ({time.time() - t0:.1f} s)")

    def get(self, keys, smiles_of, processes: int = 1) -> dict:
        """{key: masses or None} for `keys`; `smiles_of(key)` gives a key's SMILES."""
        keys = list(dict.fromkeys(keys))
        todo = [k for k in keys if k not in self.masses]
        if todo:
            t0 = time.time()
            res = fragment_many([smiles_of(k) for k in todo], processes)
            secs = time.time() - t0
            self.masses.update(zip(todo, res))
            self.timing["computed"] += len(todo)
            self.timing["seconds"] += secs
            self.log(f"fragments: {len(todo):,} candidates fragmented in {secs:.1f} s on {processes} processes "
                     f"({1000 * secs * max(processes, 1) / len(todo):.2f} ms per candidate per process)")
            if self.dir is not None:
                self.write(todo, res)
        return {k: self.masses[k] for k in keys}

    def write(self, keys, masses) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq
        self.dir.mkdir(parents=True, exist_ok=True)
        i = len(list(self.dir.glob("part-*.parquet")))
        arr = pa.array([None if m is None else np.asarray(m, np.float32) for m in masses], pa.list_(pa.float32()))
        pq.write_table(pa.table({"molecule_key": pa.array(list(keys), pa.string()), "masses": arr}), self.dir / f"part-{i:05d}.parquet", compression="zstd")


# -------------------------------------------------------------------------------------------------------- the matching

def spectrum_view(spec: dict):
    """(mz, intensity, positive) of a ranker spectrum dict (mz, it, adduct); None for an adduct without a polarity."""
    a = ADDUCTS.get(spec["adduct"])
    if a is None:
        return None
    return np.asarray(spec["mz"], np.float64), np.asarray(spec["it"], np.float64), a[0] > 0


class PreparedSpectra:
    """Query-only matching work shared by all candidates of one molecule.

    Peaks are concatenated by polarity so each candidate needs at most two ion searches. Per-spectrum slices keep
    the original intensity sums and means, including empty/unknown spectra and zero or negative intensities.
    """

    def __init__(self, spectra: list):
        self.n = len(spectra)
        self.groups = []
        for positive in (True, False):
            peaks, tolerances, members = [], [], []
            offset = 0
            for i, sp in enumerate(spectra):
                if sp is None or len(sp[0]) == 0 or bool(sp[2]) != positive:
                    continue
                mz, it, _ = sp
                w = np.sqrt(np.clip(it, 0.0, None))
                members.append((i, offset, offset + len(mz), w, w.sum()))
                offset += len(mz)
                peaks.append(mz)
                tolerances.append(np.maximum(TOL_DA, TOL_PPM * 1e-6 * mz))
            if members:
                self.groups.append((positive, np.concatenate(peaks), np.concatenate(tolerances), members))

    def shares(self, masses: np.ndarray | None) -> np.ndarray:
        out = np.full((self.n, 2), np.nan)
        if masses is None:
            return out
        shifted = (np.asarray(masses, np.float64)[:, None] + H_SHIFTS[None, :] * H_ATOM).ravel()
        shifted.sort()
        for positive, mz, tol, members in self.groups:
            ions = shifted + (PROTON if positive else -PROTON)
            if len(ions) == 0:
                for i, *_ in members:
                    out[i] = 0.0, 0.0
                continue
            j = np.searchsorted(ions, mz)
            lo = np.abs(mz - ions[np.clip(j - 1, 0, len(ions) - 1)])
            hi = np.abs(ions[np.clip(j, 0, len(ions) - 1)] - mz)
            hit = np.minimum(lo, hi) <= tol
            for i, a, b, w, total in members:
                matched = hit[a:b]
                out[i] = (w[matched].sum() / total if total > 0 else 0.0), matched.mean()
        return out


def spectrum_shares(masses: np.ndarray | None, spectra: list | PreparedSpectra) -> np.ndarray:
    """(n_spectra, 2): the explained intensity share and the explained peak share of each spectrum ((mz, intensity,
    positive) triples, or None); NaN for a spectrum without peaks or a polarity, and for every spectrum when `masses` is
    None (an unparsable structure). Pass PreparedSpectra to reuse the query-only calculations across candidates."""
    prepared = spectra if isinstance(spectra, PreparedSpectra) else PreparedSpectra(spectra)
    return prepared.shares(masses)


def candidate_features(masses: np.ndarray | None, spectra: list | PreparedSpectra) -> np.ndarray:
    """(4,): FEATURES, the mean and the max over the spectra with peaks of the explained intensity share and of the
    explained peak share; NaN when no spectrum has peaks or the structure does not parse."""
    s = spectrum_shares(masses, spectra)
    ok = ~np.isnan(s[:, 0])
    if not ok.any():
        return np.full(4, np.nan)
    s = s[ok]
    return np.array([s[:, 0].mean(), s[:, 0].max(), s[:, 1].mean(), s[:, 1].max()])
