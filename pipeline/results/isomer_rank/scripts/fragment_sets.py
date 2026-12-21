"""The bond-cut fragments of fragments.py with their atom sets, and one cut deeper (17 November 2026; the experiment
fragment_variants.py).

fragments.structure keeps each fragment's mass and kind only. Here every fragment keeps the atoms it holds, so that
two explained peaks can be read as nested (the lighter fragment a proper substructure of the heavier: a neutral loss
between two fragment ions), and a fragment can be cut once more:

  kind 1  one acyclic cut (both sides)                         as fragments.py
  kind 2  two cuts of one ring (every component)               as fragments.py
  kind 3  two acyclic cuts (the three pieces)                  as fragments.py
  kind 4  a kind-2 or kind-3 piece cut once more at an acyclic cuttable bond inside it (a ring opening and an acyclic
          cut, or three acyclic cuts); only with deep=True, and like the pairs only for a structure of at most
          PAIR_MAX_HEAVY heavy atoms

The masses, the cuttable bonds, MIN_HEAVY and PAIR_MAX_HEAVY are fragments.py's; the unique float32 masses of kinds 1 to
3 with their best kind are fragments.structure's (pipeline/results/isomer_rank/scripts/fragment_variants.py checks it).
"""
from __future__ import annotations

import numpy as np

from pipeline.isomer_rank import fragments as F


class Sets:
    __slots__ = ("mass", "kind", "atoms")

    def __init__(self, mass, kind, atoms):
        self.mass, self.kind, self.atoms = mass, kind, atoms  # (n,) float64 (float32 values), (n,) int8, (n, n_atoms) bool


def structure_sets(smiles: str, deep: bool = False) -> Sets | None:
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    atoms = list(mol.GetAtoms())
    n = len(atoms)
    mass = np.array([F._atom_mass(a) for a in atoms])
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
    comp0 = np.array(F._components(n, edges, set()))
    inv0 = np.unique(comp0, return_inverse=True)[1]
    pairs = int(heavy.sum()) <= F.PAIR_MAX_HEAVY
    pieces, kinds = [], []
    A = np.zeros((0, n), bool)
    T = np.zeros((0, n), bool)
    if bridge:
        A = np.zeros((len(bridge), n), bool)
        for j, e in enumerate(bridge):
            lab = np.array(F._components(n, edges, {e}))
            A[j] = lab == lab[edges[e][0]]
        T = inv0[None, :] == inv0[np.array([edges[e][0] for e in bridge])][:, None]
        pieces += [A, T & ~A]
        kinds += [np.full(len(bridge), 1), np.full(len(bridge), 1)]
        if pairs and len(bridge) > 1:
            i, j = np.triu_indices(len(bridge), 1)
            same = (T[i] == T[j]).all(1) & T[i].any(1)
            i, j = i[same], j[same]
            Ti = T[i]
            for xi in (True, False):
                for xj in (True, False):
                    P = Ti & (A[i] if xi else ~A[i]) & (A[j] if xj else ~A[j])
                    P = P[P.any(1)]
                    pieces.append(P)
                    kinds.append(np.full(len(P), 3))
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
                    lab = np.unique(F._components(n, edges, set(pair)), return_inverse=True)[1]
                    if lab.max() == inv0.max():
                        continue
                    P = lab[None, :] == np.arange(lab.max() + 1)[:, None]
                    pieces.append(P)
                    kinds.append(np.full(len(P), 2))
    if not pieces:
        return Sets(np.zeros(0), np.zeros(0, np.int8), np.zeros((0, n), bool))
    P = np.vstack(pieces)
    K = np.concatenate(kinds)
    if deep and pairs and bridge:
        src = P[(K == 2) | (K == 3)]
        ea = np.array([edges[e][0] for e in bridge])
        eb = np.array([edges[e][1] for e in bridge])
        inside = src[:, ea] & src[:, eb]  # (n_src, n_bridge)
        pi, bj = np.nonzero(inside)
        if len(pi):
            D = np.vstack([src[pi] & A[bj], src[pi] & ~A[bj]])
            P = np.vstack([P, D])
            K = np.concatenate([K, np.full(len(D), 4)])
    h = P.astype(np.int64) @ heavy
    ok = h >= F.MIN_HEAVY
    P, K = P[ok], K[ok]
    # one row per atom set, its best (lowest) kind
    key = np.packbits(P, axis=1)
    o = np.lexsort((K,) + tuple(key[:, c] for c in range(key.shape[1] - 1, -1, -1)))
    P, K, key = P[o], K[o], key[o]
    first = np.r_[True, (key[1:] != key[:-1]).any(1)]
    P, K = P[first], K[first]
    m = (P.astype(np.float64) @ mass).astype(np.float32).astype(np.float64)
    return Sets(m, K.astype(np.int8), P)


def as_structure_masses(s: Sets) -> tuple[np.ndarray, np.ndarray]:
    """The unique masses of kinds 1 to 3 with their best kind: fragments.structure's frag and frag_kind."""
    keep = s.kind <= 3
    m, k = s.mass[keep].astype(np.float32), s.kind[keep]
    o = np.lexsort((k, m))
    m, k = m[o], k[o]
    first = np.r_[True, m[1:] != m[:-1]] if len(m) else np.zeros(0, bool)
    return m[first].astype(np.float64), k[first].astype(np.int8)


def explain_sets(sets: list, sp, kinds_max: int = 4):
    """For one spectrum: (slots (8, n, P) bool: kind 1..4 x |shift| 0/1; matches: per candidate a list of (peak,
    fragment index) pairs)."""
    n = len(sets)
    B = np.zeros((8, n, len(sp.mz)), bool)
    matches = [[] for _ in range(n)]
    tol = F.tolerance(sp.mz)
    for c, s in enumerate(sets):
        if s is None or len(s.mass) == 0:
            continue
        sel = s.kind <= kinds_max
        fm, fk, fi = s.mass[sel], s.kind[sel].astype(np.int64), np.flatnonzero(sel)
        for carrier in sp.carriers:
            for k in F.SHIFTS:
                ion = fm + k * F.H_ATOM + carrier
                d = np.abs(sp.mz[:, None] - ion[None, :]) <= tol[:, None]
                p, f = np.nonzero(d)
                if len(p):
                    B[2 * (fk[f] - 1) + abs(int(k)), c, p] = True
                    matches[c].extend(zip(p.tolist(), fi[f].tolist()))
    return B, matches


def nested_pairs(s: Sets, matches: list, n_peaks: int, mz: np.ndarray) -> np.ndarray:
    """(P, P) bool: peak p (lighter) and peak q (heavier) are both explained by the candidate with p's fragment a proper
    substructure of q's."""
    N = np.zeros((n_peaks, n_peaks), bool)
    if len(matches) < 2:
        return N
    pk = np.array([m[0] for m in matches])
    fr = np.array([m[1] for m in matches])
    uf, inv = np.unique(fr, return_inverse=True)
    S = s.atoms[uf]
    size = S.sum(1)
    sub = ((S[:, None, :] & ~S[None, :, :]).sum(2) == 0) & (size[:, None] < size[None, :])  # sub[a, b]: a inside b
    ok = sub[inv[:, None], inv[None, :]] & (mz[pk][:, None] < mz[pk][None, :])
    a, b = np.nonzero(ok)
    N[pk[a], pk[b]] = True
    return N
