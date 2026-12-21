"""Answer-blind, bounded formula/topology reconstruction.

Only mass, visible Relative objects and cleaned query peak tuples cross this API.
No structure corpus, learned fragment dictionary or pretrained generator is used.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import itertools as it
import math

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

from predict.class3.generate import Candidate, Relative

ARMS = ('edge_swap', 'atom_bond_reconstruction', 'formula_beam')
SEED = 20261107
NEW_CAP = 768
PARENT_CAP = 12
GRAPH_ATTEMPTS = 4096
BEAM_WIDTH = 24
BEAM_DEPTH = 20
BEAM_LAYER = 384
BEAM_ATTEMPTS = 6000  # per inferred formula, three formulas
FORMULA_K = 3
ELEMENTS = ('C', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br')
# Handwritten primitives, <= 6 heavy atoms; no data-derived motifs or answer fragments.
BLOCKS = ('C', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'CC', 'C=C', 'C#C',
          'C=O', 'C=N', 'C#N', 'C(=O)O', 'C(=O)N', 'S(=O)(=O)O', 'P(=O)(O)O',
          'c1ccccc1', 'c1ccncc1', 'c1ccoc1', 'c1ccsc1', 'c1cnc[nH]1',
          'C1CCCCC1', 'C1CCCC1', 'C1CCC1', 'C1CC1', 'N1CCCCC1', 'O1CCCC1')


@dataclass(frozen=True)
class Query:
    mass: float
    relatives: tuple[Relative, ...]
    spectra: tuple  # (mz tuple, intensity tuple, precursor_mz, adduct)


def stable(value):
    return hashlib.blake2b(f'{SEED}:{value}'.encode(), digest_size=8).hexdigest()


def canonical(mol):
    try:
        Chem.SanitizeMol(mol)
        if len(Chem.GetMolFrags(mol)) != 1 or any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
            return None
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToSmiles(mol)
    except (ValueError, RuntimeError):
        return None


def formula(mol):
    return rdMolDescriptors.CalcMolFormula(mol)


def kekule(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        return None
    Chem.RemoveStereochemistry(mol)
    try:
        Chem.Kekulize(mol, clearAromaticFlags=True)
    except (ValueError, RuntimeError):
        return None
    return mol


def edge_moves(mol):
    """Two disjoint edges -> cross-paired edges, retaining every atom's degree.

    Both old bonds must have the same order. Endpoints cannot coincide, and both
    new edges must be absent. Ring edges are included. Connectivity and valence
    are checked afterward. This is not a one-edge branch relocation.
    """
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondType()) for b in mol.GetBonds()]
    for (a, b, x), (c, d, y) in it.combinations(bonds, 2):
        if x != y or len({a, b, c, d}) != 4:
            continue
        for e, f in (((a, c), (b, d)), ((a, d), (b, c))):
            if mol.GetBondBetweenAtoms(*e) or mol.GetBondBetweenAtoms(*f):
                continue
            rw = Chem.RWMol(mol)
            rw.RemoveBond(a, b)
            rw.RemoveBond(c, d)
            rw.AddBond(*e, x)
            rw.AddBond(*f, x)
            yield rw.GetMol()


def atom_bond_moves(mol):
    """Swap two different element labels AND two unequal bond orders together.

    All heavy edges are retained but element-labelled topology changes. Unlike
    one-site exchange or double-bond migration, every proposal coordinates the
    two element changes with two bond-order changes. Formula/charge are checked
    after sanitization. Neutral C/N/O/S sites only; no charge/isotope reassignment.
    """
    atoms = [a.GetIdx() for a in mol.GetAtoms()
             if a.GetAtomicNum() in (6, 7, 8, 16) and not a.GetFormalCharge() and not a.GetIsotope()]
    pairs = [(a, b) for a, b in it.combinations(atoms, 2)
             if mol.GetAtomWithIdx(a).GetAtomicNum() != mol.GetAtomWithIdx(b).GetAtomicNum()]
    bonds = [(b.GetIdx(), int(b.GetBondTypeAsDouble())) for b in mol.GetBonds()]
    bp = [(a, b, x, y) for (a, x), (b, y) in it.combinations(bonds, 2) if x != y and x in (1, 2, 3) and y in (1, 2, 3)]
    # Deterministic shuffle avoids spending the entire finite budget at atom 0.
    total = len(pairs) * len(bp)
    stride = max(1, total // 2 + 1)
    while total and math.gcd(stride, total) != 1:
        stride += 1
    offset = int(stable(Chem.MolToSmiles(mol)), 16) % max(1, total)
    bt = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    for i in range(total):
        index = (offset + i*stride) % total
        a, b = pairs[index // len(bp)]
        p, q, x, y = bp[index % len(bp)]
        rw = Chem.RWMol(mol)
        za, zb = [mol.GetAtomWithIdx(i).GetAtomicNum() for i in (a, b)]
        for i, z in ((a, zb), (b, za)):
            atom = rw.GetAtomWithIdx(i)
            atom.SetAtomicNum(z)
            atom.SetNumExplicitHs(0)
            atom.SetNoImplicit(False)
        rw.GetBondWithIdx(p).SetBondType(bt[y])
        rw.GetBondWithIdx(q).SetBondType(bt[x])
        yield rw.GetMol()


def roundrobin(streams):
    streams = list(map(iter, streams))
    while streams:
        active = []
        for stream in streams:
            try:
                yield next(stream)
                active.append(stream)
            except StopIteration:
                pass
        streams = active


def graph_candidates(query, arm):
    RDLogger.DisableLog('rdApp.*')
    parents = []
    tol = query.mass * 5e-6
    for rel in query.relatives:
        mol = kekule(rel.smiles)
        if mol is None or mol.GetNumHeavyAtoms() > 64:
            continue
        if abs(Descriptors.ExactMolWt(mol) - query.mass) <= tol:
            parents.append((rel, mol))
            if len(parents) == PARENT_CAP:
                break
    out = {}
    valid = attempts = 0
    cap_reached = False
    initial = {Chem.MolToSmiles(Chem.MolFromSmiles(r.smiles), isomericSmiles=False) for r, _ in parents}
    def proposals(rel, mol, steps):
        target, charge = formula(mol), Chem.GetFormalCharge(mol)
        for q in (edge_moves(mol) if arm == 'edge_swap' else atom_bond_moves(mol)):
            yield rel, q, target, charge, steps
    def consume(streams, budget):
        nonlocal valid, attempts, cap_reached
        used = 0
        for rel, q, target, charge, steps in it.islice(roundrobin(streams), budget):
            attempts += 1
            used += 1
            s = canonical(q)
            if s is None or formula(q) != target or Chem.GetFormalCharge(q) != charge or s in initial:
                continue
            valid += 1
            if s not in out:
                out[s] = Candidate(s, float(Descriptors.ExactMolWt(q)), provenance=[])
            prov = (rel.rank, rel.key, tuple([arm] * steps), 1)
            if prov not in out[s].provenance:
                out[s].provenance.append(prov)
        cap_reached |= used >= budget
    first_budget = GRAPH_ATTEMPTS // 2 if arm == 'edge_swap' else GRAPH_ATTEMPTS
    consume([proposals(r, m, 1) for r, m in parents], first_budget)
    if arm == 'edge_swap':
        # A second coordinated swap creates up to four broken and four new edges.
        beam = sorted(out.values(), key=lambda c: (stable(c.smiles), c.smiles))[:16]
        by_key = {r.key: r for r, _ in parents}
        consume([proposals(by_key[c.provenance[0][1]], kekule(c.smiles), 2) for c in beam], GRAPH_ATTEMPTS - first_budget)
    counts = Counter((p[0], p[1], p[2]) for c in out.values() for p in c.provenance)
    for c in out.values():
        c.provenance = [(p[0], p[1], p[2], counts[p[:3]]) for p in c.provenance]
    return list(out.values()), {'parents': len(parents), 'attempts': attempts, 'valid_proposals': valid,
                              'search_saturated': cap_reached, 'inferred_formulas': sorted({formula(m) for _, m in parents})}


@lru_cache(maxsize=1)
def formula_grid():
    from predict.formula import MASS
    # At most one halogen species, max two atoms; neutral closed-shell formulas.
    halogens = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 1, 0), (0, 2, 0), (0, 0, 1), (0, 0, 2)]
    rows = [(c, n, o, s, p, *hal) for c in range(1, 41) for n in range(5) for o in range(13)
            for s in range(2) for p in range(2) for hal in halogens if c+n+o+s+p+sum(hal) <= 48]
    arr = np.array(rows, np.int16)
    masses = arr @ np.array([MASS[e] for e in ELEMENTS])
    return arr, masses


def infer_formulas(query):
    from predict import formula as F
    arr, heavy_mass = formula_grid()
    hs = np.rint((query.mass - heavy_mass) / F.H).astype(np.int16)
    dbe2 = 2 + 2*arr[:, 0] + arr[:, 1] + arr[:, 4] - hs - arr[:, 5:].sum(axis=1)
    err = np.abs(heavy_mass + hs * F.H - query.mass)
    ok = (hs >= 0) & (dbe2 >= 0) & (dbe2 % 2 == 0) & (err <= query.mass * 5e-6)
    indices = sorted(np.flatnonzero(ok), key=lambda i: (err[i], tuple(arr[i]), hs[i]))[:32]
    fs = [(''.join(f'{e}{int(n)}' for e, n in sorted(zip(ELEMENTS, arr[i])) if n), int(hs[i])) for i in indices]
    specs = F.spectra_of_specs(query.spectra)
    scores = F.formula_scores(fs, specs)
    ranked = sorted(range(len(indices)), key=lambda j: (-float(scores[j, 0]) if np.isfinite(scores[j, 0]) else 1.,
                                                      err[indices[j]], fs[j]))[:FORMULA_K]
    out = [(tuple(int(n) for n in arr[indices[j]]), int(hs[indices[j]]), fs[j][0],
            float(scores[j, 0]) if np.isfinite(scores[j, 0]) else None) for j in ranked]
    F._SPACE.clear()
    return out, int(ok.sum())


def counts(mol):
    c = Counter(a.GetSymbol() for a in mol.GetAtoms())
    return tuple(c[e] for e in ELEMENTS)


@lru_cache(maxsize=1)
def blocks():
    return tuple((s, Chem.MolFromSmiles(s), counts(Chem.MolFromSmiles(s))) for s in BLOCKS)


def hydrogens(mol):
    return sum(a.GetTotalNumHs() for a in mol.GetAtoms())


def joins(mol, block):
    # Symmetry-equivalent attachment atoms are visited once per molecule.
    def sites(m):
        ranks = Chem.CanonicalRankAtoms(m, breakTies=False)
        seen, out = set(), []
        for atom in m.GetAtoms():
            i = atom.GetIdx()
            if ranks[i] not in seen and atom.GetTotalNumHs() > 0:
                seen.add(ranks[i])
                out.append(i)
        return out
    for a, b in it.product(sites(mol), sites(block)):
        for order, bond in ((1, Chem.BondType.SINGLE), (2, Chem.BondType.DOUBLE)):
            if min(mol.GetAtomWithIdx(a).GetTotalNumHs(), block.GetAtomWithIdx(b).GetTotalNumHs()) < order:
                continue
            rw = Chem.RWMol(Chem.CombineMols(mol, block))
            # Explicit [nH] can lose its H when attached.
            for i in (a, mol.GetNumAtoms()+b):
                atom = rw.GetAtomWithIdx(i)
                if atom.GetNumExplicitHs():
                    atom.SetNumExplicitHs(max(0, atom.GetNumExplicitHs()-order))
            rw.AddBond(a, mol.GetNumAtoms()+b, bond)
            yield rw.GetMol()


def beam_formula(target, htarget):
    """Construct from primitives with atom-count and unsaturation feasibility.

    Fixed-width beam per construction depth. No intact reference seed. Cycles
    come from the primitive vocabulary; additional ring fusion is not supported.
    Finite depth/beam and formula/element bounds are explicit incompleteness.
    """
    tb = 1 + target[0] + (target[1] + target[4] - htarget - sum(target[5:])) / 2
    usable = [(s, m, c) for s, m, c in blocks() if all(x <= y for x, y in zip(c, target))]
    beam = [(s, m, c) for s, m, c in usable]
    finished = {}
    attempts = valid = 0
    layer_saturated = beam_saturated = False
    seen = set()
    def feasible(m, c):
        h = hydrogens(m)
        db = 1 + c[0] + (c[1] + c[4] - h - sum(c[5:])) / 2
        return db <= tb and all(x <= y for x, y in zip(c, target))
    def offer(s, m, c, dest):
        nonlocal valid
        if s in seen or not feasible(m, c):
            return
        seen.add(s)
        valid += 1
        if c == target:
            if hydrogens(m) == htarget:
                finished[s] = float(Descriptors.ExactMolWt(m))
        else:
            dest[s] = (s, m, c)
    initial = {}
    for s, m, c in beam:
        offer(s, m, c, initial)
    beam_saturated = len(initial) > BEAM_WIDTH
    beam = sorted(initial.values(), key=lambda x: (-sum(x[2]), stable(x[0]), x[0]))[:BEAM_WIDTH]
    depths = 0
    for depth in range(1, BEAM_DEPTH+1):
        if not beam or attempts >= BEAM_ATTEMPTS:
            break
        depths = depth
        def stream(state):
            _, m, c = state
            options = [(bs, b, tuple(x+y for x, y in zip(c, bc))) for bs, b, bc in usable
                       if all(x+y <= z for x, y, z in zip(c, bc, target))]
            options.sort(key=lambda x: stable((state[0], x[0], depth)))
            # Interleave blocks too; do not let a phenyl block monopolize sites.
            def each(b, newc):
                for q in joins(m, b):
                    yield q, newc
            return roundrobin([each(b, newc) for _, b, newc in options])
        dest = {}
        used = 0
        for q, c in it.islice(roundrobin([stream(state) for state in beam]), min(BEAM_LAYER, BEAM_ATTEMPTS-attempts)):
            attempts += 1
            used += 1
            s = canonical(q)
            if s is not None:
                offer(s, q, c, dest)
        # Prefer progress in each fixed depth, random-but-fixed tie-break for structural diversity.
        layer_saturated |= used >= BEAM_LAYER
        beam_saturated |= len(dest) > BEAM_WIDTH
        beam = sorted(dest.values(), key=lambda x: (-sum(x[2]), stable(x[0]), x[0]))[:BEAM_WIDTH]
    return finished, {'attempts': attempts, 'valid_proposals': valid, 'depths': depths,
                      'beam_saturated': beam_saturated, 'layer_saturated': layer_saturated,
                      'search_saturated': attempts >= BEAM_ATTEMPTS or depths >= BEAM_DEPTH or beam_saturated or layer_saturated}


def generate(query: Query, arm: str):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm != 'formula_beam':
        raw, stats = graph_candidates(query, arm)
    else:
        fs, n = infer_formulas(query)
        raw, details = [], []
        for target, h, comp, support in fs:
            products, meta = beam_formula(target, h)
            details.append({'formula': f'{comp}H{h}', 'support': support, **meta})
            # No invented parent provenance: the compatible ranker does not read it.
            raw.extend(Candidate(s, m) for s, m in products.items()
                       if abs(m-query.mass) <= query.mass*5e-6)
        raw = list({c.smiles: c for c in raw}.values())
        stats = {'parents': 0, 'attempts': sum(x['attempts'] for x in details),
                 'valid_proposals': sum(x['valid_proposals'] for x in details),
                 'search_saturated': any(x['search_saturated'] for x in details),
                 'formula_candidates': n, 'inferred_formulas': [x['formula'] for x in details], 'formula_details': details}
    # Ordering uses no labels; reserve NEW_CAP new slots separately from all baseline candidates.
    raw.sort(key=lambda c: (min((p[0] for p in c.provenance), default=0), stable(c.smiles), c.smiles))
    return raw, stats
