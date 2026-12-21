"""Answer-blind, query-local stochastic molecular graph search.

No corpus, label file, fitted model, evaluator or filesystem access in this module.
Mass-compatible seed compositions are hypotheses, never oracle query formulas.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from collections import Counter
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

ARMS = ("posterior_annealing", "population_crossover", "disagreement_particles")
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
PROPOSALS = 4096
EXTRA_CAP = 600
SEED_LIMIT = 64
POSTERIOR_REFS = 32


@dataclass(frozen=True)
class Reference:
    key: str
    smiles: str
    rank: int
    sim: float
    cos: float


@dataclass
class State:
    smiles: str
    mol: object
    fp: np.ndarray
    mass: float
    formula: str
    depth: int = 0


def state(mol, mass, depth=0):
    try:
        mol = Chem.Mol(mol)
        Chem.SanitizeMol(mol)
        Chem.RemoveStereochemistry(mol)
        if len(Chem.GetMolFrags(mol)) != 1 or any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
            return None
        m = float(Descriptors.ExactMolWt(mol))
        if abs(m - mass) > mass * 5e-6:
            return None
        s = Chem.MolToSmiles(mol)
        return State(s, mol, FP.GetFingerprintAsNumPy(mol).astype(np.float32), m,
                     rdMolDescriptors.CalcMolFormula(mol), depth)
    except (ValueError, RuntimeError):
        return None


def rng_for(query_id, arm):
    digest = hashlib.sha256(f"20261107|dn15-search|{query_id}|{arm}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def posterior(refs):
    """A visible spectral-neighbour proxy, deliberately not called calibrated."""
    bits, weights = [], []
    for r in refs[:POSTERIOR_REFS]:
        if not r.smiles:
            continue
        m = Chem.MolFromSmiles(r.smiles)
        if m is not None:
            bits.append(FP.GetFingerprintAsNumPy(m).astype(np.float32))
            weights.append(max(0., r.cos) ** 3 + .001)
    if not bits:
        return np.full(2048, .001), 40
    b = np.asarray(bits)
    p = np.average(b, axis=0, weights=weights)
    return np.clip(p, .001, .999), int(np.median(b.sum(axis=1)))


def similarity(f, p):
    dot = float(f @ p)
    return dot / max(1e-12, float(f.sum() + p.sum()) - dot)


def likelihood(f, p):
    # Average log-likelihood over the union of candidate/analogue active bits;
    # all-zero coordinates cannot dominate the objective.
    active = (p > .001001) | (f > 0)
    return float(np.mean((f * np.log(p) + (1 - f) * np.log1p(-p))[active])) if active.any() else 0.


def disagreement(st, p):
    info = rdFingerprintGenerator.AdditionalOutput()
    info.AllocateBitInfoMap()
    FP.GetFingerprint(st.mol, additionalOutput=info)
    w = np.full(st.mol.GetNumAtoms(), .1)
    for bit, envs in info.GetBitInfoMap().items():
        for center, radius in envs:
            if radius > 0:
                w[center] += 1 - p[bit]
    return w / w.sum()


def mutate(st, mass, rng, atom_weights=None):
    """One generic topology/label/bond-order proposal, no reaction table.

    Formula and charge are checked after sanitization. Kekulization permits
    scaffold changes instead of protecting the seed's entire aromatic core.
    """
    m = Chem.Mol(st.mol)
    try:
        Chem.Kekulize(m, clearAromaticFlags=True)
    except ValueError:
        return None, "kekulize"
    n = m.GetNumAtoms()
    if n < 3 or m.GetNumBonds() < 2:
        return None, "small"
    rw = Chem.RWMol(m)
    op = int(rng.integers(4))
    edges = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondType()) for b in m.GetBonds()]
    if atom_weights is None:
        i = int(rng.integers(len(edges)))
    else:
        ew = np.array([atom_weights[a] + atom_weights[b] for a, b, _ in edges])
        i = int(rng.choice(len(edges), p=ew / ew.sum()))
    a, b, bt = edges[i]
    try:
        if op == 0:  # relocate an edge, potentially changing rings and branch topology
            if rng.random() < .5:
                a, b = b, a
            c = int(rng.integers(n))
            if c in (a, b) or rw.GetBondBetweenAtoms(a, c):
                return None, "edge_slide"
            rw.RemoveBond(a, b)
            rw.AddBond(a, c, bt)
        elif op == 1:  # degree-preserving switch can change the global scaffold
            c, d, dt = edges[int(rng.integers(len(edges)))]
            if bt != dt or len({a, b, c, d}) != 4:
                return None, "edge_switch"
            if rng.random() < .5:
                c, d = d, c
            if rw.GetBondBetweenAtoms(a, d) or rw.GetBondBetweenAtoms(c, b):
                return None, "edge_switch"
            rw.RemoveBond(a, b)
            rw.RemoveBond(c, d)
            rw.AddBond(a, d, bt)
            rw.AddBond(c, b, bt)
        elif op == 2:  # exchange complete atom labels, then require the same formula
            a = int(rng.choice(n, p=atom_weights)) if atom_weights is not None else int(rng.integers(n))
            b = int(rng.integers(n))
            aa, ab = Chem.Atom(m.GetAtomWithIdx(a)), Chem.Atom(m.GetAtomWithIdx(b))
            if a == b or (aa.GetAtomicNum(), aa.GetFormalCharge()) == (ab.GetAtomicNum(), ab.GetFormalCharge()):
                return None, "atom_exchange"
            rw.ReplaceAtom(a, ab)
            rw.ReplaceAtom(b, aa)
        else:  # move one pi bond, without presupposing a named functional group
            c, d, dt = edges[int(rng.integers(len(edges)))]
            if {bt, dt} != {Chem.BondType.SINGLE, Chem.BondType.DOUBLE}:
                return None, "order_exchange"
            rw.GetBondBetweenAtoms(a, b).SetBondType(dt)
            rw.GetBondBetweenAtoms(c, d).SetBondType(bt)
        out = state(rw.GetMol(), mass, st.depth + 1)
        if out is None or out.formula != st.formula or out.smiles == st.smiles:
            return None, ("edge_slide", "edge_switch", "atom_exchange", "order_exchange")[op]
        return out, ("edge_slide", "edge_switch", "atom_exchange", "order_exchange")[op]
    except (ValueError, RuntimeError):
        return None, "invalid"


def cuts(st):
    """Connected single-cut halves with retained attachment atoms; query-local."""
    out = []
    for b in st.mol.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        a, z = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        rw = Chem.RWMol(st.mol)
        rw.RemoveBond(a, z)
        mapping = []
        try:
            frags = Chem.GetMolFrags(rw.GetMol(), asMols=True, sanitizeFrags=True, fragsMolAtomMapping=mapping)
            if len(frags) != 2:
                continue
            for i, j in ((0, 1), (1, 0)):
                ia = mapping[i].index(a if a in mapping[i] else z)
                ja = mapping[j].index(z if z in mapping[j] else a)
                out.append((frags[i], ia, frags[j], ja, rdMolDescriptors.CalcMolFormula(frags[j])))
        except (ValueError, RuntimeError):
            pass
    return out


def crossover(a, b, mass, rng, cut_cache):
    if a.smiles == b.smiles or a.formula != b.formula:
        return None
    ca = cut_cache.setdefault(a.smiles, None)
    if ca is None:
        ca = cut_cache[a.smiles] = cuts(a)
    cb = cut_cache.setdefault(b.smiles, None)
    if cb is None:
        cb = cut_cache[b.smiles] = cuts(b)
    matches = [(x, y) for x in ca for y in cb if x[4] == y[4]]
    if not matches:
        return None
    x, y = matches[int(rng.integers(len(matches)))]
    core, anchor, donor, donor_anchor = x[0], x[1], y[2], y[3]
    try:
        rw = Chem.RWMol(Chem.CombineMols(core, donor))
        rw.AddBond(anchor, core.GetNumAtoms() + donor_anchor, Chem.BondType.SINGLE)
        out = state(rw.GetMol(), mass, max(a.depth, b.depth) + 1)
        return out if out and out.formula == a.formula and out.smiles not in (a.smiles, b.smiles) else None
    except (ValueError, RuntimeError):
        return None


def scaffold(st):
    return MurckoScaffold.MurckoScaffoldSmiles(mol=st.mol) or f"acyclic:{st.formula}"


def diverse_population(states, p, limit=32):
    """Objective ranking with four survivors per scaffold, then fill spare slots."""
    unique = {s.smiles: s for s in states}
    ordered = sorted(unique.values(), key=lambda s: (-likelihood(s.fp, p), s.smiles))
    counts, keep, rest = Counter(), [], []
    for s in ordered:
        sc = scaffold(s)
        if counts[sc] < 4 and len(keep) < limit:
            keep.append(s)
            counts[sc] += 1
        else:
            rest.append(s)
    return (keep + rest)[:limit]


def run_search(arm, query_id, mass, refs, seed_smiles, proposals=PROPOSALS):
    """Pure generation entry. It accepts no answer, group, true formula or label.

    Returns every distinct valid generated SMILES before metric-key deduplication
    and the fixed cap; the evaluation adapter owns those shared contracts.
    """
    if arm not in ARMS:
        raise ValueError(arm)
    if proposals % 32:
        raise ValueError("budget must be divisible by 32")
    rng = rng_for(query_id, arm)
    p, density = posterior(refs)
    seeds = {}
    for smi in seed_smiles:
        m = Chem.MolFromSmiles(smi)
        st = state(m, mass) if m is not None else None
        if st:
            seeds.setdefault(st.smiles, st)
    seeds = list(seeds.values())[:SEED_LIMIT]
    stats = Counter(attempts=0, valid_moves=0, accepted_moves=0, crossover_valid=0,
                    resamples=0, restarts=0, max_depth=0, seeds=len(seeds))
    archive = {}
    if not seeds:
        return [], dict(stats)

    def record(out, op):
        stats["attempts"] += 1
        stats[f"attempt_{op}"] += 1
        if out is not None:
            stats["valid_moves"] += 1
            stats[f"valid_{op}"] += 1
            stats["max_depth"] = max(stats["max_depth"], out.depth)
            # Preserve all proposals, even ones the optimizer declines to follow.
            value = (similarity(out.fp, p), out.depth, out.mass)
            if out.smiles not in archive or value[0] > archive[out.smiles][0]:
                archive[out.smiles] = value

    if arm == "posterior_annealing":
        factors = (.6, .8, 1., 1.2) * 2
        stats["targets"] = 8
        stats["target_min_bits"] = int(round(density * .6))
        stats["target_max_bits"] = int(round(density * 1.2))
        for chain, factor in enumerate(factors):
            k = max(1, min(2048, int(round(density * factor))))
            # Sample without replacement: uncertainty persists within each density.
            target = np.zeros(2048)
            target[rng.choice(2048, k, replace=False, p=p / p.sum())] = 1.
            current = seeds[int(rng.integers(len(seeds)))]
            score = similarity(current.fp, target)
            for step in range(proposals // 8):
                out, op = mutate(current, mass, rng)
                record(out, op)
                if out is None:
                    continue
                new = similarity(out.fp, target)
                temp = .08 * (.01 / .08) ** (step / max(1, proposals // 8 - 1))
                if new >= score or rng.random() < np.exp((new - score) / temp):
                    current, score = out, new
                    stats["accepted_moves"] += 1
    elif arm == "population_crossover":
        pop = diverse_population(seeds, p)
        cut_cache = {}
        for generation in range(proposals // 64):
            children = []
            def parent():
                x, y = [pop[int(rng.integers(len(pop)))] for _ in range(2)]
                return max((x, y), key=lambda s: (likelihood(s.fp, p), s.smiles))
            for proposal in range(64):
                a = parent()
                if proposal % 2 == 0:
                    out, op = crossover(a, parent(), mass, rng, cut_cache), "crossover"
                else:
                    out, op = mutate(a, mass, rng)
                record(out, op)
                if out:
                    children.append(out)
                    stats["accepted_moves"] += 1
                    stats["crossover_valid"] += op == "crossover"
            pop = diverse_population([*pop, *children, seeds[generation % len(seeds)]], p)
            # Bound caches by one generation.
            cut_cache.clear()
    else:
        pop = [seeds[i % len(seeds)] for i in range(32)]
        for epoch in range(proposals // 128):
            moved = []
            for i, original in enumerate(pop):
                current = seeds[int(rng.integers(len(seeds)))] if i < 8 else original
                stats["restarts"] += i < 8
                for _ in range(4):
                    out, op = mutate(current, mass, rng, disagreement(current, p))
                    record(out, op)
                    if out:
                        current = out
                        stats["accepted_moves"] += 1
                moved.append(current)
            f = np.stack([s.fp for s in moved])
            dot = f @ f.T
            tan = dot / np.maximum(1, f.sum(1)[:, None] + f.sum(1)[None, :] - dot)
            diversity = 1 - (tan.sum(1) - 1) / 31
            scores = np.array([similarity(s.fp, p) for s in moved]) + .15 * diversity
            weights = np.exp((scores - scores.max()) / .08)
            weights /= weights.sum()
            positions = (rng.random() + np.arange(32)) / 32
            ix = np.searchsorted(np.cumsum(weights), positions).clip(max=31)
            pop = [moved[int(i)] for i in ix]
            stats["resamples"] += 1
    stats["unique_valid"] = len(archive)
    # Common ranking for the archive, fixed before any comparative reading.
    ordered = sorted(archive, key=lambda s: (-archive[s][0], s))
    return [{"smiles": s, "objective": archive[s][0], "depth": archive[s][1], "mass": archive[s][2]} for s in ordered], dict(stats)
