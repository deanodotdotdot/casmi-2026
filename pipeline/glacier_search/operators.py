"""Deliverable 2: Expanded Exact-Formula Evolutionary Operators (`pipeline.glacier_search.operators`).

Every emitted structure is strictly:
  - 1 connected component (no `.` fragments),
  - RDKit-sanitized & valence-valid,
  - stereo-free canonical SMILES,
  - 100% exact molecular formula preserved (`CalcMolFormula(product) == target_formula`).

Operators:
  1. Local regioisomer & functional-group moves (S4-inspired):
     - `relocate`, `flip_ester`, `flip_amide`, `carbonyl_shift`, `alkene_shift`, `ring_hetero_swap`
  2. Ring-topology exact-formula moves (NEW):
     - `cyclize_unsat`: intramolecular ring closure across a non-aromatic C=C or C=O to a nearby H-bearing
       atom at 5- or 6-membered ring distance (pi-bond + H -> ring single bond + saturated atom).
     - `ring_open_to_unsat`: cleave a non-aromatic ring single bond and introduce an adjacent C=C/C=O/C=N.
     - `ring_resize_56`: 5-ring + exocyclic CH <-> 6-ring expansion/contraction, plus fused 5+7 <-> 6+6 shift.
  3. Genetic BRICS + acyclic-linker exact-formula crossover (NEW):
     - `crossover_exact_formula(elites, target_formula, ...)` cuts Top-20 elites at BRICS and acyclic
       ester/amide/ether/glycoside bonds and hash-joins complementary halves matching `target_formula`.
"""
from __future__ import annotations

from collections import deque
from typing import Iterable, Iterator, Sequence

from pipeline.glacier_search import common as C

MAX_GROUP = 12
MAX_RING = 7
CARBONYL_REACH = 2
MAX_PRODUCTS_PER_PARENT = 600
MAX_CROSSOVER_PRODUCTS = 1000

LOCAL_MOVES: tuple[str, ...] = (
    "relocate",
    "flip_ester",
    "flip_amide",
    "carbonyl_shift",
    "alkene_shift",
    "ring_hetero_swap",
)
RING_MOVES: tuple[str, ...] = (
    "cyclize_unsat",
    "ring_open_to_unsat",
    "ring_resize_56",
)
ALL_UNARY_MOVES: tuple[str, ...] = LOCAL_MOVES + RING_MOVES
ALL_OPERATORS: tuple[str, ...] = ALL_UNARY_MOVES + ("crossover_exact_formula",)

_FLIP_PATTS = None
_LINKER_PATTS = None


def _rdkit():
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    return Chem


def prepare(smiles: str):
    """Parse single-component stereo-free canonical RDKit Mol, or None."""
    Chem = _rdkit()
    if not isinstance(smiles, str) or not smiles:
        return None
    m = Chem.MolFromSmiles(smiles)
    if m is None or len(Chem.GetMolFrags(m)) != 1:
        return None
    Chem.RemoveStereochemistry(m)
    canon = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
    if not canon or "." in canon:
        return None
    return Chem.MolFromSmiles(canon)


def mol_formula(mol) -> str:
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    return CalcMolFormula(mol)


def _explicit(atom) -> bool:
    return atom.GetNoImplicit() or (atom.GetIsAromatic() and atom.GetAtomicNum() != 6)


def _give_h(atom) -> None:
    if _explicit(atom):
        atom.SetNumExplicitHs(atom.GetNumExplicitHs() + 1)
        atom.SetNoImplicit(True)


def _take_h(atom) -> bool:
    if _explicit(atom):
        n = atom.GetNumExplicitHs()
        if n < 1:
            return False
        atom.SetNumExplicitHs(n - 1)
    return True


def _finish(rw, want_formula: str) -> str | None:
    """Sanitize edited RWMol, verify 1 component + exact formula, return stereo-free canonical SMILES."""
    Chem = _rdkit()
    try:
        m = rw.GetMol()
        Chem.SanitizeMol(m)
        Chem.RemoveStereochemistry(m)
        smi = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
    except Exception:  # noqa: BLE001
        return None
    if not smi or "." in smi or any(tok in smi for tok in C.STEREO_TOKENS):
        return None
    m2 = Chem.MolFromSmiles(smi)
    if m2 is None or len(Chem.GetMolFrags(m2)) != 1:
        return None
    if mol_formula(m2) != want_formula:
        return None
    return Chem.MolToSmiles(m2, isomericSmiles=False, canonical=True)


# --------------------------------------------------------------------------- Local moves (S4-inspired)
def _side(mol, start: int, cut: tuple[int, int]) -> set[int]:
    a0, b0 = cut
    seen = {start}
    dq = deque([start])
    while dq:
        x = dq.popleft()
        for nb in mol.GetAtomWithIdx(x).GetNeighbors():
            y = nb.GetIdx()
            if (x, y) in ((a0, b0), (b0, a0)) or y in seen:
                continue
            seen.add(y)
            dq.append(y)
    return seen


def _groups(mol, max_group: int = MAX_GROUP) -> list[tuple[int, int, frozenset[int]]]:
    Chem = _rdkit()
    out: list[tuple[int, int, frozenset[int]]] = []
    n = mol.GetNumAtoms()
    for b in mol.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        su = _side(mol, u, (u, v))
        if len(su) == n:
            continue
        nu, nv = len(su), n - len(su)
        if nu <= max_group and nu <= nv:
            out.append((u, v, frozenset(su)))
        if nv <= max_group and nv <= nu:
            out.append((v, u, frozenset(set(range(n)) - su)))
    return out


def _site_ok(anchor, site) -> bool:
    if site.GetFormalCharge() != 0 or site.GetTotalNumHs() < 1:
        return False
    if anchor.GetAtomicNum() == 6:
        return site.GetAtomicNum() in (6, 7, 8, 16)
    return site.GetAtomicNum() == 6


def relocate(mol, want: str, max_group: int = MAX_GROUP) -> Iterator[tuple[str, str]]:
    Chem = _rdkit()
    for anchor, site0, grp in _groups(mol, max_group):
        a_atom, s0_atom = mol.GetAtomWithIdx(anchor), mol.GetAtomWithIdx(site0)
        if a_atom.GetFormalCharge() != 0 or s0_atom.GetFormalCharge() != 0:
            continue
        for site in range(mol.GetNumAtoms()):
            if site == site0 or site in grp:
                continue
            s_atom = mol.GetAtomWithIdx(site)
            if not _site_ok(a_atom, s_atom):
                continue
            rw = Chem.RWMol(mol)
            rw.RemoveBond(anchor, site0)
            _give_h(rw.GetAtomWithIdx(site0))
            if not _take_h(rw.GetAtomWithIdx(site)):
                continue
            rw.AddBond(anchor, site, Chem.BondType.SINGLE)
            smi = _finish(rw, want)
            if smi:
                yield smi, "relocate"


def _flip_patterns():
    global _FLIP_PATTS
    if _FLIP_PATTS is None:
        Chem = _rdkit()
        _FLIP_PATTS = {
            "flip_ester": Chem.MolFromSmarts("[#6:1]-[CX3:2](=[OX1])-[OX2:4]-[#6:5]"),
            "flip_amide": Chem.MolFromSmarts("[#6:1]-[CX3:2](=[OX1])-[NX3;+0:4]-[#6:5]"),
        }
    return _FLIP_PATTS


def flips(mol, want: str) -> Iterator[tuple[str, str]]:
    Chem = _rdkit()
    for name, patt in _flip_patterns().items():
        for a1, c2, _o3, x4, c5 in mol.GetSubstructMatches(patt, uniquify=False):
            if mol.GetBondBetweenAtoms(a1, x4) is not None or mol.GetBondBetweenAtoms(c2, c5) is not None:
                continue
            rw = Chem.RWMol(mol)
            rw.RemoveBond(a1, c2)
            rw.RemoveBond(x4, c5)
            rw.AddBond(a1, x4, Chem.BondType.SINGLE)
            rw.AddBond(c2, c5, Chem.BondType.SINGLE)
            smi = _finish(rw, want)
            if smi:
                yield smi, name


def _saturated_carbon(atom, min_h: int) -> bool:
    Chem = _rdkit()
    return (
        atom.GetAtomicNum() == 6
        and not atom.GetIsAromatic()
        and atom.GetFormalCharge() == 0
        and not atom.GetNoImplicit()
        and atom.GetTotalNumHs() >= min_h
        and all(b.GetBondType() == Chem.BondType.SINGLE for b in atom.GetBonds())
    )


def carbonyl_shifts(mol, want: str, reach: int = CARBONYL_REACH) -> Iterator[tuple[str, str]]:
    Chem = _rdkit()
    dm = Chem.GetDistanceMatrix(mol)
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.DOUBLE:
            continue
        for c1, o in ((b.GetBeginAtomIdx(), b.GetEndAtomIdx()), (b.GetEndAtomIdx(), b.GetBeginAtomIdx())):
            ca, oa = mol.GetAtomWithIdx(c1), mol.GetAtomWithIdx(o)
            if ca.GetAtomicNum() != 6 or ca.GetIsAromatic() or oa.GetAtomicNum() != 8 or oa.GetDegree() != 1:
                continue
            if any(nb.GetAtomicNum() != 6 for nb in ca.GetNeighbors() if nb.GetIdx() != o):
                continue
            for c2 in range(mol.GetNumAtoms()):
                if c2 == c1 or not (1 <= dm[c1, c2] <= reach) or not _saturated_carbon(mol.GetAtomWithIdx(c2), 2):
                    continue
                rw = Chem.RWMol(mol)
                rw.RemoveBond(c1, o)
                rw.AddBond(c2, o, Chem.BondType.DOUBLE)
                smi = _finish(rw, want)
                if smi:
                    yield smi, "carbonyl_shift"


def alkene_shifts(mol, want: str) -> Iterator[tuple[str, str]]:
    Chem = _rdkit()
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.DOUBLE or b.GetIsAromatic():
            continue
        for a, bb in ((b.GetBeginAtomIdx(), b.GetEndAtomIdx()), (b.GetEndAtomIdx(), b.GetBeginAtomIdx())):
            aa, ba = mol.GetAtomWithIdx(a), mol.GetAtomWithIdx(bb)
            if aa.GetAtomicNum() != 6 or ba.GetAtomicNum() != 6 or aa.GetNoImplicit() or ba.GetNoImplicit():
                continue
            for nb in ba.GetNeighbors():
                c = nb.GetIdx()
                if c == a or not _saturated_carbon(nb, 1):
                    continue
                rw = Chem.RWMol(mol)
                rw.GetBondBetweenAtoms(a, bb).SetBondType(Chem.BondType.SINGLE)
                rw.GetBondBetweenAtoms(bb, c).SetBondType(Chem.BondType.DOUBLE)
                smi = _finish(rw, want)
                if smi:
                    yield smi, "alkene_shift"


def ring_hetero_swaps(mol, want: str, max_ring: int = MAX_RING) -> Iterator[tuple[str, str]]:
    Chem = _rdkit()
    done: set[tuple[int, int]] = set()
    for ring in mol.GetRingInfo().AtomRings():
        if len(ring) > max_ring:
            continue
        for x in ring:
            xa = mol.GetAtomWithIdx(x)
            if xa.GetAtomicNum() not in (7, 8, 16) or xa.GetFormalCharge() != 0:
                continue
            for y in ring:
                ya = mol.GetAtomWithIdx(y)
                if y == x or ya.GetAtomicNum() != 6 or ya.GetFormalCharge() != 0 or (x, y) in done:
                    continue
                done.add((x, y))
                rw = Chem.RWMol(mol)
                nx, ny = rw.GetAtomWithIdx(x), rw.GetAtomWithIdx(y)
                hx, nix = xa.GetNumExplicitHs(), xa.GetNoImplicit()
                nx.SetAtomicNum(6)
                nx.SetNumExplicitHs(0)
                nx.SetNoImplicit(False)
                ny.SetAtomicNum(xa.GetAtomicNum())
                ny.SetNumExplicitHs(hx)
                ny.SetNoImplicit(nix)
                smi = _finish(rw, want)
                if smi:
                    yield smi, "ring_hetero_swap"


# --------------------------------------------------------------------------- NEW Ring-Topology Moves
def cyclize_unsat(mol, want: str) -> Iterator[tuple[str, str]]:
    """Intramolecular ring closure across a non-aromatic C=C or C=O to a nearby H-bearing atom
    at 5- or 6-membered ring distance (topological distance 4 or 5 from the C end).

    A=B + D-H -> D-A-B-H  (100% exact formula preserved).
    """
    Chem = _rdkit()
    dm = Chem.GetDistanceMatrix(mol)
    n_atoms = mol.GetNumAtoms()
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.DOUBLE or b.GetIsAromatic():
            continue
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        for a_idx, b_idx in ((u, v), (v, u)):
            aa = mol.GetAtomWithIdx(a_idx)
            ba = mol.GetAtomWithIdx(b_idx)
            # Only close onto carbon of C=C or C=O (avoids unstable O-O/O-N bonds)
            if aa.GetAtomicNum() != 6 or aa.GetFormalCharge() != 0 or ba.GetFormalCharge() != 0:
                continue
            if ba.GetAtomicNum() not in (6, 8):
                continue
            for d_idx in range(n_atoms):
                if d_idx == a_idx or d_idx == b_idx:
                    continue
                dist = int(round(float(dm[a_idx, d_idx])))
                if dist not in (4, 5):
                    continue
                if mol.GetBondBetweenAtoms(a_idx, d_idx) is not None:
                    continue
                da = mol.GetAtomWithIdx(d_idx)
                if da.GetFormalCharge() != 0 or da.GetTotalNumHs() < 1:
                    continue
                if da.GetAtomicNum() not in (6, 7, 8, 16):
                    continue
                rw = Chem.RWMol(mol)
                rw.GetBondBetweenAtoms(a_idx, b_idx).SetBondType(Chem.BondType.SINGLE)
                _give_h(rw.GetAtomWithIdx(b_idx))
                if not _take_h(rw.GetAtomWithIdx(d_idx)):
                    continue
                rw.AddBond(a_idx, d_idx, Chem.BondType.SINGLE)
                smi = _finish(rw, want)
                if smi:
                    yield smi, "cyclize_unsat"


def ring_open_to_unsat(mol, want: str) -> Iterator[tuple[str, str]]:
    """Reverse of `cyclize_unsat`: cleave a non-aromatic ring single bond `(u, v)` and promote an
    adjacent single bond `(u, w)` (or `(v, w)`) to a double bond (`100%` exact formula preserved)."""
    Chem = _rdkit()
    for b in mol.GetBonds():
        if not b.IsInRing() or b.IsInRingSize(3) or b.GetIsAromatic() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ua, va = mol.GetAtomWithIdx(u), mol.GetAtomWithIdx(v)
        if ua.GetFormalCharge() != 0 or va.GetFormalCharge() != 0:
            continue
        for a_idx, other_idx in ((u, v), (v, u)):
            aa = mol.GetAtomWithIdx(a_idx)
            if aa.GetAtomicNum() != 6 or aa.GetIsAromatic():
                continue
            for nb in aa.GetNeighbors():
                w_idx = nb.GetIdx()
                if w_idx == other_idx:
                    continue
                wb = mol.GetBondBetweenAtoms(a_idx, w_idx)
                if wb is None or wb.GetBondType() != Chem.BondType.SINGLE or wb.GetIsAromatic():
                    continue
                if nb.GetFormalCharge() != 0 or nb.GetIsAromatic() or nb.GetTotalNumHs() < 1:
                    continue
                if nb.GetAtomicNum() not in (6, 7, 8):
                    continue
                rw = Chem.RWMol(mol)
                rw.RemoveBond(u, v)
                _give_h(rw.GetAtomWithIdx(other_idx))
                if not _take_h(rw.GetAtomWithIdx(w_idx)):
                    continue
                rw.GetBondBetweenAtoms(a_idx, w_idx).SetBondType(Chem.BondType.DOUBLE)
                smi = _finish(rw, want)
                if smi:
                    yield smi, "ring_open_to_unsat"


def ring_resize_56(mol, want: str) -> Iterator[tuple[str, str]]:
    """Exact-formula ring expansion/contraction and fused ring-size shift:
      1. 5-ring + exocyclic saturated carbon -> 6-ring expansion.
      2. 6-ring -> 5-ring + exocyclic carbon contraction.
      3. Fused 5+7 <-> 6+6 shared-bond shift.
    """
    Chem = _rdkit()
    ring_info = mol.GetRingInfo()
    atom_rings = [tuple(r) for r in ring_info.AtomRings()]
    if not atom_rings:
        return

    # 1. 5-ring + exocyclic carbon -> 6-ring
    for ring in atom_rings:
        if len(ring) != 5:
            continue
        rset = set(ring)
        for i, u in enumerate(ring):
            ua = mol.GetAtomWithIdx(u)
            if ua.GetIsAromatic() or ua.GetFormalCharge() != 0:
                continue
            # Find exocyclic saturated carbon neighbor x of u
            exo_xs = [
                nb.GetIdx()
                for nb in ua.GetNeighbors()
                if not nb.IsInRing()
                and nb.GetIdx() not in rset
                and _saturated_carbon(nb, 1)
                and mol.GetBondBetweenAtoms(u, nb.GetIdx()).GetBondType() == Chem.BondType.SINGLE
            ]
            if not exo_xs:
                continue
            for v in (ring[(i - 1) % 5], ring[(i + 1) % 5]):
                uv = mol.GetBondBetweenAtoms(u, v)
                if uv is None or uv.GetBondType() != Chem.BondType.SINGLE or uv.GetIsAromatic():
                    continue
                va = mol.GetAtomWithIdx(v)
                if va.GetFormalCharge() != 0 or va.GetIsAromatic():
                    continue
                for x in exo_xs:
                    if mol.GetBondBetweenAtoms(x, v) is not None:
                        continue
                    rw = Chem.RWMol(mol)
                    rw.RemoveBond(u, v)
                    _give_h(rw.GetAtomWithIdx(u))
                    if not _take_h(rw.GetAtomWithIdx(x)):
                        continue
                    rw.AddBond(x, v, Chem.BondType.SINGLE)
                    smi = _finish(rw, want)
                    if smi:
                        yield smi, "ring_resize_56"

    # 2. 6-ring -> 5-ring + exocyclic carbon
    for ring in atom_rings:
        if len(ring) != 6:
            continue
        for i in range(6):
            u = ring[(i - 1) % 6]
            x = ring[i]
            v = ring[(i + 1) % 6]
            ux = mol.GetBondBetweenAtoms(u, x)
            xv = mol.GetBondBetweenAtoms(x, v)
            if ux is None or xv is None:
                continue
            if ux.GetBondType() != Chem.BondType.SINGLE or xv.GetBondType() != Chem.BondType.SINGLE:
                continue
            if ux.GetIsAromatic() or xv.GetIsAromatic():
                continue
            if mol.GetBondBetweenAtoms(u, v) is not None:
                continue
            ua, xa, va = mol.GetAtomWithIdx(u), mol.GetAtomWithIdx(x), mol.GetAtomWithIdx(v)
            if (
                ua.GetFormalCharge() != 0
                or xa.GetFormalCharge() != 0
                or va.GetFormalCharge() != 0
                or ua.GetTotalNumHs() < 1
                or xa.GetAtomicNum() != 6
                or ua.GetIsAromatic()
                or va.GetIsAromatic()
            ):
                continue
            rw = Chem.RWMol(mol)
            rw.RemoveBond(x, v)
            _give_h(rw.GetAtomWithIdx(x))
            if not _take_h(rw.GetAtomWithIdx(u)):
                continue
            rw.AddBond(u, v, Chem.BondType.SINGLE)
            smi = _finish(rw, want)
            if smi:
                yield smi, "ring_resize_56"

    # 3. Fused 5+7 <-> 6+6 bond shift
    n_rings = len(atom_rings)
    for r1_idx in range(n_rings):
        for r2_idx in range(r1_idx + 1, n_rings):
            r1, r2 = atom_rings[r1_idx], atom_rings[r2_idx]
            pair_sizes = tuple(sorted((len(r1), len(r2))))
            if pair_sizes not in ((5, 7), (6, 6)):
                continue
            shared = sorted(set(r1) & set(r2))
            if len(shared) != 2:
                continue
            a, b = shared[0], shared[1]
            ab = mol.GetBondBetweenAtoms(a, b)
            if ab is None or ab.GetBondType() != Chem.BondType.SINGLE or ab.GetIsAromatic():
                continue
            aa, ba = mol.GetAtomWithIdx(a), mol.GetAtomWithIdx(b)
            if aa.GetFormalCharge() != 0 or ba.GetFormalCharge() != 0:
                continue
            # Shift fusion bond (a, b) -> (a, c) where c is adjacent to b in the larger ring (or either ring for 6+6)
            target_rings = [r for r in (r1, r2) if (len(r) == 7 if pair_sizes == (5, 7) else True)]
            for tr in target_rings:
                tr_set = set(tr)
                for end1, end2 in ((a, b), (b, a)):
                    for nb in mol.GetAtomWithIdx(end2).GetNeighbors():
                        c = nb.GetIdx()
                        if c == end1 or c not in tr_set:
                            continue
                        if mol.GetBondBetweenAtoms(end1, c) is not None:
                            continue
                        if nb.GetFormalCharge() != 0 or nb.GetIsAromatic() or nb.GetTotalNumHs() < 1:
                            continue
                        if nb.GetAtomicNum() not in (6, 7):
                            continue
                        rw = Chem.RWMol(mol)
                        rw.RemoveBond(a, b)
                        _give_h(rw.GetAtomWithIdx(end2))
                        if not _take_h(rw.GetAtomWithIdx(c)):
                            continue
                        rw.AddBond(end1, c, Chem.BondType.SINGLE)
                        smi = _finish(rw, want)
                        if smi:
                            yield smi, "ring_resize_56"


# --------------------------------------------------------------------------- Unary expansion
def expand_parent(
    smiles: str,
    *,
    moves: Sequence[str] = ALL_UNARY_MOVES,
    max_products: int = MAX_PRODUCTS_PER_PARENT,
) -> list[tuple[str, str]]:
    """Generate distinct exact-formula unary neighbors `(canonical_smiles, move_name)` for one parent."""
    Chem = _rdkit()
    mol = prepare(smiles)
    if mol is None:
        return []
    want = mol_formula(mol)
    self_smi = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
    seen = {self_smi}
    out: list[tuple[str, str]] = []
    move_set = set(moves)

    gens: list[Iterator[tuple[str, str]]] = []
    # Interleave ring-topology moves early so max_products never starves them
    if "cyclize_unsat" in move_set:
        gens.append(cyclize_unsat(mol, want))
    if "ring_open_to_unsat" in move_set:
        gens.append(ring_open_to_unsat(mol, want))
    if "ring_resize_56" in move_set:
        gens.append(ring_resize_56(mol, want))
    if "flip_ester" in move_set or "flip_amide" in move_set:
        gens.append((s, m) for s, m in flips(mol, want) if m in move_set)
    if "carbonyl_shift" in move_set:
        gens.append(carbonyl_shifts(mol, want))
    if "alkene_shift" in move_set:
        gens.append(alkene_shifts(mol, want))
    if "ring_hetero_swap" in move_set:
        gens.append(ring_hetero_swaps(mol, want))
    if "relocate" in move_set:
        gens.append(relocate(mol, want))

    for g in gens:
        for smi, mv in g:
            if smi in seen:
                continue
            seen.add(smi)
            out.append((smi, mv))
            if len(out) >= max_products:
                return out
    return out


# --------------------------------------------------------------------------- NEW Genetic BRICS Crossover
def _linker_patterns():
    global _LINKER_PATTS
    if _LINKER_PATTS is None:
        Chem = _rdkit()
        _LINKER_PATTS = (
            # Acyclic ester / amide / ether / glycosidic C-O / C-N, acyl C(=O)-C, and ring-to-chain C-C single bonds
            Chem.MolFromSmarts("[#6;!R]-[OX2;!R]"),
            Chem.MolFromSmarts("[#6;R]-[OX2;!R]"),
            Chem.MolFromSmarts("[#6](=[OX1])-[NX3;!R]"),
            Chem.MolFromSmarts("[#6;R]-[NX3;!R]"),
            Chem.MolFromSmarts("[CX3](=[OX1])-[#6;!R]"),
            Chem.MolFromSmarts("[#6;R]-[#6;!R]"),
        )
    return _LINKER_PATTS


def _formula_counts_dict(mol) -> dict[int, int]:
    """Return `{atomic_num: count}` including implicit+explicit hydrogens (atomic_num=1), ignoring dummy atom 0."""
    counts: dict[int, int] = {}
    h_tot = 0
    for a in mol.GetAtoms():
        z = a.GetAtomicNum()
        if z == 0:
            continue
        counts[z] = counts.get(z, 0) + 1
        h_tot += int(a.GetTotalNumHs())
    if h_tot:
        counts[1] = counts.get(1, 0) + h_tot
    return counts


def _counts_key(counts: dict[int, int]) -> tuple[tuple[int, int], ...]:
    return tuple(sorted((k, v) for k, v in counts.items() if v != 0))


def _cuttable_single_bonds(mol) -> list[int]:
    """Return sorted bond indices for BRICS bonds plus acyclic ester/amide/ether/glycoside single bonds."""
    Chem = _rdkit()
    from rdkit.Chem import BRICS

    bond_idxs: set[int] = set()
    # 1. BRICS bonds
    try:
        for (a1, a2), _ in BRICS.FindBRICSBonds(mol):
            b = mol.GetBondBetweenAtoms(a1, a2)
            if b is not None and not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE:
                bond_idxs.add(b.GetIdx())
    except Exception:  # noqa: BLE001
        pass

    # 2. Acyclic ester/amide/ether/glycoside/acyl/ring-chain bonds
    for patt in _linker_patterns():
        for match in mol.GetSubstructMatches(patt):
            a1, a2 = match[0], match[-1]
            b = mol.GetBondBetweenAtoms(a1, a2)
            if b is not None and not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE:
                bond_idxs.add(b.GetIdx())

    return sorted(bond_idxs)


def _split_bond_to_halves(mol, bond_idx: int) -> list[tuple[str, int, tuple[tuple[int, int], ...]]]:
    """Split `mol` at single acyclic bond `bond_idx` into 2 dummy-tagged halves:
    `(dummy_smiles, anchor_atomic_num, atom_counts_key)`."""
    Chem = _rdkit()
    try:
        frag_mol = Chem.FragmentOnBonds(mol, [bond_idx], addDummies=True, dummyLabels=[(1, 1)])
        frags = Chem.GetMolFrags(frag_mol, asMols=True, sanitizeFrags=True)
    except Exception:  # noqa: BLE001
        return []
    if len(frags) != 2:
        return []
    halves: list[tuple[str, int, tuple[tuple[int, int], ...]]] = []
    for f in frags:
        dummy_atoms = [a for a in f.GetAtoms() if a.GetAtomicNum() == 0]
        if len(dummy_atoms) != 1 or dummy_atoms[0].GetDegree() != 1:
            return []
        anchor = dummy_atoms[0].GetNeighbors()[0]
        # Skip trivial 1-heavy-atom halves (already covered by relocate)
        n_heavy = sum(1 for a in f.GetAtoms() if a.GetAtomicNum() > 0)
        if n_heavy < 2:
            continue
        smi = Chem.MolToSmiles(f, isomericSmiles=False, canonical=True)
        ckey = _counts_key(_formula_counts_dict(f))
        halves.append((smi, int(anchor.GetAtomicNum()), ckey))
    return halves


def _join_dummy_halves(smi_a: str, smi_b: str, want_formula: str) -> str | None:
    """Join two single-dummy fragments `[1*]...` + `[1*]...` by replacing both dummies with one single bond."""
    Chem = _rdkit()
    ma = Chem.MolFromSmiles(smi_a)
    mb = Chem.MolFromSmiles(smi_b)
    if ma is None or mb is None:
        return None
    comb = Chem.CombineMols(ma, mb)
    rw = Chem.RWMol(comb)
    dummies = [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 2:
        return None
    d1, d2 = dummies[0], dummies[1]
    nbs1 = [nb.GetIdx() for nb in rw.GetAtomWithIdx(d1).GetNeighbors()]
    nbs2 = [nb.GetIdx() for nb in rw.GetAtomWithIdx(d2).GetNeighbors()]
    if len(nbs1) != 1 or len(nbs2) != 1:
        return None
    a1, a2 = nbs1[0], nbs2[0]
    z1 = rw.GetAtomWithIdx(a1).GetAtomicNum()
    z2 = rw.GetAtomWithIdx(a2).GetAtomicNum()
    # Avoid unstable heteroatom-heteroatom bonds (O-O, O-N, N-N, etc.)
    if z1 != 6 and z2 != 6:
        return None
    rw.AddBond(a1, a2, Chem.BondType.SINGLE)
    # Remove dummies in descending index order
    for d in sorted((d1, d2), reverse=True):
        rw.RemoveAtom(d)
    return _finish(rw, want_formula)


def crossover_exact_formula(
    elite_smiles: Sequence[str],
    target_formula: str,
    *,
    max_products: int = MAX_CROSSOVER_PRODUCTS,
) -> list[tuple[str, str]]:
    """Exact-formula genetic BRICS + acyclic-linker crossover among Top-K elite winners.

    Cuts each elite at BRICS + acyclic ester/amide/ether/glycoside bonds, hashes fragments by
    exact atom-count tuple, and joins complementary halves `(piece_A from elite i, piece_B from elite j)`
    whose combined formula equals `target_formula`.
    """
    from pipeline.formula import rules

    # Parse target formula to atom-count dict (atomic_num -> count)
    elem_z = {"C": 6, "H": 1, "N": 7, "O": 8, "S": 16, "P": 15, "F": 9, "Cl": 17, "Br": 35, "I": 53}
    parsed = rules.parse_formula(target_formula)
    if parsed is None:
        return []
    target_counts: dict[int, int] = {}
    for sym, cnt in zip(rules.ELEMENTS, parsed):
        if int(cnt) > 0 and sym in elem_z:
            target_counts[elem_z[sym]] = int(cnt)

    # Extract halves from each elite
    # Map counts_key -> list of (dummy_smi, anchor_z, parent_idx)
    by_counts: dict[tuple[tuple[int, int], ...], list[tuple[str, int, int]]] = {}
    parent_canon_set: set[str] = set()
    seen_frag_parent: set[tuple[str, int]] = set()

    for p_idx, smi in enumerate(elite_smiles):
        mol = prepare(smi)
        if mol is None:
            continue
        Chem = _rdkit()
        parent_canon_set.add(Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True))
        for b_idx in _cuttable_single_bonds(mol):
            for frag_smi, anchor_z, ckey in _split_bond_to_halves(mol, b_idx):
                if (frag_smi, p_idx) in seen_frag_parent:
                    continue
                seen_frag_parent.add((frag_smi, p_idx))
                by_counts.setdefault(ckey, []).append((frag_smi, anchor_z, p_idx))

    if not by_counts:
        return []

    seen_out = set(parent_canon_set)
    out: list[tuple[str, str]] = []
    visited_count_pairs: set[tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]] = set()

    for ck_a, list_a in by_counts.items():
        # Compute complementary counts_key needed to hit target_counts
        da = dict(ck_a)
        db: dict[int, int] = {}
        ok = True
        for z, tc in target_counts.items():
            rem = tc - da.get(z, 0)
            if rem < 0:
                ok = False
                break
            if rem > 0:
                db[z] = rem
        if not ok:
            continue
        # Ensure da has no element absent from target_counts
        if any(z not in target_counts for z in da):
            continue
        ck_b = _counts_key(db)
        if ck_b not in by_counts:
            continue
        pair_key = (ck_a, ck_b) if ck_a <= ck_b else (ck_b, ck_a)
        if pair_key in visited_count_pairs:
            continue
        visited_count_pairs.add(pair_key)

        list_b = by_counts[ck_b]
        for smi_a, za, pa in list_a:
            for smi_b, zb, pb in list_b:
                # Require genuine crossover across two distinct elite parents
                if pa == pb:
                    continue
                if za != 6 and zb != 6:
                    continue
                joined = _join_dummy_halves(smi_a, smi_b, target_formula)
                if joined is None or joined in seen_out:
                    continue
                seen_out.add(joined)
                out.append((joined, "crossover_exact_formula"))
                if len(out) >= max_products:
                    return out
    return out


# --------------------------------------------------------------------------- Deduplication & exclusion
def filter_and_dedup_candidates(
    candidates: Sequence[tuple[str, str]],
    *,
    seen_keys: set[str],
    excluded_keys: set[str],
    protected_keys: set[str],
    n_threads: int = C.MAX_CPU_WORKERS,
) -> list[tuple[str, str, str]]:
    """Deduplicate `(smiles, operator)` by exact `competition_key` (`fast_chem.batch_competition_keys`),
    strictly excluding `seen_keys`, `excluded_keys` (e.g., `index.arrow` in-DB keys outside Class 3B mask),
    and `protected_keys` (`identity.load_protected()`).

    Returns list of `(canonical_smiles, competition_key, operator)` and does NOT mutate `seen_keys`
    (caller updates `seen_keys` when candidates are committed/evaluated).
    """
    if not candidates:
        return []
    smis = [s for s, _ in candidates]
    keys = C.batch_competition_keys(smis, n_threads=n_threads)
    local_seen: set[str] = set()
    kept: list[tuple[str, str, str]] = []
    for (smi, op), ck in zip(candidates, keys):
        if not ck:
            continue
        if ck in local_seen or ck in seen_keys or ck in excluded_keys or ck in protected_keys:
            continue
        local_seen.add(ck)
        kept.append((smi, ck, op))
    return kept
