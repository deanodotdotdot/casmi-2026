"""Exact-formula molecular graph mutator (`pipeline.tier1_fast.mutator`).

Provides:
  - `mutate_seeds(...)`: high-throughput C++20/OpenMP exact-formula mutator (via `pipeline.fast_chem.batch_mutate`)
    with automatic pure-Python RDKit fallback when `_fast_chem_native.so` is unavailable or disabled.
  - `mutate_and_featurize(...)`: fused single-parse C++20/OpenMP mutate + `ens4` + `fp5286` featurizer.
  - `python_batch_mutate(...)`: pure-Python RDKit exact-formula reference implementation matching the 9 C++ moves.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Iterator, Sequence

import numpy as np

from pipeline import fast_chem

STEREO_TOKENS: tuple[str, ...] = ("@", "/", "\\")
ALL_UNARY_MOVES: tuple[str, ...] = fast_chem.MUTATOR_MOVE_NAMES

_FLIP_PATTS = None


def _rdkit():
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    return Chem


def _prepare(smiles: str | None):
    Chem = _rdkit()
    if not isinstance(smiles, str) or not smiles:
        return None
    m = Chem.MolFromSmiles(smiles)
    if m is None or len(Chem.GetMolFrags(m)) != 1:
        return None
    Chem.RemoveStereochemistry(m)
    canon = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
    if not canon or "." in canon or any(tok in canon for tok in STEREO_TOKENS):
        return None
    m2 = Chem.MolFromSmiles(canon)
    if m2 is None or len(Chem.GetMolFrags(m2)) != 1:
        return None
    return m2


def _mol_formula(mol) -> str:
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
    Chem = _rdkit()
    try:
        m = rw.GetMol()
        Chem.SanitizeMol(m)
        Chem.RemoveStereochemistry(m)
        smi = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
    except Exception:  # noqa: BLE001
        return None
    if not smi or "." in smi or any(tok in smi for tok in STEREO_TOKENS):
        return None
    m2 = Chem.MolFromSmiles(smi)
    if m2 is None or len(Chem.GetMolFrags(m2)) != 1:
        return None
    if _mol_formula(m2) != want_formula:
        return None
    return Chem.MolToSmiles(m2, isomericSmiles=False, canonical=True)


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


def _site_ok(anchor, site) -> bool:
    if site.GetFormalCharge() != 0 or site.GetTotalNumHs() < 1:
        return False
    if anchor.GetAtomicNum() == 6:
        return site.GetAtomicNum() in (6, 7, 8, 16)
    return site.GetAtomicNum() == 6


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


def _relocate(mol, want: str, max_group: int) -> Iterator[tuple[str, str]]:
    Chem = _rdkit()
    n = mol.GetNumAtoms()
    groups: list[tuple[int, int, frozenset[int]]] = []
    for b in mol.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        su = _side(mol, u, (u, v))
        if len(su) == n:
            continue
        nu, nv = len(su), n - len(su)
        if nu <= max_group and nu <= nv:
            groups.append((u, v, frozenset(su)))
        if nv <= max_group and nv <= nu:
            groups.append((v, u, frozenset(set(range(n)) - su)))

    for anchor, site0, grp in groups:
        a_atom, s0_atom = mol.GetAtomWithIdx(anchor), mol.GetAtomWithIdx(site0)
        if a_atom.GetFormalCharge() != 0 or s0_atom.GetFormalCharge() != 0:
            continue
        for site in range(n):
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


def _flips(mol, want: str) -> Iterator[tuple[str, str]]:
    Chem = _rdkit()
    # Enumerate ALL ester flips before ALL amide flips, sorted by (c2, a1, x4, c5)
    # to match C++ `fast_mutator.hpp::run_flips` identically under any cap.
    for name in ("flip_ester", "flip_amide"):
        patt = _flip_patterns()[name]
        matches = sorted(
            mol.GetSubstructMatches(patt, uniquify=False),
            key=lambda m: (m[1], m[0], m[3], m[4]),
        )
        for a1, c2, _o3, x4, c5 in matches:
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


def _carbonyl_shifts(mol, want: str, reach: int) -> Iterator[tuple[str, str]]:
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


def _alkene_shifts(mol, want: str) -> Iterator[tuple[str, str]]:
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


def _ring_hetero_swaps(mol, want: str, max_ring: int) -> Iterator[tuple[str, str]]:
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


def _cyclize_unsat(mol, want: str) -> Iterator[tuple[str, str]]:
    Chem = _rdkit()
    dm = Chem.GetDistanceMatrix(mol)
    n_atoms = mol.GetNumAtoms()
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.DOUBLE or b.GetIsAromatic():
            continue
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        for a_idx, b_idx in ((u, v), (v, u)):
            aa, ba = mol.GetAtomWithIdx(a_idx), mol.GetAtomWithIdx(b_idx)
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


def _ring_open_to_unsat(mol, want: str) -> Iterator[tuple[str, str]]:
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


def _ring_resize_56(mol, want: str) -> Iterator[tuple[str, str]]:
    Chem = _rdkit()
    atom_rings = [tuple(r) for r in mol.GetRingInfo().AtomRings()]
    if not atom_rings:
        return

    for ring in atom_rings:
        if len(ring) != 5:
            continue
        rset = set(ring)
        for i, u in enumerate(ring):
            ua = mol.GetAtomWithIdx(u)
            if ua.GetIsAromatic() or ua.GetFormalCharge() != 0:
                continue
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

    for ring in atom_rings:
        if len(ring) != 6:
            continue
        for i in range(6):
            u, x, v = ring[(i - 1) % 6], ring[i], ring[(i + 1) % 6]
            ux, xv = mol.GetBondBetweenAtoms(u, x), mol.GetBondBetweenAtoms(x, v)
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


def python_expand_seed(
    smiles: str | None,
    *,
    moves: Sequence[str] | None = ALL_UNARY_MOVES,
    max_products: int = 600,
    max_group: int = 12,
    max_ring: int = 7,
    carbonyl_reach: int = 2,
) -> list[tuple[str, str]]:
    """Pure-Python RDKit exact-formula unary expansion for a single seed SMILES."""
    Chem = _rdkit()
    mol = _prepare(smiles)
    if mol is None or max_products <= 0:
        return []
    want = _mol_formula(mol)
    self_smi = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
    seen = {self_smi}
    out: list[tuple[str, str]] = []
    move_set = set(ALL_UNARY_MOVES if moves is None else moves)

    gens: list[Iterator[tuple[str, str]]] = []
    if "cyclize_unsat" in move_set:
        gens.append(_cyclize_unsat(mol, want))
    if "ring_open_to_unsat" in move_set:
        gens.append(_ring_open_to_unsat(mol, want))
    if "ring_resize_56" in move_set:
        gens.append(_ring_resize_56(mol, want))
    if "flip_ester" in move_set or "flip_amide" in move_set:
        gens.append((s, m) for s, m in _flips(mol, want) if m in move_set)
    if "carbonyl_shift" in move_set:
        gens.append(_carbonyl_shifts(mol, want, carbonyl_reach))
    if "alkene_shift" in move_set:
        gens.append(_alkene_shifts(mol, want))
    if "ring_hetero_swap" in move_set:
        gens.append(_ring_hetero_swaps(mol, want, max_ring))
    if "relocate" in move_set:
        gens.append(_relocate(mol, want, max_group))

    for g in gens:
        for smi, mv in g:
            if smi in seen:
                continue
            seen.add(smi)
            out.append((smi, mv))
            if len(out) >= max_products:
                return out
    return out


def python_batch_mutate(
    seed_smiles: Sequence[str | None],
    *,
    moves: Sequence[str] | None = ALL_UNARY_MOVES,
    max_products_per_seed: int = 600,
    max_group: int = 12,
    max_ring: int = 7,
    carbonyl_reach: int = 2,
    dedup_across_seeds: bool = True,
    sort_output: bool = True,
) -> dict[str, Any]:
    """Pure-Python fallback matching `fast_chem.batch_mutate` contract."""
    mg, mr, cr = fast_chem._validate_mutator_limits(
        max_group, max_ring, carbonyl_reach, max_products_per_seed=max_products_per_seed
    )
    records: list[tuple[str, int, int]] = []
    global_seen: set[str] = set()
    for s_idx, smi in enumerate(seed_smiles):
        prods = python_expand_seed(
            smi,
            moves=moves,
            max_products=max_products_per_seed,
            max_group=mg,
            max_ring=mr,
            carbonyl_reach=cr,
        )
        for p_smi, mv_name in prods:
            if dedup_across_seeds:
                if p_smi in global_seen:
                    continue
                global_seen.add(p_smi)
            records.append((p_smi, s_idx, fast_chem.MUTATOR_MOVE_TO_ID[mv_name]))

    if sort_output and len(records) > 1:
        records.sort(key=lambda r: r[0])

    if not records:
        return {
            "smiles": [],
            "seed_idx": np.zeros(0, dtype=np.int32),
            "move_id": np.zeros(0, dtype=np.uint8),
            "moves": [],
        }

    smis = [r[0] for r in records]
    seed_idx = np.array([r[1] for r in records], dtype=np.int32)
    move_id = np.array([r[2] for r in records], dtype=np.uint8)
    move_names = [fast_chem.MUTATOR_MOVE_NAMES[int(mid)] for mid in move_id]
    return {
        "smiles": smis,
        "seed_idx": seed_idx,
        "move_id": move_id,
        "moves": move_names,
    }


def mutate_seeds(
    seed_smiles: Sequence[str | None],
    *,
    moves: Sequence[str] | None = ALL_UNARY_MOVES,
    max_products_per_seed: int = 600,
    max_group: int = 12,
    max_ring: int = 7,
    carbonyl_reach: int = 2,
    dedup_across_seeds: bool = True,
    sort_output: bool = True,
    n_threads: int | None = None,
) -> dict[str, Any]:
    """Generate exact-formula unary neighbors using C++20/OpenMP when available (Python fallback otherwise)."""
    return fast_chem.batch_mutate(
        seed_smiles,
        moves=moves,
        max_products_per_seed=max_products_per_seed,
        max_group=max_group,
        max_ring=max_ring,
        carbonyl_reach=carbonyl_reach,
        dedup_across_seeds=dedup_across_seeds,
        sort_output=sort_output,
        n_threads=n_threads,
    )


def mutate_and_featurize(
    seed_smiles: Sequence[str | None],
    *,
    moves: Sequence[str] | None = ALL_UNARY_MOVES,
    max_products_per_seed: int = 600,
    max_group: int = 12,
    max_ring: int = 7,
    carbonyl_reach: int = 2,
    dedup_across_seeds: bool = True,
    sort_output: bool = True,
    include_compkey: bool = False,
    query_fp_logits: np.ndarray | None = None,
    n_threads: int | None = None,
) -> dict[str, Any]:
    """Fused mutate + single-parse Tier-1 featurize (ens4 + fp5286 + optional compkey/h1)."""
    return fast_chem.batch_mutate_and_featurize(
        seed_smiles,
        moves=moves,
        max_products_per_seed=max_products_per_seed,
        max_group=max_group,
        max_ring=max_ring,
        carbonyl_reach=carbonyl_reach,
        dedup_across_seeds=dedup_across_seeds,
        sort_output=sort_output,
        include_compkey=include_compkey,
        query_fp_logits=query_fp_logits,
        n_threads=n_threads,
    )
