"""Seed edits of Method C (Track Y3, `w16b_y3_precomp_bench/gen.py` at commit 7b40cc75): same-formula local edits of
one in-database seed structure. Every function here is a pure function of the seed's SMILES (and formula key): it never
sees a query, a condition, an answer or a label, so the same seed gives the same products in every condition.

  C1  same-formula local moves (explicit-hydrogen swaps): OH / NH2 / CH3 / OCH3 migrations (topological distance
      <= 5, same aromaticity), O- and N-methyl swaps, ketone C=O migration, glycoside attachment swaps, C=C shifts.
      Code copied line for line from Y3 (`_finish`, `c1_local_moves`).
  C2  same-formula (dF = 0) one-cut COCONUT MMP swaps (`mmp_edit_gen.apply_mmp_transforms_to_mol`, zero delta).
  C4  two-step same-formula round trips: curated reaction r1, then a curated r2 with delta(r2) = -delta(r1).
      Applied only to the seeds of rank <= `C4_TOP_SEEDS` (the caller decides; `seed_edits(with_c4=...)`).

Every product is a neutral, stereo-free, single-fragment canonical SMILES with exactly the seed's formula (checked).
A seed whose prepared neutral formula differs from its catalogue formula (e.g. a carbocation entry) gives no products
(Y3 leak-audit fix).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

C1_CAP_PER_SEED = 200
C1_MAX_DIST = 5
C2_MAX_PRODUCTS = 64
C4_TOP_SEEDS = 10
C4_MAX_INTER = 8
C4_MAX_PROD = 16
C4_CAP_PER_SEED = 300

# Edit kinds (bitmask): C1 local move, C2 MMP swap, C4 round trip.
KIND_BITS: dict[str, int] = {"C1": 1, "C2": 2, "C4": 4}
# Number of edit steps per kind (the placer's `edit_hops`).
KIND_HOPS: dict[str, int] = {"C1": 1, "C2": 1, "C4": 2}


def _finish(rw, counts) -> str | None:
    from rdkit import Chem
    from pipeline.formula_to_isomer import virtual_np_grounded as VNG
    try:
        m = rw.GetMol()
        Chem.SanitizeMol(m)
        m = Chem.RemoveHs(m)
        Chem.SanitizeMol(m)
    except Exception:  # noqa: BLE001
        return None
    if len(Chem.GetMolFrags(m)) != 1:
        return None
    c = VNG._mol_neutral_counts(m)
    if c is None or not np.array_equal(c, counts) or not VNG._is_simulable_mol(m):
        return None
    Chem.RemoveStereochemistry(m)
    try:
        smi = Chem.MolToSmiles(m, canonical=True)
    except Exception:  # noqa: BLE001
        return None
    return smi if smi and "." not in smi else None


def c1_local_moves(smiles: str, cap: int = C1_CAP_PER_SEED) -> list[tuple[str, str]]:
    """Same-formula local neighbourhood of one seed. Returns [(smiles, move_type)] (deterministic order)."""
    from rdkit import Chem
    from pipeline.formula_to_isomer import virtual_np_grounded as VNG
    mol = VNG._prepare_parent_mol(smiles)
    if mol is None:
        return []
    Chem.RemoveStereochemistry(mol)
    counts = VNG._mol_neutral_counts(mol)
    if counts is None:
        return []
    mh = Chem.AddHs(mol)
    try:
        Chem.Kekulize(mh, clearAromaticFlags=False)
    except Exception:  # noqa: BLE001
        return []
    dist = Chem.GetDistanceMatrix(mh)
    arom = [a.GetIsAromatic() for a in mh.GetAtoms()]
    heavy = [a.GetAtomicNum() > 1 for a in mh.GetAtoms()]

    def hs(i):
        return [n.GetIdx() for n in mh.GetAtomWithIdx(i).GetNeighbors() if n.GetAtomicNum() == 1]

    def heavy_nbrs(i):
        return [n.GetIdx() for n in mh.GetAtomWithIdx(i).GetNeighbors() if n.GetAtomicNum() > 1]

    def bond(i, j):
        return mh.GetBondBetweenAtoms(i, j)

    def has_dbl_o(i):
        return any(bond(i, n) is not None and bond(i, n).GetBondType() == Chem.BondType.DOUBLE
                   and mh.GetAtomWithIdx(n).GetAtomicNum() == 8 for n in heavy_nbrs(i))

    out: list[tuple[str, str]] = []
    seen: set[str] = {Chem.MolToSmiles(mol, canonical=True)}

    def emit(rw, kind):
        s = _finish(rw, counts)
        if s and s not in seen:
            seen.add(s)
            out.append((s, kind))

    moves: list[tuple[float, str, tuple]] = []
    for a in mh.GetAtoms():
        g = a.GetIdx()
        z = a.GetAtomicNum()
        if z == 1:
            continue
        hn = heavy_nbrs(g)
        if len(hn) != 1:
            continue
        anc = hn[0]
        b = bond(g, anc)
        za = mh.GetAtomWithIdx(anc).GetAtomicNum()
        if b.GetBondType() == Chem.BondType.SINGLE:
            kind = None
            group_atom, anchor = g, anc
            if z == 8 and len(hs(g)) >= 1 and za == 6 and not has_dbl_o(anc):
                kind, site_z = "oh_move", 6
            elif z == 7 and len(hs(g)) == 2 and za == 6:
                kind, site_z = "nh2_move", 6
            elif z == 6 and len(hs(g)) == 3:
                if za == 6:
                    kind, site_z = "c_methyl_move", 6
                elif za == 8:
                    o = anc
                    on = heavy_nbrs(o)
                    if len(on) == 2:  # methoxy: also move the whole OMe group; and O-methyl swap to another OH
                        car = [x for x in on if x != g][0]
                        if mh.GetAtomWithIdx(car).GetAtomicNum() == 6 and not has_dbl_o(car):
                            moves += [(float(dist[car, s]), "ome_move", ("grp", o, car, s))
                                      for s in range(mh.GetNumAtoms())
                                      if heavy[s] and s != car and mh.GetAtomWithIdx(s).GetAtomicNum() == 6
                                      and hs(s) and arom[s] == arom[car] and dist[car, s] <= C1_MAX_DIST]
                    kind, site_z = "o_methyl_swap", 8
                elif za == 7:
                    kind, site_z = "n_methyl_swap", 7
            if kind is None:
                continue
            for s in range(mh.GetNumAtoms()):
                if not heavy[s] or s in (g, anchor) or mh.GetAtomWithIdx(s).GetAtomicNum() != site_z or not hs(s):
                    continue
                if kind in ("oh_move", "nh2_move", "c_methyl_move") and (arom[s] != arom[anchor]
                                                                       or dist[anchor, s] > C1_MAX_DIST):
                    continue
                if kind == "oh_move" and has_dbl_o(s):
                    continue
                if kind == "o_methyl_swap" and (len(heavy_nbrs(s)) != 1 or has_dbl_o(heavy_nbrs(s)[0])):
                    continue
                moves.append((float(dist[anchor, s]), kind, ("grp", group_atom, anchor, s)))
        elif b.GetBondType() == Chem.BondType.DOUBLE and z == 8 and za == 6:
            if any(mh.GetAtomWithIdx(x).GetAtomicNum() in (7, 8) for x in heavy_nbrs(anc) if x != g):
                continue  # acid / ester / lactone / amide carbonyls stay
            for s in range(mh.GetNumAtoms()):
                if (heavy[s] and s != anc and mh.GetAtomWithIdx(s).GetAtomicNum() == 6 and not arom[s]
                        and len(hs(s)) >= 2 and dist[anc, s] <= C1_MAX_DIST
                        and not any(mh.GetAtomWithIdx(x).GetAtomicNum() in (7, 8) for x in heavy_nbrs(s))):
                    moves.append((float(dist[anc, s]), "keto_move", ("keto", g, anc, s)))
    # C=C shifts (non-aromatic)
    for bd in mh.GetBonds():
        if bd.GetBondType() != Chem.BondType.DOUBLE or bd.GetIsAromatic():
            continue
        i, j = bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()
        if mh.GetAtomWithIdx(i).GetAtomicNum() != 6 or mh.GetAtomWithIdx(j).GetAtomicNum() != 6 or arom[i] or arom[j]:
            continue
        for a_, b_ in ((i, j), (j, i)):
            for c in heavy_nbrs(b_):
                if c == a_ or arom[c] or mh.GetAtomWithIdx(c).GetAtomicNum() != 6 or not hs(c):
                    continue
                if bond(b_, c).GetBondType() != Chem.BondType.SINGLE:
                    continue
                moves.append((1.0, "cc_shift", ("ccs", a_, b_, c)))
    # glycoside attachment swaps: anomeric C (ring C bonded to ring O and to exocyclic glycosidic O)
    ri = mh.GetRingInfo()
    for o in mh.GetAtoms():
        oi = o.GetIdx()
        if o.GetAtomicNum() != 8 or o.IsInRing():
            continue
        hn = heavy_nbrs(oi)
        if len(hn) != 2:
            continue
        for c, agl in ((hn[0], hn[1]), (hn[1], hn[0])):
            ca = mh.GetAtomWithIdx(c)
            if not ca.IsInRing() or ca.GetAtomicNum() != 6 or arom[c]:
                continue
            if not any(mh.GetAtomWithIdx(x).GetAtomicNum() == 8 and mh.GetAtomWithIdx(x).IsInRing()
                       and ri.NumAtomRings(x) and ri.AreAtomsInSameRing(c, x) for x in heavy_nbrs(c)):
                continue
            # sugar side = component of c after cutting c-oi; targets: OH oxygens on the other side
            rw0 = Chem.RWMol(mh)
            rw0.RemoveBond(c, oi)
            frags = Chem.GetMolFrags(rw0.GetMol(), sanitizeFrags=False)
            sugar = next(f for f in frags if c in f)
            for s in range(mh.GetNumAtoms()):
                if (mh.GetAtomWithIdx(s).GetAtomicNum() == 8 and s != oi and s not in sugar and hs(s)
                        and len(heavy_nbrs(s)) == 1 and not has_dbl_o(heavy_nbrs(s)[0])):
                    moves.append((0.5, "glyco_swap", ("glyco", c, oi, s)))
    moves.sort(key=lambda x: (x[0], x[1], x[2]))
    for _, kind, mv in moves:
        if len(out) >= cap:
            break
        rw = Chem.RWMol(mh)
        t = mv[0]
        try:
            if t == "grp":  # move group atom g from anchor to site s; one H from s to anchor
                _, g, anc, s = mv
                h = hs(s)[0]
                rw.RemoveBond(g, anc)
                rw.RemoveBond(h, s)
                rw.AddBond(g, s, Chem.BondType.SINGLE)
                rw.AddBond(h, anc, Chem.BondType.SINGLE)
            elif t == "keto":
                _, g, anc, s = mv
                h1, h2 = hs(s)[:2]
                rw.RemoveBond(g, anc)
                rw.RemoveBond(h1, s)
                rw.RemoveBond(h2, s)
                rw.AddBond(g, s, Chem.BondType.DOUBLE)
                rw.AddBond(h1, anc, Chem.BondType.SINGLE)
                rw.AddBond(h2, anc, Chem.BondType.SINGLE)
            elif t == "ccs":
                _, a_, b_, c = mv
                h = hs(c)[0]
                rw.GetBondBetweenAtoms(a_, b_).SetBondType(Chem.BondType.SINGLE)
                rw.GetBondBetweenAtoms(b_, c).SetBondType(Chem.BondType.DOUBLE)
                rw.RemoveBond(h, c)
                rw.AddBond(h, a_, Chem.BondType.SINGLE)
            elif t == "glyco":
                _, c, oi, s = mv
                h = hs(s)[0]
                rw.RemoveBond(c, oi)
                rw.RemoveBond(h, s)
                rw.AddBond(c, s, Chem.BondType.SINGLE)
                rw.AddBond(h, oi, Chem.BondType.SINGLE)
            for at in rw.GetAtoms():
                at.SetNoImplicit(True)
                at.SetIsAromatic(False)
            for bd in rw.GetBonds():
                bd.SetIsAromatic(False)
        except Exception:  # noqa: BLE001
            continue
        emit(rw, kind)
    return out


def c2_mmp_swaps(smiles: str, formula_key: int, lib: Any, cap: int = C2_MAX_PRODUCTS) -> list[str]:
    """Same-formula one-cut COCONUT MMP swaps of one seed (Y3 Method C2, line for line)."""
    from pipeline.formula_to_isomer import mmp_edit_gen as MEG
    return [p["smiles"] for p in MEG.apply_mmp_transforms_to_mol(smiles, int(formula_key), lib.zero_delta, lib,
                                                                 max_products=cap)]


def c4_round_trips(smiles: str, smol: Any, counts: np.ndarray) -> list[str]:
    """Two-step same-formula round trips seed -> r1 -> r2 with delta(r2) = -delta(r1) (Y3 Method C4, line for line)."""
    from rdkit import Chem
    from pipeline.formula_to_isomer import virtual_np_grounded as VNG
    out: list[str] = []
    n4 = 0
    for r1 in VNG.CURATED_REACTIONS:
        if n4 >= C4_CAP_PER_SEED:
            break
        neg = tuple(-x for x in r1.delta)
        r2s = VNG.REACTIONS_BY_DELTA.get(neg, ())
        if not r2s:
            continue
        icnt = counts + np.asarray(r1.delta, np.int64)
        if (icnt < 0).any():
            continue
        for ism in VNG.apply_reaction_to_mol(smol, r1, icnt, max_products=C4_MAX_INTER):
            im = Chem.MolFromSmiles(ism)
            if im is None:
                continue
            for r2 in r2s:
                for ps in VNG.apply_reaction_to_mol(im, r2, counts, max_products=C4_MAX_PROD):
                    if ps == smiles:
                        continue
                    out.append(ps)
                    n4 += 1
    return out


@dataclass(frozen=True)
class SeedEdits:
    """Products of one seed: `products` maps product SMILES -> kind bitmask (KIND_BITS). `ok` is False when the seed
    cannot be prepared or its prepared formula differs from its catalogue formula (then there are no products)."""

    smiles: str
    formula_key: int
    with_c4: bool
    ok: bool
    products: dict[str, int]


def seed_edits(smiles: str, formula_key: int, lib: Any, *, with_c4: bool) -> SeedEdits:
    """All C1, C2 (and C4 when `with_c4`) products of one seed. Deterministic; condition- and query-independent."""
    from pipeline.formula import rules
    from pipeline.formula_to_isomer import virtual_np_grounded as VNG
    fk = int(formula_key)
    scnt = rules.unpack_keys([fk])[0].astype(np.int64)
    smol = VNG._prepare_parent_mol(smiles)
    if smol is None:
        return SeedEdits(smiles, fk, with_c4, False, {})
    pc = VNG._mol_neutral_counts(smol)
    if pc is None or not np.array_equal(np.asarray(pc, np.int64), scnt):
        return SeedEdits(smiles, fk, with_c4, False, {})
    prods: dict[str, int] = {}
    for ps, _kind in c1_local_moves(smiles):
        prods[ps] = prods.get(ps, 0) | KIND_BITS["C1"]
    for ps in c2_mmp_swaps(smiles, fk, lib):
        prods[ps] = prods.get(ps, 0) | KIND_BITS["C2"]
    if with_c4:
        for ps in c4_round_trips(smiles, smol, scnt):
            prods[ps] = prods.get(ps, 0) | KIND_BITS["C4"]
    return SeedEdits(smiles, fk, with_c4, True, prods)


def load_mmp_library(path: Any = None) -> Any:
    """The COCONUT MMP library (`track2_mmp_edit/coconut_mmp_lib.json`, JSON; no pickle)."""
    from pipeline.formula_to_isomer import mmp_edit_gen as MEG
    from pipeline.paths import INPUTS
    return MEG.MMPLibrary.from_json(path or (INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json"))
