"""fragbde: frag2's fragment evidence with each fragment weighted by how easily the bonds cut to make it break
(results/rankers/fragbde/README.md has the hypothesis, the pre-registered rules and the readings).

frag2 (predict/scorers/frag2.py, unchanged and imported) weights a fragment only by how it was made (one acyclic cut,
a ring opening, two acyclic cuts), so a peak that needs a strong bond broken counts as much as one that needs a weak
bond broken. fragbde keeps frag2's enumeration, spectra, ions, tolerances and matching exactly and adds a weight:

  served      version 2 serves the FITTED effective energies (fragbde_params.json "fitted": one energy per class learned
              from tier-2 spectra, the pre-registered fallback of results/rankers/fragbde/README.md); the physical table
              below failed stage 1 and stays selectable (ENERGY_OVERRIDE = None) to reproduce that reading.
  energy      every cuttable bond (frag2's rule: a single, non-aromatic bond) gets a homolytic bond dissociation
              enthalpy from its environment class (bond_class): the elements, the carbon types (aryl, vinyl, acyl, sp,
              sp3), benzylic or allylic positions, carboxyl-like acyl carbons, acetal carbons, the substituent on an O,
              the oxidation state of S. Each class's value is one prototype bond of Luo's Table 3 (CRC Handbook,
              predict/scorers/fragbde_params.json, which names the row of every value and marks the stated proxies);
              a bond no class covers gets the default (an ordinary C-C bond).
  weight      a fragment made by n cuts (n = 1 or 2) of summed energy E gets f = exp(-max(0, E / n - E_REF) / E0)
              (E_REF 290, E0 40 kJ/mol): a cut at or below E_REF counts fully, and every E0 above it divides the weight
              by e. The energy enters per cut so that frag2's kind weights stay the only prior on the number of cuts
              (fragbde_weighted multiplies them); fragbde_weighted_sum (a secondary reading) uses the summed excess
              exp(-max(0, E - n E_REF) / E0) instead. A mass made several ways keeps its best weight.
Per spectrum (frag2's usable spectra, sqrt-intensity weights w_p summing to 1), candidate c of formula group G:
  explained     sum_p w_p F_c(p), F_c(p) the best f over c's ions explaining p (0 unexplained): frag2_explained with
                f in place of the indicator
  weighted      sum_p w_p max over ions of KIND_WEIGHT[kind] * SHIFT_WEIGHT[|k|] * f: frag2_weighted with f
  disc          sum_p w_p F_c(p) idf_p / log|G|, idf_p frag2's (from which members explain p at all); NaN for |G| = 1
  llr           sum_p w_p [F log(LLR_PI / q_c) + (1 - F) log((1 - LLR_PI) / (1 - q_c))], q_c frag2's ion density: a peak
                explained only through strong bonds counts partly as unexplained
  min_e         the lowest energy among the candidate's cuttable bonds (kJ/mol; NaN without one); per structure
  weak3         sum_p w_p [p explained by a side of one of the candidate's WEAK_CUTS weakest single acyclic cuts (all
                cuts tied with the third)]; NaN without an acyclic cuttable bond
  *_rank, *_gap within the formula group (frag2.group_relative) for weighted and llr
averaged over the molecule's usable spectra (frag2's SPECTRUM_LEVEL rule). The values depend on the candidate set, never
on the order of the keys (computed in the SMILES' sorted order); NaN where a value does not exist.
"""
from __future__ import annotations

import json
import time
import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from predict.fragments import H_ATOM, MIN_HEAVY, PAIR_MAX_HEAVY, _atom_mass, _components
from predict.scorers import Context, MoleculeInput, Scorer
from predict.scorers import frag2 as F2

PARAMS_FILE = Path(__file__).resolve().parent / "fragbde_params.json"
_PARAMS = json.loads(PARAMS_FILE.read_text())
E_REF = float(_PARAMS["weight"]["E_REF"])  # kJ/mol: a cut at or below it counts fully
E0 = float(_PARAMS["weight"]["E0"])  # kJ/mol: the weight's scale
DEFAULT_ENERGY = float(_PARAMS["default"]["value"])
ENERGY = {k: float(v["value"]) for k, v in _PARAMS["classes"].items()}
WEAK_CUTS = 3
FITTED = (_PARAMS.get("fitted") or {}).get("energies")  # the effective energies fitted on all of tier 2 (rankers/fragbde/fit.py --serve)
# The energies in use, {class: energy, "default": energy}: the fitted table as served (version 2). None selects the physical
# table (stage 1's reading); rankers/fragbde sets the per-fold tables of the tier-2 out-of-fold rows.
ENERGY_OVERRIDE = FITTED

BASE = ("explained", "weighted", "disc", "llr", "min_e", "weak3")
RELATIVE = ("weighted", "llr")
COLUMNS = tuple(f"fragbde_{b}" for b in BASE) + tuple(f"fragbde_{f}_{r}" for f in RELATIVE for r in ("rank", "gap"))
SECONDARY = ("fragbde_weighted_sum",)  # read in stage 1 only, not served
ALL_COLUMNS = COLUMNS + SECONDARY
HALOGEN = {9: "F", 17: "Cl", 35: "Br", 53: "I"}

_BT = None


def _bond_types():
    global _BT
    if _BT is None:
        from rdkit import Chem
        _BT = (Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE)
    return _BT


# -------------------------------------------------------------------------------------------------- bond environments

def _ctype(atom) -> str:
    """A carbon's type: aryl (aromatic), sp (a triple bond), acyl (a double bond to O or S), vinyl (another double
    bond), sp3 (none of these)."""
    if atom.GetIsAromatic():
        return "aryl"
    _, double, triple = _bond_types()
    acyl = vinyl = False
    for b in atom.GetBonds():
        t = b.GetBondType()
        if t == triple:
            return "sp"
        if t == double:
            if b.GetOtherAtom(atom).GetAtomicNum() in (8, 16):
                acyl = True
            else:
                vinyl = True
    return "acyl" if acyl else ("vinyl" if vinyl else "sp3")


def _stabilised(atom, partner: int) -> str | None:
    """'benzylic' when a neighbour of `atom` other than `partner` is aromatic, 'allylic' when one is a non-aromatic
    carbon with a C=C double bond, else None (the radical left by the cut is not resonance-stabilised)."""
    _, double, _ = _bond_types()
    benz = allyl = False
    for x in atom.GetNeighbors():
        if x.GetIdx() == partner:
            continue
        if x.GetIsAromatic():
            benz = True
        elif x.GetAtomicNum() == 6 and any(b.GetBondType() == double and b.GetOtherAtom(x).GetAtomicNum() == 6 for b in x.GetBonds()):
            allyl = True
    return "benzylic" if benz else ("allylic" if allyl else None)


def _carboxyl(acyl, partner: int) -> bool:
    """An acyl carbon with a single-bonded O or N besides `partner`: an acid, ester, amide or carbamate carbon."""
    single = _bond_types()[0]
    return any(b.GetBondType() == single and b.GetOtherAtom(acyl).GetAtomicNum() in (7, 8) and b.GetOtherAtom(acyl).GetIdx() != partner
               for b in acyl.GetBonds())


def _hetero(atom, partner: int) -> bool:
    return any(x.GetAtomicNum() in (7, 8) and x.GetIdx() != partner for x in atom.GetNeighbors())


def _double_o(atom) -> int:
    double = _bond_types()[1]
    return sum(1 for b in atom.GetBonds() if b.GetBondType() == double and b.GetOtherAtom(atom).GetAtomicNum() == 8)


def _cc(a, b) -> str:
    ta, tb = _ctype(a), _ctype(b)
    s2 = ("aryl", "vinyl")
    if "sp" in (ta, tb):
        return "CC_sp"
    if ta in s2 and tb in s2:
        return "CC_sp2_sp2"
    if ta == "acyl" and tb == "acyl":
        return "CC_acyl_acyl"
    if "acyl" in (ta, tb):
        acyl, other, to = (a, b, tb) if ta == "acyl" else (b, a, ta)
        carb = _carboxyl(acyl, other.GetIdx())
        if to in s2:
            return "CC_aryl_carboxyl" if carb else "CC_aryl_acyl"
        if _stabilised(other, acyl.GetIdx()):
            return "CC_benzylic_acyl"
        return "CC_alkyl_carboxyl" if carb else "CC_alkyl_acyl"
    if ta in s2 or tb in s2:
        return "CC_alkyl_aryl" if "aryl" in (ta, tb) else "CC_alkyl_vinyl"
    sa, sb = _stabilised(a, b.GetIdx()), _stabilised(b, a.GetIdx())
    if sa and sb:
        return "CC_bibenzylic"
    if sa or sb:
        return "CC_benzylic" if "benzylic" in (sa, sb) else "CC_allylic"
    if _hetero(a, b.GetIdx()) or _hetero(b, a.GetIdx()):
        return "CC_alpha_heteroatom"
    return "CC_alkyl"


def _co(c, o) -> str:
    tc = _ctype(c)
    xs = [x for x in o.GetNeighbors() if x.GetIdx() != c.GetIdx() and x.GetAtomicNum() > 1]
    x = xs[0] if xs else None
    zx = 0 if x is None else x.GetAtomicNum()
    tx = None if x is None else ("aryl" if x.GetIsAromatic() else (_ctype(x) if zx == 6 else ("peroxy" if zx == 8 else
                                                                                                ("hetero" if zx in (7, 15, 16) else "other"))))
    if tc == "acyl":
        if x is None:
            return "CO_acyl_OH"
        if tx == "aryl":
            return "CO_acyl_Oaryl"
        if tx == "acyl":
            return "CO_anhydride"
        return "CO_acyl_Oalkyl"
    if tc in ("aryl", "vinyl", "sp"):
        if x is None:
            return "CO_aryl_OH"
        return "CO_aryl_Oaryl" if tx == "aryl" else "CO_aryl_Oalkyl"
    if any(y.GetAtomicNum() == 8 and y.GetIdx() != o.GetIdx() for y in c.GetNeighbors()):
        return "CO_acetal"
    if tx == "acyl":
        return "CO_alkyl_Oacyl"
    if tx == "aryl":
        return "CO_alkyl_Oaryl"
    if tx == "hetero":
        return "CO_alkyl_Ohetero"
    if tx == "peroxy":
        return "CO_alkyl_Operoxy"
    if _stabilised(c, o.GetIdx()):
        return "CO_benzylic_OH" if x is None else "CO_benzylic_Oalkyl"
    return "CO_alkyl_OH" if x is None else "CO_alkyl_Oalkyl"


def _cn(c, n) -> str:
    tc = _ctype(c)
    if sum(1 for y in n.GetNeighbors() if y.GetAtomicNum() == 8) >= 2:
        return "CN_aryl_nitro" if tc in ("aryl", "vinyl") else "CN_alkyl_nitro"
    if tc == "acyl":
        return "CN_amide"
    if tc in ("aryl", "vinyl", "sp"):
        return "CN_aryl"
    return "CN_benzylic" if _stabilised(c, n.GetIdx()) else "CN_alkyl"


def _cs(c, s) -> str:
    d = _double_o(s)
    if d == 1:
        return "CS_sulfoxide"
    if d >= 2:
        return "CS_sulfone" if sum(1 for y in s.GetNeighbors() if y.GetAtomicNum() == 6) >= 2 else "CS_sulfonic"
    tc = _ctype(c)
    if tc == "acyl":
        return "CS_thioester"
    if tc in ("aryl", "vinyl", "sp"):
        return "CS_aryl"
    if _stabilised(c, s.GetIdx()):
        return "CS_benzylic"
    return "CS_alkyl_SH" if s.GetTotalNumHs() > 0 else "CS_alkyl"


def _cx(c, x, el: str) -> str:
    tc = _ctype(c)
    if tc == "acyl":
        kind = "acyl"
    elif tc in ("aryl", "vinyl", "sp"):
        kind = "aryl"
    else:
        kind = _stabilised(c, x.GetIdx()) or "alkyl"
    if f"C{el}_{kind}" not in ENERGY:  # no allylic C-F row: the benzylic one
        kind = "benzylic"
    return f"C{el}_{kind}"


def bond_class(bond) -> str | None:
    """The environment class (a key of fragbde_params.json's classes) of a bond; None: the default energy."""
    a, b = bond.GetBeginAtom(), bond.GetEndAtom()
    za, zb = a.GetAtomicNum(), b.GetAtomicNum()
    if za > zb:
        a, b, za, zb = b, a, zb, za
    if za == 6:
        if zb == 6:
            return _cc(a, b)
        if zb == 8:
            return _co(a, b)
        if zb == 7:
            return _cn(a, b)
        if zb == 16:
            return _cs(a, b)
        if zb in HALOGEN:
            return _cx(a, b, HALOGEN[zb])
        return None
    if za == zb == 8:
        return "OO_hydroperoxide" if a.GetTotalNumHs() > 0 or b.GetTotalNumHs() > 0 else "OO_dialkyl"
    if za == zb == 7:
        return "NN"
    if za == zb == 16:
        return "SS"
    if (za, zb) == (8, 16):
        return "SO_sulfonic" if _double_o(b) >= 2 else None
    if (za, zb) == (7, 8):
        ester = any(y.GetAtomicNum() > 1 and y.GetIdx() != a.GetIdx() for y in b.GetNeighbors())
        return "ON_nitrite_nitrate" if ester and _double_o(a) >= 1 else None
    return None


def bond_energies(mol) -> tuple[np.ndarray, list]:
    """(energy per bond index in kJ/mol, class per bond index or None for the default)."""
    if ENERGY_OVERRIDE is None:
        table, default = ENERGY, DEFAULT_ENERGY
    else:  # a fitted table: a class it lacks (unseen in its training folds) takes its default, never a physical value
        table, default = ENERGY_OVERRIDE, ENERGY_OVERRIDE["default"]
    classes = [bond_class(b) for b in mol.GetBonds()]
    return np.array([table.get(c, default) if c is not None else default for c in classes], np.float64), classes


def weight_mean(e_sum: np.ndarray, n: np.ndarray) -> np.ndarray:
    """f = exp(-max(0, E / n - E_REF) / E0): the per-cut energy."""
    return np.exp(-np.maximum(0.0, e_sum / n - E_REF) / E0)


def weight_sum(e_sum: np.ndarray, n: np.ndarray) -> np.ndarray:
    """exp(-max(0, E - n E_REF) / E0): the summed excess (the secondary reading)."""
    return np.exp(-np.maximum(0.0, e_sum - n * E_REF) / E0)


# ---------------------------------------------------------------------------------------------------------- structures

class StructureBDE:
    """One candidate: its heavy-atom composition, frag2's fragment masses (sorted unique float32 values as float64; the
    same array as frag2.structure's `frag`) with their best kind, and per mass the best weights over the ways it is
    made: f (weight_mean), kw (KIND_WEIGHT[kind] * f), kws (KIND_WEIGHT[kind] * weight_sum), weak (made by a side of
    one of the WEAK_CUTS weakest single acyclic cuts); min_e, the lowest energy of a cuttable bond (NaN without one);
    n_bridge, the acyclic cuttable bonds; classes, the class counts of the cuttable bonds (None: the default)."""
    __slots__ = ("composition", "frag", "frag_kind", "f", "kw", "kws", "weak", "min_e", "n_bridge", "classes")

    def __init__(self, composition, frag, frag_kind, f, kw, kws, weak, min_e, n_bridge, classes):
        self.composition, self.frag, self.frag_kind = composition, frag, frag_kind
        self.f, self.kw, self.kws, self.weak = f, kw, kws, weak
        self.min_e, self.n_bridge, self.classes = min_e, n_bridge, classes


def structure(smiles: str) -> StructureBDE | None:
    """frag2.structure's enumeration (the same cuttable bonds, pair rules, MIN_HEAVY and PAIR_MAX_HEAVY) with each way
    of making a fragment carrying the energy of its cuts; None when RDKit cannot parse the SMILES."""
    from collections import Counter
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    atoms = list(mol.GetAtoms())
    n = len(atoms)
    counts = Counter(a.GetSymbol() for a in atoms if a.GetAtomicNum() > 1)
    composition = "".join(f"{el}{counts[el]}" for el in sorted(counts))
    mass = np.array([_atom_mass(a) for a in atoms])
    heavy = np.array([a.GetAtomicNum() > 1 for a in atoms], np.int64)
    energy, classes = bond_energies(mol)
    edges, bridge, ring_cut = [], [], set()
    for b in mol.GetBonds():
        e = len(edges)
        edges.append((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        cuttable = b.GetBondType() == Chem.BondType.SINGLE and not b.GetIsAromatic()
        if cuttable and not b.IsInRing():
            bridge.append(e)
        elif cuttable:
            ring_cut.add(e)
    cut_classes = Counter(classes[e] for e in list(bridge) + sorted(ring_cut))
    cut_e = energy[list(bridge) + sorted(ring_cut)]
    min_e = float(cut_e.min()) if len(cut_e) else float("nan")
    out_m, out_h, out_k, out_e, out_n, out_w = [], [], [], [], [], []

    def add(m, h, kind: int, e, ncut: int, weak=None) -> None:
        m = np.atleast_1d(np.asarray(m, np.float64))
        out_m.append(m)
        out_h.append(np.atleast_1d(np.asarray(h, np.int64)))
        out_k.append(np.full(len(m), kind, np.int64))
        out_e.append(np.broadcast_to(np.asarray(e, np.float64), m.shape).copy())
        out_n.append(np.full(len(m), ncut, np.float64))
        out_w.append(np.zeros(len(m), bool) if weak is None else np.broadcast_to(np.asarray(weak, bool), m.shape).copy())

    comp0 = np.array(_components(n, edges, set()))
    inv0 = np.unique(comp0, return_inverse=True)[1]
    pairs = int(heavy.sum()) <= PAIR_MAX_HEAVY
    if bridge:
        node = np.unique(_components(n, edges, set(bridge)), return_inverse=True)[1]
        n_node = int(node.max()) + 1
        node_m = np.bincount(node, weights=mass, minlength=n_node)
        node_h = np.bincount(node, weights=heavy, minlength=n_node).astype(np.int64)
        adj = [[] for _ in range(n_node)]
        for j, e in enumerate(bridge):
            a, b = node[edges[e][0]], node[edges[e][1]]
            adj[a].append((b, j))
            adj[b].append((a, j))
        child = np.zeros(len(bridge), np.int64)
        tree = np.full(n_node, -1, np.int64)
        tin, tout = np.zeros(n_node, np.int64), np.zeros(n_node, np.int64)
        sub_m, sub_h = node_m.copy(), node_h.copy()
        clock = 0
        for root in range(n_node):
            if tree[root] >= 0:
                continue
            tree[root] = root
            stack, order = [(root, -1, 0)], []
            while stack:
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
            for v in reversed(order):
                for w, j in adj[v]:
                    if child[j] == w and tin[w] > tin[v]:
                        sub_m[v] += sub_m[w]
                        sub_h[v] += sub_h[w]
        tot_m = np.bincount(tree, weights=node_m, minlength=n_node)
        tot_h = np.bincount(tree, weights=node_h, minlength=n_node).astype(np.int64)
        c = child
        eb = energy[bridge]
        third = np.sort(eb)[min(WEAK_CUTS, len(eb)) - 1]
        weak = eb <= third  # the WEAK_CUTS weakest single cuts, every cut tied with the last of them included
        T_m, T_h = tot_m[tree[c]], tot_h[tree[c]]
        add(sub_m[c], sub_h[c], 1, eb, 1, weak)
        add(T_m - sub_m[c], T_h - sub_h[c], 1, eb, 1, weak)
        if pairs and len(bridge) > 1:
            i, j = np.triu_indices(len(bridge), 1)
            ci, cj = c[i], c[j]
            same = tree[ci] == tree[cj]
            i, j, ci, cj = i[same], j[same], ci[same], cj[same]
            T_m, T_h = tot_m[tree[ci]], tot_h[tree[ci]]
            j_under_i = (tin[ci] <= tin[cj]) & (tin[cj] < tout[ci])
            i_under_j = (tin[cj] <= tin[ci]) & (tin[ci] < tout[cj])
            nested = j_under_i | i_under_j
            inner = np.where(j_under_i, cj, ci)
            outer = np.where(j_under_i, ci, cj)
            e2 = eb[i] + eb[j]
            add(np.where(nested, sub_m[inner], sub_m[ci]), np.where(nested, sub_h[inner], sub_h[ci]), 3, e2, 2)
            add(np.where(nested, sub_m[outer] - sub_m[inner], sub_m[cj]), np.where(nested, sub_h[outer] - sub_h[inner], sub_h[cj]), 3, e2, 2)
            add(np.where(nested, T_m - sub_m[outer], T_m - sub_m[ci] - sub_m[cj]), np.where(nested, T_h - sub_h[outer], T_h - sub_h[ci] - sub_h[cj]), 3, e2, 2)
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
                    if lab.max() == inv0.max():
                        continue
                    add(np.bincount(lab, weights=mass), np.bincount(lab, weights=heavy).astype(np.int64), 2, energy[pair[0]] + energy[pair[1]], 2)
    if out_m:
        m, h, k = np.concatenate(out_m), np.concatenate(out_h), np.concatenate(out_k)
        e, ncut, wk = np.concatenate(out_e), np.concatenate(out_n), np.concatenate(out_w)
        ok = h >= MIN_HEAVY
        m32, k, e, ncut, wk = m[ok].astype(np.float32), k[ok], e[ok], ncut[ok], wk[ok]
        frag32, inv = np.unique(m32, return_inverse=True)
        kwt = np.array([0.0, F2.KIND_WEIGHT[1], F2.KIND_WEIGHT[2], F2.KIND_WEIGHT[3]])
        fm = weight_mean(e, ncut)
        nf = len(frag32)
        frag_kind = np.full(nf, 9, np.int64)
        np.minimum.at(frag_kind, inv, k)
        f, kw, kws = np.zeros(nf), np.zeros(nf), np.zeros(nf)
        np.maximum.at(f, inv, fm)
        np.maximum.at(kw, inv, kwt[k] * fm)
        np.maximum.at(kws, inv, kwt[k] * weight_sum(e, ncut))
        weak_f = np.zeros(nf, bool)
        np.logical_or.at(weak_f, inv, wk)
        frag, frag_kind = frag32.astype(np.float64), frag_kind.astype(np.int8)
    else:
        frag, frag_kind = np.zeros(0), np.zeros(0, np.int8)
        f, kw, kws, weak_f = np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, bool)
    return StructureBDE(composition, frag, frag_kind, f, kw, kws, weak_f, min_e, len(bridge), dict(cut_classes))


def _structure_one(smiles):
    return structure(smiles)


def structures(smiles_list, processes: int = 1, chunksize: int = 64) -> list:
    smiles_list = list(smiles_list)
    if processes <= 1 or len(smiles_list) < 200:
        return [structure(s) for s in smiles_list]
    with get_context("spawn").Pool(processes) as pool:
        return pool.map(_structure_one, smiles_list, chunksize=chunksize)


# ------------------------------------------------------------------------------------------------------------ matching

N_W = 4  # the ion weights: f, kw, kws, weak


def _ion_table(structs: list, carrier: float):
    """All candidates' fragment ions for one carrier (frag2's SHIFTS): (m/z sorted, candidate index, weights (n, N_W):
    f, kw * SHIFT_WEIGHT, kws * SHIFT_WEIGHT, weak indicator, fragment id)."""
    mz, cand, w, fid = [], [], [], []
    base = 0
    for i, s in enumerate(structs):
        if s is None or len(s.frag) == 0:
            continue
        ids = base + np.arange(len(s.frag))
        for k in F2.SHIFTS:
            sw = F2.SHIFT_WEIGHT[abs(int(k))]
            mz.append(s.frag + k * H_ATOM + carrier)
            cand.append(np.full(len(s.frag), i, np.int64))
            w.append(np.column_stack([s.f, s.kw * sw, s.kws * sw, s.weak.astype(np.float64)]))
            fid.append(ids)
        base += len(s.frag)
    if not mz:
        return np.zeros(0), np.zeros(0, np.int64), np.zeros((0, N_W)), np.zeros(0, np.int64)
    mz, cand, w, fid = np.concatenate(mz), np.concatenate(cand), np.vstack(w), np.concatenate(fid)
    o = np.argsort(mz, kind="stable")
    return mz[o], cand[o], w[o], fid[o]


def explain(table, n_cand: int, sp) -> np.ndarray:
    """(N_W, n_cand, n_peaks): per weight, the best weight of an ion explaining each peak per candidate (0: unexplained);
    frag2.explain_matrix's search."""
    ion_mz, ion_c, ion_w = table[:3]
    E = np.zeros((N_W, n_cand, len(sp.mz)))
    if len(ion_mz) == 0:
        return E
    tol = F2._tol(sp.mz)
    lo = np.searchsorted(ion_mz, sp.mz - tol, "left")
    hi = np.searchsorted(ion_mz, sp.mz + tol, "right")
    cnt = hi - lo
    if cnt.sum() == 0:
        return E
    peak = np.repeat(np.arange(len(sp.mz)), cnt)
    idx = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi) if b > a])
    for k in range(N_W):
        np.maximum.at(E[k], (ion_c[idx], peak), ion_w[idx, k])
    return E


# ------------------------------------------------------------------------------------------------------------ features

def molecule_features(structs: list, spectra: list) -> np.ndarray:
    """(len(structs), len(ALL_COLUMNS)) for one molecule's candidates (StructureBDE or None) and its usable spectra
    (frag2.Spectrum)."""
    n = len(structs)
    X = np.full((n, len(ALL_COLUMNS)), np.nan)
    if n == 0:
        return X
    col = {c: i for i, c in enumerate(ALL_COLUMNS)}
    valid = np.array([s is not None for s in structs])
    X[valid, col["fragbde_min_e"]] = [s.min_e for s in structs if s is not None]
    if not spectra or not valid.any():
        return X
    comps = [s.composition if s is not None else None for s in structs]
    codes = {c: i for i, c in enumerate(sorted({c for c in comps if c is not None}))}
    gid = np.array([codes[c] if c is not None else -1 - i for i, c in enumerate(comps)])
    groups = [np.flatnonzero(gid == g) for g in np.unique(gid[valid])]
    tables = {c: _ion_table(structs, c) for c in {c for sp in spectra for c in sp.carriers}}
    names = ("explained", "weighted", "disc", "llr", "weak3", "weighted_sum")
    per = {b: [] for b in names}
    for sp in spectra:
        E = np.zeros((N_W, n, len(sp.mz)))
        for c in sp.carriers:
            E = np.maximum(E, explain(tables[c], n, sp))
        F, K, KS, WK = E
        B = F > 0
        disc = np.full(n, np.nan)
        for idx in groups:
            if len(idx) >= 2:
                npk = B[idx].sum(axis=0)
                idf = np.where(npk > 0, np.log(len(idx) / np.maximum(npk, 1)), 0.0)
                disc[idx] = (F[idx] * (sp.w * idf)[None, :]).sum(axis=1) / np.log(len(idx))
        n_ions = np.zeros(n)
        for c in sp.carriers:
            n_ions += F2.ion_stats(tables[c], n, sp)[0]
        q = np.clip(n_ions * 2 * float(F2._tol(0.5 * (sp.lo + sp.hi))) / max(sp.hi - sp.lo, 1.0), 1e-3, 0.95)
        llr = (F * np.log(F2.LLR_PI / q)[:, None] + (1 - F) * np.log((1 - F2.LLR_PI) / (1 - q))[:, None]) @ sp.w
        for b, v in zip(names, (F @ sp.w, K @ sp.w, disc, llr, (WK > 0) @ sp.w, KS @ sp.w)):
            v = np.asarray(v, np.float64).copy()
            v[~valid] = np.nan
            per[b].append(v)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for b, vs in per.items():
            X[:, col[f"fragbde_{b}"]] = np.nanmean(np.vstack(vs), axis=0)
    no_bridge = np.array([s is None or s.n_bridge == 0 for s in structs])
    X[no_bridge, col["fragbde_weak3"]] = np.nan
    gid_rel = np.where(valid, gid, -1 - np.arange(n))
    for f in RELATIVE:
        rel = F2.group_relative(X[:, col[f"fragbde_{f}"]], gid_rel)
        X[:, col[f"fragbde_{f}_rank"]] = rel[:, 0]
        X[:, col[f"fragbde_{f}_gap"]] = rel[:, 1]
    return X


# -------------------------------------------------------------------------------------------------------------- scorer

class FragbdeScorer(Scorer):
    name = "fragbde"
    columns = COLUMNS
    version = "2"  # 2: serves the fitted effective energies (stage 2); 1 served the physical table

    def __init__(self):
        self.structs: dict = {}  # SMILES -> StructureBDE or None
        self.timing = {"structures": 0, "structures_s": 0.0, "features_s": 0.0}

    def ensure(self, smiles_list, processes: int = 1, log=print) -> None:
        todo = list(dict.fromkeys(s for s in smiles_list if s not in self.structs))
        if not todo:
            return
        t = time.time()
        self.structs.update(zip(todo, structures(todo, processes)))
        secs = time.time() - t
        self.timing["structures"] += len(todo)
        self.timing["structures_s"] += secs
        log(f"fragbde: {len(todo):,} structures in {secs:.1f} s on {processes} processes")

    def score(self, molecules: list[MoleculeInput], ctx: Context) -> dict[str, np.ndarray]:
        self.ensure([s for m in molecules for s in m.smiles], max(1, int(ctx.processes or 1)), ctx.log)
        keep = [ALL_COLUMNS.index(c) for c in COLUMNS]
        t = time.time()
        out = {}
        for m in molecules:
            # computed in the SMILES' sorted order and put back (no dependence on the order of the keys)
            o = np.argsort(np.array(m.smiles, dtype=object).astype(str), kind="stable")
            X = molecule_features([self.structs[m.smiles[i]] for i in o], F2.spectra_of(m.rows))[:, keep]
            res = np.empty_like(X)
            res[o] = X
            out[m.molecule_id] = res
        self.timing["features_s"] += time.time() - t
        return out


SCORER = FragbdeScorer()
