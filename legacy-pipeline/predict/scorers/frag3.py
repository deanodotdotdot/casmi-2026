"""frag3: frag2's recorded next steps (results/rankers/frag2/README.md, "What I would do next") as a scorer of its own
(results/rankers/frag3/README.md has the choices, the single-column readings and the stacked test).

frag3 reuses frag2's enumeration, groups, spectra and matching by import (predict/scorers/frag2.py, unchanged) and adds
four things, each switchable through a module constant so that rankers/frag3/explore.py can read it alone. The shipped
setting is what the pre-registered rules chose on tier 2 (results/rankers/frag3/decisions.json): (a) dropped (its loss_nb
not shipped, RIVALS_TOP None), (b) kept with whole-group rival rates, (c) kept as the RDA cuts only (DEPTH3 False: depth 3
read below the same setting without it), (d) kept as NH4+ an extra carrier of [M+NH4]+ and the metal alone as the carrier
of [M+Na]+ and [M+K]+.

  (a) LOSS TABLE, TOP-5 RIVALS  frag2's naive-Bayes loss score over frag2's 15 diagnostic losses, with the rival rates of
      the log-likelihood ratios fitted among the answer's first RIVALS_TOP same-formula rivals in S4's order (where the
      re-ranker's decisions are) instead of over the whole formula group (predict/scorers/frag3_losses.json, "llr";
      rankers/frag3/losses.py). The observations are frag2's (frag2.spectra_of, frag2.loss_strengths).
  (b) PAIRWISE LOSSES  PAIR_LOSSES: differences between two peaks of a spectrum, or between a reference ion and a peak
      for the multi-residue units, as observed-loss indicators: a sugar residue between two fragment peaks (a sequential
      sugar loss), a disaccharide unit from a reference ion (two sugars lost at once or in sequence), the C2H4 step of an
      alkyl chain between two fragment peaks, the common fatty acids (as the acid and as the ketene) between any two of
      the peaks and the reference ions. A candidate can lose L when one side of one of its single acyclic cleavages
      (frag2's `cleave`), plus a hydrogen shift of -1..1, weighs L (within SIDE_TOL); a disaccharide unit also when two
      different cleavages weigh its two residues; the C2H4 step when it has an acyclic CH2-CH2 or CH3-CH2 bond. Scored as
      (b1) the share of the observed pairwise losses' strength the candidate can account for and (b2) a naive-Bayes
      score with its own table ("pair_llr", fitted like (a)).
  (c) DEPTH-3 RING FRAGMENTS  two cuts in one ring (frag2's ring opening) plus one acyclic cut, for structures of at most
      RING3_MAX_HEAVY heavy atoms (kind 5). Also the retro-Diels-Alder cuts frag2 cannot make: RDKit aromatizes the
      4-pyranone ring of flavones, flavonols and isoflavones (and the pyranone of coumarins, the pyrylium of
      anthocyanidins, furans), and frag2 only cuts non-aromatic single bonds, so none of their RDA fragments exist there.
      RDA_HETERO cuts the Kekule-single bonds of an aromatic ring holding an oxygen (never a ring-fusion bond) in pairs
      within the ring (kind 4) and those pairs plus one acyclic cut (kind 6). The ring cleavages (every disconnecting
      pair of either rule) are kept with their two sides, as frag2 keeps the acyclic ones, for a coverage.
  (d) PER-ADDUCT CARRIERS  a [M+NH4]+ precursor loses NH3 before it fragments, so its fragment ions are those of
      [M+H]+: NH4_RULE "mh" takes [M+H]+ as the spectrum's precursor (the fragment region ends BELOW_PRECURSOR below
      [M+H]+, so the [M+H]+ peak, which no bond-cut fragment explains, is not counted against every candidate); "frag2"
      keeps frag2's rule. NH4_CARRIER also keeps NH4+ as a carrier. NA_CARRIERS and K_CARRIERS ("both", frag2's; "metal";
      "proton") are the carrier rules read for [M+Na]+ and [M+K]+.

The columns (FRAG3_COLUMNS; COLUMNS, the shipped 17, leaves out (a)'s loss_nb and its rank and gap, dropped on tier 2):
  explained, weighted   frag2's explained and kind-weighted shares over the depth-3 fragment set (KIND_WEIGHT3)
  precision             the share of the candidate's distinct fragments (depth 3 included) with an ion in the fragment
                        region that match a peak
  cover_w               frag2's weighted cleavage coverage over the acyclic and the ring cleavages together
  ring_cover            the same over the ring cleavages alone (NaN for a candidate without an observable ring cleavage)
  loss_nb               (a)
  pair_loss, pair_nb    (b1), (b2)
  rda_explained         the share of the peaks that only the candidate's RDA fragments (best kind 4) explain, none of
                        its others (0 without RDA fragments); rda_precision, rda_cover: precision and weighted coverage
                        over the RDA fragments and the RDA ring cleavages alone (NaN without any): the second iteration's
                        columns, which duplicate no frag2 column (frag3a)
  *_rank, *_gap         within the formula group, as frag2's (frag2.group_relative), for RELATIVE3
Per spectrum then averaged over the molecule's usable spectra, as frag2. The values depend on the candidate set, never on
the order of the keys (computed in the SMILES' sorted order); NaN where a value does not exist.
"""
from __future__ import annotations

import time
from multiprocessing import get_context

import numpy as np

from clean.adducts import ADDUCTS, K, NA, NH4, PROTON
from predict.fragments import H_ATOM, MIN_HEAVY, PAIR_MAX_HEAVY, _atom_mass, _components
from predict.scorers import Context, MoleculeInput, Scorer
from predict.scorers import frag2 as F2

# ------------------------------------------------------------------------------------------------------------- settings

# The shipped values are the ones results/rankers/frag3/README.md's pre-registered rules chose on tier 2 (rankers/frag3/decide.py,
# results/rankers/frag3/decisions.json); the alternatives stay switchable for rankers/frag3/explore.py.
RIVALS_TOP = None  # (a), (b2): the rival rates over the answer's first RIVALS_TOP same-formula rivals in S4's order; None: the
#                    whole group. (a)'s 5 read below frag2's whole-group table out of fold and was dropped; (b2) is fitted like
#                    frag2's (whole group), as the rule says when (a) is dropped
RIVALS_TRIED = 5  # (a)'s value, read and dropped
RING3_MAX_HEAVY = 60  # (c): depth-3 fragments only for structures of at most this many heavy atoms (frag2's pairs: 60)
RDA_HETERO = True  # (c): retro-Diels-Alder cuts in aromatic O-heterocycles (kind 4, and kind 6 with DEPTH3)
DEPTH3 = False  # (c): a ring pair plus one acyclic cut (kinds 5 and 6): read below the same setting without it and dropped
# kinds: 1 one acyclic cut, 2 a ring opening (two cuts in one ring), 3 two acyclic cuts (frag2's three); 4 an RDA pair in
# an aromatic O-heterocycle, 5 a ring opening plus one acyclic cut, 6 an RDA pair plus one acyclic cut
KIND_WEIGHT3 = {1: 1.0, 2: 1.0, 3: 0.5, 4: 1.0, 5: 0.5, 6: 0.5}
KINDS_USED = (1, 2, 3, 4)  # the kinds the matching uses (explore.py reads subsets): frag2's three and the RDA pairs
RING_COVER_IN_COVER = True  # cover_w over the acyclic and the ring cleavages (False: frag2's acyclic ones only)
NH4_RULE = "frag2"  # (d): "mh" the fragment region below [M+H]+ for [M+NH4]+; "frag2" frag2's rule (chosen)
NH4_CARRIER = True  # (d): NH4+ kept as a carrier of [M+NH4]+ fragments as well as H+ (chosen)
NA_CARRIERS = "metal"  # (d): [M+Na]+ fragment carriers: "both" (H+ and Na+, frag2's), "metal" (Na+, chosen), "proton" (H+)
K_CARRIERS = "metal"  # the same for [M+K]+ ("metal" chosen)
SIDE_TOL = 0.003  # (b): a cleavage side (exact structure masses) weighs a loss within 3 mDa
NH3 = NH4 - PROTON
C2H4 = 28.031300

# (b): name -> (neutral mass, the kind of pair: "frag" between two fragment peaks, "ref" from a reference ion, "any"
# between any two of the peaks and the reference ions, and what makes a candidate able to lose it)
_HEX, _DHEX, _PENT, _URON = 162.052824, 146.057909, 132.042259, 176.032088
_FA = {  # fatty acids RCOOH, C12:0 to C22:6 (acid; the ketene is the acid minus H2O)
    "C12:0": 200.177630, "C14:0": 228.208930, "C16:0": 256.240230, "C16:1": 254.224580, "C18:0": 284.271530,
    "C18:1": 282.255880, "C18:2": 280.240230, "C18:3": 278.224580, "C20:4": 304.240230, "C20:5": 302.224580,
    "C22:6": 328.240230,
}
PAIR_LOSSES = {
    "seq_hexose": (_HEX, "frag", ("side", (_HEX,))),
    "seq_deoxyhexose": (_DHEX, "frag", ("side", (_DHEX,))),
    "seq_pentose": (_PENT, "frag", ("side", (_PENT,))),
    "seq_uronic": (_URON, "frag", ("side", (_URON,))),
    "di_hex_hex": (2 * _HEX, "ref", ("unit", (_HEX, _HEX))),
    "di_hex_dhex": (_HEX + _DHEX, "ref", ("unit", (_HEX, _DHEX))),
    "di_hex_pent": (_HEX + _PENT, "ref", ("unit", (_HEX, _PENT))),
    "di_dhex_dhex": (2 * _DHEX, "ref", ("unit", (_DHEX, _DHEX))),
    "di_dhex_pent": (_DHEX + _PENT, "ref", ("unit", (_DHEX, _PENT))),
    "di_pent_pent": (2 * _PENT, "ref", ("unit", (_PENT, _PENT))),
    "di_hex_uronic": (_HEX + _URON, "ref", ("unit", (_HEX, _URON))),
    "C2H4": (C2H4, "frag", ("smarts", "chain")),
    **{f"fa_{k}": (v, "any", ("side", (v,))) for k, v in _FA.items()},
    **{f"ketene_{k}": (v - 18.010565, "any", ("side", (v - 18.010565,))) for k, v in _FA.items()},
}
PAIR_SMARTS = {"chain": "[CX4;H2,H3]-!@[CX4;H2]"}

BASE3 = ("explained", "weighted", "precision", "cover_w", "ring_cover", "loss_nb", "pair_loss", "pair_nb",
         "rda_explained", "rda_precision", "rda_cover")
RELATIVE3 = ("weighted", "precision", "cover_w", "ring_cover", "loss_nb", "pair_nb", "rda_explained")
FRAG3_COLUMNS = tuple(f"frag3_{b}" for b in BASE3) + tuple(f"frag3_{f}_{r}" for f in RELATIVE3 for r in ("rank", "gap"))
# the shipped columns of the first iteration: the kept improvements' ((b), (c) with (d)'s rules); (a)'s loss_nb and its
# rank and gap were dropped. The RDA-only columns (the second iteration, results/rankers/frag3/README.md) are frag3a's.
COLUMNS = ("frag3_explained", "frag3_weighted", "frag3_precision", "frag3_cover_w", "frag3_ring_cover", "frag3_pair_loss", "frag3_pair_nb",
           "frag3_weighted_rank", "frag3_weighted_gap", "frag3_precision_rank", "frag3_precision_gap", "frag3_cover_w_rank", "frag3_cover_w_gap",
           "frag3_ring_cover_rank", "frag3_ring_cover_gap", "frag3_pair_nb_rank", "frag3_pair_nb_gap")

_PAIR_PATTERNS = None


def _pair_patterns():
    global _PAIR_PATTERNS
    if _PAIR_PATTERNS is None:
        from rdkit import Chem
        _PAIR_PATTERNS = {k: Chem.MolFromSmarts(v) for k, v in PAIR_SMARTS.items()}
    return _PAIR_PATTERNS


# ---------------------------------------------------------------------------------------------------------- structures

class Structure3:
    """frag2's Structure (`base`) plus the fragments frag3 adds (masses `extra` with kinds `extra_kind`, 4 to 6, not
    deduplicated against the base), the ring cleavages' two sides (n, 2; NaN for a side below MIN_HEAVY heavy atoms)
    with whether the RDA rule made each (`ring_het`), and the pairwise losses the structure can account for
    (`can_pair`, aligned with PAIR_LOSSES)."""
    __slots__ = ("base", "extra", "extra_kind", "ring_sides", "ring_het", "can_pair", "_view")

    def __init__(self, base, extra, extra_kind, ring_sides, ring_het, can_pair):
        self.base, self.extra, self.extra_kind, self.ring_sides, self.ring_het, self.can_pair = base, extra, extra_kind, ring_sides, ring_het, can_pair
        self._view = None

    def __getstate__(self):  # the cached view is not shipped to the feature workers (they rebuild it)
        return (self.base, self.extra, self.extra_kind, self.ring_sides, self.ring_het, self.can_pair)

    def __setstate__(self, state):
        self.base, self.extra, self.extra_kind, self.ring_sides, self.ring_het, self.can_pair = state
        self._view = None

    @property
    def composition(self):
        return self.base.composition


def rda_bonds(mol) -> set:
    """The bonds the RDA rule may cut: in an aromatic ring (every bond aromatic) holding an oxygen, the bonds single in
    RDKit's Kekule form that belong to that ring only (no ring-fusion bond)."""
    from rdkit import Chem
    ri = mol.GetRingInfo()
    try:
        k = Chem.Mol(mol)
        Chem.Kekulize(k, clearAromaticFlags=True)
    except Exception:
        return set()
    out = set()
    for ring_atoms, ring_bonds in zip(ri.AtomRings(), ri.BondRings()):
        if not all(mol.GetBondWithIdx(e).GetIsAromatic() for e in ring_bonds):
            continue
        if not any(mol.GetAtomWithIdx(a).GetAtomicNum() == 8 for a in ring_atoms):
            continue
        for e in ring_bonds:
            if ri.NumBondRings(e) == 1 and k.GetBondWithIdx(e).GetBondType() == Chem.BondType.SINGLE:
                out.add(e)
    return out


def _bridge_tree(n: int, edges: list, bridge: list, mass: np.ndarray, heavy: np.ndarray):
    """frag2's contracted forest of the cuttable acyclic bonds (predict/scorers/frag2.py's structure, the same walk):
    (node per atom, child node per bridge, tree root per node, tin, tout, subtree mass and heavy count per node, tree mass
    and heavy count per root)."""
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
    return node, child, tree, tin, tout, sub_m, sub_h, tot_m, tot_h


def _can_pair(base, mol) -> np.ndarray:
    """(len(PAIR_LOSSES),) 0/1: the pairwise losses the structure can account for (the module docstring, (b))."""
    sides = base.cleave.ravel() if len(base.cleave) else np.zeros(0)
    sides = sides[~np.isnan(sides)]
    shifted = (sides[:, None] + np.array([-1.0, 0.0, 1.0])[None, :] * H_ATOM) if len(sides) else np.zeros((0, 3))
    n_cleave = len(base.cleave)

    def cuts_weighing(m: float) -> set:
        """The cleavages (row indices of base.cleave) with a side weighing m."""
        if n_cleave == 0:
            return set()
        c = base.cleave
        hit = np.zeros(n_cleave, bool)
        for side in (0, 1):
            s = c[:, side]
            ok = ~np.isnan(s)
            for k in (-1.0, 0.0, 1.0):
                hit |= ok & (np.abs(np.where(ok, s, 0.0) + k * H_ATOM - m) <= SIDE_TOL)
        return set(np.flatnonzero(hit).tolist())

    pats = _pair_patterns()
    out = np.zeros(len(PAIR_LOSSES), np.int8)
    for i, (mass, _, (how, arg)) in enumerate(PAIR_LOSSES.values()):
        if how == "side":
            out[i] = bool(len(shifted)) and bool(np.any(np.abs(shifted - arg[0]) <= SIDE_TOL))
        elif how == "unit":
            if bool(len(shifted)) and np.any(np.abs(shifted - mass) <= SIDE_TOL):
                out[i] = 1
            else:
                a, b = cuts_weighing(arg[0]), cuts_weighing(arg[1])
                out[i] = any(x != y for x in a for y in b)
        else:  # a SMARTS
            out[i] = mol.HasSubstructMatch(pats[arg])
    return out


def structure3(smiles: str) -> Structure3 | None:
    """The Structure3 of one SMILES (None when RDKit cannot parse it): frag2.structure plus the module docstring's (b)
    and (c)."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    base = F2.structure(smiles)
    if base is None:
        return None
    mol = Chem.MolFromSmiles(smiles)
    atoms = list(mol.GetAtoms())
    n = len(atoms)
    mass = np.array([_atom_mass(a) for a in atoms])
    heavy = np.array([a.GetAtomicNum() > 1 for a in atoms], np.int64)
    n_heavy = int(heavy.sum())
    edges, bridge, ring_cut = [], [], set()
    for b in mol.GetBonds():
        e = len(edges)
        edges.append((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        cuttable = b.GetBondType() == Chem.BondType.SINGLE and not b.GetIsAromatic()
        if cuttable and not b.IsInRing():
            bridge.append(e)
        elif cuttable:
            ring_cut.add(e)
    hetero = rda_bonds(mol) if (RDA_HETERO and n_heavy <= PAIR_MAX_HEAVY) else set()
    out_m, out_h, out_k, sides, side_het = [], [], [], [], []
    n0 = int(np.unique(_components(n, edges, set()), return_inverse=True)[1].max())  # components of the intact structure - 1
    deep = DEPTH3 and bool(bridge) and n_heavy <= RING3_MAX_HEAVY
    if deep:
        node, child, tree, tin, tout, sub_m, sub_h, tot_m, tot_h = _bridge_tree(n, edges, bridge, mass, heavy)
        ends = np.array([edges[e] for e in bridge], np.int64)  # (n_bridge, 2) atom endpoints
    if n_heavy <= PAIR_MAX_HEAVY and (ring_cut or hetero):
        done = set()
        for ring in mol.GetRingInfo().BondRings():
            cut = sorted(e for e in ring if e in ring_cut or e in hetero)
            for x in range(len(cut)):
                for y in range(x + 1, len(cut)):
                    pair = (cut[x], cut[y])
                    if pair in done:
                        continue
                    done.add(pair)
                    lab = np.unique(_components(n, edges, set(pair)), return_inverse=True)[1]
                    if lab.max() == n0:  # still connected
                        continue
                    het = pair[0] in hetero or pair[1] in hetero
                    cm = np.bincount(lab, weights=mass)
                    ch = np.bincount(lab, weights=heavy).astype(np.int64)
                    la, lb = lab[edges[pair[0]][0]], lab[edges[pair[0]][1]]
                    if la == lb:  # the pair's first bond does not separate its own ends: take the second's
                        la, lb = lab[edges[pair[1]][0]], lab[edges[pair[1]][1]]
                    sides.append([cm[la] if ch[la] >= MIN_HEAVY else np.nan, cm[lb] if ch[lb] >= MIN_HEAVY else np.nan])
                    side_het.append(het)
                    if het:  # frag2 already has the ring openings of its own rule (kind 2)
                        out_m.append(cm)
                        out_h.append(ch)
                        out_k.append(np.full(len(cm), 4, np.int64))
                    if deep:
                        v = node[edges[pair[0]][0]]  # the ring's atoms all lie in one node of the forest
                        same = tree[child] == tree[v]
                        if not same.any():
                            continue
                        c = child[same]
                        e2 = ends[same]
                        ring_below = (tin[c] <= tin[v]) & (tin[v] < tout[c])  # the ring lies on the child's side
                        T_m, T_h = tot_m[tree[v]], tot_h[tree[v]]
                        far_m = np.where(ring_below, T_m - sub_m[c], sub_m[c])
                        far_h = np.where(ring_below, T_h - sub_h[c], sub_h[c])
                        in_child = node[e2] == c[:, None]  # (k, 2): which endpoint lies on the child's side
                        far_atom = np.where(ring_below, np.where(in_child[:, 0], e2[:, 1], e2[:, 0]), np.where(in_child[:, 0], e2[:, 0], e2[:, 1]))
                        comp = lab[far_atom]
                        out_m.append(cm[comp] - far_m)
                        out_h.append(ch[comp] - far_h)
                        out_k.append(np.full(len(comp), 6 if het else 5, np.int64))
    if out_m:
        m, h, k = np.concatenate(out_m), np.concatenate(out_h), np.concatenate(out_k)
        ok = h >= MIN_HEAVY
        m32, kk = m[ok].astype(np.float32), k[ok]
        o = np.lexsort((kk, m32))
        m32, kk = m32[o], kk[o]
        first = np.r_[True, m32[1:] != m32[:-1]] if len(m32) else np.zeros(0, bool)
        extra, extra_kind = m32[first].astype(np.float64), kk[first].astype(np.int8)
    else:
        extra, extra_kind = np.zeros(0), np.zeros(0, np.int8)
    ring_sides = np.array(sides, np.float64).reshape(-1, 2)
    return Structure3(base, extra, extra_kind, ring_sides, np.array(side_het, bool), _can_pair(base, mol))


def _structure3_one(smiles):
    return structure3(smiles)


def _apply_settings(settings: dict) -> None:
    globals().update(settings)


def structures3(smiles_list, processes: int = 1, chunksize: int = 64) -> list:
    """structure3 of each SMILES, in order; a spawned process pool for many, its workers given this process's settings."""
    smiles_list = list(smiles_list)
    if processes <= 1 or len(smiles_list) < 200:
        return [structure3(s) for s in smiles_list]
    with get_context("spawn").Pool(processes, initializer=_apply_settings, initargs=(_settings(),)) as pool:
        return pool.map(_structure3_one, smiles_list, chunksize=chunksize)


class _Cleave:
    __slots__ = ("cleave",)

    def __init__(self, cleave):
        self.cleave = cleave


class _View:
    """A Structure-like view for frag2's matching functions: the fragment masses with their best kind (by KIND_WEIGHT3,
    ties to the lower kind) over KINDS_USED; `both` the acyclic and the ring cleavages, `ring` the ring cleavages, `rda`
    the RDA rule's ring cleavages; `parts` the view split into its RDA fragments (best kind 4) and the others."""
    __slots__ = ("frag", "frag_kind", "both", "ring", "rda", "parts")

    def __init__(self, frag, frag_kind, both, ring, rda=None):
        self.frag, self.frag_kind, self.both, self.ring, self.rda = frag, frag_kind, both, ring, rda
        self.parts = None

    def split(self):
        """(the view without its kind-4 fragments, the view of its kind-4 fragments only), cached."""
        if self.parts is None:
            four = self.frag_kind == 4
            self.parts = (_View(self.frag[~four], self.frag_kind[~four], None, None), _View(self.frag[four], self.frag_kind[four], None, None))
        return self.parts


def _settings_key(kinds) -> tuple:
    return tuple(kinds), tuple(sorted(KIND_WEIGHT3.items())), RING_COVER_IN_COVER


def fragment_view(s: Structure3, kinds=None) -> _View:
    """The union of frag2's fragments and frag3's over `kinds` (KINDS_USED by default), one entry per float32 mass with
    its best kind (highest KIND_WEIGHT3, then the lowest kind number), with the cleavage tables; cached on the structure
    for the current settings."""
    kinds = tuple(KINDS_USED if kinds is None else kinds)
    key = _settings_key(kinds)
    if s._view is not None and s._view[0] == key:
        return s._view[1]
    m = np.concatenate([s.base.frag, s.extra])
    k = np.concatenate([s.base.frag_kind.astype(np.int64), s.extra_kind.astype(np.int64)])
    keep = np.isin(k, kinds)
    m, k = m[keep].astype(np.float32), k[keep]
    w = np.array([0.0] + [KIND_WEIGHT3[i] for i in range(1, 7)])[k]
    o = np.lexsort((k, -w, m))
    m, k = m[o], k[o]
    first = np.r_[True, m[1:] != m[:-1]] if len(m) else np.zeros(0, bool)
    rs = s.ring_sides if 4 in kinds else s.ring_sides[~s.ring_het]  # the RDA rule's ring cleavages with its fragments only
    both = np.vstack([s.base.cleave.reshape(-1, 2), rs]) if RING_COVER_IN_COVER else s.base.cleave.reshape(-1, 2)
    v = _View(m[first].astype(np.float64), k[first].astype(np.int8), _Cleave(both), _Cleave(rs),
              _Cleave(s.ring_sides[s.ring_het] if 4 in kinds else s.ring_sides[:0]))
    s._view = (key, v)
    return v


# ------------------------------------------------------------------------------------------------------------- spectra

def spectrum_of3(mz, it, precursor_mz, adduct) -> F2.Spectrum | None:
    """frag2.spectrum_of with (d)'s rules: for [M+NH4]+ under NH4_RULE "mh" the fragment region ends BELOW_PRECURSOR
    below [M+H]+ (the precursor minus NH3), NH4+ is an extra carrier under NH4_CARRIER; the [M+Na]+ and [M+K]+ carriers
    by NA_CARRIERS and K_CARRIERS. The reference ions of the losses stay frag2's."""
    if adduct == "[M+NH4]+" and NH4_RULE == "mh" and precursor_mz is not None and np.isfinite(precursor_mz):
        sp = F2.spectrum_of(mz, it, float(precursor_mz) - NH3, "[M+H]+")
        if sp is None:
            return None
        carriers = (PROTON, NH4) if NH4_CARRIER else (PROTON,)
        return F2.Spectrum(sp.mz, sp.w, sp.rel, carriers, np.array([float(precursor_mz), float(precursor_mz) - NH3]), sp.lo, sp.hi)
    sp = F2.spectrum_of(mz, it, precursor_mz, adduct)
    if sp is None:
        return None
    rule = {"[M+Na]+": (NA_CARRIERS, NA), "[M+K]+": (K_CARRIERS, K)}.get(adduct)
    carriers = sp.carriers
    if rule is not None:
        carriers = {"both": (PROTON, rule[1]), "metal": (rule[1],), "proton": (PROTON,)}[rule[0]]
    elif adduct == "[M+NH4]+" and NH4_CARRIER:
        carriers = (PROTON, NH4)
    return F2.Spectrum(sp.mz, sp.w, sp.rel, tuple(carriers), sp.refs, sp.lo, sp.hi)


def spectra_of3(rows) -> list:
    """(frag3's spectra, frag2's spectra) of a molecule's rows in row order: frag3's carry (d)'s rules and feed the
    fragment columns, frag2's feed the loss columns (so that (a) and (b) read frag2's observations)."""
    out3, out2 = [], []
    if rows is None or len(rows) == 0:
        return out3, out2
    for mz, it, p, a in zip(rows["ms2_mzs"], rows["ms2_normalized_intensities"], rows["precursor_mz"], rows["adduct"]):
        mz = mz if mz is not None else []
        it = it if it is not None else []
        s3 = spectrum_of3(mz, it, p, a)
        s2 = F2.spectrum_of(mz, it, p, a)
        if s3 is not None:
            out3.append(s3)
        if s2 is not None:
            out2.append(s2)
    return out3, out2


PAIR_MASS = np.array([v[0] for v in PAIR_LOSSES.values()])
PAIR_HOW = [v[1] for v in PAIR_LOSSES.values()]


def pair_strengths(sp: F2.Spectrum) -> np.ndarray:
    """(len(PAIR_LOSSES),): per pairwise loss the relative strength of the strongest lower peak of a pair that differs
    by it (0: none). "frag": two peaks of the spectrum; "ref": a reference ion and a peak; "any": either. Within
    frag2.LOSS_TOL_FACTOR tolerances of the upper member, as frag2's losses."""
    out = np.zeros(len(PAIR_LOSSES))
    mz, rel = sp.mz, sp.rel
    if len(mz) == 0:
        return out
    for i, (m, how) in enumerate(zip(PAIR_MASS, PAIR_HOW)):
        uppers = []
        if how in ("frag", "any"):
            uppers.append(mz)
        if how in ("ref", "any"):
            uppers.append(np.asarray(sp.refs, np.float64))
        up = np.concatenate(uppers)
        target = up - m
        j = np.searchsorted(mz, target)
        for jj in (np.clip(j - 1, 0, len(mz) - 1), np.clip(j, 0, len(mz) - 1)):
            hit = np.abs(mz[jj] - target) <= F2.LOSS_TOL_FACTOR * F2._tol(target)
            if hit.any():
                out[i] = max(out[i], float(rel[jj[hit]].max()))
    return out


# ------------------------------------------------------------------------------------------------------------ matching

def ion_table3(views: list, carrier: float):
    """frag2._ion_table for _View objects with kinds 1 to 6 (weights KIND_WEIGHT3)."""
    mz, cand, w, fid = [], [], [], []
    kw = np.array([0.0] + [KIND_WEIGHT3[i] for i in range(1, 7)])
    base = 0
    for i, s in enumerate(views):
        if s is None or len(s.frag) == 0:
            continue
        sw = kw[s.frag_kind]
        ids = base + np.arange(len(s.frag))
        for k in F2.SHIFTS:
            mz.append(s.frag + k * H_ATOM + carrier)
            cand.append(np.full(len(s.frag), i, np.int64))
            w.append(sw * F2.SHIFT_WEIGHT[abs(int(k))])
            fid.append(ids)
        base += len(s.frag)
    if not mz:
        return np.zeros(0), np.zeros(0, np.int64), np.zeros(0), np.zeros(0, np.int64)
    mz, cand, w, fid = np.concatenate(mz), np.concatenate(cand), np.concatenate(w), np.concatenate(fid)
    o = np.argsort(mz, kind="stable")
    return mz[o], cand[o], w[o], fid[o]


# ------------------------------------------------------------------------------------------------------------ features

LOSS_TABLE = "frag3_losses.json"  # beside this module: the shipped tables, fitted on all of tier 2 (rankers/frag3/losses.py)
LOSS_OVERRIDE = "frag3_losses"  # Context.extra key: the path of another table (the per-fold tables, build/rankers/frag3/)
_TABLES: dict = {}


def loss_tables(path=None) -> tuple[np.ndarray | None, np.ndarray | None]:
    """(frag2-loss ratios (len(frag2.LOSSES), 2, 2), pairwise ratios (len(PAIR_LOSSES), 2, 2)) of a frag3 loss table:
    predict/scorers/frag3_losses.json by default, or `path`; (None, None) when the default table does not exist yet."""
    import json
    from pathlib import Path
    p = Path(path) if path is not None else Path(__file__).resolve().parent / LOSS_TABLE
    if path is None and not p.exists():
        return None, None
    key = str(p.resolve())
    if key not in _TABLES:
        doc = json.loads(p.read_text())

        def arr(d, names):
            return np.array([[[d[nm][o]["cannot"], d[nm][o]["can"]] for o in ("not_observed", "observed")] for nm in names], np.float64)
        _TABLES[key] = (arr(doc["llr"], F2.LOSSES), arr(doc["pair_llr"], PAIR_LOSSES))
    return _TABLES[key]


def nb_score(llr: np.ndarray | None, obs: np.ndarray, can: np.ndarray) -> np.ndarray:
    """(n,): the summed log-likelihood ratios of `can` (n, n_losses) given `obs` (n_losses,), as frag2's loss_nb."""
    if llr is None:
        return np.full(len(can), np.nan)
    return llr[np.arange(llr.shape[0])[None, :], obs.astype(int)[None, :], can.astype(int)].sum(axis=1)


def observations(spectra2: list) -> tuple[np.ndarray, np.ndarray]:
    """(frag2's loss strengths, the pairwise loss strengths): per molecule the max over its frag2 spectra."""
    lo = np.zeros(len(F2.LOSSES))
    pa = np.zeros(len(PAIR_LOSSES))
    for sp in spectra2:
        lo = np.maximum(lo, F2.loss_strengths(sp))
        pa = np.maximum(pa, pair_strengths(sp))
    return lo, pa


def can_matrices(structs: list) -> tuple[np.ndarray, np.ndarray]:
    """((n, len(frag2.LOSSES)), (n, len(PAIR_LOSSES))) 0/1: what each candidate can lose (zeros for None)."""
    G = np.array([s.base.groups if s is not None else np.zeros(len(F2.GROUPS)) for s in structs], np.float64).reshape(len(structs), len(F2.GROUPS))
    can = (G[:, None, :] * F2.LOSS_GROUPS[None, :, :]).sum(axis=2) > 0
    P = np.array([s.can_pair if s is not None else np.zeros(len(PAIR_LOSSES)) for s in structs], np.float64).reshape(len(structs), len(PAIR_LOSSES))
    return can, P > 0


def molecule_features3(structs: list, spectra3: list, spectra2: list, tables=None) -> np.ndarray:
    """(len(structs), len(FRAG3_COLUMNS)) for one molecule's candidates (Structure3 or None), frag3's and frag2's
    usable spectra (spectra_of3) and the loss tables (loss_tables(); the shipped ones when None)."""
    n = len(structs)
    X = np.full((n, len(FRAG3_COLUMNS)), np.nan)
    if n == 0:
        return X
    col = {c: i for i, c in enumerate(FRAG3_COLUMNS)}
    valid = np.array([s is not None for s in structs])
    comps = [s.composition if s is not None else None for s in structs]
    codes = {c: i for i, c in enumerate(sorted({c for c in comps if c is not None}))}
    gid = np.array([codes[c] if c is not None else -1 - i for i, c in enumerate(comps)])
    llr1, llr2 = loss_tables() if tables is None else tables
    if valid.any() and spectra3:
        views = [fragment_view(s) if s is not None else None for s in structs]
        # the ion tables of the RDA fragments (best kind 4) and of the others: the max over the two is the max over all,
        # and the fragment counts add, so the columns over all fragments are those of one table
        carriers = {c for sp in spectra3 for c in sp.carriers}
        rest = [v.split()[0] if v is not None else None for v in views]
        rda = [v.split()[1] if v is not None else None for v in views]
        tabs = {c: (ion_table3(rest, c), ion_table3(rda, c)) for c in carriers}
        ct_all = F2._cleave_table([v.both if v is not None else None for v in views])
        ct_ring = F2._cleave_table([v.ring if v is not None else None for v in views])
        ct_rda = F2._cleave_table([v.rda if v is not None else None for v in views])
        per = {b: [] for b in ("explained", "weighted", "precision", "cover_w", "ring_cover", "rda_explained", "rda_precision", "rda_cover")}
        for sp in spectra3:
            E0, E4 = np.zeros((n, len(sp.mz))), np.zeros((n, len(sp.mz)))
            for c in sp.carriers:
                E0 = np.maximum(E0, F2.explain_matrix(tabs[c][0], n, sp))
                E4 = np.maximum(E4, F2.explain_matrix(tabs[c][1], n, sp))
            E = np.maximum(E0, E4)
            B = E > 0
            n_fr, n_hit, r_fr, r_hit = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
            for c in sp.carriers:
                _, a2, a3 = F2.ion_stats(tabs[c][0], n, sp)
                _, b2, b3 = F2.ion_stats(tabs[c][1], n, sp)
                n_fr, n_hit, r_fr, r_hit = n_fr + a2 + b2, n_hit + a3 + b3, r_fr + b2, r_hit + b3
            prec = np.where(n_fr > 0, n_hit / np.maximum(n_fr, 1), np.nan)
            cov_w = F2.coverage(ct_all, n, sp)[1]
            ring_w = F2.coverage(ct_ring, n, sp)[1]
            rda_new = ((E4 > 0) & ~(E0 > 0)) @ sp.w  # peaks only the candidate's RDA fragments explain
            rda_prec = np.where(r_fr > 0, r_hit / np.maximum(r_fr, 1), np.nan)
            rda_cov = F2.coverage(ct_rda, n, sp)[1]
            for b, v in zip(per, (B @ sp.w, E @ sp.w, prec, cov_w, ring_w, rda_new, rda_prec, rda_cov)):
                v = np.asarray(v, np.float64).copy()
                v[~valid] = np.nan
                per[b].append(v)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns stay NaN
            for b, vs in per.items():
                X[:, col[f"frag3_{b}"]] = np.nanmean(np.vstack(vs), axis=0)
    if valid.any() and spectra2:
        lo, pa = observations(spectra2)
        can, canp = can_matrices(structs)
        X[:, col["frag3_loss_nb"]] = nb_score(llr1, lo > 0, can)
        X[:, col["frag3_pair_nb"]] = nb_score(llr2, pa > 0, canp)
        if (pa > 0).any():
            X[:, col["frag3_pair_loss"]] = (canp * pa[None, :]).sum(axis=1) / pa.sum()
        for c in ("frag3_loss_nb", "frag3_pair_nb", "frag3_pair_loss"):
            X[~valid, col[c]] = np.nan
    gid_rel = np.where(valid, gid, -1 - np.arange(n))
    for f in RELATIVE3:
        rel = F2.group_relative(X[:, col[f"frag3_{f}"]], gid_rel)
        X[:, col[f"frag3_{f}_rank"]] = rel[:, 0]
        X[:, col[f"frag3_{f}_gap"]] = rel[:, 1]
    return X


# -------------------------------------------------------------------------------------------------------------- scorer

SETTING_NAMES = ("RING3_MAX_HEAVY", "RDA_HETERO", "DEPTH3", "KIND_WEIGHT3", "KINDS_USED", "RING_COVER_IN_COVER", "NH4_RULE", "NH4_CARRIER",
                 "NA_CARRIERS", "K_CARRIERS", "SIDE_TOL")
PARALLEL_MIN = 24  # the feature step runs in worker processes for at least this many molecules (and processes > 1)
_POOL: list = []  # [(processes, pool)]: one persistent pool per process, reused across score() calls


def _settings() -> dict:
    return {k: globals()[k] for k in SETTING_NAMES}


def _features_task(task):
    """One molecule's feature matrix in a worker: (settings, structures in the SMILES' sorted order, frag3's and frag2's
    spectra, the loss tables) -> molecule_features3."""
    settings, structs, s3, s2, tables = task
    globals().update(settings)
    return molecule_features3(structs, s3, s2, tables)


def _pool(processes: int):
    import atexit
    if _POOL and _POOL[0][0] != processes:
        _POOL.pop()[1].terminate()
    if not _POOL:
        pool = get_context("spawn").Pool(processes)
        atexit.register(pool.terminate)
        _POOL.append((processes, pool))
    return _POOL[0][1]


class Frag3Scorer(Scorer):
    """frag3's scorer; subclasses (predict/scorers/frag3a.py, frag3r.py) serve another selection of FRAG3_COLUMNS under
    their own name and prefix (`select`, `prefix`)."""
    name = "frag3"
    version = "1"
    prefix = "frag3_"

    def __init__(self):
        self.structs: dict = {}  # SMILES -> Structure3 or None
        self.timing = {"structures": 0, "structures_s": 0.0, "features_s": 0.0}

    @property
    def select(self) -> tuple:
        """The FRAG3_COLUMNS this scorer returns, in its column order."""
        return COLUMNS

    @property
    def columns(self):
        return tuple(self.prefix + c[len("frag3_"):] for c in self.select)

    def ensure(self, smiles_list, processes: int = 1, log=print) -> None:
        todo = list(dict.fromkeys(s for s in smiles_list if s not in self.structs))
        if not todo:
            return
        t = time.time()
        self.structs.update(zip(todo, structures3(todo, processes)))
        secs = time.time() - t
        self.timing["structures"] += len(todo)
        self.timing["structures_s"] += secs
        log(f"{self.name}: {len(todo):,} structures in {secs:.1f} s on {processes} processes")

    def score(self, molecules: list[MoleculeInput], ctx: Context) -> dict[str, np.ndarray]:
        """The features; `ctx.extra[LOSS_OVERRIDE]`, when given, is the path of the loss table to use instead of the
        shipped one (the benchmark's per-fold tables; serving never sets it)."""
        self.ensure([s for m in molecules for s in m.smiles], max(1, int(ctx.processes or 1)), ctx.log)
        tables = loss_tables((ctx.extra or {}).get(LOSS_OVERRIDE))
        idx = [FRAG3_COLUMNS.index(c) for c in self.select]
        processes = max(1, int(ctx.processes or 1))
        t = time.time()
        orders = [np.argsort(np.array(m.smiles, dtype=object).astype(str), kind="stable") for m in molecules]
        tasks = ((_settings(), [self.structs[m.smiles[i]] for i in o], *spectra_of3(m.rows), tables) for m, o in zip(molecules, orders))
        if processes > 1 and len(molecules) >= PARALLEL_MIN:  # the same computation per molecule, in worker processes
            mats = _pool(processes).imap(_features_task, tasks, chunksize=4)
        else:
            mats = (molecule_features3(st, s3, s2, tb) for _, st, s3, s2, tb in tasks)
        out = {}
        for m, o, X in zip(molecules, orders, mats):
            X = X[:, idx]
            res = np.empty_like(X)
            res[o] = X
            out[m.molecule_id] = res
        self.timing["features_s"] += time.time() - t
        return out


SCORER = Frag3Scorer()
