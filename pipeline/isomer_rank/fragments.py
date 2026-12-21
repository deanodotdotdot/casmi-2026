"""Bond-cut fragments of a candidate structure and their match to a spectrum's peaks: the archive's frag2 machinery
(legacy-pipeline/predict/scorers/frag2.py, with the pieces of legacy-pipeline/predict/fragments.py it used), ported
without its features so that the isomer stage can build its own score from the explain matrix and the loss
observations. Every constant and rule is the archive's; pipeline/tests/test_fragments.py holds this module to the
archive's functions value for value. The archive's design notes and readings: legacy-pipeline/results/rankers/frag2/.

Per candidate structure (`structure`, `structures`; RDKit and numpy only):
  bonds        a bond is cuttable when it is a single bond (RDKit bond type SINGLE) and not aromatic. Acyclic cuttable
               bonds are cut alone and in pairs; ring bonds only in pairs of cuttable bonds of the same ring of RDKit's
               smallest set of smallest rings. A structure with more than PAIR_MAX_HEAVY (60) heavy atoms gets the
               single acyclic cuts only (no pairs, so no ring openings either).
  fragments    the connected components after the cuts, tagged with how they were made: one acyclic cut (kind 1), two
               cuts in one ring (kind 2), two acyclic cuts (kind 3). A component below MIN_HEAVY (2) heavy atoms is
               dropped. A ring pair that does not disconnect the graph adds nothing. The intact structure is left out
               (its ion is the precursor, whose region is dropped from the spectra), and so is each component of a
               multi-component SMILES taken whole (but see the salts below). A fragment's neutral mass is the sum of
               its atoms' monoisotopic masses (the most common isotope, or the one the SMILES names) plus their
               hydrogens (RDKit's total H count) times H_ATOM; formal charges are ignored. The masses are rounded to
               float32 and kept unique and sorted (as float64); a mass made several ways keeps its best kind (the
               lowest number).
  cleavages    every single acyclic cut as its two side masses, (n, 2), unrounded; NaN for a side below MIN_HEAVY heavy
               atoms (it cannot be seen).
  groups       the counts of the functional groups behind the diagnostic losses (GROUPS, aligned with
               Structure.groups): the SMARTS matches (RDKit's GetSubstructMatches, unique matches), then the glycosidic
               residues. A residue is a 5- or 6-ring of sp3 carbons and one oxygen whose anomeric carbon (a ring carbon
               bonded to the ring oxygen) carries, by a single bond, an exocyclic O or N that is bonded to another heavy
               atom. The bond is cut alone; the side holding the ring, minus one hydrogen, is the residue, named when
               within 0.005 Da of a SUGAR_RESIDUES mass (hexose, deoxyhexose, pentose, uronic acid).
  composition  the heavy-atom composition, e.g. "C15N1O4" (elements sorted by symbol).

Per spectrum (`spectrum_of`; peaks already cleaned by the pipeline's spectra step, never cleaned again here): only a
singly charged ion of one molecule (the adduct's charge +-1 and one M in clean.adducts.ADDUCTS) with a finite
precursor m/z is used. Non-finite and non-positive points are dropped; the peaks are sorted by m/z (stable); `lo` is
the lowest m/z left; the peaks below FLOOR (1 %) of the base peak and those above `hi` = precursor - BELOW_PRECURSOR
(1.5) are dropped; when more than MAX_PEAKS (40) remain, the 40 strongest are kept (ties by m/z order). `w` is
sqrt(intensity) normalised to sum 1 (the cosine's weighting), `rel` is sqrt(intensity) over its maximum. None when
nothing is left or the adduct is not usable.
  carriers     the charge carrier of the fragment ions: a proton for a positive spectrum (PROTON), plus Na+ (NA) for
               [M+Na]+ or K+ (K) for [M+K]+ (the metal kept on the fragment); minus a proton (-PROTON) for a negative
               one, whatever its adduct.
  refs         the reference ions of the losses: the precursor, plus the protonated molecule (precursor - NH3) for
               [M+NH4]+, and the deprotonated molecule for [M+CH2O2-H]- (precursor - HCOOH) and [M+Cl]- (precursor -
               HCl).

Matching:
  ions         each fragment plus a hydrogen shift k in SHIFTS (-1, 0, 1) times H_ATOM plus a carrier:
               m/z = (mass + k * H_ATOM) + carrier.
  explained    a peak is explained by a candidate when one of its ions is within tolerance(peak m/z) =
               max(TOL_DA, TOL_PPM * 1e-6 * m/z) (5 mDa, or 10 ppm above 500 m/z), both ends included. The weight of
               the explanation is the best, over the ions within the window and over the spectrum's carriers, of
               KIND_WEIGHT[kind] * SHIFT_WEIGHT[|k|]: 1 for one acyclic cut or a ring opening, 0.5 for two acyclic
               cuts (every shift used weighs 1; SHIFT_WEIGHT[2] = 0.5 is the archive's and unused). 0 when unexplained.
  losses       a loss L (LOSSES: water, CO2, CO, a methyl radical, methanol, ammonia, ketene, formic acid, the four
               sugar residues, SO3, HPO3, trimethylamine) is observed in a spectrum with strength the largest `rel`
               of a peak within LOSS_TOL_FACTOR (2) tolerances, taken at the target, of a reference ion minus L; 0
               when none. A candidate can lose L when it has at least one of L's groups.

Public API (all arrays numpy):
  Structure                              .composition, .frag (float64, sorted unique float32 values), .frag_kind
                                         (int8: 1, 2, 3), .cleave ((n, 2) float64), .groups ((len(GROUPS),) int64)
  structure(smiles) -> Structure | None  None when RDKit cannot parse the SMILES (or it is empty or not a string)
  structures(smiles_list, processes=1, chunksize=64) -> list[Structure | None]
                                         in order; a spawned process pool when processes > 1 and there are at least
                                         200 SMILES
  Spectrum                               .mz, .w (the normalised peak weights, sum 1), .rel, .carriers (tuple), .refs,
                                         .lo, .hi
  spectrum_of(mz, intensity, precursor_mz, adduct) -> Spectrum | None
  tolerance(mz)                          the peak tolerance, elementwise
  explain(structs, spectrum, tables=None) -> (len(structs), n_peaks) float64
                                         the best explanation weight per candidate and peak (0 for None); `tables`,
                                         a dict {carrier: ion_table(structs, carrier)} for these same structs, is used
                                         and filled on demand so that a molecule's spectra share the ion tables
  ion_table(structs, carrier)            (ion m/z sorted, candidate index, weight, fragment id) for one carrier
  explain_matrix(table, n_cand, spectrum)  one carrier's part of `explain`
  ion_stats(table, n_cand, spectrum)     per candidate for one carrier: its ions in [lo, hi], its distinct fragments
                                         with an ion there, and those with such an ion matched by a peak (the
                                         archive's `precision` was n_hit / n_frag, each summed over the carriers)
  cleave_table(structs), coverage(ct, n_cand, spectrum)
                                         per candidate, the share of its observable single cleavages (a side's
                                         unshifted ion in [lo, hi] for some carrier) with a side's shifted ion matched,
                                         and the mean over them of the matched peak's `rel` (NaN without observable
                                         cleavages)
  loss_strengths(spectrum) -> (len(LOSSES),) float64
  can_lose(structs) -> (len(structs), len(LOSSES)) bool   False for None
  LOSS_NAMES                             the losses in order (the columns of both)

Archive behaviours kept as they are (pipeline/tests/test_fragments.py checks each):
  - the `carbonyl` SMARTS ends in [#6,#1], and a parsed molecule carries no explicit hydrogen, so an aldehyde is never
    a carbonyl: only a ketone can lose CO;
  - only a terminal sugar is a residue: an inner one's side also holds the sugars beyond it (rutin counts its
    rhamnose, not its glucose), and a ribose whose side holds a phosphate is none;
  - the protonated molecule in an [M+NH4]+ spectrum is the precursor minus NH3, so it counts as an observed NH3 loss;
    likewise the deprotonated molecule in an [M+CH2O2-H]- spectrum counts as an observed HCOOH loss;
  - in a multi-component SMILES (a salt), the components a ring opening leaves untouched count as kind-2 fragments.

Not ported (the new pipeline builds its own score): frag2's 22 feature columns (molecule_features, group_relative, the
votes, the llr and disc columns), the loss table frag2_losses.json and _loss_llr (fitted on legacy answers), the
loss_only structures, the Frag2Scorer harness and its caches.

Speed, measured on 12 November 2026 on the shared 32-CPU box at a load average of 29 to 31 (`uptime`), on real
candidates of Enveda natural products (build/evaluation_runs_sim67/enveda_natural_products/up_to_3_spectra/
formula_to_isomer/candidates.parquet): its first 2,000 rows (all of one molecule, which has 5,221; 63 fragments per
structure on average) and the first 12 rows of each of its 171 molecules (2,052; 52 fragments on average). The port
gave the archive's values on all 4,052 structures, and on the explain matrices, loss strengths and can-lose matrix of
the explain measurement.
  structures   1 process: 1.38 ms per structure (the first 2,000) and 1.12 ms (the 171 molecules); the archive's code
               took 1.30 and 1.19 ms on the same SMILES (the same code: the difference is noise). 4 processes: 0.59 and
               0.53 ms per structure of wall time, the spawned pool's start (0.46 s) included.
  explain      the 2,000 candidates against their molecule's 3 cleaned [M-H]- spectra (40, 25 and 9 peaks kept), 1
               process: 0.077 ms per candidate-spectrum pair when each call builds its ion table, 0.025 ms when the
               molecule's spectra share it (`tables`). The ion table is the cost (0.077 ms per candidate and carrier,
               a Python loop over the candidates); the matching itself is about 50 ns per pair. 4 processes at once,
               each on a quarter of the candidates with shared tables: 0.0075 ms per pair in aggregate (0.019 to 0.030
               ms per pair within each process, against 0.022 ms for one quarter alone).
"""
from __future__ import annotations

from collections import Counter
from multiprocessing import get_context

import numpy as np

from clean.adducts import ADDUCTS, CL, H2O, HCOOH, K, NA, NH4, PROTON

# from legacy-pipeline/predict/fragments.py
H_ATOM = 1.00782503207  # the 1H atom
MIN_HEAVY = 2
PAIR_MAX_HEAVY = 60
PAIR_MAX_HEAVY_V2 = 90  # opt-in rules_v2: cover >60-heavy-atom natural products (saponins, macrolides, glycosides)

# from legacy-pipeline/predict/scorers/frag2.py
TOL_DA, TOL_PPM = 0.005, 10.0
FLOOR, MAX_PEAKS, BELOW_PRECURSOR = 0.01, 40, 1.5
FLOOR_V2, MAX_PEAKS_V2 = 0.005, 80  # opt-in rules_v2: match GLACIER's 0.5% intensity floor and keep up to 80 peaks
SHIFTS = np.arange(-1, 2)
SHIFT_WEIGHT = {0: 1.0, 1: 1.0, 2: 0.5}
KIND_WEIGHT = {1: 1.0, 2: 1.0, 3: 0.5}
NH3 = NH4 - PROTON
LOSS_TOL_FACTOR = 2.0  # a loss is the difference of two measured masses (the precursor and a peak): twice the peak tolerance
HCL = CL + PROTON

# loss name -> (neutral mass, the groups (GROUPS keys) that can lose it)
LOSSES = {
    "H2O": (H2O, ("oh_aliphatic", "cooh")),
    "CO2": (43.989829, ("cooh",)),
    "CO": (27.994915, ("carbonyl",)),
    "CH3": (15.023475, ("ome_aromatic", "n_methyl")),
    "CH4O": (32.026215, ("methoxy",)),
    "NH3": (17.026549, ("nh2",)),
    "C2H2O": (42.010565, ("acetyl",)),
    "HCOOH": (HCOOH, ("cooh",)),
    "hexose": (162.052824, ("hexose",)),
    "deoxyhexose": (146.057909, ("deoxyhexose",)),
    "pentose": (132.042259, ("pentose",)),
    "uronic": (176.032088, ("uronic",)),
    "SO3": (79.956815, ("sulfate",)),
    "HPO3": (79.966331, ("phosphate",)),
    "C3H9N": (59.073499, ("trimethylammonium",)),
}
LOSS_NAMES = tuple(LOSSES)
SMARTS = {
    "oh_aliphatic": "[OX2H][CX4]",
    "cooh": "[CX3](=O)[OX2H1,OX1-]",
    "carbonyl": "[#6][#6X3](=O)[#6,#1]",
    "ome_aromatic": "[CH3][OX2]c",
    "n_methyl": "[CH3][NX3,NX4+]",
    "methoxy": "[CH3][OX2][#6]",
    "nh2": "[NX3;H2]",
    "acetyl": "[CH3][CX3](=O)[OX2,NX3]",
    "sulfate": "[SX4](=O)(=O)([OX2,OX1-])[OX2,OX1-]",
    "phosphate": "[PX4](=O)([OX2,OX1-])([OX2,OX1-])[OX2,OX1-]",
    "trimethylammonium": "[NX4+](C)(C)(C)",
}
SMARTS_V2 = {
    **SMARTS,
    # Fix legacy aldehyde miss (implicit H never matched [#1] in RDKit): match ketones AND aldehydes without matching acids/esters/amides
    "carbonyl": "[$([#6X3](=O)([#6])[#6]),$([#6X3;H1](=O)[#6])]",
}
SUGAR_RESIDUES = {"hexose": 162.052824, "deoxyhexose": 146.057909, "pentose": 132.042259, "uronic": 176.032088}
GROUPS = tuple(SMARTS) + tuple(SUGAR_RESIDUES)
LOSS_GROUPS = np.array([[g in groups for g in GROUPS] for _, groups in LOSSES.values()], np.float64)  # (n_losses, n_groups)

_PT = None
_PATTERNS = None
_PATTERNS_V2 = None


# ----------------------------------------------------------------------------------------------------------- structures

def _atom_mass(atom) -> float:
    """An atom's monoisotopic mass (the isotope the SMILES names, else the most common) plus its hydrogens."""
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


def _patterns(rules_v2: bool = False) -> dict:
    global _PATTERNS, _PATTERNS_V2
    if rules_v2:
        if _PATTERNS_V2 is None:
            from rdkit import Chem
            _PATTERNS_V2 = {k: Chem.MolFromSmarts(v) for k, v in SMARTS_V2.items()}
        return _PATTERNS_V2
    if _PATTERNS is None:
        from rdkit import Chem
        _PATTERNS = {k: Chem.MolFromSmarts(v) for k, v in SMARTS.items()}
    return _PATTERNS


def _sugars(mol, rules_v2: bool = False) -> dict:
    """The glycosidic residues of the module docstring, counted per SUGAR_RESIDUES name.
    With `rules_v2=True`, also detects inner glycosidic residues (e.g. glucose in rutin) by cutting ONLY
    (a) this ring's anomeric C1-O/N bond and (b) non-anomeric O-C1' glycosidic bonds attached to the anomeric
    carbon of ANOTHER saturated sugar ring (never O-methyl or O-acyl substituents)."""
    out = {k: 0 for k in SUGAR_RESIDUES}
    seen = set()
    edges = None
    sugar_rings: list[tuple[tuple[int, ...], set[int], int]] = []
    sugar_anomer_idxs: set[int] = set()
    for ring in mol.GetRingInfo().AtomRings():
        if len(ring) not in (5, 6):
            continue
        atoms = [mol.GetAtomWithIdx(i) for i in ring]
        ox = [a for a in atoms if a.GetAtomicNum() == 8]
        if len(ox) != 1 or any(a.GetAtomicNum() not in (6, 8) or a.GetIsAromatic() for a in atoms):
            continue
        if any(a.GetAtomicNum() == 6 and a.GetHybridization().name != "SP3" for a in atoms):
            continue
        rset = set(ring)
        ox_idx = ox[0].GetIdx()
        sugar_rings.append((ring, rset, ox_idx))
        for nb in ox[0].GetNeighbors():
            if nb.GetIdx() in rset and nb.GetAtomicNum() == 6:
                # True anomeric carbon: ring carbon adjacent to ring O with an exocyclic single O/N bond
                if any(
                    b.GetOtherAtom(nb).GetIdx() not in rset
                    and b.GetOtherAtom(nb).GetAtomicNum() in (7, 8)
                    and b.GetBondTypeAsDouble() == 1.0
                    for b in nb.GetBonds()
                ):
                    sugar_anomer_idxs.add(nb.GetIdx())

    for ring, rset, ox_idx in sugar_rings:
        ox_atom = mol.GetAtomWithIdx(ox_idx)
        matched_ring = False
        has_anomeric = False
        for anomer in ox_atom.GetNeighbors():
            if anomer.GetIdx() not in rset:
                continue
            for b in anomer.GetBonds():
                x = b.GetOtherAtom(anomer)
                if x.GetIdx() in rset or x.GetAtomicNum() not in (7, 8) or b.GetBondTypeAsDouble() != 1.0:
                    continue
                if not any(y.GetIdx() != anomer.GetIdx() and y.GetAtomicNum() > 1 for y in x.GetNeighbors()):
                    continue
                has_anomeric = True
                if (anomer.GetIdx(), x.GetIdx()) in seen:
                    continue
                seen.add((anomer.GetIdx(), x.GetIdx()))
                if edges is None:
                    edges = [(bb.GetBeginAtomIdx(), bb.GetEndAtomIdx()) for bb in mol.GetBonds()]
                comp = _components(mol.GetNumAtoms(), edges, {b.GetIdx()})
                side = [i for i in range(mol.GetNumAtoms()) if comp[i] == comp[anomer.GetIdx()]]
                m = sum(_atom_mass(mol.GetAtomWithIdx(i)) for i in side) - H_ATOM
                for name, ref in SUGAR_RESIDUES.items():
                    if abs(m - ref) < 0.005:
                        out[name] += 1
                        matched_ring = True
        if rules_v2 and has_anomeric and not matched_ring:
            if edges is None:
                edges = [(bb.GetBeginAtomIdx(), bb.GetEndAtomIdx()) for bb in mol.GetBonds()]
            other_anomers = sugar_anomer_idxs - rset
            cut_bonds = set()
            for idx_a in ring:
                atom = mol.GetAtomWithIdx(idx_a)
                is_anomer_c = any(nb.GetIdx() == ox_idx for nb in atom.GetNeighbors())
                for b in atom.GetBonds():
                    x = b.GetOtherAtom(atom)
                    if x.GetIdx() in rset or b.GetBondTypeAsDouble() != 1.0:
                        continue
                    if x.GetAtomicNum() in (7, 8) and any(y.GetIdx() != idx_a and y.GetAtomicNum() > 1 for y in x.GetNeighbors()):
                        if is_anomer_c:
                            cut_bonds.add(b.GetIdx())
                        else:
                            for b2 in x.GetBonds():
                                z = b2.GetOtherAtom(x)
                                if b2.GetIdx() != b.GetIdx() and b2.GetBondTypeAsDouble() == 1.0 and z.GetIdx() in other_anomers:
                                    cut_bonds.add(b2.GetIdx())
                    elif x.GetAtomicNum() == 6:
                        # Handle C6-O-glycosyl linkages on C5 (e.g., rutin's glucose C6-O-C1'-rhamnose)
                        for b2 in x.GetBonds():
                            y = b2.GetOtherAtom(x)
                            if y.GetIdx() == idx_a or b2.GetBondTypeAsDouble() != 1.0 or y.GetAtomicNum() != 8:
                                continue
                            for b3 in y.GetBonds():
                                z = b3.GetOtherAtom(y)
                                if z.GetIdx() != x.GetIdx() and b3.GetBondTypeAsDouble() == 1.0 and z.GetIdx() in other_anomers:
                                    cut_bonds.add(b3.GetIdx())
            if len(cut_bonds) >= 2:
                comp = _components(mol.GetNumAtoms(), edges, cut_bonds)
                side = [i for i in range(mol.GetNumAtoms()) if comp[i] == comp[ox_idx]]
                anomer_idxs = {nb.GetIdx() for nb in ox_atom.GetNeighbors() if nb.GetIdx() in rset}
                n_anomer_cut = sum(
                    1 for e_i in cut_bonds
                    if edges[e_i][0] in anomer_idxs or edges[e_i][1] in anomer_idxs
                )
                n_other_cut = len(cut_bonds) - n_anomer_cut
                m = sum(_atom_mass(mol.GetAtomWithIdx(i)) for i in side) + (n_other_cut - n_anomer_cut) * H_ATOM
                for name, ref in SUGAR_RESIDUES.items():
                    if abs(m - ref) < 0.005:
                        out[name] += 1
                        break
    return out


def _functional_groups(mol, rules_v2: bool = False) -> np.ndarray:
    pats = _patterns(rules_v2=rules_v2)
    groups = [len(mol.GetSubstructMatches(pats[g])) for g in SMARTS]
    sug = _sugars(mol, rules_v2=rules_v2)
    groups += [sug[g] for g in SUGAR_RESIDUES]
    return np.asarray(groups, np.int64)


class Structure:
    """One candidate's heavy-atom composition, fragments (sorted unique masses with their best kind), single cleavages
    ((n, 2) side masses, NaN for a side below MIN_HEAVY heavy atoms) and group counts (aligned with GROUPS)."""
    __slots__ = ("composition", "frag", "frag_kind", "cleave", "groups", "frag_o")

    def __init__(self, composition, frag, frag_kind, cleave, groups, frag_o=None):
        self.composition, self.frag, self.frag_kind, self.cleave, self.groups = composition, frag, frag_kind, cleave, groups
        self.frag_o = frag_o  # each fragment's count of oxygen atoms (int8, aligned with frag; None: not counted), for the water rule (ion_table)


def structure(smiles: str, rules_v2: bool = False) -> Structure | None:
    """The Structure of one SMILES by the rules of the module docstring; None when RDKit cannot parse it.
    With `rules_v2=True`, uses `PAIR_MAX_HEAVY_V2` (90), fixed aldehyde+ketone carbonyl SMARTS, and inner-sugar detection."""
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
    oxy = np.array([a.GetAtomicNum() == 8 for a in atoms], np.int64)  # for the water rule: the oxygens each fragment holds
    edges, bridge, ring_cut = [], [], set()
    for b in mol.GetBonds():
        e = len(edges)
        edges.append((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        cuttable = b.GetBondType() == Chem.BondType.SINGLE and not b.GetIsAromatic()
        if cuttable and not b.IsInRing():
            bridge.append(e)
        elif cuttable:
            ring_cut.add(e)
    out_m, out_h, out_k, out_o = [], [], [], []

    def add(m, h, kind: int, o) -> None:
        m = np.atleast_1d(np.asarray(m, np.float64))
        out_m.append(m)
        out_h.append(np.atleast_1d(np.asarray(h, np.int64)))
        out_k.append(np.full(len(m), kind, np.int64))
        out_o.append(np.atleast_1d(np.asarray(o, np.int64)))

    comp0 = np.array(_components(n, edges, set()))
    inv0 = np.unique(comp0, return_inverse=True)[1]
    pair_cap = PAIR_MAX_HEAVY_V2 if rules_v2 else PAIR_MAX_HEAVY
    pairs = int(heavy.sum()) <= pair_cap
    cleave = np.zeros((0, 2))
    if bridge:
        # contract every bond but the cuttable acyclic ones: those are bridges, so the contracted graph is a forest
        # whose edges are exactly them
        node = np.unique(_components(n, edges, set(bridge)), return_inverse=True)[1]
        n_node = int(node.max()) + 1
        node_m = np.bincount(node, weights=mass, minlength=n_node)
        node_h = np.bincount(node, weights=heavy, minlength=n_node).astype(np.int64)
        node_o = np.bincount(node, weights=oxy, minlength=n_node).astype(np.int64)
        adj = [[] for _ in range(n_node)]
        for j, e in enumerate(bridge):
            a, b = node[edges[e][0]], node[edges[e][1]]
            adj[a].append((b, j))
            adj[b].append((a, j))
        child = np.zeros(len(bridge), np.int64)  # the bridge's endpoint farther from the root
        tree = np.full(n_node, -1, np.int64)
        tin, tout = np.zeros(n_node, np.int64), np.zeros(n_node, np.int64)
        sub_m, sub_h, sub_o = node_m.copy(), node_h.copy(), node_o.copy()
        clock = 0
        for root in range(n_node):
            if tree[root] >= 0:
                continue
            tree[root] = root
            stack, order = [(root, -1, 0)], []
            while stack:  # iterative depth-first search: tin on entry, tout after the subtree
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
                        sub_o[v] += sub_o[w]
        tot_m = np.bincount(tree, weights=node_m, minlength=n_node)
        tot_h = np.bincount(tree, weights=node_h, minlength=n_node).astype(np.int64)
        tot_o = np.bincount(tree, weights=node_o, minlength=n_node).astype(np.int64)
        c = child
        T_m, T_h, T_o = tot_m[tree[c]], tot_h[tree[c]], tot_o[tree[c]]
        add(sub_m[c], sub_h[c], 1, sub_o[c])  # single cuts: the child's side and the rest of its tree
        add(T_m - sub_m[c], T_h - sub_h[c], 1, T_o - sub_o[c])
        a_m, b_m = sub_m[c].copy(), (T_m - sub_m[c]).copy()
        a_m[sub_h[c] < MIN_HEAVY] = np.nan
        b_m[(T_h - sub_h[c]) < MIN_HEAVY] = np.nan
        cleave = np.column_stack([a_m, b_m])
        if pairs and len(bridge) > 1:
            i, j = np.triu_indices(len(bridge), 1)
            ci, cj = c[i], c[j]
            same = tree[ci] == tree[cj]
            i, j, ci, cj = i[same], j[same], ci[same], cj[same]
            T_m, T_h, T_o = tot_m[tree[ci]], tot_h[tree[ci]], tot_o[tree[ci]]
            j_under_i = (tin[ci] <= tin[cj]) & (tin[cj] < tout[ci])
            i_under_j = (tin[cj] <= tin[ci]) & (tin[ci] < tout[cj])
            nested = j_under_i | i_under_j
            inner = np.where(j_under_i, cj, ci)  # the deeper child of a nested pair
            outer = np.where(j_under_i, ci, cj)
            # nested: the inner subtree, the outer subtree without it, the rest of the tree
            add(np.where(nested, sub_m[inner], sub_m[ci]), np.where(nested, sub_h[inner], sub_h[ci]), 3, np.where(nested, sub_o[inner], sub_o[ci]))
            add(np.where(nested, sub_m[outer] - sub_m[inner], sub_m[cj]), np.where(nested, sub_h[outer] - sub_h[inner], sub_h[cj]), 3,
                np.where(nested, sub_o[outer] - sub_o[inner], sub_o[cj]))
            add(np.where(nested, T_m - sub_m[outer], T_m - sub_m[ci] - sub_m[cj]), np.where(nested, T_h - sub_h[outer], T_h - sub_h[ci] - sub_h[cj]), 3,
                np.where(nested, T_o - sub_o[outer], T_o - sub_o[ci] - sub_o[cj]))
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
                    add(np.bincount(lab, weights=mass), np.bincount(lab, weights=heavy).astype(np.int64), 2, np.bincount(lab, weights=oxy).astype(np.int64))
    if out_m:
        m, h, k = np.concatenate(out_m), np.concatenate(out_h), np.concatenate(out_k)
        ok = h >= MIN_HEAVY
        m32, kk, oo = m[ok].astype(np.float32), k[ok], np.concatenate(out_o)[ok]
        o = np.lexsort((kk, m32))
        m32, kk, oo = m32[o], kk[o], oo[o]
        first = np.r_[True, m32[1:] != m32[:-1]] if len(m32) else np.zeros(0, bool)
        frag, frag_kind, frag_o = m32[first].astype(np.float64), kk[first].astype(np.int8), oo[first].astype(np.int8)
    else:
        frag, frag_kind, frag_o = np.zeros(0), np.zeros(0, np.int8), np.zeros(0, np.int8)
    return Structure(composition, frag, frag_kind, cleave, _functional_groups(mol, rules_v2=rules_v2), frag_o)


def _structure_one(smiles):
    return structure(smiles)


def _structure_one_v2(smiles):
    return structure(smiles, rules_v2=True)


def structures(smiles_list, processes: int = 1, chunksize: int = 64, rules_v2: bool = False) -> list:
    """structure() of each SMILES, in order; a spawned process pool when processes > 1 and there are 200 or more."""
    smiles_list = list(smiles_list)
    fn = _structure_one_v2 if rules_v2 else _structure_one
    if processes <= 1 or len(smiles_list) < 200:
        return [fn(s) for s in smiles_list]
    with get_context("spawn").Pool(processes) as pool:
        return pool.map(fn, smiles_list, chunksize=chunksize)


# -------------------------------------------------------------------------------------------------------------- spectra

class Spectrum:
    """One usable spectrum: peaks (mz ascending) with sqrt-intensity weights `w` normalised to sum 1 and relative
    strengths `rel` (sqrt of intensity over the base peak's), the `carriers` of its fragment ions, the reference ions
    `refs` of the losses, the lowest peak m/z `lo` and the top of the fragment region `hi`."""
    __slots__ = ("mz", "w", "rel", "carriers", "refs", "lo", "hi")

    def __init__(self, mz, w, rel, carriers, refs, lo, hi):
        self.mz, self.w, self.rel, self.carriers, self.refs, self.lo, self.hi = mz, w, rel, carriers, refs, lo, hi


def spectrum_of(mz, intensity, precursor_mz, adduct, rules_v2: bool = False) -> Spectrum | None:
    """One usable spectrum from a spectrum the pipeline's spectra step cleaned (not cleaned again here); None when the
    adduct is not a singly charged ion of one molecule, the precursor m/z is missing, or no peak is left.
    With `rules_v2=True`, uses `FLOOR_V2` (0.005) and `MAX_PEAKS_V2` (80)."""
    a = ADDUCTS.get(adduct) if isinstance(adduct, str) else None
    if a is None or abs(a[0]) != 1 or a[1] != 1 or precursor_mz is None or not np.isfinite(precursor_mz):
        return None
    mz, it = np.asarray(mz, np.float64), np.asarray(intensity, np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        return None
    o = np.argsort(mz, kind="stable")  # a cleaned spectrum is sorted already
    mz, it = mz[o], it[o]
    lo = float(mz.min())
    hi = float(precursor_mz) - BELOW_PRECURSOR
    fl = FLOOR_V2 if rules_v2 else FLOOR
    mp = MAX_PEAKS_V2 if rules_v2 else MAX_PEAKS
    keep = (it >= fl * it.max()) & (mz <= hi)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        return None
    if len(mz) > mp:
        top = np.sort(np.argsort(-it, kind="stable")[:mp])
        mz, it = mz[top], it[top]
    s = np.sqrt(it)
    rel = s / s.max()
    positive = a[0] > 0
    carriers = [PROTON] if positive else [-PROTON]
    if adduct == "[M+Na]+":
        carriers.append(NA)
    elif adduct == "[M+K]+":
        carriers.append(K)
    refs = [float(precursor_mz)]
    if adduct == "[M+NH4]+":
        refs.append(float(precursor_mz) - NH3)
    elif adduct == "[M+CH2O2-H]-":
        refs.append(float(precursor_mz) - HCOOH)
    elif adduct == "[M+Cl]-":
        refs.append(float(precursor_mz) - HCL)
    return Spectrum(mz, s / s.sum(), rel, tuple(carriers), np.asarray(refs), lo, hi)


def tolerance(mz):
    """The peak tolerance: max(TOL_DA, TOL_PPM * 1e-6 * m/z), elementwise."""
    return np.maximum(TOL_DA, TOL_PPM * 1e-6 * np.asarray(mz))


# ------------------------------------------------------------------------------------------------------------- matching

WATER_CARRIER = PROTON  # the water rule applies to protonated fragments only (what was read: [M+H]+ spectra)


def ion_table(structs: list, carrier: float, water: int = 0):
    """All candidates' fragment ions for one carrier: (m/z sorted, candidate index, weight, fragment id), the fragment
    ids numbering every candidate's fragments in candidate order.

    The water rule (`water` > 0, 20 November 2026; off by default, and then the table is what it was): for the proton
    carrier, a fragment that holds n or more oxygen atoms also gives the ions of the fragment less n waters, for n from 1
    to `water`, with the fragment's own weight and id. Steroids and terpenoids fragment mostly as pieces that have
    already lost water, which the cuts alone do not make."""
    mz, cand, w, fid = [], [], [], []
    kw = np.array([0.0, KIND_WEIGHT[1], KIND_WEIGHT[2], KIND_WEIGHT[3]])
    base = 0
    for i, s in enumerate(structs):
        if s is None or len(s.frag) == 0:
            continue
        sw = kw[s.frag_kind]
        ids = base + np.arange(len(s.frag))
        for k in SHIFTS:
            mz.append(s.frag + k * H_ATOM + carrier)
            cand.append(np.full(len(s.frag), i, np.int64))
            w.append(sw * SHIFT_WEIGHT[abs(int(k))])
            fid.append(ids)
        if water and carrier == WATER_CARRIER and getattr(s, "frag_o", None) is not None:
            for n_w in range(1, int(water) + 1):
                sel = s.frag_o >= n_w
                if not sel.any():
                    break
                for k in SHIFTS:
                    mz.append(s.frag[sel] - n_w * H2O + k * H_ATOM + carrier)
                    cand.append(np.full(int(sel.sum()), i, np.int64))
                    w.append(sw[sel] * SHIFT_WEIGHT[abs(int(k))])
                    fid.append(ids[sel])
        base += len(s.frag)
    if not mz:
        return np.zeros(0), np.zeros(0, np.int64), np.zeros(0), np.zeros(0, np.int64)
    mz, cand, w, fid = np.concatenate(mz), np.concatenate(cand), np.concatenate(w), np.concatenate(fid)
    o = np.argsort(mz, kind="stable")
    return mz[o], cand[o], w[o], fid[o]


def explain_matrix(table, n_cand: int, sp: Spectrum) -> np.ndarray:
    """(n_cand, n_peaks) for one carrier's ion table: the best ion weight explaining each peak per candidate (0:
    unexplained)."""
    ion_mz, ion_c, ion_w = table[:3]
    E = np.zeros((n_cand, len(sp.mz)))
    if len(ion_mz) == 0:
        return E
    tol = tolerance(sp.mz)
    lo = np.searchsorted(ion_mz, sp.mz - tol, "left")
    hi = np.searchsorted(ion_mz, sp.mz + tol, "right")
    cnt = hi - lo
    if cnt.sum() == 0:
        return E
    peak = np.repeat(np.arange(len(sp.mz)), cnt)
    idx = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi) if b > a])
    np.maximum.at(E, (ion_c[idx], peak), ion_w[idx])
    return E


def explain(structs: list, sp: Spectrum, tables: dict | None = None, water: int = 0) -> np.ndarray:
    """(len(structs), n_peaks): the best explanation weight per candidate and peak over the spectrum's carriers (0:
    unexplained or an unparsable candidate). `tables` ({carrier: ion_table(structs, carrier)} for these structs) is
    read and filled on demand, so that one molecule's spectra share the ion tables."""
    n = len(structs)
    E = np.zeros((n, len(sp.mz)))
    for c in sp.carriers:
        if tables is None:
            table = ion_table(structs, c, water)
        else:
            if c not in tables:
                tables[c] = ion_table(structs, c, water)
            table = tables[c]
        E = np.maximum(E, explain_matrix(table, n, sp))
    return E


def ion_stats(table, n_cand: int, sp: Spectrum) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per candidate for one carrier: the ions in the spectrum's fragment region [lowest peak, precursor region], the
    distinct fragments with an ion there, and those of them with an ion matched by a peak."""
    ion_mz, ion_c, _, fid = table
    n_ions, n_frag, n_hit = np.zeros(n_cand), np.zeros(n_cand), np.zeros(n_cand)
    if len(ion_mz) == 0:
        return n_ions, n_frag, n_hit
    a, b = np.searchsorted(ion_mz, sp.lo - 1e-9, "left"), np.searchsorted(ion_mz, sp.hi, "right")
    mz, c, f = ion_mz[a:b], ion_c[a:b], fid[a:b]
    n_ions = np.bincount(c, minlength=n_cand).astype(np.float64)
    j = np.searchsorted(sp.mz, mz)
    hit = np.zeros(len(mz), bool)
    for jj in (np.clip(j - 1, 0, len(sp.mz) - 1), np.clip(j, 0, len(sp.mz) - 1)):
        hit |= np.abs(sp.mz[jj] - mz) <= tolerance(sp.mz[jj])
    _, first = np.unique(f, return_index=True)
    n_frag = np.bincount(c[first], minlength=n_cand).astype(np.float64)
    hf = np.unique(f[hit], return_index=True)[1]
    n_hit = np.bincount(c[hit][hf], minlength=n_cand).astype(np.float64)
    return n_ions, n_frag, n_hit


def cleave_table(structs: list):
    """All candidates' cleavage sides with the hydrogen shifts: (relative ion masses, candidate index, cleavage id),
    plus the cleavage ids' candidate and their unshifted side masses (n_cleave, 2); None when no candidate has one."""
    rel, cand, cid, owner, sides = [], [], [], [], []
    base = 0
    for i, s in enumerate(structs):
        if s is None or len(s.cleave) == 0:
            continue
        n = len(s.cleave)
        ids = base + np.arange(n)
        for side in (0, 1):
            m = s.cleave[:, side]
            ok = ~np.isnan(m)
            for k in SHIFTS:
                rel.append(m[ok] + k * H_ATOM)
                cand.append(np.full(int(ok.sum()), i, np.int64))
                cid.append(ids[ok])
        owner.append(np.full(n, i, np.int64))
        sides.append(s.cleave)
        base += n
    if not owner:
        return None
    return np.concatenate(rel), np.concatenate(cand), np.concatenate(cid), np.concatenate(owner), np.vstack(sides)


def coverage(ct, n_cand: int, sp: Spectrum) -> tuple[np.ndarray, np.ndarray]:
    """(cover, cover_w) per candidate for one spectrum: the share of its observable cleavages (a side's unshifted ion
    in [lowest peak, precursor region]) with a side's ion matched by a peak, and the mean over them of the matched
    peak's relative strength. NaN for a candidate without observable cleavages."""
    cover, cover_w = np.full(n_cand, np.nan), np.full(n_cand, np.nan)
    if ct is None:
        return cover, cover_w
    rel, cand, cid, owner, sides = ct
    best = np.zeros(len(owner))
    obs = np.zeros(len(owner), bool)
    for carrier in sp.carriers:
        ion0 = sides + carrier
        obs |= np.any((ion0 >= sp.lo - 1e-9) & (ion0 <= sp.hi), axis=1)
        ions = rel + carrier
        j = np.searchsorted(sp.mz, ions)
        for jj in (np.clip(j - 1, 0, len(sp.mz) - 1), np.clip(j, 0, len(sp.mz) - 1)):
            hit = np.abs(sp.mz[jj] - ions) <= tolerance(sp.mz[jj])
            if hit.any():
                np.maximum.at(best, cid[hit], sp.rel[jj[hit]])
    n_obs = np.bincount(owner[obs], minlength=n_cand)
    n_hit = np.bincount(owner[obs & (best > 0)], minlength=n_cand)
    s_w = np.bincount(owner[obs], weights=best[obs], minlength=n_cand)
    ok = n_obs > 0
    cover[ok] = n_hit[ok] / n_obs[ok]
    cover_w[ok] = s_w[ok] / n_obs[ok]
    return cover, cover_w


# --------------------------------------------------------------------------------------------------------------- losses

def loss_strengths(sp: Spectrum) -> np.ndarray:
    """(len(LOSSES),): the relative strength of the strongest peak at a reference ion minus each loss (0: none)."""
    out = np.zeros(len(LOSSES))
    for i, (m, _) in enumerate(LOSSES.values()):
        target = sp.refs - m
        j = np.searchsorted(sp.mz, target)
        for jj in (np.clip(j - 1, 0, len(sp.mz) - 1), np.clip(j, 0, len(sp.mz) - 1)):
            hit = np.abs(sp.mz[jj] - target) <= LOSS_TOL_FACTOR * tolerance(target)
            if hit.any():
                out[i] = max(out[i], float(sp.rel[jj[hit]].max()))
    return out


def can_lose(structs: list) -> np.ndarray:
    """(len(structs), len(LOSSES)) bool: the candidate has at least one of the loss's groups (False for None)."""
    G = np.array([s.groups if s is not None else np.zeros(len(GROUPS)) for s in structs], np.float64)
    G = G.reshape(len(structs), len(GROUPS))
    return (G[:, None, :] * LOSS_GROUPS[None, :, :]).sum(axis=2) > 0
