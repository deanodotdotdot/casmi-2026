"""frag2: in-house fragment evidence that separates a candidate from its same-formula rivals (rankers/README.md; the
choices and their single-feature readings are in results/rankers/frag2/README.md).

S5's near misses are mostly a same-formula isomer put first (87 % of them on tier 1's would-be A+B class 2), where the
contrastive score prefers the wrong isomer. predict/fragments.py's check (the explained intensity share, one of S5's
features) scores every isomer of a formula alike when their bond-cut fragments overlap, which they mostly do. The
features here compare each candidate with the other candidates of its heavy-atom composition among the molecule's
100 (its formula group, the isomers the precursor mass cannot separate).

Per candidate structure (`structure`; RDKit and numpy only):
  fragments    predict/fragments.py's enumeration (the same cuttable bonds, pair rules, MIN_HEAVY and PAIR_MAX_HEAVY),
               each fragment tagged with how it was made: one acyclic cut (kind 1), two cuts in one ring (kind 2), two
               acyclic cuts (kind 3). The intact structure is left out: its ion is at the precursor, whose region is
               dropped from the spectra. A mass made several ways keeps its best kind.
  cleavages    every single acyclic cut as its two sides (a side below MIN_HEAVY heavy atoms cannot be seen).
  groups       the counts of the functional groups behind the diagnostic neutral losses (LOSSES), by SMARTS, and the
               glycosidic residues (a sugar ring whose anomeric carbon carries an exocyclic O or N): hexose, deoxyhexose,
               pentose, uronic acid.
Per spectrum (`spectra_of`; a row in test.parquet's schema, already cleaned by the pipeline: the contract forbids a
second cleaning, which would change some spectra): the peaks below FLOOR of the base peak and those above precursor - BELOW_PRECURSOR dropped, the MAX_PEAKS strongest kept,
weighted by sqrt(intensity) (the cosine's weighting). A spectrum whose adduct is not a singly charged ion of one
molecule, or with no peak left, is not used.
Ions: each fragment plus a hydrogen shift k in SHIFTS (-1..1, each weighted SHIFT_WEIGHT[|k|] = 1) plus the charge
carrier: a proton for a positive spectrum (and Na+ or K+ kept on the fragment for [M+Na]+ and [M+K]+), minus a proton
for a negative one. A peak is explained by a candidate when one of its ions is within max(TOL_DA, TOL_PPM * m/z)
(5 mDa or 10 ppm); its weight is the best over those ions of KIND_WEIGHT[kind] * SHIFT_WEIGHT[|k|] (one acyclic cut or
one ring opening 1, two acyclic cuts 0.5). The constants were chosen on tier 2 (rankers/frag2/explore.py).

Per molecule, spectrum s with peaks p and normalised weights w_p (sum 1), candidate c of group G (|G| members among
the 100), averaged over the molecule's usable spectra (SPECTRUM_LEVEL):
  explained  sum_p w_p [c explains p] (the plain share)
  weighted   sum_p w_p weight_c(p)
  disc       sum_p w_p [c explains p] idf_p / log|G| with idf_p = log(|G| / n_p), n_p the members of G that explain p:
             a peak every isomer explains carries nothing, a peak only c explains carries the most (NaN for |G| = 1)
  cover      the share of c's observable cleavages (a side's unshifted ion between the spectrum's lowest peak and the
             precursor region) with a side's ion matched; cover_w weights each by its peak's relative strength (sqrt of
             the intensity over the base peak's)
  precision  the share of c's distinct fragments with an ion in that region that match a peak
  llr        sum_p w_p log of the likelihood ratio of "c is the structure" against "c's ions fall at random": an
             explained peak counts log(LLR_PI / q_c), an unexplained one log((1 - LLR_PI) / (1 - q_c)), q_c the share of
             the region c's ion windows cover (a candidate with many fragments explains more by chance)
  votes      whether c's disc (its explained share in a singleton group) is the group's best (ties count for all)
The diagnostic losses (LOSSES: water, CO2, CO, a methyl radical, methanol, ammonia, ketene, formic acid, the four
sugar residues, SO3, HPO3, trimethylamine): a loss L is observed in a spectrum with strength the largest relative
strength of a peak within LOSS_TOL_FACTOR tolerances of (reference ion - L), the reference ions being the precursor
and, for [M+NH4]+, [M+CH2O2-H]- and [M+Cl]-, the protonated or deprotonated molecule; per molecule the max over
spectra. A candidate can lose L when it has one of L's groups. Per molecule and candidate:
  loss       the share of the observed losses' strength that the candidate can account for (NaN when none observed)
  loss_nb    a naive-Bayes score: the sum over the losses of the log-likelihood ratio, answer against same-formula
             rival, of the candidate's "can lose" given whether the loss is observed (predict/scorers/frag2_losses.json,
             fitted on tier 2 class 2 by rankers/frag2/losses.py)
  n_frag     log1p of the mean number of distinct fragments with an ion in the spectra's fragment regions
  group_n    the size of the candidate's formula group among the 100
Group-relative columns (RELATIVE): rank (1 + the members strictly above) and gap (the value minus the best other
member; NaN for a singleton group). The values depend on the candidate set, never on the order of the keys (the
scorer computes each molecule in the SMILES' sorted order); NaN where a value does not exist (no usable spectrum, an
unparsable SMILES).
"""
from __future__ import annotations

import time
from collections import OrderedDict
from multiprocessing import get_context

import numpy as np

from clean.adducts import ADDUCTS, CL, H2O, HCOOH, K, NA, NH4, PROTON
from predict.fragments import H_ATOM, MIN_HEAVY, PAIR_MAX_HEAVY, _atom_mass, _components
from predict.scorers import Context, MoleculeInput, Scorer

TOL_DA, TOL_PPM = 0.005, 10.0
FLOOR, MAX_PEAKS, BELOW_PRECURSOR = 0.01, 40, 1.5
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
GROUPS = tuple(SMARTS) + ("hexose", "deoxyhexose", "pentose", "uronic")
SUGAR_RESIDUES = {"hexose": 162.052824, "deoxyhexose": 146.057909, "pentose": 132.042259, "uronic": 176.032088}

SPECTRUM_LEVEL = ("explained", "weighted", "disc", "cover", "cover_w", "precision", "llr", "votes")  # per spectrum, then averaged
BASE = SPECTRUM_LEVEL + ("loss", "loss_nb", "n_frag", "group_n")
RELATIVE = ("weighted", "precision", "cover_w", "llr", "loss_nb")
COLUMNS = tuple(f"frag2_{b}" for b in BASE) + tuple(f"frag2_{f}_{r}" for f in RELATIVE for r in ("rank", "gap"))
LLR_PI = 0.6  # the chance that a peak is explained by the true structure, in the per-peak likelihood ratio

_PATTERNS = None


def _patterns():
    global _PATTERNS
    if _PATTERNS is None:
        from rdkit import Chem
        _PATTERNS = {k: Chem.MolFromSmarts(v) for k, v in SMARTS.items()}
    return _PATTERNS


class Structure:
    """One candidate's fragments (sorted unique masses with their best kind: the lowest of 1, 2, 3), cleavages (n, 2) side masses
    (NaN for a side below MIN_HEAVY heavy atoms), group counts (aligned with GROUPS) and heavy-atom composition."""
    __slots__ = ("composition", "frag", "frag_kind", "cleave", "groups")

    def __init__(self, composition, frag, frag_kind, cleave, groups):
        self.composition, self.frag, self.frag_kind, self.cleave, self.groups = composition, frag, frag_kind, cleave, groups


def _sugars(mol) -> dict:
    """Glycosidic residues: a 5- or 6-ring of sp3 carbons and one oxygen whose anomeric carbon (a ring carbon bonded to
    the ring oxygen) carries an exocyclic O or N bonded to a heavy atom outside the ring. The residue is the side of that
    bond holding the ring (cut alone); its mass minus a hydrogen (the neutral loss) names it when within 0.005 Da of a
    SUGAR_RESIDUES mass."""
    out = {k: 0 for k in SUGAR_RESIDUES}
    ri = mol.GetRingInfo()
    seen = set()
    for ring in ri.AtomRings():
        if len(ring) not in (5, 6):
            continue
        atoms = [mol.GetAtomWithIdx(i) for i in ring]
        ox = [a for a in atoms if a.GetAtomicNum() == 8]
        if len(ox) != 1 or any(a.GetAtomicNum() not in (6, 8) or a.GetIsAromatic() for a in atoms):
            continue
        if any(a.GetAtomicNum() == 6 and a.GetHybridization().name != "SP3" for a in atoms):
            continue
        rset = set(ring)
        for anomer in ox[0].GetNeighbors():
            if anomer.GetIdx() not in rset:
                continue
            for b in anomer.GetBonds():
                x = b.GetOtherAtom(anomer)
                if x.GetIdx() in rset or x.GetAtomicNum() not in (7, 8) or b.GetBondTypeAsDouble() != 1.0:
                    continue
                if not any(y.GetIdx() != anomer.GetIdx() and y.GetAtomicNum() > 1 for y in x.GetNeighbors()):
                    continue
                if (anomer.GetIdx(), x.GetIdx()) in seen:
                    continue
                seen.add((anomer.GetIdx(), x.GetIdx()))
                edges = [(bb.GetBeginAtomIdx(), bb.GetEndAtomIdx()) for bb in mol.GetBonds()]
                comp = _components(mol.GetNumAtoms(), edges, {b.GetIdx()})
                side = [i for i in range(mol.GetNumAtoms()) if comp[i] == comp[anomer.GetIdx()]]
                m = sum(_atom_mass(mol.GetAtomWithIdx(i)) for i in side) - H_ATOM
                for name, ref in SUGAR_RESIDUES.items():
                    if abs(m - ref) < 0.005:
                        out[name] += 1
    return out


def _functional_groups(mol) -> np.ndarray:
    pats = _patterns()
    groups = [len(mol.GetSubstructMatches(pats[g])) for g in SMARTS]
    sug = _sugars(mol)
    groups += [sug[g] for g in ("hexose", "deoxyhexose", "pentose", "uronic")]
    return np.asarray(groups, np.int64)


def structure(smiles: str, *, loss_only: bool = False) -> Structure | None:
    """The Structure of one SMILES (None when RDKit cannot parse it); the enumeration of predict.fragments.fragment_masses
    with each fragment's kind kept. loss_only skips enumeration and returns just composition and groups, with empty
    fragment/cleavage arrays; those objects are kept in a separate cache and used only by loss_features."""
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
    if loss_only:
        return Structure(composition, np.zeros(0), np.zeros(0, np.int8), np.zeros((0, 2)), _functional_groups(mol))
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
    out_m, out_h, out_k = [], [], []

    def add(m, h, kind: int) -> None:
        m = np.atleast_1d(np.asarray(m, np.float64))
        out_m.append(m)
        out_h.append(np.atleast_1d(np.asarray(h, np.int64)))
        out_k.append(np.full(len(m), kind, np.int64))

    comp0 = np.array(_components(n, edges, set()))
    inv0 = np.unique(comp0, return_inverse=True)[1]
    pairs = int(heavy.sum()) <= PAIR_MAX_HEAVY
    cleave = np.zeros((0, 2))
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
        T_m, T_h = tot_m[tree[c]], tot_h[tree[c]]
        add(sub_m[c], sub_h[c], 1)
        add(T_m - sub_m[c], T_h - sub_h[c], 1)
        a_m, b_m = sub_m[c].copy(), (T_m - sub_m[c]).copy()
        a_m[sub_h[c] < MIN_HEAVY] = np.nan
        b_m[(T_h - sub_h[c]) < MIN_HEAVY] = np.nan
        cleave = np.column_stack([a_m, b_m])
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
            add(np.where(nested, sub_m[inner], sub_m[ci]), np.where(nested, sub_h[inner], sub_h[ci]), 3)
            add(np.where(nested, sub_m[outer] - sub_m[inner], sub_m[cj]), np.where(nested, sub_h[outer] - sub_h[inner], sub_h[cj]), 3)
            add(np.where(nested, T_m - sub_m[outer], T_m - sub_m[ci] - sub_m[cj]), np.where(nested, T_h - sub_h[outer], T_h - sub_h[ci] - sub_h[cj]), 3)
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
                    add(np.bincount(lab, weights=mass), np.bincount(lab, weights=heavy).astype(np.int64), 2)
    if out_m:
        m, h, k = np.concatenate(out_m), np.concatenate(out_h), np.concatenate(out_k)
        ok = h >= MIN_HEAVY
        m32, kk = m[ok].astype(np.float32), k[ok]
        o = np.lexsort((kk, m32))
        m32, kk = m32[o], kk[o]
        first = np.r_[True, m32[1:] != m32[:-1]] if len(m32) else np.zeros(0, bool)
        frag, frag_kind = m32[first].astype(np.float64), kk[first].astype(np.int8)
    else:
        frag, frag_kind = np.zeros(0), np.zeros(0, np.int8)
    return Structure(composition, frag, frag_kind, cleave, _functional_groups(mol))


def _structure_one(smiles):
    return structure(smiles)


def _loss_structure_one(smiles):
    return structure(smiles, loss_only=True)


def structures(smiles_list, processes: int = 1, chunksize: int = 64, *, loss_only: bool = False) -> list:
    smiles_list = list(smiles_list)
    worker = _loss_structure_one if loss_only else _structure_one
    if processes <= 1 or len(smiles_list) < 200:
        return [worker(s) for s in smiles_list]
    with get_context("spawn").Pool(processes) as pool:
        return pool.map(worker, smiles_list, chunksize=chunksize)


# ------------------------------------------------------------------------------------------------------------- spectra

class Spectrum:
    """One usable spectrum: peaks (mz ascending) with sqrt-intensity weights normalised to sum 1 and relative strengths
    (sqrt of intensity over the base peak), the carriers of its fragment ions, the reference ions for neutral losses, the
    lowest peak m/z and the top of the fragment region."""
    __slots__ = ("mz", "w", "rel", "carriers", "refs", "lo", "hi")

    def __init__(self, mz, w, rel, carriers, refs, lo, hi):
        self.mz, self.w, self.rel, self.carriers, self.refs, self.lo, self.hi = mz, w, rel, carriers, refs, lo, hi


def spectrum_of(mz, it, precursor_mz, adduct) -> Spectrum | None:
    """One usable spectrum from a row cleaned by the pipeline (the contract: never cleaned again here)."""
    a = ADDUCTS.get(adduct) if isinstance(adduct, str) else None
    if a is None or abs(a[0]) != 1 or a[1] != 1 or precursor_mz is None or not np.isfinite(precursor_mz):
        return None
    mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        return None
    o = np.argsort(mz, kind="stable")  # a cleaned row is sorted already
    mz, it = mz[o], it[o]
    lo = float(mz.min())
    hi = float(precursor_mz) - BELOW_PRECURSOR
    keep = (it >= FLOOR * it.max()) & (mz <= hi)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        return None
    if len(mz) > MAX_PEAKS:
        top = np.sort(np.argsort(-it, kind="stable")[:MAX_PEAKS])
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


def spectra_of(rows) -> list[Spectrum]:
    """The usable spectra of a molecule's raw rows (a DataFrame in test.parquet's schema), in row order."""
    out = []
    if rows is None or len(rows) == 0:
        return out
    for mz, it, p, a in zip(rows["ms2_mzs"], rows["ms2_normalized_intensities"], rows["precursor_mz"], rows["adduct"]):
        s = spectrum_of(mz if mz is not None else [], it if it is not None else [], p, a)
        if s is not None:
            out.append(s)
    return out


def _tol(mz):
    return np.maximum(TOL_DA, TOL_PPM * 1e-6 * np.asarray(mz))


# ------------------------------------------------------------------------------------------------------------ matching

def _ion_table(structs: list, carrier: float):
    """All candidates' fragment ions for one carrier: (m/z sorted, candidate index, weight, fragment id), the fragment ids
    numbering every candidate's fragments in candidate order."""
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
        base += len(s.frag)
    if not mz:
        return np.zeros(0), np.zeros(0, np.int64), np.zeros(0), np.zeros(0, np.int64)
    mz, cand, w, fid = np.concatenate(mz), np.concatenate(cand), np.concatenate(w), np.concatenate(fid)
    o = np.argsort(mz, kind="stable")
    return mz[o], cand[o], w[o], fid[o]


def explain_matrix(table, n_cand: int, sp: Spectrum) -> np.ndarray:
    """(n_cand, n_peaks): the best ion weight explaining each peak per candidate (0: unexplained)."""
    ion_mz, ion_c, ion_w = table[:3]
    E = np.zeros((n_cand, len(sp.mz)))
    if len(ion_mz) == 0:
        return E
    tol = _tol(sp.mz)
    lo = np.searchsorted(ion_mz, sp.mz - tol, "left")
    hi = np.searchsorted(ion_mz, sp.mz + tol, "right")
    cnt = hi - lo
    if cnt.sum() == 0:
        return E
    peak = np.repeat(np.arange(len(sp.mz)), cnt)
    idx = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi) if b > a])
    np.maximum.at(E, (ion_c[idx], peak), ion_w[idx])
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
        hit |= np.abs(sp.mz[jj] - mz) <= _tol(sp.mz[jj])
    uf, first = np.unique(f, return_index=True)
    n_frag = np.bincount(c[first], minlength=n_cand).astype(np.float64)
    hf = np.unique(f[hit], return_index=True)[1]
    n_hit = np.bincount(c[hit][hf], minlength=n_cand).astype(np.float64)
    return n_ions, n_frag, n_hit


def _cleave_table(structs: list):
    """All candidates' cleavage sides with the hydrogen shifts: (relative ion masses, candidate index, cleavage id),
    plus the cleavage ids' candidate and their unshifted side masses (n_cleave, 2)."""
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
    """(cover, cover_w) per candidate for one spectrum: the share of its observable cleavages (a side's unshifted ion in
    [lowest peak, precursor region]) with a side's ion matched by a peak, and the mean over them of the matched peak's
    relative strength. NaN for a candidate without observable cleavages."""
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
            hit = np.abs(sp.mz[jj] - ions) <= _tol(sp.mz[jj])
            if hit.any():
                np.maximum.at(best, cid[hit], sp.rel[jj[hit]])
    n_obs = np.bincount(owner[obs], minlength=n_cand)
    n_hit = np.bincount(owner[obs & (best > 0)], minlength=n_cand)
    s_w = np.bincount(owner[obs], weights=best[obs], minlength=n_cand)
    ok = n_obs > 0
    cover[ok] = n_hit[ok] / n_obs[ok]
    cover_w[ok] = s_w[ok] / n_obs[ok]
    return cover, cover_w


def loss_strengths(sp: Spectrum) -> np.ndarray:
    """(len(LOSSES),): the relative strength of the strongest peak at a reference ion minus each loss (0: none)."""
    out = np.zeros(len(LOSSES))
    for i, (m, _) in enumerate(LOSSES.values()):
        target = sp.refs - m
        j = np.searchsorted(sp.mz, target)
        for jj in (np.clip(j - 1, 0, len(sp.mz) - 1), np.clip(j, 0, len(sp.mz) - 1)):
            hit = np.abs(sp.mz[jj] - target) <= LOSS_TOL_FACTOR * _tol(target)
            if hit.any():
                out[i] = max(out[i], float(sp.rel[jj[hit]].max()))
    return out


LOSS_GROUPS = np.array([[g in groups for g in GROUPS] for _, groups in LOSSES.values()], np.float64)  # (n_losses, n_groups)


# ------------------------------------------------------------------------------------------------------------ features

def group_relative(v: np.ndarray, gid: np.ndarray) -> np.ndarray:
    """(n, 3): rank (1 + members strictly above), gap (value minus the best other member) and z within each group;
    NaN for a NaN value, gap NaN for a group with one valid member, z 0 for a flat group."""
    out = np.full((len(v), 3), np.nan)
    for g in np.unique(gid):
        idx = np.flatnonzero(gid == g)
        x = v[idx]
        ok = ~np.isnan(x)
        if not ok.any():
            continue
        xi, ii = x[ok], idx[ok]
        out[ii, 0] = 1 + (xi[None, :] > xi[:, None]).sum(axis=1)
        if len(xi) >= 2:
            srt = np.sort(xi)
            best, second = srt[-1], srt[-2]
            out[ii, 1] = xi - np.where(xi == best, second, best)
            sd = xi.std()
            out[ii, 2] = (xi - xi.mean()) / sd if sd > 0 else 0.0
    return out


LOSS_TABLE = "frag2_losses.json"  # beside this module: the shipped table, fitted on all of tier 2 (rankers/frag2/losses.py)
LOSS_OVERRIDE = "frag2_losses"  # Context.extra key: the path of another loss table (the per-fold tables of rankers/folds.py)


def _loss_llr(path=None) -> np.ndarray:
    """(n_losses, 2 observed?, 2 can lose?) log-likelihood ratios of a loss table: predict/scorers/frag2_losses.json
    (fitted on tier 2 by rankers/frag2/losses.py) by default, or the table at `path` (the benchmark's per-fold tables)."""
    import json
    from pathlib import Path
    p = Path(path) if path is not None else Path(__file__).resolve().parent / LOSS_TABLE
    key = str(p.resolve())
    if key not in _LLR:
        doc = json.loads(p.read_text())["llr"]
        _LLR[key] = np.array([[[doc[nm][o]["cannot"], doc[nm][o]["can"]] for o in ("not_observed", "observed")] for nm in LOSSES], np.float64)
    return _LLR[key]


_LLR: dict = {}


LOSS_COLUMNS = ("frag2_loss_nb", "frag2_loss_nb_rank", "frag2_loss_nb_gap")


def loss_features(structs: list, spectra: list, loss_llr: np.ndarray) -> np.ndarray:
    """Only the three columns affected by a different loss table; identical arithmetic to molecule_features.

    The benchmark fold path joins these onto a verified full score table's remaining columns. No ion matching,
    cleavage coverage or discrimination calculations are needed for these columns.
    """
    n = len(structs)
    out = np.full((n, len(LOSS_COLUMNS)), np.nan)
    valid = np.array([s is not None for s in structs])
    if not spectra or not valid.any():
        return out
    comps = [s.composition if s is not None else None for s in structs]
    codes = {c: i for i, c in enumerate(sorted({c for c in comps if c is not None}))}
    gid = np.array([codes[c] if c is not None else -1 - i for i, c in enumerate(comps)])
    loss_obs = np.zeros(len(LOSSES))
    for sp in spectra:
        loss_obs = np.maximum(loss_obs, loss_strengths(sp))
    G = np.array([s.groups if s is not None else np.zeros(len(GROUPS)) for s in structs], np.float64)
    can = (G[:, None, :] * LOSS_GROUPS[None, :, :]).sum(axis=2) > 0
    obs = loss_obs > 0
    out[:, 0] = loss_llr[np.arange(len(LOSSES))[None, :], obs.astype(int)[None, :], can.astype(int)].sum(axis=1)
    out[~valid, 0] = np.nan
    rel = group_relative(out[:, 0], np.where(valid, gid, -1 - np.arange(n)))
    out[:, 1:] = rel[:, :2]
    return out


def molecule_features(structs: list, spectra: list, loss_llr: np.ndarray | None = None) -> np.ndarray:
    """(len(structs), len(COLUMNS)) for one molecule's candidates (Structure or None) and its usable spectra; `loss_llr`
    the loss table's ratios (_loss_llr; the shipped table when None)."""
    n = len(structs)
    X = np.full((n, len(COLUMNS)), np.nan)
    if n == 0:
        return X
    col = {c: i for i, c in enumerate(COLUMNS)}
    valid = np.array([s is not None for s in structs])
    comps = [s.composition if s is not None else None for s in structs]
    codes = {c: i for i, c in enumerate(sorted({c for c in comps if c is not None}))}
    gid = np.array([codes[c] if c is not None else -1 - i for i, c in enumerate(comps)])
    group_sizes = np.bincount(gid[valid], minlength=len(codes))
    X[valid, col["frag2_group_n"]] = group_sizes[gid[valid]]
    if not spectra or not valid.any():
        return X
    tables = {c: _ion_table(structs, c) for c in {c for sp in spectra for c in sp.carriers}}
    ct = _cleave_table(structs)
    per = {b: [] for b in SPECTRUM_LEVEL}
    nfrag = []
    loss_obs = np.zeros(len(LOSSES))
    groups = [np.flatnonzero(gid == g) for g in np.unique(gid[valid])]
    for sp in spectra:
        E = np.zeros((n, len(sp.mz)))
        for c in sp.carriers:
            E = np.maximum(E, explain_matrix(tables[c], n, sp))
        B = E > 0
        expl, wexp = B @ sp.w, E @ sp.w
        disc, votes = np.full(n, np.nan), np.full(n, np.nan)
        for idx in groups:
            if len(idx) >= 2:
                npk = B[idx].sum(axis=0)
                idf = np.where(npk > 0, np.log(len(idx) / np.maximum(npk, 1)), 0.0)
                disc[idx] = (B[idx] * (sp.w * idf)[None, :]).sum(axis=1) / np.log(len(idx))
            d = disc[idx] if len(idx) >= 2 else expl[idx]
            votes[idx] = (d >= d.max() - 1e-12).astype(float)
        cov, cov_w = coverage(ct, n, sp)
        n_ions, n_fr, n_hit = np.zeros(n), np.zeros(n), np.zeros(n)
        for c in sp.carriers:
            a1, a2, a3 = ion_stats(tables[c], n, sp)
            n_ions, n_fr, n_hit = n_ions + a1, n_fr + a2, n_hit + a3
        q = np.clip(n_ions * 2 * float(_tol(0.5 * (sp.lo + sp.hi))) / max(sp.hi - sp.lo, 1.0), 1e-3, 0.95)
        llr = (B * np.log(LLR_PI / q)[:, None] + (~B) * np.log((1 - LLR_PI) / (1 - q))[:, None]) @ sp.w
        prec = np.where(n_fr > 0, n_hit / np.maximum(n_fr, 1), np.nan)
        for b, v in zip(SPECTRUM_LEVEL, (expl, wexp, disc, cov, cov_w, prec, llr, votes)):
            v = np.asarray(v, np.float64).copy()
            v[~valid] = np.nan
            per[b].append(v)
        loss_obs = np.maximum(loss_obs, loss_strengths(sp))
        nfrag.append(n_fr)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns (a candidate without cleavages) stay NaN
        for b, vs in per.items():
            X[:, col[f"frag2_{b}"]] = np.nanmean(np.vstack(vs), axis=0)
    X[:, col["frag2_n_frag"]] = np.where(valid, np.log1p(np.mean(nfrag, axis=0)), np.nan)
    G = np.array([s.groups if s is not None else np.zeros(len(GROUPS)) for s in structs], np.float64)
    can = (G[:, None, :] * LOSS_GROUPS[None, :, :]).sum(axis=2) > 0  # (n, n_losses): the candidate can lose it
    obs = loss_obs > 0
    if obs.any():
        X[:, col["frag2_loss"]] = (can * loss_obs[None, :]).sum(axis=1) / loss_obs.sum()
    llr_t = _loss_llr() if loss_llr is None else loss_llr
    X[:, col["frag2_loss_nb"]] = llr_t[np.arange(len(LOSSES))[None, :], obs.astype(int)[None, :], can.astype(int)].sum(axis=1)
    X[~valid, col["frag2_loss"]] = np.nan
    X[~valid, col["frag2_loss_nb"]] = np.nan
    gid_rel = np.where(valid, gid, -1 - np.arange(n))
    for f in RELATIVE:
        rel = group_relative(X[:, col[f"frag2_{f}"]], gid_rel)
        X[:, col[f"frag2_{f}_rank"]] = rel[:, 0]
        X[:, col[f"frag2_{f}_gap"]] = rel[:, 1]
    return X


# -------------------------------------------------------------------------------------------------------------- scorer

# Enough for either benchmark tier across conditions; cap retained matrices as well as entry count.
FEATURE_CACHE_ENTRIES = 4096
FEATURE_CACHE_BYTES = 256 * 1024 * 1024


def _spectra_signature(spectra: list) -> tuple:
    """Every prepared input used by molecule_features, compared exactly (including intensities and carriers)."""
    return tuple((sp.mz.tobytes(), sp.w.tobytes(), sp.rel.tobytes(), sp.carriers, sp.refs.tobytes(), sp.lo, sp.hi)
                 for sp in spectra)


class Frag2Scorer(Scorer):
    name = "frag2"
    columns = COLUMNS
    version = "2"  # 2: rows taken as cleaned by the pipeline (1 cleaned them again)

    def __init__(self):
        self.structs: dict = {}  # SMILES -> Structure or None (the same SMILES always gives the same Structure)
        self.loss_structs: dict = {}  # composition/groups only; never used for full fragment features
        self.features_cache = OrderedDict()  # molecule id -> (full input signature, sorted feature matrix)
        self.features_cache_bytes = 0  # retained matrices; signatures have the separate entry-count bound
        self.timing = {"structures": 0, "structures_s": 0.0, "features_s": 0.0}
        self.cache_hits = 0

    def _features(self, molecule_id, smiles, spectra, loss_llr):
        signature = (smiles, _spectra_signature(spectra), loss_llr.tobytes())
        cached = self.features_cache.pop(molecule_id, None)
        if cached is not None:
            self.features_cache_bytes -= cached[1].nbytes
        if cached is not None and cached[0] == signature:
            X = cached[1]
            self.cache_hits += 1
        else:
            X = molecule_features([self.structs[s] for s in smiles], spectra, loss_llr)
        if X.nbytes <= FEATURE_CACHE_BYTES:
            self.features_cache[molecule_id] = (signature, X)
            self.features_cache_bytes += X.nbytes
        while self.features_cache and (len(self.features_cache) > FEATURE_CACHE_ENTRIES or self.features_cache_bytes > FEATURE_CACHE_BYTES):
            self.features_cache_bytes -= self.features_cache.popitem(last=False)[1][1].nbytes
        return X

    def ensure(self, smiles_list, processes: int = 1, log=print, *, loss_only: bool = False) -> None:
        cache = self.loss_structs if loss_only else self.structs
        todo = list(dict.fromkeys(s for s in smiles_list if s not in cache))
        if loss_only:
            cache.update({s: self.structs[s] for s in todo if s in self.structs})
            todo = [s for s in todo if s not in cache]
        if not todo:
            return
        t = time.time()
        cache.update(zip(todo, structures(todo, processes, loss_only=loss_only)))
        secs = time.time() - t
        self.timing["structures"] += len(todo)
        self.timing["structures_s"] += secs
        log(f"frag2: {len(todo):,} {'loss structures' if loss_only else 'structures'} in {secs:.1f} s on {processes} processes")

    def score(self, molecules: list[MoleculeInput], ctx: Context) -> dict[str, np.ndarray]:
        """The features; `ctx.extra[LOSS_OVERRIDE]`, when given, is the path of the loss table to use instead of the
        shipped one (the benchmark's per-fold tables; serving never sets it)."""
        self.ensure([s for m in molecules for s in m.smiles], max(1, int(ctx.processes or 1)), ctx.log)
        loss_llr = _loss_llr((ctx.extra or {}).get(LOSS_OVERRIDE))
        t = time.time()
        out = {}
        for m in molecules:
            # computed in the SMILES' sorted order and put back, so that not even the floating-point sums depend on the
            # order of the keys
            o = np.argsort(np.array(m.smiles, dtype=object).astype(str), kind="stable")
            X = self._features(m.molecule_id, tuple(m.smiles[i] for i in o), spectra_of(m.rows), loss_llr)
            res = np.empty_like(X)
            res[o] = X
            out[m.molecule_id] = res
        self.timing["features_s"] += time.time() - t
        return out

    def score_losses(self, molecules: list[MoleculeInput], ctx: Context) -> dict[str, np.ndarray]:
        """The fold-specific LOSS_COLUMNS, in candidate order, for the benchmark's verified reuse path."""
        self.ensure([s for m in molecules for s in m.smiles], max(1, int(ctx.processes or 1)), ctx.log, loss_only=True)
        loss_llr = _loss_llr((ctx.extra or {}).get(LOSS_OVERRIDE))
        t = time.time()
        out = {}
        for m in molecules:
            o = np.argsort(np.array(m.smiles, dtype=object).astype(str), kind="stable")
            X = loss_features([self.loss_structs[m.smiles[i]] for i in o], spectra_of(m.rows), loss_llr)
            res = np.empty_like(X)
            res[o] = X
            out[m.molecule_id] = res
        self.timing["features_s"] += time.time() - t
        return out


SCORER = Frag2Scorer()
