"""Spectrally-guided same-formula (`ΔF = 0`) regioisomer & local-edit generator.

Given a query molecule's Top-`K_seed` known isomer guesses from the ranking stage (default `K_seed = 5`),
generates chemically clean, ring-preserving, exact-formula (`ΔF = 0`) constitutional / regioisomers across
six curated natural-product edit families:

  1. `move_sub`         Single exocyclic pendant substituent relocation (`-OH`, `-OCH3`, `-CH3`, `-CH2OH`,
                        `-CHO`, `-COOH`, `-C(=O)CH3`, `-OC(=O)CH3`, `-NH2`, halogens, prenyl, small
                        acyclic pendants of `1..8` heavy atoms) onto other valid H-bearing carbons
                        (same ring system prioritized first, then other ring carbons).
  2. `swap_subs`        Positional swap of any two distinct non-nested single-bonded exocyclic pendants
                        (including large groups such as `-O-glycoside`, `-O-acyl`, `-phenyl`, `-prenyl`,
                        `-OCH3`, `-OH`, `-CH3`) on two distinct anchors of matching element.
  3. `move_sugar_acyl`  O-glycoside (monosaccharide or oligosaccharide chain) and O-acyl (ester)
                        relocation onto every other free `-OH` oxygen in the remaining molecule
                        (covering both inter-sugar linkage shifts such as O-2 <-> O-3 <-> O-4 <-> O-6
                        and aglycone phenol/alcohol/carboxyl relocation).
  4. `methyl_transfer`  O-/N-/S-/ester-methyl shift (`-OCH3`, `-NCH3`, `-C(=O)OCH3` -> other free
                        `-OH`, `-NH`, `-SH`, or `-COOH`).
  5. `bond_flip_shift`  Local ester/lactone/amide orientation flip, allylic non-aromatic `C=C` shift,
                        carbonyl/hydroxyl (`C(=O) <-> CH(OH)`) swap, intra-ring carbonyl (`=O <-> CH2`)
                        shift, and pentose/hexose pyranose <-> furanose ring isomerization.
  6. `move_ring_link`   Inter-ring single-bond attachment shift (e.g., flavone C-2 <-> isoflavone C-3,
                        biaryls, C-glycosides) and 1-atom ring-linker-ring attachment shift
                        (`ringA-X-ringB`, `X` in `{O, CH2, C(=O), NH, S}`).

Every emitted candidate is guaranteed to:
  - Sanitize cleanly in RDKit and pass kekulization (single component, stereo-stripped canonical SMILES).
  - Strictly conserve the seed's neutral molecular formula (`structures.neutral_form(smi).formula_key == seed_fk`).
  - Pass GLACIER / FLARE graph simulability (`3 <= n_heavy <= 100`, `max_degree <= 7`, `>= 1` bond,
    the 10 competition elements only).
  - Create zero new 3- or 4-membered strained rings and zero newly introduced unstable heteroatom-heteroatom
    or geminal-diol motifs.
  - Be deduplicated by exact `structures.competition_key(smi)` and strictly absent from `exclude_keys`.

Standalone prototype module: zero imports from `pipeline.results.*` or `legacy-pipeline/`.
"""
from __future__ import annotations

import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from multiprocessing import get_context
from typing import Iterable, Sequence

from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.rdchem import BondType

from pipeline.formula_to_isomer import structures

RDLogger.DisableLog("rdApp.*")

VERSION = "1"

EDIT_FAMILIES: tuple[str, ...] = (
    "move_sub",
    "swap_subs",
    "move_sugar_acyl",
    "methyl_transfer",
    "bond_flip_shift",
    "move_ring_link",
)
EDIT_FAMILY_SET: frozenset[str] = frozenset(EDIT_FAMILIES)
_FAMILY_PRIORITY: dict[str, int] = {
    "move_sugar_acyl": 0,
    "methyl_transfer": 1,
    "swap_subs": 2,
    "bond_flip_shift": 3,
    "move_ring_link": 4,
    "move_sub": 5,
}

# GLACIER / FLARE graph simulability & 10-element competition rules (no torch import)
MIN_HEAVY_ATOMS = 3
MAX_HEAVY_ATOMS = 100
MAX_HEAVY_DEGREE = 7  # Graphormer degree_encoder valid heavy-atom degrees: 0..7 (< 8)
ALLOWED_ATOMIC_NUMS: frozenset[int] = frozenset({1, 6, 7, 8, 9, 15, 16, 17, 35, 53})
_HALOGEN_Z: frozenset[int] = frozenset({9, 17, 35, 53})

# Default caps keeping generation fast (< 0.3-1.0 s/mol on 1 CPU core) while preserving high reach
DEFAULT_K_SEED = 5
DEFAULT_PER_FAMILY_CAP: dict[str, int] = {
    "move_sub": 140,
    "swap_subs": 100,
    "move_sugar_acyl": 100,
    "methyl_transfer": 50,
    "bond_flip_shift": 80,
    "move_ring_link": 80,
}
DEFAULT_MAX_CANDIDATES = 300
DEFAULT_PRE_KEY_CAP = 350
KEY_MODES: tuple[str, ...] = ("exact", "plain_ik14")


@dataclass(frozen=True)
class SeedCandidate:
    """One top-ranked known isomer guess used to seed same-formula regioisomer generation."""
    smiles: str
    formula_key: int
    rank: int  # 1-indexed rank among known seeds (1..K_seed)
    score: float = 0.0
    key: str | None = None


@dataclass(frozen=True)
class RegioCandidate:
    """One verified novel same-formula regioisomer candidate with convergence provenance."""
    smiles: str
    competition_key: str
    formula_key: int
    families: tuple[str, ...]
    seed_ranks: tuple[int, ...]
    n_routes: int
    min_seed_rank: int
    best_seed_score: float


# ----------------------------------------------------------------------------------- validation & graph helpers


def _count_small_rings(mol: Chem.Mol) -> int:
    """Number of SSSR rings of size 3 or 4."""
    ri = mol.GetRingInfo()
    return sum(1 for r in ri.AtomRings() if len(r) <= 4)


def _count_bad_motifs(mol: Chem.Mol) -> tuple[int, int, int]:
    """Count unstable motifs: (het_het_bonds, gem_diols, cumulated_double_bonds)."""
    het_het = 0
    for b in mol.GetBonds():
        z1 = b.GetBeginAtom().GetAtomicNum()
        z2 = b.GetEndAtom().GetAtomicNum()
        # Flag O-O, O-Hal, N-Hal, S-Hal, Hal-Hal
        if (z1 == 8 and z2 == 8) or (z1 in _HALOGEN_Z and z2 != 6) or (z2 in _HALOGEN_Z and z1 != 6):
            het_het += 1
        elif (z1 == 8 and z2 == 7) or (z1 == 7 and z2 == 8):
            # Only flag single-bonded O-N (hydroxylamine/oxime-like created de novo), not nitro
            if b.GetBondType() == BondType.SINGLE:
                het_het += 1

    gem_diol = 0
    cumulene = 0
    for a in mol.GetAtoms():
        z = a.GetAtomicNum()
        if z == 6:
            # Geminal diol: sp3 C bonded to >=2 free -OH groups
            n_oh = 0
            n_dbl = 0
            for nb in a.GetNeighbors():
                bt = mol.GetBondBetweenAtoms(a.GetIdx(), nb.GetIdx()).GetBondType()
                if bt == BondType.DOUBLE:
                    n_dbl += 1
                elif bt == BondType.SINGLE and nb.GetAtomicNum() == 8 and nb.GetTotalDegree() == 2 and nb.GetTotalNumHs() == 1:
                    n_oh += 1
            if n_oh >= 2:
                gem_diol += 1
            if n_dbl >= 2:
                cumulene += 1
    return het_het, gem_diol, cumulene


def is_simulable_mol(mol: Chem.Mol | None) -> bool:
    """Fast exact check matching GLACIER/FLARE graph simulability + 10-element single-component rules."""
    if mol is None:
        return False
    n = mol.GetNumAtoms()
    if n < MIN_HEAVY_ATOMS or n > MAX_HEAVY_ATOMS:
        return False
    if mol.GetNumBonds() < 1:
        return False
    for a in mol.GetAtoms():
        if a.GetAtomicNum() not in ALLOWED_ATOMIC_NUMS:
            return False
        if a.GetDegree() > MAX_HEAVY_DEGREE:
            return False
    if len(Chem.GetMolFrags(mol)) != 1:
        return False
    try:
        chk = Chem.Mol(mol)
        Chem.Kekulize(chk, clearAromaticFlags=True)
    except Exception:  # noqa: BLE001
        return False
    return True


def _reset_atom_h(atom: Chem.Atom) -> None:
    """Let RDKit recompute standard implicit hydrogens on a neutral edited atom."""
    if atom.GetFormalCharge() == 0:
        atom.SetNoImplicit(False)
        atom.SetNumExplicitHs(0)


def _finalize_edit(
    rw: Chem.RWMol,
    expected_formula: str,
    max_small_rings: int,
    max_bad_motifs: tuple[int, int, int],
    *,
    expected_charge: int = 0,
) -> tuple[str, Chem.Mol] | None:
    """Sanitize, enforce all chemical & simulability invariants, and return `(canon_smi, mol)` or None."""
    try:
        mol = rw.GetMol()
        Chem.SanitizeMol(mol)
        Chem.RemoveStereochemistry(mol)
    except Exception:  # noqa: BLE001
        return None
    if Chem.GetFormalCharge(mol) != expected_charge:
        return None
    if rdMolDescriptors.CalcMolFormula(mol) != expected_formula:
        return None
    if not is_simulable_mol(mol):
        return None
    if _count_small_rings(mol) > max_small_rings:
        return None
    bm = _count_bad_motifs(mol)
    if bm[0] > max_bad_motifs[0] or bm[1] > max_bad_motifs[1] or bm[2] > max_bad_motifs[2]:
        return None
    try:
        smi = Chem.MolToSmiles(mol, canonical=True)
    except Exception:  # noqa: BLE001
        return None
    if not smi or "." in smi:
        return None
    return smi, mol


def _split_acyclic_bond(mol: Chem.Mol, u: int, v: int) -> tuple[frozenset[int], frozenset[int]]:
    """Connected components `(comp_u, comp_v)` obtained by cutting acyclic bond `(u, v)`."""
    n = mol.GetNumAtoms()
    visited = [False] * n
    visited[u] = True
    q = deque([u])
    comp_u: list[int] = [u]
    while q:
        cur = q.popleft()
        for nb in mol.GetAtomWithIdx(cur).GetNeighbors():
            ni = nb.GetIdx()
            if (cur == u and ni == v) or (cur == v and ni == u):
                continue
            if not visited[ni]:
                visited[ni] = True
                comp_u.append(ni)
                q.append(ni)
    su = frozenset(comp_u)
    sv = frozenset(i for i in range(n) if not visited[i])
    return su, sv


def _ring_systems(mol: Chem.Mol) -> list[frozenset[int]]:
    """Connected ring systems (union of SSSR rings sharing >=1 atom)."""
    rings = [set(r) for r in mol.GetRingInfo().AtomRings()]
    if not rings:
        return []
    merged: list[set[int]] = []
    for r in rings:
        hit = [i for i, m in enumerate(merged) if not m.isdisjoint(r)]
        if not hit:
            merged.append(set(r))
        else:
            base = merged[hit[0]]
            base.update(r)
            for idx in reversed(hit[1:]):
                base.update(merged.pop(idx))
    return [frozenset(m) for m in merged]


def _atom_to_ring_sys(mol: Chem.Mol) -> dict[int, int]:
    """Map each ring atom index -> ring system id."""
    out: dict[int, int] = {}
    for sid, rsys in enumerate(_ring_systems(mol)):
        for a in rsys:
            out[a] = sid
    return out


def _substruct_sig(mol: Chem.Mol, comp: frozenset[int], root: int) -> str:
    """Fast deterministic signature of a pendant component rooted at `root` (for detecting identical swaps)."""
    # Canonical smiles of rooted fragment using atom-map 1 on root
    sub = Chem.RWMol()
    old_to_new: dict[int, int] = {}
    for idx in sorted(comp):
        a = mol.GetAtomWithIdx(idx)
        na = Chem.Atom(a.GetAtomicNum())
        na.SetFormalCharge(a.GetFormalCharge())
        na.SetIsAromatic(a.GetIsAromatic())
        if idx == root:
            na.SetAtomMapNum(1)
        old_to_new[idx] = sub.AddAtom(na)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in old_to_new and j in old_to_new:
            sub.AddBond(old_to_new[i], old_to_new[j], b.GetBondType())
    try:
        return Chem.MolToSmiles(sub.GetMol(), canonical=True)
    except Exception:  # noqa: BLE001
        return f"n={len(comp)}_z={mol.GetAtomWithIdx(root).GetAtomicNum()}"


def _is_carbonyl_carbon(atom: Chem.Atom) -> bool:
    """True when `atom` is a neutral carbon double-bonded to an exocyclic terminal `=O`."""
    if atom.GetAtomicNum() != 6:
        return False
    for b in atom.GetBonds():
        if b.GetBondType() == BondType.DOUBLE:
            nb = b.GetOtherAtom(atom)
            if nb.GetAtomicNum() == 8 and nb.GetDegree() == 1:
                return True
    return False


def _is_free_oh(atom: Chem.Atom) -> bool:
    """True for a neutral `-OH` oxygen (alcohol, phenol, or carboxylic acid `-C(=O)OH`)."""
    return (
        atom.GetAtomicNum() == 8
        and atom.GetFormalCharge() == 0
        and atom.GetDegree() == 1
        and atom.GetTotalNumHs() == 1
    )


def _is_carboxyl_oh(atom: Chem.Atom) -> bool:
    """True for the `-OH` oxygen of a carboxylic acid `-C(=O)OH`."""
    if not _is_free_oh(atom):
        return False
    nb = atom.GetNeighbors()[0]
    return _is_carbonyl_carbon(nb)


def _is_sugar_ring_anomeric(mol: Chem.Mol, c_idx: int, o_glyc_idx: int) -> bool:
    """True when `c_idx` is a pyranose/furanose anomeric carbon bonded to exocyclic glycosidic `o_glyc_idx`."""
    c_atom = mol.GetAtomWithIdx(c_idx)
    if c_atom.GetAtomicNum() != 6 or c_atom.GetIsAromatic() or c_atom.GetDegree() not in (3, 4):
        return False
    if not c_atom.IsInRing():
        return False
    # Must be sp3 (all single bonds)
    if any(b.GetBondType() != BondType.SINGLE for b in c_atom.GetBonds()):
        return False
    ri = mol.GetRingInfo()
    atom_rings = [r for r in ri.AtomRings() if c_idx in r and len(r) in (5, 6)]
    if not atom_rings:
        return False
    for ring in atom_rings:
        ring_set = set(ring)
        # Ring must consist of 1 ring O and (len-1) sp3 carbons
        ring_os = [i for i in ring if mol.GetAtomWithIdx(i).GetAtomicNum() == 8]
        ring_cs = [i for i in ring if mol.GetAtomWithIdx(i).GetAtomicNum() == 6]
        if len(ring_os) != 1 or len(ring_cs) != len(ring) - 1:
            continue
        o_ring = ring_os[0]
        # Anomeric carbon must be directly bonded to the ring oxygen
        if mol.GetBondBetweenAtoms(c_idx, o_ring) is None:
            continue
        # Ensure ring is saturated (non-aromatic; allow at most 0 aromatic atoms)
        if any(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            continue
        # Count exocyclic oxygen / CH2O / C(=O)O decorations on OTHER ring carbons (excludes o_glyc_idx)
        exo_o = 0
        for rc in ring_cs:
            if rc == c_idx:
                continue
            ra = mol.GetAtomWithIdx(rc)
            for nb in ra.GetNeighbors():
                ni = nb.GetIdx()
                if ni in ring_set or ni == o_glyc_idx:
                    continue
                nz = nb.GetAtomicNum()
                if nz == 8:
                    exo_o += 1
                elif nz == 6:
                    # -CH2OH, -CH2OR, -COOH, -COOR attached to sugar C5 (or apiose)
                    if any(nn.GetAtomicNum() == 8 for nn in nb.GetNeighbors() if nn.GetIdx() != rc):
                        exo_o += 1
        if exo_o >= 2:
            return True
    return False


def _prepare_seed(smiles: str) -> tuple[Chem.Mol, Chem.Mol, str, int, int, tuple[int, int, int], list[int]] | None:
    """Parse, clean, and precompute invariants for one seed SMILES."""
    if not isinstance(smiles, str) or not smiles or "." in smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    for a in mol.GetAtoms():
        if a.GetIsotope() != 0:
            a.SetIsotope(0)
    Chem.RemoveStereochemistry(mol)
    mol = Chem.RemoveHs(mol)
    if not is_simulable_mol(mol):
        return None
    kmol = Chem.Mol(mol)
    try:
        Chem.Kekulize(kmol, clearAromaticFlags=True)
    except Exception:  # noqa: BLE001
        return None
    formula_str = rdMolDescriptors.CalcMolFormula(mol)
    charge = Chem.GetFormalCharge(mol)
    small_rings = _count_small_rings(mol)
    bad_motifs = _count_bad_motifs(mol)
    sym_ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    return mol, kmol, formula_str, charge, small_rings, bad_motifs, sym_ranks


# ----------------------------------------------------------------------------------- Family 1: move_sub


def gen_move_sub(
    mol: Chem.Mol,
    kmol: Chem.Mol,
    formula_str: str,
    charge: int,
    small_rings: int,
    bad_motifs: tuple[int, int, int],
    sym_ranks: list[int],
    *,
    cap: int = DEFAULT_PER_FAMILY_CAP["move_sub"],
) -> list[str]:
    """Family 1: Single exocyclic pendant substituent relocation (1..8 heavy atoms, acyclic pendant)."""
    ring_sys = _atom_to_ring_sys(mol)
    has_rings = bool(ring_sys)
    out: list[str] = []
    seen_out: set[str] = set()
    seen_bond_sym: set[tuple[int, int]] = set()

    # Collect candidate pendant bonds (u = anchor, v = pendant root)
    pendants: list[tuple[int, int, int, int, frozenset[int], frozenset[int]]] = []
    for b in mol.GetBonds():
        if b.GetBondType() != BondType.SINGLE or b.IsInRing():
            continue
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        comp_i, comp_j = _split_acyclic_bond(mol, i, j)
        for u, v, cu, cv in ((i, j, comp_i, comp_j), (j, i, comp_j, comp_i)):
            sz = len(cv)
            if sz < 1 or sz > 8 or len(cu) <= sz:
                continue
            # Pendant must be acyclic (no ring atoms inside cv)
            if any(mol.GetAtomWithIdx(a).IsInRing() for a in cv):
                continue
            ua = mol.GetAtomWithIdx(u)
            if ua.GetFormalCharge() != 0:
                continue
            # Anchor must be a ring atom (or backbone carbon when acyclic / very small pendant <=3 heavy atoms)
            if has_rings:
                if not ua.IsInRing():
                    if not (ua.GetAtomicNum() == 6 and sz <= 3 and len(cu) >= 6):
                        continue
            else:
                if ua.GetAtomicNum() != 6:
                    continue
            # Skip detaching H-like / terminal carbonyl =O (already single bond only) or splitting methyl off -OCH3
            # (methyl_transfer handles O/N-methyl; keep C-attached pendants here and ring-attached -OCH3/-OAc/-OH)
            if not ua.IsInRing() and ua.GetAtomicNum() != 6:
                continue
            key_sym = (sym_ranks[u], sym_ranks[v])
            if key_sym in seen_bond_sym:
                continue
            seen_bond_sym.add(key_sym)
            # Prioritize smaller pendants first (-OH, -CH3, -OCH3, halogens, -CH2OH, -COOH, prenyl)
            prio = (0 if ua.IsInRing() else 1, sz, u, v)
            pendants.append((prio[0], prio[1], u, v, cu, cv))

    pendants.sort(key=lambda x: (x[0], x[1], x[2], x[3]))

    for _, sz, u, v, cu, cv in pendants:
        if len(out) >= cap:
            break
        vz = mol.GetAtomWithIdx(v).GetAtomicNum()
        u_rsys = ring_sys.get(u, -1)
        is_methyl = (sz == 1 and vz == 6)

        # Rank target sites in cu: (tier, sym_rank, idx)
        # tier 0: ring carbon in same ring system
        # tier 1: ring carbon in another ring system
        # tier 2: free -OH / -NH (for C-methyl -> O/N-methyl) OR acyclic carbon (for small pendants / acyclic mols)
        targets: list[tuple[int, int]] = []
        seen_t_sym: set[int] = set()
        for t in sorted(cu):
            if t == u:
                continue
            ta = mol.GetAtomWithIdx(t)
            if ta.GetFormalCharge() != 0 or ta.GetTotalNumHs() < 1:
                continue
            tz = ta.GetAtomicNum()
            # Never make het-het when moving heteroatom pendant
            if vz != 6 and tz != 6:
                continue
            if tz == 6:
                if ta.IsInRing():
                    tier = 0 if (u_rsys >= 0 and ring_sys.get(t, -2) == u_rsys) else 1
                else:
                    if has_rings and sz > 2:
                        continue
                    # Avoid placing -OH onto a carbonyl carbon or terminal -CH3->-CH2OH unless small/acyclic
                    if vz != 6 and _is_carbonyl_carbon(ta):
                        continue
                    tier = 2
            elif is_methyl and tz in (7, 8) and ta.GetDegree() <= 2:
                tier = 2
            else:
                continue
            if sym_ranks[t] in seen_t_sym:
                continue
            seen_t_sym.add(sym_ranks[t])
            targets.append((tier, t))

        targets.sort(key=lambda x: (x[0], x[1]))
        for _, t in targets:
            if len(out) >= cap:
                break
            rw = Chem.RWMol(kmol)
            rw.RemoveBond(u, v)
            rw.AddBond(t, v, BondType.SINGLE)
            _reset_atom_h(rw.GetAtomWithIdx(u))
            _reset_atom_h(rw.GetAtomWithIdx(t))
            res = _finalize_edit(rw, formula_str, small_rings, bad_motifs, expected_charge=charge)
            if res is not None:
                smi, _ = res
                if smi not in seen_out:
                    seen_out.add(smi)
                    out.append(smi)
    return out


# ----------------------------------------------------------------------------------- Family 2: swap_subs


def gen_swap_subs(
    mol: Chem.Mol,
    kmol: Chem.Mol,
    formula_str: str,
    charge: int,
    small_rings: int,
    bad_motifs: tuple[int, int, int],
    sym_ranks: list[int],
    *,
    cap: int = DEFAULT_PER_FAMILY_CAP["swap_subs"],
) -> list[str]:
    """Family 2: Positional swap of two distinct non-nested single-bonded exocyclic pendants."""
    ring_sys = _atom_to_ring_sys(mol)
    has_rings = bool(ring_sys)
    # Collect exocyclic single-bonded pendants (including large groups: -O-glycoside, -O-acyl, -phenyl, -prenyl, -OMe, -OH, -Me)
    # Each entry: (u, v, u_z, comp_v, sig, u_rsys)
    pendants: list[tuple[int, int, int, frozenset[int], str, int]] = []
    seen_uv: set[tuple[int, int]] = set()
    for b in mol.GetBonds():
        if b.GetBondType() != BondType.SINGLE or b.IsInRing():
            continue
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        comp_i, comp_j = _split_acyclic_bond(mol, i, j)
        for u, v, cu, cv in ((i, j, comp_i, comp_j), (j, i, comp_j, comp_i)):
            # Pendant must be strictly smaller than core (or equal size if ring-attached aryl/sugar)
            if len(cv) > len(cu):
                continue
            ua = mol.GetAtomWithIdx(u)
            if ua.GetFormalCharge() != 0:
                continue
            uz = ua.GetAtomicNum()
            # Anchor is a ring carbon, OR an exocyclic O/N (allows swapping O-acyl <-> O-methyl / O-glycoside!)
            if has_rings:
                if not (ua.IsInRing() or uz in (7, 8)):
                    continue
            else:
                if uz not in (6, 7, 8):
                    continue
            if (u, v) in seen_uv:
                continue
            seen_uv.add((u, v))
            sig = _substruct_sig(mol, cv, v)
            pendants.append((u, v, uz, cv, sig, ring_sys.get(u, -1)))

    # Order pairs: same ring system first, then ring-carbon pairs, then O/N anchor pairs
    pairs: list[tuple[int, int, int]] = []
    npend = len(pendants)
    for a_i in range(npend):
        u1, v1, z1, cv1, sig1, rs1 = pendants[a_i]
        for b_i in range(a_i + 1, npend):
            u2, v2, z2, cv2, sig2, rs2 = pendants[b_i]
            if u1 == u2 or z1 != z2 or sig1 == sig2:
                continue
            # Must be non-nested: neither anchor lies inside the other's pendant, and pendants disjoint
            if u1 in cv2 or u2 in cv1 or not cv1.isdisjoint(cv2):
                continue
            # Avoid het-het creation on swap
            v1z = mol.GetAtomWithIdx(v1).GetAtomicNum()
            v2z = mol.GetAtomWithIdx(v2).GetAtomicNum()
            if (z1 != 6 and v2z != 6) or (z2 != 6 and v1z != 6):
                continue
            if z1 == 6 and rs1 >= 0 and rs1 == rs2:
                prio = 0
            elif z1 == 6 and rs1 >= 0 and rs2 >= 0:
                prio = 1
            elif z1 in (7, 8):
                prio = 2
            else:
                prio = 3
            pairs.append((prio, a_i, b_i))

    pairs.sort(key=lambda x: (x[0], x[1], x[2]))
    out: list[str] = []
    seen_out: set[str] = set()
    seen_pair_sym: set[tuple[int, int, int, int]] = set()
    for _, a_i, b_i in pairs:
        if len(out) >= cap:
            break
        u1, v1, _, _, _, _ = pendants[a_i]
        u2, v2, _, _, _, _ = pendants[b_i]
        pk = tuple(sorted(((sym_ranks[u1], sym_ranks[v1]), (sym_ranks[u2], sym_ranks[v2]))))
        flat_pk = (pk[0][0], pk[0][1], pk[1][0], pk[1][1])
        if flat_pk in seen_pair_sym:
            continue
        seen_pair_sym.add(flat_pk)

        rw = Chem.RWMol(kmol)
        rw.RemoveBond(u1, v1)
        rw.RemoveBond(u2, v2)
        rw.AddBond(u1, v2, BondType.SINGLE)
        rw.AddBond(u2, v1, BondType.SINGLE)
        _reset_atom_h(rw.GetAtomWithIdx(u1))
        _reset_atom_h(rw.GetAtomWithIdx(u2))
        _reset_atom_h(rw.GetAtomWithIdx(v1))
        _reset_atom_h(rw.GetAtomWithIdx(v2))
        res = _finalize_edit(rw, formula_str, small_rings, bad_motifs, expected_charge=charge)
        if res is not None:
            smi, _ = res
            if smi not in seen_out:
                seen_out.add(smi)
                out.append(smi)
    return out


# ----------------------------------------------------------------------------------- Family 3: move_sugar_acyl


def gen_move_sugar_acyl(
    mol: Chem.Mol,
    kmol: Chem.Mol,
    formula_str: str,
    charge: int,
    small_rings: int,
    bad_motifs: tuple[int, int, int],
    sym_ranks: list[int],
    *,
    cap: int = DEFAULT_PER_FAMILY_CAP["move_sugar_acyl"],
) -> list[str]:
    """Family 3: O-glycoside and O-acyl (ester) relocation onto every other free `-OH` oxygen."""
    out: list[str] = []
    seen_out: set[str] = set()
    seen_bond_sym: set[tuple[int, int, str]] = set()

    # Find detachable (movable_root, o_anchor, kind) pairs where bond (movable_root, o_anchor) is acyclic SINGLE
    detach_sites: list[tuple[int, int, int, int, str, frozenset[int], frozenset[int]]] = []
    for b in mol.GetBonds():
        if b.GetBondType() != BondType.SINGLE or b.IsInRing():
            continue
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ai, aj = mol.GetAtomWithIdx(i), mol.GetAtomWithIdx(j)
        for root_idx, o_idx, ra, oa in ((i, j, ai, aj), (j, i, aj, ai)):
            if oa.GetAtomicNum() != 8 or oa.GetFormalCharge() != 0 or oa.GetDegree() != 2 or oa.IsInRing():
                continue
            if ra.GetAtomicNum() != 6 or ra.GetFormalCharge() != 0:
                continue
            # Check if sugar glycosidic bond OR acyl ester bond
            is_sugar = _is_sugar_ring_anomeric(mol, root_idx, o_idx)
            is_acyl = (not is_sugar) and _is_carbonyl_carbon(ra)
            if not (is_sugar or is_acyl):
                continue
            # Verify the other neighbor of o_idx is a carbon (not O-O or anhydride for acyl)
            other_nbs = [nb for nb in oa.GetNeighbors() if nb.GetIdx() != root_idx]
            if len(other_nbs) != 1 or other_nbs[0].GetAtomicNum() != 6:
                continue
            if is_acyl and _is_carbonyl_carbon(other_nbs[0]):
                continue
            comp_root, comp_rest = _split_acyclic_bond(mol, root_idx, o_idx)
            # Avoid vacuous moves where remaining fragment has no other OH
            if len(comp_rest) < 2:
                continue
            kind = "sugar" if is_sugar else "acyl"
            bsym = (sym_ranks[root_idx], sym_ranks[o_idx], kind)
            if bsym in seen_bond_sym:
                continue
            seen_bond_sym.add(bsym)
            # Prioritize smaller/terminal sugar or acyl moves first (most common single-linkage isomer)
            prio = (0 if is_sugar else 1, len(comp_root), root_idx, o_idx)
            detach_sites.append((prio[0], prio[1], root_idx, o_idx, kind, comp_root, comp_rest))

    detach_sites.sort(key=lambda x: (x[0], x[1], x[2], x[3]))

    for _, _, root_idx, o_idx, kind, comp_root, comp_rest in detach_sites:
        if len(out) >= cap:
            break
        # Find every free -OH oxygen in comp_rest (for sugar: alcohols, phenols, AND -COOH; for acyl: alcohols & phenols)
        seen_t_sym: set[int] = set()
        for t in sorted(comp_rest):
            if len(out) >= cap:
                break
            if t == o_idx:
                continue
            ta = mol.GetAtomWithIdx(t)
            if not _is_free_oh(ta):
                continue
            if kind == "acyl" and _is_carboxyl_oh(ta):
                continue
            if sym_ranks[t] in seen_t_sym:
                continue
            seen_t_sym.add(sym_ranks[t])

            rw = Chem.RWMol(kmol)
            rw.RemoveBond(root_idx, o_idx)
            rw.AddBond(root_idx, t, BondType.SINGLE)
            _reset_atom_h(rw.GetAtomWithIdx(o_idx))
            _reset_atom_h(rw.GetAtomWithIdx(t))
            res = _finalize_edit(rw, formula_str, small_rings, bad_motifs, expected_charge=charge)
            if res is not None:
                smi, _ = res
                if smi not in seen_out:
                    seen_out.add(smi)
                    out.append(smi)
    return out


# ----------------------------------------------------------------------------------- Family 4: methyl_transfer


def gen_methyl_transfer(
    mol: Chem.Mol,
    kmol: Chem.Mol,
    formula_str: str,
    charge: int,
    small_rings: int,
    bad_motifs: tuple[int, int, int],
    sym_ranks: list[int],
    *,
    cap: int = DEFAULT_PER_FAMILY_CAP["methyl_transfer"],
) -> list[str]:
    """Family 4: O-/N-/S-/ester-methyl shift (`-OCH3`, `-NCH3`, `-C(=O)OCH3` -> other `-OH`, `-NH`, `-SH`, `-COOH`)."""
    # Find terminal -CH3 bonded to O, N, or S
    donors: list[tuple[int, int]] = []  # (ch3_idx, het_idx)
    seen_d_sym: set[tuple[int, int]] = set()
    for a in mol.GetAtoms():
        if a.GetAtomicNum() != 6 or a.GetFormalCharge() != 0 or a.GetDegree() != 1 or a.GetTotalNumHs() != 3:
            continue
        b = a.GetBonds()[0]
        if b.GetBondType() != BondType.SINGLE:
            continue
        nb = b.GetOtherAtom(a)
        nz = nb.GetAtomicNum()
        if nz not in (7, 8, 16) or nb.GetFormalCharge() != 0:
            continue
        dsym = (sym_ranks[a.GetIdx()], sym_ranks[nb.GetIdx()])
        if dsym in seen_d_sym:
            continue
        seen_d_sym.add(dsym)
        donors.append((a.GetIdx(), nb.GetIdx()))

    if not donors:
        return []

    # Find acceptor heteroatoms: free -OH (incl. -COOH), free -NH/-NH2 (non-charged), free -SH
    acceptors: list[int] = []
    for a in mol.GetAtoms():
        if a.GetFormalCharge() != 0 or a.GetTotalNumHs() < 1:
            continue
        z = a.GetAtomicNum()
        if z == 8 and a.GetDegree() == 1:
            acceptors.append(a.GetIdx())
        elif z == 7 and a.GetDegree() <= 2:
            # Avoid imine =NH unless neutral single/aromatic N
            if all(b.GetBondType() in (BondType.SINGLE, BondType.AROMATIC) for b in a.GetBonds()):
                acceptors.append(a.GetIdx())
        elif z == 16 and a.GetDegree() == 1:
            acceptors.append(a.GetIdx())

    if not acceptors:
        return []

    out: list[str] = []
    seen_out: set[str] = set()
    for ch3_idx, src_idx in donors:
        if len(out) >= cap:
            break
        seen_t_sym: set[int] = set()
        for dst_idx in acceptors:
            if len(out) >= cap:
                break
            if dst_idx == src_idx:
                continue
            if sym_ranks[dst_idx] in seen_t_sym:
                continue
            seen_t_sym.add(sym_ranks[dst_idx])

            rw = Chem.RWMol(kmol)
            rw.RemoveBond(ch3_idx, src_idx)
            rw.AddBond(ch3_idx, dst_idx, BondType.SINGLE)
            _reset_atom_h(rw.GetAtomWithIdx(src_idx))
            _reset_atom_h(rw.GetAtomWithIdx(dst_idx))
            res = _finalize_edit(rw, formula_str, small_rings, bad_motifs, expected_charge=charge)
            if res is not None:
                smi, _ = res
                if smi not in seen_out:
                    seen_out.add(smi)
                    out.append(smi)
    return out


# ----------------------------------------------------------------------------------- Family 5: bond_flip_shift


def _add_if_valid(
    rw: Chem.RWMol,
    formula_str: str,
    charge: int,
    small_rings: int,
    bad_motifs: tuple[int, int, int],
    seen_out: set[str],
    out: list[str],
) -> None:
    res = _finalize_edit(rw, formula_str, small_rings, bad_motifs, expected_charge=charge)
    if res is not None:
        smi, _ = res
        if smi not in seen_out:
            seen_out.add(smi)
            out.append(smi)


def gen_bond_flip_shift(
    mol: Chem.Mol,
    kmol: Chem.Mol,
    formula_str: str,
    charge: int,
    small_rings: int,
    bad_motifs: tuple[int, int, int],
    sym_ranks: list[int],
    *,
    cap: int = DEFAULT_PER_FAMILY_CAP["bond_flip_shift"],
) -> list[str]:
    """Family 5: Ester/lactone/amide flip, allylic C=C shift, C=O<->CH(OH) swap, intra-ring =O<->CH2 shift, pyranose<->furanose."""
    out: list[str] = []
    seen_out: set[str] = set()
    ring_sys = _atom_to_ring_sys(mol)

    # --- 5a. Pyranose <-> Furanose ring isomerization (highest chemical specificity, do first!) ---
    ri = mol.GetRingInfo()
    for ring in ri.AtomRings():
        if len(out) >= cap:
            break
        rlen = len(ring)
        if rlen not in (5, 6):
            continue
        ring_set = set(ring)
        ring_os = [i for i in ring if mol.GetAtomWithIdx(i).GetAtomicNum() == 8]
        ring_cs = [i for i in ring if mol.GetAtomWithIdx(i).GetAtomicNum() == 6]
        if len(ring_os) != 1 or len(ring_cs) != rlen - 1:
            continue
        if any(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            continue
        o_ring = ring_os[0]
        o_ring_a = mol.GetAtomWithIdx(o_ring)
        if o_ring_a.GetFormalCharge() != 0 or o_ring_a.GetDegree() != 2:
            continue
        # Walk ring starting at o_ring in both directions to find (C_anom, ..., C_tail)
        o_nbs = [nb.GetIdx() for nb in o_ring_a.GetNeighbors() if nb.GetIdx() in ring_set]
        if len(o_nbs) != 2:
            continue
        for c_tail, c_anom in ((o_nbs[0], o_nbs[1]), (o_nbs[1], o_nbs[0])):
            if len(out) >= cap:
                break
            # Check c_anom has an exocyclic O (glycosidic or hemiacetal OH)
            ca_atom = mol.GetAtomWithIdx(c_anom)
            if not any(nb.GetAtomicNum() == 8 and nb.GetIdx() not in ring_set for nb in ca_atom.GetNeighbors()):
                continue
            if rlen == 6:
                # Pyranose -> Furanose: c_tail is C5 (bonded to o_ring and C4 in ring)
                # Find C4 in ring bonded to c_tail (not o_ring)
                c4_list = [nb.GetIdx() for nb in mol.GetAtomWithIdx(c_tail).GetNeighbors() if nb.GetIdx() in ring_set and nb.GetIdx() != o_ring]
                if len(c4_list) != 1:
                    continue
                c4 = c4_list[0]
                # C4 must carry a free -OH (o4)
                o4_list = [nb.GetIdx() for nb in mol.GetAtomWithIdx(c4).GetNeighbors() if nb.GetIdx() not in ring_set and _is_free_oh(nb)]
                if not o4_list:
                    continue
                o4 = o4_list[0]
                # c_tail must be CH2 (pentopyranose) OR CH-CH2O (hexopyranose)
                ct_a = mol.GetAtomWithIdx(c_tail)
                ct_exo = [nb for nb in ct_a.GetNeighbors() if nb.GetIdx() not in ring_set]
                is_pent = (len(ct_exo) == 0 and ct_a.GetTotalNumHs() == 2)
                is_hex = (len(ct_exo) == 1 and ct_exo[0].GetAtomicNum() == 6 and ct_a.GetTotalNumHs() == 1)
                if not (is_pent or is_hex):
                    continue
                try:
                    rw = Chem.RWMol(kmol)
                    if rw.GetBondBetweenAtoms(o_ring, c_tail) is None or rw.GetBondBetweenAtoms(c4, o4) is None:
                        continue
                    rw.RemoveBond(o_ring, c_tail)
                    rw.RemoveBond(c4, o4)
                    if (
                        o_ring == c4
                        or c_tail == o4
                        or rw.GetBondBetweenAtoms(o_ring, c4) is not None
                        or rw.GetBondBetweenAtoms(c_tail, o4) is not None
                    ):
                        continue
                    rw.AddBond(o_ring, c4, BondType.SINGLE)
                    rw.AddBond(c_tail, o4, BondType.SINGLE)
                    for idx_r in (o_ring, c_tail, c4, o4):
                        _reset_atom_h(rw.GetAtomWithIdx(idx_r))
                except Exception:  # noqa: BLE001
                    continue
                _add_if_valid(rw, formula_str, charge, small_rings, bad_motifs, seen_out, out)
            else:
                # rlen == 5: Furanose -> Pyranose: c_tail is C4 carrying exocyclic C5 with a free -OH (o5)
                ct_a = mol.GetAtomWithIdx(c_tail)
                ct_exo_c = [nb for nb in ct_a.GetNeighbors() if nb.GetIdx() not in ring_set and nb.GetAtomicNum() == 6]
                if len(ct_exo_c) != 1:
                    continue
                c5 = ct_exo_c[0].GetIdx()
                c5_a = mol.GetAtomWithIdx(c5)
                if c5_a.IsInRing() or any(b.GetBondType() != BondType.SINGLE for b in c5_a.GetBonds()):
                    continue
                o5_list = [nb.GetIdx() for nb in c5_a.GetNeighbors() if _is_free_oh(nb)]
                if not o5_list:
                    continue
                o5 = o5_list[0]
                try:
                    rw = Chem.RWMol(kmol)
                    if rw.GetBondBetweenAtoms(o_ring, c_tail) is None or rw.GetBondBetweenAtoms(c5, o5) is None:
                        continue
                    rw.RemoveBond(o_ring, c_tail)
                    rw.RemoveBond(c5, o5)
                    if (
                        o_ring == c5
                        or c_tail == o5
                        or rw.GetBondBetweenAtoms(o_ring, c5) is not None
                        or rw.GetBondBetweenAtoms(c_tail, o5) is not None
                    ):
                        continue
                    rw.AddBond(o_ring, c5, BondType.SINGLE)
                    rw.AddBond(c_tail, o5, BondType.SINGLE)
                    for idx_r in (o_ring, c_tail, c5, o5):
                        _reset_atom_h(rw.GetAtomWithIdx(idx_r))
                except Exception:  # noqa: BLE001
                    continue
                _add_if_valid(rw, formula_str, charge, small_rings, bad_motifs, seen_out, out)

    # --- 5b. Ester / lactone / amide orientation flip: A - C(=O) - X - B <-> A - X - C(=O) - B ---
    for b in mol.GetBonds():
        if len(out) >= cap:
            break
        if b.GetBondType() != BondType.SINGLE:
            continue
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ai, aj = mol.GetAtomWithIdx(i), mol.GetAtomWithIdx(j)
        for c_idx, x_idx, ca, xa in ((i, j, ai, aj), (j, i, aj, ai)):
            if not _is_carbonyl_carbon(ca) or ca.GetFormalCharge() != 0:
                continue
            xz = xa.GetAtomicNum()
            if xa.GetFormalCharge() != 0:
                continue
            if xz == 8 and xa.GetDegree() == 2:
                pass  # ester or lactone
            elif xz == 7 and xa.GetDegree() == 2:
                pass  # secondary amide / lactam
            else:
                continue
            # Neighbor A of C(=O) (other than =O and X) and neighbor B of X (other than C(=O))
            a_nbs = [
                nb.GetIdx()
                for nb in ca.GetNeighbors()
                if nb.GetIdx() != x_idx
                and not (nb.GetAtomicNum() == 8 and mol.GetBondBetweenAtoms(c_idx, nb.GetIdx()).GetBondType() == BondType.DOUBLE)
            ]
            b_nbs = [nb.GetIdx() for nb in xa.GetNeighbors() if nb.GetIdx() != c_idx]
            if len(a_nbs) != 1 or len(b_nbs) != 1:
                continue
            a_idx, b_idx = a_nbs[0], b_nbs[0]
            if a_idx == b_idx:
                continue
            aa, ba = mol.GetAtomWithIdx(a_idx), mol.GetAtomWithIdx(b_idx)
            if aa.GetAtomicNum() != 6 or ba.GetAtomicNum() != 6:
                continue
            if _is_carbonyl_carbon(aa) or _is_carbonyl_carbon(ba):
                continue
            try:
                rw = Chem.RWMol(kmol)
                if rw.GetBondBetweenAtoms(a_idx, c_idx) is None or rw.GetBondBetweenAtoms(x_idx, b_idx) is None:
                    continue
                rw.RemoveBond(a_idx, c_idx)
                rw.RemoveBond(x_idx, b_idx)
                if (
                    rw.GetBondBetweenAtoms(a_idx, x_idx) is not None
                    or rw.GetBondBetweenAtoms(c_idx, b_idx) is not None
                ):
                    continue
                rw.AddBond(a_idx, x_idx, BondType.SINGLE)
                rw.AddBond(c_idx, b_idx, BondType.SINGLE)
                for idx_r in (a_idx, b_idx, c_idx, x_idx):
                    _reset_atom_h(rw.GetAtomWithIdx(idx_r))
            except Exception:  # noqa: BLE001
                continue
            _add_if_valid(rw, formula_str, charge, small_rings, bad_motifs, seen_out, out)

    # --- 5c. Intra-ring / same-ring-system carbonyl `=O <-> CH2` shift (hits lactone flips like #1 & oxo-isomers!) ---
    carbonyl_sites: list[tuple[int, int, bool, int]] = []  # (c_idx, o_dbl_idx, is_lactone, rsys)
    for a in mol.GetAtoms():
        if not a.IsInRing() or not _is_carbonyl_carbon(a) or a.GetFormalCharge() != 0:
            continue
        o_dbl = None
        is_lactone = False
        has_bad_nb = False
        for b in a.GetBonds():
            nb = b.GetOtherAtom(a)
            if b.GetBondType() == BondType.DOUBLE and nb.GetAtomicNum() == 8 and nb.GetDegree() == 1:
                o_dbl = nb.GetIdx()
            elif nb.GetAtomicNum() == 8 and b.IsInRing():
                is_lactone = True
            elif nb.GetAtomicNum() != 6:
                has_bad_nb = True
        if o_dbl is not None and not has_bad_nb:
            carbonyl_sites.append((a.GetIdx(), o_dbl, is_lactone, ring_sys.get(a.GetIdx(), -1)))

    if carbonyl_sites:
        # Collect ring CH2 carbons
        ring_ch2: list[tuple[int, int]] = []
        for a in mol.GetAtoms():
            if (
                a.IsInRing()
                and a.GetAtomicNum() == 6
                and not a.GetIsAromatic()
                and a.GetFormalCharge() == 0
                and a.GetDegree() == 2
                and a.GetTotalNumHs() == 2
            ):
                ring_ch2.append((a.GetIdx(), ring_sys.get(a.GetIdx(), -1)))

        atom_rings_map: dict[int, list[frozenset[int]]] = {}
        for r in ri.AtomRings():
            fr = frozenset(r)
            for idx in fr:
                atom_rings_map.setdefault(idx, []).append(fr)

        seen_co_sym: set[tuple[int, int]] = set()
        for c_idx, o_dbl, is_lactone, rs_c in carbonyl_sites:
            if len(out) >= cap:
                break
            c_rings = atom_rings_map.get(c_idx, [])
            for ch2_idx, rs_t in ring_ch2:
                if len(out) >= cap:
                    break
                if ch2_idx == c_idx or rs_t != rs_c:
                    continue
                same_ring = any(ch2_idx in r for r in c_rings)
                # For lactone C=O, move only within the same ring (e.g., to the other side of lactone O)
                if is_lactone and not same_ring:
                    continue
                key_sym = (sym_ranks[c_idx], sym_ranks[ch2_idx])
                if key_sym in seen_co_sym:
                    continue
                seen_co_sym.add(key_sym)
                rw = Chem.RWMol(kmol)
                rw.RemoveBond(c_idx, o_dbl)
                rw.AddBond(ch2_idx, o_dbl, BondType.DOUBLE)
                _reset_atom_h(rw.GetAtomWithIdx(c_idx))
                _reset_atom_h(rw.GetAtomWithIdx(ch2_idx))
                _reset_atom_h(rw.GetAtomWithIdx(o_dbl))
                _add_if_valid(rw, formula_str, charge, small_rings, bad_motifs, seen_out, out)

    # --- 5d. Carbonyl / hydroxyl swap (`C(=O)...CH(OH) <-> CH(OH)...C(=O)`) ---
    ketones: list[tuple[int, int]] = []  # (c_idx, o_dbl_idx)
    alcohols: list[tuple[int, int]] = []  # (c_idx, oh_idx)
    for a in mol.GetAtoms():
        if a.GetAtomicNum() != 6 or a.GetFormalCharge() != 0 or a.GetIsAromatic():
            continue
        if _is_carbonyl_carbon(a):
            # Pure ketone or aldehyde (no O/N/S single-bond neighbors -> don't break esters/amides/acids)
            nbs = a.GetNeighbors()
            o_dbl = [nb.GetIdx() for nb in nbs if nb.GetAtomicNum() == 8 and mol.GetBondBetweenAtoms(a.GetIdx(), nb.GetIdx()).GetBondType() == BondType.DOUBLE]
            other = [nb for nb in nbs if nb.GetIdx() not in o_dbl]
            if len(o_dbl) == 1 and all(nb.GetAtomicNum() == 6 for nb in other):
                ketones.append((a.GetIdx(), o_dbl[0]))
        elif a.GetTotalNumHs() >= 1 and all(b.GetBondType() == BondType.SINGLE for b in a.GetBonds()):
            ohs = [nb.GetIdx() for nb in a.GetNeighbors() if _is_free_oh(nb)]
            if len(ohs) == 1:
                alcohols.append((a.GetIdx(), ohs[0]))

    if ketones and alcohols:
        dm = Chem.GetDistanceMatrix(mol)
        seen_kh_sym: set[tuple[int, int]] = set()
        for ck, ok in ketones:
            if len(out) >= cap:
                break
            rs_k = ring_sys.get(ck, -1)
            for ca_i, oa_i in alcohols:
                if len(out) >= cap:
                    break
                if ca_i == ck:
                    continue
                same_rs = (rs_k >= 0 and ring_sys.get(ca_i, -2) == rs_k)
                if not same_rs and dm[ck, ca_i] > 6.0:
                    continue
                ksym = (sym_ranks[ck], sym_ranks[ca_i])
                if ksym in seen_kh_sym:
                    continue
                seen_kh_sym.add(ksym)
                rw = Chem.RWMol(kmol)
                rw.GetBondBetweenAtoms(ck, ok).SetBondType(BondType.SINGLE)
                rw.GetBondBetweenAtoms(ca_i, oa_i).SetBondType(BondType.DOUBLE)
                for idx_r in (ck, ok, ca_i, oa_i):
                    _reset_atom_h(rw.GetAtomWithIdx(idx_r))
                _add_if_valid(rw, formula_str, charge, small_rings, bad_motifs, seen_out, out)

    # --- 5e. Local allylic `C=C` shift (`C1=C2-C3(H) -> C1(H)-C2=C3`) on non-aromatic carbons ---
    seen_allyl_sym: set[tuple[int, int, int]] = set()
    for b in mol.GetBonds():
        if len(out) >= cap:
            break
        if b.GetBondType() != BondType.DOUBLE or b.GetIsAromatic():
            continue
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ai, aj = mol.GetAtomWithIdx(i), mol.GetAtomWithIdx(j)
        if ai.GetAtomicNum() != 6 or aj.GetAtomicNum() != 6 or ai.GetIsAromatic() or aj.GetIsAromatic():
            continue
        if ai.GetFormalCharge() != 0 or aj.GetFormalCharge() != 0:
            continue
        for c1, c2 in ((i, j), (j, i)):
            if len(out) >= cap:
                break
            c2a = mol.GetAtomWithIdx(c2)
            for nb in c2a.GetNeighbors():
                c3 = nb.GetIdx()
                if c3 == c1:
                    continue
                b23 = mol.GetBondBetweenAtoms(c2, c3)
                if b23.GetBondType() != BondType.SINGLE or nb.GetAtomicNum() != 6 or nb.GetIsAromatic():
                    continue
                if nb.GetFormalCharge() != 0 or nb.GetTotalNumHs() < 1:
                    continue
                # Avoid creating enols or vinyl heteroatoms unless already present? Allow standard C=C shifts
                if any(b3.GetBondType() != BondType.SINGLE for b3 in nb.GetBonds()):
                    continue
                asym = (sym_ranks[c1], sym_ranks[c2], sym_ranks[c3])
                if asym in seen_allyl_sym:
                    continue
                seen_allyl_sym.add(asym)
                rw = Chem.RWMol(kmol)
                rw.GetBondBetweenAtoms(c1, c2).SetBondType(BondType.SINGLE)
                rw.GetBondBetweenAtoms(c2, c3).SetBondType(BondType.DOUBLE)
                for idx_r in (c1, c2, c3):
                    _reset_atom_h(rw.GetAtomWithIdx(idx_r))
                _add_if_valid(rw, formula_str, charge, small_rings, bad_motifs, seen_out, out)

    return out


# ----------------------------------------------------------------------------------- Family 6: move_ring_link


def gen_move_ring_link(
    mol: Chem.Mol,
    kmol: Chem.Mol,
    formula_str: str,
    charge: int,
    small_rings: int,
    bad_motifs: tuple[int, int, int],
    sym_ranks: list[int],
    *,
    cap: int = DEFAULT_PER_FAMILY_CAP["move_ring_link"],
) -> list[str]:
    """Family 6: Inter-ring single-bond attachment shift (direct `ringA-ringB` AND 1-atom `ringA-X-ringB`)."""
    ring_sys = _atom_to_ring_sys(mol)
    if not ring_sys:
        return []

    out: list[str] = []
    seen_out: set[str] = set()

    # Collect (anchor_in_ring, moving_atom_outside_ring, comp_anchor, priority)
    # Priority 0: direct ring-ring single bond (e.g. flavone<->isoflavone, biaryl, C-glycoside)
    # Priority 1: 1-atom ring-linker-ring bond (ringA - X - ringB, X in {O, CH2, C(=O), NH, S})
    links: list[tuple[int, int, int, frozenset[int]]] = []
    seen_link_sym: set[tuple[int, int]] = set()

    for b in mol.GetBonds():
        if b.GetBondType() != BondType.SINGLE or b.IsInRing():
            continue
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ai, aj = mol.GetAtomWithIdx(i), mol.GetAtomWithIdx(j)
        if ai.IsInRing() and aj.IsInRing():
            ci, cj = _split_acyclic_bond(mol, i, j)
            for u, v, cu in ((i, j, ci), (j, i, cj)):
                if mol.GetAtomWithIdx(u).GetFormalCharge() != 0:
                    continue
                lsym = (sym_ranks[u], sym_ranks[v])
                if lsym not in seen_link_sym:
                    seen_link_sym.add(lsym)
                    links.append((0, u, v, cu))

    # 1-atom acyclic linkers X between two ring atoms
    for x in mol.GetAtoms():
        if x.IsInRing() or x.GetFormalCharge() != 0:
            continue
        xz = x.GetAtomicNum()
        deg = x.GetDegree()
        valid_linker = False
        if xz in (7, 8, 16) and deg == 2:
            valid_linker = True
        elif xz == 6 and deg == 2 and all(b.GetBondType() == BondType.SINGLE for b in x.GetBonds()):
            valid_linker = True
        elif xz == 6 and deg == 3 and _is_carbonyl_carbon(x):
            valid_linker = True
        if not valid_linker:
            continue
        ring_nbs = [
            nb.GetIdx()
            for nb in x.GetNeighbors()
            if nb.IsInRing() and mol.GetBondBetweenAtoms(x.GetIdx(), nb.GetIdx()).GetBondType() == BondType.SINGLE
        ]
        if len(ring_nbs) != 2:
            continue
        r1, r2 = ring_nbs
        if ring_sys.get(r1, -1) == ring_sys.get(r2, -2):
            continue  # same ring system -> linker would be in a ring anyway
        x_idx = x.GetIdx()
        for u in (r1, r2):
            if mol.GetAtomWithIdx(u).GetFormalCharge() != 0:
                continue
            cu, _ = _split_acyclic_bond(mol, u, x_idx)
            lsym = (sym_ranks[u], sym_ranks[x_idx])
            if lsym not in seen_link_sym:
                seen_link_sym.add(lsym)
                links.append((1, u, x_idx, cu))

    links.sort(key=lambda item: (item[0], item[1], item[2]))

    for _, u, v, cu in links:
        if len(out) >= cap:
            break
        rs_u = ring_sys.get(u, -1)
        if rs_u < 0:
            continue
        vz = mol.GetAtomWithIdx(v).GetAtomicNum()
        seen_t_sym: set[int] = set()
        # Move attachment point `u` to every other H-bearing ring carbon in `u`'s ring system
        for t in sorted(cu):
            if len(out) >= cap:
                break
            if t == u or ring_sys.get(t, -2) != rs_u:
                continue
            ta = mol.GetAtomWithIdx(t)
            if ta.GetAtomicNum() != 6 or ta.GetFormalCharge() != 0 or ta.GetTotalNumHs() < 1:
                continue
            if vz != 6 and _is_carbonyl_carbon(ta):
                continue
            if sym_ranks[t] in seen_t_sym:
                continue
            seen_t_sym.add(sym_ranks[t])
            rw = Chem.RWMol(kmol)
            rw.RemoveBond(u, v)
            rw.AddBond(t, v, BondType.SINGLE)
            _reset_atom_h(rw.GetAtomWithIdx(u))
            _reset_atom_h(rw.GetAtomWithIdx(t))
            _add_if_valid(rw, formula_str, charge, small_rings, bad_motifs, seen_out, out)

    return out


# ----------------------------------------------------------------------------------- Family dispatch & aggregation

_FAMILY_FUNCS = {
    "move_sub": gen_move_sub,
    "swap_subs": gen_swap_subs,
    "move_sugar_acyl": gen_move_sugar_acyl,
    "methyl_transfer": gen_methyl_transfer,
    "bond_flip_shift": gen_bond_flip_shift,
    "move_ring_link": gen_move_ring_link,
}


def _verify_one_key(item: tuple[str, int]) -> tuple[tuple[str, int], str | None]:
    smi, expected_fk = item
    nf = structures.neutral_form(smi)
    if nf.drop is not None or int(nf.formula_key) != expected_fk or nf.smiles is None:
        return item, None
    return item, structures.competition_key(nf.smiles)


def _verify_key_chunk(chunk: list[tuple[str, int]]) -> list[tuple[tuple[str, int], str | None]]:
    return [_verify_one_key(item) for item in chunk]


def resolve_exact_keys(
    pairs: Sequence[tuple[str, int]],
    *,
    workers: int = 1,
) -> dict[tuple[str, int], str | None]:
    """Resolve exact `(smiles, expected_formula_key) -> competition_key | None`.

    When `workers > 1`, schedules unique `(smiles, formula_key)` tasks in LPT order
    (longest SMILES first) across a `spawn` `ProcessPoolExecutor` so rare `>12s` polyphenols
    start immediately on dedicated workers without tail-stalling shorter molecules.
    """
    uniq = sorted({(str(s), int(fk)) for s, fk in pairs}, key=lambda x: (-len(x[0]), x[0], x[1]))
    if not uniq:
        return {}
    procs = max(1, int(workers))
    try:
        from pipeline import fast_chem

        if fast_chem.is_available():
            resolved: dict[tuple[str, int], str | None] = {}
            valid_items: list[tuple[str, int]] = []
            valid_smis: list[str] = []
            for item in uniq:
                smi, expected_fk = item
                nf = structures.neutral_form(smi)
                if nf.drop is not None or int(nf.formula_key) != expected_fk or nf.smiles is None:
                    resolved[item] = None
                else:
                    valid_items.append(item)
                    valid_smis.append(nf.smiles)
            if valid_smis:
                nt = fast_chem.default_n_threads(procs if procs > 1 else None)
                ckeys = structures.batch_competition_keys(valid_smis, n_threads=nt)
                for item, ck in zip(valid_items, ckeys):
                    resolved[item] = ck
            return resolved
    except Exception:  # noqa: BLE001
        pass
    if procs <= 1 or len(uniq) < 4 or not _can_spawn():
        return {item: ckey for item, ckey in (_verify_one_key(u) for u in uniq)}

    n_workers = min(procs, len(uniq))
    # Submit longest SMILES individually (size 1) for dynamic LPT load balancing; chunk shorter tail
    n_single = min(len(uniq), n_workers * 8)
    tasks: list[list[tuple[str, int]]] = [[u] for u in uniq[:n_single]]
    rem = uniq[n_single:]
    if rem:
        chunk_sz = max(1, min(16, (len(rem) + n_workers * 8 - 1) // (n_workers * 8)))
        for i in range(0, len(rem), chunk_sz):
            tasks.append(rem[i : i + chunk_sz])

    resolved: dict[tuple[str, int], str | None] = {}
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=get_context("spawn"),
        initializer=_init_worker,
    ) as ex:
        futs = [ex.submit(_verify_key_chunk, ch) for ch in tasks]
        for fut in as_completed(futs):
            for item, ckey in fut.result():
                resolved[item] = ckey
    return resolved


def verify_exact_keys(
    candidates: Sequence[RegioCandidate],
    exclude_keys: set[str] | frozenset[str] | None = None,
    *,
    workers: int = 1,
) -> list[RegioCandidate]:
    """Verify exact `structures.neutral_form` and `structures.competition_key`, deduplicate by
    exact competition key, and strictly exclude `exclude_keys`.

    Useful in two-stage pipelines: generate full candidate pools with `key_mode="plain_ik14"`,
    pre-filter with fast contrastive rankers (`ens4_AB_ema`), and call `verify_exact_keys` on the
    retained shortlist so every candidate entering expensive simulators is 100% exact-key verified.
    When `workers > 1`, uses LPT (longest SMILES first) parallel scheduling and restores exact
    deterministic input order on return (bit-exact with `workers=1`).
    """
    if not candidates:
        return []
    excl = frozenset(exclude_keys) if exclude_keys else frozenset()
    key_map = resolve_exact_keys([(c.smiles, int(c.formula_key)) for c in candidates], workers=workers)
    by_ckey: dict[str, dict] = {}
    order_keys: list[str] = []
    for c in candidates:
        ckey = key_map.get((c.smiles, int(c.formula_key)))
        if ckey is None or ckey in excl:
            continue
        agg = by_ckey.get(ckey)
        if agg is None:
            order_keys.append(ckey)
            by_ckey[ckey] = {
                "smiles": c.smiles,
                "formula_key": int(c.formula_key),
                "families": set(c.families),
                "seed_ranks": set(c.seed_ranks),
                "n_routes": int(c.n_routes),
                "min_seed_rank": int(c.min_seed_rank),
                "best_seed_score": float(c.best_seed_score),
            }
        else:
            agg["families"].update(c.families)
            agg["seed_ranks"].update(c.seed_ranks)
            agg["n_routes"] += int(c.n_routes)
            if int(c.min_seed_rank) < agg["min_seed_rank"]:
                agg["min_seed_rank"] = int(c.min_seed_rank)
                agg["smiles"] = c.smiles
            if float(c.best_seed_score) > agg["best_seed_score"]:
                agg["best_seed_score"] = float(c.best_seed_score)

    return [
        RegioCandidate(
            smiles=by_ckey[ck]["smiles"],
            competition_key=ck,
            formula_key=by_ckey[ck]["formula_key"],
            families=tuple(sorted(by_ckey[ck]["families"])),
            seed_ranks=tuple(sorted(by_ckey[ck]["seed_ranks"])),
            n_routes=by_ckey[ck]["n_routes"],
            min_seed_rank=by_ckey[ck]["min_seed_rank"],
            best_seed_score=by_ckey[ck]["best_seed_score"],
        )
        for ck in order_keys
    ]


def generate_from_seeds(
    seeds: Sequence[SeedCandidate],
    *,
    exclude_keys: set[str] | frozenset[str] | None = None,
    families: Sequence[str] = EDIT_FAMILIES,
    per_family_cap: dict[str, int] | None = None,
    max_candidates: int | None = DEFAULT_MAX_CANDIDATES,
    pre_key_cap: int | None = DEFAULT_PRE_KEY_CAP,
    key_mode: str = "exact",
) -> list[RegioCandidate]:
    """Generate exact-formula novel regioisomers from a molecule's Top-K known seeds.

    Parameters
    ----------
    seeds : sequence of `SeedCandidate` (ordered by known rank, e.g. Top-5 from `wave_d_s4`).
    exclude_keys : set of known `competition_key`s to strictly exclude (typically all known index
        keys for the seed formula(s), minus deleted answers in held-out Condition B benchmarks).
    families : subset/order of `EDIT_FAMILIES` to apply.
    per_family_cap : optional per-family per-seed candidate cap dict.
    max_candidates : optional cap on final deduplicated `RegioCandidate` count (None = uncapped).
    pre_key_cap : optional cap on unique plain-InChIKey14 candidates passed to
        `structures.competition_key` when `key_mode="exact"` (None = uncapped).
    key_mode : `"exact"` (default; verifies every emitted candidate via `structures.neutral_form`
        and exact `structures.competition_key`) or `"plain_ik14"` (fast pre-filter mode for feeding
        directly into contrastive pre-ranking followed by `verify_exact_keys`).

    Returns
    -------
    Deterministically sorted list of verified `RegioCandidate` instances.
    """
    if key_mode not in KEY_MODES:
        raise ValueError(f"unknown key_mode {key_mode!r}; expected one of {KEY_MODES}")
    fam_list = tuple(families)
    bad_f = [f for f in fam_list if f not in EDIT_FAMILY_SET]
    if bad_f:
        raise ValueError(f"unknown edit families {bad_f}; expected subset of {EDIT_FAMILIES}")
    caps = {**DEFAULT_PER_FAMILY_CAP, **(per_family_cap or {})}
    excl = frozenset(exclude_keys) if exclude_keys else frozenset()

    # Map canonical stereo-stripped SMILES -> accumulated provenance before InChIKey pass
    # entry: [fk, set_of_families, set_of_seed_ranks, set_of_(seed_rank, family), min_rank, best_score]
    by_smi: dict[str, list] = {}
    seed_canon_smis: set[str] = set()

    for seed in seeds:
        prep = _prepare_seed(seed.smiles)
        if prep is None:
            continue
        mol, kmol, formula_str, charge, small_rings, bad_motifs, sym_ranks = prep
        nf = structures.neutral_form(seed.smiles)
        if nf.drop is not None:
            continue
        seed_fk = int(nf.formula_key)
        if seed.formula_key and int(seed.formula_key) != seed_fk:
            # Guard against mismatched caller metadata
            continue
        s_canon = Chem.MolToSmiles(mol, canonical=True)
        seed_canon_smis.add(s_canon)

        for fam in fam_list:
            fn = _FAMILY_FUNCS[fam]
            cands = fn(
                mol,
                kmol,
                formula_str,
                charge,
                small_rings,
                bad_motifs,
                sym_ranks,
                cap=int(caps[fam]),
            )
            for smi in cands:
                if smi == s_canon:
                    continue
                rec = by_smi.get(smi)
                if rec is None:
                    by_smi[smi] = [
                        seed_fk,
                        {fam},
                        {int(seed.rank)},
                        {(int(seed.rank), fam)},
                        int(seed.rank),
                        float(seed.score),
                    ]
                else:
                    # Only merge routes for identical formula_key
                    if rec[0] != seed_fk:
                        continue
                    rec[1].add(fam)
                    rec[2].add(int(seed.rank))
                    rec[3].add((int(seed.rank), fam))
                    if int(seed.rank) < rec[4]:
                        rec[4] = int(seed.rank)
                    if float(seed.score) > rec[5]:
                        rec[5] = float(seed.score)

    # Drop any generated SMILES identical to one of the input seeds
    for s_c in seed_canon_smis:
        by_smi.pop(s_c, None)

    if not by_smi:
        return []

    # Pass 1: fast plain InChIKey14 deduplication & pre-filter against exclude_keys
    by_plain: dict[str, dict] = {}
    for smi in sorted(by_smi):
        rec = by_smi[smi]
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        try:
            ik14 = Chem.MolToInchiKey(m)[:14]
        except Exception:  # noqa: BLE001
            ik14 = ""
        if not ik14 or (excl and ik14 in excl):
            continue
        cur = by_plain.get(ik14)
        if cur is None:
            by_plain[ik14] = {
                "smiles": smi,
                "ik14": ik14,
                "formula_key": rec[0],
                "families": set(rec[1]),
                "seed_ranks": set(rec[2]),
                "routes": set(rec[3]),
                "min_seed_rank": rec[4],
                "best_seed_score": rec[5],
            }
        else:
            if cur["formula_key"] != rec[0]:
                continue
            cur["families"].update(rec[1])
            cur["seed_ranks"].update(rec[2])
            cur["routes"].update(rec[3])
            if rec[4] < cur["min_seed_rank"]:
                cur["min_seed_rank"] = rec[4]
                cur["smiles"] = smi
            if rec[5] > cur["best_seed_score"]:
                cur["best_seed_score"] = rec[5]

    if not by_plain:
        return []

    # Deterministic priority order: route convergence -> distinct seeds -> best seed rank -> family specificity
    ranked_plain = sorted(
        by_plain.values(),
        key=lambda a: (
            -len(a["routes"]),
            -len(a["seed_ranks"]),
            a["min_seed_rank"],
            min(_FAMILY_PRIORITY[f] for f in a["families"]),
            -round(a["best_seed_score"], 6),
            a["smiles"],
        ),
    )

    if key_mode == "plain_ik14":
        out_fast = [
            RegioCandidate(
                smiles=a["smiles"],
                competition_key=a["ik14"],
                formula_key=a["formula_key"],
                families=tuple(sorted(a["families"])),
                seed_ranks=tuple(sorted(a["seed_ranks"])),
                n_routes=len(a["routes"]),
                min_seed_rank=a["min_seed_rank"],
                best_seed_score=a["best_seed_score"],
            )
            for a in ranked_plain
        ]
        if max_candidates is not None and max_candidates > 0 and len(out_fast) > max_candidates:
            out_fast = out_fast[: int(max_candidates)]
        return out_fast

    if pre_key_cap is not None and pre_key_cap > 0 and len(ranked_plain) > pre_key_cap:
        ranked_plain = ranked_plain[: int(pre_key_cap)]

    # Pass 2: exact structures.neutral_form + structures.competition_key verification & dedup
    by_ckey: dict[str, dict] = {}
    for a in ranked_plain:
        smi = a["smiles"]
        seed_fk = a["formula_key"]
        nf = structures.neutral_form(smi)
        if nf.drop is not None or int(nf.formula_key) != seed_fk or nf.smiles is None:
            continue
        ckey = structures.competition_key(nf.smiles)
        if ckey is None or ckey in excl:
            continue
        agg = by_ckey.get(ckey)
        if agg is None:
            by_ckey[ckey] = {
                "smiles": smi,
                "formula_key": seed_fk,
                "families": set(a["families"]),
                "seed_ranks": set(a["seed_ranks"]),
                "routes": set(a["routes"]),
                "min_seed_rank": a["min_seed_rank"],
                "best_seed_score": a["best_seed_score"],
            }
        else:
            agg["families"].update(a["families"])
            agg["seed_ranks"].update(a["seed_ranks"])
            agg["routes"].update(a["routes"])
            if a["min_seed_rank"] < agg["min_seed_rank"]:
                agg["min_seed_rank"] = a["min_seed_rank"]
                agg["smiles"] = smi
            if a["best_seed_score"] > agg["best_seed_score"]:
                agg["best_seed_score"] = a["best_seed_score"]

    out = [
        RegioCandidate(
            smiles=agg["smiles"],
            competition_key=ckey,
            formula_key=agg["formula_key"],
            families=tuple(sorted(agg["families"])),
            seed_ranks=tuple(sorted(agg["seed_ranks"])),
            n_routes=len(agg["routes"]),
            min_seed_rank=agg["min_seed_rank"],
            best_seed_score=agg["best_seed_score"],
        )
        for ckey, agg in by_ckey.items()
    ]

    # Deterministic final ranking: route convergence -> distinct seeds -> best seed rank -> family specificity -> key
    out.sort(
        key=lambda c: (
            -c.n_routes,
            -len(c.seed_ranks),
            c.min_seed_rank,
            min(_FAMILY_PRIORITY[f] for f in c.families),
            -round(c.best_seed_score, 6),
            c.competition_key,
        )
    )
    if max_candidates is not None and max_candidates > 0 and len(out) > max_candidates:
        out = out[: int(max_candidates)]
    return out


# ----------------------------------------------------------------------------------- Parallel batch generation


def _can_spawn() -> bool:
    import sys
    main_mod = sys.modules.get("__main__")
    main_file = getattr(main_mod, "__file__", None)
    return bool(isinstance(main_file, str) and main_file and os.path.isfile(main_file))


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    RDLogger.DisableLog("rdApp.*")


def _run_chunk(args):
    chunk, families, per_family_cap, max_candidates, pre_key_cap, key_mode = args
    res = {}
    for mid, seeds, excl in chunk:
        res[mid] = generate_from_seeds(
            seeds,
            exclude_keys=excl,
            families=families,
            per_family_cap=per_family_cap,
            max_candidates=max_candidates,
            pre_key_cap=pre_key_cap,
            key_mode=key_mode,
        )
    return res


def generate_batch(
    items: Sequence[tuple[str, Sequence[SeedCandidate], frozenset[str] | set[str] | None]],
    *,
    families: Sequence[str] = EDIT_FAMILIES,
    per_family_cap: dict[str, int] | None = None,
    max_candidates: int | None = DEFAULT_MAX_CANDIDATES,
    pre_key_cap: int | None = DEFAULT_PRE_KEY_CAP,
    key_mode: str = "exact",
    processes: int = 1,
) -> dict[str, list[RegioCandidate]]:
    """Parallel batch generation over `(molecule_id, seeds, exclude_keys)` items."""
    if not items:
        return {}
    procs = max(1, int(processes))
    if procs <= 1 or len(items) < 8 or not _can_spawn():
        return {
            mid: generate_from_seeds(
                seeds,
                exclude_keys=excl,
                families=families,
                per_family_cap=per_family_cap,
                max_candidates=max_candidates,
                pre_key_cap=pre_key_cap,
                key_mode=key_mode,
            )
            for mid, seeds, excl in items
        }
    n_workers = min(procs, len(items))
    # LPT order: longest total seed SMILES first so heavy glycosides start immediately
    ordered = sorted(
        items,
        key=lambda it: (-sum(len(s.smiles) for s in it[1]), it[0]),
    )
    n_single = min(len(ordered), n_workers * 4)
    chunks: list[list] = [[it] for it in ordered[:n_single]]
    rem = ordered[n_single:]
    if rem:
        chunk_sz = max(1, (len(rem) + n_workers * 4 - 1) // (n_workers * 4))
        for i in range(0, len(rem), chunk_sz):
            chunks.append(list(rem[i : i + chunk_sz]))
    merged: dict[str, list[RegioCandidate]] = {}
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=get_context("spawn"),
        initializer=_init_worker,
    ) as ex:
        futs = [
            ex.submit(_run_chunk, (ch, families, per_family_cap, max_candidates, pre_key_cap, key_mode))
            for ch in chunks
        ]
        for fut in as_completed(futs):
            merged.update(fut.result())
    return {mid: merged[mid] for mid, _, _ in items}
