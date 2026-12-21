"""Stereo-free Hierarchical 4-Level (Depth 0..3) Fragmentation-DAG Physics Engine for `SubDAG-512`.

100% pure-RDKit (zero `_fast_chem_native` dependency, zero pickle), 100% stereo-free
(`strip_stereo` canonicalization -> exact bit-identical tensors, `P3 stereo == 0.0`):

  - **Depth 0 (Node 0):** Intact precursor molecule.
  - **Depth 1:** Priority 1-bond acyclic cleavages (lability-tiered: glycosidic/acetal >
    ester/amide/phosphate/sulfate > C-O/C-N/C-S > allylic/benzylic > C-C), priority 2-bond
    single-ring cleavages (RDA / cross-ring / macrocycles `rlen <= 18`), and 36 chemistry-checked
    parent small/multi-step/glycoside neutral losses.
  - **Depth 2 (directed `parent -> child` DAG edges from Depth 1):**
      * 2-bond acyclic middle cores (`acyc_i & acyc_j`, linked from BOTH Depth-1 parent halves)
      * Ring + 1-acyc cascades (`ring_m & acyc_h`, linked from BOTH Depth-1 ring & acyc parents)
      * 3-bond fused-ring cross-cleavages (steroids, flavones, terpenoids, alkaloids)
  - **Depth 3 (directed `parent -> child` DAG edges from Depth 2 — captures `>500 Da` cascades!):**
      * 3-bond acyclic cascades (`depth2_acyc & labile_acyc`, e.g., tri-glycosides/peptides/lipids)
      * Ring + 2-acyc 4-bond cascades (`depth2_ring_exo & labile_acyc` AND `depth2_acyc & ring_m`,
        e.g., flavonoid diglycoside / saponin losing BOTH sugars THEN undergoing core RDA!)
      * Fused-ring + 1-acyc cascades (`depth2_fused & labile_acyc`)
      * Chemistry-checked secondary daughter neutral losses (`-H2O, -CO, -CO2, -CH3OH, -C2H2O,
        -HCOOH, -NH3, -hexose, -deoxyhexose, -pentose`) on top heavy Depth-1/2 intermediates.
  - **Chemistry-Gated & Even-Electron-Aware Carrier Channels (`N_CARRIERS = 6` x `5` H-shifts):**
      * Strict per-fragment elemental composition + remaining-H check + Even-Electron Rule H-shift
        gating (masks unphysical `|dH|=2` shifts on intact/parent-loss/1-bond ions to preserve
        high constitutional-isomer specificity while boosting `>500 Da` & `[M+Na]+`/`[M+K]+` coverage!).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from pipeline.fiora_g3.chemistry import (
    ADDUCT_IS_NEG,
    ADDUCT_POLARITY,
    ADDUCT_PREC_OFFSET,
    ADDUCTS,
    ATOM_CAT_DIMS,
    ATOM_Z_TO_IDX,
    ATOMIC_MASS,
    C2H4_MASS,
    C_MASS,
    CE_KINDS,
    CH3OH_MASS,
    CL_ION,
    CO2_MASS,
    CO_MASS,
    COMPETITION_ADDUCTS,
    E_MASS,
    ELEM_DIM,
    H2O_MASS,
    H_MASS,
    H_SHIFT_COUNTS,
    H_SHIFT_DA,
    HCOO_ION,
    INSTRUMENT_TO_ID,
    INSTRUMENTS,
    K_ION,
    MIN_FRAG_MZ,
    N_CARRIERS,
    N_H_SHIFTS,
    N_LOSSES,
    NA_ION,
    NH3_MASS,
    NH4_ION,
    O_MASS,
    PAULING_EN,
    POLARITIES,
    PROTON_MASS,
    SMALL_NEUTRAL_LOSSES,
    adduct_id,
    ce_features,
    infer_adduct_from_precursor,
    instrument_id,
    polarity_id,
    strip_stereo,
)

# ----------------------------------------------------------------------------- constants & schema

MAX_ATOMS = 128
MAX_FRAGS = 512
MAX_DAG_EDGES = 1024
ATOM_CONT_DIM = 12  # mass, EN, valence, nH, impVal, in_r3..in_r7 (5), is_hba, is_hbd
BOND_CAT_DIMS = (5, 2, 2, 2, 7, 4, 12, 6)  # + lability_tier (0..5)

# Fragment node taxonomy
N_FRAG_DEPTHS = 4   # 0=precursor, 1=depth1, 2=depth2, 3=depth3
N_FRAG_KINDS = 10   # 0=prec, 1=1b_acyc, 2=2b_ring, 3=2b_acyc, 4=ring+1acyc, 5=fused_3b, 6=3b_acyc, 7=ring+2acyc, 8=parent_loss, 9=daughter_loss
N_DAG_EDGE_KINDS = 5  # 0=acyc_cleave, 1=ring_rda_cleave, 2=fused_ring_cleave, 3=parent_loss, 4=daughter_loss

# 10 targeted secondary daughter neutral losses attached to heavy Depth-1/2 intermediates (beyond the 6 carrier channels!)
# Specifically focuses on losses NOT already covered by the carrier channels (C2H2O, HCOOH, CH3COOH, hexose, deoxyhexose, pentose, CH3OH, CO+H2O, 2CO, H2O+CO2)
DAUGHTER_LOSSES: tuple[tuple[str, float, tuple[int, ...]], ...] = (
    ("C2H2O",       42.010564684, (2, 2, 1, 0, 0, 0, 0, 0)),  # ketene (acetylated NPs!)
    ("HCOOH",       46.005479303, (1, 2, 2, 0, 0, 0, 0, 0)),  # formic acid / CO+H2O
    ("CH3COOH",     60.021129367, (2, 4, 2, 0, 0, 0, 0, 0)),  # acetic acid (O-acetyl NPs!)
    ("H2O_CO2",     62.000393923, (1, 2, 3, 0, 0, 0, 0, 0)),  # H2O + CO2
    ("CH3OH",       32.026214748, (1, 4, 1, 0, 0, 0, 0, 0)),  # methanol (methoxylated NPs!)
    ("C2H4",        28.031300128, (2, 4, 0, 0, 0, 0, 0, 0)),  # ethylene (prenyl/ethyl/aliphatic)
    ("hexose",     162.052823431, (6, 10, 5, 0, 0, 0, 0, 0)), # secondary hexose loss
    ("deoxyhex",   146.057908812, (6, 10, 4, 0, 0, 0, 0, 0)), # secondary rhamnose/fucose loss
    ("pentose",    132.042258748, (5, 8, 4, 0, 0, 0, 0, 0)),  # secondary pentose loss
    ("glucuron",   176.032087987, (6, 8, 6, 0, 0, 0, 0, 0)),  # secondary glucuronide loss
)
N_DAUGHTER_LOSSES = len(DAUGHTER_LOSSES)  # 10
N_TOTAL_LOSS_VOCAB = N_LOSSES + N_DAUGHTER_LOSSES + 1  # 0=none, 1..36=parent, 37..46=daughter

# Upgraded chemistry-gated 6-carrier tables (fixing [M+Na]+/[M+K]+/[M+Cl]-/[M+NH4]+ coverage gaps!)
# Carrier requirement codes:
#   0 = none                               (h_used = 0)
#   1 = -H2O   : O >= 1 and H >= 2         (h_used = 2)
#   2 = -CO    : C >= 1 and O >= 1         (h_used = 0)
#   3 = -2H2O  : O >= 2 and H >= 4         (h_used = 4)
#   4 = -CO2   : C >= 1 and O >= 2         (h_used = 0)
#   5 = -CH3OH : C >= 1, O >= 1, H >= 4    (h_used = 4)
#   6 = -NH3   : N >= 1 and H >= 3         (h_used = 3)
#   7 = -C2H4  : C >= 2 and H >= 4         (h_used = 4)
CARRIER_REQ_H_USED = np.array([0, 2, 0, 4, 0, 4, 3, 4], dtype=np.int8)

ADDUCT_CARRIER_OFFSETS = np.array([
    [PROTON_MASS, -PROTON_MASS, NA_ION, PROTON_MASS - H2O_MASS, PROTON_MASS - CO_MASS, PROTON_MASS - CO2_MASS],                        # 0: unknown
    [PROTON_MASS, PROTON_MASS - H2O_MASS, PROTON_MASS - CO_MASS, PROTON_MASS - CO2_MASS, PROTON_MASS - 2 * H2O_MASS, PROTON_MASS - NH3_MASS],    # 1: [M+H]+
    [-PROTON_MASS, -PROTON_MASS - H2O_MASS, -PROTON_MASS - CO_MASS, -PROTON_MASS - CO2_MASS, -PROTON_MASS - 2 * H2O_MASS, -PROTON_MASS - CH3OH_MASS],  # 2: [M-H]-
    [NA_ION, NA_ION - H2O_MASS, PROTON_MASS, NA_ION - CO_MASS, NA_ION - CO2_MASS, NA_ION - 2 * H2O_MASS],                               # 3: [M+Na]+ (ch 0..2 = Na, Na-H2O, H!)
    [K_ION, K_ION - H2O_MASS, PROTON_MASS, K_ION - CO_MASS, K_ION - CO2_MASS, K_ION - 2 * H2O_MASS],                                    # 4: [M+K]+  (ch 0..2 = K, K-H2O, H!)
    [PROTON_MASS, PROTON_MASS - H2O_MASS, NH4_ION, PROTON_MASS - CO_MASS, PROTON_MASS - CO2_MASS, PROTON_MASS - 2 * H2O_MASS],         # 5: [M+NH4]+
    [PROTON_MASS, PROTON_MASS - H2O_MASS, PROTON_MASS - CO_MASS, PROTON_MASS - CO2_MASS, PROTON_MASS - 2 * H2O_MASS, PROTON_MASS - CH3OH_MASS],  # 6: [M-H2O+H]+
    [PROTON_MASS, PROTON_MASS - H2O_MASS, PROTON_MASS - CO_MASS, PROTON_MASS - CO2_MASS, PROTON_MASS - 2 * H2O_MASS, PROTON_MASS - CH3OH_MASS],  # 7: [M-2H2O+H]+
    [-PROTON_MASS, -PROTON_MASS - H2O_MASS, HCOO_ION, -PROTON_MASS - CO2_MASS, -PROTON_MASS - 2 * H2O_MASS, -PROTON_MASS - C2H4_MASS],  # 8: [M+CH2O2-H]- (keeps -H-C2H4!)
    [-PROTON_MASS, -PROTON_MASS - H2O_MASS, CL_ION, -PROTON_MASS - CO_MASS, -PROTON_MASS - CO2_MASS, -PROTON_MASS - C2H4_MASS],         # 9: [M+Cl]-
    [-PROTON_MASS, -PROTON_MASS - H2O_MASS, -PROTON_MASS - CO_MASS, -PROTON_MASS - CO2_MASS, -PROTON_MASS - 2 * H2O_MASS, -PROTON_MASS - CH3OH_MASS],  # 10: [M-H2O-H]-
], dtype=np.float64)

ADDUCT_CARRIER_REQ = np.array([
    [0, 0, 0, 1, 2, 4],  # 0: unknown
    [0, 1, 2, 4, 3, 6],  # 1: [M+H]+
    [0, 1, 2, 4, 3, 5],  # 2: [M-H]-
    [0, 1, 0, 2, 4, 3],  # 3: [M+Na]+ (ch 2 = PROTON_MASS req=0!)
    [0, 1, 0, 2, 4, 3],  # 4: [M+K]+  (ch 2 = PROTON_MASS req=0!)
    [0, 1, 0, 2, 4, 3],  # 5: [M+NH4]+
    [0, 1, 2, 4, 3, 5],  # 6: [M-H2O+H]+
    [0, 1, 2, 4, 3, 5],  # 7: [M-2H2O+H]+
    [0, 1, 0, 4, 3, 7],  # 8: [M+CH2O2-H]-
    [0, 1, 0, 2, 4, 7],  # 9: [M+Cl]-
    [0, 1, 2, 4, 3, 5],  # 10: [M-H2O-H]-
], dtype=np.int8)

# Active carrier channels on neutral-loss nodes (frag_kind in {8=parent_loss, 9=daughter_loss}):
ADDUCT_CARRIER_ON_LOSS = np.array([
    [1, 1, 1, 0, 0, 0],  # 0: unknown
    [1, 0, 0, 0, 0, 0],  # 1: [M+H]+
    [1, 0, 0, 0, 0, 0],  # 2: [M-H]-
    [1, 0, 1, 0, 0, 0],  # 3: [M+Na]+ (ch 0=Na+, ch 2=H+!)
    [1, 0, 1, 0, 0, 0],  # 4: [M+K]+  (ch 0=K+,  ch 2=H+!)
    [1, 0, 1, 0, 0, 0],  # 5: [M+NH4]+ (H+ or NH4+)
    [1, 1, 0, 0, 0, 0],  # 6: [M-H2O+H]+
    [0, 1, 0, 0, 1, 0],  # 7: [M-2H2O+H]+ (H+-H2O or H+-2H2O)
    [1, 0, 1, 0, 0, 0],  # 8: [M+CH2O2-H]- (-H or HCOO-)
    [1, 0, 1, 0, 0, 0],  # 9: [M+Cl]- (-H or Cl-)
    [1, 1, 0, 0, 0, 0],  # 10: [M-H2O-H]- (-H or -H-H2O)
], dtype=np.int8)

# Active carrier channels on Depth-0 Node 0 (de-adducted intact M ions <= prec_mz - 1.5 Da!):
# Allows [M-H]- from [M+CH2O2-H]- / [M+Cl]- and [M+H]+ from [M+NH4]+ / [M+Na]+ / [M+K]+ (1 clean slot, ZERO bloat!)
ADDUCT_CARRIER_ON_PREC = np.array([
    [0, 0, 0, 0, 0, 0],  # 0: unknown
    [0, 0, 0, 0, 0, 0],  # 1: [M+H]+ (intact already prec_head)
    [0, 0, 0, 0, 0, 0],  # 2: [M-H]- (intact already prec_head)
    [0, 0, 1, 0, 0, 0],  # 3: [M+Na]+ -> [M+H]+ (ch 2, 22 Da below prec)
    [0, 0, 1, 0, 0, 0],  # 4: [M+K]+  -> [M+H]+ (ch 2, 38 Da below prec)
    [1, 0, 0, 0, 0, 0],  # 5: [M+NH4]+ -> [M+H]+ (ch 0, 17 Da below prec!)
    [0, 0, 0, 0, 0, 0],  # 6: [M-H2O+H]+
    [0, 0, 0, 0, 0, 0],  # 7: [M-2H2O+H]+
    [1, 0, 0, 0, 0, 0],  # 8: [M+CH2O2-H]- -> [M-H]- (ch 0, 46 Da below prec!)
    [1, 0, 0, 0, 0, 0],  # 9: [M+Cl]- -> [M-H]- (ch 0, 36 Da below prec!)
    [0, 0, 0, 0, 0, 0],  # 10: [M-H2O-H]-
], dtype=np.int8)

# Depth-gated carrier active mask (`[depth 0..3, carrier 0..5]`):
#   - Depth 0: gated by ADDUCT_CARRIER_ON_PREC (0..1 clean de-adducted intact M ion)
#   - Depth 1 & 2: all 6 chemistry-checked carriers
#   - Depth 3: top 4 carriers (base, -H2O, ch2 [CO/H/NH4/HCOO/Cl], -CO2) -> prevents deep-cut bloat!
DEPTH_CARRIER_MASK = np.array([
    [1, 1, 1, 1, 1, 1],  # depth 0 (further gated by ADDUCT_CARRIER_ON_PREC)
    [1, 1, 1, 1, 1, 1],  # depth 1
    [1, 1, 1, 1, 1, 1],  # depth 2
    [1, 1, 1, 1, 0, 0],  # depth 3
], dtype=np.bool_)

# Even-Electron-Rule H-shift gating per fragment kind (`[-2, -1, 0, +1, +2]`):
#   - 0-bond / 1-bond / neutral-loss cleavages CANNOT physically transfer +-2H -> clean [-1, 0, +1] (0 on prec)!
#   - Multi-bond cleavages (2-bond, 3-bond, 4-bond cascades) allow up to +-2H (e.g. two 1-H transfers)!
FRAG_KIND_HSHIFT_MASK = np.array([
    [0, 0, 1, 0, 0],  # 0: precursor de-adducted intact M (exact 0 H-shift only!)
    [0, 1, 1, 1, 0],  # 1: 1-bond acyc (Even-Electron Rule clean!)
    [1, 1, 1, 1, 1],  # 2: 2-bond ring RDA (multi-H transfer allowed)
    [1, 1, 1, 1, 1],  # 3: 2-bond acyc (2 cuts -> up to +-2H)
    [1, 1, 1, 1, 1],  # 4: ring + 1-acyc
    [1, 1, 1, 1, 1],  # 5: fused 3-bond
    [1, 1, 1, 1, 1],  # 6: 3-bond acyc
    [1, 1, 1, 1, 1],  # 7: ring + 2-acyc / fused+acyc
    [0, 1, 1, 1, 0],  # 8: parent neutral loss (Even-Electron Rule clean!)
    [0, 1, 1, 1, 0],  # 9: daughter neutral loss (Even-Electron Rule clean!)
], dtype=np.bool_)

N_SLOTS_PER_FRAG = N_CARRIERS * N_H_SHIFTS  # 30

# 10-bit packing for 8 element counts into one Python int (max 1023 per element -> zero NumPy alloc per frag!)
_E_SHIFTS = (0, 10, 20, 30, 40, 50, 60, 70)
_E_MASK = (1 << 10) - 1


def _pack_elem(vals: tuple[int, ...]) -> int:
    out = 0
    for s, v in zip(_E_SHIFTS, vals):
        out |= (int(v) & _E_MASK) << s
    return out


def _unpack_elem_u8(packed: int) -> tuple[int, int, int, int, int, int, int, int]:
    return (
        min(255, packed & _E_MASK),
        min(255, (packed >> 10) & _E_MASK),
        min(255, (packed >> 20) & _E_MASK),
        min(255, (packed >> 30) & _E_MASK),
        min(255, (packed >> 40) & _E_MASK),
        min(255, (packed >> 50) & _E_MASK),
        min(255, (packed >> 60) & _E_MASK),
        min(255, (packed >> 70) & _E_MASK),
    )


def _elem_ge(packed: int, req: tuple[int, ...]) -> bool:
    for s, r in zip(_E_SHIFTS, req):
        if r and ((packed >> s) & _E_MASK) < r:
            return False
    return True


_PARENT_LOSS_PACKED: tuple[tuple[int, float, tuple[int, ...], int], ...] = tuple(
    (i, float(m), req, _pack_elem(req)) for i, (_nm, m, req) in enumerate(SMALL_NEUTRAL_LOSSES)
)
_DAUGHTER_LOSS_PACKED: tuple[tuple[int, float, tuple[int, ...], int], ...] = tuple(
    (i, float(m), req, _pack_elem(req)) for i, (_nm, m, req) in enumerate(DAUGHTER_LOSSES)
)


@dataclass(slots=True)
class SubDAGGraph:
    """Compact stereo-free molecular + 4-level Hierarchical Fragmentation-DAG representation."""

    canonical_smiles: str
    n_atoms: int
    n_bonds: int
    n_frags: int
    n_dag_edges: int
    mol_mass: float
    mol_elem: np.ndarray          # [8] uint8
    atom_cat: np.ndarray          # [n_atoms, 9] uint8
    atom_cont: np.ndarray         # [n_atoms, 12] float32
    bond_u: np.ndarray            # [n_bonds] uint8
    bond_v: np.ndarray            # [n_bonds] uint8
    bond_cat: np.ndarray          # [n_bonds, 8] uint8
    # Hierarchical Fragmentation-DAG nodes (0 = precursor; 1..n_frags-1 = depth 1..3 nodes)
    frag_depth: np.ndarray        # [n_frags] uint8 (0..3)
    frag_kind: np.ndarray         # [n_frags] uint8 (0..9)
    frag_mask_lo: np.ndarray      # [n_frags] uint64
    frag_mask_hi: np.ndarray      # [n_frags] uint64
    frag_cut_b1: np.ndarray       # [n_frags] int16 (-1 if none)
    frag_cut_b2: np.ndarray       # [n_frags] int16
    frag_cut_b3: np.ndarray       # [n_frags] int16
    frag_loss_vocab: np.ndarray   # [n_frags] uint8 (0=none, 1..36=parent, 37..46=daughter)
    frag_mass: np.ndarray         # [n_frags] float32
    frag_elem: np.ndarray         # [n_frags, 8] uint8
    # Directed parent -> child DAG edges (strictly depth[src] < depth[dst])
    dag_src: np.ndarray           # [n_dag_edges] int16
    dag_dst: np.ndarray           # [n_dag_edges] int16
    dag_edge_kind: np.ndarray     # [n_dag_edges] uint8 (0..4)
    dag_edge_bond: np.ndarray     # [n_dag_edges] int16 (-1 if loss/multi)
    dag_edge_dmz: np.ndarray      # [n_dag_edges] float32


# ----------------------------------------------------------------------------- bond chemistry classification

def _classify_bond(mol: Any, bond: Any, atom_z: list[int], is_carbonyl_c: list[bool], in_ring: bool) -> tuple[int, int]:
    """Return `(chem_motif 0..11, lability_tier 0..5)` for bond cleavage prioritization."""
    u = bond.GetBeginAtomIdx()
    v = bond.GetEndAtomIdx()
    zu, zv = atom_z[u], atom_z[v]
    au, av = mol.GetAtomWithIdx(u), mol.GetAtomWithIdx(v)
    bt = int(bond.GetBondTypeAsDouble() * 2)  # 2=single, 3=arom, 4=double, 6=triple

    # 12 cleavage motifs (matching fiora_g3 semantics)
    motif = 11  # other
    if bond.GetIsAromatic():
        motif = 9
    elif bt != 2:
        motif = 10
    elif (zu == 6 and zv == 8) or (zu == 8 and zv == 6):
        c_idx = u if zu == 6 else v
        o_idx = v if zu == 6 else u
        if is_carbonyl_c[c_idx]:
            motif = 0  # ester / carboxyl C(=O)-O
        else:
            # Check acetal / glycosidic C attached to >=2 O or O+N (anomeric carbon!)
            ca = mol.GetAtomWithIdx(c_idx)
            n_on = sum(1 for nb in ca.GetNeighbors() if nb.GetAtomicNum() in (7, 8))
            if n_on >= 2 and (ca.IsInRing() or mol.GetAtomWithIdx(o_idx).GetTotalNumHs() == 0):
                motif = 3  # glycosidic / acetal C-O
            else:
                motif = 4  # ether / alcohol C-O
    elif (zu == 6 and zv == 7) or (zu == 7 and zv == 6):
        c_idx = u if zu == 6 else v
        if is_carbonyl_c[c_idx]:
            motif = 1  # amide / peptide C(=O)-N
        else:
            ca = mol.GetAtomWithIdx(c_idx)
            n_on = sum(1 for nb in ca.GetNeighbors() if nb.GetAtomicNum() in (7, 8))
            motif = 3 if (n_on >= 2 and ca.IsInRing()) else 5  # N-glycosidic vs amine C-N
    elif (zu == 15 and zv == 8) or (zu == 8 and zv == 15):
        motif = 2  # phosphate P-O
    elif (zu == 16 and zv in (6, 7, 8)) or (zv == 16 and zu in (6, 7, 8)):
        motif = 6  # sulfate / sulfonamide / thioether
    elif zu == 6 and zv == 6:
        # Check allylic / benzylic / alpha-carbonyl C-C
        if is_carbonyl_c[u] or is_carbonyl_c[v]:
            motif = 7  # alpha-carbonyl C-C
        else:
            u_unsat = au.GetIsAromatic() or any(b.GetBondTypeAsDouble() > 1.0 for b in au.GetBonds())
            v_unsat = av.GetIsAromatic() or any(b.GetBondTypeAsDouble() > 1.0 for b in av.GetBonds())
            motif = 7 if (u_unsat or v_unsat) else 8  # allylic/benzylic vs aliphatic C-C
    elif zu in (9, 17, 35, 53) or zv in (9, 17, 35, 53):
        motif = 6  # C-Hal

    # Lability tier (0 = most labile acyclic .. 5 = ring / multiple bond)
    if in_ring or bt != 2:
        tier = 5
    elif motif == 3:  # glycosidic / acetal
        tier = 0
    elif motif in (0, 1, 2):  # ester, amide, phosphate
        tier = 1
    elif motif in (4, 5, 6):  # ether, amine, S/Hal
        tier = 2
    elif motif == 7:  # alpha-carbonyl / allylic / benzylic C-C
        tier = 3
    else:
        tier = 4
    return motif, tier


# ----------------------------------------------------------------------------- main stereo-free SubDAG builder

def featurize_subdag(
    smiles: str,
    *,
    max_frags: int = MAX_FRAGS,
    max_dag_edges: int = MAX_DAG_EDGES,
    include_daughter_losses: bool = False,
) -> SubDAGGraph | None:
    """Build deterministic stereo-free `SubDAGGraph` (`max_frags=512`, 4-level DAG) in pure RDKit."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    canon = strip_stereo(smiles)
    if not canon:
        return None
    mol = Chem.MolFromSmiles(canon)
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    if n <= 0 or n > MAX_ATOMS:
        return None

    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    bond_rings = ri.BondRings()

    min_atom_ring = [0] * n
    n_atom_rings = [0] * n
    in_r = [[0] * 5 for _ in range(n)]  # ring sizes 3,4,5,6,7
    for ring in atom_rings:
        rl = len(ring)
        for a in ring:
            n_atom_rings[a] += 1
            if min_atom_ring[a] == 0 or rl < min_atom_ring[a]:
                min_atom_ring[a] = rl
            if 3 <= rl <= 7:
                in_r[a][rl - 3] = 1

    # Atom arrays + fast scalar lists for O(1) bitmask mass/element accumulation
    atom_cat = np.zeros((n, 9), dtype=np.uint8)
    atom_cont = np.zeros((n, ATOM_CONT_DIM), dtype=np.float32)
    atom_mass_f: list[float] = [0.0] * n
    atom_epack: list[int] = [0] * n
    atom_z: list[int] = [0] * n
    is_carbonyl_c: list[bool] = [False] * n
    mol_mass = 0.0
    mol_epack = 0

    hyb_map = {
        Chem.rdchem.HybridizationType.S: 0,
        Chem.rdchem.HybridizationType.SP: 1,
        Chem.rdchem.HybridizationType.SP2: 2,
        Chem.rdchem.HybridizationType.SP3: 3,
        Chem.rdchem.HybridizationType.SP3D: 4,
    }

    for i in range(n):
        at = mol.GetAtomWithIdx(i)
        z = at.GetAtomicNum()
        atom_z[i] = z
        nh = at.GetTotalNumHs()
        chg = at.GetFormalCharge()
        deg = at.GetDegree()
        arom = 1 if at.GetIsAromatic() else 0
        inr = 1 if at.IsInRing() else 0
        mr = min_atom_ring[i]
        mr_b = 0 if mr == 0 else (min(mr - 2, 6))  # 0=none, 1=r3, 2=r4, 3=r5, 4=r6, 5=r7, 6=r8+

        atom_cat[i, 0] = ATOM_Z_TO_IDX.get(z, 12)
        atom_cat[i, 1] = min(deg, 6)
        atom_cat[i, 2] = max(0, min(chg + 2, 5))
        atom_cat[i, 3] = hyb_map.get(at.GetHybridization(), 4)
        atom_cat[i, 4] = min(nh, 5)
        atom_cat[i, 5] = arom
        atom_cat[i, 6] = inr
        atom_cat[i, 7] = mr_b
        atom_cat[i, 8] = min(n_atom_rings[i], 3)

        am = ATOMIC_MASS.get(z, float(at.GetMass())) + nh * H_MASS
        atom_mass_f[i] = am
        mol_mass += am

        # Pack 8-element counts into 80-bit int (C, H, O, N, S, P, Hal, other)
        ep = (nh & _E_MASK) << 10
        if z == 6:
            ep |= 1
        elif z == 8:
            ep |= 1 << 20
        elif z == 7:
            ep |= 1 << 30
        elif z == 16:
            ep |= 1 << 40
        elif z == 15:
            ep |= 1 << 50
        elif z in (9, 17, 35, 53):
            ep |= 1 << 60
        else:
            ep |= 1 << 70
        atom_epack[i] = ep
        mol_epack += ep

        is_hba = 1.0 if (z in (7, 8, 9) and chg <= 0) else 0.0
        is_hbd = 1.0 if (z in (7, 8, 16) and nh > 0) else 0.0
        atom_cont[i, 0] = am / 100.0
        atom_cont[i, 1] = PAULING_EN.get(z, 2.50) / 4.0
        atom_cont[i, 2] = min(at.GetTotalValence(), 8) / 6.0
        atom_cont[i, 3] = min(nh, 4) / 4.0
        atom_cont[i, 4] = min(at.GetImplicitValence(), 4) / 4.0
        atom_cont[i, 5:10] = in_r[i]
        atom_cont[i, 10] = is_hba
        atom_cont[i, 11] = is_hbd

        if z == 6:
            for b in at.GetBonds():
                if b.GetBondTypeAsDouble() == 2.0:
                    nb = b.GetOtherAtom(at)
                    if nb.GetAtomicNum() in (8, 16):
                        is_carbonyl_c[i] = True
                        break

    # Bond arrays & adjacency list
    n_bonds = mol.GetNumBonds()
    bond_u = np.zeros(n_bonds, dtype=np.uint8)
    bond_v = np.zeros(n_bonds, dtype=np.uint8)
    bond_cat = np.zeros((n_bonds, 8), dtype=np.uint8)
    bond_u_l: list[int] = [0] * n_bonds
    bond_v_l: list[int] = [0] * n_bonds
    bond_tier_l: list[int] = [5] * n_bonds
    bond_is_hetero: list[bool] = [False] * n_bonds
    bond_is_arom: list[bool] = [False] * n_bonds

    min_bond_ring = [0] * n_bonds
    n_bond_rings = [0] * n_bonds
    for rb in bond_rings:
        rl = len(rb)
        for bi in rb:
            n_bond_rings[bi] += 1
            if min_bond_ring[bi] == 0 or rl < min_bond_ring[bi]:
                min_bond_ring[bi] = rl

    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    acyc_bonds: list[tuple[int, int]] = []  # (lability_tier, bond_idx)

    bt_map = {
        Chem.rdchem.BondType.SINGLE: 0,
        Chem.rdchem.BondType.DOUBLE: 1,
        Chem.rdchem.BondType.TRIPLE: 2,
        Chem.rdchem.BondType.AROMATIC: 3,
    }
    for bi in range(n_bonds):
        b = mol.GetBondWithIdx(bi)
        u = b.GetBeginAtomIdx()
        v = b.GetEndAtomIdx()
        bond_u[bi] = u
        bond_v[bi] = v
        bond_u_l[bi] = u
        bond_v_l[bi] = v
        adj[u].append((v, bi))
        adj[v].append((u, bi))

        inr = b.IsInRing()
        arom = b.GetIsAromatic()
        conj = b.GetIsConjugated()
        bt_id = bt_map.get(b.GetBondType(), 4)
        rot = (not inr) and (bt_id == 0) and (mol.GetAtomWithIdx(u).GetDegree() > 1) and (mol.GetAtomWithIdx(v).GetDegree() > 1)
        motif, tier = _classify_bond(mol, b, atom_z, is_carbonyl_c, inr)
        bond_tier_l[bi] = tier
        bond_is_hetero[bi] = (atom_z[u] != 6) or (atom_z[v] != 6)
        bond_is_arom[bi] = arom

        mbr = min_bond_ring[bi]
        mbr_b = 0 if mbr == 0 else min(mbr - 2, 6)
        bond_cat[bi, 0] = bt_id
        bond_cat[bi, 1] = 1 if conj else 0
        bond_cat[bi, 2] = 1 if inr else 0
        bond_cat[bi, 3] = 1 if rot else 0
        bond_cat[bi, 4] = mbr_b
        bond_cat[bi, 5] = min(n_bond_rings[bi], 3)
        bond_cat[bi, 6] = motif
        bond_cat[bi, 7] = tier

        if not inr:
            acyc_bonds.append((tier, bi))

    acyc_bonds.sort()
    full_mask = (1 << n) - 1

    # Fast scalar bitmask evaluator with memoization
    mask_cache: dict[int, tuple[float, int]] = {full_mask: (mol_mass, mol_epack)}

    def _eval_mask(m_int: int) -> tuple[float, int]:
        cached = mask_cache.get(m_int)
        if cached is not None:
            return cached
        # Evaluate smaller complement if > n/2 bits set!
        if m_int.bit_count() > (n >> 1):
            cm = full_mask ^ m_int
            c_cached = mask_cache.get(cm)
            if c_cached is not None:
                res = (mol_mass - c_cached[0], mol_epack - c_cached[1])
                mask_cache[m_int] = res
                return res
            sm = 0.0
            ep = 0
            x = cm
            while x:
                lsb = x & -x
                idx = lsb.bit_length() - 1
                sm += atom_mass_f[idx]
                ep += atom_epack[idx]
                x ^= lsb
            mask_cache[cm] = (sm, ep)
            res = (mol_mass - sm, mol_epack - ep)
            mask_cache[m_int] = res
            return res
        sm = 0.0
        ep = 0
        x = m_int
        while x:
            lsb = x & -x
            idx = lsb.bit_length() - 1
            sm += atom_mass_f[idx]
            ep += atom_epack[idx]
            x ^= lsb
        res = (sm, ep)
        mask_cache[m_int] = res
        return res

    # ---- Hierarchical DAG Storage ----
    # Node tuple: (depth, kind, mask_int, b1, b2, b3, loss_vocab_id, mass, epack)
    nodes: list[tuple[int, int, int, int, int, int, int, float, int]] = [
        (0, 0, full_mask, -1, -1, -1, 0, mol_mass, mol_epack)  # Node 0 = Depth-0 precursor
    ]
    # Map (mask_int, loss_vocab_id) -> node_idx (deduplicates exact physical DAG states!)
    state_to_id: dict[tuple[int, int], int] = {(full_mask, 0): 0}
    # Directed edges: (src, dst, edge_kind, bond_idx, dmz)
    dag_edges: list[tuple[int, int, int, int, float]] = []
    seen_edges: set[tuple[int, int]] = set()

    def _add_edge(src: int, dst: int, ekind: int, ebond: int) -> None:
        if len(dag_edges) >= max_dag_edges or src == dst:
            return
        if nodes[src][0] >= nodes[dst][0]:
            return  # strictly acyclic: depth[src] < depth[dst]
        key = (src, dst)
        if key in seen_edges:
            return
        seen_edges.add(key)
        dmz = max(0.0, nodes[src][7] - nodes[dst][7]) / 500.0
        dag_edges.append((src, dst, ekind, ebond, dmz))

    def _add_node(
        depth: int,
        kind: int,
        m_int: int,
        b1: int,
        b2: int,
        b3: int,
        loss_vocab: int,
        mass: float,
        epack: int,
        budget: int,
    ) -> int:
        st = (m_int, loss_vocab)
        existing = state_to_id.get(st)
        if existing is not None:
            return existing
        if len(nodes) >= budget or mass < 12.0:
            return -1
        nid = len(nodes)
        state_to_id[st] = nid
        nodes.append((depth, kind, m_int, b1, b2, b3, loss_vocab, mass, epack))
        return nid

    # Reserve slots for chemistry-valid Depth-0 parent neutral losses
    valid_parent_losses: list[tuple[int, float, int]] = []
    for lid, lmass, req, req_p in _PARENT_LOSS_PACKED:
        rem_m = mol_mass - lmass
        if rem_m >= MIN_FRAG_MZ and _elem_ge(mol_epack, req):
            valid_parent_losses.append((lid, rem_m, mol_epack - req_p))

    reserve_parent = len(valid_parent_losses)
    # Reserve up to 48 slots for heavy-molecule daughter neutral losses if enabled
    reserve_daughter = min(48, max(0, max_frags - reserve_parent - 360)) if include_daughter_losses else 0
    cleave_budget = max(16, max_frags - reserve_parent - reserve_daughter)

    # =========================================================================
    # DEPTH 1A: 1-bond acyclic cleavages (sorted by lability tier!)
    # =========================================================================
    acyc_halves: list[tuple[int, int, int, int, int, int]] = []  # (tier, bi, m1, nid1, m2, nid2)
    for tier, bi in acyc_bonds:
        u0 = bond_u_l[bi]
        vis = 1 << u0
        stack = [u0]
        while stack:
            x = stack.pop()
            for y, eidx in adj[x]:
                if eidx != bi and not (vis & (1 << y)):
                    vis |= 1 << y
                    stack.append(y)
        if vis == 0 or vis == full_mask:
            continue
        comp = full_mask ^ vis
        m1, ep1 = _eval_mask(vis)
        m2, ep2 = mol_mass - m1, mol_epack - ep1
        mask_cache[comp] = (m2, ep2)
        nid1 = _add_node(1, 1, vis, bi, -1, -1, 0, m1, ep1, cleave_budget)
        if nid1 >= 0:
            _add_edge(0, nid1, 0, bi)
        nid2 = _add_node(1, 1, comp, bi, -1, -1, 0, m2, ep2, cleave_budget)
        if nid2 >= 0:
            _add_edge(0, nid2, 0, bi)
        acyc_halves.append((tier, bi, vis, nid1, comp, nid2))

    # =========================================================================
    # DEPTH 1B: 2-bond single-ring cleavages (RDA / cross-ring <= 18 + MACROCYCLE heteroatom cuts 19..64!)
    #   Macrocycle support unlocks cyclic peptides, depsipeptides & macrolides >500 Da at O(1) cost!
    # =========================================================================
    ring_pairs: list[tuple[int, int, int, int]] = []
    seen_pairs: set[tuple[int, int]] = set()
    for rb in bond_rings:
        rlen = len(rb)
        if rlen > 64:
            continue
        if rlen <= 18:
            rlist = sorted(rb)
        else:
            # Macrocycle (>18): pair ONLY heteroatom/amide/ester/ether ring bonds (capped at 16 bonds -> <=120 pairs!)
            rlist = sorted(bi for bi in rb if bond_is_hetero[bi])[:16]
            if len(rlist) < 2:
                continue
        n_rl = len(rlist)
        for i in range(n_rl):
            for j in range(i + 1, n_rl):
                pair = (rlist[i], rlist[j])
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                n_het = int(bond_is_hetero[pair[0]]) + int(bond_is_hetero[pair[1]])
                n_arom = int(bond_is_arom[pair[0]]) + int(bond_is_arom[pair[1]])
                sz_pen = 0 if rlen in (5, 6) else (1 if rlen in (4, 7) else (1 if rlen > 18 else 2))
                ring_pairs.append((sz_pen * 6 + (2 - n_het) * 2 + (1 if n_arom == 2 else 0), rlen, pair[0], pair[1]))
    ring_pairs.sort()

    ring_cap = min(136, max(48, int(0.32 * max(0, cleave_budget - len(nodes)))))
    ring_frags: list[tuple[int, int, int, int]] = []  # (mask, nid, b1, b2)
    ring_overflow: list[tuple[int, int, int, float, int]] = []
    for _prio, _rlen, b1, b2 in ring_pairs:
        if len(nodes) >= cleave_budget:
            break
        u0 = bond_u_l[b1]
        vis = 1 << u0
        stack = [u0]
        while stack:
            x = stack.pop()
            for y, eidx in adj[x]:
                if eidx != b1 and eidx != b2 and not (vis & (1 << y)):
                    vis |= 1 << y
                    stack.append(y)
        if vis == 0 or vis == full_mask:
            continue
        comp = full_mask ^ vis
        m1, ep1 = _eval_mask(vis)
        m2, ep2 = mol_mass - m1, mol_epack - ep1
        mask_cache[comp] = (m2, ep2)
        for m_int, fm, fep in ((vis, m1, ep1), (comp, m2, ep2)):
            if (m_int, 0) in state_to_id:
                continue
            if len(ring_frags) < ring_cap and len(nodes) < cleave_budget:
                nid = _add_node(1, 2, m_int, b1, b2, -1, 0, fm, fep, cleave_budget)
                if nid >= 0:
                    _add_edge(0, nid, 1, b1)
                    ring_frags.append((m_int, nid, b1, b2))
            elif len(ring_overflow) < 96:
                ring_overflow.append((m_int, b1, b2, fm, fep))

    # =========================================================================
    # DEPTH 2A: 2-bond acyclic middle cores (acyc_i & acyc_j -> linked from BOTH Depth-1 parents!)
    # =========================================================================
    n_ah = len(acyc_halves)
    acyc2_cap = len(nodes) + min(104, max(48, int(0.30 * max(0, cleave_budget - len(nodes)))))
    acyc2_frags: list[tuple[int, int, int, int]] = []  # (mask, nid, b1, b2)
    for i in range(n_ah):
        if len(nodes) >= min(cleave_budget, acyc2_cap):
            break
        _t1, b1, m1a, n1a, m1b, n1b = acyc_halves[i]
        for j in range(i + 1, n_ah):
            if len(nodes) >= min(cleave_budget, acyc2_cap):
                break
            _t2, b2, m2a, n2a, m2b, n2b = acyc_halves[j]
            for ma, pa, mb, pb in ((m1a, n1a, m2a, n2a), (m1a, n1a, m2b, n2b), (m1b, n1b, m2a, n2a), (m1b, n1b, m2b, n2b)):
                inter = ma & mb
                if inter and inter != ma and inter != mb:
                    if (inter, 0) in state_to_id:
                        nid = state_to_id[(inter, 0)]
                        if pa >= 0:
                            _add_edge(pa, nid, 0, b2)
                        if pb >= 0:
                            _add_edge(pb, nid, 0, b1)
                    else:
                        fm, fep = _eval_mask(inter)
                        nid = _add_node(2, 3, inter, b1, b2, -1, 0, fm, fep, min(cleave_budget, acyc2_cap))
                        if nid >= 0:
                            if pa >= 0:
                                _add_edge(pa, nid, 0, b2)
                            if pb >= 0:
                                _add_edge(pb, nid, 0, b1)
                            acyc2_frags.append((inter, nid, b1, b2))
                    break

    # =========================================================================
    # DEPTH 2B: Ring + 1-acyc cascades (linked from Depth-1 ring AND Depth-1 acyc!)
    # =========================================================================
    r2_cap = len(nodes) + min(96, max(40, int(0.35 * max(0, cleave_budget - len(nodes)))))
    ring_exo_frags: list[tuple[int, int, int, int, int]] = []  # (mask, nid, b1, b2, ba)
    for rm, rnid, b1, b2 in ring_frags:
        if len(nodes) >= min(cleave_budget, r2_cap):
            break
        for _ta, ba, ma, na_id, mb, nb_id in acyc_halves:
            if len(nodes) >= min(cleave_budget, r2_cap):
                break
            if ((rm >> bond_u_l[ba]) & 1) and ((rm >> bond_v_l[ba]) & 1):
                for inter, ah_nid in ((rm & ma, na_id), (rm & mb, nb_id)):
                    if inter and inter != rm:
                        if (inter, 0) in state_to_id:
                            nid = state_to_id[(inter, 0)]
                            _add_edge(rnid, nid, 0, ba)
                            if ah_nid >= 0:
                                _add_edge(ah_nid, nid, 1, b1)
                        else:
                            fm, fep = _eval_mask(inter)
                            nid = _add_node(2, 4, inter, b1, b2, ba, 0, fm, fep, min(cleave_budget, r2_cap))
                            if nid >= 0:
                                _add_edge(rnid, nid, 0, ba)
                                if ah_nid >= 0:
                                    _add_edge(ah_nid, nid, 1, b1)
                                ring_exo_frags.append((inter, nid, b1, b2, ba))

    # =========================================================================
    # DEPTH 2C: 3-bond fused-ring cross-cleavages across shared fusion bond
    # =========================================================================
    fused_frags: list[tuple[int, int, int, int, int]] = []  # (mask, nid, b1, b2, bs)
    if len(nodes) < cleave_budget and len(bond_rings) >= 2:
        rsets = [set(rb) for rb in bond_rings if len(rb) <= 7]
        fused_triples: list[tuple[int, int, int, int]] = []
        seen_triples: set[tuple[int, int, int]] = set()
        for i in range(len(rsets)):
            for j in range(i + 1, len(rsets)):
                sh = rsets[i] & rsets[j]
                if len(sh) == 1:
                    bs = next(iter(sh))
                    r1o = sorted(rsets[i] - sh)
                    r2o = sorted(rsets[j] - sh)
                    for b1 in r1o:
                        for b2 in r2o:
                            tri = tuple(sorted((bs, b1, b2)))
                            if tri in seen_triples:
                                continue
                            seen_triples.add(tri)
                            nh = int(bond_is_hetero[bs]) + int(bond_is_hetero[b1]) + int(bond_is_hetero[b2])
                            fused_triples.append((3 - nh, bs, b1, b2))
        fused_triples.sort()
        fused_cap = min(cleave_budget, len(nodes) + 48)
        for _p, bs, b1, b2 in fused_triples[:72]:
            if len(nodes) >= fused_cap:
                break
            u0 = bond_u_l[b1]
            vis = 1 << u0
            stack = [u0]
            while stack:
                x = stack.pop()
                for y, eidx in adj[x]:
                    if eidx != bs and eidx != b1 and eidx != b2 and not (vis & (1 << y)):
                        vis |= 1 << y
                        stack.append(y)
            if vis == 0 or vis == full_mask:
                continue
            comp = full_mask ^ vis
            m1, ep1 = _eval_mask(vis)
            m2, ep2 = mol_mass - m1, mol_epack - ep1
            mask_cache[comp] = (m2, ep2)
            for m_int, fm, fep in ((vis, m1, ep1), (comp, m2, ep2)):
                nid = _add_node(2, 5, m_int, b1, b2, bs, 0, fm, fep, fused_cap)
                if nid >= 0:
                    _add_edge(0, nid, 2, bs)
                    fused_frags.append((m_int, nid, b1, b2, bs))

    # =========================================================================
    # DEPTH 3A: 3-bond acyclic cascades (depth2_acyc & labile_acyc — tri-glycosides/peptides/lipids!)
    # =========================================================================
    labile_ah = [x for x in acyc_halves if x[0] <= 3] or acyc_halves[:16]
    d3a_cap = min(cleave_budget, len(nodes) + max(40, int(0.42 * max(0, cleave_budget - len(nodes)))))
    for am, anid, b1, b2 in acyc2_frags:
        if len(nodes) >= d3a_cap:
            break
        for _ta, ba, ma, _na, mb, _nb in labile_ah:
            if len(nodes) >= d3a_cap:
                break
            if ba == b1 or ba == b2:
                continue
            if ((am >> bond_u_l[ba]) & 1) and ((am >> bond_v_l[ba]) & 1):
                for inter in (am & ma, am & mb):
                    if inter and inter != am:
                        if (inter, 0) in state_to_id:
                            _add_edge(anid, state_to_id[(inter, 0)], 0, ba)
                        else:
                            fm, fep = _eval_mask(inter)
                            nid = _add_node(3, 6, inter, b1, b2, ba, 0, fm, fep, d3a_cap)
                            if nid >= 0:
                                _add_edge(anid, nid, 0, ba)

    # =========================================================================
    # DEPTH 3B: Ring + 2-acyc 4-BOND CASCADES! (e.g., diglycoside loses BOTH sugars + core RDA!)
    #   Computes BOTH (depth2_ring_exo & labile_acyc) AND (depth2_acyc & top_ring_frags) in O(1) bitwise!
    # =========================================================================
    d3b_cap = min(cleave_budget, len(nodes) + max(44, int(0.68 * max(0, cleave_budget - len(nodes)))))
    for rem_m, rnid, b1, b2, ba1 in ring_exo_frags:
        if len(nodes) >= d3b_cap:
            break
        for _ta, ba2, ma, _na, mb, _nb in labile_ah:
            if len(nodes) >= d3b_cap:
                break
            if ba2 == ba1:
                continue
            if ((rem_m >> bond_u_l[ba2]) & 1) and ((rem_m >> bond_v_l[ba2]) & 1):
                for inter in (rem_m & ma, rem_m & mb):
                    if inter and inter != rem_m:
                        if (inter, 0) in state_to_id:
                            _add_edge(rnid, state_to_id[(inter, 0)], 0, ba2)
                        else:
                            fm, fep = _eval_mask(inter)
                            nid = _add_node(3, 7, inter, b1, b2, ba2, 0, fm, fep, d3b_cap)
                            if nid >= 0:
                                _add_edge(rnid, nid, 0, ba2)

    # Also intersect top Depth-2 acyclic cores (aglycones!) with Depth-1 ring RDA halves
    if len(nodes) < d3b_cap and acyc2_frags and ring_frags:
        top_rings = ring_frags[:48]
        for am, anid, ba1, ba2 in acyc2_frags[:32]:
            if len(nodes) >= d3b_cap:
                break
            for rm, _rnid, rb1, rb2 in top_rings:
                if len(nodes) >= d3b_cap:
                    break
                inter = am & rm
                if inter and inter != am and inter != rm:
                    if (inter, 0) in state_to_id:
                        _add_edge(anid, state_to_id[(inter, 0)], 1, rb1)
                    else:
                        fm, fep = _eval_mask(inter)
                        nid = _add_node(3, 7, inter, rb1, rb2, ba1, 0, fm, fep, d3b_cap)
                        if nid >= 0:
                            _add_edge(anid, nid, 1, rb1)

    # =========================================================================
    # DEPTH 3C: Fused-ring + 1-acyc cascades (steroid/terpene/alkaloid core + exo cleavage)
    # =========================================================================
    for fm_m, fnid, b1, b2, bs in fused_frags:
        if len(nodes) >= cleave_budget:
            break
        for _ta, ba, ma, _na, mb, _nb in labile_ah:
            if len(nodes) >= cleave_budget:
                break
            if ((fm_m >> bond_u_l[ba]) & 1) and ((fm_m >> bond_v_l[ba]) & 1):
                for inter in (fm_m & ma, fm_m & mb):
                    if inter and inter != fm_m:
                        if (inter, 0) in state_to_id:
                            _add_edge(fnid, state_to_id[(inter, 0)], 0, ba)
                        else:
                            fm, fep = _eval_mask(inter)
                            nid = _add_node(3, 7, inter, b1, b2, ba, 0, fm, fep, cleave_budget)
                            if nid >= 0:
                                _add_edge(fnid, nid, 0, ba)

    # Fill any remaining cleavage budget from ring_overflow
    for m_int, b1, b2, fm, fep in ring_overflow:
        if len(nodes) >= cleave_budget:
            break
        nid = _add_node(1, 2, m_int, b1, b2, -1, 0, fm, fep, cleave_budget)
        if nid >= 0:
            _add_edge(0, nid, 1, b1)

    # =========================================================================
    # DEPTH 1C: Chemistry-valid Depth-0 parent neutral losses (36 NP losses)
    # =========================================================================
    parent_budget = max_frags - reserve_daughter
    for lid, rem_m, rem_ep in valid_parent_losses:
        nid = _add_node(1, 8, full_mask, -1, -1, -1, 1 + lid, rem_m, rem_ep, parent_budget)
        if nid >= 0:
            _add_edge(0, nid, 3, -1)

    # =========================================================================
    # DEPTH 2D/3D: Targeted secondary neutral-loss daughters on top heavy Depth-1/2 intermediates!
    #   Only attaches losses NOT covered by carrier channels (C2H2O, HCOOH, CH3COOH, H2O+CO2,
    #   CH3OH, C2H4, hexose, deoxyhexose, pentose, glucuronide) when fragment mass >= 140 Da!
    # =========================================================================
    if include_daughter_losses and len(nodes) < max_frags:
        # Pick top heavy labile Depth-1 & Depth-2 intermediates (sorted by mass descending, depth ascending)
        heavy_cands: list[tuple[int, float, int]] = []
        for idx in range(1, len(nodes)):
            d, k, _m, _b1, _b2, _b3, lv, fm, _ep = nodes[idx]
            if d in (1, 2) and k in (1, 2, 3, 4, 8) and fm >= 140.0 and lv == 0:
                heavy_cands.append((d, -fm, idx))
        heavy_cands.sort()
        # Cap parents to top 16 heavy intermediates so daughter losses stay clean and specific!
        for _d, _nfm, p_idx in heavy_cands[:16]:
            if len(nodes) >= max_frags:
                break
            p_depth, _pk, p_mask, pb1, pb2, pb3, _plv, p_mass, p_ep = nodes[p_idx]
            child_depth = min(3, p_depth + 1)
            for dlid, dlmass, dreq, dreq_p in _DAUGHTER_LOSS_PACKED:
                if len(nodes) >= max_frags:
                    break
                rem_m = p_mass - dlmass
                if rem_m >= MIN_FRAG_MZ and _elem_ge(p_ep, dreq):
                    nid = _add_node(
                        child_depth, 9, p_mask, pb1, pb2, pb3,
                        1 + N_LOSSES + dlid, rem_m, p_ep - dreq_p, max_frags,
                    )
                    if nid >= 0:
                        _add_edge(p_idx, nid, 4, -1)

    # Pack into compact NumPy arrays
    nf = len(nodes)
    frag_depth = np.empty(nf, dtype=np.uint8)
    frag_kind = np.empty(nf, dtype=np.uint8)
    frag_mask_lo = np.empty(nf, dtype=np.uint64)
    frag_mask_hi = np.empty(nf, dtype=np.uint64)
    frag_cut_b1 = np.empty(nf, dtype=np.int16)
    frag_cut_b2 = np.empty(nf, dtype=np.int16)
    frag_cut_b3 = np.empty(nf, dtype=np.int16)
    frag_loss_vocab = np.empty(nf, dtype=np.uint8)
    frag_mass = np.empty(nf, dtype=np.float32)
    frag_elem = np.empty((nf, ELEM_DIM), dtype=np.uint8)

    u64_mask = (1 << 64) - 1
    for i, (d, k, m_int, b1, b2, b3, lv, fm, ep) in enumerate(nodes):
        frag_depth[i] = d
        frag_kind[i] = k
        frag_mask_lo[i] = m_int & u64_mask
        frag_mask_hi[i] = (m_int >> 64) & u64_mask
        frag_cut_b1[i] = b1
        frag_cut_b2[i] = b2
        frag_cut_b3[i] = b3
        frag_loss_vocab[i] = lv
        frag_mass[i] = fm
        frag_elem[i] = _unpack_elem_u8(ep)

    ne = len(dag_edges)
    dag_src = np.empty(ne, dtype=np.int16)
    dag_dst = np.empty(ne, dtype=np.int16)
    dag_edge_kind = np.empty(ne, dtype=np.uint8)
    dag_edge_bond = np.empty(ne, dtype=np.int16)
    dag_edge_dmz = np.empty(ne, dtype=np.float32)
    for i, (s, dst, ek, eb, dmz) in enumerate(dag_edges):
        dag_src[i] = s
        dag_dst[i] = dst
        dag_edge_kind[i] = ek
        dag_edge_bond[i] = eb
        dag_edge_dmz[i] = dmz

    mol_elem = np.array(_unpack_elem_u8(mol_epack), dtype=np.uint8)
    return SubDAGGraph(
        canonical_smiles=canon,
        n_atoms=n,
        n_bonds=n_bonds,
        n_frags=nf,
        n_dag_edges=ne,
        mol_mass=float(mol_mass),
        mol_elem=mol_elem,
        atom_cat=atom_cat,
        atom_cont=atom_cont,
        bond_u=bond_u,
        bond_v=bond_v,
        bond_cat=bond_cat,
        frag_depth=frag_depth,
        frag_kind=frag_kind,
        frag_mask_lo=frag_mask_lo,
        frag_mask_hi=frag_mask_hi,
        frag_cut_b1=frag_cut_b1,
        frag_cut_b2=frag_cut_b2,
        frag_cut_b3=frag_cut_b3,
        frag_loss_vocab=frag_loss_vocab,
        frag_mass=frag_mass,
        frag_elem=frag_elem,
        dag_src=dag_src,
        dag_dst=dag_dst,
        dag_edge_kind=dag_edge_kind,
        dag_edge_bond=dag_edge_bond,
        dag_edge_dmz=dag_edge_dmz,
    )


def save_subdag_cache_npz(path: Any, graphs: list[SubDAGGraph | None]) -> None:
    """Save a list of `SubDAGGraph | None` into a 100% zero-pickle (`allow_pickle=False`) CSR `.npz`."""
    n = len(graphs)
    valid = np.array([g is not None for g in graphs], dtype=np.bool_)
    mol_mass = np.array([g.mol_mass if g is not None else 0.0 for g in graphs], dtype=np.float32)
    mol_elem = np.zeros((n, ELEM_DIM), dtype=np.uint8)
    a_ptr = np.zeros(n + 1, dtype=np.int64)
    b_ptr = np.zeros(n + 1, dtype=np.int64)
    f_ptr = np.zeros(n + 1, dtype=np.int64)
    d_ptr = np.zeros(n + 1, dtype=np.int64)
    for i, g in enumerate(graphs):
        if g is not None:
            mol_elem[i] = g.mol_elem
            a_ptr[i + 1] = a_ptr[i] + g.n_atoms
            b_ptr[i + 1] = b_ptr[i] + g.n_bonds
            f_ptr[i + 1] = f_ptr[i] + g.n_frags
            d_ptr[i + 1] = d_ptr[i] + g.n_dag_edges
        else:
            a_ptr[i + 1] = a_ptr[i]
            b_ptr[i + 1] = b_ptr[i]
            f_ptr[i + 1] = f_ptr[i]
            d_ptr[i + 1] = d_ptr[i]

    na_t, nb_t, nf_t, nd_t = int(a_ptr[-1]), int(b_ptr[-1]), int(f_ptr[-1]), int(d_ptr[-1])
    atom_cat = np.empty((na_t, 9), dtype=np.uint8)
    atom_cont = np.empty((na_t, ATOM_CONT_DIM), dtype=np.float32)
    bond_u = np.empty(nb_t, dtype=np.uint8)
    bond_v = np.empty(nb_t, dtype=np.uint8)
    bond_cat = np.empty((nb_t, 8), dtype=np.uint8)
    frag_depth = np.empty(nf_t, dtype=np.uint8)
    frag_kind = np.empty(nf_t, dtype=np.uint8)
    frag_mask_lo = np.empty(nf_t, dtype=np.uint64)
    frag_mask_hi = np.empty(nf_t, dtype=np.uint64)
    frag_cut_b1 = np.empty(nf_t, dtype=np.int16)
    frag_cut_b2 = np.empty(nf_t, dtype=np.int16)
    frag_cut_b3 = np.empty(nf_t, dtype=np.int16)
    frag_loss_vocab = np.empty(nf_t, dtype=np.uint8)
    frag_mass = np.empty(nf_t, dtype=np.float32)
    frag_elem = np.empty((nf_t, ELEM_DIM), dtype=np.uint8)
    dag_src = np.empty(nd_t, dtype=np.int16)
    dag_dst = np.empty(nd_t, dtype=np.int16)
    dag_edge_kind = np.empty(nd_t, dtype=np.uint8)
    dag_edge_bond = np.empty(nd_t, dtype=np.int16)
    dag_edge_dmz = np.empty(nd_t, dtype=np.float32)

    for i, g in enumerate(graphs):
        if g is None:
            continue
        a0, a1 = int(a_ptr[i]), int(a_ptr[i + 1])
        b0, b1 = int(b_ptr[i]), int(b_ptr[i + 1])
        f0, f1 = int(f_ptr[i]), int(f_ptr[i + 1])
        d0, d1 = int(d_ptr[i]), int(d_ptr[i + 1])
        atom_cat[a0:a1] = g.atom_cat
        atom_cont[a0:a1] = g.atom_cont
        bond_u[b0:b1] = g.bond_u
        bond_v[b0:b1] = g.bond_v
        bond_cat[b0:b1] = g.bond_cat
        frag_depth[f0:f1] = g.frag_depth
        frag_kind[f0:f1] = g.frag_kind
        frag_mask_lo[f0:f1] = g.frag_mask_lo
        frag_mask_hi[f0:f1] = g.frag_mask_hi
        frag_cut_b1[f0:f1] = g.frag_cut_b1
        frag_cut_b2[f0:f1] = g.frag_cut_b2
        frag_cut_b3[f0:f1] = g.frag_cut_b3
        frag_loss_vocab[f0:f1] = g.frag_loss_vocab
        frag_mass[f0:f1] = g.frag_mass
        frag_elem[f0:f1] = g.frag_elem
        dag_src[d0:d1] = g.dag_src
        dag_dst[d0:d1] = g.dag_dst
        dag_edge_kind[d0:d1] = g.dag_edge_kind
        dag_edge_bond[d0:d1] = g.dag_edge_bond
        dag_edge_dmz[d0:d1] = g.dag_edge_dmz

    np.savez(
        path,
        valid=valid, mol_mass=mol_mass, mol_elem=mol_elem,
        a_ptr=a_ptr, b_ptr=b_ptr, f_ptr=f_ptr, d_ptr=d_ptr,
        atom_cat=atom_cat, atom_cont=atom_cont,
        bond_u=bond_u, bond_v=bond_v, bond_cat=bond_cat,
        frag_depth=frag_depth, frag_kind=frag_kind,
        frag_mask_lo=frag_mask_lo, frag_mask_hi=frag_mask_hi,
        frag_cut_b1=frag_cut_b1, frag_cut_b2=frag_cut_b2, frag_cut_b3=frag_cut_b3,
        frag_loss_vocab=frag_loss_vocab, frag_mass=frag_mass, frag_elem=frag_elem,
        dag_src=dag_src, dag_dst=dag_dst, dag_edge_kind=dag_edge_kind,
        dag_edge_bond=dag_edge_bond, dag_edge_dmz=dag_edge_dmz,
    )


def load_subdag_cache_npz(path: Any, smiles_list: list[str] | None = None) -> list[SubDAGGraph | None]:
    """Load `SubDAGGraph | None` list strictly via `allow_pickle=False`."""
    with np.load(path, allow_pickle=False) as z:
        valid = z["valid"]
        mol_mass = z["mol_mass"]
        mol_elem = z["mol_elem"]
        a_ptr, b_ptr, f_ptr, d_ptr = z["a_ptr"], z["b_ptr"], z["f_ptr"], z["d_ptr"]
        atom_cat, atom_cont = z["atom_cat"], z["atom_cont"]
        bond_u, bond_v, bond_cat = z["bond_u"], z["bond_v"], z["bond_cat"]
        frag_depth, frag_kind = z["frag_depth"], z["frag_kind"]
        frag_mask_lo, frag_mask_hi = z["frag_mask_lo"], z["frag_mask_hi"]
        frag_cut_b1, frag_cut_b2, frag_cut_b3 = z["frag_cut_b1"], z["frag_cut_b2"], z["frag_cut_b3"]
        frag_loss_vocab, frag_mass, frag_elem = z["frag_loss_vocab"], z["frag_mass"], z["frag_elem"]
        dag_src, dag_dst, dag_edge_kind = z["dag_src"], z["dag_dst"], z["dag_edge_kind"]
        dag_edge_bond, dag_edge_dmz = z["dag_edge_bond"], z["dag_edge_dmz"]

    n = len(valid)
    out: list[SubDAGGraph | None] = [None] * n
    for i in range(n):
        if not valid[i]:
            continue
        a0, a1 = int(a_ptr[i]), int(a_ptr[i + 1])
        b0, b1 = int(b_ptr[i]), int(b_ptr[i + 1])
        f0, f1 = int(f_ptr[i]), int(f_ptr[i + 1])
        d0, d1 = int(d_ptr[i]), int(d_ptr[i + 1])
        out[i] = SubDAGGraph(
            canonical_smiles="" if smiles_list is None else str(smiles_list[i]),
            n_atoms=a1 - a0,
            n_bonds=b1 - b0,
            n_frags=f1 - f0,
            n_dag_edges=d1 - d0,
            mol_mass=float(mol_mass[i]),
            mol_elem=mol_elem[i],
            atom_cat=atom_cat[a0:a1],
            atom_cont=atom_cont[a0:a1],
            bond_u=bond_u[b0:b1],
            bond_v=bond_v[b0:b1],
            bond_cat=bond_cat[b0:b1],
            frag_depth=frag_depth[f0:f1],
            frag_kind=frag_kind[f0:f1],
            frag_mask_lo=frag_mask_lo[f0:f1],
            frag_mask_hi=frag_mask_hi[f0:f1],
            frag_cut_b1=frag_cut_b1[f0:f1],
            frag_cut_b2=frag_cut_b2[f0:f1],
            frag_cut_b3=frag_cut_b3[f0:f1],
            frag_loss_vocab=frag_loss_vocab[f0:f1],
            frag_mass=frag_mass[f0:f1],
            frag_elem=frag_elem[f0:f1],
            dag_src=dag_src[d0:d1],
            dag_dst=dag_dst[d0:d1],
            dag_edge_kind=dag_edge_kind[d0:d1],
            dag_edge_bond=dag_edge_bond[d0:d1],
            dag_edge_dmz=dag_edge_dmz[d0:d1],
        )
    return out

