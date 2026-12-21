# Vendored unchanged from pipeline/results/w16_big1_unfilt_2hop/archived_prm.py (the Big 1B / 1B-SYM two-hop beam
# tables and bridge swaps), so the live two-hop generator ships in the Kaggle code bundle, which leaves results/ out.
"""Conditional 2-Hop SMIRKS & 2-Cut Bridge MMPs Filtered by W13-C1 H1 PRM + FLARE v2 (Wave 14-3 T20).

Routes 2-step `CURATED_REACTIONS` (`vnp_2step`) and 2-cut scaffold-preserving COCONUT bridge MMPs
strictly to weak-parent / cluster-out queries:
    `!promoted & (max_1hop_modcos < 0.65 or n_live < 2)`

Applies a fast 2-stage CPU/GPU-free-of-extra-spectrum-passes PRM pruning funnel:
  1. Generate up to `max_raw_per_mol` (default 500) unique canonical candidates across:
       - Exact delta-targeted 2-hop `VNG.CURATED_REACTIONS` (`d1 + d2 == F_target - F_parent`)
         from grounded reference parents (and optional `#59v2` predicted parents)
       - 2-cut scaffold-preserving COCONUT bridge MMPs (`rdMMPA.FragmentMol(maxCuts=2)` linker
         swaps + 2-site scaffold-preserving R-group swaps from `coconut_mmp_lib.json`)
     Strictly enforcing:
       - exact formula conservation (`rules.pack_keys == target_fkey`)
       - `cand_key != seed_key` (and `cand_key != best_parent_key`)
       - `cand_key not in known_set` (exempting only `deleted_keys` in Condition B)
       - RDKit sanitization, simulability, chemical sanity, and `strict_tier3b` parent exclusion
  2. Stage 1a (`All -> Top-30`): Bit-packed `W13-C1 H1` (`FP5286` CSR dot product
     `Y_cand @ mean_fp_logits`, 0 extra spectrum forward passes, bit-exact parity with T09).
  3. Stage 1b (`Top-30 -> Top-10`): `0.45 * z(h1_bce) + 0.55 * z(flare_v2)` (with safe NaN fallback
     when either channel is absent).

Zero imports from `pipeline.results.*` or `legacy-pipeline/` — safe for offline Kaggle/Colab.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import math
from multiprocessing import get_context
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMMPA
from rdkit.Chem.Scaffolds import MurckoScaffold

from pipeline.formula import rules
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR, TOL_DA
from pipeline.isomer_rank.library_match import COMPATIBLE_ADDUCTS
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS
from pipeline.threading_guard import mp_worker_initializer

RDLogger.DisableLog("rdApp.*")

VERSION = "1.0"

SOURCE_PRM_2HOP_SMIRKS = "prm_2hop_smirks"
SOURCE_PRM_2CUT_BRIDGE = "prm_2cut_bridge"
SOURCE_PRM_2SITE_MMP = "prm_2site_mmp"

FP5286_TOTAL_BITS = 5286
FP5286_PACKED_U64 = (FP5286_TOTAL_BITS + 63) // 64  # 83 uint64 words = 5312 bits

try:
    from numba import njit as _njit
except Exception:  # pragma: no cover - fallback when numba is unavailable
    def _njit(*_args, **_kwargs):
        def _wrap(fn):
            return fn
        return _wrap


# ---------------------------------------------------------------------------
# Configuration & Routing Predicate
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PRM2HopConfig:
    """Configuration for conditional 2-hop SMIRKS + 2-cut bridge MMP generation & PRM pruning."""
    # Routing gate: only fire on `!promoted & (max_1hop_modcos < max_1hop_modcos_gate or n_live < min_n_live_gate)`
    max_1hop_modcos_gate: float = 0.65
    min_n_live_gate: int = 2

    # Parent retrieval (reference library + optional predicted parents)
    min_parent_modcos: float = 0.45
    min_matched_peaks: int = 3
    max_parents_per_mol: int = 12
    max_bridge_parents_per_mol: int = 8

    # Raw candidate generation budgets (before PRM pruning)
    max_raw_per_mol: int = 500
    max_2hop_per_mol: int = 350
    max_bridge_per_mol: int = 150
    max_inter_per_d1: int = 8
    max_prod_step1: int = 6
    max_prod_step2: int = 6
    max_2site_mmp_per_parent: int = 20

    # Two-stage PRM pruning (`All -> Top-30 -> Top-10`)
    stage1a_top_k: int = 30
    stage1b_top_k: int = 10
    h1_weight: float = 0.45
    flare_weight: float = 0.55

    def validate(self) -> None:
        if not (0.0 <= float(self.max_1hop_modcos_gate) <= 1.0):
            raise ValueError(f"max_1hop_modcos_gate out of [0, 1]: {self.max_1hop_modcos_gate!r}")
        if int(self.min_n_live_gate) < 0:
            raise ValueError(f"min_n_live_gate must be >= 0: {self.min_n_live_gate!r}")
        if not (0.0 <= float(self.min_parent_modcos) <= 1.0):
            raise ValueError(f"min_parent_modcos out of [0, 1]: {self.min_parent_modcos!r}")
        if int(self.stage1b_top_k) < 1 or int(self.stage1a_top_k) < int(self.stage1b_top_k):
            raise ValueError(
                f"Require 1 <= stage1b_top_k <= stage1a_top_k, got {self.stage1b_top_k}, {self.stage1a_top_k}"
            )
        if not math.isfinite(float(self.h1_weight)) or float(self.h1_weight) < 0.0:
            raise ValueError(f"h1_weight must be finite >= 0: {self.h1_weight!r}")
        if not math.isfinite(float(self.flare_weight)) or float(self.flare_weight) < 0.0:
            raise ValueError(f"flare_weight must be finite >= 0: {self.flare_weight!r}")


def should_route_prm_2hop(
    *,
    promoted: bool,
    max_1hop_modcos: float,
    n_live: int,
    cfg: PRM2HopConfig | None = None,
) -> bool:
    """Strict routing predicate for T20 conditional 2-hop + 2-cut bridge generation.

    Fires ONLY on unpromoted weak-parent / cluster-out queries:
        `!promoted & (max_1hop_modcos < 0.65 or n_live < 2)`
    """
    c = cfg or PRM2HopConfig()
    if bool(promoted):
        return False
    mcos = float(max_1hop_modcos) if math.isfinite(float(max_1hop_modcos)) else 0.0
    return (mcos < float(c.max_1hop_modcos_gate)) or (int(n_live) < int(c.min_n_live_gate))


# ---------------------------------------------------------------------------
# Full Curated 2-Hop SMIRKS Catalog (all 67 VNG.CURATED_REACTIONS)
# ---------------------------------------------------------------------------

def _add_deltas(d1: tuple[int, ...], d2: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(a + b for a, b in zip(d1, d2))


def _sub_deltas(d1: tuple[int, ...], d2: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(a - b for a, b in zip(d1, d2))


def _build_full_curated_2hop_catalog() -> tuple[
    dict[tuple[int, ...], tuple[VNG.Reaction, ...]],
    dict[tuple[int, ...], tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]],
    tuple[tuple[int, ...], ...],
]:
    """Build exact delta-targeted 2-hop pairs over all `VNG.CURATED_REACTIONS`."""
    by_d1: dict[tuple[int, ...], list[VNG.Reaction]] = defaultdict(list)
    for rxn in VNG.CURATED_REACTIONS:
        by_d1[rxn.delta].append(rxn)
    by_d1_frozen = {k: tuple(v) for k, v in by_d1.items()}
    d1_keys = list(by_d1_frozen.keys())

    by_d2: dict[tuple[int, ...], list[tuple[tuple[int, ...], tuple[int, ...]]]] = defaultdict(list)
    for a in d1_keys:
        for b in d1_keys:
            s = _add_deltas(a, b)
            # Canonicalize pair order when a != b only if needed; keep both (a, b) and (b, a)
            # because SMIRKS reactions do not always commute (e.g. dehydroxylation -> acetylation).
            if (a, b) not in by_d2[s]:
                by_d2[s].append((a, b))
    by_d2_frozen = {k: tuple(v) for k, v in by_d2.items()}
    return by_d1_frozen, by_d2_frozen, tuple(by_d2_frozen.keys())


CURATED_1HOP_BY_DELTA, CURATED_2HOP_BY_DELTA, CURATED_2HOP_DELTAS = _build_full_curated_2hop_catalog()


# ---------------------------------------------------------------------------
# 2-Cut Scaffold-Preserving Bridge Catalog (generic NP linkers, zero data leak)
# ---------------------------------------------------------------------------

# High-frequency 2-attachment natural-product linkers/bridges with [*:1] and [*:2].
_BRIDGE_LINKERS: tuple[str, ...] = (
    "[*:1]C[*:2]",                 # -CH2-
    "[*:1]O[*:2]",                 # -O-
    "[*:1]N[*:2]",                 # -NH-
    "[*:1]S[*:2]",                 # -S-
    "[*:1]CC[*:2]",                # -CH2-CH2-
    "[*:1]C=C[*:2]",               # -CH=CH-
    "[*:1]CO[*:2]",                # -CH2-O-
    "[*:1]OC[*:2]",                # -O-CH2-
    "[*:1]C(=O)[*:2]",             # -C(=O)-
    "[*:1]C(O)[*:2]",              # -CH(OH)-
    "[*:1]C(=O)O[*:2]",            # -C(=O)-O-
    "[*:1]OC(=O)[*:2]",            # -O-C(=O)-
    "[*:1]C(=O)N[*:2]",            # -C(=O)-NH-
    "[*:1]NC(=O)[*:2]",            # -NH-C(=O)-
    "[*:1]C(=O)C[*:2]",            # -C(=O)-CH2-
    "[*:1]CC(=O)[*:2]",            # -CH2-C(=O)-
    "[*:1]CCC[*:2]",               # -CH2-CH2-CH2-
    "[*:1]CC=C[*:2]",              # -CH2-CH=CH-
    "[*:1]C=CC[*:2]",              # -CH=CH-CH2-
    "[*:1]C(C)[*:2]",              # -CH(CH3)-
    "[*:1]N(C)[*:2]",              # -N(CH3)-
    "[*:1]COC[*:2]",               # -CH2-O-CH2-
    "[*:1]OCC[*:2]",               # -O-CH2-CH2-
    "[*:1]CCO[*:2]",               # -CH2-CH2-O-
    "[*:1]C(O)C[*:2]",             # -CH(OH)-CH2-
    "[*:1]CC(O)[*:2]",             # -CH2-CH(OH)-
)


def _bridge_counts(smi: str) -> tuple[int, ...] | None:
    """Exact element counts of a 2-dummy bridge SMILES (ignoring dummy atoms)."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    c = MEG._formula_counts_mol(m)
    if c is None:
        return None
    return tuple(int(x) for x in c)


def _build_bridge_catalog() -> tuple[
    dict[tuple[int, ...], tuple[tuple[str, str], ...]],
    tuple[tuple[int, ...], ...],
    dict[str, tuple[int, ...]],
]:
    """Build exact-delta-indexed `(src_bridge_canon, dst_bridge_smi)` 2-cut bridge swaps."""
    canon_to_counts: dict[str, tuple[int, ...]] = {}
    canon_to_smi: dict[str, str] = {}
    for smi in _BRIDGE_LINKERS:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        csmi = Chem.MolToSmiles(m, canonical=True)
        cnt = _bridge_counts(csmi)
        if cnt is None:
            continue
        canon_to_counts[csmi] = cnt
        canon_to_smi[csmi] = smi

    by_delta: dict[tuple[int, ...], list[tuple[str, str]]] = defaultdict(list)
    keys = sorted(canon_to_counts.keys())
    for b1 in keys:
        c1 = canon_to_counts[b1]
        for b2 in keys:
            if b1 == b2:
                continue
            c2 = canon_to_counts[b2]
            d = _sub_deltas(c2, c1)
            by_delta[d].append((b1, b2))
    by_delta_frozen = {k: tuple(v) for k, v in by_delta.items()}
    return by_delta_frozen, tuple(by_delta_frozen.keys()), canon_to_counts


BRIDGE_SWAPS_BY_DELTA, BRIDGE_DELTAS, BRIDGE_CANON_COUNTS = _build_bridge_catalog()


# ---------------------------------------------------------------------------
# Chemistry Helpers
# ---------------------------------------------------------------------------

def _plain_ik14(smi: str) -> str | None:
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        ik = Chem.MolToInchiKey(mol)
        return ik[:14] if (ik and len(ik) >= 14) else None
    except Exception:
        return None


def _murcko_scaffold_smiles(mol: Chem.Mol) -> str:
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is None or scaf.GetNumAtoms() == 0:
            return ""
        Chem.RemoveStereochemistry(scaf)
        return Chem.MolToSmiles(scaf, canonical=True)
    except Exception:
        return ""


def _exact_formula_key(mol: Chem.Mol) -> int | None:
    c = MEG._formula_counts_mol(mol)
    if c is None or (c < 0).any() or (c > rules.KEY_MAX).any():
        return None
    return int(rules.pack_keys(c[None, :])[0])


def _stitch_2cut_bridge(context_smi: str, new_bridge_smi: str) -> Chem.Mol | None:
    """Stitch a 2-dummy context (`[*:1]` and `[*:2]`) with a 2-dummy bridge (`[*:1]` and `[*:2]`)."""
    m_ctx = Chem.MolFromSmiles(context_smi)
    m_br = Chem.MolFromSmiles(new_bridge_smi)
    if m_ctx is None or m_br is None:
        return None
    comb = Chem.CombineMols(m_ctx, m_br)
    rw = Chem.RWMol(comb)
    # Match dummy atoms by map num (1 with 1, 2 with 2)
    by_map: dict[int, list[int]] = defaultdict(list)
    for a in rw.GetAtoms():
        if a.GetAtomicNum() == 0:
            mnum = a.GetAtomMapNum() or a.GetIsotope()
            by_map[mnum].append(a.GetIdx())
    if sorted(by_map.keys()) != [1, 2] or len(by_map[1]) != 2 or len(by_map[2]) != 2:
        return None

    dummies_to_remove: list[int] = []
    for mnum in (1, 2):
        d0, d1 = by_map[mnum]
        n0 = rw.GetAtomWithIdx(d0).GetNeighbors()
        n1 = rw.GetAtomWithIdx(d1).GetNeighbors()
        if len(n0) != 1 or len(n1) != 1:
            return None
        a0, a1 = n0[0].GetIdx(), n1[0].GetIdx()
        if a0 == a1 or rw.GetBondBetweenAtoms(a0, a1) is not None:
            return None
        rw.AddBond(a0, a1, Chem.BondType.SINGLE)
        dummies_to_remove.extend([d0, d1])

    for d in sorted(dummies_to_remove, reverse=True):
        rw.RemoveAtom(d)
    try:
        mol = rw.GetMol()
        Chem.SanitizeMol(mol)
        Chem.RemoveStereochemistry(mol)
        if len(Chem.GetMolFrags(mol)) != 1:
            return None
        return mol
    except Exception:
        return None


def apply_2cut_bridge_swaps(
    parent_mol: Chem.Mol,
    target_fkey: int,
    delta: tuple[int, ...],
    *,
    max_products: int = 24,
) -> list[tuple[str, str]]:
    """Apply exact-delta 2-cut bridge swaps to `parent_mol` via `rdMMPA.FragmentMol(maxCuts=2)`.

    Returns list of `(canonical_smiles, bridge_label)` guaranteed to conserve `target_fkey`.
    """
    swaps = BRIDGE_SWAPS_BY_DELTA.get(delta, ())
    if not swaps:
        return []
    swap_map: dict[str, list[str]] = defaultdict(list)
    for b_src, b_dst in swaps:
        swap_map[b_src].append(b_dst)

    parent_ri = parent_mol.GetRingInfo()
    parent_small_rings = sum(1 for r in parent_ri.AtomRings() if len(r) <= 4)

    try:
        frags = rdMMPA.FragmentMol(
            parent_mol,
            maxCuts=2,
            resultsAsMols=False,
            maxCutBonds=20,
            pattern="[#6+0;!$(*=,#[!#6])]!@!=!#[!#0]",
        )
    except Exception:
        return []

    out: list[tuple[str, str]] = []
    seen_smis: set[str] = set()
    for core_smi, chains_smi in frags:
        if not core_smi or not chains_smi:
            continue
        # For a 2-cut, `core_smi` is the middle bridge with 2 dummies ([*:1], [*:2])
        # and `chains_smi` is the two disconnected terminal fragments with [*:1] and [*:2].
        if core_smi.count("*") != 2 or chains_smi.count("*") != 2:
            continue
        m_core = Chem.MolFromSmiles(core_smi)
        if m_core is None:
            continue
        # Normalize isotope labels to atom-map numbers [*:1], [*:2]
        for a in m_core.GetAtoms():
            if a.GetAtomicNum() == 0:
                iso = a.GetIsotope()
                if iso in (1, 2):
                    a.SetIsotope(0)
                    a.SetAtomMapNum(iso)
        canon_core = Chem.MolToSmiles(m_core, canonical=True)
        dst_list = swap_map.get(canon_core)
        if not dst_list:
            continue

        # Normalize chains_smi dummies to [*:1], [*:2] as well
        m_ch = Chem.MolFromSmiles(chains_smi)
        if m_ch is None:
            continue
        for a in m_ch.GetAtoms():
            if a.GetAtomicNum() == 0:
                iso = a.GetIsotope()
                if iso in (1, 2):
                    a.SetIsotope(0)
                    a.SetAtomMapNum(iso)
        norm_chains = Chem.MolToSmiles(m_ch, canonical=True)

        for b_dst in dst_list:
            cand = _stitch_2cut_bridge(norm_chains, b_dst)
            if cand is None:
                continue
            if not MEG._is_simulable_and_sane(cand, parent_small_rings=parent_small_rings):
                continue
            if _exact_formula_key(cand) != int(target_fkey):
                continue
            csmi = Chem.MolToSmiles(cand, canonical=True)
            if csmi in seen_smis:
                continue
            seen_smis.add(csmi)
            out.append((csmi, f"bridge2cut:{canon_core}->{b_dst}"))
            if len(out) >= max_products:
                return out
    return out


def apply_2site_scaffold_mmp_swaps(
    parent_mol: Chem.Mol,
    target_counts: np.ndarray,
    target_fkey: int,
    delta: tuple[int, ...],
    mmp_lib: MEG.MMPLibrary,
    *,
    max_products: int = 20,
    max_step1_deltas: int = 12,
    max_inter_per_d1: int = 4,
) -> list[tuple[str, str]]:
    """Apply 2-site scaffold-preserving COCONUT 1-cut MMP edits (`d1 + d2 == delta`).

    Strictly preserves `parent_mol`'s Murcko scaffold (when non-empty) and exact `target_fkey`.
    """
    parent_scaf = _murcko_scaffold_smiles(parent_mol)
    p_counts = MEG._formula_counts_mol(parent_mol)
    if p_counts is None:
        return []
    parent_smi = Chem.MolToSmiles(parent_mol, isomericSmiles=False)

    # Candidate d1 deltas from top-frequency MMP deltas where `delta - d1` is also in mmp_lib
    d_counts = mmp_lib.delta_counts
    top_d1s: list[tuple[int, tuple[int, ...], tuple[int, ...]]] = []
    for d1, c1 in d_counts.items():
        d2 = _sub_deltas(delta, d1)
        c2 = d_counts.get(d2)
        if not c2:
            continue
        top_d1s.append((int(c1) + int(c2), d1, d2))
    if not top_d1s:
        return []
    top_d1s.sort(key=lambda x: -x[0])

    out: list[tuple[str, str]] = []
    seen_smis: set[str] = set()
    for _sc, d1, d2 in top_d1s[:max_step1_deltas]:
        inter_counts = p_counts + np.asarray(d1, dtype=np.int64)
        if (inter_counts < 0).any() or (inter_counts > rules.KEY_MAX).any():
            continue
        if not rules.valid(inter_counts)[0]:
            continue
        inter_fkey = int(rules.pack_keys(inter_counts[None, :])[0])
        step1_hits = MEG.apply_mmp_transforms_to_mol(
            parent_smi,
            inter_fkey,
            d1,
            mmp_lib,
            max_products=max_inter_per_d1,
        )
        for h1 in step1_hits:
            is_smi = str(h1["smiles"])
            lbl1 = str(h1["mmp_tx"])
            step2_hits = MEG.apply_mmp_transforms_to_mol(
                is_smi,
                target_fkey,
                d2,
                mmp_lib,
                max_products=4,
            )
            for h2 in step2_hits:
                c_smi = str(h2["smiles"])
                lbl2 = str(h2["mmp_tx"])
                if c_smi in seen_smis:
                    continue
                cmol = Chem.MolFromSmiles(c_smi)
                if cmol is None:
                    continue
                if _exact_formula_key(cmol) != int(target_fkey):
                    continue
                if parent_scaf and _murcko_scaffold_smiles(cmol) != parent_scaf:
                    continue
                seen_smis.add(c_smi)
                out.append((c_smi, f"mmp2site:{lbl1}+{lbl2}"))
                if len(out) >= max_products:
                    return out
    return out


# ---------------------------------------------------------------------------
# Fast CPU Bit-Packed FP5286 W13-C1 H1 BCE Pre-Filter (Parity with T09)
# ---------------------------------------------------------------------------

def pack_fp5286_u64(bits: np.ndarray) -> np.ndarray:
    """Pack `(N, 5286)` uint8 `{0, 1}` into `(N, 83)` uint64 (little-endian bit order)."""
    arr = np.asarray(bits, dtype=np.uint8)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[-1] != FP5286_TOTAL_BITS:
        raise ValueError(f"Expected last dim {FP5286_TOTAL_BITS}, got {arr.shape[-1]}")
    packed_u8 = np.packbits(arr, axis=-1, bitorder="little")  # (N, 661)
    pad_bytes = FP5286_PACKED_U64 * 8 - packed_u8.shape[-1]  # 3 bytes
    if pad_bytes > 0:
        packed_u8 = np.concatenate([packed_u8, np.zeros((arr.shape[0], pad_bytes), dtype=np.uint8)], axis=-1)
    return np.ascontiguousarray(packed_u8).view(np.uint64)


@_njit(cache=True)
def _u64_to_csr(packed_u64: np.ndarray, popcnt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert `(N, 83)` uint64 bit-packed FP5286 into CSR `(bit_idx: uint16, offsets: int64)`."""
    n = packed_u64.shape[0]
    n_words = packed_u64.shape[1]
    offsets = np.empty(n + 1, dtype=np.int64)
    total = 0
    for i in range(n):
        offsets[i] = total
        total += int(popcnt[i])
    offsets[n] = total
    bit_idx = np.empty(total, dtype=np.uint16)
    pos = 0
    for i in range(n):
        for w in range(n_words):
            word = packed_u64[i, w]
            if word == 0:
                continue
            base = w * 64
            for b in range(64):
                if (word >> np.uint64(b)) & np.uint64(1):
                    idx_b = base + b
                    if idx_b < 5286:
                        bit_idx[pos] = np.uint16(idx_b)
                        pos += 1
    return bit_idx, offsets


@_njit(cache=True)
def _score_h1_bce_csr(
    cand_idx: np.ndarray,
    bit_idx: np.ndarray,
    offsets: np.ndarray,
    h1_logits: np.ndarray,
) -> np.ndarray:
    """Compute exact `h1_bce = Y_cand @ h1_logits` over CSR bit-packed FP5286."""
    m = cand_idx.shape[0]
    bce_s = np.empty(m, dtype=np.float32)
    for j in range(m):
        i = cand_idx[j]
        s0 = offsets[i]
        s1 = offsets[i + 1]
        dl = 0.0
        for p in range(s0, s1):
            dl += h1_logits[bit_idx[p]]
        bce_s[j] = np.float32(dl)
    return bce_s


def featurize_smiles_fp5286_csr(
    smiles_list: Sequence[str],
    *,
    fp_bits_cache: dict[str, np.ndarray | None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute bit-packed FP5286 CSR `(bit_idx, offsets, popcnt, valid_mask)` for SMILES."""
    from pipeline.subformula_ranker.fp_targets import compute_fp_5286, mol_from_smiles_stereo_free

    n = len(smiles_list)
    if n == 0:
        return (
            np.empty(0, dtype=np.uint16),
            np.zeros(1, dtype=np.int64),
            np.empty(0, dtype=np.uint16),
            np.empty(0, dtype=bool),
        )
    fp_bits = np.zeros((n, FP5286_TOTAL_BITS), dtype=np.uint8)
    valid = np.zeros(n, dtype=bool)
    for i, smi in enumerate(smiles_list):
        s = str(smi) if smi else ""
        if not s:
            continue
        if fp_bits_cache is not None and s in fp_bits_cache:
            cached = fp_bits_cache[s]
            if cached is not None:
                fp_bits[i] = cached
                valid[i] = True
            continue
        mol = mol_from_smiles_stereo_free(s)
        if mol is None:
            if fp_bits_cache is not None:
                fp_bits_cache[s] = None
            continue
        bits = compute_fp_5286(mol)
        fp_bits[i] = bits
        valid[i] = True
        if fp_bits_cache is not None:
            fp_bits_cache[s] = bits

    popcnt = fp_bits.sum(axis=1, dtype=np.uint16)
    packed_u64 = pack_fp5286_u64(fp_bits)
    bit_idx, offsets = _u64_to_csr(packed_u64, popcnt)
    return bit_idx, offsets, popcnt, valid


def score_pairs_h1_bce(
    pairs: Sequence[tuple[str, str]],
    mean_fp_logits_by_mol: Mapping[str, np.ndarray | None] | None,
    h1_cache: dict[tuple[str, str], float],
    *,
    fp_bits_cache: dict[str, np.ndarray | None] | None = None,
) -> dict[str, Any]:
    """Score cache-miss `(mol_id, smiles)` pairs with bit-packed CPU `h1_bce = Y_cand @ mean_fp_logits`."""
    t0 = time.perf_counter()
    miss = [p for p in dict.fromkeys(pairs) if p not in h1_cache]
    if not miss:
        return {
            "n_miss": 0,
            "n_unique_smiles": 0,
            "n_scored": 0,
            "featurize_seconds": 0.0,
            "score_seconds": 0.0,
            "seconds": 0.0,
        }

    if not mean_fp_logits_by_mol:
        for p in miss:
            h1_cache[p] = float("nan")
        dt = time.perf_counter() - t0
        return {
            "n_miss": len(miss),
            "n_unique_smiles": 0,
            "n_scored": 0,
            "featurize_seconds": 0.0,
            "score_seconds": 0.0,
            "seconds": round(dt, 4),
        }

    by_mol: dict[str, list[str]] = defaultdict(list)
    valid_logits: dict[str, np.ndarray] = {}
    unique_smis: dict[str, int] = {}
    for m, s in miss:
        m_str = str(m)
        if m_str not in valid_logits:
            raw_lg = mean_fp_logits_by_mol.get(m_str)
            if raw_lg is not None:
                arr_lg = np.asarray(raw_lg, dtype=np.float32)
                if arr_lg.shape == (FP5286_TOTAL_BITS,) and bool(np.isfinite(arr_lg).all()):
                    valid_logits[m_str] = np.ascontiguousarray(arr_lg)
        if m_str not in valid_logits:
            h1_cache[(m_str, str(s))] = float("nan")
            continue
        s_str = str(s)
        by_mol[m_str].append(s_str)
        if s_str not in unique_smis:
            unique_smis[s_str] = len(unique_smis)

    if not unique_smis:
        dt = time.perf_counter() - t0
        return {
            "n_miss": len(miss),
            "n_unique_smiles": 0,
            "n_scored": 0,
            "featurize_seconds": 0.0,
            "score_seconds": 0.0,
            "seconds": round(dt, 4),
        }

    smi_list = [""] * len(unique_smis)
    for s_str, idx_s in unique_smis.items():
        smi_list[idx_s] = s_str

    t_feat0 = time.perf_counter()
    bit_idx, offsets, _popcnt, valid_smi = featurize_smiles_fp5286_csr(smi_list, fp_bits_cache=fp_bits_cache)
    t_feat = time.perf_counter() - t_feat0

    t_sc0 = time.perf_counter()
    n_scored = 0
    for m_str, smis_m in by_mol.items():
        c_idx = np.asarray([unique_smis[s] for s in smis_m], dtype=np.int64)
        bce_vals = _score_h1_bce_csr(c_idx, bit_idx, offsets, valid_logits[m_str])
        for s_str, ci, bv in zip(smis_m, c_idx, bce_vals):
            if valid_smi[int(ci)] and math.isfinite(float(bv)):
                h1_cache[(m_str, s_str)] = float(bv)
                n_scored += 1
            else:
                h1_cache[(m_str, s_str)] = float("nan")
    t_sc = time.perf_counter() - t_sc0
    dt = time.perf_counter() - t0
    return {
        "n_miss": len(miss),
        "n_unique_smiles": len(smi_list),
        "n_scored": int(n_scored),
        "featurize_seconds": round(t_feat, 4),
        "score_seconds": round(t_sc, 4),
        "seconds": round(dt, 4),
    }


# ---------------------------------------------------------------------------
# Grounded Parent Retrieval for 2-Hop SMIRKS + 2-Cut Bridge MMPs
# ---------------------------------------------------------------------------

def find_grounded_2hop_and_bridge_parents(
    mol_ids: Sequence[str],
    mol_top_formulas: Mapping[str, Sequence[int]],
    spectra: Mapping[str, Any],
    ref: Reference,
    parent_index: VNG.RefParentIndex,
    *,
    hidden: np.ndarray | None = None,
    visible: np.ndarray | None = None,
    excluded_parent_keys_by_mol: Mapping[str, set[str]] | None = None,
    deltas: Sequence[tuple[int, ...]] | None = None,
    max_parents_per_mol: int = 12,
    min_modcos: float = 0.45,
    min_matched_peaks: int = 3,
    cross_adduct: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Find reference-library parents reachable by exact 2-hop SMIRKS or 2-cut bridge deltas.

    Delegates to the vectorized Numba `VNG.find_grounded_parents` while strictly enforcing
    `hidden`/`visible` reference masks and `excluded_parent_keys_by_mol`.
    """
    use_deltas: tuple[tuple[int, ...], ...] = (
        tuple(deltas)
        if deltas is not None
        else tuple(dict.fromkeys((*CURATED_2HOP_DELTAS, *BRIDGE_DELTAS)))
    )
    parents_by_mol, _stats = VNG.find_grounded_parents(
        mol_ids,
        mol_top_formulas,
        spectra,
        ref,
        parent_index,
        hidden=hidden,
        visible=visible,
        excluded_parent_keys_by_mol=excluded_parent_keys_by_mol,
        deltas=use_deltas,
        max_parents_per_mol=int(max_parents_per_mol),
        min_modcos=float(min_modcos),
        min_matched_peaks=int(min_matched_peaks),
        cross_adduct=bool(cross_adduct),
    )
    out: dict[str, list[dict[str, Any]]] = {}
    for mid, plist in parents_by_mol.items():
        enriched: list[dict[str, Any]] = []
        for p in plist:
            pc = dict(p)
            tfk = int(pc["target_fkey"])
            t_counts = rules.unpack_keys(np.array([tfk], dtype=np.uint64))[0]
            pfk = VNG.parent_formula_key(t_counts, tuple(int(x) for x in pc["delta"]))
            if pfk is None:
                continue
            pc["parent_fkey"] = int(pfk)
            pc["parent_source"] = "ref"
            enriched.append(pc)
        out[str(mid)] = enriched
    return out


# ---------------------------------------------------------------------------
# Worker: Raw 2-Hop SMIRKS + 2-Cut Bridge + 2-Site MMP Generation
# ---------------------------------------------------------------------------

def _generate_prm_2hop_worker(
    args: tuple[
        str,
        list[dict[str, Any]],
        dict[int, set[str]],
        set[str],
        set[str],
        dict[str, Any] | None,
        PRM2HopConfig,
    ],
) -> tuple[str, list[dict[str, Any]]]:
    mid, plist, local_known, del_keys, excl_parent_keys, mmp_lib_data, cfg = args
    mmp_lib = MEG.MMPLibrary(mmp_lib_data) if mmp_lib_data is not None else None

    agg: dict[str, dict[str, Any]] = {}
    n_2hop_added = 0
    n_bridge_added = 0

    def _record_cand(
        *,
        smi: str,
        tfk: int,
        p: dict[str, Any],
        source_family: str,
        route_label: str,
        known_set: set[str],
    ) -> bool:
        ik14 = _plain_ik14(smi)
        if not ik14:
            return False
        pkey = str(p["parent_key"])
        # Strict invariant: cand_key != seed_key / parent_key
        if ik14 == pkey:
            return False
        if ik14 in known_set and ik14 not in del_keys:
            return False
        modcos = float(p["modcos"])
        rec = agg.get(ik14)
        if rec is None:
            agg[ik14] = {
                "molecule_id": mid,
                "key": ik14,
                "smiles": smi,
                "formula_key": int(tfk),
                "source_family": source_family,
                "parent_modcos": modcos,
                "parent_n_matched": int(p["n_matched"]),
                "best_parent_key": pkey,
                "best_reaction": route_label,
                "parent_is_np": bool(p.get("parent_is_np", False)),
                "parent_source": str(p.get("parent_source", "ref")),
                "n_routes": 1,
                "parent_keys": {pkey},
            }
            return True
        rec["n_routes"] += 1
        rec["parent_keys"].add(pkey)
        if modcos > rec["parent_modcos"]:
            rec["parent_modcos"] = modcos
            rec["parent_n_matched"] = int(p["n_matched"])
            rec["best_parent_key"] = pkey
            rec["best_reaction"] = route_label
            rec["parent_is_np"] = bool(p.get("parent_is_np", False))
            rec["parent_source"] = str(p.get("parent_source", "ref"))
        return False

    for p_idx, p in enumerate(plist):
        pkey = str(p["parent_key"])
        if pkey in excl_parent_keys:
            continue
        pmol = Chem.MolFromSmiles(str(p["parent_smiles"]))
        if pmol is None:
            continue
        tfk = int(p["target_fkey"])
        t_counts = rules.unpack_keys(np.array([tfk], dtype=np.uint64))[0]
        p_counts = rules.unpack_keys(np.array([int(p["parent_fkey"])], dtype=np.uint64))[0]
        delta = tuple(int(x) for x in p["delta"])
        known_set = local_known.get(tfk, set())

        # (A) Exact delta-targeted 2-hop CURATED_REACTIONS
        pairs_2h = CURATED_2HOP_BY_DELTA.get(delta, ())
        if pairs_2h and n_2hop_added < int(cfg.max_2hop_per_mol):
            by_d1: dict[tuple[int, ...], list[tuple[int, ...]]] = defaultdict(list)
            for d1, d2 in pairs_2h:
                by_d1[d1].append(d2)
            for d1, d2_list in by_d1.items():
                if n_2hop_added >= int(cfg.max_2hop_per_mol):
                    break
                inter_counts = p_counts + np.asarray(d1, dtype=np.int64)
                if (inter_counts < 0).any() or (inter_counts > rules.KEY_MAX).any():
                    continue
                if not rules.valid(inter_counts)[0]:
                    continue
                inter_smis: list[tuple[str, str]] = []
                seen_inter: set[str] = set()
                for r1 in CURATED_1HOP_BY_DELTA.get(d1, ()):
                    for ismi in VNG.apply_reaction_to_mol(
                        pmol, r1, inter_counts, max_products=int(cfg.max_prod_step1)
                    ):
                        if ismi not in seen_inter:
                            seen_inter.add(ismi)
                            inter_smis.append((ismi, r1.name))
                            if len(inter_smis) >= int(cfg.max_inter_per_d1):
                                break
                    if len(inter_smis) >= int(cfg.max_inter_per_d1):
                        break
                for ismi, r1_name in inter_smis:
                    if n_2hop_added >= int(cfg.max_2hop_per_mol):
                        break
                    imol = Chem.MolFromSmiles(ismi)
                    if imol is None:
                        continue
                    for d2 in d2_list:
                        for r2 in CURATED_1HOP_BY_DELTA.get(d2, ()):
                            for csmi in VNG.apply_reaction_to_mol(
                                imol, r2, t_counts, max_products=int(cfg.max_prod_step2)
                            ):
                                if _record_cand(
                                    smi=csmi,
                                    tfk=tfk,
                                    p=p,
                                    source_family=SOURCE_PRM_2HOP_SMIRKS,
                                    route_label=f"{r1_name}+{r2.name}",
                                    known_set=known_set,
                                ):
                                    n_2hop_added += 1
                                    if n_2hop_added >= int(cfg.max_2hop_per_mol):
                                        break
                            if n_2hop_added >= int(cfg.max_2hop_per_mol):
                                break

        # (B) 2-cut bridge MMPs + 2-site scaffold-preserving COCONUT MMPs
        if p_idx < int(cfg.max_bridge_parents_per_mol) and n_bridge_added < int(cfg.max_bridge_per_mol):
            for csmi, lbl in apply_2cut_bridge_swaps(pmol, tfk, delta, max_products=16):
                if _record_cand(
                    smi=csmi,
                    tfk=tfk,
                    p=p,
                    source_family=SOURCE_PRM_2CUT_BRIDGE,
                    route_label=lbl,
                    known_set=known_set,
                ):
                    n_bridge_added += 1
                    if n_bridge_added >= int(cfg.max_bridge_per_mol):
                        break

            if mmp_lib is not None and n_bridge_added < int(cfg.max_bridge_per_mol):
                for csmi, lbl in apply_2site_scaffold_mmp_swaps(
                    pmol,
                    t_counts,
                    tfk,
                    delta,
                    mmp_lib,
                    max_products=int(cfg.max_2site_mmp_per_parent),
                ):
                    if _record_cand(
                        smi=csmi,
                        tfk=tfk,
                        p=p,
                        source_family=SOURCE_PRM_2SITE_MMP,
                        route_label=lbl,
                        known_set=known_set,
                    ):
                        n_bridge_added += 1
                        if n_bridge_added >= int(cfg.max_bridge_per_mol):
                            break

        if len(agg) >= int(cfg.max_raw_per_mol):
            break

    rows: list[dict[str, Any]] = []
    for rec in agg.values():
        rec["n_parents"] = len(rec.pop("parent_keys"))
        rows.append(rec)
    rows.sort(key=lambda r: (-r["parent_modcos"], -r["n_parents"], -r["n_routes"], r["key"]))
    return mid, rows[: int(cfg.max_raw_per_mol)]


def generate_raw_prm_2hop_candidates(
    parents_by_mol: Mapping[str, list[dict[str, Any]]],
    idx: Index,
    *,
    deleted_keys_by_mol: Mapping[str, set[str]] | None = None,
    excluded_parent_keys_by_mol: Mapping[str, set[str]] | None = None,
    mmp_lib_data: dict[str, Any] | None = None,
    cfg: PRM2HopConfig | None = None,
    processes: int = 2,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Generate raw 2-hop SMIRKS + 2-cut bridge MMP candidates for routed molecules."""
    c = cfg or PRM2HopConfig()
    c.validate()
    t0 = time.perf_counter()

    needed_fkeys = {int(p["target_fkey"]) for plist in parents_by_mol.values() for p in plist}
    known_by_fkey: dict[int, set[str]] = {}
    for fk in sorted(needed_fkeys):
        a, b = idx.span(fk)
        known_by_fkey[fk] = set(idx.table.column("key").slice(a, b - a).to_pylist()) if b > a else set()

    tasks = []
    for mid, plist in parents_by_mol.items():
        if not plist:
            continue
        m_str = str(mid)
        local_known = {int(p["target_fkey"]): known_by_fkey[int(p["target_fkey"])] for p in plist}
        del_keys = set(deleted_keys_by_mol.get(m_str, ())) if deleted_keys_by_mol else set()
        excl_p = set(excluded_parent_keys_by_mol.get(m_str, ())) if excluded_parent_keys_by_mol else set()
        tasks.append((m_str, plist, local_known, del_keys, excl_p, mmp_lib_data, c))

    out: dict[str, list[dict[str, Any]]] = {str(m): [] for m in parents_by_mol}
    n_proc = min(max(1, int(processes)), max(1, len(tasks)))
    if n_proc > 1 and len(tasks) >= 8:
        with ProcessPoolExecutor(
            n_proc,
            mp_context=get_context("spawn"),
            initializer=mp_worker_initializer,
        ) as ex:
            for mid, rows in ex.map(_generate_prm_2hop_worker, tasks, chunksize=max(1, len(tasks) // (n_proc * 4))):
                out[mid] = rows
    else:
        for t in tasks:
            mid, rows = _generate_prm_2hop_worker(t)
            out[mid] = rows

    dt = time.perf_counter() - t0
    n_total = sum(len(v) for v in out.values())
    n_mols = max(1, len(parents_by_mol))
    return out, {
        "molecules_processed": len(parents_by_mol),
        "total_raw": int(n_total),
        "mean_raw_per_mol": round(n_total / n_mols, 2),
        "seconds": round(dt, 4),
        "ms_per_mol": round(1000.0 * dt / n_mols, 2),
    }


# ---------------------------------------------------------------------------
# Two-Stage PRM Pruning: All (~500) -> Top-30 (H1 BCE) -> Top-10 (0.45 H1 + 0.55 FLARE v2)
# ---------------------------------------------------------------------------

def _zscore_finite(arr: np.ndarray) -> np.ndarray:
    """Within-molecule z-score over finite entries (`0.0` where non-finite or zero-variance)."""
    out = np.zeros(len(arr), dtype=np.float64)
    fin = np.isfinite(arr)
    if int(fin.sum()) < 2:
        return out
    vals = arr[fin]
    mu = float(np.mean(vals))
    sd = float(np.std(vals))
    if sd > 1e-12:
        out[fin] = (vals - mu) / sd
    return out


def prune_stage1a_h1(
    raw_by_mol: Mapping[str, list[dict[str, Any]]],
    mean_fp_logits_by_mol: Mapping[str, np.ndarray | None] | None,
    *,
    top_k: int = 30,
    h1_cache: dict[tuple[str, str], float] | None = None,
    fp_bits_cache: dict[str, np.ndarray | None] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Stage 1a: Prune `All (up to 500) -> Top-30` per molecule via bit-packed `W13-C1 h1_bce`."""
    t0 = time.perf_counter()
    cache = h1_cache if h1_cache is not None else {}
    pairs = [
        (str(mid), str(r["smiles"]))
        for mid, rows in raw_by_mol.items()
        for r in rows
        if r.get("smiles")
    ]
    h1_diag = score_pairs_h1_bce(pairs, mean_fp_logits_by_mol, cache, fp_bits_cache=fp_bits_cache)

    top30_by_mol: dict[str, list[dict[str, Any]]] = {}
    for mid, rows in raw_by_mol.items():
        m_str = str(mid)
        scored_rows: list[dict[str, Any]] = []
        for r in rows:
            rc = dict(r)
            hb = float(cache.get((m_str, str(r["smiles"])), float("nan")))
            rc["stage1_h1_bce"] = hb
            scored_rows.append(rc)
        # Sort by finite h1_bce descending, then parent_modcos, n_parents, key (deterministic)
        scored_rows.sort(
            key=lambda x: (
                0 if math.isfinite(x["stage1_h1_bce"]) else 1,
                -x["stage1_h1_bce"] if math.isfinite(x["stage1_h1_bce"]) else 0.0,
                -float(x.get("parent_modcos", 0.0)),
                -int(x.get("n_parents", 0)),
                str(x["key"]),
            )
        )
        top30_by_mol[m_str] = scored_rows[: int(top_k)]

    dt = time.perf_counter() - t0
    n_in = sum(len(v) for v in raw_by_mol.values())
    n_out = sum(len(v) for v in top30_by_mol.values())
    return top30_by_mol, {
        "n_in": int(n_in),
        "n_out": int(n_out),
        "seconds": round(dt, 4),
        "us_per_cand": round(1e6 * dt / max(1, n_in), 2),
        **h1_diag,
    }


def prune_stage1b_h1_flare_v2(
    top30_by_mol: Mapping[str, list[dict[str, Any]]],
    flare2_scores: Mapping[tuple[str, str], float],
    *,
    top_k: int = 10,
    h1_weight: float = 0.45,
    flare_weight: float = 0.55,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Stage 1b: Prune `Top-30 -> Top-10` via `0.45 * z(h1_bce) + 0.55 * z(flare_v2)`."""
    t0 = time.perf_counter()
    top10_by_mol: dict[str, list[dict[str, Any]]] = {}

    for mid, rows in top30_by_mol.items():
        m_str = str(mid)
        if not rows:
            top10_by_mol[m_str] = []
            continue
        h_arr = np.asarray([float(r.get("stage1_h1_bce", float("nan"))) for r in rows], dtype=np.float64)
        f_arr = np.asarray(
            [float(flare2_scores.get((m_str, str(r["smiles"])), float("nan"))) for r in rows],
            dtype=np.float64,
        )
        use_h1 = bool(np.isfinite(h_arr).any())
        use_fl = bool(np.isfinite(f_arr).any())

        zh = _zscore_finite(h_arr) if use_h1 else np.zeros(len(rows), dtype=np.float64)
        zf = _zscore_finite(f_arr) if use_fl else np.zeros(len(rows), dtype=np.float64)

        if use_h1 and use_fl:
            comb = float(h1_weight) * zh + float(flare_weight) * zf
        elif use_fl:
            comb = zf
        elif use_h1:
            comb = zh
        else:
            comb = np.asarray([float(r.get("parent_modcos", 0.0)) for r in rows], dtype=np.float64)

        scored: list[dict[str, Any]] = []
        for i, r in enumerate(rows):
            rc = dict(r)
            rc["stage1_flare_v2"] = float(f_arr[i]) if math.isfinite(f_arr[i]) else float("nan")
            rc["stage1_prm_score"] = float(comb[i])
            scored.append(rc)

        scored.sort(
            key=lambda x: (
                -float(x["stage1_prm_score"]),
                -float(x.get("parent_modcos", 0.0)),
                str(x["key"]),
            )
        )
        top10_by_mol[m_str] = scored[: int(top_k)]

    dt = time.perf_counter() - t0
    return top10_by_mol, {
        "n_in": int(sum(len(v) for v in top30_by_mol.values())),
        "n_out": int(sum(len(v) for v in top10_by_mol.values())),
        "seconds": round(dt, 4),
    }


def verify_canonical_competition_keys(
    cands_by_mol: Mapping[str, list[dict[str, Any]]],
    idx: Index | None = None,
    *,
    deleted_keys_by_mol: Mapping[str, set[str]] | None = None,
    max_keep: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Canonicalize candidate `key` via `structures.competition_key`, deduplicate, and enforce invariants.

    Enforces:
      - `cand_key` is non-empty exact `structures.competition_key(smiles)`
      - `cand_key != best_parent_key`
      - `cand_key not in known_set` (except `deleted_keys_by_mol[mid]`) when `idx` is provided
      - Deduplicates by canonical `cand_key` preserving rank order.
    """
    known_cache: dict[int, set[str]] = {}
    if idx is not None:
        needed_fkeys = {int(r["formula_key"]) for rows in cands_by_mol.values() for r in rows}
        for fk in sorted(needed_fkeys):
            a, b = idx.span(fk)
            known_cache[fk] = set(idx.table.column("key").slice(a, b - a).to_pylist()) if b > a else set()

    out: dict[str, list[dict[str, Any]]] = {}
    for mid, rows in cands_by_mol.items():
        m_str = str(mid)
        del_keys = deleted_keys_by_mol.get(m_str, set()) if deleted_keys_by_mol else set()
        seen: set[str] = set()
        kept: list[dict[str, Any]] = []
        for r in rows:
            ck = structures.competition_key(str(r.get("smiles") or ""))
            if not ck:
                continue
            pkey = str(r.get("best_parent_key") or "").strip()
            if pkey and ck == pkey:
                continue
            if idx is not None:
                kset = known_cache.get(int(r["formula_key"]), set())
                if ck in kset and ck not in del_keys:
                    continue
            if ck in seen:
                continue
            seen.add(ck)
            rc = dict(r)
            rc["key"] = ck
            kept.append(rc)
            if max_keep is not None and len(kept) >= int(max_keep):
                break
        out[m_str] = kept
    return out


def estimate_kaggle_2xt4_runtime(
    *,
    routed_fraction: float,
    gen_ms_per_routed_mol: float,
    h1_ms_per_routed_mol: float,
    flare2_ms_per_routed_mol_cpu: float,
    mean_top10_per_routed_mol: float,
    n_mols: int = 400,
    flare2_gpu_speedup: float = 8.0,
    stage2_sec_per_pair_2xt4: float = 0.045,
) -> dict[str, Any]:
    """Project Kaggle `2x T4` runtime delta for `n_mols` molecules (budget `<= +7 min`)."""
    n_routed = float(n_mols) * float(routed_fraction)
    cpu_gen_sec = n_routed * float(gen_ms_per_routed_mol) / 1000.0
    cpu_h1_sec = n_routed * float(h1_ms_per_routed_mol) / 1000.0
    gpu_fl2_sec = (n_routed * float(flare2_ms_per_routed_mol_cpu) / 1000.0) / max(1.0, float(flare2_gpu_speedup))
    n_stage2_pairs = n_routed * float(mean_top10_per_routed_mol)
    gpu_s2_sec = n_stage2_pairs * float(stage2_sec_per_pair_2xt4)
    total_sec = cpu_gen_sec + cpu_h1_sec + gpu_fl2_sec + gpu_s2_sec
    return {
        "n_mols": int(n_mols),
        "routed_fraction": round(float(routed_fraction), 4),
        "n_routed_projected": round(n_routed, 1),
        "projected_stage2_pairs": round(n_stage2_pairs, 1),
        "cpu_gen_sec": round(cpu_gen_sec, 2),
        "cpu_h1_sec": round(cpu_h1_sec, 2),
        "gpu_flare2_prune_sec": round(gpu_fl2_sec, 2),
        "gpu_stage2_sec": round(gpu_s2_sec, 2),
        "total_delta_sec": round(total_sec, 2),
        "total_delta_min": round(total_sec / 60.0, 2),
        "within_7min_budget": bool((total_sec / 60.0) <= 7.0),
    }


def config_to_dict(cfg: PRM2HopConfig) -> dict[str, Any]:
    return asdict(cfg)
