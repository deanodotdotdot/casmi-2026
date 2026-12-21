"""Strictly stereo-free Count-Morgan r=3 (`cm3` + `um3`) structural affinity and Exact Biochemical
`ΔFormula` Mass-Shift Verification for production DreaMS-Ana v2.

Guarantees:
  - `Chem.RemoveStereochemistry(m)` BEFORE fingerprinting and formula extraction -> exact P3 stereo == 0.0.
  - Zero imports from `pipeline.results.*` or `legacy-pipeline`.
  - Pure chemistry `ΔFormula` tables built from `pipeline.formula_to_isomer.virtual_np_grounded.UNIQUE_DELTAS`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

ATOMIC_NUM_TO_ELEM_IDX: dict[int, int] = {
    6: 0, 1: 1, 7: 2, 8: 3, 15: 4, 16: 5, 9: 6, 17: 7, 35: 8, 53: 9,
}

EXTRA_BIOCHEM_1STEP: tuple[tuple[int, ...], ...] = (
    VNG._delta(N=1, H=1), VNG._delta(N=-1, H=-1),
    VNG._delta(N=1, H=3), VNG._delta(N=-1, H=-3),
    VNG._delta(C=1, H=3, N=1), VNG._delta(C=-1, H=-3, N=-1),
    VNG._delta(H=1, O=3, P=1), VNG._delta(H=-1, O=-3, P=-1),
    VNG._delta(C=2, H=3, N=1, O=1), VNG._delta(C=-2, H=-3, N=-1, O=-1),
    VNG._delta(O=2), VNG._delta(O=-2),
    VNG._delta(C=1, H=2, O=2), VNG._delta(C=-1, H=-2, O=-2),
)

CORE_2STEP_BASIS: tuple[tuple[int, ...], ...] = (
    VNG._delta(C=1, H=2), VNG._delta(C=-1, H=-2),
    VNG._delta(O=1), VNG._delta(O=-1),
    VNG._delta(H=2), VNG._delta(H=-2),
    VNG._delta(H=2, O=1), VNG._delta(H=-2, O=-1),
    VNG._delta(C=1, H=2, O=1), VNG._delta(C=-1, H=-2, O=-1),
    VNG._delta(C=2, H=2, O=1), VNG._delta(C=-2, H=-2, O=-1),
    VNG._delta(C=1, O=1), VNG._delta(C=-1, O=-1),
    VNG._delta(C=1, O=2), VNG._delta(C=-1, O=-2),
    VNG._delta(C=5, H=8), VNG._delta(C=-5, H=-8),
    VNG._delta(C=6, H=10, O=5), VNG._delta(C=-6, H=-10, O=-5),
    VNG._delta(C=6, H=10, O=4), VNG._delta(C=-6, H=-10, O=-4),
    VNG._delta(C=5, H=8, O=4), VNG._delta(C=-5, H=-8, O=-4),
    VNG._delta(C=6, H=8, O=6), VNG._delta(C=-6, H=-8, O=-6),
    VNG._delta(O=3, S=1), VNG._delta(O=-3, S=-1),
    VNG._delta(N=1, H=1), VNG._delta(N=-1, H=-1),
    VNG._delta(C=2, H=4), VNG._delta(C=-2, H=-4),
)


def pack_delta10(vec: Sequence[int]) -> int:
    key = 0
    for i in range(10):
        v = int(vec[i]) + 32
        if v < 0 or v > 63:
            return -1
        key = (key << 6) | v
    return key


def build_delta_formula_tables() -> tuple[int, np.ndarray, np.ndarray]:
    zero_vec = (0,) * 10
    zero_key = pack_delta10(zero_vec)
    s1_set = (set(VNG.UNIQUE_DELTAS) | set(EXTRA_BIOCHEM_1STEP)) - {zero_vec}
    s1_keys = sorted({pack_delta10(d) for d in s1_set if pack_delta10(d) >= 0})
    s2_set: set[tuple[int, ...]] = set()
    for a in CORE_2STEP_BASIS:
        for b in CORE_2STEP_BASIS:
            comb = tuple(a[i] + b[i] for i in range(10))
            if comb != zero_vec and comb not in s1_set:
                s2_set.add(comb)
    s2_keys = sorted({pack_delta10(d) for d in s2_set if pack_delta10(d) >= 0})
    return zero_key, np.asarray(s1_keys, dtype=np.int64), np.asarray(s2_keys, dtype=np.int64)


DELTA_ZERO_KEY, DELTA_STEP1_KEYS, DELTA_STEP2_KEYS = build_delta_formula_tables()


@dataclass(frozen=True)
class StereoFreeChem:
    """Strictly stereo-stripped Morgan r=3 sparse count FP, exact formula vector, mass, and ik14."""
    ids: np.ndarray        # sorted uint32
    cnts: np.ndarray       # uint8
    count_sum: int
    fvec: np.ndarray       # int16 (10,)
    other_el: bool
    exact_mass: float
    ik14: str


def _fold_u64_to_u32(val: int) -> int:
    return ((val & 0xFFFFFFFF) ^ ((val >> 32) & 0xFFFFFFFF)) & 0xFFFFFFFF


def compute_stereo_free_chem(smiles_list: Sequence[str], *, need_ik14: bool = True) -> list[StereoFreeChem | None]:
    """Compute strictly stereo-free Morgan r=3 sparse count FP + formula + ik14 for a sequence of SMILES."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=3, includeChirality=False)
    out: list[StereoFreeChem | None] = []
    for s in smiles_list:
        if not s:
            out.append(None)
            continue
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            out.append(None)
            continue
        Chem.RemoveStereochemistry(m)
        fvec = np.zeros(10, dtype=np.int16)
        other = False
        for atom in m.GetAtoms():
            idx = ATOMIC_NUM_TO_ELEM_IDX.get(atom.GetAtomicNum(), -1)
            if idx >= 0:
                fvec[idx] += 1
            else:
                other = True
            h = atom.GetTotalNumHs(includeNeighbors=False)
            if h > 0:
                fvec[1] += h
        mass = float("nan") if other else float(fvec.astype(np.float64) @ rules.MASSES)

        nz = gen.GetSparseCountFingerprint(m).GetNonzeroElements()
        if nz:
            folded: dict[int, int] = {}
            for k, v in nz.items():
                k32 = _fold_u64_to_u32(int(k))
                folded[k32] = folded.get(k32, 0) + int(v)
            items = sorted(folded.items())
            ids = np.fromiter((k for k, _ in items), dtype=np.uint32, count=len(items))
            cnts = np.fromiter((min(v, 255) for _, v in items), dtype=np.uint8, count=len(items))
            csum = int(cnts.astype(np.int64).sum())
        else:
            ids = np.empty(0, dtype=np.uint32)
            cnts = np.empty(0, dtype=np.uint8)
            csum = 0

        ik14 = ""
        if need_ik14:
            try:
                ik = Chem.MolToInchiKey(m)
                ik14 = ik[:14] if ik else ""
            except Exception:
                ik14 = ""
        out.append(StereoFreeChem(ids=ids, cnts=cnts, count_sum=csum, fvec=fvec, other_el=other, exact_mass=mass, ik14=ik14))
    return out


def _pair_um3_cm3_kernel_py(
    a_ids: np.ndarray, a_cnts: np.ndarray, sum_a: int,
    b_ids: np.ndarray, b_cnts: np.ndarray, sum_b: int,
) -> tuple[float, float]:
    la = len(a_ids)
    lb = len(b_ids)
    sa = int(sum_a)
    sb = int(sum_b)
    if la == 0 or lb == 0 or sa == 0 or sb == 0:
        return 0.0, 0.0
    pa = 0
    pb = 0
    inter_c = 0
    inter_b = 0
    while pa < la and pb < lb:
        ka = a_ids[pa]
        kb = b_ids[pb]
        if ka == kb:
            ca = int(a_cnts[pa])
            cb = int(b_cnts[pb])
            inter_c += ca if ca < cb else cb
            inter_b += 1
            pa += 1
            pb += 1
        elif ka < kb:
            pa += 1
        else:
            pb += 1
    dc = sa + sb - inter_c
    db = la + lb - inter_b
    return (inter_b / db if db > 0 else 0.0), (inter_c / dc if dc > 0 else 0.0)


def _bsearch_i64(arr: np.ndarray, target: int) -> bool:
    lo = 0
    hi = len(arr) - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        v = arr[mid]
        if v == target:
            return True
        if v < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return False


_pair_um3_cm3_kernel = njit(nogil=True, cache=True)(_pair_um3_cm3_kernel_py) if HAS_NUMBA else _pair_um3_cm3_kernel_py
if HAS_NUMBA:
    _bsearch_i64 = njit(nogil=True, cache=True)(_bsearch_i64)


def delta_formula_tier(
    cand: StereoFreeChem,
    ref: StereoFreeChem,
    q_neutral_mass: float,
) -> int:
    """Classify exact ΔFormula(F_c - F_r) with query mass tolerance max(10 mDa, 15 ppm).
    Returns: 0 (ΔF == 0), 1 (1-step curated biosyn), 2 (2-step curated biosyn), 3 (no match).
    """
    if cand.other_el or ref.other_el or not np.isfinite(q_neutral_mass) or q_neutral_mass <= 0.0:
        return 3
    if not np.isfinite(cand.exact_mass):
        return 3
    tol = max(0.010, 15e-6 * float(q_neutral_mass))
    if abs(float(q_neutral_mass) - cand.exact_mass) > tol:
        return 3
    key = 0
    for e in range(10):
        d = int(cand.fvec[e]) - int(ref.fvec[e]) + 32
        if d < 0 or d > 63:
            return 3
        key = (key << 6) | d
    if key == DELTA_ZERO_KEY:
        return 0
    if _bsearch_i64(DELTA_STEP1_KEYS, key):
        return 1
    if _bsearch_i64(DELTA_STEP2_KEYS, key):
        return 2
    return 3


def affinity_and_tiers(
    cands: Sequence[StereoFreeChem | None],
    refs: Sequence[StereoFreeChem | None],
    q_neutral_mass: float,
    *,
    w_um3: float = 0.50,
    w_cm3: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (sim_mat (na, nb), df_tiers (na, nb)) for one molecule's candidates vs retrieved analogues."""
    na, nb = len(cands), len(refs)
    sim = np.zeros((na, nb), dtype=np.float64)
    tiers = np.full((na, nb), 3, dtype=np.int8)
    wsum = max(w_um3 + w_cm3, 1e-12)
    for i, c in enumerate(cands):
        if c is None:
            continue
        for j, r in enumerate(refs):
            if r is None:
                continue
            u3, c3 = _pair_um3_cm3_kernel(c.ids, c.cnts, c.count_sum, r.ids, r.cnts, r.count_sum)
            sim[i, j] = (w_um3 * u3 + w_cm3 * c3) / wsum
            tiers[i, j] = delta_formula_tier(c, r, q_neutral_mass)
    return sim, tiers
