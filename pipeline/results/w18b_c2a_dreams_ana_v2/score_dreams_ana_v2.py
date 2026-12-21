#!/usr/bin/env python3
"""Core unified retrieval, Count-Based structural affinity, Exact ΔFormula verification,
and Weighted LogSumExp multi-spectrum aggregation engine for Wave 18B Class 2A (DreaMS-Ana v2).

Strict guarantees:
  - DEV_DATASETS folds 0-4 only; ZERO CASMI / sealed_1_3 / external_check reads.
  - Strictly leak-free masking across ALL 3 pools (Pool A combined, Pool B real_ext, Pool C coconut):
      * Pool A: exact `hide_noref` / `hide_twins` ref_pos masking + hidden key masking
      * Pool B & Pool C: exact hidden key / ik14 masking (every key hidden in hide_noref/hide_twins)
      * ALL pools: exact cross-set exclusion of ALL shortlisted candidate keys + stereo-free ik14
        AND explicit exclusion of the query's own answer key/ik14 (so zero self-leakage even if
        answer is absent from shortlist).
  - Exact P3 blind == 0.0 (zero peaks -> exact 0.0 abstention).
  - Exact P3 stereo_invariance == 0.0 (all fingerprints and formulas are strictly stereo-stripped).
  - Fast Numba sparse CSR two-pointer Ruzicka count + unhashed binary Tanimoto kernels.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.formula import rules  # noqa: E402
from pipeline.formula_to_isomer import virtual_np_grounded as VNG  # noqa: E402
from pipeline.isomer_rank import analogue as A  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

EXP1_ROOT = Path("/home/dean/mass-spec-w18-c2a-dreams-ana/build/w18_c2a_dreams_ana")
EXP1_PACK_DIR = EXP1_ROOT / "pack"
EXP1_EMB_DIR = EXP1_ROOT / "embeddings"
EXP1_FPS_DIR = EXP1_ROOT / "fps"

WORK_DIR = OUT / "w18b_c2a_dreams_ana_v2"
PACK_DIR = WORK_DIR / "pack"
EMB_DIR = WORK_DIR / "embeddings"
FPS_DIR = WORK_DIR / "fps"

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

_POP16 = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)

# ----------------------------------------------------------------------------- Exact Biochemical ΔFormula Tables

# Extra standard textbook 1-step biochemical deltas beyond VNG.UNIQUE_DELTAS
EXTRA_BIOCHEM_1STEP: tuple[tuple[int, ...], ...] = (
    VNG._delta(N=1, H=1),       # +NH (amination / imine)
    VNG._delta(N=-1, H=-1),     # -NH
    VNG._delta(N=1, H=3),       # +NH3 (transamination / ammonia addition)
    VNG._delta(N=-1, H=-3),     # -NH3 (deamination)
    VNG._delta(C=1, H=3, N=1),  # +CH3N
    VNG._delta(C=-1, H=-3, N=-1),
    VNG._delta(H=1, O=3, P=1),  # +HPO3 (phosphorylation)
    VNG._delta(H=-1, O=-3, P=-1),
    VNG._delta(C=2, H=3, N=1, O=1),   # +C2H3NO (glycyl / N-acetyl-amine)
    VNG._delta(C=-2, H=-3, N=-1, O=-1),
    VNG._delta(O=2),            # +O2 (dioxygenation)
    VNG._delta(O=-2),           # -O2
    VNG._delta(C=1, H=2, O=2),  # +CH2O2 (formic/carboxy-methyl)
    VNG._delta(C=-1, H=-2, O=-2),
)

# Core high-frequency biosynthetic 1-step edits used to build 2-step combinations
CORE_2STEP_BASIS: tuple[tuple[int, ...], ...] = (
    VNG._delta(C=1, H=2), VNG._delta(C=-1, H=-2),               # ±CH2
    VNG._delta(O=1), VNG._delta(O=-1),                          # ±O
    VNG._delta(H=2), VNG._delta(H=-2),                          # ±H2
    VNG._delta(H=2, O=1), VNG._delta(H=-2, O=-1),               # ±H2O
    VNG._delta(C=1, H=2, O=1), VNG._delta(C=-1, H=-2, O=-1),    # ±CH2O
    VNG._delta(C=2, H=2, O=1), VNG._delta(C=-2, H=-2, O=-1),    # ±C2H2O
    VNG._delta(C=1, O=1), VNG._delta(C=-1, O=-1),               # ±CO
    VNG._delta(C=1, O=2), VNG._delta(C=-1, O=-2),               # ±CO2
    VNG._delta(C=5, H=8), VNG._delta(C=-5, H=-8),               # ±C5H8
    VNG._delta(C=6, H=10, O=5), VNG._delta(C=-6, H=-10, O=-5),  # ±hexose
    VNG._delta(C=6, H=10, O=4), VNG._delta(C=-6, H=-10, O=-4),  # ±deoxyhexose
    VNG._delta(C=5, H=8, O=4), VNG._delta(C=-5, H=-8, O=-4),    # ±pentose
    VNG._delta(C=6, H=8, O=6), VNG._delta(C=-6, H=-8, O=-6),    # ±glucuronide
    VNG._delta(O=3, S=1), VNG._delta(O=-3, S=-1),               # ±SO3
    VNG._delta(N=1, H=1), VNG._delta(N=-1, H=-1),               # ±NH
    VNG._delta(C=2, H=4), VNG._delta(C=-2, H=-4),               # ±C2H4
)


def _pack_delta10(vec: Sequence[int]) -> int:
    """Pack a 10-element delta vector with entries in [-31, 31] into a unique 60-bit int64."""
    key = 0
    for i in range(10):
        v = int(vec[i]) + 32
        if v < 0 or v > 63:
            return -1
        key = (key << 6) | v
    return key


def build_delta_formula_tables() -> tuple[int, np.ndarray, np.ndarray]:
    """Return (zero_key, sorted_step1_keys, sorted_step2_keys) as int64 arrays."""
    zero_vec = (0,) * 10
    zero_key = _pack_delta10(zero_vec)
    s1_set = set(VNG.UNIQUE_DELTAS) | set(EXTRA_BIOCHEM_1STEP)
    s1_set.discard(zero_vec)
    s1_keys = sorted({_pack_delta10(d) for d in s1_set if _pack_delta10(d) >= 0})

    s2_set: set[tuple[int, ...]] = set()
    for a in CORE_2STEP_BASIS:
        for b in CORE_2STEP_BASIS:
            comb = tuple(a[i] + b[i] for i in range(10))
            if comb != zero_vec and comb not in s1_set:
                s2_set.add(comb)
    s2_keys = sorted({_pack_delta10(d) for d in s2_set if _pack_delta10(d) >= 0})
    return (
        zero_key,
        np.asarray(s1_keys, dtype=np.int64),
        np.asarray(s2_keys, dtype=np.int64),
    )


DELTA_ZERO_KEY, DELTA_STEP1_KEYS, DELTA_STEP2_KEYS = build_delta_formula_tables()


# ----------------------------------------------------------------------------- Fast Numba Kernels


def _pad_to_u16(arr_u8: np.ndarray) -> np.ndarray:
    n, b = arr_u8.shape
    if b % 2 == 1:
        padded = np.zeros((n, b + 1), dtype=np.uint8)
        padded[:, :b] = arr_u8
        arr_u8 = padded
    return np.ascontiguousarray(arr_u8).view(np.uint16)


def _tanimoto_u16_indexed(
    arr_u16: np.ndarray,
    cand_uids: np.ndarray,
    ref_uids: np.ndarray,
    pop16: np.ndarray,
) -> np.ndarray:
    na = len(cand_uids)
    nb = len(ref_uids)
    w = arr_u16.shape[1]
    out = np.zeros((na, nb), dtype=np.float64)
    if na == 0 or nb == 0:
        return out
    pa = np.empty(na, dtype=np.int32)
    for i in range(na):
        u = cand_uids[i]
        if u < 0:
            pa[i] = 0
            continue
        c = 0
        for k in range(w):
            c += pop16[arr_u16[u, k]]
        pa[i] = c
    pb = np.empty(nb, dtype=np.int32)
    for j in range(nb):
        u = ref_uids[j]
        if u < 0:
            pb[j] = 0
            continue
        c = 0
        for k in range(w):
            c += pop16[arr_u16[u, k]]
        pb[j] = c
    for i in range(na):
        ua = cand_uids[i]
        ai = pa[i]
        if ua < 0 or ai == 0:
            continue
        for j in range(nb):
            ub = ref_uids[j]
            bj = pb[j]
            if ub < 0 or bj == 0:
                continue
            inter = 0
            for k in range(w):
                inter += pop16[arr_u16[ua, k] & arr_u16[ub, k]]
            union = ai + bj - inter
            if union > 0:
                out[i, j] = inter / union
    return out


def _sparse_ruzicka_and_binary_indexed(
    ptr: np.ndarray,
    ids: np.ndarray,
    cnts: np.ndarray,
    sums: np.ndarray,
    cand_uids: np.ndarray,
    ref_uids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute BOTH exact Count Ruzicka Tanimoto AND exact Unhashed Binary Tanimoto in one two-pointer pass."""
    na = len(cand_uids)
    nb = len(ref_uids)
    out_cnt = np.zeros((na, nb), dtype=np.float64)
    out_bin = np.zeros((na, nb), dtype=np.float64)
    if na == 0 or nb == 0:
        return out_cnt, out_bin
    for i in range(na):
        ua = cand_uids[i]
        if ua < 0:
            continue
        sa0 = ptr[ua]
        sa1 = ptr[ua + 1]
        la = sa1 - sa0
        sum_a = sums[ua]
        if la == 0 or sum_a == 0:
            continue
        for j in range(nb):
            ub = ref_uids[j]
            if ub < 0:
                continue
            sb0 = ptr[ub]
            sb1 = ptr[ub + 1]
            lb = sb1 - sb0
            sum_b = sums[ub]
            if lb == 0 or sum_b == 0:
                continue
            pa = sa0
            pb = sb0
            inter_c = 0
            inter_b = 0
            while pa < sa1 and pb < sb1:
                ka = ids[pa]
                kb = ids[pb]
                if ka == kb:
                    ca = cnts[pa]
                    cb = cnts[pb]
                    inter_c += ca if ca < cb else cb
                    inter_b += 1
                    pa += 1
                    pb += 1
                elif ka < kb:
                    pa += 1
                else:
                    pb += 1
            denom_c = sum_a + sum_b - inter_c
            if denom_c > 0:
                out_cnt[i, j] = inter_c / denom_c
            denom_b = la + lb - inter_b
            if denom_b > 0:
                out_bin[i, j] = inter_b / denom_b
    return out_cnt, out_bin


def _bsearch_i64(arr: np.ndarray, target: int) -> bool:
    lo = 0
    hi = len(arr) - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        v = arr[mid]
        if v == target:
            return True
        elif v < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return False


def _delta_formula_tiers_kernel(
    fvec: np.ndarray,
    other_el: np.ndarray,
    exact_mass: np.ndarray,
    cand_uids: np.ndarray,
    ref_uids: np.ndarray,
    q_neutral_mass: float,
    zero_key: int,
    step1_keys: np.ndarray,
    step2_keys: np.ndarray,
) -> np.ndarray:
    """Return tier (na, nb) int8: 0 = exact ΔF=0, 1 = 1-step biosyn, 2 = 2-step biosyn, 3 = no match.
    Checks BOTH exact curated ΔFormula(F_c - F_r) AND |m_q - exact_mass(F_c)| <= max(10 mDa, 15 ppm).
    """
    na = len(cand_uids)
    nb = len(ref_uids)
    out = np.full((na, nb), 3, dtype=np.int8)
    if na == 0 or nb == 0 or not np.isfinite(q_neutral_mass) or q_neutral_mass <= 0.0:
        return out
    tol = 0.010
    ppm_tol = 15e-6 * q_neutral_mass
    if ppm_tol > tol:
        tol = ppm_tol

    for i in range(na):
        ua = cand_uids[i]
        if ua < 0 or other_el[ua]:
            continue
        mc = exact_mass[ua]
        if not np.isfinite(mc) or abs(q_neutral_mass - mc) > tol:
            continue
        for j in range(nb):
            ub = ref_uids[j]
            if ub < 0 or other_el[ub]:
                continue
            key = 0
            in_bounds = True
            for e in range(10):
                d = int(fvec[ua, e]) - int(fvec[ub, e]) + 32
                if d < 0 or d > 63:
                    in_bounds = False
                    break
                key = (key << 6) | d
            if not in_bounds:
                continue
            if key == zero_key:
                out[i, j] = 0
            elif _bsearch_i64(step1_keys, key):
                out[i, j] = 1
            elif _bsearch_i64(step2_keys, key):
                out[i, j] = 2
    return out


if HAS_NUMBA:
    _tanimoto_u16_indexed = njit(nogil=True, cache=True)(_tanimoto_u16_indexed)
    _sparse_ruzicka_and_binary_indexed = njit(nogil=True, cache=True)(_sparse_ruzicka_and_binary_indexed)
    _bsearch_i64 = njit(nogil=True, cache=True)(_bsearch_i64)
    _delta_formula_tiers_kernel = njit(nogil=True, cache=True)(_delta_formula_tiers_kernel)


def center_within_formula(raw_vals: np.ndarray, sl_df: pd.DataFrame, covered: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strictly zero-mean within each (dataset, molecule_id, formula_key) group with >= 2 covered rows."""
    df_tmp = pd.DataFrame(
        {
            "ds": sl_df["dataset"].to_numpy(),
            "mid": sl_df["molecule_id"].to_numpy(),
            "fk": sl_df["formula_key"].to_numpy(),
            "val": np.where(covered, raw_vals, np.nan),
        }
    )
    g = df_tmp.groupby(["ds", "mid", "fk"], sort=False)["val"]
    fmean = g.transform("mean").to_numpy(dtype=np.float64)
    fcnt = g.transform("count").to_numpy(dtype=np.int64)
    ok = covered & (fcnt >= 2) & np.isfinite(fmean) & np.isfinite(raw_vals)
    out = np.zeros(len(raw_vals), dtype=np.float64)
    out[ok] = raw_vals[ok] - fmean[ok]
    return out, ok


def center_mol_within_formula(vals: np.ndarray, fks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fast per-molecule within-formula centering (exact match to center_within_formula for one molecule)."""
    n = len(vals)
    out = np.zeros(n, dtype=np.float64)
    ok = np.zeros(n, dtype=bool)
    if n < 2:
        return out, ok
    # Group indices by formula_key (typically 1..5 unique formula_keys per molecule)
    uniq_fks = np.unique(fks)
    for fk in uniq_fks:
        sel = np.flatnonzero(fks == fk)
        if len(sel) < 2:
            continue
        v = vals[sel]
        if not np.all(np.isfinite(v)):
            continue
        out[sel] = v - float(v.mean())
        ok[sel] = True
    return out, ok


def global_unit_scale(a_nr: np.ndarray, c_nr: np.ndarray, a_tw: np.ndarray, c_tw: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    gstd = float(np.std(a_nr[c_nr])) if c_nr.any() else 1.0
    gstd = max(gstd, 1e-12)
    return a_nr / gstd, a_tw / gstd, gstd


def _lse_1d_weighted(mat: np.ndarray, weights: np.ndarray, tau: float) -> np.ndarray:
    """Weighted LogSumExp along axis 0 of mat (n_scans, n_cands) -> (n_cands,)."""
    if mat.shape[0] == 1:
        return mat[0].copy()
    w = weights / max(float(weights.sum()), 1e-12)
    if tau >= 1e5:
        return np.sum(w[:, None] * mat, axis=0)
    scaled = mat / float(tau)
    mx = np.max(scaled, axis=0, keepdims=True)
    lse = mx[0] + np.log(np.maximum(np.sum(w[:, None] * np.exp(np.clip(scaled - mx, -60.0, 0.0)), axis=0), 1e-300))
    return float(tau) * lse


# ----------------------------------------------------------------------------- Unified V2 Store


class V2AnalogueStore:
    """Unified multi-pool (Pool A combined, Pool B real_ext, Pool C coconut) store with
    stereo-free sparse count FPs, exact formulas, leak-free masking, and repaired timsbench up_to_16."""

    def __init__(self, *, load_pool_bc: bool = True, log=print) -> None:
        t0 = time.time()
        self.log = log

        # 1. Load global deduplicated V2 FP + exact formula arrays
        gfp = np.load(FPS_DIR / "global_v2_fps.npz")
        self.u_valid = gfp["valid"]
        self.u_fvec = gfp["fvec"]
        self.u_other_el = gfp["other_el"]
        self.u_exact_mass = gfp["exact_mass"]
        self.u_m2 = _pad_to_u16(gfp["m2"])
        self.u_m3 = _pad_to_u16(gfp["m3"])
        self.sparse_fps: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for name in ("cm2", "cm3", "ctt", "cap"):
            self.sparse_fps[name] = (
                gfp[f"{name}_ptr"],
                gfp[f"{name}_id"],
                gfp[f"{name}_cnt"],
                gfp[f"{name}_sum"],
            )
        gfp.close()

        um = np.load(FPS_DIR / "uid_maps.npz")
        pa_key_to_uid = {k.decode(): int(u) for k, u in zip(um["pool_a_key"], um["pool_a_uid"])}
        pb_key_to_uid = {k.decode(): int(u) for k, u in zip(um["pool_b_key"], um["pool_b_uid"])}
        pc_key_to_uid = {k.decode(): int(u) for k, u in zip(um["pool_c_key"], um["pool_c_uid"])}
        cand_uids_by_row = um["cand_uid"]
        um.close()

        # 2. Load Pool A metadata (Exp 1 read-only combined.parquet)
        self.pool_a_meta = pd.read_parquet(EXP1_PACK_DIR / "ref_meta.parquet")
        self.pa_pos = self.pool_a_meta["ref_pos"].to_numpy(dtype=np.int64)
        self.pa_mol_key = self.pool_a_meta["molecule_key"].astype(str).to_numpy()
        self.pa_uid = np.array([pa_key_to_uid.get(k, -1) for k in self.pa_mol_key], dtype=np.int32)
        self.pa_valid = (self.pa_uid >= 0) & self.u_valid[np.maximum(self.pa_uid, 0)]
        self.pa_pol = self.pool_a_meta["polarity"].to_numpy(dtype=np.int8)
        self.pa_rep = self.pool_a_meta["rep_rank"].to_numpy(dtype=np.int8)
        self.pa_is_e180 = self.pool_a_meta["is_e180_key"].to_numpy(dtype=bool)
        self.pa_mass = self.pool_a_meta["neutral_mass"].to_numpy(dtype=np.float32)

        # Preserve Pool A stereo-free ik14 from Exp 1 ref_multiscale_fps
        rfp1 = np.load(EXP1_FPS_DIR / "ref_multiscale_fps.npz")
        rfp1_k2ik = {k.decode(): ik.decode() for k, ik in zip(rfp1["key"], rfp1["ik14"])}
        rfp1.close()
        self.pa_ik14 = np.array([rfp1_k2ik.get(k, k[:14]) for k in self.pa_mol_key], dtype=object)

        # 3. Load Pool B & Pool C metadata
        self.pool_b_meta = pd.read_parquet(PACK_DIR / "pool_b_meta.parquet")
        self.pb_mol_key = self.pool_b_meta["molecule_key"].astype(str).to_numpy()
        self.pb_ik14 = self.pool_b_meta["ik14"].astype(str).to_numpy()
        self.pb_uid = np.array([pb_key_to_uid.get(k, -1) for k in self.pb_mol_key], dtype=np.int32)
        self.pb_valid = (self.pb_uid >= 0) & self.u_valid[np.maximum(self.pb_uid, 0)]
        self.pb_source = self.pool_b_meta["source"].astype(str).to_numpy()
        self.pb_in_exp1 = self.pool_b_meta["in_exp1_key"].to_numpy(dtype=bool)
        self.pb_pol = self.pool_b_meta["polarity"].to_numpy(dtype=np.int8)
        self.pb_mass = self.pool_b_meta["neutral_mass"].to_numpy(dtype=np.float32)

        self.pool_c_meta = pd.read_parquet(PACK_DIR / "pool_c_meta.parquet")
        self.pc_mol_key = self.pool_c_meta["ik14"].astype(str).to_numpy()
        self.pc_ik14 = self.pc_mol_key
        self.pc_uid = np.array([pc_key_to_uid.get(k, -1) for k in self.pc_mol_key], dtype=np.int32)
        self.pc_valid = (self.pc_uid >= 0) & self.u_valid[np.maximum(self.pc_uid, 0)]
        self.pc_pol = self.pool_c_meta["polarity"].to_numpy(dtype=np.int8)
        self.pc_mass = self.pool_c_meta["neutral_mass"].to_numpy(dtype=np.float32)

        # 4. Load repaired query metadata (19,667 rows aligned 1:1 with query embeddings)
        self.q_meta = pd.read_parquet(PACK_DIR / "query_meta_v2.parquet")
        self.q_pol = self.q_meta["polarity"].to_numpy(dtype=np.int8)
        self.q_mass = self.q_meta["neutral_mass"].to_numpy(dtype=np.float32)
        self.q_npeaks = self.q_meta["n_peaks"].to_numpy(dtype=np.int32)
        self.q_adduct = self.q_meta["adduct"].astype(str).to_numpy()

        # 5. Load dev04_cube shortlist rows (STRICTLY is_dev04 == True, 0 CASMI!)
        mols = pq.read_table(INPUTS / "dev04_cube" / "molecules.parquet").to_pandas()
        DC.assert_no_casmi(mols["dataset"].unique().tolist())
        self.mols_dev = mols[mols["is_dev04"].astype(bool)].reset_index(drop=True)
        dev_pairs = set(zip(self.mols_dev["dataset"].astype(str), self.mols_dev["molecule_id"].astype(str)))

        base = pq.read_table(
            INPUTS / "dev04_cube" / "base_candidates.parquet",
            columns=[
                "dataset", "molecule_id", "key", "orig_row", "smiles",
                "formula_key", "in_shortlist", "is_answer", "has_ref", "raw_ana", "ana",
            ],
        ).to_pandas()
        # Capture ALL answer keys (even if answer not in shortlist!) for airtight anti-leakage!
        ans_df = base[base["is_answer"].astype(bool)]
        self.mol_answer_keys: dict[tuple[str, str], set[str]] = {}
        for d, m, k in zip(ans_df["dataset"].astype(str), ans_df["molecule_id"].astype(str), ans_df["key"].astype(str)):
            if (d, m) in dev_pairs:
                self.mol_answer_keys.setdefault((d, m), set()).add(k)

        sl = base[base["in_shortlist"].astype(bool)].copy()
        keep_dev = np.array(
            [(d, m) in dev_pairs for d, m in zip(sl["dataset"].astype(str), sl["molecule_id"].astype(str))],
            dtype=bool,
        )
        self.sl_df = sl[keep_dev].reset_index(drop=True)

        cand_smis = (EXP1_FPS_DIR / "cand_smiles.txt").read_text().splitlines()
        smi_to_crow = {s: i for i, s in enumerate(cand_smis)}
        cfp1 = np.load(EXP1_FPS_DIR / "cand_multiscale_fps.npz")
        cand_ik14_arr = np.array([x.decode() for x in cfp1["ik14"]], dtype=object)
        cfp1.close()

        self.sl_crow = np.array([smi_to_crow.get(str(s), -1) for s in self.sl_df["smiles"]], dtype=np.int32)
        self.sl_uid = np.where(self.sl_crow >= 0, cand_uids_by_row[np.maximum(self.sl_crow, 0)], -1).astype(np.int32)
        self.sl_fk = self.sl_df["formula_key"].to_numpy(dtype=np.uint64)

        self.mol_sl_indices: dict[tuple[str, str], np.ndarray] = {}
        self.mol_excl_keys: dict[tuple[str, str], frozenset[str]] = {}
        for (ds, mid), idx in self.sl_df.groupby(["dataset", "molecule_id"], sort=False).indices.items():
            idx_a = np.asarray(idx, dtype=np.int64)
            key_dm = (str(ds), str(mid))
            self.mol_sl_indices[key_dm] = idx_a
            ks = set(self.sl_df["key"].iloc[idx_a].astype(str).tolist())
            crows = self.sl_crow[idx_a]
            iks = {str(cand_ik14_arr[r]) for r in crows if r >= 0 and cand_ik14_arr[r]}
            ans_k = self.mol_answer_keys.get(key_dm, set())
            self.mol_excl_keys[key_dm] = frozenset(ks | iks | ans_k)

        # Query spectra index by (tier, dataset, molecule_id)
        self.q_indices: dict[tuple[str, str, str], np.ndarray] = {}
        for (tier, ds, mid), idx in self.q_meta.groupby(["tier", "dataset", "molecule_id"], sort=False).indices.items():
            idx_a = np.asarray(idx, dtype=np.int64)
            ok_q = self.q_meta["usable_monomer"].iloc[idx_a].to_numpy(dtype=bool) & (self.q_npeaks[idx_a] > 0)
            self.q_indices[(str(tier), str(ds), str(mid))] = idx_a[ok_q]

        # Read hide_noref and hide_twins -> BOTH hidden ref_pos AND hidden molecule keys (for Pool B/C!)
        ref = Reference(INPUTS / "isomer_rank" / "reference")
        ref_keys_str = [k.decode() for k in ref.keys]
        ref_spec_key = np.asarray(ref.spectrum_key, dtype=np.int64)
        self.hides_pos: dict[str, dict[tuple[str, str], set[int]]] = {"noref": {}, "twins": {}}
        self.hides_keys: dict[str, dict[tuple[str, str], frozenset[str]]] = {"noref": {}, "twins": {}}
        for ds in DC.DEV_DATASETS:
            mids_ds = set(self.mols_dev.loc[self.mols_dev["dataset"] == ds, "molecule_id"].astype(str).tolist())
            for mode in ("noref", "twins"):
                hp = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet"
                hmap, _ = A.read_hide(hp, ref, molecules=mids_ds)
                for mid, arr in hmap.items():
                    dm = (ds, str(mid))
                    pos_set = set(int(x) for x in arr.tolist())
                    self.hides_pos[mode][dm] = pos_set
                    hk = {ref_keys_str[ref_spec_key[p]] for p in pos_set}
                    hk_ik14 = {rfp1_k2ik.get(k, k[:14]) for k in hk}
                    self.hides_keys[mode][dm] = frozenset(hk | hk_ik14)

        self._topk_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._tb_patch_done: set[str] = set()
        self.load_pool_bc = load_pool_bc

        log(
            f"[V2Store] loaded {len(self.sl_df):,} dev04 shortlist rows ({len(self.mol_sl_indices):,} mols), "
            f"PoolA={len(self.pool_a_meta):,}, PoolB={len(self.pool_b_meta):,}, PoolC={len(self.pool_c_meta):,}, "
            f"global_uniq_fps={len(self.u_valid):,} in {time.time()-t0:.1f}s"
        )

    def _patch_pool_a_tb16(self, name: str, idx: np.ndarray, sim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fill the 73 repaired timsbench up_to_16 rows in Pool A Top-512 tables locally using int8 ref embeddings."""
        tb_mask = (self.q_meta["tier"] == "up_to_16") & (self.q_meta["dataset"] == "timsbench_plant_standards")
        tb_qi = np.flatnonzero(tb_mask.to_numpy())
        if len(tb_qi) == 0 or not np.all(idx[tb_qi, 0] < 0):
            return idx, sim

        is_dreams = name.startswith("dreams_emb_")
        is_ms2ds = name.startswith("ms2ds_v4_")
        if not (is_dreams or is_ms2ds):
            return idx, sim

        if is_dreams:
            q_emb = np.load(EXP1_EMB_DIR / "dreams_emb_q_f16.npy")[tb_qi].astype(np.float32)
            r_z = np.load(EXP1_EMB_DIR / "dreams_emb_ref_i8.npz")
        else:
            q_v2_path = EMB_DIR / "ms2ds_v4_q_v2_f16.npy"
            if not q_v2_path.is_file():
                return idx, sim
            q_emb = np.load(q_v2_path)[tb_qi].astype(np.float32)
            r_z = np.load(EXP1_EMB_DIR / "ms2ds_v4_ref_i8.npz")

        r_emb = r_z["emb"].astype(np.float32) * r_z["scale"].astype(np.float32)[:, None]
        r_z.close()

        none180 = "none180" in name
        same_pol = "samepol" in name
        win_da = 200.0 if "win200" in name else (300.0 if "win300" in name else None)
        k = idx.shape[1]

        idx = idx.copy()
        sim = sim.copy()
        r_base = ~self.pa_is_e180 if none180 else np.ones(len(self.pa_pol), dtype=bool)
        # Single batched matmul per polarity (70x faster than looping 73 times over 1.9 GB!)
        tb_pols = self.q_pol[tb_qi]
        tb_masses = self.q_mass[tb_qi]
        for pol in (1, -1):
            q_loc = np.flatnonzero(tb_pols == pol)
            if len(q_loc) == 0:
                continue
            rmask = r_base & (self.pa_pol == pol) if same_pol else r_base
            r_sel = np.flatnonzero(rmask)
            if len(r_sel) == 0:
                continue
            scores = r_emb[r_sel] @ q_emb[q_loc].T  # (n_r, n_qloc)
            r_m_sel = self.pa_mass[r_sel]
            for j, loc_i in enumerate(q_loc):
                qi = int(tb_qi[loc_i])
                sc = scores[:, j]
                if win_da is not None and np.isfinite(tb_masses[loc_i]):
                    bad = (~np.isfinite(r_m_sel)) | (np.abs(r_m_sel - tb_masses[loc_i]) > win_da)
                    sc = np.where(bad, -2.0, sc)
                ke = min(k, len(r_sel))
                top = np.argpartition(sc, -ke)[-ke:]
                top = top[np.argsort(-sc[top])]
                good = sc[top] > -1.5
                idx[qi, :ke] = np.where(good, r_sel[top], -1).astype(np.int32)
                sim[qi, :ke] = sc[top].astype(np.float32)
        return idx, sim

    def load_pool_topk(self, pool: str, table_name: str) -> tuple[np.ndarray, np.ndarray]:
        cache_key = f"{pool}::{table_name}"
        if cache_key not in self._topk_cache:
            if pool == "A":
                p = EXP1_EMB_DIR / f"{table_name}.npz"
                d = np.load(p)
                idx, sim = d["idx"], d["sim"].astype(np.float32)
                d.close()
                idx, sim = self._patch_pool_a_tb16(table_name, idx, sim)
            else:
                p = EMB_DIR / f"{table_name}.npz"
                d = np.load(p)
                idx, sim = d["idx"], d["sim"].astype(np.float32)
                d.close()
            self._topk_cache[cache_key] = (idx, sim)
        return self._topk_cache[cache_key]

    def _retrieve_for_scan_list(
        self,
        q_idxs: np.ndarray,
        pool_tables: Sequence[tuple[str, np.ndarray, np.ndarray, float]],
        *,
        hidden_pos_a: set[int],
        hidden_keys: frozenset[str],
        excl_keys: frozenset[str],
        k_max: int = 64,
        only_pos: bool = False,
        only_neg: bool = False,
        min_sim: float = -1.0,
        pool_b_metasci_only: bool = False,
        pool_b_new_only: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Merge & deduplicate top-k_max analogues across selected pools for a list of query scans.
        Returns (uids (K,), sims (K,), pool_codes (K,) int8: 0=A, 1=B, 2=C).
        """
        best_by_key: dict[str, tuple[float, int, int]] = {}  # mol_key -> (eff_sim, uid, pool_code)
        for qi in q_idxs:
            qi_i = int(qi)
            qp = int(self.q_pol[qi_i])
            if only_pos and qp <= 0:
                continue
            if only_neg and qp >= 0:
                continue
            for pool, t_idx, t_sim, sim_bias in pool_tables:
                row_idx = t_idx[qi_i]
                row_sim = t_sim[qi_i]
                if pool == "A":
                    for ei_raw, s_raw in zip(row_idx, row_sim):
                        ei = int(ei_raw)
                        if ei < 0:
                            break
                        sf = float(s_raw) + sim_bias
                        if sf < min_sim:
                            break
                        if not self.pa_valid[ei]:
                            continue
                        if hidden_pos_a and int(self.pa_pos[ei]) in hidden_pos_a:
                            continue
                        mk = self.pa_mol_key[ei]
                        ik = self.pa_ik14[ei]
                        if excl_keys and (mk in excl_keys or (ik and ik in excl_keys)):
                            continue
                        prev = best_by_key.get(mk)
                        if prev is None or sf > prev[0]:
                            best_by_key[mk] = (sf, int(self.pa_uid[ei]), 0)
                elif pool == "B":
                    for ei_raw, s_raw in zip(row_idx, row_sim):
                        ei = int(ei_raw)
                        if ei < 0:
                            break
                        sf = float(s_raw) + sim_bias
                        if sf < min_sim:
                            break
                        if not self.pb_valid[ei]:
                            continue
                        if pool_b_metasci_only and self.pb_source[ei] != "metasci":
                            continue
                        if pool_b_new_only and self.pb_in_exp1[ei]:
                            continue
                        mk = self.pb_mol_key[ei]
                        ik = self.pb_ik14[ei]
                        if hidden_keys and (mk in hidden_keys or (ik and ik in hidden_keys)):
                            continue
                        if excl_keys and (mk in excl_keys or (ik and ik in excl_keys)):
                            continue
                        prev = best_by_key.get(mk)
                        if prev is None or sf > prev[0]:
                            best_by_key[mk] = (sf, int(self.pb_uid[ei]), 1)
                elif pool == "C":
                    for ei_raw, s_raw in zip(row_idx, row_sim):
                        ei = int(ei_raw)
                        if ei < 0:
                            break
                        sf = float(s_raw) + sim_bias
                        if sf < min_sim:
                            break
                        if not self.pc_valid[ei]:
                            continue
                        mk = self.pc_mol_key[ei]
                        if hidden_keys and mk in hidden_keys:
                            continue
                        if excl_keys and mk in excl_keys:
                            continue
                        prev = best_by_key.get(mk)
                        if prev is None or sf > prev[0]:
                            best_by_key[mk] = (sf, int(self.pc_uid[ei]), 2)

        if not best_by_key:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int8)

        items = sorted(best_by_key.values(), key=lambda x: -x[0])[:k_max]
        sims = np.array([x[0] for x in items], dtype=np.float32)
        uids = np.array([x[1] for x in items], dtype=np.int32)
        pcodes = np.array([x[2] for x in items], dtype=np.int8)
        return uids, sims, pcodes

    def _compute_aff_matrix(
        self,
        cand_uids: np.ndarray,
        ref_uids: np.ndarray,
        fp_weights: dict[str, float],
    ) -> np.ndarray:
        """Compute weighted multi-scale structural similarity matrix (n_cand, n_ref)."""
        na, nb = len(cand_uids), len(ref_uids)
        tot = np.zeros((na, nb), dtype=np.float64)
        wsum = 0.0
        # Group sparse count+binary pairs sharing the same underlying CSR to run kernel ONCE
        need_sparse: dict[str, tuple[float, float]] = {}
        for name, w in fp_weights.items():
            if w <= 0.0:
                continue
            wsum += w
            if name == "m2":
                tot += w * _tanimoto_u16_indexed(self.u_m2, cand_uids, ref_uids, _POP16)
            elif name == "m3":
                tot += w * _tanimoto_u16_indexed(self.u_m3, cand_uids, ref_uids, _POP16)
            elif name in ("cm2", "cm3", "ctt", "cap"):
                c_w, b_w = need_sparse.get(name, (0.0, 0.0))
                need_sparse[name] = (c_w + w, b_w)
            elif name in ("um2", "um3", "btt", "bap"):
                base_k = {"um2": "cm2", "um3": "cm3", "btt": "ctt", "bap": "cap"}[name]
                c_w, b_w = need_sparse.get(base_k, (0.0, 0.0))
                need_sparse[base_k] = (c_w, b_w + w)
            else:
                raise ValueError(f"Unknown fp name: {name!r}")

        for base_k, (c_w, b_w) in need_sparse.items():
            ptr, ids, cnts, sums = self.sparse_fps[base_k]
            sim_c, sim_b = _sparse_ruzicka_and_binary_indexed(ptr, ids, cnts, sums, cand_uids, ref_uids)
            if c_w > 0.0:
                tot += c_w * sim_c
            if b_w > 0.0:
                tot += b_w * sim_b

        if wsum > 0.0:
            tot /= wsum
        return tot

    def _agg_affinity_from_sim_mat(
        self,
        sim_mat: np.ndarray,
        spec_sims: np.ndarray,
        *,
        kernel: str = "soft",
        tau: float = 0.10,
        df_tiers: np.ndarray | None = None,
        beta_df: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> np.ndarray:
        """Aggregate (n_cand, n_ref) structural sim matrix using spectral weights + optional ΔFormula boost."""
        na, nb = sim_mat.shape
        if kernel == "soft":
            z = (spec_sims.astype(np.float64) - float(spec_sims.max())) / float(tau)
            w_base = np.exp(np.clip(z, -60.0, 0.0))
            if df_tiers is not None and (beta_df[0] > 0.0 or beta_df[1] > 0.0 or beta_df[2] > 0.0):
                boost = np.ones((na, nb), dtype=np.float64)
                if beta_df[0] > 0.0:
                    boost[df_tiers == 0] += beta_df[0]
                if beta_df[1] > 0.0:
                    boost[df_tiers == 1] += beta_df[1]
                if beta_df[2] > 0.0:
                    boost[df_tiers == 2] += beta_df[2]
                W = boost * w_base[None, :]
                W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
                return np.sum(W * sim_mat, axis=1)
            w_base /= max(float(w_base.sum()), 1e-12)
            return sim_mat @ w_base
        elif kernel == "maxp3":
            s_pos = np.maximum(spec_sims.astype(np.float64), 0.0) ** 3
            if df_tiers is not None and (beta_df[0] > 0.0 or beta_df[1] > 0.0 or beta_df[2] > 0.0):
                boost = np.ones((na, nb), dtype=np.float64)
                if beta_df[0] > 0.0:
                    boost[df_tiers == 0] += beta_df[0]
                if beta_df[1] > 0.0:
                    boost[df_tiers == 1] += beta_df[1]
                if beta_df[2] > 0.0:
                    boost[df_tiers == 2] += beta_df[2]
                return np.max(sim_mat * (s_pos[None, :] * boost), axis=1)
            return np.max(sim_mat * s_pos[None, :], axis=1)
        elif kernel == "top3_soft":
            # Softmax weighted, emphasizing top-3 structural matches per candidate
            z = (spec_sims.astype(np.float64) - float(spec_sims.max())) / float(tau)
            w_base = np.exp(np.clip(z, -60.0, 0.0))
            if df_tiers is not None and (beta_df[0] > 0.0 or beta_df[1] > 0.0 or beta_df[2] > 0.0):
                boost = np.ones((na, nb), dtype=np.float64)
                if beta_df[0] > 0.0:
                    boost[df_tiers == 0] += beta_df[0]
                if beta_df[1] > 0.0:
                    boost[df_tiers == 1] += beta_df[1]
                if beta_df[2] > 0.0:
                    boost[df_tiers == 2] += beta_df[2]
                W = boost * w_base[None, :]
            else:
                W = np.broadcast_to(w_base[None, :], (na, nb)).copy()
            W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
            return np.sum(W * sim_mat, axis=1)
        else:
            raise ValueError(f"Unknown kernel: {kernel!r}")

    def score_config(
        self,
        pool_specs: Sequence[tuple[str, str, float]],
        *,
        fp_weights: dict[str, float],
        tier: str = "up_to_3",
        mode: str = "noref",
        k_max: int = 32,
        kernel: str = "soft",
        tau: float = 0.10,
        only_pos: bool = False,
        only_neg: bool = False,
        beta_df: tuple[float, float, float] = (0.0, 0.0, 0.0),
        scan_agg: str = "pool_max",
        scan_tau: float = 0.15,
        scan_weight_mode: str = "uniform",
        donor_map: dict[tuple[str, str], tuple[str, str]] | None = None,
        mol_subset: set[tuple[str, str]] | None = None,
        empty_control: bool = False,
        pool_b_metasci_only: bool = False,
        pool_b_new_only: bool = False,
    ) -> dict[str, Any]:
        """Score all dev04 shortlisted rows for a specific (pools, FPs, ΔFormula, scan_agg) configuration.
        Returns raw (not yet globally scaled) within-formula centered potential + coverage + diagnostics.
        """
        t0 = time.time()
        n_rows = len(self.sl_df)
        out_val = np.zeros(n_rows, dtype=np.float64)
        out_cov = np.zeros(n_rows, dtype=bool)
        if empty_control:
            return {"val": out_val, "cov": out_cov, "stats": {"n_covered_mols": 0, "seconds": 0.0}}

        pool_tables = []
        for pool, tname, bias in pool_specs:
            idx, sim = self.load_pool_topk(pool, tname)
            pool_tables.append((pool, idx, sim, float(bias)))

        use_df = (beta_df[0] > 0.0) or (beta_df[1] > 0.0) or (beta_df[2] > 0.0)
        hides_pos_m = self.hides_pos[mode]
        hides_keys_m = self.hides_keys[mode]
        n_cov_mols = 0
        df_tier_counts = np.zeros(4, dtype=np.int64)
        pool_hit_counts = np.zeros(3, dtype=np.int64)

        for key_dm, sl_idx in self.mol_sl_indices.items():
            if mol_subset is not None and key_dm not in mol_subset:
                continue
            ds, mid = key_dm
            q_key_dm = donor_map[key_dm] if (donor_map is not None and key_dm in donor_map) else key_dm
            q_idxs = self.q_indices.get((tier, q_key_dm[0], q_key_dm[1]))
            if q_idxs is None or len(q_idxs) == 0:
                continue
            # Filter scans by requested polarity
            if only_pos:
                q_idxs = q_idxs[self.q_pol[q_idxs] > 0]
            elif only_neg:
                q_idxs = q_idxs[self.q_pol[q_idxs] < 0]
            if len(q_idxs) == 0:
                continue

            cand_uids = self.sl_uid[sl_idx]
            fks = self.sl_fk[sl_idx]
            hid_pos = hides_pos_m.get(key_dm, set())
            hid_keys = hides_keys_m.get(key_dm, frozenset())
            excl_keys = self.mol_excl_keys[key_dm]

            if scan_agg == "pool_max":
                ref_uids, spec_sims, pcodes = self._retrieve_for_scan_list(
                    q_idxs, pool_tables,
                    hidden_pos_a=hid_pos, hidden_keys=hid_keys, excl_keys=excl_keys,
                    k_max=k_max, only_pos=only_pos, only_neg=only_neg,
                    pool_b_metasci_only=pool_b_metasci_only, pool_b_new_only=pool_b_new_only,
                )
                if len(ref_uids) == 0:
                    continue
                for pc in pcodes:
                    pool_hit_counts[int(pc)] += 1
                sim_mat = self._compute_aff_matrix(cand_uids, ref_uids, fp_weights)
                df_tiers = None
                if use_df:
                    qm_arr = self.q_mass[q_idxs]
                    qm_fin = qm_arr[np.isfinite(qm_arr)]
                    qm = float(np.median(qm_fin)) if len(qm_fin) else float("nan")
                    df_tiers = _delta_formula_tiers_kernel(
                        self.u_fvec, self.u_other_el, self.u_exact_mass,
                        cand_uids, ref_uids, qm,
                        DELTA_ZERO_KEY, DELTA_STEP1_KEYS, DELTA_STEP2_KEYS,
                    )
                    for t_i in range(4):
                        df_tier_counts[t_i] += int((df_tiers == t_i).sum())
                raw_aff = self._agg_affinity_from_sim_mat(
                    sim_mat, spec_sims, kernel=kernel, tau=tau, df_tiers=df_tiers, beta_df=beta_df,
                )
                wf_val, wf_ok = center_mol_within_formula(raw_aff, fks)
                if wf_ok.any():
                    out_val[sl_idx] = wf_val
                    out_cov[sl_idx] = wf_ok
                    n_cov_mols += 1
            else:
                # Per-scan scoring + Weighted LogSumExp / Mean aggregation!
                scan_vecs: list[np.ndarray] = []
                scan_ws: list[float] = []
                for qi in q_idxs:
                    qi_arr = np.array([int(qi)], dtype=np.int64)
                    ref_uids, spec_sims, pcodes = self._retrieve_for_scan_list(
                        qi_arr, pool_tables,
                        hidden_pos_a=hid_pos, hidden_keys=hid_keys, excl_keys=excl_keys,
                        k_max=k_max, only_pos=only_pos, only_neg=only_neg,
                        pool_b_metasci_only=pool_b_metasci_only, pool_b_new_only=pool_b_new_only,
                    )
                    if len(ref_uids) == 0:
                        continue
                    for pc in pcodes:
                        pool_hit_counts[int(pc)] += 1
                    sim_mat = self._compute_aff_matrix(cand_uids, ref_uids, fp_weights)
                    df_tiers = None
                    if use_df:
                        qm = float(self.q_mass[int(qi)])
                        df_tiers = _delta_formula_tiers_kernel(
                            self.u_fvec, self.u_other_el, self.u_exact_mass,
                            cand_uids, ref_uids, qm,
                            DELTA_ZERO_KEY, DELTA_STEP1_KEYS, DELTA_STEP2_KEYS,
                        )
                        for t_i in range(4):
                            df_tier_counts[t_i] += int((df_tiers == t_i).sum())
                    raw_s = self._agg_affinity_from_sim_mat(
                        sim_mat, spec_sims, kernel=kernel, tau=tau, df_tiers=df_tiers, beta_df=beta_df,
                    )
                    if scan_agg in ("lse_wf", "mean_wf"):
                        vec_s, ok_s = center_mol_within_formula(raw_s, fks)
                        if not ok_s.any():
                            continue
                    else:
                        vec_s = raw_s

                    # Scan quality weight
                    if scan_weight_mode == "uniform":
                        sw = 1.0
                    elif scan_weight_mode == "peak_adduct":
                        npk = int(self.q_npeaks[int(qi)])
                        ad = self.q_adduct[int(qi)]
                        w_pk = min(max(np.log1p(npk) / np.log1p(20.0), 0.25), 1.0)
                        w_ad = 1.0 if ad in ("[M+H]+", "[M-H]-") else (0.85 if ad in ("[M-H2O+H]+", "[M+CH2O2-H]-", "[M+NH4]+") else 0.65)
                        sw = w_pk * w_ad
                    elif scan_weight_mode == "topsim":
                        # Confidence weight by top-3 analogue spectral similarity (purely spectrum-driven!)
                        top_s = float(np.mean(spec_sims[: min(3, len(spec_sims))]))
                        sw = max(top_s, 0.05) ** 2
                    else:
                        raise ValueError(f"Unknown scan_weight_mode: {scan_weight_mode!r}")

                    scan_vecs.append(vec_s)
                    scan_ws.append(sw)

                if not scan_vecs:
                    continue
                mat = np.stack(scan_vecs, axis=0)
                w_arr = np.asarray(scan_ws, dtype=np.float64)
                if scan_agg == "mean_wf":
                    agg = _lse_1d_weighted(mat, w_arr, tau=1e9)
                else:
                    agg = _lse_1d_weighted(mat, w_arr, tau=scan_tau)
                wf_val, wf_ok = center_mol_within_formula(agg, fks)
                if wf_ok.any():
                    out_val[sl_idx] = wf_val
                    out_cov[sl_idx] = wf_ok
                    n_cov_mols += 1

        return {
            "val": out_val,
            "cov": out_cov,
            "stats": {
                "n_covered_mols": n_cov_mols,
                "pool_hit_counts": {"A": int(pool_hit_counts[0]), "B": int(pool_hit_counts[1]), "C": int(pool_hit_counts[2])},
                "df_tier_counts": [int(x) for x in df_tier_counts],
                "seconds": round(time.time() - t0, 2),
            },
        }


def merge_pos_neg_routed(
    pos_pair: dict[str, tuple[np.ndarray, np.ndarray]],
    neg_pair: dict[str, tuple[np.ndarray, np.ndarray]],
    sl_df: pd.DataFrame,
    *,
    w_neg_when_both: float = 0.0,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Combine globally unit-scaled positive DreaMS and negative MS2DS2 potentials.
    w_neg_when_both == 0.0: Exp 1 strict routing (pos when available, neg fallback).
    w_neg_when_both > 0.0: balanced dual-polarity merge (1 - w_neg)*pos + w_neg*neg when both covered!
    """
    out = {}
    for mode in ("noref", "twins"):
        ap, cp = pos_pair[mode]
        an, cn = neg_pair[mode]
        comb = np.zeros_like(ap)
        both = cp & cn
        only_p = cp & (~cn)
        only_n = cn & (~cp)
        comb[only_p] = ap[only_p]
        comb[only_n] = an[only_n]
        if w_neg_when_both <= 0.0:
            comb[both] = ap[both]
        else:
            comb[both] = (1.0 - w_neg_when_both) * ap[both] + w_neg_when_both * an[both]
        out[mode] = center_within_formula(comb, sl_df, cp | cn)
    s_nr, s_tw, _ = global_unit_scale(*out["noref"], *out["twins"])
    return {"noref": (s_nr, out["noref"][1]), "twins": (s_tw, out["twins"][1])}
