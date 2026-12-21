#!/usr/bin/env python3
"""Stereo-free structural affinity + exact ΔFormula shift verification + weighted LogSumExp
scan-pooling scorer for Wave 18B Class 2A Experiment 3 (`IDF-ModCos-Ana`).

Features:
  - Strictly stereo-free FP similarities:
      * Binary folded `m2` (2048b), `m3` (1024b)
      * Unhashed sparse Count-Morgan Ruzicka & Binary `cm2`/`um2`, `cm3`/`um3`, `ctt`/`btt`, `cap`/`bap`
      * Mass-directed Asymmetric Tversky Count-Morgan containment (`tcm2`, `tcm3`) for glycoside/conjugate
        vs aglycone matching across wide mass shifts (`|dm| > 80 Da`)!
  - Exact biochemical `ΔFormula` shift verification (0-step isomer, 1-step & 2-step curated VNG+biochem
    deltas, verified against BOTH exact candidate formula mass AND observed neutral mass shift `dm`).
  - Native dual-polarity (`pos` + `neg`) IDF-ModCos with weighted `LogSumExp` multi-scan pooling,
    polarity-balanced combination, and strictly within-formula zero-mean potentials.
  - Strictly leak-free cross-set exclusion (`shortlist keys | stereo-free ik14 | answer keys`) and
    exact `P3 blind == 0.0` & `P3 stereo == 0.0` guarantees.

Zero CASMI / zero sealed_1_3 reads; strictly DEV_DATASETS folds 0-4.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import orthogonal_scorecard as OS  # noqa: E402
from pipeline.formula import rules  # noqa: E402
from pipeline.formula_to_isomer import virtual_np_grounded as VNG  # noqa: E402
from pipeline.isomer_rank import analogue as A  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

EXP1_FPS_DIR = Path("/home/dean/mass-spec-w18-c2a-dreams-ana/build/w18_c2a_dreams_ana/fps")
EXP6_FPS_DIR = Path("/home/dean/mass-spec-w18b-c2a-dreams-ana-v2/build/w18b_c2a_dreams_ana_v2/fps")
WORK_DIR = OUT / "w18b_c2a_idf_modcos_ana"

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False
    def njit(*args, **kwargs):
        def _dec(fn):
            return fn
        return _dec

_POP16 = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)

# --------------------------------------------------------------------------- Exact ΔFormula Tables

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
    VNG._delta(C=3, H=2, O=3), VNG._delta(C=-3, H=-2, O=-3),  # ±malonyl!
)


def _pack_delta10(vec: Sequence[int]) -> int:
    key = 0
    for i in range(10):
        v = int(vec[i]) + 32
        if v < 0 or v > 63:
            return -1
        key = (key << 6) | v
    return key


def build_delta_formula_tables() -> tuple[int, np.ndarray, np.ndarray]:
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
    return zero_key, np.asarray(s1_keys, dtype=np.int64), np.asarray(s2_keys, dtype=np.int64)


DELTA_ZERO_KEY, DELTA_STEP1_KEYS, DELTA_STEP2_KEYS = build_delta_formula_tables()


# --------------------------------------------------------------------------- Fast Numba Kernels

def _pad_to_u16(arr_u8: np.ndarray) -> np.ndarray:
    n, b = arr_u8.shape
    if b % 2 == 1:
        padded = np.zeros((n, b + 1), dtype=np.uint8)
        padded[:, :b] = arr_u8
        arr_u8 = padded
    return np.ascontiguousarray(arr_u8).view(np.uint16)


@njit(nogil=True, cache=True)
def _tanimoto_u16_indexed(arr_u16: np.ndarray, cand_uids: np.ndarray, ref_uids: np.ndarray, pop16: np.ndarray) -> np.ndarray:
    na, nb = len(cand_uids), len(ref_uids)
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


@njit(nogil=True, cache=True)
def _sparse_ruzicka_bin_tversky_indexed(
    ptr: np.ndarray,
    ids: np.ndarray,
    cnts: np.ndarray,
    sums: np.ndarray,
    cand_uids: np.ndarray,
    ref_uids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact Count Ruzicka Tanimoto, Unhashed Binary Tanimoto, AND Asymmetric Substructure
    Tversky Containment (alpha=0.25 on larger molecule, beta=0.75 on smaller molecule) in ONE pass."""
    na, nb = len(cand_uids), len(ref_uids)
    out_cnt = np.zeros((na, nb), dtype=np.float64)
    out_bin = np.zeros((na, nb), dtype=np.float64)
    out_tv = np.zeros((na, nb), dtype=np.float64)
    if na == 0 or nb == 0:
        return out_cnt, out_bin, out_tv
    for i in range(na):
        ua = cand_uids[i]
        if ua < 0:
            continue
        sa0, sa1 = ptr[ua], ptr[ua + 1]
        la = sa1 - sa0
        sum_a = sums[ua]
        if la == 0 or sum_a == 0:
            continue
        for j in range(nb):
            ub = ref_uids[j]
            if ub < 0:
                continue
            sb0, sb1 = ptr[ub], ptr[ub + 1]
            lb = sb1 - sb0
            sum_b = sums[ub]
            if lb == 0 or sum_b == 0:
                continue
            pa, pb = sa0, sb0
            inter_c = 0
            inter_b = 0
            while pa < sa1 and pb < sb1:
                ka, kb = ids[pa], ids[pb]
                if ka == kb:
                    ca, cb = cnts[pa], cnts[pb]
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
            # Asymmetric containment: weight excess of smaller molecule heavily (0.8), excess of larger lightly (0.2)
            s_big = sum_a if sum_a >= sum_b else sum_b
            s_sml = sum_b if sum_a >= sum_b else sum_a
            denom_tv = inter_c + 0.20 * (s_big - inter_c) + 0.80 * (s_sml - inter_c)
            if denom_tv > 0.0:
                out_tv[i, j] = inter_c / denom_tv
    return out_cnt, out_bin, out_tv


@njit(nogil=True, cache=True)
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


@njit(nogil=True, cache=True)
def _delta_formula_tiers_with_dm(
    fvec: np.ndarray,
    other_el: np.ndarray,
    exact_mass: np.ndarray,
    cand_uids: np.ndarray,
    ref_uids: np.ndarray,
    ref_dms: np.ndarray,
    q_neutral_mass: float,
    zero_key: int,
    step1_keys: np.ndarray,
    step2_keys: np.ndarray,
    check_obs_dm: bool,
) -> np.ndarray:
    """Return tier (na, nb) int8:
      0 = exact ΔFormula == 0 (same-formula isomer)
      1 = exact 1-step curated biosynthetic ΔFormula
      2 = exact 2-step curated biosynthetic ΔFormula
      3 = no curated match
    Checks |m_q - exact_mass(F_c)| <= max(10 mDa, 15 ppm) AND (if check_obs_dm)
    |obs_dm - (exact_mass(F_c) - exact_mass(F_r))| <= max(15 mDa, 20 ppm)."""
    na, nb = len(cand_uids), len(ref_uids)
    out = np.full((na, nb), 3, dtype=np.int8)
    if na == 0 or nb == 0 or not np.isfinite(q_neutral_mass) or q_neutral_mass <= 0.0:
        return out
    tol_q = 0.010
    pt_q = 15e-6 * q_neutral_mass
    if pt_q > tol_q:
        tol_q = pt_q

    for i in range(na):
        ua = cand_uids[i]
        if ua < 0 or other_el[ua]:
            continue
        mc = exact_mass[ua]
        if not np.isfinite(mc) or abs(q_neutral_mass - mc) > tol_q:
            continue
        for j in range(nb):
            ub = ref_uids[j]
            if ub < 0 or other_el[ub]:
                continue
            if check_obs_dm:
                mr = exact_mass[ub]
                if not np.isfinite(mr):
                    continue
                tol_dm = 0.015
                pt_dm = 20e-6 * (mc if mc > mr else mr)
                if pt_dm > tol_dm:
                    tol_dm = pt_dm
                if abs(float(ref_dms[j]) - (mc - mr)) > tol_dm:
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


# --------------------------------------------------------------------------- Centering & Pooling Helpers

def center_within_formula(raw_vals: np.ndarray, sl_df: pd.DataFrame, covered: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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
    n = len(vals)
    out = np.zeros(n, dtype=np.float64)
    ok = np.zeros(n, dtype=bool)
    if n < 2:
        return out, ok
    for fk in np.unique(fks):
        sel = np.flatnonzero(fks == fk)
        if len(sel) < 2:
            continue
        v = vals[sel]
        if not np.all(np.isfinite(v)):
            continue
        out[sel] = v - float(v.mean())
        ok[sel] = True
    return out, ok


def global_unit_scale(a_nr: np.ndarray, c_nr: np.ndarray, a_tw: np.ndarray | None = None, c_tw: np.ndarray | None = None):
    gstd = float(np.std(a_nr[c_nr])) if c_nr.any() else 1.0
    gstd = max(gstd, 1e-12)
    if a_tw is None:
        return a_nr / gstd, gstd
    return a_nr / gstd, a_tw / gstd, gstd


def _lse_1d_weighted(mat: np.ndarray, weights: np.ndarray, tau: float) -> np.ndarray:
    if mat.shape[0] == 1:
        return mat[0].copy()
    w = weights / max(float(weights.sum()), 1e-12)
    if tau >= 1e5:
        return np.sum(w[:, None] * mat, axis=0)
    scaled = mat / float(tau)
    mx = np.max(scaled, axis=0, keepdims=True)
    lse = mx[0] + np.log(np.maximum(np.sum(w[:, None] * np.exp(np.clip(scaled - mx, -60.0, 0.0)), axis=0), 1e-300))
    return float(tau) * lse


# --------------------------------------------------------------------------- Main Scorer Store

class IDFAnaStore:
    """Holds dev04 shortlist metadata, stereo-free global FPs + formulas, corpus key->uid maps,
    hide masks (`noref` & `twins`), and fast scoring methods over packed per-scan retrieval results."""

    def __init__(self, corpus_mol_keys: np.ndarray, corpus_mol_ik14: np.ndarray, corpus_mol_smiles: np.ndarray,
                 corpus_mol_is_e180: np.ndarray, q_meta: pd.DataFrame, *, log=print) -> None:
        t0 = time.time()
        self.log = log
        self.c_keys = corpus_mol_keys
        self.c_ik14 = corpus_mol_ik14
        self.c_is_e180 = corpus_mol_is_e180
        self.q_meta = q_meta
        self.q_pol = q_meta["polarity"].to_numpy(dtype=np.int8)
        self.q_mass = q_meta["neutral_mass"].to_numpy(dtype=np.float64)
        self.q_npeaks = q_meta["n_peaks"].to_numpy(dtype=np.int32)
        self.q_adduct = q_meta["adduct"].astype(str).to_numpy()

        # 1. Load stereo-free global FP + formula table (read-only from Exp 6; audited 0/500 stereo diffs!)
        all_smis = (EXP6_FPS_DIR / "global_unique_smiles.txt").read_text().splitlines()
        smi_to_uid = {s: i for i, s in enumerate(all_smis)}

        gfp = np.load(EXP6_FPS_DIR / "global_v2_fps.npz")
        self.u_valid = gfp["valid"]
        self.u_fvec = gfp["fvec"]
        self.u_other_el = gfp["other_el"]
        self.u_exact_mass = gfp["exact_mass"]
        self.u_m2 = _pad_to_u16(gfp["m2"])
        self.u_m3 = _pad_to_u16(gfp["m3"])
        self.sparse_fps: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for name in ("cm2", "cm3", "ctt", "cap"):
            self.sparse_fps[name] = (
                gfp[f"{name}_ptr"], gfp[f"{name}_id"], gfp[f"{name}_cnt"], gfp[f"{name}_sum"],
            )
        gfp.close()

        # Map UnifiedRefCorpus mol_code -> global FP uid
        self.c_uid = np.array([smi_to_uid.get(str(s), -1) for s in corpus_mol_smiles], dtype=np.int32)
        self.c_valid = (self.c_uid >= 0) & self.u_valid[np.maximum(self.c_uid, 0)]

        # 2. Load dev04_cube shortlist rows (strictly is_dev04 == True, 0 CASMI!)
        mols = pq.read_table(INPUTS / "dev04_cube" / "molecules.parquet").to_pandas()
        DC.assert_no_casmi(mols["dataset"].unique().tolist())
        self.mols_dev = mols[mols["is_dev04"].astype(bool)].reset_index(drop=True)
        dev_pairs = set(zip(self.mols_dev["dataset"].astype(str), self.mols_dev["molecule_id"].astype(str)))

        base = pq.read_table(
            INPUTS / "dev04_cube" / "base_candidates.parquet",
            columns=["dataset", "molecule_id", "key", "orig_row", "smiles", "formula_key", "in_shortlist", "is_answer"],
        ).to_pandas()

        ans_df = base[base["is_answer"].astype(bool)]
        self.mol_answer_keys: dict[tuple[str, str], set[str]] = {}
        for d, m, k in zip(ans_df["dataset"].astype(str), ans_df["molecule_id"].astype(str), ans_df["key"].astype(str)):
            if (d, m) in dev_pairs:
                self.mol_answer_keys.setdefault((d, m), set()).add(k)

        sl = base[base["in_shortlist"].astype(bool)].copy()
        keep_dev = np.array([(d, m) in dev_pairs for d, m in zip(sl["dataset"].astype(str), sl["molecule_id"].astype(str))], dtype=bool)
        self.sl_df = sl[keep_dev].reset_index(drop=True)
        self.sl_uid = np.array([smi_to_uid.get(str(s), -1) for s in self.sl_df["smiles"]], dtype=np.int32)
        self.sl_fk = self.sl_df["formula_key"].to_numpy(dtype=np.uint64)

        # Load candidate stereo-free ik14 map for airtight cross-set exclusion
        cand_smis = (EXP1_FPS_DIR / "cand_smiles.txt").read_text().splitlines()
        cfp1 = np.load(EXP1_FPS_DIR / "cand_multiscale_fps.npz")
        cand_ik14_arr = [x.decode() for x in cfp1["ik14"]]
        cfp1.close()
        smi_to_ik14 = dict(zip(cand_smis, cand_ik14_arr))

        self.mol_sl_indices: dict[tuple[str, str], np.ndarray] = {}
        self.mol_excl_keys: dict[tuple[str, str], frozenset[str]] = {}
        for (ds, mid), idx in self.sl_df.groupby(["dataset", "molecule_id"], sort=False).indices.items():
            idx_a = np.asarray(idx, dtype=np.int64)
            dm = (str(ds), str(mid))
            self.mol_sl_indices[dm] = idx_a
            ks = set(self.sl_df["key"].iloc[idx_a].astype(str).tolist())
            iks = {smi_to_ik14.get(str(s), "") for s in self.sl_df["smiles"].iloc[idx_a]}
            iks.discard("")
            ans_k = self.mol_answer_keys.get(dm, set())
            self.mol_excl_keys[dm] = frozenset(ks | iks | ans_k)

        # Query scan index by (tier, dataset, molecule_id)
        self.q_indices: dict[tuple[str, str, str], np.ndarray] = {}
        for (tier, ds, mid), idx in q_meta.groupby(["tier", "dataset", "molecule_id"], sort=False).indices.items():
            idx_a = np.asarray(idx, dtype=np.int64)
            ok_q = q_meta["usable_monomer"].iloc[idx_a].to_numpy(dtype=bool) & (self.q_npeaks[idx_a] > 0)
            self.q_indices[(str(tier), str(ds), str(mid))] = idx_a[ok_q]

        # Read hide_noref & hide_twins -> BOTH hidden Pool A ref_pos AND hidden keys/ik14 (for Pool B!)
        ref = Reference(INPUTS / "isomer_rank" / "reference")
        ref_keys_str = [k.decode() for k in ref.keys]
        ref_sk = np.asarray(ref.spectrum_key, dtype=np.int64)
        rs = pq.read_table(INPUTS / "orth_anacross" / "ref_structs_v1.parquet", columns=["key", "ik14"]).to_pandas()
        k2ik = dict(zip(rs["key"].astype(str), rs["ik14"].fillna("").astype(str)))

        self.hides_pos: dict[str, dict[tuple[str, str], np.ndarray]] = {"noref": {}, "twins": {}}
        self.hides_keys: dict[str, dict[tuple[str, str], frozenset[str]]] = {"noref": {}, "twins": {}}
        for ds in DC.DEV_DATASETS:
            mids_ds = set(self.mols_dev.loc[self.mols_dev["dataset"] == ds, "molecule_id"].astype(str).tolist())
            for mode in ("noref", "twins"):
                hp = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet"
                hmap, _ = A.read_hide(hp, ref, molecules=mids_ds)
                for mid, arr in hmap.items():
                    dm = (ds, str(mid))
                    self.hides_pos[mode][dm] = arr
                    hk = {ref_keys_str[ref_sk[int(p)]] for p in arr.tolist()}
                    hk_ik = {k2ik.get(k, k[:14]) for k in hk}
                    self.hides_keys[mode][dm] = frozenset(hk | hk_ik)

        log(
            f"[IDFAnaStore] {len(self.sl_df):,} sl_rows ({len(self.mol_sl_indices):,} mols), "
            f"corpus_valid_fps={int(self.c_valid.sum()):,}/{len(self.c_valid):,} in {time.time()-t0:.1f}s"
        )

    def _compute_aff_matrix(
        self,
        cand_uids: np.ndarray,
        ref_uids: np.ndarray,
        fp_weights: dict[str, float],
    ) -> np.ndarray:
        na, nb = len(cand_uids), len(ref_uids)
        tot = np.zeros((na, nb), dtype=np.float64)
        wsum = 0.0
        # (count_w, bin_w, tversky_w) per sparse FP family
        need_sparse: dict[str, list[float]] = {}
        for name, w in fp_weights.items():
            if w <= 0.0:
                continue
            wsum += w
            if name == "m2":
                tot += w * _tanimoto_u16_indexed(self.u_m2, cand_uids, ref_uids, _POP16)
            elif name == "m3":
                tot += w * _tanimoto_u16_indexed(self.u_m3, cand_uids, ref_uids, _POP16)
            elif name in ("cm2", "cm3", "ctt", "cap"):
                v = need_sparse.setdefault(name, [0.0, 0.0, 0.0])
                v[0] += w
            elif name in ("um2", "um3", "btt", "bap"):
                bk = {"um2": "cm2", "um3": "cm3", "btt": "ctt", "bap": "cap"}[name]
                v = need_sparse.setdefault(bk, [0.0, 0.0, 0.0])
                v[1] += w
            elif name in ("tcm2", "tcm3", "tctt"):
                bk = {"tcm2": "cm2", "tcm3": "cm3", "tctt": "ctt"}[name]
                v = need_sparse.setdefault(bk, [0.0, 0.0, 0.0])
                v[2] += w
            else:
                raise ValueError(f"Unknown fp name: {name!r}")

        for bk, (cw, bw, tw) in need_sparse.items():
            ptr, ids, cnts, sums = self.sparse_fps[bk]
            sc, sb, stv = _sparse_ruzicka_bin_tversky_indexed(ptr, ids, cnts, sums, cand_uids, ref_uids)
            if cw > 0.0:
                tot += cw * sc
            if bw > 0.0:
                tot += bw * sb
            if tw > 0.0:
                tot += tw * stv
        if wsum > 0.0:
            tot /= wsum
        return tot

    def _agg_affinity(
        self,
        sim_mat: np.ndarray,
        spec_sims: np.ndarray,
        *,
        kernel: str = "soft",
        tau: float = 0.08,
        df_tiers: np.ndarray | None = None,
        beta_df: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> np.ndarray:
        na, nb = sim_mat.shape
        use_df = df_tiers is not None and (beta_df[0] > 0.0 or beta_df[1] > 0.0 or beta_df[2] > 0.0)
        if kernel == "soft":
            z = (spec_sims.astype(np.float64) - float(spec_sims.max())) / float(tau)
            w_base = np.exp(np.clip(z, -60.0, 0.0))
            if use_df:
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
        elif kernel == "pow3_mean":
            w_base = np.maximum(spec_sims.astype(np.float64), 0.0) ** 3
            if use_df:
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
            s = float(w_base.sum())
            if s <= 1e-12:
                return np.zeros(na, dtype=np.float64)
            return sim_mat @ (w_base / s)
        elif kernel == "maxp3":
            s_pos = np.maximum(spec_sims.astype(np.float64), 0.0) ** 3
            if use_df:
                boost = np.ones((na, nb), dtype=np.float64)
                if beta_df[0] > 0.0:
                    boost[df_tiers == 0] += beta_df[0]
                if beta_df[1] > 0.0:
                    boost[df_tiers == 1] += beta_df[1]
                if beta_df[2] > 0.0:
                    boost[df_tiers == 2] += beta_df[2]
                return np.max(sim_mat * (s_pos[None, :] * boost), axis=1)
            return np.max(sim_mat * s_pos[None, :], axis=1)
        else:
            raise ValueError(f"Unknown kernel: {kernel!r}")

    def score_packed(
        self,
        packed: Mapping[str, np.ndarray],
        *,
        branches: Sequence[tuple[str, str, float]] = (("win_cos", "cos", 0.0),),
        fp_weights: dict[str, float] | None = None,
        tier: str = "up_to_3",
        k_max: int = 32,
        kernel: str = "soft",
        tau: float = 0.08,
        min_matched: int = 3,
        max_abs_dm: float | None = None,
        allow_pools: tuple[int, ...] = (0, 1, 2),
        exclude_e180: bool = False,
        only_pos: bool = False,
        only_neg: bool = False,
        beta_df: tuple[float, float, float] = (0.0, 0.0, 0.0),
        check_obs_dm: bool = True,
        scan_agg: str = "pool_max",
        scan_tau: float = 0.05,
        scan_weight_mode: str = "uniform",
        donor_map: dict[tuple[str, str], tuple[str, str]] | None = None,
        mol_subset: set[tuple[str, str]] | None = None,
        empty_control: bool = False,
    ) -> dict[str, Any]:
        """Score dev04 shortlist rows from packed per-scan retrieval results.

        `branches`: list of (branch_name, score_field, sim_bias) tuples, e.g.:
          - Arm A: `(("win_cos", "cos", 0.0),)` or `(("win_ent", "ent", 0.0),)`
          - Arm B: `(("wide_cos", "cos", 0.0),)` or `(("wide_tv", "tv", 0.0),)`
          - Arm C Hybrid: `(("win_cos", "cos", 0.0), ("wide_cos", "cos", 0.0))` or `("win_ent", "ent", 0.0), ("wide_tv", "tv", -0.05)`
        `score_field` can be `"cos"`, `"ent"`, `"fcos"`, `"tv"`, or `"cos_ent"` (`0.5*cos + 0.5*ent`).
        """
        t0 = time.time()
        if fp_weights is None:
            fp_weights = {"m3": 0.25, "cm3": 0.55, "ctt": 0.20}
        n_rows = len(self.sl_df)
        out_val = np.zeros(n_rows, dtype=np.float64)
        out_cov = np.zeros(n_rows, dtype=bool)
        if empty_control:
            return {"val": out_val, "cov": out_cov, "stats": {"n_covered_mols": 0, "seconds": 0.0}}

        q_idx_arr = packed["q_idx"]
        q_to_slot = {int(q): i for i, q in enumerate(q_idx_arr.tolist())}

        # Pre-extract branch arrays for fast inner-loop access
        br_arrays = []
        for bname, sfield, sbias in branches:
            ptr = packed[f"{bname}__ptr"]
            mol = packed[f"{bname}__mol"]
            pool = packed[f"{bname}__pool"]
            mt = packed[f"{bname}__matched"]
            dm = packed[f"{bname}__dm"]
            if sfield == "cos_ent":
                sc = 0.5 * (packed[f"{bname}__cos"] + packed[f"{bname}__ent"])
            elif sfield == "cos_ent_7030":
                sc = 0.7 * packed[f"{bname}__cos"] + 0.3 * packed[f"{bname}__ent"]
            elif sfield == "cos_ent_3070":
                sc = 0.3 * packed[f"{bname}__cos"] + 0.7 * packed[f"{bname}__ent"]
            else:
                sc = packed[f"{bname}__{sfield}"]
            br_arrays.append((ptr, mol, pool, sc, mt, dm, float(sbias)))

        pool_ok_mask = np.zeros(4, dtype=bool)
        for p_i in allow_pools:
            pool_ok_mask[p_i] = True

        use_df = (beta_df[0] > 0.0) or (beta_df[1] > 0.0) or (beta_df[2] > 0.0)
        n_cov_mols = 0
        pool_hits = np.zeros(3, dtype=np.int64)
        far_hits = 0

        def _extract_analogues(q_list: np.ndarray, excl_keys: frozenset[str]):
            best_by_mol: dict[int, tuple[float, int, float, int]] = {}  # mc -> (eff_sim, uid, dm, pool)
            for qi in q_list:
                slot = q_to_slot.get(int(qi), -1)
                if slot < 0:
                    continue
                for ptr, mol, pool, sc, mt, dm, sbias in br_arrays:
                    a, b = int(ptr[slot]), int(ptr[slot + 1])
                    for p in range(a, b):
                        if int(mt[p]) < min_matched:
                            continue
                        pl = int(pool[p])
                        if not pool_ok_mask[pl]:
                            continue
                        dm_v = float(dm[p])
                        if max_abs_dm is not None and abs(dm_v) > max_abs_dm:
                            continue
                        mc = int(mol[p])
                        if not self.c_valid[mc]:
                            continue
                        if exclude_e180 and self.c_is_e180[mc]:
                            continue
                        mk = self.c_keys[mc]
                        ik = self.c_ik14[mc]
                        if mk in excl_keys or (ik and ik in excl_keys):
                            continue
                        sv = float(sc[p]) + sbias
                        prev = best_by_mol.get(mc)
                        if prev is None or sv > prev[0]:
                            best_by_mol[mc] = (sv, int(self.c_uid[mc]), dm_v, pl)
            if not best_by_mol:
                return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int8)
            items = sorted(best_by_mol.values(), key=lambda x: -x[0])[:k_max]
            sims = np.array([x[0] for x in items], dtype=np.float32)
            uids = np.array([x[1] for x in items], dtype=np.int32)
            dms = np.array([x[2] for x in items], dtype=np.float32)
            pls = np.array([x[3] for x in items], dtype=np.int8)
            return uids, sims, dms, pls

        for dm_key, sl_idx in self.mol_sl_indices.items():
            if mol_subset is not None and dm_key not in mol_subset:
                continue
            q_dm = donor_map[dm_key] if (donor_map is not None and dm_key in donor_map) else dm_key
            q_idxs = self.q_indices.get((tier, q_dm[0], q_dm[1]))
            if q_idxs is None or len(q_idxs) == 0:
                continue
            if only_pos:
                q_idxs = q_idxs[self.q_pol[q_idxs] > 0]
            elif only_neg:
                q_idxs = q_idxs[self.q_pol[q_idxs] < 0]
            if len(q_idxs) == 0:
                continue

            cand_uids = self.sl_uid[sl_idx]
            fks = self.sl_fk[sl_idx]
            excl = self.mol_excl_keys[dm_key]

            if scan_agg == "pool_max":
                ref_uids, spec_sims, ref_dms, pls = _extract_analogues(q_idxs, excl)
                if len(ref_uids) == 0:
                    continue
                for pl in pls.tolist():
                    pool_hits[pl] += 1
                far_hits += int((np.abs(ref_dms) > 200.0).sum())
                sim_mat = self._compute_aff_matrix(cand_uids, ref_uids, fp_weights)
                df_tiers = None
                if use_df:
                    qm_arr = self.q_mass[q_idxs]
                    qm_fin = qm_arr[np.isfinite(qm_arr)]
                    qm = float(np.median(qm_fin)) if len(qm_fin) else float("nan")
                    df_tiers = _delta_formula_tiers_with_dm(
                        self.u_fvec, self.u_other_el, self.u_exact_mass,
                        cand_uids, ref_uids, ref_dms, qm,
                        DELTA_ZERO_KEY, DELTA_STEP1_KEYS, DELTA_STEP2_KEYS, check_obs_dm,
                    )
                raw_aff = self._agg_affinity(sim_mat, spec_sims, kernel=kernel, tau=tau, df_tiers=df_tiers, beta_df=beta_df)
                wf_val, wf_ok = center_mol_within_formula(raw_aff, fks)
                if wf_ok.any():
                    out_val[sl_idx] = wf_val
                    out_cov[sl_idx] = wf_ok
                    n_cov_mols += 1
            else:
                scan_vecs: list[np.ndarray] = []
                scan_ws: list[float] = []
                for qi in q_idxs:
                    ref_uids, spec_sims, ref_dms, pls = _extract_analogues(np.array([int(qi)], dtype=np.int64), excl)
                    if len(ref_uids) == 0:
                        continue
                    for pl in pls.tolist():
                        pool_hits[pl] += 1
                    far_hits += int((np.abs(ref_dms) > 200.0).sum())
                    sim_mat = self._compute_aff_matrix(cand_uids, ref_uids, fp_weights)
                    df_tiers = None
                    if use_df:
                        qm = float(self.q_mass[int(qi)])
                        df_tiers = _delta_formula_tiers_with_dm(
                            self.u_fvec, self.u_other_el, self.u_exact_mass,
                            cand_uids, ref_uids, ref_dms, qm,
                            DELTA_ZERO_KEY, DELTA_STEP1_KEYS, DELTA_STEP2_KEYS, check_obs_dm,
                        )
                    raw_s = self._agg_affinity(sim_mat, spec_sims, kernel=kernel, tau=tau, df_tiers=df_tiers, beta_df=beta_df)
                    if scan_agg in ("lse_wf", "mean_wf"):
                        vec_s, ok_s = center_mol_within_formula(raw_s, fks)
                        if not ok_s.any():
                            continue
                    else:
                        vec_s = raw_s

                    if scan_weight_mode == "uniform":
                        sw = 1.0
                    elif scan_weight_mode == "peak_adduct":
                        npk = int(self.q_npeaks[int(qi)])
                        ad = self.q_adduct[int(qi)]
                        w_pk = min(max(np.log1p(npk) / np.log1p(20.0), 0.25), 1.0)
                        w_ad = 1.0 if ad in ("[M+H]+", "[M-H]-") else (0.85 if ad in ("[M-H2O+H]+", "[M+CH2O2-H]-", "[M+NH4]+") else 0.65)
                        sw = w_pk * w_ad
                    elif scan_weight_mode == "topsim":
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
                agg = _lse_1d_weighted(mat, w_arr, tau=1e9 if scan_agg == "mean_wf" else scan_tau)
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
                "pool_hits": {"A": int(pool_hits[0]), "metasci": int(pool_hits[1]), "extlib": int(pool_hits[2])},
                "far_hits_gt200": int(far_hits),
                "seconds": round(time.time() - t0, 2),
            },
        }


def combine_pos_neg(
    pos_res: dict[str, Any],
    neg_res: dict[str, Any],
    sl_df: pd.DataFrame,
    *,
    w_neg_both: float = 0.40,
) -> tuple[np.ndarray, np.ndarray]:
    """Polarity-balanced merge of globally unit-scaled positive and negative IDF-ModCos potentials."""
    vp, cp = pos_res["val"], pos_res["cov"]
    vn, cn = neg_res["val"], neg_res["cov"]
    sp = vp / max(float(np.std(vp[cp])) if cp.any() else 1.0, 1e-12)
    sn = vn / max(float(np.std(vn[cn])) if cn.any() else 1.0, 1e-12)
    comb = np.zeros_like(sp)
    both = cp & cn
    comb[cp & (~cn)] = sp[cp & (~cn)]
    comb[cn & (~cp)] = sn[cn & (~cp)]
    comb[both] = (1.0 - w_neg_both) * sp[both] + w_neg_both * sn[both]
    return center_within_formula(comb, sl_df, cp | cn)


# --------------------------------------------------------------------------- Fast S_sel Evaluator

class FastSSelEvaluator:
    """Fast OOF conditional-logit evaluator on S_sel (70% selection split, 0 CASMI)."""

    def __init__(self, store: IDFAnaStore) -> None:
        self.U = OS.load_dev04_universe(population="sel", exclude_inspected=True)
        assert self.U.provenance["n_external_check_rows_loaded"] == 0
        self.sc = OS.Scorecard(self.U, log=lambda *a: None)
        sl = store.sl_df
        key_to_i = {
            (str(d), str(m), str(k), int(r)): i
            for i, (d, m, k, r) in enumerate(zip(sl["dataset"], sl["molecule_id"], sl["key"], sl["orig_row"]))
        }
        ur = self.U.rows
        self.sl_idx_of_u = np.array(
            [key_to_i[(str(d), str(m), str(k), int(r))] for d, m, k, r in zip(ur["dataset"], ur["molecule_id"], ur["key"], ur["orig_row"])],
            dtype=np.int64,
        )

        chans_bf, off_bf = self.sc.basis("B_full")
        chans_bs, _ = self.sc.basis("B_spec")
        self.b_full_X = np.column_stack([self.sc.feat(c, "native") for c in chans_bf])
        self.b_full_off = self.sc.feat(off_bf, "native")
        self.b_spec_X = np.column_stack([self.sc.feat(c, "native") for c in chans_bs])
        self.ds_u = self.U.mol_dataset
        self.folds_u = self.U.mol_fold
        self.non_tb = self.ds_u != "timsbench_plant_standards"

        self.b_full_ref = np.zeros(self.U.n_molecules)
        self.b_spec_ref = np.zeros(self.U.n_molecules)
        for f in OS.DEV_FOLDS:
            te_g = self.folds_u == f
            tr_g = (~te_g) & self.non_tb
            tr_r, tr_p, tr_a = OS._sub_groups(self.U.group_ptr, self.U.answer_idx, tr_g)
            te_r, te_p, te_a = OS._sub_groups(self.U.group_ptr, self.U.answer_idx, te_g)
            w_bs = OS.conditional_logit_fit(self.b_spec_X[tr_r], tr_p, tr_a, nonneg=True)
            self.b_spec_ref[te_g] = OS.conditional_logit_nll(w_bs, self.b_spec_X[te_r], te_p, te_a)
            w_bf = OS.conditional_logit_fit(self.b_full_X[tr_r], tr_p, tr_a, offset=self.b_full_off[tr_r], nonneg=True)
            self.b_full_ref[te_g] = OS.conditional_logit_nll(w_bf, self.b_full_X[te_r], te_p, te_a, offset=self.b_full_off[te_r])

        mols = self.U.molecules
        self.is_env = self.ds_u == "enveda_natural_products"
        self.is_pub = self.ds_u == "public_natural_products"
        self.is_tb = self.ds_u == "timsbench_plant_standards"
        self.is_gnps = self.ds_u == "gnps_timstof_stress"
        self.is_np_neg = (self.is_env | self.is_pub) & (~mols["has_pos_query"].to_numpy(dtype=bool)) & mols["has_neg_query"].to_numpy(dtype=bool)
        self.is_np_dual = (self.is_env | self.is_pub) & mols["has_pos_query"].to_numpy(dtype=bool) & mols["has_neg_query"].to_numpy(dtype=bool)
        self.sel_mols = set(zip(mols["dataset"].astype(str), mols["molecule_id"].astype(str)))

        # Also keep raw_ana for quick correlation readout
        self.u_raw_ana = self.sc.feat("raw_ana", "native")

    def eval_signal(self, sl_vals: np.ndarray, sl_cov: np.ndarray | None = None) -> dict[str, Any]:
        if sl_cov is not None and sl_cov.any():
            sd = float(np.std(sl_vals[sl_cov]))
        else:
            sd = float(np.std(sl_vals))
        s_scaled = sl_vals / max(sd, 1e-12)
        u_vals = s_scaled[self.sl_idx_of_u].astype(np.float64)

        X_bf = np.column_stack([self.b_full_X, u_vals])
        X_bs = np.column_stack([self.b_spec_X, u_vals])
        X_sa = u_vals[:, None]

        bf_new = np.zeros(self.U.n_molecules)
        bs_new = np.zeros(self.U.n_molecules)
        sa_new = np.zeros(self.U.n_molecules)
        bf_w = []
        for f in OS.DEV_FOLDS:
            te_g = self.folds_u == f
            tr_g = (~te_g) & self.non_tb
            tr_r, tr_p, tr_a = OS._sub_groups(self.U.group_ptr, self.U.answer_idx, tr_g)
            te_r, te_p, te_a = OS._sub_groups(self.U.group_ptr, self.U.answer_idx, te_g)
            w_sa = OS.conditional_logit_fit(X_sa[tr_r], tr_p, tr_a, nonneg=True)
            sa_new[te_g] = OS.conditional_logit_nll(w_sa, X_sa[te_r], te_p, te_a)
            w_bs = OS.conditional_logit_fit(X_bs[tr_r], tr_p, tr_a, nonneg=True)
            bs_new[te_g] = OS.conditional_logit_nll(w_bs, X_bs[te_r], te_p, te_a)
            w_bf = OS.conditional_logit_fit(X_bf[tr_r], tr_p, tr_a, offset=self.b_full_off[tr_r], nonneg=True)
            bf_new[te_g] = OS.conditional_logit_nll(w_bf, X_bf[te_r], te_p, te_a, offset=self.b_full_off[te_r])
            bf_w.append(float(w_bf[-1]))

        d_bf = self.b_full_ref - bf_new
        d_bs = self.b_spec_ref - bs_new
        d_sa = np.log(np.diff(self.U.group_ptr).astype(np.float64)) - sa_new

        # Quick Pearson r vs raw_ana across finite rows
        ok_r = np.isfinite(u_vals) & np.isfinite(self.u_raw_ana)
        r_raw = float(np.corrcoef(u_vals[ok_r], self.u_raw_ana[ok_r])[0, 1]) if ok_r.sum() > 10 else 0.0

        def _agg(d: np.ndarray) -> dict[str, float]:
            env = float(d[self.is_env].mean())
            pub = float(d[self.is_pub].mean())
            return {
                "np_eq": round(0.5 * (env + pub), 5),
                "enveda": round(env, 5),
                "public_np": round(pub, 5),
                "timsbench": round(float(d[self.is_tb].mean()), 5),
                "gnps": round(float(d[self.is_gnps].mean()), 5),
                "np_neg_only": round(float(d[self.is_np_neg].mean()), 5) if self.is_np_neg.any() else 0.0,
                "np_dual": round(float(d[self.is_np_dual].mean()), 5) if self.is_np_dual.any() else 0.0,
            }

        return {
            "vs_b_full": _agg(d_bf),
            "vs_b_spec": _agg(d_bs),
            "standalone": _agg(d_sa),
            "r_vs_raw_ana": round(r_raw, 4),
            "mean_bf_weight": round(float(np.mean(bf_w)), 4),
        }
