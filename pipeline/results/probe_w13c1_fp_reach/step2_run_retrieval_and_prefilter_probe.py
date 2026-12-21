"""Step 2 (0-CU local CPU): W13-C1 Probe 1 — FP-Guided Parent Retrieval (Tier 3A + Tier 3B)
& Stage-1 Candidate Pre-Filter Speed/Recall Benchmark.

Compares W13-C1 v2 H1 (5,286-bit predicted FP: soft-Tanimoto, BCE log-likelihood, binary-T35
Tanimoto) against existing MS2 baselines:
  - Store (a): Non-e180 Reference Parent store (`RefParentIndex`, 93,862 measured MS2 parents)
               vs `VNG.pair_modified_cosines` (`modcos`).
  - Store (b): Unmeasured COCONUT 2.0 store (`coconut_glacier_parents.parquet`, 419,506 unique IK14s)
               vs `#59` `hybrid_60_mp` (`GLACIER v2` predicted MS2).

Regimes:
  - Tier 3A (Leave-IK14-Out): self `accepted_keys` excluded.
  - Tier 3B (Leave-Congener-Cluster-Out): all parents with Morgan-2048 Tanimoto >= 0.72 to
    ground truth excluded via `boardsim_ac_data.compute_congener_exclusions`.
  - Pre-filter benchmark: fast bit-packed H1 vs `ens4` + `FLARE v2` on `enveda_0_4` + `timsbench`
    Stage-1 candidate pools (`*_wide_gen_v1.json` + `*_mmp_live_gen_v1.json`).

Strict invariants:
  - 0 CU local CPU only (`OMP_NUM_THREADS=1`, max 8 workers).
  - ZERO CASMI reads (`casmi_files_read == 0`).
  - ZERO `final_slice_t1.txt` overlap.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
from multiprocessing import get_context
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads, mp_worker_initializer

configure_worker_threads(1)

from numba import njit
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation.boardsim_ac_data import (
    assert_no_casmi,
    compute_congener_exclusions,
    load_final_slice_t1_keys,
    morgan2048_fp,
)
from pipeline.formula import rules
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import predicted_parent_index as PPI
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR, TOL_DA
from pipeline.isomer_rank.library_match import COMPATIBLE_ADDUCTS
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT
from pipeline.subformula_ranker.fp_targets import FP_TOTAL_BITS, compute_fp_5286

WORK_DIR = OUT / "probe_w13c1_fp_reach"
RES_DIR = Path(__file__).resolve().parent
EVAL_IDX_PATH = INPUTS / "evaluation" / "index.json"
SCORE_CACHE = INPUTS / "track2_reach_v2" / "score_cache"
COCONUT_PATH = INPUTS / "w12_coconut_glacier_parents" / "coconut_glacier_parents.parquet"
MMP_LIB_PATH = INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json"

MASS_WINDOW_DA = 180.0
TAU_CLUSTER_3B = 0.72
N_WORKERS = 8
TOPK_EVAL = (20, 50)
PROTON_MASS = 1.007276466812


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Fast Numba CSR Bit-Index Conversion & Multi-Metric FP Scoring
# ---------------------------------------------------------------------------

@njit(cache=True)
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
                    idx = base + b
                    if idx < 5286:
                        bit_idx[pos] = np.uint16(idx)
                        pos += 1
    return bit_idx, offsets


@njit(cache=True)
def _score_fp_subset_csr(
    cand_idx: np.ndarray,
    bit_idx: np.ndarray,
    offsets: np.ndarray,
    popcnt: np.ndarray,
    h1_probs: np.ndarray,
    h1_logits: np.ndarray,
    h1_bin35: np.ndarray,
    sum_p: float,
    sum_b35: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact (soft_tanimoto, bce_dot_logit, bin35_tanimoto) for `cand_idx` in one pass."""
    m = cand_idx.shape[0]
    soft_t = np.empty(m, dtype=np.float32)
    bce_s = np.empty(m, dtype=np.float32)
    bin35_t = np.empty(m, dtype=np.float32)
    for j in range(m):
        i = cand_idx[j]
        s0 = offsets[i]
        s1 = offsets[i + 1]
        pc = float(popcnt[i])
        dp = 0.0
        dl = 0.0
        db = 0.0
        for p in range(s0, s1):
            b = bit_idx[p]
            dp += h1_probs[b]
            dl += h1_logits[b]
            db += h1_bin35[b]
        denom_s = sum_p + pc - dp
        soft_t[j] = np.float32(dp / denom_s) if denom_s > 1e-12 else np.float32(0.0)
        bce_s[j] = np.float32(dl)
        denom_b = sum_b35 + pc - db
        bin35_t[j] = np.float32(db / denom_b) if denom_b > 1e-12 else np.float32(0.0)
    return soft_t, bce_s, bin35_t


@njit(cache=True)
def _score_ref_modcos_pairs(
    q_mzs: np.ndarray,
    q_its: np.ndarray,
    q_offs: np.ndarray,
    q_precs: np.ndarray,
    q_idx_arr: np.ndarray,
    r_idx_arr: np.ndarray,
    ref_mz: np.ndarray,
    ref_it: np.ndarray,
    ref_starts: np.ndarray,
    ref_precs: np.ndarray,
    tol: float,
    below_prec: float,
    min_mp: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Batch Numba exact modified cosine matching `VNG._modified_cosine_one`."""
    n = q_idx_arr.shape[0]
    scores = np.zeros(n, dtype=np.float64)
    mps = np.zeros(n, dtype=np.int32)
    for k in range(n):
        qi = q_idx_arr[k]
        ri = r_idx_arr[k]
        am = q_mzs[q_offs[qi] : q_offs[qi + 1]]
        ai = q_its[q_offs[qi] : q_offs[qi + 1]]
        ap = q_precs[qi]
        bm = ref_mz[ref_starts[ri] : ref_starts[ri + 1]]
        bi = ref_it[ref_starts[ri] : ref_starts[ri + 1]]
        bp = ref_precs[ri]
        dmz = ap - bp
        mc, _me, mp = PPI._modified_cosine_and_entropy_one(am, ai, ap, bm, bi, bp, dmz, tol, below_prec)
        if mp >= min_mp:
            scores[k] = mc
            mps[k] = mp
    return scores, mps


@njit(cache=True)
def _score_coco_hybrid60_pairs(
    q_mzs: np.ndarray,
    q_its: np.ndarray,
    q_offs: np.ndarray,
    q_precs: np.ndarray,
    q_idx_arr: np.ndarray,
    p_idx_arr: np.ndarray,
    p_mz: np.ndarray,
    p_it: np.ndarray,
    p_starts: np.ndarray,
    p_ends: np.ndarray,
    p_precs: np.ndarray,
    tol: float,
    below_prec: float,
    min_mp: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Batch Numba exact `#59` `hybrid_60_mp` (`0.50*mc + 0.35*me + 0.15*min(mp,12)/12`)."""
    n = q_idx_arr.shape[0]
    scores = np.zeros(n, dtype=np.float64)
    mps = np.zeros(n, dtype=np.int32)
    for k in range(n):
        qi = q_idx_arr[k]
        pi = p_idx_arr[k]
        am = q_mzs[q_offs[qi] : q_offs[qi + 1]]
        ai = q_its[q_offs[qi] : q_offs[qi + 1]]
        ap = q_precs[qi]
        bm = p_mz[p_starts[pi] : p_ends[pi]]
        bi = p_it[p_starts[pi] : p_ends[pi]]
        bp = p_precs[pi]
        dmz = ap - bp
        mc, me, mp = PPI._modified_cosine_and_entropy_one(am, ai, ap, bm, bi, bp, dmz, tol, below_prec)
        if mp >= min_mp:
            mp_term = min(float(mp), 12.0) / 12.0
            scores[k] = 0.50 * mc + 0.35 * me + 0.15 * mp_term
            mps[k] = mp
    return scores, mps


# ---------------------------------------------------------------------------
# Formula / Delta Utilities & Stage-1 Reaction/MMP Worker
# ---------------------------------------------------------------------------

def formula_str_to_counts(formula: str) -> np.ndarray:
    c = rules.parse_formula(formula)
    return np.asarray(c, dtype=np.int64)


def counts_to_fkey(counts: np.ndarray) -> int:
    return int(rules.pack_keys(counts.reshape(1, -1))[0])


def fkey_to_counts(fkey: int) -> np.ndarray:
    return np.asarray(rules.unpack_keys(np.asarray([fkey], dtype=np.uint64))[0], dtype=np.int64)


# Global worker state for parallel Stage-1 generation verification
_W_RXNS_BY_DELTA: dict[tuple[int, ...], list[VNG.Reaction]] | None = None
_W_MMP_LIB: MEG.MMPLibrary | None = None
_W_TWO_STEP_MAP: dict[tuple[int, ...], list[tuple[tuple[int, ...], tuple[int, ...]]]] | None = None


def _init_gen_worker(mmp_lib_path: str) -> None:
    global _W_RXNS_BY_DELTA, _W_MMP_LIB, _W_TWO_STEP_MAP
    mp_worker_initializer(1)
    by_d: dict[tuple[int, ...], list[VNG.Reaction]] = defaultdict(list)
    for rxn in VNG.CURATED_REACTIONS:
        by_d[rxn.delta].append(rxn)
    _W_RXNS_BY_DELTA = dict(by_d)
    _W_MMP_LIB = MEG.MMPLibrary.from_json(Path(mmp_lib_path))

    # Build 2-step curated reaction delta pairs (limit to core common 1-step deltas for speed)
    # Keep top-40 most common 1-step deltas (covers methylation, hydroxylation, redox, hydration,
    # acetylation, methoxylation, glycosylation, prenylation, etc.)
    d1_list = list(_W_RXNS_BY_DELTA.keys())
    two_map: dict[tuple[int, ...], list[tuple[tuple[int, ...], tuple[int, ...]]]] = defaultdict(list)
    for i, d1 in enumerate(d1_list):
        for j in range(i, len(d1_list)):
            d2 = d1_list[j]
            dsum = tuple(a + b for a, b in zip(d1, d2))
            if all(x == 0 for x in dsum):
                continue
            # Keep at most 4 (d1, d2) decompositions per net 2-step delta
            if len(two_map[dsum]) < 4:
                two_map[dsum].append((d1, d2))
    _W_TWO_STEP_MAP = dict(two_map)


def _eval_parent_gen_batch(
    tasks: list[tuple[str, str, int, str, tuple[int, ...], list[str], bool]]
) -> list[tuple[str, int, str, bool, bool, bool]]:
    """Worker: for each `(parent_key, parent_smiles, target_fkey, acc_sig, delta, accepted_keys, do_2step)`,
    return `(parent_key, target_fkey, acc_sig, vnp1_hit, mmp_hit, vnp2_hit)`."""
    assert _W_RXNS_BY_DELTA is not None and _W_MMP_LIB is not None and _W_TWO_STEP_MAP is not None
    out: list[tuple[str, int, str, bool, bool, bool]] = []
    for pkey, psmi, tfk, acc_sig, delta, acc_list, do_2step in tasks:
        acc_set = set(acc_list)
        t_counts = fkey_to_counts(tfk)
        vnp1_hit = False
        mmp_hit = False
        vnp2_hit = False

        # 1. vnp_1step
        rxns = _W_RXNS_BY_DELTA.get(delta)
        if rxns:
            pmol = VNG._prepare_parent_mol(psmi)
            if pmol is not None:
                for rxn in rxns:
                    prods = VNG.apply_reaction_to_mol(pmol, rxn, t_counts)
                    for smi in prods:
                        if structures.competition_key(smi) in acc_set:
                            vnp1_hit = True
                            break
                    if vnp1_hit:
                        break

        # 2. mmp_edit (1-cut COCONUT MMP)
        if (
            delta in _W_MMP_LIB.r_swap_by_delta
            or delta in _W_MMP_LIB.h_add_by_delta
            or delta in _W_MMP_LIB.r_del_by_delta
        ):
            prods_mmp = MEG.apply_mmp_transforms_to_mol(psmi, tfk, delta, _W_MMP_LIB, max_products=32)
            for pdict in prods_mmp:
                if structures.competition_key(pdict["smiles"]) in acc_set:
                    mmp_hit = True
                    break

        # 3. vnp_2step (Tier 3B only, when 1-step didn't already hit)
        if do_2step and not vnp1_hit and not mmp_hit:
            pairs = _W_TWO_STEP_MAP.get(delta)
            if pairs:
                pmol = VNG._prepare_parent_mol(psmi)
                if pmol is not None:
                    p_counts = VNG._mol_neutral_counts(pmol)
                    if p_counts is not None:
                        for d1, d2 in pairs:
                            if vnp2_hit:
                                break
                            # Try order (d1, d2) and (d2, d1) if distinct
                            orders = [(d1, d2)] if d1 == d2 else [(d1, d2), (d2, d1)]
                            for da, db in orders:
                                if vnp2_hit:
                                    break
                                mid_counts = p_counts + np.asarray(da, dtype=np.int64)
                                if (mid_counts < 0).any() or not rules.valid(mid_counts.reshape(1, -1))[0]:
                                    continue
                                inter_smis: list[str] = []
                                seen_i: set[str] = set()
                                for r1 in _W_RXNS_BY_DELTA.get(da, [])[:3]:
                                    for is_s in VNG.apply_reaction_to_mol(pmol, r1, mid_counts, max_products=6):
                                        if is_s not in seen_i:
                                            seen_i.add(is_s)
                                            inter_smis.append(is_s)
                                            if len(inter_smis) >= 6:
                                                break
                                    if len(inter_smis) >= 6:
                                        break
                                for is_s in inter_smis:
                                    if vnp2_hit:
                                        break
                                    imol = VNG._prepare_parent_mol(is_s)
                                    if imol is None:
                                        continue
                                    for r2 in _W_RXNS_BY_DELTA.get(db, [])[:3]:
                                        for ps2 in VNG.apply_reaction_to_mol(imol, r2, t_counts, max_products=8):
                                            if structures.competition_key(ps2) in acc_set:
                                                vnp2_hit = True
                                                break
                                        if vnp2_hit:
                                            break

        out.append((pkey, tfk, acc_sig, vnp1_hit, mmp_hit, vnp2_hit))
    return out


# ---------------------------------------------------------------------------
# Load Query Spectra for MS2 Baselines
# ---------------------------------------------------------------------------

def load_query_spectra_flat(qdf: pd.DataFrame) -> dict[str, Any]:
    """Load query spectra for all 385 queries into flat arrays for fast Numba MS2 scoring."""
    eval_idx = json.loads(EVAL_IDX_PATH.read_text(encoding="utf-8"))
    q_mzs_list: list[np.ndarray] = []
    q_its_list: list[np.ndarray] = []
    q_precs: list[float] = []
    q_adducts: list[str] = []
    q_pols: list[int] = []  # 0=pos, 1=neg
    mol_spec_indices: list[list[int]] = [[] for _ in range(len(qdf))]

    for ds, grp in qdf.groupby("dataset"):
        assert_no_casmi([ds])
        ds_dir = Path(eval_idx["datasets"][str(ds)]["dir"])
        sp_path = (
            ds_dir / "queries" / "up_to_16_spectra__conditional_adducts.parquet"
            if str(ds) == "timsbench_plant_standards"
            else ds_dir / "queries" / "up_to_16_spectra.parquet"
        )
        mids = grp["molecule_id"].astype(str).tolist()
        mid_to_qi = {str(r["molecule_id"]): int(i) for i, r in grp.iterrows()}
        sp_df = pq.read_table(
            sp_path,
            columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"],
            filters=[("molecule_id", "in", mids)],
        ).to_pandas()
        for _, r in sp_df.iterrows():
            qi = mid_to_qi[str(r["molecule_id"])]
            mz = np.asarray(r["ms2_mzs"], dtype=np.float64)
            it = np.asarray(r["ms2_normalized_intensities"], dtype=np.float64)
            ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
            mz, it = mz[ok], it[ok]
            if len(mz) > 1 and np.any(mz[1:] < mz[:-1]):
                ord_i = np.argsort(mz, kind="mergesort")
                mz, it = mz[ord_i], it[ord_i]
            add = str(r["adduct"]).strip()
            pol = 1 if add.endswith("-") else 0
            sidx = len(q_precs)
            q_mzs_list.append(mz)
            q_its_list.append(it)
            q_precs.append(float(r["precursor_mz"]))
            q_adducts.append(add)
            q_pols.append(pol)
            mol_spec_indices[qi].append(sidx)

    lens = np.asarray([len(x) for x in q_mzs_list], dtype=np.int64)
    offs = np.concatenate([[0], np.cumsum(lens)])
    return {
        "mzs": np.concatenate(q_mzs_list) if q_mzs_list else np.zeros(0, np.float64),
        "its": np.concatenate(q_its_list) if q_its_list else np.zeros(0, np.float64),
        "offs": offs,
        "precs": np.asarray(q_precs, dtype=np.float64),
        "adducts": q_adducts,
        "pols": np.asarray(q_pols, dtype=np.int8),
        "mol_spec_indices": mol_spec_indices,
    }


def load_shipped_not_generated_mask(qdf: pd.DataFrame) -> np.ndarray:
    """Identify `enveda_0_4` + `timsbench` queries where shipped Track 2 (`wide_gen_v1` + `mmp_live_gen_v1` mB)
    failed to generate any accepted answer IK14."""
    not_gen = np.zeros(len(qdf), dtype=bool)
    for ds in ("enveda_natural_products", "timsbench_plant_standards"):
        wide_p = SCORE_CACHE / f"{ds}_noref_wide_gen_v1.json"
        mmp_p = SCORE_CACHE / f"{ds}_noref_mmp_live_gen_v1.json"
        wide_mB = json.loads(wide_p.read_text(encoding="utf-8")).get("mB", {})
        mmp_mB = json.loads(mmp_p.read_text(encoding="utf-8")).get("mB", {})
        for qi, r in qdf[qdf["dataset"] == ds].iterrows():
            mid = str(r["molecule_id"])
            acc = set(str(r["accepted_keys_csv"]).split(",")) if r["accepted_keys_csv"] else {str(r["primary_key"])}
            gen_keys = {str(c["key"]) for c in wide_mB.get(mid, [])} | {str(c["key"]) for c in mmp_mB.get(mid, [])}
            if not (gen_keys & acc):
                not_gen[int(qi)] = True
    return not_gen


# ---------------------------------------------------------------------------
# Retrieval Helper: Exact-ΔF + Mass-Window Evaluation for One Store
# ---------------------------------------------------------------------------

def _rank_top_k_with_exclusions(
    scores: np.ndarray,
    cand_indices: np.ndarray,
    store_keys: np.ndarray,
    store_smiles: np.ndarray,
    truth_keys: set[str],
    truth_smiles: str,
    regime: str,
    max_k: int,
    fp_cache: dict[str, Any],
) -> list[int]:
    """Return up to `max_k` store row indices sorted descending by `scores`, strictly excluding
    `truth_keys` (Tier 3A) or all parents with Morgan-2048 Tanimoto >= 0.72 (Tier 3B via
    `boardsim_ac_data.compute_congener_exclusions`)."""
    if len(cand_indices) == 0:
        return []
    # Sort descending (stable)
    order = np.argsort(-scores, kind="mergesort")
    if regime == "tier3a":
        out: list[int] = []
        seen_k: set[str] = set()
        for pos in order:
            idx = int(cand_indices[pos])
            k = str(store_keys[idx])
            if k in truth_keys or k in seen_k:
                continue
            seen_k.add(k)
            out.append(idx)
            if len(out) >= max_k:
                break
        return out

    # Tier 3B: check top chunks incrementally with exact compute_congener_exclusions
    out = []
    seen_k = set()
    cursor = 0
    chunk_sz = max(100, max_k * 2)
    while len(out) < max_k and cursor < len(order):
        end = min(cursor + chunk_sz, len(order))
        sub_pos = order[cursor:end]
        cursor = end
        k2s = {}
        sub_idxs = []
        for pos in sub_pos:
            idx = int(cand_indices[pos])
            k = str(store_keys[idx])
            if k in truth_keys or k in seen_k:
                continue
            k2s[k] = str(store_smiles[idx])
            sub_idxs.append((idx, k))
        if not k2s:
            continue
        excl = compute_congener_exclusions(
            truth_keys,
            truth_smiles,
            k2s,
            regime="tier3b",
            tau_cluster=TAU_CLUSTER_3B,
            fp_cache=fp_cache,
        )
        for idx, k in sub_idxs:
            if k in excl or k in seen_k:
                continue
            seen_k.add(k)
            out.append(idx)
            if len(out) >= max_k:
                break
    return out


def compute_parent_tanimotos(
    truth_smiles: str,
    parent_smiles_list: list[str],
    fp_cache: dict[str, Any],
) -> list[float]:
    t_fp = fp_cache.get(truth_smiles)
    if t_fp is None:
        t_fp = morgan2048_fp(truth_smiles)
        fp_cache[truth_smiles] = t_fp
    if t_fp is None or not parent_smiles_list:
        return [0.0] * len(parent_smiles_list)
    pfps = []
    valid_pos = []
    for i, smi in enumerate(parent_smiles_list):
        fp = fp_cache.get(smi)
        if fp is None and smi not in fp_cache:
            fp = morgan2048_fp(smi)
            fp_cache[smi] = fp
        if fp is not None:
            pfps.append(fp)
            valid_pos.append(i)
    out = [0.0] * len(parent_smiles_list)
    if pfps:
        sims = DataStructs.BulkTanimotoSimilarity(t_fp, pfps)
        for i, sim in zip(valid_pos, sims):
            out[i] = float(sim)
    return out


# ---------------------------------------------------------------------------
# Part C: Pre-filter Speed & Recall Benchmark on Stage-1 Candidate Pools
# ---------------------------------------------------------------------------

def run_prefilter_benchmark(
    qdf: pd.DataFrame,
    h1_logits: np.ndarray,
    h1_probs: np.ndarray,
) -> dict[str, Any]:
    """Compare fast bit-packed W13-C1 H1 vs `ens4` + `FLARE v2` on `enveda_0_4` + `timsbench`
    Stage-1 candidate pools (`*_noref_wide_gen_v1.json` + `*_noref_mmp_live_gen_v1.json` mB)."""
    _log("Running Part C: Stage-1 Candidate Pre-Filter Speed & Recall Benchmark...")
    results: dict[str, Any] = {}

    for ds, label in [
        ("enveda_natural_products", "enveda_0_4"),
        ("timsbench_plant_standards", "timsbench"),
    ]:
        wide_mB = json.loads((SCORE_CACHE / f"{ds}_noref_wide_gen_v1.json").read_text(encoding="utf-8")).get("mB", {})
        mmp_mB = json.loads((SCORE_CACHE / f"{ds}_noref_mmp_live_gen_v1.json").read_text(encoding="utf-8")).get("mB", {})
        s2_df = pq.read_table(SCORE_CACHE / f"{ds}_stage2_scores.parquet").to_pandas()

        # Index stage2 scores by (molecule_id, key)
        s2_map: dict[tuple[str, str], dict[str, float]] = {}
        for _, r in s2_df.iterrows():
            mk = (str(r["molecule_id"]), str(r["key"]))
            vals = [r["cos_A_ema"], r["cos_B_ema"], r["cos_sim67"], r["cos_final30B"]]
            fin = [float(v) for v in vals if pd.notna(v) and math.isfinite(float(v))]
            ens4 = float(np.mean(fin)) if fin else float("nan")
            flv2 = float(r["flare_v2"]) if pd.notna(r["flare_v2"]) and math.isfinite(float(r["flare_v2"])) else float("nan")
            s2_map[mk] = {"ens4": ens4, "flare_v2": flv2}

        sub_q = qdf[qdf["dataset"] == ds]
        # Collect unique candidate SMILES & per-query pools
        mol_pools: list[dict[str, Any]] = []
        unique_smis: dict[str, int] = {}
        for qi, r in sub_q.iterrows():
            mid = str(r["molecule_id"])
            acc = set(str(r["accepted_keys_csv"]).split(",")) if r["accepted_keys_csv"] else {str(r["primary_key"])}
            seen_k: dict[str, str] = {}
            for src in (wide_mB.get(mid, []), mmp_mB.get(mid, [])):
                for c in src:
                    k = str(c["key"])
                    smi = str(c.get("smiles", ""))
                    if k and smi and k not in seen_k:
                        seen_k[k] = smi
            if not seen_k:
                continue
            keys_l = list(seen_k.keys())
            smis_l = [seen_k[k] for k in keys_l]
            has_ans = any(k in acc for k in keys_l)
            for s in smis_l:
                if s not in unique_smis:
                    unique_smis[s] = len(unique_smis)
            mol_pools.append({
                "qi": int(qi),
                "mid": mid,
                "acc": acc,
                "keys": keys_l,
                "smis": smis_l,
                "has_ans": has_ans,
            })

        # Time RDKit FP5286 featurization of unique candidate SMILES (single-thread for clean per-cand timing)
        smi_list = [None] * len(unique_smis)
        for s, idx in unique_smis.items():
            smi_list[idx] = s
        t_feat0 = time.perf_counter()
        fp_bits = np.zeros((len(smi_list), FP_TOTAL_BITS), dtype=np.uint8)
        for i, s in enumerate(smi_list):
            fp_bits[i] = compute_fp_5286(s)
        popcnt = fp_bits.sum(axis=1, dtype=np.uint16)
        packed_u8 = np.packbits(fp_bits, axis=-1, bitorder="little")
        packed_u8 = np.concatenate([packed_u8, np.zeros((len(smi_list), 3), dtype=np.uint8)], axis=-1)
        packed_u64 = np.ascontiguousarray(packed_u8).view(np.uint64)
        bit_idx, offsets = _u64_to_csr(packed_u64, popcnt)
        t_feat = time.perf_counter() - t_feat0

        # Score all pools with H1 (timed)
        t_score0 = time.perf_counter()
        total_cands = 0
        n_mols_with_ans = 0
        methods = ["h1_bce", "h1_soft_tani", "h1_bin35", "flare_v2", "ens4", "ens4_plus_flare_v2", "h1_bce_plus_flare_v2"]
        ranks_by_method: dict[str, list[int]] = {m: [] for m in methods}

        for mp in mol_pools:
            qi = mp["qi"]
            keys_l = mp["keys"]
            c_idx = np.asarray([unique_smis[s] for s in mp["smis"]], dtype=np.int64)
            total_cands += len(c_idx)

            p_vec = h1_probs[qi]
            l_vec = h1_logits[qi]
            b35_vec = (p_vec >= 0.35).astype(np.float32)
            st, bce, b35 = _score_fp_subset_csr(
                c_idx, bit_idx, offsets, popcnt, p_vec, l_vec, b35_vec, float(p_vec.sum()), float(b35_vec.sum())
            )
            if not mp["has_ans"]:
                continue
            n_mols_with_ans += 1
            ens4_arr = np.asarray([s2_map.get((mp["mid"], k), {}).get("ens4", np.nan) for k in keys_l], dtype=np.float64)
            fl_arr = np.asarray([s2_map.get((mp["mid"], k), {}).get("flare_v2", np.nan) for k in keys_l], dtype=np.float64)

            def _z(v: np.ndarray) -> np.ndarray:
                out = np.zeros_like(v, dtype=np.float64)
                fin = np.isfinite(v)
                if fin.sum() >= 2:
                    s = float(np.std(v[fin]))
                    if s > 1e-12:
                        out[fin] = (v[fin] - float(np.mean(v[fin]))) / s
                return out

            score_map = {
                "h1_bce": bce.astype(np.float64),
                "h1_soft_tani": st.astype(np.float64),
                "h1_bin35": b35.astype(np.float64),
                "flare_v2": np.where(np.isfinite(fl_arr), fl_arr, -1e9),
                "ens4": np.where(np.isfinite(ens4_arr), ens4_arr, -1e9),
                "ens4_plus_flare_v2": 0.5 * _z(ens4_arr) + 0.5 * _z(fl_arr),
                "h1_bce_plus_flare_v2": 0.5 * _z(bce.astype(np.float64)) + 0.5 * _z(fl_arr),
            }
            for mname, sc in score_map.items():
                ord_c = np.argsort(-sc, kind="mergesort")
                best_r = len(keys_l) + 1
                for rank0, pos in enumerate(ord_c):
                    if keys_l[int(pos)] in mp["acc"]:
                        best_r = rank0 + 1
                        break
                ranks_by_method[mname].append(best_r)

        t_score = time.perf_counter() - t_score0

        m_summary: dict[str, Any] = {}
        for mname in methods:
            rs = np.asarray(ranks_by_method[mname], dtype=np.int64)
            if len(rs) == 0:
                m_summary[mname] = {}
                continue
            m_summary[mname] = {
                "n_ans_mols": int(len(rs)),
                "mrr": round(float(np.mean(1.0 / rs)), 4),
                "median_rank": float(np.median(rs)),
                "recall_at_5": round(float((rs <= 5).mean()), 4),
                "recall_at_10": round(float((rs <= 10).mean()), 4),
                "recall_at_20": round(float((rs <= 20).mean()), 4),
                "recall_at_40": round(float((rs <= 40).mean()), 4),
                "recall_at_50": round(float((rs <= 50).mean()), 4),
            }

        results[label] = {
            "n_mols_with_pool": len(mol_pools),
            "n_mols_with_answer_in_pool": n_mols_with_ans,
            "total_candidates": int(total_cands),
            "unique_candidate_smiles": int(len(smi_list)),
            "mean_pool_size": round(total_cands / max(len(mol_pools), 1), 1),
            "fp_featurize_total_sec": round(t_feat, 3),
            "fp_featurize_ms_per_unique_cand": round(1000.0 * t_feat / max(len(smi_list), 1), 3),
            "h1_score_total_sec": round(t_score, 4),
            "h1_score_ms_per_mol": round(1000.0 * t_score / max(len(mol_pools), 1), 3),
            "h1_score_us_per_cand": round(1e6 * t_score / max(total_cands, 1), 2),
            "methods": m_summary,
        }
        _log(
            f"  [Pre-filter {label}] pools={len(mol_pools)} (ans_in_pool={n_mols_with_ans}, total_cands={total_cands}), "
            f"H1 score={1000.0*t_score/max(len(mol_pools),1):.2f} ms/mol ({1e6*t_score/max(total_cands,1):.1f} us/cand) | "
            f"R@20: h1_bce={m_summary['h1_bce'].get('recall_at_20')}, "
            f"flare_v2={m_summary['flare_v2'].get('recall_at_20')}, "
            f"ens4={m_summary['ens4'].get('recall_at_20')}, "
            f"ens4+fl={m_summary['ens4_plus_flare_v2'].get('recall_at_20')}, "
            f"h1+fl={m_summary['h1_bce_plus_flare_v2'].get('recall_at_20')}"
        )

    return results


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    qdf = pq.read_table(WORK_DIR / "queries_meta.parquet").to_pandas()
    assert_no_casmi(qdf["dataset"].unique().tolist())
    final_t1 = load_final_slice_t1_keys()
    all_q_keys = set(qdf["primary_key"].astype(str))
    for ks in qdf["accepted_keys_csv"].dropna():
        if ks:
            all_q_keys.update(str(ks).split(","))
    assert len(all_q_keys & final_t1) == 0, "final_slice_t1.txt overlap!"

    qh1 = np.load(WORK_DIR / "queries_h1.npz")
    h1_logits = qh1["h1_logits"].astype(np.float32)
    h1_probs = qh1["h1_probs"].astype(np.float32)
    h1_sanity = json.loads((WORK_DIR / "h1_sanity.json").read_text(encoding="utf-8"))

    n_q = len(qdf)
    q_masses = qdf["exact_mass"].to_numpy(dtype=np.float64)
    q_formulas = qdf["formula"].astype(str).tolist()
    q_counts = [formula_str_to_counts(f) for f in q_formulas]
    q_fkeys = [counts_to_fkey(c) for c in q_counts]
    q_smiles = qdf["primary_smiles"].astype(str).tolist()
    q_strata = qdf["stratum_source"].astype(str).tolist()
    q_acc_sets: list[set[str]] = []
    for _, r in qdf.iterrows():
        s = set(str(r["accepted_keys_csv"]).split(",")) if r["accepted_keys_csv"] else set()
        s.add(str(r["primary_key"]))
        q_acc_sets.append(s)

    not_gen_mask = load_shipped_not_generated_mask(qdf)
    _log(
        f"Loaded {n_q} queries. Shipped Track-2 not_generated misses: "
        f"enveda_0_4={int((not_gen_mask & (qdf['stratum_source']=='enveda_0_4')).sum())}/168, "
        f"timsbench={int((not_gen_mask & (qdf['stratum_source']=='timsbench')).sum())}/17"
    )

    # Load Part C Pre-filter benchmark first (fast, ~3s)
    prefilter_res = run_prefilter_benchmark(qdf, h1_logits, h1_probs)

    # Load reaction & MMP deltas
    mmp_lib = MEG.MMPLibrary.from_json(MMP_LIB_PATH)
    rxn_deltas = {rxn.delta for rxn in VNG.CURATED_REACTIONS}
    mmp_deltas = set(mmp_lib.nonzero_deltas)
    all_1step_deltas = rxn_deltas | mmp_deltas
    # Filter to |dM| <= 180 Da
    elem_masses = np.asarray(rules.MASSES, dtype=np.float64)
    valid_1step_deltas = [
        d for d in sorted(all_1step_deltas) if abs(float(np.dot(np.asarray(d, dtype=np.float64), elem_masses))) <= MASS_WINDOW_DA
    ]
    _log(f"1-step exact deltas (|dM|<={MASS_WINDOW_DA} Da): vnp={len(rxn_deltas)}, mmp={len(mmp_deltas)}, union={len(valid_1step_deltas)}")

    # Precompute target parent formula_keys for each query (for exact-ΔF 1-step)
    q_1step_pfkeys: list[set[int]] = []
    for qi in range(n_q):
        tc = q_counts[qi]
        s_fk: set[int] = set()
        for d in valid_1step_deltas:
            pfk = VNG.parent_formula_key(tc, d)
            if pfk is not None:
                s_fk.add(pfk)
        q_1step_pfkeys.append(s_fk)

    # Load query spectra for MS2 baselines
    q_spec = load_query_spectra_flat(qdf)

    # -----------------------------------------------------------------------
    # Load Store (a): Non-e180 Reference Parent FP5286 + Measured Reference MS2
    # -----------------------------------------------------------------------
    _log("Loading Store (a): Non-e180 Reference Parent store...")
    ref_npz = np.load(WORK_DIR / "ref_parents_fp5286.npz", allow_pickle=True)
    ref_packed = ref_npz["packed_u64"]
    ref_popcnt = ref_npz["popcnt"]
    ref_masses = ref_npz["exact_mass"].astype(np.float64)
    ref_fkeys = ref_npz["formula_keys"].astype(np.uint64)
    ref_key_idx = ref_npz["ref_key_idx"].astype(np.int32)
    ref_keys = ref_npz["keys"].astype(str)
    ref_smiles = ref_npz["smiles"].astype(str)
    ref_bit_idx, ref_offsets = _u64_to_csr(ref_packed, ref_popcnt)
    # Build fkey -> row indices lookup for ref store
    ref_fk_map: dict[int, np.ndarray] = {}
    if len(ref_fkeys):
        ord_fk = np.argsort(ref_fkeys, kind="mergesort")
        s_fk = ref_fkeys[ord_fk]
        first = np.r_[True, s_fk[1:] != s_fk[:-1]]
        u_fk = s_fk[first]
        st_fk = np.r_[np.flatnonzero(first), len(s_fk)]
        for ui in range(len(u_fk)):
            ref_fk_map[int(u_fk[ui])] = ord_fk[st_fk[ui] : st_fk[ui + 1]]

    ref_ms2 = Reference(INPUTS / "isomer_rank" / "reference")
    # Build per-ref_key_idx list of (ref_spec_idx, adduct_str)
    ref_adducts_all = [str(a) for a in ref_ms2.spectrum_adduct]
    ref_spec_by_kidx: dict[int, list[tuple[int, str]]] = defaultdict(list)
    used_kidx = set(int(x) for x in ref_key_idx)
    for rsi in range(len(ref_ms2.spectrum_key)):
        ki = int(ref_ms2.spectrum_key[rsi])
        if ki in used_kidx:
            ref_spec_by_kidx[ki].append((rsi, ref_adducts_all[rsi]))

    _log(f"Store (a) ready: {len(ref_keys):,} non-e180 parents, CSR nnz={len(ref_bit_idx):,}")

    # Evaluate Store (a) under BOTH exact-ΔF 1-step (head-to-head with MS2 modcos) AND mass-window |dM|<=180
    fp_cache_2048: dict[str, Any] = {}
    store_a_retrieved: dict[str, dict[str, dict[int, list[int]]]] = {
        # mode -> method -> qi -> list[row_idx]
        "exact_df_tier3a": {m: {} for m in ("ms2_modcos", "h1_soft_tani", "h1_bce", "h1_bin35", "hybrid_ms2_h1bce")},
        "exact_df_tier3b": {m: {} for m in ("ms2_modcos", "h1_soft_tani", "h1_bce", "h1_bin35", "hybrid_ms2_h1bce")},
        "mass180_tier3a": {m: {} for m in ("h1_soft_tani", "h1_bce", "h1_bin35")},
        "mass180_tier3b": {m: {} for m in ("h1_soft_tani", "h1_bce", "h1_bin35")},
    }

    t_sa = time.time()
    t_h1_mass_a = 0.0
    for qi in range(n_q):
        p_vec = h1_probs[qi]
        l_vec = h1_logits[qi]
        b35_vec = (p_vec >= 0.35).astype(np.float32)
        sp_sum = float(p_vec.sum())
        sb_sum = float(b35_vec.sum())

        # 1. Exact-ΔF 1-step candidates in Store (a)
        df_chunks = [ref_fk_map[fk] for fk in q_1step_pfkeys[qi] if fk in ref_fk_map]
        if df_chunks:
            cand_df = np.concatenate(df_chunks)
            # Filter |dM| <= 180 Da
            cand_df = cand_df[np.abs(ref_masses[cand_df] - q_masses[qi]) <= MASS_WINDOW_DA]
        else:
            cand_df = np.zeros(0, dtype=np.int64)

        if len(cand_df) > 0:
            st_df, bce_df, b35_df = _score_fp_subset_csr(
                cand_df, ref_bit_idx, ref_offsets, ref_popcnt, p_vec, l_vec, b35_vec, sp_sum, sb_sum
            )
            # Compute MS2 modcos on exact same cand_df
            q_sidxs = q_spec["mol_spec_indices"][qi]
            pair_c: list[int] = []
            pair_qs: list[int] = []
            pair_rs: list[int] = []
            for ci, r_row in enumerate(cand_df):
                ki = int(ref_key_idx[r_row])
                r_specs = ref_spec_by_kidx.get(ki)
                if not r_specs:
                    continue
                for qsi in q_sidxs:
                    compat = COMPATIBLE_ADDUCTS.get(q_spec["adducts"][qsi])
                    for rsi, r_add in r_specs:
                        if compat is not None and r_add not in compat:
                            continue
                        pair_c.append(ci)
                        pair_qs.append(qsi)
                        pair_rs.append(rsi)
            mc_df = np.zeros(len(cand_df), dtype=np.float64)
            if pair_c:
                p_scores, _ = _score_ref_modcos_pairs(
                    q_spec["mzs"], q_spec["its"], q_spec["offs"], q_spec["precs"],
                    np.asarray(pair_qs, dtype=np.int64), np.asarray(pair_rs, dtype=np.int64),
                    ref_ms2.peak_mz, ref_ms2.peak_intensity, ref_ms2.spectrum_peak_starts, ref_ms2.spectrum_precursor_mz,
                    TOL_DA, BELOW_PRECURSOR, 2,
                )
                np.maximum.at(mc_df, np.asarray(pair_c, dtype=np.int64), p_scores)

            # Hybrid z-score (ms2_modcos + h1_bce)
            def _z1(x: np.ndarray) -> np.ndarray:
                x = np.asarray(x, dtype=np.float64)
                sd = float(np.std(x))
                return (x - float(np.mean(x))) / sd if sd > 1e-12 else np.zeros_like(x)

            hyb_df = 0.5 * _z1(mc_df) + 0.5 * _z1(bce_df)
            sc_map = {
                "ms2_modcos": mc_df,
                "h1_soft_tani": st_df,
                "h1_bce": bce_df,
                "h1_bin35": b35_df,
                "hybrid_ms2_h1bce": hyb_df,
            }
            for reg, mode_k in (("tier3a", "exact_df_tier3a"), ("tier3b", "exact_df_tier3b")):
                for mname, sc in sc_map.items():
                    store_a_retrieved[mode_k][mname][qi] = _rank_top_k_with_exclusions(
                        sc, cand_df, ref_keys, ref_smiles, q_acc_sets[qi], q_smiles[qi], reg, 50, fp_cache_2048
                    )
        else:
            for mode_k in ("exact_df_tier3a", "exact_df_tier3b"):
                for mname in store_a_retrieved[mode_k]:
                    store_a_retrieved[mode_k][mname][qi] = []

        # 2. Unconstrained mass-window |dM| <= 180 Da in Store (a)
        t_m0 = time.perf_counter()
        cand_m = np.flatnonzero(np.abs(ref_masses - q_masses[qi]) <= MASS_WINDOW_DA)
        st_m, bce_m, b35_m = _score_fp_subset_csr(
            cand_m, ref_bit_idx, ref_offsets, ref_popcnt, p_vec, l_vec, b35_vec, sp_sum, sb_sum
        )
        t_h1_mass_a += time.perf_counter() - t_m0
        for reg, mode_k in (("tier3a", "mass180_tier3a"), ("tier3b", "mass180_tier3b")):
            for mname, sc in (("h1_soft_tani", st_m), ("h1_bce", bce_m), ("h1_bin35", b35_m)):
                store_a_retrieved[mode_k][mname][qi] = _rank_top_k_with_exclusions(
                    sc, cand_m, ref_keys, ref_smiles, q_acc_sets[qi], q_smiles[qi], reg, 50, fp_cache_2048
                )

    _log(
        f"Store (a) retrieval complete in {time.time() - t_sa:.1f}s "
        f"(unconstrained mass-window H1 scan: {1000.0*t_h1_mass_a/n_q:.1f} ms/query)"
    )

    # Free ref_ms2 memory before loading COCONUT GLACIER spectra
    del ref_ms2, ref_spec_by_kidx

    # -----------------------------------------------------------------------
    # Load Store (b): Unmeasured COCONUT 2.0 (419.5k unique IK14s) + #59 GLACIER MS2
    # -----------------------------------------------------------------------
    _log("Loading Store (b): Unmeasured COCONUT 2.0 FP5286 + #59 GLACIER spectra...")
    coco_npz = np.load(WORK_DIR / "coconut_parents_fp5286.npz", allow_pickle=True)
    coco_packed = coco_npz["packed_u64"]
    coco_popcnt = coco_npz["popcnt"]
    coco_masses = coco_npz["exact_mass"].astype(np.float64)
    coco_fkeys = coco_npz["formula_keys"].astype(np.uint64)
    coco_keys = coco_npz["keys"].astype(str)
    coco_smiles = coco_npz["smiles"].astype(str)
    coco_bit_idx, coco_offsets = _u64_to_csr(coco_packed, coco_popcnt)
    del coco_packed

    # Build fkey -> row indices lookup for COCONUT store
    coco_fk_map: dict[int, np.ndarray] = {}
    ord_fk = np.argsort(coco_fkeys, kind="mergesort")
    s_fk = coco_fkeys[ord_fk]
    first = np.r_[True, s_fk[1:] != s_fk[:-1]]
    u_fk = s_fk[first]
    st_fk = np.r_[np.flatnonzero(first), len(s_fk)]
    for ui in range(len(u_fk)):
        coco_fk_map[int(u_fk[ui])] = ord_fk[st_fk[ui] : st_fk[ui + 1]]

    _log("Loading #59 GLACIER MS2 spectra from coconut_glacier_parents.parquet...")
    ppi = PPI.PredictedParentIndex(COCONUT_PATH)
    _log(f"Loaded PredictedParentIndex: {ppi.n_entries:,} rows ({ppi.n_unique_ik14:,} unique IK14s) in {ppi.seconds_to_build}s")

    # Map (ik14, pol) -> list[ppi_row] for fast lookup
    ppi_by_ik_pol: dict[tuple[str, int], list[int]] = defaultdict(list)
    for ri in range(ppi.n_entries):
        ppi_by_ik_pol[(ppi.ik14s[ri], int(ppi.polarity[ri]))].append(ri)

    store_b_retrieved: dict[str, dict[str, dict[int, list[int]]]] = {
        "exact_df_tier3a": {m: {} for m in ("p59_hybrid60mp", "h1_soft_tani", "h1_bce", "h1_bin35", "hybrid_p59_h1bce")},
        "exact_df_tier3b": {m: {} for m in ("p59_hybrid60mp", "h1_soft_tani", "h1_bce", "h1_bin35", "hybrid_p59_h1bce")},
        "mass180_tier3a": {m: {} for m in ("h1_soft_tani", "h1_bce", "h1_bin35")},
        "mass180_tier3b": {m: {} for m in ("h1_soft_tani", "h1_bce", "h1_bin35")},
    }

    t_sb = time.time()
    t_h1_mass_b = 0.0
    for qi in range(n_q):
        p_vec = h1_probs[qi]
        l_vec = h1_logits[qi]
        b35_vec = (p_vec >= 0.35).astype(np.float32)
        sp_sum = float(p_vec.sum())
        sb_sum = float(b35_vec.sum())

        # 1. Exact-ΔF 1-step candidates in Store (b)
        df_chunks = [coco_fk_map[fk] for fk in q_1step_pfkeys[qi] if fk in coco_fk_map]
        if df_chunks:
            cand_df = np.concatenate(df_chunks)
            cand_df = cand_df[np.abs(coco_masses[cand_df] - q_masses[qi]) <= MASS_WINDOW_DA]
        else:
            cand_df = np.zeros(0, dtype=np.int64)

        if len(cand_df) > 0:
            st_df, bce_df, b35_df = _score_fp_subset_csr(
                cand_df, coco_bit_idx, coco_offsets, coco_popcnt, p_vec, l_vec, b35_vec, sp_sum, sb_sum
            )
            # Compute #59 hybrid_60_mp on exact same cand_df
            q_sidxs = q_spec["mol_spec_indices"][qi]
            pair_c = []
            pair_qs = []
            pair_ps = []
            for ci, c_row in enumerate(cand_df):
                ik = str(coco_keys[c_row])
                for qsi in q_sidxs:
                    pol = int(q_spec["pols"][qsi])
                    prows = ppi_by_ik_pol.get((ik, pol))
                    if not prows:
                        continue
                    for pri in prows:
                        pair_c.append(ci)
                        pair_qs.append(qsi)
                        pair_ps.append(pri)
            p59_df = np.zeros(len(cand_df), dtype=np.float64)
            if pair_c:
                p_scores, _ = _score_coco_hybrid60_pairs(
                    q_spec["mzs"], q_spec["its"], q_spec["offs"], q_spec["precs"],
                    np.asarray(pair_qs, dtype=np.int64), np.asarray(pair_ps, dtype=np.int64),
                    ppi.mz_flat, ppi.it_flat, ppi.spec_starts, ppi.spec_ends, ppi.precursor_mz,
                    TOL_DA, BELOW_PRECURSOR, 4,
                )
                np.maximum.at(p59_df, np.asarray(pair_c, dtype=np.int64), p_scores)

            def _z1(x: np.ndarray) -> np.ndarray:
                x = np.asarray(x, dtype=np.float64)
                sd = float(np.std(x))
                return (x - float(np.mean(x))) / sd if sd > 1e-12 else np.zeros_like(x)

            hyb_df = 0.5 * _z1(p59_df) + 0.5 * _z1(bce_df)
            sc_map = {
                "p59_hybrid60mp": p59_df,
                "h1_soft_tani": st_df,
                "h1_bce": bce_df,
                "h1_bin35": b35_df,
                "hybrid_p59_h1bce": hyb_df,
            }
            for reg, mode_k in (("tier3a", "exact_df_tier3a"), ("tier3b", "exact_df_tier3b")):
                for mname, sc in sc_map.items():
                    store_b_retrieved[mode_k][mname][qi] = _rank_top_k_with_exclusions(
                        sc, cand_df, coco_keys, coco_smiles, q_acc_sets[qi], q_smiles[qi], reg, 50, fp_cache_2048
                    )
        else:
            for mode_k in ("exact_df_tier3a", "exact_df_tier3b"):
                for mname in store_b_retrieved[mode_k]:
                    store_b_retrieved[mode_k][mname][qi] = []

        # 2. Unconstrained mass-window |dM| <= 180 Da across ALL 419.5k COCONUT parents
        t_m0 = time.perf_counter()
        cand_m = np.flatnonzero(np.abs(coco_masses - q_masses[qi]) <= MASS_WINDOW_DA)
        st_m, bce_m, b35_m = _score_fp_subset_csr(
            cand_m, coco_bit_idx, coco_offsets, coco_popcnt, p_vec, l_vec, b35_vec, sp_sum, sb_sum
        )
        t_h1_mass_b += time.perf_counter() - t_m0
        for reg, mode_k in (("tier3a", "mass180_tier3a"), ("tier3b", "mass180_tier3b")):
            for mname, sc in (("h1_soft_tani", st_m), ("h1_bce", bce_m), ("h1_bin35", b35_m)):
                store_b_retrieved[mode_k][mname][qi] = _rank_top_k_with_exclusions(
                    sc, cand_m, coco_keys, coco_smiles, q_acc_sets[qi], q_smiles[qi], reg, 50, fp_cache_2048
                )

    _log(
        f"Store (b) retrieval complete in {time.time() - t_sb:.1f}s "
        f"(unconstrained 419k mass-window H1 scan: {1000.0*t_h1_mass_b/n_q:.1f} ms/query)"
    )
    del ppi, ppi_by_ik_pol

    # -----------------------------------------------------------------------
    # Parallel Exact Stage-1 IK14 Generation Verification (vnp_1step + mmp_edit + Tier3B vnp_2step)
    # -----------------------------------------------------------------------
    _log("Collecting unique (query, parent) pairs for exact Stage-1 IK14 generation verification...")
    q_acc_sigs: list[str] = [",".join(sorted(s)) for s in q_acc_sets]
    unique_gen_tasks: dict[
        tuple[str, int, str, bool],
        tuple[str, str, int, str, tuple[int, ...], list[str], bool],
    ] = {}

    def _collect_tasks(retrieved: dict, store_keys: np.ndarray, store_smiles: np.ndarray, store_fkeys: np.ndarray) -> None:
        for mode_k, by_m in retrieved.items():
            is_3b = "tier3b" in mode_k
            for mname, by_q in by_m.items():
                for qi, idxs in by_q.items():
                    tfk = q_fkeys[qi]
                    tc = q_counts[qi]
                    acc_l = sorted(q_acc_sets[qi])
                    acc_sig = q_acc_sigs[qi]
                    # Verify top-50 for 1-step, and top-20 for 2-step in Tier 3B
                    for rank0, r_idx in enumerate(idxs[:50]):
                        pk = str(store_keys[r_idx])
                        do_2 = is_3b and (rank0 < 20)
                        tkey = (pk, tfk, acc_sig, do_2)
                        if tkey in unique_gen_tasks:
                            continue
                        # If already scheduled with do_2=True, skip do_2=False
                        if (not do_2) and ((pk, tfk, acc_sig, True) in unique_gen_tasks):
                            continue
                        pc = fkey_to_counts(int(store_fkeys[r_idx]))
                        delta = tuple(int(x) for x in (tc - pc))
                        unique_gen_tasks[tkey] = (pk, str(store_smiles[r_idx]), tfk, acc_sig, delta, acc_l, do_2)

    _collect_tasks(store_a_retrieved, ref_keys, ref_smiles, ref_fkeys)
    _collect_tasks(store_b_retrieved, coco_keys, coco_smiles, coco_fkeys)

    # Deduplicate: if both (pk, tfk, acc_sig, False) and (..., True) exist, keep only True
    dedup_tasks: dict[
        tuple[str, int, str],
        tuple[str, str, int, str, tuple[int, ...], list[str], bool],
    ] = {}
    for (pk, tfk, acc_sig, do_2), val in unique_gen_tasks.items():
        cur = dedup_tasks.get((pk, tfk, acc_sig))
        if cur is None or (do_2 and not cur[6]):
            dedup_tasks[(pk, tfk, acc_sig)] = val

    task_list = list(dedup_tasks.values())
    n_2step = sum(1 for t in task_list if t[6])
    _log(f"Running exact Stage-1 generation on {len(task_list):,} unique (parent, target, acc_keys) tuples ({n_2step:,} with Tier-3B 2-step) across {N_WORKERS} workers...")

    t_gen = time.time()
    chunk_sz = max(200, (len(task_list) + N_WORKERS * 4 - 1) // (N_WORKERS * 4))
    chunks = [task_list[i : i + chunk_sz] for i in range(0, len(task_list), chunk_sz)]
    ctx = get_context("spawn")
    gen_cache: dict[tuple[str, int, str], tuple[bool, bool, bool]] = {}
    with ProcessPoolExecutor(
        max_workers=N_WORKERS,
        mp_context=ctx,
        initializer=_init_gen_worker,
        initargs=(str(MMP_LIB_PATH),),
    ) as ex:
        for res_chunk in ex.map(_eval_parent_gen_batch, chunks):
            for pk, tfk, acc_sig, h1, hm, h2 in res_chunk:
                gen_cache[(pk, tfk, acc_sig)] = (h1, hm, h2)
    _log(f"Stage-1 generation verification finished in {time.time() - t_gen:.1f}s")

    # -----------------------------------------------------------------------
    # Aggregate Metrics by Store, Mode, Method, and Query Subset
    # -----------------------------------------------------------------------
    subsets: dict[str, np.ndarray] = {
        "enveda_0_4": np.asarray([s == "enveda_0_4" for s in q_strata], dtype=bool),
        "timsbench": np.asarray([s == "timsbench" for s in q_strata], dtype=bool),
        "enveda_plus_timsbench": np.asarray([s in ("enveda_0_4", "timsbench") for s in q_strata], dtype=bool),
        "enveda_tb_not_generated": not_gen_mask,
        "gnps_timstof_np_200": np.asarray([s in ("gnps_timstof_coconut", "gnps_timstof_np_analog") for s in q_strata], dtype=bool),
        "all_385": np.ones(n_q, dtype=bool),
    }

    def _summarize_store(
        retrieved: dict[str, dict[str, dict[int, list[int]]]],
        store_keys: np.ndarray,
        store_smiles: np.ndarray,
        baseline_method: str | None,
    ) -> dict[str, Any]:
        out_store: dict[str, Any] = {}
        for mode_k, by_m in retrieved.items():
            is_3b = "tier3b" in mode_k
            out_mode: dict[str, Any] = {}
            # Precompute per-query stats for each method
            per_m_stats: dict[str, dict[int, dict[str, Any]]] = {}
            for mname, by_q in by_m.items():
                per_m_stats[mname] = {}
                for qi in range(n_q):
                    idxs = by_q.get(qi, [])
                    psmis = [str(store_smiles[i]) for i in idxs[:50]]
                    pkeys = [str(store_keys[i]) for i in idxs[:50]]
                    tanis = compute_parent_tanimotos(q_smiles[qi], psmis, fp_cache_2048)
                    tfk = q_fkeys[qi]
                    acc_sig = q_acc_sigs[qi]

                    def _hits_in(k_lim: int) -> tuple[bool, bool, bool, bool]:
                        v1 = m1 = v2 = False
                        for pk in pkeys[:k_lim]:
                            h1, hm, h2 = gen_cache.get((pk, tfk, acc_sig), (False, False, False))
                            v1 = v1 or h1
                            m1 = m1 or hm
                            if is_3b:
                                v2 = v2 or h2
                        any_h = v1 or m1 or (v2 if is_3b else False)
                        return v1, m1, v2, any_h

                    v1_20, m1_20, v2_20, any_20 = _hits_in(20)
                    v1_50, m1_50, v2_50, any_50 = _hits_in(50)
                    per_m_stats[mname][qi] = {
                        "best_tani_20": max(tanis[:20]) if tanis[:20] else 0.0,
                        "mean_tani_20": float(np.mean(tanis[:20])) if tanis[:20] else 0.0,
                        "best_tani_50": max(tanis[:50]) if tanis[:50] else 0.0,
                        "vnp1_20": v1_20,
                        "mmp_20": m1_20,
                        "vnp2_20": v2_20,
                        "any_20": any_20,
                        "vnp1_50": v1_50,
                        "mmp_50": m1_50,
                        "vnp2_50": v2_50,
                        "any_50": any_50,
                    }

            for sub_name, mask in subsets.items():
                q_idxs = np.flatnonzero(mask).tolist()
                n_sub = len(q_idxs)
                out_sub: dict[str, Any] = {"n": n_sub}
                for mname in by_m:
                    st_list = [per_m_stats[mname][qi] for qi in q_idxs]
                    row: dict[str, Any] = {
                        "best_tani_top20_mean": round(float(np.mean([x["best_tani_20"] for x in st_list])), 4),
                        "best_tani_top20_median": round(float(np.median([x["best_tani_20"] for x in st_list])), 4),
                        "mean_tani_top20": round(float(np.mean([x["mean_tani_20"] for x in st_list])), 4),
                        "best_tani_top50_mean": round(float(np.mean([x["best_tani_50"] for x in st_list])), 4),
                        "vnp1_hits_top20": int(sum(x["vnp1_20"] for x in st_list)),
                        "mmp_hits_top20": int(sum(x["mmp_20"] for x in st_list)),
                        "any_hits_top20": int(sum(x["any_20"] for x in st_list)),
                        "any_rate_top20": round(float(sum(x["any_20"] for x in st_list)) / max(n_sub, 1), 4),
                        "vnp1_hits_top50": int(sum(x["vnp1_50"] for x in st_list)),
                        "mmp_hits_top50": int(sum(x["mmp_50"] for x in st_list)),
                        "any_hits_top50": int(sum(x["any_50"] for x in st_list)),
                        "any_rate_top50": round(float(sum(x["any_50"] for x in st_list)) / max(n_sub, 1), 4),
                    }
                    if is_3b:
                        row["vnp2_hits_top20"] = int(sum(x["vnp2_20"] for x in st_list))
                    if baseline_method and baseline_method in per_m_stats and mname != baseline_method:
                        b_list = [per_m_stats[baseline_method][qi] for qi in q_idxs]
                        row["net_new_rescues_top20_vs_base"] = int(
                            sum(1 for x, b in zip(st_list, b_list) if x["any_20"] and not b["any_20"])
                        )
                        row["lost_vs_base_top20"] = int(
                            sum(1 for x, b in zip(st_list, b_list) if (not x["any_20"]) and b["any_20"])
                        )
                        row["union_hits_top20_with_base"] = int(
                            sum(1 for x, b in zip(st_list, b_list) if x["any_20"] or b["any_20"])
                        )
                        row["net_new_rescues_top50_vs_base"] = int(
                            sum(1 for x, b in zip(st_list, b_list) if x["any_50"] and not b["any_50"])
                        )
                        row["union_hits_top50_with_base"] = int(
                            sum(1 for x, b in zip(st_list, b_list) if x["any_50"] or b["any_50"])
                        )
                    out_sub[mname] = row
                out_mode[sub_name] = out_sub
            out_store[mode_k] = out_mode
        return out_store

    _log("Aggregating structural Tanimoto & Stage-1 rescue metrics...")
    summary_a = _summarize_store(store_a_retrieved, ref_keys, ref_smiles, baseline_method="ms2_modcos")
    summary_b = _summarize_store(store_b_retrieved, coco_keys, coco_smiles, baseline_method="p59_hybrid60mp")

    # Also compute Cross-Store Union rescues on enveda_tb_not_generated (Tier 3A)
    ng_idxs = np.flatnonzero(not_gen_mask).tolist()
    cross_store_ng = {}
    for k_lim, k_tag in ((20, "top20"), (50, "top50")):
        ms2_any = set()
        h1_any = set()
        hyb_any = set()
        for qi in ng_idxs:
            tfk = q_fkeys[qi]
            acc_sig = q_acc_sigs[qi]
            for pk in [str(ref_keys[i]) for i in store_a_retrieved["exact_df_tier3a"]["ms2_modcos"][qi][:k_lim]]:
                h1, hm, _ = gen_cache.get((pk, tfk, acc_sig), (False, False, False))
                if h1 or hm:
                    ms2_any.add(qi)
            for pk in [str(coco_keys[i]) for i in store_b_retrieved["exact_df_tier3a"]["p59_hybrid60mp"][qi][:k_lim]]:
                h1, hm, _ = gen_cache.get((pk, tfk, acc_sig), (False, False, False))
                if h1 or hm:
                    ms2_any.add(qi)
            for pk in [str(ref_keys[i]) for i in store_a_retrieved["exact_df_tier3a"]["h1_bce"][qi][:k_lim]]:
                h1, hm, _ = gen_cache.get((pk, tfk, acc_sig), (False, False, False))
                if h1 or hm:
                    h1_any.add(qi)
            for pk in [str(coco_keys[i]) for i in store_b_retrieved["exact_df_tier3a"]["h1_bce"][qi][:k_lim]]:
                h1, hm, _ = gen_cache.get((pk, tfk, acc_sig), (False, False, False))
                if h1 or hm:
                    h1_any.add(qi)
            for pk in [str(ref_keys[i]) for i in store_a_retrieved["exact_df_tier3a"]["hybrid_ms2_h1bce"][qi][:k_lim]]:
                h1, hm, _ = gen_cache.get((pk, tfk, acc_sig), (False, False, False))
                if h1 or hm:
                    hyb_any.add(qi)
            for pk in [str(coco_keys[i]) for i in store_b_retrieved["exact_df_tier3a"]["hybrid_p59_h1bce"][qi][:k_lim]]:
                h1, hm, _ = gen_cache.get((pk, tfk, acc_sig), (False, False, False))
                if h1 or hm:
                    hyb_any.add(qi)
        cross_store_ng[k_tag] = {
            "n_not_generated": len(ng_idxs),
            "ms2_plus_p59_hits": len(ms2_any),
            "h1_bce_hits": len(h1_any),
            "h1_bce_net_new_vs_ms2_p59": len(h1_any - ms2_any),
            "hybrid_hits": len(hyb_any),
            "union_ms2_p59_and_h1": len(ms2_any | h1_any),
        }

    final_results = {
        "schema_version": "probe_w13c1_fp_reach/v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "invariants": {
            "compute_cu": 0.0,
            "casmi_files_read": 0,
            "final_slice_t1_overlap": 0,
            "mass_window_da": MASS_WINDOW_DA,
            "tier3b_tau_cluster": TAU_CLUSTER_3B,
            "n_queries_total": n_q,
            "n_ref_non_e180_parents": int(len(ref_keys)),
            "n_coconut_parents": int(len(coco_keys)),
        },
        "timing": {
            "h1_mass180_scan_ref_ms_per_query": round(1000.0 * t_h1_mass_a / n_q, 2),
            "h1_mass180_scan_coconut419k_ms_per_query": round(1000.0 * t_h1_mass_b / n_q, 2),
            "total_step2_seconds": round(time.time() - t0, 1),
        },
        "h1_prediction_sanity": h1_sanity,
        "store_a_ref_non_e180": summary_a,
        "store_b_coconut_419k": summary_b,
        "cross_store_enveda_tb_not_generated_tier3a": cross_store_ng,
        "prefilter_benchmark": prefilter_res,
    }

    out_path = RES_DIR / "probe1_results.json"
    out_path.write_text(json.dumps(final_results, indent=2) + "\n", encoding="utf-8")
    _log(f"Step 2 COMPLETE in {time.time() - t0:.1f}s! Wrote {out_path}")

    # Print crisp headline summary to stdout
    for tag, summ, bname in [
        ("Store A (Ref non-e180, exact-dF Tier 3A)", summary_a["exact_df_tier3a"], "ms2_modcos"),
        ("Store B (COCONUT 419k, exact-dF Tier 3A)", summary_b["exact_df_tier3a"], "p59_hybrid60mp"),
        ("Store A (Ref non-e180, exact-dF Tier 3B)", summary_a["exact_df_tier3b"], "ms2_modcos"),
        ("Store B (COCONUT 419k, exact-dF Tier 3B)", summary_b["exact_df_tier3b"], "p59_hybrid60mp"),
    ]:
        print(f"\n=== {tag} ===")
        for sub in ("enveda_plus_timsbench", "enveda_tb_not_generated", "gnps_timstof_np_200"):
            d = summ[sub]
            print(f"  [{sub} n={d['n']}]")
            for m, v in d.items():
                if m == "n":
                    continue
                extra = f" net_new20={v.get('net_new_rescues_top20_vs_base', '-')}" if m != bname else ""
                print(
                    f"    {m:18s}: bestTani20={v['best_tani_top20_mean']:.4f} bestTani50={v['best_tani_top50_mean']:.4f} "
                    f"hits20={v['any_hits_top20']:3d} hits50={v['any_hits_top50']:3d}{extra}"
                )
    print("\n=== Cross-Store enveda_tb_not_generated (Tier 3A) ===")
    print(json.dumps(cross_store_ng, indent=2))


if __name__ == "__main__":
    main()
