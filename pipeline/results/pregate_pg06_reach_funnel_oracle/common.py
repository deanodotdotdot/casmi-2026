"""Shared non-CASMI loaders, Morgan-4096 packed FP helpers, and vectorized Tanimoto for PG-06.

Hard invariants:
  - ZERO CASMI file reads (`enforce_casmi_lock` checked on every dataset).
  - Strict Condition-B self-IK14 exclusion (never allow a target's own IK14 as its parent).
  - Stereo-stripped Morgan-4096 (r=2, includeChirality=False, bitorder='big') matching
    `build/w13_unified_timstof_pack/manifest.json`.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.formula import rules
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.paths import INPUTS, OUT
from pipeline.threading_guard import mp_worker_initializer

RDLogger.DisableLog("rdApp.*")

ALL_DEV_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
NP_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)

RES_DIR = Path(__file__).resolve().parent
WORK_BUILD = OUT / "pregate_pg06_reach_funnel_oracle"
SCORE_CACHE = INPUTS / "track2_reach_v2" / "score_cache"
COCONUT_PARENTS_PQ = INPUTS / "w12_coconut_glacier_parents" / "coconut_glacier_parents.parquet"
PACK_DIR = INPUTS / "w13_unified_timstof_pack"
E180_KEYS_NPY = INPUTS / "isomer_rank" / "e180_only_keys.npy"


def ensure_non_casmi(dataset: str) -> None:
    CBS.enforce_casmi_lock(dataset=dataset)
    if "casmi" in str(dataset).lower():
        raise RuntimeError(f"PG-06 forbids CASMI reads; got dataset={dataset!r}")


def load_e180_keys() -> set[str]:
    if not E180_KEYS_NPY.is_file():
        return set()
    arr = np.load(E180_KEYS_NPY, allow_pickle=False)
    return {x.decode("ascii") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr.tolist()}


def _find_eval_answers_parquet(dataset: str) -> Path:
    ensure_non_casmi(dataset)
    ds_dir = INPUTS / "evaluation" / dataset
    cands = sorted(ds_dir.glob("*/answers.parquet"))
    if not cands:
        raise FileNotFoundError(f"No answers.parquet found under {ds_dir}")
    return cands[0]


def formula_str_to_key(formula: str) -> int:
    counts = rules.parse_formula(formula)
    if counts is None:
        return 0
    return int(rules.pack_keys(np.asarray(counts, dtype=np.int64))[0])


def load_dev04_targets(datasets: Sequence[str] = ALL_DEV_DATASETS) -> pd.DataFrame:
    """Load all dev04 (folds 0-4) non-CASMI target molecules with truth SMILES, IK14, formula, mass,
    and Condition-B `live` hit status."""
    cdir = DC.resolve_cube_dir()
    _, molecules, base, _ = DC.load_cube(cdir, channels=[])
    molecules = molecules.copy()
    molecules["molecule_id"] = molecules["molecule_id"].astype(str)
    molecules["dataset"] = molecules["dataset"].astype(str)
    molecules["fold"] = molecules["fold"].astype(str)
    molecules = molecules[molecules["fold"].isin({"0", "1", "2", "3", "4"})].copy()

    ds_list = [str(d) for d in datasets]
    for ds in ds_list:
        ensure_non_casmi(ds)
    molecules = molecules[molecules["dataset"].isin(ds_list)].copy()

    truth_keys = J._load_truth_keys(ds_list, base=base)

    # Load answers.parquet per dataset to get 100% of truth SMILES + exact_mass + plain_ik14
    ans_rows: list[pd.DataFrame] = []
    live_hit_mids: set[str] = set()
    for ds in ds_list:
        ap = _find_eval_answers_parquet(ds)
        adf = pq.read_table(
            ap,
            columns=["case_id", "answer_smiles", "metric_key", "plain_ik14", "formula", "exact_mass"],
        ).to_pandas()
        adf["molecule_id"] = adf["case_id"].astype(str)
        adf["dataset"] = ds
        # Keep one canonical row per molecule_id, plus aggregate all valid truth IK14s
        ans_rows.append(adf)

        lp = SCORE_CACHE / "pools" / f"{ds}_noref_live.parquet"
        if lp.is_file():
            ldf = pq.read_table(lp, columns=["molecule_id", "condition", "key"]).to_pandas()
            ldf = ldf[ldf["condition"] == "B"]
            for mid, g in ldf.groupby("molecule_id", sort=False):
                mid_s = str(mid)
                tks = truth_keys.get(mid_s, set())
                if tks and (set(g["key"].astype(str)) & tks):
                    live_hit_mids.add(mid_s)

    ans_all = pd.concat(ans_rows, ignore_index=True)
    # Collect all truth IK14s per molecule_id (for strict self-IK14 exclusion)
    all_ik14_by_mol: dict[str, set[str]] = {}
    for r in ans_all.itertuples(index=False):
        m = str(r.molecule_id)
        s = all_ik14_by_mol.setdefault(m, set())
        if r.plain_ik14 and str(r.plain_ik14).strip():
            s.add(str(r.plain_ik14).strip()[:14])
        if r.metric_key and str(r.metric_key).strip():
            s.add(str(r.metric_key).strip()[:14])
    for m, tks in truth_keys.items():
        s = all_ik14_by_mol.setdefault(str(m), set())
        for k in tks:
            s.add(str(k)[:14])

    # Deduplicate to one primary row per molecule_id
    ans_primary = ans_all.drop_duplicates(subset=["molecule_id"], keep="first").copy()
    merged = molecules.merge(
        ans_primary[["molecule_id", "answer_smiles", "metric_key", "plain_ik14", "formula", "exact_mass"]],
        on="molecule_id",
        how="left",
    )
    merged["ik14"] = merged["plain_ik14"].fillna(merged["metric_key"]).astype(str).str[:14]
    merged["formula_key"] = [
        formula_str_to_key(str(f)) if pd.notna(f) and str(f).strip() else 0
        for f in merged["formula"].tolist()
    ]
    merged["live_B_hit"] = merged["molecule_id"].isin(live_hit_mids)
    merged["truth_ik14_csv"] = [
        ",".join(sorted(all_ik14_by_mol.get(str(m), {str(ik)})))
        for m, ik in zip(merged["molecule_id"].tolist(), merged["ik14"].tolist())
    ]
    return merged.reset_index(drop=True)


def _morgan4096_chunk(smiles_list: list[str]) -> np.ndarray:
    """Compute stereo-stripped Morgan-4096 (r=2, includeChirality=False) packed uint8 (N, 512)."""
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=4096, includeChirality=False, countSimulation=False
    )
    out = np.zeros((len(smiles_list), 512), dtype=np.uint8)
    for i, smi in enumerate(smiles_list):
        if not smi or not isinstance(smi, str):
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        arr = gen.GetFingerprintAsNumPy(mol)
        out[i] = np.packbits(arr, bitorder="big")
    return out


def smiles_to_morgan4096_packed(smiles_list: Sequence[str], n_workers: int = 8) -> np.ndarray:
    n = len(smiles_list)
    if n == 0:
        return np.zeros((0, 512), dtype=np.uint8)
    if n_workers <= 1 or n < 512:
        return _morgan4096_chunk(list(smiles_list))
    chunks = []
    step = max(256, (n + n_workers * 4 - 1) // (n_workers * 4))
    for i in range(0, n, step):
        chunks.append(list(smiles_list[i : i + step]))
    ctx = get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx, initializer=mp_worker_initializer) as ex:
        parts = list(ex.map(_morgan4096_chunk, chunks))
    return np.vstack(parts)


# Precomputed 16-bit popcount lookup table (shared by NumPy and Numba)
_POPCOUNT16 = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint16)


def popcount_packed_rows(packed_u8: np.ndarray) -> np.ndarray:
    """Exact bit count per row for uint8 array of shape (N, 512) -> int32 (N,)."""
    u16 = np.ascontiguousarray(packed_u8, dtype=np.uint8).view(np.uint16)
    return _POPCOUNT16[u16].sum(axis=1, dtype=np.int32)


def tanimoto_vector_numpy(q_u8: np.ndarray, pool_u8: np.ndarray, pool_counts: np.ndarray | None = None) -> np.ndarray:
    """Exact Tanimoto between one packed query (512,) uint8 and pool (M, 512) uint8."""
    q = np.ascontiguousarray(q_u8, dtype=np.uint8).reshape(1, 512)
    p = np.ascontiguousarray(pool_u8, dtype=np.uint8)
    q_cnt = int(_POPCOUNT16[q.view(np.uint16)].sum())
    if pool_counts is None:
        p_cnt = popcount_packed_rows(p)
    else:
        p_cnt = pool_counts
    inter = _POPCOUNT16[np.bitwise_and(p, q).view(np.uint16)].sum(axis=1, dtype=np.int32)
    union = q_cnt + p_cnt - inter
    out = np.zeros(len(p), dtype=np.float32)
    nz = union > 0
    out[nz] = inter[nz] / union[nz].astype(np.float32)
    return out


try:
    from numba import njit, prange
    _HAS_NUMBA = True
except Exception:
    _HAS_NUMBA = False


if _HAS_NUMBA:
    @njit(parallel=True, cache=True)
    def _topk_tanimoto_numba(
        q_u16: np.ndarray,
        q_cnt: np.ndarray,
        p_u16: np.ndarray,
        p_cnt: np.ndarray,
        lut16: np.ndarray,
        excl_offsets: np.ndarray,
        excl_indices: np.ndarray,
        top_k: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        nq = q_u16.shape[0]
        npool = p_u16.shape[0]
        nwords = q_u16.shape[1]
        best_idx = np.full((nq, top_k), -1, dtype=np.int64)
        best_sim = np.full((nq, top_k), -1.0, dtype=np.float32)

        for qi in prange(nq):
            qc = q_cnt[qi]
            if qc <= 0:
                continue
            ex0 = excl_offsets[qi]
            ex1 = excl_offsets[qi + 1]
            loc_idx = np.full(top_k, -1, dtype=np.int64)
            loc_sim = np.full(top_k, -1.0, dtype=np.float32)
            min_sim = np.float32(-1.0)
            min_pos = 0

            for pi in range(npool):
                # Check strict self-IK14 exclusion
                skip = False
                for e in range(ex0, ex1):
                    if excl_indices[e] == pi:
                        skip = True
                        break
                if skip:
                    continue
                pc = p_cnt[pi]
                if pc <= 0:
                    continue
                # Upper bound pruning: min(qc, pc) / max(qc, pc) <= min_sim
                if min_sim > 0.0:
                    mn = qc if qc < pc else pc
                    mx = qc if qc > pc else pc
                    if np.float32(mn) / np.float32(mx) <= min_sim:
                        continue
                inter = 0
                for w in range(nwords):
                    inter += lut16[q_u16[qi, w] & p_u16[pi, w]]
                union = qc + pc - inter
                sim = np.float32(inter) / np.float32(union) if union > 0 else np.float32(0.0)
                if sim > min_sim:
                    loc_sim[min_pos] = sim
                    loc_idx[min_pos] = pi
                    # Recompute min_pos
                    ms = loc_sim[0]
                    mp = 0
                    for t in range(1, top_k):
                        if loc_sim[t] < ms:
                            ms = loc_sim[t]
                            mp = t
                    min_sim = ms
                    min_pos = mp

            # Sort top_k descending (small insertion sort)
            for a in range(top_k):
                for b in range(a + 1, top_k):
                    if loc_sim[b] > loc_sim[a]:
                        ts = loc_sim[a]
                        loc_sim[a] = loc_sim[b]
                        loc_sim[b] = ts
                        ti = loc_idx[a]
                        loc_idx[a] = loc_idx[b]
                        loc_idx[b] = ti
            for t in range(top_k):
                best_idx[qi, t] = loc_idx[t]
                best_sim[qi, t] = loc_sim[t]
        return best_idx, best_sim


def topk_tanimoto_packed(
    query_u8: np.ndarray,
    pool_u8: np.ndarray,
    excl_pool_indices_per_query: Sequence[Sequence[int]],
    top_k: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Find top-K nearest neighbors in `pool_u8` for each row in `query_u8`,
    strictly excluding `excl_pool_indices_per_query[qi]`."""
    q_u8 = np.ascontiguousarray(query_u8, dtype=np.uint8)
    p_u8 = np.ascontiguousarray(pool_u8, dtype=np.uint8)
    q_cnt = popcount_packed_rows(q_u8)
    p_cnt = popcount_packed_rows(p_u8)

    if _HAS_NUMBA:
        offsets = np.zeros(len(q_u8) + 1, dtype=np.int64)
        flat_excl: list[int] = []
        for qi, ex in enumerate(excl_pool_indices_per_query):
            flat_excl.extend(int(x) for x in ex)
            offsets[qi + 1] = len(flat_excl)
        excl_arr = np.asarray(flat_excl, dtype=np.int64)
        return _topk_tanimoto_numba(
            q_u8.view(np.uint16),
            q_cnt,
            p_u8.view(np.uint16),
            p_cnt,
            _POPCOUNT16,
            offsets,
            excl_arr,
            int(top_k),
        )

    # Pure-NumPy fallback
    nq = len(q_u8)
    best_idx = np.full((nq, top_k), -1, dtype=np.int64)
    best_sim = np.full((nq, top_k), -1.0, dtype=np.float32)
    for qi in range(nq):
        sims = tanimoto_vector_numpy(q_u8[qi], p_u8, p_cnt)
        for ex in excl_pool_indices_per_query[qi]:
            sims[int(ex)] = -1.0
        k_eff = min(top_k, len(sims))
        top_i = np.argpartition(-sims, k_eff - 1)[:k_eff]
        top_i = top_i[np.argsort(-sims[top_i])]
        best_idx[qi, :k_eff] = top_i
        best_sim[qi, :k_eff] = sims[top_i]
    return best_idx, best_sim
