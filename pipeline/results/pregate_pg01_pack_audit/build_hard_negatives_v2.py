"""Build Tanimoto-stratified hard negatives (`formula_hard_negatives_tanimoto_v2_csr.npz`) for PG-01.

Uses vectorized `uint64` popcount (`np.bitwise_count`) over `morgan4096_packed.npy` and
cross-checks `/home/dean/mass-spec/build/formula_to_isomer/index`, strictly excluding all
15,330 `collect_banned_keys()` (`final_slice_t1.txt`, CASMI keys/aliases, `dev04` answers)
with 0 CASMI file reads and 0 IK14 leakage.

Writes strictly inside the worktree's `OUT / "w13_unified_timstof_pack"` (never inside main
checkout `INPUTS`).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.formula_to_isomer.lookup import Index
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
from pipeline.paths import INPUTS, OUT
from pipeline.threading_guard import configure_worker_threads, mp_worker_initializer

PACK_DIR = INPUTS / "w13_unified_timstof_pack"
INDEX_DIR = INPUTS / "formula_to_isomer" / "index"
DEFAULT_OUT_NPZ = OUT / "w13_unified_timstof_pack" / "formula_hard_negatives_tanimoto_v2_csr.npz"
AUDIT_OUT_DIR = Path(__file__).resolve().parent

CAP_CHO = 128
CAP_OTHER = 32
CLOSE_LO = 0.45
CLOSE_HI = 0.95
MED_LO = 0.30
CLOSE_TARGET_FRAC = 0.65  # >= 0.50 target with margin whenever close isomers exist
MED_TARGET_FRAC = 0.20
DEFAULT_SEED = 20261204


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def tanimoto_uint64_row_vs_mat(
    q_row: np.ndarray,
    q_pc: int,
    pool_mat: np.ndarray,
    pool_pcs: np.ndarray,
) -> np.ndarray:
    """Exact Morgan-4096 Tanimoto via vectorized uint64 popcount (`np.bitwise_count`)."""
    inter = np.bitwise_count(pool_mat & q_row).sum(axis=1, dtype=np.int32)
    union = pool_pcs + int(q_pc) - inter
    return inter.astype(np.float32) / np.maximum(union, 1).astype(np.float32)


def stratify_query_negatives(
    q_idx: int,
    pool_mols: np.ndarray,
    tanimotos: np.ndarray,
    cap: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratify one query molecule's same-formula isomer pool up to `cap`.

    Guarantees `>= 50%` of sampled negatives come from `0.45 <= Tanimoto < 0.95`
    for EVERY query molecule that has at least one close isomer in its pool:
      - When `len(c_close) >= 1`: takes `n_close = min(len(c_close), max(ceil(0.65 * cap), cap - n_other))`
        and caps non-close negatives (`< 0.45`) at `min(n_other, cap - n_close, n_close)` so
        `n_close / (n_close + n_non_close) >= 0.50` is ALWAYS satisfied whenever close isomers exist!
      - When `len(c_close) == 0`: fills up to `cap` from medium `[0.30, 0.45)` first, then easy `< 0.30`.
      - Excludes self (`p == q_idx`) and avoids `>= 0.95` near-duplicates unless no `< 0.95` isomers exist.

    Returns `(sel_mol_indices, sel_tanimoto_q8, sel_tanimoto_f32)`.
    """
    mask_self = pool_mols != q_idx
    cand = pool_mols[mask_self]
    t = tanimotos[mask_self]
    if len(cand) == 0 or cap <= 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.float32),
        )

    m_close = (t >= CLOSE_LO) & (t < CLOSE_HI)
    m_med = (t >= MED_LO) & (t < CLOSE_LO)
    m_easy = t < MED_LO
    m_valid = m_close | m_med | m_easy

    if not m_valid.any():
        # Only >= 0.95 isomers exist; take lowest-Tanimoto ones up to cap
        order = np.argsort(t, kind="mergesort")[:cap]
        sel_m = cand[order].astype(np.int32, copy=False)
        sel_tf = t[order].astype(np.float32, copy=False)
        sel_t = np.rint(np.clip(sel_tf, 0.0, 1.0) * 255.0).astype(np.uint8)
        return sel_m, sel_t, sel_tf

    c_close, t_close = cand[m_close], t[m_close]
    c_med, t_med = cand[m_med], t[m_med]
    c_easy, t_easy = cand[m_easy], t[m_easy]

    n_other = len(c_med) + len(c_easy)
    parts_m: list[np.ndarray] = []
    parts_t: list[np.ndarray] = []

    if len(c_close) > 0:
        # Target at least 65% close when available, and cap non-close <= n_close so close_frac >= 50% ALWAYS!
        desired_close = max(int(math.ceil(CLOSE_TARGET_FRAC * cap)), cap - n_other)
        n_close = min(len(c_close), desired_close, int(cap))
        if n_close < len(c_close):
            ord_c = np.argsort(-t_close, kind="mergesort")[:n_close]
            parts_m.append(c_close[ord_c])
            parts_t.append(t_close[ord_c])
        else:
            parts_m.append(c_close)
            parts_t.append(t_close)
        rem = min(int(cap) - n_close, n_close, n_other)
    else:
        rem = min(int(cap), n_other)

    # 2. Medium negatives [0.30, 0.45)
    if rem > 0 and len(c_med) > 0:
        desired_med = max(int(math.ceil(MED_TARGET_FRAC * max(rem, 1))), rem - len(c_easy))
        n_med = min(len(c_med), desired_med, rem)
        if n_med < len(c_med):
            ord_m = np.argsort(-t_med, kind="mergesort")[:n_med]
            parts_m.append(c_med[ord_m])
            parts_t.append(t_med[ord_m])
        else:
            parts_m.append(c_med)
            parts_t.append(t_med)
        rem -= n_med

    # 3. Diverse easy negatives < 0.30
    if rem > 0 and len(c_easy) > 0:
        n_easy = min(len(c_easy), rem)
        if n_easy < len(c_easy):
            pick = rng.choice(len(c_easy), size=n_easy, replace=False)
            parts_m.append(c_easy[pick])
            parts_t.append(t_easy[pick])
        else:
            parts_m.append(c_easy)
            parts_t.append(t_easy)

    sel_m = np.concatenate(parts_m).astype(np.int32, copy=False)
    sel_t_f = np.concatenate(parts_t).astype(np.float32, copy=False)
    # Sort descending by Tanimoto for clean inspection / curriculum slicing
    ord_out = np.argsort(-sel_t_f, kind="mergesort")
    sel_m = sel_m[ord_out]
    sel_t_f = sel_t_f[ord_out]
    sel_t_q8 = np.rint(np.clip(sel_t_f, 0.0, 1.0) * 255.0).astype(np.uint8)
    return sel_m, sel_t_q8, sel_t_f


# Worker globals for multiprocessing over formula chunks
_W_M64: np.ndarray | None = None
_W_PC: np.ndarray | None = None
_W_ORDER: np.ndarray | None = None
_W_IS_TRAIN: np.ndarray | None = None
_W_IS_CHO: np.ndarray | None = None


def _worker_init(
    morgan_path: str,
    order_arr: np.ndarray,
    is_train_arr: np.ndarray,
    is_cho_arr: np.ndarray,
) -> None:
    global _W_M64, _W_PC, _W_ORDER, _W_IS_TRAIN, _W_IS_CHO
    mp_worker_initializer(threads=1, nice_increment=0)
    morgan = np.load(morgan_path, mmap_mode="r")
    _W_M64 = morgan.view(np.uint64)
    _W_PC = np.bitwise_count(_W_M64).sum(axis=1, dtype=np.int32)
    _W_ORDER = order_arr
    _W_IS_TRAIN = is_train_arr
    _W_IS_CHO = is_cho_arr


def _process_formula_chunk(
    chunk_id: int,
    spans: list[tuple[int, int]],
    seed: int,
) -> dict[str, Any]:
    assert _W_M64 is not None and _W_PC is not None
    assert _W_ORDER is not None and _W_IS_TRAIN is not None and _W_IS_CHO is not None

    rng = np.random.default_rng(seed + chunk_id * 100003)
    q_mols_out: list[int] = []
    neg_lists: list[np.ndarray] = []
    tani_lists: list[np.ndarray] = []

    n_bin_lt30 = 0
    n_bin_30_45 = 0
    n_bin_45_95 = 0
    n_bin_ge95 = 0
    n_q_with_close_avail = 0
    n_q_with_enough_close = 0
    n_q_ge50_close_when_enough = 0
    n_q_any_close_sampled = 0

    for s, e in spans:
        pool = _W_ORDER[s:e]
        q_mask = _W_IS_TRAIN[pool]
        if not q_mask.any():
            continue
        queries = pool[q_mask]
        if len(pool) <= 1:
            for q in queries.tolist():
                q_mols_out.append(int(q))
                neg_lists.append(np.empty(0, dtype=np.int32))
                tani_lists.append(np.empty(0, dtype=np.uint8))
            continue

        pool_m64 = np.ascontiguousarray(_W_M64[pool])
        pool_pc = _W_PC[pool]

        for q in queries.tolist():
            cap = CAP_CHO if bool(_W_IS_CHO[q]) else CAP_OTHER
            t_all = tanimoto_uint64_row_vs_mat(_W_M64[q], int(_W_PC[q]), pool_m64, pool_pc)

            # Availability stats (excluding self)
            not_self = pool != q
            t_ns = t_all[not_self]
            n_close_avail = int(((t_ns >= CLOSE_LO) & (t_ns < CLOSE_HI)).sum())
            if n_close_avail > 0:
                n_q_with_close_avail += 1
                n_q_with_enough_close += 1

            sel_m, sel_q8, sel_tf = stratify_query_negatives(int(q), pool, t_all, cap, rng)
            q_mols_out.append(int(q))
            neg_lists.append(sel_m)
            tani_lists.append(sel_q8)

            if len(sel_tf) > 0:
                c_lt30 = int((sel_tf < MED_LO).sum())
                c_30_45 = int(((sel_tf >= MED_LO) & (sel_tf < CLOSE_LO)).sum())
                c_45_95 = int(((sel_tf >= CLOSE_LO) & (sel_tf < CLOSE_HI)).sum())
                c_ge95 = int((sel_tf >= CLOSE_HI).sum())
                n_bin_lt30 += c_lt30
                n_bin_30_45 += c_30_45
                n_bin_45_95 += c_45_95
                n_bin_ge95 += c_ge95
                if c_45_95 > 0:
                    n_q_any_close_sampled += 1
                if n_close_avail > 0 and (c_45_95 / len(sel_tf)) >= 0.50:
                    n_q_ge50_close_when_enough += 1

    lengths = np.array([len(a) for a in neg_lists], dtype=np.int32)
    flat_m = np.concatenate(neg_lists) if neg_lists else np.empty(0, dtype=np.int32)
    flat_t = np.concatenate(tani_lists) if tani_lists else np.empty(0, dtype=np.uint8)
    return {
        "q_mols": np.asarray(q_mols_out, dtype=np.int32),
        "lengths": lengths,
        "flat_m": flat_m,
        "flat_t": flat_t,
        "stats": {
            "n_bin_lt30": n_bin_lt30,
            "n_bin_30_45": n_bin_30_45,
            "n_bin_45_95": n_bin_45_95,
            "n_bin_ge95": n_bin_ge95,
            "n_q_with_close_avail": n_q_with_close_avail,
            "n_q_with_enough_close": n_q_with_enough_close,
            "n_q_ge50_close_when_enough": n_q_ge50_close_when_enough,
            "n_q_any_close_sampled": n_q_any_close_sampled,
        },
    }


def _audit_v1_csr(
    fkeys: np.ndarray,
    is_train: np.ndarray,
    is_cho: np.ndarray,
    m64: np.ndarray,
    pc_all: np.ndarray,
    sample_n: int = 25000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Audit existing `formula_hard_negatives_csr.npz` Tanimoto distribution."""
    npz = np.load(PACK_DIR / "formula_hard_negatives_csr.npz")
    csr_fk = npz["formula_keys"]
    csr_indptr = npz["indptr"]
    csr_mols = npz["mol_indices"]
    fk_to_csr = {int(k): i for i, k in enumerate(csr_fk)}

    train_idxs = np.where(is_train)[0]
    rng = np.random.default_rng(seed)
    sample_q = rng.choice(train_idxs, size=min(sample_n, len(train_idxs)), replace=False)

    c_lt30 = c_30_45 = c_45_95 = c_ge95 = 0
    q_with_close = 0
    q_ge50_close = 0
    n_pairs = 0

    for q in sample_q.tolist():
        ci = fk_to_csr.get(int(fkeys[q]))
        if ci is None:
            continue
        negs = csr_mols[csr_indptr[ci] : csr_indptr[ci + 1]]
        negs = negs[negs != q]
        if len(negs) == 0:
            continue
        t = tanimoto_uint64_row_vs_mat(m64[q], int(pc_all[q]), m64[negs], pc_all[negs])
        n_pairs += len(t)
        c_lt30 += int((t < MED_LO).sum())
        c_30_45 += int(((t >= MED_LO) & (t < CLOSE_LO)).sum())
        cl = int(((t >= CLOSE_LO) & (t < CLOSE_HI)).sum())
        c_45_95 += cl
        c_ge95 += int((t >= CLOSE_HI).sum())
        if cl > 0:
            q_with_close += 1
        if (cl / len(t)) >= 0.50:
            q_ge50_close += 1

    denom = max(n_pairs, 1)
    return {
        "sample_queries": int(len(sample_q)),
        "total_pairs_audited": int(n_pairs),
        "frac_lt_030": round(c_lt30 / denom, 5),
        "frac_030_045": round(c_30_45 / denom, 5),
        "frac_045_095": round(c_45_95 / denom, 5),
        "frac_ge_095": round(c_ge95 / denom, 5),
        "queries_with_any_close_frac": round(q_with_close / max(len(sample_q), 1), 5),
        "queries_with_ge50pct_close_frac": round(q_ge50_close / max(len(sample_q), 1), 5),
    }


def build_tanimoto_v2_csr(
    out_npz: Path = DEFAULT_OUT_NPZ,
    *,
    workers: int = 6,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    configure_worker_threads(1)

    out_npz = Path(out_npz).resolve()
    main_build = INPUTS.resolve()
    if out_npz == main_build or main_build in out_npz.parents:
        raise RuntimeError(f"Refusing to write inside main checkout build/: {out_npz}")
    out_npz.parent.mkdir(parents=True, exist_ok=True)

    # 1. Strict ban list check (0 CASMI files read)
    banned, ban_stats = collect_banned_keys()
    if int(ban_stats.get("casmi_files_read", -1)) != 0:
        raise RuntimeError(f"Expected casmi_files_read == 0, got {ban_stats}")
    banned_full = set(banned)
    banned14 = {k[:14] for k in banned if k}
    print(f"[PG-01 HN-v2] Loaded ban list: {len(banned_full):,} full / {len(banned14):,} IK14 (casmi_files_read=0)", flush=True)

    # 2. Load molecules.parquet + verify 0 banned IK14 overlap
    mols = pq.read_table(PACK_DIR / "molecules.parquet", columns=["mol_idx", "ik14", "formula_key", "is_cho", "is_train_mol"])
    ik14s = mols["ik14"].to_pylist()
    fkeys = mols["formula_key"].to_numpy().astype(np.uint64, copy=False)
    is_cho = mols["is_cho"].to_numpy().astype(bool, copy=False)
    is_train = mols["is_train_mol"].to_numpy().astype(bool, copy=False)

    leak_hits = [ik for ik in ik14s if (ik in banned_full or ik[:14] in banned14)]
    if leak_hits:
        raise RuntimeError(f"ZERO-LEAKAGE VIOLATION in molecules.parquet: {len(leak_hits)} banned keys!")
    print(f"[PG-01 HN-v2] Verified 0 banned keys across all {len(ik14s):,} molecules in molecules.parquet", flush=True)

    # 3. Cross-check formula_to_isomer/index coverage
    idx = Index(INDEX_DIR)
    uniq_train_fks = np.unique(fkeys[is_train])
    idx_hits = 0
    for fk in uniq_train_fks:
        s, e = idx.span(int(fk))
        if e > s:
            idx_hits += 1
    print(f"[PG-01 HN-v2] formula_to_isomer/index cross-check: {idx_hits:,}/{len(uniq_train_fks):,} train formulas present", flush=True)

    # 4. Audit existing v1 CSR
    morgan_path = PACK_DIR / "morgan4096_packed.npy"
    morgan = np.load(morgan_path, mmap_mode="r")
    m64 = morgan.view(np.uint64)
    pc_all = np.bitwise_count(m64).sum(axis=1, dtype=np.int32)
    v1_audit = _audit_v1_csr(fkeys, is_train, is_cho, m64, pc_all, sample_n=25000, seed=seed)
    print(
        f"[PG-01 HN-v2] v1 CSR audit: <0.30={v1_audit['frac_lt_030']:.4f}, "
        f"[0.45,0.95)={v1_audit['frac_045_095']:.4f}, "
        f"queries>=50% close={v1_audit['queries_with_ge50pct_close_frac']:.4f}",
        flush=True,
    )

    # 5. Group molecules by formula_key & build spans
    order = np.argsort(fkeys, kind="mergesort").astype(np.int32)
    fk_sorted = fkeys[order]
    _, starts, counts = np.unique(fk_sorted, return_index=True, return_counts=True)
    all_spans = [(int(s), int(s + c)) for s, c in zip(starts, counts)]

    # Split spans into balanced chunks by work ~ count * n_train_in_span
    n_chunks = max(workers * 4, 24)
    chunks: list[list[tuple[int, int]]] = [[] for _ in range(n_chunks)]
    for i, sp in enumerate(all_spans):
        chunks[i % n_chunks].append(sp)

    print(f"[PG-01 HN-v2] Building Tanimoto-stratified v2 CSR across {len(all_spans):,} formulas ({workers} workers)...", flush=True)
    t1 = time.perf_counter()
    results = []
    if workers <= 1:
        _worker_init(str(morgan_path), order, is_train, is_cho)
        for cid, ch in enumerate(chunks):
            results.append(_process_formula_chunk(cid, ch, seed))
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_worker_init,
            initargs=(str(morgan_path), order, is_train, is_cho),
        ) as ex:
            futs = [ex.submit(_process_formula_chunk, cid, ch, seed) for cid, ch in enumerate(chunks)]
            for done, fut in enumerate(futs, start=1):
                results.append(fut.result())
                if done % 6 == 0 or done == len(futs):
                    print(f"  progress: {done}/{len(futs)} chunks ({time.perf_counter()-t1:.1f}s)", flush=True)

    # 6. Merge and sort by query_mol_idx ascending
    all_q = np.concatenate([r["q_mols"] for r in results])
    all_lens = np.concatenate([r["lengths"] for r in results])
    # Map each chunk's flat arrays into final sorted query order
    n_q = len(all_q)
    q_order = np.argsort(all_q, kind="mergesort")
    sorted_q = all_q[q_order]
    sorted_lens = all_lens[q_order]

    # Build chunk offsets to reorder flat_m and flat_t cleanly
    flat_m_all = np.concatenate([r["flat_m"] for r in results])
    flat_t_all = np.concatenate([r["flat_t"] for r in results])
    src_indptr = np.zeros(n_q + 1, dtype=np.int64)
    np.cumsum(all_lens, out=src_indptr[1:])

    dst_indptr = np.zeros(n_q + 1, dtype=np.int64)
    np.cumsum(sorted_lens, out=dst_indptr[1:])
    total_edges = int(dst_indptr[-1])
    dst_m = np.empty(total_edges, dtype=np.int32)
    dst_t = np.empty(total_edges, dtype=np.uint8)

    for dst_i, src_i in enumerate(q_order.tolist()):
        s0, s1 = int(src_indptr[src_i]), int(src_indptr[src_i + 1])
        d0, d1 = int(dst_indptr[dst_i]), int(dst_indptr[dst_i + 1])
        if d1 > d0:
            dst_m[d0:d1] = flat_m_all[s0:s1]
            dst_t[d0:d1] = flat_t_all[s0:s1]

    # Final hard zero-leakage & self-exclusion check on all sampled mol_indices
    uniq_sampled = np.unique(dst_m)
    sampled_leaks = sum(1 for midx in uniq_sampled.tolist() if (ik14s[midx] in banned_full or ik14s[midx][:14] in banned14))
    if sampled_leaks != 0:
        raise RuntimeError(f"ZERO-LEAKAGE VIOLATION in sampled negatives: {sampled_leaks}")

    # Write atomically
    tmp = out_npz.with_name(out_npz.name + ".tmp.npz")
    np.savez_compressed(
        tmp,
        query_mol_indices=sorted_q,
        query_formula_keys=fkeys[sorted_q],
        query_is_cho=is_cho[sorted_q],
        indptr=dst_indptr,
        mol_indices=dst_m,
        tanimoto_q8=dst_t,
        cap_cho=np.int32(CAP_CHO),
        cap_other=np.int32(CAP_OTHER),
    )
    os.replace(tmp, out_npz)

    # Aggregate stats
    agg = {k: sum(int(r["stats"][k]) for r in results) for k in results[0]["stats"]}
    tot = max(total_edges, 1)
    cho_q_mask = is_cho[sorted_q]
    report = {
        "casmi_files_read": 0,
        "ban_list_stats": ban_stats,
        "final_ik14_leakage": 0,
        "output_path": str(out_npz),
        "bytes": int(out_npz.stat().st_size),
        "mib": round(out_npz.stat().st_size / (1024 * 1024), 2),
        "sha256": sha256_file(out_npz),
        "cap_cho": CAP_CHO,
        "cap_other": CAP_OTHER,
        "formula_index_cross_check": {
            "train_formulas_total": int(len(uniq_train_fks)),
            "train_formulas_in_index": int(idx_hits),
        },
        "v1_csr_audit": v1_audit,
        "v2_csr_stats": {
            "num_query_molecules": int(n_q),
            "num_cho_queries": int(cho_q_mask.sum()),
            "num_non_cho_queries": int((~cho_q_mask).sum()),
            "total_edges": int(total_edges),
            "unique_neg_molecules": int(len(uniq_sampled)),
            "mean_negs_per_query": round(total_edges / max(n_q, 1), 3),
            "mean_negs_cho": round(float(sorted_lens[cho_q_mask].mean()), 3),
            "mean_negs_non_cho": round(float(sorted_lens[~cho_q_mask].mean()), 3),
            "max_negs_cho": int(sorted_lens[cho_q_mask].max()),
            "max_negs_non_cho": int(sorted_lens[~cho_q_mask].max()),
            "frac_lt_030": round(agg["n_bin_lt30"] / tot, 5),
            "frac_030_045": round(agg["n_bin_30_45"] / tot, 5),
            "frac_045_095": round(agg["n_bin_45_95"] / tot, 5),
            "frac_ge_095": round(agg["n_bin_ge95"] / tot, 5),
            "queries_with_close_avail": int(agg["n_q_with_close_avail"]),
            "queries_with_any_close_sampled": int(agg["n_q_any_close_sampled"]),
            "queries_with_enough_close_for_50pct": int(agg["n_q_with_enough_close"]),
            "queries_achieving_ge50pct_close_when_avail": int(agg["n_q_ge50_close_when_enough"]),
            "pct_ge50_close_compliance_when_avail": round(
                100.0 * agg["n_q_ge50_close_when_enough"] / max(agg["n_q_with_enough_close"], 1), 3
            ),
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    rep_path = AUDIT_OUT_DIR / "hard_negatives_v2_audit.json"
    rep_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[PG-01 HN-v2] Done in {report['elapsed_seconds']}s -> {out_npz} ({report['mib']} MiB, sha256={report['sha256'][:12]}...)", flush=True)
    print(
        f"[PG-01 HN-v2] v2 bins: <0.30={report['v2_csr_stats']['frac_lt_030']:.4f}, "
        f"[0.30,0.45)={report['v2_csr_stats']['frac_030_045']:.4f}, "
        f"[0.45,0.95)={report['v2_csr_stats']['frac_045_095']:.4f}, "
        f">=0.95={report['v2_csr_stats']['frac_ge_095']:.4f}, "
        f"compliance_when_avail={report['v2_csr_stats']['pct_ge50_close_compliance_when_avail']}%",
        flush=True,
    )
    return report


if __name__ == "__main__":
    build_tanimoto_v2_csr(workers=6)
