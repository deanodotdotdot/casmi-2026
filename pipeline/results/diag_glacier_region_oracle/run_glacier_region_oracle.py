#!/usr/bin/env python3
"""CPU-only diagnostic: GLACIER region-replacement independent-reference oracle on close isomers.

Reads cached close-isomer pairs, experimental spectra, and GLACIER simulations (READ-ONLY) from
`/home/dean/mass-spec-exp-intensity-probes/build/intensity_probes/glacier_isomers/`, verifies 100%
dev folds 0-4 membership and zero overlap with held-out/external sets, applies strict anti-duplicate
and near-copy guards, and evaluates symmetric region-replacement arms (m/z bands and relative-height
bands) plus matched-budget controls and component-clustered bootstrap confidence intervals.

No production code edits, no new GLACIER simulations, no bond cuts, no GPU/Colab compute, and no
reads of CASMI or sealed_1_3.
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.evaluation import identity as eval_identity  # noqa: E402
from pipeline.isomer_rank import simulated  # noqa: E402
from pipeline.isomer_rank.cosine import cosine as exact_cosine  # noqa: E402

CACHE_DIR = Path("/home/dean/mass-spec-exp-intensity-probes/build/intensity_probes/glacier_isomers")
EVAL_DIR = Path("/home/dean/mass-spec/build/evaluation")
FROZEN_DIR = REPO_ROOT / "legacy-pipeline/benchmark/frozen"
OUT_DIR = Path(__file__).resolve().parent
REPORT_PATH = OUT_DIR / "glacier_region_oracle_report.json"

DEV_SPLITS_FILES = {
    "gnps_timstof_stress": EVAL_DIR / "gnps_timstof_stress/39e5eb4ccb6b1cca/splits.parquet",
    "public_natural_products": EVAL_DIR / "public_natural_products/f242d50756e10c63/splits.parquet",
}
ALLOWED_DEV_FOLDS = {"0", "1", "2", "3", "4"}
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 42
MATCHED_BUDGET_SEEDS = list(range(10))


def _prep_candidate(mz: np.ndarray, it: np.ndarray, cut: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prepare a candidate spectrum (S or R) identically to shipped GLACIER scoring:
    filter mz <= cut, finite positive intensities, sort by m/z, keep top SIMULATED_TOP=100 peaks.
    Returns (mz, it_l1, h_rel) where it_l1 sums to 1.0 and h_rel = it / max(it) in (0, 1]."""
    mz = np.asarray(mz, np.float64)
    it = np.asarray(it, np.float64)
    ok = (mz <= cut) & np.isfinite(mz) & np.isfinite(it) & (it > 0.0)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        empty = np.zeros(0, np.float64)
        return empty, empty, empty
    o = np.argsort(mz, kind="stable")
    mz, it = mz[o], it[o]
    if len(mz) > simulated.SIMULATED_TOP:
        top = np.sort(np.argsort(-it, kind="stable")[: simulated.SIMULATED_TOP])
        mz, it = mz[top], it[top]
    mx = float(it.max())
    h_rel = it / mx
    l1 = float(it.sum())
    it_l1 = it / l1
    return mz, it_l1, h_rel


def _pre_norm(it_l1: np.ndarray, h_rel: np.ndarray, scale: str) -> np.ndarray:
    if scale == "l1":
        return it_l1
    if scale == "base_peak":
        return h_rel
    raise ValueError(f"unknown pre-splice scale: {scale}")


def _band_mask(mz: np.ndarray, h_rel: np.ndarray, band: str) -> np.ndarray:
    if band == "none":
        return np.zeros(len(mz), dtype=bool)
    if band == "all":
        return np.ones(len(mz), dtype=bool)
    if band == "mz_lt_150":
        return mz < 150.0
    if band == "mz_ge_150":
        return mz >= 150.0
    if band == "height_sub_0p5pct":
        return h_rel < 0.005
    if band == "height_weak_0p5_to_5pct":
        return (h_rel >= 0.005) & (h_rel < 0.05)
    if band == "height_strong_ge_5pct":
        return h_rel >= 0.05
    if band == "height_mid_5_to_20pct":
        return (h_rel >= 0.05) & (h_rel < 0.20)
    if band == "height_top_ge_20pct":
        return h_rel >= 0.20
    raise ValueError(f"unknown band: {band}")


def _splice_spectra(
    s_mz: np.ndarray,
    s_it: np.ndarray,
    s_mask: np.ndarray,
    r_mz: np.ndarray,
    r_it: np.ndarray,
    r_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Replace peaks in `s_mask` of S with peaks in `r_mask` of R, returning m/z-sorted (mz, it)."""
    keep_s = ~s_mask
    out_mz = np.concatenate([s_mz[keep_s], r_mz[r_mask]])
    out_it = np.concatenate([s_it[keep_s], r_it[r_mask]])
    if len(out_mz) == 0:
        return out_mz, out_it
    o = np.argsort(out_mz, kind="stable")
    return out_mz[o], out_it[o]


def _splice_matched_count(
    s_mz: np.ndarray,
    s_it: np.ndarray,
    s_mask: np.ndarray,
    r_mz: np.ndarray,
    r_it: np.ndarray,
    r_mask: np.ndarray,
    target_n_s: int,
    target_n_r: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Subsample band peaks to match exact (target_n_s removed from S, target_n_r inserted from R)."""
    s_idx = np.flatnonzero(s_mask)
    r_idx = np.flatnonzero(r_mask)
    k_s = min(len(s_idx), int(target_n_s))
    k_r = min(len(r_idx), int(target_n_r))
    rem_s = np.zeros(len(s_mz), dtype=bool)
    if k_s > 0:
        chosen_s = s_idx if k_s == len(s_idx) else rng.choice(s_idx, size=k_s, replace=False)
        rem_s[chosen_s] = True
    ins_r = np.zeros(len(r_mz), dtype=bool)
    if k_r > 0:
        chosen_r = r_idx if k_r == len(r_idx) else rng.choice(r_idx, size=k_r, replace=False)
        ins_r[chosen_r] = True
    mz, it = _splice_spectra(s_mz, s_it, rem_s, r_mz, r_it, ins_r)
    return mz, it, k_s, k_r


def _splice_matched_l1(
    s_mz: np.ndarray,
    s_it_l1: np.ndarray,
    s_mask: np.ndarray,
    r_mz: np.ndarray,
    r_it_l1: np.ndarray,
    r_mask: np.ndarray,
    target_m_s: float,
    target_m_r: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Subsample band peaks in random order (with fractional boundary peak) to match exact L1 mass
    removed from S (`target_m_s`) and inserted from R (`target_m_r`)."""
    s_rem = s_it_l1.copy()
    s_idx = np.flatnonzero(s_mask)
    removed_mass = 0.0
    if len(s_idx) > 0 and target_m_s > 0.0:
        perm_s = rng.permutation(s_idx)
        rem_left = float(target_m_s)
        for idx in perm_s:
            v = float(s_rem[idx])
            if v <= rem_left + 1e-15:
                s_rem[idx] = 0.0
                removed_mass += v
                rem_left -= v
                if rem_left <= 1e-15:
                    break
            else:
                s_rem[idx] = v - rem_left
                removed_mass += rem_left
                rem_left = 0.0
                break
    keep_s = s_rem > 1e-15
    kept_s_mz = s_mz[keep_s]
    kept_s_it = s_rem[keep_s]

    r_idx = np.flatnonzero(r_mask)
    ins_mzs: list[float] = []
    ins_its: list[float] = []
    inserted_mass = 0.0
    if len(r_idx) > 0 and target_m_r > 0.0:
        perm_r = rng.permutation(r_idx)
        ins_left = float(target_m_r)
        for idx in perm_r:
            v = float(r_it_l1[idx])
            if v <= ins_left + 1e-15:
                ins_mzs.append(float(r_mz[idx]))
                ins_its.append(v)
                inserted_mass += v
                ins_left -= v
                if ins_left <= 1e-15:
                    break
            else:
                ins_mzs.append(float(r_mz[idx]))
                ins_its.append(ins_left)
                inserted_mass += ins_left
                ins_left = 0.0
                break

    if ins_mzs:
        out_mz = np.concatenate([kept_s_mz, np.asarray(ins_mzs, np.float64)])
        out_it = np.concatenate([kept_s_it, np.asarray(ins_its, np.float64)])
    else:
        out_mz, out_it = kept_s_mz, kept_s_it
    if len(out_mz) == 0:
        return out_mz, out_it, removed_mass, inserted_mass
    o = np.argsort(out_mz, kind="stable")
    return out_mz[o], out_it[o], removed_mass, inserted_mass


def _score_all_metrics(cut: float, mmz: np.ndarray, mw: np.ndarray, cmz: np.ndarray, cit: np.ndarray) -> tuple[float, float, float]:
    """Return (hybrid, cosine, entropy) under shipped GLACIER similarity parameters."""
    c = simulated.cosine(cut, mmz, mw, cmz, cit)
    e = simulated.entropy_similarity(cut, mmz, mw, cmz, cit)
    h = 0.5 * c + 0.5 * e
    return float(h), float(c), float(e)


def _norm_sig(mz: np.ndarray, it: np.ndarray) -> tuple[bytes, bytes]:
    o = np.argsort(mz, kind="stable")
    mz_s = np.round(mz[o], 5)
    it_s = it[o]
    mx = float(it_s.max()) if len(it_s) else 1.0
    it_s = np.round(it_s / mx, 5) if mx > 0.0 else it_s
    return mz_s.tobytes(), it_s.tobytes()


def _duplicate_check(m1: np.ndarray, i1: np.ndarray, m2: np.ndarray, i2: np.ndarray) -> dict[str, Any]:
    o1, o2 = np.argsort(m1, kind="stable"), np.argsort(m2, kind="stable")
    m1, i1 = m1[o1], i1[o1]
    m2, i2 = m2[o2], i2[o2]
    same_n = len(m1) == len(m2)
    exact_bytes = _norm_sig(m1, i1) == _norm_sig(m2, i2)
    max_mz_diff = float(np.max(np.abs(m1 - m2))) if (same_n and len(m1) > 0) else float("inf")
    cos = float(exact_cosine(m1, i1, m2, i2, tol=0.01))
    near_copy = bool(same_n and (cos >= 0.999 or max_mz_diff < 1e-4))
    return {
        "same_n": bool(same_n),
        "exact_bytes": bool(exact_bytes),
        "max_mz_diff": max_mz_diff,
        "cosine": cos,
        "near_copy": near_copy,
    }


def _connected_components(edges: list[tuple[str, str]]) -> dict[str, int]:
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for a, b in edges:
        if a not in parent:
            parent[a] = a
        if b not in parent:
            parent[b] = b
        union(a, b)

    roots = sorted({find(x) for x in parent})
    root_to_id = {r: i for i, r in enumerate(roots)}
    return {x: root_to_id[find(x)] for x in parent}


def _win_vec(score_a: np.ndarray, score_b: np.ndarray) -> np.ndarray:
    return np.where(score_a > score_b, 1.0, np.where(score_a == score_b, 0.5, 0.0))


def _clustered_bootstrap_ci(
    values: np.ndarray,
    cluster_ids: np.ndarray,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> list[float]:
    """95% percentile bootstrap CI over cluster-resampled observations."""
    uniq = np.unique(cluster_ids)
    # Pre-aggregate sum and count per cluster so each draw is O(n_clusters)
    n_c = len(uniq)
    c_sums = np.zeros(n_c, dtype=np.float64)
    c_cnts = np.zeros(n_c, dtype=np.float64)
    idx_map = {c: i for i, c in enumerate(uniq)}
    for v, c in zip(values, cluster_ids):
        ci = idx_map[c]
        c_sums[ci] += v
        c_cnts[ci] += 1.0
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_c, size=(n_draws, n_c))
    boot_means = c_sums[draws].sum(axis=1) / c_cnts[draws].sum(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    return [float(lo), float(hi)]


def _summarize_arm(
    sa: np.ndarray,
    sb: np.ndarray,
    base_sa: np.ndarray,
    base_sb: np.ndarray,
    full_sa: np.ndarray,
    full_sb: np.ndarray,
    comp_ids: np.ndarray,
    mol_ids: np.ndarray,
) -> dict[str, Any]:
    w = _win_vec(sa, sb)
    w_base = _win_vec(base_sa, base_sb)
    w_full = _win_vec(full_sa, full_sb)
    m = sa - sb
    m_base = base_sa - base_sb
    m_full = full_sa - full_sb

    dw = w - w_base
    dm = m - m_base
    dw_full = float(np.mean(w_full - w_base))
    dm_full = float(np.mean(m_full - m_base))

    # Pairwise flips relative to base_sim (strictly improved / strictly worsened / unchanged)
    flips_pos = int(np.sum(dw > 0.0))
    flips_neg = int(np.sum(dw < 0.0))
    flips_same = int(np.sum(dw == 0.0))
    # Strict binary flips (loss->win, win->loss, involving ties)
    strict_loss_to_win = int(np.sum((w_base == 0.0) & (w == 1.0)))
    strict_win_to_loss = int(np.sum((w_base == 1.0) & (w == 0.0)))

    return {
        "n": int(len(sa)),
        "win_rate": float(np.mean(w)),
        "win_rate_ci95_comp": _clustered_bootstrap_ci(w, comp_ids),
        "delta_win_rate": float(np.mean(dw)),
        "delta_win_rate_ci95_comp": _clustered_bootstrap_ci(dw, comp_ids),
        "delta_win_rate_ci95_mol": _clustered_bootstrap_ci(dw, mol_ids),
        "mean_margin": float(np.mean(m)),
        "mean_margin_ci95_comp": _clustered_bootstrap_ci(m, comp_ids),
        "delta_margin": float(np.mean(dm)),
        "delta_margin_ci95_comp": _clustered_bootstrap_ci(dm, comp_ids),
        "delta_margin_ci95_mol": _clustered_bootstrap_ci(dm, mol_ids),
        "oracle_gap_closed_win_rate": float(np.mean(dw) / dw_full) if abs(dw_full) > 1e-12 else None,
        "oracle_gap_closed_margin": float(np.mean(dm) / dm_full) if abs(dm_full) > 1e-12 else None,
        "flips_vs_base": {
            "improved": flips_pos,
            "worsened": flips_neg,
            "unchanged": flips_same,
            "strict_loss_to_win": strict_loss_to_win,
            "strict_win_to_loss": strict_win_to_loss,
            "net_improved": flips_pos - flips_neg,
        },
        "ties_in_arm": int(np.sum(sa == sb)),
    }


def _head_to_head(
    sa1: np.ndarray,
    sb1: np.ndarray,
    sa2: np.ndarray,
    sb2: np.ndarray,
    comp_ids: np.ndarray,
    mol_ids: np.ndarray,
) -> dict[str, Any]:
    """Paired difference (arm1 - arm2)."""
    w1, w2 = _win_vec(sa1, sb1), _win_vec(sa2, sb2)
    m1, m2 = sa1 - sb1, sa2 - sb2
    dw = w1 - w2
    dm = m1 - m2
    return {
        "delta_win_rate": float(np.mean(dw)),
        "delta_win_rate_ci95_comp": _clustered_bootstrap_ci(dw, comp_ids),
        "delta_win_rate_ci95_mol": _clustered_bootstrap_ci(dw, mol_ids),
        "delta_margin": float(np.mean(dm)),
        "delta_margin_ci95_comp": _clustered_bootstrap_ci(dm, comp_ids),
        "delta_margin_ci95_mol": _clustered_bootstrap_ci(dm, mol_ids),
        "arm1_better_n": int(np.sum(dw > 0.0)),
        "arm2_better_n": int(np.sum(dw < 0.0)),
        "same_n": int(np.sum(dw == 0.0)),
    }


def main() -> None:
    t0 = time.time()

    # 1. Load cached tables (READ-ONLY)
    ep = pq.read_table(CACHE_DIR / "evaluation_pairs.parquet").to_pandas()
    es = pq.read_table(CACHE_DIR / "evaluation_spectra.parquet").to_pandas()
    es_by_sid = es.set_index("sid")

    # 2. Verify held-out protected identities (via identity.load_protected) and dev folds 0-4
    protected = eval_identity.load_protected(FROZEN_DIR)
    protected_ids = set(protected["ids"])
    protected_keys = set(protected["keys"])

    case_fold: dict[str, tuple[str, str]] = {}
    for ds, sp_path in DEV_SPLITS_FILES.items():
        sp = pq.read_table(sp_path, columns=["case_id", "fold"]).to_pandas()
        for cid, fl in zip(sp["case_id"], sp["fold"]):
            case_fold[str(cid)] = (ds, str(fl) if pd.notna(fl) else "NULL")

    # 3. Deterministic label-blind pairing on close isomers (tanimoto >= 0.5)
    close = ep[ep["tanimoto"] >= 0.5].copy()
    raw_dirs: list[dict[str, Any]] = []
    for pair_idx, row in close.iterrows():
        for qa_sid, rb_sid, side in [(int(row["a"]), int(row["b"]), "a->b"), (int(row["b"]), int(row["a"]), "b->a")]:
            ra = es_by_sid.loc[qa_sid]
            rb = es_by_sid.loc[rb_sid]
            if pd.isna(ra["rep_spectrum"]):
                continue
            raw_dirs.append(
                {
                    "pair_idx": int(pair_idx),
                    "side": side,
                    "qa_sid": qa_sid,
                    "rb_sid": rb_sid,
                    "mol_a": str(ra["molecule"]),
                    "mol_b": str(rb["molecule"]),
                    "key_a": str(ra["key"]),
                    "key_b": str(rb["key"]),
                    "smiles_a": str(ra["smiles"]),
                    "smiles_b": str(rb["smiles"]),
                    "source_a": str(ra["source"]),
                    "source_b": str(rb["source"]),
                    "inst_a": str(ra["instrument"]),
                    "inst_b": str(rb["instrument"]),
                    "en_a": str(ra["energy"]),
                    "en_b": str(rb["energy"]),
                    "precursor_a": float(ra["precursor_mz"]),
                    "precursor_b": float(rb["precursor_mz"]),
                    "tanimoto": float(row["tanimoto"]),
                    "q_spec": str(ra["spectrum"]),
                    "ra_spec": str(ra["rep_spectrum"]),
                    "rb_spec": str(rb["spectrum"]),
                    "fold_a": case_fold.get(str(ra["molecule"]), ("MISSING", "MISSING")),
                    "fold_b": case_fold.get(str(rb["molecule"]), ("MISSING", "MISSING")),
                    "q_mz": np.asarray(ra["mz"], np.float64),
                    "q_it": np.asarray(ra["it"], np.float64),
                    "ra_mz": np.asarray(ra["rep_mz"], np.float64),
                    "ra_it": np.asarray(ra["rep_it"], np.float64),
                    "rb_mz": np.asarray(rb["mz"], np.float64),
                    "rb_it": np.asarray(rb["it"], np.float64),
                }
            )

    # Leakage / fold assertions
    held_out_overlap = {
        "protected_n_ids": int(protected["n_ids"]),
        "protected_n_keys": int(protected["n_keys"]),
        "keys": len(({d["key_a"] for d in raw_dirs} | {d["key_b"] for d in raw_dirs}) & protected_keys),
        "molecules": len(({d["mol_a"] for d in raw_dirs} | {d["mol_b"] for d in raw_dirs}) & protected_ids),
        "spectra": len(({d["q_spec"] for d in raw_dirs} | {d["ra_spec"] for d in raw_dirs} | {d["rb_spec"] for d in raw_dirs}) & protected_ids),
    }
    assert held_out_overlap["keys"] == 0 and held_out_overlap["molecules"] == 0 and held_out_overlap["spectra"] == 0, (
        f"Held-out overlap detected: {held_out_overlap}"
    )

    non_dev_folds = [
        d for d in raw_dirs if d["fold_a"][1] not in ALLOWED_DEV_FOLDS or d["fold_b"][1] not in ALLOWED_DEV_FOLDS
    ]
    assert len(non_dev_folds) == 0, f"Non-dev folds found: {len(non_dev_folds)}"

    # 4. Strict duplicate / near-copy guards BEFORE scoring
    guard_counts = {
        "starting_directions": len(raw_dirs),
        "starting_by_source": dict(pd.Series([d["source_a"] for d in raw_dirs]).value_counts().items()),
        "reject_same_spectrum_id": 0,
        "reject_exact_duplicate_bytes": 0,
        "reject_near_copy_qa_ra": 0,
        "reject_near_copy_qa_rb": 0,
        "reject_near_copy_ra_rb": 0,
        "cos_qa_ra_ge_0p999": 0,
        "cos_qa_ra_ge_0p99": 0,
        "cos_qa_rb_ge_0p99": 0,
        "cos_ra_rb_ge_0p99": 0,
    }
    kept_dirs: list[dict[str, Any]] = []
    cos_qa_ra_all: list[float] = []
    for d in raw_dirs:
        same_id = (d["q_spec"] == d["ra_spec"]) or (d["q_spec"] == d["rb_spec"]) or (d["ra_spec"] == d["rb_spec"])
        chk_qa_ra = _duplicate_check(d["q_mz"], d["q_it"], d["ra_mz"], d["ra_it"])
        chk_qa_rb = _duplicate_check(d["q_mz"], d["q_it"], d["rb_mz"], d["rb_it"])
        chk_ra_rb = _duplicate_check(d["ra_mz"], d["ra_it"], d["rb_mz"], d["rb_it"])
        d["cos_qa_ra"] = chk_qa_ra["cosine"]
        d["cos_qa_rb"] = chk_qa_rb["cosine"]
        d["cos_ra_rb"] = chk_ra_rb["cosine"]
        cos_qa_ra_all.append(chk_qa_ra["cosine"])

        if chk_qa_ra["cosine"] >= 0.999:
            guard_counts["cos_qa_ra_ge_0p999"] += 1
        if chk_qa_ra["cosine"] >= 0.99:
            guard_counts["cos_qa_ra_ge_0p99"] += 1
        if chk_qa_rb["cosine"] >= 0.99:
            guard_counts["cos_qa_rb_ge_0p99"] += 1
        if chk_ra_rb["cosine"] >= 0.99:
            guard_counts["cos_ra_rb_ge_0p99"] += 1

        if same_id:
            guard_counts["reject_same_spectrum_id"] += 1
            continue
        if chk_qa_ra["exact_bytes"] or chk_qa_rb["exact_bytes"] or chk_ra_rb["exact_bytes"]:
            guard_counts["reject_exact_duplicate_bytes"] += 1
            continue
        if chk_qa_ra["near_copy"]:
            guard_counts["reject_near_copy_qa_ra"] += 1
            continue
        if chk_qa_rb["near_copy"]:
            guard_counts["reject_near_copy_qa_rb"] += 1
            continue
        if chk_ra_rb["near_copy"]:
            guard_counts["reject_near_copy_ra_rb"] += 1
            continue
        kept_dirs.append(d)

    # Connected components & unique molecules
    comp_map = _connected_components([(d["mol_a"], d["mol_b"]) for d in kept_dirs])
    mol_list = sorted({d["mol_a"] for d in kept_dirs})
    mol_to_idx = {m: i for i, m in enumerate(mol_list)}
    for d in kept_dirs:
        d["comp_id"] = comp_map[d["mol_a"]]
        assert d["comp_id"] == comp_map[d["mol_b"]]
        d["query_mol_idx"] = mol_to_idx[d["mol_a"]]

    comp_ids = np.asarray([d["comp_id"] for d in kept_dirs], np.int64)
    mol_ids = np.asarray([d["query_mol_idx"] for d in kept_dirs], np.int64)

    guard_counts["post_guard_directions"] = len(kept_dirs)
    guard_counts["post_guard_by_source"] = dict(pd.Series([d["source_a"] for d in kept_dirs]).value_counts().items())
    guard_counts["post_guard_unique_molecules"] = len({d["mol_a"] for d in kept_dirs} | {d["mol_b"] for d in kept_dirs})
    guard_counts["post_guard_unique_query_molecules"] = len(mol_list)
    guard_counts["post_guard_pair_components"] = int(len(np.unique(comp_ids)))
    guard_counts["cosine_qa_ra_quantiles"] = {
        str(q): float(v)
        for q, v in zip([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0], np.quantile(cos_qa_ra_all, [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]))
    }

    # 5. Load cached GLACIER simulations and merge 20/40/60 eV using shipped ENVEDA_MERGE_WEIGHTS
    need_sim_keys = {(d["smiles_a"], d["inst_a"]) for d in kept_dirs} | {(d["smiles_b"], d["inst_b"]) for d in kept_dirs}
    raw_sims: dict[tuple[str, str], dict[float, tuple[np.ndarray, np.ndarray]]] = {}
    for sf in sorted(glob.glob(str(CACHE_DIR / "sims/part_*.parquet"))):
        t = pq.read_table(sf, columns=["smiles", "instrument", "energy", "mz", "it"]).to_pandas()
        for sm, inst, en, mz, it in zip(t["smiles"], t["instrument"], t["energy"], t["mz"], t["it"]):
            k = (str(sm), str(inst))
            if k in need_sim_keys:
                raw_sims.setdefault(k, {})[float(en)] = (np.asarray(mz, np.float64), np.asarray(it, np.float64))

    assert len(raw_sims) == len(need_sim_keys), f"Missing sims: {len(need_sim_keys) - len(raw_sims)}"
    merged_sims: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for k, by_e in raw_sims.items():
        parts = [(by_e[e][0], by_e[e][1], w) for e, w in simulated.ENVEDA_MERGE_WEIGHTS]
        merged_sims[k] = simulated.merge_energy_spectra(parts)

    # 6. Pre-compute query peaks_of and candidate (S_A, R_A, S_B, R_B) prepared arrays + identity checks
    prepared: list[dict[str, Any]] = []
    max_diff_raw_base = 0.0
    max_diff_raw_full = 0.0
    max_diff_mz_union = 0.0
    max_diff_height_union = 0.0

    for d in kept_dirs:
        p = simulated.peaks_of(d["q_mz"], d["q_it"], d["precursor_a"], "[M+H]+")
        assert p is not None, f"Query has no comparable peaks: {d['qa_sid']}"
        cut, q_mmz, q_mw = p

        sa_raw_mz, sa_raw_it = merged_sims[(d["smiles_a"], d["inst_a"])]
        sb_raw_mz, sb_raw_it = merged_sims[(d["smiles_b"], d["inst_b"])]

        sa_mz, sa_l1, sa_h = _prep_candidate(sa_raw_mz, sa_raw_it, cut)
        sb_mz, sb_l1, sb_h = _prep_candidate(sb_raw_mz, sb_raw_it, cut)
        ra_mz, ra_l1, ra_h = _prep_candidate(d["ra_mz"], d["ra_it"], cut)
        rb_mz, rb_l1, rb_h = _prep_candidate(d["rb_mz"], d["rb_it"], cut)

        # Verify raw == prepped for base_sim and full_ref
        h_raw_sa, _, _ = _score_all_metrics(cut, q_mmz, q_mw, sa_raw_mz, sa_raw_it)
        h_prep_sa, _, _ = _score_all_metrics(cut, q_mmz, q_mw, sa_mz, sa_l1)
        max_diff_raw_base = max(max_diff_raw_base, abs(h_raw_sa - h_prep_sa))

        h_raw_ra, _, _ = _score_all_metrics(cut, q_mmz, q_mw, d["ra_mz"], d["ra_it"])
        h_prep_ra, _, _ = _score_all_metrics(cut, q_mmz, q_mw, ra_mz, ra_l1)
        max_diff_raw_full = max(max_diff_raw_full, abs(h_raw_ra - h_prep_ra))

        # Verify complement unions equal full_ref
        mz_u_s = _band_mask(sa_mz, sa_h, "mz_lt_150") | _band_mask(sa_mz, sa_h, "mz_ge_150")
        mz_u_r = _band_mask(ra_mz, ra_h, "mz_lt_150") | _band_mask(ra_mz, ra_h, "mz_ge_150")
        umz, uit = _splice_spectra(sa_mz, sa_l1, mz_u_s, ra_mz, ra_l1, mz_u_r)
        h_mzu, _, _ = _score_all_metrics(cut, q_mmz, q_mw, umz, uit)
        max_diff_mz_union = max(max_diff_mz_union, abs(h_mzu - h_prep_ra))

        ht_bands = ("height_sub_0p5pct", "height_weak_0p5_to_5pct", "height_mid_5_to_20pct", "height_top_ge_20pct")
        ht_u_s = np.zeros(len(sa_mz), dtype=bool)
        ht_u_r = np.zeros(len(ra_mz), dtype=bool)
        for hb in ht_bands:
            ht_u_s |= _band_mask(sa_mz, sa_h, hb)
            ht_u_r |= _band_mask(ra_mz, ra_h, hb)
        hmz, hit = _splice_spectra(sa_mz, sa_l1, ht_u_s, ra_mz, ra_l1, ht_u_r)
        h_htu, _, _ = _score_all_metrics(cut, q_mmz, q_mw, hmz, hit)
        max_diff_height_union = max(max_diff_height_union, abs(h_htu - h_prep_ra))

        prepared.append(
            {
                "cut": cut,
                "q_mmz": q_mmz,
                "q_mw": q_mw,
                "sa": (sa_mz, sa_l1, sa_h),
                "sb": (sb_mz, sb_l1, sb_h),
                "ra": (ra_mz, ra_l1, ra_h),
                "rb": (rb_mz, rb_l1, rb_h),
            }
        )

    sanity_checks = {
        "max_abs_diff_raw_vs_prepped_base_sim": float(max_diff_raw_base),
        "max_abs_diff_raw_vs_prepped_full_ref": float(max_diff_raw_full),
        "max_abs_diff_mz_union_vs_full_ref": float(max_diff_mz_union),
        "max_abs_diff_height_union_vs_full_ref": float(max_diff_height_union),
        "all_under_1e12": bool(
            max(max_diff_raw_base, max_diff_raw_full, max_diff_mz_union, max_diff_height_union) < 1e-12
        ),
    }
    assert sanity_checks["all_under_1e12"], f"Identity sanity check failed: {sanity_checks}"

    # 7. Evaluate all prespecified arms under L1 (primary) and base_peak (sensitivity) pre-splice scales
    ARM_SPECS = [
        ("base_sim", "none"),
        ("full_ref", "all"),
        ("mz_lt_150", "mz_lt_150"),
        ("mz_ge_150", "mz_ge_150"),
        ("height_weak_0p5_to_5pct", "height_weak_0p5_to_5pct"),
        ("height_strong_ge_5pct", "height_strong_ge_5pct"),
        ("height_sub_0p5pct", "height_sub_0p5pct"),
        ("height_mid_5_to_20pct", "height_mid_5_to_20pct"),
        ("height_top_ge_20pct", "height_top_ge_20pct"),
    ]
    METRICS = ("hybrid", "cosine", "entropy")
    n_dir = len(prepared)

    scores_by_scale: dict[str, dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]] = {}
    coverage_stats: dict[str, dict[str, Any]] = {}

    for scale in ("l1", "base_peak"):
        scores_by_scale[scale] = {}
        for arm_name, band in ARM_SPECS:
            sa_arr = {m: np.zeros(n_dir, np.float64) for m in METRICS}
            sb_arr = {m: np.zeros(n_dir, np.float64) for m in METRICS}

            # Track coverage & replaceable mass on L1 pass (band membership is identical across scales)
            cov_a = cov_b = cov_any = 0
            rem_n_a, ins_n_a, rem_n_b, ins_n_b = [], [], [], []
            rem_l1_a, ins_l1_a, rem_l1_b, ins_l1_b = [], [], [], []

            for i, p in enumerate(prepared):
                cut, q_mmz, q_mw = p["cut"], p["q_mmz"], p["q_mw"]
                sa_mz, sa_l1, sa_h = p["sa"]
                sb_mz, sb_l1, sb_h = p["sb"]
                ra_mz, ra_l1, ra_h = p["ra"]
                rb_mz, rb_l1, rb_h = p["rb"]

                sa_it = _pre_norm(sa_l1, sa_h, scale)
                sb_it = _pre_norm(sb_l1, sb_h, scale)
                ra_it = _pre_norm(ra_l1, ra_h, scale)
                rb_it = _pre_norm(rb_l1, rb_h, scale)

                ms_a = _band_mask(sa_mz, sa_h, band)
                mr_a = _band_mask(ra_mz, ra_h, band)
                ms_b = _band_mask(sb_mz, sb_h, band)
                mr_b = _band_mask(rb_mz, rb_h, band)

                ca_mz, ca_it = _splice_spectra(sa_mz, sa_it, ms_a, ra_mz, ra_it, mr_a)
                cb_mz, cb_it = _splice_spectra(sb_mz, sb_it, ms_b, rb_mz, rb_it, mr_b)

                ha, ca, ea = _score_all_metrics(cut, q_mmz, q_mw, ca_mz, ca_it)
                hb, cb, eb = _score_all_metrics(cut, q_mmz, q_mw, cb_mz, cb_it)
                sa_arr["hybrid"][i], sa_arr["cosine"][i], sa_arr["entropy"][i] = ha, ca, ea
                sb_arr["hybrid"][i], sb_arr["cosine"][i], sb_arr["entropy"][i] = hb, cb, eb

                if scale == "l1":
                    na_rem, na_ins = int(ms_a.sum()), int(mr_a.sum())
                    nb_rem, nb_ins = int(ms_b.sum()), int(mr_b.sum())
                    chg_a = (na_rem > 0) or (na_ins > 0)
                    chg_b = (nb_rem > 0) or (nb_ins > 0)
                    if chg_a:
                        cov_a += 1
                    if chg_b:
                        cov_b += 1
                    if chg_a or chg_b:
                        cov_any += 1
                    rem_n_a.append(na_rem)
                    ins_n_a.append(na_ins)
                    rem_n_b.append(nb_rem)
                    ins_n_b.append(nb_ins)
                    rem_l1_a.append(float(sa_l1[ms_a].sum()))
                    ins_l1_a.append(float(ra_l1[mr_a].sum()))
                    rem_l1_b.append(float(sb_l1[ms_b].sum()))
                    ins_l1_b.append(float(rb_l1[mr_b].sum()))

            scores_by_scale[scale][arm_name] = {m: (sa_arr[m], sb_arr[m]) for m in METRICS}

            if scale == "l1":
                rem_l1_pool = 0.5 * (np.asarray(rem_l1_a) + np.asarray(rem_l1_b))
                ins_l1_pool = 0.5 * (np.asarray(ins_l1_a) + np.asarray(ins_l1_b))
                coverage_stats[arm_name] = {
                    "coverage_any": float(cov_any / n_dir),
                    "coverage_a": float(cov_a / n_dir),
                    "coverage_b": float(cov_b / n_dir),
                    "peaks_removed_from_S": {
                        "mean_a": float(np.mean(rem_n_a)),
                        "median_a": float(np.median(rem_n_a)),
                        "mean_b": float(np.mean(rem_n_b)),
                        "median_b": float(np.median(rem_n_b)),
                        "mean_pooled": float(0.5 * (np.mean(rem_n_a) + np.mean(rem_n_b))),
                    },
                    "peaks_inserted_from_R": {
                        "mean_a": float(np.mean(ins_n_a)),
                        "median_a": float(np.median(ins_n_a)),
                        "mean_b": float(np.mean(ins_n_b)),
                        "median_b": float(np.median(ins_n_b)),
                        "mean_pooled": float(0.5 * (np.mean(ins_n_a) + np.mean(ins_n_b))),
                    },
                    "l1_mass_removed_from_S": {
                        "mean_a": float(np.mean(rem_l1_a)),
                        "median_a": float(np.median(rem_l1_a)),
                        "mean_b": float(np.mean(rem_l1_b)),
                        "median_b": float(np.median(rem_l1_b)),
                        "mean_pooled": float(np.mean(rem_l1_pool)),
                        "median_pooled": float(np.median(rem_l1_pool)),
                    },
                    "l1_mass_inserted_from_R": {
                        "mean_a": float(np.mean(ins_l1_a)),
                        "median_a": float(np.median(ins_l1_a)),
                        "mean_b": float(np.mean(ins_l1_b)),
                        "median_b": float(np.median(ins_l1_b)),
                        "mean_pooled": float(np.mean(ins_l1_pool)),
                        "median_pooled": float(np.median(ins_l1_pool)),
                    },
                }

    # 8. Summarize main results (L1 primary, base_peak sensitivity) and strict cos < 0.99 sensitivity
    def build_arm_summaries(scale: str, mask: np.ndarray | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {}
        c_ids = comp_ids if mask is None else comp_ids[mask]
        m_ids = mol_ids if mask is None else mol_ids[mask]
        for metric in METRICS:
            base_sa, base_sb = scores_by_scale[scale]["base_sim"][metric]
            full_sa, full_sb = scores_by_scale[scale]["full_ref"][metric]
            if mask is not None:
                base_sa, base_sb = base_sa[mask], base_sb[mask]
                full_sa, full_sb = full_sa[mask], full_sb[mask]
            m_out: dict[str, Any] = {"arms": {}, "head_to_head": {}}
            for arm_name, _ in ARM_SPECS:
                sa, sb = scores_by_scale[scale][arm_name][metric]
                if mask is not None:
                    sa, sb = sa[mask], sb[mask]
                s_dict = _summarize_arm(sa, sb, base_sa, base_sb, full_sa, full_sb, c_ids, m_ids)
                if mask is None and arm_name in coverage_stats:
                    mean_l1 = 0.5 * (
                        coverage_stats[arm_name]["l1_mass_removed_from_S"]["mean_pooled"]
                        + coverage_stats[arm_name]["l1_mass_inserted_from_R"]["mean_pooled"]
                    )
                    s_dict["mean_replaced_l1_mass"] = float(mean_l1)
                    s_dict["delta_win_rate_per_unit_l1"] = (
                        float(s_dict["delta_win_rate"] / mean_l1) if mean_l1 > 1e-12 else None
                    )
                    s_dict["delta_margin_per_unit_l1"] = (
                        float(s_dict["delta_margin"] / mean_l1) if mean_l1 > 1e-12 else None
                    )
                m_out["arms"][arm_name] = s_dict
            # Key head-to-head comparisons
            for label, a1, a2 in [
                ("mz_ge_150_minus_mz_lt_150", "mz_ge_150", "mz_lt_150"),
                ("height_strong_minus_height_weak", "height_strong_ge_5pct", "height_weak_0p5_to_5pct"),
                ("height_top20_minus_height_mid5to20", "height_top_ge_20pct", "height_mid_5_to_20pct"),
            ]:
                sa1, sb1 = scores_by_scale[scale][a1][metric]
                sa2, sb2 = scores_by_scale[scale][a2][metric]
                if mask is not None:
                    sa1, sb1, sa2, sb2 = sa1[mask], sb1[mask], sa2[mask], sb2[mask]
                m_out["head_to_head"][label] = _head_to_head(sa1, sb1, sa2, sb2, c_ids, m_ids)
            out[metric] = m_out
        return out

    primary_l1 = build_arm_summaries("l1")
    sensitivity_base_peak = build_arm_summaries("base_peak")

    strict_mask_qa_ra = np.asarray([d["cos_qa_ra"] < 0.99 for d in kept_dirs], dtype=bool)
    strict_mask_all = np.asarray(
        [(d["cos_qa_ra"] < 0.99) and (d["cos_qa_rb"] < 0.99) and (d["cos_ra_rb"] < 0.99) for d in kept_dirs],
        dtype=bool,
    )
    sensitivity_strict_cos_lt_0p99_qa_ra = build_arm_summaries("l1", mask=strict_mask_qa_ra)
    sensitivity_strict_cos_lt_0p99_all = build_arm_summaries("l1", mask=strict_mask_all)

    # 9. Matched-budget controls (10 deterministic seeds, L1 pre-splice scale)
    def run_matched_pair(pair_label: str, band_a: str, band_b: str) -> dict[str, Any]:
        # Pre-allocate per-seed arrays: shape (n_seeds, n_dir)
        n_s = len(MATCHED_BUDGET_SEEDS)
        res_pair: dict[str, Any] = {"band_a": band_a, "band_b": band_b, "n_seeds": n_s}

        for mode in ("matched_peak_count", "matched_l1_mass"):
            sa_a = {m: np.zeros((n_s, n_dir), np.float64) for m in METRICS}
            sb_a = {m: np.zeros((n_s, n_dir), np.float64) for m in METRICS}
            sa_b = {m: np.zeros((n_s, n_dir), np.float64) for m in METRICS}
            sb_b = {m: np.zeros((n_s, n_dir), np.float64) for m in METRICS}
            budget_a_vals, budget_b_vals = [], []

            for si, seed in enumerate(MATCHED_BUDGET_SEEDS):
                rng = np.random.default_rng(10000 + seed * 97 + (0 if pair_label == "mz" else 500) + (0 if mode == "matched_peak_count" else 250))
                for i, p in enumerate(prepared):
                    cut, q_mmz, q_mw = p["cut"], p["q_mmz"], p["q_mw"]
                    sa_mz, sa_l1, sa_h = p["sa"]
                    sb_mz, sb_l1, sb_h = p["sb"]
                    ra_mz, ra_l1, ra_h = p["ra"]
                    rb_mz, rb_l1, rb_h = p["rb"]

                    ms_a1 = _band_mask(sa_mz, sa_h, band_a)
                    mr_a1 = _band_mask(ra_mz, ra_h, band_a)
                    ms_a2 = _band_mask(sa_mz, sa_h, band_b)
                    mr_a2 = _band_mask(ra_mz, ra_h, band_b)

                    ms_b1 = _band_mask(sb_mz, sb_h, band_a)
                    mr_b1 = _band_mask(rb_mz, rb_h, band_a)
                    ms_b2 = _band_mask(sb_mz, sb_h, band_b)
                    mr_b2 = _band_mask(rb_mz, rb_h, band_b)

                    if mode == "matched_peak_count":
                        tns_a = min(int(ms_a1.sum()), int(ms_a2.sum()))
                        tnr_a = min(int(mr_a1.sum()), int(mr_a2.sum()))
                        tns_b = min(int(ms_b1.sum()), int(ms_b2.sum()))
                        tnr_b = min(int(mr_b1.sum()), int(mr_b2.sum()))

                        ca1_mz, ca1_it, ka_s1, ka_r1 = _splice_matched_count(sa_mz, sa_l1, ms_a1, ra_mz, ra_l1, mr_a1, tns_a, tnr_a, rng)
                        cb1_mz, cb1_it, kb_s1, kb_r1 = _splice_matched_count(sb_mz, sb_l1, ms_b1, rb_mz, rb_l1, mr_b1, tns_b, tnr_b, rng)
                        ca2_mz, ca2_it, ka_s2, ka_r2 = _splice_matched_count(sa_mz, sa_l1, ms_a2, ra_mz, ra_l1, mr_a2, tns_a, tnr_a, rng)
                        cb2_mz, cb2_it, kb_s2, kb_r2 = _splice_matched_count(sb_mz, sb_l1, ms_b2, rb_mz, rb_l1, mr_b2, tns_b, tnr_b, rng)
                        if si == 0:
                            budget_a_vals.append(0.25 * (ka_s1 + ka_r1 + kb_s1 + kb_r1))
                            budget_b_vals.append(0.25 * (ka_s2 + ka_r2 + kb_s2 + kb_r2))
                    else:
                        tms_a = min(float(sa_l1[ms_a1].sum()), float(sa_l1[ms_a2].sum()))
                        tmr_a = min(float(ra_l1[mr_a1].sum()), float(ra_l1[mr_a2].sum()))
                        tms_b = min(float(sb_l1[ms_b1].sum()), float(sb_l1[ms_b2].sum()))
                        tmr_b = min(float(rb_l1[mr_b1].sum()), float(rb_l1[mr_b2].sum()))

                        ca1_mz, ca1_it, ma_s1, ma_r1 = _splice_matched_l1(sa_mz, sa_l1, ms_a1, ra_mz, ra_l1, mr_a1, tms_a, tmr_a, rng)
                        cb1_mz, cb1_it, mb_s1, mb_r1 = _splice_matched_l1(sb_mz, sb_l1, ms_b1, rb_mz, rb_l1, mr_b1, tms_b, tmr_b, rng)
                        ca2_mz, ca2_it, ma_s2, ma_r2 = _splice_matched_l1(sa_mz, sa_l1, ms_a2, ra_mz, ra_l1, mr_a2, tms_a, tmr_a, rng)
                        cb2_mz, cb2_it, mb_s2, mb_r2 = _splice_matched_l1(sb_mz, sb_l1, ms_b2, rb_mz, rb_l1, mr_b2, tms_b, tmr_b, rng)
                        if si == 0:
                            budget_a_vals.append(0.25 * (ma_s1 + ma_r1 + mb_s1 + mb_r1))
                            budget_b_vals.append(0.25 * (ma_s2 + ma_r2 + mb_s2 + mb_r2))

                    h1a, c1a, e1a = _score_all_metrics(cut, q_mmz, q_mw, ca1_mz, ca1_it)
                    h1b, c1b, e1b = _score_all_metrics(cut, q_mmz, q_mw, cb1_mz, cb1_it)
                    h2a, c2a, e2a = _score_all_metrics(cut, q_mmz, q_mw, ca2_mz, ca2_it)
                    h2b, c2b, e2b = _score_all_metrics(cut, q_mmz, q_mw, cb2_mz, cb2_it)

                    sa_a["hybrid"][si, i], sa_a["cosine"][si, i], sa_a["entropy"][si, i] = h1a, c1a, e1a
                    sb_a["hybrid"][si, i], sb_a["cosine"][si, i], sb_a["entropy"][si, i] = h1b, c1b, e1b
                    sa_b["hybrid"][si, i], sa_b["cosine"][si, i], sa_b["entropy"][si, i] = h2a, c2a, e2a
                    sb_b["hybrid"][si, i], sb_b["cosine"][si, i], sb_b["entropy"][si, i] = h2b, c2b, e2b

            mode_out: dict[str, Any] = {
                "mean_matched_budget_band_a": float(np.mean(budget_a_vals)),
                "mean_matched_budget_band_b": float(np.mean(budget_b_vals)),
                "metrics": {},
            }
            for metric in METRICS:
                base_sa, base_sb = scores_by_scale["l1"]["base_sim"][metric]
                full_sa, full_sb = scores_by_scale["l1"]["full_ref"][metric]
                w_base = _win_vec(base_sa, base_sb)
                m_base = base_sa - base_sb
                dw_full = float(np.mean(_win_vec(full_sa, full_sb) - w_base))
                dm_full = float(np.mean((full_sa - full_sb) - m_base))

                # Per-seed win-rate and margin arrays: (n_s, n_dir)
                wa_seeds = np.where(sa_a[metric] > sb_a[metric], 1.0, np.where(sa_a[metric] == sb_a[metric], 0.5, 0.0))
                wb_seeds = np.where(sa_b[metric] > sb_b[metric], 1.0, np.where(sa_b[metric] == sb_b[metric], 0.5, 0.0))
                ma_seeds = sa_a[metric] - sb_a[metric]
                mb_seeds = sa_b[metric] - sb_b[metric]

                # Seed-averaged per-direction win and margin
                wa_bar = wa_seeds.mean(axis=0)
                wb_bar = wb_seeds.mean(axis=0)
                ma_bar = ma_seeds.mean(axis=0)
                mb_bar = mb_seeds.mean(axis=0)

                dwa = wa_bar - w_base
                dwb = wb_bar - w_base
                dma = ma_bar - m_base
                dmb = mb_bar - m_base

                diff_w = wb_bar - wa_bar
                diff_m = mb_bar - ma_bar

                mode_out["metrics"][metric] = {
                    band_a: {
                        "win_rate": float(wa_bar.mean()),
                        "delta_win_rate": float(dwa.mean()),
                        "delta_win_rate_seed_sd": float(np.std((wa_seeds - w_base[None, :]).mean(axis=1), ddof=1)),
                        "delta_win_rate_ci95_comp": _clustered_bootstrap_ci(dwa, comp_ids),
                        "mean_margin": float(ma_bar.mean()),
                        "delta_margin": float(dma.mean()),
                        "delta_margin_seed_sd": float(np.std((ma_seeds - m_base[None, :]).mean(axis=1), ddof=1)),
                        "delta_margin_ci95_comp": _clustered_bootstrap_ci(dma, comp_ids),
                        "oracle_gap_closed_win_rate": float(dwa.mean() / dw_full) if abs(dw_full) > 1e-12 else None,
                        "oracle_gap_closed_margin": float(dma.mean() / dm_full) if abs(dm_full) > 1e-12 else None,
                    },
                    band_b: {
                        "win_rate": float(wb_bar.mean()),
                        "delta_win_rate": float(dwb.mean()),
                        "delta_win_rate_seed_sd": float(np.std((wb_seeds - w_base[None, :]).mean(axis=1), ddof=1)),
                        "delta_win_rate_ci95_comp": _clustered_bootstrap_ci(dwb, comp_ids),
                        "mean_margin": float(mb_bar.mean()),
                        "delta_margin": float(dmb.mean()),
                        "delta_margin_seed_sd": float(np.std((mb_seeds - m_base[None, :]).mean(axis=1), ddof=1)),
                        "delta_margin_ci95_comp": _clustered_bootstrap_ci(dmb, comp_ids),
                        "oracle_gap_closed_win_rate": float(dwb.mean() / dw_full) if abs(dw_full) > 1e-12 else None,
                        "oracle_gap_closed_margin": float(dmb.mean() / dm_full) if abs(dm_full) > 1e-12 else None,
                    },
                    f"{band_b}_minus_{band_a}": {
                        "delta_win_rate": float(diff_w.mean()),
                        "delta_win_rate_seed_sd": float(np.std((wb_seeds - wa_seeds).mean(axis=1), ddof=1)),
                        "delta_win_rate_ci95_comp": _clustered_bootstrap_ci(diff_w, comp_ids),
                        "delta_margin": float(diff_m.mean()),
                        "delta_margin_seed_sd": float(np.std((mb_seeds - ma_seeds).mean(axis=1), ddof=1)),
                        "delta_margin_ci95_comp": _clustered_bootstrap_ci(diff_m, comp_ids),
                    },
                }
            res_pair[mode] = mode_out
        return res_pair

    matched_budget = {
        "mz_lt_150_vs_mz_ge_150": run_matched_pair("mz", "mz_lt_150", "mz_ge_150"),
        "height_weak_0p5_to_5pct_vs_height_strong_ge_5pct": run_matched_pair(
            "height", "height_weak_0p5_to_5pct", "height_strong_ge_5pct"
        ),
    }

    report = {
        "schema_version": "glacier_region_oracle_v1",
        "elapsed_seconds": round(time.time() - t0, 2),
        "protocol": {
            "cache_dir": str(CACHE_DIR),
            "dev_folds_verified": sorted(ALLOWED_DEV_FOLDS),
            "held_out_overlap": held_out_overlap,
            "non_dev_folds_count": 0,
            "pairing_rule": (
                "Deterministic label-blind pairing over evaluation_pairs.parquet rows with tanimoto >= 0.5 "
                "in canonical (pair_idx, side) order ('a->b', 'b->a'); include every direction where query A "
                "has an independent replicate rep_spectrum (R_A) and rival B has its primary spectrum (R_B); "
                "both candidates use cached GLACIER simulations at (20, 40, 60) eV merged with shipped "
                "ENVEDA_MERGE_WEIGHTS (0.507 / 0.331 / 0.162)."
            ),
            "scoring_rule": (
                "Shipped pipeline.isomer_rank.simulated.spectrum_similarity: precursor cut = precursor_mz - 1.5 Da, "
                "query top 60 peaks >= 0.005 base peak, candidate top 100 peaks, greedy 1-to-1 matching within "
                "max(0.01 Da, 15 ppm); hybrid = 0.50 * cosine + 0.50 * weighted_entropy."
            ),
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "matched_budget_seeds": MATCHED_BUDGET_SEEDS,
            "caveat": (
                "Diagnostic on cached dev close-isomer pairs (534 GNPS timsTOF + 2 Public NP = 536 directions); "
                "no Enveda natural products inference is drawn from GNPS."
            ),
        },
        "duplicate_audit_and_counts": guard_counts,
        "identity_sanity_checks": sanity_checks,
        "coverage_and_replaceable_mass": coverage_stats,
        "primary_l1": primary_l1,
        "sensitivity_base_peak": sensitivity_base_peak,
        "sensitivity_strict_cos_lt_0p99_qa_ra": {
            "n_directions": int(strict_mask_qa_ra.sum()),
            "n_components": int(len(np.unique(comp_ids[strict_mask_qa_ra]))),
            "results": sensitivity_strict_cos_lt_0p99_qa_ra,
        },
        "sensitivity_strict_cos_lt_0p99_all_pairs": {
            "n_directions": int(strict_mask_all.sum()),
            "n_components": int(len(np.unique(comp_ids[strict_mask_all]))),
            "results": sensitivity_strict_cos_lt_0p99_all,
        },
        "matched_budget_controls": matched_budget,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print(f"Wrote {REPORT_PATH} in {report['elapsed_seconds']}s")
    print(f"Post-guard: N={guard_counts['post_guard_directions']} directions, "
          f"{guard_counts['post_guard_unique_molecules']} unique molecules, "
          f"{guard_counts['post_guard_pair_components']} components, "
          f"sources={guard_counts['post_guard_by_source']}")
    print("Sanity checks:", sanity_checks)
    print("\n=== PRIMARY (L1 pre-splice) HYBRID RESULTS ===")
    for arm_name, _ in ARM_SPECS:
        a = primary_l1["hybrid"]["arms"][arm_name]
        cov = coverage_stats[arm_name]["coverage_any"]
        l1m = a.get("mean_replaced_l1_mass", 0.0)
        gap = a["oracle_gap_closed_win_rate"]
        gap_s = f"{gap*100:5.1f}%" if gap is not None else "  n/a"
        print(
            f"  {arm_name:26s} win={a['win_rate']:.4f} d_win={a['delta_win_rate']:+.4f} "
            f"[{a['delta_win_rate_ci95_comp'][0]:+.4f},{a['delta_win_rate_ci95_comp'][1]:+.4f}] "
            f"d_mrg={a['delta_margin']:+.4f} gap_w={gap_s} cov={cov:.3f} l1={l1m:.3f}"
        )


if __name__ == "__main__":
    main()
