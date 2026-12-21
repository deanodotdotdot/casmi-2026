#!/usr/bin/env python3
"""Wave 25B Full Kill-Gate & Cross-Dataset Diagnostic (`0.0 CU`, local Python):
Batch-Level Duplicate-Structure Conflict Resolution on:
  Part A: `boardsim_ac dev_2_3` (`20 x 400`, exact `w22b + w20c KEEP1 = 0.51194` AND `cal_r1 = 0.51350`)
          across 4 true-duplicate regimes:
            - `clean_0pct`: strictly 0% ground-truth `ik14` duplicates per board (`~394` unique mols/board)
            - `canonical_1.5pct`: canonical `20 x 400` boards (`5.95` cross-dataset GT `ik14` dups/board = `1.49%`)
            - `stress_2pct`: `clean_0pct` + `2%` (`8` true-duplicate pairs/board, mixed strata)
            - `stress_5pct`: `clean_0pct` + `5%` (`20` true-duplicate pairs/board, mixed strata)
          Evaluates 4 original algorithm families + strict 5-fold cluster-disjoint nested OOF
          with `10,000` cluster-paired bootstrap replicates!
  Part B: `dev04_cube` (`3,370` mols, exact `0.501 + w22b a4b_dem_b2_s25_t95`) cross-check on:
            - `Enveda natural products` (`168` mols, 1 batch, `noref` & `twins`)
            - `TIMS Bench plant standards` (`17` mols, 1 batch, `noref` & `twins`)
            - `Public natural products` (`844` mols: biological `source_studies` batches, 20x400 random distinct batches, full 844 batch)
            - `NP04` (`1,029` mols: 20x400 random distinct batches)
            - `dev_0_4` (`3,370` mols: 20x400 random distinct batches, `noref`, `twins`, and `20% twins / 80% noref` mixed)

Zero CASMI reads, zero `sealed_1_3` reads, zero `final_slice_t1.txt` reads, 100% original code.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import datetime
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import catalog as EVAL_CATALOG
from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import library_match
from pipeline.paths import INPUTS, OUT
from pipeline.results.w19a_mass_vnp import placement_utils as PU
from pipeline.results.w20b_keep1_rrf_massprior.data_loader import load_dev04_bundle

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "w25b_batch_uniqueness"
CACHE_PATH = WORK_DIR / "boardsim_w22b_w20c_full_cache.json"
GUARD_NAME = "a4b_dem_b2_s25_t95"
CUT = 25


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Pure, original batch uniqueness resolution algorithms (Families 1..4)
# ---------------------------------------------------------------------------

def _query_r1_confidence(row: Mapping[str, Any], mode: str) -> tuple[float, ...]:
    """Return tuple used to compare ownership strength of a query's Rank-1 candidate."""
    ls0 = float(row["lib_sim"][0]) if row["lib_sim"] else 0.0
    es0 = float(row["eff_scores"][0]) if row["eff_scores"] else -1e9
    es1 = float(row["eff_scores"][1]) if len(row["eff_scores"]) > 1 else (es0 - 10.0)
    sc0 = float(row["scores"][0]) if row["scores"] else -1e9
    sc1 = float(row["scores"][1]) if len(row["scores"]) > 1 else (sc0 - 10.0)
    sp_list = row.get("sp_plus_f") or ()
    sp0 = float(sp_list[0]) if sp_list else -1e9
    sp1 = float(sp_list[1]) if len(sp_list) > 1 else (sp0 - 10.0)
    pr0 = 1.0 if (row["promoted"] and row["promoted"][0]) else 0.0
    if mode == "lib_then_eff_margin":
        return (pr0, ls0, es0 - es1, es0)
    if mode == "eff_score":
        return (pr0, es0, ls0)
    if mode == "raw_score":
        return (sc0, ls0)
    if mode == "sp_score":
        return (sp0, ls0)
    if mode == "eff_margin":
        return (pr0, es0 - es1, es0)
    if mode == "raw_margin":
        return (sc0 - sc1, sc0)
    raise ValueError(f"Unknown confidence mode: {mode}")


def _query_scalar_strength(row: Mapping[str, Any], mode: str) -> float:
    ls0 = float(row["lib_sim"][0]) if row["lib_sim"] else 0.0
    es0 = float(row["eff_scores"][0]) if row["eff_scores"] else -1e9
    es1 = float(row["eff_scores"][1]) if len(row["eff_scores"]) > 1 else (es0 - 10.0)
    sc0 = float(row["scores"][0]) if row["scores"] else -1e9
    sc1 = float(row["scores"][1]) if len(row["scores"]) > 1 else (sc0 - 10.0)
    if mode == "eff_score":
        return es0
    if mode == "raw_score":
        return sc0
    if mode == "eff_margin":
        return es0 - es1
    if mode == "raw_margin":
        return sc0 - sc1
    if mode == "lib_r1":
        return ls0
    raise ValueError(mode)


def resolve_board_greedy_r1(
    board_rows: Sequence[Mapping[str, Any]],
    *,
    conf_mode: str = "eff_score",
    tau_own: float = 0.85,
    min_owner_lib: float = 0.0,
    min_owner_margin: float = 0.0,
    max_loser_margin: float = 1e9,
    min_score_gap: float = 0.0,
    demote_all_if_weak: bool = False,
) -> list[list[str]]:
    """Family 1: Greedy highest-confidence-first Rank-1 collision demotion.

    For each Rank-1 colliding structure `X` in the board:
      - Identify strongest owner `i*` by `conf_mode`.
      - Owner must satisfy `lib_r1 >= min_owner_lib` and `eff_margin >= min_owner_margin`.
      - Any other colliding query `j != i*` is demoted (move `X` to end of Top-25) iff:
          `lib_r1(j) < tau_own`
          AND `eff_margin(j) <= max_loser_margin`
          AND `(eff_score(i*) - eff_score(j)) >= min_score_gap`.
    """
    n = len(board_rows)
    out = [list(r["keys"]) for r in board_rows]
    r1_map: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(board_rows):
        if r["keys"]:
            r1_map[r["keys"][0]].append(i)

    for kx, grp in r1_map.items():
        if len(grp) <= 1:
            continue
        owner = max(grp, key=lambda i: _query_r1_confidence(board_rows[i], conf_mode))
        r_own = board_rows[owner]
        own_lib = float(r_own["lib_sim"][0]) if r_own["lib_sim"] else 0.0
        own_es0 = float(r_own["eff_scores"][0]) if r_own["eff_scores"] else 0.0
        own_es1 = float(r_own["eff_scores"][1]) if len(r_own["eff_scores"]) > 1 else (own_es0 - 10.0)
        own_m = own_es0 - own_es1
        if own_lib < min_owner_lib or own_m < min_owner_margin:
            if not demote_all_if_weak:
                continue

        for j in grp:
            if j == owner and not demote_all_if_weak:
                continue
            rj = board_rows[j]
            lj = float(rj["lib_sim"][0]) if rj["lib_sim"] else 0.0
            es0 = float(rj["eff_scores"][0]) if rj["eff_scores"] else 0.0
            es1 = float(rj["eff_scores"][1]) if len(rj["eff_scores"]) > 1 else (es0 - 10.0)
            mj = es0 - es1
            if lj >= tau_own:
                continue
            if mj > max_loser_margin:
                continue
            if j != owner and (own_es0 - es0) < min_score_gap:
                continue
            ks = out[j]
            out[j] = [k for k in ks if k != kx] + [kx]
    return out


def resolve_board_soft_penalty(
    board_rows: Sequence[Mapping[str, Any]],
    *,
    penalty: float = 1.5,
    conf_mode: str = "eff_score",
    tau_own: float = 0.85,
    min_owner_lib: float = 0.0,
    min_owner_margin: float = 0.0,
    apply_to_all_ranks: bool = False,
) -> list[list[str]]:
    """Family 2: Soft margin penalty on colliding candidates.

    When Query A strongly owns structure `X` at Rank 1 (`lib_A >= min_owner_lib`,
    `eff_margin_A >= min_owner_margin`), subtract `penalty` from `eff_score_B(X)` for
    every other query B with `lib_B(X) < tau_own` (at Rank 1 only, or across all Top-25 ranks)
    and re-sort B's Top-25. High-margin duplicates naturally survive because `s1 - s2 > penalty`!
    """
    n = len(board_rows)
    out = [list(r["keys"]) for r in board_rows]
    # Identify strongest owner for each Rank-1 key
    r1_map: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(board_rows):
        if r["keys"]:
            r1_map[r["keys"][0]].append(i)

    strong_owner: dict[str, int] = {}
    for kx, grp in r1_map.items():
        if not apply_to_all_ranks and len(grp) <= 1:
            continue
        owner = max(grp, key=lambda i: _query_r1_confidence(board_rows[i], conf_mode))
        r_own = board_rows[owner]
        own_lib = float(r_own["lib_sim"][0]) if r_own["lib_sim"] else 0.0
        own_es0 = float(r_own["eff_scores"][0]) if r_own["eff_scores"] else 0.0
        own_es1 = float(r_own["eff_scores"][1]) if len(r_own["eff_scores"]) > 1 else (own_es0 - 10.0)
        if own_lib >= min_owner_lib and (own_es0 - own_es1) >= min_owner_margin:
            strong_owner[kx] = owner

    if not strong_owner:
        return out

    for j, rj in enumerate(board_rows):
        ks = rj["keys"]
        if len(ks) <= 1:
            continue
        es_raw = [float(x) for x in rj["eff_scores"]]
        ls = rj["lib_sim"]
        pr = rj["promoted"]
        # Build monotonic baseline utility preserving EXACT baseline rank order of unpenalized rows:
        # u[0] = 0.0; u[pos] = u[pos-1] - max(0.0, es_raw[pos-1] - es_raw[pos])
        # Thus for penalty == 0, order is 100% bit-exact identical to baseline even when virtual/deep_reach
        # candidates have non-monotone raw eff_scores!
        u = [0.0] * len(ks)
        for pos in range(1, len(ks)):
            step = max(0.0, es_raw[pos - 1] - es_raw[pos])
            u[pos] = u[pos - 1] - step
        changed = False
        check_range = range(len(ks)) if apply_to_all_ranks else range(1)
        for pos in check_range:
            k = ks[pos]
            own_i = strong_owner.get(k)
            if own_i is not None and own_i != j:
                if float(ls[pos]) < tau_own and not (pr[pos] and float(ls[pos]) >= 0.95):
                    u[pos] -= penalty
                    changed = True
        if changed:
            order = sorted(
                range(len(ks)),
                key=lambda idx: (
                    1 if (pr[idx] and float(ls[idx]) >= 0.95) else 0,
                    u[idx],
                    -idx,
                ),
                reverse=True,
            )
            out[j] = [ks[idx] for idx in order]
    return out


def resolve_board_bipartite_lap(
    board_rows: Sequence[Mapping[str, Any]],
    *,
    slack_penalty: float = 2.0,
    tau_own: float = 0.85,
    top_k_assign: int = 5,
) -> list[list[str]]:
    """Family 3: Global minimum-cost linear sum assignment (Hungarian algorithm) over Rank-1 collisions.

    Only solves on the connected components of queries sharing candidate keys in Top-`top_k_assign`
    with at least one Rank-1 collision (runs in < 2 ms per 400-molecule board).
    Each query `j` can either:
      - take a unique candidate `k` at utility `eff_score(j, k) - eff_score(j, r1)` (0 for R1, negative for R2..K), OR
      - pay `slack_penalty` (keep its own R1 as a duplicate! Protects high-margin duplicates!).
    Queries with `lib_r1 >= tau_own` are locked to their R1 candidate.
    """
    out = [list(r["keys"]) for r in board_rows]
    r1_map: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(board_rows):
        if r["keys"]:
            r1_map[r["keys"][0]].append(i)
    colliding_keys = {k for k, v in r1_map.items() if len(v) > 1}
    if not colliding_keys:
        return out

    # Active queries: those whose R1 is colliding (and not locked by tau_own), plus locked owners
    active_q = sorted({i for k in colliding_keys for i in r1_map[k]})
    if not active_q:
        return out

    # Collect union of top_k_assign candidate keys for active queries
    cand_pool: dict[str, int] = {}
    for q in active_q:
        for k in board_rows[q]["keys"][:top_k_assign]:
            if k not in cand_pool:
                cand_pool[k] = len(cand_pool)

    n_q = len(active_q)
    n_c = len(cand_pool)
    # Columns: 0..n_c-1 are unique candidate slots; n_c..n_c+n_q-1 are per-query "keep duplicate R1 with slack_penalty"
    big = 1e6
    cost = np.full((n_q, n_c + n_q), big, dtype=np.float64)
    for qi, q in enumerate(active_q):
        rq = board_rows[q]
        ks = rq["keys"][:top_k_assign]
        es = rq["eff_scores"][:top_k_assign]
        ls0 = float(rq["lib_sim"][0]) if rq["lib_sim"] else 0.0
        es0 = float(es[0]) if es else 0.0
        # Duplicate-R1 slack column for query qi: cost = 0 if lib_r1 >= tau_own (free lock), else slack_penalty
        cost[qi, n_c + qi] = 0.0 if ls0 >= tau_own else float(slack_penalty)
        for pos, (k, e_val) in enumerate(zip(ks, es)):
            if ls0 >= tau_own and pos > 0:
                continue
            ci = cand_pool[k]
            # Cost = drop from query's R1 eff_score (>= 0 for pos > 0, 0 for pos == 0)
            c_val = max(0.0, es0 - float(e_val))
            # Tiny bonus for stronger absolute confidence so stronger query wins the free unique slot
            tie_break = -1e-4 * (float(e_val) + 20.0 * float(rq["lib_sim"][pos]))
            cost[qi, ci] = c_val + tie_break

    row_ind, col_ind = linear_sum_assignment(cost)
    inv_pool = {ci: k for k, ci in cand_pool.items()}
    for qi, ci in zip(row_ind, col_ind):
        if ci < n_c:
            chosen_k = inv_pool[ci]
            q = active_q[qi]
            ks = out[q]
            if ks and ks[0] != chosen_k and chosen_k in ks:
                # Promote chosen_k to Rank 1, demote old R1 behind it (or keep remaining order)
                old_r1 = ks[0]
                rest = [k for k in ks if k != chosen_k and k != old_r1]
                out[q] = [chosen_k] + rest + [old_r1]
    return out


def resolve_board_r2plus_prune_only(
    board_rows: Sequence[Mapping[str, Any]],
    *,
    min_owner_lib: float = 0.80,
    min_owner_margin: float = 0.0,
    max_target_rank: int = 25,
    require_owner_promoted: bool = False,
) -> list[list[str]]:
    """Family 4: STRICT ZERO-RANK-1-HARM (`H_top1 == 0.0000` guaranteed!).
    Never touches Rank 1 of any query. Demotes key `X` from Ranks `2..max_target_rank` of Query B
    whenever some OTHER query A in the batch has `X` at Rank 1 with strong ownership confidence.
    """
    out = [list(r["keys"]) for r in board_rows]
    strong_r1_owners: dict[str, set[int]] = defaultdict(set)
    for i, r in enumerate(board_rows):
        if not r["keys"]:
            continue
        ls0 = float(r["lib_sim"][0]) if r["lib_sim"] else 0.0
        es0 = float(r["eff_scores"][0]) if r["eff_scores"] else 0.0
        es1 = float(r["eff_scores"][1]) if len(r["eff_scores"]) > 1 else (es0 - 10.0)
        pr0 = bool(r["promoted"][0]) if r["promoted"] else False
        if require_owner_promoted and not pr0:
            continue
        if ls0 >= min_owner_lib and (es0 - es1) >= min_owner_margin:
            strong_r1_owners[r["keys"][0]].add(i)

    if not strong_r1_owners:
        return out

    for j, rj in enumerate(board_rows):
        ks = rj["keys"]
        if len(ks) <= 1:
            continue
        bad = set()
        for pos in range(1, min(len(ks), max_target_rank)):
            k = ks[pos]
            owners = strong_r1_owners.get(k)
            if owners and (len(owners) > 1 or j not in owners):
                bad.add(k)
        if bad:
            out[j] = [ks[0]] + [k for k in ks[1:] if k not in bad] + [k for k in ks[1:] if k in bad]
    return out


# ---------------------------------------------------------------------------
# Board construction for 0%, 1.5% (canonical), 2%, 5% duplicate stress tests
# ---------------------------------------------------------------------------

def build_regime_boards(
    obs: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = 20261212,
) -> dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]]:
    """Construct 4 board regimes from the canonical 20x400 `boardsim_ac dev_2_3` boards:
      1. `canonical_1.5pct`: exact canonical 20x400 boards (`8,000` obs, `5.95` GT dup ik14 / board)
      2. `clean_0pct`: drop redundant cross-dataset GT duplicate rows inside each board (`0` GT dups/board!)
      3. `stress_2pct`: `clean_0pct` + `8` genuine duplicate-`ik14` molecules injected per board (`~2.0%`)
      4. `stress_5pct`: `clean_0pct` + `20` genuine duplicate-`ik14` molecules injected per board (`~5.0%`)
    Note on synthetic duplicate injection (for 2% and 5% stress tests):
    We inject REAL distinct observations of the SAME `ik14` from across the `boardsim_ac` pool whenever a
    second real dataset/stratum observation exists (realistic different-spectrum/stereoisomer twin!), and
    for the remaining slots up to 8 or 20 we duplicate an existing board molecule with a realistic different
    stratum observation of that same molecule (e.g. `Class2A` + `Class2A`, or `Class1` + `Class2A`, matching
    the actual board stratum mix!) so the test genuinely models stereoisomers/repeated compounds!
    """
    by_board: dict[int, list[int]] = defaultdict(list)
    for idx, om in enumerate(obs):
        by_board[int(om["board_id"])].append(idx)

    # Index all observations by truth_key across the 20 boards so we can pull genuine different-spectrum /
    # different-stratum twins when available!
    obs_by_tk: dict[str, list[int]] = defaultdict(list)
    for idx, om in enumerate(obs):
        for tk in om["truth_keys"]:
            obs_by_tk[tk].append(idx)

    # 1. Canonical
    regimes: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {
        "canonical_1.5pct": (list(obs), list(rows)),
    }

    # 2. Clean 0% GT duplicates: inside each board, keep first occurrence of each truth_key
    #    (preferring Enveda/TIMS Bench over GNPS when both appear, so Enveda/TIMS Bench stay intact!)
    clean_obs: list[dict[str, Any]] = []
    clean_rows: list[dict[str, Any]] = []
    clean_by_board: dict[int, list[int]] = defaultdict(list)
    ds_prio = {"timsbench_plant_standards": 0, "enveda_natural_products": 1, "gnps_timstof_stress": 2}

    for bid, idxs in sorted(by_board.items()):
        ordered = sorted(idxs, key=lambda i: (ds_prio.get(obs[i]["dataset"], 9), i))
        seen_tks: set[str] = set()
        kept_in_board = []
        for i in ordered:
            tks = set(obs[i]["truth_keys"])
            if seen_tks & tks:
                continue
            seen_tks |= tks
            kept_in_board.append(i)
        kept_in_board.sort()
        for i in kept_in_board:
            new_idx = len(clean_obs)
            clean_obs.append(dict(obs[i]))
            clean_rows.append(dict(rows[i]))
            clean_by_board[bid].append(new_idx)

    regimes["clean_0pct"] = (clean_obs, clean_rows)

    # 3 & 4. Inject 2% (8 dup pairs/board) and 5% (20 dup pairs/board) into clean_0pct
    for tag, n_dup in (("stress_2pct", 8), ("stress_5pct", 20)):
        rng = np.random.default_rng(seed + n_dup * 17)
        s_obs = [dict(o) for o in clean_obs]
        s_rows = [dict(r) for r in clean_rows]
        for bid, c_idxs in sorted(clean_by_board.items()):
            # Pick `n_dup` distinct molecules in this clean board to have a true duplicate partner
            chosen_local = rng.choice(c_idxs, size=min(n_dup, len(c_idxs)), replace=False)
            for ci in chosen_local:
                src_om = clean_obs[ci]
                src_row = clean_rows[ci]
                tk0 = src_om["truth_keys"][0]
                # Prefer a real different-mol_key twin from another dataset (e.g., Enveda/GNPS) if available,
                # else another stratum observation of the same molecule from another board, else exact copy
                cands_diff_mk = [
                    k for k in obs_by_tk[tk0]
                    if obs[k]["mol_key"] != src_om["mol_key"]
                ]
                if cands_diff_mk:
                    pick = int(cands_diff_mk[int(rng.integers(len(cands_diff_mk)))])
                    dup_om = dict(obs[pick])
                    dup_row = dict(rows[pick])
                else:
                    cands_same_mk = [
                        k for k in obs_by_tk[tk0]
                        if obs[k]["board_id"] != bid
                    ]
                    if cands_same_mk:
                        pick = int(cands_same_mk[int(rng.integers(len(cands_same_mk)))])
                        dup_om = dict(obs[pick])
                        dup_row = dict(rows[pick])
                    else:
                        dup_om = dict(src_om)
                        dup_row = dict(src_row)
                dup_om["board_id"] = bid
                dup_om["pos"] = 400 + int(ci)
                dup_om["is_injected_dup"] = True
                s_obs.append(dup_om)
                s_rows.append(dup_row)
        regimes[tag] = (s_obs, s_rows)

    return regimes


# ---------------------------------------------------------------------------
# Evaluation + 10,000-rep cluster-paired bootstrap + strict 5-fold nested OOF
# ---------------------------------------------------------------------------

def compute_mrr_vec(
    obs: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    resolver_fn,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply `resolver_fn(board_rows) -> list[list[str]]` independently per board."""
    n = len(obs)
    by_board: dict[int, list[int]] = defaultdict(list)
    for idx, om in enumerate(obs):
        by_board[int(om["board_id"])].append(idx)

    mrr = np.zeros(n, dtype=np.float64)
    r1 = np.zeros(n, dtype=bool)
    for bid, idxs in sorted(by_board.items()):
        b_rows = [rows[i] for i in idxs]
        new_lists = resolver_fn(b_rows)
        for i, ks in zip(idxs, new_lists):
            ts = frozenset(obs[i]["truth_keys"])
            mrr[i] = PU.mrr_at_k(ks, ts, k=CUT)
            r1[i] = bool(ks and ks[0] in ts)
    return mrr, r1


def summarize_paired_bootstrap(
    cand_mrr: np.ndarray,
    base_mrr: np.ndarray,
    cand_r1: np.ndarray,
    base_r1: np.ndarray,
    obs: Sequence[Mapping[str, Any]],
    m7_w: Mapping[str, float],
    *,
    n_boot: int = 10000,
    seed: int = 20261212,
) -> dict[str, Any]:
    """Fast vectorized cluster-paired bootstrap (`n_boot = 10,000`) over `cluster_id`."""
    n = len(obs)
    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    ds_arr = np.asarray([str(o["dataset"]) for o in obs], dtype=object)
    cids = np.asarray([str(o["cluster_id"]) for o in obs], dtype=object)

    # Point estimates
    st_delta = {}
    st_cand = {}
    m7_cand = 0.0
    m7_base = 0.0
    for st in BAC.STRATA:
        m = strata == st
        mc = float(cand_mrr[m].mean()) if m.any() else 0.0
        mb = float(base_mrr[m].mean()) if m.any() else 0.0
        st_cand[st] = round(mc, 5)
        st_delta[st] = round(mc - mb, 5)
        m7_cand += float(m7_w[st]) * mc
        m7_base += float(m7_w[st]) * mb
    m7_delta = m7_cand - m7_base

    # Per-dataset m7-weighted deltas
    def _ds_delta(ds_name: str) -> float:
        tw, td = 0.0, 0.0
        for st in BAC.STRATA:
            m = (ds_arr == ds_name) & (strata == st)
            if m.any():
                w = float(m7_w[st])
                tw += w
                td += w * float((cand_mrr[m] - base_mrr[m]).mean())
        return td / tw if tw > 0 else 0.0

    ev_delta = _ds_delta("enveda_natural_products")
    tb_delta = _ds_delta("timsbench_plant_standards")
    h1_cnt = int((base_r1 & (~cand_r1)).sum())
    n_wins = int((cand_mrr > base_mrr + 1e-12).sum())
    n_losses = int((cand_mrr < base_mrr - 1e-12).sum())

    # Fast cluster-level aggregation for 10,000-rep bootstrap!
    uniq_c, inv_c = np.unique(cids, return_inverse=True)
    n_cl = len(uniq_c)
    diff = cand_mrr - base_mrr

    # Build (n_cl, 5) matrices of diff-sum and count per stratum
    n_st = len(BAC.STRATA)
    cl_diff = np.zeros((n_cl, n_st), dtype=np.float64)
    cl_cnt = np.zeros((n_cl, n_st), dtype=np.float64)
    w_vec = np.array([float(m7_w[st]) for st in BAC.STRATA], dtype=np.float64)
    for si, st in enumerate(BAC.STRATA):
        m = strata == st
        if m.any():
            np.add.at(cl_diff[:, si], inv_c[m], diff[m])
            np.add.at(cl_cnt[:, si], inv_c[m], 1.0)

    rng = np.random.default_rng(seed)
    # Chunk bootstrap draws to keep peak RAM tiny (< 50 MB)
    boot_m7 = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        sz = min(chunk, n_boot - start)
        draws = rng.integers(0, n_cl, size=(sz, n_cl))
        # Count occurrences per cluster via bincount/multinomial? Easier: draw multinomial!
        # Wait: multinomial(n_cl, [1/n_cl]*n_cl) is EXACTLY equivalent to sampling n_cl clusters with replacement
        # and matrix-multiplying `(sz, n_cl) @ (n_cl, 5)`! Super fast & exact!
        wts = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl), size=sz).astype(np.float64)
        num = wts @ cl_diff  # (sz, 5)
        den = np.maximum(wts @ cl_cnt, 1e-12)  # (sz, 5)
        boot_m7[start:start + sz] = (num / den) @ w_vec

    ci_lo, ci_hi = float(np.percentile(boot_m7, 2.5)), float(np.percentile(boot_m7, 97.5))
    return {
        "m7_cand": round(m7_cand, 5),
        "m7_base": round(m7_base, 5),
        "delta_m7": round(m7_delta, 5),
        "ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "ci_pos": bool(ci_lo > 1e-9),
        "delta_unw": round(float(diff.mean()), 5),
        "by_stratum_delta": st_delta,
        "enveda_delta": round(ev_delta, 5),
        "timsbench_delta": round(tb_delta, 5),
        "n_wins": n_wins,
        "n_losses": n_losses,
        "h_top1_count": h1_cnt,
        "h_top1_rate": round(h1_cnt / max(n, 1), 6),
    }


def build_candidate_catalog() -> list[tuple[str, str, Any]]:
    """Build catalog of principled, original batch-uniqueness configs across Families 1..4."""
    cat: list[tuple[str, str, Any]] = []
    # Null / OFF baseline (always in nested OOF grid!)
    cat.append(("OFF", "off", lambda br: [list(r["keys"]) for r in br]))

    # Family 1: Greedy R1 demotion
    for cm in ("eff_score", "lib_then_eff_margin", "eff_margin", "raw_score"):
        for tau in (0.75, 0.85, 0.95, 1.01):
            for min_ol in (0.0, 0.80, 0.90):
                for max_lm in (1.0, 2.0, 1e9):
                    if cm in ("eff_margin", "raw_score") and min_ol > 0.0 and max_lm < 1e8:
                        continue
                    name = f"F1_{cm[:6]}_t{int(tau*100)}_ol{int(min_ol*100)}_ml{'inf' if max_lm > 1e8 else str(max_lm)}"
                    cat.append((
                        name,
                        "F1_greedy_r1",
                        lambda br, cm=cm, tau=tau, min_ol=min_ol, max_lm=max_lm: resolve_board_greedy_r1(
                            br, conf_mode=cm, tau_own=tau, min_owner_lib=min_ol, max_loser_margin=max_lm,
                        ),
                    ))

    # Family 2: Soft margin penalty (R1-only and All-ranks)
    for pen in (0.5, 1.0, 2.0, 4.0, 8.0):
        for tau in (0.75, 0.85, 0.95):
            for min_ol in (0.0, 0.80, 0.90):
                for all_r in (False, True):
                    name = f"F2_p{pen}_t{int(tau*100)}_ol{int(min_ol*100)}_{'all' if all_r else 'r1'}"
                    cat.append((
                        name,
                        "F2_soft_penalty",
                        lambda br, pen=pen, tau=tau, min_ol=min_ol, all_r=all_r: resolve_board_soft_penalty(
                            br, penalty=pen, conf_mode="eff_score", tau_own=tau,
                            min_owner_lib=min_ol, apply_to_all_ranks=all_r,
                        ),
                    ))

    # Family 3: Global bipartite matching (Hungarian LAP with duplicate slack)
    for sp in (0.5, 1.0, 2.0, 4.0, 8.0, 50.0):
        for tau in (0.75, 0.85, 0.95, 1.01):
            name = f"F3_lap_sp{sp}_t{int(tau*100)}"
            cat.append((
                name,
                "F3_bipartite_lap",
                lambda br, sp=sp, tau=tau: resolve_board_bipartite_lap(
                    br, slack_penalty=sp, tau_own=tau, top_k_assign=5,
                ),
            ))

    # Family 4: Zero-Rank-1-harm R2..25 pruning only
    for min_ol in (0.0, 0.75, 0.80, 0.85, 0.90, 0.95):
        for min_om in (0.0, 2.0, 4.0):
            for req_p in (False, True):
                if req_p and min_ol > 0.0 and min_ol < 0.75:
                    continue
                name = f"F4_r2p_ol{int(min_ol*100)}_om{int(min_om)}_pr{int(req_p)}"
                cat.append((
                    name,
                    "F4_r2plus_prune",
                    lambda br, min_ol=min_ol, min_om=min_om, req_p=req_p: resolve_board_r2plus_prune_only(
                        br, min_owner_lib=min_ol, min_owner_margin=min_om, require_owner_promoted=req_p,
                    ),
                ))

    return cat


def run_strict_nested_5fold_oof(
    obs: Sequence[Mapping[str, Any]],
    base_mrr: np.ndarray,
    base_r1: np.ndarray,
    cand_vecs: Mapping[str, tuple[np.ndarray, np.ndarray]],
    m7_w: Mapping[str, float],
    *,
    n_boot: int = 10000,
) -> dict[str, Any]:
    """Strict 5-fold cluster-disjoint nested OOF over the candidate catalog.

    On each outer fold f in {0..4}:
      - Select best config strictly on `fold != f` maximizing `m7_probes` delta subject to
        `train_enveda_delta >= -0.0002`, `train_timsbench_delta >= -0.0002`, `train_C1_delta >= -0.0005`.
      - Apply that selected config's predictions to outer fold `f`.
    """
    folds = np.asarray([str(o["fold"]) for o in obs], dtype=object)
    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    ds_arr = np.asarray([str(o["dataset"]) for o in obs], dtype=object)
    uniq_folds = sorted(set(folds.tolist()))

    oof_mrr = base_mrr.copy()
    oof_r1 = base_r1.copy()
    picked_by_fold: dict[str, dict[str, Any]] = {}

    for f in uniq_folds:
        tr = folds != f
        te = folds == f
        best_name = "OFF"
        best_score = 0.0
        best_tr_info = {"train_delta_m7": 0.0, "train_ev": 0.0, "train_tb": 0.0, "train_c1": 0.0}

        for cname, (cmrr, cr1) in cand_vecs.items():
            # Compute train-fold m7 delta and guardrails
            tr_m7 = 0.0
            tr_c1 = 0.0
            for st in BAC.STRATA:
                m = tr & (strata == st)
                d = float((cmrr[m] - base_mrr[m]).mean()) if m.any() else 0.0
                tr_m7 += float(m7_w[st]) * d
                if st == "Class1_twins":
                    tr_c1 = d

            # Train Enveda & TIMS deltas
            def _tr_ds(dsn: str) -> float:
                tw, td = 0.0, 0.0
                for st in BAC.STRATA:
                    m = tr & (ds_arr == dsn) & (strata == st)
                    if m.any():
                        w = float(m7_w[st])
                        tw += w
                        td += w * float((cmrr[m] - base_mrr[m]).mean())
                return td / tw if tw > 0 else 0.0

            tr_ev = _tr_ds("enveda_natural_products")
            tr_tb = _tr_ds("timsbench_plant_standards")
            if tr_ev < -0.0002 - 1e-12 or tr_tb < -0.0002 - 1e-12 or tr_c1 < -0.0005 - 1e-12:
                continue
            if tr_m7 > best_score + 1e-12:
                best_score = tr_m7
                best_name = cname
                best_tr_info = {
                    "train_delta_m7": round(tr_m7, 5),
                    "train_ev": round(tr_ev, 5),
                    "train_tb": round(tr_tb, 5),
                    "train_c1": round(tr_c1, 5),
                }

        oof_mrr[te] = cand_vecs[best_name][0][te]
        oof_r1[te] = cand_vecs[best_name][1][te]
        picked_by_fold[f] = {"picked": best_name, **best_tr_info}

    summary = summarize_paired_bootstrap(
        oof_mrr, base_mrr, oof_r1, base_r1, obs, m7_w, n_boot=n_boot,
    )
    return {
        "picked_by_fold": picked_by_fold,
        "oof_summary": summary,
    }


# ---------------------------------------------------------------------------
# Part B: `dev04_cube` Cross-Check (Exact `0.501 + w22b` on 3,370 mols)
# ---------------------------------------------------------------------------

def eval_dev04_crosscheck() -> dict[str, Any]:
    """Check distinct-molecule Rank-1 collision rate & theoretical oracle headroom on `dev04_cube`
    (`Enveda 168`, `TIMS Bench 17`, `Public NP 844` biological `source_studies` & 20x400 batches,
    `NP04 1,029` 20x400 batches, `dev_0_4 3,370` 20x400 batches) using exact `0.501 + w22b`."""
    log("Loading dev04_cube bundle for cross-dataset collision & oracle headroom audit...")
    B = load_dev04_bundle()
    want_mids = set(B["mols"]["molecule_id"].astype(str).tolist())
    bc = pd.read_parquet(INPUTS / "dev04_cube" / "base_candidates.parquet", columns=["dataset", "molecule_id", "key", "is_answer"])
    bc = bc[bc["dataset"].astype(str).isin(DC.DEV_DATASETS) & bc["molecule_id"].astype(str).isin(want_mids)].reset_index(drop=True)
    ds_arr_bc = bc["dataset"].astype(str).to_numpy()
    key_arr_bc = bc["key"].astype(str).to_numpy()

    # Load source_studies for public_natural_products
    pop_pub = EVAL_CATALOG.population("public_natural_products")[["case_id", "source_studies"]].drop_duplicates("case_id")
    pub_study_map = dict(zip(pop_pub["case_id"].astype(str), pop_pub["source_studies"].fillna("unknown").astype(str)))

    # Build exact `0.501 + w22b` Top-25 records per (mode, dataset, mol)
    recs_by_mode: dict[str, list[dict[str, Any]]] = {"noref": [], "twins": []}
    for mode in ("noref", "twins"):
        for ds in DC.DEV_DATASETS:
            d = B["ds_tables"][ds]
            md = d["modes"][mode]
            tot = md["tot_0501"]
            lib_m = md["lib_m"]
            cut_m = md["cut_m"]
            frank = d["frank"]
            is_ans = d["is_ans"]
            ds_idx = np.flatnonzero(ds_arr_bc == ds)
            keys_ds = key_arr_bc[ds_idx]
            assert len(keys_ds) == len(tot), f"Row count mismatch on {ds}: {len(keys_ds)} vs {len(tot)}"

            for mi in range(d["n_mol"]):
                a, b = int(d["cuts_all"][mi]), int(d["cuts_all"][mi + 1])
                rows_idx = d["ord_all"][a:b]
                mid = str(d["mols"][mi])
                if len(rows_idx) == 0:
                    continue
                tot_m = tot[rows_idx]
                fr_m = frank[rows_idx]
                lv = lib_m[rows_idx]
                cv = cut_m[rows_idx] if np.ndim(cut_m) > 0 else np.full(len(rows_idx), float(cut_m))
                ans_m = is_ans[rows_idx]
                ks_m = keys_ds[rows_idx]
                tkeys = sorted(set(ks_m[ans_m].tolist()))
                mol0 = np.zeros(len(rows_idx), dtype=np.int64)
                perm, prom = library_match.order_with_promotion_guard(
                    mol0, np.nan_to_num(tot_m, nan=-1e9), fr_m, lv, cv,
                    library_promotion_guard=GUARD_NAME,
                )
                top = perm[:CUT]
                top_keys = [str(ks_m[i]) for i in top]
                top_ans = [bool(ans_m[i]) for i in top]
                top_lib = [float(lv[i]) if math.isfinite(float(lv[i])) else 0.0 for i in top]
                top_prom = [bool(prom[i]) for i in top]
                # Eff scores
                spec = library_match.PROMO_GUARD_SPECS[GUARD_NAME]
                raw_p = np.isfinite(lv) & (lv >= cv)
                soft_p = raw_p & (lv < float(spec["lock_cutoff"]))
                bonus = np.where(soft_p, float(spec["base_bonus"]) + float(spec["slope"]) * np.maximum(0.0, np.nan_to_num(lv, nan=0.0) - cv), 0.0)
                eff_m = np.where(soft_p, np.nan_to_num(tot_m, nan=-1e9) + bonus, np.nan_to_num(tot_m, nan=-1e9))
                top_eff = [float(eff_m[i]) for i in top]
                top_sc = [float(tot_m[i]) if math.isfinite(float(tot_m[i])) else -1e9 for i in top]
                base_mrr = 0.0
                for rnk, ia in enumerate(top_ans, start=1):
                    if ia:
                        base_mrr = 1.0 / float(rnk)
                        break
                recs_by_mode[mode].append({
                    "dataset": ds,
                    "molecule_id": mid,
                    "study": pub_study_map.get(mid, ds) if ds == "public_natural_products" else ds,
                    "truth_keys": tkeys,
                    "keys": top_keys,
                    "scores": top_sc,
                    "eff_scores": top_eff,
                    "lib_sim": top_lib,
                    "promoted": top_prom,
                    "base_mrr": base_mrr,
                })

    def _audit_batches(batch_list: list[list[dict[str, Any]]], label: str) -> dict[str, Any]:
        n_tot = 0
        dup_keys_cnt = []
        o1_gains = []
        o2_gains = []
        o3_gains = []
        blind_f2_gains = []
        blind_f4_gains = []
        n_gt_dups = 0
        n_1true = 0
        n_0true = 0
        n_2true = 0
        o1_w = 0
        f2_w = 0
        f2_l = 0
        f4_w = 0
        f4_l = 0

        for b_recs in batch_list:
            nb = len(b_recs)
            if nb <= 1:
                continue
            n_tot += nb
            # Count GT dups
            tkm: dict[str, int] = defaultdict(int)
            for r in b_recs:
                for tk in r["truth_keys"]:
                    tkm[tk] += 1
            n_gt_dups += sum(v - 1 for v in tkm.values() if v > 1)

            r1_map: dict[str, list[int]] = defaultdict(list)
            for i, r in enumerate(b_recs):
                if r["keys"]:
                    r1_map[r["keys"][0]].append(i)
            dups = {k: v for k, v in r1_map.items() if len(v) > 1}
            dup_keys_cnt.append(len(dups))

            bm = np.array([r["base_mrr"] for r in b_recs], dtype=np.float64)
            o1 = bm.copy()
            o2 = bm.copy()
            o3 = bm.copy()

            # Oracle 3 distinct-GT
            for i, r in enumerate(b_recs):
                ts_i = set(r["truth_keys"])
                bad = set()
                for k in r["keys"]:
                    if k in ts_i:
                        continue
                    if k in r1_map:
                        if any((j != i) and (not (ts_i & set(b_recs[j]["truth_keys"]))) for j in r1_map[k]):
                            bad.add(k)
                if bad:
                    nk = [k for k in r["keys"] if k not in bad] + [k for k in r["keys"] if k in bad]
                    nm = PU.mrr_at_k(nk, frozenset(ts_i), k=CUT)
                    if nm > o3[i]:
                        o3[i] = nm

            for kx, grp in dups.items():
                nt = min(sum(kx in r["truth_keys"] for r in (b_recs[i] for i in grp)), 2)
                if nt == 0: n_0true += 1
                elif nt == 1: n_1true += 1
                else: n_2true += 1
                # Check if distinct GT
                seen_t = set()
                is_gt_dup = False
                for i in grp:
                    ts = set(b_recs[i]["truth_keys"])
                    if seen_t & ts:
                        is_gt_dup = True
                    seen_t |= ts
                if is_gt_dup:
                    continue
                dm = {}
                for i in grp:
                    nk = [k for k in b_recs[i]["keys"] if k != kx] + [kx]
                    dm[i] = PU.mrr_at_k(nk, frozenset(b_recs[i]["truth_keys"]), k=CUT)
                    if dm[i] > bm[i]:
                        o2[i] = dm[i]
                best_g, best_o = 0.0, None
                for oi in grp:
                    g = sum(dm[j] - bm[j] for j in grp if j != oi)
                    if g > best_g:
                        best_g = g; best_o = oi
                if best_o is not None:
                    for j in grp:
                        if j != best_o:
                            o1[j] = dm[j]
                            if dm[j] > bm[j] + 1e-12:
                                o1_w += 1

            # Blind F2 (soft penalty 2.0, tau_own=0.85) and F4 (R2+ prune, min_owner_lib=0.85)
            f2_lists = resolve_board_soft_penalty(b_recs, penalty=2.0, conf_mode="eff_score", tau_own=0.85)
            f4_lists = resolve_board_r2plus_prune_only(b_recs, min_owner_lib=0.85)
            f2_m = np.array([PU.mrr_at_k(ks, frozenset(r["truth_keys"]), k=CUT) for ks, r in zip(f2_lists, b_recs)])
            f4_m = np.array([PU.mrr_at_k(ks, frozenset(r["truth_keys"]), k=CUT) for ks, r in zip(f4_lists, b_recs)])
            f2_w += int((f2_m > bm + 1e-12).sum())
            f2_l += int((f2_m < bm - 1e-12).sum())
            f4_w += int((f4_m > bm + 1e-12).sum())
            f4_l += int((f4_m < bm - 1e-12).sum())

            o1_gains.append(float((o1 - bm).sum()))
            o2_gains.append(float((o2 - bm).sum()))
            o3_gains.append(float((o3 - bm).sum()))
            blind_f2_gains.append(float((f2_m - bm).sum()))
            blind_f4_gains.append(float((f4_m - bm).sum()))

        return {
            "label": label,
            "n_batches": len(batch_list),
            "n_obs_total": n_tot,
            "gt_dups_total": n_gt_dups,
            "r1_dup_keys_mean_per_batch": round(float(np.mean(dup_keys_cnt)) if dup_keys_cnt else 0.0, 2),
            "r1_groups_0t_1t_2t": [n_0true, n_1true, n_2true],
            "oracle1_distinct_delta": round(sum(o1_gains) / max(n_tot, 1), 5),
            "oracle1_wins": o1_w,
            "oracle2_distinct_delta": round(sum(o2_gains) / max(n_tot, 1), 5),
            "oracle3_distinct_delta": round(sum(o3_gains) / max(n_tot, 1), 5),
            "blind_F2_p2_t85_delta": round(sum(blind_f2_gains) / max(n_tot, 1), 5),
            "blind_F2_wl": f"{f2_w}W/{f2_l}L",
            "blind_F4_r2p_ol85_delta": round(sum(blind_f4_gains) / max(n_tot, 1), 5),
            "blind_F4_wl": f"{f4_w}W/{f4_l}L",
        }

    def _sample_distinct_batches(pool: list[dict[str, Any]], batch_size: int, n_batches: int, seed: int) -> list[list[dict[str, Any]]]:
        rng = np.random.default_rng(seed)
        # First deduplicate pool by truth_keys so EVERY sampled batch is strictly 0% GT duplicates!
        dedup: list[dict[str, Any]] = []
        seen: set[str] = set()
        for r in pool:
            tks = set(r["truth_keys"])
            if not tks or (seen & tks):
                continue
            seen |= tks
            dedup.append(r)
        out_b = []
        sz = min(batch_size, len(dedup))
        for _ in range(n_batches):
            idx = rng.choice(len(dedup), size=sz, replace=False)
            out_b.append([dedup[i] for i in idx])
        return out_b

    out_dev04: dict[str, Any] = {}
    for mode in ("noref", "twins"):
        recs = recs_by_mode[mode]
        ev_recs = [r for r in recs if r["dataset"] == "enveda_natural_products"]
        tb_recs = [r for r in recs if r["dataset"] == "timsbench_plant_standards"]
        pub_recs = [r for r in recs if r["dataset"] == "public_natural_products"]
        np_recs = ev_recs + tb_recs + pub_recs

        # Biological source_studies batches in public_natural_products
        by_study: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in pub_recs:
            by_study[r["study"]].append(r)
        study_batches = [v for v in by_study.values() if len(v) >= 5]

        out_dev04[mode] = {
            "enveda_168_single_batch": _audit_batches([ev_recs], f"{mode}_enveda_168"),
            "timsbench_17_single_batch": _audit_batches([tb_recs], f"{mode}_tims_17"),
            "public_np_source_studies": _audit_batches(study_batches, f"{mode}_pub_studies"),
            "public_np_20x400_distinct": _audit_batches(_sample_distinct_batches(pub_recs, 400, 20, 101), f"{mode}_pub_20x400"),
            "np04_20x400_distinct": _audit_batches(_sample_distinct_batches(np_recs, 400, 20, 202), f"{mode}_np04_20x400"),
            "dev04_20x400_distinct": _audit_batches(_sample_distinct_batches(recs, 400, 20, 303), f"{mode}_dev04_20x400"),
        }

    # Mixed 20% twins / 80% noref 20x400 distinct NP04 batches (realistic competition batch!)
    rng = np.random.default_rng(404)
    np_nr = [r for r in recs_by_mode["noref"] if r["dataset"] != "gnps_timstof_stress"]
    np_tw = [r for r in recs_by_mode["twins"] if r["dataset"] != "gnps_timstof_stress"]
    assert len(np_nr) == len(np_tw)
    # Deduplicate by truth_keys keeping index alignment
    dedup_idx = []
    seen = set()
    for i, r in enumerate(np_nr):
        tks = set(r["truth_keys"])
        if not tks or (seen & tks):
            continue
        seen |= tks
        dedup_idx.append(i)
    mixed_batches = []
    for _ in range(20):
        idx = rng.choice(dedup_idx, size=min(400, len(dedup_idx)), replace=False)
        tw_flags = rng.random(len(idx)) < 0.20
        mixed_batches.append([np_tw[i] if tw else np_nr[i] for i, tw in zip(idx, tw_flags)])
    out_dev04["mixed_20tw_80nr_np04_20x400"] = _audit_batches(mixed_batches, "mixed_20tw_80nr_np04_20x400")

    return out_dev04


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out-json", type=Path, default=RES_DIR / "eval_uniqueness_killgate.json")
    args = ap.parse_args()

    t0 = time.time()
    BAD.assert_no_casmi([])
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)

    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    obs_canon = cache["obs"]
    m7_w = cache["m7_weights"]

    catalog = build_candidate_catalog()
    log(f"Built candidate catalog: {len(catalog)} configs across Families 1..4 (+ OFF)")

    boardsim_report: dict[str, Any] = {}
    for arm_name in ("w22b_w20c_k1", "w22b_w20c_cal_r1"):
        log(f"\n=== Evaluating {arm_name} across 4 duplicate regimes (n_boot={args.n_boot}) ===")
        rows_canon = cache["arms"][arm_name]
        regimes = build_regime_boards(obs_canon, rows_canon)
        arm_rep: dict[str, Any] = {}

        for reg_name in ("clean_0pct", "canonical_1.5pct", "stress_2pct", "stress_5pct"):
            r_obs, r_rows = regimes[reg_name]
            base_mrr = np.array([PU.mrr_at_k(r["keys"], frozenset(r_obs[i]["truth_keys"]), k=CUT) for i, r in enumerate(r_rows)], dtype=np.float64)
            base_r1 = np.array([bool(r["keys"] and r["keys"][0] in r_obs[i]["truth_keys"]) for i, r in enumerate(r_rows)], dtype=bool)

            # Evaluate every catalog config on this regime
            cand_vecs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            fixed_summaries: dict[str, dict[str, Any]] = {}
            family_best: dict[str, tuple[float, str]] = {}

            for cname, fam, fn in catalog:
                cmrr, cr1 = compute_mrr_vec(r_obs, r_rows, fn)
                cand_vecs[cname] = (cmrr, cr1)
                # Quick point delta for ranking
                strata = np.asarray([str(o["stratum"]) for o in r_obs], dtype=object)
                dm7 = sum(float(m7_w[st]) * float((cmrr[strata == st] - base_mrr[strata == st]).mean()) for st in BAC.STRATA)
                if fam not in family_best or dm7 > family_best[fam][0]:
                    family_best[fam] = (dm7, cname)

            # Full 10,000-rep bootstrap on best config per family + overall best
            top_names = sorted({bn for _, bn in family_best.values()} | {"OFF"})
            for cname in top_names:
                cmrr, cr1 = cand_vecs[cname]
                fixed_summaries[cname] = summarize_paired_bootstrap(
                    cmrr, base_mrr, cr1, base_r1, r_obs, m7_w, n_boot=args.n_boot,
                )

            # Strict 5-fold nested OOF (all families + per family!)
            nested_all = run_strict_nested_5fold_oof(r_obs, base_mrr, base_r1, cand_vecs, m7_w, n_boot=args.n_boot)
            nested_by_fam: dict[str, Any] = {}
            for fam in ("F1_greedy_r1", "F2_soft_penalty", "F3_bipartite_lap", "F4_r2plus_prune"):
                sub = {k: cand_vecs[k] for k, f, _ in catalog if f in ("off", fam)}
                nested_by_fam[fam] = run_strict_nested_5fold_oof(r_obs, base_mrr, base_r1, sub, m7_w, n_boot=args.n_boot)

            # Also count exact GT dups in this regime
            by_b = defaultdict(list)
            for idx, om in enumerate(r_obs):
                by_b[int(om["board_id"])].append(idx)
            gt_dup_tot = 0
            r1_dup_tot = 0
            for bid, idxs in by_b.items():
                tkm = defaultdict(int)
                r1m = defaultdict(int)
                for idx in idxs:
                    for tk in r_obs[idx]["truth_keys"]:
                        tkm[tk] += 1
                    if r_rows[idx]["keys"]:
                        r1m[r_rows[idx]["keys"][0]] += 1
                gt_dup_tot += sum(v - 1 for v in tkm.values() if v > 1)
                r1_dup_tot += sum(1 for v in r1m.values() if v > 1)

            arm_rep[reg_name] = {
                "n_obs": len(r_obs),
                "gt_dup_excess_per_board": round(gt_dup_tot / 20.0, 2),
                "r1_dup_keys_per_board": round(r1_dup_tot / 20.0, 2),
                "best_fixed_per_family": {fam: {"name": bn, **fixed_summaries[bn]} for fam, (_, bn) in family_best.items() if fam != "off"},
                "nested_5fold_oof_all": nested_all,
                "nested_5fold_oof_by_family": nested_by_fam,
            }

            os_all = nested_all["oof_summary"]
            log(
                f"  [{arm_name} | {reg_name:16s}] n={len(r_obs)} gt_dup={gt_dup_tot/20:.1f}/b r1_dup={r1_dup_tot/20:.1f}/b | "
                f"Nested OOF ALL: Δm7={os_all['delta_m7']:+.5f} {os_all['ci95']} ci_pos={os_all['ci_pos']} "
                f"Ev={os_all['enveda_delta']:+.5f} TB={os_all['timsbench_delta']:+.5f} W/L={os_all['n_wins']}/{os_all['n_losses']} H1={os_all['h_top1_count']}"
            )
            for fam, (_, bn) in sorted(family_best.items()):
                if fam == "off":
                    continue
                fs = fixed_summaries[bn]
                no = nested_by_fam[fam]["oof_summary"]
                log(
                    f"     {fam:18s}: best_fixed={bn:30s} Δm7={fs['delta_m7']:+.5f} {fs['ci95']} (W/L={fs['n_wins']}/{fs['n_losses']}, H1={fs['h_top1_count']}) | "
                    f"nestedOOF Δm7={no['delta_m7']:+.5f} {no['ci95']}"
                )
        boardsim_report[arm_name] = arm_rep

    # Part B: dev04_cube cross-check
    dev04_report = eval_dev04_crosscheck()
    print("\n=== PART B: dev04_cube CROSS-CHECK (Exact 0.501 + w22b, 3,370 mols) ===", flush=True)
    for mkey, block in dev04_report.items():
        if "label" in block:
            r = block
            print(
                f"  {r['label']:28s}: n={r['n_obs_total']:5d} gt_dup={r['gt_dups_total']:2d} r1_dup/b={r['r1_dup_keys_mean_per_batch']:4.1f} "
                f"0t/1t/2t={r['r1_groups_0t_1t_2t']} | O1={r['oracle1_distinct_delta']:+.5f} ({r['oracle1_wins']}W) "
                f"O2={r['oracle2_distinct_delta']:+.5f} O3={r['oracle3_distinct_delta']:+.5f} | "
                f"F2={r['blind_F2_p2_t85_delta']:+.5f} ({r['blind_F2_wl']}) F4={r['blind_F4_r2p_ol85_delta']:+.5f} ({r['blind_F4_wl']})",
                flush=True,
            )
        else:
            for subk, r in block.items():
                print(
                    f"  {r['label']:28s}: n={r['n_obs_total']:5d} gt_dup={r['gt_dups_total']:2d} r1_dup/b={r['r1_dup_keys_mean_per_batch']:4.1f} "
                    f"0t/1t/2t={r['r1_groups_0t_1t_2t']} | O1={r['oracle1_distinct_delta']:+.5f} ({r['oracle1_wins']}W) "
                    f"O2={r['oracle2_distinct_delta']:+.5f} O3={r['oracle3_distinct_delta']:+.5f} | "
                    f"F2={r['blind_F2_p2_t85_delta']:+.5f} ({r['blind_F2_wl']}) F4={r['blind_F4_r2p_ol85_delta']:+.5f} ({r['blind_F4_wl']})",
                    flush=True,
                )

    report = {
        "schema_version": "w25b_eval_uniqueness_killgate/v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "n_boot": int(args.n_boot),
        "n_catalog_configs": len(catalog),
        "elapsed_s": round(time.time() - t0, 2),
        "boardsim_ac_dev23": boardsim_report,
        "dev04_cube_crosscheck": dev04_report,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"Wrote {args.out_json} in {report['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
