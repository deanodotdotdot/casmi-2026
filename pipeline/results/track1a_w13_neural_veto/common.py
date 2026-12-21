"""Diagnostic & 5-fold OOF harness for W13-A1: Zero-Prior Pure-Neural Library Veto & Soft Rank-2 Demotion.

STRICT GUARDRAILS (`library-score-gate-17nov`):
  - NEVER reads `score`, `prior`, `pop`, `npflag`, `npobt`, `analogue`, or `fragment` inside the library guard.
  - Uses ONLY the 4-channel pure-neural `combiner_v2` spectral score (`ranker`, `glacier` with `iceberg` backfill,
    `flare_v1`, `flare_v2`) computed strictly via `scv2.apply_combiner(...)` with `aprior_short=None`.
  - Gates ONLY marginal promotions (`lib_sim in [eff_cutoff, upper_bound)` where `upper_bound = 0.85`);
    leaves `lib_sim >= 0.85` 100% untouched.
  - Zero CASMI reads, zero GPU allocations.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import judge
from pipeline.isomer_rank import combiner, score
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.paths import INPUTS


def compute_pure_neural_scores(
    base: pd.DataFrame,
    molecules: pd.DataFrame,
    channels: Mapping[str, pd.DataFrame],
    spec: Mapping[str, Any],
    ds: str,
    *,
    cube_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute strictly zero-prior 4-channel pure-neural `combiner_v2` scores on `ds`.

    Returns dict with:
      - `mols`: sorted list of molecule IDs
      - `mol_arr`: int64 molecule index per candidate row
      - `short`: int64 indices of shortlisted rows
      - `in_short`: bool mask of shortlisted rows
      - `pure_neural`: float64 array (len = len(sub)); finite on `short`, NaN outside `short`
      - `pure_rank`: int32 1-based rank within each molecule's shortlisted rows (0 if outside `short` or NaN)
      - `pure_zgap`: float64 `(s_i - max_m(s)) / std_m(s)` within each molecule's shortlisted rows (NaN if outside `short` or std <= 1e-12)
      - `pure_raw_gap`: float64 `s_i - max_m(s)` within each molecule's shortlisted rows
    """
    w_ship = combiner.resolve(spec.get("weight_set", judge.ENS4_WEIGHT_SET))
    b_w, c_w = float(w_ship["b"]), float(w_ship["c"])
    cv2_path = judge._resolve_combiner_path(spec.get("combiner_json", str(judge.DEFAULT_COMBINER_V2)), cube_dir=cube_dir)
    cv2_cfg, _ = scv2.load_config(cv2_path)
    # Assert strictly 4 pure-neural channels (zero prior/frag/loss/analogue)
    assert "frag_loss_ana" not in cv2_cfg["channels"], "combiner_v2 must not include frag_loss_ana for pure-neural guard"

    ds_col = base["dataset"].astype(str).to_numpy()
    ds_idx = np.flatnonzero(ds_col == ds)
    sub = base.iloc[ds_idx]
    mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
    mp = {m: i for i, m in enumerate(mols)}
    mol_arr = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
    n_mol = len(mols)
    in_short = sub["in_shortlist"].to_numpy(dtype=bool)
    short = np.flatnonzero(in_short)

    mol_meta_by_id = molecules.set_index(molecules["molecule_id"].astype(str))
    valid_mol_mask = np.array([str(mol_meta_by_id.at[m, "fold"]) != "external_check" for m in mols], dtype=bool)
    rk_col_specs = spec.get("ranker_cols") or [["ranker_ens4", "cos_ens4_zscore_mean"]]
    rk_parts = [judge._resolve_col(channels, base, ref)[ds_idx] for ref in rk_col_specs]
    rk = judge._combine_ranker_parts(rk_parts, mol_arr, n_mol, str(spec.get("ranker_combine", "zscore_mean")), valid_mol_mask=valid_mol_mask)
    gl = judge._resolve_col(channels, base, spec.get("glacier_col"))[ds_idx]
    f1 = judge._resolve_col(channels, base, spec.get("flare_v1_col"))[ds_idx]
    f2 = judge._resolve_col(channels, base, spec.get("flare_v2_col"))[ds_idx]
    ic = judge._resolve_col(channels, base, spec.get("iceberg_col"))[ds_idx]

    regimes = [str(mol_meta_by_id.at[m, "regime"]) for m in mols]
    base_anchor = b_w * np.nan_to_num(rk[short], nan=0.0) + np.where(np.isfinite(gl[short]), c_w * gl[short], 0.0)
    chan_dict = {
        "ranker": rk[short],
        "glacier": gl[short],
        "flare_v1": f1[short],
        "flare_v2": f2[short],
        "iceberg": ic[short],
    }
    # Strictly zero-prior: aprior_short=None, aprior_weight_override=0.0
    new_sp, _ = scv2.apply_combiner(
        cv2_cfg, mol_arr, short, n_mol, chan_dict, base_anchor, regimes,
        aprior_short=None, aprior_weight_override=0.0,
    )

    pure_neural = np.full(len(sub), np.nan, dtype=np.float64)
    pure_neural[short] = new_sp
    pure_rank, pure_zgap, pure_raw_gap = compute_within_mol_neural_stats(mol_arr, n_mol, pure_neural)

    return {
        "mols": mols,
        "mol_arr": mol_arr,
        "n_mol": n_mol,
        "short": short,
        "in_short": in_short,
        "pure_neural": pure_neural,
        "pure_rank": pure_rank,
        "pure_zgap": pure_zgap,
        "pure_raw_gap": pure_raw_gap,
    }


def compute_within_mol_neural_stats(
    mol_arr: np.ndarray,
    n_mol: int,
    pure_neural: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 1-based pure-neural rank, z-score gap `(s - max)/std`, and raw gap `s - max`
    strictly over finite pure-neural entries per molecule (zero prior/score/formula_rank input).

    Rows with non-finite `pure_neural` (outside shortlist) receive `pure_rank = 0`, `pure_zgap = NaN`,
    `pure_raw_gap = NaN` so they are NEVER accidentally penalized for being outside the prior-built shortlist.
    """
    n = len(mol_arr)
    pure_rank = np.zeros(n, dtype=np.int32)
    pure_zgap = np.full(n, np.nan, dtype=np.float64)
    pure_raw_gap = np.full(n, np.nan, dtype=np.float64)
    fin = np.isfinite(pure_neural)
    if not fin.any():
        return pure_rank, pure_zgap, pure_raw_gap

    fin_idx = np.flatnonzero(fin)
    f_mol = mol_arr[fin_idx]
    f_val = pure_neural[fin_idx]
    # Stable sort by (mol ascending, pure_neural descending)
    ord_local = np.lexsort((-f_val, f_mol))
    sorted_idx = fin_idx[ord_local]
    sorted_mol = f_mol[ord_local]
    sorted_val = f_val[ord_local]

    starts = np.searchsorted(sorted_mol, np.arange(n_mol))
    ends = np.r_[starts[1:], len(sorted_mol)]
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        cnt = b - a
        if cnt <= 0:
            continue
        rows_m = sorted_idx[a:b]
        vals_m = sorted_val[a:b]
        pure_rank[rows_m] = np.arange(1, cnt + 1, dtype=np.int32)
        vmax = float(vals_m[0])
        raw_g = vals_m - vmax
        pure_raw_gap[rows_m] = raw_g
        if cnt >= 2:
            sd = float(np.std(vals_m, ddof=0))
            if sd > 1e-12:
                pure_zgap[rows_m] = raw_g / sd
            else:
                pure_zgap[rows_m] = 0.0
        else:
            pure_zgap[rows_m] = 0.0
    return pure_rank, pure_zgap, pure_raw_gap


def order_with_neural_guard(
    mol_arr: np.ndarray,
    n_mol: int,
    tot: np.ndarray,
    frank: np.ndarray,
    lib_sim: np.ndarray | None,
    lib_cut: float | np.ndarray,
    *,
    pure_rank: np.ndarray | None = None,
    pure_zgap: np.ndarray | None = None,
    mode: str = "off",
    marginal_upper: float = 0.85,
    rank_threshold: int | None = None,
    zgap_threshold: float | None = None,
    only_if_in_shortlist: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Order candidates per molecule with optional zero-prior pure-neural library guard.

    Modes:
      - `"off"`: exact `score.order` baseline.
      - `"hard_veto"`: marginal promoted candidates (`eff_cut <= lib_sim < marginal_upper`) that fail
        the pure-neural check (`pure_rank > rank_threshold` or `pure_zgap < -zgap_threshold`) are
        unpromoted (`promoted = False`) and fall back to normal `tot` ordering.
      - `"soft_rank2"`: marginal promoted candidates failing the pure-neural check are moved to a
        demoted tier: when a molecule has NO unvetoed promoted candidate, the top-1 unpromoted candidate
        takes Rank 1 and the demoted marginal promoted candidate(s) immediately follow at Rank 2+
        (ordered by `lib_sim` descending, then `tot` descending), followed by the remaining unpromoted
        candidates. When a molecule ALREADY has >= 1 unvetoed promoted candidate, unvetoed promoted
        candidates take Rank 1+, followed by the demoted marginal promoted candidates, followed by
        unpromoted candidates.

    Returns `(perm, promoted_final, vetoed_mask)`.
    """
    n = len(mol_arr)
    tot_safe = np.nan_to_num(np.asarray(tot, dtype=np.float64), nan=-1e9)
    frank_arr = np.asarray(frank, dtype=np.int64)
    if lib_sim is None or mode == "off":
        perm, prom = score.order(mol_arr, tot_safe, frank_arr, lib_sim, lib_cut)
        return perm, prom, np.zeros(n, dtype=bool)

    lib_arr = np.asarray(lib_sim, dtype=np.float64)
    cut_arr = np.asarray(lib_cut, dtype=np.float64)
    if cut_arr.ndim == 0:
        cut_arr = np.full(n, float(cut_arr), dtype=np.float64)

    base_prom = np.nan_to_num(lib_arr, nan=-np.inf) >= cut_arr
    marginal = base_prom & (lib_arr < float(marginal_upper))

    fail = np.zeros(n, dtype=bool)
    if rank_threshold is not None:
        assert pure_rank is not None
        if only_if_in_shortlist:
            fail |= (pure_rank > 0) & (pure_rank > int(rank_threshold))
        else:
            fail |= (pure_rank == 0) | (pure_rank > int(rank_threshold))
    if zgap_threshold is not None:
        assert pure_zgap is not None
        fin_z = np.isfinite(pure_zgap)
        if only_if_in_shortlist:
            fail |= fin_z & (pure_zgap < -float(zgap_threshold))
        else:
            fail |= (~fin_z) | (pure_zgap < -float(zgap_threshold))

    vetoed = marginal & fail

    if mode == "hard_veto":
        lib_eff = np.where(vetoed, np.nan, lib_arr)
        perm, prom = score.order(mol_arr, tot_safe, frank_arr, lib_eff, cut_arr)
        return perm, prom, vetoed

    if mode == "soft_rank2":
        # Start from exact baseline order of unvetoed-promoted vs unpromoted
        kept_prom = base_prom & (~vetoed)
        # First compute baseline unpromoted order (excluding vetoed and kept_prom)
        rows = np.arange(n, dtype=np.int64)
        # Identify the top-1 unpromoted candidate per molecule when molecule has vetoed & no kept_prom
        # Using exact score.order tie-breaking: (-tot_safe, frank_arr, rows)
        is_unprom = ~base_prom
        # Tier assignment per row:
        #   tier 0: kept_prom (ordered by -lib_arr, -tot_safe, frank, rows)
        #   tier 1: top-1 unpromoted candidate IF molecule has vetoed AND no kept_prom
        #   tier 2: vetoed marginal promoted (ordered by -lib_arr, -tot_safe, frank, rows)
        #   tier 3: remaining unpromoted (ordered by -tot_safe, frank, rows)
        tier = np.full(n, 3, dtype=np.int8)
        tier[kept_prom] = 0
        tier[vetoed] = 2

        if vetoed.any():
            has_vetoed_mol = np.zeros(n_mol, dtype=bool)
            has_vetoed_mol[mol_arr[vetoed]] = True
            has_kept_mol = np.zeros(n_mol, dtype=bool)
            if kept_prom.any():
                has_kept_mol[mol_arr[kept_prom]] = True
            need_top1_mol = has_vetoed_mol & (~has_kept_mol)
            if need_top1_mol.any():
                cand_mask = is_unprom & need_top1_mol[mol_arr]
                if cand_mask.any():
                    c_idx = np.flatnonzero(cand_mask)
                    # Sort by (mol, -tot_safe, frank, row)
                    c_ord = np.lexsort((rows[c_idx], frank_arr[c_idx], -tot_safe[c_idx], mol_arr[c_idx]))
                    c_sorted = c_idx[c_ord]
                    c_mols = mol_arr[c_sorted]
                    first_of_mol = np.r_[True, c_mols[1:] != c_mols[:-1]]
                    top1_rows = c_sorted[first_of_mol]
                    tier[top1_rows] = 1

        # Within tier 0 and tier 2, primary key is -lib_arr; within tier 1 and tier 3, lib_key = 0.0
        lib_key = np.where((tier == 0) | (tier == 2), np.nan_to_num(lib_arr, nan=0.0), 0.0)
        perm = np.lexsort((rows, frank_arr, -tot_safe, -lib_key, tier, mol_arr))
        # Mark kept_prom as promoted (vetoed candidates are demoted, not Rank-1 promoted)
        return perm, kept_prom, vetoed

    raise ValueError(f"Unknown guard mode: {mode!r}")


def rr_from_perm(
    mol_arr: np.ndarray,
    n_mol: int,
    perm: np.ndarray,
    is_ans: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-molecule MRR@25 and 1-based answer place from a permutation."""
    m_ord = mol_arr[perm]
    starts = np.searchsorted(m_ord, np.arange(n_mol))
    rr = np.zeros(n_mol, dtype=np.float64)
    places = np.full(n_mol, 999999, dtype=np.int64)
    ans_pos = np.flatnonzero(is_ans[perm])
    for pos in ans_pos:
        mi = int(m_ord[pos])
        pl = int(pos - starts[mi] + 1)
        if pl < places[mi]:
            places[mi] = pl
    ok = places <= judge.CUT
    rr[ok] = 1.0 / places[ok]
    return rr, places
