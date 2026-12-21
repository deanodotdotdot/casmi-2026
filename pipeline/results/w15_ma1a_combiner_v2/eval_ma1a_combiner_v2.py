"""0-CU Nested 5-Fold OOF Evaluation of MA-1A-Joint-Rxn Inside `combiner_v2` on `dev04_cube_dev`.

Tests unlocking `MA-1A-Joint-Rxn` INSIDE `combiner_v2` (leaving `raw_ana`, `raw_frag_v2`,
`raw_loss_v2`, `prior`, and `formula` 100% untouched and unshrunk, with exact `stdR == 1.0`,
`0%` prior shrinkage, and `w >= 0` on all spectral channels) anchored on the exact clean `0.492`
baseline (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`: `W13-C1 v2` uniform `w = 0.015`,
`h1_frac = 0.25`, NO `T08`, NO `T35`).

HARD GUARDRAILS:
- 0.0 CU local CPU only.
- ZERO CASMI reads (`casmi_files_read == 0`), ZERO `external_check` rows, ZERO `sealed_1_3` reads.
- ZERO `candidate_index_flags.parquet` reads outside `boardsim_ac` (`dev_pubchem_only` comes from
  the cube's full `index.arrow`-derived `molecules["pubchem_only"]`).
- `timsbench_plant_standards` (17 mols) is excluded from every fitting fold (100% zero-shot holdout).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import combiner as rank_combiner  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.results.track1a_library_v2.t1a_v2_cube_hook import apply_t1a_v2_library  # noqa: E402
from pipeline.subformula_ranker import scorer as SR_SCORER  # noqa: E402

DEFAULT_CUBE = Path("/home/dean/mass-spec-6-513da9-ma1a-joint-rxn/build/w15_ma1a_lite/eval/dev04_cube_dev")
DEFAULT_MA1A_SCORES = Path("/home/dean/mass-spec-6-513da9-ma1a-joint-rxn/build/w15_ma1a_lite/eval/ma1a_dev_scores.parquet")
DEFAULT_W13C1_SHIPPED_SCORES = Path("/home/dean/mass-spec/build/w13c1_subformula_v2/w13c1_v2_dev04_scores.parquet")
DEFAULT_SHIPPED_CV2 = ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json"

REPORT_SLICES: tuple[str, ...] = (
    "enveda_0_4",
    "timsbench",
    "public_np_0_4",
    "np_0_4",
    "np_cho",
    "np_chno",
    "np_annotated",
    "np_pubchem_only",
    "dev_pubchem_only",
    "gnps_0_4",
    "dev_0_4",
    "np_light_le348",
    "np_heavy_gt348",
)
MODES: tuple[str, ...] = ("noref", "twins", "nolib")
N_BOOT = 10000
BOOT_SEED = 20261207


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _zscore_per_mol(vals: np.ndarray, mol_short: np.ndarray, n_molecules: int) -> np.ndarray:
    """Finite-safe per-molecule z-score over shortlisted rows matching `SR_SCORER._zscore_1d`."""
    v = np.asarray(vals, dtype=np.float64)
    m = np.asarray(mol_short, dtype=np.int64)
    out = np.zeros(len(v), dtype=np.float64)
    fin = np.isfinite(v)
    if not fin.any():
        return out
    order = np.argsort(m, kind="mergesort")
    ms = m[order]
    starts = np.searchsorted(ms, np.arange(n_molecules))
    ends = np.r_[starts[1:], len(order)]
    for mi in range(n_molecules):
        a, b = int(starts[mi]), int(ends[mi])
        if b - a < 2:
            continue
        idx = order[a:b]
        out[idx] = SR_SCORER._zscore_1d(v[idx])
    return out


# ---------------------------------------------------------------------------
# Extended `combiner_v2` fit/apply (strict parity with `spectral_combiner_v2.py`
# without editing production `ALLOWED_CHANNELS` during this 0-CU study)
# ---------------------------------------------------------------------------

def compute_channel_stats_ext(
    mol_short: np.ndarray,
    n_molecules: int,
    channels: list[str],
    channel_values: Mapping[str, np.ndarray],
    valid_mol_mask: np.ndarray | None = None,
) -> tuple[dict[str, float], np.ndarray]:
    """Exact parity mirror of `scv2.compute_channel_stats` supporting arbitrary channel names."""
    m = np.asarray(mol_short, dtype=np.int64)
    k = len(channels)
    scales: dict[str, float] = {}
    centered: list[np.ndarray] = []
    has_list: list[np.ndarray] = []
    row_valid = np.ones(len(m), dtype=bool) if valid_mol_mask is None else np.asarray(valid_mol_mask, dtype=bool)[m]

    for ch in channels:
        arr = np.asarray(channel_values[ch], dtype=np.float64)
        filled, mol_has = scv2.fill_channel_within_mol_min(arr, m, n_molecules)
        sc = scv2.mean_within_mol_std(
            filled,
            m,
            n_molecules,
            valid_mol_mask=(mol_has if valid_mol_mask is None else (mol_has & valid_mol_mask)),
        )
        if not np.isfinite(sc) or sc <= 1e-12:
            sc = 1.0
        scales[ch] = float(sc)
        cnt = np.bincount(m, minlength=n_molecules).astype(np.float64)
        mean = np.bincount(m, weights=filled, minlength=n_molecules) / np.maximum(cnt, 1.0)
        z_c = (filled - mean[m]) / sc
        centered.append(z_c)
        has_list.append(mol_has[m] & row_valid)

    corr = np.eye(k, dtype=np.float64)
    for i in range(k):
        for j in range(i + 1, k):
            ok = has_list[i] & has_list[j]
            if int(ok.sum()) >= 10:
                xi = centered[i][ok]
                xj = centered[j][ok]
                ni = float(np.linalg.norm(xi))
                nj = float(np.linalg.norm(xj))
                if ni > 1e-12 and nj > 1e-12:
                    c_ij = float(np.clip(np.dot(xi, xj) / (ni * nj), -0.99, 0.99))
                    corr[i, j] = corr[j, i] = c_ij
    eigvals, eigvecs = np.linalg.eigh(corr)
    if float(eigvals.min()) < 1e-4:
        eigvals = np.maximum(eigvals, 1e-4)
        corr = (eigvecs * eigvals) @ eigvecs.T
        d = np.sqrt(np.maximum(np.diag(corr), 1e-12))
        corr = corr / np.outer(d, d)
        np.fill_diagonal(corr, 1.0)
    return scales, corr


def fit_combiner_ext(
    mol_short: np.ndarray,
    n_molecules: int,
    channels: list[str],
    channel_values: Mapping[str, np.ndarray],
    target_std_ref: np.ndarray,
    frozen_prior_formula_short: np.ndarray,
    is_answer_short: np.ndarray,
    regimes: list[str],
    train_mol_mask: np.ndarray,
    *,
    mol_sample_weights: np.ndarray,
    l2_prior_lambda: float = 0.02,
    iceberg_backfill_into_glacier: bool = True,
    iceberg_backfill_scale: float = 1.0,
    fixed_weights: Mapping[str, float] | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Exact parity mirror of `scv2.fit_combiner_v2(family='linear_vp')`, supporting arbitrary
    channel names (`ma1a`, `ma1a_h2`, `ma1a_h1`) and optional fixed simplex weights (zero-refit)."""
    m = np.asarray(mol_short, dtype=np.int64)
    tr_mask = np.asarray(train_mol_mask, dtype=bool)
    ref_sp = np.asarray(target_std_ref, dtype=np.float64)
    frozen_pf = np.asarray(frozen_prior_formula_short, dtype=np.float64)
    ans = np.asarray(is_answer_short, dtype=bool)
    k = len(channels)

    ch_map = dict(channel_values)
    if (
        iceberg_backfill_into_glacier
        and "glacier" in ch_map
        and ch_map["glacier"] is not None
        and ch_map.get("iceberg") is not None
    ):
        ch_map["glacier"] = scv2.prepare_glacier_with_backfill(
            ch_map["glacier"],
            ch_map["iceberg"],
            backfill=True,
            backfill_scale=iceberg_backfill_scale,
        )

    scales, corr = compute_channel_stats_ext(m, n_molecules, channels, ch_map, valid_mol_mask=tr_mask)
    target_std = scv2.mean_within_mol_std(ref_sp, m, n_molecules, valid_mol_mask=tr_mask)
    if not np.isfinite(target_std) or target_std <= 1e-12:
        raise ValueError(f"invalid target_std {target_std}")

    z_mat = np.zeros((len(m), k), dtype=np.float64)
    mol_has_mat = np.zeros((n_molecules, k), dtype=bool)
    for ci, ch in enumerate(channels):
        filled, mol_has = scv2.fill_channel_within_mol_min(ch_map[ch], m, n_molecules)
        z_mat[:, ci] = filled / float(scales[ch])
        mol_has_mat[:, ci] = mol_has

    if fixed_weights is not None:
        w_vec = np.array([float(fixed_weights[ch]) for ch in channels], dtype=np.float64)
        assert (w_vec >= 0.0).all() and abs(float(w_vec.sum()) - 1.0) < 1e-9
        w_global = w_vec
    else:
        mw = np.where(tr_mask, np.asarray(mol_sample_weights, dtype=np.float64), 0.0)
        grp_rows, grp_ans, grp_w = scv2._precompute_mol_groups(m, ans, mw)
        uniform_w = np.full(k, 1.0 / k, dtype=np.float64)
        res_g = minimize(
            scv2._listwise_loss_and_grad,
            x0=np.zeros(k, dtype=np.float64),
            args=(z_mat, frozen_pf, grp_rows, grp_ans, grp_w, target_std, uniform_w, float(l2_prior_lambda)),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 200, "ftol": 1e-9},
        )
        u_g = res_g.x - float(np.max(res_g.x))
        w_global = np.exp(u_g)
        w_global = w_global / float(np.sum(w_global))
        assert (w_global >= 0.0).all()

    global_w_dict = {ch: float(w_global[ci]) for ci, ch in enumerate(channels)}
    raw_g_unscaled, scored_g, _ = scv2._raw_combine_unscaled(
        channels,
        z_mat,
        mol_has_mat,
        m,
        regimes,
        {r: global_w_dict for r in scv2.REGIMES},
        {r: 1.0 for r in scv2.REGIMES},
        corr,
    )
    emp_std_g = scv2.mean_within_mol_std(raw_g_unscaled, m, n_molecules, valid_mol_mask=(tr_mask & scored_g))
    global_renorm = float(target_std / emp_std_g) if (np.isfinite(emp_std_g) and emp_std_g > 1e-12) else float(target_std)

    return {
        "format_version": scv2.FORMAT_VERSION,
        "family": "linear_vp",
        "channels": list(channels),
        "channel_scales": scales,
        "channel_corr": corr.tolist(),
        "target_spectral_std": float(target_std),
        "global_weights": global_w_dict,
        "global_renorm": float(global_renorm),
        "regime_weights": {r: dict(global_w_dict) for r in scv2.REGIMES},
        "regime_renorm": {r: float(global_renorm) for r in scv2.REGIMES},
        "preserve_shortlist_mean": True,
        "iceberg_backfill_into_glacier": bool(iceberg_backfill_into_glacier),
        "iceberg_backfill_scale": float(iceberg_backfill_scale),
        "aprior_weight": 0.0,
        "provenance": dict(provenance or {}),
    }


def apply_combiner_ext(
    cfg: Mapping[str, Any],
    mol_short: np.ndarray,
    n_molecules: int,
    channel_values: Mapping[str, np.ndarray],
    base_spectral_short: np.ndarray,
    regimes: list[str],
    *,
    per_mol_std_ref: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact parity mirror of `scv2.apply_combiner` over shortlist rows (`short = arange(n_short)`)."""
    s_mol = np.asarray(mol_short, dtype=np.int64)
    n_short = len(s_mol)
    base_sp = np.asarray(base_spectral_short, dtype=np.float64)
    channels = list(cfg["channels"])
    scales = cfg["channel_scales"]
    corr = np.asarray(cfg["channel_corr"], dtype=np.float64)
    k = len(channels)

    ch_map = dict(channel_values)
    if (
        cfg.get("iceberg_backfill_into_glacier", False)
        and "glacier" in ch_map
        and ch_map["glacier"] is not None
        and ch_map.get("iceberg") is not None
    ):
        ch_map["glacier"] = scv2.prepare_glacier_with_backfill(
            ch_map["glacier"],
            ch_map["iceberg"],
            backfill=True,
            backfill_scale=float(cfg.get("iceberg_backfill_scale", 1.0)),
        )

    z_mat = np.zeros((n_short, k), dtype=np.float64)
    mol_has_mat = np.zeros((n_molecules, k), dtype=bool)
    for ci, ch in enumerate(channels):
        raw_arr = ch_map.get(ch)
        if raw_arr is None:
            continue
        filled, mol_has = scv2.fill_channel_within_mol_min(np.asarray(raw_arr, dtype=np.float64), s_mol, n_molecules)
        z_mat[:, ci] = filled / float(scales[ch])
        mol_has_mat[:, ci] = mol_has

    raw_new, mol_scored, mol_missing_ch = scv2._raw_combine_unscaled(
        channels,
        z_mat,
        mol_has_mat,
        s_mol,
        regimes,
        cfg["regime_weights"],
        cfg["regime_renorm"],
        corr,
    )
    mol_has_sl = np.bincount(s_mol, minlength=n_molecules) > 0
    mol_apply = mol_has_sl & mol_scored
    apply_mask = mol_apply[s_mol]

    out = base_sp.copy()
    if apply_mask.any():
        am_mol = s_mol[apply_mask]
        am_raw = raw_new[apply_mask]
        am_base = base_sp[apply_mask]
        if cfg.get("preserve_shortlist_mean", True):
            cnt = np.bincount(am_mol, minlength=n_molecules)
            denom = np.maximum(cnt, 1).astype(np.float64)
            mean_base = np.bincount(am_mol, weights=np.nan_to_num(am_base, nan=0.0), minlength=n_molecules) / denom
            mean_raw = np.bincount(am_mol, weights=am_raw, minlength=n_molecules) / denom
            new_vals = am_raw + (mean_base - mean_raw)[am_mol]
        else:
            new_vals = am_raw
        out[apply_mask] = new_vals

    # Optional strict per-molecule variance lock (diagnostic arm)
    if per_mol_std_ref is not None:
        ref_arr = np.asarray(per_mol_std_ref, dtype=np.float64)
        order = np.argsort(s_mol, kind="mergesort")
        ms = s_mol[order]
        starts = np.searchsorted(ms, np.arange(n_molecules))
        ends = np.r_[starts[1:], len(order)]
        for mi in range(n_molecules):
            a, b = int(starts[mi]), int(ends[mi])
            if b - a < 2 or not mol_apply[mi]:
                continue
            idx = order[a:b]
            sd_ref = float(np.std(ref_arr[idx]))
            sd_new = float(np.std(out[idx]))
            if sd_ref > 1e-12 and sd_new > 1e-12:
                mu = float(np.mean(out[idx]))
                out[idx] = mu + (out[idx] - mu) * (sd_ref / sd_new)

    std_new = scv2.mean_within_mol_std(out, s_mol, n_molecules, valid_mol_mask=mol_apply)
    return out, {
        "molecules_combined": int(mol_apply.sum()),
        "molecules_missing_channel": int((mol_apply & mol_missing_ch).sum()),
        "mean_std_new": float(std_new),
    }


def _compute_ice_bf_scale(g_arr: np.ndarray, ice_arr: np.ndarray, s_mol: np.ndarray, n_mol: int, tr_m: np.ndarray) -> float:
    g_s = scv2.mean_within_mol_std(g_arr, s_mol, n_mol, valid_mol_mask=tr_m)
    i_s = scv2.mean_within_mol_std(ice_arr, s_mol, n_mol, valid_mol_mask=tr_m)
    return float(g_s / max(i_s, 1e-8)) if (np.isfinite(g_s) and np.isfinite(i_s) and g_s > 0.0) else 1.0


def _paired_boot(cand: np.ndarray, base: np.ndarray, *, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict[str, Any]:
    a = np.nan_to_num(np.asarray(cand, dtype=np.float64), nan=0.0)
    b = np.nan_to_num(np.asarray(base, dtype=np.float64), nan=0.0)
    diff = a - b
    n = len(diff)
    if n == 0:
        return {"n": 0, "base": 0.0, "cand": 0.0, "diff": 0.0, "diff_unrounded": 0.0, "ci95": [0.0, 0.0], "better": 0, "worse": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "n": int(n),
        "base": round(float(b.mean()), 4),
        "cand": round(float(a.mean()), 4),
        "diff": round(float(diff.mean()), 4),
        "diff_unrounded": float(diff.mean()),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "better": int((diff > 1e-12).sum()),
        "worse": int((diff < -1e-12).sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cube-dir", type=Path, default=DEFAULT_CUBE)
    ap.add_argument("--ma1a-scores", type=Path, default=DEFAULT_MA1A_SCORES)
    ap.add_argument("--w13c1-scores", type=Path, default=DEFAULT_W13C1_SHIPPED_SCORES)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load dev-only cube copy and verify hard CASMI / fold lock
    _log(f"Loading dev-only cube: {args.cube_dir}")
    _, mols, base, chans = DC.load_cube(
        args.cube_dir,
        channels=["ranker_ens4", "glacier_v2", "iceberg_backfill", "flare_v1_v2", "lib_t1a"],
    )
    ds_set = set(mols["dataset"].astype(str).unique().tolist())
    fold_set = set(mols["fold"].astype(str).unique().tolist())
    assert ds_set <= set(DC.DEV_DATASETS), f"Forbidden dataset in dev cube: {ds_set}"
    assert fold_set <= {"0", "1", "2", "3", "4"}, f"Unexpected folds in dev cube: {fold_set}"
    mols = mols.reset_index(drop=True)
    mids_all = mols["molecule_id"].astype(str).tolist()
    mid_to_i = {m: i for i, m in enumerate(mids_all)}
    n_mol = len(mids_all)
    _log(f"Loaded {n_mol} molecules ({ds_set}), {len(base):,} candidate rows, {int(base['in_shortlist'].sum()):,} shortlist rows")

    # 2. Load & strictly key-align MA-1A-Joint-Rxn and shipped W13-C1 v2 scores (ZERO positional slicing!)
    ma1a_df = pq.read_table(args.ma1a_scores, columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"]).to_pandas()
    w13_df = pq.read_table(args.w13c1_scores, columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"]).to_pandas()
    assert set(ma1a_df["dataset"].astype(str).unique()) <= set(DC.DEV_DATASETS)
    w13_df = w13_df[w13_df["dataset"].astype(str).isin(DC.DEV_DATASETS)].copy()

    sl_mask = base["in_shortlist"].to_numpy(dtype=bool)
    sl_idx_global = np.flatnonzero(sl_mask)
    sl = base.loc[
        sl_mask,
        ["dataset", "molecule_id", "key", "orig_row", "prior", "formula_llr_fix3", "raw_frag_v2", "raw_loss_v2", "raw_ana", "is_answer"],
    ].reset_index(drop=True)
    sl["ranker"] = chans["ranker_ens4"]["cos_ens4_zscore_mean"].to_numpy(np.float64)[sl_mask]
    sl["glacier"] = chans["glacier_v2"]["g2_hybrid"].to_numpy(np.float64)[sl_mask]
    sl["iceberg"] = chans["iceberg_backfill"]["iceberg_hybrid"].to_numpy(np.float64)[sl_mask]
    sl["flare_v1"] = chans["flare_v1_v2"]["flare_v1_score_legacy"].to_numpy(np.float64)[sl_mask]
    sl["flare_v2"] = chans["flare_v1_v2"]["flare_v2_score_fe"].to_numpy(np.float64)[sl_mask]

    sl = sl.merge(
        ma1a_df.rename(columns={"h2": "ma1a_h2", "h1_bce": "ma1a_h1"}),
        on=["dataset", "molecule_id", "key", "orig_row"],
        how="left",
        validate="one_to_one",
    )
    sl = sl.merge(
        w13_df.rename(columns={"h2": "w13_h2", "h1_bce": "w13_h1"}),
        on=["dataset", "molecule_id", "key", "orig_row"],
        how="left",
        validate="one_to_one",
    )
    assert len(sl) == len(sl_idx_global)
    assert np.isfinite(sl["ma1a_h2"]).all() and np.isfinite(sl["ma1a_h1"]).all(), "Missing MA-1A shortlist scores"
    assert np.isfinite(sl["w13_h2"]).all() and np.isfinite(sl["w13_h1"]).all(), "Missing shipped W13-C1 shortlist scores"
    _log(f"Verified 100.0% 1:1 key alignment for MA-1A ({len(sl):,}) and W13-C1 v2 ({len(sl):,})")

    # 3. Compute exact shipped `combiner_v2` scores + verify bit-exact parity of `apply_combiner_ext`
    cv2_ship, cv2_ship_sha = scv2.load_config(DEFAULT_SHIPPED_CV2)
    w_ship = rank_combiner.resolve(J.ENS4_WEIGHT_SET)
    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w, l_w, an_w = float(w_ship["f"]), max(0.0, float(w_ship["l"])), float(w_ship["an"])

    s_mol = sl["molecule_id"].astype(str).map(mid_to_i).to_numpy(np.int64)
    regimes = mols["regime"].astype(str).tolist()
    prior_sl = np.nan_to_num(sl["prior"].to_numpy(np.float64), nan=0.0)
    fllr_sl = np.nan_to_num(sl["formula_llr_fix3"].to_numpy(np.float64), nan=0.0)
    fla_sl = (
        f_w * np.nan_to_num(sl["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
        + l_w * np.nan_to_num(sl["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
        + an_w * np.nan_to_num(sl["raw_ana"].to_numpy(np.float64), nan=0.0)
    )
    # Frozen offset during combiner_v2 fitting: prior + formula + fla (100% frozen & unshrunk!)
    frozen_pf_sl = prior_sl + a_w * fllr_sl + fla_sl
    ans_sl = sl["is_answer"].to_numpy(dtype=bool)

    rk_sl = sl["ranker"].to_numpy(np.float64)
    gl_sl = sl["glacier"].to_numpy(np.float64)
    ic_sl = sl["iceberg"].to_numpy(np.float64)
    f1_sl = sl["flare_v1"].to_numpy(np.float64)
    f2_sl = sl["flare_v2"].to_numpy(np.float64)
    ma_h2 = sl["ma1a_h2"].to_numpy(np.float64)
    ma_h1 = sl["ma1a_h1"].to_numpy(np.float64)
    w13_h2 = sl["w13_h2"].to_numpy(np.float64)
    w13_h1 = sl["w13_h1"].to_numpy(np.float64)

    base_anchor = b_w * np.nan_to_num(rk_sl, nan=0.0) + np.where(np.isfinite(gl_sl), c_w * gl_sl, 0.0)
    base_chans = {"ranker": rk_sl, "glacier": gl_sl, "flare_v1": f1_sl, "flare_v2": f2_sl, "iceberg": ic_sl}
    sp_ship_ref, _ = scv2.apply_combiner(
        cv2_ship, s_mol, np.arange(len(sl), dtype=np.int64), n_mol, base_chans, base_anchor, regimes
    )
    sp_ship_ext, _ = apply_combiner_ext(cv2_ship, s_mol, n_mol, base_chans, base_anchor, regimes)
    parity_err = float(np.max(np.abs(sp_ship_ref - sp_ship_ext)))
    assert parity_err < 1e-12, f"apply_combiner_ext parity failed: {parity_err}"
    _log(f"Parity verified: max|scv2.apply_combiner - apply_combiner_ext| = {parity_err:.3e}")

    # Exact 0.492 baseline neural spectral score: shipped combiner_v2 + W13-C1 v2 uniform w=0.015, h1_frac=0.25 (NO T08!)
    z_w13_h2 = _zscore_per_mol(w13_h2, s_mol, n_mol)
    z_w13_h1 = _zscore_per_mol(w13_h1, s_mol, n_mol)
    sp_0492, w13_blend_info = SR_SCORER.apply_variance_locked_blend(
        sp_ship_ref, z_w13_h2, z_w13_h1, s_mol, n_mol, weight=0.015, h1_frac=0.25
    )
    assert float(w13_blend_info["max_abs_std_ratio_err"]) < 1e-9
    _log(f"0.492 exact baseline ready (W13-C1 v2 uniform w=0.015, h1=0.25, stdR={w13_blend_info['mean_std_ratio']:.8f})")

    # Precompute per-molecule z-scored MA-1A h2/h1 for optional mol-z h1_frac=0.25 arm
    z_ma_h2 = _zscore_per_mol(ma_h2, s_mol, n_mol)
    z_ma_h1 = _zscore_per_mol(ma_h1, s_mol, n_mol)
    ma_h25_molz = 0.75 * z_ma_h2 + 0.25 * z_ma_h1

    # 4. Fold masks and exact Wave D NP-balanced sample weights (timsbench 100% excluded from training!)
    fold_strs = mols["fold"].astype(str).to_numpy()
    ds_mols = mols["dataset"].astype(str).to_numpy()
    is_tb = ds_mols == "timsbench_plant_standards"
    is_fit_elig = ~is_tb  # Enveda + Public NP + GNPS across folds 0-4; timsbench 100% zero-shot holdout!
    is_np_fit = is_fit_elig & np.isin(ds_mols, DC.NP_DATASETS)
    is_gnps_fit = is_fit_elig & (~np.isin(ds_mols, DC.NP_DATASETS))
    mol_weights = np.where(is_np_fit, 0.65 / float(is_np_fit.sum()), np.where(is_gnps_fit, 0.35 / float(is_gnps_fit.sum()), 0.0))

    # 5. Helper to build an OOF arm (5-fold nested OOF on enveda/public_np/gnps + zero-shot full-fit on timsbench)
    def run_oof_arm(
        arm_name: str,
        *,
        channels: list[str],
        ma1a_mode: str = "h0",  # "h0" | "h25_global" | "h25_molz" | "split_h2_h1"
        fixed_weights: Mapping[str, float] | None = None,
        per_mol_std_lock: bool = False,
        l2_lambda: float = 0.02,
    ) -> dict[str, Any]:
        oof_sp = sp_ship_ref.copy()
        fold_cfgs: dict[str, Any] = {}

        def _build_ch_dict(tr_mask: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, float]]:
            ch = dict(base_chans)
            meta_h: dict[str, float] = {}
            if ma1a_mode == "h0":
                ch["ma1a"] = ma_h2
            elif ma1a_mode == "h25_global":
                s2 = scv2.mean_within_mol_std(ma_h2, s_mol, n_mol, valid_mol_mask=tr_mask)
                s1 = scv2.mean_within_mol_std(ma_h1, s_mol, n_mol, valid_mol_mask=tr_mask)
                ch["ma1a"] = 0.75 * (ma_h2 / s2) + 0.25 * (ma_h1 / s1)
                meta_h = {"ma1a_h2_scale": float(s2), "ma1a_h1_scale": float(s1), "h1_frac": 0.25}
            elif ma1a_mode == "h25_molz":
                ch["ma1a"] = ma_h25_molz
                meta_h = {"h1_frac": 0.25, "head_blend": "per_mol_zscore"}
            elif ma1a_mode == "split_h2_h1":
                ch["ma1a_h2"] = ma_h2
                ch["ma1a_h1"] = ma_h1
            else:
                raise ValueError(f"unknown ma1a_mode {ma1a_mode!r}")
            return ch, meta_h

        for fid in ("0", "1", "2", "3", "4"):
            val_m = (fold_strs == fid) & (~is_tb)
            tr_m = is_fit_elig & (fold_strs != fid)
            ch_f, meta_h = _build_ch_dict(tr_m)
            bf_sc = _compute_ice_bf_scale(gl_sl, ic_sl, s_mol, n_mol, tr_m)
            f_cfg = fit_combiner_ext(
                s_mol,
                n_mol,
                channels,
                ch_f,
                sp_ship_ref,
                frozen_pf_sl,
                ans_sl,
                regimes,
                tr_m,
                mol_sample_weights=mol_weights,
                l2_prior_lambda=l2_lambda,
                iceberg_backfill_into_glacier=True,
                iceberg_backfill_scale=bf_sc,
                fixed_weights=fixed_weights,
                provenance={"arm": arm_name, "fold_held_out": fid, "ma1a_mode": ma1a_mode, **meta_h},
            )
            pred_sp, _ = apply_combiner_ext(
                f_cfg,
                s_mol,
                n_mol,
                ch_f,
                base_anchor,
                regimes,
                per_mol_std_ref=(sp_ship_ref if per_mol_std_lock else None),
            )
            val_rows = val_m[s_mol]
            oof_sp[val_rows] = pred_sp[val_rows]
            fold_cfgs[fid] = f_cfg

        # Full dev fit (enveda + public_np + gnps folds 0-4; timsbench 100% excluded!)
        ch_full, meta_h_full = _build_ch_dict(is_fit_elig)
        bf_full = _compute_ice_bf_scale(gl_sl, ic_sl, s_mol, n_mol, is_fit_elig)
        full_cfg = fit_combiner_ext(
            s_mol,
            n_mol,
            channels,
            ch_full,
            sp_ship_ref,
            frozen_pf_sl,
            ans_sl,
            regimes,
            is_fit_elig,
            mol_sample_weights=mol_weights,
            l2_prior_lambda=l2_lambda,
            iceberg_backfill_into_glacier=True,
            iceberg_backfill_scale=bf_full,
            fixed_weights=fixed_weights,
            provenance={"arm": arm_name, "fold_held_out": "none_full_dev_excl_timsbench", "ma1a_mode": ma1a_mode, **meta_h_full},
        )
        full_sp, _ = apply_combiner_ext(
            full_cfg,
            s_mol,
            n_mol,
            ch_full,
            base_anchor,
            regimes,
            per_mol_std_ref=(sp_ship_ref if per_mol_std_lock else None),
        )
        # Timsbench receives strictly zero-shot full-fit predictions (never seen during fitting!)
        tb_rows = is_tb[s_mol]
        oof_sp[tb_rows] = full_sp[tb_rows]

        # Audit std ratios (overall & per-dataset & per-molecule)
        std_ship_all = scv2.mean_within_mol_std(sp_ship_ref, s_mol, n_mol)
        std_oof_all = scv2.mean_within_mol_std(oof_sp, s_mol, n_mol)
        per_ds_std_ratio: dict[str, float] = {}
        for dsn in DC.DEV_DATASETS:
            md = ds_mols == dsn
            s_old = scv2.mean_within_mol_std(sp_ship_ref, s_mol, n_mol, valid_mol_mask=md)
            s_new = scv2.mean_within_mol_std(oof_sp, s_mol, n_mol, valid_mol_mask=md)
            per_ds_std_ratio[dsn] = round(float(s_new / s_old), 5)
        pm_old = scv2.per_molecule_std(sp_ship_ref, s_mol, n_mol)
        pm_new = scv2.per_molecule_std(oof_sp, s_mol, n_mol)
        ok_pm = np.isfinite(pm_old) & (pm_old > 1e-12) & np.isfinite(pm_new)
        pm_rat = pm_new[ok_pm] / pm_old[ok_pm]

        fold_w_summary = {
            ch: {
                "full": round(float(full_cfg["global_weights"][ch]), 5),
                "fold_mean": round(float(np.mean([fold_cfgs[f]["global_weights"][ch] for f in ("0", "1", "2", "3", "4")])), 5),
                "fold_std": round(float(np.std([fold_cfgs[f]["global_weights"][ch] for f in ("0", "1", "2", "3", "4")])), 5),
                "folds": [round(float(fold_cfgs[f]["global_weights"][ch]), 5) for f in ("0", "1", "2", "3", "4")],
            }
            for ch in channels
        }
        return {
            "name": arm_name,
            "channels": list(channels),
            "ma1a_mode": ma1a_mode,
            "per_mol_std_lock": bool(per_mol_std_lock),
            "oof_sp": oof_sp,
            "full_cfg": full_cfg,
            "fold_cfgs": fold_cfgs,
            "weight_summary": fold_w_summary,
            "std_audit": {
                "mean_std_ship": round(float(std_ship_all), 6),
                "mean_std_oof": round(float(std_oof_all), 6),
                "global_std_ratio": round(float(std_oof_all / std_ship_all), 6),
                "shrinkage_pct": round(float(100.0 * (1.0 - std_oof_all / std_ship_all)), 4),
                "per_dataset_std_ratio": per_ds_std_ratio,
                "per_mol_ratio_p10_p50_p90": [round(float(x), 4) for x in np.quantile(pm_rat, [0.10, 0.50, 0.90])],
            },
        }

    # Build all arms!
    gw_ship = cv2_ship["global_weights"]
    base3_sum = float(gw_ship["ranker"] + gw_ship["glacier"] + gw_ship["flare_v2"])
    w_zerorefit = {
        "ranker": float(gw_ship["ranker"]),
        "glacier": float(gw_ship["glacier"]),
        "flare_v2": float(gw_ship["flare_v2"]),
        "ma1a": float(gw_ship["flare_v1"]),
    }
    # Normalize sum to exact 1.0 (floating-point cleanup)
    s_zr = sum(w_zerorefit.values())
    w_zerorefit = {k: v / s_zr for k, v in w_zerorefit.items()}

    arm_specs: list[tuple[str, dict[str, Any]]] = [
        # Zero-refit controls (hand flare_v1's exact 18.17% weight to MA-1A, zero optimization!)
        ("swap_fl1_zerorefit_h0", dict(channels=["ranker", "glacier", "flare_v2", "ma1a"], ma1a_mode="h0", fixed_weights=w_zerorefit)),
        ("swap_fl1_zerorefit_h25", dict(channels=["ranker", "glacier", "flare_v2", "ma1a"], ma1a_mode="h25_global", fixed_weights=w_zerorefit)),
        # Main Arm A: Direct 4-channel swap (drop flare_v1, add ma1a) via nested 5-fold OOF
        ("swap_fl1_oof_h0", dict(channels=["ranker", "glacier", "flare_v2", "ma1a"], ma1a_mode="h0")),
        ("swap_fl1_oof_h25", dict(channels=["ranker", "glacier", "flare_v2", "ma1a"], ma1a_mode="h25_global")),
        ("swap_fl1_oof_h25_molz", dict(channels=["ranker", "glacier", "flare_v2", "ma1a"], ma1a_mode="h25_molz")),
        # Main Arm B: 5-channel combiner_v2 (keep flare_v1 + add ma1a) via nested 5-fold OOF
        ("5ch_oof_h0", dict(channels=["ranker", "glacier", "flare_v1", "flare_v2", "ma1a"], ma1a_mode="h0")),
        ("5ch_oof_h25", dict(channels=["ranker", "glacier", "flare_v1", "flare_v2", "ma1a"], ma1a_mode="h25_global")),
        ("5ch_oof_h25_molz", dict(channels=["ranker", "glacier", "flare_v1", "flare_v2", "ma1a"], ma1a_mode="h25_molz")),
        # Diagnostics: free h2 + h1 weights, per-mol variance lock, and 1-D fixed-weight sweep
        ("swap_fl1_free_h2_h1", dict(channels=["ranker", "glacier", "flare_v2", "ma1a_h2", "ma1a_h1"], ma1a_mode="split_h2_h1")),
        ("swap_fl1_oof_h0_permstd", dict(channels=["ranker", "glacier", "flare_v2", "ma1a"], ma1a_mode="h0", per_mol_std_lock=True)),
    ]
    for w_m in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        rem = 1.0 - w_m
        fw = {
            "ranker": rem * float(gw_ship["ranker"]) / base3_sum,
            "glacier": rem * float(gw_ship["glacier"]) / base3_sum,
            "flare_v2": rem * float(gw_ship["flare_v2"]) / base3_sum,
            "ma1a": w_m,
        }
        arm_specs.append((f"sweep_4ch_w{int(round(w_m * 100)):02d}_h0", dict(channels=["ranker", "glacier", "flare_v2", "ma1a"], ma1a_mode="h0", fixed_weights=fw)))

    _log(f"Fitting {len(arm_specs)} combiner_v2 arms via strict nested 5-fold OOF (timsbench 100% zero-shot)...")
    arms: dict[str, dict[str, Any]] = {}
    for name, kw in arm_specs:
        arms[name] = run_oof_arm(name, **kw)
        ws = {k: v["full"] for k, v in arms[name]["weight_summary"].items()}
        sa = arms[name]["std_audit"]
        _log(f"  [{name:25s}] full_w={ws} stdR={sa['global_std_ratio']:.5f} env_stdR={sa['per_dataset_std_ratio']['enveda_natural_products']:.4f}")

    # 6. Precompute per-dataset evaluation scaffolds & cache Track 1A v2 library matches (mode-independent of `tot`!)
    _log("Precomputing per-dataset Track 1A v2 library similarities (cached once, BDN runs live per arm)...")
    ds_col = base["dataset"].astype(str).to_numpy()
    rk_full = chans["ranker_ens4"]["cos_ens4_zscore_mean"].to_numpy(np.float64)
    prior_full = np.nan_to_num(base["prior"].to_numpy(np.float64), nan=0.0)
    fllr_full = np.nan_to_num(base["formula_llr_fix3"].to_numpy(np.float64), nan=0.0)
    fla_full = (
        f_w * np.nan_to_num(base["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
        + l_w * np.nan_to_num(base["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
        + an_w * np.nan_to_num(base["raw_ana"].to_numpy(np.float64), nan=0.0)
    )
    mol_meta_by_id = mols.set_index(mols["molecule_id"].astype(str))
    base_arr_spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=args.cube_dir)

    # Map global shortlist row index -> position in `sl`
    sl_pos_full = np.full(len(base), -1, dtype=np.int64)
    sl_pos_full[sl_idx_global] = np.arange(len(sl_idx_global), dtype=np.int64)

    ds_ctx_cache: dict[str, dict[str, Any]] = {}
    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        sub = base.iloc[ds_idx].reset_index(drop=True)
        mols_ds = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp_ds = {m: i for i, m in enumerate(mols_ds)}
        mol_arr_ds = sub["molecule_id"].astype(str).map(mp_ds).to_numpy(np.int64)
        short_ds = np.flatnonzero(sub["in_shortlist"].to_numpy(dtype=bool))
        sl_pos_ds = sl_pos_full[ds_idx[short_ds]]
        assert (sl_pos_ds >= 0).all()

        tot_non_sl = prior_full[ds_idx] + a_w * fllr_full[ds_idx] + b_w * np.nan_to_num(rk_full[ds_idx], nan=0.0)
        pf_fla_sl = prior_full[ds_idx[short_ds]] + a_w * fllr_full[ds_idx[short_ds]] + fla_full[ds_idx[short_ds]]

        # Cache Track 1A v2 library_matches per mode (independent of `tot`!)
        lib_by_mode: dict[str, tuple[np.ndarray | None, float | np.ndarray]] = {}
        for mode in MODES:
            if mode == "nolib":
                lib_by_mode[mode] = (None, 0.75)
            else:
                ctx_tmp = {
                    "mode": mode,
                    "mols": mols_ds,
                    "mol_arr": mol_arr_ds,
                    "short": short_ds,
                    "tot": tot_non_sl.copy(),
                    "lib_sim": None,
                    "lib_cut": 0.75,
                    "candidates": sub,
                    "molecules": mol_meta_by_id.loc[mols_ds].reset_index(drop=True),
                    "spec": base_arr_spec,
                }
                _, lib_v, cut_v = apply_t1a_v2_library(ds, ctx_tmp)
                lib_by_mode[mode] = (lib_v, cut_v)

        ds_ctx_cache[ds] = {
            "sub": sub,
            "mols": mols_ds,
            "mol_arr": mol_arr_ds,
            "n_mol": len(mols_ds),
            "short": short_ds,
            "sl_pos": sl_pos_ds,
            "tot_non_sl": tot_non_sl,
            "pf_fla_sl": pf_fla_sl,
            "frank": sub["formula_rank"].to_numpy(np.int64),
            "is_ans": sub["is_answer"].to_numpy(dtype=bool),
            "molecules": mol_meta_by_id.loc[mols_ds].reset_index(drop=True),
            "lib_by_mode": lib_by_mode,
        }

    def eval_sp_on_dev04(sp_short_global: np.ndarray) -> pd.DataFrame:
        """Score a shortlist neural spectral vector across all 4 dev datasets and 3 modes with live T1a_v2 + T1c BDN."""
        res_rr: dict[str, dict[str, float]] = {f"rr_{m}": {} for m in MODES}
        res_pl: dict[str, dict[str, float]] = {f"place_{m}": {} for m in MODES}
        for ds in DC.DEV_DATASETS:
            d = ds_ctx_cache[ds]
            tot_base = d["tot_non_sl"].copy()
            tot_base[d["short"]] = d["pf_fla_sl"] + sp_short_global[d["sl_pos"]]
            for mode in MODES:
                lib_v, cut_v = d["lib_by_mode"][mode]
                ctx_bdn = {
                    "mode": mode,
                    "mols": d["mols"],
                    "mol_arr": d["mol_arr"],
                    "short": d["short"],
                    "tot": tot_base.copy(),
                    "lib_sim": None if lib_v is None else lib_v.copy(),
                    "lib_cut": cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v,
                    "candidates": d["sub"],
                    "molecules": d["molecules"],
                    "spec": base_arr_spec,
                }
                tot_m, lib_m, cut_m = BDN.cube_hook_recommended(ds, ctx_bdn)
                pl, rr = J._eval_mrr_fast(
                    d["mol_arr"], d["n_mol"], tot_m, d["frank"], d["is_ans"], lib_arr=lib_m, cutoff=cut_m
                )
                for mi, mid in enumerate(d["mols"]):
                    res_pl[f"place_{mode}"][mid] = float(pl[mi])
                    res_rr[f"rr_{mode}"][mid] = float(rr[mi])
        out = pd.DataFrame({"molecule_id": mids_all})
        for mode in MODES:
            out[f"place_{mode}"] = [res_pl[f"place_{mode}"].get(m, np.nan) for m in mids_all]
            out[f"rr_{mode}"] = [res_rr[f"rr_{mode}"].get(m, np.nan) for m in mids_all]
        return out

    # 7. Evaluate baselines + all candidate arms
    _log("Evaluating baselines (`0492_exact` and `base_no_w13c1`) and all candidate arms with live T1a_v2 + T1c BDN...")
    ev_by_name: dict[str, pd.DataFrame] = {}
    ev_by_name["0492_exact"] = eval_sp_on_dev04(sp_0492)
    ev_by_name["base_no_w13c1"] = eval_sp_on_dev04(sp_ship_ref)
    for name, aobj in arms.items():
        ev_by_name[name] = eval_sp_on_dev04(aobj["oof_sp"])

    # 8. Build paired bootstrap comparisons vs `0492_exact` (primary) and vs `base_no_w13c1` (secondary)
    all_masks = J.build_slice_masks(mols, tier="dev04")
    slices = {k: all_masks[k] for k in REPORT_SLICES if k in all_masks}

    def compare_eval(cand_df: pd.DataFrame, ref_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for mode in MODES:
            col = f"rr_{mode}"
            a_all = cand_df[col].to_numpy(np.float64)
            b_all = ref_df[col].to_numpy(np.float64)
            out[mode] = {}
            for sname, smask in slices.items():
                out[mode][sname] = _paired_boot(a_all[smask], b_all[smask])
        return out

    paired_vs_0492: dict[str, Any] = {}
    paired_vs_base: dict[str, Any] = {}
    for name in ["base_no_w13c1", *arms.keys()]:
        paired_vs_0492[name] = compare_eval(ev_by_name[name], ev_by_name["0492_exact"])
    for name in ["0492_exact", *arms.keys()]:
        paired_vs_base[name] = compare_eval(ev_by_name[name], ev_by_name["base_no_w13c1"])

    # 9. Save reusable OOF configs & shortlist neural scores into worktree build/ for boardsim_ac + S0-2 audit
    save_arms = [
        "swap_fl1_zerorefit_h0",
        "swap_fl1_oof_h0",
        "swap_fl1_oof_h25",
        "swap_fl1_oof_h25_molz",
        "5ch_oof_h0",
        "5ch_oof_h25",
        "swap_fl1_free_h2_h1",
        "swap_fl1_oof_h0_permstd",
    ]
    cfg_bundle = {
        name: {
            "full_cfg": arms[name]["full_cfg"],
            "fold_cfgs": arms[name]["fold_cfgs"],
            "ma1a_mode": arms[name]["ma1a_mode"],
            "per_mol_std_lock": arms[name]["per_mol_std_lock"],
        }
        for name in save_arms
    }
    (args.cache_dir / "combiner_v2_arms_configs.json").write_text(json.dumps(cfg_bundle, indent=2) + "\n")

    sp_export = sl[["dataset", "molecule_id", "key", "orig_row"]].copy()
    sp_export["sp_shipped_cv2"] = sp_ship_ref
    sp_export["sp_0492_exact"] = sp_0492
    for name in save_arms:
        sp_export[f"sp_{name}"] = arms[name]["oof_sp"]
    sp_export.to_parquet(args.cache_dir / "oof_neural_scores.parquet", index=False)

    # Save per-molecule RR table for exposure-stratified dev_pubchem_only / np_0_4 audit!
    rr_export = mols[["dataset", "molecule_id", "fold", "pubchem_only", "is_light_le348", "regime"]].copy()
    for name in ["0492_exact", "base_no_w13c1", *save_arms]:
        for mode in MODES:
            rr_export[f"rr_{mode}__{name}"] = ev_by_name[name][f"rr_{mode}"].to_numpy(np.float64)
    rr_export.to_parquet(args.cache_dir / "per_mol_rr_dev04.parquet", index=False)

    # 10. Save full JSON receipt
    report = {
        "schema_version": "w15_ma1a_combiner_v2_dev04/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "sealed_1_3_read": False,
        "candidate_index_flags_read": False,
        "datasets_present": sorted(ds_set),
        "folds_present": sorted(fold_set),
        "timsbench_excluded_from_fit": True,
        "inputs": {
            "cube_dir": str(args.cube_dir),
            "ma1a_scores": str(args.ma1a_scores),
            "ma1a_scores_sha256": _sha256_file(args.ma1a_scores),
            "w13c1_shipped_scores": str(args.w13c1_scores),
            "w13c1_shipped_scores_sha256": _sha256_file(args.w13c1_scores),
            "shipped_combiner_v2": str(DEFAULT_SHIPPED_CV2),
            "shipped_combiner_v2_sha256": cv2_ship_sha,
        },
        "parity_max_abs_diff": parity_err,
        "baseline_0492_w13c1_blend": w13_blend_info,
        "arms": {
            name: {
                "channels": aobj["channels"],
                "ma1a_mode": aobj["ma1a_mode"],
                "per_mol_std_lock": aobj["per_mol_std_lock"],
                "weight_summary": aobj["weight_summary"],
                "full_global_renorm": round(float(aobj["full_cfg"]["global_renorm"]), 6),
                "full_channel_scales": {k: round(float(v), 6) for k, v in aobj["full_cfg"]["channel_scales"].items()},
                "full_channel_corr": [[round(float(x), 4) for x in row] for row in aobj["full_cfg"]["channel_corr"]],
                "std_audit": aobj["std_audit"],
            }
            for name, aobj in arms.items()
        },
        "paired_vs_0492_exact": paired_vs_0492,
        "paired_vs_base_no_w13c1": paired_vs_base,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    out_json = args.out_dir / "dev04_combiner_v2_oof.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_json} in {report['elapsed_seconds']:.1f}s")

    # Compact console summary table (noref, twins, nolib vs exact 0.492 baseline)
    key_slices = ("enveda_0_4", "timsbench", "public_np_0_4", "np_0_4", "dev_pubchem_only", "gnps_0_4", "dev_0_4")
    for mode in MODES:
        print(f"\n=== Paired delta vs 0.492_exact ({mode}) ===", flush=True)
        hdr = f"{'Arm':25s} | " + " | ".join(f"{s:14s}" for s in key_slices)
        print(hdr, flush=True)
        print("-" * len(hdr), flush=True)
        # Print 0492_exact baseline scores first
        b_row = [f"{paired_vs_0492['swap_fl1_oof_h0'][mode][s]['base']:.4f} (base) " for s in key_slices]
        print(f"{'0492_exact (abs)':25s} | " + " | ".join(b_row), flush=True)
        for name in ["base_no_w13c1", *arms.keys()]:
            cells = []
            for s in key_slices:
                r = paired_vs_0492[name][mode][s]
                cells.append(f"{r['diff']:+.4f} (+{r['better']}/-{r['worse']})"[:14].ljust(14))
            print(f"{name:25s} | " + " | ".join(cells), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
