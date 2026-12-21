"""Strict 5-fold nested OOF sweep for Wave 14-1 Task Card T11 (W13-C1 no-GLACIER alkali slot + 5-regime routing).

HARD INVARIANTS:
  - 0 CU, local CPU only.
  - ZERO CASMI reads (`dev04_cube.assert_no_casmi`, folds 0..4 only, `casmi_files_read = 0`).
  - Exact production z-scoring: computes z-scores from RAW `h2` and `h1_bce` strictly over each
    molecule's shortlist (`scv2.zscore_shortlist_1d`, matching `scorer.py:97-108, 473-474`).
  - 100% spectrum-only routing (ZERO candidate or prior features), exact 0% prior shrinkage
    (`stdR == 1.000000` on every blended molecule), frozen DB priors, `w >= 0`.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import combiner  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.results.track1a_library_v2.t1a_v2_cube_hook import apply_t1a_v2_library  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
W13C1_SCORES_PATH = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
CUT = 25
MODES = ("nolib", "noref", "twins")
FOLDS = ("0", "1", "2", "3", "4")
SHIPPED_W = 0.015
SHIPPED_H1 = 0.25
PRIMARY_NAK_GRID = (0.10, 0.20, 0.30, 0.40, 0.50)
EXTENDED_NAK_GRID = (0.015, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00)


def _paired_bootstrap(a: np.ndarray, b: np.ndarray, *, n_boot: int = 10000, seed: int = 42) -> dict[str, Any]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    if n == 0:
        return {"n": 0, "mean_a": 0.0, "mean_b": 0.0, "diff": 0.0, "ci95": [0.0, 0.0], "wins": 0, "losses": 0, "ties": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "n": int(n),
        "mean_a": round(float(np.mean(a)), 5),
        "mean_b": round(float(np.mean(b)), 5),
        "diff": round(float(np.mean(diff)), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "wins": int((diff > 1e-12).sum()),
        "losses": int((diff < -1e-12).sum()),
        "ties": int((np.abs(diff) <= 1e-12).sum()),
    }


def _load_dev04_data() -> dict[str, Any]:
    """Load dev04_cube (folds 0..4 only, 0 CASMI reads) and precompute base spectral + W13-C1 shortlist arrays."""
    cdir = DC.resolve_cube_dir()
    _, mols_all, base, chs = DC.load_cube(
        cdir,
        channels=["ranker_ens4", "glacier_v2", "flare_v1_v2", "iceberg_backfill", "lib_t1a"],
    )
    DC.assert_no_casmi(mols_all["dataset"].unique().tolist())
    DC.assert_no_casmi(base["dataset"].unique().tolist())

    mols = mols_all[mols_all["fold"].astype(str).isin(set(FOLDS))].copy().reset_index(drop=True)
    w13 = pq.read_table(
        W13C1_SCORES_PATH,
        columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce", "z_h2", "z_h1_bce"],
    ).to_pandas()
    DC.assert_no_casmi(w13["dataset"].unique().tolist())
    assert len(w13) == len(base), f"w13 rows {len(w13)} != base rows {len(base)}"
    assert (w13["molecule_id"].to_numpy() == base["molecule_id"].to_numpy()).all()
    assert (w13["orig_row"].to_numpy() == base["orig_row"].to_numpy()).all()

    spec = J.preset_arrangement("wave_d_s4_t1a")
    cv2_cfg, _ = scv2.load_config(spec["combiner_json"])
    weights_d = combiner.resolve(spec["weight_set"])
    a_w = float(weights_d["a"])
    b_w = float(weights_d["b"])
    c_w = float(weights_d["c"])
    f_w = float(weights_d["f"])
    l_w = float(weights_d["l"])
    if spec.get("loss_weight_floor") is not None:
        l_w = max(l_w, float(spec["loss_weight_floor"]))
    an_w = float(weights_d["an"])

    rk_parts = [
        chs[ch_name][col_name].to_numpy(dtype=np.float64)
        for ch_name, col_name in spec["ranker_cols"]
    ]
    gl_full = chs["glacier_v2"]["g2_hybrid"].to_numpy(dtype=np.float64)
    f1_full = chs["flare_v1_v2"]["flare_v1_score_legacy"].to_numpy(dtype=np.float64)
    f2_full = chs["flare_v1_v2"]["flare_v2_score_fe"].to_numpy(dtype=np.float64)
    ic_full = chs["iceberg_backfill"]["iceberg_hybrid"].to_numpy(dtype=np.float64)
    lib_noref_full = chs["lib_t1a"]["lib_noref_t1a"].to_numpy(dtype=np.float64)
    lib_twins_full = chs["lib_t1a"]["lib_twins_t1a"].to_numpy(dtype=np.float64)
    h2_full = w13["h2"].to_numpy(dtype=np.float64)
    h1_full = w13["h1_bce"].to_numpy(dtype=np.float64)

    # Precompute per-dataset calibrated ranker stds (matching judge.py)
    rk_mode = str(spec.get("ranker_combine", "zscore_mean"))
    all_mol_ids = base["molecule_id"].astype(str).to_numpy()
    _, all_mol_arr = np.unique(all_mol_ids, return_inverse=True)
    dev_mids_set = set(mols["molecule_id"].astype(str))
    # Compute cal_stds strictly on dev folds (matching judge.py)
    ds_data: dict[str, dict[str, Any]] = {}
    mol_meta_by_id = mols.set_index("molecule_id", drop=False)

    # Mirror judge.py: cal_stds computed across all dev molecules in base
    all_ds_list = sorted(mols["dataset"].astype(str).unique().tolist())
    # Replicate judge.py's per-dataset scoring prep exactly
    base_ds_arr = base["dataset"].astype(str).to_numpy()
    base_mid_arr = base["molecule_id"].astype(str).to_numpy()
    cal_stds = None
    if rk_mode == "zscore_mean":
        # Match judge.py: per-dataset z-score_mean uses cal_stds=None (within-dataset valid_mol_mask)
        cal_stds = None

    for ds in all_ds_list:
        ds_mols_df = mols[mols["dataset"].astype(str) == ds].copy().reset_index(drop=True)
        active_mids = set(ds_mols_df["molecule_id"].astype(str))
        ds_mask = (base_ds_arr == ds) & np.array([m in active_mids for m in base_mid_arr], dtype=bool)
        ds_idx = np.flatnonzero(ds_mask)
        sub = base.iloc[ds_idx].reset_index(drop=True)

        mids_sub = sub["molecule_id"].astype(str).to_numpy()
        mols_u, mol_arr = np.unique(mids_sub, return_inverse=True)
        mols_list = mols_u.tolist()
        n_mol = len(mols_list)
        mol_meta_ds = mol_meta_by_id.loc[mols_list].reset_index(drop=True)
        regimes = mol_meta_ds["regime"].astype(str).tolist()
        folds = mol_meta_ds["fold"].astype(str).tolist()

        short_bool = sub["in_shortlist"].to_numpy(dtype=bool)
        sl_idx = np.flatnonzero(short_bool)
        prior = np.nan_to_num(sub["prior"].to_numpy(dtype=np.float64), nan=0.0)
        fllr = np.nan_to_num(sub["formula_llr_fix3"].to_numpy(dtype=np.float64), nan=0.0)
        frag = np.nan_to_num(sub["raw_frag_v2"].to_numpy(dtype=np.float64), nan=0.0)
        loss = np.nan_to_num(sub["raw_loss_v2"].to_numpy(dtype=np.float64), nan=0.0)
        ana = np.nan_to_num(sub["raw_ana"].to_numpy(dtype=np.float64), nan=0.0)
        frank = sub["formula_rank"].to_numpy(dtype=np.int64)
        is_ans = sub["is_answer"].to_numpy(dtype=bool)
        e180_mask = sub["e180_mask"].to_numpy(dtype=bool)

        ds_parts = [p[ds_idx] for p in rk_parts]
        valid_mol_mask = np.ones(n_mol, dtype=bool)
        rk = J._combine_ranker_parts(
            ds_parts, mol_arr, n_mol, rk_mode, valid_mol_mask=valid_mol_mask, precomputed_stds=cal_stds
        )
        gl = gl_full[ds_idx]
        f1 = f1_full[ds_idx]
        f2 = f2_full[ds_idx]
        ic = ic_full[ds_idx]
        fla = f_w * frag + l_w * loss + an_w * ana
        has_fla_ch = "frag_loss_ana" in cv2_cfg["channels"]
        base_anchor = (
            b_w * np.nan_to_num(rk[sl_idx], nan=0.0)
            + np.where(np.isfinite(gl[sl_idx]), c_w * gl[sl_idx], 0.0)
            + (fla[sl_idx] if has_fla_ch else 0.0)
        )
        chan_dict = {
            "ranker": rk[sl_idx],
            "glacier": gl[sl_idx],
            "flare_v1": f1[sl_idx],
            "flare_v2": f2[sl_idx],
            "iceberg": ic[sl_idx],
        }
        if has_fla_ch:
            chan_dict["frag_loss_ana"] = fla[sl_idx]

        # Standard combiner_v2 (with ICEBERG backfill)
        new_sp_aug, _ = scv2.apply_combiner(cv2_cfg, mol_arr, sl_idx, n_mol, chan_dict, base_anchor, regimes)
        sp_sl_aug = new_sp_aug if has_fla_ch else (fla[sl_idx] + new_sp_aug)

        # Replace-ICEBERG combiner_v2 (drop ICEBERG backfill on missing_glacier molecules!)
        missing_gl_mask = scv2.detect_missing_glacier_molecules(gl[sl_idx], mol_arr[sl_idx], n_mol)
        if missing_gl_mask.any():
            chan_dict_rep = dict(chan_dict)
            chan_dict_rep["iceberg"] = np.where(missing_gl_mask[mol_arr[sl_idx]], np.nan, ic[sl_idx])
            new_sp_rep, _ = scv2.apply_combiner(cv2_cfg, mol_arr, sl_idx, n_mol, chan_dict_rep, base_anchor, regimes)
            sp_sl_rep = new_sp_rep if has_fla_ch else (fla[sl_idx] + new_sp_rep)
        else:
            sp_sl_rep = sp_sl_aug.copy()

        tot_non_sl = prior + a_w * fllr + b_w * np.nan_to_num(rk, nan=0.0)
        tot_base_aug = tot_non_sl.copy()
        tot_base_aug[sl_idx] = prior[sl_idx] + a_w * fllr[sl_idx] + sp_sl_aug

        tot_base_rep = tot_non_sl.copy()
        tot_base_rep[sl_idx] = prior[sl_idx] + a_w * fllr[sl_idx] + sp_sl_rep

        # Precompute shortlist z-scored raw h2 and h1_bce (exact production parity!)
        raw_h2_sl = h2_full[ds_idx][sl_idx]
        raw_h1_sl = h1_full[ds_idx][sl_idx]
        z_h2_sl = np.zeros(len(sl_idx), dtype=np.float64)
        z_h1_sl = np.zeros(len(sl_idx), dtype=np.float64)
        s_mol = mol_arr[sl_idx]
        order = np.argsort(s_mol, kind="mergesort")
        m_sorted = s_mol[order]
        starts = np.searchsorted(m_sorted, np.arange(n_mol))
        ends = np.r_[starts[1:], len(m_sorted)]
        for mi in range(n_mol):
            a_i, b_i = int(starts[mi]), int(ends[mi])
            if b_i - a_i >= 2:
                idx = order[a_i:b_i]
                z_h2_sl[idx] = scv2.zscore_shortlist_1d(raw_h2_sl[idx])
                z_h1_sl[idx] = scv2.zscore_shortlist_1d(raw_h1_sl[idx])

        # Library vectors for noref and twins (before t1a_v2 hook)
        lib_cut_default = float(spec.get("lib_cutoff", 0.75))
        e180_hg_cut = float(spec.get("e180_high_gate_cutoff", 0.90))
        cut_hg = np.where(e180_mask, max(e180_hg_cut, lib_cut_default), lib_cut_default).astype(np.float64)
        lib_by_mode = {
            "nolib": (None, lib_cut_default),
            "noref": (lib_noref_full[ds_idx].astype(np.float64, copy=False), cut_hg),
            "twins": (lib_twins_full[ds_idx].astype(np.float64, copy=False), cut_hg),
        }

        ds_data[ds] = {
            "ds": ds,
            "mols": mols_list,
            "mol_meta": mol_meta_ds,
            "regimes": regimes,
            "folds": folds,
            "missing_glacier": missing_gl_mask,
            "mol_arr": mol_arr,
            "n_mol": n_mol,
            "short_bool": short_bool,
            "sl_idx": sl_idx,
            "s_mol": s_mol,
            "prior": prior,
            "fllr": fllr,
            "a_w": a_w,
            "frank": frank,
            "is_ans": is_ans,
            "sub": sub,
            "spec": spec,
            "sp_sl_aug": sp_sl_aug,
            "sp_sl_rep": sp_sl_rep,
            "tot_base_aug": tot_base_aug,
            "tot_base_rep": tot_base_rep,
            "raw_h2_sl": raw_h2_sl,
            "raw_h1_sl": raw_h1_sl,
            "z_h2_sl": z_h2_sl,
            "z_h1_sl": z_h1_sl,
            "lib_by_mode": lib_by_mode,
        }

    return {"mols": mols, "ds_data": ds_data, "all_ds": all_ds_list}


def _eval_config(
    data: dict[str, Any],
    *,
    regime_weights: Mapping[str, float] | None,
    regime_h1_frac: Mapping[str, float] | None = None,
    default_weight: float = 0.0,
    default_h1_frac: float = SHIPPED_H1,
    replace_iceberg: bool = False,
    modes: tuple[str, ...] = MODES,
    run_t1a_v2_t1c: bool = True,
    fold_weights_override: Mapping[str, Mapping[str, float]] | None = None,
    fold_h1_override: Mapping[str, Mapping[str, float]] | None = None,
) -> tuple[dict[str, dict[tuple[str, str], float]], float]:
    """Evaluate one config across all dev04 datasets and modes. Returns (rr_by_mode, max_std_err)."""
    rr_by_mode: dict[str, dict[tuple[str, str], float]] = {m: {} for m in modes}
    max_std_err = 0.0

    for ds in data["all_ds"]:
        d = data["ds_data"][ds]
        sp_base = d["sp_sl_rep"] if replace_iceberg else d["sp_sl_aug"]
        tot_base = d["tot_base_rep"] if replace_iceberg else d["tot_base_aug"]
        sl_idx = d["sl_idx"]
        n_mol = d["n_mol"]

        if fold_weights_override is not None:
            # Per-fold OOF evaluation: resolve per-molecule weight/h1 from that molecule's held-out fold!
            sp_new = sp_base.copy()
            for f_val in FOLDS:
                f_mask_mol = np.array([f == f_val for f in d["folds"]], dtype=bool)
                if not f_mask_mol.any():
                    continue
                f_rw = fold_weights_override[f_val]
                f_rh = fold_h1_override[f_val] if fold_h1_override is not None else regime_h1_frac
                sp_f, bstats = scv2.apply_regime_subformula_blend(
                    sp_base,
                    d["z_h2_sl"],
                    d["z_h1_sl"],
                    d["s_mol"],
                    n_mol,
                    d["regimes"],
                    missing_glacier_mask=d["missing_glacier"],
                    regime_subformula_weights=f_rw,
                    regime_subformula_h1_frac=f_rh,
                    default_weight=default_weight,
                    default_h1_frac=default_h1_frac,
                    already_shortlist_zscored=True,
                )
                max_std_err = max(max_std_err, float(bstats["max_abs_std_ratio_err"]))
                row_f = f_mask_mol[d["s_mol"]]
                sp_new[row_f] = sp_f[row_f]
        else:
            sp_new, bstats = scv2.apply_regime_subformula_blend(
                sp_base,
                d["z_h2_sl"],
                d["z_h1_sl"],
                d["s_mol"],
                n_mol,
                d["regimes"],
                missing_glacier_mask=d["missing_glacier"],
                regime_subformula_weights=regime_weights,
                regime_subformula_h1_frac=regime_h1_frac,
                default_weight=default_weight,
                default_h1_frac=default_h1_frac,
                already_shortlist_zscored=True,
            )
            max_std_err = max(max_std_err, float(bstats["max_abs_std_ratio_err"]))

        tot_w = tot_base.copy()
        tot_w[sl_idx] = tot_base[sl_idx] + (sp_new - sp_base)

        mol_arr = d["mol_arr"]
        frank = d["frank"]
        is_ans = d["is_ans"]
        mols_list = d["mols"]

        for mode in modes:
            lib_v, cut_v = d["lib_by_mode"][mode]
            if run_t1a_v2_t1c:
                ctx = {
                    "mode": mode,
                    "mols": mols_list,
                    "mol_arr": mol_arr,
                    "short": d["short_bool"],
                    "tot": tot_w.copy(),
                    "lib_sim": None if lib_v is None else lib_v.copy(),
                    "lib_cut": cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v,
                    "candidates": d["sub"],
                    "molecules": d["mol_meta"],
                    "spec": d["spec"],
                }
                tot_m, lib_m, cut_m = apply_t1a_v2_library(ds, ctx)
                ctx2 = dict(ctx)
                ctx2["tot"] = tot_m
                ctx2["lib_sim"] = lib_m
                ctx2["lib_cut"] = cut_m
                tot_m, lib_m, cut_m = BDN.cube_hook_recommended(ds, ctx2)
            else:
                tot_m, lib_m, cut_m = tot_w, lib_v, cut_v

            perm, _ = rank_score.order(mol_arr, np.nan_to_num(tot_m, nan=-1e9), frank, lib_m, cut_m)
            pm_arr = mol_arr[perm]
            starts_p = np.searchsorted(pm_arr, np.arange(n_mol))
            ends_p = np.r_[starts_p[1:], len(perm)]
            for mi in range(n_mol):
                a_p, b_p = int(starts_p[mi]), int(ends_p[mi])
                rr = 0.0
                for k_idx, r in enumerate(perm[a_p : min(b_p, a_p + CUT)]):
                    if is_ans[r]:
                        rr = 1.0 / float(k_idx + 1)
                        break
                rr_by_mode[mode][(ds, mols_list[mi])] = rr

    return rr_by_mode, max_std_err


def _slice_masks(data: dict[str, Any]) -> dict[str, list[tuple[str, str]]]:
    """Build deterministic ordered molecule-key lists for every evaluation slice."""
    mols = data["mols"]
    # Identify exact missing_glacier keys from ds_data
    mg_keys: set[tuple[str, str]] = set()
    for ds, d in data["ds_data"].items():
        for mi, is_mg in enumerate(d["missing_glacier"]):
            if is_mg:
                mg_keys.add((ds, d["mols"][mi]))

    scored_keys: set[tuple[str, str]] = set()
    for ds, d in data["ds_data"].items():
        for mid in d["mols"]:
            scored_keys.add((ds, mid))
    mols_s = mols[
        [(str(r.dataset), str(r.molecule_id)) in scored_keys for r in mols.itertuples(index=False)]
    ].reset_index(drop=True)

    el_class = DC.molecule_element_classes(mols_s)
    is_cho_arr = el_class == "CHO"
    is_pub_arr = mols_s["pubchem_only"].to_numpy(dtype=bool)
    ds_arr = mols_s["dataset"].astype(str).to_numpy()
    reg_arr = mols_s["regime"].astype(str).to_numpy()
    is_np_arr = np.isin(ds_arr, ("public_natural_products", "enveda_natural_products", "timsbench_plant_standards"))

    keys_all = [(str(r.dataset), str(r.molecule_id)) for r in mols_s.itertuples(index=False)]
    slices: dict[str, list[tuple[str, str]]] = {
        "no_glacier_38": [k for k in keys_all if k in mg_keys],
        "no_glacier_np_16": [k for k in keys_all if k in mg_keys and k[0] == "public_natural_products"],
        "no_glacier_gnps_22": [k for k in keys_all if k in mg_keys and k[0] == "gnps_timstof_stress"],
        "pos_na_k_37": [keys_all[i] for i in range(len(keys_all)) if reg_arr[i] == "pos_na_k"],
        "pos_na_k_np_15": [keys_all[i] for i in range(len(keys_all)) if reg_arr[i] == "pos_na_k" and ds_arr[i] == "public_natural_products"],
        "enveda_0_4": [keys_all[i] for i in range(len(keys_all)) if ds_arr[i] == "enveda_natural_products"],
        "timsbench": [keys_all[i] for i in range(len(keys_all)) if ds_arr[i] == "timsbench_plant_standards"],
        "public_np_0_4": [keys_all[i] for i in range(len(keys_all)) if ds_arr[i] == "public_natural_products"],
        "np_0_4": [keys_all[i] for i in range(len(keys_all)) if is_np_arr[i]],
        "gnps_0_4": [keys_all[i] for i in range(len(keys_all)) if ds_arr[i] == "gnps_timstof_stress"],
        "np_cho": [keys_all[i] for i in range(len(keys_all)) if is_np_arr[i] and is_cho_arr[i]],
        "dev_pubchem_only": [keys_all[i] for i in range(len(keys_all)) if is_pub_arr[i]],
        "dev_0_4": keys_all,
    }
    return slices


def _summarize_vs(
    cand_rr: dict[str, dict[tuple[str, str], float]],
    ref_rr: dict[str, dict[tuple[str, str], float]],
    slices: dict[str, list[tuple[str, str]]],
    modes: tuple[str, ...] = MODES,
    n_boot: int = 10000,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for mode in modes:
        out[mode] = {}
        for sname, keys in slices.items():
            va = np.array([cand_rr[mode][k] for k in keys], dtype=np.float64)
            vb = np.array([ref_rr[mode][k] for k in keys], dtype=np.float64)
            out[mode][sname] = _paired_bootstrap(va, vb, n_boot=n_boot, seed=42)
    return out


def main() -> int:
    t0 = time.monotonic()
    print("[T11] Loading dev04_cube (folds 0..4, 0 CASMI reads)...", flush=True)
    data = _load_dev04_data()
    slices = _slice_masks(data)
    assert len(slices["no_glacier_38"]) == 38, f"Expected 38 no_glacier, got {len(slices['no_glacier_38'])}"
    assert len(slices["pos_na_k_37"]) == 37, f"Expected 37 pos_na_k, got {len(slices['pos_na_k_37'])}"
    print(f"[T11] Loaded {len(slices['dev_0_4'])} dev04 mols, 38 no-GLACIER ({len(slices['no_glacier_np_16'])} NP, {len(slices['no_glacier_gnps_22'])} GNPS)", flush=True)

    # 1. Baselines
    print("[T11] Evaluating baselines (no W13-C1, shipped w=0.015)...", flush=True)
    rr_base_none, _ = _eval_config(data, regime_weights=None, default_weight=0.0)
    rr_shipped, err_shipped = _eval_config(data, regime_weights=None, default_weight=SHIPPED_W, default_h1_frac=SHIPPED_H1)
    assert err_shipped < 1e-9, f"Shipped stdR error too high: {err_shipped}"

    # 2. Experiment (a): Focused #73 no-GLACIER alkali slot sweep (both augment and replace ICEBERG)
    print("[T11] Running Experiment (a): Focused #73 no-GLACIER slot grid sweep...", flush=True)
    # Pre-evaluate every grid point once for fast exact 5-fold nested OOF!
    mol_fold_map = {
        (str(r.dataset), str(r.molecule_id)): str(r.fold)
        for r in data["mols"].itertuples(index=False)
    }

    exp_a_grid: dict[str, Any] = {}
    for variant_name, rep_ice in (("augment_iceberg", False), ("replace_iceberg", True)):
        grid_res: dict[str, Any] = {}
        rr_by_w: dict[float, dict[str, dict[tuple[str, str], float]]] = {}
        for w_nak in EXTENDED_NAK_GRID:
            rr_w, err_w = _eval_config(
                data,
                regime_weights={"missing_glacier": w_nak},
                default_weight=SHIPPED_W,
                default_h1_frac=SHIPPED_H1,
                replace_iceberg=rep_ice,
            )
            assert err_w < 1e-9, f"stdR error {err_w} at {variant_name} w={w_nak}"
            rr_by_w[w_nak] = rr_w
            s38 = {
                m: _paired_bootstrap(
                    np.array([rr_w[m][k] for k in slices["no_glacier_38"]]),
                    np.array([rr_shipped[m][k] for k in slices["no_glacier_38"]]),
                    n_boot=2000,
                )
                for m in MODES
            }
            grid_res[f"w={w_nak:.3f}"] = {
                "w_nak": w_nak,
                "max_abs_std_ratio_err": err_w,
                "no_glacier_38_vs_shipped": s38,
                "dev_0_4_noref_diff": round(
                    float(np.mean([rr_w["noref"][k] - rr_shipped["noref"][k] for k in slices["dev_0_4"]])), 6
                ),
            }

        # Strict 5-fold nested OOF on PRIMARY_NAK_GRID = (0.10, 0.20, 0.30, 0.40, 0.50)
        # Select w_nak on 4 training folds ONLY maximizing mean(MRR@25 across nolib/noref/twins on missing_glacier)
        chosen_by_fold: dict[str, float] = {}
        oof_rr: dict[str, dict[tuple[str, str], float]] = {m: {} for m in MODES}
        for f_val in FOLDS:
            tr_mg = [k for k in slices["no_glacier_38"] if mol_fold_map[k] != f_val]
            best_w = PRIMARY_NAK_GRID[0]
            best_score = -1.0
            for w_cand in PRIMARY_NAK_GRID:
                sc = float(np.mean([np.mean([rr_by_w[w_cand][m][k] for k in tr_mg]) for m in MODES]))
                if sc > best_score:
                    best_score = sc
                    best_w = w_cand
            chosen_by_fold[f_val] = best_w
            for k in slices["dev_0_4"]:
                if mol_fold_map[k] == f_val:
                    for m in MODES:
                        oof_rr[m][k] = rr_by_w[best_w][m][k]

        exp_a_grid[variant_name] = {
            "grid_points": grid_res,
            "nested_oof_primary_grid": {
                "grid": list(PRIMARY_NAK_GRID),
                "chosen_w_by_fold": chosen_by_fold,
                "mean_chosen_w": round(float(np.mean(list(chosen_by_fold.values()))), 4),
                "vs_shipped_w015": _summarize_vs(oof_rr, rr_shipped, slices, n_boot=10000),
                "vs_base_no_w13c1": _summarize_vs(oof_rr, rr_base_none, slices, n_boot=10000),
            },
        }
        print(
            f"[T11] Exp (a) {variant_name} nested OOF chosen_w={chosen_by_fold} "
            f"38-mol noref vs shipped={exp_a_grid[variant_name]['nested_oof_primary_grid']['vs_shipped_w015']['noref']['no_glacier_38']['diff']:+.5f}",
            flush=True,
        )

    # Also test h1_frac_nak in {0.0, 0.25, 0.50} on best augment/replace variant
    h1_nak_sweep: dict[str, Any] = {}
    for rep_ice, vname in ((False, "augment_iceberg"), (True, "replace_iceberg")):
        h1_nak_sweep[vname] = {}
        for h1_f in (0.0, 0.25, 0.50):
            rr_by_w_h: dict[float, dict[str, dict[tuple[str, str], float]]] = {}
            for w_nak in PRIMARY_NAK_GRID:
                rr_w, err_w = _eval_config(
                    data,
                    regime_weights={"missing_glacier": w_nak},
                    regime_h1_frac={"missing_glacier": h1_f},
                    default_weight=SHIPPED_W,
                    default_h1_frac=SHIPPED_H1,
                    replace_iceberg=rep_ice,
                )
                assert err_w < 1e-9
                rr_by_w_h[w_nak] = rr_w
            chosen_f: dict[str, float] = {}
            oof_h: dict[str, dict[tuple[str, str], float]] = {m: {} for m in MODES}
            for f_val in FOLDS:
                tr_mg = [k for k in slices["no_glacier_38"] if mol_fold_map[k] != f_val]
                best_w = PRIMARY_NAK_GRID[0]
                best_sc = -1.0
                for w_cand in PRIMARY_NAK_GRID:
                    sc = float(np.mean([np.mean([rr_by_w_h[w_cand][m][k] for k in tr_mg]) for m in MODES]))
                    if sc > best_sc:
                        best_sc = sc
                        best_w = w_cand
                chosen_f[f_val] = best_w
                for k in slices["dev_0_4"]:
                    if mol_fold_map[k] == f_val:
                        for m in MODES:
                            oof_h[m][k] = rr_by_w_h[best_w][m][k]
            h1_nak_sweep[vname][f"h1={h1_f:.2f}"] = {
                "chosen_w_by_fold": chosen_f,
                "no_glacier_38_noref_vs_shipped": _paired_bootstrap(
                    np.array([oof_h["noref"][k] for k in slices["no_glacier_38"]]),
                    np.array([rr_shipped["noref"][k] for k in slices["no_glacier_38"]]),
                ),
            }

    # 3. Experiment (b): Full L2-shrunk 5-regime + missing_glacier weights & h1_frac_regime
    print("[T11] Running Experiment (b): Full L2-shrunk 5-regime + missing_glacier nested OOF...", flush=True)
    # Note: because each molecule's ranking in nolib/noref is independent across regimes (except tiny BDN coupling),
    # we pre-evaluate a clean grid of (w, h1_frac) uniformly, then do strict 5-fold nested OOF per regime with L2
    # shrinkage toward (SHIPPED_W, SHIPPED_H1), and finally evaluate the exact coupled BDN OOF predictions!
    reg_w_grid = (0.0, 0.015, 0.03, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50)
    reg_h1_grid = (0.0, 0.25, 0.50)
    # Precompute non-BDN per-mol RR for fast inner-fold grid search (only for inner-fold selection; outer OOF is full coupled BDN!)
    inner_cache: dict[tuple[float, float], dict[str, dict[tuple[str, str], float]]] = {}
    for w_g in reg_w_grid:
        for h_g in reg_h1_grid:
            rr_gh, err_gh = _eval_config(
                data,
                regime_weights=None,
                default_weight=w_g,
                default_h1_frac=h_g,
                replace_iceberg=False,
                modes=("noref",),
                run_t1a_v2_t1c=False,
            )
            assert err_gh < 1e-9
            inner_cache[(w_g, h_g)] = rr_gh

    # Map each molecule to its effective slot (missing_glacier overrides regime)
    mg_set = set(slices["no_glacier_38"])
    mol_slot_map: dict[tuple[str, str], str] = {}
    for r in data["mols"].itertuples(index=False):
        k = (str(r.dataset), str(r.molecule_id))
        mol_slot_map[k] = "missing_glacier" if k in mg_set else str(r.regime)
    active_slots = ("pos_mh", "neg_mh", "pos_other", "neg_other", "missing_glacier")

    exp_b_res: dict[str, Any] = {}
    for l2_lam in (0.0, 0.05, 0.20):
        fold_w_map: dict[str, dict[str, float]] = {}
        fold_h_map: dict[str, dict[str, float]] = {}
        for f_val in FOLDS:
            fw: dict[str, float] = {}
            fh: dict[str, float] = {}
            for slot in active_slots:
                tr_slot = [k for k in slices["dev_0_4"] if mol_slot_map[k] == slot and mol_fold_map[k] != f_val]
                if len(tr_slot) < 5:
                    fw[slot] = SHIPPED_W
                    fh[slot] = SHIPPED_H1
                    continue
                best_obj = -1e9
                best_pair = (SHIPPED_W, SHIPPED_H1)
                cand_ws = PRIMARY_NAK_GRID if slot == "missing_glacier" else (0.0, 0.015, 0.03, 0.05, 0.10)
                for w_c in cand_ws:
                    for h_c in reg_h1_grid:
                        mrr_tr = float(np.mean([inner_cache[(w_c, h_c)]["noref"][k] for k in tr_slot]))
                        # L2 shrinkage penalty scaled inversely by sqrt(n_slot)
                        pen = l2_lam * (((w_c - SHIPPED_W) ** 2) + 0.1 * ((h_c - SHIPPED_H1) ** 2)) / max(len(tr_slot) / 50.0, 0.2)
                        obj = mrr_tr - pen
                        if obj > best_obj:
                            best_obj = obj
                            best_pair = (w_c, h_c)
                fw[slot] = best_pair[0]
                fh[slot] = best_pair[1]
            fold_w_map[f_val] = fw
            fold_h_map[f_val] = fh

        # Exact coupled outer-OOF evaluation with full T1A-v2 + BDN!
        rr_b_oof, err_b = _eval_config(
            data,
            regime_weights=None,
            default_weight=SHIPPED_W,
            default_h1_frac=SHIPPED_H1,
            replace_iceberg=False,
            fold_weights_override=fold_w_map,
            fold_h1_override=fold_h_map,
        )
        assert err_b < 1e-9
        exp_b_res[f"l2_{l2_lam:.2f}"] = {
            "l2_lambda": l2_lam,
            "fold_weights": fold_w_map,
            "fold_h1_frac": fold_h_map,
            "mean_weights": {
                s: round(float(np.mean([fold_w_map[f][s] for f in FOLDS])), 4) for s in active_slots
            },
            "mean_h1_frac": {
                s: round(float(np.mean([fold_h_map[f][s] for f in FOLDS])), 4) for s in active_slots
            },
            "max_abs_std_ratio_err": err_b,
            "vs_shipped_w015": _summarize_vs(rr_b_oof, rr_shipped, slices, n_boot=10000),
            "vs_base_no_w13c1": _summarize_vs(rr_b_oof, rr_base_none, slices, n_boot=10000),
        }
        print(
            f"[T11] Exp (b) l2={l2_lam:.2f} mean_w={exp_b_res[f'l2_{l2_lam:.2f}']['mean_weights']} "
            f"38-mol noref={exp_b_res[f'l2_{l2_lam:.2f}']['vs_shipped_w015']['noref']['no_glacier_38']['diff']:+.5f} "
            f"enveda={exp_b_res[f'l2_{l2_lam:.2f}']['vs_shipped_w015']['noref']['enveda_0_4']['diff']:+.5f} "
            f"dev04={exp_b_res[f'l2_{l2_lam:.2f}']['vs_shipped_w015']['noref']['dev_0_4']['diff']:+.5f}",
            flush=True,
        )

    out = {
        "schema": "w14_t11_oof_sweep/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_seconds": round(time.monotonic() - t0, 2),
        "casmi_files_read": 0,
        "shortlist_zscore_parity": "raw_h2_h1_bce_shortlist_zscored",
        "shipped_w13c1_vs_base_no_w13c1": _summarize_vs(rr_shipped, rr_base_none, slices, n_boot=10000),
        "experiment_a_focused_nak_slot": exp_a_grid,
        "experiment_a_h1_frac_nak_sweep": h1_nak_sweep,
        "experiment_b_full_5regime_l2_shrunk": exp_b_res,
    }
    out_path = OUT_DIR / "t11_oof_sweep.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[T11] Wrote {out_path} in {out['wall_seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
