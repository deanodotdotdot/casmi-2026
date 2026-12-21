"""Part #48a: Alkali / no_g2 ICEBERG re-scaling & 5-fold OOF evaluation on dev04_cube.

Tests w_bf in {0.0, 0.02, 0.05, 0.08, 0.12, 0.20, 0.37413514227065} strictly on no_g2
molecules while keeping with_g2 molecules 100% bit-exact and maintaining 0% spectral-to-prior
shrinkage via correlation-aware variance renormalization.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.isomer_rank import combiner, score
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.paths import INPUTS

OUT_DIR = Path(__file__).resolve().parent
W_BF_GRID = [0.0, 0.02, 0.05, 0.08, 0.12, 0.20, 0.37413514227065]


def make_wbf_hook(
    w_bf: float,
    no_g2_mids: set[str],
    cv2_cfg: dict[str, Any],
    base_df: pd.DataFrame,
    channels: dict[str, pd.DataFrame],
    spec: dict[str, Any],
    *,
    alt_no_g2_score_col: np.ndarray | None = None,
    alt_no_g2_scale: float | None = None,
    alt_weight: float = 0.0,
) -> Any:
    """Return a judge.py cube hook that modifies ONLY no_g2 molecules with variance-locked w_bf."""
    w_ship = combiner.resolve(spec["weight_set"])
    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w = float(w_ship["f"])
    l_w = max(float(spec.get("loss_weight_floor", 0.0)), float(w_ship["l"]))
    an_w = float(w_ship["an"])

    rk_full_parts = [judge._resolve_col(channels, base_df, ref) for ref in spec["ranker_cols"]]
    f1_full = judge._resolve_col(channels, base_df, spec["flare_v1_col"])
    f2_full = judge._resolve_col(channels, base_df, spec["flare_v2_col"])
    ic_full = judge._resolve_col(channels, base_df, spec["iceberg_col"])
    gl_full = judge._resolve_col(channels, base_df, spec["glacier_col"])

    corr = np.asarray(cv2_cfg["channel_corr"], dtype=np.float64)
    scales = cv2_cfg["channel_scales"]
    gw = cv2_cfg["global_weights"]
    g_renorm = float(cv2_cfg["global_renorm"])
    ice_bf_scale = float(cv2_cfg["iceberg_backfill_scale"])

    w_full = np.array([gw["ranker"], gw["glacier"], gw["flare_v1"], gw["flare_v2"]], dtype=np.float64)
    v_full = float(w_full @ corr @ w_full)

    # Non-glacier weights rescaled to sum to (1 - w_bf - alt_weight)
    non_g_sum = gw["ranker"] + gw["flare_v1"] + gw["flare_v2"]
    rem = max(0.0, 1.0 - w_bf - alt_weight)
    w_rk_new = gw["ranker"] / non_g_sum * rem
    w_f1_new = gw["flare_v1"] / non_g_sum * rem
    w_f2_new = gw["flare_v2"] / non_g_sum * rem
    # Combined "glacier slot" weight is w_bf + alt_weight (if alt replaces/blends into glacier slot)
    w_new = np.array([w_rk_new, w_bf + alt_weight, w_f1_new, w_f2_new], dtype=np.float64)
    v_new = float(w_new @ corr @ w_new)
    mult = math.sqrt(v_full / v_new) if v_new > 1e-12 else 1.0
    mult = min(max(mult, 0.5), 3.0)
    eff_w = w_new * (g_renorm * mult)

    ds_col = base_df["dataset"].astype(str).to_numpy()
    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def hook(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, Any, Any]:
        tot = ctx["tot"]
        lib_v = ctx["lib_sim"]
        cut_v = ctx["lib_cut"]
        if ds not in cache:
            mols = ctx["mols"]
            target_mi = [mi for mi, m in enumerate(mols) if m in no_g2_mids]
            if not target_mi:
                cache[ds] = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64))
            else:
                ds_idx = np.flatnonzero(ds_col == ds)
                sub = ctx["candidates"]
                mol_arr = ctx["mol_arr"]
                short = ctx["short"]
                n_mol = len(mols)
                s_mol = mol_arr[short]

                ds_parts = [p[ds_idx] for p in rk_full_parts]
                rk = judge._combine_ranker_parts(ds_parts, mol_arr, n_mol, spec["ranker_combine"])
                f1 = f1_full[ds_idx]
                f2 = f2_full[ds_idx]
                ic = ic_full[ds_idx]
                gl = gl_full[ds_idx]

                prior = np.nan_to_num(sub["prior"].to_numpy(np.float64), nan=0.0)
                fllr = np.nan_to_num(sub["formula_llr_fix3"].to_numpy(np.float64), nan=0.0)
                frag = np.nan_to_num(sub["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
                loss = np.nan_to_num(sub["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
                ana = np.nan_to_num(sub["raw_ana"].to_numpy(np.float64), nan=0.0)
                fla = f_w * frag + l_w * loss + an_w * ana

                base_anchor = b_w * np.nan_to_num(rk[short], nan=0.0) + np.where(np.isfinite(gl[short]), c_w * gl[short], 0.0)

                z_rk = scv2.fill_channel_within_mol_min(rk[short], s_mol, n_mol)[0] / float(scales["ranker"])
                z_f1 = scv2.fill_channel_within_mol_min(f1[short], s_mol, n_mol)[0] / float(scales["flare_v1"])
                z_f2 = scv2.fill_channel_within_mol_min(f2[short], s_mol, n_mol)[0] / float(scales["flare_v2"])
                ic_scaled = ic[short] * ice_bf_scale
                z_ic, has_ic = scv2.fill_channel_within_mol_min(ic_scaled, s_mol, n_mol)
                z_ic = z_ic / float(scales["glacier"])

                if alt_no_g2_score_col is not None and alt_weight > 0.0:
                    alt_ds = alt_no_g2_score_col[ds_idx][short]
                    z_alt, has_alt = scv2.fill_channel_within_mol_min(alt_ds, s_mol, n_mol)
                    z_alt = z_alt / float(alt_no_g2_scale or scales["glacier"])
                else:
                    z_alt = np.zeros_like(z_ic)
                    has_alt = np.zeros(n_mol, dtype=bool)

                upd_rows = []
                upd_vals = []
                for mi in target_mi:
                    if not has_ic[mi] and not has_alt[mi]:
                        continue
                    sl_idx = np.flatnonzero(s_mol == mi)
                    if len(sl_idx) == 0:
                        continue
                    # Build per-molecule active weights
                    w_m = np.array([w_rk_new, 0.0, w_f1_new, w_f2_new], dtype=np.float64)
                    g_slot_val = np.zeros(len(sl_idx), dtype=np.float64)
                    g_slot_w = 0.0
                    if w_bf > 0.0 and has_ic[mi]:
                        g_slot_val += (w_bf / (w_bf + (alt_weight if has_alt[mi] else 0.0))) * z_ic[sl_idx]
                        g_slot_w += w_bf
                    if alt_weight > 0.0 and has_alt[mi]:
                        g_slot_val += (alt_weight / ((w_bf if has_ic[mi] else 0.0) + alt_weight)) * z_alt[sl_idx]
                        g_slot_w += alt_weight
                    w_m[1] = g_slot_w
                    v_m = float(w_m @ corr @ w_m)
                    mult_m = min(max(math.sqrt(v_full / v_m), 0.5), 3.0) if v_m > 1e-12 else 1.0
                    ew_m = w_m * (g_renorm * mult_m)
                    raw_m = ew_m[0] * z_rk[sl_idx] + ew_m[1] * g_slot_val + ew_m[2] * z_f1[sl_idx] + ew_m[3] * z_f2[sl_idx]
                    # preserve_shortlist_mean
                    raw_m = raw_m + (float(np.mean(base_anchor[sl_idx])) - float(np.mean(raw_m)))
                    rows_global = short[sl_idx]
                    new_tot = prior[rows_global] + a_w * fllr[rows_global] + fla[rows_global] + raw_m
                    upd_rows.append(rows_global)
                    upd_vals.append(new_tot)
                if upd_rows:
                    cache[ds] = (np.concatenate(upd_rows), np.concatenate(upd_vals))
                else:
                    cache[ds] = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64))

        rows_u, vals_u = cache[ds]
        if len(rows_u) > 0:
            tot[rows_u] = vals_u
        return tot, lib_v, cut_v

    return hook


def main() -> None:
    cube_dir = INPUTS / "dev04_cube"
    manifest, molecules, base, channels = DC.load_cube(
        cube_dir, channels=["ranker_ens4", "glacier_v2", "flare_v1_v2", "iceberg_backfill", "lib_t1a"]
    )
    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    cv2_cfg, _ = scv2.load_config(spec["combiner_json"])

    # Identify exact no_g2 + has_ice molecules in dev04
    has_g2 = channels["glacier_v2"]["g2_hybrid"].notna().groupby(base["molecule_id"]).any()
    has_ice = channels["iceberg_backfill"]["iceberg_hybrid"].notna().groupby(base["molecule_id"]).any()
    molecules = molecules.copy()
    molecules["has_g2"] = molecules["molecule_id"].map(has_g2).fillna(False).astype(bool)
    molecules["has_ice"] = molecules["molecule_id"].map(has_ice).fillna(False).astype(bool)

    d04 = molecules[molecules["is_dev04"].astype(bool)]
    no_g2_ice = d04[(~d04["has_g2"]) & d04["has_ice"]]
    no_g2_mids = set(no_g2_ice["molecule_id"].astype(str))
    print(f"Target no_g2+has_ice dev04 molecules: {len(no_g2_mids)}")

    # Baseline (wave_d_s4_t1a)
    base_df_res = judge.score_arrangement_on_cube(molecules, base, channels, spec, tier="dev04", cube_dir=cube_dir)
    base_res = base_df_res.set_index("molecule_id")

    # Also inspect individual channel MRRs on the 38 no_g2 molecules
    sub_no_g2 = base[base["molecule_id"].astype(str).isin(no_g2_mids) & base["in_shortlist"].astype(bool)]
    print("\n--- Standalone channel MRR@25 on 38 no_g2+ice dev04 molecules (shortlist only) ---")
    for label, col_arr in [
        ("iceberg_hybrid", channels["iceberg_backfill"]["iceberg_hybrid"].to_numpy(np.float64)),
        ("ranker_ens4_z", channels["ranker_ens4"]["cos_ens4_zscore_mean"].to_numpy(np.float64)),
        ("flare_v1", channels["flare_v1_v2"]["flare_v1_score_legacy"].to_numpy(np.float64)),
        ("flare_v2", channels["flare_v1_v2"]["flare_v2_score_fe"].to_numpy(np.float64)),
    ]:
        rrs_all, rrs_np, rrs_gnps = [], [], []
        for mid, grp in sub_no_g2.groupby("molecule_id"):
            idx = grp.index.to_numpy()
            vals = col_arr[idx]
            ans = grp["is_answer"].to_numpy(bool)
            order = np.argsort(-np.nan_to_num(vals, nan=-1e9), kind="mergesort")
            pos = np.flatnonzero(ans[order])
            rr = 1.0 / (pos[0] + 1) if len(pos) > 0 and pos[0] < 25 else 0.0
            rrs_all.append(rr)
            ds = str(grp["dataset"].iloc[0])
            if ds == "gnps_timstof_stress":
                rrs_gnps.append(rr)
            else:
                rrs_np.append(rr)
        print(f"  {label:16s}: all38={np.mean(rrs_all):.4f}  np16={np.mean(rrs_np):.4f}  gnps22={np.mean(rrs_gnps):.4f}")

    # Sweep w_bf across grid
    grid_results: dict[str, Any] = {}
    per_mol_by_w: dict[float, pd.DataFrame] = {}
    print("\n--- w_bf grid sweep on dev04 (noref MRR@25) ---")
    for w_bf in W_BF_GRID:
        hook = make_wbf_hook(w_bf, no_g2_mids, cv2_cfg, base, channels, spec)
        res = judge.score_arrangement_on_cube(molecules, base, channels, spec, tier="dev04", hook=hook, cube_dir=cube_dir)
        per_mol_by_w[w_bf] = res.set_index("molecule_id")
        # Verify with_g2 bit-exactness
        with_g2_mids = set(d04[d04["has_g2"]]["molecule_id"].astype(str))
        diff_with_g2 = np.max(np.abs(per_mol_by_w[w_bf].loc[list(with_g2_mids), "rr_noref"] - base_res.loc[list(with_g2_mids), "rr_noref"]))
        assert diff_with_g2 == 0.0, f"with_g2 drifted by {diff_with_g2}!"

        cmp = judge.compare_per_molecule(molecules, base_df_res, res, tier="dev04", n_boot=2000)
        np_na_k_mask = (molecules["is_dev04"].astype(bool)) & (molecules["dataset"] != "gnps_timstof_stress") & (molecules["regime"] == "pos_na_k")
        na_k_mids = molecules.loc[np_na_k_mask, "molecule_id"].astype(str).tolist()
        all38_mids = sorted(no_g2_mids)
        d_na_k = float(per_mol_by_w[w_bf].loc[na_k_mids, "rr_noref"].mean() - base_res.loc[na_k_mids, "rr_noref"].mean())
        d_all38 = float(per_mol_by_w[w_bf].loc[all38_mids, "rr_noref"].mean() - base_res.loc[all38_mids, "rr_noref"].mean())
        d_np04 = cmp["noref"]["np_0_4"]["diff"]
        d_dev04 = cmp["noref"]["dev_0_4"]["diff"]
        d_gnps = cmp["noref"]["gnps_0_4"]["diff"]
        print(
            f"  w_bf={w_bf:8.5f} | all38={per_mol_by_w[w_bf].loc[all38_mids, 'rr_noref'].mean():.4f} ({d_all38:+.4f})"
            f" | np_pos_na_k(15)={per_mol_by_w[w_bf].loc[na_k_mids, 'rr_noref'].mean():.4f} ({d_na_k:+.4f})"
            f" | np_0_4={d_np04:+.5f} | gnps_0_4={d_gnps:+.5f} | dev_0_4={d_dev04:+.5f}"
        )
        grid_results[f"{w_bf:.6f}"] = {
            "w_bf": w_bf,
            "all38_mrr_noref": float(per_mol_by_w[w_bf].loc[all38_mids, "rr_noref"].mean()),
            "all38_diff_noref": d_all38,
            "np_pos_na_k_15_mrr_noref": float(per_mol_by_w[w_bf].loc[na_k_mids, "rr_noref"].mean()),
            "np_pos_na_k_15_diff_noref": d_na_k,
            "np_0_4_diff_noref": d_np04,
            "gnps_0_4_diff_noref": d_gnps,
            "dev_0_4_diff_noref": d_dev04,
        }

    # Strict 5-fold OOF selection of w_bf over folds 0..4 (on no_g2_ice molecules)
    print("\n--- Strict 5-fold OOF selection of w_bf ---")
    oof_rr_noref = base_res["rr_noref"].copy()
    oof_rr_twins = base_res["rr_twins"].copy()
    oof_rr_nolib = base_res["rr_nolib"].copy()
    oof_chosen: dict[str, float] = {}
    folds = sorted(no_g2_ice["fold"].astype(str).unique().tolist())
    for f in folds:
        tr_mids = no_g2_ice.loc[no_g2_ice["fold"].astype(str) != f, "molecule_id"].astype(str).tolist()
        te_mids = no_g2_ice.loc[no_g2_ice["fold"].astype(str) == f, "molecule_id"].astype(str).tolist()
        best_w = max(W_BF_GRID, key=lambda w: float(per_mol_by_w[w].loc[tr_mids, "rr_noref"].mean()))
        oof_chosen[f] = best_w
        oof_rr_noref.loc[te_mids] = per_mol_by_w[best_w].loc[te_mids, "rr_noref"]
        oof_rr_twins.loc[te_mids] = per_mol_by_w[best_w].loc[te_mids, "rr_twins"]
        oof_rr_nolib.loc[te_mids] = per_mol_by_w[best_w].loc[te_mids, "rr_nolib"]
        tr_diff = float(per_mol_by_w[best_w].loc[tr_mids, "rr_noref"].mean() - base_res.loc[tr_mids, "rr_noref"].mean())
        te_diff = float(per_mol_by_w[best_w].loc[te_mids, "rr_noref"].mean() - base_res.loc[te_mids, "rr_noref"].mean())
        print(f"  fold={f} (n_te={len(te_mids):2d}): chosen w_bf={best_w:.5f} | tr_diff={tr_diff:+.4f} | te_diff={te_diff:+.4f}")

    oof_df = base_df_res.copy()
    oof_df["rr_noref"] = oof_df["molecule_id"].map(oof_rr_noref)
    oof_df["rr_twins"] = oof_df["molecule_id"].map(oof_rr_twins)
    oof_df["rr_nolib"] = oof_df["molecule_id"].map(oof_rr_nolib)
    oof_cmp = judge.compare_per_molecule(molecules, base_df_res, oof_df, tier="dev04", n_boot=10000)
    verdict, reasons = judge.decide_verdict(oof_cmp)
    np_na_k_mask = (molecules["is_dev04"].astype(bool)) & (molecules["dataset"] != "gnps_timstof_stress") & (molecules["regime"] == "pos_na_k")
    na_k_mids = molecules.loc[np_na_k_mask, "molecule_id"].astype(str).tolist()
    oof_na_k_diff = float(oof_rr_noref.loc[na_k_mids].mean() - base_res.loc[na_k_mids, "rr_noref"].mean())
    oof_all38_diff = float(oof_rr_noref.loc[sorted(no_g2_mids)].mean() - base_res.loc[sorted(no_g2_mids), "rr_noref"].mean())
    print(f"\nOOF Verdict: {verdict} ({reasons})")
    print(f"  OOF all38 diff_noref: {oof_all38_diff:+.4f}")
    print(f"  OOF np_pos_na_k(15) diff_noref: {oof_na_k_diff:+.4f}")
    print(f"  OOF np_0_4 diff_noref: {oof_cmp['noref']['np_0_4']['diff']:+.5f} {oof_cmp['noref']['np_0_4']['ci95']}")
    print(f"  OOF dev_0_4 diff_noref: {oof_cmp['noref']['dev_0_4']['diff']:+.5f} {oof_cmp['noref']['dev_0_4']['ci95']}")

    out = {
        "n_no_g2_ice": len(no_g2_mids),
        "grid_results": grid_results,
        "oof_chosen_by_fold": oof_chosen,
        "oof_all38_diff_noref": oof_all38_diff,
        "oof_np_pos_na_k_15_diff_noref": oof_na_k_diff,
        "oof_verdict": verdict,
        "oof_reasons": reasons,
        "oof_report": oof_cmp,
    }
    (OUT_DIR / "part48a_wbf_sweep.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {OUT_DIR / 'part48a_wbf_sweep.json'}")


if __name__ == "__main__":
    main()
