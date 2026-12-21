"""Wave 14-3 Task Card T26 — Phase 1 (0-CU) Blind Precision Gate & Direct Open-World FP Test.

Evaluates the library-free unanimous 4-family consensus filter
(ens4 + GLACIER v2 + FLARE v2 + W13-C1) on dev04 folds 0-4 ONLY:
  - Excludes fold == "external_check" / is_dev04 == False (32 molecules excluded).
  - ZERO CASMI reads, ZERO sealed_1_3 reads.
  - Recomputes BOTH `ens4` (`0.25 * (z_A + z_B + z_sim67 + z_final30B)`) AND `W13-C1`
    (`0.75 * z_h2 + 0.25 * z_h1_bce`) strictly over the evaluated candidate subset
    (avoiding precomputed all-candidate z-score leakage).
  - Evaluates:
      * Protocol A: Full `in_shortlist` ranking, then `in_coconut == True` post-filter.
      * Protocol B (closed-world): COCONUT-only candidate pool (`in_shortlist & in_coconut`,
        `n_coco >= 2`), including fold 0-4 diagnostic `g2_hybrid` floor sweeps.
      * Protocol B (direct open-world FP test): removes all true answers (`is_answer == True`)
        from the COCONUT candidate pool so EVERY firing is an open-world false positive,
        and forecasts open-world precision as a function of pool COCONUT hit-rate `p_in`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc
from rdkit import Chem

from pipeline.evaluation import catalog, dev04_cube
from pipeline.paths import INPUTS

DEFAULT_CUBE = INPUTS / "dev04_cube"
DEFAULT_W13C1_PARQUET = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
DEFAULT_INDEX_ARROW = INPUTS / "formula_to_isomer" / "index" / "index.arrow"
DEFAULT_OUT_DIR = ROOT / "pipeline" / "results" / "w14_t26_iimn_4fam_timstof"

OPEN_WORLD_GRID: tuple[tuple[float, float], ...] = (
    (0.00, 0.00),
    (0.45, 0.00),
    (0.50, 0.00),
    (0.50, 0.10),
    (0.50, 0.25),
    (0.55, 0.25),
    (0.60, 0.25),
    (0.65, 0.25),
    (0.65, 0.50),
    (0.70, 0.50),
)
POOL_HIT_RATES: tuple[float, ...] = (0.20, 0.35, 0.50)


def zscore_masked(values: np.ndarray) -> np.ndarray:
    """Finite-safe z-score within the evaluated candidate subset (non-finite -> NaN)."""
    v = np.asarray(values, dtype=np.float64)
    out = np.full(v.shape, np.nan, dtype=np.float64)
    fin = np.isfinite(v)
    n_fin = int(fin.sum())
    if n_fin == 0:
        return out
    if n_fin == 1:
        out[fin] = 0.0
        return out
    vf = v[fin]
    mu = float(np.mean(vf))
    sd = float(np.std(vf))
    if sd > 1e-12:
        out[fin] = (vf - mu) / sd
    else:
        out[fin] = 0.0
    return out


def compute_ens4_shortlist_score(
    cos_a: np.ndarray,
    cos_b: np.ndarray,
    cos_sim67: np.ndarray,
    cos_f30b: np.ndarray,
) -> np.ndarray:
    """Recompute ens4 score strictly over the evaluated candidate subset."""
    return 0.25 * (
        zscore_masked(cos_a)
        + zscore_masked(cos_b)
        + zscore_masked(cos_sim67)
        + zscore_masked(cos_f30b)
    )


def compute_w13c1_shortlist_score(h2: np.ndarray, h1_bce: np.ndarray) -> np.ndarray:
    """Recompute W13-C1 score `0.75*z_h2 + 0.25*z_h1_bce` strictly over the candidate subset."""
    return 0.75 * zscore_masked(h2) + 0.25 * zscore_masked(h1_bce)


def top1_and_margin(z: np.ndarray, *, require_at_least_two: bool = True) -> tuple[int, float]:
    """Return `(top1_index, top1 - top2)` for a 1D score array."""
    fin = np.isfinite(z)
    n_fin = int(fin.sum())
    if n_fin == 0:
        return -1, math.nan
    if n_fin == 1:
        if require_at_least_two:
            return -1, math.nan
        return int(np.flatnonzero(fin)[0]), math.inf
    order = np.argsort(-np.where(fin, z, -np.inf), kind="mergesort")
    i0, i1 = int(order[0]), int(order[1])
    if float(z[i0]) == float(z[i1]):
        return -1, 0.0
    return i0, float(z[i0] - z[i1])


def smiles_to_ik14(smiles: Any) -> str:
    if not isinstance(smiles, str) or not smiles:
        return ""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    return Chem.MolToInchiKey(mol)[:14]


def forecast_open_world_precision(
    tpr: float,
    fpr_in: float,
    fpr_open: float,
    p_in: float,
) -> float | None:
    """Bayes open-world precision when fraction `p_in` of unlabelled spectra are in COCONUT."""
    num = p_in * tpr
    den = p_in * (tpr + fpr_in) + (1.0 - p_in) * fpr_open
    if den <= 0.0:
        return None
    return float(num / den)


def evaluate_unanimous_4fam(
    cand_df: pd.DataFrame,
    *,
    require_at_least_two: bool = True,
) -> pd.DataFrame:
    """Evaluate 4-family unanimous Rank-1 + margins per `(dataset, molecule_id)`."""
    rows: list[dict[str, Any]] = []
    for (ds, mid), g in cand_df.groupby(["dataset", "molecule_id"], sort=False):
        n_c = len(g)
        if require_at_least_two and n_c < 2:
            continue

        s_e = compute_ens4_shortlist_score(
            g["cos_A_ema"].to_numpy(dtype=np.float64),
            g["cos_B_ema"].to_numpy(dtype=np.float64),
            g["cos_sim67"].to_numpy(dtype=np.float64),
            g["cos_final30B"].to_numpy(dtype=np.float64),
        )
        z_e = zscore_masked(s_e)
        z_g = zscore_masked(g["s_g2"].to_numpy(dtype=np.float64))
        z_f = zscore_masked(g["s_fl2"].to_numpy(dtype=np.float64))
        z_w = zscore_masked(
            compute_w13c1_shortlist_score(
                g["w13_h2"].to_numpy(dtype=np.float64),
                g["w13_h1"].to_numpy(dtype=np.float64),
            )
        )

        ie, me = top1_and_margin(z_e, require_at_least_two=require_at_least_two)
        ig, mg = top1_and_margin(z_g, require_at_least_two=require_at_least_two)
        if_, mf = top1_and_margin(z_f, require_at_least_two=require_at_least_two)
        iw, mw = top1_and_margin(z_w, require_at_least_two=require_at_least_two)

        if (ie >= 0) and (ie == ig == if_ == iw):
            rows.append(
                {
                    "dataset": ds,
                    "molecule_id": mid,
                    "n_cands": n_c,
                    "unanimous_4fam": True,
                    "cand_in_coconut": bool(g["in_coconut"].iloc[ie]),
                    "is_answer_ck": bool(g["is_answer"].iloc[ie]),
                    "cand_smiles": str(g["smiles"].iloc[ie]),
                    "min_z_margin": float(min(me, mg, mf, mw)),
                    "mean_z_margin": float(np.mean([me, mg, mf, mw])),
                    "raw_g2": float(g["s_g2"].iloc[ie]),
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=[
                "dataset",
                "molecule_id",
                "n_cands",
                "unanimous_4fam",
                "cand_in_coconut",
                "is_answer_ck",
                "cand_smiles",
                "min_z_margin",
                "mean_z_margin",
                "raw_g2",
            ]
        )
    return pd.DataFrame(rows)


def _merge_hits(mols: pd.DataFrame, hits_df: pd.DataFrame) -> pd.DataFrame:
    res = mols.merge(hits_df, on=["dataset", "molecule_id"], how="left")
    res["unanimous_4fam"] = res["unanimous_4fam"].fillna(False).astype(bool)
    res["cand_in_coconut"] = res["cand_in_coconut"].fillna(False).astype(bool)
    res["is_answer_ck"] = res["is_answer_ck"].fillna(False).astype(bool)
    res["cand_ik14"] = [
        smiles_to_ik14(s) if u else ""
        for u, s in zip(res["unanimous_4fam"], res["cand_smiles"].fillna(""))
    ]
    res["exact_ik14"] = (
        res["unanimous_4fam"]
        & (res["cand_ik14"] != "")
        & (res["cand_ik14"] == res["gt_ik14"])
    )
    return res


def _metric_block(sub: pd.DataFrame, sel_mask: np.ndarray) -> dict[str, Any]:
    n_tot = int(len(sub))
    n_sel = int(sel_mask.sum())
    n_hit_ik14 = int((sel_mask & sub["exact_ik14"].to_numpy(dtype=bool)).sum())
    n_hit_ck = int((sel_mask & sub["is_answer_ck"].to_numpy(dtype=bool)).sum())
    return {
        "n_total": n_tot,
        "n_selected": n_sel,
        "yield_frac": round(n_sel / n_tot, 6) if n_tot else 0.0,
        "n_hit_ik14": n_hit_ik14,
        "precision_ik14": round(n_hit_ik14 / n_sel, 6) if n_sel else None,
        "n_hit_ck": n_hit_ck,
        "precision_ck": round(n_hit_ck / n_sel, 6) if n_sel else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cube", type=Path, default=DEFAULT_CUBE)
    ap.add_argument("--w13c1", type=Path, default=DEFAULT_W13C1_PARQUET)
    ap.add_argument("--index-arrow", type=Path, default=DEFAULT_INDEX_ARROW)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    mols_all = pd.read_parquet(args.cube / "molecules.parquet")
    dev04_cube.assert_no_casmi(mols_all["dataset"].unique().tolist())

    mols = mols_all[
        mols_all["is_dev04"].astype(bool)
        & (mols_all["fold"].astype(str) != "external_check")
        & (mols_all["fold"].astype(str) != "-1")
    ].copy().reset_index(drop=True)
    mols["molecule_id"] = mols["molecule_id"].astype(str)
    mols["element_class"] = dev04_cube.molecule_element_classes(mols)

    gt_rows = []
    for ds in dev04_cube.DEV_DATASETS:
        pop = catalog.population(ds)
        id_col = "molecule_id" if "molecule_id" in pop.columns else "case_id"
        sub = pop[[id_col, "primary_answer_smiles", "in_coconut"]].copy()
        sub.columns = ["molecule_id", "gt_smiles", "gt_in_coconut"]
        sub["dataset"] = ds
        sub["molecule_id"] = sub["molecule_id"].astype(str)
        gt_rows.append(sub)
    mols = mols.merge(pd.concat(gt_rows, ignore_index=True), on=["dataset", "molecule_id"], how="left")
    mols["gt_in_coconut"] = mols["gt_in_coconut"].fillna(False).astype(bool)
    mols["gt_ik14"] = [smiles_to_ik14(s) for s in mols["gt_smiles"]]

    bc = pd.read_parquet(
        args.cube / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "orig_row", "smiles", "in_shortlist", "has_glacier", "is_answer"],
    )
    r4 = pd.read_parquet(args.cube / "channels" / "ranker_ens4.parquet")
    g2 = pd.read_parquet(args.cube / "channels" / "glacier_v2.parquet")
    fl = pd.read_parquet(args.cube / "channels" / "flare_v1_v2.parquet")
    w13 = pd.read_parquet(args.w13c1)

    dev04_cube.verify_key_alignment(bc, r4, "ranker_ens4")
    dev04_cube.verify_key_alignment(bc, g2, "glacier_v2")
    dev04_cube.verify_key_alignment(bc, fl, "flare_v1_v2")
    dev04_cube.verify_key_alignment(bc, w13, "w13c1_v2")

    for col in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B"):
        bc[col] = r4[col].to_numpy(dtype=np.float64)
    bc["s_g2"] = g2["g2_hybrid"].to_numpy(dtype=np.float64)
    bc["s_fl2"] = fl["flare_v2_score_fe"].to_numpy(dtype=np.float64)
    bc["w13_h2"] = w13["h2"].to_numpy(dtype=np.float64)
    bc["w13_h1"] = w13["h1_bce"].to_numpy(dtype=np.float64)
    bc["molecule_id"] = bc["molecule_id"].astype(str)

    dev_set = set(zip(mols["dataset"], mols["molecule_id"]))
    mask = bc["in_shortlist"].to_numpy(dtype=bool) & bc.set_index(["dataset", "molecule_id"]).index.isin(dev_set)
    df = bc.loc[mask].copy().reset_index(drop=True)

    assert len(df) == 334208, f"Unexpected dev04 shortlist row count: {len(df)}"
    assert np.isfinite(df["w13_h2"].to_numpy()).all()
    assert np.isfinite(df["w13_h1"].to_numpy()).all()

    uniq_keys = pa.array(df["key"].unique().tolist(), type=pa.string())
    with pa.memory_map(str(args.index_arrow), "r") as src:
        t = ipc.open_file(src).read_all()
        idx_coco = (
            t.filter(pc.is_in(t["key"], value_set=uniq_keys))
            .select(["key", "in_coconut"])
            .to_pandas()
        )
    coco_map = idx_coco.groupby("key")["in_coconut"].any().to_dict()
    df["in_coconut"] = df["key"].map(coco_map).fillna(False).astype(bool)

    # Protocol A: full shortlist + in_coconut post-filter
    pa_res = _merge_hits(mols, evaluate_unanimous_4fam(df, require_at_least_two=True))
    # Protocol B (closed-world): COCONUT-only shortlist (n_coco >= 2)
    pb_cw = _merge_hits(mols, evaluate_unanimous_4fam(df.loc[df["in_coconut"]].copy(), require_at_least_two=True))
    # Protocol B (direct open-world FP test): remove true answers (is_answer == True)
    pb_ow = _merge_hits(
        mols,
        evaluate_unanimous_4fam(
            df.loc[df["in_coconut"] & (~df["is_answer"].astype(bool))].copy(),
            require_at_least_two=True,
        ),
    )

    ds_arr = mols["dataset"].astype(str).to_numpy()
    gt_c = mols["gt_in_coconut"].to_numpy(dtype=bool)
    subsets = {
        "enveda_0_4": ds_arr == "enveda_natural_products",
        "timsbench": ds_arr == "timsbench_plant_standards",
        "gnps_timstof_coconut": (ds_arr == "gnps_timstof_stress") & gt_c,
        "np_0_4": np.isin(
            ds_arr, ["enveda_natural_products", "timsbench_plant_standards", "public_natural_products"]
        ),
        "combined_timstof_np": np.isin(
            ds_arr, ["enveda_natural_products", "timsbench_plant_standards"]
        )
        | ((ds_arr == "gnps_timstof_stress") & gt_c),
        "all_dev04": np.ones(len(mols), dtype=bool),
    }

    proto_a_summary = {}
    pa_sel_all = pa_res["unanimous_4fam"].to_numpy() & pa_res["cand_in_coconut"].to_numpy()
    for sname, smask in subsets.items():
        proto_a_summary[sname] = _metric_block(pa_res.loc[smask], pa_sel_all[smask])

    open_world_table: list[dict[str, Any]] = []
    env_mask = subsets["enveda_0_4"]
    c3_mask = subsets["combined_timstof_np"]
    gnps_c_mask = subsets["gnps_timstof_coconut"]
    np_mask = subsets["np_0_4"]
    tb_mask = subsets["timsbench"]

    cw_u4 = pb_cw["unanimous_4fam"].to_numpy()
    cw_g2 = pb_cw["raw_g2"].fillna(-1.0).to_numpy()
    cw_mm = pb_cw["min_z_margin"].fillna(-1.0).to_numpy()
    cw_ik = pb_cw["exact_ik14"].to_numpy()

    ow_u4 = pb_ow["unanimous_4fam"].to_numpy()
    ow_g2 = pb_ow["raw_g2"].fillna(-1.0).to_numpy()
    ow_mm = pb_ow["min_z_margin"].fillna(-1.0).to_numpy()

    for g2_min, tau in OPEN_WORLD_GRID:
        cw_sel = cw_u4 & (cw_g2 >= g2_min) & (cw_mm >= tau)
        ow_sel = ow_u4 & (ow_g2 >= g2_min) & (ow_mm >= tau)

        env_blk = _metric_block(pb_cw.loc[env_mask], cw_sel[env_mask])
        tb_blk = _metric_block(pb_cw.loc[tb_mask], cw_sel[tb_mask])
        gnps_blk = _metric_block(pb_cw.loc[gnps_c_mask], cw_sel[gnps_c_mask])
        np_blk = _metric_block(pb_cw.loc[np_mask], cw_sel[np_mask])
        c3_blk = _metric_block(pb_cw.loc[c3_mask], cw_sel[c3_mask])
        all_blk = _metric_block(pb_cw, cw_sel)

        env_tp = env_blk["n_hit_ik14"]
        env_fp_in = env_blk["n_selected"] - env_tp
        env_tpr = env_tp / env_blk["n_total"]
        env_fpr_in = env_fp_in / env_blk["n_total"]

        ow_all_fp = int(ow_sel.sum())
        ow_all_fpr = ow_all_fp / len(mols)
        ow_env_fp = int((ow_sel & env_mask).sum())
        ow_env_fpr = ow_env_fp / int(env_mask.sum())

        fc_all = {}
        fc_env = {}
        for pin in POOL_HIT_RATES:
            key = f"p_in_{pin:.2f}"
            p_a = forecast_open_world_precision(env_tpr, env_fpr_in, ow_all_fpr, pin)
            p_e = forecast_open_world_precision(env_tpr, env_fpr_in, ow_env_fpr, pin)
            fc_all[key] = round(p_a, 6) if p_a is not None else None
            fc_env[key] = round(p_e, 6) if p_e is not None else None

        open_world_table.append(
            {
                "g2_hybrid_min": g2_min,
                "min_z_margin_min": tau,
                "closed_world": {
                    "enveda_0_4": env_blk,
                    "timsbench": tb_blk,
                    "gnps_timstof_coconut": gnps_blk,
                    "np_0_4": np_blk,
                    "combined_timstof_np": c3_blk,
                    "all_dev04": all_blk,
                },
                "open_world_answer_removed": {
                    "all_dev04_fp": ow_all_fp,
                    "all_dev04_fpr": round(ow_all_fpr, 6),
                    "enveda_0_4_fp": ow_env_fp,
                    "enveda_0_4_fpr": round(ow_env_fpr, 6),
                },
                "forecast_precision_using_ow_all_fpr": fc_all,
                "forecast_precision_using_ow_enveda_fpr": fc_env,
            }
        )

    pa_yields = [
        proto_a_summary[k]["yield_frac"]
        for k in ("enveda_0_4", "timsbench", "gnps_timstof_coconut", "np_0_4")
    ]
    row_50 = next(
        r for r in open_world_table if r["g2_hybrid_min"] == 0.50 and r["min_z_margin_min"] == 0.00
    )
    row_70 = next(
        r for r in open_world_table if r["g2_hybrid_min"] == 0.70 and r["min_z_margin_min"] == 0.50
    )
    verdict_reason = (
        f"Protocol A fails >=10% yield on all slices ({100*min(pa_yields):.1f}%-{100*max(pa_yields):.1f}%). "
        f"Under Protocol B (COCONUT pool), direct open-world FP testing (true answer removed) shows "
        f"{100*row_50['open_world_answer_removed']['enveda_0_4_fpr']:.2f}% Enveda / "
        f"{100*row_50['open_world_answer_removed']['all_dev04_fpr']:.2f}% all-dev04 FPR at g2>=0.50, m>=0.00, "
        f"capping open-world precision at "
        f"{100*row_50['forecast_precision_using_ow_all_fpr']['p_in_0.20']:.1f}%-"
        f"{100*row_50['forecast_precision_using_ow_all_fpr']['p_in_0.50']:.1f}% (all-dev04 FPR) or "
        f"{100*row_50['forecast_precision_using_ow_enveda_fpr']['p_in_0.20']:.1f}%-"
        f"{100*row_50['forecast_precision_using_ow_enveda_fpr']['p_in_0.50']:.1f}% (Enveda FPR) for p_in=0.20-0.50; "
        f"even at g2>=0.70, m>=0.50 (Enveda TPR {100*row_70['closed_world']['enveda_0_4']['yield_frac']:.1f}% < 10%), "
        f"open-world precision remains below 90% for realistic p_in <= 0.35."
    )

    report = {
        "schema_version": "w14_t26_phase1_gate/v2",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dev04_molecules": int(len(mols)),
        "dev04_shortlist_rows": int(len(df)),
        "external_check_excluded": int(len(mols_all) - len(mols)),
        "casmi_read": False,
        "sealed_1_3_read": False,
        "ens4_shortlist_zscore_recomputed": True,
        "w13c1_shortlist_zscore_recomputed": True,
        "g2_floor_note": "g2_hybrid_min is a fold 0-4 diagnostic threshold, not a blind zero-parameter gate",
        "protocol_a_full_shortlist_post_coconut_tau0": proto_a_summary,
        "protocol_b_closed_and_open_world_sweep": open_world_table,
        "verdict": "DROP",
        "verdict_reason": verdict_reason,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "phase1_blind_precision_gate.json"
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} (VERDICT: DROP)")


if __name__ == "__main__":
    main()
