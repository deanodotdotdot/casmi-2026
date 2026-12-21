"""Part 3A: Complete W13-C1 Weight Curve (dev04_cube + boardsim_ac) & Forensic Audit.

Strict rules:
  - 0-CU local CPU only (`OMP_NUM_THREADS=1`, `nice -n 10`).
  - ZERO CASMI reads (`assert_no_casmi` enforced; `casmi_files_read = 0`).
  - Exact per-molecule `stdR == 1.0000` variance lock (`0%` prior shrinkage, `w >= 0`).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem import rdMolDescriptors  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.isomer_rank import combiner  # noqa: E402
from pipeline.paths import DEV04_CUBE, INPUTS  # noqa: E402
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c  # noqa: E402
from pipeline.subformula_ranker.scorer import apply_variance_locked_blend, parse_collision_energy  # noqa: E402
from pipeline.subformula_ranker.tokenizer import TokenizerConfig, tokenize_spectrum  # noqa: E402

W13C1_SCORES_PQ = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "part3a_curves_and_forensics.json"

WEIGHTS: tuple[float, ...] = (0.015, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30)
VARIANTS: tuple[tuple[str, float], ...] = (
    ("h75_25", 0.25),
    ("h50_50", 0.50),
    ("pure_h2", 0.00),
    ("pure_h1_bce", 1.00),
)
MODES: tuple[str, ...] = ("noref", "twins", "nolib")
SLICES: tuple[str, ...] = (
    "enveda_0_4",
    "timsbench",
    "np_0_4",
    "np_cho",
    "gnps_0_4",
    "dev_0_4",
    "dev_pubchem_only",
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def align_w13c1_to_base(base: pd.DataFrame) -> dict[str, np.ndarray]:
    df = pd.read_parquet(
        W13C1_SCORES_PQ,
        columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce", "h1_tani", "z_h2", "z_h1_bce", "z_h1_tani"],
    )
    DC.assert_no_casmi(df["dataset"].unique().tolist())
    key_df = base[["dataset", "molecule_id", "key", "orig_row"]].copy()
    key_df["_row_idx"] = np.arange(len(key_df), dtype=np.int64)
    merged = key_df.merge(df, on=["dataset", "molecule_id", "key", "orig_row"], how="left")
    merged = merged.sort_values("_row_idx")
    return {c: merged[c].to_numpy(dtype=np.float64) for c in ("h2", "h1_bce", "h1_tani", "z_h2", "z_h1_bce", "z_h1_tani")}


def run_dev04_weight_curves(
    cube_dir: Path,
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    chans: dict[str, pd.DataFrame],
    spec: dict[str, Any],
    c1_arrs: dict[str, np.ndarray],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, pd.DataFrame]]:
    _log("=== [1/3] dev04_cube weight curves (4 variants x 9 weights, 3 modes, 7 slices) ===")
    t0 = time.monotonic()

    # Pre-split c1_arrs by dataset for fast lookup inside hook
    ds_arr = base["dataset"].astype(str).to_numpy()
    c1_by_ds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for ds in DC.DEV_DATASETS:
        mask = ds_arr == ds
        c1_by_ds[ds] = (
            np.nan_to_num(c1_arrs["z_h2"][mask], nan=0.0),
            np.nan_to_num(c1_arrs["z_h1_bce"][mask], nan=0.0),
        )

    base_pm = J.score_arrangement_on_cube(
        molecules, base, chans, spec, tier="dev04", modes=MODES, hook=apply_t1a_v2_t1c, cube_dir=cube_dir
    )

    # Record baseline slice means
    base_cmp_self = J.compare_per_molecule(molecules, base_pm, base_pm, tier="dev04", modes=MODES, n_boot=200)
    baseline_means: dict[str, dict[str, float]] = {}
    for m in MODES:
        baseline_means[m] = {s: round(float(base_cmp_self[m][s]["base"]), 5) for s in SLICES if s in base_cmp_self[m]}

    curves: dict[str, dict[str, Any]] = {}
    saved_pm: dict[str, pd.DataFrame] = {"base": base_pm}
    max_std_err_all = 0.0

    for vname, h1_frac in VARIANTS:
        curves[vname] = {}
        for w in WEIGHTS:
            std_errs: list[float] = []

            def _make_hook(weight_val: float, hf_val: float):
                def _hook(ds: str, ctx: dict[str, Any]):
                    DC.assert_no_casmi([ds])
                    tot_base, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
                    short = np.asarray(ctx["short"], dtype=bool)
                    sl_idx = np.flatnonzero(short)
                    if len(sl_idx) == 0:
                        return tot_base, lib_v, cut_v
                    zh2_ds, zh1_ds = c1_by_ds[str(ds)]
                    zh2_sl = zh2_ds[sl_idx]
                    zh1_sl = zh1_ds[sl_idx]

                    cand = ctx["candidates"]
                    prior = np.nan_to_num(cand["prior"].to_numpy(dtype=np.float64), nan=0.0)
                    sp_spec = ctx.get("spec") or {}
                    a_w = float(combiner.resolve(sp_spec.get("weight_set")).get("a", 0.0)) if sp_spec.get("weight_set") else 0.0
                    fllr = (
                        np.nan_to_num(cand["formula_llr"].to_numpy(dtype=np.float64), nan=0.0)
                        if "formula_llr" in cand.columns
                        else np.zeros(len(cand), dtype=np.float64)
                    )
                    sp_base_sl = np.nan_to_num(tot_base[sl_idx], nan=0.0) - prior[sl_idx] - a_w * fllr[sl_idx]
                    mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
                    n_mol = len(ctx["mols"])
                    sp_new_sl, diag = apply_variance_locked_blend(
                        sp_base_sl, zh2_sl, zh1_sl, mol_arr[sl_idx], n_mol, weight=weight_val, h1_frac=hf_val
                    )
                    std_errs.append(float(diag["max_abs_std_ratio_err"]))
                    tot_new = tot_base.copy()
                    tot_new[sl_idx] = tot_base[sl_idx] + (sp_new_sl - sp_base_sl)
                    return tot_new, lib_v, cut_v

                return _hook

            pm = J.score_arrangement_on_cube(
                molecules, base, chans, spec, tier="dev04", modes=MODES, hook=_make_hook(w, h1_frac), cube_dir=cube_dir
            )
            if vname in ("h75_25", "h50_50") and w in (0.015, 0.05, 0.10, 0.15, 0.20, 0.25):
                saved_pm[f"{vname}_w{w:.3f}"] = pm

            cmp = J.compare_per_molecule(molecules, base_pm, pm, tier="dev04", modes=MODES, n_boot=1000)
            m_err = max(std_errs) if std_errs else 0.0
            max_std_err_all = max(max_std_err_all, m_err)

            entry: dict[str, Any] = {
                "weight": w,
                "h1_frac": h1_frac,
                "max_abs_std_ratio_err": round(m_err, 10),
                "modes": {},
            }
            for m in MODES:
                entry["modes"][m] = {}
                for s in SLICES:
                    if s in cmp[m]:
                        d = cmp[m][s]
                        entry["modes"][m][s] = {
                            "base": round(float(d["base"]), 5),
                            "val": round(float(d["variant"]), 5),
                            "diff": round(float(d["diff"]), 5),
                            "ci95": [round(float(d["ci95"][0]), 5), round(float(d["ci95"][1]), 5)],
                            "better": int(d["better"]),
                            "worse": int(d["worse"]),
                            "top1_base": int(d["top1_base"]),
                            "top1_var": int(d["top1_var"]),
                            "n": int(d["n"]),
                        }
            strict_ok = all(
                entry["modes"][m]["enveda_0_4"]["diff"] >= -1e-9 and entry["modes"][m]["timsbench"]["diff"] >= -1e-9
                for m in MODES
            )
            entry["strict_env_tb_ge_0"] = strict_ok
            curves[vname][f"{w:.3f}"] = entry

            nr = entry["modes"]["noref"]
            _log(
                f"  {vname:11s} w={w:.3f} [{'PASS' if strict_ok else 'FAIL'}] "
                f"env={nr['enveda_0_4']['diff']:+.4f} tb={nr['timsbench']['diff']:+.4f} "
                f"np04={nr['np_0_4']['diff']:+.4f} cho={nr['np_cho']['diff']:+.4f} "
                f"gnps={nr['gnps_0_4']['diff']:+.4f} dev={nr['dev_0_4']['diff']:+.4f} "
                f"pub={nr['dev_pubchem_only']['diff']:+.4f} (stdErr={m_err:.1e})"
            )

    _log(f"dev04_cube curves finished in {time.monotonic() - t0:.1f}s (max stdErr={max_std_err_all:.2e})")
    return baseline_means, curves, saved_pm


def run_forensic_audit(
    cube_dir: Path,
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    chans: dict[str, pd.DataFrame],
    spec: dict[str, Any],
    c1_arrs: dict[str, np.ndarray],
    saved_pm: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    _log("=== [2/3] Forensic audit: ev-70f7877841ae4d90 & all enveda_0_4 / timsbench rank movers ===")
    # 1. Rank movers across enveda_0_4 and timsbench at w = 0.05, 0.10, 0.15, 0.20 (h75_25 and h50_50)
    base_pm = saved_pm["base"]
    mol_ds_map = molecules[["molecule_id", "dataset", "is_dev04", "neutral_mass", "pubchem_only"]].drop_duplicates(subset=["molecule_id"])
    meta_map = mol_ds_map.set_index("molecule_id")

    movers_by_cfg: dict[str, Any] = {}
    for vname in ("h75_25", "h50_50"):
        for w in (0.05, 0.10, 0.15, 0.20):
            key_cfg = f"{vname}_w{w:.3f}"
            pm = saved_pm[key_cfg]
            movers_by_cfg[key_cfg] = {}
            for m in MODES:
                rr_col = f"rr_{m}"
                rk_col = f"place_{m}"
                merged = base_pm[["molecule_id", rr_col, rk_col]].merge(
                    pm[["molecule_id", rr_col, rk_col]],
                    on=["molecule_id"],
                    suffixes=("_base", "_new"),
                ).merge(mol_ds_map[["molecule_id", "dataset", "is_dev04"]], on="molecule_id", how="inner")
                sub = merged[
                    merged["dataset"].isin(["enveda_natural_products", "timsbench_plant_standards"])
                    & (merged["is_dev04"] == True)  # noqa: E712
                ].copy()
                sub["d_rr"] = sub[f"{rr_col}_new"] - sub[f"{rr_col}_base"]
                moved = sub[sub["d_rr"].abs() > 1e-9].sort_values("d_rr")
                rows_out = []
                for _, r in moved.iterrows():
                    ds_s, mid_s = str(r["dataset"]), str(r["molecule_id"])
                    m_meta = meta_map.loc[mid_s]
                    rows_out.append({
                        "dataset": ds_s,
                        "molecule_id": mid_s,
                        "rank_base": int(r[f"{rk_col}_base"]) if pd.notna(r[f"{rk_col}_base"]) else None,
                        "rank_new": int(r[f"{rk_col}_new"]) if pd.notna(r[f"{rk_col}_new"]) else None,
                        "d_rr": round(float(r["d_rr"]), 5),
                        "neutral_mass": round(float(m_meta["neutral_mass"]), 2) if pd.notna(m_meta["neutral_mass"]) else None,
                        "pubchem_only": bool(m_meta["pubchem_only"]),
                    })
                n_up = sum(1 for x in rows_out if x["d_rr"] > 0)
                n_dn = sum(1 for x in rows_out if x["d_rr"] < 0)
                movers_by_cfg[key_cfg][m] = {
                    "n_moved": len(rows_out),
                    "n_improved": n_up,
                    "n_worsened": n_dn,
                    "sum_d_rr_enveda": round(sum(x["d_rr"] for x in rows_out if x["dataset"] == "enveda_natural_products"), 5),
                    "sum_d_rr_timsbench": round(sum(x["d_rr"] for x in rows_out if x["dataset"] == "timsbench_plant_standards"), 5),
                    "movers": rows_out,
                }

    # 2. Deep forensic dissection of ev-70f7877841ae4d90 (timsbench) + top movers
    target_ds = "timsbench_plant_standards"
    target_mid = "ev-70f7877841ae4d90"

    # Compute exact base scores via apply_t1a_v2_t1c for timsbench
    ds_mask = base["dataset"].astype(str).to_numpy() == target_ds
    ds_base = base.loc[ds_mask].reset_index(drop=True)
    ds_mols = molecules[molecules["dataset"].astype(str) == target_ds].reset_index(drop=True)
    ds_chans = {k: v.loc[ds_mask].reset_index(drop=True) for k, v in chans.items()}

    # Use judge's internal scoring context for timsbench to get exact tot_base
    # We reconstruct via score_arrangement_on_cube capture
    captured: dict[str, Any] = {}

    def _capture_hook(ds: str, ctx: dict[str, Any]):
        tot_base, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
        if ds == target_ds:
            captured["tot_base"] = tot_base.copy()
            captured["lib_v"] = lib_v.copy() if lib_v is not None else None
            captured["cut_v"] = cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v
            captured["short"] = np.asarray(ctx["short"], dtype=bool).copy()
            captured["mol_arr"] = np.asarray(ctx["mol_arr"], dtype=np.int64).copy()
            captured["mols"] = list(ctx["mols"])
            captured["candidates"] = ctx["candidates"].copy()
            captured["spec"] = ctx.get("spec") or {}
        return tot_base, lib_v, cut_v

    J.score_arrangement_on_cube(
        molecules, base, chans, spec, tier="dev04", modes=("noref",), hook=_capture_hook, cube_dir=cube_dir
    )

    cand_tb = captured["candidates"]
    tot_tb = captured["tot_base"]
    short_tb = captured["short"]
    a_w = float(combiner.resolve(captured["spec"].get("weight_set")).get("a", 0.0))
    prior_tb = np.nan_to_num(cand_tb["prior"].to_numpy(dtype=np.float64), nan=0.0)
    fllr_tb = (
        np.nan_to_num(cand_tb["formula_llr"].to_numpy(dtype=np.float64), nan=0.0)
        if "formula_llr" in cand_tb.columns
        else np.zeros(len(cand_tb), dtype=np.float64)
    )
    sp_tb = np.nan_to_num(tot_tb, nan=0.0) - prior_tb - a_w * fllr_tb

    zh2_tb = np.nan_to_num(c1_arrs["z_h2"][ds_mask], nan=0.0)
    zh1_tb = np.nan_to_num(c1_arrs["z_h1_bce"][ds_mask], nan=0.0)
    h2_tb = c1_arrs["h2"][ds_mask]
    h1_tb = c1_arrs["h1_bce"][ds_mask]
    h1t_tb = c1_arrs["h1_tani"][ds_mask]

    mol_mask = (cand_tb["molecule_id"].astype(str) == target_mid).to_numpy()
    m_idx = np.flatnonzero(mol_mask)
    sl_m = m_idx[short_tb[m_idx]]

    # Inspect spectra of ev-70f7877841ae4d90 from evaluation/index.json (0 CASMI reads)
    DC.assert_no_casmi([target_ds])
    with open(INPUTS / "evaluation" / "index.json", encoding="utf-8") as fh:
        eval_idx = json.load(fh)
    sp_path = Path(eval_idx["datasets"][target_ds]["dir"]) / "queries" / "up_to_16_spectra.parquet"
    sp_df = pq.read_table(sp_path).to_pandas()
    sp_mol = sp_df[sp_df["molecule_id"].astype(str) == target_mid]

    # Neutral formula of target molecule
    ans_smi = str(cand_tb.loc[mol_mask & cand_tb["is_answer"].astype(bool), "smiles"].iloc[0])
    ans_mol_rd = Chem.MolFromSmiles(ans_smi)
    ans_formula = rdMolDescriptors.CalcMolFormula(ans_mol_rd) if ans_mol_rd is not None else ""
    tok_cfg = TokenizerConfig()

    spectra_details = []
    for _, srow in sp_mol.iterrows():
        adduct = str(srow["adduct"])
        pmz = float(srow["precursor_mz"])
        ce_ev, is_stepped = parse_collision_energy(srow.get("collision_energy_ev"))
        mzs = srow["ms2_mzs"]
        ints = srow["ms2_normalized_intensities"]
        tok = tokenize_spectrum(mzs, ints, pmz, ans_formula, adduct, cfg=tok_cfg)
        n_peaks = int(np.asarray(tok["peak_mask"], dtype=bool).sum())
        n_assigned = int((np.asarray(tok["assigned_flag"], dtype=bool) & np.asarray(tok["peak_mask"], dtype=bool)).sum())
        frac_assigned = float(n_assigned / max(n_peaks, 1))
        spectra_details.append({
            "adduct": adduct,
            "precursor_mz": round(pmz, 4),
            "collision_energy_ev": round(ce_ev, 2),
            "is_stepped": bool(is_stepped),
            "n_raw_peaks": len(mzs) if mzs is not None else 0,
            "n_tok_peaks": n_peaks,
            "n_assigned_subformula": n_assigned,
            "subformula_coverage": round(frac_assigned, 4),
        })

    # Candidate breakdown for top-10 base candidates + answer
    m_df = cand_tb.iloc[sl_m].copy()
    m_df["tot_base"] = tot_tb[sl_m]
    m_df["sp_base"] = sp_tb[sl_m]
    m_df["prior_val"] = prior_tb[sl_m]
    m_df["f_term"] = a_w * fllr_tb[sl_m]
    m_df["h2"] = h2_tb[sl_m]
    m_df["h1_bce"] = h1_tb[sl_m]
    m_df["h1_tani"] = h1t_tb[sl_m]
    m_df["z_h2"] = zh2_tb[sl_m]
    m_df["z_h1_bce"] = zh1_tb[sl_m]
    m_df["z_h75_25"] = 0.75 * zh2_tb[sl_m] + 0.25 * zh1_tb[sl_m]
    m_df["z_h50_50"] = 0.50 * zh2_tb[sl_m] + 0.50 * zh1_tb[sl_m]
    m_df["ens4"] = ds_chans["ranker_ens4"]["cos_ens4_mean"].to_numpy(dtype=np.float64)[sl_m]
    m_df["glacier_v2"] = ds_chans["glacier_v2"]["g2_hybrid"].to_numpy(dtype=np.float64)[sl_m]
    m_df["flare_v2"] = ds_chans["flare_v1_v2"]["flare_v2_score_fe"].to_numpy(dtype=np.float64)[sl_m]
    m_df = m_df.sort_values("tot_base", ascending=False).reset_index(drop=True)
    m_df["base_rank"] = np.arange(1, len(m_df) + 1)

    # Also compute exact ranks at w = 0.015, 0.020, 0.05, 0.10, 0.15, 0.20 for h75_25, h50_50, pure_h2, pure_h1_bce
    rank_trajectory: dict[str, dict[str, int]] = {}
    sp_m = m_df["sp_base"].to_numpy(dtype=np.float64)
    zh2_m = m_df["z_h2"].to_numpy(dtype=np.float64)
    zh1_m = m_df["z_h1_bce"].to_numpy(dtype=np.float64)
    tot_m = m_df["tot_base"].to_numpy(dtype=np.float64)
    ans_m = m_df["is_answer"].to_numpy(dtype=bool)
    zeros_mol = np.zeros(len(m_df), dtype=np.int64)
    for vname, hf in VARIANTS:
        rank_trajectory[vname] = {}
        for w in (0.0, 0.015, 0.020, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30):
            sp_n, _ = apply_variance_locked_blend(sp_m, zh2_m, zh1_m, zeros_mol, 1, weight=w, h1_frac=hf)
            t_n = tot_m + (sp_n - sp_m)
            ord_n = np.argsort(-t_n, kind="mergesort")
            rk = int(np.nonzero(ans_m[ord_n])[0][0]) + 1
            rank_trajectory[vname][f"{w:.3f}"] = rk

    top_cands = []
    for _, cr in m_df.head(8).iterrows():
        top_cands.append({
            "base_rank": int(cr["base_rank"]),
            "key": str(cr["key"]),
            "smiles": str(cr["smiles"]),
            "is_answer": bool(cr["is_answer"]),
            "tot_base": round(float(cr["tot_base"]), 4),
            "sp_base": round(float(cr["sp_base"]), 4),
            "prior": round(float(cr["prior_val"]), 4),
            "f_term": round(float(cr["f_term"]), 4),
            "ens4": round(float(cr["ens4"]), 4) if np.isfinite(cr["ens4"]) else None,
            "glacier_v2": round(float(cr["glacier_v2"]), 4) if np.isfinite(cr["glacier_v2"]) else None,
            "flare_v2": round(float(cr["flare_v2"]), 4) if np.isfinite(cr["flare_v2"]) else None,
            "h2": round(float(cr["h2"]), 4) if np.isfinite(cr["h2"]) else None,
            "h1_bce": round(float(cr["h1_bce"]), 4) if np.isfinite(cr["h1_bce"]) else None,
            "h1_tani": round(float(cr["h1_tani"]), 4) if np.isfinite(cr["h1_tani"]) else None,
            "z_h2": round(float(cr["z_h2"]), 4),
            "z_h1_bce": round(float(cr["z_h1_bce"]), 4),
            "z_h75_25": round(float(cr["z_h75_25"]), 4),
            "z_h50_50": round(float(cr["z_h50_50"]), 4),
        })

    # Margin between rank 2 (answer) and rank 3 (competitor)
    r2 = m_df.iloc[1]
    r3 = m_df.iloc[2]
    margin_r2_vs_r3 = {
        "tot_margin_r2_minus_r3": round(float(r2["tot_base"] - r3["tot_base"]), 5),
        "sp_margin_r2_minus_r3": round(float(r2["sp_base"] - r3["sp_base"]), 5),
        "prior_margin_r2_minus_r3": round(float(r2["prior_val"] - r3["prior_val"]), 5),
        "std_sp_base_mol": round(float(np.std(sp_m)), 5),
        "z_h2_r2_minus_r3": round(float(r2["z_h2"] - r3["z_h2"]), 5),
        "z_h1_bce_r2_minus_r3": round(float(r2["z_h1_bce"] - r3["z_h1_bce"]), 5),
        "z_h75_25_r2_minus_r3": round(float(r2["z_h75_25"] - r3["z_h75_25"]), 5),
        "z_h50_50_r2_minus_r3": round(float(r2["z_h50_50"] - r3["z_h50_50"]), 5),
    }

    _log(
        f"  ev-70f7877841ae4d90 ({ans_formula}, {len(spectra_details)} spectra): "
        f"tot_margin(r2-r3)={margin_r2_vs_r3['tot_margin_r2_minus_r3']:+.4f}, "
        f"z_h2(r2-r3)={margin_r2_vs_r3['z_h2_r2_minus_r3']:+.4f}, "
        f"z_h1(r2-r3)={margin_r2_vs_r3['z_h1_bce_r2_minus_r3']:+.4f}"
    )
    _log(f"  Rank trajectories: h75_25={rank_trajectory['h75_25']}")
    _log(f"  Rank trajectories: pure_h1={rank_trajectory['pure_h1_bce']}")

    return {
        "ev_70f7877841ae4d90": {
            "dataset": target_ds,
            "molecule_id": target_mid,
            "formula": ans_formula,
            "answer_smiles": ans_smi,
            "n_shortlist_cands": len(m_df),
            "spectra": spectra_details,
            "margin_r2_vs_r3": margin_r2_vs_r3,
            "rank_trajectory": rank_trajectory,
            "top8_candidates": top_cands,
        },
        "enveda_timsbench_movers": movers_by_cfg,
    }


def _run_boardsim_one_variant(args: tuple[str, float]) -> tuple[str, dict[str, Any], dict[str, Any]]:
    vname, hf = args
    manifest_df, _ = BAD.build_timstof_np_expanded_manifest()
    boards = BAC.sample_virtual_boards(manifest_df, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    ctx = BAC.BoardSimContext(manifest_df, cache_dir=BAC.DEFAULT_CACHE_DIR, load_reach=True, load_bdn=True)
    bdn_pairs: dict[str, Any] = {}
    spec_base = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb", historical_lb=0.492)

    orig_cols: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for k, df in ctx.mol_cands.items():
        orig_cols[k] = (
            df["sp_all"].to_numpy(dtype=np.float64).copy(),
            df["tot_base"].to_numpy(dtype=np.float64).copy(),
            df["sp_plus_f"].to_numpy(dtype=np.float64).copy(),
        )

    c1_arrs = align_w13c1_to_base(ctx.cube_base)
    ds_arr = ctx.cube_base["dataset"].astype(str).to_numpy()
    c1_by_ds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for ds in BAD.ALLOWED_DEV_DATASETS:
        m = ds_arr == ds
        c1_by_ds[ds] = (
            np.nan_to_num(c1_arrs["z_h2"][m], nan=0.0),
            np.nan_to_num(c1_arrs["z_h1_bce"][m], nan=0.0),
        )

    def restore_base() -> None:
        for k, (sp0, tot0, spf0) in orig_cols.items():
            df = ctx.mol_cands[k]
            df["sp_all"] = sp0.copy()
            df["tot_base"] = tot0.copy()
            df["sp_plus_f"] = spf0.copy()

    def build_and_apply_sp(weight: float, h1_frac: float) -> float:
        max_err = 0.0
        for ds in BAD.ALLOWED_DEV_DATASETS:
            kn = ctx.known_by_ds[ds]
            sp_ds = kn["sp_all"].copy()
            mol_arr = kn["mol_arr"]
            n_mol = len(kn["mols"])
            ds_idx = np.flatnonzero(ds_arr == ds)
            sub_base = ctx.cube_base.iloc[ds_idx]
            sl_idx = np.flatnonzero(sub_base["in_shortlist"].to_numpy(dtype=bool))
            zh2_ds, zh1_ds = c1_by_ds[ds]
            if len(sl_idx) > 0:
                sp_ds[sl_idx], diag = apply_variance_locked_blend(
                    sp_ds[sl_idx], zh2_ds[sl_idx], zh1_ds[sl_idx], mol_arr[sl_idx], n_mol, weight=weight, h1_frac=h1_frac
                )
                max_err = max(max_err, float(diag["max_abs_std_ratio_err"]))
            mids_ds = sub_base["molecule_id"].astype(str).to_numpy()
            tmp_df = pd.DataFrame({"molecule_id": mids_ds, "sp_new": sp_ds})
            prim_mids = {m for d, m in ctx.mol_cands.keys() if d == ds}
            tmp_df = tmp_df[tmp_df["molecule_id"].isin(prim_mids)]
            for mid, grp in tmp_df.groupby("molecule_id", sort=False):
                k = (ds, str(mid))
                sp_new = grp["sp_new"].to_numpy(dtype=np.float64)
                sp0, tot0, _ = orig_cols[k]
                df = ctx.mol_cands[k]
                df["sp_all"] = sp_new
                df["tot_base"] = tot0 + (sp_new - sp0)
                df["sp_plus_f"] = sp_new + df["formula"].to_numpy(dtype=np.float64)
        return max_err

    restore_base()
    base_res = BAC.evaluate_profile_across_boards(ctx, boards, spec_base, precomputed_bdn_pairs=bdn_pairs)
    base_info = {
        "profile": spec_base.name,
        "mean_mrr": round(float(base_res["mean_mrr"]), 5),
        "per_stratum": {k: round(float(v), 5) for k, v in base_res["per_stratum"].items()},
    }

    var_curve: dict[str, Any] = {}
    for w in WEIGHTS:
        restore_base()
        m_err = build_and_apply_sp(w, hf)
        spec_v = BAC.replace(spec_base, name=f"{vname}_w{w:.3f}")
        res = BAC.evaluate_profile_across_boards(ctx, boards, spec_v, precomputed_bdn_pairs=bdn_pairs)
        cmp = BAC.compare_profiles(res, base_res, n_boot=2000)
        ov = cmp["overall"]
        by_s = cmp["by_stratum"]
        var_curve[f"{w:.3f}"] = {
            "weight": w,
            "h1_frac": hf,
            "max_abs_std_ratio_err": round(m_err, 10),
            "mean_mrr": round(float(res["mean_mrr"]), 5),
            "per_stratum": {k: round(float(v), 5) for k, v in res["per_stratum"].items()},
            "delta_overall": {
                "delta": round(float(ov["delta"]), 5),
                "ci95": [round(float(ov["ci_lo"]), 5), round(float(ov["ci_hi"]), 5)],
            },
            "delta_by_stratum": {
                s: {
                    "delta": round(float(by_s[s]["delta"]), 5),
                    "ci95": [round(float(by_s[s]["ci_lo"]), 5), round(float(by_s[s]["ci_hi"]), 5)],
                }
                for s in BAC.STRATA
            },
        }
        _log(
            f"  [boardsim] {vname:11s} w={w:.3f} ov={ov['delta']:+.4f} [{ov['ci_lo']:+.4f},{ov['ci_hi']:+.4f}] "
            f"C1={by_s['Class1_twins']['delta']:+.4f} C2A={by_s['Class2A_coconut']['delta']:+.4f} "
            f"C2B={by_s['Class2B_unannot']['delta']:+.4f} [{by_s['Class2B_unannot']['ci_lo']:+.4f},{by_s['Class2B_unannot']['ci_hi']:+.4f}] "
            f"C3A={by_s['Class3A_1hop']['delta']:+.4f} C3B={by_s['Class3B_cluster']['delta']:+.4f}"
        )
    return vname, base_info, var_curve


def run_boardsim_weight_curves() -> dict[str, Any]:
    _log("=== [3/3] boardsim_ac (20 x 400 on reach_v4_shift_p59_fb) weight curves (4 parallel workers) ===")
    t0 = time.monotonic()
    out_curves: dict[str, dict[str, Any]] = {}
    base_info: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for vname, binfo, vcurve in ex.map(_run_boardsim_one_variant, list(VARIANTS)):
            base_info = binfo
            out_curves[vname] = vcurve
    _log(f"boardsim_ac curves finished in {time.monotonic() - t0:.1f}s")
    return {
        "baseline": base_info,
        "curves": out_curves,
    }


def main() -> int:
    t_start = time.monotonic()
    cube_dir = DC.resolve_cube_dir(DEV04_CUBE)
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    _, molecules, base, chans = DC.load_cube(
        cube_dir, channels=["ranker_ens4", "glacier_v2", "iceberg_backfill", "flare_v1_v2", "lib_t1a"]
    )
    DC.assert_no_casmi(molecules["dataset"].unique().tolist())
    c1_arrs = align_w13c1_to_base(base)

    baseline_means, dev04_curves, saved_pm = run_dev04_weight_curves(
        cube_dir, molecules, base, chans, spec, c1_arrs
    )
    forensics = run_forensic_audit(cube_dir, molecules, base, chans, spec, c1_arrs, saved_pm)
    boardsim = run_boardsim_weight_curves()

    payload = {
        "casmi_files_read": 0,
        "w13c1_scores_parquet": str(W13C1_SCORES_PQ),
        "weights": list(WEIGHTS),
        "variants": [{"name": n, "h1_frac": hf} for n, hf in VARIANTS],
        "dev04_cube": {
            "baseline_means": baseline_means,
            "curves": dev04_curves,
        },
        "forensics": forensics,
        "boardsim_ac": boardsim,
        "wall_seconds": round(time.monotonic() - t_start, 1),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _log(f"Saved Part 3A results -> {OUT_JSON} (total {payload['wall_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
