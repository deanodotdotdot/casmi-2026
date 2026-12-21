"""Wave 14-2 T18 (E08): Strict 5-fold nested OOF sweep & kill-test for
max(tol_ppm, 2 mDa) mass tolerance + M2 subformula-validated library peak matching.

ZERO CASMI reads; strictly excludes fold == "external_check".
Paired directly against shipped `wave_d_s4_t1a_v2_t1c` library matching.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank import stage as rank_stage
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR, TOL_FLOOR_DA
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import DEV04_CUBE, INPUTS

OUT_DIR = Path(__file__).resolve().parent

# Shipped wave_d_s4_t1a_v2_t1c library matching settings
SHIPPED_CFG = {
    "metric": "entropy",
    "cross_adduct": True,
    "min_matched_peaks": 4,
    "e180_high_gate_min_matched": 4,
    "lib_cutoff": 0.75,
    "light_lib_cutoff": 0.80,
    "e180_high_gate_cutoff": 0.90,
    "polarity_blend": 0.75,
    "min_linear_cosine": 0.50,
    "lib_floor": 0.55,
}

GRID_ARMS: list[dict[str, Any]] = [
    {"name": "ppm10_m2off", "tol_ppm": 10.0, "m2": False, "bp_guard": False},
    {"name": "ppm15_m2off", "tol_ppm": 15.0, "m2": False, "bp_guard": False},
    {"name": "ppm20_m2off", "tol_ppm": 20.0, "m2": False, "bp_guard": False},
    {"name": "ppm10_m2on", "tol_ppm": 10.0, "m2": True, "bp_guard": False},
    {"name": "ppm15_m2on", "tol_ppm": 15.0, "m2": True, "bp_guard": False},
    {"name": "ppm20_m2on", "tol_ppm": 20.0, "m2": True, "bp_guard": False},
]

ABLATION_ARMS: list[dict[str, Any]] = [
    {"name": "ppm15_m2on_bpguard", "tol_ppm": 15.0, "m2": True, "bp_guard": True},
    {"name": "ppm15_m2off_bpguard", "tol_ppm": 15.0, "m2": False, "bp_guard": True},
]

ALL_ARMS: list[dict[str, Any]] = [
    {"name": "baseline_t1a_v2_t1c", "tol_ppm": 0.0, "m2": False, "bp_guard": False},
    *GRID_ARMS,
    *ABLATION_ARMS,
]


def paired_boot_ci(a: np.ndarray, b: np.ndarray, *, n_boot: int = 2000, seed: int = 20261205) -> dict[str, Any]:
    """Paired bootstrap CI for mean(a - b)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = len(a)
    if n == 0:
        return {"n": 0, "mean_a": None, "mean_b": None, "delta": None, "ci_lo": None, "ci_hi": None, "wins": 0, "losses": 0}
    diff = a - b
    delta = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "n": int(n),
        "mean_a": round(float(np.mean(a)), 6),
        "mean_b": round(float(np.mean(b)), 6),
        "delta": round(delta, 6),
        "ci_lo": round(float(lo), 6),
        "ci_hi": round(float(hi), 6),
        "wins": int((diff > 1e-12).sum()),
        "losses": int((diff < -1e-12).sum()),
    }


def compute_arm_lib_channels(
    base: pd.DataFrame,
    ref: Reference,
    ds_cache: dict[str, dict[str, Any]],
    *,
    tol_ppm: float,
    m2: bool,
    bp_guard: bool,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Compute (lib_noref, lib_twins) arrays aligned to `base` rows."""
    n_rows = len(base)
    lib_noref = np.full(n_rows, np.nan, dtype=np.float64)
    lib_twins = np.full(n_rows, np.nan, dtype=np.float64)
    timings: dict[str, float] = {}
    t_all = time.perf_counter()

    for ds, ctx in ds_cache.items():
        ds_idx = ctx["ds_idx"]
        t_ds = time.perf_counter()
        for mode, out_arr in (("noref", lib_noref), ("twins", lib_twins)):
            vals, _, _, _ = LM.library_matches(
                ref,
                ctx["mol_arr"],
                ctx["key_index"],
                ctx["spec"],
                ctx[f"hidden_{mode}"],
                log=lambda *a: None,
                metric=SHIPPED_CFG["metric"],
                cross_adduct=SHIPPED_CFG["cross_adduct"],
                below_precursor=BELOW_PRECURSOR,
                min_matched_peaks=SHIPPED_CFG["min_matched_peaks"],
                adduct_floor=SHIPPED_CFG["lib_floor"],
                per_candidate_min_matched=ctx["per_cand_mm"],
                polarity_blend=SHIPPED_CFG["polarity_blend"],
                min_linear_cosine=SHIPPED_CFG["min_linear_cosine"],
                tol_ppm=float(tol_ppm),
                tol_floor_da=TOL_FLOOR_DA,
                m2_subformula_filter=bool(m2),
                formula_keys=ctx["formula_keys"],
                unexplained_base_peak_guard=bool(bp_guard),
            )
            out_arr[ds_idx] = vals
        timings[ds] = round(time.perf_counter() - t_ds, 3)

    timings["total_s"] = round(time.perf_counter() - t_all, 3)
    return lib_noref, lib_twins, timings


def main() -> None:
    t0 = time.perf_counter()
    cdir = DC.resolve_cube_dir(DEV04_CUBE)
    molecules = pq.read_table(cdir / "molecules.parquet").to_pandas()
    DC.assert_no_casmi(molecules["dataset"].unique().tolist())

    base = pq.read_table(
        cdir / "base_candidates.parquet",
        columns=[*DC.KEY_COLS, "formula_key", "e180_mask"],
    ).to_pandas()
    DC.assert_no_casmi(base["dataset"].unique().tolist())

    # Load full cube once for judge evaluation
    _manifest, cube_mols, cube_base, cube_chans = DC.load_cube(
        cdir,
        channels=["ranker_ens4", "glacier_v2", "iceberg_backfill", "flare_v1_v2", "lib_t1a"],
    )
    ref = Reference(INPUTS / "isomer_rank" / "reference")

    # Preload per-dataset spectra, hide lists, formula_keys
    ds_col = base["dataset"].astype(str).to_numpy()
    ds_cache: dict[str, dict[str, Any]] = {}
    min_m = SHIPPED_CFG["min_matched_peaks"]
    e180_mm = SHIPPED_CFG["e180_high_gate_min_matched"]

    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        if len(ds_idx) == 0:
            continue
        sub = base.iloc[ds_idx]
        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
        keys = sub["key"].astype(str).tolist()
        e180_mask = sub["e180_mask"].to_numpy(dtype=bool)
        key_index = ref.key_index(keys)
        per_cand_mm = np.where(e180_mask, max(e180_mm, min_m), min_m).astype(np.int64)
        fkeys = sub["formula_key"].to_numpy(dtype=np.uint64)

        run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        spec = rank_stage.read_spectra(rank_stage.resolve(run_dir / "spectra"), mols)
        hid_nr, _ = LM.read_hide(run_dir / "hide_noref.parquet", mols, ref)
        hid_tw, _ = LM.read_hide(run_dir / "hide_twins.parquet", mols, ref)
        ds_cache[ds] = {
            "ds_idx": ds_idx,
            "mols": mols,
            "mol_arr": mol_arr,
            "key_index": key_index,
            "per_cand_mm": per_cand_mm,
            "formula_keys": fkeys,
            "spec": spec,
            "hidden_noref": hid_nr,
            "hidden_twins": hid_tw,
        }
        print(f"[preload] {ds}: {len(mols)} mols, {len(ds_idx)} cands, {len(spec['mol'])} spectra", flush=True)

    # Judge spec matching shipped wave_d_s4_t1a_v2_t1c (with light_lib_cutoff=0.80)
    base_spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cdir)
    base_spec["light_lib_cutoff"] = SHIPPED_CFG["light_lib_cutoff"]
    base_spec["lib_cutoff"] = SHIPPED_CFG["lib_cutoff"]

    # Score every arm through judge._eval_arrangement
    arm_dfs: dict[str, pd.DataFrame] = {}
    arm_timings: dict[str, dict[str, float]] = {}

    for arm in ALL_ARMS:
        name = arm["name"]
        print(f"\n[arm] {name}: tol_ppm={arm['tol_ppm']}, m2={arm['m2']}, bp_guard={arm['bp_guard']}", flush=True)
        lib_nr, lib_tw, timings = compute_arm_lib_channels(
            base, ref, ds_cache, tol_ppm=arm["tol_ppm"], m2=arm["m2"], bp_guard=arm["bp_guard"]
        )
        arm_timings[name] = timings
        print(f"  lib matching time: {timings}", flush=True)

        # Build hook to inject freshly computed lib_nr / lib_tw per dataset
        ds_slices = {ds: ctx["ds_idx"] for ds, ctx in ds_cache.items()}

        def _make_hook(nr_arr, tw_arr):
            def _hook(ds_name, ctx):
                idx = ds_slices[ds_name]
                mode = ctx["mode"]
                if mode == "noref":
                    return ctx["tot"], nr_arr[idx], ctx["lib_cut"]
                if mode == "twins":
                    return ctx["tot"], tw_arr[idx], ctx["lib_cut"]
                return ctx["tot"], ctx["lib_sim"], ctx["lib_cut"]
            return _hook

        per_mol_df = judge.score_arrangement_on_cube(
            cube_mols,
            cube_base,
            cube_chans,
            base_spec,
            tier="dev04",
            modes=("noref", "twins"),
            hook=_make_hook(lib_nr, lib_tw),
            cube_dir=cdir,
        )
        arm_dfs[name] = per_mol_df

    # Attach molecule metadata (strictly dev04, fold in 0..4, excluding external_check)
    elem_cls = DC.molecule_element_classes(molecules)
    mol_meta = molecules[["molecule_id", "dataset", "fold"]].copy()
    mol_meta["molecule_id"] = mol_meta["molecule_id"].astype(str)
    mol_meta["dataset"] = mol_meta["dataset"].astype(str)
    mol_meta["fold"] = mol_meta["fold"].astype(str)
    mol_meta["element_class"] = elem_cls
    dev_mask = mol_meta["fold"].isin(["0", "1", "2", "3", "4"]).to_numpy()
    mol_dev = mol_meta.loc[dev_mask].reset_index(drop=True)
    dev_mids = mol_dev["molecule_id"].tolist()

    # Slice masks on dev04 (folds 0..4 only)
    ds_dev = mol_dev["dataset"].to_numpy()
    ec_dev = mol_dev["element_class"].to_numpy()
    fold_dev = mol_dev["fold"].astype(int).to_numpy()

    slice_masks = {
        "np_0_4": np.isin(ds_dev, list(DC.NP_DATASETS)),
        "np_cho": np.isin(ds_dev, list(DC.NP_DATASETS)) & (ec_dev == "CHO"),
        "enveda_0_4": ds_dev == "enveda_natural_products",
        "timsbench": ds_dev == "timsbench_plant_standards",
        "public_np_0_4": ds_dev == "public_natural_products",
        "gnps_0_4": ds_dev == "gnps_timstof_stress",
    }

    def get_rr(arm_name: str, mode: str) -> np.ndarray:
        df = arm_dfs[arm_name].set_index("molecule_id")
        return np.nan_to_num(df.loc[dev_mids, f"rr_{mode}"].to_numpy(dtype=np.float64), nan=0.0)

    base_nr = get_rr("baseline_t1a_v2_t1c", "noref")
    base_tw = get_rr("baseline_t1a_v2_t1c", "twins")

    # 1. Per-arm full dev04 paired comparison vs baseline_t1a_v2_t1c
    arm_reports: dict[str, Any] = {}
    for arm in ALL_ARMS:
        name = arm["name"]
        rr_nr = get_rr(name, "noref")
        rr_tw = get_rr(name, "twins")
        rep: dict[str, Any] = {
            "config": arm,
            "timings": arm_timings[name],
            "noref": {},
            "twins": {},
        }
        for sname, smask in slice_masks.items():
            rep["noref"][sname] = paired_boot_ci(rr_nr[smask], base_nr[smask])
            rep["twins"][sname] = paired_boot_ci(rr_tw[smask], base_tw[smask])
        arm_reports[name] = rep

    # 2. Strict 5-fold nested OOF over the 6 core GRID_ARMS (with baseline fallback if none passes constraints)
    grid_names = [a["name"] for a in GRID_ARMS]
    oof_nr = np.empty(len(mol_dev), dtype=np.float64)
    oof_tw = np.empty(len(mol_dev), dtype=np.float64)
    oof_fold_choices: list[dict[str, Any]] = []

    for outer_k in range(5):
        inner = fold_dev != outer_k
        outer = fold_dev == outer_k
        best_name = "baseline_t1a_v2_t1c"
        best_score = 0.0
        inner_table = []
        for cand_name in grid_names:
            c_nr = get_rr(cand_name, "noref")
            c_tw = get_rr(cand_name, "twins")
            d_np_nr = float(np.mean(c_nr[inner & slice_masks["np_0_4"]] - base_nr[inner & slice_masks["np_0_4"]]))
            d_env_tw = float(np.mean(c_tw[inner & slice_masks["enveda_0_4"]] - base_tw[inner & slice_masks["enveda_0_4"]]))
            tb_mask = inner & slice_masks["timsbench"]
            d_tb_nr = float(np.mean(c_nr[tb_mask] - base_nr[tb_mask])) if tb_mask.any() else 0.0
            d_tb_tw = float(np.mean(c_tw[tb_mask] - base_tw[tb_mask])) if tb_mask.any() else 0.0
            ok = (d_env_tw >= -0.0010) and (d_tb_nr >= -1e-12) and (d_tb_tw >= -1e-12)
            inner_table.append({
                "arm": cand_name,
                "inner_d_np_noref": round(d_np_nr, 6),
                "inner_d_env_twins": round(d_env_tw, 6),
                "inner_d_tb_noref": round(d_tb_nr, 6),
                "inner_d_tb_twins": round(d_tb_tw, 6),
                "feasible": ok,
            })
            if ok and d_np_nr > best_score:
                best_score = d_np_nr
                best_name = cand_name
        oof_nr[outer] = get_rr(best_name, "noref")[outer]
        oof_tw[outer] = get_rr(best_name, "twins")[outer]
        oof_fold_choices.append({
            "outer_fold": outer_k,
            "selected_arm": best_name,
            "inner_best_d_np_noref": round(best_score, 6),
            "inner_candidates": inner_table,
        })

    oof_report: dict[str, Any] = {"fold_choices": oof_fold_choices, "noref": {}, "twins": {}}
    for sname, smask in slice_masks.items():
        oof_report["noref"][sname] = paired_boot_ci(oof_nr[smask], base_nr[smask])
        oof_report["twins"][sname] = paired_boot_ci(oof_tw[smask], base_tw[smask])

    # Evaluate kill rule
    oof_np_nr = float(oof_report["noref"]["np_0_4"]["delta"])
    oof_env_nr = float(oof_report["noref"]["enveda_0_4"]["delta"])
    oof_env_tw = float(oof_report["twins"]["enveda_0_4"]["delta"])
    oof_tb_nr = float(oof_report["noref"]["timsbench"]["delta"])
    oof_tb_tw = float(oof_report["twins"]["timsbench"]["delta"])

    twins_non_reg = (oof_env_tw >= -0.0010) and (oof_tb_nr >= -1e-12) and (oof_tb_tw >= -1e-12)
    kill_triggered = (oof_np_nr < 0.0015 and oof_env_nr < 0.0015) or (not twins_non_reg)

    out = {
        "schema_version": "w14_t18_oof_sweep/v1",
        "shipped_baseline": "wave_d_s4_t1a_v2_t1c",
        "shipped_cfg": SHIPPED_CFG,
        "n_dev04_molecules": int(len(mol_dev)),
        "slice_counts": {k: int(v.sum()) for k, v in slice_masks.items()},
        "strict_5fold_nested_oof": oof_report,
        "kill_rule_check": {
            "oof_np_0_4_noref_delta": oof_np_nr,
            "oof_enveda_0_4_noref_delta": oof_env_nr,
            "oof_enveda_0_4_twins_delta": oof_env_tw,
            "oof_timsbench_noref_delta": oof_tb_nr,
            "oof_timsbench_twins_delta": oof_tb_tw,
            "twins_non_regression_pass": twins_non_reg,
            "kill_triggered": kill_triggered,
            "verdict": "DROP" if kill_triggered else "PASS_TO_STAGE2",
        },
        "arms": arm_reports,
        "total_seconds": round(time.perf_counter() - t0, 2),
    }

    out_path = OUT_DIR / "oof_sweep_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # Print concise summary table
    print("\n=== PER-ARM PAIRED DELTAS vs wave_d_s4_t1a_v2_t1c (dev04 folds 0-4) ===")
    hdr = f"{'arm':<22} | {'np_nr':>9} {'np_cho_nr':>9} {'env_nr':>9} {'tb_nr':>8} | {'np_tw':>9} {'env_tw':>9} {'tb_tw':>8} | {'t(s)':>5}"
    print(hdr)
    print("-" * len(hdr))
    for arm in ALL_ARMS:
        n = arm["name"]
        r = arm_reports[n]
        print(
            f"{n:<22} | "
            f"{r['noref']['np_0_4']['delta']:+9.5f} {r['noref']['np_cho']['delta']:+9.5f} "
            f"{r['noref']['enveda_0_4']['delta']:+9.5f} {r['noref']['timsbench']['delta']:+8.5f} | "
            f"{r['twins']['np_0_4']['delta']:+9.5f} {r['twins']['enveda_0_4']['delta']:+9.5f} "
            f"{r['twins']['timsbench']['delta']:+8.5f} | {r['timings']['total_s']:5.1f}"
        )

    print("\n=== STRICT 5-FOLD NESTED OOF ===")
    print("Fold choices:", [(c["outer_fold"], c["selected_arm"]) for c in oof_fold_choices])
    for mode in ("noref", "twins"):
        for sname in ("np_0_4", "np_cho", "enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4"):
            d = oof_report[mode][sname]
            print(f"  OOF {mode:<5} {sname:<14}: delta={d['delta']:+.6f} [{d['ci_lo']:+.6f}, {d['ci_hi']:+.6f}] (W={d['wins']}, L={d['losses']})")
    print("\nKILL RULE:", out["kill_rule_check"])
    print(f"Wrote {out_path} in {out['total_seconds']}s")


if __name__ == "__main__":
    main()
