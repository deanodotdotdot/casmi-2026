"""Track 1C Ablations, 5-fold OOF CV on np_0_4, Batch-Size Sensitivity, and Runtime Projection.

Strictly dev folds 0-4 only (NEVER reads CASMI 2022 transfer or CASMI 2017).
Fits scalar weights (at most 1-2 parameters, w >= 0) ONLY via 5-fold OOF CV on `np_0_4`
(never on GNPS). Keeps 0% spectral-to-prior shrinkage and never overrides library promotion.

Usage:
  nice -n 10 .venv/bin/python -I pipeline/results/track1c_delta_network/run_ablations.py
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import score as S
from pipeline.paths import INPUTS

OUT_DIR = ROOT / "pipeline" / "results" / "track1c_delta_network"
NP_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
DEV_DATASETS = (*NP_DATASETS, "gnps_timstof_stress")


def _extract_ds_contexts(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    chans: dict[str, pd.DataFrame],
    spec: dict[str, Any],
    cdir: Path,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Capture exact `judge.py` per-(dataset, mode) contexts once so ablations are fast and exact."""
    captured: dict[tuple[str, str], dict[str, Any]] = {}

    def _cap(ds: str, ctx: dict[str, Any]):
        sub = ctx["candidates"]
        captured[(ds, ctx["mode"])] = {
            "mols": [str(m) for m in ctx["mols"]],
            "mol_arr": ctx["mol_arr"].copy(),
            "tot": ctx["tot"].copy(),
            "lib_sim": None if ctx["lib_sim"] is None else ctx["lib_sim"].copy(),
            "lib_cut": ctx["lib_cut"].copy() if isinstance(ctx["lib_cut"], np.ndarray) else ctx["lib_cut"],
            "frank": sub["formula_rank"].to_numpy(np.int32),
            "keys": sub["key"].astype(str).to_numpy(),
            "smiles": sub["smiles"].astype(str).to_numpy(),
            "formula_key": sub["formula_key"].to_numpy(),
            "is_ans": sub["is_answer"].to_numpy(bool),
            "folds": ctx["molecules"]["fold"].astype(str).to_numpy(),
            "is_dev04": ctx["molecules"]["is_dev04"].to_numpy(bool),
            "pubchem_only": ctx["molecules"]["pubchem_only"].fillna(False).to_numpy(bool),
        }
        return ctx["tot"], ctx["lib_sim"], ctx["lib_cut"]

    J.score_arrangement_on_cube(
        molecules, base, chans, spec, tier="dev04", modes=("noref", "twins", "nolib"), hook=_cap, cube_dir=cdir
    )
    return captured


def _mrr_and_t1(mol_arr: np.ndarray, n_mol: int, tot: np.ndarray, frank: np.ndarray, lib_sim, lib_cut, is_ans: np.ndarray):
    perm, _ = S.order(mol_arr, np.nan_to_num(tot, nan=-1e9), frank, lib_sim, lib_cut)
    pm = mol_arr[perm]
    starts = np.searchsorted(pm, np.arange(n_mol))
    ends = np.r_[starts[1:], len(perm)]
    rr = np.zeros(n_mol, dtype=np.float64)
    t1 = np.zeros(n_mol, dtype=bool)
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        for k, r in enumerate(perm[a : min(b, a + 25)]):
            if is_ans[r]:
                rr[mi] = 1.0 / float(k + 1)
                if k == 0:
                    t1[mi] = True
                break
    return rr, t1


def _precompute_all_pairs(captured: dict[tuple[str, str], dict[str, Any]], sim_modes=("entropy", "modcos", "max")):
    """Precompute isolated-batch spectral pairs for every dataset and sim_mode."""
    spectra_by_ds: dict[str, list[list[tuple]]] = {}
    batch_ids_by_ds: dict[str, list[str]] = {}
    pairs_by_ds_mode: dict[tuple[str, str], dict[str, tuple[np.ndarray, np.ndarray]]] = {}

    for ds in DEV_DATASETS:
        ctx = captured[(ds, "noref")]
        mols = ctx["mols"]
        sp_map = BDN._load_dev_spectra(ds)
        spectra = [sp_map.get(m, []) for m in mols]
        b_ids = BDN._dev_batch_ids(ds, mols, gnps_batch_size=400, seed=0)
        spectra_by_ds[ds] = spectra
        batch_ids_by_ds[ds] = b_ids

        by_b: dict[str, list[int]] = defaultdict(list)
        for idx, bl in enumerate(b_ids):
            by_b[bl].append(idx)

        for sm in sim_modes:
            pdict: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for bl, idxs in by_b.items():
                if len(idxs) >= 2:
                    pdict[bl] = BDN.compute_batch_pairs([spectra[i] for i in idxs], sim_mode=sm)
            pairs_by_ds_mode[(ds, sm)] = pdict
    return spectra_by_ds, batch_ids_by_ds, pairs_by_ds_mode


def _eval_config(
    cfg: BDN.DeltaNetConfig,
    captured: dict[tuple[str, str], dict[str, Any]],
    spectra_by_ds: dict[str, list[list[tuple]]],
    batch_ids_by_ds: dict[str, list[str]],
    pairs_by_ds_mode: dict[tuple[str, str], dict[str, tuple[np.ndarray, np.ndarray]]],
    base_rr: dict[tuple[str, str], np.ndarray],
    datasets=DEV_DATASETS,
    modes=("noref", "twins", "nolib"),
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mode in modes:
        np_diffs, env_diffs, pub_diffs, gnps_diffs, pc_diffs = [], [], [], [], []
        np_up = np_dn = env_up = env_dn = 0
        for ds in datasets:
            ctx = captured[(ds, mode)]
            tot_new, _ = BDN.apply_batch_delta_network(
                mol_arr=ctx["mol_arr"],
                n_mol=len(ctx["mols"]),
                mol_ids=ctx["mols"],
                tot=ctx["tot"],
                frank=ctx["frank"],
                keys=ctx["keys"],
                smiles=ctx["smiles"],
                formula_key=ctx["formula_key"],
                spectra=spectra_by_ds[ds],
                lib_sim=ctx["lib_sim"],
                lib_cut=ctx["lib_cut"],
                batch_ids=batch_ids_by_ds[ds],
                config=cfg,
                precomputed_batch_pairs=pairs_by_ds_mode[(ds, cfg.sim_mode)],
            )
            rr, _t1 = _mrr_and_t1(
                ctx["mol_arr"], len(ctx["mols"]), tot_new, ctx["frank"], ctx["lib_sim"], ctx["lib_cut"], ctx["is_ans"]
            )
            mask = ctx["is_dev04"]
            diff = rr[mask] - base_rr[(ds, mode)][mask]
            if ds in NP_DATASETS:
                np_diffs.append(diff)
                np_up += int((diff > 1e-12).sum())
                np_dn += int((diff < -1e-12).sum())
            if ds == "enveda_natural_products":
                env_diffs.append(diff)
                env_up += int((diff > 1e-12).sum())
                env_dn += int((diff < -1e-12).sum())
            elif ds == "public_natural_products":
                pub_diffs.append(diff)
            elif ds == "gnps_timstof_stress":
                gnps_diffs.append(diff)
            pc_mask = mask & ctx["pubchem_only"]
            if pc_mask.any():
                pc_diffs.append(rr[pc_mask] - base_rr[(ds, mode)][pc_mask])

        np_d = np.concatenate(np_diffs) if np_diffs else np.zeros(0)
        env_d = np.concatenate(env_diffs) if env_diffs else np.zeros(0)
        pub_d = np.concatenate(pub_diffs) if pub_diffs else np.zeros(0)
        gnps_d = np.concatenate(gnps_diffs) if gnps_diffs else np.zeros(0)
        pc_d = np.concatenate(pc_diffs) if pc_diffs else np.zeros(0)
        out[mode] = {
            "np_0_4": float(np_d.mean()) if len(np_d) else 0.0,
            "np_up": np_up,
            "np_dn": np_dn,
            "enveda_0_4": float(env_d.mean()) if len(env_d) else 0.0,
            "env_up": env_up,
            "env_dn": env_dn,
            "public_np_0_4": float(pub_d.mean()) if len(pub_d) else 0.0,
            "gnps_0_4": float(gnps_d.mean()) if len(gnps_d) else 0.0,
            "dev_pubchem_only": float(pc_d.mean()) if len(pc_d) else 0.0,
        }
    return out


def _compute_raw_features_for_oof(
    cfg_template: BDN.DeltaNetConfig,
    captured: dict[tuple[str, str], dict[str, Any]],
    spectra_by_ds: dict[str, list[list[tuple]]],
    batch_ids_by_ds: dict[str, list[str]],
    pairs_by_ds_mode: dict[tuple[str, str], dict[str, tuple[np.ndarray, np.ndarray]]],
    mode: str = "noref",
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Precompute `(f_tan, f_struct)` per NP dataset so 5-fold OOF CV over `(w_tan, w_struct)` is instant."""
    cfg_tan = BDN.DeltaNetConfig(**{**cfg_template.__dict__, "w_tan": 1.0, "w_struct": 0.0, "enable_uniq": False})
    cfg_st = BDN.DeltaNetConfig(**{**cfg_template.__dict__, "w_tan": 0.0, "w_struct": 1.0, "enable_uniq": False})
    feats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for ds in NP_DATASETS:
        ctx = captured[(ds, mode)]
        tot_t, _ = BDN.apply_batch_delta_network(
            ctx["mol_arr"], len(ctx["mols"]), ctx["mols"], ctx["tot"], ctx["frank"], ctx["keys"],
            ctx["smiles"], ctx["formula_key"], spectra_by_ds[ds],
            lib_sim=ctx["lib_sim"], lib_cut=ctx["lib_cut"], batch_ids=batch_ids_by_ds[ds],
            config=cfg_tan, precomputed_batch_pairs=pairs_by_ds_mode[(ds, cfg_template.sim_mode)],
        )
        tot_s, _ = BDN.apply_batch_delta_network(
            ctx["mol_arr"], len(ctx["mols"]), ctx["mols"], ctx["tot"], ctx["frank"], ctx["keys"],
            ctx["smiles"], ctx["formula_key"], spectra_by_ds[ds],
            lib_sim=ctx["lib_sim"], lib_cut=ctx["lib_cut"], batch_ids=batch_ids_by_ds[ds],
            config=cfg_st, precomputed_batch_pairs=pairs_by_ds_mode[(ds, cfg_template.sim_mode)],
        )
        feats[ds] = (tot_t - ctx["tot"], tot_s - ctx["tot"])
    return feats


def run_oof_cv(
    cfg_template: BDN.DeltaNetConfig,
    captured: dict[tuple[str, str], dict[str, Any]],
    spectra_by_ds,
    batch_ids_by_ds,
    pairs_by_ds_mode,
    base_rr,
    w_tan_grid=(0.0, 0.5, 1.0, 1.5, 2.0, 3.0),
    w_struct_grid=(0.0, 0.5, 1.0, 1.5, 2.0, 3.0),
) -> dict[str, Any]:
    """Strict 5-fold OOF CV on `np_0_4` (`noref` mode) over `(w_tan >= 0, w_struct >= 0)`."""
    feats = _compute_raw_features_for_oof(
        cfg_template, captured, spectra_by_ds, batch_ids_by_ds, pairs_by_ds_mode, mode="noref"
    )
    # Pre-score every grid point per molecule on NP_DATASETS
    grid = [(wt, ws) for wt in w_tan_grid for ws in w_struct_grid]
    grid_rr: dict[tuple[float, float], dict[str, np.ndarray]] = {}
    for wt, ws in grid:
        by_ds = {}
        for ds in NP_DATASETS:
            ctx = captured[(ds, "noref")]
            ft, fs = feats[ds]
            tot_w = ctx["tot"] + wt * ft + ws * fs
            rr, _ = _mrr_and_t1(
                ctx["mol_arr"], len(ctx["mols"]), tot_w, ctx["frank"], ctx["lib_sim"], ctx["lib_cut"], ctx["is_ans"]
            )
            by_ds[ds] = rr
        grid_rr[(wt, ws)] = by_ds

    # Concatenate fold labels and is_dev04 across NP_DATASETS
    folds_all = np.concatenate([captured[(ds, "noref")]["folds"][captured[(ds, "noref")]["is_dev04"]] for ds in NP_DATASETS])
    base_all = np.concatenate([base_rr[(ds, "noref")][captured[(ds, "noref")]["is_dev04"]] for ds in NP_DATASETS])
    grid_all = {
        pt: np.concatenate([grid_rr[pt][ds][captured[(ds, "noref")]["is_dev04"]] for ds in NP_DATASETS])
        for pt in grid
    }

    oof_rr = np.zeros_like(base_all)
    fold_choices: dict[str, dict[str, Any]] = {}
    for f in ("0", "1", "2", "3", "4"):
        tr = folds_all != f
        va = folds_all == f
        best_pt = (0.0, 0.0)
        best_val = -1e9
        for pt in grid:
            val = float(grid_all[pt][tr].mean())
            if val > best_val + 1e-12:
                best_val = val
                best_pt = pt
        oof_rr[va] = grid_all[best_pt][va]
        fold_choices[f] = {
            "w_tan": best_pt[0],
            "w_struct": best_pt[1],
            "train_diff": float((grid_all[best_pt][tr] - base_all[tr]).mean()),
            "val_diff": float((grid_all[best_pt][va] - base_all[va]).mean()),
        }

    # Also compute full-np_0_4 median/mean chosen weights
    med_wt = float(np.median([v["w_tan"] for v in fold_choices.values()]))
    med_ws = float(np.median([v["w_struct"] for v in fold_choices.values()]))
    oof_diff = float((oof_rr - base_all).mean())
    oof_up = int(((oof_rr - base_all) > 1e-12).sum())
    oof_dn = int(((oof_rr - base_all) < -1e-12).sum())
    return {
        "oof_np_0_4_diff": oof_diff,
        "oof_up": oof_up,
        "oof_dn": oof_dn,
        "median_w_tan": med_wt,
        "median_w_struct": med_ws,
        "folds": fold_choices,
    }


def run_batch_size_sensitivity(
    cfg: BDN.DeltaNetConfig,
    captured: dict[tuple[str, str], dict[str, Any]],
    spectra_by_ds,
    base_rr,
    sizes=(50, 100, 171, 400),
    seeds=(0, 1, 2),
) -> dict[str, Any]:
    """Measure sensitivity to batch size on `enveda_natural_products` and `public_natural_products` (`noref`)."""
    res: dict[str, Any] = {}
    for ds in ("enveda_natural_products", "public_natural_products"):
        ctx = captured[(ds, "noref")]
        mols = ctx["mols"]
        n = len(mols)
        mask = ctx["is_dev04"]
        res[ds] = {}
        for sz in sizes:
            if sz >= n:
                b_ids = [f"{ds}::full"] * n
                tot_new, st = BDN.apply_batch_delta_network(
                    ctx["mol_arr"], n, mols, ctx["tot"], ctx["frank"], ctx["keys"],
                    ctx["smiles"], ctx["formula_key"], spectra_by_ds[ds],
                    lib_sim=ctx["lib_sim"], lib_cut=ctx["lib_cut"], batch_ids=b_ids, config=cfg,
                )
                rr, _ = _mrr_and_t1(ctx["mol_arr"], n, tot_new, ctx["frank"], ctx["lib_sim"], ctx["lib_cut"], ctx["is_ans"])
                diff = float((rr[mask] - base_rr[(ds, "noref")][mask]).mean())
                res[ds][str(sz)] = {"mean_diff": diff, "n_seeds": 1, "seconds": st["seconds"]}
            else:
                diffs, secs = [], []
                for sd in seeds:
                    order = np.random.default_rng(sd).permutation(n)
                    b_ids = [""] * n
                    for k, i in enumerate(order):
                        b_ids[i] = f"{ds}::s{sd}_b{k // sz}"
                    tot_new, st = BDN.apply_batch_delta_network(
                        ctx["mol_arr"], n, mols, ctx["tot"], ctx["frank"], ctx["keys"],
                        ctx["smiles"], ctx["formula_key"], spectra_by_ds[ds],
                        lib_sim=ctx["lib_sim"], lib_cut=ctx["lib_cut"], batch_ids=b_ids, config=cfg,
                    )
                    rr, _ = _mrr_and_t1(ctx["mol_arr"], n, tot_new, ctx["frank"], ctx["lib_sim"], ctx["lib_cut"], ctx["is_ans"])
                    diffs.append(float((rr[mask] - base_rr[(ds, "noref")][mask]).mean()))
                    secs.append(st["seconds"])
                res[ds][str(sz)] = {
                    "mean_diff": float(np.mean(diffs)),
                    "min_diff": float(np.min(diffs)),
                    "max_diff": float(np.max(diffs)),
                    "n_seeds": len(seeds),
                    "mean_seconds": round(float(np.mean(secs)), 3),
                }
    return res


def benchmark_kaggle_400(cfg: BDN.DeltaNetConfig, captured, spectra_by_ds) -> dict[str, Any]:
    """Cold-cache timing on a realistic 400-molecule batch (first 400 mols of `public_natural_products`)."""
    ds = "public_natural_products"
    ctx = captured[(ds, "noref")]
    n_target = 400
    keep_mols = set(range(n_target))
    row_mask = np.isin(ctx["mol_arr"], list(keep_mols))
    mols_400 = ctx["mols"][:n_target]
    mol_arr_400 = ctx["mol_arr"][row_mask]
    # Clear RDKit caches for realistic cold Kaggle timing
    BDN.morgan_fp.cache_clear()
    BDN.formula_vector.cache_clear()
    BDN.murcko_scaffold.cache_clear()
    BDN.smirks_product_keys.cache_clear()
    t0 = time.time()
    _tot_new, st = BDN.apply_batch_delta_network(
        mol_arr=mol_arr_400,
        n_mol=n_target,
        mol_ids=mols_400,
        tot=ctx["tot"][row_mask],
        frank=ctx["frank"][row_mask],
        keys=ctx["keys"][row_mask],
        smiles=ctx["smiles"][row_mask],
        formula_key=ctx["formula_key"][row_mask],
        spectra=spectra_by_ds[ds][:n_target],
        lib_sim=ctx["lib_sim"][row_mask],
        lib_cut=ctx["lib_cut"][row_mask] if isinstance(ctx["lib_cut"], np.ndarray) else ctx["lib_cut"],
        batch_ids=None,  # single 400-molecule batch, as on Kaggle
        config=cfg,
    )
    elapsed = time.time() - t0
    return {"n_molecules": n_target, "cold_seconds_single_thread": round(elapsed, 2), "stats": st}


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cdir = INPUTS / "dev04_cube"
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cdir)
    _, molecules, base, chans = DC.load_cube(cdir, channels=J.needed_channels_for_spec(spec))

    print("1. Capturing wave_d_s4_t1a contexts & baseline MRR...", flush=True)
    captured = _extract_ds_contexts(molecules, base, chans, spec, cdir)
    base_rr: dict[tuple[str, str], np.ndarray] = {}
    for ds in DEV_DATASETS:
        for mode in ("noref", "twins", "nolib"):
            ctx = captured[(ds, mode)]
            rr, _ = _mrr_and_t1(
                ctx["mol_arr"], len(ctx["mols"]), ctx["tot"], ctx["frank"], ctx["lib_sim"], ctx["lib_cut"], ctx["is_ans"]
            )
            base_rr[(ds, mode)] = rr

    print("2. Precomputing isolated-batch spectral pairs...", flush=True)
    spectra_by_ds, batch_ids_by_ds, pairs_by_ds_mode = _precompute_all_pairs(captured)

    # 3. Component ablations (all on fixed interpretable weights + OOF CV on np_0_4)
    print("3. Running component ablations...", flush=True)
    ablation_specs: list[tuple[str, BDN.DeltaNetConfig]] = [
        ("A1_old_uncond_tan1", BDN.DeltaNetConfig(w_tan=1.0, w_struct=0.0, anchor_mode="unconditional", tan_power=1.0, delta_boost=0.0, min_sim=0.0)),
        ("A1b_old_uncond_tan1_s50", BDN.DeltaNetConfig(w_tan=1.0, w_struct=0.0, anchor_mode="unconditional", tan_power=1.0, delta_boost=0.0, min_sim=0.50)),
        ("A2_conf_tan1_no_delta", BDN.DeltaNetConfig(w_tan=1.0, w_struct=0.0, anchor_mode="nolib_conf", anchor_min_p1=0.70, anchor_min_margin=1.0, tan_power=1.0, delta_boost=0.0, min_sim=0.50)),
        ("A2b_conf_tan2_delta_boost", BDN.DeltaNetConfig(w_tan=1.0, w_struct=0.0, anchor_mode="nolib_conf", anchor_min_p1=0.70, anchor_min_margin=1.0, tan_power=2.0, delta_boost=1.0, min_sim=0.50)),
        ("A3_conf_tan2_req_bio_delta", BDN.DeltaNetConfig(w_tan=1.0, w_struct=0.0, anchor_mode="nolib_conf", anchor_min_p1=0.70, anchor_min_margin=1.0, tan_power=2.0, require_bio_delta=True, min_sim=0.50)),
        ("A4a_smirks_only", BDN.DeltaNetConfig(w_tan=0.0, w_struct=1.0, smirks_weight=1.0, scaf_weight=0.0, anchor_mode="nolib_conf", anchor_min_p1=0.70, anchor_min_margin=1.0, min_sim=0.50)),
        ("A4b_scaf_only", BDN.DeltaNetConfig(w_tan=0.0, w_struct=1.0, smirks_weight=0.0, scaf_weight=1.0, anchor_mode="nolib_conf", anchor_min_p1=0.70, anchor_min_margin=1.0, min_sim=0.50)),
        ("A4c_smirks_plus_scaf", BDN.DeltaNetConfig(w_tan=0.0, w_struct=1.0, smirks_weight=1.0, scaf_weight=0.5, anchor_mode="nolib_conf", anchor_min_p1=0.70, anchor_min_margin=1.0, min_sim=0.50)),
        ("A5a_comb_nolib_conf", BDN.DeltaNetConfig(w_tan=1.0, w_struct=1.0, smirks_weight=1.0, scaf_weight=0.5, anchor_mode="nolib_conf", anchor_min_p1=0.70, anchor_min_margin=1.0, tan_power=2.0, delta_boost=1.0, min_sim=0.50)),
        ("A5b_comb_lib_or_conf", BDN.DeltaNetConfig(w_tan=1.0, w_struct=1.0, smirks_weight=1.0, scaf_weight=0.5, anchor_mode="lib_or_conf", anchor_min_p1=0.70, anchor_min_margin=1.0, tan_power=2.0, delta_boost=1.0, min_sim=0.50)),
        ("A5c_comb_lib_agree_or_conf", BDN.DeltaNetConfig(w_tan=1.0, w_struct=1.0, smirks_weight=1.0, scaf_weight=0.5, anchor_mode="lib_agree_or_conf", anchor_min_p1=0.70, anchor_min_margin=1.0, tan_power=2.0, delta_boost=1.0, min_sim=0.50)),
        ("A6a_sim_modcos", BDN.DeltaNetConfig(w_tan=1.0, w_struct=1.0, sim_mode="modcos", min_sim=0.50)),
        ("A6b_sim_max", BDN.DeltaNetConfig(w_tan=1.0, w_struct=1.0, sim_mode="max", min_sim=0.50)),
        ("A6c_min_sim_040", BDN.DeltaNetConfig(w_tan=1.0, w_struct=1.0, min_sim=0.40)),
        ("A6d_min_sim_060", BDN.DeltaNetConfig(w_tan=1.0, w_struct=1.0, min_sim=0.60)),
        ("A7a_query_gate_p1_90", BDN.DeltaNetConfig(w_tan=1.0, w_struct=1.0, query_max_p1=0.90)),
        ("A7b_query_gate_p1_80", BDN.DeltaNetConfig(w_tan=1.0, w_struct=1.0, query_max_p1=0.80)),
        ("A8a_uniq_only_p05", BDN.DeltaNetConfig(w_tan=0.0, w_struct=0.0, enable_uniq=True, uniq_penalty=0.5, uniq_margin_gap=1.5, uniq_max_loser_margin=1.5)),
        ("A8b_uniq_only_p15", BDN.DeltaNetConfig(w_tan=0.0, w_struct=0.0, enable_uniq=True, uniq_penalty=1.5, uniq_margin_gap=1.5, uniq_max_loser_margin=1.5)),
        ("A8c_comb_plus_uniq", BDN.DeltaNetConfig(w_tan=1.0, w_struct=1.0, enable_uniq=True, uniq_penalty=0.5, uniq_margin_gap=1.5, uniq_max_loser_margin=1.5)),
    ]

    ablation_results: dict[str, Any] = {}
    print(f"{'Name':28s} | {'NP04 nr':>8s} {'+/-':>7s} | {'Env nr':>8s} | {'NP04 tw':>8s} | {'NP04 nl':>8s} | {'GNPS nr':>8s} | {'PC nr':>8s}")
    print("-" * 102)
    for name, cfg in ablation_specs:
        res = _eval_config(cfg, captured, spectra_by_ds, batch_ids_by_ds, pairs_by_ds_mode, base_rr)
        ablation_results[name] = res
        nr, tw, nl = res["noref"], res["twins"], res["nolib"]
        print(
            f"{name:28s} | {nr['np_0_4']:+8.4f} {nr['np_up']:+3d}/-{nr['np_dn']:<2d} | "
            f"{nr['enveda_0_4']:+8.4f} | {tw['np_0_4']:+8.4f} | {nl['np_0_4']:+8.4f} | "
            f"{nr['gnps_0_4']:+8.4f} | {nr['dev_pubchem_only']:+8.4f}",
            flush=True,
        )

    # 4. Strict 5-fold OOF CV on np_0_4 for the top candidate architectures (including RECOMMENDED_CONFIG)
    print("\n4. Running strict 5-fold OOF CV on np_0_4 (noref)...", flush=True)
    oof_candidates = {
        "modcos_nolib_s50_qg90_1d": (
            BDN.DeltaNetConfig(sim_mode="modcos", anchor_mode="nolib_conf", anchor_min_p1=0.70, anchor_min_margin=1.0, tan_power=2.0, delta_boost=1.0, min_sim=0.50, query_max_p1=0.90),
            (0.0,),
        ),
        "modcos_nolib_s50_qg90_2d": (
            BDN.DeltaNetConfig(sim_mode="modcos", anchor_mode="nolib_conf", anchor_min_p1=0.70, anchor_min_margin=1.0, tan_power=2.0, delta_boost=1.0, min_sim=0.50, query_max_p1=0.90),
            (0.0, 0.5, 1.0, 1.5, 2.0, 3.0),
        ),
        "modcos_nolib_s50_1d": (
            BDN.DeltaNetConfig(sim_mode="modcos", anchor_mode="nolib_conf", anchor_min_p1=0.70, anchor_min_margin=1.0, tan_power=2.0, delta_boost=1.0, min_sim=0.50, query_max_p1=1.0),
            (0.0,),
        ),
        "entropy_nolib_s50_qg90_1d": (
            BDN.DeltaNetConfig(sim_mode="entropy", anchor_mode="nolib_conf", anchor_min_p1=0.70, anchor_min_margin=1.0, tan_power=2.0, delta_boost=1.0, min_sim=0.50, query_max_p1=0.90),
            (0.0,),
        ),
    }
    oof_results: dict[str, Any] = {}
    for cname, (tmpl, ws_grid) in oof_candidates.items():
        oof = run_oof_cv(tmpl, captured, spectra_by_ds, batch_ids_by_ds, pairs_by_ds_mode, base_rr, w_struct_grid=ws_grid)
        oof_results[cname] = oof
        print(
            f"  OOF {cname:26s}: np_0_4={oof['oof_np_0_4_diff']:+.4f} (+{oof['oof_up']}/-{oof['oof_dn']}) | "
            f"med w_tan={oof['median_w_tan']}, w_struct={oof['median_w_struct']} | "
            f"folds={[ (v['w_tan'], v['w_struct']) for v in oof['folds'].values() ]}",
            flush=True,
        )

    best_name = "modcos_nolib_s50_qg90_1d"
    best_cfg = BDN.RECOMMENDED_CONFIG
    print(f"\nSelected RECOMMENDED_CONFIG ({best_name}): sim_mode={best_cfg.sim_mode}, anchor_mode={best_cfg.anchor_mode}, query_max_p1={best_cfg.query_max_p1}, w_tan={best_cfg.w_tan}, w_struct={best_cfg.w_struct}", flush=True)

    print("5. Running batch-size sensitivity & Kaggle 400-mol runtime projection on RECOMMENDED_CONFIG...", flush=True)
    bs_sens = run_batch_size_sensitivity(best_cfg, captured, spectra_by_ds, base_rr)
    k400 = benchmark_kaggle_400(best_cfg, captured, spectra_by_ds)
    print(f"  Batch-size sensitivity: {json.dumps(bs_sens)}", flush=True)
    print(f"  Kaggle 400-mol cold runtime: {k400['cold_seconds_single_thread']}s (stats: {k400['stats']})", flush=True)

    payload = {
        "best_oof_name": best_name,
        "best_config": best_cfg.__dict__,
        "ablations": ablation_results,
        "oof_cv": oof_results,
        "batch_size_sensitivity": bs_sens,
        "kaggle_400_benchmark": k400,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    out_json = OUT_DIR / "ablations_and_oof.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_json} in {payload['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
