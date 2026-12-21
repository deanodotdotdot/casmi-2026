"""Fast 5-fold OOF CV sweep of APRIOR v2 formulations on `dev04_cube` (`wave_d_s4_t1a` baseline).

Uses `judge.py`'s exact `score_arrangement_on_cube` + `cube_hook` to capture exact base `tot`,
`lib_sim`, `lib_cut` per dataset/mode ONCE, then evaluates all formulations (`polarity`,
`neg_contrast`, `adduct_targeted`, `adduct_polarity`), `alpha in {0.0, 0.25, 0.5, 1.0}`,
`center in {shortlist, formula}`, `keep1 in {False, True}`, and both models (`gbdt`, `logreg`)
with strict 5-fold OOF CV on `np_0_4` ONLY (weight >= 0, 0% spectral shrinkage, never fit on GNPS).
"""
from __future__ import annotations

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

from pipeline.aprior.np_ionization import (
    HEAD_NAMES,
    apply_keep1_guard,
    center_scores,
    compute_raw_molecule_scores,
)
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.isomer_rank import score as rank_score
from pipeline.paths import INPUTS, OUT

W_GRID = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 0.80, 1.00, 1.50]
NP_DATASETS = {"enveda_natural_products", "public_natural_products", "timsbench_plant_standards"}


def capture_base_state(cube_dir: Path) -> tuple[pd.DataFrame, dict[tuple[str, str], dict[str, Any]]]:
    """Run `judge.score_arrangement_on_cube` once with a capture hook to get exact `wave_d_s4_t1a` arrays."""
    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    _, molecules, base, channels = DC.load_cube(cube_dir, channels=judge.needed_channels_for_spec(spec))

    captured: dict[tuple[str, str], dict[str, Any]] = {}

    def _cap(ds: str, ctx: dict[str, Any]):
        mode = ctx["mode"]
        cands = ctx["candidates"]
        captured[(ds, mode)] = {
            "mols": list(ctx["mols"]),
            "mol_arr": ctx["mol_arr"].copy(),
            "short": ctx["short"].copy(),
            "tot": ctx["tot"].copy(),
            "lib_sim": None if ctx["lib_sim"] is None else ctx["lib_sim"].copy(),
            "lib_cut": ctx["lib_cut"].copy() if isinstance(ctx["lib_cut"], np.ndarray) else ctx["lib_cut"],
            "frank": cands["formula_rank"].to_numpy(np.int64),
            "is_ans": cands["is_answer"].to_numpy(dtype=bool),
            "smiles": ["" if s is None else str(s) for s in cands["smiles"].tolist()],
            "formula_key": cands["formula_key"].to_numpy(),
            "molecules": ctx["molecules"].copy(),
        }
        return ctx["tot"], ctx["lib_sim"], ctx["lib_cut"]

    base_pm = judge.score_arrangement_on_cube(
        molecules, base, channels, spec, tier="dev04", modes=("noref", "nolib"), hook=_cap, cube_dir=cube_dir
    )
    return base_pm, captured


def compute_centered_deltas(
    st: dict[str, Any],
    smi_to_i: dict[str, int],
    cache_probs: dict[str, np.ndarray],
    cache_ok: np.ndarray,
    *,
    formulation: str,
    alpha: float,
    p_clip: float,
    center: str,
) -> np.ndarray:
    """Compute centered per-shortlist-row APRIOR v2 delta vector (for weight = 1.0)."""
    raw_short = np.asarray(st["short"])
    short_idx = np.flatnonzero(raw_short) if raw_short.dtype == bool else raw_short.astype(np.int64, copy=False)
    n_tot = len(st["tot"])
    delta_full = np.zeros(n_tot, dtype=np.float64)
    if len(short_idx) == 0:
        return delta_full

    short_smis = [st["smiles"][i] for i in short_idx.tolist()]
    u_idx = np.array([smi_to_i.get(s, -1) for s in short_smis], dtype=np.int64)
    valid_s = (u_idx >= 0) & cache_ok[np.maximum(u_idx, 0)]
    probs_s = {h: np.where(u_idx >= 0, arr[np.maximum(u_idx, 0)], np.nan) for h, arr in cache_probs.items()}

    mol_arr = st["mol_arr"]
    s_mol = mol_arr[short_idx]
    s_fkeys = st["formula_key"][short_idx] if center == "formula" else None
    mols_df = st["molecules"]
    has_pos_arr = mols_df["has_pos"].astype(bool).to_numpy()
    has_neg_arr = mols_df["has_neg"].astype(bool).to_numpy()
    add_csv_arr = mols_df["adducts_csv"].tolist()

    ord_m = np.argsort(s_mol, kind="stable")
    s_mol_ord = s_mol[ord_m]
    seg = np.flatnonzero(np.r_[True, s_mol_ord[1:] != s_mol_ord[:-1]])
    ends = np.r_[seg[1:], len(s_mol_ord)]

    delta_short = np.zeros(len(short_idx), dtype=np.float64)
    for lo, hi in zip(seg.tolist(), ends.tolist()):
        loc = ord_m[lo:hi]
        mi = int(s_mol_ord[lo])
        p_m = {h: arr[loc] for h, arr in probs_s.items()}
        raw_m = compute_raw_molecule_scores(
            p_m,
            has_pos=bool(has_pos_arr[mi]),
            has_neg=bool(has_neg_arr[mi]),
            adducts_csv=add_csv_arr[mi],
            formulation=formulation,
            alpha=alpha,
            p_clip=p_clip,
        )
        fk_m = s_fkeys[loc] if s_fkeys is not None else None
        delta_short[loc] = center_scores(raw_m, valid_s[loc], formula_keys=fk_m, center=center)

    delta_full[short_idx] = delta_short
    return delta_full


def score_rr_for_state(st: dict[str, Any], delta_full: np.ndarray, w: float, keep1: bool) -> np.ndarray:
    tot_base = st["tot"]
    tot_after = tot_base + float(w) * delta_full if w > 0.0 else tot_base
    mol_arr = st["mol_arr"]
    frank = st["frank"]
    n_mol = len(st["mols"])
    if keep1 and w > 0.0:
        tot_after = apply_keep1_guard(tot_base, tot_after, mol_arr, frank, n_mol)
    perm, _ = rank_score.order(mol_arr, np.nan_to_num(tot_after, nan=-1e9), frank, st["lib_sim"], st["lib_cut"])
    pm_arr = mol_arr[perm]
    starts_p = np.searchsorted(pm_arr, np.arange(n_mol))
    ends_p = np.r_[starts_p[1:], len(perm)]
    is_ans = st["is_ans"]
    rr = np.zeros(n_mol, dtype=np.float64)
    for mi in range(n_mol):
        a_p, b_p = int(starts_p[mi]), int(ends_p[mi])
        for k_idx, r in enumerate(perm[a_p : min(b_p, a_p + 25)]):
            if is_ans[r]:
                rr[mi] = 1.0 / float(k_idx + 1)
                break
    return rr


def main() -> None:
    t0 = time.monotonic()
    cube_dir = INPUTS / "dev04_cube"
    out_dir = OUT / "track1b_np_ionization"
    res_dir = ROOT / "pipeline" / "results" / "track1b_np_ionization"

    print("1. Capturing exact wave_d_s4_t1a dev04_cube base state...")
    base_pm, captured = capture_base_state(cube_dir)
    molecules = pd.read_parquet(cube_dir / "molecules.parquet")
    mol_meta = molecules.set_index("molecule_id")

    # Precompute baseline RR arrays per (ds, mode)
    base_rr: dict[tuple[str, str], np.ndarray] = {}
    for key, st in captured.items():
        base_rr[key] = score_rr_for_state(st, np.zeros(len(st["tot"])), 0.0, False)

    # Verify exact match with base_pm
    for (ds, mode), st in captured.items():
        mids = st["mols"]
        expected = base_pm.set_index("molecule_id").loc[mids, f"rr_{mode}"].to_numpy(np.float64)
        diff = float(np.max(np.abs(base_rr[(ds, mode)] - expected)))
        assert diff < 1e-12, f"Mismatch on {ds}/{mode}: {diff}"
    print("   Verified 0.0 exact parity with judge.score_arrangement_on_cube.")

    # Load both probability caches
    caches: dict[str, tuple[dict[str, int], dict[str, np.ndarray], np.ndarray]] = {}
    for mname in ("gbdt", "logreg"):
        z = np.load(out_dir / f"cache_{mname}.npz", allow_pickle=False)
        smis = z["smiles"].tolist()
        caches[mname] = (
            {str(s): i for i, s in enumerate(smis)},
            {h: z[f"p_{h}"].astype(np.float64) for h in HEAD_NAMES if f"p_{h}" in z.files},
            z["valid"].astype(bool),
        )

    # Identify dev04 NP fold indices per dataset
    np_datasets_present = sorted({ds for ds, _ in captured.keys() if ds in NP_DATASETS})
    all_datasets_present = sorted({ds for ds, _ in captured.keys()})

    rows: list[dict[str, Any]] = []
    for mname in ("gbdt", "logreg"):
        smi_to_i, c_probs, c_ok = caches[mname]
        for formulation in ("polarity", "neg_contrast", "adduct_targeted", "adduct_polarity"):
            alphas = (0.0, 0.25, 0.5, 1.0)
            for alpha in alphas:
                for center in ("shortlist", "formula"):
                    # Precompute delta_full once per dataset (same for noref & nolib!)
                    deltas_by_ds: dict[str, np.ndarray] = {}
                    for ds in all_datasets_present:
                        deltas_by_ds[ds] = compute_centered_deltas(
                            captured[(ds, "noref")],
                            smi_to_i,
                            c_probs,
                            c_ok,
                            formulation=formulation,
                            alpha=alpha,
                            p_clip=0.05,
                            center=center,
                        )
                    for keep1 in (False, True):
                        # Evaluate W_GRID on NP datasets (noref & nolib)
                        rr_grid_noref: dict[str, dict[float, np.ndarray]] = {ds: {} for ds in all_datasets_present}
                        rr_grid_nolib: dict[str, dict[float, np.ndarray]] = {ds: {} for ds in all_datasets_present}
                        for w in W_GRID:
                            for ds in np_datasets_present:
                                rr_grid_noref[ds][w] = score_rr_for_state(captured[(ds, "noref")], deltas_by_ds[ds], w, keep1)
                                rr_grid_nolib[ds][w] = score_rr_for_state(captured[(ds, "nolib")], deltas_by_ds[ds], w, keep1)

                        # Strict 5-fold OOF CV on np_0_4 (noref) ONLY!
                        fold_w: dict[str, float] = {}
                        oof_noref_np: list[float] = []
                        oof_nolib_np: list[float] = []
                        oof_noref_env: list[float] = []
                        oof_nolib_env: list[float] = []
                        base_noref_np: list[float] = []
                        base_nolib_np: list[float] = []
                        base_noref_env: list[float] = []
                        base_nolib_env: list[float] = []

                        # Collect per-mol fold array on NP datasets (only is_dev04 == True, folds 0..4)
                        for f in ("0", "1", "2", "3", "4"):
                            best_w = 0.0
                            best_gain = -1e9
                            for w in W_GRID:
                                tr_gains: list[float] = []
                                for ds in np_datasets_present:
                                    m_df = captured[(ds, "noref")]["molecules"]
                                    mask_tr = m_df["is_dev04"].astype(bool).to_numpy() & (m_df["fold"].astype(str).to_numpy() != f)
                                    if mask_tr.any():
                                        tr_gains.extend((rr_grid_noref[ds][w][mask_tr] - base_rr[(ds, "noref")][mask_tr]).tolist())
                                g_mean = float(np.mean(tr_gains))
                                if g_mean > best_gain + 1e-12:
                                    best_gain = g_mean
                                    best_w = w
                            fold_w[f] = best_w

                            for ds in np_datasets_present:
                                m_df = captured[(ds, "noref")]["molecules"]
                                mask_va = m_df["is_dev04"].astype(bool).to_numpy() & (m_df["fold"].astype(str).to_numpy() == f)
                                if not mask_va.any():
                                    continue
                                oof_noref_np.extend(rr_grid_noref[ds][best_w][mask_va].tolist())
                                oof_nolib_np.extend(rr_grid_nolib[ds][best_w][mask_va].tolist())
                                base_noref_np.extend(base_rr[(ds, "noref")][mask_va].tolist())
                                base_nolib_np.extend(base_rr[(ds, "nolib")][mask_va].tolist())
                                if ds == "enveda_natural_products":
                                    oof_noref_env.extend(rr_grid_noref[ds][best_w][mask_va].tolist())
                                    oof_nolib_env.extend(rr_grid_nolib[ds][best_w][mask_va].tolist())
                                    base_noref_env.extend(base_rr[(ds, "noref")][mask_va].tolist())
                                    base_nolib_env.extend(base_rr[(ds, "nolib")][mask_va].tolist())

                        # Also check best fixed weight on np_0_4 (diagnostic oracle upper bound)
                        best_fixed_w = 0.0
                        best_fixed_gain = -1e9
                        for w in W_GRID:
                            gs = []
                            for ds in np_datasets_present:
                                m_df = captured[(ds, "noref")]["molecules"]
                                mask = m_df["is_dev04"].astype(bool).to_numpy()
                                gs.extend((rr_grid_noref[ds][w][mask] - base_rr[(ds, "noref")][mask]).tolist())
                            gm = float(np.mean(gs))
                            if gm > best_fixed_gain + 1e-12:
                                best_fixed_gain = gm
                                best_fixed_w = w

                        d_np_noref = float(np.mean(oof_noref_np) - np.mean(base_noref_np))
                        d_np_nolib = float(np.mean(oof_nolib_np) - np.mean(base_nolib_np))
                        d_env_noref = float(np.mean(oof_noref_env) - np.mean(base_noref_env))
                        d_env_nolib = float(np.mean(oof_nolib_env) - np.mean(base_nolib_env))

                        # Check GNPS dev_pubchem_only at median OOF weight
                        med_w = float(np.median(list(fold_w.values())))
                        gnps_st = captured[("gnps_timstof_stress", "noref")]
                        gnps_rr = score_rr_for_state(gnps_st, deltas_by_ds["gnps_timstof_stress"], med_w, keep1)
                        gnps_pc = gnps_st["molecules"]["is_dev04"].astype(bool).to_numpy() & gnps_st["molecules"]["pubchem_only"].astype(bool).to_numpy()
                        d_gnps_pc = float(np.mean(gnps_rr[gnps_pc] - base_rr[("gnps_timstof_stress", "noref")][gnps_pc]))

                        rows.append({
                            "model": mname,
                            "formulation": formulation,
                            "alpha": alpha,
                            "center": center,
                            "keep1": keep1,
                            "fold_w": fold_w,
                            "med_w": med_w,
                            "oof_np_noref": round(d_np_noref, 5),
                            "oof_np_nolib": round(d_np_nolib, 5),
                            "oof_env_noref": round(d_env_noref, 5),
                            "oof_env_nolib": round(d_env_nolib, 5),
                            "gnps_pc_noref": round(d_gnps_pc, 5),
                            "oracle_fixed_w": best_fixed_w,
                            "oracle_np_noref": round(best_fixed_gain, 5),
                        })

    res_df = pd.DataFrame(rows).sort_values("oof_np_noref", ascending=False)
    (res_dir / "oof_sweep.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"\nSweep finished in {time.monotonic() - t0:.1f}s ({len(rows)} configs).")
    print("\n=== Top 15 configs by OOF np_0_4 (noref) ===")
    cols = ["model", "formulation", "alpha", "center", "keep1", "med_w", "oof_np_noref", "oof_np_nolib", "oof_env_noref", "oof_env_nolib", "gnps_pc_noref", "oracle_np_noref"]
    print(res_df[cols].head(15).to_string(index=False))

    print("\n=== Best config per (formulation, keep1) ===")
    best_grp = res_df.groupby(["formulation", "keep1"], as_index=False).first()
    print(best_grp[cols].to_string(index=False))


if __name__ == "__main__":
    main()
