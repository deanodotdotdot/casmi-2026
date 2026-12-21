"""Strict 5-fold `IK14`-nested OOF evaluation for `QM-03` (Alkali Chelation, `Cl-` Binding & Dehydration).

Evaluates strictly on the routed `{[M+Na]+, [M+K]+, [M-H2O+H]+, [M-2H2O+H]+, [M+Cl]-}` slice of
`dev04` (`enveda_0_4`, `timsbench`, `public_natural_products`, `gnps_timstof_stress`) with ZERO
CASMI reads:
  1. Reuses read-only `build/qm_shared_cache/{neutral_conformers,aimnet_cache}` merged with
     `QM-03`'s `AIMNet2` cache.
  2. Computes the 7 strictly coupled `(Observed MS2 Spectrum x Candidate QM-03)` features with
     `0%` spectrum-blind static prior weight and shortlist-mean imputation (`qm_missing` -> `0.0`).
  3. Enforces `coef >= 0` (`NonNegativeQMCombiner`, `0%` prior shrinkage) with pure-NumPy JSON
     export (`qm03_combiner.json`, `max_abs_diff = 0.0`).
  4. Runs BOTH mandatory anti-leakage controls:
     - 5-seed within-formula shuffled-score null control (`mean <= +0.0002`),
     - 5-seed query-spectrum permutation test (`LCHO-07` static-prior guard, `mean <= +0.0005`).
  5. Evaluates the Kill / Keep Gate: paired OOF MRR@25 gain `>= +0.008` on the routed `dev04`
     slice (`enveda_0_4 >= 0`, `timsbench >= 0`, `np_0_4 >= 0`), writes aligned 396,292-row
     `oof_scores.parquet`, and optionally calls official `judge.py cube`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.paths import INPUTS, OUT
from pipeline.qm.adduct_chelation import (
    QM03_FEATURE_NAMES,
    QM03_ROUTED_ADDUCTS,
    REF_CL_KEY,
    REF_H2O_KEY,
    CandidateQM03Profile,
    NonNegativeQMCombiner,
    center_shortlist_features,
    compute_pocket_vmin_kcal,
    detect_chelation_pockets,
    enumerate_dehydration_sites,
    score_spectrum_qm03_interaction,
)
from pipeline.qm.aimnet_runner import QMOutputItem, load_aimnet_cache
from pipeline.qm.conformers import ConformerResult, load_conformer_cache
from pipeline.results.qm03_adduct_chelation.colab_run_qm03 import (
    SHARED_AIMNET_CACHE,
    SHARED_NEUTRAL_CACHE,
    extract_routed_dev04_shortlist,
    load_routed_adducts_by_molecule,
)
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c

OUT_DIR = Path(__file__).resolve().parent
WORK_BUILD = OUT / "qm03_adduct_chelation"


def load_dev_spectra_by_molecule(
    datasets: tuple[str, ...] = DC.DEV_DATASETS,
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Load MS2 spectra for `DEV_DATASETS` (strictly zero CASMI access)."""
    DC.assert_no_casmi(list(datasets))
    cols = [
        "molecule_id",
        "adduct",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "collision_energy_ev",
    ]
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds in datasets:
        p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        df = pq.read_table(p, columns=cols).to_pandas()
        for mid, grp in df.groupby("molecule_id", sort=False):
            out[(str(ds), str(mid))] = grp.to_dict(orient="records")
    return out


def build_qm03_profiles_from_caches(
    unique_smiles: list[str],
    conformer_map: Mapping[str, ConformerResult],
    aimnet_cache: Mapping[str, QMOutputItem],
) -> tuple[dict[str, CandidateQM03Profile], dict[str, Any]]:
    """Aggregate `AIMNet2` neutral charges, `Cl-` binding, and dehydration enthalpies per SMILES."""
    # Reference energies
    ref_h2o_item = aimnet_cache.get(REF_H2O_KEY)
    e_h2o = float(ref_h2o_item.energy_kcal) if (ref_h2o_item and ref_h2o_item.ok) else float("nan")
    ref_cl_item = aimnet_cache.get(REF_CL_KEY)
    e_cl = float(ref_cl_item.energy_kcal) if (ref_cl_item and ref_cl_item.ok) else 0.0
    cl_ref_ok = bool(ref_cl_item and ref_cl_item.ok)

    # Index cache by canonical_smiles
    neutral_items: dict[str, QMOutputItem] = {}
    protomer_min_e: dict[str, float] = {}
    cl_min_e: dict[str, float] = {}
    dehyd_min_e: dict[str, float] = {}

    for key, item in aimnet_cache.items():
        if not item.ok or not math.isfinite(item.energy_kcal):
            continue
        smi = item.canonical_smiles
        if key.endswith("|q=0|s=-1") or (item.charge == 0 and item.site_idx == -1 and not key.startswith("ref|")):
            neutral_items[smi] = item
        elif "|cl_bind|" in key:
            prev = cl_min_e.get(smi)
            if prev is None or item.energy_kcal < prev:
                cl_min_e[smi] = float(item.energy_kcal)
        elif "|dehyd|" in key:
            prev = dehyd_min_e.get(smi)
            if prev is None or item.energy_kcal < prev:
                dehyd_min_e[smi] = float(item.energy_kcal)
        elif item.charge == +1 and 0 <= item.site_idx < 1000:
            prev = protomer_min_e.get(smi)
            if prev is None or item.energy_kcal < prev:
                protomer_min_e[smi] = float(item.energy_kcal)

    profiles: dict[str, CandidateQM03Profile] = {}
    n_vmin_ok = 0
    n_cl_ok = 0
    n_dehyd_ok = 0

    for smi in unique_smiles:
        conf = conformer_map.get(smi)
        n_item = neutral_items.get(smi)

        v_min = float("nan")
        max_dent = 0
        n_multi = 0
        if conf is not None and conf.ok and n_item is not None and len(n_item.charges) == len(conf.coords):
            pockets = detect_chelation_pockets(smi, conf)
            v_min, max_dent, n_multi = compute_pocket_vmin_kcal(conf.coords, n_item.charges, pockets)
            if math.isfinite(v_min):
                n_vmin_ok += 1

        cl_bind = float("nan")
        if smi in cl_min_e and n_item is not None and math.isfinite(n_item.energy_kcal):
            cl_bind = float(cl_min_e[smi] - n_item.energy_kcal - e_cl)
            n_cl_ok += 1

        oh_sites = enumerate_dehydration_sites(smi, max_sites=6)
        has_oh = len(oh_sites) > 0
        dehyd_e = float("nan")
        if has_oh and smi in dehyd_min_e and smi in protomer_min_e and math.isfinite(e_h2o):
            dehyd_e = float(dehyd_min_e[smi] + e_h2o - protomer_min_e[smi])
            n_dehyd_ok += 1

        profiles[smi] = CandidateQM03Profile(
            canonical_smiles=smi,
            v_min_kcal=v_min,
            max_denticity=max_dent,
            n_multidentate_pockets=n_multi,
            cl_bind_kcal=cl_bind,
            dehyd_enthalpy_kcal=dehyd_e,
            has_oh_site=has_oh,
        )

    diag = {
        "n_unique_smiles": len(unique_smiles),
        "n_vmin_ok": n_vmin_ok,
        "n_cl_bind_ok": n_cl_ok,
        "n_dehyd_ok": n_dehyd_ok,
        "ref_h2o_kcal": round(e_h2o, 4) if math.isfinite(e_h2o) else None,
        "ref_cl_ok": cl_ref_ok,
        "ref_cl_kcal": round(e_cl, 4) if cl_ref_ok else None,
    }
    return profiles, diag


def compute_qm03_feature_matrix(
    shortlist_df: pd.DataFrame,
    spectra_by_mol: Mapping[tuple[str, str], list[dict[str, Any]]],
    profiles: Mapping[str, CandidateQM03Profile],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(raw_features [N, 7], qm_missing [N])` aligned to `shortlist_df`."""
    n = len(shortlist_df)
    n_feat = len(QM03_FEATURE_NAMES)
    raw = np.zeros((n, n_feat), dtype=np.float64)
    missing = np.ones(n, dtype=bool)

    for i, row in enumerate(shortlist_df.itertuples(index=False)):
        can = str(row.canonical_smiles)
        prof = profiles.get(can)
        if prof is None:
            continue
        spec_rows = spectra_by_mol.get((str(row.dataset), str(row.molecule_id)), [])
        if not spec_rows:
            continue
        feat, is_miss = score_spectrum_qm03_interaction(prof, spec_rows)
        raw[i] = feat
        missing[i] = is_miss

    return raw, missing


def mrr_at_25_per_molecule(
    scores: np.ndarray,
    is_answer: np.ndarray,
    group_ids: np.ndarray,
) -> dict[Any, float]:
    """Compute MRR@25 per `group_id`."""
    rr_by_mol: dict[Any, float] = {}
    _, inv = np.unique(group_ids, return_inverse=True)
    n_groups = int(inv.max()) + 1 if len(inv) > 0 else 0
    for g in range(n_groups):
        idx = np.flatnonzero(inv == g)
        gid = group_ids[idx[0]]
        order = np.argsort(-np.asarray(scores[idx], dtype=np.float64), kind="mergesort")
        ans_ranks = np.flatnonzero(is_answer[idx[order]])
        if len(ans_ranks) > 0 and ans_ranks[0] < 25:
            rr_by_mol[gid] = 1.0 / float(ans_ranks[0] + 1)
        else:
            rr_by_mol[gid] = 0.0
    return rr_by_mol


def paired_bootstrap_ci(
    delta_by_mol: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 20261204,
) -> dict[str, Any]:
    """Paired bootstrap mean + 95% CI + win/loss counts over molecules."""
    arr = np.asarray(delta_by_mol, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "better": 0, "worse": 0}
    mean = float(np.mean(arr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.mean(arr[idx], axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "n": int(n),
        "mean": mean,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "better": int(np.sum(arr > 1e-12)),
        "worse": int(np.sum(arr < -1e-12)),
    }


def run_nested_oof_qm03(
    x_centered: np.ndarray,
    base_scores: np.ndarray,
    is_answer: np.ndarray,
    group_ids: np.ndarray,
    folds: np.ndarray,
    *,
    l2_grid: tuple[float, ...] = (0.5, 2.0, 8.0, 32.0),
) -> tuple[np.ndarray, NonNegativeQMCombiner, list[dict[str, Any]]]:
    """Strict 5-fold `IK14`-nested OOF fit of `NonNegativeQMCombiner` (`coef >= 0`, `0%` shrinkage)."""
    oof_delta = np.zeros(len(base_scores), dtype=np.float64)
    uniq_folds = sorted({str(f) for f in folds if str(f) in {"0", "1", "2", "3", "4"}})
    fold_logs: list[dict[str, Any]] = []

    for val_fold in uniq_folds:
        val_mask = np.asarray([str(f) == val_fold for f in folds], dtype=bool)
        tr_mask = ~val_mask

        tr_folds = sorted({str(f) for f in folds[tr_mask] if str(f) in {"0", "1", "2", "3", "4"}})
        best_l2 = l2_grid[0]
        best_inner_mrr = -1.0

        for l2 in l2_grid:
            inner_delta = np.zeros(int(np.sum(tr_mask)), dtype=np.float64)
            tr_idx = np.flatnonzero(tr_mask)
            for inner_val in tr_folds:
                iv = np.asarray([str(folds[i]) == inner_val for i in tr_idx], dtype=bool)
                it = ~iv
                if not np.any(it) or not np.any(iv):
                    continue
                model_in = NonNegativeQMCombiner.fit(
                    x_centered[tr_idx[it]],
                    base_scores[tr_idx[it]],
                    is_answer[tr_idx[it]],
                    group_ids[tr_idx[it]],
                    feature_names=QM03_FEATURE_NAMES,
                    l2_reg=l2,
                )
                inner_delta[iv] = model_in.predict_delta(x_centered[tr_idx[iv]])
            rr = mrr_at_25_per_molecule(
                base_scores[tr_idx] + inner_delta,
                is_answer[tr_idx],
                group_ids[tr_idx],
            )
            mean_mrr = float(np.mean(list(rr.values()))) if rr else 0.0
            if mean_mrr > best_inner_mrr + 1e-12:
                best_inner_mrr = mean_mrr
                best_l2 = l2

        fold_model = NonNegativeQMCombiner.fit(
            x_centered[tr_mask],
            base_scores[tr_mask],
            is_answer[tr_mask],
            group_ids[tr_mask],
            feature_names=QM03_FEATURE_NAMES,
            l2_reg=best_l2,
        )
        oof_delta[val_mask] = fold_model.predict_delta(x_centered[val_mask])
        fold_logs.append(
            {
                "val_fold": val_fold,
                "best_l2": float(best_l2),
                "inner_mrr": round(best_inner_mrr, 6),
                "coef": {k: round(float(v), 6) for k, v in zip(QM03_FEATURE_NAMES, fold_model.coef)},
            }
        )

    median_l2 = float(np.median([fl["best_l2"] for fl in fold_logs])) if fold_logs else 2.0
    prod_model = NonNegativeQMCombiner.fit(
        x_centered,
        base_scores,
        is_answer,
        group_ids,
        feature_names=QM03_FEATURE_NAMES,
        l2_reg=median_l2,
    )
    return oof_delta, prod_model, fold_logs


def run_null_shuffle_control(
    oof_delta: np.ndarray,
    base_scores: np.ndarray,
    is_answer: np.ndarray,
    group_ids: np.ndarray,
    *,
    n_seeds: int = 5,
    base_seed: int = 20261204,
) -> dict[str, Any]:
    """5-seed within-formula shuffled-score null control (guard: mean lift `<= +0.0002`)."""
    base_rr = mrr_at_25_per_molecule(base_scores, is_answer, group_ids)
    keys = sorted(base_rr.keys())
    base_vec = np.array([base_rr[k] for k in keys], dtype=np.float64)

    _, inv = np.unique(group_ids, return_inverse=True)
    n_groups = int(inv.max()) + 1 if len(inv) > 0 else 0
    group_slices = [np.flatnonzero(inv == g) for g in range(n_groups)]

    lifts: list[float] = []
    for s in range(n_seeds):
        rng = np.random.default_rng(base_seed + s)
        shuf = oof_delta.copy()
        for idx in group_slices:
            shuf[idx] = shuf[rng.permutation(idx)]
        rr_s = mrr_at_25_per_molecule(base_scores + shuf, is_answer, group_ids)
        vec_s = np.array([rr_s[k] for k in keys], dtype=np.float64)
        lifts.append(float(np.mean(vec_s - base_vec)))

    return {
        "n_seeds": int(n_seeds),
        "seed_lifts": [round(x, 6) for x in lifts],
        "mean_lift": float(np.mean(lifts)),
        "max_lift": float(np.max(lifts)),
        "passed": bool(np.mean(lifts) <= 0.0002),
    }


def run_query_spectrum_permutation_test(
    shortlist_df: pd.DataFrame,
    spectra_by_mol: Mapping[tuple[str, str], list[dict[str, Any]]],
    profiles: Mapping[str, CandidateQM03Profile],
    base_scores: np.ndarray,
    is_answer: np.ndarray,
    group_ids: np.ndarray,
    folds: np.ndarray,
    *,
    n_seeds: int = 5,
    base_seed: int = 20261400,
) -> dict[str, Any]:
    """5-seed query-spectrum permutation test (`LCHO-07` static-prior guard).

    Permutes query spectra across molecules while keeping candidate QM-03 profiles fixed,
    re-computes `Spectrum x QM` features, refits 5-fold OOF `NonNegativeQMCombiner`, and
    verifies `0%` spectrum-blind static prior leakage (`mean_lift <= +0.0005`).
    """
    base_rr = mrr_at_25_per_molecule(base_scores, is_answer, group_ids)
    keys = sorted(base_rr.keys())
    base_vec = np.array([base_rr[k] for k in keys], dtype=np.float64)

    mol_keys = sorted(
        {
            (str(r.dataset), str(r.molecule_id))
            for r in shortlist_df[["dataset", "molecule_id"]].drop_duplicates().itertuples(index=False)
        }
    )

    lifts: list[float] = []
    for s in range(n_seeds):
        rng = np.random.default_rng(base_seed + s)
        perm_idx = rng.permutation(len(mol_keys))
        perm_spectra = {
            mol_keys[i]: spectra_by_mol.get(mol_keys[int(perm_idx[i])], [])
            for i in range(len(mol_keys))
        }
        raw_p, miss_p = compute_qm03_feature_matrix(shortlist_df, perm_spectra, profiles)
        xc_p = center_shortlist_features(raw_p, miss_p, group_ids)
        oof_p, _, _ = run_nested_oof_qm03(xc_p, base_scores, is_answer, group_ids, folds)
        rr_p = mrr_at_25_per_molecule(base_scores + oof_p, is_answer, group_ids)
        vec_p = np.array([rr_p[k] for k in keys], dtype=np.float64)
        lifts.append(float(np.mean(vec_p - base_vec)))

    return {
        "n_seeds": int(n_seeds),
        "seed_lifts": [round(x, 6) for x in lifts],
        "mean_lift": float(np.mean(lifts)),
        "max_lift": float(np.max(lifts)),
        "passed": bool(np.mean(lifts) <= 0.0005),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="QM-03 strict 5-fold nested OOF evaluation on dev04")
    ap.add_argument("--aimnet-cache", type=Path, required=True, help="QM-03 AIMNet2 cache parquet")
    ap.add_argument("--neutral-cache", type=Path, required=True, help="QM-03 neutral conformers parquet")
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--cube-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--run-judge", action="store_true", help="Invoke official judge.py cube")
    args = ap.parse_args()

    t0 = time.perf_counter()
    cube_dir = DC.resolve_cube_dir(args.cube_dir)
    _manifest, molecules, base, channels = DC.load_cube(cube_dir)

    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    nolib_by_ds: dict[str, np.ndarray] = {}

    def _capture(ds: str, ctx: dict[str, Any]):
        tot, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
        if str(ctx["mode"]) == "nolib":
            nolib_by_ds[str(ds)] = tot.copy()
        return tot, lib_v, cut_v

    judge._evaluate_arrangement_on_cube(
        molecules,
        base,
        channels,
        spec,
        tier="dev04",
        modes=("nolib",),
        hook=_capture,
        cube_dir=cube_dir,
    )

    nolib_full = np.zeros(len(base), dtype=np.float64)
    for ds, arr in nolib_by_ds.items():
        mask = base["dataset"].astype(str).to_numpy() == ds
        nolib_full[mask] = arr

    mol_adducts = load_routed_adducts_by_molecule(molecules, datasets=DC.DEV_DATASETS)
    uniq_smiles, shortlist_df, scope_stats = extract_routed_dev04_shortlist(
        molecules, base, nolib_full, mol_adducts, top_k=args.top_k
    )

    key_cols = ["dataset", "molecule_id", "key", "orig_row"]
    base_aux = base[key_cols + ["is_answer"]].copy()
    base_aux["base_nolib"] = nolib_full
    base_aux["_base_idx"] = np.arange(len(base), dtype=np.int64)
    shortlist_df = shortlist_df.merge(base_aux, on=key_cols, how="left")
    mol_fold_map = dict(
        zip(
            zip(molecules["dataset"].astype(str), molecules["molecule_id"].astype(str)),
            molecules["fold"].astype(str),
        )
    )
    shortlist_df["fold"] = [
        mol_fold_map[(str(d), str(m))]
        for d, m in zip(shortlist_df["dataset"], shortlist_df["molecule_id"])
    ]
    shortlist_df["group_id"] = (
        shortlist_df["dataset"].astype(str) + "::" + shortlist_df["molecule_id"].astype(str)
    )

    # Merge read-only shared caches with QM-03 caches
    conformer_map: dict[str, ConformerResult] = {}
    if SHARED_NEUTRAL_CACHE.is_file():
        conformer_map.update(load_conformer_cache(SHARED_NEUTRAL_CACHE))
    conformer_map.update(load_conformer_cache(args.neutral_cache))

    aimnet_cache: dict[str, QMOutputItem] = {}
    if SHARED_AIMNET_CACHE.is_file():
        aimnet_cache.update(load_aimnet_cache(SHARED_AIMNET_CACHE))
    aimnet_cache.update(load_aimnet_cache(args.aimnet_cache))

    profiles, prof_diag = build_qm03_profiles_from_caches(uniq_smiles, conformer_map, aimnet_cache)
    spectra_by_mol = load_dev_spectra_by_molecule(DC.DEV_DATASETS)

    raw_x, qm_missing = compute_qm03_feature_matrix(shortlist_df, spectra_by_mol, profiles)
    gids = shortlist_df["group_id"].to_numpy()
    x_centered = center_shortlist_features(raw_x, qm_missing, gids)

    base_s = shortlist_df["base_nolib"].to_numpy(dtype=np.float64)
    is_ans = shortlist_df["is_answer"].to_numpy(dtype=bool)
    folds = shortlist_df["fold"].to_numpy()

    oof_delta_short, prod_model, fold_logs = run_nested_oof_qm03(
        x_centered, base_s, is_ans, gids, folds
    )

    # Pure-NumPy JSON export + exact round-trip parity
    model_json = args.out_dir / "qm03_combiner.json"
    prod_model.save_json(model_json)
    reloaded = NonNegativeQMCombiner.load_json(model_json)
    parity_diff = float(np.max(np.abs(prod_model.predict_delta(x_centered) - reloaded.predict_delta(x_centered))))
    if parity_diff > 1e-12:
        raise RuntimeError(f"Pure-NumPy JSON parity failed: max_abs_diff={parity_diff}")

    null_ctrl = run_null_shuffle_control(oof_delta_short, base_s, is_ans, gids, n_seeds=5)
    perm_ctrl = run_query_spectrum_permutation_test(
        shortlist_df, spectra_by_mol, profiles, base_s, is_ans, gids, folds, n_seeds=5
    )

    # Write aligned 396,292-row oof_scores.parquet
    full_delta = np.zeros(len(base), dtype=np.float64)
    full_delta[shortlist_df["_base_idx"].to_numpy(dtype=np.int64)] = oof_delta_short
    oof_df = base[key_cols].copy()
    oof_df["oof_delta"] = full_delta
    oof_parquet = args.out_dir / "oof_scores.parquet"
    pq.write_table(pa.Table.from_pandas(oof_df, preserve_index=False), oof_parquet, compression="zstd")

    # Paired bootstrap metrics: overall routed slice, per dataset, per adduct
    base_rr = mrr_at_25_per_molecule(base_s, is_ans, gids)
    qm_rr = mrr_at_25_per_molecule(base_s + oof_delta_short, is_ans, gids)
    mol_order = sorted(base_rr.keys())
    all_delta = np.array([qm_rr[k] - base_rr[k] for k in mol_order], dtype=np.float64)

    by_dataset: dict[str, Any] = {}
    for ds in DC.DEV_DATASETS:
        ds_keys = [k for k in mol_order if str(k).startswith(f"{ds}::")]
        by_dataset[ds] = paired_bootstrap_ci(
            np.array([qm_rr[k] - base_rr[k] for k in ds_keys], dtype=np.float64)
        )
    np_keys = [
        k
        for k in mol_order
        if str(k).startswith(
            ("enveda_natural_products::", "timsbench_plant_standards::", "public_natural_products::")
        )
    ]
    by_dataset["np_0_4"] = paired_bootstrap_ci(
        np.array([qm_rr[k] - base_rr[k] for k in np_keys], dtype=np.float64)
    )

    by_adduct: dict[str, Any] = {}
    for add in sorted(QM03_ROUTED_ADDUCTS):
        add_keys = [
            k
            for k in mol_order
            if add in mol_adducts.get(tuple(str(k).split("::", 1)), set())
        ]
        by_adduct[add] = paired_bootstrap_ci(
            np.array([qm_rr[k] - base_rr[k] for k in add_keys], dtype=np.float64)
        )

    overall_ci = paired_bootstrap_ci(all_delta)
    gate_passed = bool(
        overall_ci["mean"] >= 0.008
        and by_dataset["enveda_natural_products"]["mean"] >= 0.0
        and by_dataset["timsbench_plant_standards"]["mean"] >= 0.0
        and by_dataset["np_0_4"]["mean"] >= 0.0
        and null_ctrl["passed"]
        and perm_ctrl["passed"]
    )

    report = {
        "scope": "qm03_routed_dev04",
        "top_k": int(args.top_k),
        "scope_stats": scope_stats,
        "profile_diagnostics": prof_diag,
        "qm_coverage_frac": float(np.mean(~qm_missing)),
        "prod_coef": {k: round(float(v), 6) for k, v in zip(QM03_FEATURE_NAMES, prod_model.coef)},
        "json_parity_max_abs_diff": parity_diff,
        "fold_logs": fold_logs,
        "null_shuffle_control": null_ctrl,
        "query_spectrum_permutation_test": perm_ctrl,
        "routed_overall_nolib": overall_ci,
        "routed_by_dataset_nolib": by_dataset,
        "routed_by_adduct_nolib": by_adduct,
        "kill_keep_gate_passed": gate_passed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    report_path = args.out_dir / "qm03_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))

    if args.run_judge:
        judge_json = args.out_dir / "judge_cube_dev04.json"
        cmd = [
            sys.executable,
            "-I",
            str(ROOT / "pipeline" / "evaluation" / "judge.py"),
            "cube",
            "--tier",
            "dev04",
            "--baseline",
            "wave_d_s4_t1a",
            "--hook",
            "pipeline.results.qm03_adduct_chelation.cube_hook:apply_qm03_oof",
            "--out-json",
            str(judge_json),
        ]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
