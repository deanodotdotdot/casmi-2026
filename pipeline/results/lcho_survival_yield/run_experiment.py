"""LCHO-01 end-to-end experiment runner (0-CU local CPU, zero CASMI reads).

Steps:
  1. Build leak-free training/validation tables from `combined.parquet`, `metasci_clean.parquet`,
     and `iimn_propagated_pack.parquet`, strictly excluding `collect_banned_keys()` (15,330 keys)
     with both table `inchikey14` and RDKit-computed `IK14` verification.
  2. Compare 3 kinetic training pools (Pool A: timsTOF CHO-only; Pool B: timsTOF all-element;
     Pool C: timsTOF all-element + QTOF/Orbitrap CHO with instrument indicators) on held-out
     leak-free timsTOF CHO validation (and QTOF/Orbitrap CHO validation).
  3. Refit the winning kinetic ensemble on 100% of its leak-free pool, export to pure-NumPy JSON
     (`kinetic_sy_model.json`), and verify sklearn parity (< 1e-12).
  4. Score dev04 light-CHO shortlisted candidates (<= 350 Da, pure CHO, group size >= 2) using
     intact precursor Survival Yield + multi-CE breakdown slopes from stage-cleaned query spectra.
  5. Fit non-negative weights (w_sy, w_slope >= 0) strictly via 5-fold nested OOF CLL on `np_0_4`
     with 0.0% prior shrinkage on top of `wave_d_s4_t1a_v2_t1c`.
  6. Save aligned 396,292-row zstd `oof_scores.parquet`, run 10,000-rep paired bootstrap vs
     `wave_d_s4_t1a_v2_t1c`, 5-seed within-formula null control, and secondary `> 350 Da` check.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import spearmanr

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.formula.rules import mass_of, unpack_keys
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
from pipeline.isomer_rank import lcho_survival_yield as LSY
from pipeline.isomer_rank import score as rank_score
from pipeline.paths import INPUTS
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c
from pipeline.threading_guard import mp_worker_initializer

OUT_DIR = Path(__file__).resolve().parent


def _rdkit_ik14_chunk(smiles_list: list[str]) -> list[str]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.inchi import MolToInchiKey

    RDLogger.DisableLog("rdApp.*")
    out: list[str] = []
    for s in smiles_list:
        if not isinstance(s, str) or not s.strip():
            out.append("")
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            out.append("")
            continue
        try:
            ik = MolToInchiKey(m)
            out.append(ik[:14] if ik else "")
        except Exception:
            out.append("")
    return out


def compute_rdkit_ik14_map(smiles_list: list[str], n_workers: int = 7) -> dict[str, str]:
    uniq = sorted({str(s) for s in smiles_list if isinstance(s, str) and s.strip()})
    if not uniq:
        return {}
    if n_workers <= 1 or len(uniq) < 256:
        return dict(zip(uniq, _rdkit_ik14_chunk(uniq)))
    chunk_size = max(128, (len(uniq) + n_workers * 4 - 1) // (n_workers * 4))
    chunks = [uniq[i : i + chunk_size] for i in range(0, len(uniq), chunk_size)]
    out: dict[str, str] = {}
    with ProcessPoolExecutor(max_workers=n_workers, initializer=mp_worker_initializer) as ex:
        for ch, res in zip(chunks, ex.map(_rdkit_ik14_chunk, chunks)):
            for s, ik in zip(ch, res):
                out[s] = ik
    return out


def load_kinetic_training_data(
    banned_keys: set[str],
    *,
    e180_cap: int = 60000,
    qtof_cho_cap: int = 35000,
    orbi_cho_cap: int = 35000,
    seed: int = 42,
    n_workers: int = 7,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, Any]]:
    """Load leak-free timsTOF (+ QTOF/Orbitrap CHO) spectra with verified SY and RDKit IK14."""
    rng = np.random.default_rng(seed)
    t0 = time.time()

    cols = [
        "ingest_lib",
        "normalized_smiles",
        "inchikey14",
        "molecular_formula",
        "instrument_type",
        "instrument_class",
        "adduct",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "collision_energy_ev",
    ]
    comb = pd.read_parquet(INPUTS / "clean" / "combined.parquet", columns=cols)
    comb = comb.loc[~comb["inchikey14"].astype(str).isin(banned_keys)].copy()
    comb["elem"] = comb["molecular_formula"].map(DC.element_class_of)

    # 1. timsTOF rows from combined.parquet
    is_e180 = comb["ingest_lib"] == "enveda-180"
    is_tims_other = (~is_e180) & (
        ((comb["ingest_lib"] == "gnps") & (comb["instrument_type"] == "ToF"))
        | (comb["instrument_class"] == "timsTOF")
    )
    df_tims_other = comb.loc[is_tims_other].copy()
    df_tims_other["pool_src"] = "timstof_other"

    df_e180 = comb.loc[is_e180].copy()
    if len(df_e180) > e180_cap:
        idx = rng.choice(len(df_e180), size=e180_cap, replace=False)
        df_e180 = df_e180.iloc[np.sort(idx)].copy()
    df_e180["pool_src"] = "enveda180"

    # 2. QTOF & Orbitrap CHO rows from combined.parquet
    df_qtof_cho = comb.loc[(comb["instrument_class"] == "QTOF") & (comb["elem"] == "CHO")].copy()
    if len(df_qtof_cho) > qtof_cho_cap:
        idx = rng.choice(len(df_qtof_cho), size=qtof_cho_cap, replace=False)
        df_qtof_cho = df_qtof_cho.iloc[np.sort(idx)].copy()
    df_qtof_cho["pool_src"] = "qtof_cho"

    df_orbi_cho = comb.loc[(comb["instrument_class"] == "Orbitrap") & (comb["elem"] == "CHO")].copy()
    if len(df_orbi_cho) > orbi_cho_cap:
        idx = rng.choice(len(df_orbi_cho), size=orbi_cho_cap, replace=False)
        df_orbi_cho = df_orbi_cho.iloc[np.sort(idx)].copy()
    df_orbi_cho["pool_src"] = "orbitrap_cho"

    del comb

    # 3. metasci_clean.parquet (timsTOF)
    meta_p = INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet"
    df_meta = pd.read_parquet(meta_p, columns=cols)
    df_meta = df_meta.loc[~df_meta["inchikey14"].astype(str).isin(banned_keys)].copy()
    df_meta["elem"] = df_meta["molecular_formula"].map(DC.element_class_of)
    df_meta["pool_src"] = "metasci_timstof"

    # 4. iimn_propagated_pack.parquet (timsTOF)
    iimn_p = INPUTS / "w12_timsbench_iimn" / "iimn_propagated_pack.parquet"
    df_iimn_raw = pd.read_parquet(iimn_p)
    df_iimn = pd.DataFrame({
        "ingest_lib": df_iimn_raw["source"].astype(str),
        "normalized_smiles": df_iimn_raw["smiles"].astype(str),
        "inchikey14": df_iimn_raw["inchikey14"].astype(str),
        "molecular_formula": df_iimn_raw["formula"].astype(str),
        "instrument_type": "timsTOF",
        "instrument_class": "timsTOF",
        "adduct": df_iimn_raw["adduct"].astype(str),
        "precursor_mz": df_iimn_raw["precursor_mz"].astype(np.float64),
        "ms2_mzs": df_iimn_raw["mz"],
        "ms2_normalized_intensities": df_iimn_raw["inten"],
        "collision_energy_ev": df_iimn_raw["ce_ev"],
    })
    df_iimn = df_iimn.loc[~df_iimn["inchikey14"].astype(str).isin(banned_keys)].copy()
    df_iimn["elem"] = df_iimn["molecular_formula"].map(DC.element_class_of)
    df_iimn["pool_src"] = "iimn_timstof"

    df = pd.concat([df_tims_other, df_e180, df_qtof_cho, df_orbi_cho, df_meta, df_iimn], ignore_index=True)

    # Double-check RDKit IK14 against banned_keys
    uniq_smiles = df["normalized_smiles"].astype(str).unique().tolist()
    ik14_map = compute_rdkit_ik14_map(uniq_smiles, n_workers=n_workers)
    rdkit_ik = df["normalized_smiles"].astype(str).map(ik14_map)
    rdkit_banned = rdkit_ik.isin(banned_keys)
    n_rdkit_removed = int(rdkit_banned.sum())
    df = df.loc[(~rdkit_banned) & (rdkit_ik != "")].copy()
    df["rdkit_ik14"] = rdkit_ik.loc[df.index]

    # Compute SY(s)
    sy_vals = np.array(
        [
            LSY.compute_survival_yield(mz, inten, pmz)
            for mz, inten, pmz in zip(
                df["ms2_mzs"], df["ms2_normalized_intensities"], df["precursor_mz"]
            )
        ],
        dtype=np.float64,
    )
    df["sy_obs"] = sy_vals
    df = df.loc[np.isfinite(df["sy_obs"])].reset_index(drop=True)
    # Drop heavy list columns now that SY is computed
    df = df.drop(columns=["ms2_mzs", "ms2_normalized_intensities"])

    # Extract 29 stereo-stripped structure features for all unique SMILES
    struct_map = LSY.extract_structure_features_batch(
        df["normalized_smiles"].astype(str).tolist(), n_workers=n_workers
    )
    valid_sm = df["normalized_smiles"].astype(str).map(
        lambda s: s in struct_map and bool(np.all(np.isfinite(struct_map[s])))
    )
    df = df.loc[valid_sm].reset_index(drop=True)

    stats = {
        "n_rows_total": int(len(df)),
        "n_unique_smiles": int(df["normalized_smiles"].nunique()),
        "n_unique_ik14": int(df["rdkit_ik14"].nunique()),
        "n_rdkit_banned_removed": n_rdkit_removed,
        "by_pool_src": df["pool_src"].value_counts().to_dict(),
        "load_sec": round(time.time() - t0, 2),
    }
    return df, struct_map, stats


def build_feature_matrix(
    df: pd.DataFrame,
    struct_map: dict[str, np.ndarray],
    *,
    include_instrument: bool,
) -> np.ndarray:
    s_mat = np.vstack([struct_map[str(s)] for s in df["normalized_smiles"]])
    c_mat = np.vstack([
        LSY.encode_spectrum_condition(
            ad, ce, instrument=inst, include_instrument=include_instrument
        )
        for ad, ce, inst in zip(df["adduct"], df["collision_energy_ev"], df["instrument_class"])
    ])
    return np.hstack([s_mat, c_mat])


def eval_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if len(y_t) < 2:
        return {"n": int(len(y_t)), "r2": float("nan"), "mae": float("nan"), "spearman": float("nan")}
    mae = float(np.mean(np.abs(y_t - y_p)))
    ss_res = float(np.sum((y_t - y_p) ** 2))
    ss_tot = float(np.sum((y_t - float(np.mean(y_t))) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    rho = float(spearmanr(y_t, y_p).statistic) if float(np.std(y_p)) > 1e-12 else 0.0
    return {"n": int(len(y_t)), "r2": round(r2, 5), "mae": round(mae, 5), "spearman": round(rho, 5)}


def compare_kinetic_pools(
    df: pd.DataFrame,
    struct_map: dict[str, np.ndarray],
    *,
    seed: int = 42,
) -> tuple[str, LSY.KineticSYEnsemble, dict[str, Any]]:
    """Compare Pool A (timsTOF CHO-only), Pool B (timsTOF all-elem), Pool C (+QTOF/Orbi CHO)."""
    rng = np.random.default_rng(seed)

    is_tims = df["instrument_class"] == "timsTOF"
    is_cho = df["elem"] == "CHO"

    # Hold out 20% of unique timsTOF CHO IK14s for leak-free timsTOF CHO validation
    tims_cho_iks = np.array(sorted(df.loc[is_tims & is_cho, "rdkit_ik14"].unique()))
    rng.shuffle(tims_cho_iks)
    n_val_t = max(1, int(round(0.20 * len(tims_cho_iks))))
    val_tims_iks = set(tims_cho_iks[:n_val_t].tolist())

    # Hold out 20% of unique QTOF/Orbitrap CHO IK14s (disjoint from timsTOF val)
    other_cho_iks = np.array(sorted(set(df.loc[(~is_tims) & is_cho, "rdkit_ik14"].unique()) - val_tims_iks))
    rng.shuffle(other_cho_iks)
    n_val_o = max(1, int(round(0.20 * len(other_cho_iks))))
    val_other_iks = set(other_cho_iks[:n_val_o].tolist())

    all_val_iks = val_tims_iks | val_other_iks
    df_val_tims = df.loc[is_tims & is_cho & df["rdkit_ik14"].isin(val_tims_iks)].reset_index(drop=True)
    df_val_other = df.loc[(~is_tims) & is_cho & df["rdkit_ik14"].isin(val_other_iks)].reset_index(drop=True)
    df_tr_all = df.loc[~df["rdkit_ik14"].isin(all_val_iks)].reset_index(drop=True)

    results: dict[str, Any] = {
        "n_val_timstof_cho_rows": int(len(df_val_tims)),
        "n_val_timstof_cho_ik14": int(len(val_tims_iks)),
        "n_val_qtof_orbi_cho_rows": int(len(df_val_other)),
        "n_val_qtof_orbi_cho_ik14": int(len(val_other_iks)),
        "pools": {},
    }

    configs = [
        ("pool_a_timstof_cho_only", False),
        ("pool_b_timstof_all_elem", False),
        ("pool_c_timstof_plus_multi_inst_cho", True),
    ]

    for name, inc_inst in configs:
        if name == "pool_a_timstof_cho_only":
            sub = df_tr_all.loc[(df_tr_all["instrument_class"] == "timsTOF") & (df_tr_all["elem"] == "CHO")].copy()
            sw = np.ones(len(sub), dtype=np.float64)
            model = LSY.KineticSYEnsemble(
                include_instrument=inc_inst,
                ridge_alpha=50.0,
                hgbr_max_iter=120,
                hgbr_max_depth=3,
                hgbr_max_leaf_nodes=8,
                hgbr_min_samples_leaf=15,
                hgbr_l2=5.0,
                random_state=seed,
            )
        elif name == "pool_b_timstof_all_elem":
            sub = df_tr_all.loc[df_tr_all["instrument_class"] == "timsTOF"].copy()
            sw = np.where(sub["elem"] == "CHO", 15.0, 1.0).astype(np.float64)
            model = LSY.KineticSYEnsemble(include_instrument=inc_inst, random_state=seed)
        else:
            sub = df_tr_all.copy()
            sw = np.where(
                (sub["instrument_class"] == "timsTOF") & (sub["elem"] == "CHO"),
                15.0,
                np.where(sub["elem"] == "CHO", 2.0, 1.0),
            ).astype(np.float64)
            model = LSY.KineticSYEnsemble(include_instrument=inc_inst, random_state=seed)

        X_tr = build_feature_matrix(sub, struct_map, include_instrument=inc_inst)
        y_tr = sub["sy_obs"].to_numpy(dtype=np.float64)
        model.fit(X_tr, y_tr, sample_weight=sw)

        X_vt = build_feature_matrix(df_val_tims, struct_map, include_instrument=inc_inst)
        X_vo = build_feature_matrix(df_val_other, struct_map, include_instrument=inc_inst)
        m_tims = eval_regression_metrics(df_val_tims["sy_obs"].to_numpy(), model.predict(X_vt))
        m_other = eval_regression_metrics(df_val_other["sy_obs"].to_numpy(), model.predict(X_vo))
        results["pools"][name] = {
            "n_train_rows": int(len(sub)),
            "include_instrument": inc_inst,
            "val_timstof_cho": m_tims,
            "val_qtof_orbi_cho": m_other,
        }
        print(
            f"[kinetic] {name}: train={len(sub)} | "
            f"val_timsTOF_CHO R2={m_tims['r2']:.4f} MAE={m_tims['mae']:.4f} rho={m_tims['spearman']:.4f} | "
            f"val_QTOF/Orbi_CHO R2={m_other['r2']:.4f} MAE={m_other['mae']:.4f} rho={m_other['spearman']:.4f}"
        )

    # Select best pool by average validation R2 across timsTOF CHO and QTOF/Orbitrap CHO
    # (tie-breaking on timsTOF CHO R2)
    def _pool_score(pname: str) -> tuple[float, float]:
        p = results["pools"][pname]
        r2_t = float(p["val_timstof_cho"]["r2"])
        r2_o = float(p["val_qtof_orbi_cho"]["r2"])
        return (0.5 * r2_t + 0.5 * r2_o, r2_t)

    best_name = max([c[0] for c in configs], key=_pool_score)
    results["selected_pool"] = best_name
    best_inc_inst = dict(configs)[best_name]

    # Refit winning pool on 100% of leak-free data (still zero banned keys!)
    if best_name == "pool_a_timstof_cho_only":
        full_sub = df.loc[(df["instrument_class"] == "timsTOF") & (df["elem"] == "CHO")].copy()
        full_sw = np.ones(len(full_sub), dtype=np.float64)
        final_model = LSY.KineticSYEnsemble(
            include_instrument=False,
            ridge_alpha=50.0,
            hgbr_max_iter=120,
            hgbr_max_depth=3,
            hgbr_max_leaf_nodes=8,
            hgbr_min_samples_leaf=15,
            hgbr_l2=5.0,
            random_state=seed,
        )
    elif best_name == "pool_b_timstof_all_elem":
        full_sub = df.loc[df["instrument_class"] == "timsTOF"].copy()
        full_sw = np.where(full_sub["elem"] == "CHO", 15.0, 1.0).astype(np.float64)
        final_model = LSY.KineticSYEnsemble(include_instrument=False, random_state=seed)
    else:
        full_sub = df.copy()
        full_sw = np.where(
            (full_sub["instrument_class"] == "timsTOF") & (full_sub["elem"] == "CHO"),
            15.0,
            np.where(full_sub["elem"] == "CHO", 2.0, 1.0),
        ).astype(np.float64)
        final_model = LSY.KineticSYEnsemble(include_instrument=True, random_state=seed)

    X_full = build_feature_matrix(full_sub, struct_map, include_instrument=best_inc_inst)
    y_full = full_sub["sy_obs"].to_numpy(dtype=np.float64)
    final_model.fit(X_full, y_full, sample_weight=full_sw)

    # Verify sklearn vs pure-NumPy JSON parity on 500 rows
    X_par = X_full[: min(500, len(X_full))]
    p_sk = final_model.predict(X_par)
    sha = final_model.save_json(
        OUT_DIR / "kinetic_sy_model.json",
        metadata={"selected_pool": best_name, "n_train_rows": int(len(full_sub))},
    )
    loaded = LSY.KineticSYEnsemble.load_json(OUT_DIR / "kinetic_sy_model.json")
    p_np = loaded.predict(X_par)
    max_diff = float(np.max(np.abs(p_sk - p_np)))
    if max_diff >= 1e-12:
        raise RuntimeError(f"Pure-NumPy JSON parity failed: max_abs_diff={max_diff}")
    results["final_model"] = {
        "path": str(OUT_DIR / "kinetic_sy_model.json"),
        "sha256": sha,
        "bytes": int((OUT_DIR / "kinetic_sy_model.json").stat().st_size),
        "n_train_rows": int(len(full_sub)),
        "parity_max_abs_diff": max_diff,
    }
    print(f"[kinetic] Selected {best_name} | refit n={len(full_sub)} | JSON parity max_abs_diff={max_diff:.3e}")
    return best_name, loaded, results


def load_dev04_query_spectra() -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Load stage-cleaned query spectra for all 4 dev04 datasets (strictly zero CASMI)."""
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds in DC.DEV_DATASETS:
        DC.assert_no_casmi([ds])
        p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        df = pd.read_parquet(p)
        for row in df.itertuples(index=False):
            sy = LSY.compute_survival_yield(
                row.ms2_mzs, row.ms2_normalized_intensities, float(row.precursor_mz)
            )
            key = (ds, str(row.molecule_id))
            out.setdefault(key, []).append({
                "sy_obs": sy,
                "adduct": str(row.adduct),
                "collision_energy_ev": row.collision_energy_ev,
                "instrument_type": str(row.instrument_type),
            })
    return out


def compute_dev04_raw_scores(
    model: LSY.KineticSYEnsemble,
    base: pd.DataFrame,
    query_spectra: dict[tuple[str, str], list[dict[str, Any]]],
    *,
    max_neutral_mass: float = 350.0,
    min_neutral_mass: float = 0.0,
    n_workers: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute centered `(s_sy_centered, s_slope_centered, active_mask)` aligned to `base`."""
    n = len(base)
    sl = base["in_shortlist"].to_numpy(dtype=bool)
    fk = base["formula_key"].to_numpy(dtype=np.uint64)
    elig = sl & LSY.light_cho_formula_mask(
        fk, max_neutral_mass=max_neutral_mass, min_neutral_mass=min_neutral_mass
    )
    elig_idx = np.flatnonzero(elig)
    raw_sy = np.zeros(n, dtype=np.float64)
    raw_slope = np.zeros(n, dtype=np.float64)

    if len(elig_idx) == 0:
        return raw_sy, raw_slope, np.zeros(n, dtype=bool)

    uniq_sm = base["smiles"].iloc[elig_idx].astype(str).unique().tolist()
    struct_map = LSY.extract_structure_features_batch(uniq_sm, n_workers=n_workers)
    nan_vec = np.full(len(LSY.STRUCT_FEATURES), np.nan, dtype=np.float64)

    # Group eligible indices by (dataset, molecule_id)
    ds_arr = base["dataset"].astype(str).to_numpy()
    mid_arr = base["molecule_id"].astype(str).to_numpy()
    sm_arr = base["smiles"].astype(str).to_numpy()

    by_mol: dict[tuple[str, str], list[int]] = {}
    for idx in elig_idx:
        by_mol.setdefault((ds_arr[idx], mid_arr[idx]), []).append(int(idx))

    for mkey, idxs in by_mol.items():
        specs = query_spectra.get(mkey, [])
        if not specs:
            continue
        arr = np.asarray(idxs, dtype=np.int64)
        feats = np.vstack([struct_map.get(sm_arr[i], nan_vec) for i in arr])
        s_sy, s_sl = LSY.score_candidates_for_molecule(model, feats, specs)
        raw_sy[arr] = s_sy
        raw_slope[arr] = s_sl

    # Center strictly within (dataset, molecule_id, formula_key)
    m_composite = np.array([f"{d}::{m}" for d, m in zip(ds_arr, mid_arr)], dtype=object)
    sy_c, active_sy = LSY.center_within_formula_groups(
        raw_sy, m_composite, fk, sl, max_neutral_mass=max_neutral_mass, min_neutral_mass=min_neutral_mass
    )
    sl_c, active_sl = LSY.center_within_formula_groups(
        raw_slope, m_composite, fk, sl, max_neutral_mass=max_neutral_mass, min_neutral_mass=min_neutral_mass
    )
    active = active_sy | active_sl
    return sy_c, sl_c, active


def extract_base_stacked_scores(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    channels: dict[str, pd.DataFrame],
    cube_dir: Path,
) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray | None, float | np.ndarray]]]:
    """Extract frozen `wave_d_s4_t1a_v2_t1c` `(tot, lib_v, cut_v)` per `(dataset, mode)`."""
    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    out: dict[str, dict[str, tuple[np.ndarray, np.ndarray | None, float | np.ndarray]]] = {}

    def _capture_hook(ds: str, ctx: dict[str, Any]):
        tot, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
        mode = str(ctx["mode"])
        out.setdefault(ds, {})[mode] = (
            tot.copy(),
            None if lib_v is None else lib_v.copy(),
            cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v,
        )
        return tot, lib_v, cut_v

    judge._evaluate_arrangement_on_cube(
        molecules,
        base,
        channels,
        spec,
        tier="dev04",
        modes=("noref", "twins", "nolib"),
        hook=_capture_hook,
        cube_dir=cube_dir,
    )
    return out


def compute_mrr_table(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    base_scores: dict[str, dict[str, tuple[np.ndarray, np.ndarray | None, float | np.ndarray]]],
    delta_full: np.ndarray,
    *,
    modes: tuple[str, ...] = ("noref", "twins", "nolib"),
) -> pd.DataFrame:
    """Compute per-molecule RR@25 for `base_scores + delta_full` across all dev04 datasets."""
    ds_col = base["dataset"].astype(str).to_numpy()
    res: dict[str, dict[tuple[str, str], float]] = {m: {} for m in modes}

    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        if len(ds_idx) == 0:
            continue
        sub = base.iloc[ds_idx]
        mols_arr, mol_idx = np.unique(sub["molecule_id"].astype(str).to_numpy(), return_inverse=True)
        n_mol = len(mols_arr)
        frank = sub["formula_rank"].to_numpy(np.int64)
        is_ans = sub["is_answer"].to_numpy(bool)
        d_sub = delta_full[ds_idx]

        for mode in modes:
            tot_b, lib_v, cut_v = base_scores[ds][mode]
            tot_m = tot_b + d_sub
            perm, _ = rank_score.order(mol_idx, np.nan_to_num(tot_m, nan=-1e9), frank, lib_v, cut_v)
            pm_arr = mol_idx[perm]
            starts = np.searchsorted(pm_arr, np.arange(n_mol))
            ends = np.r_[starts[1:], len(perm)]
            for mi in range(n_mol):
                a, b = int(starts[mi]), int(ends[mi])
                ans_pos = np.flatnonzero(is_ans[perm[a:b]])
                if len(ans_pos) > 0 and int(ans_pos[0]) < 25:
                    rr = 1.0 / float(int(ans_pos[0]) + 1)
                else:
                    rr = 0.0
                res[mode][(ds, str(mols_arr[mi]))] = rr

    df = molecules.copy()
    keys = list(zip(df["dataset"].astype(str), df["molecule_id"].astype(str)))
    for m in modes:
        df[f"rr_{m}"] = [res[m].get(k, 0.0) for k in keys]
    return df


def paired_bootstrap_slices(
    base_df: pd.DataFrame,
    cand_df: pd.DataFrame,
    *,
    modes: tuple[str, ...] = ("noref", "twins", "nolib"),
    n_boot: int = 10000,
    seed: int = 20261204,
) -> dict[str, dict[str, dict[str, Any]]]:
    """10,000-rep paired bootstrap diffs across all required light-CHO & guard slices."""
    rng = np.random.default_rng(seed)
    dev = base_df["is_dev04"].to_numpy(bool)
    ds = base_df["dataset"].astype(str).to_numpy()
    elem = DC.molecule_element_classes(base_df)
    light = base_df["is_light_le348"].to_numpy(bool)
    pub = base_df["pubchem_only"].to_numpy(bool)
    is_np = np.isin(ds, list(DC.NP_DATASETS))

    slices = {
        "np_cho_light_le348": dev & is_np & (elem == "CHO") & light,
        "np_cho": dev & is_np & (elem == "CHO"),
        "np_cho_heavy_gt348": dev & is_np & (elem == "CHO") & (~light),
        "np_0_4": dev & is_np,
        "enveda_0_4": dev & (ds == "enveda_natural_products"),
        "enveda_light_le348": dev & (ds == "enveda_natural_products") & light,
        "enveda_cho": dev & (ds == "enveda_natural_products") & (elem == "CHO"),
        "timsbench": dev & (ds == "timsbench_plant_standards"),
        "np_chno": dev & is_np & (elem == "CHNO"),
        "dev_pubchem_only": dev & pub,
        "gnps_0_4": dev & (ds == "gnps_timstof_stress"),
    }

    report: dict[str, dict[str, dict[str, Any]]] = {}
    for mode in modes:
        report[mode] = {}
        b_rr = base_df[f"rr_{mode}"].to_numpy(dtype=np.float64)
        c_rr = cand_df[f"rr_{mode}"].to_numpy(dtype=np.float64)
        diff = c_rr - b_rr
        for sname, mask in slices.items():
            idx = np.flatnonzero(mask)
            n = len(idx)
            if n == 0:
                report[mode][sname] = {"n": 0}
                continue
            d = diff[idx]
            mean_b = float(np.mean(b_rr[idx]))
            mean_c = float(np.mean(c_rr[idx]))
            mean_d = float(np.mean(d))
            better = int(np.sum(d > 1e-12))
            worse = int(np.sum(d < -1e-12))
            # Bootstrap
            boot_idx = rng.integers(0, n, size=(n_boot, n))
            boot_means = d[boot_idx].mean(axis=1)
            lo, hi = np.percentile(boot_means, [2.5, 97.5])
            report[mode][sname] = {
                "n": int(n),
                "base": round(mean_b, 6),
                "cand": round(mean_c, 6),
                "diff": round(mean_d, 6),
                "ci_lo": round(float(lo), 6),
                "ci_hi": round(float(hi), 6),
                "better": better,
                "worse": worse,
            }
    return report


def run_oof_cll_fit(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    base_scores: dict[str, dict[str, tuple[np.ndarray, np.ndarray | None, float | np.ndarray]]],
    sy_c: np.ndarray,
    sl_c: np.ndarray,
    active: np.ndarray,
    *,
    l2: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Strict 5-fold nested OOF CLL weight fit on `np_0_4` (`fold in {'0'..'4'}`)."""
    # Align `tot_base` (nolib) to full `base`
    n = len(base)
    tot_base_full = np.zeros(n, dtype=np.float64)
    ds_col = base["dataset"].astype(str).to_numpy()
    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        if len(ds_idx):
            tot_base_full[ds_idx] = base_scores[ds]["nolib"][0]

    mol_fold_map = dict(
        zip(
            zip(molecules["dataset"].astype(str), molecules["molecule_id"].astype(str)),
            molecules["fold"].astype(str),
        )
    )
    row_folds = np.array(
        [mol_fold_map.get((d, m), "external_check") for d, m in zip(ds_col, base["molecule_id"].astype(str))],
        dtype=object,
    )
    is_np = np.isin(ds_col, list(DC.NP_DATASETS))
    is_ans = base["is_answer"].to_numpy(bool)
    fk = base["formula_key"].to_numpy(np.uint64)
    gids = np.array([f"{d}::{m}::{f}" for d, m, f in zip(ds_col, base["molecule_id"].astype(str), fk)], dtype=object)

    X_feat = np.column_stack([sy_c, sl_c])
    oof_delta = np.zeros(n, dtype=np.float64)
    fold_weights: dict[str, list[float]] = {}
    fold_stats: dict[str, Any] = {}

    folds = ("0", "1", "2", "3", "4")
    fold_scales: dict[str, list[float]] = {}
    for k in folds:
        tr_mask = active & is_np & np.isin(row_folds, [f for f in folds if f != k])
        # Compute per-feature scale strictly on the training fold (zero leakage)
        sd_k = np.array([
            float(np.std(X_feat[tr_mask, 0])) if np.any(tr_mask) else 1.0,
            float(np.std(X_feat[tr_mask & (X_feat[:, 1] != 0.0), 1]))
            if np.any(tr_mask & (X_feat[:, 1] != 0.0))
            else 1.0,
        ], dtype=np.float64)
        sd_k = np.where(sd_k > 1e-12, sd_k, 1.0)
        fold_scales[k] = [float(sd_k[0]), float(sd_k[1])]

        w_std_k, st_k = LSY.fit_nonneg_cll_weights(
            tot_base_full[tr_mask],
            X_feat[tr_mask] / sd_k[None, :],
            is_ans[tr_mask],
            gids[tr_mask],
            l2=l2,
        )
        # Convert back to raw-feature units: X_feat @ w_raw == (X_feat / sd_k) @ w_std_k
        w_raw_k = w_std_k / sd_k
        fold_weights[k] = [round(float(w_std_k[0]), 6), round(float(w_std_k[1]), 6)]
        fold_stats[k] = {**st_k, "w_std": [round(float(w_std_k[0]), 6), round(float(w_std_k[1]), 6)], "sd": [float(sd_k[0]), float(sd_k[1])]}
        va_mask = active & is_np & (row_folds == k)
        oof_delta[va_mask] = X_feat[va_mask] @ w_raw_k

    # For gnps_timstof_stress & external_check (never fitted), use 5-fold mean standardized weight & scale
    w_std_mean = np.mean([np.array(fold_weights[k], dtype=np.float64) for k in folds], axis=0)
    sd_mean = np.mean([np.array(fold_scales[k], dtype=np.float64) for k in folds], axis=0)
    w_raw_mean = w_std_mean / np.where(sd_mean > 1e-12, sd_mean, 1.0)
    other_mask = active & (~(is_np & np.isin(row_folds, list(folds))))
    oof_delta[other_mask] = X_feat[other_mask] @ w_raw_mean

    # Combined unit-scale s_centered for bundling
    X_std_all = X_feat / np.where(sd_mean > 1e-12, sd_mean, 1.0)[None, :]
    w_norm = float(np.linalg.norm(w_std_mean))
    if w_norm > 1e-12:
        s_centered = X_std_all @ (w_std_mean / w_norm)
    else:
        s_centered = X_std_all[:, 0].copy()

    # Enforce exact 0.0 outside active mask
    s_centered = np.where(active, s_centered, 0.0)
    oof_delta = np.where(active, oof_delta, 0.0)

    info = {
        "l2": l2,
        "fold_weights_std_sy_slope": fold_weights,
        "mean_weights_std_sy_slope": [round(float(w_std_mean[0]), 6), round(float(w_std_mean[1]), 6)],
        "mean_scales_sy_slope": [float(sd_mean[0]), float(sd_mean[1])],
        "mean_weights_raw_sy_slope": [round(float(w_raw_mean[0]), 6), round(float(w_raw_mean[1]), 6)],
        "fold_stats": fold_stats,
        "n_active_rows": int(np.sum(active)),
    }
    return s_centered, oof_delta, info


def run_null_control(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    base_scores: dict[str, dict[str, tuple[np.ndarray, np.ndarray | None, float | np.ndarray]]],
    base_mrr_df: pd.DataFrame,
    oof_delta: np.ndarray,
    active: np.ndarray,
    *,
    n_seeds: int = 5,
) -> dict[str, Any]:
    """5-seed within-(dataset, molecule_id, formula_key) shuffled-score null control."""
    ds_col = base["dataset"].astype(str).to_numpy()
    mid_col = base["molecule_id"].astype(str).to_numpy()
    fk_col = base["formula_key"].to_numpy(np.uint64)
    active_idx = np.flatnonzero(active)
    groups: dict[tuple[str, str, int], list[int]] = {}
    for idx in active_idx:
        groups.setdefault((ds_col[idx], mid_col[idx], int(fk_col[idx])), []).append(int(idx))

    dev = base_mrr_df["is_dev04"].to_numpy(bool)
    ds_m = base_mrr_df["dataset"].astype(str).to_numpy()
    elem = DC.molecule_element_classes(base_mrr_df)
    light = base_mrr_df["is_light_le348"].to_numpy(bool)
    mask_lcho = dev & np.isin(ds_m, list(DC.NP_DATASETS)) & (elem == "CHO") & light
    b_noref = base_mrr_df["rr_noref"].to_numpy(dtype=np.float64)[mask_lcho]
    b_nolib = base_mrr_df["rr_nolib"].to_numpy(dtype=np.float64)[mask_lcho]

    diffs_noref: list[float] = []
    diffs_nolib: list[float] = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(1000 + seed)
        shuf = np.zeros_like(oof_delta)
        for idxs in groups.values():
            arr = np.asarray(idxs, dtype=np.int64)
            vals = oof_delta[arr].copy()
            rng.shuffle(vals)
            shuf[arr] = vals
        df_s = compute_mrr_table(molecules, base, base_scores, shuf, modes=("noref", "nolib"))
        diffs_noref.append(float(np.mean(df_s["rr_noref"].to_numpy()[mask_lcho] - b_noref)))
        diffs_nolib.append(float(np.mean(df_s["rr_nolib"].to_numpy()[mask_lcho] - b_nolib)))

    return {
        "n_seeds": n_seeds,
        "np_cho_light_le348_noref_per_seed": [round(x, 6) for x in diffs_noref],
        "np_cho_light_le348_noref_mean": round(float(np.mean(diffs_noref)), 6),
        "np_cho_light_le348_nolib_per_seed": [round(x, 6) for x in diffs_nolib],
        "np_cho_light_le348_nolib_mean": round(float(np.mean(diffs_nolib)), 6),
        "pass_le_0p0002": bool(float(np.mean(diffs_noref)) <= 0.0002),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()

    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Ban list (zero CASMI reads)
    banned_keys, ban_info = collect_banned_keys()
    print(f"[ban] {len(banned_keys)} banned keys | casmi_files_read={ban_info.get('casmi_files_read', 0)}")

    # 2. Load kinetic training data & compare pools
    df_kin, struct_map, load_stats = load_kinetic_training_data(banned_keys, n_workers=args.workers)
    print(f"[data] Loaded {load_stats['n_rows_total']} rows ({load_stats['n_unique_ik14']} IK14s) in {load_stats['load_sec']}s")
    best_pool, model, kinetic_report = compare_kinetic_pools(df_kin, struct_map)
    del df_kin, struct_map

    # 3. Load dev04_cube & query spectra
    cube_dir = DC.resolve_cube_dir()
    molecules = pd.read_parquet(cube_dir / "molecules.parquet")
    base = pd.read_parquet(cube_dir / "base_candidates.parquet")
    channels = {}
    for p in sorted((cube_dir / "channels").glob("*.parquet")):
        channels[p.stem] = pd.read_parquet(p)

    query_spectra = load_dev04_query_spectra()
    base_scores = extract_base_stacked_scores(molecules, base, channels, cube_dir)
    base_mrr_df = compute_mrr_table(molecules, base, base_scores, np.zeros(len(base), dtype=np.float64))

    # 4. Primary light-CHO (<= 350.0 Da) scoring & 5-fold nested OOF CLL fit
    sy_c, sl_c, active = compute_dev04_raw_scores(
        model, base, query_spectra, max_neutral_mass=350.0, min_neutral_mass=0.0, n_workers=args.workers
    )
    s_centered, oof_delta, oof_info = run_oof_cll_fit(
        molecules, base, base_scores, sy_c, sl_c, active, l2=1.0
    )
    print(f"[oof <=350Da] active_rows={oof_info['n_active_rows']} | mean_w_std(sy,slope)={oof_info['mean_weights_std_sy_slope']}")
    print(f"[oof <=350Da] fold_weights_std={oof_info['fold_weights_std_sy_slope']}")

    # Save aligned 396,292-row zstd oof_scores.parquet
    oof_df = pd.DataFrame({
        "dataset": base["dataset"].astype(str),
        "molecule_id": base["molecule_id"].astype(str),
        "key": base["key"].astype(str),
        "orig_row": base["orig_row"].to_numpy(dtype=np.int64),
        "s_centered": s_centered.astype(np.float64),
        "oof_delta": oof_delta.astype(np.float64),
    })
    assert len(oof_df) == 396292, f"Expected 396292 rows, got {len(oof_df)}"
    pq.write_table(
        pa.Table.from_pandas(oof_df, preserve_index=False),
        OUT_DIR / "oof_scores.parquet",
        compression="zstd",
    )

    # 5. Evaluate primary (<= 350 Da) vs wave_d_s4_t1a_v2_t1c with 10,000-rep paired bootstrap
    cand_mrr_df = compute_mrr_table(molecules, base, base_scores, oof_delta)
    primary_boot = paired_bootstrap_slices(base_mrr_df, cand_mrr_df, n_boot=args.boot)
    print("\n=== PRIMARY (<= 350 Da) vs wave_d_s4_t1a_v2_t1c (noref) ===")
    for sl_name, st in primary_boot["noref"].items():
        if st.get("n", 0) > 0:
            print(
                f"  {sl_name:20s} n={st['n']:4d} | base={st['base']:.4f} cand={st['cand']:.4f} "
                f"diff={st['diff']:+.5f} [{st['ci_lo']:+.5f}, {st['ci_hi']:+.5f}] (+{st['better']}/-{st['worse']})"
            )

    # 6. Mandatory 5-seed null control
    null_ctrl = run_null_control(molecules, base, base_scores, base_mrr_df, oof_delta, active, n_seeds=5)
    print(f"\n[null control] noref_mean={null_ctrl['np_cho_light_le348_noref_mean']:+.6f} (pass={null_ctrl['pass_le_0p0002']})")

    # 7. Secondary diagnostic: extend to heavy CHO (> 350 Da) AFTER locking primary reading
    sy_h, sl_h, active_h = compute_dev04_raw_scores(
        model, base, query_spectra, max_neutral_mass=1200.0, min_neutral_mass=350.0, n_workers=args.workers
    )
    _, oof_delta_h, oof_info_h = run_oof_cll_fit(
        molecules, base, base_scores, sy_h, sl_h, active_h, l2=1.0
    )
    cand_h_df = compute_mrr_table(molecules, base, base_scores, oof_delta_h)
    heavy_boot = paired_bootstrap_slices(base_mrr_df, cand_h_df, n_boot=args.boot)
    st_h = heavy_boot["noref"]["np_cho_heavy_gt348"]
    print(
        f"\n[secondary >350Da] active_rows={oof_info_h['n_active_rows']} | mean_w_std={oof_info_h['mean_weights_std_sy_slope']} | "
        f"np_cho_heavy_gt348 noref diff={st_h['diff']:+.5f} [{st_h['ci_lo']:+.5f}, {st_h['ci_hi']:+.5f}] (+{st_h['better']}/-{st_h['worse']})"
    )

    # Save full experiment report JSON
    report = {
        "ban_info": ban_info,
        "load_stats": load_stats,
        "kinetic_report": kinetic_report,
        "oof_primary_le350": oof_info,
        "primary_bootstrap_vs_t1a_v2_t1c": primary_boot,
        "null_control": null_ctrl,
        "secondary_heavy_gt350": {
            "oof_info": oof_info_h,
            "np_cho_heavy_gt348_noref": heavy_boot["noref"]["np_cho_heavy_gt348"],
            "np_cho_heavy_gt348_nolib": heavy_boot["nolib"]["np_cho_heavy_gt348"],
            "np_cho_noref": heavy_boot["noref"]["np_cho"],
        },
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    (OUT_DIR / "experiment_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[done] Wrote experiment_report.json and oof_scores.parquet in {report['elapsed_sec']}s")


if __name__ == "__main__":
    main()
