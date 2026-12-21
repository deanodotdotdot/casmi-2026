"""0-CU Feasibility, Latency, CHO Coverage & Regioisomer Separability Benchmark for FraGNNet-style DAGs.

Strictly dev04 Enveda CHO molecules only — ZERO CASMI reads, ZERO NIST files, ZERO GPU allocation.
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from pipeline.isomer_rank import fragments as legacy_frags
from pipeline.isomer_rank.fragnnet_dag import (
    FragmentDAG,
    benchmark_pure_pytorch_gnn,
    build_fragment_dag,
    build_fragment_dags_batch,
    dag_ion_masses,
    dag_topology_distance,
    spectrum_dag_coverage,
)
from pipeline.paths import main_checkout
from pipeline.threading_guard import configure_worker_threads

OUT_DIR = Path(__file__).resolve().parent


def _mol_props(smi: str) -> tuple[bool, int, int, int, float]:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return (False, 0, 0, 0, 0.0)
    syms = {a.GetSymbol() for a in m.GetAtoms()}
    is_cho = syms.issubset({"C", "H", "O"}) and "C" in syms
    return (
        is_cho,
        int(m.GetNumHeavyAtoms()),
        int(m.GetNumBonds()),
        int(rdMolDescriptors.CalcNumRings(m)),
        float(rdMolDescriptors.CalcFractionCSP3(m)),
    )


def _select_20_enveda_cho(
    mols: pd.DataFrame,
    cands: pd.DataFrame,
    bl_pm: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select 20 representative dev04 Enveda CHO molecules (10 beaten + 10 solved, heavy-inclusive)."""
    env = mols[(mols["dataset"] == "enveda_natural_products") & (mols["is_dev04"] == True)].copy()
    env_cands = cands[
        (cands["dataset"] == "enveda_natural_products")
        & (cands["molecule_id"].isin(env["molecule_id"]))
    ].copy()
    ans = env_cands[env_cands["is_answer"] == True][
        ["molecule_id", "key", "smiles", "formula_key"]
    ].drop_duplicates("molecule_id")
    props = ans["smiles"].map(_mol_props)
    ans["is_cho"] = [p[0] for p in props]
    ans["n_heavy"] = [p[1] for p in props]
    ans["n_bonds"] = [p[2] for p in props]
    ans["n_rings"] = [p[3] for p in props]
    ans["fsp3"] = [p[4] for p in props]

    cho_all = env.merge(ans[ans["is_cho"]], on="molecule_id").merge(bl_pm, on="molecule_id")
    # 10 beaten (place_nolib >= 2), sorted by mass descending so heavy terpenoids/steroids/glycosides lead,
    # while also keeping a spread across mass bands.
    beaten = cho_all[cho_all["place_nolib"] >= 2].sort_values(
        ["neutral_mass", "molecule_id"], ascending=[False, True]
    )
    # Pick top 8 heaviest beaten + 2 lighter beaten (<350 Da) for balanced mass spread
    beaten_heavy = beaten[beaten["neutral_mass"] >= 350.0].head(8)
    beaten_light = beaten[beaten["neutral_mass"] < 350.0].head(2)
    sel_beaten = pd.concat([beaten_heavy, beaten_light], ignore_index=True)
    if len(sel_beaten) < 10:
        rem = beaten[~beaten["molecule_id"].isin(sel_beaten["molecule_id"])].head(10 - len(sel_beaten))
        sel_beaten = pd.concat([sel_beaten, rem], ignore_index=True)

    # 10 solved (place_nolib == 1), stratified across mass quantiles (including 400-900 Da heavy NPs)
    solved = cho_all[cho_all["place_nolib"] == 1].sort_values(
        ["neutral_mass", "molecule_id"], ascending=[True, True]
    ).reset_index(drop=True)
    # Pick 10 evenly spaced quantiles from solved (heavy-weighted: indices from 15% to 98%)
    q_idx = np.linspace(int(0.10 * (len(solved) - 1)), len(solved) - 1, 10).round().astype(int)
    sel_solved = solved.iloc[q_idx].copy()

    sel20 = pd.concat([sel_beaten, sel_solved], ignore_index=True).drop_duplicates("molecule_id")
    return sel20, cho_all


def _load_enveda_spectra(mol_ids: set[str]) -> dict[str, list[dict[str, Any]]]:
    """Load real Enveda timsTOF MS2 acquisitions for the given dev04 molecule_ids."""
    base = main_checkout() / "build" / "evaluation" / "enveda_natural_products" / "3a087f5cd97bb869"
    acq = pq.read_table(
        base / "acquisitions.parquet",
        columns=[
            "acquisition_id",
            "case_id",
            "query_status",
            "precursor_mz",
            "query_adduct",
            "polarity",
            "energy_text",
            "ordinary_bundle",
        ],
    ).to_pandas()
    acq = acq[
        (acq["case_id"].isin(mol_ids))
        & (acq["query_status"] == "ok")
        & (acq["ordinary_bundle"] == True)
    ].copy()
    pks = pq.read_table(base / "acquisition_peaks.parquet").to_pandas()
    pks_map = dict(zip(pks["acquisition_id"], zip(pks["mz"], pks["intensity"])))

    out: dict[str, list[dict[str, Any]]] = {}
    for row in acq.itertuples(index=False):
        pair = pks_map.get(row.acquisition_id)
        if pair is None:
            continue
        mz, inten = pair
        out.setdefault(row.case_id, []).append(
            {
                "acquisition_id": row.acquisition_id,
                "precursor_mz": float(row.precursor_mz),
                "adduct": str(row.query_adduct),
                "polarity": str(row.polarity),
                "energy": str(row.energy_text),
                "mz": np.asarray(mz, dtype=np.float64),
                "intensity": np.asarray(inten, dtype=np.float64),
            }
        )
    return out


def _load_glacier_v2_spectra(keys: set[str]) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """Load GLACIER v2 simulated spectra (pos [M+H]+ and neg [M-H]-) for a small set of molecule keys."""
    g2_root = main_checkout() / "build" / "glacier_v2"
    out: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    key_list = list(keys)

    # Positive store: timsTOF/e35 (or any energy)
    pos_files = sorted(glob.glob(str(g2_root / "simulations_pos" / "timsTOF" / "**" / "*.parquet"), recursive=True))
    for fp in pos_files:
        t = pq.read_table(fp, columns=["molecule_key", "adduct", "mz", "intensity"])
        df = t.to_pandas()
        sub = df[df["molecule_key"].isin(keys)]
        for r in sub.itertuples(index=False):
            if r.mz is None or len(r.mz) == 0:
                continue
            k = (str(r.molecule_key), "positive")
            if k not in out:
                out[k] = (np.asarray(r.mz, dtype=np.float64), np.asarray(r.intensity, dtype=np.float64))
        if len([k for k in out if k[1] == "positive"]) >= len(key_list):
            break

    # Negative store: MH_neg
    neg_files = sorted(glob.glob(str(g2_root / "simulations_neg" / "MH_neg" / "**" / "*.parquet"), recursive=True))
    for fp in neg_files:
        t = pq.read_table(fp, columns=["molecule_key", "adduct", "mz", "intensity"])
        df = t.to_pandas()
        sub = df[df["molecule_key"].isin(keys)]
        for r in sub.itertuples(index=False):
            if r.mz is None or len(r.mz) == 0:
                continue
            k = (str(r.molecule_key), "negative")
            if k not in out:
                out[k] = (np.asarray(r.mz, dtype=np.float64), np.asarray(r.intensity, dtype=np.float64))
        if len([k for k in out if k[1] == "negative"]) >= len(key_list):
            break

    return out


def _glacier_peak_coverage(
    sim_mz: np.ndarray,
    sim_int: np.ndarray,
    q_mz: np.ndarray,
    q_int: np.ndarray,
    precursor_mz: float,
    *,
    tol_da: float = 0.005,
    tol_ppm: float = 10.0,
    min_rel: float = 0.01,
    below_prec: float = 1.5,
) -> dict[str, float]:
    valid = np.isfinite(q_mz) & np.isfinite(q_int) & (q_int > 0) & (q_mz > 0)
    if not np.any(valid):
        return {"peak_cov": np.nan, "int_cov": np.nan, "sqrt_int_cov": np.nan}
    q_mz = q_mz[valid]
    q_int = q_int[valid]
    keep = (q_int >= min_rel * float(q_int.max())) & (q_mz <= precursor_mz - below_prec)
    if not np.any(keep):
        return {"peak_cov": np.nan, "int_cov": np.nan, "sqrt_int_cov": np.nan}
    q_mz = q_mz[keep]
    q_int = q_int[keep]

    s_valid = np.isfinite(sim_mz) & np.isfinite(sim_int) & (sim_int > 0)
    s_mz = np.sort(sim_mz[s_valid])
    if s_mz.size == 0:
        return {"peak_cov": 0.0, "int_cov": 0.0, "sqrt_int_cov": 0.0}
    tols = np.maximum(tol_da, tol_ppm * 1e-6 * q_mz)
    idx = np.searchsorted(s_mz, q_mz)
    matched = np.zeros(q_mz.size, dtype=bool)
    r_ok = idx < s_mz.size
    if np.any(r_ok):
        matched[r_ok] |= np.abs(s_mz[idx[r_ok]] - q_mz[r_ok]) <= tols[r_ok]
    l_ok = idx > 0
    if np.any(l_ok):
        matched[l_ok] |= np.abs(s_mz[idx[l_ok] - 1] - q_mz[l_ok]) <= tols[l_ok]
    sq = np.sqrt(q_int)
    return {
        "peak_cov": float(matched.mean()),
        "int_cov": float(q_int[matched].sum() / q_int.sum()),
        "sqrt_int_cov": float(sq[matched].sum() / sq.sum()),
    }


def _spec_cosine_dist(
    mz1: np.ndarray, int1: np.ndarray, mz2: np.ndarray, int2: np.ndarray, tol_da: float = 0.01
) -> float:
    """Fast sqrt-intensity cosine distance between two simulated spectra."""
    if mz1.size == 0 or mz2.size == 0:
        return np.nan
    v1 = np.sqrt(np.maximum(int1, 0.0))
    v2 = np.sqrt(np.maximum(int2, 0.0))
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 == 0.0 or n2 == 0.0:
        return np.nan
    v1 = v1 / n1
    v2 = v2 / n2
    order2 = np.argsort(mz2)
    m2 = mz2[order2]
    w2 = v2[order2]
    idx = np.searchsorted(m2, mz1)
    dot = 0.0
    for i in range(mz1.size):
        best = 0.0
        j = int(idx[i])
        if j < m2.size and abs(m2[j] - mz1[i]) <= tol_da:
            best = max(best, float(w2[j]))
        if j > 0 and abs(m2[j - 1] - mz1[i]) <= tol_da:
            best = max(best, float(w2[j - 1]))
        dot += float(v1[i]) * best
    return float(max(0.0, 1.0 - min(1.0, dot)))


def _unique_dag_intensity(
    dag_ans: FragmentDAG,
    dag_rival: FragmentDAG,
    spectra: list[dict[str, Any]],
    *,
    tol_da: float = 0.005,
    tol_ppm: float = 10.0,
) -> dict[str, float]:
    """Compute fraction of real spectrum intensity explained ONLY by ans vs ONLY by rival."""
    ans_only_l, rival_only_l, both_l, neither_l = [], [], [], []
    for sp in spectra:
        mz = sp["mz"]
        inten = sp["intensity"]
        prec = sp["precursor_mz"]
        adduct = sp["adduct"]
        valid = np.isfinite(mz) & np.isfinite(inten) & (inten > 0) & (mz > 0)
        if not np.any(valid):
            continue
        mz = mz[valid]
        inten = inten[valid]
        keep = (inten >= 0.01 * float(inten.max())) & (mz <= prec - 1.5)
        if not np.any(keep):
            continue
        mz = mz[keep]
        inten = inten[keep]
        tols = np.maximum(tol_da, tol_ppm * 1e-6 * mz)

        def _match(dag: FragmentDAG) -> np.ndarray:
            ions = dag_ion_masses(dag, adduct)
            m = np.zeros(mz.size, dtype=bool)
            if ions.size == 0:
                return m
            idx = np.searchsorted(ions, mz)
            r_ok = idx < ions.size
            if np.any(r_ok):
                m[r_ok] |= np.abs(ions[idx[r_ok]] - mz[r_ok]) <= tols[r_ok]
            l_ok = idx > 0
            if np.any(l_ok):
                m[l_ok] |= np.abs(ions[idx[l_ok] - 1] - mz[l_ok]) <= tols[l_ok]
            return m

        ma = _match(dag_ans)
        mr = _match(dag_rival)
        tot = float(inten.sum())
        ans_only_l.append(float(inten[ma & ~mr].sum() / tot))
        rival_only_l.append(float(inten[~ma & mr].sum() / tot))
        both_l.append(float(inten[ma & mr].sum() / tot))
        neither_l.append(float(inten[~ma & ~mr].sum() / tot))
    if not ans_only_l:
        return {"ans_only": np.nan, "rival_only": np.nan, "both": np.nan, "neither": np.nan}
    return {
        "ans_only": float(np.mean(ans_only_l)),
        "rival_only": float(np.mean(rival_only_l)),
        "both": float(np.mean(both_l)),
        "neither": float(np.mean(neither_l)),
    }


def main() -> None:
    configure_worker_threads(1)
    t_start = time.perf_counter()
    mc = main_checkout()

    mols = pq.read_table(mc / "build" / "dev04_cube" / "molecules.parquet").to_pandas()
    cands = pq.read_table(mc / "build" / "dev04_cube" / "base_candidates.parquet").to_pandas()
    bl_pm = pq.read_table(
        mc / "build" / "dev04_cube" / "baselines" / "wave_d_s4_t1a_per_mol.parquet"
    ).to_pandas()
    ranked_nolib = pq.read_table(
        mc / "build" / "frozen_baselines" / "wave_d_s4_t1a" / "enveda_natural_products" / "nolib" / "ranked.parquet"
    ).to_pandas()

    sel20, cho_all = _select_20_enveda_cho(mols, cands, bl_pm)
    sel_ids = set(sel20["molecule_id"].tolist())
    print(f"Selected {len(sel20)} representative dev04 Enveda CHO molecules:")
    print(
        sel20[
            ["molecule_id", "fold", "neutral_mass", "n_heavy", "n_bonds", "n_rings", "fsp3", "place_nolib", "polarity"]
        ].to_string(index=False)
    )

    # Collect K=100 shortlisted candidates and K=40 top-ranked candidates (from wave_d_s4_t1a nolib)
    sub_cands = cands[
        (cands["dataset"] == "enveda_natural_products")
        & (cands["molecule_id"].isin(sel_ids))
        & (cands["in_shortlist"] == True)
    ].copy()

    # Merge wave_d_s4_t1a rank
    rk = ranked_nolib[ranked_nolib["molecule_id"].isin(sel_ids)].copy()
    rank_col = "rank" if "rank" in rk.columns else None
    key_col = "key" if "key" in rk.columns else ("candidate_key" if "candidate_key" in rk.columns else None)
    if rank_col is None:
        score_col = "score" if "score" in rk.columns else rk.columns[-1]
        rk["rank"] = rk.groupby("molecule_id")[score_col].rank(ascending=False, method="first").astype(int)
        rank_col = "rank"
    rk_small = rk[["molecule_id", key_col, rank_col]].rename(columns={key_col: "key", rank_col: "bl_rank"})
    sub_cands = sub_cands.merge(rk_small, on=["molecule_id", "key"], how="left")
    sub_cands["bl_rank"] = sub_cands["bl_rank"].fillna(9999).astype(int)

    k100_smiles = sub_cands["smiles"].dropna().unique().tolist()
    k40_cands = sub_cands[sub_cands["bl_rank"] <= 40].copy()
    k40_smiles = k40_cands["smiles"].dropna().unique().tolist()
    print(f"\nShortlist rows: {len(sub_cands)} | unique K=100 SMILES: {len(k100_smiles)} | unique K=40 SMILES: {len(k40_smiles)}")

    # Precompute heavy atom / ring / mass metadata per unique SMILES
    smi_meta: dict[str, dict[str, Any]] = {}
    for smi in k100_smiles:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        smi_meta[smi] = {
            "mass": float(Chem.Descriptors.ExactMolWt(m)) if hasattr(Chem, "Descriptors") else float(rdMolDescriptors.CalcExactMolWt(m)),
            "n_heavy": int(m.GetNumHeavyAtoms()),
            "n_bonds": int(m.GetNumBonds()),
            "n_rings": int(rdMolDescriptors.CalcNumRings(m)),
            "fsp3": float(rdMolDescriptors.CalcFractionCSP3(m)),
        }

    # --- 1. LATENCY & EXPLOSION BENCHMARK across 4 DAG configs ---
    configs = [
        ("recfrag_d2", "recfrag", 2, 10_000, 2_000, 2.0),
        ("recfrag_d3", "recfrag", 3, 10_000, 2_000, 2.0),
        ("ringpair_d2", "ringpair", 2, 10_000, 2_000, 2.0),
        ("ringpair_d3", "ringpair", 3, 10_000, 2_000, 2.0),
    ]

    dags_by_cfg: dict[str, dict[str, FragmentDAG]] = {}
    latency_summary: dict[str, Any] = {}

    for name, mode, depth, max_st, max_nd, to_s in configs:
        print(f"\n=== Benchmarking {name} ({mode}, d={depth}, max_states={max_st}, max_nodes={max_nd}) on {len(k100_smiles)} CHO SMILES ===")
        t0 = time.perf_counter()
        dags_list = build_fragment_dags_batch(
            k100_smiles,
            mode=mode,
            max_depth=depth,
            max_states=max_st,
            max_nodes=max_nd,
            timeout_s=to_s,
            processes=5,
            chunksize=16,
        )
        wall_5p_s = time.perf_counter() - t0

        dag_map: dict[str, FragmentDAG] = {}
        build_ms_arr = []
        nodes_arr = []
        edges_arr = []
        states_arr = []
        trunc_reasons: dict[str, int] = {}
        n_trunc = 0

        # Breakdown by mass band and ring count
        band_stats: dict[str, list[tuple[float, bool, int]]] = {
            "lt350": [],
            "350_500": [],
            "gt500": [],
            "rings_le2": [],
            "rings_3_4": [],
            "rings_ge5": [],
        }

        for smi, d in zip(k100_smiles, dags_list):
            if d is None:
                continue
            dag_map[smi] = d
            build_ms_arr.append(d.build_ms)
            nodes_arr.append(d.n_nodes)
            edges_arr.append(d.n_edges)
            states_arr.append(d.n_raw_states)
            if d.truncated:
                n_trunc += 1
                r = d.truncation_reason or "unknown"
                trunc_reasons[r] = trunc_reasons.get(r, 0) + 1
            meta = smi_meta.get(smi)
            if meta:
                mass = meta["mass"]
                nr = meta["n_rings"]
                mb = "lt350" if mass < 350 else ("350_500" if mass <= 500 else "gt500")
                rb = "rings_le2" if nr <= 2 else ("rings_3_4" if nr <= 4 else "rings_ge5")
                band_stats[mb].append((d.build_ms, d.truncated, d.n_nodes))
                band_stats[rb].append((d.build_ms, d.truncated, d.n_nodes))

        dags_by_cfg[name] = dag_map
        build_ms_np = np.array(build_ms_arr, dtype=np.float64)
        nodes_np = np.array(nodes_arr, dtype=np.float64)
        edges_np = np.array(edges_arr, dtype=np.float64)
        states_np = np.array(states_arr, dtype=np.float64)

        # Single-core mean ms per SMILES (exact from per-SMILES perf_counter inside workers)
        mean_1c_ms = float(build_ms_np.mean())
        p50_1c_ms = float(np.median(build_ms_np))
        p95_1c_ms = float(np.quantile(build_ms_np, 0.95))
        max_1c_ms = float(build_ms_np.max())

        # K=40 subset mean single-core ms
        k40_ms = np.array([dag_map[s].build_ms for s in k40_smiles if s in dag_map], dtype=np.float64)
        k40_mean_1c_ms = float(k40_ms.mean())

        # Benchmark pure-PyTorch FraGNNetLiteGNN on 200 representative DAGs (every 10th)
        sample_dags = [dag_map[s] for s in k100_smiles[:: max(1, len(k100_smiles) // 200)] if s in dag_map][:200]
        gnn_stats = benchmark_pure_pytorch_gnn(
            sample_dags, hidden_dim=256, mol_layers=4, frag_layers=3, batch_size=32
        )

        # Projections for Kaggle 2x T4 (4 CPU cores, 2x T4 GPUs):
        # Conservative CPU DAG throughput on Kaggle 4-core Xeon (~0.85x single-thread vs host, 3.5x parallel eff):
        #   effective_4core_ms = mean_1c_ms / 3.0  (accounts for Kaggle 4-core Xeon + pool overhead)
        # GNN forward pass on 2x T4 FP16 is ~25-40x faster than 1-thread CPU PyTorch,
        # while collate runs on CPU (pipelined with 4 workers -> collate_ms / 3.0).
        eff_dag_4c_ms_k100 = mean_1c_ms / 3.0
        eff_dag_4c_ms_k40 = k40_mean_1c_ms / 3.0
        eff_collate_ms = gnn_stats["collate_ms_per_mol"] / 3.0
        eff_gpu_fwd_ms = gnn_stats["forward_cpu_ms_per_mol"] / 25.0  # conservative 25x speedup on 2x T4 FP16

        proj_40k_dag_min = (40_000 * eff_dag_4c_ms_k100) / 60_000.0
        proj_40k_gnn_min = (40_000 * (eff_collate_ms + eff_gpu_fwd_ms)) / 60_000.0
        proj_40k_total_min = proj_40k_dag_min + proj_40k_gnn_min

        proj_16k_dag_min = (16_000 * eff_dag_4c_ms_k40) / 60_000.0
        proj_16k_gnn_min = (16_000 * (eff_collate_ms + eff_gpu_fwd_ms)) / 60_000.0
        proj_16k_total_min = proj_16k_dag_min + proj_16k_gnn_min

        bands_out = {}
        for bk, vals in band_stats.items():
            if not vals:
                continue
            ms_v = [x[0] for x in vals]
            tr_v = [x[1] for x in vals]
            nd_v = [x[2] for x in vals]
            bands_out[bk] = {
                "n": len(vals),
                "mean_ms": round(float(np.mean(ms_v)), 2),
                "p95_ms": round(float(np.quantile(ms_v, 0.95)), 2),
                "trunc_rate": round(float(np.mean(tr_v)), 4),
                "mean_nodes": round(float(np.mean(nd_v)), 1),
            }

        latency_summary[name] = {
            "mode": mode,
            "max_depth": depth,
            "max_states": max_st,
            "max_nodes": max_nd,
            "n_smiles": len(dag_map),
            "wall_5proc_s": round(wall_5p_s, 2),
            "single_core_ms": {
                "mean": round(mean_1c_ms, 2),
                "p50": round(p50_1c_ms, 2),
                "p95": round(p95_1c_ms, 2),
                "max": round(max_1c_ms, 2),
                "k40_mean": round(k40_mean_1c_ms, 2),
            },
            "graph_size": {
                "mean_nodes": round(float(nodes_np.mean()), 1),
                "p95_nodes": round(float(np.quantile(nodes_np, 0.95)), 1),
                "max_nodes": int(nodes_np.max()),
                "mean_edges": round(float(edges_np.mean()), 1),
                "mean_raw_states": round(float(states_np.mean()), 1),
            },
            "truncation": {
                "n_truncated": int(n_trunc),
                "trunc_rate": round(float(n_trunc / max(1, len(dag_map))), 4),
                "reasons": trunc_reasons,
            },
            "gnn_benchmark": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in gnn_stats.items()},
            "kaggle_2xT4_projection_min": {
                "k100_40000_dag_min": round(proj_40k_dag_min, 1),
                "k100_40000_gnn_min": round(proj_40k_gnn_min, 1),
                "k100_40000_total_min": round(proj_40k_total_min, 1),
                "k40_16000_dag_min": round(proj_16k_dag_min, 1),
                "k40_16000_gnn_min": round(proj_16k_gnn_min, 1),
                "k40_16000_total_min": round(proj_16k_total_min, 1),
            },
            "by_band": bands_out,
        }
        print(
            f"  wall(5p)={wall_5p_s:.1f}s | 1c mean={mean_1c_ms:.1f}ms (p50={p50_1c_ms:.1f}, p95={p95_1c_ms:.1f}) | "
            f"nodes={nodes_np.mean():.0f} edges={edges_np.mean():.0f} | trunc={n_trunc}/{len(dag_map)} ({100*n_trunc/len(dag_map):.1f}%) | "
            f"GNN collate={gnn_stats['collate_ms_per_mol']:.2f}ms fwd_cpu={gnn_stats['forward_cpu_ms_per_mol']:.2f}ms | "
            f"Kaggle 2xT4 proj: K100={proj_40k_total_min:.1f}m, K40={proj_16k_total_min:.1f}m"
        )

    # --- 2. REAL ENVEDA CHO MS2 PEAK COVERAGE (ALL 87 dev04 Enveda CHO answers + 20-mol subset) ---
    print("\n=== Measuring Real Enveda CHO MS2 Peak Coverage (all 87 dev04 CHO answers) ===")
    all_cho_ids = set(cho_all["molecule_id"].tolist())
    spectra_by_mol = _load_enveda_spectra(all_cho_ids)
    all_cho_keys = set(cho_all["key"].tolist())
    # Also include top-5 rival keys for the 20 benchmark molecules so we load GLACIER v2 once
    top5_cands = sub_cands[sub_cands["bl_rank"] <= 5].copy()
    g2_keys = all_cho_keys | set(top5_cands["key"].tolist()) | set(sel20["key"].tolist())
    g2_specs = _load_glacier_v2_spectra(g2_keys)
    print(f"Loaded real spectra for {len(spectra_by_mol)}/{len(all_cho_ids)} CHO mols; GLACIER v2 spectra for {len(g2_specs)} (key,pol) pairs")

    # Build DAGs for all 87 CHO answers (fast, only 87 SMILES!)
    ans_smiles_all = cho_all["smiles"].tolist()
    ans_dags_by_cfg: dict[str, dict[str, FragmentDAG]] = {}
    for name, mode, depth, max_st, max_nd, to_s in configs:
        dlist = build_fragment_dags_batch(
            ans_smiles_all, mode=mode, max_depth=depth, max_states=max_st, max_nodes=max_nd, timeout_s=to_s, processes=5
        )
        ans_dags_by_cfg[name] = {s: d for s, d in zip(ans_smiles_all, dlist) if d is not None}

    # Legacy fragments.py coverage on all 87 CHO answers
    legacy_structs = {s: legacy_frags.structure(s) for s in ans_smiles_all}

    cov_results: dict[str, dict[str, Any]] = {}
    for method in ["recfrag_d2", "recfrag_d3", "ringpair_d2", "ringpair_d3", "legacy_frag2", "glacier_v2"]:
        peak_covs, int_covs, sqrt_covs = [], [], []
        peak_covs_20, int_covs_20, sqrt_covs_20 = [], [], []
        for row in cho_all.itertuples(index=False):
            sp_list = spectra_by_mol.get(row.molecule_id, [])
            if not sp_list:
                continue
            mol_p, mol_i, mol_s = [], [], []
            for sp in sp_list:
                if method in ans_dags_by_cfg:
                    dag = ans_dags_by_cfg[method].get(row.smiles)
                    if dag is None:
                        continue
                    c = spectrum_dag_coverage(dag, sp["mz"], sp["intensity"], sp["precursor_mz"], sp["adduct"])
                elif method == "legacy_frag2":
                    st = legacy_structs.get(row.smiles)
                    sp_obj = legacy_frags.spectrum_of(sp["mz"], sp["intensity"], sp["precursor_mz"], sp["adduct"])
                    if st is None or sp_obj is None:
                        continue
                    mat = legacy_frags.explain([st], sp_obj)[0]
                    hit = mat > 0
                    # sp_obj.w is normalized sqrt(intensity)
                    mol_p.append(float(hit.mean()))
                    mol_s.append(float(sp_obj.w[hit].sum()))
                    # approximate intensity from w^2
                    w2 = sp_obj.w ** 2
                    mol_i.append(float(w2[hit].sum() / max(1e-12, w2.sum())))
                    continue
                else:  # glacier_v2
                    gpair = g2_specs.get((row.key, sp["polarity"]))
                    if gpair is None:
                        continue
                    c = _glacier_peak_coverage(gpair[0], gpair[1], sp["mz"], sp["intensity"], sp["precursor_mz"])
                if np.isfinite(c["int_cov"]):
                    mol_p.append(c["peak_cov"])
                    mol_i.append(c["int_cov"])
                    mol_s.append(c["sqrt_int_cov"])
            if mol_i:
                peak_covs.append(float(np.mean(mol_p)))
                int_covs.append(float(np.mean(mol_i)))
                sqrt_covs.append(float(np.mean(mol_s)))
                if row.molecule_id in sel_ids:
                    peak_covs_20.append(float(np.mean(mol_p)))
                    int_covs_20.append(float(np.mean(mol_i)))
                    sqrt_covs_20.append(float(np.mean(mol_s)))
        cov_results[method] = {
            "n_mols_all87": len(int_covs),
            "all87_peak_cov": round(float(np.mean(peak_covs)), 4),
            "all87_int_cov": round(float(np.mean(int_covs)), 4),
            "all87_sqrt_int_cov": round(float(np.mean(sqrt_covs)), 4),
            "n_mols_sel20": len(int_covs_20),
            "sel20_peak_cov": round(float(np.mean(peak_covs_20)), 4),
            "sel20_int_cov": round(float(np.mean(int_covs_20)), 4),
            "sel20_sqrt_int_cov": round(float(np.mean(sqrt_covs_20)), 4),
        }
        print(
            f"  {method:14s}: all87(n={len(int_covs):2d}) int_cov={cov_results[method]['all87_int_cov']:.4f} "
            f"sqrt_cov={cov_results[method]['all87_sqrt_int_cov']:.4f} peak_cov={cov_results[method]['all87_peak_cov']:.4f} | "
            f"sel20 int_cov={cov_results[method]['sel20_int_cov']:.4f}"
        )

    # --- 3. CHO REGIOISOMER DAG-TOPOLOGY SEPARABILITY (Answer vs Top-5 rivals & Place-1 beating rival) ---
    print("\n=== Measuring CHO Regioisomer DAG-Topology Separability (Answer vs Top-5 rivals) ===")
    sep_results: dict[str, Any] = {}
    for cfg_name in ["recfrag_d2", "recfrag_d3", "ringpair_d2", "ringpair_d3"]:
        dag_map = dags_by_cfg[cfg_name]
        all_top5_dists: list[dict[str, float]] = []
        beaten_p1_dists: list[dict[str, float]] = []
        beaten_unique_int: list[dict[str, float]] = []
        g2_top5_dists: list[float] = []
        g2_beaten_p1_dists: list[float] = []
        per_mol_beaten: list[dict[str, Any]] = []

        for row in sel20.itertuples(index=False):
            mid = row.molecule_id
            ans_smi = row.smiles
            ans_key = row.key
            dag_a = dag_map.get(ans_smi)
            if dag_a is None:
                continue
            rivals = sub_cands[
                (sub_cands["molecule_id"] == mid)
                & (sub_cands["key"] != ans_key)
                & (sub_cands["bl_rank"] <= 5)
            ].sort_values("bl_rank")

            sp_list = spectra_by_mol.get(mid, [])
            for r in rivals.itertuples(index=False):
                dag_r = dag_map.get(r.smiles)
                if dag_r is None:
                    continue
                d = dag_topology_distance(dag_a, dag_r)
                all_top5_dists.append(d)

                # GLACIER v2 distance on same pair (mean over available polarities)
                g2_ds = []
                for pol in ("positive", "negative"):
                    ga = g2_specs.get((ans_key, pol))
                    gr = g2_specs.get((r.key, pol))
                    if ga is not None and gr is not None:
                        gd = _spec_cosine_dist(ga[0], ga[1], gr[0], gr[1])
                        if np.isfinite(gd):
                            g2_ds.append(gd)
                g2_d = float(np.mean(g2_ds)) if g2_ds else np.nan
                if np.isfinite(g2_d):
                    g2_top5_dists.append(g2_d)

                if row.place_nolib >= 2 and r.bl_rank == 1:
                    beaten_p1_dists.append(d)
                    if np.isfinite(g2_d):
                        g2_beaten_p1_dists.append(g2_d)
                    ui = _unique_dag_intensity(dag_a, dag_r, sp_list)
                    if np.isfinite(ui["ans_only"]):
                        beaten_unique_int.append(ui)
                    per_mol_beaten.append(
                        {
                            "molecule_id": mid,
                            "neutral_mass": round(float(row.neutral_mass), 1),
                            "n_rings": int(row.n_rings),
                            "fsp3": round(float(row.fsp3), 2),
                            "place_nolib": int(row.place_nolib),
                            "ans_nodes": dag_a.n_nodes,
                            "rival_nodes": dag_r.n_nodes,
                            "formula_jacc": round(d["formula_jaccard_dist"], 4),
                            "formula_depth_jacc": round(d["formula_depth_jaccard_dist"], 4),
                            "formula_mult_cos": round(d["formula_mult_cosine_dist"], 4),
                            "edge_pathway_cos": round(d["edge_pathway_cosine_dist"], 4),
                            "ans_only_int": round(ui["ans_only"], 4) if np.isfinite(ui["ans_only"]) else None,
                            "rival_only_int": round(ui["rival_only"], 4) if np.isfinite(ui["rival_only"]) else None,
                            "glacier_v2_cos_dist": round(g2_d, 4) if np.isfinite(g2_d) else None,
                        }
                    )

        def _agg(lst: list[dict[str, float]]) -> dict[str, float]:
            if not lst:
                return {}
            keys_ = list(lst[0].keys())
            return {k: round(float(np.mean([x[k] for x in lst])), 4) for k in keys_}

        sep_results[cfg_name] = {
            "n_top5_pairs": len(all_top5_dists),
            "top5_mean_dist": _agg(all_top5_dists),
            "n_beaten_p1_pairs": len(beaten_p1_dists),
            "beaten_p1_mean_dist": _agg(beaten_p1_dists),
            "beaten_p1_unique_intensity": _agg(beaten_unique_int),
            "glacier_v2_top5_cos_dist": round(float(np.mean(g2_top5_dists)), 4) if g2_top5_dists else None,
            "glacier_v2_beaten_p1_cos_dist": round(float(np.mean(g2_beaten_p1_dists)), 4) if g2_beaten_p1_dists else None,
            "beaten_p1_details": per_mol_beaten,
        }
        t5 = sep_results[cfg_name]["top5_mean_dist"]
        bp = sep_results[cfg_name]["beaten_p1_mean_dist"]
        ui_agg = sep_results[cfg_name]["beaten_p1_unique_intensity"]
        print(
            f"  {cfg_name:12s}: top5(n={len(all_top5_dists)}) f_jacc={t5.get('formula_jaccard_dist'):.3f} "
            f"fd_jacc={t5.get('formula_depth_jaccard_dist'):.3f} mult_cos={t5.get('formula_mult_cosine_dist'):.3f} "
            f"edge_cos={t5.get('edge_pathway_cosine_dist'):.3f} | "
            f"beaten_p1(n={len(beaten_p1_dists)}) edge_cos={bp.get('edge_pathway_cosine_dist'):.3f} "
            f"ans_only_int={ui_agg.get('ans_only'):.4f} vs rival_only={ui_agg.get('rival_only'):.4f} | "
            f"GLACIERv2_cos_dist={sep_results[cfg_name]['glacier_v2_beaten_p1_cos_dist']}"
        )

    record = {
        "benchmark_meta": {
            "n_enveda_cho_total_dev04": int(len(cho_all)),
            "n_benchmark_mols": int(len(sel20)),
            "n_beaten_in_benchmark": int((sel20["place_nolib"] >= 2).sum()),
            "n_heavy_ge400_in_benchmark": int((sel20["neutral_mass"] >= 400).sum()),
            "n_unique_k100_smiles": int(len(k100_smiles)),
            "n_unique_k40_smiles": int(len(k40_smiles)),
            "total_runtime_s": round(time.perf_counter() - t_start, 2),
            "selected_molecules": sel20[
                ["molecule_id", "fold", "neutral_mass", "n_heavy", "n_bonds", "n_rings", "fsp3", "place_nolib", "polarity"]
            ].to_dict(orient="records"),
        },
        "latency_and_explosion": latency_summary,
        "peak_coverage": cov_results,
        "regioisomer_separability": sep_results,
    }

    out_json = OUT_DIR / "benchmark_record.json"
    out_json.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote complete benchmark record to {out_json} in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
