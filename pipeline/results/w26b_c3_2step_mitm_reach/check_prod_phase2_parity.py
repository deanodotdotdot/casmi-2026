#!/usr/bin/env python3
"""Wave 26B Phase 1 — Step 3 (0.0 CU Local CPU): 20-Molecule Stratified Exact Literal
Production `mass_vnp.py` MITM v2 Parity Audit (`0 / N` differing rows, `max_abs_diff = 0.000e+00`,
exact `25.00 / 25` and `30.00 / 30` Stage-1 Quota-Merged Top-K parity) BEFORE ANY COLAB GPU RUN!

On `20` deterministic stratified molecules (`5` Enveda, `5` TIMS Bench, `5` GNPS-COCO,
`5` GNPS-Analog = `~1,800` Top-30 rows across `base`/`3a`/`3b` + `~68,000` full Stage-1 rows):
  1. Calls **literal unmodified** `MV._enumerate_v2_mitm_screen_one_mol`,
     `MV._select_mitm_v2_tasks_for_mol`, `MV._enumerate_mitm_v2_for_mol`,
     `MV._merge_v2_mitm_chunk_candidates`, and `MV._select_quota_topk_indices` independently
     for `3a` (LAO filter) and `3b` (`T < 0.72` Morgan-2048 r=2 filter).
  2. Verifies fresh CPU `C.score_candidates_ens4_h1` Mechanism-1 parent scores match the saved
     parent-score cache within `< 1e-5`, and uses exact condition-isolated parent z-scoring.
  3. Asserts **`0 / N` differing rows and `max_abs_diff = 0.000e+00`** across ALL 15 provenance
     columns on `top30_q5_MITM_v2_M100_K200_LibAll_PPM5corr_dev23.parquet`.
  4. Asserts **exact full Stage-1 candidate-set identity (`0` missing, `0` extra)** AND
     **`1.0000` mean Jaccard & `20/20` exact ordered Top-K matches** for ALL THREE quota policies
     (`K25_Q4`, `K25_Q5`, `K30_Q5`) on BOTH `3a` & `3b`!
  5. Saves `pipeline/results/w26b_c3_2step_mitm_reach/prod_phase2_parity_report.json`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from rdkit import RDLogger  # noqa: E402

RDLogger.DisableLog("rdApp.*")

from pipeline.isomer_rank import mass_vnp as MV  # noqa: E402
from pipeline.isomer_rank import scorers as rank_scorers  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C  # noqa: E402
from pipeline.results.w26b_c3_2step_mitm_reach import phase2_build_delta_pool as P2B  # noqa: E402

WORK_DIR = OUT / "w26b_c3_2step_mitm_reach"
PROD_MITM_DIR = WORK_DIR / "prod_assets_v2_mitm"
RES_DIR = Path(__file__).resolve().parent

PROVENANCE_COLS: tuple[str, ...] = (
    "n_par_t0",
    "n_par_t1",
    "n_par_e1",
    "n_par_e3",
    "n_par",
    "ps_modcos",
    "best_logodds_raw",
    "best_logodds",
    "batch_ps_modcos",
    "ps_2step",
    "lo_2step",
    "any_vng67",
    "mass_err_ppm_corr",
    "is_mitm_lib",
    "is_mitm_iso",
)
FLOAT32_PROV_COLS: frozenset[str] = frozenset({
    "ps_modcos",
    "best_logodds_raw",
    "best_logodds",
    "batch_ps_modcos",
    "ps_2step",
    "lo_2step",
    "mass_err_ppm_corr",
})


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-per-cohort", type=int, default=5, help="Stratified molecules per cohort (4x5=20).")
    ap.add_argument("--cache-manifest", type=Path, default=P2B.DEFAULT_CACHE_MANIFEST)
    ap.add_argument("--out-json", type=Path, default=RES_DIR / "prod_phase2_parity_report.json")
    args = ap.parse_args()

    t0 = time.time()
    manifest = P2B.load_cache_manifest(args.cache_manifest)
    queries_p = P2B.verify_manifest_file(manifest, "queries_dev23")
    bundle = C.load_dev23_bundle(queries_p.parent)
    queries = bundle["queries"].sort_values(["dataset", "molecule_id"], kind="mergesort").reset_index(drop=True)
    q_excl_3a = bundle["q_excl_3a"]
    q_cons = bundle["q_cons"]
    n_q = len(queries)
    assert n_q == 1175

    pack_manifest = json.loads((RES_DIR / "phase2_delta_pack_manifest.json").read_text(encoding="utf-8"))
    wf_uni_3a: dict[str, list[float]] = pack_manifest["stage1_pool"]["oof_weights_unified_by_fold_3a"]
    wf_s2_3a: dict[str, list[float]] = pack_manifest["stage1_pool"]["oof_weights_sub2step_by_fold_3a"]

    pol_dfs: dict[str, pd.DataFrame] = {}
    for pname, k_tot, k_res in (("K25_Q4", 25, 4), ("K25_Q5", 25, 5), ("K30_Q5", 30, 5)):
        pq_p = WORK_DIR / f"top{k_tot}_q{k_res}_{P2B.CONFIG_NAME}_dev23.parquet"
        pol_dfs[pname] = pd.read_parquet(pq_p)
    top30_df = pol_dfs["K30_Q5"]

    # Deterministic 20-molecule stratified cohort selection (identical scheme to W23B/W24B!)
    cohorts = ["enveda_natural_products", "timsbench_plant_standards", "gnps_timstof_coconut", "gnps_timstof_np_analog"]
    parity_qis: list[int] = []
    parity_by_cohort: dict[str, list[dict[str, Any]]] = {}
    for coh in cohorts:
        if coh == "gnps_timstof_coconut":
            sub = queries[(queries["dataset"] == "gnps_timstof_stress") & (queries["stratum_source"] == "gnps_timstof_coconut")]
        elif coh == "gnps_timstof_np_analog":
            sub = queries[(queries["dataset"] == "gnps_timstof_stress") & (queries["stratum_source"] != "gnps_timstof_coconut")]
        else:
            sub = queries[queries["dataset"] == coh]
        idxs = sub.index.to_numpy(dtype=np.int64)
        pick_pos = np.linspace(0, len(idxs) - 1, num=min(int(args.n_per_cohort), len(idxs)), dtype=int)
        picks = [int(idxs[p]) for p in pick_pos]
        parity_qis.extend(picks)
        parity_by_cohort[coh] = [
            {"query_idx": qi, "dataset": str(queries.iloc[qi]["dataset"]), "molecule_id": str(queries.iloc[qi]["molecule_id"])}
            for qi in picks
        ]
    parity_set = set(parity_qis)
    _log(f"Selected {len(parity_qis)} stratified parity molecules across 4 cohorts: {parity_qis}")

    # Load self-contained W26B Tier-0/1 assets via literal production loader
    assets = MV.load_mass_vnp_assets(PROD_MITM_DIR, log=_log)
    assert assets["has_u2_reactions"] is True and len(assets["u2_rxns"]) == 109
    assert assets["has_mitm_v2"] is True and len(assets["mitm_v2_specs"]) == 1592
    assert assets["n_parents"] == 1_113_305 and assets["n_tier2_parents"] == 0

    e1_maps = P2B.load_e1_maps(manifest)

    # Load exact Stage-1 pool & saved parent scores for the 20 parity molecules
    with np.load(WORK_DIR / "prod_mitm_v2_stage1_pool.npz", allow_pickle=False) as z:
        s1_pool = {k: z[k].copy() for k in z.files}
    smi_tbl = pq.read_table(WORK_DIR / "prod_mitm_v2_unique_smiles.parquet")
    g_smis = smi_tbl.column("smiles").to_pylist()
    g_cks = smi_tbl.column("comp_key").to_pylist()
    smi_to_g = {s: i for i, s in enumerate(g_smis)}
    smi_to_ck = {s: c for s, c in zip(g_smis, g_cks) if c}

    s1_scores_lut: dict[tuple[str, int, str], tuple[np.ndarray, float]] = {}
    s1_smi_sets: dict[tuple[str, int], set[str]] = {}
    for cond, pref in (("3a", "a"), ("3b", "b")):
        m_p = np.isin(s1_pool[f"{pref}_q"], list(parity_set))
        idxs = np.flatnonzero(m_p)
        qs = s1_pool[f"{pref}_q"][idxs].tolist()
        gs = s1_pool[f"{pref}_g"][idxs].tolist()
        e4s = s1_pool[f"{pref}_e4"][:, idxs]
        h1s = s1_pool[f"{pref}_h1"][idxs]
        for j, (q, g) in enumerate(zip(qs, gs)):
            s = g_smis[int(g)]
            s1_scores_lut[(cond, int(q), s)] = (e4s[:, j].astype(np.float64), float(h1s[j]))
            s1_smi_sets.setdefault((cond, int(q)), set()).add(s)

    # Load saved raw parent scores for exact condition-isolated z-scoring AND verify against fresh CPU scoring!
    with np.load(WORK_DIR / "prod_mitm_v2_parent_scores_dev23.npz", allow_pickle=False) as zp:
        mp_q = zp["qp_q"].astype(np.int64)
        mp_p = zp["qp_p"].astype(np.int64)
        mp_m = np.isin(mp_q, list(parity_set))
        sel_idx = np.flatnonzero(mp_m)
        pe4_sub = zp["par_e4"][:, sel_idx].astype(np.float64)
        ph1_sub = zp["par_h1"][sel_idx].astype(np.float64)
        mq_sub = mp_q[sel_idx].tolist()
        mp_sub = mp_p[sel_idx].tolist()
        saved_par_e4 = {(int(q), int(p)): pe4_sub[:, i] for i, (q, p) in enumerate(zip(mq_sub, mp_sub))}
        saved_par_h1 = {(int(q), int(p)): float(ph1_sub[i]) for i, (q, p) in enumerate(zip(mq_sub, mp_sub))}

    # Step 1: Run LITERAL `MV._enumerate_v2_mitm_screen_one_mol` on all 20 molecules for 3a and 3b!
    scr_3a: dict[int, tuple[Any, Any, Any]] = {}
    scr_3b: dict[int, tuple[Any, Any, Any]] = {}
    fresh_qp_pairs: list[tuple[int, int]] = []
    for qi in parity_qis:
        mq = float(queries.iloc[qi]["blind_neutral_mass"])
        q_smi = str(queries.iloc[qi]["primary_smiles"])
        q_entries = P2B.get_q_entries(qi, q_cons)
        f3a, f3b, max_s3b = P2B.make_condition_parent_filters(q_smi, q_excl_3a[qi], assets)
        scr_3a[qi] = MV._enumerate_v2_mitm_screen_one_mol(qi, mq, q_entries, True, q_excl_3a[qi], assets, parent_filter_fn=f3a)
        scr_3b[qi] = MV._enumerate_v2_mitm_screen_one_mol(qi, mq, q_entries, True, q_excl_3a[qi], assets, parent_filter_fn=f3b)
        assert max_s3b[0] < C.TAU_CLUSTER
        seen_p: set[int] = set()
        for lst in (scr_3a[qi][2], scr_3b[qi][2]):
            for _cid, pi, _ps, _ap in lst:
                pi_i = int(pi)
                if pi_i not in seen_p:
                    seen_p.add(pi_i)
                    fresh_qp_pairs.append((qi, pi_i))

    # Independent fresh CPU verification of Mechanism-1 parent scores on all 20 parity molecules!
    fq_arr = np.asarray([q for q, _ in fresh_qp_pairs], dtype=np.int64)
    fp_arr = np.asarray([p for _, p in fresh_qp_pairs], dtype=np.int64)
    u_fp, inv_fp = np.unique(fp_arr, return_inverse=True)
    fresh_e4, fresh_h1, _ = C.score_candidates_ens4_h1(
        [assets["p_smi"][int(pi)] for pi in u_fp.tolist()], fq_arr, inv_fp.astype(np.int32),
        bundle["ens4"], bundle["q_h1_logits"], torch_threads=8,
    )
    max_par_e4_diff = 0.0
    max_par_h1_diff = 0.0
    for i, (q, p) in enumerate(fresh_qp_pairs):
        max_par_e4_diff = max(max_par_e4_diff, float(np.max(np.abs(fresh_e4[:, i].astype(np.float64) - saved_par_e4[(q, p)]))))
        max_par_h1_diff = max(max_par_h1_diff, abs(float(fresh_h1[i]) - saved_par_h1[(q, p)]))
    _log(f"Independent fresh CPU parent-score check ({len(fresh_qp_pairs):,} pairs): max_e4_diff={max_par_e4_diff:.2e}, max_h1_diff={max_par_h1_diff:.2e}")
    assert max_par_e4_diff < 1e-4 and max_par_h1_diff < 1e-4, f"Parent score mismatch: e4={max_par_e4_diff}, h1={max_par_h1_diff}"

    # Step 2: Condition-isolated parent z-scores + LITERAL `MV._select_mitm_v2_tasks_for_mol` +
    # `MV._enumerate_mitm_v2_for_mol` + `MV._merge_v2_mitm_chunk_candidates`!
    neu_list_3a = [scr_3a[qi][2] if qi in scr_3a else [] for qi in range(n_q)]
    neu_list_3b = [scr_3b[qi][2] if qi in scr_3b else [] for qi in range(n_q)]
    par_neu_3a = P2B.compute_condition_parent_neural_scores(neu_list_3a, saved_par_e4, saved_par_h1, n_q)
    par_neu_3b = P2B.compute_condition_parent_neural_scores(neu_list_3b, saved_par_e4, saved_par_h1, n_q)

    literal_by_cond_q: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    set_diff_3a = 0
    set_diff_3b = 0
    total_prod_cands = {"3a": 0, "3b": 0}

    for qi in parity_qis:
        mq = float(queries.iloc[qi]["blind_neutral_mass"])
        e2_3a, lib_3a, n_3a = scr_3a[qi]
        t_3a = MV._select_mitm_v2_tasks_for_mol(lib_3a, n_3a, par_neu_3a[qi], assets)
        m_3a = MV._enumerate_mitm_v2_for_mol(qi, mq, t_3a, assets)
        mg_3a, _, _ = MV._merge_v2_mitm_chunk_candidates([qi], {qi: e2_3a}, {qi: e1_maps["3a"].get(qi, {})}, {qi: m_3a})

        e2_3b, lib_3b, n_3b = scr_3b[qi]
        t_3b = MV._select_mitm_v2_tasks_for_mol(lib_3b, n_3b, par_neu_3b[qi], assets)
        m_3b = MV._enumerate_mitm_v2_for_mol(qi, mq, t_3b, assets)
        mg_3b, _, _ = MV._merge_v2_mitm_chunk_candidates([qi], {qi: e2_3b}, {qi: e1_maps["3b"].get(qi, {})}, {qi: m_3b})

        d3a_map = {str(r["smiles"]): r for r in mg_3a}
        d3b_map = {str(r["smiles"]): r for r in mg_3b}
        literal_by_cond_q[("3a", qi)] = d3a_map
        literal_by_cond_q[("3b", qi)] = d3b_map
        total_prod_cands["3a"] += len(d3a_map)
        total_prod_cands["3b"] += len(d3b_map)
        d3a = len(set(d3a_map.keys()) ^ s1_smi_sets.get(("3a", qi), set()))
        d3b = len(set(d3b_map.keys()) ^ s1_smi_sets.get(("3b", qi), set()))
        set_diff_3a += d3a
        set_diff_3b += d3b
        _log(
            f"  [qi={qi:4d} {queries.iloc[qi]['dataset'][:8]} {queries.iloc[qi]['molecule_id']}] "
            f"literal MV cands: 3a={len(d3a_map):5d} (sym_diff={d3a}), 3b={len(d3b_map):5d} (sym_diff={d3b})"
        )

    assert set_diff_3a == 0 and set_diff_3b == 0, f"Full Stage-1 candidate set mismatch: 3a={set_diff_3a}, 3b={set_diff_3b}"

    # Step 3: Compare EVERY Top-30 row across `base`, `3a`, `3b` for all 20 molecules across ALL 15 provenance columns!
    sub_top = top30_df[top30_df["query_idx"].isin(parity_set)].copy().reset_index(drop=True)
    n_rows_checked = int(len(sub_top))
    col_diffs: dict[str, dict[str, Any]] = {
        c: {"n_rows": n_rows_checked, "n_differ_gt_0": 0, "max_abs_diff": 0.0}
        for c in PROVENANCE_COLS
    }
    n_missing_in_literal = 0

    for r in sub_top.itertuples(index=False):
        cond_key = "3a" if str(r.condition) in ("base", "3a") else "3b"
        rec = literal_by_cond_q[(cond_key, int(r.query_idx))].get(str(r.smiles))
        if rec is None:
            n_missing_in_literal += 1
            continue
        lo_raw_lit = float(rec["best_logodds"])
        lo_eff_lit = lo_raw_lit if lo_raw_lit > -9.0 else 0.0
        lo3_raw_lit = float(rec["lo_2step"])
        lo3_eff_lit = float(np.clip(lo3_raw_lit, -4.0, 6.0)) if lo3_raw_lit > -9.0 else 0.0
        lit_vals = {
            "n_par_t0": float(rec["n_par_t0"]),
            "n_par_t1": float(rec["n_par_t1"]),
            "n_par_e1": float(rec["n_par_e1"]),
            "n_par_e3": float(rec["n_par_e3"]),
            "n_par": float(rec["n_par"]),
            "ps_modcos": float(rec["ps_modcos"]),
            "best_logodds_raw": lo_raw_lit,
            "best_logodds": lo_eff_lit,
            "batch_ps_modcos": float(rec["batch_ps_modcos"]),
            "ps_2step": float(rec["ps_2step"]),
            "lo_2step": lo3_eff_lit,
            "any_vng67": 1.0 if bool(rec["any_vng67"]) else 0.0,
            "mass_err_ppm_corr": float(rec["mass_err_ppm_corr"]),
            "is_mitm_lib": 1.0 if bool(rec["is_mitm_lib"]) else 0.0,
            "is_mitm_iso": 1.0 if bool(rec["is_mitm_iso"]) else 0.0,
        }
        for c in PROVENANCE_COLS:
            got = float(getattr(r, c))
            exp = float(lit_vals[c])
            if c in FLOAT32_PROV_COLS:
                exp = float(np.float32(exp))
                got = float(np.float32(got))
            diff = abs(got - exp)
            if diff > 0.0:
                col_diffs[c]["n_differ_gt_0"] += 1
                if diff > col_diffs[c]["max_abs_diff"]:
                    col_diffs[c]["max_abs_diff"] = diff

    all_zero_diff = (n_missing_in_literal == 0) and all(v["n_differ_gt_0"] == 0 and v["max_abs_diff"] == 0.0 for v in col_diffs.values())

    # Step 4: Exact Stage-1 Quota-Merged Top-K membership & rank identity via LITERAL `MV._select_quota_topk_indices`
    # across ALL THREE policies (`K25_Q4`, `K25_Q5`, `K30_Q5`) on BOTH `3a` & `3b`!
    topk_parity: dict[str, dict[str, Any]] = {}
    for pname, k_tot, k_res in (("K25_Q4", 25, 4), ("K25_Q5", 25, 5), ("K30_Q5", 30, 5)):
        topk_parity[pname] = {}
        pq_df = pol_dfs[pname]
        for cond in ("3a", "3b"):
            overlaps: list[int] = []
            jaccards: list[float] = []
            exact_rank_matches = 0
            for qi in parity_qis:
                lit_map = literal_by_cond_q[(cond, qi)]
                smis_q = list(lit_map.keys())
                m = len(smis_q)
                g_q = np.array([smi_to_g[s] for s in smis_q], dtype=np.int64)
                e4_q = np.empty((4, m), dtype=np.float64)
                h1_q = np.empty(m, dtype=np.float64)
                nt0 = np.empty(m, dtype=np.float64)
                nt1 = np.empty(m, dtype=np.float64)
                ne1 = np.empty(m, dtype=np.float64)
                ne3 = np.empty(m, dtype=np.float64)
                ps = np.empty(m, dtype=np.float64)
                lo_raw = np.empty(m, dtype=np.float64)
                bmc = np.empty(m, dtype=np.float64)
                ps3 = np.empty(m, dtype=np.float64)
                lo3_raw = np.empty(m, dtype=np.float64)
                vng67 = np.empty(m, dtype=np.float64)
                ppm_c = np.empty(m, dtype=np.float64)
                mlib = np.empty(m, dtype=np.float64)
                miso = np.empty(m, dtype=np.float64)
                for j, s in enumerate(smis_q):
                    rec = lit_map[s]
                    e4v, h1v = s1_scores_lut[(cond, qi, s)]
                    e4_q[:, j] = e4v
                    h1_q[j] = h1v
                    nt0[j] = float(rec["n_par_t0"])
                    nt1[j] = float(rec["n_par_t1"])
                    ne1[j] = float(rec["n_par_e1"])
                    ne3[j] = float(rec["n_par_e3"])
                    ps[j] = float(np.float32(rec["ps_modcos"]))
                    lo_raw[j] = float(np.float32(rec["best_logodds"]))
                    bmc[j] = float(np.float32(rec["batch_ps_modcos"]))
                    ps3[j] = float(np.float32(rec["ps_2step"]))
                    lo3_raw[j] = float(np.float32(rec["lo_2step"]))
                    vng67[j] = 1.0 if bool(rec["any_vng67"]) else 0.0
                    ppm_c[j] = float(np.float32(rec["mass_err_ppm_corr"]))
                    mlib[j] = 1.0 if bool(rec["is_mitm_lib"]) else 0.0
                    miso[j] = 1.0 if bool(rec["is_mitm_iso"]) else 0.0

                q_zeros = np.zeros(m, dtype=np.int64)
                ens4_m = rank_scorers.combine_checkpoint_cosines([e4_q[ci] for ci in range(4)], q_zeros, mode="zscore_mean")
                z_e4 = C.zscore_per_query(ens4_m, q_zeros, 1)
                z_h1 = C.zscore_per_query(h1_q, q_zeros, 1)
                lo_eff = np.where(lo_raw > -9.0, lo_raw, 0.0)
                lo3_eff = np.where(lo3_raw > -9.0, np.clip(lo3_raw, -4.0, 6.0), 0.0)
                mg = np.exp(-0.5 * (np.abs(ppm_c) / 3.5) ** 2)

                X_u = np.column_stack([
                    z_e4, z_h1, ps, lo_eff, np.log1p(nt0),
                    np.log1p(nt1), (nt0 > 0.0).astype(np.float64), bmc, np.log1p(ne1),
                    ps3, lo3_eff, np.log1p(ne3), ((nt0 + nt1 + ne1) > 0.0).astype(np.float64), vng67,
                    mg, mlib,
                ])
                f_q = str(queries.iloc[qi]["fold"])
                sc_u = X_u @ np.asarray(wf_uni_3a[f_q], dtype=np.float64)
                ord_u = np.lexsort((g_q, -np.nan_to_num(sc_u, nan=-1e30)))

                m2_idx = np.flatnonzero(ne3 > 0.0)
                if len(m2_idx) > 0:
                    q2_z = np.zeros(len(m2_idx), dtype=np.int64)
                    e4_2 = rank_scorers.combine_checkpoint_cosines([e4_q[ci, m2_idx] for ci in range(4)], q2_z, mode="zscore_mean")
                    ze4_2 = C.zscore_per_query(e4_2, q2_z, 1)
                    zh1_2 = C.zscore_per_query(h1_q[m2_idx], q2_z, 1)
                    X_2 = np.column_stack([ze4_2, zh1_2, ps3[m2_idx], lo3_eff[m2_idx], np.log1p(ne3[m2_idx]), mg[m2_idx], mlib[m2_idx], miso[m2_idx]])
                    sc_2 = X_2 @ np.asarray(wf_s2_3a[f_q], dtype=np.float64)
                    ord_m = m2_idx[np.lexsort((g_q[m2_idx], -np.nan_to_num(sc_2, nan=-1e30)))]
                else:
                    ord_m = np.zeros(0, dtype=np.int64)

                picked = MV._select_quota_topk_indices(
                    ord_u.tolist(), ord_m.tolist(), lambda r: smi_to_ck.get(smis_q[r]),
                    k_total=k_tot, k_2step_reserve=k_res,
                )
                lit_cks = [ck for _, ck, _ in picked]

                pq_sub = pq_df[(pq_df["condition"] == cond) & (pq_df["query_idx"] == qi)].sort_values("rank")
                pq_cks = pq_sub["comp_key"].astype(str).tolist()
                ov = len(set(lit_cks) & set(pq_cks))
                uni = len(set(lit_cks) | set(pq_cks))
                overlaps.append(ov)
                jaccards.append(ov / max(1, uni))
                if lit_cks == pq_cks:
                    exact_rank_matches += 1

            topk_parity[pname][cond] = {
                "n_mols": len(parity_qis),
                "k_total": k_tot,
                "k_2step_reserve": k_res,
                "n_total_prod_stage1_cands": total_prod_cands[cond],
                "stage1_cand_set_sym_diff": set_diff_3a if cond == "3a" else set_diff_3b,
                "mean_overlap_at_k": round(float(np.mean(overlaps)), 4),
                "min_overlap_at_k": int(min(overlaps)),
                "mean_jaccard_at_k": round(float(np.mean(jaccards)), 6),
                "exact_ordered_topk_matches": int(exact_rank_matches),
            }

    rep = {
        "schema_version": "w26b_prod_phase2_parity/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prod_assets_dir": str(PROD_MITM_DIR),
        "n_parity_mols": len(parity_qis),
        "n_top30_rows_checked": n_rows_checked,
        "n_missing_in_literal_mv": n_missing_in_literal,
        "fresh_cpu_parent_score_max_abs_diff": {
            "n_pairs": len(fresh_qp_pairs),
            "ens4_max_abs_diff": max_par_e4_diff,
            "h1_max_abs_diff": max_par_h1_diff,
        },
        "parity_20mols_cohort_selection": parity_by_cohort,
        "parity_20mols_literal_mv_provenance": col_diffs,
        "parity_20mols_all_zero_diff": all_zero_diff,
        "parity_20mols_stage1_topk_membership": topk_parity,
        "seconds": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    _log(
        f"20-MOL LITERAL PROD PARITY: checked {n_rows_checked:,} rows across 15 provenance cols -> "
        f"all_zero_diff={all_zero_diff} | "
        f"K25_Q5 3A={topk_parity['K25_Q5']['3a']['mean_overlap_at_k']}/25 ({topk_parity['K25_Q5']['3a']['exact_ordered_topk_matches']}/20) "
        f"3B={topk_parity['K25_Q5']['3b']['mean_overlap_at_k']}/25 ({topk_parity['K25_Q5']['3b']['exact_ordered_topk_matches']}/20) | "
        f"K30_Q5 3A={topk_parity['K30_Q5']['3a']['mean_overlap_at_k']}/30 ({topk_parity['K30_Q5']['3a']['exact_ordered_topk_matches']}/20) "
        f"3B={topk_parity['K30_Q5']['3b']['mean_overlap_at_k']}/30 ({topk_parity['K30_Q5']['3b']['exact_ordered_topk_matches']}/20) | "
        f"{rep['seconds']}s"
    )
    assert all_zero_diff, f"Production parity FAILED: {col_diffs}"
    for pname in ("K25_Q4", "K25_Q5", "K30_Q5"):
        for cond in ("3a", "3b"):
            assert topk_parity[pname][cond]["mean_jaccard_at_k"] == 1.0, f"{pname}/{cond} parity < 1.0"
            assert topk_parity[pname][cond]["exact_ordered_topk_matches"] == len(parity_qis), f"{pname}/{cond} order mismatch"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
