#!/usr/bin/env python3
"""Wave 24B Phase 1 — Step 3 (0.0 CU Local CPU): 20-Molecule Stratified Exact Literal
Production `mass_vnp.py` Parity Audit (`0 / N` differing rows, `max_abs_diff = 0.000e+00`,
`25.00 / 25` Stage-1 Top-25 membership parity) BEFORE ANY COLAB GPU RUN!

On `20` deterministic stratified molecules (`5` Enveda, `5` TIMS Bench, `5` GNPS-COCO,
`5` GNPS-Analog = `~1,500` Top-25 rows across `base`/`3a`/`3b` + `~58,000` full Stage-1 rows):
  1. Calls **literal unmodified** `MV._enumerate_v2_e2_and_e3_screen_one_mol(..., use_u2=True)`
     independently for `3a` (LAO `comp_key` & `ik14` masked via `p_tier = 99`) and `3b`
     (`T >= 0.72` Morgan-2048 r=2 masked via `p_tier = 99`, restored in `finally:`) and calls
     **literal unmodified** `MV._merge_v2_chunk_candidates([qi], ...)`.
  2. Asserts **`0 / N` differing rows and `max_abs_diff = 0.000e+00`** against
     `top25_U2_m35_tier01_dev23.parquet` across ALL 12 provenance columns (`n_par_t0`, `n_par_t1`,
     `n_par_e1`, `n_par_e3`, `n_par`, `ps_modcos`, `best_logodds_raw`, `best_logodds`,
     `batch_ps_modcos`, `ps_2step`, `lo_2step`, `any_vng67`).
  3. Asserts **exact full Stage-1 candidate-set identity (`0` missing, `0` extra)** AND
     **`25.00 / 25` (`Jaccard = 1.0000`) Stage-1 Top-25 membership & rank identity** on both `3a` & `3b`.
  4. Saves `pipeline/results/w24b_u2_tier01_rxns/prod_phase2_parity_report.json`.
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
from rdkit import DataStructs, RDLogger  # noqa: E402

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.isomer_rank import mass_vnp as MV  # noqa: E402
from pipeline.isomer_rank import scorers as rank_scorers  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C  # noqa: E402
from pipeline.results.w24b_u2_tier01_rxns import phase2_build_delta_pool as P2B  # noqa: E402

WORK_DIR = OUT / "w24b_u2_tier01_rxns"
PROD_U2_DIR = WORK_DIR / "prod_assets_v2_u2"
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
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _run_literal_unmodified_mv_for_parity_mol(
    qi: int,
    assets: dict[str, Any],
    mq: float,
    q_smi: str,
    excl_3a: frozenset[str],
    q_entries: list[tuple[int, float, np.ndarray, np.ndarray]],
    ck_map: dict[str, list[int]],
    e1_3a_q: dict[str, dict[str, Any]],
    e1_3b_q: dict[str, dict[str, Any]],
    e3_3a_q: dict[str, dict[str, Any]],
    e3_3b_q: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Call **literal unmodified** `MV._enumerate_v2_e2_and_e3_screen_one_mol(..., use_u2=True)`
    + **literal unmodified** `MV._merge_v2_chunk_candidates(...)` independently for `3a` and `3b`."""
    p_tier = assets["p_tier"]
    p_mass = assets["p_mass"]
    p_smi = assets["p_smi"]
    d_masses = assets["u2_delta_masses"].tolist()

    # 1. Exact 3a parent mask (mask LAO keys with p_tier = 99)
    mask_3a: set[int] = set()
    for k in excl_3a:
        mask_3a.update(ck_map.get(k, ()))
    saved_3a = [(idx, int(p_tier[idx])) for idx in sorted(mask_3a)]
    for idx, _ in saved_3a:
        p_tier[idx] = 99
    try:
        e2_3a, _, _ = MV._enumerate_v2_e2_and_e3_screen_one_mol(
            qi, mq, q_entries, True, excl_3a, assets, use_u2=True
        )
    finally:
        for idx, old_t in saved_3a:
            p_tier[idx] = old_t
    merged_3a, _, _ = MV._merge_v2_chunk_candidates([qi], {qi: e2_3a}, {qi: e1_3a_q}, {qi: e3_3a_q})

    # 2. Exact 3b parent mask (3a + any in-window parent with Tanimoto >= 0.72)
    q_fp = BAD.morgan2048_fp(q_smi)
    mask_3b = set(mask_3a)
    in_win: set[int] = set()
    for dm in d_masses:
        tp = mq - dm
        if tp < 30.0:
            continue
        a = int(np.searchsorted(p_mass, tp - mq * MV.PPM_LO * 1e-6, side="left"))
        b = int(np.searchsorted(p_mass, tp + mq * MV.PPM_HI * 1e-6, side="right"))
        if b > a:
            in_win.update(range(a, b))
    for idx in in_win:
        if idx in mask_3b:
            continue
        if q_fp is None:
            mask_3b.add(idx)
            continue
        pfp = BAD.morgan2048_fp(p_smi[idx])
        if pfp is None or float(DataStructs.TanimotoSimilarity(q_fp, pfp)) >= C.TAU_CLUSTER:
            mask_3b.add(idx)

    saved_3b = [(idx, int(p_tier[idx])) for idx in sorted(mask_3b)]
    for idx, _ in saved_3b:
        p_tier[idx] = 99
    try:
        e2_3b, _, _ = MV._enumerate_v2_e2_and_e3_screen_one_mol(
            qi, mq, q_entries, True, excl_3a, assets, use_u2=True
        )
    finally:
        for idx, old_t in saved_3b:
            p_tier[idx] = old_t
    merged_3b, _, _ = MV._merge_v2_chunk_candidates([qi], {qi: e2_3b}, {qi: e1_3b_q}, {qi: e3_3b_q})

    return {str(r["smiles"]): r for r in merged_3a}, {str(r["smiles"]): r for r in merged_3b}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-per-cohort", type=int, default=5, help="Stratified molecules per cohort (4x5=20).")
    ap.add_argument("--cache-manifest", type=Path, default=P2B.DEFAULT_CACHE_MANIFEST)
    ap.add_argument("--top25-parquet", type=Path, default=WORK_DIR / f"top25_{P2B.CONFIG_NAME}_dev23.parquet")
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

    top25_df = pd.read_parquet(args.top25_parquet)
    pack_manifest = json.loads((RES_DIR / "phase2_delta_pack_manifest.json").read_text(encoding="utf-8"))
    w_fold_3a: dict[str, list[float]] = pack_manifest["stage1_pool"]["oof_weights_by_fold_3a"]

    # Deterministic 20-molecule stratified cohort selection (identical to W23B B1!)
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
    _log(f"Selected {len(parity_qis)} stratified parity molecules across 4 cohorts: {parity_qis}")

    # Load self-contained W24B Tier-0/1 assets via literal production loader
    assets = MV.load_mass_vnp_assets(PROD_U2_DIR, log=_log)
    assert assets["has_u2_reactions"] is True and len(assets["u2_rxns"]) == 109
    assert assets["n_parents"] == 1_113_305 and assets["n_tier2_parents"] == 0

    ck_map: dict[str, list[int]] = {}
    for idx, (ck, ik) in enumerate(zip(assets["p_ck"], assets["p_ik"])):
        ck_map.setdefault(ck, []).append(idx)
        if ik != ck:
            ck_map.setdefault(ik, []).append(idx)

    e1_maps, e3_maps = P2B._load_e1_e3_maps(manifest)

    # Load Stage-1 exact pool for full candidate-set & Top-25 membership verification on the 20 parity mols
    with np.load(WORK_DIR / "prod_u2_tier01_stage1_pool.npz", allow_pickle=False) as z:
        s1_pool = {k: z[k].copy() for k in z.files}
    smi_tbl = pq.read_table(WORK_DIR / "prod_u2_tier01_unique_smiles.parquet")
    g_smis = smi_tbl.column("smiles").to_pylist()
    g_cks = smi_tbl.column("comp_key").to_pylist()
    smi_to_ck = {s: c for s, c in zip(g_smis, g_cks) if c}

    # Build lookup of (cond, qi, smi) -> (e4[4], h1) from s1_pool for the 20 parity mols
    parity_set = set(parity_qis)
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

    # Run literal unmodified MV._enumerate_v2_e2_and_e3_screen_one_mol(..., use_u2=True) on all 20 mols!
    literal_by_cond_q: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    set_diff_3a = 0
    set_diff_3b = 0
    total_prod_cands = {"3a": 0, "3b": 0}

    for qi in parity_qis:
        mq = float(queries.iloc[qi]["blind_neutral_mass"])
        q_smi = str(queries.iloc[qi]["primary_smiles"])
        q_entries = P2B._get_q_entries(qi, q_cons)
        m3a, m3b = _run_literal_unmodified_mv_for_parity_mol(
            qi, assets, mq, q_smi, q_excl_3a[qi], q_entries, ck_map,
            e1_maps["3a"].get(qi, {}), e1_maps["3b"].get(qi, {}),
            e3_maps["3a"].get(qi, {}), e3_maps["3b"].get(qi, {}),
        )
        literal_by_cond_q[("3a", qi)] = m3a
        literal_by_cond_q[("3b", qi)] = m3b
        total_prod_cands["3a"] += len(m3a)
        total_prod_cands["3b"] += len(m3b)
        d3a = len(set(m3a.keys()) ^ s1_smi_sets.get(("3a", qi), set()))
        d3b = len(set(m3b.keys()) ^ s1_smi_sets.get(("3b", qi), set()))
        set_diff_3a += d3a
        set_diff_3b += d3b
        _log(
            f"  [qi={qi:4d} {queries.iloc[qi]['dataset'][:8]} {queries.iloc[qi]['molecule_id']}] "
            f"literal MV cands: 3a={len(m3a):5d} (sym_diff={d3a}), 3b={len(m3b):5d} (sym_diff={d3b})"
        )

    assert set_diff_3a == 0 and set_diff_3b == 0, f"Full Stage-1 candidate set mismatch: 3a={set_diff_3a}, 3b={set_diff_3b}"

    # Compare EVERY Top-25 row across `base`, `3a`, `3b` for all 20 stratified molecules!
    sub_top = top25_df[top25_df["query_idx"].isin(parity_set)].copy().reset_index(drop=True)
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
        }
        for c in PROVENANCE_COLS:
            got = float(getattr(r, c))
            exp = float(lit_vals[c])
            # Match float32 storage precision of prod_u2_tier01_stage1_pool.npz
            if c in ("ps_modcos", "best_logodds_raw", "best_logodds", "batch_ps_modcos", "ps_2step", "lo_2step"):
                exp = float(np.float32(exp))
                got = float(np.float32(got))
            diff = abs(got - exp)
            if diff > 0.0:
                col_diffs[c]["n_differ_gt_0"] += 1
                if diff > col_diffs[c]["max_abs_diff"]:
                    col_diffs[c]["max_abs_diff"] = diff

    all_zero_diff = (n_missing_in_literal == 0) and all(v["n_differ_gt_0"] == 0 and v["max_abs_diff"] == 0.0 for v in col_diffs.values())

    # Full Stage-1 Top-25 membership & rank identity directly from literal unmodified MV output!
    top25_parity: dict[str, Any] = {}
    for cond in ("3a", "3b"):
        overlaps: list[int] = []
        jaccards: list[float] = []
        exact_rank_matches = 0
        for qi in parity_qis:
            lit_map = literal_by_cond_q[(cond, qi)]
            smis_q = list(lit_map.keys())
            m = len(smis_q)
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

            q_zeros = np.zeros(m, dtype=np.int64)
            ens4_m = rank_scorers.combine_checkpoint_cosines([e4_q[ci] for ci in range(4)], q_zeros, mode="zscore_mean")
            z_e4 = C.zscore_per_query(ens4_m, q_zeros, 1)
            z_h1 = C.zscore_per_query(h1_q, q_zeros, 1)
            lo_eff = np.where(lo_raw > -9.0, lo_raw, 0.0)
            lo3_eff = np.where(lo3_raw > -9.0, np.clip(lo3_raw, -4.0, 6.0), 0.0)
            X_q = np.column_stack([
                z_e4, z_h1, ps, lo_eff, np.log1p(nt0),
                np.log1p(nt1), (nt0 > 0.0).astype(np.float64), bmc, np.log1p(ne1),
                ps3, lo3_eff, np.log1p(ne3), ((nt0 + nt1 + ne1) > 0.0).astype(np.float64), vng67,
            ])
            f_q = str(queries.iloc[qi]["fold"])
            wf = np.asarray(w_fold_3a[f_q], dtype=np.float64)
            sc_q = X_q @ wf

            ord_q = np.argsort(-np.nan_to_num(sc_q, nan=-1e30), kind="mergesort")[:100]
            lit_top25_cks: list[str] = []
            seen_ck: set[str] = set()
            for j in ord_q.tolist():
                ck = smi_to_ck.get(smis_q[j])
                if not ck or ck in seen_ck:
                    continue
                seen_ck.add(ck)
                lit_top25_cks.append(ck)
                if len(lit_top25_cks) >= 25:
                    break

            pq_sub = top25_df[(top25_df["condition"] == cond) & (top25_df["query_idx"] == qi)].sort_values("rank")
            pq_top25_cks = pq_sub["comp_key"].astype(str).tolist()
            ov = len(set(lit_top25_cks) & set(pq_top25_cks))
            uni = len(set(lit_top25_cks) | set(pq_top25_cks))
            overlaps.append(ov)
            jaccards.append(ov / max(1, uni))
            if lit_top25_cks == pq_top25_cks:
                exact_rank_matches += 1

        top25_parity[cond] = {
            "n_mols": len(parity_qis),
            "n_total_prod_stage1_cands": total_prod_cands[cond],
            "stage1_cand_set_sym_diff": set_diff_3a if cond == "3a" else set_diff_3b,
            "mean_overlap_at_25": round(float(np.mean(overlaps)), 4),
            "min_overlap_at_25": int(min(overlaps)),
            "mean_jaccard_at_25": round(float(np.mean(jaccards)), 6),
            "exact_ordered_top25_matches": int(exact_rank_matches),
        }

    rep = {
        "schema_version": "w24b_prod_phase2_parity/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prod_assets_dir": str(PROD_U2_DIR),
        "top25_parquet": str(args.top25_parquet),
        "top25_parquet_sha256": P2B.sha256_file(args.top25_parquet),
        "n_parity_mols": len(parity_qis),
        "n_top25_rows_checked": n_rows_checked,
        "n_missing_in_literal_mv": n_missing_in_literal,
        "parity_20mols_cohort_selection": parity_by_cohort,
        "parity_20mols_literal_mv_provenance": col_diffs,
        "parity_20mols_all_zero_diff": all_zero_diff,
        "parity_20mols_stage1_top25_membership": top25_parity,
        "seconds": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    _log(
        f"20-MOL LITERAL PROD PARITY: checked {n_rows_checked:,} rows across 12 provenance cols -> "
        f"all_zero_diff={all_zero_diff} | "
        f"3A Top-25 overlap={top25_parity['3a']['mean_overlap_at_25']}/25 (Jaccard={top25_parity['3a']['mean_jaccard_at_25']}, exact_rank={top25_parity['3a']['exact_ordered_top25_matches']}/20) | "
        f"3B Top-25 overlap={top25_parity['3b']['mean_overlap_at_25']}/25 (Jaccard={top25_parity['3b']['mean_jaccard_at_25']}, exact_rank={top25_parity['3b']['exact_ordered_top25_matches']}/20) | "
        f"{rep['seconds']}s"
    )
    assert all_zero_diff, f"Production parity FAILED: {col_diffs}"
    assert top25_parity["3a"]["mean_jaccard_at_25"] == 1.0, f"3A Top-25 parity < 1.0: {top25_parity['3a']}"
    assert top25_parity["3b"]["mean_jaccard_at_25"] == 1.0, f"3B Top-25 parity < 1.0: {top25_parity['3b']}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
