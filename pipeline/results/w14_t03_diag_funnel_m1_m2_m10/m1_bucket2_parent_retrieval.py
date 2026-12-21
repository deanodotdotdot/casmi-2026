"""W14 T03 M1 Bucket 2 — Cluster-Out Parent Retrieval Rank Audit under `modcos + neutral-loss shift`.

Adapts PG-06 Bucket 2 with strict Tier 3B cluster exclusion (`tau_cluster=0.72` Morgan-2048 Tanimoto
via `boardsim_ac_data.compute_congener_exclusions`) on both `np_0_4` and the 1,701-molecule
`timstof_np_expanded` primary pool.

Outputs:
  - `pipeline/results/w14_t03_diag_funnel_m1_m2_m10/m1_bucket2_parent_retrieval_rank.json`
"""
from __future__ import annotations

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

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import dev04_cube as DC
from pipeline.formula_to_isomer import predicted_parent_index as PPI
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR, TOL_DA
from pipeline.isomer_rank.library_match import COMPATIBLE_ADDUCTS, read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS
from pipeline.results.w14_t03_diag_funnel_m1_m2_m10 import m1_common as C


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _rank_bucket(rank: int | None) -> str:
    if rank is None:
        return "no_visible_spectrum"
    if rank <= 25:
        return "top_25"
    if rank <= 100:
        return "rank_26_100"
    if rank <= 500:
        return "rank_101_500"
    return "rank_gt_500"


def _top2_condB_formulas() -> dict[str, list[int]]:
    cdir = DC.resolve_cube_dir()
    df = pq.read_table(
        cdir / "base_candidates.parquet",
        columns=["molecule_id", "formula_key", "formula_llr_fix3", "is_answer"],
    ).to_pandas()
    df["molecule_id"] = df["molecule_id"].astype(str)
    out: dict[str, list[int]] = {}
    for mid, g in df.groupby("molecule_id", sort=False):
        gb = g[~g["is_answer"].astype(bool)]
        src = gb if not gb.empty else g
        s = src.groupby("formula_key", sort=False)["formula_llr_fix3"].max().sort_values(ascending=False)
        out[str(mid)] = [int(x) for x in s.index[:2]]
    return out


def _score_direct_coco_parent(
    q_slices: list[tuple[int, float, np.ndarray, np.ndarray]],
    pidx: PPI.PredictedParentIndex,
    prows: list[int],
) -> tuple[float, int, bool]:
    best_mc, best_mp = 0.0, 0
    has_pol = False
    for prow in prows:
        ppol = int(pidx.polarity[prow])
        s0, s1 = int(pidx.spec_starts[prow]), int(pidx.spec_ends[prow])
        pmz = np.asarray(pidx.mz_flat[s0:s1], dtype=np.float64)
        pit = np.asarray(pidx.it_flat[s0:s1], dtype=np.float64)
        ppr = float(pidx.precursor_mz[prow])
        for qp, qpr, qmz, qit in q_slices:
            if qp != ppol:
                continue
            has_pol = True
            dmz = qpr - ppr
            mc, mp = VNG._modified_cosine_one(qmz, qit, qpr, pmz, pit, ppr, dmz, TOL_DA, BELOW_PRECURSOR)
            mc_f, mp_i = float(mc), int(mp)
            if mc_f > best_mc or (mc_f == best_mc and mp_i > best_mp):
                best_mc, best_mp = mc_f, mp_i
    return best_mc, best_mp, has_pol


def _score_direct_ref_parent(
    mi: int,
    q_sis: list[int],
    spectra: dict[str, Any],
    ref: Reference,
    ref_kidx: int,
    hidden_set: set[int],
) -> tuple[float, int, bool]:
    if ref_kidx < 0:
        return 0.0, 0, False
    qprec = spectra["precursor_mz"]
    qoff = spectra["off"]
    qmz_all = spectra["mz"]
    qit_all = spectra["it"]
    qadd = spectra["adduct"]

    best_mc, best_mp = 0.0, 0
    has_vis = False
    for si in q_sis:
        lo, hi = int(qoff[si]), int(qoff[si + 1])
        if hi <= lo:
            continue
        qmz = qmz_all[lo:hi]
        qit = qit_all[lo:hi]
        qpr = float(qprec[si])
        a_str = str(qadd[si])
        acodes = []
        c1 = ref.adduct_code.get(a_str, -1)
        if c1 >= 0:
            acodes.append(c1)
        c2 = ref.adduct_code.get(COMPATIBLE_ADDUCTS.get(a_str, ""), -1)
        if c2 >= 0 and c2 != c1:
            acodes.append(c2)
        for ac in acodes:
            st_arr, sp_arr = ref.groups(np.array([ref_kidx], np.int64), np.array([ac], np.int64))
            r0, r1 = int(st_arr[0]), int(sp_arr[0])
            for ridx in range(r0, r1):
                if (mi * ref.n + ridx) in hidden_set:
                    continue
                has_vis = True
                p0, p1 = int(ref.spectrum_peak_starts[ridx]), int(ref.spectrum_peak_starts[ridx + 1])
                pmz = ref.peak_mz[p0:p1]
                pit = ref.peak_intensity[p0:p1]
                ppr = float(ref.spectrum_precursor_mz[ridx])
                dmz = qpr - ppr
                mc, mp = VNG._modified_cosine_one(qmz, qit, qpr, pmz, pit, ppr, dmz, TOL_DA, BELOW_PRECURSOR)
                mc_f, mp_i = float(mc), int(mp)
                if mc_f > best_mc or (mc_f == best_mc and mp_i > best_mp):
                    best_mc, best_mp = mc_f, mp_i
    return best_mc, best_mp, has_vis


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    actual_counts = {
        "top_25": 0, "rank_26_100": 0, "rank_101_500": 0, "rank_gt_500": 0,
        "unreached_by_1step_delta": 0, "no_visible_spectrum": 0,
    }
    virt_counts = {
        "top_25": 0, "rank_26_100": 0, "rank_101_500": 0, "rank_gt_500": 0,
        "no_visible_spectrum": 0,
    }
    mcs = []
    mc_ge_50 = 0
    mc_ge_60 = 0
    mc_ge_70 = 0
    for r in rows:
        actual_counts[r["actual_rank_bucket"]] = actual_counts.get(r["actual_rank_bucket"], 0) + 1
        virt_counts[r["virtual_rank_bucket"]] = virt_counts.get(r["virtual_rank_bucket"], 0) + 1
        mc = float(r["direct_modcos"])
        mcs.append(mc)
        if mc >= 0.50:
            mc_ge_50 += 1
        if mc >= 0.60:
            mc_ge_60 += 1
        if mc >= 0.70:
            mc_ge_70 += 1
    return {
        "n": n,
        "actual_rank_buckets": actual_counts,
        "virtual_rank_if_delta_added_buckets": virt_counts,
        "direct_modcos_ge_050": mc_ge_50,
        "direct_modcos_ge_060": mc_ge_60,
        "direct_modcos_ge_070": mc_ge_70,
        "median_direct_modcos": round(float(np.median(mcs)), 4),
        "mean_direct_modcos": round(float(np.mean(mcs)), 4),
    }


def main() -> None:
    t0 = time.time()
    _log("=== W14 T03 M1 Bucket 2: Cluster-Out Parent Retrieval Rank Audit ===")

    top5_pq = C.WORK_BUILD / "m1_bucket1_top5_parents.parquet"
    targets_pq = C.WORK_BUILD / "m1_targets_cluster_out.parquet"
    if not top5_pq.is_file() or not targets_pq.is_file():
        raise FileNotFoundError("Run m1_bucket1_parent_proximity.py first.")
    top5_df = pq.read_table(top5_pq).to_pandas()
    targets = pq.read_table(targets_pq).to_pandas()
    t_map = {str(r.molecule_id): r for r in targets.itertuples(index=False)}

    top1_df = top5_df[top5_df["rank_k"] == 1].copy()
    # Evaluate on all NP_DATASETS + timstof_np_expanded targets with T>=0.50 & |dMW|<=180
    eval_top1 = top1_df[
        (top1_df["dataset"].isin(C.NP_DATASETS) | top1_df["in_timstof_np_expanded"].astype(bool))
        & (top1_df["tanimoto"] >= 0.50)
        & (top1_df["delta_mw"].abs() <= 180.0)
    ].copy()
    _log(
        f"Close-parent (T>=0.50, |dMW|<=180) targets in NP04 U timstof_np_expanded: {len(eval_top1):,} "
        f"(T>=0.60: {(eval_top1['tanimoto'] >= 0.60).sum():,})"
    )

    top2_fks = _top2_condB_formulas()

    _log("Loading PredictedParentIndex (839k COCONUT) & RefParentIndex (#51a e180-excluded)...")
    pidx_coco = PPI.PredictedParentIndex(C.COCONUT_PARENTS_PQ, polarities=("pos", "neg"))
    coco_ik_to_rows: dict[str, list[int]] = {}
    coco_ik_to_smi: dict[str, str] = {}
    for ri, (ik, smi) in enumerate(zip(pidx_coco.ik14s, pidx_coco.smiles)):
        coco_ik_to_rows.setdefault(ik, []).append(ri)
        if ik not in coco_ik_to_smi and smi:
            coco_ik_to_smi[ik] = str(smi)

    idx = Index(INPUTS / "formula_to_isomer/index")
    ref = Reference(INPUTS / "isomer_rank/reference")
    e180 = C.load_e180_keys()
    pidx_ref = VNG.RefParentIndex(idx, ref, exclude_keys=e180)
    ref_ik_to_kidx: dict[str, int] = {}
    ref_ik_to_smi: dict[str, str] = {}
    for k, rki, smi in zip(pidx_ref.keys, pidx_ref.ref_key_idx.tolist(), pidx_ref.smiles):
        ik = str(k)[:14]
        if ik not in ref_ik_to_kidx:
            ref_ik_to_kidx[ik] = int(rki)
        if ik not in ref_ik_to_smi and smi:
            ref_ik_to_smi[ik] = str(smi)

    fp_cache: dict[str, Any] = {}
    all_records: list[dict[str, Any]] = []

    for ds in C.ALL_DEV_DATASETS:
        C.ensure_non_casmi(ds)
        sub = eval_top1[eval_top1["dataset"] == ds].reset_index(drop=True)
        if sub.empty:
            continue
        mids = sub["molecule_id"].astype(str).tolist()
        _log(f"[{ds}] Scoring cluster-out retrieval ranks for {len(mids)} targets...")

        eval_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        flat_spec = VNS.load_flat_spectra(eval_dir / "spectra" / "spectra.parquet", mids)
        hidden, _ = read_hide(eval_dir / "hide_noref.parquet", mids, ref)
        hidden_set = set(int(x) for x in hidden.tolist()) if (hidden is not None and len(hidden) > 0) else set()

        excl_map = {m: set(str(t_map[m].truth_ik14_csv).split(",")) for m in mids}
        top_f_ds = {m: top2_fks.get(m, [int(t_map[m].formula_key)]) for m in mids}

        coco_parents, _ = PPI.find_predicted_grounded_parents(
            mids, top_f_ds, flat_spec, pidx_coco,
            excluded_parent_keys_by_mol=excl_map,
            max_parents_per_mol=5000, min_modcos=0.0, min_matched_peaks=1,
        )
        excl_ref = {m: set(excl_map[m]) for m in mids}
        if hidden is not None and len(hidden) > 0:
            hm = hidden // ref.n
            hr = hidden % ref.n
            h_kidx = ref.spectrum_key[hr]
            for mi_h, ki_h in zip(hm.tolist(), h_kidx.tolist()):
                kv = ref.keys[ki_h]
                ks = kv.decode("ascii") if isinstance(kv, (bytes, np.bytes_)) else str(kv)
                excl_ref[mids[mi_h]].add(ks)

        ref_parents, _ = VNG.find_grounded_parents(
            mids, top_f_ds, flat_spec, ref, pidx_ref,
            hidden=hidden, excluded_parent_keys_by_mol=excl_ref,
            max_parents_per_mol=5000, min_modcos=0.0, min_matched_peaks=1,
        )

        smol = np.asarray(flat_spec["mol"], np.int64)
        qprec = np.asarray(flat_spec["precursor_mz"], np.float64)
        qoff = np.asarray(flat_spec["off"], np.int64)
        qmz_all = np.asarray(flat_spec["mz"], np.float64)
        qit_all = np.asarray(flat_spec["it"], np.float64)
        qpol = np.array([PPI.POL_NEG if str(a or "").strip().endswith("-") else PPI.POL_POS for a in flat_spec["adduct"]], dtype=np.int8)
        spec_by_mol: list[list[int]] = [[] for _ in range(len(mids))]
        for si, mi in enumerate(smol.tolist()):
            if 0 <= mi < len(mids):
                spec_by_mol[mi].append(si)

        for mi, r in enumerate(sub.itertuples(index=False)):
            mid = str(r.molecule_id)
            pik = str(r.parent_ik14)
            use_coco = bool(r.in_coconut_p59)
            q_sis = spec_by_mol[mi]
            tsmi = str(t_map[mid].answer_smiles or "")

            if use_coco:
                q_slices = []
                for si in q_sis:
                    lo, hi = int(qoff[si]), int(qoff[si + 1])
                    if hi > lo:
                        q_slices.append((int(qpol[si]), float(qprec[si]), qmz_all[lo:hi], qit_all[lo:hi]))
                prows = coco_ik_to_rows.get(pik, [])
                dir_mc, dir_mp, has_vis = _score_direct_coco_parent(q_slices, pidx_coco, prows)
                raw_plist = coco_parents.get(mid, [])
                smi_lookup = coco_ik_to_smi
                pool_src = "coconut_p59"
            else:
                rkidx = ref_ik_to_kidx.get(pik, -1)
                dir_mc, dir_mp, has_vis = _score_direct_ref_parent(mi, q_sis, flat_spec, ref, rkidx, hidden_set)
                raw_plist = ref_parents.get(mid, [])
                smi_lookup = ref_ik_to_smi
                pool_src = "ref_lib"

            # Apply strict Tier 3B cluster exclusion to the retrieved 1-step parent list
            k2s_p: dict[str, str] = {}
            for p_entry in raw_plist:
                e_ik = str(p_entry.get("parent_ik14") or p_entry.get("parent_key") or "")[:14]
                if e_ik and e_ik not in k2s_p:
                    esmi = str(p_entry.get("parent_smiles") or smi_lookup.get(e_ik, ""))
                    if esmi:
                        k2s_p[e_ik] = esmi
            excl_co = BAD.compute_congener_exclusions(
                excl_map[mid],
                tsmi,
                k2s_p,
                regime="tier3b",
                tau_cluster=C.TAU_CLUSTER,
                fp_cache=fp_cache,
            )
            plist = [
                p_entry for p_entry in raw_plist
                if str(p_entry.get("parent_ik14") or p_entry.get("parent_key") or "")[:14] not in excl_co
            ]

            actual_rank = None
            for idx_p, p_entry in enumerate(plist):
                e_ik = str(p_entry.get("parent_ik14") or p_entry.get("parent_key") or "")[:14]
                if e_ik == pik:
                    actual_rank = idx_p + 1
                    break

            if not has_vis:
                actual_bucket = "no_visible_spectrum"
                virt_rank = None
                virt_bucket = "no_visible_spectrum"
            else:
                if actual_rank is not None:
                    actual_bucket = _rank_bucket(actual_rank)
                    virt_rank = actual_rank
                else:
                    actual_bucket = "unreached_by_1step_delta"
                    n_higher = sum(1 for p_entry in plist if float(p_entry["modcos"]) > dir_mc)
                    virt_rank = n_higher + 1
                virt_bucket = _rank_bucket(virt_rank)

            all_records.append({
                "molecule_id": mid,
                "dataset": ds,
                "in_timstof_np_expanded": bool(r.in_timstof_np_expanded),
                "live_B_cluster_out_hit": bool(r.live_B_cluster_out_hit),
                "parent_ik14": pik,
                "pool_source": pool_src,
                "tanimoto": float(r.tanimoto),
                "delta_mw": float(r.delta_mw),
                "delta_formula": str(r.delta_formula),
                "in_curated_1step_delta": bool(r.in_curated_1step_delta),
                "direct_modcos": round(float(dir_mc), 6),
                "direct_n_matched": int(dir_mp),
                "n_1step_parents_scored_co": len(plist),
                "actual_rank": actual_rank,
                "actual_rank_bucket": actual_bucket,
                "virtual_rank_if_delta_added": virt_rank,
                "virtual_rank_bucket": virt_bucket,
            })

    slices: dict[str, Any] = {}
    for name, pred in (
        ("enveda_0_4_close60_co_miss", lambda x: x["dataset"] == "enveda_natural_products" and (not x["live_B_cluster_out_hit"]) and x["tanimoto"] >= 0.60),
        ("enveda_0_4_close50_co_miss", lambda x: x["dataset"] == "enveda_natural_products" and (not x["live_B_cluster_out_hit"]) and x["tanimoto"] >= 0.50),
        ("timsbench_close60_co_miss", lambda x: x["dataset"] == "timsbench_plant_standards" and (not x["live_B_cluster_out_hit"]) and x["tanimoto"] >= 0.60),
        ("public_np_close60_co_miss", lambda x: x["dataset"] == "public_natural_products" and (not x["live_B_cluster_out_hit"]) and x["tanimoto"] >= 0.60),
        ("np_0_4_close60_co_miss", lambda x: x["dataset"] in C.NP_DATASETS and (not x["live_B_cluster_out_hit"]) and x["tanimoto"] >= 0.60),
        ("np_0_4_close50_co_miss", lambda x: x["dataset"] in C.NP_DATASETS and (not x["live_B_cluster_out_hit"]) and x["tanimoto"] >= 0.50),
        ("timstof_np_expanded_close60_co_miss", lambda x: x["in_timstof_np_expanded"] and (not x["live_B_cluster_out_hit"]) and x["tanimoto"] >= 0.60),
        ("timstof_np_expanded_close50_co_miss", lambda x: x["in_timstof_np_expanded"] and (not x["live_B_cluster_out_hit"]) and x["tanimoto"] >= 0.50),
        ("timstof_np_expanded_close60_all", lambda x: x["in_timstof_np_expanded"] and x["tanimoto"] >= 0.60),
    ):
        slices[name] = _summarize_rows([x for x in all_records if pred(x)])

    report = {
        "bucket": "m1_bucket2_parent_retrieval_rank_cluster_out",
        "regime": "tier3b_leave_congener_cluster_out",
        "tau_cluster": C.TAU_CLUSTER,
        "casmi_files_read": 0,
        "slices": slices,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json = C.RES_DIR / "m1_bucket2_parent_retrieval_rank.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_json} ({report['elapsed_sec']}s)")
    for k in ("enveda_0_4_close60_co_miss", "np_0_4_close60_co_miss", "timstof_np_expanded_close60_co_miss", "timstof_np_expanded_close50_co_miss"):
        s = slices[k]
        _log(f"  {k}: n={s['n']}, actual={s.get('actual_rank_buckets')}, virt={s.get('virtual_rank_if_delta_added_buckets')}, med_mc={s.get('median_direct_modcos')}")


if __name__ == "__main__":
    main()
