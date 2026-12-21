"""PG-06 Bucket 2 — Parent Retrieval Rank Audit under Current `modcos + neutral-loss shift`.

For every `close_parent_exists` (`Tanimoto >= 0.60, |ΔMW| <= 180 Da`) target in `np_0_4`
(both Condition-B `live_B` misses and `live_B` hits for calibration), computes:
  1. Whether the closest structural parent `p*` is reachable via current 1-step `UNIQUE_DELTAS`
     from the query's top-2 Condition-B formulas.
  2. Direct `modified_cosine` (`VNG._modified_cosine_one`, strict `hide_noref` & self-IK14
     exclusion) between the query's spectra and `p*`'s spectrum (from `PredictedParentIndex`
     for COCONUT parents or `Reference` for ref-lib parents).
  3. Exact retrieval rank of `p*` among all scored 1-step delta parents in its pool:
     - `actual_rank_bucket`: `top_25`, `rank_26_100`, `rank_101_500`, `rank_gt_500`,
       `unreached_by_1step_delta`, `no_visible_spectrum`
     - `virtual_rank_if_delta_added`: exact rank `p*` WOULD achieve (`1 + #{1-step parents with
       higher modcos}`) if its ΔFormula were added to the delta catalog!

Outputs:
  - `pipeline/results/pregate_pg06_reach_funnel_oracle/bucket2_parent_retrieval_rank.json`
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

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.formula import rules
from pipeline.formula_to_isomer import predicted_parent_index as PPI
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR, TOL_DA
from pipeline.isomer_rank.library_match import COMPATIBLE_ADDUCTS, read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS
from pipeline.results.pregate_pg06_reach_funnel_oracle import common as C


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
    """Best (modcos, n_matched, has_pol_match) between query slices and COCONUT parent rows."""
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
    """Best (modcos, n_matched, has_visible_spec) between query spectra and a ref parent key."""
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
    _log("=== PG-06 Bucket 2: Parent Retrieval Rank Audit ===")

    top5_pq = C.WORK_BUILD / "bucket1_top5_parents.parquet"
    if not top5_pq.is_file():
        raise FileNotFoundError(f"Run bucket1_parent_proximity.py first: missing {top5_pq}")
    top5_df = pq.read_table(top5_pq).to_pandas()
    top1_df = top5_df[top5_df["rank_k"] == 1].copy()
    targets = C.load_dev04_targets(C.NP_DATASETS)
    t_map = {str(r.molecule_id): r for r in targets.itertuples(index=False)}

    # Focus on close_parent_exists (T >= 0.60, |dMW| <= 180) in NP_DATASETS
    np_top1 = top1_df[
        top1_df["dataset"].isin(C.NP_DATASETS)
        & (top1_df["tanimoto"] >= 0.60)
        & (top1_df["delta_mw"].abs() <= 180.0)
    ].copy()
    _log(f"Close-parent NP04 targets (T>=0.60, |dMW|<=180): {len(np_top1):,} (misses={(~np_top1['live_B_hit']).sum():,})")

    top2_fks = _top2_condB_formulas()

    _log("Loading PredictedParentIndex (839k COCONUT) & RefParentIndex (#51a e180-excluded)...")
    pidx_coco = PPI.PredictedParentIndex(C.COCONUT_PARENTS_PQ, polarities=("pos", "neg"))
    coco_ik_to_rows: dict[str, list[int]] = {}
    for ri, ik in enumerate(pidx_coco.ik14s):
        coco_ik_to_rows.setdefault(ik, []).append(ri)

    idx = Index(INPUTS / "formula_to_isomer/index")
    ref = Reference(INPUTS / "isomer_rank/reference")
    e180 = C.load_e180_keys()
    pidx_ref = VNG.RefParentIndex(idx, ref, exclude_keys=e180)
    ref_ik_to_kidx: dict[str, int] = {}
    for k, rki in zip(pidx_ref.keys, pidx_ref.ref_key_idx.tolist()):
        ik = str(k)[:14]
        if ik not in ref_ik_to_kidx:
            ref_ik_to_kidx[ik] = int(rki)

    all_records: list[dict[str, Any]] = []

    for ds in C.NP_DATASETS:
        C.ensure_non_casmi(ds)
        sub = np_top1[np_top1["dataset"] == ds].reset_index(drop=True)
        if sub.empty:
            continue
        mids = sub["molecule_id"].astype(str).tolist()
        _log(f"[{ds}] Scoring retrieval ranks for {len(mids)} close-parent targets...")

        eval_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        flat_spec = VNS.load_flat_spectra(eval_dir / "spectra" / "spectra.parquet", mids)
        hidden, _ = read_hide(eval_dir / "hide_noref.parquet", mids, ref)
        hidden_set = set(int(x) for x in hidden.tolist()) if (hidden is not None and len(hidden) > 0) else set()

        excl_map = {m: set(str(t_map[m].truth_ik14_csv).split(",")) for m in mids}
        top_f_ds = {m: top2_fks.get(m, [int(t_map[m].formula_key)]) for m in mids}

        # Run full uncapped (max_parents=5000, min_modcos=0.0, min_matched=1) 1-step parent retrieval
        # on BOTH COCONUT (p59) and RefParentIndex (live) to get exact rank distributions!
        coco_parents, _ = PPI.find_predicted_grounded_parents(
            mids, top_f_ds, flat_spec, pidx_coco,
            excluded_parent_keys_by_mol=excl_map,
            max_parents_per_mol=5000, min_modcos=0.0, min_matched_peaks=1,
        )
        # For RefParentIndex, exclude full truth keys + hidden keys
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

        # Group query spectra per mol for direct modcos scoring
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

            if use_coco:
                q_slices = []
                for si in q_sis:
                    lo, hi = int(qoff[si]), int(qoff[si + 1])
                    if hi > lo:
                        q_slices.append((int(qpol[si]), float(qprec[si]), qmz_all[lo:hi], qit_all[lo:hi]))
                prows = coco_ik_to_rows.get(pik, [])
                dir_mc, dir_mp, has_vis = _score_direct_coco_parent(q_slices, pidx_coco, prows)
                plist = coco_parents.get(mid, [])
                pool_src = "coconut_p59"
            else:
                rkidx = ref_ik_to_kidx.get(pik, -1)
                dir_mc, dir_mp, has_vis = _score_direct_ref_parent(mi, q_sis, flat_spec, ref, rkidx, hidden_set)
                plist = ref_parents.get(mid, [])
                pool_src = "ref_lib"

            # Check actual rank in 1-step delta retrieval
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
                    # Exact rank it WOULD achieve among all 1-step parents in its pool
                    n_higher = sum(1 for p_entry in plist if float(p_entry["modcos"]) > dir_mc)
                    virt_rank = n_higher + 1
                virt_bucket = _rank_bucket(virt_rank)

            all_records.append({
                "molecule_id": mid,
                "dataset": ds,
                "live_B_hit": bool(r.live_B_hit),
                "parent_ik14": pik,
                "pool_source": pool_src,
                "tanimoto": float(r.tanimoto),
                "delta_mw": float(r.delta_mw),
                "delta_formula": str(r.delta_formula),
                "in_curated_1step_delta": bool(r.in_curated_1step_delta),
                "direct_modcos": round(float(dir_mc), 6),
                "direct_n_matched": int(dir_mp),
                "n_1step_parents_scored": len(plist),
                "actual_rank": actual_rank,
                "actual_rank_bucket": actual_bucket,
                "virtual_rank_if_delta_added": virt_rank,
                "virtual_rank_bucket": virt_bucket,
            })

    # Summarize slices
    slices: dict[str, Any] = {}
    for name, pred in (
        ("enveda_0_4_close_all", lambda x: x["dataset"] == "enveda_natural_products"),
        ("enveda_0_4_close_live_B_miss", lambda x: x["dataset"] == "enveda_natural_products" and not x["live_B_hit"]),
        ("enveda_0_4_close_live_B_hit", lambda x: x["dataset"] == "enveda_natural_products" and x["live_B_hit"]),
        ("timsbench_close_live_B_miss", lambda x: x["dataset"] == "timsbench_plant_standards" and not x["live_B_hit"]),
        ("public_np_close_live_B_miss", lambda x: x["dataset"] == "public_natural_products" and not x["live_B_hit"]),
        ("np_0_4_close_live_B_miss", lambda x: not x["live_B_hit"]),
        ("np_0_4_close_live_B_miss_coconut", lambda x: (not x["live_B_hit"]) and x["pool_source"] == "coconut_p59"),
        ("np_0_4_close_live_B_miss_ref", lambda x: (not x["live_B_hit"]) and x["pool_source"] == "ref_lib"),
        ("np_0_4_close_live_B_hit", lambda x: x["live_B_hit"]),
    ):
        slices[name] = _summarize_rows([x for x in all_records if pred(x)])

    enveda_miss_details = [x for x in all_records if x["dataset"] == "enveda_natural_products" and not x["live_B_hit"]]

    report = {
        "bucket": "bucket2_parent_retrieval_rank",
        "casmi_files_read": 0,
        "slices": slices,
        "enveda_close_miss_details": enveda_miss_details,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json = C.RES_DIR / "bucket2_parent_retrieval_rank.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_json} ({report['elapsed_sec']}s)")
    for k in ("enveda_0_4_close_live_B_miss", "np_0_4_close_live_B_miss", "np_0_4_close_live_B_hit"):
        s = slices[k]
        _log(f"  {k}: n={s['n']}, actual={s.get('actual_rank_buckets')}, virt={s.get('virtual_rank_if_delta_added_buckets')}, med_mc={s.get('median_direct_modcos')}")


if __name__ == "__main__":
    main()
