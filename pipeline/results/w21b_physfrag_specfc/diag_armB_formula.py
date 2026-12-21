#!/usr/bin/env python3
"""Phase-0 Diagnostic for Wave 21B Arm B (`Spectral-FC`):
Exact `0.501` (`w18_0500_lse_fiora_v2`) formula accuracy breakdown across:
  - `dev04_cube` (`Enveda`, `TIMS Bench`, `Public NP`, `GNPS`, `dev_0_4`, `light <= 348 Da`, `heavy > 348 Da`)
    for `noref`, `twins`, `nolib`
  - `boardsim_ac dev_2_3` (`Class1_twins`, `Class2A_coconut`, `Class2B_unannot`, `Class3A_1hop`, `Class3B_cluster`,
    `light <= 348 Da`, `heavy > 348 Da`)

0.0 CU, 0 CASMI reads, 0 edits to production files.
"""
from __future__ import annotations

from dataclasses import replace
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

import numpy as np
import pandas as pd

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import score as rank_score
from pipeline.paths import INPUTS
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest
from pipeline.results.w20b_keep1_rrf_massprior.data_loader import load_dev04_bundle

OUT_DIR = Path(__file__).resolve().parent


def _order_candidates(
    tot: np.ndarray,
    frank: np.ndarray,
    lib_arr: np.ndarray | None = None,
    cutoff: float | np.ndarray = 0.75,
) -> np.ndarray:
    """Exact candidate ordering matching `score.order` / `judge._eval_mrr_fast`."""
    n = len(tot)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    sc = np.nan_to_num(tot, nan=-1e9)
    if lib_arr is not None:
        lv = np.asarray(lib_arr, dtype=np.float64)
        cv = np.full(n, float(cutoff), dtype=np.float64) if np.ndim(cutoff) == 0 else np.asarray(cutoff, dtype=np.float64)
        prom = np.isfinite(lv) & (lv >= cv)
        prom_key = np.where(prom, -lv, 0.0)
        order = np.lexsort((np.arange(n), frank, -sc, prom_key, (~prom).astype(np.int8)))
    else:
        order = np.lexsort((np.arange(n), frank, -sc))
    return order


def _formula_hit_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}
    has_ans = np.array([r["ans_in_cands"] for r in records], dtype=bool)
    ans_in_sl = np.array([r["ans_in_sl"] for r in records], dtype=bool)
    f_top1 = np.array([r["f_top1"] for r in records], dtype=bool)
    f_top5 = np.array([r["f_top5"] for r in records], dtype=bool)
    f_top25 = np.array([r["f_top25"] for r in records], dtype=bool)
    r1_wrong_t25_right = (~f_top1) & f_top25
    n_f_sl = np.array([r["n_f_sl"] for r in records], dtype=np.int64)
    n_f_all = np.array([r["n_f_all"] for r in records], dtype=np.int64)
    multi_f_sl = n_f_sl >= 2
    prom = np.array([r["promoted"] for r in records], dtype=bool)
    mrr = np.array([r["mrr"] for r in records], dtype=np.float64)
    # Among non-promoted multi-formula queries:
    np_mf = (~prom) & multi_f_sl
    return {
        "n": int(n),
        "mrr25": float(mrr.mean()),
        "ans_in_cands_rate": float(has_ans.mean()),
        "ans_in_sl_rate": float(ans_in_sl.mean()),
        "promoted_rate": float(prom.mean()),
        "multi_formula_sl_rate": float(multi_f_sl.mean()),
        "multi_formula_sl_count": int(multi_f_sl.sum()),
        "mean_n_formulas_sl": float(n_f_sl.mean()),
        "mean_n_formulas_all": float(n_f_all.mean()),
        "top1_formula_hit_rate": float(f_top1.mean()),
        "top5_formula_hit_rate": float(f_top5.mean()),
        "top25_formula_hit_rate": float(f_top25.mean()),
        "r1_wrong_f_but_top25_right_rate": float(r1_wrong_t25_right.mean()),
        "r1_wrong_f_but_top25_right_count": int(r1_wrong_t25_right.sum()),
        "r1_wrong_f_all_count": int((~f_top1).sum()),
        "r1_wrong_f_nonprom_count": int(((~f_top1) & (~prom)).sum()),
        "r1_wrong_f_but_top25_right_nonprom_count": int((r1_wrong_t25_right & (~prom)).sum()),
        "nonprom_multif_count": int(np_mf.sum()),
    }


def main() -> int:
    t0 = time.monotonic()
    B = load_dev04_bundle(verify_ref=True)
    mols = B["mols"]
    ds_tables = B["ds_tables"]
    light_by_gidx = mols["is_light_le348"].to_numpy(dtype=bool)
    ds_by_gidx = mols["dataset"].astype(str).to_numpy()
    mid_by_gidx = mols["molecule_id"].astype(str).to_numpy()

    # ------------------------------------------------------------------
    # 1. dev04_cube formula accuracy under exact 0.501
    # ------------------------------------------------------------------
    dev04_report: dict[str, Any] = {}
    for mode in ("noref", "twins", "nolib"):
        recs: list[dict[str, Any]] = []
        for ds in DC.DEV_DATASETS:
            d = ds_tables[ds]
            md = d["modes"][mode]
            tot = md["tot_0501"]
            lib_m = md["lib_m"]
            cut_m = md["cut_m"]
            frank = d["frank"]
            fkey = d["fkey"]
            is_ans = d["is_ans"]
            short_mask = np.zeros(len(tot), dtype=bool)
            short_mask[d["short"]] = True
            for mi in range(d["n_mol"]):
                a, b = d["cuts_all"][mi], d["cuts_all"][mi + 1]
                rows = d["ord_all"][a:b]
                gidx = int(d["gidx"][mi])
                ans_rows = rows[is_ans[rows]]
                ans_fks = set(fkey[ans_rows].tolist())
                ans_in_cands = len(ans_rows) > 0
                ans_in_sl = bool(np.any(is_ans[rows] & short_mask[rows]))
                sl_rows = rows[short_mask[rows]]
                n_f_sl = int(len(np.unique(fkey[sl_rows]))) if len(sl_rows) else 0
                n_f_all = int(len(np.unique(fkey[rows]))) if len(rows) else 0

                lib_sub = None if lib_m is None else lib_m[rows]
                cut_sub = cut_m if (lib_m is None or np.ndim(cut_m) == 0) else cut_m[rows]
                ord_loc = _order_candidates(tot[rows], frank[rows], lib_arr=lib_sub, cutoff=cut_sub)
                ranked_rows = rows[ord_loc]
                top25 = ranked_rows[:25]
                fk_t25 = fkey[top25]
                f_top1 = bool(len(fk_t25) >= 1 and fk_t25[0] in ans_fks)
                f_top5 = bool(any(int(x) in ans_fks for x in fk_t25[:5]))
                f_top25 = bool(any(int(x) in ans_fks for x in fk_t25[:25]))
                ans_hits = np.flatnonzero(is_ans[top25])
                mrr = 1.0 / (int(ans_hits[0]) + 1) if len(ans_hits) else 0.0
                recs.append({
                    "gidx": gidx,
                    "dataset": str(ds_by_gidx[gidx]),
                    "molecule_id": str(mid_by_gidx[gidx]),
                    "is_light": bool(light_by_gidx[gidx]),
                    "ans_in_cands": ans_in_cands,
                    "ans_in_sl": ans_in_sl,
                    "n_f_sl": n_f_sl,
                    "n_f_all": n_f_all,
                    "promoted": bool(md["mol_promoted"][mi]),
                    "f_top1": f_top1,
                    "f_top5": f_top5,
                    "f_top25": f_top25,
                    "mrr": float(mrr),
                })

        slices = {
            "enveda_0_4": [r for r in recs if r["dataset"] == "enveda_natural_products"],
            "timsbench": [r for r in recs if r["dataset"] == "timsbench_plant_standards"],
            "public_np_0_4": [r for r in recs if r["dataset"] == "public_natural_products"],
            "gnps_0_4": [r for r in recs if r["dataset"] == "gnps_timstof_stress"],
            "dev_0_4": recs,
            "light_le348": [r for r in recs if r["is_light"]],
            "heavy_gt348": [r for r in recs if not r["is_light"]],
        }
        dev04_report[mode] = {k: _formula_hit_stats(v) for k, v in slices.items()}

    # ------------------------------------------------------------------
    # 2. boardsim_ac dev_2_3 formula accuracy under exact 0.501
    #    (C1, C2A, C2B, C3A, C3B + light/heavy)
    # ------------------------------------------------------------------
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_bs = BAD.filter_manifest_by_split(read_board_manifest(), split="dev_2_3", sealed_confirm_locked=False)
    boards = BAC.sample_virtual_boards(manifest_bs, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    bctx = BAC.BoardSimContext(
        manifest_bs, cube_dir=INPUTS / "dev04_cube", cache_dir=BAC.DEFAULT_CACHE_DIR,
        load_reach=True, load_bdn=True, log=lambda *_: None,
    )

    # Build exact 0.501 LUT on shortlist
    sl_full = B["sl_full"]
    sp_fiora_base = B["sp_fiora_base"]
    prim_pairs = set(bctx.mol_cands.keys())
    sl_prim_idx = np.flatnonzero([((str(d), str(m)) in prim_pairs) for d, m in zip(sl_full["dataset"], sl_full["molecule_id"])])
    sl_prim = sl_full.iloc[sl_prim_idx][["dataset", "molecule_id", "key"]].reset_index(drop=True)
    tmp_df = sl_prim.assign(v=sp_fiora_base[sl_prim_idx])
    lut_fiora: dict[tuple[str, str], dict[str, float]] = {}
    for (ds, mid), grp in tmp_df.groupby(["dataset", "molecule_id"], sort=False):
        lut_fiora[(str(ds), str(mid))] = dict(zip(grp["key"].astype(str), grp["v"].to_numpy(np.float64)))

    # Map (ds, mid) -> is_light_le348
    light_map = {
        (str(d), str(m)): bool(lt)
        for d, m, lt in zip(mols["dataset"], mols["molecule_id"], mols["is_light_le348"])
    }
    # Map (ds, mid) -> truth formula keys from raw mol_cands
    truth_fks_map: dict[tuple[str, str], set[int]] = {}
    for (ds, mid), raw_df in bctx.mol_cands.items():
        tkeys = bctx.mol_info[(ds, mid)]["truth_keys"]
        is_t = raw_df["key"].astype(str).isin(tkeys).to_numpy(dtype=bool)
        truth_fks_map[(str(ds), str(mid))] = set(int(x) for x in raw_df.loc[is_t, "formula_key"].to_numpy())

    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    spec_now13 = replace(spec_0492, subformula_ranker_weight=0.0, name="0501_diag")
    orig_prep = BAC._prepare_molecule_stage1_stage2
    prep_cache: dict = {}

    def wrapped_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
        k = (str(ds), str(mid), str(stratum))
        hit = prep_cache.get(k)
        if hit is not None:
            return hit
        df0, excl = orig_prep(
            c_ctx, ds, mid, stratum, spec_now13,
            tau_cluster=kw.get("tau_cluster"),
            same_murcko_dmw_da=kw.get("same_murcko_dmw_da"),
        )
        mb = lut_fiora.get((str(ds), str(mid)))
        if not df0.empty and mb:
            sl_idx = np.flatnonzero(df0["in_shortlist"].to_numpy(dtype=bool))
            if len(sl_idx):
                ks_l = df0["key"].astype(str).to_numpy()[sl_idx]
                sp_b = df0["sp_all"].to_numpy(dtype=np.float64).copy()
                tot_b = df0["tot_base"].to_numpy(dtype=np.float64).copy()
                for j, kk in enumerate(ks_l):
                    if kk in mb:
                        v = mb[kk]
                        idx = sl_idx[j]
                        tot_b[idx] += v - sp_b[idx]
                        sp_b[idx] = v
                df = df0.copy()
                df["sp_all"] = sp_b
                df["tot_base"] = tot_b
                df["sp_plus_f"] = sp_b + df["formula"].to_numpy(dtype=np.float64)
                prep_cache[k] = (df, excl)
                return df, excl
        prep_cache[k] = (df0, excl)
        return df0, excl

    from pipeline.isomer_rank import batch_delta_net as BDN
    orig_bdn = BDN.apply_batch_delta_network
    cur_board_meta: dict[str, tuple[str, str, str]] = {}

    def wrapped_prep_track(c_ctx, ds, mid, stratum, sp_spec, **kw):
        cur_board_meta[f"{ds}:{mid}"] = (str(ds), str(mid), str(stratum))
        return wrapped_prep(c_ctx, ds, mid, stratum, sp_spec, **kw)

    import inspect
    sig_bdn = inspect.signature(orig_bdn)

    bs_board_recs: list[dict[str, Any]] = []
    def hooked_bdn_capture(*args, **kwargs):
        bound = sig_bdn.bind(*args, **kwargs)
        bound.apply_defaults()
        out = orig_bdn(*args, **kwargs)
        tot_post = out[0]
        mol_arr = np.asarray(bound.arguments["mol_arr"], dtype=np.int64)
        n_mol = int(bound.arguments["n_mol"])
        mol_ids = bound.arguments["mol_ids"]
        frank = np.asarray(bound.arguments["frank"], dtype=np.int64)
        fkeys_all = np.asarray(bound.arguments["formula_key"], dtype=np.uint64)
        keys = np.asarray(bound.arguments["keys"])
        lib_sim = bound.arguments.get("lib_sim")
        lib_cut = bound.arguments.get("lib_cut", 0.75)

        order_m = np.argsort(mol_arr, kind="stable")
        ms = mol_arr[order_m]
        bounds = np.flatnonzero(np.r_[True, ms[1:] != ms[:-1], True]) if len(ms) else np.zeros(1, np.int64)
        for mi in range(n_mol):
            rows = order_m[bounds[mi]:bounds[mi + 1]]
            if len(rows) == 0:
                continue
            mid_tag = str(mol_ids[mi])
            ds_s, mid_s, strat = cur_board_meta[mid_tag]
            df_m, _ = prep_cache[(ds_s, mid_s, strat)]
            tkeys = bctx.mol_info[(ds_s, mid_s)]["truth_keys"]
            ans_fks = truth_fks_map[(ds_s, mid_s)]

            sl_map = dict(zip(df_m["key"].astype(str), df_m["in_shortlist"].to_numpy(dtype=bool)))
            ks_r = [str(k) for k in keys[rows]]
            fks_r = fkeys_all[rows]
            sl_r = np.array([sl_map.get(k, False) for k in ks_r], dtype=bool)
            is_ans_r = np.array([k in tkeys for k in ks_r], dtype=bool)

            lib_sub = None if lib_sim is None else np.asarray(lib_sim)[rows]
            cut_sub = lib_cut if (lib_sim is None or np.ndim(lib_cut) == 0) else np.asarray(lib_cut)[rows]
            prom = False
            if lib_sub is not None:
                cv = np.full(len(rows), float(cut_sub), dtype=np.float64) if np.ndim(cut_sub) == 0 else np.asarray(cut_sub, dtype=np.float64)
                prom = bool(np.any(np.isfinite(lib_sub) & (lib_sub >= cv)))

            ord_loc = _order_candidates(tot_post[rows], frank[rows], lib_arr=lib_sub, cutoff=cut_sub)
            top25 = ord_loc[:25]
            fk_t25 = fks_r[top25]
            f_top1 = bool(len(fk_t25) >= 1 and int(fk_t25[0]) in ans_fks)
            f_top5 = bool(any(int(x) in ans_fks for x in fk_t25[:5]))
            f_top25 = bool(any(int(x) in ans_fks for x in fk_t25[:25]))
            ans_hits = np.flatnonzero(is_ans_r[top25])
            mrr = 1.0 / (int(ans_hits[0]) + 1) if len(ans_hits) else 0.0
            bs_board_recs.append({
                "dataset": ds_s,
                "molecule_id": mid_s,
                "stratum": strat,
                "is_light": bool(light_map.get((ds_s, mid_s), False)),
                "ans_in_cands": bool(is_ans_r.any()),
                "ans_in_sl": bool(np.any(is_ans_r & sl_r)),
                "n_f_sl": int(len(np.unique(fks_r[sl_r]))) if sl_r.any() else 0,
                "n_f_all": int(len(np.unique(fks_r))) if len(fks_r) else 0,
                "promoted": prom,
                "f_top1": f_top1,
                "f_top5": f_top5,
                "f_top25": f_top25,
                "mrr": float(mrr),
            })
        return out

    BAC._prepare_molecule_stage1_stage2 = wrapped_prep_track
    BDN.apply_batch_delta_network = hooked_bdn_capture
    try:
        BAC.evaluate_profile_across_boards(bctx, boards, spec_now13, precomputed_bdn_pairs={})
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prep
        BDN.apply_batch_delta_network = orig_bdn
        bctx._prob_cache.clear()

    bs_slices = {
        st: [r for r in bs_board_recs if r["stratum"] == st]
        for st in BAC.STRATA
    }
    bs_slices["all_boards"] = bs_board_recs
    bs_slices["C2A_light_le348"] = [r for r in bs_board_recs if r["stratum"] == "Class2A_coconut" and r["is_light"]]
    bs_slices["C2A_heavy_gt348"] = [r for r in bs_board_recs if r["stratum"] == "Class2A_coconut" and not r["is_light"]]
    bs_slices["C2B_light_le348"] = [r for r in bs_board_recs if r["stratum"] == "Class2B_unannot" and r["is_light"]]
    bs_slices["C2B_heavy_gt348"] = [r for r in bs_board_recs if r["stratum"] == "Class2B_unannot" and not r["is_light"]]
    bs_slices["all_light_le348"] = [r for r in bs_board_recs if r["is_light"]]
    bs_slices["all_heavy_gt348"] = [r for r in bs_board_recs if not r["is_light"]]

    bs_report = {k: _formula_hit_stats(v) for k, v in bs_slices.items()}

    report = {
        "anchor": "0.501 (w18_0500_lse_fiora_v2)",
        "elapsed_s": round(time.monotonic() - t0, 2),
        "dev04_cube": dev04_report,
        "boardsim_ac_dev_2_3": bs_report,
    }
    out_p = OUT_DIR / "armB_formula_diag.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")

    print("\n=== 0.501 FORMULA ACCURACY ON dev04_cube (noref) ===")
    for k, s in dev04_report["noref"].items():
        print(
            f"  {k:16s} | n={s['n']:4d} | MRR={s['mrr25']:.4f} | multiF_sl={s['multi_formula_sl_rate']*100:5.1f}% ({s['multi_formula_sl_count']:4d}, mean={s['mean_n_formulas_sl']:.2f}) | "
            f"F@1={s['top1_formula_hit_rate']*100:6.2f}% F@5={s['top5_formula_hit_rate']*100:6.2f}% F@25={s['top25_formula_hit_rate']*100:6.2f}% | "
            f"R1_wrong&T25_right={s['r1_wrong_f_but_top25_right_count']:3d} ({s['r1_wrong_f_but_top25_right_rate']*100:5.2f}%, nonprom={s['r1_wrong_f_but_top25_right_nonprom_count']:3d})"
        )

    print("\n=== 0.501 FORMULA ACCURACY ON dev04_cube (nolib) ===")
    for k, s in dev04_report["nolib"].items():
        print(
            f"  {k:16s} | n={s['n']:4d} | MRR={s['mrr25']:.4f} | multiF_sl={s['multi_formula_sl_rate']*100:5.1f}% | "
            f"F@1={s['top1_formula_hit_rate']*100:6.2f}% F@5={s['top5_formula_hit_rate']*100:6.2f}% F@25={s['top25_formula_hit_rate']*100:6.2f}% | "
            f"R1_wrong&T25_right={s['r1_wrong_f_but_top25_right_count']:3d} ({s['r1_wrong_f_but_top25_right_rate']*100:5.2f}%)"
        )

    print("\n=== 0.501 FORMULA ACCURACY ON boardsim_ac dev_2_3 (20x400, post-BDN) ===")
    for k, s in bs_report.items():
        if s.get("n", 0) == 0:
            continue
        print(
            f"  {k:18s} | n={s['n']:4d} | MRR={s['mrr25']:.4f} | multiF_sl={s['multi_formula_sl_rate']*100:5.1f}% (mean={s['mean_n_formulas_sl']:.2f}) | "
            f"F@1={s['top1_formula_hit_rate']*100:6.2f}% F@5={s['top5_formula_hit_rate']*100:6.2f}% F@25={s['top25_formula_hit_rate']*100:6.2f}% | "
            f"R1_wrong&T25_right={s['r1_wrong_f_but_top25_right_count']:3d} ({s['r1_wrong_f_but_top25_right_rate']*100:5.2f}%, nonprom={s['r1_wrong_f_but_top25_right_nonprom_count']:3d})"
        )
    print(f"\nSaved {out_p} in {report['elapsed_s']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
