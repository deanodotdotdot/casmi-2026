"""Combined dev04 LAO verification + live end-to-end timsbench verification for Unified Reach v2.

ZERO CASMI reads, ZERO Colab GPU allocations, ZERO writes to `/home/dean/mass-spec/build/`.
"""
from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import subprocess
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
from sklearn.metrics import average_precision_score, roc_auc_score

import pipeline.config as CFG
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import scorers
from pipeline.isomer_rank import stage as IR_STAGE
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.paths import INPUTS, OUT

WIDE_CACHE = Path("/home/dean/mass-spec-exp-w3-deep-reach-wide/build/track2_deep_reach_wide/score_cache")
MMP_CACHE = Path("/home/dean/mass-spec-exp-w4-mmp-edit/build/track2_mmp_edit/score_cache")
REF_WIDE_DIR = Path("/home/dean/mass-spec-exp-w3-deep-reach-wide/build/track2_deep_reach_wide/specialist_wide")
REF_VANILLA_DR_DIR = Path("/home/dean/mass-spec-exp-w3-deep-reach-wide/build/track2_deep_reach_wide/vanilla_wide")

RESULTS_DIR = ROOT / "pipeline" / "results" / "track2_reach_v2_wire"
BUILD_DIR = OUT / "track2_reach_v2_wire"

STAGE2_COLS = [
    "molecule_id", "key", "smiles",
    "cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B",
    "flare_v1", "flare_v2", "glacier_v2", "iceberg_bf",
]

REACH_V2_POLICY = LIR.SpecialistAdmissionPolicy(
    kmax=2,
    protect_top_m=2,
    min_place=4,
    protect_library_hits=True,
    prob_threshold_slot1=0.12,
    prob_threshold_slot2=0.12,
    min_sp_minus_maxk=-3.0,
    sp_slot_margin=1.0,
    regio_slot_margin=2.5,
)


def _write_ranked_dir(out_dir: Path, mols_df: pd.DataFrame, rows: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), out_dir / "molecules.parquet", compression="zstd")
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["molecule_id", "key", "rank", "source", "is_generated", "prior"])
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_dir / "ranked.parquet", compression="zstd")


def _paired_boot_ci(diff: np.ndarray, n_boot: int = 2000, seed: int = 42) -> list[float]:
    n = len(diff)
    if n == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def _score_dir_all_ds(root: Path, mode: str, truth: dict[str, set[str]]) -> pd.DataFrame:
    parts = [J.score_ranked_dir(root / mode / ds, truth) for ds in DC.DEV_DATASETS]
    return pd.concat(parts, ignore_index=True)


def _compute_paired_table(
    base_dirs: dict[tuple[str, str], Path],
    cand_dir: Path,
    ref_dir: Path,
    truth: dict[str, set[str]],
    molecules: pd.DataFrame,
    masks: dict[str, np.ndarray],
) -> dict[str, Any]:
    mids = molecules["molecule_id"].astype(str).tolist()
    out: dict[str, Any] = {"modes": {}}
    for mode in ("noref", "twins"):
        b_parts = [J.score_ranked_dir(base_dirs[(ds, mode)], truth) for ds in DC.DEV_DATASETS]
        bA = pd.concat(b_parts, ignore_index=True).set_index("molecule_id").reindex(mids)
        cA = _score_dir_all_ds(cand_dir / "cond_a", mode, truth).set_index("molecule_id").reindex(mids)
        cB = _score_dir_all_ds(cand_dir / "cond_b", mode, truth).set_index("molecule_id").reindex(mids)
        rA = _score_dir_all_ds(ref_dir / "cond_a", mode, truth).set_index("molecule_id").reindex(mids)
        rB = _score_dir_all_ds(ref_dir / "cond_b", mode, truth).set_index("molecule_id").reindex(mids)

        rr_bA = np.nan_to_num(bA["rr"].to_numpy(np.float64), nan=0.0)
        rr_cA = np.nan_to_num(cA["rr"].to_numpy(np.float64), nan=0.0)
        rr_cB = np.nan_to_num(cB["rr"].to_numpy(np.float64), nan=0.0)
        rr_rA = np.nan_to_num(rA["rr"].to_numpy(np.float64), nan=0.0)
        rr_rB = np.nan_to_num(rB["rr"].to_numpy(np.float64), nan=0.0)
        pl_cB = cB["place"].to_numpy(np.float64)
        pl_rB = rB["place"].to_numpy(np.float64)

        h_c = rr_cA - rr_bA
        h_r = rr_rA - rr_bA
        hit_c = (np.isfinite(pl_cB) & (pl_cB <= 25)).astype(np.float64)
        hit_r = (np.isfinite(pl_rB) & (pl_rB <= 25)).astype(np.float64)

        slice_res: dict[str, Any] = {}
        for sname in ("np_annotated", "enveda_0_4", "dev_pubchem_only", "np_0_4", "np_light_le348", "np_heavy_gt348", "dev_0_4"):
            if sname not in masks:
                continue
            m = masks[sname]
            n = int(m.sum())
            if n == 0:
                continue
            d_net25 = (0.75 * h_c[m] + 0.25 * rr_cB[m]) - (0.75 * h_r[m] + 0.25 * rr_rB[m])
            d_net35 = (0.65 * h_c[m] + 0.35 * rr_cB[m]) - (0.65 * h_r[m] + 0.35 * rr_rB[m])
            d_g = rr_cB[m] - rr_rB[m]
            d_hit = hit_c[m] - hit_r[m]
            d_h = h_c[m] - h_r[m]
            slice_res[sname] = {
                "n": n,
                "delta_net25": round(float(d_net25.mean()), 4),
                "delta_net25_ci95": _paired_boot_ci(d_net25),
                "delta_net35": round(float(d_net35.mean()), 4),
                "delta_net35_ci95": _paired_boot_ci(d_net35),
                "delta_G_mrr25": round(float(d_g.mean()), 4),
                "delta_G_mrr25_ci95": _paired_boot_ci(d_g),
                "delta_G_hit25": round(float(d_hit.mean()), 4),
                "delta_G_hit25_ci95": _paired_boot_ci(d_hit),
                "delta_H_mrr25": round(float(d_h.mean()), 4),
                "cand_net25": round(float((0.75 * h_c[m] + 0.25 * rr_cB[m]).mean()), 4),
                "ref_net25": round(float((0.75 * h_r[m] + 0.25 * rr_rB[m]).mean()), 4),
                "cand_hit25": round(float(hit_c[m].mean()), 4),
                "ref_hit25": round(float(hit_r[m].mean()), 4),
            }
        out["modes"][mode] = slice_res
    return out


def run_combined_dev04_lao() -> dict[str, Any]:
    t0 = time.time()
    print("=== Part 1: Combined dev04 LAO (deep_reach_wide + mmp_edit + 5-fold OOF Specialist) ===", flush=True)
    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    truth = J._load_truth_keys(DC.DEV_DATASETS, base=base)
    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", DC.DEV_DATASETS, ("noref", "twins"))
    spec_w = J.preset_arrangement("wave_d_s4")
    mol_fold = dict(zip(molecules["molecule_id"].astype(str), molecules["fold"].astype(str)))

    # 1. Load & merge Stage-2 score caches (read-only!)
    ds_static: dict[str, dict[str, Any]] = {}
    pool_stats: dict[str, Any] = {}
    for ds in DC.DEV_DATASETS:
        known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
        mols = known["mols"]
        mol_to_idx = {str(m): i for i, m in enumerate(mols)}
        ds_sub_idx = np.flatnonzero(base["dataset"].astype(str).to_numpy() == ds)
        rk_parts = [J._resolve_col(channels, base, col_ref)[ds_sub_idx] for col_ref in spec_w["ranker_cols"]]
        rk_z_all = scorers.combine_checkpoint_cosines(rk_parts, known["mol_arr"], mode="zscore_mean")
        gl_all = J._resolve_col(channels, base, spec_w["glacier_col"])[ds_sub_idx]
        f1_all = J._resolve_col(channels, base, spec_w["flare_v1_col"])[ds_sub_idx]
        f2_all = J._resolve_col(channels, base, spec_w["flare_v2_col"])[ds_sub_idx]
        keys_all = base["key"].astype(str).to_numpy()[ds_sub_idx]
        mids_all = base["molecule_id"].astype(str).to_numpy()[ds_sub_idx]
        known_ch_map = {
            (m_s, k_s): (float(r_v), float(g_v), float(f1_v), float(f2_v))
            for m_s, k_s, r_v, g_v, f1_v, f2_v in zip(mids_all, keys_all, rk_z_all, gl_all, f1_all, f2_all)
        }

        wide_df = pq.read_table(WIDE_CACHE / f"{ds}_stage2_scores.parquet").to_pandas()[STAGE2_COLS].copy()
        mmp_df = pq.read_table(MMP_CACHE / f"{ds}_mmp_stage2_scores.parquet").to_pandas()[STAGE2_COLS].copy()
        for df_x in (wide_df, mmp_df):
            df_x["molecule_id"] = df_x["molecule_id"].astype(str)
            df_x["key"] = df_x["key"].astype(str)
        # Keep wide scores when overlapping, add all net-new MMP scores
        comb_df = pd.concat([mmp_df, wide_df], ignore_index=True).drop_duplicates(subset=["molecule_id", "key"], keep="last")
        vm = comb_df["molecule_id"].map(mol_to_idx)
        valid_mask = vm.notna().to_numpy()
        comb_df = comb_df.loc[valid_mask].reset_index(drop=True)
        vm_arr = vm.loc[valid_mask].to_numpy(np.int64)
        rk_v = VNS._map_virtual_ranker_zscore(
            [comb_df[c].to_numpy(np.float64) for c in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")],
            vm_arr,
            known["rk_stats"],
        )
        sp_v = VNS._compute_virtual_combiner_sp(
            vm_arr,
            rk_v,
            comb_df["glacier_v2"].to_numpy(np.float64),
            comb_df["flare_v1"].to_numpy(np.float64),
            comb_df["flare_v2"].to_numpy(np.float64),
            comb_df["iceberg_bf"].to_numpy(np.float64),
            known["cv2_cfg"],
            known["comb_offsets"],
        )
        comb_df["rk_v"] = rk_v
        comb_df["sp_neural"] = sp_v
        smap = {
            (str(r.molecule_id), str(r.key)): {
                "sp_neural": float(r.sp_neural),
                "rk_v": float(r.rk_v),
                "cos_A_ema": float(r.cos_A_ema),
                "cos_B_ema": float(r.cos_B_ema),
                "cos_sim67": float(r.cos_sim67),
                "cos_final30B": float(r.cos_final30B),
                "glacier_v2": float(r.glacier_v2),
                "flare_v1": float(r.flare_v1),
                "flare_v2": float(r.flare_v2),
                "iceberg_bf": float(r.iceberg_bf),
            }
            for r in comb_df.itertuples(index=False)
        }
        ds_static[ds] = {"known_ch_map": known_ch_map, "smap": smap}
        pool_stats[ds] = {
            "wide_scored": int(len(wide_df)),
            "mmp_scored": int(len(mmp_df)),
            "combined_unique_scored": int(len(comb_df)),
            "net_new_from_mmp": int(len(comb_df) - len(wide_df)),
        }
        print(f"  [{ds}] wide={len(wide_df):,}, mmp={len(mmp_df):,} -> combined={len(comb_df):,} (+{len(comb_df)-len(wide_df):,} net-new)", flush=True)

    # 2. 5-fold OOF Specialist evaluation on combined wide + mmp pool
    comb_out = BUILD_DIR / "combined_wide_mmp_oof"
    oof_diag: dict[str, Any] = {"policy": asdict(REACH_V2_POLICY), "pool_stats": pool_stats, "modes": {}}

    for mode in ("noref", "twins"):
        all_items: list[dict[str, Any]] = []
        mols_df_by_ds: dict[str, pd.DataFrame] = {}

        for ds in DC.DEV_DATASETS:
            known_ch_map = ds_static[ds]["known_ch_map"]
            smap = ds_static[ds]["smap"]
            wide_g = json.loads((WIDE_CACHE / f"{ds}_{mode}_wide_gen_v1.json").read_text(encoding="utf-8"))
            mmp_g = json.loads((MMP_CACHE / f"{ds}_{mode}_mmp_gen_v1.json").read_text(encoding="utf-8"))

            bdir = base_dirs[(ds, mode)]
            mols_df = pq.read_table(bdir / "molecules.parquet").to_pandas()
            mols_df_by_ds[ds] = mols_df
            mids_ds = mols_df["molecule_id"].astype(str).tolist()
            rk_df = pq.read_table(bdir / "ranked.parquet").to_pandas()
            by_mid = {
                str(mid): grp.sort_values("rank", kind="mergesort").reset_index(drop=True)
                for mid, grp in rk_df.groupby("molecule_id", sort=False)
            }

            mA_map = DRS.merge_reach_v2_sources(mids_ds, wide_g["mA"], mmp_by_mol=mmp_g["mA"])
            mB_map = DRS.merge_reach_v2_sources(mids_ds, wide_g["mB"], mmp_by_mol=mmp_g["mB"])

            for mid in mids_ds:
                df_m = by_mid.get(mid)
                if df_m is None or df_m.empty:
                    continue
                tkeys = truth.get(mid, set())
                rows_A = df_m.to_dict(orient="records")
                rows_B = df_m[~df_m["key"].astype(str).isin(tkeys)].reset_index(drop=True).to_dict(orient="records")

                def _prep(krows: list[dict[str, Any]], glist: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], np.ndarray]:
                    ksp = [LIR.known_pure_sp_plus_f(r) for r in krows]
                    fin_all = [x for x in ksp if math.isfinite(x)]
                    fin_top5 = [x for x in ksp[:5] if math.isfinite(x)]
                    k_ch = [known_ch_map.get((mid, str(r["key"])), (np.nan, np.nan, np.nan, np.nan)) for r in krows]
                    k_rk = [x[0] for x in k_ch]
                    k_gl = [x[1] for x in k_ch]
                    k_f1 = [x[2] for x in k_ch]
                    k_f2 = [x[3] for x in k_ch]
                    ctx = {
                        "max_known_sp": max(fin_all) if fin_all else 0.0,
                        "top5_known_sp": max(fin_top5) if fin_top5 else (max(fin_all) if fin_all else 0.0),
                        "med_known_sp": float(np.median(fin_all)) if fin_all else 0.0,
                        "top1_known_sp": fin_all[0] if fin_all else 0.0,
                        "max_known_rk_v": float(np.nanmax(k_rk)) if np.any(np.isfinite(k_rk)) else 0.0,
                        "max_known_glacier_v2": float(np.nanmax(k_gl)) if np.any(np.isfinite(k_gl)) else 0.0,
                        "max_known_flare_v1": float(np.nanmax(k_f1)) if np.any(np.isfinite(k_f1)) else 0.0,
                        "max_known_flare_v2": float(np.nanmax(k_f2)) if np.any(np.isfinite(k_f2)) else 0.0,
                    }
                    fk_to_f: dict[int, tuple[float, int]] = {}
                    for kr in krows:
                        fki = int(kr["formula_key"])
                        if fki not in fk_to_f:
                            fk_to_f[fki] = (float(kr.get("formula", 0.0) or 0.0), int(kr.get("formula_rank", 1)))
                    def_f = fk_to_f[int(krows[0]["formula_key"])] if krows else (0.0, 1)
                    novels: list[dict[str, Any]] = []
                    for g in glist:
                        sc = smap.get((mid, str(g["key"])))
                        if sc is None or not math.isfinite(sc["sp_neural"]):
                            continue
                        f_val, f_rnk = fk_to_f.get(int(g["formula_key"]), def_f)
                        gc = dict(g)
                        gc.update(sc)
                        gc["formula"] = f_val
                        gc["formula_rank"] = f_rnk
                        gc["sp_plus_f"] = sc["sp_neural"] + f_val
                        novels.append(gc)
                    return novels, LIR.extract_pool_features(novels, ctx)

                novA, XA = _prep(rows_A, mA_map.get(mid, []))
                novB, XB = _prep(rows_B, mB_map.get(mid, []))
                yB = np.array([1.0 if str(g["key"]) in tkeys else 0.0 for g in novB], dtype=np.float64)
                fold_s = mol_fold.get(mid, "")
                fold_i = int(fold_s) if fold_s in {"0", "1", "2", "3", "4"} else -1
                all_items.append({
                    "dataset": ds,
                    "molecule_id": mid,
                    "fold": fold_i,
                    "is_np": ds != "gnps_timstof_stress",
                    "is_enveda": ds == "enveda_natural_products",
                    "rows_A": rows_A,
                    "rows_B": rows_B,
                    "novA": novA,
                    "novB": novB,
                    "XA": XA,
                    "XB": XB,
                    "yB": yB,
                })

        fold_models: list[LIR.LocalIsomerSpecialist] = []
        pA_list = [np.zeros(len(it["novA"]), dtype=np.float64) for it in all_items]
        pB_list = [np.zeros(len(it["novB"]), dtype=np.float64) for it in all_items]
        fold_stats: list[dict[str, Any]] = []

        for fold in range(5):
            X_tr = np.vstack([it["XB"] for it in all_items if it["fold"] in {0, 1, 2, 3, 4} and it["fold"] != fold and len(it["XB"]) > 0])
            y_tr = np.concatenate([it["yB"] for it in all_items if it["fold"] in {0, 1, 2, 3, 4} and it["fold"] != fold and len(it["XB"]) > 0])
            w_tr = np.concatenate([
                np.full(len(it["yB"]), 2.0 if it["is_np"] else 1.0, dtype=np.float64)
                for it in all_items if it["fold"] in {0, 1, 2, 3, 4} and it["fold"] != fold and len(it["XB"]) > 0
            ])
            spec = LIR.LocalIsomerSpecialist(random_state=42 + fold).fit(X_tr, y_tr, sample_weight=w_tr)
            fold_models.append(spec)

            ys_np, ps_np = [], []
            top1_np = top2_np = pos_np = 0
            for idx_it, it in enumerate(all_items):
                if it["fold"] != fold:
                    continue
                if len(it["XA"]) > 0:
                    pA_list[idx_it] = spec.predict_proba(it["XA"])
                if len(it["XB"]) > 0:
                    pb = spec.predict_proba(it["XB"])
                    pB_list[idx_it] = pb
                    if it["is_np"]:
                        ys_np.append(it["yB"])
                        ps_np.append(pb)
                        if it["yB"].sum() > 0:
                            pos_np += 1
                            order = np.argsort(-pb, kind="mergesort")
                            if it["yB"][order[0]] > 0.5:
                                top1_np += 1
                            if any(it["yB"][k] > 0.5 for k in order[:2]):
                                top2_np += 1
            ya = np.concatenate(ys_np)
            pa = np.concatenate(ps_np)
            fold_stats.append({
                "fold": fold,
                "np_auroc": round(float(roc_auc_score(ya, pa)), 4),
                "np_ap": round(float(average_precision_score(ya, pa)), 4),
                "np_top1": top1_np,
                "np_top2": top2_np,
                "np_pos": pos_np,
                "np_top2_rate": round(top2_np / max(pos_np, 1), 4),
                "logit_converged": bool(spec.logit_.converged_),
            })

        for idx_it, it in enumerate(all_items):
            if it["fold"] != -1:
                continue
            if len(it["XA"]) > 0:
                pA_list[idx_it] = np.mean([m.predict_proba(it["XA"]) for m in fold_models], axis=0)
            if len(it["XB"]) > 0:
                pB_list[idx_it] = np.mean([m.predict_proba(it["XB"]) for m in fold_models], axis=0)

        oof_diag["modes"][mode] = {
            "folds": fold_stats,
            "mean_np_auroc": round(float(np.mean([f["np_auroc"] for f in fold_stats])), 4),
            "mean_np_ap": round(float(np.mean([f["np_ap"] for f in fold_stats])), 4),
            "total_np_top1": sum(f["np_top1"] for f in fold_stats),
            "total_np_top2": sum(f["np_top2"] for f in fold_stats),
            "total_np_pos": sum(f["np_pos"] for f in fold_stats),
        }

        rows_A_by_ds: dict[str, list[dict[str, Any]]] = {ds: [] for ds in DC.DEV_DATASETS}
        rows_B_by_ds: dict[str, list[dict[str, Any]]] = {ds: [] for ds in DC.DEV_DATASETS}
        admitted_src_B: dict[str, int] = {}
        for it, pA, pB in zip(all_items, pA_list, pB_list):
            ds = it["dataset"]
            mA_res = LIR.admit_specialist_candidates(it["rows_A"], it["novA"], pA, REACH_V2_POLICY, top_k=25)
            mB_res = LIR.admit_specialist_candidates(it["rows_B"], it["novB"], pB, REACH_V2_POLICY, top_k=25)
            rows_A_by_ds[ds].extend(mA_res)
            rows_B_by_ds[ds].extend(mB_res)
            for r in mB_res:
                if r.get("is_generated"):
                    s_tag = str(r.get("source", ""))
                    admitted_src_B[s_tag] = admitted_src_B.get(s_tag, 0) + 1
        oof_diag["modes"][mode]["admitted_condB_by_source"] = admitted_src_B

        for ds in DC.DEV_DATASETS:
            _write_ranked_dir(comb_out / "cond_a" / mode / ds, mols_df_by_ds[ds], rows_A_by_ds[ds])
            _write_ranked_dir(comb_out / "cond_b" / mode / ds, mols_df_by_ds[ds], rows_B_by_ds[ds])
            # Mirror frozen baseline dir layout (`base_a/<mode>/<ds>`) for apples-to-apples `judge.py lao --base-a-dir`
            bdir = base_dirs[(ds, mode)]
            ba_ds = BUILD_DIR / "base_a" / mode / ds
            ba_ds.mkdir(parents=True, exist_ok=True)
            for fname in ("molecules.parquet", "ranked.parquet"):
                dst = ba_ds / fname
                if not dst.is_file():
                    dst.write_bytes((bdir / fname).read_bytes())

    # 3. Official judge.py lao --tier dev04 (noref & twins, apples-to-apples --base-a-dir -> live_vs_cube_baseline=false)
    judge_records: dict[str, Any] = {}
    for mode in ("noref", "twins"):
        out_json = RESULTS_DIR / f"judge_lao_combined_{mode}_dev04.json"
        cmd = [
            sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"),
            "lao",
            "--base-a-dir", str(BUILD_DIR / "base_a" / mode),
            "--cond-a-dir", str(comb_out / "cond_a" / mode),
            "--cond-b-dir", str(comb_out / "cond_b" / mode),
            "--mode", mode,
            "--tier", "dev04",
            "--out-json", str(out_json),
            "--no-log",
        ]
        subprocess.run(cmd, check=True)
        judge_records[mode] = json.loads(out_json.read_text(encoding="utf-8"))

    # 4. Paired bootstrap vs deep_reach_wide & vs vanilla deep_reach
    masks = J.build_slice_masks(molecules, tier="dev04")
    paired_vs_wide = _compute_paired_table(base_dirs, comb_out, REF_WIDE_DIR, truth, molecules, masks)
    DC._atomic_write_json(RESULTS_DIR / "paired_vs_deep_reach_wide.json", paired_vs_wide)
    paired_vs_vanilla = _compute_paired_table(base_dirs, comb_out, REF_VANILLA_DR_DIR, truth, molecules, masks)
    DC._atomic_write_json(RESULTS_DIR / "paired_vs_vanilla_wide.json", paired_vs_vanilla)

    oof_diag["elapsed_seconds"] = round(time.time() - t0, 2)
    DC._atomic_write_json(RESULTS_DIR / "oof_combined_diagnostics.json", oof_diag)
    print(f"Part 1 finished in {oof_diag['elapsed_seconds']}s", flush=True)
    return {"oof_diag": oof_diag, "judge": judge_records, "paired_vs_wide": paired_vs_wide, "paired_vs_vanilla": paired_vs_vanilla}


def run_live_timsbench_e2e() -> dict[str, Any]:
    t0 = time.time()
    print("\n=== Part 2: Live End-to-End Verification on timsbench_plant_standards (17 mols, noref) ===", flush=True)
    pcfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_reach_v2", kaggle_mode=False)
    opts = pcfg.to_stage_kwargs(include_defaults=True)

    ds = "timsbench_plant_standards"
    ev_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
    cands_dir = ev_dir / "formula_to_isomer"
    spectra_p = ev_dir / "spectra" / "spectra.parquet"
    hide_p = ev_dir / "hide_noref.parquet"
    live_out = BUILD_DIR / "live_timsbench_reach_v2"

    IR_STAGE.run(
        candidates=cands_dir,
        spectra=spectra_p,
        out=live_out,
        hide=hide_p,
        processes=8,
        threads=4,
        **opts,
    )
    elapsed_total = round(time.time() - t0, 2)

    rec = json.loads((live_out / "record.json").read_text(encoding="utf-8"))
    rk_df = pq.read_table(live_out / "ranked.parquet").to_pandas()
    mols_df = pq.read_table(live_out / "molecules.parquet").to_pandas()

    # Compare against frozen baseline wave_d_s4_t1a on timsbench_plant_standards (noref)
    base_dir = FB.resolve_baseline_dirs("wave_d_s4_t1a", [ds], ["noref"])[(ds, "noref")]
    base_df = pq.read_table(base_dir / "ranked.parquet").to_pandas()
    cdir = DC.resolve_cube_dir()
    _, _, base_cube, _ = DC.load_cube(cdir, channels=[])
    truth = J._load_truth_keys([ds], base=base_cube)

    # Verify hard zero-harm invariants
    is_gen = rk_df["source"].astype(str).str.startswith(("local_spec_", "deep_reach_"))
    gen_df = rk_df[is_gen]
    scores_all = rk_df["score"].to_numpy(np.float64)
    n_nonfinite = int((~np.isfinite(scores_all)).sum())
    gen_per_mol = gen_df.groupby("molecule_id").size() if len(gen_df) > 0 else pd.Series(dtype=int)
    max_gen_per_mol = int(gen_per_mol.max()) if len(gen_per_mol) > 0 else 0
    min_gen_rank = int(gen_df["rank"].min()) if len(gen_df) > 0 else None
    max_gen_prior = float(gen_df["prior"].abs().max()) if len(gen_df) > 0 else 0.0
    any_gen_promoted = bool(gen_df["promoted"].any()) if len(gen_df) > 0 else False

    # Verify top-1 parity with baseline and zero generated candidates in protected ranks 1..3
    top1_match = True
    h_top1_harm = 0
    for mid, grp_b in base_df.groupby("molecule_id", sort=False):
        grp_b = grp_b.sort_values("rank")
        grp_r = rk_df[rk_df["molecule_id"] == mid].sort_values("rank")
        if grp_b.head(1)["key"].tolist() != grp_r.head(1)["key"].tolist():
            top1_match = False
        tkeys = truth.get(str(mid), set())
        b_top1 = str(grp_b.iloc[0]["key"]) in tkeys if len(grp_b) > 0 else False
        r_top1 = str(grp_r.iloc[0]["key"]) in tkeys if len(grp_r) > 0 else False
        if b_top1 and not r_top1:
            h_top1_harm += 1
    zero_gen_in_top3 = bool(min_gen_rank is None or min_gen_rank >= 4)

    dr_info = rec.get("deep_reach", {})
    dr_sec = float(dr_info.get("seconds", 0.0))
    # Conservative Kaggle 2x T4 400-mol estimate:
    # CPU 17-mol deep_reach time -> GPU speeds Stage-2 neural scoring ~10-15x; Stage-1 FLARE v2 + ens4 ~5x.
    # Also cross-check against measured Colab T4 throughput (~12.5 min for 400 mols on 2x T4).
    sec_per_mol_cpu = dr_sec / max(1, len(mols_df))
    est_400mol_cpu_min = round(sec_per_mol_cpu * 400.0 / 60.0, 1)
    # Stage-2 neural scoring is ~75% of deep_reach time on CPU and gets ~8x GPU speedup on 2x T4;
    # Stage-1 RDKit + FLARE v2 gets ~3x speedup -> blended ~4-5x speedup on 2x T4.
    est_400mol_2xt4_min = round(est_400mol_cpu_min / 4.5, 1)

    live_summary = {
        "dataset": ds,
        "mode": "noref",
        "profile": "wave_d_s4_t1a_reach_v2",
        "n_molecules": int(len(mols_df)),
        "total_rows": int(len(rk_df)),
        "n_nonfinite_scores": n_nonfinite,
        "n_generated_admitted": int(len(gen_df)),
        "max_gen_per_mol": max_gen_per_mol,
        "min_gen_rank": min_gen_rank,
        "max_gen_abs_prior": max_gen_prior,
        "any_gen_promoted": any_gen_promoted,
        "top1_identical_to_baseline": top1_match,
        "zero_gen_in_top3": zero_gen_in_top3,
        "H_top1_harm_count": h_top1_harm,
        "H_top1": round(float(h_top1_harm) / max(1, len(mols_df)), 4),
        "deep_reach_telemetry": dr_info,
        "stage_timing_s": rec.get("timing_s", {}),
        "wall_clock_total_s": elapsed_total,
        "cpu_deep_reach_s_per_mol": round(sec_per_mol_cpu, 2),
        "projected_kaggle_400mol_cpu_min": est_400mol_cpu_min,
        "projected_kaggle_400mol_2xT4_min": est_400mol_2xt4_min,
        "invariants_passed": (
            n_nonfinite == 0
            and max_gen_per_mol <= 2
            and zero_gen_in_top3
            and max_gen_prior == 0.0
            and not any_gen_promoted
            and top1_match
            and h_top1_harm == 0
        ),
    }
    DC._atomic_write_json(RESULTS_DIR / "live_timsbench_e2e.json", live_summary)
    assert live_summary["invariants_passed"], f"Live timsbench invariant failed: {live_summary}"
    print(f"Part 2 PASSED in {elapsed_total}s (deep_reach={dr_sec}s, admitted={len(gen_df)}, H_top1=0.0000)", flush=True)
    return live_summary


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--only-live", action="store_true")
    args = ap.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    if not args.only_live:
        p1 = run_combined_dev04_lao()
        print("\n=== PART 1 SUMMARY ===")
        for mode in ("noref", "twins"):
            j = p1["judge"][mode]
            np_a = j["slices"]["np_annotated"]
            ev = j["slices"]["enveda_0_4"]
            pc = j["slices"]["dev_pubchem_only"]
            print(
                f"[{mode}] verdict={j['verdict']} (live_vs_cube={j['live_vs_cube_baseline']}) | "
                f"np_annotated Net@25%={np_a['net_p25']:+.4f} (H_top1={np_a['H_top1']:.4f}, Hit@25={np_a['G_hit25']:.4f}) | "
                f"enveda={ev['net_p25']:+.4f} (Hit@25={ev['G_hit25']:.4f}) | pubchem={pc['net_p25']:+.4f}"
            )
        pw = p1["paired_vs_wide"]["modes"]["noref"]
        print(
            f"[paired vs deep_reach_wide noref] np_annotated={pw['np_annotated']['delta_net25']:+.4f} {pw['np_annotated']['delta_net25_ci95']} | "
            f"enveda={pw['enveda_0_4']['delta_net25']:+.4f} {pw['enveda_0_4']['delta_net25_ci95']} | "
            f"dev_0_4={pw['dev_0_4']['delta_net25']:+.4f} {pw['dev_0_4']['delta_net25_ci95']}"
        )
    p2 = run_live_timsbench_e2e()
    print(f"[live timsbench] invariants_passed={p2['invariants_passed']}, admitted={p2['n_generated_admitted']}, deep_reach_s={p2['deep_reach_telemetry'].get('seconds')}, est_2xT4_400mol_min={p2['projected_kaggle_400mol_2xT4_min']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
