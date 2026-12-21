"""Emit leak-free 5-fold OOF ranked_dirs for LocalIsomerSpecialist and run paired bootstrap vs deep_reach."""
from __future__ import annotations

import argparse
from dataclasses import asdict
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
from sklearn.metrics import average_precision_score, roc_auc_score

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import scorers
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.paths import OUT

RES_DIR = Path(__file__).resolve().parent
OUT_ROOT = OUT / "track2_local_isomer_reranker" / "oof_specialist"
PROD_MODEL_DIR = OUT / "track2_local_isomer_reranker" / "production_specialist"
BOOT = 10_000
BOOT_SEED = 2026


def _write_ranked_dir(out_dir: Path, mols_df: pd.DataFrame, rows: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), out_dir / "molecules.parquet", compression="zstd")
    if rows:
        df = pd.DataFrame(rows)
    else:
        df = pd.DataFrame(columns=["molecule_id", "key", "rank", "source", "is_generated", "prior"])
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_dir / "ranked.parquet", compression="zstd")


def _paired_boot_ci(diff_vec: np.ndarray, n_boot: int = BOOT, seed: int = BOOT_SEED) -> list[float]:
    n = len(diff_vec)
    if n == 0 or np.all(np.abs(diff_vec) <= 1e-15):
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for s in range(0, n_boot, 1000):
        k = min(1000, n_boot - s)
        means[s : s + k] = diff_vec[rng.integers(0, n, size=(k, n))].mean(axis=1)
    return [round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)]


def _score_dir_all_ds(root_dir: Path, mode: str, truth: dict[str, set[str]]) -> pd.DataFrame:
    parts = []
    for ds in DC.DEV_DATASETS:
        d = root_dir / mode / ds
        if (d / "ranked.parquet").is_file():
            df = J.score_ranked_dir(d, truth)
            df = df.rename(columns={"place": f"place_{mode}", "rr": f"rr_{mode}"})
            parts.append(df)
    return pd.concat(parts, ignore_index=True)


def run_all(deep_reach_dir: Path) -> dict[str, Any]:
    t0 = time.time()
    dr_dir = deep_reach_dir.expanduser().resolve()
    SCORE_CACHE = dr_dir / "score_cache"
    BASE_A = dr_dir / "base_a"
    VANILLA_DR = dr_dir / "unified"

    policy = LIR.DEFAULT_SPECIALIST_POLICY
    policy.validate()

    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    truth = J._load_truth_keys(DC.DEV_DATASETS, base=base)
    spec_w = J.preset_arrangement("wave_d_s4")

    mol_fold = dict(zip(molecules["molecule_id"].astype(str), molecules["fold"].astype(str)))

    # Pre-load per-dataset cube channel maps & stage2 scores once
    ds_static: dict[str, dict[str, Any]] = {}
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

        score_df = pq.read_table(SCORE_CACHE / f"{ds}_stage2_scores.parquet").to_pandas()
        vm = score_df["molecule_id"].astype(str).map(mol_to_idx)
        valid_mask = vm.notna().to_numpy()
        score_df = score_df.loc[valid_mask].reset_index(drop=True)
        vm_arr = vm.loc[valid_mask].to_numpy(np.int64)
        rk_v = VNS._map_virtual_ranker_zscore(
            [score_df[c].to_numpy(np.float64) for c in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")],
            vm_arr,
            known["rk_stats"],
        )
        sp_v = VNS._compute_virtual_combiner_sp(
            vm_arr,
            rk_v,
            score_df["glacier_v2"].to_numpy(np.float64),
            score_df["flare_v1"].to_numpy(np.float64),
            score_df["flare_v2"].to_numpy(np.float64),
            score_df["iceberg_bf"].to_numpy(np.float64),
            known["cv2_cfg"],
            known["comb_offsets"],
        )
        score_df["rk_v"] = rk_v
        score_df["sp_neural"] = sp_v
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
            for r in score_df.itertuples(index=False)
        }
        ds_static[ds] = {"known_ch_map": known_ch_map, "smap": smap}

    oof_diag: dict[str, Any] = {"policy": asdict(policy), "modes": {}}

    for mode in ("noref", "twins"):
        # Build per-molecule feature matrices across all 4 dev datasets
        all_items: list[dict[str, Any]] = []
        mols_df_by_ds: dict[str, pd.DataFrame] = {}

        for ds in DC.DEV_DATASETS:
            known_ch_map = ds_static[ds]["known_ch_map"]
            smap = ds_static[ds]["smap"]
            gen_data = json.loads((SCORE_CACHE / f"{ds}_{mode}_gen_v1.json").read_text(encoding="utf-8"))
            mA_map, mB_map = gen_data["mA"], gen_data["mB"]

            bdir = BASE_A / mode / ds
            mols_df = pq.read_table(bdir / "molecules.parquet").to_pandas()
            mols_df_by_ds[ds] = mols_df
            rk_df = pq.read_table(bdir / "ranked.parquet").to_pandas()
            by_mid = {
                str(mid): grp.sort_values("rank", kind="mergesort").reset_index(drop=True)
                for mid, grp in rk_df.groupby("molecule_id", sort=False)
            }

            for mid in mols_df["molecule_id"].astype(str).tolist():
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

        # Strictly leak-free 5-fold OOF fit & predict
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

            # Predict held-out fold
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
                "min_mono_weight": round(float(min(
                    spec.logit_.w_[j] for j, f in enumerate(LIR.SPECIALIST_FEATURES) if f in LIR.MONOTONE_POS_FEATURES
                )), 6),
            })

        # Non-dev04 molecules (fold == -1, e.g. 32 external_check rows in dev datasets) scored with 5-fold mean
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

        # Emit Condition A & Condition B ranked_dirs per dataset
        rows_A_by_ds: dict[str, list[dict[str, Any]]] = {ds: [] for ds in DC.DEV_DATASETS}
        rows_B_by_ds: dict[str, list[dict[str, Any]]] = {ds: [] for ds in DC.DEV_DATASETS}
        for it, pA, pB in zip(all_items, pA_list, pB_list):
            ds = it["dataset"]
            rows_A_by_ds[ds].extend(LIR.admit_specialist_candidates(it["rows_A"], it["novA"], pA, policy, top_k=25))
            rows_B_by_ds[ds].extend(LIR.admit_specialist_candidates(it["rows_B"], it["novB"], pB, policy, top_k=25))

        for ds in DC.DEV_DATASETS:
            _write_ranked_dir(OUT_ROOT / "cond_a" / mode / ds, mols_df_by_ds[ds], rows_A_by_ds[ds])
            _write_ranked_dir(OUT_ROOT / "cond_b" / mode / ds, mols_df_by_ds[ds], rows_B_by_ds[ds])

        # Fit & save deterministic production specialist strictly on dev folds 0-4 (noref mB)
        if mode == "noref":
            dev_items = [it for it in all_items if it["fold"] in {0, 1, 2, 3, 4} and len(it["XB"]) > 0]
            X_prod = np.vstack([it["XB"] for it in dev_items])
            y_prod = np.concatenate([it["yB"] for it in dev_items])
            w_prod = np.concatenate([
                np.full(len(it["yB"]), 2.0 if it["is_np"] else 1.0, dtype=np.float64)
                for it in dev_items
            ])
            prod_prov = {
                "train_folds": [0, 1, 2, 3, 4],
                "train_mode": "noref_mB",
                "n_train_molecules": len(dev_items),
                "n_train_rows": int(len(y_prod)),
                "n_train_positives": int(y_prod.sum()),
                "np_sample_weight": 2.0,
                "gnps_sample_weight": 1.0,
                "casmi_reads": 0,
                "final_slice_t1_overlap": 0,
            }
            _, prod_rec = LIR.fit_production_specialist(
                X_prod,
                y_prod,
                sample_weight=w_prod,
                out_dir=PROD_MODEL_DIR,
                policy=policy,
                provenance=prod_prov,
                random_state=42,
            )
            if prod_rec is not None:
                RES_DIR.mkdir(parents=True, exist_ok=True)
                (RES_DIR / "production_specialist.record.json").write_text(
                    json.dumps(prod_rec, indent=2) + "\n", encoding="utf-8"
                )

    # Paired bootstrap comparison: Local-Isomer Specialist vs Vanilla deep_reach
    masks = J.build_slice_masks(molecules, tier="dev04")
    # Also add np_cho mask if available from molecules/base
    cho_mids = set(
        base.loc[base["formula"].astype(str).str.match(r"^C\d+H\d+O\d*$"), "molecule_id"].astype(str)
    ) if "formula" in base.columns else set()
    mids = molecules["molecule_id"].astype(str).tolist()
    if cho_mids:
        masks["np_cho"] = masks["np_0_4"] & molecules["molecule_id"].astype(str).isin(cho_mids).to_numpy()

    paired_out: dict[str, Any] = {"modes": {}}
    for mode in ("noref", "twins"):
        bA = _score_dir_all_ds(BASE_A, mode, truth).set_index("molecule_id").reindex(mids)
        spA = _score_dir_all_ds(OUT_ROOT / "cond_a", mode, truth).set_index("molecule_id").reindex(mids)
        spB = _score_dir_all_ds(OUT_ROOT / "cond_b", mode, truth).set_index("molecule_id").reindex(mids)
        drA = _score_dir_all_ds(VANILLA_DR / "cond_a", mode, truth).set_index("molecule_id").reindex(mids)
        drB = _score_dir_all_ds(VANILLA_DR / "cond_b", mode, truth).set_index("molecule_id").reindex(mids)

        rr_bA = np.nan_to_num(bA[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
        rr_spA = np.nan_to_num(spA[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
        rr_spB = np.nan_to_num(spB[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
        rr_drA = np.nan_to_num(drA[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
        rr_drB = np.nan_to_num(drB[f"rr_{mode}"].to_numpy(np.float64), nan=0.0)
        pl_spB = spB[f"place_{mode}"].to_numpy(np.float64)
        pl_drB = drB[f"place_{mode}"].to_numpy(np.float64)

        h_sp = rr_spA - rr_bA
        h_dr = rr_drA - rr_bA
        hit_sp = (np.isfinite(pl_spB) & (pl_spB <= 25)).astype(np.float64)
        hit_dr = (np.isfinite(pl_drB) & (pl_drB <= 25)).astype(np.float64)

        slice_res: dict[str, Any] = {}
        for sname in ("np_annotated", "enveda_0_4", "dev_pubchem_only", "np_0_4", "np_cho", "np_light_le348", "np_heavy_gt348", "dev_0_4"):
            if sname not in masks:
                continue
            m = masks[sname]
            n = int(m.sum())
            if n == 0:
                continue
            d_net25 = (0.75 * h_sp[m] + 0.25 * rr_spB[m]) - (0.75 * h_dr[m] + 0.25 * rr_drB[m])
            d_net35 = (0.65 * h_sp[m] + 0.35 * rr_spB[m]) - (0.65 * h_dr[m] + 0.35 * rr_drB[m])
            d_g = rr_spB[m] - rr_drB[m]
            d_hit = hit_sp[m] - hit_dr[m]
            d_h = h_sp[m] - h_dr[m]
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
                "delta_H_mrr25_ci95": _paired_boot_ci(d_h),
                "sp_net25": round(float((0.75 * h_sp[m] + 0.25 * rr_spB[m]).mean()), 4),
                "dr_net25": round(float((0.75 * h_dr[m] + 0.25 * rr_drB[m]).mean()), 4),
                "sp_hit25": round(float(hit_sp[m].mean()), 4),
                "dr_hit25": round(float(hit_dr[m].mean()), 4),
            }
        paired_out["modes"][mode] = slice_res

    RES_DIR.mkdir(parents=True, exist_ok=True)
    (RES_DIR / "oof_diagnostics.json").write_text(json.dumps(oof_diag, indent=2), encoding="utf-8")
    (RES_DIR / "paired_vs_deep_reach.json").write_text(json.dumps(paired_out, indent=2), encoding="utf-8")
    print(f"Finished OOF emission + paired bootstrap vs deep_reach in {time.time() - t0:.1f}s")
    for mode in ("noref", "twins"):
        print(f"\n=== Paired Bootstrap: Specialist vs Vanilla deep_reach ({mode}) ===")
        for sname, r in paired_out["modes"][mode].items():
            print(
                f"  {sname:17s} (n={r['n']:4d}) | "
                f"dNet25={r['delta_net25']:+.4f} {r['delta_net25_ci95']} ({r['dr_net25']:+.4f}->{r['sp_net25']:+.4f}) | "
                f"dNet35={r['delta_net35']:+.4f} {r['delta_net35_ci95']} | "
                f"dHit25={r['delta_G_hit25']*100:+5.2f}pp ({r['dr_hit25']*100:.1f}%->{r['sp_hit25']*100:.1f}%) | "
                f"dH={r['delta_H_mrr25']:+.4f}"
            )
    return paired_out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Emit leak-free 5-fold OOF ranked_dirs and fit production specialist.")
    ap.add_argument(
        "--deep-reach-dir",
        type=Path,
        default=OUT / "track3_deep_reach",
        help="Path to deep_reach build dir containing score_cache/, base_a/, and unified/",
    )
    args = ap.parse_args(argv)
    run_all(args.deep_reach_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
