"""Leak-free 5-fold OOF benchmark for the Zero-Prior Local-Isomer Specialist Reranker."""
from __future__ import annotations

import argparse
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
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import scorers
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.paths import OUT


def fit_monotone_logistic(X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None, l2: float = 1.0) -> dict[str, Any]:
    """Fit L2-regularized logistic regression with w_j >= 0 on MONOTONE_POS_FEATURES."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    Xs = (X - mu) / sd
    n, d = Xs.shape
    sw = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    sw = sw / np.mean(sw)

    bounds = [(None, None)]  # intercept
    for feat in LIR.SPECIALIST_FEATURES:
        if feat in LIR.MONOTONE_POS_FEATURES:
            bounds.append((0.0, None))
        else:
            bounds.append((None, None))

    def obj_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        b = params[0]
        w = params[1:]
        z = b + Xs @ w
        p = expit(z)
        # Numerically stable log-loss
        loss_vec = np.logaddexp(0.0, z) - y * z
        loss = float(np.mean(sw * loss_vec) + 0.5 * (l2 / n) * np.sum(w * w))
        diff = sw * (p - y) / n
        gb = float(np.sum(diff))
        gw = Xs.T @ diff + (l2 / n) * w
        return loss, np.concatenate([[gb], gw])

    x0 = np.zeros(d + 1, dtype=np.float64)
    res = minimize(obj_and_grad, x0, method="L-BFGS-B", jac=True, bounds=bounds)
    return {
        "mu": mu,
        "sd": sd,
        "b": float(res.x[0]),
        "w": res.x[1:].copy(),
        "success": bool(res.success),
    }


def predict_monotone_logistic(model: dict[str, Any], X: np.ndarray) -> np.ndarray:
    Xs = (X - model["mu"]) / model["sd"]
    return expit(model["b"] + Xs @ model["w"])


def load_dev04_dataset_data(mode: str = "noref", deep_reach_dir: Path | None = None) -> dict[str, Any]:
    """Load all dev04 molecules, known rows, generated candidates, and Stage-2 neural scores."""
    dr_dir = (deep_reach_dir or (OUT / "track3_deep_reach")).expanduser().resolve()
    SCORE_CACHE = dr_dir / "score_cache"
    BASE_A = dr_dir / "base_a"
    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    truth = J._load_truth_keys(DC.DEV_DATASETS, base=base)
    spec_w = J.preset_arrangement("wave_d_s4")

    mol_fold = dict(zip(molecules["molecule_id"].astype(str), molecules["fold"].astype(str)))
    mol_pubchem = dict(zip(molecules["molecule_id"].astype(str), molecules["pubchem_only"].astype(bool)))
    mol_ds = dict(zip(molecules["molecule_id"].astype(str), molecules["dataset"].astype(str)))
    mol_is_dev04 = dict(zip(molecules["molecule_id"].astype(str), molecules["is_dev04"].astype(bool)))

    # Pre-index cube channel lookup by (dataset, molecule_id, key) for known candidates' pure channels
    entries: list[dict[str, Any]] = []
    for ds in DC.DEV_DATASETS:
        known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
        mols = known["mols"]
        if not mols:
            continue
        mol_to_idx = {str(m): i for i, m in enumerate(mols)}

        # Compute known candidate per-channel values from cube
        ds_sub_idx = np.flatnonzero(base["dataset"].astype(str).to_numpy() == ds)
        rk_parts = [J._resolve_col(channels, base, col_ref)[ds_sub_idx] for col_ref in spec_w["ranker_cols"]]
        rk_z_all = scorers.combine_checkpoint_cosines(rk_parts, known["mol_arr"], mode="zscore_mean")
        gl_all = J._resolve_col(channels, base, spec_w["glacier_col"])[ds_sub_idx]
        f1_all = J._resolve_col(channels, base, spec_w["flare_v1_col"])[ds_sub_idx]
        f2_all = J._resolve_col(channels, base, spec_w["flare_v2_col"])[ds_sub_idx]
        keys_all = base["key"].astype(str).to_numpy()[ds_sub_idx]
        mids_all = base["molecule_id"].astype(str).to_numpy()[ds_sub_idx]

        # Build fast per-(mid, key) channel map for known candidates
        known_ch_map: dict[tuple[str, str], tuple[float, float, float, float]] = {}
        for m_s, k_s, r_v, g_v, f1_v, f2_v in zip(mids_all, keys_all, rk_z_all, gl_all, f1_all, f2_all):
            known_ch_map[(m_s, k_s)] = (float(r_v), float(g_v), float(f1_v), float(f2_v))

        # Load Stage-2 scores
        score_df = pq.read_table(SCORE_CACHE / f"{ds}_stage2_scores.parquet").to_pandas()
        vm = score_df["molecule_id"].astype(str).map(mol_to_idx)
        valid_mask = vm.notna().to_numpy()
        score_df = score_df.loc[valid_mask].reset_index(drop=True)
        vm_arr = vm.loc[valid_mask].to_numpy(np.int64)
        rk_v = VNS._map_virtual_ranker_zscore(
            [
                score_df["cos_A_ema"].to_numpy(np.float64),
                score_df["cos_B_ema"].to_numpy(np.float64),
                score_df["cos_sim67"].to_numpy(np.float64),
                score_df["cos_final30B"].to_numpy(np.float64),
            ],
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
        smap: dict[tuple[str, str], dict[str, float]] = {}
        for r in score_df.itertuples(index=False):
            smap[(str(r.molecule_id), str(r.key))] = {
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

        gen_data = json.loads((SCORE_CACHE / f"{ds}_{mode}_gen_v1.json").read_text(encoding="utf-8"))
        mA_map, mB_map = gen_data["mA"], gen_data["mB"]

        rk_df = pq.read_table(BASE_A / mode / ds / "ranked.parquet").to_pandas()
        by_mid = {
            str(mid): grp.sort_values("rank", kind="mergesort").reset_index(drop=True)
            for mid, grp in rk_df.groupby("molecule_id", sort=False)
        }

        for mid in mols:
            if not mol_is_dev04.get(mid, False):
                continue
            fold_s = mol_fold.get(mid, "")
            if fold_s not in {"0", "1", "2", "3", "4"}:
                continue
            df_m = by_mid.get(mid)
            if df_m is None or df_m.empty:
                continue
            tkeys = truth.get(mid, set())
            rows_A = df_m.to_dict(orient="records")
            rows_B = df_m[~df_m["key"].astype(str).isin(tkeys)].reset_index(drop=True).to_dict(orient="records")

            def _prep(krows: list[dict[str, Any]], glist: list[dict[str, Any]]) -> tuple[dict[str, float], list[dict[str, Any]], np.ndarray]:
                ksp = [LIR.known_pure_sp_plus_f(r) for r in krows]
                fin_all = [x for x in ksp if math.isfinite(x)]
                fin_top5 = [x for x in ksp[:5] if math.isfinite(x)]
                k_rk = [known_ch_map.get((mid, str(r["key"])), (np.nan, np.nan, np.nan, np.nan))[0] for r in krows]
                k_gl = [known_ch_map.get((mid, str(r["key"])), (np.nan, np.nan, np.nan, np.nan))[1] for r in krows]
                k_f1 = [known_ch_map.get((mid, str(r["key"])), (np.nan, np.nan, np.nan, np.nan))[2] for r in krows]
                k_f2 = [known_ch_map.get((mid, str(r["key"])), (np.nan, np.nan, np.nan, np.nan))[3] for r in krows]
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
                X = LIR.extract_pool_features(novels, ctx)
                return ctx, novels, X

            ctxA, novA, XA = _prep(rows_A, mA_map.get(mid, []))
            ctxB, novB, XB = _prep(rows_B, mB_map.get(mid, []))
            yB = np.array([1.0 if str(g["key"]) in tkeys else 0.0 for g in novB], dtype=np.float64)

            # Base Condition A rank/RR
            base_place = next((i for i, r in enumerate(rows_A[:25], 1) if str(r["key"]) in tkeys), 0)
            base_rr = 1.0 / base_place if base_place > 0 else 0.0

            entries.append({
                "molecule_id": mid,
                "dataset": ds,
                "fold": int(fold_s),
                "is_np": ds != "gnps_timstof_stress",
                "is_enveda": ds == "enveda_natural_products",
                "pubchem_only": mol_pubchem.get(mid, False),
                "truth": tkeys,
                "rows_A": rows_A,
                "rows_B": rows_B,
                "novA": novA,
                "novB": novB,
                "XA": XA,
                "XB": XB,
                "yB": yB,
                "base_place": base_place,
                "base_rr": base_rr,
            })
    return {"entries": entries, "molecules": molecules}


def eval_entries_policy(entries: list[dict[str, Any]], probs_A: list[np.ndarray], probs_B: list[np.ndarray], pol: LIR.SpecialistAdmissionPolicy) -> dict[str, Any]:
    """Fast exact Condition A / Condition B LAO evaluation across key slices."""
    n = len(entries)
    h_vec = np.zeros(n, dtype=np.float64)
    h_top1 = np.zeros(n, dtype=np.float64)
    g_vec = np.zeros(n, dtype=np.float64)
    g_hit = np.zeros(n, dtype=np.float64)
    n_gen = np.zeros(n, dtype=np.float64)
    is_np = np.zeros(n, dtype=bool)
    is_env = np.zeros(n, dtype=bool)
    is_pub = np.zeros(n, dtype=bool)

    for i, e in enumerate(entries):
        is_np[i] = e["is_np"]
        is_env[i] = e["is_enveda"]
        is_pub[i] = e["pubchem_only"]
        tkeys = e["truth"]

        mA = LIR.admit_specialist_candidates(e["rows_A"], e["novA"], probs_A[i], pol, top_k=25)
        plA = next((int(r["rank"]) for r in mA if str(r["key"]) in tkeys), 0)
        rrA = 1.0 / plA if plA > 0 else 0.0
        h_vec[i] = rrA - e["base_rr"]
        h_top1[i] = (1.0 if plA == 1 else 0.0) - (1.0 if e["base_place"] == 1 else 0.0)
        n_gen[i] = sum(1 for r in mA if r.get("is_generated", False))

        mB = LIR.admit_specialist_candidates(e["rows_B"], e["novB"], probs_B[i], pol, top_k=25)
        plB = next((int(r["rank"]) for r in mB if str(r["key"]) in tkeys), 0)
        g_vec[i] = 1.0 / plB if plB > 0 else 0.0
        g_hit[i] = 1.0 if plB > 0 else 0.0

    out: dict[str, Any] = {}
    slices = {
        "np_annotated": is_np & (~is_pub),
        "np_0_4": is_np,
        "enveda_0_4": is_env,
        "dev_pubchem_only": is_pub,
        "dev_0_4": np.ones(n, dtype=bool),
    }
    for sname, m in slices.items():
        hv = h_vec[m]
        gv = g_vec[m]
        out[sname] = {
            "n": int(m.sum()),
            "H": float(hv.mean()),
            "H_top1": float(h_top1[m].mean()),
            "G": float(gv.mean()),
            "Hit25": float(g_hit[m].mean()),
            "mean_gen": float(n_gen[m].mean()),
            "Net25": float((0.75 * hv + 0.25 * gv).mean()),
            "Net35": float((0.65 * hv + 0.35 * gv).mean()),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="5-fold OOF benchmark for Zero-Prior Local-Isomer Specialist.")
    ap.add_argument("--deep-reach-dir", type=Path, default=OUT / "track3_deep_reach", help="Path to deep_reach build dir")
    args = ap.parse_args(argv)
    t0 = time.time()
    data = load_dev04_dataset_data(mode="noref", deep_reach_dir=args.deep_reach_dir)
    entries = data["entries"]
    print(f"Loaded {len(entries)} dev04 molecules in {time.time() - t0:.1f}s")

    # 5-fold OOF training & prediction
    models_cfg = [
        ("mono_logit_mB", "logit", False, 5.0),
        ("mono_logit_mBmA", "logit", True, 5.0),
        ("mono_hgbr_mB", "hgbr", False, 5.0),
        ("mono_hgbr_mBmA", "hgbr", True, 5.0),
    ]
    oof_preds: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}

    for mname, mtype, use_mA, l2 in models_cfg:
        pA_all: list[np.ndarray] = [np.zeros(len(e["novA"]), dtype=np.float64) for e in entries]
        pB_all: list[np.ndarray] = [np.zeros(len(e["novB"]), dtype=np.float64) for e in entries]
        for fold in range(5):
            X_tr_list = []
            y_tr_list = []
            w_tr_list = []
            for e in entries:
                if e["fold"] == fold:
                    continue
                if len(e["XB"]) > 0:
                    X_tr_list.append(e["XB"])
                    y_tr_list.append(e["yB"])
                    # Upweight NP molecules slightly (2x) so GNPS doesn't dominate
                    w_m = 2.0 if e["is_np"] else 1.0
                    w_tr_list.append(np.full(len(e["yB"]), w_m, dtype=np.float64))
                if use_mA and len(e["XA"]) > 0:
                    X_tr_list.append(e["XA"])
                    y_tr_list.append(np.zeros(len(e["XA"]), dtype=np.float64))
                    w_m = (2.0 if e["is_np"] else 1.0) * 0.5
                    w_tr_list.append(np.full(len(e["XA"]), w_m, dtype=np.float64))
            X_tr = np.vstack(X_tr_list)
            y_tr = np.concatenate(y_tr_list)
            w_tr = np.concatenate(w_tr_list)

            if mtype == "logit":
                mdl = fit_monotone_logistic(X_tr, y_tr, sample_weight=w_tr, l2=l2)
                for idx_e, e in enumerate(entries):
                    if e["fold"] != fold:
                        continue
                    if len(e["XA"]) > 0:
                        pA_all[idx_e] = predict_monotone_logistic(mdl, e["XA"])
                    if len(e["XB"]) > 0:
                        pB_all[idx_e] = predict_monotone_logistic(mdl, e["XB"])
            else:
                clf = HistGradientBoostingClassifier(
                    max_iter=150,
                    learning_rate=0.05,
                    max_depth=3,
                    max_leaf_nodes=12,
                    min_samples_leaf=30,
                    l2_regularization=5.0,
                    monotonic_cst=LIR.monotone_constraints_vector(),
                    random_state=42 + fold,
                )
                clf.fit(X_tr, y_tr.astype(int), sample_weight=w_tr)
                for idx_e, e in enumerate(entries):
                    if e["fold"] != fold:
                        continue
                    if len(e["XA"]) > 0:
                        pA_all[idx_e] = clf.predict_proba(e["XA"])[:, 1]
                    if len(e["XB"]) > 0:
                        pB_all[idx_e] = clf.predict_proba(e["XB"])[:, 1]
        oof_preds[mname] = (pA_all, pB_all)

    # Also add 50/50 blend of mono_logit_mBmA + mono_hgbr_mBmA and mono_logit_mB + mono_hgbr_mB
    for tag, a_k, b_k in [
        ("blend_mB", "mono_logit_mB", "mono_hgbr_mB"),
        ("blend_mBmA", "mono_logit_mBmA", "mono_hgbr_mBmA"),
    ]:
        pA = [0.5 * (x + y) for x, y in zip(oof_preds[a_k][0], oof_preds[b_k][0])]
        pB = [0.5 * (x + y) for x, y in zip(oof_preds[a_k][1], oof_preds[b_k][1])]
        oof_preds[tag] = (pA, pB)

    print("\n=== 5-FOLD OOF RANKING & DISCRIMINATION METRICS ON mB (np_0_4 & enveda_0_4) ===")
    for mname, (pA, pB) in oof_preds.items():
        for tag, pred_fn in [("np_0_4", lambda e: e["is_np"]), ("enveda_0_4", lambda e: e["is_enveda"])]:
            ys, ps = [], []
            top1 = top2 = total_pos = 0
            for e, pb in zip(entries, pB):
                if not pred_fn(e) or len(pb) == 0:
                    continue
                ys.append(e["yB"])
                ps.append(pb)
                if e["yB"].sum() > 0:
                    total_pos += 1
                    order = np.argsort(-pb, kind="mergesort")
                    if e["yB"][order[0]] > 0.5:
                        top1 += 1
                    if any(e["yB"][idx] > 0.5 for idx in order[:2]):
                        top2 += 1
            ya = np.concatenate(ys)
            pa = np.concatenate(ps)
            auc = roc_auc_score(ya, pa)
            ap = average_precision_score(ya, pa)
            print(f"  {mname:18s} | {tag:10s} | AUROC={auc:.4f} AP={ap:.4f} | Top1={top1}/{total_pos} ({top1/total_pos*100:.1f}%) Top2={top2}/{total_pos} ({top2/total_pos*100:.1f}%)")

    print("\n=== POLICY SWEEP (5-FOLD OOF, dev04 noref) — TARGET: NP04 H >= -0.0005, MAX Net@25% ===")
    print("Vanilla deep_reach reference: np_ann H=-0.0005 G=0.0769 Hit25=35.9% Net25=+0.0189 | env H=0.0000 G=0.1158 Hit25=55.4% Net25=+0.0289 | pub H=-0.0003 Net25=+0.0029")
    for mname in ["mono_logit_mBmA", "mono_hgbr_mBmA", "blend_mBmA", "blend_mB"]:
        pA, pB = oof_preds[mname]
        best_safe = None
        best_any = None
        for t1 in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
            for t2 in (t1, min(0.95, t1 + 0.10), min(0.95, t1 + 0.20)):
                for sm in (1.0, 1.5, 2.0):
                    pol = LIR.SpecialistAdmissionPolicy(
                        kmax=2,
                        protect_top_m=2,
                        min_place=4,
                        prob_threshold_slot1=t1,
                        prob_threshold_slot2=t2,
                        min_sp_minus_maxk=-3.0,
                        sp_slot_margin=sm,
                    )
                    res = eval_entries_policy(entries, pA, pB, pol)
                    np_ann = res["np_annotated"]
                    np04 = res["np_0_4"]
                    env = res["enveda_0_4"]
                    pub = res["dev_pubchem_only"]
                    row = (np_ann["Net25"], t1, t2, sm, np04, np_ann, env, pub)
                    if best_any is None or row[0] > best_any[0]:
                        best_any = row
                    # Safe for Cond A judge.py dirs (NP04 H >= -0.0005) and pubchem_only H >= -0.005
                    if np04["H"] >= -0.00049 and pub["H"] >= -0.005 and np_ann["H_top1"] == 0.0:
                        if best_safe is None or row[0] > best_safe[0]:
                            best_safe = row
        for lbl, rec in [("SAFE(H>=-0.00049)", best_safe), ("MAX_NET25", best_any)]:
            if rec is None:
                continue
            _, t1, t2, sm, np04, np_ann, env, pub = rec
            print(
                f"  {mname:15s} {lbl:17s} (t1={t1:.2f},t2={t2:.2f},sm={sm:.1f}) | "
                f"np_ann: H={np_ann['H']:+.4f} G={np_ann['G']:.4f} Hit={np_ann['Hit25']*100:.1f}% Net25={np_ann['Net25']:+.4f} Net35={np_ann['Net35']:+.4f} gen={np_ann['mean_gen']:.2f} | "
                f"env: H={env['H']:+.4f} G={env['G']:.4f} Hit={env['Hit25']*100:.1f}% Net25={env['Net25']:+.4f} | "
                f"pub: H={pub['H']:+.4f} Net25={pub['Net25']:+.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
