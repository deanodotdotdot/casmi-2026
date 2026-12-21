"""0-CU combined dev04 LAO evaluation of #19 (MMP v2) + #22 (Formula rescue) + #29 (Dual-parent recomb)
through #15 (Reach v3 tiered placement).

Tests three fitting/admission regimes on already-cached Stage-2 scores (0 CU, 0 CASMI files read):
  1. `refit_*`:    5-fold OOF specialist refit on each expanded pool (`live + X`), placed with REACH_V3_POLICY.
  2. `frozen_*`:   5-fold OOF specialist trained ONLY on `live`, scoring expanded pools (`zero refit churn`).
  3. `fallback_*`: Strict zero-displacement fallback: run `live` first with `live`'s OOF specialist; keep all
                   admitted `live` candidates untouched and allow net-new candidates ONLY when `live` leaves
                   open slots (`< kmax = 2`).

Compares every variant molecule-by-molecule (10,000 bootstrap draws, seed 2026) against `#15`'s tiered
baseline (`live_v3`: `live` pool + `live` OOF specialist + `REACH_V3_POLICY`), plus official `judge.py lao`
and `judge.py dirs` records.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import scorers
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.paths import INPUTS, OUT

RES_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = OUT / "track2_reach_combined_eval"

CACHE_LIVE = INPUTS / "track2_reach_v2" / "score_cache"
CACHE_19 = Path("/home/dean/mass-spec-exp-w5-mmp-edit-v2/build/track2_mmp_edit_v2/phase2_cache")
CACHE_22 = Path("/home/dean/mass-spec-exp-w5-formula-rescue/build/track2_formula_rescue/phase2/score_cache")
CACHE_29 = Path("/home/dean/mass-spec-exp-w5-dual-parent-recomb/build/track2_dual_parent_recomb/phase2/cache_k6")

MODES: tuple[str, ...] = ("noref", "twins")
FOLDS: tuple[int, ...] = (0, 1, 2, 3, 4)
CUT = 25
N_BOOT = 10_000
BOOT_SEED = 2026
STAGE2_COLS = [
    "molecule_id", "key", "smiles",
    "cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B",
    "flare_v1", "flare_v2", "glacier_v2", "iceberg_bf",
]
SLICES = (
    "np_annotated",
    "np_0_4",
    "enveda_0_4",
    "timsbench",
    "np_cho",
    "dev_pubchem_only",
    "gnps_0_4",
    "dev_0_4",
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_lir(lir_path: Path):
    spec = importlib.util.spec_from_file_location("lir_tiered_mod", lir_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["lir_tiered_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


def _verify_manifests() -> dict[str, Any]:
    """Verify identical 9-checkpoint SHA-256 provenance across all 4 Stage-2 score caches."""
    ref_ck: dict[str, str] | None = None
    out: dict[str, Any] = {}
    for name, cdir in (("live", CACHE_LIVE), ("19", CACHE_19), ("22", CACHE_22), ("29", CACHE_29)):
        mp = cdir / "score_cache_manifest.json"
        d = json.loads(mp.read_text(encoding="utf-8"))
        ck = {k: (v["sha256"] if isinstance(v, dict) else str(v)) for k, v in (d.get("checkpoints") or {}).items()}
        if not ck:
            raise RuntimeError(f"Empty checkpoints in {mp}")
        if ref_ck is None:
            ref_ck = ck
        elif ck != ref_ck:
            raise RuntimeError(f"Checkpoint SHA-256 mismatch in {name}: {mp}")
        out[name] = {"manifest": str(mp), "manifest_sha256": _sha256(mp), "n_checkpoints": len(ck)}
    out["checkpoints_verified_identical"] = True
    out["checkpoints"] = ref_ck
    return out


def _load_static() -> dict[str, Any]:
    """Load dev04 cube, frozen wave_d_s4_t1a baselines, and union of Stage-2 scores mapped to combiner scale."""
    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    truth = J._load_truth_keys(DC.DEV_DATASETS, base=base)
    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", DC.DEV_DATASETS, MODES)
    spec_w = J.preset_arrangement("wave_d_s4")
    mol_fold = dict(zip(molecules["molecule_id"].astype(str), molecules["fold"].astype(str)))

    per_ds: dict[str, Any] = {}
    parity_checks: dict[str, float] = {}
    for ds in DC.DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
        mol_to_idx = {str(m): i for i, m in enumerate(known["mols"])}
        ds_sub_idx = np.flatnonzero(base["dataset"].astype(str).to_numpy() == ds)
        rk_parts = [J._resolve_col(channels, base, c)[ds_sub_idx] for c in spec_w["ranker_cols"]]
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

        # Union scores in priority order (live first, then 19, 22, 29), verifying overlap parity vs live.
        frames = []
        live_df = pq.read_table(CACHE_LIVE / f"{ds}_stage2_scores.parquet").to_pandas()[STAGE2_COLS].copy()
        live_df["molecule_id"] = live_df["molecule_id"].astype(str)
        live_df["key"] = live_df["key"].astype(str)
        frames.append(live_df)
        live_idx = live_df.set_index(["molecule_id", "key"])
        max_diff = 0.0
        for tag, cdir_x in (("19", CACHE_19), ("22", CACHE_22), ("29", CACHE_29)):
            xdf = pq.read_table(cdir_x / f"{ds}_stage2_scores.parquet").to_pandas()[STAGE2_COLS].copy()
            xdf["molecule_id"] = xdf["molecule_id"].astype(str)
            xdf["key"] = xdf["key"].astype(str)
            # Check exact overlap parity on shared pairs with live
            xidx = xdf.set_index(["molecule_id", "key"])
            common = live_idx.index.intersection(xidx.index)
            if len(common) > 0:
                for col in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B", "flare_v1", "flare_v2"):
                    dval = float(np.nanmax(np.abs(live_idx.loc[common, col].to_numpy(np.float64) - xidx.loc[common, col].to_numpy(np.float64))))
                    if dval > max_diff:
                        max_diff = dval
            frames.append(xdf)
        if max_diff > 1e-4:
            raise RuntimeError(f"[{ds}] Score cache overlap parity diff {max_diff:.6g} > 1e-4")
        parity_checks[ds] = max_diff

        sc = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["molecule_id", "key"], keep="first")
        vm = sc["molecule_id"].map(mol_to_idx)
        ok = vm.notna().to_numpy()
        sc = sc.loc[ok].reset_index(drop=True)
        vm_arr = vm.loc[ok].to_numpy(np.int64)
        rk_v = VNS._map_virtual_ranker_zscore(
            [sc[c].to_numpy(np.float64) for c in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")],
            vm_arr,
            known["rk_stats"],
        )
        sp_v = VNS._compute_virtual_combiner_sp(
            vm_arr,
            rk_v,
            sc["glacier_v2"].to_numpy(np.float64),
            sc["flare_v1"].to_numpy(np.float64),
            sc["flare_v2"].to_numpy(np.float64),
            sc["iceberg_bf"].to_numpy(np.float64),
            known["cv2_cfg"],
            known["comb_offsets"],
        )
        sc["rk_v"] = rk_v
        sc["sp_neural"] = sp_v
        smap = {
            (str(r.molecule_id), str(r.key)): {
                "sp_neural": float(r.sp_neural), "rk_v": float(r.rk_v),
                "cos_A_ema": float(r.cos_A_ema), "cos_B_ema": float(r.cos_B_ema),
                "cos_sim67": float(r.cos_sim67), "cos_final30B": float(r.cos_final30B),
                "glacier_v2": float(r.glacier_v2), "flare_v1": float(r.flare_v1),
                "flare_v2": float(r.flare_v2), "iceberg_bf": float(r.iceberg_bf),
            }
            for r in sc.itertuples(index=False)
        }
        # Preload frozen baseline ranked tables once per mode
        fb_by_mode = {}
        for mode in MODES:
            bdir = base_dirs[(ds, mode)]
            mols_df = pq.read_table(bdir / "molecules.parquet").to_pandas()
            rk_df = pq.read_table(bdir / "ranked.parquet").to_pandas()
            by_mid = {
                str(m): g.sort_values("rank", kind="mergesort").reset_index(drop=True)
                for m, g in rk_df.groupby("molecule_id", sort=False)
            }
            fb_by_mode[mode] = (mols_df, by_mid)
        per_ds[ds] = {"known_ch_map": known_ch_map, "smap": smap, "n_scored": int(len(sc)), "fb_by_mode": fb_by_mode}
        _log(f"[{ds}] union_scores={len(sc):,} | overlap_max_abs_diff={max_diff:.2e}")

    mids = molecules["molecule_id"].astype(str).tolist()
    base_rr: dict[str, pd.DataFrame] = {}
    for mode in MODES:
        b = pd.concat([J.score_ranked_dir(base_dirs[(ds, mode)], truth) for ds in DC.DEV_DATASETS], ignore_index=True)
        base_rr[mode] = b.set_index("molecule_id").reindex(mids)

    masks = J.build_slice_masks(molecules, tier="dev04")
    # Add gnps_0_4 convenience mask if absent
    if "gnps_0_4" not in masks:
        is_dev = molecules["fold"].astype(str).isin({"0", "1", "2", "3", "4"}).to_numpy()
        masks["gnps_0_4"] = is_dev & (molecules["dataset"].astype(str).to_numpy() == "gnps_timstof_stress")

    return {
        "molecules": molecules,
        "truth": truth,
        "base_dirs": base_dirs,
        "mol_fold": mol_fold,
        "per_ds": per_ds,
        "masks": masks,
        "base_rr": base_rr,
        "overlap_parity": parity_checks,
    }


POOL_SPECS: dict[str, tuple[tuple[Path, str], tuple[Path, str], tuple[Path, str]]] = {
    "live":       ((CACHE_LIVE, "wide_gen_v1"),        (CACHE_LIVE, "glyco_live_gen_v1"), (CACHE_LIVE, "mmp_live_gen_v1")),
    "live_19":    ((CACHE_LIVE, "wide_gen_v1"),        (CACHE_LIVE, "glyco_live_gen_v1"), (CACHE_19,   "mmp_live_v2_gen_v1")),
    "live_22":    ((CACHE_22,   "wide_rescue_gen_v1"), (CACHE_LIVE, "glyco_live_gen_v1"), (CACHE_LIVE, "mmp_live_gen_v1")),
    "live_29":    ((CACHE_LIVE, "wide_gen_v1"),        (CACHE_29,   "glyco_dpr_gen_v1"),  (CACHE_LIVE, "mmp_live_gen_v1")),
    "live_19_22": ((CACHE_22,   "wide_rescue_gen_v1"), (CACHE_LIVE, "glyco_live_gen_v1"), (CACHE_19,   "mmp_live_v2_gen_v1")),
    "live_all":   ((CACHE_22,   "wide_rescue_gen_v1"), (CACHE_29,   "glyco_dpr_gen_v1"),  (CACHE_19,   "mmp_live_v2_gen_v1")),
}


def build_items(st: Mapping[str, Any], pool_name: str, mode: str, LIR) -> tuple[list[dict[str, Any]], dict[str, int]]:
    (b_dir, b_sfx), (g_dir, g_sfx), (m_dir, m_sfx) = POOL_SPECS[pool_name]
    truth = st["truth"]
    items: list[dict[str, Any]] = []
    missing_scores = 0
    total_rows_B = 0
    for ds in DC.DEV_DATASETS:
        known_ch_map = st["per_ds"][ds]["known_ch_map"]
        smap = st["per_ds"][ds]["smap"]
        mols_df, by_mid = st["per_ds"][ds]["fb_by_mode"][mode]
        mids_ds = mols_df["molecule_id"].astype(str).tolist()
        g_base = json.loads((b_dir / f"{ds}_{mode}_{b_sfx}.json").read_text(encoding="utf-8"))
        g_gly = json.loads((g_dir / f"{ds}_{mode}_{g_sfx}.json").read_text(encoding="utf-8"))
        g_mmp = json.loads((m_dir / f"{ds}_{mode}_{m_sfx}.json").read_text(encoding="utf-8"))
        merged = {
            cond: DRS.merge_reach_v2_sources(mids_ds, g_base[cond], glyco_by_mol=g_gly[cond], mmp_by_mol=g_mmp[cond])
            for cond in ("mA", "mB")
        }
        for mid in mids_ds:
            df_m = by_mid.get(mid)
            if df_m is None or df_m.empty:
                continue
            tkeys = truth.get(mid, set())
            rows_A = df_m.to_dict(orient="records")
            rows_B = df_m[~df_m["key"].astype(str).isin(tkeys)].reset_index(drop=True).to_dict(orient="records")

            def _prep(krows: list[dict[str, Any]], glist: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], np.ndarray, int]:
                ksp = [LIR.known_pure_sp_plus_f(r) for r in krows]
                fin_all = [x for x in ksp if math.isfinite(x)]
                fin_top5 = [x for x in ksp[:5] if math.isfinite(x)]
                k_ch = [known_ch_map.get((mid, str(r["key"])), (np.nan, np.nan, np.nan, np.nan)) for r in krows]
                arr = np.asarray(k_ch, dtype=np.float64).reshape(-1, 4)

                def _mx(j: int) -> float:
                    col = arr[:, j]
                    return float(np.nanmax(col)) if np.any(np.isfinite(col)) else 0.0

                ctx = {
                    "max_known_sp": max(fin_all) if fin_all else 0.0,
                    "top5_known_sp": max(fin_top5) if fin_top5 else (max(fin_all) if fin_all else 0.0),
                    "med_known_sp": float(np.median(fin_all)) if fin_all else 0.0,
                    "top1_known_sp": fin_all[0] if fin_all else 0.0,
                    "max_known_rk_v": _mx(0),
                    "max_known_glacier_v2": _mx(1),
                    "max_known_flare_v1": _mx(2),
                    "max_known_flare_v2": _mx(3),
                }
                fk_to_f: dict[int, tuple[float, int]] = {}
                for kr in krows:
                    fki = int(kr["formula_key"])
                    if fki not in fk_to_f:
                        fk_to_f[fki] = (float(kr.get("formula", 0.0) or 0.0), int(kr.get("formula_rank", 1)))
                def_f = fk_to_f[int(krows[0]["formula_key"])] if krows else (0.0, 1)
                novels: list[dict[str, Any]] = []
                miss_loc = 0
                for g in glist:
                    sc = smap.get((mid, str(g["key"])))
                    if sc is None or not math.isfinite(sc["sp_neural"]):
                        miss_loc += 1
                        continue
                    f_val, f_rnk = fk_to_f.get(int(g["formula_key"]), def_f)
                    gc = dict(g)
                    gc.update(sc)
                    gc["formula"] = f_val
                    gc["formula_rank"] = f_rnk
                    gc["sp_plus_f"] = sc["sp_neural"] + f_val
                    novels.append(gc)
                return novels, LIR.extract_pool_features(novels, ctx, schema=LIR.FEATURE_SCHEMA_V1), miss_loc

            novA, XA, mA_miss = _prep(rows_A, merged["mA"].get(mid, []))
            novB, XB, mB_miss = _prep(rows_B, merged["mB"].get(mid, []))
            missing_scores += mA_miss + mB_miss
            total_rows_B += len(novB)
            yB = np.array([1.0 if str(g["key"]) in tkeys else 0.0 for g in novB], dtype=np.float64)
            fold_s = st["mol_fold"].get(mid, "")
            items.append({
                "dataset": ds,
                "molecule_id": mid,
                "fold": int(fold_s) if fold_s in {"0", "1", "2", "3", "4"} else -1,
                "is_np": ds != "gnps_timstof_stress",
                "rows_A": rows_A,
                "rows_B": rows_B,
                "novA": novA,
                "novB": novB,
                "XA": XA,
                "XB": XB,
                "yB": yB,
                "tkeys": tkeys,
            })
    if missing_scores > 0:
        raise RuntimeError(f"pool={pool_name} mode={mode}: {missing_scores} pairs missing finite Stage-2 scores!")
    return items, {"n_items": len(items), "total_rows_B": total_rows_B, "missing_scores": missing_scores}


def fit_oof_models(items: Sequence[Mapping[str, Any]], LIR) -> tuple[dict[int, Any], dict[str, Any]]:
    models: dict[int, Any] = {}
    fold_stats = []
    for fold in FOLDS:
        tr = [it for it in items if it["fold"] in FOLDS and it["fold"] != fold and len(it["XB"]) > 0]
        X_tr = np.vstack([it["XB"] for it in tr])
        y_tr = np.concatenate([it["yB"] for it in tr])
        w_tr = np.concatenate([np.full(len(it["yB"]), 2.0 if it["is_np"] else 1.0) for it in tr])
        spec = LIR.LocalIsomerSpecialist(random_state=42 + fold, feature_schema=LIR.FEATURE_SCHEMA_V1).fit(X_tr, y_tr, sample_weight=w_tr)
        models[fold] = spec
        ys, ps = [], []
        for it in items:
            if it["fold"] == fold and it["is_np"] and len(it["XB"]) > 0:
                ys.append(it["yB"])
                ps.append(spec.predict_proba(it["XB"]))
        ya, pa_ = np.concatenate(ys), np.concatenate(ps)
        min_w = min(float(spec.logit_.w_[j]) for j, f in enumerate(LIR.SPECIALIST_FEATURES) if f in LIR.MONOTONE_POS_FEATURES)
        fold_stats.append({
            "fold": fold,
            "n_train": int(len(y_tr)),
            "n_pos": int(y_tr.sum()),
            "np_auroc": round(float(roc_auc_score(ya, pa_)), 4),
            "np_ap": round(float(average_precision_score(ya, pa_)), 4),
            "min_monotone_w": round(min_w, 6),
        })
    diag = {
        "mean_np_auroc": round(float(np.mean([s["np_auroc"] for s in fold_stats])), 4),
        "mean_np_ap": round(float(np.mean([s["np_ap"] for s in fold_stats])), 4),
        "all_monotone_ge_0": all(s["min_monotone_w"] >= -1e-12 for s in fold_stats),
        "folds": fold_stats,
    }
    return models, diag


def predict_with_oof(items: Sequence[Mapping[str, Any]], models: Mapping[int, Any]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    pA: list[np.ndarray] = []
    pB: list[np.ndarray] = []
    all_m = [models[f] for f in FOLDS]
    for it in items:
        f = int(it["fold"])
        if f in models:
            m = models[f]
            pA.append(m.predict_proba(it["XA"]) if len(it["XA"]) else np.zeros(0, np.float64))
            pB.append(m.predict_proba(it["XB"]) if len(it["XB"]) else np.zeros(0, np.float64))
        else:
            pA.append(np.mean([m.predict_proba(it["XA"]) for m in all_m], axis=0) if len(it["XA"]) else np.zeros(0, np.float64))
            pB.append(np.mean([m.predict_proba(it["XB"]) for m in all_m], axis=0) if len(it["XB"]) else np.zeros(0, np.float64))
    return pA, pB


def _place(admitted: Sequence[Mapping[str, Any]], tkeys: set[str]) -> float:
    for r in admitted:
        if int(r["rank"]) > CUT:
            break
        if str(r["key"]) in tkeys:
            return float(r["rank"])
    return float("nan")


def apply_standard(items, pA, pB, policy, LIR) -> dict[str, Any]:
    out = {"mid": [], "plA": [], "plB": [], "ngA": [], "admA": [], "admB": []}
    for it, a, b in zip(items, pA, pB):
        mA = LIR.admit_specialist_candidates(it["rows_A"], it["novA"], a, policy, top_k=CUT)
        mB = LIR.admit_specialist_candidates(it["rows_B"], it["novB"], b, policy, top_k=CUT)
        out["mid"].append(it["molecule_id"])
        out["plA"].append(_place(mA, it["tkeys"]))
        out["plB"].append(_place(mB, it["tkeys"]))
        out["ngA"].append(sum(1 for r in mA if r.get("is_generated")))
        out["admA"].append(mA)
        out["admB"].append(mB)
    return out


def apply_fallback_zero_churn(
    live_items,
    live_res: Mapping[str, Any],
    exp_items,
    exp_pA,
    exp_pB,
    policy,
    LIR,
) -> dict[str, Any]:
    """Zero-displacement fallback: keep every `live` admitted candidate untouched; admit net-new candidates
    ONLY into remaining open slots (`kmax - n_live_admitted > 0`) using the exact same policy gates."""
    out = {"mid": [], "plA": [], "plB": [], "ngA": [], "admA": [], "admB": []}

    def _one(krows, live_adm, live_nov, exp_nov, exp_probs):
        live_gen = [r for r in live_adm if r.get("is_generated")]
        if len(live_gen) >= int(policy.kmax):
            return live_adm
        live_keys = {str(g["key"]) for g in live_nov}
        rem_slots = int(policy.kmax) - len(live_gen)
        # Filter expanded pool strictly to net-new keys not in `live`
        new_nov = []
        new_probs = []
        for g, p in zip(exp_nov, exp_probs):
            if str(g["key"]) not in live_keys:
                new_nov.append(g)
                new_probs.append(float(p))
        if not new_nov:
            return live_adm
        # Run admission on net-new candidates alone with kmax = rem_slots to find eligible net-new winners
        from dataclasses import replace
        sub_pol = replace(policy, kmax=rem_slots)
        sub_adm = LIR.admit_specialist_candidates(krows, new_nov, np.asarray(new_probs, np.float64), sub_pol, top_k=CUT)
        new_gen = [r for r in sub_adm if r.get("is_generated")]
        if not new_gen:
            return live_adm
        # Re-place the union of (live_gen + new_gen) through admit_specialist_candidates with their exact
        # original probabilities (forcing exact slot acceptance via high synthetic eligibility? No — pass
        # ONLY the already-admitted union (`len <= 2`) with their genuine probs so `tier_min_index` and
        # `_place_tiered` place them identically without ever dropping a `live_gen` candidate!).
        # Note: both live_gen and new_gen already passed every gate in `policy`, so passing them together
        # (`<= kmax` candidates total) admits ALL of them and places them by exact tiered zero-prior rules!
        live_by_k = {str(g["key"]): g for g in live_nov}
        exp_by_k = {str(g["key"]): g for g in new_nov}
        union_nov = []
        union_probs = []
        for rg in live_gen:
            gk = str(rg["key"])
            union_nov.append(live_by_k[gk])
            union_probs.append(float(rg["specialist_prob"]))
        for rg in new_gen:
            gk = str(rg["key"])
            union_nov.append(exp_by_k[gk])
            union_probs.append(float(rg["specialist_prob"]))
        return LIR.admit_specialist_candidates(krows, union_nov, np.asarray(union_probs, np.float64), policy, top_k=CUT)

    for lit, laA, laB, eit, ea, eb in zip(live_items, live_res["admA"], live_res["admB"], exp_items, exp_pA, exp_pB):
        assert lit["molecule_id"] == eit["molecule_id"]
        mA = _one(lit["rows_A"], laA, lit["novA"], eit["novA"], ea)
        mB = _one(lit["rows_B"], laB, lit["novB"], eit["novB"], eb)
        out["mid"].append(lit["molecule_id"])
        out["plA"].append(_place(mA, lit["tkeys"]))
        out["plB"].append(_place(mB, lit["tkeys"]))
        out["ngA"].append(sum(1 for r in mA if r.get("is_generated")))
        out["admA"].append(mA)
        out["admB"].append(mB)
    return out


def _boot_ci(vec: np.ndarray) -> list[float]:
    n = len(vec)
    if n == 0 or np.all(np.abs(vec) <= 1e-15):
        return [0.0, 0.0]
    rng = np.random.default_rng(BOOT_SEED)
    means = np.empty(N_BOOT, dtype=np.float64)
    for s in range(0, N_BOOT, 1000):
        k = min(1000, N_BOOT - s)
        means[s : s + k] = vec[rng.integers(0, n, size=(k, n))].mean(axis=1)
    return [round(float(np.quantile(means, 0.025)), 5), round(float(np.quantile(means, 0.975)), 5)]


def _to_frame(st: Mapping[str, Any], res: Mapping[str, Any], mode: str) -> pd.DataFrame:
    mids = st["molecules"]["molecule_id"].astype(str).tolist()
    b = st["base_rr"][mode]
    df = pd.DataFrame({
        "molecule_id": res["mid"],
        "plA": res["plA"],
        "plB": res["plB"],
        "ngA": res["ngA"],
    }).set_index("molecule_id").reindex(mids)
    plA = df["plA"].to_numpy(np.float64)
    plB = df["plB"].to_numpy(np.float64)
    rrA = np.where(np.isfinite(plA) & (plA <= CUT), 1.0 / plA, 0.0)
    rrB = np.where(np.isfinite(plB) & (plB <= CUT), 1.0 / plB, 0.0)
    rr_b = np.nan_to_num(b["rr"].to_numpy(np.float64), nan=0.0)
    pl_b = b["place"].to_numpy(np.float64)
    h = rrA - rr_b
    df["rr_b"] = rr_b
    df["pl_b"] = pl_b
    df["rrA"] = rrA
    df["rrB"] = rrB
    df["H"] = h
    df["H_top1"] = (plA == 1).astype(np.float64) - (pl_b == 1).astype(np.float64)
    df["hitB"] = (np.isfinite(plB) & (plB <= CUT)).astype(np.float64)
    df["net25"] = 0.75 * h + 0.25 * rrB
    df["net35"] = 0.65 * h + 0.35 * rrB
    return df


def _summarize_vs_ref(st: Mapping[str, Any], df: pd.DataFrame, ref_df: pd.DataFrame | None) -> dict[str, Any]:
    masks = st["masks"]
    out: dict[str, Any] = {}
    for sn in SLICES:
        m = masks[sn]
        n = int(m.sum())
        rec: dict[str, Any] = {
            "n": n,
            "H_mrr25": round(float(df["H"].to_numpy()[m].mean()), 5),
            "H_top1": round(float(df["H_top1"].to_numpy()[m].mean()), 5),
            "G_mrr25": round(float(df["rrB"].to_numpy()[m].mean()), 5),
            "G_hit25": round(float(df["hitB"].to_numpy()[m].mean()), 5),
            "mean_gen_in_top25": round(float(np.nanmean(df["ngA"].to_numpy()[m])), 4),
            "net_p25": round(float(df["net25"].to_numpy()[m].mean()), 5),
            "net_p25_ci95": _boot_ci(df["net25"].to_numpy()[m]),
            "net_p35": round(float(df["net35"].to_numpy()[m].mean()), 5),
        }
        if ref_df is not None:
            d25 = df["net25"].to_numpy()[m] - ref_df["net25"].to_numpy()[m]
            d35 = df["net35"].to_numpy()[m] - ref_df["net35"].to_numpy()[m]
            dH = df["H"].to_numpy()[m] - ref_df["H"].to_numpy()[m]
            dG = df["rrB"].to_numpy()[m] - ref_df["rrB"].to_numpy()[m]
            dHit = df["hitB"].to_numpy()[m] - ref_df["hitB"].to_numpy()[m]
            rec["vs_ref"] = {
                "delta_net25": round(float(d25.mean()), 5),
                "delta_net25_ci95": _boot_ci(d25),
                "delta_net35": round(float(d35.mean()), 5),
                "delta_H": round(float(dH.mean()), 5),
                "delta_G": round(float(dG.mean()), 5),
                "delta_hit25": round(float(dHit.mean()), 5),
                "better": int((d25 > 1e-12).sum()),
                "worse": int((d25 < -1e-12).sum()),
                "condB_enter": int(((df["hitB"].to_numpy()[m] > 0.5) & (ref_df["hitB"].to_numpy()[m] < 0.5)).sum()),
                "condB_leave": int(((df["hitB"].to_numpy()[m] < 0.5) & (ref_df["hitB"].to_numpy()[m] > 0.5)).sum()),
            }
        out[sn] = rec
    return out


def _place_counts(adm_list: Sequence[Sequence[Mapping[str, Any]]]) -> dict[str, int]:
    c = {"place_1": 0, "place_2": 0, "place_3": 0, "place_4": 0, "places_5_to_25": 0, "total_top25": 0}
    for rows in adm_list:
        for r in rows:
            rnk = int(r.get("rank", 999))
            if rnk <= CUT and bool(r.get("is_generated", False)):
                c["total_top25"] += 1
                if rnk == 1:
                    c["place_1"] += 1
                elif rnk == 2:
                    c["place_2"] += 1
                elif rnk == 3:
                    c["place_3"] += 1
                elif rnk == 4:
                    c["place_4"] += 1
                else:
                    c["places_5_to_25"] += 1
    return c


def _write_variant_ranked_dirs(out_root: Path, vname: str, mode: str, st: Mapping[str, Any], items, res) -> tuple[Path, Path]:
    base_a = out_root / "ranked" / vname / "cond_a" / mode
    base_b = out_root / "ranked" / vname / "cond_b" / mode
    by_ds_a: dict[str, list[dict[str, Any]]] = {ds: [] for ds in DC.DEV_DATASETS}
    by_ds_b: dict[str, list[dict[str, Any]]] = {ds: [] for ds in DC.DEV_DATASETS}
    for it, mA, mB in zip(items, res["admA"], res["admB"]):
        by_ds_a[it["dataset"]].extend(mA)
        by_ds_b[it["dataset"]].extend(mB)
    for ds in DC.DEV_DATASETS:
        mols_df, _ = st["per_ds"][ds]["fb_by_mode"][mode]
        for root_d, rows in ((base_a / ds, by_ds_a[ds]), (base_b / ds, by_ds_b[ds])):
            root_d.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), root_d / "molecules.parquet", compression="zstd")
            df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["molecule_id", "key", "rank", "source", "is_generated", "prior"])
            pq.write_table(pa.Table.from_pandas(df, preserve_index=False), root_d / "ranked.parquet", compression="zstd")
    return base_a, base_b


def _run_judge_lao(base_a_dir: Path, cond_a_dir: Path, cond_b_dir: Path, mode: str, out_json: Path) -> dict[str, Any]:
    cmd = [
        sys.executable, "-B", str(ROOT / "pipeline" / "evaluation" / "judge.py"),
        "lao",
        "--tier", "dev04",
        "--mode", mode,
        "--base-a-dir", str(base_a_dir),
        "--cond-a-dir", str(cond_a_dir),
        "--cond-b-dir", str(cond_b_dir),
        "--no-log",
        "--out-json", str(out_json),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return json.loads(out_json.read_text(encoding="utf-8"))


def _run_judge_dirs(base_noref: Path, base_twins: Path, cond_a_noref: Path, cond_a_twins: Path, out_json: Path) -> dict[str, Any]:
    cmd = [
        sys.executable, "-B", str(ROOT / "pipeline" / "evaluation" / "judge.py"),
        "dirs",
        "--tier", "dev04",
        "--base-noref-dir", str(base_noref),
        "--noref-dir", str(cond_a_noref),
        "--base-twins-dir", str(base_twins),
        "--twins-dir", str(cond_a_twins),
        "--no-log",
        "--out-json", str(out_json),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return json.loads(out_json.read_text(encoding="utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="0-CU combined #19+#22+#29 evaluation through #15 tiered placement.")
    ap.add_argument("--lir-path", type=Path, default=ROOT / "pipeline" / "isomer_rank" / "local_isomer_reranker.py")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--out-json", type=Path, default=RES_DIR / "combined_eval_report.json")
    args = ap.parse_args(argv)

    t0 = time.time()
    LIR = _load_lir(args.lir_path.expanduser().resolve())
    REACH_V2_POLICY = LIR.SpecialistAdmissionPolicy(
        kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
        prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
        min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5,
    )
    REACH_V3_POLICY = LIR.SpecialistAdmissionPolicy(
        kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
        prob_threshold_slot1=0.16, prob_threshold_slot2=0.16,
        min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5,
        tier3_prob=0.70, tier3_margin=None, tier2_prob=0.90, tier2_margin=1.5,
    )
    REACH_V2_POLICY.validate()
    REACH_V3_POLICY.validate()

    prov = _verify_manifests()
    _log("Verified 9/9 identical checkpoint SHA-256s across live, #19, #22, and #29 caches")
    st = _load_static()

    out_root = args.out.expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "schema_version": "track2_reach_combined_eval/v1",
        "lir_path": str(args.lir_path.expanduser().resolve()),
        "lir_sha256": _sha256(args.lir_path.expanduser().resolve()),
        "cache_provenance": prov,
        "overlap_parity_max_abs_diff": st["overlap_parity"],
        "reach_v2_policy": asdict(REACH_V2_POLICY),
        "reach_v3_policy": asdict(REACH_V3_POLICY),
        "pool_stats": {},
        "oof_diagnostics": {},
        "modes": {},
        "judge": {},
    }

    saved_results: dict[tuple[str, str], tuple[list[dict[str, Any]], dict[str, Any]]] = {}

    for mode in MODES:
        _log(f"=== Mode: {mode} ===")
        items_by_pool: dict[str, list[dict[str, Any]]] = {}
        models_by_pool: dict[str, dict[int, Any]] = {}
        report["pool_stats"][mode] = {}
        report["oof_diagnostics"][mode] = {}

        for pname in POOL_SPECS:
            it_list, pstat = build_items(st, pname, mode, LIR)
            items_by_pool[pname] = it_list
            report["pool_stats"][mode][pname] = pstat
            _log(f"  [{mode}] pool={pname:10s}: B_rows={pstat['total_rows_B']:,} (missing=0)")
            mods, diag = fit_oof_models(it_list, LIR)
            models_by_pool[pname] = mods
            report["oof_diagnostics"][mode][pname] = diag
            _log(f"  [{mode}] OOF({pname:10s}): np_auroc={diag['mean_np_auroc']:.4f} np_ap={diag['mean_np_ap']:.4f} mono_ok={diag['all_monotone_ge_0']}")

        live_models = models_by_pool["live"]
        live_items = items_by_pool["live"]
        live_pA, live_pB = predict_with_oof(live_items, live_models)

        res_live_v2 = apply_standard(live_items, live_pA, live_pB, REACH_V2_POLICY, LIR)
        res_live_v3 = apply_standard(live_items, live_pA, live_pB, REACH_V3_POLICY, LIR)
        df_live_v2 = _to_frame(st, res_live_v2, mode)
        df_live_v3 = _to_frame(st, res_live_v3, mode)

        mode_variants: dict[str, Any] = {}
        def _record(vname: str, items_v, res_v, ref_df):
            df_v = _to_frame(st, res_v, mode)
            mode_variants[vname] = {
                "place_counts_A": _place_counts(res_v["admA"]),
                "place_counts_B": _place_counts(res_v["admB"]),
                "vs_live_v3": _summarize_vs_ref(st, df_v, ref_df),
                "vs_live_v2": _summarize_vs_ref(st, df_v, df_live_v2),
            }
            saved_results[(mode, vname)] = (items_v, res_v)
            s_ann = mode_variants[vname]["vs_live_v3"]["np_annotated"]
            s_env = mode_variants[vname]["vs_live_v3"]["enveda_0_4"]
            s_pub = mode_variants[vname]["vs_live_v3"]["dev_pubchem_only"]
            vs_a = s_ann.get("vs_ref", {})
            vs_e = s_env.get("vs_ref", {})
            vs_p = s_pub.get("vs_ref", {})
            _log(
                f"  [{mode}] {vname:18s} | np_ann={s_ann['net_p25']:+.5f} d={vs_a.get('delta_net25',0):+.5f}{vs_a.get('delta_net25_ci95')} "
                f"(+{vs_a.get('condB_enter',0)}/-{vs_a.get('condB_leave',0)}) | env d={vs_e.get('delta_net25',0):+.5f} "
                f"| pub d={vs_p.get('delta_net25',0):+.5f} | H_t1={s_ann['H_top1']:+.4f}"
            )

        _record("live_v2", live_items, res_live_v2, df_live_v3)
        _record("live_v3", live_items, res_live_v3, None)

        # Evaluate all expanded pools under all three regimes
        for suffix, pname in (("19", "live_19"), ("22", "live_22"), ("29", "live_29"), ("19_22", "live_19_22"), ("all", "live_all")):
            it_p = items_by_pool[pname]
            # 1. Refit OOF on expanded pool + REACH_V3_POLICY
            pA_r, pB_r = predict_with_oof(it_p, models_by_pool[pname])
            _record(f"refit_{suffix}_v3", it_p, apply_standard(it_p, pA_r, pB_r, REACH_V3_POLICY, LIR), df_live_v3)
            if suffix == "all":
                _record("refit_all_v2", it_p, apply_standard(it_p, pA_r, pB_r, REACH_V2_POLICY, LIR), df_live_v3)
            # 2. Frozen `live` OOF specialist scoring expanded pool + REACH_V3_POLICY
            pA_f, pB_f = predict_with_oof(it_p, live_models)
            _record(f"frozen_{suffix}_v3", it_p, apply_standard(it_p, pA_f, pB_f, REACH_V3_POLICY, LIR), df_live_v3)
            # 3. Strict zero-displacement fallback-only admission
            res_fb = apply_fallback_zero_churn(live_items, res_live_v3, it_p, pA_f, pB_f, REACH_V3_POLICY, LIR)
            _record(f"fallback_{suffix}_v3", live_items, res_fb, df_live_v3)

        report["modes"][mode] = mode_variants

    # Pick official judge variants: baseline live_v3 + refit_all_v3 + fallback_19_22_v3 + fallback_all_v3 + frozen_all_v3 + best np_annotated variant
    noref_vars = report["modes"]["noref"]
    best_vname = max(
        (vn for vn in noref_vars if vn not in ("live_v2", "live_v3")),
        key=lambda vn: noref_vars[vn]["vs_live_v3"]["np_annotated"]["vs_ref"]["delta_net25"],
    )
    judge_targets = list(dict.fromkeys(["live_v3", "refit_all_v3", "fallback_19_22_v3", "fallback_all_v3", "frozen_all_v3", best_vname]))
    report["best_variant_noref_np_annotated"] = best_vname
    _log(f"Running official judge.py lao & dirs on {judge_targets}...")

    for mode in MODES:
        for ds in DC.DEV_DATASETS:
            ba = out_root / "base_a" / mode / ds
            ba.mkdir(parents=True, exist_ok=True)
            for fn in ("molecules.parquet", "ranked.parquet"):
                (ba / fn).write_bytes((st["base_dirs"][(ds, mode)] / fn).read_bytes())

    for vn in judge_targets:
        dir_a: dict[str, Path] = {}
        dir_b: dict[str, Path] = {}
        report["judge"][vn] = {}
        for mode in MODES:
            it_v, res_v = saved_results[(mode, vn)]
            da, db = _write_variant_ranked_dirs(out_root, vn, mode, st, it_v, res_v)
            dir_a[mode] = da
            dir_b[mode] = db
            j_lao = _run_judge_lao(out_root / "base_a" / mode, da, db, mode, RES_DIR / f"judge_lao_{vn}_{mode}_dev04.json")
            report["judge"][vn][f"lao_{mode}"] = {
                "verdict": j_lao["verdict"],
                "live_vs_cube_baseline": j_lao["live_vs_cube_baseline"],
                "np_annotated_net25": j_lao["slices"]["np_annotated"]["net_p25"],
                "enveda_0_4_net25": j_lao["slices"]["enveda_0_4"]["net_p25"],
                "dev_pubchem_only_H": j_lao["slices"]["dev_pubchem_only"]["H_mrr25"],
                "H_top1_all_zero": all(float(s.get("H_top1", 0.0)) == 0.0 for s in j_lao["slices"].values() if isinstance(s, dict) and "H_top1" in s),
            }
        j_dirs = _run_judge_dirs(
            out_root / "base_a" / "noref", out_root / "base_a" / "twins",
            dir_a["noref"], dir_a["twins"], RES_DIR / f"judge_dirs_{vn}_condA_dev04.json",
        )
        report["judge"][vn]["dirs_condA"] = {
            "verdict": j_dirs["verdict"],
            "live_vs_cube_baseline": j_dirs["live_vs_cube_baseline"],
            "np04_noref_diff": j_dirs["report"]["noref"]["np_0_4"]["diff"],
            "np04_noref_ci95": j_dirs["report"]["noref"]["np_0_4"]["ci95"],
            "enveda_noref_diff": j_dirs["report"]["noref"]["enveda_0_4"]["diff"],
            "pubchem_noref_diff": j_dirs["report"]["noref"]["dev_pubchem_only"]["diff"],
            "reasons": j_dirs["reasons"],
        }

    report["elapsed_s"] = round(time.time() - t0, 2)
    DC._atomic_write_json(args.out_json.expanduser().resolve(), report)
    _log(f"Done in {report['elapsed_s']}s -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
