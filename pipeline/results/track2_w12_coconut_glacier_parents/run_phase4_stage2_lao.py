"""Phase 4: Full Stage-2 Nested OOF LAO Evaluation for W12 #59 (GLACIER v2 Pos PredictedParentIndex).

Zero GPU, zero CASMI reads, zero writes to main/build/.
Uses production `LIR.admit_specialist_candidates` (zero prod-vs-bench divergence) and exact
`wave_d_s4` combiner mapping (`VNS._map_virtual_ranker_zscore` + `VNS._compute_virtual_combiner_sp`).

Evaluates `#59` Pos candidates stacked on `reach_v4_unlocked` (and compared against both
`reach_v4_unlocked` and `reach_v3_p12_hygiene`) across:
  - Strict isolated fallback (`fb_lt2_safe`, `fb_lt2_v4`, `fb_eq0_safe`) with frozen OOF `live` `v1` specialist
  - Weak `!promoted` union (`unprom_union_frozen`, `unprom_union_refit`)
  - Grid: `mc in (0.60, 0.65, 0.68, 0.70)` x `K in (10, 20, 40)`
  - Official `judge.py lao` (`noref` & `twins`) and `judge.py dirs` (`cond_a`) on the winning config.
"""
from __future__ import annotations

from dataclasses import replace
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

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.paths import INPUTS, OUT
from pipeline.results.track2_reach_v3_placement import run_phase2_eval as P2
from pipeline.results.track2_w8a_shift_slot import run_part1_slot_and_tier1 as P1
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A

RES_DIR = Path(__file__).resolve().parent
WORK_OUT = OUT / "w12_coconut_glacier_parents"
STAGE1_PQ = WORK_OUT / "dev04_pos_stage1_candidates.parquet"
STAGE2_DIR = WORK_OUT / "stage2_scores"
CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
MODES: tuple[str, ...] = ("noref", "twins")
FOLDS: tuple[int, ...] = (0, 1, 2, 3, 4)
CUT = 25

REACH_V4_POLICY = replace(
    P1.REACH_V3_P12,
    tier1_prob=0.96,
    tier1_margin=2.5,
    tail_kmax=5,
    tail_prob_threshold=0.04,
    tail_min_place=8,
    tail_slot_margin=0.0,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def verify_and_map_stage2_scores(st: Mapping[str, Any]) -> tuple[dict[str, dict[tuple[str, str], dict[str, float]]], dict[str, Any]]:
    """Verify all 4 Stage-2 Colab score parquets and map them onto the exact `wave_d_s4` combiner scale."""
    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)

    smap_59: dict[str, dict[tuple[str, str], dict[str, float]]] = {}
    verify_report: dict[str, Any] = {}
    total_rows = 0

    for ds in DC.DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        sp = STAGE2_DIR / ds / "scores.parquet"
        rp = STAGE2_DIR / ds / "scores.record.json"
        rec = json.loads(rp.read_text(encoding="utf-8"))
        if rec.get("parity_config", {}).get("tf32_disabled") is not True:
            raise RuntimeError(f"{ds}: tf32_disabled is not True")
        df = pq.read_table(sp).to_pandas().rename(columns=P2.RENAME)[P2.STAGE2_COLS].copy()
        df["molecule_id"] = df["molecule_id"].astype(str)
        df["key"] = df["key"].astype(str)
        total_rows += int(len(df))

        for col in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B", "flare_v1", "flare_v2"):
            n_bad = int((~np.isfinite(df[col].to_numpy(np.float64))).sum())
            if n_bad:
                raise RuntimeError(f"{ds}: {n_bad} non-finite values in {col}")
        g_or_i = np.isfinite(df["glacier_v2"].to_numpy(np.float64)) | np.isfinite(df["iceberg_bf"].to_numpy(np.float64))
        if not bool(g_or_i.all()):
            raise RuntimeError(f"{ds}: {int((~g_or_i).sum())} rows missing both glacier_v2 and iceberg_bf")

        known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
        mol_to_idx = {str(m): i for i, m in enumerate(known["mols"])}
        vm = df["molecule_id"].map(mol_to_idx)
        ok = vm.notna().to_numpy()
        df = df.loc[ok].reset_index(drop=True)
        vm_arr = vm.loc[ok].to_numpy(np.int64)
        rk_v = VNS._map_virtual_ranker_zscore(
            [df[c].to_numpy(np.float64) for c in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")],
            vm_arr,
            known["rk_stats"],
        )
        sp_v = VNS._compute_virtual_combiner_sp(
            vm_arr,
            rk_v,
            df["glacier_v2"].to_numpy(np.float64),
            df["flare_v1"].to_numpy(np.float64),
            df["flare_v2"].to_numpy(np.float64),
            df["iceberg_bf"].to_numpy(np.float64),
            known["cv2_cfg"],
            known["comb_offsets"],
        )
        df["rk_v"] = rk_v
        df["sp_neural"] = sp_v

        # Merge with existing SCORE_CACHE smap so already-cached Stage-1 pairs are also covered
        ds_map = dict(st["per_ds"][ds]["smap"])
        for r in df.itertuples(index=False):
            ds_map[(str(r.molecule_id), str(r.key))] = {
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
        smap_59[ds] = ds_map
        verify_report[ds] = {
            "n_scored_colab": int(len(df)),
            "glacier_finite": int(np.isfinite(df["glacier_v2"].to_numpy(np.float64)).sum()),
            "iceberg_finite": int(np.isfinite(df["iceberg_bf"].to_numpy(np.float64)).sum()),
            "tf32_disabled": True,
            "scores_sha256": rec["output"]["scores_sha256"],
        }
        _log(f"  Verified & mapped [{ds}]: {len(df):,} new Stage-2 pairs")

    verify_report["total_new_scored"] = total_rows
    return smap_59, verify_report


def fit_oof_v1_models(items: Sequence[Mapping[str, Any]]) -> tuple[dict[int, LIR.LocalIsomerSpecialist], list[np.ndarray], list[np.ndarray]]:
    """Strict 5-fold OOF `P2._fit_on_folds` returning per-fold models + OOF probabilities (bit-exact with `P2.run_oof`)."""
    models: dict[int, LIR.LocalIsomerSpecialist] = {}
    pA = [np.zeros(len(it["novA"]), dtype=np.float64) for it in items]
    pB = [np.zeros(len(it["novB"]), dtype=np.float64) for it in items]
    for f in FOLDS:
        spec, _ = P2._fit_on_folds(items, [x for x in FOLDS if x != f], LIR.FEATURE_SCHEMA_V1, 42 + f)
        models[f] = spec
        for i, it in enumerate(items):
            if it["fold"] == f:
                if len(it["novA"]):
                    pA[i] = spec.predict_proba(it["XA"])
                if len(it["novB"]):
                    pB[i] = spec.predict_proba(it["XB"])
    return models, pA, pB


def _build_known_ctx(krows: Sequence[Mapping[str, Any]], mid: str, known_ch_map: Mapping[tuple[str, str], tuple[float, float, float, float]]) -> tuple[dict[str, float], dict[int, tuple[float, int]], tuple[float, int]]:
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
    return ctx, fk_to_f, def_f


def build_59_cands_by_mol(
    df59: pd.DataFrame,
    mc_thr: float,
    k_cap: int,
) -> dict[str, list[dict[str, Any]]]:
    """Filter Stage-1 #59 candidates by `mc_thr` and `FLARE v2` top-`k_cap` per molecule."""
    sub = df59[df59["parent_modcos"] >= mc_thr].sort_values(
        ["molecule_id", "flare_v2", "parent_modcos", "key"],
        ascending=[True, False, False, True],
    ).groupby("molecule_id", sort=False).head(k_cap)
    out: dict[str, list[dict[str, Any]]] = {}
    for mid, g in sub.groupby("molecule_id", sort=False):
        out[str(mid)] = g.to_dict(orient="records")
    return out


def _make_59_novels(
    mid: str,
    raw_cands: Sequence[Mapping[str, Any]],
    krows: Sequence[Mapping[str, Any]],
    live_novs: Sequence[Mapping[str, Any]],
    smap_ds: Mapping[tuple[str, str], Mapping[str, float]],
    fk_to_f: Mapping[int, tuple[float, int]],
    def_f: tuple[float, int],
    *,
    cond_col: str,
) -> list[dict[str, Any]]:
    kkeys = {str(r["key"]) for r in krows}
    lkeys = {str(g["key"]) for g in live_novs}
    novels: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in raw_cands:
        if not bool(r.get(cond_col, False)):
            continue
        ck = str(r["key"])
        if ck in kkeys or ck in lkeys or ck in seen:
            continue
        sc = smap_ds.get((mid, ck))
        if sc is None or not math.isfinite(float(sc["sp_neural"])):
            continue
        seen.add(ck)
        fk = int(r["formula_key"])
        f_val, f_rnk = fk_to_f.get(fk, def_f)
        rec = {
            "molecule_id": mid,
            "key": ck,
            "smiles": str(r["smiles"]),
            "formula_key": fk,
            "formula": f_val,
            "formula_rank": f_rnk,
            "best_parent_key": str(r["best_parent_key"]),
            "parent_modcos": float(r["parent_modcos"]),
            "parent_n_matched": int(r["parent_n_matched"]),
            "best_reaction": str(r["best_reaction"]),
            "has_vnp1": True,
            "has_vnp2": False,
            "has_regio": False,
            "n_routes": 1,
            "is_generated": True,
            "prior": 0.0,
            "promoted": False,
            "source": "predicted_vnp1",
        }
        rec.update(sc)
        rec["sp_plus_f"] = float(sc["sp_neural"]) + f_val
        novels.append(rec)
    return novels


def eval_isolated_fallback(
    items: Sequence[Mapping[str, Any]],
    base_res: Mapping[str, Any],
    models_v1: Mapping[int, Mapping[str, Any]],
    cands59_by_mol: Mapping[str, Sequence[Mapping[str, Any]]],
    st: Mapping[str, Any],
    smap_59: Mapping[str, Mapping[tuple[str, str], Mapping[str, float]]],
    policy_59: LIR.SpecialistAdmissionPolicy,
    *,
    max_live_admitted: int = 1,
) -> dict[str, Any]:
    """Strict isolated fallback: runs ONLY when `!promoted` and `n_live_admitted <= max_live_admitted`."""
    out = {"mid": [], "plA": [], "plB": [], "ngA": [], "admA": [], "admB": []}
    for i, it in enumerate(items):
        mid = str(it["molecule_id"])
        ds = str(it["dataset"])
        mA_live = base_res["admA"][i]
        mB_live = base_res["admB"][i]
        raw = cands59_by_mol.get(mid)
        fold = int(it["fold"])
        if raw and fold in models_v1:
            spec = models_v1[fold]
            known_ch_map = st["per_ds"][ds]["known_ch_map"]
            smap_ds = smap_59[ds]

            # Cond A
            prom_A = any(bool(r.get("promoted", False)) for r in mA_live)
            n_live_A = sum(1 for r in mA_live if bool(r.get("is_generated", False)))
            if (not prom_A) and (n_live_A <= max_live_admitted):
                ctxA, fkA, defA = _build_known_ctx(it["rows_A"], mid, known_ch_map)
                nov59A = _make_59_novels(mid, raw, it["rows_A"], it["novA"], smap_ds, fkA, defA, cond_col="keep_A")
                if nov59A:
                    XA59 = LIR.extract_pool_features(nov59A, ctxA, schema=LIR.FEATURE_SCHEMA_V1)
                    p59A = spec.predict_proba(XA59)
                    mA = LIR.admit_specialist_candidates(mA_live, nov59A, p59A, policy_59, top_k=CUT)
                else:
                    mA = mA_live
            else:
                mA = mA_live

            # Cond B
            prom_B = any(bool(r.get("promoted", False)) for r in mB_live)
            n_live_B = sum(1 for r in mB_live if bool(r.get("is_generated", False)))
            if (not prom_B) and (n_live_B <= max_live_admitted):
                ctxB, fkB, defB = _build_known_ctx(it["rows_B"], mid, known_ch_map)
                nov59B = _make_59_novels(mid, raw, it["rows_B"], it["novB"], smap_ds, fkB, defB, cond_col="keep_B")
                if nov59B:
                    XB59 = LIR.extract_pool_features(nov59B, ctxB, schema=LIR.FEATURE_SCHEMA_V1)
                    p59B = spec.predict_proba(XB59)
                    mB = LIR.admit_specialist_candidates(mB_live, nov59B, p59B, policy_59, top_k=CUT)
                else:
                    mB = mB_live
            else:
                mB = mB_live
        else:
            mA, mB = mA_live, mB_live

        out["mid"].append(mid)
        out["plA"].append(P2._place(mA, it["tkeys"]))
        out["plB"].append(P2._place(mB, it["tkeys"]))
        out["ngA"].append(sum(1 for r in mA if r.get("is_generated")))
        out["admA"].append(mA)
        out["admB"].append(mB)
    return out


def eval_unprom_union(
    items: Sequence[Mapping[str, Any]],
    models_v1: Mapping[int, Mapping[str, Any]],
    cands59_by_mol: Mapping[str, Sequence[Mapping[str, Any]]],
    st: Mapping[str, Any],
    smap_59: Mapping[str, Mapping[tuple[str, str], Mapping[str, float]]],
    policy: LIR.SpecialistAdmissionPolicy,
    *,
    refit: bool = False,
) -> dict[str, Any]:
    """Weak `!promoted` union: merge `#59` into `novA`/`novB` on `!promoted` queries, frozen or refit OOF."""
    union_items: list[dict[str, Any]] = []
    for it in items:
        mid = str(it["molecule_id"])
        ds = str(it["dataset"])
        raw = cands59_by_mol.get(mid)
        if not raw:
            union_items.append(dict(it))
            continue
        known_ch_map = st["per_ds"][ds]["known_ch_map"]
        smap_ds = smap_59[ds]
        tkeys = it["tkeys"]

        prom_A = any(bool(r.get("promoted", False)) for r in it["rows_A"])
        prom_B = any(bool(r.get("promoted", False)) for r in it["rows_B"])

        novA = list(it["novA"])
        XA = it["XA"]
        if not prom_A:
            ctxA, fkA, defA = _build_known_ctx(it["rows_A"], mid, known_ch_map)
            n59A = _make_59_novels(mid, raw, it["rows_A"], it["novA"], smap_ds, fkA, defA, cond_col="keep_A")
            if n59A:
                novA = novA + n59A
                XA = LIR.extract_pool_features(novA, ctxA, schema=LIR.FEATURE_SCHEMA_V1)

        novB = list(it["novB"])
        XB = it["XB"]
        yB = it["yB"]
        if not prom_B:
            ctxB, fkB, defB = _build_known_ctx(it["rows_B"], mid, known_ch_map)
            n59B = _make_59_novels(mid, raw, it["rows_B"], it["novB"], smap_ds, fkB, defB, cond_col="keep_B")
            if n59B:
                novB = novB + n59B
                XB = LIR.extract_pool_features(novB, ctxB, schema=LIR.FEATURE_SCHEMA_V1)
                yB = np.array([1.0 if str(g["key"]) in tkeys else 0.0 for g in novB], dtype=np.float64)

        it2 = dict(it)
        it2.update({"novA": novA, "novB": novB, "XA": XA, "XB": XB, "yB": yB})
        union_items.append(it2)

    if refit:
        _, pA, pB = fit_oof_v1_models(union_items)
    else:
        pA = [np.zeros(len(it["novA"]), dtype=np.float64) for it in union_items]
        pB = [np.zeros(len(it["novB"]), dtype=np.float64) for it in union_items]
        for i, it in enumerate(union_items):
            f = int(it["fold"])
            if f in models_v1:
                if len(it["novA"]):
                    pA[i] = models_v1[f].predict_proba(it["XA"])
                if len(it["novB"]):
                    pB[i] = models_v1[f].predict_proba(it["XB"])

    out = {"mid": [], "plA": [], "plB": [], "ngA": [], "admA": [], "admB": []}
    for it, a, b in zip(union_items, pA, pB):
        mA = LIR.admit_specialist_candidates(it["rows_A"], it["novA"], a, policy, top_k=CUT)
        mB = LIR.admit_specialist_candidates(it["rows_B"], it["novB"], b, policy, top_k=CUT)
        out["mid"].append(it["molecule_id"])
        out["plA"].append(P2._place(mA, it["tkeys"]))
        out["plB"].append(P2._place(mB, it["tkeys"]))
        out["ngA"].append(sum(1 for r in mA if r.get("is_generated")))
        out["admA"].append(mA)
        out["admB"].append(mB)
    return out


def run_official_judge(
    tag: str,
    st: Mapping[str, Any],
    items_by_mode: Mapping[str, Sequence[Mapping[str, Any]]],
    res_by_mode: Mapping[str, Mapping[str, Any]],
    base_v4_by_mode: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Write ranked dirs to worktree build/ and run official `judge.py lao` + `judge.py dirs`."""
    P2.EVAL_DIR = WORK_OUT / "phase4_judge_dirs"
    P2.RECORD_DIR = RES_DIR
    out_j: dict[str, Any] = {}
    cand_root = None
    v4_root = None
    for mode in MODES:
        cand_root = P2.write_variant_dirs(st, tag, mode, items_by_mode[mode], res_by_mode[mode])
        v4_root = P2.write_variant_dirs(st, "reach_v4_unlocked", mode, items_by_mode[mode], base_v4_by_mode[mode])
        out_j[f"lao_{mode}"] = P2.judge_lao(tag, cand_root, mode)

    out_j["dirs_condA_vs_base"] = P2.judge_dirs(tag, cand_root)
    dirs_v4_json = RES_DIR / f"judge_dirs_{tag}_condA_vs_v4_dev04.json"
    subprocess.run([
        sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "dirs",
        "--base-noref-dir", str(v4_root / "cond_a" / "noref"), "--noref-dir", str(cand_root / "cond_a" / "noref"),
        "--base-twins-dir", str(v4_root / "cond_a" / "twins"), "--twins-dir", str(cand_root / "cond_a" / "twins"),
        "--tier", "dev04", "--out-json", str(dirs_v4_json), "--no-log",
    ], check=True)
    out_j["dirs_condA_vs_v4"] = json.loads(dirs_v4_json.read_text(encoding="utf-8"))
    return out_j


def main() -> int:
    t0 = time.time()
    _log("=== Step 1: Loading static dev04 cube & verifying 13,002 Stage-2 Colab scores ===")
    e180 = R51A._load_e180()
    st = P2.load_static(CACHE_DIR)
    masks = st["masks"]
    smap_59, verify_report = verify_and_map_stage2_scores(st)
    df59 = pq.read_table(STAGE1_PQ).to_pandas()
    df59["molecule_id"] = df59["molecule_id"].astype(str)
    df59["key"] = df59["key"].astype(str)

    _log("=== Step 2: Fitting strict 5-fold OOF `live` `v1` baselines (`reach_v3_p12_hygiene` & `reach_v4_unlocked`) ===")
    items_hyg: dict[str, list[dict[str, Any]]] = {}
    models_v1: dict[str, dict[int, dict[str, Any]]] = {}
    probs_v1: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    res_hyg: dict[str, dict[str, Any]] = {}
    res_v4: dict[str, dict[str, Any]] = {}
    frames: dict[str, dict[str, pd.DataFrame]] = {}
    results: dict[str, dict[str, Any]] = {}

    def _reg(name: str, mode: str, res: dict[str, Any]) -> None:
        frames.setdefault(name, {})[mode] = P2.per_molecule_frame(st, res, mode)
        results.setdefault(name, {})[mode] = res

    for mode in MODES:
        raw_it = P2.build_items(st, "live", mode, LIR.FEATURE_SCHEMA_V1)
        hyg_it = R51A._filter_items_e180(raw_it, e180)
        items_hyg[mode] = hyg_it
        mods, pA, pB = fit_oof_v1_models(hyg_it)
        models_v1[mode] = mods
        probs_v1[mode] = (pA, pB)

        def _eval_base(pol: LIR.SpecialistAdmissionPolicy) -> dict[str, Any]:
            out = {"mid": [], "plA": [], "plB": [], "ngA": [], "admA": [], "admB": []}
            for it, a, b in zip(hyg_it, pA, pB):
                mA = LIR.admit_specialist_candidates(it["rows_A"], it["novA"], a, pol, top_k=CUT)
                mB = LIR.admit_specialist_candidates(it["rows_B"], it["novB"], b, pol, top_k=CUT)
                out["mid"].append(it["molecule_id"])
                out["plA"].append(P2._place(mA, it["tkeys"]))
                out["plB"].append(P2._place(mB, it["tkeys"]))
                out["ngA"].append(sum(1 for r in mA if r.get("is_generated")))
                out["admA"].append(mA)
                out["admB"].append(mB)
            return out

        res_hyg[mode] = _eval_base(P1.REACH_V3_P12)
        res_v4[mode] = _eval_base(REACH_V4_POLICY)
        _reg("reach_v3_p12_hygiene", mode, res_hyg[mode])
        _reg("reach_v4_unlocked", mode, res_v4[mode])

    _log("=== Step 3: Evaluating #59 Pos across isolated fallback & !promoted union grid ===")
    # Safe isolated fallback policy: no Tier-1/2/3 overwrite of top-3, admits into slots >=4 (or tail >=8)
    fb_safe_p12 = LIR.SpecialistAdmissionPolicy(
        kmax=2, protect_top_m=3, min_place=4, protect_library_hits=True,
        prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
        min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5,
        tail_kmax=5, tail_prob_threshold=0.04, tail_min_place=8, tail_slot_margin=0.0,
    )
    fb_safe_p25 = replace(fb_safe_p12, prob_threshold_slot1=0.25, prob_threshold_slot2=0.25, tail_prob_threshold=0.08)
    fb_tail_only = LIR.SpecialistAdmissionPolicy(
        kmax=1, protect_top_m=3, min_place=8, protect_library_hits=True,
        prob_threshold_slot1=0.999, prob_threshold_slot2=0.999,
        min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5,
        tail_kmax=5, tail_prob_threshold=0.04, tail_min_place=8, tail_slot_margin=0.0,
    )

    configs: list[tuple[str, str, float, int, Any]] = []
    for mc_thr in (0.60, 0.65, 0.68, 0.70):
        for k_cap in (10, 20, 40):
            lbl = f"mc{int(round(mc_thr * 100))}_k{k_cap}"
            configs.append((f"fb_lt2_{lbl}", "fb_lt2", mc_thr, k_cap, fb_safe_p12))
            configs.append((f"union_frz_{lbl}", "union_frz", mc_thr, k_cap, REACH_V4_POLICY))
    # Extra focused checks on mc60_k40, mc65_k20, mc60_k20 (keep refit only on mc60_k20 for fast completion)
    for mc_thr, k_cap in ((0.60, 40), (0.65, 20), (0.60, 20)):
        lbl = f"mc{int(round(mc_thr * 100))}_k{k_cap}"
        configs.append((f"fb_eq0_{lbl}", "fb_eq0", mc_thr, k_cap, fb_safe_p12))
        configs.append((f"fb_lt2_p25_{lbl}", "fb_lt2", mc_thr, k_cap, fb_safe_p25))
        configs.append((f"fb_lt2_tail_{lbl}", "fb_lt2", mc_thr, k_cap, fb_tail_only))
    configs.append(("union_refit_mc60_k20", "union_refit", 0.60, 20, REACH_V4_POLICY))

    cands_cache: dict[tuple[float, int], dict[str, list[dict[str, Any]]]] = {}
    paired_vs_v4: dict[str, Any] = {}
    paired_vs_hyg: dict[str, Any] = {}
    summaries: dict[str, Any] = {}

    for tag, kind, mc_thr, k_cap, pol in configs:
        if (mc_thr, k_cap) not in cands_cache:
            cands_cache[(mc_thr, k_cap)] = build_59_cands_by_mol(df59, mc_thr, k_cap)
        c59 = cands_cache[(mc_thr, k_cap)]
        for mode in MODES:
            if kind == "fb_lt2":
                res = eval_isolated_fallback(items_hyg[mode], res_v4[mode], models_v1[mode], c59, st, smap_59, pol, max_live_admitted=1)
            elif kind == "fb_eq0":
                res = eval_isolated_fallback(items_hyg[mode], res_v4[mode], models_v1[mode], c59, st, smap_59, pol, max_live_admitted=0)
            elif kind == "union_frz":
                res = eval_unprom_union(items_hyg[mode], models_v1[mode], c59, st, smap_59, pol, refit=False)
            elif kind == "union_refit":
                res = eval_unprom_union(items_hyg[mode], models_v1[mode], c59, st, smap_59, pol, refit=True)
            else:
                raise ValueError(kind)
            _reg(tag, mode, res)

        paired_vs_v4[tag] = {m: P2.paired_table(frames[tag][m], frames["reach_v4_unlocked"][m], masks) for m in MODES}
        paired_vs_hyg[tag] = {m: P2.paired_table(frames[tag][m], frames["reach_v3_p12_hygiene"][m], masks) for m in MODES}
        summaries[tag] = {m: P2.slice_summary(frames[tag][m], masks) for m in MODES}

        dv4 = paired_vs_v4[tag]["noref"]
        dv4_tw = paired_vs_v4[tag]["twins"]
        s_nr = summaries[tag]["noref"]
        _log(
            f"[{tag:24s}] vs_v4 noref: np={dv4['np_annotated']['delta_net25']:+.4f}{dv4['np_annotated']['delta_net25_ci95']} "
            f"ev={dv4['enveda_0_4']['delta_net25']:+.4f}{dv4['enveda_0_4']['delta_net25_ci95']} "
            f"tb={dv4['timsbench']['delta_net25']:+.4f} pc={dv4['dev_pubchem_only']['delta_net25']:+.4f} "
            f"| tw_np={dv4_tw['np_annotated']['delta_net25']:+.4f}{dv4_tw['np_annotated']['delta_net25_ci95']} "
            f"| H1={s_nr['np_annotated']['H_top1']:.4f} genA={s_nr['dev_0_4']['gen_A']:.3f}"
        )

    # Pick best config clearing CI-Positive Bundling vs reach_v4_unlocked
    best_tag = None
    best_score = -1e9
    for tag, _, _, _, _ in configs:
        dv4 = paired_vs_v4[tag]["noref"]
        s_nr = summaries[tag]["noref"]
        if s_nr["np_annotated"]["H_top1"] > 0.0:
            continue
        if dv4["timsbench"]["delta_net25"] < -1e-6:
            continue
        if dv4["dev_pubchem_only"]["delta_net25"] < -0.0005:
            continue
        sc = float(dv4["np_annotated"]["delta_net25"]) + 0.5 * float(dv4["enveda_0_4"]["delta_net25"])
        if sc > best_score:
            best_score = sc
            best_tag = tag

    judge_out: dict[str, Any] = {}
    judge_tags = [t for t in dict.fromkeys([best_tag, "fb_lt2_mc60_k20", "fb_lt2_tail_mc60_k20"]) if t and t in results]
    for jt in judge_tags:
        _log(f"=== Step 4: Running official `judge.py lao` + `judge.py dirs` on `{jt}` ===")
        judge_out[jt] = run_official_judge(jt, st, items_hyg, results[jt], res_v4)
        for k, v in judge_out[jt].items():
            _log(f"  judge[{jt}][{k}]: verdict={v.get('verdict')}")

    report = {
        "title": "W12 #59 Phase 4: Full Stage-2 Nested OOF LAO Evaluation (GLACIER v2 Pos PredictedParentIndex)",
        "elapsed_sec": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "stage2_verification": verify_report,
        "best_tag": best_tag,
        "baselines": {
            "reach_v3_p12_hygiene": {m: P2.slice_summary(frames["reach_v3_p12_hygiene"][m], masks) for m in MODES},
            "reach_v4_unlocked": {m: P2.slice_summary(frames["reach_v4_unlocked"][m], masks) for m in MODES},
        },
        "variants": summaries,
        "paired_vs_v4": paired_vs_v4,
        "paired_vs_hyg": paired_vs_hyg,
        "official_judge": judge_out,
    }
    out_json = RES_DIR / "phase4_stage2_lao_report.json"
    DC._atomic_write_json(out_json, report)
    _log(f"Saved {out_json} in {report['elapsed_sec']}s (best_tag={best_tag})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
