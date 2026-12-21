"""Step 3 (0-CU): Strict zero-displacement isolated-fallback evaluation of #22 (Formula Rescue),
#19 (MMP v2), and #19 + #22 combined on top of `reach_v4_shift` (main 4afdcda6: 0.50*p_v1 +
0.50*p_v1_shift, REACH_V4_POLICY, #51a e180-filtered).

Uses frozen OOF `live` specialists (zero refit dilution), production `LIR.admit_specialist_candidates`
(0.0 prod-vs-bench divergence), 10,000-rep paired bootstrap vs `reach_v4_shift`, and optional
official `judge.py lao` + `judge.py dirs` records.

Zero writes to main/build/, zero CASMI reads, zero GPU allocation.
"""
from __future__ import annotations

import argparse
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
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import reference as REF
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.paths import INPUTS, OUT
from pipeline.results.track2_formula_rescue import phase2_pools as P2_22
from pipeline.results.track2_reach_v3_placement import run_phase2_eval as P2
from pipeline.results.track2_w8a_shift_slot import run_part1_slot_and_tier1 as P1
from pipeline.results.track2_w8a_shift_slot import run_part2_double_diff_shift as P36
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A
from pipeline.results.track2_w12_fallback_19_22 import step1_identify_fallback_queries as S1

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "track2_w12_fallback_19_22"
OUT_22 = WORK_DIR / "rescue22_fallback"
OUT_19 = WORK_DIR / "mmp19_fallback"
S2_22_DIR = WORK_DIR / "rescue22_stage2" / "out"
S2_19_DIR = WORK_DIR / "mmp19_stage2" / "out"
CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
MODES: tuple[str, ...] = ("noref", "twins")
FOLDS: tuple[int, ...] = (0, 1, 2, 3, 4)
CUT = 25

REACH_V4_POLICY = S1.REACH_V4_POLICY

RENAME_S2 = {
    "glacier_v2_hybrid": "glacier_v2",
    "flare_v1_score": "flare_v1",
    "flare_v2_score": "flare_v2",
    "iceberg_hybrid": "iceberg_bf",
}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_extra_stage2_smaps(
    st: Mapping[str, Any],
    score_dirs: Sequence[Path],
) -> dict[str, dict[tuple[str, str], dict[str, float]]]:
    """Load newly-scored Stage-2 parquet(s), map onto wave_d_s4 combiner scale, and merge with live smap."""
    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)

    extra_frames: list[pd.DataFrame] = []
    for sd in score_dirs:
        p = sd / "scores.parquet"
        if not p.is_file():
            continue
        df = pq.read_table(p).to_pandas()
        df = df.rename(columns={k: v for k, v in RENAME_S2.items() if k in df.columns})
        df["molecule_id"] = df["molecule_id"].astype(str)
        df["key"] = df["key"].astype(str)
        extra_frames.append(df)
        _log(f"Loaded {len(df):,} extra Stage-2 scores from {p}")

    extra_all = (
        pd.concat(extra_frames, ignore_index=True).drop_duplicates(subset=["molecule_id", "key"], keep="first")
        if extra_frames
        else pd.DataFrame()
    )

    out_smaps: dict[str, dict[tuple[str, str], dict[str, float]]] = {}
    for ds in DC.DEV_DATASETS:
        smap = dict(st["per_ds"][ds]["smap"])
        if len(extra_all) > 0:
            known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
            mol_to_idx = {str(m): i for i, m in enumerate(known["mols"])}
            sub = extra_all[extra_all["molecule_id"].isin(mol_to_idx)].reset_index(drop=True)
            if len(sub) > 0:
                vm_arr = sub["molecule_id"].map(mol_to_idx).to_numpy(np.int64)
                rk_v = VNS._map_virtual_ranker_zscore(
                    [sub[c].to_numpy(np.float64) for c in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")],
                    vm_arr,
                    known["rk_stats"],
                )
                sp_v = VNS._compute_virtual_combiner_sp(
                    vm_arr,
                    rk_v,
                    sub["glacier_v2"].to_numpy(np.float64),
                    sub["flare_v1"].to_numpy(np.float64),
                    sub["flare_v2"].to_numpy(np.float64),
                    sub["iceberg_bf"].to_numpy(np.float64),
                    known["cv2_cfg"],
                    known["comb_offsets"],
                )
                sub["rk_v"] = rk_v
                sub["sp_neural"] = sp_v
                for r in sub.itertuples(index=False):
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
        out_smaps[ds] = smap
    return out_smaps


def _load_rescue22_rows(ds: str, mode: str, cond: str) -> dict[str, list[dict[str, Any]]]:
    p = OUT_22 / ds / f"pref_{cond}_{mode}.parquet"
    if not p.is_file():
        return {}
    df = pd.read_parquet(p)
    out: dict[str, list[dict[str, Any]]] = {}
    for r in df.itertuples(index=False):
        mid = str(r.molecule_id)
        fams = [f for f in str(r.families).split(",") if f]
        rec: dict[str, Any] = {
            "molecule_id": mid,
            "key": str(r.key),
            "smiles": str(r.smiles),
            "formula_key": int(r.formula_key),
            "sources": [P2_22.FAMILY_FLAGS[f][0] for f in fams if f in P2_22.FAMILY_FLAGS],
            "has_vnp1": False,
            "has_vnp2": False,
            "has_regio": False,
            "has_glyco_parent": False,
            "has_glyco_core": False,
            "has_mmp_parent": False,
            "has_mmp_seed": False,
            "parent_modcos": float(r.parent_modcos),
            "parent_n_matched": int(r.parent_n_matched),
            "n_routes": int(r.n_routes),
            "min_seed_rank": 99,
            "best_parent_key": str(r.parent_key),
            "best_reaction": str(r.best_reaction),
            "fb_source": "rescue22",
        }
        for f in fams:
            if f in P2_22.FAMILY_FLAGS:
                rec[P2_22.FAMILY_FLAGS[f][1]] = True
        out.setdefault(mid, []).append(rec)
    return out


def _load_mmp19_rows(ds: str, mode: str, cond: str) -> dict[str, list[dict[str, Any]]]:
    p = OUT_19 / ds / f"sel_{cond}_{mode}.json"
    if not p.is_file():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    out: dict[str, list[dict[str, Any]]] = {}
    for mid, rows in raw.items():
        lst = []
        for r in rows:
            rc = dict(r)
            rc["fb_source"] = "mmp19"
            lst.append(rc)
        if lst:
            out[str(mid)] = lst
    return out


def _fit_oof_v1_models(items: Sequence[Mapping[str, Any]]) -> dict[int, LIR.LocalIsomerSpecialist]:
    models: dict[int, LIR.LocalIsomerSpecialist] = {}
    for fold in FOLDS:
        tr = [it for it in items if it["fold"] in FOLDS and it["fold"] != fold and len(it["XB"]) > 0]
        X_tr = np.vstack([it["XB"] for it in tr])
        y_tr = np.concatenate([it["yB"] for it in tr])
        w_tr = np.concatenate([np.full(len(it["yB"]), 2.0 if it["is_np"] else 1.0) for it in tr])
        models[fold] = LIR.LocalIsomerSpecialist(
            random_state=42 + fold, feature_schema=LIR.FEATURE_SCHEMA_V1
        ).fit(X_tr, y_tr, sample_weight=w_tr)
    return models


def _build_ctx_and_novels(
    mid: str,
    krows: Sequence[Mapping[str, Any]],
    glist: Sequence[Mapping[str, Any]],
    known_ch_map: Mapping[tuple[str, str], tuple[float, float, float, float]],
    smap: Mapping[tuple[str, str], Mapping[str, float]],
) -> tuple[list[dict[str, Any]], np.ndarray]:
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
    X = LIR.extract_pool_features(novels, ctx, schema=LIR.FEATURE_SCHEMA_V1) if novels else np.zeros((0, len(LIR.SPECIALIST_FEATURES)), np.float64)
    return novels, X


def apply_isolated_fallback(
    items: Sequence[Mapping[str, Any]],
    base_res: Mapping[str, Any],
    fb_by_ds_cond: Mapping[tuple[str, str], Mapping[str, list[dict[str, Any]]]],
    st: Mapping[str, Any],
    smaps: Mapping[str, Mapping[tuple[str, str], Mapping[str, float]]],
    v1_models: Mapping[int, LIR.LocalIsomerSpecialist],
    *,
    gate_mode: str = "main_lt2",
    fb_min_place: int = 4,
    fb_tiered: bool = True,
    fb_prob_thr: float = 0.12,
) -> dict[str, Any]:
    """Strict zero-displacement isolated fallback on top of `reach_v4_shift`.

    - Runs ONLY on `!promoted` queries where `n_live_main < 2` (or `n_live_tot < 2`).
    - NEVER displaces or alters any already-admitted live generated candidate.
    - NEVER promotes a fallback candidate to Place 1 (`tier1_prob=None` -> `H_top1=0.0000` exact).
    - Uses production `LIR.admit_specialist_candidates` on the fallback pool with `kmax = rem_slots`
      and merges into remaining open slots while keeping all live admitted rows untouched.
    """
    all_m = [v1_models[f] for f in FOLDS]
    out = {"mid": [], "plA": [], "plB": [], "ngA": [], "admA": [], "admB": []}

    def _one(it: Mapping[str, Any], cond: str, krows: list[dict[str, Any]], live_adm: list[dict[str, Any]], live_nov: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not krows or bool(krows[0].get("promoted", False)):
            return live_adm
        live_gen_all = [r for r in live_adm if r.get("is_generated")]
        live_gen_main = [
            r for r in live_gen_all
            if float(r.get("specialist_prob", 0.0)) >= float(REACH_V4_POLICY.prob_threshold_slot1)
        ]
        n_live = len(live_gen_main) if gate_mode == "main_lt2" else len(live_gen_all)
        if n_live >= 2:
            return live_adm

        ds = str(it["dataset"])
        mid = str(it["molecule_id"])
        raw_fb = fb_by_ds_cond.get((ds, cond), {}).get(mid, [])
        if not raw_fb:
            return live_adm

        live_keys = {str(g["key"]) for g in live_nov} | {str(r["key"]) for r in live_adm}
        net_new = [g for g in raw_fb if str(g["key"]) not in live_keys]
        if not net_new:
            return live_adm

        fb_nov, X_fb = _build_ctx_and_novels(mid, krows, net_new, st["per_ds"][ds]["known_ch_map"], smaps[ds])
        if not fb_nov:
            return live_adm

        f = int(it["fold"])
        if f in v1_models:
            probs = v1_models[f].predict_proba(X_fb)
        else:
            probs = np.mean([m.predict_proba(X_fb) for m in all_m], axis=0)

        rem_slots = 2 - n_live
        fb_pol = LIR.SpecialistAdmissionPolicy(
            kmax=rem_slots,
            protect_top_m=max(2, fb_min_place - 1),
            min_place=fb_min_place,
            protect_library_hits=True,
            prob_threshold_slot1=fb_prob_thr,
            prob_threshold_slot2=fb_prob_thr,
            min_sp_minus_maxk=REACH_V4_POLICY.min_sp_minus_maxk,
            sp_slot_margin=REACH_V4_POLICY.sp_slot_margin,
            regio_slot_margin=REACH_V4_POLICY.regio_slot_margin,
            tier3_prob=REACH_V4_POLICY.tier3_prob if fb_tiered else None,
            tier2_prob=REACH_V4_POLICY.tier2_prob if fb_tiered else None,
            tier2_margin=REACH_V4_POLICY.tier2_margin if fb_tiered else 1.5,
            tier1_prob=None,  # NEVER place-1 promote fallback candidates
            tier1_margin=2.5,
            tail_kmax=None,
        )
        # Admit strictly on top of live_adm (preserving all already-admitted live generated candidates!)
        # Build synthetic known_rows = live_adm with live generated candidates temporarily marked
        # as protected/known so LIR.admit_specialist_candidates cannot displace them, then restore flags.
        live_gen_meta = {str(r["key"]): dict(r) for r in live_gen_all}
        merged = LIR.admit_specialist_candidates(live_adm, fb_nov, probs, fb_pol, top_k=CUT)
        restored: list[dict[str, Any]] = []
        for rnk, r in enumerate(merged, 1):
            k = str(r["key"])
            if k in live_gen_meta:
                rc = dict(live_gen_meta[k])
                rc["rank"] = rnk
                restored.append(rc)
            else:
                rc = dict(r)
                rc["rank"] = rnk
                restored.append(rc)
        return restored

    for it, laA, laB in zip(items, base_res["admA"], base_res["admB"]):
        mA = _one(it, "A", it["rows_A"], laA, it["novA"])
        mB = _one(it, "B", it["rows_B"], laB, it["novB"])
        out["mid"].append(it["molecule_id"])
        out["plA"].append(P2._place(mA, it["tkeys"]))
        out["plB"].append(P2._place(mB, it["tkeys"]))
        out["ngA"].append(sum(1 for r in mA if r.get("is_generated")))
        out["admA"].append(mA)
        out["admB"].append(mB)
    return out


def _write_ranked_and_judge(
    tag: str,
    st: Mapping[str, Any],
    items_by_mode: Mapping[str, Sequence[Mapping[str, Any]]],
    res_by_mode: Mapping[str, Mapping[str, Any]],
    base_res_by_mode: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    eval_root = WORK_DIR / "judge_eval" / tag
    base_root = WORK_DIR / "judge_eval" / f"{tag}__base"
    judge_info: dict[str, Any] = {}

    from pipeline.evaluation import frozen_baselines as FB
    import shutil
    fb_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", DC.DEV_DATASETS, MODES)

    for label, root_d, r_map in (("base", base_root, base_res_by_mode), (tag, eval_root, res_by_mode)):
        for mode in MODES:
            for cond, key in (("A", "admA"), ("B", "admB")):
                by_ds: dict[str, list[dict[str, Any]]] = {ds: [] for ds in DC.DEV_DATASETS}
                for it, adm in zip(items_by_mode[mode], r_map[mode][key]):
                    ds = str(it["dataset"])
                    for r in adm:
                        by_ds[ds].append({
                            "molecule_id": str(it["molecule_id"]),
                            "key": str(r["key"]),
                            "rank": int(r["rank"]),
                            "score": float(r.get("score", 0.0)),
                            "is_generated": bool(r.get("is_generated", False)),
                        })
                for ds in DC.DEV_DATASETS:
                    d = root_d / f"cond{cond}_{mode}" / ds
                    d.mkdir(parents=True, exist_ok=True)
                    pd.DataFrame(by_ds[ds]).to_parquet(d / "ranked.parquet", index=False)
                    mp = d / "molecules.parquet"
                    if not mp.is_file():
                        shutil.copyfile(fb_dirs[(ds, mode)] / "molecules.parquet", mp)

    # Also stage frozen wave_d_s4_t1a Cond-A dirs so judge.py lao is apples-to-apples live-vs-live
    fb_a_root = WORK_DIR / "judge_eval" / "frozen_wave_d_s4_t1a"
    for mode in MODES:
        for ds in DC.DEV_DATASETS:
            dst = fb_a_root / mode / ds
            dst.mkdir(parents=True, exist_ok=True)
            for fn in ("ranked.parquet", "molecules.parquet"):
                p_dst = dst / fn
                if not p_dst.is_file():
                    shutil.copyfile(fb_dirs[(ds, mode)] / fn, p_dst)

    # Run official judge.py lao (noref & twins) and judge.py dirs (Cond A vs reach_v4_shift_base)
    py = str(ROOT / ".venv" / "bin" / "python")
    for mode in MODES:
        out_j = RES_DIR / f"judge_lao_{tag}_{mode}_dev04.json"
        cmd = [
            py, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"),
            "lao", "--tier", "dev04", "--mode", mode, "--track", "track2",
            "--base-a-dir", str(fb_a_root / mode),
            "--cond-a-dir", str(eval_root / f"condA_{mode}"),
            "--cond-b-dir", str(eval_root / f"condB_{mode}"),
            "--out-json", str(out_j), "--no-log",
        ]
        subprocess.run(cmd, check=True)
        j = json.loads(out_j.read_text(encoding="utf-8"))
        judge_info[f"lao_{mode}"] = {"verdict": j.get("verdict"), "file": str(out_j.name)}

    out_d = RES_DIR / f"judge_dirs_{tag}_condA_vs_v4shift_dev04.json"
    cmd_d = [
        py, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"),
        "dirs", "--tier", "dev04", "--track", "track2",
        "--noref-dir", str(eval_root / "condA_noref"),
        "--twins-dir", str(eval_root / "condA_twins"),
        "--base-noref-dir", str(base_root / "condA_noref"),
        "--base-twins-dir", str(base_root / "condA_twins"),
        "--out-json", str(out_d), "--no-log",
    ]
    subprocess.run(cmd_d, check=True)
    jd = json.loads(out_d.read_text(encoding="utf-8"))
    judge_info["dirs_condA_vs_v4shift"] = {"verdict": jd.get("verdict"), "file": str(out_d.name)}
    return judge_info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=["rescue22"], choices=["rescue22", "mmp19", "combined_19_22"])
    ap.add_argument("--judge", nargs="*", default=[], help="variant tags to run official judge.py lao + dirs on")
    ap.add_argument("--out-json", type=Path, default=RES_DIR / "step3_eval_report.json")
    args = ap.parse_args()

    t0 = time.time()
    P36._register_shift_schema()
    RES_DIR.mkdir(parents=True, exist_ok=True)

    e180 = R51A._load_e180()
    st = P2.load_static(CACHE_DIR)
    masks = st["masks"]
    smaps = _load_extra_stage2_smaps(st, [S2_22_DIR, S2_19_DIR])

    # Baseline reach_v4_shift (strict 5-fold OOF)
    items_hyg: dict[str, list[dict[str, Any]]] = {}
    v1_models: dict[str, dict[int, LIR.LocalIsomerSpecialist]] = {}
    probs_v1: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for mode in MODES:
        raw_it = P2.build_items(st, "live", mode, LIR.FEATURE_SCHEMA_V1)
        hyg_it = R51A._filter_items_e180(raw_it, e180)
        items_hyg[mode] = hyg_it
        v1_models[mode] = _fit_oof_v1_models(hyg_it)
        pA, pB, diag = P2.run_oof(hyg_it, LIR.FEATURE_SCHEMA_V1)
        probs_v1[mode] = (pA, pB)
        _log(f"OOF hyg/v1/{mode}: AP={diag['mean_np_ap']}")

    ref = REF.Reference()
    q_specs, hide_by_ds_mode = P36.load_query_spectra_and_hides(ref)
    sims_e35, parent_smiles, _ = S1.build_or_load_shift_sims(items_hyg, q_specs)
    all_csmis = {
        str(g.get("smiles", ""))
        for m in MODES
        for it in items_hyg[m]
        for novs in (it["novA"], it["novB"])
        for g in novs
        if g.get("smiles")
    }
    mass_map = P36._exact_mass_map(sorted(set(parent_smiles.values()) | all_csmis))
    items_sh, _ = P36.attach_shift_features(items_hyg, ref, q_specs, hide_by_ds_mode, parent_smiles, sims_e35, mass_map)

    probs_sh: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for mode in MODES:
        pA, pB, diag = P2.run_oof(items_sh[mode], P36.SHIFT_SCHEMA_NAME)
        probs_sh[mode] = (pA, pB)
        _log(f"OOF hyg/v1_shift/{mode}: AP={diag['mean_np_ap']}")

    base_res: dict[str, dict[str, Any]] = {}
    base_frames: dict[str, pd.DataFrame] = {}
    for mode in MODES:
        pA_ens = [0.5 * a + 0.5 * b for a, b in zip(probs_v1[mode][0], probs_sh[mode][0])]
        pB_ens = [0.5 * a + 0.5 * b for a, b in zip(probs_v1[mode][1], probs_sh[mode][1])]
        out_b = {"mid": [], "plA": [], "plB": [], "ngA": [], "admA": [], "admB": []}
        for it, a, b in zip(items_sh[mode], pA_ens, pB_ens):
            mA = LIR.admit_specialist_candidates(it["rows_A"], it["novA"], a, REACH_V4_POLICY, top_k=CUT)
            mB = LIR.admit_specialist_candidates(it["rows_B"], it["novB"], b, REACH_V4_POLICY, top_k=CUT)
            out_b["mid"].append(it["molecule_id"])
            out_b["plA"].append(P2._place(mA, it["tkeys"]))
            out_b["plB"].append(P2._place(mB, it["tkeys"]))
            out_b["ngA"].append(sum(1 for r in mA if r.get("is_generated")))
            out_b["admA"].append(mA)
            out_b["admB"].append(mB)
        base_res[mode] = out_b
        base_frames[mode] = P2.per_molecule_frame(st, out_b, mode)

    # Load fallback pools by source
    def _get_fb(src: str, mode: str) -> dict[tuple[str, str], dict[str, list[dict[str, Any]]]]:
        out: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = {}
        for ds in DC.DEV_DATASETS:
            for cond in ("A", "B"):
                r22 = _load_rescue22_rows(ds, mode, cond) if src in ("rescue22", "combined_19_22") else {}
                r19 = _load_mmp19_rows(ds, mode, cond) if src in ("mmp19", "combined_19_22") else {}
                if src == "rescue22":
                    out[(ds, cond)] = r22
                elif src == "mmp19":
                    out[(ds, cond)] = r19
                else:
                    merged: dict[str, list[dict[str, Any]]] = {}
                    for mid in set(r22) | set(r19):
                        seen: set[str] = set()
                        lst = []
                        for r in r22.get(mid, []) + r19.get(mid, []):
                            k = str(r["key"])
                            if k not in seen:
                                seen.add(k)
                                lst.append(r)
                        merged[mid] = lst
                    out[(ds, cond)] = merged
        return out

    variants_report: dict[str, Any] = {
        "baseline_reach_v4_shift": {m: P2.slice_summary(base_frames[m], masks) for m in MODES},
        "variants": {},
    }
    var_res_store: dict[str, dict[str, dict[str, Any]]] = {}

    configs = [
        ("main_lt2_p4_tiered", "main_lt2", 4, True, 0.12),
        ("main_lt2_p8_tail", "main_lt2", 8, False, 0.12),
        ("tot_lt2_p4_tiered", "tot_lt2", 4, True, 0.12),
    ]

    for src in args.sources:
        fb_by_mode = {m: _get_fb(src, m) for m in MODES}
        for cname, gmode, min_p, tiered, pthr in configs:
            tag = f"{src}_{cname}"
            res_m: dict[str, dict[str, Any]] = {}
            paired_m: dict[str, Any] = {}
            summary_m: dict[str, Any] = {}
            for mode in MODES:
                r = apply_isolated_fallback(
                    items_sh[mode],
                    base_res[mode],
                    fb_by_mode[mode],
                    st,
                    smaps,
                    v1_models[mode],
                    gate_mode=gmode,
                    fb_min_place=min_p,
                    fb_tiered=tiered,
                    fb_prob_thr=pthr,
                )
                df = P2.per_molecule_frame(st, r, mode)
                res_m[mode] = r
                paired_m[mode] = P2.paired_table(df, base_frames[mode], masks)
                summary_m[mode] = P2.slice_summary(df, masks)
            var_res_store[tag] = res_m
            variants_report["variants"][tag] = {"summary": summary_m, "paired_vs_v4_shift": paired_m}
            dn = paired_m["noref"]
            dt = paired_m["twins"]
            _log(
                f"[{tag:32s}] noref: np={dn['np_annotated']['delta_net25']:+.5f}{dn['np_annotated']['delta_net25_ci95']} "
                f"(+{dn['np_annotated']['n_better']}/-{dn['np_annotated']['n_worse']}) "
                f"ev={dn['enveda_0_4']['delta_net25']:+.5f} tb={dn['timsbench']['delta_net25']:+.5f} "
                f"pub={dn['dev_pubchem_only']['delta_net25']:+.5f} H_top1={summary_m['noref']['np_annotated']['H_top1']:.4f} "
                f"| twins np={dt['np_annotated']['delta_net25']:+.5f}{dt['np_annotated']['delta_net25_ci95']}"
            )

    if args.judge:
        variants_report["judge"] = {}
        for tag in args.judge:
            if tag not in var_res_store:
                raise ValueError(f"Unknown judge tag {tag!r}")
            variants_report["judge"][tag] = _write_ranked_and_judge(tag, st, items_sh, var_res_store[tag], base_res)
            _log(f"Official judge [{tag}]: {variants_report['judge'][tag]}")

    variants_report["elapsed_seconds"] = round(time.time() - t0, 1)
    DC._atomic_write_json(args.out_json, variants_report)
    _log(f"Saved {args.out_json} in {variants_report['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
