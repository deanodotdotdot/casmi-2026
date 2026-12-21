"""Part C1 (Wave 6 W6-C, Stripped Idea #30): Confidence-gated weak-query Stage-1 pool routing.

0-CU CPU kill-test on top of Reach v3 (`live_v1_nested_t3t2`, merged at `0ab94ddd`).
Routes a query to a wider Stage-1 pool (`v3` or `live U v3`) ONLY when:
  - `!has_promoted` (no library-promoted known hit), AND
  - `max_known_sp <= tau_weak` (threshold chosen strictly on inner folds; zero leakage).

Evaluates strictly on dev04 folds 0-4 (no CASMI file is ever opened):
  - Reproduces Reach v3 (`live_v1_nested_t3t2`) baseline from `build/track2_reach_v2/score_cache/`.
  - Runs 5-fold nested OOF selection of `tau_weak` (using inner-OOF specialists that never saw fold f).
  - Tests both `v3` and `live_union_v3` (union preserving per-source diversity caps), and both
    fixed `live` OOF specialist and refit OOF specialist on the routed pool.
  - Runs official `judge.py lao --tier dev04` (`noref` & `twins`) and `judge.py dirs --tier dev04`
    (Condition A) with `--no-log`, plus 10,000-draw paired bootstrap against Reach v3.
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.paths import INPUTS, OUT
from pipeline.results.track2_reach_v3_placement import run_phase2_eval as P2

RES_DIR = Path(__file__).resolve().parent
EVAL_DIR = OUT / "track2_weak_stage1_formula3" / "part_c1"
CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
V3_PLACEMENT_JSON = ROOT / "pipeline" / "results" / "track2_reach_v3_placement" / "placement_selection.json"

MODES = ("noref", "twins")
FOLDS = (0, 1, 2, 3, 4)
SCHEMA = LIR.FEATURE_SCHEMA_V1
CUT = 25

# Quantiles of Condition-A `!promoted` `max_known_sp` on the 4 training folds (inner-fold chosen)
TAU_QUANTILES: tuple[str, ...] = (
    "never", "q10", "q20", "q30", "q40", "q50", "q60", "q75", "q90", "all_unpromoted"
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _merge_union_lists(live_list: list[dict[str, Any]], v3_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Union of `live` and `v3` candidate lists, preserving `live` rows and appending extra `v3` keys."""
    out = [dict(r) for r in live_list]
    seen = {str(r["key"]) for r in out}
    for r in v3_list:
        k = str(r["key"])
        if k not in seen:
            seen.add(k)
            out.append(dict(r))
    return out


def _prep_pool(
    mid: str,
    krows: list[dict[str, Any]],
    glist: list[dict[str, Any]],
    known_ch_map: Mapping[tuple[str, str], tuple[float, float, float, float]],
    smap: Mapping[tuple[str, str], Mapping[str, float]],
) -> tuple[list[dict[str, Any]], np.ndarray, float, bool]:
    ksp = [LIR.known_pure_sp_plus_f(r) for r in krows]
    fin_all = [x for x in ksp if math.isfinite(x)]
    fin_top5 = [x for x in ksp[:5] if math.isfinite(x)]
    max_known_sp = max(fin_all) if fin_all else 0.0
    has_promoted = any(bool(r.get("promoted", False)) for r in krows)

    k_ch = [known_ch_map.get((mid, str(r["key"])), (np.nan, np.nan, np.nan, np.nan)) for r in krows]
    arr = np.asarray(k_ch, dtype=np.float64).reshape(-1, 4)

    def _mx(j: int) -> float:
        col = arr[:, j]
        return float(np.nanmax(col)) if np.any(np.isfinite(col)) else 0.0

    ctx = {
        "max_known_sp": max_known_sp,
        "top5_known_sp": max(fin_top5) if fin_top5 else max_known_sp,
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
    X = LIR.extract_pool_features(novels, ctx, schema=SCHEMA)
    return novels, X, max_known_sp, has_promoted


def build_multi_pool_items(st: Mapping[str, Any], mode: str) -> list[dict[str, Any]]:
    """Build per-molecule items holding `live`, `v3`, and `union` (`live U v3`) pools side by side."""
    cache_dir = st["cache_dir"]
    truth = st["truth"]
    items: list[dict[str, Any]] = []
    for ds in DC.DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        known_ch_map = st["per_ds"][ds]["known_ch_map"]
        smap = st["per_ds"][ds]["smap"]
        g_wide = json.loads(P2.gen_path(cache_dir, ds, mode, "wide").read_text(encoding="utf-8"))
        g_unif = json.loads(P2.gen_path(cache_dir, ds, mode, "unified").read_text(encoding="utf-8"))
        g_gly = json.loads(P2.gen_path(cache_dir, ds, mode, "glyco_live").read_text(encoding="utf-8"))
        g_mmp = json.loads(P2.gen_path(cache_dir, ds, mode, "mmp_live").read_text(encoding="utf-8"))

        bdir = st["base_dirs"][(ds, mode)]
        mols_df = pq.read_table(bdir / "molecules.parquet").to_pandas()
        mids_ds = mols_df["molecule_id"].astype(str).tolist()
        rk_df = pq.read_table(bdir / "ranked.parquet").to_pandas()
        by_mid = {
            str(m): g.sort_values("rank", kind="mergesort").reset_index(drop=True)
            for m, g in rk_df.groupby("molecule_id", sort=False)
        }
        merged_live = {}
        merged_v3 = {}
        for cond in ("mA", "mB"):
            merged_live[cond] = DRS.merge_reach_v2_sources(
                mids_ds, g_wide[cond], glyco_by_mol=g_gly[cond], mmp_by_mol=g_mmp[cond]
            )
            merged_v3[cond] = DRS.merge_reach_v2_sources(
                mids_ds, g_unif[cond], glyco_by_mol=g_gly[cond], mmp_by_mol=g_mmp[cond]
            )

        for mid in mids_ds:
            df_m = by_mid.get(mid)
            if df_m is None or df_m.empty:
                continue
            tkeys = truth.get(mid, set())
            rows_A = df_m.to_dict(orient="records")
            rows_B = df_m[~df_m["key"].astype(str).isin(tkeys)].reset_index(drop=True).to_dict(orient="records")

            lA = merged_live["mA"].get(mid, [])
            lB = merged_live["mB"].get(mid, [])
            vA = merged_v3["mA"].get(mid, [])
            vB = merged_v3["mB"].get(mid, [])
            uA = _merge_union_lists(lA, vA)
            uB = _merge_union_lists(lB, vB)

            novA_l, XA_l, max_sp_A, prom_A = _prep_pool(mid, rows_A, lA, known_ch_map, smap)
            novB_l, XB_l, max_sp_B, prom_B = _prep_pool(mid, rows_B, lB, known_ch_map, smap)
            novA_v, XA_v, _, _ = _prep_pool(mid, rows_A, vA, known_ch_map, smap)
            novB_v, XB_v, _, _ = _prep_pool(mid, rows_B, vB, known_ch_map, smap)
            novA_u, XA_u, _, _ = _prep_pool(mid, rows_A, uA, known_ch_map, smap)
            novB_u, XB_u, _, _ = _prep_pool(mid, rows_B, uB, known_ch_map, smap)

            fold_s = st["mol_fold"].get(mid, "")
            items.append({
                "dataset": ds,
                "molecule_id": mid,
                "fold": int(fold_s) if fold_s in {"0", "1", "2", "3", "4"} else -1,
                "is_np": ds != "gnps_timstof_stress",
                "rows_A": rows_A,
                "rows_B": rows_B,
                "max_sp_A": max_sp_A,
                "max_sp_B": max_sp_B,
                "prom_A": prom_A,
                "prom_B": prom_B,
                "tkeys": tkeys,
                "pools": {
                    "live": {
                        "novA": novA_l, "novB": novB_l, "XA": XA_l, "XB": XB_l,
                        "yB": np.array([1.0 if str(g["key"]) in tkeys else 0.0 for g in novB_l], dtype=np.float64),
                    },
                    "v3": {
                        "novA": novA_v, "novB": novB_v, "XA": XA_v, "XB": XB_v,
                        "yB": np.array([1.0 if str(g["key"]) in tkeys else 0.0 for g in novB_v], dtype=np.float64),
                    },
                    "union": {
                        "novA": novA_u, "novB": novB_u, "XA": XA_u, "XB": XB_u,
                        "yB": np.array([1.0 if str(g["key"]) in tkeys else 0.0 for g in novB_u], dtype=np.float64),
                    },
                },
            })
    return items


def _policy_from_dict(d: Mapping[str, Any]) -> LIR.SpecialistAdmissionPolicy:
    return replace(
        P2.REACH_V2_POLICY,
        prob_threshold_slot1=d["prob_threshold_slot1"],
        prob_threshold_slot2=d["prob_threshold_slot1"],
        tier3_prob=d["tier3_prob"],
        tier3_margin=d["tier3_margin"],
        tier2_prob=d["tier2_prob"],
        tier2_margin=d["tier2_margin"],
    )


def fit_outer_and_inner_models(items_n: list[dict[str, Any]], pool_name: str):
    """Fit 5 outer OOF models and 20 inner OOF models on `pool_name` (exact Reach v3 seeds)."""
    # Adapt item view for P2._fit_on_folds
    view = [
        {
            "fold": it["fold"],
            "is_np": it["is_np"],
            "XB": it["pools"][pool_name]["XB"],
            "yB": it["pools"][pool_name]["yB"],
        }
        for it in items_n
    ]
    outer_models: dict[int, LIR.LocalIsomerSpecialist] = {}
    for f in FOLDS:
        spec, _ = P2._fit_on_folds(view, [x for x in FOLDS if x != f], SCHEMA, 42 + f)
        outer_models[f] = spec

    inner_models: dict[tuple[int, int], LIR.LocalIsomerSpecialist] = {}
    for f in FOLDS:
        for g in FOLDS:
            if g == f:
                continue
            tr_folds = [x for x in FOLDS if x not in (f, g)]
            spec, _ = P2._fit_on_folds(view, tr_folds, SCHEMA, 1000 + 10 * f + g)
            inner_models[(f, g)] = spec
    return outer_models, inner_models


def score_all_pools_with_models(
    items: list[dict[str, Any]],
    outer_models: Mapping[int, LIR.LocalIsomerSpecialist],
    inner_models: Mapping[tuple[int, int], LIR.LocalIsomerSpecialist] | None = None,
) -> tuple[dict[str, dict[str, list[np.ndarray]]], dict[int, dict[str, dict[str, list[np.ndarray | None]]]]]:
    """Score `live`, `v3`, and `union` pools with outer models (and optional inner models)."""
    outer_probs: dict[str, dict[str, list[np.ndarray]]] = {
        pn: {"pA": [], "pB": []} for pn in ("live", "v3", "union")
    }
    models_list = [outer_models[f] for f in FOLDS]
    for it in items:
        f = it["fold"]
        for pn in ("live", "v3", "union"):
            XA = it["pools"][pn]["XA"]
            XB = it["pools"][pn]["XB"]
            if f in FOLDS:
                m = outer_models[f]
                pA = m.predict_proba(XA) if len(XA) else np.zeros(0)
                pB = m.predict_proba(XB) if len(XB) else np.zeros(0)
            else:
                pA = np.mean([m.predict_proba(XA) for m in models_list], axis=0) if len(XA) else np.zeros(0)
                pB = np.mean([m.predict_proba(XB) for m in models_list], axis=0) if len(XB) else np.zeros(0)
            outer_probs[pn]["pA"].append(pA)
            outer_probs[pn]["pB"].append(pB)

    inner_probs: dict[int, dict[str, dict[str, list[np.ndarray | None]]]] = {}
    if inner_models is not None:
        for f in FOLDS:
            inner_probs[f] = {
                pn: {"pA": [None] * len(items), "pB": [None] * len(items)}
                for pn in ("live", "v3", "union")
            }
            for i, it in enumerate(items):
                g = it["fold"]
                if g not in FOLDS or g == f:
                    continue
                m = inner_models[(f, g)]
                for pn in ("live", "v3", "union"):
                    XA = it["pools"][pn]["XA"]
                    XB = it["pools"][pn]["XB"]
                    inner_probs[f][pn]["pA"][i] = m.predict_proba(XA) if len(XA) else np.zeros(0)
                    inner_probs[f][pn]["pB"][i] = m.predict_proba(XB) if len(XB) else np.zeros(0)
    return outer_probs, inner_probs


def resolve_tau(items: list[dict[str, Any]], train_folds: Sequence[int], qlabel: str) -> float:
    if qlabel == "never":
        return -1e18
    if qlabel == "all_unpromoted":
        return 1e18
    q = float(qlabel[1:]) / 100.0
    tf = set(train_folds)
    vals = [it["max_sp_A"] for it in items if it["fold"] in tf and not it["prom_A"]]
    return float(np.quantile(vals, q))


def apply_routed_policy(
    items: list[dict[str, Any]],
    probs_by_pool: Mapping[str, Mapping[str, Sequence[np.ndarray | None]]],
    by_fold_policy: Mapping[int, LIR.SpecialistAdmissionPolicy],
    wide_pool: str,
    tau_by_fold: Mapping[int, float],
    *,
    only_folds: set[int] | None = None,
) -> dict[str, Any]:
    out = {"mid": [], "plA": [], "plB": [], "ngA": [], "admA": [], "admB": [], "routedA": 0, "routedB": 0, "n": 0}
    for i, it in enumerate(items):
        f = it["fold"]
        if only_folds is not None and f not in only_folds:
            continue
        pol = by_fold_policy[f]
        tau = tau_by_fold[f]

        use_wA = (not it["prom_A"]) and (it["max_sp_A"] <= tau)
        use_wB = (not it["prom_B"]) and (it["max_sp_B"] <= tau)
        pA_name = wide_pool if use_wA else "live"
        pB_name = wide_pool if use_wB else "live"
        if use_wA:
            out["routedA"] += 1
        if use_wB:
            out["routedB"] += 1
        out["n"] += 1

        novA = it["pools"][pA_name]["novA"]
        novB = it["pools"][pB_name]["novB"]
        prA = probs_by_pool[pA_name]["pA"][i]
        prB = probs_by_pool[pB_name]["pB"][i]
        assert prA is not None and prB is not None

        mA = LIR.admit_specialist_candidates(it["rows_A"], novA, prA, pol, top_k=CUT)
        mB = LIR.admit_specialist_candidates(it["rows_B"], novB, prB, pol, top_k=CUT)
        out["mid"].append(it["molecule_id"])
        out["plA"].append(P2._place(mA, it["tkeys"]))
        out["plB"].append(P2._place(mB, it["tkeys"]))
        out["ngA"].append(sum(1 for r in mA if r.get("is_generated")))
        out["admA"].append(mA)
        out["admB"].append(mB)
    return out


def paired_delta(fr_cand: pd.DataFrame, fr_base: pd.DataFrame, masks: Mapping[str, np.ndarray]) -> dict[str, Any]:
    out = {}
    for s in ("np_annotated", "np_0_4", "enveda_0_4", "timsbench", "np_cho", "dev_pubchem_only", "dev_0_4"):
        m = masks[s]
        d = (fr_cand.loc[m, "net25"].to_numpy(np.float64) - fr_base.loc[m, "net25"].to_numpy(np.float64))
        dH = (fr_cand.loc[m, "H"].to_numpy(np.float64) - fr_base.loc[m, "H"].to_numpy(np.float64))
        dG = (fr_cand.loc[m, "rrB"].to_numpy(np.float64) - fr_base.loc[m, "rrB"].to_numpy(np.float64))
        out[s] = {
            "n": int(m.sum()),
            "base_net25": round(float(fr_base.loc[m, "net25"].mean()), 5),
            "cand_net25": round(float(fr_cand.loc[m, "net25"].mean()), 5),
            "delta_net25": round(float(d.mean()), 5),
            "ci95": P2._boot_ci(d),
            "delta_H": round(float(dH.mean()), 5),
            "delta_G": round(float(dG.mean()), 5),
            "better": int((d > 1e-12).sum()),
            "worse": int((d < -1e-12).sum()),
        }
    return out


def write_and_judge(st, name: str, items_by_mode, res_by_mode) -> dict[str, Any]:
    root = EVAL_DIR / "variants" / name
    for mode in MODES:
        by_ds_A: dict[str, list] = {ds: [] for ds in DC.DEV_DATASETS}
        by_ds_B: dict[str, list] = {ds: [] for ds in DC.DEV_DATASETS}
        for it, a, b in zip(items_by_mode[mode], res_by_mode[mode]["admA"], res_by_mode[mode]["admB"]):
            by_ds_A[it["dataset"]].extend(a)
            by_ds_B[it["dataset"]].extend(b)
        for ds in DC.DEV_DATASETS:
            mols_df = pq.read_table(st["base_dirs"][(ds, mode)] / "molecules.parquet").to_pandas()
            for cond, rows in (("cond_a", by_ds_A[ds]), ("cond_b", by_ds_B[ds])):
                d = root / cond / mode / ds
                d.mkdir(parents=True, exist_ok=True)
                pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), d / "molecules.parquet", compression="zstd")
                df = pd.DataFrame(rows)
                keep = [
                    c for c in (
                        "molecule_id", "key", "rank", "source", "is_generated",
                        "prior", "promoted", "smiles", "sp_plus_f", "specialist_prob", "tier_place",
                    )
                    if c in df.columns
                ]
                pq.write_table(pa.Table.from_pandas(df[keep], preserve_index=False), d / "ranked.parquet", compression="zstd")
            ba = EVAL_DIR / "base_a" / mode / ds
            ba.mkdir(parents=True, exist_ok=True)
            for fn in ("molecules.parquet", "ranked.parquet"):
                if not (ba / fn).is_file():
                    (ba / fn).write_bytes((st["base_dirs"][(ds, mode)] / fn).read_bytes())

    judges: dict[str, Any] = {}
    for mode in MODES:
        out_json = RES_DIR / f"judge_lao_{name}_{mode}_dev04.json"
        subprocess.run([
            sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "lao",
            "--base-a-dir", str(EVAL_DIR / "base_a" / mode),
            "--cond-a-dir", str(root / "cond_a" / mode),
            "--cond-b-dir", str(root / "cond_b" / mode),
            "--mode", mode, "--tier", "dev04",
            "--out-json", str(out_json), "--no-log",
        ], check=True)
        judges[f"lao_{mode}"] = json.loads(out_json.read_text(encoding="utf-8"))

    dirs_json = RES_DIR / f"judge_dirs_{name}_condA_dev04.json"
    subprocess.run([
        sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "dirs",
        "--base-noref-dir", str(EVAL_DIR / "base_a" / "noref"),
        "--noref-dir", str(root / "cond_a" / "noref"),
        "--base-twins-dir", str(EVAL_DIR / "base_a" / "twins"),
        "--twins-dir", str(root / "cond_a" / "twins"),
        "--tier", "dev04", "--out-json", str(dirs_json), "--no-log",
    ], check=True)
    judges["dirs"] = json.loads(dirs_json.read_text(encoding="utf-8"))
    return judges


def main() -> int:
    t0 = time.time()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    _log(f"Loading static inputs from {CACHE_DIR}")
    st = P2.load_static(CACHE_DIR)
    masks = st["masks"]
    fold_arr = st["molecules"]["fold"].astype(str).to_numpy()

    # Load exact Reach v3 per-fold nested policies (`live_v1_nested_t3t2`)
    v3_picks = json.loads(V3_PLACEMENT_JSON.read_text(encoding="utf-8"))["live_v1"]["picks"]
    nested_pol_by_fold = {f: _policy_from_dict(v3_picks[str(f)]["final"]) for f in FOLDS}
    nested_pol_by_fold[-1] = _policy_from_dict(v3_picks["all"]["final"])
    shipped_pol = _policy_from_dict(v3_picks["all"]["final"])
    shipped_pol_by_fold = {f: shipped_pol for f in (*FOLDS, -1)}

    items_by_mode = {m: build_multi_pool_items(st, m) for m in MODES}
    _log(f"Built multi-pool items: noref={len(items_by_mode['noref'])}, twins={len(items_by_mode['twins'])}")

    # Fit outer + inner models on `live` (exact Reach v3 baseline specialist)
    _log("Fitting outer (5) + inner (20) LocalIsomerSpecialist models on `live` pool (noref)...")
    outer_live, inner_live = fit_outer_and_inner_models(items_by_mode["noref"], "live")
    outer_probs_n, inner_probs_n = score_all_pools_with_models(items_by_mode["noref"], outer_live, inner_live)
    outer_probs_t, _ = score_all_pools_with_models(items_by_mode["twins"], outer_live, None)

    # Also fit outer + inner models on `union` to check if refitting specialist on wider pool helps
    _log("Fitting outer (5) + inner (20) LocalIsomerSpecialist models on `union` pool (noref)...")
    outer_un, inner_un = fit_outer_and_inner_models(items_by_mode["noref"], "union")
    outer_probs_un_n, inner_probs_un_n = score_all_pools_with_models(items_by_mode["noref"], outer_un, inner_un)
    outer_probs_un_t, _ = score_all_pools_with_models(items_by_mode["twins"], outer_un, None)

    # 1. Exact Reach v3 baseline (`live_v1_nested_t3t2`)
    tau_never = {f: -1e18 for f in (*FOLDS, -1)}
    base_n = apply_routed_policy(items_by_mode["noref"], outer_probs_n, nested_pol_by_fold, "v3", tau_never)
    base_t = apply_routed_policy(items_by_mode["twins"], outer_probs_t, nested_pol_by_fold, "v3", tau_never)
    fr_base_n = P2.per_molecule_frame(st, base_n, "noref")
    fr_base_t = P2.per_molecule_frame(st, base_t, "twins")
    base_s_n = P2.slice_summary(fr_base_n, masks)
    _log(
        f"Baseline Reach v3 (`live_v1_nested_t3t2`, noref): "
        f"np_annotated={base_s_n['np_annotated']['net25']:.5f}, "
        f"enveda={base_s_n['enveda_0_4']['net25']:.5f}, "
        f"np_0_4_H={base_s_n['np_0_4']['H']:.5f}"
    )

    # Stage-1 recall & fixed-quantile sweep (diagnostic table, noref, using outer OOF)
    sweep_diag: dict[str, list[dict[str, Any]]] = {}
    for wide_pool in ("v3", "union"):
        rows_diag = []
        for qlabel in TAU_QUANTILES:
            tau_val = resolve_tau(items_by_mode["noref"], FOLDS, qlabel)
            tau_map = {f: tau_val for f in (*FOLDS, -1)}
            r_n = apply_routed_policy(items_by_mode["noref"], outer_probs_n, nested_pol_by_fold, wide_pool, tau_map)
            fr_n = P2.per_molecule_frame(st, r_n, "noref")
            s_n = P2.slice_summary(fr_n, masks)
            pd_n = paired_delta(fr_n, fr_base_n, masks)
            # Stage-1 Cond B recall on np_0_4 and enveda_0_4
            hit_np = 0
            tot_np = 0
            hit_ev = 0
            tot_ev = 0
            for it in items_by_mode["noref"]:
                if it["fold"] not in FOLDS:
                    continue
                use_wB = (not it["prom_B"]) and (it["max_sp_B"] <= tau_val)
                pn = wide_pool if use_wB else "live"
                has_ans = any(str(g["key"]) in it["tkeys"] for g in it["pools"][pn]["novB"])
                if it["is_np"]:
                    tot_np += 1
                    hit_np += int(has_ans)
                if it["dataset"] == "enveda_natural_products":
                    tot_ev += 1
                    hit_ev += int(has_ans)
            rows_diag.append({
                "qlabel": qlabel,
                "tau_val": round(tau_val, 4) if abs(tau_val) < 1e10 else qlabel,
                "routed_A_frac": round(r_n["routedA"] / max(1, r_n["n"]), 4),
                "routed_B_frac": round(r_n["routedB"] / max(1, r_n["n"]), 4),
                "stage1_recall_np04": round(hit_np / max(1, tot_np), 4),
                "stage1_recall_enveda": round(hit_ev / max(1, tot_ev), 4),
                "np_annotated_net25": round(s_n["np_annotated"]["net25"], 5),
                "np_annotated_delta": pd_n["np_annotated"]["delta_net25"],
                "np_annotated_ci95": pd_n["np_annotated"]["ci95"],
                "enveda_delta": pd_n["enveda_0_4"]["delta_net25"],
                "np_0_4_H": round(s_n["np_0_4"]["H"], 5),
                "dev_pubchem_H": round(s_n["dev_pubchem_only"]["H"], 5),
                "H_top1": round(s_n["dev_0_4"]["H_top1"], 5),
            })
        sweep_diag[wide_pool] = rows_diag
        _log(f"Fixed-quantile sweep ({wide_pool}, live specialist, nested Reach v3 policy):")
        for rd in rows_diag:
            _log(
                f"  {rd['qlabel']:14s} (rA={rd['routed_A_frac']:.2f}, rB={rd['routed_B_frac']:.2f}) "
                f"S1_np={rd['stage1_recall_np04']:.4f} S1_ev={rd['stage1_recall_enveda']:.4f} | "
                f"dNP_ann={rd['np_annotated_delta']:+.5f} {rd['np_annotated_ci95']} | "
                f"dEv={rd['enveda_delta']:+.5f} | H_np={rd['np_0_4_H']:+.5f}"
            )

    # 2. Strict 5-fold nested OOF selection of `tau_weak`
    # For each held-out fold f, choose qlabel on the 4 other folds using inner-OOF probabilities!
    variants_summary: dict[str, Any] = {}
    for var_name, wide_pool, use_refit in (
        ("route_v3_live_spec", "v3", False),
        ("route_union_live_spec", "union", False),
        ("route_union_refit_spec", "union", True),
    ):
        op_n = outer_probs_un_n if use_refit else outer_probs_n
        ip_n = inner_probs_un_n if use_refit else inner_probs_n
        op_t = outer_probs_un_t if use_refit else outer_probs_t

        picks: dict[str, Any] = {}
        tau_by_fold: dict[int, float] = {}
        for f in FOLDS:
            tr_folds = [x for x in FOLDS if x != f]
            sel_mask = np.isin(fold_arr, [str(x) for x in tr_folds])
            # Baseline on inner folds (qlabel = "never")
            r_ref = apply_routed_policy(
                items_by_mode["noref"], ip_n[f], nested_pol_by_fold, wide_pool,
                {x: -1e18 for x in tr_folds}, only_folds=set(tr_folds),
            )
            fr_ref = P2.per_molecule_frame(st, r_ref, "noref")
            s_ref = P2.slice_summary(fr_ref, masks, sel_mask)
            best_q = "never"
            best_tau = -1e18
            best_val = s_ref["np_annotated"]["net25"]
            for qlabel in TAU_QUANTILES:
                if qlabel == "never":
                    continue
                tval = resolve_tau(items_by_mode["noref"], tr_folds, qlabel)
                r_c = apply_routed_policy(
                    items_by_mode["noref"], ip_n[f], nested_pol_by_fold, wide_pool,
                    {x: tval for x in tr_folds}, only_folds=set(tr_folds),
                )
                fr_c = P2.per_molecule_frame(st, r_c, "noref")
                s_c = P2.slice_summary(fr_c, masks, sel_mask)
                if not P2._feasible(s_c, s_ref):
                    continue
                v = s_c["np_annotated"]["net25"]
                if v > best_val + 1e-12:
                    best_q, best_tau, best_val = qlabel, tval, v
            picks[str(f)] = {
                "qlabel": best_q,
                "tau": round(best_tau, 4) if abs(best_tau) < 1e10 else best_q,
                "inner_np_annotated_net25": round(best_val, 5),
                "inner_ref_np_annotated_net25": round(s_ref["np_annotated"]["net25"], 5),
            }
            tau_by_fold[f] = best_tau
        # Fold -1 uses all-fold pick
        all_sel = np.isin(fold_arr, [str(x) for x in FOLDS])
        s_ref_all = P2.slice_summary(fr_base_n, masks, all_sel)
        best_q_all, best_tau_all, best_val_all = "never", -1e18, s_ref_all["np_annotated"]["net25"]
        for qlabel in TAU_QUANTILES:
            if qlabel == "never":
                continue
            tval = resolve_tau(items_by_mode["noref"], FOLDS, qlabel)
            r_c = apply_routed_policy(items_by_mode["noref"], op_n, nested_pol_by_fold, wide_pool, {x: tval for x in (*FOLDS, -1)})
            fr_c = P2.per_molecule_frame(st, r_c, "noref")
            s_c = P2.slice_summary(fr_c, masks, all_sel)
            if not P2._feasible(s_c, s_ref_all):
                continue
            v = s_c["np_annotated"]["net25"]
            if v > best_val_all + 1e-12:
                best_q_all, best_tau_all, best_val_all = qlabel, tval, v
        picks["all"] = {"qlabel": best_q_all, "tau": round(best_tau_all, 4) if abs(best_tau_all) < 1e10 else best_q_all}
        tau_by_fold[-1] = best_tau_all

        # Evaluate nested OOF on both noref and twins
        res_n = apply_routed_policy(items_by_mode["noref"], op_n, nested_pol_by_fold, wide_pool, tau_by_fold)
        res_t = apply_routed_policy(items_by_mode["twins"], op_t, nested_pol_by_fold, wide_pool, tau_by_fold)
        fr_n = P2.per_molecule_frame(st, res_n, "noref")
        fr_t = P2.per_molecule_frame(st, res_t, "twins")
        pd_n = paired_delta(fr_n, fr_base_n, masks)
        pd_t = paired_delta(fr_t, fr_base_t, masks)
        judges = write_and_judge(st, var_name, items_by_mode, {"noref": res_n, "twins": res_t})

        variants_summary[var_name] = {
            "wide_pool": wide_pool,
            "refit_specialist": use_refit,
            "picks": picks,
            "paired_vs_reach_v3_noref": pd_n,
            "paired_vs_reach_v3_twins": pd_t,
            "judge_lao_noref_verdict": judges["lao_noref"]["verdict"],
            "judge_lao_twins_verdict": judges["lao_twins"]["verdict"],
            "judge_dirs_verdict": judges["dirs"]["verdict"],
            "judge_dirs_np04_noref": judges["dirs"].get("slices", {}).get("np_0_4", {}).get("noref"),
        }
        _log(
            f"Nested OOF [{var_name}]: picks={[picks[str(f)]['qlabel'] for f in FOLDS]} | "
            f"noref dNP_ann={pd_n['np_annotated']['delta_net25']:+.5f} {pd_n['np_annotated']['ci95']} | "
            f"dEv={pd_n['enveda_0_4']['delta_net25']:+.5f} | "
            f"lao={judges['lao_noref']['verdict']}/{judges['lao_twins']['verdict']} dirs={judges['dirs']['verdict']}"
        )

    # Also evaluate best fixed median (`q50`) under shipped Reach v3 policy (diagnostic info only)
    tau_med = resolve_tau(items_by_mode["noref"], FOLDS, "q50")
    base_ship_n = apply_routed_policy(items_by_mode["noref"], outer_probs_n, shipped_pol_by_fold, "v3", tau_never)
    fr_base_ship_n = P2.per_molecule_frame(st, base_ship_n, "noref")
    ship_diag = {}
    for wp in ("v3", "union"):
        r_med = apply_routed_policy(items_by_mode["noref"], outer_probs_n, shipped_pol_by_fold, wp, {f: tau_med for f in (*FOLDS, -1)})
        fr_med = P2.per_molecule_frame(st, r_med, "noref")
        ship_diag[f"{wp}_q50_shipped_pol"] = paired_delta(fr_med, fr_base_ship_n, masks)

    report = {
        "script": "pipeline/results/track2_weak_stage1_formula3/run_part_c1_routing.py",
        "baseline": "live_v1_nested_t3t2",
        "baseline_summary_noref": base_s_n,
        "fixed_quantile_sweep_noref": sweep_diag,
        "nested_oof_variants": variants_summary,
        "shipped_policy_q50_diagnostic_noref": ship_diag,
        "seconds": round(time.time() - t0, 1),
    }
    out_p = RES_DIR / "part_c1_routing_report.json"
    DC._atomic_write_json(out_p, report)
    _log(f"Wrote {out_p} in {report['seconds']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
