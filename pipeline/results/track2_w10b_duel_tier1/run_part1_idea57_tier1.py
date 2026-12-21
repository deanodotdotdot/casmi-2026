"""W10-B Part 1 — Idea #57: Uncapped Multi-Parent + #36 Shift Zero-Harm Tier-1 Place-1 Promotion.

0-CU CPU kill-test on dev04 folds 0-4; zero CASMI reads; writes only to this worktree's build/
and pipeline/results/track2_w10b_duel_tier1/.

Applies #51a e180-parent exclusion consistently to BOTH baseline (reach_v3_p12_hygiene) and
all variants, and also reports continuity deltas against standard reach_v3_p12.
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
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import reference as REF
from pipeline.paths import INPUTS, OUT
from pipeline.results.track2_reach_v3_placement import run_phase2_eval as P2
from pipeline.results.track2_w8a_shift_slot import run_part1_slot_and_tier1 as P1
from pipeline.results.track2_w8a_shift_slot import run_part2_double_diff_shift as P36
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "track2_w10b_duel_tier1"
SIM_CACHE_PATH = WORK_DIR / "glacier_v2_duel_sim_cache.parquet"
CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
MODES: tuple[str, ...] = ("noref", "twins")
FOLDS: tuple[int, ...] = (0, 1, 2, 3, 4)
CUT = 25
SLICES = ("np_annotated", "np_0_4", "enveda_0_4", "timsbench", "np_cho", "dev_pubchem_only", "dev_0_4")

TAU_T1_GRID: tuple[float, ...] = (0.96, 0.97, 0.98)
MARGIN_T1_GRID: tuple[float, ...] = (2.5, 3.0)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _has_promoted_known(krows: Sequence[Mapping[str, Any]]) -> bool:
    return any(bool(r.get("promoted", False)) for r in krows)


def _is_multi_parent(g: Mapping[str, Any]) -> bool:
    n_routes = int(g.get("n_routes", 0) or 0)
    n_src = len(g.get("sources") or ())
    parents = g.get("parent_keys") or g.get("parents") or ()
    return n_routes >= 2 or n_src >= 2 or len(parents) >= 2


def load_e35_sims() -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """Load e35 (pos/neg) normalized spectra from our unified CPU sim cache."""
    if not SIM_CACHE_PATH.is_file():
        raise FileNotFoundError(f"Missing sim cache: {SIM_CACHE_PATH}; run build_duel_sim_cache.py first")
    df = pq.read_table(SIM_CACHE_PATH, filters=[("energy_ev", "==", 35)]).to_pandas()
    sims: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for r in df.itertuples(index=False):
        m = np.asarray(r.mz, dtype=np.float64)
        w = np.sqrt(np.maximum(np.asarray(r.intensity, dtype=np.float64), 0.0))
        nrm = float(np.linalg.norm(w))
        if nrm > 0.0:
            w = w / nrm
        sims[(str(r.molecule_key), str(r.polarity))] = (m, w)
    _log(f"Loaded {len(sims):,} e35 simulations from {SIM_CACHE_PATH}")
    return sims


def attach_dd_composite_to_items(items_by: Mapping[str, list[dict[str, Any]]]) -> None:
    """Copy `dd_composite` column from XA/XB onto each candidate dict g['dd_composite']."""
    dd_idx = LIR.FEATURES_BY_SCHEMA[P36.SHIFT_SCHEMA_NAME].index("dd_composite")
    for mode in MODES:
        for it in items_by[mode]:
            for novs, X in ((it["novA"], it["XA"]), (it["novB"], it["XB"])):
                for i, g in enumerate(novs):
                    g["dd_composite"] = float(X[i, dd_idx])


def admit_with_tier1(
    krows: Sequence[Mapping[str, Any]],
    novs: Sequence[Mapping[str, Any]],
    probs: np.ndarray,
    base_policy: LIR.SpecialistAdmissionPolicy,
    *,
    tau_t1: float | None,
    margin_t1: float | None,
    require_dd: bool,
    top_k: int = CUT,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Run base_policy admission, then optionally promote qualifying top-1 generated candidate to Place 1.

    Returns (ranked_list, trigger_info_or_None).
    Tier-1 promotion triggers ONLY when:
      - tau_t1 is not None and margin_t1 is not None
      - !promoted (no library-promoted known in krows)
      - top-1 specialist candidate g has:
          * prob >= tau_t1
          * sp_plus_f - max_known_sp >= margin_t1
          * multi_parent == True
          * (not require_dd) or (dd_composite > 0.0)
      - krows[0] has finite known_pure_sp_plus_f and g['sp_plus_f'] > known_sp[0] + margin_t1
    """
    merged = LIR.admit_specialist_candidates(krows, novs, probs, base_policy, top_k=top_k)
    if tau_t1 is None or margin_t1 is None or not krows or len(novs) == 0:
        return merged, None
    if _has_promoted_known(krows):
        return merged, None

    ksp = [LIR.known_pure_sp_plus_f(r) for r in krows]
    fin = [x for x in ksp if math.isfinite(x)]
    if not fin or not math.isfinite(ksp[0]):
        return merged, None
    mksp = max(fin)

    best_i = int(np.argmax(probs))
    g = novs[best_i]
    pr = float(probs[best_i])
    g_sp = float(g.get("sp_plus_f", np.nan))
    if not math.isfinite(g_sp):
        return merged, None
    sp_diff = g_sp - mksp
    mp = _is_multi_parent(g)
    dd_val = float(g.get("dd_composite", 0.0) or 0.0)
    if not (pr >= float(tau_t1) and sp_diff >= float(margin_t1) and mp and (not require_dd or dd_val > 0.0)):
        return merged, None
    if not (g_sp > ksp[0] + float(margin_t1)):
        return merged, None

    gk = str(g["key"])
    # Find this candidate in merged (it must be admitted since prob >= 0.96 >> 0.12 and sp_diff >= 2.5 >> -3.0)
    idx_in_merged = next((i for i, r in enumerate(merged) if str(r["key"]) == gk and r.get("is_generated")), None)
    if idx_in_merged is None:
        return merged, None

    # Move gk to Place 1 (index 0), keeping kmax <= 2 and preserving relative order of all other rows
    new_merged = [dict(merged[idx_in_merged])] + [dict(r) for i, r in enumerate(merged) if i != idx_in_merged]
    new_merged[0]["tier_place"] = 1
    for rnk, item in enumerate(new_merged[:top_k], 1):
        item["rank"] = rnk
    trig = {
        "key": gk,
        "prob": round(pr, 4),
        "sp_diff": round(sp_diff, 3),
        "max_known_sp": round(mksp, 3),
        "dd_composite": round(dd_val, 4),
        "prev_rank": idx_in_merged + 1,
    }
    return new_merged[:top_k], trig


def apply_tier1_policy(
    items: Sequence[Mapping[str, Any]],
    pA: Sequence[np.ndarray],
    pB: Sequence[np.ndarray],
    *,
    tau_t1: float | None,
    margin_t1: float | None,
    require_dd: bool,
    base_policy: LIR.SpecialistAdmissionPolicy = P1.REACH_V3_P12,
) -> tuple[dict[str, Any], dict[str, Any]]:
    out = {"mid": [], "plA": [], "plB": [], "ngA": [], "admA": [], "admB": []}
    trigs_A: list[dict[str, Any]] = []
    trigs_B: list[dict[str, Any]] = []
    for it, a, b in zip(items, pA, pB):
        mA, tA = admit_with_tier1(it["rows_A"], it["novA"], a, base_policy, tau_t1=tau_t1, margin_t1=margin_t1, require_dd=require_dd)
        mB, tB = admit_with_tier1(it["rows_B"], it["novB"], b, base_policy, tau_t1=tau_t1, margin_t1=margin_t1, require_dd=require_dd)
        if tA is not None:
            k1_truth = bool(it["rows_A"] and str(it["rows_A"][0]["key"]) in it["tkeys"])
            g_truth = tA["key"] in it["tkeys"]
            tA.update({"dataset": it["dataset"], "molecule_id": it["molecule_id"], "fold": it["fold"],
                       "known_top1_is_truth": k1_truth, "gen_is_truth": g_truth})
            trigs_A.append(tA)
        if tB is not None:
            g_truth = tB["key"] in it["tkeys"]
            tB.update({"dataset": it["dataset"], "molecule_id": it["molecule_id"], "fold": it["fold"],
                       "gen_is_truth": g_truth})
            trigs_B.append(tB)
        out["mid"].append(it["molecule_id"])
        out["plA"].append(P2._place(mA, it["tkeys"]))
        out["plB"].append(P2._place(mB, it["tkeys"]))
        out["ngA"].append(sum(1 for r in mA if r.get("is_generated")))
        out["admA"].append(mA)
        out["admB"].append(mB)
    diag = {
        "n_triggers_A": len(trigs_A),
        "n_harm_top1_A": sum(1 for t in trigs_A if t["known_top1_is_truth"] and not t["gen_is_truth"]),
        "n_triggers_B": len(trigs_B),
        "n_hits_B": sum(1 for t in trigs_B if t["gen_is_truth"]),
        "triggers_A": trigs_A,
        "triggers_B": trigs_B,
    }
    return out, diag


def run_nested_tier1(
    st: Mapping[str, Any],
    items_by: Mapping[str, list[dict[str, Any]]],
    probs_by: Mapping[str, tuple[list[np.ndarray], list[np.ndarray]]],
    inner_by: Mapping[str, Mapping[int, dict[str, Any]]],
    *,
    require_dd: bool,
    tag: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Strict 5-fold nested OOF selection of (tau_t1, margin_t1) with INNER-FOLD HARD VETO
    whenever n_triggers_A > 0 in noref OR twins."""
    masks = st["masks"]
    fold_arr = st["molecules"]["fold"].astype(str).to_numpy()

    cfgs: list[tuple[float | None, float | None]] = [(None, None)]
    for tau in sorted(TAU_T1_GRID, reverse=True):
        for m in sorted(MARGIN_T1_GRID, reverse=True):
            cfgs.append((tau, m))

    picks: dict[str, dict[str, Any]] = {}
    grid_diag_all: list[dict[str, Any]] = []

    for f in [*map(str, FOLDS), "all"]:
        sel = (
            np.isin(fold_arr, [str(x) for x in FOLDS if str(x) != f])
            if f != "all"
            else np.isin(fold_arr, [str(x) for x in FOLDS])
        )
        sel_mids = set(st["molecules"].loc[sel, "molecule_id"].astype(str).tolist())

        it_n, pA_n, pB_n = P2.selection_inputs(f, items_by["noref"], probs_by["noref"][0], probs_by["noref"][1], inner_by["noref"])
        it_t, pA_t, pB_t = P2.selection_inputs(f, items_by["twins"], probs_by["twins"][0], probs_by["twins"][1], inner_by["twins"])

        best_cfg: tuple[float | None, float | None] = (None, None)
        best_val = -1e9
        for tau, marg in cfgs:
            res_n, diag_n = apply_tier1_policy(it_n, pA_n, pB_n, tau_t1=tau, margin_t1=marg, require_dd=require_dd)
            res_t, diag_t = apply_tier1_policy(it_t, pA_t, pB_t, tau_t1=tau, margin_t1=marg, require_dd=require_dd)
            # Count triggers_A strictly on the selection folds!
            n_trigA_n = sum(1 for t in diag_n["triggers_A"] if str(t["molecule_id"]) in sel_mids)
            n_trigA_t = sum(1 for t in diag_t["triggers_A"] if str(t["molecule_id"]) in sel_mids)
            n_trigB_n = sum(1 for t in diag_n["triggers_B"] if str(t["molecule_id"]) in sel_mids)
            n_hitsB_n = sum(1 for t in diag_n["triggers_B"] if str(t["molecule_id"]) in sel_mids and t["gen_is_truth"])

            fr_n = P2.per_molecule_frame(st, res_n, "noref")
            s_n = P2.slice_summary(fr_n, masks, sel)
            vetoed = (n_trigA_n > 0) or (n_trigA_t > 0) or (s_n["dev_0_4"]["H_top1"] < 0.0)
            if f == "all":
                grid_diag_all.append({
                    "tau_t1": tau,
                    "margin_t1": marg,
                    "vetoed": vetoed,
                    "n_triggers_A_noref": n_trigA_n,
                    "n_triggers_A_twins": n_trigA_t,
                    "n_triggers_B_noref": n_trigB_n,
                    "n_hits_B_noref": n_hitsB_n,
                    "np_annotated_net25": round(s_n["np_annotated"]["net25"], 6),
                    "enveda_0_4_net25": round(s_n["enveda_0_4"]["net25"], 6),
                    "dev_0_4_H_top1": round(s_n["dev_0_4"]["H_top1"], 6),
                })
            if not vetoed and s_n["np_annotated"]["net25"] > best_val + 1e-12:
                best_val = s_n["np_annotated"]["net25"]
                best_cfg = (tau, marg)

        picks[f] = {"tau_t1": best_cfg[0], "margin_t1": best_cfg[1], "sel_np_net25": round(best_val, 6)}
        _log(f"  [{tag}] fold={f} pick: tau={best_cfg[0]} margin={best_cfg[1]} (sel np_ann net25={best_val:.6f})")

    # Compose held-out outer-fold predictions
    res_by_mode: dict[str, dict[str, Any]] = {}
    outer_trig_by_mode: dict[str, Any] = {}
    for mode in MODES:
        it_m = items_by[mode]
        pA_m, pB_m = probs_by[mode]
        out = {"mid": [], "plA": [], "plB": [], "ngA": [], "admA": [], "admB": []}
        trigs_A: list[dict[str, Any]] = []
        trigs_B: list[dict[str, Any]] = []
        for row_it, a, b in zip(it_m, pA_m, pB_m):
            pk = picks[str(row_it["fold"])] if row_it["fold"] in FOLDS else picks["all"]
            r, dg = apply_tier1_policy(
                [row_it], [a], [b],
                tau_t1=pk["tau_t1"], margin_t1=pk["margin_t1"], require_dd=require_dd,
            )
            for k in out:
                out[k].extend(r[k])
            trigs_A.extend(dg["triggers_A"])
            trigs_B.extend(dg["triggers_B"])
        res_by_mode[mode] = out
        outer_trig_by_mode[mode] = {
            "n_triggers_A": len(trigs_A),
            "n_harm_top1_A": sum(1 for t in trigs_A if t["known_top1_is_truth"] and not t["gen_is_truth"]),
            "n_triggers_B": len(trigs_B),
            "n_hits_B": sum(1 for t in trigs_B if t["gen_is_truth"]),
            "triggers_A": trigs_A,
            "triggers_B": trigs_B,
        }

    return res_by_mode, {"picks": picks, "grid_all": grid_diag_all, "outer_triggers": outer_trig_by_mode}


def write_variant_dirs(st: Mapping[str, Any], name: str, mode: str, items, res) -> Path:
    root = WORK_DIR / "part1_variants" / name
    by_ds_A: dict[str, list] = {ds: [] for ds in DC.DEV_DATASETS}
    by_ds_B: dict[str, list] = {ds: [] for ds in DC.DEV_DATASETS}
    for it, a, b in zip(items, res["admA"], res["admB"]):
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
                    "molecule_id", "key", "rank", "source", "is_generated", "prior",
                    "promoted", "smiles", "sp_plus_f", "specialist_prob", "tier_place",
                ) if c in df.columns
            ]
            pq.write_table(pa.Table.from_pandas(df[keep], preserve_index=False), d / "ranked.parquet", compression="zstd")
        ba = WORK_DIR / "base_a" / mode / ds
        ba.mkdir(parents=True, exist_ok=True)
        for fn in ("molecules.parquet", "ranked.parquet"):
            if not (ba / fn).is_file():
                (ba / fn).write_bytes((st["base_dirs"][(ds, mode)] / fn).read_bytes())
    return root


def run_judge_lao(name: str, root: Path, mode: str) -> dict[str, Any]:
    out_json = RES_DIR / f"judge_lao_{name}_{mode}_dev04.json"
    subprocess.run(
        [
            sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "lao",
            "--base-a-dir", str(WORK_DIR / "base_a" / mode),
            "--cond-a-dir", str(root / "cond_a" / mode),
            "--cond-b-dir", str(root / "cond_b" / mode),
            "--mode", mode, "--tier", "dev04",
            "--out-json", str(out_json), "--no-log",
        ],
        check=True,
    )
    return json.loads(out_json.read_text(encoding="utf-8"))


def run_judge_dirs(name: str, cand_root: Path, base_noref: Path, base_twins: Path, suffix: str = "condA") -> dict[str, Any]:
    out_json = RES_DIR / f"judge_dirs_{name}_{suffix}_dev04.json"
    subprocess.run(
        [
            sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "dirs",
            "--base-noref-dir", str(base_noref),
            "--noref-dir", str(cand_root / "cond_a" / "noref"),
            "--base-twins-dir", str(base_twins),
            "--twins-dir", str(cand_root / "cond_a" / "twins"),
            "--tier", "dev04", "--out-json", str(out_json), "--no-log",
        ],
        check=True,
    )
    return json.loads(out_json.read_text(encoding="utf-8"))


def main() -> int:
    t0 = time.time()
    P36._register_shift_schema()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    e180 = R51A._load_e180()
    st = P2.load_static(CACHE_DIR)
    masks = st["masks"]

    # Build raw (reach_v3_p12) and #51a-filtered (reach_v3_p12_hygiene) items
    items_raw_v1: dict[str, list[dict[str, Any]]] = {}
    items_hyg_v1: dict[str, list[dict[str, Any]]] = {}
    probs_raw_v1: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    probs_hyg_v1: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    oof_diag: dict[str, Any] = {}

    for mode in MODES:
        raw_it = P2.build_items(st, "live", mode, LIR.FEATURE_SCHEMA_V1)
        hyg_it = R51A._filter_items_e180(raw_it, e180)
        items_raw_v1[mode] = raw_it
        items_hyg_v1[mode] = hyg_it

        pA_r, pB_r, d_r = P2.run_oof(raw_it, LIR.FEATURE_SCHEMA_V1)
        pA_h, pB_h, d_h = P2.run_oof(hyg_it, LIR.FEATURE_SCHEMA_V1)
        probs_raw_v1[mode] = (pA_r, pB_r)
        probs_hyg_v1[mode] = (pA_h, pB_h)
        oof_diag[f"raw_v1_{mode}"] = d_r
        oof_diag[f"hyg_v1_{mode}"] = d_h
        _log(f"OOF v1/{mode}: raw AP={d_r['mean_np_ap']}, hyg AP={d_h['mean_np_ap']}")

    # Compute #36 double-differential shift features on hygiene items
    ref = REF.Reference()
    q_specs, hide_by_ds_mode = P36.load_query_spectra_and_hides(ref)
    sims_e35 = load_e35_sims()

    all_pkeys: set[str] = set()
    all_csmis: set[str] = set()
    for mode in MODES:
        for it in items_hyg_v1[mode]:
            for novs in (it["novA"], it["novB"]):
                for g in novs:
                    pk = g.get("best_parent_key")
                    if pk:
                        all_pkeys.add(str(pk))
                    smi = g.get("smiles")
                    if smi:
                        all_csmis.add(str(smi))
    tbl = pq.read_table(
        INPUTS / "clean" / "combined.parquet",
        columns=["molecule_key", "normalized_smiles"],
        filters=[("molecule_key", "in", sorted(all_pkeys))],
    )
    parent_smiles: dict[str, str] = {}
    for mk, smi in zip(tbl["molecule_key"].to_pylist(), tbl["normalized_smiles"].to_pylist()):
        if mk and smi and str(mk) not in parent_smiles:
            parent_smiles[str(mk)] = str(smi)
    mass_map = P36._exact_mass_map(sorted(set(parent_smiles.values()) | all_csmis))

    items_hyg_sh, regio_diag = P36.attach_shift_features(
        items_hyg_v1, ref, q_specs, hide_by_ds_mode, parent_smiles, sims_e35, mass_map
    )
    attach_dd_composite_to_items(items_hyg_sh)
    # Also copy dd_composite onto items_hyg_v1 so v1+dd_gate can read it!
    for mode in MODES:
        for it_v1, it_sh in zip(items_hyg_v1[mode], items_hyg_sh[mode]):
            for nov1, novs in ((it_v1["novA"], it_sh["novA"]), (it_v1["novB"], it_sh["novB"])):
                for g1, gs in zip(nov1, novs):
                    g1["dd_composite"] = float(gs.get("dd_composite", 0.0))

    # 5-fold OOF for v1_shift on hygiene items
    probs_hyg_sh: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for mode in MODES:
        pA_s, pB_s, d_s = P2.run_oof(items_hyg_sh[mode], P36.SHIFT_SCHEMA_NAME)
        probs_hyg_sh[mode] = (pA_s, pB_s)
        oof_diag[f"hyg_v1_shift_{mode}"] = d_s
        _log(f"OOF hyg/v1_shift/{mode}: AUROC={d_s['mean_np_auroc']} AP={d_s['mean_np_ap']} mono_ok={d_s['all_monotone_logit_weights_ge_0']}")

    # Inner OOF (leak-free!) for BOTH noref and twins on hyg_v1 and hyg_v1_shift
    _log("Running leak-free inner OOF for hyg_v1 and hyg_v1_shift (noref & twins)...")
    inner_hyg_v1 = {m: P2.run_inner_oof(items_hyg_v1[m], LIR.FEATURE_SCHEMA_V1) for m in MODES}
    inner_hyg_sh = {m: P2.run_inner_oof(items_hyg_sh[m], P36.SHIFT_SCHEMA_NAME) for m in MODES}
    for m in MODES:
        P2.assert_no_selection_leak(inner_hyg_v1[m])
        P2.assert_no_selection_leak(inner_hyg_sh[m])
    _log("assert_no_selection_leak passed on all inner OOF dicts")

    frames: dict[str, dict[str, pd.DataFrame]] = {}
    results: dict[str, dict[str, Any]] = {}

    def _reg(name: str, mode: str, res: dict[str, Any]) -> None:
        frames.setdefault(name, {})[mode] = P2.per_molecule_frame(st, res, mode)
        results.setdefault(name, {})[mode] = res

    # Baselines + #36 ablation
    for mode in MODES:
        _reg("reach_v3_p12", mode, P2.apply_policy(items_raw_v1[mode], probs_raw_v1[mode][0], probs_raw_v1[mode][1], P1.REACH_V3_P12))
        _reg("reach_v3_p12_hygiene", mode, P2.apply_policy(items_hyg_v1[mode], probs_hyg_v1[mode][0], probs_hyg_v1[mode][1], P1.REACH_V3_P12))
        _reg("hyg_v1_shift_no_t1", mode, P2.apply_policy(items_hyg_sh[mode], probs_hyg_sh[mode][0], probs_hyg_sh[mode][1], P1.REACH_V3_P12))

    # Nested Tier-1 sweeps (strict inner-fold hard veto on n_triggers_A > 0 in noref OR twins)
    nested_diag: dict[str, Any] = {}
    for tag, it_by, pr_by, in_by, req_dd in (
        ("idea57_t1_v1", items_hyg_v1, probs_hyg_v1, inner_hyg_v1, False),
        ("idea57_t1_dd_v1", items_hyg_v1, probs_hyg_v1, inner_hyg_v1, True),
        ("idea57_t1_v1_shift", items_hyg_sh, probs_hyg_sh, inner_hyg_sh, False),
        ("idea57_t1_dd_v1_shift", items_hyg_sh, probs_hyg_sh, inner_hyg_sh, True),
    ):
        res_m, dg = run_nested_tier1(st, it_by, pr_by, in_by, require_dd=req_dd, tag=tag)
        nested_diag[tag] = dg
        for mode in MODES:
            _reg(tag, mode, res_m[mode])

    # Also check #51a sensitivity: raw (unfiltered) uncapped multi-parent Tier-1 (prob>=0.96, margin>=2.5)
    sens_51a: dict[str, Any] = {}
    for label, it_by, pr_by in (("raw_p12", items_raw_v1, probs_raw_v1), ("hyg_p12", items_hyg_v1, probs_hyg_v1)):
        sens_51a[label] = {}
        for mode in MODES:
            _, dg = apply_tier1_policy(it_by[mode], pr_by[mode][0], pr_by[mode][1], tau_t1=0.96, margin_t1=2.5, require_dd=False)
            sens_51a[label][mode] = {
                "n_triggers_A": dg["n_triggers_A"],
                "n_harm_top1_A": dg["n_harm_top1_A"],
                "n_triggers_B": dg["n_triggers_B"],
                "n_hits_B": dg["n_hits_B"],
            }
    _log(f"#51a sensitivity (tau=0.96, m=2.5): {sens_51a}")

    # Paired bootstrap tables against BOTH reach_v3_p12_hygiene and reach_v3_p12
    paired: dict[str, Any] = {}
    for cand in ("hyg_v1_shift_no_t1", "idea57_t1_v1", "idea57_t1_dd_v1", "idea57_t1_v1_shift", "idea57_t1_dd_v1_shift"):
        for ref_name in ("reach_v3_p12_hygiene", "reach_v3_p12"):
            paired[f"{cand}__vs__{ref_name}"] = {
                mode: P2.paired_table(frames[cand][mode], frames[ref_name][mode], masks)
                for mode in MODES
            }
        d_h = paired[f"{cand}__vs__reach_v3_p12_hygiene"]["noref"]["np_annotated"]
        d_ev = paired[f"{cand}__vs__reach_v3_p12_hygiene"]["noref"]["enveda_0_4"]
        _log(
            f"[SUMMARY {cand:22s} vs hyg noref] np_ann ΔNet25={d_h['delta_net25']:+.4f} {d_h['delta_net25_ci95']} "
            f"(+{d_h['n_better']}/-{d_h['n_worse']}) | ev Δ={d_ev['delta_net25']:+.4f}"
        )

    # Write ranked dirs and run official judge.py lao & dirs
    hyg_root = None
    for mode in MODES:
        hyg_root = write_variant_dirs(st, "reach_v3_p12_hygiene", mode, items_hyg_v1[mode], results["reach_v3_p12_hygiene"][mode])

    judge_out: dict[str, Any] = {}
    for name, it_by in (
        ("idea57_t1_v1", items_hyg_v1),
        ("idea57_t1_dd_v1", items_hyg_v1),
        ("idea57_t1_v1_shift", items_hyg_sh),
        ("idea57_t1_dd_v1_shift", items_hyg_sh),
    ):
        judge_out[name] = {}
        root_v = None
        for mode in MODES:
            root_v = write_variant_dirs(st, name, mode, it_by[mode], results[name][mode])
            rec = run_judge_lao(name, root_v, mode)
            judge_out[name][f"lao_{mode}"] = {
                "verdict": rec["verdict"],
                "slices": {s: rec["slices"][s] for s in SLICES if s in rec["slices"]},
            }
        rec_d_hyg = run_judge_dirs(name, root_v, hyg_root / "cond_a" / "noref", hyg_root / "cond_a" / "twins", suffix="condA_vs_hyg")
        rec_d_t1a = run_judge_dirs(name, root_v, WORK_DIR / "base_a" / "noref", WORK_DIR / "base_a" / "twins", suffix="condA_vs_t1a")
        judge_out[name]["dirs_vs_hyg"] = {"verdict": rec_d_hyg.get("verdict"), "reasons": rec_d_hyg.get("reasons")}
        judge_out[name]["dirs_vs_t1a"] = {"verdict": rec_d_t1a.get("verdict"), "reasons": rec_d_t1a.get("reasons")}
        _log(
            f"[JUDGE {name}] lao_noref={judge_out[name]['lao_noref']['verdict']} "
            f"lao_twins={judge_out[name]['lao_twins']['verdict']} "
            f"dirs_vs_hyg={judge_out[name]['dirs_vs_hyg']['verdict']}"
        )

    # Save cached dd_composite values by (mode, cond, molecule_id, key) for Part 2 (#56)!
    dd_rows = []
    for mode in MODES:
        for it in items_hyg_sh[mode]:
            mid = str(it["molecule_id"])
            for cond, novs in (("A", it["novA"]), ("B", it["novB"])):
                for g in novs:
                    v = float(g.get("dd_composite", 0.0))
                    if v != 0.0:
                        dd_rows.append({"mode": mode, "cond": cond, "molecule_id": mid, "key": str(g["key"]), "dd_composite": v})
    DC._atomic_write_parquet(WORK_DIR / "dd_composite_cache.parquet", pd.DataFrame(dd_rows))

    report = {
        "schema_version": "w10b_part1_idea57/v1",
        "elapsed_seconds": round(time.time() - t0, 1),
        "oof_diag": oof_diag,
        "regio_diag": regio_diag,
        "sensitivity_51a": sens_51a,
        "nested_diag": nested_diag,
        "variants": {
            name: {mode: P2.slice_summary(frames[name][mode], masks) for mode in MODES}
            for name in frames
        },
        "paired": paired,
        "judge": judge_out,
    }
    out_p = RES_DIR / "part1_idea57_report.json"
    DC._atomic_write_json(out_p, report)
    _log(f"Saved {out_p} in {report['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
