"""Wave 8-A Part 1: Official reach_v3_p12 judge record, Idea #37 decoupled slot1/slot2 nested OOF,
and Dead-Known Tier-1 (Place 1) zero-harm audit.

0 CU CPU run; zero CASMI files read; writes only to this worktree's build/ and pipeline/results/track2_w8a_shift_slot/.
"""
from __future__ import annotations

from dataclasses import asdict, replace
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
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.paths import INPUTS, OUT
from pipeline.results.track2_reach_v3_placement import run_phase2_eval as P2

RES_DIR = Path(__file__).resolve().parent
EVAL_DIR = OUT / "track2_w8a_shift_slot"
CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
MODES: tuple[str, ...] = ("noref", "twins")
FOLDS: tuple[int, ...] = (0, 1, 2, 3, 4)
CUT = 25

REACH_V3_FIXED = replace(
    P2.REACH_V2_POLICY,
    prob_threshold_slot1=0.16,
    prob_threshold_slot2=0.16,
    tier3_prob=0.70,
    tier3_margin=None,
    tier2_prob=0.90,
    tier2_margin=1.5,
)

REACH_V3_P12 = replace(
    REACH_V3_FIXED,
    prob_threshold_slot1=0.12,
    prob_threshold_slot2=0.12,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _has_promoted_known(krows: Sequence[Mapping[str, Any]]) -> bool:
    return any(bool(r.get("promoted", False)) for r in krows)


def apply_decoupled_policy(
    items: Sequence[Mapping[str, Any]],
    pA: Sequence[np.ndarray],
    pB: Sequence[np.ndarray],
    *,
    slot1_unpromoted: float,
    slot1_promoted: float,
    slot2: float,
    base_policy: LIR.SpecialistAdmissionPolicy = REACH_V3_FIXED,
) -> dict[str, Any]:
    """Apply decoupled (slot1_unpromoted, slot1_promoted, slot2) admission on top of `base_policy`."""
    pol_unp = replace(base_policy, prob_threshold_slot1=slot1_unpromoted, prob_threshold_slot2=slot2)
    pol_pro = replace(base_policy, prob_threshold_slot1=slot1_promoted, prob_threshold_slot2=slot2)
    pol_unp.validate()
    pol_pro.validate()
    out = {"mid": [], "plA": [], "plB": [], "ngA": [], "admA": [], "admB": []}
    for it, a, b in zip(items, pA, pB):
        polA = pol_pro if _has_promoted_known(it["rows_A"]) else pol_unp
        polB = pol_pro if _has_promoted_known(it["rows_B"]) else pol_unp
        mA = LIR.admit_specialist_candidates(it["rows_A"], it["novA"], a, polA, top_k=CUT)
        mB = LIR.admit_specialist_candidates(it["rows_B"], it["novB"], b, polB, top_k=CUT)
        out["mid"].append(it["molecule_id"])
        out["plA"].append(P2._place(mA, it["tkeys"]))
        out["plB"].append(P2._place(mB, it["tkeys"]))
        out["ngA"].append(sum(1 for r in mA if r.get("is_generated")))
        out["admA"].append(mA)
        out["admB"].append(mB)
    return out


def write_variant_dirs(st: Mapping[str, Any], name: str, mode: str, items, res) -> Path:
    root = EVAL_DIR / "variants" / name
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
                c
                for c in (
                    "molecule_id", "key", "rank", "source", "is_generated", "prior",
                    "promoted", "smiles", "sp_plus_f", "specialist_prob", "tier_place",
                )
                if c in df.columns
            ]
            pq.write_table(pa.Table.from_pandas(df[keep], preserve_index=False), d / "ranked.parquet", compression="zstd")
        ba = EVAL_DIR / "base_a" / mode / ds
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
            "--base-a-dir", str(EVAL_DIR / "base_a" / mode),
            "--cond-a-dir", str(root / "cond_a" / mode),
            "--cond-b-dir", str(root / "cond_b" / mode),
            "--mode", mode, "--tier", "dev04",
            "--out-json", str(out_json), "--no-log",
        ],
        check=True,
    )
    return json.loads(out_json.read_text(encoding="utf-8"))


def run_judge_dirs(name: str, root: Path) -> dict[str, Any]:
    out_json = RES_DIR / f"judge_dirs_{name}_condA_dev04.json"
    subprocess.run(
        [
            sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "dirs",
            "--base-noref-dir", str(EVAL_DIR / "base_a" / "noref"),
            "--noref-dir", str(root / "cond_a" / "noref"),
            "--base-twins-dir", str(EVAL_DIR / "base_a" / "twins"),
            "--twins-dir", str(root / "cond_a" / "twins"),
            "--tier", "dev04", "--out-json", str(out_json), "--no-log",
        ],
        check=True,
    )
    return json.loads(out_json.read_text(encoding="utf-8"))


def audit_dead_known_tier1(
    st: Mapping[str, Any],
    items_by: Mapping[str, list[dict[str, Any]]],
    probs_by: Mapping[str, tuple[list[np.ndarray], list[np.ndarray]]],
    masks: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Audit ultra-strict Dead-Known Tier-1 (Place 1) promotion on Condition A & B.

    Criteria:
      - !promoted (no library-promoted known in the query)
      - max_known_sp <= bottom-decile threshold (computed on dev04 folds 0-4 noref Condition A)
      - specialist_prob >= 0.96
      - sp_plus_f - max_known_sp >= 2.5
      - multi-parent / multi-source support (n_src >= 2 or n_routes >= 2)
    Accepted ONLY if Condition A keeps H_top1 == 0.0000 EXACTLY across every single fold and slice.
    """
    # Compute bottom-decile max_known_sp on folds 0-4 noref Condition A (!promoted)
    items_n = items_by["noref"]
    max_ksp_vals: list[float] = []
    for it in items_n:
        if it["fold"] not in FOLDS:
            continue
        if _has_promoted_known(it["rows_A"]):
            continue
        ksp = [LIR.known_pure_sp_plus_f(r) for r in it["rows_A"]]
        fin = [x for x in ksp if math.isfinite(x)]
        if fin:
            max_ksp_vals.append(max(fin))
    decile_10 = float(np.quantile(max_ksp_vals, 0.10)) if max_ksp_vals else 0.0
    decile_20 = float(np.quantile(max_ksp_vals, 0.20)) if max_ksp_vals else 0.0

    def _is_multi_parent(g: Mapping[str, Any]) -> bool:
        n_routes = int(g.get("n_routes", 0) or 0)
        n_src = len(g.get("sources") or ())
        parents = g.get("parent_keys") or g.get("parents") or ()
        return n_routes >= 2 or n_src >= 2 or len(parents) >= 2

    def _eval_threshold(max_ksp_cap: float, prob_thr: float, margin_thr: float, require_mp: bool) -> dict[str, Any]:
        out_modes: dict[str, Any] = {}
        for mode in MODES:
            items = items_by[mode]
            pA, pB = probs_by[mode]
            triggers_A: list[dict[str, Any]] = []
            triggers_B: list[dict[str, Any]] = []
            for it, a, b in zip(items, pA, pB):
                if it["fold"] not in FOLDS:
                    continue
                for cond, krows, novs, probs, trig_list in (
                    ("A", it["rows_A"], it["novA"], a, triggers_A),
                    ("B", it["rows_B"], it["novB"], b, triggers_B),
                ):
                    if _has_promoted_known(krows) or len(novs) == 0:
                        continue
                    ksp = [LIR.known_pure_sp_plus_f(r) for r in krows]
                    fin = [x for x in ksp if math.isfinite(x)]
                    if not fin:
                        continue
                    mksp = max(fin)
                    if mksp > max_ksp_cap:
                        continue
                    best_i = int(np.argmax(probs))
                    g = novs[best_i]
                    pr = float(probs[best_i])
                    sp_diff = float(g["sp_plus_f"]) - mksp
                    mp = _is_multi_parent(g)
                    if pr >= prob_thr and sp_diff >= margin_thr and (not require_mp or mp):
                        k1_is_truth = bool(krows and str(krows[0]["key"]) in it["tkeys"])
                        g_is_truth = str(g["key"]) in it["tkeys"]
                        trig_list.append({
                            "dataset": it["dataset"], "molecule_id": it["molecule_id"], "fold": it["fold"],
                            "prob": round(pr, 4), "max_known_sp": round(mksp, 3), "sp_diff": round(sp_diff, 3),
                            "multi_parent": mp, "known_top1_is_truth": k1_is_truth, "gen_is_truth": g_is_truth,
                        })
            n_harm_top1_A = sum(1 for t in triggers_A if t["known_top1_is_truth"] and not t["gen_is_truth"])
            n_hits_B = sum(1 for t in triggers_B if t["gen_is_truth"])
            out_modes[mode] = {
                "n_triggers_A": len(triggers_A),
                "n_harm_top1_A": n_harm_top1_A,
                "n_triggers_B": len(triggers_B),
                "n_hits_B": n_hits_B,
                "triggers_A": triggers_A[:20],
                "triggers_B": triggers_B[:20],
            }
        return out_modes

    return {
        "dev04_unpromoted_max_known_sp_p10": round(decile_10, 4),
        "dev04_unpromoted_max_known_sp_p20": round(decile_20, 4),
        "strict_p10_prob96_margin2.5_multiparent": _eval_threshold(decile_10, 0.96, 2.5, True),
        "relaxed_p10_prob96_margin2.5_anyparent": _eval_threshold(decile_10, 0.96, 2.5, False),
        "relaxed_p20_prob96_margin2.5_multiparent": _eval_threshold(decile_20, 0.96, 2.5, True),
        "relaxed_p20_prob90_margin2.0_multiparent": _eval_threshold(decile_20, 0.90, 2.0, True),
        "unconstrained_prob96_margin2.5_multiparent": _eval_threshold(1e9, 0.96, 2.5, True),
    }


def main() -> int:
    t0 = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    st = P2.load_static(CACHE_DIR)
    masks = st["masks"]
    fold_arr = st["molecules"]["fold"].astype(str).to_numpy()

    items_by: dict[str, list[dict[str, Any]]] = {}
    probs_by: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    oof_diag: dict[str, Any] = {}
    for mode in MODES:
        items = P2.build_items(st, "live", mode, "v1")
        pA, pB, diag = P2.run_oof(items, "v1")
        items_by[mode] = items
        probs_by[mode] = (pA, pB)
        oof_diag[mode] = diag
        _log(f"OOF live/v1/{mode}: AUROC={diag['mean_np_auroc']} AP={diag['mean_np_ap']}")

    # Inner OOF for leak-free nested selection
    inner = P2.run_inner_oof(items_by["noref"], "v1")
    P2.assert_no_selection_leak(inner)
    _log("Inner OOF complete & assert_no_selection_leak passed")

    # Load exact Reach v3 nested picks from placement_selection.json
    v3_picks = json.loads(
        (ROOT / "pipeline" / "results" / "track2_reach_v3_placement" / "placement_selection.json").read_text(encoding="utf-8")
    )["live_v1"]["picks"]

    frames: dict[str, dict[str, pd.DataFrame]] = {}
    results: dict[str, dict[str, Any]] = {}

    def _reg(name: str, mode: str, res: dict[str, Any]) -> None:
        frames.setdefault(name, {})[mode] = P2.per_molecule_frame(st, res, mode)
        results.setdefault(name, {})[mode] = res

    # 1. Baselines: live_v1_reachv2, live_v1_nested_t3t2, reach_v3_fixed (p=0.16), reach_v3_p12 (p=0.12)
    for mode in MODES:
        it = items_by[mode]
        pA, pB = probs_by[mode]
        _reg("live_v1_reachv2", mode, P2.apply_policy(it, pA, pB, P2.REACH_V2_POLICY))
        _reg("live_v1_nested_t3t2", mode, P2.compose_nested(st, it, pA, pB, v3_picks, "final"))
        _reg("reach_v3_fixed", mode, P2.apply_policy(it, pA, pB, REACH_V3_FIXED))
        _reg("reach_v3_p12", mode, P2.apply_policy(it, pA, pB, REACH_V3_P12))

    # 2. Idea #37: Decoupled (slot1_unpromoted, slot1_promoted, slot2) grid with nested inner-OOF selection
    slot1_grid = (0.08, 0.09, 0.10, 0.12)
    slot2_grid = (0.14, 0.16, 0.18, 0.20)
    # Test two variants of slot1 on promoted queries:
    # (a) "unp_only": slot1_promoted fixed at 0.16 (or slot2); slot1_unpromoted in {0.08,0.09,0.10,0.12}
    # (b) "both": slot1_promoted == slot1_unpromoted in {0.08,0.09,0.10,0.12}
    grid_configs: list[dict[str, float]] = [
        {"slot1_unp": 0.16, "slot1_pro": 0.16, "slot2": 0.16},  # reach_v3_fixed
        {"slot1_unp": 0.12, "slot1_pro": 0.12, "slot2": 0.12},  # reach_v3_p12
    ]
    for s1 in slot1_grid:
        for s2 in slot2_grid:
            grid_configs.append({"slot1_unp": s1, "slot1_pro": 0.16, "slot2": s2})
            grid_configs.append({"slot1_unp": s1, "slot1_pro": s1, "slot2": s2})
    # Deduplicate
    seen_cfg: set[str] = set()
    uniq_cfgs: list[dict[str, float]] = []
    for c in grid_configs:
        k = json.dumps(c, sort_keys=True)
        if k not in seen_cfg:
            seen_cfg.add(k)
            uniq_cfgs.append(c)

    def _cfg_simplicity(c: Mapping[str, float]) -> tuple:
        return (
            c["slot1_unp"] != c["slot1_pro"],
            c["slot1_unp"] != c["slot2"],
            -c["slot1_unp"],
            -c["slot2"],
            -c["slot1_pro"],
        )

    nested_picks: dict[str, dict[str, float]] = {}
    all_grid_summary: list[dict[str, Any]] = []
    for f in [*map(str, FOLDS), "all"]:
        it_s, pA_s, pB_s = P2.selection_inputs(f, items_by["noref"], probs_by["noref"][0], probs_by["noref"][1], inner)
        sel = (
            np.isin(fold_arr, [str(x) for x in FOLDS if str(x) != f])
            if f != "all"
            else np.isin(fold_arr, [str(x) for x in FOLDS])
        )
        ref_res = P2.apply_policy(it_s, pA_s, pB_s, P2.REACH_V2_POLICY)
        ref_fr = P2.per_molecule_frame(st, ref_res, "noref")
        ref_s = P2.slice_summary(ref_fr, masks, sel)

        best_cfg = {"slot1_unp": 0.16, "slot1_pro": 0.16, "slot2": 0.16}
        best_val = -1e9
        for cfg in sorted(uniq_cfgs, key=_cfg_simplicity):
            res = apply_decoupled_policy(
                it_s, pA_s, pB_s,
                slot1_unpromoted=cfg["slot1_unp"],
                slot1_promoted=cfg["slot1_pro"],
                slot2=cfg["slot2"],
            )
            fr = P2.per_molecule_frame(st, res, "noref")
            s = P2.slice_summary(fr, masks, sel)
            feas = P2._feasible(s, ref_s)
            if f == "all":
                all_grid_summary.append({
                    "cfg": cfg,
                    "feasible": feas,
                    "np_annotated_net25": round(s["np_annotated"]["net25"], 6),
                    "np_annotated_H": round(s["np_annotated"]["H"], 6),
                    "np_0_4_H": round(s["np_0_4"]["H"], 6),
                    "enveda_0_4_net25": round(s["enveda_0_4"]["net25"], 6),
                    "dev_pubchem_only_net25": round(s["dev_pubchem_only"]["net25"], 6),
                    "dev_pubchem_only_H": round(s["dev_pubchem_only"]["H"], 6),
                    "dev_0_4_H_top1": round(s["dev_0_4"]["H_top1"], 6),
                    "dev_0_4_gen_A": round(s["dev_0_4"]["gen_A"], 4),
                })
            if feas and s["np_annotated"]["net25"] > best_val + 1e-12:
                best_val = s["np_annotated"]["net25"]
                best_cfg = cfg
        nested_picks[f] = best_cfg
        _log(f"Idea #37 fold={f} pick: {best_cfg} (sel np_annotated net25={best_val:.5f})")

    all_grid_summary.sort(key=lambda r: (-int(r["feasible"]), -r["np_annotated_net25"]))

    # Compose nested Idea #37 on both modes
    for mode in MODES:
        it = items_by[mode]
        pA, pB = probs_by[mode]
        out = {"mid": [], "plA": [], "plB": [], "ngA": [], "admA": [], "admB": []}
        for row_it, a, b in zip(it, pA, pB):
            cfg = nested_picks[str(row_it["fold"])] if row_it["fold"] in FOLDS else nested_picks["all"]
            r = apply_decoupled_policy(
                [row_it], [a], [b],
                slot1_unpromoted=cfg["slot1_unp"],
                slot1_promoted=cfg["slot1_pro"],
                slot2=cfg["slot2"],
            )
            for k in out:
                out[k].extend(r[k])
        _reg("idea37_nested_decoupled", mode, out)

    # Also register the best all-fold fixed config (for diagnostics)
    best_fixed_cfg = nested_picks["all"]
    for mode in MODES:
        _reg(
            "idea37_fixed_all_pick",
            mode,
            apply_decoupled_policy(
                items_by[mode], probs_by[mode][0], probs_by[mode][1],
                slot1_unpromoted=best_fixed_cfg["slot1_unp"],
                slot1_promoted=best_fixed_cfg["slot1_pro"],
                slot2=best_fixed_cfg["slot2"],
            ),
        )

    # Run official judge.py lao and judge.py dirs for reach_v3_p12 and idea37_nested_decoupled
    judge_out: dict[str, Any] = {}
    for name in ("reach_v3_p12", "idea37_nested_decoupled"):
        judge_out[name] = {}
        for mode in MODES:
            root = write_variant_dirs(st, name, mode, items_by[mode], results[name][mode])
            rec = run_judge_lao(name, root, mode)
            judge_out[name][f"lao_{mode}"] = {
                "verdict": rec["verdict"],
                "np_annotated": rec["slices"]["np_annotated"],
                "enveda_0_4": rec["slices"]["enveda_0_4"],
                "dev_pubchem_only": rec["slices"]["dev_pubchem_only"],
                "dev_0_4": rec["slices"]["dev_0_4"],
            }
        rec_d = run_judge_dirs(name, EVAL_DIR / "variants" / name)
        judge_out[name]["dirs_condA"] = {"verdict": rec_d.get("verdict"), "reasons": rec_d.get("reasons")}
        _log(f"judge {name}: " + ", ".join(f"{k}={v.get('verdict')}" for k, v in judge_out[name].items()))

    # Paired bootstrap tables
    paired: dict[str, Any] = {}
    for cand in ("reach_v3_p12", "idea37_nested_decoupled", "idea37_fixed_all_pick"):
        for ref in ("live_v1_reachv2", "live_v1_nested_t3t2", "reach_v3_fixed", "reach_v3_p12"):
            if cand == ref:
                continue
            paired[f"{cand}__vs__{ref}"] = {
                mode: P2.paired_table(frames[cand][mode], frames[ref][mode], masks)
                for mode in MODES
            }

    # 3. Dead-Known Tier-1 (Place 1) audit
    tier1_audit = audit_dead_known_tier1(st, items_by, probs_by, masks)

    report = {
        "elapsed_seconds": round(time.time() - t0, 1),
        "oof_diag": oof_diag,
        "nested_picks": nested_picks,
        "grid_top20": all_grid_summary[:20],
        "variants": {
            name: {mode: P2.slice_summary(frames[name][mode], masks) for mode in MODES}
            for name in frames
        },
        "paired": paired,
        "judge": judge_out,
        "dead_known_tier1_audit": tier1_audit,
    }
    out_p = RES_DIR / "part1_slot_and_tier1_report.json"
    DC._atomic_write_json(out_p, report)
    _log(f"Saved {out_p} in {report['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
