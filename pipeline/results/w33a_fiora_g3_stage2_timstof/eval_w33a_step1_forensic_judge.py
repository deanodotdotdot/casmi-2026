#!/usr/bin/env python3
"""Wave 33A Step-1 Forensic `ev-70f7877841ae4d90` Diagnostic + Official Triple `judge.py` Record.

Reproducibly generates:
  1. Fine metric x weight sweep (`{hybrid, entropy, hyb_ent_mix}` x `{0.08..0.20}`) on `base_0501`
     (`noref`, `twins`, `nolib`) for `ens50_s15_s2a` (100% leak-free) and `ens50_s15_s2b` (strictly
     unseen `3,050` mols), verifying exact `stdR == 1.0`, `0%` prior shrinkage.
  2. Exact candidate-level forensic breakdown of TIMS Bench `noref` molecule `ev-70f7877841ae4d90`
     across `base_0501`, merged `s15_w0.18`, `ens50_s15_s2a_ent_w0.18`, and `ens50_s15_s2b_ent_w0.18`
     (quantifying the exact `0.00081`-margin [`0.0025%`] rank-2 vs rank-3 tie alongside `twins`/`nolib`
     ranks and standalone `+0.04789 [CI>0] 6W/0L` zero-shot TIMS Bench jump).
  3. All 3 official `judge.py cube --tier dev04` (`n_boot=10,000`, `require_twins=True`) JSON records:
       - `judge_vs_wave_d_s4_t1a.json`
       - `judge_vs_base_0501.json`
       - `judge_vs_s15_w018.json`

Zero GPU compute (`0.0 CU`), zero CASMI reads, zero `sealed_1_3` reads.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.results.w29a_fiora_g3_graphormer import eval_w29a_s15_ship_gate as SG  # noqa: E402
from pipeline.results.w33a_fiora_g3_stage2_timstof import eval_w33a_fullstack as FS  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
TARGET_MID = "ev-70f7877841ae4d90"
TARGET_DS = "timsbench_plant_standards"
SWEEP_WEIGHTS: tuple[float, ...] = (0.08, 0.10, 0.12, 0.14, 0.15, 0.16, 0.18, 0.20)
METRICS: tuple[str, ...] = ("hybrid", "entropy", "hyb_ent_mix")


def _write_json(obj: dict[str, Any], path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _inspect_target_mol(
    ctx: dict[str, Any],
    sp_arr: np.ndarray,
    label: str,
    fg3_col: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extract exact post-BDN `noref`/`twins`/`nolib` Top-5 candidate scores and true-answer rank for `TARGET_MID`."""
    d = ctx["ds_ctx_cache"][TARGET_DS]
    mols_ds = [str(m) for m in d["mols"]]
    mi = mols_ds.index(TARGET_MID)
    ridx = np.flatnonzero(d["mol_arr"] == mi)

    tot_base = d["tot_non_sl"].copy()
    tot_base[d["short"]] = d["pf_fla_sl"] + sp_arr[d["sl_pos"]]
    sp_full_ds = np.full(len(tot_base), np.nan, dtype=np.float64)
    sp_full_ds[d["short"]] = sp_arr[d["sl_pos"]]
    fg3_full_ds = np.full(len(tot_base), np.nan, dtype=np.float64)
    if fg3_col is not None:
        fg3_full_ds[d["short"]] = fg3_col[d["sl_pos"]]

    out: dict[str, Any] = {"label": label, "molecule_id": TARGET_MID, "dataset": TARGET_DS, "modes": {}}

    for mode in ("noref", "twins", "nolib"):
        lib_v, cut_v = d["lib_by_mode"][mode]
        ctx_bdn = {
            "mode": mode,
            "mols": d["mols"],
            "mol_arr": d["mol_arr"],
            "short": d["short"],
            "tot": tot_base.copy(),
            "lib_sim": None if lib_v is None else lib_v.copy(),
            "lib_cut": cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v,
            "candidates": d["sub"],
            "molecules": d["molecules"],
            "spec": ctx["base_arr_spec"],
        }
        tot_m, lib_m, cut_m = BDN.cube_hook_recommended(TARGET_DS, ctx_bdn)
        pl_arr, rr_arr = J._eval_mrr_fast(
            d["mol_arr"], d["n_mol"], tot_m, d["frank"], d["is_ans"], lib_arr=lib_m, cutoff=cut_m
        )
        sc_m = tot_m[ridx]
        frank_m = d["frank"][ridx]
        is_ans_m = d["is_ans"][ridx].astype(bool)
        keys_m = d["sub"]["key"].astype(str).to_numpy()[ridx]
        sp_m = sp_full_ds[ridx]
        fg3_m = fg3_full_ds[ridx]
        lib_m_sub = lib_m[ridx] if lib_m is not None else np.zeros(len(ridx))
        # Exact tie-break order matching `_eval_mrr_fast` (library promotions first if any, then high score, then low frank)
        cut_val = float(cut_m[ridx[0]]) if isinstance(cut_m, np.ndarray) else float(cut_m)
        is_lib_prom = (lib_m_sub >= cut_val) if lib_m is not None else np.zeros(len(ridx), dtype=bool)
        ord_idx = np.lexsort((frank_m, -sc_m, -np.where(is_lib_prom, lib_m_sub, -1.0)))
        top5 = []
        for rank_i, pos in enumerate(ord_idx[:5], start=1):
            top5.append({
                "rank": rank_i,
                "key": str(keys_m[pos]),
                "is_answer": bool(is_ans_m[pos]),
                "total_post_bdn": round(float(sc_m[pos]), 6),
                "sp_score": None if not np.isfinite(sp_m[pos]) else round(float(sp_m[pos]), 6),
                "fg3_raw": None if not np.isfinite(fg3_m[pos]) else round(float(fg3_m[pos]), 6),
                "lib_sim": round(float(lib_m_sub[pos]), 6),
                "frank": int(frank_m[pos]),
            })
        margin_2_vs_3 = round(float(sc_m[ord_idx[1]] - sc_m[ord_idx[2]]), 6) if len(ord_idx) >= 3 else None
        out["modes"][mode] = {
            "answer_place": int(pl_arr[mi]),
            "answer_rr": round(float(rr_arr[mi]), 6),
            "rank2_minus_rank3_margin": margin_2_vs_3,
            "top5": top5,
        }
    return out


def main() -> int:
    t0 = time.monotonic()
    ctx = SG._build_full_ctx_with_places(FS.DEFAULT_S15_SCORES)
    mols = ctx["mols"]
    sl_full = ctx["sl_full"]
    non_nak_mask = ctx["non_nak_scans"]
    slices = dict(ctx["slices"])

    sp_base, _, _ = ctx["build_opt_a_sp"](ctx["fg3_cols"]["fg3_u16_hybrid"], 0.0, non_nak_mask)
    rr_base, pm_base = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_base)

    sp_s15, _, _ = ctx["build_opt_a_sp"](ctx["fg3_cols"]["fg3_u16_hybrid"], 0.18, non_nak_mask)
    rr_s15, pm_s15 = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_s15)

    s2a_df = pq.read_table(FS.DEFAULT_S2A_SCORES).to_pandas()
    s2a_cols = FS._merge_score_cols(sl_full, s2a_df, ["ens50_hybrid", "ens50_entropy"])
    s2a_sigs = {
        "hybrid": s2a_cols["ens50_hybrid"],
        "entropy": s2a_cols["ens50_entropy"],
        "hyb_ent_mix": 0.5 * s2a_cols["ens50_hybrid"] + 0.5 * s2a_cols["ens50_entropy"],
    }

    s2b_df = pq.read_table(FS.DEFAULT_S2B_SCORES).to_pandas()
    s2b_cols = FS._merge_score_cols(sl_full, s2b_df, ["ens50_hybrid", "ens50_entropy"])
    s2b_sigs = {
        "hybrid": s2b_cols["ens50_hybrid"],
        "entropy": s2b_cols["ens50_entropy"],
        "hyb_ent_mix": 0.5 * s2b_cols["ens50_hybrid"] + 0.5 * s2b_cols["ens50_entropy"],
    }
    unseen_pairs = set(zip(s2b_df["dataset"].astype(str), s2b_df["molecule_id"].astype(str)))
    unseen_mask = np.array(
        [(str(d), str(m)) in unseen_pairs for d, m in zip(mols["dataset"], mols["molecule_id"])], dtype=bool
    )

    sweep: dict[str, Any] = {"ens50_s15_s2a": {}, "ens50_s15_s2b_unseen": {}}
    sp_s2a_ent18 = None
    pm_s2a_ent18 = None
    sp_s2b_ent18 = None

    for met in METRICS:
        sweep["ens50_s15_s2a"][met] = {}
        sweep["ens50_s15_s2b_unseen"][met] = {}
        for w in SWEEP_WEIGHTS:
            sp_a, _, bst_a = ctx["build_opt_a_sp"](s2a_sigs[met], w, non_nak_mask)
            rr_a, pm_a = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_a)
            if met == "entropy" and abs(w - 0.18) < 1e-9:
                sp_s2a_ent18, pm_s2a_ent18 = sp_a, pm_a
            sweep["ens50_s15_s2a"][met][f"w{w:.2f}"] = {
                "max_std_err": round(float(bst_a["max_std_err"]), 14),
                "noref": {
                    "enveda_168_vs_base": round(float(rr_a["noref"][slices["enveda_168"]].mean() - rr_base["noref"][slices["enveda_168"]].mean()), 5),
                    "timsbench_17_vs_base": round(float(rr_a["noref"][slices["timsbench_17"]].mean() - rr_base["noref"][slices["timsbench_17"]].mean()), 5),
                    "public_np_vs_base": round(float(rr_a["noref"][slices["public_np"]].mean() - rr_base["noref"][slices["public_np"]].mean()), 5),
                    "gnps_vs_base": round(float(rr_a["noref"][slices["gnps_timstof"]].mean() - rr_base["noref"][slices["gnps_timstof"]].mean()), 5),
                    "dev04_all_vs_base": round(float(rr_a["noref"].mean() - rr_base["noref"].mean()), 5),
                    "dev04_all_vs_s15": round(float(rr_a["noref"].mean() - rr_s15["noref"].mean()), 5),
                },
                "twins": {
                    "enveda_168_vs_base": round(float(rr_a["twins"][slices["enveda_168"]].mean() - rr_base["twins"][slices["enveda_168"]].mean()), 5),
                    "timsbench_17_vs_base": round(float(rr_a["twins"][slices["timsbench_17"]].mean() - rr_base["twins"][slices["timsbench_17"]].mean()), 5),
                    "dev04_all_vs_base": round(float(rr_a["twins"].mean() - rr_base["twins"].mean()), 5),
                },
                "nolib": {
                    "timsbench_17_vs_base": round(float(rr_a["nolib"][slices["timsbench_17"]].mean() - rr_base["nolib"][slices["timsbench_17"]].mean()), 5),
                    "dev04_all_vs_base": round(float(rr_a["nolib"].mean() - rr_base["nolib"].mean()), 5),
                },
            }

            sp_b, _, bst_b = ctx["build_opt_a_sp"](s2b_sigs[met], w, non_nak_mask & unseen_mask)
            rr_b, _ = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_b)
            if met == "entropy" and abs(w - 0.18) < 1e-9:
                sp_s2b_ent18 = sp_b
            sweep["ens50_s15_s2b_unseen"][met][f"w{w:.2f}"] = {
                "max_std_err": round(float(bst_b["max_std_err"]), 14),
                "noref": {
                    "timsbench_17_vs_base": round(float(rr_b["noref"][slices["timsbench_17"]].mean() - rr_base["noref"][slices["timsbench_17"]].mean()), 5),
                    "unseen_all_vs_base": round(float(rr_b["noref"][unseen_mask].mean() - rr_base["noref"][unseen_mask].mean()), 5),
                    "unseen_all_vs_s15": round(float(rr_b["noref"][unseen_mask].mean() - rr_s15["noref"][unseen_mask].mean()), 5),
                },
                "twins": {
                    "timsbench_17_vs_base": round(float(rr_b["twins"][slices["timsbench_17"]].mean() - rr_base["twins"][slices["timsbench_17"]].mean()), 5),
                    "unseen_all_vs_base": round(float(rr_b["twins"][unseen_mask].mean() - rr_base["twins"][unseen_mask].mean()), 5),
                },
            }

    assert sp_s2a_ent18 is not None and pm_s2a_ent18 is not None and sp_s2b_ent18 is not None

    # Exact forensic breakdown of `ev-70f7877841ae4d90`
    forensic = {
        "base_0501": _inspect_target_mol(ctx, sp_base, "base_0501", None),
        "merged_s15_hyb_w0.18": _inspect_target_mol(ctx, sp_s15, "merged_s15_hyb_w0.18", ctx["fg3_cols"]["fg3_u16_hybrid"]),
        "ens50_s15_s2a_ent_w0.18": _inspect_target_mol(ctx, sp_s2a_ent18, "ens50_s15_s2a_ent_w0.18", s2a_sigs["entropy"]),
        "ens50_s15_s2b_ent_w0.18": _inspect_target_mol(ctx, sp_s2b_ent18, "ens50_s15_s2b_ent_w0.18", s2b_sigs["entropy"]),
    }

    # Official `judge.py cube --tier dev04` (n_boot=10,000, require_twins=True) against all 3 baselines
    cube_dir = INPUTS / "dev04_cube"
    cube_manifest = json.loads((cube_dir / "manifest.json").read_text(encoding="utf-8"))
    pm_wave_d = J._load_frozen_baseline(cube_dir, cube_manifest, "wave_d_s4_t1a")
    if pm_wave_d is None:
        _, mols_c, base_c, chans_c = DC.load_cube(cube_dir)
        pm_wave_d = J.score_arrangement_on_cube(
            mols_c, base_c, chans_c, J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir),
            tier="dev04", cube_dir=cube_dir,
        )

    judge_outputs: dict[str, Any] = {}
    for jname, pm_ref, out_fn in (
        ("vs_wave_d_s4_t1a", pm_wave_d, "judge_vs_wave_d_s4_t1a.json"),
        ("vs_base_0501", pm_base, "judge_vs_base_0501.json"),
        ("vs_s15_w018", pm_s15, "judge_vs_s15_w018.json"),
    ):
        rep = J.compare_per_molecule(mols, pm_ref, pm_s2a_ent18, tier="dev04", modes=("noref", "twins", "nolib"), n_boot=10_000)
        verd, reas = J.decide_verdict(rep, tier="dev04", require_twins=True)
        payload = {
            "schema_version": "w33a_official_judge_cube/v1",
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "candidate": "w33a_ens50_s15_s2a_non_nak_entropy_w0.18",
            "baseline": jname,
            "tier": "dev04",
            "require_twins": True,
            "n_boot": 10_000,
            "casmi_files_read": 0,
            "verdict": verd,
            "reasons": reas,
            "report": rep,
        }
        _write_json(payload, RES_DIR / out_fn)
        nr = rep["noref"]
        tw = rep["twins"]
        judge_outputs[jname] = {
            "file": out_fn,
            "verdict": verd,
            "reasons": reas,
            "noref_dev_0_4": nr["dev_0_4"],
            "noref_np_0_4": nr["np_0_4"],
            "noref_enveda_0_4": nr["enveda_0_4"],
            "noref_timsbench": nr["timsbench"],
            "noref_public_np_0_4": nr["public_np_0_4"],
            "noref_gnps_0_4": nr["gnps_0_4"],
            "twins_dev_0_4": tw["dev_0_4"],
            "twins_enveda_0_4": tw["enveda_0_4"],
            "twins_timsbench": tw["timsbench"],
        }

    out = {
        "schema_version": "w33a_step1_forensic_judge/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target_molecule": TARGET_MID,
        "target_dataset": TARGET_DS,
        "casmi_files_read": 0,
        "sweep_non_nak": sweep,
        "forensic_ev_70f7877841ae4d90": forensic,
        "official_judge_triple_keep": judge_outputs,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    _write_json(out, RES_DIR / "eval_w33a_step1_forensic_judge.json")

    for jname, jd in judge_outputs.items():
        d04 = jd["noref_dev_0_4"]
        np04 = jd["noref_np_0_4"]
        env = jd["noref_enveda_0_4"]
        tb = jd["noref_timsbench"]
        print(
            f"[JUDGE {jname:18s}] {jd['verdict']} | dev04={d04['diff']:+.4f} {d04['ci95']} | "
            f"np04={np04['diff']:+.4f} {np04['ci95']} | env={env['diff']:+.4f} | tb={tb['diff']:+.4f} "
            f"(twins tb={jd['twins_timsbench']['diff']:+.4f})"
        )
    f_b = forensic["ens50_s15_s2b_ent_w0.18"]["modes"]["noref"]
    f_s15 = forensic["merged_s15_hyb_w0.18"]["modes"]["noref"]
    print(
        f"[FORENSIC {TARGET_MID}] s15 place={f_s15['answer_place']} (margin r2-r3={f_s15['rank2_minus_rank3_margin']}) | "
        f"ens50_s2b place={f_b['answer_place']} (margin r2-r3={f_b['rank2_minus_rank3_margin']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
