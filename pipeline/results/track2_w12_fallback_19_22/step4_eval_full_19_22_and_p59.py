"""Step 4 (0-CU): Full strict zero-displacement isolated-fallback evaluation of
#22 (Formula Rescue), #19 (MMP v2), and #19 + #22 combined stacked on top of:
  (A) `reach_v4_shift` (`4afdcda6`: 0.50*p_v1 + 0.50*p_v1_shift, REACH_V4_POLICY)
  (B) `reach_v4_shift_p59` (`0d7e91db`: reach_v4_shift + #59 839k GLACIER v2 COCONUT Pos+Neg)

Uses frozen OOF `live` specialists (zero refit dilution), production `LIR.admit_specialist_candidates`
(0.0 prod-vs-bench divergence), 10,000-rep paired bootstrap, and optional official `judge.py lao` + `judge.py dirs`.
Zero GPU allocation, zero CASMI reads, zero writes to main/build/ or other worktrees.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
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
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import reference as REF
from pipeline.paths import INPUTS, OUT
from pipeline.results.track2_reach_v3_placement import run_phase2_eval as P2
from pipeline.results.track2_w8a_shift_slot import run_part2_double_diff_shift as P36
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A
from pipeline.results.track2_w12_coconut_glacier_parents import run_phase4_stage2_lao as P4
from pipeline.results.track2_w12_coconut_glacier_parents import run_phase4b_stack_on_v4_shift as P4B
from pipeline.results.track2_w12_coconut_glacier_parents import run_phase5b_pos_neg_lao as P5B
from pipeline.results.track2_w12_fallback_19_22 import step1_identify_fallback_queries as S1
from pipeline.results.track2_w12_fallback_19_22 import step3_eval_fallback_19_22 as S3

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "track2_w12_fallback_19_22"
P59_BUILD = Path("/home/dean/mass-spec-exp-w12-coconut-glacier-parents/build/w12_coconut_glacier_parents")
CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
MODES: tuple[str, ...] = ("noref", "twins")
CUT = 25


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _get_fb_pool(src: str, mode: str) -> dict[tuple[str, str], dict[str, list[dict[str, Any]]]]:
    out: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = {}
    for ds in DC.DEV_DATASETS:
        for cond in ("A", "B"):
            r22 = S3._load_rescue22_rows(ds, mode, cond) if src in ("rescue22", "combined_19_22") else {}
            r19 = S3._load_mmp19_rows(ds, mode, cond) if src in ("mmp19", "combined_19_22") else {}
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", nargs="*", default=[], help="tags (e.g. on_p59__combined_19_22_tot_lt2_p4_tiered) to run official judge.py lao+dirs on")
    args = ap.parse_args()

    t0 = time.time()
    P36._register_shift_schema()
    RES_DIR.mkdir(parents=True, exist_ok=True)

    # Point P4 and P5B read-only at #59's scored build dir
    P4.WORK_OUT = P59_BUILD
    P4.STAGE2_DIR = P59_BUILD / "stage2_scores"
    P5B.WORK_OUT = P59_BUILD
    P5B.STAGE1_PN_PQ = P59_BUILD / "dev04_pos_neg_stage1_candidates.parquet"
    P5B.NEG_STAGE2_DIR = P59_BUILD / "stage2_neg_scores"

    e180 = R51A._load_e180()
    st = P2.load_static(CACHE_DIR)
    masks = st["masks"]
    smaps = S3._load_extra_stage2_smaps(st, [S3.S2_22_DIR, S3.S2_19_DIR])

    # Load #59 Pos+Neg Stage-2 scores & candidates read-only
    smap_pos, _ = P4.verify_and_map_stage2_scores(st)
    smap_pn, _ = P5B.merge_neg_stage2_scores(st, smap_pos)
    df_pn = pq.read_table(P5B.STAGE1_PN_PQ).to_pandas()
    df_pn["molecule_id"] = df_pn["molecule_id"].astype(str)
    df_pn["key"] = df_pn["key"].astype(str)
    c59_pn_k20 = P4.build_59_cands_by_mol(df_pn, 0.60, 20)
    _log(f"Loaded #59 Pos+Neg candidates read-only from {P59_BUILD}")

    # Rebuild reach_v4_shift (strict 5-fold OOF)
    items_hyg: dict[str, list[dict[str, Any]]] = {}
    mods_v1: dict[str, dict[int, LIR.LocalIsomerSpecialist]] = {}
    probs_v1: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for mode in MODES:
        raw_it = P2.build_items(st, "live", mode, LIR.FEATURE_SCHEMA_V1)
        hyg_it = R51A._filter_items_e180(raw_it, e180)
        items_hyg[mode] = hyg_it
        m1, pA, pB = P4B.fit_oof_models(hyg_it, LIR.FEATURE_SCHEMA_V1)
        mods_v1[mode] = m1
        probs_v1[mode] = (pA, pB)
        _log(f"OOF hyg/v1/{mode} ready")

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

    mods_sh: dict[str, dict[int, LIR.LocalIsomerSpecialist]] = {}
    probs_sh: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for mode in MODES:
        msh, pA, pB = P4B.fit_oof_models(items_sh[mode], P36.SHIFT_SCHEMA_NAME)
        mods_sh[mode] = msh
        probs_sh[mode] = (pA, pB)
        _log(f"OOF hyg/v1_shift/{mode} ready")

    res_v4_shift: dict[str, dict[str, Any]] = {}
    frames_v4_shift: dict[str, pd.DataFrame] = {}
    res_p59: dict[str, dict[str, Any]] = {}
    frames_p59: dict[str, pd.DataFrame] = {}

    fb_p4_59 = LIR.SpecialistAdmissionPolicy(
        kmax=2, protect_top_m=3, min_place=4, protect_library_hits=True,
        prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
        min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5,
        tail_kmax=5, tail_prob_threshold=0.04, tail_min_place=8, tail_slot_margin=0.0,
    )

    for mode in MODES:
        pA_ens = [0.5 * a + 0.5 * b for a, b in zip(probs_v1[mode][0], probs_sh[mode][0])]
        pB_ens = [0.5 * a + 0.5 * b for a, b in zip(probs_v1[mode][1], probs_sh[mode][1])]
        out_b = {"mid": [], "plA": [], "plB": [], "ngA": [], "admA": [], "admB": []}
        for it, a, b in zip(items_sh[mode], pA_ens, pB_ens):
            mA = LIR.admit_specialist_candidates(it["rows_A"], it["novA"], a, S1.REACH_V4_POLICY, top_k=CUT)
            mB = LIR.admit_specialist_candidates(it["rows_B"], it["novB"], b, S1.REACH_V4_POLICY, top_k=CUT)
            out_b["mid"].append(it["molecule_id"])
            out_b["plA"].append(P2._place(mA, it["tkeys"]))
            out_b["plB"].append(P2._place(mB, it["tkeys"]))
            out_b["ngA"].append(sum(1 for r in mA if r.get("is_generated")))
            out_b["admA"].append(mA)
            out_b["admB"].append(mB)
        res_v4_shift[mode] = out_b
        frames_v4_shift[mode] = P2.per_molecule_frame(st, out_b, mode)

        # Exact reach_v4_shift_p59 baseline
        r59 = P4B.eval_fb_59(items_hyg[mode], out_b, mods_v1[mode], mods_sh[mode], c59_pn_k20, st, smap_pn, fb_p4_59, blend_alpha=0.0)
        res_p59[mode] = r59
        frames_p59[mode] = P2.per_molecule_frame(st, r59, mode)

    # Sanity check p59 vs v4_shift matches #173 (+0.0006 noref / +0.0007 twins)
    chk_n = P2.paired_table(frames_p59["noref"], frames_v4_shift["noref"], masks)
    chk_t = P2.paired_table(frames_p59["twins"], frames_v4_shift["twins"], masks)
    _log(
        f"[SANITY p59 vs v4_shift] noref: np={chk_n['np_annotated']['delta_net25']:+.4f}{chk_n['np_annotated']['delta_net25_ci95']} "
        f"ev={chk_n['enveda_0_4']['delta_net25']:+.4f} tb={chk_n['timsbench']['delta_net25']:+.4f} "
        f"| twins: np={chk_t['np_annotated']['delta_net25']:+.4f}{chk_t['np_annotated']['delta_net25_ci95']}"
    )

    fb_pools = {
        src: {m: _get_fb_pool(src, m) for m in MODES}
        for src in ("rescue22", "mmp19", "combined_19_22")
    }

    configs = [
        ("tot_lt2_p4_tiered", "tot_lt2", 4, True, 0.12),
        ("main_lt2_p4_tiered", "main_lt2", 4, True, 0.12),
        ("tot_lt2_p8_tail", "tot_lt2", 8, False, 0.12),
        ("main_lt2_p8_tail", "main_lt2", 8, False, 0.12),
    ]

    report: dict[str, Any] = {
        "baselines": {
            "reach_v4_shift": {m: P2.slice_summary(frames_v4_shift[m], masks) for m in MODES},
            "reach_v4_shift_p59": {m: P2.slice_summary(frames_p59[m], masks) for m in MODES},
            "p59_vs_v4_shift": {"noref": chk_n, "twins": chk_t},
        },
        "on_v4_shift": {},
        "on_p59": {},
    }
    res_store: dict[str, tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]] = {}

    for bname, b_res, b_frames, bucket in (
        ("on_v4_shift", res_v4_shift, frames_v4_shift, report["on_v4_shift"]),
        ("on_p59", res_p59, frames_p59, report["on_p59"]),
    ):
        _log(f"=== Evaluating #22, #19, #19+#22 stacked {bname} ===")
        for src in ("rescue22", "mmp19", "combined_19_22"):
            for cname, gmode, min_p, tiered, pthr in configs:
                tag = f"{src}_{cname}"
                full_tag = f"{bname}__{tag}"
                res_m: dict[str, dict[str, Any]] = {}
                paired_m: dict[str, Any] = {}
                summary_m: dict[str, Any] = {}
                for mode in MODES:
                    r = S3.apply_isolated_fallback(
                        items_sh[mode],
                        b_res[mode],
                        fb_pools[src][mode],
                        st,
                        smaps,
                        mods_v1[mode],
                        gate_mode=gmode,
                        fb_min_place=min_p,
                        fb_tiered=tiered,
                        fb_prob_thr=pthr,
                    )
                    df = P2.per_molecule_frame(st, r, mode)
                    res_m[mode] = r
                    paired_m[mode] = P2.paired_table(df, b_frames[mode], masks)
                    summary_m[mode] = P2.slice_summary(df, masks)
                res_store[full_tag] = (res_m, b_res)
                bucket[tag] = {"summary": summary_m, "paired_vs_base": paired_m}
                dn = paired_m["noref"]
                dt = paired_m["twins"]
                _log(
                    f"[{full_tag:42s}] nr: np={dn['np_annotated']['delta_net25']:+.4f}{dn['np_annotated']['delta_net25_ci95']} "
                    f"(+{dn['np_annotated']['n_better']}/-{dn['np_annotated']['n_worse']}) "
                    f"ev={dn['enveda_0_4']['delta_net25']:+.4f} tb={dn['timsbench']['delta_net25']:+.4f} "
                    f"cho={dn['np_cho']['delta_net25']:+.4f} pub={dn['dev_pubchem_only']['delta_net25']:+.4f} "
                    f"H1={summary_m['noref']['np_annotated']['H_top1']:.4f} genA={summary_m['noref']['dev_0_4']['gen_A']:.3f} "
                    f"| tw np={dt['np_annotated']['delta_net25']:+.4f}{dt['np_annotated']['delta_net25_ci95']}"
                )

    if args.judge:
        report["judge"] = {}
        for ftag in args.judge:
            if ftag not in res_store:
                raise ValueError(f"Unknown judge tag {ftag!r}")
            r_m, b_m = res_store[ftag]
            report["judge"][ftag] = S3._write_ranked_and_judge(ftag, st, items_sh, r_m, b_m)
            _log(f"Official judge [{ftag}]: {report['judge'][ftag]}")

    report["elapsed_seconds"] = round(time.time() - t0, 1)
    DC._atomic_write_json(RES_DIR / "step4_full_eval_report.json", report)
    _log(f"Saved step4_full_eval_report.json in {report['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
