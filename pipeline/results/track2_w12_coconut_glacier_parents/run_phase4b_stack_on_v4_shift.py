"""Phase 4B: Verify exact stacking of W12 #59 Pos isolated fallback on top of `reach_v4_shift` (`0.50*p_v1 + 0.50*p_v1_shift`).

Zero GPU, zero CASMI reads, zero writes to main/build/.
Compares `fb_lt2_mc60_k20` (`min_place=4, protect_top_m=3`) and `fb_lt2_tail_mc60_k20` (`min_place=8, tail_kmax=5`)
scored with frozen OOF `v1` vs `50/50 v1+v1_shift` (zero shift features on predicted parents -> `dd_*=0.0`)
directly against `reach_v4_shift` (`main` champion) and `reach_v3_p12_hygiene`.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from typing import Any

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
from pipeline.results.track2_w8a_shift_slot import run_part1_slot_and_tier1 as P1
from pipeline.results.track2_w8a_shift_slot import run_part2_double_diff_shift as P36
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A
from pipeline.results.track2_w12_idea36_parent_shift import bench_01_diagnose_and_ensemble as B36
from pipeline.results.track2_w12_coconut_glacier_parents import run_phase4_stage2_lao as P4

RES_DIR = Path(__file__).resolve().parent
WORK_OUT = OUT / "w12_coconut_glacier_parents"
CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
MODES: tuple[str, ...] = ("noref", "twins")
FOLDS: tuple[int, ...] = (0, 1, 2, 3, 4)
CUT = 25


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fit_oof_models(items, schema: str):
    models = {}
    pA = [np.zeros(len(it["novA"]), dtype=np.float64) for it in items]
    pB = [np.zeros(len(it["novB"]), dtype=np.float64) for it in items]
    for f in FOLDS:
        spec, _ = P2._fit_on_folds(items, [x for x in FOLDS if x != f], schema, 42 + f)
        models[f] = spec
        for i, it in enumerate(items):
            if it["fold"] == f:
                if len(it["novA"]):
                    pA[i] = spec.predict_proba(it["XA"])
                if len(it["novB"]):
                    pB[i] = spec.predict_proba(it["XB"])
    return models, pA, pB


def eval_fb_59(items, base_res, models_v1, models_sh, cands59, st, smap_59, policy_59, *, blend_alpha: float = 0.0):
    out = {"mid": [], "plA": [], "plB": [], "ngA": [], "admA": [], "admB": []}
    for i, it in enumerate(items):
        mid = str(it["molecule_id"])
        ds = str(it["dataset"])
        mA_live = base_res["admA"][i]
        mB_live = base_res["admB"][i]
        raw = cands59.get(mid)
        fold = int(it["fold"])
        if raw and fold in models_v1:
            spec1 = models_v1[fold]
            spec_sh = models_sh[fold] if (blend_alpha > 0.0 and models_sh is not None) else None
            known_ch_map = st["per_ds"][ds]["known_ch_map"]
            smap_ds = smap_59[ds]

            def _score_and_admit(m_live, krows, lnovs, cond_col: str):
                if any(bool(r.get("promoted", False)) for r in m_live):
                    return m_live
                if sum(1 for r in m_live if bool(r.get("is_generated", False))) >= 2:
                    return m_live
                ctx, fk_map, def_f = P4._build_known_ctx(krows, mid, known_ch_map)
                nov59 = P4._make_59_novels(mid, raw, krows, lnovs, smap_ds, fk_map, def_f, cond_col=cond_col)
                if not nov59:
                    return m_live
                X1 = LIR.extract_pool_features(nov59, ctx, schema=LIR.FEATURE_SCHEMA_V1)
                p = spec1.predict_proba(X1)
                if spec_sh is not None:
                    Xsh = LIR.extract_pool_features(nov59, ctx, schema=LIR.FEATURE_SCHEMA_V1_SHIFT)
                    p = (1.0 - blend_alpha) * p + blend_alpha * spec_sh.predict_proba(Xsh)
                return LIR.admit_specialist_candidates(m_live, nov59, p, policy_59, top_k=CUT)

            mA = _score_and_admit(mA_live, it["rows_A"], it["novA"], "keep_A")
            mB = _score_and_admit(mB_live, it["rows_B"], it["novB"], "keep_B")
        else:
            mA, mB = mA_live, mB_live

        out["mid"].append(mid)
        out["plA"].append(P2._place(mA, it["tkeys"]))
        out["plB"].append(P2._place(mB, it["tkeys"]))
        out["ngA"].append(sum(1 for r in mA if r.get("is_generated")))
        out["admA"].append(mA)
        out["admB"].append(mB)
    return out


def main() -> int:
    t0 = time.time()
    P36._register_shift_schema()
    B36.N_WORKERS = 14
    e180 = R51A._load_e180()
    st = P2.load_static(CACHE_DIR)
    masks = st["masks"]
    smap_59, _ = P4.verify_and_map_stage2_scores(st)
    df59 = pq.read_table(P4.STAGE1_PQ).to_pandas()
    df59["molecule_id"] = df59["molecule_id"].astype(str)
    df59["key"] = df59["key"].astype(str)
    c59_k20 = P4.build_59_cands_by_mol(df59, 0.60, 20)

    items_hyg = {}
    mods_v1 = {}
    probs_v1 = {}
    for mode in MODES:
        raw_it = P2.build_items(st, "live", mode, LIR.FEATURE_SCHEMA_V1)
        hyg_it = R51A._filter_items_e180(raw_it, e180)
        items_hyg[mode] = hyg_it
        m1, pA, pB = fit_oof_models(hyg_it, LIR.FEATURE_SCHEMA_V1)
        mods_v1[mode] = m1
        probs_v1[mode] = (pA, pB)

    ref = REF.Reference()
    q_specs, hide_by_ds_mode = P36.load_query_spectra_and_hides(ref)
    sims_e35, parent_smiles, _ = B36.build_or_load_shift_sims(items_hyg, q_specs)
    all_csmis = {str(g.get("smiles", "")) for m in MODES for it in items_hyg[m] for novs in (it["novA"], it["novB"]) for g in novs if g.get("smiles")}
    mass_map = P36._exact_mass_map(sorted(set(parent_smiles.values()) | all_csmis))
    items_sh, _ = P36.attach_shift_features(items_hyg, ref, q_specs, hide_by_ds_mode, parent_smiles, sims_e35, mass_map)

    mods_sh = {}
    probs_sh = {}
    for mode in MODES:
        msh, pA, pB = fit_oof_models(items_sh[mode], P36.SHIFT_SCHEMA_NAME)
        mods_sh[mode] = msh
        probs_sh[mode] = (pA, pB)

    frames: dict[str, dict[str, pd.DataFrame]] = {}
    res_hyg: dict[str, Any] = {}
    res_v4_shift: dict[str, Any] = {}
    for mode in MODES:
        res_hyg[mode] = B36.eval_with_policy(items_hyg[mode], probs_v1[mode][0], probs_v1[mode][1], P1.REACH_V3_P12)
        pA_50 = B36.blend_probs(probs_v1[mode][0], probs_sh[mode][0], 0.50)
        pB_50 = B36.blend_probs(probs_v1[mode][1], probs_sh[mode][1], 0.50)
        res_v4_shift[mode] = B36.eval_with_policy(items_sh[mode], pA_50, pB_50, B36.REACH_V4_POLICY)
        frames.setdefault("reach_v3_p12_hygiene", {})[mode] = P2.per_molecule_frame(st, res_hyg[mode], mode)
        frames.setdefault("reach_v4_shift", {})[mode] = P2.per_molecule_frame(st, res_v4_shift[mode], mode)

    fb_safe_p12 = LIR.SpecialistAdmissionPolicy(
        kmax=2, protect_top_m=3, min_place=4, protect_library_hits=True,
        prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
        min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5,
        tail_kmax=5, tail_prob_threshold=0.04, tail_min_place=8, tail_slot_margin=0.0,
    )
    fb_tail_only = LIR.SpecialistAdmissionPolicy(
        kmax=1, protect_top_m=3, min_place=8, protect_library_hits=True,
        prob_threshold_slot1=0.999, prob_threshold_slot2=0.999,
        min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5,
        tail_kmax=5, tail_prob_threshold=0.04, tail_min_place=8, tail_slot_margin=0.0,
    )

    variants = (
        ("v4shift_plus_59_fb_p4_v1", fb_safe_p12, 0.0),
        ("v4shift_plus_59_fb_p4_ens50", fb_safe_p12, 0.50),
        ("v4shift_plus_59_fb_p8_v1", fb_tail_only, 0.0),
        ("v4shift_plus_59_fb_p8_ens50", fb_tail_only, 0.50),
    )

    paired_vs_v4shift = {}
    paired_vs_hyg = {}
    summaries = {}
    for tag, pol, alpha in variants:
        for mode in MODES:
            res = eval_fb_59(items_hyg[mode], res_v4_shift[mode], mods_v1[mode], mods_sh[mode], c59_k20, st, smap_59, pol, blend_alpha=alpha)
            frames.setdefault(tag, {})[mode] = P2.per_molecule_frame(st, res, mode)
        paired_vs_v4shift[tag] = {m: P2.paired_table(frames[tag][m], frames["reach_v4_shift"][m], masks) for m in MODES}
        paired_vs_hyg[tag] = {m: P2.paired_table(frames[tag][m], frames["reach_v3_p12_hygiene"][m], masks) for m in MODES}
        summaries[tag] = {m: P2.slice_summary(frames[tag][m], masks) for m in MODES}
        d = paired_vs_v4shift[tag]["noref"]
        dt = paired_vs_v4shift[tag]["twins"]
        s = summaries[tag]["noref"]
        _log(
            f"[{tag:28s}] vs_v4shift noref: np={d['np_annotated']['delta_net25']:+.4f}{d['np_annotated']['delta_net25_ci95']} "
            f"ev={d['enveda_0_4']['delta_net25']:+.4f}{d['enveda_0_4']['delta_net25_ci95']} "
            f"tb={d['timsbench']['delta_net25']:+.4f} pc={d['dev_pubchem_only']['delta_net25']:+.4f} "
            f"| tw_np={dt['np_annotated']['delta_net25']:+.4f}{dt['np_annotated']['delta_net25_ci95']} "
            f"| H1={s['np_annotated']['H_top1']:.4f} genA={s['dev_0_4']['gen_A']:.3f}"
        )

    out = {
        "title": "W12 #59 Phase 4B: Stacking #59 Pos Isolated Fallback on reach_v4_shift (0.50*p_v1 + 0.50*p_v1_shift)",
        "elapsed_sec": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "baselines": {
            "reach_v3_p12_hygiene": {m: P2.slice_summary(frames["reach_v3_p12_hygiene"][m], masks) for m in MODES},
            "reach_v4_shift": {m: P2.slice_summary(frames["reach_v4_shift"][m], masks) for m in MODES},
        },
        "variants": summaries,
        "paired_vs_v4shift": paired_vs_v4shift,
        "paired_vs_hyg": paired_vs_hyg,
    }
    DC._atomic_write_json(RES_DIR / "phase4b_stack_on_v4_shift.json", out)
    _log(f"Saved phase4b_stack_on_v4_shift.json in {out['elapsed_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
