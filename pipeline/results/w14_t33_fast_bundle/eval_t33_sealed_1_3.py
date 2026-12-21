"""Wave 14 T33 (`w14-fast-bundle`) LOCKED `boardsim_ac --split sealed_1_3` Evaluation.

Authorized post-`rev-t33-precasmi-v4 PASS` (#253).
Evaluates the locked `w14_fast_bundle` (`w14_fast_armA`: T07 + T08 `(0.02, 0.35)` + T27 `0iso >=0.82` +
T15 `specialist_v3_armA_htop1_zero_nonsealed` pure-NumPy JSON, trained strictly on `dev04_minus_sealed`
with all 420 `sealed_1_3` clusters excluded) paired against the shipped `0.492` baseline on
`boardsim_ac --split sealed_1_3` (20 x 400 virtual boards, default + M6 stratum weights).
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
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

import numpy as np  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.isomer_rank import local_isomer_reranker as LIR  # noqa: E402
from pipeline.isomer_rank import specialist_multicond as SMC  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.results.w14_t33_fast_bundle import eval_t33_dev_selection as T33D  # noqa: E402

RES_DIR = Path(__file__).resolve().parent


def _eval_stage5_locked_model(
    pre_boards: Sequence[Mapping[str, Any]],
    *,
    shipped_sp: Any,
    shift_sp: Any,
    shipped_pol: LIR.SpecialistAdmissionPolicy,
    v3_model: SMC.MultiCondSpecialist | None = None,
    v3_pol: LIR.SpecialistAdmissionPolicy | None = None,
    v3_blend_w: float = 0.5,
    parent_smiles_map: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    murcko_cache: dict[str, str] = {}
    obs: list[dict[str, Any]] = []
    for b in pre_boards:
        bid = int(b["board_id"])
        for rec in b["recs"]:
            known_rows = rec["known_rows"]
            novels = rec["novels"]
            tkeys = rec["tkeys"]
            top1_known_hit = bool(known_rows and str(known_rows[0]["key"]) in tkeys)
            mrr_stage4 = 0.0
            for rnk, row in enumerate(known_rows[: T33D.CUT], start=1):
                if str(row["key"]) in tkeys:
                    mrr_stage4 = 1.0 / float(rnk)
                    break

            if not known_rows or not novels:
                final_rows = known_rows[: T33D.CUT]
            else:
                probs_base = None
                if v3_model is None or v3_blend_w < 1.0:
                    X1 = LIR.extract_pool_features(novels, rec["known_ctx_v1"], schema=LIR.FEATURE_SCHEMA_V1)
                    Xsh = LIR.extract_pool_features(novels, rec["known_ctx_v1"], schema=LIR.FEATURE_SCHEMA_V1_SHIFT)
                    probs_base = 0.5 * shipped_sp.predict_proba(X1) + 0.5 * shift_sp.predict_proba(Xsh)
                if v3_model is not None and v3_pol is not None:
                    Xv3 = SMC.extract_multicond_features(
                        novels,
                        rec["known_ctx_v3"],
                        schema=v3_model.feature_schema,
                        parent_smiles_map=parent_smiles_map,
                        murcko_cache=murcko_cache,
                    )
                    pv3 = v3_model.predict_proba(Xv3)
                    probs = v3_blend_w * pv3 + (1.0 - v3_blend_w) * probs_base if (probs_base is not None and v3_blend_w < 1.0) else pv3
                    final_rows = LIR.admit_specialist_candidates(known_rows, novels, probs, v3_pol, top_k=T33D.CUT)
                else:
                    assert probs_base is not None
                    final_rows = LIR.admit_specialist_candidates(known_rows, novels, probs_base, shipped_pol, top_k=T33D.CUT)

            mrr = 0.0
            for rnk, row in enumerate(final_rows[: T33D.CUT], start=1):
                if str(row["key"]) in tkeys:
                    mrr = 1.0 / float(rnk)
                    break
            top1_final_hit = bool(final_rows and str(final_rows[0]["key"]) in tkeys)
            obs.append({
                "board_id": bid,
                "mol_key": rec["mol_key"],
                "cluster_id": rec["cluster_id"],
                "stratum": rec["stratum"],
                "is_promoted": bool(rec["is_promoted"]),
                "mrr": mrr,
                "mrr_stage4": mrr_stage4,
                "top1_known_hit": top1_known_hit,
                "top1_final_hit": top1_final_hit,
                "top1_flipped": bool(top1_known_hit and not top1_final_hit),
            })
    return obs


def main() -> int:
    t0 = time.time()
    T33D._log("=== T33 LOCKED sealed_1_3 Evaluation (post rev-t33-precasmi-v4 PASS) ===")

    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    manifest_sealed = BAD.filter_manifest_by_split(manifest_full, split="sealed_1_3", sealed_confirm_locked=True)
    ctx = BAC.BoardSimContext(manifest_sealed, log=T33D._log)
    boards_sealed = BAC.sample_virtual_boards(ctx.manifest_df, n_boards=20, board_size=400)
    T33D._log(f"Loaded boardsim_ac sealed_1_3: {len(boards_sealed)} boards x {len(boards_sealed[0])} mols")

    old_w13 = T33D._load_w13c1_map(T33D.OLD_SCORES_PQ)
    t07_w13 = T33D._load_w13c1_map(T33D.T07_SCORES_PQ)
    ext_ref = Reference.from_parquet(T33D.EXTLIB_0ISO_PQ)
    extlib_sealed = T33D._compute_extlib_map_for_molecules(ext_ref, ctx.mol_cands, cutoff=0.82, min_matched=4)
    T33D._log(f"Precomputed T27 gap-fill hits on sealed_1_3: {len(extlib_sealed)} mols with >=0.82 hit")

    shipped_sp, _, _ = LIR.load_production_specialist(T33D.SHIPPED_SP_DIR)
    shift_sp, _, _ = LIR.load_production_specialist(T33D.SHIFT_SP_DIR)
    shipped_pol = LIR.SpecialistAdmissionPolicy(
        kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
        prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
        min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5,
        tier3_prob=0.70, tier2_prob=0.90, tier2_margin=1.5,
        tier1_prob=0.96, tier1_margin=2.5, tier1_require_multi_parent=True,
        tail_kmax=5, tail_prob_threshold=0.04, tail_min_place=8, tail_slot_margin=0.0,
    )
    armA_sp, armA_pol, armA_rec = SMC.load_multicond_specialist(T33D.ARMA_DIR)
    armA_w = float((armA_rec.get("provenance") or {}).get("blend_multicond_weight", 0.5))

    # Baseline 0.492
    T33D._attach_w13c1_to_ctx(ctx, old_w13)
    base_spec = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    shared_bdn: dict[str, Any] = {}
    pre_base = T33D._precompute_boardsim_with_t27(ctx, boards_sealed, base_spec, extlib_map=None, precomputed_bdn=shared_bdn)
    obs_base = _eval_stage5_locked_model(pre_base, shipped_sp=shipped_sp, shift_sp=shift_sp, shipped_pol=shipped_pol)

    # Locked w14_fast_bundle (w14_fast_armA): T07 + T08 (0.02, 0.35) + T27 + T15 Arm A nonsealed
    T33D._attach_w13c1_to_ctx(ctx, t07_w13)
    bundle_spec = replace(
        base_spec,
        subformula_ranker_weight=0.02,
        subformula_ranker_conditional_mode="mol_top1_pubchem",
        subformula_ranker_conditional_weight=0.35,
    )
    pre_bundle = T33D._precompute_boardsim_with_t27(ctx, boards_sealed, bundle_spec, extlib_map=extlib_sealed, precomputed_bdn=shared_bdn)
    obs_t07_t08_t27 = _eval_stage5_locked_model(pre_bundle, shipped_sp=shipped_sp, shift_sp=shift_sp, shipped_pol=shipped_pol)
    obs_bundle = _eval_stage5_locked_model(
        pre_bundle,
        shipped_sp=shipped_sp,
        shift_sp=shift_sp,
        shipped_pol=shipped_pol,
        v3_model=armA_sp,
        v3_pol=armA_pol,
        v3_blend_w=armA_w,
        parent_smiles_map=ctx.parent_smiles_map,
    )

    stats_t07_t08_t27 = T33D._paired_boardsim_stats(obs_t07_t08_t27, obs_base)
    stats_bundle = T33D._paired_boardsim_stats(obs_bundle, obs_base)

    for label, st in (("T07+T08+T27 vs 0.492", stats_t07_t08_t27), ("w14_fast_bundle (Arm A) vs 0.492", stats_bundle)):
        T33D._log(
            f"  {label} (sealed_1_3): "
            f"def={st['default_weighted']['delta']:+.6f} [{st['default_weighted']['ci_low']:+.6f}, {st['default_weighted']['ci_high']:+.6f}] | "
            f"M6={st['m6_weighted']['delta']:+.6f} [{st['m6_weighted']['ci_low']:+.6f}, {st['m6_weighted']['ci_high']:+.6f}] | "
            f"H_top1={st['h_top1_indb']:+.6f} | prom_flips={st['promoted_top1_flips']} "
            f"prom_reg_vs0492={st['promoted_mrr_regressions']} prom_stage5_reg={st['promoted_stage5_mrr_regressions']}"
        )

    report = {
        "schema_version": "w14_t33_sealed_1_3_locked/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "authorization": "rev-t33-precasmi-v4 PASS (#253)",
        "profile": "w14_fast_bundle",
        "baseline": "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1",
        "specialist_dir": str(T33D.ARMA_DIR),
        "specialist_provenance": armA_rec.get("provenance"),
        "t27_extlib_hits_on_sealed_1_3": len(extlib_sealed),
        "t07_t08_t27_vs_0492": stats_t07_t08_t27,
        "w14_fast_bundle_vs_0492": stats_bundle,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out_path = RES_DIR / "sealed_1_3_locked_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    T33D._log(f"Wrote {out_path} in {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
