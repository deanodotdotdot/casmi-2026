"""W14 T03 M1 Bucket 4 — Cluster-Out Stage-1 / Stage-2 / Promotion Survival Curve & T15 Gate.

Adapts PG-06 Bucket 4 to strict Tier 3B Leave-Congener-Cluster-Out (`tau_cluster=0.72` Morgan-2048
via `boardsim_ac_data.compute_congener_exclusions` + `filter_generated_by_parent_exclusion(..., strict_tier3b=True)`),
reporting:
  1. Identity-control verification: rebuilding `ctx_B` via `P4._build_known_ctx` with empty exclusion
     and scoring via strict `oof_models_ao[int(it["fold"])]` reproduces `117/135 (86.67%)` on `enveda_0_4`
     and `521/679 (76.73%)` on `np_0_4` bit-exact.
  2. Paired AO vs CO within-pool Top-1 accuracy on the EXACT same surviving CO molecules alongside the
     `sp_plus_f`-only control and specialist margin (`spec_top1 - sp_only_top1`) for both `oof_v1_specialist`
     and `prod_specialist`, across `enveda_0_4`, `np_0_4`, `timstof_np_expanded` (1,701), and `dev_0_4`.
  3. Stage-1 `k` sweep and promotion threshold sweep on the cluster-out live pool.

Scope note: Bucket 4 evaluates within-pool Condition-B ranking only; it does NOT test `#79`'s
cross-query `Class 2B` displacement calibration.

Outputs:
  - `pipeline/results/w14_t03_diag_funnel_m1_m2_m10/m1_bucket4_survival_curve.json`
"""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.paths import INPUTS
from pipeline.results.pregate_pg06_reach_funnel_oracle import bucket4_survival_curve as PG4
from pipeline.results.track2_reach_v3_placement import run_phase2_eval as P2
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A
from pipeline.results.track2_w12_coconut_glacier_parents import run_phase4_stage2_lao as P4
from pipeline.results.w14_t03_diag_funnel_m1_m2_m10 import m1_common as C


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _rebuild_items_with_exclusion(
    items_nr: Sequence[dict[str, Any]],
    st: Mapping[str, Any],
    targets_df: pd.DataFrame,
    base_df: pd.DataFrame,
    truth: dict[str, set[str]],
    e180: set[str],
    *,
    empty_exclusion_control: bool = False,
) -> list[dict[str, Any]]:
    """Rebuild items using `P4._build_known_ctx` under either strict Tier 3B cluster-out or empty exclusion control."""
    t_smiles = dict(zip(targets_df["molecule_id"].astype(str), targets_df["answer_smiles"].fillna("").astype(str)))
    t_ik_csv = dict(zip(targets_df["molecule_id"].astype(str), targets_df["truth_ik14_csv"].astype(str)))

    base_sub = base_df.copy()
    base_sub["molecule_id"] = base_sub["molecule_id"].astype(str)
    base_sub["key"] = base_sub["key"].astype(str)
    base_sub["smiles"] = base_sub["smiles"].fillna("").astype(str)
    base_by_mol = {str(m): g for m, g in base_sub.groupby("molecule_id", sort=False)}

    all_pks: set[str] = set()
    if not empty_exclusion_control:
        for it in items_nr:
            for g in it["novB"]:
                pk = str(g.get("best_parent_key") or g.get("parent_key") or "").strip()
                if pk:
                    all_pks.add(pk)
    key_to_smi: dict[str, str] = {}
    for k, smi in zip(base_sub["key"].tolist(), base_sub["smiles"].tolist()):
        if smi and k not in key_to_smi:
            key_to_smi[k] = smi
    if all_pks:
        key_to_smi.update(C.load_parent_smiles_map_readonly(sorted(all_pks - set(key_to_smi.keys()))))

    fp_cache: dict[str, Any] = {}
    items_out: list[dict[str, Any]] = []

    for it in items_nr:
        mid = str(it["molecule_id"])
        ds = str(it["dataset"])
        known_ch_map = st["per_ds"][ds]["known_ch_map"]
        tks = set(truth.get(mid, set()))
        for ik in str(t_ik_csv.get(mid, "")).split(","):
            if ik:
                tks.add(ik)

        if empty_exclusion_control:
            filt_rows_B = list(it["rows_B"])
            filt_novB = list(it["novB"])
        else:
            tsmi = t_smiles.get(mid, "")
            k2s: dict[str, str] = {}
            bdf = base_by_mol.get(mid)
            if bdf is not None and not bdf.empty:
                for k, smi in zip(bdf["key"].tolist(), bdf["smiles"].tolist()):
                    if smi:
                        k2s[k] = smi
            for g in it["novB"]:
                pk = str(g.get("best_parent_key") or g.get("parent_key") or "").strip()
                if pk and pk not in k2s and pk in key_to_smi:
                    k2s[pk] = key_to_smi[pk]

            excl = BAD.compute_congener_exclusions(
                tks,
                tsmi,
                k2s,
                regime="tier3b",
                tau_cluster=C.TAU_CLUSTER,
                fp_cache=fp_cache,
            )

            orig_rows_B = it["rows_B"]
            del_ranks: set[int] = set()
            for rnk_1, kr in enumerate(orig_rows_B[:15], start=1):
                if str(kr.get("key", "")) in excl:
                    del_ranks.add(rnk_1)
            filt_rows_B = [r for r in orig_rows_B if str(r.get("key", "")) not in excl]
            surv_smis: list[str] = []
            for r in filt_rows_B:
                ks = str(r.get("key", ""))
                smi = str(r.get("smiles") or key_to_smi.get(ks, ""))
                if smi:
                    surv_smis.append(smi)
                    if len(surv_smis) >= 10:
                        break

            parent_excl = excl | e180
            filt_novB = BAD.filter_generated_by_parent_exclusion(
                it["novB"],
                parent_excl,
                strict_tier3b=True,
                deleted_seed_ranks=del_ranks,
                surviving_top_seed_smiles=surv_smis,
                fp_cache=fp_cache,
            )

        # Rebuild exact known_ctx via P4._build_known_ctx (restores all 8 context keys!)
        ctx_B, _, _ = P4._build_known_ctx(filt_rows_B, mid, known_ch_map)
        XB_new = (
            LIR.extract_pool_features(filt_novB, ctx_B, schema=LIR.FEATURE_SCHEMA_V1)
            if filt_novB
            else np.zeros((0, it["XB"].shape[1]), dtype=np.float64)
        )
        yB_new = np.array([1 if str(g.get("key", "")) in tks else 0 for g in filt_novB], dtype=np.int64)

        new_it = dict(it)
        new_it["rows_B"] = filt_rows_B
        new_it["novB"] = filt_novB
        new_it["XB"] = XB_new
        new_it["yB"] = yB_new
        items_out.append(new_it)

    return items_out


def _score_items_with_oof_models(
    items: Sequence[dict[str, Any]],
    oof_models: Mapping[int, LIR.LocalIsomerSpecialist],
    fold_ok: set[str],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Strict OOF scoring using integer fold keys; raises KeyError on any missing dev04 fold."""
    pA_list: list[np.ndarray] = []
    pB_list: list[np.ndarray] = []
    for it in items:
        mid = str(it["molecule_id"])
        fld = int(it["fold"])
        if fld < 0:
            if mid in fold_ok:
                raise KeyError(f"dev04 molecule {mid!r} has invalid fold {fld!r}")
            pA_list.append(np.zeros(len(it["XA"]), dtype=np.float64))
            pB_list.append(np.zeros(len(it["XB"]), dtype=np.float64))
            continue
        if fld not in oof_models:
            raise KeyError(f"Missing fold {fld!r} in oof_models (available: {sorted(oof_models)})")
        mdl = oof_models[fld]
        pA_list.append(mdl.predict_proba(it["XA"]) if len(it["XA"]) else np.zeros(0, dtype=np.float64))
        pB_list.append(mdl.predict_proba(it["XB"]) if len(it["XB"]) else np.zeros(0, dtype=np.float64))
    return pA_list, pB_list


def _score_items_with_prod_specialist(items: Sequence[dict[str, Any]]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    spec_dir = INPUTS / "track2_reach_v3_placement" / "production_specialist_live_tiered"
    prod_spec, _, _ = LIR.load_production_specialist(spec_dir)
    pA_list: list[np.ndarray] = []
    pB_list: list[np.ndarray] = []
    for it in items:
        XA = it["XA"]
        XB = it["XB"]
        pA_list.append(prod_spec.predict_proba(XA) if len(XA) else np.zeros(0, dtype=np.float64))
        pB_list.append(prod_spec.predict_proba(XB) if len(XB) else np.zeros(0, dtype=np.float64))
    return pA_list, pB_list


def _evaluate_with_timstof(
    items: Sequence[dict[str, Any]],
    pA_list: Sequence[np.ndarray],
    pB_list: Sequence[np.ndarray],
    truth: dict[str, set[str]],
    fold_ok: set[str],
    timstof_ids: set[str],
    policy: LIR.SpecialistAdmissionPolicy,
    *,
    stage1_k: int | None = None,
) -> dict[str, Any]:
    res = PG4.evaluate_policy_and_k(items, pA_list, pB_list, truth, fold_ok, policy, stage1_k=stage1_k)
    ts_items, ts_pA, ts_pB = [], [], []
    for it, pA, pB in zip(items, pA_list, pB_list):
        if str(it["molecule_id"]) in timstof_ids:
            ts_items.append(it)
            ts_pA.append(pA)
            ts_pB.append(pB)
    ts_res = PG4.evaluate_policy_and_k(ts_items, ts_pA, ts_pB, truth, fold_ok, policy, stage1_k=stage1_k)
    if "dev_0_4" in ts_res:
        res["timstof_np_expanded"] = ts_res["dev_0_4"]
    return res


def _analyze_ranks_with_timstof(
    items: Sequence[dict[str, Any]],
    pB_list: Sequence[np.ndarray],
    truth: dict[str, set[str]],
    fold_ok: set[str],
    timstof_ids: set[str],
    policy: LIR.SpecialistAdmissionPolicy,
    *,
    restrict_mids: set[str] | None = None,
) -> dict[str, Any]:
    if restrict_mids is not None:
        f_items, f_pB = [], []
        for it, pB in zip(items, pB_list):
            if str(it["molecule_id"]) in restrict_mids:
                f_items.append(it)
                f_pB.append(pB)
    else:
        f_items, f_pB = list(items), list(pB_list)
    res = PG4.analyze_stage2_specialist_ranks(f_items, f_pB, truth, fold_ok, policy)
    ts_items, ts_pB = [], []
    for it, pB in zip(f_items, f_pB):
        if str(it["molecule_id"]) in timstof_ids:
            ts_items.append(it)
            ts_pB.append(pB)
    ts_res = PG4.analyze_stage2_specialist_ranks(ts_items, ts_pB, truth, fold_ok, policy)
    if "dev_0_4" in ts_res:
        res["timstof_np_expanded"] = ts_res["dev_0_4"]
    return res


def _build_paired_t15_comparison(
    ao_full: Mapping[str, Any],
    ao_paired: Mapping[str, Any],
    co_ranks: Mapping[str, Any],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for s in ("enveda_0_4", "np_0_4", "timstof_np_expanded", "dev_0_4"):
        af = ao_full.get(s, {})
        ap = ao_paired.get(s, {})
        co = co_ranks.get(s, {})
        n_af = int(af.get("n_generated_answers", 0))
        n_ap = int(ap.get("n_generated_answers", 0))
        n_co = int(co.get("n_generated_answers", 0))
        assert n_ap == n_co, f"Paired AO/CO count mismatch on {s}: {n_ap} != {n_co}"

        af_spec = float(af.get("specialist_rank1_rate", 0.0))
        ap_spec = float(ap.get("specialist_rank1_rate", 0.0))
        co_spec = float(co.get("specialist_rank1_rate", 0.0))

        af_sp = (int(af.get("sp_only_rank1", 0)) / n_af) if n_af else 0.0
        ap_sp = (int(ap.get("sp_only_rank1", 0)) / n_ap) if n_ap else 0.0
        co_sp = (int(co.get("sp_only_rank1", 0)) / n_co) if n_co else 0.0

        drop_paired_pp = (ap_spec - co_spec) * 100.0
        drop_unpaired_pp = (af_spec - co_spec) * 100.0
        drop_vs_8667_pp = (0.8667 - co_spec) * 100.0

        out[s] = {
            "ao_full_n": n_af,
            "ao_full_spec_rank1": int(af.get("specialist_rank1", 0)),
            "ao_full_spec_top1_rate": round(af_spec, 4),
            "ao_full_sp_only_rank1": int(af.get("sp_only_rank1", 0)),
            "ao_full_sp_only_top1_rate": round(af_sp, 4),
            "ao_full_spec_margin_over_sp_pp": round((af_spec - af_sp) * 100.0, 2),
            "paired_n": n_co,
            "ao_paired_spec_rank1": int(ap.get("specialist_rank1", 0)),
            "ao_paired_spec_top1_rate": round(ap_spec, 4),
            "ao_paired_sp_only_rank1": int(ap.get("sp_only_rank1", 0)),
            "ao_paired_sp_only_top1_rate": round(ap_sp, 4),
            "ao_paired_spec_margin_over_sp_pp": round((ap_spec - ap_sp) * 100.0, 2),
            "co_spec_rank1": int(co.get("specialist_rank1", 0)),
            "co_spec_top1_rate": round(co_spec, 4),
            "co_sp_only_rank1": int(co.get("sp_only_rank1", 0)),
            "co_sp_only_top1_rate": round(co_sp, 4),
            "co_spec_margin_over_sp_pp": round((co_spec - co_sp) * 100.0, 2),
            "paired_spec_drop_pp": round(drop_paired_pp, 2),
            "unpaired_spec_drop_pp": round(drop_unpaired_pp, 2),
            "drop_vs_8667_pp": round(drop_vs_8667_pp, 2),
            "margin_over_sp_change_paired_pp": round(((co_spec - co_sp) - (ap_spec - ap_sp)) * 100.0, 2),
            "margin_over_sp_change_unpaired_pp": round(((co_spec - co_sp) - (af_spec - af_sp)) * 100.0, 2),
            "triggers_ge_5pp_paired_drop": bool(drop_paired_pp >= 5.0),
            "triggers_ge_5pp_drop_vs_8667": bool(drop_vs_8667_pp >= 5.0),
        }
    return out


def main() -> None:
    t0 = time.time()
    _log("=== W14 T03 M1 Bucket 4: Cluster-Out Stage-1 / Stage-2 / Promotion Survival Curve ===")

    targets_pq = C.WORK_BUILD / "m1_targets_cluster_out.parquet"
    if not targets_pq.is_file():
        raise FileNotFoundError("Run m1_bucket1_parent_proximity.py first.")
    targets_df = pq.read_table(targets_pq).to_pandas()
    timstof_ids = set(targets_df.loc[targets_df["in_timstof_np_expanded"].astype(bool), "molecule_id"].astype(str).tolist())

    e180 = R51A._load_e180()
    st = P2.load_static(C.SCORE_CACHE)
    cdir = DC.resolve_cube_dir()
    _, molecules, base, _ = DC.load_cube(cdir, channels=[])
    fold_ok = set(molecules.loc[molecules["fold"].astype(str).isin({"0", "1", "2", "3", "4"}), "molecule_id"].astype(str))
    truth = J._load_truth_keys(list(C.ALL_DEV_DATASETS), base=base)

    items_ao = R51A._filter_items_e180(P2.build_items(st, "live", "noref", LIR.FEATURE_SCHEMA_V1), e180)
    _log("Fitting OOF v1 specialist on answer-out items (matching PG-06 Bucket 4 baseline)...")
    oof_models_ao, pA_ao_oof, pB_ao_oof = P4.fit_oof_v1_models(items_ao)

    # Identity control: rebuild with empty exclusion via P4._build_known_ctx + strict int-fold OOF lookup
    _log("Running empty-exclusion identity control (must reproduce 117/135 = 86.67% on enveda_0_4 bit-exact)...")
    items_ctrl = _rebuild_items_with_exclusion(items_ao, st, targets_df, base, truth, e180, empty_exclusion_control=True)
    _, pB_ctrl = _score_items_with_oof_models(items_ctrl, oof_models_ao, fold_ok)
    ranks_ctrl = _analyze_ranks_with_timstof(items_ctrl, pB_ctrl, truth, fold_ok, timstof_ids, P4.REACH_V4_POLICY)
    ev_ctrl = ranks_ctrl["enveda_0_4"]
    np_ctrl = ranks_ctrl["np_0_4"]
    assert ev_ctrl["specialist_rank1"] == 117 and ev_ctrl["n_generated_answers"] == 135, (
        f"Identity control failed on enveda_0_4: got {ev_ctrl['specialist_rank1']}/{ev_ctrl['n_generated_answers']}, expected 117/135"
    )
    assert np_ctrl["specialist_rank1"] == 521 and np_ctrl["n_generated_answers"] == 679, (
        f"Identity control failed on np_0_4: got {np_ctrl['specialist_rank1']}/{np_ctrl['n_generated_answers']}, expected 521/679"
    )
    _log(
        f"  Identity control PASS: enveda_0_4={ev_ctrl['specialist_rank1']}/{ev_ctrl['n_generated_answers']} "
        f"({ev_ctrl['specialist_rank1_rate']*100:.2f}%), np_0_4={np_ctrl['specialist_rank1']}/{np_ctrl['n_generated_answers']} "
        f"({np_ctrl['specialist_rank1_rate']*100:.2f}%)"
    )

    _log("Applying strict Tier 3B cluster-out exclusion + P4._build_known_ctx rebuild to all items...")
    items_co = _rebuild_items_with_exclusion(items_ao, st, targets_df, base, truth, e180, empty_exclusion_control=False)

    # Identify exact set of molecules whose true answer survives in CO novB (for paired AO vs CO comparison)
    co_surviving_mids: set[str] = set()
    for it in items_co:
        mid = str(it["molecule_id"])
        tks = truth.get(mid, set())
        if any(str(g.get("key", "")) in tks for g in it["novB"]):
            co_surviving_mids.add(mid)
    _log(f"Surviving CO molecules with generated answer in novB: {len(co_surviving_mids)}")

    # Score CO items with strict integer-fold OOF models AND production specialist
    pA_co_ao_oof, pB_co_ao_oof = _score_items_with_oof_models(items_co, oof_models_ao, fold_ok)
    pA_ao_prod, pB_ao_prod = _score_items_with_prod_specialist(items_ao)
    pA_co_prod, pB_co_prod = _score_items_with_prod_specialist(items_co)

    # 1. Stage-1 k truncation sweep on CO live pool (strict OOF)
    _log("Running Stage-1 k in {10, 20, 40, 60, 100} sweep on cluster-out live pool...")
    k_sweep_co: dict[str, Any] = {}
    for k in (10, 20, 40, 60, 100):
        k_sweep_co[f"k_{k}"] = _evaluate_with_timstof(
            items_co, pA_co_ao_oof, pB_co_ao_oof, truth, fold_ok, timstof_ids, P4.REACH_V4_POLICY, stage1_k=k
        )

    # 2. Stage-2 LocalIsomerSpecialist within-pool rank & fate breakdown: full AO, paired AO, and CO!
    _log("Analyzing Stage-2 LocalIsomerSpecialist within-pool rank & fate (full AO, paired AO, and CO)...")
    spec_ranks_ao_oof = _analyze_ranks_with_timstof(items_ao, pB_ao_oof, truth, fold_ok, timstof_ids, P4.REACH_V4_POLICY)
    spec_ranks_ao_oof_paired = _analyze_ranks_with_timstof(
        items_ao, pB_ao_oof, truth, fold_ok, timstof_ids, P4.REACH_V4_POLICY, restrict_mids=co_surviving_mids
    )
    spec_ranks_co_ao_oof = _analyze_ranks_with_timstof(items_co, pB_co_ao_oof, truth, fold_ok, timstof_ids, P4.REACH_V4_POLICY)

    spec_ranks_ao_prod = _analyze_ranks_with_timstof(items_ao, pB_ao_prod, truth, fold_ok, timstof_ids, P4.REACH_V4_POLICY)
    spec_ranks_ao_prod_paired = _analyze_ranks_with_timstof(
        items_ao, pB_ao_prod, truth, fold_ok, timstof_ids, P4.REACH_V4_POLICY, restrict_mids=co_surviving_mids
    )
    spec_ranks_co_prod = _analyze_ranks_with_timstof(items_co, pB_co_prod, truth, fold_ok, timstof_ids, P4.REACH_V4_POLICY)

    # 3. Promotion threshold sweep on CO live pool
    _log("Running Promotion / Admission threshold sweep on cluster-out live pool...")
    base_pol = P4.REACH_V4_POLICY
    tier_cal_pol = replace(base_pol, tier1_prob=0.82, tier1_margin=1.5, tier2_prob=0.70, tier2_margin=1.0, tier3_prob=0.60)
    pol_grid = {
        "shipped_reach_v4": base_pol,
        "tier_cal_p82_m15": tier_cal_pol,
        "no_tier1": replace(base_pol, tier1_prob=None),
        "tier1_p80_m15": replace(base_pol, tier1_prob=0.80, tier1_margin=1.5, tier2_prob=0.75, tier3_prob=0.65),
        "tier1_p70_m10": replace(base_pol, tier1_prob=0.70, tier1_margin=1.0, tier2_prob=0.65, tier3_prob=0.55),
    }
    policy_sweep_co: dict[str, Any] = {}
    for pname, pol in pol_grid.items():
        policy_sweep_co[pname] = _evaluate_with_timstof(
            items_co, pA_co_ao_oof, pB_co_ao_oof, truth, fold_ok, timstof_ids, pol, stage1_k=None
        )

    gate_t15 = {
        "scope_note": (
            "Tests within-pool Condition-B ranking only (strict OOF int-fold lookup + P4._build_known_ctx). "
            "Does NOT test #79 cross-query Class 2B displacement calibration."
        ),
        "identity_control_empty_exclusion": {
            "enveda_0_4": f"{ev_ctrl['specialist_rank1']}/{ev_ctrl['n_generated_answers']} ({ev_ctrl['specialist_rank1_rate']*100:.2f}%)",
            "np_0_4": f"{np_ctrl['specialist_rank1']}/{np_ctrl['n_generated_answers']} ({np_ctrl['specialist_rank1_rate']*100:.2f}%)",
            "passed": True,
        },
        "oof_v1_specialist": _build_paired_t15_comparison(spec_ranks_ao_oof, spec_ranks_ao_oof_paired, spec_ranks_co_ao_oof),
        "prod_specialist": _build_paired_t15_comparison(spec_ranks_ao_prod, spec_ranks_ao_prod_paired, spec_ranks_co_prod),
    }

    report = {
        "bucket": "m1_bucket4_survival_curve_cluster_out",
        "regime": "tier3b_leave_congener_cluster_out",
        "tau_cluster": C.TAU_CLUSTER,
        "casmi_files_read": 0,
        "stage1_k_sweep_co_live": k_sweep_co,
        "stage2_specialist_ao_oof": spec_ranks_ao_oof,
        "stage2_specialist_ao_oof_paired": spec_ranks_ao_oof_paired,
        "stage2_specialist_co_ao_oof": spec_ranks_co_ao_oof,
        "stage2_specialist_ao_prod": spec_ranks_ao_prod,
        "stage2_specialist_ao_prod_paired": spec_ranks_ao_prod_paired,
        "stage2_specialist_co_prod": spec_ranks_co_prod,
        "promotion_policy_sweep_co": policy_sweep_co,
        "gate_t15_specialist_top1_drop": gate_t15,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_json = C.RES_DIR / "m1_bucket4_survival_curve.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_json} ({report['elapsed_sec']}s)")
    for model_tag in ("oof_v1_specialist", "prod_specialist"):
        _log(f"  [Gate T15 - {model_tag}]")
        for s in ("enveda_0_4", "np_0_4", "timstof_np_expanded", "dev_0_4"):
            g = gate_t15[model_tag][s]
            _log(
                f"    {s:20s}: full_AO={g['ao_full_spec_rank1']}/{g['ao_full_n']} ({g['ao_full_spec_top1_rate']*100:.2f}%, sp={g['ao_full_sp_only_top1_rate']*100:.1f}%, m=+{g['ao_full_spec_margin_over_sp_pp']:.1f}pp) "
                f"| paired_AO={g['ao_paired_spec_rank1']}/{g['paired_n']} ({g['ao_paired_spec_top1_rate']*100:.2f}%, sp={g['ao_paired_sp_only_top1_rate']*100:.1f}%, m=+{g['ao_paired_spec_margin_over_sp_pp']:.1f}pp) "
                f"-> CO={g['co_spec_rank1']}/{g['paired_n']} ({g['co_spec_top1_rate']*100:.2f}%, sp={g['co_sp_only_top1_rate']*100:.1f}%, m=+{g['co_spec_margin_over_sp_pp']:.1f}pp) "
                f"| paired_drop={g['paired_spec_drop_pp']:+.2f}pp, vs86.67={g['drop_vs_8667_pp']:+.2f}pp"
            )


if __name__ == "__main__":
    main()
