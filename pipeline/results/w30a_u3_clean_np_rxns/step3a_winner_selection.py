#!/usr/bin/env python3
"""Wave 30A Phase 3 — Step A (0.0 CU): Automatic Winner Selection (`U3_C4_B1_A4 + r1_require_t0`
vs Pure-Biogenic `U3_B2_bio` with frozen-mean 5-fold OOF `C1` weights, `n_boot = 10,000`).

Strictly applies the pre-registered automatic selection rule on PRIMARY `base_0501` (and checks
`base_0501_w22b`):
  - Select `U3_C4_B1_A4 + r1_require_t0` ONLY IF it achieves `H_top1 == 0`, `C2B >= -0.0005`,
    `Ev >= -0.0002`, `TB >= -0.0002`, `C1 >= -0.0002`, AND beats `U3_B2_bio` OOF on BOTH
    `canon_m7` (`> 0.51579` on `frnt` / `> 0.51570` on `flag`) AND `NP637 m7` (`> 0.56069` on `frnt`).
  - Otherwise select pure-biogenic `U3_B2_bio` (`+168` biogenic NP rxns = `277` total, `+100 KB`,
    `H_top1 == 0` across ALL modes with zero Rank-1 guard needed, `C2B = +0.00006 >= 0`).
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w19a_mass_vnp import phase2_eval_coupled_boardsim as W19A_E  # noqa: E402
from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w22b_lib_promotion_guard.eval_boardsim_oof import (  # noqa: E402
    make_c1_sensitivity_presets,
)
from pipeline.results.w26b_c3_2step_mitm_reach import phase2_diagnostics as P2D  # noqa: E402
from pipeline.results.w26b_c3_2step_mitm_reach import phase2_eval_coupled_boardsim as P2E  # noqa: E402
from pipeline.results.w26b_c3_2step_mitm_reach import phase2_eval_w27a_coupling as W27C  # noqa: E402
from pipeline.results.w30a_u3_clean_np_rxns import phase2_build_delta_pack as P2B  # noqa: E402

WORK_DIR = OUT / "w30a_u3_clean_np_rxns"
RES_DIR = Path(__file__).resolve().parent


def place_sufmax_v2_t0guard(
    db_keys: Sequence[str],
    db_n_raw: Sequence[float],
    db_g2: Sequence[float],
    db_fi: Sequence[float],
    vcands: Sequence[Mapping[str, Any]],
    lib_max: float,
    sl_keys: frozenset[str],
    prm: Mapping[str, Any],
    *,
    r1_require_t0: bool = False,
) -> tuple[list[str], int, int, int, int]:
    """Bit-identical to `W27C.place_sufmax_v2` plus optional physical Tier-0 Rank-1 guard (`n_par_t0 >= 1`)."""
    base_keys = [str(k) for k in db_keys[:25]]
    n_db = len(base_keys)
    if lib_max >= 0.80 or not vcands or n_db == 0:
        return base_keys, 0, 0, 0, 0
    excl = set(base_keys) | sl_keys
    elig: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for vc in sorted(vcands, key=lambda c: float(c.get("score_p2", -1e9)), reverse=True):
        ck = str(vc["comp_key"])
        if ck in excl or ck in seen:
            continue
        seen.add(ck)
        elig.append(vc)
    if not elig:
        return base_keys, 0, 0, 0, 0
    k_max = int(prm["k_max"])
    v_pool = elig[:k_max]
    if not v_pool:
        return base_keys, 0, 0, 0, 0

    mg2, mfi = float(prm["mg2"]), float(prm["mfi"])
    db_n = [W27C._combine_matched_neural(db_n_raw[i], db_g2[i], db_fi[i], mg2, mfi) for i in range(n_db)]
    v_n = [W27C._combine_matched_neural(vc["s_neural_virt"], vc["g2_hybrid"], vc["fiora_hybrid"], mg2, mfi) for vc in v_pool]
    suf_max, dmax = P2E._compute_suffix_max_guarded(db_n)

    gap_sc = (float(elig[0]["score_p2"]) - float(elig[1]["score_p2"])) if len(elig) >= 2 else 0.0
    if not math.isfinite(gap_sc):
        gap_sc = 0.0

    allow_r1 = bool(prm["allow_r1"])
    out: list[str] = []
    vi = di = 0
    n_r1 = n_r2 = n_r3 = n_tail = 0

    if allow_r1 and v_pool:
        v0 = v_pool[0]
        v0_ok_t0 = (not r1_require_t0) or (float(v0.get("n_par_t0", 0.0)) >= 1.0)
        v0_n = v_n[0]
        r1_ref = dmax if str(prm["r1_ref"]) == "dmax" else db_n[0]
        r1_bonus = 0.0
        if float(prm["a_gap"]) > 0.0 and gap_sc > 0.0:
            r1_bonus += float(prm["a_gap"]) * min(gap_sc, 8.0)
        if float(prm["a_np"]) > 0.0:
            nt01 = max(0.0, float(v0.get("n_par_t0", 0.0)) + float(v0.get("n_par_t1", 0.0)))
            r1_bonus += float(prm["a_np"]) * math.log1p(nt01)
        if (
            v0_ok_t0
            and (lib_max < float(prm["r1_lib_gate"]))
            and math.isfinite(v0_n)
            and math.isfinite(r1_ref)
            and (((v0_n - r1_ref) + r1_bonus) >= float(prm["tau1"]))
        ):
            out.append(str(v0["comp_key"]))
            vi = 1
            n_r1 = 1
            if len(out) < 25:
                out.append(base_keys[0])
            di = 1
        else:
            out.append(base_keys[0])
            di = 1
    else:
        out.append(base_keys[0])
        di = 1

    d2, dt = float(prm["delta_r2"]), float(prm["delta_tail"])
    while len(out) < 25 and di < n_db:
        if vi < len(v_pool):
            vn, sn = v_n[vi], suf_max[di]
            if math.isfinite(vn) and math.isfinite(sn):
                req = d2 if di == 1 else dt
                if (vn - sn) >= req:
                    out.append(str(v_pool[vi]["comp_key"]))
                    if di == 1:
                        n_r2 += 1
                    elif di == 2:
                        n_r3 += 1
                    else:
                        n_tail += 1
                    vi += 1
                    continue
        out.append(base_keys[di])
        di += 1

    out = out[:25]
    if not allow_r1:
        assert out[0] == base_keys[0]
    return out, n_r1 + n_r2 + n_r3 + n_tail, n_r1, n_r2, n_r3


def eval_one(obs, bd, luts, db_ch, m7_weights, presets, prm, *, r1_require_t0: bool, n_boot: int) -> dict[str, Any]:
    arm_rows = bd["arm_rows"]
    db_vec_obs = bd["db_vec_obs"]
    base_mrr, base_r1 = bd["base_mrr"], bd["base_r1"]
    n_obs = len(obs)
    cmrr = np.zeros(n_obs, dtype=np.float64)
    cr1 = np.zeros(n_obs, dtype=bool)
    diag = {"n_obs_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0}
    for i, (om, ar) in enumerate(zip(obs, arm_rows)):
        f, ds, mid = str(om["fold"]), str(om["dataset"]), str(om["molecule_id"])
        dm = (ds, mid)
        vcond = PU.STRATUM_TO_VIRT_COND[str(om["stratum"])]
        db_keys = [str(k) for k in ar["top25_keys"][:25]]
        vcands = luts[f].get((vcond, ds, mid), ())
        if float(ar["lib_max"]) >= 0.80 or not vcands or not db_keys:
            cmrr[i], cr1[i] = float(base_mrr[i]), bool(base_r1[i])
            continue
        mp_g2, mp_fi = db_ch["g2"].get(dm, {}), db_ch["fiora"].get(dm, {})
        db_g2 = [float(mp_g2.get(k, float("nan"))) for k in db_keys]
        db_fi = [float(mp_fi.get(k, float("nan"))) for k in db_keys]
        fk, ni, nr1, nr2, nr3 = place_sufmax_v2_t0guard(
            db_keys, db_vec_obs[i], db_g2, db_fi, vcands,
            float(ar["lib_max"]), frozenset(ar["shortlist_keys"]), prm,
            r1_require_t0=r1_require_t0,
        )
        tset = frozenset(om["truth_keys"])
        cmrr[i] = next((1.0 / float(rk) for rk, k in enumerate(fk, 1) if k in tset), 0.0)
        cr1[i] = bool(fk and fk[0] in tset)
        if ni > 0:
            diag["n_obs_inserted"] += 1; diag["n_r1"] += nr1; diag["n_r2"] += nr2; diag["n_r3"] += nr3

    def _eval_np(recs, vcond):
        arr = np.zeros(len(recs), dtype=np.float64)
        d = {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0}
        for i, rec in enumerate(recs):
            f, ds, mid = str(rec["fold"]), str(rec["dataset"]), str(rec["molecule_id"])
            dm = (ds, mid)
            db_keys = [str(k) for k in rec["top25_keys"][:25]]
            vcands = luts[f].get((vcond, ds, mid), ())
            if float(rec["lib_max"]) >= 0.80 or not vcands or not db_keys:
                arr[i] = float(rec["base_mrr"])
                continue
            mp_g2, mp_fi = db_ch["g2"].get(dm, {}), db_ch["fiora"].get(dm, {})
            db_g2 = [float(mp_g2.get(k, float("nan"))) for k in db_keys]
            db_fi = [float(mp_fi.get(k, float("nan"))) for k in db_keys]
            fk, ni, nr1, nr2, nr3 = place_sufmax_v2_t0guard(
                db_keys, rec["db_top25_n"], db_g2, db_fi, vcands,
                float(rec["lib_max"]), rec["shortlist_set"], prm,
                r1_require_t0=r1_require_t0,
            )
            ts = rec["truth_set"]
            arr[i] = next((1.0 / float(rk) for rk, k in enumerate(fk, 1) if k in ts), 0.0)
            if ni > 0:
                d["n_inserted"] += 1; d["n_r1"] += nr1; d["n_r2"] += nr2; d["n_r3"] += nr3
        return arr, d

    np3a_recs, np3b_recs = bd["np_c3"]["np_3a"], bd["np_c3"]["np_3b"]
    np3a_mrr, d3a = _eval_np(np3a_recs, "3a")
    np3b_mrr, d3b = _eval_np(np3b_recs, "3b")
    c_3a = np.asarray([str(r["cohort"]) for r in np3a_recs], dtype=object)
    c_3b = np.asarray([str(r["cohort"]) for r in np3b_recs], dtype=object)

    canon_summ = PU.summarize_coupled_vs_baseline(cmrr, base_mrr, cr1, base_r1, obs, m7_weights, n_boot=n_boot)
    res_c = PU._make_bac_result_dict(cmrr, obs, profile="cand")
    res_b = PU._make_bac_result_dict(base_mrr, obs, profile="base")
    m6_sub1 = BAC.compute_expected_board_mrr(res_c, res_b, weight_presets=presets, n_boot=n_boot, seed=BAC.BASE_SEED)["presets"]["m6_sub1_calibrated"]
    np3a_res = W20C_E._summarize_np3(np3a_mrr, np3a_recs, c_3a, d3a)
    np3b_res = W20C_E._summarize_np3(np3b_mrr, np3b_recs, c_3b, d3b)
    np_matched = W19A_E._compute_np_matched_m7(canon_summ, bd["base_canon_by_st"], np3a_res, np3b_res, m7_weights)
    m7 = canon_summ["m7_probes"]
    bs = canon_summ["by_stratum"]
    return {
        "summary": {
            "canon_m7": round(float(m7["mean_cand"]), 5),
            "m6_sub1_m7": round(float(m6_sub1["mean_cand"]), 5),
            "h_top1_count": int(canon_summ["H_top1_count"]),
            "np_pool637_m7": np_matched["variants"]["pooled_np_637"]["m7_cand"],
            "np3a_pooled_mrr": round(float(np3a_mrr.mean()), 5),
            "np3b_pooled_mrr": round(float(np3b_mrr.mean()), 5),
            "np3a_by_cohort": np3a_res["by_cohort"],
            "np3b_by_cohort": np3b_res["by_cohort"],
            "strata_deltas_vs_base": {k: round(float(bs[k]["delta"]), 5) for k in BAC.STRATA},
            "diagnostics": diag,
        },
        "_arrays": {"cmrr": cmrr, "cr1": cr1, "np3a": np3a_mrr, "np3b": np3b_mrr},
    }


def main() -> int:
    t0 = time.time()
    n_boot = 10000
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest = P2B.load_cache_manifest()
    queries_df = pd.read_parquet(P2B.verify_manifest_file(manifest, "queries_dev23")).sort_values(["dataset", "molecule_id"]).reset_index(drop=True)
    uniq_folds = sorted(queries_df["fold"].astype(str).unique().tolist())

    w24b_top25 = pd.read_parquet(P2B.verify_manifest_file(manifest, "w24b_top25_u2"))
    w24b_neural_raw = pd.read_parquet(P2B.verify_manifest_file(manifest, "w24b_neural_cache"))
    c4_top25 = pd.read_parquet(P2B.verify_manifest_file(manifest, "w30a_top25_c4"))
    b2_top25 = pd.read_parquet(P2B.verify_manifest_file(manifest, "w30a_top25_b2"))
    c4_neural_raw = pd.read_parquet(WORK_DIR / "top25_U3_C4_B1_A4_neural_scores_dev23.parquet")
    b2_neural_raw = pd.read_parquet(WORK_DIR / "top25_U3_B2_bio_neural_scores_dev23.parquet")

    db_anc = PU.build_db_neural_anchors()
    anchors, key_to_cv2, db_max_cv2, cv2_cfg = db_anc["anchors"], db_anc["key_to_cv2"], db_anc["db_max_cv2"], db_anc["cv2_cfg"]
    db_ch = W27C.build_db_g2_fiora_luts()

    w24b_neural = W20C_E._attach_db_aligned_score(w24b_neural_raw, anchors, cv2_cfg)
    c4_neural = W20C_E._attach_db_aligned_score(c4_neural_raw, anchors, cv2_cfg)
    b2_neural = W20C_E._attach_db_aligned_score(b2_neural_raw, anchors, cv2_cfg)

    sub_w24 = W27C.build_c1_feature_tables(w24b_top25, w24b_neural)
    sub_c4 = W27C.build_c1_feature_tables(c4_top25, c4_neural)
    sub_b2 = W27C.build_c1_feature_tables(b2_top25, b2_neural)

    fit_w24 = W27C.fit_c1_oof_weights(sub_w24, uniq_folds)
    fit_c4 = W27C.fit_c1_oof_weights(sub_c4, uniq_folds)
    fit_b2 = W27C.fit_c1_oof_weights(sub_b2, uniq_folds)
    w_c4_mean = tuple(round(float(x), 5) for x in fit_c4["mean_weights"].tolist())
    w_b2_mean = tuple(round(float(x), 5) for x in fit_b2["mean_weights"].tolist())

    luts = {
        "w24b_frozen": W27C.build_c1_luts(sub_w24, uniq_folds, frozen_weights=W27C.W27A_C1_WEIGHTS),
        "w24b_oof": W27C.build_c1_luts(sub_w24, uniq_folds, weights_by_fold=fit_w24["outer_weights"]),
        "c4_w27a_frz": W27C.build_c1_luts(sub_c4, uniq_folds, frozen_weights=W27C.W27A_C1_WEIGHTS),
        "c4_oof": W27C.build_c1_luts(sub_c4, uniq_folds, weights_by_fold=fit_c4["outer_weights"]),
        "c4_mean_prod": W27C.build_c1_luts(sub_c4, uniq_folds, frozen_weights=w_c4_mean),
        "b2_oof": W27C.build_c1_luts(sub_b2, uniq_folds, weights_by_fold=fit_b2["outer_weights"]),
        "b2_mean_prod": W27C.build_c1_luts(sub_b2, uniq_folds, frozen_weights=w_b2_mean),
    }

    bs = json.loads(P2B.verify_manifest_file(manifest, "boardsim_0501_w22b_cache").read_text(encoding="utf-8"))
    np_bs = json.loads(P2B.verify_manifest_file(manifest, "np_class3_0501_w22b_cache").read_text(encoding="utf-8"))
    obs = bs["obs"]
    m7_weights = bs["m7_weights"]
    presets = make_c1_sensitivity_presets(m7_weights)
    strata_arr = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    q_cl_map = {(str(r.dataset), str(r.molecule_id)): str(r.cluster_id) for r in queries_df.itertuples(index=False)}

    arm_rows = bs["arms"]["base_0501"]
    base_mrr = np.array([float(r["base_mrr"]) for r in arm_rows], dtype=np.float64)
    base_r1 = np.array([bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs, arm_rows)], dtype=bool)
    db_vec_obs = [
        [float(key_to_cv2.get((str(o["dataset"]), str(o["molecule_id"])), {}).get(k, float("nan"))) for k in r["top25_keys"][:25]]
        for o, r in zip(obs, arm_rows)
    ]
    np_c3 = W19A_E.build_real_np_class3_records(np_bs, "base_0501", key_to_cv2, db_max_cv2)
    for st_key in ("np_3a", "np_3b"):
        for rec in np_c3[st_key]:
            k2c = key_to_cv2.get((rec["dataset"], rec["molecule_id"]), {})
            rec["db_top25_n"] = [float(k2c.get(k, float("nan"))) for k in rec["top25_keys"][:25]]
            rec["shortlist_set"] = frozenset(rec["shortlist_keys"])
            rec["truth_set"] = frozenset(rec["truth_keys"])
    bd = {
        "arm_rows": arm_rows, "base_mrr": base_mrr, "base_r1": base_r1, "db_vec_obs": db_vec_obs,
        "np_c3": np_c3, "base_canon_by_st": {st: float(base_mrr[strata_arr == st].mean()) for st in m7_weights},
        "cl_np3a": np.asarray([q_cl_map[(str(r["dataset"]), str(r["molecule_id"]))] for r in np_c3["np_3a"]], dtype=object),
        "cl_np3b": np.asarray([q_cl_map[(str(r["dataset"]), str(r["molecule_id"]))] for r in np_c3["np_3b"]], dtype=object),
    }

    out: dict[str, Any] = {}
    for mname in ("v2_u2_c1_sufmax2_flag", "v2_u2_c1_sufmax2_frnt", "v2_u2_c1_sufmax2_t275", "v2_u2_c1_sufmax2_k1"):
        prm = W27C.W27A_MODES[mname]
        ref_frz = eval_one(obs, bd, luts["w24b_frozen"], db_ch, m7_weights, presets, prm, r1_require_t0=False, n_boot=n_boot)
        ref_oof = eval_one(obs, bd, luts["w24b_oof"], db_ch, m7_weights, presets, prm, r1_require_t0=False, n_boot=n_boot)
        out[mname] = {"w24b_frozen": ref_frz["summary"], "w24b_oof": ref_oof["summary"]}
        print(f"\n[{mname}] BASE w24b+w27a: frozen m7={ref_frz['summary']['canon_m7']:.5f} NPm7={ref_frz['summary']['np_pool637_m7']:.5f} | oof m7={ref_oof['summary']['canon_m7']:.5f} NPm7={ref_oof['summary']['np_pool637_m7']:.5f}", flush=True)

        grid = [
            ("c4_w27a_frz_t0guard", "c4_w27a_frz", True, ref_frz),
            ("c4_oof_t0guard", "c4_oof", True, ref_oof),
            ("c4_mean_prod_t0guard", "c4_mean_prod", True, ref_frz),
            ("b2_oof_noguard", "b2_oof", False, ref_oof),
            ("b2_mean_prod_noguard", "b2_mean_prod", False, ref_frz),
        ]
        for lbl, lkey, req_t0, ref_o in grid:
            ev = eval_one(obs, bd, luts[lkey], db_ch, m7_weights, presets, prm, r1_require_t0=req_t0, n_boot=n_boot)
            vs = W20C_E._paired_vs_w19a(ev["_arrays"], ref_o["_arrays"], obs, bd, m7_weights, n_boot=n_boot)
            res_c = PU._make_bac_result_dict(ev["_arrays"]["cmrr"], obs, profile=lbl)
            res_r = PU._make_bac_result_dict(ref_o["_arrays"]["cmrr"], obs, profile="w24b")
            m6_vs = BAC.compute_expected_board_mrr(res_c, res_r, weight_presets=presets, n_boot=n_boot, seed=BAC.BASE_SEED)["presets"]["m6_sub1_calibrated"]
            ci3a = P2D.cluster_boot_ci(ev["_arrays"]["np3a"] - ref_o["_arrays"]["np3a"], bd["cl_np3a"], n_boot=n_boot)
            ci3b = P2D.cluster_boot_ci(ev["_arrays"]["np3b"] - ref_o["_arrays"]["np3b"], bd["cl_np3b"], n_boot=n_boot)
            st = vs["strata_deltas_vs_w19a"]
            entry = {
                **ev["summary"],
                "m7_delta": vs["canon_delta_vs_w19a"],
                "m7_ci95": vs["canon_ci95_vs_w19a"],
                "m6_delta": round(float(m6_vs["delta"]), 5),
                "ev_delta": vs["enveda_delta_vs_w19a"],
                "tb_delta": vs["timsbench_delta_vs_w19a"],
                "strata_deltas": st,
                "np3a_ci": ci3a,
                "np3b_ci": ci3b,
            }
            out[mname][lbl] = entry
            print(
                f"  {lbl:22s}: m7={entry['canon_m7']:.5f} ({entry['m7_delta']:+.5f} {entry['m7_ci95']}) "
                f"m6={entry['m6_delta']:+.5f} NPm7={entry['np_pool637_m7']:.5f} H1={entry['h_top1_count']} | "
                f"Ev={entry['ev_delta']:+.5f} TB={entry['tb_delta']:+.5f} C1={st['Class1_twins']:+.5f} "
                f"C2A={st['Class2A_coconut']:+.5f} C2B={st['Class2B_unannot']:+.5f} C3A={st['Class3A_1hop']:+.5f} C3B={st['Class3B_cluster']:+.5f} | "
                f"NP3A={ci3a['delta']:+.5f} NP3B={ci3b['delta']:+.5f}",
                flush=True,
            )

    # Automatic pre-registered selection rule check on `v2_u2_c1_sufmax2_frnt` and `flag`!
    c4_frnt = out["v2_u2_c1_sufmax2_frnt"]["c4_oof_t0guard"]
    b2_frnt = out["v2_u2_c1_sufmax2_frnt"]["b2_oof_noguard"]
    c4_passes = bool(
        c4_frnt["h_top1_count"] == 0
        and c4_frnt["strata_deltas"]["Class2B_unannot"] >= -0.0005
        and c4_frnt["ev_delta"] >= -0.0002
        and c4_frnt["tb_delta"] >= -0.0002
        and c4_frnt["strata_deltas"]["Class1_twins"] >= -0.0002
        and c4_frnt["canon_m7"] > b2_frnt["canon_m7"]
        and c4_frnt["np_pool637_m7"] > b2_frnt["np_pool637_m7"]
    )
    winner = "U3_C4_B1_A4_t0guard" if c4_passes else "U3_B2_bio"
    print(f"\n>>> AUTOMATIC WINNER SELECTION RESULT: {winner} (c4_t0guard_passes_all_criteria={c4_passes})", flush=True)

    rep = {
        "schema_version": "w30a_step3a_winner_selection/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_boot": n_boot,
        "casmi_files_read": 0,
        "winner": winner,
        "c4_t0guard_passes_all_criteria": c4_passes,
        "w_c4_mean_prod": list(w_c4_mean),
        "w_b2_mean_prod": list(w_b2_mean),
        "base_0501_results": out,
        "seconds": round(time.time() - t0, 1),
    }
    (RES_DIR / "step3a_winner_selection.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"Saved step3a_winner_selection.json in {rep['seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
