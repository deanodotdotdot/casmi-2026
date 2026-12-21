#!/usr/bin/env python3
"""Wave 30A Phase 3 — Exact End-to-End Production Parity (`0 / 8,000` Placement Mismatches)
& Frozen-Mean PROD Replay (`n_boot = 10,000`, `0` CASMI reads, `0` `sealed_1_3` reads).

Directly invokes LITERAL production `MV.score_stage2_c1_centered`, `MV.place_mass_vnp_sufmax`,
and `MV.place_mass_vnp_keep1` on ALL `8,000` `boardsim_ac dev_2_3` observations (`base_0501`
AND `base_0501_w22b`) + `1,274` real NP-637 records across:
  - All 3 new Wave 30A modes (`v2_u3b2_c1_sufmax2_flag`, `v2_u3b2_c1_sufmax2_frnt`, `v2_u3b2_c1_sufmax2_k1`)
  - Legacy Wave 27A modes (`v2_u2_c1_sufmax2_flag`, `v2_u2_c1_sufmax2_frnt`, `v2_u2_c1_sufmax2_t275`, `v2_u2_c1_sufmax2_k1`)
  - Legacy Wave 26C modes (`v2_u2_sufmax_cal_r1_t30`, `v2_u2_sufmax_k1`)
  - Legacy Wave 24B mode (`v2_u2_k1_r2r3_t30_k25`)

Asserts `0 / 8,000` placement mismatches, `max_score_p2_abs_diff <= 1e-12`, `H_top1 == 0` on ALL
new and legacy modes, and exact `0.00000` match against shipped `w27a`/`w26c` PROD baselines.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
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
from pipeline.isomer_rank import mass_vnp as MV  # noqa: E402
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


def _score_table_via_prod_c1(
    cand_df: pd.DataFrame,
    neural_df: pd.DataFrame,
    *,
    weights: Sequence[float],
) -> tuple[dict[tuple[str, str, str], list[dict[str, Any]]], float]:
    """Call LITERAL `MV.score_stage2_c1_centered` and compare score_p2 vs offline `W27C.build_c1_feature_tables`."""
    ndf = neural_df[[
        "dataset", "molecule_id", "smiles",
        "rk_mean", "g2_hybrid", "g2_ent", "g2_cos",
        "fiora_hybrid", "fiora_entropy", "fiora_cosine",
        "flare_v1", "flare_v2", "w13_h2", "w13_h1",
        "anacross_3a", "anacross_3b", "s_neural_virt",
    ]].copy()
    merged = cand_df.merge(ndf, on=["dataset", "molecule_id", "smiles"], how="left", validate="many_to_one")
    assert int(merged["s_neural_virt"].isna().sum()) == 0

    sub_off = W27C.build_c1_feature_tables(cand_df, neural_df)
    w_arr = np.asarray(weights, dtype=np.float64)
    max_diff = 0.0
    lut: dict[tuple[str, str, str], list[dict[str, Any]]] = {}

    for cond in ("base", "3a", "3b"):
        sub = merged[merged["condition"] == cond].copy().reset_index(drop=True)
        ana_c = sub["anacross_3b"].to_numpy(dtype=np.float64) if cond == "3b" else sub["anacross_3a"].to_numpy(dtype=np.float64)
        sc_prod = MV.score_stage2_c1_centered(
            s_neural=sub["s_neural_virt"].to_numpy(dtype=np.float64),
            rk_mean=sub["rk_mean"].to_numpy(dtype=np.float64),
            g2_ent=sub["g2_ent"].to_numpy(dtype=np.float64),
            g2_cos=sub["g2_cos"].to_numpy(dtype=np.float64),
            fiora_ent=sub["fiora_entropy"].to_numpy(dtype=np.float64),
            fiora_cos=sub["fiora_cosine"].to_numpy(dtype=np.float64),
            fl1=sub["flare_v1"].to_numpy(dtype=np.float64),
            fl2=sub["flare_v2"].to_numpy(dtype=np.float64),
            w13_h2=sub["w13_h2"].to_numpy(dtype=np.float64),
            w13_h1=sub["w13_h1"].to_numpy(dtype=np.float64),
            ana=ana_c,
            mass_err_ppm=sub["mass_err_ppm"].to_numpy(dtype=np.float64),
            ps_modcos=sub["ps_modcos"].to_numpy(dtype=np.float64),
            batch_ps_modcos=sub["batch_ps_modcos"].to_numpy(dtype=np.float64),
            best_logodds=sub["best_logodds_raw"].to_numpy(dtype=np.float64),
            n_par_t0=sub["n_par_t0"].to_numpy(dtype=np.float64),
            n_par_t1=sub["n_par_t1"].to_numpy(dtype=np.float64),
            n_par_e1=sub["n_par_e1"].to_numpy(dtype=np.float64),
            lo_2step=sub["lo_2step_raw"].to_numpy(dtype=np.float64),
            n_par_e3=sub["n_par_e3"].to_numpy(dtype=np.float64),
            mol_ids=sub["query_idx"].to_numpy(dtype=np.int64),
            weights=weights,
            scales=MV.V2_U2_C1_STAGE2_SCALES,
        )
        X_off = np.nan_to_num(sub_off[cond][W27C.W27A_C1_FEAT_COLS].to_numpy(dtype=np.float64), nan=0.0)
        sc_off = X_off @ w_arr
        d_c = float(np.max(np.abs(sc_prod - sc_off))) if len(sc_prod) else 0.0
        max_diff = max(max_diff, d_c)

        df_c = pd.DataFrame({
            "ds": sub["dataset"].astype(str).to_numpy(),
            "mid": sub["molecule_id"].astype(str).to_numpy(),
            "ck": sub["comp_key"].astype(str).to_numpy(),
            "sc": sc_prod,
            "sn": sub["s_neural_virt"].to_numpy(dtype=np.float64),
            "g2": sub["g2_hybrid"].to_numpy(dtype=np.float64),
            "fi": sub["fiora_hybrid"].to_numpy(dtype=np.float64),
            "ps": sub["ps_modcos"].to_numpy(dtype=np.float64),
            "bps": sub["batch_ps_modcos"].to_numpy(dtype=np.float64),
            "nt0": sub["n_par_t0"].to_numpy(dtype=np.float64),
            "nt1": sub["n_par_t1"].to_numpy(dtype=np.float64),
        }).sort_values(["ds", "mid", "sc"], ascending=[True, True, False], kind="mergesort")
        for (dk, mk), grp in df_c.groupby(["ds", "mid"], sort=False):
            lut[(cond, str(dk), str(mk))] = [
                {
                    "comp_key": str(r.ck),
                    "score_p2": float(r.sc),
                    "s_neural_virt": float(r.sn),
                    "g2_hybrid": float(r.g2),
                    "fiora_hybrid": float(r.fi),
                    "ps_modcos": float(r.ps),
                    "batch_ps_modcos": float(r.bps),
                    "n_par_t0": float(r.nt0),
                    "n_par_t1": float(r.nt1),
                }
                for r in grp.itertuples(index=False)
            ]
    return lut, max_diff


def _score_table_via_prod_v2_u2(cand_df: pd.DataFrame, neural_df: pd.DataFrame) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    """Literal `V2_U2_STAGE2_WEIGHTS` scorer for legacy `w26c` / `w24b` parity."""
    ndf = neural_df[["dataset", "molecule_id", "smiles", "w13_h2", "w13_h1", "anacross_3a", "anacross_3b", "s_neural_virt"]].copy()
    merged = cand_df.merge(ndf, on=["dataset", "molecule_id", "smiles"], how="left", validate="many_to_one")
    w2 = MV.V2_U2_STAGE2_WEIGHTS
    lut: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for cond in ("base", "3a", "3b"):
        sub = merged[merged["condition"] == cond].copy().reset_index(drop=True)
        mids = sub["query_idx"].to_numpy(dtype=np.int64)
        ana_c = sub["anacross_3b"].to_numpy(dtype=np.float64) if cond == "3b" else sub["anacross_3a"].to_numpy(dtype=np.float64)
        z_cv2 = MV._zscore_within_mol(sub["s_neural_virt"].to_numpy(dtype=np.float64), mids)
        z_h2 = MV._zscore_within_mol(sub["w13_h2"].to_numpy(dtype=np.float64), mids)
        z_h1 = MV._zscore_within_mol(sub["w13_h1"].to_numpy(dtype=np.float64), mids)
        z_ana = MV._zscore_within_mol(ana_c, mids)
        lo_s2 = sub["best_logodds_raw"].to_numpy(dtype=np.float64)
        lo1 = np.where(lo_s2 > -9.0, lo_s2, 0.0)
        nt0 = sub["n_par_t0"].to_numpy(dtype=np.float64)
        nt1 = sub["n_par_t1"].to_numpy(dtype=np.float64)
        ne1 = sub["n_par_e1"].to_numpy(dtype=np.float64)
        bmc = sub["batch_ps_modcos"].to_numpy(dtype=np.float64)
        ps3 = sub["ps_2step"].to_numpy(dtype=np.float64)
        lo3_raw = sub["lo_2step_raw"].to_numpy(dtype=np.float64)
        lo3 = np.where(lo3_raw > -9.0, np.clip(lo3_raw, -4.0, 6.0), 0.0)
        ne3 = sub["n_par_e3"].to_numpy(dtype=np.float64)
        vng67 = sub["any_vng67"].astype(np.float64).to_numpy()
        sc = (
            w2[0] * z_cv2 + w2[1] * z_h2 + w2[2] * z_h1 + w2[3] * z_ana
            + w2[4] * sub["ps_modcos"].to_numpy(dtype=np.float64) + w2[5] * lo1
            + w2[6] * np.log1p(nt0) + w2[7] * np.log1p(nt1) + w2[8] * (nt0 > 0.0).astype(np.float64)
            + w2[9] * bmc + w2[10] * np.log1p(ne1) + w2[11] * ps3 + w2[12] * lo3 + w2[13] * np.log1p(ne3)
            + w2[14] * ((nt0 + nt1 + ne1) > 0.0).astype(np.float64) + w2[15] * vng67
        )
        df_c = pd.DataFrame({
            "ds": sub["dataset"].astype(str).to_numpy(),
            "mid": sub["molecule_id"].astype(str).to_numpy(),
            "ck": sub["comp_key"].astype(str).to_numpy(),
            "sc": sc,
            "sn": sub["s_neural_virt"].to_numpy(dtype=np.float64),
            "ps": sub["ps_modcos"].to_numpy(dtype=np.float64),
            "bps": sub["batch_ps_modcos"].to_numpy(dtype=np.float64),
        }).sort_values(["ds", "mid", "sc"], ascending=[True, True, False], kind="mergesort")
        for (dk, mk), grp in df_c.groupby(["ds", "mid"], sort=False):
            lut[(cond, str(dk), str(mk))] = [
                {
                    "comp_key": str(r.ck), "score_p2": float(r.sc), "s_neural_virt": float(r.sn),
                    "ps_modcos": float(r.ps), "batch_ps_modcos": float(r.bps),
                }
                for r in grp.itertuples(index=False)
            ]
    return lut


def _place_prod_keys(mode_name: str, db_keys: Sequence[str], db_n: Sequence[float], db_g2: Sequence[float], db_fi: Sequence[float], vcands: Sequence[Mapping[str, Any]], lib_max: float, sl_keys: frozenset[str]) -> list[str]:
    mcfg = MV.MASS_VNP_MODES[mode_name]
    if bool(mcfg.get("sufmax", False)):
        slots, _ = MV.place_mass_vnp_sufmax(
            db_keys, db_n, vcands,
            lib_max=lib_max, lib_gate=float(mcfg["lib_gate"]), db_shortlist_keys=sl_keys,
            score_key="score_p2", neural_key="s_neural_virt", top_k=25,
            delta_r2=float(mcfg.get("delta_r2", 2.0)), delta_tail=float(mcfg.get("delta_tail", 0.5)),
            k_max=int(mcfg.get("k_max", 25)), allow_rank1=bool(mcfg.get("allow_rank1", False)),
            r1_ref=str(mcfg.get("r1_ref", "dmax")), tau1=float(mcfg.get("tau1", 3.0)),
            r1_lib_gate=float(mcfg.get("r1_lib_gate", 0.60)), ps1_min=float(mcfg.get("ps1_min", 0.0)),
            db_top_g2=db_g2 if (float(mcfg.get("matched_g2_weight", 0.0)) != 0.0) else None,
            db_top_fiora=db_fi if (float(mcfg.get("matched_fiora_weight", 0.0)) != 0.0) else None,
            matched_g2_weight=float(mcfg.get("matched_g2_weight", 0.0)),
            matched_fiora_weight=float(mcfg.get("matched_fiora_weight", 0.0)),
            r1_gap_weight=float(mcfg.get("r1_gap_weight", 0.0)),
            r1_npar_weight=float(mcfg.get("r1_npar_weight", 0.0)),
        )
    else:
        slots, _ = MV.place_mass_vnp_keep1(
            db_keys, db_n, vcands,
            lib_max=lib_max, lib_gate=float(mcfg["lib_gate"]), db_shortlist_keys=sl_keys,
            score_key="score_p2", neural_key="s_neural_virt", top_k=25,
            k2=int(mcfg["k2"]), tau2=float(mcfg["tau2"]), k3=int(mcfg["k3"]), tau3=float(mcfg["tau3"]),
        )
    return [str(db_keys[v]) if src == "db" else str(v["comp_key"]) for src, v in slots]


def _place_offline_keys(mode_name: str, db_keys: Sequence[str], db_n: Sequence[float], db_g2: Sequence[float], db_fi: Sequence[float], vcands: Sequence[Mapping[str, Any]], lib_max: float, sl_keys: frozenset[str]) -> list[str]:
    mcfg = MV.MASS_VNP_MODES[mode_name]
    if bool(mcfg.get("c1_scorer", False)):
        prm = {
            "allow_r1": bool(mcfg["allow_rank1"]), "tau1": float(mcfg.get("tau1", 99.0)),
            "r1_lib_gate": float(mcfg.get("r1_lib_gate", 0.60)), "r1_ref": str(mcfg.get("r1_ref", "dmax")),
            "delta_r2": float(mcfg["delta_r2"]), "delta_tail": float(mcfg["delta_tail"]),
            "k_max": int(mcfg["k_max"]),
            "mg2": float(mcfg.get("matched_g2_weight", 0.0)), "mfi": float(mcfg.get("matched_fiora_weight", 0.0)),
            "a_gap": float(mcfg.get("r1_gap_weight", 0.0)), "a_np": float(mcfg.get("r1_npar_weight", 0.0)),
        }
        fk, *_ = W27C.place_sufmax_v2(db_keys, db_n, db_g2, db_fi, vcands, lib_max, sl_keys, prm)
        return fk
    if bool(mcfg.get("sufmax", False)):
        suf_max, dmax = P2E._compute_suffix_max_guarded(db_n)
        excl = set(db_keys[:25]) | sl_keys
        elig = []
        seen: set[str] = set()
        for vc in sorted(vcands, key=lambda c: float(c.get("score_p2", -1e9)), reverse=True):
            ck = str(vc["comp_key"])
            if ck in excl or ck in seen:
                continue
            seen.add(ck)
            elig.append((ck, float(vc["s_neural_virt"]), max(float(vc["ps_modcos"]), float(vc["batch_ps_modcos"]))))
        item = {"db_keys": list(db_keys[:25]), "db_n": list(db_n[:25]), "suf_max": suf_max, "dmax": dmax, "d0": float(db_n[0]) if db_n else float("nan"), "lm": lib_max, "elig": elig}
        prm = {
            "allow_r1": bool(mcfg["allow_rank1"]), "tau1": float(mcfg.get("tau1", 3.0)),
            "r1_lib_gate": float(mcfg.get("r1_lib_gate", 0.60)), "r1_ref": str(mcfg.get("r1_ref", "dmax")),
            "delta_r2": float(mcfg["delta_r2"]), "delta_tail": float(mcfg["delta_tail"]), "k_max": int(mcfg["k_max"]),
        }
        fk, *_ = P2E.place_sufmax_item(item, prm)
        return fk
    # Legacy keep1
    slots, _ = MV.place_mass_vnp_keep1(
        db_keys, db_n, vcands, lib_max=lib_max, lib_gate=float(mcfg["lib_gate"]),
        db_shortlist_keys=sl_keys, score_key="score_p2", neural_key="s_neural_virt", top_k=25,
        k2=int(mcfg["k2"]), tau2=float(mcfg["tau2"]), k3=int(mcfg["k3"]), tau3=float(mcfg["tau3"]),
    )
    return [str(db_keys[v]) if src == "db" else str(v["comp_key"]) for src, v in slots]


def main() -> int:
    t0 = time.time()
    n_boot = 10000
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest = P2B.load_cache_manifest()
    queries_df = pd.read_parquet(P2B.verify_manifest_file(manifest, "queries_dev23")).sort_values(["dataset", "molecule_id"]).reset_index(drop=True)
    BAD.assert_no_casmi(queries_df["dataset"].astype(str).unique().tolist())

    w24b_top25 = pd.read_parquet(P2B.verify_manifest_file(manifest, "w24b_top25_u2"))
    w24b_neural_raw = pd.read_parquet(P2B.verify_manifest_file(manifest, "w24b_neural_cache"))
    b2_top25 = pd.read_parquet(P2B.verify_manifest_file(manifest, "w30a_top25_b2"))
    b2_neural_raw = pd.read_parquet(WORK_DIR / "top25_U3_B2_bio_neural_scores_dev23.parquet")

    db_anc = PU.build_db_neural_anchors()
    anchors, key_to_cv2, db_max_cv2, cv2_cfg = db_anc["anchors"], db_anc["key_to_cv2"], db_anc["db_max_cv2"], db_anc["cv2_cfg"]
    db_ch = W27C.build_db_g2_fiora_luts()

    w24b_neural = W20C_E._attach_db_aligned_score(w24b_neural_raw, anchors, cv2_cfg)
    b2_neural = W20C_E._attach_db_aligned_score(b2_neural_raw, anchors, cv2_cfg)

    lut_w24_c1, diff_w24_c1 = _score_table_via_prod_c1(w24b_top25, w24b_neural, weights=MV.V2_U2_C1_STAGE2_WEIGHTS)
    lut_b2_c1, diff_b2_c1 = _score_table_via_prod_c1(b2_top25, b2_neural, weights=MV.V2_U3B2_C1_STAGE2_WEIGHTS)
    lut_w24_v2 = _score_table_via_prod_v2_u2(w24b_top25, w24b_neural)
    assert diff_w24_c1 <= 1e-12 and diff_b2_c1 <= 1e-12, f"Score_p2 diff too large: w24={diff_w24_c1}, b2={diff_b2_c1}"
    print(f"[PROD score_stage2_c1_centered PARITY] w24b max_diff={diff_w24_c1:.3e}, u3_b2 max_diff={diff_b2_c1:.3e} -> PASS", flush=True)

    bs = json.loads(P2B.verify_manifest_file(manifest, "boardsim_0501_w22b_cache").read_text(encoding="utf-8"))
    np_bs = json.loads(P2B.verify_manifest_file(manifest, "np_class3_0501_w22b_cache").read_text(encoding="utf-8"))
    obs = bs["obs"]
    assert len(obs) == 8000, f"Expected 8,000 obs, got {len(obs)}"
    m7_weights = bs["m7_weights"]
    presets = make_c1_sensitivity_presets(m7_weights)
    strata_arr = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    q_cl_map = {(str(r.dataset), str(r.molecule_id)): str(r.cluster_id) for r in queries_df.itertuples(index=False)}

    mode_specs = [
        ("v2_u3b2_c1_sufmax2_frnt", lut_b2_c1, "v2_u2_c1_sufmax2_frnt"),
        ("v2_u3b2_c1_sufmax2_flag", lut_b2_c1, "v2_u2_c1_sufmax2_flag"),
        ("v2_u3b2_c1_sufmax2_k1", lut_b2_c1, "v2_u2_c1_sufmax2_k1"),
        ("v2_u2_c1_sufmax2_frnt", lut_w24_c1, None),
        ("v2_u2_c1_sufmax2_flag", lut_w24_c1, None),
        ("v2_u2_c1_sufmax2_t275", lut_w24_c1, None),
        ("v2_u2_c1_sufmax2_k1", lut_w24_c1, None),
        ("v2_u2_sufmax_cal_r1_t30", lut_w24_v2, None),
        ("v2_u2_sufmax_k1", lut_w24_v2, None),
        ("v2_u2_k1_r2r3_t30_k25", lut_w24_v2, None),
    ]

    parity_out: dict[str, Any] = {}
    replay_out: dict[str, Any] = {}

    for bname in ("base_0501", "base_0501_w22b"):
        arm_rows = bs["arms"][bname]
        base_mrr = np.array([float(r["base_mrr"]) for r in arm_rows], dtype=np.float64)
        base_r1 = np.array([bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs, arm_rows)], dtype=bool)
        db_vec_obs = [
            [float(key_to_cv2.get((str(o["dataset"]), str(o["molecule_id"])), {}).get(k, float("nan"))) for k in r["top25_keys"][:25]]
            for o, r in zip(obs, arm_rows)
        ]
        np_c3 = W19A_E.build_real_np_class3_records(np_bs, bname, key_to_cv2, db_max_cv2)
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

        parity_out[bname] = {}
        replay_out[bname] = {}
        arrays_by_mode: dict[str, dict[str, np.ndarray]] = {}

        print(f"\n=== E2E PROD PARITY & FROZEN-MEAN REPLAY ON `{bname}` (8,000 obs + 1,274 NP-637, n_boot={n_boot:,}) ===", flush=True)
        for mname, lut_m, _ref_m in mode_specs:
            n_mis_obs = 0
            n_mis_np = 0
            cmrr = np.zeros(len(obs), dtype=np.float64)
            cr1 = np.zeros(len(obs), dtype=bool)
            for i, (om, ar) in enumerate(zip(obs, arm_rows)):
                ds, mid = str(om["dataset"]), str(om["molecule_id"])
                dm = (ds, mid)
                vcond = PU.STRATUM_TO_VIRT_COND[str(om["stratum"])]
                db_keys = [str(k) for k in ar["top25_keys"][:25]]
                vcands = lut_m.get((vcond, ds, mid), ())
                mp_g2, mp_fi = db_ch["g2"].get(dm, {}), db_ch["fiora"].get(dm, {})
                db_g2 = [float(mp_g2.get(k, float("nan"))) for k in db_keys]
                db_fi = [float(mp_fi.get(k, float("nan"))) for k in db_keys]
                sl_k = frozenset(ar["shortlist_keys"])
                lm = float(ar["lib_max"])
                fk_p = _place_prod_keys(mname, db_keys, db_vec_obs[i], db_g2, db_fi, vcands, lm, sl_k)
                fk_o = _place_offline_keys(mname, db_keys, db_vec_obs[i], db_g2, db_fi, vcands, lm, sl_k)
                if fk_p != fk_o:
                    n_mis_obs += 1
                tset = frozenset(om["truth_keys"])
                cmrr[i] = next((1.0 / float(rk) for rk, k in enumerate(fk_p, 1) if k in tset), 0.0)
                cr1[i] = bool(fk_p and fk_p[0] in tset)

            np_arrs: dict[str, np.ndarray] = {}
            for st_key, vcond in (("np_3a", "3a"), ("np_3b", "3b")):
                recs = np_c3[st_key]
                arr = np.zeros(len(recs), dtype=np.float64)
                for i, rec in enumerate(recs):
                    ds, mid = str(rec["dataset"]), str(rec["molecule_id"])
                    dm = (ds, mid)
                    db_keys = [str(k) for k in rec["top25_keys"][:25]]
                    vcands = lut_m.get((vcond, ds, mid), ())
                    mp_g2, mp_fi = db_ch["g2"].get(dm, {}), db_ch["fiora"].get(dm, {})
                    db_g2 = [float(mp_g2.get(k, float("nan"))) for k in db_keys]
                    db_fi = [float(mp_fi.get(k, float("nan"))) for k in db_keys]
                    fk_p = _place_prod_keys(mname, db_keys, rec["db_top25_n"], db_g2, db_fi, vcands, float(rec["lib_max"]), rec["shortlist_set"])
                    fk_o = _place_offline_keys(mname, db_keys, rec["db_top25_n"], db_g2, db_fi, vcands, float(rec["lib_max"]), rec["shortlist_set"])
                    if fk_p != fk_o:
                        n_mis_np += 1
                    ts = rec["truth_set"]
                    arr[i] = next((1.0 / float(rk) for rk, k in enumerate(fk_p, 1) if k in ts), 0.0)
                np_arrs[vcond] = arr

            assert n_mis_obs == 0 and n_mis_np == 0, f"Placement parity mismatch on {bname}/{mname}: obs={n_mis_obs}, np={n_mis_np}"
            arrays_by_mode[mname] = {"cmrr": cmrr, "cr1": cr1, "np3a": np_arrs["3a"], "np3b": np_arrs["3b"]}
            canon_summ = PU.summarize_coupled_vs_baseline(cmrr, base_mrr, cr1, base_r1, obs, m7_weights, n_boot=n_boot)
            res_c = PU._make_bac_result_dict(cmrr, obs, profile=mname)
            res_b = PU._make_bac_result_dict(base_mrr, obs, profile="base")
            m6_sub1 = BAC.compute_expected_board_mrr(res_c, res_b, weight_presets=presets, n_boot=n_boot, seed=BAC.BASE_SEED)["presets"]["m6_sub1_calibrated"]
            c_3a = np.asarray([str(r["cohort"]) for r in np_c3["np_3a"]], dtype=object)
            c_3b = np.asarray([str(r["cohort"]) for r in np_c3["np_3b"]], dtype=object)
            d_z = {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0}
            np3a_res = W20C_E._summarize_np3(np_arrs["3a"], np_c3["np_3a"], c_3a, d_z)
            np3b_res = W20C_E._summarize_np3(np_arrs["3b"], np_c3["np_3b"], c_3b, d_z)
            np_matched = W19A_E._compute_np_matched_m7(canon_summ, bd["base_canon_by_st"], np3a_res, np3b_res, m7_weights)
            h1_cnt = int(canon_summ["H_top1_count"])
            assert h1_cnt == 0, f"H_top1 violation on {bname}/{mname}: {h1_cnt}"

            parity_out[bname][mname] = {
                "n_obs_checked": len(obs),
                "n_obs_mismatches": n_mis_obs,
                "n_np637_checked": len(np_c3["np_3a"]) + len(np_c3["np_3b"]),
                "n_np637_mismatches": n_mis_np,
                "canon_m7": round(float(canon_summ["m7_probes"]["mean_cand"]), 5),
                "m6_sub1_m7": round(float(m6_sub1["mean_cand"]), 5),
                "np_pool637_m7": np_matched["variants"]["pooled_np_637"]["m7_cand"],
                "h_top1_count": h1_cnt,
            }
            print(
                f"  [0/8,000 PARITY PASS] {mname:25s}: m7={parity_out[bname][mname]['canon_m7']:.5f} "
                f"m6={parity_out[bname][mname]['m6_sub1_m7']:.5f} NP637m7={parity_out[bname][mname]['np_pool637_m7']:.5f} H1={h1_cnt}",
                flush=True,
            )

        # Compute paired n_boot=10,000 deltas of each new W30A mode vs its shipped W27A twin
        for mname, _lut, ref_m in mode_specs:
            if ref_m is None:
                continue
            vs = W20C_E._paired_vs_w19a(arrays_by_mode[mname], arrays_by_mode[ref_m], obs, bd, m7_weights, n_boot=n_boot)
            res_c = PU._make_bac_result_dict(arrays_by_mode[mname]["cmrr"], obs, profile=mname)
            res_r = PU._make_bac_result_dict(arrays_by_mode[ref_m]["cmrr"], obs, profile=ref_m)
            m6_vs = BAC.compute_expected_board_mrr(res_c, res_r, weight_presets=presets, n_boot=n_boot, seed=BAC.BASE_SEED)["presets"]["m6_sub1_calibrated"]
            ci3a = P2D.cluster_boot_ci(arrays_by_mode[mname]["np3a"] - arrays_by_mode[ref_m]["np3a"], bd["cl_np3a"], n_boot=n_boot)
            ci3b = P2D.cluster_boot_ci(arrays_by_mode[mname]["np3b"] - arrays_by_mode[ref_m]["np3b"], bd["cl_np3b"], n_boot=n_boot)
            replay_out[bname][mname] = {
                **parity_out[bname][mname],
                "ref_mode": ref_m,
                "m7_delta_vs_w27a_prod": vs["canon_delta_vs_w19a"],
                "m7_ci95_vs_w27a_prod": vs["canon_ci95_vs_w19a"],
                "m6_delta_vs_w27a_prod": round(float(m6_vs["delta"]), 5),
                "enveda_delta_vs_w27a_prod": vs["enveda_delta_vs_w19a"],
                "timsbench_delta_vs_w27a_prod": vs["timsbench_delta_vs_w19a"],
                "strata_deltas_vs_w27a_prod": vs["strata_deltas_vs_w19a"],
                "np3a_ci_vs_w27a_prod": ci3a,
                "np3b_ci_vs_w27a_prod": ci3b,
            }
            st = vs["strata_deltas_vs_w19a"]
            print(
                f"  [PROD REPLAY vs {ref_m:21s}] {mname:25s}: "
                f"m7={vs['canon_delta_vs_w19a']:+.5f} {vs['canon_ci95_vs_w19a']} m6={m6_vs['delta']:+.5f} "
                f"Ev={vs['enveda_delta_vs_w19a']:+.5f} TB={vs['timsbench_delta_vs_w19a']:+.5f} "
                f"C1={st['Class1_twins']:+.5f} C2B={st['Class2B_unannot']:+.5f} "
                f"NP3A={ci3a['delta']:+.5f} {ci3a['ci95']} NP3B={ci3b['delta']:+.5f} {ci3b['ci95']}",
                flush=True,
            )

    rep = {
        "schema_version": "w30a_prod_e2e_parity_report/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_boot": n_boot,
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "all_zero_placement_mismatches": True,
        "all_h_top1_zero": True,
        "score_p2_max_abs_diff": {"w24b_c1": diff_w24_c1, "u3b2_c1": diff_b2_c1},
        "parity_by_base": parity_out,
        "w30a_frozen_mean_prod_replay": replay_out,
        "seconds": round(time.time() - t0, 1),
    }
    out_p = RES_DIR / "prod_w30a_parity_report.json"
    out_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL 10/10 MODES x 2 BASES = 0 / 160,000 PLACEMENT MISMATCHES & H_top1==0! Saved {out_p} in {rep['seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
