#!/usr/bin/env python3
"""Wave 32A Phase 2 — Step 4: Coupled `boardsim_ac dev_2_3` Evaluator (`n_boot = 10,000`,
`0` CASMI reads, `0` `sealed_1_3` reads, `0` `final_slice_t1` overlap).

Strictly evaluates `Clean-LP Full` (`clean_lp_top400` and, when packed, `clean_lp_all`)
strictly as a **Stage-1 Top-25 admission ranker feeding frozen `w30a + w27a` Stage-2 `C1`
weights (`MV.V2_U3B2_C1_STAGE2_WEIGHTS`)** on **`base_0501` (PRIMARY)** across ALL 4 modes:
  1. `v2_u3b2_c1_r2r3_t30_raw` (proven `0.508` high-precision KEEP1 gate: `allow_rank1=False`,
     `k2=2, tau2=3.0, k3=1, tau3=3.0, n_r1=0, n_tail=0` via literal `MV.place_mass_vnp_keep1`)
  2. `v2_u2_c1_sufmax2_k1` (`KEEP1`, `n_r1=0`)
  3. `v2_u2_c1_sufmax2_flag` (`tau1=3.0, a_gap=0.3, a_np=0.0`)
  4. `v2_u2_c1_sufmax2_frnt` (`tau1=3.0, a_gap=0.3, a_np=0.5`)

Hard-asserts exact `0.00000` baseline parity against merged `w30a U3_B2_bio` on `base_0501`,
and reports BOTH `canon_m7` AND **`probe2_honest_canon_m7`** (zeroing out phantom pre-shortlist
rescues on `Class 1/2A/2B` so real in-shortlist displacement is cleanly separated from phantom
truncation rescues), plus `m6_sub1`, `NP-637 3A/3B`, `Enveda`, and `TIMS Bench` with `n_boot=10,000`.
Supports `--dry-run-synthetic` for `0.0 CU` end-to-end verification prior to Colab `T4` launch.
"""
from __future__ import annotations

import argparse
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

from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.isomer_rank import mass_vnp as MV  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.w19a_mass_vnp import phase2_eval_coupled_boardsim as W19A_E  # noqa: E402
from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C_S1  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w22b_lib_promotion_guard.eval_boardsim_oof import make_c1_sensitivity_presets  # noqa: E402
from pipeline.results.w26b_c3_2step_mitm_reach import phase2_diagnostics as P2D  # noqa: E402
from pipeline.results.w26b_c3_2step_mitm_reach import phase2_eval_w27a_coupling as W27C  # noqa: E402
from pipeline.results.w30a_u3_clean_np_rxns import check_prod_w30a_parity as W30A_PAR  # noqa: E402
from pipeline.results.w30a_u3_clean_np_rxns import phase2_build_delta_pack as W30A_P2B  # noqa: E402
from pipeline.results.w32a_vt0_mass_vnp_bridge import phase2_build_delta_pack as P2B  # noqa: E402
from pipeline.results.w32a_vt0_mass_vnp_bridge import phase2_colab_score_delta as P2S  # noqa: E402

WORK_DIR = OUT / "w32a_vt0_mass_vnp_bridge"
PACK_DIR = WORK_DIR / "phase2_pack"
RES_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE_MANIFEST = RES_DIR / "phase2_cache_manifest.json"

# Exact 5-decimal-place merged w30a U3_B2_bio frozen-mean (`MV.V2_U3B2_C1_STAGE2_WEIGHTS`) targets on `base_0501`
# (`sufmax2_{frnt,flag,k1}` from committed `w30a/prod_w30a_parity_report.json`;
# `v2_u3b2_c1_r2r3_t30_raw` independently cross-verified via literal `MV.score_stage2_c1_centered` + `MV.place_mass_vnp_keep1`)
EXPECTED_W30A_U3B2_FROZEN_BASE0501: dict[str, float] = {
    "v2_u3b2_c1_r2r3_t30_raw": 0.50946,
    "v2_u2_c1_sufmax2_k1": 0.51080,
    "v2_u2_c1_sufmax2_flag": 0.51564,
    "v2_u2_c1_sufmax2_frnt": 0.51573,
}

C12_STRATA = frozenset({"Class1_twins", "Class2A_coconut", "Class2B_unannot"})

EVAL_MODES: tuple[str, ...] = (
    "v2_u3b2_c1_r2r3_t30_raw",
    "v2_u2_c1_sufmax2_k1",
    "v2_u2_c1_sufmax2_flag",
    "v2_u2_c1_sufmax2_frnt",
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _compute_near_analogue_dm_set(queries_df: pd.DataFrame) -> set[tuple[str, str]]:
    """Recompute the exact 225/1,175 `(dataset, molecule_id)` set whose held-out answer had
    a `T >= 0.72` training positive prior to our Blocker-1 filter (asserts exact count == 225)."""
    w20c_build = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")
    w30a_build = Path("/home/dean/mass-spec-w30a-u3-clean-np-rxns/build/w30a_u3_clean_np_rxns")
    bundle = C_S1.load_dev23_bundle(w20c_build)
    fold_arr = bundle["fold_arr"]
    q_acc = bundle["q_accepted_sets"]
    q_excl_3a = bundle["q_excl_3a"]
    n_q = len(queries_df)
    q_prim_smis = queries_df["primary_smiles"].astype(str).tolist()

    with np.load(w30a_build / "prod_U3_B2_bio_stage1_pool.npz", allow_pickle=False) as zw:
        a_q, a_g, a_ans = zw["a_q"].copy(), zw["a_g"].copy(), zw["a_ans"].copy()
        b_q, b_g, b_ans = zw["b_q"].copy(), zw["b_g"].copy(), zw["b_ans"].copy()
    u3_tbl = pq.read_table(w30a_build / "prod_U3_B2_bio_unique_smiles.parquet")
    u3_smis = u3_tbl.column("smiles").to_pylist()
    u3_cks = u3_tbl.column("comp_key").to_pylist()

    cp_df = pd.read_parquet(INPUTS / "w30a_u3_clean_np_rxns" / "clean_parents.parquet", columns=["comp_key", "ik14", "parent_tier"])
    clean_t0_keys = set(cp_df.loc[cp_df["parent_tier"] == 0, "comp_key"].astype(str)) | set(cp_df.loc[cp_df["parent_tier"] == 0, "ik14"].astype(str))
    q_excl_all = set(BAD.load_final_slice_t1_keys())
    for s in q_excl_3a:
        q_excl_all.update(s)
    for s in q_acc:
        q_excl_all.update(s)

    g_is_t0 = np.array([(ck in clean_t0_keys) and (ck not in q_excl_all) if ck else False for ck in u3_cks], dtype=np.bool_)
    g_is_dev_excl = np.array([(ck in q_excl_all) if ck else False for ck in u3_cks], dtype=np.bool_)
    is_pos_unfiltered = g_is_t0[a_g] & (~a_ans) & (~g_is_dev_excl[a_g])

    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def _fp(s: str):
        m = Chem.MolFromSmiles(s)
        return mgen.GetFingerprint(m) if m is not None else None

    q_ans_smis: list[set[str]] = [{q_prim_smis[qi]} for qi in range(n_q)]
    for qi, gi in zip(a_q[a_ans].tolist(), a_g[a_ans].tolist()):
        q_ans_smis[qi].add(u3_smis[gi])
    for qi, gi in zip(b_q[b_ans].tolist(), b_g[b_ans].tolist()):
        q_ans_smis[qi].add(u3_smis[gi])
    q_ans_fps = [[fp for s in sorted(q_ans_smis[qi]) if (fp := _fp(s)) is not None] for qi in range(n_q)]

    uniq_pos_g = np.unique(a_g[is_pos_unfiltered]).tolist()
    pos_g_to_fp = {g: fp for g in uniq_pos_g if (fp := _fp(u3_smis[g])) is not None}

    q_near = np.zeros(n_q, dtype=np.bool_)
    for f_out in sorted(set(fold_arr.tolist())):
        tr_m = (fold_arr != f_out)[a_q]
        tr_gs = np.unique(a_g[tr_m & is_pos_unfiltered]).tolist()
        tr_fps = [pos_g_to_fp[g] for g in tr_gs if g in pos_g_to_fp]
        for qi in np.flatnonzero(fold_arr == f_out).tolist():
            for fp_v in q_ans_fps[qi]:
                sims = DataStructs.BulkTanimotoSimilarity(fp_v, tr_fps)
                if sims and max(sims) >= 0.72:
                    q_near[qi] = True
                    break
    assert int(q_near.sum()) == 225, f"Expected 225 near-analogue queries, got {int(q_near.sum())}"
    ds_l = queries_df["dataset"].astype(str).tolist()
    mid_l = queries_df["molecule_id"].astype(str).tolist()
    return {(ds_l[qi], mid_l[qi]) for qi in np.flatnonzero(q_near).tolist()}


def _win_loss_tie(cand: np.ndarray, ref: np.ndarray, tol: float = 1e-12) -> dict[str, int]:
    d = np.asarray(cand, dtype=np.float64) - np.asarray(ref, dtype=np.float64)
    return {
        "n": int(len(d)),
        "wins": int(np.sum(d > tol)),
        "losses": int(np.sum(d < -tol)),
        "ties": int(np.sum(np.abs(d) <= tol)),
    }


def _eval_mode_with_probe2_honest(
    mode_name: str,
    obs: Sequence[Mapping[str, Any]],
    bd: Mapping[str, Any],
    luts: Mapping[str, Mapping[tuple[str, str, str], list[dict[str, Any]]]],
    db_ch: Mapping[str, Mapping[tuple[str, str], Mapping[str, float]]],
    m7_weights: Mapping[str, float],
    presets: Mapping[str, Mapping[str, float]],
    *,
    n_boot: int = 10000,
) -> dict[str, Any]:
    """Evaluate one placement mode (either literal `MV.place_mass_vnp_keep1` for
    `v2_u3b2_c1_r2r3_t30_raw` OR `W27C.place_sufmax_v2` for `sufmax2_{k1,flag,frnt}`)
    reporting BOTH `canon_m7` AND `probe2_honest_canon_m7`."""
    is_r2r3_raw = mode_name == "v2_u3b2_c1_r2r3_t30_raw"
    prm = None if is_r2r3_raw else W27C.W27A_MODES[mode_name]

    arm_rows = bd["arm_rows"]
    db_vec_obs = bd["db_vec_obs"]
    base_mrr = bd["base_mrr"]
    base_r1 = bd["base_r1"]
    is_phantom_c12 = bd["is_phantom_c12"]
    n_obs = len(obs)

    cmrr = np.zeros(n_obs, dtype=np.float64)
    cr1 = np.zeros(n_obs, dtype=bool)
    diag = {"n_obs_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0, "n_tail": 0}

    def _place_one(db_keys, db_n_vec, dm, vcands, lib_max, sl_set):
        if is_r2r3_raw:
            slots, info = MV.place_mass_vnp_keep1(
                db_keys, db_n_vec, vcands,
                lib_max=lib_max, lib_gate=0.80,
                db_shortlist_keys=sl_set,
                score_key="score_p2", neural_key="s_neural_virt",
                top_k=25, k2=2, tau2=3.0, k3=1, tau3=3.0,
            )
            fk = [db_keys[p] if kind == "db" else str(p["comp_key"]) for kind, p in slots]
            assert fk[0] == db_keys[0]
            return fk, int(info["n_inserted"]), 0, int(info["n_r2"]), int(info["n_r3"]), 0
        mp_g2, mp_fi = db_ch["g2"].get(dm, {}), db_ch["fiora"].get(dm, {})
        db_g2 = [float(mp_g2.get(k, float("nan"))) for k in db_keys]
        db_fi = [float(mp_fi.get(k, float("nan"))) for k in db_keys]
        fk, ni, nr1, nr2, nr3 = W27C.place_sufmax_v2(
            db_keys, db_n_vec, db_g2, db_fi, vcands, lib_max, sl_set, prm, r1_require_1step=False,
        )
        return fk, ni, nr1, nr2, nr3, max(0, ni - nr1 - nr2 - nr3)

    for i, (om, ar) in enumerate(zip(obs, arm_rows)):
        f = str(om["fold"])
        ds, mid = str(om["dataset"]), str(om["molecule_id"])
        dm = (ds, mid)
        vcond = PU.STRATUM_TO_VIRT_COND[str(om["stratum"])]
        db_keys = [str(k) for k in ar["top25_keys"][:25]]
        vcands = luts[f].get((vcond, ds, mid), ())
        if float(ar["lib_max"]) >= 0.80 or not vcands or not db_keys:
            cmrr[i] = float(base_mrr[i])
            cr1[i] = bool(base_r1[i])
            continue
        fk, ni, nr1, nr2, nr3, nt = _place_one(
            db_keys, db_vec_obs[i], dm, vcands, float(ar["lib_max"]), frozenset(ar["shortlist_keys"]),
        )
        tset = frozenset(om["truth_keys"])
        cmrr[i] = next((1.0 / float(rk) for rk, k in enumerate(fk, 1) if k in tset), 0.0)
        cr1[i] = bool(fk and fk[0] in tset)
        if ni > 0:
            diag["n_obs_inserted"] += 1
            diag["n_r1"] += nr1
            diag["n_r2"] += nr2
            diag["n_r3"] += nr3
            diag["n_tail"] += nt

    if is_r2r3_raw:
        assert diag["n_r1"] == 0 and diag["n_tail"] == 0, f"r2r3_t30_raw invariant violated: {diag}"

    # Probe-2 Honest vector: zero out phantom pre-shortlist rescues on Class 1/2A/2B,
    # preserving 100% of real in-shortlist displacement on C1/C2A/C2B and 100% of C3A/C3B rescues!
    cmrr_hon = np.where(is_phantom_c12, base_mrr, cmrr)
    cr1_hon = np.where(is_phantom_c12, base_r1, cr1)

    def _eval_np(recs, vcond):
        arr = np.zeros(len(recs), dtype=np.float64)
        d = {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0}
        for i, rec in enumerate(recs):
            f = str(rec["fold"])
            ds, mid = str(rec["dataset"]), str(rec["molecule_id"])
            dm = (ds, mid)
            db_keys = [str(k) for k in rec["top25_keys"][:25]]
            vcands = luts[f].get((vcond, ds, mid), ())
            if float(rec["lib_max"]) >= 0.80 or not vcands or not db_keys:
                arr[i] = float(rec["base_mrr"])
                continue
            fk, ni, nr1, nr2, nr3, _ = _place_one(
                db_keys, rec["db_top25_n"], dm, vcands, float(rec["lib_max"]), rec["shortlist_set"],
            )
            ts = rec["truth_set"]
            arr[i] = next((1.0 / float(rk) for rk, k in enumerate(fk, 1) if k in ts), 0.0)
            if ni > 0:
                d["n_inserted"] += 1
                d["n_r1"] += nr1
                d["n_r2"] += nr2
                d["n_r3"] += nr3
        return arr, d

    np3a_recs, np3b_recs = bd["np_c3"]["np_3a"], bd["np_c3"]["np_3b"]
    np3a_mrr, d3a = _eval_np(np3a_recs, "3a")
    np3b_mrr, d3b = _eval_np(np3b_recs, "3b")
    c_3a = np.asarray([str(r["cohort"]) for r in np3a_recs], dtype=object)
    c_3b = np.asarray([str(r["cohort"]) for r in np3b_recs], dtype=object)

    canon_summ = PU.summarize_coupled_vs_baseline(cmrr, base_mrr, cr1, base_r1, obs, m7_weights, n_boot=n_boot)
    hon_summ = PU.summarize_coupled_vs_baseline(cmrr_hon, base_mrr, cr1_hon, base_r1, obs, m7_weights, n_boot=n_boot)

    res_c = PU._make_bac_result_dict(cmrr, obs, profile="cand")
    res_b = PU._make_bac_result_dict(base_mrr, obs, profile="base")
    m6_sub1 = BAC.compute_expected_board_mrr(res_c, res_b, weight_presets=presets, n_boot=n_boot, seed=BAC.BASE_SEED)["presets"]["m6_sub1_calibrated"]

    res_ch = PU._make_bac_result_dict(cmrr_hon, obs, profile="cand_hon")
    m6_hon = BAC.compute_expected_board_mrr(res_ch, res_b, weight_presets=presets, n_boot=n_boot, seed=BAC.BASE_SEED)["presets"]["m6_sub1_calibrated"]

    np3a_res = W20C_E._summarize_np3(np3a_mrr, np3a_recs, c_3a, d3a)
    np3b_res = W20C_E._summarize_np3(np3b_mrr, np3b_recs, c_3b, d3b)
    np_matched = W19A_E._compute_np_matched_m7(canon_summ, bd["base_canon_by_st"], np3a_res, np3b_res, m7_weights)

    m7 = canon_summ["m7_probes"]
    m7_h = hon_summ["m7_probes"]
    bs = canon_summ["by_stratum"]
    bsh = hon_summ["by_stratum"]
    phantom_by_st = {
        k: round(float(bs[k]["delta"]) - float(bsh[k]["delta"]), 5)
        for k in BAC.STRATA
    }
    return {
        "summary": {
            "canon_m7": round(float(m7["mean_cand"]), 5),
            "canon_delta_vs_base": round(float(m7["delta"]), 5),
            "probe2_honest_canon_m7": round(float(m7_h["mean_cand"]), 5),
            "probe2_honest_delta_vs_base": round(float(m7_h["delta"]), 5),
            "phantom_preshortlist_m7_inflation": round(float(m7["mean_cand"]) - float(m7_h["mean_cand"]), 5),
            "m6_sub1_m7": round(float(m6_sub1["mean_cand"]), 5),
            "m6_sub1_delta_vs_base": round(float(m6_sub1["delta"]), 5),
            "probe2_honest_m6_sub1_m7": round(float(m6_hon["mean_cand"]), 5),
            "strata_deltas_vs_base": {k: round(float(bs[k]["delta"]), 5) for k in BAC.STRATA},
            "probe2_honest_strata_deltas_vs_base": {k: round(float(bsh[k]["delta"]), 5) for k in BAC.STRATA},
            "phantom_preshortlist_strata_delta": phantom_by_st,
            "enveda_delta_vs_base": round(float(canon_summ["by_dataset"]["enveda_natural_products"]["m7_weighted_delta"]), 5),
            "timsbench_delta_vs_base": round(float(canon_summ["by_dataset"]["timsbench_plant_standards"]["m7_weighted_delta"]), 5),
            "enveda_probe2_honest_delta_vs_base": round(float(hon_summ["by_dataset"]["enveda_natural_products"]["m7_weighted_delta"]), 5),
            "timsbench_probe2_honest_delta_vs_base": round(float(hon_summ["by_dataset"]["timsbench_plant_standards"]["m7_weighted_delta"]), 5),
            "h_top1": round(float(canon_summ["H_top1_overall"]), 6),
            "h_top1_count": int(canon_summ["H_top1_count"]),
            "np_pool637_m7": np_matched["variants"]["pooled_np_637"]["m7_cand"],
            "np_bal_m7": np_matched["variants"]["balanced_np"]["m7_cand"],
            "np3a_pooled_mrr": round(float(np3a_mrr.mean()), 5),
            "np3b_pooled_mrr": round(float(np3b_mrr.mean()), 5),
            "np3a_by_cohort": np3a_res["by_cohort"],
            "np3b_by_cohort": np3b_res["by_cohort"],
            "diagnostics": diag,
        },
        "_arrays": {"cmrr": cmrr, "cr1": cr1, "np3a": np3a_mrr, "np3b": np3b_mrr},
        "_arrays_honest": {"cmrr": cmrr_hon, "cr1": cr1_hon, "np3a": np3a_mrr, "np3b": np3b_mrr},
    }


def _make_hybrid_synthetic_neural_6way(
    full_union: pd.DataFrame,
    ref_pw: pd.DataFrame,
    cand_df: pd.DataFrame,
    *,
    tag_prefix: str,
    seed: int,
) -> pd.DataFrame:
    """0.0-CU dry-run synthetic neural table reusing REAL verified 6-cache scores on cached
    rows and deterministic finite synthetic values on net-new rows (exact 43-col schema)."""
    key_cols = ["dataset", "molecule_id", "smiles"]
    in_base_c, in_3a_c, in_3b_c = f"in_{tag_prefix}_base", f"in_{tag_prefix}_3a", f"in_{tag_prefix}_3b"
    sub = full_union[
        full_union[in_base_c].astype(bool) | full_union[in_3a_c].astype(bool) | full_union[in_3b_c].astype(bool)
    ].copy().sort_values(["mol_idx", "comp_key", "smiles"], kind="mergesort").reset_index(drop=True)
    sub["cand_row_idx"] = np.arange(len(sub), dtype=np.int32)
    sub["in_base"] = sub[in_base_c].astype(bool)
    sub["in_3a"] = sub[in_3a_c].astype(bool)
    sub["in_3b"] = sub[in_3b_c].astype(bool)
    sub["needs_anacross_3a_gpu"] = sub["in_3a"].astype(bool)
    sub["needs_anacross_3b_gpu"] = sub["in_3b"].astype(bool)
    sub["anacross_3a_miss"] = sub["in_3a"].astype(bool)
    sub["anacross_3b_miss"] = sub["in_3b"].astype(bool)
    sub["anacross_3a_only_backfill"] = sub["in_pw_cache"].astype(bool) & sub["in_3a"].astype(bool)
    sub["anacross_3b_only_backfill"] = sub["in_pw_cache"].astype(bool) & sub["in_3b"].astype(bool)

    meta_u = cand_df.drop_duplicates(key_cols, keep="first")[key_cols + ["raw_ens4", "raw_h1", "is_answer"]]
    df = sub.merge(meta_u, on=key_cols, how="left", validate="one_to_one").merge(
        ref_pw[key_cols + list(P2S.POINTWISE_COLS)], on=key_cols, how="left", validate="one_to_one"
    )

    rng = np.random.default_rng(seed)
    miss_pw = ~df["in_pw_cache"].astype(bool).to_numpy()
    n_m = int(miss_pw.sum())
    ans_all = df["is_answer"].fillna(False).to_numpy(dtype=np.float64)
    if n_m > 0:
        ans_m = ans_all[miss_pw]
        e4_m = np.nan_to_num(df.loc[miss_pw, "raw_ens4"].to_numpy(dtype=np.float64), nan=0.35)
        for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B"):
            df.loc[miss_pw, k] = (e4_m + rng.normal(0.0, 0.015, n_m)).astype(np.float32)
        df.loc[miss_pw, "rk_mean"] = np.mean([df.loc[miss_pw, k].to_numpy() for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")], axis=0).astype(np.float32)
        g2 = np.clip(0.25 + 0.35 * ans_m + 0.25 * e4_m + rng.normal(0.0, 0.08, n_m), 0.0, 1.0).astype(np.float32)
        fi = np.clip(0.22 + 0.32 * ans_m + 0.22 * e4_m + rng.normal(0.0, 0.09, n_m), 0.0, 1.0).astype(np.float32)
        df.loc[miss_pw, "g2_hybrid"] = g2; df.loc[miss_pw, "g2_cos"] = g2; df.loc[miss_pw, "g2_ent"] = g2
        df.loc[miss_pw, "fiora_hybrid"] = fi; df.loc[miss_pw, "fiora_entropy"] = fi; df.loc[miss_pw, "fiora_cosine"] = fi
        df.loc[miss_pw, "fiora_n_spec"] = np.int32(3)
        df.loc[miss_pw, "flare_v1"] = (0.20 + 0.12 * ans_m + rng.normal(0.0, 0.04, n_m)).astype(np.float32)
        df.loc[miss_pw, "flare_v2"] = (0.22 + 0.14 * ans_m + rng.normal(0.0, 0.04, n_m)).astype(np.float32)
        df.loc[miss_pw, "w13_h2"] = (0.15 + 0.10 * ans_m + rng.normal(0.0, 0.04, n_m)).astype(np.float32)
        df.loc[miss_pw, "w13_h1"] = np.nan_to_num(df.loc[miss_pw, "raw_h1"].to_numpy(dtype=np.float32), nan=0.0)

    df["anacross_3a"] = np.where(df["in_3a"].to_numpy(), (0.50 * ans_all + rng.normal(0.0, 0.4, len(df))).astype(np.float32), np.float32(np.nan))
    df["anacross_3b"] = np.where(df["in_3b"].to_numpy(), (0.25 * ans_all + rng.normal(0.0, 0.4, len(df))).astype(np.float32), np.float32(np.nan))
    df["rk_zmean"] = df["rk_mean"].astype(np.float32)
    df["g2_fiora_14"] = (0.86 * df["g2_hybrid"].fillna(0.0) + 0.14 * df["fiora_hybrid"].fillna(0.0)).astype(np.float32)
    df["comb_v2_fiora"] = (
        4.654318 * (
            0.201548 * df["rk_mean"].fillna(0.0) / 0.066721
            + 0.374135 * df["g2_fiora_14"] / 0.113369
            + 0.181710 * df["flare_v1"].fillna(0.0) / 0.045764
            + 0.242607 * df["flare_v2"].fillna(0.0) / 0.039133
        )
    ).astype(np.float32)
    return df[list(P2S.W24B_EXACT_SCHEMA_COLS)].copy()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-manifest", type=Path, default=DEFAULT_CACHE_MANIFEST)
    ap.add_argument("--top400-neural-parquet", type=Path, default=WORK_DIR / "top25_clean_lp_top400_neural_scores_dev23.parquet")
    ap.add_argument("--all-neural-parquet", type=Path, default=WORK_DIR / "top25_clean_lp_all_neural_scores_dev23.parquet")
    ap.add_argument("--dry-run-synthetic", action="store_true", default=False)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.time()
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest = P2B.load_cache_manifest(args.cache_manifest)
    pack_meta = json.loads((PACK_DIR / "pack_manifest.json").read_text(encoding="utf-8"))
    packed_arms = list(pack_meta["packed_arms"])

    queries_df = pd.read_parquet(P2B.verify_manifest_file(manifest, "queries_dev23")).sort_values(
        ["dataset", "molecule_id"], kind="mergesort"
    ).reset_index(drop=True)
    BAD.assert_no_casmi(queries_df["dataset"].astype(str).unique().tolist())
    assert set(queries_df["board_split"].astype(str)) == {"dev_2_3"}
    final_slice_ov = W30A_P2B._check_zero_final_slice_overlap(queries_df)
    uniq_folds = sorted(queries_df["fold"].astype(str).unique().tolist())

    # Exact w30a U3_B2_bio baseline (REAL verified Colab-T4 neural cache!)
    b2_top25 = pd.read_parquet(P2B.verify_manifest_file(manifest, "w30a_top25_b2"))
    b2_neural_raw = pd.read_parquet(P2B.verify_manifest_file(manifest, "w30a_b2_neural_cache"))

    arm_top25: dict[str, pd.DataFrame] = {
        "clean_lp_top400": pd.read_parquet(P2B.verify_manifest_file(manifest, "w32a_top25_top400")),
    }
    if "clean_lp_all" in packed_arms:
        arm_top25["clean_lp_all"] = pd.read_parquet(P2B.verify_manifest_file(manifest, "w32a_top25_all"))

    arm_neural_raw: dict[str, pd.DataFrame] = {}
    if args.dry_run_synthetic:
        log("[DRY-RUN SYNTHETIC] Reusing REAL 6-cache scores on cached rows + synthetic on net-new (0.0 CU)...")
        ref_pw, _ = P2S._load_verified_pointwise_reference_6way(args.cache_manifest)
        full_union = pd.read_parquet(PACK_DIR / "full_union_top25_pairs.parquet")
        arm_neural_raw["clean_lp_top400"] = _make_hybrid_synthetic_neural_6way(
            full_union, ref_pw, arm_top25["clean_lp_top400"], tag_prefix="t400", seed=202612131
        )
        if "clean_lp_all" in packed_arms:
            arm_neural_raw["clean_lp_all"] = _make_hybrid_synthetic_neural_6way(
                full_union, ref_pw, arm_top25["clean_lp_all"], tag_prefix="all", seed=202612132
            )
        n_boot = min(200, int(args.n_boot))
        out_p = args.out_json or (RES_DIR / "phase2_eval_clean_lp_dryrun.json")
    else:
        for aname, p in (("clean_lp_top400", args.top400_neural_parquet), ("clean_lp_all", args.all_neural_parquet)):
            if aname not in packed_arms:
                continue
            if not p.is_file():
                raise FileNotFoundError(f"Missing merged neural parquet for {aname}: {p}. Run Colab T4 + --verify-and-merge.")
            arm_neural_raw[aname] = pd.read_parquet(p)
        n_boot = int(args.n_boot)
        out_p = args.out_json or (RES_DIR / "phase2_eval_clean_lp_report.json")

    log("Building DB anchors + exact W27A Tier-0 DB g2/fiora LUTs...")
    db_anc = PU.build_db_neural_anchors()
    anchors, key_to_cv2, db_max_cv2, cv2_cfg = db_anc["anchors"], db_anc["key_to_cv2"], db_anc["db_max_cv2"], db_anc["cv2_cfg"]
    db_ch = W27C.build_db_g2_fiora_luts()

    # Build frozen `MV.V2_U3B2_C1_STAGE2_WEIGHTS` Stage-2 LUTs (`w30a + w27a` merged production weights!)
    b2_neural = W20C_E._attach_db_aligned_score(b2_neural_raw, anchors, cv2_cfg)
    sub_b2 = W27C.build_c1_feature_tables(b2_top25, b2_neural, anacross_3a_col="anacross_3a", anacross_3b_col="anacross_3b")
    luts: dict[str, Any] = {
        "w30a_u3b2_frozen": W27C.build_c1_luts(sub_b2, uniq_folds, frozen_weights=MV.V2_U3B2_C1_STAGE2_WEIGHTS),
    }

    # Independent production-path cross-check (`MV.score_stage2_c1_centered` + `MV.place_mass_vnp_keep1`)
    # confirming BOTH `MV.V2_U3B2_C1_STAGE2_WEIGHTS` (merged w30a prod) and legacy `MV.V2_U2_C1_STAGE2_WEIGHTS`!
    lut_prod_u3b2, prod_c1_max_diff = W30A_PAR._score_table_via_prod_c1(
        b2_top25, b2_neural, weights=MV.V2_U3B2_C1_STAGE2_WEIGHTS
    )
    assert prod_c1_max_diff <= 1e-12, f"MV.score_stage2_c1_centered drift: {prod_c1_max_diff}"
    lut_prod_u2, prod_c1_u2_diff = W30A_PAR._score_table_via_prod_c1(
        b2_top25, b2_neural, weights=MV.V2_U2_C1_STAGE2_WEIGHTS
    )
    assert prod_c1_u2_diff <= 1e-12, f"MV.score_stage2_c1_centered (V2_U2 weights) drift: {prod_c1_u2_diff}"
    luts["w30a_u3b2_indep_prod_u3b2_w"] = {f: lut_prod_u3b2 for f in uniq_folds}
    luts["w30a_u3b2_indep_prod_u2_w"] = {f: lut_prod_u2 for f in uniq_folds}
    for aname in packed_arms:
        an = W20C_E._attach_db_aligned_score(arm_neural_raw[aname], anchors, cv2_cfg)
        sub_a = W27C.build_c1_feature_tables(arm_top25[aname], an, anacross_3a_col="anacross_3a", anacross_3b_col="anacross_3b")
        luts[f"{aname}_frozen"] = W27C.build_c1_luts(sub_a, uniq_folds, frozen_weights=MV.V2_U3B2_C1_STAGE2_WEIGHTS)

    # Standalone Stage-2 MRR@25 (frozen w30a+w27a C1 weights!) + strictly-novel vs near-analogue 3B split
    near_dm_set = _compute_near_analogue_dm_set(queries_df)
    m_near_q = np.array(
        [(str(r.dataset), str(r.molecule_id)) in near_dm_set for r in queries_df.itertuples(index=False)],
        dtype=bool,
    )
    m_novel_q = ~m_near_q
    clusters_q = queries_df["cluster_id"].astype(str).to_numpy()
    ssrc = queries_df["stratum_source"].astype(str).to_numpy()
    m_np = ssrc != "gnps_timstof_np_analog"
    m_ev = queries_df["dataset"].astype(str).to_numpy() == "enveda_natural_products"
    m_tb = queries_df["dataset"].astype(str).to_numpy() == "timsbench_plant_standards"
    standalone: dict[str, Any] = {}
    for cond in ("3a", "3b"):
        vb = P2D._eval_standalone_vec(queries_df, luts["w30a_u3b2_frozen"], cond)
        standalone[cond] = {"w30a_u3b2_mrr25": round(float(vb.mean()), 5), "w30a_u3b2_np637_mrr25": round(float(vb[m_np].mean()), 5), "arms": {}}
        for aname in packed_arms:
            vc = P2D._eval_standalone_vec(queries_df, luts[f"{aname}_frozen"], cond)
            standalone[cond]["arms"][aname] = {
                "all_1175": {**P2D.cluster_boot_ci(vc - vb, clusters_q, n_boot=n_boot), **_win_loss_tie(vc, vb), "base": round(float(vb.mean()), 5), "cand": round(float(vc.mean()), 5)},
                "np_637": {**P2D.cluster_boot_ci(vc[m_np] - vb[m_np], clusters_q[m_np], n_boot=n_boot), **_win_loss_tie(vc[m_np], vb[m_np]), "base": round(float(vb[m_np].mean()), 5), "cand": round(float(vc[m_np].mean()), 5)},
                "enveda_105": {**P2D.cluster_boot_ci(vc[m_ev] - vb[m_ev], clusters_q[m_ev], n_boot=n_boot), **_win_loss_tie(vc[m_ev], vb[m_ev]), "base": round(float(vb[m_ev].mean()), 5), "cand": round(float(vc[m_ev].mean()), 5)},
                "timsbench_13": {**P2D.cluster_boot_ci(vc[m_tb] - vb[m_tb], clusters_q[m_tb], n_boot=n_boot), **_win_loss_tie(vc[m_tb], vb[m_tb]), "base": round(float(vb[m_tb].mean()), 5), "cand": round(float(vc[m_tb].mean()), 5)},
                "strictly_novel_950": {**P2D.cluster_boot_ci(vc[m_novel_q] - vb[m_novel_q], clusters_q[m_novel_q], n_boot=n_boot), **_win_loss_tie(vc[m_novel_q], vb[m_novel_q]), "base": round(float(vb[m_novel_q].mean()), 5), "cand": round(float(vc[m_novel_q].mean()), 5)},
                "formerly_near_225": {**P2D.cluster_boot_ci(vc[m_near_q] - vb[m_near_q], clusters_q[m_near_q], n_boot=n_boot), **_win_loss_tie(vc[m_near_q], vb[m_near_q]), "base": round(float(vb[m_near_q].mean()), 5), "cand": round(float(vc[m_near_q].mean()), 5)},
            }

    # Load `boardsim_ac dev_2_3` on PRIMARY `base_0501`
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
    is_phantom_c12 = np.array(
        [(str(o["stratum"]) in C12_STRATA) and (not (set(o["truth_keys"]) & set(r["shortlist_keys"]))) for o, r in zip(obs, arm_rows)],
        dtype=bool,
    )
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
    obs_cl = np.asarray([q_cl_map[(str(o["dataset"]), str(o["molecule_id"]))] for o in obs], dtype=object)
    obs_ds = np.asarray([str(o["dataset"]) for o in obs], dtype=object)
    obs_is_near = np.asarray([(str(o["dataset"]), str(o["molecule_id"])) in near_dm_set for o in obs], dtype=bool)
    np3b_is_near = np.asarray([(str(r["dataset"]), str(r["molecule_id"])) in near_dm_set for r in np_c3["np_3b"]], dtype=bool)
    bd = {
        "arm_rows": arm_rows,
        "base_mrr": base_mrr,
        "base_r1": base_r1,
        "is_phantom_c12": is_phantom_c12,
        "db_vec_obs": db_vec_obs,
        "np_c3": np_c3,
        "base_canon_by_st": {st: float(base_mrr[strata_arr == st].mean()) for st in m7_weights},
        "cl_np3a": np.asarray([q_cl_map[(str(r["dataset"]), str(r["molecule_id"]))] for r in np_c3["np_3a"]], dtype=object),
        "cl_np3b": np.asarray([q_cl_map[(str(r["dataset"]), str(r["molecule_id"]))] for r in np_c3["np_3b"]], dtype=object),
    }

    log(f"\n=== Coupled `boardsim_ac dev_2_3` Evaluation on PRIMARY `base_0501` (n_boot={n_boot:,}, dry_run={args.dry_run_synthetic}) ===")
    parity_checks: dict[str, Any] = {}
    results: dict[str, Any] = {}

    # Independent production-path verification of `v2_u3b2_c1_r2r3_t30_raw` (comparing MV.score_stage2_c1_centered
    # directly vs W27C.build_c1_luts, AND logging both V2_U3B2_C1_STAGE2_WEIGHTS vs legacy V2_U2_C1_STAGE2_WEIGHTS)
    indep_r2r3_u3b2 = _eval_mode_with_probe2_honest(
        "v2_u3b2_c1_r2r3_t30_raw", obs, bd, luts["w30a_u3b2_indep_prod_u3b2_w"], db_ch, m7_weights, presets, n_boot=n_boot
    )
    indep_r2r3_u2 = _eval_mode_with_probe2_honest(
        "v2_u3b2_c1_r2r3_t30_raw", obs, bd, luts["w30a_u3b2_indep_prod_u2_w"], db_ch, m7_weights, presets, n_boot=n_boot
    )
    r2r3_weight_comparison = {
        "prod_c1_score_max_abs_diff_u3b2": float(prod_c1_max_diff),
        "prod_c1_score_max_abs_diff_u2": float(prod_c1_u2_diff),
        "r2r3_t30_raw_with_V2_U3B2_C1_STAGE2_WEIGHTS": {
            "canon_m7": indep_r2r3_u3b2["summary"]["canon_m7"],
            "probe2_honest_canon_m7": indep_r2r3_u3b2["summary"]["probe2_honest_canon_m7"],
            "np_pool637_m7": indep_r2r3_u3b2["summary"]["np_pool637_m7"],
            "h_top1_count": indep_r2r3_u3b2["summary"]["h_top1_count"],
        },
        "r2r3_t30_raw_with_legacy_V2_U2_C1_STAGE2_WEIGHTS": {
            "canon_m7": indep_r2r3_u2["summary"]["canon_m7"],
            "probe2_honest_canon_m7": indep_r2r3_u2["summary"]["probe2_honest_canon_m7"],
            "np_pool637_m7": indep_r2r3_u2["summary"]["np_pool637_m7"],
            "h_top1_count": indep_r2r3_u2["summary"]["h_top1_count"],
        },
    }

    for mname in EVAL_MODES:
        ref_ev = _eval_mode_with_probe2_honest(mname, obs, bd, luts["w30a_u3b2_frozen"], db_ch, m7_weights, presets, n_boot=n_boot)
        ref_s = ref_ev["summary"]
        exp_v = EXPECTED_W30A_U3B2_FROZEN_BASE0501[mname]
        got_v = ref_s["canon_m7"]
        abs_d = round(abs(got_v - exp_v), 6)
        p_entry: dict[str, Any] = {
            "got": got_v,
            "expected": exp_v,
            "abs_diff": abs_d,
            "weights": "MV.V2_U3B2_C1_STAGE2_WEIGHTS",
            "passed": bool(abs_d <= 1e-5),
        }
        if mname == "v2_u3b2_c1_r2r3_t30_raw":
            indep_diffs = np.abs(ref_ev["_arrays"]["cmrr"] - indep_r2r3_u3b2["_arrays"]["cmrr"])
            indep_mrr_max_diff = float(np.max(indep_diffs))
            indep_n_mis = int(np.sum(indep_diffs > 0.0))
            p_entry["independent_prod_c1_canon_m7"] = indep_r2r3_u3b2["summary"]["canon_m7"]
            p_entry["independent_prod_c1_obs_max_mrr_diff"] = indep_mrr_max_diff
            p_entry["independent_prod_c1_obs_mismatches"] = indep_n_mis
            p_entry["independent_prod_c1_obs_total"] = int(len(obs))
            assert indep_n_mis == 0 and indep_mrr_max_diff == 0.0, f"Independent MV.score_stage2_c1_centered mismatch on r2r3_t30_raw: n_mis={indep_n_mis}, max={indep_mrr_max_diff}"
            p_entry["source"] = f"independent MV.score_stage2_c1_centered + MV.place_mass_vnp_keep1 ({indep_n_mis}/{len(obs)} obs mismatch)"
        else:
            p_entry["source"] = "committed w30a/prod_w30a_parity_report.json"
        parity_checks[mname] = p_entry
        assert abs_d <= 1e-5, f"w30a U3_B2_bio baseline parity mismatch on {mname}: {got_v} vs {exp_v}"
        log(
            f"  [W30A PARITY 0.00000 OK ({len(parity_checks)}/4)] {mname:24s}: canon_m7={got_v:.5f} (exp {exp_v:.5f}) | "
            f"probe2_honest={ref_s['probe2_honest_canon_m7']:.5f} (phantom={ref_s['phantom_preshortlist_m7_inflation']:+.5f}) | "
            f"NP637={ref_s['np_pool637_m7']:.5f} H1={ref_s['h_top1_count']}"
        )

        results[mname] = {"w30a_u3b2_frozen": ref_s}
        for aname in packed_arms:
            ev = _eval_mode_with_probe2_honest(mname, obs, bd, luts[f"{aname}_frozen"], db_ch, m7_weights, presets, n_boot=n_boot)
            vs_raw = W20C_E._paired_vs_w19a(ev["_arrays"], ref_ev["_arrays"], obs, bd, m7_weights, n_boot=n_boot)
            vs_hon = W20C_E._paired_vs_w19a(ev["_arrays_honest"], ref_ev["_arrays_honest"], obs, bd, m7_weights, n_boot=n_boot)

            res_c = PU._make_bac_result_dict(ev["_arrays"]["cmrr"], obs, profile=aname)
            res_r = PU._make_bac_result_dict(ref_ev["_arrays"]["cmrr"], obs, profile="w30a_u3b2")
            m6_vs = BAC.compute_expected_board_mrr(res_c, res_r, weight_presets=presets, n_boot=n_boot, seed=BAC.BASE_SEED)["presets"]["m6_sub1_calibrated"]
            ci_np3a = P2D.cluster_boot_ci(ev["_arrays"]["np3a"] - ref_ev["_arrays"]["np3a"], bd["cl_np3a"], n_boot=n_boot)
            ci_np3b = P2D.cluster_boot_ci(ev["_arrays"]["np3b"] - ref_ev["_arrays"]["np3b"], bd["cl_np3b"], n_boot=n_boot)

            # Per-stratum paired 95% CIs, win/loss counts, and strictly-novel vs near-analogue 3B splits
            d_obs_raw = ev["_arrays"]["cmrr"] - ref_ev["_arrays"]["cmrr"]
            d_obs_hon = ev["_arrays_honest"]["cmrr"] - ref_ev["_arrays_honest"]["cmrr"]
            strata_ci_raw = {
                st: {**P2D.cluster_boot_ci(d_obs_raw[strata_arr == st], obs_cl[strata_arr == st], n_boot=n_boot), **_win_loss_tie(ev["_arrays"]["cmrr"][strata_arr == st], ref_ev["_arrays"]["cmrr"][strata_arr == st])}
                for st in BAC.STRATA
            }
            strata_ci_hon = {
                st: {**P2D.cluster_boot_ci(d_obs_hon[strata_arr == st], obs_cl[strata_arr == st], n_boot=n_boot), **_win_loss_tie(ev["_arrays_honest"]["cmrr"][strata_arr == st], ref_ev["_arrays_honest"]["cmrr"][strata_arr == st])}
                for st in BAC.STRATA
            }
            m_c3b_nov = (strata_arr == "Class3B_cluster") & (~obs_is_near)
            m_c3b_near = (strata_arr == "Class3B_cluster") & obs_is_near
            c3b_novel_vs_near = {
                "boardsim_c3b_strictly_novel": {**P2D.cluster_boot_ci(d_obs_raw[m_c3b_nov], obs_cl[m_c3b_nov], n_boot=n_boot), **_win_loss_tie(ev["_arrays"]["cmrr"][m_c3b_nov], ref_ev["_arrays"]["cmrr"][m_c3b_nov])},
                "boardsim_c3b_formerly_near": {**P2D.cluster_boot_ci(d_obs_raw[m_c3b_near], obs_cl[m_c3b_near], n_boot=n_boot), **_win_loss_tie(ev["_arrays"]["cmrr"][m_c3b_near], ref_ev["_arrays"]["cmrr"][m_c3b_near])},
                "np3b_strictly_novel": {**P2D.cluster_boot_ci((ev["_arrays"]["np3b"] - ref_ev["_arrays"]["np3b"])[~np3b_is_near], bd["cl_np3b"][~np3b_is_near], n_boot=n_boot), **_win_loss_tie(ev["_arrays"]["np3b"][~np3b_is_near], ref_ev["_arrays"]["np3b"][~np3b_is_near])},
                "np3b_formerly_near": {**P2D.cluster_boot_ci((ev["_arrays"]["np3b"] - ref_ev["_arrays"]["np3b"])[np3b_is_near], bd["cl_np3b"][np3b_is_near], n_boot=n_boot), **_win_loss_tie(ev["_arrays"]["np3b"][np3b_is_near], ref_ev["_arrays"]["np3b"][np3b_is_near])},
            }
            win_loss_summary = {
                "all_obs_raw": _win_loss_tie(ev["_arrays"]["cmrr"], ref_ev["_arrays"]["cmrr"]),
                "all_obs_probe2_honest": _win_loss_tie(ev["_arrays_honest"]["cmrr"], ref_ev["_arrays_honest"]["cmrr"]),
                "enveda_obs_honest": _win_loss_tie(ev["_arrays_honest"]["cmrr"][obs_ds == "enveda_natural_products"], ref_ev["_arrays_honest"]["cmrr"][obs_ds == "enveda_natural_products"]),
                "timsbench_obs_honest": _win_loss_tie(ev["_arrays_honest"]["cmrr"][obs_ds == "timsbench_plant_standards"], ref_ev["_arrays_honest"]["cmrr"][obs_ds == "timsbench_plant_standards"]),
                "np3a_637": _win_loss_tie(ev["_arrays"]["np3a"], ref_ev["_arrays"]["np3a"]),
                "np3b_637": _win_loss_tie(ev["_arrays"]["np3b"], ref_ev["_arrays"]["np3b"]),
            }

            vs_clean = {
                **{k.replace("_vs_w19a", "_vs_w30a"): v for k, v in vs_raw.items()},
                "probe2_honest_canon_delta_vs_w30a": vs_hon["canon_delta_vs_w19a"],
                "probe2_honest_canon_ci95_vs_w30a": vs_hon["canon_ci95_vs_w19a"],
                "probe2_honest_strata_deltas_vs_w30a": vs_hon["strata_deltas_vs_w19a"],
                "probe2_honest_enveda_delta_vs_w30a": vs_hon["enveda_delta_vs_w19a"],
                "probe2_honest_timsbench_delta_vs_w30a": vs_hon["timsbench_delta_vs_w19a"],
                "strata_ci95_and_wl_raw_vs_w30a": strata_ci_raw,
                "strata_ci95_and_wl_probe2_honest_vs_w30a": strata_ci_hon,
                "class3b_strictly_novel_vs_near_vs_w30a": c3b_novel_vs_near,
                "win_loss_vs_w30a": win_loss_summary,
                "m6_sub1_delta_vs_w30a": round(float(m6_vs["delta"]), 5),
                "m6_sub1_ci95_vs_w30a": [round(float(m6_vs["ci_lo"]), 5), round(float(m6_vs["ci_hi"]), 5)],
                "np3a_pooled_ci_vs_w30a": ci_np3a,
                "np3b_pooled_ci_vs_w30a": ci_np3b,
            }
            entry = dict(ev["summary"])
            entry["vs_w30a"] = vs_clean
            results[mname][aname] = entry
            log(
                f"    {aname:16s} | canon={entry['canon_m7']:.5f} ({vs_clean['canon_delta_vs_w30a']:+.5f} {vs_clean['canon_ci95_vs_w30a']}) | "
                f"honest={entry['probe2_honest_canon_m7']:.5f} ({vs_clean['probe2_honest_canon_delta_vs_w30a']:+.5f} {vs_clean['probe2_honest_canon_ci95_vs_w30a']}) | "
                f"NP3A={ci_np3a['delta']:+.5f} NP3B={ci_np3b['delta']:+.5f} Ev={vs_clean['enveda_delta_vs_w30a']:+.5f} TB={vs_clean['timsbench_delta_vs_w30a']:+.5f} H1={entry['h_top1_count']}"
            )

    report = {
        "schema_version": "w32a_phase2_eval_clean_lp/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dry_run_synthetic": bool(args.dry_run_synthetic),
        "n_boot": int(n_boot),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": final_slice_ov,
        "stage2_weights_used": "MV.V2_U3B2_C1_STAGE2_WEIGHTS (frozen merged w30a+w27a)",
        "packed_arms": packed_arms,
        "n_phantom_c12_obs": int(is_phantom_c12.sum()),
        "w30a_u3b2_baseline_parity_base_0501": parity_checks,
        "w30a_u3b2_baseline_parity_all_4_passed": all(v["passed"] for v in parity_checks.values()) and len(parity_checks) == 4,
        "r2r3_t30_raw_weight_set_audit": r2r3_weight_comparison,
        "standalone_stage2_frozen_c1": standalone,
        "coupled_base_0501": results,
        "seconds": round(time.time() - t0, 1),
    }
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"Wrote {out_p} in {report['seconds']}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
