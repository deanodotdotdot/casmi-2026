#!/usr/bin/env python3
"""Wave 27A Step 1: Production-Interface Audit, Exact W26C Baseline Parity,
and Deep Error X-Ray on the +0.03059 Oracle Headroom (Virtual Ranking + Virtual-vs-DB Placement).

Zero GPU (0.0 CU), zero CASMI reads, zero `sealed_1_3` reads, zero `final_slice_t1` overlap.
"""
from __future__ import annotations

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
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.evaluation.orthogonal_scorecard import DEV_DATASET_HASHES, DEV_FOLDS, KEY_COLS  # noqa: E402
from pipeline.fiora_timstof.prod_scorer import blend_fiora_into_glacier_slot  # noqa: E402
from pipeline.isomer_rank import combiner as rank_combiner  # noqa: E402
from pipeline.isomer_rank import scorers as rank_scorers  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.orth_anacross import prod_scorer as PS  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.results.w15_ma1a_combiner_v2.eval_ma1a_combiner_v2 import _zscore_per_mol  # noqa: E402
from pipeline.results.w18_c2a_full16_w13c1.eval_up16_pooling import (  # noqa: E402
    PoolPolicy,
    pool_per_scan_scores,
    reconstruct_anacross_per_scan,
)
from pipeline.results.w19a_mass_vnp import phase2_eval_coupled_boardsim as W19A_E  # noqa: E402
from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w24b_u2_tier01_rxns import phase2_build_delta_pool as P2B  # noqa: E402
from pipeline.results.w24b_u2_tier01_rxns import phase2_eval_coupled_boardsim as W24B_E  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step1_oracle_and_diagnostics as W26C_S1  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step2_family_sweep_oof as W26C_S2  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step2b_twoptr_and_adaptive_oof as W26C_S2B  # noqa: E402
from pipeline.subformula_ranker import scorer as SR_SCORER  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
W24B_BUILD = Path("/home/dean/mass-spec-w24b-u2-tier01-rxns/build/w24b_u2_tier01_rxns")
W24B_TOP25_PQ = W24B_BUILD / f"top25_{P2B.CONFIG_NAME}_dev23.parquet"
W24B_NEURAL_PQ = W24B_BUILD / "top25_neural_scores_dev23.parquet"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_rich_db_channel_luts() -> dict[str, Any]:
    """Load ALL DB-side shortlist channels matching exact 0.501 (`lse_fiora_v2`) production stack:
      - Tier-0 (0 lines in stage.py/fusion.py; ALREADY passed to mass_vnp.py):
        `sp_cv2_fiora`, `rk_v`, `g2_v`, `fiora_hyb`, `f1_v`, `f2_v`, `prior`, `formula_llr`, `fla_sl`,
        plus `sp_fiora_base` (which matches `ranked.score - prior - formula - frag - ana` pre-BDN!)
      - Tier-1 (2-line cache save in prod_scorer.py / subformula_ranker/scorer.py; still 0 lines in stage.py/fusion.py):
        raw `ana_v` (F7-AnaCross potential), `ana_cov`, `wh2`, `wh1`, `zh2`, `zh1`, `sp_w13`.
    Zero CASMI reads, zero sealed_1_3 reads.
    """
    t0 = time.time()
    dev_ds = sorted(DEV_DATASET_HASHES.keys())
    BAD.assert_no_casmi(dev_ds)
    ds_filt = [("dataset", "in", dev_ds)]

    mols = pq.read_table(
        INPUTS / "dev04_cube" / "molecules.parquet",
        filters=[("is_dev04", "==", True), ("fold", "in", list(DEV_FOLDS)), ("dataset", "in", dev_ds)],
    ).to_pandas().reset_index(drop=True)
    mols["mol_idx"] = np.arange(len(mols), dtype=np.int32)
    n_mol = len(mols)
    want_mids = set(mols["molecule_id"].astype(str).tolist())

    sl_df = pd.read_parquet(PU.UP16_PACK_DIR / "up16_shortlist.parquet")
    scans_df = pd.read_parquet(PU.UP16_PACK_DIR / "up16_scans_meta.parquet").sort_values("scan_global_id").reset_index(drop=True)
    pidx = pd.read_parquet(PU.UP16_SCORED_DIR / "pair_index.parquet")
    ps_e4 = pd.read_parquet(PU.UP16_SCORED_DIR / "per_scan_ens4.parquet")
    ps_fl = pd.read_parquet(PU.UP16_SCORED_DIR / "per_scan_flare.parquet")
    ps_w13 = pd.read_parquet(PU.UP16_SCORED_DIR / "per_scan_w13c1.parquet")
    ps_g2 = pd.read_parquet(PU.UP16_SCORED_DIR / "per_scan_glacier_v2.parquet")
    ana_arr, _ = reconstruct_anacross_per_scan(PU.UP16_PACK_DIR, PU.UP16_SCORED_DIR, pidx)
    ana_arr = ana_arr.astype(np.float64)

    sl_by_mol = {int(mi): g["cand_row_idx"].to_numpy(np.int32) for mi, g in sl_df.sort_values(["mol_idx", "cand_row_idx"]).groupby("mol_idx", sort=True)}
    sc_by_mol = {int(mi): g["scan_global_id"].to_numpy(np.int32) for mi, g in scans_df.sort_values(["mol_idx", "scan_idx"]).groupby("mol_idx", sort=True)}
    mol_slices, cur = [], 0
    for mi in sorted(set(sl_by_mol) & set(sc_by_mol)):
        c_rows, sgids = sl_by_mol[mi], sc_by_mol[mi]
        mol_slices.append((mi, cur, len(c_rows), c_rows, sgids))
        cur += len(sgids) * len(c_rows)
    n_cands = len(sl_df)

    fiora_df = pq.read_table(PU.FIORA_SCORES_PQ, columns=["dataset", "molecule_id", "key", "orig_row", "fiora_u16_hybrid"]).to_pandas()
    sl_fiora = sl_df[["dataset", "molecule_id", "key", "orig_row"]].merge(
        fiora_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left", validate="one_to_one"
    )
    fiora_hyb = sl_fiora["fiora_u16_hybrid"].to_numpy(np.float64)

    base = pq.read_table(INPUTS / "dev04_cube" / "base_candidates.parquet", filters=ds_filt).to_pandas()
    base = base[base["molecule_id"].astype(str).isin(want_mids)].reset_index(drop=True)
    ch_ic = pq.read_table(INPUTS / "dev04_cube" / "channels" / "iceberg_backfill.parquet", filters=ds_filt).to_pandas()
    sl_full = sl_df.merge(
        base[[*KEY_COLS, "formula_rank", "prior", "formula_llr_fix3", "raw_frag_v2", "raw_loss_v2", "raw_ana"]],
        on=list(KEY_COLS), how="left", validate="one_to_one",
    ).merge(ch_ic[[*KEY_COLS, "iceberg_hybrid"]], on=list(KEY_COLS), how="left", validate="one_to_one")
    s_mol = sl_full["mol_idx"].to_numpy(dtype=np.int64)
    ic_sl = sl_full["iceberg_hybrid"].to_numpy(dtype=np.float64)

    P = {
        "u": PoolPolicy("u", adduct_tier="uniform"),
        "fe": PoolPolicy("fe", adduct_tier="formate_equal"),
        "l10": PoolPolicy("l10", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.10),
        "l15": PoolPolicy("l15", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.15),
        "l100": PoolPolicy("l100", adduct_tier="formate_equal", agg_mode="lse", lse_tau=1.00),
    }
    rk_parts = [pool_per_scan_scores(ps_e4[k].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["l10"]) for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")]
    rk_v = rank_scorers.combine_checkpoint_cosines(rk_parts, s_mol, mode="zscore_mean")
    g2_v = pool_per_scan_scores(ps_g2["g2_hybrid"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["u"])
    f1_v = pool_per_scan_scores(ps_fl["flare_v1"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["l15"])
    f2_v = pool_per_scan_scores(ps_fl["flare_v2"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["l10"])
    wh2 = pool_per_scan_scores(ps_w13["w13_h2"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["fe"])
    wh1 = pool_per_scan_scores(ps_w13["w13_h1"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["fe"])
    ana_v = pool_per_scan_scores(ana_arr, scans_df, mol_slices, n_cands, P["l100"])
    zh2 = _zscore_per_mol(wh2, s_mol, n_mol)
    zh1 = _zscore_per_mol(wh1, s_mol, n_mol)
    ana_cov = np.isfinite(ana_v)
    ana_pot = np.where(ana_cov, ana_v, 0.0)

    cv2_ship, _ = scv2.load_config(ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json")
    w_ship = rank_combiner.resolve(J.ENS4_WEIGHT_SET)
    b_w, c_w = float(w_ship["b"]), float(w_ship["c"])
    f_w, l_w, an_w = float(w_ship["f"]), max(0.0, float(w_ship["l"])), float(w_ship["an"])
    regimes = mols["regime"].astype(str).tolist()
    fla_sl = (
        f_w * np.nan_to_num(sl_full["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
        + l_w * np.nan_to_num(sl_full["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
        + an_w * np.nan_to_num(sl_full["raw_ana"].to_numpy(np.float64), nan=0.0)
    )

    g2_fiora, _ = blend_fiora_into_glacier_slot(
        g2_v, fiora_hyb, s_mol, np.arange(n_cands, dtype=np.int64), n_mol, 0.14, fill_na_k=True
    )
    base_anchor = b_w * np.nan_to_num(rk_v, nan=0.0) + np.where(np.isfinite(g2_fiora), c_w * g2_fiora, 0.0)
    sp_cv2_fiora, _ = scv2.apply_combiner(
        cv2_ship, s_mol, np.arange(n_cands, dtype=np.int64), n_mol,
        {"ranker": rk_v, "glacier": g2_fiora, "flare_v1": f1_v, "flare_v2": f2_v, "iceberg": ic_sl},
        base_anchor, regimes,
    )
    sp_w13, _ = SR_SCORER.apply_variance_locked_blend(sp_cv2_fiora, zh2, zh1, s_mol, n_mol, weight=0.015, h1_frac=0.25)
    sp_out, _ = PS.blend(sp_w13 + fla_sl, ana_pot, s_mol, 0.25, mode="raw", covered=ana_cov)
    sp_fiora_base = sp_out - fla_sl
    prior_sl = np.nan_to_num(sl_full["prior"].to_numpy(np.float64), nan=0.0)
    form_sl = np.nan_to_num(sl_full["formula_llr_fix3"].to_numpy(np.float64), nan=0.0)
    tot_sl = prior_sl + form_sl + sp_out

    # Build fast per-(ds, mid) lookup tables for every DB channel + shortlist summary stats
    ch_names = {
        "cv2": sp_cv2_fiora,
        "sp_w13": sp_w13,
        "sp_full": sp_fiora_base,
        "tot": tot_sl,
        "prior": prior_sl,
        "form": form_sl,
        "fla": fla_sl,
        "rk": rk_v,
        "g2": g2_v,
        "fiora": fiora_hyb,
        "fl1": f1_v,
        "fl2": f2_v,
        "w13_h2": wh2,
        "w13_h1": wh1,
        "ana": ana_v,
    }
    order = np.argsort(s_mol, kind="mergesort")
    m_sorted = s_mol[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]
    mol_ds = mols["dataset"].astype(str).tolist()
    mol_id = mols["molecule_id"].astype(str).tolist()
    keys_sl = sl_full["key"].astype(str).to_numpy()

    db_ch_luts: dict[str, dict[tuple[str, str], dict[str, float]]] = {k: {} for k in ch_names}
    db_mol_stats: dict[tuple[str, str], dict[str, float]] = {}

    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if b <= a:
            continue
        rows = order[a:b]
        dm = (mol_ds[mi], mol_id[mi])
        ks = keys_sl[rows]

        # Dedup by max sp_cv2_fiora (identical to PU.build_db_neural_anchors)
        best_r: dict[str, int] = {}
        for r in rows.tolist():
            k = str(keys_sl[r])
            sv = float(sp_cv2_fiora[r])
            if k not in best_r or (math.isfinite(sv) and sv > float(sp_cv2_fiora[best_r[k]])):
                best_r[k] = r
        for cn, arr in ch_names.items():
            db_ch_luts[cn][dm] = {k: float(arr[r]) for k, r in best_r.items()}

        # Per-molecule shortlist anchor stats for matching virtual W13/AnaCross & individual channels onto DB scale
        st: dict[str, float] = {"n_sl": float(len(rows))}
        for cn in ("cv2", "rk", "g2", "fiora", "fl1", "fl2", "w13_h2", "w13_h1", "ana", "sp_full", "sp_w13"):
            v = ch_names[cn][rows]
            fin = np.isfinite(v)
            if int(fin.sum()) >= 2:
                vf = v[fin]
                st[f"{cn}_mu"] = float(np.mean(vf))
                st[f"{cn}_sd"] = float(np.std(vf))
                st[f"{cn}_max"] = float(np.max(vf))
                st[f"{cn}_q90"] = float(np.percentile(vf, 90))
            elif int(fin.sum()) == 1:
                vf = v[fin]
                st[f"{cn}_mu"] = float(vf[0])
                st[f"{cn}_sd"] = 0.0
                st[f"{cn}_max"] = float(vf[0])
                st[f"{cn}_q90"] = float(vf[0])
            else:
                st[f"{cn}_mu"] = float("nan")
                st[f"{cn}_sd"] = float("nan")
                st[f"{cn}_max"] = float("nan")
                st[f"{cn}_q90"] = float("nan")
        # Also exact AnaCross variance-locked blend parameters matching PS.blend(sp_w13 + fla_sl, ana_pot, w=0.25, mode="raw")
        cov_m = ana_cov[rows]
        if int(cov_m.sum()) >= 2:
            sb = (sp_w13[rows] + fla_sl[rows])[cov_m]
            rp = ana_pot[rows][cov_m]
            sd_b = float(np.std(sb))
            sd_r = float(np.std(rp))
            mix = sb + 0.25 * rp
            sd_m = float(np.std(mix))
            st["ana_blend_ok"] = 1.0 if (sd_b > 1e-12 and sd_r > 1e-12 and sd_m > 1e-12) else 0.0
            st["ana_sb_mu"] = float(np.mean(sb))
            st["ana_sb_sd"] = sd_b
            st["ana_mix_mu"] = float(np.mean(mix))
            st["ana_mix_sd"] = sd_m
        else:
            st["ana_blend_ok"] = 0.0
        db_mol_stats[dm] = st

    log(f"Built rich DB channel LUTs for {len(db_mol_stats):,} molecules in {time.time() - t0:.1f}s")
    return {"db_ch_luts": db_ch_luts, "db_mol_stats": db_mol_stats, "mols": mols}


def auc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    """Fast exact Mann-Whitney ROC-AUC ignoring non-finite scores."""
    ok = np.isfinite(scores)
    s = scores[ok]
    y = labels[ok].astype(bool)
    n1 = int(y.sum())
    n0 = int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    sv = s[order]
    i = 0
    while i < len(sv):
        j = i + 1
        while j < len(sv) and sv[j] == sv[i]:
            j += 1
        avg_rk = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rk
        i = j
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def main() -> int:
    t0 = time.time()
    ctx = W26C_S1.load_w24b_eval_context()
    obs = ctx["obs"]
    bd = ctx["bd"]
    m7_weights = ctx["m7_weights"]
    uniq_folds = ctx["uniq_folds"]
    luts_rb = ctx["w24b_sys"]["regime_blind_oof"]
    queries_df = ctx["queries_df"]

    folds = np.asarray([str(o["fold"]) for o in obs], dtype=object)
    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    ds_arr = np.asarray([str(o["dataset"]) for o in obs], dtype=object)
    base_mrr = bd["base_mrr"]
    base_r1 = bd["base_r1"]
    all_idx = np.arange(len(obs), dtype=np.int64)

    # -----------------------------------------------------------------------
    # 1. Exact Parity Verification vs W24B and W26C (`t30 = 0.51623`, `t20 = 0.51686`)
    # -----------------------------------------------------------------------
    log("\n=== 1. Exact Baseline & W26C Parity Check (`base_0501_w22b`, `regime_blind_oof`) ===")
    out_cache = W26C_S2._precompute_obs_cache(obs, bd, luts_rb["out_luts"], is_in_lut=False)
    k1_fb = {"k_tail": 0}
    ref_k1_mrr, ref_k1_r1, _, _ = W26C_S2.eval_slice_fast(out_cache, all_idx, W26C_S2.place_family1_tiered_tail, k1_fb)
    prm_t30 = {"allow_r1": True, "r1_ref": "dmax", "tau1": 3.0, "r1_lib_gate": 0.60, "delta_r2": 2.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25}
    prm_t20 = {"allow_r1": True, "r1_ref": "dmax", "tau1": 2.0, "r1_lib_gate": 0.60, "delta_r2": 2.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25}
    t30_mrr, t30_r1, n_ins30, n_r1_30 = W26C_S2.eval_slice_fast(out_cache, all_idx, W26C_S2B.place_twoptr_sufmax, prm_t30)
    t20_mrr, t20_r1, n_ins20, n_r1_20 = W26C_S2.eval_slice_fast(out_cache, all_idx, W26C_S2B.place_twoptr_sufmax, prm_t20)

    m_base = W26C_S2.quick_metrics_vs_ref(base_mrr, base_mrr, base_mrr, base_r1, base_r1, strata, ds_arr, m7_weights)
    m_k1 = W26C_S2.quick_metrics_vs_ref(ref_k1_mrr, ref_k1_mrr, base_mrr, ref_k1_r1, base_r1, strata, ds_arr, m7_weights)
    m_t30 = W26C_S2.quick_metrics_vs_ref(t30_mrr, ref_k1_mrr, base_mrr, t30_r1, base_r1, strata, ds_arr, m7_weights)
    m_t20 = W26C_S2.quick_metrics_vs_ref(t20_mrr, ref_k1_mrr, base_mrr, t20_r1, base_r1, strata, ds_arr, m7_weights)

    log(f"  base_0501_w22b : m7={m_base['m7']:.5f} (expected 0.50707)")
    log(f"  w24b KEEP1     : m7={m_k1['m7']:.5f} (expected 0.51260)")
    log(f"  w26c_t30 frozen: m7={m_t30['m7']:.5f} (expected 0.51623) H1={m_t30['h1']:.6f} Ev={m_t30['ev_vs_ref']:+.5f} TB={m_t30['tb_vs_ref']:+.5f} C1={m_t30['c1_vs_ref']:+.5f} C2B={m_t30['c2b_vs_ref']:+.5f}")
    log(f"  w26c_t20 frozen: m7={m_t20['m7']:.5f} (expected 0.51686) H1={m_t20['h1']:.6f} Ev={m_t20['ev_vs_ref']:+.5f} TB={m_t20['tb_vs_ref']:+.5f} C1={m_t20['c1_vs_ref']:+.5f} C2B={m_t20['c2b_vs_ref']:+.5f}")
    assert abs(m_base["m7"] - 0.50707) < 1e-5
    assert abs(m_k1["m7"] - 0.51260) < 1e-5
    assert abs(m_t30["m7"] - 0.51623) < 1e-5
    assert abs(m_t20["m7"] - 0.51686) < 1e-5
    log("  [PARITY PASS] Exact 0.00000 match across ALL 4 reference baselines!")

    # -----------------------------------------------------------------------
    # 2. Load Full Rich Virtual & DB Channel Tables for X-Ray
    # -----------------------------------------------------------------------
    db_rich = build_rich_db_channel_luts()
    db_ch = db_rich["db_ch_luts"]
    db_stats = db_rich["db_mol_stats"]

    # Verify DB cv2 exact identity with PU.build_db_neural_anchors()
    max_cv2_diff = 0.0
    for dm, kmap in ctx["key_to_cv2"].items():
        rmap = db_ch["cv2"].get(dm, {})
        for k, v in kmap.items():
            if k in rmap and math.isfinite(v) and math.isfinite(rmap[k]):
                max_cv2_diff = max(max_cv2_diff, abs(v - rmap[k]))
    log(f"  [DB CHANNEL PARITY] max |db_ch['cv2'] - PU.key_to_cv2| = {max_cv2_diff:.2e}")
    assert max_cv2_diff < 1e-9

    top25_u2 = pd.read_parquet(W24B_TOP25_PQ)
    w24b_neural_raw = pd.read_parquet(W24B_NEURAL_PQ)
    db_anc = PU.build_db_neural_anchors()
    w24b_neural = W20C_E._attach_db_aligned_score(w24b_neural_raw, db_anc["anchors"], db_anc["cv2_cfg"])

    # Merge full virtual features (ALL already-computed columns!)
    neu_cols = [
        "dataset", "molecule_id", "smiles",
        "rk_A", "rk_B", "rk_sim67", "rk_f30B", "rk_mean", "rk_zmean",
        "g2_hybrid", "g2_cos", "g2_ent",
        "fiora_hybrid", "fiora_entropy", "fiora_cosine", "fiora_n_spec",
        "flare_v1", "flare_v2", "w13_h2", "w13_h1",
        "anacross_3a", "anacross_3b", "g2_fiora_14", "comb_v2_fiora", "s_neural_virt",
    ]
    vdf = top25_u2.merge(w24b_neural[neu_cols], on=["dataset", "molecule_id", "smiles"], how="left", validate="many_to_one")
    vdf["anacross_cond"] = np.where(vdf["condition"] == "3b", vdf["anacross_3b"], vdf["anacross_3a"])
    vdf["abs_ppm"] = np.abs(vdf["mass_err_ppm"].to_numpy(dtype=np.float64))
    vdf["neg_abs_ppm"] = -vdf["abs_ppm"]
    vdf["log1p_npar"] = np.log1p(np.maximum(vdf["n_par"].to_numpy(dtype=np.float64), 0.0))
    vdf["log1p_npar_t0"] = np.log1p(np.maximum(vdf["n_par_t0"].to_numpy(dtype=np.float64), 0.0))
    vdf["log1p_npar_t1"] = np.log1p(np.maximum(vdf["n_par_t1"].to_numpy(dtype=np.float64), 0.0))
    vdf["log1p_npar_e1"] = np.log1p(np.maximum(vdf["n_par_e1"].to_numpy(dtype=np.float64), 0.0))
    vdf["ps_max"] = np.maximum(vdf["ps_modcos"].to_numpy(dtype=np.float64), vdf["batch_ps_modcos"].to_numpy(dtype=np.float64))

    # Attach current w24b regime-blind OOF score_p2 to every row in vdf
    sc_lookup: dict[tuple[str, str, str, str], float] = {}
    for f, fmap in luts_rb["out_luts"].items():
        for (cond, ds, mid), lst in fmap.items():
            for vc in lst:
                sc_lookup[(cond, ds, mid, str(vc["comp_key"]))] = float(vc["score_p2_oof"])
    vdf["w24b_score_p2_oof"] = [
        sc_lookup.get((str(c), str(d), str(m), str(ck)), float("nan"))
        for c, d, m, ck in zip(vdf["condition"], vdf["dataset"], vdf["molecule_id"], vdf["comp_key"])
    ]

    # -----------------------------------------------------------------------
    # 3. X-RAY PART A: Virtual-vs-Virtual Ranking (+0.01813 Oracle Headroom!)
    # -----------------------------------------------------------------------
    log("\n=== 2A. Virtual-vs-Virtual Ranking X-Ray (`3a` & `3b`, standalone on Top-25 virtuals) ===")
    v_channels = [
        "w24b_score_p2_oof", "s_neural_virt", "comb_v2_fiora",
        "rk_zmean", "rk_mean", "rk_A", "rk_B", "rk_sim67", "rk_f30B",
        "g2_hybrid", "g2_cos", "g2_ent",
        "fiora_hybrid", "fiora_entropy", "fiora_cosine", "g2_fiora_14",
        "flare_v1", "flare_v2", "w13_h2", "w13_h1", "anacross_cond",
        "score_oof5", "ps_modcos", "ps_max", "best_logodds",
        "log1p_npar", "log1p_npar_t0", "log1p_npar_t1", "log1p_npar_e1",
        "neg_abs_ppm",
    ]
    xray_rank: dict[str, Any] = {}
    for cond in ("3a", "3b"):
        sub = vdf[vdf["condition"] == cond].copy().reset_index(drop=True)
        # Compute within-query z-scores for neural channels
        q_int = sub["query_idx"].to_numpy(dtype=np.int64)
        for ch in ("s_neural_virt", "rk_zmean", "g2_hybrid", "g2_cos", "g2_ent", "fiora_hybrid", "fiora_entropy", "fiora_cosine", "flare_v1", "flare_v2", "w13_h2", "w13_h1", "anacross_cond", "neg_abs_ppm"):
            sub[f"z_{ch}"] = W19A_E._zscore_within_group(sub[ch].to_numpy(dtype=np.float64), q_int)

        # Evaluate standalone MRR@25 and Top-1 recall on ALL dev_2_3 AND NP-637
        sa_rows = []
        for col in v_channels:
            rep, _ = W20C_E._standalone_metrics_w20c(sub, col, queries_df)
            sa_rows.append({
                "feature": col,
                "all_mrr": rep["overall_dev_2_3"]["mrr_at_25"],
                "all_r1": rep["overall_dev_2_3"]["recall_at_1"],
                "np_mrr": rep["np_637_pooled"]["mrr_at_25"],
                "np_r1": rep["np_637_pooled"]["recall_at_1"],
                "ev_mrr": rep["enveda_natural_products"]["mrr_at_25"],
            })
        sa_rows.sort(key=lambda x: x["all_mrr"], reverse=True)
        log(f"\n  [{cond}] Standalone Top-25 Virtual Reranking by Individual Channel:")
        for r in sa_rows[:20]:
            log(f"    {r['feature']:20s} | all_MRR={r['all_mrr']:.5f} R1={r['all_r1']:.5f} | NP637_MRR={r['np_mrr']:.5f} R1={r['np_r1']:.5f} | Ev_MRR={r['ev_mrr']:.5f}")

        # Miss X-ray: queries where answer IS in top-25, currently ranked > 1 by w24b_score_p2_oof
        miss_diffs: dict[str, list[float]] = {c: [] for c in v_channels}
        z_cols_chk = [f"z_{ch}" for ch in ("s_neural_virt", "rk_zmean", "g2_hybrid", "g2_cos", "g2_ent", "fiora_hybrid", "fiora_entropy", "fiora_cosine", "flare_v1", "flare_v2", "w13_h2", "w13_h1", "anacross_cond", "neg_abs_ppm")]
        for zc in z_cols_chk:
            miss_diffs[zc] = []
        n_hit_q = 0
        n_r1_q = 0
        n_miss_q = 0
        rk_hist = {"1": 0, "2": 0, "3": 0, "4_5": 0, "6_10": 0, "11_25": 0}
        for (ds, mid), g in sub.groupby(["dataset", "molecule_id"], sort=False):
            if not g["is_answer"].any():
                continue
            n_hit_q += 1
            gs = g.sort_values("w24b_score_p2_oof", ascending=False, kind="mergesort")
            pos = np.flatnonzero(gs["is_answer"].to_numpy(dtype=bool))
            rk = int(pos[0]) + 1
            if rk == 1:
                n_r1_q += 1
                rk_hist["1"] += 1
                continue
            n_miss_q += 1
            if rk == 2:
                rk_hist["2"] += 1
            elif rk == 3:
                rk_hist["3"] += 1
            elif rk <= 5:
                rk_hist["4_5"] += 1
            elif rk <= 10:
                rk_hist["6_10"] += 1
            else:
                rk_hist["11_25"] += 1
            top_wrong = gs.iloc[0]
            true_row = gs.iloc[int(pos[0])]
            for col in list(miss_diffs.keys()):
                vt = float(true_row[col])
                vw = float(top_wrong[col])
                if math.isfinite(vt) and math.isfinite(vw):
                    miss_diffs[col].append(vt - vw)

        log(f"\n  [{cond}] W24B Ranking Misses (in_top25={n_hit_q}, R1={n_r1_q} [{100*n_r1_q/max(n_hit_q,1):.1f}%], Missed_R1={n_miss_q}, hist={rk_hist}):")
        log("    Which features prefer TRUE virtual over current #1 WRONG virtual (`true > wrong` % on misses)?")
        miss_summary = []
        for col, diffs in miss_diffs.items():
            if not diffs:
                continue
            da = np.asarray(diffs, dtype=np.float64)
            win = float((da > 1e-12).mean())
            tie = float((np.abs(da) <= 1e-12).mean())
            miss_summary.append({
                "feature": col, "n": len(da),
                "win_pct": round(100.0 * win, 1),
                "win_plus_half_tie_pct": round(100.0 * (win + 0.5 * tie), 1),
                "mean_diff": round(float(np.mean(da)), 4),
                "med_diff": round(float(np.median(da)), 4),
            })
        miss_summary.sort(key=lambda x: x["win_plus_half_tie_pct"], reverse=True)
        for r in miss_summary[:22]:
            log(f"      {r['feature']:22s} | n={r['n']:3d} | true>wrong={r['win_pct']:5.1f}% (w+t/2={r['win_plus_half_tie_pct']:5.1f}%) | mean={r['mean_diff']:+.4f} med={r['med_diff']:+.4f}")
        xray_rank[cond] = {"n_hit_q": n_hit_q, "rk_hist": rk_hist, "standalone": sa_rows, "miss_separation": miss_summary}

    # Check query stratum distribution in top25_U2 (what did w24b train on!)
    q_counts = queries_df["stratum_source"].value_counts().to_dict()
    log(f"\n  [QUERY COMPOSITION] dev_2_3 queries_df stratum_source counts: {q_counts}")

    # -----------------------------------------------------------------------
    # 4. X-RAY PART B: Virtual-vs-DB Placement (+0.01246 Oracle Headroom!)
    # -----------------------------------------------------------------------
    log("\n=== 2B. Virtual-vs-DB Placement X-Ray (`w26c_t20` misses vs DB-True protection) ===")
    # Build fast lookup from (cond, ds, mid, comp_key) -> rich virtual row
    v_rich_map: dict[tuple[str, str, str, str], dict[str, float]] = {}
    for r in vdf.itertuples(index=False):
        k = (str(r.condition), str(r.dataset), str(r.molecule_id), str(r.comp_key))
        v_rich_map[k] = {
            "s_neural_virt": float(r.s_neural_virt),
            "rk_zmean": float(r.rk_zmean),
            "g2_hybrid": float(r.g2_hybrid),
            "g2_ent": float(r.g2_ent),
            "fiora_hybrid": float(r.fiora_hybrid),
            "fiora_entropy": float(r.fiora_entropy),
            "flare_v1": float(r.flare_v1),
            "flare_v2": float(r.flare_v2),
            "w13_h2": float(r.w13_h2),
            "w13_h1": float(r.w13_h1),
            "anacross": float(r.anacross_cond),
            "ps_modcos": float(r.ps_modcos),
            "batch_ps_modcos": float(r.batch_ps_modcos),
            "ps_max": float(r.ps_max),
            "best_logodds": float(r.best_logodds),
            "n_par_t0": float(r.n_par_t0),
            "n_par_t1": float(r.n_par_t1),
            "n_par_e1": float(r.n_par_e1),
            "abs_ppm": float(r.abs_ppm),
            "score_p2": float(r.w24b_score_p2_oof),
        }

    # Check AnaCross scale / bias on DB vs Virtual across strata (CRITICAL anti-leakage / exposure check!)
    r1_rows: list[dict[str, Any]] = []
    arm_rows = bd["arm_rows"]
    for i, (om, ar) in enumerate(zip(obs, arm_rows)):
        lm = float(ar["lib_max"])
        if lm >= 0.80:
            continue
        it = out_cache[i]
        elig = it["elig"]
        if not elig:
            continue
        st = str(om["stratum"])
        ds = str(om["dataset"])
        mid = str(om["molecule_id"])
        dm = (ds, mid)
        vcond = PU.STRATUM_TO_VIRT_COND[st]
        db_keys = it["db_keys"]
        tset = it["tset"]
        db_truth_rk = next((r for r, k in enumerate(db_keys, 1) if k in tset), 0)
        v_truth_rk = next((r for r, e in enumerate(elig, 1) if e[0] in tset), 0)

        v0_ck = elig[0][0]
        v0 = v_rich_map.get((vcond, ds, mid, v0_ck))
        if v0 is None:
            continue
        v1 = v_rich_map.get((vcond, ds, mid, elig[1][0])) if len(elig) >= 2 else None

        # DB channels across Top-25
        def _db_vec(cn: str) -> list[float]:
            mp = db_ch[cn].get(dm, {})
            return [float(mp.get(k, float("nan"))) for k in db_keys]

        db_cv2 = _db_vec("cv2")
        db_sp_full = _db_vec("sp_full")
        db_sp_w13 = _db_vec("sp_w13")
        db_tot = _db_vec("tot")
        db_prior = _db_vec("prior")
        db_ana = _db_vec("ana")
        db_h2 = _db_vec("w13_h2")
        db_h1 = _db_vec("w13_h1")
        db_g2 = _db_vec("g2")
        db_fi = _db_vec("fiora")
        db_f1 = _db_vec("fl1")
        db_f2 = _db_vec("fl2")
        db_rk = _db_vec("rk")

        def _nanmax(arr: Sequence[float]) -> float:
            fs = [x for x in arr if math.isfinite(x)]
            return max(fs) if fs else float("nan")

        dmax_cv2 = _nanmax(db_cv2)
        d0_cv2 = db_cv2[0] if db_cv2 else float("nan")
        dmax_sp_full = _nanmax(db_sp_full)
        d0_sp_full = db_sp_full[0] if db_sp_full else float("nan")
        dmax_g2 = _nanmax(db_g2)
        dmax_fi = _nanmax(db_fi)
        dmax_f1 = _nanmax(db_f1)
        dmax_f2 = _nanmax(db_f2)
        dmax_rk = _nanmax(db_rk)
        dmax_ana = _nanmax(db_ana)
        dmax_h2 = _nanmax(db_h2)
        d0_ana = db_ana[0] if db_ana else float("nan")
        d0_h2 = db_h2[0] if db_h2 else float("nan")
        d0_g2 = db_g2[0] if db_g2 else float("nan")
        d0_fi = db_fi[0] if db_fi else float("nan")
        d0_f2 = db_f2[0] if db_f2 else float("nan")
        p0 = db_prior[0] if db_prior else float("nan")
        tot0 = db_tot[0] if db_tot else float("nan")

        # Matched virtual full-neural score (adding AnaCross w=0.25 & W13-C1 identically to BOTH virtual & DB!)
        # 1. Simple additive matched margin: (v0_cv2 + w_a*v0_ana) - max_m (db_cv2[m] + w_a*db_ana[m])
        def _matched_margin(w_ana: float, w_h2: float) -> float:
            va = v0["anacross"] if math.isfinite(v0["anacross"]) else 0.0
            vh = v0["w13_h2"] if math.isfinite(v0["w13_h2"]) else 0.0
            # Scale w13_h2 by DB shortlist std if available, or raw
            v_comb = v0["s_neural_virt"] + w_ana * va + w_h2 * vh
            d_combs = []
            for m in range(len(db_cv2)):
                if math.isfinite(db_cv2[m]):
                    da = db_ana[m] if math.isfinite(db_ana[m]) else 0.0
                    dh = db_h2[m] if math.isfinite(db_h2[m]) else 0.0
                    d_combs.append(db_cv2[m] + w_ana * da + w_h2 * dh)
            if not d_combs or not math.isfinite(v_comb):
                return float("nan")
            return v_comb - max(d_combs)

        # Per-channel beat count (how many of {rk, g2, fiora, fl1, fl2} beat DB max!)
        ch_pairs_t0 = [
            (v0["rk_zmean"], dmax_rk),
            (v0["g2_hybrid"], dmax_g2),
            (v0["fiora_hybrid"], dmax_fi),
            (v0["flare_v1"], dmax_f1),
            (v0["flare_v2"], dmax_f2),
        ]
        n_ch_avail = sum(1 for a, b in ch_pairs_t0 if math.isfinite(a) and math.isfinite(b))
        n_ch_beat = sum(1 for a, b in ch_pairs_t0 if math.isfinite(a) and math.isfinite(b) and a > b)
        frac_ch_beat = n_ch_beat / max(1, n_ch_avail)

        # Variance-locked AnaCross aligned onto DB sp_full scale using db_stats
        mst = db_stats.get(dm, {})
        v0_sp_ana_aligned = float("nan")
        if mst.get("ana_blend_ok", 0.0) > 0.5 and math.isfinite(v0["s_neural_virt"]):
            va = v0["anacross"] if math.isfinite(v0["anacross"]) else 0.0
            mix_v = v0["s_neural_virt"] + 0.25 * va
            v0_sp_ana_aligned = mst["ana_sb_mu"] + (mix_v - mst["ana_mix_mu"]) * (mst["ana_sb_sd"] / mst["ana_mix_sd"])

        # Check what w26c_t20 did on Rank 1
        t20_r1_fired = (lm < 0.60) and math.isfinite(v0["s_neural_virt"]) and math.isfinite(dmax_cv2) and ((v0["s_neural_virt"] - dmax_cv2) >= 2.0)

        r1_rows.append({
            "stratum": st,
            "dataset": ds,
            "lib_max": lm,
            "db_truth_rk": db_truth_rk,
            "v_truth_rk": v_truth_rk,
            "t20_r1_fired": t20_r1_fired,
            "v0_is_true_c3": (v_truth_rk == 1) and (st in ("Class3A_1hop", "Class3B_cluster")),
            "db0_is_true": db_truth_rk == 1,
            "v0_m_dmax": v0["s_neural_virt"] - dmax_cv2 if math.isfinite(dmax_cv2) else float("nan"),
            "v0_m_d0": v0["s_neural_virt"] - d0_cv2 if math.isfinite(d0_cv2) else float("nan"),
            "v0_m_dmax_spfull_raw": v0["s_neural_virt"] - dmax_sp_full if math.isfinite(dmax_sp_full) else float("nan"),
            "v0_m_dmax_ana025": _matched_margin(0.25, 0.0),
            "v0_m_dmax_ana050": _matched_margin(0.50, 0.0),
            "v0_m_dmax_ana100": _matched_margin(1.00, 0.0),
            "v0_m_dmax_ana150": _matched_margin(1.50, 0.0),
            "v0_m_dmax_h2_20": _matched_margin(0.0, 20.0),
            "v0_m_dmax_ana100_h2_20": _matched_margin(1.00, 20.0),
            "v0_sp_ana_m_dmax_spfull": (v0_sp_ana_aligned - dmax_sp_full) if (math.isfinite(v0_sp_ana_aligned) and math.isfinite(dmax_sp_full)) else float("nan"),
            "v0_ana": v0["anacross"],
            "dmax_ana": dmax_ana,
            "v0_ana_m_dmax_ana": v0["anacross"] - dmax_ana if (math.isfinite(v0["anacross"]) and math.isfinite(dmax_ana)) else float("nan"),
            "v0_g2_m_dmax_g2": v0["g2_hybrid"] - dmax_g2 if (math.isfinite(v0["g2_hybrid"]) and math.isfinite(dmax_g2)) else float("nan"),
            "v0_fi_m_dmax_fi": v0["fiora_hybrid"] - dmax_fi if (math.isfinite(v0["fiora_hybrid"]) and math.isfinite(dmax_fi)) else float("nan"),
            "v0_f2_m_dmax_f2": v0["flare_v2"] - dmax_f2 if (math.isfinite(v0["flare_v2"]) and math.isfinite(dmax_f2)) else float("nan"),
            "v0_rk_m_dmax_rk": v0["rk_zmean"] - dmax_rk if (math.isfinite(v0["rk_zmean"]) and math.isfinite(dmax_rk)) else float("nan"),
            "v0_h2_m_dmax_h2": v0["w13_h2"] - dmax_h2 if (math.isfinite(v0["w13_h2"]) and math.isfinite(dmax_h2)) else float("nan"),
            "frac_ch_beat": frac_ch_beat,
            "v0_score_p2": v0["score_p2"],
            "v0_m_v1_p2": (v0["score_p2"] - v1["score_p2"]) if v1 is not None else float("nan"),
            "v0_m_v1_n": (v0["s_neural_virt"] - v1["s_neural_virt"]) if v1 is not None else float("nan"),
            "v0_ps_max": v0["ps_max"],
            "v0_l1_npar01": math.log1p(max(0.0, v0["n_par_t0"] + v0["n_par_t1"])),
            "v0_lo": v0["best_logodds"] if v0["best_logodds"] > -9.0 else 0.0,
            "neg_abs_ppm": -v0["abs_ppm"],
            "neg_lib_max": -lm,
            "neg_p0": -p0 if math.isfinite(p0) else float("nan"),
            "dmax_m_d0": (dmax_cv2 - d0_cv2) if (math.isfinite(dmax_cv2) and math.isfinite(d0_cv2)) else float("nan"),
            "neg_dmax": -dmax_cv2 if math.isfinite(dmax_cv2) else float("nan"),
            "neg_d0_g2": -d0_g2 if math.isfinite(d0_g2) else float("nan"),
            "db_prior_gap": (tot0 - d0_cv2) if (math.isfinite(tot0) and math.isfinite(d0_cv2)) else float("nan"),
        })

    df_r1 = pd.DataFrame(r1_rows)
    # Focus on Rank-1 separation (lib_max < 0.60, where R1 is allowed): True C3 v0 vs DB-True Rank-1!
    sub_r1 = df_r1[(df_r1["lib_max"] < 0.60) & (df_r1["v0_is_true_c3"] | df_r1["db0_is_true"])].copy()
    y_c3 = sub_r1["v0_is_true_c3"].to_numpy(dtype=bool)
    n_pos = int(y_c3.sum())
    n_neg = int((~y_c3).sum())
    n_pos_t20 = int((sub_r1["v0_is_true_c3"] & sub_r1["t20_r1_fired"]).sum())
    log(f"\n  [Rank-1 Separation, lib_max<0.60] True C3 v0={n_pos} (w26c_t20 captured={n_pos_t20}, MISSED={n_pos - n_pos_t20}) vs DB-True R1={n_neg}:")

    sig_cols = [
        "v0_m_dmax", "v0_m_d0", "v0_m_dmax_ana025", "v0_m_dmax_ana050", "v0_m_dmax_ana100", "v0_m_dmax_ana150",
        "v0_m_dmax_h2_20", "v0_m_dmax_ana100_h2_20", "v0_sp_ana_m_dmax_spfull",
        "v0_g2_m_dmax_g2", "v0_fi_m_dmax_fi", "v0_f2_m_dmax_f2", "v0_rk_m_dmax_rk",
        "v0_h2_m_dmax_h2", "v0_ana_m_dmax_ana", "frac_ch_beat",
        "v0_score_p2", "v0_m_v1_p2", "v0_m_v1_n", "v0_ps_max", "v0_l1_npar01", "v0_lo",
        "neg_abs_ppm", "neg_lib_max", "neg_p0", "dmax_m_d0", "neg_dmax", "neg_d0_g2", "db_prior_gap",
    ]
    r1_sep = []
    for col in sig_cols:
        arr = sub_r1[col].to_numpy(dtype=np.float64)
        auc = auc_binary(arr, y_c3)
        pos_v = arr[y_c3]
        neg_v = arr[~y_c3]
        neg_fin = neg_v[np.isfinite(neg_v)]
        pos_fin = pos_v[np.isfinite(pos_v)]
        # Recall at ZERO DB-Top1 harm (strictly above max of DB-True R1!)
        if len(neg_fin) and len(pos_fin):
            neg_max = float(np.max(neg_fin))
            neg_q99 = float(np.percentile(neg_fin, 99))
            rec_at_0 = int(np.sum(pos_fin > neg_max))
            rec_at_1pct = int(np.sum(pos_fin > neg_q99))
            p50 = float(np.median(pos_fin))
            n50 = float(np.median(neg_fin))
        else:
            neg_max = neg_q99 = p50 = n50 = float("nan")
            rec_at_0 = rec_at_1pct = 0
        r1_sep.append({
            "signal": col, "auc": round(auc, 4),
            "rec_at_0_harm": rec_at_0, "rec_at_1pct_harm": rec_at_1pct,
            "c3_med": round(p50, 3), "db1_med": round(n50, 3), "db1_max": round(neg_max, 3),
        })
    r1_sep.sort(key=lambda x: x["rec_at_0_harm"], reverse=True)
    for r in r1_sep:
        log(f"    {r['signal']:25s} | AUC={r['auc']:.4f} | rec@0harm={r['rec_at_0_harm']:3d}/{n_pos} rec@1%={r['rec_at_1pct_harm']:3d} | C3_med={r['c3_med']:+7.3f} DB1_med={r['db1_med']:+7.3f} DB1_max={r['db1_max']:+7.3f}")

    # Check AnaCross DB vs Virtual distribution across strata (verify zero Class3B bias!)
    log("\n  [ANACROSS DISTRIBUTION AUDIT] DB max AnaCross vs Virtual v0 AnaCross by Stratum (lib_max < 0.80):")
    for st in BAC.STRATA:
        s = df_r1[df_r1["stratum"] == st]
        va = s["v0_ana"].to_numpy()
        da = s["dmax_ana"].to_numpy()
        log(
            f"    {st:18s} | n={len(s):4d} | v0_ana cov={100*np.isfinite(va).mean():4.1f}% med={np.nanmedian(va):+.3f} q90={np.nanpercentile(va,90):+.3f} | "
            f"dmax_ana cov={100*np.isfinite(da).mean():4.1f}% med={np.nanmedian(da):+.3f} q90={np.nanpercentile(da,90):+.3f} | "
            f"diff med={np.nanmedian(s['v0_ana_m_dmax_ana']):+.3f}"
        )

    # Specifically inspect why C3 v0 missed w26c_t20 R1 (`v0_is_true_c3` & `~t20_r1_fired`)
    missed_r1 = df_r1[df_r1["v0_is_true_c3"] & (~df_r1["t20_r1_fired"])]
    cap_r1 = df_r1[df_r1["v0_is_true_c3"] & df_r1["t20_r1_fired"]]
    db1_all = df_r1[df_r1["db0_is_true"] & (df_r1["lib_max"] < 0.60)]
    log(f"\n  [MISSED C3 R1 BREAKDOWN] total true C3 v0 (lm<0.80) = {int(df_r1['v0_is_true_c3'].sum())}:")
    log(f"    lib_max >= 0.60 (blocked by r1_lib_gate): {int((df_r1['v0_is_true_c3'] & (df_r1['lib_max'] >= 0.60)).sum())}")
    mr1_lg = missed_r1[missed_r1["lib_max"] < 0.60]
    log(f"    lib_max <  0.60 & missed by v0-dmax>=2.0: {len(mr1_lg)} (captured={len(cap_r1)})")
    if len(mr1_lg):
        for col in ("v0_m_dmax", "v0_m_d0", "v0_m_dmax_ana100", "v0_g2_m_dmax_g2", "v0_fi_m_dmax_fi", "v0_f2_m_dmax_f2", "v0_score_p2", "v0_m_v1_p2", "v0_ps_max", "v0_l1_npar01", "neg_p0"):
            log(
                f"      {col:18s}: MISSED_C3_q50={np.nanmedian(mr1_lg[col]):+7.3f} (q75={np.nanpercentile(mr1_lg[col],75):+7.3f}) | "
                f"CAP_C3_q50={np.nanmedian(cap_r1[col]):+7.3f} | DB1_q50={np.nanmedian(db1_all[col]):+7.3f} (q95={np.nanpercentile(db1_all[col],95):+7.3f})"
            )

    out = {
        "parity": {"base": m_base, "w24b_k1": m_k1, "w26c_t30": m_t30, "w26c_t20": m_t20},
        "query_composition": q_counts,
        "xray_ranking": xray_rank,
        "xray_r1_separation": r1_sep,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = RES_DIR / "step1_parity_and_xray.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    log(f"\nSaved {out_p} in {out['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
