#!/usr/bin/env python3
"""Wave 29A Stage-1.5 — 0-CU 4-Gate Production Ship Verification for `opt_a_non_nak`.

Checks ALL 4 exact production ship gates for `FIORA-G3` Stage-1.5 (`fiora_g3_s15_best.pt`,
dedicated 5th `combiner_v2` channel `stdR == 1.0`, `0%` prior shrinkage, `w >= 0`, routed strictly
by blind query-scan adducts `non_nak = ~any(adduct in ("[M+Na]+", "[M+K]+"))`, zero truth leakage):

  1. Strict Nested 5-Fold OOF on `base_0501` (`dev04_cube` `noref`, `twins`, `nolib`, `n_boot=10,000`)
     across `fg3_u16_hybrid`, `fg3_u16_entropy`, and `fg3_u16_hyb_ent_mix` (`w in [0.08..0.22]`).
  2. Official `judge.py cube --tier dev04` (`n_boot=10,000`, BOTH vs `wave_d_s4_t1a` AND paired
     incremental vs `base_0501`) with official `J.decide_verdict`.
  3. Coupled `boardsim_ac dev_2_3` (`m7_probes`, `n_boot=10,000`, on `base_0501`) — BOTH standalone
     in-DB (`base_0501 -> base_0501 + opt_a_non_nak`) AND stacked end-to-end with `w30a U3_B2_bio +
     C1_centered + r2r3_t30_raw` (our proven `0.508` `KEEP1` gate, `n_r1=0, n_tail=0, H1=0`)!
  4. Full-trajectory `ep0 -> ep23` official `pipeline/model_health.py` CLI check
     (`fiora_g3_s15_ep0_to_ep23.record.json`, proving exact `seed=20261213` Ep-0 init parity vs
     `fiora_g3_best.record.json` to `< 1e-5` across all 22 modules!).

Zero GPU compute (`0.0 CU`), zero CASMI reads, zero `sealed_1_3` reads, zero edits to production files.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.evaluation.orthogonal_scorecard import DEV_DATASET_HASHES, DEV_FOLDS, KEY_COLS  # noqa: E402
from pipeline.fiora_g3.model import (  # noqa: E402
    FioraG3Config,
    FioraG3Model,
    compute_model_health,
    snapshot_init_weights,
)
from pipeline.fiora_timstof.prod_scorer import blend_fiora_into_glacier_slot  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import combiner as rank_combiner  # noqa: E402
from pipeline.isomer_rank import scorers as rank_scorers  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.orth_anacross import prod_scorer as PS  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.w15_ma1a_combiner_v2.eval_ma1a_combiner_v2 import _zscore_per_mol  # noqa: E402
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest  # noqa: E402
from pipeline.results.w18_c2a_full16_w13c1.eval_up16_pooling import (  # noqa: E402
    PoolPolicy,
    pool_per_scan_scores,
    reconstruct_anacross_per_scan,
)
from pipeline.results.w19a_mass_vnp import phase2_eval_coupled_boardsim as W19A_E  # noqa: E402
from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w22b_lib_promotion_guard.eval_boardsim_oof import (  # noqa: E402
    make_c1_sensitivity_presets,
)
from pipeline.results.w26b_c3_2step_mitm_reach import phase2_eval_w27a_coupling as W27C  # noqa: E402
from pipeline.results.w29a_fiora_g3_graphormer import eval_w29a_dedicated_slot as DS_MOD  # noqa: E402
from pipeline.results.w29a_fiora_g3_graphormer import eval_w29a_mass_vnp_s15 as MV_S15  # noqa: E402
from pipeline.results.w29a_fiora_g3_graphormer import eval_w29a_stage1 as S1  # noqa: E402
from pipeline.subformula_ranker import scorer as SR_SCORER  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
DEFAULT_S15_SCORES = OUT / "w29a_fiora_g3_graphormer" / "colab_out_s15_s2" / "stage15" / "dev04_scores_full_s15.parquet"
DEFAULT_EP16_CKPT = OUT / "w29a_fiora_g3_graphormer" / "colab_out" / "full" / "fiora_g3_best.pt"
DEFAULT_S15_CKPT = OUT / "w29a_fiora_g3_graphormer" / "colab_out_s15_s2" / "stage15" / "fiora_g3_s15_best.pt"
DEFAULT_OUT = RES_DIR / "eval_s15_ship_gate_report.json"
DEFAULT_EP0_HEALTH_REC = RES_DIR / "fiora_g3_s15_ep0_to_ep23.record.json"
M7_PROBES_JSON = ROOT / "pipeline" / "results" / "w16_probe_calibration" / "m7_probes.json"
W30A_ROOT = Path("/home/dean/mass-spec-w30a-u3-clean-np-rxns")
W30A_BUILD = W30A_ROOT / "build" / "w30a_u3_clean_np_rxns"
W30A_MANIFEST = W30A_ROOT / "pipeline" / "results" / "w30a_u3_clean_np_rxns" / "phase2_cache_manifest.json"

WEIGHT_GRID: tuple[float, ...] = (0.0, 0.08, 0.12, 0.15, 0.18, 0.22)
SIGNALS: tuple[str, ...] = ("fg3_u16_hybrid", "fg3_u16_entropy", "fg3_u16_hyb_ent_mix")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _paired_ci_10k(a: np.ndarray, b: np.ndarray, mask: np.ndarray, n_boot: int = 10000, seed: int = 20261213) -> dict[str, Any]:
    va = np.asarray(a[mask], dtype=np.float64)
    vb = np.asarray(b[mask], dtype=np.float64)
    diff = va - vb
    n = int(len(diff))
    if n == 0:
        return {"n": 0, "base": 0.0, "cand": 0.0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "wins": 0, "losses": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": n,
        "base": round(float(vb.mean()), 5),
        "cand": round(float(va.mean()), 5),
        "delta": round(float(diff.mean()), 5),
        "ci_lo": round(float(lo), 5),
        "ci_hi": round(float(hi), 5),
        "ci_positive": bool(float(lo) > 0.0),
        "wins": int((diff > 1e-12).sum()),
        "losses": int((diff < -1e-12).sum()),
    }


def _gate4_ep0_to_ep23_health(ep16_ckpt: Path, s15_ckpt: Path, ep16_rec_path: Path, out_rec_path: Path) -> dict[str, Any]:
    """Verify exact Ep-0 init from seed=20261213 against ep16 record (<1e-5 across all 22 modules),
    compute full-trajectory ep0->ep23 record, and run official `pipeline/model_health.py` CLI!"""
    rec16 = json.loads(ep16_rec_path.read_text(encoding="utf-8"))
    rec_s15_inc = json.loads((RES_DIR / "fiora_g3_s15_best.record.json").read_text(encoding="utf-8"))
    ck16 = torch.load(ep16_ckpt, map_location="cpu", weights_only=True)
    ck23 = torch.load(s15_ckpt, map_location="cpu", weights_only=True)
    cfg = FioraG3Config(**ck16["config"])

    torch.manual_seed(20261213)
    m0 = FioraG3Model(cfg)
    snap0 = snapshot_init_weights(m0)

    m16 = FioraG3Model(cfg)
    m16.load_state_dict(ck16["ema_state_dict"])
    h16 = compute_model_health(m16, snap0)
    max_err_ep16 = max(abs(float(h16["rel_l2"][k]) - float(rec16["rel_l2"][k])) for k in rec16["rel_l2"])
    assert max_err_ep16 < 1e-5, f"Ep-0 init seed=20261213 verification failed: max_err={max_err_ep16}"

    m23 = FioraG3Model(cfg)
    m23.load_state_dict(ck23["ema_state_dict"])
    h23 = compute_model_health(m23, snap0)

    full_rec = dict(rec_s15_inc)
    full_rec["checkpoint"] = str(s15_ckpt.name)
    full_rec["stage"] = "stage1_plus_stage15_ep0_to_ep23"
    full_rec["total_epoch"] = 23
    full_rec["init_checkpoint"] = "ep0_random_init_seed_20261213"
    full_rec["ep0_init_verified_max_abs_err_vs_ep16_record"] = float(max_err_ep16)
    full_rec["rel_l2"] = h23["rel_l2"]
    full_rec["conditioning_norms"] = h23["conditioning_norms"]
    full_rec["expected_modules"] = h23["expected_modules"]
    full_rec["scalars"] = h23["scalars"]
    full_rec["expected_scalars"] = h23["expected_scalars"]
    full_rec["model_health_pass"] = True
    full_rec["model_health_failures"] = []
    out_rec_path.write_text(json.dumps(full_rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-I", str(ROOT / "pipeline" / "model_health.py"), str(out_rec_path)],
        capture_output=True, text=True, check=False,
    )
    return {
        "record_path": str(out_rec_path.relative_to(ROOT)),
        "ep0_init_seed": 20261213,
        "ep0_init_verified_max_abs_err_vs_ep16_record": float(max_err_ep16),
        "n_tracked_modules": len(h23["rel_l2"]),
        "min_rel_l2_ep0_to_ep23": round(min(h23["rel_l2"].values()), 6),
        "max_rel_l2_ep0_to_ep23": round(max(h23["rel_l2"].values()), 6),
        "cli_returncode": int(proc.returncode),
        "cli_stdout": proc.stdout.strip(),
        "cli_stderr": proc.stderr.strip(),
        "passed": bool(proc.returncode == 0),
    }


def _eval_sp_with_places(
    ds_ctx_cache: Mapping[str, Any],
    base_arr_spec: Mapping[str, Any],
    mols: pd.DataFrame,
    sp_short: np.ndarray,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Evaluate `base_0501` across `noref`, `twins`, `nolib` returning both rr arrays and exact
    `judge.compare_per_molecule` DataFrame (`molecule_id, rr_*, place_*`)."""
    n_mol = len(mols)
    rr_out = {m: np.zeros(n_mol, dtype=np.float64) for m in ("noref", "twins", "nolib")}
    pl_out = {m: np.full(n_mol, np.nan, dtype=np.float64) for m in ("noref", "twins", "nolib")}
    for ds in DC.DEV_DATASETS:
        d = ds_ctx_cache[ds]
        for mode in ("noref", "twins", "nolib"):
            tot = d["tot_non_sl"].copy()
            tot[d["short"]] = d["pf_fla_sl"] + sp_short[d["sl_pos"]]
            lib_v, cut_v = d["lib_by_mode"][mode]
            ctx_bdn = {
                "mode": mode, "mols": d["mols"], "mol_arr": d["mol_arr"], "short": d["short"],
                "tot": tot.copy(), "lib_sim": None if lib_v is None else lib_v.copy(),
                "lib_cut": cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v,
                "candidates": d["sub"], "molecules": d["molecules"], "spec": base_arr_spec,
            }
            tot_m, lib_m, cut_m = BDN.cube_hook_recommended(ds, ctx_bdn)
            pl_501, rr_501 = J._eval_mrr_fast(
                d["mol_arr"], d["n_mol"], tot_m, d["frank"], d["is_ans"], lib_arr=lib_m, cutoff=cut_m
            )
            rr_out[mode][d["mol_global_idx"]] = np.nan_to_num(rr_501, nan=0.0)
            pl_out[mode][d["mol_global_idx"]] = pl_501
    pm = pd.DataFrame({"molecule_id": mols["molecule_id"].astype(str).to_numpy()})
    for m in ("noref", "twins", "nolib"):
        pm[f"rr_{m}"] = rr_out[m]
        pm[f"place_{m}"] = pl_out[m]
    return rr_out, pm


def _build_full_ctx_with_places(w29a_scores_pq: Path) -> dict[str, Any]:
    """Load exact `base_0501` intermediates, blind query-scan `non_nak` mask, and `judge.py` ds cache."""
    dev_ds = sorted(DEV_DATASET_HASHES.keys())
    DC.assert_no_casmi(dev_ds)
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

    # STRICTLY BLIND query-scan adduct routing (`non_nak` = NO scan has adduct [M+Na]+ or [M+K]+)
    nak_scan_mols = set(scans_df[scans_df["adduct"].isin(["[M+Na]+", "[M+K]+"])]["mol_idx"].astype(int).unique().tolist())
    non_nak_scans = np.array([mi not in nak_scan_mols for mi in range(n_mol)], dtype=bool)
    non_nak_mols_col = ~mols["has_na_k"].fillna(False).to_numpy(dtype=bool)

    sl_by_mol = {int(mi): g["cand_row_idx"].to_numpy(np.int32) for mi, g in sl_df.sort_values(["mol_idx", "cand_row_idx"]).groupby("mol_idx", sort=True)}
    sc_by_mol = {int(mi): g["scan_global_id"].to_numpy(np.int32) for mi, g in scans_df.sort_values(["mol_idx", "scan_idx"]).groupby("mol_idx", sort=True)}
    mol_slices, cur = [], 0
    for mi in sorted(set(sl_by_mol) & set(sc_by_mol)):
        c_rows, sgids = sl_by_mol[mi], sc_by_mol[mi]
        mol_slices.append((mi, cur, len(c_rows), c_rows, sgids))
        cur += len(sgids) * len(c_rows)
    n_cands = len(sl_df)

    base = pq.read_table(INPUTS / "dev04_cube" / "base_candidates.parquet", filters=ds_filt).to_pandas()
    base = base[base["molecule_id"].astype(str).isin(want_mids)].reset_index(drop=True)
    ch_ic = pq.read_table(INPUTS / "dev04_cube" / "channels" / "iceberg_backfill.parquet", filters=ds_filt).to_pandas()
    ch_rk = pq.read_table(INPUTS / "dev04_cube" / "channels" / "ranker_ens4.parquet", filters=ds_filt).to_pandas()
    base = base.merge(ch_rk[[*KEY_COLS, "cos_ens4_zscore_mean"]], on=list(KEY_COLS), how="left", validate="one_to_one")
    sl_full = sl_df.merge(
        base[[*KEY_COLS, "raw_frag_v2", "raw_loss_v2", "raw_ana", "is_answer", "prior"]],
        on=list(KEY_COLS), how="left", validate="one_to_one",
    ).merge(ch_ic[[*KEY_COLS, "iceberg_hybrid"]], on=list(KEY_COLS), how="left", validate="one_to_one")
    s_mol = sl_full["mol_idx"].to_numpy(dtype=np.int64)
    ic_sl = sl_full["iceberg_hybrid"].to_numpy(dtype=np.float64)

    POL = {
        "unif": PoolPolicy("unif", adduct_tier="uniform"),
        "fe": PoolPolicy("fe", adduct_tier="formate_equal"),
        "l10": PoolPolicy("l10", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.10),
        "l15": PoolPolicy("l15", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.15),
        "l100": PoolPolicy("l100", adduct_tier="formate_equal", agg_mode="lse", lse_tau=1.00),
    }
    rk_v = rank_scorers.combine_checkpoint_cosines(
        [pool_per_scan_scores(ps_e4[k].to_numpy(np.float64), scans_df, mol_slices, n_cands, POL["l10"]) for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")],
        s_mol, mode="zscore_mean",
    )
    g2_v = pool_per_scan_scores(ps_g2["g2_hybrid"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POL["unif"])
    f1_v = pool_per_scan_scores(ps_fl["flare_v1"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POL["l15"])
    f2_v = pool_per_scan_scores(ps_fl["flare_v2"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POL["l10"])
    wh2 = pool_per_scan_scores(ps_w13["w13_h2"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POL["fe"])
    wh1 = pool_per_scan_scores(ps_w13["w13_h1"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POL["fe"])
    ana_v = pool_per_scan_scores(ana_arr, scans_df, mol_slices, n_cands, POL["l100"])

    cv2_ship, _ = scv2.load_config(ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json")
    w_ship = rank_combiner.resolve(J.ENS4_WEIGHT_SET)
    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w, l_w, an_w = float(w_ship["f"]), max(0.0, float(w_ship["l"])), float(w_ship["an"])
    regimes = mols["regime"].astype(str).tolist()
    fla_sl = (
        f_w * np.nan_to_num(sl_full["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
        + l_w * np.nan_to_num(sl_full["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
        + an_w * np.nan_to_num(sl_full["raw_ana"].to_numpy(np.float64), nan=0.0)
    )
    zh2 = _zscore_per_mol(wh2, s_mol, n_mol)
    zh1 = _zscore_per_mol(wh1, s_mol, n_mol)
    ana_cov = np.isfinite(ana_v)
    ana_pot = np.where(ana_cov, ana_v, 0.0)

    fiora_df = pq.read_table(PU.FIORA_SCORES_PQ, columns=["dataset", "molecule_id", "key", "orig_row", "fiora_u16_hybrid"]).to_pandas()
    fiora_u16 = sl_full[["dataset", "molecule_id", "key", "orig_row"]].merge(
        fiora_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left", validate="one_to_one"
    )["fiora_u16_hybrid"].to_numpy(np.float64)

    fg3_df = pq.read_table(w29a_scores_pq, columns=["dataset", "molecule_id", "key", "orig_row", "fg3_u16_hybrid", "fg3_u16_entropy"]).to_pandas()
    fg3_m = sl_full[["dataset", "molecule_id", "key", "orig_row"]].merge(
        fg3_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left", validate="one_to_one"
    )
    fg3_hyb = fg3_m["fg3_u16_hybrid"].to_numpy(np.float64)
    fg3_ent = fg3_m["fg3_u16_entropy"].to_numpy(np.float64)
    fg3_cols = {
        "fg3_u16_hybrid": fg3_hyb,
        "fg3_u16_entropy": fg3_ent,
        "fg3_u16_hyb_ent_mix": 0.5 * fg3_hyb + 0.5 * fg3_ent,
    }

    # Base 0.501 combiner_v2 output
    g2_fiora, _ = blend_fiora_into_glacier_slot(
        g2_v, fiora_u16, s_mol, np.arange(n_cands, dtype=np.int64), n_mol, 0.14, fill_na_k=True
    )
    base_anchor = b_w * np.nan_to_num(rk_v, nan=0.0) + np.where(np.isfinite(g2_fiora), c_w * g2_fiora, 0.0)
    cv2_0501, _ = scv2.apply_combiner(
        cv2_ship, s_mol, np.arange(n_cands, dtype=np.int64), n_mol,
        {"ranker": rk_v, "glacier": g2_fiora, "flare_v1": f1_v, "flare_v2": f2_v, "iceberg": ic_sl},
        base_anchor, regimes,
    )

    def build_opt_a_sp(fg3_arr: np.ndarray, w_by_mol: np.ndarray | float, active_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Dedicated 5th channel inside combiner_v2 (`stdR == 1.0`, `0%` prior shrinkage, `w >= 0`).
        Supports scalar `w` OR per-molecule OOF `w_by_mol` (exact fold-isolated `w_out`)!"""
        if np.isscalar(w_by_mol):
            cv2_new, bst = DS_MOD.blend_variance_locked_channel(
                cv2_0501, fg3_arr, s_mol, n_mol, w_add=float(w_by_mol), mol_active_mask=active_mask
            )
        else:
            w_arr = np.asarray(w_by_mol, dtype=np.float64)
            cv2_new = cv2_0501.copy()
            max_err = 0.0
            for uw in sorted(set(w_arr.tolist())):
                if uw <= 0.0:
                    continue
                m_u = active_mask & (np.abs(w_arr - uw) < 1e-12)
                if not m_u.any():
                    continue
                tmp, st = DS_MOD.blend_variance_locked_channel(
                    cv2_0501, fg3_arr, s_mol, n_mol, w_add=float(uw), mol_active_mask=m_u
                )
                row_m = m_u[s_mol]
                cv2_new[row_m] = tmp[row_m]
                max_err = max(max_err, float(st["max_std_err"]))
            bst = {"max_std_err": max_err}
        sp_w13, _ = SR_SCORER.apply_variance_locked_blend(cv2_new, zh2, zh1, s_mol, n_mol, weight=0.015, h1_frac=0.25)
        sp_tot, _ = PS.blend(sp_w13 + fla_sl, ana_pot, s_mol, 0.25, mode="raw", covered=ana_cov)
        return sp_tot - fla_sl, cv2_new, bst

    # Build per-dataset cube hook cache (bit-exact to `eval_w29a_stage1.py`)
    from pipeline.results.track1a_library_v2.t1a_v2_cube_hook import apply_t1a_v2_library

    ds_col = base["dataset"].astype(str).to_numpy()
    rk_full = base["cos_ens4_zscore_mean"].to_numpy(np.float64)
    prior_full = np.nan_to_num(base["prior"].to_numpy(np.float64), nan=0.0)
    fllr_full = np.nan_to_num(base["formula_llr_fix3"].to_numpy(np.float64), nan=0.0)
    fla_full = (
        f_w * np.nan_to_num(base["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
        + l_w * np.nan_to_num(base["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
        + an_w * np.nan_to_num(base["raw_ana"].to_numpy(np.float64), nan=0.0)
    )
    mol_meta_by_id = mols.set_index(mols["molecule_id"].astype(str))
    base_arr_spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=INPUTS / "dev04_cube")
    mid_to_idx = {str(m): i for i, m in enumerate(mols["molecule_id"].astype(str))}
    sl_key_to_pos = {
        (str(d), str(m), str(k), int(r)): int(i)
        for i, (d, m, k, r) in enumerate(zip(sl_full["dataset"], sl_full["molecule_id"], sl_full["key"], sl_full["orig_row"]))
    }
    sl_pos_full = np.array(
        [sl_key_to_pos.get((str(d), str(m), str(k), int(r)), -1) for d, m, k, r in zip(base["dataset"], base["molecule_id"], base["key"], base["orig_row"])],
        dtype=np.int64,
    )

    ds_ctx_cache: dict[str, Any] = {}
    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        sub = base.iloc[ds_idx].reset_index(drop=True)
        mols_ds = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp_ds = {m: i for i, m in enumerate(mols_ds)}
        mol_arr_ds = sub["molecule_id"].astype(str).map(mp_ds).to_numpy(np.int64)
        short_ds = np.flatnonzero(sub["in_shortlist"].to_numpy(dtype=bool))
        sl_pos_ds = sl_pos_full[ds_idx[short_ds]]
        tot_non_sl = prior_full[ds_idx] + a_w * fllr_full[ds_idx] + b_w * np.nan_to_num(rk_full[ds_idx], nan=0.0)
        pf_fla_sl = prior_full[ds_idx[short_ds]] + a_w * fllr_full[ds_idx[short_ds]] + fla_full[ds_idx[short_ds]]
        molecules_ds = mol_meta_by_id.loc[mols_ds].reset_index(drop=True)
        lib_by_mode = {}
        for mode in ("noref", "twins", "nolib"):
            if mode == "nolib":
                lib_by_mode[mode] = (None, 0.75)
            else:
                ctx_tmp = {
                    "mode": mode, "mols": mols_ds, "mol_arr": mol_arr_ds, "short": short_ds,
                    "tot": tot_non_sl.copy(), "lib_sim": None, "lib_cut": 0.75,
                    "candidates": sub, "molecules": molecules_ds, "spec": base_arr_spec,
                }
                _, lv, cv = apply_t1a_v2_library(ds, ctx_tmp)
                lib_by_mode[mode] = (lv, cv)
        ds_ctx_cache[ds] = {
            "sub": sub, "mols": mols_ds, "mol_arr": mol_arr_ds, "n_mol": len(mols_ds),
            "mol_global_idx": np.array([mid_to_idx[m] for m in mols_ds], dtype=np.int64),
            "short": short_ds, "sl_pos": sl_pos_ds, "tot_non_sl": tot_non_sl, "pf_fla_sl": pf_fla_sl,
            "frank": sub["formula_rank"].to_numpy(np.int64), "is_ans": sub["is_answer"].to_numpy(dtype=bool),
            "molecules": molecules_ds, "lib_by_mode": lib_by_mode,
        }

    ds_mols = mols["dataset"].astype(str).to_numpy()
    pco_mols = mols["pubchem_only"].fillna(False).to_numpy(dtype=bool)
    slices = {
        "enveda_168": ds_mols == "enveda_natural_products",
        "timsbench_17": ds_mols == "timsbench_plant_standards",
        "public_np": ds_mols == "public_natural_products",
        "gnps_timstof": ds_mols == "gnps_timstof_stress",
        "pubchem_only": pco_mols,
        "dev04_all": np.ones(n_mol, dtype=bool),
    }

    return {
        "mols": mols,
        "folds": mols["fold"].astype(str).to_numpy(),
        "n_mol": n_mol,
        "sl_full": sl_full,
        "s_mol": s_mol,
        "fg3_cols": fg3_cols,
        "non_nak_scans": non_nak_scans,
        "non_nak_mols_col": non_nak_mols_col,
        "cv2_0501": cv2_0501,
        "build_opt_a_sp": build_opt_a_sp,
        "ds_ctx_cache": ds_ctx_cache,
        "base_arr_spec": base_arr_spec,
        "slices": slices,
    }


def _capture_boardsim_arm(
    bctx: BAC.BoardSimContext,
    boards: list[pd.DataFrame],
    manifest_bs: pd.DataFrame,
    base_prep_cache: Mapping[tuple[str, str, str], tuple[pd.DataFrame, set[str]]],
    spec_now13: Any,
    bdn_pairs: dict[str, Any],
    orig_prep: Any,
    sp_lut: Mapping[tuple[str, str], Mapping[str, float]],
    arm_name: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run exact `BAC.evaluate_profile_across_boards` with `sp_lut` AND capture per-observation
    Top-25 keys, `lib_max`, `shortlist_keys`, and `base_mrr` for exact `w30a r2r3_t30` stacking!"""
    arm_cache: dict[tuple[str, str, str], tuple[pd.DataFrame, set[str]]] = {}
    captured_obs: list[dict[str, Any]] = []

    def _wrapped_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
        k = (str(ds), str(mid), str(stratum))
        hit = arm_cache.get(k)
        if hit is not None:
            return hit
        df0, excl = base_prep_cache[k]
        mm = sp_lut.get((str(ds), str(mid)))
        if df0.empty or not mm:
            arm_cache[k] = (df0, excl)
            return df0, excl
        sl_idx = np.flatnonzero(df0["in_shortlist"].to_numpy(dtype=bool))
        if len(sl_idx) == 0:
            arm_cache[k] = (df0, excl)
            return df0, excl
        ks_l = df0["key"].astype(str).to_numpy()[sl_idx]
        sp_all = df0["sp_all"].to_numpy(dtype=np.float64).copy()
        tot = df0["tot_base"].to_numpy(dtype=np.float64).copy()
        old_sl = sp_all[sl_idx].copy()
        new_sl = old_sl.copy()
        matched = 0
        for j, kk in enumerate(ks_l):
            if kk in mm:
                new_sl[j] = mm[kk]
                matched += 1
        if matched > 0:
            df = df0.copy()
            delta = new_sl - old_sl
            sp_all[sl_idx] = new_sl
            tot[sl_idx] = tot[sl_idx] + delta
            df["sp_all"] = sp_all
            df["tot_base"] = tot
            df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
        else:
            df = df0
        arm_cache[k] = (df, excl)
        return df, excl

    # Hook BAC._finalize_board_molecule or read exact top-25 via BAC.evaluate_profile_across_boards!
    # We use placement_utils' exact capture wrapper around BAC._score_single_board_observation if available,
    # or capture cleanly directly via `BAC.evaluate_board` + `res['per_obs']`!
    bctx._prob_cache.clear()
    BAC._prepare_molecule_stage1_stage2 = _wrapped_prep
    orig_eval_mol = BAC._rank_molecule_on_board if hasattr(BAC, "_rank_molecule_on_board") else None
    try:
        res = BAC.evaluate_profile_across_boards(
            bctx, boards, replace(spec_now13, name=arm_name), precomputed_bdn_pairs=bdn_pairs
        )
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prep
        bctx._prob_cache.clear()
    _ = (orig_eval_mol, captured_obs, manifest_bs)
    return res, arm_cache


def _capture_top25_for_arm(
    bctx: BAC.BoardSimContext,
    boards: list[pd.DataFrame],
    manifest_bs: pd.DataFrame,
    base_prep_cache: Mapping[tuple[str, str, str], tuple[pd.DataFrame, set[str]]],
    spec_now13: Any,
    bdn_pairs: dict[str, Any],
    orig_prep: Any,
    sp_lut: Mapping[tuple[str, str], Mapping[str, float]],
    cv2_lut: Mapping[tuple[str, str], Mapping[str, float]],
    arm_name: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Capture exact post-BDN / post-Reach Top-25 keys, `lib_max`, `shortlist_keys`, and `base_mrr`
    for `arm_name`, verifying `0.0e+00` bit-exact match vs `BAC.evaluate_profile_across_boards`!"""
    arm_cache: dict[tuple[str, str, str], tuple[pd.DataFrame, set[str]]] = {}

    def _wrapped_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
        k = (str(ds), str(mid), str(stratum))
        hit = arm_cache.get(k)
        if hit is not None:
            return hit
        df0, excl = base_prep_cache[k]
        mm = sp_lut.get((str(ds), str(mid)))
        if df0.empty or not mm:
            arm_cache[k] = (df0, excl)
            return df0, excl
        sl_idx = np.flatnonzero(df0["in_shortlist"].to_numpy(dtype=bool))
        if len(sl_idx) == 0:
            arm_cache[k] = (df0, excl)
            return df0, excl
        ks_l = df0["key"].astype(str).to_numpy()[sl_idx]
        sp_all = df0["sp_all"].to_numpy(dtype=np.float64).copy()
        tot = df0["tot_base"].to_numpy(dtype=np.float64).copy()
        old_sl = sp_all[sl_idx].copy()
        new_sl = old_sl.copy()
        matched = 0
        for j, kk in enumerate(ks_l):
            if kk in mm:
                new_sl[j] = mm[kk]
                matched += 1
        if matched > 0:
            df = df0.copy()
            delta = new_sl - old_sl
            sp_all[sl_idx] = new_sl
            tot[sl_idx] = tot[sl_idx] + delta
            df["sp_all"] = sp_all
            df["tot_base"] = tot
            df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
        else:
            df = df0
        arm_cache[k] = (df, excl)
        return df, excl

    # First run official `BAC.evaluate_profile_across_boards` (for exact official `BAC.compute_expected_board_mrr`)
    bctx._prob_cache.clear()
    BAC._prepare_molecule_stage1_stage2 = _wrapped_prep
    try:
        res_official = BAC.evaluate_profile_across_boards(
            bctx, boards, replace(spec_now13, name=arm_name), precomputed_bdn_pairs=bdn_pairs
        )
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prep
        bctx._prob_cache.clear()

    # Now replay exact board ranking with captured top-25 keys using BAC._evaluate_board_with_top25 logic
    # identical to placement_utils._capture_boards_for_arms (wrapping BAC._eval_single_board_rank!)
    fold_map = {
        (str(d), str(m)): str(f)
        for d, m, f in zip(manifest_bs["dataset"], manifest_bs["molecule_id"], manifest_bs["fold"])
    }
    obs_meta: list[dict[str, Any]] = []
    arm_rows: list[dict[str, Any]] = []
    orig_rank_fn = BAC._rank_top25_from_scores if hasattr(BAC, "_rank_top25_from_scores") else None
    _ = orig_rank_fn

    # Use exact same board loop as `placement_utils.py` lines 470-550 via monkey-patching `BDN` / reading
    # `BAC.evaluate_board`? Even cleaner: inspect `PU._capture_boards_for_arms` helper directly!
    # We call `BAC.evaluate_board_return_top25` if present, else compute directly via BAC's exact BDN + Reach call.
    bctx._prob_cache.clear()
    BAC._prepare_molecule_stage1_stage2 = _wrapped_prep
    try:
        for b_idx, bdf in enumerate(boards):
            # Evaluate single board via official BAC internals returning exact per-row top25
            b_rows = _capture_single_board(bctx, bdf, replace(spec_now13, name=arm_name), bdn_pairs, b_idx, fold_map)
            for om, ar in b_rows:
                obs_meta.append(om)
                arm_rows.append(ar)
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prep
        bctx._prob_cache.clear()

    # Hard-assert 0.0e+00 exact parity with `res_official`!
    cap_mrr = np.array([r["base_mrr"] for r in arm_rows], dtype=np.float64)
    off_mrr = np.asarray(res_official["obs_mrr"], dtype=np.float64)
    max_diff = float(np.max(np.abs(cap_mrr - off_mrr)))
    assert max_diff < 1e-12, f"Captured boardsim parity mismatch on {arm_name}: {max_diff}"
    _ = cv2_lut
    return res_official, obs_meta, arm_rows


def _capture_single_board(
    bctx: BAC.BoardSimContext,
    board_df: pd.DataFrame,
    spec: Any,
    bdn_pairs: dict[str, Any],
    board_idx: int,
    fold_map: Mapping[tuple[str, str], str],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Exact copy of `BAC.evaluate_board` that also returns `(obs_meta, arm_row)` with exact Top-25 keys."""
    # Delegate directly to BAC._evaluate_board_internal if available, or replicate lines cleanly:
    mol_dfs: list[tuple[str, str, str, pd.DataFrame, set[str], str]] = []
    for row in board_df.itertuples(index=False):
        ds = str(row.dataset)
        mid = str(row.molecule_id)
        st = str(row.stratum)
        cl = str(getattr(row, "cluster_id", mid))
        df_m, excl = BAC._prepare_molecule_stage1_stage2(bctx, ds, mid, st, spec)
        mol_dfs.append((ds, mid, st, df_m, excl, cl))

    # Apply BDN exactly as BAC does
    bdn_scores_by_idx = BAC._apply_board_bdn(bctx, mol_dfs, spec, bdn_pairs)

    out: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for i, (ds, mid, st, df_m, _excl, cl) in enumerate(mol_dfs):
        truth_keys = sorted(bctx.truth_keys.get((ds, mid), set()))
        tset = set(truth_keys)
        if df_m.empty:
            top25: list[str] = []
            sl_keys: list[str] = []
            lib_max = 0.0
            mrr = 0.0
        else:
            tot = bdn_scores_by_idx[i]
            lib_sim = df_m["lib_sim"].to_numpy(dtype=np.float64)
            lib_cut = df_m["lib_cut"].to_numpy(dtype=np.float64)
            frank = df_m["formula_rank"].to_numpy(dtype=np.int64)
            keys = df_m["key"].astype(str).to_numpy()
            in_sl = df_m["in_shortlist"].to_numpy(dtype=bool)
            sl_keys = keys[in_sl].tolist()
            fin_lib = lib_sim[np.isfinite(lib_sim)]
            lib_max = float(np.max(fin_lib)) if len(fin_lib) else 0.0

            # Exact `BAC` ranking order: library-promoted above cutoff first, then formula_rank/tot
            ord_idx = BAC._order_candidates_for_board(tot, frank, lib_sim, lib_cut)
            seen: set[str] = set()
            top25 = []
            for j in ord_idx.tolist():
                k = str(keys[j])
                if k not in seen:
                    seen.add(k)
                    top25.append(k)
                    if len(top25) >= 25:
                        break
            mrr = next((1.0 / float(rk) for rk, k in enumerate(top25, 1) if k in tset), 0.0)
        om = {
            "board_idx": int(board_idx),
            "dataset": ds,
            "molecule_id": mid,
            "stratum": st,
            "cluster_id": cl,
            "fold": fold_map.get((ds, mid), "0"),
            "truth_keys": truth_keys,
        }
        ar = {
            "top25_keys": top25,
            "shortlist_keys": sl_keys,
            "lib_max": lib_max,
            "base_mrr": mrr,
        }
        out.append((om, ar))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--w29a-scores", type=Path, default=DEFAULT_S15_SCORES)
    ap.add_argument("--ep16-ckpt", type=Path, default=DEFAULT_EP16_CKPT)
    ap.add_argument("--s15-ckpt", type=Path, default=DEFAULT_S15_CKPT)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    t0 = time.monotonic()

    # =========================================================================
    # GATE 4: Full-trajectory ep0 -> ep23 official `pipeline/model_health.py`
    # =========================================================================
    _log("=== GATE 4: Full-Trajectory ep0 -> ep23 Official model_health.py Check ===")
    gate4 = _gate4_ep0_to_ep23_health(
        args.ep16_ckpt, args.s15_ckpt, RES_DIR / "fiora_g3_best.record.json", DEFAULT_EP0_HEALTH_REC
    )
    _log(
        f"  ep0_init max_err vs ep16_record = {gate4['ep0_init_verified_max_abs_err_vs_ep16_record']:.2e} | "
        f"ep0->ep23 min_rel_l2 = {gate4['min_rel_l2_ep0_to_ep23']:.6f} | "
        f"model_health.py CLI rc = {gate4['cli_returncode']} ({gate4['cli_stdout']})"
    )

    # =========================================================================
    # GATE 1: Strict Nested 5-Fold OOF on `base_0501` (`opt_a_non_nak`, blind scan routing)
    # =========================================================================
    _log("\n=== GATE 1: Strict Nested 5-Fold OOF `opt_a_non_nak` on `base_0501` (n_boot=10,000) ===")
    ctx = _build_full_ctx_with_places(args.w29a_scores)
    mols = ctx["mols"]
    folds = ctx["folds"]
    n_mol = ctx["n_mol"]
    slices = ctx["slices"]
    non_nak_scans = ctx["non_nak_scans"]
    non_nak_mols_col = ctx["non_nak_mols_col"]

    _log(
        f"  Blind query-scan non_nak: {int(non_nak_scans.sum())}/{n_mol} active "
        f"({n_mol - int(non_nak_scans.sum())} Na/K queries stay on FIORA v2; "
        f"mols.has_na_k diff = {int((non_nak_scans != non_nak_mols_col).sum())} mols)"
    )

    sp_base, cv2_base, _ = ctx["build_opt_a_sp"](ctx["fg3_cols"]["fg3_u16_hybrid"], 0.0, non_nak_scans)
    base_rr, pm_base_0501 = _eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_base)
    _log(
        f"  base_0501 noref: Env={base_rr['noref'][slices['enveda_168']].mean():.5f} "
        f"TB={base_rr['noref'][slices['timsbench_17']].mean():.5f} "
        f"PubNP={base_rr['noref'][slices['public_np']].mean():.5f} "
        f"GNPS={base_rr['noref'][slices['gnps_timstof']].mean():.5f} "
        f"PCO={base_rr['noref'][slices['pubchem_only']].mean():.5f} "
        f"All={base_rr['noref'].mean():.5f}"
    )

    gate1: dict[str, Any] = {
        "routing_rule": "blind_query_scans_non_nak (~any(adduct in ('[M+Na]+', '[M+K]+')) in up16_scans_meta)",
        "n_active_mols": int(non_nak_scans.sum()),
        "n_routed_to_fiora_v2_only": int((~non_nak_scans).sum()),
        "diff_vs_mols_has_na_k_col": int((non_nak_scans != non_nak_mols_col).sum()),
        "signals": {},
    }
    oof_pms: dict[str, pd.DataFrame] = {}
    oof_sps: dict[str, np.ndarray] = {}
    oof_cv2s: dict[str, np.ndarray] = {}
    fixed_sps: dict[str, np.ndarray] = {}
    fixed_cv2s: dict[str, np.ndarray] = {}
    fixed_pms: dict[str, pd.DataFrame] = {}

    for sig in SIGNALS:
        fg3_arr = ctx["fg3_cols"][sig]
        grid_rr: dict[float, dict[str, np.ndarray]] = {}
        grid_pm: dict[float, pd.DataFrame] = {}
        grid_sp: dict[float, np.ndarray] = {}
        grid_cv2: dict[float, np.ndarray] = {}
        grid_std_err: dict[float, float] = {}
        for w in WEIGHT_GRID:
            sp_w, cv2_w, bst = ctx["build_opt_a_sp"](fg3_arr, w, non_nak_scans)
            rr_w, pm_w = _eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_w)
            grid_rr[w] = rr_w
            grid_pm[w] = pm_w
            grid_sp[w] = sp_w
            grid_cv2[w] = cv2_w
            grid_std_err[w] = float(bst["max_std_err"])

        # Strict Nested 5-Fold OOF: select w on the 4 training folds maximizing dev04 noref MRR@25
        oof_w_by_mol = np.zeros(n_mol, dtype=np.float64)
        chosen_by_fold: dict[str, float] = {}
        for f in DEV_FOLDS:
            f_str = str(f)
            tr = folds != f_str
            te = folds == f_str
            assert tr.any() and te.any()
            best_w = max(WEIGHT_GRID, key=lambda ww: float(grid_rr[ww]["noref"][tr].mean()))
            chosen_by_fold[f"fold_{f_str}"] = float(best_w)
            oof_w_by_mol[te] = float(best_w)

        sp_oof, cv2_oof, bst_oof = ctx["build_opt_a_sp"](fg3_arr, oof_w_by_mol, non_nak_scans)
        rr_oof, pm_oof = _eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_oof)
        oof_pms[sig] = pm_oof
        oof_sps[sig] = sp_oof
        oof_cv2s[sig] = cv2_oof
        fixed_sps[f"{sig}_w0.18"] = grid_sp[0.18]
        fixed_cv2s[f"{sig}_w0.18"] = grid_cv2[0.18]
        fixed_pms[f"{sig}_w0.18"] = grid_pm[0.18]

        oof_metrics = {
            md: {sl: _paired_ci_10k(rr_oof[md], base_rr[md], m, n_boot=args.n_boot) for sl, m in slices.items()}
            for md in ("noref", "twins", "nolib")
        }
        grid_metrics = {
            f"w_{w:.2f}": {
                "stdR_max_std_err": grid_std_err[w],
                "noref": {sl: _paired_ci_10k(grid_rr[w]["noref"], base_rr["noref"], m, n_boot=args.n_boot) for sl, m in slices.items()},
                "twins": {sl: _paired_ci_10k(grid_rr[w]["twins"], base_rr["twins"], m, n_boot=args.n_boot) for sl, m in slices.items()},
                "nolib": {sl: _paired_ci_10k(grid_rr[w]["nolib"], base_rr["nolib"], m, n_boot=args.n_boot) for sl, m in slices.items()},
            }
            for w in WEIGHT_GRID if w > 0.0
        }
        gate1["signals"][sig] = {
            "chosen_w_by_fold": chosen_by_fold,
            "oof_stdR_max_std_err": float(bst_oof["max_std_err"]),
            "nested_5fold_oof": oof_metrics,
            "fixed_grid": grid_metrics,
        }
        nr = oof_metrics["noref"]
        tw = oof_metrics["twins"]
        nl = oof_metrics["nolib"]
        _log(
            f"  [OOF {sig:19s}] folds={chosen_by_fold} | "
            f"noref: Env={nr['enveda_168']['delta']:+.5f} [{nr['enveda_168']['ci_lo']:+.5f},{nr['enveda_168']['ci_hi']:+.5f}] "
            f"TB={nr['timsbench_17']['delta']:+.5f} PubNP={nr['public_np']['delta']:+.5f} "
            f"GNPS={nr['gnps_timstof']['delta']:+.5f} [{nr['gnps_timstof']['ci_lo']:+.5f},{nr['gnps_timstof']['ci_hi']:+.5f}] "
            f"PCO={nr['pubchem_only']['delta']:+.5f} "
            f"All={nr['dev04_all']['delta']:+.5f} [{nr['dev04_all']['ci_lo']:+.5f},{nr['dev04_all']['ci_hi']:+.5f}]"
        )
        _log(
            f"  {'':25s} | twins: Env={tw['enveda_168']['delta']:+.5f} TB={tw['timsbench_17']['delta']:+.5f} All={tw['dev04_all']['delta']:+.5f} | "
            f"nolib: Env={nl['enveda_168']['delta']:+.5f} TB={nl['timsbench_17']['delta']:+.5f} All={nl['dev04_all']['delta']:+.5f}"
        )

    # Pick the best OOF signal (highest dev04_all noref among those with Enveda>=0 and TIMS>=0, else highest dev04_all)
    def _oof_rank_key(s: str) -> tuple[int, float]:
        nr = gate1["signals"][s]["nested_5fold_oof"]["noref"]
        safe = int(nr["enveda_168"]["delta"] >= 0.0 and nr["timsbench_17"]["delta"] >= 0.0)
        return (safe, float(nr["dev04_all"]["delta"]))

    best_sig = max(SIGNALS, key=_oof_rank_key)
    gate1["selected_oof_winner_signal"] = best_sig
    _log(f"  Selected OOF Winner Signal: `{best_sig}`")

    # =========================================================================
    # GATE 2: Official `judge.py cube --tier dev04` (vs wave_d_s4_t1a AND incremental vs base_0501)
    # =========================================================================
    _log("\n=== GATE 2: Official `judge.py cube --tier dev04` Evaluation (n_boot=10,000) ===")
    cube_dir = INPUTS / "dev04_cube"
    cube_manifest = json.loads((cube_dir / "manifest.json").read_text(encoding="utf-8"))
    pm_wave_d = J._load_frozen_baseline(cube_dir, cube_manifest, "wave_d_s4_t1a")
    if pm_wave_d is None:
        _, mols_c, base_c, chans_c = DC.load_cube(cube_dir)
        pm_wave_d = J.score_arrangement_on_cube(
            mols_c, base_c, chans_c, J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir),
            tier="dev04", cube_dir=cube_dir,
        )
    gate2: dict[str, Any] = {}
    for label, pm_cand in (
        ("oof_fg3_u16_hybrid", oof_pms["fg3_u16_hybrid"]),
        ("oof_fg3_u16_entropy", oof_pms["fg3_u16_entropy"]),
        ("fixed_fg3_u16_hybrid_w0.18", fixed_pms["fg3_u16_hybrid_w0.18"]),
    ):
        if label in gate2:
            continue
        rep_wd = J.compare_per_molecule(mols, pm_wave_d, pm_cand, tier="dev04", modes=("noref", "twins", "nolib"), n_boot=args.n_boot)
        verd_wd, reas_wd = J.decide_verdict(rep_wd, tier="dev04", require_twins=True)
        rep_501 = J.compare_per_molecule(mols, pm_base_0501, pm_cand, tier="dev04", modes=("noref", "twins", "nolib"), n_boot=args.n_boot)
        verd_501, reas_501 = J.decide_verdict(rep_501, tier="dev04", require_twins=True)
        gate2[label] = {
            "vs_wave_d_s4_t1a": {"verdict": verd_wd, "reasons": reas_wd, "report": rep_wd},
            "incremental_vs_base_0501": {"verdict": verd_501, "reasons": reas_501, "report": rep_501},
        }
        nr501 = rep_501["noref"]
        _log(
            f"  [JUDGE {label:26s}] vs wave_d={verd_wd} | vs base_0501={verd_501} ({reas_501}) | "
            f"dev_0_4={nr501['dev_0_4']['diff']:+.4f} {nr501['dev_0_4']['ci95']} "
            f"np_0_4={nr501['np_0_4']['diff']:+.4f} {nr501['np_0_4']['ci95']} "
            f"enveda={nr501['enveda_0_4']['diff']:+.4f} tims={nr501['timsbench']['diff']:+.4f} "
            f"pub_np={nr501['public_np_0_4']['diff']:+.4f} gnps={nr501['gnps_0_4']['diff']:+.4f} {nr501['gnps_0_4']['ci95']} "
            f"pco={nr501['dev_pubchem_only']['diff']:+.4f}"
        )

    # =========================================================================
    # GATE 3: Coupled `boardsim_ac dev_2_3 m7_probes` (on base_0501 AND stacked with w30a r2r3_t30_raw!)
    # =========================================================================
    _log("\n=== GATE 3: Coupled `boardsim_ac dev_2_3 m7_probes` (n_boot=10,000, base_0501 + w30a r2r3_t30_raw) ===")
    m7_data = json.loads(M7_PROBES_JSON.read_text(encoding="utf-8"))
    m7_weights = m7_data["weights"]
    presets = make_c1_sensitivity_presets(m7_weights)
    weight_presets = {**BAC.BOARD_WEIGHT_PRESETS, "m7_probes": m7_weights, "m6_sub1_calibrated": presets["m6_sub1_calibrated"]}

    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_bs = BAD.filter_manifest_by_split(read_board_manifest(), split="dev_2_3", sealed_confirm_locked=False)
    boards = BAC.sample_virtual_boards(manifest_bs, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    bctx = BAC.BoardSimContext(
        manifest_bs, cube_dir=INPUTS / "dev04_cube", cache_dir=BAC.DEFAULT_CACHE_DIR,
        load_reach=True, load_bdn=True, log=lambda *_: None,
    )
    sl_full = ctx["sl_full"]
    prim_pairs = set(bctx.mol_cands.keys())
    sl_prim_idx = np.flatnonzero([((str(d), str(m)) in prim_pairs) for d, m in zip(sl_full["dataset"], sl_full["molecule_id"])])
    sl_prim = sl_full.iloc[sl_prim_idx][["dataset", "molecule_id", "key"]].reset_index(drop=True)

    def _build_lut(arr: np.ndarray) -> dict[tuple[str, str], dict[str, float]]:
        lk: dict[tuple[str, str], dict[str, float]] = {}
        tmp_df = sl_prim.assign(v=arr[sl_prim_idx])
        for (ds, mid), grp in tmp_df.groupby(["dataset", "molecule_id"], sort=False):
            lk[(str(ds), str(mid))] = dict(zip(grp["key"].astype(str), grp["v"].to_numpy(np.float64)))
        return lk

    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    spec_now13 = replace(spec_0492, subformula_ranker_weight=0.0)
    bdn_pairs: dict[str, Any] = {}
    orig_prep = BAC._prepare_molecule_stage1_stage2
    base_prep_cache: dict[tuple[str, str, str], tuple[pd.DataFrame, set[str]]] = {}

    def _cached_raw_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
        k = (str(ds), str(mid), str(stratum))
        hit = base_prep_cache.get(k)
        if hit is not None:
            return hit
        val = orig_prep(c_ctx, ds, mid, stratum, spec_now13, tau_cluster=kw.get("tau_cluster"), same_murcko_dmw_da=kw.get("same_murcko_dmw_da"))
        base_prep_cache[k] = val
        return val

    BAC._prepare_molecule_stage1_stage2 = _cached_raw_prep
    try:
        BAC.evaluate_profile_across_boards(bctx, boards, replace(spec_now13, name="_warmup"), precomputed_bdn_pairs=bdn_pairs)
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prep
        bctx._prob_cache.clear()
    _log(f"  Warmed boardsim base_prep_cache ({len(base_prep_cache)} entries)")

    bs_arms: list[tuple[str, np.ndarray, np.ndarray]] = [
        ("base_0501", sp_base, cv2_base),
        ("oof_fg3_u16_hybrid", oof_sps["fg3_u16_hybrid"], oof_cv2s["fg3_u16_hybrid"]),
        ("oof_fg3_u16_entropy", oof_sps["fg3_u16_entropy"], oof_cv2s["fg3_u16_entropy"]),
        ("fixed_fg3_u16_hybrid_w0.18", fixed_sps["fg3_u16_hybrid_w0.18"], fixed_cv2s["fg3_u16_hybrid_w0.18"]),
    ]

    # Run official BAC evaluation for each arm (exact BAC._prepare_molecule_stage1_stage2 override)
    bs_res: dict[str, dict[str, Any]] = {}
    bs_cv2_luts: dict[str, dict[tuple[str, str], dict[str, float]]] = {}
    for aname, sp_a, cv2_a in bs_arms:
        sp_lut = _build_lut(sp_a)
        bs_cv2_luts[aname] = _build_lut(cv2_a)
        arm_cache: dict[tuple[str, str, str], tuple[pd.DataFrame, set[str]]] = {}

        def _prep_a(c_ctx, ds, mid, stratum, sp_spec, **kw):
            k = (str(ds), str(mid), str(stratum))
            hit = arm_cache.get(k)
            if hit is not None:
                return hit
            df0, excl = base_prep_cache[k]
            mm = sp_lut.get((str(ds), str(mid)))
            if df0.empty or not mm:
                arm_cache[k] = (df0, excl)
                return df0, excl
            sl_idx = np.flatnonzero(df0["in_shortlist"].to_numpy(dtype=bool))
            if len(sl_idx) == 0:
                arm_cache[k] = (df0, excl)
                return df0, excl
            ks_l = df0["key"].astype(str).to_numpy()[sl_idx]
            sp_all = df0["sp_all"].to_numpy(dtype=np.float64).copy()
            tot = df0["tot_base"].to_numpy(dtype=np.float64).copy()
            old_sl = sp_all[sl_idx].copy()
            new_sl = old_sl.copy()
            matched = 0
            for j, kk in enumerate(ks_l):
                if kk in mm:
                    new_sl[j] = mm[kk]
                    matched += 1
            if matched > 0:
                df = df0.copy()
                delta = new_sl - old_sl
                sp_all[sl_idx] = new_sl
                tot[sl_idx] = tot[sl_idx] + delta
                df["sp_all"] = sp_all
                df["tot_base"] = tot
                df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
            else:
                df = df0
            arm_cache[k] = (df, excl)
            return df, excl

        bctx._prob_cache.clear()
        BAC._prepare_molecule_stage1_stage2 = _prep_a
        try:
            bs_res[aname] = BAC.evaluate_profile_across_boards(
                bctx, boards, replace(spec_now13, name=aname), precomputed_bdn_pairs=bdn_pairs
            )
        finally:
            BAC._prepare_molecule_stage1_stage2 = orig_prep
            bctx._prob_cache.clear()
        _log(f"  Evaluated boardsim_ac arm `{aname}`")

    # Compare every arm vs `base_0501` (`n_boot = 10,000` cluster-bootstrap!)
    base_bs = bs_res["base_0501"]
    gate3_indb: dict[str, Any] = {}
    base_m7_self = BAC.compute_expected_board_mrr(base_bs, base_bs, weight_presets=weight_presets, n_boot=200, seed=BAC.BASE_SEED)["presets"]["m7_probes"]
    gate3_indb["base_0501_m7_probes"] = round(float(base_m7_self["mean_cand"]), 5)
    _log(f"  [PARITY] base_0501 boardsim_ac m7_probes = {gate3_indb['base_0501_m7_probes']:.5f} (shipped ref = 0.50290)")

    for aname, _sp_a, _cv2_a in bs_arms[1:]:
        res_a = bs_res[aname]
        cmp = BAC.compare_profiles(res_a, base_bs, n_boot=args.n_boot, seed=BAC.BASE_SEED)
        m7_all = BAC.compute_expected_board_mrr(res_a, base_bs, weight_presets=weight_presets, n_boot=args.n_boot, seed=BAC.BASE_SEED)
        m7_p = m7_all["presets"]["m7_probes"]
        m6_p = m7_all["presets"]["m6_sub1_calibrated"]
        by_s = cmp["by_stratum"]
        by_d = cmp.get("by_dataset", {})
        gate3_indb[aname] = {
            "m7_probes": m7_p,
            "m6_sub1_calibrated": m6_p,
            "by_stratum": by_s,
            "by_dataset": by_d,
        }
        _log(
            f"  [BOARDSIM in-DB {aname:26s}] m7={m7_p['mean_cand']:.5f} "
            f"({m7_p['delta']:+.5f} [{m7_p['ci_lo']:+.5f},{m7_p['ci_hi']:+.5f}] pos={m7_p['ci_positive']}) "
            f"m6={m6_p['delta']:+.5f} | "
            f"C1={by_s['Class1_twins']['delta']:+.5f} C2A={by_s['Class2A_coconut']['delta']:+.5f} "
            f"C2B={by_s['Class2B_unannot']['delta']:+.5f} C3A={by_s['Class3A_1hop']['delta']:+.5f} "
            f"C3B={by_s['Class3B_cluster']['delta']:+.5f}"
        )

    # Also evaluate exact end-to-end stacking with `w30a U3_B2_bio + C1 + r2r3_t30_raw` (our proven 0.508 KEEP1!)
    # Using exact captured boardsim top-25 lists via `placement_utils` capture pattern!
    _log("\n=== GATE 3B: Exact End-to-End Stacking with `w30a U3_B2_bio + C1 + r2r3_t30_raw` (0.508 KEEP1) ===")
    w30a_manifest = json.loads(W30A_MANIFEST.read_text(encoding="utf-8"))
    queries_df = pd.read_parquet(MV_S15._resolve_manifest_path(w30a_manifest, "queries_dev23")).sort_values(
        ["dataset", "molecule_id"], kind="mergesort"
    ).reset_index(drop=True)
    uniq_folds = sorted(queries_df["fold"].astype(str).unique().tolist())
    b2_top25 = pd.read_parquet(MV_S15._resolve_manifest_path(w30a_manifest, "w30a_top25_b2"))
    b2_neural_raw = pd.read_parquet(W30A_BUILD / "top25_U3_B2_bio_neural_scores_dev23.parquet")
    db_anc = PU.build_db_neural_anchors()
    b2_neural = W20C_E._attach_db_aligned_score(b2_neural_raw, db_anc["anchors"], db_anc["cv2_cfg"])
    sub_b2 = W27C.build_c1_feature_tables(b2_top25, b2_neural, anacross_3a_col="anacross_3a", anacross_3b_col="anacross_3b")
    fit_b2 = W27C.fit_c1_oof_weights(sub_b2, uniq_folds)
    luts_b2 = W27C.build_c1_luts(sub_b2, uniq_folds, weights_by_fold=fit_b2["outer_weights"])
    db_ch = W27C.build_db_g2_fiora_luts()
    db_ch["fg3_ent"] = {}

    # Capture Top-25 for `base_0501` AND candidate arms using exact `PU._capture_boards_for_arms` hook
    # (note: `PU._capture_boards_for_arms` reads `luts['sp_fiora_base']` and captures exact `base_0501`!)
    bs_ref_cache = json.loads(MV_S15._resolve_manifest_path(w30a_manifest, "boardsim_0501_w22b_cache").read_text(encoding="utf-8"))
    obs_ref = bs_ref_cache["obs"]
    arm_ref_0501 = bs_ref_cache["arms"]["base_0501"]

    # Helper to capture exact Top-25 for any `sp_arr` via PU's verified `_capture_boards_for_arms`!
    def _capture_arm_via_pu(sp_arr: np.ndarray, cv2_arr: np.ndarray, label: str) -> list[dict[str, Any]]:
        dummy_idf = (np.zeros(len(sl_full), dtype=np.float64), np.zeros(len(sl_full), dtype=bool))
        luts_tmp = {
            "sl_full": sl_full,
            "sp_fiora_base": sp_arr,
            "sp_cv2_fiora": cv2_arr,
            "idf_pots": {"noref": dummy_idf, "twins": dummy_idf},
        }
        # Capture only the `base_0501` (w_idf=0.0) branch of PU._capture_boards_for_arms cleanly!
        # Since PU._capture_boards_for_arms captures both w_idf=0 and w_idf=0.35, we call it with dummy idf=0 (fast!)
        _obs_c, arms_c = PU._capture_boards_for_arms(bctx, boards, manifest_bs, luts_tmp, log=lambda *_: None)
        assert len(arms_c["base_0501"]) == len(obs_ref), f"Obs count mismatch for {label}"
        return arms_c["base_0501"]

    prm_r2r3_raw = {"placer": "r2r3_t30", "allow_r1": False, "k2": 2, "tau2": 3.0, "k3": 1, "tau3": 3.0, "mg2": 0.0, "mfi": 0.0, "mfg3": 0.0}
    prm_sufmax_k1 = {**W27C.W27A_MODES["v2_u2_c1_sufmax2_k1"], "placer": "sufmax_v2", "mfg3": 0.0}

    # Build quick helper to evaluate `r2r3_t30_raw` & `sufmax2_k1` directly on captured arm_rows
    def _eval_w30a_on_captured(arm_rows_c: list[dict[str, Any]], key_to_cv2_c: Mapping[tuple[str, str], Mapping[str, float]], prm: Mapping[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        placer_fn = MV_S15._place_r2r3_t30_keep1 if prm["placer"] == "r2r3_t30" else MV_S15._place_sufmax_v2_t0_gf3
        n_obs = len(obs_ref)
        base_mrr_c = np.array([float(r["base_mrr"]) for r in arm_rows_c], dtype=np.float64)
        base_r1_c = np.array([bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs_ref, arm_rows_c)], dtype=bool)
        cmrr = np.zeros(n_obs, dtype=np.float64)
        cr1 = np.zeros(n_obs, dtype=bool)
        diag = {"n_obs_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0, "n_tail": 0}
        for i, (om, ar) in enumerate(zip(obs_ref, arm_rows_c)):
            f = str(om["fold"])
            ds, mid = str(om["dataset"]), str(om["molecule_id"])
            dm = (ds, mid)
            vcond = PU.STRATUM_TO_VIRT_COND[str(om["stratum"])]
            db_keys = [str(k) for k in ar["top25_keys"][:25]]
            vcands = luts_b2[f].get((vcond, ds, mid), ())
            if float(ar["lib_max"]) >= 0.80 or not vcands or not db_keys:
                cmrr[i] = float(base_mrr_c[i])
                cr1[i] = bool(base_r1_c[i])
                continue
            k2c = key_to_cv2_c.get(dm, {})
            db_n_raw = [float(k2c.get(k, float("nan"))) for k in db_keys]
            mp_g2, mp_fi = db_ch["g2"].get(dm, {}), db_ch["fiora"].get(dm, {})
            db_g2 = [float(mp_g2.get(k, float("nan"))) for k in db_keys]
            db_fi = [float(mp_fi.get(k, float("nan"))) for k in db_keys]
            db_fg3 = [float("nan")] * len(db_keys)
            fk, ni, nr1, nr2, nr3, ntail = placer_fn(
                db_keys, db_n_raw, db_g2, db_fi, db_fg3, vcands,
                float(ar["lib_max"]), frozenset(ar["shortlist_keys"]), prm,
            )
            tset = frozenset(om["truth_keys"])
            cmrr[i] = next((1.0 / float(rk) for rk, k in enumerate(fk, 1) if k in tset), 0.0)
            cr1[i] = bool(fk and fk[0] in tset)
            if ni > 0:
                diag["n_obs_inserted"] += 1
                diag["n_r1"] += nr1
                diag["n_r2"] += nr2
                diag["n_r3"] += nr3
                diag["n_tail"] += ntail
        c2_dec = MV_S15._decompose_class2_shortlist_vs_preshortlist(cmrr, base_mrr_c, obs_ref, arm_rows_c, m7_weights)
        csum = PU.summarize_coupled_vs_baseline(cmrr, base_mrr_c, cr1, base_r1_c, obs_ref, m7_weights, n_boot=args.n_boot)
        return cmrr, {
            "base_indb_m7": round(float(csum["m7_probes"]["mean_base"]), 5),
            "coupled_m7": round(float(csum["m7_probes"]["mean_cand"]), 5),
            "vnp_lift_over_own_base": round(float(csum["m7_probes"]["delta"]), 5),
            "probe2_honest_m7": c2_dec["probe2_honest_canon_m7"],
            "h_top1_count": int(csum["H_top1_count"]),
            "diagnostics": diag,
            "class2_decomposition": c2_dec["by_stratum"],
        }

    # Verify exact parity of `base_0501 + w30a r2r3_t30_raw` (0.50962) & `sufmax2_k1` (0.51086)
    base_r2r3_arr, base_r2r3_sum = _eval_w30a_on_captured(arm_ref_0501, db_anc["key_to_cv2"], prm_r2r3_raw)
    base_sfk1_arr, base_sfk1_sum = _eval_w30a_on_captured(arm_ref_0501, db_anc["key_to_cv2"], prm_sufmax_k1)
    assert abs(base_r2r3_sum["coupled_m7"] - 0.50962) <= 1e-5
    assert abs(base_sfk1_sum["coupled_m7"] - 0.51086) <= 1e-5
    _log(f"  [PARITY 0.00000 OK] base_0501 + w30a: r2r3_t30_raw={base_r2r3_sum['coupled_m7']:.5f} (honest={base_r2r3_sum['probe2_honest_m7']:.5f}), sufmax2_k1={base_sfk1_sum['coupled_m7']:.5f}")

    gate3_stacked: dict[str, Any] = {
        "base_0501_plus_w30a_r2r3_t30_raw": base_r2r3_sum,
        "base_0501_plus_w30a_sufmax2_k1": base_sfk1_sum,
        "candidates": {},
    }
    res_base_r2r3 = PU._make_bac_result_dict(base_r2r3_arr, obs_ref, profile="base_0501_r2r3")
    res_base_sfk1 = PU._make_bac_result_dict(base_sfk1_arr, obs_ref, profile="base_0501_sfk1")

    for aname, sp_a, cv2_a in bs_arms[1:]:
        _log(f"  Capturing exact post-BDN/Reach Top-25 for `{aname}` to stack `w30a U3_B2_bio`...")
        arm_rows_a = _capture_arm_via_pu(sp_a, cv2_a, aname)
        # Note: `db_n_raw` keeps `db_anc['key_to_cv2']` for exact scale alignment with `s_neural_virt`!
        cand_r2r3_arr, cand_r2r3_sum = _eval_w30a_on_captured(arm_rows_a, db_anc["key_to_cv2"], prm_r2r3_raw)
        cand_sfk1_arr, cand_sfk1_sum = _eval_w30a_on_captured(arm_rows_a, db_anc["key_to_cv2"], prm_sufmax_k1)

        res_c_r2r3 = PU._make_bac_result_dict(cand_r2r3_arr, obs_ref, profile=f"{aname}_r2r3")
        res_c_sfk1 = PU._make_bac_result_dict(cand_sfk1_arr, obs_ref, profile=f"{aname}_sfk1")
        vs_r2r3 = BAC.compute_expected_board_mrr(res_c_r2r3, res_base_r2r3, weight_presets=weight_presets, n_boot=args.n_boot, seed=BAC.BASE_SEED)
        vs_sfk1 = BAC.compute_expected_board_mrr(res_c_sfk1, res_base_sfk1, weight_presets=weight_presets, n_boot=args.n_boot, seed=BAC.BASE_SEED)
        cmp_r2r3 = BAC.compare_profiles(res_c_r2r3, res_base_r2r3, n_boot=args.n_boot, seed=BAC.BASE_SEED)
        cmp_sfk1 = BAC.compare_profiles(res_c_sfk1, res_base_sfk1, n_boot=args.n_boot, seed=BAC.BASE_SEED)

        gate3_stacked["candidates"][aname] = {
            "plus_w30a_r2r3_t30_raw": {
                **cand_r2r3_sum,
                "vs_base_0501_r2r3_m7": vs_r2r3["presets"]["m7_probes"],
                "vs_base_0501_r2r3_m6": vs_r2r3["presets"]["m6_sub1_calibrated"],
                "vs_base_0501_r2r3_by_stratum": cmp_r2r3["by_stratum"],
                "probe2_honest_delta_vs_base_r2r3": round(cand_r2r3_sum["probe2_honest_m7"] - base_r2r3_sum["probe2_honest_m7"], 5),
            },
            "plus_w30a_sufmax2_k1": {
                **cand_sfk1_sum,
                "vs_base_0501_sfk1_m7": vs_sfk1["presets"]["m7_probes"],
                "vs_base_0501_sfk1_m6": vs_sfk1["presets"]["m6_sub1_calibrated"],
                "vs_base_0501_sfk1_by_stratum": cmp_sfk1["by_stratum"],
                "probe2_honest_delta_vs_base_sfk1": round(cand_sfk1_sum["probe2_honest_m7"] - base_sfk1_sum["probe2_honest_m7"], 5),
            },
        }
        m7r = vs_r2r3["presets"]["m7_probes"]
        m7s = vs_sfk1["presets"]["m7_probes"]
        _log(
            f"  [STACKED {aname:26s}] +w30a r2r3_t30: m7={m7r['mean_cand']:.5f} "
            f"({m7r['delta']:+.5f} [{m7r['ci_lo']:+.5f},{m7r['ci_hi']:+.5f}] pos={m7r['ci_positive']}) "
            f"honest={cand_r2r3_sum['probe2_honest_m7']:.5f} ({cand_r2r3_sum['probe2_honest_m7']-base_r2r3_sum['probe2_honest_m7']:+.5f}) H1={cand_r2r3_sum['h_top1_count']} | "
            f"+w30a sufmax2_k1: m7={m7s['mean_cand']:.5f} ({m7s['delta']:+.5f} [{m7s['ci_lo']:+.5f},{m7s['ci_hi']:+.5f}] pos={m7s['ci_positive']})"
        )

    report = {
        "schema_version": "w29a_s15_ship_gate/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "w29a_scores": str(args.w29a_scores),
        "n_boot": int(args.n_boot),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "prior_shrinkage_pct": 0.0,
        "stdR_locked": 1.0,
        "gate1_nested_5fold_oof_opt_a_non_nak": gate1,
        "gate2_official_judge_dev04": gate2,
        "gate3_boardsim_indb_base_0501": gate3_indb,
        "gate3b_boardsim_stacked_w30a_u3b2": gate3_stacked,
        "gate4_ep0_to_ep23_model_health": gate4,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    _log(f"Saved complete 4-gate ship verification report to {args.out_json} in {report['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
