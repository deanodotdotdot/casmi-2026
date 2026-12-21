#!/usr/bin/env python3
"""Exact production forward-slot (`GLACIER v2 + FIORA v2`) evaluation on `boardsim_ac dev_2_3`.

Unlike the post-combiner linear approximation in `eval_all.py`, this script blends
`(1 - alpha) * z(GLACIER v2) + alpha * z(FIORA v2)` directly into `cube_chans["glacier_v2"]["g2_hybrid"]`
BEFORE `combiner_v2` runs inside `BoardSimContext` (recomputing linear + rank-calibrated + agreement
+ confidence + GLACIER-absent `[M+Na]+`/`[M+K]+` backfill identically to production `stage.py`!).

Reports:
  - `m7_probes.json` 5-class expected board MRR + 10,000-rep cluster bootstrap 95% CI
  - Per-stratum deltas (`Class1_twins`, `Class2A_coconut`, `Class2B_unannot`, `Class3A_1hop`, `Class3B_cluster`)
  - Exact `Class2A_coconut` Rank-1 harm (`H_top1`, `G_top1`, net Top-1 delta)
  - Stacked on BOTH `0.492` and `0.494` (`F7-AnaCross w=0.25`).
ZERO CASMI / ZERO `sealed_1_3` / ZERO `S_conf` reads.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.orth_anacross import prod_scorer as PS  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest  # noqa: E402
from pipeline.results.w18b_c2a_fiora_ik14_v2 import eval_all as EA  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
M7_PROBES_PATH = ROOT / "pipeline" / "results" / "w16_probe_calibration" / "m7_probes.json"


def _eval_context(
    manifest,
    boards,
    spec_0492,
    ac_bs_lut: dict[tuple[str, str, str], dict[str, float]],
    fiora_lut: dict[tuple[str, str, str, int], float] | None,
    alpha: float,
    label_prefix: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    orig_load = DC.load_cube

    def _patched_load(cdir, channels=None):
        meta, mols, base, ch = orig_load(cdir, channels=channels)
        if alpha > 0.0 and fiora_lut is not None and "glacier_v2" in ch:
            dev_mask = base["dataset"].astype(str).isin(DC.DEV_DATASETS).to_numpy()
            dev_idx = np.flatnonzero(dev_mask)
            gl_full = ch["glacier_v2"]["g2_hybrid"].to_numpy(dtype=np.float64).copy()
            fi_full = np.full(len(base), np.nan, dtype=np.float64)
            ds_a = base["dataset"].astype(str).to_numpy()
            mid_a = base["molecule_id"].astype(str).to_numpy()
            key_a = base["key"].astype(str).to_numpy()
            row_a = base["orig_row"].to_numpy(dtype=np.int64)
            for i in dev_idx:
                v = fiora_lut.get((ds_a[i], mid_a[i], key_a[i], int(row_a[i])))
                if v is not None:
                    fi_full[i] = v
            sl_dev = np.flatnonzero(dev_mask & base["in_shortlist"].to_numpy(dtype=bool))
            mk = [f"{ds_a[i]}|{mid_a[i]}" for i in range(len(base))]
            uniq = {k: j for j, k in enumerate(dict.fromkeys(mk))}
            mol_int = np.array([uniq[k] for k in mk], dtype=np.int64)
            g_blend = EA._blend_glacier_forward_slot(
                gl_full, fi_full, mol_int, sl_dev, len(uniq), alpha, fill_na_k=True
            )
            ch = dict(ch)
            gdf = ch["glacier_v2"].copy()
            gdf["g2_hybrid"] = g_blend
            ch["glacier_v2"] = gdf
        return meta, mols, base, ch

    DC.load_cube = _patched_load
    try:
        bctx = BAC.BoardSimContext(
            manifest,
            cube_dir=INPUTS / "dev04_cube",
            cache_dir=BAC.DEFAULT_CACHE_DIR,
            load_reach=True,
            load_bdn=True,
            log=lambda *a: None,
        )
    finally:
        DC.load_cube = orig_load
    assert bctx.casmi_files_read == 0

    stratum_to_cond = {
        "Class1_twins": "A_twins",
        "Class2A_coconut": "A_noref",
        "Class2B_unannot": "A_unannot",
        "Class3A_1hop": "B_tier3a",
        "Class3B_cluster": "B_tier3b",
    }
    orig_prep = BAC._prepare_molecule_stage1_stage2
    bdn_cache: dict[Any, Any] = {}

    # 1. Exact 0.492
    r492 = BAC.evaluate_profile_across_boards(
        bctx, boards, replace(spec_0492, name=f"{label_prefix}_0492"), precomputed_bdn_pairs=bdn_cache
    )

    # 2. Exact 0.494 (+ F7-AnaCross w=0.25)
    def wrapped_494(c_ctx, ds, mid, stratum, sp_spec, **kw):
        df, excl = orig_prep(c_ctx, ds, mid, stratum, sp_spec, **kw)
        if df.empty:
            return df, excl
        sl_idx = np.flatnonzero(df["in_shortlist"].to_numpy(dtype=bool))
        if len(sl_idx) == 0:
            return df, excl
        cond = stratum_to_cond.get(str(stratum), "A_noref")
        mm = ac_bs_lut.get((cond, str(ds), str(mid)))
        if mm:
            ks = df["key"].astype(str).to_numpy()[sl_idx]
            pot = np.zeros(len(sl_idx), dtype=np.float64)
            cov = np.zeros(len(sl_idx), dtype=bool)
            for j, k in enumerate(ks):
                v = mm.get(k)
                if v is not None and np.isfinite(v):
                    pot[j] = v
                    cov[j] = True
            if cov.sum() >= 2:
                sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
                tot = df["tot_base"].to_numpy(dtype=np.float64).copy()
                sp_sl = sp_all[sl_idx].copy()
                sp_new, _ = PS.blend(sp_sl, pot, np.zeros(len(sl_idx), dtype=np.int64), 0.25, mode="raw", covered=cov)
                delta = sp_new - sp_sl
                sp_all[sl_idx] = sp_new
                tot[sl_idx] = tot[sl_idx] + delta
                df["sp_all"] = sp_all
                df["tot_base"] = tot
                df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
        return df, excl

    BAC._prepare_molecule_stage1_stage2 = wrapped_494
    try:
        r494 = BAC.evaluate_profile_across_boards(
            bctx, boards, replace(spec_0492, name=f"{label_prefix}_0494"), precomputed_bdn_pairs=bdn_cache
        )
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prep

    return r492, r494


def _compare_full(cand_res: dict[str, Any], base_res: dict[str, Any], m7_weights: dict[str, float]) -> dict[str, Any]:
    comp = BAC.compare_profiles(cand_res, base_res)
    c_obs = np.asarray(cand_res["_mrr_flat"], dtype=np.float64)
    b_obs = np.asarray(base_res["_mrr_flat"], dtype=np.float64)
    st_obs = np.asarray(cand_res["_strata_flat"], dtype=object)
    cl_obs = np.asarray(cand_res.get("_clusters_flat", cand_res["_mols_flat"]), dtype=object)

    m7_base = 0.0
    m7_cand = 0.0
    for st, w in m7_weights.items():
        m = st_obs == st
        if m.any():
            m7_base += float(w) * float(b_obs[m].mean())
            m7_cand += float(w) * float(c_obs[m].mean())
    m7_delta = m7_cand - m7_base

    # 10,000-rep cluster bootstrap CI on m7_probes 5-class delta
    uniq_cl = np.unique(cl_obs)
    st_names = list(m7_weights.keys())
    st_w = np.array([float(m7_weights[s]) for s in st_names], dtype=np.float64)
    n_cl, n_st = len(uniq_cl), len(st_names)
    cl_to_i = {c: i for i, c in enumerate(uniq_cl)}
    st_to_i = {s: i for i, s in enumerate(st_names)}
    cl_dsum = np.zeros((n_cl, n_st), dtype=np.float64)
    cl_cnt = np.zeros((n_cl, n_st), dtype=np.float64)
    for ci_raw, si_raw, dv in zip(cl_obs, st_obs, c_obs - b_obs):
        si = st_to_i.get(str(si_raw))
        if si is not None:
            ci = cl_to_i[ci_raw]
            cl_dsum[ci, si] += float(dv)
            cl_cnt[ci, si] += 1.0
    rng = np.random.default_rng(20261211)
    idx = rng.integers(0, n_cl, size=(10000, n_cl))
    b_m7 = (cl_dsum[idx].sum(axis=1) / np.maximum(cl_cnt[idx].sum(axis=1), 1.0)) @ st_w
    lo, hi = np.quantile(b_m7, [0.025, 0.975])
    p_le0 = float((b_m7 <= 0.0).mean())

    # Exact Class2A Rank-1 harm/gain (MRR == 1.0 means Rank 1!)
    m_c2a = st_obs == "Class2A_coconut"
    b_t1 = b_obs[m_c2a] >= 0.9999
    c_t1 = c_obs[m_c2a] >= 0.9999
    h_top1 = float((b_t1 & ~c_t1).mean()) if m_c2a.any() else 0.0
    g_top1 = float((~b_t1 & c_t1).mean()) if m_c2a.any() else 0.0

    return {
        "m7_probes_5class": {
            "base_mrr": float(m7_base),
            "cand_mrr": float(m7_cand),
            "delta": float(m7_delta),
            "ci_lo": float(lo),
            "ci_hi": float(hi),
            "p_le0": p_le0,
            "n_boot": 10000,
        },
        "class2a_top1": {
            "base_top1": float(b_t1.mean()) if m_c2a.any() else 0.0,
            "cand_top1": float(c_t1.mean()) if m_c2a.any() else 0.0,
            "H_top1": h_top1,
            "G_top1": g_top1,
            "net_top1": g_top1 - h_top1,
        },
        "by_stratum": comp["by_stratum"],
        "overall": comp["overall"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--signal-col", type=str, default="fiora_u16_entropy")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.10, 0.14, 0.15, 0.20, 0.25])
    args = ap.parse_args()

    t0 = time.time()
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    m7_weights = json.loads(M7_PROBES_PATH.read_text())["weights"]
    manifest = BAD.filter_manifest_by_split(read_board_manifest(), split="dev_2_3", sealed_confirm_locked=False)
    boards = BAC.sample_virtual_boards(manifest, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    _, ac_bs_lut = EA._load_anacross_dev_luts()

    scores_df = pq.read_table(args.scores).to_pandas()
    bad_ds = set(scores_df["dataset"].astype(str).unique()) - set(DC.DEV_DATASETS)
    assert not bad_ds, f"STRICT CASMI LOCK: {bad_ds}"
    fiora_lut = {
        (str(ds), str(m), str(k), int(r)): float(v)
        for ds, m, k, r, v in zip(
            scores_df["dataset"], scores_df["molecule_id"], scores_df["key"],
            scores_df["orig_row"].astype(np.int64), scores_df[args.signal_col].to_numpy(np.float64)
        )
        if np.isfinite(v)
    }

    EA.log("Evaluating EXACT baselines (0.492 & 0.494)...")
    base_492, base_494 = _eval_context(manifest, boards, spec_0492, ac_bs_lut, None, 0.0, "base")

    out_arms: dict[str, Any] = {}
    for alpha in args.alphas:
        EA.log(f"Evaluating EXACT combiner_v2 forward-slot {args.signal_col} alpha={alpha:.2f}...")
        c492, c494 = _eval_context(manifest, boards, spec_0492, ac_bs_lut, fiora_lut, alpha, f"fwd_{alpha:.2f}")
        for tag, cand_r, base_r in ((f"0492+exact_fwd_a{alpha:.2f}", c492, base_492), (f"0494+exact_fwd_a{alpha:.2f}", c494, base_494)):
            cmp = _compare_full(cand_r, base_r, m7_weights)
            out_arms[tag] = {"alpha": alpha, **cmp}
            m7 = cmp["m7_probes_5class"]
            t1 = cmp["class2a_top1"]
            bs = cmp["by_stratum"]
            EA.log(
                f"  [{tag:24s}] m7={m7['delta']:+.6f}[{m7['ci_lo']:+.6f},{m7['ci_hi']:+.6f}] p={m7['p_le0']:.4f} | "
                f"C1={bs['Class1_twins']['delta']:+.5f} C2A={bs['Class2A_coconut']['delta']:+.5f} "
                f"C2B={bs['Class2B_unannot']['delta']:+.5f} C3A={bs['Class3A_1hop']['delta']:+.5f} | "
                f"C2A_H_top1={t1['H_top1']:.4f} G_top1={t1['G_top1']:.4f} net={t1['net_top1']:+.4f}"
            )

    res = {
        "schema_version": "fiora_timstof_v2_exact_fwd_boardsim/v1",
        "signal_col": args.signal_col,
        "split": "dev_2_3",
        "casmi_files_read": 0,
        "seconds": round(time.time() - t0, 2),
        "arms": out_arms,
    }
    out_p = OUT_DIR / f"boardsim_exact_fwd_{args.signal_col}.json"
    out_p.write_text(json.dumps(res, indent=2) + "\n")
    EA.log(f"Saved {out_p.name} ({res['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
