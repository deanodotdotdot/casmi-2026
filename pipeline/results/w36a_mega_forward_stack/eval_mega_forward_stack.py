#!/usr/bin/env python3
"""Wave 36A (`w36a-mega-forward-stack`) — Unified Multi-Forward Physics Stack & 0-CU Optimizer.

Modular, re-runnable 0-CU evaluator that ingests `dev04` AND `mass_vnp U3_B2_bio` score parquets
from ANY subset of our orthogonal analytically exact (0.0001 Da) forward simulators:
  - `FIORA-G3 s15` (merged Wave 29A)
  - `FIORA-G3 ens50_s2a` / `ens50_s2b` (merged Wave 33A)
  - `RingExo-416` (`ep16` now -> auto-switches to `s15` the instant Wave 31A drops!)
  - `SubDAG-512` (auto-enabled the instant Wave 35A drops!)

Evaluates:
  1. **Part 1 — Blind Query-Scan Adduct-Routed Multi-Forward Blending in `combiner_v2` on `base_0501`:**
     - Strict per-molecule variance-locked blending (`stdR == 1.0`, `max_std_err < 1e-10`,
       `0%` prior shrinkage, `weight >= 0`), strictly routed by blind query-scan adducts
       (`has_na_k`, `non_nak`, `has_formate`, `other_non_nak`; zero truth leakage!).
     - Compares BOTH `s15 + RingExo` AND `ens50_s2a/s2b + RingExo` (plus 3-way `+ SubDAG` when present),
       with strict nested 5-fold OOF and explicit ship-gate checks:
       `Enveda 168 noref >= +0.00075`, `TIMS Bench 17 noref >= +0.00000` & `twins >= +0.00000`
       (including explicit `ev-70f7877841ae4d90` rescue check!), `dev04_all`, `Public NP`, `GNPS`, `pubchem_only`.
     - Official in-memory `judge.py cube --tier dev04` (`n_boot=10,000`, `require_twins=True`, no log)
       vs `wave_d_s4_t1a`, `base_0501`, `w29a s15`, and `w33a ens50`.
     - Coupled `boardsim_ac dev_2_3` (`m7_probes`, `m6_sub1`, `probe2_honest`, all 5 strata) both in-DB
       AND stacked with `w30a U3_B2_bio + C1` under `KEEP1 r2r3_t30` and `KEEP1 sufmax2_k1`!
  2. **Part 2 — Multi-Forward `mass_vnp U3_B2_bio` Stage-2 `C1` Evaluator (strict nested 5-fold OOF, `w >= 0`):**
     - Non-negative ListNet `C1_centered` refit across `GLACIER v2 + FIORA v2 + FIORA-G3`
       (+ `RingExo-416 [fwd+nl]` + `SubDAG-512 [fwd+nl]` automatically when their `mass_vnp` parquets exist!).

Zero GPU compute (`0.0 CU`), zero CASMI reads, zero `sealed_1_3` reads, zero edits to production files.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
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
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.evaluation.orthogonal_scorecard import DEV_FOLDS  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest  # noqa: E402
from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w22b_lib_promotion_guard.eval_boardsim_oof import make_c1_sensitivity_presets  # noqa: E402
from pipeline.results.w26b_c3_2step_mitm_reach import phase2_eval_w27a_coupling as W27C  # noqa: E402
from pipeline.results.w29a_fiora_g3_graphormer import eval_w29a_mass_vnp_s15 as MV_S15  # noqa: E402
from pipeline.results.w29a_fiora_g3_graphormer import eval_w29a_s15_ship_gate as SG  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
DEFAULT_FG3_S15 = Path(
    "/home/dean/mass-spec-w29a-fiora-g3-graphormer/build/w29a_fiora_g3_graphormer/colab_out_s15_s2/stage15/dev04_scores_full_s15.parquet"
)
DEFAULT_FG3_S2A = Path(
    "/home/dean/mass-spec-w33a-fiora-g3-stage2-timstof/build/w33a_fiora_g3_stage2_timstof/colab_out/s2a/s2a_dev04_scores.parquet"
)
DEFAULT_FG3_S2B = Path(
    "/home/dean/mass-spec-w33a-fiora-g3-stage2-timstof/build/w33a_fiora_g3_stage2_timstof/colab_out/s2b/s2b_unseen_dev04_scores.parquet"
)
DEFAULT_RX_S15 = Path(
    "/home/dean/mass-spec-w31a-ringexo-fwd-v4/build/w31a_ringexo_fwd_v4/colab_out_s15/stage15/dev04_scores_full_s15.parquet"
)
DEFAULT_RX_EP16 = Path(
    "/home/dean/mass-spec-w31a-ringexo-fwd-v4/build/w31a_ringexo_fwd_v4/colab_out/full/dev04_scores_full_best.parquet"
)
DEFAULT_SUBDAG_DEV04 = Path(
    "/home/dean/mass-spec-w35a-subdag-fwd-v5/build/w35a_subdag_fwd_v5/colab_out/full/dev04_scores_full.parquet"
)
DEFAULT_FG3_VNP = Path(
    "/home/dean/mass-spec-w29a-fiora-g3-graphormer/build/w29a_fiora_g3_graphormer/colab_out_s15_s2/mass_vnp/top25_U3_B2_bio_fg3_s15_dev23.parquet"
)
DEFAULT_FG3_DB = Path(
    "/home/dean/mass-spec-w29a-fiora-g3-graphormer/build/w29a_fiora_g3_graphormer/colab_out_s15_s2/mass_vnp/dev23_db_shortlist_fg3_s15.parquet"
)
DEFAULT_RX_VNP = Path(
    "/home/dean/mass-spec-w31a-ringexo-fwd-v4/build/w31a_ringexo_fwd_v4/colab_out_s15/mass_vnp/top25_U3_B2_bio_ringexo_s15_dev23.parquet"
)
DEFAULT_SUBDAG_VNP = Path(
    "/home/dean/mass-spec-w35a-subdag-fwd-v5/build/w35a_subdag_fwd_v5/colab_out/full/mass_vnp_subdag_scores.parquet"
)
DEFAULT_OUT = RES_DIR / "eval_mega_forward_stack_report.json"
TIMSBENCH_TARGET_MID = "ev-70f7877841ae4d90"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _zscore_1d(arr: np.ndarray) -> np.ndarray:
    fin = np.isfinite(arr)
    if int(fin.sum()) < 2:
        return np.zeros(len(arr), dtype=np.float64)
    mu = float(np.mean(arr[fin]))
    sd = float(np.std(arr[fin]))
    if not np.isfinite(sd) or sd <= 1e-12:
        return np.zeros(len(arr), dtype=np.float64)
    out = np.zeros(len(arr), dtype=np.float64)
    out[fin] = (arr[fin] - mu) / sd
    return out


def _merge_score_cols(sl_full: pd.DataFrame, df_scores: pd.DataFrame, cols: list[str]) -> dict[str, np.ndarray]:
    key_cols = ["dataset", "molecule_id", "key", "orig_row"]
    avail = [c for c in cols if c in df_scores.columns]
    m = sl_full[key_cols].merge(df_scores[[*key_cols, *avail]], on=key_cols, how="left", validate="one_to_one")
    return {c: m[c].to_numpy(dtype=np.float64) for c in avail}


def _build_blind_adduct_masks(mols: pd.DataFrame, expected_non_nak: np.ndarray) -> dict[str, np.ndarray]:
    """Strictly blind query-scan adduct masks from `up16_scans_meta.parquet` using exact `mol_idx` (zero truth leakage!)."""
    scans = pd.read_parquet(PU.UP16_PACK_DIR / "up16_scans_meta.parquet")
    by_mi: dict[int, set[str]] = {}
    for mi, add in zip(scans["mol_idx"].astype(int), scans["adduct"].astype(str)):
        by_mi.setdefault(int(mi), set()).add(add)
    n = len(mols)
    has_nak = np.zeros(n, dtype=bool)
    has_formate = np.zeros(n, dtype=bool)
    has_cl = np.zeros(n, dtype=bool)
    for i in range(n):
        adds = by_mi.get(i, set())
        has_nak[i] = bool(("[M+Na]+" in adds) or ("[M+K]+" in adds))
        has_formate[i] = bool(("[M+CH2O2-H]-" in adds) or ("[M+FA-H]-" in adds))
        has_cl[i] = bool("[M+Cl]-" in adds)
    non_nak = ~has_nak
    assert np.array_equal(non_nak, expected_non_nak), (
        f"non_nak mask mismatch vs ctx['non_nak_scans']: diff={int((non_nak != expected_non_nak).sum())}"
    )
    return {
        "has_na_k": has_nak,
        "non_nak": non_nak,
        "has_formate": has_formate,
        "has_cl": has_cl,
        "non_nak_no_fa": non_nak & (~has_formate),
        "all": np.ones(n, dtype=bool),
    }


def _build_multichannel_blender(ctx: dict[str, Any]):
    """Build exact per-molecule variance-locked multi-forward blender (`stdR == 1.0`, `0%` prior shrinkage, `w >= 0`)
    routed through the EXACT production `W13-C1` + `F7-AnaCross` post-combiner_v2 chain!"""
    n_mol = ctx["n_mol"]
    s_mol = np.asarray(ctx["s_mol"], dtype=np.int64)
    cv2_0 = np.asarray(ctx["cv2_0501"], dtype=np.float64)
    all_ones = np.ones(n_mol, dtype=bool)
    sp0, _, _ = ctx["build_opt_a_sp"](ctx["fg3_cols"]["fg3_u16_hybrid"], 0.0, all_ones)

    order = np.argsort(s_mol, kind="mergesort")
    ms = s_mol[order]
    starts = np.searchsorted(ms, np.arange(n_mol))
    ends = np.r_[starts[1:], len(ms)]

    def blend(channel_specs: Sequence[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Blend list of `(score_arr[n_sl], weight_per_mol[n_mol])` into `cv2_0` at exact `stdR == 1.0`
        and pass through exact `W13-C1` + `AnaCross` via `ctx['build_opt_a_sp'](new_cv2, 1.0, blended_mask)`."""
        new_cv2 = cv2_0.copy()
        blended_mask = np.zeros(n_mol, dtype=bool)
        n_blended = 0
        max_std_ratio_err = 0.0
        max_mean_err = 0.0
        for mi in range(n_mol):
            active = []
            w_sum = 0.0
            for arr, w_vec in channel_specs:
                wi = float(w_vec[mi])
                if wi < 0.0:
                    raise ValueError(f"Negative weight {wi} forbidden!")
                if wi > 0.0:
                    active.append((arr, wi))
                    w_sum += wi
            if not active or w_sum <= 0.0:
                continue
            if w_sum >= 1.0:
                raise ValueError(f"Sum of extra forward weights {w_sum} >= 1.0 on mol {mi}")
            a, b = int(starts[mi]), int(ends[mi])
            if b - a < 2:
                continue
            rows = order[a:b]
            bv = cv2_0[rows]
            bf = np.isfinite(bv)
            if int(bf.sum()) < 2:
                continue
            mu_b = float(np.nanmean(bv))
            sd_b = float(np.nanstd(bv))
            if sd_b <= 1e-12:
                continue
            b_fill = np.where(bf, bv, float(np.nanmin(bv[bf])))
            zb = _zscore_1d(b_fill)

            valid_ch = []
            w_valid = 0.0
            for arr, wi in active:
                av = arr[rows]
                af = np.isfinite(av)
                if int(af.sum()) < 2:
                    continue
                sd_a = float(np.nanstd(av))
                if sd_a <= 1e-12:
                    continue
                a_fill = np.where(af, av, float(np.nanmin(av[af])))
                valid_ch.append((_zscore_1d(a_fill), wi))
                w_valid += wi
            if not valid_ch or w_valid <= 0.0:
                continue

            comb = (1.0 - w_valid) * zb
            for za, wi in valid_ch:
                comb = comb + wi * za
            sd_c = float(np.std(comb))
            if sd_c <= 1e-12:
                continue
            nv = mu_b + (comb - float(np.mean(comb))) * (sd_b / sd_c)
            new_cv2[rows] = nv
            blended_mask[mi] = True
            n_blended += 1
            sd_new = float(np.std(nv))
            max_std_ratio_err = max(max_std_ratio_err, abs((sd_new / sd_b) - 1.0))
            max_mean_err = max(max_mean_err, abs(float(np.mean(nv)) - mu_b))

        assert max_std_ratio_err < 1e-10, f"Variance lock broken: {max_std_ratio_err}"
        # Pass `new_cv2` (already exact mean=mu_b, std=sd_b) with `w=1.0` on `blended_mask` through
        # `ctx["build_opt_a_sp"]` so W13-C1 + AnaCross run bit-identically to production!
        new_sp, cv2_chk, _ = ctx["build_opt_a_sp"](new_cv2, 1.0, blended_mask)
        assert float(np.max(np.abs(cv2_chk - new_cv2))) < 1e-10, "cv2 pass-through mismatch!"
        return new_sp, new_cv2, {
            "n_blended": n_blended,
            "max_abs_std_ratio_err": round(max_std_ratio_err, 16),
            "max_mean_err": round(max_mean_err, 15),
            "prior_shrinkage_pct": 0.0,
        }

    return blend, sp0, cv2_0


def _summarize_vs_ref(
    cand_rr: Mapping[str, np.ndarray],
    ref_rr: Mapping[str, np.ndarray],
    slices: Mapping[str, np.ndarray],
    n_boot: int,
) -> dict[str, Any]:
    return {
        md: {sn: SG._paired_ci_10k(cand_rr[md], ref_rr[md], mask, n_boot=n_boot) for sn, mask in slices.items()}
        for md in ("noref", "twins", "nolib")
    }


def _target_mol_place(pm: pd.DataFrame, mid: str = TIMSBENCH_TARGET_MID) -> dict[str, int]:
    sub = pm[pm["molecule_id"].astype(str) == mid]
    if sub.empty:
        return {}
    r = sub.iloc[0]
    return {m: int(r[f"place_{m}"]) if np.isfinite(r[f"place_{m}"]) else -1 for m in ("noref", "twins", "nolib")}


def _run_boardsim_eval(
    ctx: dict[str, Any],
    arm_sps: Mapping[str, tuple[np.ndarray, np.ndarray]],
    *,
    n_boot: int = 10_000,
) -> dict[str, Any]:
    """Evaluate selected In-DB stacks on `boardsim_ac dev_2_3` (in-DB AND stacked with `w30a U3_B2_bio` KEEP1!)."""
    m7_data = json.loads(SG.M7_PROBES_JSON.read_text(encoding="utf-8"))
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

    # Warm base prep cache once (exact audited `eval_w29a_s15_ship_gate.py` pattern!)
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

    bs_res: dict[str, dict[str, Any]] = {}
    for aname, (sp_a, _cv2_a) in arm_sps.items():
        sp_lut = _build_lut(sp_a)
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

    base_bs = bs_res["base_0501"]
    res_in_db: dict[str, Any] = {}
    for aname in arm_sps:
        res_a = bs_res[aname]
        cmp = BAC.compare_profiles(res_a, base_bs, n_boot=n_boot if aname != "base_0501" else 200, seed=BAC.BASE_SEED)
        m7_all = BAC.compute_expected_board_mrr(res_a, base_bs, weight_presets=weight_presets, n_boot=n_boot if aname != "base_0501" else 200, seed=BAC.BASE_SEED)
        m7_p = m7_all["presets"]["m7_probes"]
        m6_p = m7_all["presets"]["m6_sub1_calibrated"]
        by_s = cmp["by_stratum"]
        entry = {
            "m7_canon": round(float(m7_p["mean_cand"]), 5),
            "m7_delta_vs_base0501": round(float(m7_p["delta"]), 5),
            "m7_ci95_vs_base0501": [round(float(m7_p["ci_lo"]), 5), round(float(m7_p["ci_hi"]), 5)],
            "m6_sub1_delta_vs_base0501": round(float(m6_p["delta"]), 5),
            "by_stratum": {k: round(float(v["mean_cand"]), 5) for k, v in by_s.items()},
            "by_stratum_delta": {k: round(float(v["delta"]), 5) for k, v in by_s.items()},
        }
        for ref_name in ("w29a_s15_nn_hyb_018", "w33a_ens50_s2a_nn_ent_018"):
            if ref_name in bs_res and aname not in ("base_0501", ref_name):
                mr = BAC.compute_expected_board_mrr(res_a, bs_res[ref_name], weight_presets=weight_presets, n_boot=n_boot, seed=BAC.BASE_SEED)["presets"]["m7_probes"]
                entry[f"m7_vs_{ref_name}"] = {
                    "delta": round(float(mr["delta"]), 5),
                    "ci95": [round(float(mr["ci_lo"]), 5), round(float(mr["ci_hi"]), 5)],
                    "ci_positive": bool(mr["ci_positive"]),
                }
        res_in_db[aname] = entry

    # Exact end-to-end stacking with `w30a U3_B2_bio + C1` (`KEEP1 r2r3_t30` & `KEEP1 sufmax2_k1`)
    w30a_man = json.loads(MV_S15.W30A_MANIFEST.read_text(encoding="utf-8"))
    queries_df = pd.read_parquet(MV_S15._resolve_manifest_path(w30a_man, "queries_dev23")).sort_values(
        ["dataset", "molecule_id"], kind="mergesort"
    ).reset_index(drop=True)
    uniq_folds = sorted(queries_df["fold"].astype(str).unique().tolist())
    b2_top25 = pd.read_parquet(MV_S15._resolve_manifest_path(w30a_man, "w30a_top25_b2"))
    b2_neural_raw = pd.read_parquet(MV_S15.W30A_BUILD / "top25_U3_B2_bio_neural_scores_dev23.parquet")
    db_anc = PU.build_db_neural_anchors()
    b2_neural = W20C_E._attach_db_aligned_score(b2_neural_raw, db_anc["anchors"], db_anc["cv2_cfg"])
    sub_b2 = W27C.build_c1_feature_tables(b2_top25, b2_neural, anacross_3a_col="anacross_3a", anacross_3b_col="anacross_3b")
    fit_b2 = W27C.fit_c1_oof_weights(sub_b2, uniq_folds)
    luts_b2 = W27C.build_c1_luts(sub_b2, uniq_folds, weights_by_fold=fit_b2["outer_weights"])
    db_ch = W27C.build_db_g2_fiora_luts()
    db_ch["fg3_ent"] = {}

    bs_ref_cache = json.loads(MV_S15._resolve_manifest_path(w30a_man, "boardsim_0501_w22b_cache").read_text(encoding="utf-8"))
    obs_ref = bs_ref_cache["obs"]
    arm_ref_0501 = bs_ref_cache["arms"]["base_0501"]
    base_0501_mrr = np.array([float(r["base_mrr"]) for r in arm_ref_0501], dtype=np.float64)
    base_0501_r1 = np.array([bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs_ref, arm_ref_0501)], dtype=bool)

    def _capture_arm_via_pu(sp_arr: np.ndarray, cv2_arr: np.ndarray) -> list[dict[str, Any]]:
        dummy_idf = (np.zeros(len(sl_full), dtype=np.float64), np.zeros(len(sl_full), dtype=bool))
        luts_tmp = {
            "sl_full": sl_full,
            "sp_fiora_base": sp_arr,
            "sp_cv2_fiora": cv2_arr,
            "idf_pots": {"noref": dummy_idf, "twins": dummy_idf},
        }
        _obs_c, arms_c = PU._capture_boards_for_arms(bctx, boards, manifest_bs, luts_tmp, log=lambda *_: None)
        assert len(arms_c["base_0501"]) == len(obs_ref)
        return arms_c["base_0501"]

    prm_r2r3 = {"placer": "r2r3_t30", "allow_r1": False, "k2": 2, "tau2": 3.0, "k3": 1, "tau3": 3.0, "mg2": 0.0, "mfi": 0.0, "mfg3": 0.0}
    prm_sufmax = {**W27C.W27A_MODES["v2_u2_c1_sufmax2_k1"], "placer": "sufmax_v2", "mfg3": 0.0}

    def _eval_w30a_on_captured(arm_rows_c: list[dict[str, Any]], prm: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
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
            k2c = db_anc["key_to_cv2"].get(dm, {})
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
        # Summarize vs `base_0501` in-DB AND vs own base
        su_0501 = PU.summarize_coupled_vs_baseline(cmrr, base_0501_mrr, cr1, base_0501_r1, obs_ref, m7_weights, n_boot=n_boot)
        su_m6 = PU.summarize_coupled_vs_baseline(cmrr, base_0501_mrr, cr1, base_0501_r1, obs_ref, presets["m6_sub1_calibrated"], n_boot=n_boot)
        return cmrr, cr1, {
            "m7_canon": round(float(su_0501["m7_probes"]["mean_cand"]), 5),
            "m7_delta_vs_base0501": round(float(su_0501["m7_probes"]["delta"]), 5),
            "m7_ci95_vs_base0501": [round(float(su_0501["m7_probes"]["ci_lo"]), 5), round(float(su_0501["m7_probes"]["ci_hi"]), 5)],
            "m6_sub1_delta_vs_base0501": round(float(su_m6["m7_probes"]["delta"]), 5),
            "probe2_honest_m7": c2_dec["probe2_honest_canon_m7"],
            "by_stratum": {k: round(float(v["mean_cand"]), 5) for k, v in su_0501["by_stratum"].items()},
            "by_stratum_delta": {k: round(float(v["delta"]), 5) for k, v in su_0501["by_stratum"].items()},
            "diag": diag,
        }

    res_stacked_r2r3: dict[str, Any] = {}
    res_stacked_sufmax: dict[str, Any] = {}
    r2_vecs: dict[str, np.ndarray] = {}
    sm_vecs: dict[str, np.ndarray] = {}
    r2_r1s: dict[str, np.ndarray] = {}
    sm_r1s: dict[str, np.ndarray] = {}

    for aname, (sp_a, cv2_a) in arm_sps.items():
        captured = arm_ref_0501 if aname == "base_0501" else _capture_arm_via_pu(sp_a, cv2_a)
        v_r2, r1_r2, d_r2 = _eval_w30a_on_captured(captured, prm_r2r3)
        v_sm, r1_sm, d_sm = _eval_w30a_on_captured(captured, prm_sufmax)
        if aname == "base_0501":
            assert abs(d_r2["m7_canon"] - 0.50962) <= 1e-5, f"base_0501+r2r3 parity mismatch: {d_r2['m7_canon']}"
            assert abs(d_sm["m7_canon"] - 0.51086) <= 1e-5, f"base_0501+sufmax parity mismatch: {d_sm['m7_canon']}"
        r2_vecs[aname], r2_r1s[aname], res_stacked_r2r3[aname] = v_r2, r1_r2, d_r2
        sm_vecs[aname], sm_r1s[aname], res_stacked_sufmax[aname] = v_sm, r1_sm, d_sm

    for ref_name in ("w29a_s15_nn_hyb_018", "w33a_ens50_s2a_nn_ent_018"):
        if ref_name not in r2_vecs:
            continue
        for aname in arm_sps:
            if aname in ("base_0501", ref_name):
                continue
            su_r2 = PU.summarize_coupled_vs_baseline(r2_vecs[aname], r2_vecs[ref_name], r2_r1s[aname], r2_r1s[ref_name], obs_ref, m7_weights, n_boot=n_boot)["m7_probes"]
            res_stacked_r2r3[aname][f"m7_vs_{ref_name}"] = {
                "delta": round(float(su_r2["delta"]), 5),
                "ci95": [round(float(su_r2["ci_lo"]), 5), round(float(su_r2["ci_hi"]), 5)],
                "ci_positive": bool(su_r2["ci_lo"] > 0.0),
            }
            su_sm = PU.summarize_coupled_vs_baseline(sm_vecs[aname], sm_vecs[ref_name], sm_r1s[aname], sm_r1s[ref_name], obs_ref, m7_weights, n_boot=n_boot)["m7_probes"]
            res_stacked_sufmax[aname][f"m7_vs_{ref_name}"] = {
                "delta": round(float(su_sm["delta"]), 5),
                "ci95": [round(float(su_sm["ci_lo"]), 5), round(float(su_sm["ci_hi"]), 5)],
                "ci_positive": bool(su_sm["ci_lo"] > 0.0),
            }

    return {
        "in_db": res_in_db,
        "stacked_u3b2_keep1_r2r3_t30": res_stacked_r2r3,
        "stacked_u3b2_keep1_sufmax2_k1": res_stacked_sufmax,
    }


def _run_mass_vnp_c1_multiforward(
    *,
    fg3_vnp_pq: Path | None,
    rx_vnp_pq: Path | None,
    subdag_vnp_pq: Path | None,
) -> dict[str, Any]:
    """Part 2: Strict nested 5-fold OOF non-negative ListNet `C1_centered` refit across available forward simulators."""
    w30a_man = json.loads(MV_S15.W30A_MANIFEST.read_text(encoding="utf-8"))
    queries_df = pd.read_parquet(MV_S15._resolve_manifest_path(w30a_man, "queries_dev23")).sort_values(
        ["dataset", "molecule_id"], kind="mergesort"
    ).reset_index(drop=True)
    uniq_folds = sorted(queries_df["fold"].astype(str).unique().tolist())
    b2_top25 = pd.read_parquet(MV_S15._resolve_manifest_path(w30a_man, "w30a_top25_b2"))
    b2_neural_raw = pd.read_parquet(MV_S15.W30A_BUILD / "top25_U3_B2_bio_neural_scores_dev23.parquet")
    db_anc = PU.build_db_neural_anchors()
    b2_neural = W20C_E._attach_db_aligned_score(b2_neural_raw, db_anc["anchors"], db_anc["cv2_cfg"])
    sub_by_cond = W27C.build_c1_feature_tables(b2_top25, b2_neural, anacross_3a_col="anacross_3a", anacross_3b_col="anacross_3b")

    extra_sources: list[tuple[str, Path, list[tuple[str, str]]]] = []
    if fg3_vnp_pq is not None and fg3_vnp_pq.is_file():
        extra_sources.append(("fg3_s15", fg3_vnp_pq, [("fg3_s15_entropy", "c_fg3_ent"), ("fg3_s15_hybrid", "c_fg3_hyb"), ("fg3_s15_cosine", "c_fg3_cos")]))
    if rx_vnp_pq is not None and rx_vnp_pq.is_file():
        pf = pq.ParquetFile(rx_vnp_pq)
        cols = set(pf.schema_arrow.names)
        pairs = []
        for raw_c, dst_c in (
            ("ringexo_s15_nl_hybrid", "c_rx_nl_hyb"),
            ("ringexo_u16_nl_hybrid", "c_rx_nl_hyb"),
            ("ringexo_s15_entropy", "c_rx_ent"),
            ("ringexo_u16_entropy", "c_rx_ent"),
            ("ringexo_s15_hybrid", "c_rx_hyb"),
            ("ringexo_u16_hybrid", "c_rx_hyb"),
        ):
            if raw_c in cols and all(d != dst_c for _, d in pairs):
                pairs.append((raw_c, dst_c))
        if pairs:
            extra_sources.append(("ringexo", rx_vnp_pq, pairs))
    if subdag_vnp_pq is not None and subdag_vnp_pq.is_file():
        pf = pq.ParquetFile(subdag_vnp_pq)
        cols = set(pf.schema_arrow.names)
        pairs = []
        for raw_c, dst_c in (
            ("subdag_u16_entropy", "c_sd_ent"),
            ("subdag_u16_hybrid", "c_sd_hyb"),
            ("subdag_u16_nl_hybrid", "c_sd_nl_hyb"),
            ("subdag_entropy", "c_sd_ent"),
            ("subdag_hybrid", "c_sd_hyb"),
        ):
            if raw_c in cols and all(d != dst_c for _, d in pairs):
                pairs.append((raw_c, dst_c))
        if pairs:
            extra_sources.append(("subdag", subdag_vnp_pq, pairs))

    # Attach centered within-molecule features for every available extra forward source
    attached: list[str] = []
    for src_name, pq_path, col_pairs in extra_sources:
        raw_cols = [c for c, _ in col_pairs]
        df_ext = pq.read_table(pq_path, columns=["dataset", "molecule_id", "smiles", *raw_cols]).to_pandas()
        df_ext = df_ext.drop_duplicates(["dataset", "molecule_id", "smiles"], keep="first")
        for cond, sub in sub_by_cond.items():
            m = sub.merge(df_ext, on=["dataset", "molecule_id", "smiles"], how="left", validate="many_to_one")
            q_int = m["query_idx"].to_numpy(dtype=np.int64)
            for raw_c, dst_c in col_pairs:
                m[dst_c] = W27C._centered_within_mol(m[raw_c].to_numpy(dtype=np.float64), q_int, 0.10)
            sub_by_cond[cond] = m
        attached.append(src_name)

    base_feats = list(W27C.W27A_C1_FEAT_COLS)
    feature_sets: dict[str, list[str]] = {"c1_base_g2_fiora": base_feats}
    if "fg3_s15" in attached:
        feature_sets["c1_plus_fg3_ent_hyb"] = base_feats + ["c_fg3_ent", "c_fg3_hyb"]
    if "ringexo" in attached:
        rx_c = [c for c in ("c_rx_nl_hyb", "c_rx_ent", "c_rx_hyb") if c in sub_by_cond["base"].columns]
        feature_sets["c1_plus_ringexo"] = base_feats + rx_c
        if "fg3_s15" in attached:
            feature_sets["c1_plus_fg3_ringexo"] = base_feats + ["c_fg3_ent", "c_fg3_hyb"] + rx_c
    if "subdag" in attached:
        sd_c = [c for c in ("c_sd_ent", "c_sd_hyb", "c_sd_nl_hyb") if c in sub_by_cond["base"].columns]
        feature_sets["c1_plus_subdag"] = base_feats + sd_c
        feature_sets["c1_plus_all_available"] = base_feats + (
            (["c_fg3_ent", "c_fg3_hyb"] if "fg3_s15" in attached else [])
            + ([c for c in ("c_rx_nl_hyb", "c_rx_ent") if c in sub_by_cond["base"].columns])
            + sd_c
        )

    # Evaluate exact OOF Stage-2 ranking MRR@25 across base/3a/3b queries
    def _eval_oof_mrr(fit_obj: dict[str, Any], cond: str) -> dict[str, float]:
        sub = sub_by_cond[cond]
        X = np.nan_to_num(sub[fit_obj["feat_cols"]].to_numpy(dtype=np.float64), nan=0.0)
        fc = sub["fold"].astype(str).to_numpy()
        sc = np.zeros(len(sub), dtype=np.float64)
        for f_out in uniq_folds:
            m = fc == f_out
            if m.any():
                sc[m] = X[m] @ np.asarray(fit_obj["outer_weights"][f_out], dtype=np.float64)
        q_ids = sub["query_idx"].to_numpy(dtype=np.int64)
        is_ans = sub["is_answer"].to_numpy(dtype=bool)
        rrs = []
        for qid, g_idx in pd.Series(np.arange(len(sub))).groupby(q_ids):
            ii = g_idx.to_numpy(dtype=np.int64)
            if not is_ans[ii].any():
                continue
            ord_i = np.argsort(-sc[ii], kind="mergesort")
            pos = int(np.flatnonzero(is_ans[ii][ord_i])[0]) + 1
            rrs.append(1.0 / pos if pos <= 25 else 0.0)
        return {"n_queries": len(rrs), "mrr25": round(float(np.mean(rrs)) if rrs else 0.0, 5)}

    out_models: dict[str, Any] = {}
    for mname, fcols in feature_sets.items():
        fit = MV_S15._fit_c1_oof_custom(sub_by_cond, uniq_folds, fcols)
        mrr_by_cond = {c: _eval_oof_mrr(fit, c) for c in ("base", "3a", "3b")}
        out_models[mname] = {
            "feat_cols": fcols,
            "mean_weights": fit["mean_weights_map"],
            "picked_l2": fit["picked_l2"],
            "oof_stage2_mrr25": mrr_by_cond,
        }
        _log(
            f"  [mass_vnp C1 {mname:24s}] base={mrr_by_cond['base']['mrr25']:.5f} "
            f"3a={mrr_by_cond['3a']['mrr25']:.5f} 3b={mrr_by_cond['3b']['mrr25']:.5f} | "
            f"w={fit['mean_weights_map']}"
        )

    return {
        "attached_extra_sources": attached,
        "ready_for_ringexo_vnp": bool(rx_vnp_pq is not None and rx_vnp_pq.is_file()),
        "ready_for_subdag_vnp": bool(subdag_vnp_pq is not None and subdag_vnp_pq.is_file()),
        "models": out_models,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fg3-s15", type=Path, default=DEFAULT_FG3_S15)
    ap.add_argument("--fg3-s2a", type=Path, default=DEFAULT_FG3_S2A)
    ap.add_argument("--fg3-s2b", type=Path, default=DEFAULT_FG3_S2B)
    ap.add_argument("--ringexo-dev04", type=Path, default=None, help="Auto-uses w31a s15 if present else ep16")
    ap.add_argument("--subdag-dev04", type=Path, default=DEFAULT_SUBDAG_DEV04)
    ap.add_argument("--fg3-vnp", type=Path, default=DEFAULT_FG3_VNP)
    ap.add_argument("--ringexo-vnp", type=Path, default=DEFAULT_RX_VNP)
    ap.add_argument("--subdag-vnp", type=Path, default=DEFAULT_SUBDAG_VNP)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--skip-boardsim", action="store_true")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    rx_dev04 = args.ringexo_dev04 or (DEFAULT_RX_S15 if DEFAULT_RX_S15.is_file() else DEFAULT_RX_EP16)
    rx_tag = "s15" if "s15" in str(rx_dev04) else "ep16"
    subdag_active = bool(args.subdag_dev04 is not None and args.subdag_dev04.is_file())
    _log(f"=== Wave 36A Unified Multi-Forward Stack (RingExo={rx_tag} [{rx_dev04.name}], SubDAG={'ON' if subdag_active else 'OFF'}) ===")

    # 1. Build `base_0501` context & blind query-scan adduct masks
    ctx = SG._build_full_ctx_with_places(args.fg3_s15)
    mols = ctx["mols"]
    folds = ctx["folds"]
    n_mol = ctx["n_mol"]
    sl_full = ctx["sl_full"]
    amasks = _build_blind_adduct_masks(mols, ctx["non_nak_scans"])
    slices = dict(ctx["slices"])
    slices["enveda_non_nak"] = slices["enveda_168"] & amasks["non_nak"]
    slices["enveda_has_na_k"] = slices["enveda_168"] & amasks["has_na_k"]
    slices["enveda_formate"] = slices["enveda_168"] & amasks["has_formate"]
    slices["dev04_has_na_k"] = amasks["has_na_k"]
    slices["dev04_non_nak"] = amasks["non_nak"]

    blend_mc, sp_base, cv2_base = _build_multichannel_blender(ctx)
    rr_base, pm_base = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_base)

    # Load all available forward signals aligned 1-to-1 with `sl_full`
    signals: dict[str, np.ndarray] = {
        "fg3_s15_hyb": ctx["fg3_cols"]["fg3_u16_hybrid"],
        "fg3_s15_ent": ctx["fg3_cols"]["fg3_u16_entropy"],
    }
    if args.fg3_s2a.is_file():
        s2a_cols = _merge_score_cols(sl_full, pq.read_table(args.fg3_s2a).to_pandas(), ["ens50_hybrid", "ens50_entropy"])
        signals["fg3_ens50_s2a_hyb"] = s2a_cols["ens50_hybrid"]
        signals["fg3_ens50_s2a_ent"] = s2a_cols["ens50_entropy"]

    unseen_s2b_mask = None
    if args.fg3_s2b.is_file():
        s2b_df = pq.read_table(args.fg3_s2b).to_pandas()
        s2b_cols = _merge_score_cols(sl_full, s2b_df, ["ens50_hybrid", "ens50_entropy"])
        signals["fg3_ens50_s2b_hyb"] = s2b_cols["ens50_hybrid"]
        signals["fg3_ens50_s2b_ent"] = s2b_cols["ens50_entropy"]
        upairs = set(zip(s2b_df["dataset"].astype(str), s2b_df["molecule_id"].astype(str)))
        unseen_s2b_mask = np.array([(str(d), str(m)) in upairs for d, m in zip(mols["dataset"], mols["molecule_id"])], dtype=bool)

    rx_df = pq.read_table(rx_dev04).to_pandas()
    rx_cols = _merge_score_cols(
        sl_full, rx_df,
        ["ringexo_u16_nl_hybrid", "ringexo_u16_entropy", "ringexo_u16_hybrid", "ringexo_u16_cosine"],
    )
    signals["rx_nl_hyb"] = rx_cols["ringexo_u16_nl_hybrid"]
    signals["rx_ent"] = rx_cols["ringexo_u16_entropy"]
    signals["rx_hyb"] = rx_cols["ringexo_u16_hybrid"]
    signals["rx_mix"] = 0.5 * rx_cols["ringexo_u16_nl_hybrid"] + 0.5 * rx_cols["ringexo_u16_entropy"]

    if subdag_active:
        sd_df = pq.read_table(args.subdag_dev04).to_pandas()
        sd_cols = _merge_score_cols(sl_full, sd_df, ["subdag_u16_hybrid", "subdag_u16_entropy", "subdag_u16_nl_hybrid"])
        if "subdag_u16_entropy" in sd_cols:
            signals["sd_ent"] = sd_cols["subdag_u16_entropy"]
        if "subdag_u16_hybrid" in sd_cols:
            signals["sd_hyb"] = sd_cols["subdag_u16_hybrid"]

    # Reference baselines: merged `w29a_s15_nn_hyb_018` & merged `w33a_ens50_s2a_nn_ent_018`
    def _wvec(mask: np.ndarray, val: float) -> np.ndarray:
        return np.where(mask, float(val), 0.0)

    sp_s15, cv2_s15, _ = blend_mc([(signals["fg3_s15_hyb"], _wvec(amasks["non_nak"], 0.18))])
    sp_s15_ref, _, _ = ctx["build_opt_a_sp"](signals["fg3_s15_hyb"], 0.18, ctx["non_nak_scans"])
    assert float(np.max(np.abs(sp_s15 - sp_s15_ref))) < 1e-10, f"w29a s15 parity mismatch: {np.max(np.abs(sp_s15 - sp_s15_ref))}"
    rr_s15, pm_s15 = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_s15)

    sp_s2a, cv2_s2a, _ = blend_mc([(signals["fg3_ens50_s2a_ent"], _wvec(amasks["non_nak"], 0.18))])
    sp_s2a_ref, _, _ = ctx["build_opt_a_sp"](signals["fg3_ens50_s2a_ent"], 0.18, ctx["non_nak_scans"])
    assert float(np.max(np.abs(sp_s2a - sp_s2a_ref))) < 1e-10, f"w33a ens50 parity mismatch: {np.max(np.abs(sp_s2a - sp_s2a_ref))}"
    rr_s2a, pm_s2a = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_s2a)

    _log(
        f"  [BASE PARITY] w29a s15: Env={rr_s15['noref'][slices['enveda_168']].mean()-rr_base['noref'][slices['enveda_168']].mean():+.5f} "
        f"TB={rr_s15['noref'][slices['timsbench_17']].mean()-rr_base['noref'][slices['timsbench_17']].mean():+.5f} "
        f"All={rr_s15['noref'].mean()-rr_base['noref'].mean():+.5f} | "
        f"w33a ens50_s2a: Env={rr_s2a['noref'][slices['enveda_168']].mean()-rr_base['noref'][slices['enveda_168']].mean():+.5f} "
        f"TB={rr_s2a['noref'][slices['timsbench_17']].mean()-rr_base['noref'][slices['timsbench_17']].mean():+.5f} "
        f"All={rr_s2a['noref'].mean()-rr_base['noref'].mean():+.5f}"
    )

    # 2. Evaluate systematic adduct-routed multi-forward stacks!
    arm_reports: dict[str, Any] = {}
    arm_sps_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "base_0501": (sp_base, cv2_base),
        "w29a_s15_nn_hyb_018": (sp_s15, cv2_s15),
        "w33a_ens50_s2a_nn_ent_018": (sp_s2a, cv2_s2a),
    }
    arm_pms_cache: dict[str, pd.DataFrame] = {
        "base_0501": pm_base,
        "w29a_s15_nn_hyb_018": pm_s15,
        "w33a_ens50_s2a_nn_ent_018": pm_s2a,
    }

    def _eval_and_record(name: str, ch_specs: Sequence[tuple[np.ndarray, np.ndarray]], desc: str, *, full_ci: bool = True) -> dict[str, Any]:
        sp_c, cv2_c, bst = blend_mc(ch_specs)
        rr_c, pm_c = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_c)
        ev_place = _target_mol_place(pm_c)
        d_env = float(rr_c["noref"][slices["enveda_168"]].mean() - rr_base["noref"][slices["enveda_168"]].mean())
        d_tb = float(rr_c["noref"][slices["timsbench_17"]].mean() - rr_base["noref"][slices["timsbench_17"]].mean())
        d_tb_tw = float(rr_c["twins"][slices["timsbench_17"]].mean() - rr_base["twins"][slices["timsbench_17"]].mean())
        d_all = float(rr_c["noref"].mean() - rr_base["noref"].mean())
        d_all_vs_s15 = float(rr_c["noref"].mean() - rr_s15["noref"].mean())
        d_all_vs_s2a = float(rr_c["noref"].mean() - rr_s2a["noref"].mean())
        d_nak_env = float(rr_c["noref"][slices["enveda_has_na_k"]].mean() - rr_base["noref"][slices["enveda_has_na_k"]].mean())
        d_pnp = float(rr_c["noref"][slices["public_np"]].mean() - rr_base["noref"][slices["public_np"]].mean())
        d_gnps = float(rr_c["noref"][slices["gnps_timstof"]].mean() - rr_base["noref"][slices["gnps_timstof"]].mean())
        d_pco = float(rr_c["noref"][slices["pubchem_only"]].mean() - rr_base["noref"][slices["pubchem_only"]].mean())
        passes_hard_gates = bool(d_env >= 0.00075 and d_tb >= 0.0 and d_tb_tw >= 0.0)
        rec: dict[str, Any] = {
            "description": desc,
            "blend_stats": bst,
            "passes_env_ge_s15_and_tb_ge_0": passes_hard_gates,
            "ev_70f7877841ae4d90_places": ev_place,
            "quick_noref_vs_base": {
                "enveda_168": round(d_env, 5),
                "enveda_has_na_k": round(d_nak_env, 5),
                "timsbench_17": round(d_tb, 5),
                "timsbench_twins": round(d_tb_tw, 5),
                "public_np": round(d_pnp, 5),
                "gnps_timstof": round(d_gnps, 5),
                "pubchem_only": round(d_pco, 5),
                "dev04_all": round(d_all, 5),
                "dev04_all_vs_s15": round(d_all_vs_s15, 5),
                "dev04_all_vs_s2a": round(d_all_vs_s2a, 5),
            },
        }
        if full_ci:
            rec["vs_base_0501"] = _summarize_vs_ref(rr_c, rr_base, slices, args.n_boot)
            rec["vs_w29a_s15"] = _summarize_vs_ref(rr_c, rr_s15, slices, args.n_boot)
            rec["vs_w33a_ens50_s2a"] = _summarize_vs_ref(rr_c, rr_s2a, slices, args.n_boot)
        arm_reports[name] = rec
        arm_sps_cache[name] = (sp_c, cv2_c)
        arm_pms_cache[name] = pm_c
        gate_str = "PASS-GATE" if passes_hard_gates else "tb/env-miss"
        _log(
            f"  [{gate_str:11s}] {name:42s} | Env={d_env:+.5f} (NaK={d_nak_env:+.5f}) TB={d_tb:+.5f} (tw={d_tb_tw:+.5f}, pl={ev_place.get('noref')}) | "
            f"PubNP={d_pnp:+.5f} GNPS={d_gnps:+.5f} All={d_all:+.5f} (vs s15={d_all_vs_s15:+.5f}, vs s2a={d_all_vs_s2a:+.5f})"
        )
        return rec

    _log("\n=== PART 1A: Single-Model & Pure Complementary Adduct-Routed Stacks (`non_nak=FG3`, `has_na_k=RingExo`) ===")
    _eval_and_record("rx_all_nl_hyb_015", [(signals["rx_nl_hyb"], _wvec(amasks["all"], 0.15))], "RingExo all-adducts nl_hybrid w=0.15", full_ci=False)
    _eval_and_record("rx_all_ent_015", [(signals["rx_ent"], _wvec(amasks["all"], 0.15))], "RingExo all-adducts entropy w=0.15", full_ci=False)
    _eval_and_record("rx_nak_only_nl_hyb_015", [(signals["rx_nl_hyb"], _wvec(amasks["has_na_k"], 0.15))], "RingExo has_na_k ONLY nl_hybrid w=0.15", full_ci=False)

    # Pure complementary split: FG3 on non_nak + RingExo on has_na_k (ZERO cross-interference!)
    for fg_name, fg_key in (("s15_hyb", "fg3_s15_hyb"), ("ens50_s2a_ent", "fg3_ens50_s2a_ent")):
        for rx_name, rx_key in (("rx_nl", "rx_nl_hyb"), ("rx_ent", "rx_ent")):
            for w_nak in (0.10, 0.14, 0.18, 0.22):
                _eval_and_record(
                    f"split_{fg_name}_018__{rx_name}_nak_{w_nak:.2f}",
                    [(signals[fg_key], _wvec(amasks["non_nak"], 0.18)), (signals[rx_key], _wvec(amasks["has_na_k"], w_nak))],
                    f"Complementary split: non_nak={fg_name}@0.18, has_na_k={rx_name}@{w_nak:.2f}",
                    full_ci=False,
                )

    _log("\n=== PART 1B: Joint Multi-Forward Adduct-Routed Stacks (non_nak=FG3+RingExo, has_na_k=RingExo) ===")
    joint_grid = (
        (0.16, 0.08, 0.14),
        (0.16, 0.10, 0.16),
        (0.14, 0.10, 0.16),
        (0.14, 0.12, 0.18),
        (0.12, 0.12, 0.18),
        (0.18, 0.08, 0.16),
        (0.18, 0.10, 0.18),
        (0.15, 0.15, 0.18),
    )
    for fg_name, fg_key in (("s15_hyb", "fg3_s15_hyb"), ("ens50_s2a_ent", "fg3_ens50_s2a_ent")):
        for rx_name, rx_key in (("rx_nl", "rx_nl_hyb"), ("rx_ent", "rx_ent"), ("rx_mix", "rx_mix")):
            for w_fg, w_rx_nn, w_rx_nak in joint_grid:
                _eval_and_record(
                    f"joint_{fg_name}_{w_fg:.2f}__{rx_name}_nn{w_rx_nn:.2f}_nak{w_rx_nak:.2f}",
                    [
                        (signals[fg_key], _wvec(amasks["non_nak"], w_fg)),
                        (signals[rx_key], _wvec(amasks["non_nak"], w_rx_nn) + _wvec(amasks["has_na_k"], w_rx_nak)),
                    ],
                    f"Joint 2-way: non_nak={fg_name}@{w_fg:.2f}+{rx_name}@{w_rx_nn:.2f}, has_na_k={rx_name}@{w_rx_nak:.2f}",
                    full_ci=False,
                )
            # 3-way formate-protected variant: formate -> FG3 only; other non_nak -> FG3 + RingExo; has_na_k -> RingExo only!
            for w_fg, w_rx_nn, w_rx_nak in ((0.16, 0.10, 0.16), (0.14, 0.12, 0.18), (0.18, 0.10, 0.18)):
                _eval_and_record(
                    f"route3_{fg_name}_{w_fg:.2f}__{rx_name}_nofa{w_rx_nn:.2f}_nak{w_rx_nak:.2f}",
                    [
                        (signals[fg_key], _wvec(amasks["non_nak"], w_fg)),
                        (signals[rx_key], _wvec(amasks["non_nak_no_fa"], w_rx_nn) + _wvec(amasks["has_na_k"], w_rx_nak)),
                    ],
                    f"3-way blind routing: formate={fg_name}@{w_fg:.2f}, other_non_nak={fg_name}@{w_fg:.2f}+{rx_name}@{w_rx_nn:.2f}, has_na_k={rx_name}@{w_rx_nak:.2f}",
                    full_ci=False,
                )

    # 3. Strict Nested 5-Fold OOF Selection for Pure Complementary Split AND 2-Way / 3-Way Stacks!
    _log("\n=== PART 1C: Strict Nested 5-Fold OOF Multi-Forward Selection (stdR == 1.0, 0% Prior Shrinkage) ===")
    # 3a. Pure Complementary Split OOF (`non_nak = FG3 @ 0.18`, nested 5-fold OOF chooses `w_rx_nak` on `has_na_k` ONLY!)
    split_w_grid = (0.0, 0.08, 0.12, 0.14, 0.16, 0.18, 0.22)
    for fam_name, fg_key, rx_key in (
        ("oof_split_s15_plus_rx_nl", "fg3_s15_hyb", "rx_nl_hyb"),
        ("oof_split_s15_plus_rx_ent", "fg3_s15_hyb", "rx_ent"),
        ("oof_split_ens50_s2a_plus_rx_nl", "fg3_ens50_s2a_ent", "rx_nl_hyb"),
        ("oof_split_ens50_s2a_plus_rx_ent", "fg3_ens50_s2a_ent", "rx_ent"),
    ):
        pre_rr = {}
        for wn in split_w_grid:
            specs = [(signals[fg_key], _wvec(amasks["non_nak"], 0.18))]
            if wn > 0.0:
                specs.append((signals[rx_key], _wvec(amasks["has_na_k"], wn)))
            sp_g, _, _ = blend_mc(specs)
            rr_g, _ = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_g)
            pre_rr[wn] = rr_g["noref"]
        w_rx_oof = np.zeros(n_mol, dtype=np.float64)
        fold_picks: dict[str, float] = {}
        for f in DEV_FOLDS:
            fs = str(f)
            tr, te = folds != fs, folds == fs
            best_wn = max(split_w_grid, key=lambda w: float(pre_rr[w][tr].mean()))
            fold_picks[f"fold_{fs}"] = float(best_wn)
            w_rx_oof[te] = np.where(amasks["has_na_k"][te], best_wn, 0.0)
        rec = _eval_and_record(
            fam_name,
            [(signals[fg_key], _wvec(amasks["non_nak"], 0.18)), (signals[rx_key], w_rx_oof)],
            f"Strict nested 5-fold OOF pure complementary split ({fam_name}): folds={fold_picks}",
            full_ci=True,
        )
        rec["fold_picks"] = fold_picks

    # 3b. Joint 2-Way / 3-Way OOF
    for fam_name, fg_key, rx_key, protect_fa in (
        ("oof_s15_plus_rx_nl_2way", "fg3_s15_hyb", "rx_nl_hyb", False),
        ("oof_s15_plus_rx_nl_3way_nofa", "fg3_s15_hyb", "rx_nl_hyb", True),
        ("oof_ens50_s2a_plus_rx_nl_2way", "fg3_ens50_s2a_ent", "rx_nl_hyb", False),
        ("oof_ens50_s2a_plus_rx_ent_2way", "fg3_ens50_s2a_ent", "rx_ent", False),
    ):
        nn_rx_mask = amasks["non_nak_no_fa"] if protect_fa else amasks["non_nak"]
        grid_pts = [
            (0.18, 0.00, 0.00),
            (0.18, 0.00, 0.14),
            (0.18, 0.00, 0.18),
            (0.16, 0.08, 0.14),
            (0.16, 0.10, 0.16),
            (0.14, 0.10, 0.16),
            (0.14, 0.12, 0.18),
            (0.18, 0.08, 0.16),
            (0.18, 0.10, 0.18),
            (0.15, 0.15, 0.18),
        ]
        pre_rr = {}
        for pt in grid_pts:
            w_fg, w_rx_nn, w_rx_nak = pt
            specs = [(signals[fg_key], _wvec(amasks["non_nak"], w_fg))]
            if w_rx_nn > 0.0 or w_rx_nak > 0.0:
                specs.append((signals[rx_key], _wvec(nn_rx_mask, w_rx_nn) + _wvec(amasks["has_na_k"], w_rx_nak)))
            sp_g, _, _ = blend_mc(specs)
            rr_g, _ = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_g)
            pre_rr[pt] = rr_g["noref"]

        w_fg_oof = np.zeros(n_mol, dtype=np.float64)
        w_rx_oof = np.zeros(n_mol, dtype=np.float64)
        fold_picks_j: dict[str, list[float]] = {}
        for f in DEV_FOLDS:
            fs = str(f)
            tr, te = folds != fs, folds == fs
            best_pt = max(grid_pts, key=lambda p: float(pre_rr[p][tr].mean()))
            fold_picks_j[f"fold_{fs}"] = list(best_pt)
            w_fg_oof[te] = np.where(amasks["non_nak"][te], best_pt[0], 0.0)
            w_rx_oof[te] = np.where(nn_rx_mask[te], best_pt[1], 0.0) + np.where(amasks["has_na_k"][te], best_pt[2], 0.0)

        rec = _eval_and_record(
            fam_name,
            [(signals[fg_key], w_fg_oof), (signals[rx_key], w_rx_oof)],
            f"Strict nested 5-fold OOF ({fam_name}): folds={fold_picks_j}",
            full_ci=True,
        )
        rec["fold_picks"] = fold_picks_j

    # Strictly unseen Step-B check (`ens50_s2b + RingExo` on `3,050` unseen mols, Enveda excluded!)
    step_b_unseen_report: dict[str, Any] = {}
    if unseen_s2b_mask is not None:
        _log("\n=== PART 1D: Step B Strictly Unseen `3,050` Mols (`ens50_s2b + RingExo`, Enveda Excluded!) ===")
        unseen_slices = {
            "timsbench_17": slices["timsbench_17"],
            "public_np_unseen": slices["public_np"] & unseen_s2b_mask,
            "gnps_unseen": slices["gnps_timstof"] & unseen_s2b_mask,
            "unseen_all": unseen_s2b_mask,
        }
        sp_s2b_only, _, _ = blend_mc([(signals["fg3_ens50_s2b_ent"], _wvec(amasks["non_nak"] & unseen_s2b_mask, 0.18))])
        rr_s2b_only, pm_s2b_only = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_s2b_only)
        for label, w_fg, w_rx_nn, w_rx_nak, rx_key in (
            ("s2b_only_nn018", 0.18, 0.0, 0.0, "rx_nl_hyb"),
            ("s2b_nn018_plus_rx_nak018", 0.18, 0.0, 0.18, "rx_nl_hyb"),
            ("s2b_nn016_rx_nl_nn010_nak016", 0.16, 0.10, 0.16, "rx_nl_hyb"),
            ("s2b_nn018_rx_nl_nn010_nak018", 0.18, 0.10, 0.18, "rx_nl_hyb"),
            ("s2b_nn016_rx_mix_nn010_nak016", 0.16, 0.10, 0.16, "rx_mix"),
        ):
            specs = [(signals["fg3_ens50_s2b_ent"], _wvec(amasks["non_nak"] & unseen_s2b_mask, w_fg))]
            if w_rx_nn > 0.0 or w_rx_nak > 0.0:
                specs.append((signals[rx_key], _wvec((amasks["non_nak"] & unseen_s2b_mask), w_rx_nn) + _wvec((amasks["has_na_k"] & unseen_s2b_mask), w_rx_nak)))
            sp_u, _, bst_u = blend_mc(specs)
            rr_u, pm_u = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_u)
            step_b_unseen_report[label] = {
                "blend_stats": bst_u,
                "ev_70f7877841ae4d90_places": _target_mol_place(pm_u),
                "vs_base_0501": _summarize_vs_ref(rr_u, rr_base, unseen_slices, args.n_boot),
                "vs_w29a_s15": _summarize_vs_ref(rr_u, rr_s15, unseen_slices, args.n_boot),
                "vs_s2b_only": _summarize_vs_ref(rr_u, rr_s2b_only, unseen_slices, args.n_boot),
            }
            nr_b = step_b_unseen_report[label]["vs_base_0501"]["noref"]
            nr_s2b = step_b_unseen_report[label]["vs_s2b_only"]["noref"]
            _log(
                f"  [UNSEEN {label:32s}] TB={nr_b['timsbench_17']['delta']:+.5f} (pl={_target_mol_place(pm_u).get('noref')}) | "
                f"PubNP_u={nr_b['public_np_unseen']['delta']:+.5f} GNPS_u={nr_b['gnps_unseen']['delta']:+.5f} "
                f"All_u={nr_b['unseen_all']['delta']:+.5f} (vs s2b_only={nr_s2b['unseen_all']['delta']:+.5f} [{nr_s2b['unseen_all']['ci_lo']:+.5f},{nr_s2b['unseen_all']['ci_hi']:+.5f}])"
            )

    # 4. Official in-memory `judge.py cube --tier dev04` (no log!) on top OOF winners
    _log("\n=== PART 1E: Official In-Memory `judge.py cube --tier dev04` (`n_boot=10,000`, `require_twins=True`) ===")
    cube_dir = INPUTS / "dev04_cube"
    cube_manifest = json.loads((cube_dir / "manifest.json").read_text(encoding="utf-8"))
    pm_wave_d = J._load_frozen_baseline(cube_dir, cube_manifest, "wave_d_s4_t1a")
    if pm_wave_d is None:
        _, mols_c, base_c, chans_c = DC.load_cube(cube_dir)
        pm_wave_d = J.score_arrangement_on_cube(
            mols_c, base_c, chans_c, J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir),
            tier="dev04", cube_dir=cube_dir,
        )

    # Also compute full CI for the best gate-passing `s15 + RingExo` arm if any!
    gate_pass_arms = [
        (k, v["quick_noref_vs_base"]["dev04_all"])
        for k, v in arm_reports.items()
        if v["passes_env_ge_s15_and_tb_ge_0"]
    ]
    best_gate_pass = max(gate_pass_arms, key=lambda x: x[1])[0] if gate_pass_arms else None
    judge_arms = [
        "oof_split_ens50_s2a_plus_rx_nl",
        "oof_split_ens50_s2a_plus_rx_ent",
        "oof_split_s15_plus_rx_nl",
        "oof_s15_plus_rx_nl_2way",
        "oof_ens50_s2a_plus_rx_nl_2way",
    ]
    if best_gate_pass and best_gate_pass not in judge_arms:
        judge_arms.append(best_gate_pass)

    judge_results: dict[str, Any] = {}
    for aname in judge_arms:
        if aname not in arm_pms_cache:
            continue
        pm_c = arm_pms_cache[aname]
        jrec: dict[str, Any] = {}
        for rname, pm_ref in (
            ("vs_wave_d_s4_t1a", pm_wave_d),
            ("vs_base_0501", pm_base),
            ("vs_w29a_s15", pm_s15),
            ("vs_w33a_ens50_s2a", pm_s2a),
        ):
            rep = J.compare_per_molecule(mols, pm_ref, pm_c, tier="dev04", modes=("noref", "twins", "nolib"), n_boot=args.n_boot)
            verd, reas = J.decide_verdict(rep, tier="dev04", require_twins=True)
            nr = rep["noref"]
            jrec[rname] = {
                "verdict": verd,
                "reasons": reas,
                "dev_0_4": nr["dev_0_4"],
                "np_0_4": nr["np_0_4"],
                "enveda_0_4": nr["enveda_0_4"],
                "timsbench": nr["timsbench"],
                "twins_timsbench": rep["twins"]["timsbench"],
                "public_np_0_4": nr["public_np_0_4"],
                "gnps_0_4": nr["gnps_0_4"],
            }
        judge_results[aname] = jrec
        _log(
            f"  [JUDGE {aname:38s}] vs_base={jrec['vs_base_0501']['verdict']:12s} ({jrec['vs_base_0501']['dev_0_4']['diff']:+.4f}) | "
            f"vs_s15={jrec['vs_w29a_s15']['verdict']:12s} ({jrec['vs_w29a_s15']['dev_0_4']['diff']:+.4f} {jrec['vs_w29a_s15']['dev_0_4']['ci95']}) | "
            f"vs_s2a={jrec['vs_w33a_ens50_s2a']['verdict']:12s} ({jrec['vs_w33a_ens50_s2a']['dev_0_4']['diff']:+.4f} {jrec['vs_w33a_ens50_s2a']['dev_0_4']['ci95']})"
        )

    # 5. Part 2 FIRST (`~5s`!) + atomic intermediate JSON save BEFORE `boardsim_ac` so nothing can ever be lost!
    _log("\n=== PART 2: Multi-Forward `mass_vnp U3_B2_bio` Stage-2 `C1` Evaluator (Nested 5-Fold OOF, `w >= 0`) ===")
    c1_res = _run_mass_vnp_c1_multiforward(
        fg3_vnp_pq=args.fg3_vnp,
        rx_vnp_pq=args.ringexo_vnp,
        subdag_vnp_pq=args.subdag_vnp,
    )

    def _save_report(bs_obj: dict[str, Any]) -> dict[str, Any]:
        out_payload = {
            "schema_version": "w36a_mega_forward_stack/v1",
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "inputs": {
                "fg3_s15": str(args.fg3_s15),
                "fg3_s2a": str(args.fg3_s2a) if args.fg3_s2a.is_file() else None,
                "fg3_s2b": str(args.fg3_s2b) if args.fg3_s2b.is_file() else None,
                "ringexo_dev04": str(rx_dev04),
                "ringexo_tag": rx_tag,
                "subdag_dev04": str(args.subdag_dev04) if subdag_active else None,
            },
            "adduct_mask_counts": {k: int(v.sum()) for k, v in amasks.items()},
            "best_gate_passing_arm": best_gate_pass,
            "part1_arms": arm_reports,
            "part1_step_b_unseen": step_b_unseen_report,
            "part1_official_judge": judge_results,
            "part1_boardsim_ac": bs_obj,
            "part2_mass_vnp_c1": c1_res,
            "casmi_files_read": 0,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out_json.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(out_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, args.out_json)
        return out_payload

    _save_report({})
    _log(f"Saved pre-boardsim checkpoint JSON to {args.out_json}")

    # 6. Coupled `boardsim_ac dev_2_3` evaluation on compact top finalists (fast!)
    boardsim_res: dict[str, Any] = {}
    if not args.skip_boardsim:
        _log("\n=== PART 1F: Coupled `boardsim_ac dev_2_3` (`in-DB` + Stacked `w30a U3_B2_bio` KEEP1 `r2r3_t30` & `sufmax2_k1`) ===")
        bs_arm_names = [
            "base_0501",
            "w29a_s15_nn_hyb_018",
            "w33a_ens50_s2a_nn_ent_018",
            "oof_split_ens50_s2a_plus_rx_nl",
            "oof_split_ens50_s2a_plus_rx_ent",
            "oof_s15_plus_rx_nl_2way",
        ]
        if best_gate_pass and best_gate_pass not in bs_arm_names:
            bs_arm_names.append(best_gate_pass)
        bs_arms = {k: arm_sps_cache[k] for k in bs_arm_names if k in arm_sps_cache}
        boardsim_res = _run_boardsim_eval(ctx, bs_arms, n_boot=args.n_boot)
        for sec in ("in_db", "stacked_u3b2_keep1_r2r3_t30", "stacked_u3b2_keep1_sufmax2_k1"):
            _log(f"  --- boardsim_ac {sec} ---")
            for k, v in boardsim_res[sec].items():
                p2_str = f" p2_honest={v['probe2_honest_m7']:.5f}" if "probe2_honest_m7" in v else ""
                vs_s15 = v.get("m7_vs_w29a_s15_nn_hyb_018")
                vs_s2a = v.get("m7_vs_w33a_ens50_s2a_nn_ent_018")
                s15_s = f" vs_s15={vs_s15['delta']:+.5f}{'*' if vs_s15['ci_positive'] else ''}" if vs_s15 else ""
                s2a_s = f" vs_s2a={vs_s2a['delta']:+.5f}{'*' if vs_s2a['ci_positive'] else ''}" if vs_s2a else ""
                c2b = v["by_stratum_delta"].get("Class2B_unannot", 0.0)
                c2a = v["by_stratum_delta"].get("Class2A_coconut", 0.0)
                _log(
                    f"    {k:38s} | m7={v['m7_canon']:.5f} ({v['m7_delta_vs_base0501']:+.5f}){p2_str} | "
                    f"m6={v['m6_sub1_delta_vs_base0501']:+.5f} | C2A={c2a:+.5f} C2B={c2b:+.5f}{s15_s}{s2a_s}"
                )

    out_payload = _save_report(boardsim_res)
    _log(f"\nSaved {args.out_json} in {out_payload['elapsed_seconds']:.1f}s (best_gate_passing_arm={best_gate_pass})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
