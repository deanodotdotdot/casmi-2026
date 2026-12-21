"""Shared leak-free placement & coupled `boardsim_ac dev_2_3` evaluation helpers for Wave 19A.

Zero CASMI reads, zero `sealed_1_3` reads, zero `pickle`, zero edits to `boardsim_ac.py`.
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import judge as J
from pipeline.evaluation.orthogonal_scorecard import DEV_DATASET_HASHES, DEV_FOLDS, KEY_COLS
from pipeline.fiora_timstof.prod_scorer import blend_fiora_into_glacier_slot
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import combiner as rank_combiner
from pipeline.isomer_rank import idf_modcos_ana as IMA
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import score as rank_score
from pipeline.isomer_rank import scorers as rank_scorers
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.orth_anacross import prod_scorer as PS
from pipeline.paths import INPUTS, OUT
from pipeline.results.w15_ma1a_combiner_v2.eval_ma1a_combiner_v2 import _zscore_per_mol
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest
from pipeline.results.w18_c2a_full16_w13c1.eval_up16_pooling import (
    PoolPolicy,
    pool_per_scan_scores,
    reconstruct_anacross_per_scan,
)
from pipeline.subformula_ranker import scorer as SR_SCORER

# CRITICAL ZERO-LEAKAGE STRATUM -> VIRTUAL POOL CONDITION MAPPING:
#   - Class 1 (twins): `base` virtual pool (guarded by library_max < 0.80)
#   - Class 2A / 2B (noref): `3a` virtual pool (self excluded from lib_consensus / parents)
#   - Class 3A (Leave-IK14-Out): `3a` virtual pool
#   - Class 3B (Leave-Congener-Cluster-Out, T < 0.72): `3b` virtual pool
STRATUM_TO_VIRT_COND: dict[str, str] = {
    "Class1_twins": "base",
    "Class2A_coconut": "3a",
    "Class2B_unannot": "3a",
    "Class3A_1hop": "3a",
    "Class3B_cluster": "3b",
}

UP16_PACK_DIR = Path("/home/dean/mass-spec-w18-c2a-full16-w13c1/build/w18_c2a_full16_w13c1/up16_pack")
UP16_SCORED_DIR = Path("/home/dean/mass-spec-w18-c2a-full16-w13c1/build/w18_c2a_full16_w13c1/up16_scored")
FIORA_SCORES_PQ = Path("/home/dean/mass-spec-w18b-c2a-fiora-ik14-v2/build/w18b_c2a_fiora_ik14_v2/colab_out/full/dev04_scores_full_best.parquet")
IDF_POOL01_NPZ = Path("/home/dean/mass-spec-w18b-c2a-idf-modcos-ana/build/w18b_c2a_idf_modcos_ana/pool01_pots.npz")
IDF_SIG = "idf_armC_pool01_u16"
M7_PROBES_JSON = ROOT / "pipeline" / "results" / "w16_probe_calibration" / "m7_probes.json"
WORK_DIR = OUT / "w19a_mass_vnp"


def mrr_at_k(keys: Sequence[str], truth_keys: set[str] | frozenset[str], k: int = 25) -> float:
    for r, ck in enumerate(keys[:k], start=1):
        if ck in truth_keys:
            return 1.0 / float(r)
    return 0.0


def place_virtual_candidates(
    db_top25_keys: Sequence[str],
    virt_cands: Sequence[Mapping[str, Any]],
    *,
    lock_k: int = 2,
    max_insert: int = 6,
    lib_max: float = 0.0,
    lib_gate: float = 0.80,
    dedup_mode: str = "top25",
    db_shortlist_keys: set[str] | frozenset[str] | None = None,
    score_key: str = "score_oof5",
    score_floor: float | None = None,
    top_k: int = 25,
    # Optional neural margin gates for P_k1_r3 (Rank 3), P_k1_r2 (Rank 2) & P_r1_cal (Rank 1):
    db_top1_neural: float | None = None,
    db_top2_neural: float | None = None,
    db_top3_neural: float | None = None,
    db_max_spectral: float | None = None,
    neural_key: str | None = None,
    rank1_margin: float | None = None,
    rank1_ps_min: float | None = None,
    rank1_score_min: float | None = None,
    rank2_margin: float | None = None,
    rank3_margin: float | None = None,
    require_margin_for_insert: bool = False,
    lowconf_db_cap: float | None = None,
    lowconf_fill_max: int = 0,
) -> tuple[list[str], dict[str, Any]]:
    """Deterministic, deduplicated, KEEP1/library-guarded virtual candidate placement.

    Invariants (enforced by assertions and unit tests):
      1. If `lib_max >= lib_gate` (default `0.80`), returns `db_top25_keys[:top_k]` untouched.
      2. Never emits duplicate `comp_key`s (`len(out) == len(set(out))`).
      3. Always emits at most `top_k` (default `25`) candidates.
      4. When `lock_k >= 1` and `rank1_margin is None`: Rank 1 is strictly locked
         (`out[0] == db_top25_keys[0]` whenever `db_top25_keys` is non-empty -> `H_top1 == 0.0`).
      5. `dedup_mode == "top25"` excludes virtual keys already in `db_top25_keys`;
         `dedup_mode == "shortlist"` additionally excludes virtual keys already in `db_shortlist_keys`.
    """
    if dedup_mode not in ("top25", "shortlist"):
        raise ValueError(f"Unknown dedup_mode {dedup_mode!r}; expected 'top25' or 'shortlist'")

    # Deduplicate baseline DB list defensively
    base_keys: list[str] = []
    seen_base: set[str] = set()
    for k in db_top25_keys:
        ks = str(k)
        if ks and ks not in seen_base:
            seen_base.add(ks)
            base_keys.append(ks)
            if len(base_keys) >= top_k:
                break

    if (math.isfinite(lib_max) and lib_max >= lib_gate) or not virt_cands or max_insert <= 0:
        return base_keys[:top_k], {"n_inserted": 0, "rank1_override": False, "rank2_override": False, "lib_gated": bool(lib_max >= lib_gate)}

    excl: set[str] = set(base_keys)
    if dedup_mode == "shortlist" and db_shortlist_keys:
        excl |= set(db_shortlist_keys)

    # Filter & deduplicate eligible virtual candidates in descending order of score_key
    elig: list[Mapping[str, Any]] = []
    seen_v: set[str] = set()
    for vc in virt_cands:
        ck = str(vc.get("comp_key") or "")
        if not ck or ck in excl or ck in seen_v:
            continue
        sc = float(vc.get(score_key, -1e9))
        if not math.isfinite(sc):
            continue
        if score_floor is not None and sc < score_floor:
            continue
        seen_v.add(ck)
        elig.append(vc)

    if not elig:
        return base_keys[:top_k], {"n_inserted": 0, "rank1_override": False, "rank2_override": False, "lib_gated": False}

    # Policy C / P_r1_cal optional gated Rank-1 override (only if lock_k == 0 and rank1_margin is set)
    rank1_override = False
    rank2_override = False
    eff_lock = max(0, int(lock_k))

    def _get_vn(vc: Mapping[str, Any]) -> float:
        return float(vc.get(neural_key, float("nan"))) if neural_key is not None else float("nan")

    if eff_lock == 0 and rank1_margin is not None and neural_key is not None and db_top1_neural is not None and math.isfinite(db_top1_neural):
        v0 = elig[0]
        v0_n = _get_vn(v0)
        v0_ps = float(v0.get("ps_modcos", 0.0))
        v0_sc = float(v0.get(score_key, -1e9))
        pass_m = math.isfinite(v0_n) and ((v0_n - float(db_top1_neural)) >= float(rank1_margin))
        pass_ps = True if rank1_ps_min is None else (v0_ps >= float(rank1_ps_min))
        pass_sc = True if rank1_score_min is None else (v0_sc >= float(rank1_score_min))
        if pass_m and pass_ps and pass_sc:
            rank1_override = True
            eff_lock = 0
        else:
            eff_lock = 1 if rank2_margin is not None else 2
    elif eff_lock == 0 and rank1_margin is not None:
        eff_lock = 1 if rank2_margin is not None else 2

    if not rank1_override and rank2_margin is not None and neural_key is not None and db_top2_neural is not None and math.isfinite(db_top2_neural):
        v0 = elig[0]
        v0_n = _get_vn(v0)
        if math.isfinite(v0_n) and ((v0_n - float(db_top2_neural)) >= float(rank2_margin)):
            rank2_override = True
            eff_lock = 1
        else:
            eff_lock = max(eff_lock, 2)
    elif not rank1_override and rank2_margin is not None:
        eff_lock = max(eff_lock, 2)

    # Select which eligible virtual candidates actually insert
    selected_cands: list[Mapping[str, Any]] = []
    if rank1_override:
        # Rank 1 cleared: insert v0 at Rank 1, plus optionally up to max_insert-1 additional candidates clearing rank2/rank3 margin (or top remaining if not strict)
        selected_cands.append(elig[0])
        if max_insert > 1:
            for vc in elig[1:]:
                if len(selected_cands) >= max_insert:
                    break
                if require_margin_for_insert and neural_key is not None:
                    vn = _get_vn(vc)
                    ref_s = db_top2_neural if (db_top2_neural is not None and math.isfinite(db_top2_neural)) else db_top1_neural
                    req_m = rank2_margin if rank2_margin is not None else rank1_margin
                    if ref_s is None or not math.isfinite(ref_s) or not math.isfinite(vn) or (vn - float(ref_s)) < float(req_m):
                        continue
                selected_cands.append(vc)
    elif rank2_override:
        selected_cands.append(elig[0])
        if max_insert > 1:
            for vc in elig[1:]:
                if len(selected_cands) >= max_insert:
                    break
                if require_margin_for_insert and neural_key is not None and db_top2_neural is not None and math.isfinite(db_top2_neural):
                    vn = _get_vn(vc)
                    if not math.isfinite(vn) or (vn - float(db_top2_neural)) < float(rank2_margin):
                        continue
                selected_cands.append(vc)
    elif rank3_margin is not None and neural_key is not None:
        # P_k1_r3: lock Ranks 1-2, insert at most max_insert virtuals clearing s_virt - db_top3 >= rank3_margin
        if db_top3_neural is not None and math.isfinite(db_top3_neural):
            for vc in elig:
                if len(selected_cands) >= max_insert:
                    break
                vn = _get_vn(vc)
                if math.isfinite(vn) and (vn - float(db_top3_neural)) >= float(rank3_margin):
                    selected_cands.append(vc)
    elif require_margin_for_insert:
        # Strict gated mode where neither Rank-1 nor Rank-2 nor Rank-3 gate fired -> insert 0 unless lowconf triggers!
        selected_cands = []
    else:
        selected_cands = list(elig[:max_insert])

    # Optional low-confidence DB fallback fill at Ranks 3+ (only when DB max spectral score < lowconf_db_cap)
    lowconf_used = False
    if (
        lowconf_db_cap is not None
        and lowconf_fill_max > 0
        and db_max_spectral is not None
        and math.isfinite(db_max_spectral)
        and float(db_max_spectral) < float(lowconf_db_cap)
    ):
        lowconf_used = True
        if not selected_cands:
            eff_lock = max(eff_lock, 2)
        seen_sel = {str(vc["comp_key"]) for vc in selected_cands}
        target_n = max(len(selected_cands), min(max_insert, int(lowconf_fill_max)))
        for vc in elig:
            if len(selected_cands) >= target_n:
                break
            ck = str(vc["comp_key"])
            if ck not in seen_sel:
                seen_sel.add(ck)
                selected_cands.append(vc)

    if not selected_cands:
        return base_keys[:top_k], {
            "n_inserted": 0,
            "rank1_override": False,
            "rank2_override": False,
            "eff_lock": eff_lock,
            "lowconf_used": lowconf_used,
            "lib_gated": False,
        }

    prefix = base_keys[:eff_lock]
    insert_keys = [str(vc["comp_key"]) for vc in selected_cands]
    ins_set = set(insert_keys)
    tail = [k for k in base_keys[eff_lock:] if k not in ins_set]
    final_keys = (prefix + insert_keys + tail)[:top_k]

    # Strict invariants
    assert len(final_keys) <= top_k
    assert len(final_keys) == len(set(final_keys)), "Duplicate comp_key emitted by place_virtual_candidates!"
    if eff_lock >= 1 and base_keys:
        assert final_keys[0] == base_keys[0], "Rank-1 lock violated!"

    return final_keys, {
        "n_inserted": len(insert_keys),
        "rank1_override": rank1_override,
        "rank2_override": rank2_override,
        "eff_lock": eff_lock,
        "lowconf_used": lowconf_used,
        "lib_gated": False,
    }


def _build_luts_0501_and_w18e() -> dict[str, Any]:
    """Reproduce exact `eval_keep1_idf_all.py` spectral LUTs for `0.501` (`w18_0500_lse_fiora_v2`)
    and `w18e` (`postBDN_k1_idf_w0.35`). Zero CASMI reads."""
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

    sl_df = pd.read_parquet(UP16_PACK_DIR / "up16_shortlist.parquet")
    scans_df = pd.read_parquet(UP16_PACK_DIR / "up16_scans_meta.parquet").sort_values("scan_global_id").reset_index(drop=True)
    pidx = pd.read_parquet(UP16_SCORED_DIR / "pair_index.parquet")
    ps_e4 = pd.read_parquet(UP16_SCORED_DIR / "per_scan_ens4.parquet")
    ps_fl = pd.read_parquet(UP16_SCORED_DIR / "per_scan_flare.parquet")
    ps_w13 = pd.read_parquet(UP16_SCORED_DIR / "per_scan_w13c1.parquet")
    ps_g2 = pd.read_parquet(UP16_SCORED_DIR / "per_scan_glacier_v2.parquet")
    ana_arr, _ = reconstruct_anacross_per_scan(UP16_PACK_DIR, UP16_SCORED_DIR, pidx)
    ana_arr = ana_arr.astype(np.float64)

    sl_by_mol = {int(mi): g["cand_row_idx"].to_numpy(np.int32) for mi, g in sl_df.sort_values(["mol_idx", "cand_row_idx"]).groupby("mol_idx", sort=True)}
    sc_by_mol = {int(mi): g["scan_global_id"].to_numpy(np.int32) for mi, g in scans_df.sort_values(["mol_idx", "scan_idx"]).groupby("mol_idx", sort=True)}
    mol_slices, cur = [], 0
    for mi in sorted(set(sl_by_mol) & set(sc_by_mol)):
        c_rows, sgids = sl_by_mol[mi], sc_by_mol[mi]
        mol_slices.append((mi, cur, len(c_rows), c_rows, sgids))
        cur += len(sgids) * len(c_rows)
    n_cands = len(sl_df)

    fiora_df = pq.read_table(FIORA_SCORES_PQ, columns=["dataset", "molecule_id", "key", "orig_row", "fiora_u16_hybrid"]).to_pandas()
    sl_fiora = sl_df[["dataset", "molecule_id", "key", "orig_row"]].merge(
        fiora_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left", validate="one_to_one"
    )
    fiora_hyb = sl_fiora["fiora_u16_hybrid"].to_numpy(np.float64)

    with np.load(IDF_POOL01_NPZ, allow_pickle=False) as z_idf:
        idf_pots = {
            "noref": (z_idf[f"{IDF_SIG}__nr_val"].astype(np.float64).copy(), z_idf[f"{IDF_SIG}__nr_cov"].astype(bool).copy()),
            "twins": (z_idf[f"{IDF_SIG}__tw_val"].astype(np.float64).copy(), z_idf[f"{IDF_SIG}__tw_cov"].astype(bool).copy()),
        }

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
    rk_v = rank_scorers.combine_checkpoint_cosines(
        [pool_per_scan_scores(ps_e4[k].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["l10"]) for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")],
        s_mol, mode="zscore_mean",
    )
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

    return {
        "sl_full": sl_full,
        "sp_fiora_base": sp_fiora_base,
        "sp_cv2_fiora": sp_cv2_fiora,
        "idf_pots": idf_pots,
    }


def _capture_boards_for_arms(
    bctx: BAC.BoardSimContext,
    boards: list[pd.DataFrame],
    manifest_bs: pd.DataFrame,
    luts: Mapping[str, Any],
    *,
    log=print,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Shared bit-exact (`0.0e+00` vs `BAC.evaluate_profile_across_boards`) capture of post-BDN /
    post-KEEP1 / post-Reach Top-25, real `lib_max`, real `shortlist_keys`, and `base_mrr` for BOTH
    `base_0501` (`w18_0500_lse_fiora_v2`) and `base_w18e` (`postBDN_k1_idf_w0.35`)."""
    sl_full = luts["sl_full"]
    prim_pairs = set(bctx.mol_cands.keys())
    sl_prim_idx = np.flatnonzero([((str(d), str(m)) in prim_pairs) for d, m in zip(sl_full["dataset"], sl_full["molecule_id"])])
    sl_prim = sl_full.iloc[sl_prim_idx][["dataset", "molecule_id", "key"]].reset_index(drop=True)

    def _build_lut(arr: np.ndarray, mask: np.ndarray | None = None) -> dict[tuple[str, str], dict[str, float]]:
        lk: dict[tuple[str, str], dict[str, float]] = {}
        tmp_df = sl_prim.assign(v=arr[sl_prim_idx])
        if mask is not None:
            tmp_df = tmp_df[mask[sl_prim_idx]]
        for (ds, mid), grp in tmp_df.groupby(["dataset", "molecule_id"], sort=False):
            lk[(str(ds), str(mid))] = dict(zip(grp["key"].astype(str), grp["v"].to_numpy(np.float64)))
        return lk

    lut_fiora = _build_lut(luts["sp_fiora_base"])
    lut_cv2_fiora = _build_lut(luts["sp_cv2_fiora"])
    prior_lut = _build_lut(np.nan_to_num(sl_full["prior"].to_numpy(np.float64), nan=0.0))
    pot_nr_lut = _build_lut(luts["idf_pots"]["noref"][0], luts["idf_pots"]["noref"][1])
    pot_tw_lut = _build_lut(luts["idf_pots"]["twins"][0], luts["idf_pots"]["twins"][1])

    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    spec_now13 = replace(spec_0492, subformula_ranker_weight=0.0)

    bdn_pairs: dict[str, Any] = {}
    orig_prep = BAC._prepare_molecule_stage1_stage2
    orig_bdn = BDN.apply_batch_delta_network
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

    fold_map = {
        (str(d), str(m)): str(f)
        for d, m, f in zip(manifest_bs["dataset"], manifest_bs["molecule_id"], manifest_bs["fold"])
    }

    # Capture both baselines and verify bit-exact 0.0 diff vs BAC.evaluate_profile_across_boards
    obs_meta: list[dict[str, Any]] = []
    arms_captured: dict[str, list[dict[str, Any]]] = {}

    for arm_name, w_idf in (("base_0501", 0.0), ("base_w18e", 0.35)):
        t_a = time.time()
        arm_cache: dict[tuple[str, str, str], tuple[pd.DataFrame, set[str]]] = {}
        cur_stratum: dict[str, str] = {}

        def _prep_arm(c_ctx, ds, mid, stratum, sp_spec, **kw):
            cur_stratum[f"{ds}:{mid}"] = str(stratum)
            k = (str(ds), str(mid), str(stratum))
            hit = arm_cache.get(k)
            if hit is not None:
                return hit
            df0, excl = base_prep_cache[k]
            mb = lut_fiora.get((str(ds), str(mid)))
            if df0.empty or not mb:
                arm_cache[k] = (df0, excl)
                return df0, excl
            sl_idx = np.flatnonzero(df0["in_shortlist"].to_numpy(dtype=bool))
            if len(sl_idx) == 0:
                arm_cache[k] = (df0, excl)
                return df0, excl
            ks_l = df0["key"].astype(str).to_numpy()[sl_idx]
            sp_b = df0["sp_all"].to_numpy(dtype=np.float64).copy()
            tot_b = df0["tot_base"].to_numpy(dtype=np.float64).copy()
            for j, kk in enumerate(ks_l):
                if kk in mb:
                    v = mb[kk]
                    idx = sl_idx[j]
                    tot_b[idx] += v - sp_b[idx]
                    sp_b[idx] = v
            df = df0.copy()
            df["sp_all"] = sp_b
            df["tot_base"] = tot_b
            df["sp_plus_f"] = sp_b + df["formula"].to_numpy(dtype=np.float64)
            arm_cache[k] = (df, excl)
            return df, excl

        def _bdn_arm(*, mol_arr, n_mol, mol_ids, tot, frank, keys, smiles, formula_key, spectra, lib_sim, lib_cut, batch_ids, config, precomputed_batch_pairs):
            tot_post, info = orig_bdn(
                mol_arr=mol_arr, n_mol=n_mol, mol_ids=mol_ids, tot=tot, frank=frank, keys=keys,
                smiles=smiles, formula_key=formula_key, spectra=spectra, lib_sim=lib_sim, lib_cut=lib_cut,
                batch_ids=batch_ids, config=config, precomputed_batch_pairs=precomputed_batch_pairs,
            )
            if w_idf <= 0.0:
                return tot_post, info
            tot_out = tot_post.copy()
            order_m = np.argsort(mol_arr, kind="mergesort")
            bounds = np.searchsorted(mol_arr[order_m], np.arange(n_mol + 1))
            for mi in range(n_mol):
                rows = order_m[bounds[mi]:bounds[mi + 1]]
                if len(rows) < 2:
                    continue
                mid_tag = str(mol_ids[mi])
                ds_s, mid_s = mid_tag.split(":", 1)
                st = cur_stratum.get(mid_tag, "")
                mm = (pot_tw_lut if st == "Class1_twins" else pot_nr_lut).get((ds_s, mid_s))
                pm = prior_lut.get((ds_s, mid_s))
                if not mm or not pm:
                    continue
                rk = keys[rows]
                sl_local = [j for j, kk in enumerate(rk) if str(kk) in pm]
                if len(sl_local) < 2:
                    continue
                sl_rows = rows[np.asarray(sl_local, dtype=np.int64)]
                pot_s = np.zeros(len(sl_rows), dtype=np.float64)
                cov_s = np.zeros(len(sl_rows), dtype=bool)
                pr_s = np.zeros(len(sl_rows), dtype=np.float64)
                for j, r in enumerate(sl_rows):
                    ks = str(keys[r])
                    pr_s[j] = pm[ks]
                    pv = mm.get(ks)
                    if pv is not None:
                        pot_s[j] = pv
                        cov_s[j] = True
                if not cov_s.any():
                    continue
                tb_sl = tot_post[sl_rows]
                sp_base = np.nan_to_num(tb_sl, nan=0.0) - pr_s
                sp_new, _ = PS.blend(sp_base, np.where(cov_s, pot_s, 0.0), np.zeros(len(sl_rows), dtype=np.int64), w_idf, mode="raw", covered=cov_s)
                tc_sl = tb_sl + (sp_new - sp_base)
                proj, _ = IMA.apply_keep1_projection(tb_sl, tc_sl, frank[sl_rows], row_order=sl_rows)
                tot_out[sl_rows] = proj
            return tot_out, info

        # 1. Run official BAC.evaluate_profile_across_boards to get ground-truth reference MRR vector
        bctx._prob_cache.clear()
        BAC._prepare_molecule_stage1_stage2 = _prep_arm
        BDN.apply_batch_delta_network = _bdn_arm
        try:
            ref_res = BAC.evaluate_profile_across_boards(
                bctx, boards, replace(spec_now13, name=arm_name), precomputed_bdn_pairs=bdn_pairs
            )
        finally:
            BAC._prepare_molecule_stage1_stage2 = orig_prep
            BDN.apply_batch_delta_network = orig_bdn

        # 2. Capture exact post-BDN / post-KEEP1 / post-Reach Top-25 rows + metadata across all 20 boards
        spec_v1 = bctx.get_specialist(spec_now13.deep_reach_specialist_dir)
        spec_sh = bctx.get_specialist(spec_now13.deep_reach_shift_specialist_dir)
        policy = spec_now13.build_admission_policy()
        captured_rows: list[dict[str, Any]] = []
        cap_mrr: list[float] = []

        for b_idx, bdf in enumerate(boards):
            n_mol_b = len(bdf)
            mol_pairs = [(str(d), str(m)) for d, m in zip(bdf["dataset"], bdf["molecule_id"])]
            strata_arr = bdf["stratum"].astype(str).tolist()
            dfs, excls, lib_list, cut_list = [], [], [], []
            for (ds, mid), stratum in zip(mol_pairs, strata_arr):
                df_m, excl = _prep_arm(bctx, ds, mid, stratum, spec_now13)
                dfs.append(df_m)
                excls.append(excl)
                is_twins = stratum == "Class1_twins"
                is_light = bctx.mol_info[(ds, mid)]["is_light_le348"]
                lib_m, cut_m = BAC._library_scores_and_cutoff(df_m, spec_now13, is_twins=is_twins, is_light_le348=is_light)
                lib_list.append(lib_m)
                cut_list.append(cut_m)

            lens = [len(d) for d in dfs]
            offsets = np.cumsum([0] + lens)
            mol_arr = np.repeat(np.arange(n_mol_b, dtype=np.int64), lens)
            tot_arr = np.concatenate([d["tot_base"].to_numpy(dtype=np.float64) for d in dfs if len(d)])
            frank_arr = np.concatenate([d["formula_rank"].to_numpy(dtype=np.int32) for d in dfs if len(d)])
            keys_arr = np.concatenate([d["key"].to_numpy(dtype=object) for d in dfs if len(d)])
            smiles_arr = np.concatenate([d["smiles"].to_numpy(dtype=object) for d in dfs if len(d)])
            fkeys_arr = np.concatenate([d["formula_key"].to_numpy(dtype=np.uint64) for d in dfs if len(d)])
            lib_arr = np.concatenate([x for x in lib_list if len(x)])
            cut_arr = np.concatenate([x for x in cut_list if len(x)])

            board_id = int(bdf["board_id"].iat[0]) if "board_id" in bdf.columns else b_idx
            tot_arr, _ = _bdn_arm(
                mol_arr=mol_arr, n_mol=n_mol_b, mol_ids=[f"{d}:{m}" for d, m in mol_pairs],
                tot=tot_arr, frank=frank_arr, keys=keys_arr, smiles=smiles_arr,
                formula_key=fkeys_arr, spectra=[bctx.spectra_by_mol.get(mp, []) for mp in mol_pairs],
                lib_sim=lib_arr, lib_cut=cut_arr, batch_ids=None,
                config=BDN.RECOMMENDED_CONFIG, precomputed_batch_pairs={"__all__": bdn_pairs[f"board_{board_id}"]},
            )

            for i, ((ds, mid), stratum) in enumerate(zip(mol_pairs, strata_arr)):
                st, en = int(offsets[i]), int(offsets[i + 1])
                df_m = dfs[i]
                info = bctx.mol_info[(ds, mid)]
                tkeys = sorted(info["truth_keys"])
                tkeys_set = set(tkeys)
                cid = str(info.get("cluster_id", f"{ds}:{mid}"))

                if arm_name == "base_0501":
                    obs_meta.append({
                        "board_id": board_id,
                        "pos": i,
                        "dataset": ds,
                        "molecule_id": mid,
                        "mol_key": f"{ds}:{mid}",
                        "stratum": stratum,
                        "fold": fold_map[(ds, mid)],
                        "cluster_id": cid,
                        "truth_keys": tkeys,
                    })

                if en <= st:
                    captured_rows.append({
                        "top25_keys": [],
                        "shortlist_keys": [],
                        "lib_max": 0.0,
                        "is_promoted": False,
                        "top1_sp": float("nan"),
                        "top2_sp": float("nan"),
                        "top1_cv2": float("nan"),
                        "top2_cv2": float("nan"),
                        "base_mrr": 0.0,
                    })
                    cap_mrr.append(0.0)
                    continue

                tot_m = tot_arr[st:en]
                frank_m = frank_arr[st:en]
                lib_m = lib_arr[st:en]
                cut_m = cut_arr[st:en]
                lib_max = float(np.nanmax(lib_m)) if np.isfinite(lib_m).any() else 0.0
                mol0 = np.zeros(en - st, dtype=np.int64)
                perm, prom = rank_score.order(mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
                is_promoted = bool(prom.any())
                top_perm = perm[:BAC.CUT]

                sp_f_m = df_m["sp_plus_f"].to_numpy(dtype=np.float64)
                f_m = df_m["formula"].to_numpy(dtype=np.float64)
                fk_m = df_m["formula_key"].to_numpy(dtype=np.uint64)
                prior_m = df_m["prior"].to_numpy(dtype=np.float64)
                known_rows = []
                fk_to_f = {}
                for rnk, idx in enumerate(top_perm, start=1):
                    ii = int(idx)
                    fki = int(fk_m[ii])
                    if fki not in fk_to_f:
                        fk_to_f[fki] = (float(f_m[ii]), int(frank_m[ii]))
                    known_rows.append({
                        "molecule_id": mid, "key": str(df_m["key"].iat[ii]), "rank": rnk,
                        "score": float(tot_m[ii]), "sp_plus_f": float(sp_f_m[ii]),
                        "prior": float(prior_m[ii]), "formula_key": fki,
                        "formula_rank": int(frank_m[ii]), "promoted": bool(prom[ii]),
                        "is_generated": False, "source": "index",
                    })
                default_f = fk_to_f[int(fk_m[int(top_perm[0])])] if len(top_perm) else (0.0, 1)
                k_sp_vals = [float(r["sp_plus_f"]) for r in known_rows if math.isfinite(float(r["sp_plus_f"]))]
                k_f2_vals = [float(df_m["flare_v2"].iat[int(idx)]) for idx in top_perm if math.isfinite(float(df_m["flare_v2"].iat[int(idx)]))]
                k_g2_vals = [float(df_m["glacier_v2"].iat[int(idx)]) for idx in top_perm if math.isfinite(float(df_m["glacier_v2"].iat[int(idx)]))]
                known_ctx = {
                    "max_known_sp": max(k_sp_vals) if k_sp_vals else 0.0,
                    "top1_known_sp": float(known_rows[0]["sp_plus_f"]) if known_rows else 0.0,
                    "max_known_flare_v2": max(k_f2_vals) if k_f2_vals else 0.0,
                    "max_known_glacier_v2": max(k_g2_vals) if k_g2_vals else 0.0,
                    **LIR.known_rank_context(k_sp_vals),
                }
                mode_tag = "twins" if stratum == "Class1_twins" else "noref"
                is_c3 = stratum in BAC.CLASS3_STRATA
                cond_tag = "B" if is_c3 else "A"
                excl = excls[i]
                parent_excl = set(excl) | bctx.e180_keys
                del_ranks: set[int] = set()
                surv_smis: list[str] = []
                if stratum == "Class3B_cluster":
                    orig_df = bctx.mol_cands[(ds, mid)]
                    orig_b = orig_df[~orig_df["key"].astype(str).isin(tkeys_set)]
                    if not orig_b.empty:
                        o_idx = np.argsort(-np.nan_to_num(orig_b["tot_base"].to_numpy(dtype=np.float64), nan=-1e9), kind="mergesort")
                        o_keys = orig_b["key"].astype(str).to_numpy()[o_idx]
                        for rnk_1, ok in enumerate(o_keys[:15], start=1):
                            if ok in excl:
                                del_ranks.add(rnk_1)
                    surv_smis = [str(df_m["smiles"].iat[int(idx)]) for idx in top_perm[:10]]
                raw_novs = bctx.reach_novels.get((ds, f"{mode_tag}_{cond_tag}", mid), ())
                if raw_novs:
                    if stratum == "Class3B_cluster":
                        filt_novs = BAD.filter_generated_by_parent_exclusion(
                            raw_novs, parent_excl, strict_tier3b=True, deleted_seed_ranks=del_ranks,
                            surviving_top_seed_smiles=surv_smis, fp_cache=bctx._fp_cache,
                        )
                    else:
                        filt_novs = BAD.filter_generated_by_parent_exclusion(raw_novs, parent_excl)
                else:
                    filt_novs = []
                novels = []
                for g in filt_novs:
                    f_val, f_rnk = fk_to_f.get(int(g.get("formula_key", 0)), default_f)
                    gc = dict(g)
                    gc["formula"] = f_val
                    gc["formula_rank"] = f_rnk
                    gc["sp_plus_f"] = float(g["sp_neural"]) + f_val
                    novels.append(gc)
                if novels:
                    X1 = LIR.extract_pool_features(novels, known_ctx, schema=spec_v1.feature_schema)
                    pr = spec_v1.predict_proba(X1)
                    if spec_sh is not None:
                        Xsh = LIR.extract_pool_features(novels, known_ctx, schema=spec_sh.feature_schema)
                        w_sh = float(spec_now13.deep_reach_shift_blend_weight)
                        pr = (1.0 - w_sh) * pr + w_sh * spec_sh.predict_proba(Xsh)
                    merged = LIR.admit_specialist_candidates(known_rows, novels, pr, policy, top_k=BAC.CUT)
                else:
                    merged = list(known_rows)

                final_keys = [str(r["key"]) for r in merged]
                mv = mrr_at_k(final_keys, tkeys_set, k=BAC.CUT)
                cap_mrr.append(mv)
                sl_keys = sorted(set(df_m.loc[df_m["in_shortlist"].to_numpy(dtype=bool), "key"].astype(str).tolist()))

                cv2_m = lut_cv2_fiora.get((ds, mid), {})
                t1_k = final_keys[0] if len(final_keys) >= 1 else ""
                t2_k = final_keys[1] if len(final_keys) >= 2 else ""
                t1_sp = float(merged[0]["sp_plus_f"]) if len(merged) >= 1 and math.isfinite(float(merged[0].get("sp_plus_f", float("nan")))) else float("nan")
                t2_sp = float(merged[1]["sp_plus_f"]) if len(merged) >= 2 and math.isfinite(float(merged[1].get("sp_plus_f", float("nan")))) else float("nan")
                t1_cv2 = float(cv2_m[t1_k]) if t1_k in cv2_m and math.isfinite(cv2_m[t1_k]) else float("nan")
                t2_cv2 = float(cv2_m[t2_k]) if t2_k in cv2_m and math.isfinite(cv2_m[t2_k]) else float("nan")

                captured_rows.append({
                    "top25_keys": final_keys,
                    "shortlist_keys": sl_keys,
                    "lib_max": round(lib_max, 6),
                    "is_promoted": is_promoted,
                    "top1_sp": None if not math.isfinite(t1_sp) else round(t1_sp, 6),
                    "top2_sp": None if not math.isfinite(t2_sp) else round(t2_sp, 6),
                    "top1_cv2": None if not math.isfinite(t1_cv2) else round(t1_cv2, 6),
                    "top2_cv2": None if not math.isfinite(t2_cv2) else round(t2_cv2, 6),
                    "base_mrr": round(mv, 8),
                })

        cap_arr = np.asarray(cap_mrr, dtype=np.float64)
        ref_arr = np.asarray(ref_res["_mrr_flat"], dtype=np.float64)
        max_diff = float(np.max(np.abs(cap_arr - ref_arr)))
        assert max_diff == 0.0, f"PARITY FAILURE for {arm_name}: max |captured - BAC| = {max_diff}"
        arms_captured[arm_name] = captured_rows
        log(f"  Captured {arm_name} ({len(captured_rows)} obs, max_diff vs BAC = {max_diff:.1e}) in {time.time() - t_a:.1f}s")

    return obs_meta, arms_captured


def capture_boardsim_baselines(
    *,
    cache_path: Path | None = None,
    rebuild: bool = False,
    log=print,
) -> dict[str, Any]:
    """Capture exact post-BDN / post-KEEP1 / post-Reach Top-25 candidate lists,
    `lib_max`, `db_shortlist_keys`, and neural scores across all 20 canonical
    `boardsim_ac dev_2_3` boards (`8,000` observations) for BOTH:
      - `base_0501` (`w18_0500_lse_fiora_v2`, 0.501 shipped champion)
      - `base_w18e` (`postBDN_k1_idf_w0.35`, 0.501 + KEEP1 IDF)

    Verifies exact 0.000000000 parity against `BAC.evaluate_profile_across_boards`.
    """
    t0 = time.time()
    cpath = cache_path or (WORK_DIR / "boardsim_baselines_cache.json")
    if cpath.is_file() and not rebuild:
        data = json.loads(cpath.read_text(encoding="utf-8"))
        if data.get("schema_version") == "w19a_boardsim_baselines_cache/v1":
            log(f"Loaded cached boardsim baselines from {cpath.name} ({len(data['obs'])} obs)")
            return data

    m7_data = json.loads(M7_PROBES_JSON.read_text(encoding="utf-8"))
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_bs = BAD.filter_manifest_by_split(read_board_manifest(), split="dev_2_3", sealed_confirm_locked=False)
    BAD.assert_no_casmi(manifest_bs["dataset"].astype(str).unique().tolist())
    boards = BAC.sample_virtual_boards(manifest_bs, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    bctx = BAC.BoardSimContext(
        manifest_bs, cube_dir=INPUTS / "dev04_cube", cache_dir=BAC.DEFAULT_CACHE_DIR,
        load_reach=True, load_bdn=True, log=lambda *_: None,
    )
    log("Building exact 0.501 (`lse_fiora_v2`) and w18e (`postBDN_k1_idf_w0.35`) spectral LUTs...")
    luts = _build_luts_0501_and_w18e()
    obs_meta, arms_captured = _capture_boards_for_arms(bctx, boards, manifest_bs, luts, log=log)

    payload = {
        "schema_version": "w19a_boardsim_baselines_cache/v1",
        "split": "dev_2_3",
        "n_boards": 20,
        "board_size": 400,
        "n_obs": len(obs_meta),
        "m7_weights": m7_data["weights"],
        "obs": obs_meta,
        "arms": arms_captured,
        "seconds": round(time.time() - t0, 2),
    }
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    log(f"Saved {cpath.name} ({cpath.stat().st_size / (1024 * 1024):.2f} MB) in {payload['seconds']}s")
    return payload


def capture_np_class3_baselines(
    *,
    cache_path: Path | None = None,
    rebuild: bool = False,
    log=print,
) -> dict[str, Any]:
    """Capture exact shipped `base_0501` and `base_w18e` (real competing DB shortlist + real
    `noref` `lib_max` + real `BDN` + real `KEEP1` + real `deep_reach` filtered by exact
    `tier3a` / `tier3b` parent exclusions!) on ALL 637 real natural-product molecules in
    `dev_2_3` (`enveda_natural_products` n=105, `timsbench_plant_standards` n=13,
    `gnps_timstof_coconut` n=519) under BOTH `Class3A_1hop` and `Class3B_cluster`.

    Verifies exact 0.0e+00 parity vs `BAC.evaluate_profile_across_boards` and asserts
    0 synthetic empty DB lists.
    """
    t0 = time.time()
    cpath = cache_path or (WORK_DIR / "np_class3_baselines_cache.json")
    if cpath.is_file() and not rebuild:
        data = json.loads(cpath.read_text(encoding="utf-8"))
        if data.get("schema_version") == "w19a_np_class3_baselines_cache/v1":
            log(f"Loaded cached NP Class 3 baselines from {cpath.name} ({len(data['obs'])} obs)")
            return data

    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_bs = BAD.filter_manifest_by_split(read_board_manifest(), split="dev_2_3", sealed_confirm_locked=False)
    BAD.assert_no_casmi(manifest_bs["dataset"].astype(str).unique().tolist())

    queries_df = pd.read_parquet(WORK_DIR / "queries_dev23.parquet")
    np_src_set = {"enveda_0_4", "timsbench", "gnps_timstof_coconut"}
    np_q = queries_df[queries_df["stratum_source"].astype(str).isin(np_src_set)].sort_values(
        ["dataset", "molecule_id"], kind="mergesort"
    ).reset_index(drop=True)
    assert len(np_q) == 637, f"Expected 637 real NP queries, got {len(np_q)}"

    def _canon_coh(ds: str, src: str) -> str:
        if ds == "enveda_natural_products" or src == "enveda_0_4":
            return "enveda_natural_products"
        if ds == "timsbench_plant_standards" or src == "timsbench":
            return "timsbench_plant_standards"
        return "gnps_timstof_coconut"

    coh_map = {
        (str(r.dataset), str(r.molecule_id)): _canon_coh(str(r.dataset), str(r.stratum_source))
        for r in np_q.itertuples(index=False)
    }

    # Build 4 balanced ~319-mol boards (2 for Class3A_1hop, 2 for Class3B_cluster) matching canonical BDN batch size
    rng = np.random.default_rng(BAC.BASE_SEED + 1901)
    perm = rng.permutation(len(np_q))
    half = (len(np_q) + 1) // 2
    halves = [np_q.iloc[perm[:half]], np_q.iloc[perm[half:]]]
    boards: list[pd.DataFrame] = []
    bid = 0
    for st in ("Class3A_1hop", "Class3B_cluster"):
        for h_df in halves:
            boards.append(pd.DataFrame({
                "board_id": bid,
                "dataset": h_df["dataset"].astype(str).to_numpy(),
                "molecule_id": h_df["molecule_id"].astype(str).to_numpy(),
                "stratum": st,
            }))
            bid += 1

    bctx = BAC.BoardSimContext(
        manifest_bs, cube_dir=INPUTS / "dev04_cube", cache_dir=BAC.DEFAULT_CACHE_DIR,
        load_reach=True, load_bdn=True, log=lambda *_: None,
    )
    log("Building exact 0.501 & w18e spectral LUTs for 637-NP Class 3A/3B capture...")
    luts = _build_luts_0501_and_w18e()
    obs_meta, arms_captured = _capture_boards_for_arms(bctx, boards, manifest_bs, luts, log=log)

    # Annotate canonical cohort & assert 0 empty DB lists + real non-zero lib_max
    for om in obs_meta:
        om["cohort"] = coh_map[(str(om["dataset"]), str(om["molecule_id"]))]

    for arm_name, rows in arms_captured.items():
        n_empty = sum(1 for r in rows if len(r["top25_keys"]) == 0)
        n_pos_lib = sum(1 for r in rows if float(r["lib_max"]) > 0.0)
        assert n_empty == 0, f"{arm_name} has {n_empty} empty NP Class 3 DB lists!"
        assert n_pos_lib > 0, f"{arm_name} has 0 positive lib_max values on NP Class 3!"
        log(f"  [NP Class 3 {arm_name}] verified 0/{len(rows)} empty DB lists, {n_pos_lib}/{len(rows)} real lib_max > 0")

    payload = {
        "schema_version": "w19a_np_class3_baselines_cache/v1",
        "split": "dev_2_3",
        "n_np_molecules": int(len(np_q)),
        "n_obs": len(obs_meta),
        "obs": obs_meta,
        "arms": arms_captured,
        "seconds": round(time.time() - t0, 2),
    }
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    log(f"Saved {cpath.name} ({cpath.stat().st_size / (1024 * 1024):.2f} MB) in {payload['seconds']}s")
    return payload


def _make_bac_result_dict(
    mrr_arr: np.ndarray,
    obs: Sequence[Mapping[str, Any]],
    *,
    profile: str = "eval",
) -> dict[str, Any]:
    strata = np.asarray([o["stratum"] for o in obs], dtype=object)
    per_st = {
        st: float(np.mean(mrr_arr[strata == st])) if (strata == st).any() else 0.0
        for st in BAC.STRATA
    }
    return {
        "profile": profile,
        "per_stratum": per_st,
        "false_promo_reach_kills": 0,
        "tier1_harms_2b": 0,
        "_mrr_flat": np.asarray(mrr_arr, dtype=np.float64),
        "_strata_flat": strata,
        "_mols_flat": [o["mol_key"] for o in obs],
        "_clusters_flat": [o["cluster_id"] for o in obs],
    }


def summarize_coupled_vs_baseline(
    cand_mrr: np.ndarray,
    base_mrr: np.ndarray,
    cand_r1: np.ndarray,
    base_r1: np.ndarray,
    obs: Sequence[Mapping[str, Any]],
    m7_weights: Mapping[str, float],
    *,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Compute full coupled `m7_probes`, `default`, per-stratum, per-dataset (`Enveda`,
    `TIMS Bench`, `GNPS`), and `H_top1` paired comparisons with cluster-paired 95% CIs."""
    res_c = _make_bac_result_dict(cand_mrr, obs, profile="candidate")
    res_b = _make_bac_result_dict(base_mrr, obs, profile="baseline")
    weight_presets = {**BAC.BOARD_WEIGHT_PRESETS, "m7_probes": dict(m7_weights)}
    cmp = BAC.compare_profiles(res_c, res_b, n_boot=n_boot, seed=BAC.BASE_SEED)
    m7c = BAC.compute_expected_board_mrr(res_c, res_b, weight_presets=weight_presets, n_boot=n_boot, seed=BAC.BASE_SEED)

    # H_top1: fraction of observations losing Rank-1 hit vs baseline
    h_mask = base_r1 & (~cand_r1)
    strata = np.asarray([o["stratum"] for o in obs], dtype=object)
    ds_arr = np.asarray([o["dataset"] for o in obs], dtype=object)
    cl_arr = [o["cluster_id"] for o in obs]

    h_top1_by_st = {
        st: round(float(h_mask[strata == st].mean()), 6) if (strata == st).any() else 0.0
        for st in BAC.STRATA
    }
    by_dataset: dict[str, Any] = {}
    for ds in ("enveda_natural_products", "timsbench_plant_standards", "gnps_timstof_stress"):
        md = ds_arr == ds
        if not md.any():
            continue
        ds_cl = [cl_arr[i] for i in np.flatnonzero(md)]
        ov_ds = BAC.molecule_cluster_paired_bootstrap(cand_mrr[md], base_mrr[md], ds_cl, n_boot=n_boot, seed=BAC.BASE_SEED)
        # Also m7-weighted dataset score across strata present in this dataset
        st_sub = {}
        w_sum = 0.0
        m7_c_ds = 0.0
        m7_b_ds = 0.0
        for st in BAC.STRATA:
            ms = md & (strata == st)
            if not ms.any():
                continue
            sc_c = float(cand_mrr[ms].mean())
            sc_b = float(base_mrr[ms].mean())
            st_sub[st] = {
                "n_obs": int(ms.sum()),
                "mean_cand": round(sc_c, 6),
                "mean_base": round(sc_b, 6),
                "delta": round(sc_c - sc_b, 6),
            }
            w = float(m7_weights.get(st, 0.0))
            m7_c_ds += w * sc_c
            m7_b_ds += w * sc_b
            w_sum += w
        by_dataset[ds] = {
            "overall_board_obs": ov_ds,
            "m7_weighted_cand": round(m7_c_ds / max(w_sum, 1e-12), 6),
            "m7_weighted_base": round(m7_b_ds / max(w_sum, 1e-12), 6),
            "m7_weighted_delta": round((m7_c_ds - m7_b_ds) / max(w_sum, 1e-12), 6),
            "by_stratum": st_sub,
        }

    return {
        "m7_probes": m7c["presets"]["m7_probes"],
        "default": m7c["presets"]["default"],
        "by_stratum": cmp["by_stratum"],
        "by_dataset": by_dataset,
        "H_top1_overall": round(float(h_mask.mean()), 6),
        "H_top1_count": int(h_mask.sum()),
        "H_top1_by_stratum": h_top1_by_st,
    }


# ---------------------------------------------------------------------------
# Exact DB-Anchored Common-Channel Neural Alignment (`comb_v2_fiora_db_aligned`)
# ---------------------------------------------------------------------------

def align_single_virtual_to_db_anchor(
    rk_parts: Sequence[float],
    g2_val: float,
    fiora_val: float,
    f1_val: float,
    f2_val: float,
    anchor: Mapping[str, Any],
    cv2_cfg: Mapping[str, Any],
    fiora_alpha: float = 0.14,
) -> float:
    """Map one virtual candidate's raw 0.501 channels onto the EXACT same `sp_cv2_fiora` scale as the
    molecule's DB shortlist.

    Exact identity property (verified in unit tests): if a virtual candidate has identical raw
    `(rk_A, rk_B, rk_sim67, rk_f30B, g2_hybrid, fiora_hybrid, flare_v1, flare_v2)` to a DB shortlist
    candidate, this returns `sp_cv2_fiora(db_cand)` to `< 1e-9`!
    """
    # 1. Map 4-checkpoint ranker cosines onto DB zscore_mean scale
    rk_arr = np.asarray(rk_parts, dtype=np.float64)
    if np.all(np.isfinite(rk_arr)):
        if anchor["rk_b_std"] > 1e-12 and anchor["rk_z_std"] > 1e-12:
            z_sum = 0.0
            n_act = 0
            for k in range(len(rk_arr)):
                ks = float(anchor["rk_k_stds"][k])
                if ks > 1e-12:
                    z_sum += (float(rk_arr[k]) - float(anchor["rk_k_means"][k])) / ks
                    n_act += 1
            if n_act > 0:
                z_avg = z_sum / n_act
                rk_mapped = float(anchor["rk_b_mean"]) + (z_avg - float(anchor["rk_z_mean"])) * (
                    float(anchor["rk_b_std"]) / float(anchor["rk_z_std"])
                )
            else:
                rk_mapped = float(np.mean(rk_arr))
        else:
            rk_mapped = float(np.mean(rk_arr))
    elif np.any(np.isfinite(rk_arr)):
        rk_mapped = float(np.nanmean(rk_arr))
    else:
        rk_mapped = float("nan")

    # 2. Map (GLACIER v2, FIORA v2) onto DB `blend_fiora_into_glacier_slot(..., alpha=0.14)` scale
    g_ok = math.isfinite(g2_val)
    f_ok = math.isfinite(fiora_val)
    if anchor["gf_mode"] == "blended":
        g_in = float(g2_val) if g_ok else float(anchor["g_min"])
        f_in = float(fiora_val) if f_ok else float(anchor["f_min"])
        zg = (g_in - float(anchor["g_mu"])) / float(anchor["g_sd"]) if anchor["g_sd"] > 1e-12 else 0.0
        zf = (f_in - float(anchor["f_mu"])) / float(anchor["f_sd"]) if anchor["f_sd"] > 1e-12 else 0.0
        comb = (1.0 - fiora_alpha) * zg + fiora_alpha * zf
        g2_fiora_mapped = float(anchor["g_mu_raw"]) + (comb - float(anchor["c_mu"])) * (
            float(anchor["g_sd_raw"]) / float(anchor["c_sd"])
        )
    elif anchor["gf_mode"] == "backfill":
        g2_fiora_mapped = float(fiora_val) if f_ok else float("nan")
    else:
        g2_fiora_mapped = float(g2_val) if g_ok else float("nan")

    # 3. Apply exact combiner_v2 channel scales, regime weights/renorm, and molecule shift offset
    channels = list(cv2_cfg["channels"])
    scales = cv2_cfg["channel_scales"]
    reg = str(anchor["regime"])
    rw = cv2_cfg["regime_weights"][reg]
    eff_renorm = float(anchor["eff_renorm"])
    val_map = {"ranker": rk_mapped, "glacier": g2_fiora_mapped, "flare_v1": float(f1_val), "flare_v2": float(f2_val)}

    raw_val = 0.0
    for ch in channels:
        if not anchor["mol_has"][ch]:
            continue
        v = val_map[ch]
        if not math.isfinite(v):
            v = float(anchor["ch_min"][ch])
        raw_val += (v / float(scales[ch])) * float(rw[ch]) * eff_renorm

    return float(raw_val + float(anchor["comb_shift"]))


def build_db_neural_anchors() -> dict[str, Any]:
    """Compute exact per-molecule DB shortlist `sp_cv2_fiora` LUT + exact DB anchor statistics
    for all `dev_2_3` molecules (~4s locally, 0 CU, 0 CASMI)."""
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

    sl_df = pd.read_parquet(UP16_PACK_DIR / "up16_shortlist.parquet")
    scans_df = pd.read_parquet(UP16_PACK_DIR / "up16_scans_meta.parquet").sort_values("scan_global_id").reset_index(drop=True)
    ps_e4 = pd.read_parquet(UP16_SCORED_DIR / "per_scan_ens4.parquet")
    ps_fl = pd.read_parquet(UP16_SCORED_DIR / "per_scan_flare.parquet")
    ps_g2 = pd.read_parquet(UP16_SCORED_DIR / "per_scan_glacier_v2.parquet")

    sl_by_mol = {int(mi): g["cand_row_idx"].to_numpy(np.int32) for mi, g in sl_df.sort_values(["mol_idx", "cand_row_idx"]).groupby("mol_idx", sort=True)}
    sc_by_mol = {int(mi): g["scan_global_id"].to_numpy(np.int32) for mi, g in scans_df.sort_values(["mol_idx", "scan_idx"]).groupby("mol_idx", sort=True)}
    mol_slices, cur = [], 0
    for mi in sorted(set(sl_by_mol) & set(sc_by_mol)):
        c_rows, sgids = sl_by_mol[mi], sc_by_mol[mi]
        mol_slices.append((mi, cur, len(c_rows), c_rows, sgids))
        cur += len(sgids) * len(c_rows)
    n_cands = len(sl_df)

    fiora_df = pq.read_table(FIORA_SCORES_PQ, columns=["dataset", "molecule_id", "key", "orig_row", "fiora_u16_hybrid"]).to_pandas()
    sl_fiora = sl_df[["dataset", "molecule_id", "key", "orig_row"]].merge(
        fiora_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left", validate="one_to_one"
    )
    fiora_hyb = sl_fiora["fiora_u16_hybrid"].to_numpy(np.float64)

    ch_ic = pq.read_table(INPUTS / "dev04_cube" / "channels" / "iceberg_backfill.parquet", filters=ds_filt).to_pandas()
    sl_full = sl_df.merge(ch_ic[[*KEY_COLS, "iceberg_hybrid"]], on=list(KEY_COLS), how="left", validate="one_to_one")
    s_mol = sl_full["mol_idx"].to_numpy(dtype=np.int64)
    ic_sl = sl_full["iceberg_hybrid"].to_numpy(dtype=np.float64)

    P = {
        "u": PoolPolicy("u", adduct_tier="uniform"),
        "l10": PoolPolicy("l10", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.10),
        "l15": PoolPolicy("l15", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.15),
    }
    rk_parts = [pool_per_scan_scores(ps_e4[k].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["l10"]) for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")]
    rk_v = rank_scorers.combine_checkpoint_cosines(rk_parts, s_mol, mode="zscore_mean")
    g2_v = pool_per_scan_scores(ps_g2["g2_hybrid"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["u"])
    f1_v = pool_per_scan_scores(ps_fl["flare_v1"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["l15"])
    f2_v = pool_per_scan_scores(ps_fl["flare_v2"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["l10"])

    cv2_cfg, _ = scv2.load_config(ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json")
    w_ship = rank_combiner.resolve(J.ENS4_WEIGHT_SET)
    b_w, c_w = float(w_ship["b"]), float(w_ship["c"])
    regimes = mols["regime"].astype(str).tolist()

    g2_fiora, _ = blend_fiora_into_glacier_slot(
        g2_v, fiora_hyb, s_mol, np.arange(n_cands, dtype=np.int64), n_mol, 0.14, fill_na_k=True
    )
    base_anchor = b_w * np.nan_to_num(rk_v, nan=0.0) + np.where(np.isfinite(g2_fiora), c_w * g2_fiora, 0.0)
    sp_cv2_fiora, _ = scv2.apply_combiner(
        cv2_cfg, s_mol, np.arange(n_cands, dtype=np.int64), n_mol,
        {"ranker": rk_v, "glacier": g2_fiora, "flare_v1": f1_v, "flare_v2": f2_v, "iceberg": ic_sl},
        base_anchor, regimes,
    )

    # Also compute iceberg-backfilled glacier slot as seen inside apply_combiner
    gl_eff = scv2.prepare_glacier_with_backfill(
        g2_fiora, ic_sl, backfill=bool(cv2_cfg["iceberg_backfill_into_glacier"]), backfill_scale=float(cv2_cfg["iceberg_backfill_scale"])
    )
    channels = list(cv2_cfg["channels"])
    scales = cv2_cfg["channel_scales"]
    corr = np.asarray(cv2_cfg["channel_corr"], dtype=np.float64)
    ch_arrays = {"ranker": rk_v, "glacier": gl_eff, "flare_v1": f1_v, "flare_v2": f2_v}

    stacked_rk = np.stack(rk_parts, axis=0)
    arith_rk = np.mean(stacked_rk, axis=0)

    order = np.argsort(s_mol, kind="mergesort")
    m_sorted = s_mol[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]

    anchors: dict[tuple[str, str], dict[str, Any]] = {}
    key_to_cv2: dict[tuple[str, str], dict[str, float]] = {}
    db_max_cv2: dict[tuple[str, str], float] = {}

    mol_ds = mols["dataset"].astype(str).tolist()
    mol_id = mols["molecule_id"].astype(str).tolist()
    keys_sl = sl_full["key"].astype(str).to_numpy()

    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if b <= a:
            continue
        rows = order[a:b]
        dm = (mol_ds[mi], mol_id[mi])

        # Key -> exact sp_cv2_fiora map (keep max if duplicate comp_key in shortlist)
        kmap: dict[str, float] = {}
        for r in rows:
            ks = str(keys_sl[r])
            sv = float(sp_cv2_fiora[r])
            if ks not in kmap or (math.isfinite(sv) and sv > kmap[ks]):
                kmap[ks] = sv
        key_to_cv2[dm] = kmap
        fin_sp = sp_cv2_fiora[rows][np.isfinite(sp_cv2_fiora[rows])]
        db_max_cv2[dm] = float(np.max(fin_sp)) if len(fin_sp) else float("nan")

        # 1. Ranker zscore_mean anchor stats (ddof=0 matching scorers.combine_checkpoint_cosines!)
        am = arith_rk[rows]
        fin_am = np.isfinite(am)
        if int(fin_am.sum()) >= 2:
            sub_r = rows[fin_am]
            b_mean = float(np.mean(am[fin_am]))
            b_std = float(np.std(am[fin_am]))
            k_means = [float(np.mean(stacked_rk[k, sub_r])) for k in range(4)]
            k_stds = [float(np.std(stacked_rk[k, sub_r])) for k in range(4)]
            z_sum = np.zeros(len(sub_r), dtype=np.float64)
            n_act = 0
            for k in range(4):
                if k_stds[k] > 1e-12:
                    z_sum += (stacked_rk[k, sub_r] - k_means[k]) / k_stds[k]
                    n_act += 1
            z_avg = z_sum / max(1, n_act)
            z_mean = float(np.mean(z_avg))
            z_std = float(np.std(z_avg))
        else:
            b_mean, b_std, k_means, k_stds, z_mean, z_std = 0.0, 0.0, [0.0] * 4, [0.0] * 4, 0.0, 0.0

        # 2. GLACIER + FIORA forward-slot anchor stats
        gv = g2_v[rows]
        fv = fiora_hyb[rows]
        g_fin = np.isfinite(gv)
        f_fin = np.isfinite(fv)
        if int(f_fin.sum()) >= 2 and float(np.nanstd(fv)) > 1e-12 and int(g_fin.sum()) >= 2 and float(np.nanstd(gv)) > 1e-12:
            g_min = float(np.nanmin(gv[g_fin]))
            f_min = float(np.nanmin(fv[f_fin]))
            g_fill = np.where(g_fin, gv, g_min)
            f_fill = np.where(f_fin, fv, f_min)
            g_mu, g_sd = float(np.mean(g_fill)), float(np.std(g_fill))
            f_mu, f_sd = float(np.mean(f_fill)), float(np.std(f_fill))
            zg = (g_fill - g_mu) / g_sd if g_sd > 1e-12 else np.zeros_like(g_fill)
            zf = (f_fill - f_mu) / f_sd if f_sd > 1e-12 else np.zeros_like(f_fill)
            comb = 0.86 * zg + 0.14 * zf
            c_mu, c_sd = float(np.mean(comb)), float(np.std(comb))
            gf_info = {
                "gf_mode": "blended" if c_sd > 1e-12 else "glacier_only",
                "g_min": g_min, "f_min": f_min,
                "g_mu": g_mu, "g_sd": g_sd,
                "f_mu": f_mu, "f_sd": f_sd,
                "g_mu_raw": float(np.nanmean(gv)), "g_sd_raw": float(np.nanstd(gv)),
                "c_mu": c_mu, "c_sd": c_sd,
            }
        elif int(f_fin.sum()) >= 2 and float(np.nanstd(fv)) > 1e-12 and int(g_fin.sum()) < 2:
            gf_info = {"gf_mode": "backfill"}
        else:
            gf_info = {"gf_mode": "glacier_only"}

        # 3. Combiner_v2 regime renorm + molecule shift
        reg = regimes[mi]
        rw = cv2_cfg["regime_weights"][reg]
        mol_has: dict[str, bool] = {}
        ch_min: dict[str, float] = {}
        w_full = np.array([float(rw[c]) for c in channels], dtype=np.float64)
        w_act = np.zeros(len(channels), dtype=np.float64)
        for ci, ch in enumerate(channels):
            vals_c = ch_arrays[ch][rows]
            ok_c = np.isfinite(vals_c)
            mol_has[ch] = bool(ok_c.any())
            ch_min[ch] = float(np.min(vals_c[ok_c])) if ok_c.any() else 0.0
            if mol_has[ch] and w_full[ci] > 0.0:
                w_act[ci] = w_full[ci]
        eff_renorm = float(cv2_cfg["regime_renorm"][reg])
        if (w_full > 0.0).any() and ((w_full > 0.0) & (w_act == 0.0)).any():
            v_f = float(w_full @ corr @ w_full)
            v_a = float(w_act @ corr @ w_act)
            if v_f > 1e-12 and v_a > 1e-12:
                eff_renorm *= min(max(math.sqrt(v_f / v_a), 0.5), 3.0)

        raw_m = np.zeros(len(rows), dtype=np.float64)
        for ci, ch in enumerate(channels):
            if not mol_has[ch]:
                continue
            vals_c = np.where(np.isfinite(ch_arrays[ch][rows]), ch_arrays[ch][rows], ch_min[ch])
            raw_m += (vals_c / float(scales[ch])) * float(rw[ch]) * eff_renorm
        comb_shift = float(np.mean(sp_cv2_fiora[rows]) - np.mean(raw_m))

        anchors[dm] = {
            "regime": reg,
            "rk_b_mean": b_mean, "rk_b_std": b_std,
            "rk_k_means": k_means, "rk_k_stds": k_stds,
            "rk_z_mean": z_mean, "rk_z_std": z_std,
            **gf_info,
            "mol_has": mol_has,
            "ch_min": ch_min,
            "eff_renorm": eff_renorm,
            "comb_shift": comb_shift,
        }

    return {
        "cv2_cfg": cv2_cfg,
        "anchors": anchors,
        "key_to_cv2": key_to_cv2,
        "db_max_cv2": db_max_cv2,
    }
