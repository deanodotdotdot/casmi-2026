#!/usr/bin/env python3
"""Formal Coupled `boardsim_ac dev_2_3` Evaluation (`20 x 400`, `470` congener clusters)
+ Strict 5-Fold Cluster-Disjoint Nested OOF + Class 1 Weight Sensitivity (`12.2%..32.8%`)
+ Exact Production `t1a_v2` Cross-Check + 5-Seed P3 Null Controls for Wave 22B (`w22b-lib-promotion-guard`).

Anchors on exact `0.501` (`w18_0500_lse_fiora_v2`, verified `<= 1e-12` parity against
`pipeline/results/w18e_keep1_idf/eval_keep1_idf_boardsim.json`).

Zero GPU compute (0.0 CU). Zero CASMI / sealed_1_3 / final_slice_t1 reads. Zero production edits.
Writes: `pipeline/results/w22b_lib_promotion_guard/eval_boardsim_oof.json`
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from diag_lib_promotions import compute_or_load_lib_aux
from lib_guard import GuardConfig, build_arm_catalog, order_molecule_guarded
from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import score as rank_score
from pipeline.paths import INPUTS
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest
from pipeline.results.w20b_keep1_rrf_massprior.data_loader import (
    M7_PROBES_JSON,
    W18E_REF_BS_JSON,
    load_dev04_bundle,
)

OUT_DIR = Path(__file__).resolve().parent
NULL_SEEDS = (20261221, 20261222, 20261223, 20261224, 20261225)
_BS_G: dict[str, Any] = {}


def make_c1_sensitivity_presets(m7_weights: Mapping[str, float]) -> dict[str, dict[str, float]]:
    """Build weight presets spanning m7_probes (12.2% C1), C1=15/20/25/30%, default (20%), and m6_sub1 (32.8%)."""
    presets: dict[str, dict[str, float]] = {
        "m7_probes": {st: float(m7_weights[st]) for st in BAC.STRATA},
        "default": dict(BAC.BOARD_WEIGHT_PRESETS["default"]),
        "m6_sub1_calibrated": dict(BAC.BOARD_WEIGHT_PRESETS["m6_sub1_calibrated"]),
    }
    non_c1_keys = [st for st in BAC.STRATA if st != "Class1_twins"]
    non_c1_sum = sum(float(m7_weights[st]) for st in non_c1_keys)
    for w_c1 in (0.15, 0.20, 0.25, 0.30):
        scale = (1.0 - w_c1) / non_c1_sum
        wmap = {"Class1_twins": float(w_c1)}
        for st in non_c1_keys:
            wmap[st] = float(m7_weights[st]) * scale
        # Exact sum-to-1 normalization
        rem = 1.0 - sum(wmap.values())
        wmap["Class2A_coconut"] += rem
        presets[f"c1_{int(round(w_c1 * 100))}pct"] = wmap
    return presets


def _assign_cluster_folds(clusters: Sequence[str], n_folds: int = 5) -> np.ndarray:
    fold_by_c: dict[str, int] = {}
    for cid in sorted(set(clusters)):
        h = hashlib.sha256(str(cid).encode("utf-8")).digest()
        fold_by_c[cid] = int.from_bytes(h[:4], "little") % int(n_folds)
    return np.array([fold_by_c[c] for c in clusters], dtype=np.int64)


def _weighted_delta(m_cand: np.ndarray, m_base: np.ndarray, strata: np.ndarray, weights: Mapping[str, float]) -> float:
    tot = 0.0
    for st, w in weights.items():
        msk = strata == st
        if msk.any():
            tot += float(w) * float(np.mean(m_cand[msk] - m_base[msk]))
    return tot


def _weighted_cluster_bootstrap_all_presets(
    m_cand: np.ndarray,
    m_base: np.ndarray,
    clusters: Sequence[str],
    strata: np.ndarray,
    presets: Mapping[str, Mapping[str, float]],
    *,
    n_boot: int = 2000,
    seed: int = BAC.BASE_SEED,
) -> dict[str, dict[str, Any]]:
    """Compute exact cluster-paired bootstrap matching `BAC.compute_expected_board_mrr` across all presets."""
    fake_c = {"_mrr_flat": m_cand, "_clusters_flat": list(clusters), "_mols_flat": list(clusters), "_strata_flat": strata}
    fake_b = {"_mrr_flat": m_base, "_clusters_flat": list(clusters), "_mols_flat": list(clusters), "_strata_flat": strata}
    return BAC.compute_expected_board_mrr(
        fake_c, fake_b, weight_presets=presets, n_boot=n_boot, seed=seed
    )["presets"]


def _run_boardsim_nested_oof(
    base_res: dict[str, Any],
    cand_results: Mapping[str, dict[str, Any]],
    cfg_names: list[str],
    *,
    presets: Mapping[str, Mapping[str, float]],
    c1_floor: float = -0.0020,
    c2a_floor: float = -0.0010,
) -> dict[str, Any]:
    """Strict 5-fold cluster-disjoint nested OOF on `boardsim_ac dev_2_3` maximizing `m7_probes` s.t. C1 >= c1_floor."""
    m_base = base_res["_mrr_flat"]
    strata = base_res["_strata_flat"]
    clusters = base_res["_clusters_flat"]
    folds = _assign_cluster_folds(clusters, n_folds=5)
    m7_w = presets["m7_probes"]

    m_oof = m_base.copy()
    chosen_by_fold: dict[str, str] = {}

    for f in range(5):
        tr = folds != f
        va = folds == f
        best_name = "__OFF__"
        best_gain = 0.0
        m_c1_tr = tr & (strata == "Class1_twins")
        m_c2a_tr = tr & (strata == "Class2A_coconut")
        for cname in cfg_names:
            m_c = cand_results[cname]["_mrr_flat"]
            if m_c1_tr.any() and float(np.mean(m_c[m_c1_tr] - m_base[m_c1_tr])) < c1_floor - 1e-12:
                continue
            if m_c2a_tr.any() and float(np.mean(m_c[m_c2a_tr] - m_base[m_c2a_tr])) < c2a_floor - 1e-12:
                continue
            g = _weighted_delta(m_c[tr], m_base[tr], strata[tr], m7_w)
            if g > best_gain + 1e-12:
                best_gain = g
                best_name = cname
        chosen_by_fold[str(f)] = best_name
        if best_name != "__OFF__":
            m_oof[va] = cand_results[best_name]["_mrr_flat"][va]

    preset_res = _weighted_cluster_bootstrap_all_presets(m_oof, m_base, clusters, strata, presets)
    by_st = {}
    for idx, st in enumerate(BAC.STRATA):
        m = strata == st
        sub_c = [clusters[i] for i in np.flatnonzero(m)]
        by_st[st] = BAC.molecule_cluster_paired_bootstrap(
            m_oof[m], m_base[m], sub_c, n_boot=2000, seed=BAC.BASE_SEED + 100 + idx
        )
    counts = Counter(chosen_by_fold.values())
    return {
        "chosen_by_fold": chosen_by_fold,
        "consensus": counts.most_common(1)[0][0],
        "consensus_count": int(counts.most_common(1)[0][1]),
        "presets": preset_res,
        "by_stratum": by_st,
    }


def build_boardsim_candidate_list() -> list[GuardConfig]:
    """Curated, principled candidate list covering Arms 1, 2, 3, 4A, 4B (~65 configs)."""
    all_by_name = {c.name: c for c in build_arm_catalog()}
    want = [
        "baseline_0501",
        # Arm 1 (pure library cutoffs / quality / ambiguity)
        "A1_cut0.80", "A1_cut0.82", "A1_cut0.85", "A1_cut0.88", "A1_cut0.90",
        "A1_lcut0.85", "A1_lcos60", "A1_lcos70", "A1_mm5", "A1_mm6",
        "A1_same_adduct_only", "A1_crossbump0.05", "A1_maxprom2", "A1_maxprom1",
        # Arm 2 (neural disagreement veto & Rank-2 hedge)
        "A2_hr2_dsc1.5_t90", "A2_hr2_dsc2.0_t90", "A2_hr2_dsc2.5_t90",
        "A2_hr2_dsc2.0_t95", "A2_hr2_dsc2.0_all", "A2_hr2_dsc2.5_all", "A2_hr2_dsc3.0_all",
        "A2_hr2_dsc1.0_sp0_all", "A2_hr2_dsc1.5_sp0_t90", "A2_hr2_dsc1.5_sp05_t90",
        "A2_hr2_dsc2.0_sp0_t90", "A2_hr2_dsc2.0_sp0_all", "A2_hr2_dsc2.5_sp0_all", "A2_hr2_dsc3.0_sp0_all",
        "A2_dem_dsc2.0_sp0_t90", "A2_dem_dsc2.5_sp0_all", "A2_dem_dsc3.0_sp0_all",
        "A2_hr2_zsc0.50_all", "A2_hr2_zsc0.50_sp0_all", "A2_hr2_zsc0.75_sp0_all", "A2_hr2_zsc1.00_sp0_all",
        "A2_hr2_dsp2.5_all", "A2_hr2_zsp1.25_all",
        "A2_hr2_rk2_t90", "A2_hr2_rk2_sp0_t90", "A2_hr2_rk3_t90",
        # Arm 3 (multi-candidate promoted band ordering)
        "A3_tb0.03", "A3_tb0.05", "A3_tb0.10",
        "A3_bl_score_a0.01", "A3_bl_score_a0.02", "A3_bl_z_score_a0.05", "A3_bl_z_score_a0.10", "A3_bl_z_sp_a0.10",
        # Arm 4A (hybrid: Arm 3 + Arm 2 + optional maxprom2)
        "A4A_bs01_mp2_hr2_dsc1.5_t90", "A4A_bs01_mp2_hr2_dsc1.5_sp0_t90",
        "A4A_bs01_mp2_hr2_dsc1.5_sp05_t90", "A4A_bs01_mp2_hr2_dsc1.5_sp0_t95",
        "A4A_bs01_mp2_hr2_dsc2.0_t90", "A4A_bs01_mp2_hr2_dsc2.0_sp0_t90",
        "A4A_bs01_mp2_hr2_dsc2.0_sp0_t95", "A4A_bs01_mp2_hr2_dsc2.0_sp0_all",
        "A4A_bs01_mp2_hr2_dsc2.5_sp0_t90", "A4A_bs01_mp2_hr2_dsc2.5_sp0_all",
        "A4A_bs01_mp2_hr2_zsc0.50_sp0_all", "A4A_bs01_mp2_hr2_zsc0.75_sp0_all",
        "A4A_bs01_hr2_dsc2.0_sp0_t90", "A4A_bz10_mp2_hr2_dsc2.0_sp0_t90",
        "A4A_bs01_mp2_dem_dsc2.0_sp0_t90", "A4A_bs01_mp2_dem_dsc2.5_sp0_all",
        # Arm 4B (unified finite log-odds bonus on promoted candidates only)
        "A4B_hr2_b2.0_s0_t95", "A4B_hr2_b2.5_s0_all", "A4B_hr2_b3.0_s0_all",
        "A4B_hr2_b2.0_s15_t95", "A4B_hr2_b2.0_s25_t95", "A4B_hr2_b2.0_s25_all",
        "A4B_dem_b2.0_s25_t95", "A4B_hr2_b2.0_s15_amb5_t95", "A4B_hr2_b2.5_s0_amb5_all",
    ]
    out: list[GuardConfig] = []
    seen = set()
    for w in want:
        if w in all_by_name and w not in seen:
            out.append(all_by_name[w])
            seen.add(w)
    return out


def _worker_eval_boardsim(task: dict[str, Any]) -> tuple[str, dict[str, Any], float]:
    """Evaluate one task (`GuardConfig` + `use_t1a_v2` + optional P3 null mode) across all 20 coupled boards."""
    t_a = time.monotonic()
    sh = _BS_G
    tag: str = task["tag"]
    cfg: GuardConfig = task["cfg"]
    use_t1a_v2: bool = bool(task.get("use_t1a_v2", False))
    null_kind: str | None = task.get("null_kind")  # None | "shuf_neural" | "shuf_r1" | "rand_veto"
    null_seed: int | None = task.get("null_seed")
    rand_veto_rate: float = float(task.get("rand_veto_rate", 0.0))

    bctx = sh["bctx"]
    boards = sh["boards"]
    spec_now13 = sh["spec_now13"]
    bdn_pairs = sh["bdn_pairs"]
    base_prep_cache = sh["base_prep_cache"]
    bdn_out_cache = sh["bdn_out_cache_v2"] if use_t1a_v2 else sh["bdn_out_cache_std"]
    board_meta_cache = sh["board_meta_cache"]
    aux_luts = sh["aux_luts"]
    orig_prep = sh["orig_prep"]
    orig_lib = sh["orig_lib"]
    orig_bdn = sh["orig_bdn"]
    orig_order = sh["orig_order"]

    rng_null = np.random.default_rng(int(null_seed)) if null_seed is not None else None
    board_idx_cur = [0]
    board_mol_meta: list[dict[str, Any]] = []
    order_cursor = [0]
    order_active = [False]
    # Track promotion / veto stats across the 20 boards
    stats = {st: {"n_base_prom": 0, "n_r1_not_prom": 0, "n_still_prom_any": 0} for st in BAC.STRATA}

    def wrapped_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
        return base_prep_cache[(str(ds), str(mid), str(stratum))]

    def wrapped_lib(cdf, sp_spec, *, is_twins, is_light_le348):
        if not use_t1a_v2:
            return orig_lib(cdf, sp_spec, is_twins=is_twins, is_light_le348=is_light_le348)
        n = len(cdf)
        if n == 0:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        col = "lib_twins_v2" if is_twins else "lib_noref_v2"
        lib = cdf[col].to_numpy(dtype=np.float64)
        base_cut = float(sp_spec.library_cutoff)
        if sp_spec.library_light_cutoff is not None and is_light_le348:
            base_cut = max(base_cut, float(sp_spec.library_light_cutoff))
        e180 = cdf["e180_mask"].to_numpy(dtype=bool)
        cut = np.where(e180, max(base_cut, float(sp_spec.e180_high_gate_cutoff)), base_cut)
        return lib, cut

    def wrapped_bdn(*, mol_arr, n_mol, mol_ids, tot, frank, keys, smiles, formula_key, spectra, lib_sim, lib_cut, batch_ids, config, precomputed_batch_pairs):
        order_active[0] = False
        bi = board_idx_cur[0]
        board_idx_cur[0] = bi + 1
        # Use exact cached post-BDN scores (identical input -> bit-exact output; verified 0.000e+00 parity!)
        tot_out = bdn_out_cache[bi]
        assert len(tot_out) == len(tot), f"BDN cache length mismatch on board {bi}"
        board_mol_meta.clear()
        board_mol_meta.extend(board_meta_cache[bi])
        order_cursor[0] = 0
        order_active[0] = True
        return tot_out, {}

    def wrapped_order(mol, score, formula_rank, library=None, cutoff=rank_score.CUTOFF, shortlisted=None, first=None, library_tie_band=0.0):
        if not order_active[0]:
            return orig_order(mol, score, formula_rank, library=library, cutoff=cutoff, shortlisted=shortlisted, first=first, library_tie_band=library_tie_band)
        idx_q = order_cursor[0]
        order_cursor[0] = idx_q + 1
        meta = board_mol_meta[idx_q]
        assert len(score) == meta["n"], f"Desync in wrapped_order: {len(score)} vs {meta['n']}"
        st_name = meta["stratum"]

        # Track whether baseline promoted this molecule
        base_prom = (library is not None) and bool((np.isfinite(library) & (library >= cutoff)).any())
        if base_prom:
            stats[st_name]["n_base_prom"] += 1

        if cfg.arm == "baseline" and null_kind is None:
            perm, prom = orig_order(mol, score, formula_rank, library=library, cutoff=cutoff, shortlisted=shortlisted, first=first, library_tie_band=library_tie_band)
            if base_prom:
                if prom.any():
                    stats[st_name]["n_still_prom_any"] += 1
                if not (len(perm) > 0 and prom[perm[0]]):
                    stats[st_name]["n_r1_not_prom"] += 1
            return perm, prom

        if null_kind == "rand_veto":
            if base_prom and rng_null is not None and (rng_null.random() < rand_veto_rate):
                perm, prom = orig_order(mol, score, formula_rank, library=None, cutoff=cutoff)
            else:
                perm, prom = orig_order(mol, score, formula_rank, library=library, cutoff=cutoff)
            if base_prom:
                if prom.any():
                    stats[st_name]["n_still_prom_any"] += 1
                if not (len(perm) > 0 and prom[perm[0]]):
                    stats[st_name]["n_r1_not_prom"] += 1
            return perm, prom

        tot_m = np.asarray(score, dtype=np.float64)
        sp_pf = tot_m - np.nan_to_num(meta["prior"], nan=0.0)
        lib_use = meta["aux_cols"].get(cfg.aux_lib_col, library) if cfg.aux_lib_col is not None else library
        rng_use = rng_null if null_kind in ("shuf_neural", "shuf_r1") else None
        order_active[0] = False
        try:
            perm, prom = order_molecule_guarded(
                tot_m, formula_rank, lib_use, cutoff, cfg,
                sp_pf=sp_pf, in_sl=meta["in_sl"], is_light=meta["is_light"],
                lib_exact=meta["lib_exact"], rng_null=rng_use,
            )
        finally:
            order_active[0] = True
        if null_kind == "shuf_r1" and base_prom and len(perm) > 0 and not prom[perm[0]]:
            # True P3 shuffled-spectrum replacement: neural Rank 1 came from shuffled spectrum!
            sl_i = np.flatnonzero(meta["in_sl"])
            if len(sl_i) > 1 and rng_null is not None:
                tot_sh = tot_m.copy()
                tot_sh[sl_i] = tot_m[rng_null.permutation(sl_i)]
                perm, prom = orig_order(mol, tot_sh, formula_rank, library=None, cutoff=cutoff)

        if base_prom:
            if prom.any():
                stats[st_name]["n_still_prom_any"] += 1
            if not (len(perm) > 0 and prom[perm[0]]):
                stats[st_name]["n_r1_not_prom"] += 1
        return perm, prom

    # Keep inherited bctx._prob_cache warm (keyed by exact known_ctx; read-only CoW hit for unchanged mols!)
    BAC._prepare_molecule_stage1_stage2 = wrapped_prep
    BAC._library_scores_and_cutoff = wrapped_lib
    BDN.apply_batch_delta_network = wrapped_bdn
    rank_score.order = wrapped_order
    try:
        res = BAC.evaluate_profile_across_boards(
            bctx, boards, replace(spec_now13, name=tag), precomputed_bdn_pairs=bdn_pairs
        )
    finally:
        order_active[0] = False
        BAC._prepare_molecule_stage1_stage2 = orig_prep
        BAC._library_scores_and_cutoff = orig_lib
        BDN.apply_batch_delta_network = orig_bdn
        rank_score.order = orig_order
    res["promo_stats"] = stats
    return tag, res, time.monotonic() - t_a


def main() -> int:
    t0 = time.monotonic()
    B = load_dev04_bundle(verify_ref=True)
    lib_aux = compute_or_load_lib_aux(B)

    m7_data = json.loads(M7_PROBES_JSON.read_text())
    presets = make_c1_sensitivity_presets(m7_data["weights"])
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_bs = BAD.filter_manifest_by_split(read_board_manifest(), split="dev_2_3", sealed_confirm_locked=False)
    boards = BAC.sample_virtual_boards(manifest_bs, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    bctx = BAC.BoardSimContext(
        manifest_bs, cube_dir=INPUTS / "dev04_cube", cache_dir=BAC.DEFAULT_CACHE_DIR,
        load_reach=True, load_bdn=True, log=lambda *_: None,
    )

    # Build 0.501 FIORA sp lookup table + exact aux library lookup tables for primary pool molecules
    sl_full = B["sl_full"]
    sp_fiora = B["sp_fiora_base"]
    prim_pairs = set(bctx.mol_cands.keys())
    sl_prim_idx = np.flatnonzero([((str(d), str(m)) in prim_pairs) for d, m in zip(sl_full["dataset"], sl_full["molecule_id"])])
    sl_prim = sl_full.iloc[sl_prim_idx][["dataset", "molecule_id", "key"]].reset_index(drop=True)
    lut_fiora: dict[tuple[str, str], dict[str, float]] = {}
    for (ds, mid), grp in sl_prim.assign(v=sp_fiora[sl_prim_idx]).groupby(["dataset", "molecule_id"], sort=False):
        lut_fiora[(str(ds), str(mid))] = dict(zip(grp["key"].astype(str), grp["v"].to_numpy(np.float64)))

    base_keys_df = pd.read_parquet(
        INPUTS / "dev04_cube" / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key"],
    )
    want_mids = set(B["mols"]["molecule_id"].astype(str).tolist())
    base_keys_df = base_keys_df[base_keys_df["molecule_id"].astype(str).isin(want_mids)].reset_index(drop=True)
    aux_cols_needed = ("lib_v2", "lib_v2_exact", "lib_v2_lcos60", "lib_v2_lcos70", "lib_v2_mm5", "lib_v2_mm6")
    aux_luts: dict[str, dict[tuple[str, str, str], dict[str, float]]] = {c: {} for c in aux_cols_needed}
    for ds in DC.DEV_DATASETS:
        sub = base_keys_df[base_keys_df["dataset"].astype(str) == ds].reset_index(drop=True)
        ds_prim = {m for d_, m in prim_pairs if d_ == ds}
        mask_p = sub["molecule_id"].astype(str).isin(ds_prim).to_numpy(dtype=bool)
        sub_p = sub.loc[mask_p].reset_index(drop=True)
        for mode in ("noref", "twins"):
            for col in aux_cols_needed:
                arr_p = lib_aux[ds][mode][col][mask_p]
                tmp = sub_p.assign(v=arr_p)
                for mid, grp in tmp.groupby("molecule_id", sort=False):
                    aux_luts[col][(ds, str(mid), mode)] = dict(zip(grp["key"].astype(str), grp["v"].to_numpy(np.float64)))

    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    spec_now13 = replace(spec_0492, subformula_ranker_weight=0.0)
    bdn_pairs: dict = {}
    orig_prep = BAC._prepare_molecule_stage1_stage2
    orig_lib = BAC._library_scores_and_cutoff
    orig_bdn = BDN.apply_batch_delta_network
    orig_order = rank_score.order
    base_prep_cache: dict = {}

    def _warmup_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
        k = (str(ds), str(mid), str(stratum))
        hit = base_prep_cache.get(k)
        if hit is not None:
            return hit
        df0, excl = orig_prep(
            c_ctx, ds, mid, stratum, spec_now13,
            tau_cluster=kw.get("tau_cluster"),
            same_murcko_dmw_da=kw.get("same_murcko_dmw_da"),
        )
        mb = lut_fiora.get((str(ds), str(mid)))
        if not df0.empty and mb:
            sl_idx = np.flatnonzero(df0["in_shortlist"].to_numpy(dtype=bool))
            if len(sl_idx) > 0:
                ks_l = df0["key"].astype(str).to_numpy()[sl_idx]
                sp_b = df0["sp_all"].to_numpy(dtype=np.float64).copy()
                tot_b = df0["tot_base"].to_numpy(dtype=np.float64).copy()
                for j, kk in enumerate(ks_l):
                    if kk in mb:
                        v = mb[kk]
                        idx = sl_idx[j]
                        tot_b[idx] += v - sp_b[idx]
                        sp_b[idx] = v
                df0 = df0.copy()
                df0["sp_all"] = sp_b
                df0["tot_base"] = tot_b
                df0["sp_plus_f"] = sp_b + df0["formula"].to_numpy(dtype=np.float64)
        # Attach exact t1a_v2 library columns once for zero-overhead t1a_v2 cross-check
        if not df0.empty:
            ks_all = df0["key"].astype(str).tolist()
            for mm_name, col_out in (("noref", "lib_noref_v2"), ("twins", "lib_twins_v2")):
                lmap = aux_luts["lib_v2"].get((str(ds), str(mid), mm_name), {})
                df0[col_out] = np.array([lmap.get(kk, np.nan) for kk in ks_all], dtype=np.float64)
        base_prep_cache[k] = (df0, excl)
        return df0, excl

    # Pre-warm base_prep_cache, bdn_pairs, post-BDN arrays (std_t1a & exact_t1a_v2), board metadata,
    # AND bctx._prob_cache once in parent before fork (shared read-only CoW -> 20x faster workers!)
    bdn_out_cache_std: list[np.ndarray] = []
    bdn_out_cache_v2: list[np.ndarray] = []
    board_meta_cache: list[list[dict[str, Any]]] = []
    warm_stratum: dict[str, str] = {}

    def _warmup_prep_tracked(c_ctx, ds, mid, stratum, sp_spec, **kw):
        warm_stratum[f"{ds}:{mid}"] = str(stratum)
        return _warmup_prep(c_ctx, ds, mid, stratum, sp_spec, **kw)

    def _capture_bdn(target_list: list[np.ndarray], record_meta: bool):
        def _fn(*, mol_arr, n_mol, mol_ids, tot, frank, keys, smiles, formula_key, spectra, lib_sim, lib_cut, batch_ids, config, precomputed_batch_pairs):
            tot_out, info = orig_bdn(
                mol_arr=mol_arr, n_mol=n_mol, mol_ids=mol_ids, tot=tot, frank=frank, keys=keys,
                smiles=smiles, formula_key=formula_key, spectra=spectra, lib_sim=lib_sim, lib_cut=lib_cut,
                batch_ids=batch_ids, config=config, precomputed_batch_pairs=precomputed_batch_pairs,
            )
            target_list.append(tot_out.copy())
            if record_meta:
                counts_m = np.bincount(mol_arr, minlength=n_mol)
                offs = np.cumsum(np.r_[0, counts_m])
                bmeta = []
                for mi in range(n_mol):
                    st_i, en_i = int(offs[mi]), int(offs[mi + 1])
                    if en_i <= st_i:
                        continue
                    mtag = str(mol_ids[mi])
                    ds_s, mid_s = mtag.split(":", 1)
                    stratum = warm_stratum[mtag]
                    df_m, _ = base_prep_cache[(ds_s, mid_s, stratum)]
                    mode_k = "twins" if stratum == "Class1_twins" else "noref"
                    ks_m = df_m["key"].astype(str).tolist()
                    lib_ex_map = aux_luts["lib_v2_exact"].get((ds_s, mid_s, mode_k))
                    lib_ex = np.array([lib_ex_map.get(kk, np.nan) for kk in ks_m], dtype=np.float64) if lib_ex_map else None
                    aux_cols_m = {}
                    for acol in ("lib_v2_exact", "lib_v2_lcos60", "lib_v2_lcos70", "lib_v2_mm5", "lib_v2_mm6"):
                        amap = aux_luts[acol].get((ds_s, mid_s, mode_k))
                        if amap:
                            aux_cols_m[acol] = np.array([amap.get(kk, np.nan) for kk in ks_m], dtype=np.float64)
                    bmeta.append({
                        "n": len(df_m),
                        "stratum": stratum,
                        "prior": df_m["prior"].to_numpy(dtype=np.float64),
                        "in_sl": df_m["in_shortlist"].to_numpy(dtype=bool),
                        "is_light": bool(bctx.mol_info[(ds_s, mid_s)]["is_light_le348"]),
                        "lib_exact": lib_ex,
                        "aux_cols": aux_cols_m,
                    })
                board_meta_cache.append(bmeta)
            return tot_out, info
        return _fn

    def _lib_v2_warm(cdf, sp_spec, *, is_twins, is_light_le348):
        n = len(cdf)
        if n == 0:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        col = "lib_twins_v2" if is_twins else "lib_noref_v2"
        lib = cdf[col].to_numpy(dtype=np.float64)
        base_cut = float(sp_spec.library_cutoff)
        if sp_spec.library_light_cutoff is not None and is_light_le348:
            base_cut = max(base_cut, float(sp_spec.library_light_cutoff))
        e180 = cdf["e180_mask"].to_numpy(dtype=bool)
        cut = np.where(e180, max(base_cut, float(sp_spec.e180_high_gate_cutoff)), base_cut)
        return lib, cut

    BAC._prepare_molecule_stage1_stage2 = _warmup_prep_tracked
    BDN.apply_batch_delta_network = _capture_bdn(bdn_out_cache_std, record_meta=True)
    try:
        res_warm = BAC.evaluate_profile_across_boards(
            bctx, boards, replace(spec_now13, name="_warmup"), precomputed_bdn_pairs=bdn_pairs
        )
        # Also warm exact_t1a_v2 post-BDN arrays once (fast because bdn_pairs & _prob_cache are warm!)
        BAC._library_scores_and_cutoff = _lib_v2_warm
        BDN.apply_batch_delta_network = _capture_bdn(bdn_out_cache_v2, record_meta=False)
        _ = BAC.evaluate_profile_across_boards(
            bctx, boards, replace(spec_now13, name="_warmup_v2"), precomputed_bdn_pairs=bdn_pairs
        )
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prep
        BAC._library_scores_and_cutoff = orig_lib
        BDN.apply_batch_delta_network = orig_bdn

    ref_bs = json.loads(W18E_REF_BS_JSON.read_text())
    ref_m7 = float(ref_bs["vs_0500_lse_fiora_v2"]["m7_probes"]["mean_base"])
    warm_m7 = float(BAC.compute_expected_board_mrr_point(res_warm["per_stratum"], weight_presets=presets)["m7_probes"])
    warm_err = abs(warm_m7 - ref_m7)
    print(f"[{time.monotonic()-t0:.1f}s] Warmed cache ({len(base_prep_cache)} prep, {len(bdn_out_cache_std)} BDN std/v2, {len(bctx._prob_cache)} LIR probs) | Warmup parity err={warm_err:.3e}", flush=True)
    assert warm_err <= 1e-12, f"Warmup parity mismatch: {warm_err}"

    _BS_G.update({
        "bctx": bctx, "boards": boards, "spec_now13": spec_now13, "bdn_pairs": bdn_pairs,
        "base_prep_cache": base_prep_cache, "bdn_out_cache_std": bdn_out_cache_std,
        "bdn_out_cache_v2": bdn_out_cache_v2, "board_meta_cache": board_meta_cache,
        "aux_luts": aux_luts,
        "orig_prep": orig_prep, "orig_lib": orig_lib, "orig_bdn": orig_bdn, "orig_order": orig_order,
    })

    # --- Batch 1: Evaluate full curated catalog on canonical boardsim_ac (std_t1a) ---
    cand_cfgs = build_boardsim_candidate_list()
    cfg_by_name = {c.name: c for c in cand_cfgs}
    tasks_std = [{"tag": c.name, "cfg": c, "use_t1a_v2": False} for c in cand_cfgs]
    n_workers = min(22, max(1, (os.cpu_count() or 4) - 4))
    print(f"[{time.monotonic()-t0:.1f}s] Dispatching {len(tasks_std)} canonical boardsim_ac tasks across {n_workers} workers...", flush=True)

    res_std: dict[str, dict[str, Any]] = {}
    with mp.get_context("fork").Pool(processes=n_workers) as pool:
        for tag, res_a, sec_a in pool.imap_unordered(_worker_eval_boardsim, tasks_std):
            res_std[tag] = res_a
    print(f"[{time.monotonic()-t0:.1f}s] Completed {len(res_std)} canonical boardsim_ac runs!", flush=True)

    base_res = res_std["baseline_0501"]
    got_base_m7 = float(BAC.compute_expected_board_mrr_point(base_res["per_stratum"], weight_presets=presets)["m7_probes"])
    base_parity_err = abs(got_base_m7 - ref_m7)
    print(f"[boardsim] Baseline guard parity vs eval_keep1_idf_boardsim.json: max_abs_diff = {base_parity_err:.3e}", flush=True)
    assert base_parity_err <= 1e-12, f"Baseline guard parity failed: {base_parity_err}"

    # Group by arm family
    by_arm: dict[str, list[str]] = {}
    for c in cand_cfgs:
        if c.arm == "baseline":
            continue
        by_arm.setdefault(c.arm, []).append(c.name)
    by_arm["all_arms"] = [c.name for c in cand_cfgs if c.arm != "baseline"]

    # Strict 5-fold cluster-disjoint nested OOF per arm family (c1_floor = -0.002 and strict 0.000!)
    oof_c1_m002: dict[str, Any] = {}
    oof_c1_zero: dict[str, Any] = {}
    for arm_tag, names in by_arm.items():
        oof_c1_m002[arm_tag] = _run_boardsim_nested_oof(base_res, res_std, names, presets=presets, c1_floor=-0.0020)
        oof_c1_zero[arm_tag] = _run_boardsim_nested_oof(base_res, res_std, names, presets=presets, c1_floor=0.0000)

    print("\n=== BOARDSIM_AC DEV_2_3 STRICT 5-FOLD CLUSTER-DISJOINT NESTED OOF (C1 floor >= -0.002) ===")
    for arm_tag in ("arm1", "arm2", "arm3", "arm4a", "arm4b", "all_arms"):
        r = oof_c1_m002[arm_tag]
        p = r["presets"]
        st = r["by_stratum"]
        print(
            f"  {arm_tag:8s} ({r['consensus']:32s} {r['consensus_count']}/5) | "
            f"m7={p['m7_probes']['delta']:+.5f}[{p['m7_probes']['ci_lo']:+.5f},{p['m7_probes']['ci_hi']:+.5f}] (pos={str(p['m7_probes']['ci_positive']):5s}) | "
            f"C1_15={p['c1_15pct']['delta']:+.4f} C1_20={p['c1_20pct']['delta']:+.4f} C1_25={p['c1_25pct']['delta']:+.4f} C1_30={p['c1_30pct']['delta']:+.4f} m6s1={p['m6_sub1_calibrated']['delta']:+.4f} | "
            f"C1={st['Class1_twins']['delta']:+.4f} C2A={st['Class2A_coconut']['delta']:+.4f} C2B={st['Class2B_unannot']['delta']:+.4f} C3A={st['Class3A_1hop']['delta']:+.4f}"
        )

    print("\n=== BOARDSIM_AC DEV_2_3 STRICT 5-FOLD CLUSTER-DISJOINT NESTED OOF (Strict Zero-Harm C1 >= 0.000) ===")
    for arm_tag in ("arm1", "arm2", "arm3", "arm4a", "arm4b", "all_arms"):
        r = oof_c1_zero[arm_tag]
        p = r["presets"]
        st = r["by_stratum"]
        print(
            f"  {arm_tag:8s} ({r['consensus']:32s} {r['consensus_count']}/5) | "
            f"m7={p['m7_probes']['delta']:+.5f}[{p['m7_probes']['ci_lo']:+.5f},{p['m7_probes']['ci_hi']:+.5f}] (pos={str(p['m7_probes']['ci_positive']):5s}) | "
            f"C1_20={p['c1_20pct']['delta']:+.4f} C1_30={p['c1_30pct']['delta']:+.4f} m6s1={p['m6_sub1_calibrated']['delta']:+.4f} | "
            f"C1={st['Class1_twins']['delta']:+.4f} C2A={st['Class2A_coconut']['delta']:+.4f} C2B={st['Class2B_unannot']['delta']:+.4f} C3A={st['Class3A_1hop']['delta']:+.4f}"
        )

    # Full per-config summary table
    fixed_std: dict[str, Any] = {}
    ranked_rows = []
    for c in cand_cfgs:
        if c.arm == "baseline":
            continue
        ra = res_std[c.name]
        cmp = BAC.compare_profiles(ra, base_res, n_boot=2000, seed=BAC.BASE_SEED)
        pr = BAC.compute_expected_board_mrr(ra, base_res, weight_presets=presets, n_boot=2000, seed=BAC.BASE_SEED)["presets"]
        fixed_std[c.name] = {
            "arm": c.arm,
            "presets": pr,
            "by_stratum": cmp["by_stratum"],
            "false_promo_class3": ra["false_promo_class3"],
            "false_promo_reach_kills": ra["false_promo_reach_kills"],
            "delta_false_promo_reach_kills": cmp["delta_false_promo_reach_kills"],
            "promo_stats": ra["promo_stats"],
        }
        c1_d = float(cmp["by_stratum"]["Class1_twins"]["delta"])
        m7_d = float(pr["m7_probes"]["delta"])
        ranked_rows.append((c1_d >= -0.0020, m7_d, c.name, c.arm, pr, cmp["by_stratum"], ra["false_promo_reach_kills"]))

    ranked_rows.sort(key=lambda x: (x[0], x[1]), reverse=True)
    print("\n=== TOP 15 FIXED CONFIGS ON COUPLED BOARDSIM_AC DEV_2_3 (C1 >= -0.002 prioritized) ===")
    for ok, m7_d, cname, arm_t, pr, st, kills in ranked_rows[:15]:
        print(
            f"  {cname:34s} [{arm_t:5s}] ok={str(ok):5s} | "
            f"m7={m7_d:+.5f}[{pr['m7_probes']['ci_lo']:+.5f},{pr['m7_probes']['ci_hi']:+.5f}] | "
            f"C1_15={pr['c1_15pct']['delta']:+.4f} C1_20={pr['c1_20pct']['delta']:+.4f} C1_25={pr['c1_25pct']['delta']:+.4f} C1_30={pr['c1_30pct']['delta']:+.4f} m6s1={pr['m6_sub1_calibrated']['delta']:+.4f} | "
            f"C1={st['Class1_twins']['delta']:+.4f} C2A={st['Class2A_coconut']['delta']:+.4f} C2B={st['Class2B_unannot']['delta']:+.4f} C3A={st['Class3A_1hop']['delta']:+.4f} kills={kills}"
        )

    # --- Batch 2: Exact production t1a_v2 cross-check + 5-seed P3 null controls on coupled boardsim_ac ---
    top_for_v2: list[str] = ["baseline_0501"]
    for _, _, cname, _, _, _, _ in ranked_rows[:10]:
        if cname not in top_for_v2:
            top_for_v2.append(cname)
    for tbl in (oof_c1_m002, oof_c1_zero):
        for r in tbl.values():
            cn = r["consensus"]
            if cn != "__OFF__" and cn in cfg_by_name and cn not in top_for_v2:
                top_for_v2.append(cn)

    # Pick top distinct winners (including strict zero-harm OOF consensus & Arm 1 consensus) for 5-seed P3 null controls
    null_cfgs: list[str] = []
    for cand_n in [
        oof_c1_m002["all_arms"]["consensus"],
        oof_c1_zero["arm4b"]["consensus"],
        oof_c1_m002["arm1"]["consensus"],
        ranked_rows[0][2],
        ranked_rows[1][2],
        ranked_rows[2][2],
    ]:
        if cand_n != "__OFF__" and cand_n in cfg_by_name and cand_n not in null_cfgs:
            null_cfgs.append(cand_n)
        if len(null_cfgs) >= 4:
            break

    batch2_tasks: list[dict[str, Any]] = []
    for cname in top_for_v2:
        batch2_tasks.append({"tag": f"v2__{cname}", "cfg": cfg_by_name[cname], "use_t1a_v2": True})
    for cname in null_cfgs:
        # Compute pooled veto rate across all 5 strata for rate-matched random veto
        ps = res_std[cname]["promo_stats"]
        tot_bp = sum(v["n_base_prom"] for v in ps.values())
        tot_nv = sum(v["n_r1_not_prom"] for v in ps.values())
        p_rate = float(tot_nv) / max(1, int(tot_bp))
        for si, sd in enumerate(NULL_SEEDS):
            batch2_tasks.append({"tag": f"null_shuf_r1__{cname}__s{si}", "cfg": cfg_by_name[cname], "use_t1a_v2": False, "null_kind": "shuf_r1", "null_seed": sd})
            batch2_tasks.append({"tag": f"null_rand_veto__{cname}__s{si}", "cfg": cfg_by_name[cname], "use_t1a_v2": False, "null_kind": "rand_veto", "null_seed": sd, "rand_veto_rate": p_rate})
            batch2_tasks.append({"tag": f"null_shuf_neural__{cname}__s{si}", "cfg": cfg_by_name[cname], "use_t1a_v2": False, "null_kind": "shuf_neural", "null_seed": sd})

    print(f"\n[{time.monotonic()-t0:.1f}s] Dispatching Batch 2 ({len(batch2_tasks)} exact-t1a_v2 + 5-seed P3 null tasks) across {n_workers} workers...", flush=True)
    res_b2: dict[str, dict[str, Any]] = {}
    with mp.get_context("fork").Pool(processes=n_workers) as pool:
        for tag, res_a, _ in pool.imap_unordered(_worker_eval_boardsim, batch2_tasks):
            res_b2[tag] = res_a
    print(f"[{time.monotonic()-t0:.1f}s] Completed Batch 2!", flush=True)

    # Summarize exact t1a_v2 cross-check
    base_v2 = res_b2["v2__baseline_0501"]
    t1a_v2_crosscheck: dict[str, Any] = {}
    print("\n=== EXACT PRODUCTION t1a_v2 (min_linear_cosine=0.50) CROSS-CHECK ON BOARDSIM_AC DEV_2_3 ===")
    for cname in top_for_v2:
        if cname == "baseline_0501":
            continue
        ra = res_b2[f"v2__{cname}"]
        cmp = BAC.compare_profiles(ra, base_v2, n_boot=2000, seed=BAC.BASE_SEED)
        pr = BAC.compute_expected_board_mrr(ra, base_v2, weight_presets=presets, n_boot=2000, seed=BAC.BASE_SEED)["presets"]
        t1a_v2_crosscheck[cname] = {"presets": pr, "by_stratum": cmp["by_stratum"], "false_promo_reach_kills": ra["false_promo_reach_kills"]}
        st = cmp["by_stratum"]
        print(
            f"  {cname:34s} | m7={pr['m7_probes']['delta']:+.5f}[{pr['m7_probes']['ci_lo']:+.5f},{pr['m7_probes']['ci_hi']:+.5f}] (pos={str(pr['m7_probes']['ci_positive']):5s}) | "
            f"C1_20={pr['c1_20pct']['delta']:+.4f} C1_30={pr['c1_30pct']['delta']:+.4f} m6s1={pr['m6_sub1_calibrated']['delta']:+.4f} | "
            f"C1={st['Class1_twins']['delta']:+.4f} C2A={st['Class2A_coconut']['delta']:+.4f} C2B={st['Class2B_unannot']['delta']:+.4f} C3A={st['Class3A_1hop']['delta']:+.4f}"
        )

    # Summarize 5-seed P3 null controls on coupled boardsim_ac
    p3_boardsim_nulls: dict[str, Any] = {}
    print("\n=== 5-SEED P3 SHUFFLED-SPECTRUM NULL CONTROLS ON COUPLED BOARDSIM_AC DEV_2_3 ===")
    for cname in null_cfgs:
        real_f = fixed_std[cname]
        ps = real_f["promo_stats"]
        vr_c1 = ps["Class1_twins"]["n_r1_not_prom"] / max(1, ps["Class1_twins"]["n_base_prom"])
        vr_nr = sum(ps[s]["n_r1_not_prom"] for s in ("Class2A_coconut", "Class2B_unannot", "Class3A_1hop", "Class3B_cluster")) / max(
            1, sum(ps[s]["n_base_prom"] for s in ("Class2A_coconut", "Class2B_unannot", "Class3A_1hop", "Class3B_cluster"))
        )
        sel_bs = vr_nr / max(vr_c1, 1e-9)

        def _agg_null(prefix: str) -> dict[str, float]:
            m7s, c1s, c2as, m6s = [], [], [], []
            for si in range(len(NULL_SEEDS)):
                rn = res_b2[f"{prefix}__{cname}__s{si}"]
                prn = BAC.compute_expected_board_mrr(rn, base_res, weight_presets=presets, n_boot=0)["presets"]
                m7s.append(prn["m7_probes"]["delta"])
                m6s.append(prn["m6_sub1_calibrated"]["delta"])
                c1s.append(rn["per_stratum"]["Class1_twins"] - base_res["per_stratum"]["Class1_twins"])
                c2as.append(rn["per_stratum"]["Class2A_coconut"] - base_res["per_stratum"]["Class2A_coconut"])
            return {
                "m7_mean": float(np.mean(m7s)), "m7_std": float(np.std(m7s)),
                "m6s1_mean": float(np.mean(m6s)), "c1_mean": float(np.mean(c1s)), "c2a_mean": float(np.mean(c2as)),
            }

        n_shuf_r1 = _agg_null("null_shuf_r1")
        n_rand = _agg_null("null_rand_veto")
        n_shuf_n = _agg_null("null_shuf_neural")
        p3_boardsim_nulls[cname] = {
            "real_m7": real_f["presets"]["m7_probes"]["delta"],
            "real_m6s1": real_f["presets"]["m6_sub1_calibrated"]["delta"],
            "real_c1": real_f["by_stratum"]["Class1_twins"]["delta"],
            "real_c2a": real_f["by_stratum"]["Class2A_coconut"]["delta"],
            "veto_rate_c1": vr_c1,
            "veto_rate_non_c1": vr_nr,
            "selectivity_non_c1_over_c1": sel_bs,
            "shuffled_r1_5seed": n_shuf_r1,
            "rate_matched_rand_veto_5seed": n_rand,
            "shuffled_neural_decision_5seed": n_shuf_n,
        }
        print(
            f"  {cname:34s} | real(m7={real_f['presets']['m7_probes']['delta']:+.5f}, m6s1={real_f['presets']['m6_sub1_calibrated']['delta']:+.5f}, C1={real_f['by_stratum']['Class1_twins']['delta']:+.4f}, sel={sel_bs:.2f}x) "
            f"| rand_veto(m7={n_rand['m7_mean']:+.5f}, m6s1={n_rand['m6s1_mean']:+.5f}, C1={n_rand['c1_mean']:+.4f}) "
            f"| shuf_r1(m7={n_shuf_r1['m7_mean']:+.5f}, C1={n_shuf_r1['c1_mean']:+.4f}) "
            f"| shuf_neural(C1={n_shuf_n['c1_mean']:+.4f})"
        )

    report = {
        "schema_version": "w22b_eval_boardsim_oof/v1",
        "baseline": "w18_0500_lse_fiora_v2",
        "split": "dev_2_3",
        "n_boards": 20,
        "board_size": 400,
        "n_clusters": 470,
        "casmi_files_read": 0,
        "baseline_parity_max_abs_diff": base_parity_err,
        "weight_presets": presets,
        "baseline_std_t1a": BAC.strip_private_arrays(base_res),
        "baseline_exact_t1a_v2": BAC.strip_private_arrays(base_v2),
        "oof_c1_floor_m002": oof_c1_m002,
        "oof_c1_floor_zero": oof_c1_zero,
        "fixed_std_t1a": fixed_std,
        "exact_t1a_v2_crosscheck": t1a_v2_crosscheck,
        "p3_null_controls": p3_boardsim_nulls,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    out_p = OUT_DIR / "eval_boardsim_oof.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved {out_p} in {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
