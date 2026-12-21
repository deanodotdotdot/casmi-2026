#!/usr/bin/env python3
"""Wave 36A Phase 3 (`0.0 CU`): Stage-2 Multi-Family `glacier_slot` Mega-Stack Evaluator
(`FIORA-G3 S2A` + `SubDAG-512 S2A` + `RingExo-416 S1.5 / S2A`).

Strictly evaluates all candidate multi-forward combinations INSIDE `glacier_slot`:
  - Preserves **100.00%** of `FLARE v1 + FLARE v2` (`42.43%`, stereo-sensitive decoy suppression)
    and `ens4` (`20.15%`) weights, exact per-molecule `stdR == 1.0` on `glacier_slot`, `0%` prior
    shrinkage, non-negative weights (`w_k >= 0`, `sum(w_k) < 1.0`).
  - Uses strictly leak-free Step-A (`0` overlap with ALL of `dev04` & `MetaSci`) Stage-2 parquets!
  - Accepts `--ringexo-s2a-parquet` (and optional `--ringexo-s2a-sha256` pin) to run the complete
    3-family Stage-2 mega-stack sweep:
      Sweep 1: Exact 1-var Slot #2 upgrade (`RingExo S1.5 -> RingExo S2A`, solo & ens50, ent/hyb/nl_hyb, w=0.25..0.55)
      Sweep 2: `has_na_k` = `RingExo S2A + SubDAG S2A solo_ent` (keeping `non_nak = FG3_s2a @ 0.35` 100% untouched!)
      Sweep 3: Strong-`FG3` (`0.30..0.35`) `non_nak` + small additive `SubDAG S2A solo` (`0.05..0.15`) &/or `RingExo S2A` (`0.05..0.15`)
      Sweep 4: Strict nested 5-fold OOF across the strong-FG3 + RingExo-S2A + SubDAG-S2A grids (+ Formate diagnostic)

Reports full paired `n_boot=10,000` CIs vs BOTH `base_0501` AND `slot2_live`
(`gslot_split_fg3s2a_ent0.35__rx_s15_ent0.35`):
  - Official `judge.py --no-log` (`vs wave_d_s4_t1a`, `vs base_0501`, AND `vs slot2_live`),
  - Pure-spectral (`no prior`, `no lib`, `no formula`) across all 5 cohorts,
  - Enveda decoy stereo-suppression check (`decoy_stereo_minus_nonstereo_z`),
  - Coupled `boardsim_ac dev_2_3` (`In-DB`, `w20c 5b KEEP1 r2r3_t30_k25`, AND
    `w30a U3_B2_bio C1 KEEP1 r2r3_t30_k25` with `m7`, `probe2_honest`, `H_top1`, all 5 strata).

ZERO CASMI reads, ZERO `final_slice_t1.txt` reads, ZERO `sealed_1_3` reads, ZERO production edits.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import local_isomer_reranker as LIR  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest  # noqa: E402
from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w22b_lib_promotion_guard.eval_boardsim_oof import make_c1_sensitivity_presets  # noqa: E402
from pipeline.results.w26b_c3_2step_mitm_reach import phase2_eval_w27a_coupling as W27C  # noqa: E402
from pipeline.results.w29a_fiora_g3_graphormer import eval_w29a_mass_vnp_s15 as MV_S15  # noqa: E402
from pipeline.results.w29a_fiora_g3_graphormer import eval_w29a_s15_ship_gate as SG  # noqa: E402
from pipeline.results.w29a_fiora_g3_graphormer import eval_w29a_stage1 as S1  # noqa: E402
from pipeline.results.w36a_mega_forward_stack import eval_glacier_slot_vs_cv2 as GSV  # noqa: E402
from pipeline.results.w36a_mega_forward_stack import eval_mega_forward_stack as MFS  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
DEFAULT_SUBDAG_S2A = Path(
    "/home/dean/mass-spec-w35a-subdag-fwd-v5/build/w35a_subdag_fwd_v5/stage2/colab_out/s2a/s2a_dev04_scores.parquet"
)
EXPECTED_SUBDAG_S2A_SHA256 = "345e7b58267e8371d12ceef45f4c06e995127a90fe27180aa26c46fabc8ab8a0"
W20C_BUILD = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")
DEFAULT_OUT = RES_DIR / "eval_mega_s2_glacier_slot_report.json"
DEV_FOLDS = (0, 1, 2, 3, 4)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _mrr_at_k(keys: Sequence[str], truth_set: set[str], k: int = 25) -> float:
    return next((1.0 / float(rk) for rk, kk in enumerate(keys[:k], 1) if kk in truth_set), 0.0)


def _judge_in_memory(
    mols: pd.DataFrame,
    pm_ref: pd.DataFrame,
    pm_cand: pd.DataFrame,
    *,
    n_boot: int = 10_000,
) -> dict[str, Any]:
    """Run official `judge.py` cube comparison strictly in memory (`--no-log`, zero CASMI reads)."""
    rep = J.compare_per_molecule(mols, pm_ref, pm_cand, tier="dev04", modes=("noref", "twins", "nolib"), n_boot=n_boot)
    verd, reas = J.decide_verdict(rep, tier="dev04", require_twins=True)
    nr = rep["noref"]
    return {
        "verdict": verd,
        "reasons": reas,
        "dev_0_4": nr.get("dev_0_4"),
        "np_0_4": nr.get("np_0_4"),
        "enveda_0_4": nr.get("enveda_0_4"),
        "timsbench": nr.get("timsbench"),
        "public_np_0_4": nr.get("public_np_0_4"),
        "gnps_0_4": nr.get("gnps_0_4"),
        "twins_timsbench": rep.get("twins", {}).get("timsbench"),
    }


def _load_ringexo_signals(
    sl_full: pd.DataFrame,
    rx_s15_path: Path,
    rx_s2a_path: Path | None,
    rx_s2a_sha_pin: str | None = None,
) -> tuple[dict[str, np.ndarray], list[str], dict[str, str]]:
    """Load RingExo S1.5 signals AND optional Stage-2 Step-A parquet signals cleanly."""
    signals: dict[str, np.ndarray] = {}
    meta_shas: dict[str, str] = {}

    rx15_df = pq.read_table(rx_s15_path).to_pandas()
    meta_shas["ringexo_s15_sha256"] = _sha256(rx_s15_path)
    rx15_cols = MFS._merge_score_cols(sl_full, rx15_df, ["ringexo_u16_nl_hybrid", "ringexo_u16_entropy", "ringexo_u16_hybrid"])
    signals["rx_s15_nl_hyb"] = rx15_cols["ringexo_u16_nl_hybrid"]
    signals["rx_s15_ent"] = rx15_cols["ringexo_u16_entropy"]
    signals["rx_s15_hyb"] = rx15_cols["ringexo_u16_hybrid"]

    rx_s2a_keys: list[str] = []
    if rx_s2a_path is not None:
        if not rx_s2a_path.is_file():
            raise FileNotFoundError(f"--ringexo-s2a-parquet not found: {rx_s2a_path}")
        actual_sha = _sha256(rx_s2a_path)
        if rx_s2a_sha_pin and actual_sha != rx_s2a_sha_pin.strip().lower():
            raise ValueError(f"--ringexo-s2a-parquet SHA-256 mismatch: got {actual_sha}, expected {rx_s2a_sha_pin}")
        meta_shas["ringexo_s2a_sha256"] = actual_sha
        rx2_df = pq.read_table(rx_s2a_path).to_pandas()
        assert len(rx2_df) == len(sl_full), f"RingExo S2A row count mismatch: {len(rx2_df)} vs {len(sl_full)}"
        avail = set(rx2_df.columns)
        col_map = [
            ("s2a_entropy", "rx_s2a_ent"),
            ("s2a_hybrid", "rx_s2a_hyb"),
            ("s2a_nl_hybrid", "rx_s2a_nl_hyb"),
            ("s2a_cosine", "rx_s2a_cos"),
            ("ens50_entropy", "rx_ens50_ent"),
            ("ens50_hybrid", "rx_ens50_hyb"),
            ("ens50_nl_hybrid", "rx_ens50_nl_hyb"),
            ("ens50_cosine", "rx_ens50_cos"),
            ("ringexo_u16_entropy", "rx_s2a_ent"),
            ("ringexo_u16_hybrid", "rx_s2a_hyb"),
            ("ringexo_u16_nl_hybrid", "rx_s2a_nl_hyb"),
        ]
        want = [src for src, _ in col_map if src in avail]
        if not want:
            raise ValueError(f"Unrecognized RingExo S2A columns in {rx_s2a_path}: {sorted(avail)}")
        merged = MFS._merge_score_cols(sl_full, rx2_df, want)
        for src, dst in col_map:
            if src in merged and dst not in signals:
                signals[dst] = merged[src]
                rx_s2a_keys.append(dst)

    return signals, rx_s2a_keys, meta_shas


def _run_boardsim_w20c_and_w30a(
    ctx: Mapping[str, Any],
    arm_sps: Mapping[str, tuple[np.ndarray, np.ndarray]],
    *,
    n_boot: int = 10_000,
    ref_names: Sequence[str] = ("slot2_live",),
) -> dict[str, Any]:
    """Fast, bit-exact coupled `boardsim_ac dev_2_3` evaluation across ALL 3 regimes:
      1. `in_db` (exact `BAC.evaluate_profile_across_boards`),
      2. `stacked_w20c_5b_keep1_r2r3_t30` (exact `59778188 = 0.508` / Slot #2 Class-3 `w20c 5b` `KEEP1`),
      3. `stacked_w30a_u3b2_c1_keep1_r2r3_t30` (exact `59851325` Slot #1 Class-3 `w30a U3_B2_bio + C1` `KEEP1`).
    """
    m7_data = json.loads(SG.M7_PROBES_JSON.read_text(encoding="utf-8"))
    m7_weights = m7_data["weights"]
    presets = make_c1_sensitivity_presets(m7_weights)
    weight_presets = {
        **BAC.BOARD_WEIGHT_PRESETS,
        "m7_probes": m7_weights,
        "m6_sub1_calibrated": presets["m6_sub1_calibrated"],
    }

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

    _log("  Warming boardsim_ac base_prep_cache + bdn_pairs once...")
    t_w = time.monotonic()
    BAC._prepare_molecule_stage1_stage2 = _cached_raw_prep
    try:
        BAC.evaluate_profile_across_boards(bctx, boards, replace(spec_now13, name="_warmup"), precomputed_bdn_pairs=bdn_pairs)
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prep
        bctx._prob_cache.clear()
    _log(f"  Warmup done in {time.monotonic() - t_w:.1f}s ({len(base_prep_cache)} mol-stratum pairs cached)")

    # 1. Load `w30a U3_B2_bio + C1` lookup tables
    w30a_man = json.loads(MV_S15.W30A_MANIFEST.read_text(encoding="utf-8"))
    queries_df = pd.read_parquet(MV_S15._resolve_manifest_path(w30a_man, "queries_dev23")).sort_values(
        ["dataset", "molecule_id"], kind="mergesort"
    ).reset_index(drop=True)
    uniq_folds = sorted(queries_df["fold"].astype(str).unique().tolist())
    db_anc = PU.build_db_neural_anchors()

    b2_top25 = pd.read_parquet(MV_S15._resolve_manifest_path(w30a_man, "w30a_top25_b2"))
    b2_neural_raw = pd.read_parquet(MV_S15.W30A_BUILD / "top25_U3_B2_bio_neural_scores_dev23.parquet")
    b2_neural = W20C_E._attach_db_aligned_score(b2_neural_raw, db_anc["anchors"], db_anc["cv2_cfg"])
    sub_b2 = W27C.build_c1_feature_tables(b2_top25, b2_neural, anacross_3a_col="anacross_3a", anacross_3b_col="anacross_3b")
    fit_b2 = W27C.fit_c1_oof_weights(sub_b2, uniq_folds)
    luts_w30a = W27C.build_c1_luts(sub_b2, uniq_folds, weights_by_fold=fit_b2["outer_weights"])
    db_ch = W27C.build_db_g2_fiora_luts()
    prm_r2r3_w30a = {"placer": "r2r3_t30", "allow_r1": False, "k2": 2, "tau2": 3.0, "k3": 1, "tau3": 3.0, "mg2": 0.0, "mfi": 0.0, "mfg3": 0.0}

    # 2. Load `w20c 5b` lookup tables
    w20c_luts = None
    w20c_5b_pq = W20C_BUILD / "top25_5b_dev23.parquet"
    w20c_neur_pq = W20C_BUILD / "top25_neural_scores_dev23.parquet"
    if w20c_5b_pq.is_file() and w20c_neur_pq.is_file():
        _log("  Building w20c 5b regime-blind OOF LUTs...")
        t_20 = time.monotonic()
        c5b_df = pd.read_parquet(w20c_5b_pq)
        n20_raw = pd.read_parquet(w20c_neur_pq)
        n20_df = W20C_E._attach_db_aligned_score(n20_raw, db_anc["anchors"], db_anc["cv2_cfg"])
        sys_5b = W20C_E._build_system_luts("w20c_5b", c5b_df, n20_df, queries_df, W20C_E.W20C_5B_FEAT_COLS, uniq_folds)
        w20c_luts = sys_5b["regime_blind_oof"]["out_luts"]
        _log(f"  w20c 5b LUTs ready in {time.monotonic() - t_20:.1f}s")

    bs_ref_cache = json.loads(MV_S15._resolve_manifest_path(w30a_man, "boardsim_0501_w22b_cache").read_text(encoding="utf-8"))
    obs_ref = bs_ref_cache["obs"]
    arm_ref_0501 = bs_ref_cache["arms"]["base_0501"]
    base_0501_mrr = np.array([float(r["base_mrr"]) for r in arm_ref_0501], dtype=np.float64)
    base_0501_r1 = np.array(
        [bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs_ref, arm_ref_0501)],
        dtype=bool,
    )

    spec_v1 = bctx.get_specialist(spec_now13.deep_reach_specialist_dir)
    spec_sh = bctx.get_specialist(spec_now13.deep_reach_shift_specialist_dir)
    policy = spec_now13.build_admission_policy()

    def _eval_arm_fast_with_capture(aname: str, sp_a: np.ndarray) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        t_a = time.monotonic()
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
            res_official = BAC.evaluate_profile_across_boards(
                bctx, boards, replace(spec_now13, name=aname), precomputed_bdn_pairs=bdn_pairs
            )
        finally:
            BAC._prepare_molecule_stage1_stage2 = orig_prep
            bctx._prob_cache.clear()

        if aname == "base_0501":
            _log(f"    [bs] {aname:46s} done in {time.monotonic() - t_a:.1f}s (using cached ref top25)")
            return res_official, arm_ref_0501

        captured_rows: list[dict[str, Any]] = []
        cap_mrr: list[float] = []
        for b_idx, bdf in enumerate(boards):
            n_mol_b = len(bdf)
            mol_pairs = [(str(d), str(m)) for d, m in zip(bdf["dataset"], bdf["molecule_id"])]
            strata_arr = bdf["stratum"].astype(str).tolist()
            dfs, excls, lib_list, cut_list = [], [], [], []
            for (ds, mid), stratum in zip(mol_pairs, strata_arr):
                df_m, excl = arm_cache[(ds, mid, stratum)]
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
            tot_arr, _ = BDN.apply_batch_delta_network(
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
                tkeys_set = set(info["truth_keys"])
                if en <= st:
                    captured_rows.append({"top25_keys": [], "shortlist_keys": [], "lib_max": 0.0, "base_mrr": 0.0})
                    cap_mrr.append(0.0)
                    continue

                tot_m = tot_arr[st:en]
                frank_m = frank_arr[st:en]
                lib_m = lib_arr[st:en]
                cut_m = cut_arr[st:en]
                lib_max = float(np.nanmax(lib_m)) if np.isfinite(lib_m).any() else 0.0
                mol0 = np.zeros(en - st, dtype=np.int64)
                perm, prom = rank_score.order(mol0, np.nan_to_num(tot_m, nan=-1e9), frank_m, lib_m, cut_m)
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
                mv = _mrr_at_k(final_keys, tkeys_set, k=BAC.CUT)
                cap_mrr.append(mv)
                sl_keys = sorted(set(df_m.loc[df_m["in_shortlist"].to_numpy(dtype=bool), "key"].astype(str).tolist()))
                captured_rows.append({"top25_keys": final_keys, "shortlist_keys": sl_keys, "lib_max": round(lib_max, 6), "base_mrr": mv})

        off_mrr = np.asarray(res_official["_mrr_flat"], dtype=np.float64)
        max_d = float(np.max(np.abs(np.asarray(cap_mrr, dtype=np.float64) - off_mrr)))
        assert max_d < 1e-12, f"Fast boardsim capture parity mismatch on {aname}: {max_d}"
        _log(f"    [bs] {aname:46s} done in {time.monotonic() - t_a:.1f}s (parity={max_d:.1e})")
        return res_official, captured_rows

    bs_res: dict[str, dict[str, Any]] = {}
    cap_res: dict[str, list[dict[str, Any]]] = {}
    for aname, (sp_a, _cv2_a) in arm_sps.items():
        bs_res[aname], cap_res[aname] = _eval_arm_fast_with_capture(aname, sp_a)

    base_bs = bs_res["base_0501"]
    res_in_db: dict[str, Any] = {}
    for aname in arm_sps:
        res_a = bs_res[aname]
        nb = n_boot if aname != "base_0501" else 200
        cmp = BAC.compare_profiles(res_a, base_bs, n_boot=nb, seed=BAC.BASE_SEED)
        m7_all = BAC.compute_expected_board_mrr(res_a, base_bs, weight_presets=weight_presets, n_boot=nb, seed=BAC.BASE_SEED)
        m7_p = m7_all["presets"]["m7_probes"]
        m6_p = m7_all["presets"]["m6_sub1_calibrated"]
        by_s = cmp["by_stratum"]
        entry: dict[str, Any] = {
            "m7_canon": round(float(m7_p["mean_cand"]), 5),
            "m7_delta_vs_base0501": round(float(m7_p["delta"]), 5),
            "m7_ci95_vs_base0501": [round(float(m7_p["ci_lo"]), 5), round(float(m7_p["ci_hi"]), 5)],
            "m6_sub1_delta_vs_base0501": round(float(m6_p["delta"]), 5),
            "by_stratum": {k: round(float(v["mean_cand"]), 5) for k, v in by_s.items()},
            "by_stratum_delta": {k: round(float(v["delta"]), 5) for k, v in by_s.items()},
            "by_stratum_ci95": {k: [round(float(v["ci_lo"]), 5), round(float(v["ci_hi"]), 5)] for k, v in by_s.items()},
        }
        for ref_name in ref_names:
            if ref_name in bs_res and aname not in ("base_0501", ref_name):
                mr = BAC.compute_expected_board_mrr(res_a, bs_res[ref_name], weight_presets=weight_presets, n_boot=n_boot, seed=BAC.BASE_SEED)["presets"]["m7_probes"]
                cmpr = BAC.compare_profiles(res_a, bs_res[ref_name], n_boot=n_boot, seed=BAC.BASE_SEED)["by_stratum"]
                entry[f"vs_{ref_name}"] = {
                    "m7_delta": round(float(mr["delta"]), 5),
                    "m7_ci95": [round(float(mr["ci_lo"]), 5), round(float(mr["ci_hi"]), 5)],
                    "ci_positive": bool(mr["ci_positive"]),
                    "by_stratum_delta": {k: round(float(v["delta"]), 5) for k, v in cmpr.items()},
                }
        res_in_db[aname] = entry

    def _eval_coupled_stack(stack_name: str, mode: str) -> dict[str, Any]:
        res_st: dict[str, Any] = {}
        vecs: dict[str, np.ndarray] = {}
        r1s: dict[str, np.ndarray] = {}
        for aname in arm_sps:
            arm_rows_c = cap_res[aname]
            n_obs = len(obs_ref)
            base_mrr_c = np.array([float(r["base_mrr"]) for r in arm_rows_c], dtype=np.float64)
            base_r1_c = np.array(
                [bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs_ref, arm_rows_c)],
                dtype=bool,
            )
            cmrr = np.zeros(n_obs, dtype=np.float64)
            cr1 = np.zeros(n_obs, dtype=bool)
            diag = {"n_obs_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0, "n_tail": 0}
            for i, (om, ar) in enumerate(zip(obs_ref, arm_rows_c)):
                f = str(om["fold"])
                ds, mid = str(om["dataset"]), str(om["molecule_id"])
                dm = (ds, mid)
                vcond = PU.STRATUM_TO_VIRT_COND[str(om["stratum"])]
                db_keys = [str(k) for k in ar["top25_keys"][:25]]
                k2c = db_anc["key_to_cv2"].get(dm, {})
                db_n_raw = [float(k2c.get(k, float("nan"))) for k in db_keys]
                if mode == "w30a":
                    vcands = luts_w30a[f].get((vcond, ds, mid), ())
                    if float(ar["lib_max"]) >= 0.80 or not vcands or not db_keys:
                        cmrr[i] = float(base_mrr_c[i])
                        cr1[i] = bool(base_r1_c[i])
                        continue
                    mp_g2, mp_fi = db_ch["g2"].get(dm, {}), db_ch["fiora"].get(dm, {})
                    db_g2 = [float(mp_g2.get(k, float("nan"))) for k in db_keys]
                    db_fi = [float(mp_fi.get(k, float("nan"))) for k in db_keys]
                    db_fg3 = [float("nan")] * len(db_keys)
                    fk, ni, nr1, nr2, nr3, ntail = MV_S15._place_r2r3_t30_keep1(
                        db_keys, db_n_raw, db_g2, db_fi, db_fg3, vcands,
                        float(ar["lib_max"]), frozenset(ar["shortlist_keys"]), prm_r2r3_w30a,
                    )
                else:
                    assert w20c_luts is not None
                    vcands = w20c_luts[f].get((vcond, ds, mid), ())
                    if float(ar["lib_max"]) >= 0.80 or not vcands or not db_keys:
                        cmrr[i] = float(base_mrr_c[i])
                        cr1[i] = bool(base_r1_c[i])
                        continue
                    fk, info_20 = W20C_E.place_tiered_keep1_bounded(
                        db_keys, db_n_raw, vcands,
                        lib_max=float(ar["lib_max"]), lib_gate=0.80,
                        db_shortlist_keys=set(ar["shortlist_keys"]),
                        k2=2, tau2=3.0, k3=1, tau3=3.0, k_tail=0,
                    )
                    ni, nr1, nr2, nr3, ntail = int(info_20["n_inserted"]), 0, int(info_20["n_r2"]), int(info_20["n_r3"]), int(info_20["n_tail"])

                tset = frozenset(om["truth_keys"])
                cmrr[i] = next((1.0 / float(rk) for rk, k in enumerate(fk, 1) if k in tset), 0.0)
                cr1[i] = bool(fk and fk[0] in tset)
                if ni > 0:
                    diag["n_obs_inserted"] += 1
                    diag["n_r1"] += nr1
                    diag["n_r2"] += nr2
                    diag["n_r3"] += nr3
                    diag["n_tail"] += ntail

            h_top1_own = float((base_r1_c & (~cr1)).mean())
            assert h_top1_own == 0.0, f"{stack_name}/{aname} violated KEEP1: H_top1_own={h_top1_own}"
            h_top1_vs_0501 = float((base_0501_r1 & (~cr1)).mean())
            r1_gain_vs_0501 = float(((~base_0501_r1) & cr1).mean())

            c2_dec = MV_S15._decompose_class2_shortlist_vs_preshortlist(cmrr, base_mrr_c, obs_ref, arm_rows_c, m7_weights)
            su_0501 = PU.summarize_coupled_vs_baseline(cmrr, base_0501_mrr, cr1, base_0501_r1, obs_ref, m7_weights, n_boot=n_boot)
            su_m6 = PU.summarize_coupled_vs_baseline(cmrr, base_0501_mrr, cr1, base_0501_r1, obs_ref, presets["m6_sub1_calibrated"], n_boot=n_boot)
            entry_s: dict[str, Any] = {
                "m7_canon": round(float(su_0501["m7_probes"]["mean_cand"]), 5),
                "m7_delta_vs_base0501": round(float(su_0501["m7_probes"]["delta"]), 5),
                "m7_ci95_vs_base0501": [round(float(su_0501["m7_probes"]["ci_lo"]), 5), round(float(su_0501["m7_probes"]["ci_hi"]), 5)],
                "m6_sub1_delta_vs_base0501": round(float(su_m6["m7_probes"]["delta"]), 5),
                "probe2_honest_m7": c2_dec["probe2_honest_canon_m7"],
                "H_top1_own_placement": round(h_top1_own, 6),
                "H_top1_vs_base0501": round(h_top1_vs_0501, 5),
                "R1_gain_vs_base0501": round(r1_gain_vs_0501, 5),
                "R1_net_vs_base0501": round(r1_gain_vs_0501 - h_top1_vs_0501, 5),
                "by_stratum": {k: round(float(v["mean_cand"]), 5) for k, v in su_0501["by_stratum"].items()},
                "by_stratum_delta": {k: round(float(v["delta"]), 5) for k, v in su_0501["by_stratum"].items()},
                "by_stratum_ci95": {k: [round(float(v["ci_lo"]), 5), round(float(v["ci_hi"]), 5)] for k, v in su_0501["by_stratum"].items()},
                "diag": diag,
            }
            if mode == "w30a" and aname == "base_0501":
                assert abs(entry_s["m7_canon"] - 0.50962) <= 1e-5, f"base_0501+w30a parity mismatch: {entry_s['m7_canon']}"
            vecs[aname], r1s[aname], res_st[aname] = cmrr, cr1, entry_s

        for ref_name in ref_names:
            if ref_name not in vecs:
                continue
            for aname in arm_sps:
                if aname in ("base_0501", ref_name):
                    continue
                su_r = PU.summarize_coupled_vs_baseline(vecs[aname], vecs[ref_name], r1s[aname], r1s[ref_name], obs_ref, m7_weights, n_boot=n_boot)
                res_st[aname][f"vs_{ref_name}"] = {
                    "m7_delta": round(float(su_r["m7_probes"]["delta"]), 5),
                    "m7_ci95": [round(float(su_r["m7_probes"]["ci_lo"]), 5), round(float(su_r["m7_probes"]["ci_hi"]), 5)],
                    "ci_positive": bool(su_r["m7_probes"]["ci_lo"] > 0.0),
                    "by_stratum_delta": {k: round(float(v["delta"]), 5) for k, v in su_r["by_stratum"].items()},
                }
        return res_st

    out_bs: dict[str, Any] = {
        "in_db": res_in_db,
        "stacked_w30a_u3b2_c1_keep1_r2r3_t30": _eval_coupled_stack("w30a_r2r3_t30", "w30a"),
    }
    if w20c_luts is not None:
        out_bs["stacked_w20c_5b_keep1_r2r3_t30"] = _eval_coupled_stack("w20c_r2r3_t30", "w20c")
    return out_bs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fg3-s15", type=Path, default=MFS.DEFAULT_FG3_S15)
    ap.add_argument("--fg3-s2a", type=Path, default=MFS.DEFAULT_FG3_S2A)
    ap.add_argument("--ringexo-s15", type=Path, default=MFS.DEFAULT_RX_S15)
    ap.add_argument("--ringexo-s2a-parquet", type=Path, default=None, help="RingExo-416 Stage-2 Step-A parquet")
    ap.add_argument("--ringexo-s2a-sha256", type=str, default=None, help="Optional pinned SHA-256 for RingExo S2A parquet")
    ap.add_argument("--subdag-s2a", type=Path, default=DEFAULT_SUBDAG_S2A)
    ap.add_argument("--skip-sha-pin", action="store_true")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--max-bs-arms", type=int, default=10, help="Max non-baseline finalists in boardsim_ac (default 10)")
    ap.add_argument("--skip-boardsim", action="store_true")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    if not args.subdag_s2a.is_file():
        raise FileNotFoundError(f"SubDAG S2A parquet not found: {args.subdag_s2a}")
    sd_sha = _sha256(args.subdag_s2a)
    if args.subdag_s2a == DEFAULT_SUBDAG_S2A and not args.skip_sha_pin:
        assert sd_sha == EXPECTED_SUBDAG_S2A_SHA256, f"SubDAG S2A SHA-256 mismatch: {sd_sha}"
    rx_mode = "S2A" if args.ringexo_s2a_parquet is not None else "S1.5"
    _log(f"=== Wave 36A Phase 3: All-3-Family Stage-2 `glacier_slot` Eval (RingExo={rx_mode}, SubDAG S2A SHA={sd_sha[:12]}...) ===")

    ctx = SG._build_full_ctx_with_places(args.fg3_s15)
    mols = ctx["mols"]
    folds = ctx["folds"]
    n_mol = ctx["n_mol"]
    sl_full = ctx["sl_full"]
    ans_col = "is_answer" if "is_answer" in sl_full.columns else ("is_answer_x" if "is_answer_x" in sl_full.columns else "is_answer_y")
    smi_col = "smiles" if "smiles" in sl_full.columns else ("smiles_x" if "smiles_x" in sl_full.columns else "smiles_y")
    sl_eval = sl_full.assign(is_answer=sl_full[ans_col].to_numpy(dtype=bool), smiles=sl_full[smi_col].astype(str))

    amasks = MFS._build_blind_adduct_masks(mols, ctx["non_nak_scans"])
    non_nak_fa = amasks["non_nak"] & amasks["has_formate"]
    non_nak_no_fa = amasks["non_nak"] & (~amasks["has_formate"])
    assert not bool((non_nak_fa & amasks["has_na_k"]).any())
    assert not bool((non_nak_no_fa & amasks["has_na_k"]).any())

    slices = dict(ctx["slices"])
    slices["enveda_non_nak"] = slices["enveda_168"] & amasks["non_nak"]
    slices["enveda_has_na_k"] = slices["enveda_168"] & amasks["has_na_k"]
    slices["enveda_formate"] = slices["enveda_168"] & amasks["has_formate"]
    slices["dev04_has_na_k"] = amasks["has_na_k"]
    slices["dev04_non_nak"] = amasks["non_nak"]
    slices["dev04_formate"] = amasks["has_formate"]

    blend_gslot, g2_fiora = GSV._build_glacier_slot_blender(ctx)
    _, sp_base, cv2_base = MFS._build_multichannel_blender(ctx)
    rr_base, pm_base = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_base)
    pure_rr_base, pure_sum_base = GSV._compute_pure_spectral_mrr(sl_eval, cv2_base, None, slices, n_mol, args.n_boot)
    stereo_base_cv2 = GSV._compute_enveda_stereo_suppression(sl_eval, cv2_base, slices["enveda_168"])

    # Load ALL strictly leak-free Step-A signals
    fg3_s2a_sha = _sha256(args.fg3_s2a)
    fg3_s2a_df = pq.read_table(args.fg3_s2a).to_pandas()
    fg3_want = [c for c in ("ens50_entropy", "ens50_hybrid", "s2a_entropy", "s2a_hybrid") if c in fg3_s2a_df.columns]
    fg3_cols = MFS._merge_score_cols(sl_full, fg3_s2a_df, fg3_want)

    rx_signals, rx_s2a_keys, rx_shas = _load_ringexo_signals(
        sl_full, args.ringexo_s15, args.ringexo_s2a_parquet, args.ringexo_s2a_sha256,
    )

    sd_df = pq.read_table(args.subdag_s2a).to_pandas()
    assert len(sd_df) == len(sl_full), f"SubDAG row count mismatch: {len(sd_df)} vs {len(sl_full)}"
    sd_cols = MFS._merge_score_cols(
        sl_full, sd_df,
        ["s2a_entropy", "s2a_hybrid", "s2a_cosine", "ens50_entropy", "ens50_hybrid", "s1_entropy"],
    )

    signals: dict[str, np.ndarray] = {
        "g2_fiora": g2_fiora,
        "fg3_ens50_s2a_ent": fg3_cols["ens50_entropy"],
        "fg3_ens50_s2a_hyb": fg3_cols["ens50_hybrid"],
        **rx_signals,
        "sd_s2a_ent": sd_cols["s2a_entropy"],
        "sd_s2a_hyb": sd_cols["s2a_hybrid"],
        "sd_s2a_cos": sd_cols["s2a_cosine"],
        "sd_ens50_ent": sd_cols["ens50_entropy"],
        "sd_ens50_hyb": sd_cols["ens50_hybrid"],
        "sd_s1_ent": sd_cols["s1_entropy"],
    }

    # 1. Standalone Table
    _log("\n=== SECTION 1: Standalone Leak-Free Step-A MRR@25 Comparison ===")
    standalone: dict[str, Any] = {}
    solo_order = [
        "g2_fiora", "fg3_ens50_s2a_ent", "fg3_ens50_s2a_hyb",
        "rx_s15_ent", "rx_s15_nl_hyb", *rx_s2a_keys,
        "sd_s1_ent", "sd_s2a_ent", "sd_s2a_hyb", "sd_ens50_ent",
    ]
    for sk in solo_order:
        if sk not in signals:
            continue
        rr_s, _ = S1.compute_standalone_mrr(sl_eval, signals[sk], n_mol)
        row = {
            "enveda_168": round(float(rr_s[slices["enveda_168"]].mean()), 5),
            "enveda_non_nak": round(float(rr_s[slices["enveda_non_nak"]].mean()), 5),
            "enveda_has_na_k": round(float(rr_s[slices["enveda_has_na_k"]].mean()), 5),
            "enveda_formate": round(float(rr_s[slices["enveda_formate"]].mean()), 5),
            "timsbench_17": round(float(rr_s[slices["timsbench_17"]].mean()), 5),
            "public_np": round(float(rr_s[slices["public_np"]].mean()), 5),
            "gnps_timstof": round(float(rr_s[slices["gnps_timstof"]].mean()), 5),
            "dev04_all": round(float(rr_s.mean()), 5),
        }
        standalone[sk] = row
        _log(
            f"  [SOLO {sk:18s}] Env={row['enveda_168']:.5f} (nn={row['enveda_non_nak']:.5f} NaK={row['enveda_has_na_k']:.5f} FA={row['enveda_formate']:.5f}) "
            f"TB={row['timsbench_17']:.5f} PubNP={row['public_np']:.5f} GNPS={row['gnps_timstof']:.5f} All={row['dev04_all']:.5f}"
        )

    def _wvec(mask: np.ndarray, val: float) -> np.ndarray:
        return np.where(mask, float(val), 0.0)

    arm_reports: dict[str, Any] = {}
    arm_sps_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {"base_0501": (sp_base, cv2_base)}
    arm_pms_cache: dict[str, pd.DataFrame] = {"base_0501": pm_base}
    arm_rr_cache: dict[str, dict[str, np.ndarray]] = {"base_0501": rr_base}
    arm_pure_rr_cache: dict[str, np.ndarray] = {"base_0501": pure_rr_base}

    def _eval_arm(name: str, ch_specs: Sequence[tuple[np.ndarray, np.ndarray]], desc: str) -> dict[str, Any]:
        sp_c, cv2_c, bst = blend_gslot(ch_specs)
        rr_c, pm_c = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_c)
        ev_place = MFS._target_mol_place(pm_c)
        pure_rr_c, _ = S1.compute_standalone_mrr(sl_eval, cv2_c, n_mol)
        pure_quick = {
            sn: round(float(pure_rr_c[slices[sn]].mean() - pure_rr_base[slices[sn]].mean()), 5)
            for sn in ("enveda_168", "timsbench_17", "public_np", "gnps_timstof", "dev04_all")
        }
        st_cv2 = GSV._compute_enveda_stereo_suppression(sl_eval, cv2_c, slices["enveda_168"])

        d_env = float(rr_c["noref"][slices["enveda_168"]].mean() - rr_base["noref"][slices["enveda_168"]].mean())
        d_nn_env = float(rr_c["noref"][slices["enveda_non_nak"]].mean() - rr_base["noref"][slices["enveda_non_nak"]].mean())
        d_nak_env = float(rr_c["noref"][slices["enveda_has_na_k"]].mean() - rr_base["noref"][slices["enveda_has_na_k"]].mean())
        d_fa_env = float(rr_c["noref"][slices["enveda_formate"]].mean() - rr_base["noref"][slices["enveda_formate"]].mean())
        d_tb = float(rr_c["noref"][slices["timsbench_17"]].mean() - rr_base["noref"][slices["timsbench_17"]].mean())
        d_tb_tw = float(rr_c["twins"][slices["timsbench_17"]].mean() - rr_base["twins"][slices["timsbench_17"]].mean())
        d_pnp = float(rr_c["noref"][slices["public_np"]].mean() - rr_base["noref"][slices["public_np"]].mean())
        d_gnps = float(rr_c["noref"][slices["gnps_timstof"]].mean() - rr_base["noref"][slices["gnps_timstof"]].mean())
        d_pco = float(rr_c["noref"][slices["pubchem_only"]].mean() - rr_base["noref"][slices["pubchem_only"]].mean())
        d_all = float(rr_c["noref"].mean() - rr_base["noref"].mean())
        passes_hard = bool(d_env >= 0.0 and d_tb >= 0.0 and d_tb_tw >= 0.0)
        d_vs_s2 = float(rr_c["noref"].mean() - arm_rr_cache["slot2_live"]["noref"].mean()) if "slot2_live" in arm_rr_cache else 0.0

        rec: dict[str, Any] = {
            "description": desc,
            "blend_stats": bst,
            "passes_env_tb_nonneg": passes_hard,
            "ev_70f7877841ae4d90_places": ev_place,
            "enveda_stereo_suppression": st_cv2,
            "pure_spectral_cv2_quick_delta": pure_quick,
            "quick_noref_vs_base": {
                "enveda_168": round(d_env, 5),
                "enveda_non_nak": round(d_nn_env, 5),
                "enveda_has_na_k": round(d_nak_env, 5),
                "enveda_formate": round(d_fa_env, 5),
                "timsbench_17": round(d_tb, 5),
                "timsbench_twins": round(d_tb_tw, 5),
                "public_np": round(d_pnp, 5),
                "gnps_timstof": round(d_gnps, 5),
                "pubchem_only": round(d_pco, 5),
                "dev04_all": round(d_all, 5),
                "delta_dev04_vs_slot2": round(d_vs_s2, 5),
            },
        }
        arm_reports[name] = rec
        arm_sps_cache[name] = (sp_c, cv2_c)
        arm_pms_cache[name] = pm_c
        arm_rr_cache[name] = rr_c
        arm_pure_rr_cache[name] = pure_rr_c

        tag = "PASS" if passes_hard else "miss"
        ps_e, ps_t, ps_a = pure_quick["enveda_168"], pure_quick["timsbench_17"], pure_quick["dev04_all"]
        _log(
            f"  [{tag}] {name:48s} | Env={d_env:+.5f} (NaK={d_nak_env:+.5f}) TB={d_tb:+.5f} (pl={ev_place.get('noref')}) | "
            f"PubNP={d_pnp:+.5f} GNPS={d_gnps:+.5f} All={d_all:+.5f} (vsS2={d_vs_s2:+.5f}) | pure(E={ps_e:+.4f},T={ps_t:+.4f},A={ps_a:+.4f}) | stZ={st_cv2['decoy_stereo_minus_nonstereo_z']:+.4f}"
        )
        return rec

    # 2. Baseline: Slot #2 Live + Sweep 1 (1-var RingExo S1.5 -> RingExo S2A upgrade!)
    _log("\n=== SECTION 2: Slot #2 Live & Sweep 1 (1-Var `RingExo S1.5 -> RingExo S2A`, w=0.25..0.55) ===")
    _eval_arm(
        "slot2_live",
        [
            (signals["fg3_ens50_s2a_ent"], _wvec(amasks["non_nak"], 0.35)),
            (signals["rx_s15_ent"], _wvec(amasks["has_na_k"], 0.35)),
        ],
        "Slot #2 LIVE: glacier_slot non_nak=FG3_s2a_ent@0.35, has_na_k=RX_s15_ent@0.35",
    )

    rx_s1_sweep_keys = [k for k in ("rx_s2a_ent", "rx_s2a_hyb", "rx_s2a_nl_hyb", "rx_ens50_ent", "rx_ens50_hyb", "rx_ens50_nl_hyb") if k in signals]
    if not rx_s1_sweep_keys:
        rx_s1_sweep_keys = ["rx_s15_ent", "rx_s15_nl_hyb"]

    for rk in rx_s1_sweep_keys:
        for w_rx in (0.25, 0.35, 0.45, 0.55):
            if rk == "rx_s15_ent" and abs(w_rx - 0.35) < 1e-9:
                continue
            _eval_arm(
                f"sw1_{rk}_nak{w_rx:.2f}",
                [
                    (signals["fg3_ens50_s2a_ent"], _wvec(amasks["non_nak"], 0.35)),
                    (signals[rk], _wvec(amasks["has_na_k"], w_rx)),
                ],
                f"Sweep 1 (1-var Slot #2 upgrade): nn=FG3_s2a_ent@0.35, nak={rk}@{w_rx:.2f}",
            )

    # Pick strongest RingExo signal (preferring PASSing S2A arms on dev04_all, breaking ties by pure_Env & Enveda)
    s1_names = [n for n in arm_reports if n.startswith("sw1_")]
    s1_pass = [n for n in s1_names if arm_reports[n]["passes_env_tb_nonneg"]]
    best_sw1_name = max(
        (s1_pass or s1_names),
        key=lambda n: (
            arm_reports[n]["quick_noref_vs_base"]["dev04_all"],
            arm_reports[n]["quick_noref_vs_base"]["enveda_168"],
            arm_reports[n]["pure_spectral_cv2_quick_delta"]["enveda_168"],
        ),
    )
    # Extract winning RingExo key & weight from Sweep 1
    best_rx_key = next(rk for rk in sorted(rx_s1_sweep_keys, key=len, reverse=True) if best_sw1_name.startswith(f"sw1_{rk}_"))
    best_rx_w = float(best_sw1_name.rsplit("nak", 1)[1])
    # Also identify best solo vs ens50 RingExo S2A keys if both exist
    rx_solo_cand = [k for k in ("rx_s2a_ent", "rx_s2a_hyb", "rx_s2a_nl_hyb") if k in signals]
    rx_ens_cand = [k for k in ("rx_ens50_ent", "rx_ens50_hyb", "rx_ens50_nl_hyb") if k in signals]
    _log(f"  >> Sweep 1 best 1-var RingExo arm: {best_sw1_name} (key={best_rx_key}, w={best_rx_w:.2f})")

    # 3. Sweep 2: `has_na_k` = `RingExo S2A + SubDAG S2A solo_ent` (keeping `non_nak = FG3_s2a @ 0.35` 100% UNTOUCHED!)
    _log(f"\n=== SECTION 3: Sweep 2 — `has_na_k` = `{best_rx_key} + SubDAG S2A solo_ent` (`FG3@0.35` untouched!) ===")
    sw2_pairs = (
        (0.00, 0.35), (0.00, 0.45), (0.00, 0.50),
        (0.35, 0.10), (0.35, 0.15), (0.30, 0.15), (0.30, 0.20),
        (0.25, 0.15), (0.25, 0.25), (0.20, 0.25), (0.20, 0.30), (0.30, 0.30),
    )
    for w_rx, w_sd in sw2_pairs:
        specs = [(signals["fg3_ens50_s2a_ent"], _wvec(amasks["non_nak"], 0.35))]
        if w_rx > 0.0:
            specs.append((signals[best_rx_key], _wvec(amasks["has_na_k"], w_rx)))
        specs.append((signals["sd_s2a_ent"], _wvec(amasks["has_na_k"], w_sd)))
        _eval_arm(
            f"sw2_nak_rx{w_rx:.2f}_sdsoloent{w_sd:.2f}",
            specs,
            f"Sweep 2: nn=FG3@0.35 untouched, nak={best_rx_key}@{w_rx:.2f}+sd_s2a_ent@{w_sd:.2f}",
        )
    # Also test alternate RingExo S2A member (solo vs ens50) if available
    alt_rx_keys = [k for k in (rx_solo_cand[:1] + rx_ens_cand[:1]) if k != best_rx_key]
    for ark in alt_rx_keys:
        for w_rx, w_sd in ((0.35, 0.15), (0.30, 0.20), (0.25, 0.25)):
            specs = [
                (signals["fg3_ens50_s2a_ent"], _wvec(amasks["non_nak"], 0.35)),
                (signals[ark], _wvec(amasks["has_na_k"], w_rx)),
                (signals["sd_s2a_ent"], _wvec(amasks["has_na_k"], w_sd)),
            ]
            _eval_arm(
                f"sw2_nak_{ark}{w_rx:.2f}_sdent{w_sd:.2f}",
                specs,
                f"Sweep 2 alt: nn=FG3@0.35 untouched, nak={ark}@{w_rx:.2f}+sd_s2a_ent@{w_sd:.2f}",
            )

    # Pick best `has_na_k` recipe across Slot #2 / Sweep 1 / Sweep 2 to carry into Sweep 3
    nak_pool = ["slot2_live"] + [n for n in arm_reports if n.startswith(("sw1_", "sw2_"))]
    nak_pass = [n for n in nak_pool if arm_reports[n]["passes_env_tb_nonneg"]]
    best_nak_arm = max(
        (nak_pass or nak_pool),
        key=lambda n: (arm_reports[n]["quick_noref_vs_base"]["dev04_all"], arm_reports[n]["pure_spectral_cv2_quick_delta"]["enveda_168"]),
    )
    # Parse best Sweep-2 `(w_rx, w_sd)` for clean reuse
    sw2_pass = [n for n in arm_reports if n.startswith("sw2_nak_rx") and arm_reports[n]["passes_env_tb_nonneg"]]
    sw2_all = [n for n in arm_reports if n.startswith("sw2_nak_rx")]
    best_sw2_name = max((sw2_pass or sw2_all), key=lambda n: arm_reports[n]["quick_noref_vs_base"]["dev04_all"])
    _log(f"  >> Best Sweep 2 arm: {best_sw2_name} | Best overall nak-only arm: {best_nak_arm}")

    # 4. Sweep 3: Strong-`FG3` (`0.30..0.35`) `non_nak` + small additive `SubDAG S2A solo` (`0.05..0.15`) &/or `RingExo S2A` (`0.05..0.15`)!
    _log(f"\n=== SECTION 4: Sweep 3 — Strong-`FG3` (`0.30..0.35`) `non_nak` + Small Additive `SubDAG S2A` / `{best_rx_key}` ===")
    nak_options = [
        ("rxBest", best_rx_w, 0.00),
        ("rx30sd20", 0.30, 0.20),
        ("rx35sd15", 0.35, 0.15),
    ]
    for sd_k in ("sd_s2a_ent", "sd_s2a_hyb"):
        for w_fg, w_sd_nn, w_rx_nn in (
            (0.35, 0.05, 0.00),
            (0.35, 0.10, 0.00),
            (0.35, 0.15, 0.00),
            (0.30, 0.10, 0.00),
            (0.30, 0.15, 0.00),
            (0.35, 0.00, 0.05),
            (0.35, 0.00, 0.10),
            (0.30, 0.00, 0.10),
            (0.30, 0.00, 0.15),
            (0.35, 0.05, 0.05),
            (0.35, 0.10, 0.05),
            (0.30, 0.10, 0.05),
            (0.30, 0.10, 0.10),
            (0.30, 0.15, 0.10),
        ):
            if sd_k == "sd_s2a_hyb" and w_sd_nn == 0.0:
                continue  # already evaluated when w_sd_nn == 0
            for ntag, w_rx_nak, w_sd_nak in nak_options:
                if ntag != "rxBest" and (w_fg, w_sd_nn, w_rx_nn) not in (
                    (0.35, 0.10, 0.00), (0.30, 0.15, 0.00), (0.35, 0.00, 0.10), (0.30, 0.10, 0.10),
                ):
                    continue
                specs = [
                    (signals["fg3_ens50_s2a_ent"], _wvec(amasks["non_nak"], w_fg)),
                    (signals[best_rx_key], _wvec(amasks["non_nak"], w_rx_nn) + _wvec(amasks["has_na_k"], w_rx_nak)),
                    (signals[sd_k], _wvec(amasks["non_nak"], w_sd_nn) + _wvec(amasks["has_na_k"], w_sd_nak)),
                ]
                sd_tag = "sde" if sd_k == "sd_s2a_ent" else "sdh"
                _eval_arm(
                    f"sw3_{sd_tag}_f{w_fg:.2f}_s{w_sd_nn:.2f}_r{w_rx_nn:.2f}_{ntag}",
                    specs,
                    f"Sweep 3 ({sd_k}): nn=FG3@{w_fg}+SD@{w_sd_nn}+{best_rx_key}@{w_rx_nn}, nak={best_rx_key}@{w_rx_nak}+SD@{w_sd_nak}",
                )

    # 5. Sweep 4: Strict Nested 5-Fold OOF on Strong-FG3 + RingExo-S2A + SubDAG-S2A-solo Grids
    _log("\n=== SECTION 5: Sweep 4 — Strict Nested 5-Fold OOF Selection Inside `glacier_slot` ===")
    oof_configs = [
        (
            "oof_sw1_rx_only",
            "sd_s2a_ent",
            [
                ("slot2_rx15", 0.35, 0.00, 0.00, 0.35, 0.00, "rx_s15_ent"),
                ("r25", 0.35, 0.00, 0.00, 0.25, 0.00, best_rx_key),
                ("r35", 0.35, 0.00, 0.00, 0.35, 0.00, best_rx_key),
                ("r45", 0.35, 0.00, 0.00, 0.45, 0.00, best_rx_key),
                ("r55", 0.35, 0.00, 0.00, 0.55, 0.00, best_rx_key),
            ],
        ),
        (
            "oof_sw2_nak_rx_sdsolo",
            "sd_s2a_ent",
            [
                ("rBest", 0.35, 0.00, 0.00, best_rx_w, 0.00, best_rx_key),
                ("n1", 0.35, 0.00, 0.00, 0.35, 0.15, best_rx_key),
                ("n2", 0.35, 0.00, 0.00, 0.30, 0.20, best_rx_key),
                ("n3", 0.35, 0.00, 0.00, 0.25, 0.25, best_rx_key),
                ("n4", 0.35, 0.00, 0.00, 0.20, 0.30, best_rx_key),
                ("n5", 0.35, 0.00, 0.00, 0.00, 0.45, best_rx_key),
            ],
        ),
        (
            "oof_sw3_strongFG3_3fam_sde",
            "sd_s2a_ent",
            [
                ("rBest", 0.35, 0.00, 0.00, best_rx_w, 0.00, best_rx_key),
                ("s1", 0.35, 0.10, 0.00, best_rx_w, 0.00, best_rx_key),
                ("s2", 0.30, 0.15, 0.00, best_rx_w, 0.00, best_rx_key),
                ("s3", 0.35, 0.00, 0.10, best_rx_w, 0.00, best_rx_key),
                ("s4", 0.30, 0.10, 0.10, best_rx_w, 0.00, best_rx_key),
                ("s5", 0.30, 0.10, 0.10, 0.30, 0.20, best_rx_key),
                ("s6", 0.35, 0.10, 0.00, 0.35, 0.15, best_rx_key),
            ],
        ),
        (
            "oof_sw3_strongFG3_3fam_sdh",
            "sd_s2a_hyb",
            [
                ("rBest", 0.35, 0.00, 0.00, best_rx_w, 0.00, best_rx_key),
                ("s1", 0.35, 0.10, 0.00, best_rx_w, 0.00, best_rx_key),
                ("s2", 0.30, 0.15, 0.00, best_rx_w, 0.00, best_rx_key),
                ("s3", 0.35, 0.00, 0.10, best_rx_w, 0.00, best_rx_key),
                ("s4", 0.30, 0.10, 0.10, best_rx_w, 0.00, best_rx_key),
                ("s5", 0.30, 0.10, 0.10, 0.30, 0.20, best_rx_key),
            ],
        ),
    ]
    oof_names: list[str] = []
    for oof_name, sd_k, grid in oof_configs:
        pre_rr: dict[str, np.ndarray] = {}
        by_tag = {}
        for pt in grid:
            tg, w_fg, w_sd_nn, w_rx_nn, w_rx_nak, w_sd_nak, rk_pt = pt
            by_tag[tg] = pt
            specs = [
                (signals["fg3_ens50_s2a_ent"], _wvec(amasks["non_nak"], w_fg)),
                (signals[rk_pt], _wvec(amasks["non_nak"], w_rx_nn) + _wvec(amasks["has_na_k"], w_rx_nak)),
                (signals[sd_k], _wvec(amasks["non_nak"], w_sd_nn) + _wvec(amasks["has_na_k"], w_sd_nak)),
            ]
            sp_g, _, _ = blend_gslot(specs)
            rr_g, _ = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_g)
            pre_rr[tg] = rr_g["noref"]

        # Build fold-switched OOF weight vectors (handling rx_s15_ent vs best_rx_key cleanly)
        w_fg_oof = np.zeros(n_mol, dtype=np.float64)
        w_rx15_oof = np.zeros(n_mol, dtype=np.float64)
        w_rxb_oof = np.zeros(n_mol, dtype=np.float64)
        w_sd_oof = np.zeros(n_mol, dtype=np.float64)
        fpicks: dict[str, Any] = {}
        for f in DEV_FOLDS:
            fs = str(f)
            tr, te = folds != fs, folds == fs
            best_tg = max(by_tag.keys(), key=lambda t: float(pre_rr[t][tr].mean()))
            _, w_fg, w_sd_nn, w_rx_nn, w_rx_nak, w_sd_nak, rk_pt = by_tag[best_tg]
            fpicks[f"fold_{fs}"] = {"tag": best_tg, "rx_key": rk_pt, "weights": [w_fg, w_sd_nn, w_rx_nn, w_rx_nak, w_sd_nak]}
            w_fg_oof[te] = np.where(amasks["non_nak"][te], w_fg, 0.0)
            rx_vec = np.where(amasks["non_nak"][te], w_rx_nn, 0.0) + np.where(amasks["has_na_k"][te], w_rx_nak, 0.0)
            if rk_pt == "rx_s15_ent" and best_rx_key != "rx_s15_ent":
                w_rx15_oof[te] = rx_vec
            else:
                w_rxb_oof[te] = rx_vec
            w_sd_oof[te] = np.where(amasks["non_nak"][te], w_sd_nn, 0.0) + np.where(amasks["has_na_k"][te], w_sd_nak, 0.0)

        oof_specs = [
            (signals["fg3_ens50_s2a_ent"], w_fg_oof),
            (signals[best_rx_key], w_rxb_oof),
            (signals[sd_k], w_sd_oof),
        ]
        if float(w_rx15_oof.sum()) > 0.0:
            oof_specs.append((signals["rx_s15_ent"], w_rx15_oof))
        rec_o = _eval_arm(
            oof_name,
            oof_specs,
            f"Nested 5-fold OOF ({sd_k}): picks={ {k: v['tag'] for k, v in fpicks.items()} }",
        )
        rec_o["fold_picks"] = fpicks
        oof_names.append(oof_name)

    # 6. Select Crisp Finalist Shortlist for `judge.py` (`10k` boot) & Coupled `boardsim_ac`
    def _pick_top(names: Sequence[str], k: int = 1, require_pass: bool = True) -> list[str]:
        pool = [n for n in names if (not require_pass or arm_reports[n]["passes_env_tb_nonneg"])]
        if not pool:
            pool = list(names)
        pool.sort(
            key=lambda n: (
                arm_reports[n]["quick_noref_vs_base"]["dev04_all"],
                arm_reports[n]["quick_noref_vs_base"]["enveda_168"],
                arm_reports[n]["pure_spectral_cv2_quick_delta"]["enveda_168"],
            ),
            reverse=True,
        )
        return pool[:k]

    finalists: list[str] = ["slot2_live"]

    def _add_fin(nms: Sequence[str]) -> None:
        for nm in nms:
            if nm in arm_reports and nm not in finalists:
                finalists.append(nm)

    # Best Sweep 1 overall + best solo vs ens50 RingExo S2A
    _add_fin([best_sw1_name])
    if rx_solo_cand:
        _add_fin(_pick_top([n for n in s1_names if any(n.startswith(f"sw1_{rk}_") for rk in rx_solo_cand)], 1))
    if rx_ens_cand:
        _add_fin(_pick_top([n for n in s1_names if any(n.startswith(f"sw1_{rk}_") for rk in rx_ens_cand)], 1))

    # Best Sweep 2 (`has_na_k = RX_S2A + SubDAG_s2a_solo_ent`, FG3@0.35 untouched!)
    _add_fin(_pick_top([n for n in arm_reports if n.startswith("sw2_nak_rx") and "_rx0.00_" not in n], 2))
    _add_fin(_pick_top([n for n in arm_reports if n.startswith("sw2_nak_rx0.00_")], 1))

    # Best Sweep 3 (strong FG3 0.30..0.35 + small additive SubDAG/RingExo)
    _add_fin(_pick_top([n for n in arm_reports if n.startswith("sw3_sde_")], 2))
    _add_fin(_pick_top([n for n in arm_reports if n.startswith("sw3_sdh_")], 1))
    _add_fin(_pick_top([n for n in arm_reports if n.startswith("sw3_") and "_s0.00_" in n], 1))

    # All OOF arms
    _add_fin(oof_names)

    _log(f"\n=== SECTION 6: Full `n_boot={args.n_boot}` Paired CIs & Official `judge.py` ({len(finalists)} Finalists) ===")
    cube_dir = INPUTS / "dev04_cube"
    cube_manifest = json.loads((cube_dir / "manifest.json").read_text(encoding="utf-8"))
    wave_d_pm = J._load_frozen_baseline(cube_dir, cube_manifest, "wave_d_s4_t1a")
    if wave_d_pm is None:
        _, mols_c, base_c, chans_c = DC.load_cube(cube_dir)
        wave_d_pm = J.score_arrangement_on_cube(
            mols_c, base_c, chans_c, J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir),
            tier="dev04", cube_dir=cube_dir,
        )
    judge_reports: dict[str, Any] = {}
    finalist_detailed: dict[str, Any] = {}
    for nm in finalists:
        rr_c = arm_rr_cache[nm]
        pm_c = arm_pms_cache[nm]
        det = {
            "vs_base_0501": MFS._summarize_vs_ref(rr_c, rr_base, slices, args.n_boot),
            "vs_slot2_live": MFS._summarize_vs_ref(rr_c, arm_rr_cache["slot2_live"], slices, args.n_boot) if nm != "slot2_live" else None,
            "pure_vs_base_0501": GSV._compute_pure_spectral_mrr(sl_eval, arm_sps_cache[nm][1], pure_rr_base, slices, n_mol, args.n_boot)[1],
            "pure_vs_slot2_live": (
                GSV._compute_pure_spectral_mrr(sl_eval, arm_sps_cache[nm][1], arm_pure_rr_cache["slot2_live"], slices, n_mol, args.n_boot)[1]
                if nm != "slot2_live" else None
            ),
        }
        j_wd = _judge_in_memory(mols, wave_d_pm, pm_c, n_boot=args.n_boot)
        j_b0 = _judge_in_memory(mols, pm_base, pm_c, n_boot=args.n_boot)
        j_s2 = _judge_in_memory(mols, arm_pms_cache["slot2_live"], pm_c, n_boot=args.n_boot) if nm != "slot2_live" else None
        judge_reports[nm] = {"vs_wave_d_s4_t1a": j_wd, "vs_base_0501": j_b0, "vs_slot2_live": j_s2}
        finalist_detailed[nm] = det

        s2_str = ""
        if j_s2 is not None:
            d_s2 = j_s2["dev_0_4"]["diff"]
            lo_s2, hi_s2 = j_s2["dev_0_4"]["ci95"]
            s2_str = f" | vsSlot2={j_s2['verdict']:12s} (dev04={d_s2:+.5f} [{lo_s2:+.5f},{hi_s2:+.5f}], Env={j_s2['enveda_0_4']['diff']:+.5f}, TB={j_s2['timsbench']['diff']:+.5f})"
        b0_d = j_b0["dev_0_4"]
        b0_np = j_b0["np_0_4"]
        _log(
            f"  [JUDGE] {nm:48s} | vsWD={j_wd['verdict']:4s} vsB0={j_b0['verdict']:12s} (dev04={b0_d['diff']:+.5f} [{b0_d['ci95'][0]:+.5f},{b0_d['ci95'][1]:+.5f}], NP04={b0_np['diff']:+.5f}){s2_str}"
        )

    def _save_payload(bs_obj: dict[str, Any]) -> None:
        payload = {
            "schema": "w36a_mega_s2_glacier_slot/v2",
            "elapsed_s": round(time.monotonic() - t0, 1),
            "inputs": {
                "fg3_s2a": str(args.fg3_s2a),
                "fg3_s2a_sha256": fg3_s2a_sha,
                "subdag_s2a": str(args.subdag_s2a),
                "subdag_s2a_sha256": sd_sha,
                "ringexo_s15": str(args.ringexo_s15),
                "ringexo_s2a_parquet": str(args.ringexo_s2a_parquet) if args.ringexo_s2a_parquet else None,
                "best_rx_key": best_rx_key,
                "best_rx_w": best_rx_w,
                **rx_shas,
            },
            "base_0501": {
                "pure_spectral_cv2": pure_sum_base,
                "enveda_stereo_suppression": stereo_base_cv2,
            },
            "standalone_mrr25": standalone,
            "arms": arm_reports,
            "finalists": finalists,
            "finalist_detailed_ci": finalist_detailed,
            "judge_reports": judge_reports,
            "boardsim_ac": bs_obj,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out_json.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(args.out_json)

    _save_payload({})
    _log(f"Saved pre-boardsim checkpoint to {args.out_json}")

    # 7. Coupled `boardsim_ac dev_2_3` (`In-DB`, `w20c 5b`, AND `w30a U3_B2_bio + C1`)
    boardsim_report: dict[str, Any] = {}
    if not args.skip_boardsim:
        bs_arms = ["base_0501"] + finalists[: max(1, int(args.max_bs_arms))]
        for must in ("oof_sw1_rx_only", "oof_sw2_nak_rx_sdsolo", "oof_sw3_strongFG3_3fam_sde"):
            if must in finalists and must not in bs_arms:
                bs_arms.append(must)
        _log(f"\n=== SECTION 7: Coupled `boardsim_ac dev_2_3` ({len(bs_arms)} arms: In-DB + w20c + w30a) ===")
        boardsim_report = _run_boardsim_w20c_and_w30a(
            ctx,
            {k: arm_sps_cache[k] for k in bs_arms},
            n_boot=args.n_boot,
            ref_names=("slot2_live",),
        )
        _log("\n--- BOARDSIM SUMMARY TABLE (In-DB | w20c 5b KEEP1 | w30a U3_B2_bio KEEP1) ---")
        for nm in bs_arms:
            idb = boardsim_report["in_db"][nm]
            w30 = boardsim_report["stacked_w30a_u3b2_c1_keep1_r2r3_t30"][nm]
            w20 = boardsim_report.get("stacked_w20c_5b_keep1_r2r3_t30", {}).get(nm)
            s2_idb = f" vsS2={idb['vs_slot2_live']['m7_delta']:+.5f}[{idb['vs_slot2_live']['m7_ci95'][0]:+.5f},{idb['vs_slot2_live']['m7_ci95'][1]:+.5f}]" if "vs_slot2_live" in idb else ""
            w20_s = f" | w20c={w20['m7_canon']:.5f}(p2={w20['probe2_honest_m7']:.5f},H1={w20['H_top1_own_placement']:.1f})" if w20 else ""
            d3a = idb["by_stratum_delta"].get("Class3A_1hop", idb["by_stratum_delta"].get("Class3A_isomer", 0.0))
            _log(
                f"  {nm:48s} | InDB={idb['m7_canon']:.5f}({idb['m7_delta_vs_base0501']:+.5f}){s2_idb} "
                f"[C1={idb['by_stratum_delta'].get('Class1_twins',0.0):+.5f} C2A={idb['by_stratum_delta'].get('Class2A_coconut',0.0):+.5f} "
                f"C2B={idb['by_stratum_delta'].get('Class2B_unannot',0.0):+.5f} C3A={d3a:+.5f}]"
                f"{w20_s} | w30a={w30['m7_canon']:.5f}(p2={w30['probe2_honest_m7']:.5f},H1={w30['H_top1_own_placement']:.1f})"
            )

    _save_payload(boardsim_report)
    _log(f"\nDONE in {time.monotonic() - t0:.1f}s -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
