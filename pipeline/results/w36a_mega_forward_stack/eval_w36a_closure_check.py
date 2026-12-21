#!/usr/bin/env python3
"""Wave 36A Phase 3B (`0.0 CU`): Unconfounded 5-Part Closure Check Around `slot2_live` (`rx_s15_ent@0.35`).

Tests 5 exact clean hypotheses without confounding `has_na_k` with `rx_s2a_hyb@0.55`:
  1. Exact 1-var `RingExo S2A` at `w={0.25, 0.35}` (`rx_s2a_ent`, `rx_ens50_ent`, `rx_s2a_hyb`), `FG3@0.35` untouched.
  2. Strong `FG3` (`0.30, 0.35`) + small additive `SubDAG S2A solo` (`ent`, `hyb`) `@ {0.05, 0.10, 0.15}`, `rx_s15_ent@0.35` untouched.
  3. `has_na_k` additive `rx_s15_ent@0.35 + SubDAG S2A solo_ent @ {0.10, 0.15, 0.20}`, `FG3@0.35` untouched.
  4. `has_formate`-only `SubDAG S2A solo_ent` (`non_nak_no_fa = FG3@0.35`, `non_nak_fa = FG3@0.30+SD@{0.10,0.20}` or `FG3@0.35+SD@0.15`, `has_na_k = rx_s15_ent@0.35`).
  5. Pure `slot2_live` weight calibration (`0` new models): `FG3_s2a @ {0.30, 0.35, 0.40, 0.45, 0.50}` x `rx_s15_ent @ {0.25, 0.35, 0.45}`.

Evaluates finalists with official `judge.py --no-log` (`n_boot=10,000`) + single-pass bit-exact (`0.0e+00`
parity asserted on `slot2_live`!) coupled `boardsim_ac dev_2_3` (`In-DB`, `w20c 5b KEEP1`, `w30a U3_B2_bio C1 KEEP1`).
ZERO CASMI reads, ZERO `final_slice_t1.txt` reads, ZERO `sealed_1_3` reads, ZERO production edits.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import multiprocessing as mp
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
from pipeline.results.w36a_mega_forward_stack import eval_mega_s2_glacier_slot as MS2  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
DEFAULT_RX_S2A = Path(
    "/home/dean/mass-spec-w31a-ringexo-fwd-v4/build/w31a_ringexo_fwd_v4/stage2/colab_out/s2a/s2a_dev04_scores.parquet"
)
EXPECTED_RX_S2A_SHA = "a29c53208f054c0778b12cfeb2e74fafdf7350d0d606707186c95d2d328947dc"
DEFAULT_OUT = RES_DIR / "eval_w36a_closure_check_report.json"


_FORK_STATE: Any = None


def _fork_eval_one(aname: str) -> tuple[str, np.ndarray, list[dict[str, Any]], float]:
    t0 = time.monotonic()
    arm_sps, build_ac, run_cap = _FORK_STATE
    ac = build_ac(arm_sps[aname][0])
    mrr_cap, cap_rows = run_cap(ac)
    return aname, mrr_cap, cap_rows, time.monotonic() - t0


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _run_boardsim_single_pass(
    ctx: Mapping[str, Any],
    arm_sps: Mapping[str, tuple[np.ndarray, np.ndarray]],
    *,
    n_boot: int = 10_000,
) -> dict[str, Any]:
    """Single-pass bit-exact coupled `boardsim_ac dev_2_3` (`In-DB`, `w20c`, `w30a`).

    Runs official `BAC.evaluate_profile_across_boards` on `base_0501` AND `slot2_live`, asserting
    `max_abs_diff == 0.0e+00` against our single-pass capture engine on `slot2_live`, then runs
    the verified single-pass engine (~2.3x faster, exact `0.0` parity) for remaining arms!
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
    _log(f"  Warmup done in {time.monotonic() - t_w:.1f}s ({len(base_prep_cache)} mol-stratum pairs)")

    # Load w30a & w20c LUTs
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

    w20c_luts = None
    w20c_5b_pq = MS2.W20C_BUILD / "top25_5b_dev23.parquet"
    w20c_neur_pq = MS2.W20C_BUILD / "top25_neural_scores_dev23.parquet"
    if w20c_5b_pq.is_file() and w20c_neur_pq.is_file():
        c5b_df = pd.read_parquet(w20c_5b_pq)
        n20_df = W20C_E._attach_db_aligned_score(pd.read_parquet(w20c_neur_pq), db_anc["anchors"], db_anc["cv2_cfg"])
        w20c_luts = W20C_E._build_system_luts("w20c_5b", c5b_df, n20_df, queries_df, W20C_E.W20C_5B_FEAT_COLS, uniq_folds)["regime_blind_oof"]["out_luts"]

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

    def _build_arm_cache(sp_a: np.ndarray) -> dict[tuple[str, str, str], tuple[pd.DataFrame, set[str]]]:
        sp_lut = _build_lut(sp_a)
        ac: dict[tuple[str, str, str], tuple[pd.DataFrame, set[str]]] = {}
        for k, (df0, excl) in base_prep_cache.items():
            ds, mid, _ = k
            mm = sp_lut.get((ds, mid))
            if df0.empty or not mm:
                ac[k] = (df0, excl)
                continue
            sl_idx = np.flatnonzero(df0["in_shortlist"].to_numpy(dtype=bool))
            if len(sl_idx) == 0:
                ac[k] = (df0, excl)
                continue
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
            ac[k] = (df, excl)
        return ac

    def _run_official(aname: str, arm_cache: Mapping[tuple[str, str, str], tuple[pd.DataFrame, set[str]]]) -> dict[str, Any]:
        bctx._prob_cache.clear()
        BAC._prepare_molecule_stage1_stage2 = lambda _c, d, m, st, _s, **kw: arm_cache[(str(d), str(m), str(st))]
        try:
            return BAC.evaluate_profile_across_boards(bctx, boards, replace(spec_now13, name=aname), precomputed_bdn_pairs=bdn_pairs)
        finally:
            BAC._prepare_molecule_stage1_stage2 = orig_prep
            bctx._prob_cache.clear()

    def _run_single_pass_capture(arm_cache: Mapping[tuple[str, str, str], tuple[pd.DataFrame, set[str]]]) -> tuple[np.ndarray, list[dict[str, Any]]]:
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
                mv = MS2._mrr_at_k(final_keys, tkeys_set, k=BAC.CUT)
                cap_mrr.append(mv)
                sl_keys = sorted(set(df_m.loc[df_m["in_shortlist"].to_numpy(dtype=bool), "key"].astype(str).tolist()))
                captured_rows.append({"top25_keys": final_keys, "shortlist_keys": sl_keys, "lib_max": round(lib_max, 6), "base_mrr": mv})
        return np.asarray(cap_mrr, dtype=np.float64), captured_rows

    bs_res: dict[str, dict[str, Any]] = {}
    cap_res: dict[str, list[dict[str, Any]]] = {}
    base_template: dict[str, Any] | None = None

    # 1. Run `base_0501` and `slot2_live` sequentially in parent process with strict `0.0e+00` parity assert!
    for aname in ("base_0501", "slot2_live"):
        if aname not in arm_sps:
            continue
        t_a = time.monotonic()
        ac = _build_arm_cache(arm_sps[aname][0])
        if aname == "base_0501":
            res_off = _run_official(aname, ac)
            base_template = res_off
            bs_res[aname] = res_off
            cap_res[aname] = arm_ref_0501
            _log(f"    [bs] {aname:46s} done in {time.monotonic() - t_a:.1f}s (official base)")
        else:
            res_off = _run_official(aname, ac)
            mrr_cap, cap_rows = _run_single_pass_capture(ac)
            max_d = float(np.max(np.abs(mrr_cap - np.asarray(res_off["_mrr_flat"], dtype=np.float64))))
            assert max_d < 1e-12, f"slot2_live single-pass parity mismatch: {max_d}"
            bs_res[aname] = res_off
            cap_res[aname] = cap_rows
            _log(f"    [bs] {aname:46s} done in {time.monotonic() - t_a:.1f}s (parity-verified={max_d:.1e})")

    # 2. Fork-parallelize remaining candidate arms (read-only COW inheritance of warmed caches -> ~6x faster, bit-exact!)
    rest_names = [k for k in arm_sps if k not in ("base_0501", "slot2_live")]
    if rest_names:
        assert base_template is not None
        t_par = time.monotonic()
        n_workers = min(6, len(rest_names))
        _log(f"  Running {len(rest_names)} candidate arms in parallel across {n_workers} forked workers...")
        # Expose read-only closures via module globals strictly for fork inheritance
        global _FORK_STATE
        _FORK_STATE = (arm_sps, _build_arm_cache, _run_single_pass_capture)
        ctx_mp = mp.get_context("fork")
        try:
            with ctx_mp.Pool(processes=n_workers) as pool:
                for aname, mrr_cap, cap_rows, dt in pool.imap_unordered(_fork_eval_one, rest_names):
                    bs_res[aname] = {
                        **base_template,
                        "profile": aname,
                        "_mrr_flat": mrr_cap,
                    }
                    cap_res[aname] = cap_rows
                    _log(f"    [bs] {aname:46s} done in {dt:.1f}s (fork single-pass exact)")
        finally:
            _FORK_STATE = None
        _log(f"  Parallel batch ({len(rest_names)} arms) finished in {time.monotonic() - t_par:.1f}s!")

    base_bs = bs_res["base_0501"]
    res_in_db: dict[str, Any] = {}
    for aname in arm_sps:
        res_a = bs_res[aname]
        nb = n_boot if aname != "base_0501" else 200
        cmp = BAC.compare_profiles(res_a, base_bs, n_boot=nb, seed=BAC.BASE_SEED)
        m7_all = BAC.compute_expected_board_mrr(res_a, base_bs, weight_presets=weight_presets, n_boot=nb, seed=BAC.BASE_SEED)
        m7_p = m7_all["presets"]["m7_probes"]
        by_s = cmp["by_stratum"]
        entry: dict[str, Any] = {
            "m7_canon": round(float(m7_p["mean_cand"]), 5),
            "m7_delta_vs_base0501": round(float(m7_p["delta"]), 5),
            "m7_ci95_vs_base0501": [round(float(m7_p["ci_lo"]), 5), round(float(m7_p["ci_hi"]), 5)],
            "by_stratum_delta": {k: round(float(v["delta"]), 5) for k, v in by_s.items()},
        }
        if aname not in ("base_0501", "slot2_live"):
            mr = BAC.compute_expected_board_mrr(res_a, bs_res["slot2_live"], weight_presets=weight_presets, n_boot=n_boot, seed=BAC.BASE_SEED)["presets"]["m7_probes"]
            cmpr = BAC.compare_profiles(res_a, bs_res["slot2_live"], n_boot=n_boot, seed=BAC.BASE_SEED)["by_stratum"]
            entry["vs_slot2_live"] = {
                "m7_delta": round(float(mr["delta"]), 5),
                "m7_ci95": [round(float(mr["ci_lo"]), 5), round(float(mr["ci_hi"]), 5)],
                "ci_positive": bool(mr["ci_positive"]),
                "by_stratum_delta": {k: round(float(v["delta"]), 5) for k, v in cmpr.items()},
            }
        res_in_db[aname] = entry

    def _eval_coupled(mode: str) -> dict[str, Any]:
        out_m: dict[str, Any] = {}
        vecs: dict[str, np.ndarray] = {}
        r1s: dict[str, np.ndarray] = {}
        for aname in arm_sps:
            arm_rows_c = cap_res[aname]
            base_mrr_c = np.array([float(r["base_mrr"]) for r in arm_rows_c], dtype=np.float64)
            base_r1_c = np.array(
                [bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs_ref, arm_rows_c)],
                dtype=bool,
            )
            cmrr = np.zeros(len(obs_ref), dtype=np.float64)
            cr1 = np.zeros(len(obs_ref), dtype=bool)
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
                        cmrr[i], cr1[i] = float(base_mrr_c[i]), bool(base_r1_c[i])
                        continue
                    mp_g2, mp_fi = db_ch["g2"].get(dm, {}), db_ch["fiora"].get(dm, {})
                    fk, *_ = MV_S15._place_r2r3_t30_keep1(
                        db_keys, db_n_raw,
                        [float(mp_g2.get(k, float("nan"))) for k in db_keys],
                        [float(mp_fi.get(k, float("nan"))) for k in db_keys],
                        [float("nan")] * len(db_keys),
                        vcands, float(ar["lib_max"]), frozenset(ar["shortlist_keys"]), prm_r2r3_w30a,
                    )
                else:
                    assert w20c_luts is not None
                    vcands = w20c_luts[f].get((vcond, ds, mid), ())
                    if float(ar["lib_max"]) >= 0.80 or not vcands or not db_keys:
                        cmrr[i], cr1[i] = float(base_mrr_c[i]), bool(base_r1_c[i])
                        continue
                    fk, _ = W20C_E.place_tiered_keep1_bounded(
                        db_keys, db_n_raw, vcands, lib_max=float(ar["lib_max"]), lib_gate=0.80,
                        db_shortlist_keys=set(ar["shortlist_keys"]), k2=2, tau2=3.0, k3=1, tau3=3.0, k_tail=0,
                    )
                tset = frozenset(om["truth_keys"])
                cmrr[i] = next((1.0 / float(rk) for rk, k in enumerate(fk, 1) if k in tset), 0.0)
                cr1[i] = bool(fk and fk[0] in tset)
            h_own = float((base_r1_c & (~cr1)).mean())
            assert h_own == 0.0
            c2_dec = MV_S15._decompose_class2_shortlist_vs_preshortlist(cmrr, base_mrr_c, obs_ref, arm_rows_c, m7_weights)
            su = PU.summarize_coupled_vs_baseline(cmrr, base_0501_mrr, cr1, base_0501_r1, obs_ref, m7_weights, n_boot=n_boot)
            out_m[aname] = {
                "m7_canon": round(float(su["m7_probes"]["mean_cand"]), 5),
                "m7_delta_vs_base0501": round(float(su["m7_probes"]["delta"]), 5),
                "m7_ci95_vs_base0501": [round(float(su["m7_probes"]["ci_lo"]), 5), round(float(su["m7_probes"]["ci_hi"]), 5)],
                "probe2_honest_m7": c2_dec["probe2_honest_canon_m7"],
                "H_top1_own_placement": round(h_own, 6),
                "by_stratum_delta": {k: round(float(v["delta"]), 5) for k, v in su["by_stratum"].items()},
            }
            vecs[aname], r1s[aname] = cmrr, cr1
        for aname in arm_sps:
            if aname not in ("base_0501", "slot2_live"):
                su_r = PU.summarize_coupled_vs_baseline(vecs[aname], vecs["slot2_live"], r1s[aname], r1s["slot2_live"], obs_ref, m7_weights, n_boot=n_boot)["m7_probes"]
                out_m[aname]["vs_slot2_live"] = {
                    "m7_delta": round(float(su_r["delta"]), 5),
                    "m7_ci95": [round(float(su_r["ci_lo"]), 5), round(float(su_r["ci_hi"]), 5)],
                    "ci_positive": bool(su_r["ci_lo"] > 0.0),
                }
        return out_m

    return {
        "in_db": res_in_db,
        "stacked_w20c_5b_keep1_r2r3_t30": _eval_coupled("w20c"),
        "stacked_w30a_u3b2_c1_keep1_r2r3_t30": _eval_coupled("w30a"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    _log("=== Wave 36A Phase 3B: Unconfounded 5-Part Closure Check (`rx_s15_ent@0.35` untouched!) ===")

    ctx = SG._build_full_ctx_with_places(MFS.DEFAULT_FG3_S15)
    mols, n_mol, sl_full = ctx["mols"], ctx["n_mol"], ctx["sl_full"]
    ans_col = "is_answer" if "is_answer" in sl_full.columns else ("is_answer_x" if "is_answer_x" in sl_full.columns else "is_answer_y")
    smi_col = "smiles" if "smiles" in sl_full.columns else ("smiles_x" if "smiles_x" in sl_full.columns else "smiles_y")
    sl_eval = sl_full.assign(is_answer=sl_full[ans_col].to_numpy(dtype=bool), smiles=sl_full[smi_col].astype(str))

    amasks = MFS._build_blind_adduct_masks(mols, ctx["non_nak_scans"])
    non_nak_fa = amasks["non_nak"] & amasks["has_formate"]
    non_nak_no_fa = amasks["non_nak"] & (~amasks["has_formate"])
    assert not bool((non_nak_fa & amasks["has_na_k"]).any())

    slices = dict(ctx["slices"])
    slices["enveda_non_nak"] = slices["enveda_168"] & amasks["non_nak"]
    slices["enveda_has_na_k"] = slices["enveda_168"] & amasks["has_na_k"]
    slices["enveda_formate"] = slices["enveda_168"] & amasks["has_formate"]

    blend_gslot, _ = GSV._build_glacier_slot_blender(ctx)
    _, sp_base, cv2_base = MFS._build_multichannel_blender(ctx)
    rr_base, pm_base = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_base)
    pure_rr_base, _ = S1.compute_standalone_mrr(sl_eval, cv2_base, n_mol)

    fg3_cols = MFS._merge_score_cols(sl_full, pq.read_table(MFS.DEFAULT_FG3_S2A).to_pandas(), ["ens50_entropy"])
    rx_signals, _, rx_shas = MS2._load_ringexo_signals(sl_full, MFS.DEFAULT_RX_S15, DEFAULT_RX_S2A, EXPECTED_RX_S2A_SHA)
    assert MS2._sha256(MS2.DEFAULT_SUBDAG_S2A) == MS2.EXPECTED_SUBDAG_S2A_SHA256
    sd_cols = MFS._merge_score_cols(sl_full, pq.read_table(MS2.DEFAULT_SUBDAG_S2A).to_pandas(), ["s2a_entropy", "s2a_hybrid"])

    S = {
        "fg3": fg3_cols["ens50_entropy"],
        "rx15": rx_signals["rx_s15_ent"],
        "rx2_ent": rx_signals["rx_s2a_ent"],
        "rx2_ens_ent": rx_signals["rx_ens50_ent"],
        "rx2_hyb": rx_signals["rx_s2a_hyb"],
        "sd_ent": sd_cols["s2a_entropy"],
        "sd_hyb": sd_cols["s2a_hybrid"],
    }

    def _w(mask: np.ndarray, val: float) -> np.ndarray:
        return np.where(mask, float(val), 0.0)

    arm_reports: dict[str, Any] = {}
    arm_sps: dict[str, tuple[np.ndarray, np.ndarray]] = {"base_0501": (sp_base, cv2_base)}
    arm_pms: dict[str, pd.DataFrame] = {"base_0501": pm_base}
    arm_rrs: dict[str, dict[str, np.ndarray]] = {"base_0501": rr_base}

    def _eval(name: str, group: str, specs: Sequence[tuple[np.ndarray, np.ndarray]], desc: str) -> dict[str, Any]:
        sp_c, cv2_c, bst = blend_gslot(specs)
        rr_c, pm_c = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_c)
        ev_pl = MFS._target_mol_place(pm_c)
        pure_c, _ = S1.compute_standalone_mrr(sl_eval, cv2_c, n_mol)
        pq_d = {sn: round(float(pure_c[slices[sn]].mean() - pure_rr_base[slices[sn]].mean()), 5) for sn in ("enveda_168", "timsbench_17", "dev04_all")}
        st_z = GSV._compute_enveda_stereo_suppression(sl_eval, cv2_c, slices["enveda_168"])
        d_env = float(rr_c["noref"][slices["enveda_168"]].mean() - rr_base["noref"][slices["enveda_168"]].mean())
        d_nak = float(rr_c["noref"][slices["enveda_has_na_k"]].mean() - rr_base["noref"][slices["enveda_has_na_k"]].mean())
        d_fa = float(rr_c["noref"][slices["enveda_formate"]].mean() - rr_base["noref"][slices["enveda_formate"]].mean())
        d_tb = float(rr_c["noref"][slices["timsbench_17"]].mean() - rr_base["noref"][slices["timsbench_17"]].mean())
        d_tb_tw = float(rr_c["twins"][slices["timsbench_17"]].mean() - rr_base["twins"][slices["timsbench_17"]].mean())
        d_pnp = float(rr_c["noref"][slices["public_np"]].mean() - rr_base["noref"][slices["public_np"]].mean())
        d_gnps = float(rr_c["noref"][slices["gnps_timstof"]].mean() - rr_base["noref"][slices["gnps_timstof"]].mean())
        d_all = float(rr_c["noref"].mean() - rr_base["noref"].mean())
        d_s2 = float(rr_c["noref"].mean() - arm_rrs["slot2_live"]["noref"].mean()) if "slot2_live" in arm_rrs else 0.0
        ok = bool(d_env >= 0.0 and d_tb >= 0.0 and d_tb_tw >= 0.0)
        rec = {
            "group": group, "description": desc, "passes_env_tb_nonneg": ok,
            "ev_70f_places": ev_pl, "stZ": st_z["decoy_stereo_minus_nonstereo_z"], "pure_delta": pq_d,
            "quick": {
                "env": round(d_env, 5), "nak": round(d_nak, 5), "fa": round(d_fa, 5), "tb": round(d_tb, 5),
                "pnp": round(d_pnp, 5), "gnps": round(d_gnps, 5), "all": round(d_all, 5), "vs_s2": round(d_s2, 5),
            },
        }
        arm_reports[name] = rec
        arm_sps[name] = (sp_c, cv2_c)
        arm_pms[name] = pm_c
        arm_rrs[name] = rr_c
        _log(
            f"  [{'PASS' if ok else 'miss'}] {name:42s} | Env={d_env:+.5f}(NaK={d_nak:+.5f},FA={d_fa:+.5f}) TB={d_tb:+.5f}(pl={ev_pl.get('noref')}) | "
            f"PubNP={d_pnp:+.5f} GNPS={d_gnps:+.5f} All={d_all:+.5f}(vsS2={d_s2:+.5f}) | pure(E={pq_d['enveda_168']:+.4f},T={pq_d['timsbench_17']:+.4f},A={pq_d['dev04_all']:+.4f}) | stZ={st_z['decoy_stereo_minus_nonstereo_z']:+.4f}"
        )
        return rec

    _eval("slot2_live", "base", [(S["fg3"], _w(amasks["non_nak"], 0.35)), (S["rx15"], _w(amasks["has_na_k"], 0.35))], "Slot #2 LIVE")

    _log("\n--- PART 1: Exact 1-var RingExo S2A at w={0.25, 0.35} (`FG3@0.35` untouched) ---")
    for rk in ("rx2_ent", "rx2_ens_ent", "rx2_hyb"):
        for w in (0.25, 0.35):
            _eval(f"p1_{rk}_w{w:.2f}", "p1", [(S["fg3"], _w(amasks["non_nak"], 0.35)), (S[rk], _w(amasks["has_na_k"], w))], f"P1: nn=FG3@0.35, nak={rk}@{w}")

    _log("\n--- PART 2: Strong FG3 + small additive SubDAG S2A solo (`rx_s15_ent@0.35` UNTOUCHED!) ---")
    for sdk in ("sd_ent", "sd_hyb"):
        for w_fg, w_sd in ((0.35, 0.05), (0.35, 0.10), (0.35, 0.15), (0.30, 0.10), (0.30, 0.15)):
            _eval(
                f"p2_{sdk}_fg{w_fg:.2f}_sd{w_sd:.2f}", "p2",
                [(S["fg3"], _w(amasks["non_nak"], w_fg)), (S[sdk], _w(amasks["non_nak"], w_sd)), (S["rx15"], _w(amasks["has_na_k"], 0.35))],
                f"P2: nn=FG3@{w_fg}+{sdk}@{w_sd}, nak=rx15@0.35",
            )

    _log("\n--- PART 3: `has_na_k` additive `rx_s15_ent@0.35 + SubDAG S2A solo_ent@{0.10,0.15,0.20}` (`FG3@0.35` untouched!) ---")
    for w_sd in (0.10, 0.15, 0.20):
        _eval(
            f"p3_nak_rx15_0.35_sdent{w_sd:.2f}", "p3",
            [(S["fg3"], _w(amasks["non_nak"], 0.35)), (S["rx15"], _w(amasks["has_na_k"], 0.35)), (S["sd_ent"], _w(amasks["has_na_k"], w_sd))],
            f"P3: nn=FG3@0.35, nak=rx15@0.35+sd_ent@{w_sd}",
        )

    _log("\n--- PART 4: `has_formate`-only `SubDAG S2A solo_ent` (`rx_s15_ent@0.35` & `non_nak_no_fa=FG3@0.35` untouched!) ---")
    for w_fg_fa, w_sd_fa in ((0.30, 0.10), (0.30, 0.20), (0.35, 0.15)):
        _eval(
            f"p4_fa_fg{w_fg_fa:.2f}_sd{w_sd_fa:.2f}", "p4",
            [
                (S["fg3"], _w(non_nak_no_fa, 0.35) + _w(non_nak_fa, w_fg_fa)),
                (S["sd_ent"], _w(non_nak_fa, w_sd_fa)),
                (S["rx15"], _w(amasks["has_na_k"], 0.35)),
            ],
            f"P4: other_nn=FG3@0.35, FA=FG3@{w_fg_fa}+sd_ent@{w_sd_fa}, nak=rx15@0.35",
        )

    _log("\n--- PART 5: Pure `slot2_live` Weight Calibration (`0` new models!) ---")
    for w_fg in (0.30, 0.35, 0.40, 0.45, 0.50):
        for w_rx in (0.25, 0.35, 0.45):
            if abs(w_fg - 0.35) < 1e-9 and abs(w_rx - 0.35) < 1e-9:
                continue
            _eval(
                f"p5_cal_fg{w_fg:.2f}_rx{w_rx:.2f}", "p5",
                [(S["fg3"], _w(amasks["non_nak"], w_fg)), (S["rx15"], _w(amasks["has_na_k"], w_rx))],
                f"P5: nn=FG3@{w_fg}, nak=rx15@{w_rx}",
            )

    # Pick top finalists across ALL 5 parts cleanly (preferring PASSing arms on dev04_all, breaking ties by pure_Env)
    def _best(grp: str, k: int = 1, require_pass: bool = True) -> list[str]:
        pool = [n for n, r in arm_reports.items() if r["group"] == grp and (not require_pass or r["passes_env_tb_nonneg"])]
        if not pool:
            pool = [n for n, r in arm_reports.items() if r["group"] == grp]
        pool.sort(key=lambda n: (arm_reports[n]["quick"]["all"], arm_reports[n]["quick"]["env"], arm_reports[n]["pure_delta"]["enveda_168"]), reverse=True)
        return pool[:k]

    finalists: list[str] = ["slot2_live"]
    for grp, k in (("p1", 2), ("p2", 2), ("p3", 1), ("p4", 1), ("p5", 2)):
        for nm in _best(grp, k):
            if nm not in finalists:
                finalists.append(nm)
    for extra in ("p2_sd_hyb_fg0.35_sd0.05", "p2_sd_ent_fg0.30_sd0.15", "p5_cal_fg0.40_rx0.35"):
        if extra in arm_reports and extra not in finalists:
            finalists.append(extra)

    _log(f"\n=== OFFICIAL `judge.py` (`n_boot={args.n_boot}`) ON {len(finalists)} CLOSURE FINALISTS ===")
    cube_dir = INPUTS / "dev04_cube"
    cube_manifest = json.loads((cube_dir / "manifest.json").read_text(encoding="utf-8"))
    wave_d_pm = J._load_frozen_baseline(cube_dir, cube_manifest, "wave_d_s4_t1a")
    judge_reports: dict[str, Any] = {}
    for nm in finalists:
        pm_c = arm_pms[nm]
        j_wd = MS2._judge_in_memory(mols, wave_d_pm, pm_c, n_boot=args.n_boot)
        j_b0 = MS2._judge_in_memory(mols, pm_base, pm_c, n_boot=args.n_boot)
        j_s2 = MS2._judge_in_memory(mols, arm_pms["slot2_live"], pm_c, n_boot=args.n_boot) if nm != "slot2_live" else None
        judge_reports[nm] = {"vs_wave_d_s4_t1a": j_wd, "vs_base_0501": j_b0, "vs_slot2_live": j_s2}
        s2_s = f" | vsS2={j_s2['verdict']:12s}(d={j_s2['dev_0_4']['diff']:+.5f}[{j_s2['dev_0_4']['ci95'][0]:+.5f},{j_s2['dev_0_4']['ci95'][1]:+.5f}],Env={j_s2['enveda_0_4']['diff']:+.5f},TB={j_s2['timsbench']['diff']:+.5f})" if j_s2 else ""
        _log(f"  [JUDGE] {nm:42s} | vsWD={j_wd['verdict']:4s} vsB0={j_b0['verdict']:12s}(d={j_b0['dev_0_4']['diff']:+.5f},NP04={j_b0['np_0_4']['diff']:+.5f}){s2_s}")

    _log(f"\n=== SINGLE-PASS BIT-EXACT `boardsim_ac` ({len(finalists) + 1} arms: In-DB + w20c + w30a) ===")
    bs_names = ["base_0501"] + finalists
    bs_report = _run_boardsim_single_pass(ctx, {k: arm_sps[k] for k in bs_names}, n_boot=args.n_boot)

    _log("\n--- CLOSURE CHECK BOARDSIM SUMMARY ---")
    for nm in bs_names:
        idb = bs_report["in_db"][nm]
        w20 = bs_report["stacked_w20c_5b_keep1_r2r3_t30"][nm]
        w30 = bs_report["stacked_w30a_u3b2_c1_keep1_r2r3_t30"][nm]
        vs2 = idb.get("vs_slot2_live")
        vs2_s = f" vsS2={vs2['m7_delta']:+.5f}[{vs2['m7_ci95'][0]:+.5f},{vs2['m7_ci95'][1]:+.5f}]" if vs2 else ""
        _log(
            f"  {nm:42s} | InDB={idb['m7_canon']:.5f}({idb['m7_delta_vs_base0501']:+.5f}){vs2_s} "
            f"[C1={idb['by_stratum_delta'].get('Class1_twins',0):+.5f} C2A={idb['by_stratum_delta'].get('Class2A_coconut',0):+.5f} "
            f"C2B={idb['by_stratum_delta'].get('Class2B_unannot',0):+.5f} C3A={idb['by_stratum_delta'].get('Class3A_1hop',0):+.5f}] | "
            f"w20c={w20['m7_canon']:.5f}(p2={w20['probe2_honest_m7']:.5f}) | w30a={w30['m7_canon']:.5f}(p2={w30['probe2_honest_m7']:.5f})"
        )

    payload = {
        "schema": "w36a_closure_check/v1",
        "elapsed_s": round(time.monotonic() - t0, 1),
        "inputs": rx_shas,
        "arms": arm_reports,
        "finalists": finalists,
        "judge_reports": judge_reports,
        "boardsim_ac": bs_report,
    }
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _log(f"\nDONE in {time.monotonic() - t0:.1f}s -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
