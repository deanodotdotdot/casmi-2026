#!/usr/bin/env python3
"""Wave 33A (`w33a-fiora-g3-stage2-timstof`) — 0-CU Full-Stack `base_0501` (`dev04_cube` + `boardsim_ac`) Evaluator.

Compares merged `FIORA-G3 s15` (`w29a`, `non_nak w=0.18`) against:
  - Step A (`s2a_solo`, `ens50_s15_s2a`) across BOTH `non_nak` AND `all_adducts` (`hybrid`, `entropy`, `hyb_ent_mix`),
    with strict variance-locked `stdR == 1.0`, `0%` prior shrinkage, nested 5-fold OOF AND fixed `w=0.18`,
    paired 10k-bootstrap CIs vs BOTH `base_0501` AND merged `s15` (`w29a_0508`), plus `boardsim_ac dev_2_3`
    in-DB AND stacked with `w30a U3_B2_bio + C1 + r2r3_t30_raw`!
  - Step B (`s2b_solo`, `ens50_s15_s2b`, when present) evaluated STRICTLY on the `3,050` unseen non-`pack_stage2`
    queries (`17` zero-shot `TIMS Bench` + `745` unseen `Public NP` + `2,288` unseen `GNPS`; Enveda excluded!).

Zero GPU compute (`0.0 CU`), zero CASMI reads, zero `sealed_1_3` reads.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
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

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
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
WORK_OUT = ROOT / "build" / "w33a_fiora_g3_stage2_timstof" / "colab_out"
DEFAULT_S15_SCORES = Path(
    "/home/dean/mass-spec-w29a-fiora-g3-graphormer/build/w29a_fiora_g3_graphormer/colab_out_s15_s2/stage15/dev04_scores_full_s15.parquet"
)
DEFAULT_S2A_SCORES = WORK_OUT / "s2a" / "s2a_dev04_scores.parquet"
DEFAULT_S2B_SCORES = WORK_OUT / "s2b" / "s2b_unseen_dev04_scores.parquet"
DEFAULT_OUT = RES_DIR / "eval_w33a_fullstack_report.json"

WEIGHT_GRID: tuple[float, ...] = (0.0, 0.08, 0.12, 0.15, 0.18, 0.22)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _merge_score_cols(sl_full: pd.DataFrame, df_scores: pd.DataFrame, cols: list[str]) -> dict[str, np.ndarray]:
    key_cols = ["dataset", "molecule_id", "key", "orig_row"]
    m = sl_full[key_cols].merge(df_scores[[*key_cols, *cols]], on=key_cols, how="left", validate="one_to_one")
    return {c: m[c].to_numpy(dtype=np.float64) for c in cols}


def _summarize_slices(
    cand_rr: dict[str, np.ndarray],
    ref_rr: dict[str, np.ndarray],
    slices: Mapping[str, np.ndarray],
    n_boot: int,
) -> dict[str, Any]:
    return {
        md: {sl: SG._paired_ci_10k(cand_rr[md], ref_rr[md], mask, n_boot=n_boot) for sl, mask in slices.items()}
        for md in ("noref", "twins", "nolib")
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--s15-scores", type=Path, default=DEFAULT_S15_SCORES)
    ap.add_argument("--s2a-scores", type=Path, default=DEFAULT_S2A_SCORES)
    ap.add_argument("--s2b-scores", type=Path, default=DEFAULT_S2B_SCORES)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--skip-boardsim", action="store_true")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    _log("=== Building `base_0501` dev04_cube context ===")
    ctx = SG._build_full_ctx_with_places(args.s15_scores)
    mols = ctx["mols"]
    folds = ctx["folds"]
    n_mol = ctx["n_mol"]
    sl_full = ctx["sl_full"]
    non_nak_mask = ctx["non_nak_scans"]
    all_adducts_mask = np.ones(n_mol, dtype=bool)
    slices = dict(ctx["slices"])
    slices["dev04_non_nak"] = non_nak_mask
    slices["dev04_has_na_k"] = ~non_nak_mask
    slices["enveda_has_na_k"] = slices["enveda_168"] & (~non_nak_mask)
    slices["enveda_non_nak"] = slices["enveda_168"] & non_nak_mask

    # Reference 1: `base_0501` (no FIORA-G3)
    sp_base, cv2_base, _ = ctx["build_opt_a_sp"](ctx["fg3_cols"]["fg3_u16_hybrid"], 0.0, non_nak_mask)
    rr_base, _ = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_base)

    # Reference 2: merged Wave 29A (`s15`, `non_nak`, `w=0.18`, `fg3_u16_hybrid`)
    sp_s15_w18, cv2_s15_w18, _ = ctx["build_opt_a_sp"](ctx["fg3_cols"]["fg3_u16_hybrid"], 0.18, non_nak_mask)
    rr_s15_w18, _ = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_s15_w18)
    _log(
        f"  [PARITY] s15 non_nak w=0.18 vs base_0501 noref: "
        f"Env={rr_s15_w18['noref'][slices['enveda_168']].mean() - rr_base['noref'][slices['enveda_168']].mean():+.5f} "
        f"TB={rr_s15_w18['noref'][slices['timsbench_17']].mean() - rr_base['noref'][slices['timsbench_17']].mean():+.5f} "
        f"All={rr_s15_w18['noref'].mean() - rr_base['noref'].mean():+.5f}"
    )

    # Load Step A scores (`s2a_solo` + `ens50_s15_s2a`)
    s2a_df = pq.read_table(args.s2a_scores).to_pandas()
    s2a_cols = _merge_score_cols(
        sl_full, s2a_df,
        ["s15_hybrid", "s15_entropy", "s2a_hybrid", "s2a_entropy", "ens50_hybrid", "ens50_entropy"],
    )
    variants: dict[str, dict[str, np.ndarray]] = {
        "s15": {
            "hybrid": ctx["fg3_cols"]["fg3_u16_hybrid"],
            "entropy": ctx["fg3_cols"]["fg3_u16_entropy"],
            "hyb_ent_mix": ctx["fg3_cols"]["fg3_u16_hyb_ent_mix"],
        },
        "s2a_solo": {
            "hybrid": s2a_cols["s2a_hybrid"],
            "entropy": s2a_cols["s2a_entropy"],
            "hyb_ent_mix": 0.5 * s2a_cols["s2a_hybrid"] + 0.5 * s2a_cols["s2a_entropy"],
        },
        "ens50_s15_s2a": {
            "hybrid": s2a_cols["ens50_hybrid"],
            "entropy": s2a_cols["ens50_entropy"],
            "hyb_ent_mix": 0.5 * s2a_cols["ens50_hybrid"] + 0.5 * s2a_cols["ens50_entropy"],
        },
    }

    _log("\n=== STEP A FULL-STACK `base_0501` (`dev04_cube`, non_nak vs all_adducts) ===")
    step_a_res: dict[str, Any] = {}
    cached_sps: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "base_0501": (sp_base, cv2_base),
        "s15_non_nak_hybrid_w0.18": (sp_s15_w18, cv2_s15_w18),
    }

    for vname, sig_map in variants.items():
        step_a_res[vname] = {}
        for rname, rmask in (("non_nak", non_nak_mask), ("all_adducts", all_adducts_mask)):
            step_a_res[vname][rname] = {}
            for sname, arr in sig_map.items():
                grid_rr: dict[float, dict[str, np.ndarray]] = {}
                grid_sp: dict[float, np.ndarray] = {}
                grid_cv2: dict[float, np.ndarray] = {}
                grid_err: dict[float, float] = {}
                for w in WEIGHT_GRID:
                    sp_w, cv2_w, bst = ctx["build_opt_a_sp"](arr, w, rmask)
                    rr_w, _ = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_w)
                    grid_rr[w] = rr_w
                    grid_sp[w] = sp_w
                    grid_cv2[w] = cv2_w
                    grid_err[w] = float(bst["max_std_err"])

                # Strict nested 5-fold OOF
                oof_w = np.zeros(n_mol, dtype=np.float64)
                folds_w: dict[str, float] = {}
                for f in DEV_FOLDS:
                    fs = str(f)
                    tr, te = folds != fs, folds == fs
                    bw = max(WEIGHT_GRID, key=lambda ww: float(grid_rr[ww]["noref"][tr].mean()))
                    folds_w[f"fold_{fs}"] = float(bw)
                    oof_w[te] = float(bw)
                sp_oof, cv2_oof, bst_oof = ctx["build_opt_a_sp"](arr, oof_w, rmask)
                rr_oof, _ = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_oof)

                cached_sps[f"{vname}_{rname}_{sname}_w0.18"] = (grid_sp[0.18], grid_cv2[0.18])
                cached_sps[f"{vname}_{rname}_{sname}_oof"] = (sp_oof, cv2_oof)

                entry = {
                    "chosen_w_by_fold": folds_w,
                    "oof_max_std_err": float(bst_oof["max_std_err"]),
                    "w018_max_std_err": grid_err[0.18],
                    "oof_vs_base_0501": _summarize_slices(rr_oof, rr_base, slices, args.n_boot),
                    "oof_vs_s15_w018": _summarize_slices(rr_oof, rr_s15_w18, slices, args.n_boot),
                    "w018_vs_base_0501": _summarize_slices(grid_rr[0.18], rr_base, slices, args.n_boot),
                    "w018_vs_s15_w018": _summarize_slices(grid_rr[0.18], rr_s15_w18, slices, args.n_boot),
                }
                step_a_res[vname][rname][sname] = entry

                nr_b = entry["w018_vs_base_0501"]["noref"]
                nr_s = entry["w018_vs_s15_w018"]["noref"]
                oo_b = entry["oof_vs_base_0501"]["noref"]
                _log(
                    f"  [{vname:13s} {rname:11s} {sname:11s}] "
                    f"w18 vs 0501: Env={nr_b['enveda_168']['delta']:+.5f} (NaK={nr_b['enveda_has_na_k']['delta']:+.5f}) "
                    f"TB={nr_b['timsbench_17']['delta']:+.5f} PubNP={nr_b['public_np']['delta']:+.5f} "
                    f"GNPS={nr_b['gnps_timstof']['delta']:+.5f} All={nr_b['dev04_all']['delta']:+.5f} "
                    f"| vs s15: All={nr_s['dev04_all']['delta']:+.5f} [{nr_s['dev04_all']['ci_lo']:+.5f},{nr_s['dev04_all']['ci_hi']:+.5f}] "
                    f"| OOF All={oo_b['dev04_all']['delta']:+.5f}"
                )

    # Step B strictly unseen `3,050`-mol full-stack slice (if `s2b_unseen_dev04_scores.parquet` exists!)
    step_b_res: dict[str, Any] = {"present": False}
    if args.s2b_scores is not None and args.s2b_scores.is_file():
        _log("\n=== STEP B STRICTLY UNSEEN `3,050`-MOL FULL-STACK SLICE (Enveda EXCLUDED!) ===")
        s2b_df = pq.read_table(args.s2b_scores).to_pandas()
        assert "enveda_natural_products" not in set(s2b_df["dataset"].astype(str))
        unseen_keys = set(zip(s2b_df["dataset"].astype(str), s2b_df["molecule_id"].astype(str)))
        unseen_mol_mask = np.array(
            [(str(d), str(m)) in unseen_keys for d, m in zip(mols["dataset"], mols["molecule_id"])], dtype=bool
        )
        unseen_slices = {
            "timsbench_17": slices["timsbench_17"] & unseen_mol_mask,
            "public_np_unseen": slices["public_np"] & unseen_mol_mask,
            "gnps_unseen": slices["gnps_timstof"] & unseen_mol_mask,
            "unseen_non_nak": non_nak_mask & unseen_mol_mask,
            "unseen_has_na_k": (~non_nak_mask) & unseen_mol_mask,
            "unseen_dev04_all": unseen_mol_mask,
        }
        s2b_m = _merge_score_cols(sl_full, s2b_df, ["s2b_hybrid", "s2b_entropy", "ens50_hybrid", "ens50_entropy"])
        # Fill excluded/exposed rows with NaN so they stay untouched by blend_variance_locked_channel
        step_b_res = {
            "present": True,
            "n_unseen_mols": int(unseen_mol_mask.sum()),
            "enveda_excluded": True,
            "variants": {},
        }
        for vname, hcol, ecol in (
            ("s2b_solo", "s2b_hybrid", "s2b_entropy"),
            ("ens50_s15_s2b", "ens50_hybrid", "ens50_entropy"),
        ):
            step_b_res["variants"][vname] = {}
            for rname, rmask in (("non_nak", non_nak_mask & unseen_mol_mask), ("all_adducts", unseen_mol_mask)):
                step_b_res["variants"][vname][rname] = {}
                for sname, arr in (
                    ("hybrid", s2b_m[hcol]),
                    ("entropy", s2b_m[ecol]),
                    ("hyb_ent_mix", 0.5 * s2b_m[hcol] + 0.5 * s2b_m[ecol]),
                ):
                    sp_w, _cv2_w, bst = ctx["build_opt_a_sp"](arr, 0.18, rmask)
                    rr_w, _ = SG._eval_sp_with_places(ctx["ds_ctx_cache"], ctx["base_arr_spec"], mols, sp_w)
                    entry_b = {
                        "w018_max_std_err": float(bst["max_std_err"]),
                        "w018_vs_base_0501": _summarize_slices(rr_w, rr_base, unseen_slices, args.n_boot),
                        "w018_vs_s15_w018": _summarize_slices(rr_w, rr_s15_w18, unseen_slices, args.n_boot),
                    }
                    step_b_res["variants"][vname][rname][sname] = entry_b
                    ub = entry_b["w018_vs_base_0501"]["noref"]
                    us = entry_b["w018_vs_s15_w018"]["noref"]
                    _log(
                        f"  [STEP B {vname:13s} {rname:11s} {sname:11s}] "
                        f"vs 0501: TB={ub['timsbench_17']['delta']:+.5f} PubNP_u={ub['public_np_unseen']['delta']:+.5f} "
                        f"GNPS_u={ub['gnps_unseen']['delta']:+.5f} UnseenAll={ub['unseen_dev04_all']['delta']:+.5f} "
                        f"| vs s15: UnseenAll={us['unseen_dev04_all']['delta']:+.5f} [{us['unseen_dev04_all']['ci_lo']:+.5f},{us['unseen_dev04_all']['ci_hi']:+.5f}]"
                    )

    # Coupled `boardsim_ac dev_2_3 m7_probes` (in-DB AND stacked with `w30a U3_B2_bio + C1 + r2r3_t30_raw`)
    boardsim_res: dict[str, Any] = {"skipped": bool(args.skip_boardsim)}
    if not args.skip_boardsim:
        _log("\n=== COUPLED `boardsim_ac dev_2_3 m7_probes` (in-DB + stacked `w30a r2r3_t30_raw`) ===")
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

        arm_names = [
            "base_0501",
            "s15_non_nak_hybrid_w0.18",
            "s2a_solo_non_nak_hybrid_w0.18",
            "s2a_solo_all_adducts_hybrid_w0.18",
            "ens50_s15_s2a_non_nak_hybrid_w0.18",
            "ens50_s15_s2a_all_adducts_hybrid_w0.18",
            "ens50_s15_s2a_non_nak_hyb_ent_mix_w0.18",
            "ens50_s15_s2a_all_adducts_hyb_ent_mix_w0.18",
        ]

        bs_res: dict[str, dict[str, Any]] = {}
        for aname in arm_names:
            sp_a, _cv2_a = cached_sps[aname]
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

        indb_out: dict[str, Any] = {}
        base_bs = bs_res["base_0501"]
        s15_bs = bs_res["s15_non_nak_hybrid_w0.18"]
        for aname in arm_names[1:]:
            cmp_b = BAC.compare_profiles(bs_res[aname], base_bs, n_boot=args.n_boot, seed=BAC.BASE_SEED)
            m7_b = BAC.compute_expected_board_mrr(bs_res[aname], base_bs, weight_presets=weight_presets, n_boot=args.n_boot, seed=BAC.BASE_SEED)
            m7_s = BAC.compute_expected_board_mrr(bs_res[aname], s15_bs, weight_presets=weight_presets, n_boot=args.n_boot, seed=BAC.BASE_SEED)
            indb_out[aname] = {
                "vs_base_0501": {"m7_probes": m7_b["presets"]["m7_probes"], "m6_sub1": m7_b["presets"]["m6_sub1_calibrated"], "by_stratum": cmp_b["by_stratum"]},
                "vs_s15_w018": {"m7_probes": m7_s["presets"]["m7_probes"], "m6_sub1": m7_s["presets"]["m6_sub1_calibrated"]},
            }
            p_b = m7_b["presets"]["m7_probes"]
            p_s = m7_s["presets"]["m7_probes"]
            _log(
                f"  [BOARDSIM in-DB {aname:42s}] m7={p_b['mean_cand']:.5f} "
                f"(vs 0501={p_b['delta']:+.5f} [{p_b['ci_lo']:+.5f},{p_b['ci_hi']:+.5f}] | "
                f"vs s15={p_s['delta']:+.5f} [{p_s['ci_lo']:+.5f},{p_s['ci_hi']:+.5f}])"
            )

        # Stacked `w30a U3_B2_bio + C1 + r2r3_t30_raw` on the top arms!
        w30a_manifest = json.loads(SG.W30A_MANIFEST.read_text(encoding="utf-8"))
        queries_df = pd.read_parquet(MV_S15._resolve_manifest_path(w30a_manifest, "queries_dev23")).sort_values(
            ["dataset", "molecule_id"], kind="mergesort"
        ).reset_index(drop=True)
        uniq_folds = sorted(queries_df["fold"].astype(str).unique().tolist())
        b2_top25 = pd.read_parquet(MV_S15._resolve_manifest_path(w30a_manifest, "w30a_top25_b2"))
        b2_neural_raw = pd.read_parquet(SG.W30A_BUILD / "top25_U3_B2_bio_neural_scores_dev23.parquet")
        db_anc = PU.build_db_neural_anchors()
        b2_neural = W20C_E._attach_db_aligned_score(b2_neural_raw, db_anc["anchors"], db_anc["cv2_cfg"])
        sub_b2 = W27C.build_c1_feature_tables(b2_top25, b2_neural, anacross_3a_col="anacross_3a", anacross_3b_col="anacross_3b")
        fit_b2 = W27C.fit_c1_oof_weights(sub_b2, uniq_folds)
        luts_b2 = W27C.build_c1_luts(sub_b2, uniq_folds, weights_by_fold=fit_b2["outer_weights"])
        db_ch = W27C.build_db_g2_fiora_luts()
        bs_ref_cache = json.loads(MV_S15._resolve_manifest_path(w30a_manifest, "boardsim_0501_w22b_cache").read_text(encoding="utf-8"))
        obs_ref = bs_ref_cache["obs"]
        arm_ref_0501 = bs_ref_cache["arms"]["base_0501"]
        prm_r2r3 = {"placer": "r2r3_t30", "allow_r1": False, "k2": 2, "tau2": 3.0, "k3": 1, "tau3": 3.0, "mg2": 0.0, "mfi": 0.0, "mfg3": 0.0}

        def _capture_arm(sp_arr: np.ndarray, cv2_arr: np.ndarray) -> list[dict[str, Any]]:
            dummy_idf = (np.zeros(len(sl_full), dtype=np.float64), np.zeros(len(sl_full), dtype=bool))
            luts_tmp = {"sl_full": sl_full, "sp_fiora_base": sp_arr, "sp_cv2_fiora": cv2_arr, "idf_pots": {"noref": dummy_idf, "twins": dummy_idf}}
            _, arms_c = PU._capture_boards_for_arms(bctx, boards, manifest_bs, luts_tmp, log=lambda *_: None)
            return arms_c["base_0501"]

        def _eval_r2r3(arm_rows_c: list[dict[str, Any]]) -> tuple[np.ndarray, dict[str, Any]]:
            n_obs = len(obs_ref)
            base_mrr_c = np.array([float(r["base_mrr"]) for r in arm_rows_c], dtype=np.float64)
            base_r1_c = np.array([bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs_ref, arm_rows_c)], dtype=bool)
            cmrr = np.zeros(n_obs, dtype=np.float64)
            cr1 = np.zeros(n_obs, dtype=bool)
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
                fk, *_ = MV_S15._place_r2r3_t30_keep1(
                    db_keys, db_n_raw, db_g2, db_fi, db_fg3, vcands, float(ar["lib_max"]), frozenset(ar["shortlist_keys"]), prm_r2r3
                )
                tset = frozenset(om["truth_keys"])
                cmrr[i] = next((1.0 / float(rk) for rk, k in enumerate(fk, 1) if k in tset), 0.0)
                cr1[i] = bool(fk and fk[0] in tset)
            c2_dec = MV_S15._decompose_class2_shortlist_vs_preshortlist(cmrr, base_mrr_c, obs_ref, arm_rows_c, m7_weights)
            csum = PU.summarize_coupled_vs_baseline(cmrr, base_mrr_c, cr1, base_r1_c, obs_ref, m7_weights, n_boot=args.n_boot)
            return cmrr, {
                "coupled_m7": round(float(csum["m7_probes"]["mean_cand"]), 5),
                "probe2_honest_m7": c2_dec["probe2_honest_canon_m7"],
                "h_top1_count": int(csum["H_top1_count"]),
            }

        base_r2r3_arr, base_r2r3_sum = _eval_r2r3(arm_ref_0501)
        res_base_r2r3 = PU._make_bac_result_dict(base_r2r3_arr, obs_ref, profile="base_0501_r2r3")
        stacked_out: dict[str, Any] = {"base_0501_r2r3": base_r2r3_sum, "arms": {}}
        s15_r2r3_res = None
        for aname in arm_names[1:]:
            sp_a, cv2_a = cached_sps[aname]
            rows_a = _capture_arm(sp_a, cv2_a)
            arr_a, sum_a = _eval_r2r3(rows_a)
            res_a = PU._make_bac_result_dict(arr_a, obs_ref, profile=f"{aname}_r2r3")
            if aname == "s15_non_nak_hybrid_w0.18":
                s15_r2r3_res = res_a
            vs_b = BAC.compute_expected_board_mrr(res_a, res_base_r2r3, weight_presets=weight_presets, n_boot=args.n_boot, seed=BAC.BASE_SEED)
            vs_s = BAC.compute_expected_board_mrr(res_a, s15_r2r3_res, weight_presets=weight_presets, n_boot=args.n_boot, seed=BAC.BASE_SEED) if s15_r2r3_res is not None else None
            stacked_out["arms"][aname] = {
                **sum_a,
                "vs_base_0501_r2r3": {"m7_probes": vs_b["presets"]["m7_probes"], "m6_sub1": vs_b["presets"]["m6_sub1_calibrated"]},
                "vs_s15_r2r3": None if vs_s is None else {"m7_probes": vs_s["presets"]["m7_probes"], "m6_sub1": vs_s["presets"]["m6_sub1_calibrated"]},
            }
            pb = vs_b["presets"]["m7_probes"]
            ps = vs_s["presets"]["m7_probes"] if vs_s is not None else None
            _log(
                f"  [STACKED r2r3 {aname:42s}] m7={sum_a['coupled_m7']:.5f} honest={sum_a['probe2_honest_m7']:.5f} H1={sum_a['h_top1_count']} "
                f"(vs 0501_r2r3={pb['delta']:+.5f} [{pb['ci_lo']:+.5f},{pb['ci_hi']:+.5f}]"
                + (f" | vs s15_r2r3={ps['delta']:+.5f} [{ps['ci_lo']:+.5f},{ps['ci_hi']:+.5f}]" if ps else "")
                + ")"
            )
        boardsim_res = {"skipped": False, "in_db": indb_out, "stacked_r2r3": stacked_out}

    out = {
        "schema_version": "w33a_fullstack_eval/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "s15_scores": str(args.s15_scores),
        "s2a_scores": str(args.s2a_scores),
        "s2b_scores": str(args.s2b_scores),
        "n_boot": int(args.n_boot),
        "step_a_dev04_fullstack": step_a_res,
        "step_b_unseen_dev04_fullstack": step_b_res,
        "boardsim_ac_dev23": boardsim_res,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _log(f"Wrote Wave 33A full-stack report -> {args.out_json} ({out['elapsed_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
