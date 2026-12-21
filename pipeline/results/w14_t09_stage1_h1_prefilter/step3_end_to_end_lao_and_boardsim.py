"""Step 3 (0-CU local CPU): End-to-End `judge.py lao --tier dev04` (noref & twins) + `boardsim_ac` (`dev_2_3` & locked `sealed_1_3`).

Evaluates locked `stage1_mode="h1_flare_v2"` (`alpha=0.45`, selected by strict 5-fold nested OOF in Step 2)
vs shipped `flare_10_6_10` (`0.55 * z(flare_v2) + 0.45 * z(ens4)`) on existing cached `dev04` Stage-2 pools:
  1. Budget-matched Top-10 Stage-1 cut (`h1_flare_v2` Top-10 vs `flare_10_6_10` Top-10) — ~2.4x cheaper Stage-2!
  2. Efficiency comparison (`h1_flare_v2` Top-10 vs Full ~24-cand `flare_10_6_10` pool).

Strict invariants:
  - 0 CU local CPU only (`OMP_NUM_THREADS=1`, `nice -n 10`).
  - ZERO CASMI reads, ZERO `fold == "external_check"` rows.
  - `alpha = 0.45` is locked from Step 2 (zero tuning on `sealed_1_3`; see `README.md` for the initial
    `ctx._prob_cache` aliasing bug disclosure and clean rerun note).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import boardsim_ac as BS
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import scorers
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.paths import INPUTS, OUT

WORK_DIR = OUT / "w14_t09_stage1_h1_prefilter"
RES_DIR = ROOT / "pipeline" / "results" / "w14_t09_stage1_h1_prefilter"
SCORE_CACHE = INPUTS / "track2_reach_v2" / "score_cache"
POOLS_DIR = SCORE_CACHE / "pools"
PROD_SPEC_DIR = INPUTS / "track2_reach_v3_placement" / "production_specialist_live_tiered"

LOCKED_ALPHA = 0.45
TOP_K = 10

# Shipped Reach v3 p12 tiered policy (exact match to production)
POLICY_V3 = LIR.SpecialistAdmissionPolicy(
    kmax=2,
    protect_top_m=2,
    min_place=4,
    protect_library_hits=True,
    prob_threshold_slot1=0.12,
    prob_threshold_slot2=0.12,
    min_sp_minus_maxk=-3.0,
    sp_slot_margin=1.0,
    regio_slot_margin=2.5,
    tier3_prob=0.70,
    tier2_prob=0.90,
    tier2_margin=1.5,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_h1_logits() -> dict[tuple[str, str], np.ndarray]:
    z = np.load(WORK_DIR / "dev04_h1_logits.npz", allow_pickle=True)
    out: dict[tuple[str, str], np.ndarray] = {}
    for d, m, f, lg, ok in zip(z["datasets"], z["molecule_ids"], z["folds"], z["h1_logits"], z["has_enc"]):
        assert str(f) != "external_check"
        if bool(ok):
            out[(str(d), str(m))] = lg
    return out


def _filter_pool_top_k(
    novels: list[dict[str, Any]],
    *,
    mode: str,
    k: int,
    h1_scores: dict[str, float] | None,
    alpha: float = LOCKED_ALPHA,
) -> list[dict[str, Any]]:
    """Filter a molecule's Stage-1 pool to Top-K using either `flare_10_6_10` or `h1_flare_v2`."""
    if mode == "full" or len(novels) <= k:
        return list(novels)
    if mode == "h1_flare_v2":
        cfg = DRW.WideStage1Config(
            stage1_mode=DRW.STAGE1_MODE_H1_FLARE_V2,
            h1_alpha=alpha,
            use_flare_v2=True,
        )
        fl_map = {str(r["smiles"]): float(r.get("flare_v2", float("nan"))) for r in novels}
        e4_map = {str(r["smiles"]): float(r.get("ranker_z", float("nan"))) for r in novels}
        return DRW.score_and_select_pool_for_mol(
            novels,
            source=DRW.SOURCE_VNP_1STEP,
            cap=k,
            ens4_scores=e4_map,
            flare2_scores=fl_map,
            h1_bce_scores=h1_scores,
            cfg=cfg,
            buffer_extra=0,
        )
    elif mode == "flare_10_6_10":
        cfg = DRW.WideStage1Config(
            stage1_mode=DRW.STAGE1_MODE_FLARE_10_6_10,
            use_flare_v2=True,
            flare_weight=0.55,
            ens4_weight=0.45,
            vnp_modcos_tie_weight=0.0,
            regio_route_tie_weight=0.0,
        )
        fl_map = {str(r["smiles"]): float(r.get("flare_v2", float("nan"))) for r in novels}
        e4_map = {str(r["smiles"]): float(r.get("ranker_z", float("nan"))) for r in novels}
        return DRW.score_and_select_pool_for_mol(
            novels,
            source=DRW.SOURCE_VNP_1STEP,
            cap=k,
            ens4_scores=e4_map,
            flare2_scores=fl_map,
            cfg=cfg,
            buffer_extra=0,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")


def _write_ranked_dir(out_dir: Path, mols_df: pd.DataFrame, rows: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), out_dir / "molecules.parquet", compression="zstd")
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["molecule_id", "key", "rank", "source", "is_generated", "prior"])
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_dir / "ranked.parquet", compression="zstd")


def _run_judge_lao(
    cond_a: Path,
    cond_b: Path,
    base_a: Path,
    base_b: Path,
    mode: str,
    out_json: Path,
) -> dict[str, Any]:
    cmd = [
        sys.executable, "-I",
        str(ROOT / "pipeline" / "evaluation" / "judge.py"),
        "lao",
        "--tier", "dev04",
        "--mode", mode,
        "--cond-a-dir", str(cond_a),
        "--cond-b-dir", str(cond_b),
        "--base-a-dir", str(base_a),
        "--base-b-dir", str(base_b),
        "--verdict-mode", "incremental",
        "--boot", "2000",
        "--no-log",
        "--out-json", str(out_json),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def _build_lao_dirs(
    lao_root: Path,
    variants: tuple[str, ...],
    logits_by_ds_mol: dict[tuple[str, str], np.ndarray],
) -> None:
    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    truth = J._load_truth_keys(DC.DEV_DATASETS, base=base)
    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", DC.DEV_DATASETS, ("noref", "twins"))
    spec_w = J.preset_arrangement("wave_d_s4")
    spec_model, _, _ = LIR.load_production_specialist(PROD_SPEC_DIR)

    fp_bits_cache: dict[str, np.ndarray | None] = {}

    # Pre-score H1 BCE for all unique (ds, mol, smiles) in dev04 pools
    h1_cache_by_ds: dict[str, dict[tuple[str, str], float]] = {}
    ds_static: dict[str, dict[str, Any]] = {}
    for ds in DC.DEV_DATASETS:
        assert_no_casmi = BAD.assert_no_casmi
        assert_no_casmi([ds])
        known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
        mols = known["mols"]
        mol_to_idx = {str(m): i for i, m in enumerate(mols)}
        ds_sub_idx = np.flatnonzero(base["dataset"].astype(str).to_numpy() == ds)
        rk_parts = [J._resolve_col(channels, base, col_ref)[ds_sub_idx] for col_ref in spec_w["ranker_cols"]]
        rk_z_all = scorers.combine_checkpoint_cosines(rk_parts, known["mol_arr"], mode="zscore_mean")
        gl_all = J._resolve_col(channels, base, spec_w["glacier_col"])[ds_sub_idx]
        f1_all = J._resolve_col(channels, base, spec_w["flare_v1_col"])[ds_sub_idx]
        f2_all = J._resolve_col(channels, base, spec_w["flare_v2_col"])[ds_sub_idx]
        keys_all = base["key"].astype(str).to_numpy()[ds_sub_idx]
        mids_all = base["molecule_id"].astype(str).to_numpy()[ds_sub_idx]
        known_ch_map = {
            (m_s, k_s): (float(r_v), float(g_v), float(f1_v), float(f2_v))
            for m_s, k_s, r_v, g_v, f1_v, f2_v in zip(mids_all, keys_all, rk_z_all, gl_all, f1_all, f2_all)
        }

        s2_df = pq.read_table(SCORE_CACHE / f"{ds}_stage2_scores.parquet").to_pandas()
        s2_df["molecule_id"] = s2_df["molecule_id"].astype(str)
        s2_df["key"] = s2_df["key"].astype(str)
        vm = s2_df["molecule_id"].map(mol_to_idx)
        valid_mask = vm.notna().to_numpy()
        s2_df = s2_df.loc[valid_mask].reset_index(drop=True)
        vm_arr = vm.loc[valid_mask].to_numpy(np.int64)
        rk_v = VNS._map_virtual_ranker_zscore(
            [s2_df[c].to_numpy(np.float64) for c in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")],
            vm_arr,
            known["rk_stats"],
        )
        sp_v = VNS._compute_virtual_combiner_sp(
            vm_arr,
            rk_v,
            s2_df["glacier_v2"].to_numpy(np.float64),
            s2_df["flare_v1"].to_numpy(np.float64),
            s2_df["flare_v2"].to_numpy(np.float64),
            s2_df["iceberg_bf"].to_numpy(np.float64),
            known["cv2_cfg"],
            known["comb_offsets"],
        )
        smap = {
            (str(r.molecule_id), str(r.key)): {
                "sp_neural": float(sp_v[i]),
                "ranker_z": float(rk_v[i]),
                "rk_v": float(rk_v[i]),
                "glacier_v2": float(r.glacier_v2),
                "flare_v1": float(r.flare_v1),
                "flare_v2": float(r.flare_v2),
                "iceberg_bf": float(r.iceberg_bf),
            }
            for i, r in enumerate(s2_df.itertuples(index=False))
        }
        ds_static[ds] = {"known_ch_map": known_ch_map, "smap": smap}

        # Score H1 BCE for all (mol, smiles) in s2_df
        pairs_ds = list(zip(s2_df["molecule_id"].tolist(), s2_df["smiles"].astype(str).tolist()))
        lg_ds = {m: logits_by_ds_mol.get((ds, m)) for m in mols}
        h1_c: dict[tuple[str, str], float] = {}
        DRW.score_pairs_h1_bce(pairs_ds, lg_ds, h1_c, fp_bits_cache=fp_bits_cache)
        h1_cache_by_ds[ds] = h1_c

    for mode in ("noref", "twins"):
        for ds in DC.DEV_DATASETS:
            known_ch_map = ds_static[ds]["known_ch_map"]
            smap = ds_static[ds]["smap"]
            h1_c = h1_cache_by_ds[ds]
            bdir = base_dirs[(ds, mode)]
            mols_df = pq.read_table(bdir / "molecules.parquet").to_pandas()
            mids_ds = mols_df["molecule_id"].astype(str).tolist()
            rk_df = pq.read_table(bdir / "ranked.parquet").to_pandas()
            by_mid = {
                str(mid): grp.sort_values("rank", kind="mergesort").reset_index(drop=True)
                for mid, grp in rk_df.groupby("molecule_id", sort=False)
            }
            ldf = pq.read_table(POOLS_DIR / f"{ds}_{mode}_live.parquet").to_pandas()
            pool_by_mc: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for (mid, cond), grp in ldf.groupby(["molecule_id", "condition"], sort=False):
                pool_by_mc[(str(mid), str(cond))] = grp.to_dict(orient="records")

            out_rows_A: dict[str, list[dict[str, Any]]] = {v: [] for v in variants}
            out_rows_B: dict[str, list[dict[str, Any]]] = {v: [] for v in variants}

            for mid in mids_ds:
                df_m = by_mid.get(mid)
                if df_m is None or df_m.empty:
                    continue
                tkeys = truth.get(mid, set())
                rows_A = df_m.to_dict(orient="records")
                rows_B = df_m[~df_m["key"].astype(str).isin(tkeys)].reset_index(drop=True).to_dict(orient="records")

                for cond, krows, target_dict in (("A", rows_A, out_rows_A), ("B", rows_B, out_rows_B)):
                    ksp = [LIR.known_pure_sp_plus_f(r) for r in krows]
                    fin_all = [x for x in ksp if math.isfinite(x)]
                    fin_top5 = [x for x in ksp[:5] if math.isfinite(x)]
                    k_ch = [known_ch_map.get((mid, str(r["key"])), (np.nan, np.nan, np.nan, np.nan)) for r in krows]
                    k_rk = [x[0] for x in k_ch]
                    k_gl = [x[1] for x in k_ch]
                    k_f1 = [x[2] for x in k_ch]
                    k_f2 = [x[3] for x in k_ch]
                    ctx_k = {
                        "max_known_sp": max(fin_all) if fin_all else 0.0,
                        "top5_known_sp": max(fin_top5) if fin_top5 else (max(fin_all) if fin_all else 0.0),
                        "med_known_sp": float(np.median(fin_all)) if fin_all else 0.0,
                        "top1_known_sp": fin_all[0] if fin_all else 0.0,
                        "max_known_rk_v": float(np.nanmax(k_rk)) if np.any(np.isfinite(k_rk)) else 0.0,
                        "max_known_glacier_v2": float(np.nanmax(k_gl)) if np.any(np.isfinite(k_gl)) else 0.0,
                        "max_known_flare_v1": float(np.nanmax(k_f1)) if np.any(np.isfinite(k_f1)) else 0.0,
                        "max_known_flare_v2": float(np.nanmax(k_f2)) if np.any(np.isfinite(k_f2)) else 0.0,
                    }
                    fk_to_f: dict[int, tuple[float, int]] = {}
                    for kr in krows:
                        fki = int(kr["formula_key"])
                        if fki not in fk_to_f:
                            fk_to_f[fki] = (float(kr.get("formula", 0.0) or 0.0), int(kr.get("formula_rank", 1)))
                    def_f = fk_to_f[int(krows[0]["formula_key"])] if krows else (0.0, 1)

                    raw_g = pool_by_mc.get((mid, cond), [])
                    novels_all: list[dict[str, Any]] = []
                    for g in raw_g:
                        sc = smap.get((mid, str(g["key"])))
                        if sc is None or not math.isfinite(sc["sp_neural"]):
                            continue
                        f_val, f_rnk = fk_to_f.get(int(g["formula_key"]), def_f)
                        gc = dict(g)
                        gc.update(sc)
                        gc["formula"] = f_val
                        gc["formula_rank"] = f_rnk
                        gc["sp_plus_f"] = sc["sp_neural"] + f_val
                        novels_all.append(gc)

                    h1_map_m = {str(g["smiles"]): h1_c.get((mid, str(g["smiles"])), float("nan")) for g in novels_all}

                    for vname, fmode in (
                        ("flare_10_6_10_full", "full"),
                        ("flare_10_6_10_top10", "flare_10_6_10"),
                        ("h1_flare_v2_top10", "h1_flare_v2"),
                    ):
                        nov_v = _filter_pool_top_k(novels_all, mode=fmode, k=TOP_K, h1_scores=h1_map_m, alpha=LOCKED_ALPHA)
                        if nov_v:
                            X_v = LIR.extract_pool_features(nov_v, ctx_k)
                            p_v = spec_model.predict_proba(X_v)
                            final_rows = LIR.admit_specialist_candidates(krows, nov_v, p_v, POLICY_V3)
                        else:
                            final_rows = [
                                {
                                    "molecule_id": mid,
                                    "key": str(r["key"]),
                                    "rank": idx_r,
                                    "source": "index",
                                    "is_generated": False,
                                    "prior": float(r.get("prior", 0.0) or 0.0),
                                }
                                for idx_r, r in enumerate(krows[:25], start=1)
                            ]
                        for fr in final_rows:
                            target_dict[vname].append({
                                "molecule_id": mid,
                                "key": str(fr["key"]),
                                "rank": int(fr["rank"]),
                                "source": str(fr.get("source", "index")),
                                "is_generated": bool(fr.get("is_generated", False)),
                                "prior": float(fr.get("prior", 0.0) or 0.0),
                            })

            for vname in variants:
                _write_ranked_dir(lao_root / vname / "cond_a" / mode / ds, mols_df, out_rows_A[vname])
                _write_ranked_dir(lao_root / vname / "cond_b" / mode / ds, mols_df, out_rows_B[vname])


def run_dev04_lao_eval(logits_by_ds_mol: dict[tuple[str, str], np.ndarray]) -> dict[str, Any]:
    _log("=== Part A: End-to-End judge.py lao --tier dev04 (noref & twins) ===")
    variants = ("flare_10_6_10_full", "flare_10_6_10_top10", "h1_flare_v2_top10")
    lao_root = WORK_DIR / "lao_dirs"
    already_built = all(
        (lao_root / v / cond / mode / ds / "ranked.parquet").is_file()
        for v in variants
        for cond in ("cond_a", "cond_b")
        for mode in ("noref", "twins")
        for ds in DC.DEV_DATASETS
    )
    if already_built:
        _log("Reusing already-generated LAO ranked directories in build/w14_t09_stage1_h1_prefilter/lao_dirs/")
    else:
        _build_lao_dirs(lao_root, variants, logits_by_ds_mol)

    judge_reports: dict[str, Any] = {}
    for mode in ("noref", "twins"):
        j_top10_path = RES_DIR / f"judge_lao_h1_top10_vs_flare_top10_{mode}_dev04.json"
        j_top10 = _run_judge_lao(
            lao_root / "h1_flare_v2_top10" / "cond_a" / mode,
            lao_root / "h1_flare_v2_top10" / "cond_b" / mode,
            lao_root / "flare_10_6_10_top10" / "cond_a" / mode,
            lao_root / "flare_10_6_10_top10" / "cond_b" / mode,
            mode,
            j_top10_path,
        )
        j_full_path = RES_DIR / f"judge_lao_h1_top10_vs_flare_full_{mode}_dev04.json"
        j_full = _run_judge_lao(
            lao_root / "h1_flare_v2_top10" / "cond_a" / mode,
            lao_root / "h1_flare_v2_top10" / "cond_b" / mode,
            lao_root / "flare_10_6_10_full" / "cond_a" / mode,
            lao_root / "flare_10_6_10_full" / "cond_b" / mode,
            mode,
            j_full_path,
        )
        judge_reports[f"h1_top10_vs_flare_top10_{mode}"] = {
            "verdict": j_top10.get("verdict"),
            "np_annotated": j_top10.get("slices", {}).get("np_annotated", {}),
            "enveda_0_4": j_top10.get("slices", {}).get("enveda_0_4", {}),
            "timsbench": j_top10.get("slices", {}).get("timsbench", {}),
            "dev_0_4": j_top10.get("slices", {}).get("dev_0_4", {}),
            "json_file": j_top10_path.name,
        }
        judge_reports[f"h1_top10_vs_flare_full_{mode}"] = {
            "verdict": j_full.get("verdict"),
            "np_annotated": j_full.get("slices", {}).get("np_annotated", {}),
            "enveda_0_4": j_full.get("slices", {}).get("enveda_0_4", {}),
            "timsbench": j_full.get("slices", {}).get("timsbench", {}),
            "dev_0_4": j_full.get("slices", {}).get("dev_0_4", {}),
            "json_file": j_full_path.name,
        }
        _log(
            f"  [LAO {mode}] h1_top10 vs flare_top10: verdict={j_top10.get('verdict')} | "
            f"np_ann={j_top10.get('slices',{}).get('np_annotated',{}).get('delta_net_p25')} | "
            f"enveda={j_top10.get('slices',{}).get('enveda_0_4',{}).get('delta_net_p25')} | "
            f"tb={j_top10.get('slices',{}).get('timsbench',{}).get('delta_net_p25')}"
        )
        _log(
            f"  [LAO {mode}] h1_top10 vs flare_full:  verdict={j_full.get('verdict')} | "
            f"np_ann={j_full.get('slices',{}).get('np_annotated',{}).get('delta_net_p25')} | "
            f"enveda={j_full.get('slices',{}).get('enveda_0_4',{}).get('delta_net_p25')} | "
            f"tb={j_full.get('slices',{}).get('timsbench',{}).get('delta_net_p25')}"
        )
    return judge_reports


def run_boardsim_eval(logits_by_ds_mol: dict[tuple[str, str], np.ndarray]) -> dict[str, Any]:
    _log("=== Part B: boardsim_ac on dev_2_3 and locked sealed_1_3 ===")
    manifest_full, _ = BAD.build_timstof_np_expanded_manifest()
    spec = BS.profile_spec_from_json(ROOT / "pipeline" / "profiles" / "wave_d_s4_t1a_v2_t1c_reach_v2.json")

    out: dict[str, Any] = {}
    fp_bits_cache: dict[str, np.ndarray | None] = {}

    for split, sealed_lock in (("dev_2_3", False), ("sealed_1_3", True)):
        BAD.validate_split_lock(split, sealed_confirm_locked=sealed_lock)
        manifest_df = BAD.filter_manifest_by_split(manifest_full, split=split, sealed_confirm_locked=sealed_lock)
        boards = BS.sample_virtual_boards(manifest_df, n_boards=20, board_size=400, base_seed=20261205)
        ctx = BS.BoardSimContext(manifest_df, log=lambda *_: None)
        bdn_pairs: dict[str, Any] = {}

        # Precompute H1 BCE for all reach_novels in this split
        pairs_by_ds: dict[str, list[tuple[str, str]]] = {}
        for (ds, _mc, mid), recs in ctx.reach_novels.items():
            pl = pairs_by_ds.setdefault(ds, [])
            for r in recs:
                pl.append((mid, str(r["smiles"])))
        h1_by_ds: dict[str, dict[tuple[str, str], float]] = {}
        for ds, pl in pairs_by_ds.items():
            mids_ds = {m for m, _ in pl}
            lg_ds = {m: logits_by_ds_mol.get((ds, m)) for m in mids_ds}
            hc: dict[tuple[str, str], float] = {}
            DRW.score_pairs_h1_bce(pl, lg_ds, hc, fp_bits_cache=fp_bits_cache)
            h1_by_ds[ds] = hc

        orig_novels = dict(ctx.reach_novels)
        res_by_v: dict[str, dict[str, Any]] = {}
        for vname, fmode in (
            ("flare_10_6_10_full", "full"),
            ("flare_10_6_10_top10", "flare_10_6_10"),
            ("h1_flare_v2_top10", "h1_flare_v2"),
        ):
            filtered_novels: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
            for key_t, recs in orig_novels.items():
                ds, _mc, mid = key_t
                h1_m = {str(r["smiles"]): h1_by_ds.get(ds, {}).get((mid, str(r["smiles"])), float("nan")) for r in recs}
                filtered_novels[key_t] = _filter_pool_top_k(recs, mode=fmode, k=TOP_K, h1_scores=h1_m, alpha=LOCKED_ALPHA)
            ctx.reach_novels = filtered_novels
            ctx._prob_cache.clear()
            res_by_v[vname] = BS.evaluate_profile_across_boards(ctx, boards, spec, precomputed_bdn_pairs=bdn_pairs)
        ctx.reach_novels = orig_novels

        cmp_top10 = BS.compare_profiles(res_by_v["h1_flare_v2_top10"], res_by_v["flare_10_6_10_top10"], n_boot=2000, seed=20261205)
        cmp_full = BS.compare_profiles(res_by_v["h1_flare_v2_top10"], res_by_v["flare_10_6_10_full"], n_boot=2000, seed=20261205)

        out[split] = {
            "casmi_files_read": int(ctx.casmi_files_read),
            "profiles": {k: BS.strip_private_arrays(v) for k, v in res_by_v.items()},
            "h1_top10_vs_flare_top10": cmp_top10,
            "h1_top10_vs_flare_full": cmp_full,
        }
        ov = cmp_top10["overall"]
        c3a = cmp_top10["by_stratum"]["Class3A_1hop"]["delta"]
        c3b = cmp_top10["by_stratum"]["Class3B_cluster"]["delta"]
        ov_full = cmp_full["overall"]
        _log(
            f"  [boardsim_ac {split}] h1_top10={res_by_v['h1_flare_v2_top10']['mean_mrr']:.4f} | "
            f"flare_top10={res_by_v['flare_10_6_10_top10']['mean_mrr']:.4f} "
            f"(delta={ov['delta']:+.4f} [{ov['ci_lo']:+.4f},{ov['ci_hi']:+.4f}], "
            f"C3A={c3a:+.4f}, C3B={c3b:+.4f}) | "
            f"flare_full={res_by_v['flare_10_6_10_full']['mean_mrr']:.4f} (delta={ov_full['delta']:+.4f})"
        )
    return out


def main() -> int:
    t0 = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    logits_by_ds_mol = _load_h1_logits()
    lao_res = run_dev04_lao_eval(logits_by_ds_mol)
    bs_res = run_boardsim_eval(logits_by_ds_mol)

    out = {
        "locked_alpha": LOCKED_ALPHA,
        "top_k": TOP_K,
        "casmi_files_read": 0,
        "external_check_rows": 0,
        "lao_dev04": lao_res,
        "boardsim_ac": bs_res,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    out_path = RES_DIR / "end_to_end_lao_boardsim.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_path} in {out['elapsed_seconds']}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
