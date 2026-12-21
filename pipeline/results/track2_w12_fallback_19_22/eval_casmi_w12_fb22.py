"""Single locked pre-merge external CASMI check for W12-FB22
(`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb` vs `reach_v4_shift_p59` and `reach_v3_p12_hygiene`).

Enforces BOTH `judge.enforce_casmi_guard` and `colab_batch_score.enforce_casmi_lock` with
`--casmi-locked --reviewer-pass-record <path>` BEFORE reading any CASMI file.

0.0 CU CPU-only; zero fitting or tuning on CASMI; strict Condition B answer masking;
`#51a` e180-parent exclusion; zero writes to main/build/ or other worktrees.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
if str(WT) not in sys.path:
    sys.path.insert(0, str(WT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.flare import scorer as flare_scorer
from pipeline.formula_to_isomer import formula_rescue_gen as FRG
from pipeline.formula_to_isomer import glyco_recomb as GR
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import predicted_parent_index as PPI
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import parent_shift as PS
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS, OUT
from pipeline.results.track2_formula_rescue import phase1_stage1_bench as P1_22
from pipeline.results.track2_formula_rescue import phase2_pools as P2_22
from pipeline.results.track2_w12_coconut_glacier_parents import eval_casmi_w12_59 as E59
from pipeline.results.track2_w12_reach_v4_unlocked import eval_casmi_w12_reach_v4 as W12V4
from pipeline.results.track2_w9e_formula_reach import eval_casmi_w9e_hygiene as W9C
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A

CASMI_DATASETS: tuple[str, ...] = ("casmi2022_transfer", "casmi2017")
CASMI_CACHE = INPUTS / "casmi_reach_v2_cache"
SPEC_V1_DIR = INPUTS / "track2_reach_v3_placement" / "production_specialist_live_tiered"
SPEC_SHIFT_DIR = INPUTS / "track2_w12_idea36_parent_shift" / "production_specialist_v1_shift"
FLARE_V2_CKPT = INPUTS / "flare" / "flare_v2_ema.pt"
UNIFIED_STORE = INPUTS / "w12_coconut_glacier_parents" / "coconut_glacier_parents.parquet"
V1_MMP_LIB = INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json"
P59_WORK_RO = Path("/home/dean/mass-spec-exp-w12-coconut-glacier-parents/build/w12_coconut_glacier_parents")

WORK_OUT = OUT / "track2_w12_fallback_19_22" / "casmi_eval"
WORK_DIR = WORK_OUT / "casmi_dirs"
N_WORKERS = min(16, max(4, int(os.environ.get("SWARM_MAX_CORES", "16"))))


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _casmi_formula_rankings(ds: str, mols: list[str], idx: Index, truth: dict[str, set[str]]) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    sc = pq.read_table(
        INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "formula_rank" / "scores.parquet",
        columns=["molecule_id", "formula_key", "llr"],
    ).to_pandas()
    sc["molecule_id"] = sc["molecule_id"].astype(str)
    sc = sc[sc["molecule_id"].isin(set(mols))]
    key_col = idx.table.column("key")
    rank_a: dict[str, list[int]] = {}
    rank_b: dict[str, list[int]] = {}
    for mid, g in sc.groupby("molecule_id", sort=False):
        fk = g["formula_key"].to_numpy(np.uint64)
        llr = g["llr"].to_numpy(np.float64)
        spans = idx.spans(fk)
        n = (spans[:, 1] - spans[:, 0]).astype(np.int64)
        tk = truth.get(mid, set())
        nd = np.zeros(len(n), np.int64)
        for i in np.flatnonzero((n > 0) & (n <= max(1, len(tk)))):
            ks = set(key_col.slice(int(spans[i, 0]), int(n[i])).to_pylist())
            nd[i] = len(ks & tk)
        rank_a[mid] = FRG.condition_safe_formula_ranking(fk, llr, n, None)
        rank_b[mid] = FRG.condition_safe_formula_ranking(fk, llr, n, nd)
    for m in mols:
        rank_a.setdefault(m, [])
        rank_b.setdefault(m, [])
    return rank_a, rank_b


def main() -> int:
    ap = argparse.ArgumentParser(description="Single locked external CASMI read for W12-FB22 (#22 on p59)")
    ap.add_argument("--casmi-locked", action="store_true", required=True)
    ap.add_argument("--reviewer-pass-record", type=Path, required=True)
    args = ap.parse_args()

    for ds in CASMI_DATASETS:
        judge.enforce_casmi_guard(datasets=[ds], casmi_locked=args.casmi_locked, reviewer_pass_record=args.reviewer_pass_record)
        CBS.enforce_casmi_lock(dataset=ds, casmi_locked=args.casmi_locked, reviewer_pass_record=args.reviewer_pass_record)

    t0 = time.time()
    WORK_OUT.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    # Reuse read-only CASMI #36 shift sim cache from #59 worktree if present
    E59.DEV_SIM_CACHE = OUT / "track2_w12_fallback_19_22" / "glacier_v2_shift_sim_cache.parquet"
    E59.CASMI_SIM_CACHE = P59_WORK_RO / "casmi_glacier_v2_shift_sim_cache.parquet"
    E59.N_WORKERS = N_WORKERS

    e180 = frozenset(R51A._load_e180())
    truth = judge._load_truth_keys(list(CASMI_DATASETS))
    CV3 = W9C._load_casmi_v3_module()
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    idx = Index(INPUTS / "formula_to_isomer" / "index")
    ref_pidx = VNG.RefParentIndex(idx, ref, np_only=False, exclude_keys=e180)
    mass_index = FRG.ParentFormulaMassIndex(ref_pidx)
    mmp_lib = MEG.MMPLibrary.from_json(V1_MMP_LIB)

    comb_dir = CASMI_CACHE / "colab_plan" / "combined"
    score_df, score_prov = CV3._verify_and_load_scores(comb_dir / "out", comb_dir / "candidates.parquet")
    v1_spec, _, _ = LIR.load_production_specialist(SPEC_V1_DIR, prefer_json=True)
    sh_spec, _, _ = LIR.load_production_specialist(SPEC_SHIFT_DIR, prefer_json=True)
    cv2_cfg, _ = scv2.load_config(VNS.DEFAULT_COMBINER_V2)

    def _add_scores_to_smap(df_s: pd.DataFrame, dst_map: dict[tuple[str, str], dict[str, float]]) -> None:
        rk_arith = np.nanmean(
            np.stack([df_s[c].to_numpy(np.float64) for c in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")], axis=0),
            axis=0,
        )
        gl_col = "glacier_v2" if "glacier_v2" in df_s.columns else "glacier_v2_hybrid"
        f1_col = "flare_v1" if "flare_v1" in df_s.columns else "flare_v1_score"
        f2_col = "flare_v2" if "flare_v2" in df_s.columns else "flare_v2_score"
        ic_col = "iceberg_bf" if "iceberg_bf" in df_s.columns else "iceberg_hybrid"
        raw_lin = CV3._raw_linear_combiner_sp(
            rk_arith,
            df_s[gl_col].to_numpy(np.float64),
            df_s[f1_col].to_numpy(np.float64),
            df_s[f2_col].to_numpy(np.float64),
            df_s[ic_col].to_numpy(np.float64),
            cv2_cfg,
        )
        for i_r, r in enumerate(df_s.itertuples(index=False)):
            dst_map[(str(r.molecule_id), str(r.key))] = {
                "raw_lin": float(raw_lin[i_r]), "rk_v": float(rk_arith[i_r]),
                "cos_A_ema": float(r.cos_A_ema), "cos_B_ema": float(r.cos_B_ema),
                "cos_sim67": float(r.cos_sim67), "cos_final30B": float(r.cos_final30B),
                "glacier_v2": float(getattr(r, gl_col)), "flare_v1": float(getattr(r, f1_col)),
                "flare_v2": float(getattr(r, f2_col)), "iceberg_bf": float(getattr(r, ic_col)),
            }

    smap: dict[tuple[str, str], dict[str, float]] = {}
    _add_scores_to_smap(score_df, smap)
    # Also load #59's already-scored CASMI Stage-2 pairs read-only
    for ds in CASMI_DATASETS:
        p59_s = P59_WORK_RO / "casmi_stage2_local" / ds / "scores.parquet"
        if p59_s.is_file():
            _add_scores_to_smap(pq.read_table(p59_s).to_pandas(), smap)
            _log(f"[{ds}] Loaded #59 CASMI Stage-2 scores read-only from {p59_s}")

    # Step 1: Build hyg + v4_shift payloads (identical to eval_casmi_w12_59.py)
    pool_dir = CASMI_CACHE / "pools"
    ds_mode_payloads: dict[tuple[str, str], dict[str, Any]] = {}
    all_parent_keys: set[str] = set()
    all_q_specs: dict[str, list[dict[str, Any]]] = {}

    for ds in CASMI_DATASETS:
        spec_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        all_q_specs.update(PS.load_query_spectra_from_parquet(spec_p))
        avail_modes = [m for m in ("noref", "twins") if (CASMI_CACHE / "stage_base" / ds / m / "ranked.parquet").is_file()]
        for mode in avail_modes:
            sdir = CASMI_CACHE / "stage_base" / ds / mode
            mols_df = pq.read_table(sdir / "molecules.parquet").to_pandas()
            mols = mols_df["molecule_id"].astype(str).tolist()
            rk_df = pq.read_table(sdir / "ranked.parquet").to_pandas()
            by_mid = {str(mid): grp.sort_values("rank", kind="mergesort").reset_index(drop=True) for mid, grp in rk_df.groupby("molecule_id", sort=False)}
            wide_d = json.loads((pool_dir / f"{ds}_{mode}_wide_gen_v1.json").read_text(encoding="utf-8"))
            glyco_d = json.loads((pool_dir / f"{ds}_{mode}_glyco_live_gen_v1.json").read_text(encoding="utf-8"))
            mmp_d = json.loads((pool_dir / f"{ds}_{mode}_mmp_live_gen_v1.json").read_text(encoding="utf-8"))
            merged_A = DRS.merge_reach_v2_sources(mols, wide_d["mA"], glyco_by_mol=glyco_d["mA"], mmp_by_mol=mmp_d["mA"])
            merged_B = DRS.merge_reach_v2_sources(mols, wide_d["mB"], glyco_by_mol=glyco_d["mB"], mmp_by_mol=mmp_d["mB"])

            cond_ctx_off: dict[tuple[str, str], tuple[dict[str, float], float]] = {}
            for cond in ("A", "B"):
                raw_offs: list[float] = []
                prelim: dict[str, tuple[dict[str, float], float, bool]] = {}
                for mid in mols:
                    df_m = by_mid.get(mid)
                    if df_m is None or df_m.empty:
                        continue
                    tkeys = truth.get(mid, set())
                    krows = df_m.to_dict(orient="records") if cond == "A" else df_m[~df_m["key"].astype(str).isin(tkeys)].reset_index(drop=True).to_dict(orient="records")
                    ctx, off_m, used_fb = CV3._build_cond_ctx_and_offset(mid, krows, smap)
                    prelim[mid] = (ctx, off_m, used_fb)
                    if not used_fb:
                        raw_offs.append(off_m)
                med_off = float(np.median(raw_offs)) if raw_offs else -30.0
                for mid, (ctx, off_m, used_fb) in prelim.items():
                    cond_ctx_off[(cond, mid)] = (ctx, med_off if used_fb else off_m)

            novs_A: dict[str, list[dict[str, Any]]] = {}
            novs_B: dict[str, list[dict[str, Any]]] = {}
            for mid in mols:
                df_m = by_mid.get(mid)
                if df_m is None or df_m.empty:
                    continue
                tkeys = truth.get(mid, set())
                krows_A = df_m.to_dict(orient="records")
                krows_B = df_m[~df_m["key"].astype(str).isin(tkeys)].reset_index(drop=True).to_dict(orient="records")
                for cond, krows, md, dst_map in (("A", krows_A, merged_A, novs_A), ("B", krows_B, merged_B, novs_B)):
                    glist = [g for g in md.get(mid, []) if not W9C._is_e180_parent_only(g, e180)]
                    _, off_m = cond_ctx_off[(cond, mid)]
                    fk_to_f: dict[int, tuple[float, int]] = {}
                    for kr in krows:
                        fki = int(kr["formula_key"]) & 0xFFFFFFFFFFFFFFFF
                        if fki not in fk_to_f:
                            fk_to_f[fki] = (float(kr.get("formula", 0.0) or 0.0), int(kr.get("formula_rank", 1)))
                    def_f = fk_to_f[int(krows[0]["formula_key"]) & 0xFFFFFFFFFFFFFFFF] if krows else (0.0, 1)
                    nlist = []
                    for g in glist:
                        sc = smap[(mid, str(g["key"]))]
                        sp_n = float(sc["raw_lin"] + off_m)
                        f_val, f_rnk = fk_to_f.get(int(g["formula_key"]), def_f)
                        gc = dict(g)
                        gc.update(sc)
                        gc["sp_neural"] = sp_n
                        gc["formula"] = f_val
                        gc["formula_rank"] = f_rnk
                        gc["sp_plus_f"] = sp_n + f_val
                        if gc.get("best_parent_key"):
                            all_parent_keys.add(str(gc["best_parent_key"]))
                        nlist.append(gc)
                    dst_map[mid] = nlist

            hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet"
            hide_codes, _ = read_hide(hide_p, mols, ref) if hide_p.is_file() else (None, None)
            ds_mode_payloads[(ds, mode)] = {
                "mols_df": mols_df, "mols": mols, "rk_df": rk_df, "by_mid": by_mid,
                "cond_ctx_off": cond_ctx_off, "novs_A": novs_A, "novs_B": novs_B,
                "hide_mol_pos": {m: i for i, m in enumerate(mols)}, "hide_codes": hide_codes,
            }

    tbl = pq.read_table(INPUTS / "clean" / "combined.parquet", columns=["molecule_key", "normalized_smiles"], filters=[("molecule_key", "in", sorted(all_parent_keys))])
    parent_smiles: dict[str, str] = {}
    for mk, smi in zip(tbl["molecule_key"].to_pylist(), tbl["normalized_smiles"].to_pylist()):
        if mk and smi and str(mk) not in parent_smiles:
            parent_smiles[str(mk)] = str(smi)

    needed_sims: dict[tuple[str, str], str] = {}
    for (_, _), pl in ds_mode_payloads.items():
        for nmap in (pl["novs_A"], pl["novs_B"]):
            for mid, novs in nmap.items():
                pols = {qs["polarity"] for qs in all_q_specs.get(mid, ())}
                if not pols or not novs:
                    continue
                sp_arr = np.array([float(g.get("sp_plus_f", -1e9)) for g in novs], dtype=np.float64)
                for ii in np.argsort(-sp_arr, kind="mergesort")[: PS.TOP_K_SIM]:
                    g = novs[int(ii)]
                    pk = g.get("best_parent_key")
                    if not pk or str(pk) not in parent_smiles:
                        continue
                    csmi = str(g.get("smiles", "") or "")
                    if not csmi:
                        continue
                    for pol in pols:
                        needed_sims[(str(pk), pol)] = parent_smiles[str(pk)]
                        needed_sims[(str(g["key"]), pol)] = csmi

    sims_e35 = E59._load_or_sim_casmi_shift_spectra(needed_sims)

    # Step 2: Evaluate hyg and v4_shift
    hyg_pol = W12V4.REACH_V3_P12_POLICY
    v4_pol = W12V4.REACH_V4_UNLOCKED_POLICY
    arm_results: dict[tuple[str, str, str], dict[str, Any]] = {}
    v4shift_adm: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}

    for (ds, mode), pl in ds_mode_payloads.items():
        mols_df, mols, rk_df, by_mid = pl["mols_df"], pl["mols"], pl["rk_df"], pl["by_mid"]
        cond_ctx_off = pl["cond_ctx_off"]
        PS.attach_live_shift_features(pl["novs_A"], all_q_specs, ref, parent_smiles, hide_mol_pos=pl["hide_mol_pos"], hide_codes=pl["hide_codes"], precomputed_sims=sims_e35)
        PS.attach_live_shift_features(pl["novs_B"], all_q_specs, ref, parent_smiles, hide_mol_pos=pl["hide_mol_pos"], hide_codes=pl["hide_codes"], precomputed_sims=sims_e35)
        base_rrA, _, base_h1A, _ = W9C._rr25_series(rk_df.to_dict(orient="records"), mols, truth)

        for tag, pol, use_shift in (("hyg", hyg_pol, False), ("v4_shift", v4_pol, True)):
            rows_A_all, rows_B_all = [], []
            for mid in mols:
                df_m = by_mid.get(mid)
                if df_m is None or df_m.empty:
                    continue
                tkeys = truth.get(mid, set())
                krows_A = df_m.to_dict(orient="records")
                krows_B = df_m[~df_m["key"].astype(str).isin(tkeys)].reset_index(drop=True).to_dict(orient="records")
                for cond, krows, nmap, dst in (("A", krows_A, pl["novs_A"], rows_A_all), ("B", krows_B, pl["novs_B"], rows_B_all)):
                    novs = nmap.get(mid, [])
                    if novs:
                        ctx, _ = cond_ctx_off[(cond, mid)]
                        X_v1 = LIR.extract_pool_features(novs, ctx, schema=LIR.FEATURE_SCHEMA_V1)
                        p_v1 = v1_spec.predict_proba(X_v1)
                        if use_shift:
                            X_sh = LIR.extract_pool_features(novs, ctx, schema=LIR.FEATURE_SCHEMA_V1_SHIFT)
                            p_use = 0.5 * p_v1 + 0.5 * sh_spec.predict_proba(X_sh)
                        else:
                            p_use = p_v1
                        adm = LIR.admit_specialist_candidates(krows, novs, p_use, pol, top_k=25)
                    else:
                        adm = [{**r, "is_generated": False} for r in krows[:25]]
                    if tag == "v4_shift":
                        v4shift_adm[(ds, mode, cond, mid)] = adm
                    for rnk, item in enumerate(adm, start=1):
                        dst.append({"molecule_id": mid, "rank": rnk, "key": str(item["key"]), "is_generated": bool(item.get("is_generated", False))})

            d_out = WORK_DIR / tag / mode / ds
            d_out.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), d_out / "molecules.parquet", compression="zstd")
            pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows_A_all), preserve_index=False), d_out / "ranked.parquet", compression="zstd")

            rrA, _, h1A, ngA = W9C._rr25_series(rows_A_all, mols, truth)
            rrB, h25B, _, _ = W9C._rr25_series(rows_B_all, mols, truth)
            H = rrA - base_rrA
            H_top1 = h1A - base_h1A
            net25 = 0.75 * H + 0.25 * rrB
            arm_results[(ds, mode, tag)] = {
                "rrA": rrA, "rrB": rrB, "H": H, "H_top1": H_top1, "net25": net25, "h25B": h25B, "ngA": ngA,
                "summary": {
                    "n": len(mols), "G_hit25": round(float(h25B.mean()), 4), "G_mrr25": round(float(rrB.mean()), 4),
                    "H_mrr25": round(float(H.mean()), 4), "H_top1": round(float(H_top1.mean()), 4),
                    "net_p25": round(float(net25.mean()), 4), "net_p25_ci95": W9C._boot_ci(net25),
                    "mean_gen_in_top25": round(float(ngA.mean()), 3),
                },
            }

    # Step 3: Apply #59 (identical to eval_casmi_w12_59.py) to get exact v4_shift_p59 baseline
    _log("=== Rebuilding exact v4_shift_p59 CASMI baseline ===")
    pidx59 = PPI.PredictedParentIndex(UNIFIED_STORE, polarities=("pos", "neg"))
    known_fk_cache: dict[int, set[str]] = {}
    def _kkeys(fk: int) -> set[str]:
        if fk not in known_fk_cache:
            lo, hi = idx.span(fk)
            known_fk_cache[fk] = set(idx.table.column("key").slice(lo, hi - lo).to_pylist()) if hi > lo else set()
        return known_fk_cache[fk]

    fb59_cands: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    top2_by_ds: dict[str, dict[str, list[int]]] = {}
    for ds in CASMI_DATASETS:
        er = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        spec_p = er / "spectra" / "spectra.parquet"
        fb_mids_union: set[str] = set()
        top2_fks: dict[str, list[int]] = {}
        for mode in ("noref", "twins"):
            if (ds, mode) not in ds_mode_payloads:
                continue
            pl = ds_mode_payloads[(ds, mode)]
            for mid in pl["mols"]:
                df_m = pl["by_mid"].get(mid)
                if df_m is None or df_m.empty:
                    continue
                for cond in ("A", "B"):
                    adm = v4shift_adm[(ds, mode, cond, mid)]
                    if (not any(bool(r.get("promoted", False)) for r in adm)) and (sum(1 for r in adm if bool(r.get("is_generated", False))) < 2):
                        fb_mids_union.add(mid)
                if mid not in top2_fks:
                    fks: list[int] = []
                    for fk in df_m["formula_key"].to_numpy(np.uint64).tolist():
                        fki = int(fk) & 0xFFFFFFFFFFFFFFFF
                        if fki not in fks:
                            fks.append(fki)
                            if len(fks) >= 2:
                                break
                    top2_fks[mid] = fks
        top2_by_ds[ds] = top2_fks
        fb_mids = sorted(fb_mids_union)
        if not fb_mids:
            continue
        flat_spec = VNS.load_flat_spectra(spec_p, fb_mids)
        excl_map = {m: set(truth.get(m, set())) for m in fb_mids}
        parents_fb, _ = PPI.find_predicted_grounded_parents(
            fb_mids, {m: top2_fks.get(m, []) for m in fb_mids}, flat_spec, pidx59,
            excluded_parent_keys_by_mol=excl_map, max_parents_per_mol=12, min_modcos=0.60, min_matched_peaks=4,
        )
        cands_fb, _ = PPI.generate_predicted_parent_candidates(parents_fb, idx=None, max_virtual_per_mol=64, max_products_per_parent=12)
        raw_unique: list[dict[str, Any]] = []
        seen_ds: set[tuple[str, str]] = set()
        for mid in fb_mids:
            for c in cands_fb.get(mid, ()):
                pair = (mid, str(c["key"]))
                if pair not in seen_ds:
                    seen_ds.add(pair)
                    raw_unique.append({**c, "molecule_id": mid})
        fl2_map: dict[tuple[str, str], float] = {}
        if raw_unique:
            u_mids = sorted({r["molecule_id"] for r in raw_unique})
            m2i = {m: i for i, m in enumerate(u_mids)}
            vmol = np.array([m2i[r["molecule_id"]] for r in raw_unique], dtype=np.int64)
            vsmis = [str(r["smiles"]) for r in raw_unique]
            spec_rk = read_spectra(resolve(er / "spectra"), u_mids, ranker_columns=True)
            fl_out = flare_scorer.score_shortlist(
                FLARE_V2_CKPT, vmol, np.ones(len(vsmis), dtype=bool), vsmis, spec_rk, len(u_mids),
                adduct_weights_table="formate_equal", pooling="weighted-mean",
                flare_mode="combined", strip_stereo=False, processes=N_WORKERS, cache_dir=False,
                log=lambda *_: None,
            )
            for rec, sc in zip(raw_unique, np.asarray(fl_out["flare_score"], dtype=np.float64).tolist()):
                fl2_map[(rec["molecule_id"], str(rec["key"]))] = float(sc) if math.isfinite(sc) else -1e9
        for mode in ("noref", "twins"):
            if (ds, mode) not in ds_mode_payloads:
                continue
            pl = ds_mode_payloads[(ds, mode)]
            for mid in fb_mids:
                if mid not in pl["by_mid"]:
                    continue
                tkeys = truth.get(mid, set())
                for cond, nmap in (("A", pl["novs_A"]), ("B", pl["novs_B"])):
                    adm = v4shift_adm[(ds, mode, cond, mid)]
                    if any(bool(r.get("promoted", False)) for r in adm) or sum(1 for r in adm if bool(r.get("is_generated", False))) >= 2:
                        continue
                    lkeys = {str(g["key"]) for g in nmap.get(mid, ())}
                    kept = []
                    for c in cands_fb.get(mid, ()):
                        ck = str(c["key"])
                        kset = _kkeys(int(c["formula_key"]))
                        if cond == "A" and ck in kset:
                            continue
                        if cond == "B" and ck in (kset - tkeys):
                            continue
                        if ck in lkeys:
                            continue
                        kept.append({**c, "_fl2": fl2_map.get((mid, ck), -1e9)})
                    kept.sort(key=lambda r: (-float(r["_fl2"]), -float(r.get("parent_modcos", 0.0)), str(r["key"])))
                    fb59_cands[(ds, mode, cond, mid)] = kept[:20]

    fb_p4_59 = DRS._build_predicted_parent_fallback_policy(4)
    p59_adm: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for (ds, mode), pl in ds_mode_payloads.items():
        mols_df, mols, rk_df, by_mid = pl["mols_df"], pl["mols"], pl["rk_df"], pl["by_mid"]
        cond_ctx_off = pl["cond_ctx_off"]
        base_rrA, _, base_h1A, _ = W9C._rr25_series(rk_df.to_dict(orient="records"), mols, truth)
        rows_A_all, rows_B_all = [], []
        for mid in mols:
            df_m = by_mid.get(mid)
            if df_m is None or df_m.empty:
                continue
            tkeys = truth.get(mid, set())
            krows_A = df_m.to_dict(orient="records")
            krows_B = df_m[~df_m["key"].astype(str).isin(tkeys)].reset_index(drop=True).to_dict(orient="records")
            for cond, krows, dst in (("A", krows_A, rows_A_all), ("B", krows_B, rows_B_all)):
                cur_adm = v4shift_adm[(ds, mode, cond, mid)]
                cands59 = fb59_cands.get((ds, mode, cond, mid), [])
                if cands59:
                    ctx, off_m = cond_ctx_off[(cond, mid)]
                    fk_to_f = {}
                    for kr in krows:
                        fki = int(kr["formula_key"])
                        if fki not in fk_to_f:
                            fk_to_f[fki] = (float(kr.get("formula", 0.0) or 0.0), int(kr.get("formula_rank", 1)))
                    def_f = fk_to_f[int(krows[0]["formula_key"])] if krows else (0.0, 1)
                    nov59 = []
                    for c in cands59:
                        sc = smap.get((mid, str(c["key"])))
                        if sc is None or not math.isfinite(float(sc["raw_lin"])):
                            continue
                        sp_n = float(sc["raw_lin"] + off_m)
                        f_val, f_rnk = fk_to_f.get(int(c["formula_key"]), def_f)
                        nov59.append({
                            **c, **sc, "sp_neural": sp_n, "formula": f_val, "formula_rank": f_rnk,
                            "sp_plus_f": sp_n + f_val, "has_vnp1": True, "has_vnp2": False,
                            "has_regio": False, "n_routes": 1, "is_generated": True, "prior": 0.0,
                            "promoted": False, "source": "predicted_vnp1",
                        })
                    if nov59:
                        X59 = LIR.extract_pool_features(nov59, ctx, schema=LIR.FEATURE_SCHEMA_V1)
                        p59 = v1_spec.predict_proba(X59)
                        live_gen_by_key = {str(r["key"]): r for r in cur_adm if bool(r.get("is_generated", False))}
                        raw_adm = LIR.admit_specialist_candidates(cur_adm, nov59, p59, fb_p4_59, top_k=25)
                        adm = [
                            (dict(live_gen_by_key[str(r["key"])]) if (not r.get("is_generated") and str(r["key"]) in live_gen_by_key) else r)
                            for r in raw_adm
                        ]
                    else:
                        adm = cur_adm
                else:
                    adm = cur_adm
                p59_adm[(ds, mode, cond, mid)] = adm
                for rnk, item in enumerate(adm, start=1):
                    dst.append({"molecule_id": mid, "rank": rnk, "key": str(item["key"]), "is_generated": bool(item.get("is_generated", False))})

        d_out = WORK_DIR / "v4_shift_p59" / mode / ds
        d_out.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), d_out / "molecules.parquet", compression="zstd")
        pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows_A_all), preserve_index=False), d_out / "ranked.parquet", compression="zstd")
        rrA, _, h1A, ngA = W9C._rr25_series(rows_A_all, mols, truth)
        rrB, h25B, _, _ = W9C._rr25_series(rows_B_all, mols, truth)
        H = rrA - base_rrA
        H_top1 = h1A - base_h1A
        net25 = 0.75 * H + 0.25 * rrB
        arm_results[(ds, mode, "v4_shift_p59")] = {
            "rrA": rrA, "rrB": rrB, "H": H, "H_top1": H_top1, "net25": net25, "h25B": h25B, "ngA": ngA,
            "summary": {
                "n": len(mols), "G_hit25": round(float(h25B.mean()), 4), "G_mrr25": round(float(rrB.mean()), 4),
                "H_mrr25": round(float(H.mean()), 4), "H_top1": round(float(H_top1.mean()), 4),
                "net_p25": round(float(net25.mean()), 4), "net_p25_ci95": W9C._boot_ci(net25),
                "mean_gen_in_top25": round(float(ngA.mean()), 3),
            },
        }

    # Step 4: Run #22 formula rescue strictly on remaining fallback queries (!promoted & n_live_after_p59 < 2)
    _log("=== Generating #22 Formula Rescue on remaining CASMI fallback queries (!promoted & n_live<2) ===")
    fb22_cands: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    to_score_22: dict[str, dict[tuple[str, str], str]] = {ds: {} for ds in CASMI_DATASETS}

    for ds in CASMI_DATASETS:
        er = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        spec_p = er / "spectra" / "spectra.parquet"
        fb_mids_all: set[str] = set()
        for mode in ("noref", "twins"):
            if (ds, mode) not in ds_mode_payloads:
                continue
            pl = ds_mode_payloads[(ds, mode)]
            for mid in pl["mols"]:
                for cond in ("A", "B"):
                    adm = p59_adm.get((ds, mode, cond, mid))
                    if adm is None:
                        continue
                    if (not any(bool(r.get("promoted", False)) for r in adm)) and (sum(1 for r in adm if bool(r.get("is_generated", False))) < 2):
                        fb_mids_all.add(mid)
        ds_mols = sorted(fb_mids_all)
        _log(f"[{ds}] #22 fallback union molecules after #59: {len(ds_mols)}")
        if not ds_mols:
            continue
        del_map = {m: set(truth.get(m, set())) for m in ds_mols}
        covered = {m: top2_by_ds[ds].get(m, []) for m in ds_mols}
        windows = FRG.formula_windows_from_stage(er / "formula", ds_mols)
        rank_a, rank_b = _casmi_formula_rankings(ds, ds_mols, idx, del_map)
        fs_all = VNS.load_flat_spectra(spec_p, ds_mols)
        ms2_ev = GR.detect_ms2_conjugate_evidence(ds_mols, fs_all)

        for mode in ("noref", "twins"):
            if (ds, mode) not in ds_mode_payloads:
                continue
            pl = ds_mode_payloads[(ds, mode)]
            for cond, nmap in (("B", pl["novs_B"]), ("A", pl["novs_A"])):
                mols_c = [
                    m for m in ds_mols
                    if (ds, mode, cond, m) in p59_adm
                    and (not any(bool(r.get("promoted", False)) for r in p59_adm[(ds, mode, cond, m)]))
                    and (sum(1 for r in p59_adm[(ds, mode, cond, m)] if bool(r.get("is_generated", False))) < 2)
                ]
                if not mols_c:
                    continue
                hid_c, _ = read_hide(er / f"hide_{mode}.parquet", mols_c, ref)
                pool_c, _ = FRG.run_formula_rescue_stage1(
                    mols_c,
                    VNS.load_flat_spectra(spec_p, mols_c),
                    ref,
                    ref_pidx,
                    idx,
                    P1_22.BENCH_CFG,
                    windows_by_mol=windows,
                    ranking_by_mol=rank_b if cond == "B" else rank_a,
                    covered_by_mol=covered,
                    hidden=hid_c,
                    excluded_parent_keys_by_mol=del_map if cond == "B" else None,
                    deleted_keys_by_mol=del_map if cond == "B" else None,
                    mass_index=mass_index,
                    mmp_lib=mmp_lib,
                    ms2_evidence_by_mol=ms2_ev,
                    processes=N_WORKERS,
                )
                for mid in mols_c:
                    rows = pool_c.get(mid, [])
                    if not rows:
                        continue
                    lkeys = {str(g["key"]) for g in nmap.get(mid, ())}
                    ckeys = {str(r["key"]) for r in p59_adm[(ds, mode, cond, mid)]}
                    allowed = max(0, min(16, 32 - len(lkeys)))
                    kept = []
                    seen: set[str] = set()
                    for r in rows:
                        ck = str(r["key"])
                        if ck in lkeys or ck in ckeys or ck in seen:
                            continue
                        if cond == "B" and str(r.get("parent_key", "")) in del_map[mid]:
                            raise RuntimeError(f"Answer parent leak in CASMI #22 {ds}/{mode}/{cond}/{mid}")
                        seen.add(ck)
                        kept.append(r)
                        if len(kept) >= allowed:
                            break
                    if kept:
                        fb22_cands[(ds, mode, cond, mid)] = kept
                        for r in kept:
                            pair = (mid, str(r["key"]))
                            if pair not in smap:
                                to_score_22[ds][pair] = str(r["smiles"])

    tot_new_22 = sum(len(v) for v in to_score_22.values())
    _log(f"=== Total net-new uncached CASMI #22 fallback pairs: {tot_new_22} ({ {k: len(v) for k, v in to_score_22.items()} }) ===")
    if tot_new_22 > 4000:
        raise RuntimeError(f"Too many net-new CASMI #22 pairs ({tot_new_22} > 4000) for local CPU")

    # Step 5: Score net-new CASMI #22 pairs locally on CPU
    for ds, pair_map in to_score_22.items():
        if not pair_map:
            continue
        c_dir = WORK_OUT / "casmi_stage2_local_22" / ds
        c_dir.mkdir(parents=True, exist_ok=True)
        cand_pq = c_dir / "candidates.parquet"
        scores_pq = c_dir / "scores.parquet"
        rows_df = pd.DataFrame([{"molecule_id": m, "key": k, "smiles": s} for (m, k), s in sorted(pair_map.items())])
        pq.write_table(pa.Table.from_pandas(rows_df, preserve_index=False), cand_pq, compression="zstd")
        if not scores_pq.is_file() or len(pq.read_table(scores_pq)) != len(rows_df):
            _log(f"[{ds}] Scoring {len(rows_df)} net-new CASMI #22 pairs locally on CPU ({N_WORKERS} workers)...")
            CBS.score_candidates_local(
                candidates_path=cand_pq,
                out_dir=c_dir,
                dataset=ds,
                view="up_to_3_spectra",
                profile="wave_d_s4",
                scorers_sel=CBS.DEFAULT_SCORERS,
                device="cpu",
                threads=1,
                processes=N_WORKERS,
                use_local_stores=False,
                casmi_locked=args.casmi_locked,
                reviewer_pass_record=args.reviewer_pass_record,
            )
        _add_scores_to_smap(pq.read_table(scores_pq).to_pandas(), smap)

    # Step 6: Evaluate v4_shift_p59_fb (`#22` on top of `v4_shift_p59`) and compare vs `v4_shift_p59` & `hyg`
    out: dict[str, Any] = {
        "reviewer_pass_record": str(args.reviewer_pass_record),
        "n_new_casmi_22_pairs": tot_new_22,
        "by_ds_new_22_pairs": {k: len(v) for k, v in to_score_22.items()},
        "datasets": {},
    }
    for ds in CASMI_DATASETS:
        out["datasets"][ds] = {}
        for mode in ("noref", "twins"):
            if (ds, mode) not in ds_mode_payloads:
                continue
            pl = ds_mode_payloads[(ds, mode)]
            mols_df, mols, rk_df, by_mid = pl["mols_df"], pl["mols"], pl["rk_df"], pl["by_mid"]
            cond_ctx_off = pl["cond_ctx_off"]
            base_rrA, _, base_h1A, _ = W9C._rr25_series(rk_df.to_dict(orient="records"), mols, truth)

            rows_A_all, rows_B_all = [], []
            n_fb_adm_A, n_fb_adm_B = 0, 0
            for mid in mols:
                df_m = by_mid.get(mid)
                if df_m is None or df_m.empty:
                    continue
                tkeys = truth.get(mid, set())
                krows_A = df_m.to_dict(orient="records")
                krows_B = df_m[~df_m["key"].astype(str).isin(tkeys)].reset_index(drop=True).to_dict(orient="records")
                for cond, krows, dst in (("A", krows_A, rows_A_all), ("B", krows_B, rows_B_all)):
                    cur_adm = p59_adm[(ds, mode, cond, mid)]
                    cands22 = fb22_cands.get((ds, mode, cond, mid), [])
                    if cands22:
                        ctx, off_m = cond_ctx_off[(cond, mid)]
                        fk_to_f = {}
                        for kr in krows:
                            fki = int(kr["formula_key"])
                            if fki not in fk_to_f:
                                fk_to_f[fki] = (float(kr.get("formula", 0.0) or 0.0), int(kr.get("formula_rank", 1)))
                        def_f = fk_to_f[int(krows[0]["formula_key"])] if krows else (0.0, 1)
                        nov22 = []
                        for r in cands22:
                            sc = smap.get((mid, str(r["key"])))
                            if sc is None or not math.isfinite(float(sc["raw_lin"])):
                                continue
                            sp_n = float(sc["raw_lin"] + off_m)
                            f_val, f_rnk = fk_to_f.get(int(r["formula_key"]), def_f)
                            fams = list(r.get("families") or ([r["family"]] if r.get("family") else []))
                            gc: dict[str, Any] = {
                                **sc,
                                "molecule_id": mid,
                                "key": str(r["key"]),
                                "smiles": str(r["smiles"]),
                                "formula_key": int(r["formula_key"]),
                                "sources": [P2_22.FAMILY_FLAGS[f][0] for f in fams if f in P2_22.FAMILY_FLAGS],
                                "has_vnp1": False, "has_vnp2": False, "has_regio": False,
                                "has_glyco_parent": False, "has_glyco_core": False,
                                "has_mmp_parent": False, "has_mmp_seed": False,
                                "parent_modcos": float(r.get("parent_modcos", 0.0) or 0.0),
                                "parent_n_matched": int(r.get("parent_n_matched", 0) or 0),
                                "n_routes": int(r.get("n_routes", 1) or 1),
                                "min_seed_rank": 99,
                                "best_parent_key": str(r.get("parent_key", "") or ""),
                                "best_reaction": str(r.get("best_reaction", "") or ""),
                                "sp_neural": sp_n, "formula": f_val, "formula_rank": f_rnk, "sp_plus_f": sp_n + f_val,
                            }
                            for f in fams:
                                if f in P2_22.FAMILY_FLAGS:
                                    gc[P2_22.FAMILY_FLAGS[f][1]] = True
                            nov22.append(gc)
                        if nov22:
                            X22 = LIR.extract_pool_features(nov22, ctx, schema=LIR.FEATURE_SCHEMA_V1)
                            p22 = v1_spec.predict_proba(X22)
                            live_gen_by_key = {str(r["key"]): r for r in cur_adm if bool(r.get("is_generated", False))}
                            rem_slots = max(0, 2 - len(live_gen_by_key))
                            if rem_slots > 0:
                                fb_pol = LIR.SpecialistAdmissionPolicy(
                                    kmax=rem_slots, protect_top_m=3, min_place=4, protect_library_hits=True,
                                    prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
                                    min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5,
                                    tier3_prob=0.70, tier2_prob=0.90, tier2_margin=1.5,
                                    tier1_prob=None, tier1_margin=2.5, tail_kmax=None,
                                )
                                raw_adm = LIR.admit_specialist_candidates(cur_adm, nov22, p22, fb_pol, top_k=25)
                                adm = [
                                    (dict(live_gen_by_key[str(r["key"])]) if (not r.get("is_generated") and str(r["key"]) in live_gen_by_key) else r)
                                    for r in raw_adm
                                ]
                                added = sum(1 for r in adm if r.get("is_generated")) - len(live_gen_by_key)
                                if cond == "A":
                                    n_fb_adm_A += max(0, added)
                                else:
                                    n_fb_adm_B += max(0, added)
                            else:
                                adm = cur_adm
                        else:
                            adm = cur_adm
                    else:
                        adm = cur_adm
                    for rnk, item in enumerate(adm, start=1):
                        dst.append({"molecule_id": mid, "rank": rnk, "key": str(item["key"]), "is_generated": bool(item.get("is_generated", False))})

            d_out = WORK_DIR / "v4_shift_p59_fb" / mode / ds
            d_out.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), d_out / "molecules.parquet", compression="zstd")
            pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows_A_all), preserve_index=False), d_out / "ranked.parquet", compression="zstd")

            rrA, _, h1A, ngA = W9C._rr25_series(rows_A_all, mols, truth)
            rrB, h25B, _, _ = W9C._rr25_series(rows_B_all, mols, truth)
            H = rrA - base_rrA
            H_top1 = h1A - base_h1A
            net25 = 0.75 * H + 0.25 * rrB
            res_fb = {
                "rrA": rrA, "rrB": rrB, "H": H, "H_top1": H_top1, "net25": net25, "h25B": h25B, "ngA": ngA,
                "summary": {
                    "n": len(mols), "G_hit25": round(float(h25B.mean()), 4), "G_mrr25": round(float(rrB.mean()), 4),
                    "H_mrr25": round(float(H.mean()), 4), "H_top1": round(float(H_top1.mean()), 4),
                    "net_p25": round(float(net25.mean()), 4), "net_p25_ci95": W9C._boot_ci(net25),
                    "mean_gen_in_top25": round(float(ngA.mean()), 3),
                    "n_fb22_adm_A": n_fb_adm_A, "n_fb22_adm_B": n_fb_adm_B,
                },
            }
            res_hyg = arm_results[(ds, mode, "hyg")]
            res_p59 = arm_results[(ds, mode, "v4_shift_p59")]

            def _paired(a_d, b_d):
                d_net = a_d["net25"] - b_d["net25"]
                return {
                    "n": len(mols), "base_net25": round(float(b_d["net25"].mean()), 4),
                    "cand_net25": round(float(a_d["net25"].mean()), 4),
                    "delta_net25": round(float(d_net.mean()), 4),
                    "delta_net25_ci95": W9C._boot_ci(d_net),
                    "delta_H": round(float((a_d["H"] - b_d["H"]).mean()), 4),
                    "delta_H_top1": round(float((a_d["H_top1"] - b_d["H_top1"]).mean()), 4),
                    "n_better": int((d_net > 1e-12).sum()), "n_worse": int((d_net < -1e-12).sum()),
                }

            rec_m = {
                "hyg": res_hyg["summary"], "v4_shift_p59": res_p59["summary"], "v4_shift_p59_fb": res_fb["summary"],
                "paired_fb_vs_p59": _paired(res_fb, res_p59),
                "paired_fb_vs_hyg": _paired(res_fb, res_hyg),
            }
            out["datasets"][ds][mode] = rec_m
            pp = rec_m["paired_fb_vs_p59"]
            ph = rec_m["paired_fb_vs_hyg"]
            _log(
                f"[{ds}/{mode}] hyg={res_hyg['summary']['net_p25']:.4f} p59={res_p59['summary']['net_p25']:.4f} p59_fb={res_fb['summary']['net_p25']:.4f} | "
                f"vs_p59={pp['delta_net25']:+.4f}{pp['delta_net25_ci95']} (+{pp['n_better']}/-{pp['n_worse']}) | "
                f"vs_hyg={ph['delta_net25']:+.4f}{ph['delta_net25_ci95']} (+{ph['n_better']}/-{ph['n_worse']}) | "
                f"H={res_fb['summary']['H_mrr25']:+.4f} H_top1={res_fb['summary']['H_top1']:+.4f} genA={res_fb['summary']['mean_gen_in_top25']:.3f}"
            )

    for ref_tag in ("v4_shift_p59", "hyg"):
        dirs_json = HERE / f"judge_dirs_casmi_reach_v4_shift_p59_fb_vs_{ref_tag}.json"
        subprocess.run(
            [
                sys.executable, "-I", str(WT / "pipeline" / "evaluation" / "judge.py"), "dirs",
                "--base-noref-dir", str(WORK_DIR / ref_tag / "noref"),
                "--noref-dir", str(WORK_DIR / "v4_shift_p59_fb" / "noref"),
                "--base-twins-dir", str(WORK_DIR / ref_tag / "twins"),
                "--twins-dir", str(WORK_DIR / "v4_shift_p59_fb" / "twins"),
                "--datasets", "casmi2022_transfer,casmi2017",
                "--casmi-locked",
                "--reviewer-pass-record", str(args.reviewer_pass_record),
                "--out-json", str(dirs_json),
                "--no-log",
            ],
            check=True,
        )
        out[f"judge_dirs_vs_{ref_tag}"] = json.loads(dirs_json.read_text(encoding="utf-8"))

    out["elapsed_seconds"] = round(time.time() - t0, 1)
    DC._atomic_write_json(HERE / "casmi_external_check.json", out)
    _log(f"Saved casmi_external_check.json in {out['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
