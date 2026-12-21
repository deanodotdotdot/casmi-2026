"""Single locked pre-merge external CASMI check for W12-#59
(`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59` vs `reach_v4_shift` and `reach_v3_p12_hygiene`).

Enforces BOTH `judge.enforce_casmi_guard` and `colab_batch_score.enforce_casmi_lock` with
`--casmi-locked --reviewer-pass-record <path>` BEFORE reading any CASMI file.

0.0 CU CPU-only; zero fitting or tuning on CASMI; strict Condition B answer masking.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
if str(WT) not in sys.path:
    sys.path.insert(0, str(WT))

from pipeline.threading_guard import configure_worker_threads, mp_worker_initializer

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.flare import scorer as flare_scorer
from pipeline.formula_to_isomer import predicted_parent_index as PPI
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
from pipeline.paths import GLACIER_V2_NEG_STORE, GLACIER_V2_POS_STORE, INPUTS, OUT
from pipeline.results.track2_w12_reach_v4_unlocked import eval_casmi_w12_reach_v4 as W12V4
from pipeline.results.track2_w8a_shift_slot import run_part2_double_diff_shift as P36
from pipeline.results.track2_w9e_formula_reach import eval_casmi_w9e_hygiene as W9C
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A

CASMI_DATASETS: tuple[str, ...] = ("casmi2022_transfer", "casmi2017")
CASMI_CACHE = INPUTS / "casmi_reach_v2_cache"
SPEC_V1_DIR = INPUTS / "track2_reach_v3_placement" / "production_specialist_live_tiered"
SPEC_SHIFT_DIR = INPUTS / "track2_w12_idea36_parent_shift" / "production_specialist_v1_shift"
FLARE_V2_CKPT = INPUTS / "flare" / "flare_v2_ema.pt"
WORK_OUT = OUT / "w12_coconut_glacier_parents"
UNIFIED_STORE = WORK_OUT / "coconut_glacier_parents.parquet"
WORK_DIR = WORK_OUT / "casmi_dirs"
DEV_SIM_CACHE = OUT / "track2_w12_idea36_parent_shift" / "glacier_v2_shift_sim_cache.parquet"
CASMI_SIM_CACHE = WORK_OUT / "casmi_glacier_v2_shift_sim_cache.parquet"
N_WORKERS = 12


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_or_sim_casmi_shift_spectra(
    needed: dict[tuple[str, str], str],
) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    sims: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for cp in (DEV_SIM_CACHE, CASMI_SIM_CACHE):
        if cp.is_file():
            df = pq.read_table(cp).to_pandas()
            for r in df.itertuples(index=False):
                kp = (str(r.molecule_key), str(r.polarity))
                if kp in needed and kp not in sims:
                    m = np.asarray(r.mz, dtype=np.float64)
                    w = np.sqrt(np.maximum(np.asarray(r.intensity, dtype=np.float64), 0.0))
                    nrm = float(np.linalg.norm(w))
                    if nrm > 0.0:
                        w = w / nrm
                    sims[kp] = (m, w)

    missing = {kp: smi for kp, smi in needed.items() if kp not in sims}
    new_rows: list[tuple[str, str, list[float], list[float]]] = []
    if missing:
        for pol, sdir in (("pos", GLACIER_V2_POS_STORE / "timsTOF" / "e35"), ("neg", GLACIER_V2_NEG_STORE / "MH_neg" / "timsTOF" / "e35")):
            want = {k for k, p in missing if p == pol}
            if not want or not sdir.is_dir():
                continue
            for pf in sorted(sdir.rglob("*.parquet")):
                t = pq.read_table(pf, columns=["molecule_key", "mz", "intensity"])
                mkeys = t["molecule_key"].to_pylist()
                hit_idx = [i for i, k in enumerate(mkeys) if str(k) in want and (str(k), pol) not in sims]
                if not hit_idx:
                    continue
                sub = t.take(hit_idx).to_pandas()
                for r in sub.itertuples(index=False):
                    k = str(r.molecule_key)
                    if (k, pol) in sims:
                        continue
                    mz_p, w_p = PS.prep_spectrum(r.mz, r.intensity, top_n=80, floor=0.002)
                    sims[(k, pol)] = (mz_p, w_p)
                    new_rows.append((k, pol, mz_p.astype(np.float32).tolist(), (w_p * w_p).astype(np.float32).tolist()))
        missing = {kp: smi for kp, smi in needed.items() if kp not in sims}

    if missing:
        by_pol: dict[str, list[tuple[str, str]]] = {"pos": [], "neg": []}
        for (k, pol), smi in sorted(missing.items()):
            by_pol[pol].append((k, smi))
        tasks = []
        for pol in ("pos", "neg"):
            arr = by_pol[pol]
            if not arr:
                continue
            csz = max(24, (len(arr) + N_WORKERS * 4 - 1) // (N_WORKERS * 4))
            for i in range(0, len(arr), csz):
                tasks.append((pol, arr[i : i + csz]))
        _log(f"Simulating {len(missing):,} missing CASMI #36 SMILES on {N_WORKERS} CPU workers...")
        t_s = time.time()
        with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=mp_worker_initializer) as ex:
            for part in ex.map(P36._sim_worker, tasks):
                new_rows.extend(part)
                for k, pol, ml, il in part:
                    m = np.asarray(ml, dtype=np.float64)
                    w = np.sqrt(np.maximum(np.asarray(il, dtype=np.float64), 0.0))
                    nrm = float(np.linalg.norm(w))
                    if nrm > 0.0:
                        w = w / nrm
                    sims[(k, pol)] = (m, w)
        _log(f"Simulated {len(missing):,} CASMI #36 SMILES in {time.time() - t_s:.1f}s")

    if new_rows:
        CASMI_SIM_CACHE.parent.mkdir(parents=True, exist_ok=True)
        seen = set()
        out_rows = []
        for k, pol, ml, il in new_rows:
            if (k, pol) not in seen:
                seen.add((k, pol))
                out_rows.append({"molecule_key": k, "polarity": pol, "mz": ml, "intensity": il})
        DC._atomic_write_parquet(CASMI_SIM_CACHE, pd.DataFrame(out_rows))
    return sims


def main() -> int:
    ap = argparse.ArgumentParser(description="Single locked external CASMI read for W12-#59")
    ap.add_argument("--casmi-locked", action="store_true", required=True)
    ap.add_argument("--reviewer-pass-record", type=Path, required=True)
    args = ap.parse_args()

    for ds in CASMI_DATASETS:
        judge.enforce_casmi_guard(datasets=[ds], casmi_locked=args.casmi_locked, reviewer_pass_record=args.reviewer_pass_record)
        CBS.enforce_casmi_lock(dataset=ds, casmi_locked=args.casmi_locked, reviewer_pass_record=args.reviewer_pass_record)

    t0 = time.time()
    e180 = frozenset(R51A._load_e180())
    truth = judge._load_truth_keys(list(CASMI_DATASETS))
    CV3 = W9C._load_casmi_v3_module()
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    idx = Index(INPUTS / "formula_to_isomer" / "index")

    comb_dir = CASMI_CACHE / "colab_plan" / "combined"
    score_df, score_prov = CV3._verify_and_load_scores(comb_dir / "out", comb_dir / "candidates.parquet")
    v1_spec, _, _ = LIR.load_production_specialist(SPEC_V1_DIR, prefer_json=True)
    sh_spec, _, _ = LIR.load_production_specialist(SPEC_SHIFT_DIR, prefer_json=True)
    assert sh_spec.feature_schema == LIR.FEATURE_SCHEMA_V1_SHIFT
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

    pool_dir = CASMI_CACHE / "pools"
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {
        "schema_version": "w12_59_casmi_external_check/v1",
        "reviewer_pass_record": str(args.reviewer_pass_record),
        "score_provenance": score_prov,
        "datasets": {},
    }

    # Step 1: Load CASMI payloads & attach #36 shift features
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

    tbl = pq.read_table(
        INPUTS / "clean" / "combined.parquet",
        columns=["molecule_key", "normalized_smiles"],
        filters=[("molecule_key", "in", sorted(all_parent_keys))],
    )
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
    sims = _load_or_sim_casmi_shift_spectra(needed_sims)

    # Step 2: Run hyg and v4_shift to identify exact !promoted & n_live < 2 fallback molecules
    v4shift_adm: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}  # (ds, mode, cond, mid) -> adm
    arm_results: dict[tuple[str, str, str], dict[str, Any]] = {}

    for ds in CASMI_DATASETS:
        for mode in ("noref", "twins"):
            if (ds, mode) not in ds_mode_payloads:
                continue
            pl = ds_mode_payloads[(ds, mode)]
            mols_df, mols, rk_df, by_mid = pl["mols_df"], pl["mols"], pl["rk_df"], pl["by_mid"]
            cond_ctx_off = pl["cond_ctx_off"]
            PS.attach_live_shift_features(pl["novs_A"], all_q_specs, ref, parent_smiles, hide_mol_pos=pl["hide_mol_pos"], hide_codes=pl["hide_codes"], precomputed_sims=sims)
            PS.attach_live_shift_features(pl["novs_B"], all_q_specs, ref, parent_smiles, hide_mol_pos=pl["hide_mol_pos"], hide_codes=pl["hide_codes"], precomputed_sims=sims)
            base_rrA, _, base_h1A, _ = W9C._rr25_series(rk_df.to_dict(orient="records"), mols, truth)

            for tag, pol, use_sh in (
                ("hyg", W12V4.REACH_V3_P12_POLICY, False),
                ("v4_shift", W12V4.REACH_V4_UNLOCKED_POLICY, True),
            ):
                rows_A_all, rows_B_all = [], []
                for mid in mols:
                    df_m = by_mid.get(mid)
                    if df_m is None or df_m.empty:
                        continue
                    tkeys = truth.get(mid, set())
                    krows_A = df_m.to_dict(orient="records")
                    krows_B = df_m[~df_m["key"].astype(str).isin(tkeys)].reset_index(drop=True).to_dict(orient="records")
                    for cond, krows, nmap, dst in (("A", krows_A, pl["novs_A"], rows_A_all), ("B", krows_B, pl["novs_B"], rows_B_all)):
                        novels = nmap.get(mid, [])
                        ctx, _ = cond_ctx_off[(cond, mid)]
                        k_ready = [{**kr, "sp_plus_f": LIR.known_pure_sp_plus_f(kr)} for kr in krows]
                        if novels:
                            X1 = LIR.extract_pool_features(novels, ctx, schema=LIR.FEATURE_SCHEMA_V1)
                            probs = v1_spec.predict_proba(X1)
                            if use_sh:
                                Xsh = LIR.extract_pool_features(novels, ctx, schema=LIR.FEATURE_SCHEMA_V1_SHIFT)
                                probs = 0.5 * probs + 0.5 * sh_spec.predict_proba(Xsh)
                            adm = LIR.admit_specialist_candidates(k_ready, novels, probs, pol, top_k=25)
                        else:
                            adm = [{**kr, "is_generated": False} for kr in k_ready[:25]]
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

    # Step 3: Load Unified Pos+Neg PredictedParentIndex & generate #59 fallback candidates on CASMI
    _log("=== Loading Unified Pos+Neg PredictedParentIndex (839,012 rows) for CASMI #59 fallback ===")
    pidx = PPI.PredictedParentIndex(UNIFIED_STORE, polarities=("pos", "neg"))
    known_fk_cache: dict[int, set[str]] = {}
    def _kkeys(fk: int) -> set[str]:
        if fk not in known_fk_cache:
            lo, hi = idx.span(fk)
            known_fk_cache[fk] = set(idx.table.column("key").slice(lo, hi - lo).to_pylist()) if hi > lo else set()
        return known_fk_cache[fk]

    fb_cands_by_ds_mode_cond: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    to_score_by_ds: dict[str, dict[tuple[str, str], str]] = {ds: {} for ds in CASMI_DATASETS}

    for ds in CASMI_DATASETS:
        er = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        spec_p = er / "spectra" / "spectra.parquet"
        # Union of all fallback molecules across modes/conds for this dataset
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
                    # Top-2 formula keys from ranked table (sorted by rank)
                    fks: list[int] = []
                    for fk in df_m["formula_key"].to_numpy(np.uint64).tolist():
                        fki = int(fk) & 0xFFFFFFFFFFFFFFFF
                        if fki not in fks:
                            fks.append(fki)
                            if len(fks) >= 2:
                                break
                    top2_fks[mid] = fks

        fb_mids = sorted(fb_mids_union)
        _log(f"[{ds}] #59 fallback union molecules: {len(fb_mids)}")
        if not fb_mids:
            continue
        flat_spec = VNS.load_flat_spectra(spec_p, fb_mids)
        # Strict Condition B answer masking against CASMI true answers!
        excl_map = {m: set(truth.get(m, set())) for m in fb_mids}
        parents_fb, pst = PPI.find_predicted_grounded_parents(
            fb_mids, {m: top2_fks.get(m, []) for m in fb_mids}, flat_spec, pidx,
            excluded_parent_keys_by_mol=excl_map, max_parents_per_mol=12, min_modcos=0.60, min_matched_peaks=4,
        )
        cands_fb, _ = PPI.generate_predicted_parent_candidates(parents_fb, idx=None, max_virtual_per_mol=64, max_products_per_parent=12)

        # Score raw candidates with FLARE v2 once per dataset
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
                    top20 = kept[:20]
                    fb_cands_by_ds_mode_cond[(ds, mode, cond, mid)] = top20
                    for r in top20:
                        pair = (mid, str(r["key"]))
                        if pair not in smap:
                            to_score_by_ds[ds][pair] = str(r["smiles"])

    tot_new_casmi = sum(len(v) for v in to_score_by_ds.values())
    _log(f"=== Total net-new uncached CASMI #59 fallback pairs: {tot_new_casmi} ({ {k: len(v) for k, v in to_score_by_ds.items()} }) ===")
    if tot_new_casmi > 4000:
        raise RuntimeError(f"Too many net-new CASMI pairs ({tot_new_casmi} > 4000) for local CPU; offload to Colab")

    # Step 4: Score net-new uncached CASMI #59 pairs locally via colab_batch_score.py --mode local
    for ds, pair_map in to_score_by_ds.items():
        if not pair_map:
            continue
        c_dir = WORK_OUT / "casmi_stage2_local" / ds
        c_dir.mkdir(parents=True, exist_ok=True)
        cand_pq = c_dir / "candidates.parquet"
        scores_pq = c_dir / "scores.parquet"
        rows_df = pd.DataFrame([{"molecule_id": m, "key": k, "smiles": s} for (m, k), s in sorted(pair_map.items())])
        pq.write_table(pa.Table.from_pandas(rows_df, preserve_index=False), cand_pq, compression="zstd")
        if not scores_pq.is_file() or len(pq.read_table(scores_pq)) != len(rows_df):
            _log(f"[{ds}] Scoring {len(rows_df)} net-new CASMI #59 pairs locally on CPU ({N_WORKERS} workers)...")
            CBS.score_candidates_local(
                candidates_path=cand_pq,
                out_dir=c_dir,
                dataset=ds,
                view="up_to_3_spectra",
                profile="wave_d_s4",
                scorers_sel=CBS.DEFAULT_SCORERS,
                device="cpu",
                threads=N_WORKERS,
                processes=N_WORKERS,
                use_local_stores=True,
                casmi_locked=args.casmi_locked,
                reviewer_pass_record=args.reviewer_pass_record,
            )
        sdf = pq.read_table(scores_pq).to_pandas()
        _add_scores_to_smap(sdf, smap)

    # Step 5: Evaluate v4_shift_p59 (`min_place=4`) and compare vs `v4_shift` and `hyg`
    fb_p4 = DRS._build_predicted_parent_fallback_policy(4)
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
                    cur_adm = v4shift_adm[(ds, mode, cond, mid)]
                    cands59 = fb_cands_by_ds_mode_cond.get((ds, mode, cond, mid), [])
                    if cands59:
                        ctx, off_m = cond_ctx_off[(cond, mid)]
                        fk_to_f: dict[int, tuple[float, int]] = {}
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
                            gc = {
                                **c, **sc, "sp_neural": sp_n, "formula": f_val, "formula_rank": f_rnk,
                                "sp_plus_f": sp_n + f_val, "has_vnp1": True, "has_vnp2": False,
                                "has_regio": False, "n_routes": 1, "is_generated": True, "prior": 0.0,
                                "promoted": False, "source": "predicted_vnp1",
                            }
                            nov59.append(gc)
                        if nov59:
                            X59 = LIR.extract_pool_features(nov59, ctx, schema=LIR.FEATURE_SCHEMA_V1)
                            p59 = v1_spec.predict_proba(X59)
                            live_gen_by_key = {str(r["key"]): r for r in cur_adm if bool(r.get("is_generated", False))}
                            raw_adm = LIR.admit_specialist_candidates(cur_adm, nov59, p59, fb_p4, top_k=25)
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
            res_p59 = {
                "rrA": rrA, "rrB": rrB, "H": H, "H_top1": H_top1, "net25": net25, "h25B": h25B, "ngA": ngA,
                "summary": {
                    "n": len(mols), "G_hit25": round(float(h25B.mean()), 4), "G_mrr25": round(float(rrB.mean()), 4),
                    "H_mrr25": round(float(H.mean()), 4), "H_top1": round(float(H_top1.mean()), 4),
                    "net_p25": round(float(net25.mean()), 4), "net_p25_ci95": W9C._boot_ci(net25),
                    "mean_gen_in_top25": round(float(ngA.mean()), 3),
                    "n_fb_adm_A": n_fb_adm_A, "n_fb_adm_B": n_fb_adm_B,
                },
            }
            res_hyg = arm_results[(ds, mode, "hyg")]
            res_sh = arm_results[(ds, mode, "v4_shift")]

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
                "hyg": res_hyg["summary"], "v4_shift": res_sh["summary"], "v4_shift_p59": res_p59["summary"],
                "paired_p59_vs_v4shift": _paired(res_p59, res_sh),
                "paired_p59_vs_hyg": _paired(res_p59, res_hyg),
            }
            out["datasets"][ds][mode] = rec_m
            psh = rec_m["paired_p59_vs_v4shift"]
            phyg = rec_m["paired_p59_vs_hyg"]
            _log(
                f"[{ds}/{mode}] hyg={res_hyg['summary']['net_p25']:.4f} v4_shift={res_sh['summary']['net_p25']:.4f} p59={res_p59['summary']['net_p25']:.4f} | "
                f"vs_v4shift={psh['delta_net25']:+.4f}{psh['delta_net25_ci95']} (+{psh['n_better']}/-{psh['n_worse']}) | "
                f"vs_hyg={phyg['delta_net25']:+.4f}{phyg['delta_net25_ci95']} (+{phyg['n_better']}/-{phyg['n_worse']}) | "
                f"H={res_p59['summary']['H_mrr25']:+.4f} H_top1={res_p59['summary']['H_top1']:+.4f} genA={res_p59['summary']['mean_gen_in_top25']:.3f}"
            )

    for ref_tag in ("v4_shift", "hyg"):
        dirs_json = HERE / f"judge_dirs_casmi_reach_v4_shift_p59_vs_{ref_tag}.json"
        subprocess.run(
            [
                sys.executable, "-I", str(WT / "pipeline" / "evaluation" / "judge.py"), "dirs",
                "--base-noref-dir", str(WORK_DIR / ref_tag / "noref"),
                "--noref-dir", str(WORK_DIR / "v4_shift_p59" / "noref"),
                "--base-twins-dir", str(WORK_DIR / ref_tag / "twins"),
                "--twins-dir", str(WORK_DIR / "v4_shift_p59" / "twins"),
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
