"""Single locked pre-merge external CASMI check for Wave 13 Track 2 Tier Calibration
(`wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal` vs `reach_v4_shift` and `reach_v3_p12_hygiene`).

Enforces BOTH `judge.enforce_casmi_guard` and `colab_batch_score.enforce_casmi_lock` with
`--casmi-locked --reviewer-pass-record <path>` BEFORE reading any CASMI file.

0.0 CU CPU-only; zero fitting or tuning on CASMI.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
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
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import parent_shift as PS
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import GLACIER_V2_NEG_STORE, GLACIER_V2_POS_STORE, INPUTS, OUT
from pipeline.results.track2_w12_reach_v4_unlocked import eval_casmi_w12_reach_v4 as W12V4
from pipeline.results.track2_w8a_shift_slot import run_part2_double_diff_shift as P36
from pipeline.results.track2_w9e_formula_reach import eval_casmi_w9e_hygiene as W9C
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A

CASMI_DATASETS: tuple[str, ...] = ("casmi2022_transfer", "casmi2017")
CASMI_CACHE = INPUTS / "casmi_reach_v2_cache"
SPEC_V1_DIR = INPUTS / "track2_reach_v3_placement" / "production_specialist_live_tiered"
SPEC_SHIFT_DIR = INPUTS / "track2_w12_idea36_parent_shift" / "production_specialist_v1_shift"
WORK_DIR = OUT / "track2_w13_reach_v4_tier_calib" / "casmi_dirs"
DEV_SIM_CACHE = OUT / "track2_w13_reach_v4_tier_calib" / "glacier_v2_shift_sim_cache.parquet"
CASMI_SIM_CACHE = OUT / "track2_w13_reach_v4_tier_calib" / "casmi_glacier_v2_shift_sim_cache.parquet"
N_WORKERS = 4

TIER_CAL_POLICY = replace(
    W12V4.REACH_V4_UNLOCKED_POLICY,
    tier1_prob=0.82,
    tier1_margin=1.5,
    tier2_prob=0.70,
    tier2_margin=1.0,
    tier3_prob=0.60,
)
TIER_CAL_POLICY.validate()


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
        for pol, sdir in (
            ("pos", GLACIER_V2_POS_STORE / "timsTOF" / "e35"),
            ("neg", GLACIER_V2_NEG_STORE / "MH_neg" / "timsTOF" / "e35"),
        ):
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


def _annotated_mask(ds: str, mols: list[str]) -> np.ndarray:
    """Return boolean mask of annotated (non-pubchem-only) molecules using evaluation dataset metadata."""
    meta_p = INPUTS / "evaluation" / ds / "molecules.parquet"
    if not meta_p.is_file():
        return np.ones(len(mols), dtype=bool)
    mdf = pq.read_table(meta_p).to_pandas()
    mdf["molecule_id"] = mdf["molecule_id"].astype(str)
    if "annotated" in mdf.columns:
        amap = dict(zip(mdf["molecule_id"], mdf["annotated"].fillna(False).astype(bool)))
        return np.array([bool(amap.get(m, False)) for m in mols], dtype=bool)
    if "class" in mdf.columns:
        amap = dict(zip(mdf["molecule_id"], mdf["class"].astype(str) != "pubchem_only"))
        return np.array([bool(amap.get(m, False)) for m in mols], dtype=bool)
    return np.ones(len(mols), dtype=bool)


def main() -> int:
    ap = argparse.ArgumentParser(description="Single locked external CASMI read for W13 Tier Calibration")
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

    comb_dir = CASMI_CACHE / "colab_plan" / "combined"
    score_df, score_prov = CV3._verify_and_load_scores(comb_dir / "out", comb_dir / "candidates.parquet")
    v1_spec, _, _ = LIR.load_production_specialist(SPEC_V1_DIR, prefer_json=True)
    sh_spec, _, _ = LIR.load_production_specialist(SPEC_SHIFT_DIR, prefer_json=True)
    assert sh_spec.feature_schema == LIR.FEATURE_SCHEMA_V1_SHIFT
    cv2_cfg, _ = scv2.load_config(VNS.DEFAULT_COMBINER_V2)

    rk_arith = np.nanmean(
        np.stack([score_df[c].to_numpy(np.float64) for c in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")], axis=0),
        axis=0,
    )
    score_df["rk_v"] = rk_arith
    score_df["raw_lin"] = CV3._raw_linear_combiner_sp(
        rk_arith,
        score_df["glacier_v2"].to_numpy(np.float64),
        score_df["flare_v1"].to_numpy(np.float64),
        score_df["flare_v2"].to_numpy(np.float64),
        score_df["iceberg_bf"].to_numpy(np.float64),
        cv2_cfg,
    )
    smap = {
        (str(r.molecule_id), str(r.key)): {
            "raw_lin": float(r.raw_lin), "rk_v": float(r.rk_v),
            "cos_A_ema": float(r.cos_A_ema), "cos_B_ema": float(r.cos_B_ema),
            "cos_sim67": float(r.cos_sim67), "cos_final30B": float(r.cos_final30B),
            "glacier_v2": float(r.glacier_v2), "flare_v1": float(r.flare_v1),
            "flare_v2": float(r.flare_v2), "iceberg_bf": float(r.iceberg_bf),
        }
        for r in score_df.itertuples(index=False)
    }

    pool_dir = CASMI_CACHE / "pools"
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {
        "schema_version": "w13_tier_calib_casmi_external_check/v1",
        "reviewer_pass_record": str(args.reviewer_pass_record),
        "score_provenance": score_prov,
        "locked_policy": {
            "tier1_prob": TIER_CAL_POLICY.tier1_prob,
            "tier1_margin": TIER_CAL_POLICY.tier1_margin,
            "tier2_prob": TIER_CAL_POLICY.tier2_prob,
            "tier2_margin": TIER_CAL_POLICY.tier2_margin,
            "tier3_prob": TIER_CAL_POLICY.tier3_prob,
            "tier1_require_multi_parent": TIER_CAL_POLICY.tier1_require_multi_parent,
        },
        "blend_weight_v1_shift": 0.5,
        "datasets": {},
    }

    ds_mode_payloads: dict[tuple[str, str], dict[str, Any]] = {}
    all_parent_keys: set[str] = set()
    all_q_specs: dict[str, list[dict[str, Any]]] = {}

    for ds in CASMI_DATASETS:
        spec_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        q_ds = PS.load_query_spectra_from_parquet(spec_p)
        all_q_specs.update(q_ds)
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
                        fki = int(kr["formula_key"])
                        if fki not in fk_to_f:
                            fk_to_f[fki] = (float(kr.get("formula", 0.0) or 0.0), int(kr.get("formula_rank", 1)))
                    def_f = fk_to_f[int(krows[0]["formula_key"])] if krows else (0.0, 1)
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
    for (ds, mode), pl in ds_mode_payloads.items():
        for nmap in (pl["novs_A"], pl["novs_B"]):
            for mid, novs in nmap.items():
                pols = {qs["polarity"] for qs in all_q_specs.get(mid, ())}
                if not pols or not novs:
                    continue
                sp_arr = np.array([float(g.get("sp_plus_f", -1e9)) for g in novs], dtype=np.float64)
                for idx in np.argsort(-sp_arr, kind="mergesort")[: PS.TOP_K_SIM]:
                    g = novs[int(idx)]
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

    stop_rule_checks: list[dict[str, Any]] = []
    for ds in CASMI_DATASETS:
        out["datasets"][ds] = {}
        for mode in ("noref", "twins"):
            if (ds, mode) not in ds_mode_payloads:
                continue
            pl = ds_mode_payloads[(ds, mode)]
            mols_df, mols, rk_df, by_mid = pl["mols_df"], pl["mols"], pl["rk_df"], pl["by_mid"]
            cond_ctx_off = pl["cond_ctx_off"]
            PS.attach_live_shift_features(pl["novs_A"], all_q_specs, ref, parent_smiles, hide_mol_pos=pl["hide_mol_pos"], hide_codes=pl["hide_codes"], precomputed_sims=sims)
            st_b = PS.attach_live_shift_features(pl["novs_B"], all_q_specs, ref, parent_smiles, hide_mol_pos=pl["hide_mol_pos"], hide_codes=pl["hide_codes"], precomputed_sims=sims)
            _log(f"[{ds}/{mode}] shift features attached (Cond B nonzero={st_b['n_nonzero']}/{st_b['n_total']})")

            base_rows_A = rk_df.to_dict(orient="records")
            base_rrA, _, base_h1A, _ = W9C._rr25_series(base_rows_A, mols, truth)
            ann_mask = _annotated_mask(ds, mols)

            def _run_arm(policy: LIR.SpecialistAdmissionPolicy, tag: str, *, use_shift: bool) -> dict[str, Any]:
                rows_A_all, rows_B_all = [], []
                t1A, t1B = 0, 0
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
                        if novels:
                            X1 = LIR.extract_pool_features(novels, ctx, schema=LIR.FEATURE_SCHEMA_V1)
                            probs = v1_spec.predict_proba(X1)
                            if use_shift:
                                Xsh = LIR.extract_pool_features(novels, ctx, schema=LIR.FEATURE_SCHEMA_V1_SHIFT)
                                probs = 0.5 * probs + 0.5 * sh_spec.predict_proba(Xsh)
                            k_ready = [{**kr, "sp_plus_f": LIR.known_pure_sp_plus_f(kr)} for kr in krows]
                            adm = LIR.admit_specialist_candidates(k_ready, novels, probs, policy, top_k=25)
                        else:
                            adm = [{**kr, "is_generated": False} for kr in krows[:25]]
                        if adm and adm[0].get("is_generated"):
                            if cond == "A":
                                t1A += 1
                            else:
                                t1B += 1
                        for rnk, item in enumerate(adm, start=1):
                            dst.append({"molecule_id": mid, "rank": rnk, "key": str(item["key"]), "is_generated": bool(item.get("is_generated", False))})

                d_out = WORK_DIR / tag / mode / ds
                d_out.mkdir(parents=True, exist_ok=True)
                pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), d_out / "molecules.parquet", compression="zstd")
                pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows_A_all), preserve_index=False), d_out / "ranked.parquet", compression="zstd")

                rrA, _, h1A, ngA = W9C._rr25_series(rows_A_all, mols, truth)
                rrB, h25B, h1B, _ = W9C._rr25_series(rows_B_all, mols, truth)
                H = rrA - base_rrA
                H_top1 = h1A - base_h1A
                net25 = 0.75 * H + 0.25 * rrB

                def _sub_summary(mask: np.ndarray) -> dict[str, Any]:
                    return {
                        "n": int(mask.sum()),
                        "G_hit25": round(float(h25B[mask].mean()), 4),
                        "G_mrr25": round(float(rrB[mask].mean()), 4),
                        "cond_b_top1_hits": int(h1B[mask].sum()),
                        "H_mrr25": round(float(H[mask].mean()), 4),
                        "H_top1": round(float(H_top1[mask].mean()), 4),
                        "n_cond_a_top1_flips": int((H_top1[mask] < -0.5).sum()),
                        "net_p25": round(float(net25[mask].mean()), 4),
                        "net_p25_ci95": W9C._boot_ci(net25[mask]),
                        "mean_gen_in_top25": round(float(ngA[mask].mean()), 3),
                    }

                return {
                    "rrA": rrA, "rrB": rrB, "H": H, "H_top1": H_top1, "net25": net25, "h25B": h25B, "ngA": ngA,
                    "t1_trigs_A": t1A, "t1_trigs_B": t1B,
                    "summary": {**_sub_summary(np.ones(len(mols), dtype=bool)), "t1_trigs_A": t1A, "t1_trigs_B": t1B},
                    "annotated_summary": _sub_summary(ann_mask) if ann_mask.any() else {},
                }

            res_hyg = _run_arm(W12V4.REACH_V3_P12_POLICY, "hyg", use_shift=False)
            res_sh = _run_arm(W12V4.REACH_V4_UNLOCKED_POLICY, "v4_shift", use_shift=True)
            res_tc = _run_arm(TIER_CAL_POLICY, "tier_cal", use_shift=True)

            def _paired(a_dict, b_dict, mask: np.ndarray | None = None) -> dict[str, Any]:
                m = np.ones(len(mols), dtype=bool) if mask is None else mask
                d_net = (a_dict["net25"] - b_dict["net25"])[m]
                d_h = (a_dict["H"] - b_dict["H"])[m]
                d_h1 = (a_dict["H_top1"] - b_dict["H_top1"])[m]
                return {
                    "n": int(m.sum()),
                    "base_net25": round(float(b_dict["net25"][m].mean()), 4),
                    "cand_net25": round(float(a_dict["net25"][m].mean()), 4),
                    "delta_net25": round(float(d_net.mean()), 4),
                    "delta_net25_ci95": W9C._boot_ci(d_net),
                    "delta_H": round(float(d_h.mean()), 4),
                    "delta_H_top1": round(float(d_h1.mean()), 4),
                    "n_better": int((d_net > 1e-12).sum()),
                    "n_worse": int((d_net < -1e-12).sum()),
                }

            rec_m = {
                "hyg": res_hyg["summary"],
                "v4_shift": res_sh["summary"],
                "tier_cal": res_tc["summary"],
                "tier_cal_annotated": res_tc["annotated_summary"],
                "paired_tier_cal_vs_v4_shift": _paired(res_tc, res_sh),
                "paired_tier_cal_vs_v4_shift_annotated": _paired(res_tc, res_sh, ann_mask) if ann_mask.any() else {},
                "paired_tier_cal_vs_hyg": _paired(res_tc, res_hyg),
                "paired_tier_cal_vs_hyg_annotated": _paired(res_tc, res_hyg, ann_mask) if ann_mask.any() else {},
            }
            out["datasets"][ds][mode] = rec_m
            pv = rec_m["paired_tier_cal_vs_v4_shift"]
            pva = rec_m["paired_tier_cal_vs_v4_shift_annotated"]
            ph = rec_m["paired_tier_cal_vs_hyg"]
            stop_ok = (res_tc["summary"]["H_top1"] >= -0.005) and (pv["delta_net25_ci95"][1] >= 0.0)
            stop_rule_checks.append({"dataset": ds, "mode": mode, "H_top1": res_tc["summary"]["H_top1"], "delta_net25_vs_v4_shift": pv["delta_net25"], "pass": stop_ok})
            _log(
                f"[{ds}/{mode}] hyg={res_hyg['summary']['net_p25']:.4f} shift={res_sh['summary']['net_p25']:.4f} tier_cal={res_tc['summary']['net_p25']:.4f} | "
                f"vs_shift={pv['delta_net25']:+.4f}{pv['delta_net25_ci95']} (+{pv['n_better']}/-{pv['n_worse']}) "
                f"(ann={pva.get('delta_net25', 0):+.4f}) | "
                f"vs_hyg={ph['delta_net25']:+.4f}{ph['delta_net25_ci95']} | "
                f"H={res_tc['summary']['H_mrr25']:+.4f} H_top1={res_tc['summary']['H_top1']:+.4f} "
                f"t1A={res_tc['summary']['t1_trigs_A']} t1B_hits={res_tc['summary']['cond_b_top1_hits']} genA={res_tc['summary']['mean_gen_in_top25']:.3f}"
            )

    out["stop_rule"] = "PASS" if all(c["pass"] for c in stop_rule_checks) else "FAIL"
    out["stop_rule_checks"] = stop_rule_checks

    for ref_tag in ("v4_shift", "hyg"):
        dirs_json = HERE / f"judge_dirs_casmi_reach_v4_tier_cal_vs_{ref_tag}.json"
        subprocess.run(
            [
                sys.executable, "-I", str(WT / "pipeline" / "evaluation" / "judge.py"), "dirs",
                "--base-noref-dir", str(WORK_DIR / ref_tag / "noref"),
                "--noref-dir", str(WORK_DIR / "tier_cal" / "noref"),
                "--base-twins-dir", str(WORK_DIR / ref_tag / "twins"),
                "--twins-dir", str(WORK_DIR / "tier_cal" / "twins"),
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
    _log(f"Saved casmi_external_check.json (stop_rule={out['stop_rule']}) in {out['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
