"""Single locked pre-merge external CASMI check for W9-E (#51a e180 parent exclusion & #51b novel-formula rescue).

Enforces BOTH `judge.enforce_casmi_guard` and `colab_batch_score.enforce_casmi_lock` with
`--casmi-locked --reviewer-pass-record <path>` BEFORE reading any CASMI file.

0.0 CU CPU-only (<= 4 cores under nice -n 10, OMP_NUM_THREADS=1). Zero fitting or tuning on CASMI.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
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
import pyarrow.parquet as pq

from clean.adducts import ADDUCTS, norm_adduct
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.formula import rules, stage as fstage
from pipeline.formula_rank import score as fscore, spectra as fspec, stage as frstage
from pipeline.formula_to_isomer import glyco_recomb as GR
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS

CASMI_DATASETS: tuple[str, ...] = ("casmi2022_transfer", "casmi2017")
MODES: tuple[str, ...] = ("noref", "twins")
CASMI_CACHE = INPUTS / "casmi_reach_v2_cache"
SPEC_DIR = INPUTS / "track2_reach_v3_placement" / "production_specialist_live_tiered"
E180_PATH = INPUTS / "isomer_rank" / "e180_only_keys.npy"
EVAL_INDEX = INPUTS / "evaluation" / "index.json"
N_BOOT = 10_000
BOOT_SEED = 2026

REACH_V3_P12_POLICY = LIR.SpecialistAdmissionPolicy(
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
    tier3_margin=None,
    tier2_prob=0.90,
    tier2_margin=1.5,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_casmi_v3_module():
    p = WT / "pipeline/results/track2_reach_v3_placement/eval_casmi_reach_v3.py"
    spec = importlib.util.spec_from_file_location("_casmi_v3_helpers", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _is_e180_parent_only(row: dict[str, Any], e180: frozenset[str]) -> bool:
    bpk = str(row.get("best_parent_key") or "")
    if bpk not in e180:
        return False
    if bool(row.get("has_regio")) or bool(row.get("has_glyco_core")) or bool(row.get("has_mmp_seed")):
        return False
    return True


def _boot_ci(arr: np.ndarray) -> list[float]:
    n = len(arr)
    if n == 0 or np.all(np.abs(arr) <= 1e-15):
        return [0.0, 0.0]
    rng = np.random.default_rng(BOOT_SEED)
    means = np.empty(N_BOOT, dtype=np.float64)
    for s in range(0, N_BOOT, 1000):
        k = min(1000, N_BOOT - s)
        means[s : s + k] = arr[rng.integers(0, n, size=(k, n))].mean(axis=1)
    return [round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)]


def _rr25_series(rows: list[dict[str, Any]], mols: list[str], truth: dict[str, set[str]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return per-molecule (rr25, hit25, hit1, n_gen25) aligned with `mols`."""
    by_m: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_m.setdefault(str(r["molecule_id"]), []).append(r)
    n = len(mols)
    rr25 = np.zeros(n, dtype=np.float64)
    hit25 = np.zeros(n, dtype=np.float64)
    hit1 = np.zeros(n, dtype=np.float64)
    ngen = np.zeros(n, dtype=np.float64)
    for i, mid in enumerate(mols):
        tkeys = truth.get(mid, set())
        mlist = by_m.get(mid, [])
        for r in mlist:
            rnk = int(r["rank"])
            if rnk > 25:
                continue
            if r.get("is_generated"):
                ngen[i] += 1.0
            if str(r["key"]) in tkeys and rr25[i] == 0.0:
                rr25[i] = 1.0 / rnk
                hit25[i] = 1.0
                if rnk == 1:
                    hit1[i] = 1.0
    return rr25, hit25, hit1, ngen


def run_51a_casmi(e180: frozenset[str], truth: dict[str, set[str]]) -> dict[str, Any]:
    _log("=== Part 1: #51a e180 parent exclusion on CASMI cache (reach_v3_p12) ===")
    CV3 = _load_casmi_v3_module()
    comb_dir = CASMI_CACHE / "colab_plan" / "combined"
    score_df, score_prov = CV3._verify_and_load_scores(comb_dir / "out", comb_dir / "candidates.parquet")
    v3_spec, _, _ = LIR.load_production_specialist(SPEC_DIR, prefer_json=True)
    REACH_V3_P12_POLICY.validate()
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
            "raw_lin": float(r.raw_lin),
            "rk_v": float(r.rk_v),
            "cos_A_ema": float(r.cos_A_ema),
            "cos_B_ema": float(r.cos_B_ema),
            "cos_sim67": float(r.cos_sim67),
            "cos_final30B": float(r.cos_final30B),
            "glacier_v2": float(r.glacier_v2),
            "flare_v1": float(r.flare_v1),
            "flare_v2": float(r.flare_v2),
            "iceberg_bf": float(r.iceberg_bf),
        }
        for r in score_df.itertuples(index=False)
    }

    pool_dir = CASMI_CACHE / "pools"
    out: dict[str, Any] = {"score_provenance": score_prov, "policy": asdict(REACH_V3_P12_POLICY), "datasets": {}}

    for ds in CASMI_DATASETS:
        out["datasets"][ds] = {}
        for mode in MODES:
            sdir = CASMI_CACHE / "stage_base" / ds / mode
            mols_df = pq.read_table(sdir / "molecules.parquet").to_pandas()
            mols = mols_df["molecule_id"].astype(str).tolist()
            rk_df = pq.read_table(sdir / "ranked.parquet").to_pandas()
            by_mid = {
                str(mid): grp.sort_values("rank", kind="mergesort").reset_index(drop=True)
                for mid, grp in rk_df.groupby("molecule_id", sort=False)
            }
            wide_d = json.loads((pool_dir / f"{ds}_{mode}_wide_gen_v1.json").read_text(encoding="utf-8"))
            glyco_d = json.loads((pool_dir / f"{ds}_{mode}_glyco_live_gen_v1.json").read_text(encoding="utf-8"))
            mmp_d = json.loads((pool_dir / f"{ds}_{mode}_mmp_live_gen_v1.json").read_text(encoding="utf-8"))
            merged_A = DRS.merge_reach_v2_sources(mols, wide_d["mA"], glyco_by_mol=glyco_d["mA"], mmp_by_mol=mmp_d["mA"])
            merged_B = DRS.merge_reach_v2_sources(mols, wide_d["mB"], glyco_by_mol=glyco_d["mB"], mmp_by_mol=mmp_d["mB"])

            # Audit e180-only candidates & hits
            audit = {}
            for cname, md in (("A", merged_A), ("B", merged_B)):
                n_tot = sum(len(v) for v in md.values())
                n_e180 = sum(1 for v in md.values() for g in v if _is_e180_parent_only(g, e180))
                n_hits = sum(1 for m, v in md.items() for g in v if str(g["key"]) in truth.get(m, set()))
                n_e180_hits = sum(
                    1 for m, v in md.items() for g in v
                    if _is_e180_parent_only(g, e180) and str(g["key"]) in truth.get(m, set())
                )
                audit[cname] = {"n_cands": n_tot, "n_e180_only": n_e180, "n_hits": n_hits, "n_e180_only_hits": n_e180_hits}

            # Compute per-molecule ctx & combiner_v2 offset
            cond_ctx_off: dict[tuple[str, str], tuple[dict[str, float], float]] = {}
            for cond in ("A", "B"):
                raw_offs: list[float] = []
                prelim: dict[str, tuple[dict[str, float], float, bool]] = {}
                for mid in mols:
                    df_m = by_mid.get(mid)
                    if df_m is None or df_m.empty:
                        continue
                    tkeys = truth.get(mid, set())
                    krows = (
                        df_m.to_dict(orient="records")
                        if cond == "A"
                        else df_m[~df_m["key"].astype(str).isin(tkeys)].reset_index(drop=True).to_dict(orient="records")
                    )
                    ctx, off_m, used_fb = CV3._build_cond_ctx_and_offset(mid, krows, smap)
                    prelim[mid] = (ctx, off_m, used_fb)
                    if not used_fb:
                        raw_offs.append(off_m)
                med_off = float(np.median(raw_offs)) if raw_offs else -30.0
                for mid, (ctx, off_m, used_fb) in prelim.items():
                    cond_ctx_off[(cond, mid)] = (ctx, med_off if used_fb else off_m)

            # Baseline Condition A rr25 & hit1
            base_rows_A = rk_df.to_dict(orient="records")
            base_rrA, _, base_h1A, _ = _rr25_series(base_rows_A, mols, truth)

            def _eval_variant(filter_e180: bool) -> dict[str, Any]:
                rows_A_all: list[dict[str, Any]] = []
                rows_B_all: list[dict[str, Any]] = []
                for mid in mols:
                    df_m = by_mid.get(mid)
                    if df_m is None or df_m.empty:
                        continue
                    tkeys = truth.get(mid, set())
                    krows_A = df_m.to_dict(orient="records")
                    krows_B = df_m[~df_m["key"].astype(str).isin(tkeys)].reset_index(drop=True).to_dict(orient="records")
                    for cond, krows, md, dst in (("A", krows_A, merged_A, rows_A_all), ("B", krows_B, merged_B, rows_B_all)):
                        glist = md.get(mid, [])
                        if filter_e180:
                            glist = [g for g in glist if not _is_e180_parent_only(g, e180)]
                        ctx, off_m = cond_ctx_off[(cond, mid)]
                        fk_to_f: dict[int, tuple[float, int]] = {}
                        for kr in krows:
                            fki = int(kr["formula_key"])
                            if fki not in fk_to_f:
                                fk_to_f[fki] = (float(kr.get("formula", 0.0) or 0.0), int(kr.get("formula_rank", 1)))
                        def_f = fk_to_f[int(krows[0]["formula_key"])] if krows else (0.0, 1)
                        novels = []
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
                            novels.append(gc)
                        if novels:
                            X = LIR.extract_pool_features(novels, ctx, schema=LIR.FEATURE_SCHEMA_V1)
                            probs = v3_spec.predict_proba(X)
                            k_ready = [
                                {**kr, "sp_plus_f": LIR.known_pure_sp_plus_f(kr)}
                                for kr in krows
                            ]
                            adm = LIR.admit_specialist_candidates(k_ready, novels, probs, REACH_V3_P12_POLICY, top_k=25)
                        else:
                            adm = [{**kr, "is_generated": False} for kr in krows[:25]]
                        for rnk, item in enumerate(adm, start=1):
                            dst.append({"molecule_id": mid, "rank": rnk, "key": str(item["key"]), "is_generated": bool(item.get("is_generated", False))})
                rrA, _, h1A, ngA = _rr25_series(rows_A_all, mols, truth)
                rrB, h25B, _, _ = _rr25_series(rows_B_all, mols, truth)
                H = rrA - base_rrA
                H_top1 = h1A - base_h1A
                net25 = 0.75 * H + 0.25 * rrB
                return {
                    "rrA": rrA, "rrB": rrB, "H": H, "H_top1": H_top1, "net25": net25, "h25B": h25B, "ngA": ngA,
                    "summary": {
                        "n": len(mols),
                        "G_hit25": round(float(h25B.mean()), 4),
                        "G_mrr25": round(float(rrB.mean()), 4),
                        "H_mrr25": round(float(H.mean()), 4),
                        "H_top1": round(float(H_top1.mean()), 4),
                        "net_p25": round(float(net25.mean()), 4),
                        "net_p25_ci95": _boot_ci(net25),
                        "mean_gen_in_top25": round(float(ngA.mean()), 3),
                    },
                }

            res_base = _eval_variant(filter_e180=False)
            res_filt = _eval_variant(filter_e180=True)
            d_net = res_filt["net25"] - res_base["net25"]
            d_h = res_filt["H"] - res_base["H"]
            paired = {
                "delta_net25": round(float(d_net.mean()), 4),
                "delta_net25_ci95": _boot_ci(d_net),
                "delta_H": round(float(d_h.mean()), 4),
                "delta_H_ci95": _boot_ci(d_h),
                "n_better": int((d_net > 1e-12).sum()),
                "n_worse": int((d_net < -1e-12).sum()),
            }
            out["datasets"][ds][mode] = {
                "audit": audit,
                "base_p12": res_base["summary"],
                "no_e180_p12": res_filt["summary"],
                "paired_no_e180_vs_base": paired,
            }
            _log(
                f"  [{ds}/{mode}] N={len(mols)} | e180_only_B={audit['B']['n_e180_only']}/{audit['B']['n_cands']} (hits={audit['B']['n_e180_only_hits']}) | "
                f"net25={res_filt['summary']['net_p25']:.4f} (d={paired['delta_net25']:+.4f} {paired['delta_net25_ci95']}, +{paired['n_better']}/-{paired['n_worse']}) | "
                f"dH={paired['delta_H']:+.4f} | H_top1={res_filt['summary']['H_top1']:.4f}"
            )
    return out


def run_51b_casmi(e180: frozenset[str], truth: dict[str, set[str]], processes: int = 4) -> dict[str, Any]:
    _log("=== Part 2: #51b wired novel-formula rescue on CASMI (>400 Da, Cond A & Cond C) ===")
    idx = Index(INPUTS / "formula_to_isomer/index")
    ref = Reference(INPUTS / "isomer_rank/reference")
    pidx = VNG.RefParentIndex(idx, ref, np_only=False, exclude_keys=e180)
    eval_idx = json.loads(EVAL_INDEX.read_text(encoding="utf-8"))["datasets"]
    glyco_deltas = tuple(sorted({r.delta for r in GR.CONJUGATE_REACTIONS}))
    all_deltas = list(dict.fromkeys(list(VNG.UNIQUE_DELTAS) + list(glyco_deltas)))
    out: dict[str, Any] = {"pidx_no_e180_parents": pidx.n_parents, "datasets": {}}

    for ds in CASMI_DATASETS:
        ans_df = pq.read_table(Path(eval_idx[ds]["answers"]), columns=["case_id", "answer_smiles", "exact_mass"]).to_pandas()
        ans_gt400 = ans_df[ans_df["exact_mass"] > 400.0].copy()
        mids_400 = sorted(str(m) for m in ans_gt400["case_id"].astype(str) if truth.get(str(m)))
        smi_by_mol = dict(zip(ans_gt400["case_id"].astype(str), ans_gt400["answer_smiles"].astype(str)))
        true_fk_by_mol = {m: int(structures.neutral_form(smi_by_mol[m]).formula_key) for m in mids_400}

        eval_run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        spec_p = eval_run_dir / "spectra" / "spectra.parquet"
        c_rec = json.loads((eval_run_dir / "formula_to_isomer" / "record.json").read_text(encoding="utf-8"))
        spec_df = pq.read_table(spec_p).to_pandas()
        spec_df = spec_df[spec_df["molecule_id"].astype(str).isin(set(mids_400))].copy()
        flat_spec = VNS.load_flat_spectra(spec_p, mids_400)

        out["datasets"][ds] = {"n_gt400": len(mids_400), "modes": {}}

        for mode in MODES:
            hide_p = eval_run_dir / f"hide_{mode}.parquet"
            hidden, _ = read_hide(hide_p, mids_400, ref)
            excl_hide: dict[str, set[str]] = {}
            if hidden is not None and len(hidden) > 0:
                hm, hr = hidden // ref.n, hidden % ref.n
                h_kidx = ref.spectrum_key[hr]
                for mi_h, ki_h in zip(hm.tolist(), h_kidx.tolist()):
                    kv = ref.keys[ki_h]
                    excl_hide.setdefault(mids_400[mi_h], set()).add(kv.decode("ascii") if isinstance(kv, (bytes, np.bytes_)) else str(kv))

            # --- Condition A (unmasked): call the EXACT wired DRS._apply_novel_formula_rescue ---
            rk_df = pq.read_table(CASMI_CACHE / "stage_base" / ds / mode / "ranked.parquet", columns=["molecule_id", "formula_key", "formula_rank", "formula"]).to_pandas()
            top_f_A: dict[str, list[int]] = {m: [] for m in mids_400}
            fk_map_A: dict[tuple[str, int], tuple[float, int]] = {}
            best_known_llr_A: dict[str, float] = {}
            for mid, grp in rk_df.groupby("molecule_id", sort=False):
                mid_s = str(mid)
                if mid_s not in top_f_A:
                    continue
                fvals = grp["formula"].to_numpy(dtype=np.float64)
                fin = fvals[np.isfinite(fvals)]
                if len(fin):
                    best_known_llr_A[mid_s] = float(np.max(fin))
                grp_s = grp.sort_values("formula_rank", kind="mergesort")
                seen: list[int] = []
                for fk, fv, fr in zip(grp_s["formula_key"].to_numpy(dtype=np.uint64), grp_s["formula"].to_numpy(dtype=np.float64), grp_s["formula_rank"].to_numpy(dtype=np.int64)):
                    fki = int(fk)
                    if (mid_s, fki) not in fk_map_A:
                        fk_map_A[(mid_s, fki)] = (float(fv) if math.isfinite(fv) else 0.0, int(fr))
                    if fki not in seen:
                        seen.append(fki)
                        if len(seen) >= 2:
                            break
                top_f_A[mid_s] = seen

            n_zero_known = sum(1 for m in mids_400 if len(top_f_A[m]) == 0)
            opts_wired = {
                "reach_novel_formula_rescue": True,
                "reach_novel_formula_min_mass": 400.0,
                "reach_novel_formula_min_modcos": 0.65,
                "reach_novel_formula_max_formulas": 2,
            }
            up_resolved = DRS._resolve_upstream_formula_config(c_rec, opts_wired)
            n_trig_A, n_f_A = DRS._apply_novel_formula_rescue(
                mids_400, top_f_A, fk_map_A, best_known_llr_A,
                spec_p, flat_spec, ref, pidx, idx,
                c_record=c_rec, opts=opts_wired, hidden=hidden, excluded_parent_keys_by_mol=excl_hide or None,
            )

            # --- Condition C (Leave-Formula-Out on >400 Da, no_e180_mc65) ---
            # Mask true_fk from known_formula_keys per molecule & enforce hide + del_map + same-formula exclusion
            del_map = {m: set(truth[m]) for m in mids_400}
            excl_C = {m: set(excl_hide.get(m, set())) | del_map[m] for m in mids_400}
            # Also exclude any parent with formula_key == true_fk[m] (strict Leave-Formula-Out)
            for m in mids_400:
                a_p, b_p = pidx.span(true_fk_by_mol[m])
                for prow in range(a_p, b_p):
                    excl_C[m].add(pidx.keys[prow])

            ppm = float(up_resolved["ppm"])
            tims_off = float(up_resolved["timstof_ppm_offset"])
            prec_dec = up_resolved["precision_decimals"]
            sc_cfg = up_resolved["scorer_cfg"]
            use_ppm_pen = float(sc_cfg["ppm_penalty_slope"]) > 0.0 and float(sc_cfg["ppm_penalty_cap"]) > 0.0
            has_inst = "instrument_type" in spec_df.columns

            wins_by_mol: dict[str, list[tuple[float, float]]] = {}
            cons_by_mol: dict[str, float] = {}
            spec_groups: dict[str, pd.DataFrame] = {}
            for mid, g in spec_df.groupby("molecule_id", sort=False):
                mid_s = str(mid)
                spec_groups[mid_s] = g
                pairs = []
                insts = g["instrument_type"].tolist() if has_inst else [""] * len(g)
                for raw_a, mz, inst in zip(g["adduct"].tolist(), g["precursor_mz"].tolist(), insts):
                    na = norm_adduct(raw_a)
                    if na is not None and na in ADDUCTS and mz is not None and math.isfinite(float(mz)):
                        mz_raw = float(mz)
                        is_tims = "timstof" in str(inst or "").lower()
                        mz_eff = mz_raw / (1.0 + tims_off * 1e-6) if (is_tims and tims_off != 0.0) else mz_raw
                        pairs.append((na, mz_eff, mz_raw))
                if not pairs:
                    continue
                masses = [fstage.neutral_mass(mz_eff, a) for a, mz_eff, _ in pairs]
                cons_by_mol[mid_s] = float(np.median(masses))
                dec = prec_dec if prec_dec is not None else fstage.molecule_decimals([mz_raw for _, _, mz_raw in pairs])
                wins = []
                for a, mz_eff, _ in pairs:
                    m0 = fstage.neutral_mass(mz_eff, a)
                    hw = fstage.half_width(mz_eff, a, ppm=ppm, precision=True, decimals=dec)
                    if m0 + hw > max(0.0, m0 - hw):
                        wins.append((max(0.0, m0 - hw), m0 + hw))
                if wins:
                    mlo, mhi = fstage.merge_windows(np.array([w[0] for w in wins]), np.array([w[1] for w in wins]))
                    wins_by_mol[mid_s] = list(zip(mlo.tolist(), mhi.tolist()))

            # Propose with known_formula_keys=None, then filter out idx.keys EXCEPT each molecule's masked true_fk
            prop_raw = VNG.propose_novel_formulas(
                mids_400, wins_by_mol, flat_spec, ref, pidx,
                known_formula_keys=None, hidden=hidden, excluded_parent_keys_by_mol=excl_C,
                deltas=all_deltas, min_modcos=0.65, min_matched_peaks=2,
            )
            idx_keys_set = {int(k) for k in idx.keys.tolist()}
            llr_idx = fscore.SCORES.index("llr")
            top1_C: dict[str, list[int]] = {}
            top2_C: dict[str, list[int]] = {}
            f_top1 = f_top2 = n_prop_any = 0
            for m in mids_400:
                tfk = true_fk_by_mol[m]
                cand_prop = {fk: rec for fk, rec in prop_raw.get(m, {}).items() if (fk not in idx_keys_set or fk == tfk)}
                if not cand_prop:
                    top1_C[m] = []
                    top2_C[m] = []
                    continue
                fks = sorted(cand_prop.keys())
                g = spec_groups.get(m)
                llrs = np.full(len(fks), np.nan, dtype=np.float64)
                if g is not None and not g.empty:
                    norm_specs = [(mz_r, it_r, pmz_r, norm_adduct(a_r)) for mz_r, it_r, pmz_r, a_r in zip(g["ms2_mzs"], g["ms2_normalized_intensities"], g["precursor_mz"], g["adduct"]) if norm_adduct(a_r) is not None]
                    usable = fspec.spectra_of_specs(norm_specs)
                    if usable:
                        counts = rules.unpack_keys(np.array(fks, dtype=np.uint64))
                        sc = fscore.formula_scores(counts, usable, window=sc_cfg["chance_window"], prior=sc_cfg["density_prior"])
                        llrs = np.asarray(sc[:, llr_idx], dtype=np.float64)
                        if use_ppm_pen:
                            cons = cons_by_mol[m]
                            pen = frstage.ppm_penalty((rules.mass_of(counts) - cons) / cons * 1e6, sc_cfg["ppm_penalty_free"], sc_cfg["ppm_penalty_slope"], sc_cfg["ppm_penalty_cap"])
                            llrs = llrs - pen
                rows = [(float(llr_v), float(cand_prop[fk]["max_modcos"]), int(fk)) for fk, llr_v in zip(fks, llrs.tolist()) if math.isfinite(llr_v)]
                rows.sort(key=lambda x: (-x[0], -x[1], x[2]))
                chosen = [x[2] for x in rows[:2]]
                if chosen:
                    n_prop_any += 1
                top1_C[m] = chosen[:1]
                top2_C[m] = chosen
                if tfk in top1_C[m]:
                    f_top1 += 1
                if tfk in top2_C[m]:
                    f_top2 += 1

            p1, _ = VNG.find_grounded_parents(
                mids_400, top2_C, flat_spec, ref, pidx,
                hidden=hidden, excluded_parent_keys_by_mol=excl_C,
                max_parents_per_mol=12, min_modcos=0.50, min_matched_peaks=2,
            )
            v1_cands, _ = VNG.generate_grounded_virtual_candidates(
                p1, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=48, processes=processes,
            )
            ms2_ev = GR.detect_ms2_conjugate_evidence(mids_400, flat_spec)
            gp, _ = GR.find_grounded_conjugate_parents(
                mids_400, top2_C, flat_spec, ref, pidx,
                hidden=hidden, excluded_parent_keys_by_mol=excl_C,
                max_parents_per_mol=8, min_modcos=0.55,
            )
            gc_cands, _ = GR.generate_conjugate_recomb_candidates(
                gp, idx, ms2_evidence_by_mol=ms2_ev, deleted_keys_by_mol=del_map, max_virtual_per_mol=12, processes=processes,
            )

            s1_ik14_top1 = s1_ik14_top2 = 0
            for m in mids_400:
                tkeys = truth[m]
                k_top2 = {str(r["key"]) for r in v1_cands.get(m, ())} | {str(r["key"]) for r in gc_cands.get(m, ())}
                k_top1 = {str(r["key"]) for r in v1_cands.get(m, ()) if int(r["formula_key"]) in top1_C[m]} | {str(r["key"]) for r in gc_cands.get(m, ()) if int(r["formula_key"]) in top1_C[m]}
                if k_top1 & tkeys:
                    s1_ik14_top1 += 1
                if k_top2 & tkeys:
                    s1_ik14_top2 += 1

            n4 = max(1, len(mids_400))
            rec = {
                "upstream_formula_config": {
                    "ppm": ppm, "timstof_ppm_offset": tims_off, "precision_decimals": prec_dec,
                    "formula_rank_mode": sc_cfg["mode"], "ppm_penalty_cap": sc_cfg["ppm_penalty_cap"],
                },
                "cond_a_unmasked": {
                    "n_gt400": len(mids_400),
                    "n_zero_known_formulas": n_zero_known,
                    "n_triggered_wired": n_trig_A,
                    "n_formulas_added_wired": n_f_A,
                    "trigger_rate_pct": round(100.0 * n_trig_A / n4, 2),
                },
                "cond_c_lfo_no_e180_mc65": {
                    "n_gt400": len(mids_400),
                    "n_proposed_any": n_prop_any,
                    "f_top1": f_top1, "f_top1_pct": round(100.0 * f_top1 / n4, 2),
                    "f_top2": f_top2, "f_top2_pct": round(100.0 * f_top2 / n4, 2),
                    "s1_top1_ik14": s1_ik14_top1, "s1_top1_ik14_pct": round(100.0 * s1_ik14_top1 / n4, 2),
                    "s1_top2_ik14": s1_ik14_top2, "s1_top2_ik14_pct": round(100.0 * s1_ik14_top2 / n4, 2),
                },
            }
            out["datasets"][ds]["modes"][mode] = rec
            _log(
                f"  [{ds}/{mode}] >400 Da N={len(mids_400)} | Cond A wired triggers={n_trig_A}/{len(mids_400)} ({rec['cond_a_unmasked']['trigger_rate_pct']}%, zero_known={n_zero_known}) | "
                f"Cond C f_top1={f_top1} ({rec['cond_c_lfo_no_e180_mc65']['f_top1_pct']}%), f_top2={f_top2} ({rec['cond_c_lfo_no_e180_mc65']['f_top2_pct']}%), "
                f"s1_top2_ik14={s1_ik14_top2} ({rec['cond_c_lfo_no_e180_mc65']['s1_top2_ik14_pct']}%)"
            )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Locked external CASMI check for W9-E (#51a & #51b)")
    ap.add_argument("--casmi-locked", action="store_true", required=True)
    ap.add_argument("--reviewer-pass-record", type=Path, required=True)
    ap.add_argument("--processes", type=int, default=4)
    a = ap.parse_args(argv)

    # Enforce CASMI lock guards BEFORE touching any CASMI file
    judge.enforce_casmi_guard(
        list(CASMI_DATASETS),
        casmi_locked=bool(a.casmi_locked),
        reviewer_pass_record=a.reviewer_pass_record,
    )
    for ds in CASMI_DATASETS:
        CBS.enforce_casmi_lock(
            dataset=ds,
            casmi_locked=bool(a.casmi_locked),
            reviewer_pass_record=a.reviewer_pass_record,
        )

    t0 = time.time()
    procs = max(1, min(4, int(a.processes)))
    arr = np.load(E180_PATH, allow_pickle=False)
    e180 = frozenset(k.decode("ascii") if isinstance(k, (bytes, np.bytes_)) else str(k) for k in arr)
    truth = judge._load_truth_keys(list(CASMI_DATASETS), base=None)

    res = {
        "schema_version": "casmi_w9e_hygiene/v1",
        "reviewer_pass_record": str(a.reviewer_pass_record.expanduser().resolve()),
        "reviewer_pass_record_sha256": _sha256_file(a.reviewer_pass_record),
        "audited_commit": "37d2c5a32347e8407c8206c8597121e8cc81042b",
        "compute_units_used": 0.0,
        "idea_51a_casmi": run_51a_casmi(e180, truth),
        "idea_51b_casmi": run_51b_casmi(e180, truth, processes=procs),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out_p = HERE / "casmi_external_check.json"
    DC._atomic_write_json(out_p, res)
    _log(f"Wrote {out_p} in {res['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
