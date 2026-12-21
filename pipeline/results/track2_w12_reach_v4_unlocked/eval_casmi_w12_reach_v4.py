"""Single locked pre-merge external CASMI check for W12 Reach v4 Unlocked Stack
(`wave_d_s4_t1a_v2_t1c_reach_v4_unlocked` vs `reach_v3_p12_hygiene`).

Enforces BOTH `judge.enforce_casmi_guard` and `colab_batch_score.enforce_casmi_lock` with
`--casmi-locked --reviewer-pass-record <path>` BEFORE reading any CASMI file.

0.0 CU CPU-only; zero fitting or tuning on CASMI.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib.util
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

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.formula import rules as frules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT
from pipeline.results.track2_w9e_formula_reach import eval_casmi_w9e_hygiene as W9C
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A

CASMI_DATASETS: tuple[str, ...] = ("casmi2022_transfer", "casmi2017")
MODES: tuple[str, ...] = ("noref", "twins")
CASMI_CACHE = INPUTS / "casmi_reach_v2_cache"
SPEC_DIR = INPUTS / "track2_reach_v3_placement" / "production_specialist_live_tiered"
WORK_DIR = OUT / "track2_w12_reach_v4_unlocked" / "casmi_dirs"

REACH_V3_P12_POLICY = W9C.REACH_V3_P12_POLICY
REACH_V4_UNLOCKED_POLICY = LIR.SpecialistAdmissionPolicy(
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
    tier1_prob=0.96,
    tier1_margin=2.5,
    tail_kmax=5,
    tail_prob_threshold=0.04,
    tail_min_place=8,
    tail_slot_margin=0.0,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_casmi_truth() -> dict[str, set[str]]:
    return judge._load_truth_keys(list(CASMI_DATASETS))


def _load_casmi2022_key172_mask(mols: list[str]) -> np.ndarray | None:
    """Identify unseen_noref_annotated (key172) molecules in casmi2022_transfer if metadata exists."""
    # Check standard evaluation metadata for casmi2022_transfer
    eval_dir = INPUTS / "evaluation" / "casmi2022_transfer"
    for p in sorted(eval_dir.rglob("*.parquet")):
        if "molecules" in p.name or "metadata" in p.name:
            df = pq.read_table(p).to_pandas()
            if "molecule_id" in df.columns:
                cols = set(df.columns)
                if {"in_annotated", "in_reference"} <= cols:
                    sub = df.set_index("molecule_id").reindex(mols)
                    m = (sub["in_annotated"].fillna(False).astype(bool) & (~sub["in_reference"].fillna(False).astype(bool))).to_numpy()
                    if int(m.sum()) > 0:
                        return m
    # Fallback: use judge.build_slice_masks if available
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Single locked external CASMI read for W12 Reach v4 Unlocked Stack")
    ap.add_argument("--casmi-locked", action="store_true", required=True)
    ap.add_argument("--reviewer-pass-record", type=Path, required=True)
    args = ap.parse_args()

    # Enforce BOTH CASMI lock guards before reading any CASMI file
    for ds in CASMI_DATASETS:
        judge.enforce_casmi_guard(
            datasets=[ds],
            casmi_locked=args.casmi_locked,
            reviewer_pass_record=args.reviewer_pass_record,
        )
        CBS.enforce_casmi_lock(
            dataset=ds,
            casmi_locked=args.casmi_locked,
            reviewer_pass_record=args.reviewer_pass_record,
        )

    t0 = time.time()
    e180 = frozenset(R51A._load_e180())
    truth = _load_casmi_truth()
    CV3 = W9C._load_casmi_v3_module()

    comb_dir = CASMI_CACHE / "colab_plan" / "combined"
    score_df, score_prov = CV3._verify_and_load_scores(comb_dir / "out", comb_dir / "candidates.parquet")
    v3_spec, _, _ = LIR.load_production_specialist(SPEC_DIR, prefer_json=True)
    REACH_V3_P12_POLICY.validate()
    REACH_V4_UNLOCKED_POLICY.validate()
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
        "schema_version": "w12_casmi_external_check/v1",
        "reviewer_pass_record": str(args.reviewer_pass_record),
        "score_provenance": score_prov,
        "policy_hyg": asdict(REACH_V3_P12_POLICY),
        "policy_v4": asdict(REACH_V4_UNLOCKED_POLICY),
        "datasets": {},
    }

    for ds in CASMI_DATASETS:
        out["datasets"][ds] = {}
        avail_modes = [m for m in ("noref", "twins", "nolib") if (CASMI_CACHE / "stage_base" / ds / m / "ranked.parquet").is_file()]
        for mode in avail_modes:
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

            base_rows_A = rk_df.to_dict(orient="records")
            base_rrA, _, base_h1A, _ = W9C._rr25_series(base_rows_A, mols, truth)

            def _run_pol(policy: LIR.SpecialistAdmissionPolicy, tag: str) -> dict[str, Any]:
                rows_A_all: list[dict[str, Any]] = []
                rows_B_all: list[dict[str, Any]] = []
                t1_trigs_A = 0
                t1_trigs_B = 0
                for mid in mols:
                    df_m = by_mid.get(mid)
                    if df_m is None or df_m.empty:
                        continue
                    tkeys = truth.get(mid, set())
                    krows_A = df_m.to_dict(orient="records")
                    krows_B = df_m[~df_m["key"].astype(str).isin(tkeys)].reset_index(drop=True).to_dict(orient="records")
                    for cond, krows, md, dst in (("A", krows_A, merged_A, rows_A_all), ("B", krows_B, merged_B, rows_B_all)):
                        glist = [g for g in md.get(mid, []) if not W9C._is_e180_parent_only(g, e180)]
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
                            k_ready = [{**kr, "sp_plus_f": LIR.known_pure_sp_plus_f(kr)} for kr in krows]
                            adm = LIR.admit_specialist_candidates(k_ready, novels, probs, policy, top_k=25)
                        else:
                            adm = [{**kr, "is_generated": False} for kr in krows[:25]]
                        if adm and adm[0].get("is_generated"):
                            if cond == "A":
                                t1_trigs_A += 1
                            else:
                                t1_trigs_B += 1
                        for rnk, item in enumerate(adm, start=1):
                            dst.append({"molecule_id": mid, "rank": rnk, "key": str(item["key"]), "is_generated": bool(item.get("is_generated", False))})

                # Write Condition A ranked dirs for judge.py dirs
                if mode in ("noref", "twins"):
                    d_out = WORK_DIR / tag / mode / ds
                    d_out.mkdir(parents=True, exist_ok=True)
                    pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), d_out / "molecules.parquet", compression="zstd")
                    pq.write_table(pa.Table.from_pandas(pd.DataFrame(rows_A_all), preserve_index=False), d_out / "ranked.parquet", compression="zstd")

                rrA, _, h1A, ngA = W9C._rr25_series(rows_A_all, mols, truth)
                rrB, h25B, _, _ = W9C._rr25_series(rows_B_all, mols, truth)
                H = rrA - base_rrA
                H_top1 = h1A - base_h1A
                net25 = 0.75 * H + 0.25 * rrB
                return {
                    "rrA": rrA, "rrB": rrB, "H": H, "H_top1": H_top1, "net25": net25, "h25B": h25B, "ngA": ngA,
                    "t1_trigs_A": t1_trigs_A, "t1_trigs_B": t1_trigs_B,
                    "summary": {
                        "n": len(mols),
                        "G_hit25": round(float(h25B.mean()), 4),
                        "G_mrr25": round(float(rrB.mean()), 4),
                        "H_mrr25": round(float(H.mean()), 4),
                        "H_top1": round(float(H_top1.mean()), 4),
                        "net_p25": round(float(net25.mean()), 4),
                        "net_p25_ci95": W9C._boot_ci(net25),
                        "mean_gen_in_top25": round(float(ngA.mean()), 3),
                        "t1_trigs_A": t1_trigs_A,
                        "t1_trigs_B": t1_trigs_B,
                    },
                }

            res_hyg = _run_pol(REACH_V3_P12_POLICY, "hyg")
            res_v4 = _run_pol(REACH_V4_UNLOCKED_POLICY, "v4")

            def _paired(a_dict, b_dict, mask=None):
                sl = np.ones(len(mols), dtype=bool) if mask is None else mask
                d_net = a_dict["net25"][sl] - b_dict["net25"][sl]
                d_h = a_dict["H"][sl] - b_dict["H"][sl]
                d_h1 = a_dict["H_top1"][sl] - b_dict["H_top1"][sl]
                return {
                    "n": int(sl.sum()),
                    "hyg_net25": round(float(b_dict["net25"][sl].mean()), 4),
                    "v4_net25": round(float(a_dict["net25"][sl].mean()), 4),
                    "delta_net25": round(float(d_net.mean()), 4),
                    "delta_net25_ci95": W9C._boot_ci(d_net),
                    "delta_H": round(float(d_h.mean()), 4),
                    "delta_H_ci95": W9C._boot_ci(d_h),
                    "delta_H_top1": round(float(d_h1.mean()), 4),
                    "n_better": int((d_net > 1e-12).sum()),
                    "n_worse": int((d_net < -1e-12).sum()),
                }

            rec_m: dict[str, Any] = {
                "hyg": res_hyg["summary"],
                "v4": res_v4["summary"],
                "paired_v4_vs_hyg": _paired(res_v4, res_hyg),
            }
            if ds == "casmi2022_transfer":
                k172 = _load_casmi2022_key172_mask(mols)
                if k172 is not None:
                    rec_m["paired_unseen_noref_annotated"] = _paired(res_v4, res_hyg, k172)
            out["datasets"][ds][mode] = rec_m
            p_all = rec_m["paired_v4_vs_hyg"]
            _log(
                f"[{ds}/{mode}] hyg={res_hyg['summary']['net_p25']:.4f} -> v4={res_v4['summary']['net_p25']:.4f} | "
                f"ΔNet25={p_all['delta_net25']:+.4f} {p_all['delta_net25_ci95']} (+{p_all['n_better']}/-{p_all['n_worse']}) | "
                f"H={res_v4['summary']['H_mrr25']:+.4f} H_top1={res_v4['summary']['H_top1']:+.4f} genA={res_v4['summary']['mean_gen_in_top25']:.3f} t1A={res_v4['t1_trigs_A']} t1B={res_v4['t1_trigs_B']}"
            )

    # Run official judge.py dirs on CASMI (locked!)
    dirs_json = HERE / "judge_dirs_casmi_reach_v4_vs_hyg.json"
    subprocess.run(
        [
            sys.executable, "-I", str(WT / "pipeline" / "evaluation" / "judge.py"), "dirs",
            "--base-noref-dir", str(WORK_DIR / "hyg" / "noref"),
            "--noref-dir", str(WORK_DIR / "v4" / "noref"),
            "--base-twins-dir", str(WORK_DIR / "hyg" / "twins"),
            "--twins-dir", str(WORK_DIR / "v4" / "twins"),
            "--datasets", "casmi2022_transfer,casmi2017",
            "--casmi-locked",
            "--reviewer-pass-record", str(args.reviewer_pass_record),
            "--out-json", str(dirs_json),
            "--no-log",
        ],
        check=True,
    )
    out["judge_dirs_vs_hyg"] = json.loads(dirs_json.read_text(encoding="utf-8"))

    # Also check #51b 350-400 Da Cond A trigger count on CASMI in the same single pass
    idx = Index(INPUTS / "formula_to_isomer/index")
    ref = Reference(INPUTS / "isomer_rank/reference")
    pidx = R51A._build_filtered_pidx(idx, ref, set(e180))
    opts_51b = {
        "reach_novel_formula_rescue": True,
        "reach_novel_formula_min_mass": 350.0,
        "reach_novel_formula_min_modcos": 0.72,
        "reach_novel_formula_max_formulas": 2,
        "ppm": 15.0,
        "timstof_ppm_offset": 1.45,
    }
    res_51b: dict[str, Any] = {}
    for ds in CASMI_DATASETS:
        sdir = CASMI_CACHE / "stage_base" / ds / "noref"
        rk_df = pq.read_table(sdir / "ranked.parquet", columns=["molecule_id", "formula_key", "formula"]).to_pandas()
        best_llr = {str(m): float(g["formula"].max()) for m, g in rk_df.groupby("molecule_id", sort=False) if len(g)}
        top_fk = {str(m): [int(g["formula_key"].iloc[0]) & 0xFFFFFFFFFFFFFFFF] for m, g in rk_df.groupby("molecule_id", sort=False) if len(g)}
        mids = sorted(top_fk)
        spec_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        if not spec_p.is_file():
            continue
        flat_spec = VNS.load_flat_spectra(spec_p, mids)
        hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "hide_noref.parquet"
        hidden, _ = read_hide(hide_p, mids, ref) if hide_p.is_file() else (None, None)
        n_mols_tr, n_f_add = DRS._apply_novel_formula_rescue(
            mids, top_fk, {}, best_llr, spec_p, flat_spec, ref, pidx, idx,
            opts=opts_51b, hidden=hidden, excluded_parent_keys_by_mol=None,
        )
        res_51b[ds] = {"n_mols_checked": len(mids), "condA_wired_triggers": n_mols_tr, "condA_formulas_added": n_f_add}
        _log(f"[#51b 350Da CASMI {ds}] Cond A wired triggers = {n_mols_tr}/{len(mids)}")
    out["idea51b_350da_casmi_condA"] = res_51b

    out["elapsed_seconds"] = round(time.time() - t0, 1)
    out_p = HERE / "casmi_external_check.json"
    DC._atomic_write_json(out_p, out)
    _log(f"Saved {out_p} in {out['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
