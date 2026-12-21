#!/usr/bin/env python3
"""GPU/CPU evaluator for Wave 35A (`SubDAG-512`): `dev04_cube` (`u16 -> u3 -> S_sel P1`), `MetaSci 104`,
`mass_vnp U3_B2_bio`, Opus B3 `P3 == 0.0 / 0.0`, `200`-row GPU-vs-CPU parity, and fail-closed Phase-0 gate.

Strict locks & atomic outputs:
  - Refuses any path containing `casmi`, `sealed_1_3`, or `final_slice_t1`.
  - Runs official `pipeline/model_health.py` CLI check on companion `.record.json` (fail-closed!).
  - Phase-0 Ep-6 Kill-Gate:
      * `val_non_hyb >= 0.62`,
      * `Enveda 168 u16_hybrid MRR@25 >= 0.41`,
      * `P3 blind == 0.0` AND `P3 stereo == 0.0` (bit-exact tensors + deterministic CPU FP32),
      * `200`-row `GPU-vs-CPU parity r >= 0.9999`,
      * official `pipeline/model_health.py` CLI `rc == 0`.
  - Full mode scores `u16` FIRST (writes `dev04_scores_full.parquet` atomically!), reuses `sim_cache`
    for `u3` & `S_sel P1`, scores `MetaSci 104`, AND optionally scores `w30a mass_vnp U3_B2_bio`
    (`full_union_top25_pairs.parquet` on `up16_scans_dev23.parquet`, `merge204060`)!
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
import torch  # noqa: E402

from pipeline import model_health as MH  # noqa: E402
from pipeline.results.w35a_subdag_fwd_v5.model_subdag import load_checkpoint  # noqa: E402
from pipeline.results.w35a_subdag_fwd_v5.scoring_subdag import (  # noqa: E402
    featurize_smiles_map,
    run_p3_and_gpu_cpu_parity,
    score_candidate_queries,
)
from pipeline.results.w35a_subdag_fwd_v5.train_subdag import build_or_load_subdag_graphs, evaluate_split  # noqa: E402

PHASE0_DATASETS: tuple[str, ...] = ("enveda_natural_products", "timsbench_plant_standards")


def _log(*a: Any) -> None:
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def _guard(path: Path) -> Path:
    s = str(path).lower()
    for bad in ("casmi", "sealed_1_3", "final_slice_t1"):
        if bad in s:
            raise PermissionError(f"STRICT LOCK: refused path {path}")
    return path


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp, compression="zstd")
    os.replace(tmp, path)


def _write_json_atomic(obj: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _build_query_dict(qdf: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for r in qdf.itertuples(index=False):
        key = f"{r.dataset}|{r.molecule_id}"
        out.setdefault(key, []).append({
            "mz": r.ms2_mzs,
            "inten": r.ms2_normalized_intensities,
            "adduct": getattr(r, "adduct", None),
            "ionization_mode": getattr(r, "ionization_mode", None),
            "instrument_type": getattr(r, "instrument_type", None),
            "precursor_mz": getattr(r, "precursor_mz", 0.0),
            "ce_ev": getattr(r, "collision_energy_ev", None),
        })
    return out


def compute_tie_safe_mrr25(df: pd.DataFrame, score_col: str) -> dict[str, Any]:
    """Conservative pessimistic tie-safe MRR@25 (exact ties NEVER favor the answer!)."""
    rrs: list[float] = []
    r1s: list[float] = []
    for (_ds, _mid), grp in df.groupby(["dataset", "molecule_id"], sort=False):
        ans = grp["is_answer"].to_numpy(dtype=bool)
        if not ans.any():
            continue
        sc = grp[score_col].to_numpy(dtype=np.float64)
        sc_clean = np.where(np.isfinite(sc), sc, -1e9)
        ans_sc = float(sc_clean[ans].max())
        rk = max(1, int(np.sum(sc_clean >= ans_sc)) - max(0, int(ans.sum()) - 1))
        rrs.append(1.0 / rk if rk <= 25 else 0.0)
        r1s.append(1.0 if rk == 1 else 0.0)
    return {
        "n_mols": len(rrs),
        "mrr25": round(float(np.mean(rrs)) if rrs else 0.0, 5),
        "r1": round(float(np.mean(r1s)) if r1s else 0.0, 5),
    }


def compute_spearman_vs_ref(df: pd.DataFrame, score_col: str, ref_col: str) -> dict[str, Any]:
    if ref_col not in df.columns:
        return {}
    rhos_all, rhos_sf = [], []
    for (_ds, _mid), grp in df.groupby(["dataset", "molecule_id"], sort=False):
        a = grp[score_col].to_numpy(dtype=np.float64)
        b = grp[ref_col].to_numpy(dtype=np.float64)
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() >= 5 and np.std(a[ok]) > 1e-12 and np.std(b[ok]) > 1e-12:
            r = spearmanr(a[ok], b[ok]).statistic
            if np.isfinite(r):
                rhos_all.append(float(r))
        ans = grp["is_answer"].to_numpy(dtype=bool)
        if ans.any() and "formula_key" in grp.columns:
            fk = grp.loc[ans, "formula_key"].iloc[0]
            sf = grp[grp["formula_key"] == fk]
            if len(sf) >= 5:
                sa = sf[score_col].to_numpy(dtype=np.float64)
                sb = sf[ref_col].to_numpy(dtype=np.float64)
                sok = np.isfinite(sa) & np.isfinite(sb)
                if sok.sum() >= 5 and np.std(sa[sok]) > 1e-12 and np.std(sb[sok]) > 1e-12:
                    r2 = spearmanr(sa[sok], sb[sok]).statistic
                    if np.isfinite(r2):
                        rhos_sf.append(float(r2))
    return {
        "n_all": len(rhos_all),
        "median_all": round(float(np.median(rhos_all)) if rhos_all else float("nan"), 4),
        "n_sf": len(rhos_sf),
        "median_sf": round(float(np.median(rhos_sf)) if rhos_sf else float("nan"), 4),
    }


def run_model_health_cli_fail_closed(ckpt_path: Path) -> tuple[bool, int, list[str]]:
    """Run official `pipeline/model_health.py` CLI on companion `.record.json` (fail-closed if missing!)."""
    rec_p = ckpt_path.with_suffix(".record.json")
    if not rec_p.is_file():
        return False, 1, [f"Missing required model health record: {rec_p}"]
    proc = subprocess.run(
        [sys.executable, "-I", str(ROOT / "pipeline" / "model_health.py"), str(rec_p)],
        capture_output=True,
        text=True,
        check=False,
    )
    failures = MH.check_record(json.loads(rec_p.read_text(encoding="utf-8")))
    ok = (proc.returncode == 0) and (len(failures) == 0)
    if proc.returncode != 0 and not failures:
        failures = [f"CLI exited with rc={proc.returncode}: {(proc.stdout + ' ' + proc.stderr).strip()}"]
    return ok, int(proc.returncode), failures


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate Wave 35A SubDAG-512 on dev04_cube, MetaSci & mass_vnp.")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--dev04-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--pack-dir", type=Path, default=None)
    ap.add_argument("--w30a-pairs", type=Path, default=None)
    ap.add_argument("--w30a-scans", type=Path, default=None)
    ap.add_argument("--scope", choices=("smoke", "phase0", "full"), default="phase0")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--null-ce-policy", default="merge204060")
    ap.add_argument("--use-amp", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--phase0-min-val-non", type=float, default=0.62)
    ap.add_argument("--phase0-min-enveda-mrr", type=float, default=0.41)
    args = ap.parse_args(argv)

    _guard(args.dev04_dir)
    if args.pack_dir is not None:
        _guard(args.pack_dir)
    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_amp = bool(args.use_amp and device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model, ckpt_meta = load_checkpoint(args.ckpt, map_location=device, use_ema=True)
    model.to(device).eval()

    mols = pd.read_parquet(_guard(args.dev04_dir / "molecules.parquet"))
    cand = pd.read_parquet(_guard(args.dev04_dir / "candidates.parquet"))
    q16 = pd.read_parquet(_guard(args.dev04_dir / "queries_up_to_16_spectra.parquet"))

    if args.scope == "phase0":
        mols = mols[mols["dataset"].isin(PHASE0_DATASETS)].reset_index(drop=True)
        keep_keys = set(zip(mols["dataset"].astype(str), mols["molecule_id"].astype(str)))
        cand = cand[[k in keep_keys for k in zip(cand["dataset"].astype(str), cand["molecule_id"].astype(str))]].reset_index(drop=True)
        q16 = q16[[k in keep_keys for k in zip(q16["dataset"].astype(str), q16["molecule_id"].astype(str))]].reset_index(drop=True)
    elif args.scope == "smoke":
        mols = mols[mols["dataset"] == "enveda_natural_products"].head(2).reset_index(drop=True)
        keep_keys = set(zip(mols["dataset"].astype(str), mols["molecule_id"].astype(str)))
        cand = cand[[k in keep_keys for k in zip(cand["dataset"].astype(str), cand["molecule_id"].astype(str))]]
        # Keep answers + chiral candidates (up to 16 per mol) so CPU smoke finishes in <20s while testing stereo P3!
        parts = []
        for (_d, _m), g in cand.groupby(["dataset", "molecule_id"], sort=False):
            chiral = g["smiles"].astype(str).map(lambda s: any(c in s for c in ("@", "/", "\\")))
            ordered = pd.concat([g[g["is_answer"].astype(bool)], g[(~g["is_answer"].astype(bool)) & chiral], g[(~g["is_answer"].astype(bool)) & (~chiral)]])
            parts.append(ordered.drop_duplicates(subset=["orig_row"]).head(16))
        cand = pd.concat(parts, ignore_index=True) if parts else cand.head(32).reset_index(drop=True)
        q16 = q16[[k in keep_keys for k in zip(q16["dataset"].astype(str), q16["molecule_id"].astype(str))]].reset_index(drop=True)

    cand_mids = [f"{d}|{m}" for d, m in zip(cand["dataset"].astype(str), cand["molecule_id"].astype(str))]
    cand_smis = cand["smiles"].astype(str).tolist()
    q16_dict = _build_query_dict(q16)

    # Shared stereo-free graph_cache & sim_cache across u16 -> mass_vnp -> u3 -> S_sel P1
    # (NEVER shared with P3 or GPU-vs-CPU parity checks!)
    graph_cache: dict[str, Any] = {}
    sim_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = {}
    scores_pq = args.out_dir / f"dev04_scores_{args.scope}.parquet"
    rep_p = args.out_dir / f"eval_{args.scope}_report.json"
    show_prog = args.scope != "smoke"

    # Pull `val_non_hyb` from ckpt_meta['metrics'] (fallback: train_summary.json)
    val_non_hyb: float | None = None
    cm = ckpt_meta.get("metrics") or {}
    if cm.get("val_non_hyb") is not None:
        val_non_hyb = float(cm["val_non_hyb"])
    else:
        ts_p = args.ckpt.parent / "train_summary.json"
        if ts_p.is_file():
            bm = json.loads(ts_p.read_text(encoding="utf-8")).get("best_metrics") or {}
            if bm.get("val_non_hyb") is not None:
                val_non_hyb = float(bm["val_non_hyb"])

    def _flush_report(
        by_ds_cur: dict[str, Any],
        orth_cur: dict[str, Any],
        mvnp_cur: dict[str, Any],
        ssel_cur: dict[str, Any],
        ms_cur: dict[str, Any],
        p3_cur: dict[str, Any],
        h_ok: bool | None,
        h_rc: int | None,
        h_fails: list[str],
        stage_status: str,
    ) -> dict[str, Any]:
        ev_mrr = by_ds_cur.get("enveda_natural_products", {}).get("u16_hybrid", {}).get("mrr25", 0.0)
        p0_pass = bool(
            (val_non_hyb is not None and val_non_hyb >= args.phase0_min_val_non)
            and (ev_mrr >= args.phase0_min_enveda_mrr)
            and bool(p3_cur.get("p3_pass", False))
            and bool(p3_cur.get("parity_pass", False))
            and (h_ok is True)
        )
        rep = {
            "schema_version": "w35a_subdag_eval_report/v1",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "stage_status": stage_status,
            "scope": args.scope,
            "checkpoint": args.ckpt.name,
            "epoch": ckpt_meta.get("epoch"),
            "global_step": ckpt_meta.get("global_step"),
            "device": str(device),
            "use_amp_bf16": use_amp,
            "null_ce_policy": args.null_ce_policy,
            "casmi_files_read": 0,
            "scores_parquet": str(scores_pq),
            "by_dataset": by_ds_cur,
            "enveda_orthogonality": orth_cur,
            "mass_vnp_u3_b2_bio": mvnp_cur,
            "s_sel_p1": ssel_cur,
            "metasci_104_zs": ms_cur,
            **p3_cur,
            "model_health_cli_rc": h_rc,
            "model_health_pass": h_ok,
            "model_health_failures": h_fails,
            "phase0_gate": {
                "min_val_non_hyb": args.phase0_min_val_non,
                "min_enveda_u16_hybrid_mrr25": args.phase0_min_enveda_mrr,
                "val_non_hyb": val_non_hyb,
                "enveda_u16_hybrid_mrr25": ev_mrr,
                "p3_pass": bool(p3_cur.get("p3_pass", False)),
                "parity_pass": bool(p3_cur.get("parity_pass", False)),
                "model_health_pass": h_ok,
                "passed": p0_pass,
            },
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        _write_json_atomic(rep, rep_p)
        return rep

    def _compute_by_ds(df: pd.DataFrame) -> dict[str, Any]:
        res: dict[str, Any] = {}
        for ds_name, grp in df.groupby("dataset", sort=True):
            res[str(ds_name)] = {
                "u16_hybrid": compute_tie_safe_mrr25(grp, "subdag_u16_hybrid"),
                "u16_cosine": compute_tie_safe_mrr25(grp, "subdag_u16_cosine"),
                "u16_entropy": compute_tie_safe_mrr25(grp, "subdag_u16_entropy"),
            }
            if "subdag_u3_hybrid" in grp.columns:
                res[str(ds_name)]["u3_hybrid"] = compute_tie_safe_mrr25(grp, "subdag_u3_hybrid")
        return res

    # ---- Stage 1: PRIMARY `dev04_cube` up_to_16 (atomic parquet + report flush FIRST!) ----
    _log(f"[Stage 1/6] Scoring dev04 u16 ({len(cand):,} rows across {len(mols):,} mols, scope={args.scope})...")
    t_u16 = time.perf_counter()
    sc_u16 = score_candidate_queries(
        model, cand_mids, cand_smis, q16_dict,
        device=device, batch_size=args.batch_size, n_proc=args.workers,
        use_amp=use_amp, null_ce_policy=args.null_ce_policy,
        graph_cache=graph_cache, sim_cache=sim_cache, log_progress=show_prog,
    )
    _log(f"[Stage 1/6] Scored u16 ({len(cand):,} rows, {len(sim_cache):,} unique sims) in {time.perf_counter()-t_u16:.1f}s")

    out_df = cand[["dataset", "molecule_id", "key", "orig_row", "is_answer"]].copy()
    if "formula_key" in cand.columns:
        out_df["formula_key"] = cand["formula_key"].to_numpy()
    out_df["subdag_u16_hybrid"] = sc_u16["hybrid"]
    out_df["subdag_u16_cosine"] = sc_u16["cosine"]
    out_df["subdag_u16_entropy"] = sc_u16["entropy"]
    out_df["subdag_u16_nspec"] = sc_u16["n_scored_spectra"]
    _write_parquet_atomic(out_df, scores_pq)

    by_ds = _compute_by_ds(out_df)
    orth_ev: dict[str, Any] = {}
    ev_df = out_df[out_df["dataset"] == "enveda_natural_products"].copy()
    for ref_col in ("glacier_v2_bf", "fiora_u16_hybrid"):
        if ref_col in cand.columns:
            ev_df[ref_col] = cand.loc[cand["dataset"] == "enveda_natural_products", ref_col].to_numpy()
            orth_ev[ref_col] = compute_spearman_vs_ref(ev_df, "subdag_u16_hybrid", ref_col)

    mass_vnp_rep: dict[str, Any] = {}
    ssel_p1_rep: dict[str, Any] = {}
    metasci_rep: dict[str, Any] = {}
    p3_par: dict[str, Any] = {}
    _flush_report(by_ds, orth_ev, mass_vnp_rep, ssel_p1_rep, metasci_rep, p3_par, None, None, [], "u16_done")

    # ---- Stage 2 (FULL ONLY): `mass_vnp U3_B2_bio` SECOND right after `u16` (atomic save!) ----
    if args.scope == "full" and args.w30a_pairs is not None and args.w30a_scans is not None:
        if args.w30a_pairs.is_file() and args.w30a_scans.is_file():
            try:
                _log(f"[Stage 2/6] Scoring mass_vnp U3_B2_bio ({args.w30a_pairs.name})...")
                t_vnp = time.perf_counter()
                vpairs = pd.read_parquet(_guard(args.w30a_pairs))
                vscans = pd.read_parquet(_guard(args.w30a_scans))
                vq_dict = _build_query_dict(vscans)
                vmids = [f"{d}|{m}" for d, m in zip(vpairs["dataset"].astype(str), vpairs["molecule_id"].astype(str))]
                vsmis = vpairs["smiles"].astype(str).tolist()
                sims_before = len(sim_cache)
                vsc = score_candidate_queries(
                    model, vmids, vsmis, vq_dict,
                    device=device, batch_size=args.batch_size, n_proc=args.workers,
                    use_amp=use_amp, null_ce_policy=args.null_ce_policy,
                    graph_cache=graph_cache, sim_cache=sim_cache, log_progress=show_prog,
                )
                vout = vpairs[["dataset", "molecule_id", "smiles", "comp_key"]].copy()
                vout["subdag_hybrid"] = vsc["hybrid"]
                vout["subdag_cosine"] = vsc["cosine"]
                vout["subdag_entropy"] = vsc["entropy"]
                vout["subdag_nspec"] = vsc["n_scored_spectra"]
                vpq = args.out_dir / "mass_vnp_subdag_scores.parquet"
                _write_parquet_atomic(vout, vpq)
                mass_vnp_rep = {
                    "n_pairs": len(vout),
                    "n_scored": int((vsc["n_scored_spectra"] > 0).sum()),
                    "net_new_sims": int(len(sim_cache) - sims_before),
                    "mean_hybrid": round(float(np.nanmean(vsc["hybrid"])), 5),
                    "seconds": round(time.perf_counter() - t_vnp, 2),
                    "parquet": str(vpq),
                }
                _log(f"[Stage 2/6] Scored mass_vnp U3_B2_bio ({len(vout):,} pairs, +{mass_vnp_rep['net_new_sims']:,} sims) in {mass_vnp_rep['seconds']}s")
            except Exception as exc:
                mass_vnp_rep = {"error": str(exc)}
                _log(f"[Stage 2/6] WARNING mass_vnp failed: {exc}")
            _flush_report(by_ds, orth_ev, mass_vnp_rep, ssel_p1_rep, metasci_rep, p3_par, None, None, [], "mass_vnp_done")

    # ---- Stage 3 (FULL ONLY): `dev04 u3` (100% sim_cache reuse -> atomic parquet + report update!) ----
    q3_dict: dict[str, list[dict[str, Any]]] | None = None
    if args.scope == "full":
        q3_p = args.dev04_dir / "queries_up_to_3_spectra.parquet"
        if q3_p.is_file():
            _log("[Stage 3/6] Scoring dev04 u3 (reusing sim_cache)...")
            t_u3 = time.perf_counter()
            q3_dict = _build_query_dict(pd.read_parquet(_guard(q3_p)))
            sc_u3 = score_candidate_queries(
                model, cand_mids, cand_smis, q3_dict,
                device=device, batch_size=args.batch_size, n_proc=args.workers,
                use_amp=use_amp, null_ce_policy=args.null_ce_policy,
                graph_cache=graph_cache, sim_cache=sim_cache, log_progress=show_prog,
            )
            out_df["subdag_u3_hybrid"] = sc_u3["hybrid"]
            out_df["subdag_u3_cosine"] = sc_u3["cosine"]
            out_df["subdag_u3_entropy"] = sc_u3["entropy"]
            out_df["subdag_u3_nspec"] = sc_u3["n_scored_spectra"]
            _write_parquet_atomic(out_df, scores_pq)
            by_ds = _compute_by_ds(out_df)
            _log(f"[Stage 3/6] Scored u3 ({len(sim_cache):,} total sims) in {time.perf_counter()-t_u3:.1f}s")
            _flush_report(by_ds, orth_ev, mass_vnp_rep, ssel_p1_rep, metasci_rep, p3_par, None, None, [], "u3_done")

        # ---- Stage 4 (FULL ONLY): `S_sel P1` foreign-donor nulls (atomic save!) ----
        donors_p = args.dev04_dir / "s_sel_p1_donors.parquet"
        srows_p = args.dev04_dir / "s_sel_rows.parquet"
        if donors_p.is_file() and srows_p.is_file():
            try:
                _log("[Stage 4/6] Scoring S_sel P1 foreign-donor nulls...")
                tp1 = time.perf_counter()
                if q3_dict is None and q3_p.is_file():
                    q3_dict = _build_query_dict(pd.read_parquet(_guard(q3_p)))
                donors = pd.read_parquet(_guard(donors_p)).dropna(subset=["donor_molecule_id"])
                srows = pd.read_parquet(_guard(srows_p))
                s_merge = srows.merge(
                    cand[["dataset", "molecule_id", "key", "orig_row", "smiles"]],
                    on=["dataset", "molecule_id", "key", "orig_row"],
                    how="left",
                )
                p1_df = s_merge.merge(
                    donors[["dataset", "molecule_id", "donor_molecule_id"]],
                    on=["dataset", "molecule_id"],
                    how="inner",
                )
                p1_donor_mids = [
                    f"{d}|{dm}" for d, dm in zip(p1_df["dataset"].astype(str), p1_df["donor_molecule_id"].astype(str))
                ]
                sc_p1 = score_candidate_queries(
                    model, p1_donor_mids, p1_df["smiles"].astype(str).tolist(),
                    q3_dict if q3_dict is not None else q16_dict,
                    device=device, batch_size=args.batch_size, n_proc=args.workers,
                    use_amp=use_amp, null_ce_policy=args.null_ce_policy,
                    graph_cache=graph_cache, sim_cache=sim_cache, log_progress=show_prog,
                )
                p1_out = p1_df[["dataset", "molecule_id", "key", "orig_row", "donor_molecule_id"]].copy()
                p1_out["score"] = sc_p1["hybrid"]
                p1_out["score_cosine"] = sc_p1["cosine"]
                p1_out["score_entropy"] = sc_p1["entropy"]
                _write_parquet_atomic(p1_out, args.out_dir / "s_sel_p1_null_scores.parquet")
                ssel_p1_rep = {
                    "status": f"ok:{len(p1_out)}",
                    "n_rows": len(p1_out),
                    "mean_null_hybrid": round(float(np.nanmean(sc_p1["hybrid"])), 5),
                    "seconds": round(time.perf_counter() - tp1, 2),
                }
                _log(f"[Stage 4/6] Scored S_sel P1 ({len(p1_out):,} rows) in {ssel_p1_rep['seconds']}s")
            except Exception as exc:
                ssel_p1_rep = {"status": "error", "error": str(exc)}
                _log(f"[Stage 4/6] WARNING S_sel P1 failed: {exc}")
            _flush_report(by_ds, orth_ev, mass_vnp_rep, ssel_p1_rep, metasci_rep, p3_par, None, None, [], "s_sel_p1_done")

    # ---- Stage 5: MetaSci 104 zero-shot spectral evaluation (strictly unseen Bruker timsTOF!) ----
    if args.scope != "smoke" and args.pack_dir is not None and (args.pack_dir / "metasci_zs.npz").is_file():
        try:
            _log("[Stage 5/6] Evaluating MetaSci 104 zero-shot spectral physics...")
            t_ms = time.perf_counter()
            ms_mols = pq.read_table(args.pack_dir / "metasci_zs_molecules.parquet", columns=["mol_idx", "canonical_smiles"]).to_pandas().sort_values("mol_idx").reset_index(drop=True)
            with np.load(args.pack_dir / "metasci_zs.npz", allow_pickle=False) as mz:
                ms_sp = {k: mz[k] for k in mz.files}
            ms_gs = build_or_load_subdag_graphs(ms_mols["canonical_smiles"].astype(str).tolist(), None, n_proc=min(args.workers, 8))
            metasci_rep = evaluate_split(
                model, np.arange(len(ms_sp["mol_idx"]), dtype=np.int64), ms_sp, ms_gs,
                device=device, batch_size=args.batch_size, use_amp=use_amp,
            )
            _log(f"[Stage 5/6] MetaSci 104 ZS done in {time.perf_counter()-t_ms:.1f}s | hyb={metasci_rep.get('hyb_frag')}")
        except Exception as exc:
            metasci_rep = {"error": str(exc)}
            _log(f"[Stage 5/6] WARNING MetaSci 104 failed: {exc}")
        _flush_report(by_ds, orth_ev, mass_vnp_rep, ssel_p1_rep, metasci_rep, p3_par, None, None, [], "metasci_done")

    # ---- Stage 6: Opus R1-hardened P3 (multi-threaded CPU FP32 + bit-exact tensors) + FP32/BF16 parity ----
    _log("[Stage 6/6] Running fresh uncached P3 + FP32/BF16 GPU-vs-CPU parity & official model_health.py CLI...")
    n_par = min(12, len(cand)) if args.scope == "smoke" else min(200, len(cand))
    n_st = min(12, len(cand)) if args.scope == "smoke" else min(64, len(cand))
    p3_par = run_p3_and_gpu_cpu_parity(
        model, cand_mids, cand_smis, q16_dict,
        device=device, use_amp=use_amp, n_check=n_par, n_stereo_cpu=n_st, null_ce_policy=args.null_ce_policy,
    )

    # Official pipeline/model_health.py CLI check (fail-closed!)
    health_ok, health_rc, health_failures = run_model_health_cli_fail_closed(args.ckpt)
    _log(f"[Stage 6/6] Official model_health.py CLI: pass={health_ok} (rc={health_rc})")

    report = _flush_report(
        by_ds, orth_ev, mass_vnp_rep, ssel_p1_rep, metasci_rep, p3_par,
        health_ok, health_rc, health_failures, "complete",
    )
    ev_mrr = report["phase0_gate"]["enveda_u16_hybrid_mrr25"]
    phase0_pass = report["phase0_gate"]["passed"]
    _log(
        f"Eval ({args.scope}) DONE in {report['elapsed_seconds']}s | val_non={val_non_hyb} "
        f"| Enveda u16_hyb={ev_mrr:.5f} | P3={p3_par['p3_pass']} | Parity={p3_par['parity_pass']} "
        f"| Health={health_ok} (rc={health_rc}) | Phase0_Gate={'PASS' if phase0_pass else 'FAIL'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
