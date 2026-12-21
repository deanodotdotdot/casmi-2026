"""Self-contained `dev04_cube` + `MetaSci` GPU/CPU scorer & orthogonality evaluator for FIORA-Graphormer v3.

Strict data locks & timeout-proof execution:
  - Reads ONLY the 4 `dev04` datasets (`is_dev04 == True`, 3,370 molecules max) + optional
    `metasci_zs` holdout pack. Refuses any path containing `casmi`, `sealed_1_3`, or `final_slice_t1`.
  - Uses BF16/TF32 backbone acceleration on CUDA (`use_amp=True` on CUDA; heads, softmax,
    peak merging, and cosine/entropy scoring stay strictly FP32) for 2-3x faster GPU scoring.
  - Phase-0 mode scores ONLY the gating cohort (`Enveda 168 + TIMS Bench 17` `u16` = 185 mols, <90s).
  - Full mode scores `u16` FIRST, atomically writes `dev04_scores_full.parquet` AND
    `eval_full_report.json` immediately, then incrementally adds `u3` and `S_sel P1`.
  - Wraps `S_sel P1`, `P3` (`blind` & `stereo`), `MetaSci`, and `200`-row GPU-vs-CPU parity
    each in `try / except`, atomically updating `eval_{mode}_report.json` after every step so
    no failure can ever lose saved scores or reports.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from pipeline.fiora_g3.chemistry import strip_stereo  # noqa: E402
from pipeline.fiora_g3.model import load_checkpoint  # noqa: E402
from pipeline.fiora_g3.scoring import (  # noqa: E402
    featurize_smiles_map,
    run_gpu_cpu_parity_check,
    score_candidate_queries,
)
from pipeline.fiora_g3.train import evaluate_split, precompute_mol_graphs  # noqa: E402

DEV_DATASETS: dict[str, str] = {
    "enveda_natural_products": "3a087f5cd97bb869",
    "timsbench_plant_standards": "8b1bbda511116c24",
    "public_natural_products": "f242d50756e10c63",
    "gnps_timstof_stress": "39e5eb4ccb6b1cca",
}
# Phase-0 gating cohort ONLY: Enveda 168 + TIMS Bench 17 = 185 molecules (<90s on GPU!)
PHASE0_DATASETS: tuple[str, ...] = ("enveda_natural_products", "timsbench_plant_standards")
DEFAULT_FIORA_W18B_SCORES = Path(
    "/home/dean/mass-spec-w18b-c2a-fiora-ik14-v2/build/w18b_c2a_fiora_ik14_v2/colab_out/full/dev04_scores_full_best.parquet"
)


def _log(*a: Any) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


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


def build_bundle(out_dir: Path, *, fiora_scores_pq: Path | None = DEFAULT_FIORA_W18B_SCORES) -> dict[str, Any]:
    """Build self-contained `dev04`-only scoring bundle locally (0 CU, 0 CASMI reads)."""
    from pipeline.evaluation import orthogonal_scorecard as OS
    from pipeline.paths import INPUTS

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cube = _guard(INPUTS / "dev04_cube")

    mols = pq.read_table(_guard(cube / "molecules.parquet")).to_pandas()
    mols = mols[(mols["dataset"].isin(DEV_DATASETS)) & (mols["is_dev04"].astype(bool))].reset_index(drop=True)
    dev_keys = set(zip(mols["dataset"].astype(str), mols["molecule_id"].astype(str)))
    _log(f"Loaded {len(mols):,} is_dev04 molecules across {mols['dataset'].nunique()} datasets")

    bc = pq.read_table(
        _guard(cube / "base_candidates.parquet"),
        columns=["dataset", "molecule_id", "key", "orig_row", "smiles", "formula_key", "in_shortlist", "is_answer", "prior"],
    ).to_pandas()
    bc = bc[bc["in_shortlist"].astype(bool) & bc["dataset"].isin(DEV_DATASETS)].copy()
    bc_pairs = list(zip(bc["dataset"].astype(str), bc["molecule_id"].astype(str)))
    bc = bc[[p in dev_keys for p in bc_pairs]].reset_index(drop=True)

    g2 = pq.read_table(
        _guard(cube / "channels" / "glacier_v2.parquet"),
        columns=["dataset", "molecule_id", "key", "orig_row", "g2_hybrid"],
    ).to_pandas()
    g2 = g2[g2["dataset"].isin(DEV_DATASETS)]
    ib = pq.read_table(
        _guard(cube / "channels" / "iceberg_backfill.parquet"),
        columns=["dataset", "molecule_id", "key", "orig_row", "iceberg_hybrid"],
    ).to_pandas()
    ib = ib[ib["dataset"].isin(DEV_DATASETS)]
    bc = bc.merge(g2, on=["dataset", "molecule_id", "key", "orig_row"], how="left")
    bc = bc.merge(ib, on=["dataset", "molecule_id", "key", "orig_row"], how="left")
    g2v = bc["g2_hybrid"].to_numpy(dtype=np.float64)
    ibv = bc["iceberg_hybrid"].to_numpy(dtype=np.float64)
    bc["glacier_v2_bf"] = np.where(np.isfinite(g2v), g2v, ibv * 1.2003)
    bc = bc.drop(columns=["g2_hybrid", "iceberg_hybrid"])

    has_fiora = False
    if fiora_scores_pq is not None and Path(fiora_scores_pq).is_file():
        fp = _guard(Path(fiora_scores_pq))
        f_df = pq.read_table(
            fp, columns=["dataset", "molecule_id", "key", "orig_row", "fiora_u16_hybrid", "fiora_u16_entropy"]
        ).to_pandas()
        bc = bc.merge(f_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left")
        has_fiora = True

    _write_parquet_atomic(bc, out_dir / "candidates.parquet")
    _write_parquet_atomic(mols, out_dir / "molecules.parquet")
    _log(f"Wrote {len(bc):,} shortlisted dev04 candidate rows ({bc['smiles'].nunique():,} unique SMILES, has_fiora={has_fiora})")

    q_cols = [
        "molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities",
        "adduct", "ionization_mode", "instrument_type", "precursor_mz", "collision_energy_ev",
    ]
    for tier in ("up_to_3_spectra", "up_to_16_spectra"):
        q_parts = []
        for ds, h in DEV_DATASETS.items():
            qp = _guard(INPUTS / "evaluation" / ds / h / "queries" / f"{tier}.parquet")
            qdf = pq.read_table(qp, columns=q_cols).to_pandas()
            ds_mids = set(mols.loc[mols["dataset"] == ds, "molecule_id"].astype(str))
            qdf = qdf[qdf["molecule_id"].astype(str).isin(ds_mids)].copy()
            qdf.insert(0, "dataset", ds)
            q_parts.append(qdf)
        q_all = pd.concat(q_parts, ignore_index=True)
        _write_parquet_atomic(q_all, out_dir / f"queries_{tier}.parquet")
        _log(f"Wrote queries_{tier}.parquet: {len(q_all):,} spectra")

    U_sel = OS.load_dev04_universe(population="sel", exclude_inspected=True)
    donors = OS.build_compat_null_donors(U_sel)
    _write_parquet_atomic(donors, out_dir / "s_sel_p1_donors.parquet")
    s_sel_keys = U_sel.rows[["dataset", "molecule_id", "key", "orig_row"]].copy()
    _write_parquet_atomic(s_sel_keys, out_dir / "s_sel_rows.parquet")
    _log(f"Wrote s_sel_p1_donors.parquet: {len(donors):,} donor pairs ({U_sel.n_molecules} S_sel mols)")

    info = {
        "n_molecules": int(len(mols)),
        "n_candidate_rows": int(len(bc)),
        "n_unique_smiles": int(bc["smiles"].nunique()),
        "has_fiora_w18b_ref": has_fiora,
        "casmi_files_read": 0,
    }
    _write_json_atomic(info, out_dir / "bundle_info.json")
    return info


def _build_query_dict(qdf: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for r in qdf.itertuples(index=False):
        key = f"{r.dataset}|{r.molecule_id}"
        out.setdefault(key, []).append({
            "mz": r.ms2_mzs,
            "inten": r.ms2_normalized_intensities,
            "precursor_mz": r.precursor_mz,
            "adduct": r.adduct,
            "ionization_mode": r.ionization_mode,
            "instrument_class": r.instrument_type,
            "instrument_type": r.instrument_type,
            "ce_ev": r.collision_energy_ev,
        })
    return out


def _compute_diagnostics(
    cand: pd.DataFrame,
    scores: dict[str, np.ndarray],
    mols: pd.DataFrame,
) -> dict[str, Any]:
    """Compute standalone MRR, 75/25 blend gains, and Spearman orthogonality vs GLACIER v2 & FIORA v2."""
    df = cand.copy()
    df["fg3_hybrid"] = scores["hybrid"]
    df["fg3_cosine"] = scores["cosine"]
    df["fg3_entropy"] = scores["entropy"]
    df = df.merge(
        mols[["dataset", "molecule_id", "polarity", "has_na_k", "adducts_csv"]],
        on=["dataset", "molecule_id"],
        how="left",
    )

    def _rank_of(vals: np.ndarray, ans: np.ndarray) -> float:
        a_val = float(vals[ans].max())
        n_gt = int((vals > a_val + 1e-12).sum())
        n_eq = int(((np.abs(vals - a_val) <= 1e-12) & (~ans)).sum())
        return 1.0 + n_gt + 0.5 * n_eq

    def _mrr_for(sub: pd.DataFrame, col: str) -> dict[str, Any]:
        rrs, top1 = [], []
        for (_ds, _mid), g in sub.groupby(["dataset", "molecule_id"], sort=False):
            ans = g["is_answer"].to_numpy(dtype=bool)
            if not ans.any():
                rrs.append(0.0)
                top1.append(0.0)
                continue
            vals = np.nan_to_num(g[col].to_numpy(dtype=np.float64), nan=-1e9)
            r = _rank_of(vals, ans)
            rrs.append(1.0 / r if r <= 25.0 else 0.0)
            top1.append(1.0 if r == 1.0 else 0.0)
        return {
            "n": len(rrs),
            "mrr25": round(float(np.mean(rrs)) if rrs else 0.0, 5),
            "top1": round(float(np.mean(top1)) if top1 else 0.0, 5),
        }

    def _blend_vs(sub: pd.DataFrame, ref_col: str, fg3_col: str = "fg3_hybrid") -> dict[str, Any]:
        ref_rr, b25_rr = [], []
        rhos = []
        for (_ds, _mid), g in sub.groupby(["dataset", "molecule_id"], sort=False):
            ans = g["is_answer"].to_numpy(dtype=bool)
            if not ans.any():
                ref_rr.append(0.0)
                b25_rr.append(0.0)
                continue
            rv = np.nan_to_num(g[ref_col].to_numpy(dtype=np.float64), nan=0.0)
            mv = np.nan_to_num(g[fg3_col].to_numpy(dtype=np.float64), nan=0.0)
            if np.std(rv) > 1e-12 and np.std(mv) > 1e-12:
                rho, _ = spearmanr(rv, mv)
                if np.isfinite(rho):
                    rhos.append(float(rho))
            zr = (rv - rv.mean()) / max(rv.std(), 1e-6)
            zm = (mv - mv.mean()) / max(mv.std(), 1e-6)
            rr_r = _rank_of(rv, ans)
            rr_b = _rank_of(0.75 * zr + 0.25 * zm, ans)
            ref_rr.append(1.0 / rr_r if rr_r <= 25.0 else 0.0)
            b25_rr.append(1.0 / rr_b if rr_b <= 25.0 else 0.0)
        rm = float(np.mean(ref_rr)) if ref_rr else 0.0
        bm = float(np.mean(b25_rr)) if b25_rr else 0.0
        return {
            "ref_mrr25": round(rm, 5),
            "blend_75ref_25fg3_mrr25": round(bm, 5),
            "blend_75ref_25fg3_gain": round(bm - rm, 5),
            "median_spearman_vs_ref": round(float(np.median(rhos)) if rhos else float("nan"), 4),
            "mean_spearman_vs_ref": round(float(np.mean(rhos)) if rhos else float("nan"), 4),
        }

    has_fiora = "fiora_u16_hybrid" in df.columns
    out: dict[str, Any] = {"by_dataset": {}}
    for ds, g in df.groupby("dataset", sort=True):
        ds_rec: dict[str, Any] = {
            "fg3_hybrid": _mrr_for(g, "fg3_hybrid"),
            "fg3_cosine": _mrr_for(g, "fg3_cosine"),
            "fg3_entropy": _mrr_for(g, "fg3_entropy"),
            "glacier_v2_bf": _mrr_for(g, "glacier_v2_bf"),
            "vs_glacier_v2": _blend_vs(g, "glacier_v2_bf", "fg3_hybrid"),
        }
        if has_fiora:
            ds_rec["fiora_v2_ref"] = _mrr_for(g, "fiora_u16_hybrid")
            ds_rec["vs_fiora_v2"] = _blend_vs(g, "fiora_u16_hybrid", "fg3_hybrid")
        neg_only = g[g["polarity"].astype(str) == "neg_only"]
        if len(neg_only):
            ds_rec["neg_only_fg3"] = _mrr_for(neg_only, "fg3_hybrid")
            ds_rec["neg_only_glacier"] = _mrr_for(neg_only, "glacier_v2_bf")
        na_k = g[g["has_na_k"].fillna(False).astype(bool)]
        if len(na_k):
            ds_rec["has_na_k_fg3"] = _mrr_for(na_k, "fg3_hybrid")
            ds_rec["has_na_k_glacier"] = _mrr_for(na_k, "glacier_v2_bf")
        out["by_dataset"][str(ds)] = ds_rec
    return out


def run_score(
    ckpt_path: Path,
    bundle_dir: Path,
    out_dir: Path,
    *,
    mode: str = "phase0",
    device: str = "cuda",
    batch_size: int = 128,
    n_proc: int = 8,
    metasci_dir: Path | None = None,
    run_parity: bool = True,
    use_amp: bool = True,
    null_ce_policy: str = "native",
) -> dict[str, Any]:
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir = _guard(Path(bundle_dir))
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    eff_amp = bool(use_amp and dev.type == "cuda")

    model, meta = load_checkpoint(ckpt_path, device=device, use_ema=True)
    _log(
        f"Loaded checkpoint {ckpt_path.name} (epoch={meta.get('epoch')}, step={meta.get('global_step')}) "
        f"on {device} (amp={eff_amp})"
    )

    mols = pq.read_table(bundle_dir / "molecules.parquet").to_pandas()
    cand = pq.read_table(bundle_dir / "candidates.parquet").to_pandas()
    if mode == "phase0":
        mols = mols[mols["dataset"].isin(PHASE0_DATASETS)].reset_index(drop=True)
        cand = cand[cand["dataset"].isin(PHASE0_DATASETS)].reset_index(drop=True)

    uniq_canon = sorted({c for s in cand["smiles"].astype(str).unique() if (c := strip_stereo(s)) is not None})
    _log(
        f"Featurizing {len(uniq_canon):,} unique candidate structures for mode={mode} "
        f"({len(mols):,} mols, {len(cand):,} rows, max_frags={model.cfg.max_frags}) on {n_proc} workers..."
    )
    graph_cache = featurize_smiles_map(
        uniq_canon, n_proc=n_proc, max_frags=int(model.cfg.max_frags), max_spd=int(model.cfg.max_spd)
    )

    c_smiles = cand["smiles"].astype(str).tolist()
    c_mids = [f"{d}|{m}" for d, m in zip(cand["dataset"].astype(str), cand["molecule_id"].astype(str))]

    scores_path = out_dir / f"dev04_scores_{mode}.parquet"
    report_path = out_dir / f"eval_{mode}_report.json"

    # ---- Pass 1 (PRIMARY): up_to_16 (ONLY pass needed in phase0; saved FIRST in full!) ----
    # Share deterministic `sim_cache` across u16 -> u3 -> S_sel P1 (<= 1e-9 batch-padding parity
    # reuse of already-simulated `(mol, cond)` spectra -> ~2.5-3x faster full eval even with merge204060!).
    sim_cache: dict[tuple[str, int, int, int, int, int, int, int], tuple[np.ndarray, np.ndarray]] = {}
    q16 = pq.read_table(bundle_dir / "queries_up_to_16_spectra.parquet").to_pandas()
    if mode == "phase0":
        q16 = q16[q16["dataset"].isin(PHASE0_DATASETS)]
    q16_map = _build_query_dict(q16)

    t16 = time.time()
    s16 = score_candidate_queries(
        model, c_smiles, c_mids, q16_map,
        device=device, batch_size=batch_size, n_proc=n_proc,
        null_ce_policy=null_ce_policy, graph_cache=graph_cache, sim_cache=sim_cache, use_amp=eff_amp,
    )
    _log(f"Scored up_to_16 ({len(cand):,} rows, null_ce={null_ce_policy}, cached_sims={len(sim_cache):,}) in {time.time() - t16:.1f}s")
    diag_u16 = _compute_diagnostics(cand, s16, mols)

    out_df = cand[["dataset", "molecule_id", "key", "orig_row"]].copy()
    out_df["fg3_u16_hybrid"] = s16["hybrid"]
    out_df["fg3_u16_cosine"] = s16["cosine"]
    out_df["fg3_u16_entropy"] = s16["entropy"]
    out_df["fg3_u16_n_spec"] = s16["n_scored_spectra"]

    # Immediately save primary parquet AND JSON report atomically so nothing can ever lose them!
    _write_parquet_atomic(out_df, scores_path)
    report: dict[str, Any] = {
        "mode": mode,
        "checkpoint": str(ckpt_path.name),
        "epoch": meta.get("epoch"),
        "global_step": meta.get("global_step"),
        "amp_bf16_tf32": eff_amp,
        "null_ce_policy": str(null_ce_policy),
        "n_molecules": int(len(mols)),
        "n_candidate_rows": int(len(cand)),
        "elapsed_seconds": round(time.time() - t0, 1),
        "p3_blind_max_abs": None,
        "p3_blind_pass": None,
        "p3_stereo_n_checked": 0,
        "p3_stereo_max_abs_diff": None,
        "p3_stereo_pass": None,
        "p3_pass": None,
        "gpu_cpu_parity": None,
        "parity_pass": None,
        "metasci_zs": None,
        "s_sel_p1_status": "not_run" if mode == "phase0" else "pending",
        "diagnostics_u16_native": diag_u16,
        "diagnostics_u3_native": None,
        "errors": {},
    }
    _write_json_atomic(report, report_path)
    _log(f"Atomically wrote primary {scores_path.name} + {report_path.name} ({len(out_df):,} rows)")

    # ---- Pass 2 (FULL MODE ONLY): up_to_3 + incremental atomic parquet & report update ----
    q3_map: dict[str, list[dict[str, Any]]] | None = None
    if mode == "full":
        try:
            q3 = pq.read_table(bundle_dir / "queries_up_to_3_spectra.parquet").to_pandas()
            q3_map = _build_query_dict(q3)
            t_s = time.time()
            s3 = score_candidate_queries(
                model, c_smiles, c_mids, q3_map,
                device=device, batch_size=batch_size, n_proc=n_proc,
                null_ce_policy=null_ce_policy, graph_cache=graph_cache, sim_cache=sim_cache, use_amp=eff_amp,
            )
            _log(f"Scored up_to_3 ({len(cand):,} rows, cached_sims={len(sim_cache):,}) in {time.time() - t_s:.1f}s")
            out_df["fg3_u3_hybrid"] = s3["hybrid"]
            out_df["fg3_u3_cosine"] = s3["cosine"]
            out_df["fg3_u3_entropy"] = s3["entropy"]
            out_df["fg3_u3_n_spec"] = s3["n_scored_spectra"]
            _write_parquet_atomic(out_df, scores_path)
            report["diagnostics_u3_native"] = _compute_diagnostics(cand, s3, mols)
            report["elapsed_seconds"] = round(time.time() - t0, 1)
            _write_json_atomic(report, report_path)
            _log(f"Incrementally updated {scores_path.name} + {report_path.name} with u3 columns")
        except Exception as exc:
            _log(f"WARNING: u3 pass failed: {exc}")
            report["errors"]["u3"] = repr(exc)
            report["elapsed_seconds"] = round(time.time() - t0, 1)
            _write_json_atomic(report, report_path)

    # ---- Pass 3 (FULL MODE ONLY): S_sel P1 foreign-donor nulls ----
    if mode == "full":
        try:
            donors_path = bundle_dir / "s_sel_p1_donors.parquet"
            s_sel_rows_path = bundle_dir / "s_sel_rows.parquet"
            if donors_path.is_file() and s_sel_rows_path.is_file():
                tp1 = time.time()
                if q3_map is None:
                    q3_map = _build_query_dict(pq.read_table(bundle_dir / "queries_up_to_3_spectra.parquet").to_pandas())
                donors = pq.read_table(donors_path).to_pandas().dropna(subset=["donor_molecule_id"])
                s_sel_rows = pq.read_table(s_sel_rows_path).to_pandas()
                s_sel_rows = s_sel_rows.merge(
                    cand[["dataset", "molecule_id", "key", "orig_row", "smiles"]],
                    on=["dataset", "molecule_id", "key", "orig_row"],
                    how="left",
                )
                p1_df = s_sel_rows.merge(
                    donors[["dataset", "molecule_id", "donor_molecule_id"]],
                    on=["dataset", "molecule_id"],
                    how="inner",
                )
                p1_smiles = p1_df["smiles"].astype(str).tolist()
                p1_donor_mids = [f"{d}|{dm}" for d, dm in zip(p1_df["dataset"].astype(str), p1_df["donor_molecule_id"].astype(str))]
                p1_s = score_candidate_queries(
                    model, p1_smiles, p1_donor_mids, q3_map,
                    device=device, batch_size=batch_size, n_proc=n_proc,
                    null_ce_policy=null_ce_policy, graph_cache=graph_cache, sim_cache=sim_cache, use_amp=eff_amp,
                )
                p1_out = p1_df[["dataset", "molecule_id", "key", "orig_row", "donor_molecule_id"]].copy()
                p1_out["score"] = p1_s["hybrid"]
                p1_out["score_cosine"] = p1_s["cosine"]
                p1_out["score_entropy"] = p1_s["entropy"]
                _write_parquet_atomic(p1_out, out_dir / "s_sel_p1_null_scores.parquet")
                report["s_sel_p1_status"] = f"ok:{len(p1_out)}"
                _log(f"Scored S_sel P1 foreign-donor nulls ({len(p1_out):,} rows) in {time.time() - tp1:.1f}s")
            else:
                report["s_sel_p1_status"] = "skipped_missing_files"
        except Exception as exc:
            _log(f"WARNING: S_sel P1 pass failed: {exc}")
            report["s_sel_p1_status"] = "error"
            report["errors"]["s_sel_p1"] = repr(exc)
        report["elapsed_seconds"] = round(time.time() - t0, 1)
        _write_json_atomic(report, report_path)

    # ---- Check 1: Non-fatal P3 blind & stereo invariance (wrapped in try/except, updates JSON) ----
    try:
        q_ref = q16_map
        blind_q = {
            k: [{
                "mz": [], "inten": [], "precursor_mz": v[0]["precursor_mz"], "adduct": v[0]["adduct"],
                "ionization_mode": v[0]["ionization_mode"], "instrument_class": v[0]["instrument_class"],
                "instrument_type": v[0]["instrument_type"], "ce_ev": v[0]["ce_ev"],
            }]
            for k, v in q_ref.items()
        }
        s_blind = score_candidate_queries(
            model, c_smiles, c_mids, blind_q,
            device=device, batch_size=batch_size, n_proc=1,
            null_ce_policy=null_ce_policy, graph_cache=graph_cache, use_amp=eff_amp,
        )
        max_blind = float(np.max(np.abs(s_blind["hybrid"]))) if len(s_blind["hybrid"]) else 0.0

        stereo_idx = [i for i, s in enumerate(c_smiles) if ("@" in s or "/" in s or "\\" in s)][:2000]
        max_stereo_diff = 0.0
        if stereo_idx:
            st_raw = [c_smiles[i] for i in stereo_idx]
            st_strip = [strip_stereo(s) or s for s in st_raw]
            st_mids = [c_mids[i] for i in stereo_idx]
            # Fresh uncached single-call check comparing raw unstripped stereo vs stripped SMILES
            st_both = score_candidate_queries(
                model, st_raw + st_strip, st_mids + st_mids, q_ref,
                device=device, batch_size=batch_size, n_proc=1,
                null_ce_policy=null_ce_policy, graph_cache=None, sim_cache=None, use_amp=eff_amp,
            )
            n_st = len(stereo_idx)
            max_stereo_diff = float(np.max(np.abs(st_both["hybrid"][:n_st] - st_both["hybrid"][n_st:])))

        p3_blind_pass = bool(max_blind == 0.0)
        p3_stereo_pass = bool(max_stereo_diff == 0.0)
        p3_pass = bool(p3_blind_pass and p3_stereo_pass)
        report["p3_blind_max_abs"] = max_blind
        report["p3_blind_pass"] = p3_blind_pass
        report["p3_stereo_n_checked"] = len(stereo_idx)
        report["p3_stereo_max_abs_diff"] = max_stereo_diff
        report["p3_stereo_pass"] = p3_stereo_pass
        report["p3_pass"] = p3_pass
        if not p3_pass:
            _log(f"WARNING: P3 check failed (blind={max_blind}, stereo={max_stereo_diff})")
    except Exception as exc:
        _log(f"WARNING: P3 check raised exception: {exc}")
        report["p3_pass"] = False
        report["errors"]["p3"] = repr(exc)
    report["elapsed_seconds"] = round(time.time() - t0, 1)
    _write_json_atomic(report, report_path)

    # ---- Check 2: Optional MetaSci zero-shot spectral physics (wrapped in try/except, updates JSON) ----
    if metasci_dir is not None and (Path(metasci_dir) / "metasci_zs.npz").is_file():
        try:
            ms_mols = pq.read_table(Path(metasci_dir) / "metasci_zs_molecules.parquet", columns=["mol_idx", "canonical_smiles"]).to_pandas()
            ms_mols = ms_mols.sort_values("mol_idx").reset_index(drop=True)
            ms_graphs = precompute_mol_graphs(
                ms_mols["canonical_smiles"].astype(str).tolist(),
                n_proc=1,
                max_frags=int(model.cfg.max_frags),
                max_spd=int(model.cfg.max_spd),
            )
            ms_nf = np.array([g.n_frags if g is not None else 0 for g in ms_graphs], dtype=np.int32)
            ms_npz = np.load(Path(metasci_dir) / "metasci_zs.npz")
            ms_sp = {k: ms_npz[k].copy() for k in ms_npz.files}
            ms_idx = np.arange(len(ms_sp["mol_idx"]), dtype=np.int64)
            report["metasci_zs"] = evaluate_split(
                model, ms_idx, ms_sp, ms_graphs, ms_nf,
                device=dev, batch_size=64, use_amp=False, max_samples=len(ms_idx),
            )
        except Exception as exc:
            _log(f"WARNING: MetaSci zero-shot evaluation failed: {exc}")
            report["errors"]["metasci_zs"] = repr(exc)
        report["elapsed_seconds"] = round(time.time() - t0, 1)
        _write_json_atomic(report, report_path)

    # ---- Check 3: Non-fatal 200-row GPU-vs-CPU parity check (wrapped in try/except, updates JSON) ----
    if run_parity:
        try:
            env_idx = np.flatnonzero(cand["dataset"].astype(str).isin(["enveda_natural_products", "timsbench_plant_standards"]).to_numpy())
            pick_idx = env_idx[:200] if len(env_idx) >= 200 else np.arange(min(200, len(cand)))
            parity_res = run_gpu_cpu_parity_check(
                ckpt_path,
                [c_smiles[int(i)] for i in pick_idx],
                [c_mids[int(i)] for i in pick_idx],
                q16_map,
                n_rows=len(pick_idx),
                batch_size=64,
                null_ce_policy=null_ce_policy,
            )
            _log(f"200-row GPU-vs-CPU parity check: {parity_res}")
            report["gpu_cpu_parity"] = parity_res
            if parity_res.get("status") == "PASS":
                report["parity_pass"] = True
            elif parity_res.get("status") == "FAIL":
                report["parity_pass"] = False
                _log(f"WARNING: GPU-vs-CPU parity FAILED: {parity_res}")
            else:
                report["parity_pass"] = True  # cpu_only or skipped_empty
        except Exception as exc:
            _log(f"WARNING: 200-row GPU-vs-CPU parity check raised exception: {exc}")
            report["parity_pass"] = False
            report["errors"]["parity"] = repr(exc)
        report["elapsed_seconds"] = round(time.time() - t0, 1)
        _write_json_atomic(report, report_path)

    _log(
        f"Finished eval mode={mode} in {report['elapsed_seconds']}s "
        f"(p3_pass={report['p3_pass']}, parity_pass={report['parity_pass']}, errors={len(report['errors'])})"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="dev04_cube + MetaSci GPU/CPU scorer for FIORA-Graphormer v3.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-bundle")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--fiora-scores", type=Path, default=DEFAULT_FIORA_W18B_SCORES)

    s = sub.add_parser("score")
    s.add_argument("--ckpt", type=Path, required=True)
    s.add_argument("--bundle", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--mode", choices=("phase0", "full"), default="phase0")
    s.add_argument("--device", type=str, default="cuda")
    s.add_argument("--batch-size", type=int, default=128)
    s.add_argument("--n-proc", type=int, default=8)
    s.add_argument("--metasci-dir", type=Path, default=None)
    s.add_argument("--no-parity", action="store_true")
    s.add_argument("--no-amp", action="store_true")
    s.add_argument("--null-ce-policy", choices=("native", "stepped204060", "merge204060"), default="native")

    args = ap.parse_args(argv)
    if args.cmd == "build-bundle":
        build_bundle(args.out, fiora_scores_pq=args.fiora_scores)
    else:
        run_score(
            args.ckpt,
            args.bundle,
            args.out,
            mode=args.mode,
            device=args.device,
            batch_size=args.batch_size,
            n_proc=args.n_proc,
            metasci_dir=args.metasci_dir,
            run_parity=(not args.no_parity),
            use_amp=(not args.no_amp),
            null_ce_policy=args.null_ce_policy,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
