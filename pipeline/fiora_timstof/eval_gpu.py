"""Self-contained dev04_cube GPU scorer & Phase-0 Kill-Gate evaluator for FIORA-timsTOF v2.

Strict data locks:
  - Reads ONLY the 4 dev04 datasets (`is_dev04 == True`, 3,370 molecules max).
  - Refuses any path containing `casmi`, `sealed_1_3`, or `final_slice_t1`.
  - Never loads `S_conf` when preparing `S_sel` P1 foreign-donor pairs.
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
from scipy.stats import spearmanr  # noqa: E402

from pipeline.fiora_timstof.chemistry import strip_stereo  # noqa: E402
from pipeline.fiora_timstof.model import load_checkpoint  # noqa: E402
from pipeline.fiora_timstof.scoring import featurize_smiles_map, score_candidate_queries  # noqa: E402

DEV_DATASETS: dict[str, str] = {
    "enveda_natural_products": "3a087f5cd97bb869",
    "timsbench_plant_standards": "8b1bbda511116c24",
    "public_natural_products": "f242d50756e10c63",
    "gnps_timstof_stress": "39e5eb4ccb6b1cca",
}
PHASE0_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")


def _log(*a: Any) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _guard(path: Path) -> Path:
    s = str(path).lower()
    for bad in ("casmi", "sealed_1_3", "final_slice_t1"):
        if bad in s:
            raise PermissionError(f"STRICT LOCK: refused path {path}")
    return path


def build_bundle(out_dir: Path) -> dict[str, Any]:
    """Build self-contained dev04-only scoring bundle locally (0 CU, 0 CASMI reads)."""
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

    cand_path = out_dir / "candidates.parquet"
    pq.write_table(pa.Table.from_pandas(bc, preserve_index=False), cand_path, compression="zstd")
    pq.write_table(pa.Table.from_pandas(mols, preserve_index=False), out_dir / "molecules.parquet", compression="zstd")
    _log(f"Wrote {len(bc):,} shortlisted dev04 candidate rows ({bc['smiles'].nunique():,} unique SMILES)")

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
        pq.write_table(pa.Table.from_pandas(q_all, preserve_index=False), out_dir / f"queries_{tier}.parquet", compression="zstd")
        _log(f"Wrote queries_{tier}.parquet: {len(q_all):,} spectra")

    U_sel = OS.load_dev04_universe(population="sel", exclude_inspected=True)
    donors = OS.build_compat_null_donors(U_sel)
    donors_path = out_dir / "s_sel_p1_donors.parquet"
    pq.write_table(pa.Table.from_pandas(donors, preserve_index=False), donors_path, compression="zstd")
    s_sel_keys = U_sel.rows[["dataset", "molecule_id", "key", "orig_row"]].copy()
    pq.write_table(pa.Table.from_pandas(s_sel_keys, preserve_index=False), out_dir / "s_sel_rows.parquet", compression="zstd")
    _log(f"Wrote s_sel_p1_donors.parquet: {len(donors):,} donor pairs ({U_sel.n_molecules} S_sel mols)")

    info = {
        "n_molecules": int(len(mols)),
        "n_candidate_rows": int(len(bc)),
        "n_unique_smiles": int(bc["smiles"].nunique()),
        "casmi_files_read": 0,
    }
    (out_dir / "bundle_info.json").write_text(json.dumps(info, indent=2, sort_keys=True))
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


def _compute_phase0_diagnostics(
    cand: pd.DataFrame,
    scores: dict[str, np.ndarray],
    mols: pd.DataFrame,
) -> dict[str, Any]:
    """Compute Phase-0 Kill-Gate metrics: standalone MRR, all-candidate & same-formula 75/25 blend
    gains over GLACIER v2, Spearman r vs GLACIER v2, and adduct/polarity breakdown."""
    df = cand.copy()
    df["fiora_hybrid"] = scores["hybrid"]
    df["fiora_cosine"] = scores["cosine"]
    df["fiora_entropy"] = scores["entropy"]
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
        rrs = []
        top1 = []
        for (_ds, _mid), g in sub.groupby(["dataset", "molecule_id"], sort=False):
            ans = g["is_answer"].to_numpy(dtype=bool)
            if not ans.any():
                rrs.append(0.0)
                top1.append(0.0)
                continue
            vals = np.nan_to_num(g[col].to_numpy(dtype=np.float64), nan=-1e9)
            rank = _rank_of(vals, ans)
            rrs.append(1.0 / rank if rank <= 25.0 else 0.0)
            top1.append(1.0 if rank == 1.0 else 0.0)
        return {
            "n": len(rrs),
            "mrr25": round(float(np.mean(rrs)) if rrs else 0.0, 5),
            "top1": round(float(np.mean(top1)) if top1 else 0.0, 5),
        }

    def _all_cand_blend(sub: pd.DataFrame, fiora_col: str = "fiora_hybrid") -> dict[str, Any]:
        g_rr, b25_rr, b35_rr = [], [], []
        for (_ds, _mid), g in sub.groupby(["dataset", "molecule_id"], sort=False):
            ans = g["is_answer"].to_numpy(dtype=bool)
            if not ans.any():
                g_rr.append(0.0)
                b25_rr.append(0.0)
                b35_rr.append(0.0)
                continue
            gv = np.nan_to_num(g["glacier_v2_bf"].to_numpy(dtype=np.float64), nan=0.0)
            fv = np.nan_to_num(g[fiora_col].to_numpy(dtype=np.float64), nan=0.0)
            zg = (gv - gv.mean()) / max(gv.std(), 1e-6)
            zf = (fv - fv.mean()) / max(fv.std(), 1e-6)
            rg = _rank_of(gv, ans)
            r25 = _rank_of(0.75 * zg + 0.25 * zf, ans)
            r35 = _rank_of(0.65 * zg + 0.35 * zf, ans)
            g_rr.append(1.0 / rg if rg <= 25.0 else 0.0)
            b25_rr.append(1.0 / r25 if r25 <= 25.0 else 0.0)
            b35_rr.append(1.0 / r35 if r35 <= 25.0 else 0.0)
        gm = float(np.mean(g_rr)) if g_rr else 0.0
        b25m = float(np.mean(b25_rr)) if b25_rr else 0.0
        b35m = float(np.mean(b35_rr)) if b35_rr else 0.0
        return {
            "glacier_mrr25": round(gm, 5),
            "blend_75g_25f_mrr25": round(b25m, 5),
            "blend_75g_25f_gain": round(b25m - gm, 5),
            "blend_65g_35f_mrr25": round(b35m, 5),
            "blend_65g_35f_gain": round(b35m - gm, 5),
        }

    def _same_formula_stats(sub: pd.DataFrame) -> dict[str, Any]:
        rhos = []
        glacier_miss_fiora_wins = 0
        glacier_miss_total = 0
        fiora_sf_rr = []
        glacier_sf_rr = []
        blend_sf_rr = []
        for (_ds, _mid), g in sub.groupby(["dataset", "molecule_id"], sort=False):
            ans = g["is_answer"].to_numpy(dtype=bool)
            if not ans.any():
                continue
            ans_fk = g.loc[ans, "formula_key"].iloc[0]
            sf = g[g["formula_key"] == ans_fk]
            if len(sf) < 2:
                continue
            a_mask = sf["is_answer"].to_numpy(dtype=bool)
            fv = np.nan_to_num(sf["fiora_hybrid"].to_numpy(dtype=np.float64), nan=0.0)
            gv = np.nan_to_num(sf["glacier_v2_bf"].to_numpy(dtype=np.float64), nan=0.0)
            if np.std(fv) > 1e-12 and np.std(gv) > 1e-12:
                r, _ = spearmanr(fv, gv)
                if np.isfinite(r):
                    rhos.append(float(r))
            rf = _rank_of(fv, a_mask)
            rg = _rank_of(gv, a_mask)
            zf = (fv - fv.mean()) / max(fv.std(), 1e-6)
            zg = (gv - gv.mean()) / max(gv.std(), 1e-6)
            rb = _rank_of(0.75 * zg + 0.25 * zf, a_mask)
            fiora_sf_rr.append(1.0 / rf)
            glacier_sf_rr.append(1.0 / rg)
            blend_sf_rr.append(1.0 / rb)
            if rg > 1.0:
                glacier_miss_total += 1
                if rf < rg:
                    glacier_miss_fiora_wins += 1
        return {
            "n_sf_mols": len(fiora_sf_rr),
            "median_spearman_vs_glacier": round(float(np.median(rhos)) if rhos else float("nan"), 4),
            "mean_spearman_vs_glacier": round(float(np.mean(rhos)) if rhos else float("nan"), 4),
            "fiora_same_formula_mrr": round(float(np.mean(fiora_sf_rr)) if fiora_sf_rr else 0.0, 5),
            "glacier_same_formula_mrr": round(float(np.mean(glacier_sf_rr)) if glacier_sf_rr else 0.0, 5),
            "blend_75g_25f_same_formula_mrr": round(float(np.mean(blend_sf_rr)) if blend_sf_rr else 0.0, 5),
            "blend_gain_over_glacier_sf_mrr": round(float(np.mean(blend_sf_rr) - np.mean(glacier_sf_rr)) if fiora_sf_rr else 0.0, 5),
            "glacier_miss_rescue_rate": round(glacier_miss_fiora_wins / max(glacier_miss_total, 1), 4),
            "glacier_miss_fiora_better": glacier_miss_fiora_wins,
            "glacier_miss_total": glacier_miss_total,
        }

    out: dict[str, Any] = {"by_dataset": {}}
    for ds, g in df.groupby("dataset", sort=True):
        ds_rec = {
            "fiora_hybrid": _mrr_for(g, "fiora_hybrid"),
            "fiora_cosine": _mrr_for(g, "fiora_cosine"),
            "fiora_entropy": _mrr_for(g, "fiora_entropy"),
            "glacier_v2_bf": _mrr_for(g, "glacier_v2_bf"),
            "all_cand_blend_hybrid": _all_cand_blend(g, "fiora_hybrid"),
            "all_cand_blend_entropy": _all_cand_blend(g, "fiora_entropy"),
            "same_formula": _same_formula_stats(g),
        }
        neg_only = g[g["polarity"].astype(str) == "neg_only"]
        if len(neg_only):
            ds_rec["neg_only_fiora"] = _mrr_for(neg_only, "fiora_hybrid")
            ds_rec["neg_only_glacier"] = _mrr_for(neg_only, "glacier_v2_bf")
        na_k = g[g["has_na_k"].fillna(False).astype(bool)]
        if len(na_k):
            ds_rec["has_na_k_fiora"] = _mrr_for(na_k, "fiora_hybrid")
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
    batch_size: int = 512,
    n_proc: int = 8,
) -> dict[str, Any]:
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, meta = load_checkpoint(ckpt_path, device=device, use_ema=True)
    max_frags = int(model.cfg.max_frags)
    _log(f"Loaded checkpoint {ckpt_path.name} (epoch={meta.get('epoch')}, step={meta.get('global_step')}, max_frags={max_frags}) on {device}")

    mols = pq.read_table(bundle_dir / "molecules.parquet").to_pandas()
    cand = pq.read_table(bundle_dir / "candidates.parquet").to_pandas()
    if mode == "phase0":
        mols = mols[mols["dataset"].isin(PHASE0_DATASETS)].reset_index(drop=True)
        cand = cand[cand["dataset"].isin(PHASE0_DATASETS)].reset_index(drop=True)

    uniq_canon = sorted({c for s in cand["smiles"].astype(str).unique() if (c := strip_stereo(s)) is not None})
    _log(f"Featurizing {len(uniq_canon):,} unique candidate structures (max_frags={max_frags}) on {n_proc} workers...")
    graph_cache = featurize_smiles_map(uniq_canon, n_proc=n_proc, max_frags=max_frags)

    c_smiles = cand["smiles"].astype(str).tolist()
    c_mids = [f"{d}|{m}" for d, m in zip(cand["dataset"].astype(str), cand["molecule_id"].astype(str))]

    q3 = pq.read_table(bundle_dir / "queries_up_to_3_spectra.parquet").to_pandas()
    if mode == "phase0":
        q3 = q3[q3["dataset"].isin(PHASE0_DATASETS)]
    q3_map = _build_query_dict(q3)

    t_s = time.time()
    s3 = score_candidate_queries(
        model, c_smiles, c_mids, q3_map, device=device, batch_size=batch_size, n_proc=n_proc, graph_cache=graph_cache
    )
    _log(f"Scored up_to_3 ({len(cand):,} rows) in {time.time() - t_s:.1f}s")
    diag = _compute_phase0_diagnostics(cand, s3, mols)

    s3_unk = score_candidate_queries(
        model, c_smiles, c_mids, q3_map, device=device, batch_size=batch_size, n_proc=n_proc,
        instrument_override=0, graph_cache=graph_cache
    )
    diag_unk = _compute_phase0_diagnostics(cand, s3_unk, mols)

    s3_qtof = score_candidate_queries(
        model, c_smiles, c_mids, q3_map, device=device, batch_size=batch_size, n_proc=n_proc,
        instrument_override=3, graph_cache=graph_cache
    )
    diag_qtof = _compute_phase0_diagnostics(cand, s3_qtof, mols)

    s3_m204060 = score_candidate_queries(
        model, c_smiles, c_mids, q3_map, device=device, batch_size=batch_size, n_proc=n_proc,
        null_ce_policy="merge204060", graph_cache=graph_cache
    )

    out_df = cand[["dataset", "molecule_id", "key", "orig_row"]].copy()
    out_df["fiora_u3_hybrid"] = s3["hybrid"]
    out_df["fiora_u3_cosine"] = s3["cosine"]
    out_df["fiora_u3_entropy"] = s3["entropy"]
    out_df["fiora_u3_n_spec"] = s3["n_scored_spectra"]
    out_df["fiora_u3_hybrid_inst_unk"] = s3_unk["hybrid"]
    out_df["fiora_u3_hybrid_inst_qtof"] = s3_qtof["hybrid"]
    out_df["fiora_u3_hybrid_m204060"] = s3_m204060["hybrid"]

    # P3 blind & stereo controls (verify exact 0.0!)
    blind_q = {
        k: [{
            "mz": [], "inten": [], "precursor_mz": v[0]["precursor_mz"], "adduct": v[0]["adduct"],
            "ionization_mode": v[0]["ionization_mode"], "instrument_class": v[0]["instrument_class"],
            "instrument_type": v[0]["instrument_type"], "ce_ev": v[0]["ce_ev"],
        }]
        for k, v in q3_map.items()
    }
    s3_blind = score_candidate_queries(
        model, c_smiles, c_mids, blind_q, device=device, batch_size=batch_size, n_proc=1, graph_cache=graph_cache
    )
    max_blind = float(np.max(np.abs(s3_blind["hybrid"]))) if len(s3_blind["hybrid"]) else 0.0
    out_df["fiora_u3_blind"] = s3_blind["hybrid"]

    stereo_idx = [i for i, s in enumerate(c_smiles) if ("@" in s or "/" in s or "\\" in s)][:2000]
    max_stereo_diff = 0.0
    if stereo_idx:
        st_raw = [c_smiles[i] for i in stereo_idx]
        st_strip = [strip_stereo(s) or s for s in st_raw]
        st_mids = [c_mids[i] for i in stereo_idx]
        # Score raw stereo SMILES and stereo-stripped SMILES together in one identical-batch call
        # so batch-shape fp32 rounding cannot create spurious ~1e-9 drift; exact 0.0 verifies P3 stereo.
        st_both = score_candidate_queries(
            model, st_raw + st_strip, st_mids + st_mids, q3_map, device=device, batch_size=batch_size, n_proc=1, graph_cache=graph_cache
        )
        n_st = len(stereo_idx)
        max_stereo_diff = float(np.max(np.abs(st_both["hybrid"][:n_st] - st_both["hybrid"][n_st:])))

    if mode == "full":
        q16 = pq.read_table(bundle_dir / "queries_up_to_16_spectra.parquet").to_pandas()
        q16_map = _build_query_dict(q16)
        t16 = time.time()
        s16 = score_candidate_queries(
            model, c_smiles, c_mids, q16_map, device=device, batch_size=batch_size, n_proc=n_proc, graph_cache=graph_cache
        )
        _log(f"Scored up_to_16 ({len(cand):,} rows) in {time.time() - t16:.1f}s")
        s16_m204060 = score_candidate_queries(
            model, c_smiles, c_mids, q16_map, device=device, batch_size=batch_size, n_proc=n_proc,
            null_ce_policy="merge204060", graph_cache=graph_cache
        )
        out_df["fiora_u16_hybrid"] = s16["hybrid"]
        out_df["fiora_u16_cosine"] = s16["cosine"]
        out_df["fiora_u16_entropy"] = s16["entropy"]
        out_df["fiora_u16_n_spec"] = s16["n_scored_spectra"]
        out_df["fiora_u16_hybrid_m204060"] = s16_m204060["hybrid"]

        donors_path = bundle_dir / "s_sel_p1_donors.parquet"
        s_sel_rows_path = bundle_dir / "s_sel_rows.parquet"
        if donors_path.is_file() and s_sel_rows_path.is_file():
            tp1 = time.time()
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
                model, p1_smiles, p1_donor_mids, q3_map, device=device, batch_size=batch_size, n_proc=n_proc, graph_cache=graph_cache
            )
            p1_out = p1_df[["dataset", "molecule_id", "key", "orig_row", "donor_molecule_id"]].copy()
            p1_out["score"] = p1_s["hybrid"]
            p1_out["score_cosine"] = p1_s["cosine"]
            p1_out["score_entropy"] = p1_s["entropy"]
            pq.write_table(pa.Table.from_pandas(p1_out, preserve_index=False), out_dir / "s_sel_p1_null_scores.parquet", compression="zstd")
            _log(f"Scored S_sel P1 foreign-donor nulls ({len(p1_out):,} rows) in {time.time() - tp1:.1f}s")

    scores_path = out_dir / f"dev04_scores_{mode}.parquet"
    pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), scores_path, compression="zstd")

    report = {
        "mode": mode,
        "checkpoint": str(ckpt_path.name),
        "epoch": meta.get("epoch"),
        "global_step": meta.get("global_step"),
        "elapsed_seconds": round(time.time() - t0, 1),
        "p3_blind_max_abs": max_blind,
        "p3_stereo_n_checked": len(stereo_idx),
        "p3_stereo_max_abs_diff": max_stereo_diff,
        "diagnostics_native_inst": diag,
        "diagnostics_inst_unknown": diag_unk,
        "diagnostics_inst_qtof": diag_qtof,
    }
    (out_dir / f"eval_{mode}_report.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    _log(f"Saved {scores_path} and eval_{mode}_report.json in {time.time() - t0:.1f}s")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="dev04_cube GPU scorer & Phase-0 evaluator for FIORA-timsTOF v2.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-bundle")
    b.add_argument("--out", type=Path, required=True)

    s = sub.add_parser("score")
    s.add_argument("--ckpt", type=Path, required=True)
    s.add_argument("--bundle", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--mode", choices=("phase0", "full"), default="phase0")
    s.add_argument("--device", type=str, default="cuda")
    s.add_argument("--batch-size", type=int, default=512)
    s.add_argument("--n-proc", type=int, default=8)

    args = ap.parse_args(argv)
    if args.cmd == "build-bundle":
        build_bundle(args.out)
    else:
        run_score(
            args.ckpt,
            args.bundle,
            args.out,
            mode=args.mode,
            device=args.device,
            batch_size=args.batch_size,
            n_proc=args.n_proc,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
