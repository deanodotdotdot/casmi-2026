"""Strict `dev04_cube` Evaluator for W13-C1 (`exp-w13c-subformula-ranker-fp`).

STRICT CASMI LOCK:
  - Calls `dev04_cube.assert_no_casmi(...)` on all datasets.
  - NEVER reads `casmi2022_transfer`, `casmi2017`, or `fold == "external_check"`.
  - Records `casmi_files_read = 0` in all output JSON reports.

Evaluates a trained W13-C1 checkpoint on `dev04_cube` (folds 0..4, unseen molecules):
  1. Standalone Head-2 MaxSim + Global `Top-1` and `MRR@25` across `enveda_0_4`, `timsbench`,
     `np_cho`, `np_0_4`, `gnps_0_4`, `all_dev04`.
  2. Head-1 `5,286`-bit FP Tanimoto (soft & binary `@0.35`, `@0.50`, plus `[:4096]` `Morgan-4096`
     slice for `W13-B` `MS-BART` compatibility) on `enveda_0_4`, `timsbench`, `np_0_4`, `all_dev04`.
  3. Orthogonality: within-molecule Spearman `r` between W13-C1 scores and `ranker_ens4`,
     `glacier_v2`, `flare_v2`, and `analogue` (`lib_t1a` / analogue feature).
  4. Official `judge.py cube --tier dev04` 5-fold OOF `w >= 0` 5th spectral channel integration
     with `0%` prior shrinkage and frozen priors!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem import rdMolDescriptors  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
import torch  # noqa: E402

from pipeline.evaluation.dev04_cube import DEFAULT_SHARED_CUBE, DEV_DATASETS, assert_no_casmi  # noqa: E402
from pipeline.flare.graph_data import collate_compact_graphs, featurize_compact_graph, move_graph_batch  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.subformula_ranker.data import encode_adduct_id, encode_energy_vec, encode_polarity_id  # noqa: E402
from pipeline.subformula_ranker.fp_targets import (  # noqa: E402
    MORGAN_R2_BITS,
    compute_fp_5286,
    tanimoto_metrics_np,
)
from pipeline.subformula_ranker.model import SubformulaRankerModel, score_candidates  # noqa: E402
from pipeline.subformula_ranker.tokenizer import tokenize_spectrum  # noqa: E402


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_collision_energy(val: Any) -> tuple[float, int]:
    """Parse scalar or array/stepped `collision_energy_ev` into `(mean_ce_ev, is_stepped_flag)`."""
    if val is None:
        return -1.0, 0
    if isinstance(val, (list, tuple, np.ndarray)):
        arr = [float(x) for x in val if x is not None and np.isfinite(float(x)) and float(x) >= 0.0]
        if not arr:
            return -1.0, 0
        return float(np.mean(arr)), int(len(arr) > 1)
    try:
        f = float(val)
        return (f, 0) if (np.isfinite(f) and f >= 0.0) else (-1.0, 0)
    except Exception:  # noqa: BLE001
        return -1.0, 0


def load_dev04_spectra_from_index(mols_df: pd.DataFrame) -> pd.DataFrame:
    """Load `up_to_16_spectra.parquet` across DEV_DATASETS via `evaluation/index.json` (0 CASMI reads)."""
    assert_no_casmi(DEV_DATASETS)
    with open(INPUTS / "evaluation" / "index.json", encoding="utf-8") as fh:
        eval_idx = json.load(fh)
    parts: list[pd.DataFrame] = []
    for ds in DEV_DATASETS:
        ds_dir = Path(eval_idx["datasets"][ds]["dir"])
        sp = ds_dir / "queries" / "up_to_16_spectra.parquet"
        df = pq.read_table(
            sp,
            columns=[
                "molecule_id",
                "ms2_mzs",
                "ms2_normalized_intensities",
                "precursor_mz",
                "adduct",
                "collision_energy_ev",
            ],
        ).to_pandas()
        dev_ids = set(mols_df[mols_df["dataset"] == ds]["molecule_id"])
        df = df[df["molecule_id"].isin(dev_ids)].copy()
        df["dataset"] = ds
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def compute_ranking_metrics(df: pd.DataFrame, score_col: str, cut: int = 25) -> dict[str, float]:
    """Compute per-molecule Top-1 and MRR@cut from candidate score table."""
    top1_hits: list[float] = []
    rr_vals: list[float] = []
    for _, grp in df.groupby(["dataset", "molecule_id"], sort=False):
        ans_mask = grp["is_answer"].to_numpy(dtype=bool)
        if not ans_mask.any():
            continue
        sc = grp[score_col].to_numpy(dtype=np.float64)
        sc = np.where(np.isfinite(sc), sc, -1e9)
        order = np.argsort(-sc, kind="mergesort")
        ranks = np.nonzero(ans_mask[order])[0]
        best_rank = int(ranks[0]) + 1
        top1_hits.append(1.0 if best_rank == 1 else 0.0)
        rr_vals.append(1.0 / float(best_rank) if best_rank <= cut else 0.0)
    n = len(top1_hits)
    return {
        "n_molecules": n,
        "top1": round(float(np.mean(top1_hits)) if n else 0.0, 5),
        f"mrr@{cut}": round(float(np.mean(rr_vals)) if n else 0.0, 5),
    }


def compute_within_mol_spearman(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    min_cands: int = 5,
) -> dict[str, float]:
    """Compute mean/median within-molecule Spearman rank correlation between two spectral channels."""
    corrs: list[float] = []
    for _, grp in df.groupby(["dataset", "molecule_id"], sort=False):
        a = grp[col_a].to_numpy(dtype=np.float64)
        b = grp[col_b].to_numpy(dtype=np.float64)
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < min_cands:
            continue
        a_ok, b_ok = a[ok], b[ok]
        if np.std(a_ok) < 1e-12 or np.std(b_ok) < 1e-12:
            continue
        r = float(spearmanr(a_ok, b_ok).statistic)
        if np.isfinite(r):
            corrs.append(r)
    return {
        "n_molecules": len(corrs),
        "mean_spearman_r": round(float(np.mean(corrs)) if corrs else float("nan"), 5),
        "median_spearman_r": round(float(np.median(corrs)) if corrs else float("nan"), 5),
    }


def fit_oof_nonneg_channel_weight(
    df: pd.DataFrame,
    base_col: str,
    new_col: str,
    *,
    fold_col: str = "fold",
    grid: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit 5-fold OOF `w >= 0` weight for adding `new_col` as a 5th spectral channel (0% prior shrinkage)."""
    if grid is None:
        grid = np.linspace(0.0, 0.50, 51)
    folds = sorted(str(f) for f in df[fold_col].dropna().unique() if str(f) in {"0", "1", "2", "3", "4"})
    oof_scores = np.full(len(df), np.nan, dtype=np.float64)
    chosen_w: dict[str, float] = {}

    # Per-molecule z-score normalization of both channels before linear combination
    b_raw = df[base_col].to_numpy(dtype=np.float64)
    n_raw = df[new_col].to_numpy(dtype=np.float64)
    b_z = np.zeros_like(b_raw)
    n_z = np.zeros_like(n_raw)
    for _, idx in df.groupby(["dataset", "molecule_id"], sort=False).groups.items():
        ii = np.asarray(idx, dtype=np.int64)
        bv = b_raw[ii]
        nv = n_raw[ii]
        b_z[ii] = (bv - np.nanmean(bv)) / max(float(np.nanstd(bv)), 1e-6)
        n_z[ii] = (nv - np.nanmean(nv)) / max(float(np.nanstd(nv)), 1e-6)

    oof_delta = np.zeros(len(df), dtype=np.float64)
    for f_val in folds:
        val_mask = (df[fold_col].astype(str) == f_val).to_numpy()
        tr_mask = ~val_mask
        tr_df = df.loc[tr_mask, ["dataset", "molecule_id", "is_answer"]].copy()
        best_w = 0.0
        best_mrr = -1.0
        for w in grid:
            tr_df["_sc"] = b_z[tr_mask] + float(w) * n_z[tr_mask]
            m = compute_ranking_metrics(tr_df, "_sc", cut=25)["mrr@25"]
            if m > best_mrr:
                best_mrr = m
                best_w = float(w)
        chosen_w[f_val] = round(best_w, 4)
        oof_delta[val_mask] = best_w * n_z[val_mask]
        oof_scores[val_mask] = b_z[val_mask] + oof_delta[val_mask]

    return {
        "chosen_weights_by_fold": chosen_w,
        "mean_weight": round(float(np.mean(list(chosen_w.values()))) if chosen_w else 0.0, 4),
        "min_weight_ge_0": all(w >= 0.0 for w in chosen_w.values()),
        "prior_shrinkage": 0.0,
        "oof_delta": oof_delta,
        "oof_scores": oof_scores,
    }


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Strict dev04_cube evaluator for W13-C1 (0 CASMI reads)")
    ap.add_argument("--ckpt", type=Path, required=True, help="Path to trained W13-C1 checkpoint (.pt)")
    ap.add_argument("--cube", type=Path, default=DEFAULT_SHARED_CUBE)
    ap.add_argument("--spectra-parquet", type=Path, default=None, help="dev04 up_to_16_spectra.parquet")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", type=str, default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--run-judge", action="store_true", help="Invoke official judge.py cube --tier dev04")
    return ap


def evaluate_dev04(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    model, meta = SubformulaRankerModel.load(args.ckpt, device=device)
    model.eval()
    tok_cfg = model.tokenizer_cfg

    cube_dir = Path(args.cube)
    mols_df = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
    cands_df = pq.read_table(cube_dir / "base_candidates.parquet").to_pandas()

    # STRICT CASMI LOCK
    assert_no_casmi(mols_df["dataset"].unique().tolist())
    assert_no_casmi(cands_df["dataset"].unique().tolist())

    # Exclude fold == "external_check" strictly
    if "fold" in mols_df.columns:
        mols_df = mols_df[mols_df["fold"].astype(str).isin({"0", "1", "2", "3", "4"})].copy()

    # Load existing spectral channels for within-molecule Spearman orthogonality audit
    channel_dfs: dict[str, pd.DataFrame] = {}
    for cname in ("ranker_ens4", "glacier_v2", "flare_v1_v2", "lib_t1a"):
        cpath = cube_dir / "channels" / f"{cname}.parquet"
        if cpath.is_file():
            channel_dfs[cname] = pq.read_table(cpath).to_pandas()

    # Load spectra either from explicit --spectra-parquet or via evaluation/index.json (0 CASMI reads)
    spec_df: pd.DataFrame | None = None
    if args.spectra_parquet is not None and Path(args.spectra_parquet).is_file():
        spec_df = pq.read_table(args.spectra_parquet).to_pandas()
        assert_no_casmi(spec_df["dataset"].unique().tolist())
    elif (INPUTS / "evaluation" / "index.json").is_file():
        spec_df = load_dev04_spectra_from_index(mols_df)

    fp_metrics: dict[str, Any] = {}
    ranking_metrics: dict[str, Any] = {}
    spearman_report: dict[str, Any] = {}
    oof_fit_summary: dict[str, Any] | None = None
    judge_summary: dict[str, Any] | None = None

    if spec_df is not None and len(spec_df) > 0:
        # Derive exact neutral formula per (dataset, molecule_id) from base_candidates (CalcMolFormula)
        mid_to_form: dict[tuple[str, Any], str] = {}
        for (ds, mid), grp in cands_df.groupby(["dataset", "molecule_id"], sort=False):
            smi0 = str(grp["smiles"].iloc[0])
            mol0 = Chem.MolFromSmiles(smi0)
            mid_to_form[(str(ds), mid)] = rdMolDescriptors.CalcMolFormula(mol0) if mol0 is not None else ""
        ans_rows = cands_df[cands_df["is_answer"].astype(bool)]
        mid_to_smi: dict[tuple[str, Any], str] = {
            (str(r["dataset"]), r["molecule_id"]): str(r["smiles"]) for _, r in ans_rows.iterrows()
        }

        mz_col = "ms2_mzs" if "ms2_mzs" in spec_df.columns else "mz"
        it_col = "ms2_normalized_intensities" if "ms2_normalized_intensities" in spec_df.columns else "inten"
        ce_col = "collision_energy_ev" if "collision_energy_ev" in spec_df.columns else "ce_ev"

        # Encode spectra per molecule (mean FP logits & MaxSim tokens)
        mol_fp_probs: dict[tuple[str, Any], np.ndarray] = {}
        mol_spec_enc: dict[tuple[str, Any], dict[str, torch.Tensor]] = {}
        with torch.no_grad():
            for (ds, mid), grp in spec_df.groupby(["dataset", "molecule_id"], sort=False):
                form = mid_to_form.get((str(ds), mid), "")
                toks = []
                add_ids = []
                pol_ids = []
                en_vecs = []
                stp_ids = []
                for _, row in grp.iterrows():
                    tok = tokenize_spectrum(
                        row[mz_col],
                        row[it_col],
                        float(row["precursor_mz"]),
                        form,
                        str(row["adduct"]),
                        cfg=tok_cfg,
                    )
                    toks.append(tok)
                    add_ids.append(encode_adduct_id(str(row["adduct"])))
                    pol_ids.append(encode_polarity_id(str(row["adduct"])))
                    ce_v, stp_v = parse_collision_energy(row.get(ce_col))
                    en_vecs.append(encode_energy_vec(ce_v))
                    stp_ids.append(stp_v)
                sb = {
                    k: torch.from_numpy(np.stack([t[k] for t in toks], axis=0)).to(device)
                    for k in (
                        "cand_counts", "cand_feats", "cand_valid", "cand_ppm", "assigned_flag",
                        "peak_mz", "peak_nl_mz", "peak_rel_inten", "peak_log_inten", "peak_mask",
                    )
                }
                sb["precursor_mz"] = torch.tensor([float(t["precursor_mz"]) for t in toks], dtype=torch.float32, device=device)
                sb["adduct_id"] = torch.tensor(add_ids, dtype=torch.long, device=device)
                sb["polarity_id"] = torch.tensor(pol_ids, dtype=torch.long, device=device)
                sb["energy_vec"] = torch.from_numpy(np.stack(en_vecs, axis=0)).to(device)
                sb["is_stepped_ce"] = torch.tensor(stp_ids, dtype=torch.long, device=device)
                enc = model.encode_spectra(sb)
                probs = torch.sigmoid(enc["fp_logits"]).mean(dim=0).cpu().numpy()
                mol_fp_probs[(str(ds), mid)] = probs
                mol_spec_enc[(str(ds), mid)] = {
                    "peak_tokens": enc["peak_tokens"].cpu(),
                    "peak_mask": enc["peak_mask"].cpu(),
                    "peak_weights": enc["peak_weights"].cpu(),
                    "global_vec": enc["global_vec"].cpu(),
                }

        # Head-1 5,286-bit & [:4096] FP Tanimoto evaluation on unseen dev04 slices
        for slice_name, ds_set in (
            ("enveda_0_4", {"enveda_natural_products"}),
            ("timsbench", {"timsbench_plant_standards"}),
            ("np_0_4", {"enveda_natural_products", "timsbench_plant_standards", "public_natural_products"}),
            ("all_dev04", set(DEV_DATASETS)),
        ):
            sub_m = mols_df[mols_df["dataset"].isin(ds_set)]
            p_list, y_list = [], []
            for _, row in sub_m.iterrows():
                key = (str(row["dataset"]), row["molecule_id"])
                smi = mid_to_smi.get(key, "")
                if key in mol_fp_probs and smi:
                    p_list.append(mol_fp_probs[key])
                    y_list.append(compute_fp_5286(smi))
            if p_list:
                P = np.stack(p_list, axis=0)
                Y = np.stack(y_list, axis=0)
                fp_metrics[slice_name] = {
                    "n_molecules": len(p_list),
                    "full_5286": tanimoto_metrics_np(P, Y),
                    "morgan4096_slice": tanimoto_metrics_np(P[:, :MORGAN_R2_BITS], Y[:, :MORGAN_R2_BITS]),
                }

        # Score candidates with Head-2 MaxSim + Global
        scores_col = np.full(len(cands_df), np.nan, dtype=np.float32)
        alpha = float(model.scorer.alpha.item())
        gamma = float(model.scorer.gamma.item())
        with torch.no_grad():
            for (ds, mid), grp in cands_df.groupby(["dataset", "molecule_id"], sort=False):
                s_enc = mol_spec_enc.get((str(ds), mid))
                if s_enc is None:
                    continue
                idxs = grp.index.to_numpy()
                smis = grp["smiles"].astype(str).tolist()
                graphs = []
                ok_pos = []
                for pos, smi in enumerate(smis):
                    g = featurize_compact_graph(smi, canonicalized=False, strip_stereo=False, fp16_x=True)
                    if g is not None:
                        graphs.append(g)
                        ok_pos.append(pos)
                if not graphs:
                    continue
                gb = move_graph_batch(collate_compact_graphs(graphs), device)
                m_enc = model.encode_molecules(gb)
                sc_out = score_candidates(
                    s_enc["peak_tokens"].to(device),
                    s_enc["peak_mask"].to(device),
                    s_enc["peak_weights"].to(device),
                    s_enc["global_vec"].to(device),
                    m_enc["atom_tokens"],
                    m_enc["atom_mask"],
                    m_enc["global_vec"],
                    alpha=alpha,
                    gamma=gamma,
                )
                mean_sc = sc_out["score"].mean(dim=0).cpu().numpy()
                scores_col[idxs[np.asarray(ok_pos, dtype=np.int64)]] = mean_sc

        cands_df["w13c1_score"] = scores_col
        # Export aligned channel parquet for judge.py cube
        ch_out = out_dir / "w13c1_channel.parquet"
        pq.write_table(
            pa.Table.from_pandas(
                cands_df[["dataset", "molecule_id", "key", "orig_row", "w13c1_score"]],
                preserve_index=False,
            ),
            ch_out,
        )

        # Standalone ranking metrics by slice
        for slice_name, ds_set in (
            ("enveda_0_4", {"enveda_natural_products"}),
            ("timsbench", {"timsbench_plant_standards"}),
            ("np_0_4", {"enveda_natural_products", "timsbench_plant_standards", "public_natural_products"}),
            ("gnps_0_4", {"gnps_timstof_stress"}),
            ("all_dev04", set(DEV_DATASETS)),
        ):
            sub_c = cands_df[cands_df["dataset"].isin(ds_set)]
            ranking_metrics[slice_name] = compute_ranking_metrics(sub_c, "w13c1_score", cut=25)

        # Orthogonality: within-molecule Spearman r vs ens4, GLACIER v2, FLARE v2, analogue
        for cname, cdf in channel_dfs.items():
            num_cols = [c for c in cdf.columns if c not in ("dataset", "molecule_id", "key", "orig_row")]
            if num_cols:
                ref_col = num_cols[0]
                cands_df[f"_ref_{cname}"] = cdf[ref_col].to_numpy()
                spearman_report[cname] = compute_within_mol_spearman(cands_df, "w13c1_score", f"_ref_{cname}")

        # Fit 5-fold OOF w >= 0 5th spectral channel delta (0% prior shrinkage) & wire judge.py cube --hook
        oof_fit_summary: dict[str, Any] | None = None
        if "_ref_ranker_ens4" in cands_df.columns and "fold" in mols_df.columns:
            fold_map = mols_df.set_index(["dataset", "molecule_id"])["fold"]
            cands_df["_fold"] = [
                fold_map.get((ds, mid), "") for ds, mid in zip(cands_df["dataset"], cands_df["molecule_id"])
            ]
            oof_res = fit_oof_nonneg_channel_weight(
                cands_df, "_ref_ranker_ens4", "w13c1_score", fold_col="_fold"
            )
            oof_fit_summary = {
                "chosen_weights_by_fold": oof_res["chosen_weights_by_fold"],
                "mean_weight": oof_res["mean_weight"],
                "min_weight_ge_0": oof_res["min_weight_ge_0"],
                "prior_shrinkage": oof_res["prior_shrinkage"],
            }
            oof_parquet = out_dir / "oof_scores.parquet"
            oof_df = cands_df[["dataset", "molecule_id", "key", "orig_row"]].copy()
            oof_df["oof_delta"] = oof_res["oof_delta"]
            pq.write_table(pa.Table.from_pandas(oof_df, preserve_index=False), oof_parquet)

            if args.run_judge:
                import os

                judge_json = out_dir / "judge_dev04.json"
                env = dict(os.environ)
                env["W13C1_OOF_PARQUET"] = str(oof_parquet)
                cmd = [
                    sys.executable,
                    "-I",
                    str(ROOT / "pipeline" / "evaluation" / "judge.py"),
                    "cube",
                    "--cube",
                    str(cube_dir),
                    "--tier",
                    "dev04",
                    "--hook",
                    "pipeline.results.track3_w13c_subformula_ranker.cube_hook:apply_w13c1_oof",
                    "--out-json",
                    str(judge_json),
                    "--no-log",
                ]
                subprocess.run(cmd, check=True, env=env)
                if judge_json.is_file():
                    judge_summary = json.loads(judge_json.read_text(encoding="utf-8"))

    report = {
        "ckpt": str(args.ckpt),
        "ckpt_meta": meta,
        "casmi_files_read": 0,
        "standalone_ranking": ranking_metrics,
        "head1_fp_tanimoto": fp_metrics,
        "within_mol_spearman": spearman_report,
        "oof_channel_fit": oof_fit_summary,
        "judge_dev04": judge_summary,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / "eval_w13c1_dev04.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _log(f"Wrote evaluation report to {out_dir / 'eval_w13c1_dev04.json'}")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = build_argparser()
    args = ap.parse_args(argv)
    evaluate_dev04(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
