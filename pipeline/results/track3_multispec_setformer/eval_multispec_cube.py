"""Evaluate trained `MultiSpecSetFormer` on `dev04_cube` (5-fold OOF `w >= 0`, `0%` shrinkage, `judge.py cube --tier dev04`).

Steps:
  1. Scores `dev04_cube` candidate rows across the 4 dev datasets (STRICT CASMI LOCK: refuses
     any CASMI dataset!) using `score_molecules_with_setformer` (or loads pre-scored parquet
     via `--scores-parquet`).
  2. Builds variance-matched ranker channel variants preserving `ranker_ens4`'s exact per-molecule
     mean & std (`0.0%` spectral-to-prior shrinkage, frozen `combiner_v2` priors, `w >= 0`):
       - `ms_replace_vm`: `w_new = 1.0` (pure MultiSpecSetFormer replacing `ranker_ens4`)
       - `ms_blend50_vm`: `w_new = 0.50`
       - `ms_blend30_vm`: `w_new = 0.30`
       - `ms_oof_vm`: 5-fold OOF selection of `w_new >= 0` on `dev04` folds `0–4` (optimizing
         `np_0_4` nolib MRR@25 on training folds, applied out-of-fold to each held-out fold).
  3. Clones read-only `/home/dean/mass-spec/build/dev04_cube/` into a writable worktree copy
     `build/track3_multispec_setformer/dev04_cube/`, registers channel `multispec`, and runs
     `judge.py cube --tier dev04 --preset wave_d_s4_t1a` on all variants.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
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

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.isomer_rank.multispec_setformer import (  # noqa: E402
    DEFAULT_RANKER_FILES,
    MultiSpecSetFormer,
    score_molecules_with_setformer,
)
from pipeline.isomer_rank.stage import read_spectra  # noqa: E402
from pipeline.paths import DEV04_CUBE, INPUTS, OUT  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def mean_within_mol_std(scores: np.ndarray, mol: np.ndarray) -> float:
    x = np.asarray(scores, dtype=np.float64)
    m = np.asarray(mol, dtype=np.int64)
    fin = np.isfinite(x)
    if not fin.any():
        return 0.0
    mf, xf = m[fin], x[fin]
    n_mol = int(mf.max()) + 1
    cnt = np.bincount(mf, minlength=n_mol).astype(np.float64)
    valid = cnt >= 2.0
    if not valid.any():
        return 0.0
    mu = np.bincount(mf, weights=xf, minlength=n_mol) / np.maximum(cnt, 1.0)
    diff = xf - mu[mf]
    var = np.bincount(mf, weights=diff * diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0)
    return float(np.mean(np.sqrt(np.maximum(var[valid], 0.0))))


def _per_mol_zscore(x: np.ndarray, m: np.ndarray, n_mol: int) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=np.float64)
    fin = np.isfinite(x)
    if not fin.any():
        return out
    mf, xf = m[fin], x[fin]
    cnt = np.bincount(mf, minlength=n_mol).astype(np.float64)
    mu = np.bincount(mf, weights=xf, minlength=n_mol) / np.maximum(cnt, 1.0)
    diff = xf - mu[mf]
    var = np.bincount(mf, weights=diff * diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0)
    sd = np.sqrt(np.maximum(var, 0.0))
    ok = (cnt >= 2.0) & (sd > 1e-12)
    out[fin] = np.where(ok[mf], diff / np.where(ok[mf], sd[mf], 1.0), 0.0)
    return out


def variance_matched_blend(
    ref_scores: np.ndarray,
    new_scores: np.ndarray,
    mol: np.ndarray,
    *,
    w_new: float,
) -> np.ndarray:
    """Non-negative (`w_new >= 0`) per-molecule z-score blend rescaled to exact `(mean, std)` of `ref`."""
    w = float(w_new)
    if w < 0.0 or w > 1.0:
        raise ValueError(f"w_new must be in [0.0, 1.0] (non-negative evidence gate), got {w}")
    ref = np.asarray(ref_scores, dtype=np.float64)
    new = np.asarray(new_scores, dtype=np.float64)
    m = np.asarray(mol, dtype=np.int64)
    if len(ref) == 0 or w == 0.0:
        return ref.copy()
    n_mol = int(m.max()) + 1

    z_ref = _per_mol_zscore(ref, m, n_mol)
    z_new = _per_mol_zscore(new, m, n_mol)
    both = np.isfinite(z_ref) & np.isfinite(z_new)
    raw = np.where(both, (1.0 - w) * z_ref + w * z_new, np.where(np.isfinite(z_ref), z_ref, z_new))

    fin = np.isfinite(raw) & np.isfinite(ref)
    if not fin.any():
        return ref.copy()
    mf = m[fin]
    cnt = np.bincount(mf, minlength=n_mol).astype(np.float64)
    valid = cnt >= 2.0

    rf = ref[fin]
    r_mean = np.bincount(mf, weights=rf, minlength=n_mol) / np.maximum(cnt, 1.0)
    r_diff = rf - r_mean[mf]
    r_std = np.sqrt(np.maximum(np.bincount(mf, weights=r_diff * r_diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0), 0.0))

    xf = raw[fin]
    x_mean = np.bincount(mf, weights=xf, minlength=n_mol) / np.maximum(cnt, 1.0)
    x_diff = xf - x_mean[mf]
    x_std = np.sqrt(np.maximum(np.bincount(mf, weights=x_diff * x_diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0), 0.0))

    ok = valid & (r_std > 1e-12) & (x_std > 1e-12)
    scale = np.where(ok, r_std / np.where(ok, x_std, 1.0), 1.0)
    matched = np.where(ok[mf], r_mean[mf] + x_diff * scale[mf], rf)
    out = ref.copy()
    out[fin] = matched
    return out


def compute_5fold_oof_blend(
    ref_scores: np.ndarray,
    new_scores: np.ndarray,
    base: pd.DataFrame,
    mols_df: pd.DataFrame,
    *,
    w_grid: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0),
) -> tuple[np.ndarray, dict[str, Any]]:
    """5-fold OOF selection of non-negative `w_new >= 0` on dev04 NP folds `0–4` (0% shrinkage)."""
    if any(w < 0.0 for w in w_grid):
        raise ValueError("All OOF weights must be >= 0")

    m_key = (base["dataset"].astype(str) + "::" + base["molecule_id"].astype(str)).to_numpy()
    uniq_m, mol_idx = np.unique(m_key, return_inverse=True)

    # Map each molecule to its fold and whether it's in NP dev04
    fold_map = dict(
        zip(
            (mols_df["dataset"].astype(str) + "::" + mols_df["molecule_id"].astype(str)),
            mols_df["fold"].astype(str),
        )
    )
    np_map = dict(
        zip(
            (mols_df["dataset"].astype(str) + "::" + mols_df["molecule_id"].astype(str)),
            mols_df["dataset"].astype(str).isin(DC.NP_DATASETS),
        )
    )
    row_fold = np.array([fold_map.get(k, "") for k in m_key], dtype=object)
    row_is_np = np.array([bool(np_map.get(k, False)) for k in m_key], dtype=bool)
    is_ans = base["is_answer"].to_numpy(dtype=bool)
    prior = base["prior"].to_numpy(dtype=np.float64)

    # Precompute candidates per w
    blends = {w: variance_matched_blend(ref_scores, new_scores, mol_idx, w_new=w) for w in w_grid}

    # Fast proxy MRR@25 using (prior + 4.65 * blend) on NP training folds to pick OOF w >= 0
    def _mrr25_subset(scores_arr: np.ndarray, row_mask: np.ndarray) -> float:
        sub_m = mol_idx[row_mask]
        sub_s = scores_arr[row_mask]
        sub_a = is_ans[row_mask]
        order = np.lexsort((-sub_s, sub_m))
        sm = sub_m[order]
        sa = sub_a[order]
        splits = np.flatnonzero(np.diff(sm)) + 1
        starts = np.r_[0, splits]
        ends = np.r_[splits, len(sm)]
        rr_sum = 0.0
        n_m = 0
        for st, en in zip(starts, ends):
            hits = np.flatnonzero(sa[st:en])
            if len(hits) > 0:
                rk = int(hits[0]) + 1
                if rk <= 25:
                    rr_sum += 1.0 / rk
            n_m += 1
        return rr_sum / max(n_m, 1)

    oof_out = ref_scores.copy()
    fold_choices: dict[str, float] = {}
    folds = ("0", "1", "2", "3", "4")
    for f in folds:
        tr_mask = row_is_np & (row_fold != f) & np.isin(row_fold, list(folds))
        te_mask = row_fold == f
        best_w = 0.0
        best_mrr = -1.0
        for w in w_grid:
            comb = prior + 4.654318 * (blends[w] / 0.066721)
            mrr = _mrr25_subset(comb, tr_mask)
            if mrr > best_mrr:
                best_mrr = mrr
                best_w = w
        fold_choices[f] = best_w
        oof_out[te_mask] = blends[best_w][te_mask]

    return oof_out, {"fold_weights": fold_choices, "mean_oof_w": round(float(np.mean(list(fold_choices.values()))), 4)}


def score_setformer_on_cube(
    ckpt_path: Path,
    ranker_dir: Path,
    base: pd.DataFrame,
    *,
    device: str = "auto",
    threads: int = 8,
    processes: int = 4,
) -> np.ndarray:
    """Score `dev04_cube` rows using `score_molecules_with_setformer` (STRICT CASMI LOCK!)."""
    datasets = base["dataset"].astype(str).unique().tolist()
    DC.assert_no_casmi(datasets)

    _, rec = MultiSpecSetFormer.load_checkpoint(ckpt_path, device="cpu")
    ranker_files = rec.get("ranker_files") or list(DEFAULT_RANKER_FILES)
    ranker_paths = [ranker_dir / fn for fn in ranker_files]

    out = np.full(len(base), np.nan, dtype=np.float64)
    ds_col = base["dataset"].astype(str).to_numpy()

    for ds in DC.DEV_DATASETS:
        idx = np.flatnonzero(ds_col == ds)
        if len(idx) == 0:
            continue
        sub = base.iloc[idx]
        spec_path = DC._spectra_parquet_for(ds)
        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mol_map = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mol_map).to_numpy(dtype=np.int64)

        uniq_keys, ki_arr = np.unique(sub["key"].astype(str).to_numpy(), return_inverse=True)
        key_to_smi = dict(zip(sub["key"].astype(str), sub["smiles"].astype(str)))
        uniq_smis = [key_to_smi[k] for k in uniq_keys]

        spec_tbl = read_spectra(spec_path, mols, ranker_columns=True)
        log(f"  Scoring {ds}: {len(mols):,} mols, {len(idx):,} rows ({len(uniq_keys):,} unique keys)...")
        res = score_molecules_with_setformer(
            ckpt_path,
            ranker_paths,
            mol_arr,
            ki_arr,
            lambda codes: [uniq_smis[int(c)] for c in codes],
            spec_tbl,
            len(mols),
            device=device,
            threads=threads,
            processes=processes,
            log=log,
        )
        out[idx] = res["scores"]
    return out


def clone_cube_writable(src_cube: Path, dst_cube: Path) -> Path:
    if dst_cube.exists():
        shutil.rmtree(dst_cube)
    shutil.copytree(src_cube, dst_cube)
    for p in [dst_cube] + list(dst_cube.rglob("*")):
        try:
            mode = p.stat().st_mode
            p.chmod(mode | 0o200 | (0o100 if p.is_dir() else 0))
        except OSError:
            pass
    return dst_cube


def check_track3_gate(judge_res: dict[str, Any]) -> dict[str, Any]:
    verdict = str(judge_res.get("verdict", ""))
    rep = judge_res.get("report", {})
    noref = rep.get("noref") if isinstance(rep, dict) and "noref" in rep else rep
    if not isinstance(noref, dict):
        raise ValueError("judge_res['report'] must contain a dict of slice readings")

    def _ext(name: str) -> tuple[float, float, float]:
        s = noref[name]
        return float(s["diff"]), float(s["ci95"][0]), float(s["ci95"][1])

    cho_d, cho_lo, cho_hi = _ext("np_cho")
    chno_d, chno_lo, chno_hi = _ext("np_chno")
    env_d, env_lo, env_hi = _ext("enveda_0_4")
    tims_d, tims_lo, tims_hi = _ext("timsbench")
    both_d, both_lo, both_hi = _ext("np_both_polarities") if "np_both_polarities" in noref else (0.0, 0.0, 0.0)

    checks = {
        "judge_keep": verdict == "KEEP",
        "np_cho_ge_0020_ci_pos": (cho_d >= 0.020) and (cho_lo > 0.0),
        "np_chno_ge_neg0005": chno_d >= -0.005,
        "enveda_no_fall": env_d >= 0.0,
        "timsbench_no_fall": tims_d >= 0.0,
    }
    return {
        "passed": all(checks.values()),
        "verdict": verdict,
        "checks": checks,
        "slices": {
            "np_cho": {"diff": cho_d, "ci95": [cho_lo, cho_hi]},
            "np_both_polarities": {"diff": both_d, "ci95": [both_lo, both_hi]},
            "np_chno": {"diff": chno_d, "ci95": [chno_lo, chno_hi]},
            "enveda_0_4": {"diff": env_d, "ci95": [env_lo, env_hi]},
            "timsbench": {"diff": tims_d, "ci95": [tims_lo, tims_hi]},
        },
    }


def compute_standalone_diagnostics(
    ms_raw: np.ndarray,
    base: pd.DataFrame,
    mols_df: pd.DataFrame,
    ens4: pd.DataFrame,
    fl12: pd.DataFrame,
    g2: pd.DataFrame,
) -> dict[str, Any]:
    """Compute pure-spectral standalone MRR@25 and within-molecule Spearman correlations on dev04."""
    from scipy.stats import spearmanr

    m_key = (base["dataset"].astype(str) + "::" + base["molecule_id"].astype(str)).to_numpy()
    uniq_m, mol_idx = np.unique(m_key, return_inverse=True)

    mols_idx = mols_df.copy()
    mols_idx["mkey"] = mols_idx["dataset"].astype(str) + "::" + mols_idx["molecule_id"].astype(str)
    mols_idx = mols_idx.set_index("mkey")
    el_cls = DC.molecule_element_classes(mols_df)
    mols_idx["element_class_resolved"] = el_cls

    is_ans = base["is_answer"].to_numpy(dtype=bool)
    in_sl = base["in_shortlist"].to_numpy(dtype=bool)
    ens4_col = ens4["cos_ens4_zscore_mean"].to_numpy(dtype=np.float64)
    fl2_col = fl12["flare_v2_score_fe"].to_numpy(dtype=np.float64)
    g2_col = g2["g2_hybrid"].to_numpy(dtype=np.float64)

    # Pre-group candidate row indices per molecule
    order = np.argsort(mol_idx, kind="stable")
    sm = mol_idx[order]
    splits = np.flatnonzero(np.diff(sm)) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, len(sm)]

    slices_meta: dict[str, list[int]] = {
        "np_0_4": [],
        "np_cho": [],
        "np_chno": [],
        "enveda_0_4": [],
        "timsbench": [],
        "np_both_polarities": [],
        "np_single_spec": [],
        "gnps_0_4": [],
    }
    rr_ms: list[float] = []
    rr_ens4: list[float] = []
    rr_fl2: list[float] = []
    rr_g2: list[float] = []
    sp_ens4: list[float] = []
    sp_fl2: list[float] = []
    sp_g2: list[float] = []

    def _rr(scores_vec: np.ndarray, ans_vec: np.ndarray) -> float:
        if not ans_vec.any():
            return 0.0
        s = np.where(np.isfinite(scores_vec), scores_vec, -1e18)
        ord_i = np.argsort(-s, kind="mergesort")
        hits = np.flatnonzero(ans_vec[ord_i])
        if len(hits) == 0:
            return 0.0
        rk = int(hits[0]) + 1
        return (1.0 / rk) if rk <= 25 else 0.0

    for m_i, (st, en) in enumerate(zip(starts, ends)):
        mk = str(uniq_m[sm[st]])
        if mk not in mols_idx.index:
            continue
        mrow = mols_idx.loc[mk]
        if not bool(mrow["is_dev04"]):
            continue
        rows = order[st:en]
        ans = is_ans[rows]
        idx_pos = len(rr_ms)
        rr_ms.append(_rr(ms_raw[rows], ans))
        rr_ens4.append(_rr(ens4_col[rows], ans))
        rr_fl2.append(_rr(fl2_col[rows], ans))
        rr_g2.append(_rr(g2_col[rows], ans))

        ds = str(mrow["dataset"])
        is_np = ds in DC.NP_DATASETS
        if is_np:
            slices_meta["np_0_4"].append(idx_pos)
            if str(mrow["element_class_resolved"]) == "CHO":
                slices_meta["np_cho"].append(idx_pos)
            elif str(mrow["element_class_resolved"]) == "CHNO":
                slices_meta["np_chno"].append(idx_pos)
            if ds == "enveda_natural_products":
                slices_meta["enveda_0_4"].append(idx_pos)
            elif ds == "timsbench_plant_standards":
                slices_meta["timsbench"].append(idx_pos)
            if str(mrow["polarity"]) == "both":
                slices_meta["np_both_polarities"].append(idx_pos)
            if int(mrow["n_spectra"]) == 1:
                slices_meta["np_single_spec"].append(idx_pos)

            # Within-molecule Spearman correlations on shortlisted finite rows for NP dev04
            sl_rows = rows[in_sl[rows]]
            if len(sl_rows) >= 5:
                a = ms_raw[sl_rows]
                for target_arr, acc in ((ens4_col[sl_rows], sp_ens4), (fl2_col[sl_rows], sp_fl2), (g2_col[sl_rows], sp_g2)):
                    ok = np.isfinite(a) & np.isfinite(target_arr)
                    if ok.sum() >= 5 and np.std(a[ok]) > 1e-12 and np.std(target_arr[ok]) > 1e-12:
                        r = spearmanr(a[ok], target_arr[ok]).statistic
                        if np.isfinite(r):
                            acc.append(float(r))
        elif ds == "gnps_timstof_stress":
            slices_meta["gnps_0_4"].append(idx_pos)

    rr_ms_a = np.asarray(rr_ms, dtype=np.float64)
    rr_ens4_a = np.asarray(rr_ens4, dtype=np.float64)
    rr_fl2_a = np.asarray(rr_fl2, dtype=np.float64)
    rr_g2_a = np.asarray(rr_g2, dtype=np.float64)

    standalone: dict[str, Any] = {}
    for sname, idxs in slices_meta.items():
        if not idxs:
            continue
        ia = np.asarray(idxs, dtype=np.int64)
        standalone[sname] = {
            "n": int(len(ia)),
            "multispec_mrr25": round(float(rr_ms_a[ia].mean()), 5),
            "ens4_mrr25": round(float(rr_ens4_a[ia].mean()), 5),
            "diff_vs_ens4": round(float(rr_ms_a[ia].mean() - rr_ens4_a[ia].mean()), 5),
            "flare_v2_mrr25": round(float(rr_fl2_a[ia].mean()), 5),
            "glacier_v2_mrr25": round(float(rr_g2_a[ia].mean()), 5),
        }

    return {
        "standalone_mrr25": standalone,
        "within_mol_spearman_np04": {
            "vs_ens4": round(float(np.mean(sp_ens4)), 4) if sp_ens4 else None,
            "vs_flare_v2": round(float(np.mean(sp_fl2)), 4) if sp_fl2 else None,
            "vs_glacier_v2": round(float(np.mean(sp_g2)), 4) if sp_g2 else None,
            "n_mols_ens4": len(sp_ens4),
            "n_mols_flare_v2": len(sp_fl2),
            "n_mols_glacier_v2": len(sp_g2),
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate MultiSpecSetFormer on dev04_cube with judge.py cube.")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--ranker-dir", type=Path, default=INPUTS / "isomer_rank" / "ranker")
    ap.add_argument("--scores-parquet", type=Path, default=None, help="Optional precomputed dev04 scores parquet")
    ap.add_argument("--save-scores", type=Path, default=None, help="Save raw dev04 scores parquet to this path")
    ap.add_argument("--work-cube", type=Path, default=OUT / "track3_multispec_setformer" / "dev04_cube")
    ap.add_argument("--out-json", type=Path, default=ROOT / "pipeline" / "results" / "track3_multispec_setformer" / "judge_cube_dev04.json")
    ap.add_argument("--diagnostics-json", type=Path, default=ROOT / "pipeline" / "results" / "track3_multispec_setformer" / "diagnostics.json")
    ap.add_argument("--preset", type=str, default="wave_d_s4_t1a")
    ap.add_argument("--no-log", action="store_true", help="Pass --no-log to judge.py (e.g. for smoke tests)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--processes", type=int, default=4)
    args = ap.parse_args(argv)

    base = pq.read_table(DEV04_CUBE / "base_candidates.parquet").to_pandas()
    mols_df = pq.read_table(DEV04_CUBE / "molecules.parquet").to_pandas()
    ens4 = pq.read_table(DEV04_CUBE / "channels" / "ranker_ens4.parquet").to_pandas()
    fl12 = pq.read_table(DEV04_CUBE / "channels" / "flare_v1_v2.parquet").to_pandas()
    g2 = pq.read_table(DEV04_CUBE / "channels" / "glacier_v2.parquet").to_pandas()

    if args.scores_parquet is not None and args.scores_parquet.is_file():
        log(f"Loading precomputed dev04 scores from {args.scores_parquet}...")
        sc_df = pq.read_table(args.scores_parquet).to_pandas()
        if len(sc_df) != len(base):
            raise ValueError(f"scores_parquet length {len(sc_df)} != base_candidates {len(base)}")
        ms_raw = sc_df["multispec_raw"].to_numpy(dtype=np.float64)
    else:
        log(f"Scoring {args.ckpt} on dev04_cube...")
        ms_raw = score_setformer_on_cube(
            args.ckpt,
            args.ranker_dir,
            base,
            device=args.device,
            threads=args.threads,
            processes=args.processes,
        )
        if args.save_scores is not None:
            args.save_scores.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(
                pa.Table.from_pandas(pd.DataFrame({"multispec_raw": ms_raw}), preserve_index=False),
                args.save_scores,
                compression="zstd",
            )
            log(f"Saved raw dev04 scores -> {args.save_scores}")

    diag = compute_standalone_diagnostics(ms_raw, base, mols_df, ens4, fl12, g2)
    args.diagnostics_json.parent.mkdir(parents=True, exist_ok=True)
    args.diagnostics_json.write_text(json.dumps(diag, indent=2) + "\n", encoding="utf-8")
    log(f"Standalone diagnostics: {json.dumps(diag)}")

    mols_all = (base["dataset"].astype(str) + "::" + base["molecule_id"].astype(str)).to_numpy()
    _, mol_idx = np.unique(mols_all, return_inverse=True)

    ref = ens4["cos_ens4_zscore_mean"].to_numpy(dtype=np.float64)
    ms_replace = variance_matched_blend(ref, ms_raw, mol_idx, w_new=1.0)
    ms_blend50 = variance_matched_blend(ref, ms_raw, mol_idx, w_new=0.50)
    ms_blend30 = variance_matched_blend(ref, ms_raw, mol_idx, w_new=0.30)
    ms_blend15 = variance_matched_blend(ref, ms_raw, mol_idx, w_new=0.15)
    ms_oof, oof_info = compute_5fold_oof_blend(ref, ms_raw, base, mols_df)

    std_stats = {
        "ranker_ens4_within_mol_std": round(mean_within_mol_std(ref, mol_idx), 6),
        "multispec_raw_within_mol_std": round(mean_within_mol_std(ms_raw, mol_idx), 6),
        "ms_replace_vm_within_mol_std": round(mean_within_mol_std(ms_replace, mol_idx), 6),
        "ms_blend50_vm_within_mol_std": round(mean_within_mol_std(ms_blend50, mol_idx), 6),
        "ms_blend30_vm_within_mol_std": round(mean_within_mol_std(ms_blend30, mol_idx), 6),
        "ms_blend15_vm_within_mol_std": round(mean_within_mol_std(ms_blend15, mol_idx), 6),
        "ms_oof_vm_within_mol_std": round(mean_within_mol_std(ms_oof, mol_idx), 6),
    }
    log(f"Score std parity (0% shrinkage check): {json.dumps(std_stats)} | OOF={oof_info}")

    work_cube = clone_cube_writable(DEV04_CUBE, args.work_cube)
    chan_path = work_cube.parent / "multispec_channel.parquet"
    chan_df = pd.DataFrame(
        {
            "dataset": base["dataset"],
            "molecule_id": base["molecule_id"],
            "key": base["key"],
            "orig_row": base["orig_row"],
            "multispec_raw": ms_raw,
            "ms_replace_vm": ms_replace,
            "ms_blend50_vm": ms_blend50,
            "ms_blend30_vm": ms_blend30,
            "ms_blend15_vm": ms_blend15,
            "ms_oof_vm": ms_oof,
        }
    )
    pq.write_table(pa.Table.from_pandas(chan_df, preserve_index=False), chan_path, compression="zstd")

    py = sys.executable
    subprocess.run(
        [
            py,
            "-I",
            str(ROOT / "pipeline" / "evaluation" / "dev04_cube.py"),
            "register-channel",
            "--cube",
            str(work_cube),
            "--name",
            "multispec",
            "--parquet",
            str(chan_path),
        ],
        check=True,
    )

    variants = {
        "oof_vm": 'ranker_cols=[["multispec","ms_oof_vm"]]',
        "blend15_vm": 'ranker_cols=[["multispec","ms_blend15_vm"]]',
        "blend30_vm": 'ranker_cols=[["multispec","ms_blend30_vm"]]',
        "blend50_vm": 'ranker_cols=[["multispec","ms_blend50_vm"]]',
        "replace_vm": 'ranker_cols=[["multispec","ms_replace_vm"]]',
    }
    results: dict[str, Any] = {
        "checkpoint": str(args.ckpt),
        "preset": args.preset,
        "std_stats": std_stats,
        "oof_info": oof_info,
        "variants": {},
    }
    for vname, ov in variants.items():
        v_out = work_cube.parent / f"judge_{vname}.json"
        cmd = [
            py,
            "-I",
            str(ROOT / "pipeline" / "evaluation" / "judge.py"),
            "cube",
            "--cube",
            str(work_cube),
            "--tier",
            "dev04",
            "--preset",
            args.preset,
            "--override",
            ov,
            "--branch",
            "exp-w3-multispec-setformer",
            "--track",
            "track3",
            "--out-json",
            str(v_out),
        ]
        if args.no_log:
            cmd.append("--no-log")
        log(f"Running judge.py cube ({vname})...")
        subprocess.run(cmd, check=True)
        jres = json.loads(v_out.read_text(encoding="utf-8"))
        gate = check_track3_gate(jres)
        results["variants"][vname] = {"judge": jres, "track3_gate": gate}
        log(f"  [{vname}] verdict={gate['verdict']} gate_passed={gate['passed']} slices={gate['slices']}")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    log(f"Wrote combined cube judge report -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
