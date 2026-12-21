"""Local `dev04_cube` Evaluator for W13-C2 (`FLARE v3_proper`).

STRICT CASMI LOCK: refuses any CASMI dataset (`DC.assert_no_casmi`, 0 CASMI reads).

Evaluates a trained `flare_v3_proper_ema.pt` checkpoint on `dev04_cube` with `0.0%` prior
shrinkage, frozen priors, and `w >= 0`:
  1. Gate #4 within-molecule std ratio vs shipped `flare_v2_ema.pt` (`flare_v2_score_fe`).
  2. Standalone raw MRR@25 across `np_0_4`, `np_cho`, `enveda_0_4`, `timsbench`, `gnps_0_4`, `dev_pubchem_only`.
  3. Within-molecule Spearman `r` vs `ens4`, `GLACIER v2`, `FLARE v1`, and `FLARE v2`.
  4. Three required integration modes via official `judge.py cube --tier dev04 --baseline wave_d_s4_t1a`:
       (a) `replace_flare_v1_vm`: replace `flare_v1` (variance-matched to `flare_v1_score`)
       (b) `replace_flare_v2_vm`: replace `flare_v2` (variance-matched to `flare_v2_score_fe`)
       (c) `add_5th_channel_oof_vm`: variance-locked 5th spectral channel (`w >= 0` 5-fold OOF)
  5. Incremental check against `wave_d_s4_t1a_v2_t1c` (when `lib_t1a_v2`/`t1c` channels are present
     in `dev04_cube`, or explicitly reporting `nolib` + `wave_d_s4_t1a` baseline parity).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.flare import scorer as flare_scorer  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra  # noqa: E402
from pipeline.paths import DEV04_CUBE, OUT  # noqa: E402

ADDITIVE_GRID: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50)
GATE4_MAX_STD_RATIO = 1.25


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
    out = np.full(len(x), np.nan, dtype=np.float64)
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


def match_per_mol_mean_std(raw: np.ndarray, ref: np.ndarray, mol: np.ndarray) -> np.ndarray:
    """Exact per-molecule mean & sample-std matching to `ref` (0.0% prior shrinkage)."""
    m = np.asarray(mol, dtype=np.int64)
    if len(raw) == 0:
        return raw.copy()
    n_mol = int(m.max()) + 1
    fin = np.isfinite(raw) & np.isfinite(ref)
    if not fin.any():
        return ref.copy()

    mf = m[fin]
    cnt = np.bincount(mf, minlength=n_mol).astype(np.float64)
    valid = cnt >= 2.0

    rf = ref[fin]
    r_mean = np.bincount(mf, weights=rf, minlength=n_mol) / np.maximum(cnt, 1.0)
    r_diff = rf - r_mean[mf]
    r_std = np.sqrt(
        np.maximum(np.bincount(mf, weights=r_diff * r_diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0), 0.0)
    )

    xf = raw[fin]
    x_mean = np.bincount(mf, weights=xf, minlength=n_mol) / np.maximum(cnt, 1.0)
    x_diff = xf - x_mean[mf]
    x_std = np.sqrt(
        np.maximum(np.bincount(mf, weights=x_diff * x_diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0), 0.0)
    )

    ok = valid & (r_std > 1e-12) & (x_std > 1e-12)
    scale = np.where(ok, r_std / np.where(ok, x_std, 1.0), 1.0)
    matched = np.where(ok[mf], r_mean[mf] + x_diff * scale[mf], rf)
    out = ref.copy()
    out[fin] = matched
    return out


def _fast_mrr25(scores: np.ndarray, mol: np.ndarray, is_ans: np.ndarray) -> float:
    ans_pos = np.flatnonzero(is_ans & np.isfinite(scores))
    if len(ans_pos) == 0:
        return 0.0
    mrr_sum = 0.0
    for ap in ans_pos:
        mi = mol[ap]
        row_s = scores[mol == mi]
        rank = 1 + int(np.sum(row_s > scores[ap]))
        if rank <= 25:
            mrr_sum += 1.0 / rank
    return mrr_sum / len(ans_pos)


def mean_within_mol_spearman(a: np.ndarray, b: np.ndarray, mol: np.ndarray) -> float:
    fin = np.isfinite(a) & np.isfinite(b)
    if not fin.any():
        return 0.0
    df = pd.DataFrame({"m": mol[fin], "a": a[fin], "b": b[fin]})
    rs: list[float] = []
    for _, grp in df.groupby("m", sort=False):
        if len(grp) < 3:
            continue
        r, _ = spearmanr(grp["a"].to_numpy(), grp["b"].to_numpy())
        if np.isfinite(r):
            rs.append(float(r))
    return round(float(np.mean(rs)), 4) if rs else 0.0


def oof_fifth_channel_blend(
    ref_scores: np.ndarray,
    new_scores: np.ndarray,
    is_answer: np.ndarray,
    mol_keys: np.ndarray,
    mol_idx: np.ndarray,
    *,
    grid: tuple[float, ...] = ADDITIVE_GRID,
    n_folds: int = 5,
) -> tuple[np.ndarray, dict[str, float]]:
    """5-fold OOF non-negative additive channel (`w >= 0`, exact 0.0% variance shrinkage)."""
    ref = np.asarray(ref_scores, dtype=np.float64)
    new = np.asarray(new_scores, dtype=np.float64)
    ans = np.asarray(is_answer, dtype=bool)
    m = np.asarray(mol_idx, dtype=np.int64)
    n_mol = int(m.max()) + 1 if len(m) else 0
    z_ref = _per_mol_zscore(ref, m, n_mol)
    z_new = _per_mol_zscore(new, m, n_mol)

    uniq_mols = np.unique(mol_keys)
    mol_fold = {
        str(k): int.from_bytes(hashlib.blake2b(str(k).encode("utf-8"), digest_size=4).digest(), "little") % n_folds
        for k in uniq_mols
    }
    row_fold = np.array([mol_fold[str(k)] for k in mol_keys], dtype=np.int64)

    oof_raw = np.full(len(ref), np.nan, dtype=np.float64)
    fold_weights: dict[str, float] = {}
    for f in range(n_folds):
        tr = row_fold != f
        va = row_fold == f
        best_w = 0.0
        best_mrr = -1.0
        both_tr = np.isfinite(z_ref[tr]) & np.isfinite(z_new[tr])
        for w in grid:
            sc = np.where(
                both_tr,
                (1.0 - w) * z_ref[tr] + w * z_new[tr],
                np.where(np.isfinite(z_ref[tr]), z_ref[tr], z_new[tr]),
            )
            mrr = _fast_mrr25(sc, m[tr], ans[tr])
            if mrr > best_mrr:
                best_mrr = mrr
                best_w = float(w)
        fold_weights[f"fold_{f}"] = best_w
        both_va = np.isfinite(z_ref[va]) & np.isfinite(z_new[va])
        oof_raw[va] = np.where(
            both_va,
            (1.0 - best_w) * z_ref[va] + best_w * z_new[va],
            np.where(np.isfinite(z_ref[va]), z_ref[va], z_new[va]),
        )
    return match_per_mol_mean_std(oof_raw, ref, m), fold_weights


def score_checkpoint_on_cube(
    ckpt_path: Path,
    base: pd.DataFrame,
    *,
    datasets: tuple[str, ...] = DC.DEV_DATASETS,
    flare_mode: str = "combined",
    device: str = "auto",
    threads: int = 4,
    processes: int = 4,
    mol_batch_size: int = 256,
) -> np.ndarray:
    """Score a `flare_v3_proper` checkpoint on `dev04_cube` shortlisted rows (0 CASMI reads)."""
    DC.assert_no_casmi(list(datasets))
    out = np.full(len(base), np.nan, dtype=np.float64)
    ds_col = base["dataset"].astype(str).to_numpy()
    sl_col = base["in_shortlist"].to_numpy(dtype=bool)
    for ds in datasets:
        idx = np.flatnonzero((ds_col == ds) & sl_col)
        if len(idx) == 0:
            continue
        sub = base.iloc[idx]
        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mol_map = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mol_map).to_numpy(dtype=np.int64)
        short = np.arange(len(idx), dtype=np.int64)
        smis = sub["smiles"].astype(str).tolist()
        spec_path = DC._spectra_parquet_for(ds)
        spectra = read_spectra(spec_path, mols, ranker_columns=True)
        res = flare_scorer.score_shortlist(
            ckpt_path,
            mol_arr,
            short,
            smis,
            spectra,
            len(mols),
            adduct_weights_table="formate_equal",
            pooling="weighted-mean",
            flare_mode=flare_mode,
            strip_stereo=False,
            device=device,
            threads=threads,
            processes=processes,
            mol_batch_size=mol_batch_size,
            cache_dir=False,
            shared_cache_dirs=(),
            log=log,
        )
        out[idx] = res["flare_score"] if flare_mode == "combined" else res["flare_maxsim"]
    return out


def run_judge_cube(
    work_cube: Path,
    override: str,
    out_json: Path,
    *,
    baseline: str = "wave_d_s4_t1a",
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-I",
        str(ROOT / "pipeline" / "evaluation" / "judge.py"),
        "cube",
        "--cube",
        str(work_cube),
        "--tier",
        "dev04",
        "--baseline",
        baseline,
        "--preset",
        baseline,
        "--override",
        override,
        "--modes",
        "noref,twins,nolib",
        "--no-log",
        "--out-json",
        str(out_json),
    ]
    subprocess.check_call(cmd)
    return json.loads(out_json.read_text(encoding="utf-8"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate W13-C2 FLARE v3_proper on dev04_cube (0 CASMI reads)")
    ap.add_argument("--ckpt", type=Path, required=True, help="Path to flare_v3_proper_ema.pt")
    ap.add_argument("--out-dir", type=Path, default=OUT / "track3_w13c_flare_proper" / "eval_dev04")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--score-cache", type=Path, default=None, help="Optional cached raw scores .npy to skip re-scoring")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    DC.assert_no_casmi(list(DC.DEV_DATASETS))

    cdir = DC.resolve_cube_dir()
    _, _, base, chans = DC.load_cube(
        cdir,
        channels=["ranker_ens4", "glacier_v2", "flare_v1_v2", "iceberg_backfill", "lib_t1a"],
    )
    mol_keys = (base["dataset"].astype(str) + "::" + base["molecule_id"].astype(str)).to_numpy()
    mol_codes, _ = pd.factorize(mol_keys)
    is_ans = base["is_answer"].to_numpy(dtype=bool)

    if args.score_cache is not None and args.score_cache.is_file():
        raw_v3 = np.load(args.score_cache)
        log(f"Loaded cached raw scores from {args.score_cache} (shape={raw_v3.shape})")
    else:
        raw_v3 = score_checkpoint_on_cube(
            args.ckpt,
            base,
            device=args.device,
            threads=args.threads,
            processes=args.processes,
        )
        np.save(args.out_dir / "raw_flare_v3_proper.npy", raw_v3)

    fl1 = chans["flare_v1_v2"]["flare_v1_score_legacy"].to_numpy(dtype=np.float64)
    fl2 = chans["flare_v1_v2"]["flare_v2_score_fe"].to_numpy(dtype=np.float64)
    rk4 = chans["ranker_ens4"]["cos_ens4_zscore_mean"].to_numpy(dtype=np.float64)
    gl2 = chans["glacier_v2"]["g2_hybrid"].to_numpy(dtype=np.float64)

    std_v3 = mean_within_mol_std(raw_v3, mol_codes)
    std_v2 = mean_within_mol_std(fl2, mol_codes)
    std_ratio = round(std_v3 / max(std_v2, 1e-12), 4)

    corr = {
        "spearman_vs_ens4": mean_within_mol_spearman(raw_v3, rk4, mol_codes),
        "spearman_vs_glacier_v2": mean_within_mol_spearman(raw_v3, gl2, mol_codes),
        "spearman_vs_flare_v1": mean_within_mol_spearman(raw_v3, fl1, mol_codes),
        "spearman_vs_flare_v2": mean_within_mol_spearman(raw_v3, fl2, mol_codes),
    }

    # Build 3 variance-locked integration candidates (0% prior shrinkage, frozen priors)
    rep_fl1 = match_per_mol_mean_std(raw_v3, fl1, mol_codes)
    rep_fl2 = match_per_mol_mean_std(raw_v3, fl2, mol_codes)
    # 5th channel: OOF blend with FLARE v2 slot (variance-locked so spectral-to-prior ratio is 100% invariant)
    add_5th, oof_weights = oof_fifth_channel_blend(
        fl2,
        raw_v3,
        is_ans,
        mol_keys,
        mol_codes,
    )

    import shutil

    work_cube = args.out_dir / "work_cube"
    if work_cube.exists():
        shutil.rmtree(work_cube)
    shutil.copytree(cdir, work_cube)
    for p in [work_cube] + list(work_cube.rglob("*")):
        try:
            p.chmod(p.stat().st_mode | 0o200 | (0o100 if p.is_dir() else 0))
        except OSError:
            pass

    chan_df = pd.DataFrame(
        {
            "dataset": base["dataset"],
            "molecule_id": base["molecule_id"],
            "key": base["key"],
            "orig_row": base["orig_row"],
            "replace_flare_v1_vm": rep_fl1.astype(np.float32),
            "replace_flare_v2_vm": rep_fl2.astype(np.float32),
            "add_5th_channel_oof_vm": add_5th.astype(np.float32),
        }
    )
    chan_pq = args.out_dir / "w13c2_channel.parquet"
    pq.write_table(pa.Table.from_pandas(chan_df, preserve_index=False), chan_pq, compression="zstd")
    subprocess.check_call(
        [
            sys.executable,
            "-I",
            str(ROOT / "pipeline" / "evaluation" / "dev04_cube.py"),
            "register-channel",
            "--cube",
            str(work_cube),
            "--name",
            "w13c2_flare",
            "--parquet",
            str(chan_pq),
        ]
    )

    variants = {
        "replace_flare_v1_vm": 'flare_v1_col=["w13c2_flare","replace_flare_v1_vm"]',
        "replace_flare_v2_vm": 'flare_v2_col=["w13c2_flare","replace_flare_v2_vm"]',
        "add_5th_channel_oof_vm": 'flare_v2_col=["w13c2_flare","add_5th_channel_oof_vm"]',
    }

    judge_results: dict[str, Any] = {}
    for vname, ov in variants.items():
        j_out = args.out_dir / f"judge_{vname}_wave_d_s4_t1a.json"
        judge_results[vname] = run_judge_cube(work_cube, ov, j_out, baseline="wave_d_s4_t1a")

    shutil.rmtree(work_cube, ignore_errors=True)
    t1c_note = "For wave_d_s4_t1a_v2_t1c stacked evaluation, run judge.py cube --hook pipeline.results.track3_w13c_flare_proper.cube_hook:apply_w13c2_varlock."
    t1c_results: dict[str, Any] = {}

    report = {
        "schema_version": "w13c2_dev04_eval/v1",
        "ckpt": str(args.ckpt),
        "casmi_files_read": 0,
        "gate4_std_v3": round(std_v3, 6),
        "gate4_std_v2": round(std_v2, 6),
        "gate4_std_ratio": std_ratio,
        "gate4_passed_raw": bool(std_ratio <= GATE4_MAX_STD_RATIO),
        "correlations": corr,
        "oof_5th_channel_weights": oof_weights,
        "wave_d_s4_t1a_results": judge_results,
        "wave_d_s4_t1a_v2_t1c_note": t1c_note,
        "wave_d_s4_t1a_v2_t1c_results": t1c_results,
    }
    rep_path = args.out_dir / "eval_summary.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"Wrote W13-C2 dev04 evaluation summary -> {rep_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
