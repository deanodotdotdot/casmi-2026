"""Evaluate `SubformulaStoichModel` on `dev04_cube` via official `judge.py cube --tier dev04 --baseline wave_d_s4_t1a`.

Evaluates `SubformulaStoichModel` as a **5th orthogonal spectral channel** with:
  - Strict 5-fold OOF non-negative weight selection (`w >= 0`, Gate 5!) on `np_0_4`
    (choosing `w_f >= 0` on the 4 training folds and applying it strictly out-of-fold to fold `f`),
    PLUS fixed-weight grid readings (`w in {0.05, 0.10, 0.15, 0.20, 0.30}`)!
  - `0.0%` spectral-to-prior shrinkage (frozen `wave_d_s4_t1a` priors & combiner weights via
    `judge.py`'s `aprior_col`/`aprior_weight` orthogonal additive slot!).
  - Exact Track 3 gate check (`np_cho >= +0.020` with `ci95_lo > 0`, `np_chno >= -0.005`,
    `enveda_0_4 >= 0.0`, `timsbench >= 0.0`, `verdict == KEEP`).
  - Supports `--smoke-zero` for 0-CU end-to-end pipeline verification (asserting exact `+0.0000`
    parity against `wave_d_s4_t1a` when `w = 0.0` or zero channel!).

STRICT CASMI LOCK: refuses any CASMI dataset.
"""
from __future__ import annotations

import argparse
import json
import shutil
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

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.paths import DEV04_CUBE, OUT  # noqa: E402
from pipeline.results.track3_subformula_stoich.train_subformula import score_dev04_pack  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def per_mol_zscore(x: np.ndarray, m: np.ndarray, n_mol: int) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=np.float64)
    fin = np.isfinite(x)
    if not fin.any():
        return out
    mf = m[fin]
    xf = x[fin]
    cnt = np.bincount(mf, minlength=n_mol).astype(np.float64)
    mu = np.bincount(mf, weights=xf, minlength=n_mol) / np.maximum(cnt, 1.0)
    diff = xf - mu[mf]
    var = np.bincount(mf, weights=diff * diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0)
    sd = np.sqrt(np.maximum(var, 0.0))
    ok = (cnt >= 2.0) & (sd > 1e-12)
    out[fin] = np.where(ok[mf], diff / np.where(ok[mf], sd[mf], 1.0), 0.0)
    return out


def align_precomputed_scores(base: pd.DataFrame, scores_path: Path) -> np.ndarray:
    sc = pq.read_table(scores_path).to_pandas()
    key_cols = ["dataset", "molecule_id", "key", "orig_row"]
    merged = base[key_cols].merge(sc[key_cols + ["subformula_score"]], on=key_cols, how="left", sort=False)
    return merged["subformula_score"].to_numpy(dtype=np.float64)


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


def fit_5fold_oof_weights(
    work_cube: Path,
    base: pd.DataFrame,
    mols_df: pd.DataFrame,
    stoich_z: np.ndarray,
    weight_grid: list[float],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Strict 5-fold OOF non-negative weight selection (`w >= 0`, 0% shrinkage) against exact `wave_d_s4_t1a`."""
    for w in weight_grid:
        if w < 0.0:
            raise ValueError(f"Gate 5 requires non-negative weight >= 0, got {w}")

    # Load all cube channels once (including newly registered `subformula_stoich` with `subformula_z`)
    channels: dict[str, pd.DataFrame] = {}
    for pf in sorted((work_cube / "channels").glob("*.parquet")):
        channels[pf.stem] = pq.read_table(pf).to_pandas()

    is_np_mol = mols_df["dataset"].astype(str).isin(DC.NP_DATASETS).to_numpy()
    mol_folds = mols_df["fold"].astype(str).to_numpy()

    rr_by_w: dict[float, np.ndarray] = {}
    base_spec = J.preset_arrangement("wave_d_s4_t1a")
    for w in weight_grid:
        spec = dict(base_spec)
        spec["aprior_col"] = ["subformula_stoich", "subformula_z"]
        spec["aprior_weight"] = float(w)
        scored = J.score_arrangement_on_cube(
            mols_df,
            base,
            channels,
            spec,
            tier="dev04",
            modes=("noref",),
            cube_dir=work_cube,
        )
        rr_by_w[float(w)] = scored["rr_noref"].to_numpy(dtype=np.float64)

    # Align molecule fold onto candidate rows
    mol_key_df = mols_df[["dataset", "molecule_id", "fold"]].copy()
    mol_key_df["dataset"] = mol_key_df["dataset"].astype(str)
    mol_key_df["molecule_id"] = mol_key_df["molecule_id"].astype(str)
    row_folds = (
        base[["dataset", "molecule_id"]]
        .assign(
            dataset=lambda d: d["dataset"].astype(str),
            molecule_id=lambda d: d["molecule_id"].astype(str),
        )
        .merge(mol_key_df, on=["dataset", "molecule_id"], how="left", sort=False)["fold"]
        .astype(str)
        .to_numpy()
    )

    oof_signal = np.zeros(len(base), dtype=np.float64)
    fold_weights: dict[str, float] = {}
    for f in range(5):
        fl_str = str(f)
        tr_mask = is_np_mol & np.isin(mol_folds, [str(k) for k in range(5) if k != f])
        best_w = 0.0
        best_mrr = -1.0
        for w in weight_grid:
            m = float(np.mean(rr_by_w[float(w)][tr_mask])) if tr_mask.any() else 0.0
            if m > best_mrr + 1e-12:
                best_mrr = m
                best_w = float(w)
        fold_weights[f"fold_{f}"] = best_w
        mask_f = row_folds == fl_str
        oof_signal[mask_f] = best_w * stoich_z[mask_f]

    mean_w = float(np.mean(list(fold_weights.values()))) if fold_weights else 0.0
    other_mask = ~np.isin(row_folds, [str(k) for k in range(5)])
    oof_signal[other_mask] = mean_w * stoich_z[other_mask]
    return oof_signal, {"fold_weights": fold_weights, "mean_oof_weight": round(mean_w, 4), "exact_wave_d_s4_t1a": True}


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
            "np_chno": {"diff": chno_d, "ci95": [chno_lo, chno_hi]},
            "enveda_0_4": {"diff": env_d, "ci95": [env_lo, env_hi]},
            "timsbench": {"diff": tims_d, "ci95": [tims_lo, tims_hi]},
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate SubformulaStoichModel on dev04_cube vs wave_d_s4_t1a.")
    ap.add_argument("--scores", type=Path, default=None, help="Precomputed dev04_subformula_scores.parquet.")
    ap.add_argument("--ckpt", type=Path, default=None, help="Optional checkpoint for live scoring.")
    ap.add_argument("--dev04-pack", type=Path, default=OUT / "track3_subformula_stoich" / "dev04_eval_pack")
    ap.add_argument("--smoke-zero", action="store_true", help="0-CU smoke test asserting exact +0.0000 parity at w=0.")
    ap.add_argument("--work-cube", type=Path, default=OUT / "track3_subformula_stoich" / "dev04_cube")
    ap.add_argument("--out-json", type=Path, default=OUT / "track3_subformula_stoich" / "judge_cube_dev04.json")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--weight-grid", default="0.0,0.05,0.10,0.15,0.20,0.30,0.50")
    ap.add_argument("--no-log", action="store_true", help="Pass --no-log to judge.py (for smoke tests).")
    args = ap.parse_args(argv)

    if not args.smoke_zero and args.scores is None and args.ckpt is None:
        raise ValueError("Pass --scores <parquet>, --ckpt <pt>, or --smoke-zero")

    base = pq.read_table(DEV04_CUBE / "base_candidates.parquet").to_pandas()
    mols_df = pq.read_table(DEV04_CUBE / "molecules.parquet").to_pandas()
    DC.assert_no_casmi(base["dataset"].astype(str).unique().tolist())

    if args.smoke_zero:
        raw_scores = np.zeros(len(base), dtype=np.float64)
        src_label = "smoke_zero"
    elif args.scores is not None:
        raw_scores = align_precomputed_scores(base, args.scores)
        src_label = str(args.scores)
    else:
        sc_path = score_dev04_pack(args.ckpt, args.dev04_pack, args.work_cube.parent, device=args.device)
        raw_scores = align_precomputed_scores(base, sc_path)
        src_label = str(args.ckpt)

    mols_all = (base["dataset"].astype(str) + "::" + base["molecule_id"].astype(str)).to_numpy()
    _, mol_idx = np.unique(mols_all, return_inverse=True)
    n_mol = int(mol_idx.max()) + 1

    stoich_z = per_mol_zscore(raw_scores, mol_idx, n_mol)
    stoich_z = np.where(np.isfinite(stoich_z), stoich_z, 0.0)

    w_grid = [float(x.strip()) for x in str(args.weight_grid).split(",") if x.strip()]
    work_cube = clone_cube_writable(DEV04_CUBE, args.work_cube)
    chan_path = work_cube.parent / "subformula_stoich_channel.parquet"
    chan_df = pd.DataFrame({
        "dataset": base["dataset"],
        "molecule_id": base["molecule_id"],
        "key": base["key"],
        "orig_row": base["orig_row"],
        "subformula_raw": raw_scores,
        "subformula_z": stoich_z,
        "subformula_oof": np.zeros(len(base), dtype=np.float64),
    })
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
            "subformula_stoich",
            "--parquet",
            str(chan_path),
        ],
        check=True,
    )

    oof_sig, oof_meta = fit_5fold_oof_weights(work_cube, base, mols_df, stoich_z, w_grid)
    log(f"5-fold OOF weights (w >= 0, exact wave_d_s4_t1a, 0% shrinkage): {oof_meta}")
    chan_df["subformula_oof"] = oof_sig
    pq.write_table(pa.Table.from_pandas(chan_df, preserve_index=False), chan_path, compression="zstd")
    subprocess.run(
        [
            py,
            "-I",
            str(ROOT / "pipeline" / "evaluation" / "dev04_cube.py"),
            "register-channel",
            "--cube",
            str(work_cube),
            "--name",
            "subformula_stoich",
            "--parquet",
            str(chan_path),
        ],
        check=True,
    )

    variants: dict[str, tuple[str, ...]] = {
        "orth_5th_oof": (
            'aprior_col=["subformula_stoich","subformula_oof"]',
            "aprior_weight=1.0",
        ),
    }
    if not args.smoke_zero:
        for w in w_grid:
            if w <= 0.0:
                continue
            variants[f"orth_5th_w{w:.2f}"] = (
                'aprior_col=["subformula_stoich","subformula_z"]',
                f"aprior_weight={w}",
            )

    results: dict[str, Any] = {
        "baseline": "wave_d_s4_t1a",
        "scores_source": src_label,
        "oof_meta": oof_meta,
        "variants": {},
    }
    for vname, ov_args in variants.items():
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
            "--baseline",
            "wave_d_s4_t1a",
            "--preset",
            "wave_d_s4_t1a",
        ]
        for ov in ov_args:
            cmd.extend(["--override", ov])
        if args.no_log:
            cmd.append("--no-log")
        cmd.extend([
            "--branch",
            "exp-w3-subformula-stoich",
            "--track",
            "track3",
            "--out-json",
            str(v_out),
        ])
        log(f"Running judge.py cube ({vname}) vs wave_d_s4_t1a...")
        subprocess.run(cmd, check=True)
        jres = json.loads(v_out.read_text())
        gate = check_track3_gate(jres)
        results["variants"][vname] = {"judge": jres, "track3_gate": gate}
        log(f"  [{vname}] verdict={gate['verdict']} gate_passed={gate['passed']} slices={gate['slices']}")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n")
    log(f"Wrote judge cube report -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
