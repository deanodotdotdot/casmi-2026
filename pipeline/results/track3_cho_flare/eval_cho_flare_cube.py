"""Evaluate trained Hard-CHO-isomer FLARE v2 checkpoint on `dev04_cube` with exact variance preservation.

Steps:
  1. Scores `dev04_cube` shortlisted candidate rows across the 4 dev datasets (STRICT CASMI LOCK:
     refuses any CASMI dataset!) using `pipeline.flare.scorer.score_shortlist` with
     `adduct_weights_table="formate_equal"`, `flare_mode="combined"`, `strip_stereo=False`.
  2. Checks score standard deviation vs `flare_v2_score_fe` (`0.03913` in `combiner_v2.json`) and
     constructs per-molecule variance-matched channels preserving `flare_v2`'s exact per-molecule
     mean & std (`0.0%` combiner shrinkage, frozen `combiner_v2` priors):
       - `flare_cho_vm`: direct replacement of `flare_v2`
       - `flare_v2_cho_blend50_vm`: 50/50 per-molecule z-score blend of `flare_v2` + `flare_cho`
       - `flare_v2_cho_blend30_vm`: 70/30 per-molecule z-score blend of `flare_v2` + `flare_cho`
  3. Clones read-only `/home/dean/mass-spec/build/dev04_cube/` into a writable worktree copy
     `build/track3_cho_flare/dev04_cube/` and registers channel `flare_cho` via
     `dev04_cube.py register-channel`.
  4. Runs `judge.py cube --tier dev04` on all three variants inside frozen `combiner_v2`
     (frozen priors, 0% shrinkage), writes `pipeline/results/track3_cho_flare/judge_cube_dev04.json`,
     and checks the Track 3 gate (`KEEP`, `np_cho >= +0.020` with 95% CI > 0, `np_chno >= -0.005`,
     and ZERO fall on `enveda_0_4` or `timsbench`).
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

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.flare import scorer as flare_scorer  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra  # noqa: E402
from pipeline.paths import DEV04_CUBE, OUT  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def mean_within_mol_std(scores: np.ndarray, mol: np.ndarray) -> float:
    x = np.asarray(scores, dtype=np.float64)
    m = np.asarray(mol, dtype=np.int64)
    fin = np.isfinite(x)
    if not fin.any():
        return 0.0
    mf = m[fin]
    xf = x[fin]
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


def variance_matched_blend(
    ref_scores: np.ndarray,
    new_scores: np.ndarray,
    mol: np.ndarray,
    *,
    w_new: float = 1.0,
) -> np.ndarray:
    """Per-molecule z-score blend `(1 - w_new) * z(ref) + w_new * z(new)`, rescaled to exact `(mean, std)` of `ref`.

    Guarantees 0.0% combiner shrinkage relative to `flare_v2_score_fe`.
    """
    ref = np.asarray(ref_scores, dtype=np.float64)
    new = np.asarray(new_scores, dtype=np.float64)
    m = np.asarray(mol, dtype=np.int64)
    if len(ref) == 0:
        return ref.copy()
    n_mol = int(m.max()) + 1

    z_ref = _per_mol_zscore(ref, m, n_mol)
    z_new = _per_mol_zscore(new, m, n_mol)
    both = np.isfinite(z_ref) & np.isfinite(z_new)
    raw = np.where(both, (1.0 - float(w_new)) * z_ref + float(w_new) * z_new, np.where(np.isfinite(z_ref), z_ref, z_new))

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


def score_flare_on_cube(
    ckpt_path: Path,
    base: pd.DataFrame,
    *,
    device: str = "auto",
    adduct_weights_name: str = "formate_equal",
    flare_mode: str = "combined",
    threads: int = 8,
    processes: int = 8,
) -> np.ndarray:
    """Score shortlisted rows in `dev04_cube` via `pipeline.flare.scorer.score_shortlist` (STRICT CASMI LOCK!)."""
    datasets = base["dataset"].astype(str).unique().tolist()
    DC.assert_no_casmi(datasets)

    out = np.full(len(base), np.nan, dtype=np.float64)
    ds_col = base["dataset"].astype(str).to_numpy()
    sl_col = base["in_shortlist"].to_numpy(dtype=bool)

    for ds in DC.DEV_DATASETS:
        idx = np.flatnonzero((ds_col == ds) & sl_col)
        if len(idx) == 0:
            continue
        sub = base.iloc[idx]
        spec_path = DC._spectra_parquet_for(ds)
        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mol_map = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mol_map).to_numpy(dtype=np.int64)
        short_arr = np.arange(len(idx), dtype=np.int64)
        smis = sub["smiles"].astype(str).tolist()
        spec_tbl = read_spectra(spec_path, mols, ranker_columns=True)

        log(f"  Scoring {ds}: {len(mols):,} mols, {len(idx):,} shortlisted rows...")
        res = flare_scorer.score_shortlist(
            ckpt_path,
            mol_arr,
            short_arr,
            smis,
            spec_tbl,
            len(mols),
            adduct_weights_table=adduct_weights_name,
            pooling="weighted-mean",
            flare_mode=flare_mode,
            strip_stereo=False,
            device=device,
            threads=threads,
            processes=processes,
            cache_dir=False,
        )
        key = "flare_score" if flare_mode == "combined" else "flare_maxsim"
        out[idx] = res[key]
    return out


def clone_cube_writable(src_cube: Path, dst_cube: Path) -> Path:
    """Copy read-only main `dev04_cube` into a writable worktree directory (never touching main!)."""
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
    """Check Track 3 Item 4 gate from three_track_roadmap.md against judge.py's exact JSON schema."""
    verdict = str(judge_res.get("verdict", ""))
    rep = judge_res.get("report", {})
    noref = rep.get("noref") if isinstance(rep, dict) and "noref" in rep else rep
    if not isinstance(noref, dict):
        raise ValueError("judge_res['report'] must contain a dict of slice readings")

    def _extract_slice(name: str) -> tuple[float, float, float]:
        if name not in noref:
            raise KeyError(f"Required judge.py slice {name!r} missing from report['noref'] (got {sorted(noref)})")
        s = noref[name]
        if "diff" not in s or "ci95" not in s or len(s["ci95"]) != 2:
            raise ValueError(f"Slice {name!r} does not match judge.py paired_boot schema ('diff', 'ci95'): {s}")
        return float(s["diff"]), float(s["ci95"][0]), float(s["ci95"][1])

    cho_diff, cho_lo, cho_hi = _extract_slice("np_cho")
    chno_diff, chno_lo, chno_hi = _extract_slice("np_chno")
    env_diff, env_lo, env_hi = _extract_slice("enveda_0_4")
    tims_diff, tims_lo, tims_hi = _extract_slice("timsbench")

    checks = {
        "judge_keep": verdict == "KEEP",
        "np_cho_ge_0020_ci_pos": (cho_diff >= 0.020) and (cho_lo > 0.0),
        "np_chno_ge_neg0005": chno_diff >= -0.005,
        "enveda_no_fall": env_diff >= 0.0,
        "timsbench_no_fall": tims_diff >= 0.0,
    }
    return {
        "passed": all(checks.values()),
        "verdict": verdict,
        "checks": checks,
        "slices": {
            "np_cho": {"diff": cho_diff, "ci95": [cho_lo, cho_hi]},
            "np_chno": {"diff": chno_diff, "ci95": [chno_lo, chno_hi]},
            "enveda_0_4": {"diff": env_diff, "ci95": [env_lo, env_hi]},
            "timsbench": {"diff": tims_diff, "ci95": [tims_lo, tims_hi]},
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score trained CHO FLARE v2 on dev04_cube and run judge.py cube.")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--work-cube", type=Path, default=OUT / "track3_cho_flare" / "dev04_cube")
    ap.add_argument("--out-json", type=Path, default=ROOT / "pipeline" / "results" / "track3_cho_flare" / "judge_cube_dev04.json")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--processes", type=int, default=8)
    args = ap.parse_args(argv)

    base = pq.read_table(DEV04_CUBE / "base_candidates.parquet").to_pandas()
    fl12 = pq.read_table(DEV04_CUBE / "channels" / "flare_v1_v2.parquet").to_pandas()

    log(f"Scoring {args.ckpt} on dev04_cube shortlisted rows...")
    fl_cho_raw = score_flare_on_cube(
        args.ckpt,
        base,
        device=args.device,
        adduct_weights_name="formate_equal",
        flare_mode="combined",
        threads=args.threads,
        processes=args.processes,
    )

    mols_all = (base["dataset"].astype(str) + "::" + base["molecule_id"].astype(str)).to_numpy()
    _, mol_idx = np.unique(mols_all, return_inverse=True)

    fl_v1 = fl12["flare_v1_score_legacy"].to_numpy(np.float64)
    fl_v2 = fl12["flare_v2_score_fe"].to_numpy(np.float64)
    fl_cho_vm_v1 = variance_matched_blend(fl_v1, fl_cho_raw, mol_idx, w_new=1.0)
    fl_cho_vm = variance_matched_blend(fl_v2, fl_cho_raw, mol_idx, w_new=1.0)
    fl_blend50_vm = variance_matched_blend(fl_v2, fl_cho_raw, mol_idx, w_new=0.50)
    fl_blend30_vm = variance_matched_blend(fl_v2, fl_cho_raw, mol_idx, w_new=0.30)

    std_stats = {
        "flare_v1_within_mol_std": round(mean_within_mol_std(fl_v1, mol_idx), 6),
        "flare_v2_within_mol_std": round(mean_within_mol_std(fl_v2, mol_idx), 6),
        "flare_cho_raw_within_mol_std": round(mean_within_mol_std(fl_cho_raw, mol_idx), 6),
        "flare_cho_vm_v1_within_mol_std": round(mean_within_mol_std(fl_cho_vm_v1, mol_idx), 6),
        "flare_cho_vm_within_mol_std": round(mean_within_mol_std(fl_cho_vm, mol_idx), 6),
        "flare_blend50_vm_within_mol_std": round(mean_within_mol_std(fl_blend50_vm, mol_idx), 6),
        "flare_blend30_vm_within_mol_std": round(mean_within_mol_std(fl_blend30_vm, mol_idx), 6),
    }
    log(f"Score std parity (0% shrinkage check): {json.dumps(std_stats)}")

    # Clone read-only main dev04_cube to writable worktree cube and register channel `flare_cho`
    work_cube = clone_cube_writable(DEV04_CUBE, args.work_cube)
    chan_path = work_cube.parent / "flare_cho_channel.parquet"
    chan_df = pd.DataFrame(
        {
            "dataset": base["dataset"],
            "molecule_id": base["molecule_id"],
            "key": base["key"],
            "orig_row": base["orig_row"],
            "flare_cho_raw": fl_cho_raw,
            "flare_cho_vm_v1": fl_cho_vm_v1,
            "flare_cho_vm": fl_cho_vm,
            "flare_v2_cho_blend50_vm": fl_blend50_vm,
            "flare_v2_cho_blend30_vm": fl_blend30_vm,
        }
    )
    pq.write_table(pa.Table.from_pandas(chan_df, preserve_index=False), chan_path, compression="zstd")

    py = sys.executable
    subprocess.run(
        [py, "-I", str(ROOT / "pipeline" / "evaluation" / "dev04_cube.py"), "register-channel", "--cube", str(work_cube), "--name", "flare_cho", "--parquet", str(chan_path)],
        check=True,
    )

    variants = {
        "replace_v1": ('flare_v1_col=["flare_cho","flare_cho_vm_v1"]',),
        "replace_v2": ('flare_v2_col=["flare_cho","flare_cho_vm"]',),
        "blend50": ('flare_v2_col=["flare_cho","flare_v2_cho_blend50_vm"]',),
        "blend30": ('flare_v2_col=["flare_cho","flare_v2_cho_blend30_vm"]',),
    }
    results: dict[str, Any] = {
        "checkpoint": str(args.ckpt),
        "std_stats": std_stats,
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
            "--preset",
            "wave_d_s4",
        ]
        for ov in ov_args:
            cmd.extend(["--override", ov])
        cmd.extend([
            "--branch",
            "exp-w2-cho-flare",
            "--track",
            "track3",
            "--out-json",
            str(v_out),
        ])
        log(f"Running judge.py cube ({vname})...")
        subprocess.run(cmd, check=True)
        jres = json.loads(v_out.read_text())
        gate = check_track3_gate(jres)
        results["variants"][vname] = {"judge": jres, "track3_gate": gate}
        log(f"  [{vname}] verdict={gate['verdict']} gate_passed={gate['passed']} slices={gate['slices']}")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n")
    log(f"Wrote combined cube judge report -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
