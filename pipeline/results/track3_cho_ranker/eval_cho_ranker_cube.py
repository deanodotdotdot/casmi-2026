"""Evaluate trained Hard-CHO-isomer ranker on `dev04_cube` with exact variance preservation.

Steps:
  1. Scores all 396,292 candidate rows across the 4 dev datasets in `dev04_cube` (STRICT CASMI LOCK:
     refuses any CASMI dataset!) using `pipeline.isomer_rank.contrastive.Ranker` with
     `adduct_weights="formate_equal"` and `pooling="weighted-mean"`.
  2. Checks score standard deviation vs `ens4` (`0.0667`) and constructs variance-matched
     `zscore_mean` ensembles that preserve `ens4`'s exact per-molecule mean & std (`0.0%` shrinkage,
     eliminating the `-13%` 5-way/6-way shrinkage failure mode):
       - `cos_ens4_replaceB_vm`: 4-way `[A_ema, cho_ema, sim67, final30B]` matched to `ens4` spread
       - `cos_ens5_vm`: 5-way `[A_ema, B_ema, sim67, final30B, cho_ema]` matched to `ens4` spread
  3. Clones read-only `/home/dean/mass-spec/build/dev04_cube/` into a writable worktree copy
     `build/track3_cho_ranker/dev04_cube/` and registers channel `ranker_cho` via
     `dev04_cube.py register-channel`.
  4. Runs `judge.py cube --tier dev04` on both `replaceB` and `ens5` inside frozen `combiner_v2`
     (frozen priors, 0% shrinkage), writes `pipeline/results/track3_cho_ranker/judge_cube_dev04.json`,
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
from pipeline.isomer_rank import contrastive, scorers  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra  # noqa: E402
from pipeline.paths import DEV04_CUBE, OUT  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def variance_matched_zscore_mean(
    parts: list[np.ndarray],
    ref_cos: np.ndarray,
    mol: np.ndarray,
) -> np.ndarray:
    """Combine checkpoints via per-molecule `zscore_mean`, then match exact per-molecule mean & std of `ref_cos`.

    Guarantees 0.0% pre-shortlist shrinkage relative to `ref_cos` (e.g. `ens4_zscore_mean`, std=0.0667),
    even when adding a 5th/6th less-correlated checkpoint!
    """
    raw = scorers.combine_checkpoint_cosines(parts, mol, mode="zscore_mean")
    ref = np.asarray(ref_cos, dtype=np.float64)
    m = np.asarray(mol, dtype=np.int64)
    if len(raw) == 0:
        return raw
    n_mol = int(m.max()) + 1
    fin = np.isfinite(raw) & np.isfinite(ref)
    if not fin.any():
        return raw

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
    matched = np.where(ok[mf], r_mean[mf] + x_diff * scale[mf], xf)
    out = raw.copy()
    out[fin] = matched
    return out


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


def score_checkpoint_on_cube(
    ckpt_path: Path,
    base: pd.DataFrame,
    *,
    device: str = "auto",
    adduct_weights_name: str = "formate_equal",
    threads: int = 8,
    processes: int = 8,
) -> np.ndarray:
    """Score all 396,292 `dev04_cube` candidate rows with `ckpt_path` (STRICT CASMI LOCK!)."""
    datasets = base["dataset"].astype(str).unique().tolist()
    DC.assert_no_casmi(datasets)

    ranker = contrastive.Ranker(ckpt_path, device=device, threads=threads)
    adduct_tbl = contrastive.resolve_adduct_weights(adduct_weights_name)
    out = np.full(len(base), np.nan, dtype=np.float64)
    ds_col = base["dataset"].astype(str).to_numpy()

    for ds in DC.DEV_DATASETS:
        idx = np.flatnonzero(ds_col == ds)
        if len(idx) == 0:
            continue
        sub = base.iloc[idx]
        spec_path = catalog.query_path(ds, conditional=(ds == "timsbench_plant_standards"))
        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mol_map = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mol_map).to_numpy(dtype=np.int64)

        # Read spectra for this dataset's molecules
        spec_tbl = read_spectra(spec_path, mols, ranker_columns=True)
        # Group candidate SMILES by unique key
        keys = sub["key"].astype(str).to_numpy()
        smiles = sub["smiles"].astype(str).to_numpy()
        uniq_keys, inv = np.unique(keys, return_inverse=True)
        first_pos = np.empty(len(uniq_keys), dtype=np.int64)
        for pos, uk_i in enumerate(inv):
            first_pos[uk_i] = pos
        uniq_smiles = smiles[first_pos]

        log(f"  Scoring {ds}: {len(mols):,} mols, {len(idx):,} candidate rows ({len(uniq_keys):,} unique keys)...")
        res = contrastive.cosines(
            ranker,
            mol_arr,
            inv.astype(np.int64),
            lambda codes, us=uniq_smiles: us[np.asarray(codes, dtype=np.int64)].tolist(),
            spec_tbl,
            len(mols),
            weights=adduct_tbl,
            processes=processes,
            pooling="weighted-mean",
            strip_stereo=False,
        )
        out[idx] = res["cosine"]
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
    """Check Track 3 Item 4 gate from three_track_roadmap.md against judge.py's exact JSON schema.

    Expects `judge_res["report"]["noref"][<slice>]` entries produced by `pipeline/evaluation/judge.py:paired_boot`
    with `"diff"` and `"ci95": [lo, hi]`. Fails closed if any required slice is missing.
    """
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
    ap = argparse.ArgumentParser(description="Score trained CHO ranker on dev04_cube and run judge.py cube.")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--work-cube", type=Path, default=OUT / "track3_cho_ranker" / "dev04_cube")
    ap.add_argument("--out-json", type=Path, default=ROOT / "pipeline" / "results" / "track3_cho_ranker" / "judge_cube_dev04.json")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--processes", type=int, default=8)
    args = ap.parse_args(argv)

    base = pq.read_table(DEV04_CUBE / "base_candidates.parquet").to_pandas()
    ens4 = pq.read_table(DEV04_CUBE / "channels" / "ranker_ens4.parquet").to_pandas()

    log(f"Scoring {args.ckpt} on dev04_cube ({len(base):,} rows)...")
    cos_cho = score_checkpoint_on_cube(args.ckpt, base, device=args.device, threads=args.threads, processes=args.processes)

    # Compute per-molecule variance-matched ensembles preserving exact ens4 spread (0.0% shrinkage)
    mols_all = (base["dataset"].astype(str) + "::" + base["molecule_id"].astype(str)).to_numpy()
    _, mol_idx = np.unique(mols_all, return_inverse=True)

    c_A = ens4["cos_A_ema"].to_numpy(np.float64)
    c_B = ens4["cos_B_ema"].to_numpy(np.float64)
    c_s67 = ens4["cos_sim67"].to_numpy(np.float64)
    c_f30 = ens4["cos_final30B"].to_numpy(np.float64)
    c_ref = ens4["cos_ens4_zscore_mean"].to_numpy(np.float64)

    cos_replaceB_vm = variance_matched_zscore_mean([c_A, cos_cho, c_s67, c_f30], c_ref, mol_idx)
    cos_ens5_vm = variance_matched_zscore_mean([c_A, c_B, c_s67, c_f30, cos_cho], c_ref, mol_idx)

    scale_stats = {
        "std_ref_ens4_zscore_mean": round(mean_within_mol_std(c_ref, mol_idx), 6),
        "std_base_B_ema": round(mean_within_mol_std(c_B, mol_idx), 6),
        "std_cho_ema_raw": round(mean_within_mol_std(cos_cho, mol_idx), 6),
        "std_replaceB_vm": round(mean_within_mol_std(cos_replaceB_vm, mol_idx), 6),
        "std_ens5_vm": round(mean_within_mol_std(cos_ens5_vm, mol_idx), 6),
    }
    log(f"Score-scale check: {scale_stats}")

    # Clone cube into writable worktree copy & register channel `ranker_cho`
    clone_cube_writable(DEV04_CUBE, args.work_cube)
    chan_path = args.work_cube.parent / "ranker_cho_channel.parquet"
    chan_df = pd.DataFrame(
        {
            "dataset": base["dataset"],
            "molecule_id": base["molecule_id"],
            "key": base["key"],
            "orig_row": base["orig_row"],
            "cos_cho_ema": cos_cho,
            "cos_ens4_replaceB_vm": cos_replaceB_vm,
            "cos_ens5_vm": cos_ens5_vm,
        }
    )
    pq.write_table(pa.Table.from_pandas(chan_df, preserve_index=False), chan_path, compression="zstd")

    subprocess.run(
        [
            sys.executable,
            "-I",
            str(ROOT / "pipeline" / "evaluation" / "dev04_cube.py"),
            "register-channel",
            "--cube",
            str(args.work_cube),
            "--name",
            "ranker_cho",
            "--parquet",
            str(chan_path),
        ],
        check=True,
    )

    # Evaluate both `replaceB` and `ens5` via judge.py cube --tier dev04
    results: dict[str, Any] = {"scale_stats": scale_stats, "variants": {}}
    for vname, col in (("replaceB_vm", "cos_ens4_replaceB_vm"), ("ens5_vm", "cos_ens5_vm")):
        spec_path = args.work_cube.parent / f"spec_{vname}.json"
        out_v = args.work_cube.parent / f"judge_{vname}.json"
        spec = {
            "name": f"cho_{vname}",
            "ranker_combine": "mean",
            "ranker_cols": [["ranker_cho", col]],
        }
        spec_path.write_text(json.dumps(spec, indent=2) + "\n")
        subprocess.run(
            [
                sys.executable,
                "-I",
                str(ROOT / "pipeline" / "evaluation" / "judge.py"),
                "cube",
                "--cube",
                str(args.work_cube),
                "--tier",
                "dev04",
                "--baseline",
                "wave_d_s4",
                "--preset",
                "wave_d_s4",
                "--override",
                f"ranker_cols=[[\"ranker_cho\",\"{col}\"]]",
                "--override",
                "ranker_combine=mean",
                "--track",
                "track3",
                "--out-json",
                str(out_v),
            ],
            check=True,
        )
        jres = json.loads(out_v.read_text())
        results["variants"][vname] = {"judge": jres, "track3_gate": check_track3_gate(jres)}

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n")
    log(f"Wrote combined cube evaluation record to {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
