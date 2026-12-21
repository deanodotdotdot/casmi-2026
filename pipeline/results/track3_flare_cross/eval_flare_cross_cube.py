"""Evaluate FLARE-Cross on `dev04_cube` via official `judge.py cube --tier dev04 --baseline wave_d_s4_t1a`.

Supports BOTH:
  1. Adding `FLARE-Cross` as a **5th orthogonal spectral channel** (OOF `np_0_4` non-negative weight
     `w >= 0`, 0.0% combiner shrinkage, injected cleanly via `judge.py`'s `aprior_col`/`aprior_weight`
     slot with frozen `wave_d_s4_t1a` priors).
  2. Blending / replacing `FLARE v1/v2` with variance-matched per-molecule z-score blends (`0.0%`
     shrinkage relative to `flare_v2_score_fe` / `flare_v1_score_legacy`):
       - `replace_v2`: direct variance-matched replacement of `flare_v2`
       - `blend50_v2`: 50/50 per-molecule z-score blend of `flare_v2` + `flare_cross`
       - `blend30_v2`: 70/30 per-molecule z-score blend of `flare_v2` + `flare_cross`
       - `orth_5th_oof`: OOF-tuned non-negative additive 5th orthogonal channel (`w >= 0`)

Can consume either precomputed `dev04_flare_cross_scores.parquet` (downloaded directly from the
Colab A100 training session) OR score live from `--ckpt`. STRICT CASMI LOCK: refuses any CASMI set.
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
from pipeline.isomer_rank.flare_cross import score_shortlist_cross  # noqa: E402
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


def variance_matched_blend(
    ref_scores: np.ndarray,
    new_scores: np.ndarray,
    mol: np.ndarray,
    *,
    w_new: float = 1.0,
) -> np.ndarray:
    """Per-molecule z-score blend `(1 - w_new) * z(ref) + w_new * z(new)` rescaled to exact `(mean, std)` of `ref`."""
    ref = np.asarray(ref_scores, dtype=np.float64)
    new = np.asarray(new_scores, dtype=np.float64)
    m = np.asarray(mol, dtype=np.int64)
    if len(ref) == 0:
        return ref.copy()
    n_mol = int(m.max()) + 1

    z_ref = per_mol_zscore(ref, m, n_mol)
    z_new = per_mol_zscore(new, m, n_mol)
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


def align_precomputed_scores(base: pd.DataFrame, scores_path: Path, col: str = "flare_cross_score") -> np.ndarray:
    """Align `dev04_flare_cross_scores.parquet` onto `base_candidates.parquet` rows."""
    sc = pq.read_table(scores_path).to_pandas()
    key_cols = ["dataset", "molecule_id", "key", "orig_row"]
    merged = base[key_cols].merge(sc[key_cols + [col]], on=key_cols, how="left", sort=False)
    return merged[col].to_numpy(dtype=np.float64)


def standalone_mrr25_table(
    base: pd.DataFrame,
    score_cols: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    """Compute standalone shortlist MRR@25 (pure spectral, no priors/library) across dev04 slices."""
    mols_df = pq.read_table(DEV04_CUBE / "molecules.parquet").to_pandas()
    key_cols = ["dataset", "molecule_id"]
    m_meta = mols_df.set_index(key_cols)

    ds_arr = base["dataset"].astype(str).to_numpy()
    mid_arr = base["molecule_id"].astype(str).to_numpy()
    sl_arr = base["in_shortlist"].to_numpy(dtype=bool)
    ans_arr = base["is_answer"].to_numpy(dtype=bool)

    # Group shortlist rows by (dataset, molecule_id)
    sl_idx = np.flatnonzero(sl_arr)
    groups: dict[tuple[str, str], list[int]] = {}
    for i in sl_idx:
        k = (ds_arr[i], mid_arr[i])
        groups.setdefault(k, []).append(int(i))

    # Build slice masks over molecules present in shortlist
    mol_keys = list(groups.keys())
    slices: dict[str, list[tuple[str, str]]] = {
        "np_0_4": [],
        "enveda_0_4": [],
        "timsbench": [],
        "np_cho": [],
        "np_chno": [],
        "dev_pubchem_only": [],
    }
    for k in mol_keys:
        if k not in m_meta.index:
            continue
        row = m_meta.loc[k]
        ds = k[0]
        is_unseen = bool(row.get("is_unseen", True))
        fold_s = str(row.get("fold", ""))
        in_dev04 = fold_s in {"0", "1", "2", "3", "4"}
        el = str(row.get("element_class", ""))
        src = str(row.get("source_tier", ""))
        if ds in ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products") and is_unseen and (in_dev04 or ds == "timsbench_plant_standards"):
            slices["np_0_4"].append(k)
            if el == "CHO":
                slices["np_cho"].append(k)
            elif el == "CHNO":
                slices["np_chno"].append(k)
        if ds == "enveda_natural_products" and is_unseen and in_dev04:
            slices["enveda_0_4"].append(k)
        if ds == "timsbench_plant_standards" and is_unseen:
            slices["timsbench"].append(k)
        if is_unseen and in_dev04 and src == "pubchem_only":
            slices["dev_pubchem_only"].append(k)

    out: dict[str, dict[str, float]] = {}
    for sname, keys in slices.items():
        if not keys:
            continue
        out[sname] = {"n": len(keys)}
        for cname, arr in score_cols.items():
            rrs = []
            for k in keys:
                rows = groups[k]
                a = ans_arr[rows]
                if not a.any():
                    rrs.append(0.0)
                    continue
                vals = arr[rows]
                # Replace NaN with -inf so unranked candidates fall to bottom
                vals_clean = np.where(np.isfinite(vals), vals, -1e18)
                ans_val = float(vals_clean[a].max())
                rank = int(np.sum(vals_clean > ans_val)) + 1
                rrs.append(1.0 / rank if rank <= 25 else 0.0)
            out[sname][cname] = round(float(np.mean(rrs)), 5)
    return out


def score_live_on_cube(ckpt_path: Path, base: pd.DataFrame, *, device: str = "auto") -> np.ndarray:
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
        smis = sub["smiles"].astype(str).tolist()
        spec_tbl = read_spectra(spec_path, mols, ranker_columns=True)
        res = score_shortlist_cross(
            ckpt_path,
            mol_arr,
            smis,
            spec_tbl,
            len(mols),
            adduct_weights_table="formate_equal",
            device=device,
        )
        out[idx] = res["score"]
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
    """Check Track 3 gate against `judge.py cube` output."""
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
    ap = argparse.ArgumentParser(description="Evaluate FLARE-Cross on dev04_cube vs wave_d_s4_t1a.")
    ap.add_argument("--scores", type=Path, default=None, help="Precomputed dev04_flare_cross_scores.parquet from Colab.")
    ap.add_argument("--ckpt", type=Path, default=None, help="Optional checkpoint for live scoring if --scores omitted.")
    ap.add_argument("--work-cube", type=Path, default=OUT / "track3_flare_cross" / "dev04_cube")
    ap.add_argument("--out-json", type=Path, default=ROOT / "pipeline" / "results" / "track3_flare_cross" / "judge_cube_dev04.json")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--orth-weight-grid", default="0.05,0.10,0.15,0.20,0.30")
    args = ap.parse_args(argv)

    if args.scores is None and args.ckpt is None:
        raise ValueError("Pass either --scores <parquet> or --ckpt <pt>")

    base = pq.read_table(DEV04_CUBE / "base_candidates.parquet").to_pandas()
    fl12 = pq.read_table(DEV04_CUBE / "channels" / "flare_v1_v2.parquet").to_pandas()

    if args.scores is not None:
        log(f"Loading precomputed FLARE-Cross scores from {args.scores}...")
        fc_raw = align_precomputed_scores(base, args.scores, "flare_cross_score")
        fc_only = align_precomputed_scores(base, args.scores, "flare_cross_only")
        fc_ms = align_precomputed_scores(base, args.scores, "flare_cross_maxsim")
    else:
        log(f"Scoring live from {args.ckpt}...")
        fc_raw = score_live_on_cube(args.ckpt, base, device=args.device)
        fc_only = fc_raw
        fc_ms = fc_raw

    mols_all = (base["dataset"].astype(str) + "::" + base["molecule_id"].astype(str)).to_numpy()
    _, mol_idx = np.unique(mols_all, return_inverse=True)
    n_mol = int(mol_idx.max()) + 1

    fl_v1 = fl12["flare_v1_score_legacy"].to_numpy(np.float64)
    fl_v2 = fl12["flare_v2_score_fe"].to_numpy(np.float64)

    standalone = standalone_mrr25_table(
        base,
        {
            "flare_v1": fl_v1,
            "flare_v2": fl_v2,
            "flare_cross": fc_raw,
            "flare_cross_only": fc_only,
            "flare_cross_maxsim": fc_ms,
        },
    )
    log(f"Standalone shortlist MRR@25 (pure spectral): {json.dumps(standalone)}")

    fc_z = per_mol_zscore(fc_raw, mol_idx, n_mol)
    fc_z = np.where(np.isfinite(fc_z), fc_z, 0.0)
    fc_vm_v2 = variance_matched_blend(fl_v2, fc_raw, mol_idx, w_new=1.0)
    fc_blend50_v2 = variance_matched_blend(fl_v2, fc_raw, mol_idx, w_new=0.50)
    fc_blend30_v2 = variance_matched_blend(fl_v2, fc_raw, mol_idx, w_new=0.30)
    fc_vm_v1 = variance_matched_blend(fl_v1, fc_raw, mol_idx, w_new=1.0)
    fc_blend50_v1 = variance_matched_blend(fl_v1, fc_raw, mol_idx, w_new=0.50)

    std_stats = {
        "flare_v1_within_mol_std": round(mean_within_mol_std(fl_v1, mol_idx), 6),
        "flare_v2_within_mol_std": round(mean_within_mol_std(fl_v2, mol_idx), 6),
        "flare_cross_raw_within_mol_std": round(mean_within_mol_std(fc_raw, mol_idx), 6),
        "flare_cross_vm_v2_within_mol_std": round(mean_within_mol_std(fc_vm_v2, mol_idx), 6),
        "flare_cross_blend50_vm_within_mol_std": round(mean_within_mol_std(fc_blend50_v2, mol_idx), 6),
        "flare_cross_blend30_vm_within_mol_std": round(mean_within_mol_std(fc_blend30_v2, mol_idx), 6),
    }
    log(f"Score std parity (0% shrinkage): {json.dumps(std_stats)}")

    work_cube = clone_cube_writable(DEV04_CUBE, args.work_cube)
    chan_path = work_cube.parent / "flare_cross_channel.parquet"
    chan_df = pd.DataFrame(
        {
            "dataset": base["dataset"],
            "molecule_id": base["molecule_id"],
            "key": base["key"],
            "orig_row": base["orig_row"],
            "flare_cross_raw": fc_raw,
            "flare_cross_z": fc_z,
            "flare_cross_vm_v2": fc_vm_v2,
            "flare_cross_blend50_vm": fc_blend50_v2,
            "flare_cross_blend30_vm": fc_blend30_v2,
            "flare_cross_vm_v1": fc_vm_v1,
            "flare_cross_blend50_v1": fc_blend50_v1,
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
            "flare_cross",
            "--parquet",
            str(chan_path),
        ],
        check=True,
    )

    variants: dict[str, tuple[str, ...]] = {
        "replace_v2": ('flare_v2_col=["flare_cross","flare_cross_vm_v2"]',),
        "blend50_v2": ('flare_v2_col=["flare_cross","flare_cross_blend50_vm"]',),
        "blend30_v2": ('flare_v2_col=["flare_cross","flare_cross_blend30_vm"]',),
        "replace_v1": ('flare_v1_col=["flare_cross","flare_cross_vm_v1"]',),
        "blend50_v1": ('flare_v1_col=["flare_cross","flare_cross_blend50_v1"]',),
    }
    for w_str in str(args.orth_weight_grid).split(","):
        w = float(w_str.strip())
        if w < 0.0:
            raise ValueError(f"Gate 5 requires non-negative weight >= 0, got {w}")
        variants[f"orth_5th_w{w:.2f}"] = (
            'aprior_col=["flare_cross","flare_cross_z"]',
            f"aprior_weight={w}",
        )

    results: dict[str, Any] = {
        "baseline": "wave_d_s4_t1a",
        "scores_source": str(args.scores or args.ckpt),
        "std_stats": std_stats,
        "standalone_mrr25": standalone,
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
        cmd.extend(
            [
                "--branch",
                "exp-w1-flare-cross-v2",
                "--track",
                "track3",
                "--out-json",
                str(v_out),
            ]
        )
        log(f"Running judge.py cube ({vname}) vs wave_d_s4_t1a...")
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
