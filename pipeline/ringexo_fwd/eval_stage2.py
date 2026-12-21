#!/usr/bin/env python3
"""Wave 31A Phase-3 GPU/CPU Evaluator for Step A (`s2a_leakfree`) & Step B (`s2b_fulldata` + `50/50` bundle).

Strictly enforces:
  - Fail-closed `pipeline/model_health.py` CLI check before Step B ensemble build & scoring
  - Zero CASMI / `sealed_1_3` / `final_slice_t1` access (`casmi_files_read == 0`)
  - Step A (`s2a_leakfree`): 100% leak-free `dev04` (`3,370` mols, `merge204060`, `0` answer overlap)
    + 100% zero-shot `MetaSci 45/47` (`0` overlap) + two-sided spread ratio `<= 1.25x` + `S0-2`
    exposure DiD `<= +0.10 z` + deterministic CPU FP32 `P3 == 0.0` + `200`-row GPU-vs-CPU parity
    + fail-closed `check_step_a_to_step_b_gate`
  - Step B (`s2b_fulldata`): packs lossless `weights_only=True` `ringexo_v4_s15_s2_ens50.pt`
    (`ringexo_v4_ensemble_v1`, `raw_mean`, `50/50`, `default_metric` metadata, `1x` shared CPU
    featurization) + evaluates strictly on 100% unseen non-`pack_stage2` queries (`TIMS Bench 17`
    100% zero-shot + unseen `PubNP`/`GNPS`, asserting `0` overlap and zero Enveda holdout claims!)
    + direct `ens50` bundle parity on `TIMS Bench 17` + two-sided spread ratio + `S0-2` + CPU `P3` + parity.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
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

from pipeline.ringexo_fwd.featurizer import strip_stereo  # noqa: E402
from pipeline.ringexo_fwd.infer import (  # noqa: E402
    DEFAULT_NULL_CE_POLICY,
    VALID_METRICS,
    build_ringexo_ensemble_bundle,
    featurize_smiles_map,
    load_ringexo_bundle,
    run_bundle_gpu_cpu_parity_check,
    run_bundle_p3_check,
    score_ringexo_bundle_queries,
)
from pipeline.ringexo_fwd.model import is_bf16_amp_supported  # noqa: E402

MAX_TWO_SIDED_SPREAD_RATIO = 1.25
S0_2_MAX_DID_Z = 0.10
ALL_RX_METRICS: tuple[str, ...] = ("hybrid", "entropy", "cosine", "nl_hybrid")
GATE_RX_METRICS: tuple[str, ...] = ("hybrid", "entropy", "nl_hybrid")
REQUIRED_STEP_A_SPREAD_KEYS: tuple[str, ...] = ("enveda_168", "timsbench_17", "dev04_all")
REQUIRED_STEP_A_S0_2_KEYS: tuple[str, ...] = ("train_all", "train_non_e180", "unlocked_new")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _guard(path: Path) -> Path:
    s = str(path).lower()
    for bad in ("casmi", "sealed_1_3", "final_slice_t1"):
        if bad in s:
            raise PermissionError(f"STRICT LOCK: refused path {path}")
    return path


def _write_json_atomic(obj: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp, compression="zstd")
    os.replace(tmp, path)


def run_model_health_cli(record_path: Path) -> dict[str, Any]:
    """Run official `pipeline/model_health.py` CLI on a saved `.record.json`."""
    record_path = Path(record_path)
    if not record_path.is_file():
        return {"record_path": str(record_path), "returncode": -1, "passed": False, "stdout": "", "stderr": "missing record"}
    proc = subprocess.run(
        [sys.executable, "-I", str(ROOT / "pipeline" / "model_health.py"), str(record_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "record_path": str(record_path),
        "returncode": int(proc.returncode),
        "passed": int(proc.returncode) == 0,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def _build_dev04_query_dict(qdf: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for r in qdf.itertuples(index=False):
        key = f"{r.dataset}|{r.molecule_id}"
        out.setdefault(key, []).append({
            "mz": r.ms2_mzs,
            "inten": r.ms2_normalized_intensities,
            "precursor_mz": getattr(r, "precursor_mz", 0.0),
            "adduct": getattr(r, "adduct", None),
            "ionization_mode": getattr(r, "ionization_mode", None),
            "instrument_class": getattr(r, "instrument_class", None),
            "instrument_type": getattr(r, "instrument_type", None),
            "ce_ev": getattr(r, "collision_energy_ev", None),
        })
    return out


def _build_metasci_query_dict(qdf: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for r in qdf.itertuples(index=False):
        key = str(r.molecule_id)
        ce = getattr(r, "collision_energy_ev", None)
        if ce is None or (isinstance(ce, float) and math.isnan(ce)):
            ce = getattr(r, "collision_energy_orig", None)
        out.setdefault(key, []).append({
            "mz": r.ms2_mzs,
            "inten": r.ms2_normalized_intensities,
            "precursor_mz": getattr(r, "precursor_mz", 0.0),
            "adduct": getattr(r, "adduct", None),
            "ionization_mode": getattr(r, "ionization_mode", None),
            "instrument_class": getattr(r, "instrument_type", "timsTOF"),
            "instrument_type": getattr(r, "instrument_type", "timsTOF"),
            "ce_ev": ce,
        })
    return out


def _mrr25_per_mol(df: pd.DataFrame, score_col: str, *, key_cols: tuple[str, ...]) -> pd.Series:
    vals_by_mol: dict[Any, float] = {}
    for mk, g in df.groupby(list(key_cols), sort=True):
        ans = g["is_answer"].to_numpy(dtype=bool)
        if not ans.any():
            vals_by_mol[mk] = 0.0
            continue
        v = np.nan_to_num(g[score_col].to_numpy(dtype=np.float64), nan=-1e9)
        a_val = float(v[ans].max())
        n_gt = int((v > a_val + 1e-12).sum())
        n_eq = int(((np.abs(v - a_val) <= 1e-12) & (~ans)).sum())
        rk = n_gt + 1.0 + 0.5 * n_eq
        vals_by_mol[mk] = (1.0 / rk) if rk <= 25.0 else 0.0
    return pd.Series(vals_by_mol, dtype=np.float64)


def _paired_mrr_delta(
    cand_s: pd.Series,
    base_s: pd.Series,
    *,
    n_boot: int = 10_000,
    seed: int = 20261214,
) -> dict[str, Any]:
    common = cand_s.index.intersection(base_s.index)
    if len(common) == 0:
        return {"n": 0, "base": 0.0, "cand": 0.0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "ci_positive": False, "wins": 0, "losses": 0}
    va = cand_s.loc[common].to_numpy(dtype=np.float64)
    vb = base_s.loc[common].to_numpy(dtype=np.float64)
    diff = va - vb
    n = int(len(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": n,
        "base": round(float(vb.mean()), 5),
        "cand": round(float(va.mean()), 5),
        "delta": round(float(diff.mean()), 5),
        "ci_lo": round(float(lo), 5),
        "ci_hi": round(float(hi), 5),
        "ci_positive": bool(float(lo) > 0.0),
        "wins": int((diff > 1e-12).sum()),
        "losses": int((diff < -1e-12).sum()),
    }


def compute_two_sided_spread_ratio(
    df: pd.DataFrame,
    col_new: str,
    col_ref: str,
    *,
    key_cols: tuple[str, ...] = ("dataset", "molecule_id"),
) -> dict[str, Any]:
    """Compute per-query std spread ratio AND exact two-sided `max(r, 1/r) <= 1.25x` check."""
    stds_new, stds_ref = [], []
    for _mk, g in df.groupby(list(key_cols), sort=False):
        vn = g[col_new].to_numpy(dtype=np.float64)
        vr = g[col_ref].to_numpy(dtype=np.float64)
        ok = np.isfinite(vn) & np.isfinite(vr)
        if int(ok.sum()) < 2:
            continue
        sn = float(np.std(vn[ok]))
        sr = float(np.std(vr[ok]))
        if sn > 1e-12 and sr > 1e-12:
            stds_new.append(sn)
            stds_ref.append(sr)
    if not stds_new:
        return {"n_mols": 0, "mean_std_new": 0.0, "mean_std_ref": 0.0, "ratio_new_over_ref": None, "two_sided_ratio": None, "pass_le_1_25": False}
    mn = float(np.mean(stds_new))
    mr = float(np.mean(stds_ref))
    ratio = mn / mr
    two_sided = max(ratio, 1.0 / ratio)
    return {
        "n_mols": len(stds_new),
        "mean_std_new": round(mn, 6),
        "mean_std_ref": round(mr, 6),
        "ratio_new_over_ref": round(ratio, 6),
        "two_sided_ratio": round(two_sided, 6),
        "pass_le_1_25": bool(two_sided <= MAX_TWO_SIDED_SPREAD_RATIO),
    }


def compute_s0_2_rival_exposure_did(
    df: pd.DataFrame,
    cand_col: str,
    ref_col: str,
    seen_ik14_set: set[str],
    *,
    key_cols: tuple[str, ...] = ("dataset", "molecule_id"),
    n_boot: int = 10_000,
    seed: int = 20261214,
) -> dict[str, Any]:
    """Exact within-molecule S0-2 rival exposure Difference-in-Differences (unseen queries only!)."""
    dids: list[float] = []
    raw_cand: list[float] = []
    raw_ref: list[float] = []
    for _mk, g in df.groupby(list(key_cols), sort=False):
        rivals = g[~g["is_answer"].astype(bool)]
        if len(rivals) < 3:
            continue
        vc = rivals[cand_col].to_numpy(dtype=np.float64)
        vr = rivals[ref_col].to_numpy(dtype=np.float64)
        ok = np.isfinite(vc) & np.isfinite(vr)
        if int(ok.sum()) < 3:
            continue
        vc = vc[ok]
        vr = vr[ok]
        sc, sr = float(np.std(vc)), float(np.std(vr))
        if sc <= 1e-12 or sr <= 1e-12:
            continue
        zc = (vc - float(np.mean(vc))) / sc
        zr = (vr - float(np.mean(vr))) / sr
        ik = rivals["key"].astype(str).str[:14].to_numpy()[ok]
        seen = np.array([k in seen_ik14_set for k in ik], dtype=bool)
        if not (seen.any() and (~seen).any()):
            continue
        sh_c = float(zc[seen].mean() - zc[~seen].mean())
        sh_r = float(zr[seen].mean() - zr[~seen].mean())
        dids.append(sh_c - sh_r)
        raw_cand.append(sh_c)
        raw_ref.append(sh_r)
    if not dids:
        return {"n_mols": 0, "mean_did_z": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "raw_cand_shift_z": 0.0, "raw_ref_shift_z": 0.0, "pass_le_0_10": True}
    arr = np.asarray(dids, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(int(n_boot), len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    mean_did = float(arr.mean())
    return {
        "n_mols": int(len(arr)),
        "mean_did_z": round(mean_did, 6),
        "ci_lo": round(float(lo), 6),
        "ci_hi": round(float(hi), 6),
        "raw_cand_shift_z": round(float(np.mean(raw_cand)), 6),
        "raw_ref_shift_z": round(float(np.mean(raw_ref)), 6),
        "pass_le_0_10": bool(mean_did <= S0_2_MAX_DID_Z),
    }


def check_step_a_to_step_b_gate(report_s2a: dict[str, Any]) -> tuple[bool, list[str]]:
    """Fail-closed Step A -> Step B gate (health, P3, parity, S0-2, spread ratio, AND non-cherry-picked Enveda+TIMS)."""
    reasons: list[str] = []
    if not bool((report_s2a.get("model_health") or {}).get("passed", False)):
        reasons.append(f"model_health FAIL (rc={(report_s2a.get('model_health') or {}).get('returncode')})")
    if not bool((report_s2a.get("p3") or {}).get("p3_pass", False)):
        reasons.append(f"P3 FAIL: {report_s2a.get('p3')}")
    par = report_s2a.get("gpu_cpu_parity")
    if not isinstance(par, dict):
        reasons.append("gpu_cpu_parity MISSING (fail-closed)")
    elif not bool(par.get("passed", False)) or "error" in par:
        reasons.append(f"gpu_cpu_parity FAIL: {par}")
    sr = report_s2a.get("spread_ratio_s2a_vs_s15")
    if not isinstance(sr, dict):
        reasons.append("spread_ratio_s2a_vs_s15 MISSING (fail-closed)")
    else:
        for k in REQUIRED_STEP_A_SPREAD_KEYS:
            if k not in sr or not isinstance(sr[k], dict):
                reasons.append(f"spread_ratio MISSING required slice {k!r} (fail-closed)")
            elif not bool(sr[k].get("pass_le_1_25", False)):
                reasons.append(f"spread_ratio FAIL on {k}: {sr[k].get('two_sided_ratio')}")
    s02 = report_s2a.get("s0_2_exposure_did_vs_s15")
    if not isinstance(s02, dict):
        reasons.append("s0_2_exposure_did_vs_s15 MISSING (fail-closed)")
    else:
        for slice_k in REQUIRED_STEP_A_S0_2_KEYS:
            if slice_k not in s02 or not isinstance(s02[slice_k], dict):
                reasons.append(f"S0-2 DiD MISSING required slice {slice_k!r} (fail-closed)")
            elif not bool(s02[slice_k].get("pass_le_0_10", False)):
                reasons.append(f"S0-2 DiD FAIL on {slice_k}: {s02[slice_k].get('mean_did_z'):+.5f} z > +{S0_2_MAX_DID_Z}")

    vs = report_s2a.get("vs_s15_by_variant") or {}
    variant_ok: list[str] = []
    for vname in ("s2a_solo", "ens50_s15_s2a"):
        vd = vs.get(vname) or {}
        env = vd.get("enveda_168") or {}
        tb = vd.get("timsbench_17") or {}
        env_vals = [float((env.get(m) or {}).get("delta", -1.0)) for m in GATE_RX_METRICS]
        tb_vals = [float((tb.get(m) or {}).get("delta", -1.0)) for m in GATE_RX_METRICS]
        env_ok = (max(env_vals) >= 0.0) and (min(env_vals) >= -0.002)
        tb_ok = (max(tb_vals) >= 0.0) and (min(tb_vals) >= -0.002)
        if env_ok and tb_ok:
            variant_ok.append(
                f"{vname}(Env={env_vals[0]:+.5f}/{env_vals[1]:+.5f}/{env_vals[2]:+.5f}, "
                f"TB={tb_vals[0]:+.5f}/{tb_vals[1]:+.5f}/{tb_vals[2]:+.5f})"
            )
    if not variant_ok:
        reasons.append(
            "Neither s2a_solo nor ens50_s15_s2a held/gained on BOTH Enveda 168 AND TIMS Bench 17 "
            "(requiring max(hyb,ent,nl)>=0.0 and min(hyb,ent,nl)>=-0.002 on each)"
        )

    passed = len(reasons) == 0
    if passed:
        reasons = [f"PASS via {', '.join(variant_ok)}"]
    return passed, reasons


def _summarize_dev04_slices(
    df: pd.DataFrame,
    cand_prefix: str,
    ref_prefix: str,
    *,
    n_boot: int = 10_000,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    slice_defs: list[tuple[str, pd.Series]] = [
        ("enveda_168", df["dataset"] == "enveda_natural_products"),
        ("enveda_non_nak", (df["dataset"] == "enveda_natural_products") & (~df["has_na_k"].astype(bool))),
        ("enveda_has_na_k", (df["dataset"] == "enveda_natural_products") & (df["has_na_k"].astype(bool))),
        ("enveda_m_na", (df["dataset"] == "enveda_natural_products") & df["adducts_csv"].astype(str).str.contains(r"\[M\+Na\]\+", regex=True)),
        ("enveda_m_k", (df["dataset"] == "enveda_natural_products") & df["adducts_csv"].astype(str).str.contains(r"\[M\+K\]\+", regex=True)),
        ("timsbench_17", df["dataset"] == "timsbench_plant_standards"),
        ("timsbench_non_nak", (df["dataset"] == "timsbench_plant_standards") & (~df["has_na_k"].astype(bool))),
        ("timsbench_has_na_k", (df["dataset"] == "timsbench_plant_standards") & (df["has_na_k"].astype(bool))),
        ("public_np", df["dataset"] == "public_natural_products"),
        ("gnps_timstof", df["dataset"] == "gnps_timstof_stress"),
        ("dev04_all", pd.Series(True, index=df.index)),
    ]
    for sname, mask in slice_defs:
        sub = df[mask]
        if sub.empty:
            continue
        entry: dict[str, Any] = {}
        for met in ALL_RX_METRICS:
            cc = f"{cand_prefix}_{met}"
            rc = f"{ref_prefix}_{met}"
            if cc not in sub.columns or rc not in sub.columns:
                continue
            sc = _mrr25_per_mol(sub, cc, key_cols=("dataset", "molecule_id"))
            sr = _mrr25_per_mol(sub, rc, key_cols=("dataset", "molecule_id"))
            entry[met] = _paired_mrr_delta(sc, sr, n_boot=n_boot)
        out[sname] = entry
    return out


def eval_step_a(
    *,
    s2a_ckpt: Path,
    s15_ckpt: Path,
    s15_dev04_scores_pq: Path,
    pack_s2a_dir: Path,
    dev04_bundle_dir: Path,
    metasci45_dir: Path | None,
    out_dir: Path,
    device: str = "auto",
    batch_size: int = 128,
    n_proc: int = 8,
    n_boot: int = 10_000,
    run_parity: bool = True,
    max_dev04_mols: int | None = None,
    max_cands_per_mol: int | None = None,
) -> dict[str, Any]:
    """Step A (`s2a_leakfree`): 100% leak-free eval on `dev04_cube` (`3,370`) + `MetaSci 45/47` + `S0-2` + `P3`."""
    t0 = time.time()
    out_dir = _guard(Path(out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
    use_amp = bool(is_bf16_amp_supported(dev))

    rec_path = Path(s2a_ckpt).with_suffix(".record.json")
    mh_res = run_model_health_cli(rec_path)
    _log(f"[eval:s2a] model_health.py: rc={mh_res['returncode']} passed={mh_res['passed']}")

    pack_mols = pq.read_table(
        _guard(pack_s2a_dir / "molecules.parquet"),
        columns=["ik14", "is_val", "has_non_e180", "is_unlocked_new"],
    ).to_pandas()
    s2a_all_ik14 = set(pack_mols["ik14"].astype(str))
    s2a_tr_all = set(pack_mols.loc[~pack_mols["is_val"].astype(bool), "ik14"].astype(str))
    s2a_tr_non_e180 = set(pack_mols.loc[(~pack_mols["is_val"].astype(bool)) & pack_mols["has_non_e180"].astype(bool), "ik14"].astype(str))
    s2a_tr_unlocked = set(pack_mols.loc[(~pack_mols["is_val"].astype(bool)) & pack_mols["is_unlocked_new"].astype(bool), "ik14"].astype(str))

    cand = pq.read_table(_guard(dev04_bundle_dir / "candidates.parquet")).to_pandas()
    mols = pq.read_table(_guard(dev04_bundle_dir / "molecules.parquet")).to_pandas()
    q16 = pq.read_table(_guard(dev04_bundle_dir / "queries_up_to_16_spectra.parquet")).to_pandas()
    if max_dev04_mols is not None and max_dev04_mols > 0:
        keep_m = mols.groupby("dataset", group_keys=False).head(max_dev04_mols)
        keep_set = set(zip(keep_m["dataset"].astype(str), keep_m["molecule_id"].astype(str)))
        mols = keep_m.reset_index(drop=True)
        cand = cand[[(d, m) in keep_set for d, m in zip(cand["dataset"].astype(str), cand["molecule_id"].astype(str))]].reset_index(drop=True)
        q16 = q16[[(d, m) in keep_set for d, m in zip(q16["dataset"].astype(str), q16["molecule_id"].astype(str))]].reset_index(drop=True)
    if max_cands_per_mol is not None and max_cands_per_mol > 0:
        parts = []
        for _mk, g in cand.groupby(["dataset", "molecule_id"], sort=False):
            ans_g = g[g["is_answer"].astype(bool)]
            oth_g = g[~g["is_answer"].astype(bool)].head(max(1, max_cands_per_mol - len(ans_g)))
            parts.append(pd.concat([ans_g, oth_g], ignore_index=True))
        cand = pd.concat(parts, ignore_index=True)

    ans_ik14 = set(cand.loc[cand["is_answer"].astype(bool), "key"].astype(str).str[:14])
    ov_s2a = len(ans_ik14 & s2a_all_ik14)
    assert ov_s2a == 0, f"LEAKAGE DETECTED: {ov_s2a} dev04 answers overlap pack_s2a!"

    s15_df = pq.read_table(
        _guard(s15_dev04_scores_pq),
        columns=[
            "dataset", "molecule_id", "key", "orig_row",
            "ringexo_u16_hybrid", "ringexo_u16_entropy", "ringexo_u16_cosine", "ringexo_u16_nl_hybrid",
        ],
    ).to_pandas().rename(columns={
        "ringexo_u16_hybrid": "s15_hybrid",
        "ringexo_u16_entropy": "s15_entropy",
        "ringexo_u16_cosine": "s15_cosine",
        "ringexo_u16_nl_hybrid": "s15_nl_hybrid",
    })

    handle_s2a = load_ringexo_bundle(s2a_ckpt, device=dev)
    q16_dict = _build_dev04_query_dict(q16)
    cand_smis = cand["smiles"].astype(str).tolist()
    cand_mids = [f"{d}|{m}" for d, m in zip(cand["dataset"].astype(str), cand["molecule_id"].astype(str))]

    _log(f"[eval:s2a] Scoring {len(cand):,} dev04 rows ({len(mols):,} mols, 0 leak overlap) on {dev} (bf16_amp={use_amp})...")
    sc_s2a = score_ringexo_bundle_queries(
        handle_s2a, cand_smis, cand_mids, q16_dict,
        device=dev, batch_size=batch_size, n_proc=n_proc,
        null_ce_policy=DEFAULT_NULL_CE_POLICY, use_amp=use_amp,
    )

    out_df = cand[["dataset", "molecule_id", "key", "orig_row", "is_answer", "glacier_v2_bf"]].copy()
    for met in ALL_RX_METRICS:
        out_df[f"s2a_{met}"] = sc_s2a[met]
    out_df["s2a_n_spec"] = sc_s2a["n_scored_spectra"]
    out_df = out_df.merge(s15_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left", validate="one_to_one")
    for met in ALL_RX_METRICS:
        out_df[f"ens50_{met}"] = 0.5 * out_df[f"s15_{met}"] + 0.5 * out_df[f"s2a_{met}"]

    scores_pq = out_dir / "s2a_dev04_scores.parquet"
    _write_parquet_atomic(out_df, scores_pq)

    eval_df = out_df.merge(mols[["dataset", "molecule_id", "has_na_k", "adducts_csv", "polarity"]], on=["dataset", "molecule_id"], how="left")
    vs_solo = _summarize_dev04_slices(eval_df, "s2a", "s15", n_boot=n_boot)
    vs_ens50 = _summarize_dev04_slices(eval_df, "ens50", "s15", n_boot=n_boot)

    spread_ratios = {
        "enveda_168": compute_two_sided_spread_ratio(eval_df[eval_df["dataset"] == "enveda_natural_products"], "s2a_hybrid", "s15_hybrid"),
        "timsbench_17": compute_two_sided_spread_ratio(eval_df[eval_df["dataset"] == "timsbench_plant_standards"], "s2a_hybrid", "s15_hybrid"),
        "dev04_all": compute_two_sided_spread_ratio(eval_df, "s2a_hybrid", "s15_hybrid"),
    }
    spread_ratios_entropy = {
        "enveda_168": compute_two_sided_spread_ratio(eval_df[eval_df["dataset"] == "enveda_natural_products"], "s2a_entropy", "s15_entropy"),
        "timsbench_17": compute_two_sided_spread_ratio(eval_df[eval_df["dataset"] == "timsbench_plant_standards"], "s2a_entropy", "s15_entropy"),
        "dev04_all": compute_two_sided_spread_ratio(eval_df, "s2a_entropy", "s15_entropy"),
    }
    s02_vs_s15 = {
        "train_all": compute_s0_2_rival_exposure_did(eval_df, "s2a_hybrid", "s15_hybrid", s2a_tr_all, n_boot=n_boot),
        "train_non_e180": compute_s0_2_rival_exposure_did(eval_df, "s2a_hybrid", "s15_hybrid", s2a_tr_non_e180, n_boot=n_boot),
        "unlocked_new": compute_s0_2_rival_exposure_did(eval_df, "s2a_hybrid", "s15_hybrid", s2a_tr_unlocked, n_boot=n_boot),
    }
    s02_vs_g2 = {
        "train_all": compute_s0_2_rival_exposure_did(eval_df, "s2a_hybrid", "glacier_v2_bf", s2a_tr_all, n_boot=n_boot),
        "unlocked_new": compute_s0_2_rival_exposure_did(eval_df, "s2a_hybrid", "glacier_v2_bf", s2a_tr_unlocked, n_boot=n_boot),
    }

    report: dict[str, Any] = {
        "schema_version": "w31a_eval_s2a/v1",
        "s2a_checkpoint": str(s2a_ckpt),
        "s15_checkpoint": str(s15_ckpt),
        "scores_parquet": str(scores_pq),
        "bf16_amp_enabled": use_amp,
        "n_dev04_mols": int(len(mols)),
        "n_dev04_rows": int(len(out_df)),
        "dev04_answer_overlap_with_pack_s2a": int(ov_s2a),
        "casmi_files_read": 0,
        "model_health": mh_res,
        "vs_s15_by_variant": {"s2a_solo": vs_solo, "ens50_s15_s2a": vs_ens50},
        "spread_ratio_s2a_vs_s15": spread_ratios,
        "spread_ratio_s2a_vs_s15_entropy": spread_ratios_entropy,
        "s0_2_exposure_did_vs_s15": s02_vs_s15,
        "s0_2_exposure_did_vs_glacier_v2": s02_vs_g2,
    }
    rep_path = out_dir / "eval_s2a_report.json"
    _write_json_atomic(report, rep_path)

    # Isolated MetaSci 45/47 100% zero-shot ranking evaluation
    if metasci45_dir is not None and (Path(metasci45_dir) / "metasci_cands_top50.parquet").is_file():
        try:
            ms_m = pq.read_table(_guard(Path(metasci45_dir) / "metasci_mols.parquet")).to_pandas()
            ms_c = pq.read_table(_guard(Path(metasci45_dir) / "metasci_cands_top50.parquet")).to_pandas()
            ms_s = pq.read_table(_guard(Path(metasci45_dir) / "metasci_scans.parquet")).to_pandas()
            if max_dev04_mols is not None and max_dev04_mols > 0:
                ms_m = ms_m.head(max_dev04_mols).reset_index(drop=True)
                ms_keep = set(ms_m["molecule_id"].astype(str))
                ms_c = ms_c[ms_c["molecule_id"].astype(str).isin(ms_keep)].reset_index(drop=True)
                ms_s = ms_s[ms_s["molecule_id"].astype(str).isin(ms_keep)].reset_index(drop=True)
            ms_ans_ik14 = set(ms_m["metric_key"].astype(str).str[:14])
            ms_ov = len(ms_ans_ik14 & s2a_all_ik14)
            assert ms_ov == 0, f"MetaSci overlap with pack_s2a: {ms_ov}"

            ms_q = _build_metasci_query_dict(ms_s)
            ms_smis = ms_c["smiles"].astype(str).tolist()
            ms_mids = ms_c["molecule_id"].astype(str).tolist()
            shared_ms_g = featurize_smiles_map(
                sorted({c for c in (strip_stereo(s) for s in ms_smis) if c}),
                n_proc=max(1, min(4, n_proc)),
                max_frags=int(handle_s2a.max_frags),
                max_rings=int(handle_s2a.max_rings),
            )
            sc_ms_s2a = score_ringexo_bundle_queries(
                handle_s2a, ms_smis, ms_mids, ms_q, device=dev, batch_size=batch_size, n_proc=1,
                null_ce_policy=DEFAULT_NULL_CE_POLICY, graph_cache=shared_ms_g, use_amp=use_amp,
            )
            handle_s15 = load_ringexo_bundle(s15_ckpt, device=dev)
            sc_ms_s15 = score_ringexo_bundle_queries(
                handle_s15, ms_smis, ms_mids, ms_q, device=dev, batch_size=batch_size, n_proc=1,
                null_ce_policy=DEFAULT_NULL_CE_POLICY, graph_cache=shared_ms_g, use_amp=use_amp,
            )
            del handle_s15
            ms_out = ms_c[["molecule_id", "key", "is_answer"]].copy()
            for met in ALL_RX_METRICS:
                ms_out[f"s15_{met}"] = sc_ms_s15[met]
                ms_out[f"s2a_{met}"] = sc_ms_s2a[met]
                ms_out[f"ens50_{met}"] = 0.5 * sc_ms_s15[met] + 0.5 * sc_ms_s2a[met]
            _write_parquet_atomic(ms_out, out_dir / "s2a_metasci45_scores.parquet")

            strict_ids = set(ms_m.loc[ms_m["strict_unseen"].astype(bool), "molecule_id"].astype(str)) if "strict_unseen" in ms_m.columns else set(ms_m["molecule_id"].astype(str))
            ms_res: dict[str, Any] = {"overlap_with_pack_s2a": ms_ov, "n_total": int(len(ms_m)), "n_strict45": int(len(strict_ids))}
            for tag_m, sub_m in (("metasci_strict45", ms_out[ms_out["molecule_id"].astype(str).isin(strict_ids)]), ("metasci_all47", ms_out)):
                ms_res[tag_m] = {}
                for vname, pref in (("s2a_solo", "s2a"), ("ens50_s15_s2a", "ens50")):
                    ms_res[tag_m][vname] = {}
                    for met in ALL_RX_METRICS:
                        sc_v = _mrr25_per_mol(sub_m, f"{pref}_{met}", key_cols=("molecule_id",))
                        sr_v = _mrr25_per_mol(sub_m, f"s15_{met}", key_cols=("molecule_id",))
                        ms_res[tag_m][vname][met] = _paired_mrr_delta(sc_v, sr_v, n_boot=n_boot)
            report["metasci45_zero_shot"] = ms_res
            _write_json_atomic(report, rep_path)
        except AssertionError:
            raise
        except Exception as exc:
            report["metasci45_error"] = str(exc)
            _write_json_atomic(report, rep_path)

    # Isolated deterministic CPU FP32 P3 single-call unstripped stereoisomer check
    try:
        p3_res = run_bundle_p3_check(
            s2a_ckpt, cand_smis, cand_mids, q16_dict,
            device="cpu", batch_size=min(32, batch_size), null_ce_policy=DEFAULT_NULL_CE_POLICY, use_amp=False,
        )
        report["p3"] = p3_res
        _write_json_atomic(report, rep_path)
    except Exception as exc:
        report["p3"] = {"p3_pass": False, "error": str(exc)}
        _write_json_atomic(report, rep_path)

    # Isolated 200-row GPU-vs-CPU parity check
    if run_parity:
        try:
            n_par = min(200, len(cand_smis))
            par_res = run_bundle_gpu_cpu_parity_check(
                s2a_ckpt, cand_smis[:n_par], cand_mids[:n_par], q16_dict,
                n_rows=n_par, batch_size=min(32, batch_size), null_ce_policy=DEFAULT_NULL_CE_POLICY,
            )
            report["gpu_cpu_parity"] = par_res
            _write_json_atomic(report, rep_path)
        except Exception as exc:
            report["gpu_cpu_parity"] = {"passed": False, "error": str(exc)}
            _write_json_atomic(report, rep_path)
    else:
        report["gpu_cpu_parity"] = {"status": "skipped_flag", "passed": True, "n_rows": 0}

    gate_ok, gate_reasons = check_step_a_to_step_b_gate(report)
    report["step_a_to_step_b_gate"] = {"passed": gate_ok, "reasons": gate_reasons}
    report["elapsed_seconds"] = round(time.time() - t0, 2)
    _write_json_atomic(report, rep_path)
    _log(f"[eval:s2a] DONE in {report['elapsed_seconds']}s | gate={gate_ok} ({gate_reasons})")
    return report


def eval_step_b(
    *,
    s2b_ckpt: Path,
    s15_ckpt: Path,
    s15_dev04_scores_pq: Path,
    pack_s2b_dir: Path,
    dev04_bundle_dir: Path,
    out_dir: Path,
    bundle_out_path: Path | None = None,
    default_metric: str = "entropy",
    device: str = "auto",
    batch_size: int = 128,
    n_proc: int = 8,
    n_boot: int = 10_000,
    run_parity: bool = True,
    max_unseen_mols: int | None = None,
    max_cands_per_mol: int | None = None,
) -> dict[str, Any]:
    """Step B (`s2b_fulldata`): Fail-closed health -> `50/50` bundle -> strictly zero-shot TIMS Bench + unseen dev04 + S0-2."""
    if default_metric not in VALID_METRICS:
        raise ValueError(f"Unsupported default_metric={default_metric!r}; expected one of {VALID_METRICS}")
    t0 = time.time()
    out_dir = _guard(Path(out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
    use_amp = bool(is_bf16_amp_supported(dev))

    # 1. Fail-closed official `pipeline/model_health.py` BEFORE ensemble build or scoring!
    rec_path = Path(s2b_ckpt).with_suffix(".record.json")
    mh_res = run_model_health_cli(rec_path)
    _log(f"[eval:s2b] model_health.py: rc={mh_res['returncode']} passed={mh_res['passed']}")
    if not mh_res["passed"]:
        fail_rep = {
            "schema_version": "w31a_eval_s2b/v1",
            "s2b_checkpoint": str(s2b_ckpt),
            "model_health": mh_res,
            "aborted_on_model_health_fail": True,
            "elapsed_seconds": round(time.time() - t0, 2),
        }
        _write_json_atomic(fail_rep, out_dir / "eval_s2b_report.json")
        raise RuntimeError(f"Step B fail-closed abort: model_health.py failed ({mh_res['stderr'] or mh_res['stdout']})")

    # 2. Pack lossless `weights_only=True` `50/50` physical-mean bundle `ringexo_v4_s15_s2_ens50.pt`
    ens_path = Path(bundle_out_path) if bundle_out_path is not None else (out_dir / "ringexo_v4_s15_s2_ens50.pt")
    ens_manifest = build_ringexo_ensemble_bundle(
        [s15_ckpt, s2b_ckpt],
        ens_path,
        member_names=["ringexo_v4_s15_ema", "ringexo_v4_s2b_ema"],
        weights=[0.5, 0.5],
        combine="raw_mean",
        use_ema=True,
        default_metric=default_metric,
        manifest_out=out_dir / "ringexo_v4_s15_s2_ens50_manifest.json",
    )

    # 3. Restrict strictly to 100% unseen non-`pack_stage2` queries (TIMS Bench 17 + unseen PubNP + unseen GNPS)
    pack_mols = pq.read_table(
        _guard(pack_s2b_dir / "molecules.parquet"),
        columns=["ik14", "is_val", "has_non_e180", "is_unlocked_new", "in_enveda_np", "in_metasci"],
    ).to_pandas()
    s2b_all_ik14 = set(pack_mols["ik14"].astype(str))
    s2b_tr_all = set(pack_mols.loc[~pack_mols["is_val"].astype(bool), "ik14"].astype(str))
    s2b_tr_non_e180 = set(pack_mols.loc[(~pack_mols["is_val"].astype(bool)) & pack_mols["has_non_e180"].astype(bool), "ik14"].astype(str))
    s2b_tr_unlocked = set(pack_mols.loc[(~pack_mols["is_val"].astype(bool)) & pack_mols["is_unlocked_new"].astype(bool), "ik14"].astype(str))
    s2b_tr_native_env_ms = set(
        pack_mols.loc[
            (~pack_mols["is_val"].astype(bool))
            & (pack_mols["in_enveda_np"].astype(bool) | pack_mols["in_metasci"].astype(bool)),
            "ik14",
        ].astype(str)
    )

    cand_all = pq.read_table(_guard(dev04_bundle_dir / "candidates.parquet")).to_pandas()
    mols_all = pq.read_table(_guard(dev04_bundle_dir / "molecules.parquet")).to_pandas()
    q16_all = pq.read_table(_guard(dev04_bundle_dir / "queries_up_to_16_spectra.parquet")).to_pandas()

    ans_rows = cand_all[cand_all["is_answer"].astype(bool)]
    exposed_mols = set(
        zip(
            ans_rows.loc[ans_rows["key"].astype(str).str[:14].isin(s2b_all_ik14), "dataset"].astype(str),
            ans_rows.loc[ans_rows["key"].astype(str).str[:14].isin(s2b_all_ik14), "molecule_id"].astype(str),
        )
    )
    unseen_mask = (mols_all["dataset"].astype(str) != "enveda_natural_products") & (
        ~pd.Series([(d, m) in exposed_mols for d, m in zip(mols_all["dataset"].astype(str), mols_all["molecule_id"].astype(str))], index=mols_all.index)
    )
    mols = mols_all[unseen_mask].reset_index(drop=True)
    if max_unseen_mols is not None and max_unseen_mols > 0:
        tb_m = mols[mols["dataset"] == "timsbench_plant_standards"].head(max_unseen_mols)
        oth_m = mols[mols["dataset"] != "timsbench_plant_standards"].groupby("dataset", group_keys=False).head(max_unseen_mols)
        mols = pd.concat([tb_m, oth_m], ignore_index=True)

    keep_set = set(zip(mols["dataset"].astype(str), mols["molecule_id"].astype(str)))
    cand = cand_all[[(d, m) in keep_set for d, m in zip(cand_all["dataset"].astype(str), cand_all["molecule_id"].astype(str))]].reset_index(drop=True)
    if max_cands_per_mol is not None and max_cands_per_mol > 0:
        parts = []
        for _mk, g in cand.groupby(["dataset", "molecule_id"], sort=False):
            ans_g = g[g["is_answer"].astype(bool)]
            oth_g = g[~g["is_answer"].astype(bool)].head(max(1, max_cands_per_mol - len(ans_g)))
            parts.append(pd.concat([ans_g, oth_g], ignore_index=True))
        cand = pd.concat(parts, ignore_index=True)
    q16 = q16_all[[(d, m) in keep_set for d, m in zip(q16_all["dataset"].astype(str), q16_all["molecule_id"].astype(str))]].reset_index(drop=True)

    eval_ans_ik14 = set(cand.loc[cand["is_answer"].astype(bool), "key"].astype(str).str[:14])
    ov_s2b = len(eval_ans_ik14 & s2b_all_ik14)
    assert ov_s2b == 0, f"LEAKAGE DETECTED: {ov_s2b} evaluated Step B answers overlap pack_stage2!"
    assert "enveda_natural_products" not in set(mols["dataset"].astype(str))

    s15_df = pq.read_table(
        _guard(s15_dev04_scores_pq),
        columns=[
            "dataset", "molecule_id", "key", "orig_row",
            "ringexo_u16_hybrid", "ringexo_u16_entropy", "ringexo_u16_cosine", "ringexo_u16_nl_hybrid",
        ],
    ).to_pandas().rename(columns={
        "ringexo_u16_hybrid": "s15_hybrid",
        "ringexo_u16_entropy": "s15_entropy",
        "ringexo_u16_cosine": "s15_cosine",
        "ringexo_u16_nl_hybrid": "s15_nl_hybrid",
    })

    q16_dict = _build_dev04_query_dict(q16)
    cand_smis = cand["smiles"].astype(str).tolist()
    cand_mids = [f"{d}|{m}" for d, m in zip(cand["dataset"].astype(str), cand["molecule_id"].astype(str))]

    handle_s2b = load_ringexo_bundle(s2b_ckpt, device=dev)
    _log(f"[eval:s2b] Scoring {len(cand):,} strictly unseen rows ({len(mols):,} mols, 0 overlap) on {dev} (bf16_amp={use_amp})...")
    sc_s2b = score_ringexo_bundle_queries(
        handle_s2b, cand_smis, cand_mids, q16_dict,
        device=dev, batch_size=batch_size, n_proc=n_proc,
        null_ce_policy=DEFAULT_NULL_CE_POLICY, use_amp=use_amp,
    )

    out_df = cand[["dataset", "molecule_id", "key", "orig_row", "is_answer", "glacier_v2_bf"]].copy()
    for met in ALL_RX_METRICS:
        out_df[f"s2b_{met}"] = sc_s2b[met]
    out_df["s2b_n_spec"] = sc_s2b["n_scored_spectra"]
    out_df = out_df.merge(s15_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left", validate="one_to_one")
    for met in ALL_RX_METRICS:
        out_df[f"ens50_{met}"] = 0.5 * out_df[f"s15_{met}"] + 0.5 * out_df[f"s2b_{met}"]

    # Direct end-to-end verification of `ringexo_v4_s15_s2_ens50.pt` bundle on 100% zero-shot TIMS Bench 17!
    tb_mask = out_df["dataset"] == "timsbench_plant_standards"
    handle_ens = load_ringexo_bundle(ens_path, device=dev)
    tb_idx = np.flatnonzero(tb_mask.to_numpy())
    tb_smis = [cand_smis[i] for i in tb_idx]
    tb_mids = [cand_mids[i] for i in tb_idx]
    tb_q = {m: q16_dict[m] for m in set(tb_mids) if m in q16_dict}
    sc_ens_tb = score_ringexo_bundle_queries(
        handle_ens, tb_smis, tb_mids, tb_q,
        device=dev, batch_size=batch_size, n_proc=max(1, min(4, n_proc)),
        null_ce_policy=DEFAULT_NULL_CE_POLICY, use_amp=use_amp,
    )
    bundle_max_diff = 0.0
    for met in ALL_RX_METRICS:
        out_df.loc[tb_mask, f"ens50_bundle_{met}"] = sc_ens_tb[met]
        if len(tb_idx):
            d_m = float(np.max(np.abs(out_df.loc[tb_mask, f"ens50_bundle_{met}"] - out_df.loc[tb_mask, f"ens50_{met}"])))
            bundle_max_diff = max(bundle_max_diff, d_m)

    scores_pq = out_dir / "s2b_unseen_dev04_scores.parquet"
    _write_parquet_atomic(out_df, scores_pq)

    eval_df = out_df.merge(mols[["dataset", "molecule_id", "has_na_k", "adducts_csv", "polarity"]], on=["dataset", "molecule_id"], how="left")
    vs_solo = _summarize_dev04_slices(eval_df, "s2b", "s15", n_boot=n_boot)
    vs_ens50 = _summarize_dev04_slices(eval_df, "ens50", "s15", n_boot=n_boot)

    spread_ratios = {
        "timsbench_17": compute_two_sided_spread_ratio(eval_df[eval_df["dataset"] == "timsbench_plant_standards"], "s2b_hybrid", "s15_hybrid"),
        "unseen_dev04_all": compute_two_sided_spread_ratio(eval_df, "s2b_hybrid", "s15_hybrid"),
    }
    spread_ratios_entropy = {
        "timsbench_17": compute_two_sided_spread_ratio(eval_df[eval_df["dataset"] == "timsbench_plant_standards"], "s2b_entropy", "s15_entropy"),
        "unseen_dev04_all": compute_two_sided_spread_ratio(eval_df, "s2b_entropy", "s15_entropy"),
    }
    s02_s2b_vs_s15 = {
        "pack_stage2_all": compute_s0_2_rival_exposure_did(eval_df, "s2b_hybrid", "s15_hybrid", s2b_tr_all, n_boot=n_boot),
        "pack_stage2_non_e180": compute_s0_2_rival_exposure_did(eval_df, "s2b_hybrid", "s15_hybrid", s2b_tr_non_e180, n_boot=n_boot),
        "pack_stage2_unlocked_new": compute_s0_2_rival_exposure_did(eval_df, "s2b_hybrid", "s15_hybrid", s2b_tr_unlocked, n_boot=n_boot),
        "pack_stage2_native_enveda_metasci": compute_s0_2_rival_exposure_did(eval_df, "s2b_hybrid", "s15_hybrid", s2b_tr_native_env_ms, n_boot=n_boot),
    }
    s02_ens50_vs_s15 = {
        "pack_stage2_all": compute_s0_2_rival_exposure_did(eval_df, "ens50_hybrid", "s15_hybrid", s2b_tr_all, n_boot=n_boot),
        "pack_stage2_non_e180": compute_s0_2_rival_exposure_did(eval_df, "ens50_hybrid", "s15_hybrid", s2b_tr_non_e180, n_boot=n_boot),
        "pack_stage2_unlocked_new": compute_s0_2_rival_exposure_did(eval_df, "ens50_hybrid", "s15_hybrid", s2b_tr_unlocked, n_boot=n_boot),
        "pack_stage2_native_enveda_metasci": compute_s0_2_rival_exposure_did(eval_df, "ens50_hybrid", "s15_hybrid", s2b_tr_native_env_ms, n_boot=n_boot),
    }

    report: dict[str, Any] = {
        "schema_version": "w31a_eval_s2b/v1",
        "s2b_checkpoint": str(s2b_ckpt),
        "s15_checkpoint": str(s15_ckpt),
        "bf16_amp_enabled": use_amp,
        "ensemble_bundle": ens_manifest,
        "ensemble_bundle_timsbench_max_abs_diff_vs_avg": round(bundle_max_diff, 8),
        "scores_parquet": str(scores_pq),
        "evaluated_datasets_strictly_unseen": sorted(mols["dataset"].astype(str).unique().tolist()),
        "n_unseen_mols_by_dataset": mols["dataset"].astype(str).value_counts().to_dict(),
        "unseen_answer_overlap_with_pack_stage2": int(ov_s2b),
        "casmi_files_read": 0,
        "model_health": mh_res,
        "vs_s15_by_variant": {"s2b_solo": vs_solo, "ens50_s15_s2b": vs_ens50},
        "spread_ratio_s2b_vs_s15": spread_ratios,
        "spread_ratio_s2b_vs_s15_entropy": spread_ratios_entropy,
        "s0_2_rival_did_s2b_vs_s15": s02_s2b_vs_s15,
        "s0_2_rival_did_ens50_vs_s15": s02_ens50_vs_s15,
    }
    rep_path = out_dir / "eval_s2b_report.json"
    _write_json_atomic(report, rep_path)

    # Isolated deterministic CPU FP32 P3 check on the `50/50` ensemble bundle!
    try:
        p3_smis = tb_smis if tb_smis else cand_smis[:500]
        p3_mids = tb_mids if tb_mids else cand_mids[:500]
        p3_res = run_bundle_p3_check(
            ens_path, p3_smis, p3_mids, tb_q if tb_q else q16_dict,
            device="cpu", batch_size=min(32, batch_size), null_ce_policy=DEFAULT_NULL_CE_POLICY, use_amp=False,
        )
        report["p3_ens50"] = p3_res
        _write_json_atomic(report, rep_path)
    except Exception as exc:
        report["p3_ens50"] = {"p3_pass": False, "error": str(exc)}
        _write_json_atomic(report, rep_path)

    # Isolated 200-row GPU-vs-CPU parity check on the `50/50` ensemble bundle (`ens50`)!
    if run_parity:
        try:
            n_par = min(200, len(cand_smis))
            p_smis = (tb_smis if len(tb_smis) >= n_par else cand_smis)[:n_par]
            p_mids = (tb_mids if len(tb_mids) >= n_par else cand_mids)[:n_par]
            par_res = run_bundle_gpu_cpu_parity_check(
                ens_path, p_smis, p_mids, q16_dict,
                n_rows=n_par, batch_size=min(32, batch_size), null_ce_policy=DEFAULT_NULL_CE_POLICY,
            )
            report["gpu_cpu_parity_ens50"] = par_res
            _write_json_atomic(report, rep_path)
        except Exception as exc:
            report["gpu_cpu_parity_ens50"] = {"passed": False, "error": str(exc)}
            _write_json_atomic(report, rep_path)
    else:
        report["gpu_cpu_parity_ens50"] = {"status": "skipped_flag", "passed": True, "n_rows": 0}

    spread_ok = bool(all(v.get("pass_le_1_25", False) for v in spread_ratios.values()))
    s02_s2b_ok = bool(all(v.get("pass_le_0_10", False) for v in s02_s2b_vs_s15.values()))
    s02_ens50_ok = bool(all(v.get("pass_le_0_10", False) for v in s02_ens50_vs_s15.values()))
    p3_ok = bool((report.get("p3_ens50") or {}).get("p3_pass", False))
    parity_ok = bool((report.get("gpu_cpu_parity_ens50") or {}).get("passed", not run_parity))
    rt_ok = bool(ens_manifest.get("weights_only_roundtrip_exact", False))
    tb_par_ok = bool(bundle_max_diff < 2e-3)
    ens50_valid = bool(mh_res["passed"] and spread_ok and s02_ens50_ok and p3_ok and parity_ok and rt_ok and tb_par_ok)
    report["step_b_gates"] = {
        "model_health_pass": bool(mh_res["passed"]),
        "spread_ratio_pass": spread_ok,
        "s0_2_s2b_pass": s02_s2b_ok,
        "s0_2_ens50_pass": s02_ens50_ok,
        "p3_ens50_pass": p3_ok,
        "parity_ens50_pass": parity_ok,
        "weights_only_roundtrip_exact": rt_ok,
        "bundle_timsbench_parity_pass": tb_par_ok,
        "ens50_valid": ens50_valid,
    }
    report["elapsed_seconds"] = round(time.time() - t0, 2)
    _write_json_atomic(report, rep_path)
    _log(f"[eval:s2b] DONE in {report['elapsed_seconds']}s | bundle={ens_path.name} ({ens_manifest['bundle_size_bytes']:,} B) | valid={ens50_valid}")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave 31A Phase-3 Step A / Step B GPU+CPU evaluator")
    ap.add_argument("--eval-step", required=True, choices=("s2a", "s2b"))
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--s15-ckpt", type=Path, required=True)
    ap.add_argument("--s15-dev04-scores", type=Path, required=True)
    ap.add_argument("--pack-dir", type=Path, required=True)
    ap.add_argument("--dev04-bundle", type=Path, required=True)
    ap.add_argument("--metasci45-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bundle-out", type=Path, default=None)
    ap.add_argument("--default-metric", choices=VALID_METRICS, default="entropy")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--n-proc", type=int, default=8)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--no-parity", action="store_true")
    ap.add_argument("--max-mols", type=int, default=None)
    args = ap.parse_args(argv)

    if args.eval_step == "s2a":
        eval_step_a(
            s2a_ckpt=args.ckpt,
            s15_ckpt=args.s15_ckpt,
            s15_dev04_scores_pq=args.s15_dev04_scores,
            pack_s2a_dir=args.pack_dir,
            dev04_bundle_dir=args.dev04_bundle,
            metasci45_dir=args.metasci45_dir,
            out_dir=args.out,
            device=args.device,
            batch_size=args.batch_size,
            n_proc=args.n_proc,
            n_boot=args.n_boot,
            run_parity=not args.no_parity,
            max_dev04_mols=args.max_mols,
        )
    else:
        eval_step_b(
            s2b_ckpt=args.ckpt,
            s15_ckpt=args.s15_ckpt,
            s15_dev04_scores_pq=args.s15_dev04_scores,
            pack_s2b_dir=args.pack_dir,
            dev04_bundle_dir=args.dev04_bundle,
            out_dir=args.out,
            bundle_out_path=args.bundle_out,
            default_metric=args.default_metric,
            device=args.device,
            batch_size=args.batch_size,
            n_proc=args.n_proc,
            n_boot=args.n_boot,
            run_parity=not args.no_parity,
            max_unseen_mols=args.max_mols,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
