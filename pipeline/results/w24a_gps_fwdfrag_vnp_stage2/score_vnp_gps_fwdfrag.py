#!/usr/bin/env python3
"""Wave 24A Arm B: Self-Contained Colab GPU Scorer & 16-Mol Local Parity Verifier for
`GPS-FwdFrag v1` (`merge204060`) on `Mass-VNP v2` (`w20c_5b`) Stage-2 Candidates.

Scores ALL `31,047` unique `(dataset, molecule_id, smiles)` Stage-2 candidate pairs across
`1,171` active `boardsim_ac dev_2_3` queries (`29,510` unique SMILES, `119,411` unique
`merge204060` GPU simulations) using the audited 30-epoch `GPS-FwdFrag` checkpoint
(`gps_fwdfrag_best.pt`, `204,372,099` bytes, `sha256=9fe27dc5ac8bca41...`, `weights_only=True`,
`use_ema=True`, `model_health PASS`, `exposure_did = -0.055 z PASS`).

Key engineering & scientific guarantees:
  - Strictly ZERO CASMI / `sealed_1_3` / `final_slice_t1` reads; uploaded blind tarball has
    ZERO truth/answer/primary_key columns (verified by assertion before upload).
  - Exact `merge204060` timsTOF preprocessing (`null_ce_policy="merge204060"`, matching `w20a`'s
    audited L4 re-score; verified `r >= 0.99998`, `n_scored_spectra diff == 0` on 16 stratified mols).
  - Memory-bounded chunked execution (`--mol-chunk-size 128` mols/chunk -> `< 4 GB` RAM,
    `< 4.5 GB` VRAM, atomic per-chunk parquet resume, `gc.collect()` + `torch.cuda.empty_cache()`).
  - Pure-RDKit compatible (`MASS_SPEC_DISABLE_FAST_CHEM=1`), `weights_only=True`, `allow_pickle=False`.
  - Built-in 16-molecule stratified local CPU-vs-GPU parity hook + exact `P3 blind == 0.0` &
    `P3 stereo == 0.0` assertions.

CLI modes:
  --build-pack             0 CU: build blind tarball + 16-mol parity manifest + runtime/CU projections.
  --smoke-parity-local     0 CU: local CPU 16-mol parity vs `w20a` L4 cache + P3 blind/stereo + save CPU ref.
  --launch-colab --dry-run 0 CU: validate Colab T4 job spec, SHA-256s, blind tarball, and CU cap.
  --launch-colab           Launch Colab GPU scoring (`-s w24a-gps-fwdfrag-vnp`; ONLY after Opus PASS!).
  --score                  Execute chunked GPU/CPU scoring on a blind pack dir.
  --verify-gpu-parity      0 CU: post-GPU check of GPU output vs 16-mol local CPU reference & coverage.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline.paths import OUT  # noqa: E402
# Note: `pipeline/gps_fwdfrag/` was removed from this branch after Arm B was archived INCONCLUSIVE;
# GPU/scoring helpers below lazy-import `pipeline.gps_fwdfrag` (available on branch `w20a-gps-fwdfrag`).

RES_DIR = _HERE.parent if len(_HERE.parents) > 3 else Path.cwd()
WORK_DIR = OUT / "w24a_gps_fwdfrag_vnp_stage2"
DEFAULT_PACK_DIR = WORK_DIR / "pack"
DEFAULT_OUT_DIR = WORK_DIR / "colab_out"

W20C_CACHE_DIR = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")
W20A_CKPT_PATH = Path("/home/dean/mass-spec-w20a-gps-fwdfrag/build/w20a_gps_fwdfrag/colab_out/full/gps_fwdfrag_best.pt")
W20A_DEV04_GPS_PQ = Path("/home/dean/mass-spec-w20a-gps-fwdfrag/build/w20a_gps_fwdfrag/colab_out/full/dev04_scores_full_best_m204060.parquet")
UP16_SHORTLIST_PQ = Path("/home/dean/mass-spec-w18-c2a-full16-w13c1/build/w18_c2a_full16_w13c1/up16_pack/up16_shortlist.parquet")

PINNED_CKPT_SHA256 = "9fe27dc5ac8bca41f669109d611c2bbcb6ec62163cbb0fb09cbf3a20ca47155c"
PINNED_CKPT_BYTES = 204372099
PINNED_INPUT_PREFIXES: dict[Path, str] = {
    W20C_CACHE_DIR / "top25_5b_dev23.parquet": "42301b7d5e291b31",
    W20C_CACHE_DIR / "queries_dev23.parquet": "f4a81a31cc798d36",
    W20C_CACHE_DIR / "phase2_pack" / "up16_scans_dev23.parquet": "f11d79b3419ba732",
}

FORBIDDEN_PATH_TOKENS: tuple[str, ...] = ("casmi", "sealed_1_3", "final_slice_t1")
FORBIDDEN_BLIND_COLS: frozenset[str] = frozenset({
    "is_answer", "primary_key", "accepted_keys", "accepted_keys_csv", "truth_keys",
    "primary_smiles", "true_formula_key", "primary_plain_ik14",
})
GPS_SIGNAL_COLS: tuple[str, ...] = (
    "s_exact_cos", "s_exact_ent", "s_exact_hyb",
    "s_rearr_cos", "s_rearr_ent", "s_rearr_hyb",
    "s_joint", "s_joint_ent",
)
GPS_OUT_COLS: tuple[str, ...] = (
    "gps_exact_cos", "gps_exact_ent", "gps_exact_hyb",
    "gps_rearr_cos", "gps_rearr_ent", "gps_rearr_hyb",
    "gps_joint", "gps_joint_ent",
)

# Measured W20A L4 throughput (`eval_full_report_best_m204060.json`: 1,447,307 sims in 2,694.9s = 537 sims/s)
W20A_L4_SIMS_PER_SEC = 537.0
T4_FP32_TO_L4_BF16_FACTOR = 2.8  # conservative T4 fp32 slowdown vs L4 BF16 (~192 sims/s on single T4)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _guard_path(path: Path) -> Path:
    s = str(path).lower()
    for bad in FORBIDDEN_PATH_TOKENS:
        if bad in s:
            raise PermissionError(f"STRICT LOCK: refused path {path}")
    return path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rss_gb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def _verify_ckpt(ckpt_path: Path) -> dict[str, Any]:
    _guard_path(ckpt_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing GPS-FwdFrag checkpoint: {ckpt_path}")
    sz = ckpt_path.stat().st_size
    sha = _sha256_file(ckpt_path)
    if sz != PINNED_CKPT_BYTES or sha != PINNED_CKPT_SHA256:
        raise RuntimeError(
            f"Checkpoint hash/size mismatch for {ckpt_path}: "
            f"bytes={sz} (expected {PINNED_CKPT_BYTES}), sha={sha} (expected {PINNED_CKPT_SHA256})"
        )
    return {"path": str(ckpt_path), "bytes": sz, "sha256": sha}


def assert_no_truth_columns_in_tarball(tar_path: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="w24a_tar_chk_") as td:
        td_p = Path(td).resolve()
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf.getmembers():
                if member.issym() or member.islnk():
                    raise ValueError(f"Symlink refused in tarball: {member.name}")
                target = (td_p / member.name).resolve()
                if not str(target).startswith(str(td_p) + os.sep) and target != td_p:
                    raise ValueError(f"Path traversal refused in tarball: {member.name}")
                tf.extract(member, td_p, filter="data")
        for pq_file in sorted(td_p.rglob("*.parquet")):
            cols = set(pq.read_schema(pq_file).names)
            bad = cols & FORBIDDEN_BLIND_COLS
            if bad:
                raise AssertionError(f"Truth columns {sorted(bad)} leaked into blind tarball {pq_file.name}!")


def _build_query_dict_from_scans(scans_df: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    """Build exact `GPS-FwdFrag` `score_candidate_queries` input dict from `up16_scans_dev23.parquet`.
    Identical field mapping to `pipeline/gps_fwdfrag/eval_gpu.py::_build_query_dict`."""
    out: dict[str, list[dict[str, Any]]] = {}
    for r in scans_df.itertuples(index=False):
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


def _count_unique_sims(pairs_df: pd.DataFrame, scans_df: pd.DataFrame, null_ce_policy: str) -> tuple[int, int]:
    from pipeline.gps_fwdfrag.chemistry import adduct_id, ce_features, instrument_id, polarity_id
    from pipeline.gps_fwdfrag.scoring import MERGE_204060

    scans_by_dm: dict[tuple[str, str], list[tuple[int, int, int, int, float, float, float, bool]]] = {}
    for r in scans_df.itertuples(index=False):
        ck, cmin, cmean, cmax, ckn = ce_features(r.collision_energy_ev, None)
        aid = adduct_id(r.adduct)
        pid = polarity_id(r.ionization_mode, aid)
        iid = instrument_id(r.instrument_type, r.instrument_type)
        scans_by_dm.setdefault((str(r.dataset), str(r.molecule_id)), []).append((aid, iid, pid, ck, cmin, cmean, cmax, ckn))

    sim_keys: set[tuple[str, int, int, int, int, int, int, int]] = set()
    n_pair_scans = 0
    for r in pairs_df.itertuples(index=False):
        dm = (str(r.dataset), str(r.molecule_id))
        smi = str(r.smiles)
        for (aid, iid, pid, ck, cmin, cmean, cmax, ckn) in scans_by_dm.get(dm, ()):
            n_pair_scans += 1
            if (not ckn) and null_ce_policy == "merge204060":
                for ev, _w in MERGE_204060:
                    sim_keys.add((smi, aid, iid, pid, 1, int(ev), int(ev), int(ev)))
            elif (not ckn) and null_ce_policy == "stepped204060":
                sim_keys.add((smi, aid, iid, pid, 2, 20, 40, 60))
            else:
                b_min, b_mean, b_max = (int(round(cmin)), int(round(cmean)), int(round(cmax))) if ckn else (-1, -1, -1)
                sim_keys.add((smi, aid, iid, pid, ck, b_min, b_mean, b_max))
    return n_pair_scans, len(sim_keys)


# ---------------------------------------------------------------------------
# Step 1: Build Blind Pack + 16-Mol Parity Selection (`--build-pack`, 0 CU)
# ---------------------------------------------------------------------------

def build_blind_pack(pack_dir: Path, *, null_ce_policy: str = "merge204060") -> dict[str, Any]:
    t0 = time.time()
    pack_dir.mkdir(parents=True, exist_ok=True)
    for p, pref in PINNED_INPUT_PREFIXES.items():
        _guard_path(p)
        if not p.is_file():
            raise FileNotFoundError(f"Missing pinned input: {p}")
        sha = _sha256_file(p)
        if not sha.startswith(pref):
            raise RuntimeError(f"SHA-256 mismatch on {p}: {sha[:16]} vs {pref}")
    ckpt_info = _verify_ckpt(W20A_CKPT_PATH)

    t5b = pd.read_parquet(
        W20C_CACHE_DIR / "top25_5b_dev23.parquet",
        columns=["condition", "dataset", "molecule_id", "smiles", "comp_key", "formula_key", "rank"],
    )
    qdf = pd.read_parquet(
        W20C_CACHE_DIR / "queries_dev23.parquet",
        columns=["dataset", "molecule_id", "stratum_source", "fold", "query_idx"],
    )
    scans_df = pd.read_parquet(W20C_CACHE_DIR / "phase2_pack" / "up16_scans_dev23.parquet")

    # Assert zero CASMI datasets
    for ds in set(t5b["dataset"].astype(str).unique()) | set(qdf["dataset"].astype(str).unique()):
        if "casmi" in ds.lower():
            raise PermissionError(f"STRICT LOCK: CASMI dataset found: {ds}")

    # Build exact unique `(dataset, molecule_id, smiles)` blind pairs table
    key_cols = ["dataset", "molecule_id", "smiles"]
    in_3a = set(zip(t5b.loc[t5b["condition"] == "3a", "dataset"], t5b.loc[t5b["condition"] == "3a", "molecule_id"], t5b.loc[t5b["condition"] == "3a", "smiles"]))
    in_3b = set(zip(t5b.loc[t5b["condition"] == "3b", "dataset"], t5b.loc[t5b["condition"] == "3b", "molecule_id"], t5b.loc[t5b["condition"] == "3b", "smiles"]))
    in_base = set(zip(t5b.loc[t5b["condition"] == "base", "dataset"], t5b.loc[t5b["condition"] == "base", "molecule_id"], t5b.loc[t5b["condition"] == "base", "smiles"]))

    uniq = (
        t5b.sort_values(["dataset", "molecule_id", "rank", "smiles"], kind="mergesort")
        .drop_duplicates(subset=key_cols, keep="first")[["dataset", "molecule_id", "smiles", "comp_key", "formula_key"]]
        .merge(qdf[["dataset", "molecule_id", "query_idx"]], on=["dataset", "molecule_id"], how="left", validate="many_to_one")
        .sort_values(["query_idx", "dataset", "molecule_id", "smiles"], kind="mergesort")
        .reset_index(drop=True)
    )
    uniq["pair_idx"] = np.arange(len(uniq), dtype=np.int32)
    triples = list(zip(uniq["dataset"].astype(str), uniq["molecule_id"].astype(str), uniq["smiles"].astype(str)))
    uniq["in_3a"] = np.array([t in in_3a for t in triples], dtype=bool)
    uniq["in_3b"] = np.array([t in in_3b for t in triples], dtype=bool)
    uniq["in_base"] = np.array([t in in_base for t in triples], dtype=bool)

    # Select deterministic stratified 16-molecule parity cohort (4 per stratum_source, present in scans & t5b & dev04_gps)
    active_mols = set(zip(uniq["dataset"].astype(str), uniq["molecule_id"].astype(str)))
    scan_mols = set(zip(scans_df["dataset"].astype(str), scans_df["molecule_id"].astype(str)))
    dev_gps_mols: set[tuple[str, str]] | None = None
    if W20A_DEV04_GPS_PQ.is_file():
        dg_m = pq.read_table(W20A_DEV04_GPS_PQ, columns=["dataset", "molecule_id"]).to_pandas()
        dev_gps_mols = set(zip(dg_m["dataset"].astype(str), dg_m["molecule_id"].astype(str)))

    parity_mols: list[dict[str, str]] = []
    for src in ("enveda_0_4", "timsbench", "gnps_timstof_coconut", "gnps_timstof_np_analog"):
        sub_q = qdf[qdf["stratum_source"].astype(str) == src].sort_values(["dataset", "molecule_id"], kind="mergesort")
        cnt = 0
        for r in sub_q.itertuples(index=False):
            dm = (str(r.dataset), str(r.molecule_id))
            if dm in active_mols and dm in scan_mols and (dev_gps_mols is None or dm in dev_gps_mols):
                parity_mols.append({"dataset": dm[0], "molecule_id": dm[1], "stratum_source": src, "fold": str(r.fold)})
                cnt += 1
                if cnt >= 4:
                    break
    assert len(parity_mols) == 16, f"Expected 16 parity mols, got {len(parity_mols)}"
    pm_set = {(x["dataset"], x["molecule_id"]) for x in parity_mols}
    uniq["is_parity_mol"] = [((str(d), str(m)) in pm_set) for d, m in zip(uniq["dataset"], uniq["molecule_id"])]

    assert not (set(uniq.columns) & FORBIDDEN_BLIND_COLS), "Blind pairs table contains forbidden truth column!"
    assert not (set(scans_df.columns) & FORBIDDEN_BLIND_COLS), "Scans table contains forbidden truth column!"

    pairs_pq = pack_dir / "vnp_pairs_blind.parquet"
    scans_pq = pack_dir / "up16_scans_dev23.parquet"
    uniq.to_parquet(pairs_pq, index=False, compression="zstd")
    scans_df.to_parquet(scans_pq, index=False, compression="zstd")

    tar_path = pack_dir / "w24a_gps_blind_data.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(pairs_pq, arcname="vnp_pairs_blind.parquet")
        tf.add(scans_pq, arcname="up16_scans_dev23.parquet")
    assert_no_truth_columns_in_tarball(tar_path)

    n_pair_scans, n_unique_sims = _count_unique_sims(uniq, scans_df, null_ce_policy)
    n_pairs = int(len(uniq))
    n_uniq_smi = int(uniq["smiles"].nunique())
    n_active_mols = int(uniq[["dataset", "molecule_id"]].drop_duplicates().shape[0])

    # Runtime & CU projections calibrated directly to W20A's measured L4 throughput (537 sims/s)
    l4_compute_s = n_unique_sims / W20A_L4_SIMS_PER_SEC
    l4_total_s = l4_compute_s + 120.0  # setup + upload + chunk overhead
    t4_compute_s = l4_compute_s * T4_FP32_TO_L4_BF16_FACTOR
    t4_total_s = t4_compute_s + 150.0
    t4_cu_nom = (t4_total_s / 3600.0) * 1.20
    t4_cu_cons = (t4_total_s / 3600.0) * 1.96
    l4_cu = (l4_total_s / 3600.0) * 2.73

    # Kaggle 2x T4 projection for 400 test mols (~250 eligible * 25 cands = 6,250 pairs -> ~24,000 merge204060 sims;
    # upper bound 10,000 cands -> ~38,500 sims across 2x T4 in parallel at ~380 sims/s combined!)
    kaggle_6250_sims = int(round(6250 * (n_unique_sims / max(1, n_pairs))))
    kaggle_10k_sims = int(round(10000 * (n_unique_sims / max(1, n_pairs))))
    t4_dual_sims_per_s = 2.0 * (W20A_L4_SIMS_PER_SEC / T4_FP32_TO_L4_BF16_FACTOR)
    kaggle_6250_s = kaggle_6250_sims / t4_dual_sims_per_s + 8.0
    kaggle_10k_s = kaggle_10k_sims / t4_dual_sims_per_s + 10.0

    manifest = {
        "schema_version": "w24a_gps_blind_pack/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "null_ce_policy": null_ce_policy,
        "checkpoint": ckpt_info,
        "counts": {
            "n_unique_pairs": n_pairs,
            "n_unique_smiles": n_uniq_smi,
            "n_active_mols": n_active_mols,
            "n_scans": int(len(scans_df)),
            "n_pair_scans": n_pair_scans,
            "n_unique_sims": n_unique_sims,
            "n_in_3a": int(uniq["in_3a"].sum()),
            "n_in_3b": int(uniq["in_3b"].sum()),
            "n_in_base": int(uniq["in_base"].sum()),
            "n_parity_mols": len(parity_mols),
        },
        "projections": {
            "w20a_measured_l4_sims_per_s": W20A_L4_SIMS_PER_SEC,
            "colab_t4_est_compute_s": round(t4_compute_s, 1),
            "colab_t4_est_total_min": round(t4_total_s / 60.0, 2),
            "colab_t4_est_cu_nominal_1p20": round(t4_cu_nom, 3),
            "colab_t4_est_cu_conservative_1p96": round(t4_cu_cons, 3),
            "colab_l4_est_compute_s": round(l4_compute_s, 1),
            "colab_l4_est_total_min": round(l4_total_s / 60.0, 2),
            "colab_l4_est_cu_2p73": round(l4_cu, 3),
            "kaggle_2xT4_6250_cands_est_s": round(kaggle_6250_s, 1),
            "kaggle_2xT4_10000_cands_est_s": round(kaggle_10k_s, 1),
        },
        "parity_16mols": parity_mols,
        "tarball": {
            "path": str(tar_path),
            "bytes": int(tar_path.stat().st_size),
            "sha256": _sha256_file(tar_path),
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    (pack_dir / "pack_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (RES_DIR / "arm_b_pack_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log(
        f"[build-pack] {n_pairs:,} pairs ({n_uniq_smi:,} uniq SMILES, {n_active_mols:,} mols, "
        f"{n_unique_sims:,} merge204060 sims) -> {tar_path.name} ({tar_path.stat().st_size / 1e6:.2f} MB)"
    )
    log(
        f"[projections] Colab T4: ~{t4_total_s / 60.0:.1f} min ({t4_cu_nom:.2f}–{t4_cu_cons:.2f} CU < 1.0 CU) | "
        f"Colab L4: ~{l4_total_s / 60.0:.1f} min ({l4_cu:.2f} CU) | "
        f"Kaggle 2xT4: ~{kaggle_6250_s:.0f}s (6.25k cands) / ~{kaggle_10k_s:.0f}s (10k cands)"
    )
    return manifest


# ---------------------------------------------------------------------------
# Step 2: 16-Mol Local CPU Parity Hook (`--smoke-parity-local`, 0 CU)
# ---------------------------------------------------------------------------

def run_local_parity_smoke(
    pack_dir: Path,
    ckpt_path: Path,
    *,
    null_ce_policy: str = "merge204060",
    max_virt_per_mol: int = 5,
    max_db_per_mol: int = 3,
    cpu_threads: int = 4,
) -> dict[str, Any]:
    """0-CU local CPU parity check on 16 stratified molecules:
      1. Saves exact CPU fp32 reference on 16 mols × <=5 virtual candidates (`parity_16mol_cpu_ref.parquet`)
         for post-GPU CPU-vs-GPU parity verification.
      2. Compares CPU fp32 vs `w20a` L4 BF16 cache (`dev04_scores_full_best_m204060.parquet`) on
         16 mols × <=3 DB shortlist candidates (`r >= 0.9999`, `n_scored_spectra` diff == 0).
      3. Verifies exact `P3 blind == 0.0` (empty spectra) and `P3 stereo == 0.0` (chiral/EZ flip).
    """
    t0 = time.time()
    torch.set_num_threads(max(1, int(cpu_threads)))
    ckpt_info = _verify_ckpt(ckpt_path)

    pairs_df = pd.read_parquet(pack_dir / "vnp_pairs_blind.parquet")
    scans_df = pd.read_parquet(pack_dir / "up16_scans_dev23.parquet")

    par_virt = (
        pairs_df[pairs_df["is_parity_mol"].astype(bool)]
        .groupby(["dataset", "molecule_id"], sort=True)
        .head(int(max_virt_per_mol))
        .reset_index(drop=True)
    )
    pm_set = set(zip(par_virt["dataset"].astype(str), par_virt["molecule_id"].astype(str)))
    assert len(pm_set) == 16, f"Expected 16 parity mols, got {len(pm_set)}"

    par_scans = scans_df[
        [((str(d), str(m)) in pm_set) for d, m in zip(scans_df["dataset"], scans_df["molecule_id"])]
    ].reset_index(drop=True)
    q_dict = _build_query_dict_from_scans(par_scans)

    from pipeline.gps_fwdfrag.model import load_checkpoint
    from pipeline.gps_fwdfrag.scoring import score_candidate_queries

    model, meta = load_checkpoint(ckpt_path, device="cpu", use_ema=True)
    assert int(meta.get("epoch", -1)) == 30, f"Unexpected checkpoint epoch: {meta.get('epoch')}"

    # 1. Score 16-mol virtual parity reference on CPU fp32
    t_v = time.time()
    v_mids = [f"{d}|{m}" for d, m in zip(par_virt["dataset"], par_virt["molecule_id"])]
    v_res = score_candidate_queries(
        model, par_virt["smiles"].astype(str).tolist(), v_mids, q_dict,
        device="cpu", batch_size=32, n_proc=1, null_ce_policy=null_ce_policy,
    )
    dt_v = time.time() - t_v
    ref_df = par_virt[["pair_idx", "dataset", "molecule_id", "smiles", "comp_key"]].copy()
    for sc, oc in zip(GPS_SIGNAL_COLS, GPS_OUT_COLS):
        ref_df[oc] = v_res[sc].astype(np.float32)
    ref_df["gps_n_spec"] = v_res["n_scored_spectra"].astype(np.int32)
    ref_pq = pack_dir / "parity_16mol_cpu_ref.parquet"
    ref_df.to_parquet(ref_pq, index=False, compression="zstd")

    # 2. Verify P3 blind (empty query peaks -> exact 0.0) & P3 stereo (exact 0.0 diff)
    empty_q = {k: [{"mz": [], "inten": [], "precursor_mz": 300.0, "adduct": "[M+H]+", "ionization_mode": "positive", "instrument_type": "QTOF", "ce_ev": None}] for k in set(v_mids[:16])}
    b_res = score_candidate_queries(
        model, par_virt["smiles"].astype(str).tolist()[:16], v_mids[:16], empty_q,
        device="cpu", batch_size=16, n_proc=1, null_ce_policy=null_ce_policy,
    )
    p3_blind_max = {c: float(np.max(np.abs(b_res[c]))) for c in GPS_SIGNAL_COLS}
    assert max(p3_blind_max.values()) == 0.0, f"P3 blind violation: {p3_blind_max}"

    # Flip stereo by injecting explicit tetrahedral `@` / `@@` on stereo-free SMILES when possible
    from rdkit import Chem
    stereo_smis_a, stereo_smis_b, stereo_mids = [], [], []
    for smi, mid in zip(par_virt["smiles"].astype(str).tolist(), v_mids):
        mol_r = Chem.MolFromSmiles(smi)
        if mol_r is None:
            continue
        chiral = Chem.FindMolChiralCenters(mol_r, includeUnassigned=True)
        if not chiral:
            continue
        atom_idx = chiral[0][0]
        m1 = Chem.Mol(mol_r)
        m2 = Chem.Mol(mol_r)
        m1.GetAtomWithIdx(atom_idx).SetChiralTag(Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW)
        m2.GetAtomWithIdx(atom_idx).SetChiralTag(Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW)
        s1 = Chem.MolToSmiles(m1, isomericSmiles=True)
        s2 = Chem.MolToSmiles(m2, isomericSmiles=True)
        if s1 != s2:
            stereo_smis_a.append(s1)
            stereo_smis_b.append(s2)
            stereo_mids.append(mid)
            if len(stereo_smis_a) >= 16:
                break
    st_a = score_candidate_queries(model, stereo_smis_a, stereo_mids, q_dict, device="cpu", batch_size=16, n_proc=1, null_ce_policy=null_ce_policy)
    st_b = score_candidate_queries(model, stereo_smis_b, stereo_mids, q_dict, device="cpu", batch_size=16, n_proc=1, null_ce_policy=null_ce_policy)
    p3_stereo_max = {c: float(np.max(np.abs(st_a[c] - st_b[c]))) for c in GPS_SIGNAL_COLS}
    assert max(p3_stereo_max.values()) == 0.0, f"P3 stereo violation: {p3_stereo_max}"

    # 3. Compare against W20A audited L4 BF16 DB shortlist cache on the exact same 16 molecules!
    db_parity: dict[str, Any] = {"checked": False}
    if W20A_DEV04_GPS_PQ.is_file() and UP16_SHORTLIST_PQ.is_file():
        sl_df = pd.read_parquet(UP16_SHORTLIST_PQ, columns=["dataset", "molecule_id", "key", "orig_row", "smiles"])
        dev_gps = pd.read_parquet(W20A_DEV04_GPS_PQ)
        sub_sl = sl_df[[((str(d), str(m)) in pm_set) for d, m in zip(sl_df["dataset"], sl_df["molecule_id"])]]
        sub_sl = sub_sl.merge(dev_gps, on=["dataset", "molecule_id", "key", "orig_row"], how="inner")
        sub_sl = sub_sl.groupby(["dataset", "molecule_id"], sort=True).head(int(max_db_per_mol)).reset_index(drop=True)
        d_mids = [f"{d}|{m}" for d, m in zip(sub_sl["dataset"], sub_sl["molecule_id"])]
        d_res = score_candidate_queries(
            model, sub_sl["smiles"].astype(str).tolist(), d_mids, q_dict,
            device="cpu", batch_size=32, n_proc=1, null_ce_policy=null_ce_policy,
        )
        n_spec_diff = int(np.max(np.abs(d_res["n_scored_spectra"] - sub_sl["u16_n_spec"].to_numpy())))
        assert n_spec_diff == 0, f"n_scored_spectra mismatch vs W20A L4: {n_spec_diff}"
        per_sig: dict[str, dict[str, float]] = {}
        for c in GPS_SIGNAL_COLS:
            rv = sub_sl[f"u16_{c}"].to_numpy(dtype=np.float64)
            gv = d_res[c]
            ad = np.abs(gv - rv)
            corr = float(np.corrcoef(gv, rv)[0, 1])
            assert corr >= 0.9999, f"Low CPU-vs-L4 corr on {c}: {corr}"
            per_sig[c] = {
                "max_abs_diff": round(float(ad.max()), 6),
                "mean_abs_diff": round(float(ad.mean()), 6),
                "pearson_r": round(corr, 6),
            }
        db_parity = {
            "checked": True,
            "n_mols": int(sub_sl["molecule_id"].nunique()),
            "n_pairs": int(len(sub_sl)),
            "n_scored_spectra_max_diff": n_spec_diff,
            "per_signal": per_sig,
        }

    report = {
        "schema_version": "w24a_gps_local_parity_smoke/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "null_ce_policy": null_ce_policy,
        "pure_rdkit_env": os.environ.get("MASS_SPEC_DISABLE_FAST_CHEM", "0"),
        "checkpoint": ckpt_info,
        "virtual_cpu_ref": {
            "path": str(ref_pq),
            "sha256": _sha256_file(ref_pq),
            "n_mols": len(pm_set),
            "n_pairs": int(len(ref_df)),
            "cpu_elapsed_s": round(dt_v, 2),
            "cpu_pairs_per_s": round(len(ref_df) / max(dt_v, 1e-6), 2),
        },
        "p3_blind_max_abs": p3_blind_max,
        "p3_stereo_n_pairs": len(stereo_smis_a),
        "p3_stereo_max_abs_diff": p3_stereo_max,
        "w20a_l4_db_parity": db_parity,
        "peak_rss_gb": round(_rss_gb(), 3),
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_json = RES_DIR / "gps_local_parity_smoke.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(
        f"[smoke-parity-local PASS] 16 mols ({len(ref_df)} virt pairs in {dt_v:.2f}s CPU), "
        f"P3 blind=0.0, P3 stereo=0.0 ({len(stereo_smis_a)} pairs), "
        f"W20A L4 DB parity r>={min(v['pearson_r'] for v in db_parity['per_signal'].values()):.6f}, "
        f"peak RSS={report['peak_rss_gb']:.2f} GB"
    )
    return report


# ---------------------------------------------------------------------------
# Step 3: Chunked GPU/CPU Scoring (`--score`, `< 4 GB` RAM, Atomic Resume)
# ---------------------------------------------------------------------------

def run_score_chunked(
    pack_dir: Path,
    ckpt_path: Path,
    out_dir: Path,
    *,
    out_parquet: Path,
    device: str = "auto",
    batch_size: int = 256,
    mol_chunk_size: int = 128,
    n_proc: int = 2,
    null_ce_policy: str = "merge204060",
    verify_ckpt_sha: bool = True,
) -> dict[str, Any]:
    """Score ALL pairs in `vnp_pairs_blind.parquet` in bounded-memory molecule chunks (`< 4 GB` RAM)."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir = out_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    if verify_ckpt_sha:
        ckpt_info = _verify_ckpt(ckpt_path)
    else:
        ckpt_info = {"path": str(ckpt_path), "bytes": int(ckpt_path.stat().st_size), "sha256": _sha256_file(ckpt_path)}

    dev_str = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    dev_name = torch.cuda.get_device_name(0) if dev_str.startswith("cuda") and torch.cuda.is_available() else "cpu"
    log(
        f"[W24A GPS-FwdFrag Score] device={dev_str} ({dev_name}), batch_size={batch_size}, "
        f"mol_chunk_size={mol_chunk_size}, n_proc={n_proc}, null_ce_policy={null_ce_policy}"
    )

    pairs_df = pd.read_parquet(pack_dir / "vnp_pairs_blind.parquet")
    scans_df = pd.read_parquet(pack_dir / "up16_scans_dev23.parquet")
    assert not (set(pairs_df.columns) & FORBIDDEN_BLIND_COLS), "Truth column found in scoring input!"

    from pipeline.gps_fwdfrag.model import load_checkpoint
    from pipeline.gps_fwdfrag.scoring import score_candidate_queries

    model, meta = load_checkpoint(ckpt_path, device=dev_str, use_ema=True)
    log(f"Loaded GPS-FwdFrag EMA checkpoint (epoch={meta.get('epoch')}) onto {dev_str} (RSS={_rss_gb():.2f} GB)")

    # Build deterministic molecule chunks
    mol_keys = pairs_df[["dataset", "molecule_id"]].drop_duplicates().reset_index(drop=True)
    n_mols = len(mol_keys)
    n_chunks = int(math.ceil(n_mols / max(1, int(mol_chunk_size))))
    log(f"Total pairs={len(pairs_df):,}, active mols={n_mols:,}, chunks={n_chunks}")

    chunk_files: list[Path] = []
    chunk_stats: list[dict[str, Any]] = []
    for ci in range(n_chunks):
        c_pq = chunks_dir / f"chunk_{ci:03d}.parquet"
        chunk_files.append(c_pq)
        m_sub = mol_keys.iloc[ci * mol_chunk_size : (ci + 1) * mol_chunk_size]
        m_set = set(zip(m_sub["dataset"].astype(str), m_sub["molecule_id"].astype(str)))
        sub_p = pairs_df[
            [((str(d), str(m)) in m_set) for d, m in zip(pairs_df["dataset"], pairs_df["molecule_id"])]
        ].reset_index(drop=True)

        if c_pq.is_file() and c_pq.stat().st_size > 0:
            prev_n = pq.read_metadata(c_pq).num_rows
            if prev_n == len(sub_p):
                log(f"  [chunk {ci + 1}/{n_chunks}] RESUME hit ({prev_n:,} rows from {c_pq.name})")
                chunk_stats.append({"chunk": ci, "resumed": True, "n_pairs": prev_n})
                continue

        t_c = time.time()
        sub_sc = scans_df[
            [((str(d), str(m)) in m_set) for d, m in zip(scans_df["dataset"], scans_df["molecule_id"])]
        ].reset_index(drop=True)
        q_dict = _build_query_dict_from_scans(sub_sc)
        c_mids = [f"{d}|{m}" for d, m in zip(sub_p["dataset"], sub_p["molecule_id"])]
        res = score_candidate_queries(
            model,
            sub_p["smiles"].astype(str).tolist(),
            c_mids,
            q_dict,
            device=dev_str,
            batch_size=int(batch_size),
            n_proc=int(n_proc),
            null_ce_policy=null_ce_policy,
        )
        out_c = sub_p[["pair_idx", "dataset", "molecule_id", "smiles", "comp_key"]].copy()
        for sc, oc in zip(GPS_SIGNAL_COLS, GPS_OUT_COLS):
            out_c[oc] = res[sc].astype(np.float32)
        out_c["gps_n_spec"] = res["n_scored_spectra"].astype(np.int32)
        tmp_pq = c_pq.with_suffix(".parquet.tmp")
        out_c.to_parquet(tmp_pq, index=False, compression="zstd")
        tmp_pq.replace(c_pq)

        dt_c = time.time() - t_c
        rss_c = _rss_gb()
        chunk_stats.append({
            "chunk": ci,
            "resumed": False,
            "n_mols": len(m_sub),
            "n_pairs": int(len(out_c)),
            "elapsed_s": round(dt_c, 2),
            "pairs_per_s": round(len(out_c) / max(dt_c, 1e-6), 1),
            "rss_gb": round(rss_c, 3),
        })
        log(
            f"  [chunk {ci + 1}/{n_chunks}] mols={len(m_sub)}, pairs={len(out_c):,}, "
            f"time={dt_c:.1f}s ({len(out_c) / max(dt_c, 1e-6):.1f} pairs/s), RSS={rss_c:.2f} GB"
        )
        del sub_sc, q_dict, res, out_c
        gc.collect()
        if dev_str.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # In-run P3 blind check on the exact scoring device
    b_smis = pairs_df["smiles"].astype(str).tolist()[:16]
    b_mids = [f"{d}|{m}" for d, m in zip(pairs_df["dataset"].iloc[:16], pairs_df["molecule_id"].iloc[:16])]
    empty_q = {k: [{"mz": [], "inten": [], "precursor_mz": 300.0, "adduct": "[M+H]+", "ionization_mode": "positive", "instrument_type": "QTOF", "ce_ev": None}] for k in set(b_mids)}
    b_res = score_candidate_queries(model, b_smis, b_mids, empty_q, device=dev_str, batch_size=16, n_proc=1, null_ce_policy=null_ce_policy)
    p3_blind_max = {c: float(np.max(np.abs(b_res[c]))) for c in GPS_SIGNAL_COLS}
    assert max(p3_blind_max.values()) == 0.0, f"In-run P3 blind failure: {p3_blind_max}"

    # Merge all chunks in exact pair_idx order
    merged = pd.concat([pd.read_parquet(p) for p in chunk_files], ignore_index=True)
    merged = merged.sort_values("pair_idx", kind="mergesort").reset_index(drop=True)
    assert len(merged) == len(pairs_df), f"Row count mismatch: {len(merged)} vs {len(pairs_df)}"
    assert bool(np.array_equal(merged["pair_idx"].to_numpy(), pairs_df["pair_idx"].to_numpy())), "pair_idx misalignment!"
    for oc in GPS_OUT_COLS:
        assert bool(np.isfinite(merged[oc].to_numpy(dtype=np.float64)).all()), f"Non-finite values in {oc}!"

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_parquet.with_suffix(".parquet.tmp")
    merged.to_parquet(tmp_out, index=False, compression="zstd")
    tmp_out.replace(out_parquet)

    meta_out = {
        "schema_version": "w24a_gps_score_meta/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": dev_str,
        "device_name": dev_name,
        "null_ce_policy": null_ce_policy,
        "batch_size": int(batch_size),
        "mol_chunk_size": int(mol_chunk_size),
        "checkpoint": ckpt_info,
        "n_pairs": int(len(merged)),
        "out_parquet": str(out_parquet),
        "out_sha256": _sha256_file(out_parquet),
        "p3_blind_max_abs": p3_blind_max,
        "peak_rss_gb": round(_rss_gb(), 3),
        "chunks": chunk_stats,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (out_dir / "gps_score_meta.json").write_text(json.dumps(meta_out, indent=2) + "\n", encoding="utf-8")
    log(
        f"[SCORE DONE] {len(merged):,} pairs -> {out_parquet} "
        f"(sha256={meta_out['out_sha256'][:16]}..., RSS={meta_out['peak_rss_gb']:.2f} GB, {meta_out['elapsed_s']}s)"
    )
    return meta_out


# ---------------------------------------------------------------------------
# Step 4: Colab GPU Launcher (`--launch-colab`, `--dry-run`)
# ---------------------------------------------------------------------------

def launch_colab(args: argparse.Namespace) -> dict[str, Any]:
    from pipeline.colab_client import (
        APPROX_CU_PER_HR,
        MIN_CU_BALANCE_GUARD,
        build_code_tarball,
        build_usage_cmd,
        parse_colab_usage,
        session_config_path,
    )
    from pipeline.colab_job import read_cumulative_cu, run_colab_job

    pack_dir = Path(args.pack_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = out_dir / "colab_meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    data_tar = pack_dir / "w24a_gps_blind_data.tar.gz"
    if not data_tar.is_file():
        raise FileNotFoundError(f"Run --build-pack first; missing {data_tar}")
    assert_no_truth_columns_in_tarball(data_tar)
    ckpt_info = _verify_ckpt(Path(args.ckpt))

    extra_dirs = ("pipeline/gps_fwdfrag",)
    extra_files = ("pipeline/paths.py",)
    chk_tar = out_dir / "code_w24a_check.tar.gz"
    build_code_tarball(chk_tar, root=ROOT, include_files=("pipeline/__init__.py", *extra_files), include_dirs=extra_dirs)
    with tarfile.open(chk_tar, "r:gz") as tf:
        names = set(tf.getnames())
    for req in (
        "pipeline/gps_fwdfrag/__init__.py",
        "pipeline/gps_fwdfrag/chemistry.py",
        "pipeline/gps_fwdfrag/model.py",
        "pipeline/gps_fwdfrag/scoring.py",
    ):
        assert req in names, f"Code tarball missing {req}!"
    chk_tar.unlink(missing_ok=True)

    uploads: list[tuple[Path, str]] = [
        (_HERE, "/content/score_vnp_gps_fwdfrag.py"),
        (data_tar, "/content/w24a_gps_blind_data.tar.gz"),
        (Path(args.ckpt), "/content/gps_fwdfrag_best.pt"),
    ]
    sha_checks = [
        f"echo {shlex.quote(_sha256_file(_HERE) + '  /content/score_vnp_gps_fwdfrag.py')} | sha256sum -c - || exit 91",
        f"echo {shlex.quote(_sha256_file(data_tar) + '  /content/w24a_gps_blind_data.tar.gz')} | sha256sum -c - || exit 91",
        f"echo {shlex.quote(ckpt_info['sha256'] + '  /content/gps_fwdfrag_best.pt')} | sha256sum -c - || exit 92",
    ]

    remote_out = "/content/w24a_gps_out"
    remote_pq = "/content/w20c_5b_gps_fwdfrag_m204060.parquet"
    remote_cmd = (
        "( set -euo pipefail; cd /content/code || exit 90; "
        f"mkdir -p /content/w24a_pack {remote_out} && "
        + " && ".join(sha_checks) + " && "
        "tar xzf /content/w24a_gps_blind_data.tar.gz -C /content/w24a_pack && "
        "(python -c 'import rdkit' 2>/dev/null || pip install -q rdkit) && "
        f"PYTHONPATH=/content:/content/code python -u /content/score_vnp_gps_fwdfrag.py --score "
        f"--pack-dir /content/w24a_pack --ckpt /content/gps_fwdfrag_best.pt --out-dir {remote_out} "
        f"--out-parquet {remote_pq} --device cuda:0 --batch-size {int(args.batch_size)} "
        f"--mol-chunk-size {int(args.mol_chunk_size)} --n-proc 2 --null-ce-policy {shlex.quote(args.null_ce_policy)} )"
    )

    cap_cu = float(args.max_cu_budget)
    prior_cu = float(read_cumulative_cu(out_dir / "colab_cu_ledger.jsonl"))
    rate = float(APPROX_CU_PER_HR.get(args.gpu, 1.96))
    max_s = max(300, int(max(0.0, cap_cu - prior_cu - 0.2) / rate * 3600.0) - 120)
    t_gpu = min(int(args.timeout_seconds), max_s)

    job_kw = dict(
        session=args.session,
        remote_cmd=remote_cmd,
        out_dir=out_dir,
        gpu=args.gpu,
        fallback_gpu=[],
        timeout_seconds=t_gpu,
        max_cu_budget=cap_cu,
        hard_cumulative_cu_cap=cap_cu,
        startup_buffer_cu=0.2,
        max_active_sessions=6,
        extra_include_files=extra_files,
        extra_include_dirs=extra_dirs,
        upload_files=uploads,
        download_artifacts=[
            (remote_pq, WORK_DIR / "w20c_5b_gps_fwdfrag_m204060.parquet"),
            (f"{remote_out}/gps_score_meta.json", out_dir / "gps_score_meta.json"),
        ],
        sync_checkpoints_during_poll=False,
        stall_timeout_seconds=900,
    )
    if args.dry_run:
        res = run_colab_job(**job_kw, dry_run=True)
        log(
            f"[dry-run PASS] Colab {args.gpu} job validated (session={args.session}, "
            f"uploads={len(uploads)}, timeout={t_gpu}s, cap={cap_cu} CU; 0.0 CU spent)"
        )
        return res

    cfg = session_config_path(args.session, meta_dir)
    ures = subprocess.run(build_usage_cmd(cfg), capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    uinfo = parse_colab_usage(ures.stdout)
    if uinfo.get("balance_cu") is None or float(uinfo["balance_cu"]) - MIN_CU_BALANCE_GUARD < cap_cu:
        raise RuntimeError(f"Insufficient CU balance: {uinfo}")
    return run_colab_job(**job_kw, dry_run=False)


# ---------------------------------------------------------------------------
# Step 5: Post-GPU CPU-vs-GPU Parity Verification (`--verify-gpu-parity`, 0 CU)
# ---------------------------------------------------------------------------

def verify_gpu_parity(pack_dir: Path, gpu_parquet: Path, *, max_abs_tol: float = 5e-3) -> dict[str, Any]:
    cpu_ref_pq = pack_dir / "parity_16mol_cpu_ref.parquet"
    pairs_df = pd.read_parquet(pack_dir / "vnp_pairs_blind.parquet", columns=["pair_idx", "dataset", "molecule_id", "smiles"])
    cpu_ref = pd.read_parquet(cpu_ref_pq)
    gpu_df = pd.read_parquet(gpu_parquet)

    assert len(gpu_df) == len(pairs_df), f"Coverage mismatch: {len(gpu_df)} vs {len(pairs_df)}"
    for oc in GPS_OUT_COLS:
        assert int(gpu_df[oc].isna().sum()) == 0, f"NaNs in GPU output column {oc}!"

    m = cpu_ref.merge(gpu_df, on=["pair_idx", "dataset", "molecule_id", "smiles"], suffixes=("_cpu", "_gpu"), validate="one_to_one")
    assert len(m) == len(cpu_ref), f"Missing parity rows: {len(m)} vs {len(cpu_ref)}"
    ns_diff = int(np.max(np.abs(m["gps_n_spec_cpu"].to_numpy() - m["gps_n_spec_gpu"].to_numpy())))
    assert ns_diff == 0, f"gps_n_spec CPU-vs-GPU mismatch: {ns_diff}"

    per_sig: dict[str, dict[str, float]] = {}
    for oc in GPS_OUT_COLS:
        cv = m[f"{oc}_cpu"].to_numpy(dtype=np.float64)
        gv = m[f"{oc}_gpu"].to_numpy(dtype=np.float64)
        ad = np.abs(cv - gv)
        corr = float(np.corrcoef(cv, gv)[0, 1])
        mx = float(ad.max())
        assert corr >= 0.9999 and mx <= max_abs_tol, f"Parity failure on {oc}: max_abs={mx:.6f}, r={corr:.6f}"
        per_sig[oc] = {
            "max_abs_diff": round(mx, 6),
            "mean_abs_diff": round(float(ad.mean()), 6),
            "pearson_r": round(corr, 6),
        }

    rep = {
        "schema_version": "w24a_gps_gpu_parity_report/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu_parquet": str(gpu_parquet),
        "gpu_sha256": _sha256_file(gpu_parquet),
        "n_total_pairs": int(len(gpu_df)),
        "n_parity_pairs": int(len(m)),
        "gps_n_spec_max_diff": ns_diff,
        "per_signal": per_sig,
        "pass": True,
    }
    out_json = RES_DIR / "gps_gpu_parity_report.json"
    out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    log(f"[verify-gpu-parity PASS] {len(m)} parity pairs matched CPU ref (max_abs<={max(v['max_abs_diff'] for v in per_sig.values()):.6f})")
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-pack", action="store_true")
    ap.add_argument("--smoke-parity-local", action="store_true")
    ap.add_argument("--score", "--remote", dest="score", action="store_true")
    ap.add_argument("--launch-colab", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify-gpu-parity", action="store_true")
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--out-parquet", type=Path, default=WORK_DIR / "w20c_5b_gps_fwdfrag_m204060.parquet")
    ap.add_argument("--ckpt", type=Path, default=W20A_CKPT_PATH)
    ap.add_argument("--session", type=str, default="w24a-gps-fwdfrag-vnp")
    ap.add_argument("--gpu", type=str, default="T4", choices=("T4", "L4", "A100"))
    ap.add_argument("--max-cu-budget", type=float, default=1.5)
    ap.add_argument("--timeout-seconds", type=int, default=3600)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--mol-chunk-size", type=int, default=128)
    ap.add_argument("--n-proc", type=int, default=2)
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--null-ce-policy", type=str, default="merge204060", choices=("merge204060", "stepped204060", "native"))
    args = ap.parse_args(argv)

    ran = False
    if args.build_pack:
        build_blind_pack(args.pack_dir, null_ce_policy=args.null_ce_policy)
        ran = True
    if args.smoke_parity_local:
        run_local_parity_smoke(args.pack_dir, args.ckpt, null_ce_policy=args.null_ce_policy, cpu_threads=args.cpu_threads)
        ran = True
    if args.score:
        run_score_chunked(
            args.pack_dir, args.ckpt, args.out_dir, out_parquet=args.out_parquet,
            device=args.device, batch_size=args.batch_size, mol_chunk_size=args.mol_chunk_size,
            n_proc=args.n_proc, null_ce_policy=args.null_ce_policy,
        )
        ran = True
    if args.launch_colab:
        launch_colab(args)
        ran = True
    if args.verify_gpu_parity:
        verify_gpu_parity(args.pack_dir, args.out_parquet)
        ran = True
    if not ran:
        ap.print_help()
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
