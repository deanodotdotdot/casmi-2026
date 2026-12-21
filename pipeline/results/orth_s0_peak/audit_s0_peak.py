#!/usr/bin/env python3
"""Stage 0 Audit S0-4: Peak Co-Occurrence & Replicate Detection/Censoring Audit.

Gates Track D (`F6-PeakSeq-Censor`) at 0.0 CU (CPU-only).

Hard Invariants Enforced:
  - ZERO MRR, Top-1, Hit@K, judge.py cube, boardsim_ac MRR, or leaderboard forecasts.
  - ZERO reads/stats/opens of CASMI, sealed_1_3, non-dev04 folds, or the frozen 30% S_conf split.
  - Instrumented OpenedPathManifest verifies 0 locked files touched.
  - Exact S_sel split on global component_id (`orth_split_v1|{cid}` < 0.70), excluding the 8
    inspected Enveda molecules.
  - Full 15,330-key ban filtering via `collect_banned_keys()` + `identity.load_protected()`.
  - Split-before-sampling by Murcko scaffold_group_id / inchikey14 before pairing replicates
    or close isomers.
  - `enveda-180 <= 25%` enforced in all real-spectra statistics and fitted censoring curves.
  - ZERO post-hoc ML/rescoring of frozen GLACIER v2 or FLARE outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import resource
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy import optimize, special, stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from clean.instruments import instrument_class as map_instrument_class
from pipeline.evaluation import identity as ID
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
from pipeline.isomer_rank import fragments as FRAG
from pipeline.paths import INPUTS, OUT

RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------------------
# Constants & Hard Locks
# ---------------------------------------------------------------------------
DEV_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
DEV_DS_HASHES: dict[str, str] = {
    "enveda_natural_products": "3a087f5cd97bb869",
    "timsbench_plant_standards": "8b1bbda511116c24",
    "public_natural_products": "f242d50756e10c63",
    "gnps_timstof_stress": "39e5eb4ccb6b1cca",
}
ALLOWED_FOLDS: frozenset[str] = frozenset({"0", "1", "2", "3", "4"})
INSPECTED_ENVEDA_MOLS: frozenset[str] = frozenset(
    {
        "ev-083fcd23cc8c93a5",
        "ev-310ea49e40a7b5f5",
        "ev-5ecad5c0ef007346",
        "ev-680e20d354e0c5c1",
        "ev-79a6d17846ae643c",
        "ev-3cc18bc9deb71d44",
        "ev-2380823eb4c738cc",
        "ev-36e3ca9f1118757a",
    }
)
MAX_E180_SHARE = 0.25
SEED = 20261207
WORK_OUT = OUT / "orth_s0_peak"
RESULT_DIR = ROOT / "pipeline" / "results" / "orth_s0_peak"


def log(msg: str) -> None:
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    print(f"[{time.strftime('%H:%M:%S')} | RSS {rss_gb:.2f} GB] {msg}", flush=True)


def is_s_sel(cid: str) -> bool:
    """Exact S_sel hash rule (global component_id, NO dataset prefix)."""
    digest = hashlib.sha256(f"orth_split_v1|{cid}".encode("utf-8")).digest()[:8]
    return (int.from_bytes(digest, "big") / float(1 << 64)) < 0.70


def deterministic_train_mask(key: str, train_frac: float = 0.80, salt: str = "s0_peak_split_v1") -> bool:
    digest = hashlib.sha256(f"{salt}|{key}".encode("utf-8")).digest()[:8]
    return (int.from_bytes(digest, "big") / float(1 << 64)) < train_frac


class OpenedPathManifest:
    """Instrumented reader that blocks forbidden paths and logs every opened file."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []
        self._seen: set[str] = set()

    def check_and_record(self, path: Path) -> Path:
        p = Path(path).resolve()
        s = str(p).lower()
        if "casmi" in s or "sealed_1_3" in s:
            raise PermissionError(f"STRICT LOCK VIOLATED: refused to open forbidden path {p}")
        key = str(p)
        if key not in self._seen:
            st = p.stat()
            self._seen.add(key)
            self.records.append(
                {
                    "path": key,
                    "size_bytes": int(st.st_size),
                }
            )
        return p

    def read_parquet(
        self,
        path: Path,
        columns: Sequence[str] | None = None,
        filters: Any = None,
    ) -> pd.DataFrame:
        p = self.check_and_record(path)
        tbl = pq.read_table(p, columns=list(columns) if columns is not None else None, filters=filters)
        return tbl.to_pandas()

    def parquet_file(self, path: Path) -> pq.ParquetFile:
        p = self.check_and_record(path)
        return pq.ParquetFile(p)

    def summary(self) -> dict[str, Any]:
        forbidden_hits = [
            r["path"] for r in self.records if ("casmi" in r["path"].lower() or "sealed_1_3" in r["path"].lower())
        ]
        assert len(forbidden_hits) == 0, f"Forbidden paths opened: {forbidden_hits}"
        return {
            "n_files_opened": len(self.records),
            "forbidden_hits": 0,
            "files": self.records,
        }


# ---------------------------------------------------------------------------
# Chemistry Helpers (Murcko Scaffold & Stereo-Free 1-Bond Fragments)
# ---------------------------------------------------------------------------
def _murcko_scaffold_worker(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    RDLogger.DisableLog("rdApp.*")
    out: list[tuple[str, str]] = []
    for ik14, smi in pairs:
        scaf = ik14
        if isinstance(smi, str) and smi:
            m = Chem.MolFromSmiles(smi)
            if m is not None:
                Chem.RemoveStereochemistry(m)
                try:
                    s = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
                    if s:
                        scaf = s
                except Exception:
                    scaf = ik14
        out.append((ik14, scaf))
    return out


def compute_murcko_scaffolds(ik14_to_smi: dict[str, str], max_workers: int = 4) -> dict[str, str]:
    items = sorted(ik14_to_smi.items())
    if len(items) < 2000 or max_workers <= 1:
        return dict(_murcko_scaffold_worker(items))
    chunks = [items[i :: max_workers] for i in range(max_workers)]
    out: dict[str, str] = {}
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=get_context("spawn")) as ex:
        for res in ex.map(_murcko_scaffold_worker, chunks):
            out.update(res)
    return out


def _strip_stereo_and_1bond_worker(smiles_list: list[str]) -> list[tuple[str, np.ndarray]]:
    """Compute stereo-stripped 1-bond acyclic neutral fragment masses via FRAG.structure."""
    RDLogger.DisableLog("rdApp.*")
    out: list[tuple[str, np.ndarray]] = []
    for smi in smiles_list:
        frags_1 = np.empty(0, dtype=np.float64)
        if isinstance(smi, str) and smi:
            m = Chem.MolFromSmiles(smi)
            if m is not None:
                Chem.RemoveStereochemistry(m)
                can_smi = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
                st = FRAG.structure(can_smi)
                if st is not None and len(st.frag) > 0:
                    # Strictly 1-bond acyclic cuts (frag_kind == 1)
                    frags_1 = np.asarray(st.frag[st.frag_kind == 1], dtype=np.float64)
        out.append((smi, frags_1))
    return out


def compute_1bond_fragments_batch(unique_smiles: list[str], max_workers: int = 4) -> dict[str, np.ndarray]:
    if len(unique_smiles) < 500 or max_workers <= 1:
        return dict(_strip_stereo_and_1bond_worker(unique_smiles))
    chunks = [unique_smiles[i :: max_workers] for i in range(max_workers)]
    out: dict[str, np.ndarray] = {}
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=get_context("spawn")) as ex:
        for res in ex.map(_strip_stereo_and_1bond_worker, chunks):
            out.update(res)
    return out


def norm_ce_tuple(ev: Any, orig: Any) -> tuple[str, str]:
    if ev is not None and not isinstance(ev, (float, int)):
        try:
            vals = sorted({round(float(x), 1) for x in ev if x is not None and np.isfinite(float(x))})
            if len(vals) > 1:
                return ("stepped", ",".join(f"{v:.1f}" for v in vals))
            if len(vals) == 1:
                return ("single", f"{vals[0]:.1f}")
        except TypeError:
            pass
    elif isinstance(ev, (float, int)) and np.isfinite(float(ev)):
        return ("single", f"{round(float(ev), 1):.1f}")
    if isinstance(orig, str) and orig.strip():
        return ("orig_only", orig.strip())
    return ("missing", "")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Task 1 & 2: Replicate Cohort & Detection/Censoring Curves
# ---------------------------------------------------------------------------
def read_spectra_by_row_indices(
    manifest: OpenedPathManifest,
    combined_path: Path,
    needed_rows: set[int],
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Stream combined.parquet row-groups and extract ms2_mzs / ms2_normalized_intensities for needed rows only."""
    pf = manifest.parquet_file(combined_path)
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    offset = 0
    for rg in range(pf.num_row_groups):
        n_rg = pf.metadata.row_group(rg).num_rows
        rg_end = offset + n_rg
        local_idx = [r - offset for r in needed_rows if offset <= r < rg_end]
        if local_idx:
            tbl = pf.read_row_group(rg, columns=["ms2_mzs", "ms2_normalized_intensities"])
            mzs_col = tbl.column("ms2_mzs")
            ints_col = tbl.column("ms2_normalized_intensities")
            for loc in local_idx:
                mz = np.asarray(mzs_col[loc].as_py() or [], dtype=np.float64)
                it = np.asarray(ints_col[loc].as_py() or [], dtype=np.float64)
                out[offset + loc] = (mz, it)
        offset = rg_end
    return out


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return float("nan")
    for b in range(n_bins):
        if b == n_bins - 1:
            m = (y_prob >= edges[b]) & (y_prob <= edges[b + 1])
        else:
            m = (y_prob >= edges[b]) & (y_prob < edges[b + 1])
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
    return float(ece)


def build_censoring_design(
    df: pd.DataFrame,
    inst_cats: list[str],
    ce_cats: list[str],
    include_raw_peak_meta: bool = True,
) -> np.ndarray:
    log_i = np.log10(np.clip(df["intensity_rep1"].to_numpy(dtype=np.float64), 1e-4, 1.0))
    mz = df["mz"].to_numpy(dtype=np.float64)
    prec = np.maximum(df["precursor_mz"].to_numpy(dtype=np.float64), 50.0)
    log_np = np.log1p(np.maximum(df["num_peaks_rep2"].to_numpy(dtype=np.float64), 0.0))

    cols = [
        log_i,
        log_i ** 2,
        mz / 500.0,
        np.clip(mz / prec, 0.0, 1.2),
        log_np,
    ]
    if include_raw_peak_meta:
        log_raw = np.log1p(np.maximum(df["peak_count_raw_rep2"].to_numpy(dtype=np.float64), 0.0))
        disc = np.clip(df["peak_discarded_share_rep2"].to_numpy(dtype=np.float64), 0.0, 1.0)
        cols.extend([log_raw, disc])

    inst_arr = df["instrument_class"].astype(str).to_numpy()
    for cat in inst_cats[1:]:
        cols.append((inst_arr == cat).astype(np.float64))

    ce_arr = df["ce_kind"].astype(str).to_numpy()
    for cat in ce_cats[1:]:
        cols.append((ce_arr == cat).astype(np.float64))

    return np.column_stack(cols)


def run_task1_and_task2(
    manifest: OpenedPathManifest,
    df_unbanned: pd.DataFrame,
    combined_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Task 1 (Replicate Cohort) & Task 2 (Empirical + Parametric Censoring Curves)."""
    log("Task 1: Identifying compatible real replicate cohort (split-before-sampling)...")
    ce_parsed = [norm_ce_tuple(e, o) for e, o in zip(df_unbanned["collision_energy_ev"], df_unbanned["collision_energy_orig"])]
    df_meta = df_unbanned.copy()
    df_meta["ce_kind"] = [x[0] for x in ce_parsed]
    df_meta["ce_key"] = [x[1] for x in ce_parsed]
    df_meta["obs_id"] = df_meta["observation_key"].fillna("").astype(str) + "|" + df_meta["source_id"].fillna("").astype(str)

    # Filter to usable spectra (>= 3 peaks, finite precursor_mz)
    df_use = df_meta[(df_meta["num_peaks"] >= 3) & np.isfinite(df_meta["precursor_mz"])].copy()

    grp_cols = ["inchikey14", "adduct", "instrument_type", "ingest_lib", "ce_kind", "ce_key"]
    # Keep only rows in groups with >= 2 distinct obs_id
    g_nobs = df_use.groupby(grp_cols, dropna=False)["obs_id"].transform("nunique")
    df_rep = df_use[g_nobs >= 2].copy()

    # Deduplicate exact obs_id within each group (keep first)
    df_rep = df_rep.drop_duplicates(subset=grp_cols + ["obs_id"], keep="first").copy()
    g_cnt = df_rep.groupby(grp_cols, dropna=False)["obs_id"].transform("size")
    df_rep = df_rep[g_cnt >= 2].copy()

    # Compute Murcko scaffolds for all unique molecules in replicate cohort BEFORE splitting/pairing
    uniq_mols = df_rep.drop_duplicates("inchikey14")[["inchikey14", "normalized_smiles"]]
    ik14_to_smi = dict(zip(uniq_mols["inchikey14"], uniq_mols["normalized_smiles"]))
    log(f"  Computing Murcko scaffolds for {len(ik14_to_smi):,} unique replicate molecules...")
    ik14_to_scaf = compute_murcko_scaffolds(ik14_to_smi, max_workers=4)
    df_rep["scaffold_group_id"] = df_rep["inchikey14"].map(ik14_to_scaf)
    df_rep["split"] = [
        "train" if deterministic_train_mask(s, train_frac=0.80, salt="s0_peak_rep_v1") else "val"
        for s in df_rep["scaffold_group_id"]
    ]

    # Assert strict split-before-sampling: 0 scaffold and 0 ik14 overlap
    tr_scaf = set(df_rep.loc[df_rep["split"] == "train", "scaffold_group_id"])
    va_scaf = set(df_rep.loc[df_rep["split"] == "val", "scaffold_group_id"])
    tr_ik = set(df_rep.loc[df_rep["split"] == "train", "inchikey14"])
    va_ik = set(df_rep.loc[df_rep["split"] == "val", "inchikey14"])
    assert len(tr_scaf & va_scaf) == 0, "Scaffold overlap between train and val!"
    assert len(tr_ik & va_ik) == 0, "IK14 overlap between train and val!"

    # Group-level counts
    grp_sizes = df_rep.groupby(grp_cols + ["split", "instrument_class"], dropna=False).size().reset_index(name="k")
    grp_sizes["n_pairs"] = (grp_sizes["k"] * (grp_sizes["k"] - 1)) // 2
    grp_sizes["is_e180"] = grp_sizes["ingest_lib"] == "enveda-180"

    total_groups = int(len(grp_sizes))
    total_pairs = int(grp_sizes["n_pairs"].sum())
    e180_groups = int(grp_sizes["is_e180"].sum())
    e180_pairs = int(grp_sizes.loc[grp_sizes["is_e180"], "n_pairs"].sum())
    non_e180_groups = total_groups - e180_groups
    non_e180_pairs = total_pairs - e180_pairs
    e180_pair_share = e180_pairs / max(total_pairs, 1)

    log(
        f"  Replicate cohort: {total_groups:,} groups, {total_pairs:,} pairs "
        f"(non-e180: {non_e180_groups:,} groups / {non_e180_pairs:,} pairs; "
        f"e180: {e180_groups:,} groups / {e180_pairs:,} pairs = {100*e180_pair_share:.2f}%)"
    )

    # Sample 1 deterministic pair per replicate group, up to 12,000 train and 4,000 val
    rng = np.random.default_rng(SEED)
    pair_rows: list[dict[str, Any]] = []
    for key, g in df_rep.groupby(grp_cols, dropna=False, sort=False):
        if len(g) < 2:
            continue
        # Deterministic pick of first 2 distinct observations sorted by obs_id
        gs = g.sort_values("obs_id")
        r1 = gs.iloc[0]
        r2 = gs.iloc[1]
        pair_rows.append(
            {
                "row1": int(r1["orig_row_idx"]),
                "row2": int(r2["orig_row_idx"]),
                "inchikey14": str(r1["inchikey14"]),
                "scaffold_group_id": str(r1["scaffold_group_id"]),
                "split": str(r1["split"]),
                "adduct": str(r1["adduct"]),
                "instrument_type": str(r1["instrument_type"]),
                "instrument_class": str(r1["instrument_class"]),
                "ingest_lib": str(r1["ingest_lib"]),
                "ce_kind": str(r1["ce_kind"]),
                "ce_key": str(r1["ce_key"]),
                "precursor_mz": float(r1["precursor_mz"]),
                "num_peaks_1": int(r1["num_peaks"]),
                "num_peaks_2": int(r2["num_peaks"]),
                "peak_count_raw_1": int(r1["peak_count_raw"]),
                "peak_count_raw_2": int(r2["peak_count_raw"]),
                "peak_discarded_share_1": float(r1["peak_discarded_share"]),
                "peak_discarded_share_2": float(r2["peak_discarded_share"]),
                "is_e180": bool(r1["ingest_lib"] == "enveda-180"),
            }
        )
    df_pairs_all = pd.DataFrame(pair_rows)

    def _cap_and_sample(sub: pd.DataFrame, max_n: int, rng_local: np.random.Generator) -> pd.DataFrame:
        # Enforce e180 <= 25% strictly
        non_e = sub[~sub["is_e180"]]
        e180 = sub[sub["is_e180"]]
        max_e = min(len(e180), int(math.floor(MAX_E180_SHARE * max_n)))
        max_non = min(len(non_e), max_n - max_e)
        # Re-check cap in case non_e is small
        if max_e > 0 and max_non > 0:
            max_e = min(max_e, int(math.floor(max_non * MAX_E180_SHARE / (1.0 - MAX_E180_SHARE))))
        idx_non = rng_local.choice(len(non_e), size=max_non, replace=False) if len(non_e) > max_non else np.arange(len(non_e))
        idx_e = rng_local.choice(len(e180), size=max_e, replace=False) if len(e180) > max_e else np.arange(len(e180))
        out_df = pd.concat([non_e.iloc[idx_non], e180.iloc[idx_e]], ignore_index=True)
        return out_df

    df_pairs_tr = _cap_and_sample(df_pairs_all[df_pairs_all["split"] == "train"], 12000, rng)
    df_pairs_va = _cap_and_sample(df_pairs_all[df_pairs_all["split"] == "val"], 4000, rng)
    df_pairs_sample = pd.concat([df_pairs_tr, df_pairs_va], ignore_index=True)

    tr_e180_share = float(df_pairs_tr["is_e180"].mean())
    va_e180_share = float(df_pairs_va["is_e180"].mean())
    assert tr_e180_share <= MAX_E180_SHARE + 1e-9, f"Train e180 share {tr_e180_share} > 0.25"
    assert va_e180_share <= MAX_E180_SHARE + 1e-9, f"Val e180 share {va_e180_share} > 0.25"

    WORK_OUT.mkdir(parents=True, exist_ok=True)
    pairs_path = WORK_OUT / "replicate_pairs_sample.parquet"
    df_pairs_sample.to_parquet(pairs_path, index=False)

    task1_report = {
        "total_replicate_groups": total_groups,
        "total_replicate_pairs": total_pairs,
        "non_e180_replicate_groups": non_e180_groups,
        "non_e180_replicate_pairs": non_e180_pairs,
        "e180_replicate_groups": e180_groups,
        "e180_replicate_pairs": e180_pairs,
        "e180_pair_share_all": round(e180_pair_share, 6),
        "unique_molecules_in_cohort": int(len(ik14_to_smi)),
        "unique_scaffolds_train": int(len(tr_scaf)),
        "unique_scaffolds_val": int(len(va_scaf)),
        "scaffold_overlap_train_val": 0,
        "ik14_overlap_train_val": 0,
        "sampled_train_pairs": int(len(df_pairs_tr)),
        "sampled_val_pairs": int(len(df_pairs_va)),
        "sampled_train_e180_share": round(tr_e180_share, 6),
        "sampled_val_e180_share": round(va_e180_share, 6),
        "by_instrument_class_groups": {
            str(k): int(v) for k, v in grp_sizes.groupby("instrument_class").size().sort_values(ascending=False).items()
        },
        "by_ce_kind_groups": {
            str(k): int(v) for k, v in grp_sizes.groupby("ce_kind").size().sort_values(ascending=False).items()
        },
        "top_ingest_libs_groups": {
            str(k): int(v) for k, v in grp_sizes.groupby("ingest_lib").size().sort_values(ascending=False).head(12).items()
        },
        "sample_artifact_path": str(pairs_path.relative_to(ROOT)),
        "sample_artifact_sha256": sha256_file(pairs_path),
    }

    # --- Task 2: Empirical & Parametric Detection/Censoring Curves ---
    log(f"Task 2: Reading MS2 peaks for {len(df_pairs_sample):,} sampled replicate pairs...")
    needed = set(df_pairs_sample["row1"].tolist()) | set(df_pairs_sample["row2"].tolist())
    spec_map = read_spectra_by_row_indices(manifest, combined_path, needed)
    log(f"  Loaded {len(spec_map):,} replicate spectra. Computing 10 mDa peak detection events...")

    obs_records: list[tuple] = []
    tol_da = 0.010  # 10 mDa
    for row in df_pairs_sample.itertuples(index=False):
        s1 = spec_map.get(row.row1)
        s2 = spec_map.get(row.row2)
        if s1 is None or s2 is None:
            continue
        mz1, it1 = s1
        mz2, it2 = s2
        prec = row.precursor_mz
        # Filter to MS2 fragment region (< prec - 1.5 Da) and positive intensities
        m1 = (mz1 < prec - 1.5) & (it1 > 0) & np.isfinite(mz1) & np.isfinite(it1)
        m2 = (mz2 < prec - 1.5) & (it2 > 0) & np.isfinite(mz2) & np.isfinite(it2)
        mz1, it1 = mz1[m1], it1[m1]
        mz2, it2 = mz2[m2], it2[m2]
        if len(mz1) == 0 or len(mz2) == 0:
            continue
        # Normalize intensities to max=1.0 within fragment region if needed (already normalized in combined.parquet)
        # Keep top-64 peaks in rep1 to avoid huge noise tails dominating memory while preserving low-intensity bins
        if len(mz1) > 64:
            top_idx = np.argpartition(it1, -64)[-64:]
            mz1, it1 = mz1[top_idx], it1[top_idx]
        # Sort rep2 mz for fast searchsorted
        ord2 = np.argsort(mz2)
        mz2_s = mz2[ord2]

        # Direction rep1 -> rep2
        pos = np.searchsorted(mz2_s, mz1)
        det = np.zeros(len(mz1), dtype=np.int8)
        for i in range(len(mz1)):
            p = pos[i]
            hit = False
            if p < len(mz2_s) and abs(mz2_s[p] - mz1[i]) <= tol_da:
                hit = True
            elif p > 0 and abs(mz2_s[p - 1] - mz1[i]) <= tol_da:
                hit = True
            det[i] = 1 if hit else 0

        is_tr = 1 if row.split == "train" else 0
        for i in range(len(mz1)):
            obs_records.append(
                (
                    is_tr,
                    int(det[i]),
                    float(it1[i]),
                    float(mz1[i]),
                    float(prec),
                    int(row.num_peaks_2),
                    int(row.peak_count_raw_2),
                    float(row.peak_discarded_share_2),
                    row.instrument_class,
                    row.ce_kind,
                )
            )

    df_obs = pd.DataFrame(
        obs_records,
        columns=[
            "is_train",
            "detected",
            "intensity_rep1",
            "mz",
            "precursor_mz",
            "num_peaks_rep2",
            "peak_count_raw_rep2",
            "peak_discarded_share_rep2",
            "instrument_class",
            "ce_kind",
        ],
    )
    del obs_records, spec_map
    log(f"  Extracted {len(df_obs):,} fragment-peak detection events (train={int((df_obs['is_train']==1).sum()):,}, val={int((df_obs['is_train']==0).sum()):,}).")

    # Empirical detection curves on val split (and train split)
    def empirical_table(df_sub: pd.DataFrame, col: str, bins: list[float] | None = None, labels: list[str] | None = None) -> list[dict[str, Any]]:
        if bins is not None:
            cat = pd.cut(df_sub[col], bins=bins, labels=labels, right=False, include_lowest=True)
        else:
            cat = df_sub[col].astype(str)
        out_tbl = []
        for k, g in df_sub.groupby(cat, observed=False):
            if len(g) == 0:
                continue
            out_tbl.append(
                {
                    "bin": str(k),
                    "n_peaks": int(len(g)),
                    "p_detect": round(float(g["detected"].mean()), 5),
                }
            )
        return out_tbl

    df_tr_obs = df_obs[df_obs["is_train"] == 1].reset_index(drop=True)
    df_va_obs = df_obs[df_obs["is_train"] == 0].reset_index(drop=True)

    emp_curves = {
        "by_intensity_rep1": empirical_table(
            df_va_obs,
            "intensity_rep1",
            bins=[0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.01],
            labels=["[0,0.01)", "[0.01,0.02)", "[0.02,0.05)", "[0.05,0.10)", "[0.10,0.20)", "[0.20,0.50)", "[0.50,1.0]"],
        ),
        "by_mz": empirical_table(
            df_va_obs,
            "mz",
            bins=[0.0, 100.0, 200.0, 350.0, 500.0, 5000.0],
            labels=["<100", "100-200", "200-350", "350-500", ">=500"],
        ),
        "by_num_peaks_rep2": empirical_table(
            df_va_obs,
            "num_peaks_rep2",
            bins=[0, 10, 25, 50, 100, 100000],
            labels=["<10", "10-25", "25-50", "50-100", ">=100"],
        ),
        "by_peak_count_raw_rep2": empirical_table(
            df_va_obs,
            "peak_count_raw_rep2",
            bins=[0, 20, 60, 150, 1000000],
            labels=["<20", "20-60", "60-150", ">=150"],
        ),
        "by_peak_discarded_share_rep2": empirical_table(
            df_va_obs,
            "peak_discarded_share_rep2",
            bins=[0.0, 0.05, 0.20, 0.50, 1.01],
            labels=["<0.05", "0.05-0.20", "0.20-0.50", ">=0.50"],
        ),
        "by_instrument_class": empirical_table(df_va_obs, "instrument_class"),
        "by_ce_kind": empirical_table(df_va_obs, "ce_kind"),
    }

    # Fit parametric logistic censoring curves strictly on train-split replicates
    inst_cats = sorted(df_tr_obs["instrument_class"].astype(str).unique().tolist())
    ce_cats = sorted(df_tr_obs["ce_kind"].astype(str).unique().tolist())

    X_tr_full = build_censoring_design(df_tr_obs, inst_cats, ce_cats, include_raw_peak_meta=True)
    X_va_full = build_censoring_design(df_va_obs, inst_cats, ce_cats, include_raw_peak_meta=True)
    X_tr_dep = build_censoring_design(df_tr_obs, inst_cats, ce_cats, include_raw_peak_meta=False)
    X_va_dep = build_censoring_design(df_va_obs, inst_cats, ce_cats, include_raw_peak_meta=False)
    X_tr_int = X_tr_dep[:, :2]  # intensity-only baseline (log_i, log_i^2)
    X_va_int = X_va_dep[:, :2]

    y_tr = df_tr_obs["detected"].to_numpy(dtype=np.int32)
    y_va = df_va_obs["detected"].to_numpy(dtype=np.int32)

    clf_full = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")
    clf_full.fit(X_tr_full, y_tr)
    p_va_full = clf_full.predict_proba(X_va_full)[:, 1]

    clf_dep = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")
    clf_dep.fit(X_tr_dep, y_tr)
    p_va_dep = clf_dep.predict_proba(X_va_dep)[:, 1]

    clf_int = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")
    clf_int.fit(X_tr_int, y_tr)
    p_va_int = clf_int.predict_proba(X_va_int)[:, 1]

    def eval_cal(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
        return {
            "brier": round(float(brier_score_loss(y, p)), 6),
            "log_loss": round(float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))), 6),
            "ece_15": round(compute_ece(y, p, n_bins=15), 6),
            "roc_auc": round(float(roc_auc_score(y, p)), 6),
            "mean_pred": round(float(p.mean()), 6),
            "mean_true": round(float(y.mean()), 6),
        }

    # Intensity thresholds where P(detect) >= 0.90 vs <= 0.50 across instruments
    # Evaluate on a fine intensity grid using clf_full at median instrument-specific acquisition metadata
    grid_i = np.geomspace(1e-4, 1.0, 2000)
    thresholds_by_inst: dict[str, dict[str, Any]] = {}
    for inst in inst_cats:
        sub_inst = df_va_obs[df_va_obs["instrument_class"] == inst]
        if len(sub_inst) < 100:
            continue
        med_np = float(sub_inst["num_peaks_rep2"].median())
        med_raw = float(sub_inst["peak_count_raw_rep2"].median())
        med_disc = float(sub_inst["peak_discarded_share_rep2"].median())
        med_prec = float(sub_inst["precursor_mz"].median())
        med_mz = min(200.0, 0.5 * med_prec)
        mode_ce = str(sub_inst["ce_kind"].mode().iloc[0])

        grid_df = pd.DataFrame(
            {
                "intensity_rep1": grid_i,
                "mz": np.full_like(grid_i, med_mz),
                "precursor_mz": np.full_like(grid_i, med_prec),
                "num_peaks_rep2": np.full_like(grid_i, med_np),
                "peak_count_raw_rep2": np.full_like(grid_i, med_raw),
                "peak_discarded_share_rep2": np.full_like(grid_i, med_disc),
                "instrument_class": [inst] * len(grid_i),
                "ce_kind": [mode_ce] * len(grid_i),
            }
        )
        Xg = build_censoring_design(grid_df, inst_cats, ce_cats, include_raw_peak_meta=True)
        pg = clf_full.predict_proba(Xg)[:, 1]
        idx_90 = np.where(pg >= 0.90)[0]
        idx_50 = np.where(pg <= 0.50)[0]
        i_90 = float(grid_i[idx_90[0]]) if len(idx_90) > 0 else None
        i_50 = float(grid_i[idx_50[-1]]) if len(idx_50) > 0 else None
        thresholds_by_inst[inst] = {
            "n_val_peaks": int(len(sub_inst)),
            "overall_p_detect": round(float(sub_inst["detected"].mean()), 5),
            "median_num_peaks": round(med_np, 1),
            "intensity_p_ge_090": round(i_90, 5) if i_90 is not None else None,
            "intensity_p_le_050": round(i_50, 5) if i_50 is not None else None,
            "p_detect_at_005": round(float(pg[np.argmin(np.abs(grid_i - 0.05))]), 5),
            "p_detect_at_010": round(float(pg[np.argmin(np.abs(grid_i - 0.10))]), 5),
            "p_detect_at_050": round(float(pg[np.argmin(np.abs(grid_i - 0.50))]), 5),
        }

    deployable_model = {
        "coef": clf_dep.coef_[0].tolist(),
        "intercept": float(clf_dep.intercept_[0]),
        "inst_cats": inst_cats,
        "ce_cats": ce_cats,
    }

    task2_report = {
        "n_train_peak_events": int(len(df_tr_obs)),
        "n_val_peak_events": int(len(df_va_obs)),
        "match_tol_da": tol_da,
        "empirical_val_curves": emp_curves,
        "val_calibration": {
            "full_censoring_logistic": eval_cal(y_va, p_va_full),
            "deployable_acq_logistic": eval_cal(y_va, p_va_dep),
            "intensity_only_logistic": eval_cal(y_va, p_va_int),
            "constant_base_rate": eval_cal(y_va, np.full_like(p_va_full, float(y_tr.mean()))),
        },
        "thresholds_by_instrument_class": thresholds_by_inst,
    }

    log(
        f"  Val calibration (full): Brier={task2_report['val_calibration']['full_censoring_logistic']['brier']:.4f}, "
        f"LogLoss={task2_report['val_calibration']['full_censoring_logistic']['log_loss']:.4f}, "
        f"ECE={task2_report['val_calibration']['full_censoring_logistic']['ece_15']:.4f}, "
        f"AUC={task2_report['val_calibration']['full_censoring_logistic']['roc_auc']:.4f}"
    )
    return task1_report, task2_report, deployable_model


# ---------------------------------------------------------------------------
# Task 3: Top-48 MS2 Peak Co-Occurrence & Conditional Mutual Information (CMI)
# ---------------------------------------------------------------------------
def _precursor_mass_bin(pmz: float) -> int:
    if pmz <= 250.0:
        return 0
    if pmz <= 400.0:
        return 1
    if pmz <= 600.0:
        return 2
    return 3


def run_task3_cmi_and_isomer_cooc(
    manifest: OpenedPathManifest,
    df_unbanned: pd.DataFrame,
    combined_path: Path,
) -> dict[str, Any]:
    """Task 3: Pairwise MI, Conditional Entropy Reduction, & Close-Isomer Co-Occurrence Discrimination."""
    log("Task 3: Sampling 30,000 non-enveda-180 real spectra for Top-48 Peak Co-Occurrence & CMI...")
    rng = np.random.default_rng(SEED + 3)

    df_ne = df_unbanned[
        (df_unbanned["ingest_lib"] != "enveda-180")
        & (df_unbanned["num_peaks"] >= 6)
        & np.isfinite(df_unbanned["precursor_mz"])
        & df_unbanned["ionization_mode"].isin(["positive", "negative"])
    ].copy()

    # Sample up to 30,000 spectra, 1 per inchikey14 where possible to avoid replicate inflation of MI!
    df_ne_dedup = df_ne.sample(frac=1.0, random_state=SEED + 3).drop_duplicates("inchikey14", keep="first")
    n_cmi = min(30000, len(df_ne_dedup))
    df_cmi = df_ne_dedup.iloc[:n_cmi].copy().reset_index(drop=True)

    # Murcko scaffold split (80/20) for out-of-sample conditional entropy evaluation
    ik_smi_cmi = dict(zip(df_cmi["inchikey14"], df_cmi["normalized_smiles"]))
    ik_scaf_cmi = compute_murcko_scaffolds(ik_smi_cmi, max_workers=4)
    df_cmi["scaffold_group_id"] = df_cmi["inchikey14"].map(ik_scaf_cmi)
    df_cmi["is_train"] = [
        deterministic_train_mask(s, train_frac=0.80, salt="s0_peak_cmi_v1") for s in df_cmi["scaffold_group_id"]
    ]
    df_cmi["mass_bin"] = [_precursor_mass_bin(float(x)) for x in df_cmi["precursor_mz"]]
    df_cmi["pol_id"] = (df_cmi["ionization_mode"] == "positive").astype(np.int32)
    df_cmi["stratum"] = df_cmi["mass_bin"] * 2 + df_cmi["pol_id"]

    needed_rows = set(df_cmi["orig_row_idx"].tolist())
    spec_map = read_spectra_by_row_indices(manifest, combined_path, needed_rows)

    # Extract top-48 fragment peaks in descending m/z order, discretized to 0.02 Da neutral-loss bins
    nl_seqs: list[list[int]] = []
    strata: list[int] = []
    is_tr_list: list[bool] = []
    nl_counter_002: Counter[int] = Counter()
    nl_counter_001: Counter[int] = Counter()

    for row in df_cmi.itertuples(index=False):
        sp = spec_map.get(row.orig_row_idx)
        if sp is None:
            continue
        mz, it = sp
        prec = float(row.precursor_mz)
        m = (mz < prec - 1.5) & (mz > 10.0) & (it > 0) & np.isfinite(mz) & np.isfinite(it)
        mz, it = mz[m], it[m]
        if len(mz) < 4:
            continue
        if len(mz) > 48:
            top = np.argpartition(it, -48)[-48:]
            mz, it = mz[top], it[top]
        # Descending m/z order -> ascending neutral-loss order!
        ord_desc = np.argsort(-mz)
        mz = mz[ord_desc]
        nl_002 = np.rint((prec - mz) / 0.02).astype(np.int64)
        nl_001 = np.rint((prec - mz) / 0.01).astype(np.int64)
        # Deduplicate adjacent identical bins while preserving order
        seq_002: list[int] = []
        seen_local: set[int] = set()
        for tok in nl_002.tolist():
            if tok not in seen_local:
                seen_local.add(tok)
                seq_002.append(tok)
        if len(seq_002) < 4:
            continue
        nl_seqs.append(seq_002)
        strata.append(int(row.stratum))
        is_tr_list.append(bool(row.is_train))
        if row.is_train:
            nl_counter_002.update(seq_002)
            nl_counter_001.update(set(nl_001.tolist()))

    del spec_map
    n_valid = len(nl_seqs)
    strata_arr = np.asarray(strata, dtype=np.int32)
    is_tr_arr = np.asarray(is_tr_list, dtype=bool)
    log(f"  Extracted {n_valid:,} valid non-e180 top-48 MS2 sequences (train={int(is_tr_arr.sum()):,}, val={int((~is_tr_arr).sum()):,}).")

    # (a) Pairwise MI among top-128 frequent 0.02 Da neutral-loss tokens controlling for (mass_bin, polarity)
    V_MI = 128
    top_tokens_mi = [tok for tok, _ in nl_counter_002.most_common(V_MI)]
    tok_to_mi = {tok: i for i, tok in enumerate(top_tokens_mi)}

    X_bin = np.zeros((n_valid, V_MI), dtype=np.float32)
    for idx_s, seq in enumerate(nl_seqs):
        for tok in seq:
            j = tok_to_mi.get(tok)
            if j is not None:
                X_bin[idx_s, j] = 1.0

    def _compute_conditional_pairwise_mi(X_mat: np.ndarray, strat: np.ndarray) -> np.ndarray:
        """Exact conditional pairwise MI I(X_i; X_j | stratum) in bits over all pairs i < j."""
        v = X_mat.shape[1]
        mi_sum = np.zeros((v, v), dtype=np.float64)
        n_tot = float(len(X_mat))
        eps = 1e-12
        for st in np.unique(strat):
            m = strat == st
            ns = float(m.sum())
            if ns < 50:
                continue
            w = ns / n_tot
            Xs = X_mat[m]
            p1 = Xs.mean(axis=0, dtype=np.float64)  # (v,)
            p0 = 1.0 - p1
            p11 = (Xs.T @ Xs).astype(np.float64) / ns  # (v, v)
            p10 = p1[:, None] - p11
            p01 = p1[None, :] - p11
            p00 = 1.0 - p1[:, None] - p1[None, :] + p11

            def _term(pxy: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
                safe = pxy > eps
                denom = np.maximum(px * py, eps)
                out = np.zeros_like(pxy)
                out[safe] = pxy[safe] * np.log2(pxy[safe] / denom[safe])
                return out

            mi_s = (
                _term(p11, p1[:, None], p1[None, :])
                + _term(p10, p1[:, None], p0[None, :])
                + _term(p01, p0[:, None], p1[None, :])
                + _term(p00, p0[:, None], p0[None, :])
            )
            mi_sum += w * np.maximum(mi_s, 0.0)
        return mi_sum

    mi_real = _compute_conditional_pairwise_mi(X_bin, strata_arr)
    # Null control: permute each peak column independently within each (mass_bin, polarity) stratum
    X_null = X_bin.copy()
    for st in np.unique(strata_arr):
        idx_st = np.where(strata_arr == st)[0]
        for j in range(V_MI):
            X_null[idx_st, j] = X_null[rng.permutation(idx_st), j]
    mi_null = _compute_conditional_pairwise_mi(X_null, strata_arr)

    iu = np.triu_indices(V_MI, k=1)
    mi_real_u = mi_real[iu]
    mi_null_u = mi_null[iu]
    mi_excess_u = mi_real_u - mi_null_u

    # Top 10 co-occurring neutral-loss pairs
    top_pair_idx = np.argsort(-mi_excess_u)[:10]
    top_pairs = []
    for k in top_pair_idx:
        i, j = int(iu[0][k]), int(iu[1][k])
        top_pairs.append(
            {
                "nl_a_da": round(top_tokens_mi[i] * 0.02, 2),
                "nl_b_da": round(top_tokens_mi[j] * 0.02, 2),
                "mi_bits": round(float(mi_real_u[k]), 5),
                "null_mi_bits": round(float(mi_null_u[k]), 5),
                "excess_mi_bits": round(float(mi_excess_u[k]), 5),
            }
        )

    # (b) Out-of-sample Conditional Entropy Reduction H(p_t | stratum) - H(p_t | p_{t-1}, stratum)
    # AND conditioning on top-3 higher-mass peaks, WITH independent-peak sorted-order null!
    V_AR = 200  # top 200 neutral-loss 0.02 Da tokens + OTHER (index 200)
    top_tokens_ar = [tok for tok, _ in nl_counter_002.most_common(V_AR)]
    tok_to_ar = {tok: i for i, tok in enumerate(top_tokens_ar)}
    OTHER = V_AR
    VOCAB = V_AR + 1

    # Map sequences to vocab indices (preserving descending m/z -> ascending neutral-loss order)
    def _eval_ar_cross_entropy(seqs_tr: list[list[int]], strat_tr: list[int], seqs_va: list[list[int]], strat_va: list[int]) -> dict[str, float]:
        # Unigram P(p_t | stratum)
        uni_cnt = np.ones((8, VOCAB), dtype=np.float64) * 0.5  # Jeffreys smoothing
        # Bigram P(p_t | p_{t-1}, stratum)
        bi_cnt = np.zeros((8, VOCAB, VOCAB), dtype=np.float64)
        # Order-3 context: interpolated mixture of P(p_t | p_{t-1}, st), P(p_t | p_{t-2}, st), P(p_t | p_{t-3}, st)
        # plus exact 2-step (p_{t-2}, p_{t-1}) -> p_t with backoff
        lag2_cnt = np.zeros((8, VOCAB, VOCAB), dtype=np.float64)
        lag3_cnt = np.zeros((8, VOCAB, VOCAB), dtype=np.float64)
        tri_cnt: dict[tuple[int, int, int], Counter[int]] = defaultdict(Counter)

        for seq, st in zip(seqs_tr, strat_tr):
            for idx_t, tok in enumerate(seq):
                uni_cnt[st, tok] += 1.0
                if idx_t >= 1:
                    bi_cnt[st, seq[idx_t - 1], tok] += 1.0
                if idx_t >= 2:
                    lag2_cnt[st, seq[idx_t - 2], tok] += 1.0
                    tri_cnt[(st, seq[idx_t - 2], seq[idx_t - 1])][tok] += 1
                if idx_t >= 3:
                    lag3_cnt[st, seq[idx_t - 3], tok] += 1.0

        p_uni = uni_cnt / uni_cnt.sum(axis=1, keepdims=True)
        # Interpolated bigram: (cnt + alpha * p_uni) / (row_sum + alpha)
        alpha1 = 5.0
        bi_row = bi_cnt.sum(axis=2, keepdims=True)
        p_bi = (bi_cnt + alpha1 * p_uni[:, None, :]) / (bi_row + alpha1)

        lag2_row = lag2_cnt.sum(axis=2, keepdims=True)
        p_lag2 = (lag2_cnt + alpha1 * p_uni[:, None, :]) / (lag2_row + alpha1)

        lag3_row = lag3_cnt.sum(axis=2, keepdims=True)
        p_lag3 = (lag3_cnt + alpha1 * p_uni[:, None, :]) / (lag3_row + alpha1)

        # Evaluate cross-entropy on val tokens (idx_t >= 1 so all models score the exact same token set!)
        h0_sum = 0.0
        h1_sum = 0.0
        h3_sum = 0.0
        n_tok = 0
        alpha3 = 10.0
        for seq, st in zip(seqs_va, strat_va):
            for idx_t in range(1, len(seq)):
                tok = seq[idx_t]
                p0 = p_uni[st, tok]
                p1 = p_bi[st, seq[idx_t - 1], tok]
                # Top-3 higher-mass peaks context: combine exact trigram backoff + lag2 + lag3
                if idx_t >= 2:
                    c3 = tri_cnt.get((st, seq[idx_t - 2], seq[idx_t - 1]))
                    if c3:
                        tot3 = sum(c3.values())
                        p_tri = (c3.get(tok, 0) + alpha3 * p1) / (tot3 + alpha3)
                    else:
                        p_tri = p1
                    p2 = p_lag2[st, seq[idx_t - 2], tok]
                    if idx_t >= 3:
                        p3 = p_lag3[st, seq[idx_t - 3], tok]
                        p_top3 = 0.65 * p_tri + 0.25 * p2 + 0.10 * p3
                    else:
                        p_top3 = 0.75 * p_tri + 0.25 * p2
                else:
                    p_top3 = p1

                h0_sum += -math.log2(max(p0, 1e-12))
                h1_sum += -math.log2(max(p1, 1e-12))
                h3_sum += -math.log2(max(p_top3, 1e-12))
                n_tok += 1

        h0 = h0_sum / max(n_tok, 1)
        h1 = h1_sum / max(n_tok, 1)
        h3 = h3_sum / max(n_tok, 1)
        return {
            "n_val_tokens": n_tok,
            "H_marginal_bits": round(h0, 5),
            "H_cond_prev1_bits": round(h1, 5),
            "H_cond_top3_bits": round(h3, 5),
            "delta_H_prev1_bits": round(h0 - h1, 5),
            "delta_H_top3_bits": round(h0 - h3, 5),
            "delta_H_top3_over_prev1_bits": round(h1 - h3, 5),
        }

    # Real sequences (mapped to AR vocab, keeping only in-vocab tokens for clean ordering test, plus full with OTHER)
    seqs_ar_full = [[tok_to_ar.get(tok, OTHER) for tok in seq] for seq in nl_seqs]
    seqs_tr_real = [s for s, t in zip(seqs_ar_full, is_tr_list) if t]
    strat_tr_real = [st for st, t in zip(strata, is_tr_list) if t]
    seqs_va_real = [s for s, t in zip(seqs_ar_full, is_tr_list) if not t]
    strat_va_real = [st for st, t in zip(strata, is_tr_list) if not t]
    ar_real_full = _eval_ar_cross_entropy(seqs_tr_real, strat_tr_real, seqs_va_real, strat_va_real)

    # Crucially: isolate TRUE chemical cascade dependency from trivial descending-mass sorting constraint!
    # Build independent-peak null spectra: within each stratum, sample peaks independently from marginal
    # probabilities of the top-200 tokens (matching each spectrum's token count), then sort by ascending NL (descending m/z).
    seqs_ar_invocab = [[tok_to_ar[tok] for tok in seq if tok in tok_to_ar] for seq in nl_seqs]
    # Also map vocab index -> actual NL value so we can sort null draws in descending m/z order!
    ar_nl_val = np.asarray(top_tokens_ar, dtype=np.int64)

    # Filter to sequences with >= 3 in-vocab tokens
    inv_tr_real, inv_st_tr = [], []
    inv_va_real, inv_st_va = [], []
    for s, st, is_t in zip(seqs_ar_invocab, strata, is_tr_list):
        if len(s) >= 3:
            if is_t:
                inv_tr_real.append(s)
                inv_st_tr.append(st)
            else:
                inv_va_real.append(s)
                inv_st_va.append(st)
    ar_real_invocab = _eval_ar_cross_entropy(inv_tr_real, inv_st_tr, inv_va_real, inv_st_va)

    # Generate independent-peak sorted null matching exact stratum & length distribution
    strat_tok_probs: dict[int, np.ndarray] = {}
    for st in range(8):
        cnt = np.ones(V_AR, dtype=np.float64) * 1e-3
        for s, st_i in zip(inv_tr_real, inv_st_tr):
            if st_i == st:
                for tok in s:
                    cnt[tok] += 1.0
        strat_tok_probs[st] = cnt / cnt.sum()

    def _draw_sorted_null(seqs_ref: list[list[int]], strat_ref: list[int]) -> list[list[int]]:
        out_null = []
        for s, st in zip(seqs_ref, strat_ref):
            k = min(len(s), V_AR)
            drawn = rng.choice(V_AR, size=k, replace=False, p=strat_tok_probs[st])
            # Sort by ascending neutral loss (= descending m/z)
            drawn = drawn[np.argsort(ar_nl_val[drawn])]
            out_null.append(drawn.tolist())
        return out_null

    inv_tr_null = _draw_sorted_null(inv_tr_real, inv_st_tr)
    inv_va_null = _draw_sorted_null(inv_va_real, inv_st_va)
    ar_null_sorted = _eval_ar_cross_entropy(inv_tr_null, inv_st_tr, inv_va_null, inv_st_va)

    true_chem_delta_h1 = round(ar_real_invocab["delta_H_prev1_bits"] - ar_null_sorted["delta_H_prev1_bits"], 5)
    true_chem_delta_h3 = round(ar_real_invocab["delta_H_top3_bits"] - ar_null_sorted["delta_H_top3_bits"], 5)

    log(
        f"  Pairwise MI (bits): mean={float(mi_real_u.mean()):.5f} (null={float(mi_null_u.mean()):.5f}, "
        f"excess={float(mi_excess_u.mean()):.5f}), 95th={float(np.percentile(mi_excess_u, 95)):.5f}, max={float(mi_excess_u.max()):.5f}"
    )
    log(
        f"  AR Entropy Reduction (in-vocab): real ΔH1={ar_real_invocab['delta_H_prev1_bits']:.4f} vs sorted-null ΔH1={ar_null_sorted['delta_H_prev1_bits']:.4f} "
        f"=> TRUE chem cascade ΔH1={true_chem_delta_h1:+.4f} bits, ΔH3={true_chem_delta_h3:+.4f} bits"
    )

    # (c) Matched measured non-e180 same-formula close-isomer pairs (Tanimoto >= 0.50):
    # Test whether 2nd-order peak co-occurrence features add discrimination beyond marginal peak vectors!
    log("  Task 3(c): Testing 2nd-order peak co-occurrence on matched measured non-e180 close-isomer pairs...")
    df_iso = df_unbanned[
        (df_unbanned["ingest_lib"] != "enveda-180")
        & (df_unbanned["num_peaks"] >= 6)
        & np.isfinite(df_unbanned["precursor_mz"])
        & df_unbanned["molecular_formula"].notna()
    ].copy()
    iso_grp_cols = ["molecular_formula", "adduct", "instrument_class", "ingest_lib"]

    # Keep groups with >= 2 distinct inchikey14
    n_ik_grp = df_iso.groupby(iso_grp_cols, dropna=False)["inchikey14"].transform("nunique")
    df_iso = df_iso[n_ik_grp >= 2].copy()

    # For each (group, inchikey14), keep up to 2 distinct spectra (so we also get same-molecule replicate pairs in the same groups!)
    df_iso["obs_id"] = df_iso["observation_key"].fillna("").astype(str) + "|" + df_iso["source_id"].fillna("").astype(str)
    df_iso = df_iso.drop_duplicates(subset=iso_grp_cols + ["inchikey14", "obs_id"], keep="first")

    # Compute Morgan r=2 fingerprints for molecules in these groups (sample up to 1,500 groups for speed)
    grp_keys = df_iso.groupby(iso_grp_cols, dropna=False).size().index.tolist()
    rng.shuffle(grp_keys)
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    # Cache stereo-stripped FPs
    fp_cache: dict[str, Any] = {}
    scaf_cache: dict[str, str] = {}

    def _get_fp_and_scaf(ik14: str, smi: str) -> tuple[Any, str]:
        if ik14 not in fp_cache:
            m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
            if m is None:
                fp_cache[ik14] = None
                scaf_cache[ik14] = ik14
            else:
                Chem.RemoveStereochemistry(m)
                fp_cache[ik14] = fpgen.GetFingerprint(m)
                try:
                    sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
                    scaf_cache[ik14] = sc if sc else ik14
                except Exception:
                    scaf_cache[ik14] = ik14
        return fp_cache[ik14], scaf_cache[ik14]

    # Collect matched same-molecule replicate pairs (y=1) and same-formula close-isomer pairs Tanimoto>=0.50 (y=0)
    # from the EXACT SAME acquisition groups (formula, adduct, instrument_class, ingest_lib)!
    pos_pairs: list[tuple[int, int, str]] = []  # (rowA1, rowA2, scaffold)
    neg_pairs: list[tuple[int, int, str, float]] = []  # (rowA, rowB, scaffold, tani)

    grouped_iso = df_iso.groupby(iso_grp_cols, dropna=False, sort=False)
    for gkey in grp_keys[:2500]:
        if len(pos_pairs) >= 3000 and len(neg_pairs) >= 3000:
            break
        g = grouped_iso.get_group(gkey)
        by_ik = {}
        for ik, sub in g.groupby("inchikey14", sort=False):
            by_ik[ik] = (sub["orig_row_idx"].tolist()[:2], str(sub["normalized_smiles"].iloc[0]))
        iks = list(by_ik.keys())
        if len(iks) < 2 or len(iks) > 40:
            continue
        # Same-molecule replicate pairs (positive class y=1)
        for ik in iks:
            rows_ik, smi_ik = by_ik[ik]
            if len(rows_ik) >= 2 and len(pos_pairs) < 3000:
                _, sc = _get_fp_and_scaf(ik, smi_ik)
                pos_pairs.append((int(rows_ik[0]), int(rows_ik[1]), sc))
        # Close-isomer pairs (negative class y=0, Tanimoto >= 0.50)
        fps = []
        for ik in iks:
            fp, sc = _get_fp_and_scaf(ik, by_ik[ik][1])
            fps.append((ik, fp, sc))
        added_g = 0
        for i in range(len(fps)):
            if fps[i][1] is None:
                continue
            for j in range(i + 1, len(fps)):
                if fps[j][1] is None:
                    continue
                tani = float(DataStructs.TanimotoSimilarity(fps[i][1], fps[j][1]))
                if tani >= 0.50:
                    rA = int(by_ik[fps[i][0]][0][0])
                    rB = int(by_ik[fps[j][0]][0][0])
                    neg_pairs.append((rA, rB, fps[i][2], tani))
                    added_g += 1
                    if added_g >= 5 or len(neg_pairs) >= 3000:
                        break
            if added_g >= 5 or len(neg_pairs) >= 3000:
                break

    needed_iso_rows = set()
    for r1, r2, _ in pos_pairs:
        needed_iso_rows.add(r1)
        needed_iso_rows.add(r2)
    for r1, r2, _, _ in neg_pairs:
        needed_iso_rows.add(r1)
        needed_iso_rows.add(r2)

    iso_spec_map = read_spectra_by_row_indices(manifest, combined_path, needed_iso_rows)
    row_to_prec = dict(zip(df_iso["orig_row_idx"], df_iso["precursor_mz"]))

    def _featurize_spec_1st_and_2nd(row_idx: int) -> tuple[dict[int, float], dict[int, float], dict[int, float]] | None:
        sp = iso_spec_map.get(row_idx)
        if sp is None:
            return None
        mz, it = sp
        prec = float(row_to_prec.get(row_idx, 0.0))
        m = (mz < prec - 1.5) & (mz > 10.0) & (it > 0) & np.isfinite(mz) & np.isfinite(it)
        mz, it = mz[m], it[m]
        if len(mz) < 3:
            return None
        if len(mz) > 48:
            top = np.argpartition(it, -48)[-48:]
            mz, it = mz[top], it[top]
        w = np.sqrt(it)
        w = w / (np.linalg.norm(w) + 1e-12)

        # 1st-order marginal m/z vector (0.02 Da bins)
        v_mz: dict[int, float] = {}
        for m_i, w_i in zip(mz, w):
            b = int(round(m_i / 0.02))
            v_mz[b] = v_mz.get(b, 0.0) + float(w_i)
        # 1st-order marginal neutral-loss vector (0.02 Da bins)
        v_nl: dict[int, float] = {}
        for m_i, w_i in zip(mz, w):
            b = int(round((prec - m_i) / 0.02))
            v_nl[b] = v_nl.get(b, 0.0) + float(w_i)

        # 2nd-order peak co-occurrence vector: pairwise mass-diff bins among top-24 peaks
        # weighted by sqrt(w_i * w_j)
        k2 = min(len(mz), 24)
        top2 = np.argsort(-w)[:k2]
        mz2 = mz[top2]
        w2 = w[top2]
        v_cooc: dict[int, float] = {}
        for a in range(k2):
            for b in range(a + 1, k2):
                dm = abs(mz2[a] - mz2[b])
                if dm >= 1.0:
                    db = int(round(dm / 0.02))
                    v_cooc[db] = v_cooc.get(db, 0.0) + math.sqrt(float(w2[a] * w2[b]))
        return v_mz, v_nl, v_cooc

    def _dict_cosine(a: dict[int, float], b: dict[int, float]) -> float:
        if not a or not b:
            return 0.0
        if len(a) > len(b):
            a, b = b, a
        dot = sum(v * b[k] for k, v in a.items() if k in b)
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        return dot / max(na * nb, 1e-12)

    def _dict_jaccard(a: dict[int, float], b: dict[int, float]) -> float:
        if not a or not b:
            return 0.0
        inter = len(a.keys() & b.keys())
        union = len(a.keys() | b.keys())
        return inter / max(union, 1)

    feat_cache: dict[int, tuple[dict[int, float], dict[int, float], dict[int, float]] | None] = {}
    for r in needed_iso_rows:
        feat_cache[r] = _featurize_spec_1st_and_2nd(r)

    pair_feats: list[list[float]] = []
    pair_y: list[int] = []
    pair_groups: list[str] = []

    for r1, r2, sc in pos_pairs:
        f1, f2 = feat_cache.get(r1), feat_cache.get(r2)
        if f1 is None or f2 is None:
            continue
        pair_feats.append(
            [
                _dict_cosine(f1[0], f2[0]),
                _dict_cosine(f1[1], f2[1]),
                _dict_jaccard(f1[0], f2[0]),
                _dict_cosine(f1[2], f2[2]),
                _dict_jaccard(f1[2], f2[2]),
            ]
        )
        pair_y.append(1)
        pair_groups.append(sc)

    for r1, r2, sc, _tani in neg_pairs:
        f1, f2 = feat_cache.get(r1), feat_cache.get(r2)
        if f1 is None or f2 is None:
            continue
        pair_feats.append(
            [
                _dict_cosine(f1[0], f2[0]),
                _dict_cosine(f1[1], f2[1]),
                _dict_jaccard(f1[0], f2[0]),
                _dict_cosine(f1[2], f2[2]),
                _dict_jaccard(f1[2], f2[2]),
            ]
        )
        pair_y.append(0)
        pair_groups.append(sc)

    X_iso = np.asarray(pair_feats, dtype=np.float64)
    y_iso = np.asarray(pair_y, dtype=np.int32)
    g_iso = np.asarray(pair_groups)

    # 5-fold scaffold-grouped CV comparing marginal-only vs marginal + 2nd-order co-occurrence
    gkf = GroupKFold(n_splits=5)
    oof_marg = np.zeros(len(y_iso), dtype=np.float64)
    oof_both = np.zeros(len(y_iso), dtype=np.float64)
    oof_cooc_only = np.zeros(len(y_iso), dtype=np.float64)

    for tr_i, va_i in gkf.split(X_iso, y_iso, g_iso):
        m_marg = LogisticRegression(C=1.0, max_iter=500).fit(X_iso[tr_i, :3], y_iso[tr_i])
        m_both = LogisticRegression(C=1.0, max_iter=500).fit(X_iso[tr_i, :], y_iso[tr_i])
        m_cooc = LogisticRegression(C=1.0, max_iter=500).fit(X_iso[tr_i, 3:], y_iso[tr_i])
        oof_marg[va_i] = m_marg.predict_proba(X_iso[va_i, :3])[:, 1]
        oof_both[va_i] = m_both.predict_proba(X_iso[va_i, :])[:, 1]
        oof_cooc_only[va_i] = m_cooc.predict_proba(X_iso[va_i, 3:])[:, 1]

    auc_marg = float(roc_auc_score(y_iso, oof_marg))
    auc_both = float(roc_auc_score(y_iso, oof_both))
    auc_cooc = float(roc_auc_score(y_iso, oof_cooc_only))
    ll_marg = float(log_loss(y_iso, np.clip(oof_marg, 1e-6, 1 - 1e-6)))
    ll_both = float(log_loss(y_iso, np.clip(oof_both, 1e-6, 1 - 1e-6)))

    # Scaffold-clustered bootstrap CI for delta_auc and delta_logloss
    uniq_g = np.unique(g_iso)
    g_to_idx = {g: np.where(g_iso == g)[0] for g in uniq_g}
    b_dauc = []
    b_dll = []
    for _ in range(500):
        samp_g = rng.choice(uniq_g, size=len(uniq_g), replace=True)
        idx = np.concatenate([g_to_idx[g] for g in samp_g])
        if len(np.unique(y_iso[idx])) < 2:
            continue
        b_dauc.append(roc_auc_score(y_iso[idx], oof_both[idx]) - roc_auc_score(y_iso[idx], oof_marg[idx]))
        b_dll.append(
            log_loss(y_iso[idx], np.clip(oof_marg[idx], 1e-6, 1 - 1e-6))
            - log_loss(y_iso[idx], np.clip(oof_both[idx], 1e-6, 1 - 1e-6))
        )

    log(
        f"  Task 3(c) Close-isomer discrimination (n_pos={int((y_iso==1).sum())}, n_neg={int((y_iso==0).sum())}): "
        f"AUC marginal={auc_marg:.4f} -> +cooc={auc_both:.4f} (Δ={auc_both-auc_marg:+.4f}), "
        f"LogLoss Δ={ll_marg-ll_both:+.4f}"
    )

    return {
        "n_non_e180_spectra": n_valid,
        "e180_share": 0.0,
        "pairwise_mi_top128_002da": {
            "mean_real_bits": round(float(mi_real_u.mean()), 6),
            "mean_null_bits": round(float(mi_null_u.mean()), 6),
            "mean_excess_bits": round(float(mi_excess_u.mean()), 6),
            "median_excess_bits": round(float(np.median(mi_excess_u)), 6),
            "p95_excess_bits": round(float(np.percentile(mi_excess_u, 95)), 6),
            "p99_excess_bits": round(float(np.percentile(mi_excess_u, 99)), 6),
            "max_excess_bits": round(float(mi_excess_u.max()), 6),
            "frac_pairs_gt_001_bits": round(float((mi_excess_u > 0.01).mean()), 5),
            "top_10_pairs": top_pairs,
        },
        "conditional_entropy_reduction_top48": {
            "full_vocab_with_other": ar_real_full,
            "invocab_top200_real": ar_real_invocab,
            "invocab_top200_sorted_indep_null": ar_null_sorted,
            "true_chemical_cascade_delta_H1_bits": true_chem_delta_h1,
            "true_chemical_cascade_delta_H3_bits": true_chem_delta_h3,
            "note": "Sorted-order independent null isolates true chemical peak-cascade dependency from the trivial descending-m/z ordering constraint.",
        },
        "close_isomer_cooccurrence_discrimination": {
            "n_same_mol_replicate_pairs": int((y_iso == 1).sum()),
            "n_close_isomer_pairs_tani_ge_050": int((y_iso == 0).sum()),
            "n_unique_scaffolds": int(len(uniq_g)),
            "roc_auc_marginal_only": round(auc_marg, 5),
            "roc_auc_cooc_only": round(auc_cooc, 5),
            "roc_auc_marginal_plus_cooc": round(auc_both, 5),
            "delta_roc_auc": round(auc_both - auc_marg, 5),
            "delta_roc_auc_ci95": [round(float(np.percentile(b_dauc, 2.5)), 5), round(float(np.percentile(b_dauc, 97.5)), 5)],
            "logloss_marginal_only": round(ll_marg, 5),
            "logloss_marginal_plus_cooc": round(ll_both, 5),
            "delta_logloss_gain": round(ll_marg - ll_both, 5),
            "delta_logloss_ci95": [round(float(np.percentile(b_dll, 2.5)), 5), round(float(np.percentile(b_dll, 97.5)), 5)],
        },
    }


# ---------------------------------------------------------------------------
# Task 4: Zero-CU Informative Peak-Absence Residual Check on dev04 S_sel
# ---------------------------------------------------------------------------
def _conditional_logit_fit(X: np.ndarray, groups: list[np.ndarray], ans_pos: list[int], offset: np.ndarray | None = None, l2: float = 1e-2, nonneg_last: bool = False) -> np.ndarray:
    """Fit conditional logit (Plackett-Luce) over same-formula choice sets with optional fixed offset."""
    d = X.shape[1]
    g_data = []
    for idx, ap in zip(groups, ans_pos):
        Xg = X[idx]
        off = offset[idx] if offset is not None else np.zeros(len(idx), dtype=np.float64)
        g_data.append((Xg, off, ap))

    def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        nll = 0.0
        grad = np.zeros(d, dtype=np.float64)
        for Xg, off, ap in g_data:
            logits = Xg @ w + off
            lse = special.logsumexp(logits)
            probs = np.exp(logits - lse)
            nll += float(lse - logits[ap])
            grad += Xg.T @ probs - Xg[ap]
        n = max(len(g_data), 1)
        nll = nll / n + 0.5 * l2 * float(np.dot(w, w))
        grad = grad / n + l2 * w
        return nll, grad

    bounds = [(None, None)] * d
    if nonneg_last and d >= 1:
        bounds[-1] = (0.0, None)
    res = optimize.minimize(loss_and_grad, np.zeros(d, dtype=np.float64), jac=True, method="L-BFGS-B", bounds=bounds)
    return res.x


def _per_mol_nll(logits: np.ndarray, groups: list[np.ndarray], ans_pos: list[int]) -> np.ndarray:
    out = np.empty(len(groups), dtype=np.float64)
    for i, (idx, ap) in enumerate(zip(groups, ans_pos)):
        lg = logits[idx]
        out[i] = float(special.logsumexp(lg) - lg[ap])
    return out


def _within_group_zscore(vals: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    out = np.zeros(len(vals), dtype=np.float64)
    for idx in groups:
        v = vals[idx]
        fin = np.isfinite(v)
        if fin.sum() >= 2:
            mu = float(np.mean(v[fin]))
            sd = float(np.std(v[fin]))
            if sd > 1e-12:
                out[idx[fin]] = (v[fin] - mu) / sd
            else:
                out[idx[fin]] = 0.0
    return out


def _within_group_rank_normal(vals: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    out = np.zeros(len(vals), dtype=np.float64)
    for idx in groups:
        v = vals[idx]
        fin = np.isfinite(v)
        k = int(fin.sum())
        if k >= 2:
            r = stats.rankdata(v[fin], method="average")
            u = r / (k + 1.0)
            out[idx[fin]] = stats.norm.ppf(np.clip(u, 1e-5, 1.0 - 1e-5))
    return out


def _cluster_bootstrap_ci(deltas: np.ndarray, clusters: np.ndarray, n_boot: int = 1000, seed: int = SEED) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    uniq = np.unique(clusters)
    c_to_idx = {c: np.where(clusters == c)[0] for c in uniq}
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        samp = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([c_to_idx[c] for c in samp])
        means[b] = float(np.mean(deltas[idx]))
    return {
        "mean": round(float(np.mean(deltas)), 6),
        "se": round(float(np.std(means, ddof=1)), 6),
        "ci95_lo": round(float(np.percentile(means, 2.5)), 6),
        "ci95_hi": round(float(np.percentile(means, 97.5)), 6),
    }


def _np_eq_cluster_ci(
    deltas: np.ndarray,
    datasets: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, float]:
    """Equal-weight NP_eq = 0.5 * enveda_0_4 + 0.5 * public_natural_products with scaffold-clustered bootstrap."""
    m_env = datasets == "enveda_natural_products"
    m_pub = datasets == "public_natural_products"
    pt = 0.5 * float(np.mean(deltas[m_env])) + 0.5 * float(np.mean(deltas[m_pub]))

    rng = np.random.default_rng(seed)
    uniq = np.unique(clusters[m_env | m_pub])
    c_env = {c: np.where((clusters == c) & m_env)[0] for c in uniq}
    c_pub = {c: np.where((clusters == c) & m_pub)[0] for c in uniq}
    boots = []
    for _ in range(n_boot):
        samp = rng.choice(uniq, size=len(uniq), replace=True)
        ie = np.concatenate([c_env[c] for c in samp if len(c_env[c]) > 0])
        ip = np.concatenate([c_pub[c] for c in samp if len(c_pub[c]) > 0])
        if len(ie) > 0 and len(ip) > 0:
            boots.append(0.5 * float(np.mean(deltas[ie])) + 0.5 * float(np.mean(deltas[ip])))
    arr = np.asarray(boots, dtype=np.float64)
    return {
        "mean": round(pt, 6),
        "se": round(float(np.std(arr, ddof=1)), 6),
        "ci95_lo": round(float(np.percentile(arr, 2.5)), 6),
        "ci95_hi": round(float(np.percentile(arr, 97.5)), 6),
    }


def run_task4_dev04_probe(
    manifest: OpenedPathManifest,
    deployable_model: dict[str, Any],
) -> dict[str, Any]:
    """Task 4: Zero-CU Informative Peak-Absence Residual Check on dev04 S_sel."""
    log("Task 4: Loading dev04 S_sel (70%, folds 0-4, excl. 8 inspected Enveda mols)...")
    cube_dir = INPUTS / "dev04_cube"
    mols = manifest.read_parquet(
        cube_dir / "molecules.parquet",
        columns=["molecule_id", "dataset", "fold", "is_dev04", "neutral_mass"],
        filters=[("is_dev04", "==", True)],
    )
    mols["fold"] = mols["fold"].astype(str)
    mols = mols[mols["dataset"].isin(DEV_DATASETS) & mols["fold"].isin(ALLOWED_FOLDS)].copy()
    assert set(mols["dataset"]).issubset(set(DEV_DATASETS))
    assert set(mols["fold"]).issubset(ALLOWED_FOLDS)

    # Load splits.parquet (component_id, scaffold_group_id) for the 4 allowlisted dev datasets
    sp_rows = []
    for ds, h in DEV_DS_HASHES.items():
        sp_path = INPUTS / "evaluation" / ds / h / "splits.parquet"
        sp = manifest.read_parquet(sp_path, columns=["case_id", "component_id", "scaffold_group_id"])
        sp["dataset"] = ds
        sp = sp.rename(columns={"case_id": "molecule_id"})
        sp_rows.append(sp)
    df_sp = pd.concat(sp_rows, ignore_index=True)
    mols = mols.merge(df_sp, on=["dataset", "molecule_id"], how="left")
    assert mols["component_id"].notna().all(), "Missing component_id!"

    # Apply EXACT S_sel split (global component_id, NO dataset prefix) & exclude 8 inspected Enveda mols
    mols["in_s_sel"] = [is_s_sel(str(c)) for c in mols["component_id"]]
    mols["is_inspected"] = mols["molecule_id"].isin(INSPECTED_ENVEDA_MOLS)
    n_dev04_total = int(len(mols))
    mols_sel = mols[mols["in_s_sel"] & (~mols["is_inspected"])].copy().reset_index(drop=True)
    assert not mols_sel["molecule_id"].isin(INSPECTED_ENVEDA_MOLS).any()
    assert mols_sel["in_s_sel"].all()
    log(f"  dev04 total={n_dev04_total:,} -> S_sel (excl. 8 inspected)={len(mols_sel):,} molecules.")

    # Load base_candidates + channels aligned strictly on (dataset, molecule_id, key, orig_row)
    key_cols = ["dataset", "molecule_id", "key", "orig_row"]
    base = manifest.read_parquet(
        cube_dir / "base_candidates.parquet",
        columns=key_cols + ["smiles", "formula_key", "in_shortlist", "is_answer", "prior", "raw_frag_v2", "raw_ana"],
    )
    # Filter immediately to S_sel molecules & shortlist rows
    sel_key_df = mols_sel[["dataset", "molecule_id", "fold", "component_id", "scaffold_group_id"]]
    df = base[base["in_shortlist"] == True].merge(sel_key_df, on=["dataset", "molecule_id"], how="inner")

    # Join all B_full channels strictly on key_cols
    ch_specs = [
        (cube_dir / "channels" / "ranker_ens4.parquet", ["cos_ens4_zscore_mean"]),
        (cube_dir / "channels" / "glacier_v2.parquet", ["g2_hybrid", "g2_rev_miss"]),
        (cube_dir / "channels" / "iceberg_backfill.parquet", ["iceberg_hybrid"]),
        (cube_dir / "channels" / "flare_v1_v2.parquet", ["flare_v1_score_legacy", "flare_v2_score_fe"]),
        (cube_dir / "channels" / "lib_t1a.parquet", ["lib_noref_t1a"]),
        (INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet", ["h1_bce", "h2"]),
    ]
    for path, cols in ch_specs:
        ch = manifest.read_parquet(path, columns=key_cols + cols)
        df = df.merge(ch, on=key_cols, how="left")

    df["glacier_v2_bf"] = np.where(np.isfinite(df["g2_hybrid"]), df["g2_hybrid"], df["iceberg_hybrid"])
    df["neg_g2_rev_miss"] = -df["g2_rev_miss"]

    # Restrict to SAME-FORMULA choice sets (K_sameF >= 2): rows sharing answer's formula_key
    ans_rows = df[df["is_answer"] == True][["dataset", "molecule_id", "formula_key"]].drop_duplicates(["dataset", "molecule_id"])
    ans_rows = ans_rows.rename(columns={"formula_key": "ans_formula_key"})
    df = df.merge(ans_rows, on=["dataset", "molecule_id"], how="inner")
    df = df[df["formula_key"] == df["ans_formula_key"]].copy()

    # Keep molecules with K_sameF >= 2 and exactly 1 answer row
    df["mol_uid"] = df["dataset"].astype(str) + "|" + df["molecule_id"].astype(str)
    g_cnt = df.groupby("mol_uid")["is_answer"].transform("size")
    g_ans = df.groupby("mol_uid")["is_answer"].transform("sum")
    df = df[(g_cnt >= 2) & (g_ans >= 1)].copy().reset_index(drop=True)
    log(f"  S_sel same-formula choice sets (K_sameF >= 2): {df['mol_uid'].nunique():,} molecules, {len(df):,} candidate rows.")

    # Load query spectra ONLY for S_sel molecules from the 4 allowlisted dev datasets
    sel_uids = set(df["mol_uid"].unique())
    q_spectra_by_mol: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ds, h in DEV_DS_HASHES.items():
        q_path = INPUTS / "evaluation" / ds / h / "queries" / "up_to_16_spectra.parquet"
        q = manifest.read_parquet(
            q_path,
            columns=[
                "molecule_id",
                "ms2_mzs",
                "ms2_normalized_intensities",
                "adduct",
                "instrument_type",
                "precursor_mz",
                "collision_energy_orig",
                "collision_energy_ev",
            ],
        )
        for row in q.itertuples(index=False):
            uid = f"{ds}|{row.molecule_id}"
            if uid not in sel_uids:
                continue
            mz = np.asarray(row.ms2_mzs if row.ms2_mzs is not None else [], dtype=np.float64)
            it = np.asarray(row.ms2_normalized_intensities if row.ms2_normalized_intensities is not None else [], dtype=np.float64)
            prec = float(row.precursor_mz) if row.precursor_mz is not None else float("nan")
            adduct = str(row.adduct) if row.adduct is not None else ""
            if not np.isfinite(prec) or len(mz) == 0:
                continue
            sp_obj = FRAG.spectrum_of(mz, it, prec, adduct)
            if sp_obj is None:
                continue
            ce_kind, _ = norm_ce_tuple(row.collision_energy_ev, row.collision_energy_orig)
            inst_cls = map_instrument_class(str(row.instrument_type) if row.instrument_type is not None else None)
            # Keep sorted fragment m/z for 10 mDa matching
            m_frag = (mz < prec - 1.5) & (it > 0) & np.isfinite(mz) & np.isfinite(it)
            frag_mz = np.sort(mz[m_frag])
            q_spectra_by_mol[uid].append(
                {
                    "frag_mz": frag_mz,
                    "n_peaks": int(len(frag_mz)),
                    "prec": prec,
                    "lo": float(sp_obj.lo),
                    "hi": float(sp_obj.hi),
                    "carriers": tuple(float(c) for c in sp_obj.carriers),
                    "inst_cls": inst_cls,
                    "ce_kind": ce_kind,
                }
            )

    # Compute stereo-stripped 1-bond RDKit fragments for all unique candidate SMILES in S_sel
    uniq_smiles = sorted({str(s) for s in df["smiles"].dropna().unique()})
    log(f"  Computing stereo-stripped 1-bond RDKit fragments for {len(uniq_smiles):,} unique candidate SMILES...")
    smi_to_1bond = compute_1bond_fragments_batch(uniq_smiles, max_workers=4)

    # Verify exact Stereo_inv == 0.0 on a sample of 500 chiral SMILES
    chiral_sample = [s for s in uniq_smiles if ("@" in s or "/" in s or "\\" in s)][:500]
    stereo_max_diff = 0.0
    for s in chiral_sample:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            Chem.RemoveStereochemistry(m)
            s_strip = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
            f_orig = smi_to_1bond.get(s, np.empty(0))
            st2 = FRAG.structure(s_strip)
            f_strip = np.asarray(st2.frag[st2.frag_kind == 1], dtype=np.float64) if st2 is not None else np.empty(0)
            if len(f_orig) != len(f_strip) or (len(f_orig) > 0 and float(np.max(np.abs(f_orig - f_strip))) > stereo_max_diff):
                stereo_max_diff = 1.0 if len(f_orig) != len(f_strip) else float(np.max(np.abs(f_orig - f_strip)))

    # Pre-extract deployable censoring curve parameters
    coef = np.asarray(deployable_model["coef"], dtype=np.float64)
    intercept = float(deployable_model["intercept"])
    inst_cats = deployable_model["inst_cats"]
    ce_cats = deployable_model["ce_cats"]
    inst_to_idx = {c: i for i, c in enumerate(inst_cats[1:])}
    ce_to_idx = {c: i for i, c in enumerate(ce_cats[1:])}
    n_inst_d = len(inst_cats) - 1

    def predict_p_detect_vec(mz_arr: np.ndarray, prec: float, n_peaks: int, inst_cls: str, ce_kind: str, nominal_i: float = 0.05) -> np.ndarray:
        log_i = math.log10(nominal_i)
        log_np = math.log1p(max(n_peaks, 0))
        lin = (
            intercept
            + coef[0] * log_i
            + coef[1] * (log_i ** 2)
            + coef[2] * (mz_arr / 500.0)
            + coef[3] * np.clip(mz_arr / max(prec, 50.0), 0.0, 1.2)
            + coef[4] * log_np
        )
        ii = inst_to_idx.get(inst_cls)
        if ii is not None:
            lin = lin + coef[5 + ii]
        ci = ce_to_idx.get(ce_kind)
        if ci is not None:
            lin = lin + coef[5 + n_inst_d + ci]
        return special.expit(lin)

    def score_candidate_on_spectra(
        frag_masses: np.ndarray,
        specs: list[dict[str, Any]],
        nominal_i: float = 0.05,
        empty_spectrum: bool = False,
    ) -> tuple[float, float, float]:
        """Return (censor_neg_ev, censor_ll, raw_1bond_cov) averaged across spectra."""
        if len(frag_masses) == 0 or len(specs) == 0:
            return 0.0, 0.0, 0.0
        neg_evs = []
        lls = []
        covs = []
        tol = 0.010  # 10 mDa
        h_mass = FRAG.H_ATOM
        for sp in specs:
            lo, hi = sp["lo"], sp["hi"]
            prec = sp["prec"]
            obs_mz = np.empty(0, dtype=np.float64) if empty_spectrum else sp["frag_mz"]
            # Check each 1-bond fragment mass across charge carriers (and H-shifts -1, 0, +1)
            # Representative observable m/z = mass + primary carrier
            c0 = sp["carriers"][0]
            ion_mzs = frag_masses + c0
            in_range = (ion_mzs >= lo) & (ion_mzs <= hi)
            if not np.any(in_range):
                continue
            pred_mzs = ion_mzs[in_range]
            f_sub = frag_masses[in_range]

            # Match against observed spectrum (allowing -1, 0, +1 H shift across carriers)
            matched = np.zeros(len(f_sub), dtype=bool)
            if len(obs_mz) > 0:
                for carr in sp["carriers"]:
                    for sh in (-1, 0, 1):
                        q_mz = f_sub + sh * h_mass + carr
                        pos = np.searchsorted(obs_mz, q_mz)
                        hit_r = (pos < len(obs_mz)) & (np.abs(obs_mz[np.minimum(pos, len(obs_mz) - 1)] - q_mz) <= tol)
                        hit_l = (pos > 0) & (np.abs(obs_mz[np.maximum(pos - 1, 0)] - q_mz) <= tol)
                        matched |= (hit_r | hit_l)

            p_det = np.clip(
                predict_p_detect_vec(pred_mzs, prec, sp["n_peaks"], sp["inst_cls"], sp["ce_kind"], nominal_i=nominal_i),
                0.02,
                0.98,
            )
            # Acquisition-calibrated negative evidence: penalize absent fragments by log(1 - p_det)
            # Only penalize when absence is informative (p_det >= 0.50); otherwise zero penalty!
            informative = p_det >= 0.50
            abs_pen = np.where((~matched) & informative, np.log(1.0 - p_det), 0.0)
            neg_ev = float(np.mean(abs_pen))
            ll = float(np.mean(np.where(matched, np.log(p_det), np.log(1.0 - p_det))))
            cov = float(np.mean(matched))
            neg_evs.append(neg_ev)
            lls.append(ll)
            covs.append(cov)

        if not neg_evs:
            return 0.0, 0.0, 0.0
        return float(np.mean(neg_evs)), float(np.mean(lls)), float(np.mean(covs))

    log("  Scoring all S_sel same-formula candidates with replicate-calibrated censoring curve...")
    n_rows = len(df)
    sc_neg_ev = np.zeros(n_rows, dtype=np.float64)
    sc_censor_ll = np.zeros(n_rows, dtype=np.float64)
    sc_raw_1bond = np.zeros(n_rows, dtype=np.float64)
    sc_neg_ev_empty = np.zeros(n_rows, dtype=np.float64)

    uids_arr = df["mol_uid"].to_numpy()
    smis_arr = df["smiles"].to_numpy()
    for i in range(n_rows):
        specs = q_spectra_by_mol.get(uids_arr[i], [])
        frags = smi_to_1bond.get(smis_arr[i], np.empty(0, dtype=np.float64))
        ne, ll, cv = score_candidate_on_spectra(frags, specs, nominal_i=0.05, empty_spectrum=False)
        ne0, _, _ = score_candidate_on_spectra(frags, specs, nominal_i=0.05, empty_spectrum=True)
        sc_neg_ev[i] = ne
        sc_censor_ll[i] = ll
        sc_raw_1bond[i] = cv
        sc_neg_ev_empty[i] = ne0

    df["censor_neg_ev"] = sc_neg_ev
    df["censor_ll"] = sc_censor_ll
    df["raw_1bond_cov"] = sc_raw_1bond
    df["censor_neg_ev_empty"] = sc_neg_ev_empty

    # Build group index structures for nested 5-fold OOF conditional logit evaluation
    groups: list[np.ndarray] = []
    ans_pos: list[int] = []
    mol_folds: list[str] = []
    mol_datasets: list[str] = []
    mol_scaffolds: list[str] = []
    mol_uids_list: list[str] = []
    mol_logk: list[float] = []

    for uid, idx in df.groupby("mol_uid", sort=False).indices.items():
        idx_arr = np.asarray(idx, dtype=np.int64)
        ans_local = np.where(df["is_answer"].to_numpy()[idx_arr])[0]
        if len(ans_local) == 0:
            continue
        groups.append(idx_arr)
        ans_pos.append(int(ans_local[0]))
        first = int(idx_arr[0])
        mol_folds.append(str(df["fold"].iloc[first]))
        mol_datasets.append(str(df["dataset"].iloc[first]))
        mol_scaffolds.append(str(df["scaffold_group_id"].iloc[first]))
        mol_uids_list.append(str(uid))
        mol_logk.append(math.log(len(idx_arr)))

    mol_folds_arr = np.asarray(mol_folds)
    mol_ds_arr = np.asarray(mol_datasets)
    mol_scaf_arr = np.asarray(mol_scaffolds)
    mol_logk_arr = np.asarray(mol_logk, dtype=np.float64)

    # Basis columns
    b_spec_cols = [
        "cos_ens4_zscore_mean",
        "glacier_v2_bf",
        "flare_v1_score_legacy",
        "flare_v2_score_fe",
        "h1_bce",
        "h2",
        "raw_frag_v2",
        "raw_ana",
    ]
    b_full_extra = ["lib_noref_t1a"]
    prior_raw = np.nan_to_num(df["prior"].to_numpy(dtype=np.float64), nan=0.0)

    # Within-formula z-scored basis matrix (and rank-normal for candidate)
    X_spec = np.column_stack([_within_group_zscore(df[c].to_numpy(dtype=np.float64), groups) for c in b_spec_cols])
    X_full = np.column_stack([X_spec] + [_within_group_zscore(df[c].to_numpy(dtype=np.float64), groups) for c in b_full_extra])

    # Precompute outer-fold references (ws0, wf0, f_nl, wn0) ONCE so every probe is compared against the exact same basis
    y_bin = df["is_answer"].to_numpy(dtype=np.float64)
    fold_cache: dict[str, dict[str, Any]] = {}
    for f in sorted(ALLOWED_FOLDS):
        tr_m = [i for i in range(len(groups)) if mol_folds_arr[i] != f]
        va_m = [i for i in range(len(groups)) if mol_folds_arr[i] == f]
        tr_g = [groups[i] for i in tr_m]
        tr_a = [ans_pos[i] for i in tr_m]
        va_g = [groups[i] for i in va_m]
        va_a = [ans_pos[i] for i in va_m]

        ws0 = _conditional_logit_fit(X_spec, tr_g, tr_a)
        wf0 = _conditional_logit_fit(X_full, tr_g, tr_a, offset=prior_raw)

        tr_row_idx = np.concatenate(tr_g)
        va_row_idx = np.concatenate(va_g)
        inner_oof = np.zeros(len(df), dtype=np.float64)
        for inf in sorted(ALLOWED_FOLDS - {f}):
            itr_g = [groups[i] for i in tr_m if mol_folds_arr[i] != inf]
            iva_g = [groups[i] for i in tr_m if mol_folds_arr[i] == inf]
            itr_rows = np.concatenate(itr_g)
            iva_rows = np.concatenate(iva_g)
            hgbr = HistGradientBoostingRegressor(max_depth=3, max_iter=80, learning_rate=0.05, l2_regularization=1.0, random_state=SEED)
            hgbr.fit(X_full[itr_rows], y_bin[itr_rows])
            inner_oof[iva_rows] = hgbr.predict(X_full[iva_rows])
        hgbr_full = HistGradientBoostingRegressor(max_depth=3, max_iter=80, learning_rate=0.05, l2_regularization=1.0, random_state=SEED)
        hgbr_full.fit(X_full[tr_row_idx], y_bin[tr_row_idx])
        inner_oof[va_row_idx] = hgbr_full.predict(X_full[va_row_idx])
        f_nl = _within_group_zscore(inner_oof, groups)
        X_nl_ref = np.column_stack([X_full @ wf0, f_nl])
        wn0 = _conditional_logit_fit(X_nl_ref, tr_g, tr_a, offset=prior_raw)

        fold_cache[f] = {
            "tr_m": tr_m,
            "va_m": va_m,
            "tr_g": tr_g,
            "tr_a": tr_a,
            "va_g": va_g,
            "va_a": va_a,
            "nll_bspec_ref": _per_mol_nll(X_spec @ ws0, va_g, va_a),
            "nll_bfull_lin_ref": _per_mol_nll(X_full @ wf0 + prior_raw, va_g, va_a),
            "nll_bfull_nl_ref": _per_mol_nll(X_nl_ref @ wn0 + prior_raw, va_g, va_a),
            "X_nl_ref": X_nl_ref,
        }

    def eval_nested_oof_signal(col_name: str, use_rank_normal: bool = False, extra_ref_col: str | None = None) -> dict[str, Any]:
        raw_v = df[col_name].to_numpy(dtype=np.float64)
        s_vec = _within_group_rank_normal(raw_v, groups) if use_rank_normal else _within_group_zscore(raw_v, groups)
        ext_vec = _within_group_zscore(df[extra_ref_col].to_numpy(dtype=np.float64), groups) if extra_ref_col else None

        nll_alone = np.zeros(len(groups), dtype=np.float64)
        nll_bspec_ref = np.zeros(len(groups), dtype=np.float64)
        nll_bspec_add = np.zeros(len(groups), dtype=np.float64)
        nll_bfull_lin_ref = np.zeros(len(groups), dtype=np.float64)
        nll_bfull_lin_add = np.zeros(len(groups), dtype=np.float64)
        nll_bfull_nl_ref = np.zeros(len(groups), dtype=np.float64)
        nll_bfull_nl_add = np.zeros(len(groups), dtype=np.float64)

        X_spec_base = np.column_stack([X_spec, ext_vec]) if ext_vec is not None else X_spec
        X_full_base = np.column_stack([X_full, ext_vec]) if ext_vec is not None else X_full
        X_spec_plus = np.column_stack([X_spec_base, s_vec])
        X_full_plus = np.column_stack([X_full_base, s_vec])

        for f in sorted(ALLOWED_FOLDS):
            fc = fold_cache[f]
            tr_g, tr_a, va_g, va_a, va_m = fc["tr_g"], fc["tr_a"], fc["va_g"], fc["va_a"], fc["va_m"]

            # 1. Standalone
            w1 = _conditional_logit_fit(s_vec[:, None], tr_g, tr_a, nonneg_last=True)
            nll_alone[va_m] = _per_mol_nll(s_vec * w1[0], va_g, va_a)

            # 2. B_spec
            if ext_vec is None:
                nll_bspec_ref[va_m] = fc["nll_bspec_ref"]
            else:
                ws0 = _conditional_logit_fit(X_spec_base, tr_g, tr_a)
                nll_bspec_ref[va_m] = _per_mol_nll(X_spec_base @ ws0, va_g, va_a)
            ws1 = _conditional_logit_fit(X_spec_plus, tr_g, tr_a, nonneg_last=True)
            nll_bspec_add[va_m] = _per_mol_nll(X_spec_plus @ ws1, va_g, va_a)

            # 3. B_full linear (frozen prior offset)
            if ext_vec is None:
                nll_bfull_lin_ref[va_m] = fc["nll_bfull_lin_ref"]
            else:
                wf0 = _conditional_logit_fit(X_full_base, tr_g, tr_a, offset=prior_raw)
                nll_bfull_lin_ref[va_m] = _per_mol_nll(X_full_base @ wf0 + prior_raw, va_g, va_a)
            wf1 = _conditional_logit_fit(X_full_plus, tr_g, tr_a, offset=prior_raw, nonneg_last=True)
            nll_bfull_lin_add[va_m] = _per_mol_nll(X_full_plus @ wf1 + prior_raw, va_g, va_a)

            # 4. B_full nonlinear
            X_nl_ref = np.column_stack([fc["X_nl_ref"], ext_vec]) if ext_vec is not None else fc["X_nl_ref"]
            if ext_vec is None:
                nll_bfull_nl_ref[va_m] = fc["nll_bfull_nl_ref"]
            else:
                wn0 = _conditional_logit_fit(X_nl_ref, tr_g, tr_a, offset=prior_raw)
                nll_bfull_nl_ref[va_m] = _per_mol_nll(X_nl_ref @ wn0 + prior_raw, va_g, va_a)
            X_nl_add = np.column_stack([X_nl_ref, s_vec])
            wn1 = _conditional_logit_fit(X_nl_add, tr_g, tr_a, offset=prior_raw, nonneg_last=True)
            nll_bfull_nl_add[va_m] = _per_mol_nll(X_nl_add @ wn1 + prior_raw, va_g, va_a)

        d_alone = mol_logk_arr - nll_alone
        d_bspec = nll_bspec_ref - nll_bspec_add
        d_bfull_lin = nll_bfull_lin_ref - nll_bfull_lin_add
        d_bfull_nl = nll_bfull_nl_ref - nll_bfull_nl_add

        # Choose stronger of linear and nonlinear B_full reference on NP_eq
        m_env = mol_ds_arr == "enveda_natural_products"
        m_pub = mol_ds_arr == "public_natural_products"
        m_gnps = mol_ds_arr == "gnps_timstof_stress"
        m_tims = mol_ds_arr == "timsbench_plant_standards"
        ref_lin_np = 0.5 * float(nll_bfull_lin_ref[m_env].mean()) + 0.5 * float(nll_bfull_lin_ref[m_pub].mean())
        ref_nl_np = 0.5 * float(nll_bfull_nl_ref[m_env].mean()) + 0.5 * float(nll_bfull_nl_ref[m_pub].mean())
        stronger_ref = "nonlinear" if ref_nl_np < ref_lin_np else "linear"
        d_bfull_strong = d_bfull_nl if stronger_ref == "nonlinear" else d_bfull_lin

        return {
            "standalone_dNLL_NP_eq": _np_eq_cluster_ci(d_alone, mol_ds_arr, mol_scaf_arr),
            "standalone_pct_logK_NP_eq": round(
                100.0
                * (
                    0.5 * float(d_alone[m_env].sum() / mol_logk_arr[m_env].sum())
                    + 0.5 * float(d_alone[m_pub].sum() / mol_logk_arr[m_pub].sum())
                ),
                3,
            ),
            "dNLL_perp_B_spec_NP_eq": _np_eq_cluster_ci(d_bspec, mol_ds_arr, mol_scaf_arr),
            "dNLL_perp_B_full_lin_NP_eq": _np_eq_cluster_ci(d_bfull_lin, mol_ds_arr, mol_scaf_arr),
            "dNLL_perp_B_full_nl_NP_eq": _np_eq_cluster_ci(d_bfull_nl, mol_ds_arr, mol_scaf_arr),
            "stronger_B_full_ref": stronger_ref,
            "dNLL_perp_B_full_stronger_NP_eq": _np_eq_cluster_ci(d_bfull_strong, mol_ds_arr, mol_scaf_arr),
            "by_dataset_B_full_stronger": {
                "enveda_0_4": _cluster_bootstrap_ci(d_bfull_strong[m_env], mol_scaf_arr[m_env]),
                "public_natural_products": _cluster_bootstrap_ci(d_bfull_strong[m_pub], mol_scaf_arr[m_pub]),
                "gnps_timstof_stress": _cluster_bootstrap_ci(d_bfull_strong[m_gnps], mol_scaf_arr[m_gnps]),
                "timsbench_plant_standards": _cluster_bootstrap_ci(d_bfull_strong[m_tims], mol_scaf_arr[m_tims]) if m_tims.sum() >= 2 else {"n": int(m_tims.sum())},
            },
            "by_dataset_B_spec": {
                "enveda_0_4": _cluster_bootstrap_ci(d_bspec[m_env], mol_scaf_arr[m_env]),
                "public_natural_products": _cluster_bootstrap_ci(d_bspec[m_pub], mol_scaf_arr[m_pub]),
                "gnps_timstof_stress": _cluster_bootstrap_ci(d_bspec[m_gnps], mol_scaf_arr[m_gnps]),
            },
        }

    log("  Running nested 5-fold OOF residual evaluation (censor_neg_ev, censor_ll, raw_1bond_cov, -g2_rev_miss, raw_frag_v2)...")
    probe_results = {
        "censor_neg_ev_native": eval_nested_oof_signal("censor_neg_ev", use_rank_normal=False),
        "censor_neg_ev_ranknorm": eval_nested_oof_signal("censor_neg_ev", use_rank_normal=True),
        "censor_ll_native": eval_nested_oof_signal("censor_ll", use_rank_normal=False),
        "raw_1bond_cov_native": eval_nested_oof_signal("raw_1bond_cov", use_rank_normal=False),
        "benchmark_neg_g2_rev_miss": eval_nested_oof_signal("neg_g2_rev_miss", use_rank_normal=False),
        "benchmark_raw_frag_v2_in_basis": eval_nested_oof_signal("raw_frag_v2", use_rank_normal=False),
        "censor_neg_ev_over_B_full_plus_neg_g2_rev_miss": eval_nested_oof_signal(
            "censor_neg_ev", use_rank_normal=False, extra_ref_col="neg_g2_rev_miss"
        ),
        "censor_neg_ev_over_B_full_plus_raw_1bond_cov": eval_nested_oof_signal(
            "censor_neg_ev", use_rank_normal=False, extra_ref_col="raw_1bond_cov"
        ),
    }

    # --- Purity Controls ---
    # P3: S(c | empty) spectrum-blind same-formula AUC
    blind_aucs = []
    for idx, ap in zip(groups, ans_pos):
        s_e = sc_neg_ev_empty[idx]
        y_g = np.zeros(len(idx), dtype=np.int32)
        y_g[ap] = 1
        if np.std(s_e) > 1e-12:
            blind_aucs.append(float(roc_auc_score(y_g, s_e)))
        else:
            blind_aucs.append(0.5)
    p3_blind_auc = float(np.mean(blind_aucs))

    # P2: Exact Same-Formula Twin-Swap Statistic T(A,B) = S(A|s_A) + S(B|s_B) - S(A|s_B) - S(B|s_A)
    # on public_natural_products (and enveda_0_4 flagged INCONCLUSIVE_LOW_SUPPORT if < 20 pairs)
    ans_df = df[df["is_answer"] == True].drop_duplicates("mol_uid")[
        ["dataset", "molecule_id", "mol_uid", "formula_key", "smiles", "scaffold_group_id", "key"]
    ]
    twin_swap_report: dict[str, Any] = {}
    for ds_name in ("public_natural_products", "enveda_natural_products"):
        sub_a = ans_df[ans_df["dataset"] == ds_name]
        t_neg_ev = []
        t_ll = []
        t_scafs = []
        for fkey, g in sub_a.groupby("formula_key"):
            if len(g) < 2:
                continue
            rows_g = list(g.itertuples(index=False))
            for i in range(len(rows_g)):
                for j in range(i + 1, len(rows_g)):
                    a, b = rows_g[i], rows_g[j]
                    if a.key == b.key:
                        continue
                    sp_a = q_spectra_by_mol.get(a.mol_uid, [])
                    sp_b = q_spectra_by_mol.get(b.mol_uid, [])
                    if not sp_a or not sp_b:
                        continue
                    fa = smi_to_1bond.get(a.smiles, np.empty(0, dtype=np.float64))
                    fb = smi_to_1bond.get(b.smiles, np.empty(0, dtype=np.float64))
                    ne_aa, ll_aa, _ = score_candidate_on_spectra(fa, sp_a)
                    ne_bb, ll_bb, _ = score_candidate_on_spectra(fb, sp_b)
                    ne_ab, ll_ab, _ = score_candidate_on_spectra(fa, sp_b)
                    ne_ba, ll_ba, _ = score_candidate_on_spectra(fb, sp_a)
                    t_neg_ev.append(ne_aa + ne_bb - ne_ab - ne_ba)
                    t_ll.append(ll_aa + ll_bb - ll_ab - ll_ba)
                    t_scafs.append(str(a.scaffold_group_id))
        n_pairs_t = len(t_neg_ev)
        if n_pairs_t >= 20:
            ci_ne = _cluster_bootstrap_ci(np.asarray(t_neg_ev), np.asarray(t_scafs))
            ci_ll = _cluster_bootstrap_ci(np.asarray(t_ll), np.asarray(t_scafs))
            status = "PASS" if ci_ne["ci95_lo"] > 0 else "FAIL"
            twin_swap_report[ds_name] = {
                "n_pairs": n_pairs_t,
                "status_censor_neg_ev": status,
                "T_censor_neg_ev": ci_ne,
                "T_censor_ll": ci_ll,
            }
        else:
            twin_swap_report[ds_name] = {
                "n_pairs": n_pairs_t,
                "status": "INCONCLUSIVE_LOW_SUPPORT",
                "mean_T_censor_neg_ev": round(float(np.mean(t_neg_ev)), 6) if n_pairs_t > 0 else None,
            }

    log(
        f"  Task 4 Probe Summary (NP_eq): censor_neg_ev ΔNLL_⊥(B_full)={probe_results['censor_neg_ev_native']['dNLL_perp_B_full_stronger_NP_eq']['mean']:+.5f}, "
        f"ΔNLL_⊥(B_spec)={probe_results['censor_neg_ev_native']['dNLL_perp_B_spec_NP_eq']['mean']:+.5f}, "
        f"-g2_rev_miss ΔNLL_⊥(B_full)={probe_results['benchmark_neg_g2_rev_miss']['dNLL_perp_B_full_stronger_NP_eq']['mean']:+.5f}, "
        f"S(c|∅) AUC={p3_blind_auc:.4f}, Stereo_inv={stereo_max_diff:.1e}"
    )

    return {
        "n_dev04_total_molecules": n_dev04_total,
        "n_s_sel_molecules_excl_inspected": int(len(mols_sel)),
        "n_s_sel_sameF_molecules": int(len(groups)),
        "n_s_sel_sameF_rows": int(len(df)),
        "by_dataset_n_sameF_molecules": {
            ds: int((mol_ds_arr == ds).sum()) for ds in DEV_DATASETS
        },
        "inspected_enveda_excluded": sorted(INSPECTED_ENVEDA_MOLS),
        "purity_controls": {
            "P2_twin_swap": twin_swap_report,
            "P3_spectrum_blind_AUC": round(p3_blind_auc, 5),
            "P3_stereo_inv_max_diff": float(stereo_max_diff),
        },
        "probe_results": probe_results,
    }


def main() -> None:
    t0 = time.time()
    manifest = OpenedPathManifest()

    log("Loading banned keys via collect_banned_keys() + identity.load_protected()...")
    banned, bstats = collect_banned_keys(repo_root=ROOT)
    prot = ID.load_protected(ROOT / "legacy-pipeline" / "benchmark" / "frozen")
    banned.update(prot["keys"])
    assert bstats.get("casmi_files_read", 0) == 0
    log(f"  Total banned keys: {len(banned):,} (final_slice_t1={prot['n_keys']:,}, casmi_files_read=0)")

    combined_path = INPUTS / "clean" / "combined.parquet"
    meta_cols = [
        "ingest_lib",
        "normalized_smiles",
        "inchikey14",
        "molecule_key",
        "molecular_formula",
        "ionization_mode",
        "instrument_type",
        "instrument_class",
        "adduct",
        "precursor_mz",
        "num_peaks",
        "peak_count_raw",
        "peak_discarded_share",
        "collision_energy_ev",
        "collision_energy_orig",
        "observation_key",
        "source_id",
    ]
    log("Reading unbanned metadata from INPUTS/clean/combined.parquet...")
    df_all = manifest.read_parquet(combined_path, columns=meta_cols)
    df_all["orig_row_idx"] = np.arange(len(df_all), dtype=np.int64)
    n_total_combined = int(len(df_all))

    keep_mask = (~df_all["inchikey14"].isin(banned)) & (~df_all["molecule_key"].isin(banned))
    df_unbanned = df_all[keep_mask].copy().reset_index(drop=True)
    del df_all

    # Assert 0 overlap with all banned keys
    overlap_ik = int(df_unbanned["inchikey14"].isin(banned).sum())
    overlap_mk = int(df_unbanned["molecule_key"].isin(banned).sum())
    assert overlap_ik == 0 and overlap_mk == 0, f"Banned overlap detected: ik={overlap_ik}, mk={overlap_mk}"
    n_unbanned = int(len(df_unbanned))
    log(f"  combined.parquet: {n_total_combined:,} -> {n_unbanned:,} unbanned rows (0 banned overlap verified).")

    task1_rep, task2_rep, deployable_model = run_task1_and_task2(manifest, df_unbanned, combined_path)
    task3_rep = run_task3_cmi_and_isomer_cooc(manifest, df_unbanned, combined_path)
    del df_unbanned

    task4_rep = run_task4_dev04_probe(manifest, deployable_model)

    # Determine clear GO / NO-GO recommendation for Track D (F6-PeakSeq-Censor)
    # Stage 0 GO criteria:
    #   (1) Meaningful true chemical cascade conditional entropy reduction (> 0.10 bits) OR 2nd-order co-occurrence lift
    #   (2) Informative peak-absence residual check ΔNLL_⊥ >= +0.003 on B_full (CI_lo > 0) and >= +0.008 on B_spec
    #   (3) Purity controls PASS
    censor_bfull = task4_rep["probe_results"]["censor_neg_ev_native"]["dNLL_perp_B_full_stronger_NP_eq"]
    censor_bspec = task4_rep["probe_results"]["censor_neg_ev_native"]["dNLL_perp_B_spec_NP_eq"]
    censor_ll_bfull = task4_rep["probe_results"]["censor_ll_native"]["dNLL_perp_B_full_stronger_NP_eq"]
    true_dh1 = task3_rep["conditional_entropy_reduction_top48"]["true_chemical_cascade_delta_H1_bits"]
    cooc_dauc = task3_rep["close_isomer_cooccurrence_discrimination"]["delta_roc_auc"]
    cooc_ci_lo = task3_rep["close_isomer_cooccurrence_discrimination"]["delta_roc_auc_ci95"][0]

    gate_censor_pass = (censor_bfull["mean"] >= 0.003 and censor_bfull["ci95_lo"] > 0.0 and censor_bspec["mean"] >= 0.008)
    gate_ll_pass = (censor_ll_bfull["mean"] >= 0.003 and censor_ll_bfull["ci95_lo"] > 0.0)
    gate_cascade_strong = (true_dh1 >= 0.15) or (cooc_dauc >= 0.01 and cooc_ci_lo > 0.0)

    if gate_censor_pass or (gate_ll_pass and gate_cascade_strong):
        track_d_rec = "GO"
    elif gate_cascade_strong and (censor_bfull["mean"] > 0 or censor_bspec["mean"] > 0.003):
        track_d_rec = "CONDITIONAL_RESERVE"
    else:
        track_d_rec = "NO_GO"

    report = {
        "schema_version": "orth_s0_peak_audit/v1",
        "elapsed_seconds": round(time.time() - t0, 2),
        "max_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 3),
        "ban_audit": {
            "total_banned_keys": len(banned),
            "final_slice_t1_keys": int(prot["n_keys"]),
            "combined_rows_total": n_total_combined,
            "combined_rows_unbanned": n_unbanned,
            "banned_overlap_after_filter": 0,
            "casmi_files_read": 0,
        },
        "opened_path_manifest": manifest.summary(),
        "task1_replicate_cohort": task1_rep,
        "task2_censoring_curves": task2_rep,
        "task3_peak_cooccurrence_cmi": task3_rep,
        "task4_dev04_s_sel_censoring_probe": task4_rep,
        "track_d_recommendation": {
            "decision": track_d_rec,
            "gate_censor_neg_ev_pass": bool(gate_censor_pass),
            "gate_censor_ll_pass": bool(gate_ll_pass),
            "gate_cascade_strong": bool(gate_cascade_strong),
        },
    }

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    rep_path = RESULT_DIR / "s0_peak_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"Saved report to {rep_path} (decision={track_d_rec}, elapsed={report['elapsed_seconds']}s).")


def run_task4_up3_scorecard() -> None:
    """Task 4 Addendum: Apples-to-apples up_to_3_spectra.parquet evaluation via pinned 9c500075 scorecard."""
    t0 = time.time()
    rep_path = RESULT_DIR / "s0_peak_report.json"
    existing = json.loads(rep_path.read_text(encoding="utf-8"))

    # 1. Refit the exact deployable censoring logistic strictly from saved Task 1 train replicate pairs
    log("Task 4 Addendum (up_to_3_spectra): Refitting deployable censoring model from saved train replicates...")
    manifest_rep = OpenedPathManifest()
    pairs_path = WORK_OUT / "replicate_pairs_sample.parquet"
    df_pairs_sample = manifest_rep.read_parquet(pairs_path)
    df_pairs_tr = df_pairs_sample[df_pairs_sample["split"] == "train"].reset_index(drop=True)
    assert float(df_pairs_tr["is_e180"].mean()) <= MAX_E180_SHARE + 1e-9

    combined_path = INPUTS / "clean" / "combined.parquet"
    needed = set(df_pairs_tr["row1"].tolist()) | set(df_pairs_tr["row2"].tolist())
    spec_map = read_spectra_by_row_indices(manifest_rep, combined_path, needed)

    obs_records: list[tuple] = []
    tol_da = 0.010
    for row in df_pairs_tr.itertuples(index=False):
        s1 = spec_map.get(row.row1)
        s2 = spec_map.get(row.row2)
        if s1 is None or s2 is None:
            continue
        mz1, it1 = s1
        mz2, it2 = s2
        prec = row.precursor_mz
        m1 = (mz1 < prec - 1.5) & (it1 > 0) & np.isfinite(mz1) & np.isfinite(it1)
        m2 = (mz2 < prec - 1.5) & (it2 > 0) & np.isfinite(mz2) & np.isfinite(it2)
        mz1, it1 = mz1[m1], it1[m1]
        mz2, it2 = mz2[m2], it2[m2]
        if len(mz1) == 0 or len(mz2) == 0:
            continue
        if len(mz1) > 64:
            top_idx = np.argpartition(it1, -64)[-64:]
            mz1, it1 = mz1[top_idx], it1[top_idx]
        mz2_s = np.sort(mz2)
        pos = np.searchsorted(mz2_s, mz1)
        for i in range(len(mz1)):
            p = pos[i]
            hit = (p < len(mz2_s) and abs(mz2_s[p] - mz1[i]) <= tol_da) or (p > 0 and abs(mz2_s[p - 1] - mz1[i]) <= tol_da)
            obs_records.append(
                (1 if hit else 0, float(it1[i]), float(mz1[i]), float(prec), int(row.num_peaks_2), row.instrument_class, row.ce_kind)
            )
    del spec_map
    df_tr_obs = pd.DataFrame(
        obs_records,
        columns=["detected", "intensity_rep1", "mz", "precursor_mz", "num_peaks_rep2", "instrument_class", "ce_kind"],
    )
    del obs_records
    inst_cats = sorted(df_tr_obs["instrument_class"].astype(str).unique().tolist())
    ce_cats = sorted(df_tr_obs["ce_kind"].astype(str).unique().tolist())
    X_tr_dep = build_censoring_design(df_tr_obs, inst_cats, ce_cats, include_raw_peak_meta=False)
    clf_dep = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")
    clf_dep.fit(X_tr_dep, df_tr_obs["detected"].to_numpy(dtype=np.int32))
    coef = clf_dep.coef_[0]
    intercept = float(clf_dep.intercept_[0])
    inst_to_idx = {c: i for i, c in enumerate(inst_cats[1:])}
    ce_to_idx = {c: i for i, c in enumerate(ce_cats[1:])}
    n_inst_d = len(inst_cats) - 1
    del df_tr_obs, X_tr_dep

    # 2. Load pinned immutable 9c500075 snapshot of orthogonal_scorecard.py + basis_registry.json
    sc_dir = WORK_OUT / "scorecard_9c500075"
    sc_py = sc_dir / "orthogonal_scorecard.py"
    reg_json = sc_dir / "basis_registry.json"
    assert sc_py.exists() and reg_json.exists(), f"Missing pinned scorecard snapshot in {sc_dir}"
    spec = importlib.util.spec_from_file_location("orthogonal_scorecard_9c500075", sc_py)
    OS = importlib.util.module_from_spec(spec)
    sys.modules["orthogonal_scorecard_9c500075"] = OS
    spec.loader.exec_module(OS)

    log("  Loading dev04 S_sel Universe via pinned 9c500075 scorecard...")
    U = OS.load_dev04_universe(population="sel", exclude_inspected=True, registry_path=reg_json)
    log(f"  Loaded Universe: {U.n_molecules:,} molecules, {len(U.rows):,} same-formula rows.")

    # 3. Load queries/up_to_3_spectra.parquet ONLY for S_sel molecules (apples-to-apples with dev04_cube!)
    sel_uids = {f"{d}|{m}" for d, m in zip(U.mol_dataset, U.molecules["molecule_id"].astype(str))}
    q_spectra_by_mol: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ds, h in DEV_DS_HASHES.items():
        q_path = INPUTS / "evaluation" / ds / h / "queries" / "up_to_3_spectra.parquet"
        q = U.manifest.read_parquet(
            q_path,
            columns=[
                "molecule_id",
                "ms2_mzs",
                "ms2_normalized_intensities",
                "adduct",
                "instrument_type",
                "precursor_mz",
                "collision_energy_orig",
                "collision_energy_ev",
            ],
        )
        for row in q.itertuples(index=False):
            uid = f"{ds}|{row.molecule_id}"
            if uid not in sel_uids:
                continue
            mz = np.asarray(row.ms2_mzs if row.ms2_mzs is not None else [], dtype=np.float64)
            it = np.asarray(row.ms2_normalized_intensities if row.ms2_normalized_intensities is not None else [], dtype=np.float64)
            prec = float(row.precursor_mz) if row.precursor_mz is not None else float("nan")
            adduct = str(row.adduct) if row.adduct is not None else ""
            if not np.isfinite(prec) or len(mz) == 0:
                continue
            sp_obj = FRAG.spectrum_of(mz, it, prec, adduct)
            if sp_obj is None:
                continue
            ce_kind, _ = norm_ce_tuple(row.collision_energy_ev, row.collision_energy_orig)
            inst_cls = map_instrument_class(str(row.instrument_type) if row.instrument_type is not None else None)
            m_frag = (mz < prec - 1.5) & (it > 0) & np.isfinite(mz) & np.isfinite(it)
            frag_mz = np.sort(mz[m_frag])
            q_spectra_by_mol[uid].append(
                {
                    "frag_mz": frag_mz,
                    "n_peaks": int(len(frag_mz)),
                    "prec": prec,
                    "lo": float(sp_obj.lo),
                    "hi": float(sp_obj.hi),
                    "carriers": tuple(float(c) for c in sp_obj.carriers),
                    "inst_cls": inst_cls,
                    "ce_kind": ce_kind,
                }
            )
    log(f"  Loaded up_to_3_spectra for {len(q_spectra_by_mol):,} S_sel molecules.")

    # 4. Precompute 1-bond fragments for all unique candidate SMILES AND separately for explicitly stereo-stripped SMILES
    uniq_smiles = sorted({str(s) for s in U.rows["smiles"].dropna().unique()})
    log(f"  Computing 1-bond RDKit fragments for {len(uniq_smiles):,} unique SMILES...")
    smi_to_1bond = compute_1bond_fragments_batch(uniq_smiles, max_workers=4)

    stripped_map = {s: OS.strip_stereo(s) for s in uniq_smiles}
    uniq_stripped = sorted(set(stripped_map.values()))
    log(f"  Recomputing 1-bond RDKit fragments on {len(uniq_stripped):,} explicitly stereo-stripped SMILES for P3...")
    strip_to_1bond = compute_1bond_fragments_batch(uniq_stripped, max_workers=4)

    def predict_p_detect_vec(mz_arr: np.ndarray, prec: float, n_peaks: int, inst_cls: str, ce_kind: str, nominal_i: float = 0.05) -> np.ndarray:
        log_i = math.log10(nominal_i)
        log_np = math.log1p(max(n_peaks, 0))
        lin = (
            intercept
            + coef[0] * log_i
            + coef[1] * (log_i ** 2)
            + coef[2] * (mz_arr / 500.0)
            + coef[3] * np.clip(mz_arr / max(prec, 50.0), 0.0, 1.2)
            + coef[4] * log_np
        )
        ii = inst_to_idx.get(inst_cls)
        if ii is not None:
            lin = lin + coef[5 + ii]
        ci = ce_to_idx.get(ce_kind)
        if ci is not None:
            lin = lin + coef[5 + n_inst_d + ci]
        return special.expit(lin)

    def score_pair(frag_masses: np.ndarray, specs: list[dict[str, Any]], empty_spectrum: bool = False) -> tuple[float, float]:
        if len(frag_masses) == 0 or len(specs) == 0 or empty_spectrum:
            return 0.0, 0.0
        neg_evs = []
        covs = []
        tol = 0.010
        h_mass = FRAG.H_ATOM
        for sp in specs:
            lo, hi, prec = sp["lo"], sp["hi"], sp["prec"]
            obs_mz = sp["frag_mz"]
            c0 = sp["carriers"][0]
            ion_mzs = frag_masses + c0
            in_range = (ion_mzs >= lo) & (ion_mzs <= hi)
            if not np.any(in_range):
                continue
            pred_mzs = ion_mzs[in_range]
            f_sub = frag_masses[in_range]
            matched = np.zeros(len(f_sub), dtype=bool)
            if len(obs_mz) > 0:
                for carr in sp["carriers"]:
                    for sh in (-1, 0, 1):
                        q_mz = f_sub + sh * h_mass + carr
                        pos = np.searchsorted(obs_mz, q_mz)
                        hit_r = (pos < len(obs_mz)) & (np.abs(obs_mz[np.minimum(pos, len(obs_mz) - 1)] - q_mz) <= tol)
                        hit_l = (pos > 0) & (np.abs(obs_mz[np.maximum(pos - 1, 0)] - q_mz) <= tol)
                        matched |= (hit_r | hit_l)
            p_det = np.clip(predict_p_detect_vec(pred_mzs, prec, sp["n_peaks"], sp["inst_cls"], sp["ce_kind"]), 0.02, 0.98)
            informative = p_det >= 0.50
            abs_pen = np.where((~matched) & informative, np.log(1.0 - p_det), 0.0)
            neg_evs.append(float(np.mean(abs_pen)))
            covs.append(float(np.mean(matched)))
        if not neg_evs:
            return 0.0, 0.0
        return float(np.mean(neg_evs)), float(np.mean(covs))

    # 5. Score all U.rows (real, stereo-stripped, blind)
    log("  Scoring all S_sel rows on up_to_3_spectra (real, stereo-stripped, blind)...")
    n_rows = len(U.rows)
    ds_arr = U.rows["dataset"].astype(str).to_numpy()
    mid_arr = U.rows["molecule_id"].astype(str).to_numpy()
    smi_arr = U.rows["smiles"].astype(str).to_numpy()

    raw_censor = np.zeros(n_rows, dtype=np.float64)
    raw_1bond = np.zeros(n_rows, dtype=np.float64)
    stereo_censor = np.zeros(n_rows, dtype=np.float64)
    stereo_1bond = np.zeros(n_rows, dtype=np.float64)

    for i in range(n_rows):
        uid = f"{ds_arr[i]}|{mid_arr[i]}"
        specs = q_spectra_by_mol.get(uid, [])
        f_orig = smi_to_1bond.get(smi_arr[i], np.empty(0, dtype=np.float64))
        f_strp = strip_to_1bond.get(stripped_map.get(smi_arr[i], ""), np.empty(0, dtype=np.float64))
        raw_censor[i], raw_1bond[i] = score_pair(f_orig, specs, empty_spectrum=False)
        stereo_censor[i], stereo_1bond[i] = score_pair(f_strp, specs, empty_spectrum=False)

    # Empty spectrum (∅) blind scores = 0.0 identically for both signals
    key_df = U.rows[list(OS.KEY_COLS)].copy()
    blind_df_censor = key_df.assign(score=0.0)
    blind_df_1bond = key_df.assign(score=0.0)
    stereo_df_censor = key_df.assign(score=stereo_censor)
    stereo_df_1bond = key_df.assign(score=stereo_1bond)

    # 6. P1 Compatible Null Donors (up_to_3_spectra)
    log("  Scoring P1 compatible null donors on up_to_3_spectra...")
    donors_df = OS.build_compat_null_donors(U)
    mol_to_donors: dict[tuple[str, str], list[str]] = defaultdict(list)
    for r in donors_df.itertuples(index=False):
        if pd.notna(r.donor_molecule_id) and r.donor_molecule_id is not None:
            mol_to_donors[(str(r.dataset), str(r.molecule_id))].append(str(r.donor_molecule_id))

    # Build mean donor score per row directly (matching orthogonal_scorecard.py's spectrum_centered_scores contract)
    null_rows_censor: list[tuple] = []
    null_rows_1bond: list[tuple] = []
    key_vals = U.rows["key"].astype(str).to_numpy()
    orow_vals = U.rows["orig_row"].to_numpy()

    for i in range(n_rows):
        dlist = mol_to_donors.get((ds_arr[i], mid_arr[i]))
        if not dlist:
            continue
        frags = smi_to_1bond.get(smi_arr[i], np.empty(0, dtype=np.float64))
        for d_mid in dlist:
            d_specs = q_spectra_by_mol.get(f"{ds_arr[i]}|{d_mid}", [])
            sc_c, sc_1 = score_pair(frags, d_specs, empty_spectrum=False)
            null_rows_censor.append((ds_arr[i], mid_arr[i], key_vals[i], orow_vals[i], d_mid, sc_c))
            null_rows_1bond.append((ds_arr[i], mid_arr[i], key_vals[i], orow_vals[i], d_mid, sc_1))

    null_cols = list(OS.KEY_COLS) + ["donor_molecule_id", "score"]
    null_df_censor = pd.DataFrame(null_rows_censor, columns=null_cols)
    null_df_1bond = pd.DataFrame(null_rows_1bond, columns=null_cols)
    del null_rows_censor, null_rows_1bond
    log(f"  Scored {len(null_df_censor):,} P1 (row, donor) pairs.")

    # 7. P2 Exact Twin-Swap Pairs (up_to_3_spectra)
    log("  Scoring P2 exact twin-swap pairs on up_to_3_spectra...")
    tw_pairs = OS.build_twin_swap_pairs(U)
    tw_eval_keys: set[tuple[str, str, str, str]] = set()
    for r in tw_pairs.itertuples(index=False):
        tw_eval_keys.add((str(r.dataset), str(r.mol_a), str(r.key_a), str(r.smiles_a)))
        tw_eval_keys.add((str(r.dataset), str(r.mol_b), str(r.key_b), str(r.smiles_b)))
        tw_eval_keys.add((str(r.dataset), str(r.mol_a), str(r.key_b), str(r.smiles_b)))
        tw_eval_keys.add((str(r.dataset), str(r.mol_b), str(r.key_a), str(r.smiles_a)))

    tw_c_rows = []
    tw_1_rows = []
    for ds_t, smid, ckey, csmi in sorted(tw_eval_keys):
        specs = q_spectra_by_mol.get(f"{ds_t}|{smid}", [])
        frags = smi_to_1bond.get(csmi, np.empty(0, dtype=np.float64))
        sc_c, sc_1 = score_pair(frags, specs, empty_spectrum=False)
        tw_c_rows.append((ds_t, smid, ckey, sc_c))
        tw_1_rows.append((ds_t, smid, ckey, sc_1))
    tw_cols = ["dataset", "spectrum_molecule_id", "candidate_key", "score"]
    tw_df_censor = pd.DataFrame(tw_c_rows, columns=tw_cols)
    tw_df_1bond = pd.DataFrame(tw_1_rows, columns=tw_cols)

    # 8. Evaluate BOTH signals through pinned 9c500075 Scorecard (with P1, P2, P3, n_knockoffs=20, n_boot=2000)
    log("  Running pinned 9c500075 Scorecard (P1/P2/P3 + 20 knockoffs + 2000 scaffold bootstrap)...")
    sc = OS.Scorecard(U, seed=0, log=log)
    res_censor = OS.evaluate_signal(
        sc,
        raw_censor,
        name="censor_neg_ev_up3",
        null_scores=null_df_censor,
        twin_scores=tw_df_censor,
        blind_scores=blind_df_censor,
        stereo_scores=stereo_df_censor,
        n_knockoffs=20,
        n_boot=2000,
        seed=0,
        log=log,
    )
    res_1bond = OS.evaluate_signal(
        sc,
        raw_1bond,
        name="raw_1bond_cov_up3",
        null_scores=null_df_1bond,
        twin_scores=tw_df_1bond,
        blind_scores=blind_df_1bond,
        stereo_scores=stereo_df_1bond,
        n_knockoffs=20,
        n_boot=2000,
        seed=0,
        log=log,
    )
    holm = OS.apply_holm_gate({"censor_neg_ev_up3": res_censor, "raw_1bond_cov_up3": res_1bond})

    # Assert 0 up_to_16_spectra reads and 0 locked reads in U.manifest
    sc_manifest = U.manifest.to_json()
    opened_paths = [f["path"] for f in sc_manifest.get("files", [])]
    assert not any("up_to_16_spectra" in p for p in opened_paths), f"up_to_16_spectra read! {opened_paths}"
    assert sc_manifest.get("n_locked_paths_opened", 0) == 0

    c_go = bool(res_censor["gate_stage0"]["go"])
    r_go = bool(res_1bond["gate_stage0"]["go"])
    c_dnll_bf = res_censor["axis_c"]["B_full|native|S"]["union"]["population"]["np_eq"]
    c_dnll_bs = res_censor["axis_c"]["B_spec|native|S"]["union"]["population"]["np_eq"]
    r_dnll_bf = res_1bond["axis_c"]["B_full|native|S"]["union"]["population"]["np_eq"]
    r_dnll_bs = res_1bond["axis_c"]["B_spec|native|S"]["union"]["population"]["np_eq"]

    log(
        f"  APPLES-TO-APPLES up_to_3_spectra RESULT:\n"
        f"    censor_neg_ev_up3: B_full ΔNLL_⊥={c_dnll_bf['point']:+.5f} [{c_dnll_bf['lo']:+.5f}, {c_dnll_bf['hi']:+.5f}], "
        f"B_spec ΔNLL_⊥={c_dnll_bs['point']:+.5f}, knockoff_pass={res_censor['axis_c']['knockoff']['pass']}, "
        f"gate_stage0.go={c_go}, purity={res_censor['gate_stage0']['purity']}\n"
        f"    raw_1bond_cov_up3: B_full ΔNLL_⊥={r_dnll_bf['point']:+.5f} [{r_dnll_bf['lo']:+.5f}, {r_dnll_bf['hi']:+.5f}], "
        f"B_spec ΔNLL_⊥={r_dnll_bs['point']:+.5f}, knockoff_pass={res_1bond['axis_c']['knockoff']['pass']}, "
        f"gate_stage0.go={r_go}, purity={res_1bond['gate_stage0']['purity']}"
    )

    # Update report keeping Tasks 1-3 untouched!
    existing["task4_up_to_3_scorecard"] = {
        "scorecard_commit": "9c500075",
        "scorecard_py_sha256": sha256_file(sc_py),
        "basis_registry_sha256": sha256_file(reg_json),
        "query_spectra_source": "queries/up_to_3_spectra.parquet (apples-to-apples with dev04_cube)",
        "elapsed_seconds": round(time.time() - t0, 2),
        "opened_path_manifest": sc_manifest,
        "censor_neg_ev_up3": res_censor,
        "raw_1bond_cov_up3": res_1bond,
        "holm_gate": holm,
    }
    existing["task4_dev04_s_sel_censoring_probe_superseded_up16_note"] = (
        "Original Task 4 read queries/up_to_16_spectra.parquet (confounded vs dev04_cube's up_to_3_spectra.parquet) "
        "and omitted P1 S* and 20-knockoff gates. Replaced by task4_up_to_3_scorecard as the authoritative apples-to-apples gate."
    )
    # Remove the confounded up_to_16 probe from top-level recommendation and set recommendation strictly from fail-closed up_to_3 scorecard!
    true_dh1 = existing["task3_peak_cooccurrence_cmi"]["conditional_entropy_reduction_top48"]["true_chemical_cascade_delta_H1_bits"]
    cooc_dauc = existing["task3_peak_cooccurrence_cmi"]["close_isomer_cooccurrence_discrimination"]["delta_roc_auc"]
    cooc_ci_lo = existing["task3_peak_cooccurrence_cmi"]["close_isomer_cooccurrence_discrimination"]["delta_roc_auc_ci95"][0]
    gate_cascade_strong = (true_dh1 >= 0.15) or (cooc_dauc >= 0.01 and cooc_ci_lo > 0.0)

    if c_go:
        final_dec = "GO"
    elif r_go or (gate_cascade_strong and res_censor["axis_c"]["knockoff"]["pass"]):
        final_dec = "CONDITIONAL_RESERVE"
    else:
        final_dec = "NO_GO"

    existing["track_d_recommendation"] = {
        "decision": final_dec,
        "authoritative_source": "task4_up_to_3_scorecard (pinned 9c500075, up_to_3_spectra.parquet)",
        "censor_neg_ev_up3_stage0_go": c_go,
        "raw_1bond_cov_up3_stage0_go": r_go,
        "censor_neg_ev_up3_knockoff_pass": bool(res_censor["axis_c"]["knockoff"]["pass"]),
        "raw_1bond_cov_up3_knockoff_pass": bool(res_1bond["axis_c"]["knockoff"]["pass"]),
        "censor_neg_ev_up3_purity": res_censor["gate_stage0"]["purity"],
        "gate_cascade_strong": bool(gate_cascade_strong),
    }

    rep_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    log(f"Updated {rep_path} with authoritative up_to_3_spectra scorecard results (decision={final_dec}).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task4-up3-scorecard", action="store_true", help="Run Task 4 apples-to-apples up_to_3_spectra addendum via pinned 9c500075 scorecard.")
    args = ap.parse_args()
    if args.task4_up3_scorecard:
        run_task4_up3_scorecard()
    else:
        main()
