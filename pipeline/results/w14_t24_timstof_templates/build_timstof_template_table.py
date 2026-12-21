"""Build compact unlabelled real Bruker timsTOF NP style template table (T24, 0 CU, 0 CASMI).

Reads strictly unlabelled spectral pools:
  - build/w12_timsbench_iimn/timsbench_27studies_spectra.parquet (317,375 rows; 287,914 non-piper)
  - build/track3_timstof_ssl_piper/spectra.parquet (244,137 rows; 228,167 kept & non-overlap)

Extracts ZERO labels — only unlabelled spectral style statistics (peak-count survival,
dynamic range, 16-knot intensity quantiles, precursor Survival Yield SY, and low-intensity
unassigned noise-peak statistics) stratified by:
  (polarity_id, adduct_class_id, precursor_mz_bin_id, collision_energy_bin_id)

Audits and excludes any spectrum matching enveda_0_4 (folds 0-4 ONLY) within 10 ppm
precursor m/z and cosine >= 0.90 (0 CASMI files read).
Saves a compact pure-NumPy .npz (< 5 MB, allow_pickle=False) under the worktree's
build/w14_t24_timstof_templates/timstof_np_templates.npz.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.isomer_rank.featurise import N_PEAKS
from pipeline.paths import INPUTS, OUT
from pipeline.threading_guard import configure_worker_threads

TIMSBENCH_PATH = INPUTS / "w12_timsbench_iimn" / "timsbench_27studies_spectra.parquet"
PIPER_PATH = INPUTS / "track3_timstof_ssl_piper" / "spectra.parquet"
ENVEDA_DIR = INPUTS / "evaluation" / "enveda_natural_products" / "3a087f5cd97bb869"

OUT_NPZ = OUT / "w14_t24_timstof_templates" / "timstof_np_templates.npz"
OUT_AUDIT = Path(__file__).resolve().parent / "template_table_audit.json"

ADDUCT_CLASS_NAMES: tuple[str, ...] = (
    "unassigned",    # 0
    "protonated",    # 1: [M+H]+, [M-H2O+H]+, [M-2H2O+H]+, [M]+
    "alkali",        # 2: [M+Na]+, [M+K]+
    "ammonium",      # 3: [M+NH4]+
    "deprotonated",  # 4: [M-H]-, [M+CH2O2-H]-, [M+Cl]-
)
MZ_BIN_EDGES: tuple[float, ...] = (250.0, 400.0, 550.0, 750.0)  # 5 bins: 0..4
CE_BIN_NAMES: tuple[str, ...] = ("missing", "low_lt25", "mid_25_45", "high_ge45")
QUANTILE_GRID = np.linspace(0.0, 1.0, 16, dtype=np.float64)


def classify_adduct(adduct_raw: str | None) -> int:
    s = (adduct_raw or "").strip()
    if not s:
        return 0
    if s in ("[M+H]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M]+", "[2M+2H]+2", "[2M+2H-2H2O]+2"):
        return 1
    if s in ("[M+Na]+", "[M+K]+", "[2M+2Na]+2", "[2M+2K]+2"):
        return 2
    if s in ("[M+NH4]+",):
        return 3
    if s.endswith("-"):
        return 4
    return 0


def classify_mz_bin(pmz: float) -> int:
    if not np.isfinite(pmz):
        return 2
    for idx, edge in enumerate(MZ_BIN_EDGES):
        if pmz < edge:
            return idx
    return len(MZ_BIN_EDGES)


def classify_ce_bin(ce_ev: float) -> int:
    if not np.isfinite(ce_ev) or ce_ev < 0.0:
        return 0
    if ce_ev < 25.0:
        return 1
    if ce_ev < 45.0:
        return 2
    return 3


def _greedy_cosine(m1: np.ndarray, i1: np.ndarray, m2: np.ndarray, i2: np.ndarray, tol_da: float = 0.02) -> float:
    if len(m1) == 0 or len(m2) == 0:
        return 0.0
    n1 = float(np.linalg.norm(i1))
    n2 = float(np.linalg.norm(i2))
    if n1 <= 0.0 or n2 <= 0.0:
        return 0.0
    a1 = i1 / n1
    a2 = i2 / n2
    j = 0
    dot = 0.0
    for k in range(len(m1)):
        mk = m1[k]
        while j < len(m2) and m2[j] < mk - tol_da:
            j += 1
        best_j = -1
        best_d = tol_da + 1.0
        jj = j
        while jj < len(m2) and m2[jj] <= mk + tol_da:
            d = abs(m2[jj] - mk)
            if d < best_d:
                best_d = d
                best_j = jj
            jj += 1
        if best_j >= 0:
            dot += float(a1[k] * a2[best_j])
    return min(1.0, dot)


def _load_enveda04_for_overlap_check() -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Load enveda_0_4 (folds 0-4 ONLY) precursor m/z and cleaned peaks for overlap exclusion."""
    splits = pq.read_table(ENVEDA_DIR / "splits.parquet")
    valid_cases = {
        cid
        for cid, fold in zip(splits["case_id"].to_pylist(), splits["fold"].to_pylist())
        if fold in {"0", "1", "2", "3", "4"}
    }
    eq = pq.read_table(
        ENVEDA_DIR / "queries" / "up_to_8_spectra.parquet",
        columns=["molecule_id", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"],
    )
    eq = eq.filter([m in valid_cases for m in eq["molecule_id"].to_pylist()])
    pmzs = eq["precursor_mz"].to_numpy().astype(np.float64)
    specs: list[tuple[np.ndarray, np.ndarray]] = []
    for m, it in zip(eq["ms2_mzs"].to_pylist(), eq["ms2_normalized_intensities"].to_pylist()):
        ma = np.asarray(m, dtype=np.float64)
        ia = np.asarray(it, dtype=np.float64)
        valid = np.isfinite(ma) & np.isfinite(ia) & (ma > 0.0) & (ia > 0.0)
        ma, ia = ma[valid], ia[valid]
        if len(ma) > 0:
            ia = ia / float(ia.max())
            ord_idx = np.argsort(ma)
            ma, ia = ma[ord_idx], ia[ord_idx]
        specs.append((ma, ia))
    return pmzs, specs


def _extract_one_style(
    mz_arr: np.ndarray,
    it_arr: np.ndarray,
    pmz: float,
) -> tuple[int, float, float, float, float, np.ndarray] | None:
    valid = np.isfinite(mz_arr) & np.isfinite(it_arr) & (mz_arr > 0.0) & (it_arr > 0.0)
    if not valid.any():
        return None
    m = mz_arr[valid]
    it = it_arr[valid]
    if len(m) > N_PEAKS:
        keep = np.argpartition(it, -N_PEAKS)[-N_PEAKS:]
        m = m[keep]
        it = it[keep]
    mx = float(it.max())
    if mx <= 0.0:
        return None
    it = it / mx
    k_peaks = int(len(it))

    tol = max(0.02, pmz * 20e-6) if np.isfinite(pmz) and pmz > 0.0 else 0.02
    mp = np.abs(m - pmz) <= tol
    prec_ratio = float(it[mp].max()) if mp.any() else 0.0

    # Unassigned low-intensity noise-peak stats (non-precursor peaks with intensity < 0.05)
    non_p = ~mp
    n_non_p = int(non_p.sum())
    if n_non_p > 0:
        low_mask = non_p & (it < 0.05)
        noise_frac = float(low_mask.sum() / n_non_p)
        if low_mask.any() and np.isfinite(pmz) and pmz > 0.0:
            rel = np.clip(m[low_mask] / pmz, 0.05, 1.05)
            q25, q75 = np.quantile(rel, [0.25, 0.75])
        else:
            q25, q75 = 0.25, 0.85
    else:
        noise_frac = 0.0
        q25, q75 = 0.25, 0.85

    s_it = np.sort(it)
    if k_peaks == 1:
        qs = np.ones(16, dtype=np.float64)
    else:
        qs = np.quantile(s_it, QUANTILE_GRID)
        qs[0] = float(s_it[0])
        qs[-1] = 1.0
    return k_peaks, prec_ratio, noise_frac, float(q25), float(q75), qs


def main() -> None:
    t0 = time.perf_counter()
    configure_worker_threads(1)
    rng = np.random.default_rng(20261205)

    print("[T24] Loading enveda_0_4 (folds 0-4 ONLY) for overlap check (0 CASMI files read)...", flush=True)
    env_pmzs, env_specs = _load_enveda04_for_overlap_check()
    env_order = np.argsort(env_pmzs)
    env_pmzs_sorted = env_pmzs[env_order]
    env_specs_sorted = [env_specs[i] for i in env_order]

    def _overlaps_enveda04(pmz: float, m_arr: np.ndarray, i_arr: np.ndarray) -> bool:
        if not np.isfinite(pmz) or pmz <= 0.0:
            return False
        tol = max(0.01, pmz * 10e-6)
        lo = int(np.searchsorted(env_pmzs_sorted, pmz - tol, side="left"))
        hi = int(np.searchsorted(env_pmzs_sorted, pmz + tol, side="right"))
        if lo >= hi:
            return False
        ord_m = np.argsort(m_arr)
        ms, is_ = m_arr[ord_m], i_arr[ord_m]
        for idx in range(lo, hi):
            em, ei = env_specs_sorted[idx]
            if _greedy_cosine(ms, is_, em, ei, tol_da=0.02) >= 0.90:
                return True
        return False

    # Reservoir per (pol, adduct_class, mz_bin, ce_bin) bin
    MAX_PER_BIN = 600
    bin_counts: dict[tuple[int, int, int, int], int] = defaultdict(int)
    bin_reservoirs: dict[tuple[int, int, int, int], list[tuple[int, float, float, bool, float, float, float, np.ndarray]]] = defaultdict(list)
    bin_k_sums: dict[tuple[int, int, int, int], float] = defaultdict(float)
    bin_sy_sums: dict[tuple[int, int, int, int], float] = defaultdict(float)
    bin_min_log_sums: dict[tuple[int, int, int, int], float] = defaultdict(float)
    bin_noise_sums: dict[tuple[int, int, int, int], float] = defaultdict(float)

    def _ingest_row(
        pol_id: int,
        add_id: int,
        pmz: float,
        ce_ev: float,
        is_stepped: bool,
        mz_list: Any,
        it_list: Any,
    ) -> tuple[bool, bool]:
        m_arr = np.asarray(mz_list, dtype=np.float64)
        i_arr = np.asarray(it_list, dtype=np.float64)
        if _overlaps_enveda04(pmz, m_arr, i_arr):
            return False, True
        st = _extract_one_style(m_arr, i_arr, pmz)
        if st is None:
            return False, False
        k_peaks, prec_ratio, noise_frac, q25, q75, qs = st
        mz_bin = classify_mz_bin(pmz)
        ce_bin = classify_ce_bin(ce_ev)
        key = (pol_id, add_id, mz_bin, ce_bin)
        c = bin_counts[key]
        bin_counts[key] = c + 1
        bin_k_sums[key] += k_peaks
        bin_sy_sums[key] += prec_ratio
        bin_min_log_sums[key] += float(np.log10(max(qs[0], 1e-6)))
        bin_noise_sums[key] += noise_frac
        rec = (k_peaks, prec_ratio, ce_ev if np.isfinite(ce_ev) else -1.0, is_stepped, noise_frac, q25, q75, qs.astype(np.float16))
        res = bin_reservoirs[key]
        if len(res) < MAX_PER_BIN:
            res.append(rec)
        else:
            j = int(rng.integers(0, c + 1))
            if j < MAX_PER_BIN:
                res[j] = rec
        return True, False

    # 1. Ingest timsbench_27studies (non-piper rows only)
    print(f"[T24] Reading {TIMSBENCH_PATH}...", flush=True)
    tb = pq.read_table(
        TIMSBENCH_PATH,
        columns=["precursor_mz", "polarity", "adduct_raw", "ce_ev", "ce_raw", "mz", "inten", "overlaps_piper_study"],
    )
    tb_total = tb.num_rows
    tb_not_piper = ~tb["overlaps_piper_study"].to_numpy()
    tb_non_piper_count = int(tb_not_piper.sum())
    tb_idx = np.where(tb_not_piper)[0]
    tb_pmz = tb["precursor_mz"].to_numpy()
    tb_pol = tb["polarity"].to_pylist()
    tb_add = tb["adduct_raw"].to_pylist()
    tb_ce = tb["ce_ev"].to_numpy()
    tb_ce_raw = tb["ce_raw"].to_pylist()
    tb_mz = tb["mz"]
    tb_it = tb["inten"]

    tb_kept = 0
    tb_env_overlap = 0
    tb_empty = 0
    for idx in tb_idx:
        i = int(idx)
        pol_id = 1 if tb_pol[i] == "+" else 0
        add_id = classify_adduct(tb_add[i])
        ce_val = float(tb_ce[i]) if np.isfinite(tb_ce[i]) else -1.0
        ce_s = tb_ce_raw[i] or ""
        is_stp = ("," in ce_s) or ("-" in ce_s)
        ok, ov = _ingest_row(pol_id, add_id, float(tb_pmz[i]), ce_val, is_stp, tb_mz[i].as_py(), tb_it[i].as_py())
        if ov:
            tb_env_overlap += 1
        elif ok:
            tb_kept += 1
        else:
            tb_empty += 1
    print(
        f"  timsbench_27studies: total={tb_total:,}, non_piper={tb_non_piper_count:,}, "
        f"kept={tb_kept:,}, enveda04_overlap_excluded={tb_env_overlap}, empty={tb_empty}",
        flush=True,
    )

    # 2. Ingest piper_ssl (kept & ~excluded_overlap)
    print(f"[T24] Reading {PIPER_PATH}...", flush=True)
    pp = pq.read_table(
        PIPER_PATH,
        columns=["precursor_mz", "polarity", "collision_energy_ev", "mz", "intensity", "kept", "excluded_overlap"],
    )
    pp_total = pp.num_rows
    pp_valid_mask = pp["kept"].to_numpy() & (~pp["excluded_overlap"].to_numpy())
    pp_valid_count = int(pp_valid_mask.sum())
    pp_idx = np.where(pp_valid_mask)[0]
    pp_pmz = pp["precursor_mz"].to_numpy()
    pp_pol = pp["polarity"].to_pylist()
    pp_ce = pp["collision_energy_ev"].to_numpy()
    pp_mz = pp["mz"]
    pp_it = pp["intensity"]

    pp_kept = 0
    pp_env_overlap = 0
    pp_empty = 0
    for idx in pp_idx:
        i = int(idx)
        pol_id = 1 if pp_pol[i] == "+" else 0
        ce_val = float(pp_ce[i]) if np.isfinite(pp_ce[i]) else -1.0
        ok, ov = _ingest_row(pol_id, 0, float(pp_pmz[i]), ce_val, False, pp_mz[i].as_py(), pp_it[i].as_py())
        if ov:
            pp_env_overlap += 1
        elif ok:
            pp_kept += 1
        else:
            pp_empty += 1
    print(
        f"  piper_ssl: total={pp_total:,}, kept_non_overlap={pp_valid_count:,}, "
        f"kept={pp_kept:,}, enveda04_overlap_excluded={pp_env_overlap}, empty={pp_empty}",
        flush=True,
    )

    # Flatten reservoirs into compact pure-NumPy arrays sorted by bin key
    sorted_keys = sorted(bin_reservoirs.keys())
    bin_keys_arr = np.array(sorted_keys, dtype=np.int16)  # (B, 4)
    bin_counts_arr = np.array([bin_counts[k] for k in sorted_keys], dtype=np.int64)
    bin_offsets = np.zeros(len(sorted_keys) + 1, dtype=np.int32)

    all_k: list[int] = []
    all_sy: list[float] = []
    all_ce: list[float] = []
    all_stp: list[bool] = []
    all_nf: list[float] = []
    all_q25: list[float] = []
    all_q75: list[float] = []
    all_qs: list[np.ndarray] = []

    bin_summary: list[dict[str, Any]] = []
    for bi, k in enumerate(sorted_keys):
        res = bin_reservoirs[k]
        bin_offsets[bi + 1] = bin_offsets[bi] + len(res)
        for rec in res:
            all_k.append(rec[0])
            all_sy.append(rec[1])
            all_ce.append(rec[2])
            all_stp.append(rec[3])
            all_nf.append(rec[4])
            all_q25.append(rec[5])
            all_q75.append(rec[6])
            all_qs.append(rec[7])
        cnt = bin_counts[k]
        bin_summary.append(
            {
                "polarity": "+" if k[0] == 1 else "-",
                "adduct_class": ADDUCT_CLASS_NAMES[k[1]],
                "mz_bin": int(k[2]),
                "ce_bin": CE_BIN_NAMES[k[3]],
                "n_pool": int(cnt),
                "n_reservoir": int(len(res)),
                "mean_k_peaks": round(bin_k_sums[k] / cnt, 2),
                "mean_prec_sy": round(bin_sy_sums[k] / cnt, 4),
                "mean_log10_min_inten": round(bin_min_log_sums[k] / cnt, 4),
                "mean_noise_peak_frac": round(bin_noise_sums[k] / cnt, 4),
            }
        )

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ,
        schema_version=np.array(["w14_t24_timstof_templates/v1"]),
        mz_bin_edges=np.array(MZ_BIN_EDGES, dtype=np.float32),
        bin_keys=bin_keys_arr,
        bin_counts=bin_counts_arr,
        bin_offsets=bin_offsets,
        tpl_k_peaks=np.array(all_k, dtype=np.uint8),
        tpl_prec_ratio=np.array(all_sy, dtype=np.float16),
        tpl_ce_ev=np.array(all_ce, dtype=np.float16),
        tpl_is_stepped=np.array(all_stp, dtype=np.bool_),
        tpl_noise_frac=np.array(all_nf, dtype=np.float16),
        tpl_noise_mz_q25=np.array(all_q25, dtype=np.float16),
        tpl_noise_mz_q75=np.array(all_q75, dtype=np.float16),
        tpl_inten_quantiles=np.stack(all_qs, axis=0).astype(np.float16),
    )

    npz_bytes = OUT_NPZ.stat().st_size
    npz_sha256 = hashlib.sha256(OUT_NPZ.read_bytes()).hexdigest()

    audit = {
        "schema_version": "w14_t24_timstof_template_table_audit/v1",
        "casmi_files_read": 0,
        "labels_used": 0,
        "sources": {
            "timsbench_27studies": {
                "path": str(TIMSBENCH_PATH),
                "rows_on_disk": int(tb_total),
                "non_piper_rows": int(tb_non_piper_count),
                "ingested_rows": int(tb_kept),
                "enveda04_overlap_excluded": int(tb_env_overlap),
                "empty_excluded": int(tb_empty),
            },
            "piper_ssl": {
                "path": str(PIPER_PATH),
                "rows_on_disk": int(pp_total),
                "kept_non_overlap_rows": int(pp_valid_count),
                "ingested_rows": int(pp_kept),
                "enveda04_overlap_excluded": int(pp_env_overlap),
                "empty_excluded": int(pp_empty),
            },
            "combined_dedup_pool_rows": int(tb_non_piper_count + pp_valid_count),
            "combined_ingested_rows": int(tb_kept + pp_kept),
            "combined_enveda04_overlap_excluded": int(tb_env_overlap + pp_env_overlap),
        },
        "output_npz": {
            "path": str(OUT_NPZ),
            "bytes": int(npz_bytes),
            "size_mb": round(npz_bytes / (1024 * 1024), 4),
            "sha256": npz_sha256,
            "n_bins": int(len(sorted_keys)),
            "n_reservoir_templates": int(len(all_k)),
            "under_5mb_limit": bool(npz_bytes < 5 * 1024 * 1024),
        },
        "bins": bin_summary,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    OUT_AUDIT.parent.mkdir(parents=True, exist_ok=True)
    OUT_AUDIT.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[T24] Wrote {OUT_NPZ} ({npz_bytes:,} bytes = {audit['output_npz']['size_mb']} MB, "
        f"sha256={npz_sha256[:16]}..., {len(sorted_keys)} bins, {len(all_k):,} templates) "
        f"in {audit['elapsed_seconds']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
