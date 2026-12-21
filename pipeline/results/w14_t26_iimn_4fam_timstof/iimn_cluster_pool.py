"""Wave 14-3 Task Card T26 — 0-CU CPU Per-Shift, Per-Source Multi-Decoy IIMN Audit
on the 516,081-Spectrum Deduplicated Unlabelled Real Bruker timsTOF Pool.

Audits co-eluting positive-mode Bruker timsTOF spectra from:
  1. `build/w12_timsbench_iimn/timsbench_27studies_spectra.parquet`
     (`overlaps_piper_study == False`: 287,914 spectra across 25 merged study files)
  2. `build/track3_timstof_ssl_piper/spectra.parquet`
     (`kept == True & excluded_overlap == False`: 228,167 spectra across 20 runs)

For each source and each `|ΔRT|` tolerance independently, counts real co-eluting matches
per individual partner adduct (`[M+Na]+`, `[M+K]+`, `[M+NH4]+`, `[M-H2O+H]+`, `[M-2H2O+H]+`)
against the mean of 3 chemically impossible decoy shifts (`+7.03`, `+11.05`, `-7.03 Da`)
at `<= 10.0 ppm` neutral mass tolerance.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from clean.adducts import H2O, K, NA, NH4, PROTON
from pipeline.paths import INPUTS

DEFAULT_TIMSBENCH_27 = INPUTS / "w12_timsbench_iimn" / "timsbench_27studies_spectra.parquet"
DEFAULT_PIPER = INPUTS / "track3_timstof_ssl_piper" / "spectra.parquet"
DEFAULT_OUT_JSON = ROOT / "pipeline" / "results" / "w14_t26_iimn_4fam_timstof" / "iimn_pool_clustering.json"

PARTNER_SHIFTS_DA: dict[str, float] = {
    "[M+Na]+": NA - PROTON,
    "[M+K]+": K - PROTON,
    "[M+NH4]+": NH4 - PROTON,
    "[M-H2O+H]+": -H2O,
    "[M-2H2O+H]+": -2.0 * H2O,
}
DECOY_SHIFTS_DA: dict[str, float] = {
    "decoy_+7.03Da": 7.030000,
    "decoy_+11.05Da": 11.050000,
    "decoy_-7.03Da": -7.030000,
}


def cluster_run_iimn(
    rt_sec: np.ndarray,
    precursor_mz: np.ndarray,
    n_peaks: np.ndarray,
    row_indices: np.ndarray,
    *,
    rt_tol_sec: float = 2.5,
    ppm_tol: float = 10.0,
    min_neutral_mass: float = 100.0,
    max_neutral_mass: float = 1500.0,
    min_peaks: int = 3,
    partner_shifts: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Find deduplicated co-eluting multi-adduct IIMN groups within one LC-MS/MS run."""
    shifts = PARTNER_SHIFTS_DA if partner_shifts is None else partner_shifts
    n = len(rt_sec)
    if n < 2:
        return []

    order = np.argsort(rt_sec, kind="mergesort")
    rt = rt_sec[order]
    mz = precursor_mz[order]
    npk = n_peaks[order]
    ridx = row_indices[order]

    shift_items = list(shifts.items())
    raw_groups: list[dict[str, Any]] = []

    for i in range(n):
        if npk[i] < min_peaks:
            continue
        m_neutral = float(mz[i]) - PROTON
        if m_neutral < min_neutral_mass or m_neutral > max_neutral_mass:
            continue
        dmz_tol = m_neutral * (ppm_tol * 1e-6)
        lo = int(np.searchsorted(rt, rt[i] - rt_tol_sec, side="left"))
        hi = int(np.searchsorted(rt, rt[i] + rt_tol_sec, side="right"))
        if hi - lo <= 1:
            continue

        win_mz = mz[lo:hi]
        win_rt = rt[lo:hi]
        win_npk = npk[lo:hi]

        partners: dict[str, tuple[int, float, float]] = {}
        for ad_name, dshift in shift_items:
            target_mz = float(mz[i]) + dshift
            diffs = np.abs(win_mz - target_mz)
            cand_rel = np.flatnonzero((diffs <= dmz_tol) & (win_npk >= min_peaks))
            if len(cand_rel) == 0:
                continue
            cand_rel = cand_rel[cand_rel != (i - lo)]
            if len(cand_rel) == 0:
                continue
            best_rel = min(
                cand_rel.tolist(),
                key=lambda k: (abs(float(win_rt[k]) - float(rt[i])), -int(win_npk[k])),
            )
            j = lo + best_rel
            partners[ad_name] = (int(ridx[j]), float(rt[j]), float(mz[j]))

        if partners:
            raw_groups.append(
                {
                    "mh_row_idx": int(ridx[i]),
                    "mh_rt_sec": float(rt[i]),
                    "mh_mz": float(mz[i]),
                    "mh_n_peaks": int(npk[i]),
                    "neutral_mass": m_neutral,
                    "n_partner_adducts": len(partners),
                    "partner_adducts": sorted(partners.keys()),
                    "partner_row_indices": {k: v[0] for k, v in partners.items()},
                }
            )

    if not raw_groups:
        return []

    raw_groups.sort(key=lambda g: (-g["n_partner_adducts"], -g["mh_n_peaks"], g["mh_rt_sec"]))
    kept: list[dict[str, Any]] = []
    kept_rt: list[float] = []
    kept_m: list[float] = []

    for g in raw_groups:
        gm = g["neutral_mass"]
        grt = g["mh_rt_sec"]
        dup = False
        for km, krt in zip(kept_m, kept_rt):
            if abs(grt - krt) <= rt_tol_sec and abs(gm - km) <= km * (ppm_tol * 1e-6):
                dup = True
                break
        if not dup:
            kept.append(g)
            kept_rt.append(grt)
            kept_m.append(gm)

    kept.sort(key=lambda g: g["mh_rt_sec"])
    return kept


def audit_source_per_shift(
    df: pd.DataFrame,
    *,
    run_col: str,
    rt_col: str,
    mz_col: str,
    peaks_col: str,
    rt_tols: tuple[float, ...],
    ppm_tol: float = 10.0,
) -> dict[str, Any]:
    """Run per-shift real vs 3-decoy audit across RT tolerances for one pool source."""
    out: dict[str, Any] = {}
    groups_by_run = [
        (
            g[rt_col].to_numpy(dtype=np.float64),
            g[mz_col].to_numpy(dtype=np.float64),
            g[peaks_col].to_numpy(dtype=np.int64),
            g["orig_idx"].to_numpy(dtype=np.int64),
        )
        for _, g in df.groupby(run_col, sort=False)
    ]

    for rt_tol in rt_tols:
        real_counts = {k: 0 for k in PARTNER_SHIFTS_DA}
        decoy_counts = {k: 0 for k in DECOY_SHIFTS_DA}
        for rt, mz, npk, ridx in groups_by_run:
            for k, sh in PARTNER_SHIFTS_DA.items():
                real_counts[k] += len(
                    cluster_run_iimn(rt, mz, npk, ridx, rt_tol_sec=rt_tol, ppm_tol=ppm_tol, partner_shifts={k: sh})
                )
            for k, sh in DECOY_SHIFTS_DA.items():
                decoy_counts[k] += len(
                    cluster_run_iimn(rt, mz, npk, ridx, rt_tol_sec=rt_tol, ppm_tol=ppm_tol, partner_shifts={k: sh})
                )
        mean_dec = float(np.mean(list(decoy_counts.values())))
        per_adduct = {}
        for k, cnt in real_counts.items():
            ratio = mean_dec / cnt if cnt else None
            per_adduct[k] = {
                "real_groups": int(cnt),
                "mean_decoy_to_real": round(ratio, 4) if ratio is not None else None,
                "passes_10pct_decoy_bar": bool(ratio is not None and ratio <= 0.10),
            }
        out[f"rt_tol_{rt_tol:.1f}s"] = {
            "decoy_counts": decoy_counts,
            "mean_decoy_groups": round(mean_dec, 2),
            "per_adduct": per_adduct,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--timsbench-27", type=Path, default=DEFAULT_TIMSBENCH_27)
    ap.add_argument("--piper", type=Path, default=DEFAULT_PIPER)
    ap.add_argument("--ppm-tol", type=float, default=10.0)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    tb = pd.read_parquet(
        args.timsbench_27,
        columns=["study_id", "member_name", "rt_sec", "precursor_mz", "mz", "overlaps_piper_study"],
    )
    tb["orig_idx"] = np.arange(len(tb), dtype=np.int64)
    tb_clean = tb.loc[~tb["overlaps_piper_study"].astype(bool)].copy()
    tb_clean["run_key"] = tb_clean["study_id"].astype(str) + "/" + tb_clean["member_name"].astype(str)
    tb_clean["n_peaks"] = [len(x) if x is not None else 0 for x in tb_clean["mz"]]

    pi = pd.read_parquet(
        args.piper,
        columns=["dataset", "run", "rt_s", "precursor_mz", "mz", "kept", "excluded_overlap"],
    )
    pi["orig_idx"] = np.arange(len(pi), dtype=np.int64)
    pi_clean = pi.loc[pi["kept"].astype(bool) & (~pi["excluded_overlap"].astype(bool))].copy()
    pi_clean["run_key"] = pi_clean["dataset"].astype(str) + "/" + pi_clean["run"].astype(str)
    pi_clean["n_peaks"] = [len(x) if x is not None else 0 for x in pi_clean["mz"]]

    piper_audit = audit_source_per_shift(
        pi_clean,
        run_col="run_key",
        rt_col="rt_s",
        mz_col="precursor_mz",
        peaks_col="n_peaks",
        rt_tols=(2.5, 1.0),
        ppm_tol=args.ppm_tol,
    )
    tb_audit = audit_source_per_shift(
        tb_clean,
        run_col="run_key",
        rt_col="rt_sec",
        mz_col="precursor_mz",
        peaks_col="n_peaks",
        rt_tols=(2.5, 1.0, 0.5),
        ppm_tol=args.ppm_tol,
    )

    report = {
        "schema_version": "w14_t26_iimn_per_shift_decoy_audit/v2",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ppm_tol": args.ppm_tol,
        "decoy_shifts_da": DECOY_SHIFTS_DA,
        "pool_inputs": {
            "timsbench_27studies_raw": int(len(tb)),
            "timsbench_27studies_dedup_clean": int(len(tb_clean)),
            "timsbench_27studies_runs": int(tb_clean["run_key"].nunique()),
            "piper_raw": int(len(pi)),
            "piper_dedup_clean": int(len(pi_clean)),
            "piper_runs": int(pi_clean["run_key"].nunique()),
            "combined_dedup_clean_spectra": int(len(tb_clean) + len(pi_clean)),
        },
        "piper_timstof_audit": piper_audit,
        "timsbench_27studies_audit": tb_audit,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_json}")


if __name__ == "__main__":
    main()
