"""Compute strictly deconfounded ISDB v5.0.0 10/20/40 eV spectral similarity on dev04_cube.

Computes energy-matched `isdb_hybrid` (0.5 cosine + 0.5 weighted entropy via
`pipeline/isomer_rank/simulated.py`) and `10->40 eV` breakdown-slope agreement
across all `dev04_cube` shortlist rows (`in_shortlist == True`), strictly
deconfounded by per-molecule centering ONLY over `has_isdb_pol == True`
candidates (`|C_m| >= 2`, uncovered = 0.0) plus a `shuffled-ISDB-within-covered`
negative control.

Strictly dev folds 0-4 only (zero CASMI files read, 0 CU, CPU only).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clean.adducts import norm_adduct
from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import simulated as SIM
from pipeline.paths import INPUTS
from pipeline.threading_guard import mp_worker_initializer
import bisect


class IsdbV5Store:
    """Fast binary-search reader for the IK14-sorted ISDB v5.0.0 Parquet store."""

    def __init__(self, store_dir: str | Path) -> None:
        self.store_dir = Path(store_dir)
        self.spectra_path = self.store_dir / "isdb_v5_spectra.parquet"
        idx_tbl = pq.read_table(self.store_dir / "ik14_index.parquet")
        self.ik14s: list[str] = idx_tbl["ik14"].to_pylist()
        self.first_rgs: list[int] = idx_tbl["first_row_group"].to_pylist()
        self.last_rgs: list[int] = idx_tbl["last_row_group"].to_pylist()

    def lookup(
        self,
        ik14s: list[str],
        min_peaks: int = 2,
    ) -> dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray, float]]:
        targets: set[str] = set()
        rgs: set[int] = set()
        for raw in ik14s:
            key = str(raw).strip().upper()[:14]
            pos = bisect.bisect_left(self.ik14s, key)
            if pos < len(self.ik14s) and self.ik14s[pos] == key:
                targets.add(key)
                for rg in range(self.first_rgs[pos], self.last_rgs[pos] + 1):
                    rgs.add(rg)
        if not rgs:
            return {}
        pf = pq.ParquetFile(self.spectra_path)
        out: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray, float]] = {}
        for rg in sorted(rgs):
            d = pf.read_row_group(rg).to_pydict()
            for ik, pol, ev, pep, n_p, mz, it in zip(
                d["ik14"], d["polarity"], d["energy_ev"], d["precursor_mz"], d["n_peaks"], d["mz"], d["intensity"]
            ):
                if ik in targets and int(n_p) >= min_peaks:
                    out[(ik, pol, int(ev))] = (np.asarray(mz, dtype=np.float32), np.asarray(it, dtype=np.float32), float(pep))
        return out


def _energy_weights(ev_raw: Any) -> dict[int, float]:
    """Map query collision_energy_ev to convex weights over ISDB {10, 20, 40} eV."""
    vals = SIM._parse_positive_energies(ev_raw)
    if not vals:
        return {20: 0.5, 40: 0.5}
    w = {10: 0.0, 20: 0.0, 40: 0.0}
    for v in vals:
        if v <= 15.0:
            w[10] += 1.0
        elif v <= 30.0:
            w[20] += 1.0
        else:
            w[40] += 1.0
    tot = sum(w.values())
    return {k: v / tot for k, v in w.items() if v > 0.0}


def _primary_energy(ev_raw: Any) -> int | None:
    vals = SIM._parse_positive_energies(ev_raw)
    if not vals:
        return None
    m = float(np.mean(vals))
    if m <= 15.0:
        return 10
    if m <= 30.0:
        return 20
    return 40


def _load_query_spectra_by_ds_mid() -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Load cleaned query spectra for the 4 dev datasets (ZERO CASMI)."""
    DC.assert_no_casmi(DC.DEV_DATASETS)
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds in DC.DEV_DATASETS:
        sp_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        t = pq.read_table(
            sp_path,
            columns=[
                "molecule_id",
                "adduct",
                "precursor_mz",
                "ms2_mzs",
                "ms2_normalized_intensities",
                "collision_energy_ev",
            ],
        ).to_pandas()
        for mid, add, pep, mz, it, ev in zip(
            t["molecule_id"].astype(str),
            t["adduct"],
            t["precursor_mz"],
            t["ms2_mzs"],
            t["ms2_normalized_intensities"],
            t["collision_energy_ev"],
        ):
            a_norm = norm_adduct(add)
            if not a_norm:
                continue
            pol = "pos" if a_norm.endswith("+") else ("neg" if a_norm.endswith("-") else None)
            if pol is None:
                continue
            p = SIM.peaks_of(mz, it, float(pep), a_norm, allow_extended_adducts=True)
            if p is None:
                continue
            cut, mmz, mw = p
            out.setdefault((ds, mid), []).append(
                {
                    "pol": pol,
                    "cut": float(cut),
                    "mmz": mmz,
                    "mw": mw,
                    "ew": _energy_weights(ev),
                    "primary_e": _primary_energy(ev),
                }
            )
    return out


# Globals for worker processes (forked read-only on Linux)
_G_QSPECS: dict[tuple[str, str], list[dict[str, Any]]] = {}
_G_ISDB: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]] = {}


def _score_chunk(
    tasks: list[tuple[int, str, str, str]],
) -> list[tuple[int, bool, float, float, float, float, float]]:
    """Score a chunk of (row_idx, ds, mid, ik14) pairs."""
    res: list[tuple[int, bool, float, float, float, float, float]] = []
    qspecs = _G_QSPECS
    isdb = _G_ISDB

    for row_idx, ds, mid, ik14 in tasks:
        qs = qspecs.get((ds, mid))
        if not qs:
            res.append((row_idx, False, 0.0, 0.0, 0.0, 0.0, 0.0))
            continue

        hyb_vals: list[float] = []
        cos_vals: list[float] = []
        ent_vals: list[float] = []
        maxe_vals: list[float] = []
        slope_vals: list[float] = []

        # Also track low-CE vs high-CE per polarity for multi-CE slope
        by_pol_low_high: dict[str, dict[str, list[tuple[float, float]]]] = {}

        for q in qs:
            pol = q["pol"]
            cut, mmz, mw = q["cut"], q["mmz"], q["mw"]
            ew = q["ew"]

            # Compute hybrid/cos/ent at available energies {10, 20, 40}
            e_cos: dict[int, float] = {}
            e_ent: dict[int, float] = {}
            e_hyb: dict[int, float] = {}
            for ev in (10, 20, 40):
                sp = isdb.get((ik14, pol, ev))
                if sp is None:
                    continue
                smz, sit = sp
                c = SIM.cosine(cut, mmz, mw, smz, sit)
                e = SIM.entropy_similarity(cut, mmz, mw, smz, sit)
                e_cos[ev] = c
                e_ent[ev] = e
                e_hyb[ev] = 0.5 * c + 0.5 * e

            if not e_hyb:
                continue

            # Energy-matched weighted average
            w_sum = 0.0
            c_acc = 0.0
            e_acc = 0.0
            h_acc = 0.0
            for ev, w in ew.items():
                if ev in e_hyb:
                    w_sum += w
                    c_acc += w * e_cos[ev]
                    e_acc += w * e_ent[ev]
                    h_acc += w * e_hyb[ev]
            if w_sum <= 0.0:
                c_val = float(np.mean(list(e_cos.values())))
                e_val = float(np.mean(list(e_ent.values())))
                h_val = float(np.mean(list(e_hyb.values())))
            else:
                c_val = c_acc / w_sum
                e_val = e_acc / w_sum
                h_val = h_acc / w_sum

            cos_vals.append(c_val)
            ent_vals.append(e_val)
            hyb_vals.append(h_val)
            maxe_vals.append(max(e_hyb.values()))

            # Single-spectrum CE slope agreement: matched energy minus other energies
            pe = q["primary_e"]
            if pe is not None and pe in e_hyb and len(e_hyb) >= 2:
                others = [v for k, v in e_hyb.items() if k != pe]
                slope_vals.append(e_hyb[pe] - float(np.mean(others)))

            # Multi-CE 10->40 breakdown slope tracking
            if pe is not None and 10 in e_hyb and 40 in e_hyb:
                bucket = "low" if pe in (10, 20) else "high"
                by_pol_low_high.setdefault(pol, {}).setdefault(bucket, []).append(
                    (0.5 * (e_hyb.get(10, e_hyb[40]) + e_hyb.get(20, e_hyb[10])), e_hyb[40])
                )

        if not hyb_vals:
            res.append((row_idx, False, 0.0, 0.0, 0.0, 0.0, 0.0))
            continue

        # Multi-CE diagonal minus off-diagonal if available, else single-spec CE slope
        multice_slopes: list[float] = []
        for pol, lh in by_pol_low_high.items():
            if "low" in lh and "high" in lh:
                low_s1020 = float(np.mean([x[0] for x in lh["low"]]))
                low_s40 = float(np.mean([x[1] for x in lh["low"]]))
                high_s1020 = float(np.mean([x[0] for x in lh["high"]]))
                high_s40 = float(np.mean([x[1] for x in lh["high"]]))
                multice_slopes.append((low_s1020 + high_s40) - (low_s40 + high_s1020))

        slope_val = (
            float(np.mean(multice_slopes))
            if multice_slopes
            else (float(np.mean(slope_vals)) if slope_vals else 0.0)
        )
        res.append(
            (
                row_idx,
                True,
                float(np.mean(hyb_vals)),
                float(np.mean(cos_vals)),
                float(np.mean(ent_vals)),
                float(np.mean(maxe_vals)),
                slope_val,
            )
        )
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute deconfounded ISDB v5.0.0 features on dev04_cube.")
    ap.add_argument("--isdb-dir", type=Path, default=INPUTS / "isdb_v5")
    ap.add_argument("--out-parquet", type=Path, required=True)
    ap.add_argument("--out-stats", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    cdir = DC.resolve_cube_dir(None)
    base = pq.read_table(
        cdir / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "orig_row", "in_shortlist", "is_answer"],
    ).to_pandas()
    DC.assert_no_casmi(base["dataset"].astype(str).unique().tolist())

    mols = pq.read_table(cdir / "molecules.parquet").to_pandas()
    mols["element_class"] = DC.molecule_element_classes(mols)
    g2 = pq.read_table(cdir / "channels" / "glacier_v2.parquet", columns=["g2_hybrid"]).to_pandas()

    n_rows = len(base)
    short_mask = base["in_shortlist"].to_numpy(bool)
    keys14 = base["key"].astype(str).str.upper().str[:14].to_numpy()

    # Load ISDB store for ONLY shortlist IK14s present in ISDB
    store = IsdbV5Store(args.isdb_dir)
    isdb_set = set(store.ik14s)
    short_idx = np.flatnonzero(short_mask)
    cand_iks = sorted({keys14[i] for i in short_idx if keys14[i] in isdb_set})
    print(f"[ISDB] Loading spectra for {len(cand_iks):,} shortlist IK14s from {args.isdb_dir}...", flush=True)
    raw_lookup = store.lookup(cand_iks, min_peaks=2)
    isdb_compact: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]] = {
        k: (v[0].astype(np.float64), v[1].astype(np.float64)) for k, v in raw_lookup.items()
    }
    print(f"[ISDB] Loaded {len(isdb_compact):,} spectra in {time.time() - t0:.1f}s", flush=True)

    # Load query spectra
    qspecs = _load_query_spectra_by_ds_mid()
    print(f"[ISDB] Loaded query spectra for {len(qspecs):,} (dataset, molecule_id) pairs", flush=True)

    # Build tasks for shortlist rows whose IK14 is in ISDB
    ds_arr = base["dataset"].astype(str).to_numpy()
    mid_arr = base["molecule_id"].astype(str).to_numpy()
    tasks = [
        (int(i), ds_arr[i], mid_arr[i], keys14[i])
        for i in short_idx
        if keys14[i] in isdb_set
    ]
    print(f"[ISDB] Scoring {len(tasks):,} shortlist rows across {args.workers} workers...", flush=True)

    global _G_QSPECS, _G_ISDB
    _G_QSPECS = qspecs
    _G_ISDB = isdb_compact

    has_isdb_pol = np.zeros(n_rows, dtype=bool)
    isdb_hybrid = np.zeros(n_rows, dtype=np.float64)
    isdb_cos = np.zeros(n_rows, dtype=np.float64)
    isdb_ent = np.zeros(n_rows, dtype=np.float64)
    isdb_maxe = np.zeros(n_rows, dtype=np.float64)
    isdb_slope = np.zeros(n_rows, dtype=np.float64)

    chunk_size = max(1, (len(tasks) + args.workers * 8 - 1) // (args.workers * 8))
    chunks = [tasks[i : i + chunk_size] for i in range(0, len(tasks), chunk_size)]

    if args.workers > 1:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=mp_worker_initializer,
        ) as ex:
            for out_chunk in ex.map(_score_chunk, chunks):
                for idx_r, ok, hyb, c, e, mx, slp in out_chunk:
                    has_isdb_pol[idx_r] = ok
                    isdb_hybrid[idx_r] = hyb
                    isdb_cos[idx_r] = c
                    isdb_ent[idx_r] = e
                    isdb_maxe[idx_r] = mx
                    isdb_slope[idx_r] = slp
    else:
        for ch in chunks:
            for idx_r, ok, hyb, c, e, mx, slp in _score_chunk(ch):
                has_isdb_pol[idx_r] = ok
                isdb_hybrid[idx_r] = hyb
                isdb_cos[idx_r] = c
                isdb_ent[idx_r] = e
                isdb_maxe[idx_r] = mx
                isdb_slope[idx_r] = slp

    # Strictly deconfounded per-molecule centering ONLY over covered candidates (|C_m| >= 2)
    isdb_hybrid_centered = np.zeros(n_rows, dtype=np.float64)
    isdb_hybrid_z = np.zeros(n_rows, dtype=np.float64)
    isdb_maxe_centered = np.zeros(n_rows, dtype=np.float64)
    isdb_slope_centered = np.zeros(n_rows, dtype=np.float64)
    isdb_hybrid_shuffled_centered = np.zeros(n_rows, dtype=np.float64)
    isdb_covered_count = np.zeros(n_rows, dtype=np.int32)

    rng = np.random.default_rng(42)
    df_grp = pd.DataFrame({"ds": ds_arr, "mid": mid_arr})
    for (_, _), g in df_grp.groupby(["ds", "mid"], sort=False):
        idx_g = g.index.to_numpy()
        cov_idx = idx_g[has_isdb_pol[idx_g]]
        nc = len(cov_idx)
        isdb_covered_count[idx_g] = nc
        if nc >= 2:
            hv = isdb_hybrid[cov_idx]
            mu = float(hv.mean())
            sd = max(float(hv.std()), 0.05)
            isdb_hybrid_centered[cov_idx] = hv - mu
            isdb_hybrid_z[cov_idx] = (hv - mu) / sd

            mv = isdb_maxe[cov_idx]
            isdb_maxe_centered[cov_idx] = mv - float(mv.mean())

            sv = isdb_slope[cov_idx]
            isdb_slope_centered[cov_idx] = sv - float(sv.mean())

            # Mandatory negative control: shuffle isdb_hybrid strictly within C_m
            shuf = rng.permutation(hv)
            isdb_hybrid_shuffled_centered[cov_idx] = shuf - float(shuf.mean())

    out_df = pd.DataFrame(
        {
            "dataset": base["dataset"],
            "molecule_id": base["molecule_id"],
            "key": base["key"],
            "orig_row": base["orig_row"],
            "has_isdb_pol": has_isdb_pol,
            "isdb_covered_count": isdb_covered_count,
            "isdb_hybrid": isdb_hybrid.astype(np.float32),
            "isdb_cos": isdb_cos.astype(np.float32),
            "isdb_ent": isdb_ent.astype(np.float32),
            "isdb_maxe": isdb_maxe.astype(np.float32),
            "isdb_slope": isdb_slope.astype(np.float32),
            "isdb_hybrid_centered": isdb_hybrid_centered.astype(np.float32),
            "isdb_hybrid_z": isdb_hybrid_z.astype(np.float32),
            "isdb_maxe_centered": isdb_maxe_centered.astype(np.float32),
            "isdb_slope_centered": isdb_slope_centered.astype(np.float32),
            "isdb_hybrid_shuffled_centered": isdb_hybrid_shuffled_centered.astype(np.float32),
        }
    )
    args.out_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), args.out_parquet, compression="zstd")

    # Standalone correlation & covered-only MRR diagnostics
    mol_meta = mols.set_index(["dataset", "molecule_id"])
    row_dev04 = np.array(
        [bool(mol_meta.loc[(d, m), "is_dev04"]) if (d, m) in mol_meta.index else False for d, m in zip(ds_arr, mid_arr)]
    )
    row_cls = np.array(
        [str(mol_meta.loc[(d, m), "element_class"]) if (d, m) in mol_meta.index else "unknown" for d, m in zip(ds_arr, mid_arr)]
    )
    g2_arr = g2["g2_hybrid"].to_numpy(np.float64)
    is_ans = base["is_answer"].to_numpy(bool)

    def _diag(mask_slice: np.ndarray) -> dict[str, Any]:
        m_cov = mask_slice & has_isdb_pol & np.isfinite(g2_arr)
        rho_raw = float(spearmanr(isdb_hybrid[m_cov], g2_arr[m_cov]).statistic) if m_cov.sum() >= 10 else None
        # Within-covered MRR on molecules with >=2 covered candidates AND answer covered
        m_ge2 = mask_slice & (isdb_covered_count >= 2) & has_isdb_pol
        df_m = pd.DataFrame(
            {
                "ds": ds_arr[m_ge2],
                "mid": mid_arr[m_ge2],
                "ans": is_ans[m_ge2],
                "isdb": isdb_hybrid[m_ge2],
                "g2": g2_arr[m_ge2],
                "shuf": isdb_hybrid_shuffled_centered[m_ge2],
            }
        )
        mrr_isdb, mrr_g2, mrr_shuf = [], [], []
        for _, g in df_m.groupby(["ds", "mid"], sort=False):
            if not g["ans"].any():
                continue
            for arr, acc in [(g["isdb"].to_numpy(), mrr_isdb), (g["g2"].to_numpy(), mrr_g2), (g["shuf"].to_numpy(), mrr_shuf)]:
                order = np.argsort(-arr, kind="mergesort")
                ans_pos = int(np.flatnonzero(g["ans"].to_numpy()[order])[0]) + 1
                acc.append(1.0 / ans_pos)
        return {
            "n_covered_rows": int(m_cov.sum()),
            "spearman_isdb_vs_g2_hybrid": round(rho_raw, 4) if rho_raw is not None and np.isfinite(rho_raw) else None,
            "n_mols_ge2_covered_with_ans": len(mrr_isdb),
            "standalone_mrr_isdb_within_covered": round(float(np.mean(mrr_isdb)), 4) if mrr_isdb else None,
            "standalone_mrr_g2_within_covered": round(float(np.mean(mrr_g2)), 4) if mrr_g2 else None,
            "standalone_mrr_shuffled_within_covered": round(float(np.mean(mrr_shuf)), 4) if mrr_shuf else None,
        }

    is_np = np.isin(ds_arr, ["enveda_natural_products", "public_natural_products"])
    stats = {
        "schema_version": "w10e_isdb_known_order_scores/v1",
        "elapsed_s": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "n_rows": n_rows,
        "n_shortlist_rows": int(short_mask.sum()),
        "n_covered_pol_rows": int(has_isdb_pol.sum()),
        "mean_centered_covered": float(isdb_hybrid_centered[has_isdb_pol].mean()) if has_isdb_pol.any() else 0.0,
        "mean_centered_uncovered": float(isdb_hybrid_centered[~has_isdb_pol].mean()),
        "diagnostics": {
            "dev04_all": _diag(row_dev04),
            "dev04_np_0_4": _diag(row_dev04 & is_np),
            "dev04_np_cho": _diag(row_dev04 & is_np & (row_cls == "CHO")),
            "dev04_np_chno": _diag(row_dev04 & is_np & (row_cls == "CHNO")),
            "dev04_enveda_0_4": _diag(row_dev04 & (ds_arr == "enveda_natural_products")),
        },
    }
    args.out_stats.parent.mkdir(parents=True, exist_ok=True)
    args.out_stats.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"[ISDB] Done in {stats['elapsed_s']}s | covered_pol_rows={stats['n_covered_pol_rows']:,}")
    print(json.dumps(stats["diagnostics"], indent=2))


if __name__ == "__main__":
    main()
