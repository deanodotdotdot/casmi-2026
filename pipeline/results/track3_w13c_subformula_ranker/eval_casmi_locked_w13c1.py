"""Single locked external CASMI check for W13-C1 v2 (`Subformula-Ranker + 5286-bit FP`).

Enforces `judge.enforce_casmi_guard(..., casmi_locked=True, reviewer_pass_record=...)` BEFORE
reading any CASMI file. Runs real production `SubformulaRankerScorer` + `apply_variance_locked_blend`
(`w = 0.015`, `h1_frac = 0.25`, exact `0%` prior shrinkage) on `CASMI 2022 transfer` (468) and
`CASMI 2017` (164) across `noref`, `twins`, `nolib`, then invokes official `judge.py dirs --casmi-locked`.
Zero fitting or tuning on CASMI; 0.0 CU CPU-only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import judge
from pipeline.isomer_rank.stage import read_spectra
from pipeline.paths import INPUTS, OUT
from pipeline.subformula_ranker.scorer import (
    SubformulaRankerScorer,
    apply_variance_locked_blend,
)

CASMI_DATASETS: tuple[str, ...] = ("casmi2022_transfer", "casmi2017")
STAGE_BASE = INPUTS / "casmi_reach_v2_cache" / "stage_base"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _rerank_df(df: pd.DataFrame, *, use_promoted: bool) -> pd.DataFrame:
    """Re-rank candidates per molecule respecting promoted (noref/twins) or pure score (nolib)."""
    out = df.copy()
    if not use_promoted:
        out["promoted"] = False
    prom = out["promoted"].to_numpy(dtype=bool)
    lib_cos = np.nan_to_num(out["library_cosine"].to_numpy(dtype=np.float64), nan=-1e9)
    sc = np.nan_to_num(out["score"].to_numpy(dtype=np.float64), nan=-1e9)
    frank = out["formula_rank"].to_numpy(dtype=np.int64)

    # Sort within each molecule_id: promoted desc, (library_cosine desc if promoted else 0), score desc, formula_rank asc
    out["_sort_prom"] = np.where(prom, 0, 1)
    out["_sort_lib"] = np.where(prom, -lib_cos, 0.0)
    out["_sort_sc"] = -sc
    out["_sort_fr"] = frank
    out = out.sort_values(
        ["molecule_id", "_sort_prom", "_sort_lib", "_sort_sc", "_sort_fr"],
        kind="mergesort",
    ).reset_index(drop=True)
    out["rank"] = out.groupby("molecule_id", sort=False).cumcount().astype(np.int32) + 1
    return out.drop(columns=["_sort_prom", "_sort_lib", "_sort_sc", "_sort_fr"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Single locked external CASMI check for W13-C1 v2")
    ap.add_argument("--ckpt", type=Path, default=OUT / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt")
    ap.add_argument("--weight", type=float, default=0.015)
    ap.add_argument("--h1-frac", type=float, default=0.25)
    ap.add_argument("--reviewer-pass-record", type=Path, required=True)
    ap.add_argument("--casmi-locked", action="store_true")
    ap.add_argument("--work-dir", type=Path, default=OUT / "w13c1_subformula_v2" / "casmi_locked_dirs")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    # Enforce strict CASMI guard BEFORE touching any CASMI file
    judge.enforce_casmi_guard(
        CASMI_DATASETS,
        casmi_locked=bool(args.casmi_locked),
        reviewer_pass_record=args.reviewer_pass_record,
    )

    t0 = time.time()
    _log(f"Loading W13-C1 scorer from {args.ckpt} (weight={args.weight}, h1_frac={args.h1_frac})")
    scorer = SubformulaRankerScorer(args.ckpt, device="cpu", use_amp=False)

    work = args.work_dir
    for sub in ("base_noref", "base_twins", "base_nolib", "var_noref", "var_twins", "var_nolib"):
        (work / sub).mkdir(parents=True, exist_ok=True)

    stats_by_ds: dict[str, Any] = {}
    for ds in CASMI_DATASETS:
        t_ds = time.time()
        noref_dir = STAGE_BASE / ds / "noref"
        twins_dir = STAGE_BASE / ds / "twins"
        rec = json.loads((noref_dir / "record.json").read_text(encoding="utf-8"))
        spectra_path = Path(rec["input"]["spectra"])

        df_noref = pd.read_parquet(noref_dir / "ranked.parquet")
        df_twins = pd.read_parquet(twins_dir / "ranked.parquet")
        mols = sorted(df_noref["molecule_id"].astype(str).unique().tolist())
        mid_to_idx = {m: i for i, m in enumerate(mols)}
        n_mol = len(mols)

        # Read spectra once for this CASMI dataset
        sfr_spec = read_spectra(spectra_path, mols, ranker_columns=True)
        mol_spectra: dict[int, list[dict[str, Any]]] = {i: [] for i in range(n_mol)}
        s_off = sfr_spec["off"]
        energies = sfr_spec.get("energies")
        for si in range(len(sfr_spec["mol"])):
            mi = int(sfr_spec["mol"][si])
            a0, a1 = int(s_off[si]), int(s_off[si + 1])
            mol_spectra[mi].append({
                "mzs": sfr_spec["mz"][a0:a1],
                "intensities": sfr_spec["it"][a0:a1],
                "precursor_mz": float(sfr_spec["precursor_mz"][si]),
                "adduct": str(sfr_spec["adduct"][si]),
                "collision_energy_ev": energies[si] if energies is not None else None,
            })

        # Score shortlisted candidates once (noref & twins share identical candidate set & base scores)
        mol_short = df_noref["molecule_id"].astype(str).map(mid_to_idx).to_numpy(dtype=np.int64)
        smiles_short = df_noref["smiles"].astype(str).tolist()
        raw = scorer.score_shortlist(
            mol_short=mol_short,
            smiles_short=smiles_short,
            mol_spectra=mol_spectra,
            n_mol=n_mol,
        )

        # Build lookup (molecule_id, key) -> (z_h2, z_h1_bce) for safe alignment to twins too
        z_map = {
            (str(m), str(k)): (float(zh2), float(zh1))
            for m, k, zh2, zh1 in zip(
                df_noref["molecule_id"].astype(str),
                df_noref["key"].astype(str),
                raw["z_h2"],
                raw["z_h1_bce"],
            )
        }

        mode_stats: dict[str, Any] = {}
        for mode_name, df_mode, use_prom in (
            ("noref", df_noref, True),
            ("twins", df_twins, True),
            ("nolib", df_noref, False),
        ):
            # Baseline dir (w = 0.000)
            b_dir = work / f"base_{mode_name}" / ds
            b_dir.mkdir(parents=True, exist_ok=True)
            df_b = _rerank_df(df_mode, use_promoted=use_prom)
            pq.write_table(pa.Table.from_pandas(df_b, preserve_index=False), b_dir / "ranked.parquet")
            shutil.copyfile(noref_dir / "molecules.parquet", b_dir / "molecules.parquet")

            # Variant dir (w = 0.015, exact 0% prior shrinkage on sp_base = score - prior - formula)
            v_dir = work / f"var_{mode_name}" / ds
            v_dir.mkdir(parents=True, exist_ok=True)
            df_v = df_mode.copy()
            m_idx = df_v["molecule_id"].astype(str).map(mid_to_idx).to_numpy(dtype=np.int64)
            zh2_arr = np.zeros(len(df_v), dtype=np.float64)
            zh1_arr = np.zeros(len(df_v), dtype=np.float64)
            for i, (m, k) in enumerate(zip(df_v["molecule_id"].astype(str), df_v["key"].astype(str))):
                pair = z_map.get((m, k))
                if pair is not None:
                    zh2_arr[i], zh1_arr[i] = pair

            prior = np.nan_to_num(df_v["prior"].to_numpy(dtype=np.float64), nan=0.0)
            formula = np.nan_to_num(df_v["formula"].to_numpy(dtype=np.float64), nan=0.0)
            score_base = np.nan_to_num(df_v["score"].to_numpy(dtype=np.float64), nan=0.0)
            sp_base = score_base - prior - formula
            sp_new, b_st = apply_variance_locked_blend(
                sp_base, zh2_arr, zh1_arr, m_idx, n_mol, weight=args.weight, h1_frac=args.h1_frac
            )
            df_v["score"] = score_base + (sp_new - sp_base)
            df_v = _rerank_df(df_v, use_promoted=use_prom)
            pq.write_table(pa.Table.from_pandas(df_v, preserve_index=False), v_dir / "ranked.parquet")
            shutil.copyfile(noref_dir / "molecules.parquet", v_dir / "molecules.parquet")
            mode_stats[mode_name] = b_st

        stats_by_ds[ds] = {
            "n_molecules": n_mol,
            "n_candidates": len(df_noref),
            "n_scored": int(np.isfinite(raw["h2"]).sum()),
            "seconds": round(time.time() - t_ds, 2),
            "blend_stats": mode_stats,
        }
        _log(
            f"  {ds}: {n_mol} mols, {len(df_noref):,} cands ({stats_by_ds[ds]['n_scored']:,} scored) "
            f"in {stats_by_ds[ds]['seconds']} s (stdR={mode_stats['noref']['mean_std_ratio']:.8f})"
        )

    # Invoke official judge.py dirs --casmi-locked
    cmd = [
        sys.executable,
        str(ROOT / "pipeline/evaluation/judge.py"),
        "dirs",
        "--casmi-locked",
        "--reviewer-pass-record", str(args.reviewer_pass_record),
        "--datasets", ",".join(CASMI_DATASETS),
        "--base-noref-dir", str(work / "base_noref"),
        "--base-twins-dir", str(work / "base_twins"),
        "--base-nolib-dir", str(work / "base_nolib"),
        "--noref-dir", str(work / "var_noref"),
        "--twins-dir", str(work / "var_twins"),
        "--nolib-dir", str(work / "var_nolib"),
        "--branch", "exp-w13c-subformula-ranker-fp",
        "--track", "track3",
        "--no-log",
        "--out-json", str(args.out_json),
    ]
    _log("Running official judge.py dirs --casmi-locked ...")
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise SystemExit(res.returncode)
    _log(f"Done in {round(time.time() - t0, 1)} s -> {args.out_json}")


if __name__ == "__main__":
    main()
