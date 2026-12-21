"""MA-0C Part A: standalone Stage-2 Reach pool diagnostics on dev04 (folds 0..4).

For each dev04 molecule and condition (Cond A, Cond B; `noref` pools), the novel rows offered to the
specialist (after parent-exclusion filtering) are ranked by one score at a time:

  * `w13c1_h2`, `w13c1_blend` (0.75 z_h2 + 0.25 z_h1 on the known shortlist's scale): the new MA-0C scores;
  * `glacier_v2`, `flare_v2`, `sp_neural`: existing Stage-2 channels;
  * `t15_w14_full`, `t15_ma0c`: nested out-of-fold T15 MultiCondSpecialist probabilities of the two arms.

Pool MRR is `1 / rank` of the first truth key in the pool, and `0` when the truth is absent from the pool
(truth-absent queries stay in every denominator). Top-3 hit rate is the share of molecules whose truth is
among the pool's first three rows. Strata come from the query spectra the W13-C1 scores used
(`queries/up_to_16_spectra.parquet`): `V>=2` vs `V==1` spectra, dual polarity, more than one adduct and
more than one collision energy. Ties are broken by row order (stable sort), the same for every score.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.isomer_rank import specialist_multicond as SM

SCORES: tuple[str, ...] = ("w13c1_h2", "w13c1_blend", "glacier_v2", "flare_v2", "sp_neural", "t15_w14_full", "t15_ma0c")
STRATA: tuple[str, ...] = ("all", "V>=2", "V==1", "dual_pol", "multi_add", "multi_ce")


def view_strata(datasets: Sequence[str], pairs: set[tuple[str, str]], spectra_path_fn: Callable[[str], Path]) -> dict[tuple[str, str], dict[str, bool]]:
    """Per-molecule view flags from the spectra file (reads are filtered to dev04 molecule ids)."""
    out: dict[tuple[str, str], dict[str, bool]] = {}
    for ds in datasets:
        mids = sorted(m for d, m in pairs if d == ds)
        if not mids:
            continue
        df = pq.read_table(
            spectra_path_fn(ds), columns=["molecule_id", "adduct", "ionization_mode", "collision_energy_ev"],
            filters=[("molecule_id", "in", mids)],
        ).to_pandas()
        for mid, g in df.groupby(df["molecule_id"].astype(str)):
            ce = pd.to_numeric(g["collision_energy_ev"], errors="coerce").dropna().round(3)
            add = g["adduct"].astype(str)
            add = add[~add.str.lower().isin({"nan", "none", ""})]
            out[(ds, mid)] = {
                "V>=2": len(g) >= 2,
                "V==1": len(g) == 1,
                "dual_pol": g["ionization_mode"].astype(str).str.lower().nunique() >= 2,
                "multi_add": add.nunique() >= 2,
                "multi_ce": ce.nunique() >= 2,
            }
    return out


def _row_scores(rec: Mapping[str, Any], arm_rows: str = "ma0c") -> dict[str, np.ndarray]:
    rows = rec["novels"][arm_rows]
    n = len(rows)
    xv4 = rec["Xn"]["ma0c"]
    j_blend = SM.FEATURES_BY_SCHEMA[SM.FEATURE_SCHEMA_V4_W13C1_ROW].index("novel_w13c1_blend")
    j_has = SM.FEATURES_BY_SCHEMA[SM.FEATURE_SCHEMA_V4_W13C1_ROW].index("has_novel_w13c1")
    has = xv4[:, j_has] > 0.5 if n else np.zeros(0, dtype=bool)

    def _col(k: str) -> np.ndarray:
        return np.array([float(r.get(k, np.nan)) for r in rows], dtype=np.float64)

    h2 = _col(SM.NOVEL_W13C1_ROW_KEYS[0])
    return {
        "w13c1_h2": h2,
        "w13c1_blend": np.where(has, xv4[:, j_blend], np.nan) if n else np.zeros(0),
        "glacier_v2": _col("glacier_v2"),
        "flare_v2": _col("flare_v2"),
        "sp_neural": _col("sp_neural"),
        "t15_w14_full": np.asarray(rec["p_out"]["w14_full"], dtype=np.float64),
        "t15_ma0c": np.asarray(rec["p_out"]["ma0c"], dtype=np.float64),
    }


def pool_rr(scores: np.ndarray, is_truth: np.ndarray) -> float:
    """Reciprocal rank of the first truth row when rows are sorted by `scores` (NaN last); 0 if absent."""
    if len(scores) == 0 or not bool(is_truth.any()):
        return 0.0
    s = np.where(np.isfinite(scores), scores, -np.inf)
    order = np.argsort(-s, kind="mergesort")
    first = int(np.flatnonzero(is_truth[order])[0])
    return 1.0 / (first + 1)


def run_pool_diagnostics(
    dev04_noref: Mapping[str, Sequence[Mapping[str, Any]]],
    strata_flags: Mapping[tuple[str, str], Mapping[str, bool]],
    *,
    n_boot: int = 2000,
    seed: int = 20261208,
) -> dict[str, Any]:
    """Pool MRR / top-3 hit rate per score, condition, dataset group and view stratum."""
    per: list[dict[str, Any]] = []
    for ds, entries in dev04_noref.items():
        for e in entries:
            for cond, rec in e["cond"].items():
                rows = rec["novels"]["ma0c"]
                t = e["tkeys"]
                is_truth = np.array([str(r["key"]) in t for r in rows], dtype=bool)
                sc = _row_scores(rec)
                row = {"dataset": ds, "molecule_id": e["mid"], "cond": cond, "truth_in_pool": bool(is_truth.any()),
                       "pool_size": len(rows), **{f"flag_{k}": bool(v) for k, v in strata_flags.get((ds, e["mid"]), {}).items()}}
                for k in SCORES:
                    rr = pool_rr(sc[k], is_truth)
                    row[f"rr_{k}"] = rr
                    row[f"top3_{k}"] = rr >= 1.0 / 3.0
                per.append(row)
    df = pd.DataFrame(per)
    groups: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
        "enveda_0_4": lambda d: d["dataset"] == "enveda_natural_products",
        "timsbench": lambda d: d["dataset"] == "timsbench_plant_standards",
        "enveda_0_4+timsbench": lambda d: d["dataset"].isin(["enveda_natural_products", "timsbench_plant_standards"]),
        "public_np_0_4": lambda d: d["dataset"] == "public_natural_products",
        "gnps_timstof_stress_0_4": lambda d: d["dataset"] == "gnps_timstof_stress",
        "dev04_all": lambda d: pd.Series(True, index=d.index),
    }
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {"scores": list(SCORES), "strata": list(STRATA), "by": {}}
    for cond in ("A", "B"):
        dc = df[df["cond"] == cond]
        for gname, gfn in groups.items():
            dg = dc[gfn(dc)]
            for st in STRATA:
                ds_ = dg if st == "all" else dg[dg.get(f"flag_{st}", pd.Series(False, index=dg.index)).fillna(False).astype(bool)]
                if ds_.empty:
                    continue
                cell: dict[str, Any] = {"n": int(len(ds_)), "truth_in_pool": int(ds_["truth_in_pool"].sum())}
                for k in SCORES:
                    cell[k] = {"pool_mrr": float(ds_[f"rr_{k}"].mean()), "top3_hit": float(ds_[f"top3_{k}"].mean())}
                # paired W13-C1 h2 minus each existing channel (pool MRR), with a 95% bootstrap interval
                rr_w = ds_["rr_w13c1_h2"].to_numpy()
                for k in ("glacier_v2", "flare_v2", "t15_w14_full"):
                    d = rr_w - ds_[f"rr_{k}"].to_numpy()
                    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
                    lo, hi = np.quantile(d[idx].mean(axis=1), [0.025, 0.975])
                    cell[f"w13c1_h2_minus_{k}"] = {"delta": float(d.mean()), "ci95": [float(lo), float(hi)]}
                out["by"][f"cond_{cond}|{gname}|{st}"] = cell
    return {"summary": out, "per_molecule": df}
