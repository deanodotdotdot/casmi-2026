"""Deterministic paired per-molecule comparison of W13-C1 v3 (ep 10 & ep 18) vs shipped W13-C1 v2+T07.

Reads saved score parquets (0 GPU, 0 CASMI reads, 0 sealed_1_3 reads, 0 external_check rows)
and computes paired per-molecule MRR@25 differences with 10,000-resample bootstrap 95% CIs
on `enveda_0_4` (`n=168`) and `timsbench` (`n=17`), writing `enveda_v2_vs_v3_comparison.json`.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation.dev04_cube import DEFAULT_SHARED_CUBE, assert_no_casmi  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent
OUT_JSON = RESULTS_DIR / "enveda_v2_vs_v3_comparison.json"
V2_SCORES_PQ = INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet"
V3_EP10_PQ = OUT / "w14_t32_w13c1_v3" / "enveda_ep10_last_scores.parquet"
V3_EP18_PQ = OUT / "w14_t32_w13c1_v3" / "enveda_ep18_last_scores.parquet"


def _zscore_series(s: pd.Series) -> pd.Series:
    v = s.to_numpy(dtype=np.float64)
    o = np.zeros_like(v)
    fin = np.isfinite(v)
    if fin.sum() >= 2:
        sd = float(np.std(v[fin]))
        if sd > 1e-12:
            o[fin] = (v[fin] - float(np.mean(v[fin]))) / sd
    return pd.Series(o, index=s.index)


def _per_mol_rr25(
    mols_df: pd.DataFrame,
    cands_df: pd.DataFrame,
    scores_df: pd.DataFrame,
    *,
    h1_frac: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    merged = cands_df.merge(
        scores_df[["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"]],
        on=["dataset", "molecule_id", "key", "orig_row"],
        how="left",
    )
    rr_blend: dict[tuple[str, str], float] = {}
    rr_h2: dict[tuple[str, str], float] = {}
    for (ds, mid), grp in merged.groupby(["dataset", "molecule_id"], sort=False):
        h2 = grp["h2"].to_numpy(dtype=np.float64)
        h1 = grp["h1_bce"].to_numpy(dtype=np.float64)
        ans = grp["is_answer"].to_numpy(dtype=bool)
        if not ans.any():
            rr_blend[(str(ds), str(mid))] = 0.0
            rr_h2[(str(ds), str(mid))] = 0.0
            continue

        def _z(arr: np.ndarray) -> np.ndarray:
            o = np.zeros_like(arr)
            fin = np.isfinite(arr)
            if fin.sum() >= 2:
                sd = float(np.std(arr[fin]))
                if sd > 1e-12:
                    o[fin] = (arr[fin] - float(np.mean(arr[fin]))) / sd
            return o

        zh2 = _z(h2)
        zh1 = _z(h1)
        zb = (1.0 - h1_frac) * zh2 + h1_frac * zh1
        for sc_arr, tgt in ((zb, rr_blend), (zh2, rr_h2)):
            order = np.argsort(-sc_arr, kind="mergesort")[:25]
            hits = np.flatnonzero(ans[order])
            tgt[(str(ds), str(mid))] = (1.0 / float(hits[0] + 1)) if hits.size > 0 else 0.0

    keys = [(str(d), str(m)) for d, m in zip(mols_df["dataset"], mols_df["molecule_id"])]
    return (
        np.array([rr_blend.get(k, 0.0) for k in keys], dtype=np.float64),
        np.array([rr_h2.get(k, 0.0) for k in keys], dtype=np.float64),
    )


def _paired_bootstrap(
    base: np.ndarray,
    var: np.ndarray,
    *,
    n_resamples: int = 10000,
    seed: int = 20261206,
) -> dict[str, Any]:
    diff = var - base
    n = int(diff.shape[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "n": n,
        "base": round(float(base.mean()), 5),
        "variant": round(float(var.mean()), 5),
        "diff": round(float(diff.mean()), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "n_improved": int((diff > 1e-12).sum()),
        "n_harmed": int((diff < -1e-12).sum()),
        "n_tied": int((np.abs(diff) <= 1e-12).sum()),
    }


def main() -> int:
    mols = pq.read_table(DEFAULT_SHARED_CUBE / "molecules.parquet").to_pandas()
    assert_no_casmi(mols["dataset"].unique().tolist())
    mols = mols[
        (mols["fold"].astype(str).isin({"0", "1", "2", "3", "4"}))
        & (mols["dataset"].isin({"enveda_natural_products", "timsbench_plant_standards"}))
    ].reset_index(drop=True)

    cands = pq.read_table(
        DEFAULT_SHARED_CUBE / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "orig_row", "in_shortlist", "is_answer"],
    ).to_pandas()
    cands = cands[cands["in_shortlist"].astype(bool)].copy()
    allowed = set(zip(mols["dataset"].astype(str), mols["molecule_id"].astype(str)))
    cands = cands[
        [(str(d), str(m)) in allowed for d, m in zip(cands["dataset"], cands["molecule_id"])]
    ].reset_index(drop=True)

    v2 = pq.read_table(V2_SCORES_PQ).to_pandas()
    v3_ep10 = pq.read_table(V3_EP10_PQ).to_pandas()
    v3_ep18 = pq.read_table(V3_EP18_PQ).to_pandas()

    v2_b, v2_h2 = _per_mol_rr25(mols, cands, v2, h1_frac=0.25)
    v2_h1, _ = _per_mol_rr25(mols, cands, v2, h1_frac=1.0)
    v3_10_b, v3_10_h2 = _per_mol_rr25(mols, cands, v3_ep10, h1_frac=0.25)
    v3_18_b, v3_18_h2 = _per_mol_rr25(mols, cands, v3_ep18, h1_frac=0.25)
    v3_18_h1, _ = _per_mol_rr25(mols, cands, v3_ep18, h1_frac=1.0)

    # Calibrated ensemble v2 + v3_ep18
    m = v2[["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"]].merge(
        v3_ep18[["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"]],
        on=["dataset", "molecule_id", "key", "orig_row"],
        suffixes=("_2", "_3"),
    )
    zh2_2 = m.groupby(["dataset", "molecule_id"])["h2_2"].transform(_zscore_series)
    zh2_3 = m.groupby(["dataset", "molecule_id"])["h2_3"].transform(_zscore_series)
    zh1_2 = m.groupby(["dataset", "molecule_id"])["h1_bce_2"].transform(_zscore_series)
    zh1_3 = m.groupby(["dataset", "molecule_id"])["h1_bce_3"].transform(_zscore_series)

    ds_arr = mols["dataset"].astype(str).to_numpy()
    env_mask = ds_arr == "enveda_natural_products"
    tb_mask = ds_arr == "timsbench_plant_standards"

    ens_curve: dict[str, Any] = {}
    ens_85_15_b: np.ndarray | None = None
    for w3 in (0.0, 0.15, 0.25, 0.35, 0.50):
        ens = m[["dataset", "molecule_id", "key", "orig_row"]].copy()
        ens["h2"] = (1.0 - w3) * zh2_2 + w3 * zh2_3
        ens["h1_bce"] = (1.0 - w3) * zh1_2 + w3 * zh1_3
        eb, eh2 = _per_mol_rr25(mols, cands, ens, h1_frac=0.25)
        if abs(w3 - 0.15) < 1e-9:
            ens_85_15_b = eb
        ens_curve[f"w3_{w3:.2f}"] = {
            "enveda_0_4": {
                "n": int(env_mask.sum()),
                "mrr25_blend": round(float(eb[env_mask].mean()), 5),
                "mrr25_h2": round(float(eh2[env_mask].mean()), 5),
            },
            "timsbench": {
                "n": int(tb_mask.sum()),
                "mrr25_blend": round(float(eb[tb_mask].mean()), 5),
                "mrr25_h2": round(float(eh2[tb_mask].mean()), 5),
            },
        }

    assert ens_85_15_b is not None
    paired_diffs = {
        "v3_ep18_minus_v2_t07": {
            "enveda_0_4_blend": _paired_bootstrap(v2_b[env_mask], v3_18_b[env_mask], seed=101),
            "enveda_0_4_h2": _paired_bootstrap(v2_h2[env_mask], v3_18_h2[env_mask], seed=102),
            "enveda_0_4_h1": _paired_bootstrap(v2_h1[env_mask], v3_18_h1[env_mask], seed=103),
            "timsbench_blend": _paired_bootstrap(v2_b[tb_mask], v3_18_b[tb_mask], seed=104),
        },
        "ens_85_15_minus_v2_t07": {
            "enveda_0_4_blend": _paired_bootstrap(v2_b[env_mask], ens_85_15_b[env_mask], seed=201),
            "timsbench_blend": _paired_bootstrap(v2_b[tb_mask], ens_85_15_b[tb_mask], seed=202),
        },
    }

    report = {
        "schema_version": "w14_t32_enveda_comparison/v1",
        "bootstrap_resamples": 10000,
        "casmi_files_read": 0,
        "sealed_1_3_read": False,
        "external_check_rows": 0,
        "summary_mrr25": {
            "v2_t07": {
                "enveda_0_4": {"n": int(env_mask.sum()), "blend": round(float(v2_b[env_mask].mean()), 5), "h2": round(float(v2_h2[env_mask].mean()), 5), "h1": round(float(v2_h1[env_mask].mean()), 5)},
                "timsbench": {"n": int(tb_mask.sum()), "blend": round(float(v2_b[tb_mask].mean()), 5), "h2": round(float(v2_h2[tb_mask].mean()), 5), "h1": round(float(v2_h1[tb_mask].mean()), 5)},
            },
            "v3_ep10_last": {
                "enveda_0_4": {"n": int(env_mask.sum()), "blend": round(float(v3_10_b[env_mask].mean()), 5), "h2": round(float(v3_10_h2[env_mask].mean()), 5)},
                "timsbench": {"n": int(tb_mask.sum()), "blend": round(float(v3_10_b[tb_mask].mean()), 5), "h2": round(float(v3_10_h2[tb_mask].mean()), 5)},
            },
            "v3_ep18_last": {
                "enveda_0_4": {"n": int(env_mask.sum()), "blend": round(float(v3_18_b[env_mask].mean()), 5), "h2": round(float(v3_18_h2[env_mask].mean()), 5), "h1": round(float(v3_18_h1[env_mask].mean()), 5)},
                "timsbench": {"n": int(tb_mask.sum()), "blend": round(float(v3_18_b[tb_mask].mean()), 5), "h2": round(float(v3_18_h2[tb_mask].mean()), 5), "h1": round(float(v3_18_h1[tb_mask].mean()), 5)},
            },
        },
        "paired_diffs_95ci": paired_diffs,
        "v2_plus_v3_ep18_ensemble": ens_curve,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(paired_diffs, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
