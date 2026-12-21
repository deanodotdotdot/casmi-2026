"""MA-0A shared evaluation helpers: strict fold 0..4 dev04 cube scoring and paired bootstraps.

`load_cube_dev04()` pushes the `fold in 0..4` predicate into every cube read (molecules, base candidates and every
channel), so no `external_check` row is materialized, then checks that channel rows align with base rows.
`score_variant()` runs `judge.score_arrangement_on_cube` with the MA-0A hook (`cube_hook.apply_ma0a`) under the given
environment overrides and returns per-molecule reciprocal ranks (MRR@25 terms) for `noref`, `twins`, `nolib`.
`paired()` gives an exact unrounded paired difference with a 10,000-resample molecule bootstrap 95% interval.

Track 1C batch networking forms batches from the molecules it is given, so this fold 0..4 path (3,370 molecules) gives
slightly different absolute values from the Wave 14 receipts, which scored the whole cube file (3,402 molecules). The
official receipts of MA-0A run through `judge_dev_only.py` with the same fold 0..4 reads and match this path.
"""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Iterator, Mapping

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge  # noqa: E402

DEV_FOLDS = ["0", "1", "2", "3", "4"]
MODES = ("noref", "twins", "nolib")
REPORT_SLICES = (
    "enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4", "np_0_4", "np_cho", "np_annotated",
    "dev_pubchem_only", "dev_annotated", "dev_0_4", "np_na_k",
)
LOCKS = {"casmi_files_read": 0, "sealed_1_3_read": False, "external_check_read": False}


def load_cube_dev04() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame], Path]:
    cdir = DC.resolve_cube_dir(None)
    manifest = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
    DC.assert_no_casmi(manifest.get("datasets", ()))
    mols = pq.read_table(cdir / "molecules.parquet", filters=[("fold", "in", DEV_FOLDS)]).to_pandas()
    assert set(mols["fold"].astype(str)) <= set(DEV_FOLDS) and bool(mols["is_dev04"].all())
    DC.assert_no_casmi(mols["dataset"].unique().tolist())
    mids = sorted(set(mols["molecule_id"].astype(str)))
    filt = [("molecule_id", "in", mids)]
    base = pq.read_table(cdir / "base_candidates.parquet", filters=filt).to_pandas()
    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cdir)
    chans: dict[str, pd.DataFrame] = {}
    for cname in sorted(judge.needed_channels_for_spec(spec)):
        cp = cdir / manifest["channels"][cname]["path"]
        cdf = pq.read_table(cp, filters=filt).to_pandas()
        for col in ("dataset", "molecule_id", "key", "orig_row"):
            if col in cdf.columns and not np.array_equal(cdf[col].to_numpy(), base[col].to_numpy()):
                raise RuntimeError(f"channel {cname} column {col} misaligned with base after the fold filter")
        chans[cname] = cdf
    return mols.reset_index(drop=True), base.reset_index(drop=True), chans, cdir


@contextlib.contextmanager
def env(overrides: Mapping[str, str | None]) -> Iterator[None]:
    old = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def score_variant(cube: tuple, overrides: Mapping[str, str | None], modes=MODES) -> pd.DataFrame:
    from pipeline.results.w15_ma0a_killtest.cube_hook import apply_ma0a

    mols, base, chans, cdir = cube
    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cdir)
    with env(overrides):
        pm = judge.score_arrangement_on_cube(mols, base, chans, spec, tier="dev04", modes=modes, hook=apply_ma0a, cube_dir=cdir)
    pm = pm.set_index(pm["molecule_id"].astype(str)).reindex(mols["molecule_id"].astype(str))
    return pm


def slice_masks(mols: pd.DataFrame) -> dict[str, np.ndarray]:
    return judge.build_slice_masks(mols, tier="dev04")


def paired(base: np.ndarray, var: np.ndarray, *, n_boot: int = 10_000, seed: int = 20261206) -> dict[str, Any]:
    b = np.nan_to_num(np.asarray(base, np.float64), nan=0.0)
    v = np.nan_to_num(np.asarray(var, np.float64), nan=0.0)
    d = v - b
    n = len(d)
    if n == 0:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for i in range(0, n_boot, 1000):
        idx = rng.integers(0, n, size=(min(1000, n_boot - i), n))
        boot[i : i + idx.shape[0]] = d[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "n": int(n), "base": float(b.mean()), "variant": float(v.mean()), "diff": float(d.mean()),
        "ci95": [float(lo), float(hi)], "better": int((d > 0).sum()), "worse": int((d < 0).sum()),
        "tied": int((d == 0).sum()), "min_diff": float(d.min()), "max_diff": float(d.max()),
    }


def compare_cube(mols: pd.DataFrame, base_pm: pd.DataFrame, var_pm: pd.DataFrame, *, modes=MODES,
                 slices=REPORT_SLICES, n_boot: int = 10_000, per_mol_slices=("enveda_0_4", "timsbench")) -> dict[str, Any]:
    masks = slice_masks(mols)
    out: dict[str, Any] = {}
    mids = mols["molecule_id"].astype(str).to_numpy()
    for mode in modes:
        rb = base_pm[f"rr_{mode}"].to_numpy(np.float64)
        rv = var_pm[f"rr_{mode}"].to_numpy(np.float64)
        rep: dict[str, Any] = {}
        for s in slices:
            m = masks[s]
            rep[s] = paired(rb[m], rv[m], n_boot=n_boot)
            if s in per_mol_slices:
                d = np.nan_to_num(rv[m], nan=0.0) - np.nan_to_num(rb[m], nan=0.0)
                rep[s]["nonzero_per_molecule"] = {str(mid): float(x) for mid, x in zip(mids[m], d) if x != 0.0}
        out[mode] = rep
    return out
