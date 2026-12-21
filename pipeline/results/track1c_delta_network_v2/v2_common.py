"""Shared helpers for the Track 1C v2 record scripts (`batch_delta_net` v2, Deep Research Idea #26).

Folds 0 to 4 of the dev04 cube only. The cube is read from the main checkout's `build/dev04_cube` (read-only).
No CASMI file is read. Labels (`is_answer`) are captured only so that the scripts can COUNT; they are never passed to
`batch_delta_net`'s method.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import score as S
from pipeline.paths import INPUTS

OUT_DIR = Path(__file__).resolve().parent
CUBE_DIR = INPUTS / "dev04_cube"
PRESET = "wave_d_s4_t1a"
NP_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
DEV_DATASETS = (*NP_DATASETS, "gnps_timstof_stress")
MODES = ("noref", "twins", "nolib")


def capture_contexts(modes=MODES) -> dict[tuple[str, str], dict[str, Any]]:
    """The exact `judge.py cube` hook context per (dataset, mode) for the `wave_d_s4_t1a` preset (no hook applied)."""
    spec = J.preset_arrangement(PRESET, cube_dir=CUBE_DIR)
    _, molecules, base, chans = DC.load_cube(CUBE_DIR, channels=J.needed_channels_for_spec(spec))
    captured: dict[tuple[str, str], dict[str, Any]] = {}

    def _cap(ds: str, ctx: dict[str, Any]):
        if "casmi" in ds.lower():
            raise PermissionError(f"CASMI dataset {ds!r} refused")
        sub = ctx["candidates"]
        captured[(ds, ctx["mode"])] = {
            "mols": [str(m) for m in ctx["mols"]],
            "mol_arr": ctx["mol_arr"].copy(),
            "tot": ctx["tot"].copy(),
            "lib_sim": None if ctx["lib_sim"] is None else ctx["lib_sim"].copy(),
            "lib_cut": ctx["lib_cut"].copy() if isinstance(ctx["lib_cut"], np.ndarray) else ctx["lib_cut"],
            "frank": sub["formula_rank"].to_numpy(np.int32),
            "keys": sub["key"].astype(str).to_numpy(),
            "smiles": sub["smiles"].astype(str).to_numpy(),
            "formula_key": sub["formula_key"].to_numpy(),
            "candidates": sub,
            # Labels and folds: read by the record scripts ONLY to count; never passed to the method.
            "is_ans": sub["is_answer"].to_numpy(bool),
            "folds": ctx["molecules"]["fold"].astype(str).to_numpy(),
            "is_dev04": ctx["molecules"]["fold"].astype(str).to_numpy() != "external_check",
            "pubchem_only": ctx["molecules"]["pubchem_only"].fillna(False).to_numpy(bool),
            "molecules": ctx["molecules"],
            "spec": spec,
        }
        return ctx["tot"], ctx["lib_sim"], ctx["lib_cut"]

    J.score_arrangement_on_cube(molecules, base, chans, spec, tier="dev04", modes=tuple(modes), hook=_cap, cube_dir=CUBE_DIR)
    return captured


def places(ctx: dict[str, Any], tot: np.ndarray, lib_sim="ctx") -> np.ndarray:
    """Place (1..25) of the answer per molecule under the stack's order, or 0 when not in the first 25 (label read: count only)."""
    lib = ctx["lib_sim"] if isinstance(lib_sim, str) else lib_sim
    n_mol = len(ctx["mols"])
    perm, _ = S.order(ctx["mol_arr"], np.nan_to_num(tot, nan=-1e9), ctx["frank"], lib, ctx["lib_cut"])
    pm = ctx["mol_arr"][perm]
    starts = np.searchsorted(pm, np.arange(n_mol))
    ends = np.r_[starts[1:], len(perm)]
    pl = np.zeros(n_mol, dtype=np.int64)
    is_ans = ctx["is_ans"]
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        for k, r in enumerate(perm[a : min(b, a + J.CUT)]):
            if is_ans[r]:
                pl[mi] = k + 1
                break
    return pl


def rr_from_places(pl: np.ndarray) -> np.ndarray:
    return np.where(pl > 0, 1.0 / np.maximum(pl, 1), 0.0)


def batch_ids(ds: str, mols: list[str]) -> list[str]:
    """v1's batches exactly (`batch_delta_net._dev_batch_ids`, GNPS batches of at most 400, seed 0)."""
    return BDN._dev_batch_ids(ds, mols, gnps_batch_size=400, seed=0)


def batches(b_ids: list[str]) -> dict[str, list[int]]:
    by_b: dict[str, list[int]] = defaultdict(list)
    for i, b in enumerate(b_ids):
        by_b[b].append(i)
    return dict(by_b)


def spectra_for(ds: str, mols: list[str]) -> list[list[tuple]]:
    sp_map = BDN._load_dev_spectra(ds)
    return [sp_map.get(m, []) for m in mols]


def pairs_for(spectra: list[list[tuple]], by_b: dict[str, list[int]], *, window_da: float, sim_mode: str = "modcos",
              min_matched: int = BDN.DEFAULT_MIN_MATCHED) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for bl, idxs in by_b.items():
        if len(idxs) >= 2:
            out[bl] = BDN.compute_batch_pairs([spectra[i] for i in idxs], sim_mode=sim_mode, min_matched=min_matched,
                                              window_da=window_da)
    return out


def run_cfg(ctx: dict[str, Any], spectra, b_ids, cfg: BDN.DeltaNetConfig, pairs=None, wide_pairs=None,
            anchor_lib_sim="ctx") -> tuple[np.ndarray, dict[str, Any]]:
    """Apply `apply_batch_delta_network` exactly as the cube hook does, with optional precomputed pairs."""
    kw: dict[str, Any] = {}
    if wide_pairs is not None:
        kw["precomputed_wide_pairs"] = wide_pairs
    if not isinstance(anchor_lib_sim, str):
        kw["anchor_lib_sim"] = anchor_lib_sim
    return BDN.apply_batch_delta_network(
        mol_arr=ctx["mol_arr"], n_mol=len(ctx["mols"]), mol_ids=ctx["mols"], tot=ctx["tot"], frank=ctx["frank"],
        keys=ctx["keys"], smiles=ctx["smiles"], formula_key=ctx["formula_key"], spectra=spectra,
        lib_sim=ctx["lib_sim"], lib_cut=ctx["lib_cut"], batch_ids=b_ids, config=cfg,
        precomputed_batch_pairs=pairs, **kw,
    )


def paired_ci(diff: np.ndarray, n_boot: int = 10000, seed: int = J.BOOT_SEED) -> tuple[float, float]:
    """95% paired bootstrap interval of the mean difference (same seed as the judge)."""
    if len(diff) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def slice_masks(ctx_by_ds: dict[str, dict[str, Any]]) -> dict[str, dict[str, np.ndarray]]:
    """Per dataset, the judge's slices restricted to that dataset's molecules (same definitions as `judge.build_slice_masks`)."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for ds, ctx in ctx_by_ds.items():
        mol_df = ctx["molecules"].copy()
        mol_df["dataset"] = ds
        masks = J.build_slice_masks(mol_df, tier="dev04")
        out[ds] = masks
    return out
