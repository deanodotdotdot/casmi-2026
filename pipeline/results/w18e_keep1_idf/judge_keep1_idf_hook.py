#!/usr/bin/env python3
"""Official judge.py cube hook for `w18_0500_lse_fiora_k1idf` (exact post-BDN KEEP1 IDF-ModCos w=0.35 on 0.500 + FIORA v2).

Matches production `pipeline/isomer_rank/fusion.py` line 2158 + `pipeline/isomer_rank/idf_modcos_ana.py`:
  1. Runs `w18_0500_lse_fiora_v2` through T1A library + `batch_delta_net` (`BDN`) FIRST.
  2. Computes `sp_base = tot_post[short] - prior[short]` strictly AFTER BDN.
  3. Blends the precomputed `pool01_pots.npz` IDF potential via exact variance-locked `PS.blend` (`stdR == 1.0`).
  4. Applies `IMA.apply_keep1_projection` per molecule over shortlisted rows (`H_top1 == 0.0000`).
  5. Exact no-op on `mode == "nolib"`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from pipeline.isomer_rank import idf_modcos_ana as IMA
from pipeline.orth_anacross import prod_scorer as PS
from pipeline.results.w18b_c2a_fiora_ik14_v2 import judge_lse_fiora_hook as BASE_HOOK

IDF_POOL01_NPZ = Path("/home/dean/mass-spec-w18b-c2a-idf-modcos-ana/build/w18b_c2a_idf_modcos_ana/pool01_pots.npz")
IDF_SIG = "idf_armC_pool01_u16"

_POT_CACHE: dict[str, dict[tuple[str, str, str, int], float]] = {}


def _ensure_idf_pots() -> dict[str, dict[tuple[str, str, str, int], float]]:
    if _POT_CACHE:
        return _POT_CACHE
    sl_df = pd.read_parquet(BASE_HOOK.UP16_PACK_DIR / "up16_shortlist.parquet")
    z_idf = np.load(IDF_POOL01_NPZ, allow_pickle=False)
    for mode, tag in (("noref", "nr"), ("twins", "tw")):
        v = z_idf[f"{IDF_SIG}__{tag}_val"].astype(np.float64)
        cov = z_idf[f"{IDF_SIG}__{tag}_cov"].astype(bool)
        _POT_CACHE[mode] = {
            (str(d), str(m), str(k), int(r)): float(val)
            for d, m, k, r, val, c in zip(sl_df["dataset"], sl_df["molecule_id"], sl_df["key"], sl_df["orig_row"], v, cov)
            if c
        }
    z_idf.close()
    return _POT_CACHE


def apply_post_bdn_keep1_idf(
    ds: str,
    mode: str,
    tot_post: np.ndarray,
    prior: np.ndarray,
    mol_arr: np.ndarray,
    short: np.ndarray,
    mids_short: np.ndarray,
    keys_short: np.ndarray,
    orows_short: np.ndarray,
    frank: np.ndarray,
    weight: float = 0.35,
) -> np.ndarray:
    """Exact post-BDN variance-locked IDF blend + KEEP1 projection matching production `fusion.py`."""
    if mode == "nolib" or weight <= 0.0 or len(short) == 0:
        return tot_post.copy()
    pots_lut = _ensure_idf_pots()[mode]
    pot_s = np.zeros(len(short), dtype=np.float64)
    cov_s = np.zeros(len(short), dtype=bool)
    for j in range(len(short)):
        val = pots_lut.get((str(ds), str(mids_short[j]), str(keys_short[j]), int(orows_short[j])))
        if val is not None:
            pot_s[j] = val
            cov_s[j] = True
    if not cov_s.any():
        return tot_post.copy()

    mol_s = np.asarray(mol_arr, dtype=np.int64)[short]
    prior_s = np.nan_to_num(np.asarray(prior, dtype=np.float64)[short], nan=0.0)
    sp_base = np.nan_to_num(tot_post[short], nan=0.0) - prior_s
    sp_new, _ = PS.blend(sp_base, np.where(cov_s, pot_s, 0.0), mol_s, weight, mode="raw", covered=cov_s)
    tot_cand = tot_post.copy()
    tot_cand[short] = tot_post[short] + (sp_new - sp_base)

    tot_out = tot_post.copy()
    ord_s = np.argsort(mol_s, kind="stable")
    ms_ord = mol_s[ord_s]
    cuts = np.flatnonzero(np.r_[True, ms_ord[1:] != ms_ord[:-1], True]) if len(ms_ord) else np.zeros(1, np.int64)
    for a, b in zip(cuts[:-1], cuts[1:]):
        loc = ord_s[a:b]
        if len(loc) < 2 or not cov_s[loc].any():
            continue
        g_idx = short[loc]
        proj, _ = IMA.apply_keep1_projection(tot_post[g_idx], tot_cand[g_idx], frank[g_idx], row_order=g_idx)
        tot_out[g_idx] = proj
    return tot_out


def apply_lse_fiora_k1idf_w035(ds: str, ctx: dict[str, Any]):
    """Exact post-BDN KEEP1 IDF-ModCos w=0.35 on top of `w18_0500_lse_fiora_v2`."""
    tot_post, lib_m, cut_m = BASE_HOOK.apply_lse_fiora_v2(ds, ctx)
    mode = str(ctx["mode"])
    if mode == "nolib":
        return tot_post, lib_m, cut_m
    sub = ctx["candidates"]
    short = np.asarray(ctx["short"], dtype=np.int64)
    tot_out = apply_post_bdn_keep1_idf(
        ds=ds,
        mode=mode,
        tot_post=tot_post,
        prior=sub["prior"].to_numpy(dtype=np.float64),
        mol_arr=np.asarray(ctx["mol_arr"], dtype=np.int64),
        short=short,
        mids_short=sub["molecule_id"].astype(str).to_numpy()[short],
        keys_short=sub["key"].astype(str).to_numpy()[short],
        orows_short=sub["orig_row"].to_numpy(dtype=np.int64)[short],
        frank=sub["formula_rank"].to_numpy(dtype=np.int64),
        weight=0.35,
    )
    return tot_out, lib_m, cut_m
