"""Standalone post-stage for Track 2A Grounded Virtual Natural Products (`virtual_np_stage.py`).

Scores novel 1-step biosynthetic virtual natural products with the active `wave_d_s4` neural
spectral stack (`ens4_AB_ema`, `GLACIER v2`, `FLARE v1+v2`, `ICEBERG` backfill, `combiner_v2`)
and admits them under a strict zero-harm policy:

  - Parent-spectrum modified cosine is used STRICTLY to order virtual candidates within the
    virtual tier (NEVER compared against known Rank-1 leaders).
  - ZERO parent prior and ZERO database prior on virtual candidates.
  - Hard slot cap `kmax <= 2` (`mean_gen_in_top25 <= 2.0`).
  - Admitted ONLY at place >= `min_place` (`min_place >= 3`), unconditionally protecting
    Rank 1 and Rank 2 (`H_top1 == 0.0000`) and all library-promoted known candidates.
  - Gated on pure zero-prior spectral score (`sp_v`) + parent modified cosine threshold.

Supports full dev04 Leave-Answer-Out (Condition A & Condition B) evaluation in `noref` and
`twins` modes, reusing `dev04_cube` for exact `wave_d_s4` known-candidate parity and live-
scoring ONLY novel virtual candidates with local worktree caching.

Zero imports from `pipeline.results.*` — safe for offline Kaggle `code.zip`.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.formula_to_isomer import INDEX_DIR
from pipeline.formula_to_isomer.lookup import Index
from pipeline.formula_to_isomer.virtual_np_grounded import (
    DEFAULT_MAX_PARENTS_PER_MOL,
    DEFAULT_MIN_MATCHED_PEAKS,
    RefParentIndex,
    find_grounded_parents,
    generate_grounded_virtual_candidates,
)
from pipeline.isomer_rank import combiner, contrastive, score, scorers
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT

CUT = 25
DEFAULT_COMBINER_V2 = ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json"
ENS4_WEIGHT_SET = "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable"


@dataclass(frozen=True)
class AdmissionPolicy:
    """Zero-harm admission policy for grounded virtual natural products."""
    kmax: int = 1
    min_place: int = 4  # 1-based; >= 3 protects Rank 1 and Rank 2 unconditionally
    min_admit_modcos: float = 0.65
    min_admit_matched: int = 2
    min_sp_vs_known_top: float = -2.0  # sp_v >= max_known_sp + min_sp_vs_known_top
    sp_slot_margin: float = 1.0        # sp_v >= sp_known[slot] + sp_slot_margin to take slot
    modcos_tier_weight: float = 6.0    # weight on parent_modcos STRICTLY within virtual tier
    protect_library_hits: bool = True

    def validate(self) -> None:
        if not (0 <= self.kmax <= 2):
            raise ValueError(f"kmax must be in [0, 2] per Track 2 zero-harm gate, got {self.kmax}")
        if self.min_place < 3:
            raise ValueError(f"min_place must be >= 3 to protect Rank 1 and Rank 2, got {self.min_place}")
        if not (0.0 <= self.min_admit_modcos <= 1.0):
            raise ValueError(f"min_admit_modcos must be in [0, 1], got {self.min_admit_modcos}")


def admit_virtual_candidates(
    known_keys: Sequence[str],
    known_sp: np.ndarray,
    known_is_lib: np.ndarray,
    virtual_rows: Sequence[Mapping[str, Any]],
    policy: AdmissionPolicy,
    *,
    top_k: int = CUT,
) -> list[dict[str, Any]]:
    """Merge known top-K candidates with novel virtual candidates under `policy`.

    Invariants enforced:
      1. Rank 1 and Rank 2 (and all ranks < `policy.min_place`) are NEVER displaced by virtuals.
      2. Known library-promoted candidates are NEVER displaced when `protect_library_hits=True`.
      3. At most `policy.kmax` (<= 2) virtual candidates appear in the top `top_k`.
      4. `parent_modcos` is used ONLY to order virtual candidates among themselves, NEVER against
         known candidates.
      5. Virtual candidates carry ZERO database/parent prior; placement among known ranks >=
         `policy.min_place` uses pure zero-prior spectral score `sp_v` vs `known_sp`.
    """
    policy.validate()
    known_list = [
        {
            "key": str(k),
            "source": "index",
            "is_generated": False,
            "sp": float(known_sp[i]) if np.isfinite(known_sp[i]) else -1e9,
            "is_lib": bool(known_is_lib[i]),
            "parent_modcos": np.nan,
            "best_reaction": "",
            "best_parent_key": "",
        }
        for i, k in enumerate(known_keys)
    ]

    if policy.kmax == 0 or not virtual_rows:
        out = known_list[:top_k]
        for rnk, item in enumerate(out, 1):
            item["rank"] = rnk
        return out

    # Reference pure-spectral ceiling from known shortlist (zero database prior!)
    fin_known_sp = [x["sp"] for x in known_list if x["sp"] > -1e8]
    max_known_sp = max(fin_known_sp) if fin_known_sp else 0.0

    # Filter virtual candidates by parent_modcos + matched peaks + pure zero-prior spectral gate
    eligible: list[dict[str, Any]] = []
    seen_keys = {x["key"] for x in known_list}
    for vr in virtual_rows:
        k = str(vr["key"])
        if k in seen_keys:
            continue
        modcos = float(vr.get("parent_modcos", 0.0))
        n_mp = int(vr.get("parent_n_matched", 0))
        sp_v = float(vr.get("sp_v", np.nan))
        if not np.isfinite(sp_v):
            continue
        if modcos < policy.min_admit_modcos or n_mp < policy.min_admit_matched:
            continue
        if fin_known_sp and (sp_v < max_known_sp + policy.min_sp_vs_known_top):
            continue
        seen_keys.add(k)
        # Order STRICTLY within virtual tier using pure spectral score + parent_modcos
        tier_score = sp_v + policy.modcos_tier_weight * modcos
        eligible.append({
            "key": k,
            "source": "virtual_np_2a",
            "is_generated": True,
            "sp": sp_v,
            "is_lib": False,
            "parent_modcos": modcos,
            "best_reaction": str(vr.get("best_reaction", "")),
            "best_parent_key": str(vr.get("best_parent_key", "")),
            "_tier_score": tier_score,
        })

    if not eligible:
        out = known_list[:top_k]
        for rnk, item in enumerate(out, 1):
            item["rank"] = rnk
        return out

    eligible.sort(key=lambda r: (-r["_tier_score"], -r["parent_modcos"], r["key"]))
    chosen = eligible[: policy.kmax]

    # Minimum 0-based insertion index: >= min_place - 1, and after any library-promoted leaders
    min_idx = policy.min_place - 1
    if policy.protect_library_hits:
        lib_last = max((i + 1 for i, item in enumerate(known_list) if item["is_lib"]), default=0)
        min_idx = max(min_idx, lib_last)

    # Insert each chosen virtual candidate at the first slot >= min_idx where its pure zero-prior
    # spectral score beats the known candidate's pure spectral score + sp_slot_margin.
    merged = list(known_list)
    cur_min = min_idx
    for v_item in chosen:
        v_item.pop("_tier_score", None)
        insert_at = None
        limit = min(len(merged), top_k)
        for idx_pos in range(cur_min, limit):
            if v_item["sp"] >= merged[idx_pos]["sp"] + policy.sp_slot_margin:
                insert_at = idx_pos
                break
        if insert_at is None and len(merged) < top_k:
            insert_at = max(cur_min, len(merged))
        if insert_at is not None and insert_at < top_k:
            merged.insert(insert_at, v_item)
            cur_min = insert_at + 1

    out = merged[:top_k]
    for rnk, item in enumerate(out, 1):
        item["rank"] = rnk
    return out


# ---------------------------------------------------------------------------
# Helpers for loading query spectra and computing exact wave_d_s4 on dev04_cube
# ---------------------------------------------------------------------------

def load_flat_spectra(spectra_path: Path, mol_ids: Sequence[str]) -> dict[str, Any]:
    """Load sorted peak arrays for `mol_ids` from `spectra.parquet` for modified cosine."""
    t = pq.read_table(
        spectra_path,
        columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"],
    )
    df = t.to_pandas()
    pos = {str(m): i for i, m in enumerate(mol_ids)}
    df = df[df["molecule_id"].astype(str).isin(pos)].reset_index(drop=True)
    mols_arr = df["molecule_id"].astype(str).map(pos).to_numpy(np.int64)
    adducts = df["adduct"].astype(str).tolist()
    precs = df["precursor_mz"].to_numpy(np.float64)
    mzs_list, its_list, offs = [], [], [0]
    for mz_a, it_a in zip(df["ms2_mzs"], df["ms2_normalized_intensities"]):
        mz_v = np.asarray(mz_a, np.float64)
        it_v = np.asarray(it_a, np.float64)
        o = np.argsort(mz_v, kind="stable")
        mzs_list.append(mz_v[o])
        its_list.append(it_v[o])
        offs.append(offs[-1] + len(mz_v))
    return {
        "mol": mols_arr,
        "adduct": adducts,
        "precursor_mz": precs,
        "mz": np.concatenate(mzs_list) if mzs_list else np.zeros(0, np.float64),
        "it": np.concatenate(its_list) if its_list else np.zeros(0, np.float64),
        "off": np.asarray(offs, np.int64),
    }


def compute_wave_d_s4_known_for_dataset(
    ds: str,
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    channels: Mapping[str, pd.DataFrame],
    *,
    tier: str = "dev04",
) -> dict[str, Any]:
    """Compute exact `wave_d_s4` per-candidate scores and per-molecule statistics for `ds`.

    Matches `judge.score_arrangement_on_cube(..., preset='wave_d_s4')` bit-for-bit.
    Also returns per-molecule ranker checkpoint `(mean, std)` and combiner shortlist anchor
    stats so novel virtual candidates can be mapped onto the EXACT same `sp` scale without
    perturbing any known candidate's score.
    """
    from pipeline.evaluation import judge

    spec = judge.preset_arrangement("wave_d_s4")
    w_ship = combiner.resolve(spec["weight_set"])
    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w = float(w_ship["f"])
    l_w = max(0.0, float(w_ship["l"]))
    an_w = float(w_ship["an"])
    cv2_cfg, _ = scv2.load_config(DEFAULT_COMBINER_V2)

    ds_mask = base["dataset"].astype(str).to_numpy() == ds
    ds_idx = np.flatnonzero(ds_mask)
    if tier == "fast":
        active_mids = set(molecules.loc[molecules["in_fast_canary"].to_numpy(bool), "molecule_id"].astype(str))
        keep_local = base.iloc[ds_idx]["molecule_id"].astype(str).isin(active_mids).to_numpy()
        ds_idx = ds_idx[keep_local]

    sub = base.iloc[ds_idx].reset_index(drop=True)
    mol_meta = molecules.set_index(molecules["molecule_id"].astype(str))
    m_ds_mask = molecules["dataset"].astype(str).to_numpy() == ds
    if tier == "fast":
        m_ds_mask &= molecules["in_fast_canary"].to_numpy(dtype=bool)
    all_ds_mols = sorted(molecules.loc[m_ds_mask, "molecule_id"].astype(str).unique().tolist())
    mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
    mp = {m: i for i, m in enumerate(mols)}
    mol_arr = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
    n_mol = len(mols)
    short = np.flatnonzero(sub["in_shortlist"].to_numpy(dtype=bool))

    prior = np.nan_to_num(sub["prior"].to_numpy(np.float64), nan=0.0)
    fllr = np.nan_to_num(sub["formula_llr_fix3"].to_numpy(np.float64), nan=0.0)
    frag = np.nan_to_num(sub["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
    loss = np.nan_to_num(sub["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
    ana = np.nan_to_num(sub["raw_ana"].to_numpy(np.float64), nan=0.0)
    frank = sub["formula_rank"].to_numpy(np.int64)
    e180_mask = sub["e180_mask"].to_numpy(dtype=bool)
    keys = sub["key"].astype(str).to_numpy()
    fkeys = sub["formula_key"].to_numpy(np.uint64)

    rk_parts = [judge._resolve_col(channels, base, ref)[ds_idx] for ref in spec["ranker_cols"]]
    rk = scorers.combine_checkpoint_cosines(rk_parts, mol_arr, mode="zscore_mean")
    gl = judge._resolve_col(channels, base, spec["glacier_col"])[ds_idx]
    f1 = judge._resolve_col(channels, base, spec["flare_v1_col"])[ds_idx]
    f2 = judge._resolve_col(channels, base, spec["flare_v2_col"])[ds_idx]
    ic = judge._resolve_col(channels, base, spec["iceberg_col"])[ds_idx]

    regimes = [str(mol_meta.at[m, "regime"]) for m in mols]
    fla = f_w * frag + l_w * loss + an_w * ana
    base_anchor = b_w * np.nan_to_num(rk[short], nan=0.0) + np.where(np.isfinite(gl[short]), c_w * gl[short], 0.0)
    chan_dict = {
        "ranker": rk[short],
        "glacier": gl[short],
        "flare_v1": f1[short],
        "flare_v2": f2[short],
        "iceberg": ic[short],
    }
    new_sp, _ = scv2.apply_combiner(cv2_cfg, mol_arr, short, n_mol, chan_dict, base_anchor, regimes)
    sp_sl = fla[short] + new_sp

    tot_base = prior + a_w * fllr + b_w * np.nan_to_num(rk, nan=0.0)
    tot_base[short] = prior[short] + a_w * fllr[short] + sp_sl

    # Pure spectral score per row (without database prior or formula_llr)
    sp_all = b_w * np.nan_to_num(rk, nan=0.0)
    sp_all[short] = new_sp

    # Precompute per-molecule ranker zscore_mean reference stats (for exact virtual mapping)
    stacked = np.stack(rk_parts, axis=0)
    arith_mean = np.mean(stacked, axis=0)
    rk_stats: list[dict[str, Any]] = []
    # Also precompute per-molecule combiner_v2 anchor mean offset for exact virtual sp_v mapping
    comb_offsets = np.zeros(n_mol, np.float64)
    # Build per-molecule index lists
    order_m = np.argsort(mol_arr, kind="mergesort")
    sorted_m = mol_arr[order_m]
    starts_m = np.searchsorted(sorted_m, np.arange(n_mol))
    ends_m = np.r_[starts_m[1:], len(order_m)]

    short_mask = np.zeros(len(sub), dtype=bool)
    short_mask[short] = True
    short_to_pos = np.full(len(sub), -1, dtype=np.int64)
    short_to_pos[short] = np.arange(len(short), dtype=np.int64)

    ch_scales = cv2_cfg["channel_scales"]
    gw = cv2_cfg["global_weights"]
    grenorm = float(cv2_cfg["global_renorm"])
    ib_scale = float(cv2_cfg.get("iceberg_backfill_scale", 1.0))

    for mi in range(n_mol):
        rows_m = order_m[starts_m[mi] : ends_m[mi]]
        am_m = arith_mean[rows_m]
        fin = np.isfinite(am_m)
        if fin.sum() >= 2:
            b_mean = float(np.mean(am_m[fin]))
            b_std = float(np.std(am_m[fin], ddof=1))
            k_means = [float(np.mean(stacked[k, rows_m][fin])) for k in range(len(rk_parts))]
            k_stds = [float(np.std(stacked[k, rows_m][fin], ddof=1)) for k in range(len(rk_parts))]
            # Compute z_avg mean/std on known rows
            z_sum = np.zeros(int(fin.sum()), np.float64)
            n_act = 0
            for k in range(len(rk_parts)):
                if k_stds[k] > 1e-12:
                    z_sum += (stacked[k, rows_m][fin] - k_means[k]) / k_stds[k]
                    n_act += 1
            z_avg = z_sum / max(1, n_act)
            z_mean = float(np.mean(z_avg))
            z_std = float(np.std(z_avg, ddof=1))
        else:
            b_mean, b_std, k_means, k_stds, z_mean, z_std = 0.0, 0.0, [0.0] * len(rk_parts), [0.0] * len(rk_parts), 0.0, 0.0
        rk_stats.append({
            "b_mean": b_mean, "b_std": b_std, "k_means": k_means, "k_stds": k_stds, "z_mean": z_mean, "z_std": z_std,
        })

        # Combiner_v2 anchor offset: mean(new_sp) - mean(raw_linear_sp) on shortlist rows
        sl_rows = rows_m[short_mask[rows_m]]
        if len(sl_rows) > 0:
            spos = short_to_pos[sl_rows]
            gl_eff = np.where(np.isfinite(gl[sl_rows]), gl[sl_rows], np.where(np.isfinite(ic[sl_rows]), ic[sl_rows] * ib_scale, np.nan))
            raw_lin = np.zeros(len(sl_rows), np.float64)
            w_tot = np.zeros(len(sl_rows), np.float64)
            for cname, vals in (("ranker", rk[sl_rows]), ("glacier", gl_eff), ("flare_v1", f1[sl_rows]), ("flare_v2", f2[sl_rows])):
                w_c = float(gw[cname])
                s_c = float(ch_scales[cname])
                ok = np.isfinite(vals)
                raw_lin += np.where(ok, w_c * (vals / s_c), 0.0)
                w_tot += np.where(ok, w_c, 0.0)
            raw_lin = np.where(w_tot > 0, (raw_lin / np.maximum(w_tot, 1e-12)) * grenorm, 0.0)
            comb_offsets[mi] = float(np.mean(new_sp[spos]) - np.mean(raw_lin))

    # Top-2 formulas per molecule (by formula_rank)
    top_formulas: dict[str, list[int]] = {}
    for mi, mid in enumerate(mols):
        rows_m = order_m[starts_m[mi] : ends_m[mi]]
        o_fr = np.argsort(frank[rows_m], kind="mergesort")
        seen_f: list[int] = []
        for r in rows_m[o_fr]:
            fk = int(fkeys[r])
            if fk not in seen_f:
                seen_f.append(fk)
                if len(seen_f) >= 2:
                    break
        top_formulas[mid] = seen_f

    lib_by_mode = {}
    cut_by_mode = {}
    for mode in ("noref", "twins"):
        lib_by_mode[mode] = sub[f"lib_{mode}_hg"].to_numpy(np.float64)
        cut_by_mode[mode] = np.where(e180_mask, 0.90, 0.70).astype(np.float64)

    return {
        "mols": mols,
        "all_ds_mols": all_ds_mols,
        "mol_arr": mol_arr,
        "keys": keys,
        "formula_rank": frank,
        "tot_base": tot_base,
        "sp_all": sp_all,
        "lib_by_mode": lib_by_mode,
        "cut_by_mode": cut_by_mode,
        "rk_stats": rk_stats,
        "comb_offsets": comb_offsets,
        "cv2_cfg": cv2_cfg,
        "top_formulas": top_formulas,
        "order_m": order_m,
        "starts_m": starts_m,
        "ends_m": ends_m,
    }


def _map_virtual_ranker_zscore(
    raw_parts: Sequence[np.ndarray],
    vmol: np.ndarray,
    rk_stats: Sequence[Mapping[str, Any]],
) -> np.ndarray:
    """Map raw 4-checkpoint virtual ranker cosines onto each molecule's known zscore_mean scale."""
    n = len(vmol)
    out = np.full(n, np.nan, np.float64)
    if n == 0:
        return out
    stacked = np.stack([np.asarray(p, np.float64) for p in raw_parts], axis=0)
    arith = np.mean(stacked, axis=0)
    for i in range(n):
        if not np.isfinite(arith[i]):
            continue
        st = rk_stats[int(vmol[i])]
        if st["b_std"] > 1e-12 and st["z_std"] > 1e-12:
            z_sum = 0.0
            n_act = 0
            for k in range(len(raw_parts)):
                ks = st["k_stds"][k]
                if ks > 1e-12:
                    z_sum += (float(stacked[k, i]) - st["k_means"][k]) / ks
                    n_act += 1
            if n_act > 0:
                z_avg = z_sum / n_act
                out[i] = st["b_mean"] + (z_avg - st["z_mean"]) * (st["b_std"] / st["z_std"])
                continue
        out[i] = float(arith[i])
    return out


def _raw_virtual_combiner_unshifted(
    rk: np.ndarray,
    gl: np.ndarray,
    f1: np.ndarray,
    f2: np.ndarray,
    ic: np.ndarray,
    cv2_cfg: Mapping[str, Any],
) -> np.ndarray:
    """Compute unshifted `combiner_v2` spectral score for virtual candidates (legacy bit-exact for shipped 4-ch;
    correlation-aware missing-channel renormalization when `flare_v1` is dropped or `subformula_ranker` is present)."""
    n = len(rk)
    if n == 0:
        return np.zeros(0, np.float64)
    ch_scales = cv2_cfg["channel_scales"]
    gw = cv2_cfg["global_weights"]
    grenorm = float(cv2_cfg["global_renorm"])
    ib_scale = float(cv2_cfg.get("iceberg_backfill_scale", 1.0))
    channels = list(cv2_cfg.get("channels", ("ranker", "glacier", "flare_v1", "flare_v2")))

    gl_eff = np.where(np.isfinite(gl), gl, np.where(np.isfinite(ic), ic * ib_scale, np.nan))
    val_map = {"ranker": rk, "glacier": gl_eff, "flare_v1": f1, "flare_v2": f2}

    if tuple(channels) == ("ranker", "glacier", "flare_v1", "flare_v2"):
        raw_lin = np.zeros(n, np.float64)
        w_tot = np.zeros(n, np.float64)
        for cname in ("ranker", "glacier", "flare_v1", "flare_v2"):
            w_c = float(gw[cname])
            s_c = float(ch_scales[cname])
            vals = val_map[cname]
            ok = np.isfinite(vals)
            raw_lin += np.where(ok, w_c * (vals / s_c), 0.0)
            w_tot += np.where(ok, w_c, 0.0)
        return np.where(w_tot > 0, (raw_lin / np.maximum(w_tot, 1e-12)) * grenorm, np.nan)

    # Generalized correlation-aware missing-channel renormalization matching `scv2._raw_combine_unscaled`
    k = len(channels)
    wf = np.array([float(gw[c]) for c in channels], dtype=np.float64)
    corr = np.asarray(cv2_cfg["channel_corr"], dtype=np.float64)
    v_full = float(wf @ corr @ wf)
    raw_lin = np.zeros(n, np.float64)
    wa_mat = np.zeros((n, k), dtype=np.float64)
    for ci, cname in enumerate(channels):
        vals = val_map.get(cname)
        if vals is None or wf[ci] <= 0.0:
            continue
        ok = np.isfinite(vals)
        raw_lin += np.where(ok, wf[ci] * (vals / float(ch_scales[cname])), 0.0)
        wa_mat[:, ci] = np.where(ok, wf[ci], 0.0)
    w_tot = wa_mat.sum(axis=1)
    v_act = np.einsum("ij,jk,ik->i", wa_mat, corr, wa_mat, optimize=True)
    mult = np.ones(n, dtype=np.float64)
    ok_v = (v_full > 1e-12) & (v_act > 1e-12)
    mult[ok_v] = np.clip(np.sqrt(v_full / v_act[ok_v]), 0.5, 3.0)
    return np.where(w_tot > 0, raw_lin * grenorm * mult, np.nan)


def _compute_virtual_combiner_sp(
    vmol: np.ndarray,
    rk: np.ndarray,
    gl: np.ndarray,
    f1: np.ndarray,
    f2: np.ndarray,
    ic: np.ndarray,
    cv2_cfg: Mapping[str, Any],
    comb_offsets: np.ndarray,
) -> np.ndarray:
    """Compute pure zero-prior `combiner_v2` spectral score `sp_v` for virtual candidates."""
    raw = _raw_virtual_combiner_unshifted(rk, gl, f1, f2, ic, cv2_cfg)
    return np.where(np.isfinite(raw), raw + comb_offsets[vmol], np.nan)


# ---------------------------------------------------------------------------
# Live Neural Scoring of Novel Virtual Candidates (with local worktree cache)
# ---------------------------------------------------------------------------

def score_virtual_candidates_live(
    ds: str,
    mols: Sequence[str],
    virt_rows: list[dict[str, Any]],
    spectra_path: Path,
    *,
    cache_path: Path | None = None,
    processes: int | None = None,
    multispec_pool_mode: str = "linear",
    log=print,
) -> pd.DataFrame:
    """Live-score unique `(molecule_id, key, smiles)` virtual candidates with the full active
    `wave_d_s4` neural spectral stack (`ens4_AB_ema`, `FLARE v1+v2`, `GLACIER v2`, `ICEBERG`
    backfill). Caches raw channel scores in `cache_path` (worktree `build/`) to avoid re-scoring."""
    cols = ["molecule_id", "key", "smiles", "cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B", "flare_v1", "flare_v2", "glacier_v2", "iceberg_bf"]
    if not virt_rows:
        return pd.DataFrame(columns=cols)

    # Deduplicate requested (molecule_id, key) pairs
    req_df = pd.DataFrame([{"molecule_id": str(r["molecule_id"]), "key": str(r["key"]), "smiles": str(r["smiles"])} for r in virt_rows])
    req_df = req_df.drop_duplicates(subset=["molecule_id", "key"]).reset_index(drop=True)

    cached_df = pd.DataFrame(columns=cols)
    if cache_path is not None and cache_path.is_file():
        cached_df = pq.read_table(cache_path).to_pandas()
        done_pairs = set(zip(cached_df["molecule_id"].astype(str), cached_df["key"].astype(str)))
        need_mask = [((m, k) not in done_pairs) for m, k in zip(req_df["molecule_id"], req_df["key"])]
        todo_df = req_df[need_mask].reset_index(drop=True)
    else:
        todo_df = req_df

    if len(todo_df) == 0:
        log(f"  [{ds}] all {len(req_df):,} virtual candidates loaded from cache {cache_path}")
        return cached_df.merge(req_df[["molecule_id", "key"]], on=["molecule_id", "key"], how="inner")

    t0 = time.time()
    from pipeline.evaluation import dev04_cube as DC
    from pipeline.flare import scorer as flare_scorer
    from pipeline.iceberg import scorer as iceberg_scorer
    from pipeline.isomer_rank.stage import read_spectra

    n_proc = processes or min(8, os.cpu_count() or 1)
    import torch
    torch.set_num_threads(min(8, max(1, n_proc)))
    log(f"  [{ds}] live-scoring {len(todo_df):,} novel virtual candidates ({todo_df['smiles'].nunique():,} unique SMILES) on CPU ({n_proc} procs, {torch.get_num_threads()} torch threads)...")

    mol_to_idx = {str(m): i for i, m in enumerate(mols)}
    n_mol = len(mols)
    vmol = todo_df["molecule_id"].astype(str).map(mol_to_idx).to_numpy(np.int64)
    vkeys = todo_df["key"].astype(str).tolist()
    vsmiles = todo_df["smiles"].astype(str).tolist()
    n_v = len(todo_df)

    # 1. Contrastive Ranker ens4_AB_ema (4 checkpoints)
    t_rk = time.time()
    w_ship = combiner.resolve(ENS4_WEIGHT_SET)
    rk_files = list(w_ship["ranker_files"])
    rk_paths = [scorers.resolve_ranker_checkpoint(fn) for fn in rk_files]
    rk_models = [contrastive.Ranker(p, threads=min(6, max(1, n_proc))) for p in rk_paths]
    uniq_smis, inv_codes = np.unique(np.asarray(vsmiles, dtype=object), return_inverse=True)
    uniq_list = uniq_smis.tolist()
    spec_rk = read_spectra(spectra_path, list(mols), ranker_columns=True)
    mp = contrastive.lse_v1_params(multispec_pool_mode)
    rk_res = contrastive.cosines_of_several(
        rk_models,
        vmol,
        inv_codes.astype(np.int64),
        lambda codes: [uniq_list[int(c)] for c in codes],
        spec_rk,
        n_mol,
        weights=(mp["adduct_weights"] if mp["active"] else "formate_equal"),
        processes=n_proc,
        pooling="weighted-mean",
        lse_tau=mp["ens4_tau"],
        default_adduct_weight=(mp["unknown_adduct_weight"] if mp["active"] else None),
        log=lambda *_: None,
    )
    cos_parts = [np.asarray(r["cosine"], np.float64) for r in rk_res]
    del rk_models
    log(f"    ranker ens4_AB_ema: {time.time() - t_rk:.1f}s")

    # 2. FLARE v1 + v2
    t_fl = time.time()
    short_all = np.arange(n_v, dtype=np.int64)
    fl1_out = flare_scorer.score_shortlist(
        INPUTS / "flare" / "flare_v1_last.pt",
        vmol,
        short_all,
        vsmiles,
        spec_rk,
        n_mol,
        adduct_weights_table=(mp["adduct_weights"] if mp["active"] else "legacy"),
        pooling="weighted-mean",
        lse_tau=mp["flare_v1_tau"],
        flare_mode="combined",
        processes=n_proc,
        cache_dir=False,
        log=lambda *_: None,
    )
    fl2_out = flare_scorer.score_shortlist(
        INPUTS / "flare" / "flare_v2_ema.pt",
        vmol,
        short_all,
        vsmiles,
        spec_rk,
        n_mol,
        adduct_weights_table=(mp["adduct_weights"] if mp["active"] else "formate_equal"),
        pooling="weighted-mean",
        lse_tau=mp["flare_v2_tau"],
        flare_mode="combined",
        processes=n_proc,
        cache_dir=False,
        log=lambda *_: None,
    )
    fl1_sc = np.asarray(fl1_out["flare_score"], np.float64)
    fl2_sc = np.asarray(fl2_out["flare_score"], np.float64)
    log(f"    FLARE v1+v2: {time.time() - t_fl:.1f}s")

    # 3. GLACIER v2 (pos + neg routed, reusing shared stores + writing misses to worktree OUT)
    t_gl = time.time()
    with tempfile.TemporaryDirectory(prefix="virt_glacier_") as tmpd:
        cand_dir = Path(tmpd)
        pq.write_table(
            pa.table({"smiles": pa.array(vsmiles, pa.string()), "key": pa.array(vkeys, pa.string())}),
            cand_dir / "candidates.parquet",
        )
        gl_sc, _ = scorers.glacier_routed(
            w_ship,
            cand_dir,
            spectra_path,
            list(mols),
            vmol,
            np.arange(n_v, dtype=np.int64),
            short_all,
            simulations=None,
            glacier=None,
            processes=n_proc,
            log=lambda *_: None,
            cache=OUT / "glacier" / "cache" / "MH_35eV",
            pos_checkpoint=INPUTS / "glacier" / "s3_arm3_v2.pt",
            pos_instrument="timsTOF",
            pos_cache=OUT / "glacier_v2" / "cache_pos",
            pos_mode="mh",
            neg_checkpoint=INPUTS / "glacier" / "s3_neg_v2.pt",
            neg_instrument="timsTOF",
            neg_cache=OUT / "glacier_v2" / "cache_neg",
            neg_mode="adduct_energy",
            neg_null_energy="35ev",
            energy_match=True,
            null_energy="merge204060",
            metric="hybrid",
            metric_scope="all",
            entropy_weight=0.5,
            batch_size=64,
        )
    gl_sc = np.asarray(gl_sc, np.float64)
    log(f"    GLACIER v2: {time.time() - t_gl:.1f}s (finite={int(np.isfinite(gl_sc).sum())}/{n_v})")

    # 4. ICEBERG backfill (ONLY where GLACIER v2 is NaN)
    t_ib = time.time()
    ib_sc = np.full(n_v, np.nan, np.float64)
    if (~np.isfinite(gl_sc)).any():
        ib_sc, _ = iceberg_scorer.score_shortlist(
            INPUTS / "iceberg" / "iceberg_timstof_inten_best.pt",
            spectra_path,
            list(mols),
            vmol,
            short_all,
            vsmiles,
            mode="backfill",
            glacier_scores=gl_sc,
            instrument="timsTOF",
            metric="hybrid",
            entropy_weight=0.5,
            energy_match=True,
            null_energy="merge204060",
            max_nodes=100,
            cache=OUT / "iceberg_timstof" / "cache",
            processes=n_proc,
            log=lambda *_: None,
        )
        ib_sc = np.asarray(ib_sc, np.float64)
    log(f"    ICEBERG backfill: {time.time() - t_ib:.1f}s (filled={int(np.isfinite(ib_sc).sum())})")

    new_df = pd.DataFrame({
        "molecule_id": todo_df["molecule_id"].astype(str),
        "key": vkeys,
        "smiles": vsmiles,
        "cos_A_ema": cos_parts[0],
        "cos_B_ema": cos_parts[1],
        "cos_sim67": cos_parts[2],
        "cos_final30B": cos_parts[3],
        "flare_v1": fl1_sc,
        "flare_v2": fl2_sc,
        "glacier_v2": gl_sc,
        "iceberg_bf": ib_sc,
    })
    if len(cached_df) > 0:
        merged_cache = pd.concat([cached_df, new_df], ignore_index=True).drop_duplicates(subset=["molecule_id", "key"], keep="last")
    else:
        merged_cache = new_df
    if cache_path is not None:
        DC._atomic_write_parquet(cache_path, merged_cache)
    log(f"  [{ds}] live scoring finished in {time.time() - t0:.1f}s")
    return merged_cache.merge(req_df[["molecule_id", "key"]], on=["molecule_id", "key"], how="inner")


# ---------------------------------------------------------------------------
# Full Dev04 Condition A + Condition B Runner (for judge.py lao & judge.py dirs)
# ---------------------------------------------------------------------------

def _write_ranked_dir(out_dir: Path, mols: Sequence[str], rows: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"molecule_id": pa.array(list(mols), pa.string())}), out_dir / "molecules.parquet")
    if rows:
        df = pd.DataFrame(rows)
    else:
        df = pd.DataFrame(columns=["molecule_id", "key", "rank", "source", "is_generated"])
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_dir / "ranked.parquet", compression="zstd")


def run_dev04_lao(
    out_root: Path,
    *,
    tier: str = "dev04",
    modes: Sequence[str] = ("noref", "twins"),
    policy: AdmissionPolicy = AdmissionPolicy(),
    max_parents_per_mol: int = DEFAULT_MAX_PARENTS_PER_MOL,
    min_gen_modcos: float = 0.45,
    max_score_per_mol: int = 10,
    processes: int | None = None,
    log=print,
) -> dict[str, Any]:
    """Run full dev04 Leave-Answer-Out (base A, Condition A, Condition B) across all 4 dev datasets."""
    from pipeline.evaluation import dev04_cube as DC
    from pipeline.evaluation import judge

    t_all = time.time()
    policy.validate()
    cdir = DC.resolve_cube_dir()
    need_chans = judge.needed_channels_for_spec(judge.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    truth = judge._load_truth_keys(DC.DEV_DATASETS, base=base)

    ref = Reference()
    idx = Index()
    pidx = RefParentIndex(idx, ref, np_only=False)
    log(f"Loaded Reference ({ref.n:,} spectra) & RefParentIndex ({pidx.n_parents:,} parents in {pidx.seconds_to_build}s)")

    cache_dir = out_root / "score_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    summary_stats: dict[str, Any] = {"policy": policy.__dict__, "datasets": {}}

    for ds in DC.DEV_DATASETS:
        t_ds = time.time()
        known = compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier=tier)
        mols = known["mols"]
        n_mol = len(mols)
        if n_mol == 0:
            continue
        spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        flat_spec = load_flat_spectra(spectra_path, mols)

        # Generate grounded parents & virtual candidates per mode (strictly honoring each mode's hide file)
        ds_stats: dict[str, Any] = {"n_mol": n_mol, "modes": {}}
        all_virt_to_score: list[dict[str, Any]] = []
        virts_A_by_mode: dict[str, dict[str, list[dict[str, Any]]]] = {}
        virts_B_by_mode: dict[str, dict[str, list[dict[str, Any]]]] = {}

        for mode in modes:
            gen_cache_p = cache_dir / f"{ds}_{mode}_gen_mc{min_gen_modcos:.2f}_m{max_score_per_mol}.json"
            if gen_cache_p.is_file():
                gdata = json.loads(gen_cache_p.read_text(encoding="utf-8"))
                vA, vB = gdata["vA"], gdata["vB"]
                pstats, vstatsA, vstatsB = gdata["pstats"], gdata["vstatsA"], gdata["vstatsB"]
            else:
                hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet"
                hidden, _ = read_hide(hide_p, mols, ref)
                parents, pstats = find_grounded_parents(
                    mols,
                    known["top_formulas"],
                    flat_spec,
                    ref,
                    pidx,
                    hidden=hidden,
                    max_parents_per_mol=max_parents_per_mol,
                    min_modcos=min_gen_modcos,
                    min_matched_peaks=DEFAULT_MIN_MATCHED_PEAKS,
                )
                vA, vstatsA = generate_grounded_virtual_candidates(
                    parents, idx, deleted_keys_by_mol=None, max_virtual_per_mol=max_score_per_mol, processes=processes
                )
                del_map = {m: truth.get(m, set()) for m in mols}
                parents_B, _ = find_grounded_parents(
                    mols,
                    known["top_formulas"],
                    flat_spec,
                    ref,
                    pidx,
                    hidden=hidden,
                    excluded_parent_keys_by_mol=del_map,
                    max_parents_per_mol=max_parents_per_mol,
                    min_modcos=min_gen_modcos,
                    min_matched_peaks=DEFAULT_MIN_MATCHED_PEAKS,
                )
                vB, vstatsB = generate_grounded_virtual_candidates(
                    parents_B, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=max_score_per_mol, processes=processes
                )
                DC._atomic_write_json(gen_cache_p, {"vA": vA, "vB": vB, "pstats": pstats, "vstatsA": vstatsA, "vstatsB": vstatsB})
            virts_A_by_mode[mode] = vA
            virts_B_by_mode[mode] = vB
            for vdict in (vA, vB):
                for vl in vdict.values():
                    all_virt_to_score.extend(vl)
            ds_stats["modes"][mode] = {"parents": pstats, "virt_A": vstatsA, "virt_B": vstatsB}
            log(f"  [{ds}/{mode}] parents={pstats['molecules_with_grounded_parent']}/{n_mol} "
                f"vA={vstatsA['total_virtual_candidates']} vB={vstatsB['total_virtual_candidates']}")

        # Live-score union of unique novel virtual candidates once per dataset (cached!)
        score_df = score_virtual_candidates_live(
            ds, mols, all_virt_to_score, spectra_path, cache_path=cache_dir / f"{ds}_virt_scores.parquet", processes=processes, log=log
        )

        # Map neural scores onto each molecule's exact combiner_v2 pure spectral scale sp_v
        sp_map: dict[tuple[str, str], float] = {}
        if len(score_df) > 0:
            mp = {m: i for i, m in enumerate(mols)}
            vmol = score_df["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
            rk_v = _map_virtual_ranker_zscore(
                [score_df["cos_A_ema"].to_numpy(), score_df["cos_B_ema"].to_numpy(),
                 score_df["cos_sim67"].to_numpy(), score_df["cos_final30B"].to_numpy()],
                vmol,
                known["rk_stats"],
            )
            sp_v = _compute_virtual_combiner_sp(
                vmol,
                rk_v,
                score_df["glacier_v2"].to_numpy(np.float64),
                score_df["flare_v1"].to_numpy(np.float64),
                score_df["flare_v2"].to_numpy(np.float64),
                score_df["iceberg_bf"].to_numpy(np.float64),
                known["cv2_cfg"],
                known["comb_offsets"],
            )
            for mid_s, k_s, sv in zip(score_df["molecule_id"].astype(str), score_df["key"].astype(str), sp_v):
                sp_map[(mid_s, k_s)] = float(sv)

        # Emit base_A, cond_A, cond_B ranked directories per mode
        mol_arr = known["mol_arr"]
        keys_arr = known["keys"]
        frank_arr = known["formula_rank"]
        tot_arr = known["tot_base"]
        sp_arr = known["sp_all"]

        for mode in modes:
            lib_v = known["lib_by_mode"][mode]
            cut_v = known["cut_by_mode"][mode]
            perm_A, _ = score.order(mol_arr, np.nan_to_num(tot_arr, nan=-1e9), frank_arr, lib_v, cut_v)
            pm_A = mol_arr[perm_A]
            st_A = np.searchsorted(pm_A, np.arange(n_mol))
            en_A = np.r_[st_A[1:], len(perm_A)]

            rows_base_A: list[dict[str, Any]] = []
            rows_cond_A: list[dict[str, Any]] = []
            rows_cond_B: list[dict[str, Any]] = []

            for mi, mid in enumerate(mols):
                a, b = int(st_A[mi]), int(en_A[mi])
                r_idx = perm_A[a:b]
                k_top = keys_arr[r_idx[:CUT]]
                sp_top = sp_arr[r_idx[:CUT]]
                is_lib_top = np.isfinite(lib_v[r_idx[:CUT]]) & (lib_v[r_idx[:CUT]] >= cut_v[r_idx[:CUT]])

                for rnk, k_s in enumerate(k_top, 1):
                    rows_base_A.append({"molecule_id": mid, "key": str(k_s), "rank": rnk, "source": "index", "is_generated": False})

                # Condition A: known (answer present) + virtual_A
                vA_rows = [{**r, "sp_v": sp_map.get((mid, str(r["key"])), np.nan)} for r in virts_A_by_mode[mode].get(mid, ())]
                merged_A = admit_virtual_candidates(k_top, sp_top, is_lib_top, vA_rows, policy, top_k=CUT)
                for item in merged_A:
                    rows_cond_A.append({
                        "molecule_id": mid,
                        "key": item["key"],
                        "rank": item["rank"],
                        "source": item["source"],
                        "is_generated": item["is_generated"],
                    })

                # Condition B: known with answer keys deleted + virtual_B
                ans_set = truth.get(mid, set())
                keep_B = [r for r in r_idx if str(keys_arr[r]) not in ans_set][:CUT]
                k_top_B = keys_arr[keep_B]
                sp_top_B = sp_arr[keep_B]
                is_lib_top_B = np.isfinite(lib_v[keep_B]) & (lib_v[keep_B] >= cut_v[keep_B])
                vB_rows = [{**r, "sp_v": sp_map.get((mid, str(r["key"])), np.nan)} for r in virts_B_by_mode[mode].get(mid, ())]
                merged_B = admit_virtual_candidates(k_top_B, sp_top_B, is_lib_top_B, vB_rows, policy, top_k=CUT)
                for item in merged_B:
                    rows_cond_B.append({
                        "molecule_id": mid,
                        "key": item["key"],
                        "rank": item["rank"],
                        "source": item["source"],
                        "is_generated": item["is_generated"],
                    })

            all_mols_out = known.get("all_ds_mols", mols)
            _write_ranked_dir(out_root / f"base_a_{mode}" / ds, all_mols_out, rows_base_A)
            _write_ranked_dir(out_root / f"cond_a_{mode}" / ds, all_mols_out, rows_cond_A)
            _write_ranked_dir(out_root / f"cond_b_{mode}" / ds, all_mols_out, rows_cond_B)

        ds_stats["elapsed_s"] = round(time.time() - t_ds, 2)
        summary_stats["datasets"][ds] = ds_stats

    summary_stats["total_elapsed_s"] = round(time.time() - t_all, 2)
    DC._atomic_write_json(out_root / "run_summary.json", summary_stats)
    return summary_stats


# ---------------------------------------------------------------------------
# Runtime Post-Stage Wiring for `isomer_rank/stage.py` & Kaggle `notebook.py`
# ---------------------------------------------------------------------------

def _detect_runtime_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _compute_runtime_rk_stats(
    rk_parts: Sequence[np.ndarray],
    mol: np.ndarray,
    n_mol: int,
) -> list[dict[str, Any]]:
    """Precompute per-molecule ranker zscore_mean reference stats from known-candidate per-checkpoint cosines."""
    stacked = np.stack([np.asarray(p, np.float64) for p in rk_parts], axis=0)
    arith_mean = np.mean(stacked, axis=0)
    n_ckpts = len(rk_parts)
    order_m = np.argsort(mol, kind="mergesort")
    sorted_m = mol[order_m]
    starts_m = np.searchsorted(sorted_m, np.arange(n_mol))
    ends_m = np.r_[starts_m[1:], len(order_m)]
    stats: list[dict[str, Any]] = []
    for mi in range(n_mol):
        rows_m = order_m[starts_m[mi] : ends_m[mi]]
        am_m = arith_mean[rows_m]
        fin = np.isfinite(am_m)
        if int(fin.sum()) >= 2:
            b_mean = float(np.mean(am_m[fin]))
            b_std = float(np.std(am_m[fin], ddof=1))
            k_means = [float(np.mean(stacked[k, rows_m][fin])) for k in range(n_ckpts)]
            k_stds = [float(np.std(stacked[k, rows_m][fin], ddof=1)) for k in range(n_ckpts)]
            z_sum = np.zeros(int(fin.sum()), np.float64)
            n_act = 0
            for k in range(n_ckpts):
                if k_stds[k] > 1e-12:
                    z_sum += (stacked[k, rows_m][fin] - k_means[k]) / k_stds[k]
                    n_act += 1
            z_avg = z_sum / max(1, n_act)
            z_mean = float(np.mean(z_avg))
            z_std = float(np.std(z_avg, ddof=1))
        else:
            b_mean, b_std = 0.0, 0.0
            k_means, k_stds = [0.0] * n_ckpts, [0.0] * n_ckpts
            z_mean, z_std = 0.0, 0.0
        stats.append({
            "b_mean": b_mean,
            "b_std": b_std,
            "k_means": k_means,
            "k_stds": k_stds,
            "z_mean": z_mean,
            "z_std": z_std,
        })
    return stats


def _compute_runtime_comb_offsets(
    cv2_cfg: Mapping[str, Any],
    mol: np.ndarray,
    short: np.ndarray,
    n_mol: int,
    cv2_new_sp_short: np.ndarray,
    rk_all: np.ndarray,
    gl_all: np.ndarray | None,
    fl1_short: np.ndarray | None,
    fl2_short: np.ndarray | None,
    ice_short: np.ndarray | None,
) -> np.ndarray:
    """Compute per-molecule `combiner_v2` anchor offset `mean(new_sp) - mean(raw_linear_sp)` on known shortlist."""
    offsets = np.zeros(n_mol, np.float64)
    if len(short) == 0:
        return offsets

    n_sl = len(short)
    rk_sl = np.asarray(rk_all[short], np.float64)
    gl_sl = np.asarray(gl_all[short], np.float64) if gl_all is not None else np.full(n_sl, np.nan, np.float64)
    ic_sl = np.asarray(ice_short, np.float64) if ice_short is not None else np.full(n_sl, np.nan, np.float64)
    f1_sl = np.asarray(fl1_short, np.float64) if fl1_short is not None else np.full(n_sl, np.nan, np.float64)
    f2_sl = np.asarray(fl2_short, np.float64) if fl2_short is not None else np.full(n_sl, np.nan, np.float64)

    raw_lin = np.nan_to_num(
        _raw_virtual_combiner_unshifted(rk_sl, gl_sl, f1_sl, f2_sl, ic_sl, cv2_cfg),
        nan=0.0,
    )

    sl_mol = mol[short]
    order_sl = np.argsort(sl_mol, kind="mergesort")
    sorted_sl = sl_mol[order_sl]
    starts_sl = np.searchsorted(sorted_sl, np.arange(n_mol))
    ends_sl = np.r_[starts_sl[1:], len(order_sl)]
    for mi in range(n_mol):
        pos_m = order_sl[starts_sl[mi] : ends_sl[mi]]
        if len(pos_m) > 0:
            offsets[mi] = float(np.mean(cv2_new_sp_short[pos_m]) - np.mean(raw_lin[pos_m]))
    return offsets


def _score_virtual_candidates_runtime(
    *,
    molecules: Sequence[str],
    virt_rows: list[dict[str, Any]],
    spectra_path: Path,
    cfg: combiner.Configuration,
    opts: Mapping[str, Any],
    ranker,
    glacier,
    combiner_v2_cfg: Mapping[str, Any] | None,
    rk_stats: Sequence[Mapping[str, Any]] | None,
    comb_offsets: np.ndarray | None,
    eff_neg_null_energy: str,
    threads: int | None,
    processes: int | None,
    return_details: bool = False,
    log=print,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Score novel virtual candidates with the exact runtime stack (Kaggle-safe, zero INPUTS writes).

    Returns `(sp_v, gl_v)` aligned with `virt_rows` (or `(sp_v, gl_v, details)` when `return_details=True`).
    """
    n_v = len(virt_rows)
    if n_v == 0:
        empty = np.zeros(0, np.float64)
        if return_details:
            return empty, empty, {
                "rk_v": empty, "glacier_v2": empty, "flare_v1": empty, "flare_v2": empty,
                "iceberg_bf": empty, "cos_A_ema": empty, "cos_B_ema": empty,
                "cos_sim67": empty, "cos_final30B": empty,
            }
        return empty, empty

    from pipeline.isomer_rank.stage import read_spectra

    n_mol = len(molecules)
    mol_to_idx = {str(m): i for i, m in enumerate(molecules)}
    vmol = np.array([mol_to_idx[str(r["molecule_id"])] for r in virt_rows], dtype=np.int64)
    vkeys = [str(r["key"]) for r in virt_rows]
    vsmiles = [str(r["smiles"]) for r in virt_rows]
    short_all = np.arange(n_v, dtype=np.int64)
    n_proc = processes or min(8, os.cpu_count() or 1)

    spec_rk = read_spectra(spectra_path, list(molecules), ranker_columns=True)

    mp = contrastive.lse_v1_params(opts.get("multispec_pool_mode"))

    # 1. Contrastive Ranker (multi-checkpoint or single checkpoint from runtime `ranker`)
    rk_v = np.full(n_v, np.nan, np.float64)
    cos_parts_out: list[np.ndarray] | None = None
    if "cosine" in cfg.scorers and cfg.ranker is not None:
        uniq_smis, inv_codes = np.unique(np.asarray(vsmiles, dtype=object), return_inverse=True)
        uniq_list = uniq_smis.tolist()
        if mp["active"]:
            aw_table = contrastive.resolve_adduct_weights(mp["adduct_weights"])
        else:
            aw_table = cfg.ranker.get("adduct_weights_table")
            if aw_table is None and cfg.ranker.get("adduct_weights") is not None:
                aw_table = contrastive.resolve_adduct_weights(cfg.ranker["adduct_weights"])
        pooling = cfg.ranker.get("pooling") or "weighted-mean"
        inst_ov = cfg.ranker.get("instrument_override")
        eff_lse_tau = cfg.ranker.get("lse_tau") if cfg.ranker.get("lse_tau") is not None else mp["ens4_tau"]
        eff_default_aw = (
            cfg.ranker.get("unknown_adduct_weight")
            if cfg.ranker.get("unknown_adduct_weight") is not None
            else (mp["unknown_adduct_weight"] if mp["active"] else None)
        )
        if cfg.ranker.get("ranker_files"):
            folder = scorers.checkpoint_folder(ranker)
            files = list(cfg.ranker["ranker_files"])
            shas = list(cfg.ranker.get("ranker_sha256s") or [None] * len(files))
            rk_models = [
                contrastive.Ranker(
                    scorers.resolve_ranker_checkpoint(fn, folder),
                    threads=threads,
                    expected_sha256=sha,
                    log=lambda *_: None,
                )
                for fn, sha in zip(files, shas)
            ]
            rk_res = contrastive.cosines_of_several(
                rk_models,
                vmol,
                inv_codes.astype(np.int64),
                lambda codes: [uniq_list[int(c)] for c in codes],
                spec_rk,
                n_mol,
                weights=aw_table,
                processes=n_proc,
                pooling=pooling,
                instrument_override=inst_ov,
                lse_tau=eff_lse_tau,
                default_adduct_weight=eff_default_aw,
                log=lambda *_: None,
            )
            cos_parts = [np.asarray(r["cosine"], np.float64) for r in rk_res]
            cos_parts_out = cos_parts
            had_cuda = any(getattr(m, "_is_cuda", False) for m in rk_models)
            del rk_models
            if had_cuda:
                import torch
                torch.cuda.empty_cache()
            combine_mode = cfg.ranker.get("ranker_combine", "mean")
            if combine_mode == "zscore_mean" and rk_stats is not None:
                rk_v = _map_virtual_ranker_zscore(cos_parts, vmol, rk_stats)
            else:
                rk_v = np.mean(np.stack(cos_parts, axis=0), axis=0)
        elif ranker is not None:
            rk_model = (
                ranker
                if isinstance(ranker, contrastive.Ranker)
                else contrastive.Ranker(ranker, threads=threads, log=lambda *_: None)
            )
            rk_res = contrastive.cosines(
                rk_model,
                vmol,
                inv_codes.astype(np.int64),
                lambda codes: [uniq_list[int(c)] for c in codes],
                spec_rk,
                n_mol,
                weights=aw_table,
                processes=n_proc,
                pooling=pooling,
                instrument_override=inst_ov,
                lse_tau=eff_lse_tau,
                default_adduct_weight=eff_default_aw,
                log=lambda *_: None,
            )
            rk_v = np.asarray(rk_res["cosine"], np.float64)
            if not isinstance(ranker, contrastive.Ranker) and getattr(rk_model, "_is_cuda", False):
                del rk_model
                import torch
                torch.cuda.empty_cache()

    # 2. FLARE v1 & v2 (strictly from runtime opts, cache_dir=False)
    fl1_sc = np.full(n_v, np.nan, np.float64)
    fl2_sc = np.full(n_v, np.nan, np.float64)
    if opts.get("flare_checkpoint") is not None or opts.get("flare_v2_checkpoint") is not None:
        from pipeline.flare import scorer as flare_scorer

        fl_pool = (cfg.ranker or {}).get("pooling") or "weighted-mean"
        fl_mode = opts.get("flare_mode") or "combined"
        fl_strip = bool(opts.get("flare_strip_stereo", False))
        fl_inst = opts.get("flare_instrument_override")
        fl1_aw = mp["adduct_weights"] if mp["active"] else (opts.get("flare_adduct_weights") or "legacy")
        fl2_aw = mp["adduct_weights"] if mp["active"] else (opts.get("flare_v2_adduct_weights") or "formate_equal")
        fl1_lse_tau = mp["flare_v1_tau"]
        fl2_lse_tau = mp["flare_v2_tau"]
        if opts.get("flare_checkpoint") is not None:
            fl1_out = flare_scorer.score_shortlist(
                opts["flare_checkpoint"],
                vmol,
                short_all,
                vsmiles,
                spec_rk,
                n_mol,
                adduct_weights_table=fl1_aw,
                pooling=fl_pool,
                lse_tau=fl1_lse_tau,
                flare_mode=fl_mode,
                strip_stereo=fl_strip,
                instrument_override=fl_inst,
                processes=n_proc,
                cache_dir=False,
                log=lambda *_: None,
            )
            fl1_sc = np.asarray(fl1_out["flare_score"], np.float64)
        if opts.get("flare_v2_checkpoint") is not None:
            fl2_out = flare_scorer.score_shortlist(
                opts["flare_v2_checkpoint"],
                vmol,
                short_all,
                vsmiles,
                spec_rk,
                n_mol,
                adduct_weights_table=fl2_aw,
                pooling=fl_pool,
                lse_tau=fl2_lse_tau,
                flare_mode=fl_mode,
                strip_stereo=fl_strip,
                instrument_override=fl_inst,
                processes=n_proc,
                cache_dir=False,
                log=lambda *_: None,
            )
            fl2_sc = np.asarray(fl2_out["flare_score"], np.float64)

    # 3. GLACIER v2 / legacy (strictly from runtime opts, simulations=[], cache=None — zero INPUTS writes)
    gl_sc = np.full(n_v, np.nan, np.float64)
    use_ice_replace = (opts.get("iceberg_checkpoint") is not None and opts.get("iceberg_mode") == "replace")
    if "glacier" in cfg.scorers and cfg.glacier is not None and not use_ice_replace:
        has_routed = (
            opts.get("glacier_pos_checkpoint") is not None
            or opts.get("glacier_neg_checkpoint") is not None
        )
        if has_routed or glacier is not None:
            with tempfile.TemporaryDirectory(prefix="virt_glacier_") as tmpd:
                cand_dir = Path(tmpd)
                pq.write_table(
                    pa.table({"smiles": pa.array(vsmiles, pa.string()), "key": pa.array(vkeys, pa.string())}),
                    cand_dir / "candidates.parquet",
                )
                if has_routed:
                    gl_out, _ = scorers.glacier_routed(
                        cfg.glacier,
                        cand_dir,
                        spectra_path,
                        list(molecules),
                        vmol,
                        np.arange(n_v, dtype=np.int64),
                        short_all,
                        simulations=[],
                        glacier=glacier,
                        processes=n_proc,
                        log=lambda *_: None,
                        cache=None,
                        pos_checkpoint=opts.get("glacier_pos_checkpoint"),
                        pos_simulations=[],
                        pos_instrument=opts.get("glacier_pos_instrument", "timsTOF"),
                        pos_cache=None,
                        pos_mode=opts.get("glacier_pos_mode", "mh"),
                        neg_checkpoint=opts.get("glacier_neg_checkpoint"),
                        neg_simulations=[],
                        neg_instrument=opts.get("glacier_neg_instrument", "timsTOF"),
                        neg_cache=None,
                        neg_mode=opts.get("glacier_neg_mode", "mh35"),
                        neg_null_energy=eff_neg_null_energy,
                        energy_match=bool(opts.get("glacier_energy_match", False)),
                        null_energy=opts.get("glacier_null_energy", "35ev"),
                        merge_mode=opts.get("glacier_merge_mode", "bpi"),
                        metric=opts.get("glacier_metric", "cosine"),
                        metric_scope=opts.get("glacier_metric_scope", "all"),
                        entropy_weight=float(opts.get("glacier_entropy_weight", 0.5)),
                        batch_size=opts.get("glacier_batch_size"),
                        ion_loss_mode=opts.get("glacier_ion_loss_mode", "legacy"),
                    )
                else:
                    gl_out, _ = scorers.glacier_cosine(
                        cfg.glacier,
                        cand_dir,
                        spectra_path,
                        list(molecules),
                        vmol,
                        np.arange(n_v, dtype=np.int64),
                        short_all,
                        simulations=[],
                        glacier=glacier,
                        processes=n_proc,
                        log=lambda *_: None,
                        cache=None,
                        batch_size=opts.get("glacier_batch_size"),
                    )
            gl_sc = np.asarray(gl_out, np.float64)

    # 4. ICEBERG backfill / ensemble (strictly from runtime opts, cache=None)
    ib_sc = np.full(n_v, np.nan, np.float64)
    if opts.get("iceberg_checkpoint") is not None:
        ib_mode = opts.get("iceberg_mode", "backfill")
        if ib_mode != "backfill" or (~np.isfinite(gl_sc)).any():
            from pipeline.iceberg import scorer as iceberg_scorer

            ib_out, _ = iceberg_scorer.score_shortlist(
                opts["iceberg_checkpoint"],
                spectra_path,
                list(molecules),
                vmol,
                short_all,
                vsmiles,
                mode=ib_mode,
                glacier_scores=gl_sc,
                instrument=opts.get("iceberg_instrument", "timsTOF"),
                metric=opts.get("iceberg_metric", "hybrid"),
                entropy_weight=float(opts.get("iceberg_entropy_weight", 0.5)),
                energy_match=bool(opts.get("iceberg_energy_match", False)),
                null_energy=opts.get("iceberg_null_energy", "35ev"),
                max_nodes=int(opts.get("iceberg_max_nodes", 100)),
                simulations=[],
                cache=None,
                threads=threads,
                processes=n_proc,
                log=lambda *_: None,
            )
            ib_sc = np.asarray(ib_out, np.float64)

    # 5. Pure zero-prior spectral score `sp_v`
    if combiner_v2_cfg is not None and comb_offsets is not None:
        sp_v = _compute_virtual_combiner_sp(
            vmol, rk_v, gl_sc, fl1_sc, fl2_sc, ib_sc, combiner_v2_cfg, comb_offsets
        )
    else:
        b_raw = cfg.weights.get("cosine", 0.0)
        c_raw = cfg.weights.get("glacier", 0.0)
        b_w = np.asarray(b_raw, np.float64)[vmol] if np.ndim(b_raw) > 0 else float(b_raw)
        c_w = np.asarray(c_raw, np.float64)[vmol] if np.ndim(c_raw) > 0 else float(c_raw)
        sp_v = b_w * np.nan_to_num(rk_v, nan=0.0) + np.where(np.isfinite(gl_sc), c_w * gl_sc, 0.0)
        if not np.isfinite(rk_v).any() and not np.isfinite(gl_sc).any():
            sp_v = np.full(n_v, np.nan, np.float64)
    sp_arr = np.asarray(sp_v, np.float64)
    if return_details:
        cp = cos_parts_out or []
        details = {
            "rk_v": np.asarray(rk_v, np.float64),
            "glacier_v2": np.asarray(gl_sc, np.float64),
            "flare_v1": np.asarray(fl1_sc, np.float64),
            "flare_v2": np.asarray(fl2_sc, np.float64),
            "iceberg_bf": np.asarray(ib_sc, np.float64),
            "cos_A_ema": np.asarray(cp[0], np.float64) if len(cp) >= 1 else np.asarray(rk_v, np.float64),
            "cos_B_ema": np.asarray(cp[1], np.float64) if len(cp) >= 2 else np.asarray(rk_v, np.float64),
            "cos_sim67": np.asarray(cp[2], np.float64) if len(cp) >= 3 else np.asarray(rk_v, np.float64),
            "cos_final30B": np.asarray(cp[3], np.float64) if len(cp) >= 4 else np.asarray(rk_v, np.float64),
        }
        return sp_arr, gl_sc, details
    return sp_arr, gl_sc


def apply_virtual_np_post_stage(
    *,
    ranked: pa.Table,
    mt: pa.Table,
    molecules: list[str],
    mol: np.ndarray,
    keys,
    col: Mapping[str, np.ndarray],
    kept: np.ndarray,
    s: Mapping[str, Any],
    term: np.ndarray,
    short: np.ndarray | None,
    spec: Mapping[str, Any],
    spectra_path: Path,
    c_record: Mapping[str, Any],
    cfg: combiner.Configuration,
    opts: Mapping[str, Any],
    reference,
    mode_hide,
    ranker,
    glacier,
    combiner_v2_cfg: Mapping[str, Any] | None,
    cv2_new_sp_short: np.ndarray | None,
    per_ckpt_cos: Mapping[str, Any] | None,
    raw_ranker_cos_before_flare: np.ndarray | None,
    raw_glacier_before_iceberg: np.ndarray | None,
    raw_fl_v1_short: np.ndarray | None,
    raw_fl_v2_short: np.ndarray | None,
    raw_ice_short: np.ndarray | None,
    eff_neg_null_energy: str,
    keep: int,
    threads: int | None = None,
    processes: int | None = None,
    index_path: str | Path | None = None,
    virtual_scorer_fn=None,
    log=print,
) -> tuple[pa.Table, pa.Table, dict[str, Any]]:
    """Run Track 2A grounded virtual natural products post-stage and inject admitted candidates into `ranked` & `mt`.

    Enforces:
      - Zero leakage: honors `mode_hide` (`hidden` + `excluded_parent_keys_by_mol`) and `known_keys_by_mol`.
      - Zero harm: `AdmissionPolicy(..., protect_library_hits=True)` leaves ranks `1..min_place-1` and all
        library-promoted hits unconditionally untouched.
      - Exact schema compatibility with `RANKED_SCHEMA`, `MOLECULE_SCHEMA`, and `pipeline/submission.py`.
    """
    from pipeline.isomer_rank.fusion import MAX_GUESSES, MOLECULE_SCHEMA, RANKED_SCHEMA

    t0 = time.time()
    policy = AdmissionPolicy(
        kmax=int(opts["virtual_np_kmax"]),
        min_place=int(opts["virtual_np_min_place"]),
        min_admit_modcos=float(opts["virtual_np_min_admit_modcos"]),
        min_admit_matched=DEFAULT_MIN_MATCHED_PEAKS,
        min_sp_vs_known_top=float(opts["virtual_np_min_sp_vs_known_top"]),
        sp_slot_margin=float(opts["virtual_np_sp_slot_margin"]),
        modcos_tier_weight=float(opts["virtual_np_modcos_tier_weight"]),
        protect_library_hits=True,
    )
    policy.validate()
    device = _detect_runtime_device()
    n_mol = len(molecules)

    def _telemetry(
        n_mols_with_parents: int = 0,
        n_virtual_generated: int = 0,
        n_virtual_scored: int = 0,
        n_virtual_admitted: int = 0,
    ) -> dict[str, Any]:
        return {
            "enabled": True,
            "kmax": policy.kmax,
            "min_place": policy.min_place,
            "min_admit_modcos": policy.min_admit_modcos,
            "sp_slot_margin": policy.sp_slot_margin,
            "min_sp_vs_known_top": policy.min_sp_vs_known_top,
            "modcos_tier_weight": policy.modcos_tier_weight,
            "n_mols_with_parents": int(n_mols_with_parents),
            "n_virtual_generated": int(n_virtual_generated),
            "n_virtual_scored": int(n_virtual_scored),
            "n_virtual_admitted": int(n_virtual_admitted),
            "mean_admitted_per_mol": round(float(n_virtual_admitted) / max(1, n_mol), 6),
            "seconds": round(time.time() - t0, 2),
            "device": device,
        }

    if reference is None or n_mol == 0:
        return ranked, mt, _telemetry()

    ref = reference if isinstance(reference, Reference) else Reference(reference)
    idx_meta = c_record.get("index")
    resolved_idx_path = (
        Path(index_path)
        if index_path is not None
        else (Path(idx_meta["path"]) if isinstance(idx_meta, dict) and idx_meta.get("path") else INDEX_DIR)
    )
    idx = Index(resolved_idx_path)
    parent_index = RefParentIndex(idx, ref, np_only=False)

    # Zero-leakage hiding: exact spectrum-level `hidden` + `excluded_parent_keys_by_mol`
    hidden = None
    excluded_parent_keys_by_mol: dict[str, set[str]] = {}
    if mode_hide is not None:
        hidden, _ = read_hide(mode_hide, molecules, ref)
        if hidden is not None and len(hidden) > 0:
            hm = hidden // ref.n
            hr = hidden % ref.n
            h_kidx = ref.spectrum_key[hr]
            for mi_h, ki_h in zip(hm.tolist(), h_kidx.tolist()):
                mid_h = molecules[mi_h]
                k_val = ref.keys[ki_h]
                k_str = k_val.decode("ascii") if isinstance(k_val, (bytes, np.bytes_)) else str(k_val)
                excluded_parent_keys_by_mol.setdefault(mid_h, set()).add(k_str)

    # Known candidate keys & top-2 formulas per molecule (by formula_rank)
    keys_list = keys.to_pylist()
    fkeys = np.asarray(col["formula_key"], np.uint64)
    franks = np.asarray(col["formula_rank"], np.int64)
    order_m = np.argsort(mol, kind="mergesort")
    sorted_m = mol[order_m]
    starts_m = np.searchsorted(sorted_m, np.arange(n_mol))
    ends_m = np.r_[starts_m[1:], len(order_m)]

    known_keys_by_mol: dict[str, set[str]] = {}
    top_formulas: dict[str, list[int]] = {}
    mol_fkey_to_frank: dict[tuple[str, int], int] = {}
    for mi, mid in enumerate(molecules):
        rows_m = order_m[starts_m[mi] : ends_m[mi]]
        known_keys_by_mol[mid] = {str(keys_list[r]) for r in rows_m}
        if len(rows_m) == 0:
            top_formulas[mid] = []
            continue
        o_fr = np.argsort(franks[rows_m], kind="mergesort")
        seen_f: list[int] = []
        for r in rows_m[o_fr]:
            fk = int(fkeys[r])
            fr_val = int(franks[r])
            if (mid, fk) not in mol_fkey_to_frank:
                mol_fkey_to_frank[(mid, fk)] = fr_val
            if fk not in seen_f:
                seen_f.append(fk)
                if len(seen_f) >= 2:
                    break
        top_formulas[mid] = seen_f

    parents_by_mol, pstats = find_grounded_parents(
        molecules,
        top_formulas,
        spec,
        ref,
        parent_index,
        hidden=hidden,
        excluded_parent_keys_by_mol=excluded_parent_keys_by_mol or None,
        max_parents_per_mol=DEFAULT_MAX_PARENTS_PER_MOL,
        min_modcos=policy.min_admit_modcos,
        min_matched_peaks=policy.min_admit_matched,
    )
    n_mols_with_parents = int(pstats.get("molecules_with_grounded_parent", 0))
    if n_mols_with_parents == 0:
        tel = _telemetry(n_mols_with_parents=0)
        log(f"  Track 2A virtual NPs: 0/{n_mol} molecules with grounded parents >= {policy.min_admit_modcos} ({tel['seconds']} s)")
        return ranked, mt, tel

    virts_by_mol, _ = generate_grounded_virtual_candidates(
        parents_by_mol,
        idx,
        deleted_keys_by_mol=None,
        max_virtual_per_mol=10,
        processes=processes,
    )

    # Filter out any virtual key already present in the molecule's known candidates (defense in depth)
    flat_virts: list[dict[str, Any]] = []
    for mid in molecules:
        known_set = known_keys_by_mol.get(mid, set())
        for vr in virts_by_mol.get(mid, ()):
            if str(vr["key"]) in known_set:
                continue
            flat_virts.append(vr)

    n_virtual_generated = len(flat_virts)
    if n_virtual_generated == 0:
        tel = _telemetry(n_mols_with_parents=n_mols_with_parents, n_virtual_generated=0)
        log(f"  Track 2A virtual NPs: {n_mols_with_parents} parent mols, 0 novel virtual candidates ({tel['seconds']} s)")
        return ranked, mt, tel

    # Calibration stats from known candidates
    rk_stats = None
    if per_ckpt_cos is not None and "__ordered__" in per_ckpt_cos:
        rk_stats = _compute_runtime_rk_stats(per_ckpt_cos["__ordered__"], mol, n_mol)
    comb_offsets = None
    if combiner_v2_cfg is not None and short is not None and cv2_new_sp_short is not None:
        rk_ref_all = raw_ranker_cos_before_flare if raw_ranker_cos_before_flare is not None else np.zeros(len(mol), np.float64)
        comb_offsets = _compute_runtime_comb_offsets(
            combiner_v2_cfg,
            mol,
            short,
            n_mol,
            cv2_new_sp_short,
            rk_ref_all,
            raw_glacier_before_iceberg,
            raw_fl_v1_short,
            raw_fl_v2_short,
            raw_ice_short,
        )

    # Score novel virtual candidates
    if virtual_scorer_fn is not None:
        sp_v, gl_v = virtual_scorer_fn(flat_virts, rk_stats=rk_stats, comb_offsets=comb_offsets)
        sp_v = np.asarray(sp_v, np.float64)
        gl_v = np.asarray(gl_v, np.float64)
    else:
        sp_v, gl_v = _score_virtual_candidates_runtime(
            molecules=molecules,
            virt_rows=flat_virts,
            spectra_path=spectra_path,
            cfg=cfg,
            opts=opts,
            ranker=ranker,
            glacier=glacier,
            combiner_v2_cfg=combiner_v2_cfg,
            rk_stats=rk_stats,
            comb_offsets=comb_offsets,
            eff_neg_null_energy=eff_neg_null_energy,
            threads=threads,
            processes=processes,
            log=log,
        )
    n_virtual_scored = int(np.isfinite(sp_v).sum())

    # Group scored virtual rows by molecule
    vrows_by_mol: dict[str, list[dict[str, Any]]] = {}
    for vr, sv, gv in zip(flat_virts, sp_v.tolist(), gl_v.tolist()):
        mid = str(vr["molecule_id"])
        vrows_by_mol.setdefault(mid, []).append({**vr, "sp_v": float(sv), "glacier_v2": float(gv)})

    # Pure zero-prior spectral score for known candidates (exact combiner_v2 sp on shortlist)
    known_sp_all = (
        np.nan_to_num(np.asarray(s["spectral"], np.float64), nan=0.0)
        if s.get("spectral") is not None
        else np.zeros(len(mol), np.float64)
    )
    if combiner_v2_cfg is not None and short is not None and cv2_new_sp_short is not None:
        known_sp_all = known_sp_all.copy()
        known_sp_all[short] = cv2_new_sp_short
    else:
        known_sp_all = known_sp_all + np.nan_to_num(np.asarray(term, np.float64), nan=0.0)

    # Map ranked table rows by molecule_id (preserving exact order)
    kept_sp = known_sp_all[kept]
    ranked_cols = {name: ranked.column(name).to_pylist() for name in RANKED_SCHEMA.names}
    n_ranked = ranked.num_rows
    mol_to_ridx: dict[str, list[int]] = {}
    for ri, mid in enumerate(ranked_cols["molecule_id"]):
        mol_to_ridx.setdefault(mid, []).append(ri)

    top_k_window = min(MAX_GUESSES, int(keep))
    out_cols: dict[str, list[Any]] = {name: [] for name in RANKED_SCHEMA.names}
    n_virtual_admitted = 0
    new_n_written: dict[str, int] = {}

    for mid in molecules:
        ridxs = mol_to_ridx.get(mid, [])
        vrows_m = vrows_by_mol.get(mid, [])
        if not vrows_m:
            for ri in ridxs:
                for name in RANKED_SCHEMA.names:
                    out_cols[name].append(ranked_cols[name][ri])
            new_n_written[mid] = len(ridxs)
            continue

        known_keys_m = [ranked_cols["key"][ri] for ri in ridxs]
        known_sp_m = np.array([kept_sp[ri] for ri in ridxs], dtype=np.float64)
        known_is_lib_m = np.array([bool(ranked_cols["promoted"][ri]) for ri in ridxs], dtype=bool)

        admitted = admit_virtual_candidates(
            known_keys_m,
            known_sp_m,
            known_is_lib_m,
            vrows_m,
            policy,
            top_k=top_k_window,
        )
        v_in_admitted = sum(1 for item in admitted if item["is_generated"])
        if v_in_admitted == 0:
            for ri in ridxs:
                for name in RANKED_SCHEMA.names:
                    out_cols[name].append(ranked_cols[name][ri])
            new_n_written[mid] = len(ridxs)
            continue

        n_virtual_admitted += v_in_admitted
        key_to_ridx = {ranked_cols["key"][ri]: ri for ri in ridxs}
        key_to_vrow = {str(vr["key"]): vr for vr in vrows_m}
        used_known_keys: set[str] = set()
        rank_counter = 0

        for item in admitted:
            rank_counter += 1
            if not item["is_generated"]:
                ri = key_to_ridx[item["key"]]
                used_known_keys.add(item["key"])
                for name in RANKED_SCHEMA.names:
                    out_cols[name].append(rank_counter if name == "rank" else ranked_cols[name][ri])
            else:
                vr = key_to_vrow[item["key"]]
                fk = int(vr["formula_key"])
                fr = int(mol_fkey_to_frank.get((mid, fk), 1))
                out_cols["molecule_id"].append(mid)
                out_cols["rank"].append(rank_counter)
                out_cols["key"].append(str(vr["key"]))
                out_cols["smiles"].append(str(vr["smiles"]))
                out_cols["formula_key"].append(fk)
                out_cols["formula_rank"].append(fr)
                out_cols["score"].append(float(item["sp"]))
                out_cols["prior"].append(0.0)
                out_cols["formula"].append(0.0)
                out_cols["spectral"].append(float(item["sp"]))
                out_cols["fragment"].append(None)
                out_cols["analogue"].append(None)
                out_cols["library_cosine"].append(float("nan"))
                out_cols["library_spectra"].append(0)
                out_cols["promoted"].append(False)
                out_cols["source"].append("virtual_np_2a")
                out_cols["simulated"].append(float(vr.get("glacier_v2", float("nan"))))

        # Append any remaining known candidates after the top_k_window up to `keep`
        for ri in ridxs:
            if rank_counter >= keep:
                break
            k_str = ranked_cols["key"][ri]
            if k_str in used_known_keys:
                continue
            rank_counter += 1
            for name in RANKED_SCHEMA.names:
                out_cols[name].append(rank_counter if name == "rank" else ranked_cols[name][ri])
        new_n_written[mid] = rank_counter

    if n_virtual_admitted == 0:
        tel = _telemetry(
            n_mols_with_parents=n_mols_with_parents,
            n_virtual_generated=n_virtual_generated,
            n_virtual_scored=n_virtual_scored,
            n_virtual_admitted=0,
        )
        log(
            f"  Track 2A virtual NPs: {n_mols_with_parents} parent mols, {n_virtual_generated} generated, "
            f"{n_virtual_scored} scored, 0 admitted ({tel['seconds']} s, device={device})"
        )
        return ranked, mt, tel

    new_ranked = pa.table(
        {
            "molecule_id": pa.array(out_cols["molecule_id"], pa.string()),
            "rank": pa.array(out_cols["rank"], pa.int32()),
            "key": pa.array(out_cols["key"], pa.string()),
            "smiles": pa.array(out_cols["smiles"], pa.string()),
            "formula_key": pa.array(out_cols["formula_key"], pa.uint64()),
            "formula_rank": pa.array(out_cols["formula_rank"], pa.int32()),
            "score": pa.array(out_cols["score"], pa.float64()),
            "prior": pa.array(out_cols["prior"], pa.float64()),
            "formula": pa.array(out_cols["formula"], pa.float64()),
            "spectral": pa.array(out_cols["spectral"], pa.float64(), from_pandas=True),
            "fragment": pa.array(out_cols["fragment"], pa.float64(), from_pandas=True),
            "analogue": pa.array(out_cols["analogue"], pa.float64(), from_pandas=True),
            "library_cosine": pa.array(out_cols["library_cosine"], pa.float64(), from_pandas=True),
            "library_spectra": pa.array(out_cols["library_spectra"], pa.int32()),
            "promoted": pa.array(out_cols["promoted"], pa.bool_()),
            "source": pa.array(out_cols["source"], pa.string()),
            "simulated": pa.array(out_cols["simulated"], pa.float64(), from_pandas=True),
        },
        schema=RANKED_SCHEMA,
    )
    if new_ranked.column("smiles").null_count:
        raise RuntimeError("a kept or virtual candidate has no SMILES")

    mt_rows = mt.to_pylist()
    for row in mt_rows:
        nw = new_n_written.get(row["molecule_id"], 0)
        if nw > 0:
            row["status"] = "ranked"
            row["n_guesses"] = int(min(nw, MAX_GUESSES))
    new_mt = pa.Table.from_pylist(mt_rows, schema=MOLECULE_SCHEMA)

    tel = _telemetry(
        n_mols_with_parents=n_mols_with_parents,
        n_virtual_generated=n_virtual_generated,
        n_virtual_scored=n_virtual_scored,
        n_virtual_admitted=n_virtual_admitted,
    )
    log(
        f"  Track 2A virtual NPs: {n_mols_with_parents} parent mols, {n_virtual_generated} generated, "
        f"{n_virtual_scored} scored, {n_virtual_admitted} admitted (mean {tel['mean_admitted_per_mol']:.4f}/mol) "
        f"in {tel['seconds']} s (device={device})"
    )
    return new_ranked, new_mt, tel


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Track 2A Grounded Virtual NP dev04 LAO evaluation.")
    ap.add_argument("--out", type=Path, default=OUT / "track2a_virtual_np")
    ap.add_argument("--tier", choices=("fast", "dev04"), default="dev04")
    ap.add_argument("--modes", default="noref,twins")
    ap.add_argument("--kmax", type=int, default=1)
    ap.add_argument("--min-place", type=int, default=4)
    ap.add_argument("--min-admit-modcos", type=float, default=0.65)
    ap.add_argument("--min-admit-matched", type=int, default=2)
    ap.add_argument("--min-sp-vs-known-top", type=float, default=-2.0)
    ap.add_argument("--sp-slot-margin", type=float, default=1.0)
    ap.add_argument("--modcos-tier-weight", type=float, default=6.0)
    ap.add_argument("--min-gen-modcos", type=float, default=0.58)
    ap.add_argument("--max-score-per-mol", type=int, default=4)
    ap.add_argument("--processes", type=int, default=16)
    args = ap.parse_args(argv)

    policy = AdmissionPolicy(
        kmax=args.kmax,
        min_place=args.min_place,
        min_admit_modcos=args.min_admit_modcos,
        min_admit_matched=args.min_admit_matched,
        min_sp_vs_known_top=args.min_sp_vs_known_top,
        sp_slot_margin=args.sp_slot_margin,
        modcos_tier_weight=args.modcos_tier_weight,
    )
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    stats = run_dev04_lao(
        args.out,
        tier=args.tier,
        modes=modes,
        policy=policy,
        min_gen_modcos=args.min_gen_modcos,
        max_score_per_mol=args.max_score_per_mol,
        processes=args.processes,
    )
    print(json.dumps({"out": str(args.out), "total_elapsed_s": stats["total_elapsed_s"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
