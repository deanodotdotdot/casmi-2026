"""Wave 14-1 T12 (E15): MCS-Masked Non-Core Atom-to-Peak MaxSim & Reliability-Weighted FP5286 Diff Judge.

Runs:
  1. Computes leak-free `r_bits` (5,286 OOF bit PR-AUCs) on the exact 512 held-out validation molecules
     of `build/w13_unified_timstof_pack/` (verifying 0 overlap with `dev04`, `collect_banned_keys()`,
     and `legacy-pipeline/benchmark/frozen/final_slice_t1.txt`).
  2. Captures frozen `wave_d_s4_t1a_v2_t1c` (+ optional `W13-C1` 0.015/0.25) base scores on `dev04_cube`.
  3. Triggers Top-M=5 same-formula close-isomer pairs (Morgan-2048 Tanimoto >= 0.50, <= 10 pairs/mol),
     benchmarks exact ms/mol runtime (MCS + scoring), and verifies full-molecule parity against
     shipped `FLARE v2` and `W13-C1` caches.
  4. Runs Mandatory Fast Kill-Test & Anti-Shortcut Control:
     - Pairwise win-rate on beaten Rank-2/3 close-isomer pairs (true at Rank 2/3 behind a T >= 0.50 rival).
     - 5-seed Query-Spectrum Permutation Control (permuting spectra across triggered molecules with
       candidate structures & MCS masks fixed; requires mean delta <= +0.0002).
  5. If kill-test PASSES: runs strict 5-fold nested OOF evaluation on `dev04_cube` (`np_cho`, `np_0_4`,
     `enveda_0_4`, `timsbench`, `dev_pubchem_only` across `nolib`/`noref`/`twins`) with exact 0% prior
     shrinkage (`stdR == 1.000000`) and `w >= 0`.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(6)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
import torch

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
from pipeline.isomer_rank import mcs_diff_judge as MDJ
from pipeline.isomer_rank import stage as rank_stage
from pipeline.paths import INPUTS, OUT
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c
from pipeline.subformula_ranker.data import (
    HardNegativeIndex,
    build_w13c1_banned_ik14s,
    encode_adduct_id,
    encode_energy_vec,
    encode_polarity_id,
    filter_simulable_smiles,
)
from pipeline.subformula_ranker.fp_targets import FP_TOTAL_BITS, compute_fp_5286
from pipeline.subformula_ranker.scorer import apply_variance_locked_blend, parse_collision_energy
from pipeline.subformula_ranker.tokenizer import tokenize_spectrum

OUT_DIR = Path(__file__).resolve().parent
R_BITS_CACHE = OUT / "w14_t12_r_bits_val512_exact_oof.json"
PAIR_CACHE = OUT / "w14_t12_top5_pairs.parquet"

W13C1_SEED = 20261204
W13C1_VAL_SIZE = 512
W13C1_SHIPPED_WEIGHT = 0.015
W13C1_SHIPPED_H1_FRAC = 0.25


def _load_final_slice_keys() -> set[str]:
    p = ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "final_slice_t1.txt"
    keys: set[str] = set()
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            keys.add(s)
            if len(s) >= 14:
                keys.add(s[:14])
    return keys


def compute_leak_free_r_bits(encoder: MDJ.McsDiffJudgeEncoder) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute leak-free 5,286-bit OOF PR-AUC strictly on the 512 held-out validation molecules
    of `build/w13_unified_timstof_pack/`, verifying ZERO overlap with `dev04`, `collect_banned_keys()`,
    and `final_slice_t1.txt`.
    """
    if R_BITS_CACHE.is_file():
        data = json.loads(R_BITS_CACHE.read_text(encoding="utf-8"))
        r_bits = np.asarray(data["r_bits"], dtype=np.float64)
        if r_bits.shape == (FP_TOTAL_BITS,):
            print(f"[r_bits] Loaded cached leak-free r_bits from {R_BITS_CACHE} (active={int((r_bits > 0).sum())}/{FP_TOTAL_BITS})")
            return r_bits, data["provenance"]

    t0 = time.monotonic()
    pack_dir = INPUTS / "w13_unified_timstof_pack"
    mols_tbl = pq.read_table(pack_dir / "molecules.parquet", columns=["mol_idx", "smiles", "ik14", "formula_str"])
    smiles_all = mols_tbl["smiles"].to_pylist()
    ik14_all = mols_tbl["ik14"].to_pylist()
    formula_all = mols_tbl["formula_str"].to_pylist()
    n_mols = len(smiles_all)

    # Anti-leakage verification sets (ZERO CASMI reads)
    dev_mols = pd.read_parquet(INPUTS / "dev04_cube" / "molecules.parquet")
    dev_ik14 = {str(k)[:14] for k in dev_mols["inchikey14"].dropna().astype(str).tolist()} if "inchikey14" in dev_mols.columns else set()
    if "key" in dev_mols.columns:
        dev_ik14 |= {str(k)[:14] for k in dev_mols["key"].dropna().astype(str).tolist()}
    banned_keys, _ = collect_banned_keys()
    banned_ik14 = {str(k)[:14] for k in banned_keys if k}
    final_slice = _load_final_slice_keys()
    all_forbidden_ik14 = dev_ik14 | banned_ik14 | {k[:14] for k in final_slice}

    # Reproduce EXACT held-out validation split from `pipeline/subformula_ranker/data.py:345-406`:
    # Filter unsimulable + banned molecules BEFORE `np.unique(real_mid)` and inside `HardNegativeIndex`!
    w13_banned_ik14, _ = build_w13c1_banned_ik14s()
    hn_path = pack_dir / "formula_hard_negatives_tanimoto_v2_csr.npz"
    if not hn_path.is_file():
        hn_path = pack_dir / "formula_hard_negatives_csr.npz"
    hard_negs = HardNegativeIndex(hn_path)

    real_tbl = pq.read_table(
        pack_dir / "real_spectra.parquet",
        columns=["mol_idx", "adduct", "precursor_mz", "ce_ev", "is_stepped_ce", "mz", "inten"],
    )
    real_mid = real_tbl["mol_idx"].to_numpy(zero_copy_only=False)

    # Exact simulable + unbanned check on all unique real-spectrum molecules BEFORE permutation
    uniq_real_raw = np.unique(real_mid)
    sim_real = filter_simulable_smiles([str(smiles_all[int(m)] or "") for m in uniq_real_raw], max_workers=4)
    keep_real_mols = [
        int(m)
        for m, ok in zip(uniq_real_raw, sim_real)
        if bool(ok) and (str(ik14_all[int(m)] or "")[:14] not in w13_banned_ik14)
    ]
    uniq_real_mols = np.asarray(keep_real_mols, dtype=real_mid.dtype)
    n_dropped_real_mols = int(len(uniq_real_raw) - len(uniq_real_mols))

    rng_val = np.random.default_rng(W13C1_SEED + 99991)
    perm = rng_val.permutation(uniq_real_mols)
    val_mols: list[int] = []
    sim_cache: dict[int, bool] = {}

    def _is_valid_mol(idx: int) -> bool:
        if idx not in sim_cache:
            ik = str(ik14_all[idx] or "")[:14]
            if ik in w13_banned_ik14:
                sim_cache[idx] = False
            else:
                from pipeline.flare.graph_data import _parse_simulable_mol
                sim_cache[idx] = _parse_simulable_mol(str(smiles_all[idx] or ""), strip_stereo=False) is not None
        return sim_cache[idx]

    for m in perm:
        mi = int(m)
        row = hard_negs.mol_to_row.get(mi)
        if row is None:
            continue
        s0, s1 = int(hard_negs.indptr[row]), int(hard_negs.indptr[row + 1])
        if s1 - s0 < 2:
            continue
        valid_hn_cnt = 0
        for c in hard_negs.mol_indices[s0:s1]:
            if _is_valid_mol(int(c)):
                valid_hn_cnt += 1
                if valid_hn_cnt >= 2:
                    break
        if valid_hn_cnt < 2:
            continue
        val_mols.append(mi)
        if len(val_mols) >= W13C1_VAL_SIZE:
            break

    val_set = set(val_mols)
    # Explicit leak check
    val_ik14s = {str(ik14_all[m] or "")[:14] for m in val_mols}
    ov_dev = len(val_ik14s & dev_ik14)
    ov_ban = len(val_ik14s & banned_ik14)
    ov_fin = len(val_ik14s & {k[:14] for k in final_slice})
    assert ov_dev == 0 and ov_ban == 0 and ov_fin == 0, f"Leak detected: dev={ov_dev}, ban={ov_ban}, fin={ov_fin}"

    # Collect all real spectra for those 512 held-out molecules
    val_rows = np.flatnonzero(np.isin(real_mid, val_mols))
    sub_tbl = real_tbl.take(val_rows)
    sub_mid = sub_tbl["mol_idx"].to_numpy(zero_copy_only=False)
    sub_add = sub_tbl["adduct"].to_pylist()
    sub_pmz = sub_tbl["precursor_mz"].to_numpy(zero_copy_only=False)
    sub_ce = sub_tbl["ce_ev"].to_numpy(zero_copy_only=False)
    sub_stp = sub_tbl["is_stepped_ce"].to_numpy(zero_copy_only=False)
    sub_mz = sub_tbl["mz"].to_pylist()
    sub_it = sub_tbl["inten"].to_pylist()

    mol_spectra: dict[int, list[dict[str, Any]]] = {}
    mol_formulas: dict[int, str] = {}
    for i in range(len(sub_mid)):
        mi = int(sub_mid[i])
        mol_formulas[mi] = str(formula_all[mi] or "")
        mol_spectra.setdefault(mi, []).append({
            "mzs": np.asarray(sub_mz[i], dtype=np.float32),
            "intensities": np.asarray(sub_it[i], dtype=np.float32),
            "precursor_mz": float(sub_pmz[i]),
            "adduct": str(sub_add[i]),
            "collision_energy_ev": float(sub_ce[i]) if not bool(sub_stp[i]) else [float(sub_ce[i]), float(sub_ce[i])],
        })

    spec_enc = encoder.encode_w13c1_spectra(mol_spectra, mol_formulas, val_set)

    y_true_list: list[np.ndarray] = []
    y_logit_list: list[np.ndarray] = []
    for mi in val_mols:
        if mi not in spec_enc:
            continue
        y_true_list.append(compute_fp_5286(str(smiles_all[mi])))
        y_logit_list.append(spec_enc[mi]["mean_fp_logits"])

    y_true = np.stack(y_true_list, axis=0)
    y_logit = np.stack(y_logit_list, axis=0)
    r_bits = MDJ.compute_bit_pr_auc(y_true, y_logit)

    elapsed = round(time.monotonic() - t0, 2)
    prov = {
        "source": "build/w13_unified_timstof_pack",
        "seed": W13C1_SEED,
        "n_val_mols": len(y_true_list),
        "n_val_spectra": int(len(val_rows)),
        "overlap_dev04": ov_dev,
        "overlap_banned_keys": ov_ban,
        "overlap_final_slice_t1": ov_fin,
        "casmi_files_read": 0,
        "active_bits": int((r_bits > 0.0).sum()),
        "mean_r_bits_active": round(float(r_bits[r_bits > 0.0].mean()), 6) if (r_bits > 0.0).any() else 0.0,
        "median_r_bits_active": round(float(np.median(r_bits[r_bits > 0.0])), 6) if (r_bits > 0.0).any() else 0.0,
        "elapsed_sec": elapsed,
    }
    R_BITS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    R_BITS_CACHE.write_text(json.dumps({"provenance": prov, "r_bits": r_bits.tolist()}), encoding="utf-8")
    print(
        f"[r_bits] Computed leak-free r_bits on {len(y_true_list)} held-out val mols "
        f"({len(val_rows)} spectra, 0 leaks) in {elapsed}s: "
        f"active={prov['active_bits']}/{FP_TOTAL_BITS}, mean_active={prov['mean_r_bits_active']:.4f}"
    )
    return r_bits, prov


def capture_base_with_w13c1(
    cube_dir: Path,
    *,
    include_w13c1: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame], dict[str, dict[str, Any]], pd.DataFrame]:
    """Capture frozen `wave_d_s4_t1a_v2_t1c` (+ shipped `W13-C1` 0.015/0.25 if `include_w13c1=True`)."""
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    needed = J.needed_channels_for_spec(spec)
    _, molecules, base, channels = DC.load_cube(cube_dir, channels=needed)

    w13_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if include_w13c1:
        w13_df = pd.read_parquet(
            INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet",
            columns=["dataset", "molecule_id", "key", "orig_row", "z_h2", "z_h1_bce"],
        )
        assert len(w13_df) == len(base)
        for ds in DC.DEV_DATASETS:
            mask = (base["dataset"].astype(str).to_numpy() == ds)
            w13_map[ds] = (
                w13_df["z_h2"].to_numpy(np.float64)[mask],
                w13_df["z_h1_bce"].to_numpy(np.float64)[mask],
            )

    captured: dict[str, dict[str, Any]] = {}

    def _hook(ds: str, ctx: dict[str, Any]):
        tot, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
        mode = str(ctx["mode"])
        cand = ctx["candidates"]
        if include_w13c1 and ds in w13_map:
            zh2, zh1 = w13_map[ds]
            sl_mask = cand["in_shortlist"].to_numpy(dtype=bool)
            if sl_mask.any():
                mids = cand["molecule_id"].astype(str).to_numpy()
                uniq_m = sorted(set(mids.tolist()))
                mp = {m: i for i, m in enumerate(uniq_m)}
                mol_sl = np.array([mp[m] for m in mids[sl_mask]], dtype=np.int64)
                prior_sl = np.nan_to_num(cand["prior"].to_numpy(np.float64)[sl_mask], nan=0.0)
                formula_sl = np.nan_to_num(cand["formula_llr_legacy"].to_numpy(np.float64)[sl_mask], nan=0.0)
                sp_base = tot[sl_mask] - prior_sl - formula_sl
                sp_new, _ = apply_variance_locked_blend(
                    sp_base,
                    zh2[sl_mask],
                    zh1[sl_mask],
                    mol_sl,
                    len(uniq_m),
                    weight=W13C1_SHIPPED_WEIGHT,
                    h1_frac=W13C1_SHIPPED_H1_FRAC,
                )
                tot = tot.copy()
                tot[sl_mask] = tot[sl_mask] + (sp_new - sp_base)
        captured.setdefault(ds, {})[mode] = {
            "tot": tot.copy(),
            "lib_sim": None if lib_v is None else lib_v.copy(),
            "lib_cut": cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v,
        }
        return tot, lib_v, cut_v

    base_metrics = J.score_arrangement_on_cube(
        molecules, base, channels, spec, tier="dev04", hook=_hook, cube_dir=cube_dir
    )
    return molecules, base, channels, captured, base_metrics


def evaluate_delta_vs_base(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    captured: dict[str, dict[str, Any]],
    base_metrics: pd.DataFrame,
    delta_full: np.ndarray,
    *,
    modes: tuple[str, ...] = ("noref", "twins", "nolib"),
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    ds_col = base["dataset"].astype(str).to_numpy()
    results: dict[str, dict[str, float]] = {f"{k}_{m}": {} for m in modes for k in ("place", "rr")}

    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        if len(ds_idx) == 0:
            continue
        sub = base.iloc[ds_idx]
        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
        n_mol = len(mols)
        frank = sub["formula_rank"].to_numpy(np.int64)
        is_ans = sub["is_answer"].to_numpy(dtype=bool)
        d_ds = delta_full[ds_idx]

        for mode in modes:
            cap = captured[ds][mode]
            tot_new = cap["tot"] + d_ds
            pl, rr = J._eval_mrr_fast(mol_arr, n_mol, tot_new, frank, is_ans, cap["lib_sim"], cap["lib_cut"])
            for i, m in enumerate(mols):
                results[f"place_{mode}"][m] = float(pl[i])
                results[f"rr_{mode}"][m] = float(rr[i])

    cand_df = molecules.copy()
    mids = cand_df["molecule_id"].astype(str).tolist()
    for col, mp_col in results.items():
        cand_df[col] = [mp_col.get(m, 0.0 if col.startswith("rr_") else np.nan) for m in mids]

    summary = J.compare_per_molecule(molecules, base_metrics, cand_df, tier="dev04", modes=modes, n_boot=J.BOOT)
    return summary, cand_df


def build_varlocked_delta(
    base: pd.DataFrame,
    captured: dict[str, dict[str, Any]],
    raw_offsets_full: np.ndarray,
    weight: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply exact per-molecule variance lock (`stdR == 1.000000`) to `raw_offsets_full` on shortlisted rows."""
    n = len(base)
    delta_full = np.zeros(n, dtype=np.float64)
    if weight == 0.0 or not np.any(raw_offsets_full != 0.0):
        return delta_full, {"molecules_blended": 0, "mean_std_ratio": 1.0, "max_abs_std_ratio_err": 0.0}

    ds_col = base["dataset"].astype(str).to_numpy()
    sl_col = base["in_shortlist"].to_numpy(dtype=bool)
    prior_col = np.nan_to_num(base["prior"].to_numpy(np.float64), nan=0.0)
    form_col = np.nan_to_num(base["formula_llr_legacy"].to_numpy(np.float64), nan=0.0)

    total_blended = 0
    max_err = 0.0
    ratios: list[float] = []
    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        if len(ds_idx) == 0:
            continue
        sl_local = np.flatnonzero(sl_col[ds_idx])
        if len(sl_local) == 0:
            continue
        glob_sl = ds_idx[sl_local]
        off_sl = raw_offsets_full[glob_sl]
        if not np.any(off_sl != 0.0):
            continue
        mids_sl = base["molecule_id"].astype(str).to_numpy()[glob_sl]
        uniq_m = sorted(set(mids_sl.tolist()))
        mp = {m: i for i, m in enumerate(uniq_m)}
        mol_sl = np.array([mp[m] for m in mids_sl], dtype=np.int64)

        tot_base_sl = captured[ds]["noref"]["tot"][sl_local]
        sp_base_sl = tot_base_sl - prior_col[glob_sl] - form_col[glob_sl]
        sp_new_sl, st = MDJ.apply_variance_locked_topm_offsets(
            sp_base_sl, off_sl, mol_sl, len(uniq_m), weight=weight
        )
        delta_full[glob_sl] = sp_new_sl - sp_base_sl
        total_blended += int(st["molecules_blended"])
        max_err = max(max_err, float(st["max_abs_std_ratio_err"]))
        if st["molecules_blended"] > 0:
            ratios.append(float(st["mean_std_ratio"]))

    return delta_full, {
        "molecules_blended": total_blended,
        "mean_std_ratio": round(float(np.mean(ratios)) if ratios else 1.0, 8),
        "max_abs_std_ratio_err": round(max_err, 10),
    }


def main() -> None:
    t_start = time.monotonic()
    cube_dir = INPUTS / "dev04_cube"
    print("=== Wave 14-1 T12 (E15): MCS-Masked Non-Core MaxSim & Reliability-Weighted FP5286 Diff Judge ===")

    # 1. Load encoder (FLARE v2 + W13-C1 v2, strip_stereo=False)
    flare_ckpt = INPUTS / "flare" / "flare_v2_ema.pt"
    w13c1_ckpt = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
    encoder = MDJ.McsDiffJudgeEncoder(flare_ckpt, w13c1_ckpt, device="cpu")
    print(f"[INIT] Loaded FLARE v2 ({flare_ckpt.name}) & W13-C1 v2 ({w13c1_ckpt.name}) on CPU")

    # 2. Compute leak-free r_bits on w13_unified_timstof_pack val512
    r_bits, r_bits_prov = compute_leak_free_r_bits(encoder)

    # 3. Capture frozen baseline on dev04_cube (wave_d_s4_t1a_v2_t1c + shipped W13-C1 0.015/0.25)
    print("[BASE] Capturing wave_d_s4_t1a_v2_t1c + W13-C1(0.015, 0.25) on dev04_cube...")
    molecules, base, channels, captured, base_metrics = capture_base_with_w13c1(cube_dir, include_w13c1=True)
    mol_meta = molecules.set_index("molecule_id").to_dict(orient="index")

    # 4. Trigger Top-M=5 close-isomer pairs (Morgan-2048 T >= 0.50, same formula, <= 10 pairs/mol)
    ds_col = base["dataset"].astype(str).to_numpy()
    sl_col = base["in_shortlist"].to_numpy(dtype=bool)
    is_ans_col = base["is_answer"].to_numpy(dtype=bool)
    smi_col = base["smiles"].astype(str).to_numpy()
    fk_col = base["formula_key"].to_numpy(np.uint64)
    mid_col = base["molecule_id"].astype(str).to_numpy()

    fp_cache: dict[str, Any] = {}
    mcs_cache: dict[tuple[str, str], Any] = {}

    t_gate_start = time.monotonic()
    triggered_mols: list[dict[str, Any]] = []
    n_total_mols = 0
    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        tot_ds = captured[ds]["noref"]["tot"]
        sl_ds = sl_col[ds_idx]
        mids_ds = mid_col[ds_idx]
        smis_ds = smi_col[ds_idx]
        fks_ds = fk_col[ds_idx]
        ans_ds = is_ans_col[ds_idx]

        # Group by molecule_id
        order = np.argsort(mids_ds, kind="mergesort")
        m_sorted = mids_ds[order]
        uniq_m, starts, counts = np.unique(m_sorted, return_index=True, return_counts=True)
        for m_id, st, cnt in zip(uniq_m, starts, counts):
            if str(mol_meta.get(str(m_id), {}).get("fold", "")) == "external_check":
                continue
            n_total_mols += 1
            loc_all = order[st : st + cnt]
            loc_sl = loc_all[sl_ds[loc_all]]
            if len(loc_sl) < 2:
                continue
            top_local, pairs = MDJ.find_top_m_close_pairs(
                tot_ds[loc_sl],
                smis_ds[loc_sl],
                fks_ds[loc_sl],
                top_m=MDJ.DEFAULT_TOP_M,
                tanimoto_threshold=MDJ.DEFAULT_TANIMOTO_THRESHOLD,
                fp_cache=fp_cache,
            )
            if not pairs:
                continue
            top_ds_rows = loc_sl[top_local]
            top_glob_rows = ds_idx[top_ds_rows]
            triggered_mols.append({
                "dataset": ds,
                "molecule_id": str(m_id),
                "top_glob_rows": top_glob_rows,
                "top_smis": [str(smi_col[r]) for r in top_glob_rows],
                "top_is_ans": [bool(is_ans_col[r]) for r in top_glob_rows],
                "pairs": pairs,
            })
    t_gate_sec = time.monotonic() - t_gate_start
    total_pairs = sum(len(x["pairs"]) for x in triggered_mols)
    uniq_trigger_smis = sorted({s for x in triggered_mols for s in x["top_smis"]})
    print(
        f"[GATE] Triggered {len(triggered_mols):,}/{n_total_mols:,} mols ({100.0*len(triggered_mols)/max(1,n_total_mols):.1f}%), "
        f"{total_pairs:,} close pairs (<=10/mol), {len(uniq_trigger_smis):,} unique SMILES in {t_gate_sec:.2f}s "
        f"({1000.0*t_gate_sec/max(1,n_total_mols):.2f} ms/mol)"
    )

    # 5. Encode all unique triggered Top-5 SMILES once (FLARE v2 + W13-C1, strip_stereo=False)
    t_enc_mol = time.monotonic()
    encoder.ensure_smiles_encoded(uniq_trigger_smis)
    t_enc_mol_sec = time.monotonic() - t_enc_mol
    print(f"[ENC-MOL] Encoded {len(uniq_trigger_smis):,} unique SMILES on FLARE v2 + W13-C1 in {t_enc_mol_sec:.1f}s")

    # 6. Encode query spectra for triggered molecules per dataset (and cache for permutation control!)
    flare_specs_by_key: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    w13c1_specs_by_key: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    t_enc_spec = time.monotonic()
    for ds in DC.DEV_DATASETS:
        ds_trig = [x for x in triggered_mols if x["dataset"] == ds]
        if not ds_trig:
            continue
        ds_idx = np.flatnonzero(ds_col == ds)
        mols_ds = sorted(set(mid_col[ds_idx].tolist()))
        mol_map = {m: i for i, m in enumerate(mols_ds)}
        active_mi = {mol_map[x["molecule_id"]] for x in ds_trig}

        sp_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        spectra = rank_stage.read_spectra(sp_path, mol_map, ranker_columns=True)

        t_ds_sp = time.monotonic()
        f_enc = encoder.encode_flare_v2_spectra(spectra, active_mi, adduct_weights_table="formate_equal")
        t_ds_f = time.monotonic() - t_ds_sp

        # Build mol_spectra + mol_formulas for W13-C1
        mol_spectra_w: dict[int, list[dict[str, Any]]] = {}
        s_off = spectra["off"]
        energies = spectra.get("energies")
        for si in range(len(spectra["mol"])):
            mi = int(spectra["mol"][si])
            if mi not in active_mi:
                continue
            a0, a1 = int(s_off[si]), int(s_off[si + 1])
            mol_spectra_w.setdefault(mi, []).append({
                "mzs": spectra["mz"][a0:a1],
                "intensities": spectra["it"][a0:a1],
                "precursor_mz": float(spectra["precursor_mz"][si]),
                "adduct": str(spectra["adduct"][si]),
                "collision_energy_ev": energies[si] if energies is not None else None,
            })
        mol_formulas_w: dict[int, str] = {}
        for x in ds_trig:
            mi = mol_map[x["molecule_id"]]
            for smi in x["top_smis"]:
                m_obj = Chem.MolFromSmiles(smi)
                if m_obj is not None:
                    mol_formulas_w[mi] = rdMolDescriptors.CalcMolFormula(m_obj)
                    break

        t_ds_w0 = time.monotonic()
        w_enc = encoder.encode_w13c1_spectra(mol_spectra_w, mol_formulas_w, active_mi)
        t_ds_w = time.monotonic() - t_ds_w0
        print(
            f"  [ENC-SPEC] {ds:28s}: {len(ds_trig):4d} mols | FLARE={t_ds_f:.1f}s, W13-C1={t_ds_w:.1f}s",
            flush=True,
        )
        for x in ds_trig:
            mi = mol_map[x["molecule_id"]]
            if mi in f_enc:
                flare_specs_by_key[(ds, x["molecule_id"])] = f_enc[mi]
            if mi in w_enc:
                w13c1_specs_by_key[(ds, x["molecule_id"])] = w_enc[mi]
    t_enc_spec_sec = time.monotonic() - t_enc_spec
    print(
        f"[ENC-SPEC] Encoded spectra for {len(flare_specs_by_key):,} FLARE v2 / {len(w13c1_specs_by_key):,} W13-C1 "
        f"triggered mols in {t_enc_spec_sec:.1f}s"
    )

    # 7. Parity check on first 50 triggered molecules (full-molecule FLARE v2 & W13-C1 H1/H2 vs shipped parquet)
    flare_ch = pd.read_parquet(INPUTS / "dev04_cube/channels/flare_v1_v2.parquet", columns=["flare_v2_score_fe"])["flare_v2_score_fe"].to_numpy(np.float64)
    w13_ch = pd.read_parquet(INPUTS / "w13c1_subformula_v2/w13c1_v2_dev04_scores.parquet", columns=["h2", "h1_bce"])
    w13_h2_ch = w13_ch["h2"].to_numpy(np.float64)
    w13_h1_ch = w13_ch["h1_bce"].to_numpy(np.float64)

    f_errs, h2_errs, h1_errs = [], [], []
    alpha_f = float(encoder.flare_model.scorer.alpha.item())
    gamma_f = float(encoder.flare_model.scorer.gamma.item())
    alpha_w = float(encoder.w13c1_model.scorer.alpha.item())
    gamma_w = float(encoder.w13c1_model.scorer.gamma.item())
    for x in triggered_mols[:50]:
        key = (x["dataset"], x["molecule_id"])
        fs = flare_specs_by_key.get(key)
        ws = w13c1_specs_by_key.get(key)
        for r_idx, smi in zip(x["top_glob_rows"], x["top_smis"]):
            if fs is not None and encoder._flare_mol_cache.get(smi) is not None and np.isfinite(flare_ch[r_idx]):
                at, gv = encoder._flare_mol_cache[smi]
                a2p = MDJ.compute_atom_to_peak_maxsim_per_atom(fs["peak_tokens"], fs["peak_mask"], at).mean(axis=1)
                # p2a
                s_n, n_p, d = fs["peak_tokens"].shape
                sim = (fs["peak_tokens"].reshape(s_n * n_p, d) @ at.T).reshape(s_n, n_p, at.shape[0])
                p2a = (sim.max(axis=-1) * fs["peak_weights"] * fs["peak_mask"]).sum(axis=-1)
                glob = fs["global_vec"] @ gv
                sc_s = alpha_f * p2a + (1.0 - alpha_f) * a2p + gamma_f * glob
                w_s = fs["spec_weights"]
                sc_f = float(np.sum(sc_s * w_s) / np.sum(w_s))
                f_errs.append(abs(sc_f - flare_ch[r_idx]))
            if ws is not None and encoder._w13c1_mol_cache.get(smi) is not None and np.isfinite(w13_h2_ch[r_idx]):
                at, gv, fp = encoder._w13c1_mol_cache[smi]
                a2p = MDJ.compute_atom_to_peak_maxsim_per_atom(ws["peak_tokens"], ws["peak_mask"], at).mean(axis=1)
                s_n, n_p, d = ws["peak_tokens"].shape
                sim = (ws["peak_tokens"].reshape(s_n * n_p, d) @ at.T).reshape(s_n, n_p, at.shape[0])
                p2a = (sim.max(axis=-1) * ws["peak_weights"] * ws["peak_mask"]).sum(axis=-1)
                glob = ws["global_vec"] @ gv
                sc_h2 = float((alpha_w * p2a + (1.0 - alpha_w) * a2p + gamma_w * glob).mean())
                sc_h1 = float(np.dot(fp.astype(np.float64), ws["mean_fp_logits"]))
                h2_errs.append(abs(sc_h2 - w13_h2_ch[r_idx]))
                h1_errs.append(abs(sc_h1 - w13_h1_ch[r_idx]))

    parity = {
        "flare_v2_max_abs_err": float(max(f_errs)) if f_errs else None,
        "w13c1_h2_max_abs_err": float(max(h2_errs)) if h2_errs else None,
        "w13c1_h1_max_abs_err": float(max(h1_errs)) if h1_errs else None,
        "n_checked_flare": len(f_errs),
        "n_checked_w13c1": len(h2_errs),
    }
    print(
        f"[PARITY] FLARE v2 max|err|={parity['flare_v2_max_abs_err']:.2e} (n={parity['n_checked_flare']}), "
        f"W13-C1 H2 max|err|={parity['w13c1_h2_max_abs_err']:.2e}, "
        f"H1 max|err|={parity['w13c1_h1_max_abs_err']:.2e} (n={parity['n_checked_w13c1']})"
    )

    # 8. Score all Top-5 close pairs + benchmark exact MCS + scoring runtime (excluding one-time neural encoding)
    t_mcs_score = time.monotonic()
    pair_rows: list[dict[str, Any]] = []
    for x in triggered_mols:
        ds = x["dataset"]
        m_id = x["molecule_id"]
        key = (ds, m_id)
        fs = flare_specs_by_key.get(key)
        ws = w13c1_specs_by_key.get(key)
        meta_m = mol_meta.get(m_id, {})
        form_m = ""
        for s_try in x["top_smis"]:
            m_obj = Chem.MolFromSmiles(s_try)
            if m_obj is not None:
                form_m = rdMolDescriptors.CalcMolFormula(m_obj)
                break
        is_cho_m = bool(form_m) and (set(re.findall(r"[A-Z][a-z]?", form_m)) <= {"C", "H", "O"})
        for pa, pb, tan in x["pairs"]:
            smi_a = x["top_smis"][pa]
            smi_b = x["top_smis"][pb]
            feats = encoder.score_close_pair(smi_a, smi_b, fs, ws, r_bits, mcs_cache=mcs_cache)
            pair_rows.append({
                "dataset": ds,
                "molecule_id": m_id,
                "fold": str(meta_m.get("fold", "")),
                "is_cho": is_cho_m,
                "pos_a": int(pa),  # 0-indexed rank in Top-5 (0 = Rank 1)
                "pos_b": int(pb),
                "row_a": int(x["top_glob_rows"][pa]),
                "row_b": int(x["top_glob_rows"][pb]),
                "is_ans_a": bool(x["top_is_ans"][pa]),
                "is_ans_b": bool(x["top_is_ans"][pb]),
                "tanimoto": float(tan),
                "smi_a": smi_a,
                "smi_b": smi_b,
                **feats,
            })
    t_mcs_score_sec = time.monotonic() - t_mcs_score
    ms_per_mol_mcs_score = 1000.0 * t_mcs_score_sec / max(1, n_total_mols)
    proj_400_sec = (t_gate_sec + t_mcs_score_sec) * (400.0 / max(1, n_total_mols))
    print(
        f"[BENCH] MCS + Non-Core + FP5286 diff scoring across {total_pairs:,} pairs / {n_total_mols:,} mols: "
        f"{t_mcs_score_sec:.2f}s ({ms_per_mol_mcs_score:.2f} ms/mol; gate+MCS+score projected 400 mols = {proj_400_sec:.3f}s)"
    )

    pair_df = pd.DataFrame(pair_rows)
    PAIR_CACHE.parent.mkdir(parents=True, exist_ok=True)
    pair_df.to_parquet(PAIR_CACHE, index=False)

    # 9. MANDATORY FAST KILL-TEST: Beaten Rank-2/3 close-isomer pairwise win-rate!
    # True answer is at pos_b in {1, 2} (Rank 2 or 3) behind rival at pos_a < pos_b (Rank 1 or 2).
    # In our pairs, pos_a < pos_b always, so beaten Rank-2/3 means `is_ans_b == True` and `pos_b in {1, 2}`!
    beaten_mask = pair_df["is_ans_b"].to_numpy(bool) & pair_df["pos_b"].isin([1, 2]).to_numpy(bool)
    beaten_df = pair_df[beaten_mask].copy()

    # Standardize each feature using std across all dev04 pairs (zero-mean antisymmetric, so divide by RMS)
    rms = {
        k: float(np.sqrt(np.mean(pair_df[k].to_numpy(np.float64) ** 2))) + 1e-12
        for k in MDJ.FEATURE_NAMES
    }

    def _win_rate(df_sub: pd.DataFrame, vals_a_minus_b: np.ndarray) -> dict[str, Any]:
        # Since true answer is `b` (pos_b in {1, 2}), true wins when `D(b, a) > 0` <=> `D(a, b) < 0`!
        n_p = len(df_sub)
        if n_p == 0:
            return {"n_pairs": 0, "n_mols": 0, "win_rate": float("nan")}
        d_true_minus_rival = -vals_a_minus_b
        wins = float(np.sum(d_true_minus_rival > 0.0) + 0.5 * np.sum(d_true_minus_rival == 0.0))
        return {
            "n_pairs": int(n_p),
            "n_mols": int(df_sub["molecule_id"].nunique()),
            "win_rate": round(wins / float(n_p), 6),
        }

    # Evaluate individual channels and equal RMS-normalized combinations
    def _eval_slice(df_s: pd.DataFrame) -> dict[str, Any]:
        f1 = df_s["mcs_noncore_flare_v2_diff"].to_numpy(np.float64)
        f2 = df_s["mcs_noncore_w13c1_h2_diff"].to_numpy(np.float64)
        f3 = df_s["rel_fp5286_diff_ll"].to_numpy(np.float64)
        comb_all3 = (f1 / rms["mcs_noncore_flare_v2_diff"] + f2 / rms["mcs_noncore_w13c1_h2_diff"] + f3 / rms["rel_fp5286_diff_ll"]) / 3.0
        comb_mcs2 = (f1 / rms["mcs_noncore_flare_v2_diff"] + f2 / rms["mcs_noncore_w13c1_h2_diff"]) / 2.0
        return {
            "mcs_noncore_flare_v2_diff": _win_rate(df_s, f1),
            "mcs_noncore_w13c1_h2_diff": _win_rate(df_s, f2),
            "rel_fp5286_diff_ll": _win_rate(df_s, f3),
            "mcs_2ch_equal": _win_rate(df_s, comb_mcs2),
            "all_3ch_equal": _win_rate(df_s, comb_all3),
        }

    is_np = beaten_df["dataset"].isin(["enveda_natural_products", "timsbench_plant_standards", "public_natural_products"])
    kill_slices = {
        "dev_0_4": _eval_slice(beaten_df),
        "np_0_4": _eval_slice(beaten_df[is_np]),
        "np_cho": _eval_slice(beaten_df[is_np & beaten_df["is_cho"]]),
        "enveda_0_4": _eval_slice(beaten_df[beaten_df["dataset"] == "enveda_natural_products"]),
    }

    print("\n=== KILL-TEST 1: Beaten Rank-2/3 Close-Isomer Pairwise Win-Rate (Threshold > 52.5%) ===")
    for sname, sres in kill_slices.items():
        n_p = sres["all_3ch_equal"]["n_pairs"]
        n_m = sres["all_3ch_equal"]["n_mols"]
        print(
            f"  {sname:12s} (pairs={n_p:4d}, mols={n_m:4d}): "
            f"FLARE_nc={sres['mcs_noncore_flare_v2_diff']['win_rate']*100:5.2f}% | "
            f"H2_nc={sres['mcs_noncore_w13c1_h2_diff']['win_rate']*100:5.2f}% | "
            f"FP5286_rel={sres['rel_fp5286_diff_ll']['win_rate']*100:5.2f}% | "
            f"MCS_2ch={sres['mcs_2ch_equal']['win_rate']*100:5.2f}% | "
            f"ALL_3ch={sres['all_3ch_equal']['win_rate']*100:5.2f}%"
        )

    # Also check ALL Top-5 true-vs-rival close-isomer pairs (Rank 1..5) for diagnostic context
    any_ans_mask = pair_df["is_ans_a"].to_numpy(bool) | pair_df["is_ans_b"].to_numpy(bool)
    any_df = pair_df[any_ans_mask].copy()
    sign_true = np.where(any_df["is_ans_a"].to_numpy(bool), 1.0, -1.0)
    f1_a = any_df["mcs_noncore_flare_v2_diff"].to_numpy(np.float64) * sign_true
    f2_a = any_df["mcs_noncore_w13c1_h2_diff"].to_numpy(np.float64) * sign_true
    f3_a = any_df["rel_fp5286_diff_ll"].to_numpy(np.float64) * sign_true
    c3_a = (f1_a / rms["mcs_noncore_flare_v2_diff"] + f2_a / rms["mcs_noncore_w13c1_h2_diff"] + f3_a / rms["rel_fp5286_diff_ll"]) / 3.0
    print(
        f"  [Diag] ALL Top-5 true-vs-rival close pairs (n={len(any_df):4d}): "
        f"FLARE_nc={100*(np.mean(f1_a>0)+0.5*np.mean(f1_a==0)):.2f}% | "
        f"H2_nc={100*(np.mean(f2_a>0)+0.5*np.mean(f2_a==0)):.2f}% | "
        f"FP5286_rel={100*(np.mean(f3_a>0)+0.5*np.mean(f3_a==0)):.2f}% | "
        f"ALL_3ch={100*(np.mean(c3_a>0)+0.5*np.mean(c3_a==0)):.2f}%"
    )

    # 10. MANDATORY ANTI-SHORTCUT CONTROL: 5-seed Query-Spectrum Permutation Control (<= +0.0002 required!)
    # Permute query spectra across triggered molecules within each dataset while keeping candidate structures & MCS masks FIXED!
    print("\n=== KILL-TEST 2: 5-Seed Query-Spectrum Permutation Control (Threshold <= +0.0002) ===")
    perm_seeds = (101, 202, 303, 404, 505)
    test_weight = 0.05  # representative non-zero weight for anti-shortcut check
    perm_results: list[dict[str, Any]] = []

    # Group triggered molecules by dataset for within-dataset spectrum permutation
    trig_by_ds: dict[str, list[dict[str, Any]]] = {}
    for x in triggered_mols:
        trig_by_ds.setdefault(x["dataset"], []).append(x)

    for sd in perm_seeds:
        rng = np.random.default_rng(sd)
        raw_off = np.zeros(len(base), dtype=np.float64)
        for ds, x_list in trig_by_ds.items():
            n_x = len(x_list)
            perm_idx = rng.permutation(n_x)
            for idx_orig, idx_spec in enumerate(perm_idx):
                x = x_list[idx_orig]
                x_sp = x_list[int(idx_spec)]
                sp_key = (ds, x_sp["molecule_id"])
                fs = flare_specs_by_key.get(sp_key)
                ws = w13c1_specs_by_key.get(sp_key)
                pair_adv: list[tuple[int, int, float]] = []
                for pa, pb, _ in x["pairs"]:
                    feats = encoder.score_close_pair(
                        x["top_smis"][pa], x["top_smis"][pb], fs, ws, r_bits, mcs_cache=mcs_cache
                    )
                    d_val = (
                        feats["mcs_noncore_flare_v2_diff"] / rms["mcs_noncore_flare_v2_diff"]
                        + feats["mcs_noncore_w13c1_h2_diff"] / rms["mcs_noncore_w13c1_h2_diff"]
                        + feats["rel_fp5286_diff_ll"] / rms["rel_fp5286_diff_ll"]
                    ) / 3.0
                    pair_adv.append((pa, pb, d_val))
                offs = MDJ.pairwise_to_zero_sum_offsets(len(x["top_glob_rows"]), pair_adv)
                raw_off[x["top_glob_rows"]] = offs

        delta_p, _ = build_varlocked_delta(base, captured, raw_off, weight=test_weight)
        summ_p, _ = evaluate_delta_vs_base(molecules, base, captured, base_metrics, delta_p, modes=("noref",))
        rec = {
            "seed": int(sd),
            "np_cho_noref": float(summ_p["noref"]["np_cho"]["diff"]),
            "np_0_4_noref": float(summ_p["noref"]["np_0_4"]["diff"]),
            "enveda_0_4_noref": float(summ_p["noref"]["enveda_0_4"]["diff"]),
            "dev_0_4_noref": float(summ_p["noref"]["dev_0_4"]["diff"]),
        }
        perm_results.append(rec)
        print(
            f"  seed={sd}: np_cho={rec['np_cho_noref']:+.6f}, np_0_4={rec['np_0_4_noref']:+.6f}, "
            f"enveda_0_4={rec['enveda_0_4_noref']:+.6f}, dev_0_4={rec['dev_0_4_noref']:+.6f}"
        )

    perm_summary = {
        "weight_tested": test_weight,
        "n_seeds": len(perm_seeds),
        "per_seed": perm_results,
        "mean_np_cho_noref": float(np.mean([r["np_cho_noref"] for r in perm_results])),
        "mean_np_0_4_noref": float(np.mean([r["np_0_4_noref"] for r in perm_results])),
        "mean_enveda_0_4_noref": float(np.mean([r["enveda_0_4_noref"] for r in perm_results])),
        "mean_dev_0_4_noref": float(np.mean([r["dev_0_4_noref"] for r in perm_results])),
    }
    print(
        f"  MEAN (5 seeds): np_cho={perm_summary['mean_np_cho_noref']:+.6f}, "
        f"np_0_4={perm_summary['mean_np_0_4_noref']:+.6f}, "
        f"enveda_0_4={perm_summary['mean_enveda_0_4_noref']:+.6f}, "
        f"dev_0_4={perm_summary['mean_dev_0_4_noref']:+.6f}"
    )

    # Check Kill Rule
    best_beaten_wr = max(
        kill_slices["dev_0_4"][k]["win_rate"]
        for k in ("mcs_noncore_flare_v2_diff", "mcs_noncore_w13c1_h2_diff", "rel_fp5286_diff_ll", "mcs_2ch_equal", "all_3ch_equal")
    )
    beaten_wr_all3_dev = kill_slices["dev_0_4"]["all_3ch_equal"]["win_rate"]
    beaten_wr_all3_np = kill_slices["np_0_4"]["all_3ch_equal"]["win_rate"]
    perm_max_mean = max(
        perm_summary["mean_np_cho_noref"],
        perm_summary["mean_np_0_4_noref"],
        perm_summary["mean_dev_0_4_noref"],
    )
    kill_wr_pass = (beaten_wr_all3_dev > 0.525) or (beaten_wr_all3_np > 0.525) or (best_beaten_wr > 0.525)
    kill_perm_pass = perm_max_mean <= 0.0002

    print(
        f"\n=== KILL-TEST VERDICT ===\n"
        f"  Beaten Rank-2/3 win-rate: dev_0_4 all_3ch={beaten_wr_all3_dev*100:.2f}%, np_0_4 all_3ch={beaten_wr_all3_np*100:.2f}%, best_ch={best_beaten_wr*100:.2f}% (need > 52.5%) -> {'PASS' if kill_wr_pass else 'KILL'}\n"
        f"  5-seed Spectrum-Perm Control: max_mean={perm_max_mean:+.6f} (need <= +0.0002) -> {'PASS' if kill_perm_pass else 'KILL'}"
    )

    # Save kill-test report
    report = {
        "schema_version": "w14_t12_killtest/v1",
        "r_bits_provenance": r_bits_prov,
        "parity": parity,
        "runtime": {
            "n_total_mols": n_total_mols,
            "n_triggered_mols": len(triggered_mols),
            "n_close_pairs": total_pairs,
            "n_unique_top5_smiles": len(uniq_trigger_smis),
            "gate_sec": round(t_gate_sec, 3),
            "encode_mol_sec": round(t_enc_mol_sec, 2),
            "encode_spec_sec": round(t_enc_spec_sec, 2),
            "mcs_and_score_sec": round(t_mcs_score_sec, 3),
            "gate_plus_mcs_score_ms_per_mol": round(1000.0 * (t_gate_sec + t_mcs_score_sec) / max(1, n_total_mols), 3),
            "projected_400_mol_gate_mcs_score_sec": round(proj_400_sec, 3),
        },
        "rms_scales": rms,
        "kill_test_beaten_rank23": kill_slices,
        "kill_test_perm_control": perm_summary,
        "kill_wr_pass": bool(kill_wr_pass),
        "kill_perm_pass": bool(kill_perm_pass),
        "kill_overall_pass": bool(kill_wr_pass and kill_perm_pass),
        "elapsed_total_sec": round(time.monotonic() - t_start, 2),
    }

    # Also run a quick grid of unpermuted weights on dev04 if kill_overall_pass (and even if not, just 1 diagnostic fixed-weight check? No, if KILL, STOP CLEANLY!)
    if kill_wr_pass and kill_perm_pass:
        print("\n=== KILL-TEST PASSED! Running strict 5-fold nested OOF on dev04_cube ===")
        # Build per-molecule feature offset vectors for each of the 3 channels
        ch_offsets: dict[str, np.ndarray] = {k: np.zeros(len(base), dtype=np.float64) for k in MDJ.FEATURE_NAMES}
        for x in triggered_mols:
            ds = x["dataset"]
            m_id = x["molecule_id"]
            sub_p = pair_df[(pair_df["dataset"] == ds) & (pair_df["molecule_id"] == m_id)]
            for k in MDJ.FEATURE_NAMES:
                pa_list = [
                    (int(r.pos_a), int(r.pos_b), float(getattr(r, k)) / rms[k])
                    for r in sub_p.itertuples(index=False)
                ]
                ch_offsets[k][x["top_glob_rows"]] = MDJ.pairwise_to_zero_sum_offsets(len(x["top_glob_rows"]), pa_list)

        # Strict 5-fold nested OOF over non-negative weight grid on np_0_4 folds 0..4
        # Grid over (w_flare, w_h2, w_fp) >= 0 with total scale w in {0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08}
        mixes = [
            ("all3_eq", (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)),
            ("mcs2_eq", (0.5, 0.5, 0.0)),
            ("flare_only", (1.0, 0.0, 0.0)),
            ("h2_only", (0.0, 1.0, 0.0)),
            ("fp_only", (0.0, 0.0, 1.0)),
            ("h2_fp_eq", (0.0, 0.5, 0.5)),
        ]
        w_grid = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08]
        folds = ["0", "1", "2", "3", "4"]
        mol_fold_map = dict(zip(molecules["molecule_id"].astype(str), molecules["fold"].astype(str)))
        row_folds = np.array([mol_fold_map.get(m, "") for m in mid_col], dtype=object)

        # Precompute per-molecule RR for each (mix, w) on noref
        grid_rrs: dict[tuple[str, float], np.ndarray] = {}
        grid_deltas: dict[tuple[str, float], np.ndarray] = {}
        mids_order = molecules["molecule_id"].astype(str).tolist()
        is_np_mol = molecules["dataset"].isin(["enveda_natural_products", "timsbench_plant_standards", "public_natural_products"]).to_numpy(bool)
        mol_folds_arr = molecules["fold"].astype(str).to_numpy()
        base_rr_noref = base_metrics["rr_noref"].to_numpy(np.float64)

        for mname, (c1, c2, c3) in mixes:
            comb_off = (
                c1 * ch_offsets["mcs_noncore_flare_v2_diff"]
                + c2 * ch_offsets["mcs_noncore_w13c1_h2_diff"]
                + c3 * ch_offsets["rel_fp5286_diff_ll"]
            )
            for w in w_grid:
                if w == 0.0 and ("all3_eq", 0.0) in grid_rrs:
                    grid_rrs[(mname, w)] = grid_rrs[("all3_eq", 0.0)]
                    grid_deltas[(mname, w)] = grid_deltas[("all3_eq", 0.0)]
                    continue
                d_full, _ = build_varlocked_delta(base, captured, comb_off, weight=w)
                _, cand_df = evaluate_delta_vs_base(molecules, base, captured, base_metrics, d_full, modes=("noref",))
                grid_rrs[(mname, w)] = cand_df["rr_noref"].to_numpy(np.float64)
                grid_deltas[(mname, w)] = d_full

        oof_delta = np.zeros(len(base), dtype=np.float64)
        fold_choices: dict[str, dict[str, Any]] = {}
        for f_out in folds:
            train_mask = is_np_mol & (mol_folds_arr != f_out) & np.isin(mol_folds_arr, folds)
            best_key = ("all3_eq", 0.0)
            best_gain = 0.0
            for mname, _ in mixes:
                for w in w_grid:
                    gain = float(np.mean(grid_rrs[(mname, w)][train_mask] - base_rr_noref[train_mask]))
                    if gain > best_gain + 1e-12:
                        best_gain = gain
                        best_key = (mname, w)
            fold_choices[f_out] = {"mix": best_key[0], "weight": best_key[1], "train_np_noref_gain": round(best_gain, 6)}
            oof_rows = (row_folds == f_out)
            oof_delta[oof_rows] = grid_deltas[best_key][oof_rows]

        print("  5-fold OOF fold selections:", fold_choices)
        oof_summary, oof_cand_df = evaluate_delta_vs_base(
            molecules, base, captured, base_metrics, oof_delta, modes=("noref", "twins", "nolib")
        )
        key_slices = ("np_cho", "np_0_4", "enveda_0_4", "timsbench", "dev_pubchem_only", "gnps_0_4", "dev_0_4")
        print("\n=== 5-Fold Nested OOF Results on dev04_cube (vs wave_d_s4_t1a_v2_t1c + W13-C1) ===")
        for mode in ("noref", "twins", "nolib"):
            print(f"  [{mode}]")
            for sl in key_slices:
                if sl in oof_summary[mode]:
                    r = oof_summary[mode][sl]
                    ci = r.get("ci", [0.0, 0.0])
                    print(
                        f"    {sl:18s}: {r['diff']:+.6f} [{ci[0]:+.6f}, {ci[1]:+.6f}] "
                        f"(+{r.get('improved', 0)}/-{r.get('regressed', 0)})"
                    )
        report["oof_fold_choices"] = fold_choices
        report["oof_dev04_summary"] = {
            mode: {sl: oof_summary[mode][sl] for sl in key_slices if sl in oof_summary[mode]}
            for mode in ("noref", "twins", "nolib")
        }

        # Save OOF deltas parquet for judge.py / boardsim_ac
        oof_out = pd.DataFrame({
            "dataset": base["dataset"].astype(str),
            "molecule_id": base["molecule_id"].astype(str),
            "key": base["key"].astype(str),
            "orig_row": base["orig_row"].to_numpy(np.int64),
            "oof_delta": oof_delta,
        })
        oof_out.to_parquet(OUT_DIR / "oof_scores.parquet", index=False)

    out_json = OUT_DIR / "killtest_and_oof_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved report to {out_json} (total elapsed {time.monotonic() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
