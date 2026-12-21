"""Idea #68 kill-test: Same-Formula Distinct-Scaffold k-th Isomer Library Promiscuity Guard
inside Hard S5 Library Promotion.

For each `(molecule, formula_key)` group, considers library-matched candidates sorted descending
by `lib_sim` (tie-broken lexicographically by `key`, ZERO candidate score or prior!), deduplicates
scaffolds via Morgan FP (radius=2, 2048-bit) Tanimoto < 0.85, and computes `lib_kth_distinct`:
  `eff_cutoff_i = max(base_cutoff_i, min(0.88, lib_kth_distinct + margin))`
Queries/formula-groups with `< k` distinct matching scaffolds stay 100% UNTOUCHED.

Sweeps `k in {2, 3}` x `margin in {0.03, 0.05, 0.08}` via strict 5-fold OOF on dev04 against
`wave_d_s4_t1a_v2_t1c` (plus no-dedup ablation and W9-G `metasci_clean.parquet` overlay check).

DROP thresholds:
  - 5-fold OOF `np_0_4 noref < +0.0030`
  - 5-fold OOF `np_0_4 twins < -0.0015`
  - 5-fold OOF `np_0_4 has_ref_twins < -0.0015`
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from pipeline.evaluation import judge
from pipeline.results.track1a_w10d_lib_guards.common import (
    FOLDS,
    W10DDev04Harness,
    format_diff,
    summarize_against_base,
)

RDLogger.DisableLog("rdApp.*")

OUT_DIR = Path(__file__).resolve().parent
K_GRID = (2, 3)
MARGIN_GRID = (0.03, 0.05, 0.08)
CAP_CUTOFF = 0.88
TANIMOTO_DEDUP = 0.85
SIM_RELEVANT_FLOOR = 0.55  # since max margin is 0.08 and min base_cutoff is 0.75, sim < 0.67 can never raise cutoff


def _build_fp_cache(smiles_iter) -> dict[str, Any]:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    cache: dict[str, Any] = {}
    for s in smiles_iter:
        if s in cache:
            continue
        if not s or not isinstance(s, str):
            cache[s] = None
            continue
        m = Chem.MolFromSmiles(s)
        cache[s] = gen.GetFingerprint(m) if m is not None else None
    return cache


def compute_kth_distinct_per_row(
    mol_arr: np.ndarray,
    formula_keys: np.ndarray,
    keys: np.ndarray,
    smiles: np.ndarray,
    lib_sim: np.ndarray,
    fp_cache: dict[str, Any],
    *,
    k_values: tuple[int, ...] = K_GRID,
    tanimoto_thresh: float | None = TANIMOTO_DEDUP,
) -> dict[int, np.ndarray]:
    """Return `{k: per_row_lib_kth_distinct}` (NaN when `< k` distinct scaffolds match).
    Uses ONLY `(mol_arr, formula_keys, keys, smiles, lib_sim)` — ZERO candidate score or prior."""
    n = len(mol_arr)
    max_k = max(k_values)
    out = {k: np.full(n, np.nan, dtype=np.float64) for k in k_values}

    # Find rows with finite lib_sim >= SIM_RELEVANT_FLOOR
    rel_idx = np.flatnonzero(np.isfinite(lib_sim) & (lib_sim >= SIM_RELEVANT_FLOOR))
    if len(rel_idx) == 0:
        return out

    # Group relevant rows by (mol_idx, formula_key)
    groups: dict[tuple[int, str], list[int]] = {}
    for r in rel_idx:
        gkey = (int(mol_arr[r]), str(formula_keys[r]))
        groups.setdefault(gkey, []).append(int(r))

    # Also need row indices of ALL candidates in groups that have >= min(k_values) relevant candidates
    min_k = min(k_values)
    active_groups: dict[tuple[int, str], dict[int, float]] = {}

    for gkey, rows in groups.items():
        if len(rows) < min_k:
            continue
        # Sort strictly by (-lib_sim, key) — deterministic, zero score/prior input
        rows.sort(key=lambda r: (-float(lib_sim[r]), str(keys[r])))
        if tanimoto_thresh is None:
            distinct_sims = [float(lib_sim[r]) for r in rows[:max_k]]
        else:
            kept_fps: list[Any] = []
            distinct_sims: list[float] = []
            for r in rows:
                fp = fp_cache.get(str(smiles[r]))
                if fp is not None and kept_fps:
                    sims = DataStructs.BulkTanimotoSimilarity(fp, kept_fps)
                    if max(sims) >= tanimoto_thresh:
                        continue
                if fp is not None:
                    kept_fps.append(fp)
                distinct_sims.append(float(lib_sim[r]))
                if len(distinct_sims) >= max_k:
                    break
        vals = {}
        for k in k_values:
            if len(distinct_sims) >= k:
                vals[k] = distinct_sims[k - 1]
        if vals:
            active_groups[gkey] = vals

    if not active_groups:
        return out

    # Broadcast group-level lib_kth_distinct to all rows in the matching (mol_idx, formula_key) group
    for r in range(n):
        gkey = (int(mol_arr[r]), str(formula_keys[r]))
        vals = active_groups.get(gkey)
        if vals is not None:
            for k, v in vals.items():
                out[k][r] = v
    return out


def run_sweep(
    harness: W10DDev04Harness,
    fp_cache: dict[str, Any],
    *,
    tanimoto_thresh: float | None = TANIMOTO_DEDUP,
    label: str = "distinct_t085",
) -> dict[str, Any]:
    # Precompute lib_kth_distinct per (ds, mode)
    kth_by_dm: dict[tuple[str, str], dict[int, np.ndarray]] = {}
    stats: dict[str, dict[str, int]] = {}
    for mode in ("noref", "twins"):
        for ds in judge.DC.DEV_DATASETS:
            d = harness.cache[(ds, mode)]
            sub = d["sub"]
            kth = compute_kth_distinct_per_row(
                d["mol_arr"],
                sub["formula_key"].astype(str).to_numpy(),
                sub["key"].astype(str).to_numpy(),
                sub["smiles"].astype(str).to_numpy(),
                d["lib"],
                fp_cache,
                k_values=K_GRID,
                tanimoto_thresh=tanimoto_thresh,
            )
            kth_by_dm[(ds, mode)] = kth
            stats[f"{ds}_{mode}"] = {
                f"k{k}_rows_finite": int(np.isfinite(kth[k]).sum()) for k in K_GRID
            }

    rr_by_key: dict[tuple[int, float], dict[str, np.ndarray]] = {}
    fixed_reports: dict[str, Any] = {}
    raised_counts: dict[str, dict[str, int]] = {}

    for k in K_GRID:
        for margin in MARGIN_GRID:
            cut_map: dict[tuple[str, str], np.ndarray] = {}
            r_counts: dict[str, int] = {}
            for mode in ("noref", "twins"):
                for ds in judge.DC.DEV_DATASETS:
                    d = harness.cache[(ds, mode)]
                    base_cut = np.asarray(d["eff_cut"], dtype=np.float64)
                    kth_arr = kth_by_dm[(ds, mode)][k]
                    has_k = np.isfinite(kth_arr)
                    guard_cut = np.where(has_k, np.minimum(CAP_CUTOFF, kth_arr + float(margin)), 0.0)
                    new_cut = np.maximum(base_cut, guard_cut)
                    cut_map[(ds, mode)] = new_cut
                    r_counts[f"{ds}_{mode}"] = int((new_cut > base_cut + 1e-12).sum())
            rr_c, _ = harness.evaluate(cut_by_ds_mode=cut_map, modes=("noref", "twins", "nolib"), recompute_t1c=True)
            assert np.array_equal(rr_c["nolib"], harness.base_rr["nolib"]), "nolib changed!"
            rr_by_key[(k, margin)] = rr_c
            cell = f"k{k}_m{margin:.2f}"
            fixed_reports[cell] = summarize_against_base(
                rr_c, harness.base_rr, harness.masks, harness.has_ref_mask, modes=("noref", "twins", "nolib")
            )
            raised_counts[cell] = r_counts

    # Strict 5-fold OOF selection over the 6 grid cells (baseline fallback if no cell passes train guards)
    folds = harness.folds
    m_np = harness.masks["np_0_4"]
    m_np_hrt = m_np & harness.has_ref_mask

    oof_rr = {mode: harness.base_rr[mode].copy() for mode in ("noref", "twins", "nolib")}
    per_fold_selection: dict[str, Any] = {}
    for f in FOLDS:
        in_f = folds == f
        tr_f = (~in_f) & np.isin(folds, list(FOLDS))
        best_key: tuple[int, float] | None = None
        best_np_nr = -1e9
        tr_table = {}
        for k in K_GRID:
            for margin in MARGIN_GRID:
                rr_c = rr_by_key[(k, margin)]
                d_np_nr = float((rr_c["noref"][m_np & tr_f] - harness.base_rr["noref"][m_np & tr_f]).mean())
                d_np_tw = float((rr_c["twins"][m_np & tr_f] - harness.base_rr["twins"][m_np & tr_f]).mean())
                d_np_hrt = float((rr_c["twins"][m_np_hrt & tr_f] - harness.base_rr["twins"][m_np_hrt & tr_f]).mean())
                ok = (d_np_tw >= -0.0015) and (d_np_hrt >= -0.0015)
                cell = f"k{k}_m{margin:.2f}"
                tr_table[cell] = {
                    "tr_np_nr": round(d_np_nr, 6),
                    "tr_np_tw": round(d_np_tw, 6),
                    "tr_np_hrt": round(d_np_hrt, 6),
                    "passes_guard": ok,
                }
                if ok and d_np_nr > best_np_nr:
                    best_np_nr = d_np_nr
                    best_key = (k, margin)
        if best_key is not None and best_np_nr > 0.0:
            sel_name = f"k{best_key[0]}_m{best_key[1]:.2f}"
            for mode in ("noref", "twins", "nolib"):
                oof_rr[mode][in_f] = rr_by_key[best_key][mode][in_f]
        else:
            sel_name = "baseline"
        per_fold_selection[f] = {"selected": sel_name, "train_table": tr_table}

    oof_report = summarize_against_base(
        oof_rr, harness.base_rr, harness.masks, harness.has_ref_mask, modes=("noref", "twins", "nolib")
    )

    print(f"\n=== Idea #68 [{label}] Fixed Grid vs baseline ===", flush=True)
    hdr = f"{'cell':>10s} | {'np_nr':>22s} | {'np_tw':>22s} | {'np_hrt':>22s} | {'env_nr':>22s} | {'env_tw':>22s} | {'dev_nr':>22s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for k in K_GRID:
        for margin in MARGIN_GRID:
            cell = f"k{k}_m{margin:.2f}"
            r = fixed_reports[cell]
            print(
                f"{cell:>10s} | "
                f"{r['noref']['np_0_4']['diff']:+.4f} [{r['noref']['np_0_4']['lo']:+.3f},{r['noref']['np_0_4']['hi']:+.3f}] | "
                f"{r['twins']['np_0_4']['diff']:+.4f} [{r['twins']['np_0_4']['lo']:+.3f},{r['twins']['np_0_4']['hi']:+.3f}] | "
                f"{r['twins']['np_0_4_has_ref']['diff']:+.4f} [{r['twins']['np_0_4_has_ref']['lo']:+.3f},{r['twins']['np_0_4_has_ref']['hi']:+.3f}] | "
                f"{r['noref']['enveda_0_4']['diff']:+.4f} [{r['noref']['enveda_0_4']['lo']:+.3f},{r['noref']['enveda_0_4']['hi']:+.3f}] | "
                f"{r['twins']['enveda_0_4']['diff']:+.4f} [{r['twins']['enveda_0_4']['lo']:+.3f},{r['twins']['enveda_0_4']['hi']:+.3f}] | "
                f"{r['noref']['dev_0_4']['diff']:+.4f} [{r['noref']['dev_0_4']['lo']:+.3f},{r['noref']['dev_0_4']['hi']:+.3f}]",
                flush=True,
            )

    print(f"\n--- [{label}] Strict 5-fold OOF ---", flush=True)
    print("Per-fold selections:", {f: per_fold_selection[f]["selected"] for f in FOLDS}, flush=True)
    for mode, sl in (
        ("noref", "np_0_4"),
        ("twins", "np_0_4"),
        ("twins", "np_0_4_has_ref"),
        ("noref", "enveda_0_4"),
        ("twins", "enveda_0_4"),
        ("noref", "timsbench"),
        ("noref", "np_cho"),
        ("noref", "dev_pubchem_only"),
        ("noref", "dev_0_4"),
        ("twins", "dev_0_4"),
        ("nolib", "np_0_4"),
    ):
        print(f"  {mode:5s} {sl:18s}: {format_diff(oof_report[mode][sl])}", flush=True)

    return {
        "label": label,
        "tanimoto_thresh": tanimoto_thresh,
        "stats": stats,
        "raised_counts": raised_counts,
        "fixed": fixed_reports,
        "oof_selections": per_fold_selection,
        "oof": oof_report,
    }


def main() -> None:
    t0 = time.time()
    print("=== Loading base dev04 harness (wave_d_s4_t1a_v2_t1c) ===", flush=True)
    harness = W10DDev04Harness(use_metasci=False)

    # Build Morgan FP cache for all unique SMILES with finite lib_sim >= SIM_RELEVANT_FLOOR
    t_fp = time.time()
    uniq_smiles: set[str] = set()
    for mode in ("noref", "twins"):
        for ds in judge.DC.DEV_DATASETS:
            d = harness.cache[(ds, mode)]
            lib = d["lib"]
            rel = np.isfinite(lib) & (lib >= SIM_RELEVANT_FLOOR)
            if rel.any():
                uniq_smiles.update(d["sub"]["smiles"].astype(str).to_numpy()[rel].tolist())
    fp_cache = _build_fp_cache(uniq_smiles)
    print(f"Computed Morgan FPs for {len(fp_cache):,} unique relevant SMILES in {time.time() - t_fp:.1f}s", flush=True)

    # 1. Primary: Tanimoto < 0.85 distinct-scaffold deduplication
    res_dedup = run_sweep(harness, fp_cache, tanimoto_thresh=TANIMOTO_DEDUP, label="distinct_t085")

    # 2. Ablation: no scaffold deduplication (to verify Tanimoto < 0.85 protects stereoisomer twins)
    res_nodedup = run_sweep(harness, fp_cache, tanimoto_thresh=None, label="no_dedup_ablation")

    # 3. MetaSci overlay check
    print("\n=== Loading MetaSci overlay dev04 harness ===", flush=True)
    harness_ms = W10DDev04Harness(use_metasci=True)
    # Add any newly relevant SMILES from MetaSci overlay to fp_cache
    new_smiles: set[str] = set()
    for mode in ("noref", "twins"):
        for ds in judge.DC.DEV_DATASETS:
            d = harness_ms.cache[(ds, mode)]
            lib = d["lib"]
            rel = np.isfinite(lib) & (lib >= SIM_RELEVANT_FLOOR)
            if rel.any():
                for s in d["sub"]["smiles"].astype(str).to_numpy()[rel].tolist():
                    if s not in fp_cache:
                        new_smiles.add(s)
    if new_smiles:
        fp_cache.update(_build_fp_cache(new_smiles))
    res_metasci = run_sweep(harness_ms, fp_cache, tanimoto_thresh=TANIMOTO_DEDUP, label="metasci_overlay_distinct_t085")

    # Verdict check against DROP thresholds
    o = res_dedup["oof"]
    np_nr = o["noref"]["np_0_4"]["diff"]
    np_tw = o["twins"]["np_0_4"]["diff"]
    np_hrt = o["twins"]["np_0_4_has_ref"]["diff"]
    passes = (np_nr >= 0.0030) and (np_tw >= -0.0015) and (np_hrt >= -0.0015)
    verdict = "CANDIDATE_KEEP" if passes else "DROP"
    print(f"\n=== Idea #68 Verdict: {verdict} (OOF np_nr={np_nr:+.4f}, np_tw={np_tw:+.4f}, np_hrt={np_hrt:+.4f}) [{time.time() - t0:.1f}s] ===", flush=True)

    out = {
        "idea": "#68",
        "verdict": verdict,
        "thresholds": {"np_0_4_noref_min": 0.0030, "np_0_4_twins_min": -0.0015, "np_0_4_has_ref_twins_min": -0.0015},
        "distinct_t085": res_dedup,
        "no_dedup_ablation": res_nodedup,
        "metasci_overlay_distinct_t085": res_metasci,
        "seconds": round(time.time() - t0, 1),
    }
    (OUT_DIR / "exp68_promiscuity_guard.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {OUT_DIR / 'exp68_promiscuity_guard.json'}", flush=True)


if __name__ == "__main__":
    main()
