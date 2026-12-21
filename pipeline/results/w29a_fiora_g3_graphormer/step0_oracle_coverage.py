#!/usr/bin/env python3
"""Step-0 (0-CU) Oracle Fragment Intensity Coverage & Featurization Speed Verification.

Compares production `pipeline.fiora_timstof.chemistry` (`FIORA v2`: `max_frags=256, N_CARRIERS=4`)
against production `pipeline.fiora_g3.chemistry` (`FIORA-G3`: `max_frags=384, N_CARRIERS=6`,
3-bond acyclic cuts, 36 NP parent losses, SPD) strictly on held-out internal `val` spectra from
the verified leak-free Stage-1 pack (`0` CASMI reads, `0` evaluation dataset reads).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.fiora_g3 import chemistry as C3  # noqa: E402
from pipeline.fiora_timstof import chemistry as C2  # noqa: E402

DEFAULT_PACK = Path(
    "/home/dean/mass-spec-w28a-massformer-bidir-np/build/w28a_massformer_bidir_np/pack"
)


def _eval_v2_oracle(
    indices: np.ndarray,
    sp: dict[str, np.ndarray],
    gmap: dict[int, Any],
    *,
    tol_da: float,
    tol_ppm: float,
) -> dict[str, Any]:
    ptr, pmz_all, pint_all = sp["peak_ptr"], sp["peak_mz"], sp["peak_int"]
    cov_all, cov_gt300, cov_gt500 = [], [], []
    by_add: dict[str, list[float]] = {}
    for si in indices:
        mi = int(sp["mol_idx"][si])
        g = gmap.get(mi)
        if g is None:
            continue
        pmz = float(sp["prec_mz"][si])
        aid = int(sp["adduct"][si])
        p0, p1 = int(ptr[si]), int(ptr[si + 1])
        mz = pmz_all[p0:p1].astype(np.float64)
        it = pint_all[p0:p1].astype(np.float64)
        keep = (mz <= pmz - 1.5) & (it > 0.0)
        if not keep.any():
            continue
        mz, it = mz[keep], it[keep]
        it = it / it.sum()

        fm = g.frag_mass.astype(np.float64)
        fe = g.frag_elem.astype(np.int32)
        fC, fH, fO = fe[:, 0], fe[:, 1], fe[:, 2]
        is_loss = g.frag_type == 3
        slot_list = []
        for ci in range(C2.N_CARRIERS):
            r = int(C2.ADDUCT_CARRIER_REQ[aid, ci])
            ok = np.ones(len(fm), dtype=bool)
            if r == 1:
                ok &= (fO >= 1) & (fH >= 2)
            elif r == 2:
                ok &= (fC >= 1) & (fO >= 1)
            elif r == 3:
                ok &= (fO >= 2) & (fH >= 4)
            elif r == 4:
                ok &= (fC >= 1) & (fO >= 2)
            if C2.ADDUCT_CARRIER_ON_LOSS[aid, ci] == 0:
                ok &= ~is_loss
            h_used = 2 if r == 1 else (4 if r == 3 else 0)
            for hs, hda in zip(C2.H_SHIFT_COUNTS, C2.H_SHIFT_DA):
                ok_h = ok & ((fH - h_used + hs) >= 0)
                if ok_h.any():
                    cand = fm[ok_h] + float(C2.ADDUCT_CARRIER_OFFSETS[aid, ci]) + float(hda)
                    cand = cand[(cand >= C2.MIN_FRAG_MZ) & (cand <= pmz + 2.5)]
                    if cand.size:
                        slot_list.append(cand)
        if not slot_list:
            c = 0.0
        else:
            smz = np.sort(np.concatenate(slot_list))
            idx = np.searchsorted(smz, mz)
            d1 = np.where(idx < len(smz), np.abs(smz[np.minimum(idx, len(smz) - 1)] - mz), 1e9)
            d0 = np.where(idx > 0, np.abs(smz[np.maximum(idx - 1, 0)] - mz), 1e9)
            md = np.minimum(d0, d1)
            tol = np.maximum(tol_da, tol_ppm * 1e-6 * mz)
            c = float(it[md <= tol].sum())
        cov_all.append(c)
        if g.mol_mass > 300.0:
            cov_gt300.append(c)
        if g.mol_mass > 500.0:
            cov_gt500.append(c)
        by_add.setdefault(C2.ADDUCTS[aid], []).append(c)
    return {
        "n_spectra": len(cov_all),
        "all": round(float(np.mean(cov_all)) if cov_all else 0.0, 5),
        "gt300": round(float(np.mean(cov_gt300)) if cov_gt300 else 0.0, 5),
        "gt500": round(float(np.mean(cov_gt500)) if cov_gt500 else 0.0, 5),
        "by_adduct": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_add.items()) if len(v) >= 20},
    }


def _eval_v3_oracle(
    indices: np.ndarray,
    sp: dict[str, np.ndarray],
    gmap: dict[int, Any],
    *,
    tol_da: float,
    tol_ppm: float,
) -> dict[str, Any]:
    ptr, pmz_all, pint_all = sp["peak_ptr"], sp["peak_mz"], sp["peak_int"]
    cov_all, cov_gt300, cov_gt500 = [], [], []
    by_add: dict[str, list[float]] = {}
    for si in indices:
        mi = int(sp["mol_idx"][si])
        g = gmap.get(mi)
        if g is None:
            continue
        pmz = float(sp["prec_mz"][si])
        aid = int(sp["adduct"][si])
        p0, p1 = int(ptr[si]), int(ptr[si + 1])
        mz = pmz_all[p0:p1].astype(np.float64)
        it = pint_all[p0:p1].astype(np.float64)
        keep = (mz <= pmz - 1.5) & (it > 0.0)
        if not keep.any():
            continue
        mz, it = mz[keep], it[keep]
        it = it / it.sum()

        fm = g.frag_mass.astype(np.float64)
        fe = g.frag_elem.astype(np.int32)
        fC, fH, fO, fN = fe[:, 0], fe[:, 1], fe[:, 2], fe[:, 3]
        is_loss = g.frag_type == 3
        slot_list = []
        for ci in range(C3.N_CARRIERS):
            r = int(C3.ADDUCT_CARRIER_REQ[aid, ci])
            ok = np.ones(len(fm), dtype=bool)
            if r == 1:
                ok &= (fO >= 1) & (fH >= 2)
            elif r == 2:
                ok &= (fC >= 1) & (fO >= 1)
            elif r == 3:
                ok &= (fO >= 2) & (fH >= 4)
            elif r == 4:
                ok &= (fC >= 1) & (fO >= 2)
            elif r == 5:
                ok &= (fC >= 1) & (fO >= 1) & (fH >= 4)
            elif r == 6:
                ok &= (fN >= 1) & (fH >= 3)
            elif r == 7:
                ok &= (fC >= 2) & (fH >= 4)
            if C3.ADDUCT_CARRIER_ON_LOSS[aid, ci] == 0:
                ok &= ~is_loss
            h_used = int(C3.CARRIER_REQ_H_USED[r])
            for hs, hda in zip(C3.H_SHIFT_COUNTS, C3.H_SHIFT_DA):
                ok_h = ok & ((fH - h_used + hs) >= 0)
                if ok_h.any():
                    cand = fm[ok_h] + float(C3.ADDUCT_CARRIER_OFFSETS[aid, ci]) + float(hda)
                    cand = cand[(cand >= C3.MIN_FRAG_MZ) & (cand <= pmz + 2.5)]
                    if cand.size:
                        slot_list.append(cand)
        if not slot_list:
            c = 0.0
        else:
            smz = np.sort(np.concatenate(slot_list))
            idx = np.searchsorted(smz, mz)
            d1 = np.where(idx < len(smz), np.abs(smz[np.minimum(idx, len(smz) - 1)] - mz), 1e9)
            d0 = np.where(idx > 0, np.abs(smz[np.maximum(idx - 1, 0)] - mz), 1e9)
            md = np.minimum(d0, d1)
            tol = np.maximum(tol_da, tol_ppm * 1e-6 * mz)
            c = float(it[md <= tol].sum())
        cov_all.append(c)
        if g.mol_mass > 300.0:
            cov_gt300.append(c)
        if g.mol_mass > 500.0:
            cov_gt500.append(c)
        by_add.setdefault(C3.ADDUCTS[aid], []).append(c)
    return {
        "n_spectra": len(cov_all),
        "all": round(float(np.mean(cov_all)) if cov_all else 0.0, 5),
        "gt300": round(float(np.mean(cov_gt300)) if cov_gt300 else 0.0, 5),
        "gt500": round(float(np.mean(cov_gt500)) if cov_gt500 else 0.0, 5),
        "by_adduct": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_add.items()) if len(v) >= 20},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Step-0 oracle fragment coverage & speed check (FIORA v2 vs FIORA-G3).")
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--n-non-e180", type=int, default=2500)
    ap.add_argument("--n-e180", type=int, default=800)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--out-json", type=Path, default=Path(__file__).resolve().parent / "step0_oracle_coverage.json")
    args = ap.parse_args(argv)

    mols = pq.read_table(args.pack_dir / "molecules.parquet", columns=["mol_idx", "canonical_smiles", "mol_mass", "is_val"]).to_pandas()
    mols = mols.sort_values("mol_idx").reset_index(drop=True)
    npz = np.load(args.pack_dir / "spectra.npz")
    sp = {k: npz[k] for k in npz.files}

    rng = np.random.default_rng(args.seed)
    val_non = np.flatnonzero(sp["is_val"].astype(bool) & (~sp["is_e180"].astype(bool)))
    val_e180 = np.flatnonzero(sp["is_val"].astype(bool) & sp["is_e180"].astype(bool))
    pick_non = rng.choice(val_non, size=min(args.n_non_e180, len(val_non)), replace=False)
    pick_e180 = rng.choice(val_e180, size=min(args.n_e180, len(val_e180)), replace=False)
    uniq_midx = sorted(set(int(sp["mol_idx"][i]) for i in np.concatenate([pick_non, pick_e180])))

    t0 = time.perf_counter()
    g2_map = {mi: C2.featurize_molecule(str(mols.loc[mi, "canonical_smiles"]), max_frags=C2.MAX_FRAGS) for mi in uniq_midx}
    t_v2 = time.perf_counter() - t0

    t0 = time.perf_counter()
    g3_map = {mi: C3.featurize_molecule(str(mols.loc[mi, "canonical_smiles"]), max_frags=C3.MAX_FRAGS) for mi in uniq_midx}
    t_v3 = time.perf_counter() - t0

    v2_non_15 = _eval_v2_oracle(pick_non, sp, g2_map, tol_da=0.015, tol_ppm=20.0)
    v3_non_15 = _eval_v3_oracle(pick_non, sp, g3_map, tol_da=0.015, tol_ppm=20.0)
    v2_non_10 = _eval_v2_oracle(pick_non, sp, g2_map, tol_da=0.010, tol_ppm=15.0)
    v3_non_10 = _eval_v3_oracle(pick_non, sp, g3_map, tol_da=0.010, tol_ppm=15.0)
    v2_e180_15 = _eval_v2_oracle(pick_e180, sp, g2_map, tol_da=0.015, tol_ppm=20.0)
    v3_e180_15 = _eval_v3_oracle(pick_e180, sp, g3_map, tol_da=0.015, tol_ppm=20.0)

    n_mols = len(uniq_midx)
    report = {
        "schema_version": "w29a_step0_oracle_coverage/v1",
        "pack_dir": str(args.pack_dir),
        "casmi_files_read": 0,
        "n_unique_val_mols": n_mols,
        "featurization_speed": {
            "fiora_v2_seconds": round(t_v2, 3),
            "fiora_v2_ms_per_mol": round(1000.0 * t_v2 / max(n_mols, 1), 3),
            "fiora_v2_mean_frags": round(float(np.mean([g.n_frags for g in g2_map.values() if g is not None])), 2),
            "fiora_g3_seconds": round(t_v3, 3),
            "fiora_g3_ms_per_mol": round(1000.0 * t_v3 / max(n_mols, 1), 3),
            "fiora_g3_mean_frags": round(float(np.mean([g.n_frags for g in g3_map.values() if g is not None])), 2),
            "speed_ratio_g3_over_v2": round(t_v3 / max(t_v2, 1e-9), 3),
        },
        "val_non_e180_15mDa_20ppm": {
            "fiora_v2": v2_non_15,
            "fiora_g3": v3_non_15,
            "delta_all": round(v3_non_15["all"] - v2_non_15["all"], 5),
            "delta_gt300": round(v3_non_15["gt300"] - v2_non_15["gt300"], 5),
            "delta_gt500": round(v3_non_15["gt500"] - v2_non_15["gt500"], 5),
        },
        "val_non_e180_10mDa_15ppm": {
            "fiora_v2": v2_non_10,
            "fiora_g3": v3_non_10,
            "delta_all": round(v3_non_10["all"] - v2_non_10["all"], 5),
            "delta_gt300": round(v3_non_10["gt300"] - v2_non_10["gt300"], 5),
            "delta_gt500": round(v3_non_10["gt500"] - v2_non_10["gt500"], 5),
        },
        "val_e180_15mDa_20ppm": {
            "fiora_v2": v2_e180_15,
            "fiora_g3": v3_e180_15,
            "delta_all": round(v3_e180_15["all"] - v2_e180_15["all"], 5),
            "delta_gt300": round(v3_e180_15["gt300"] - v2_e180_15["gt300"], 5),
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
