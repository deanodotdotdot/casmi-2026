#!/usr/bin/env python3
"""Step-0 (0-CU) Decoy-Controlled Specificity, Oracle Coverage & Speed Benchmark for RingExo-416.

Benchmarks `pipeline.ringexo_fwd.featurizer` (`RingExo-416`: `max_frags=416`, substructure-gated
Even-Electron 8-carrier physics, zero `frag+HCOO-`/`frag+Cl-`/`frag+NH4+` bloat, 47 NP parent
losses) directly side-by-side against `w29a` (`FIORA-G3`, read-only) on the EXACT same internal
`val_non_e180` (`2,469` spectra) and `val_e180` (`800` spectra) cohort (`seed=20261213`, `0` CASMI
reads, `0` evaluation dataset reads).

Key honest audit metrics (Opus 5.5 B1 remediation):
  1. **Fragment-Only Decoy-Controlled Specificity** (`include_parent_adduct_peaks=False`,
     excluding isomer-invariant parent `[M-H]-`/`[M+H]+` dissociation and discrete
     `HCOO-`/`Cl-`/`K+` counterion peaks):
       - `true - same_mass_decoy` (`±8%` mass decoy from the same `is_val` pool, seed `20261214`)
       - `true - same_formula_isomer_decoy` (true constitutional isomers with identical formula)
       - `mean_unique_masses_per_mol` (`round(mz, 2)`) — verifies zero mass-grid bloat
  2. **Full Raw Oracle Coverage** (`include_parent_adduct_peaks=True`, transparently labeled as
     including non-isomer-discriminating parent dissociation / counterions used for total peak
     intensity normalization).
  3. **Single-Core CPU Featurization Speed (`ms/mol`)** and exact bit-for-bit stereo invariance.
"""
from __future__ import annotations

import argparse
import importlib.util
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

from pipeline.fiora_timstof import chemistry as C2  # noqa: E402
from pipeline.ringexo_fwd import featurizer as RX  # noqa: E402

DEFAULT_PACK = Path(
    "/home/dean/mass-spec-w28a-massformer-bidir-np/build/w28a_massformer_bidir_np/pack"
)
DEFAULT_W29A_CHEM = Path(
    "/home/dean/mass-spec-w29a-fiora-g3-graphormer/pipeline/fiora_g3/chemistry.py"
)

# Verified Wave 29A FIORA-G3 fallback reference (exact same seed=20261213 / decoy=20261214 cohort)
W29A_REF_FALLBACK = {
    "featurize_ms_per_mol": 4.789,
    "mean_frags": 320.03,
    "val_non_e180_15mDa_20ppm_raw": {"all": 0.87926, "gt300": 0.87493, "gt500": 0.73431},
    "val_non_e180_10mDa_15ppm_raw": {"all": 0.85013, "gt300": 0.84442, "gt500": 0.68354},
    "val_e180_15mDa_20ppm_raw": {"all": 0.97453, "gt300": 0.97194},
}


def _load_w29a_chemistry(path: Path) -> Any | None:
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("w29a_fiora_g3_chemistry_ro", str(path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["w29a_fiora_g3_chemistry_ro"] = mod
    spec.loader.exec_module(mod)
    return mod


def _w29a_valid_slots(C3: Any, g: Any, aid: int, pmz: float) -> np.ndarray:
    fm = g.frag_mass.astype(np.float64)
    fe = g.frag_elem.astype(np.int32)
    fC, fH, fO, fN = fe[:, 0], fe[:, 1], fe[:, 2], fe[:, 3]
    is_loss = g.frag_type == 3
    sl: list[np.ndarray] = []
    for ci in range(int(C3.N_CARRIERS)):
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
        if int(C3.ADDUCT_CARRIER_ON_LOSS[aid, ci]) == 0:
            ok &= ~is_loss
        hu = int(C3.CARRIER_REQ_H_USED[r])
        off = float(C3.ADDUCT_CARRIER_OFFSETS[aid, ci])
        for hs, hda in zip(C3.H_SHIFT_COUNTS, C3.H_SHIFT_DA):
            okh = ok & ((fH - hu + int(hs)) >= 0)
            if okh.any():
                c = fm[okh] + off + float(hda)
                c = c[(c >= float(C3.MIN_FRAG_MZ)) & (c <= pmz + 2.5)]
                if c.size:
                    sl.append(c)
    return np.sort(np.concatenate(sl)) if sl else np.zeros(0, dtype=np.float64)


def _rx_valid_slots(g: RX.RingExoGraph, aid: int, pmz: float, pol: int, *, include_parent_adduct_peaks: bool) -> np.ndarray:
    slot_mz, slot_valid = RX.compute_carrier_slots_numpy(
        g.frag_mass,
        g.frag_elem,
        g.frag_type,
        aid,
        pmz,
        frag_loss_id=g.frag_loss_id,
        frag_n_cuts=g.frag_n_cuts,
        frag_motif_flags=g.frag_motif_flags,
        polarity=pol,
        include_parent_adduct_peaks=include_parent_adduct_peaks,
    )
    vm = slot_mz[slot_valid]
    return np.sort(vm) if vm.size else np.zeros(0, dtype=np.float64)


def _match_cov(mz: np.ndarray, it: np.ndarray, smz: np.ndarray, tol_da: float, tol_ppm: float) -> float:
    if smz.size == 0:
        return 0.0
    idx = np.searchsorted(smz, mz)
    d1 = np.where(idx < len(smz), np.abs(smz[np.minimum(idx, len(smz) - 1)] - mz), 1e9)
    d0 = np.where(idx > 0, np.abs(smz[np.maximum(idx - 1, 0)] - mz), 1e9)
    tol = np.maximum(tol_da, tol_ppm * 1e-6 * mz)
    return float(it[np.minimum(d0, d1) <= tol].sum())


def _eval_decoy_specificity(
    indices: np.ndarray,
    sp: dict[str, np.ndarray],
    gmap: dict[int, Any],
    slot_fn: Any,
    decoy_mass: dict[int, int],
    decoy_iso: dict[int, int],
    *,
    tol_da: float,
    tol_ppm: float,
) -> dict[str, Any]:
    ptr, pmz_all, pint_all = sp["peak_ptr"], sp["peak_mz"], sp["peak_int"]
    t_all, d_all, u_all = [], [], []
    t3, d3, u3 = [], [], []
    t5, d5, u5 = [], [], []
    ti_all, di_all, ti3, di3, ti5, di5 = [], [], [], [], [], []
    by_add_t: dict[str, list[float]] = {}
    by_add_d: dict[str, list[float]] = {}
    by_add_u: dict[str, list[int]] = {}
    gt500_add_t: dict[str, list[float]] = {}
    gt500_add_d: dict[str, list[float]] = {}
    gt500_add_u: dict[str, list[int]] = {}

    for si in indices:
        sii = int(si)
        mi = int(sp["mol_idx"][sii])
        dm = decoy_mass.get(sii)
        gt = gmap.get(mi)
        gd = gmap.get(dm) if dm is not None else None
        if gt is None or gd is None:
            continue
        pmz = float(sp["prec_mz"][sii])
        aid = int(sp["adduct"][sii])
        pol = int(sp["polarity"][sii]) if "polarity" in sp else int(RX.ADDUCT_POLARITY[aid])
        p0, p1 = int(ptr[sii]), int(ptr[sii + 1])
        mz = pmz_all[p0:p1].astype(np.float64)
        it = pint_all[p0:p1].astype(np.float64)
        keep = (mz <= pmz - 1.5) & (it > 0.0)
        if not keep.any():
            continue
        mz, it = mz[keep], it[keep]
        it = it / it.sum()

        st = slot_fn(gt, aid, pmz, pol)
        sd = slot_fn(gd, aid, pmz, pol)
        ct = _match_cov(mz, it, st, tol_da, tol_ppm)
        cd = _match_cov(mz, it, sd, tol_da, tol_ppm)
        ut = int(len(np.unique(np.round(st, 2)))) if st.size else 0

        t_all.append(ct)
        d_all.append(cd)
        u_all.append(ut)
        aname = RX.ADDUCTS[aid]
        by_add_t.setdefault(aname, []).append(ct)
        by_add_d.setdefault(aname, []).append(cd)
        by_add_u.setdefault(aname, []).append(ut)

        mm = float(gt.mol_mass)
        if mm > 300.0:
            t3.append(ct)
            d3.append(cd)
            u3.append(ut)
        if mm > 500.0:
            t5.append(ct)
            d5.append(cd)
            u5.append(ut)
            gt500_add_t.setdefault(aname, []).append(ct)
            gt500_add_d.setdefault(aname, []).append(cd)
            gt500_add_u.setdefault(aname, []).append(ut)

        di_m = decoy_iso.get(sii)
        if di_m is not None and gmap.get(di_m) is not None:
            si_slots = slot_fn(gmap[di_m], aid, pmz, pol)
            ci = _match_cov(mz, it, si_slots, tol_da, tol_ppm)
            ti_all.append(ct)
            di_all.append(ci)
            if mm > 300.0:
                ti3.append(ct)
                di3.append(ci)
            if mm > 500.0:
                ti5.append(ct)
                di5.append(ci)

    def _pack(ts: list[float], ds: list[float], us: list[int] | None = None) -> dict[str, Any]:
        tm = float(np.mean(ts)) if ts else 0.0
        dm = float(np.mean(ds)) if ds else 0.0
        out: dict[str, Any] = {
            "n": len(ts),
            "true_cov": round(tm, 5),
            "decoy_cov": round(dm, 5),
            "true_minus_decoy": round(tm - dm, 5),
        }
        if us is not None:
            out["mean_unique_masses"] = round(float(np.mean(us)) if us else 0.0, 1)
        return out

    return {
        "same_mass_decoy_all": _pack(t_all, d_all, u_all),
        "same_mass_decoy_gt300": _pack(t3, d3, u3),
        "same_mass_decoy_gt500": _pack(t5, d5, u5),
        "same_formula_isomer_all": _pack(ti_all, di_all),
        "same_formula_isomer_gt300": _pack(ti3, di3),
        "same_formula_isomer_gt500": _pack(ti5, di5),
        "by_adduct": {
            k: {
                "n": len(by_add_t[k]),
                "true_cov": round(float(np.mean(by_add_t[k])), 4),
                "decoy_cov": round(float(np.mean(by_add_d[k])), 4),
                "true_minus_decoy": round(float(np.mean(by_add_t[k]) - np.mean(by_add_d[k])), 4),
                "mean_unique_masses": round(float(np.mean(by_add_u[k])), 1),
            }
            for k in sorted(by_add_t)
            if len(by_add_t[k]) >= 20
        },
        "gt500_by_adduct": {
            k: {
                "n": len(gt500_add_t[k]),
                "true_cov": round(float(np.mean(gt500_add_t[k])), 4),
                "decoy_cov": round(float(np.mean(gt500_add_d[k])), 4),
                "true_minus_decoy": round(float(np.mean(gt500_add_t[k]) - np.mean(gt500_add_d[k])), 4),
                "mean_unique_masses": round(float(np.mean(gt500_add_u[k])), 1),
            }
            for k in sorted(gt500_add_t)
            if len(gt500_add_t[k]) >= 5
        },
    }


def _eval_raw_coverage(
    indices: np.ndarray,
    sp: dict[str, np.ndarray],
    gmap: dict[int, RX.RingExoGraph | None],
    *,
    tol_da: float,
    tol_ppm: float,
    include_parent_adduct_peaks: bool,
) -> dict[str, Any]:
    ptr, pmz_all, pint_all = sp["peak_ptr"], sp["peak_mz"], sp["peak_int"]
    cov_all, cov_gt300, cov_gt500 = [], [], []
    by_add: dict[str, list[float]] = {}
    by_add_gt500: dict[str, list[float]] = {}
    for si in indices:
        sii = int(si)
        mi = int(sp["mol_idx"][sii])
        g = gmap.get(mi)
        if g is None:
            continue
        pmz = float(sp["prec_mz"][sii])
        aid = int(sp["adduct"][sii])
        pol = int(sp["polarity"][sii]) if "polarity" in sp else int(RX.ADDUCT_POLARITY[aid])
        p0, p1 = int(ptr[sii]), int(ptr[sii + 1])
        mz = pmz_all[p0:p1].astype(np.float64)
        it = pint_all[p0:p1].astype(np.float64)
        keep = (mz <= pmz - 1.5) & (it > 0.0)
        if not keep.any():
            continue
        mz, it = mz[keep], it[keep]
        it = it / it.sum()
        smz = _rx_valid_slots(g, aid, pmz, pol, include_parent_adduct_peaks=include_parent_adduct_peaks)
        c = _match_cov(mz, it, smz, tol_da, tol_ppm)
        cov_all.append(c)
        if g.mol_mass > 300.0:
            cov_gt300.append(c)
        if g.mol_mass > 500.0:
            cov_gt500.append(c)
            by_add_gt500.setdefault(RX.ADDUCTS[aid], []).append(c)
        by_add.setdefault(RX.ADDUCTS[aid], []).append(c)
    return {
        "n_spectra": len(cov_all),
        "n_gt300": len(cov_gt300),
        "n_gt500": len(cov_gt500),
        "all": round(float(np.mean(cov_all)) if cov_all else 0.0, 5),
        "gt300": round(float(np.mean(cov_gt300)) if cov_gt300 else 0.0, 5),
        "gt500": round(float(np.mean(cov_gt500)) if cov_gt500 else 0.0, 5),
        "by_adduct": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_add.items()) if len(v) >= 20},
        "gt500_by_adduct": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_add_gt500.items()) if len(v) >= 5},
    }


def _check_stereo_invariance() -> dict[str, Any]:
    pairs = [
        ("C[C@H](O)C(=O)O", "C[C@@H](O)C(=O)O"),
        ("C/C=C/C(=O)O", "C/C=C\\C(=O)O"),
        (
            "COc1ccc(-c2oc3cc(O)cc(O)c3c(=O)c2O[C@@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)cc1",
            "COc1ccc(-c2oc3cc(O)cc(O)c3c(=O)c2O[C@H]2O[C@@H](CO)[C@H](O)[C@@H](O)[C@@H]2O)cc1",
        ),
        (
            "C[C@]12CC[C@H]3[C@@H](CC=C4C[C@@H](O)CC[C@]43C)[C@@H]1CC[C@@H]2O",
            "C[C@@]12CC[C@@H]3[C@H](CC=C4C[C@H](O)CC[C@@]43C)[C@H]1CC[C@H]2O",
        ),
    ]
    max_diff = 0.0
    for s1, s2 in pairs:
        g1 = RX.featurize_molecule(s1)
        g2 = RX.featurize_molecule(s2)
        assert g1 is not None and g2 is not None
        assert g1.canonical_smiles == g2.canonical_smiles
        assert g1.n_frags == g2.n_frags
        for fld in (
            "atom_cat", "atom_cont", "bond_u", "bond_v", "bond_cat", "bond_cont",
            "lg_src", "lg_dst", "lg_atom", "lg_cat",
            "ring_cat", "ring_cont", "ring_atom_r", "ring_atom_a", "ring_bond_r", "ring_bond_b",
            "frag_type", "frag_mask_lo", "frag_mask_hi", "frag_cut_b1", "frag_cut_b2", "frag_cut_b3",
            "frag_loss_id", "frag_n_cuts", "frag_n_ring_cuts", "frag_flags", "frag_motif_flags",
            "frag_mass", "frag_elem",
        ):
            a1 = getattr(g1, fld)
            a2 = getattr(g2, fld)
            if a1.shape != a2.shape:
                max_diff = float("inf")
            elif a1.size:
                max_diff = max(max_diff, float(np.max(np.abs(a1.astype(np.float64) - a2.astype(np.float64)))))
    return {"n_stereo_pairs": len(pairs), "max_abs_feature_diff": max_diff, "pass": max_diff == 0.0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Step-0 decoy-controlled specificity, oracle coverage & speed benchmark for RingExo-416 (Wave 31A)."
    )
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--w29a-chem", type=Path, default=DEFAULT_W29A_CHEM)
    ap.add_argument("--n-non-e180", type=int, default=2500)
    ap.add_argument("--n-e180", type=int, default=800)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--decoy-seed", type=int, default=20261214)
    ap.add_argument("--out-json", type=Path, default=Path(__file__).resolve().parent / "step0_oracle_coverage.json")
    args = ap.parse_args(argv)

    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")

    mols = pq.read_table(
        args.pack_dir / "molecules.parquet",
        columns=["mol_idx", "canonical_smiles", "mol_mass", "is_val"],
    ).to_pandas()
    mols = mols.sort_values("mol_idx").reset_index(drop=True)
    with np.load(args.pack_dir / "spectra.npz", allow_pickle=False) as npz:
        sp = {k: npz[k].copy() for k in npz.files}

    rng = np.random.default_rng(args.seed)
    val_non = np.flatnonzero(sp["is_val"].astype(bool) & (~sp["is_e180"].astype(bool)))
    val_e180 = np.flatnonzero(sp["is_val"].astype(bool) & sp["is_e180"].astype(bool))
    pick_non = rng.choice(val_non, size=min(args.n_non_e180, len(val_non)), replace=False)
    pick_e180 = rng.choice(val_e180, size=min(args.n_e180, len(val_e180)), replace=False)
    uniq_val_midx = sorted(set(int(sp["mol_idx"][i]) for i in np.concatenate([pick_non, pick_e180])))

    # Deterministic decoy pairing (same-mass ±8% + same-formula constitutional isomers from is_val pool)
    val_mols = mols[mols["is_val"].astype(bool)].reset_index(drop=True)
    val_midx_arr = val_mols["mol_idx"].to_numpy(dtype=np.int64)
    val_mass_arr = val_mols["mol_mass"].to_numpy(dtype=np.float64)
    smi_by_midx = dict(zip(mols["mol_idx"].to_numpy(dtype=np.int64), mols["canonical_smiles"].astype(str)))

    formula_buckets: dict[str, list[int]] = {}
    formula_by_midx: dict[int, str] = {}
    for mi in val_midx_arr:
        m = Chem.MolFromSmiles(smi_by_midx[int(mi)])
        if m is None:
            continue
        f = rdMolDescriptors.CalcMolFormula(m)
        formula_by_midx[int(mi)] = f
        formula_buckets.setdefault(f, []).append(int(mi))

    dec_rng = np.random.default_rng(args.decoy_seed)
    decoy_mass: dict[int, int] = {}
    decoy_iso: dict[int, int] = {}
    for si in pick_non:
        sii = int(si)
        mi = int(sp["mol_idx"][sii])
        mm = float(mols.loc[mi, "mol_mass"])
        cand = val_midx_arr[(val_midx_arr != mi) & (np.abs(val_mass_arr - mm) <= 0.08 * mm)]
        if len(cand) > 0:
            decoy_mass[sii] = int(dec_rng.choice(cand))
        f = formula_by_midx.get(mi)
        if f is not None:
            ic = [x for x in formula_buckets.get(f, []) if x != mi]
            if ic:
                decoy_iso[sii] = int(dec_rng.choice(ic))

    all_needed_midx = sorted(set(uniq_val_midx) | set(decoy_mass.values()) | set(decoy_iso.values()))

    # Single-core CPU featurization speed on exact val cohort (`uniq_val_midx`)
    t0 = time.perf_counter()
    _g2_map = {mi: C2.featurize_molecule(smi_by_midx[mi], max_frags=C2.MAX_FRAGS) for mi in uniq_val_midx}
    t_v2 = time.perf_counter() - t0

    t0 = time.perf_counter()
    rx_val_map = {mi: RX.featurize_molecule(smi_by_midx[mi], max_frags=RX.MAX_FRAGS) for mi in uniq_val_midx}
    t_rx = time.perf_counter() - t0

    # Featurize remaining decoy molecules not in uniq_val_midx
    rx_map = dict(rx_val_map)
    for mi in all_needed_midx:
        if mi not in rx_map:
            rx_map[mi] = RX.featurize_molecule(smi_by_midx[mi], max_frags=RX.MAX_FRAGS)

    # Load w29a FIORA-G3 chemistry read-only for exact head-to-head decoy-controlled comparison
    C3 = _load_w29a_chemistry(args.w29a_chem)
    t_g3: float | None = None
    g3_map: dict[int, Any] = {}
    if C3 is not None:
        t0 = time.perf_counter()
        g3_val_map = {mi: C3.featurize_molecule(smi_by_midx[mi], max_frags=C3.MAX_FRAGS) for mi in uniq_val_midx}
        t_g3 = time.perf_counter() - t0
        g3_map = dict(g3_val_map)
        for mi in all_needed_midx:
            if mi not in g3_map:
                g3_map[mi] = C3.featurize_molecule(smi_by_midx[mi], max_frags=C3.MAX_FRAGS)

    # 1. Fragment-only decoy-controlled specificity (excluding isomer-invariant parent dissoc & counterions)
    rx_spec_15 = _eval_decoy_specificity(
        pick_non, sp, rx_map,
        lambda g, aid, pmz, pol: _rx_valid_slots(g, aid, pmz, pol, include_parent_adduct_peaks=False),
        decoy_mass, decoy_iso, tol_da=0.015, tol_ppm=20.0,
    )
    rx_spec_10 = _eval_decoy_specificity(
        pick_non, sp, rx_map,
        lambda g, aid, pmz, pol: _rx_valid_slots(g, aid, pmz, pol, include_parent_adduct_peaks=False),
        decoy_mass, decoy_iso, tol_da=0.010, tol_ppm=15.0,
    )
    w29a_spec_15: dict[str, Any] | None = None
    w29a_spec_10: dict[str, Any] | None = None
    if C3 is not None:
        w29a_spec_15 = _eval_decoy_specificity(
            pick_non, sp, g3_map,
            lambda g, aid, pmz, _pol: _w29a_valid_slots(C3, g, aid, pmz),
            decoy_mass, decoy_iso, tol_da=0.015, tol_ppm=20.0,
        )
        w29a_spec_10 = _eval_decoy_specificity(
            pick_non, sp, g3_map,
            lambda g, aid, pmz, _pol: _w29a_valid_slots(C3, g, aid, pmz),
            decoy_mass, decoy_iso, tol_da=0.010, tol_ppm=15.0,
        )

    # 2. Full raw coverage (with parent dissociation / counterion peaks for total intensity normalization)
    rx_non_15_raw = _eval_raw_coverage(pick_non, sp, rx_map, tol_da=0.015, tol_ppm=20.0, include_parent_adduct_peaks=True)
    rx_non_10_raw = _eval_raw_coverage(pick_non, sp, rx_map, tol_da=0.010, tol_ppm=15.0, include_parent_adduct_peaks=True)
    rx_e180_15_raw = _eval_raw_coverage(pick_e180, sp, rx_map, tol_da=0.015, tol_ppm=20.0, include_parent_adduct_peaks=True)
    stereo_chk = _check_stereo_invariance()

    n_mols = len(uniq_val_midx)
    ms_per_mol = 1000.0 * t_rx / max(n_mols, 1)
    g3_ms_per_mol = (1000.0 * t_g3 / max(n_mols, 1)) if t_g3 is not None else W29A_REF_FALLBACK["featurize_ms_per_mol"]
    valid_graphs = [g for g in rx_val_map.values() if g is not None]
    ft_totals = np.zeros(RX.N_FRAG_TYPES, dtype=np.int64)
    for g in valid_graphs:
        ft_totals += np.bincount(g.frag_type, minlength=RX.N_FRAG_TYPES)

    # Honest B1 Kill-Gate (strict decoy-controlled fragment specificity + mass density + speed + stereo)
    assert w29a_spec_15 is not None, f"w29a chemistry file required for head-to-head decoy audit: {args.w29a_chem}"
    rx_td_all = rx_spec_15["same_mass_decoy_all"]["true_minus_decoy"]
    w29a_td_all = w29a_spec_15["same_mass_decoy_all"]["true_minus_decoy"]
    rx_td_300 = rx_spec_15["same_mass_decoy_gt300"]["true_minus_decoy"]
    w29a_td_300 = w29a_spec_15["same_mass_decoy_gt300"]["true_minus_decoy"]
    rx_td_500 = rx_spec_15["same_mass_decoy_gt500"]["true_minus_decoy"]
    w29a_td_500 = w29a_spec_15["same_mass_decoy_gt500"]["true_minus_decoy"]
    rx_iso_all = rx_spec_15["same_formula_isomer_all"]["true_minus_decoy"]
    w29a_iso_all = w29a_spec_15["same_formula_isomer_all"]["true_minus_decoy"]
    rx_iso_500 = rx_spec_15["same_formula_isomer_gt500"]["true_minus_decoy"]
    w29a_iso_500 = w29a_spec_15["same_formula_isomer_gt500"]["true_minus_decoy"]
    rx_u_all = rx_spec_15["same_mass_decoy_all"]["mean_unique_masses"]
    w29a_u_all = w29a_spec_15["same_mass_decoy_all"]["mean_unique_masses"]
    rx_u_500 = rx_spec_15["same_mass_decoy_gt500"]["mean_unique_masses"]
    w29a_u_500 = w29a_spec_15["same_mass_decoy_gt500"]["mean_unique_masses"]

    kill_gate = {
        "true_minus_decoy_all_ge_w29a": bool(rx_td_all >= w29a_td_all),
        "true_minus_decoy_gt300_ge_w29a": bool(rx_td_300 >= w29a_td_300),
        "true_minus_decoy_gt500_ge_w29a_plus_0_005": bool(rx_td_500 >= w29a_td_500 + 0.005),
        "same_formula_isomer_all_ge_w29a": bool(rx_iso_all >= w29a_iso_all),
        "same_formula_isomer_gt500_ge_w29a": bool(rx_iso_500 >= w29a_iso_500),
        "unique_masses_all_le_w29a": bool(rx_u_all <= w29a_u_all),
        "unique_masses_gt500_le_w29a": bool(rx_u_500 <= w29a_u_500),
        "speed_le_5ms_per_mol": bool(ms_per_mol <= 5.0),
        "stereo_invariance_zero": bool(stereo_chk["pass"]),
    }
    kill_gate["ALL_PASS"] = all(kill_gate.values())

    report = {
        "schema_version": "w31a_step0_oracle_coverage/v2_decoy_controlled",
        "pack_dir": str(args.pack_dir),
        "casmi_files_read": 0,
        "seed": int(args.seed),
        "decoy_seed": int(args.decoy_seed),
        "n_unique_val_mols": n_mols,
        "max_frags": RX.MAX_FRAGS,
        "featurization_speed": {
            "fiora_v2_seconds": round(t_v2, 3),
            "fiora_v2_ms_per_mol": round(1000.0 * t_v2 / max(n_mols, 1), 3),
            "fiora_g3_ms_per_mol": round(g3_ms_per_mol, 3),
            "ringexo_v4_seconds": round(t_rx, 3),
            "ringexo_v4_ms_per_mol": round(ms_per_mol, 3),
            "ringexo_v4_mean_frags": round(float(np.mean([g.n_frags for g in valid_graphs])), 2),
            "ringexo_v4_mean_rings": round(float(np.mean([g.n_rings for g in valid_graphs])), 2),
            "ringexo_v4_mean_lg_edges": round(float(np.mean([g.n_lg_edges for g in valid_graphs])), 2),
            "speed_ratio_rx_over_g3": round(ms_per_mol / max(g3_ms_per_mol, 1e-6), 3),
        },
        "frag_type_counts": {str(i): int(ft_totals[i]) for i in range(RX.N_FRAG_TYPES)},
        "decoy_controlled_fragment_specificity_15mDa_20ppm": {
            "note": "STRICT fragment-only audit: RingExo excludes isomer-invariant parent adduct dissociation ([M-H]-/[M+H]+) and discrete counterions (HCOO-/Cl-/K+); w29a is scored with all its slots (which emits no intact-parent slot, making RingExo's exclusion conservative).",
            "ringexo_v4": rx_spec_15,
            "w29a_fiora_g3": w29a_spec_15,
            "delta_rx_minus_w29a": {
                "true_minus_decoy_all": round(rx_td_all - w29a_td_all, 5),
                "true_minus_decoy_gt300": round(rx_td_300 - w29a_td_300, 5),
                "true_minus_decoy_gt500": round(rx_td_500 - w29a_td_500, 5),
                "same_formula_isomer_all": round(rx_iso_all - w29a_iso_all, 5),
                "same_formula_isomer_gt300": round(
                    rx_spec_15["same_formula_isomer_gt300"]["true_minus_decoy"]
                    - w29a_spec_15["same_formula_isomer_gt300"]["true_minus_decoy"],
                    5,
                ),
                "same_formula_isomer_gt500": round(rx_iso_500 - w29a_iso_500, 5),
                "unique_masses_all": round(rx_u_all - w29a_u_all, 1),
                "unique_masses_gt500": round(rx_u_500 - w29a_u_500, 1),
            },
        },
        "decoy_controlled_fragment_specificity_10mDa_15ppm": {
            "note": "STRICT fragment-only audit at tighter 10 mDa / 15 ppm tolerance (same conservative RingExo exclusion vs all w29a slots).",
            "ringexo_v4": rx_spec_10,
            "w29a_fiora_g3": w29a_spec_10,
            "delta_rx_minus_w29a": {
                "true_minus_decoy_all": round(
                    rx_spec_10["same_mass_decoy_all"]["true_minus_decoy"]
                    - w29a_spec_10["same_mass_decoy_all"]["true_minus_decoy"],
                    5,
                ),
                "true_minus_decoy_gt300": round(
                    rx_spec_10["same_mass_decoy_gt300"]["true_minus_decoy"]
                    - w29a_spec_10["same_mass_decoy_gt300"]["true_minus_decoy"],
                    5,
                ),
                "true_minus_decoy_gt500": round(
                    rx_spec_10["same_mass_decoy_gt500"]["true_minus_decoy"]
                    - w29a_spec_10["same_mass_decoy_gt500"]["true_minus_decoy"],
                    5,
                ),
                "same_formula_isomer_all": round(
                    rx_spec_10["same_formula_isomer_all"]["true_minus_decoy"]
                    - w29a_spec_10["same_formula_isomer_all"]["true_minus_decoy"],
                    5,
                ),
                "same_formula_isomer_gt500": round(
                    rx_spec_10["same_formula_isomer_gt500"]["true_minus_decoy"]
                    - w29a_spec_10["same_formula_isomer_gt500"]["true_minus_decoy"],
                    5,
                ),
            },
        },
        "raw_coverage_with_parent_normalization": {
            "note": "Includes non-isomer-discriminating parent adduct dissociation ([M-H]-/[M+H]+) and counterions (HCOO-/Cl-/K+) used for total intensity normalization; DO NOT confuse with isomer-discriminating specificity above.",
            "val_non_e180_15mDa_20ppm": rx_non_15_raw,
            "val_non_e180_10mDa_15ppm": rx_non_10_raw,
            "val_e180_15mDa_20ppm": rx_e180_15_raw,
        },
        "stereo_invariance": stereo_chk,
        "step0_kill_gate": kill_gate,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if kill_gate["ALL_PASS"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
