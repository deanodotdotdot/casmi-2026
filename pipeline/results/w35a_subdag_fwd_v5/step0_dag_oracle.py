#!/usr/bin/env python3
"""Step-0 (0.0 CU) Physics Proof for Wave 35A (`SubDAG-512` Hierarchical 3-Cut Fragmentation-DAG).

Compares `SubDAG-512` directly head-to-head against production `FIORA-G3` (`384` flat frags) on:
  1. Exact `15 mDa / 20 ppm` and `10 mDa / 15 ppm` oracle fragment intensity coverage on held-out
     `val_non_e180` (`2,500`) and `val_e180` (`800`) spectra (`all`, `>300 Da`, **`>500 Da`**, per-adduct).
  2. Constitutional-isomer mass-grid specificity (`true_cov`, `wrong_isomer_cov`, `specificity_gap`,
     and mean unique active slot masses/mol) so we prove coverage gains come from REAL cascade
     physics, NOT mass-grid bloat!
  3. Pure-RDKit CPU featurization speed (`ms/SMILES`, target `<= 3.5 ms/SMILES`, `MASS_SPEC_DISABLE_FAST_CHEM=1`).
  4. DAG depth/edge statistics and 100% bit-exact stereo invariance (`strip_stereo` vs raw chiral SMILES).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ["MASS_SPEC_DISABLE_FAST_CHEM"] = "1"
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.fiora_g3 import chemistry as C3  # noqa: E402
from pipeline.results.w35a_subdag_fwd_v5 import dag_chemistry as DAG  # noqa: E402

DEFAULT_PACK = Path("/home/dean/mass-spec-w28a-massformer-bidir-np/build/w28a_massformer_bidir_np/pack")
RES_DIR = Path(__file__).resolve().parent


def _slot_masses_g3(g: Any, aid: int, pmz: float) -> np.ndarray:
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
    return np.sort(np.concatenate(slot_list)) if slot_list else np.empty(0, dtype=np.float64)


def _slot_masses_dag(g: DAG.SubDAGGraph, aid: int, pmz: float, *, use_ee_mask: bool = True) -> np.ndarray:
    # Include Node 0 ONLY for de-adducted intact M ions (ADDUCT_CARRIER_ON_PREC) + Nodes 1..n_frags-1!
    if g.n_frags <= 0:
        return np.empty(0, dtype=np.float64)
    fm = g.frag_mass.astype(np.float64)
    fe = g.frag_elem.astype(np.int32)
    fk = g.frag_kind
    fd = g.frag_depth
    fC, fH, fO, fN = fe[:, 0], fe[:, 1], fe[:, 2], fe[:, 3]
    is_prec = fk == 0
    is_loss = (fk == 8) | (fk == 9)
    slot_list = []
    for ci in range(DAG.N_CARRIERS):
        r = int(DAG.ADDUCT_CARRIER_REQ[aid, ci])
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
        if DAG.ADDUCT_CARRIER_ON_LOSS[aid, ci] == 0:
            ok &= ~is_loss
        if DAG.ADDUCT_CARRIER_ON_PREC[aid, ci] == 0:
            ok &= ~is_prec
        if use_ee_mask:
            ok &= DAG.DEPTH_CARRIER_MASK[fd, ci]
        h_used = int(DAG.CARRIER_REQ_H_USED[r])
        for hi, (hs, hda) in enumerate(zip(DAG.H_SHIFT_COUNTS, DAG.H_SHIFT_DA)):
            ok_h = ok & ((fH - h_used + hs) >= 0)
            if use_ee_mask:
                ok_h &= DAG.FRAG_KIND_HSHIFT_MASK[fk, hi]
            if ok_h.any():
                cand = fm[ok_h] + float(DAG.ADDUCT_CARRIER_OFFSETS[aid, ci]) + float(hda)
                cand = cand[(cand >= DAG.MIN_FRAG_MZ) & (cand <= pmz + 2.5)]
                if cand.size:
                    slot_list.append(cand)
    return np.sort(np.concatenate(slot_list)) if slot_list else np.empty(0, dtype=np.float64)


def _cov_from_smz(smz: np.ndarray, mz: np.ndarray, it: np.ndarray, tol_da: float, tol_ppm: float) -> float:
    if smz.size == 0 or mz.size == 0:
        return 0.0
    idx = np.searchsorted(smz, mz)
    d1 = np.where(idx < len(smz), np.abs(smz[np.minimum(idx, len(smz) - 1)] - mz), 1e9)
    d0 = np.where(idx > 0, np.abs(smz[np.maximum(idx - 1, 0)] - mz), 1e9)
    md = np.minimum(d0, d1)
    tol = np.maximum(tol_da, tol_ppm * 1e-6 * mz)
    return float(it[md <= tol].sum())


def _eval_oracle(
    indices: np.ndarray,
    sp: dict[str, np.ndarray],
    gmap: dict[int, Any],
    *,
    kind: str,
    tol_da: float,
    tol_ppm: float,
    use_ee_mask: bool = True,
) -> dict[str, Any]:
    ptr, pmz_all, pint_all = sp["peak_ptr"], sp["peak_mz"], sp["peak_int"]
    cov_all, cov_gt300, cov_gt500 = [], [], []
    uniq_m_counts = []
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

        smz = _slot_masses_g3(g, aid, pmz) if kind == "g3" else _slot_masses_dag(g, aid, pmz, use_ee_mask=use_ee_mask)
        c = _cov_from_smz(smz, mz, it, tol_da, tol_ppm)
        # Count distinct 10 mDa mass bins occupied by the theoretical mass grid (measures grid density!)
        uniq_m_counts.append(int(np.unique(np.round(smz * 100.0)).size) if smz.size else 0)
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
        "mean_unique_10mDa_bins": round(float(np.mean(uniq_m_counts)) if uniq_m_counts else 0.0, 1),
        "by_adduct": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_add.items()) if len(v) >= 20},
    }


def _eval_isomer_specificity(
    indices: np.ndarray,
    sp: dict[str, np.ndarray],
    mols_df: Any,
    g3_map: dict[int, Any],
    dag_map: dict[int, Any],
    dag_ee_map: dict[int, Any],
    *,
    tol_da: float = 0.015,
    tol_ppm: float = 20.0,
) -> dict[str, Any]:
    """Constitutional-isomer mass-grid specificity check (exact same formula, different IK14!)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    # Group unique val mols by exact molecular formula
    by_form: dict[str, list[int]] = {}
    for mi in g3_map:
        m = Chem.MolFromSmiles(str(mols_df.loc[mi, "canonical_smiles"]))
        if m is not None:
            f = rdMolDescriptors.CalcMolFormula(m)
            by_form.setdefault(f, []).append(mi)

    # Map each val mol to a distinct same-formula constitutional isomer partner
    iso_partner: dict[int, int] = {}
    for _f, mis in by_form.items():
        if len(mis) >= 2:
            for k, mi in enumerate(mis):
                pj = mis[(k + 1) % len(mis)]
                if str(mols_df.loc[mi, "ik14"])[:14] != str(mols_df.loc[pj, "ik14"])[:14]:
                    iso_partner[mi] = pj

    ptr, pmz_all, pint_all = sp["peak_ptr"], sp["peak_mz"], sp["peak_int"]
    res: dict[str, dict[str, list[float]]] = {
        k: {"true": [], "iso": [], "true_gt500": [], "iso_gt500": []}
        for k in ("fiora_g3", "subdag_ee", "subdag_full5h", "subdag_no_dloss_ee")
    }
    for si in indices:
        mi = int(sp["mol_idx"][si])
        pj = iso_partner.get(mi)
        if pj is None:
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
        gt500 = float(mols_df.loc[mi, "mol_mass"]) > 500.0

        configs = [
            ("fiora_g3", _slot_masses_g3(g3_map[mi], aid, pmz), _slot_masses_g3(g3_map[pj], aid, pmz)),
            ("subdag_ee", _slot_masses_dag(dag_map[mi], aid, pmz, use_ee_mask=True), _slot_masses_dag(dag_map[pj], aid, pmz, use_ee_mask=True)),
            ("subdag_full5h", _slot_masses_dag(dag_map[mi], aid, pmz, use_ee_mask=False), _slot_masses_dag(dag_map[pj], aid, pmz, use_ee_mask=False)),
            ("subdag_no_dloss_ee", _slot_masses_dag(dag_ee_map[mi], aid, pmz, use_ee_mask=True), _slot_masses_dag(dag_ee_map[pj], aid, pmz, use_ee_mask=True)),
        ]
        for nm, sm_t, sm_i in configs:
            ct = _cov_from_smz(sm_t, mz, it, tol_da, tol_ppm)
            ci = _cov_from_smz(sm_i, mz, it, tol_da, tol_ppm)
            res[nm]["true"].append(ct)
            res[nm]["iso"].append(ci)
            if gt500:
                res[nm]["true_gt500"].append(ct)
                res[nm]["iso_gt500"].append(ci)

    out: dict[str, Any] = {}
    for nm, d in res.items():
        mt = float(np.mean(d["true"])) if d["true"] else 0.0
        mi_v = float(np.mean(d["iso"])) if d["iso"] else 0.0
        mt5 = float(np.mean(d["true_gt500"])) if d["true_gt500"] else 0.0
        mi5 = float(np.mean(d["iso_gt500"])) if d["iso_gt500"] else 0.0
        out[nm] = {
            "n_isomer_spectra": len(d["true"]),
            "true_cov": round(mt, 5),
            "wrong_isomer_cov": round(mi_v, 5),
            "specificity_gap": round(mt - mi_v, 5),
            "n_gt500": len(d["true_gt500"]),
            "true_cov_gt500": round(mt5, 5),
            "wrong_isomer_cov_gt500": round(mi5, 5),
            "specificity_gap_gt500": round(mt5 - mi5, 5),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Step-0 oracle coverage, specificity & speed check for SubDAG-512.")
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--n-non-e180", type=int, default=2500)
    ap.add_argument("--n-e180", type=int, default=800)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--out-json", type=Path, default=RES_DIR / "step0_dag_oracle.json")
    args = ap.parse_args(argv)

    mols = pq.read_table(args.pack_dir / "molecules.parquet", columns=["mol_idx", "canonical_smiles", "ik14", "mol_mass", "is_val"]).to_pandas()
    mols = mols.sort_values("mol_idx").reset_index(drop=True)
    with np.load(args.pack_dir / "spectra.npz", allow_pickle=False) as npz:
        sp = {k: npz[k] for k in npz.files}

    rng = np.random.default_rng(args.seed)
    val_non = np.flatnonzero(sp["is_val"].astype(bool) & (~sp["is_e180"].astype(bool)))
    val_e180 = np.flatnonzero(sp["is_val"].astype(bool) & sp["is_e180"].astype(bool))
    pick_non = rng.choice(val_non, size=min(args.n_non_e180, len(val_non)), replace=False)
    pick_e180 = rng.choice(val_e180, size=min(args.n_e180, len(val_e180)), replace=False)
    uniq_midx = sorted(set(int(sp["mol_idx"][i]) for i in np.concatenate([pick_non, pick_e180])))
    n_mols = len(uniq_midx)

    # 1. Exact pure-RDKit speed benchmark: FIORA-G3 vs SubDAG-512 (with & without daughter losses)
    t0 = time.perf_counter()
    g3_map = {mi: C3.featurize_molecule(str(mols.loc[mi, "canonical_smiles"]), max_frags=C3.MAX_FRAGS) for mi in uniq_midx}
    t_g3 = time.perf_counter() - t0

    t0 = time.perf_counter()
    dag_map = {mi: DAG.featurize_subdag(str(mols.loc[mi, "canonical_smiles"]), include_daughter_losses=True) for mi in uniq_midx}
    t_dag = time.perf_counter() - t0

    t0 = time.perf_counter()
    dag_nodl_map = {mi: DAG.featurize_subdag(str(mols.loc[mi, "canonical_smiles"]), include_daughter_losses=False) for mi in uniq_midx}
    t_dag_nodl = time.perf_counter() - t0

    # Stereo bit-exact check on chiral molecules
    chiral_pairs = [
        ("O=C(O)[C@@H](N)Cc1ccc(O)cc1", "O=C(O)[C@H](N)Cc1ccc(O)cc1"),
        ("C[C@@H]1O[C@@H](O[C@H]2[C@H](O)[C@@H](O)[C@H](O)O[C@@H]2CO)[C@H](O)[C@H](O)[C@H]1O",
         "C[C@H]1O[C@H](O[C@@H]2[C@@H](O)[C@H](O)[C@@H](O)O[C@H]2CO)[C@@H](O)[C@@H](O)[C@@H]1O"),
    ]
    stereo_exact = True
    for s1, s2 in chiral_pairs:
        a = DAG.featurize_subdag(s1)
        b = DAG.featurize_subdag(s2)
        assert a is not None and b is not None
        for attr in ("atom_cat", "atom_cont", "bond_u", "bond_v", "bond_cat", "frag_depth", "frag_kind", "frag_mask_lo", "frag_mask_hi", "frag_mass", "frag_elem", "dag_src", "dag_dst", "dag_edge_kind", "dag_edge_dmz"):
            if not np.array_equal(getattr(a, attr), getattr(b, attr)):
                stereo_exact = False

    # DAG topology stats
    valid_dags = [g for g in dag_map.values() if g is not None]
    d_counts = np.zeros(4, dtype=np.float64)
    for g in valid_dags:
        for d in range(4):
            d_counts[d] += float((g.frag_depth == d).sum())
    d_counts /= max(len(valid_dags), 1)
    # Check strictly acyclic depth[src] < depth[dst] on every DAG
    acyclic_ok = all(
        (g.n_dag_edges == 0) or bool(np.all(g.frag_depth[g.dag_src] < g.frag_depth[g.dag_dst]))
        for g in valid_dags
    )

    # 2. Oracle coverage at 15 mDa / 20 ppm and 10 mDa / 15 ppm
    g3_non15 = _eval_oracle(pick_non, sp, g3_map, kind="g3", tol_da=0.015, tol_ppm=20.0)
    dag_ee_non15 = _eval_oracle(pick_non, sp, dag_map, kind="dag", tol_da=0.015, tol_ppm=20.0, use_ee_mask=True)
    dag_5h_non15 = _eval_oracle(pick_non, sp, dag_map, kind="dag", tol_da=0.015, tol_ppm=20.0, use_ee_mask=False)
    dag_nd_non15 = _eval_oracle(pick_non, sp, dag_nodl_map, kind="dag", tol_da=0.015, tol_ppm=20.0, use_ee_mask=True)

    g3_non10 = _eval_oracle(pick_non, sp, g3_map, kind="g3", tol_da=0.010, tol_ppm=15.0)
    dag_ee_non10 = _eval_oracle(pick_non, sp, dag_map, kind="dag", tol_da=0.010, tol_ppm=15.0, use_ee_mask=True)
    dag_nd_non10 = _eval_oracle(pick_non, sp, dag_nodl_map, kind="dag", tol_da=0.010, tol_ppm=15.0, use_ee_mask=True)

    g3_e180 = _eval_oracle(pick_e180, sp, g3_map, kind="g3", tol_da=0.015, tol_ppm=20.0)
    dag_ee_e180 = _eval_oracle(pick_e180, sp, dag_map, kind="dag", tol_da=0.015, tol_ppm=20.0, use_ee_mask=True)

    # 3. Constitutional-isomer mass-grid specificity
    spec_rep = _eval_isomer_specificity(pick_non, sp, mols, g3_map, dag_map, dag_nodl_map, tol_da=0.015, tol_ppm=20.0)

    report = {
        "schema_version": "w35a_step0_dag_oracle/v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "casmi_files_read": 0,
        "pure_rdkit_only": True,
        "stereo_bit_exact": stereo_exact,
        "dag_strictly_acyclic": acyclic_ok,
        "n_unique_val_mols": n_mols,
        "featurization_speed": {
            "fiora_g3_ms_per_mol": round(1000.0 * t_g3 / max(n_mols, 1), 3),
            "subdag_512_ms_per_mol": round(1000.0 * t_dag / max(n_mols, 1), 3),
            "subdag_512_nodl_ms_per_mol": round(1000.0 * t_dag_nodl / max(n_mols, 1), 3),
            "speedup_vs_fiora_g3": round(t_g3 / max(t_dag, 1e-9), 3),
            "fiora_g3_mean_frags": round(float(np.mean([g.n_frags for g in g3_map.values() if g is not None])), 2),
            "subdag_512_mean_frags": round(float(np.mean([g.n_frags for g in valid_dags])), 2),
            "subdag_512_mean_dag_edges": round(float(np.mean([g.n_dag_edges for g in valid_dags])), 2),
            "subdag_512_mean_depth_counts": {f"depth_{d}": round(float(d_counts[d]), 2) for d in range(4)},
        },
        "val_non_e180_15mDa_20ppm": {
            "fiora_g3": g3_non15,
            "subdag_512_ee": dag_ee_non15,
            "subdag_512_full5h": dag_5h_non15,
            "subdag_512_nodl_ee": dag_nd_non15,
            "delta_ee_vs_g3_all": round(dag_ee_non15["all"] - g3_non15["all"], 5),
            "delta_ee_vs_g3_gt300": round(dag_ee_non15["gt300"] - g3_non15["gt300"], 5),
            "delta_ee_vs_g3_gt500": round(dag_ee_non15["gt500"] - g3_non15["gt500"], 5),
            "delta_nodl_ee_vs_g3_gt500": round(dag_nd_non15["gt500"] - g3_non15["gt500"], 5),
        },
        "val_non_e180_10mDa_15ppm": {
            "fiora_g3": g3_non10,
            "subdag_512_ee": dag_ee_non10,
            "subdag_512_nodl_ee": dag_nd_non10,
            "delta_ee_vs_g3_all": round(dag_ee_non10["all"] - g3_non10["all"], 5),
            "delta_ee_vs_g3_gt300": round(dag_ee_non10["gt300"] - g3_non10["gt300"], 5),
            "delta_ee_vs_g3_gt500": round(dag_ee_non10["gt500"] - g3_non10["gt500"], 5),
        },
        "val_e180_15mDa_20ppm": {
            "fiora_g3": g3_e180,
            "subdag_512_ee": dag_ee_e180,
            "delta_ee_vs_g3_all": round(dag_ee_e180["all"] - g3_e180["all"], 5),
        },
        "constitutional_isomer_specificity_15mDa": spec_rep,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
