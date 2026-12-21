"""Runtime shortlist scorer for APRIOR (`log P(observed_adduct_class | candidate_structure)`).

For each active shortlisted molecule `m`:
  1. Collects the unique observed ESI adduct classes `C_m` from the molecule's query spectra
     (mapped via `ADDUCT_TO_CLASS` after `clean.adducts.norm_adduct`).
  2. Extracts structure-only RDKit features ONCE per unique shortlisted SMILES.
  3. Evaluates only the adduct heads needed for `m`, computing `raw(m, j) = mean_{c in C_m} log P(c | S_j)`.
  4. Fills any unparseable SMILES with the molecule's finite shortlist mean (neutral contribution = `0.0`).
  5. Centers within each molecule's shortlist: `centered(m, j) = raw(m, j) - mean_{j' in short_m} raw(m, j')`,
     guaranteeing exact mean `0.0` per molecule (`abs(mean) < 1e-12`) so shortlist-vs-non-shortlist boundary
     is 100% preserved!
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from clean.adducts import norm_adduct
from pipeline.aprior import ADDUCT_TO_CLASS
from pipeline.aprior.features import featurize_smiles_batch
from pipeline.aprior.model import ApriorGBDTModel


def observed_classes_per_molecule(spectra: Mapping[str, Any], n_molecules: int) -> list[tuple[str, ...]]:
    """Map each molecule `0 .. n_molecules - 1` to its sorted tuple of unique observed APRIOR adduct classes."""
    smol = np.asarray(spectra["mol"], dtype=np.int64)
    adducts = spectra["adduct"]
    sets: list[set[str]] = [set() for _ in range(int(n_molecules))]
    for mi, raw_a in zip(smol.tolist(), adducts):
        if 0 <= mi < n_molecules and raw_a is not None:
            na = norm_adduct(str(raw_a))
            cls = ADDUCT_TO_CLASS.get(na if na else str(raw_a).strip())
            if cls is not None:
                sets[mi].add(cls)
    return [tuple(sorted(s)) for s in sets]


def score_shortlist(
    model_or_path: ApriorGBDTModel | str | Path,
    mol: np.ndarray,
    short: np.ndarray,
    short_smiles: Sequence[str | None],
    spectra: Mapping[str, Any],
    n_molecules: int,
    *,
    processes: int = 1,
    use_numba: bool = True,
    log=print,
) -> dict[str, Any]:
    """Compute within-molecule shortlist-centered APRIOR `log P(adduct | structure)` scores.

    Returns dict with:
      - `aprior_centered`: `(n_short,)` float64 (exact mean `0.0` per molecule)
      - `aprior_raw`: `(n_short,)` float64 (`NaN` for unmapped/unparseable rows)
      - `valid_smiles`: `(n_short,)` bool
      - `info`: timing, counts, and SHA-256 provenance dict
    """
    t0 = time.monotonic()
    model = model_or_path if isinstance(model_or_path, ApriorGBDTModel) else ApriorGBDTModel.load(model_or_path)
    t_load = time.monotonic() - t0

    mol_arr = np.asarray(mol, dtype=np.int64)
    short_arr = np.asarray(short, dtype=np.int64)
    n_short = int(len(short_arr))
    if len(short_smiles) != n_short:
        raise ValueError(f"short_smiles length {len(short_smiles)} != len(short) {n_short}")

    centered = np.zeros(n_short, dtype=np.float64)
    raw_out = np.full(n_short, np.nan, dtype=np.float64)
    valid_smiles = np.zeros(n_short, dtype=bool)
    if n_short == 0:
        return {
            "aprior_centered": centered,
            "aprior_raw": raw_out,
            "valid_smiles": valid_smiles,
            "info": {
                "model_path": model.source_path,
                "model_sha256": model.sha256,
                "adduct_classes": list(model.adduct_classes),
                "counts": {"shortlist_rows": 0, "unique_smiles": 0, "molecules_scored": 0, "rows_unparseable": 0},
                "timing_s": {"load": round(t_load, 2), "featurize": 0.0, "predict": 0.0},
                "seconds": round(time.monotonic() - t0, 2),
            },
        }

    s_mol = mol_arr[short_arr]
    mol_classes = observed_classes_per_molecule(spectra, n_molecules)
    # Keep only classes present in the loaded model
    model_cls_set = set(model.heads.keys())
    mol_active_cls = [tuple(c for c in cs if c in model_cls_set) for cs in mol_classes]
    mol_has_cls = np.array([len(cs) > 0 for cs in mol_active_cls], dtype=bool)
    row_active = mol_has_cls[s_mol]

    # Deduplicate SMILES only over rows belonging to molecules with >=1 mapped adduct class
    t_f = time.monotonic()
    active_idx = np.flatnonzero(row_active)
    smis_active = ["" if short_smiles[i] is None else str(short_smiles[i]) for i in active_idx.tolist()]
    uniq_smis = sorted(set(smis_active))
    smi_to_u = {s: i for i, s in enumerate(uniq_smis)}
    row_u = np.fromiter((smi_to_u[s] for s in smis_active), dtype=np.int64, count=len(active_idx))

    u_x, u_ok = featurize_smiles_batch(uniq_smis, processes=processes, deduplicate=False)
    t_feat = time.monotonic() - t_f

    # Predict ONLY the adduct classes that actually appear in this batch!
    t_p = time.monotonic()
    needed_classes = sorted({c for mi in np.unique(s_mol[active_idx]).tolist() for c in mol_active_cls[mi]})
    u_logp: dict[str, np.ndarray] = {}
    valid_u_idx = np.flatnonzero(u_ok)
    if len(valid_u_idx) > 0:
        x_valid = u_x[valid_u_idx]
        for c in needed_classes:
            arr_u = np.full(len(uniq_smis), np.nan, dtype=np.float64)
            arr_u[valid_u_idx] = model.predict_log_proba_class(x_valid, c, use_numba=use_numba)
            u_logp[c] = arr_u
    else:
        for c in needed_classes:
            u_logp[c] = np.full(len(uniq_smis), np.nan, dtype=np.float64)

    # Compute per-row mean log P across molecule's observed adduct classes, then center per molecule
    valid_smiles[active_idx] = u_ok[row_u]
    ok_active = active_idx[u_ok[row_u]]
    ok_u = row_u[u_ok[row_u]]

    # Group active rows by molecule
    if len(ok_active) > 0:
        ok_mol = s_mol[ok_active]
        ord_m = np.argsort(ok_mol, kind="stable")
        ok_active_s = ok_active[ord_m]
        ok_u_s = ok_u[ord_m]
        ok_mol_s = ok_mol[ord_m]
        seg = np.flatnonzero(np.r_[True, ok_mol_s[1:] != ok_mol_s[:-1]])
        ends = np.r_[seg[1:], len(ok_mol_s)]
        for lo, hi in zip(seg.tolist(), ends.tolist()):
            mi = int(ok_mol_s[lo])
            rr = ok_active_s[lo:hi]
            uu = ok_u_s[lo:hi]
            cs = mol_active_cls[mi]
            acc = np.zeros(len(rr), dtype=np.float64)
            for c in cs:
                acc += u_logp[c][uu]
            acc /= float(len(cs))
            raw_out[rr] = acc
            # Center over all finite rows of this molecule's shortlist; unparseable rows stay 0.0 (exact shortlist mean!)
            centered[rr] = acc - float(np.mean(acc))
    t_pred = time.monotonic() - t_p

    mols_scored = int(len(np.unique(s_mol[ok_active]))) if len(ok_active) > 0 else 0
    n_unparse = int(len(active_idx) - len(ok_active))
    total_s = round(time.monotonic() - t0, 2)
    info = {
        "model_path": model.source_path,
        "model_sha256": model.sha256,
        "adduct_classes": list(model.adduct_classes),
        "classes_evaluated": needed_classes,
        "counts": {
            "shortlist_rows": n_short,
            "active_rows": int(len(active_idx)),
            "unique_smiles": int(len(uniq_smis)),
            "molecules_scored": mols_scored,
            "rows_scored": int(len(ok_active)),
            "rows_unparseable": n_unparse,
        },
        "timing_s": {
            "load": round(t_load, 2),
            "featurize": round(t_feat, 2),
            "predict": round(t_pred, 2),
        },
        "seconds": total_s,
    }
    log(
        f"  APRIOR: scored {len(ok_active):,}/{n_short:,} shortlisted rows ({mols_scored:,} mols, "
        f"{len(uniq_smis):,} unique SMILES, {len(needed_classes)} adduct classes) in {total_s} s "
        f"(featurize {info['timing_s']['featurize']} s, predict {info['timing_s']['predict']} s)"
    )
    return {
        "aprior_centered": centered,
        "aprior_raw": raw_out,
        "valid_smiles": valid_smiles,
        "info": info,
    }
