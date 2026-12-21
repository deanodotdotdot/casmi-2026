"""Recompute the precursor check on every train row and explain the failures.

For each row: neutral monoisotopic mass of the largest fragment of normalized_smiles (RDKit), predicted precursor
m/z from the adduct table, ppm difference to the file's precursor_mz. Rows whose adduct is not in the table are
reported separately. Failures (> 20 ppm) are broken down by library, adduct and the size of the error in Da,
which identifies the mechanism (isotope peak, wrong adduct, charged structure, salt). Writes
results/data_audit/train_precursor_check.json and prints the tables.

Run: .venv/bin/python -I scripts/train_precursor_check.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_raw as A  # noqa: E402

TRAIN = A.DATA / "competition" / "train.parquet"


def mass_of(smiles: str):
    """(exact mass of the largest fragment, formal charge, number of fragments) or None."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True)
    big = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    return ExactMolWt(big), Chem.GetFormalCharge(big), len(frags)


def main() -> None:
    """Compute, classify, report."""
    t = pq.read_table(TRAIN, columns=["ingest_lib", "normalized_smiles", "adduct", "precursor_mz", "precursor_error_ppm"]).to_pandas()
    smiles = t["normalized_smiles"].dropna().unique().tolist()
    with Pool(8) as pool:
        info = dict(zip(smiles, pool.map(mass_of, smiles, chunksize=2000)))
    t["mass"] = t["normalized_smiles"].map(lambda s: info.get(s, (np.nan,))[0] if isinstance(s, str) else np.nan)
    t["charge"] = t["normalized_smiles"].map(lambda s: info.get(s, (np.nan, np.nan))[1] if isinstance(s, str) and info.get(s) else np.nan)
    t["n_frags"] = t["normalized_smiles"].map(lambda s: info.get(s, (np.nan, np.nan, np.nan))[2] if isinstance(s, str) and info.get(s) else np.nan)
    known = t["adduct"].isin(A.ADDUCTS)
    z = t["adduct"].map(lambda a: abs(A.ADDUCTS[a][0]) if a in A.ADDUCTS else np.nan)
    n_m = t["adduct"].map(lambda a: A.ADDUCTS[a][1] if a in A.ADDUCTS else np.nan)
    shift = t["adduct"].map(lambda a: A.ADDUCTS[a][2] if a in A.ADDUCTS else np.nan)
    pred = (n_m * t["mass"] + shift) / z
    t["ppm"] = (t["precursor_mz"] - pred) / pred * 1e6
    t["da"] = t["precursor_mz"] - pred
    checkable = known & t["ppm"].notna()
    fail = checkable & (t["ppm"].abs() > 20)
    out = {"rows": int(len(t)), "adduct_in_table": int(known.sum()), "checkable": int(checkable.sum()),
           "pass_20ppm": int((checkable & ~fail).sum()), "fail_20ppm": int(fail.sum()),
           "ppm_quantiles_checkable": {q: float(t.loc[checkable, "ppm"].abs().quantile(q)) for q in (0.5, 0.9, 0.99, 0.999)}}
    print(json.dumps(out, indent=1))
    f = t[fail]
    by_lib = pd.DataFrame({"fail": f["ingest_lib"].value_counts(), "checkable": t.loc[checkable, "ingest_lib"].value_counts()}).fillna(0).astype(int)
    by_lib["fail_rate"] = (by_lib["fail"] / by_lib["checkable"]).round(4)
    print("\nfailures by library:\n", by_lib.sort_values("fail", ascending=False).to_string())
    by_add = pd.DataFrame({"fail": f["adduct"].value_counts(), "checkable": t.loc[checkable, "adduct"].value_counts()}).fillna(0).astype(int)
    by_add["fail_rate"] = (by_add["fail"] / by_add["checkable"]).round(4)
    print("\nfailures by adduct (top 15):\n", by_add.sort_values("fail", ascending=False).head(15).to_string())
    # mechanism: cluster the Da error
    da = f["da"]
    mech = Counter()
    for d, ch, nf in zip(da, f["charge"], f["n_frags"]):
        if ch != 0 and not np.isnan(ch):
            mech["charged structure (mass of the ion, not the neutral)"] += 1
        elif abs(abs(d) - 1.00336) < 0.01 or abs(abs(d) - 2.00671) < 0.01:
            mech["13C isotope peak selected as precursor (±1 or ±2 × 1.00336 Da)"] += 1
        elif abs(abs(d) - 1.00728) < 0.01:
            mech["off by one proton (adduct or polarity label wrong)"] += 1
        elif abs(d - 21.98194) < 0.01 or abs(d + 21.98194) < 0.01:
            mech["[M+Na]+ labelled as [M+H]+ or vice versa (±21.982 Da)"] += 1
        elif abs(abs(d) - 17.02655) < 0.01:
            mech["[M+NH4]+ vs [M+H]+ (±17.027 Da)"] += 1
        elif abs(abs(d) - 18.01056) < 0.01:
            mech["water loss vs intact (±18.011 Da)"] += 1
        elif abs(abs(d) - 0.00055) < 0.0002:
            mech["electron mass (0.00055 Da)"] += 1
        elif nf and nf > 1:
            mech["multi-fragment SMILES (salt or mixture)"] += 1
        elif abs(d) < 0.05:
            mech["small (< 0.05 Da): calibration"] += 1
        else:
            mech["other"] += 1
    print("\nmechanisms among failures:")
    for k, v in mech.most_common():
        print(f"  {v:7,}  {k}")
    out["failures_by_library"] = by_lib.sort_values("fail", ascending=False).to_dict(orient="index")
    out["failures_by_adduct"] = by_add.sort_values("fail", ascending=False).head(20).to_dict(orient="index")
    out["mechanisms"] = dict(mech)
    out["adducts_not_in_table"] = t.loc[~known, "adduct"].value_counts().head(20).to_dict()
    print("\nrows whose adduct is not in the 20-entry table:", int((~known).sum()), "| top:", list(out["adducts_not_in_table"].items())[:8])
    A.OUT.mkdir(parents=True, exist_ok=True)
    (A.OUT / "train_precursor_check.json").write_text(json.dumps(out, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
