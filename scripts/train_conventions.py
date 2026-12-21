"""Train conventions measured on the file, for the cleaning step: (1) how train's inchikey14 relates to the plain and the
tautomer-canonical InChIKey of normalized_smiles and how slow the tautomer step is; (2) what collision_energy_ev
holds per units value; (3) train's full adduct vocabulary against the 20-entry table.

Run: .venv/bin/python -I scripts/train_conventions.py
"""
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_raw as A  # noqa: E402

pd.set_option("display.width", 250)
TRAIN = Path(__file__).resolve().parent.parent / "data" / "competition" / "train.parquet"
t = pq.read_table(TRAIN, columns=["ingest_lib", "normalized_smiles", "inchikey14", "adduct", "precursor_mz", "collision_energy_ev",
                                   "collision_energy_orig", "collision_energy_orig_units"]).to_pandas()

# ---- 1. keys ----
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog("rdApp.*")
rng = np.random.default_rng(0)
mols = t.drop_duplicates("normalized_smiles")[["normalized_smiles", "inchikey14"]].sample(3000, random_state=0)
te = rdMolStandardize.TautomerEnumerator()
plain, taut, dt = [], [], []
for smi in mols["normalized_smiles"]:
    m = Chem.MolFromSmiles(smi)
    plain.append(Chem.MolToInchiKey(m)[:14] if m else None)
    t0 = time.time()
    try:
        mc = te.Canonicalize(m)
        taut.append(Chem.MolToInchiKey(mc)[:14])
    except Exception as e:  # noqa: BLE001
        taut.append(None)
    dt.append(time.time() - t0)
mols = mols.assign(plain=plain, taut=taut, dt=dt)
print("== 1. molecule keys on 3,000 distinct train structures ==")
print("column == plain InChIKey14(normalized_smiles):", f"{(mols.inchikey14 == mols.plain).mean():.4f}")
print("column == tautomer-canonical key:            ", f"{(mols.inchikey14 == mols.taut).mean():.4f}")
print("plain == tautomer-canonical key:             ", f"{(mols.plain == mols.taut).mean():.4f}")
print("tautomer step: median", f"{np.median(dt)*1000:.1f} ms, p99 {np.percentile(dt, 99)*1000:.0f} ms, max {max(dt):.1f} s, total {sum(dt):.0f} s for 3,000 -> ~{sum(dt)/3000*277566/60:.0f} min single-core for all of train")
ex = mols[(mols.inchikey14 != mols.plain)].head(5)
print("examples where the column differs from the plain key:\n", ex[["normalized_smiles", "inchikey14", "plain", "taut"]].to_string(index=False))

# ---- 2. energy conventions ----
ev_null = t["collision_energy_ev"].isna()
ev_first = t["collision_energy_ev"].map(lambda v: float(v[0]) if v is not None and len(v) else np.nan)
ev_len = t["collision_energy_ev"].map(lambda v: len(v) if v is not None else 0)
orig_num = t["collision_energy_orig"].map(lambda s: float(re.search(r"[-+]?\d*\.?\d+", s).group(0)) if isinstance(s, str) and re.search(r"\d", s) else np.nan)
print("\n== 2. collision energy columns by units ==")
g = pd.DataFrame({"units": t["collision_energy_orig_units"].fillna("<null>"), "ev_null": ev_null, "ev_len": ev_len,
                  "ev_first": ev_first, "orig_num": orig_num, "mz": t["precursor_mz"]})
print(g.groupby("units").agg(rows=("ev_null", "size"), ev_null=("ev_null", "mean"), stepped=("ev_len", lambda s: (s > 1).mean())).round(4).to_string())
for u in ["eV", "V", "NCE", "unknown"]:
    s = g[(g.units == u) & ~g.ev_null & g.orig_num.notna()]
    if u == "NCE":
        agree = np.isclose(s.ev_first, s.orig_num.abs() * s.mz / 500, rtol=1e-3)
        print(f"NCE rows: ev_first == |NCE| * mz / 500 for {agree.mean():.4f} of {len(s):,}")
    else:
        agree = np.isclose(s.ev_first, s.orig_num.abs(), rtol=1e-6)
        print(f"{u} rows: ev_first == |number in orig| for {agree.mean():.4f} of {len(s):,}")
print("orig examples per units:")
for u in ["eV", "V", "NCE", "unknown", "<null>"]:
    print("  ", u, t.loc[g.units == u, "collision_energy_orig"].astype(str).value_counts().head(8).to_dict())

# ---- 3. adduct vocabulary ----
vc = t["adduct"].value_counts()
print("\n== 3. train adducts outside the 20-entry table ==")
print(vc[~vc.index.isin(A.ADDUCTS)].to_string())
print("rows outside table:", int(vc[~vc.index.isin(A.ADDUCTS)].sum()), "| distinct adducts in train:", len(vc))
