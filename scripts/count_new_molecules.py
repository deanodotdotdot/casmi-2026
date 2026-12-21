"""Count the distinct molecules (InChIKey first block) the sources rated "yes" in data/DATA_AUDIT.md would add to train.

Every record of each rated source is read (no sampling) through the readers of scripts/audit_raw.py, the audit's
filters are applied (MS2 only, collisional activation, canonical adduct, precursor within 20 ppm of the structure
where checkable, source-specific exclusions), and the surviving keys are compared with train's inchikey14 set.

Run: uv run --with rdata --no-sync python -I scripts/count_new_molecules.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_raw as A  # noqa: E402

A.SAMPLE_BYTES = 10**10  # whole files

YES = {  # source-name substring -> extra predicate on the record (None: the generic filters only)
    "massbank_2026.03": lambda r: (r["ms_level"] == 2.0) and not re.search(r"EI|CI-|GC|QQ|-Q$|-IT$", r["instrument"] or ""),
    "gnps_library": None,
    "gnps_small: TUEBINGEN": None,
    "reframe:": None,
    "multims2": lambda r: (r["activation"] or "").upper() == "CID",
    "boku_flavonoids": None,
    "utrecht_endogenous": None,
    "expolib": None,
    "cbio_inhouse": lambda r: r["ms_level"] == 2.0,
    "cembio: merged_library.mgf": None,
    "mona: Alkaloids": None, "mona: BEH_C18": None, "mona: HCD_natural": None, "mona: TOF_alkaloids": None,
    "mona: Dipeptide": None,
    "mona: Vaniya-Fiehn": None,
    "tims_bench: plant_spikein_lib": None,
}
FLAGGED = {
    "gnps_small: N-ACYL-DIPEPTIDES": None,
    "gnps_small: GNPS-SYNTHESIS-CARNITINES": None,
    "gnps_small: GNPS-LIPID-MAPS": lambda r: "QQQ" not in (r["instrument"] or "") and "-d" not in (r["name"] or ""),
    "mona: MetaboBASE": lambda r: r["ms_level"] == 2.0,
    "snyder:": None,
    "margherita": None,
}


def keys_of(records, extra, mol_cache: dict) -> set[str]:
    """InChIKey first blocks of the records that pass the audit's filters."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt
    RDLogger.DisableLog("rdApp.*")
    keys = set()
    for r in records:
        if extra is not None and not extra(r):
            continue
        if r.get("peaks") is None:
            continue
        adduct = A.norm_adduct(r.get("adduct"))
        key14 = None
        ik = r.get("inchikey")
        if isinstance(ik, str) and re.match(r"^[A-Z]{14}-", ik.strip()):
            key14 = ik.strip()[:14]
        mass = None
        smi = r.get("smiles")
        if isinstance(smi, str) and smi and smi not in ("N/A", "n/a"):
            if smi not in mol_cache:
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:  # largest fragment, as the clean table would store it
                    frags = Chem.GetMolFrags(mol, asMols=True)
                    mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
                mol_cache[smi] = (Chem.MolToInchiKey(mol)[:14], ExactMolWt(mol), Chem.GetFormalCharge(mol)) if mol is not None else None
            c = mol_cache[smi]
            if c is not None:
                key14 = key14 or c[0]
                if c[2] == 0:
                    mass = c[1]
        if key14 is None:
            continue
        if adduct is None and r.get("adduct"):  # a label we cannot map: not usable as a train row
            continue
        if mass is not None and adduct in A.ADDUCTS and r.get("precursor_mz"):
            pred = A.precursor_from_mass(mass, adduct)
            if abs(r["precursor_mz"] - pred) / pred * 1e6 > 20:
                continue
        keys.add(key14)
    return keys


def main() -> None:
    """Print per-source and cumulative counts; write results/data_audit/new_molecules.json."""
    import rdata
    tkeys = A.train_keys()
    mol_cache: dict = {}
    rows, union_yes, union_all = [], set(), set()
    for item in A.all_sources(rdata):
        name, records = item[0], item[1]
        group = next((g for g, table in (("yes", YES), ("flagged", FLAGGED)) for s in table if name.startswith(s) or s in name), None)
        if group is None:
            continue
        table = YES if group == "yes" else FLAGGED
        extra = next(v for s, v in table.items() if name.startswith(s) or s in name)
        keys = keys_of(records, extra, mol_cache)
        new = keys - tkeys
        rows.append({"source": name, "group": group, "molecules": len(keys), "new_vs_train": len(new)})
        if group == "yes":
            union_yes |= keys
        union_all |= keys
        print(f"{group:8s} {name:46s} molecules {len(keys):7,}  new vs train {len(new):6,}", flush=True)
    out = {"train_distinct_inchikey14": len(tkeys), "yes_molecules": len(union_yes), "yes_new": len(union_yes - tkeys),
           "yes_plus_flagged_molecules": len(union_all), "yes_plus_flagged_new": len(union_all - tkeys), "sources": rows}
    print(json.dumps({k: v for k, v in out.items() if k != "sources"}, indent=1))
    A.OUT.mkdir(parents=True, exist_ok=True)
    (A.OUT / "new_molecules.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
