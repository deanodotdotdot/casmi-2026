#!/usr/bin/env python3
"""Part 4A (re-downloaded pruned sources) + Part 4B (external permitted NP/metabolite databases)."""
from __future__ import annotations

import csv
import gzip
import json
import re
import sqlite3
import sys
import tarfile
from pathlib import Path

ROOT = Path("/home/dean/mass-spec-exp-cause1-db-audit")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "build" / "db_audit"))

from audit_core import AUDIT_DIR, IndexChecker, audit_smiles_dataset
from run_part4a_ondisk import _clean, parse_mgf_headers, parse_msp_headers

DL = AUDIT_DIR / "downloads"
csv.field_size_limit(10_000_000)


def load_chebi() -> list[dict]:
    rows = []
    with gzip.open(DL / "chebi_structures.tsv.gz", "rt", newline="", errors="replace") as f:
        r = csv.DictReader(f, delimiter="\t", quotechar='"')
        for row in r:
            rows.append({
                "smiles": _clean(row.get("smiles")),
                "inchi": _clean(row.get("standard_inchi")),
                "inchikey": _clean(row.get("standard_inchi_key")),
            })
    return rows


def load_plant_metabolite_library() -> list[dict]:
    rows = []
    con = sqlite3.connect(str(DL / "plant_metabolite_library.db"))
    for smi, ik, cid in con.execute("SELECT SmilesDescription, InChiKey, PubChemId FROM CompoundTable").fetchall():
        cid_s = (cid or "").strip()
        rows.append({
            "smiles": _clean(smi),
            "inchi": None,
            "inchikey": _clean(ik),
            "has_pubchem_cid": bool(cid_s and cid_s not in ("0", "N/A", "NA")),
        })
    con.close()
    return rows


def load_utrecht() -> list[dict]:
    rows = []
    with open(DL / "utrecht_unique_compounds.csv", "r", encoding="utf-8", errors="replace", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({"smiles": _clean(r.get("smiles")), "inchi": _clean(r.get("inchi")), "inchikey": _clean(r.get("inchikey"))})
    with open(DL / "utrecht_public.mgf", "rb") as f:
        rows.extend(parse_mgf_headers(f))
    return rows


def load_expolib() -> list[dict]:
    rows = []
    for fn in ("ExpoLib1.0_ESI+.msp", "ExpoLib1.0_ESI-.msp"):
        with open(DL / fn, "rb") as f:
            rows.extend(parse_msp_headers(f))
    return rows


def load_cbio() -> list[dict]:
    with open(DL / "CBIO_Standards.msp", "rb") as f:
        return parse_msp_headers(f)


def load_gnps_reframe() -> list[dict]:
    rows = []
    for fn in ("REFRAME-POSITIVE-LIBRARY.mgf", "REFRAME-NEGATIVE-LIBRARY.mgf"):
        with open(DL / fn, "rb") as f:
            rows.extend(parse_mgf_headers(f))
    return rows


def load_norman_susdat_ik() -> list[dict]:
    rows = []
    with open(DL / "SusDat_InChIKeys_20250603.txt", "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            tok = line.strip().split()[0] if line.strip() else ""
            if len(tok) >= 14 and tok[:14].isupper():
                rows.append({"smiles": None, "inchi": None, "inchikey": tok})
    return rows


# ---- Part 4B loaders ----

def load_lotus_wikidata() -> list[dict]:
    rows = []
    with tarfile.open(DL / "lotus_wikidata_2026_10_19.tar.gz") as t:
        for m in t.getmembers():
            if m.name.endswith("lotus-wikidata-smiles.csv"):
                f = t.extractfile(m)
                text = (line.decode("utf-8", "replace") for line in f)
                for r in csv.DictReader(text):
                    rows.append({"smiles": _clean(r.get("smiles")), "inchi": None, "inchikey": _clean(r.get("inchi_key"))})
            elif m.name.endswith("missing-inchikey.csv"):
                f = t.extractfile(m)
                text = (line.decode("utf-8", "replace") for line in f)
                for r in csv.DictReader(text):
                    rows.append({"smiles": _clean(r.get("smiles")), "inchi": None, "inchikey": None})
    return rows


def load_lotus_frozen_ik() -> list[dict]:
    seen = set()
    rows = []
    with gzip.open(DL / "lotus_frozen_2026_04_13.csv.gz", "rt", encoding="utf-8", errors="replace", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            ik = _clean(row.get("structure_inchikey"))
            if ik and len(ik) >= 14:
                b = ik[:14]
                if b not in seen:
                    seen.add(b)
                    rows.append({"smiles": None, "inchi": None, "inchikey": ik})
    return rows


def load_npatlas() -> list[dict]:
    rows = []
    with open(DL / "NPAtlas_download.tsv", "r", encoding="utf-8", errors="replace", newline="") as f:
        r = csv.DictReader(f, delimiter="\t")
        for row in r:
            rows.append({
                "smiles": _clean(row.get("compound_smiles")),
                "inchi": _clean(row.get("compound_inchi")),
                "inchikey": _clean(row.get("compound_inchikey")),
            })
    return rows


def load_lipidmaps() -> list[dict]:
    rows = []
    with open(DL / "lipidmaps_ids_cc0.tsv", "r", encoding="utf-8", errors="replace", newline="") as f:
        r = csv.DictReader(f, delimiter="\t")
        for row in r:
            rows.append({
                "smiles": _clean(row.get("smiles")),
                "inchi": None,
                "inchikey": _clean(row.get("inchi_key")),
            })
    return rows


def load_mibig() -> list[dict]:
    rows = []
    with tarfile.open(DL / "mibig_json_4.0.tar.gz") as t:
        for m in t.getmembers():
            if not m.name.endswith(".json"):
                continue
            obj = json.loads(t.extractfile(m).read().decode("utf-8", "replace"))
            comps = obj.get("compounds") or obj.get("cluster", {}).get("compounds") or []
            for c in comps:
                smi = _clean(c.get("structure") or c.get("chem_struct"))
                dbids = c.get("databaseIds") or c.get("database_id") or []
                has_pc = any(str(x).lower().startswith("pubchem:") for x in dbids)
                rows.append({"smiles": smi, "inchi": None, "inchikey": None, "has_pubchem_cid": has_pc})
    return rows


def load_npass() -> list[dict]:
    rows = []
    with open(DL / "NPASS3.0_naturalproducts_structure.txt", "r", encoding="utf-8", errors="replace", newline="") as f:
        r = csv.DictReader(f, delimiter="\t")
        for row in r:
            rows.append({
                "smiles": _clean(row.get("SMILES")),
                "inchi": _clean(row.get("InChI")),
                "inchikey": _clean(row.get("InChIKey")),
            })
    return rows


def load_smsd() -> list[dict]:
    data = json.loads((DL / "smsd_compounds.json").read_text())["data"]["compounds"]
    rows = []
    for c in data:
        cid = (c.get("pubChemCID") or "").strip()
        has_pc = bool(cid and cid.lower() not in ("none", "null", "n/a", "na", "-", "0"))
        rows.append({
            "smiles": _clean(c.get("smiles")),
            "inchi": None,
            "inchikey": None,
            "has_pubchem_cid": has_pc,
        })
    return rows


def main() -> None:
    checker = IndexChecker()
    results = {}

    datasets = [
        # Part 4A re-downloaded compact sources
        ("chebi_nov2026", load_chebi, "ChEBI structures.tsv.gz (EBI FTP 2026-11-05, CC BY 4.0)"),
        ("norman_susdat_ik", load_norman_susdat_ik, "NORMAN SusDat S0.0.6.1 InChIKey list (Zenodo 15741861, CC BY 4.0, InChIKey-only)"),
        ("plant_metabolite_library", load_plant_metabolite_library, "Plant Metabolite Spectral Library mzVault SQLite (Zenodo 6916522, CC BY 4.0; NOT in combined.parquet)"),
        ("utrecht_endogenous", load_utrecht, "Utrecht endogenous metabolite library CSV+MGF (Zenodo 21394919, CC BY 4.0)"),
        ("expolib", load_expolib, "ExpoLib 1.0 ESI+/ESI- MSP (Zenodo 20715576, CC BY 4.0)"),
        ("cbio_inhouse", load_cbio, "CBIO in-house library MSP (GitHub, CC0)"),
        ("gnps_reframe_orbitrap", load_gnps_reframe, "GNPS REFRAME Orbitrap pos+neg MGFs (GNPS2, CC0)"),

        # Part 4B external public NP / metabolite databases
        ("lotus_wikidata_2026_10_19", load_lotus_wikidata, "LOTUS Wikidata SMILES snapshot 2026-10-19 (Zenodo 23478723, CC BY 4.0)"),
        ("lotus_frozen_2026_04_13_ik", load_lotus_frozen_ik, "LOTUS frozen dataset 2026-04-13 unique InChIKeys (Zenodo 19360665, CC BY 4.0, InChIKey-only)"),
        ("npatlas_3_0", load_npatlas, "NP Atlas 3.0 microbial NPs TSV (npatlas.org, CC BY-NC)"),
        ("lipidmaps_lmsd", load_lipidmaps, "LIPID MAPS LMSD TSV 2026-11-30 (lipidmaps.org, CC0)"),
        ("mibig_4_0", load_mibig, "MIBiG 4.0 BGC compounds JSON (mibig.secondarymetabolites.org, CC BY)"),
        ("npass_3_0", load_npass, "NPASS 3.0 / NPASS-2026 natural products structures (bidd.group, license unstated)"),
        ("smsd_saponins", load_smsd, "SMSD Saponins Mass Spectrometry Database via GraphQL (4,196 saponins, license unstated)"),
    ]

    for name, loader, notes in datasets:
        rows = loader()
        results[name] = audit_smiles_dataset(name, rows, checker, processes=12, notes=notes)

    out_path = AUDIT_DIR / "part4b_and_4a_dl.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
