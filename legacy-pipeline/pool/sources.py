"""Tier-A membership from the small structure databases: which PubChem CIDs, or which InChIKey first blocks, are
linked to biology. Each reader parses one raw file under data/ and returns plain Python containers.

  taxonomy_links   CID -> number of distinct organisms (PubChem Target/taxonomy2cid: LOTUS, NPASS, FooDB, ...)
  pathway_cids     CIDs that occur in a pathway (PubChem Target/pathway2cid)
  pubchemlite      per CID: InChIKey first block, PubMed and patent counts, annotation flags (PubChemLite for Exposomics)
  norman_blocks    InChIKey first blocks of NORMAN SusDat
  chebi_blocks     InChIKey first blocks of ChEBI's structures table
  identifier_cids  CIDs with a third-party identifier of the selected types (PubChem CID-Identifiers), per type
"""
from __future__ import annotations

import csv
import gzip
from collections import Counter, defaultdict

from pool import DATA

# PubChem's identifier type strings (CID-Identifiers column 3) -> pool flag. Metabolite and natural-product databases
# only: CAS, ChEMBL, DSSTox, Nikkaji, Wikidata, UNII and the like cover synthetic chemistry at large and stay out.
IDENTIFIER_TYPES = {"HMDB ID": "hmdb", "ChEBI ID": "chebi_id", "KEGG ID": "kegg", "Lipid Maps ID (LM_ID)": "lipidmaps", "DrugBank ID": "drugbank",
                    "Metabolomics Workbench ID": "metabolomics_workbench", "MetaboLights": "metabolights"}


def _tsv(path, skip_header: bool):
    with gzip.open(path, "rt", newline="") as f:
        reader = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        if skip_header:
            next(reader)
        yield from reader


def taxonomy_links() -> dict[int, int]:
    """CID -> number of distinct NCBI taxa linked to it."""
    taxa = defaultdict(set)
    for row in _tsv(DATA / "pubchem_links" / "taxonomy2cid.tsv.gz", skip_header=True):
        if len(row) > 1 and row[1].isdigit():
            taxa[int(row[1])].add(row[0])
    return {cid: len(t) for cid, t in taxa.items()}


def pathway_cids() -> set[int]:
    return {int(row[1]) for row in _tsv(DATA / "pubchem_links" / "pathway2cid.tsv.gz", skip_header=True) if len(row) > 1 and row[1].isdigit()}


EXPECTED_BYTES = {"pubchemlite/PubChemLite_exposomics_20260925.csv": 200_142_750, "norman_susdat/SusDat_InChIKeys_20250603.txt": 3_151_470}


def complete(rel: str) -> bool:
    """True when the raw file is present at its published size (a resumable download may have left a partial file)."""
    p = DATA / rel
    ok = p.exists() and p.stat().st_size == EXPECTED_BYTES[rel]
    if not ok:
        print(f"WARNING: {rel} is missing or incomplete; its memberships are left empty", flush=True)
    return ok


def pubchemlite() -> dict[int, dict]:
    """CID -> {'block', 'pubmed', 'patent', 'flags': {annotation column: value}} from the PubChemLite CSV."""
    out = {}
    if not complete("pubchemlite/PubChemLite_exposomics_20260925.csv"):
        return out
    flag_cols = ["AgroChemInfo", "BioPathway", "DrugMedicInfo", "FoodRelated", "PharmacoInfo", "SafetyInfo", "ToxicityInfo", "KnownUse",
                 "DisorderDisease", "Identification", "NORMANSLE"]
    with open(DATA / "pubchemlite" / "PubChemLite_exposomics_20260925.csv", newline="") as f:
        for row in csv.DictReader(f):
            try:
                cid = int(row["Identifier"])
            except (ValueError, KeyError):
                continue
            out[cid] = {"block": (row.get("FirstBlock") or row.get("InChIKey", ""))[:14], "pubmed": int(row.get("PubMed_Count") or 0),
                        "patent": int(row.get("Patent_Count") or 0), "flags": {c: int(row.get(c) or 0) for c in flag_cols}}
    return out


def norman_blocks() -> set[str]:
    """InChIKey first blocks from the SusDat key list (one key per line; other columns, if any, ignored)."""
    out = set()
    if not complete("norman_susdat/SusDat_InChIKeys_20250603.txt"):
        return out
    with open(DATA / "norman_susdat" / "SusDat_InChIKeys_20250603.txt") as f:
        for line in f:
            tok = line.strip().split()[0] if line.strip() else ""
            if len(tok) >= 14 and tok[:14].isupper():
                out.add(tok[:14])
    return out


def chebi_blocks() -> set[str]:
    """InChIKey first blocks from ChEBI's structures table (2025 layout: one row per structure, the molfile as a
    quoted multi-line field, `standard_inchi_key` as a column)."""
    out = set()
    with gzip.open(DATA / "chebi" / "structures.tsv.gz", "rt", newline="") as f:
        reader = csv.reader(f, delimiter="\t", quotechar='"')
        header = next(reader)
        i_key = header.index("standard_inchi_key")
        for row in reader:
            if len(row) > i_key and len(row[i_key]) >= 14 and row[i_key][:14].isupper():
                out.add(row[i_key][:14])
    return out


def identifier_types() -> Counter:
    """How many CIDs carry each third-party identifier type (to choose IDENTIFIER_TYPES)."""
    return Counter(row[2] for row in _tsv(DATA / "pubchem_extras" / "CID-Identifiers.tsv.gz", skip_header=True) if len(row) > 2)


def identifier_cids(types: dict[str, str] = IDENTIFIER_TYPES) -> dict[str, set[int]]:
    """flag name -> CIDs with an identifier of that type."""
    out = defaultdict(set)
    for row in _tsv(DATA / "pubchem_extras" / "CID-Identifiers.tsv.gz", skip_header=True):
        if len(row) > 2 and row[2] in types and row[0].isdigit():
            out[types[row[2]]].add(int(row[0]))
    return dict(out)
