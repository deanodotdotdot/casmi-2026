"""Deliverable 1b: permitted external structure repositories (downloaded into build/w16_big2_db_coverage/downloads/,
one fresh directory per source) audited against index.arrow with the same classifier as audit_ondisk.py.

Sources and download dates are written to external_audit.json. Archives are read as streams (tarfile/gzip, member
text only; nothing is extracted to disk, executed or unpickled).

  chembl_37    https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/chembl_37_chemreps.txt.gz (CC BY-SA 3.0)
  chebi        https://ftp.ebi.ac.uk/pub/databases/chebi/flat_files/structures.tsv.gz (CC BY 4.0)
  wikidata     QLever Wikidata endpoint, every item with an InChIKey (P235) + P233/P2017 SMILES + P662 CID count (CC0)
  lotus        Zenodo 23478723 LOTUS Wikidata SMILES snapshot 2026-10-19 (CC BY 4.0)
  npatlas      https://www.npatlas.org/static/downloads/NPAtlas_download.tsv (CC BY-NC 4.0)
  mibig_4_0    https://dl.secondarymetabolites.org/mibig/mibig_json_4.0.tar.gz (CC BY 4.0)

Usage: OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16_big2_db_coverage/audit_external.py
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path
from typing import Iterator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from audit_ondisk import _ik14, audit_source  # noqa: E402

import pandas as pd  # noqa: E402

csv.field_size_limit(1 << 30)
DL = C.WORK / "downloads"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_chembl() -> Iterator[tuple[str, str | None]]:
    with gzip.open(DL / "chembl" / "chembl_37_chemreps.txt.gz", "rt", encoding="utf-8", errors="replace") as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        for r in rd:
            if r.get("canonical_smiles"):
                yield r["canonical_smiles"], _ik14(r.get("standard_inchi_key"))


def read_chebi() -> Iterator[tuple[str, str | None]]:
    with gzip.open(DL / "chebi" / "structures.tsv.gz", "rt", encoding="utf-8", errors="replace") as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        for r in rd:
            s = r.get("smiles") or r.get("SMILES")
            if s:
                yield s, _ik14(r.get("standard_inchi_key") or r.get("inchikey"))


def read_wikidata(no_cid_only: bool = False) -> Iterator[tuple[str, str | None]]:
    def unq(x: str) -> str:
        x = x.strip()
        if x.startswith('"'):
            x = x[1:x.rfind('"')] if x.rfind('"') > 0 else x[1:]
        return x  # QLever TSV keeps SMILES backslashes (stereo bonds) raw; no unescaping
    with open(DL / "wikidata" / "wikidata_compounds.tsv", "r", encoding="utf-8", errors="replace") as fh:
        next(fh)
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            _, ik, s1, s2, ncid = parts[:5]
            try:
                n = int(ncid.split("^^")[0].strip('"'))
            except ValueError:
                n = 0
            if no_cid_only and n > 0:
                continue
            smi = unq(s1) or unq(s2)
            if smi:
                yield smi, _ik14(unq(ik))


def read_lotus() -> Iterator[tuple[str, str | None]]:
    with tarfile.open(DL / "lotus" / "lotus_wikidata_2026_10_19.tar.gz", "r:gz") as tf:
        m = tf.getmember("lotus-wikidata-smiles.csv")
        fh = io.TextIOWrapper(tf.extractfile(m), encoding="utf-8", errors="replace")
        for r in csv.DictReader(fh):
            if r.get("smiles"):
                yield r["smiles"], _ik14(r.get("inchi_key"))


def read_npatlas() -> Iterator[tuple[str, str | None]]:
    with open(DL / "npatlas" / "NPAtlas_download.tsv", "r", encoding="utf-8", errors="replace", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r.get("compound_smiles"):
                yield r["compound_smiles"], _ik14(r.get("compound_inchikey"))


def read_mibig() -> Iterator[tuple[str, str | None]]:
    with tarfile.open(DL / "mibig" / "mibig_json_4.0.tar.gz", "r:gz") as tf:
        for m in tf:
            if not (m.isfile() and m.name.endswith(".json")):
                continue
            try:
                d = json.loads(tf.extractfile(m).read().decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                continue
            for c in d.get("compounds", []) or []:
                s = c.get("structure")
                if isinstance(s, str) and s:
                    yield s, None


SOURCES = [
    ("chembl_37", read_chembl, "chembl/chembl_37_chemreps.txt.gz", "CC BY-SA 3.0"),
    ("chebi_2026_12", read_chebi, "chebi/structures.tsv.gz", "CC BY 4.0"),
    ("wikidata_all", lambda: read_wikidata(False), "wikidata/wikidata_compounds.tsv", "CC0"),
    ("wikidata_no_pubchem_link", lambda: read_wikidata(True), "wikidata/wikidata_compounds.tsv", "CC0"),
    ("lotus_wikidata_2026_10_19", read_lotus, "lotus/lotus_wikidata_2026_10_19.tar.gz", "CC BY 4.0"),
    ("npatlas", read_npatlas, "npatlas/NPAtlas_download.tsv", "CC BY-NC 4.0"),
    ("mibig_4_0", read_mibig, "mibig/mibig_json_4.0.tar.gz", "CC BY 4.0"),
]


def main() -> None:
    only = set(sys.argv[1:])
    ks = C.KeySet()
    prev = {}
    outp = C.RES_DIR / "external_audit.json"
    if outp.is_file():
        prev = {r["source"]: r for r in json.loads(outp.read_text())["sources"]}
    results = []
    for name, fn, rel, lic in SOURCES:
        if only and name not in only:
            if name in prev:
                results.append(prev[name])
            continue
        p = DL / rel
        if not p.is_file():
            C.log(f"skip {name}: {p} not downloaded")
            continue
        r = audit_source(name, fn(), ks, note=lic)
        r.update({"file": str(rel), "bytes": p.stat().st_size, "sha256": sha256(p), "licence": lic})
        results.append(r)
        C.write_json(outp, {"sources": results})
    C.write_json(outp, {"sources": results})
    C.log("done")


if __name__ == "__main__":
    main()
