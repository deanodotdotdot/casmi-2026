#!/usr/bin/env python3
"""Download compact (<100 MB) permitted public structure/library files into build/db_audit/downloads/."""
from __future__ import annotations

import json
import ssl
import subprocess
import time
import urllib.request
from pathlib import Path

DL = Path("/home/dean/mass-spec-exp-cause1-db-audit/build/db_audit/downloads")
DL.mkdir(parents=True, exist_ok=True)
UA = "Mozilla/5.0 (X11; Linux x86_64) mass-spec-db-audit/1.0"

FILES = [
    # Part 4B: external public NP / metabolite databases
    ("lotus_wikidata_2026_10_19.tar.gz", "https://zenodo.org/api/records/23478723/files/lotus-wikidata-smiles-20261019T154222Z.tar.gz/content", 120),
    ("lotus_frozen_2026_04_13.csv.gz", "https://zenodo.org/api/records/19360665/files/260413_frozen.csv.gz/content", 180),
    ("NPAtlas_download.tsv", "https://www.npatlas.org/static/downloads/NPAtlas_download.tsv", 120),
    ("lipidmaps_ids_cc0.tsv", "https://lipidmaps.org/download/files/lipidmaps_ids_cc0.tsv", 120),
    ("mibig_json_4.0.tar.gz", "https://dl.secondarymetabolites.org/mibig/mibig_json_4.0.tar.gz", 120),
    ("NPASS3.0_naturalproducts_structure.txt", "https://bidd.group/NPASS/downloadFiles/NPASS3.0_naturalproducts_structure.txt", 180),

    # Part 4A: pruned-from-data/ compact databases & libraries (<100 MB)
    ("chebi_structures.tsv.gz", "https://ftp.ebi.ac.uk/pub/databases/chebi/flat_files/structures.tsv.gz", 240),
    ("SusDat_InChIKeys_20250603.txt", "https://zenodo.org/api/records/15741861/files/SusDat_InChIKeys_20250603.txt/content", 120),
    ("plant_metabolite_library.db", "https://zenodo.org/api/records/6916522/files/Creation%20of%20a%20Plant%20Metabolite%20Spectral%20Library%20for%20Untargeted%20and%20targeted%20Metabolomics.db/content", 120),
    ("luebeck_LC_library.xlsx", "https://data.mendeley.com/public-files/datasets/9m89d3wjj5/files/b1ff47a8-4bb7-42b0-b81f-4f8c9405da64/file_downloaded", 120),
    ("luebeck_MS2_library.db", "https://data.mendeley.com/public-files/datasets/9m89d3wjj5/files/ccd0f011-e208-4339-b327-f952a8b6e35e/file_downloaded", 120),
    ("utrecht_unique_compounds.csv", "https://zenodo.org/api/records/21394919/files/UU_QE_Metabolomics_Standards_Lib_noRT_unique_compounds.csv/content", 60),
    ("utrecht_public.mgf", "https://zenodo.org/api/records/21394919/files/UU_QE_Metabolomics_Standards_Lib_noRT_public.mgf/content", 120),
    ("ExpoLib1.0_ESI+.msp", "https://zenodo.org/api/records/20715576/files/ExpoLib1.0_ESI+.msp/content", 120),
    ("ExpoLib1.0_ESI-.msp", "https://zenodo.org/api/records/20715576/files/ExpoLib1.0_ESI-.msp/content", 120),
    ("CBIO_Standards.msp", "https://raw.githubusercontent.com/RuibingS/inhouse-mass-spectral-library/main/library/CBIO_Standards.msp", 60),
    ("REFRAME-POSITIVE-LIBRARY.mgf", "https://external.gnps2.org/gnpslibrary/REFRAME-POSITIVE-LIBRARY.mgf", 120),
    ("REFRAME-NEGATIVE-LIBRARY.mgf", "https://external.gnps2.org/gnpslibrary/REFRAME-NEGATIVE-LIBRARY.mgf", 120),
]


def download_one(name: str, url: str, max_time: int) -> dict:
    dest = DL / name
    if dest.exists() and dest.stat().st_size > 100:
        print(f"HAVE {name}: {dest.stat().st_size / 1e6:.2f} MB", flush=True)
        return {"name": name, "ok": True, "cached": True, "bytes": dest.stat().st_size}
    tmp = DL / (name + ".tmp")
    t0 = time.time()
    cmd = ["curl", "-L", "--fail", "--max-time", str(max_time), "-sS", "-A", UA, "-o", str(tmp), url]
    r = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    if r.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        err = (r.stderr or r.stdout).strip()[-200:]
        print(f"FAIL {name} ({dt:.1f}s): {err}", flush=True)
        return {"name": name, "ok": False, "error": err, "seconds": round(dt, 1)}
    tmp.replace(dest)
    sz = dest.stat().st_size
    print(f"OK   {name}: {sz / 1e6:.2f} MB in {dt:.1f}s ({sz / max(dt, 0.01) / 1e6:.1f} MB/s)", flush=True)
    return {"name": name, "ok": True, "bytes": sz, "seconds": round(dt, 1)}


def fetch_smsd() -> dict:
    dest = DL / "smsd_compounds.json"
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"HAVE smsd_compounds.json: {dest.stat().st_size / 1e6:.2f} MB", flush=True)
        return {"name": "smsd_compounds.json", "ok": True, "cached": True, "bytes": dest.stat().st_size}
    url = "http://47.92.73.208:4000/"
    # Introspect Compound type first
    try:
        q = {"query": '{ __type(name: "Compound") { fields { name type { name kind } } } }'}
        req = urllib.request.Request(url, data=json.dumps(q).encode(), headers={"User-Agent": UA, "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as r:
            schema = json.loads(r.read().decode())
        t = schema.get("data", {}).get("__type")
        if not t:
            # Introspect queryType compounds return type
            q2 = {"query": '{ __schema { queryType { fields { name args { name type { name kind } } type { name kind ofType { name kind ofType { name kind } } } } } } }'}
            req2 = urllib.request.Request(url, data=json.dumps(q2).encode(), headers={"User-Agent": UA, "Content-Type": "application/json"})
            with urllib.request.urlopen(req2, timeout=15) as r:
                s2 = json.loads(r.read().decode())
            print("SMSD schema:", json.dumps(s2)[:600], flush=True)
            return {"name": "smsd", "ok": False, "schema": s2}
        fields = [f["name"] for f in t["fields"] if f["type"]["kind"] in ("SCALAR", "NON_NULL")]
        print("SMSD Compound fields:", fields, flush=True)
        want = [f for f in fields if any(k in f.lower() for k in ("id", "name", "smiles", "inchi", "formula", "mass", "pubchem", "cid"))]
        if not want:
            want = fields[:10]
        q3 = {"query": "{ compounds { " + " ".join(want) + " } }"}
        req3 = urllib.request.Request(url, data=json.dumps(q3).encode(), headers={"User-Agent": UA, "Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req3, timeout=30) as r:
            raw = r.read()
        data = json.loads(raw.decode())
        if "errors" in data:
            print("SMSD query error:", str(data["errors"])[:300], flush=True)
            return {"name": "smsd", "ok": False, "error": str(data["errors"])[:300], "fields": fields}
        dest.write_bytes(raw)
        n = len(data.get("data", {}).get("compounds", []))
        print(f"OK   smsd_compounds.json: {n} rows ({len(raw)/1e6:.2f} MB in {time.time()-t0:.1f}s)", flush=True)
        return {"name": "smsd_compounds.json", "ok": True, "rows": n, "bytes": len(raw)}
    except Exception as e:
        print(f"FAIL smsd: {type(e).__name__}: {e}", flush=True)
        return {"name": "smsd", "ok": False, "error": f"{type(e).__name__}: {e}"}


def main() -> None:
    results = []
    for name, url, mt in FILES:
        results.append(download_one(name, url, mt))
    results.append(fetch_smsd())
    (DL / "download_manifest.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
