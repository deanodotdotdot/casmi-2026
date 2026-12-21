#!/usr/bin/env python3
"""Lightweight probe of permitted public natural-product / metabolite endpoints (metadata & HEAD only)."""
from __future__ import annotations

import json
import re
import ssl
import urllib.error
import urllib.request
from pathlib import Path

UA = "Mozilla/5.0 (X11; Linux x86_64) mass-spec-db-audit/1.0"
CTX = ssl.create_default_context()


def fetch_url(url: str, method: str = "GET", timeout: int = 15, max_bytes: int = 200_000) -> dict:
    req = urllib.request.Request(url, method=method, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
            body = r.read(max_bytes).decode("utf-8", "replace") if method == "GET" else ""
            return {
                "ok": True,
                "status": r.status,
                "final_url": r.geturl(),
                "content_length": r.headers.get("Content-Length"),
                "last_modified": r.headers.get("Last-Modified"),
                "content_type": r.headers.get("Content-Type"),
                "body": body,
            }
    except urllib.error.HTTPError as e:
        return {"ok": False, "status": e.code, "error": str(e), "final_url": e.geturl()}
    except Exception as e:
        return {"ok": False, "status": None, "error": f"{type(e).__name__}: {e}"}


def zenodo_files(rec_id: int) -> dict:
    r = fetch_url(f"https://zenodo.org/api/records/{rec_id}", "GET", timeout=15, max_bytes=500_000)
    if not r["ok"]:
        return r
    data = json.loads(r["body"])
    files = [
        {"key": f["key"], "size_mb": round(f["size"] / 1e6, 2), "url": f["links"]["self"]}
        for f in data.get("files", [])
    ]
    return {
        "ok": True,
        "title": data.get("metadata", {}).get("title"),
        "license": data.get("metadata", {}).get("license", {}).get("id"),
        "updated": data.get("updated"),
        "files": files,
    }


def main() -> None:
    out = {}

    # 1. Zenodo records
    for name, rec in [
        ("lotus_wikidata_2026_10_19", 23478723),
        ("lotus_full_19360665", 19360665),
        ("norman_susdat", 15741861),
        ("pubchemlite", 22953038),
        ("plant_metabolite_library", 6916522),
        ("utrecht_endogenous", 21394919),
        ("expolib", 20715576),
    ]:
        out[name] = zenodo_files(rec)
        print(f"ZENODO {name}: ok={out[name].get('ok')} files={len(out[name].get('files', []))}", flush=True)

    # 2. ChEBI EBI FTP directory
    r = fetch_url("https://ftp.ebi.ac.uk/pub/databases/chebi/flat_files/structures.tsv.gz", "HEAD")
    out["chebi_structures_head"] = r
    print("CHEBI HEAD:", r.get("status"), r.get("content_length"), r.get("last_modified"), flush=True)

    # 3. COCONUT 2.0 release check (2026-10 vs 2026-11 vs download page)
    for ym in ("2026-10", "2026-11"):
        for fname in (f"coconut_csv-{ym[5:]}-{ym[:4]}.zip", f"coconut_csv_lite-{ym[5:]}-{ym[:4]}.zip"):
            u = f"https://coconut.s3.uni-jena.de/prod/downloads/{ym}/{fname}"
            res = fetch_url(u, "HEAD")
            out[f"coconut_{ym}_{fname}"] = res
            print(f"COCONUT {ym}/{fname}: {res.get('status')} len={res.get('content_length')} mod={res.get('last_modified')}", flush=True)
    coco_page = fetch_url("https://coconut.naturalproducts.net/download", "GET", max_bytes=150_000)
    coco_links = sorted(set(re.findall(r"https://coconut\.s3\.uni-jena\.de/[^\s\"'<>]+", coco_page.get("body", ""))))
    out["coconut_page_links"] = {"ok": coco_page.get("ok"), "status": coco_page.get("status"), "links": coco_links[:30]}
    print("COCONUT page links:", coco_links[:10], flush=True)

    # 4. NP Atlas 3.0
    npa = fetch_url("https://www.npatlas.org/download", "GET", max_bytes=200_000)
    npa_links = sorted(set(re.findall(r"(?:https?://[^\s\"'<>]+|/static/[^\s\"'<>]+|/api/[^\s\"'<>]+)", npa.get("body", ""))))
    npa_dl = [x for x in npa_links if any(k in x.lower() for k in ("tsv", "csv", "sdf", "json", "zip", "download", "zenodo", "npatlas"))]
    out["npatlas_page"] = {"ok": npa.get("ok"), "status": npa.get("status"), "links": npa_dl[:40]}
    # Also check NP Atlas Zenodo / API
    npa_z = fetch_url("https://zenodo.org/api/records?q=NPAtlas&sort=mostrecent&size=5", "GET", max_bytes=200_000)
    if npa_z.get("ok"):
        hits = json.loads(npa_z["body"]).get("hits", {}).get("hits", [])
        out["npatlas_zenodo_search"] = [
            {"id": h["id"], "title": h["metadata"].get("title"), "created": h.get("created"),
             "files": [{"key": f["key"], "size_mb": round(f["size"] / 1e6, 2), "url": f["links"]["self"]} for f in h.get("files", [])]}
            for h in hits
        ]
    print("NPATLAS page ok:", npa.get("ok"), "dl links:", len(npa_dl), flush=True)

    # 5. LIPID MAPS LMSD
    lm = fetch_url("https://www.lipidmaps.org/databases/lmsd/download", "GET", max_bytes=200_000)
    lm_links = sorted(set(re.findall(r"(?:https?://[^\s\"'<>]+|/files/[^\s\"'<>]+|/databases/[^\s\"'<>]+)", lm.get("body", ""))))
    lm_dl = [x for x in lm_links if any(k in x.lower() for k in ("tsv", "csv", "sdf", "zip", "structures", "lmsd"))]
    out["lipidmaps_page"] = {"ok": lm.get("ok"), "status": lm.get("status"), "links": lm_dl[:40]}
    print("LIPIDMAPS page ok:", lm.get("ok"), "dl links:", len(lm_dl), flush=True)

    # 6. MIBiG 4.0
    mb = fetch_url("https://mibig.secondarymetabolites.org/download", "GET", max_bytes=200_000)
    mb_links = sorted(set(re.findall(r"(?:https?://[^\s\"'<>]+|/repository/[^\s\"'<>]+|[^\s\"'<>]+\.(?:tar\.gz|zip|json|csv|tsv))", mb.get("body", ""))))
    mb_dl = [x for x in mb_links if any(k in x.lower() for k in ("mibig", "json", "csv", "tsv", "zip", "tar", "zenodo", "dl.secondarymetabolites"))]
    out["mibig_page"] = {"ok": mb.get("ok"), "status": mb.get("status"), "links": mb_dl[:40]}
    print("MIBIG page ok:", mb.get("ok"), "dl links:", len(mb_dl), flush=True)

    # 7. NP-MRD, NPASS-2026, FooDB, SMSD, PubChem newer snapshot, ChEMBL 37
    for name, url, method in [
        ("npmrd_page", "https://np-mrd.org/downloads", "GET"),
        ("npass_page", "https://bidd.group/NPASS/downloadnpass.html", "GET"),
        ("foodb_page", "https://foodb.ca/downloads", "GET"),
        ("smsd_page", "http://47.92.73.208/", "HEAD"),
        ("pubchem_cid_mass_head", "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-Mass.gz", "HEAD"),
        ("pubchem_cid_smiles_head", "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SMILES.gz", "HEAD"),
        ("chembl_latest_dir", "https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/", "GET"),
        ("gnps_reframe_pos_head", "https://external.gnps2.org/gnpslibrary/REFRAME-POSITIVE-LIBRARY.mgf", "HEAD"),
        ("snyder_hilic_head", "https://www.shen-lab.org/ms2_data/mpsnyder_hilic_ms2.rda", "HEAD"),
        ("luebeck_xlsx_head", "https://data.mendeley.com/public-files/datasets/9m89d3wjj5/files/b1ff47a8-4bb7-42b0-b81f-4f8c9405da64/file_downloaded", "HEAD"),
        ("cbio_msp_head", "https://raw.githubusercontent.com/RuibingS/inhouse-mass-spectral-library/main/library/CBIO_Standards.msp", "HEAD"),
    ]:
        res = fetch_url(url, method, timeout=15, max_bytes=120_000)
        if method == "GET" and res.get("ok"):
            body = res.pop("body")
            links = sorted(set(re.findall(r"(?:https?://[^\s\"'<>]+|[^\s\"'<>]+\.(?:zip|gz|tsv|csv|sdf|json|txt|tar))", body)))
            res["links"] = [x for x in links if any(k in x.lower() for k in ("zip", "gz", "tsv", "csv", "sdf", "json", "txt", "chembl", "download", "npass", "foodb", "npmrd"))][:35]
            res["body_len"] = len(body)
        out[name] = res
        print(f"PROBE {name}: ok={res.get('ok')} status={res.get('status')} len={res.get('content_length')} mod={res.get('last_modified')} err={res.get('error', '')[:60]}", flush=True)

    p = Path("/home/dean/mass-spec-exp-cause1-db-audit/build/db_audit/remote_probe.json")
    p.write_text(json.dumps(out, indent=2))
    print("Wrote", p)


if __name__ == "__main__":
    main()
