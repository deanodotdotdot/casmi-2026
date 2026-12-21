"""Audit 6: External Library Overlap Audit (Round 4 Section 4.5).

Metadata-only new-key & CHO overlap audit of:
1. WUR 2025 High-Res MSn (`Zenodo 20552932` / latest `20552933`, `CC-BY-4.0`)
2. MetaSci timsTOF Pro 2 (`MSV000101494`, `CC0`) — downloads ONLY the 165 small annotation CSVs
   from `search/Search Engine Files/` into this worktree's `build/wave8_diag/metasci_csv/`
   (NEVER any raw data!).

Cross-checks resolved IK14s against `/home/dean/mass-spec/build/isomer_rank/reference/keys.npy`,
`collect_banned_keys()`, and `legacy-pipeline/benchmark/frozen/final_slice_t1.txt`.
Zero CASMI files read. Zero GPU compute.
"""
from __future__ import annotations

import csv
import ftplib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq

from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
from pipeline.paths import INPUTS, OUT

OUT_DIR = Path(__file__).resolve().parent
WORK = OUT / "wave8_diag" / "metasci_csv"

_ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def _formula_element_class(formula: str) -> str:
    if not formula:
        return "unknown"
    elems = {m.group(1) for m in _ELEM_RE.finditer(formula.strip())}
    if not elems:
        return "unknown"
    if elems.issubset({"C", "H", "O"}) and "C" in elems:
        return "CHO"
    if elems.issubset({"C", "H", "N", "O"}) and "C" in elems and "N" in elems:
        return "CHNO"
    return "other"


def _audit_wur_zenodo() -> dict[str, Any]:
    def _get(url: str) -> tuple[int, Any]:
        req = urllib.request.Request(url, headers={"User-Agent": "mass-spec-audit/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=25) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, str(e)
        except Exception as e:
            return -1, f"{type(e).__name__}: {e}"

    st_p, parent = _get("https://zenodo.org/api/records/20552932")
    latest_id = parent.get("id") if isinstance(parent, dict) else 20552933
    st_f, files_resp = _get(f"https://zenodo.org/api/records/{latest_id}/files")
    st_v, vers = _get(f"https://zenodo.org/api/records/{latest_id}/versions")
    versions_list = [
        {
            "id": h.get("id"),
            "access_right": (h.get("metadata") or {}).get("access_right"),
            "publication_date": (h.get("metadata") or {}).get("publication_date"),
        }
        for h in (vers.get("hits", {}).get("hits", []) if isinstance(vers, dict) else [])
    ]
    meta = parent.get("metadata", {}) if isinstance(parent, dict) else {}
    access_right = meta.get("access_right")
    return {
        "concept_doi": "10.5281/zenodo.20552932",
        "latest_record_id": latest_id,
        "title": meta.get("title"),
        "license": (meta.get("license") or {}).get("id"),
        "access_right": access_right,
        "files_endpoint_http_status": st_f,
        "versions": versions_list,
        "publicly_downloadable": bool(access_right == "open" and st_f == 200),
        "recommendation": "NO_GO_BLOCKED" if access_right != "open" else "GO",
        "reason": (
            f"Zenodo record {latest_id} (concept 20552932, WUR Mass Spectral Library) has "
            f"access_right={access_right!r} and /files returns HTTP {st_f}. No open version exists; "
            f"cannot be ingested automatically without manual access approval."
        ),
    }


def _download_metasci_csvs() -> list[Path]:
    WORK.mkdir(parents=True, exist_ok=True)
    ftp = ftplib.FTP_TLS("massive-ftp.ucsd.edu", timeout=30)
    ftp.login()
    ftp.prot_p()
    ftp.cwd("/v12/MSV000101494/search/Search Engine Files")
    names = [n for n in ftp.nlst() if n.lower().endswith(".csv")]
    paths: list[Path] = []
    for fn in sorted(names):
        safe = fn.replace("/", "_")
        dst = WORK / safe
        if not dst.is_file() or dst.stat().st_size == 0:
            with dst.open("wb") as f:
                ftp.retrbinary("RETR " + fn, f.write)
        paths.append(dst)
    ftp.quit()
    return paths


def _pubchem_name_to_ik14(query: str) -> str | None:
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        + urllib.parse.quote(query, safe="")
        + "/property/InChIKey/JSON"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "mass-spec-audit/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            d = json.loads(r.read().decode("utf-8"))
            props = d.get("PropertyTable", {}).get("Properties", [])
            if props and props[0].get("InChIKey"):
                return str(props[0]["InChIKey"]).split("-")[0]
    except Exception:
        return None
    return None


def _audit_metasci(ref_keys: set[str], banned_all: set[str]) -> dict[str, Any]:
    t0 = time.time()
    csv_paths = _download_metasci_csvs()
    total_bytes = sum(p.stat().st_size for p in csv_paths)

    # Parse all 165 CSVs
    # Two schemas observed:
    #   Schema A: Bucket label, RT, m/z, Name, Formula, KEGG, ...
    #   Schema B: FEATURE_ID, RT, PEPMASS, CCS, SIGMA_SCORE, NAME_METABOSCAPE, MOLECULAR_FORMULA, ADDUCT, KEGG, CAS, ...
    compounds: dict[str, dict[str, Any]] = {}  # keyed by normalized lowercase name
    n_rows_total = 0
    n_rows_named = 0
    schema_counts = {"schema_A_short": 0, "schema_B_metaboscape": 0, "other": 0}

    for p in csv_paths:
        with p.open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            cols = set(reader.fieldnames or [])
            if "Name" in cols and "Formula" in cols:
                schema_counts["schema_A_short"] += 1
                name_c, form_c, kegg_c, cas_c = "Name", "Formula", "KEGG", "CAS"
            elif "NAME_METABOSCAPE" in cols:
                schema_counts["schema_B_metaboscape"] += 1
                name_c, form_c, kegg_c, cas_c = "NAME_METABOSCAPE", "MOLECULAR_FORMULA", "KEGG", "CAS"
            else:
                schema_counts["other"] += 1
                continue

            for row in reader:
                n_rows_total += 1
                name = (row.get(name_c) or "").strip()
                if not name:
                    continue
                n_rows_named += 1
                form = (row.get(form_c) or "").strip()
                kegg = (row.get(kegg_c) or "").strip()
                cas = (row.get(cas_c) or "").strip()
                nkey = name.lower()
                if nkey not in compounds:
                    compounds[nkey] = {
                        "name": name,
                        "formula": form,
                        "kegg": kegg,
                        "cas": cas,
                        "element_class": _formula_element_class(form),
                        "files": 1,
                    }
                else:
                    rec = compounds[nkey]
                    rec["files"] += 1
                    if not rec["formula"] and form:
                        rec["formula"] = form
                        rec["element_class"] = _formula_element_class(form)
                    if not rec["kegg"] and kegg:
                        rec["kegg"] = kegg
                    if not rec["cas"] and cas:
                        rec["cas"] = cas

    # Build KEGG -> IK14 map from pool.parquet
    pool = pq.read_table(INPUTS / "pool" / "pool.parquet", columns=["molecule_key", "kegg"]).to_pandas()
    pool_kegg = pool.loc[pool["kegg"].notna() & (pool["kegg"].astype(str) != "")]
    kegg_to_ik14: dict[str, str] = {}
    for mk, kg in zip(pool_kegg["molecule_key"].astype(str), pool_kegg["kegg"].astype(str)):
        for tok in re.split(r"[;,\s]+", kg.strip()):
            if tok and tok not in kegg_to_ik14:
                kegg_to_ik14[tok] = mk

    # Step 1: Resolve via KEGG ID in pool.parquet
    resolved_ik14: dict[str, str] = {}  # nkey -> ik14
    unresolved_keys: list[str] = []
    for nkey, rec in compounds.items():
        kg = rec["kegg"]
        hit = None
        if kg:
            for tok in re.split(r"[;,\s]+", kg):
                if tok in kegg_to_ik14:
                    hit = kegg_to_ik14[tok]
                    break
        if hit:
            resolved_ik14[nkey] = hit
        else:
            unresolved_keys.append(nkey)

    n_resolved_via_kegg = len(resolved_ik14)

    # Step 2: Resolve remaining unique names/CAS via PubChem PUG-REST (capped at 450 requests / 120s)
    n_pubchem_queried = 0
    n_resolved_via_pubchem = 0
    t_pc = time.time()
    for nkey in unresolved_keys:
        if n_pubchem_queried >= 450 or (time.time() - t_pc) > 110.0:
            break
        rec = compounds[nkey]
        q = rec["cas"] if rec["cas"] else rec["name"]
        # Clean leading '?' from MetaboScape names like '?-D-tagatopyranose'
        q_clean = re.sub(r"^\?-", "", q).strip()
        if not q_clean:
            continue
        n_pubchem_queried += 1
        ik = _pubchem_name_to_ik14(q_clean)
        if ik is None and rec["cas"] and rec["name"]:
            ik = _pubchem_name_to_ik14(re.sub(r"^\?-", "", rec["name"]).strip())
        if ik:
            resolved_ik14[nkey] = ik
            n_resolved_via_pubchem += 1

    # Deduplicate by IK14 and compute overlap against reference/ and banned_all
    ik14_to_class: dict[str, str] = {}
    for nkey, ik in resolved_ik14.items():
        cls = compounds[nkey]["element_class"]
        if ik not in ik14_to_class or ik14_to_class[ik] == "unknown":
            ik14_to_class[ik] = cls

    all_ik14 = set(ik14_to_class.keys())
    in_banned = all_ik14 & banned_all
    in_ref = all_ik14 & ref_keys
    net_new = all_ik14 - banned_all - ref_keys
    net_new_cho = {ik for ik in net_new if ik14_to_class[ik] == "CHO"}
    net_new_chno = {ik for ik in net_new if ik14_to_class[ik] == "CHNO"}

    # Class distribution of ALL unique MetaSci compounds (even unresolved)
    all_comp_classes: dict[str, int] = {}
    for rec in compounds.values():
        c = rec["element_class"]
        all_comp_classes[c] = all_comp_classes.get(c, 0) + 1

    # Extrapolated upper bound if all unresolved compounds resolved at the same net-new rate
    res_rate = len(resolved_ik14) / max(1, len(compounds))
    est_total_net_new = int(round(len(net_new) / res_rate)) if res_rate > 0 else 0
    est_total_net_new_cho = int(round(len(net_new_cho) / res_rate)) if res_rate > 0 else 0

    rec_str = "GO" if (len(net_new) >= 500 or len(net_new_cho) >= 200) else "LOW_PRIORITY_NO_GO"
    return {
        "accession": "MSV000101494",
        "title": "MetaSci Library Bruker Pro 2 TIMSqTOF",
        "license": "CC0",
        "elapsed_s": round(time.time() - t0, 2),
        "n_csv_files_downloaded": len(csv_paths),
        "total_csv_bytes": total_bytes,
        "schema_counts": schema_counts,
        "n_csv_rows_total": n_rows_total,
        "n_csv_rows_named": n_rows_named,
        "n_unique_named_compounds": len(compounds),
        "unique_compound_element_classes": all_comp_classes,
        "n_resolved_via_kegg_pool": n_resolved_via_kegg,
        "n_pubchem_queried": n_pubchem_queried,
        "n_resolved_via_pubchem": n_resolved_via_pubchem,
        "n_total_compounds_resolved": len(resolved_ik14),
        "compound_resolution_rate": round(res_rate, 4),
        "n_unique_resolved_ik14": len(all_ik14),
        "n_in_banned_keys": len(in_banned),
        "n_in_existing_reference": len(in_ref),
        "n_net_new_ik14_resolved": len(net_new),
        "n_net_new_cho_resolved": len(net_new_cho),
        "n_net_new_chno_resolved": len(net_new_chno),
        "extrapolated_net_new_ik14_if_100pct_resolved": est_total_net_new,
        "extrapolated_net_new_cho_if_100pct_resolved": est_total_net_new_cho,
        "recommendation": rec_str,
        "reason": (
            f"MetaSci MSV000101494 (CC0, Bruker timsTOF Pro 2) has {len(compounds):,} unique named compounds "
            f"across {len(csv_paths)} CSVs ({all_comp_classes.get('CHO', 0):,} CHO). "
            f"Resolved {len(all_ik14):,} unique IK14s ({res_rate*100:.1f}% of named compounds): "
            f"{len(in_ref):,} already in reference/, {len(in_banned):,} banned -> "
            f"{len(net_new):,} net-new IK14 ({len(net_new_cho):,} net-new CHO) resolved; "
            f"extrapolated ceiling ~{est_total_net_new:,} net-new IK14 (~{est_total_net_new_cho:,} CHO). "
            f"Note: MGF files lack SMILES/InChIKey headers and require joining feature IDs to MetaboScape CSVs."
        ),
    }


def main() -> None:
    t0 = time.time()
    banned_raw = collect_banned_keys()
    banned = set(banned_raw[0]) if isinstance(banned_raw, tuple) else set(banned_raw)
    t1_path = ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "final_slice_t1.txt"
    t1_keys = {
        line.strip()
        for line in t1_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    banned_all = banned | t1_keys
    ref_keys = set(np.load(INPUTS / "isomer_rank" / "reference" / "keys.npy", allow_pickle=True).astype(str))

    wur = _audit_wur_zenodo()
    metasci = _audit_metasci(ref_keys, banned_all)

    out = {
        "schema_version": "audit6_external_lib_overlap/v1",
        "elapsed_s": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "reference_keys_count": len(ref_keys),
        "banned_keys_count": len(banned_all),
        "wur_2025": wur,
        "metasci_msv000101494": metasci,
    }
    (OUT_DIR / "audit6_external_lib_overlap.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(f"[Audit 6] Done in {out['elapsed_s']}s")
    print(f"  WUR 2025: {wur['recommendation']} | access_right={wur['access_right']} | files_http={wur['files_endpoint_http_status']}")
    print(
        f"  MetaSci MSV000101494: {metasci['recommendation']} | named={metasci['n_unique_named_compounds']} "
        f"| resolved_ik14={metasci['n_unique_resolved_ik14']} ({metasci['compound_resolution_rate']*100:.1f}%) "
        f"| in_ref={metasci['n_in_existing_reference']} | banned={metasci['n_in_banned_keys']} "
        f"| net_new_ik14={metasci['n_net_new_ik14_resolved']} (CHO={metasci['n_net_new_cho_resolved']}) "
        f"| extrap_new={metasci['extrapolated_net_new_ik14_if_100pct_resolved']} (CHO={metasci['extrapolated_net_new_cho_if_100pct_resolved']})"
    )


if __name__ == "__main__":
    main()
