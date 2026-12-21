#!/usr/bin/env python3
"""Part 4A (on-disk): Audit every dataset physically present under /home/dean/mass-spec/data/ and combined.parquet."""
from __future__ import annotations

import csv
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path("/home/dean/mass-spec-exp-cause1-db-audit")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "build" / "db_audit"))

import pyarrow.parquet as pq
from audit_core import AUDIT_DIR, IndexChecker, audit_smiles_dataset

DATA = Path("/home/dean/mass-spec/data")
CLEAN_COMBINED = Path("/home/dean/mass-spec/build/clean/combined.parquet")

BAD_VALS = {"", "N/A", "n/a", "NA", "na", "-", "--", "nan", "None", "null", "NULL", " "}
IK_RE = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")
MONA_SMI_RE = re.compile(r'"(?:computed )?SMILES=([^"]+)"')
MONA_INCHI_RE = re.compile(r'"InChI=([^"]+)"')


def _clean(v: str | None) -> str | None:
    if v is None:
        return None
    s = v.strip().strip('"').strip()
    return None if s in BAD_VALS else s


def parse_mgf_headers(fp) -> list[dict]:
    """Fast line-by-line MGF header parser (skips peak lines without parsing floats)."""
    rows = []
    in_ions = False
    meta: dict[str, str] = {}
    for raw in fp:
        line = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
        s = line.strip()
        if not s:
            continue
        if s == "BEGIN IONS":
            in_ions = True
            meta = {}
            continue
        if s == "END IONS":
            if in_ions:
                smi = _clean(meta.get("SMILES"))
                inc = _clean(meta.get("INCHI"))
                if inc and not inc.startswith("InChI="):
                    inc = "InChI=" + inc if inc.startswith("1S/") else None
                ik = _clean(meta.get("INCHIKEY"))
                if not ik:
                    aux = _clean(meta.get("INCHIAUX")) or ""
                    if IK_RE.match(aux):
                        ik = aux
                rows.append({"smiles": smi, "inchi": inc, "inchikey": ik})
            in_ions = False
            meta = {}
            continue
        if not in_ions or s[0].isdigit():
            continue
        if "=" in s.split(":")[0] or ":" not in s:
            k, _, v = s.partition("=")
        else:
            k, _, v = s.partition(":")
        ku = k.strip().upper()
        if ku in ("SMILES", "INCHI", "INCHIKEY", "INCHIAUX", "NAME"):
            meta[ku] = v.strip()
    return rows


def parse_msp_headers(fp) -> list[dict]:
    """Fast line-by-line MSP header parser (skips peak lines)."""
    rows = []
    meta: dict[str, str] = {}
    skip_peaks = 0
    for raw in fp:
        line = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
        if skip_peaks > 0:
            skip_peaks -= 1
            continue
        s = line.strip()
        if not s:
            continue
        low = s.lower()
        if low.startswith("num peaks") or low.startswith("num_peaks"):
            m = re.search(r"(\d+)", s)
            skip_peaks = int(m.group(1)) if m else 0
            smi = _clean(meta.get("SMILES"))
            comments = meta.get("COMMENTS", "") + " " + meta.get("COMMENT", "")
            if not smi and comments.strip():
                found = MONA_SMI_RE.findall(comments)
                if found:
                    smi = _clean(found[0])
            inc = _clean(meta.get("INCHI"))
            if not inc and comments.strip():
                found_i = MONA_INCHI_RE.findall(comments)
                if found_i:
                    inc = "InChI=" + found_i[0].strip()
            if inc and not inc.startswith("InChI="):
                inc = "InChI=" + inc if inc.startswith("1S/") else None
            ik = _clean(meta.get("INCHIKEY"))
            rows.append({"smiles": smi, "inchi": inc, "inchikey": ik})
            meta = {}
            continue
        if ":" in s:
            k, _, v = s.partition(":")
            ku = k.strip().upper()
            if ku in ("SMILES", "INCHI", "INCHIKEY"):
                meta[ku] = v.strip()
            elif ku in ("COMMENTS", "COMMENT"):
                meta[ku] = (meta.get(ku, "") + " | " + v.strip()) if ku in meta else v.strip()
    return rows


def load_coconut() -> list[dict]:
    import pyarrow.csv as pcsv
    t = pcsv.read_csv(
        DATA / "coconut" / "coconut_csv-10-2026.csv",
        convert_options=pcsv.ConvertOptions(include_columns=["canonical_smiles", "standard_inchi", "standard_inchi_key"]),
    )
    smis = t.column("canonical_smiles").to_pylist()
    incs = t.column("standard_inchi").to_pylist()
    iks = t.column("standard_inchi_key").to_pylist()
    return [{"smiles": _clean(s), "inchi": _clean(i), "inchikey": _clean(k)} for s, i, k in zip(smis, incs, iks)]


def load_isdb() -> list[dict]:
    rows = []
    for fn in ("isdb_lotus_pos_energySum.mgf", "isdb_lotus_neg_energySum.mgf"):
        with open(DATA / "isdb" / fn, "rb") as f:
            rows.extend(parse_mgf_headers(f))
    return rows


def load_massbank() -> list[dict]:
    with open(DATA / "massbank_2026.03" / "MassBank_NISTformat.msp", "rb") as f:
        return parse_msp_headers(f)


def load_mona() -> list[dict]:
    rows = []
    for zp in sorted((DATA / "mona_natural_products").glob("*-msp.zip")):
        with zipfile.ZipFile(zp) as z:
            for member in z.namelist():
                if member.endswith(".msp"):
                    with z.open(member) as f:
                        rows.extend(parse_msp_headers(f))
    return rows


def load_mona_uncleaned_only() -> list[dict]:
    """Specifically PFP_NP_library and UVPD_Library which were NOT in clean/combined.parquet."""
    rows = []
    for name in ("MoNA-export-PFP_NP_library-msp.zip", "MoNA-export-UVPD_Library-msp.zip"):
        zp = DATA / "mona_natural_products" / name
        with zipfile.ZipFile(zp) as z:
            for member in z.namelist():
                if member.endswith(".msp"):
                    with z.open(member) as f:
                        rows.extend(parse_msp_headers(f))
    return rows


def load_gnps_small() -> dict[str, list[dict]]:
    out = {}
    for p in sorted((DATA / "gnps_small_libraries").glob("*.mgf")):
        with open(p, "rb") as f:
            out[p.stem] = parse_mgf_headers(f)
    return out


def load_boku() -> list[dict]:
    with open(DATA / "boku_flavonoids" / "in-house_MSMS_library.mgf", "rb") as f:
        return parse_mgf_headers(f)


def load_cembio() -> list[dict]:
    rows = []
    with zipfile.ZipFile(DATA / "cembio_oxylipins" / "MSMS_libraries.zip") as z:
        for m in z.namelist():
            if m.endswith(".mgf"):
                with z.open(m) as f:
                    rows.extend(parse_mgf_headers(f))
    return rows


def load_tims_bench_plant() -> list[dict]:
    t = pq.read_table(DATA / "tims_bench_plant" / "plant_spikein_lib.pq", columns=["inchikey_2d"])
    return [{"smiles": None, "inchi": None, "inchikey": _clean(v)} for v in t.column("inchikey_2d").to_pylist()]


def load_gnps_multiplex() -> list[dict]:
    rows = []
    for i in (1, 2, 3, 4):
        p = DATA / "gnps_multiplex" / f"MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-{i}.mgf"
        with open(p, "rb") as f:
            rows.extend(parse_mgf_headers(f))
    return rows


def load_train() -> list[dict]:
    t = pq.read_table(DATA / "competition" / "train.parquet", columns=["normalized_smiles", "inchikey"])
    smis = t.column("normalized_smiles").to_pylist()
    iks = t.column("inchikey").to_pylist()
    return [{"smiles": _clean(s), "inchi": None, "inchikey": _clean(k)} for s, k in zip(smis, iks)]


def load_combined_cleaned() -> list[dict]:
    t = pq.read_table(CLEAN_COMBINED, columns=["normalized_smiles", "inchikey"])
    smis = t.column("normalized_smiles").to_pylist()
    iks = t.column("inchikey").to_pylist()
    return [{"smiles": _clean(s), "inchi": None, "inchikey": _clean(k)} for s, k in zip(smis, iks)]


def main() -> None:
    checker = IndexChecker()
    results = {}

    datasets = [
        ("coconut_2026_10", load_coconut, "COCONUT 2.0 October 2026 CSV (on disk, CC0)"),
        ("isdb_lotus", load_isdb, "ISDB 5.0.0 LOTUS CFM-ID pos+neg MGFs (on disk, CC BY 4.0)"),
        ("massbank_2026_03", load_massbank, "MassBank 2026.03 full MSP including GC/EI/CI (on disk, CC BY-SA 4.0)"),
        ("mona_natural_products_all", load_mona, "All 13 MoNA NP MSP archives including PFP_NP and UVPD (on disk)"),
        ("mona_pfp_uvpd_only", load_mona_uncleaned_only, "MoNA PFP_NP + UVPD subsets excluded from combined.parquet"),
        ("boku_flavonoids", load_boku, "BOKU flavonoids MGF (on disk, CC BY 4.0)"),
        ("cembio_oxylipins", load_cembio, "CEMBIO oxylipins all 4 MGFs in zip (on disk, CC BY 4.0)"),
        ("tims_bench_plant", load_tims_bench_plant, "TIMS-Bench plant spike-in parquet (InChIKey only, CC BY 4.0)"),
        ("competition_train", load_train, "Competition train.parquet (on disk)"),
        ("combined_cleaned_library", load_combined_cleaned, "Cleaned combined.parquet (includes pruned libraries)"),
    ]

    for name, loader, notes in datasets:
        rows = loader()
        results[name] = audit_smiles_dataset(name, rows, checker, processes=20, notes=notes)

    # GNPS small libraries: combined AND per-file
    gs = load_gnps_small()
    all_gs = []
    for lib_name, lib_rows in gs.items():
        all_gs.extend(lib_rows)
        results[f"gnps_small__{lib_name}"] = audit_smiles_dataset(
            f"gnps_small__{lib_name}", lib_rows, checker, processes=20,
            notes=f"GNPS small library: {lib_name} (on disk)",
        )
    results["gnps_small_libraries_all"] = audit_smiles_dataset(
        "gnps_small_libraries_all", all_gs, checker, processes=20,
        notes="All 7 GNPS small libraries combined (on disk)",
    )

    # GNPS multiplex (kept strictly separate from NPs!)
    mx = load_gnps_multiplex()
    results["gnps_multiplex"] = audit_smiles_dataset(
        "gnps_multiplex", mx, checker, processes=20,
        notes="GNPS multiplex synthesis FILTERED partitions 1-4 (SEPARATE from NPs; Tier C failed on Kaggle)",
    )

    out_path = AUDIT_DIR / "part4a_ondisk.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
