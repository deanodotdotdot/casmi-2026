"""Wave 14 Task T06 — Measurement M14: Public External Library Source Diff.

Compares per-source spectrum & unique IK14 counts in:
  - `/home/dean/mass-spec/build/clean/combined.parquet`
  - `/home/dean/mass-spec/build/track1_w9g_metasci_timstof/metasci_clean.parquet`
against:
  - Local downloaded GNPS Multiplex Synthesis Library (`data/gnps_multiplex/MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-1..4.mgf`,
    permitted by host ruling Topic 757307, CC0, not yet ingested into `combined.parquet`)
  - Local downloaded MassBank 2026.03 (`data/massbank_2026.03/MassBank.json`,
    excluding CC-*-ND records, compared against `combined.parquet`)
  - Public Kaggle external library metadata (`taeyangg4/casmi26-extlib-gnps-full`,
    `samartalwar/casmi-2026-spectral-library-massbankharmonized`) and `data/gnps_multiplex/gnps2_libraries.json`.

Strict rules:
  - 0 CU, zero CASMI reads, zero downloads into main, never unpickle from `data/`.
  - Uses `.venv/bin/python -I`, `OMP_NUM_THREADS=1`, <= 4 workers.

Usage:
    nice -n 10 .venv/bin/python -I pipeline/results/w14_t06_diag_extlib_m3_m14/run_m14_extlib_diff.py
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import pyarrow.parquet as pq

from pipeline.paths import INPUTS

OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = Path("/home/dean/mass-spec/data")
COMBINED_PATH = INPUTS / "clean" / "combined.parquet"
METASCI_PATH = INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet"
POOL_PATH = INPUTS / "pool" / "pool.parquet"


def _inchi_to_ik14_chunk(inchis: list[str]) -> dict[str, str]:
    from rdkit import RDLogger
    from rdkit.Chem import inchi as rd_inchi

    RDLogger.DisableLog("rdApp.*")
    out: dict[str, str] = {}
    for s in inchis:
        try:
            ik = rd_inchi.InchiToInchiKey(s)
            if ik and len(ik) >= 14:
                out[s] = ik[:14]
        except Exception:
            pass
    return out


def _smiles_to_ik14_chunk(smiles_list: list[str]) -> dict[str, str]:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    out: dict[str, str] = {}
    for s in smiles_list:
        try:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                ik = Chem.MolToInchiKey(m)
                if ik and len(ik) >= 14:
                    out[s] = ik[:14]
        except Exception:
            pass
    return out


def _parallel_map(fn, items: list[str], n_workers: int = 4) -> dict[str, str]:
    if not items:
        return {}
    if len(items) < 2000 or n_workers <= 1:
        return fn(items)
    chunks = [items[i::n_workers] for i in range(n_workers)]
    out: dict[str, str] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(fn, chunks):
            out.update(res)
    return out


def parse_gnps_multiplex_mgfs(mgf_dir: Path, existing_iks: set[str], pool_iks: set[str], coconut_iks: set[str]) -> tuple[dict[str, Any], set[str]]:
    """Stream MGF headers only from MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-1..4.mgf."""
    files = sorted(mgf_dir.glob("MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-*.mgf"))
    per_file: list[dict[str, Any]] = []
    all_inchis: set[str] = set()
    all_fallback_smiles: set[str] = set()
    file_records: dict[str, list[tuple[str, str, str, str]]] = {}

    for fp in files:
        recs: list[tuple[str, str, str, str]] = []
        in_rec = False
        inchi = ""
        smiles = ""
        ionmode = ""
        inst = ""
        with fp.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if s == "BEGIN IONS":
                    in_rec = True
                    inchi = ""
                    smiles = ""
                    ionmode = ""
                    inst = ""
                elif s == "END IONS":
                    if in_rec:
                        recs.append((inchi, smiles, ionmode, inst))
                        if inchi and inchi.startswith("InChI="):
                            all_inchis.add(inchi)
                        elif smiles and smiles not in ("N/A", ""):
                            all_fallback_smiles.add(smiles)
                    in_rec = False
                elif in_rec:
                    if s.startswith("INCHI="):
                        inchi = s[6:].strip()
                    elif s.startswith("SMILES="):
                        smiles = s[7:].strip()
                    elif s.startswith("IONMODE="):
                        ionmode = s[8:].strip()
                    elif s.startswith("SOURCE_INSTRUMENT="):
                        inst = s[18:].strip()
        file_records[fp.name] = recs

    print(
        f"[m14] GNPS multiplex parsed {sum(len(v) for v in file_records.values()):,} spectra: "
        f"{len(all_inchis):,} unique InChI, {len(all_fallback_smiles):,} fallback SMILES"
    )
    inchi_map = _parallel_map(_inchi_to_ik14_chunk, sorted(all_inchis), n_workers=4)
    smi_map = _parallel_map(_smiles_to_ik14_chunk, sorted(all_fallback_smiles), n_workers=4)

    all_iks: set[str] = set()
    inst_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    total_spectra = 0
    valid_struct_spectra = 0

    for fname, recs in file_records.items():
        f_iks: set[str] = set()
        f_valid = 0
        for inchi, smiles, ionmode, inst in recs:
            total_spectra += 1
            ik14 = inchi_map.get(inchi) if inchi else None
            if not ik14 and smiles:
                ik14 = smi_map.get(smiles)
            if ik14:
                f_valid += 1
                valid_struct_spectra += 1
                f_iks.add(ik14)
                all_iks.add(ik14)
                inst_counts[inst or "unknown"] += 1
                mode_counts[ionmode or "unknown"] += 1
        per_file.append(
            {
                "file": fname,
                "spectra": len(recs),
                "valid_structure_spectra": f_valid,
                "unique_ik14": len(f_iks),
                "missing_vs_combined_metasci": len(f_iks - existing_iks),
            }
        )

    missing_iks = all_iks - existing_iks
    missing_in_pool = missing_iks & pool_iks if pool_iks else set()
    missing_in_coconut = missing_iks & coconut_iks if coconut_iks else set()
    return {
        "source": "gnps_multiplex_filtered_partitions_1_to_4",
        "topic_ruling": "Topic 757307 (host-approved)",
        "licence": "CC0",
        "nist_status": "clean (reverse-metabolomics synthesis conjugates, zero NIST)",
        "total_spectra": total_spectra,
        "valid_structure_spectra": valid_struct_spectra,
        "unique_ik14": len(all_iks),
        "overlap_with_combined_metasci": len(all_iks & existing_iks),
        "missing_ik14_vs_combined_metasci": len(missing_iks),
        "missing_ik14_present_in_candidate_pool": len(missing_in_pool),
        "missing_ik14_present_in_coconut": len(missing_in_coconut),
        "instrument_counts": dict(inst_counts.most_common(10)),
        "ionmode_counts": dict(mode_counts.most_common(10)),
        "per_file": per_file,
    }, missing_iks


def parse_massbank_2026_json(mb_json_path: Path, existing_iks: set[str], pool_iks: set[str], coconut_iks: set[str]) -> tuple[dict[str, Any], set[str]]:
    """Parse local data/massbank_2026.03/MassBank.json (JSON-LD) and diff permitted IK14s."""
    import re

    if not mb_json_path.is_file():
        return {"error": f"Missing {mb_json_path}"}, set()
    data = json.loads(mb_json_path.read_text(encoding="utf-8"))
    ik_re = re.compile(r"\b([A-Z]{14})-[A-Z]{10}-[A-Z]\b")
    total_entries = len(data)
    dataset_records = 0
    nd_excluded = 0
    ms2_permitted = 0
    lic_counts: Counter[str] = Counter()
    all_permitted_iks: set[str] = set()
    ms2_permitted_iks: set[str] = set()
    no_ik_count = 0

    for rec in data:
        if rec.get("@type") != "Dataset":
            continue
        dataset_records += 1
        lic = str(rec.get("license") or "unspecified").strip()
        lic_counts[lic] += 1
        lic_l = lic.lower()
        if "by-nd" in lic_l or "by-nc-nd" in lic_l or "-nd/" in lic_l or lic_l.endswith("-nd"):
            nd_excluded += 1
            continue
        name = str(rec.get("name") or "")
        desc = str(rec.get("description") or "")
        is_ms2 = ("; MS2;" in name) or (" MS2 " in desc)
        if is_ms2:
            ms2_permitted += 1
        m = ik_re.search(desc)
        if m:
            ik14 = m.group(1)
            all_permitted_iks.add(ik14)
            if is_ms2:
                ms2_permitted_iks.add(ik14)
        else:
            no_ik_count += 1

    missing_all = all_permitted_iks - existing_iks
    missing_ms2 = ms2_permitted_iks - existing_iks
    return {
        "source": "massbank_2026.03_full_json",
        "licence": "per-record CC (CC-*-ND excluded)",
        "nist_status": "clean (public MassBank/MassBank-data)",
        "total_jsonld_entries": total_entries,
        "dataset_records": dataset_records,
        "nd_excluded_records": nd_excluded,
        "ms2_permitted_records": ms2_permitted,
        "records_without_inchikey_in_desc": no_ik_count,
        "unique_ik14_all_permitted": len(all_permitted_iks),
        "unique_ik14_ms2_permitted": len(ms2_permitted_iks),
        "missing_ik14_all_vs_combined_metasci": len(missing_all),
        "missing_ik14_ms2_vs_combined_metasci": len(missing_ms2),
        "missing_ik14_ms2_in_candidate_pool": len(missing_ms2 & pool_iks) if pool_iks else 0,
        "missing_ik14_ms2_in_coconut": len(missing_ms2 & coconut_iks) if coconut_iks else 0,
        "top_licences": dict(lic_counts.most_common(10)),
    }, missing_ms2


def parse_gnps2_catalog(catalog_path: Path) -> dict[str, Any]:
    """Extract key library sizes from local data/gnps_multiplex/gnps2_libraries.json."""
    if not catalog_path.is_file():
        return {"error": f"Missing {catalog_path}"}
    raw = json.loads(catalog_path.read_text(encoding="utf-8"))
    rows = raw if isinstance(raw, list) else raw.get("libraries", [])
    interesting = []
    for item in rows:
        name = str(item.get("libraryname") or item.get("name") or "")
        cnt = int(item.get("spectra_count") or item.get("count") or 0)
        if any(k in name.upper() for k in ("MULTIPLEX", "GNPS-LIBRARY", "MASSBANK", "MONA", "MSNLIB", "NIST")):
            interesting.append({"libraryname": name, "spectra_count": cnt})
    interesting.sort(key=lambda x: -x["spectra_count"])
    return {
        "total_libraries_in_catalog": len(rows),
        "selected_libraries": interesting[:25],
    }


def run_m14() -> dict[str, Any]:
    t0 = time.time()
    print("[m14] Reading combined.parquet & metasci_clean.parquet...")
    comb = pq.read_table(COMBINED_PATH, columns=["ingest_lib", "inchikey14", "licence"]).to_pandas()
    meta = pq.read_table(METASCI_PATH, columns=["ingest_lib", "inchikey14"]).to_pandas()

    comb_iks = set(comb["inchikey14"].dropna().astype(str))
    meta_iks = set(meta["inchikey14"].dropna().astype(str))
    existing_iks = comb_iks | meta_iks

    # Load candidate pool IK14s (read-only) to check how many missing IK14s actually appear in our candidate pool / COCONUT
    pool_iks: set[str] = set()
    coconut_iks: set[str] = set()
    if POOL_PATH.is_file():
        pf = pq.ParquetFile(POOL_PATH)
        key_col = "molecule_key" if "molecule_key" in pf.schema.names else ("inchikey14" if "inchikey14" in pf.schema.names else None)
        if key_col:
            cols = [key_col] + (["in_coconut"] if "in_coconut" in pf.schema.names else [])
            pool_df = pq.read_table(POOL_PATH, columns=cols).to_pandas()
            pool_iks = set(pool_df[key_col].dropna().astype(str))
            if "in_coconut" in pool_df.columns:
                coconut_iks = set(pool_df.loc[pool_df["in_coconut"] == True, key_col].dropna().astype(str))  # noqa: E712
            print(f"[m14] Loaded candidate pool ({key_col}): {len(pool_iks):,} unique IK14 ({len(coconut_iks):,} in COCONUT)")

    per_source_rows: list[dict[str, Any]] = []
    for lib, grp in comb.groupby("ingest_lib", sort=False):
        lics = sorted(set(grp["licence"].dropna().astype(str)))
        per_source_rows.append(
            {
                "ingest_lib": str(lib),
                "spectra": int(len(grp)),
                "unique_ik14": int(grp["inchikey14"].nunique()),
                "licence": ",".join(lics),
            }
        )
    per_source_rows.sort(key=lambda r: -r["spectra"])
    per_source_rows.append(
        {
            "ingest_lib": "metasci_timstof_w9g (installed separately)",
            "spectra": int(len(meta)),
            "unique_ik14": int(len(meta_iks)),
            "new_ik14_vs_combined": int(len(meta_iks - comb_iks)),
            "licence": "CC0/public",
        }
    )

    print("[m14] Parsing local GNPS Multiplex Synthesis Library (Filtered Partitions 1-4)...")
    gnps_mplex, mplex_missing_iks = parse_gnps_multiplex_mgfs(DATA_DIR / "gnps_multiplex", existing_iks, pool_iks, coconut_iks)

    print("[m14] Parsing local MassBank 2026.03 full JSON...")
    mb_2026, mb_missing_iks = parse_massbank_2026_json(DATA_DIR / "massbank_2026.03" / "MassBank.json", existing_iks, pool_iks, coconut_iks)
    union_missing_iks = mplex_missing_iks | mb_missing_iks

    gnps2_cat = parse_gnps2_catalog(DATA_DIR / "gnps_multiplex" / "gnps2_libraries.json")

    # Documented Kaggle public external library metadata (read-only CLI `kaggle datasets files` + `metadata`)
    kaggle_public_refs = {
        "taeyangg4/casmi26-extlib-gnps-full": {
            "files": ["BUILD.json (947 B)", "SHA256SUMS (318 B)", "ext_meta.parquet (7.55 MB)", "ext_mz.npy (101.7 MB)", "ext_in.npy (101.7 MB)"],
            "total_spectra": 198581,
            "unique_ik14": 147414,
            "breakdown": {
                "GNPS_MULTIPLEX_SYNTHESIS_LIBRARY_ALL": 194652,
                "other_public_GNPS_MassBank_MoNA_MSnLib_MS2DeepScore_MassSpecGym": 3929,
                "of_which_GNPS_NIST14_MATCHES_grandfathered": 117,
            },
            "licence": "CC BY-NC-SA 4.0 (upstream CC0 for GNPS)",
            "nist_status": "zero NIST spectra (117 grandfathered GNPS-NIST14-MATCHES)",
        },
        "samartalwar/casmi-2026-spectral-library-massbankharmonized": {
            "files": ["spectra.parquet (43.9 MB)", "structures_with_fingerprints.parquet (3.04 MB)", "spectra_preview.csv (902 KB)"],
            "total_spectra": 139744,
            "unique_structures": 20204,
            "institutions": 61,
            "casmi_2012_2016_subset_spectra": 648,
            "nd_excluded_records": 149,
            "licence": "CC BY-NC-SA 4.0 (per-record CC preserved, CC-*-ND excluded)",
            "nist_status": "clean (MassBank/MassBank-data)",
        },
    }

    t27_go = len(union_missing_iks) >= 500

    out = {
        "schema_version": "w14_t06_m14_extlib_diff/v1",
        "casmi_reads": 0,
        "elapsed_seconds": round(time.time() - t0, 2),
        "current_local_inventory": {
            "combined_parquet_spectra": int(len(comb)),
            "combined_parquet_unique_ik14": int(len(comb_iks)),
            "metasci_clean_spectra": int(len(meta)),
            "metasci_clean_unique_ik14": int(len(meta_iks)),
            "metasci_new_ik14_vs_combined": int(len(meta_iks - comb_iks)),
            "combined_plus_metasci_unique_ik14": int(len(existing_iks)),
            "per_source": per_source_rows,
        },
        "missing_local_downloaded_sources": {
            "gnps_multiplex_filtered_1_to_4": gnps_mplex,
            "massbank_2026_03_full_json": mb_2026,
        },
        "gnps2_catalog_snapshot": gnps2_cat,
        "kaggle_public_extlibs_metadata": kaggle_public_refs,
        "t27_gate": {
            "threshold_missing_permitted_ik14": 500,
            "gnps_multiplex_missing_ik14": int(gnps_mplex["missing_ik14_vs_combined_metasci"]),
            "massbank_2026_03_ms2_missing_ik14": int(mb_2026.get("missing_ik14_ms2_vs_combined_metasci", 0)),
            "exact_union_missing_permitted_ik14": len(union_missing_iks),
            "exact_union_missing_in_candidate_pool": len(union_missing_iks & pool_iks),
            "exact_union_missing_in_coconut": len(union_missing_iks & coconut_iks),
            "verdict": "GO" if t27_go else "DROP",
        },
    }

    out_path = OUT_DIR / "m14_extlib_source_diff.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[m14] Wrote {out_path} in {out['elapsed_seconds']}s")
    print(
        f"[m14] GNPS multiplex missing IK14s: {gnps_mplex['missing_ik14_vs_combined_metasci']:,} "
        f"(of {gnps_mplex['unique_ik14']:,} unique, {gnps_mplex['missing_ik14_present_in_candidate_pool']:,} in pool)"
    )
    print(
        f"[m14] MassBank 2026.03 MS2 missing IK14s: {mb_2026.get('missing_ik14_ms2_vs_combined_metasci', 0):,} "
        f"(of {mb_2026.get('unique_ik14_ms2_permitted', 0):,} unique MS2 permitted, "
        f"{mb_2026.get('missing_ik14_ms2_in_candidate_pool', 0):,} in pool)"
    )
    print(f"[m14] T27 gate (>= 500 permitted missing IK14s): {out['t27_gate']['verdict']}")
    return out


if __name__ == "__main__":
    run_m14()
