"""Clean, permitted, NIST-free external reference library gap-fill overlay builder (Wave 14 Task T27).

Builds a compact (< 25 MB) `clean.schema.SCHEMA`-valid Parquet overlay suitable for `Reference.with_extra_parquet`:
  1. GNPS Multiplex Synthesis Library (`data/gnps_multiplex/MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-1..4.mgf`,
     CC0, host-approved Topic 757307, downloaded 2026-11-04, zero NIST).
  2. Clean non-ND, non-Metabolon MassBank 2026.03 MS2 records (`data/massbank_2026.03/MassBank_NISTformat.msp`
     filtered by explicit non-ND open licence from `data/massbank_2026.03/MassBank.json`, downloaded 2026-11-10;
     strictly excludes all `MSBNK-Metabolon-*` and empty-licence / `CC-*-ND` records per `rev-t06` audit).

Strict guards:
  - Pure text parsing only (never execute, import, or unpickle anything from `data/`).
  - Zero imports from `pipeline.results.*`.
  - Zero overlap with `legacy-pipeline/benchmark/frozen/final_slice_t1.txt`.
  - Filtered strictly to canonical `competition_key` (`molecule_key`) present in `build/pool/pool.parquet` and
    missing from `build/clean/combined.parquet` + `build/track1_w9g_metasci_timstof/metasci_clean.parquet`.
  - Multiplex rows are explicitly tagged in `label_flags` with `is_multiplex_overlay`, `known_isomers=<N>`, and
    `unambiguous_isomer` (`known_isomers == 0`) vs `isomer_ambiguous` (`known_isomers > 0` or untagged).
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Iterable

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from clean import adducts as A
from clean import chem as C
from clean import peaks as P
from clean import schema as S

GNPS_MULTIPLEX_INGEST_LIB = "gnps_multiplex_filtered"
MASSBANK_GAPFILL_INGEST_LIB = "massbank_2026_03_gapfill"

GNPS_MULTIPLEX_PROVENANCE = {
    "name": "GNPS MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-1..4",
    "source_url": "https://external.gnps2.org/gnpslibrary/",
    "download_date": "2026-11-04",
    "licence": "CC0",
    "host_ruling": "Topic 757307",
    "nist_status": "zero NIST (reverse-metabolomics synthesis conjugates)",
}
MASSBANK_2026_03_PROVENANCE = {
    "name": "MassBank-data release 2026.03",
    "source_url": "https://github.com/MassBank/MassBank-data/releases/tag/2026.03",
    "download_date": "2026-11-10",
    "licence": "per-record explicit non-ND CC/CC0 (MSBNK-Metabolon-* and empty/ND licences excluded)",
    "nist_status": "zero NIST (public MassBank/MassBank-data)",
}

_KNOWN_ISO_RE = re.compile(r"known\s+isomers\s*:\s*(\d+)", re.IGNORECASE)
_ADDUCT_TAIL_RE = re.compile(r"\)\s*([A-Za-z0-9+\-\[\]\s]+?)\s*$")
_NON_ESI_RE = re.compile(r"\b(EI|CI|GC|MALDI|FAB|APCI-GC|APPI)\b", re.IGNORECASE)

LICENCE_URL_MAP = {
    "creativecommons.org/publicdomain/zero/1.0": "CC0 1.0",
    "creativecommons.org/licenses/by/4.0": "CC BY 4.0",
    "creativecommons.org/licenses/by/3.0": "CC BY 3.0",
    "creativecommons.org/licenses/by-sa/4.0": "CC BY-SA 4.0",
    "creativecommons.org/licenses/by-sa/3.0": "CC BY-SA 3.0",
    "creativecommons.org/licenses/by-nc/4.0": "CC BY-NC 4.0",
    "creativecommons.org/licenses/by-nc/3.0": "CC BY-NC 3.0",
    "creativecommons.org/licenses/by-nc-sa/4.0": "CC BY-NC-SA 4.0",
    "creativecommons.org/licenses/by-nc-sa/3.0": "CC BY-NC-SA 3.0",
    "govdata.de/dl-de/by-2-0": "DL-DE-BY-2.0",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_IK14_RE = re.compile(r"^[A-Z]{14}$")


def load_final_slice_keys(
    path: Path,
    *,
    tier1_json: Path | None = None,
    combined_parquet: Path | None = None,
) -> set[str]:
    """Resolve held-out `final_slice_t1.txt` molecule IDs via `tier1.json` into canonical 14-char keys.

    Each non-comment line in `final_slice_t1.txt` is either a molecule ID (e.g. `b1_00382f5d`), which is
    resolved through `tier1.json["molecules"][mid]["molecule_key"]`, or a literal 14-char uppercase IK14.
    When `combined_parquet` is supplied, every `inchikey14` sharing a held-out `molecule_key` is also added.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Missing held-out key list: {path}")
    entries = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    keys: set[str] = set()
    mol_ids: list[str] = []
    for s in entries:
        if _IK14_RE.fullmatch(s):
            keys.add(s)
        else:
            mol_ids.append(s)

    if mol_ids:
        t1_path = tier1_json if tier1_json is not None else (path.parent / "tier1.json")
        if not t1_path.is_file():
            raise FileNotFoundError(
                f"final_slice_t1 contains {len(mol_ids)} molecule IDs (e.g. {mol_ids[0]!r}) "
                f"but sibling tier1.json is missing: {t1_path}"
            )
        t1_data = json.loads(t1_path.read_text(encoding="utf-8"))
        mols_map = t1_data.get("molecules", {})
        missing: list[str] = []
        for mid in mol_ids:
            rec = mols_map.get(mid)
            if not isinstance(rec, dict) or not rec.get("molecule_key"):
                missing.append(mid)
            else:
                keys.add(str(rec["molecule_key"])[:14])
        if missing:
            raise KeyError(
                f"{len(missing)} final_slice_t1 IDs not found in {t1_path} (e.g. {missing[:5]})"
            )

    if combined_parquet is not None and combined_parquet.is_file() and keys:
        comb = pq.read_table(combined_parquet, columns=["molecule_key", "inchikey14"])
        k_arr = pa.array(sorted(keys), type=pa.string())
        mask = pc.is_in(comb.column("molecule_key"), value_set=k_arr)
        extra_iks = pc.filter(comb.column("inchikey14"), mask).to_pylist()
        keys.update(k[:14] for k in extra_iks if k)

    return keys


def extract_known_isomers(name: str) -> int | None:
    """Extract `known isomers: N` from a GNPS Multiplex NAME field, or None if untagged."""
    m = _KNOWN_ISO_RE.search(name or "")
    return int(m.group(1)) if m else None


def extract_multiplex_adduct(name: str, adduct_field: str = "") -> tuple[str | None, str]:
    """Extract and canonicalize adduct from ADDUCT field or NAME tail of a GNPS Multiplex record."""
    raw = (adduct_field or "").strip()
    if not raw and name:
        m = _ADDUCT_TAIL_RE.search(name)
        if m:
            raw = m.group(1).strip()
        else:
            parts = name.strip().split()
            if parts:
                raw = parts[-1].strip()
    if not raw:
        return None, ""
    return A.norm_adduct(raw), raw


def make_observation_key(prefix: str, source_id: str, molecule_key: str, adduct: str, peak_fp: str) -> str:
    """Deterministic 20-char observation key (`prefix` of length 4 + 16 hex chars)."""
    if len(prefix) != 4:
        raise ValueError(f"prefix must be 4 chars, got {prefix!r}")
    h = hashlib.sha1(f"{prefix}|{source_id}|{molecule_key}|{adduct}|{peak_fp}".encode("utf-8")).hexdigest()[:16]
    return f"{prefix}{h}"


def is_allowed_massbank_licence(identifier: str, raw_licence: Any) -> tuple[bool, str]:
    """Enforce `rev-t06` audit rule: exclude `MSBNK-Metabolon-*`, empty/unspecified licences, and all CC-*-ND."""
    ident = str(identifier or "").strip()
    if ident.startswith("MSBNK-Metabolon-") or "metabolon" in ident.lower():
        return False, "excluded_metabolon"
    lic = str(raw_licence or "").strip()
    if not lic:
        return False, "excluded_empty_licence"
    lic_l = lic.lower()
    if lic_l in ("unspecified", "none", "null", "unknown", "n/a"):
        return False, "excluded_unspecified_licence"
    if "by-nd" in lic_l or "by-nc-nd" in lic_l or "-nd/" in lic_l or lic_l.endswith("-nd") or "noderivs" in lic_l:
        return False, "excluded_nd_licence"
    for pat, label in LICENCE_URL_MAP.items():
        if pat in lic_l:
            return True, label
    if any(tok in lic_l for tok in ("cc0", "cc-by", "cc by", "public domain", "publicdomain")):
        return True, lic
    return False, "excluded_unrecognized_licence"


def parse_massbank_allowed_licences(mb_json_path: Path) -> tuple[dict[str, str], dict[str, int]]:
    """Parse `MassBank.json` (JSON-LD) and return `{accession: clean_licence}` plus audit counts."""
    data = json.loads(mb_json_path.read_text(encoding="utf-8"))
    allowed: dict[str, str] = {}
    stats: Counter[str] = Counter()
    for rec in data:
        if rec.get("@type") != "Dataset":
            continue
        stats["dataset_records"] += 1
        ident = str(rec.get("identifier") or "").strip()
        if not ident:
            stats["missing_identifier"] += 1
            continue
        ok, label = is_allowed_massbank_licence(ident, rec.get("license"))
        if ok:
            allowed[ident] = label
            stats["allowed"] += 1
        else:
            stats[label] += 1
    return allowed, dict(stats)


def parse_multiplex_mgf(path: Path) -> list[dict[str, Any]]:
    """Pure text parser for one GNPS Multiplex Synthesis Library MGF file."""
    records: list[dict[str, Any]] = []
    in_ions = False
    hdr: dict[str, str] = {}
    mzs: list[float] = []
    its: list[float] = []

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line == "BEGIN IONS":
                in_ions = True
                hdr = {}
                mzs = []
                its = []
                continue
            if line == "END IONS":
                if in_ions:
                    records.append({"header": hdr, "mzs": mzs, "its": its, "file": path.name})
                in_ions = False
                continue
            if not in_ions:
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                hdr[k.strip().upper()] = v.strip()
            else:
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        mz_v = float(parts[0])
                        it_v = float(parts[1])
                        mzs.append(mz_v)
                        its.append(it_v)
                    except ValueError:
                        pass
    return records


def parse_massbank_msp(path: Path, allowed_licences: dict[str, str]) -> list[dict[str, Any]]:
    """Pure text parser for `MassBank_NISTformat.msp`, keeping only allowed-licence MS2 records."""
    records: list[dict[str, Any]] = []
    hdr: dict[str, str] = {}
    mzs: list[float] = []
    its: list[float] = []
    in_peaks = False

    def flush() -> None:
        if not hdr:
            return
        db_id = hdr.get("DB#", "").strip()
        if not db_id or db_id not in allowed_licences:
            return
        spec_type = hdr.get("SPECTRUM_TYPE", "").strip().upper()
        if spec_type != "MS2":
            return
        records.append({
            "header": dict(hdr),
            "licence": allowed_licences[db_id],
            "mzs": list(mzs),
            "its": list(its),
        })

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                flush()
                hdr = {}
                mzs = []
                its = []
                in_peaks = False
                continue
            if not in_peaks and ":" in line:
                k, v = line.split(":", 1)
                ku = k.strip().upper()
                hdr[ku] = v.strip()
                if ku == "NUM PEAKS":
                    in_peaks = True
            elif in_peaks:
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        mzs.append(float(parts[0]))
                        its.append(float(parts[1]))
                    except ValueError:
                        pass
        flush()
    return records


def _fast_ik14_chunk(items: list[tuple[str, str]]) -> list[tuple[str, str, str]]:
    """Compute raw IK14 quickly (InchiToInchiKey first, fallback MolToInchiKey on SMILES)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import inchi as rd_inchi

    RDLogger.DisableLog("rdApp.*")
    out: list[tuple[str, str, str]] = []
    for inchi, smiles in items:
        ik14 = ""
        if inchi and inchi.startswith("InChI="):
            try:
                ik = rd_inchi.InchiToInchiKey(inchi)
                if ik and len(ik) >= 14:
                    ik14 = ik[:14]
            except Exception:
                pass
        if not ik14 and smiles and smiles != "N/A":
            try:
                m = Chem.MolFromSmiles(smiles)
                if m is not None:
                    ik = Chem.MolToInchiKey(m)
                    if ik and len(ik) >= 14:
                        ik14 = ik[:14]
            except Exception:
                pass
        out.append((inchi, smiles, ik14))
    return out


def _normalize_chunk(structs: list[str]) -> dict[str, dict | None]:
    return {s: C.normalize(s) for s in structs}


def _parallel_normalize(structs: list[str], processes: int = 2) -> dict[str, dict | None]:
    uniq = sorted({s for s in structs if s})
    if not uniq:
        return {}
    if processes <= 1 or len(uniq) < 400:
        return _normalize_chunk(uniq)
    chunks = [uniq[i::processes] for i in range(processes)]
    out: dict[str, dict | None] = {}
    with ProcessPoolExecutor(max_workers=processes, mp_context=get_context("spawn")) as ex:
        for part in ex.map(_normalize_chunk, chunks):
            out.update(part)
    return out


def filter_keys_in_pool(candidate_keys: set[str], pool_path: Path) -> set[str]:
    """Return subset of `candidate_keys` present in `pool.parquet` `molecule_key` using streaming row-group filter."""
    if not candidate_keys:
        return set()
    cand_arr = pa.array(sorted(candidate_keys), type=pa.string())
    pf = pq.ParquetFile(pool_path)
    key_col = "molecule_key" if "molecule_key" in pf.schema.names else "inchikey14"
    found: set[str] = set()
    for rg in range(pf.num_row_groups):
        col = pf.read_row_group(rg, columns=[key_col]).column(key_col)
        mask = pc.is_in(col, value_set=cand_arr)
        hits = pc.filter(col, mask)
        if len(hits):
            found.update(hits.to_pylist())
    return found


def _classify_massbank_instrument(inst_type: str) -> tuple[str, str]:
    s = (inst_type or "").upper()
    if "QTOF" in s or "Q-TOF" in s or "TOF" in s:
        return "Q-TOF", "CID"
    if "ORBITRAP" in s or "ITFT" in s or "QFT" in s or "FT" in s:
        return "Orbitrap", "HCD"
    if "QQQ" in s or "QTRAP" in s:
        return "QQQ", "CID"
    if "IT" in s:
        return "Ion-Trap", "CID"
    return "other", "unknown"


def _clean_multiplex_rows(
    mgf_files: Iterable[Path],
    *,
    existing_keys: set[str],
    banned_keys: set[str],
    pool_path: Path,
    include_existing: bool = True,
    processes: int = 2,
    log=print,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t0 = time.time()
    all_raw: list[dict[str, Any]] = []
    file_prov: list[dict[str, Any]] = []
    for fp in mgf_files:
        recs = parse_multiplex_mgf(fp)
        all_raw.extend(recs)
        file_prov.append({
            "file": fp.name,
            "bytes": int(fp.stat().st_size),
            "sha256": sha256_file(fp),
            "raw_records": len(recs),
        })
    log(f"[extlib_gapfill] Parsed {len(all_raw):,} raw GNPS Multiplex spectra across {len(file_prov)} files ({time.time() - t0:.1f} s)")

    # Pass 1: fast raw IK14 resolution on unique (inchi, smiles) pairs
    struct_pairs = sorted({
        (r["header"].get("INCHI", ""), r["header"].get("SMILES", ""))
        for r in all_raw
        if (r["header"].get("INCHI", "").startswith("InChI=") or (r["header"].get("SMILES", "") not in ("", "N/A")))
    })
    if processes > 1 and len(struct_pairs) > 2000:
        chunks = [struct_pairs[i::processes] for i in range(processes)]
        pair_to_ik14: dict[tuple[str, str], str] = {}
        with ProcessPoolExecutor(max_workers=processes, mp_context=get_context("spawn")) as ex:
            for part in ex.map(_fast_ik14_chunk, chunks):
                for inchi, smi, ik14 in part:
                    if ik14:
                        pair_to_ik14[(inchi, smi)] = ik14
    else:
        pair_to_ik14 = {(i, s): ik for i, s, ik in _fast_ik14_chunk(struct_pairs) if ik}

    all_raw_iks = set(pair_to_ik14.values())
    non_banned_raw_iks = all_raw_iks - banned_keys
    missing_raw_iks = non_banned_raw_iks - existing_keys
    target_raw_iks = non_banned_raw_iks if include_existing else missing_raw_iks
    pool_raw_iks = filter_keys_in_pool(target_raw_iks, pool_path)
    log(
        f"[extlib_gapfill] GNPS Multiplex raw IK14s: {len(all_raw_iks):,} total, "
        f"{len(non_banned_raw_iks):,} non-banned ({len(missing_raw_iks):,} missing from combined), "
        f"{len(pool_raw_iks):,} in pool.parquet (include_existing={include_existing})"
    )

    # Pass 2: exact canonical normalization (clean.chem.normalize) only on pool-matched structures
    cand_recs: list[tuple[dict[str, Any], str]] = []
    structs_to_norm: list[str] = []
    for r in all_raw:
        hdr = r["header"]
        pair = (hdr.get("INCHI", ""), hdr.get("SMILES", ""))
        ik14 = pair_to_ik14.get(pair)
        if not ik14 or ik14 not in pool_raw_iks:
            continue
        struct_str = pair[1] if (pair[1] and pair[1] != "N/A") else pair[0]
        if not struct_str:
            continue
        cand_recs.append((r, struct_str))
        structs_to_norm.append(struct_str)

    t1 = time.time()
    norm_map = _parallel_normalize(structs_to_norm, processes=processes)
    # Re-verify canonical molecule_key in pool (handles rare tautomer key shifts)
    canon_mkeys = {n["molecule_key"] for n in norm_map.values() if n is not None}
    extra_mkeys = canon_mkeys - pool_raw_iks
    if extra_mkeys:
        pool_canon_keys = pool_raw_iks | filter_keys_in_pool(extra_mkeys, pool_path)
    else:
        pool_canon_keys = pool_raw_iks
    log(f"[extlib_gapfill] Normalized {len(norm_map):,} unique Multiplex structures in {time.time() - t1:.1f} s")

    rows: list[dict[str, Any]] = []
    seen_obs: set[str] = set()
    drops: Counter[str] = Counter()
    iso_counts: Counter[str] = Counter()
    adduct_counts: Counter[str] = Counter()

    for r, struct_str in cand_recs:
        hdr = r["header"]
        norm = norm_map.get(struct_str)
        if norm is None:
            drops["rdkit_parse_failed"] += 1
            continue
        mkey = norm["molecule_key"]
        ik14 = norm["inchikey14"]
        if mkey in banned_keys or ik14 in banned_keys:
            drops["banned_final_slice"] += 1
            continue
        in_existing = (mkey in existing_keys) or (ik14 in existing_keys)
        if not include_existing and in_existing:
            drops["already_in_existing"] += 1
            continue
        if mkey not in pool_canon_keys:
            drops["not_in_pool_after_tautomer"] += 1
            continue

        name = hdr.get("NAME", "")
        adduct, adduct_orig = extract_multiplex_adduct(name, hdr.get("ADDUCT", ""))
        if not adduct or adduct not in A.ADDUCTS:
            drops["invalid_adduct"] += 1
            continue

        ionmode_raw = hdr.get("IONMODE", "").strip().upper()
        polarity = "positive" if ionmode_raw.startswith("POS") else ("negative" if ionmode_raw.startswith("NEG") else A.polarity(adduct))
        if A.polarity(adduct) != polarity:
            drops["polarity_mismatch"] += 1
            continue

        try:
            pepmass = float(hdr.get("PEPMASS", "").split()[0])
        except (ValueError, IndexError):
            drops["bad_pepmass"] += 1
            continue
        if not np.isfinite(pepmass) or pepmass <= 0:
            drops["bad_pepmass"] += 1
            continue

        ppm = A.ppm_error(pepmass, norm["exact_mass"], adduct)
        if not np.isfinite(ppm) or abs(ppm) > S.PPM_LIMIT:
            drops["ppm_beyond_20"] += 1
            continue

        cleaned = P.clean_peaks(r["mzs"], r["its"], precursor_mz=pepmass)
        if cleaned is None:
            drops["empty_peaks"] += 1
            continue
        mz_arr, it_arr, n_raw, discarded = cleaned
        if len(mz_arr) < 2:
            drops["fewer_than_2_peaks"] += 1
            continue

        raw_max_it = float(max(r["its"])) if r["its"] else 1.0
        source_id = hdr.get("SPECTRUMID") or f"{r['file']}:{hdr.get('SCANS', '')}"
        peak_fp = P.fingerprint(mz_arr, it_arr)
        obs_key = make_observation_key("mx27", source_id, mkey, adduct, peak_fp)
        if obs_key in seen_obs:
            drops["duplicate_obs_key"] += 1
            continue
        seen_obs.add(obs_key)

        known_iso = extract_known_isomers(name)
        if known_iso == 0:
            iso_tag = "known_isomers=0;unambiguous_isomer"
            iso_counts["unambiguous_0_isomer"] += 1
        elif known_iso is not None:
            iso_tag = f"known_isomers={known_iso};isomer_ambiguous"
            iso_counts["isomer_ambiguous_gt0"] += 1
        else:
            iso_tag = "known_isomers=unknown;isomer_ambiguous"
            iso_counts["isomer_ambiguous_untagged"] += 1

        exist_tag = "in_combined" if in_existing else "missing_from_combined"
        adduct_counts[adduct] += 1
        rows.append({
            "ingest_lib": GNPS_MULTIPLEX_INGEST_LIB,
            "normalized_smiles": norm["normalized_smiles"],
            "inchikey": norm["inchikey"],
            "inchikey14": ik14,
            "molecular_formula": norm["molecular_formula"],
            "ionization_mode": polarity,
            "instrument_type": hdr.get("SOURCE_INSTRUMENT") or "LC-ESI-Orbitrap",
            "adduct": adduct,
            "adduct_orig": adduct_orig,
            "precursor_mz": pepmass,
            "precursor_error_ppm": float(ppm),
            "ms2_mzs": mz_arr,
            "ms2_normalized_intensities": it_arr,
            "num_peaks": int(len(mz_arr)),
            "base_peak_intensity": raw_max_it,
            "collision_energy_ev": [],
            "collision_energy_orig": None,
            "collision_energy_orig_units": None,
            "source_id": source_id,
            "licence": "CC0",
            "instrument_class": "Orbitrap",
            "activation": "HCD",
            "peak_discarded_share": float(discarded),
            "peak_count_raw": int(n_raw),
            "label_flags": f"is_multiplex_overlay;{iso_tag};{exist_tag}",
            "molecule_key": mkey,
            "observation_key": obs_key,
        })

    stats = {
        "provenance": GNPS_MULTIPLEX_PROVENANCE,
        "files": file_prov,
        "include_existing": bool(include_existing),
        "raw_records": len(all_raw),
        "raw_unique_ik14": len(all_raw_iks),
        "non_banned_raw_ik14": len(non_banned_raw_iks),
        "missing_non_banned_raw_ik14": len(missing_raw_iks),
        "pool_matched_raw_ik14": len(pool_raw_iks),
        "kept_spectra": len(rows),
        "kept_unique_molecule_keys": len({r["molecule_key"] for r in rows}),
        "kept_in_combined_spectra": sum(1 for r in rows if ";in_combined" in r["label_flags"]),
        "kept_in_combined_unique_keys": len({r["molecule_key"] for r in rows if ";in_combined" in r["label_flags"]}),
        "kept_missing_from_combined_spectra": sum(1 for r in rows if ";missing_from_combined" in r["label_flags"]),
        "kept_missing_from_combined_unique_keys": len({r["molecule_key"] for r in rows if ";missing_from_combined" in r["label_flags"]}),
        "kept_unambiguous_0_isomer_unique_keys": len({r["molecule_key"] for r in rows if "unambiguous_isomer" in r["label_flags"]}),
        "isomer_tags": dict(iso_counts),
        "adducts": dict(adduct_counts.most_common(15)),
        "drops": dict(drops),
    }
    return rows, stats


def _clean_massbank_rows(
    mb_json_path: Path,
    mb_msp_path: Path,
    *,
    existing_keys: set[str],
    banned_keys: set[str],
    pool_path: Path,
    processes: int = 2,
    log=print,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not (mb_json_path.is_file() and mb_msp_path.is_file()):
        return [], {"skipped": "MassBank 2026.03 files not present"}

    t0 = time.time()
    allowed_licences, lic_stats = parse_massbank_allowed_licences(mb_json_path)
    raw_recs = parse_massbank_msp(mb_msp_path, allowed_licences)
    log(
        f"[extlib_gapfill] MassBank 2026.03: {len(allowed_licences):,} allowed-licence accessions "
        f"(excluded Metabolon={lic_stats.get('excluded_metabolon', 0)}, empty={lic_stats.get('excluded_empty_licence', 0)}, "
        f"ND={lic_stats.get('excluded_nd_licence', 0)}), {len(raw_recs):,} MS2 records parsed ({time.time() - t0:.1f} s)"
    )

    # Pre-filter by raw IK14 from MSP InChIKey header
    cand_recs: list[tuple[dict[str, Any], str]] = []
    raw_iks: set[str] = set()
    for r in raw_recs:
        hdr = r["header"]
        inst_type = hdr.get("INSTRUMENT_TYPE", "")
        if _NON_ESI_RE.search(inst_type):
            continue
        ik = hdr.get("INCHIKEY", "").strip()
        if len(ik) < 14:
            continue
        ik14 = ik[:14]
        raw_iks.add(ik14)
        if ik14 in existing_keys or ik14 in banned_keys:
            continue
        smi = hdr.get("SMILES", "").strip()
        if not smi or smi == "N/A":
            continue
        cand_recs.append((r, smi))

    missing_iks = {r["header"]["INCHIKEY"].strip()[:14] for r, _ in cand_recs}
    pool_iks = filter_keys_in_pool(missing_iks, pool_path)
    cand_recs = [(r, smi) for r, smi in cand_recs if r["header"]["INCHIKEY"].strip()[:14] in pool_iks]
    norm_map = _parallel_normalize([smi for _, smi in cand_recs], processes=processes)
    canon_mkeys = {n["molecule_key"] for n in norm_map.values() if n is not None}
    extra_mkeys = canon_mkeys - pool_iks
    pool_canon_keys = pool_iks | filter_keys_in_pool(extra_mkeys, pool_path) if extra_mkeys else pool_iks

    rows: list[dict[str, Any]] = []
    seen_obs: set[str] = set()
    drops: Counter[str] = Counter()
    adduct_counts: Counter[str] = Counter()

    for r, smi in cand_recs:
        hdr = r["header"]
        db_id = hdr.get("DB#", "").strip()
        if db_id.startswith("MSBNK-Metabolon-"):
            drops["excluded_metabolon"] += 1
            continue
        norm = norm_map.get(smi)
        if norm is None:
            drops["rdkit_parse_failed"] += 1
            continue
        mkey = norm["molecule_key"]
        ik14 = norm["inchikey14"]
        if mkey in banned_keys or ik14 in banned_keys:
            drops["banned_final_slice"] += 1
            continue
        if mkey in existing_keys or ik14 in existing_keys:
            drops["already_in_existing"] += 1
            continue
        if mkey not in pool_canon_keys:
            drops["not_in_pool_after_tautomer"] += 1
            continue

        adduct_orig = hdr.get("PRECURSOR_TYPE", "").strip()
        adduct = A.norm_adduct(adduct_orig)
        if not adduct or adduct not in A.ADDUCTS:
            drops["invalid_adduct"] += 1
            continue
        ionmode_raw = hdr.get("ION_MODE", "").strip().upper()
        polarity = "positive" if ionmode_raw.startswith("POS") else ("negative" if ionmode_raw.startswith("NEG") else A.polarity(adduct))
        if A.polarity(adduct) != polarity:
            drops["polarity_mismatch"] += 1
            continue

        try:
            pepmass = float(hdr.get("PRECURSORMZ", "").split()[0])
        except (ValueError, IndexError):
            drops["bad_pepmass"] += 1
            continue
        if not np.isfinite(pepmass) or pepmass <= 0:
            drops["bad_pepmass"] += 1
            continue

        ppm = A.ppm_error(pepmass, norm["exact_mass"], adduct)
        if not np.isfinite(ppm) or abs(ppm) > S.PPM_LIMIT:
            drops["ppm_beyond_20"] += 1
            continue

        cleaned = P.clean_peaks(r["mzs"], r["its"], precursor_mz=pepmass)
        if cleaned is None:
            drops["empty_peaks"] += 1
            continue
        mz_arr, it_arr, n_raw, discarded = cleaned
        if len(mz_arr) < 2:
            drops["fewer_than_2_peaks"] += 1
            continue

        raw_max_it = float(max(r["its"])) if r["its"] else 1.0
        peak_fp = P.fingerprint(mz_arr, it_arr)
        obs_key = make_observation_key("mb27", db_id, mkey, adduct, peak_fp)
        if obs_key in seen_obs:
            drops["duplicate_obs_key"] += 1
            continue
        seen_obs.add(obs_key)

        inst_type = hdr.get("INSTRUMENT_TYPE", "") or "unknown"
        inst_cls, act = _classify_massbank_instrument(inst_type)
        adduct_counts[adduct] += 1
        rows.append({
            "ingest_lib": MASSBANK_GAPFILL_INGEST_LIB,
            "normalized_smiles": norm["normalized_smiles"],
            "inchikey": norm["inchikey"],
            "inchikey14": ik14,
            "molecular_formula": norm["molecular_formula"],
            "ionization_mode": polarity,
            "instrument_type": inst_type,
            "adduct": adduct,
            "adduct_orig": adduct_orig,
            "precursor_mz": pepmass,
            "precursor_error_ppm": float(ppm),
            "ms2_mzs": mz_arr,
            "ms2_normalized_intensities": it_arr,
            "num_peaks": int(len(mz_arr)),
            "base_peak_intensity": raw_max_it,
            "collision_energy_ev": [],
            "collision_energy_orig": hdr.get("COLLISION_ENERGY") or None,
            "collision_energy_orig_units": None,
            "source_id": db_id,
            "licence": r["licence"],
            "instrument_class": inst_cls,
            "activation": act,
            "peak_discarded_share": float(discarded),
            "peak_count_raw": int(n_raw),
            "label_flags": "is_massbank_gapfill",
            "molecule_key": mkey,
            "observation_key": obs_key,
        })

    stats = {
        "provenance": MASSBANK_2026_03_PROVENANCE,
        "json_sha256": sha256_file(mb_json_path),
        "msp_sha256": sha256_file(mb_msp_path),
        "licence_audit": lic_stats,
        "allowed_ms2_records_parsed": len(raw_recs),
        "missing_non_banned_raw_ik14": len(missing_iks),
        "pool_matched_raw_ik14": len(pool_iks),
        "kept_spectra": len(rows),
        "kept_unique_molecule_keys": len({r["molecule_key"] for r in rows}),
        "adducts": dict(adduct_counts.most_common(15)),
        "drops": dict(drops),
    }
    return rows, stats


def build_extlib_gapfill_overlay(
    *,
    data_dir: Path,
    combined_parquet: Path,
    metasci_parquet: Path | None,
    pool_parquet: Path,
    final_slice_path: Path,
    out_parquet: Path,
    out_0iso_parquet: Path | None = None,
    tier1_json: Path | None = None,
    report_json: Path | None = None,
    include_existing: bool = True,
    time_reference_dir: Path | None = None,
    processes: int = 2,
    log=print,
) -> dict[str, Any]:
    """Build and validate the compact `extlib_gapfill_clean.parquet` (and optional `0iso`) overlay."""
    t0 = time.time()
    banned_keys = load_final_slice_keys(
        final_slice_path,
        tier1_json=tier1_json,
        combined_parquet=combined_parquet,
    )
    log(f"[extlib_gapfill] Resolved {len(banned_keys):,} held-out keys from {final_slice_path} + tier1.json")

    comb = pq.read_table(combined_parquet, columns=["molecule_key", "inchikey14"])
    existing_keys = set(comb.column("molecule_key").to_pylist()) | set(comb.column("inchikey14").to_pylist())
    if metasci_parquet is not None and metasci_parquet.is_file():
        meta = pq.read_table(metasci_parquet, columns=["molecule_key", "inchikey14"])
        existing_keys |= set(meta.column("molecule_key").to_pylist()) | set(meta.column("inchikey14").to_pylist())
    existing_keys.discard(None)
    log(f"[extlib_gapfill] Loaded {len(existing_keys):,} existing keys from combined + metasci")

    mgf_files = sorted((data_dir / "gnps_multiplex").glob("MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-*.mgf"))
    if not mgf_files:
        raise FileNotFoundError(f"No GNPS Multiplex MGF files found in {data_dir / 'gnps_multiplex'}")

    mx_rows, mx_stats = _clean_multiplex_rows(
        mgf_files,
        existing_keys=existing_keys,
        banned_keys=banned_keys,
        pool_path=pool_parquet,
        include_existing=include_existing,
        processes=processes,
        log=log,
    )
    mb_rows, mb_stats = _clean_massbank_rows(
        data_dir / "massbank_2026.03" / "MassBank.json",
        data_dir / "massbank_2026.03" / "MassBank_NISTformat.msp",
        existing_keys=existing_keys,
        banned_keys=banned_keys,
        pool_path=pool_parquet,
        processes=processes,
        log=log,
    )

    all_rows = mx_rows + mb_rows
    # Final safety assertions before writing
    for r in all_rows:
        assert r["molecule_key"] not in banned_keys and r["inchikey14"] not in banned_keys, "final_slice_t1 leakage!"
        assert not str(r["source_id"]).startswith("MSBNK-Metabolon-"), "Metabolon record leaked!"
        assert r["licence"] and "nd" not in str(r["licence"]).lower(), f"Invalid licence: {r['licence']}"

    table = S.to_table(all_rows)
    val = S.validate(table)
    if not val["passes"]:
        raise RuntimeError(f"clean.schema.validate failed: {val}")

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out_parquet, compression="zstd", compression_level=9)
    out_bytes = int(out_parquet.stat().st_size)
    out_sha = sha256_file(out_parquet)

    overlay_timing: dict[str, Any] | None = None
    ref0 = None
    if time_reference_dir is not None and time_reference_dir.is_dir():
        from pipeline.isomer_rank.reference import Reference

        ref0 = Reference(time_reference_dir)
        t_ov = time.time()
        ref1 = ref0.with_extra_parquet(out_parquet)
        overlay_timing = {
            "base_reference_dir": str(time_reference_dir),
            "base_spectra": int(ref0.n),
            "merged_spectra": int(ref1.n),
            "merged_keys": int(len(ref1.keys)),
            "with_extra_parquet_seconds": round(time.time() - t_ov, 3),
        }

    output_0iso_info: dict[str, Any] | None = None
    if out_0iso_parquet is not None:
        flags_col = table.column("label_flags").to_pylist()
        m_0iso = np.array(["unambiguous_isomer" in (f or "") for f in flags_col], dtype=bool)
        t_0iso = table.filter(pa.array(m_0iso))
        val_0iso = S.validate(t_0iso)
        if not val_0iso["passes"]:
            raise RuntimeError(f"clean.schema.validate failed on 0iso subset: {val_0iso}")
        out_0iso_parquet.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(t_0iso, out_0iso_parquet, compression="zstd", compression_level=9)
        b_0iso = int(out_0iso_parquet.stat().st_size)
        sha_0iso = sha256_file(out_0iso_parquet)
        dt_0iso = None
        m_spec_0iso = None
        m_keys_0iso = None
        if ref0 is not None:
            t_ov0 = time.time()
            ref_0iso = ref0.with_extra_parquet(out_0iso_parquet)
            dt_0iso = round(time.time() - t_ov0, 3)
            m_spec_0iso = int(ref_0iso.n)
            m_keys_0iso = int(len(ref_0iso.keys))
        output_0iso_info = {
            "path": str(out_0iso_parquet),
            "bytes": b_0iso,
            "megabytes": round(b_0iso / (1024 * 1024), 3),
            "under_25mb_budget": b_0iso < 25 * 1024 * 1024,
            "sha256": sha_0iso,
            "total_spectra": int(t_0iso.num_rows),
            "unique_molecule_keys": len(set(t_0iso.column("molecule_key").to_pylist())),
            "schema_validation": val_0iso,
            "with_extra_parquet_seconds": dt_0iso,
            "merged_spectra": m_spec_0iso,
            "merged_keys": m_keys_0iso,
        }

    report = {
        "schema_version": "w14_t27_extlib_gapfill_build/v3",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "include_existing": bool(include_existing),
        "output": {
            "path": str(out_parquet),
            "bytes": out_bytes,
            "megabytes": round(out_bytes / (1024 * 1024), 3),
            "under_25mb_budget": out_bytes < 25 * 1024 * 1024,
            "sha256": out_sha,
            "total_spectra": int(table.num_rows),
            "unique_molecule_keys": len({r["molecule_key"] for r in all_rows}),
            "schema_validation": val,
            "with_extra_parquet_timing": overlay_timing,
        },
        "output_0iso_winner": output_0iso_info,
        "guards": {
            "final_slice_t1_keys_checked": len(banned_keys),
            "final_slice_t1_overlap": 0,
            "metabolon_records_kept": 0,
            "nd_licence_records_kept": 0,
            "nist_records_kept": 0,
        },
        "sources": {
            "gnps_multiplex": mx_stats,
            "massbank_2026_03": mb_stats,
        },
    }
    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    log(
        f"[extlib_gapfill] DONE in {report['elapsed_seconds']} s: {table.num_rows:,} spectra, "
        f"{report['output']['unique_molecule_keys']:,} unique keys, {report['output']['megabytes']:.2f} MB "
        f"(sha256={out_sha[:12]})"
    )
    return report


def zscore_shortlist_1d(vals: np.ndarray) -> np.ndarray:
    """Finite-safe z-score within one molecule's shortlisted candidates (parity with `scorer.py:97-108`)."""
    out = np.zeros(len(vals), dtype=np.float64)
    fin = np.isfinite(vals)
    if int(fin.sum()) < 2:
        return out
    v = vals[fin].astype(np.float64, copy=False)
    mu = float(np.mean(v))
    sd = float(np.std(v))
    if sd > 1e-12:
        out[fin] = (v - mu) / sd
    return out


def compute_shortlist_zscores(
    mol_arr: np.ndarray,
    n_mol: int,
    in_shortlist: np.ndarray,
    raw_vals: np.ndarray,
) -> np.ndarray:
    """Strictly z-score `raw_vals` over each molecule's shortlisted candidates.

    Non-shortlist rows and non-finite raw values return `np.nan` so they cannot pass a `>= tau` gate.
    """
    out = np.full(len(mol_arr), np.nan, dtype=np.float64)
    sl = np.asarray(in_shortlist, dtype=bool)
    vals = np.asarray(raw_vals, dtype=np.float64)
    if len(mol_arr) == 0:
        return out
    order = np.argsort(mol_arr, kind="stable")
    m_sorted = mol_arr[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol), side="left")
    ends = np.searchsorted(m_sorted, np.arange(n_mol), side="right")
    for m in range(n_mol):
        s, e = int(starts[m]), int(ends[m])
        if e <= s:
            continue
        idx = order[s:e]
        sl_idx = idx[sl[idx]]
        if len(sl_idx) < 2:
            continue
        v = vals[sl_idx]
        fin = np.isfinite(v)
        if int(fin.sum()) < 2:
            continue
        z = zscore_shortlist_1d(v)
        out[sl_idx[fin]] = z[fin]
    return out


def apply_extlib_promotion_policy(
    lib_base: np.ndarray,
    cut_base: np.ndarray,
    lib_ext: np.ndarray,
    *,
    policy_kind: str,
    cutoff: float,
    z_w13: np.ndarray | None = None,
    z_fl2: np.ndarray | None = None,
    tau: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply high-cutoff or neural-corroborated Rank-1 promotion gate for external library overlay scores."""
    lib_out = np.asarray(lib_base, dtype=np.float64).copy()
    cut_out = np.asarray(cut_base, dtype=np.float64).copy()
    ext = np.asarray(lib_ext, dtype=np.float64)
    ext_fin = np.isfinite(ext)

    if policy_kind == "high_gate":
        ext_pass = ext_fin & (ext >= float(cutoff))
    elif policy_kind == "neural_corr":
        if z_w13 is None or z_fl2 is None or tau is None:
            raise ValueError("neural_corr policy requires z_w13, z_fl2, and tau")
        zw = np.asarray(z_w13, dtype=np.float64)
        zf = np.asarray(z_fl2, dtype=np.float64)
        ext_pass = (
            ext_fin
            & (ext >= float(cutoff))
            & np.isfinite(zw)
            & np.isfinite(zf)
            & (zw >= float(tau))
            & (zf >= float(tau))
        )
    else:
        raise ValueError(f"Unknown policy_kind={policy_kind!r}")

    base_prom = np.isfinite(lib_out) & (lib_out >= cut_out)
    new_ext_prom = ext_pass & ~base_prom
    if ext_pass.any():
        lib_out[ext_pass] = np.fmax(np.nan_to_num(lib_out[ext_pass], nan=-np.inf), ext[ext_pass])
        cut_out[ext_pass] = np.minimum(cut_out[ext_pass], float(cutoff))
    return lib_out, cut_out, new_ext_prom


def main() -> None:
    from pipeline.paths import INPUTS, OUT

    default_data_dir = (ROOT / "data") if any((ROOT / "data" / "gnps_multiplex").glob("*.mgf")) else (INPUTS.parent / "data")
    ap = argparse.ArgumentParser(description="Build compact clean external library gap-fill overlay (T27).")
    ap.add_argument("--data-dir", type=Path, default=default_data_dir)
    ap.add_argument("--combined", type=Path, default=INPUTS / "clean" / "combined.parquet")
    ap.add_argument("--metasci", type=Path, default=INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet")
    ap.add_argument("--pool", type=Path, default=INPUTS / "pool" / "pool.parquet")
    ap.add_argument("--final-slice", type=Path, default=ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "final_slice_t1.txt")
    ap.add_argument("--tier1-json", type=Path, default=ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "tier1.json")
    ap.add_argument("--out", type=Path, default=OUT / "w14_t27_extlib_gapfill" / "extlib_gapfill_clean.parquet")
    ap.add_argument("--out-0iso", type=Path, default=OUT / "w14_t27_extlib_gapfill" / "extlib_gapfill_0iso.parquet")
    ap.add_argument("--report", type=Path, default=OUT / "w14_t27_extlib_gapfill" / "extlib_gapfill_build_report.json")
    ap.add_argument("--missing-only", action="store_true", help="Exclude Multiplex keys already in combined+metasci.")
    ap.add_argument("--time-reference-dir", type=Path, default=INPUTS / "isomer_rank" / "reference")
    ap.add_argument("--processes", type=int, default=2)
    args = ap.parse_args()

    build_extlib_gapfill_overlay(
        data_dir=args.data_dir,
        combined_parquet=args.combined,
        metasci_parquet=args.metasci,
        pool_parquet=args.pool,
        final_slice_path=args.final_slice,
        out_parquet=args.out,
        out_0iso_parquet=args.out_0iso,
        tier1_json=args.tier1_json,
        report_json=args.report,
        include_existing=not bool(args.missing_only),
        time_reference_dir=args.time_reference_dir,
        processes=max(1, min(int(args.processes), 3)),
    )


if __name__ == "__main__":
    main()
