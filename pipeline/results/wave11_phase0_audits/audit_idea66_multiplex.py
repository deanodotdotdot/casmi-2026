"""Phase-0 Kill-Test for Idea #66: MULTIPLEX-SYNTHESIS-LIBRARY Partition 1
0-Isomer Yield + VF-NPL Multi-Adduct Audit.

Zero GPU, zero CASMI reads, strictly leak-free (excludes collect_banned_keys() |
final_slice_t1.txt). Reads local data/gnps_multiplex/MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-1.mgf
(untouched raw file via text parser) and verifies provenance + VF-NPL counts in combined.parquet.

Usage:
  nice -n 10 .venv/bin/python -I pipeline/results/wave11_phase0_audits/audit_idea66_multiplex.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
MAIN_ROOT = Path("/home/dean/mass-spec")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(threads=1)

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.inchi import InchiToInchiKey, MolToInchiKey

RDLogger.DisableLog("rdApp.*")

from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys

OUT_JSON = ROOT / "pipeline/results/wave11_phase0_audits/audit_idea66_multiplex.json"
PART1_PATH = MAIN_ROOT / "data/gnps_multiplex/MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-1.mgf"

_KNOWN_ISO_RE = re.compile(r"known\s+isomers\s*:\s*(\d+)", re.IGNORECASE)
_ISOBARIC_RE = re.compile(r"isobaric\s+peaks\s*:\s*(\d+)", re.IGNORECASE)
_ADDUCT_TAIL_RE = re.compile(r"\)\s*([A-Za-z0-9+\-\[\]\s]+?)\s*$")
_ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def is_cho_formula(formula: str | None) -> bool:
    if not formula or not isinstance(formula, str):
        return False
    elems = {m.group(1) for m in _ELEM_RE.finditer(formula)}
    return bool(elems) and elems.issubset({"C", "H", "O"}) and "C" in elems


def normalize_adduct(raw: str) -> str:
    s = raw.strip().replace(" ", "")
    if not s:
        return "UNKNOWN"
    s_up = s.upper()
    mapping = {
        "M+H": "[M+H]+",
        "[M+H]+": "[M+H]+",
        "M+H-H2O": "[M-H2O+H]+",
        "M-H2O+H": "[M-H2O+H]+",
        "[M-H2O+H]+": "[M-H2O+H]+",
        "[M+H-H2O]+": "[M-H2O+H]+",
        "M+H-2H2O": "[M-2H2O+H]+",
        "M-2H2O+H": "[M-2H2O+H]+",
        "[M-2H2O+H]+": "[M-2H2O+H]+",
        "M+NA": "[M+Na]+",
        "[M+NA]+": "[M+Na]+",
        "M+K": "[M+K]+",
        "[M+K]+": "[M+K]+",
        "M+NH4": "[M+NH4]+",
        "M+NH3+H": "[M+NH4]+",
        "[M+NH4]+": "[M+NH4]+",
        "M-H": "[M-H]-",
        "[M-H]-": "[M-H]-",
        "M+CL": "[M+Cl]-",
        "[M+CL]-": "[M+Cl]-",
        "M+FA-H": "[M+CH2O2-H]-",
        "M+CH2O2-H": "[M+CH2O2-H]-",
        "[M+CH2O2-H]-": "[M+CH2O2-H]-",
    }
    return mapping.get(s_up, s)


def parse_adduct_from_name(name: str, adduct_field: str) -> str:
    if adduct_field:
        return normalize_adduct(adduct_field)
    m = _ADDUCT_TAIL_RE.search(name)
    if m:
        return normalize_adduct(m.group(1))
    # Fallback: last token after space
    parts = name.strip().split()
    if parts:
        return normalize_adduct(parts[-1])
    return "UNKNOWN"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t0 = time.time()
    print("[#66] Collecting banned keys (zero CASMI reads)...")
    banned, ban_stats = collect_banned_keys(MAIN_ROOT)

    assert PART1_PATH.exists(), f"Missing {PART1_PATH}"
    part1_bytes = PART1_PATH.stat().st_size
    part1_sha = sha256_file(PART1_PATH)
    print(f"[#66] Parsing {PART1_PATH.name} ({part1_bytes:,} bytes, sha256={part1_sha[:12]})...")

    # Cache SMILES/INCHI -> (ik14, formula, is_cho) so we don't re-run RDKit on repeated molecules
    ik_cache: dict[str, tuple[str, str, bool]] = {}

    def resolve_struct(inchi: str, smiles: str) -> tuple[str, str, bool]:
        key = inchi if (inchi and inchi != "N/A") else smiles
        if not key or key == "N/A":
            return "", "", False
        hit = ik_cache.get(key)
        if hit is not None:
            return hit
        ik14 = ""
        formula = ""
        if inchi and inchi.startswith("InChI="):
            try:
                ik = InchiToInchiKey(inchi)
                if ik and len(ik) >= 14:
                    ik14 = ik[:14]
            except Exception:
                pass
            # Extract formula from InChI layer 1 (InChI=1S/<formula>/...)
            parts = inchi.split("/")
            if len(parts) >= 2:
                formula = parts[1]
        if (not ik14 or not formula) and smiles and smiles != "N/A":
            m = Chem.MolFromSmiles(smiles)
            if m is not None:
                if not ik14:
                    ik14 = MolToInchiKey(m)[:14]
                if not formula:
                    formula = rdMolDescriptors.CalcMolFormula(m)
        res = (ik14, formula, is_cho_formula(formula))
        ik_cache[key] = res
        return res

    total_entries = 0
    zero_isomer_entries = 0
    zero_isomer_with_peaks = 0
    zero_isomer_clean_non_banned = 0
    zero_isomer_banned = 0
    zero_isomer_missing_struct = 0
    zero_isomer_cho_spectra = 0

    isomer_count_hist: Counter[str] = Counter()
    all_adduct_counts: Counter[str] = Counter()
    zero_iso_adduct_counts: Counter[str] = Counter()
    zero_iso_nb_adduct_counts: Counter[str] = Counter()
    zero_iso_nb_instruments: Counter[str] = Counter()
    zero_iso_nb_ionmodes: Counter[str] = Counter()

    all_unique_ik14: set[str] = set()
    zero_iso_nb_unique_ik14: set[str] = set()
    zero_iso_nb_cho_unique_ik14: set[str] = set()

    in_entry = False
    meta: dict[str, str] = {}
    n_peaks = 0

    with PART1_PATH.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s == "BEGIN IONS":
                in_entry = True
                meta = {}
                n_peaks = 0
                continue
            if s == "END IONS":
                if not in_entry:
                    continue
                in_entry = False
                total_entries += 1
                name = meta.get("NAME", "")
                adduct = parse_adduct_from_name(name, meta.get("ADDUCT", ""))
                all_adduct_counts[adduct] += 1

                m_iso = _KNOWN_ISO_RE.search(name)
                if m_iso:
                    iso_n = int(m_iso.group(1))
                    isomer_count_hist[str(iso_n) if iso_n <= 5 else ">5"] += 1
                else:
                    iso_n = -1
                    isomer_count_hist["untagged"] += 1

                if iso_n == 0:
                    zero_isomer_entries += 1
                    zero_iso_adduct_counts[adduct] += 1
                    if n_peaks >= 3:
                        zero_isomer_with_peaks += 1
                        ik14, formula, is_cho = resolve_struct(
                            meta.get("INCHI", ""), meta.get("SMILES", "")
                        )
                        if not ik14:
                            zero_isomer_missing_struct += 1
                        elif ik14 in banned:
                            zero_isomer_banned += 1
                        else:
                            zero_isomer_clean_non_banned += 1
                            zero_iso_nb_adduct_counts[adduct] += 1
                            zero_iso_nb_instruments[meta.get("SOURCE_INSTRUMENT", "UNKNOWN")] += 1
                            zero_iso_nb_ionmodes[meta.get("IONMODE", "UNKNOWN")] += 1
                            zero_iso_nb_unique_ik14.add(ik14)
                            if is_cho:
                                zero_isomer_cho_spectra += 1
                                zero_iso_nb_cho_unique_ik14.add(ik14)
                continue
            if not in_entry:
                continue
            if "=" in s:
                k, v = s.split("=", 1)
                meta[k.strip().upper()] = v.strip()
            else:
                n_peaks += 1

    # Check overlap of MULTIPLEX 0-isomer non-banned structures with combined.parquet (how many are NOVEL!)
    print("[#66] Checking novelty vs combined.parquet and auditing VF-NPL in combined.parquet...")
    comb = pd.read_parquet(
        MAIN_ROOT / "build/clean/combined.parquet",
        columns=["ingest_lib", "molecule_key", "inchikey14", "molecular_formula", "adduct", "ionization_mode"],
    )
    comb_ik14s = set(comb["inchikey14"].dropna().unique().tolist()) | set(
        comb["molecule_key"].dropna().unique().tolist()
    )
    novel_zero_iso_ik14 = zero_iso_nb_unique_ik14 - comb_ik14s

    # VF-NPL audit in combined.parquet
    vfnpl = comb[comb["ingest_lib"].str.contains("VF-NPL", na=False)]
    vfnpl_nb = vfnpl[~vfnpl["molecule_key"].isin(banned) & ~vfnpl["inchikey14"].isin(banned)]
    vfnpl_nb_cho = vfnpl_nb[vfnpl_nb["molecular_formula"].map(is_cho_formula).astype(bool)]
    vfnpl_summary = {
        "total_spectra_in_combined": int(len(vfnpl)),
        "by_ingest_lib": {str(k): int(v) for k, v in vfnpl["ingest_lib"].value_counts().items()},
        "leak_free_spectra": int(len(vfnpl_nb)),
        "leak_free_unique_keys": int(vfnpl_nb["molecule_key"].nunique()),
        "leak_free_cho_spectra": int(len(vfnpl_nb_cho)),
        "leak_free_cho_unique_keys": int(vfnpl_nb_cho["molecule_key"].nunique()),
        "leak_free_adducts": {str(k): int(v) for k, v in vfnpl_nb["adduct"].value_counts().items()},
    }

    # Count Na / K / NH4 in MULTIPLEX Part 1 clean 0-isomer
    na_count = int(zero_iso_nb_adduct_counts.get("[M+Na]+", 0))
    k_count = int(zero_iso_nb_adduct_counts.get("[M+K]+", 0))
    nh4_count = int(zero_iso_nb_adduct_counts.get("[M+NH4]+", 0))
    na_nh4_count = na_count + nh4_count
    na_k_nh4_count = na_count + k_count + nh4_count
    h2o_count = int(zero_iso_nb_adduct_counts.get("[M-H2O+H]+", 0)) + int(
        zero_iso_nb_adduct_counts.get("[M-2H2O+H]+", 0)
    )

    # Kill Gate (#66): KILL before GPU if Partition 1 yields < 15,000 clean 0-isomer spectra or < 3,000 Na/NH4 spectra.
    pass_total = zero_isomer_clean_non_banned >= 15000
    pass_na_nh4 = na_nh4_count >= 3000
    verdict = "PASS" if (pass_total and pass_na_nh4) else "KILL"

    result = {
        "idea": 66,
        "name": "MULTIPLEX-SYNTHESIS-LIBRARY Partition 1 0-Isomer Yield + VF-NPL Multi-Adduct Audit",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(time.time() - t0, 2),
        "verdict": verdict,
        "kill_gate": {
            "min_clean_0_isomer_spectra": 15000,
            "min_na_nh4_spectra": 3000,
            "observed_clean_0_isomer_spectra": zero_isomer_clean_non_banned,
            "observed_na_nh4_spectra": na_nh4_count,
            "observed_na_k_nh4_spectra": na_k_nh4_count,
            "observed_water_loss_spectra": h2o_count,
            "passed_total_0_isomer": pass_total,
            "passed_na_nh4": pass_na_nh4,
        },
        "provenance": {
            "source_file": str(PART1_PATH),
            "bytes": part1_bytes,
            "sha256": part1_sha,
            "license": "CC0-1.0 (GNPS default for direct deposits; see data/gnps_multiplex/SOURCE.md)",
            "upstream_url": "https://external.gnps2.org/gnpslibrary/MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-1.mgf",
            "note_zenodo_14775114": "Zenodo 14775114 is GNPS-MASSQL-BILE-ACID-ISOMER-MGF.mgf (3.05 MB, CC-BY-4.0), a smaller companion bile-acid isomer library.",
        },
        "leakage_guard": ban_stats,
        "multiplex_part1_counts": {
            "total_entries": total_entries,
            "isomer_count_histogram": dict(isomer_count_hist),
            "zero_isomer_entries_raw": zero_isomer_entries,
            "zero_isomer_entries_ge3_peaks": zero_isomer_with_peaks,
            "zero_isomer_missing_struct": zero_isomer_missing_struct,
            "zero_isomer_banned_excluded": zero_isomer_banned,
            "zero_isomer_clean_non_banned_spectra": zero_isomer_clean_non_banned,
            "zero_isomer_clean_non_banned_unique_ik14": len(zero_iso_nb_unique_ik14),
            "zero_isomer_novel_vs_combined_unique_ik14": len(novel_zero_iso_ik14),
            "zero_isomer_cho_spectra": zero_isomer_cho_spectra,
            "zero_isomer_cho_unique_ik14": len(zero_iso_nb_cho_unique_ik14),
            "all_entries_adducts": dict(all_adduct_counts.most_common(20)),
            "zero_isomer_clean_non_banned_adducts": dict(zero_iso_nb_adduct_counts.most_common(20)),
            "zero_isomer_clean_non_banned_instruments": dict(zero_iso_nb_instruments.most_common(10)),
            "zero_isomer_clean_non_banned_ionmodes": dict(zero_iso_nb_ionmodes.most_common(10)),
        },
        "vfnpl_combined_audit": vfnpl_summary,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"[#66] DONE in {result['elapsed_s']}s -> verdict={verdict} | written to {OUT_JSON}")
    print(json.dumps(result["kill_gate"], indent=2))
    print("Adducts (0-iso non-banned):", json.dumps(result["multiplex_part1_counts"]["zero_isomer_clean_non_banned_adducts"], indent=2))


if __name__ == "__main__":
    main()
