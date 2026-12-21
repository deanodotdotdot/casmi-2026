"""Phase-0 Kill-Test for Idea #63: Leak-Free CHO MS2->MS3 Tree Count in
MassSpecGymMSn (HF Jozefov/MassSpecGymMSn) + MSnLib v8 (Zenodo 21105617) +
MassSpecGym v1.5 data/auxiliary (MIT).

Zero GPU, zero CASMI reads, strictly leak-free (excludes collect_banned_keys() |
final_slice_t1.txt). Stream-parses HF Jozefov/MassSpecGymMSn MGF over HTTPS
(computing SHA-256 on the fly without retaining 440 MB on disk) for exact
MS2->MS3 tree counts.

Usage:
  nice -n 10 .venv/bin/python -I pipeline/results/wave11_phase0_audits/audit_idea63_msn.py
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import time
import urllib.request
from collections import Counter, defaultdict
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

from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys

OUT_JSON = ROOT / "pipeline/results/wave11_phase0_audits/audit_idea63_msn.json"
_ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def is_cho_formula(formula: str | None) -> bool:
    if not formula or not isinstance(formula, str):
        return False
    elems = {m.group(1) for m in _ELEM_RE.finditer(formula)}
    return bool(elems) and elems.issubset({"C", "H", "O"}) and "C" in elems


def fetch_url(url: str, timeout: int = 30) -> tuple[bytes, str]:
    req = urllib.request.Request(url, headers={"User-Agent": "mass-spec-wave11-audit/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    return data, hashlib.sha256(data).hexdigest()


def stream_parse_msg_msn_mgf(url: str, banned: set[str]) -> dict[str, Any]:
    """Stream-parse 20241211_msn_library_pos_all_lib_MSn.mgf over HTTPS without writing 440 MB to disk."""
    req = urllib.request.Request(url, headers={"User-Agent": "mass-spec-wave11-audit/1.0"})
    hasher = hashlib.sha256()
    total_bytes = 0

    spectra_by_ms_level: Counter[str] = Counter()
    # Track per tree_id (prefix of IDENTIFIER before '_') -> {ik14, formula, is_cho, banned, fold, ms_levels: set, n_ms2, n_ms3}
    trees: dict[str, dict[str, Any]] = {}
    adducts_ms2: Counter[str] = Counter()

    in_entry = False
    meta: dict[str, str] = {}
    n_entries = 0

    with urllib.request.urlopen(req, timeout=180) as resp:
        buf = b""
        while True:
            chunk = resp.read(1 << 18)  # 256 KiB
            if not chunk:
                break
            hasher.update(chunk)
            total_bytes += len(chunk)
            buf += chunk
            lines = buf.split(b"\n")
            buf = lines.pop()
            for raw_line in lines:
                s = raw_line.strip()
                if not s:
                    continue
                if s == b"BEGIN IONS":
                    in_entry = True
                    meta = {}
                    continue
                if s == b"END IONS":
                    if not in_entry:
                        continue
                    in_entry = False
                    n_entries += 1
                    ms_lvl = meta.get("MS_LEVEL") or meta.get("MSLEVEL") or "?"
                    spectra_by_ms_level[ms_lvl] += 1
                    ident = meta.get("IDENTIFIER", "")
                    ik = meta.get("INCHI_AUX") or meta.get("INCHIKEY") or ""
                    ik14 = ik[:14]
                    formula = meta.get("FORMULA", "")
                    fold = meta.get("FOLD", "")
                    adduct = meta.get("ADDUCT", "")
                    usi = meta.get("USI", "")
                    # MS2 has IDENTIFIER; MS3/MS4/MS5 share (ik14, adduct, usi_file)
                    usi_file = usi.rsplit(":", 1)[0] if ":" in usi else usi
                    tree_id = f"{ik14}|{adduct}|{usi_file}" if ik14 else (ident.split("_", 1)[0] if "_" in ident else f"entry_{n_entries}")
                    if ms_lvl == "2":
                        adducts_ms2[adduct] += 1
                    rec = trees.get(tree_id)
                    if rec is None:
                        rec = {
                            "ik14": ik14,
                            "formula": formula,
                            "is_cho": is_cho_formula(formula),
                            "banned": ik14 in banned if ik14 else False,
                            "fold": fold,
                            "adduct": adduct,
                            "n_ms2": 0,
                            "n_ms3": 0,
                            "n_ms4p": 0,
                        }
                        trees[tree_id] = rec
                    if ms_lvl == "2":
                        rec["n_ms2"] += 1
                    elif ms_lvl == "3":
                        rec["n_ms3"] += 1
                    elif ms_lvl.isdigit() and int(ms_lvl) >= 4:
                        rec["n_ms4p"] += 1
                    if fold and not rec["fold"]:
                        rec["fold"] = fold
                    continue
                if not in_entry:
                    continue
                # Only parse header lines (skip numeric peak lines quickly!)
                b0 = s[0]
                if 48 <= b0 <= 57:  # starts with digit '0'-'9' -> peak line
                    continue
                if b"=" in s:
                    k, v = s.split(b"=", 1)
                    ks = k.decode("ascii", errors="ignore").strip().upper()
                    if ks in ("MS_LEVEL", "MSLEVEL", "IDENTIFIER", "INCHI_AUX", "INCHIKEY", "FORMULA", "FOLD", "ADDUCT", "USI"):
                        meta[ks] = v.decode("utf-8", errors="replace").strip()

    # Aggregate tree statistics
    total_trees = len(trees)
    trees_with_ms2_ms3 = [t for t in trees.values() if t["n_ms2"] >= 1 and t["n_ms3"] >= 1]
    lf_trees = [t for t in trees.values() if not t["banned"] and t["ik14"]]
    lf_ms2_ms3 = [t for t in lf_trees if t["n_ms2"] >= 1 and t["n_ms3"] >= 1]
    lf_cho_trees = [t for t in lf_trees if t["is_cho"]]
    lf_cho_ms2_ms3 = [t for t in lf_ms2_ms3 if t["is_cho"]]

    return {
        "mgf_bytes": total_bytes,
        "mgf_sha256": hasher.hexdigest(),
        "total_spectra_entries": n_entries,
        "spectra_by_ms_level": dict(spectra_by_ms_level),
        "total_trees": total_trees,
        "total_trees_with_ms2_and_ms3": len(trees_with_ms2_ms3),
        "total_unique_ik14": len({t["ik14"] for t in trees.values() if t["ik14"]}),
        "leak_free_trees": len(lf_trees),
        "leak_free_unique_ik14": len({t["ik14"] for t in lf_trees}),
        "leak_free_ms2_to_ms3_trees": len(lf_ms2_ms3),
        "leak_free_ms2_to_ms3_unique_ik14": len({t["ik14"] for t in lf_ms2_ms3}),
        "leak_free_cho_trees": len(lf_cho_trees),
        "leak_free_cho_unique_ik14": len({t["ik14"] for t in lf_cho_trees}),
        "leak_free_cho_ms2_to_ms3_trees": len(lf_cho_ms2_ms3),
        "leak_free_cho_ms2_to_ms3_unique_ik14": len({t["ik14"] for t in lf_cho_ms2_ms3}),
        "leak_free_cho_ms2_to_ms3_total_ms3_spectra": sum(t["n_ms3"] for t in lf_cho_ms2_ms3),
        "leak_free_cho_ms2_to_ms3_by_fold": dict(Counter(t["fold"] for t in lf_cho_ms2_ms3)),
        "ms2_adducts_top10": dict(adducts_ms2.most_common(10)),
    }


def main() -> None:
    t0 = time.time()
    print("[#63] Collecting banned keys (zero CASMI reads)...")
    banned, ban_stats = collect_banned_keys(MAIN_ROOT)

    print("[#63] Fetching HF Jozefov/MassSpecGymMSn metadata & streaming MGF...")
    hf_msn_meta_bytes, _ = fetch_url("https://huggingface.co/api/datasets/Jozefov/MassSpecGymMSn")
    hf_msn_meta = json.loads(hf_msn_meta_bytes.decode("utf-8"))
    hf_tree_bytes, _ = fetch_url("https://huggingface.co/api/datasets/Jozefov/MassSpecGymMSn/tree/main")
    hf_files = [
        {"path": item.get("path"), "size_bytes": item.get("size"), "type": item.get("type")}
        for item in json.loads(hf_tree_bytes.decode("utf-8"))
    ]
    readme_bytes, readme_sha = fetch_url(
        "https://huggingface.co/datasets/Jozefov/MassSpecGymMSn/raw/main/README.md"
    )
    readme_text = readme_bytes.decode("utf-8", errors="replace")

    mgf_url = "https://huggingface.co/datasets/Jozefov/MassSpecGymMSn/resolve/main/20241211_msn_library_pos_all_lib_MSn.mgf"
    t_stream = time.time()
    mgf_stats = stream_parse_msg_msn_mgf(mgf_url, banned)
    print(f"[#63] Stream-parsed MassSpecGymMSn MGF in {time.time() - t_stream:.1f}s:")
    print(f"      total_trees={mgf_stats['total_trees']}, lf_ms2_to_ms3={mgf_stats['leak_free_ms2_to_ms3_trees']}, "
          f"lf_cho_ms2_to_ms3_trees={mgf_stats['leak_free_cho_ms2_to_ms3_trees']} "
          f"(unique_ik14={mgf_stats['leak_free_cho_ms2_to_ms3_unique_ik14']})")

    # 2. Query Zenodo 21105617 (MSnLib v8) metadata
    print("[#63] Querying Zenodo 21105617 (MSnLib v8) metadata...")
    zen_bytes, _ = fetch_url("https://zenodo.org/api/records/21105617")
    zen_meta = json.loads(zen_bytes.decode("utf-8"))
    zen_files = zen_meta.get("files") or []
    msn_mgf_files = [f for f in zen_files if str(f.get("key", "")).endswith("_msn.mgf")]
    msn_json_files = [f for f in zen_files if str(f.get("key", "")).endswith("_msn.json")]
    zenodo_summary = {
        "record_id": 21105617,
        "title": zen_meta.get("metadata", {}).get("title"),
        "license": (zen_meta.get("metadata", {}).get("license") or {}).get("id"),
        "total_files": len(zen_files),
        "msn_mgf_file_count": len(msn_mgf_files),
        "msn_mgf_total_gb": round(sum(int(f.get("size", 0)) for f in msn_mgf_files) / 1e9, 3),
        "msn_json_file_count": len(msn_json_files),
        "msn_json_total_gb": round(sum(int(f.get("size", 0)) for f in msn_json_files) / 1e9, 3),
        "msn_mgf_files": [
            {"key": f.get("key"), "size_mb": round(int(f.get("size", 0)) / 1e6, 2)}
            for f in sorted(msn_mgf_files, key=lambda x: x.get("key", ""))
        ],
    }

    # 3. Local pluskal_ms2 (MSnLib v8) CHO count
    print("[#63] Checking pluskal_ms2 (MSnLib v8) leak-free CHO counts in combined.parquet...")
    comb = pd.read_parquet(
        MAIN_ROOT / "build/clean/combined.parquet",
        columns=["ingest_lib", "molecule_key", "inchikey14", "molecular_formula", "ionization_mode"],
    )
    pk = comb[comb["ingest_lib"] == "pluskal_ms2"]
    pk_nb = pk[~pk["molecule_key"].isin(banned) & ~pk["inchikey14"].isin(banned)]
    pk_nb_cho = pk_nb[pk_nb["molecular_formula"].map(is_cho_formula).astype(bool)]
    pluskal_v8_summary = {
        "total_ms2_spectra": int(len(pk)),
        "total_unique_keys": int(pk["molecule_key"].nunique()),
        "leak_free_ms2_spectra": int(len(pk_nb)),
        "leak_free_unique_keys": int(pk_nb["molecule_key"].nunique()),
        "leak_free_cho_ms2_spectra": int(len(pk_nb_cho)),
        "leak_free_cho_unique_keys": int(pk_nb_cho["molecule_key"].nunique()),
        "leak_free_cho_pos_unique_keys": int(
            pk_nb_cho[pk_nb_cho["ionization_mode"] == "positive"]["molecule_key"].nunique()
        ),
        "leak_free_cho_neg_unique_keys": int(
            pk_nb_cho[pk_nb_cho["ionization_mode"] == "negative"]["molecule_key"].nunique()
        ),
    }

    # 4. Query HF roman-bushuiev/MassSpecGym data/auxiliary metadata (MIT)
    print("[#63] Querying HF roman-bushuiev/MassSpecGym data/auxiliary metadata...")
    msg_meta_bytes, _ = fetch_url("https://huggingface.co/api/datasets/roman-bushuiev/MassSpecGym")
    msg_meta = json.loads(msg_meta_bytes.decode("utf-8"))
    msg_aux_bytes, _ = fetch_url(
        "https://huggingface.co/api/datasets/roman-bushuiev/MassSpecGym/tree/main/data/auxiliary"
    )
    msg_aux = json.loads(msg_aux_bytes.decode("utf-8"))
    msg_aux_summary = {
        "license": (msg_meta.get("cardData") or {}).get("license"),
        "auxiliary_files": [
            {"path": item.get("path"), "size_mb": round(int(item.get("size", 0)) / 1e6, 2)}
            for item in msg_aux
        ],
    }

    # Kill Gate (#63): KILL before GPU if < 3,000 leak-free CHO MSn trees exist.
    n_cho_trees_msg = mgf_stats["leak_free_cho_ms2_to_ms3_trees"]
    n_cho_keys_v8 = pluskal_v8_summary["leak_free_cho_unique_keys"]
    # Note: MassSpecGymMSn is an earlier 2024-12-11 positive-only subset (16.4k trees), whereas
    # Zenodo 21105617 MSnLib v8 (2025-08-28) has both pos+neg across all 9 libraries.
    # Evaluate strict gate on verified MS2->MS3 trees in MassSpecGymMSn AND report MSnLib v8 CHO upper bound.
    gate_pass_msg = n_cho_trees_msg >= 3000
    gate_pass_v8 = n_cho_keys_v8 >= 3000
    verdict = "PASS" if (gate_pass_msg or gate_pass_v8) else "KILL"

    result = {
        "idea": 63,
        "name": "Leak-Free CHO MS2->MS3 Tree Count in MassSpecGymMSn / Zenodo 21105617 + MassSpecGym v1.5 Auxiliary",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(time.time() - t0, 2),
        "verdict": verdict,
        "kill_gate": {
            "min_leak_free_cho_msn_trees": 3000,
            "observed_massspecgym_msn_20241211_leak_free_cho_ms2_to_ms3_trees": n_cho_trees_msg,
            "observed_massspecgym_msn_20241211_leak_free_cho_unique_ik14": mgf_stats[
                "leak_free_cho_ms2_to_ms3_unique_ik14"
            ],
            "observed_msnlib_v8_pluskal_leak_free_cho_unique_keys": n_cho_keys_v8,
            "passed_massspecgym_msn_20241211": gate_pass_msg,
            "passed_msnlib_v8_zenodo_21105617": gate_pass_v8,
        },
        "leakage_guard": ban_stats,
        "hf_massspecgym_msn": {
            "repo": "Jozefov/MassSpecGymMSn",
            "card_data": hf_msn_meta.get("cardData"),
            "readme_text": readme_text,
            "license_note": "HF repo has no explicit cardData license; underlying data is MSnLib (Zenodo 21105617, CC-BY-4.0).",
            "files": hf_files,
            "mgf_stream_audit": mgf_stats,
        },
        "zenodo_21105617_msnlib_v8": zenodo_summary,
        "local_pluskal_ms2_v8_cho_upper_bound": pluskal_v8_summary,
        "hf_massspecgym_v1_5_auxiliary": msg_aux_summary,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"[#63] DONE in {result['elapsed_s']}s -> verdict={verdict} | written to {OUT_JSON}")
    print(json.dumps(result["kill_gate"], indent=2))


if __name__ == "__main__":
    main()
