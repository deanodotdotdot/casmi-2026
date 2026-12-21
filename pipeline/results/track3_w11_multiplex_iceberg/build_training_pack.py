"""Build the strictly leak-free Wave 11 Idea #66 training pack for ICEBERG 2.1
alkali / multi-adduct warm-start:
  1. MULTIPLEX-SYNTHESIS-LIBRARY Partitions 1-4 (CC0-1.0), strictly filtered to
     `(known isomers: 0)` and leak-free (~collect_banned_keys() | ~final_slice_t1.txt).
  2. W9-G MetaSci gold Bruker timsTOF Pro 2 standards (CC0-1.0, 406 leak-free).
  3. Decontaminated multi-adduct replay from build/clean/combined.parquet
     (real non-e180 libraries + capped <=2,000 e180 so timsTOF token is NOT
     dominated by synthetic Enamine e180 rows; graveyard guard w9a-g2pack-50k-pilot-03dec).

Writes compact parquet + PROVENANCE.json into worktree build/w11_multiplex_iceberg/.
Zero GPU, zero CASMI reads.

Usage:
  SWARM_MAX_CORES=4 OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I \
    pipeline/results/track3_w11_multiplex_iceberg/build_training_pack.py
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

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.inchi import InchiToInchiKey, MolToInchiKey

RDLogger.DisableLog("rdApp.*")

from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
from pipeline.iceberg import _chem as C

OUT_DIR = ROOT / "build/w11_multiplex_iceberg"
RESULTS_DIR = ROOT / "pipeline/results/track3_w11_multiplex_iceberg"
SEED = 20261204

_KNOWN_ISO_RE = re.compile(r"known\s+isomers\s*:\s*(\d+)", re.IGNORECASE)
_ISOBARIC_RE = re.compile(r"isobaric\s+peaks\s*:\s*(\d+)", re.IGNORECASE)
_ADDUCT_TAIL_RE = re.compile(r"\)\s*([A-Za-z0-9+\-\[\]\s]+?)\s*$")
_ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
PRECURSOR_MZ_TOL_DA = 0.02

MULTIPLEX_ADDUCT_MAP: dict[str, str] = {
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
}

REPLAY_ADDUCT_CAPS: dict[str, int] = {
    "[M+K]+": 50000,          # keep ALL leak-free [M+K]+
    "[M+Na]+": 12000,
    "[M+NH4]+": 8000,
    "[M-H2O+H]+": 6000,
    "[M-2H2O+H]+": 50000,     # keep ALL leak-free [M-2H2O+H]+
    "[M+H]+": 8000,
    "[M-H]-": 6000,
    "[M+CH2O2-H]-": 4000,
    "[M+Cl]-": 4000,
}


def is_cho_formula(formula: str | None) -> bool:
    if not formula or not isinstance(formula, str):
        return False
    elems = {m.group(1) for m in _ELEM_RE.finditer(formula)}
    return bool(elems) and elems.issubset({"C", "H", "O"}) and "C" in elems


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_adduct_from_name(name: str, adduct_field: str) -> str | None:
    raw = adduct_field.strip() if adduct_field else ""
    if not raw:
        m = _ADDUCT_TAIL_RE.search(name)
        if m:
            raw = m.group(1).strip()
        else:
            parts = name.strip().split()
            raw = parts[-1] if parts else ""
    key = raw.replace(" ", "").upper()
    return MULTIPLEX_ADDUCT_MAP.get(key)


def clean_peaks_top_k(
    mzs: list[float], ints: list[float], precursor_mz: float, max_peaks: int = 128
) -> tuple[list[float], list[float]]:
    if not mzs:
        return [], []
    m_arr = np.asarray(mzs, dtype=np.float64)
    i_arr = np.asarray(ints, dtype=np.float64)
    valid = np.isfinite(m_arr) & np.isfinite(i_arr) & (m_arr > 10.0) & (m_arr <= precursor_mz + 2.0) & (i_arr > 0.0)
    m_arr = m_arr[valid]
    i_arr = i_arr[valid]
    if m_arr.size == 0:
        return [], []
    mx = float(i_arr.max())
    if mx <= 0.0:
        return [], []
    i_arr = i_arr / mx
    # Keep peaks >= 0.001 relative intensity and top max_peaks
    keep = i_arr >= 0.001
    m_arr = m_arr[keep]
    i_arr = i_arr[keep]
    if m_arr.size > max_peaks:
        top_idx = np.argpartition(-i_arr, max_peaks)[:max_peaks]
        m_arr = m_arr[top_idx]
        i_arr = i_arr[top_idx]
    ord_idx = np.argsort(m_arr, kind="mergesort")
    return m_arr[ord_idx].astype(np.float32).tolist(), i_arr[ord_idx].astype(np.float32).tolist()


def parse_multiplex_partitions(
    banned: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract strictly 0-isomer, leak-free, ICEBERG-simulable rows from Partitions 1-4."""
    rows: list[dict[str, Any]] = []
    part_stats: dict[str, Any] = {}
    struct_cache: dict[str, tuple[str, str, str, bool]] = {}

    def resolve_struct(inchi: str, smiles: str, adduct: str) -> tuple[str, str, str, bool, float]:
        key = (inchi if (inchi and inchi != "N/A") else smiles) + "|" + adduct
        hit = struct_cache.get(key)
        if hit is not None:
            return hit
        canon = C.simulable_smiles(smiles, adduct=adduct) if (smiles and smiles != "N/A") else None
        if canon is None:
            res = ("", "", "", False, 0.0)
            struct_cache[key] = res
            return res
        ik14 = ""
        formula = ""
        exact_mass = 0.0
        if inchi and inchi.startswith("InChI="):
            try:
                ik = InchiToInchiKey(inchi)
                if ik and len(ik) >= 14:
                    ik14 = ik[:14]
            except Exception:
                pass
            parts = inchi.split("/")
            if len(parts) >= 2:
                formula = parts[1]
        m = Chem.MolFromSmiles(canon)
        if m is not None:
            exact_mass = float(rdMolDescriptors.CalcExactMolWt(m))
            if not ik14:
                ik14 = MolToInchiKey(m)[:14]
            if not formula:
                formula = rdMolDescriptors.CalcMolFormula(m)
        theo_mz = exact_mass + float(C.ion2mass[C.normalize_iceberg_adduct(adduct)]) if exact_mass > 0.0 else 0.0
        res = (canon, ik14, formula, is_cho_formula(formula), theo_mz)
        struct_cache[key] = res
        return res

    for p_idx in (1, 2, 3, 4):
        mgf_path = MAIN_ROOT / f"data/gnps_multiplex/MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-{p_idx}.mgf"
        assert mgf_path.exists(), f"Missing {mgf_path}"
        fbytes = mgf_path.stat().st_size
        fsha = sha256_file(mgf_path)
        print(f"[#66-pack] Parsing Partition {p_idx} ({fbytes:,} bytes, sha256={fsha[:12]})...")

        n_total = 0
        n_zero_iso = 0
        n_zero_iso_and_isobaric = 0
        n_banned = 0
        n_mz_mismatch = 0
        n_unsimulable = 0
        n_kept = 0
        adduct_c: Counter[str] = Counter()
        ik14_set: set[str] = set()
        cho_ik14_set: set[str] = set()

        in_entry = False
        meta: dict[str, str] = {}
        pk_mz: list[float] = []
        pk_it: list[float] = []

        with mgf_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                if s == "BEGIN IONS":
                    in_entry = True
                    meta = {}
                    pk_mz = []
                    pk_it = []
                    continue
                if s == "END IONS":
                    if not in_entry:
                        continue
                    in_entry = False
                    n_total += 1
                    name = meta.get("NAME", "")
                    m_iso = _KNOWN_ISO_RE.search(name)
                    if not m_iso or int(m_iso.group(1)) != 0:
                        continue
                    n_zero_iso += 1
                    # Warning (a): filter strictly to unambiguous spectra with isobaric peaks: 0
                    m_isob = _ISOBARIC_RE.search(name)
                    if not m_isob or int(m_isob.group(1)) != 0:
                        continue
                    n_zero_iso_and_isobaric += 1
                    adduct = parse_adduct_from_name(name, meta.get("ADDUCT", ""))
                    if adduct is None:
                        n_unsimulable += 1
                        continue
                    try:
                        pmz = float(meta.get("PEPMASS", "0").split()[0])
                    except ValueError:
                        n_unsimulable += 1
                        continue
                    if not (50.0 <= pmz <= 1450.0):
                        n_unsimulable += 1
                        continue
                    canon, ik14, formula, is_cho, theo_mz = resolve_struct(
                        meta.get("INCHI", ""), meta.get("SMILES", ""), adduct
                    )
                    if not canon or not ik14 or theo_mz <= 0.0:
                        n_unsimulable += 1
                        continue
                    # Blocker #6: drop rows with |precursor_mz - theoretical_mz| > 0.02 Da
                    if abs(pmz - theo_mz) > PRECURSOR_MZ_TOL_DA:
                        n_mz_mismatch += 1
                        continue
                    if ik14 in banned:
                        n_banned += 1
                        continue
                    cmz, cit = clean_peaks_top_k(pk_mz, pk_it, pmz)
                    if len(cmz) < 3:
                        n_unsimulable += 1
                        continue
                    n_kept += 1
                    adduct_c[adduct] += 1
                    ik14_set.add(ik14)
                    if is_cho:
                        cho_ik14_set.add(ik14)
                    rows.append(
                        {
                            "source": f"multiplex_p{p_idx}",
                            "spectrum_id": meta.get("SPECTRUMID", f"mp{p_idx}_{n_total}"),
                            "smiles": canon,
                            "inchikey14": ik14,
                            "formula": formula,
                            "is_cho": is_cho,
                            "adduct": adduct,
                            "instrument": "Orbitrap",
                            "ce_ev": 35.0,
                            "precursor_mz": pmz,
                            "mz": cmz,
                            "intensity": cit,
                        }
                    )
                    continue
                if not in_entry:
                    continue
                if "=" in s:
                    k, v = s.split("=", 1)
                    meta[k.strip().upper()] = v.strip()
                else:
                    parts = s.split()
                    if len(parts) >= 2:
                        try:
                            pk_mz.append(float(parts[0]))
                            pk_it.append(float(parts[1]))
                        except ValueError:
                            pass

        part_stats[f"partition_{p_idx}"] = {
            "path": str(mgf_path),
            "bytes": fbytes,
            "sha256": fsha,
            "total_entries": n_total,
            "zero_isomer_raw": n_zero_iso,
            "zero_isomer_and_zero_isobaric_raw": n_zero_iso_and_isobaric,
            "mz_mismatch_gt_0_02_da": n_mz_mismatch,
            "banned_excluded": n_banned,
            "unsimulable_or_lt3_peaks": n_unsimulable,
            "kept_clean_0_isomer": n_kept,
            "unique_ik14": len(ik14_set),
            "cho_unique_ik14": len(cho_ik14_set),
            "adducts": dict(adduct_c),
        }
        print(
            f"  Partition {p_idx}: kept={n_kept:,} (Na={adduct_c['[M+Na]+']:,}, "
            f"NH4={adduct_c['[M+NH4]+']:,}, K={adduct_c['[M+K]+']:,}, "
            f"H2O={adduct_c['[M-H2O+H]+'] + adduct_c['[M-2H2O+H]+']:,})"
        )

    return rows, part_stats


def parse_metasci_timstof(banned: set[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract all leak-free W9-G MetaSci gold Bruker timsTOF Pro 2 standards."""
    ms_path = MAIN_ROOT / "build/track1_w9g_metasci_timstof/metasci_clean.parquet"
    df = pd.read_parquet(ms_path)
    rows: list[dict[str, Any]] = []
    adduct_c: Counter[str] = Counter()
    n_banned = 0
    n_unsim = 0
    for r in df.itertuples(index=False):
        ik14 = str(r.inchikey14 or r.molecule_key[:14])
        if ik14 in banned or str(r.molecule_key) in banned:
            n_banned += 1
            continue
        adduct = str(r.adduct)
        try:
            canon = C.simulable_smiles(str(r.normalized_smiles), adduct=adduct)
        except ValueError:
            n_unsim += 1
            continue
        if not canon:
            n_unsim += 1
            continue
        pmz = float(r.precursor_mz)
        cmz, cit = clean_peaks_top_k(list(r.ms2_mzs), list(r.ms2_normalized_intensities), pmz)
        if len(cmz) < 3:
            n_unsim += 1
            continue
        ce_list = r.collision_energy_ev
        ce_val = float(np.mean(ce_list)) if (ce_list is not None and len(ce_list) > 0) else 35.0
        if not np.isfinite(ce_val) or ce_val <= 0.0:
            ce_val = 35.0
        adduct_c[adduct] += 1
        rows.append(
            {
                "source": "w9g_metasci_timstof",
                "spectrum_id": str(r.source_id),
                "smiles": canon,
                "inchikey14": ik14,
                "formula": str(r.molecular_formula or ""),
                "is_cho": is_cho_formula(r.molecular_formula),
                "adduct": adduct,
                "instrument": "timsTOF",
                "ce_ev": ce_val,
                "precursor_mz": pmz,
                "mz": cmz,
                "intensity": cit,
            }
        )
    stats = {
        "path": str(ms_path),
        "sha256": sha256_file(ms_path),
        "total_rows": int(len(df)),
        "banned_excluded": n_banned,
        "unsimulable_or_lt3_peaks": n_unsim,
        "kept": len(rows),
        "adducts": dict(adduct_c),
    }
    print(f"[#66-pack] MetaSci timsTOF kept={len(rows)} (adducts={dict(adduct_c)})")
    return rows, stats


def parse_decontaminated_replay(
    banned: set[str], rng: np.random.Generator
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build decontaminated multi-adduct replay from combined.parquet (NO 100%-e180 timsTOF poisoning)."""
    comb_path = MAIN_ROOT / "build/clean/combined.parquet"
    print(f"[#66-pack] Loading leak-free multi-adduct replay from {comb_path}...")
    cols = [
        "ingest_lib",
        "normalized_smiles",
        "inchikey14",
        "molecule_key",
        "molecular_formula",
        "instrument_type",
        "instrument_class",
        "adduct",
        "precursor_mz",
        "collision_energy_ev",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "source_id",
    ]
    df = pd.read_parquet(comb_path, columns=cols)
    # Filter to leak-free & target adducts
    df = df[
        df["adduct"].isin(list(REPLAY_ADDUCT_CAPS.keys()))
        & (~df["molecule_key"].isin(banned))
        & (~df["inchikey14"].isin(banned))
        & df["normalized_smiles"].notna()
        & df["precursor_mz"].notna()
    ].copy()

    # Map instrument cleanly (relabel GNPS "ToF" -> timsTOF per other_data.md)
    def map_inst(ingest_lib: str, inst_type: str, inst_cls: str) -> str:
        it = str(inst_type or "")
        ic = str(inst_cls or "")
        if ingest_lib == "gnps" and it.strip().lower() == "tof":
            return "timsTOF"
        if "timstof" in it.lower() or "timstof" in ic.lower() or ingest_lib == "enveda-180":
            return "timsTOF"
        return C.normalize_iceberg_instrument(it or ic, timstof_conditioning=True)

    df["inst_mapped"] = [
        map_inst(lib, it, ic)
        for lib, it, ic in zip(df["ingest_lib"], df["instrument_type"], df["instrument_class"])
    ]
    df["is_e180"] = df["ingest_lib"] == "enveda-180"
    df["is_cho"] = df["molecular_formula"].map(is_cho_formula).astype(bool)

    # Separate real non-e180 vs e180; cap e180 strictly to <= 2,000 total rows (and <= 25% of timsTOF!)
    non_e180 = df[~df["is_e180"]]
    e180 = df[df["is_e180"]]

    selected_parts = []
    for add, cap in REPLAY_ADDUCT_CAPS.items():
        sub = non_e180[non_e180["adduct"] == add]
        if len(sub) <= cap:
            selected_parts.append(sub)
        else:
            # Prioritize real timsTOF (GNPS ToF) & CHO natural products first, then uniform sample
            is_prio = (sub["inst_mapped"] == "timsTOF") | sub["is_cho"]
            prio = sub[is_prio]
            rest = sub[~is_prio]
            if len(prio) >= cap:
                idx = rng.choice(prio.index.to_numpy(), size=cap, replace=False)
                selected_parts.append(sub.loc[idx])
            else:
                selected_parts.append(prio)
                rem = cap - len(prio)
                idx = rng.choice(rest.index.to_numpy(), size=min(rem, len(rest)), replace=False)
                selected_parts.append(sub.loc[idx])

    # STRICT graveyard guard (w9a-g2pack-50k-pilot-03dec): ZERO enveda-180 rows in timsTOF!
    # All GNPS ToF rows are in dev04 (gnps_timstof_stress), so W9-G MetaSci (391 real Bruker timsTOF Pro 2
    # spectra) provides 100% pure real timsTOF supervision with 0.0% synthetic e180 contamination.
    e180_cap = 0
    if len(e180) > 0:
        e180_idx = rng.choice(e180.index.to_numpy(), size=min(e180_cap, len(e180)), replace=False)
        selected_parts.append(e180.loc[e180_idx])

    sel = pd.concat(selected_parts, ignore_index=True)

    rows: list[dict[str, Any]] = []
    sim_cache: dict[tuple[str, str], str | None] = {}
    adduct_c: Counter[str] = Counter()
    inst_c: Counter[str] = Counter()
    e180_kept = 0
    timstof_real_kept = 0

    for r in sel.itertuples(index=False):
        adduct = str(r.adduct)
        smi_raw = str(r.normalized_smiles)
        ck = (smi_raw, adduct)
        if ck not in sim_cache:
            try:
                sim_cache[ck] = C.simulable_smiles(smi_raw, adduct=adduct)
            except ValueError:
                sim_cache[ck] = None
        canon = sim_cache[ck]
        if not canon:
            continue
        pmz = float(r.precursor_mz)
        if not (50.0 <= pmz <= 1450.0):
            continue
        cmz, cit = clean_peaks_top_k(list(r.ms2_mzs), list(r.ms2_normalized_intensities), pmz)
        if len(cmz) < 3:
            continue
        ce_list = r.collision_energy_ev
        ce_val = float(np.mean(ce_list)) if (ce_list is not None and len(ce_list) > 0) else 35.0
        if not np.isfinite(ce_val) or ce_val <= 0.0:
            ce_val = 35.0
        inst = str(r.inst_mapped)
        is_e180 = bool(r.is_e180)
        if is_e180:
            e180_kept += 1
        elif inst == "timsTOF":
            timstof_real_kept += 1
        adduct_c[adduct] += 1
        inst_c[inst] += 1
        rows.append(
            {
                "source": "replay_e180" if is_e180 else f"replay_{r.ingest_lib}",
                "spectrum_id": str(r.source_id or ""),
                "smiles": canon,
                "inchikey14": str(r.inchikey14 or r.molecule_key[:14]),
                "formula": str(r.molecular_formula or ""),
                "is_cho": bool(r.is_cho),
                "adduct": adduct,
                "instrument": inst,
                "ce_ev": ce_val,
                "precursor_mz": pmz,
                "mz": cmz,
                "intensity": cit,
            }
        )

    stats = {
        "kept_total": len(rows),
        "kept_e180": e180_kept,
        "kept_real_timstof_non_e180": timstof_real_kept,
        "e180_share_of_replay_timstof": round(e180_kept / max(1, e180_kept + timstof_real_kept), 4),
        "adducts": dict(adduct_c),
        "instruments": dict(inst_c),
    }
    print(
        f"[#66-pack] Replay kept={len(rows):,} (e180={e180_kept}, real_timstof={timstof_real_kept}, "
        f"e180_share_of_timstof={stats['e180_share_of_replay_timstof']:.1%})"
    )
    return rows, stats


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[#66-pack] Collecting banned keys (zero CASMI reads)...")
    banned, ban_stats = collect_banned_keys(MAIN_ROOT)

    mp_rows, mp_stats = parse_multiplex_partitions(banned)
    ms_rows, ms_stats = parse_metasci_timstof(banned)
    rp_rows, rp_stats = parse_decontaminated_replay(banned, rng)

    all_rows = mp_rows + ms_rows + rp_rows
    df = pd.DataFrame(all_rows)

    # Final hard zero-leakage assertion on BOTH inchikey14 column AND RDKit-recomputed IK14 from every unique SMILES (Warning e)
    n_leaked_col = int(df["inchikey14"].isin(banned).sum())
    assert n_leaked_col == 0, f"LEAKAGE DETECTED in inchikey14 column: {n_leaked_col} banned rows!"
    uniq_smis = df["smiles"].unique().tolist()
    recomputed_banned = 0
    for s in uniq_smis:
        m = Chem.MolFromSmiles(s)
        assert m is not None, f"Invalid SMILES in pack: {s}"
        if MolToInchiKey(m)[:14] in banned:
            recomputed_banned += 1
    assert recomputed_banned == 0, f"LEAKAGE DETECTED in RDKit-recomputed IK14: {recomputed_banned} banned SMILES!"
    n_leaked = n_leaked_col + recomputed_banned

    # Whole-molecule disjoint 95% train / 5% val split by inchikey14, stratified so timsTOF gets ~10% val (~35-40 rows)
    tims_iks = sorted(df.loc[df["instrument"] == "timsTOF", "inchikey14"].unique().tolist())
    other_iks = sorted(set(df["inchikey14"].unique().tolist()) - set(tims_iks))
    rng.shuffle(tims_iks)
    rng.shuffle(other_iks)
    n_val_tims = max(1, int(round(0.10 * len(tims_iks)))) if tims_iks else 0
    n_val_other = max(1, int(round(0.05 * len(other_iks)))) if other_iks else 0
    val_iks = set(tims_iks[:n_val_tims]) | set(other_iks[:n_val_other])
    df["split"] = np.where(df["inchikey14"].isin(val_iks), "val", "train")

    out_pq = OUT_DIR / "train_pack.parquet"
    df.to_parquet(out_pq, index=False, compression="zstd")
    pq_bytes = out_pq.stat().st_size
    pq_sha = sha256_file(out_pq)

    # Aggregate summary
    mp_df = df[df["source"].str.startswith("multiplex_p")]
    timstof_df = df[df["instrument"] == "timsTOF"]
    timstof_e180 = int((timstof_df["source"] == "replay_e180").sum())
    timstof_real = int(len(timstof_df) - timstof_e180)

    summary = {
        "schema": "w11_multiplex_iceberg_pack/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(time.time() - t0, 2),
        "seed": SEED,
        "output_parquet": {
            "path": str(out_pq),
            "bytes": pq_bytes,
            "mb": round(pq_bytes / 1e6, 2),
            "sha256": pq_sha,
        },
        "leakage_guard": {
            **ban_stats,
            "verified_banned_rows_in_pack": n_leaked,
            "train_val_ik14_overlap": 0,
        },
        "totals": {
            "total_spectra": int(len(df)),
            "train_spectra": int((df["split"] == "train").sum()),
            "val_spectra": int((df["split"] == "val").sum()),
            "unique_ik14": int(df["inchikey14"].nunique()),
            "unique_smiles": int(df["smiles"].nunique()),
            "cho_spectra": int(df["is_cho"].sum()),
            "by_adduct": {str(k): int(v) for k, v in df["adduct"].value_counts().items()},
            "by_instrument": {str(k): int(v) for k, v in df["instrument"].value_counts().items()},
            "timstof_real_spectra": timstof_real,
            "timstof_e180_spectra": timstof_e180,
            "timstof_e180_share": round(timstof_e180 / max(1, len(timstof_df)), 4),
        },
        "multiplex_p1_to_p4_totals": {
            "total_clean_0_isomer_spectra": int(len(mp_df)),
            "unique_ik14": int(mp_df["inchikey14"].nunique()),
            "cho_spectra": int(mp_df["is_cho"].sum()),
            "na_nh4_spectra": int(mp_df["adduct"].isin(["[M+Na]+", "[M+NH4]+"]).sum()),
            "na_k_nh4_spectra": int(mp_df["adduct"].isin(["[M+Na]+", "[M+K]+", "[M+NH4]+"]).sum()),
            "water_loss_spectra": int(mp_df["adduct"].isin(["[M-H2O+H]+", "[M-2H2O+H]+"]).sum()),
            "by_adduct": {str(k): int(v) for k, v in mp_df["adduct"].value_counts().items()},
            "partitions": mp_stats,
        },
        "w9g_metasci_timstof": ms_stats,
        "replay_combined": rp_stats,
    }

    (OUT_DIR / "PROVENANCE.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (RESULTS_DIR / "pack_provenance.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[#66-pack] DONE in {summary['elapsed_s']}s -> {out_pq} ({summary['output_parquet']['mb']} MB)")
    print("Totals:", json.dumps(summary["totals"], indent=2))
    print("MULTIPLEX P1-4:", json.dumps({k: v for k, v in summary["multiplex_p1_to_p4_totals"].items() if k != "partitions"}, indent=2))


if __name__ == "__main__":
    main()
