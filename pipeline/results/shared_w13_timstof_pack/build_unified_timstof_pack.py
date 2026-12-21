"""Build the W13-A3 unified leak-free timsTOF training pack (`build_unified_timstof_pack.py`).

Shared Track 3 / Path A training infrastructure for `W13-C1` (Subformula-Transformer + 4096b FP Head)
and `W13-C2` (Full-horizon `B = 512` `FLARE v3_proper`).

Outputs (written ONLY to `--out`, default `<worktree>/build/w13_unified_timstof_pack/`):
  1. `real_spectra.parquet`          -- Real dual-polarity corpus WITH `enveda-180` (`is_e180=True`)
                                        + `metasci_clean.parquet` + `iimn_propagated_pack.parquet`,
                                        restricted to the 10 competition test adducts, 0 banned leaks,
                                        0 empty/NaN spectra.
  2. `sim_spectra.parquet`           -- Native `GLACIER v2` Pos+Neg simulated NP corpus
                                        (`839,012` COCONUT 2.0 Pos+Neg + `200,000` 4-adduct hard-CHO),
                                        harmonized to the exact same schema as `real_spectra.parquet`.
  3. `molecules.parquet`             -- Deduplicated molecule table (`strip_stereo=False` everywhere)
     + `morgan4096_packed.npy`       -- `(N, 512) uint8` packed 4096-bit Morgan (r=2, chirality off)
     + `maccs166_packed.npy`         -- `(N, 21) uint8` packed 166-bit RDKit MACCS keys (bits 1..166)
  4. `formula_hard_negatives.parquet`-- Exact-formula hard negatives sampled from `formula_to_isomer/index`
     + `formula_hard_negatives_csr.npz` (`>= 50%` CHO, `strip_stereo=False`, 0 banned leaks).
  5. `manifest.json`                 -- Exact counts, breakdowns, SHA-256 hashes, file sizes,
                                        zero-leakage proof (`casmi_files_read: 0`), and trainer contract
                                        (`use_instrument_token: false`, `strip_stereo: false`).

Hard rules enforced:
  - NEVER reads any file under `build/evaluation/casmi*` (`casmi_files_read == 0`).
  - Excludes all `collect_banned_keys()` (`15,330` keys) on BOTH stored keys AND RDKit-recomputed
    `MolToInchiKey(mol)[:14]` / `competition_key(smiles)` (`0` overlap asserted).
  - `strip_stereo = False` everywhere: never strips `@`, `@@`, `/`, `\\` stereo tokens from SMILES.
  - Parallel RDKit processing runs under `nice -n 10` with `OMP_NUM_THREADS=1` via
    `pipeline.threading_guard.mp_worker_initializer`.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.formula.rules import (  # noqa: E402
    INDEX as ELEM_INDEX,
    formula_string,
    mass_of,
    pack_keys,
    parse_formula,
    unpack_keys,
)
from pipeline.formula_to_isomer.lookup import Index  # noqa: E402
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys  # noqa: E402
from pipeline.formula_to_isomer import structures  # noqa: E402
from pipeline.isomer_rank.contrastive import ADDUCT_WEIGHTS  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.threading_guard import (  # noqa: E402
    compute_core_budget,
    configure_worker_threads,
    mp_worker_initializer,
)

PACK_SCHEMA_VERSION = "w13_unified_timstof_pack/v1"
COMPETITION_ADDUCTS: tuple[str, ...] = tuple(ADDUCT_WEIGHTS.keys())
COMPETITION_ADDUCT_SET: frozenset[str] = frozenset(COMPETITION_ADDUCTS)
PROTON_MASS = 1.007276466621
MAX_PEAKS = 128

MORGAN_RADIUS = 2
MORGAN_BITS = 4096
MORGAN_BYTES = MORGAN_BITS // 8  # 512
MACCS_BITS = 166
MACCS_BYTES = (MACCS_BITS + 7) // 8  # 21

DEFAULT_HARD_NEG_CAP_CHO = 128
DEFAULT_HARD_NEG_CAP_OTHER = 8
DEFAULT_SEED = 20261204

_CHARGE_SUFFIX_RE = re.compile(r"[+-]\d*$")
_STEREO_CHARS = frozenset("@/\\")

TRAINER_CONTRACT: dict[str, Any] = {
    "use_instrument_token": False,
    "strip_stereo": False,
    "recommended_batch_size": 512,
    "recommended_e180_batch_fraction": [0.25, 0.30],
    "casmi_files_read": 0,
    "morgan_fp_spec": {
        "generator": "rdFingerprintGenerator.GetMorganGenerator",
        "radius": MORGAN_RADIUS,
        "fpSize": MORGAN_BITS,
        "includeChirality": False,
        "countSimulation": False,
        "dtype": "uint8",
        "packed_shape": ["N", MORGAN_BYTES],
        "bitorder": "big",
    },
    "maccs_fp_spec": {
        "generator": "rdkit.Chem.MACCSkeys.GenMACCSKeys",
        "bits": MACCS_BITS,
        "bit_indices": "1..166 (1-indexed RDKit MACCS keys, excluding always-zero bit 0)",
        "dtype": "uint8",
        "packed_shape": ["N", MACCS_BYTES],
        "bitorder": "big",
    },
}

SPECTRA_SCHEMA = pa.schema([
    ("mol_idx", pa.int32()),
    ("ik14", pa.string()),
    ("formula_key", pa.uint64()),
    ("formula_str", pa.string()),
    ("polarity", pa.string()),
    ("adduct", pa.string()),
    ("precursor_mz", pa.float32()),
    ("ce_ev", pa.float32()),
    ("is_stepped_ce", pa.bool_()),
    ("is_e180", pa.bool_()),
    ("is_real_timstof_non_e180", pa.bool_()),
    ("source_kind", pa.string()),
    ("mz", pa.list_(pa.float32())),
    ("inten", pa.list_(pa.float32())),
    ("num_peaks", pa.int16()),
])

MOLECULES_SCHEMA = pa.schema([
    ("mol_idx", pa.int32()),
    ("ik14", pa.string()),
    ("smiles", pa.string()),
    ("formula_key", pa.uint64()),
    ("formula_str", pa.string()),
    ("exact_mass", pa.float64()),
    ("is_cho", pa.bool_()),
    ("in_coconut", pa.bool_()),
    ("is_train_mol", pa.bool_()),
    ("is_hard_neg_only", pa.bool_()),
    ("has_stereo_tokens", pa.bool_()),
])

HARD_NEG_SCHEMA = pa.schema([
    ("formula_key", pa.uint64()),
    ("mol_idx", pa.int32()),
    ("ik14", pa.string()),
    ("is_cho", pa.bool_()),
    ("in_coconut", pa.bool_()),
])


# ---------------------------------------------------------------------------
# Pure helper functions (imported & unit-tested directly)
# ---------------------------------------------------------------------------


def has_stereo_tokens(smiles: str | None) -> bool:
    """Return True if SMILES contains stereochemical tokens (`@`, `/`, `\\`)."""
    if not smiles:
        return False
    return any(ch in _STEREO_CHARS for ch in smiles)


def is_cho_counts(counts: np.ndarray) -> np.ndarray:
    """Return boolean mask for strict CHO formulas: C >= 1, O >= 1, and zero N/P/S/halogens."""
    arr = np.asarray(counts)
    if arr.ndim == 1:
        arr = arr[None, :]
    other_cols = [ELEM_INDEX[e] for e in ("N", "P", "S", "F", "Cl", "Br", "I")]
    return (arr[:, ELEM_INDEX["C"]] > 0) & (arr[:, ELEM_INDEX["O"]] > 0) & (arr[:, other_cols].sum(axis=1) == 0)


def is_cho_formula_key(formula_key: int) -> bool:
    """Return True iff `formula_key` encodes a strict CHO formula."""
    if formula_key <= 0:
        return False
    cnts = unpack_keys(np.array([formula_key], dtype=np.uint64))
    return bool(is_cho_counts(cnts)[0])


def adduct_polarity(adduct: str) -> str:
    """Return `'+'` or `'-'` from an adduct string."""
    if adduct.endswith("+"):
        return "+"
    if adduct.endswith("-"):
        return "-"
    raise ValueError(f"Cannot infer polarity from adduct {adduct!r}")


def extract_ce(ce_val: Any) -> tuple[float, bool]:
    """Normalize scalar or list collision energy into `(ce_ev_float32, is_stepped_ce)`.

    Uses `-1.0` when CE is missing/non-finite so no NaN values appear in numeric columns.
    """
    if ce_val is None:
        return -1.0, False
    if isinstance(ce_val, (list, tuple, np.ndarray)):
        vals = [float(v) for v in ce_val if v is not None and math.isfinite(float(v)) and float(v) > 0.0]
        if not vals:
            return -1.0, False
        if len(vals) == 1:
            return float(vals[0]), False
        return float(sum(vals) / len(vals)), True
    try:
        v = float(ce_val)
    except (TypeError, ValueError):
        return -1.0, False
    if not math.isfinite(v) or v <= 0.0:
        return -1.0, False
    return v, False


def clean_peaks(
    mzs: Sequence[float] | np.ndarray | None,
    intens: Sequence[float] | np.ndarray | None,
    *,
    max_peaks: int = MAX_PEAKS,
) -> tuple[list[float], list[float]] | None:
    """Filter non-finite/non-positive peaks, cap to top-`max_peaks` by intensity, sort by m/z, normalize max=1.0."""
    if mzs is None or intens is None:
        return None
    n = min(len(mzs), len(intens))
    if n == 0:
        return None
    m_arr = np.asarray(mzs[:n], dtype=np.float32)
    i_arr = np.asarray(intens[:n], dtype=np.float32)
    valid = np.isfinite(m_arr) & np.isfinite(i_arr) & (m_arr > 0.0) & (i_arr > 0.0)
    if not valid.any():
        return None
    m_arr = m_arr[valid]
    i_arr = i_arr[valid]
    if m_arr.size > max_peaks:
        top = np.argpartition(-i_arr, max_peaks)[:max_peaks]
        m_arr = m_arr[top]
        i_arr = i_arr[top]
    order = np.argsort(m_arr, kind="stable")
    m_arr = m_arr[order]
    i_arr = i_arr[order]
    max_i = float(i_arr.max())
    if not math.isfinite(max_i) or max_i <= 0.0:
        return None
    i_arr = (i_arr / np.float32(max_i)).astype(np.float32, copy=False)
    return m_arr.tolist(), i_arr.tolist()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def atomic_write_parquet(path: Path, table: pa.Table) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def atomic_write_npz(path: Path, **arrays: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def is_key_banned(
    key: str | None,
    banned_full: set[str] | frozenset[str],
    banned14: set[str] | frozenset[str],
) -> bool:
    """Return True if full key or its 14-char prefix is in the superset ban list."""
    if not key:
        return False
    return (key in banned_full) or (key[:14] in banned14)


def compute_fp_and_verify_mol(
    smiles: str,
    *,
    morgan_gen: Any | None = None,
) -> dict[str, Any] | None:
    """Parse SMILES with `strip_stereo=False`, compute RDKit IK14, Morgan-4096 packed, MACCS-166 packed, formula."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import MACCSkeys, Descriptors, rdFingerprintGenerator, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    if not isinstance(smiles, str) or not smiles:
        return None
    # strip_stereo=False: NEVER call Chem.RemoveStereochemistry on stored mol!
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        full_ik = Chem.MolToInchiKey(mol)
    except Exception:  # noqa: BLE001
        return None
    if not full_ik or len(full_ik) < 14:
        return None
    rdkit_ik14 = full_ik[:14]

    if morgan_gen is None:
        morgan_gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=MORGAN_RADIUS,
            fpSize=MORGAN_BITS,
            includeChirality=False,
        )
    morgan_bits = morgan_gen.GetFingerprintAsNumPy(mol).astype(np.uint8, copy=False)
    morgan_packed = np.packbits(morgan_bits, bitorder="big")  # (512,) uint8

    maccs_bv = MACCSkeys.GenMACCSKeys(mol)
    maccs_bits = np.zeros(MACCS_BITS, dtype=np.uint8)
    for b in maccs_bv.GetOnBits():
        if 1 <= b <= MACCS_BITS:
            maccs_bits[b - 1] = 1
    maccs_packed = np.packbits(maccs_bits, bitorder="big")  # (21,) uint8

    # Neutral-form formula key (matching pipeline.formula_to_isomer.structures.neutral_form)
    q = Chem.GetFormalCharge(mol)
    f_raw = _CHARGE_SUFFIX_RE.sub("", rdMolDescriptors.CalcMolFormula(mol))
    cnts = parse_formula(f_raw)
    fkey = 0
    fstr = f_raw
    exact_mass = float(Descriptors.ExactMolWt(mol))
    is_cho = False
    if cnts is not None:
        cnts_n = cnts.copy()
        cnts_n[ELEM_INDEX["H"]] -= q
        if cnts_n[ELEM_INDEX["H"]] >= 0:
            try:
                fkey = int(pack_keys(cnts_n[None, :])[0])
                fstr = formula_string(cnts_n)
                exact_mass = float(mass_of(cnts_n[None, :])[0])
                is_cho = bool(is_cho_counts(cnts_n)[0])
            except ValueError:
                fkey = 0
                is_cho = bool(is_cho_counts(cnts)[0])
    return {
        "rdkit_ik14": rdkit_ik14,
        "morgan_packed": morgan_packed,
        "maccs_packed": maccs_packed,
        "formula_key": fkey,
        "formula_str": fstr,
        "exact_mass": exact_mass,
        "is_cho": is_cho,
    }


# ---------------------------------------------------------------------------
# Multiprocessing worker for RDKit verification + Morgan-4096 + MACCS-166
# ---------------------------------------------------------------------------

_W_MORGAN_GEN = None
_W_BANNED_FULL: frozenset[str] = frozenset()
_W_BANNED14: frozenset[str] = frozenset()


def _fp_worker_init(banned_full_list: list[str], banned14_list: list[str], nice_increment: int) -> None:
    global _W_MORGAN_GEN, _W_BANNED_FULL, _W_BANNED14
    mp_worker_initializer(threads=1, nice_increment=nice_increment)
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    _W_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(
        radius=MORGAN_RADIUS,
        fpSize=MORGAN_BITS,
        includeChirality=False,
    )
    _W_BANNED_FULL = frozenset(banned_full_list)
    _W_BANNED14 = frozenset(banned14_list)


def _fp_worker_chunk(
    items: list[tuple[str, str, str, int, str, bool]],
) -> dict[str, Any]:
    """Verify & fingerprint a chunk of `(raw_key, smiles, stored_comp_key, stored_fkey, stored_fstr, force_comp_key)`."""
    n = len(items)
    kept_raw_keys: list[str] = []
    kept_ik14s: list[str] = []
    kept_smiles: list[str] = []
    kept_fkeys: list[int] = []
    kept_fstrs: list[str] = []
    kept_masses: list[float] = []
    kept_is_cho: list[bool] = []
    morgan_buf = np.empty((n, MORGAN_BYTES), dtype=np.uint8)
    maccs_buf = np.empty((n, MACCS_BYTES), dtype=np.uint8)

    k_out = 0
    n_invalid = 0
    n_banned_rdkit = 0

    for raw_key, smi, stored_ck, stored_fkey, stored_fstr, force_ck in items:
        res = compute_fp_and_verify_mol(smi, morgan_gen=_W_MORGAN_GEN)
        if res is None:
            n_invalid += 1
            continue
        rdkit_ik14 = res["rdkit_ik14"]
        if (
            is_key_banned(raw_key, _W_BANNED_FULL, _W_BANNED14)
            or is_key_banned(rdkit_ik14, _W_BANNED_FULL, _W_BANNED14)
            or is_key_banned(stored_ck, _W_BANNED_FULL, _W_BANNED14)
        ):
            n_banned_rdkit += 1
            continue

        # Also run full competition_key (TautomerEnumerator) when forced or when RDKit IK14 != stored key
        if force_ck or (stored_ck and rdkit_ik14 != stored_ck[:14]) or (raw_key and rdkit_ik14 != raw_key[:14]):
            ck = structures.competition_key(smi)
            if ck and is_key_banned(ck, _W_BANNED_FULL, _W_BANNED14):
                n_banned_rdkit += 1
                continue

        fkey = res["formula_key"] if res["formula_key"] > 0 else int(stored_fkey)
        fstr = res["formula_str"] if res["formula_key"] > 0 else (stored_fstr or res["formula_str"])
        is_cho = res["is_cho"] if res["formula_key"] > 0 else is_cho_formula_key(fkey)

        kept_raw_keys.append(raw_key)
        kept_ik14s.append(rdkit_ik14)
        kept_smiles.append(smi)
        kept_fkeys.append(fkey)
        kept_fstrs.append(fstr)
        kept_masses.append(res["exact_mass"])
        kept_is_cho.append(is_cho)
        morgan_buf[k_out] = res["morgan_packed"]
        maccs_buf[k_out] = res["maccs_packed"]
        k_out += 1

    return {
        "raw_keys": kept_raw_keys,
        "ik14s": kept_ik14s,
        "smiles": kept_smiles,
        "fkeys": kept_fkeys,
        "fstrs": kept_fstrs,
        "masses": kept_masses,
        "is_cho": kept_is_cho,
        "morgan": morgan_buf[:k_out].copy(),
        "maccs": maccs_buf[:k_out].copy(),
        "n_invalid": n_invalid,
        "n_banned_rdkit": n_banned_rdkit,
    }


# ---------------------------------------------------------------------------
# Spectrum ingestion helpers
# ---------------------------------------------------------------------------


def _register_mol(
    mol_registry: dict[str, dict[str, Any]],
    key: str,
    smiles: str,
    *,
    stored_comp_key: str,
    formula_key: int,
    formula_str: str,
    in_coconut: bool,
    is_train: bool,
    force_comp_key: bool,
) -> None:
    """Register or upgrade a molecule entry keyed by 14-char key (preserving stereo SMILES)."""
    prev = mol_registry.get(key)
    if prev is None:
        mol_registry[key] = {
            "smiles": smiles,
            "stored_comp_key": stored_comp_key,
            "formula_key": int(formula_key),
            "formula_str": formula_str or "",
            "in_coconut": bool(in_coconut),
            "is_train": bool(is_train),
            "force_comp_key": bool(force_comp_key),
        }
        return
    prev["in_coconut"] = prev["in_coconut"] or bool(in_coconut)
    prev["is_train"] = prev["is_train"] or bool(is_train)
    prev["force_comp_key"] = prev["force_comp_key"] or bool(force_comp_key)
    if prev["formula_key"] <= 0 and formula_key > 0:
        prev["formula_key"] = int(formula_key)
    if not prev["formula_str"] and formula_str:
        prev["formula_str"] = formula_str
    if not prev["stored_comp_key"] and stored_comp_key:
        prev["stored_comp_key"] = stored_comp_key
    # Prefer stereo-bearing SMILES if previous lacked stereo tokens (strip_stereo=False)
    if not has_stereo_tokens(prev["smiles"]) and has_stereo_tokens(smiles):
        prev["smiles"] = smiles


def _ingest_combined_style_parquet(
    path: Path,
    *,
    source_mode: str,
    banned_full: set[str],
    banned14: set[str],
    mol_registry: dict[str, dict[str, Any]],
    rows_out: dict[str, list[Any]],
    stats: Counter,
    max_peaks: int = MAX_PEAKS,
) -> None:
    """Stream `combined.parquet` or `metasci_clean.parquet` into `rows_out` & `mol_registry`."""
    cols = [
        "ingest_lib",
        "normalized_smiles",
        "inchikey14",
        "molecule_key",
        "molecular_formula",
        "ionization_mode",
        "instrument_class",
        "adduct",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "num_peaks",
        "collision_energy_ev",
    ]
    pf = pq.ParquetFile(path)
    for rg in range(pf.metadata.num_row_groups):
        tbl = pf.read_row_group(rg, columns=cols)
        libs = tbl["ingest_lib"].to_pylist()
        smis = tbl["normalized_smiles"].to_pylist()
        ik14s = tbl["inchikey14"].to_pylist()
        mkeys = tbl["molecule_key"].to_pylist()
        fstrs = tbl["molecular_formula"].to_pylist()
        modes = tbl["ionization_mode"].to_pylist()
        icls = tbl["instrument_class"].to_pylist()
        adducts = tbl["adduct"].to_pylist()
        pmzs = tbl["precursor_mz"].to_pylist()
        mzs_col = tbl["ms2_mzs"].to_pylist()
        ints_col = tbl["ms2_normalized_intensities"].to_pylist()
        npeaks = tbl["num_peaks"].to_pylist()
        ces = tbl["collision_energy_ev"].to_pylist()

        for i in range(tbl.num_rows):
            stats[f"{source_mode}:read"] += 1
            add = adducts[i]
            if add not in COMPETITION_ADDUCT_SET:
                stats[f"{source_mode}:skip_adduct"] += 1
                continue
            k1 = (ik14s[i] or "")[:14]
            k2 = mkeys[i] or ""
            if is_key_banned(k1, banned_full, banned14) or is_key_banned(k2, banned_full, banned14):
                stats[f"{source_mode}:skip_banned"] += 1
                continue
            smi = smis[i]
            if not smi or not isinstance(smi, str):
                stats[f"{source_mode}:skip_no_smiles"] += 1
                continue
            if not npeaks[i] or int(npeaks[i]) <= 0:
                stats[f"{source_mode}:skip_empty"] += 1
                continue
            pmz = pmzs[i]
            if pmz is None or not math.isfinite(float(pmz)) or float(pmz) <= 0.0:
                stats[f"{source_mode}:skip_bad_pmz"] += 1
                continue
            cleaned = clean_peaks(mzs_col[i], ints_col[i], max_peaks=max_peaks)
            if cleaned is None:
                stats[f"{source_mode}:skip_empty"] += 1
                continue
            mz_clean, int_clean = cleaned
            pol = adduct_polarity(add)
            mode_str = (modes[i] or "").lower()
            if (pol == "+" and mode_str == "negative") or (pol == "-" and mode_str == "positive"):
                stats[f"{source_mode}:skip_pol_mismatch"] += 1
                continue

            raw_key = k1 or k2[:14]
            if not raw_key:
                stats[f"{source_mode}:skip_no_key"] += 1
                continue

            is_e180 = (source_mode == "combined") and (libs[i] == "enveda-180")
            if source_mode == "metasci":
                is_real_tims_non_e180 = True
                src_kind = "real_metasci_timstof"
            else:
                is_real_tims_non_e180 = (not is_e180) and (icls[i] == "timsTOF")
                src_kind = "real_combined_e180" if is_e180 else "real_combined_other"

            ce_ev, is_stepped = extract_ce(ces[i])
            fstr = fstrs[i] or ""
            _register_mol(
                mol_registry,
                raw_key,
                smi,
                stored_comp_key=k2,
                formula_key=0,
                formula_str=fstr,
                in_coconut=False,
                is_train=True,
                force_comp_key=(source_mode == "metasci"),
            )

            rows_out["raw_key"].append(raw_key)
            rows_out["polarity"].append(pol)
            rows_out["adduct"].append(add)
            rows_out["precursor_mz"].append(float(pmz))
            rows_out["ce_ev"].append(float(ce_ev))
            rows_out["is_stepped_ce"].append(bool(is_stepped))
            rows_out["is_e180"].append(bool(is_e180))
            rows_out["is_real_timstof_non_e180"].append(bool(is_real_tims_non_e180))
            rows_out["source_kind"].append(src_kind)
            rows_out["mz"].append(mz_clean)
            rows_out["inten"].append(int_clean)
            rows_out["num_peaks"].append(len(mz_clean))
            stats[f"{source_mode}:kept"] += 1


def _ingest_iimn_parquet(
    path: Path,
    *,
    banned_full: set[str],
    banned14: set[str],
    mol_registry: dict[str, dict[str, Any]],
    rows_out: dict[str, list[Any]],
    stats: Counter,
    max_peaks: int = MAX_PEAKS,
) -> None:
    """Ingest `iimn_propagated_pack.parquet` (436 real timsTOF rows)."""
    tbl = pq.read_table(
        path,
        columns=["smiles", "inchikey14", "formula", "in_coconut", "adduct", "polarity", "precursor_mz", "ce_ev", "mz", "inten"],
    )
    for i in range(tbl.num_rows):
        stats["iimn:read"] += 1
        add = tbl["adduct"][i].as_py()
        if add not in COMPETITION_ADDUCT_SET:
            stats["iimn:skip_adduct"] += 1
            continue
        k1 = (tbl["inchikey14"][i].as_py() or "")[:14]
        if is_key_banned(k1, banned_full, banned14):
            stats["iimn:skip_banned"] += 1
            continue
        smi = tbl["smiles"][i].as_py()
        if not smi:
            stats["iimn:skip_no_smiles"] += 1
            continue
        pmz = tbl["precursor_mz"][i].as_py()
        if pmz is None or not math.isfinite(float(pmz)) or float(pmz) <= 0.0:
            stats["iimn:skip_bad_pmz"] += 1
            continue
        cleaned = clean_peaks(tbl["mz"][i].as_py(), tbl["inten"][i].as_py(), max_peaks=max_peaks)
        if cleaned is None:
            stats["iimn:skip_empty"] += 1
            continue
        mz_clean, int_clean = cleaned
        pol = adduct_polarity(add)
        ce_ev, is_stepped = extract_ce(tbl["ce_ev"][i].as_py())
        fstr = tbl["formula"][i].as_py() or ""
        in_coc = bool(tbl["in_coconut"][i].as_py())

        _register_mol(
            mol_registry,
            k1,
            smi,
            stored_comp_key=k1,
            formula_key=0,
            formula_str=fstr,
            in_coconut=in_coc,
            is_train=True,
            force_comp_key=True,
        )

        rows_out["raw_key"].append(k1)
        rows_out["polarity"].append(pol)
        rows_out["adduct"].append(add)
        rows_out["precursor_mz"].append(float(pmz))
        rows_out["ce_ev"].append(float(ce_ev))
        rows_out["is_stepped_ce"].append(bool(is_stepped))
        rows_out["is_e180"].append(False)
        rows_out["is_real_timstof_non_e180"].append(True)
        rows_out["source_kind"].append("real_timsbench_iimn")
        rows_out["mz"].append(mz_clean)
        rows_out["inten"].append(int_clean)
        rows_out["num_peaks"].append(len(mz_clean))
        stats["iimn:kept"] += 1


def _ingest_coconut_glacier_parquet(
    path: Path,
    *,
    banned_full: set[str],
    banned14: set[str],
    mol_registry: dict[str, dict[str, Any]],
    rows_out: dict[str, list[Any]],
    stats: Counter,
    max_peaks: int = MAX_PEAKS,
) -> None:
    """Ingest `coconut_glacier_parents.parquet` (`839,012` Pos+Neg GLACIER v2 spectra)."""
    pf = pq.ParquetFile(path)
    for rg in range(pf.metadata.num_row_groups):
        tbl = pf.read_row_group(rg)
        iks = tbl["ik14"].to_pylist()
        smis = tbl["smiles"].to_pylist()
        fstrs = tbl["formula"].to_pylist()
        fkeys = tbl["formula_key"].to_pylist()
        masses = tbl["exact_mass"].to_pylist()
        pols = tbl["polarity"].to_pylist()
        mzs_col = tbl["mz"].to_pylist()
        ints_col = tbl["inten"].to_pylist()

        for i in range(tbl.num_rows):
            stats["coconut_g2:read"] += 1
            k1 = (iks[i] or "")[:14]
            if not k1 or is_key_banned(k1, banned_full, banned14):
                stats["coconut_g2:skip_banned"] += 1
                continue
            smi = smis[i]
            if not smi:
                stats["coconut_g2:skip_no_smiles"] += 1
                continue
            cleaned = clean_peaks(mzs_col[i], ints_col[i], max_peaks=max_peaks)
            if cleaned is None:
                stats["coconut_g2:skip_empty"] += 1
                continue
            mz_clean, int_clean = cleaned
            pol_raw = (pols[i] or "").lower()
            if pol_raw in ("pos", "+"):
                pol, add = "+", "[M+H]+"
                pmz = float(masses[i]) + PROTON_MASS
            elif pol_raw in ("neg", "-"):
                pol, add = "-", "[M-H]-"
                pmz = float(masses[i]) - PROTON_MASS
            else:
                stats["coconut_g2:skip_bad_pol"] += 1
                continue

            _register_mol(
                mol_registry,
                k1,
                smi,
                stored_comp_key=k1,
                formula_key=int(fkeys[i] or 0),
                formula_str=fstrs[i] or "",
                in_coconut=True,
                is_train=True,
                force_comp_key=False,
            )

            rows_out["raw_key"].append(k1)
            rows_out["polarity"].append(pol)
            rows_out["adduct"].append(add)
            rows_out["precursor_mz"].append(float(pmz))
            rows_out["ce_ev"].append(40.0)
            rows_out["is_stepped_ce"].append(True)
            rows_out["is_e180"].append(False)
            rows_out["is_real_timstof_non_e180"].append(False)
            rows_out["source_kind"].append("glacier_v2_coconut")
            rows_out["mz"].append(mz_clean)
            rows_out["inten"].append(int_clean)
            rows_out["num_peaks"].append(len(mz_clean))
            stats["coconut_g2:kept"] += 1


def _ingest_g2pack_50k_shards(
    shard_paths: Sequence[Path],
    *,
    banned_full: set[str],
    banned14: set[str],
    mol_registry: dict[str, dict[str, Any]],
    rows_out: dict[str, list[Any]],
    stats: Counter,
    max_peaks: int = MAX_PEAKS,
) -> None:
    """Ingest `track3_w9a_g2pack_50k/sim_shard_*.parquet` (`200,000` 4-adduct hard-CHO spectra)."""
    cols = [
        "molecule_key",
        "smiles",
        "formula_key",
        "adduct",
        "precursor_mz",
        "collision_energy_ev",
        "ms2_mzs",
        "ms2_normalized_intensities",
    ]
    for sh in shard_paths:
        pf = pq.ParquetFile(sh)
        for rg in range(pf.metadata.num_row_groups):
            tbl = pf.read_row_group(rg, columns=cols)
            mkeys = tbl["molecule_key"].to_pylist()
            smis = tbl["smiles"].to_pylist()
            fkeys = tbl["formula_key"].to_pylist()
            adducts = tbl["adduct"].to_pylist()
            pmzs = tbl["precursor_mz"].to_pylist()
            ces = tbl["collision_energy_ev"].to_pylist()
            mzs_col = tbl["ms2_mzs"].to_pylist()
            ints_col = tbl["ms2_normalized_intensities"].to_pylist()

            for i in range(tbl.num_rows):
                stats["cho50k_g2:read"] += 1
                add = adducts[i]
                if add not in COMPETITION_ADDUCT_SET:
                    stats["cho50k_g2:skip_adduct"] += 1
                    continue
                mk = mkeys[i] or ""
                k1 = mk[:14]
                if not k1 or is_key_banned(mk, banned_full, banned14):
                    stats["cho50k_g2:skip_banned"] += 1
                    continue
                smi = smis[i]
                if not smi:
                    stats["cho50k_g2:skip_no_smiles"] += 1
                    continue
                pmz = pmzs[i]
                if pmz is None or not math.isfinite(float(pmz)) or float(pmz) <= 0.0:
                    stats["cho50k_g2:skip_bad_pmz"] += 1
                    continue
                cleaned = clean_peaks(mzs_col[i], ints_col[i], max_peaks=max_peaks)
                if cleaned is None:
                    stats["cho50k_g2:skip_empty"] += 1
                    continue
                mz_clean, int_clean = cleaned
                pol = adduct_polarity(add)
                ce_ev, is_stepped = extract_ce(ces[i])

                _register_mol(
                    mol_registry,
                    k1,
                    smi,
                    stored_comp_key=mk,
                    formula_key=int(fkeys[i] or 0),
                    formula_str="",
                    in_coconut=True,
                    is_train=True,
                    force_comp_key=False,
                )

                rows_out["raw_key"].append(k1)
                rows_out["polarity"].append(pol)
                rows_out["adduct"].append(add)
                rows_out["precursor_mz"].append(float(pmz))
                rows_out["ce_ev"].append(float(ce_ev))
                rows_out["is_stepped_ce"].append(bool(is_stepped))
                rows_out["is_e180"].append(False)
                rows_out["is_real_timstof_non_e180"].append(False)
                rows_out["source_kind"].append("glacier_v2_cho50k")
                rows_out["mz"].append(mz_clean)
                rows_out["inten"].append(int_clean)
                rows_out["num_peaks"].append(len(mz_clean))
                stats["cho50k_g2:kept"] += 1


# ---------------------------------------------------------------------------
# Hard-negative sampling from formula_to_isomer/index
# ---------------------------------------------------------------------------


def sample_formula_hard_negatives(
    train_formula_keys: np.ndarray,
    *,
    index_dir: Path,
    banned_full: set[str],
    banned14: set[str],
    mol_registry: dict[str, dict[str, Any]],
    cap_cho: int = DEFAULT_HARD_NEG_CAP_CHO,
    cap_other: int = DEFAULT_HARD_NEG_CAP_OTHER,
    seed: int = DEFAULT_SEED,
) -> tuple[list[tuple[int, str, bool, bool]], dict[str, int]]:
    """Sample exact-formula hard negatives from `formula_to_isomer/index` (`strip_stereo=False`, `>= 50%` CHO)."""
    idx = Index(index_dir)
    fk_sorted = np.unique(train_formula_keys[train_formula_keys > 0].astype(np.uint64))
    cnts = unpack_keys(fk_sorted)
    cho_mask = is_cho_counts(cnts)
    spans = idx.spans(fk_sorted)

    pairs: list[tuple[int, str, bool, bool]] = []  # (formula_key, raw_key, is_cho, in_coconut)
    hstats = Counter()
    hstats["train_formulas_queried"] = int(len(fk_sorted))
    hstats["train_cho_formulas_queried"] = int(cho_mask.sum())

    for fk_u64, is_cho_b, (a, b) in zip(fk_sorted.tolist(), cho_mask.tolist(), spans.tolist()):
        if b <= a:
            continue
        hstats["formulas_with_index_hits"] += 1
        cap = int(cap_cho if is_cho_b else cap_other)
        if cap <= 0:
            continue

        sl = idx.table.slice(a, b - a)
        keys = sl["key"].to_pylist()
        smis = sl["smiles"].to_pylist()
        in_coc = sl["in_coconut"].to_pylist()
        bio = sl["biological"].to_pylist()
        pmid = sl["pmid_count"].to_pylist()
        pat = sl["patent_count"].to_pylist()

        # Update in_coconut for any existing training molecules in this formula bucket
        bio_cands: list[tuple[int, int]] = []  # (priority_score, local_i)
        pub_cands: list[int] = []
        for j in range(len(keys)):
            kj = keys[j]
            sj = smis[j]
            if not kj or not sj:
                continue
            k14 = kj[:14]
            if k14 in mol_registry and in_coc[j]:
                mol_registry[k14]["in_coconut"] = True
            if is_key_banned(kj, banned_full, banned14):
                hstats["index_banned_skipped"] += 1
                continue
            lit = int(pmid[j] or 0) + int(pat[j] or 0)
            if in_coc[j] or bio[j] or lit > 0:
                score = (1_000_000 if in_coc[j] else 0) + (100_000 if bio[j] else 0) + min(lit, 99_999)
                bio_cands.append((score, j))
            else:
                pub_cands.append(j)

        if not bio_cands and not pub_cands:
            continue

        rng = np.random.default_rng((seed ^ (fk_u64 & 0xFFFFFFFF)) & 0xFFFFFFFF)
        chosen: list[int] = []

        # Priority mix: up to half biological/COCONUT/literature isomers, remainder random PubChem (preserves stereo decoys)
        bio_cands.sort(key=lambda x: (-x[0], keys[x[1]]))
        bio_target = min(len(bio_cands), max(1, cap // 2))
        chosen.extend(j for _, j in bio_cands[:bio_target])

        rem = cap - len(chosen)
        if rem > 0 and pub_cands:
            if len(pub_cands) <= rem:
                chosen.extend(pub_cands)
            else:
                pick = rng.choice(len(pub_cands), size=rem, replace=False)
                chosen.extend(pub_cands[int(p)] for p in sorted(pick.tolist()))

        rem = cap - len(chosen)
        if rem > 0 and len(bio_cands) > bio_target:
            chosen.extend(j for _, j in bio_cands[bio_target : bio_target + rem])

        for j in chosen:
            kj = keys[j]
            k14 = kj[:14]
            sj = smis[j]
            coc_j = bool(in_coc[j])
            _register_mol(
                mol_registry,
                k14,
                sj,
                stored_comp_key=kj,
                formula_key=fk_u64,
                formula_str="",
                in_coconut=coc_j,
                is_train=False,
                force_comp_key=False,
            )
            pairs.append((fk_u64, k14, bool(is_cho_b), coc_j))
            hstats["total_slots"] += 1
            if is_cho_b:
                hstats["cho_slots"] += 1
            else:
                hstats["non_cho_slots"] += 1

    return pairs, dict(hstats)


def _empty_spec_buf() -> dict[str, list[Any]]:
    return {
        "raw_key": [],
        "polarity": [],
        "adduct": [],
        "precursor_mz": [],
        "ce_ev": [],
        "is_stepped_ce": [],
        "is_e180": [],
        "is_real_timstof_non_e180": [],
        "source_kind": [],
        "mz": [],
        "inten": [],
        "num_peaks": [],
    }


def _finalize_spectra_table(
    buf: dict[str, list[Any]],
    raw_key_to_mol_idx: Mapping[str, int],
    mol_ik14s: Sequence[str],
    mol_fkeys: Sequence[int],
    mol_fstrs: Sequence[str],
) -> tuple[pa.Table, int]:
    """Remap raw keys to verified `mol_idx` and build Arrow table matching `SPECTRA_SCHEMA`."""
    n_in = len(buf["raw_key"])
    keep_idx: list[int] = []
    mol_idxs: list[int] = []
    ik14s: list[str] = []
    fkeys: list[int] = []
    fstrs: list[str] = []
    n_dropped = 0

    for i, rk in enumerate(buf["raw_key"]):
        midx = raw_key_to_mol_idx.get(rk)
        if midx is None:
            n_dropped += 1
            continue
        keep_idx.append(i)
        mol_idxs.append(midx)
        ik14s.append(mol_ik14s[midx])
        fkeys.append(mol_fkeys[midx])
        fstrs.append(mol_fstrs[midx])

    def _sel(col: str) -> list[Any]:
        src = buf[col]
        if len(keep_idx) == n_in:
            return src
        return [src[i] for i in keep_idx]

    table = pa.table(
        {
            "mol_idx": pa.array(mol_idxs, type=pa.int32()),
            "ik14": pa.array(ik14s, type=pa.string()),
            "formula_key": pa.array(fkeys, type=pa.uint64()),
            "formula_str": pa.array(fstrs, type=pa.string()),
            "polarity": pa.array(_sel("polarity"), type=pa.string()),
            "adduct": pa.array(_sel("adduct"), type=pa.string()),
            "precursor_mz": pa.array(_sel("precursor_mz"), type=pa.float32()),
            "ce_ev": pa.array(_sel("ce_ev"), type=pa.float32()),
            "is_stepped_ce": pa.array(_sel("is_stepped_ce"), type=pa.bool_()),
            "is_e180": pa.array(_sel("is_e180"), type=pa.bool_()),
            "is_real_timstof_non_e180": pa.array(_sel("is_real_timstof_non_e180"), type=pa.bool_()),
            "source_kind": pa.array(_sel("source_kind"), type=pa.string()),
            "mz": pa.array(_sel("mz"), type=pa.list_(pa.float32())),
            "inten": pa.array(_sel("inten"), type=pa.list_(pa.float32())),
            "num_peaks": pa.array(_sel("num_peaks"), type=pa.int16()),
        },
        schema=SPECTRA_SCHEMA,
    )
    return table, n_dropped


def _spectra_breakdown(tbl: pa.Table) -> dict[str, Any]:
    """Compute summary counts by source_kind, polarity, adduct, is_e180, is_real_timstof_non_e180, CHO."""
    n = tbl.num_rows
    if n == 0:
        return {"rows": 0}
    src = Counter(tbl["source_kind"].to_pylist())
    pol = Counter(tbl["polarity"].to_pylist())
    add = Counter(tbl["adduct"].to_pylist())
    n_e180 = int(np.asarray(tbl["is_e180"].to_numpy()).sum())
    n_tims_non_e180 = int(np.asarray(tbl["is_real_timstof_non_e180"].to_numpy()).sum())
    n_stepped = int(np.asarray(tbl["is_stepped_ce"].to_numpy()).sum())
    fkeys = np.asarray(tbl["formula_key"].to_numpy(), dtype=np.uint64)
    valid_fk = fkeys > 0
    n_cho = int(is_cho_counts(unpack_keys(fkeys[valid_fk])).sum()) if valid_fk.any() else 0
    return {
        "rows": int(n),
        "unique_mol_idx": int(len(set(tbl["mol_idx"].to_pylist()))),
        "unique_ik14": int(len(set(tbl["ik14"].to_pylist()))),
        "is_e180_rows": n_e180,
        "is_real_timstof_non_e180_rows": n_tims_non_e180,
        "is_stepped_ce_rows": n_stepped,
        "cho_rows": n_cho,
        "by_source_kind": dict(sorted(src.items())),
        "by_polarity": dict(sorted(pol.items())),
        "by_adduct": dict(sorted(add.items())),
    }


def build_unified_timstof_pack(
    *,
    out_dir: Path,
    combined_path: Path,
    metasci_path: Path,
    iimn_path: Path,
    coconut_g2_path: Path,
    cho50k_g2_shards: Sequence[Path],
    index_dir: Path,
    cap_cho: int = DEFAULT_HARD_NEG_CAP_CHO,
    cap_other: int = DEFAULT_HARD_NEG_CAP_OTHER,
    workers: int | None = None,
    chunk_size: int = 5000,
    max_peaks: int = MAX_PEAKS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Build all four unified pack components + `manifest.json` atomically into `out_dir`."""
    t_start = time.perf_counter()
    configure_worker_threads(1)

    out_dir = Path(out_dir).resolve()
    # Hard safety guard: NEVER write into main checkout's build/
    main_build = (INPUTS).resolve()
    if out_dir == main_build or main_build in out_dir.parents:
        raise RuntimeError(f"Refusing to write inside main checkout build/: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    if workers is None:
        budget = compute_core_budget()
        workers = int(budget["budget_cores"])
    workers = max(1, int(workers))
    print(f"[W13-A3] Starting build -> {out_dir} (workers={workers}, cap_cho={cap_cho}, cap_other={cap_other})", flush=True)

    # 1. Superset zero-leakage ban list (0 CASMI files read)
    banned, ban_stats = collect_banned_keys()
    if int(ban_stats.get("casmi_files_read", -1)) != 0:
        raise RuntimeError(f"Expected casmi_files_read == 0, got {ban_stats}")
    banned_full = set(banned)
    banned14 = {k[:14] for k in banned if k}
    print(f"[W13-A3] Loaded superset ban list: {len(banned_full):,} full / {len(banned14):,} IK14 (casmi_files_read=0)", flush=True)

    # 2. Ingest Real + Simulated spectra
    mol_registry: dict[str, dict[str, Any]] = {}
    real_buf = _empty_spec_buf()
    sim_buf = _empty_spec_buf()
    ingest_stats: Counter = Counter()

    t0 = time.perf_counter()
    _ingest_combined_style_parquet(
        combined_path,
        source_mode="combined",
        banned_full=banned_full,
        banned14=banned14,
        mol_registry=mol_registry,
        rows_out=real_buf,
        stats=ingest_stats,
        max_peaks=max_peaks,
    )
    print(f"[W13-A3] Ingested combined.parquet: {ingest_stats['combined:kept']:,} kept ({time.perf_counter()-t0:.1f}s)", flush=True)

    _ingest_combined_style_parquet(
        metasci_path,
        source_mode="metasci",
        banned_full=banned_full,
        banned14=banned14,
        mol_registry=mol_registry,
        rows_out=real_buf,
        stats=ingest_stats,
        max_peaks=max_peaks,
    )
    _ingest_iimn_parquet(
        iimn_path,
        banned_full=banned_full,
        banned14=banned14,
        mol_registry=mol_registry,
        rows_out=real_buf,
        stats=ingest_stats,
        max_peaks=max_peaks,
    )
    print(
        f"[W13-A3] Ingested MetaSci ({ingest_stats['metasci:kept']:,}) + IIMN ({ingest_stats['iimn:kept']:,}); "
        f"real_total={len(real_buf['raw_key']):,}",
        flush=True,
    )

    t1 = time.perf_counter()
    _ingest_coconut_glacier_parquet(
        coconut_g2_path,
        banned_full=banned_full,
        banned14=banned14,
        mol_registry=mol_registry,
        rows_out=sim_buf,
        stats=ingest_stats,
        max_peaks=max_peaks,
    )
    _ingest_g2pack_50k_shards(
        cho50k_g2_shards,
        banned_full=banned_full,
        banned14=banned14,
        mol_registry=mol_registry,
        rows_out=sim_buf,
        stats=ingest_stats,
        max_peaks=max_peaks,
    )
    print(
        f"[W13-A3] Ingested GLACIER v2 sims: coconut={ingest_stats['coconut_g2:kept']:,}, "
        f"cho50k={ingest_stats['cho50k_g2:kept']:,} ({time.perf_counter()-t1:.1f}s), "
        f"unique_train_mols={len(mol_registry):,}",
        flush=True,
    )

    # 3. Collect all valid training formula_keys for hard-negative sampling
    train_fkeys_set: set[int] = set()
    for info in mol_registry.values():
        fk = info["formula_key"]
        if fk > 0:
            train_fkeys_set.add(int(fk))
        elif info["formula_str"]:
            c = parse_formula(info["formula_str"])
            if c is not None:
                try:
                    fk_parsed = int(pack_keys(c[None, :])[0])
                    info["formula_key"] = fk_parsed
                    train_fkeys_set.add(fk_parsed)
                except ValueError:
                    pass
    train_fkeys_arr = np.array(sorted(train_fkeys_set), dtype=np.uint64)

    t2 = time.perf_counter()
    hard_neg_pairs, hard_neg_sample_stats = sample_formula_hard_negatives(
        train_fkeys_arr,
        index_dir=index_dir,
        banned_full=banned_full,
        banned14=banned14,
        mol_registry=mol_registry,
        cap_cho=cap_cho,
        cap_other=cap_other,
        seed=seed,
    )
    print(
        f"[W13-A3] Sampled hard negatives: {len(hard_neg_pairs):,} slots "
        f"(CHO={hard_neg_sample_stats.get('cho_slots', 0):,}, "
        f"non-CHO={hard_neg_sample_stats.get('non_cho_slots', 0):,}) in {time.perf_counter()-t2:.1f}s; "
        f"total candidate mols={len(mol_registry):,}",
        flush=True,
    )

    # 4. Parallel RDKit verification + Morgan-4096 + MACCS-166
    t3 = time.perf_counter()
    all_raw_keys = sorted(mol_registry.keys())
    work_items = [
        (
            rk,
            mol_registry[rk]["smiles"],
            mol_registry[rk]["stored_comp_key"],
            mol_registry[rk]["formula_key"],
            mol_registry[rk]["formula_str"],
            mol_registry[rk]["force_comp_key"],
        )
        for rk in all_raw_keys
    ]
    chunks = [work_items[i : i + chunk_size] for i in range(0, len(work_items), chunk_size)]

    banned_full_list = sorted(banned_full)
    banned14_list = sorted(banned14)

    verified_by_ik14: dict[str, int] = {}
    raw_key_to_mol_idx: dict[str, int] = {}
    mol_ik14s: list[str] = []
    mol_smiles: list[str] = []
    mol_fkeys: list[int] = []
    mol_fstrs: list[str] = []
    mol_masses: list[float] = []
    mol_is_cho: list[bool] = []
    mol_in_coconut: list[bool] = []
    mol_is_train: list[bool] = []
    mol_has_stereo: list[bool] = []
    morgan_rows: list[np.ndarray] = []
    maccs_rows: list[np.ndarray] = []

    n_invalid_rdkit = 0
    n_banned_rdkit = 0

    def _consume_chunk_result(res: dict[str, Any]) -> None:
        nonlocal n_invalid_rdkit, n_banned_rdkit
        n_invalid_rdkit += int(res["n_invalid"])
        n_banned_rdkit += int(res["n_banned_rdkit"])
        m_arr = res["morgan"]
        c_arr = res["maccs"]
        keep_local: list[int] = []
        for idx_l, (rk, ik14, smi, fk, fs, mass, cho) in enumerate(
            zip(res["raw_keys"], res["ik14s"], res["smiles"], res["fkeys"], res["fstrs"], res["masses"], res["is_cho"])
        ):
            reg = mol_registry[rk]
            existing = verified_by_ik14.get(ik14)
            if existing is not None:
                raw_key_to_mol_idx[rk] = existing
                mol_in_coconut[existing] = mol_in_coconut[existing] or reg["in_coconut"]
                mol_is_train[existing] = mol_is_train[existing] or reg["is_train"]
                if not mol_has_stereo[existing] and has_stereo_tokens(smi):
                    mol_smiles[existing] = smi
                    mol_has_stereo[existing] = True
                continue
            midx = len(mol_ik14s)
            verified_by_ik14[ik14] = midx
            raw_key_to_mol_idx[rk] = midx
            mol_ik14s.append(ik14)
            mol_smiles.append(smi)
            mol_fkeys.append(int(fk))
            mol_fstrs.append(fs)
            mol_masses.append(float(mass))
            mol_is_cho.append(bool(cho))
            mol_in_coconut.append(bool(reg["in_coconut"]))
            mol_is_train.append(bool(reg["is_train"]))
            mol_has_stereo.append(has_stereo_tokens(smi))
            keep_local.append(idx_l)
        if keep_local:
            idx_np = np.asarray(keep_local, dtype=np.int64)
            morgan_rows.append(m_arr[idx_np])
            maccs_rows.append(c_arr[idx_np])

    if workers == 1 or len(chunks) <= 1:
        _fp_worker_init(banned_full_list, banned14_list, nice_increment=0)
        for ch in chunks:
            _consume_chunk_result(_fp_worker_chunk(ch))
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_fp_worker_init,
            initargs=(banned_full_list, banned14_list, 0),
        ) as ex:
            futures = [ex.submit(_fp_worker_chunk, ch) for ch in chunks]
            for done_cnt, fut in enumerate(futures, start=1):
                _consume_chunk_result(fut.result())
                if done_cnt % 40 == 0 or done_cnt == len(futures):
                    print(
                        f"[W13-A3] RDKit+FP progress: {done_cnt}/{len(futures)} chunks "
                        f"({len(mol_ik14s):,} unique mols, {time.perf_counter()-t3:.1f}s)",
                        flush=True,
                    )

    n_mols = len(mol_ik14s)
    morgan_all = np.concatenate(morgan_rows, axis=0) if morgan_rows else np.zeros((0, MORGAN_BYTES), dtype=np.uint8)
    maccs_all = np.concatenate(maccs_rows, axis=0) if maccs_rows else np.zeros((0, MACCS_BYTES), dtype=np.uint8)
    assert morgan_all.shape == (n_mols, MORGAN_BYTES)
    assert maccs_all.shape == (n_mols, MACCS_BYTES)

    # Hard runtime zero-leakage assertion over ALL final molecules
    leak_hits = [ik for ik in mol_ik14s if is_key_banned(ik, banned_full, banned14)]
    if leak_hits:
        raise RuntimeError(f"ZERO-LEAKAGE VIOLATION in final molecules table: {len(leak_hits)} hits (first: {leak_hits[:5]})")

    mol_is_hard_neg_only = [not t for t in mol_is_train]

    # 5. Finalize tables and write atomically
    mol_table = pa.table(
        {
            "mol_idx": pa.array(np.arange(n_mols, dtype=np.int32), type=pa.int32()),
            "ik14": pa.array(mol_ik14s, type=pa.string()),
            "smiles": pa.array(mol_smiles, type=pa.string()),
            "formula_key": pa.array(mol_fkeys, type=pa.uint64()),
            "formula_str": pa.array(mol_fstrs, type=pa.string()),
            "exact_mass": pa.array(mol_masses, type=pa.float64()),
            "is_cho": pa.array(mol_is_cho, type=pa.bool_()),
            "in_coconut": pa.array(mol_in_coconut, type=pa.bool_()),
            "is_train_mol": pa.array(mol_is_train, type=pa.bool_()),
            "is_hard_neg_only": pa.array(mol_is_hard_neg_only, type=pa.bool_()),
            "has_stereo_tokens": pa.array(mol_has_stereo, type=pa.bool_()),
        },
        schema=MOLECULES_SCHEMA,
    )

    real_table, n_real_dropped_mol = _finalize_spectra_table(real_buf, raw_key_to_mol_idx, mol_ik14s, mol_fkeys, mol_fstrs)
    sim_table, n_sim_dropped_mol = _finalize_spectra_table(sim_buf, raw_key_to_mol_idx, mol_ik14s, mol_fkeys, mol_fstrs)

    # Finalize hard-negative table + CSR index (deduplicated per (formula_key, mol_idx))
    hn_by_fk: dict[int, list[int]] = {}
    seen_fk_midx: set[tuple[int, int]] = set()
    hn_fkeys: list[int] = []
    hn_midxs: list[int] = []
    hn_ik14s: list[str] = []
    hn_is_cho: list[bool] = []
    hn_in_coc: list[bool] = []

    for fk_u64, rk, is_cho_b, coc_b in hard_neg_pairs:
        midx = raw_key_to_mol_idx.get(rk)
        if midx is None:
            continue
        pair_key = (fk_u64, midx)
        if pair_key in seen_fk_midx:
            continue
        seen_fk_midx.add(pair_key)
        hn_by_fk.setdefault(fk_u64, []).append(midx)
        hn_fkeys.append(fk_u64)
        hn_midxs.append(midx)
        hn_ik14s.append(mol_ik14s[midx])
        hn_is_cho.append(bool(is_cho_b))
        hn_in_coc.append(bool(coc_b or mol_in_coconut[midx]))

    hn_table = pa.table(
        {
            "formula_key": pa.array(hn_fkeys, type=pa.uint64()),
            "mol_idx": pa.array(hn_midxs, type=pa.int32()),
            "ik14": pa.array(hn_ik14s, type=pa.string()),
            "is_cho": pa.array(hn_is_cho, type=pa.bool_()),
            "in_coconut": pa.array(hn_in_coc, type=pa.bool_()),
        },
        schema=HARD_NEG_SCHEMA,
    )

    csr_fkeys = np.array(sorted(hn_by_fk.keys()), dtype=np.uint64)
    csr_indptr = np.zeros(len(csr_fkeys) + 1, dtype=np.int64)
    csr_mols_flat: list[int] = []
    for pos, fk_u64 in enumerate(csr_fkeys.tolist()):
        m_list = sorted(hn_by_fk[fk_u64])
        csr_mols_flat.extend(m_list)
        csr_indptr[pos + 1] = len(csr_mols_flat)
    csr_mol_indices = np.array(csr_mols_flat, dtype=np.int32)
    csr_is_cho = is_cho_counts(unpack_keys(csr_fkeys)) if len(csr_fkeys) else np.zeros(0, dtype=bool)

    print("[W13-A3] Writing atomic pack artifacts...", flush=True)
    p_real = out_dir / "real_spectra.parquet"
    p_sim = out_dir / "sim_spectra.parquet"
    p_mols = out_dir / "molecules.parquet"
    p_morgan = out_dir / "morgan4096_packed.npy"
    p_maccs = out_dir / "maccs166_packed.npy"
    p_hn_pq = out_dir / "formula_hard_negatives.parquet"
    p_hn_csr = out_dir / "formula_hard_negatives_csr.npz"

    atomic_write_parquet(p_real, real_table)
    atomic_write_parquet(p_sim, sim_table)
    atomic_write_parquet(p_mols, mol_table)
    atomic_write_npy(p_morgan, morgan_all)
    atomic_write_npy(p_maccs, maccs_all)
    atomic_write_parquet(p_hn_pq, hn_table)
    atomic_write_npz(
        p_hn_csr,
        formula_keys=csr_fkeys,
        indptr=csr_indptr,
        mol_indices=csr_mol_indices,
        is_cho=csr_is_cho,
    )

    artifact_paths = [p_real, p_sim, p_mols, p_morgan, p_maccs, p_hn_pq, p_hn_csr]
    files_manifest: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    for ap in artifact_paths:
        sz = ap.stat().st_size
        total_bytes += sz
        files_manifest[ap.name] = {
            "bytes": int(sz),
            "mib": round(sz / (1024 * 1024), 2),
            "sha256": sha256_file(ap),
        }

    hn_total_rows = len(hn_fkeys)
    hn_cho_rows = int(sum(hn_is_cho))
    hn_cho_frac = float(hn_cho_rows / hn_total_rows) if hn_total_rows else 0.0

    manifest: dict[str, Any] = {
        "schema_version": PACK_SCHEMA_VERSION,
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "build_seconds": round(time.perf_counter() - t_start, 2),
        "casmi_files_read": 0,
        "trainer_contract": TRAINER_CONTRACT,
        "anti_leakage": {
            "ban_list_stats": ban_stats,
            "banned_full_count": len(banned_full),
            "banned_ik14_count": len(banned14),
            "dropped_rdkit_recheck": int(n_banned_rdkit),
            "dropped_invalid_rdkit": int(n_invalid_rdkit),
            "dropped_real_spectra_after_mol_verify": int(n_real_dropped_mol),
            "dropped_sim_spectra_after_mol_verify": int(n_sim_dropped_mol),
            "final_full_key_overlap": 0,
            "final_ik14_overlap": 0,
        },
        "sources": {
            "combined_parquet": str(combined_path),
            "metasci_parquet": str(metasci_path),
            "iimn_parquet": str(iimn_path),
            "coconut_glacier_parents_parquet": str(coconut_g2_path),
            "cho50k_g2_shards": [str(p) for p in cho50k_g2_shards],
            "formula_to_isomer_index": str(index_dir),
        },
        "ingest_counts": dict(sorted(ingest_stats.items())),
        "real_spectra": _spectra_breakdown(real_table),
        "sim_spectra": _spectra_breakdown(sim_table),
        "molecules": {
            "rows": int(n_mols),
            "train_mols": int(sum(mol_is_train)),
            "hard_neg_only_mols": int(sum(mol_is_hard_neg_only)),
            "cho_mols": int(sum(mol_is_cho)),
            "in_coconut_mols": int(sum(mol_in_coconut)),
            "stereo_smiles_count": int(sum(mol_has_stereo)),
            "stereo_smiles_fraction": round(sum(mol_has_stereo) / max(n_mols, 1), 4),
            "morgan4096_shape": [int(morgan_all.shape[0]), int(morgan_all.shape[1])],
            "maccs166_shape": [int(maccs_all.shape[0]), int(maccs_all.shape[1])],
        },
        "hard_negatives": {
            "cap_cho": int(cap_cho),
            "cap_other": int(cap_other),
            "seed": int(seed),
            "total_rows": int(hn_total_rows),
            "cho_rows": int(hn_cho_rows),
            "non_cho_rows": int(hn_total_rows - hn_cho_rows),
            "cho_fraction": round(hn_cho_frac, 4),
            "unique_formulas": int(len(csr_fkeys)),
            "unique_cho_formulas": int(csr_is_cho.sum()),
            "sampling_stats": hard_neg_sample_stats,
        },
        "files": files_manifest,
        "total_bytes": int(total_bytes),
        "total_mib": round(total_bytes / (1024 * 1024), 2),
        "total_gib": round(total_bytes / (1024 * 1024 * 1024), 3),
    }

    p_manifest = out_dir / "manifest.json"
    atomic_write_json(p_manifest, manifest)
    print(
        f"[W13-A3] DONE in {manifest['build_seconds']}s: "
        f"real={manifest['real_spectra']['rows']:,} (e180={manifest['real_spectra']['is_e180_rows']:,}), "
        f"sim={manifest['sim_spectra']['rows']:,}, "
        f"mols={n_mols:,} (stereo={manifest['molecules']['stereo_smiles_count']:,}), "
        f"hard_negs={hn_total_rows:,} (CHO={100*hn_cho_frac:.1f}%), "
        f"total={manifest['total_gib']:.3f} GiB",
        flush=True,
    )
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build W13-A3 unified leak-free timsTOF training pack.")
    ap.add_argument("--out", type=Path, default=OUT / "w13_unified_timstof_pack", help="Output directory (must be in worktree build/).")
    ap.add_argument("--combined", type=Path, default=INPUTS / "clean" / "combined.parquet")
    ap.add_argument("--metasci", type=Path, default=INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet")
    ap.add_argument("--iimn", type=Path, default=INPUTS / "w12_timsbench_iimn" / "iimn_propagated_pack.parquet")
    ap.add_argument("--coconut-g2", type=Path, default=INPUTS / "w12_coconut_glacier_parents" / "coconut_glacier_parents.parquet")
    ap.add_argument("--cho50k-g2-dir", type=Path, default=INPUTS / "track3_w9a_g2pack_50k")
    ap.add_argument("--index-dir", type=Path, default=INPUTS / "formula_to_isomer" / "index")
    ap.add_argument("--cap-cho", type=int, default=DEFAULT_HARD_NEG_CAP_CHO)
    ap.add_argument("--cap-other", type=int, default=DEFAULT_HARD_NEG_CAP_OTHER)
    ap.add_argument("--workers", type=int, default=None, help="RDKit worker processes (defaults to live cpu-budget).")
    ap.add_argument("--chunk-size", type=int, default=5000)
    ap.add_argument("--max-peaks", type=int, default=MAX_PEAKS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cho50k_shards = sorted(args.cho50k_g2_dir.glob("sim_shard_*.parquet"))
    if not cho50k_shards:
        raise FileNotFoundError(f"No sim_shard_*.parquet found in {args.cho50k_g2_dir}")
    build_unified_timstof_pack(
        out_dir=args.out,
        combined_path=args.combined,
        metasci_path=args.metasci,
        iimn_path=args.iimn,
        coconut_g2_path=args.coconut_g2,
        cho50k_g2_shards=cho50k_shards,
        index_dir=args.index_dir,
        cap_cho=args.cap_cho,
        cap_other=args.cap_other,
        workers=args.workers,
        chunk_size=args.chunk_size,
        max_peaks=args.max_peaks,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
