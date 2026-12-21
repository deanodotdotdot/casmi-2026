"""Stereo-stripped 5,286-bit molecular fingerprint targets for W13-C1 Head 1 (PG-03 locked spec).

Strict bit layout (5,286 bits total):
  - `[0 : 4096]`     Morgan-4096 (radius=2, includeChirality=False, countSimulation=False)
  - `[4096 : 4262]`  MACCS-166 (RDKit 1-indexed keys 1..166, excluding always-zero bit 0)
  - `[4262 : 5286]`  Morgan-1024 (radius=3, includeChirality=False, countSimulation=False)

Why this ordering:
  - `W13-B` (`MS-BART`) slices `[:4096]` cleanly for its Morgan-4096 conditioning.
  - `[:4262]` matches `w13_unified_timstof_pack/{morgan4096_packed.npy, maccs166_packed.npy}` bit-for-bit.
  - Appending `Morgan-1024 (r=3)` eliminates 80.2% of exact bit collisions overall and 100.0%
    on `enveda_0_4` (PG-03 verified).

Every molecule is explicitly stereo-stripped (`Chem.RemoveStereochemistry`) before featurization.
Zero imports from `pipeline.results.*` or `legacy-pipeline/`.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

MORGAN_R2_BITS: int = 4096
MACCS_BITS: int = 166
MORGAN_R3_BITS: int = 1024
STANDARD_4262_BITS: int = MORGAN_R2_BITS + MACCS_BITS
FP_TOTAL_BITS: int = MORGAN_R2_BITS + MACCS_BITS + MORGAN_R3_BITS
assert FP_TOTAL_BITS == 5286

FP_LAYOUT: tuple[dict[str, object], ...] = (
    {"name": "morgan4096_r2", "start": 0, "end": 4096, "bits": 4096},
    {"name": "maccs166", "start": 4096, "end": 4262, "bits": 166},
    {"name": "morgan1024_r3", "start": 4262, "end": 5286, "bits": 1024},
)

_MORGAN_R2_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=MORGAN_R2_BITS, includeChirality=False, countSimulation=False
)
_MORGAN_R3_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=3, fpSize=MORGAN_R3_BITS, includeChirality=False, countSimulation=False
)


def mol_from_smiles_stereo_free(smiles: str) -> Chem.Mol | None:
    """Parse SMILES and strip stereochemistry."""
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return mol


def compute_morgan_r3_1024(mol_or_smiles: Chem.Mol | str) -> np.ndarray:
    """Compute stereo-stripped Morgan-1024 (r=3) as uint8 array of shape `(1024,)` with values in `{0, 1}`."""
    if isinstance(mol_or_smiles, str):
        mol = mol_from_smiles_stereo_free(mol_or_smiles)
        if mol is None:
            return np.zeros(MORGAN_R3_BITS, dtype=np.uint8)
    else:
        mol = Chem.Mol(mol_or_smiles)
        Chem.RemoveStereochemistry(mol)
    return _MORGAN_R3_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8, copy=False)


def compute_fp_5286(mol_or_smiles: Chem.Mol | str) -> np.ndarray:
    """Compute locked 5,286-bit stereo-stripped FP `[Morgan-4096 r=2 | MACCS-166 | Morgan-1024 r=3]`."""
    if isinstance(mol_or_smiles, str):
        mol = mol_from_smiles_stereo_free(mol_or_smiles)
        if mol is None:
            return np.zeros(FP_TOTAL_BITS, dtype=np.uint8)
    else:
        mol = Chem.Mol(mol_or_smiles)
        Chem.RemoveStereochemistry(mol)
    morgan_r2 = _MORGAN_R2_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8, copy=False)
    maccs_full = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8)
    maccs = maccs_full[1:167]
    morgan_r3 = _MORGAN_R3_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8, copy=False)
    return np.concatenate([morgan_r2, maccs, morgan_r3], axis=0)


def compute_fp_5286_batch(smiles_list: Sequence[str], *, n_threads: int | None = None) -> np.ndarray:
    """Compute `(N, 5286)` uint8 FP matrix for a sequence of SMILES (accelerated by `pipeline.fast_chem` when available)."""
    n = len(smiles_list)
    if n == 0:
        return np.zeros((0, FP_TOTAL_BITS), dtype=np.uint8)
    try:
        from pipeline import fast_chem

        if fast_chem.is_available():
            packed, ok = fast_chem.batch_fp5286(smiles_list, n_threads=n_threads)
            out = unpack_bits_5286(packed)
            if not bool(ok.all()):
                out[~ok] = 0
            return out
    except Exception:  # noqa: BLE001
        pass
    out = np.zeros((n, FP_TOTAL_BITS), dtype=np.uint8)
    for i, smi in enumerate(smiles_list):
        out[i] = compute_fp_5286(smi)
    return out


def unpack_pack_fp_4262(
    morgan4096_packed_row: np.ndarray,
    maccs166_packed_row: np.ndarray,
) -> np.ndarray:
    """Unpack a row from `w13_unified_timstof_pack` (`(512,)` + `(21,)` uint8, `bitorder='big'`) into `(4262,)` uint8."""
    m_bits = np.unpackbits(np.asarray(morgan4096_packed_row, dtype=np.uint8), bitorder="big")[:MORGAN_R2_BITS]
    maccs_bits = np.unpackbits(np.asarray(maccs166_packed_row, dtype=np.uint8), bitorder="big")[:MACCS_BITS]
    return np.concatenate([m_bits, maccs_bits], axis=0)


def combine_pack_4262_with_r3(
    morgan4096_packed_row: np.ndarray,
    maccs166_packed_row: np.ndarray,
    smiles_or_r3_packed: str | np.ndarray,
) -> np.ndarray:
    """Combine precomputed pack `4,262` bits with `Morgan-1024 (r=3)` into `(5286,)` uint8."""
    base = unpack_pack_fp_4262(morgan4096_packed_row, maccs166_packed_row)
    if isinstance(smiles_or_r3_packed, str):
        r3 = compute_morgan_r3_1024(smiles_or_r3_packed)
    else:
        arr = np.asarray(smiles_or_r3_packed, dtype=np.uint8)
        if arr.shape == (MORGAN_R3_BITS,):
            r3 = arr
        else:
            r3 = np.unpackbits(arr, bitorder="little")[:MORGAN_R3_BITS]
    return np.concatenate([base, r3], axis=0)


def pack_bits_5286(bits: np.ndarray) -> np.ndarray:
    """Pack `(..., 5286)` uint8 bits into `(..., 661)` uint8 (`bitorder='little'`)."""
    arr = np.asarray(bits, dtype=np.uint8)
    if arr.shape[-1] != FP_TOTAL_BITS:
        raise ValueError(f"Expected last dim {FP_TOTAL_BITS}, got {arr.shape[-1]}")
    return np.packbits(arr, axis=-1, bitorder="little")


def unpack_bits_5286(packed: np.ndarray) -> np.ndarray:
    """Unpack `(..., 661)` uint8 packed array into `(..., 5286)` uint8."""
    arr = np.asarray(packed, dtype=np.uint8)
    return np.unpackbits(arr, axis=-1, bitorder="little")[..., :FP_TOTAL_BITS]


def tanimoto_metrics_np(
    probs: np.ndarray,
    targets: np.ndarray,
    thresholds: Sequence[float] = (0.35, 0.50),
) -> dict[str, float]:
    """Compute mean soft Tanimoto and binary Tanimoto at specified thresholds."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    inter_s = (p * y).sum(axis=-1)
    denom_s = np.maximum(p.sum(axis=-1) + y.sum(axis=-1) - inter_s, 1e-12)
    out: dict[str, float] = {
        "soft_tanimoto_mean": float((inter_s / denom_s).mean()),
        "soft_tanimoto_median": float(np.median(inter_s / denom_s)),
    }
    for tau in thresholds:
        pb = (p >= float(tau)).astype(np.float64)
        inter_b = (pb * y).sum(axis=-1)
        denom_b = np.maximum(pb.sum(axis=-1) + y.sum(axis=-1) - inter_b, 1e-12)
        bt = inter_b / denom_b
        key = f"{int(round(tau * 100)):02d}"
        out[f"bin_tanimoto_at_{key}_mean"] = float(bt.mean())
        out[f"bin_tanimoto_at_{key}_median"] = float(np.median(bt))
        out[f"frac_ge_050_at_{key}"] = float((bt >= 0.50).mean())
    return out
