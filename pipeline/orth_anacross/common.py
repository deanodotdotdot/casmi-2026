"""Shared featurization for F7-AnaCross: vocabularies, peaks, stereo-free chemistry and structural-edit features.

Everything structural is stereo-free: a SMILES is parsed, `Chem.RemoveStereochemistry` is applied, it is written as a
non-isomeric canonical SMILES and re-parsed and re-written (`strip_smiles`, idempotent). Fingerprints, element counts,
masses, Murcko scaffolds and ik14 keys are computed from that stripped SMILES only, so a stereo SMILES and its stripped
form give identical features.

Conditioning vocabularies (no instrument vocabulary: `USE_INSTRUMENT_TOKEN = False`, graveyard #66): the 10 adducts of
the M2 tokenizer plus unknown (index 0), polarity (unknown/pos/neg) and collision-energy kind (missing/single/stepped).
These are the pack_diffcross_v2 vocabularies, so its query spectra are used as stored.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Sequence

import numpy as np

USE_INSTRUMENT_TOKEN = False
MAX_Q_PEAKS = 64  # query spectra: the pack's top-64 peaks
MAX_R_PEAKS = 48  # reference relative spectra: top-48 peaks
M_REL = 8  # relatives per candidate seen by the model
N_STORE = 16  # relatives stored per pack molecule: M_REL + K_MAX - 1 (>= 15) keeps 8 after cross-slate masking
STRUCT_MIN_T = 0.35
STRUCT_WINDOW_DA = 200.0
LOSS_MIN = 17.0  # physics vector: peaks within this of the precursor m/z are left out (the analogue search's rule)
FP_BITS = 2048
FP_BYTES = FP_BITS // 8

TOKENIZER_ADDUCTS: tuple[str, ...] = (
    "[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+",
    "[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O-H]-",
)
ADDUCTS: tuple[str, ...] = ("unknown",) + TOKENIZER_ADDUCTS
POLARITIES: tuple[str, ...] = ("unknown", "pos", "neg")
CE_KINDS: tuple[str, ...] = ("missing", "single", "stepped")
CANONICAL_ADDUCT = {1: "[M+H]+", -1: "[M-H]-"}

ELEM_COLS: tuple[str, ...] = ("C", "H", "O", "N", "S", "P", "Hal")
HALOGENS = ("F", "Cl", "Br", "I")

EDIT_FEATURES: tuple[str, ...] = (
    "T_r1", "T_r2", "T_r3", "T_murcko", "dM_200", "absdM_200", "log1p_absdM_6", "dC_10", "dH_20", "dO_5", "dN_3",
    "dS_2", "dP_2", "dHal_3", "dRDBE_5", "log1p_nspec_4", "rel_is_e180", "has_rel",
)
N_EDIT = len(EDIT_FEATURES)
N_T = 4  # T_r1, T_r2, T_r3, T_murcko


# ----------------------------------------------------------------------------- conditioning


def adduct_id(adduct: Any) -> int:
    s = "" if adduct is None else str(adduct).strip()
    return ADDUCTS.index(s) if s in TOKENIZER_ADDUCTS else 0


def polarity_id(adduct: Any = None, ionization_mode: Any = None) -> int:
    s = "" if ionization_mode is None else str(ionization_mode).strip().lower()
    if s.startswith("pos") or s in ("p", "+"):
        return 1
    if s.startswith("neg") or s in ("n", "-"):
        return 2
    a = "" if adduct is None else str(adduct).strip()
    if a.endswith("+"):
        return 1
    if a.endswith("-"):
        return 2
    return 0


def _ce_values(ce_ev: Any) -> list[float]:
    if ce_ev is None:
        return []
    try:
        it = list(ce_ev) if not np.isscalar(ce_ev) else [ce_ev]
    except TypeError:
        it = [ce_ev]
    out = []
    for v in it:
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f) and f >= 0:
            out.append(f)
    return out


def ce_features(ce_ev: Any, stepped: bool | None = None) -> tuple[int, float, bool]:
    """(ce_kind id, mean collision energy in eV or 0.0, known flag)."""
    vals = _ce_values(ce_ev)
    if not vals:
        return 0, 0.0, False
    kind = 2 if (len({round(v, 1) for v in vals}) > 1 if stepped is None else bool(stepped)) else 1
    return kind, float(np.mean(vals)), True


# ----------------------------------------------------------------------------- peaks


def prep_peaks(mz: Any, inten: Any, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k peaks by intensity, intensities scaled to max 1, sorted by m/z (float32)."""
    mz = np.asarray(mz if mz is not None else [], dtype=np.float64)
    it = np.asarray(inten if inten is not None else [], dtype=np.float64)
    n = min(len(mz), len(it))
    mz, it = mz[:n], it[:n]
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz > 0)
    mz, it = mz[ok], it[ok]
    if len(it) > top_k:
        keep = np.argsort(-it, kind="stable")[:top_k]
        mz, it = mz[keep], it[keep]
    o = np.argsort(mz, kind="stable")
    mz, it = mz[o], it[o]
    if len(it):
        it = it / it.max()
    return mz.astype(np.float32), it.astype(np.float32)


def spectrum_record(mz: Any, inten: Any, prec_mz: Any, adduct: Any, ionization_mode: Any, ce_ev: Any,
                    top_k: int = MAX_Q_PEAKS) -> dict[str, Any]:
    pm, pi = prep_peaks(mz, inten, top_k)
    kind, val, known = ce_features(ce_ev)
    try:
        prec = float(prec_mz)
    except (TypeError, ValueError):
        prec = 0.0
    return {"mz": pm, "int": pi, "prec_mz": prec if math.isfinite(prec) else 0.0, "adduct": adduct_id(adduct),
            "polarity": polarity_id(adduct, ionization_mode), "ce_kind": kind, "ce_val": val, "ce_known": known}


def pack_spectra(specs: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Spectrum records -> the pack's CSR arrays (peak_ptr, peak_mz float32, peak_int float16, per-spectrum metadata)."""
    n = len(specs)
    ptr = np.zeros(n + 1, np.int64)
    for i, s in enumerate(specs):
        ptr[i + 1] = ptr[i] + len(s["mz"])
    col = lambda k, dt: np.array([s[k] for s in specs], dt)  # noqa: E731
    return {
        "peak_ptr": ptr,
        "peak_mz": np.concatenate([s["mz"] for s in specs]).astype(np.float32) if n else np.zeros(0, np.float32),
        "peak_int": np.concatenate([s["int"] for s in specs]).astype(np.float16) if n else np.zeros(0, np.float16),
        "prec_mz": col("prec_mz", np.float32), "adduct": col("adduct", np.int8), "polarity": col("polarity", np.int8),
        "ce_kind": col("ce_kind", np.int8), "ce_val": col("ce_val", np.float32), "ce_known": col("ce_known", bool),
    }


# ----------------------------------------------------------------------------- hashing


def h64(s: str) -> int:
    """Signed int64 hash of a string (ik14 identity codes, canonical candidate keys)."""
    return int.from_bytes(hashlib.sha256(str(s).encode("utf-8")).digest()[:8], "big", signed=True)


def h01(s: str) -> float:
    return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "big") / float(1 << 64)


# ----------------------------------------------------------------------------- stereo-free chemistry


def _rd():
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    return Chem


def strip_smiles(smi: Any) -> str | None:
    """Stereo-stripped canonical SMILES (RemoveStereochemistry, isomericSmiles=False, re-parsed and re-written); None
    when RDKit cannot read it. Idempotent. The F7-AnalogueDiff reference table was built with this rule."""
    Chem = _rd()
    if not isinstance(smi, str) or not smi:
        return None
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    s = Chem.MolToSmiles(m, isomericSmiles=False)
    m2 = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m2, isomericSmiles=False) if m2 is not None else s


_GENS: dict[int, Any] = {}


def _gen(radius: int):
    if radius not in _GENS:
        from rdkit.Chem import rdFingerprintGenerator

        _GENS[radius] = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=FP_BITS)
    return _GENS[radius]


def _fp(mol, radius: int) -> np.ndarray:
    return np.packbits(_gen(radius).GetFingerprintAsNumPy(mol).astype(np.uint8))


def _murcko_fp(mol) -> np.ndarray:
    from rdkit.Chem.Scaffolds import MurckoScaffold

    try:
        sc = MurckoScaffold.GetScaffoldForMol(mol)
    except Exception:  # noqa: BLE001
        sc = None
    if sc is None or sc.GetNumAtoms() == 0:
        return np.zeros(FP_BYTES, np.uint8)
    return _fp(sc, 2)


def elem_counts(mol) -> np.ndarray:
    """[C, H (total, implicit included), O, N, S, P, halogens] of a molecule (int16)."""
    out = np.zeros(len(ELEM_COLS), np.int64)
    idx = {e: i for i, e in enumerate(ELEM_COLS)}
    for a in mol.GetAtoms():
        s = a.GetSymbol()
        if s in idx:
            out[idx[s]] += 1
        elif s in HALOGENS:
            out[idx["Hal"]] += 1
        out[idx["H"]] += a.GetTotalNumHs()
    return out.astype(np.int16)


def rdbe(el: np.ndarray) -> np.ndarray:
    """Rings plus double bonds from element counts [..., 7]: C - (H + Hal) / 2 + (N + P) / 2 + 1."""
    e = np.asarray(el, np.float64)
    return e[..., 0] - (e[..., 1] + e[..., 6]) / 2.0 + (e[..., 3] + e[..., 5]) / 2.0 + 1.0


def ik14_of(mol) -> str:
    Chem = _rd()
    try:
        k = Chem.MolToInchiKey(mol)
    except Exception:  # noqa: BLE001
        k = ""
    return k[:14] if k else ""


def chem_record(smi: Any) -> dict[str, Any] | None:
    """Stereo-free chemistry of a SMILES: stripped SMILES, ik14 (of the stripped SMILES), exact mass, packed Morgan
    fingerprints of radius 1, 2 (the analogue search's fingerprint) and 3, packed Morgan r2 of the Murcko scaffold (zero
    for acyclic molecules), element counts. None when RDKit cannot read it."""
    from rdkit.Chem import Descriptors

    s = strip_smiles(smi)
    if s is None:
        return None
    Chem = _rd()
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    return {"smiles": s, "ik14": ik14_of(m), "mass": float(Descriptors.ExactMolWt(m)), "fp1": _fp(m, 1),
            "fp2": _fp(m, 2), "fp3": _fp(m, 3), "fpm": _murcko_fp(m), "elem": elem_counts(m)}


def chem_chunk(items: Sequence[str]) -> list[dict[str, Any] | None]:
    return [chem_record(s) for s in items]


def parallel_chem(
    smiles: Sequence[str],
    processes: int = 8,
    chunk: int = 2000,
    *,
    include_smiles: bool = True,
) -> list[dict[str, Any] | None]:
    from concurrent.futures import ProcessPoolExecutor

    smiles = list(smiles)
    if not smiles:
        return []
    try:
        from pipeline import fast_chem

        if fast_chem.is_available():
            nt = fast_chem.default_n_threads(processes if int(processes) > 1 else None)
            tbl = fast_chem.batch_anacross_chem(smiles, n_threads=nt)
            ok = tbl["ok"]
            mass = tbl["mass"]
            elem = tbl["elem"]
            fp1 = tbl["fp1"]
            fp2 = tbl["fp2"]
            fp3 = tbl["fp3"]
            fpm = tbl["fpm"]
            ik14 = tbl["ik14"]
            out: list[dict[str, Any] | None] = [None] * len(smiles)
            for i, smi in enumerate(smiles):
                if not ok[i]:
                    continue
                s_clean = strip_smiles(smi) if include_smiles else str(smi)
                if s_clean is None:
                    continue
                out[i] = {
                    "smiles": s_clean,
                    "ik14": ik14[i],
                    "mass": float(mass[i]),
                    "fp1": fp1[i],
                    "fp2": fp2[i],
                    "fp3": fp3[i],
                    "fpm": fpm[i],
                    "elem": elem[i],
                }
            return out
    except Exception:  # noqa: BLE001
        pass

    parts = [smiles[i:i + chunk] for i in range(0, len(smiles), chunk)]
    if processes <= 1 or len(parts) <= 1:
        return [r for p in parts for r in chem_chunk(p)]
    with ProcessPoolExecutor(processes) as ex:
        res = list(ex.map(chem_chunk, parts))
    return [r for p in res for r in p]


class ChemTable:
    """Columnar stereo-free chemistry of a list of molecules (rows in input order; unreadable rows have ok=False and
    zero fingerprints)."""

    def __init__(self, recs: Sequence[dict[str, Any] | None]) -> None:
        n = len(recs)
        self.ok = np.array([r is not None for r in recs], bool)
        self.smiles = np.array([r["smiles"] if r else None for r in recs], dtype=object)
        self.ik14 = np.array([r["ik14"] if r else "" for r in recs], dtype=object)
        self.mass = np.array([r["mass"] if r else np.nan for r in recs], np.float64)
        self.elem = np.zeros((n, len(ELEM_COLS)), np.int16)
        self.fp = {k: np.zeros((n, FP_BYTES), np.uint8) for k in ("fp1", "fp2", "fp3", "fpm")}
        for i, r in enumerate(recs):
            if r is None:
                continue
            self.elem[i] = r["elem"]
            for k in self.fp:
                self.fp[k][i] = r[k]

    def __len__(self) -> int:
        return len(self.ok)


def tanimoto_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise Tanimoto of packed uint8 fingerprints a[i] vs b[i] (both zero -> 0)."""
    a = np.asarray(a, np.uint8)
    b = np.asarray(b, np.uint8)
    inter = np.bitwise_count(a & b).sum(-1, dtype=np.int64)
    union = np.bitwise_count(a | b).sum(-1, dtype=np.int64)
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)


def pair_tanimotos(cand: ChemTable, ci: np.ndarray, rel: ChemTable, ri: np.ndarray, chunk: int = 200_000) -> np.ndarray:
    """[n, 4] (T_r1, T_r2, T_r3, T_murcko) of candidate rows ci vs relative rows ri."""
    ci = np.asarray(ci, np.int64)
    ri = np.asarray(ri, np.int64)
    out = np.zeros((len(ci), N_T), np.float32)
    for s in range(0, len(ci), chunk):
        a, b = ci[s:s + chunk], ri[s:s + chunk]
        for j, k in enumerate(("fp1", "fp2", "fp3", "fpm")):
            out[s:s + chunk, j] = tanimoto_rows(cand.fp[k][a], rel.fp[k][b])
    return out


def edit_features(T4: np.ndarray, c_mass: np.ndarray, c_elem: np.ndarray, r_mass: np.ndarray, r_elem: np.ndarray,
                  n_spec: np.ndarray, is_e180: np.ndarray, has: np.ndarray) -> np.ndarray:
    """The stereo-free structural-edit features [..., N_EDIT] of (candidate, relative) pairs (zero where has is
    False). dX = candidate - relative."""
    has = np.asarray(has, bool)
    dM = np.asarray(c_mass, np.float64) - np.asarray(r_mass, np.float64)
    dE = np.asarray(c_elem, np.float64) - np.asarray(r_elem, np.float64)
    drdbe = rdbe(c_elem) - rdbe(r_elem)
    a = np.abs(dM)
    f = np.concatenate([
        np.asarray(T4, np.float64),
        np.stack([dM / 200.0, a / 200.0, np.log1p(a) / 6.0, dE[..., 0] / 10.0, dE[..., 1] / 20.0, dE[..., 2] / 5.0,
                  dE[..., 3] / 3.0, dE[..., 4] / 2.0, dE[..., 5] / 2.0, dE[..., 6] / 3.0, drdbe / 5.0,
                  np.log1p(np.maximum(np.asarray(n_spec, np.float64), 0)) / 4.0, np.asarray(is_e180, np.float64),
                  np.ones_like(dM)], -1),
    ], -1)
    f = np.where(has[..., None] & np.isfinite(f), f, 0.0)
    return f.astype(np.float32)
