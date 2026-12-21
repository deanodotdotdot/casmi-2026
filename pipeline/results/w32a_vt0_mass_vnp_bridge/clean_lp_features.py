"""Wave 32A Phase 2: Pure-RDKit, zero-pickle, zero-`_fast_chem_native` feature extractor
for the `Clean-LP Full` (61-feature) molecular + route plausibility prior.

Runtime guarantees:
  - Exact bit-for-bit match to the 52 pure-RDKit descriptors in `step3a_score_vt0_ens4_and_lp_feats.py`
    (22 base descriptors + 30 SMARTS patterns) plus 1 neutral mass + 8 `U3_B2_bio` route features = 61f.
  - Pure RDKit (`Chem`, `Crippen`, `rdMolDescriptors`, `rdFingerprintGenerator`) — zero
    `_fast_chem_native` dependency; bit-identical under `MASS_SPEC_DISABLE_FAST_CHEM=1`.
  - Zero `pickle` at inference time: Ertl's public RDKit Contrib NP_Score fragment lookup is
    loaded from a plain `allow_pickle=False` `.npz` (`bits: uint64`, `scores: float64`), and
    XGBoost models are loaded from UBJSON (`.ubj`) via `xgb.Booster.load_model()`.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, rdFingerprintGenerator, rdMolDescriptors as rd

RDLogger.DisableLog("rdApp.*")

LP_SMARTS: tuple[tuple[str, str], ...] = (
    ("phenol", "c[OX2H]"),
    ("alcohol", "[CX4][OX2H]"),
    ("ome_ar", "c[OX2][CH3]"),
    ("ome_al", "[CX4][OX2][CH3]"),
    ("ester", "[CX3](=O)[OX2][#6]"),
    ("acid", "[CX3](=O)[OX2H1,OX1-]"),
    ("ketone", "[#6][CX3](=O)[#6]"),
    ("aldehyde", "[CX3H1](=O)[#6]"),
    ("acetal", "[CX4]([OX2])[OX2]"),
    ("amide", "[CX3](=O)[NX3]"),
    ("amine", "[NX3;H2,H1;!$(NC=O)]"),
    ("nme", "[NX3][CH3]"),
    ("olefin", "[CX3]=[CX3]"),
    ("epoxide", "C1OC1"),
    ("sulfate", "OS(=O)(=O)[OH,O-]"),
    ("halogen", "[F,Cl,Br,I]"),
    ("nitro", "[N+](=O)[O-]"),
    ("acetyl", "[OX2,NX3]C(=O)[CH3]"),
    ("enol_ether", "[CX3]=[CX3][OX2]"),
    ("peroxide", "[OX2][OX2]"),
    ("gemdiol", "[CX4]([OH])[OH]"),
    ("hemiacetal", "[CX4]([OX2H])[OX2][#6]"),
    ("aromatic_n", "n"),
    ("quat_c", "[CX4]([#6])([#6])([#6])[#6]"),
    ("ortho_dioxy", "c([OX2])c[OX2]"),
    ("cooh_ar", "c[CX3](=O)[OX2H1]"),
    ("enone", "[CX3]=[CX3][CX3]=O"),
    ("thio", "[#16]"),
    ("phos", "[#15]"),
    ("vinyl_oh", "[CX3]=[CX3][OX2H]"),
)

LP_BASE_NAMES: tuple[str, ...] = (
    "np_score", "np_conf", "heavy", "rings", "arom_rings", "fsp3", "rot", "hbd", "hba",
    "tpsa", "logp", "n_O", "n_N", "n_C", "stereo", "spiro", "bridge", "max_ring",
    "charge", "hetero_ratio", "ring_atoms_frac", "n_frag",
)

LP_NAMES: tuple[str, ...] = LP_BASE_NAMES + tuple("n_" + k for k, _ in LP_SMARTS)

ROUTE_FEAT_NAMES: tuple[str, ...] = (
    "best_lo", "log1p_nt0", "log1p_nt1", "any_t0", "any_1step", "any_vng67", "log1p_n2step", "abs_ppm",
)

CLEAN_LP_FULL_FEAT_NAMES: tuple[str, ...] = ("mass",) + LP_NAMES + ROUTE_FEAT_NAMES
assert len(LP_NAMES) == 52
assert len(CLEAN_LP_FULL_FEAT_NAMES) == 61

_COMPILED_PATTS: list[Any] | None = None
_MORGAN_GEN: Any | None = None


def _get_compiled_patts() -> list[Any]:
    global _COMPILED_PATTS
    if _COMPILED_PATTS is None:
        _COMPILED_PATTS = [Chem.MolFromSmarts(sma) for _, sma in LP_SMARTS]
        assert all(p is not None for p in _COMPILED_PATTS)
    return _COMPILED_PATTS


def _get_morgan_gen() -> Any:
    global _MORGAN_GEN
    if _MORGAN_GEN is None:
        _MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    return _MORGAN_GEN


def export_rdkit_np_fscore_npz(out_npz: Path) -> dict[str, Any]:
    """One-time build helper: convert RDKit's built-in Contrib `publicnp.model.gz`
    into a zero-pickle `allow_pickle=False` `.npz` (`bits: uint64`, `scores: float64`)."""
    from rdkit.Contrib.NP_Score import npscorer

    fscore = npscorer.readNPModel()
    items = sorted((int(k), float(v)) for k, v in fscore.items())
    bits = np.array([k for k, _ in items], dtype=np.uint64)
    scores = np.array([v for _, v in items], dtype=np.float64)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, bits=bits, scores=scores)
    return {
        "npz_path": str(out_npz),
        "n_fragments": int(len(bits)),
        "size_bytes": int(out_npz.stat().st_size),
    }


def load_np_fscore_table(npz_path: Path) -> dict[int, float]:
    """Zero-pickle loader for Ertl's NP_Score fragment weights (`allow_pickle=False`)."""
    with np.load(npz_path, allow_pickle=False) as z:
        bits = z["bits"].tolist()
        scores = z["scores"].tolist()
    return dict(zip(bits, scores))


def score_np_likeness_zero_pickle(mol: Any, fscore: Mapping[int, float]) -> tuple[float, float]:
    """Bit-identical zero-pickle reimplementation of `rdkit.Contrib.NP_Score.npscorer.scoreMolWConfidence`."""
    fp = _get_morgan_gen().GetSparseCountFingerprint(mol)
    bits = fp.GetNonzeroElements()
    if not bits:
        return 0.0, 0.0
    score = 0.0
    bits_found = 0
    for bit in bits:
        v = fscore.get(bit)
        if v is not None:
            bits_found += 1
            score += v
    n_atoms = float(mol.GetNumAtoms())
    if n_atoms <= 0.0:
        return 0.0, 0.0
    score /= n_atoms
    conf = float(bits_found) / float(len(bits))
    if score > 4.0:
        score = 4.0 + math.log10(score - 4.0 + 1.0)
    elif score < -4.0:
        score = -4.0 - math.log10(-4.0 - score + 1.0)
    return float(score), float(conf)


def compute_lp52_one(smi: str, fscore: Mapping[int, float]) -> np.ndarray:
    """Compute exact 52 pure-RDKit descriptors bit-identical to `step3a_score_vt0_ens4_and_lp_feats.py`."""
    out = np.full(52, np.nan, dtype=np.float32)
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return out
    try:
        s, c = score_np_likeness_zero_pickle(m, fscore)
        ri = m.GetRingInfo()
        n = m.GetNumHeavyAtoms()
        el = [a.GetAtomicNum() for a in m.GetAtoms()]
        nO = el.count(8)
        nN = el.count(7)
        nC = el.count(6)
        ring_atoms = sum(1 for a in m.GetAtoms() if a.IsInRing())
        max_ring = max((len(r) for r in ri.AtomRings()), default=0)
        row = [
            s, c, n, ri.NumRings(), rd.CalcNumAromaticRings(m), rd.CalcFractionCSP3(m),
            rd.CalcNumRotatableBonds(m), rd.CalcNumHBD(m), rd.CalcNumHBA(m),
            rd.CalcTPSA(m), Crippen.MolLogP(m), nO, nN, nC,
            len(Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)),
            rd.CalcNumSpiroAtoms(m), rd.CalcNumBridgeheadAtoms(m), max_ring,
            Chem.GetFormalCharge(m), (n - nC) / max(n, 1), ring_atoms / max(n, 1),
            smi.count(".") + 1,
        ]
        row.extend(len(m.GetSubstructMatches(p, maxMatches=30)) for p in _get_compiled_patts())
        out[:] = np.asarray(row, dtype=np.float32)
    except Exception:
        pass
    return out


def compute_lp52_batch(smiles_list: Sequence[str], fscore: Mapping[int, float]) -> np.ndarray:
    mat = np.empty((len(smiles_list), 52), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mat[i] = compute_lp52_one(smi, fscore)
    return mat


def build_route_features_from_u3_pool(u3_raw: Mapping[str, np.ndarray], pfx: str) -> np.ndarray:
    """Build exact 8 `U3_B2_bio` route features matching `step3b_eval_stage1_stage2_and_sizing.py`."""
    lo_raw = u3_raw[f"{pfx}_lo"].astype(np.float32)
    lo_c = np.where(lo_raw > -9.0, lo_raw, 0.0)
    nt0 = np.maximum(u3_raw[f"{pfx}_nt0"].astype(np.float32), 0.0)
    nt1 = np.maximum(u3_raw[f"{pfx}_nt1"].astype(np.float32), 0.0)
    ne1 = np.maximum(u3_raw[f"{pfx}_ne1"].astype(np.float32), 0.0)
    ne3 = np.maximum(u3_raw[f"{pfx}_ne3"].astype(np.float32), 0.0)
    any_t0 = (nt0 > 0).astype(np.float32)
    any_1s = ((nt0 + nt1 + ne1) > 0).astype(np.float32)
    vng67 = u3_raw[f"{pfx}_vng67"].astype(np.float32)
    abs_ppm = np.abs(u3_raw[f"{pfx}_ppm"].astype(np.float32))
    return np.column_stack([
        lo_c, np.log1p(nt0), np.log1p(nt1), any_t0, any_1s, vng67, np.log1p(ne3), abs_ppm,
    ]).astype(np.float32)
