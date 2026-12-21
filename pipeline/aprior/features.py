"""Fast structure-only RDKit ionization-chemistry & Morgan fingerprint feature extractor for APRIOR.

Strictly molecular-structure-only features (ZERO database/popularity/NP/dataset metadata):
  - 16 physicochemical descriptors (`MolWt`, `HeavyAtomCount`, `MolLogP`, `TPSA`, `HBD`, `HBA`,
    `RotBonds`, `FractionCSP3`, rings, heteroatoms, formal charge, `N/O` and `O/C` ratios)
  - 8 element counts (`C`, `N`, `O`, `S`, `P`, `F`, `Cl`, `Br+I`)
  - 14 precompiled acid/base & ESI ionization-chemistry SMARTS counts (basic amines, amidine/guanidine,
    pyridine-like N, amide N, carboxylic acid, phenol OH, aliphatic OH, enol/beta-dicarbonyl,
    sulfonic/phosphoric acid, ester/lactone, carbonyl, ether O, cyclic O / sugar ring, quaternary N)
  - 256-bit compact Morgan fingerprint (radius 2, clipped count in `[0, 5]`)
Total: 294 float32 features, deterministic, < 1 ms/SMILES on CPU (< 15 s for 40k Kaggle shortlist SMILES).
"""
from __future__ import annotations

from multiprocessing import get_context
import os
import sys
from typing import Sequence

import numpy as np

MORGAN_BITS = 256
MORGAN_RADIUS = 2
FEAT_SUBCHUNK = 512

PHYSCHEM_NAMES: tuple[str, ...] = (
    "mol_wt",
    "heavy_atoms",
    "mol_logp",
    "tpsa",
    "hbd",
    "hba",
    "rot_bonds",
    "frac_csp3",
    "ring_count",
    "aromatic_rings",
    "aliphatic_rings",
    "saturated_rings",
    "heteroatoms",
    "formal_charge",
    "n_to_o_ratio",
    "o_to_c_ratio",
)

ELEMENT_NAMES: tuple[str, ...] = (
    "el_C",
    "el_N",
    "el_O",
    "el_S",
    "el_P",
    "el_F",
    "el_Cl",
    "el_Br_I",
)

SMARTS_DEFS: tuple[tuple[str, str], ...] = (
    ("sm_basic_amine", "[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N=*)]"),
    ("sm_amidine_guanidine", "[NX3][CX3](=[NX2])"),
    ("sm_pyridine_n", "[nX2]"),
    ("sm_amide_n", "[NX3][CX3](=[OX1])"),
    ("sm_carboxylic_acid", "[CX3](=O)[OX2H1]"),
    ("sm_phenol_oh", "[OX2H][c]"),
    ("sm_aliphatic_oh", "[OX2H][CX4]"),
    ("sm_enol_beta_dicarbonyl", "[CX3](=O)[CX4,CX3][CX3](=O)"),
    ("sm_sulfonic_phosphoric", "[SX4,PX4](=O)(=O)[OX2H,OX1-]"),
    ("sm_ester_lactone", "[#6][CX3](=O)[OX2H0][#6]"),
    ("sm_carbonyl", "[CX3](=O)[#6,#1]"),
    ("sm_ether_o", "[OD2]([#6])[#6]"),
    ("sm_cyclic_o", "[o,O;R]"),
    ("sm_quaternary_n", "[NX4+]"),
)

SMARTS_NAMES: tuple[str, ...] = tuple(name for name, _ in SMARTS_DEFS)
MORGAN_NAMES: tuple[str, ...] = tuple(f"mfp_{i:03d}" for i in range(MORGAN_BITS))
FEATURE_NAMES: tuple[str, ...] = PHYSCHEM_NAMES + ELEMENT_NAMES + SMARTS_NAMES + MORGAN_NAMES
N_FEATURES: int = len(FEATURE_NAMES)

_COMPILED_SMARTS: list | None = None
_MORGAN_GEN = None


def _get_rdkit_helpers():
    global _COMPILED_SMARTS, _MORGAN_GEN
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors

    if _COMPILED_SMARTS is None:
        RDLogger.DisableLog("rdApp.*")
        _COMPILED_SMARTS = [Chem.MolFromSmarts(pat) for _, pat in SMARTS_DEFS]
        if any(p is None for p in _COMPILED_SMARTS):
            bad = [SMARTS_DEFS[i] for i, p in enumerate(_COMPILED_SMARTS) if p is None]
            raise RuntimeError(f"Failed to compile APRIOR SMARTS pattern(s): {bad}")
        _MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)
    return Chem, Crippen, Descriptors, Lipinski, rdMolDescriptors, _COMPILED_SMARTS, _MORGAN_GEN


def featurize_smiles_one(smiles: str | None) -> np.ndarray | None:
    """Extract `(N_FEATURES,)` float32 structure-only feature vector for one SMILES, or `None` if unparseable."""
    if not smiles:
        return None
    Chem, Crippen, Descriptors, Lipinski, rdMolDescriptors, smarts_list, mgen = _get_rdkit_helpers()
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None

    out = np.zeros(N_FEATURES, dtype=np.float32)

    # Element counts & formal charge in one fast atom loop
    n_c = n_n = n_o = n_s = n_p = n_f = n_cl = n_bri = 0
    formal_q = 0
    n_heavy = 0
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        if z > 1:
            n_heavy += 1
        formal_q += atom.GetFormalCharge()
        if z == 6:
            n_c += 1
        elif z == 7:
            n_n += 1
        elif z == 8:
            n_o += 1
        elif z == 16:
            n_s += 1
        elif z == 15:
            n_p += 1
        elif z == 9:
            n_f += 1
        elif z == 17:
            n_cl += 1
        elif z in (35, 53):
            n_bri += 1

    mol_wt = float(Descriptors.MolWt(mol))
    logp = float(Crippen.MolLogP(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    hbd = float(Lipinski.NumHDonors(mol))
    hba = float(Lipinski.NumHAcceptors(mol))
    rot = float(Lipinski.NumRotatableBonds(mol))
    fcsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    rings = float(rdMolDescriptors.CalcNumRings(mol))
    arom_r = float(rdMolDescriptors.CalcNumAromaticRings(mol))
    aliph_r = float(rdMolDescriptors.CalcNumAliphaticRings(mol))
    sat_r = float(rdMolDescriptors.CalcNumSaturatedRings(mol))
    hetero = float(rdMolDescriptors.CalcNumHeteroatoms(mol))

    # 16 physchem
    out[0] = mol_wt
    out[1] = float(n_heavy)
    out[2] = logp
    out[3] = tpsa
    out[4] = hbd
    out[5] = hba
    out[6] = rot
    out[7] = fcsp3
    out[8] = rings
    out[9] = arom_r
    out[10] = aliph_r
    out[11] = sat_r
    out[12] = hetero
    out[13] = float(formal_q)
    out[14] = float(n_n) / float(max(n_o, 1))
    out[15] = float(n_o) / float(max(n_c, 1))

    # 8 element counts
    base = 16
    out[base + 0] = float(n_c)
    out[base + 1] = float(n_n)
    out[base + 2] = float(n_o)
    out[base + 3] = float(n_s)
    out[base + 4] = float(n_p)
    out[base + 5] = float(n_f)
    out[base + 6] = float(n_cl)
    out[base + 7] = float(n_bri)

    # 14 SMARTS counts
    sbase = 24
    for i, pat in enumerate(smarts_list):
        out[sbase + i] = float(len(mol.GetSubstructMatches(pat)))

    # 256 compact Morgan clipped counts [0, 5]
    fp = mgen.GetCountFingerprintAsNumPy(mol)
    out[38:] = np.minimum(fp, 5).astype(np.float32)

    if not np.isfinite(out).all():
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    _get_rdkit_helpers()


def _worker_chunk(args: tuple[int, list[str]]) -> tuple[int, np.ndarray, np.ndarray]:
    idx, smis = args
    n = len(smis)
    mat = np.zeros((n, N_FEATURES), dtype=np.float32)
    ok = np.zeros(n, dtype=bool)
    for i, s in enumerate(smis):
        v = featurize_smiles_one(s)
        if v is not None:
            mat[i] = v
            ok[i] = True
    return idx, mat, ok


def _can_spawn() -> bool:
    """True only when multiprocessing 'spawn' workers can safely import `__main__` (False in IPython/Kaggle notebooks)."""
    main_mod = sys.modules.get("__main__")
    main_file = getattr(main_mod, "__file__", None)
    return bool(isinstance(main_file, str) and main_file and os.path.isfile(main_file))


def featurize_smiles_batch(
    smiles_list: Sequence[str | None],
    *,
    processes: int = 1,
    deduplicate: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Featurize a sequence of SMILES into `(X_float32, valid_bool_mask)`.

    Deduplicates unique SMILES by default and uses spawn worker pool when `processes > 1`
    and `__main__.__file__` is a real file (falling back safely in-process inside Kaggle IPython notebooks).
    """
    n = len(smiles_list)
    if n == 0:
        return np.zeros((0, N_FEATURES), dtype=np.float32), np.zeros(0, dtype=bool)

    clean_smis = ["" if s is None else str(s) for s in smiles_list]
    if deduplicate:
        uniq = sorted(set(clean_smis))
        u_map = {s: i for i, s in enumerate(uniq)}
        u_mat, u_ok = _featurize_unique(uniq, processes=processes)
        idx = np.fromiter((u_map[s] for s in clean_smis), dtype=np.int64, count=n)
        return u_mat[idx], u_ok[idx]
    return _featurize_unique(clean_smis, processes=processes)


def _featurize_unique(smis: list[str], processes: int = 1) -> tuple[np.ndarray, np.ndarray]:
    n = len(smis)
    procs = max(1, int(processes))
    if procs <= 1 or n < FEAT_SUBCHUNK or not _can_spawn():
        _get_rdkit_helpers()
        mat = np.zeros((n, N_FEATURES), dtype=np.float32)
        ok = np.zeros(n, dtype=bool)
        for i, s in enumerate(smis):
            v = featurize_smiles_one(s)
            if v is not None:
                mat[i] = v
                ok[i] = True
        return mat, ok

    tasks = [(i // FEAT_SUBCHUNK, smis[i : i + FEAT_SUBCHUNK]) for i in range(0, n, FEAT_SUBCHUNK)]
    ordered: list[tuple[np.ndarray, np.ndarray] | None] = [None] * len(tasks)
    with get_context("spawn").Pool(processes=min(procs, len(tasks)), initializer=_init_worker) as pool:
        for idx, m_part, ok_part in pool.imap_unordered(_worker_chunk, tasks, chunksize=1):
            ordered[idx] = (m_part, ok_part)
    mats = [p[0] for p in ordered if p is not None]
    oks = [p[1] for p in ordered if p is not None]
    return np.concatenate(mats, axis=0), np.concatenate(oks, axis=0)
